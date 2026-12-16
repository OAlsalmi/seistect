use std::collections::HashSet;

use glam::Vec3;
use seis_core::{ColormapPreset, SurvInfo};

use crate::fault::FaultSurface;
use crate::geobody::Geobody3D;
use crate::horizon::{Horizon3D, InterpGridRegion};
use crate::pointset::PointSet3D;
use crate::polygon::{Polygon3D, triangulate_polygon_3d};
use crate::structure::{GeologicalStructure, GeometryRef, HighlightState, HighlightVisual};
use crate::well::WellBore;

/// Lit 3D mesh vertex (matches `seis-render`'s `vs_mesh` layout).
#[derive(Debug, Clone, Copy)]
pub struct InterpMeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

/// 3D colored line segment endpoint (wells, fault sticks, seed crosshairs).
#[derive(Debug, Clone, Copy)]
pub struct InterpLineVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

/// Complete triangulated interpretation geometry ready for `seis-render` GPU upload.
#[derive(Debug, Clone, Default)]
pub struct InterpSceneGeometry {
    pub mesh_vertices: Vec<InterpMeshVertex>,
    pub mesh_indices: Vec<u32>,
    pub line_vertices: Vec<InterpLineVertex>,
}

/// Convert a `(il_f, xl_f, z_f)` grid coordinate to 3D scene space.
#[inline]
pub fn grid_to_scene(
    survey: &SurvInfo,
    il: f32,
    xl: f32,
    z: f32,
    z_exaggeration: f32,
) -> Vec3 {
    let u_il = if survey.n_il() > 1 {
        il / (survey.n_il() - 1) as f32
    } else {
        0.5
    };
    let u_xl = if survey.n_xl() > 1 {
        xl / (survey.n_xl() - 1) as f32
    } else {
        0.5
    };
    let u_z = if survey.n_z() > 1 {
        z / (survey.n_z() - 1) as f32
    } else {
        0.5
    };
    survey.norm_to_scene(u_il, u_xl, u_z, z_exaggeration)
}

pub fn build_interp_geometry(
    survey: &SurvInfo,
    z_exaggeration: f32,
    horizons: &[Horizon3D],
    max_fault_tear: f32,
    faults: &[FaultSurface],
    wells: &[WellBore],
    point_sets: &[PointSet3D],
) -> InterpSceneGeometry {
    build_interp_geometry_with_geobodies(
        survey,
        z_exaggeration,
        horizons,
        max_fault_tear,
        faults,
        wells,
        point_sets,
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_interp_geometry_with_geobodies(
    survey: &SurvInfo,
    z_exaggeration: f32,
    horizons: &[Horizon3D],
    max_fault_tear: f32,
    faults: &[FaultSurface],
    wells: &[WellBore],
    point_sets: &[PointSet3D],
    geobodies: &[Geobody3D],
) -> InterpSceneGeometry {
    build_interp_geometry_full(
        survey,
        z_exaggeration,
        horizons,
        max_fault_tear,
        faults,
        wells,
        point_sets,
        geobodies,
        &[],
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_interp_geometry_full(
    survey: &SurvInfo,
    z_exaggeration: f32,
    horizons: &[Horizon3D],
    max_fault_tear: f32,
    faults: &[FaultSurface],
    wells: &[WellBore],
    point_sets: &[PointSet3D],
    geobodies: &[Geobody3D],
    polygons: &[Polygon3D],
    interp_grid_box: Option<InterpGridRegion>,
) -> InterpSceneGeometry {
    build_interp_geometry_highlighted(
        survey,
        z_exaggeration,
        horizons,
        max_fault_tear,
        faults,
        wells,
        point_sets,
        geobodies,
        polygons,
        interp_grid_box,
        &[],
        &HighlightState::default(),
    )
}

/// Build the unified 3D interpretation scene with live [`HighlightState`] spotlighting:
/// - Spotlighted [`GeologicalStructure`] members render at full intensity with an emissive lift
///   and crisp 3D spotlight corner brackets around their ROI.
/// - Non-spotlighted geometries softly dim (`dim_opacity`) so the active geological story pops out.
#[allow(clippy::too_many_arguments)]
pub fn build_interp_geometry_highlighted(
    survey: &SurvInfo,
    z_exaggeration: f32,
    horizons: &[Horizon3D],
    max_fault_tear: f32,
    faults: &[FaultSurface],
    wells: &[WellBore],
    point_sets: &[PointSet3D],
    geobodies: &[Geobody3D],
    polygons: &[Polygon3D],
    interp_grid_box: Option<InterpGridRegion>,
    structures: &[GeologicalStructure],
    highlight: &HighlightState,
) -> InterpSceneGeometry {
    let mut out = InterpSceneGeometry::default();
    let spotlight = highlight.is_spotlight_active();

    for h in horizons {
        if h.visible {
            let m0 = out.mesh_vertices.len();
            let l0 = out.line_vertices.len();
            append_horizon_mesh(survey, z_exaggeration, h, max_fault_tear, &mut out);
            if spotlight {
                let vis = highlight.visual_for_member(&GeometryRef::Horizon(h.name.clone()), structures);
                apply_highlight_to_range(&mut out, m0, l0, vis);
            }
        }
    }
    for f in faults {
        if f.visible {
            let m0 = out.mesh_vertices.len();
            let l0 = out.line_vertices.len();
            append_fault_geometry(survey, z_exaggeration, f, &mut out);
            if spotlight {
                let vis = highlight.visual_for_member(&GeometryRef::Fault(f.name.clone()), structures);
                apply_highlight_to_range(&mut out, m0, l0, vis);
            }
        }
    }
    for w in wells {
        if w.visible {
            append_well_geometry(survey, z_exaggeration, w, &mut out);
        }
    }
    for ps in point_sets {
        if ps.visible {
            let m0 = out.mesh_vertices.len();
            let l0 = out.line_vertices.len();
            append_pointset_geometry(survey, z_exaggeration, ps, &mut out);
            if spotlight {
                let vis = highlight.visual_for_member(&GeometryRef::PointSet(ps.name.clone()), structures);
                apply_highlight_to_range(&mut out, m0, l0, vis);
            }
        }
    }
    for gb in geobodies {
        if gb.visible {
            let m0 = out.mesh_vertices.len();
            let l0 = out.line_vertices.len();
            append_geobody_geometry(survey, z_exaggeration, gb, &mut out);
            if spotlight {
                let vis = highlight.visual_for_member(&GeometryRef::Geobody(gb.name.clone()), structures);
                apply_highlight_to_range(&mut out, m0, l0, vis);
            }
        }
    }
    for poly in polygons {
        if poly.visible {
            let m0 = out.mesh_vertices.len();
            let l0 = out.line_vertices.len();
            append_polygon_geometry(survey, z_exaggeration, poly, &mut out);
            if spotlight {
                let vis = highlight.visual_for_member(&GeometryRef::Polygon(poly.name.clone()), structures);
                apply_highlight_to_range(&mut out, m0, l0, vis);
            }
        }
    }
    // Render crisp 3D spotlight corner brackets & ROI frames for visible highlighted structures
    // (or standalone ROI-only structures that don't yet have a full 3D mesh).
    for st in structures {
        if !st.visible {
            continue;
        }
        let is_hl = highlight.is_structure_highlighted(st);
        let has_mesh_member = st.members.iter().any(|m| {
            matches!(
                m,
                GeometryRef::Horizon(_)
                    | GeometryRef::Fault(_)
                    | GeometryRef::Geobody(_)
                    | GeometryRef::Polygon(_)
                    | GeometryRef::PointSet(_)
            )
        });
        if is_hl || !has_mesh_member {
            let alpha = if is_hl {
                1.0
            } else if spotlight {
                highlight.dim_opacity.clamp(0.12, 0.35)
            } else {
                0.78
            };
            let col = if is_hl {
                [
                    (st.color[0] * 0.7 + 0.3).min(1.0),
                    (st.color[1] * 0.7 + 0.3).min(1.0),
                    (st.color[2] * 0.7 + 0.3).min(1.0),
                    alpha,
                ]
            } else {
                [st.color[0], st.color[1], st.color[2], alpha]
            };
            append_structure_roi_brackets(survey, z_exaggeration, st.roi_min, st.roi_max, col, is_hl, &mut out);
        }
    }
    if let Some(grid_box) = interp_grid_box {
        append_interp_grid_box_geometry(survey, z_exaggeration, grid_box, &mut out);
    }
    out
}

fn apply_highlight_to_range(
    out: &mut InterpSceneGeometry,
    mesh_start: usize,
    line_start: usize,
    visual: HighlightVisual,
) {
    match visual {
        HighlightVisual::Normal => {}
        HighlightVisual::Highlighted(_accent) => {
            for v in &mut out.mesh_vertices[mesh_start..] {
                v.color[0] = (v.color[0] * 0.85 + 0.18).min(1.0);
                v.color[1] = (v.color[1] * 0.85 + 0.18).min(1.0);
                v.color[2] = (v.color[2] * 0.85 + 0.18).min(1.0);
                v.color[3] = (v.color[3] * 1.15).clamp(0.45, 1.0);
            }
            for v in &mut out.line_vertices[line_start..] {
                v.color[0] = (v.color[0] * 0.8 + 0.24).min(1.0);
                v.color[1] = (v.color[1] * 0.8 + 0.24).min(1.0);
                v.color[2] = (v.color[2] * 0.8 + 0.24).min(1.0);
                v.color[3] = 1.0;
            }
        }
        HighlightVisual::Dimmed(factor) => {
            for v in &mut out.mesh_vertices[mesh_start..] {
                let lum = 0.299 * v.color[0] + 0.587 * v.color[1] + 0.114 * v.color[2];
                v.color[0] = v.color[0] * 0.45 + lum * 0.55;
                v.color[1] = v.color[1] * 0.45 + lum * 0.55;
                v.color[2] = v.color[2] * 0.45 + lum * 0.55;
                v.color[3] *= factor;
            }
            for v in &mut out.line_vertices[line_start..] {
                v.color[3] *= factor;
            }
        }
    }
}

fn append_structure_roi_brackets(
    survey: &SurvInfo,
    z_exag: f32,
    roi_min: [usize; 3],
    roi_max: [usize; 3],
    color: [f32; 4],
    full_box: bool,
    out: &mut InterpSceneGeometry,
) {
    let il0 = roi_min[0].min(survey.n_il().saturating_sub(1)) as f32;
    let il1 = roi_max[0].min(survey.n_il().saturating_sub(1)) as f32;
    let xl0 = roi_min[1].min(survey.n_xl().saturating_sub(1)) as f32;
    let xl1 = roi_max[1].min(survey.n_xl().saturating_sub(1)) as f32;
    let z0 = roi_min[2].min(survey.n_z().saturating_sub(1)) as f32;
    let z1 = roi_max[2].min(survey.n_z().saturating_sub(1)) as f32;

    let corners = [
        grid_to_scene(survey, il0, xl0, z0, z_exag),
        grid_to_scene(survey, il1, xl0, z0, z_exag),
        grid_to_scene(survey, il1, xl1, z0, z_exag),
        grid_to_scene(survey, il0, xl1, z0, z_exag),
        grid_to_scene(survey, il0, xl0, z1, z_exag),
        grid_to_scene(survey, il1, xl0, z1, z_exag),
        grid_to_scene(survey, il1, xl1, z1, z_exag),
        grid_to_scene(survey, il0, xl1, z1, z_exag),
    ];
    let edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    for (a, b) in edges {
        let pa = corners[a];
        let pb = corners[b];
        if full_box {
            out.line_vertices.push(InterpLineVertex { pos: pa.to_array(), color });
            out.line_vertices.push(InterpLineVertex { pos: pb.to_array(), color });
        } else {
            // Subtle corner-bracket ticks (22% of each edge) so multiple structures stay uncluttered
            let t1 = pa.lerp(pb, 0.22);
            let t2 = pb.lerp(pa, 0.22);
            out.line_vertices.push(InterpLineVertex { pos: pa.to_array(), color });
            out.line_vertices.push(InterpLineVertex { pos: t1.to_array(), color });
            out.line_vertices.push(InterpLineVertex { pos: pb.to_array(), color });
            out.line_vertices.push(InterpLineVertex { pos: t2.to_array(), color });
        }
    }
}

fn append_horizon_mesh(
    survey: &SurvInfo,
    z_exag: f32,
    horizon: &Horizon3D,
    max_tear: f32,
    out: &mut InterpSceneGeometry,
) {
    let n_il = horizon.n_il;
    let n_xl = horizon.n_xl;
    if n_il < 2 || n_xl < 2 {
        return;
    }

    let (z_lo, z_hi) = horizon.z_bounds().unwrap_or((0.0, 1.0));
    let z_span = (z_hi - z_lo).max(1e-4);

    // Map each picked grid cell to a vertex index.
    let mut vert_map = vec![u32::MAX; n_il * n_xl];
    let base_v = out.mesh_vertices.len() as u32;

    for il in 0..n_il {
        for xl in 0..n_xl {
            let Some(z) = horizon.get(il, xl) else {
                continue;
            };
            let pos = grid_to_scene(survey, il as f32, xl as f32, z, z_exag);

            // Estimate smooth surface normal via finite differences where neighbors exist.
            let p_l = if xl > 0 {
                horizon.get(il, xl - 1).map(|zn| grid_to_scene(survey, il as f32, (xl - 1) as f32, zn, z_exag))
            } else {
                None
            };
            let p_r = if xl + 1 < n_xl {
                horizon.get(il, xl + 1).map(|zn| grid_to_scene(survey, il as f32, (xl + 1) as f32, zn, z_exag))
            } else {
                None
            };
            let p_u = if il > 0 {
                horizon.get(il - 1, xl).map(|zn| grid_to_scene(survey, (il - 1) as f32, xl as f32, zn, z_exag))
            } else {
                None
            };
            let p_d = if il + 1 < n_il {
                horizon.get(il + 1, xl).map(|zn| grid_to_scene(survey, (il + 1) as f32, xl as f32, zn, z_exag))
            } else {
                None
            };

            let dx = match (p_l, p_r) {
                (Some(a), Some(b)) => b - a,
                (Some(a), None) => pos - a,
                (None, Some(b)) => b - pos,
                (None, None) => Vec3::X,
            };
            let dz = match (p_u, p_d) {
                (Some(a), Some(b)) => b - a,
                (Some(a), None) => pos - a,
                (None, Some(b)) => b - pos,
                (None, None) => Vec3::Z,
            };
            let mut normal = dz.cross(dx).normalize_or_zero();
            if normal.length_squared() < 0.01 {
                normal = Vec3::Y;
            } else if normal.y < 0.0 {
                normal = -normal;
            }

            let color = if horizon.color_by_depth {
                // Shallow = warm/red-yellow, deep = cool/blue (standard seismic depth spectrum)
                let t = 1.0 - ((z - z_lo) / z_span).clamp(0.0, 1.0);
                let c = ColormapPreset::Turbo.sample_rgba(t);
                [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 0.96]
            } else {
                horizon.color
            };

            let idx = (out.mesh_vertices.len() as u32) - base_v;
            vert_map[il * n_xl + xl] = base_v + idx;
            out.mesh_vertices.push(InterpMeshVertex {
                pos: pos.to_array(),
                normal: normal.to_array(),
                color,
            });
        }
    }

    // Triangulate cells whose 4 corners are valid and don't jump across a fault tear.
    for il in 0..(n_il - 1) {
        for xl in 0..(n_xl - 1) {
            let v00 = vert_map[il * n_xl + xl];
            let v10 = vert_map[il * n_xl + xl + 1];
            let v01 = vert_map[(il + 1) * n_xl + xl];
            let v11 = vert_map[(il + 1) * n_xl + xl + 1];

            let z00 = horizon.z_grid[il * n_xl + xl];
            let z10 = horizon.z_grid[il * n_xl + xl + 1];
            let z01 = horizon.z_grid[(il + 1) * n_xl + xl];
            let z11 = horizon.z_grid[(il + 1) * n_xl + xl + 1];

            if v00 != u32::MAX
                && v10 != u32::MAX
                && v11 != u32::MAX
                && (z00 - z10).abs() <= max_tear
                && (z10 - z11).abs() <= max_tear
                && (z00 - z11).abs() <= max_tear
            {
                out.mesh_indices.extend_from_slice(&[v00, v10, v11]);
            }
            if v00 != u32::MAX
                && v11 != u32::MAX
                && v01 != u32::MAX
                && (z00 - z01).abs() <= max_tear
                && (z01 - z11).abs() <= max_tear
                && (z00 - z11).abs() <= max_tear
            {
                out.mesh_indices.extend_from_slice(&[v00, v11, v01]);
            }
        }
    }

    // Draw crisp 3D seed crosshairs
    let r = 0.022;
    let seed_col = [1.0, 1.0, 0.25, 1.0];
    for s in &horizon.seeds {
        let p = grid_to_scene(survey, s.il_idx as f32, s.xl_idx as f32, s.z_idx, z_exag);
        for axis in [Vec3::X * r, Vec3::Y * r, Vec3::Z * r] {
            out.line_vertices.push(InterpLineVertex {
                pos: (p - axis).to_array(),
                color: seed_col,
            });
            out.line_vertices.push(InterpLineVertex {
                pos: (p + axis).to_array(),
                color: seed_col,
            });
        }
    }
}

fn append_fault_geometry(
    survey: &SurvInfo,
    z_exag: f32,
    fault: &FaultSurface,
    out: &mut InterpSceneGeometry,
) {
    let stick_col = [fault.color[0], fault.color[1], fault.color[2], 1.0];
    let surf_col = [fault.color[0], fault.color[1], fault.color[2], 0.72];

    // Draw stick polylines + tick marks
    for stick in &fault.sticks {
        for w in stick.points.windows(2) {
            let a = grid_to_scene(survey, w[0][0], w[0][1], w[0][2], z_exag);
            let b = grid_to_scene(survey, w[1][0], w[1][1], w[1][2], z_exag);
            out.line_vertices.push(InterpLineVertex {
                pos: a.to_array(),
                color: stick_col,
            });
            out.line_vertices.push(InterpLineVertex {
                pos: b.to_array(),
                color: stick_col,
            });
        }
        for pt in &stick.points {
            let p = grid_to_scene(survey, pt[0], pt[1], pt[2], z_exag);
            let r = 0.014;
            out.line_vertices.push(InterpLineVertex {
                pos: (p - Vec3::X * r).to_array(),
                color: stick_col,
            });
            out.line_vertices.push(InterpLineVertex {
                pos: (p + Vec3::X * r).to_array(),
                color: stick_col,
            });
        }
    }

    // Triangulate ribbon between consecutive sticks (with >= 2 points each)
    let valid_sticks: Vec<&Vec<[f32; 3]>> = fault
        .sticks
        .iter()
        .filter(|s| s.points.len() >= 2)
        .map(|s| &s.points)
        .collect();

    for pair in valid_sticks.windows(2) {
        let s0 = pair[0];
        let s1 = pair[1];
        let segs = s0.len().max(s1.len()).max(2);
        let base = out.mesh_vertices.len() as u32;

        for k in 0..segs {
            let t = k as f32 / (segs - 1) as f32;
            let p0 = sample_polyline(s0, t);
            let p1 = sample_polyline(s1, t);
            let v0 = grid_to_scene(survey, p0[0], p0[1], p0[2], z_exag);
            let v1 = grid_to_scene(survey, p1[0], p1[1], p1[2], z_exag);
            let tangent_h = (v1 - v0).normalize_or_zero();
            let normal = tangent_h.cross(Vec3::Y).normalize_or_zero();
            let n = if normal.length_squared() < 0.01 {
                Vec3::X
            } else {
                normal
            };
            out.mesh_vertices.push(InterpMeshVertex {
                pos: v0.to_array(),
                normal: n.to_array(),
                color: surf_col,
            });
            out.mesh_vertices.push(InterpMeshVertex {
                pos: v1.to_array(),
                normal: n.to_array(),
                color: surf_col,
            });
        }
        for k in 0..(segs - 1) as u32 {
            let a = base + k * 2;
            let b = base + k * 2 + 1;
            let c = base + (k + 1) * 2;
            let d = base + (k + 1) * 2 + 1;
            out.mesh_indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
}

fn sample_polyline(pts: &[[f32; 3]], t: f32) -> [f32; 3] {
    let f = t.clamp(0.0, 1.0) * (pts.len() - 1) as f32;
    let i0 = f.floor() as usize;
    let i1 = (i0 + 1).min(pts.len() - 1);
    let frac = f - i0 as f32;
    [
        pts[i0][0] * (1.0 - frac) + pts[i1][0] * frac,
        pts[i0][1] * (1.0 - frac) + pts[i1][1] * frac,
        pts[i0][2] * (1.0 - frac) + pts[i1][2] * frac,
    ]
}

fn append_well_geometry(
    survey: &SurvInfo,
    z_exag: f32,
    well: &WellBore,
    out: &mut InterpSceneGeometry,
) {
    if well.trajectory.len() < 2 {
        return;
    }

    // Build a thin 3D octagonal tube mesh around the wellbore trajectory so it's bold & crisp in 3D!
    let radius = 0.0085f32;
    let sides = 6usize;
    let stride = (well.trajectory.len() / 64).max(1);
    let mut pts: Vec<Vec3> = well
        .trajectory
        .iter()
        .step_by(stride)
        .map(|p| grid_to_scene(survey, p[0], p[1], p[2], z_exag))
        .collect();
    if let Some(last) = well.trajectory.last() {
        let last_p = grid_to_scene(survey, last[0], last[1], last[2], z_exag);
        if pts
            .last()
            .is_none_or(|prev| (*prev - last_p).length_squared() > 1e-10)
        {
            pts.push(last_p);
        }
    }

    let base = out.mesh_vertices.len() as u32;
    for (i, &p) in pts.iter().enumerate() {
        let dir = if i + 1 < pts.len() {
            (pts[i + 1] - p).normalize_or_zero()
        } else {
            (p - pts[i - 1]).normalize_or_zero()
        };
        let ref_v = if dir.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
        let u = dir.cross(ref_v).normalize_or_zero();
        let v = dir.cross(u).normalize_or_zero();

        for s in 0..sides {
            let ang = (s as f32 / sides as f32) * std::f32::consts::TAU;
            let n = (u * ang.cos() + v * ang.sin()).normalize_or_zero();
            out.mesh_vertices.push(InterpMeshVertex {
                pos: (p + n * radius).to_array(),
                normal: n.to_array(),
                color: well.color,
            });
        }
    }
    for i in 0..(pts.len().saturating_sub(1)) as u32 {
        for s in 0..sides as u32 {
            let sn = (s + 1) % sides as u32;
            let a = base + i * sides as u32 + s;
            let b = base + i * sides as u32 + sn;
            let c = base + (i + 1) * sides as u32 + s;
            let d = base + (i + 1) * sides as u32 + sn;
            out.mesh_indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }

    // Draw horizontal formation marker discs/crosses along the wellbore using z_values lookup
    for m in &well.markers {
        let z_idx = ((m.z_value - survey.z.start) / survey.z.step.max(1e-6))
            .clamp(0.0, (survey.n_z().saturating_sub(1)) as f32);
        let wp = if well.z_values.len() == well.trajectory.len() && well.trajectory.len() >= 2 {
            let pp = well.z_values.partition_point(|&zv| zv < m.z_value);
            if pp == 0 {
                well.trajectory[0]
            } else if pp >= well.trajectory.len() {
                well.trajectory[well.trajectory.len() - 1]
            } else {
                let z0 = well.z_values[pp - 1];
                let z1 = well.z_values[pp];
                let f = ((m.z_value - z0) / (z1 - z0).abs().max(1e-6)).clamp(0.0, 1.0);
                let p0 = well.trajectory[pp - 1];
                let p1 = well.trajectory[pp];
                [
                    p0[0] + f * (p1[0] - p0[0]),
                    p0[1] + f * (p1[1] - p0[1]),
                    z_idx,
                ]
            }
        } else {
            let idx = (z_idx.round() as usize).min(well.trajectory.len() - 1);
            well.trajectory[idx]
        };
        let p = grid_to_scene(survey, wp[0], wp[1], z_idx, z_exag);
        let r = 0.032;
        for axis in [Vec3::X * r, Vec3::Z * r] {
            out.line_vertices.push(InterpLineVertex {
                pos: (p - axis).to_array(),
                color: m.color,
            });
            out.line_vertices.push(InterpLineVertex {
                pos: (p + axis).to_array(),
                color: m.color,
            });
        }
    }
}

fn append_pointset_geometry(
    survey: &SurvInfo,
    z_exag: f32,
    ps: &PointSet3D,
    out: &mut InterpSceneGeometry,
) {
    let r = 0.018f32;
    let cross_r = 0.032f32;
    // Octahedron vertex offsets & 8 triangular faces
    let offsets = [
        Vec3::new(r, 0.0, 0.0),
        Vec3::new(-r, 0.0, 0.0),
        Vec3::new(0.0, r, 0.0),
        Vec3::new(0.0, -r, 0.0),
        Vec3::new(0.0, 0.0, r),
        Vec3::new(0.0, 0.0, -r),
    ];
    let faces: [[usize; 3]; 8] = [
        [2, 4, 0],
        [2, 0, 5],
        [2, 5, 1],
        [2, 1, 4],
        [3, 0, 4],
        [3, 5, 0],
        [3, 1, 5],
        [3, 4, 1],
    ];

    for pt in &ps.points {
        let center = grid_to_scene(survey, pt.il_f, pt.xl_f, pt.z_f, z_exag);
        let base = out.mesh_vertices.len() as u32;
        for &off in &offsets {
            out.mesh_vertices.push(InterpMeshVertex {
                pos: (center + off).to_array(),
                normal: off.normalize_or_zero().to_array(),
                color: ps.color,
            });
        }
        for [a, b, c] in faces {
            out.mesh_indices
                .extend_from_slice(&[base + a as u32, base + b as u32, base + c as u32]);
        }
        // Subtle glowing 3D crosshair lines so point stays readable even when intersecting slices
        for axis in [Vec3::X * cross_r, Vec3::Y * cross_r, Vec3::Z * cross_r] {
            out.line_vertices.push(InterpLineVertex {
                pos: (center - axis).to_array(),
                color: ps.color,
            });
            out.line_vertices.push(InterpLineVertex {
                pos: (center + axis).to_array(),
                color: ps.color,
            });
        }
    }
}

/// Emit exposed exterior faces of a 3D connected-component `Geobody3D` as a lit solid 3D mesh.
fn append_geobody_geometry(
    survey: &SurvInfo,
    z_exag: f32,
    body: &Geobody3D,
    out: &mut InterpSceneGeometry,
) {
    if body.voxels.is_empty() {
        return;
    }
    // Cap voxel shell emission gracefully for ultra-dense anomalies by keeping every voxel up to 35k
    let stride = (body.voxels.len() / 35_000).max(1);
    let occupied: HashSet<[u32; 3]> = body.voxels.iter().copied().collect();

    let p000 = grid_to_scene(survey, 0.0, 0.0, 0.0, z_exag);
    let p_di = grid_to_scene(survey, 1.0, 0.0, 0.0, z_exag) - p000;
    let p_dx = grid_to_scene(survey, 0.0, 1.0, 0.0, z_exag) - p000;
    let p_dz = grid_to_scene(survey, 0.0, 0.0, 1.0, z_exag) - p000;
    let hi = p_di * 0.52;
    let hx = p_dx * 0.52;
    let hz = p_dz * 0.52;

    let n_di = p_di.normalize_or_zero();
    let n_dx = p_dx.normalize_or_zero();
    let n_dz = p_dz.normalize_or_zero();

    // 6 face descriptors: (neighbor delta, outward normal, 4 quad corner offsets)
    let faces: [([i32; 3], Vec3, [Vec3; 4]); 6] = [
        ([1, 0, 0], n_di, [hi - hx - hz, hi + hx - hz, hi + hx + hz, hi - hx + hz]),
        ([-1, 0, 0], -n_di, [-hi - hx - hz, -hi - hx + hz, -hi + hx + hz, -hi + hx - hz]),
        ([0, 1, 0], n_dx, [-hi + hx - hz, -hi + hx + hz, hi + hx + hz, hi + hx - hz]),
        ([0, -1, 0], -n_dx, [-hi - hx - hz, hi - hx - hz, hi - hx + hz, -hi - hx + hz]),
        ([0, 0, 1], n_dz, [-hi - hx + hz, hi - hx + hz, hi + hx + hz, -hi + hx + hz]),
        ([0, 0, -1], -n_dz, [-hi - hx - hz, -hi + hx - hz, hi + hx - hz, hi - hx - hz]),
    ];

    for &[il, xl, z] in body.voxels.iter().step_by(stride) {
        let center = grid_to_scene(survey, il as f32, xl as f32, z as f32, z_exag);
        for &(delta, normal, corners) in &faces {
            let ni = il as i32 + delta[0];
            let nx = xl as i32 + delta[1];
            let nz = z as i32 + delta[2];
            let has_neighbor = ni >= 0
                && nx >= 0
                && nz >= 0
                && occupied.contains(&[ni as u32, nx as u32, nz as u32]);
            if has_neighbor {
                continue;
            }
            let base = out.mesh_vertices.len() as u32;
            for c_off in corners {
                out.mesh_vertices.push(InterpMeshVertex {
                    pos: (center + c_off).to_array(),
                    normal: normal.to_array(),
                    color: body.color,
                });
            }
            out.mesh_indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
}

fn append_polygon_geometry(
    survey: &SurvInfo,
    z_exag: f32,
    poly: &Polygon3D,
    out: &mut InterpSceneGeometry,
) {
    let n = poly.vertices.len();
    if n == 0 {
        return;
    }
    let pts: Vec<Vec3> = poly
        .vertices
        .iter()
        .map(|&[il, xl, z]| grid_to_scene(survey, il, xl, z, z_exag))
        .collect();
    let line_col = [poly.color[0], poly.color[1], poly.color[2], 1.0];
    let fill_col = [poly.color[0], poly.color[1], poly.color[2], (poly.color[3] * 0.42).clamp(0.18, 0.55)];

    // Crisp outline segments
    if n >= 2 {
        let segs = if poly.closed && n >= 3 { n } else { n - 1 };
        for i in 0..segs {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            out.line_vertices.push(InterpLineVertex {
                pos: a.to_array(),
                color: line_col,
            });
            out.line_vertices.push(InterpLineVertex {
                pos: b.to_array(),
                color: line_col,
            });
        }
    }

    // Small 3D crosshairs at vertices
    let r = 0.015;
    for &p in &pts {
        for axis in [Vec3::X * r, Vec3::Y * r, Vec3::Z * r] {
            out.line_vertices.push(InterpLineVertex {
                pos: (p - axis).to_array(),
                color: line_col,
            });
            out.line_vertices.push(InterpLineVertex {
                pos: (p + axis).to_array(),
                color: line_col,
            });
        }
    }

    // Concave-safe ear-clipped translucent fill mesh when closed & filled
    if poly.closed && poly.filled && n >= 3 {
        let (normal, tris) = triangulate_polygon_3d(&pts);
        if !tris.is_empty() {
            let base = out.mesh_vertices.len() as u32;
            for &p in &pts {
                out.mesh_vertices.push(InterpMeshVertex {
                    pos: p.to_array(),
                    normal: normal.to_array(),
                    color: fill_col,
                });
            }
            for [a, b, c] in tris {
                out.mesh_indices.extend_from_slice(&[
                    base + a as u32,
                    base + b as u32,
                    base + c as u32,
                ]);
            }
        }
    }
}

fn append_interp_grid_box_geometry(
    survey: &SurvInfo,
    z_exag: f32,
    reg: InterpGridRegion,
    out: &mut InterpSceneGeometry,
) {
    let reg = reg.clamped(survey.n_il(), survey.n_xl(), survey.n_z());
    let il0 = reg.il_min as f32;
    let il1 = reg.il_max as f32;
    let xl0 = reg.xl_min as f32;
    let xl1 = reg.xl_max as f32;
    let z0 = reg.z_min as f32;
    let z1 = reg.z_max as f32;

    let c = [
        grid_to_scene(survey, il0, xl0, z0, z_exag), // 0
        grid_to_scene(survey, il1, xl0, z0, z_exag), // 1
        grid_to_scene(survey, il1, xl1, z0, z_exag), // 2
        grid_to_scene(survey, il0, xl1, z0, z_exag), // 3
        grid_to_scene(survey, il0, xl0, z1, z_exag), // 4
        grid_to_scene(survey, il1, xl0, z1, z_exag), // 5
        grid_to_scene(survey, il1, xl1, z1, z_exag), // 6
        grid_to_scene(survey, il0, xl1, z1, z_exag), // 7
    ];
    let box_col = [0.22, 0.88, 1.0, 0.95];
    let edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    for (a, b) in edges {
        out.line_vertices.push(InterpLineVertex {
            pos: c[a].to_array(),
            color: box_col,
        });
        out.line_vertices.push(InterpLineVertex {
            pos: c[b].to_array(),
            color: box_col,
        });
    }

    // Draw subtle mid-Z grid lattice lines when coarse stepping is configured
    let z_mid = 0.5 * (z0 + z1);
    let lattice_col = [0.22, 0.88, 1.0, 0.42];
    let il_step = reg.il_step.max(((reg.il_max - reg.il_min) / 10).max(1));
    let xl_step = reg.xl_step.max(((reg.xl_max - reg.xl_min) / 10).max(1));
    let mut il = reg.il_min + il_step;
    while il < reg.il_max {
        let a = grid_to_scene(survey, il as f32, xl0, z_mid, z_exag);
        let b = grid_to_scene(survey, il as f32, xl1, z_mid, z_exag);
        out.line_vertices.push(InterpLineVertex { pos: a.to_array(), color: lattice_col });
        out.line_vertices.push(InterpLineVertex { pos: b.to_array(), color: lattice_col });
        il += il_step;
    }
    let mut xl = reg.xl_min + xl_step;
    while xl < reg.xl_max {
        let a = grid_to_scene(survey, il0, xl as f32, z_mid, z_exag);
        let b = grid_to_scene(survey, il1, xl as f32, z_mid, z_exag);
        out.line_vertices.push(InterpLineVertex { pos: a.to_array(), color: lattice_col });
        out.line_vertices.push(InterpLineVertex { pos: b.to_array(), color: lattice_col });
        xl += xl_step;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geobody::extract_geobodies;
    use seis_core::{RangeStep, VolumeBrick, ZDomain, ZRange};

    #[test]
    fn geobody_mesh_emits_only_exposed_exterior_faces() {
        let survey = SurvInfo {
            name: "MeshTest".into(),
            inline: RangeStep::new(1, 8, 1),
            crossline: RangeStep::new(1, 8, 1),
            z: ZRange::new(0.0, 4.0, 8),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut brick = VolumeBrick::zeros(8, 8, 8);
        // 2x2x2 solid cube = 8 voxels -> exactly 24 exterior faces -> 48 triangles -> 144 indices
        for il in 2..4 {
            for xl in 2..4 {
                for z in 2..4 {
                    brick.set(il, xl, z, 5.0);
                }
            }
        }
        let bodies = extract_geobodies(&brick, &survey, 3.0, true, 1, 4, "test");
        assert_eq!(bodies.len(), 1);
        let geom = build_interp_geometry_with_geobodies(&survey, 1.0, &[], 5.0, &[], &[], &[], &bodies);
        assert_eq!(geom.mesh_indices.len(), 24 * 6);
        assert_eq!(geom.mesh_vertices.len(), 24 * 4);
    }
}
