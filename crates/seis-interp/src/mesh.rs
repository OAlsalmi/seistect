use std::collections::{HashMap, HashSet};

use glam::Vec3;
use rayon::prelude::*;
use seis_core::{ColormapPreset, SliceAxis, SurvInfo};

use crate::fault::{FaultGridMesh, FaultSurface};
use crate::geobody::Geobody3D;
use crate::horizon::{Horizon3D, HorizonColorMode, InterpGridRegion};
use crate::pointset::PointSet3D;
use crate::polygon::{Polygon3D, triangulate_polygon_3d};
use crate::structure::{
    GeologicalStructure, GeometryRef, HighlightState, HighlightVisual, StructureRenderMode,
};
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

/// 3D polygon visual presentation style inside the 3D volume viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PolygonStyle3D {
    /// Sleek 3D boundary perimeter ribbon/tube only (zero translucent interior slab).
    Outline,
    /// Crisp 3D boundary tube + whisper-subtle glass tint (`~13%` alpha) on standalone planar
    /// polygons (automatically outline-only when duplicating a visible 3D geobody or strongly curved).
    #[default]
    SubtleTint,
    /// Crisp 3D boundary tube + stronger translucent interior tint (`~28%` alpha) on planar polygons.
    Filled,
}

impl PolygonStyle3D {
    pub fn label(self) -> &'static str {
        match self {
            Self::Outline => "Rim",
            Self::SubtleTint => "Tint",
            Self::Filled => "Fill",
        }
    }

    pub fn cycle_next(self) -> Self {
        match self {
            Self::Outline => Self::SubtleTint,
            Self::SubtleTint => Self::Filled,
            Self::Filled => Self::Outline,
        }
    }
}

/// Visual quality & slice-clipping options for [`build_interp_geometry_studio`].
#[derive(Debug, Clone)]
pub struct MeshBuildOptions {
    /// Active `(il_idx, xl_idx, z_idx)` and `(show_il, show_xl, show_z)` for crisp 3D intersection curves.
    pub active_slices: Option<([usize; 3], [bool; 3])>,
    /// Emit glowing 3D horizon & geobody intersection contours directly on active seismic slices.
    pub show_slice_intersections: bool,
    /// Render 3D colored Gamma Ray / well log ribbons projected along deviated wellbores.
    pub show_well_log_ribbons: bool,
    /// Optional live Agent scan ROI `[min, max]` rendered as a bright cyan activity frame in 3D.
    pub agent_scan_roi: Option<([usize; 3], [usize; 3])>,
    /// 3D polygon display mode (`Outline`, `SubtleTint`, or `Filled`).
    pub polygon_style_3d: PolygonStyle3D,
    /// Global horizon surface opacity multiplier `[0.18..=1.0]` (`< 0.85` renders Fresnel glass horizons).
    pub horizon_opacity: f32,
    /// Show subtle corner ROI brackets on unhighlighted ROI-only local structures (regional full-cube
    /// zone boxes are always suppressed unless explicitly spotlighted).
    pub show_roi_brackets: bool,
    /// Optional horizon name (or `"*"` for any horizon with `prev_z_grid`) to render in live
    /// signed ΔZ surface diff mode (blue = pulled shallower, silver = unchanged, red = deeper)
    /// overlaid with a crisp translucent ghost wireframe of the previous surface.
    pub show_horizon_diff: Option<String>,
}

impl Default for MeshBuildOptions {
    fn default() -> Self {
        Self {
            active_slices: None,
            show_slice_intersections: true,
            show_well_log_ribbons: true,
            agent_scan_roi: None,
            polygon_style_3d: PolygonStyle3D::SubtleTint,
            horizon_opacity: 1.0,
            show_roi_brackets: false,
            show_horizon_diff: None,
        }
    }
}

/// Build the unified 3D interpretation scene with live [`HighlightState`] spotlighting.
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
    build_interp_geometry_studio(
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
        structures,
        highlight,
        MeshBuildOptions::default(),
    )
}

/// Maximum per-axis display resolution for 3D horizon triangulation.
/// Surveys `<= 320` per side render 1:1; ultra-large `1024×1024` surveys stride smoothly
/// (`~342×342`, ~9× fewer triangles & ~50× faster fairing) while reaching exact survey edges.
const MAX_HORIZON_DISPLAY_DIM: usize = 320;

/// Append all vertices, shifted indices, and line segments from `src` into `dst`.
fn extend_scene_geometry(dst: &mut InterpSceneGeometry, src: &InterpSceneGeometry) {
    let base = dst.mesh_vertices.len() as u32;
    dst.mesh_vertices.extend_from_slice(&src.mesh_vertices);
    dst.mesh_indices
        .extend(src.mesh_indices.iter().map(|&idx| base + idx));
    dst.line_vertices.extend_from_slice(&src.line_vertices);
}

#[inline]
fn fnv_u64(hash: &mut u64, val: u64) {
    *hash ^= val;
    *hash = hash.wrapping_mul(0x100000001b3);
}

fn survey_geom_fingerprint(survey: &SurvInfo, z_exag: f32) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    fnv_u64(&mut h, survey.n_il() as u64);
    fnv_u64(&mut h, survey.n_xl() as u64);
    fnv_u64(&mut h, survey.n_z() as u64);
    fnv_u64(&mut h, survey.inline_bin_size.to_bits() as u64);
    fnv_u64(&mut h, survey.crossline_bin_size.to_bits() as u64);
    fnv_u64(&mut h, survey.z.step.to_bits() as u64);
    fnv_u64(&mut h, z_exag.to_bits() as u64);
    h
}

fn horizon_mesh_key(survey_fp: u64, horizon: &Horizon3D, max_tear: f32) -> u64 {
    let mut h = survey_fp;
    fnv_u64(&mut h, horizon.n_il as u64);
    fnv_u64(&mut h, horizon.n_xl as u64);
    fnv_u64(&mut h, max_tear.to_bits() as u64);
    fnv_u64(&mut h, horizon.effective_color_mode() as u64);
    for c in horizon.color {
        fnv_u64(&mut h, c.to_bits() as u64);
    }
    fnv_u64(&mut h, horizon.seeds.len() as u64);
    for s in &horizon.seeds {
        fnv_u64(&mut h, s.il_idx as u64);
        fnv_u64(&mut h, s.xl_idx as u64);
        fnv_u64(&mut h, s.z_idx.to_bits() as u64);
    }
    let len = horizon.z_grid.len();
    fnv_u64(&mut h, len as u64);
    let step = (len / 256).max(1);
    for &v in horizon.z_grid.iter().step_by(step) {
        fnv_u64(&mut h, if v.is_finite() { v.to_bits() as u64 } else { 0x7fc0_0000 });
    }
    if horizon.effective_color_mode() == HorizonColorMode::AmplitudeDraped {
        let alen = horizon.draped_attr.len();
        fnv_u64(&mut h, alen as u64);
        let astep = (alen / 128).max(1);
        for &v in horizon.draped_attr.iter().step_by(astep) {
            fnv_u64(&mut h, if v.is_finite() { v.to_bits() as u64 } else { 0x7fc0_0000 });
        }
    }
    h
}

fn fault_mesh_key(survey_fp: u64, fault: &FaultSurface) -> u64 {
    let mut h = survey_fp;
    for c in fault.color {
        fnv_u64(&mut h, c.to_bits() as u64);
    }
    fnv_u64(&mut h, fault.sticks.len() as u64);
    for st in &fault.sticks {
        fnv_u64(&mut h, st.points.len() as u64);
        for p in &st.points {
            fnv_u64(&mut h, p[0].to_bits() as u64);
            fnv_u64(&mut h, p[1].to_bits() as u64);
            fnv_u64(&mut h, p[2].to_bits() as u64);
        }
    }
    h
}

fn geobody_mesh_key(survey_fp: u64, body: &Geobody3D) -> u64 {
    let mut h = survey_fp;
    fnv_u64(&mut h, body.id as u64);
    for c in body.color {
        fnv_u64(&mut h, c.to_bits() as u64);
    }
    let len = body.voxels.len();
    fnv_u64(&mut h, len as u64);
    let runs = body.voxels.runs();
    let step = (runs.len() / 128).max(1);
    for r in runs.iter().step_by(step) {
        fnv_u64(
            &mut h,
            ((r.il as u64) << 44)
                ^ ((r.xl as u64) << 24)
                ^ ((r.z_start as u64) << 12)
                ^ (r.z_len as u64),
        );
    }
    h
}

/// Persistent per-object 3D interpretation mesh cache (owned by the background `RenderWorker`).
///
/// Caches expensive triangulations (Taubin-faired horizons, Surface Nets geobodies, and
/// Catmull-Rom lofted faults + `FaultGridMesh`) keyed by content fingerprint so toggling
/// visibility, spotlighting structures, or scrubbing 3D slices never re-triangulates unchanged
/// objects.
#[derive(Default)]
pub struct InterpMeshCache {
    horizons: HashMap<u64, InterpSceneGeometry>,
    faults: HashMap<u64, (InterpSceneGeometry, Option<FaultGridMesh>)>,
    geobodies: HashMap<u64, InterpSceneGeometry>,
}

impl InterpMeshCache {
    pub fn clear(&mut self) {
        self.horizons.clear();
        self.faults.clear();
        self.geobodies.clear();
    }

    /// Build static 3D interpretation geometry (everything except dynamic slice-intersection curves,
    /// unless `opts.show_slice_intersections` is explicitly enabled), reusing cached per-object
    /// meshes and pruning stale entries automatically.
    #[allow(clippy::too_many_arguments)]
    pub fn build_studio_geometry(
        &mut self,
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
        opts: MeshBuildOptions,
    ) -> InterpSceneGeometry {
        let sfp = survey_geom_fingerprint(survey, z_exaggeration);
        let mut live_h_keys: HashSet<u64> = HashSet::with_capacity(horizons.len());
        let mut live_f_keys: HashSet<u64> = HashSet::with_capacity(faults.len());
        let mut live_g_keys: HashSet<u64> = HashSet::with_capacity(geobodies.len());

        // 1. Ensure cached meshes exist for every visible horizon / fault / geobody
        let mut h_keys: Vec<Option<u64>> = Vec::with_capacity(horizons.len());
        for h in horizons {
            if h.visible {
                let key = horizon_mesh_key(sfp, h, max_fault_tear);
                live_h_keys.insert(key);
                self.horizons.entry(key).or_insert_with(|| {
                    let mut g = InterpSceneGeometry::default();
                    append_horizon_mesh(survey, z_exaggeration, h, max_fault_tear, &mut g);
                    g
                });
                h_keys.push(Some(key));
            } else {
                h_keys.push(None);
            }
        }

        let mut f_keys: Vec<Option<u64>> = Vec::with_capacity(faults.len());
        for f in faults {
            if f.visible {
                let key = fault_mesh_key(sfp, f);
                live_f_keys.insert(key);
                self.faults.entry(key).or_insert_with(|| {
                    let loft = f.build_grid_mesh(8, 24);
                    let mut g = InterpSceneGeometry::default();
                    append_fault_geometry_with_loft(
                        survey,
                        z_exaggeration,
                        f,
                        loft.as_ref(),
                        &mut g,
                    );
                    (g, loft)
                });
                f_keys.push(Some(key));
            } else {
                f_keys.push(None);
            }
        }

        let mut g_keys: Vec<Option<u64>> = Vec::with_capacity(geobodies.len());
        for gb in geobodies {
            if gb.visible {
                let key = geobody_mesh_key(sfp, gb);
                live_g_keys.insert(key);
                self.geobodies.entry(key).or_insert_with(|| {
                    let mut g = InterpSceneGeometry::default();
                    append_geobody_geometry(survey, z_exaggeration, gb, &mut g);
                    g
                });
                g_keys.push(Some(key));
            } else {
                g_keys.push(None);
            }
        }

        // Keep cache bounded cleanly to live objects (plus retain hidden keys only if small)
        if self.horizons.len() > live_h_keys.len() + 16 {
            self.horizons.retain(|k, _| live_h_keys.contains(k));
        }
        if self.faults.len() > live_f_keys.len() + 32 {
            self.faults.retain(|k, _| live_f_keys.contains(k));
        }
        if self.geobodies.len() > live_g_keys.len() + 16 {
            self.geobodies.retain(|k, _| live_g_keys.contains(k));
        }

        // 2. Stitch cached geometries + apply lightweight per-structure style & spotlighting
        let mut out = InterpSceneGeometry::default();
        let spotlight = highlight.is_spotlight_active();

        let hor_op = opts.horizon_opacity.clamp(0.18, 1.0);
        for (h, key_opt) in horizons.iter().zip(h_keys.iter()) {
            let diff_requested = opts.show_horizon_diff.as_deref().is_some_and(|target| {
                target == "*" || target.eq_ignore_ascii_case(&h.name)
            });
            if diff_requested
                && h.visible
                && let Some(prev_z) = h.prev_z_grid.as_ref()
                && prev_z.len() == h.z_grid.len()
            {
                append_horizon_diff_geometry(
                    survey,
                    z_exaggeration,
                    h,
                    prev_z,
                    max_fault_tear,
                    hor_op,
                    &mut out,
                );
                continue;
            }
            if let Some(key) = key_opt
                && let Some(cached) = self.horizons.get(key)
            {
                let m0 = out.mesh_vertices.len();
                let mi0 = out.mesh_indices.len();
                let l0 = out.line_vertices.len();
                extend_scene_geometry(&mut out, cached);
                if hor_op < 0.99 {
                    for v in &mut out.mesh_vertices[m0..] {
                        v.color[3] = (v.color[3] * hor_op).clamp(0.14, 0.985);
                    }
                }
                let gref = GeometryRef::Horizon(h.name.clone());
                apply_structure_style_to_range(&mut out, m0, mi0, l0, &gref, structures);
                if spotlight {
                    let vis = highlight.visual_for_member(&gref, structures);
                    apply_highlight_to_range(&mut out, m0, l0, vis);
                }
            }
        }

        for (f, key_opt) in faults.iter().zip(f_keys.iter()) {
            if let Some(key) = key_opt
                && let Some((cached, _)) = self.faults.get(key)
            {
                let m0 = out.mesh_vertices.len();
                let mi0 = out.mesh_indices.len();
                let l0 = out.line_vertices.len();
                extend_scene_geometry(&mut out, cached);
                let cutoff_col = [
                    (f.color[0] * 0.72 + 0.28).min(1.0),
                    (f.color[1] * 0.72 + 0.28).min(1.0),
                    (f.color[2] * 0.72 + 0.28).min(1.0),
                    1.0,
                ];
                for h in horizons {
                    if !h.visible {
                        continue;
                    }
                    if let Some(cutoff) = crate::fault::intersect_fault_with_horizon(f, h, survey) {
                        let lift = Vec3::Y * 0.0020;
                        let pts: Vec<Vec3> = cutoff
                            .trace_points
                            .iter()
                            .map(|p| {
                                grid_to_scene(survey, p[0], p[1], p[2], z_exag_val(z_exaggeration))
                                    + lift
                            })
                            .collect();
                        append_polyline_tube(&pts, 0.0017, 6, cutoff_col, &mut out);
                    }
                }
                let gref = GeometryRef::Fault(f.name.clone());
                apply_structure_style_to_range(&mut out, m0, mi0, l0, &gref, structures);
                if spotlight {
                    let vis = highlight.visual_for_member(&gref, structures);
                    apply_highlight_to_range(&mut out, m0, l0, vis);
                }
            }
        }

        for w in wells {
            if w.visible {
                append_well_geometry(survey, z_exaggeration, w, &mut out);
                if opts.show_well_log_ribbons {
                    append_well_log_ribbon(survey, z_exaggeration, w, &mut out);
                }
            }
        }
        for ps in point_sets {
            if ps.visible {
                let m0 = out.mesh_vertices.len();
                let mi0 = out.mesh_indices.len();
                let l0 = out.line_vertices.len();
                append_pointset_geometry(survey, z_exaggeration, ps, &mut out);
                let gref = GeometryRef::PointSet(ps.name.clone());
                apply_structure_style_to_range(&mut out, m0, mi0, l0, &gref, structures);
                if spotlight {
                    let vis = highlight.visual_for_member(&gref, structures);
                    apply_highlight_to_range(&mut out, m0, l0, vis);
                }
            }
        }
        for (gb, key_opt) in geobodies.iter().zip(g_keys.iter()) {
            if let Some(key) = key_opt
                && let Some(cached) = self.geobodies.get(key)
            {
                let m0 = out.mesh_vertices.len();
                let mi0 = out.mesh_indices.len();
                let l0 = out.line_vertices.len();
                extend_scene_geometry(&mut out, cached);
                let gref = GeometryRef::Geobody(gb.name.clone());
                apply_structure_style_to_range(&mut out, m0, mi0, l0, &gref, structures);
                if spotlight {
                    let vis = highlight.visual_for_member(&gref, structures);
                    apply_highlight_to_range(&mut out, m0, l0, vis);
                }
            }
        }
        // Track visible geobody names so polygons belonging to a structure that ALREADY displays
        // a 3D geobody (e.g. Channel Margin + Channel Body, Carbonate Mound Outline + Mound Body)
        // automatically render as sleek 3D contour collars instead of redundant flat filled sheets.
        let visible_geobody_names: HashSet<&str> = geobodies
            .iter()
            .filter(|g| g.visible)
            .map(|g| g.name.as_str())
            .collect();

        for poly in polygons {
            if poly.visible {
                let m0 = out.mesh_vertices.len();
                let mi0 = out.mesh_indices.len();
                let l0 = out.line_vertices.len();
                let gref = GeometryRef::Polygon(poly.name.clone());
                let duplicates_visible_geobody = structures.iter().any(|st| {
                    st.visible
                        && st.members.contains(&gref)
                        && st.members.iter().any(|m| {
                            matches!(m, GeometryRef::Geobody(gn) if visible_geobody_names.contains(gn.as_str()))
                        })
                });
                append_polygon_geometry(
                    survey,
                    z_exaggeration,
                    poly,
                    opts.polygon_style_3d,
                    duplicates_visible_geobody,
                    &mut out,
                );
                apply_structure_style_to_range(&mut out, m0, mi0, l0, &gref, structures);
                if spotlight {
                    let vis = highlight.visual_for_member(&gref, structures);
                    apply_highlight_to_range(&mut out, m0, l0, vis);
                }
            }
        }

        if opts.show_slice_intersections
            && let Some((slice_idx, slice_vis)) = opts.active_slices
        {
            let slice_geom = self.build_slice_intersections(
                survey,
                z_exaggeration,
                horizons,
                faults,
                geobodies,
                max_fault_tear,
                slice_idx,
                slice_vis,
            );
            extend_scene_geometry(&mut out, &slice_geom);
        }

        append_structure_overlays(
            survey,
            z_exaggeration,
            structures,
            highlight,
            opts.agent_scan_roi,
            interp_grid_box,
            opts.show_roi_brackets,
            &mut out,
        );
        out
    }

    /// Ultra-fast `< 1 ms` dynamic builder for 3D slice-intersection curves & tubes ONLY,
    /// reusing cached lofted `FaultGridMesh`es without touching any horizon/geobody meshes!
    #[allow(clippy::too_many_arguments)]
    pub fn build_slice_intersections(
        &mut self,
        survey: &SurvInfo,
        z_exaggeration: f32,
        horizons: &[Horizon3D],
        faults: &[FaultSurface],
        geobodies: &[Geobody3D],
        max_tear: f32,
        slice_idx: [usize; 3],
        slice_vis: [bool; 3],
    ) -> InterpSceneGeometry {
        let sfp = survey_geom_fingerprint(survey, z_exaggeration);
        let mut fault_lofts: Vec<Option<FaultGridMesh>> = Vec::with_capacity(faults.len());
        for f in faults {
            if !f.visible {
                fault_lofts.push(None);
                continue;
            }
            let key = fault_mesh_key(sfp, f);
            let loft = if let Some((_, cached_loft)) = self.faults.get(&key) {
                cached_loft.clone()
            } else {
                let l = f.build_grid_mesh(8, 24);
                let mut g = InterpSceneGeometry::default();
                append_fault_geometry_with_loft(survey, z_exaggeration, f, l.as_ref(), &mut g);
                self.faults.insert(key, (g, l.clone()));
                l
            };
            fault_lofts.push(loft);
        }
        let mut out = InterpSceneGeometry::default();
        append_slice_intersection_curves_with_lofts(
            survey,
            z_exaggeration,
            horizons,
            faults,
            &fault_lofts,
            geobodies,
            max_tear,
            slice_idx,
            slice_vis,
            &mut out,
        );
        out
    }
}

/// Standalone fast builder for 3D slice-intersection curves & tubes only (without rebuilding
/// horizons, faults, or geobodies).
#[allow(clippy::too_many_arguments)]
pub fn build_slice_intersections_geometry(
    survey: &SurvInfo,
    z_exaggeration: f32,
    horizons: &[Horizon3D],
    faults: &[FaultSurface],
    geobodies: &[Geobody3D],
    max_tear: f32,
    slice_idx: [usize; 3],
    slice_vis: [bool; 3],
) -> InterpSceneGeometry {
    let fault_lofts: Vec<Option<FaultGridMesh>> = faults
        .iter()
        .map(|f| if f.visible { f.build_grid_mesh(8, 24) } else { None })
        .collect();
    let mut out = InterpSceneGeometry::default();
    append_slice_intersection_curves_with_lofts(
        survey,
        z_exaggeration,
        horizons,
        faults,
        &fault_lofts,
        geobodies,
        max_tear,
        slice_idx,
        slice_vis,
        &mut out,
    );
    out
}

/// Studio-grade 3D interpretation mesh builder supporting:
/// - Per-structure `opacity`, `color`, and `Solid | Glass | Wireframe` render modes,
/// - Spotlight boosting & soft dimming across all geological structures,
/// - Crisp 3D intersection contours where horizons & geobodies cut active seismic slices,
/// - 3D well-log ribbons projected along deviated boreholes, and
/// - Live Agent scan ROI overlay frame.
#[allow(clippy::too_many_arguments)]
pub fn build_interp_geometry_studio(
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
    opts: MeshBuildOptions,
) -> InterpSceneGeometry {
    let mut cache = InterpMeshCache::default();
    cache.build_studio_geometry(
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
        structures,
        highlight,
        opts,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_structure_overlays(
    survey: &SurvInfo,
    z_exaggeration: f32,
    structures: &[GeologicalStructure],
    highlight: &HighlightState,
    agent_scan_roi: Option<([usize; 3], [usize; 3])>,
    interp_grid_box: Option<InterpGridRegion>,
    show_roi_brackets: bool,
    out: &mut InterpSceneGeometry,
) {
    let spotlight = highlight.is_spotlight_active();
    let n_il_f = survey.n_il().max(1) as f32;
    let n_xl_f = survey.n_xl().max(1) as f32;
    // Render crisp 3D spotlight corner brackets & ROI frames ONLY for explicitly highlighted
    // structures (or compact local ROI-only structures when `show_roi_brackets` is enabled).
    // Never wrap survey-spanning regional stratigraphic zone boxes (`Polygonal Fault Tier`,
    // `Clinoform Package`) around the cube perimeter unless explicitly spotlighted!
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
        let il_frac = (st.roi_max[0].saturating_sub(st.roi_min[0]) + 1) as f32 / n_il_f;
        let xl_frac = (st.roi_max[1].saturating_sub(st.roi_min[1]) + 1) as f32 / n_xl_f;
        let is_survey_spanning_zone = il_frac > 0.55 && xl_frac > 0.55;
        if is_hl || (show_roi_brackets && !has_mesh_member && !is_survey_spanning_zone) {
            let alpha = if is_hl {
                1.0
            } else if spotlight {
                highlight.dim_opacity.clamp(0.12, 0.35)
            } else {
                0.72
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
            append_structure_roi_brackets(
                survey,
                z_exaggeration,
                st.roi_min,
                st.roi_max,
                col,
                is_hl,
                out,
            );
        }
    }

    if let Some((scan_min, scan_max)) = agent_scan_roi {
        append_structure_roi_brackets(
            survey,
            z_exaggeration,
            scan_min,
            scan_max,
            [0.22, 0.92, 1.0, 0.98],
            true,
            out,
        );
    }
    if let Some(grid_box) = interp_grid_box {
        append_interp_grid_box_geometry(survey, z_exaggeration, grid_box, out);
    }
}

/// Apply owning [`GeologicalStructure`]'s custom opacity & `Solid | Glass | Wireframe` style.
fn apply_structure_style_to_range(
    out: &mut InterpSceneGeometry,
    mesh_v0: usize,
    mesh_i0: usize,
    line_v0: usize,
    member: &GeometryRef,
    structures: &[GeologicalStructure],
) {
    let Some(st) = structures
        .iter()
        .find(|s| s.visible && s.members.contains(member))
    else {
        return;
    };

    let op = st.opacity.clamp(0.10, 1.0);
    if op < 0.995 {
        for v in &mut out.mesh_vertices[mesh_v0..] {
            v.color[3] = (v.color[3] * op).clamp(0.08, 1.0);
        }
        for v in &mut out.line_vertices[line_v0..] {
            v.color[3] = (v.color[3] * op).clamp(0.12, 1.0);
        }
    }

    match st.render_mode {
        StructureRenderMode::Solid => {}
        StructureRenderMode::Glass => {
            // Semi-transparent glass shell so internal/flanking horizons & faults stay visible!
            for v in &mut out.mesh_vertices[mesh_v0..] {
                v.color[3] = (v.color[3] * 0.36).clamp(0.14, 0.42);
            }
        }
        StructureRenderMode::Wireframe => {
            // Emit clean wireframe edges from emitted triangles + whisper-faint ghost fill
            let wire_col = [
                (st.color[0] * 0.8 + 0.2).min(1.0),
                (st.color[1] * 0.8 + 0.2).min(1.0),
                (st.color[2] * 0.8 + 0.2).min(1.0),
                (0.88 * op).clamp(0.25, 0.95),
            ];
            let mut seen_edges: HashSet<(u32, u32)> = HashSet::new();
            let tri_count = (out.mesh_indices.len().saturating_sub(mesh_i0)) / 3;
            let stride = (tri_count / 3_500).max(1);
            for (ti, tri) in out.mesh_indices[mesh_i0..].chunks_exact(3).enumerate() {
                if ti % stride != 0 {
                    continue;
                }
                for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                    let key = if a < b { (a, b) } else { (b, a) };
                    if seen_edges.insert(key) {
                        let pa = out.mesh_vertices[a as usize].pos;
                        let pb = out.mesh_vertices[b as usize].pos;
                        out.line_vertices.push(InterpLineVertex {
                            pos: pa,
                            color: wire_col,
                        });
                        out.line_vertices.push(InterpLineVertex {
                            pos: pb,
                            color: wire_col,
                        });
                    }
                }
            }
            for v in &mut out.mesh_vertices[mesh_v0..] {
                v.color[3] = (v.color[3] * 0.12).clamp(0.05, 0.16);
            }
        }
    }

    // Blueprint / Draft Staging Visual Language for Proposed (unaccepted) Agent Findings:
    // Keep dense horizons & faults 100% free of interior triangle confetti; give compact Proposed
    // geobodies/anomalies a clean translucent blueprint-glass finish + luminous outline tint.
    if st.status == crate::structure::StructureStatus::Proposed {
        match member {
            GeometryRef::Geobody(_) => {
                for v in &mut out.mesh_vertices[mesh_v0..] {
                    v.color[3] = v.color[3].min(0.46 * op).clamp(0.16, 0.46);
                }
            }
            GeometryRef::Polygon(_) => {
                // Luminous cyan-tinted draft perimeter collar for unaccepted proposed outlines
                for v in &mut out.mesh_vertices[mesh_v0..] {
                    v.color[0] = (v.color[0] * 0.72 + 0.14).min(1.0);
                    v.color[1] = (v.color[1] * 0.72 + 0.24).min(1.0);
                    v.color[2] = (v.color[2] * 0.72 + 0.28).min(1.0);
                }
            }
            _ => {}
        }
    }
}

/// Render a modified [`Horizon3D`] in diverging signed ΔZ visual surface diff mode
/// (cyan-blue = pulled shallower, neutral silver = unchanged, red-amber = pushed deeper)
/// paired with a subtle translucent ghost wireframe of `prev_z_grid`.
#[allow(clippy::too_many_arguments)]
fn append_horizon_diff_geometry(
    survey: &SurvInfo,
    z_exag: f32,
    h: &Horizon3D,
    prev_z: &[f32],
    max_tear: f32,
    horizon_opacity: f32,
    out: &mut InterpSceneGeometry,
) {
    let n_il = h.n_il.min(survey.n_il());
    let n_xl = h.n_xl.min(survey.n_xl());
    if n_il < 2 || n_xl < 2 || h.z_grid.len() < n_il * n_xl || prev_z.len() < n_il * n_xl {
        return;
    }

    // Calibrate symmetric ΔZ color clip at p98 of |ΔZ| (min 0.5 samples).
    let mut abs_diffs = Vec::new();
    for i in 0..n_il {
        for x in 0..n_xl {
            let idx = i * h.n_xl + x;
            let nz = h.z_grid[idx];
            let oz = prev_z[idx];
            if nz.is_finite() && oz.is_finite() {
                let d = (nz - oz).abs();
                if d > 1e-4 {
                    abs_diffs.push(d);
                }
            }
        }
    }
    let clip_dz = if abs_diffs.is_empty() {
        1.0f32
    } else {
        abs_diffs.sort_by(|a, b| a.total_cmp(b));
        abs_diffs[((abs_diffs.len() as f32 * 0.98) as usize).min(abs_diffs.len() - 1)].max(0.5)
    };

    let dz_color = |dz: f32, alpha: f32| -> [f32; 4] {
        let t = (dz / clip_dz).clamp(-1.0, 1.0);
        if t.abs() < 0.04 {
            [0.72, 0.76, 0.82, alpha]
        } else if t > 0.0 {
            // Deeper (+ΔZ): silver -> vivid coral/red-orange
            let s = t;
            [
                0.76 + 0.22 * s,
                0.76 - 0.52 * s,
                0.78 - 0.62 * s,
                alpha,
            ]
        } else {
            // Shallower (-ΔZ): silver -> vivid electric cyan-blue
            let s = -t;
            [
                0.74 - 0.60 * s,
                0.78 + 0.14 * s,
                0.84 + 0.16 * s,
                alpha,
            ]
        }
    };

    let stride = ((n_il.max(n_xl)) / 180).max(1);
    let g_il = n_il.div_ceil(stride);
    let g_xl = n_xl.div_ceil(stride);
    let mut vmap = vec![u32::MAX; g_il * g_xl];
    let surf_alpha = (0.86 * horizon_opacity).clamp(0.32, 0.94);

    for gi in 0..g_il {
        let il = (gi * stride).min(n_il - 1);
        for gx in 0..g_xl {
            let xl = (gx * stride).min(n_xl - 1);
            let idx = il * h.n_xl + xl;
            let nz = h.z_grid[idx];
            if !nz.is_finite() {
                continue;
            }
            let oz = prev_z[idx];
            let dz = if oz.is_finite() { nz - oz } else { 0.0 };
            let pos = grid_to_scene(survey, il as f32, xl as f32, nz, z_exag_val(z_exag));
            let col = if oz.is_finite() {
                dz_color(dz, surf_alpha)
            } else {
                // Newly added cell: vivid emerald green
                [0.18, 0.90, 0.55, surf_alpha]
            };
            let vid = out.mesh_vertices.len() as u32;
            out.mesh_vertices.push(InterpMeshVertex {
                pos: pos.to_array(),
                normal: [0.0, 1.0, 0.0],
                color: col,
            });
            vmap[gi * g_xl + gx] = vid;
        }
    }

    let tear = max_tear.max(1.0) * stride as f32;
    for gi in 0..(g_il - 1) {
        let il0 = (gi * stride).min(n_il - 1);
        let il1 = ((gi + 1) * stride).min(n_il - 1);
        for gx in 0..(g_xl - 1) {
            let xl0 = (gx * stride).min(n_xl - 1);
            let xl1 = ((gx + 1) * stride).min(n_xl - 1);
            let a = vmap[gi * g_xl + gx];
            let b = vmap[gi * g_xl + (gx + 1)];
            let c = vmap[(gi + 1) * g_xl + gx];
            let d = vmap[(gi + 1) * g_xl + (gx + 1)];
            if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
                continue;
            }
            let za = h.z_grid[il0 * h.n_xl + xl0];
            let zb = h.z_grid[il0 * h.n_xl + xl1];
            let zc = h.z_grid[il1 * h.n_xl + xl0];
            let zd = h.z_grid[il1 * h.n_xl + xl1];
            let z_lo = za.min(zb).min(zc).min(zd);
            let z_hi = za.max(zb).max(zc).max(zd);
            if (z_hi - z_lo) > tear {
                continue;
            }
            out.mesh_indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }

    // Translucent ghost wireframe of previous horizon (`prev_z_grid`) on a crisp coarse lattice.
    let w_stride = (n_il.max(n_xl) / 28).max(1);
    let ghost_col = [0.92, 0.96, 1.0, 0.45];
    let lift = Vec3::Y * 0.0014;
    for il in (0..n_il).step_by(w_stride) {
        for xl in 0..(n_xl - 1) {
            let z0 = prev_z[il * h.n_xl + xl];
            let z1 = prev_z[il * h.n_xl + (xl + 1)];
            if z0.is_finite() && z1.is_finite() && (z1 - z0).abs() <= max_tear.max(1.5) {
                let p0 = grid_to_scene(survey, il as f32, xl as f32, z0, z_exag_val(z_exag)) + lift;
                let p1 = grid_to_scene(survey, il as f32, (xl + 1) as f32, z1, z_exag_val(z_exag)) + lift;
                out.line_vertices.push(InterpLineVertex { pos: p0.to_array(), color: ghost_col });
                out.line_vertices.push(InterpLineVertex { pos: p1.to_array(), color: ghost_col });
            }
        }
    }
    for xl in (0..n_xl).step_by(w_stride) {
        for il in 0..(n_il - 1) {
            let z0 = prev_z[il * h.n_xl + xl];
            let z1 = prev_z[(il + 1) * h.n_xl + xl];
            if z0.is_finite() && z1.is_finite() && (z1 - z0).abs() <= max_tear.max(1.5) {
                let p0 = grid_to_scene(survey, il as f32, xl as f32, z0, z_exag_val(z_exag)) + lift;
                let p1 = grid_to_scene(survey, (il + 1) as f32, xl as f32, z1, z_exag_val(z_exag)) + lift;
                out.line_vertices.push(InterpLineVertex { pos: p0.to_array(), color: ghost_col });
                out.line_vertices.push(InterpLineVertex { pos: p1.to_array(), color: ghost_col });
            }
        }
    }
}

/// Emit crisp glowing 3D intersection curves & tubes where horizons, faults and smooth geobodies
/// cut active seismic slices (reusing pre-lofted `FaultGridMesh`es for sub-millisecond scrubbing).
#[allow(clippy::too_many_arguments)]
fn append_slice_intersection_curves_with_lofts(
    survey: &SurvInfo,
    z_exag: f32,
    horizons: &[Horizon3D],
    faults: &[FaultSurface],
    fault_lofts: &[Option<FaultGridMesh>],
    geobodies: &[Geobody3D],
    max_tear: f32,
    slice_idx: [usize; 3],
    slice_vis: [bool; 3],
    out: &mut InterpSceneGeometry,
) {
    let [il_idx, xl_idx, z_idx] = slice_idx;
    let [show_il, show_xl, show_z] = slice_vis;
    let eps = 0.0028f32;

    // 1. Horizon intersections with active Inline & Crossline slices
    //    Use tear-preserving 1D visual fairing + slim 3D tubes so traces match smoothed horizon
    //    meshes cleanly with zero dotted Z-fighting!
    let smooth_1d_slice_z = |raw: &[Option<f32>], tear: f32| -> Vec<Option<f32>> {
        let n = raw.len();
        let mut cur: Vec<Option<f32>> = raw.to_vec();
        let mut nxt: Vec<Option<f32>> = vec![None; n];
        let lim = (tear * 0.72).max(0.25);
        for _ in 0..2 {
            for i in 0..n {
                let Some(zc) = cur[i] else {
                    nxt[i] = None;
                    continue;
                };
                let Some(rc) = raw[i] else {
                    nxt[i] = None;
                    continue;
                };
                let mut sum = zc * 2.0;
                let mut w = 2.0f32;
                if i > 0
                    && let (Some(zl), Some(rl)) = (cur[i - 1], raw[i - 1])
                    && (rl - rc).abs() <= lim
                {
                    sum += zl;
                    w += 1.0;
                }
                if i + 1 < n
                    && let (Some(zr), Some(rr)) = (cur[i + 1], raw[i + 1])
                    && (rr - rc).abs() <= lim
                {
                    sum += zr;
                    w += 1.0;
                }
                nxt[i] = Some(sum / w);
            }
            std::mem::swap(&mut cur, &mut nxt);
        }
        cur
    };

    for h in horizons {
        if !h.visible || h.n_il < 2 || h.n_xl < 2 {
            continue;
        }
        let col = [
            (h.color[0] * 0.78 + 0.22).min(1.0),
            (h.color[1] * 0.78 + 0.22).min(1.0),
            (h.color[2] * 0.78 + 0.22).min(1.0),
            1.0,
        ];
        if show_il && il_idx < h.n_il {
            let step = (h.n_xl / 260).max(1);
            let coords = build_strided_axis_coords(h.n_xl, step);
            let raw_z: Vec<Option<f32>> = coords.iter().map(|&xl| h.get(il_idx, xl)).collect();
            let sm_z = smooth_1d_slice_z(&raw_z, max_tear * (step as f32).sqrt());
            let eff_tear = max_tear * (step as f32).sqrt();
            let mut chain: Vec<Vec3> = Vec::new();
            let mut prev_z: Option<f32> = None;
            for (&xl, &z_opt) in coords.iter().zip(sm_z.iter()) {
                if let Some(zv) = z_opt {
                    if prev_z.is_some_and(|pz| (zv - pz).abs() > eff_tear) {
                        if chain.len() >= 2 {
                            append_polyline_tube(&chain, 0.0016, 5, col, out);
                        }
                        chain.clear();
                    }
                    chain.push(grid_to_scene(survey, il_idx as f32, xl as f32, zv, z_exag));
                    prev_z = Some(zv);
                } else {
                    if chain.len() >= 2 {
                        append_polyline_tube(&chain, 0.0016, 5, col, out);
                    }
                    chain.clear();
                    prev_z = None;
                }
            }
            if chain.len() >= 2 {
                append_polyline_tube(&chain, 0.0016, 5, col, out);
            }
        }
        if show_xl && xl_idx < h.n_xl {
            let step = (h.n_il / 260).max(1);
            let coords = build_strided_axis_coords(h.n_il, step);
            let raw_z: Vec<Option<f32>> = coords.iter().map(|&il| h.get(il, xl_idx)).collect();
            let sm_z = smooth_1d_slice_z(&raw_z, max_tear * (step as f32).sqrt());
            let eff_tear = max_tear * (step as f32).sqrt();
            let mut chain: Vec<Vec3> = Vec::new();
            let mut prev_z: Option<f32> = None;
            for (&il, &z_opt) in coords.iter().zip(sm_z.iter()) {
                if let Some(zv) = z_opt {
                    if prev_z.is_some_and(|pz| (zv - pz).abs() > eff_tear) {
                        if chain.len() >= 2 {
                            append_polyline_tube(&chain, 0.0016, 5, col, out);
                        }
                        chain.clear();
                    }
                    chain.push(grid_to_scene(survey, il as f32, xl_idx as f32, zv, z_exag));
                    prev_z = Some(zv);
                } else {
                    if chain.len() >= 2 {
                        append_polyline_tube(&chain, 0.0016, 5, col, out);
                    }
                    chain.clear();
                    prev_z = None;
                }
            }
            if chain.len() >= 2 {
                append_polyline_tube(&chain, 0.0016, 5, col, out);
            }
        }
    }

    // 2. Crisp 3D Fault-Plane intersection traces directly on active visible Inline, Crossline & Z slices
    for (flt, loft_opt) in faults.iter().zip(fault_lofts.iter()) {
        if !flt.visible {
            continue;
        }
        let Some(mesh) = loft_opt.as_ref() else {
            continue;
        };
        if mesh.cols < 2 {
            continue;
        }
        let cut_col = [
            (flt.color[0] * 0.88 + 0.12).min(1.0),
            (flt.color[1] * 0.88 + 0.12).min(1.0),
            (flt.color[2] * 0.88 + 0.12).min(1.0),
            1.0,
        ];
        for (ax, idx_v, vis) in [
            (SliceAxis::Inline, il_idx as f32, show_il),
            (SliceAxis::Crossline, xl_idx as f32, show_xl),
            (SliceAxis::ZSlice, z_idx as f32, show_z),
        ] {
            if !vis {
                continue;
            }
            let segs = mesh.slice_at_plane_3d(ax, idx_v);
            if segs.is_empty() {
                continue;
            }
            for chain in crate::fault::chain_3d_segments(&segs, 0.35) {
                let pts: Vec<Vec3> = chain
                    .iter()
                    .map(|p| grid_to_scene(survey, p[0], p[1], p[2], z_exag))
                    .collect();
                append_polyline_tube(&pts, 0.0025, 6, cut_col, out);
            }
        }
    }

    // 3. Geobody perimeter contours on active visible Inline, Crossline, and Z slices
    for gb in geobodies {
        if !gb.visible || gb.voxels.is_empty() {
            continue;
        }
        let col = [
            (gb.color[0] * 0.65 + 0.35).min(1.0),
            (gb.color[1] * 0.65 + 0.35).min(1.0),
            (gb.color[2] * 0.65 + 0.35).min(1.0),
            0.96,
        ];
        for (ax, idx, vis, normal_v) in [
            (SliceAxis::Inline, il_idx, show_il, Vec3::Z),
            (SliceAxis::Crossline, xl_idx, show_xl, Vec3::X),
            (SliceAxis::ZSlice, z_idx, show_z, Vec3::Y),
        ] {
            if !vis {
                continue;
            }
            let cells = gb.slice_footprint_cells(ax, idx, 0);
            if cells.is_empty() {
                continue;
            }
            let set: HashSet<[usize; 2]> = cells.iter().copied().collect();
            for &[u, v] in &cells {
                // Emit exposed perimeter edges of the 2D slice footprint
                let edges: [((isize, isize), (f32, f32), (f32, f32)); 4] = [
                    ((-1, 0), (u as f32 - 0.5, v as f32 - 0.5), (u as f32 - 0.5, v as f32 + 0.5)),
                    ((1, 0), (u as f32 + 0.5, v as f32 - 0.5), (u as f32 + 0.5, v as f32 + 0.5)),
                    ((0, -1), (u as f32 - 0.5, v as f32 - 0.5), (u as f32 + 0.5, v as f32 - 0.5)),
                    ((0, 1), (u as f32 - 0.5, v as f32 + 0.5), (u as f32 + 0.5, v as f32 + 0.5)),
                ];
                for ((du, dv), (ua, va), (ub, vb)) in edges {
                    let nu = u as isize + du;
                    let nv = v as isize + dv;
                    let has_nb = nu >= 0 && nv >= 0 && set.contains(&[nu as usize, nv as usize]);
                    if has_nb {
                        continue;
                    }
                    let (pa, pb) = match ax {
                        SliceAxis::Inline => (
                            grid_to_scene(survey, idx as f32, ua, va, z_exag),
                            grid_to_scene(survey, idx as f32, ub, vb, z_exag),
                        ),
                        SliceAxis::Crossline => (
                            grid_to_scene(survey, ua, idx as f32, va, z_exag),
                            grid_to_scene(survey, ub, idx as f32, vb, z_exag),
                        ),
                        SliceAxis::ZSlice => (
                            grid_to_scene(survey, ua, va, idx as f32, z_exag),
                            grid_to_scene(survey, ub, vb, idx as f32, z_exag),
                        ),
                    };
                    for sign in [-1.0f32, 1.0f32] {
                        let off = normal_v * (eps * sign);
                        out.line_vertices.push(InterpLineVertex {
                            pos: (pa + off).to_array(),
                            color: col,
                        });
                        out.line_vertices.push(InterpLineVertex {
                            pos: (pb + off).to_array(),
                            color: col,
                        });
                    }
                }
            }
        }
    }
}

/// Render a smooth colored 3D log curve ribbon (Gamma Ray / AI / DT / primary log) along a wellbore.
fn append_well_log_ribbon(
    survey: &SurvInfo,
    z_exag: f32,
    well: &WellBore,
    out: &mut InterpSceneGeometry,
) {
    if well.trajectory.len() < 4 || well.logs.is_empty() {
        return;
    }
    // Prefer Gamma Ray -> Acoustic Impedance -> Sonic -> first populated curve
    let curve = well
        .logs
        .iter()
        .find(|l| {
            let n = l.name.to_ascii_uppercase();
            n == "GR" || n.contains("GAMMA")
        })
        .or_else(|| {
            well.logs.iter().find(|l| {
                let n = l.name.to_ascii_uppercase();
                n == "AI" || n == "DT" || n == "RHOB" || n == "VP"
            })
        })
        .or_else(|| well.logs.first());
    let Some(curve) = curve else {
        return;
    };

    let n = well.trajectory.len().min(curve.values.len());
    if n < 4 {
        return;
    }

    // Robust p05..p95 normalization
    let mut finite: Vec<f32> = curve.values[..n]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if finite.len() < 4 {
        return;
    }
    finite.sort_by(|a, b| a.total_cmp(b));
    let v_lo = finite[(finite.len() as f32 * 0.05) as usize];
    let v_hi = finite[((finite.len() as f32 * 0.95) as usize).min(finite.len() - 1)];
    let span = (v_hi - v_lo).max(1e-5);

    let stride = (n / 120).max(1);
    let inner_r = 0.011f32;
    let max_w = 0.052f32;
    let ribbon_dir = Vec3::new(0.76, 0.0, 0.65).normalize();
    let ribbon_norm = Vec3::new(-0.65, 0.0, 0.76).normalize();

    let mut prev_pair: Option<(u32, u32)> = None;
    for i in (0..n).step_by(stride) {
        let val = curve.values[i];
        if !val.is_finite() {
            prev_pair = None;
            continue;
        }
        let t = ((val - v_lo) / span).clamp(0.0, 1.0);
        let p = well.trajectory[i];
        let base_pos = grid_to_scene(survey, p[0], p[1], p[2], z_exag);
        let p_in = base_pos + ribbon_dir * inner_r;
        let p_out = base_pos + ribbon_dir * (inner_r + max_w * (0.14 + 0.86 * t));

        let rgb = ColormapPreset::Turbo.sample_rgba(t);
        let col = [
            rgb[0] as f32 / 255.0,
            rgb[1] as f32 / 255.0,
            rgb[2] as f32 / 255.0,
            0.94,
        ];
        let idx_in = out.mesh_vertices.len() as u32;
        out.mesh_vertices.push(InterpMeshVertex {
            pos: p_in.to_array(),
            normal: ribbon_norm.to_array(),
            color: col,
        });
        let idx_out = out.mesh_vertices.len() as u32;
        out.mesh_vertices.push(InterpMeshVertex {
            pos: p_out.to_array(),
            normal: ribbon_norm.to_array(),
            color: col,
        });

        if let Some((pi, po)) = prev_pair {
            out.mesh_indices
                .extend_from_slice(&[pi, po, idx_out, pi, idx_out, idx_in]);
        }
        prev_pair = Some((idx_in, idx_out));
    }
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
                let was_contour_surf = v.color[3] >= 0.85 && v.color[3] < 0.995;
                v.color[0] = (v.color[0] * 0.85 + 0.18).min(1.0);
                v.color[1] = (v.color[1] * 0.85 + 0.18).min(1.0);
                v.color[2] = (v.color[2] * 0.85 + 0.18).min(1.0);
                let max_a = if was_contour_surf { 0.985 } else { 1.0 };
                v.color[3] = (v.color[3] * 1.15).clamp(0.45, max_a);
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

fn build_strided_axis_coords(n: usize, step: usize) -> Vec<usize> {
    if step <= 1 {
        return (0..n).collect();
    }
    let mut coords = Vec::with_capacity(n / step + 2);
    let mut i = 0;
    while i < n {
        coords.push(i);
        i += step;
    }
    if *coords.last().unwrap_or(&0) != n - 1 {
        coords.push(n - 1);
    }
    coords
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

    // Adaptive display LOD stride: keeps surveys <= 320 1:1 while decimation-striding
    // 1024x1024+ horizons to ~342x342 (~9x fewer GPU triangles and ~50x faster fairing!)
    // while always anchoring exact outer boundary rows/columns.
    let step = (n_il.max(n_xl) / MAX_HORIZON_DISPLAY_DIM).max(1);
    let il_coords = build_strided_axis_coords(n_il, step);
    let xl_coords = build_strided_axis_coords(n_xl, step);
    let g_il = il_coords.len();
    let g_xl = xl_coords.len();
    let eff_max_tear = max_tear * (step as f32).sqrt();

    let mut sub_raw_z = vec![f32::NAN; g_il * g_xl];
    let has_attr = horizon.draped_attr.len() == n_il * n_xl;
    let mut sub_attr = if has_attr {
        vec![f32::NAN; g_il * g_xl]
    } else {
        Vec::new()
    };
    let (mut z_lo, mut z_hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for (gi, &il) in il_coords.iter().enumerate() {
        let row_src = il * n_xl;
        let row_dst = gi * g_xl;
        for (gx, &xl) in xl_coords.iter().enumerate() {
            let z = horizon.z_grid[row_src + xl];
            sub_raw_z[row_dst + gx] = z;
            if z.is_finite() {
                z_lo = z_lo.min(z);
                z_hi = z_hi.max(z);
            }
            if has_attr {
                sub_attr[row_dst + gx] = horizon.draped_attr[row_src + xl];
            }
        }
    }
    if !z_lo.is_finite() {
        // Still draw seed pins if any exist
        let seed_col = [1.0, 0.96, 0.35, 1.0];
        for s in &horizon.seeds {
            let p = grid_to_scene(survey, s.il_idx as f32, s.xl_idx as f32, s.z_idx, z_exag);
            append_smooth_sphere(p, 0.011, seed_col, out);
        }
        return;
    }

    // Parallel fault-tear-preserving non-shrinking Taubin (lambda/mu) visual Z fairing.
    let smooth_z = smooth_horizon_grid_visual(&sub_raw_z, g_il, g_xl, eff_max_tear, 3);

    let z_span = (z_hi - z_lo).max(1e-4);
    let color_mode = horizon.effective_color_mode();

    // Compute robust symmetric amplitude clip if rendering AmplitudeDraped mode
    let amp_clip = if color_mode == HorizonColorMode::AmplitudeDraped && has_attr {
        let mut sum_sq = 0.0f64;
        let mut cnt = 0usize;
        let mut max_abs = 0.0f32;
        for &v in &sub_attr {
            if v.is_finite() {
                sum_sq += (v as f64) * (v as f64);
                cnt += 1;
                max_abs = max_abs.max(v.abs());
            }
        }
        let rms = if cnt > 0 {
            (sum_sq / cnt as f64).sqrt() as f32
        } else {
            1.0
        };
        seis_core::ColorMapper::recommended_symmetric_clip(rms, max_abs.max(1e-5))
    } else {
        1.0
    };

    let tear_lim = (eff_max_tear * 0.72).max(0.25);
    let inv_step = 1.0 / (step as f32);
    let local_dip = |gi: usize, gx: usize, zc: f32| -> (f32, f32) {
        let get_ok = |qi: usize, qx: usize| -> Option<f32> {
            let v = smooth_z[qi * g_xl + qx];
            (v.is_finite() && (v - zc).abs() <= tear_lim).then_some(v)
        };
        let d_il = match (
            gi.checked_sub(1).and_then(|i| get_ok(i, gx)),
            (gi + 1 < g_il).then(|| get_ok(gi + 1, gx)).flatten(),
        ) {
            (Some(a), Some(b)) => 0.5 * (b - a) * inv_step,
            (Some(a), None) => (zc - a) * inv_step,
            (None, Some(b)) => (b - zc) * inv_step,
            (None, None) => 0.0,
        };
        let d_xl = match (
            gx.checked_sub(1).and_then(|x| get_ok(gi, x)),
            (gx + 1 < g_xl).then(|| get_ok(gi, gx + 1)).flatten(),
        ) {
            (Some(a), Some(b)) => 0.5 * (b - a) * inv_step,
            (Some(a), None) => (zc - a) * inv_step,
            (None, Some(b)) => (b - zc) * inv_step,
            (None, None) => 0.0,
        };
        (d_il, d_xl)
    };
    // Subtle PaleoScan / OpendTect local curvature cavity AO (ridges gently brightened, troughs & fault
    // scarps subtly deepened) — strictly tear-guarded so fault cutoffs stay razor-clean.
    let z_curv_scale = (z_span * 0.035).max(0.35);
    let local_cavity_ao = |gi: usize, gx: usize, zc: f32| -> f32 {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for (di, dx) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let ni = gi as isize + di;
            let nx = gx as isize + dx;
            if ni >= 0 && ni < g_il as isize && nx >= 0 && nx < g_xl as isize {
                let zn = smooth_z[ni as usize * g_xl + nx as usize];
                if zn.is_finite() && (zn - zc).abs() <= tear_lim {
                    sum += zn;
                    cnt += 1;
                }
            }
        }
        if cnt < 2 {
            return 1.0;
        }
        let avg_n = sum / cnt as f32;
        // Smaller z = shallower structural crest -> positive laplacian `(avg_n - zc) > 0`
        let lap = ((avg_n - zc) / z_curv_scale).clamp(-1.0, 1.0);
        (1.0 + lap * 0.11).clamp(0.86, 1.07)
    };

    let mut vert_map = vec![u32::MAX; g_il * g_xl];
    let base_v = out.mesh_vertices.len();
    let base_i = out.mesh_indices.len();
    out.mesh_vertices.reserve(g_il * g_xl);
    out.mesh_indices.reserve(g_il * g_xl * 6);

    for (gi, &il) in il_coords.iter().enumerate() {
        for (gx, &xl) in xl_coords.iter().enumerate() {
            let idx_cell = gi * g_xl + gx;
            let raw_z = sub_raw_z[idx_cell];
            if !raw_z.is_finite() {
                continue;
            }
            let z = smooth_z[idx_cell];
            let pos = grid_to_scene(survey, il as f32, xl as f32, z, z_exag);
            let ao = local_cavity_ao(gi, gx, z);

            let base_color = match color_mode {
                HorizonColorMode::DepthSpectrum => {
                    // Petrel / OpendTect classic structural time/depth palette (shallow highs warm -> deep lows indigo)
                    let t = 1.0 - ((z - z_lo) / z_span).clamp(0.0, 1.0);
                    let c = ColormapPreset::PetrelStructure.sample_rgba(t);
                    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 0.98]
                }
                HorizonColorMode::SolidColor => {
                    // Subtle topographic relief gradient (+/-11% luminance) keeps distinct solid
                    // stratigraphic horizons deeply sculpted in 3D instead of flat plastic!
                    let rel_t = 1.0 - ((z - z_lo) / z_span).clamp(0.0, 1.0);
                    let relief_mod = 0.89 + 0.22 * rel_t;
                    [
                        (horizon.color[0] * relief_mod).clamp(0.0, 1.0),
                        (horizon.color[1] * relief_mod).clamp(0.0, 1.0),
                        (horizon.color[2] * relief_mod).clamp(0.0, 1.0),
                        horizon.color[3].clamp(0.95, 0.985),
                    ]
                }
                HorizonColorMode::AmplitudeDraped => {
                    let v = sub_attr.get(idx_cell).copied().unwrap_or(0.0);
                    if v.is_finite() {
                        // Linear symmetric AR standard amplitude drape matching 2D & 3D seismic sections
                        let t = (0.5 + 0.5 * (v / amp_clip.max(1e-5))).clamp(0.0, 1.0);
                        let c = ColormapPreset::ArStandard.sample_rgba(t);
                        [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 0.98]
                    } else {
                        [0.55, 0.58, 0.64, 0.98]
                    }
                }
                HorizonColorMode::DipMagnitude => {
                    let (di, dx) = local_dip(gi, gx, z);
                    let mag = (di * di + dx * dx).sqrt();
                    let t = (mag / 1.4).clamp(0.0, 1.0);
                    let c = ColormapPreset::Viridis.sample_rgba(t);
                    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 0.98]
                }
                HorizonColorMode::AzimuthRelief => {
                    let (di, dx) = local_dip(gi, gx, z);
                    let mag = (di * di + dx * dx).sqrt();
                    let sat = (mag / 0.65).clamp(0.0, 1.0);
                    let ang = dx.atan2(di); // [-pi, pi]
                    let hue = (ang / (2.0 * std::f32::consts::PI)).rem_euclid(1.0);
                    let rgb = hsv_to_rgb(hue, 0.78 * sat, 0.88 - 0.14 * sat);
                    [rgb[0], rgb[1], rgb[2], 0.98]
                }
            };
            let color = [
                (base_color[0] * ao).clamp(0.0, 1.0),
                (base_color[1] * ao).clamp(0.0, 1.0),
                (base_color[2] * ao).clamp(0.0, 1.0),
                base_color[3],
            ];

            vert_map[idx_cell] = out.mesh_vertices.len() as u32;
            out.mesh_vertices.push(InterpMeshVertex {
                pos: pos.to_array(),
                normal: [0.0, 1.0, 0.0],
                color,
            });
        }
    }

    // Dual-diagonal adaptive triangulation:
    // - Full 4-corner quads split along the smoother (smaller Z-jump) diagonal to eliminate ridge kinks.
    // - 3-corner boundary quads check ALL 4 valid corner triangles, halving sawtooth edges along diagonal faults/holes!
    let edge_ok = |za: f32, zb: f32| -> bool { (za - zb).abs() <= eff_max_tear };
    for gi in 0..(g_il - 1) {
        for gx in 0..(g_xl - 1) {
            let v00 = vert_map[gi * g_xl + gx];
            let v10 = vert_map[gi * g_xl + gx + 1];
            let v01 = vert_map[(gi + 1) * g_xl + gx];
            let v11 = vert_map[(gi + 1) * g_xl + gx + 1];

            let z00 = sub_raw_z[gi * g_xl + gx];
            let z10 = sub_raw_z[gi * g_xl + gx + 1];
            let z01 = sub_raw_z[(gi + 1) * g_xl + gx];
            let z11 = sub_raw_z[(gi + 1) * g_xl + gx + 1];

            let ok00 = v00 != u32::MAX;
            let ok10 = v10 != u32::MAX;
            let ok01 = v01 != u32::MAX;
            let ok11 = v11 != u32::MAX;

            if ok00 && ok10 && ok01 && ok11 {
                let d_main = (z00 - z11).abs();
                let d_anti = (z10 - z01).abs();
                let perim_top = edge_ok(z00, z10);
                let perim_bot = edge_ok(z01, z11);
                let perim_left = edge_ok(z00, z01);
                let perim_right = edge_ok(z10, z11);

                // Prefer splitting along the smoother diagonal (smaller elevation jump across quad)
                let use_anti = d_anti < d_main && edge_ok(z10, z01);
                if use_anti {
                    if perim_top && perim_left {
                        out.mesh_indices.extend_from_slice(&[v00, v10, v01]);
                    }
                    if perim_right && perim_bot {
                        out.mesh_indices.extend_from_slice(&[v10, v11, v01]);
                    }
                } else if edge_ok(z00, z11) {
                    if perim_top && perim_right {
                        out.mesh_indices.extend_from_slice(&[v00, v10, v11]);
                    }
                    if perim_left && perim_bot {
                        out.mesh_indices.extend_from_slice(&[v00, v11, v01]);
                    }
                } else if edge_ok(z10, z01) {
                    if perim_top && perim_left {
                        out.mesh_indices.extend_from_slice(&[v00, v10, v01]);
                    }
                    if perim_right && perim_bot {
                        out.mesh_indices.extend_from_slice(&[v10, v11, v01]);
                    }
                }
            } else {
                // 3-corner boundary quad: test all 4 corner combinations so diagonal edges stay smooth!
                if ok00 && ok10 && ok11 && edge_ok(z00, z10) && edge_ok(z10, z11) && edge_ok(z00, z11) {
                    out.mesh_indices.extend_from_slice(&[v00, v10, v11]);
                } else if ok00 && ok11 && ok01 && edge_ok(z00, z01) && edge_ok(z01, z11) && edge_ok(z00, z11) {
                    out.mesh_indices.extend_from_slice(&[v00, v11, v01]);
                } else if ok00 && ok10 && ok01 && edge_ok(z00, z10) && edge_ok(z00, z01) && edge_ok(z10, z01) {
                    out.mesh_indices.extend_from_slice(&[v00, v10, v01]);
                } else if ok10 && ok11 && ok01 && edge_ok(z10, z11) && edge_ok(z01, z11) && edge_ok(z10, z01) {
                    out.mesh_indices.extend_from_slice(&[v10, v11, v01]);
                }
            }
        }
    }

    // Compute smooth area-weighted vertex normals directly from emitted triangles (oriented +Y up).
    recompute_smooth_normals_range(
        &mut out.mesh_vertices,
        &out.mesh_indices[base_i..],
        base_v,
        true,
    );

    // Show seed pins only when the horizon has not yet been gridded/tracked into a 3D surface
    // (avoids cluttering finished smooth horizons with bright yellow spheres).
    if out.mesh_indices.len() == base_i {
        let seed_col = [1.0, 0.96, 0.35, 1.0];
        for s in &horizon.seeds {
            let p = grid_to_scene(survey, s.il_idx as f32, s.xl_idx as f32, s.z_idx, z_exag);
            append_smooth_sphere(p, 0.0085, seed_col, out);
        }
    }
}

#[inline]
fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h6 = (h.rem_euclid(1.0)) * 6.0;
    let c = v * s;
    let x = c * (1.0 - ((h6 % 2.0) - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h6 as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [r + m, g + m, b + m]
}

/// Fault-tear-aware non-shrinking Taubin (lambda / mu) Z fairing on a temporary visual grid.
/// Eliminates high-frequency crumpled-foil normal jitter without shrinking dome crests or blurring faults!
pub(crate) fn smooth_horizon_grid_visual(
    raw: &[f32],
    n_il: usize,
    n_xl: usize,
    max_tear: f32,
    passes: usize,
) -> Vec<f32> {
    let mut cur = raw.to_vec();
    let mut next = vec![f32::NAN; raw.len()];
    let tear_thresh = (max_tear * 0.72).max(0.25);

    let taubin_step = |src: &[f32], dst: &mut [f32], factor: f32| {
        dst.par_chunks_mut(n_xl)
            .enumerate()
            .for_each(|(il, dst_row)| {
                let il0 = il.saturating_sub(1);
                let il1 = (il + 1).min(n_il - 1);
                for (xl, dst_val) in dst_row.iter_mut().enumerate() {
                    let idx = il * n_xl + xl;
                    let zc = src[idx];
                    if !zc.is_finite() {
                        *dst_val = f32::NAN;
                        continue;
                    }
                    let raw_c = raw[idx];
                    let mut sum_d = 0.0f32;
                    let mut wsum = 0.0f32;
                    let xl0 = xl.saturating_sub(1);
                    let xl1 = (xl + 1).min(n_xl - 1);
                    for ni in il0..=il1 {
                        let row_n = ni * n_xl;
                        for nx in xl0..=xl1 {
                            if ni == il && nx == xl {
                                continue;
                            }
                            let nidx = row_n + nx;
                            let zn = src[nidx];
                            let raw_n = raw[nidx];
                            if !zn.is_finite() || !raw_n.is_finite() {
                                continue;
                            }
                            if (raw_n - raw_c).abs() > tear_thresh {
                                continue;
                            }
                            let w = if ni == il || nx == xl { 1.0 } else { 0.5 };
                            sum_d += (zn - zc) * w;
                            wsum += w;
                        }
                    }
                    *dst_val = if wsum > 1e-6 {
                        zc + factor * (sum_d / wsum)
                    } else {
                        zc
                    };
                }
            });
    };

    for _ in 0..passes {
        taubin_step(&cur, &mut next, 0.50);
        std::mem::swap(&mut cur, &mut next);
        taubin_step(&cur, &mut next, -0.52);
        std::mem::swap(&mut cur, &mut next);
    }
    // Final gentle smoothing half-step crushes Nyquist trace checkerboard cleanly without flattening crests.
    taubin_step(&cur, &mut next, 0.50);
    std::mem::swap(&mut cur, &mut next);
    cur
}

/// Recompute smooth area-weighted vertex normals for `mesh_vertices[base_v..]` from `indices`.
fn recompute_smooth_normals_range(
    verts: &mut [InterpMeshVertex],
    indices: &[u32],
    base_v: usize,
    prefer_up_y: bool,
) {
    let count = verts.len().saturating_sub(base_v);
    if count == 0 {
        return;
    }
    let mut accum = vec![Vec3::ZERO; count];
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 < base_v || i1 < base_v || i2 < base_v {
            continue;
        }
        let p0 = Vec3::from_array(verts[i0].pos);
        let p1 = Vec3::from_array(verts[i1].pos);
        let p2 = Vec3::from_array(verts[i2].pos);
        let mut fn_vec = (p1 - p0).cross(p2 - p0);
        if prefer_up_y && fn_vec.y < 0.0 {
            fn_vec = -fn_vec;
        }
        accum[i0 - base_v] += fn_vec;
        accum[i1 - base_v] += fn_vec;
        accum[i2 - base_v] += fn_vec;
    }
    for (k, n) in accum.into_iter().enumerate() {
        let unit = n.normalize_or_zero();
        verts[base_v + k].normal = if unit.length_squared() > 1e-4 {
            unit.to_array()
        } else {
            [0.0, 1.0, 0.0]
        };
    }
}

/// Smooth parallel-transport cylindrical 3D tube along an arbitrary polyline, immune to 1px
/// WebGPU line-width limits and seismic-slice Z-fighting.
fn append_polyline_tube(
    raw_pts: &[Vec3],
    radius: f32,
    sides: usize,
    color: [f32; 4],
    out: &mut InterpSceneGeometry,
) {
    let sides = sides.max(4);
    let mut pts: Vec<Vec3> = Vec::with_capacity(raw_pts.len());
    for &p in raw_pts {
        if pts
            .last()
            .is_none_or(|prev| (*prev - p).length_squared() > 1e-10)
        {
            pts.push(p);
        }
    }
    if pts.len() < 2 {
        return;
    }

    let base = out.mesh_vertices.len() as u32;
    let mut prev_u = Vec3::ZERO;

    for (i, &p) in pts.iter().enumerate() {
        let dir = if i == 0 {
            (pts[1] - p).normalize_or_zero()
        } else if i + 1 == pts.len() {
            (p - pts[i - 1]).normalize_or_zero()
        } else {
            let d0 = (p - pts[i - 1]).normalize_or_zero();
            let d1 = (pts[i + 1] - p).normalize_or_zero();
            let bis = (d0 + d1).normalize_or_zero();
            if bis.length_squared() > 1e-6 { bis } else { d1 }
        };
        let dir = if dir.length_squared() > 1e-6 {
            dir
        } else {
            -Vec3::Y
        };

        let u = if i == 0 || prev_u.length_squared() < 1e-4 {
            let ref_v = if dir.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
            dir.cross(ref_v).normalize_or_zero()
        } else {
            let proj = prev_u - dir * prev_u.dot(dir);
            if proj.length_squared() > 1e-6 {
                proj.normalize()
            } else {
                let ref_v = if dir.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
                dir.cross(ref_v).normalize_or_zero()
            }
        };
        prev_u = u;
        let v = dir.cross(u).normalize_or_zero();

        for s in 0..sides {
            let ang = (s as f32 / sides as f32) * std::f32::consts::TAU;
            let n = (u * ang.cos() + v * ang.sin()).normalize_or_zero();
            out.mesh_vertices.push(InterpMeshVertex {
                pos: (p + n * radius).to_array(),
                normal: n.to_array(),
                color,
            });
        }
    }

    let sides_u32 = sides as u32;
    for i in 0..(pts.len() - 1) as u32 {
        for s in 0..sides_u32 {
            let sn = (s + 1) % sides_u32;
            let a = base + i * sides_u32 + s;
            let b = base + i * sides_u32 + sn;
            let c = base + (i + 1) * sides_u32 + s;
            let d = base + (i + 1) * sides_u32 + sn;
            out.mesh_indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
}

fn append_fault_geometry_with_loft(
    survey: &SurvInfo,
    z_exag: f32,
    fault: &FaultSurface,
    loft: Option<&FaultGridMesh>,
    out: &mut InterpSceneGeometry,
) {
    // Sleek, crisp fault styling: fine-gauge 3D tubes protrude cleanly off slices (zero Z-fighting)
    // without bulky pipes or oversized beads.
    let stick_col = [
        (fault.color[0] * 0.92 + 0.08).min(1.0),
        (fault.color[1] * 0.92 + 0.08).min(1.0),
        (fault.color[2] * 0.92 + 0.08).min(1.0),
        1.0,
    ];
    let pin_col = [
        (fault.color[0] * 0.80 + 0.20).min(1.0),
        (fault.color[1] * 0.80 + 0.20).min(1.0),
        (fault.color[2] * 0.80 + 0.20).min(1.0),
        1.0,
    ];
    let rim_col = [
        (fault.color[0] * 0.88 + 0.12).min(1.0),
        (fault.color[1] * 0.88 + 0.12).min(1.0),
        (fault.color[2] * 0.88 + 0.12).min(1.0),
        1.0,
    ];
    let surf_col = [fault.color[0], fault.color[1], fault.color[2], 0.52];

    // Reuse strike-ordered, twist-free Catmull-Rom lofted fault grid shared with structural math
    let mut is_lofted = false;
    if let Some(mesh) = loft {
        // 1. Lofted 3D Fault Surface Mesh (emitted first for clean vertex layout)
        if mesh.cols >= 2 && mesh.rows >= 2 {
            is_lofted = true;
            let base_v = out.mesh_vertices.len();
            let base_i = out.mesh_indices.len();
            let rows = mesh.rows;

            for p in &mesh.points {
                let sp = grid_to_scene(survey, p[0], p[1], p[2], z_exag);
                out.mesh_vertices.push(InterpMeshVertex {
                    pos: sp.to_array(),
                    normal: [0.0, 1.0, 0.0],
                    color: surf_col,
                });
            }
            for c_idx in 0..(mesh.cols - 1) {
                for r in 0..(rows - 1) {
                    let a = (base_v + c_idx * rows + r) as u32;
                    let b = (base_v + (c_idx + 1) * rows + r) as u32;
                    let c = (base_v + c_idx * rows + (r + 1)) as u32;
                    let d = (base_v + (c_idx + 1) * rows + (r + 1)) as u32;
                    out.mesh_indices.extend_from_slice(&[a, b, d, a, d, c]);
                }
            }

            recompute_smooth_normals_range(
                &mut out.mesh_vertices,
                &out.mesh_indices[base_i..],
                base_v,
                false,
            );

            // Delicate top & bottom border edges framing the fault plane
            let top_edge: Vec<Vec3> = (0..mesh.cols)
                .map(|c| {
                    let p = mesh.get(c, 0);
                    grid_to_scene(survey, p[0], p[1], p[2], z_exag)
                })
                .collect();
            let bot_edge: Vec<Vec3> = (0..mesh.cols)
                .map(|c| {
                    let p = mesh.get(c, rows - 1);
                    grid_to_scene(survey, p[0], p[1], p[2], z_exag)
                })
                .collect();
            append_polyline_tube(&top_edge, 0.0015, 6, rim_col, out);
            append_polyline_tube(&bot_edge, 0.0015, 6, rim_col, out);
        }

        // 2. Fine-gauge 3D tubes along fault sticks: on dense multi-stick skins (>3 sticks),
        //    frame only the outer end sticks so the translucent fault glass stays clean and uncluttered!
        let stick_r = if is_lofted { 0.0015 } else { 0.0024 };
        let n_sticks = mesh.ordered_sticks.len();
        for (si, stick_pts) in mesh.ordered_sticks.iter().enumerate() {
            if is_lofted && n_sticks > 3 && si > 0 && si + 1 < n_sticks {
                continue;
            }
            let scene_pts: Vec<Vec3> = stick_pts
                .iter()
                .map(|p| grid_to_scene(survey, p[0], p[1], p[2], z_exag))
                .collect();
            append_polyline_tube(&scene_pts, stick_r, 6, stick_col, out);
        }
    }

    // 3. Only draw a 3D pin for a lone 1-point stick until pick #2 forms a stick/surface
    // (keeps finished fault sticks and triangulated surfaces crisp with zero beads/spheres).
    for stick in &fault.sticks {
        if stick.points.len() == 1 {
            let [il, xl, z] = stick.points[0];
            let sp = grid_to_scene(survey, il, xl, z, z_exag);
            append_smooth_sphere(sp, 0.0052, pin_col, out);
        }
    }
}

#[inline]
fn z_exag_val(z: f32) -> f32 {
    z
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

    // Build a smooth 12-sided cylindrical tube using parallel-transport frames (zero twisting).
    let radius = 0.0085f32;
    let sides = 12usize;
    let stride = (well.trajectory.len() / 80).max(1);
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
    if pts.len() < 2 {
        return;
    }

    let tube_col = [well.color[0], well.color[1], well.color[2], 1.0];
    let base = out.mesh_vertices.len() as u32;
    let mut prev_u = Vec3::ZERO;

    for (i, &p) in pts.iter().enumerate() {
        let dir = if i == 0 {
            (pts[1] - p).normalize_or_zero()
        } else if i + 1 == pts.len() {
            (p - pts[i - 1]).normalize_or_zero()
        } else {
            (pts[i + 1] - pts[i - 1]).normalize_or_zero()
        };
        let dir = if dir.length_squared() > 1e-6 { dir } else { -Vec3::Y };

        let u = if i == 0 || prev_u.length_squared() < 1e-4 {
            let ref_v = if dir.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
            dir.cross(ref_v).normalize_or_zero()
        } else {
            // Parallel transport previous normal onto the plane orthogonal to `dir`
            let proj = prev_u - dir * prev_u.dot(dir);
            if proj.length_squared() > 1e-6 {
                proj.normalize()
            } else {
                let ref_v = if dir.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
                dir.cross(ref_v).normalize_or_zero()
            }
        };
        prev_u = u;
        let v = dir.cross(u).normalize_or_zero();

        for s in 0..sides {
            let ang = (s as f32 / sides as f32) * std::f32::consts::TAU;
            let n = (u * ang.cos() + v * ang.sin()).normalize_or_zero();
            out.mesh_vertices.push(InterpMeshVertex {
                pos: (p + n * radius).to_array(),
                normal: n.to_array(),
                color: tube_col,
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

    // Draw sleek 3D cylindrical collar discs for formation markers along the wellbore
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
        let m_col = [m.color[0], m.color[1], m.color[2], 1.0];
        append_marker_disc(p, 0.022, 0.0045, m_col, out);
    }
}

/// Sleek 12-sided 3D formation marker disc collar centered at `center`.
fn append_marker_disc(
    center: Vec3,
    radius: f32,
    half_h: f32,
    color: [f32; 4],
    out: &mut InterpSceneGeometry,
) {
    const SIDES: usize = 12;
    let top_c = out.mesh_vertices.len() as u32;
    out.mesh_vertices.push(InterpMeshVertex {
        pos: (center + Vec3::Y * half_h).to_array(),
        normal: [0.0, 1.0, 0.0],
        color,
    });
    let bot_c = out.mesh_vertices.len() as u32;
    out.mesh_vertices.push(InterpMeshVertex {
        pos: (center - Vec3::Y * half_h).to_array(),
        normal: [0.0, -1.0, 0.0],
        color,
    });
    let rim_base = out.mesh_vertices.len() as u32;
    for s in 0..SIDES {
        let ang = (s as f32 / SIDES as f32) * std::f32::consts::TAU;
        let radial = Vec3::new(ang.cos(), 0.0, ang.sin());
        let top_n = (radial * 0.75 + Vec3::Y * 0.66).normalize();
        let bot_n = (radial * 0.75 - Vec3::Y * 0.66).normalize();
        out.mesh_vertices.push(InterpMeshVertex {
            pos: (center + radial * radius + Vec3::Y * half_h).to_array(),
            normal: top_n.to_array(),
            color,
        });
        out.mesh_vertices.push(InterpMeshVertex {
            pos: (center + radial * radius - Vec3::Y * half_h).to_array(),
            normal: bot_n.to_array(),
            color,
        });
    }
    for s in 0..SIDES as u32 {
        let sn = (s + 1) % SIDES as u32;
        let t0 = rim_base + s * 2;
        let b0 = t0 + 1;
        let t1 = rim_base + sn * 2;
        let b1 = t1 + 1;
        out.mesh_indices
            .extend_from_slice(&[top_c, t0, t1, bot_c, b1, b0, t0, b0, b1, t0, b1, t1]);
    }
}

/// Smooth 1-level subdivided icosphere (42 vertices, 80 triangles, true radial normals).
fn append_smooth_sphere(
    center: Vec3,
    radius: f32,
    color: [f32; 4],
    out: &mut InterpSceneGeometry,
) {
    let phi = (1.0 + 5.0f32.sqrt()) * 0.5;
    let mut dirs: Vec<Vec3> = vec![
        Vec3::new(-1.0, phi, 0.0),
        Vec3::new(1.0, phi, 0.0),
        Vec3::new(-1.0, -phi, 0.0),
        Vec3::new(1.0, -phi, 0.0),
        Vec3::new(0.0, -1.0, phi),
        Vec3::new(0.0, 1.0, phi),
        Vec3::new(0.0, -1.0, -phi),
        Vec3::new(0.0, 1.0, -phi),
        Vec3::new(phi, 0.0, -1.0),
        Vec3::new(phi, 0.0, 1.0),
        Vec3::new(-phi, 0.0, -1.0),
        Vec3::new(-phi, 0.0, 1.0),
    ]
    .into_iter()
    .map(|v| v.normalize())
    .collect();

    let ico_tris: [[usize; 3]; 20] = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];

    let mut mid_cache: HashMap<(usize, usize), usize> = HashMap::new();
    let mut get_mid = |a: usize, b: usize, dirs: &mut Vec<Vec3>| -> usize {
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&idx) = mid_cache.get(&key) {
            return idx;
        }
        let m = (dirs[a] + dirs[b]).normalize();
        let idx = dirs.len();
        dirs.push(m);
        mid_cache.insert(key, idx);
        idx
    };

    let mut tris = Vec::with_capacity(80);
    for [a, b, c] in ico_tris {
        let ab = get_mid(a, b, &mut dirs);
        let bc = get_mid(b, c, &mut dirs);
        let ca = get_mid(c, a, &mut dirs);
        tris.push([a, ab, ca]);
        tris.push([b, bc, ab]);
        tris.push([c, ca, bc]);
        tris.push([ab, bc, ca]);
    }

    let base = out.mesh_vertices.len() as u32;
    for d in dirs {
        out.mesh_vertices.push(InterpMeshVertex {
            pos: (center + d * radius).to_array(),
            normal: d.to_array(),
            color,
        });
    }
    for [a, b, c] in tris {
        out.mesh_indices
            .extend_from_slice(&[base + a as u32, base + b as u32, base + c as u32]);
    }
}

fn append_pointset_geometry(
    survey: &SurvInfo,
    z_exag: f32,
    ps: &PointSet3D,
    out: &mut InterpSceneGeometry,
) {
    let r = 0.016f32;
    let col = [ps.color[0], ps.color[1], ps.color[2], 1.0];
    for pt in &ps.points {
        let center = grid_to_scene(survey, pt.il_f, pt.xl_f, pt.z_f, z_exag);
        append_smooth_sphere(center, r, col, out);
    }
}

/// Extract a smooth, watertight, organic 3D surface mesh for a connected-component [`Geobody3D`]
/// via a Gaussian-smoothed 3D density field, dual Surface Nets isosurface extraction,
/// non-shrinking Taubin `λ / μ` mesh fairing, and smooth area-weighted vertex normals.
fn append_geobody_geometry(
    survey: &SurvInfo,
    z_exag: f32,
    body: &Geobody3D,
    out: &mut InterpSceneGeometry,
) {
    if body.voxels.is_empty() {
        return;
    }

    let mut min_il = u32::MAX;
    let mut max_il = 0u32;
    let mut min_xl = u32::MAX;
    let mut max_xl = 0u32;
    let mut min_z = u32::MAX;
    let mut max_z = 0u32;
    for r in body.voxels.runs() {
        min_il = min_il.min(r.il);
        max_il = max_il.max(r.il);
        min_xl = min_xl.min(r.xl);
        max_xl = max_xl.max(r.xl);
        min_z = min_z.min(r.z_start);
        max_z = max_z.max(r.z_end().saturating_sub(1));
    }

    let span_il = (max_il - min_il) as usize + 1;
    let span_xl = (max_xl - min_xl) as usize + 1;
    let span_z = (max_z - min_z) as usize + 1;

    // Choose integer grid pooling step so ultra-large bodies stay fast & smooth (never dropping random voxels!)
    let mut step = 1usize;
    while (span_il.div_ceil(step) + 4)
        * (span_xl.div_ceil(step) + 4)
        * (span_z.div_ceil(step) + 4)
        > 180_000
    {
        step += 1;
    }

    let nx = span_il.div_ceil(step) + 4;
    let ny = span_xl.div_ceil(step) + 4;
    let nz = span_z.div_ceil(step) + 4;
    let fidx = |x: usize, y: usize, z: usize| -> usize { (x * ny + y) * nz + z };

    let mut field = vec![0.0f32; nx * ny * nz];
    let inv_cell_vol = 1.0 / (step * step * step) as f32;
    for [il, xl, z] in &body.voxels {
        let gx = (il - min_il) as usize / step + 2;
        let gy = (xl - min_xl) as usize / step + 2;
        let gz = (z - min_z) as usize / step + 2;
        let i = fidx(gx, gy, gz);
        field[i] = (field[i] + inv_cell_vol).min(1.0);
    }

    // 2 passes of separable 3D Gaussian smoothing ([0.25, 0.50, 0.25]) -> silky continuous density field
    let mut scratch = vec![0.0f32; field.len()];
    let stride_x = ny * nz;
    for _ in 0..2 {
        // X pass (parallel per X slab)
        scratch
            .par_chunks_mut(stride_x)
            .enumerate()
            .for_each(|(x, dst_x)| {
                if x == 0 || x + 1 >= nx {
                    dst_x.fill(0.0);
                    return;
                }
                let xm_off = (x - 1) * stride_x;
                let x0_off = x * stride_x;
                let xp_off = (x + 1) * stride_x;
                dst_x.fill(0.0);
                for y in 1..(ny - 1) {
                    let y_off = y * nz;
                    for z in 1..(nz - 1) {
                        let o = y_off + z;
                        dst_x[o] = 0.25 * field[xm_off + o]
                            + 0.50 * field[x0_off + o]
                            + 0.25 * field[xp_off + o];
                    }
                }
            });
        // Y pass (parallel per X slab)
        field
            .par_chunks_mut(stride_x)
            .enumerate()
            .for_each(|(x, dst_x)| {
                if x == 0 || x + 1 >= nx {
                    dst_x.fill(0.0);
                    return;
                }
                let x_off = x * stride_x;
                dst_x.fill(0.0);
                for y in 1..(ny - 1) {
                    let ym = x_off + (y - 1) * nz;
                    let y0 = x_off + y * nz;
                    let yp = x_off + (y + 1) * nz;
                    let dy = y * nz;
                    for z in 1..(nz - 1) {
                        dst_x[dy + z] =
                            0.25 * scratch[ym + z] + 0.50 * scratch[y0 + z] + 0.25 * scratch[yp + z];
                    }
                }
            });
        // Z pass (parallel per X slab)
        scratch
            .par_chunks_mut(stride_x)
            .enumerate()
            .for_each(|(x, dst_x)| {
                if x == 0 || x + 1 >= nx {
                    dst_x.fill(0.0);
                    return;
                }
                let x_off = x * stride_x;
                dst_x.fill(0.0);
                for y in 1..(ny - 1) {
                    let y_off = y * nz;
                    let src_y = &field[x_off + y_off..x_off + y_off + nz];
                    let dst_y = &mut dst_x[y_off..y_off + nz];
                    for z in 1..(nz - 1) {
                        dst_y[z] = 0.25 * src_y[z - 1] + 0.50 * src_y[z] + 0.25 * src_y[z + 1];
                    }
                }
            });
        std::mem::swap(&mut field, &mut scratch);
    }

    let max_val = field.iter().copied().fold(0.0f32, f32::max);
    if max_val <= 1e-5 {
        return;
    }
    let iso = (0.44 * max_val).clamp(0.14, 0.45);

    // Dual Surface Nets: 1 smooth sub-voxel vertex per isosurface-crossing cell
    let cx_n = nx - 1;
    let cy_n = ny - 1;
    let cz_n = nz - 1;
    let cidx = |x: usize, y: usize, z: usize| -> usize { (x * cy_n + y) * cz_n + z };
    let mut cell_vert = vec![u32::MAX; cx_n * cy_n * cz_n];
    let mut positions: Vec<Vec3> = Vec::new();

    const CORNERS: [[f32; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    const EDGES: [(usize, usize); 12] = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];

    let step_f = step as f32;
    let step_half = 0.5 * (step_f - 1.0);

    for x in 0..cx_n {
        for y in 0..cy_n {
            for z in 0..cz_n {
                let vals = [
                    field[fidx(x, y, z)],
                    field[fidx(x + 1, y, z)],
                    field[fidx(x, y + 1, z)],
                    field[fidx(x + 1, y + 1, z)],
                    field[fidx(x, y, z + 1)],
                    field[fidx(x + 1, y, z + 1)],
                    field[fidx(x, y + 1, z + 1)],
                    field[fidx(x + 1, y + 1, z + 1)],
                ];
                let mut mask = 0u8;
                for (bit, &v) in vals.iter().enumerate() {
                    if v >= iso {
                        mask |= 1 << bit;
                    }
                }
                if mask == 0 || mask == 0xff {
                    continue;
                }

                let mut acc = Vec3::ZERO;
                let mut crossings = 0u32;
                for (a, b) in EDGES {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va >= iso) != (vb >= iso) {
                        let denom = vb - va;
                        let t = if denom.abs() > 1e-7 {
                            ((iso - va) / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let pa = Vec3::from_array(CORNERS[a]);
                        let pb = Vec3::from_array(CORNERS[b]);
                        acc += pa.lerp(pb, t);
                        crossings += 1;
                    }
                }
                if crossings == 0 {
                    continue;
                }
                let local = acc / crossings as f32;
                let gx_f = x as f32 + local.x;
                let gy_f = y as f32 + local.y;
                let gz_f = z as f32 + local.z;
                let il_f = min_il as f32 + (gx_f - 2.0) * step_f + step_half;
                let xl_f = min_xl as f32 + (gy_f - 2.0) * step_f + step_half;
                let z_f = min_z as f32 + (gz_f - 2.0) * step_f + step_half;

                cell_vert[cidx(x, y, z)] = positions.len() as u32;
                positions.push(grid_to_scene(survey, il_f, xl_f, z_f, z_exag));
            }
        }
    }

    if positions.is_empty() {
        return;
    }

    let mut local_indices: Vec<u32> = Vec::new();
    let mut emit_quad = |v0: u32, v1: u32, v2: u32, v3: u32, flip: bool| {
        if v0 == u32::MAX || v1 == u32::MAX || v2 == u32::MAX || v3 == u32::MAX {
            return;
        }
        let [a, b, c, d] = if flip {
            [v0, v3, v2, v1]
        } else {
            [v0, v1, v2, v3]
        };
        // Split along shorter diagonal for smoother, more isotropic triangulation
        let d_ac = (positions[a as usize] - positions[c as usize]).length_squared();
        let d_bd = (positions[b as usize] - positions[d as usize]).length_squared();
        if d_ac <= d_bd {
            local_indices.extend_from_slice(&[a, b, c, a, c, d]);
        } else {
            local_indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    };

    // Emit one shared manifold quad for every interior grid edge crossing the isosurface
    for x in 0..cx_n {
        for y in 1..cy_n {
            for z in 1..cz_n {
                let a = field[fidx(x, y, z)] >= iso;
                let b = field[fidx(x + 1, y, z)] >= iso;
                if a != b {
                    emit_quad(
                        cell_vert[cidx(x, y - 1, z - 1)],
                        cell_vert[cidx(x, y, z - 1)],
                        cell_vert[cidx(x, y, z)],
                        cell_vert[cidx(x, y - 1, z)],
                        !a,
                    );
                }
            }
        }
    }
    for x in 1..cx_n {
        for y in 0..cy_n {
            for z in 1..cz_n {
                let a = field[fidx(x, y, z)] >= iso;
                let b = field[fidx(x, y + 1, z)] >= iso;
                if a != b {
                    emit_quad(
                        cell_vert[cidx(x - 1, y, z - 1)],
                        cell_vert[cidx(x - 1, y, z)],
                        cell_vert[cidx(x, y, z)],
                        cell_vert[cidx(x, y, z - 1)],
                        !a,
                    );
                }
            }
        }
    }
    for x in 1..cx_n {
        for y in 1..cy_n {
            for z in 0..cz_n {
                let a = field[fidx(x, y, z)] >= iso;
                let b = field[fidx(x, y, z + 1)] >= iso;
                if a != b {
                    emit_quad(
                        cell_vert[cidx(x - 1, y - 1, z)],
                        cell_vert[cidx(x, y - 1, z)],
                        cell_vert[cidx(x, y, z)],
                        cell_vert[cidx(x - 1, y, z)],
                        !a,
                    );
                }
            }
        }
    }

    if local_indices.is_empty() {
        return;
    }

    // 3 iterations of Taubin λ / μ fairing: removes all grid faceting with ZERO volume shrinkage!
    let v_count = positions.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); v_count];
    for tri in local_indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        for (u, v) in [(a, b), (b, c), (c, a), (b, a), (c, b), (a, c)] {
            if !adj[u].contains(&v) {
                adj[u].push(v);
            }
        }
    }
    let mut tmp = vec![Vec3::ZERO; v_count];
    for _ in 0..3 {
        // Shrink step (λ = 0.50) — parallel over vertices
        tmp.par_iter_mut().enumerate().for_each(|(i, dst)| {
            let nbs = &adj[i];
            if nbs.is_empty() {
                *dst = positions[i];
            } else {
                let mut avg = Vec3::ZERO;
                for &nb in nbs {
                    avg += positions[nb];
                }
                avg /= nbs.len() as f32;
                *dst = positions[i] + 0.50 * (avg - positions[i]);
            }
        });
        // Inflate step (μ = -0.53) — parallel over vertices
        positions.par_iter_mut().enumerate().for_each(|(i, dst)| {
            let nbs = &adj[i];
            if nbs.is_empty() {
                *dst = tmp[i];
            } else {
                let mut avg = Vec3::ZERO;
                for &nb in nbs {
                    avg += tmp[nb];
                }
                avg /= nbs.len() as f32;
                *dst = tmp[i] - 0.53 * (avg - tmp[i]);
            }
        });
    }

    // Smooth area-weighted vertex normals, guaranteed outward-pointing relative to body centroid
    let mut normals = vec![Vec3::ZERO; v_count];
    for tri in local_indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let fn_vec = (positions[i1] - positions[i0]).cross(positions[i2] - positions[i0]);
        normals[i0] += fn_vec;
        normals[i1] += fn_vec;
        normals[i2] += fn_vec;
    }

    let centroid = positions.iter().copied().fold(Vec3::ZERO, |a, b| a + b) / v_count as f32;
    let mut outward_score = 0.0f32;
    for i in 0..v_count {
        outward_score += normals[i].dot(positions[i] - centroid);
    }
    let flip_normals = outward_score < 0.0;

    let base_v = out.mesh_vertices.len() as u32;
    let body_col = [
        body.color[0],
        body.color[1],
        body.color[2],
        if body.color[3] >= 0.85 {
            1.0
        } else {
            body.color[3]
        },
    ];
    for i in 0..v_count {
        let mut n = normals[i].normalize_or_zero();
        if flip_normals {
            n = -n;
        }
        if n.length_squared() < 1e-4 {
            n = Vec3::Y;
        }
        out.mesh_vertices.push(InterpMeshVertex {
            pos: positions[i].to_array(),
            normal: n.to_array(),
            color: body_col,
        });
    }
    for tri in local_indices.chunks_exact(3) {
        if flip_normals {
            out.mesh_indices
                .extend_from_slice(&[base_v + tri[0], base_v + tri[2], base_v + tri[1]]);
        } else {
            out.mesh_indices
                .extend_from_slice(&[base_v + tri[0], base_v + tri[1], base_v + tri[2]]);
        }
    }
}

fn append_polygon_geometry(
    survey: &SurvInfo,
    z_exag: f32,
    poly: &Polygon3D,
    style: PolygonStyle3D,
    duplicates_visible_geobody: bool,
    out: &mut InterpSceneGeometry,
) {
    let n = poly.vertices.len();
    if n == 0 {
        return;
    }
    // Slight upward lift keeps horizon-draped polygons (closures, fault heaves, outlines)
    // razor-clean with zero Z-fighting against underlying surfaces.
    let lift = Vec3::Y * 0.0022;
    let pts: Vec<Vec3> = poly
        .vertices
        .iter()
        .map(|&[il, xl, z]| grid_to_scene(survey, il, xl, z, z_exag) + lift)
        .collect();
    let rim_col = [
        (poly.color[0] * 0.86 + 0.14).min(1.0),
        (poly.color[1] * 0.86 + 0.14).min(1.0),
        (poly.color[2] * 0.86 + 0.14).min(1.0),
        1.0,
    ];

    // Sleek, uniform-width 3D boundary tube (immune to 1px WebGPU line limits & aliasing!)
    if n >= 2 {
        // Thin dense Chaikin loops lightly in 3D scene space so huge 500-vertex outlines stay light & silky
        let mut loop_pts: Vec<Vec3> = Vec::with_capacity(n + 1);
        let min_seg_sq = 0.0035f32 * 0.0035f32;
        for &p in &pts {
            if loop_pts
                .last()
                .is_none_or(|prev| (*prev - p).length_squared() >= min_seg_sq)
            {
                loop_pts.push(p);
            }
        }
        if loop_pts.len() < 2 {
            loop_pts = pts.clone();
        }
        if poly.closed && loop_pts.len() >= 3 {
            loop_pts.push(loop_pts[0]);
        }
        let tube_r = if poly.closed { 0.0018 } else { 0.0020 };
        append_polyline_tube(&loop_pts, tube_r, 6, rim_col, out);
    }

    // Only draw a 3D pin for a single unlinked first click; multi-vertex polygons render cleanly
    // as sleek 3D boundary collars with zero vertex spheres.
    if n == 1 {
        append_smooth_sphere(pts[0], 0.0058, rim_col, out);
    }

    // Measure 3D non-planarity so sinuous/folded 3D outlines (e.g. meandering channels across steep
    // structural relief) NEVER emit flat ear-clipped chord wedges cutting across horizons!
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for &p in &pts {
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    let ext = bmax - bmin;
    let horiz_span = ext.x.hypot(ext.z).max(0.04);
    let is_non_planar = ext.y > 0.22 * horiz_span;

    let fill_alpha = match style {
        PolygonStyle3D::Outline => 0.0,
        PolygonStyle3D::SubtleTint => {
            if duplicates_visible_geobody || is_non_planar {
                0.0
            } else {
                (poly.color[3] * 0.14).clamp(0.08, 0.16)
            }
        }
        PolygonStyle3D::Filled => {
            if is_non_planar {
                0.0
            } else {
                (poly.color[3] * 0.28).clamp(0.14, 0.30)
            }
        }
    };

    // Concave-safe ear-clipped whisper-glass fill ONLY when planar, closed, filled & non-duplicate
    if poly.closed && poly.filled && n >= 3 && fill_alpha > 0.01 {
        let fill_pts: Vec<Vec3> = pts.iter().map(|&p| p - Vec3::Y * 0.0008).collect();
        let (normal, tris) = triangulate_polygon_3d(&fill_pts);
        if !tris.is_empty() {
            let fill_col = [poly.color[0], poly.color[1], poly.color[2], fill_alpha];
            let base = out.mesh_vertices.len() as u32;
            for &p in &fill_pts {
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
    fn geobody_mesh_builds_smooth_surface_nets_manifold_with_non_blocky_normals() {
        let survey = SurvInfo {
            name: "MeshTest".into(),
            inline: RangeStep::new(1, 12, 1),
            crossline: RangeStep::new(1, 12, 1),
            z: ZRange::new(0.0, 4.0, 12),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut brick = VolumeBrick::zeros(12, 12, 12);
        // 3x3x3 solid body
        for il in 4..7 {
            for xl in 4..7 {
                for z in 4..7 {
                    brick.set(il, xl, z, 5.0);
                }
            }
        }
        let bodies = extract_geobodies(&brick, &survey, 3.0, true, 1, 4, "test");
        assert_eq!(bodies.len(), 1);
        let geom = build_interp_geometry_with_geobodies(&survey, 1.0, &[], 5.0, &[], &[], &[], &bodies);
        assert!(geom.mesh_vertices.len() >= 24, "expected smooth surface nets vertices");
        assert!(geom.mesh_indices.len() >= 72 && geom.mesh_indices.len() % 3 == 0);

        // Verify all normals are unit-length AND smooth (not strictly axis-aligned cube faces!)
        let mut oblique_normals = 0usize;
        for v in &geom.mesh_vertices {
            let n = Vec3::from_array(v.normal);
            assert!((n.length() - 1.0).abs() < 1e-2, "normal not normalized: {n:?}");
            let max_axis = n.x.abs().max(n.y.abs()).max(n.z.abs());
            if max_axis < 0.96 {
                oblique_normals += 1;
            }
        }
        assert!(
            oblique_normals > geom.mesh_vertices.len() / 2,
            "expected smooth organic vertex normals instead of axis-aligned cubes"
        );
    }

    #[test]
    fn fault_spline_lofting_produces_smooth_dip_accurate_mesh() {
        let survey = SurvInfo {
            name: "FaultTest".into(),
            inline: RangeStep::new(1, 16, 1),
            crossline: RangeStep::new(1, 16, 1),
            z: ZRange::new(0.0, 4.0, 16),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut fault = FaultSurface::new("F1", [0.95, 0.3, 0.3, 1.0]);
        fault.add_pick(3.0, 4.0, 2.0);
        fault.add_pick(3.0, 7.0, 7.0);
        fault.add_pick(3.0, 11.0, 13.0);
        fault.start_new_stick();
        fault.add_pick(11.0, 4.0, 2.0);
        fault.add_pick(11.0, 7.5, 7.0);
        fault.add_pick(11.0, 12.0, 13.0);

        let geom = build_interp_geometry(&survey, 1.0, &[], 5.0, &[fault], &[], &[]);
        // Lofted surface occupies the first 9 columns x 24 rows = 216 vertices, followed by
        // solid 3D rim tubes, stick tubes, and pick spheres so faults are unmistakably visible.
        assert!(geom.mesh_vertices.len() > 9 * 24);
        // Dipping fault surface normals MUST have a significant non-zero Y component (not fake vertical!)
        let surf_verts = &geom.mesh_vertices[..(9 * 24)];
        let avg_abs_ny: f32 = surf_verts
            .iter()
            .map(|v| v.normal[1].abs())
            .sum::<f32>()
            / surf_verts.len() as f32;
        assert!(avg_abs_ny > 0.2, "expected true dipping fault normals, got avg |ny|={avg_abs_ny}");
    }

    #[test]
    fn single_pick_and_single_stick_faults_emit_visible_3d_tubes_and_pins() {
        let survey = SurvInfo {
            name: "SingleStick".into(),
            inline: RangeStep::new(1, 16, 1),
            crossline: RangeStep::new(1, 16, 1),
            z: ZRange::new(0.0, 4.0, 16),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        // Even a single picked point must produce a visible 3D sphere pin
        let mut f1 = FaultSurface::new("F_OnePt", [0.95, 0.28, 0.72, 1.0]);
        f1.add_pick(5.0, 6.0, 4.0);
        let g1 = build_interp_geometry(&survey, 1.0, &[], 5.0, &[f1.clone()], &[], &[]);
        assert!(
            g1.mesh_vertices.len() >= 42 && !g1.mesh_indices.is_empty(),
            "single fault pick must emit visible 3D pin mesh"
        );

        // Adding a second pick on the same stick must also emit a solid 3D stick tube
        f1.add_pick(5.0, 9.0, 11.0);
        let g2 = build_interp_geometry(&survey, 1.0, &[], 5.0, &[f1], &[], &[]);
        assert!(
            g2.mesh_vertices.len() > g1.mesh_vertices.len() * 2,
            "single fault stick must emit 3D cylindrical tube + pins"
        );
    }

    #[test]
    fn horizon_visual_smoothing_removes_jitter_while_preserving_fault_tear() {
        let mut raw = vec![10.0f32; 8 * 8];
        for il in 0..8 {
            for xl in 0..8 {
                if xl >= 4 {
                    raw[il * 8 + xl] = 22.0; // 12-sample fault throw > max_tear=4.0
                } else if (il + xl) % 2 == 0 {
                    raw[il * 8 + xl] = 10.6; // subtle +/-0.3 jitter
                } else {
                    raw[il * 8 + xl] = 9.4;
                }
            }
        }
        let smooth = smooth_horizon_grid_visual(&raw, 8, 8, 4.0, 2);
        // Jitter on footwall should be substantially damped toward 10.0
        assert!((smooth[3 * 8 + 2] - 10.0).abs() < 0.25);
        // Fault throw across xl=3 -> xl=4 must stay sharp (not smeared across the fault!)
        assert!(smooth[3 * 8 + 3] < 10.8);
        assert!(smooth[3 * 8 + 4] > 21.5);
    }

    #[test]
    fn dual_diagonal_horizon_triangulation_fills_all_three_corner_boundary_quads_and_color_modes() {
        let survey = SurvInfo {
            name: "TriTest".into(),
            inline: RangeStep::new(1, 4, 1),
            crossline: RangeStep::new(1, 4, 1),
            z: ZRange::new(0.0, 4.0, 16),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        // A 2x2 quad missing v11 (so v00-v10-v01 uses the anti-diagonal v10-v01!)
        let mut hor = Horizon3D::new("DiagBorder", 4, 4, [1.0, 0.7, 0.2, 1.0]);
        hor.set(0, 0, 6.0);
        hor.set(0, 1, 6.2);
        hor.set(1, 0, 6.3);
        hor.draped_attr = vec![0.4f32; 16].into();

        for mode in [
            HorizonColorMode::DepthSpectrum,
            HorizonColorMode::SolidColor,
            HorizonColorMode::AmplitudeDraped,
            HorizonColorMode::DipMagnitude,
            HorizonColorMode::AzimuthRelief,
        ] {
            hor.color_mode = mode;
            let geom = build_interp_geometry(&survey, 1.0, &[hor.clone()], 5.0, &[], &[], &[]);
            assert_eq!(
                geom.mesh_indices.len(),
                3,
                "anti-diagonal 3-corner boundary quad must emit 1 triangle for mode {mode:?}"
            );
        }
    }

    #[test]
    fn adaptive_horizon_lod_strides_large_grid_and_reaches_exact_boundaries() {
        let survey = SurvInfo {
            name: "LargeSurvey".into(),
            inline: RangeStep::new(1, 640, 1),
            crossline: RangeStep::new(1, 640, 1),
            z: ZRange::new(0.0, 4.0, 128),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut hor = Horizon3D::new("BigHor", 640, 640, [0.2, 0.8, 0.9, 1.0]);
        for il in 0..640 {
            for xl in 0..640 {
                hor.set(il, xl, 40.0 + 0.02 * il as f32 + 0.01 * xl as f32);
            }
        }
        let geom = build_interp_geometry(&survey, 1.0, &[hor], 5.0, &[], &[], &[]);
        // Full 640x640 would emit 409,600 vertices; adaptive LOD must stride to <= ~321x321 (~103K verts)
        assert!(
            geom.mesh_vertices.len() > 80_000 && geom.mesh_vertices.len() < 115_000,
            "expected strided 640x640 horizon vertex count ~103k, got {}",
            geom.mesh_vertices.len()
        );
        // Verify exact survey corner boundary coverage (norm_to_scene spans [-hx..+hx], [-hz..+hz])
        let half = survey.scene_half_extents(1.0);
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_z, mut max_z) = (f32::INFINITY, f32::NEG_INFINITY);
        for v in &geom.mesh_vertices {
            assert!(v.normal[0].is_finite() && v.normal[1].is_finite() && v.normal[2].is_finite());
            min_x = min_x.min(v.pos[0]);
            max_x = max_x.max(v.pos[0]);
            min_z = min_z.min(v.pos[2]);
            max_z = max_z.max(v.pos[2]);
        }
        assert!((min_x + half.x).abs() < 1e-3 && (max_x - half.x).abs() < 1e-3);
        assert!((min_z + half.z).abs() < 1e-3 && (max_z - half.z).abs() < 1e-3);
    }

    #[test]
    fn interp_mesh_cache_reuses_geobodies_and_builds_slice_intersections_independently() {
        let survey = SurvInfo {
            name: "CacheSurvey".into(),
            inline: RangeStep::new(1, 24, 1),
            crossline: RangeStep::new(1, 24, 1),
            z: ZRange::new(0.0, 4.0, 24),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut hor = Horizon3D::new("TopReservoir", 24, 24, [0.9, 0.6, 0.1, 1.0]);
        for il in 0..24 {
            for xl in 0..24 {
                hor.set(il, xl, 12.0 + 0.1 * il as f32);
            }
        }
        let mut fault = FaultSurface::new("F_Main", [0.95, 0.2, 0.6, 1.0]);
        fault.add_pick(6.0, 6.0, 4.0);
        fault.add_pick(6.0, 12.0, 18.0);
        fault.start_new_stick();
        fault.add_pick(16.0, 6.0, 4.0);
        fault.add_pick(16.0, 12.0, 18.0);

        let mut voxels = Vec::new();
        for i in 8..13u32 {
            for x in 8..13u32 {
                for z in 8..13u32 {
                    voxels.push([i, x, z]);
                }
            }
        }
        let body = Geobody3D {
            id: 1,
            name: "SaltBody".into(),
            color: [0.3, 0.85, 0.95, 0.9],
            visible: true,
            voxels: voxels.into(),
            bbox_min: [8, 8, 8],
            bbox_max: [12, 12, 12],
            centroid_grid: [10.0, 10.0, 10.0],
            peak_value: 2.0,
            mean_value: 1.5,
            snr: 4.0,
            gross_rock_volume_m3: 1000.0,
            provenance: "test".into(),
        };

        let mut cache = InterpMeshCache::default();
        let static_opts = MeshBuildOptions {
            active_slices: None,
            show_slice_intersections: false,
            show_well_log_ribbons: false,
            agent_scan_roi: None,
            ..Default::default()
        };
        let g1 = cache.build_studio_geometry(
            &survey,
            1.0,
            &[hor.clone()],
            5.0,
            &[fault.clone()],
            &[],
            &[],
            &[body.clone()],
            &[],
            None,
            &[],
            &HighlightState::default(),
            static_opts.clone(),
        );
        assert!(!g1.mesh_vertices.is_empty());
        assert_eq!(cache.horizons.len(), 1);
        assert_eq!(cache.faults.len(), 1);
        assert_eq!(cache.geobodies.len(), 1);

        // Second static build hits cache with identical vertex/index counts
        let g2 = cache.build_studio_geometry(
            &survey,
            1.0,
            &[hor.clone()],
            5.0,
            &[fault.clone()],
            &[],
            &[],
            &[body.clone()],
            &[],
            None,
            &[],
            &HighlightState::default(),
            static_opts,
        );
        assert_eq!(g1.mesh_vertices.len(), g2.mesh_vertices.len());
        assert_eq!(g1.mesh_indices.len(), g2.mesh_indices.len());

        // Dynamic slice intersections build cleanly without altering static cache entries
        let slice_g_a = cache.build_slice_intersections(
            &survey,
            1.0,
            &[hor.clone()],
            &[fault.clone()],
            &[body.clone()],
            5.0,
            [10, 10, 10],
            [true, true, true],
        );
        let slice_g_b = cache.build_slice_intersections(
            &survey,
            1.0,
            &[hor.clone()],
            &[fault],
            &[body],
            5.0,
            [11, 10, 10],
            [true, true, true],
        );
        assert!(!slice_g_a.mesh_vertices.is_empty());
        assert!(!slice_g_b.mesh_vertices.is_empty());
        assert_eq!(cache.horizons.len(), 1);
        assert_eq!(cache.faults.len(), 1);
        assert_eq!(cache.geobodies.len(), 1);

        // Horizon ΔZ visual diff mode emits both diverging ΔZ surface + ghost wireframe lines
        let mut hor_mod = hor;
        hor_mod.snapshot_for_diff();
        for il in 4..12 {
            for xl in 4..12 {
                if let Some(z) = hor_mod.get(il, xl) {
                    hor_mod.set(il, xl, z + 1.5);
                }
            }
        }
        let stats = hor_mod.diff_stats(&survey).expect("diff stats");
        assert!(stats.changed_cells >= 64);
        let diff_geom = cache.build_studio_geometry(
            &survey,
            1.0,
            &[hor_mod],
            5.0,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            &[],
            &HighlightState::default(),
            MeshBuildOptions {
                show_horizon_diff: Some("*".into()),
                ..MeshBuildOptions::default()
            },
        );
        assert!(!diff_geom.mesh_vertices.is_empty());
        assert!(!diff_geom.line_vertices.is_empty(), "ghost wireframe missing");
    }

    #[test]
    fn polygon_3d_uses_crisp_perimeter_tube_and_suppresses_duplicate_or_nonplanar_fill() {
        let survey = SurvInfo {
            name: "Poly3DTest".into(),
            inline: RangeStep::new(1, 32, 1),
            crossline: RangeStep::new(1, 32, 1),
            z: ZRange::new(0.0, 4.0, 64),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut flat_poly = Polygon3D::new("Closure 1", "Closure", [0.98, 0.57, 0.24, 1.0]);
        for [i, x] in [[8.0, 8.0], [18.0, 8.0], [18.0, 18.0], [8.0, 18.0]] {
            flat_poly.add_vertex(i, x, 20.0);
        }

        // 1. Outline mode emits opaque crisp perimeter tube (alpha=1.0), ZERO translucent slab!
        let g_out = build_interp_geometry_studio(
            &survey,
            1.0,
            &[],
            5.0,
            &[],
            &[],
            &[],
            &[],
            &[flat_poly.clone()],
            None,
            &[],
            &HighlightState::default(),
            MeshBuildOptions {
                polygon_style_3d: PolygonStyle3D::Outline,
                ..Default::default()
            },
        );
        assert!(!g_out.mesh_indices.is_empty(), "outline mode must emit 3D perimeter tube");
        assert!(
            g_out.mesh_vertices.iter().all(|v| v.color[3] >= 0.99),
            "outline mode must not emit translucent fill sheets"
        );

        // 2. SubtleTint on standalone planar polygon adds whisper-subtle glass fill (alpha <= 0.16)
        let g_tint = build_interp_geometry_studio(
            &survey,
            1.0,
            &[],
            5.0,
            &[],
            &[],
            &[],
            &[],
            &[flat_poly.clone()],
            None,
            &[],
            &HighlightState::default(),
            MeshBuildOptions {
                polygon_style_3d: PolygonStyle3D::SubtleTint,
                ..Default::default()
            },
        );
        let fill_verts: Vec<&InterpMeshVertex> = g_tint
            .mesh_vertices
            .iter()
            .filter(|v| v.color[3] < 0.5)
            .collect();
        assert!(!fill_verts.is_empty(), "standalone planar polygon should emit subtle tint");
        assert!(
            fill_verts.iter().all(|v| v.color[3] <= 0.17),
            "subtle tint alpha must stay whisper-light (<= 0.16)"
        );

        // 3. Strongly non-planar 3D polygon suppresses flat ear-clipped fill completely!
        let mut curved_poly = Polygon3D::new("SteepChannel", "Channel", [0.2, 0.85, 0.95, 1.0]);
        curved_poly.add_vertex(8.0, 8.0, 5.0);
        curved_poly.add_vertex(14.0, 8.0, 52.0);
        curved_poly.add_vertex(14.0, 14.0, 52.0);
        curved_poly.add_vertex(8.0, 14.0, 5.0);
        let g_curved = build_interp_geometry_studio(
            &survey,
            1.0,
            &[],
            5.0,
            &[],
            &[],
            &[],
            &[],
            &[curved_poly],
            None,
            &[],
            &HighlightState::default(),
            MeshBuildOptions {
                polygon_style_3d: PolygonStyle3D::SubtleTint,
                ..Default::default()
            },
        );
        assert!(
            g_curved.mesh_vertices.iter().all(|v| v.color[3] >= 0.99),
            "strongly non-planar 3D polygons must suppress flat chord fill"
        );
    }

    #[test]
    fn survey_spanning_regional_roi_boxes_are_suppressed_unless_spotlighted() {
        let survey = SurvInfo {
            name: "RoiSuppress".into(),
            inline: RangeStep::new(1, 32, 1),
            crossline: RangeStep::new(1, 32, 1),
            z: ZRange::new(0.0, 4.0, 32),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut st = GeologicalStructure::new(1, "Polygonal Fault Tier 1", "Polygonal Fault Tier", [16, 16, 16]);
        st.roi_min = [0, 0, 10];
        st.roi_max = [31, 31, 20];
        st.members = vec![GeometryRef::RoiBox {
            min: st.roi_min,
            max: st.roi_max,
        }];

        // Unhighlighted: zero giant red box lines wrapping the cube!
        let g_idle = build_interp_geometry_studio(
            &survey,
            1.0,
            &[],
            5.0,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            &[st.clone()],
            &HighlightState::default(),
            MeshBuildOptions::default(),
        );
        assert!(
            g_idle.line_vertices.is_empty(),
            "survey-spanning ROI zone must not emit clutter wireframe box when unhighlighted"
        );

        // Spotlighted: emits crisp full highlight box!
        let mut hl = HighlightState::default();
        hl.active_structure_ids = vec![1];
        let g_hl = build_interp_geometry_studio(
            &survey,
            1.0,
            &[],
            5.0,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            &[st],
            &hl,
            MeshBuildOptions::default(),
        );
        assert!(
            !g_hl.line_vertices.is_empty(),
            "spotlighted regional ROI zone should display its highlight frame"
        );
    }
}
