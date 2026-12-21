use glam::{Mat4, Vec3, Vec4};
use seis_core::{SliceAxis, SurvInfo};

/// Result of raycasting a screen click onto the front-most visible 3D seismic slice.
#[derive(Debug, Clone, Copy)]
pub struct SlicePickHit {
    pub axis: SliceAxis,
    pub il_f: f32,
    pub xl_f: f32,
    pub z_f: f32,
    pub t: f32,
}

/// Identifies either one of the 3 primary orthogonal slices or a user-added georeferenced slice object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SliceRef {
    Primary(SliceAxis),
    Extra(u64),
}

/// Raycast hit identifying the exact slice object (primary or extra) and its 3D survey coordinates.
#[derive(Debug, Clone, Copy)]
pub struct MultiSlicePickHit {
    pub slice: SliceRef,
    pub hit: SlicePickHit,
}

/// Interactive 3D orbit/pan/zoom camera for seismic survey navigation.
#[derive(Debug, Clone)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_rad: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: 0.72,
            pitch: 0.46,
            distance: 1.95,
            fov_y_rad: 42.0f32.to_radians(),
        }
    }
}

impl OrbitCamera {
    pub fn reset_isometric(&mut self) {
        *self = Self::default();
    }

    pub fn fit_all(&mut self) {
        self.target = Vec3::ZERO;
        self.distance = 1.85;
    }

    pub fn view_top_down(&mut self) {
        self.yaw = 0.0;
        self.pitch = 1.54;
    }

    pub fn view_bottom(&mut self) {
        self.yaw = 0.0;
        self.pitch = -1.54;
    }

    pub fn view_inline(&mut self) {
        self.yaw = 0.0;
        self.pitch = 0.02;
    }

    pub fn view_inline_opposite(&mut self) {
        self.yaw = std::f32::consts::PI;
        self.pitch = 0.02;
    }

    pub fn view_crossline(&mut self) {
        self.yaw = std::f32::consts::FRAC_PI_2;
        self.pitch = 0.02;
    }

    pub fn view_crossline_opposite(&mut self) {
        self.yaw = -std::f32::consts::FRAC_PI_2;
        self.pitch = 0.02;
    }

    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        self.target + Vec3::new(self.distance * cp * sy, self.distance * sp, self.distance * cp * cy)
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.007;
        self.pitch = (self.pitch + dy * 0.007).clamp(-1.55, 1.55);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        self.pan_viewport(dx, dy, 720.0);
    }

    pub fn pan_viewport(&mut self, dx: f32, dy: f32, viewport_h: f32) {
        let forward = (self.target - self.eye()).normalize_or_zero();
        let mut right = forward.cross(Vec3::Y);
        if right.length_squared() < 1e-4 {
            right = Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin());
        }
        right = right.normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let world_h = 2.0 * self.distance * (0.5 * self.fov_y_rad).tan();
        let scale = world_h / viewport_h.max(120.0);
        self.target += (-right * dx + up * dy) * scale;
    }

    pub fn zoom(&mut self, scroll_delta: f32) {
        let factor = (-scroll_delta * 0.0018).exp();
        self.distance = (self.distance * factor).clamp(0.08, 8.0);
    }

    /// Zoom smoothly while drifting target slightly toward a world point under the cursor.
    pub fn zoom_toward(&mut self, scroll_delta: f32, cursor_world: Option<Vec3>) {
        let old_d = self.distance;
        self.zoom(scroll_delta);
        if let Some(pt) = cursor_world
            && scroll_delta > 0.0
            && old_d > 1e-4
        {
            let frac = ((old_d - self.distance) / old_d).clamp(0.0, 0.35);
            self.target = self.target.lerp(pt, frac * 0.65);
        }
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = Mat4::look_at_rh(self.eye(), self.target, Vec3::Y);
        let proj = Mat4::perspective_rh(self.fov_y_rad, aspect.max(0.1), 0.01, 50.0);
        proj * view
    }

    /// Construct a world-space ray `(origin, normalized_dir)` from NDC coordinates `[-1, 1]`.
    pub fn screen_ray(&self, ndc_x: f32, ndc_y: f32, aspect: f32) -> (Vec3, Vec3) {
        let inv = self.view_proj(aspect).inverse();
        let near_h = inv * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_h = inv * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let near = near_h.truncate() / near_h.w.max(1e-6);
        let far = far_h.truncate() / far_h.w.max(1e-6);
        (near, (far - near).normalize_or_zero())
    }

    /// Project a 2D pixel drag `(dx_px, dy_px)` onto the screen-space direction of a slice axis
    /// normal so dragging any slice moves intuitively in the exact visual direction on screen.
    /// Returns the delta in normalized `[0..1]` survey fraction along that slice axis.
    pub fn project_slice_drag(
        &self,
        axis: SliceAxis,
        dx_px: f32,
        dy_px: f32,
        viewport_w: f32,
        viewport_h: f32,
        survey: &SurvInfo,
        z_exaggeration: f32,
    ) -> f32 {
        let aspect = (viewport_w / viewport_h.max(1.0)).max(0.1);
        let vp = self.view_proj(aspect);
        let h = survey.scene_half_extents(z_exaggeration);

        // Project a small tangent segment around `self.target` (always in front of the camera)
        // so dragging never inverts when the camera is zoomed inside the seismic cube.
        let (p0, p1) = match axis {
            SliceAxis::Inline => (Vec3::new(0.0, 0.0, -h.z), Vec3::new(0.0, 0.0, h.z)),
            SliceAxis::Crossline => (Vec3::new(-h.x, 0.0, 0.0), Vec3::new(h.x, 0.0, 0.0)),
            SliceAxis::ZSlice => (Vec3::new(0.0, h.y, 0.0), Vec3::new(0.0, -h.y, 0.0)),
        };
        let sweep = p1 - p0;
        let frac_span = 0.1f32;
        let a = self.target - sweep * (frac_span * 0.5);
        let b = self.target + sweep * (frac_span * 0.5);

        let proj_px = |p: Vec3| -> Option<[f32; 2]> {
            let c = vp * Vec4::new(p.x, p.y, p.z, 1.0);
            if c.w <= 1e-5 {
                return None;
            }
            let ndc_x = c.x / c.w;
            let ndc_y = c.y / c.w;
            Some([
                (ndc_x * 0.5 + 0.5) * viewport_w,
                (0.5 - ndc_y * 0.5) * viewport_h,
            ])
        };

        let (Some(s0), Some(s1)) = (proj_px(a), proj_px(b)) else {
            return dy_px / viewport_h.max(100.0);
        };
        let vx = s1[0] - s0[0];
        let vy = s1[1] - s0[1];
        let len_sq = vx * vx + vy * vy;
        if len_sq < 0.25 {
            // Axis points almost directly toward camera; fall back to vertical drag.
            return dy_px / viewport_h.max(100.0);
        }
        ((dx_px * vx + dy_px * vy) / len_sq) * frac_span
    }

    /// Intersect a screen ray with all visible orthogonal slices and return the closest hit in grid indices.
    /// Intersect a ray from normalized device coordinates `[-1, 1]` against an arbitrary list
    /// of visible slices `(SliceRef, SliceAxis, index)`, returning the closest front hit (`t > 0`).
    pub fn pick_slices(
        &self,
        ndc_x: f32,
        ndc_y: f32,
        aspect: f32,
        survey: &SurvInfo,
        z_exaggeration: f32,
        candidates: &[(SliceRef, SliceAxis, usize)],
    ) -> Option<MultiSlicePickHit> {
        let (ro, rd) = self.screen_ray(ndc_x, ndc_y, aspect);
        let h = survey.scene_half_extents(z_exaggeration);
        let max_il = survey.n_il().saturating_sub(1) as f32;
        let max_xl = survey.n_xl().saturating_sub(1) as f32;
        let max_z = survey.n_z().saturating_sub(1) as f32;

        let mut best: Option<MultiSlicePickHit> = None;

        for &(slice_ref, axis, idx) in candidates {
            let hit_opt = match axis {
                SliceAxis::Inline => {
                    if rd.z.abs() > 1e-6 {
                        let u_il = if max_il > 0.0 {
                            (idx as f32 / max_il).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let plane_z = (u_il * 2.0 - 1.0) * h.z;
                        let t = (plane_z - ro.z) / rd.z;
                        if t > 0.0 {
                            let p = ro + rd * t;
                            if p.x.abs() <= h.x && p.y.abs() <= h.y {
                                Some(SlicePickHit {
                                    axis: SliceAxis::Inline,
                                    il_f: idx as f32,
                                    xl_f: ((p.x / h.x) * 0.5 + 0.5).clamp(0.0, 1.0) * max_xl,
                                    z_f: (0.5 - (p.y / h.y) * 0.5).clamp(0.0, 1.0) * max_z,
                                    t,
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                SliceAxis::Crossline => {
                    if rd.x.abs() > 1e-6 {
                        let u_xl = if max_xl > 0.0 {
                            (idx as f32 / max_xl).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let plane_x = (u_xl * 2.0 - 1.0) * h.x;
                        let t = (plane_x - ro.x) / rd.x;
                        if t > 0.0 {
                            let p = ro + rd * t;
                            if p.z.abs() <= h.z && p.y.abs() <= h.y {
                                Some(SlicePickHit {
                                    axis: SliceAxis::Crossline,
                                    il_f: ((p.z / h.z) * 0.5 + 0.5).clamp(0.0, 1.0) * max_il,
                                    xl_f: idx as f32,
                                    z_f: (0.5 - (p.y / h.y) * 0.5).clamp(0.0, 1.0) * max_z,
                                    t,
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                SliceAxis::ZSlice => {
                    if rd.y.abs() > 1e-6 {
                        let u_z = if max_z > 0.0 {
                            (idx as f32 / max_z).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let plane_y = (1.0 - u_z * 2.0) * h.y;
                        let t = (plane_y - ro.y) / rd.y;
                        if t > 0.0 {
                            let p = ro + rd * t;
                            if p.x.abs() <= h.x && p.z.abs() <= h.z {
                                Some(SlicePickHit {
                                    axis: SliceAxis::ZSlice,
                                    il_f: ((p.z / h.z) * 0.5 + 0.5).clamp(0.0, 1.0) * max_il,
                                    xl_f: ((p.x / h.x) * 0.5 + 0.5).clamp(0.0, 1.0) * max_xl,
                                    z_f: idx as f32,
                                    t,
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
            };

            if let Some(hit) = hit_opt
                && best.is_none_or(|b| hit.t < b.hit.t)
            {
                best = Some(MultiSlicePickHit {
                    slice: slice_ref,
                    hit,
                });
            }
        }

        best
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pick_active_slice(
        &self,
        ndc_x: f32,
        ndc_y: f32,
        aspect: f32,
        survey: &SurvInfo,
        il_idx: usize,
        xl_idx: usize,
        z_idx: usize,
        z_exaggeration: f32,
        show_inline: bool,
        show_crossline: bool,
        show_zslice: bool,
    ) -> Option<SlicePickHit> {
        let mut candidates = Vec::with_capacity(3);
        if show_inline {
            candidates.push((
                SliceRef::Primary(SliceAxis::Inline),
                SliceAxis::Inline,
                il_idx,
            ));
        }
        if show_crossline {
            candidates.push((
                SliceRef::Primary(SliceAxis::Crossline),
                SliceAxis::Crossline,
                xl_idx,
            ));
        }
        if show_zslice {
            candidates.push((
                SliceRef::Primary(SliceAxis::ZSlice),
                SliceAxis::ZSlice,
                z_idx,
            ));
        }
        self.pick_slices(ndc_x, ndc_y, aspect, survey, z_exaggeration, &candidates)
            .map(|m| m.hit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, ZDomain, ZRange};

    #[test]
    fn center_ray_hits_center_slices() {
        let cam = OrbitCamera::default();
        let si = SurvInfo {
            name: "T".into(),
            inline: RangeStep::new(1, 101, 1),
            crossline: RangeStep::new(1, 101, 1),
            z: ZRange::new(0.0, 4.0, 101),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let hit = cam
            .pick_active_slice(0.0, 0.0, 1.5, &si, 50, 50, 50, 1.0, true, true, true)
            .expect("center screen ray must hit center slice intersection");
        assert!((hit.il_f - 50.0).abs() < 0.5);
        assert!((hit.xl_f - 50.0).abs() < 0.5);
        assert!((hit.z_f - 50.0).abs() < 0.5);
    }

    #[test]
    fn multi_slice_pick_selects_closest_front_slice() {
        let cam = OrbitCamera::default();
        let si = SurvInfo {
            name: "T".into(),
            inline: RangeStep::new(1, 101, 1),
            crossline: RangeStep::new(1, 101, 1),
            z: ZRange::new(0.0, 4.0, 101),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let candidates = vec![
            (SliceRef::Primary(SliceAxis::Inline), SliceAxis::Inline, 20),
            (SliceRef::Extra(42), SliceAxis::Inline, 80),
        ];
        let hit = cam
            .pick_slices(0.0, 0.0, 1.5, &si, 1.0, &candidates)
            .expect("should hit nearer inline slice");
        assert_eq!(hit.slice, SliceRef::Extra(42));
        assert!((hit.hit.il_f - 80.0).abs() < 0.1);
    }

    #[test]
    fn slice_drag_projection_moves_z_down_on_downward_mouse_drag() {
        let cam = OrbitCamera::default();
        let si = SurvInfo {
            name: "T".into(),
            inline: RangeStep::new(1, 101, 1),
            crossline: RangeStep::new(1, 101, 1),
            z: ZRange::new(0.0, 4.0, 101),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let dz = cam.project_slice_drag(SliceAxis::ZSlice, 0.0, 40.0, 1000.0, 800.0, &si, 1.0);
        assert!(dz > 0.0, "dragging mouse downward should increase Z depth fraction, got {dz}");
    }

    #[test]
    fn camera_presets_produce_distinct_view_matrices_and_consistent_triad_up() {
        let mut cam = OrbitCamera::default();
        let vp_iso = cam.view_proj(1.5);
        cam.view_top_down();
        let vp_top = cam.view_proj(1.5);
        cam.view_inline();
        let vp_il = cam.view_proj(1.5);
        cam.view_crossline();
        let vp_xl = cam.view_proj(1.5);

        assert!(!(vp_iso - vp_top).abs_diff_eq(Mat4::ZERO, 1e-2));
        assert!(!(vp_top - vp_il).abs_diff_eq(Mat4::ZERO, 1e-2));
        assert!(!(vp_il - vp_xl).abs_diff_eq(Mat4::ZERO, 1e-2));

        // In top-down view (azimuth = 0), North (-Z) must project upward (+Y in view space).
        cam.view_top_down();
        let view_rot = glam::Mat3::from_mat4(Mat4::look_at_rh(cam.eye(), cam.target, Vec3::Y));
        let pn = view_rot * Vec3::new(0.0, 0.0, -1.0);
        assert!(pn.y > 0.9, "North must point up in top-down view, got {pn:?}");
    }
}
