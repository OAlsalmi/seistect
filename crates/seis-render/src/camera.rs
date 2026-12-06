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

    pub fn view_top_down(&mut self) {
        self.target = Vec3::ZERO;
        self.yaw = 0.0;
        self.pitch = 1.54;
        self.distance = 1.75;
    }

    pub fn view_inline(&mut self) {
        self.target = Vec3::ZERO;
        self.yaw = 0.0;
        self.pitch = 0.06;
        self.distance = 1.75;
    }

    pub fn view_crossline(&mut self) {
        self.target = Vec3::ZERO;
        self.yaw = std::f32::consts::FRAC_PI_2;
        self.pitch = 0.06;
        self.distance = 1.75;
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
        let forward = (self.target - self.eye()).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let scale = self.distance * 0.0018;
        self.target += (-right * dx + up * dy) * scale;
    }

    pub fn zoom(&mut self, scroll_delta: f32) {
        let factor = (-scroll_delta * 0.0018).exp();
        self.distance = (self.distance * factor).clamp(0.35, 8.0);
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

        // Full sweep vector from fraction 0 -> 1 in 3D scene space for each slice axis.
        let (p0, p1) = match axis {
            SliceAxis::Inline => (Vec3::new(0.0, 0.0, -h.z), Vec3::new(0.0, 0.0, h.z)),
            SliceAxis::Crossline => (Vec3::new(-h.x, 0.0, 0.0), Vec3::new(h.x, 0.0, 0.0)),
            SliceAxis::ZSlice => (Vec3::new(0.0, h.y, 0.0), Vec3::new(0.0, -h.y, 0.0)),
        };

        let proj_px = |p: Vec3| -> [f32; 2] {
            let c = vp * Vec4::new(p.x, p.y, p.z, 1.0);
            let w = c.w.abs().max(1e-5);
            let ndc_x = c.x / w;
            let ndc_y = c.y / w;
            [
                (ndc_x * 0.5 + 0.5) * viewport_w,
                (0.5 - ndc_y * 0.5) * viewport_h,
            ]
        };

        let s0 = proj_px(p0);
        let s1 = proj_px(p1);
        let vx = s1[0] - s0[0];
        let vy = s1[1] - s0[1];
        let len_sq = vx * vx + vy * vy;
        if len_sq < 25.0 {
            // Axis points almost directly toward camera; fall back to vertical drag.
            return dy_px / viewport_h.max(100.0);
        }
        (dx_px * vx + dy_px * vy) / len_sq
    }

    /// Intersect a screen ray with all visible orthogonal slices and return the closest hit in grid indices.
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
        let (ro, rd) = self.screen_ray(ndc_x, ndc_y, aspect);
        let h = survey.scene_half_extents(z_exaggeration);
        let max_il = survey.n_il().saturating_sub(1) as f32;
        let max_xl = survey.n_xl().saturating_sub(1) as f32;
        let max_z = survey.n_z().saturating_sub(1) as f32;

        let u_il = if max_il > 0.0 { il_idx as f32 / max_il } else { 0.5 };
        let u_xl = if max_xl > 0.0 { xl_idx as f32 / max_xl } else { 0.5 };
        let u_z = if max_z > 0.0 { z_idx as f32 / max_z } else { 0.5 };

        let mut best: Option<SlicePickHit> = None;

        // 1. Inline plane: constant scene Z = (u_il * 2 - 1) * h.z
        if show_inline && rd.z.abs() > 1e-6 {
            let plane_z = (u_il * 2.0 - 1.0) * h.z;
            let t = (plane_z - ro.z) / rd.z;
            if t > 0.0 {
                let p = ro + rd * t;
                if p.x.abs() <= h.x && p.y.abs() <= h.y {
                    let hit = SlicePickHit {
                        axis: SliceAxis::Inline,
                        il_f: il_idx as f32,
                        xl_f: ((p.x / h.x) * 0.5 + 0.5).clamp(0.0, 1.0) * max_xl,
                        z_f: (0.5 - (p.y / h.y) * 0.5).clamp(0.0, 1.0) * max_z,
                        t,
                    };
                    if best.is_none_or(|b| hit.t < b.t) {
                        best = Some(hit);
                    }
                }
            }
        }

        // 2. Crossline plane: constant scene X = (u_xl * 2 - 1) * h.x
        if show_crossline && rd.x.abs() > 1e-6 {
            let plane_x = (u_xl * 2.0 - 1.0) * h.x;
            let t = (plane_x - ro.x) / rd.x;
            if t > 0.0 {
                let p = ro + rd * t;
                if p.z.abs() <= h.z && p.y.abs() <= h.y {
                    let hit = SlicePickHit {
                        axis: SliceAxis::Crossline,
                        il_f: ((p.z / h.z) * 0.5 + 0.5).clamp(0.0, 1.0) * max_il,
                        xl_f: xl_idx as f32,
                        z_f: (0.5 - (p.y / h.y) * 0.5).clamp(0.0, 1.0) * max_z,
                        t,
                    };
                    if best.is_none_or(|b| hit.t < b.t) {
                        best = Some(hit);
                    }
                }
            }
        }

        // 3. Z-slice plane: constant scene Y = (1 - u_z * 2) * h.y
        if show_zslice && rd.y.abs() > 1e-6 {
            let plane_y = (1.0 - u_z * 2.0) * h.y;
            let t = (plane_y - ro.y) / rd.y;
            if t > 0.0 {
                let p = ro + rd * t;
                if p.x.abs() <= h.x && p.z.abs() <= h.z {
                    let hit = SlicePickHit {
                        axis: SliceAxis::ZSlice,
                        il_f: ((p.z / h.z) * 0.5 + 0.5).clamp(0.0, 1.0) * max_il,
                        xl_f: ((p.x / h.x) * 0.5 + 0.5).clamp(0.0, 1.0) * max_xl,
                        z_f: z_idx as f32,
                        t,
                    };
                    if best.is_none_or(|b| hit.t < b.t) {
                        best = Some(hit);
                    }
                }
            }
        }

        best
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
}
