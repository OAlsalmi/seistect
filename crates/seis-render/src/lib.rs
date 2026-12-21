pub mod brick_pool;
pub mod camera;
pub mod headless;
pub mod renderer;

pub use brick_pool::{
    BrickPoolBatch, DEFAULT_POOL_SLOT_GRID, POOL_APRON, POOL_BRICK_INNER, POOL_BRICK_PADDED,
    PaddedBrickUpload, VirtualBrickPool, brick_grid_dims, extract_padded_brick_from_full,
    pack_padded_brick_from_roi, padded_brick_sampling, select_visible_bricks_by_priority,
};
pub use camera::{MultiSlicePickHit, OrbitCamera, SlicePickHit, SliceRef};
pub use headless::HeadlessSeismicRenderer;
pub use renderer::{
    ExtraSliceUpload, LineVertex, MeshVertex, RenderFrameParams, SeismicRenderer,
    VolumeOpacityMode, VolumeRenderParams,
};

#[cfg(test)]
mod tests {
    #[test]
    fn wgsl_shaders_parse_and_validate() {
        let src = include_str!("shaders.wgsl");
        let module = naga::front::wgsl::parse_str(src).expect("WGSL parse failed");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator.validate(&module).expect("WGSL validation failed");
    }

    #[test]
    fn headless_msaa_renders_opaque_and_translucent_meshes() {
        let Ok(mut renderer) = crate::HeadlessSeismicRenderer::new() else {
            return;
        };
        let verts = [
            // Opaque triangle
            crate::MeshVertex {
                pos: [-0.4, -0.4, 0.0],
                normal: [0.0, 0.0, 1.0],
                color: [0.2, 0.85, 0.5, 1.0],
            },
            crate::MeshVertex {
                pos: [0.4, -0.4, 0.0],
                normal: [0.0, 0.0, 1.0],
                color: [0.2, 0.85, 0.5, 1.0],
            },
            crate::MeshVertex {
                pos: [0.0, 0.4, 0.0],
                normal: [0.0, 0.0, 1.0],
                color: [0.2, 0.85, 0.5, 1.0],
            },
            // Translucent triangle in front
            crate::MeshVertex {
                pos: [-0.3, -0.3, 0.2],
                normal: [0.0, 0.0, 1.0],
                color: [0.95, 0.35, 0.35, 0.55],
            },
            crate::MeshVertex {
                pos: [0.3, -0.3, 0.2],
                normal: [0.0, 0.0, 1.0],
                color: [0.95, 0.35, 0.35, 0.55],
            },
            crate::MeshVertex {
                pos: [0.0, 0.3, 0.2],
                normal: [0.0, 0.0, 1.0],
                color: [0.95, 0.35, 0.35, 0.55],
            },
        ];
        renderer.upload_interp_geometry(&verts, &[0, 1, 2, 3, 4, 5], &[]);
        let mut vol = crate::VolumeRenderParams::default();
        vol.enabled = true;
        let params = crate::RenderFrameParams {
            camera: crate::OrbitCamera::default(),
            show_inline: false,
            show_crossline: false,
            show_zslice: false,
            show_bbox: false,
            smooth_interp: true,
            highlighted_slice: None,
            highlighted_extra_slice: None,
            primary_mapper: seis_core::ColorMapper::default(),
            overlay_mapper: seis_core::ColorMapper::default(),
            overlay_enabled: false,
            volume: vol,
            show_horizon_contours: true,
            contour_opacity: 0.78,
            contour_spacing_world_y: 0.025,
            contour_origin_world_y: 0.35,
            background: [0.05, 0.06, 0.09],
        };
        let (w, h, bgra, _ms) = renderer.render_bgra(128, 128, &params);
        assert_eq!((w, h), (128, 128));
        assert_eq!(bgra.len(), 128 * 128 * 4);
        assert!(
            bgra.iter().any(|&b| b > 40),
            "expected non-black MSAA rendered pixels"
        );
    }

    #[test]
    fn headless_hdr_preintegrated_tricubic_volume_renders_all_opacity_modes() {
        let Ok(mut renderer) = crate::HeadlessSeismicRenderer::new() else {
            return;
        };
        // Synthetic 32^3 seismic bright-spot sphere inside transparent background
        let mut brick = seis_core::VolumeBrick::zeros(32, 32, 32);
        for il in 0..32 {
            for xl in 0..32 {
                for z in 0..32 {
                    let di = il as f32 - 16.0;
                    let dx = xl as f32 - 16.0;
                    let dz = z as f32 - 16.0;
                    let r2 = di * di + dx * dx + dz * dz;
                    if r2 < 49.0 {
                        let amp = (-r2 / 18.0).exp() * (dz * 0.65).cos() * 1.6;
                        brick.set(il, xl, z, amp);
                    }
                }
            }
        }
        renderer.upload_volume_3d(&brick);
        let mapper = seis_core::ColorMapper::default();
        renderer.update_luts(&mapper, &mapper);

        for mode in crate::VolumeOpacityMode::ALL {
            let mut vol = crate::VolumeRenderParams::default();
            vol.enabled = true;
            vol.opacity_mode = mode;
            vol.deadband = 0.25;
            vol.density = 3.0;
            vol.tricubic = true;
            vol.empty_space_skipping = true;
            vol.shadow_strength = 0.7;
            let params = crate::RenderFrameParams {
                camera: crate::OrbitCamera::default(),
                show_inline: false,
                show_crossline: false,
                show_zslice: false,
                show_bbox: false,
                smooth_interp: true,
                highlighted_slice: None,
                highlighted_extra_slice: None,
                primary_mapper: mapper.clone(),
                overlay_mapper: mapper.clone(),
                overlay_enabled: false,
                volume: vol,
                show_horizon_contours: false,
                contour_opacity: 0.0,
                contour_spacing_world_y: 0.025,
                contour_origin_world_y: 0.35,
                background: [0.04, 0.05, 0.08],
            };
            let (w, h, bgra, _ms) = renderer.render_bgra(128, 128, &params);
            assert_eq!((w, h), (128, 128));
            assert!(
                bgra.chunks_exact(4).any(|px| px[0] > 70 || px[1] > 70 || px[2] > 70),
                "expected visible HDR volume pixels for opacity mode {mode:?}"
            );
        }
    }

    #[test]
    fn headless_virtual_brick_pool_renders_seamlessly_across_multi_brick_boundary() {
        let Ok(mut renderer) = crate::HeadlessSeismicRenderer::new() else {
            return;
        };
        // 128 x 64 x 64 volume spanning 2 bricks across XL=64 seam, with a bright sphere
        // straddling the exact brick seam (xl = 64, il = 32, z = 32)!
        let n_il = 64;
        let n_xl = 128;
        let n_z = 64;
        let mut full = seis_core::VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    let di = il as f32 - 32.0;
                    let dx = xl as f32 - 64.0;
                    let dz = z as f32 - 32.0;
                    let r2 = di * di + dx * dx + dz * dz;
                    if r2 < 225.0 {
                        let amp = (-r2 / 90.0).exp() * (dz * 0.45).cos() * 1.8;
                        full.set(il, xl, z, amp);
                    }
                }
            }
        }
        // Upload coarse fallback + 2 padded 68^3 bricks into a compact 2x2x2 virtual pool
        renderer.upload_volume_3d(&full);
        let b0 = crate::extract_padded_brick_from_full(&full, [0, 0, 0]);
        let b1 = crate::extract_padded_brick_from_full(&full, [1, 0, 0]);
        let batch = crate::BrickPoolBatch {
            survey_dims: [n_xl, n_z, n_il],
            value_scale: 0.0, // auto-inherit renderer's vol_value_scale
            reset: true,
            slot_grid: Some([2, 2, 2]),
            bricks: vec![
                crate::PaddedBrickUpload {
                    brick_coord: [0, 0, 0],
                    padded_f32: b0,
                },
                crate::PaddedBrickUpload {
                    brick_coord: [1, 0, 0],
                    padded_f32: b1,
                },
            ],
        };
        renderer.upload_brick_pool_batch(&batch);
        assert_eq!(renderer.brick_pool_resident_count(), 2);

        let mapper = seis_core::ColorMapper::default();
        renderer.update_luts(&mapper, &mapper);
        let mut vol = crate::VolumeRenderParams::default();
        vol.enabled = true;
        vol.opacity_mode = crate::VolumeOpacityMode::BrightSpotsVCurve;
        vol.deadband = 0.22;
        vol.density = 3.2;
        vol.tricubic = true;
        vol.empty_space_skipping = true;
        vol.shadow_strength = 0.65;
        let params = crate::RenderFrameParams {
            camera: crate::OrbitCamera::default(),
            show_inline: false,
            show_crossline: false,
            show_zslice: false,
            show_bbox: false,
            smooth_interp: true,
            highlighted_slice: None,
            highlighted_extra_slice: None,
            primary_mapper: mapper.clone(),
            overlay_mapper: mapper.clone(),
            overlay_enabled: false,
            volume: vol,
            show_horizon_contours: false,
            contour_opacity: 0.0,
            contour_spacing_world_y: 0.025,
            contour_origin_world_y: 0.35,
            background: [0.04, 0.05, 0.08],
        };
        let (w, h, bgra, _ms) = renderer.render_bgra(128, 128, &params);
        assert_eq!((w, h), (128, 128));
        assert!(
            bgra.chunks_exact(4).any(|px| px[0] > 70 || px[1] > 70 || px[2] > 70),
            "expected visible virtual brick pool tricubic rendering across multi-brick seam"
        );
    }

    #[test]
    fn headless_3d_horizon_contours_visibly_modulate_sloped_surface() {
        let Ok(mut renderer) = crate::HeadlessSeismicRenderer::new() else {
            return;
        };
        // Sloped horizon quad spanning Y in [-0.20, +0.20] with horizon tag alpha = 0.98
        let n = [0.0, 0.94, 0.34];
        let col = [0.85, 0.78, 0.25, 0.98];
        let verts = [
            crate::MeshVertex { pos: [-0.45, -0.20, -0.45], normal: n, color: col },
            crate::MeshVertex { pos: [ 0.45, -0.20, -0.45], normal: n, color: col },
            crate::MeshVertex { pos: [ 0.45,  0.20,  0.45], normal: n, color: col },
            crate::MeshVertex { pos: [-0.45,  0.20,  0.45], normal: n, color: col },
        ];
        renderer.upload_interp_geometry(&verts, &[0, 1, 2, 0, 2, 3], &[]);

        let mut cam = crate::OrbitCamera::default();
        cam.view_top_down();
        cam.distance = 1.6;

        let make_params = |show_contours: bool| crate::RenderFrameParams {
            camera: cam.clone(),
            show_inline: false,
            show_crossline: false,
            show_zslice: false,
            show_bbox: false,
            smooth_interp: true,
            highlighted_slice: None,
            highlighted_extra_slice: None,
            primary_mapper: seis_core::ColorMapper::default(),
            overlay_mapper: seis_core::ColorMapper::default(),
            overlay_enabled: false,
            volume: crate::VolumeRenderParams::default(),
            show_horizon_contours: show_contours,
            contour_opacity: 0.80,
            contour_spacing_world_y: 0.04,
            contour_origin_world_y: 0.35,
            background: [0.04, 0.05, 0.08],
        };

        let (_, _, off_bgra, _) = renderer.render_bgra(160, 160, &make_params(false));
        let (_, _, on_bgra, _) = renderer.render_bgra(160, 160, &make_params(true));

        let mut strong_diff_px = 0usize;
        for (a, b) in off_bgra.chunks_exact(4).zip(on_bgra.chunks_exact(4)) {
            let d = (a[0] as i32 - b[0] as i32).abs()
                + (a[1] as i32 - b[1] as i32).abs()
                + (a[2] as i32 - b[2] as i32).abs();
            if d >= 45 {
                strong_diff_px += 1;
            }
        }
        assert!(
            strong_diff_px >= 80,
            "expected crisp visible 3D contour lines across sloped horizon, got only {strong_diff_px} modulated pixels"
        );
    }

    #[test]
    fn headless_3d_dynamic_slice_interp_uploads_reuses_and_clears_independently() {
        let Ok(mut renderer) = crate::HeadlessSeismicRenderer::new() else {
            return;
        };
        let n = [0.0, 1.0, 0.0];
        let static_verts = [
            crate::MeshVertex { pos: [-0.4, 0.0, -0.4], normal: n, color: [0.85, 0.72, 0.2, 1.0] },
            crate::MeshVertex { pos: [ 0.4, 0.0, -0.4], normal: n, color: [0.85, 0.72, 0.2, 1.0] },
            crate::MeshVertex { pos: [ 0.4, 0.0,  0.4], normal: n, color: [0.85, 0.72, 0.2, 1.0] },
            crate::MeshVertex { pos: [-0.4, 0.0,  0.4], normal: n, color: [0.85, 0.72, 0.2, 1.0] },
        ];
        renderer.upload_interp_geometry(&static_verts, &[0, 1, 2, 0, 2, 3], &[]);

        let mut cam = crate::OrbitCamera::default();
        cam.view_top_down();
        cam.distance = 1.6;
        let params = crate::RenderFrameParams {
            camera: cam,
            show_inline: false,
            show_crossline: false,
            show_zslice: false,
            show_bbox: false,
            smooth_interp: true,
            highlighted_slice: None,
            highlighted_extra_slice: None,
            primary_mapper: seis_core::ColorMapper::default(),
            overlay_mapper: seis_core::ColorMapper::default(),
            overlay_enabled: false,
            volume: crate::VolumeRenderParams::default(),
            show_horizon_contours: false,
            contour_opacity: 0.0,
            contour_spacing_world_y: 0.04,
            contour_origin_world_y: 0.0,
            background: [0.04, 0.05, 0.08],
        };

        let (_, _, base_bgra, _) = renderer.render_bgra(128, 128, &params);

        let dyn_verts_a = [
            crate::MeshVertex { pos: [-0.25, 0.02, -0.25], normal: n, color: [0.1, 0.95, 1.0, 1.0] },
            crate::MeshVertex { pos: [ 0.05, 0.02, -0.25], normal: n, color: [0.1, 0.95, 1.0, 1.0] },
            crate::MeshVertex { pos: [ 0.05, 0.02,  0.05], normal: n, color: [0.1, 0.95, 1.0, 1.0] },
            crate::MeshVertex { pos: [-0.25, 0.02,  0.05], normal: n, color: [0.1, 0.95, 1.0, 1.0] },
        ];
        renderer.upload_slice_interp_geometry(&dyn_verts_a, &[0, 1, 2, 0, 2, 3], &[]);
        let (_, _, with_dyn_a, _) = renderer.render_bgra(128, 128, &params);
        assert_ne!(base_bgra, with_dyn_a, "dynamic slice-interp mesh must visibly render");

        // Re-upload same-sized dynamic buffer in-place at a shifted position
        let dyn_verts_b = [
            crate::MeshVertex { pos: [0.05, 0.02, 0.05], normal: n, color: [0.1, 0.95, 1.0, 1.0] },
            crate::MeshVertex { pos: [0.35, 0.02, 0.05], normal: n, color: [0.1, 0.95, 1.0, 1.0] },
            crate::MeshVertex { pos: [0.35, 0.02, 0.35], normal: n, color: [0.1, 0.95, 1.0, 1.0] },
            crate::MeshVertex { pos: [0.05, 0.02, 0.35], normal: n, color: [0.1, 0.95, 1.0, 1.0] },
        ];
        renderer.upload_slice_interp_geometry(&dyn_verts_b, &[0, 1, 2, 0, 2, 3], &[]);
        let (_, _, with_dyn_b, _) = renderer.render_bgra(128, 128, &params);
        assert_ne!(with_dyn_a, with_dyn_b, "reused dynamic slice-interp buffer must update pixels");

        // Clearing dynamic slice-interp restores exact static-only image
        renderer.upload_slice_interp_geometry(&[], &[], &[]);
        let (_, _, cleared_bgra, _) = renderer.render_bgra(128, 128, &params);
        assert_eq!(base_bgra, cleared_bgra, "clearing dynamic slice-interp must preserve static mesh");
    }
}
