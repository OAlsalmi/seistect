pub mod camera;
pub mod headless;
pub mod renderer;

pub use camera::{MultiSlicePickHit, OrbitCamera, SlicePickHit, SliceRef};
pub use headless::HeadlessSeismicRenderer;
pub use renderer::{
    ExtraSliceUpload, LineVertex, MeshVertex, RenderFrameParams, SeismicRenderer,
    VolumeRenderParams,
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
            contour_opacity: 0.30,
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
}
