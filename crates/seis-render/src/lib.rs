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
}
