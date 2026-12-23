use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use half::f16;
use rayon::prelude::*;
use seis_core::{ColorMapper, SliceAxis, SliceData, SurvInfo, VolumeBrick};

use crate::brick_pool::{
    BrickPoolBatch, DEFAULT_POOL_SLOT_GRID, POOL_APRON, POOL_BRICK_INNER, VirtualBrickPool,
};
use crate::camera::OrbitCamera;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const MSAA_SAMPLES: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    camera_eye: [f32; 4],
    contour_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SliceUniform {
    prim_clip_min: f32,
    prim_clip_max: f32,
    prim_opacity: f32,
    smooth_interp: u32,
    ovl_clip_min: f32,
    ovl_clip_max: f32,
    ovl_opacity: f32,
    ovl_enabled: u32,
    border_color: [f32; 4],
    gain_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VolumeUniform {
    inv_view_proj: [[f32; 4]; 4],
    camera_eye: [f32; 4],    // xyz = eye, w = gain_softness
    survey_half: [f32; 4],   // xyz = full survey half-extents, w = ref_step_world
    crop_min: [f32; 4],      // xyz = cropped AABB min in scene space, w = symmetric (0/1)
    crop_max: [f32; 4],      // xyz = cropped AABB max in scene space, w = max_steps
    tex_min: [f32; 4],       // xyz = survey UVW min covered by u_vol_tex, w = voxel_step_mult
    tex_max: [f32; 4],       // xyz = survey UVW max covered by u_vol_tex, w = opacity_mode
    clip_min: f32,
    clip_max: f32,
    deadband: f32,
    density: f32,
    viewport_size: [f32; 4], // xy = offscreen w/h, z = gradient_weight, w = shadow_strength
    flags: [f32; 4],         // x = tricubic, y = empty_space_skip, z = use_brick_pool, w = reserved
    pool_params: [f32; 4],   // xyz = pool slot grid (sx, sy, sz), w = brick_inner (64.0)
    survey_voxels: [f32; 4], // xyz = native survey voxels (n_xl, n_z, n_il), w = apron (2.0)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VolVertex {
    unit_pos: [f32; 3],
}

/// Petrel-grade 3D seismic volume opacity sculpting modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize)]
pub enum VolumeOpacityMode {
    /// Classic V-curve: suppresses mid-amplitude background, isolates strong peaks & troughs.
    #[default]
    BrightSpotsVCurve,
    /// Positive seismic peaks only (peels back alternating negative half-cycles for crisp horizons).
    PeaksOnly,
    /// Negative seismic troughs only (isolates soft-kick gas sands & low-impedance anomalies).
    TroughsOnly,
    /// High-contrast cubic anomaly ramp + gradient-magnitude sculpting.
    SculptedAnomalies,
    /// Opaque sculpted seismic subvolume / chair-cut block with crisp lit outer faces.
    SolidSubvolume,
}

impl VolumeOpacityMode {
    pub const ALL: [Self; 5] = [
        Self::BrightSpotsVCurve,
        Self::PeaksOnly,
        Self::TroughsOnly,
        Self::SculptedAnomalies,
        Self::SolidSubvolume,
    ];

    pub fn code(self) -> u32 {
        match self {
            Self::BrightSpotsVCurve => 0,
            Self::PeaksOnly => 1,
            Self::TroughsOnly => 2,
            Self::SculptedAnomalies => 3,
            Self::SolidSubvolume => 4,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::BrightSpotsVCurve => "V-Curve",
            Self::PeaksOnly => "Peaks",
            Self::TroughsOnly => "Troughs",
            Self::SculptedAnomalies => "Sculpt",
            Self::SolidSubvolume => "Solid",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "vcurve" | "v_curve" | "bright_spots" | "bright" | "default" => {
                Some(Self::BrightSpotsVCurve)
            }
            "peaks" | "peaks_only" | "positive" => Some(Self::PeaksOnly),
            "troughs" | "troughs_only" | "negative" => Some(Self::TroughsOnly),
            "sculpt" | "sculpted" | "anomalies" | "gradient" => Some(Self::SculptedAnomalies),
            "solid" | "block" | "chair" | "subvolume" => Some(Self::SolidSubvolume),
            _ => None,
        }
    }

    pub fn cycle_next(self) -> Self {
        match self {
            Self::BrightSpotsVCurve => Self::PeaksOnly,
            Self::PeaksOnly => Self::TroughsOnly,
            Self::TroughsOnly => Self::SculptedAnomalies,
            Self::SculptedAnomalies => Self::SolidSubvolume,
            Self::SolidSubvolume => Self::BrightSpotsVCurve,
        }
    }
}

/// 3D volume raymarching parameters (`visSurvey::VolumeDisplay`).
#[derive(Debug, Clone)]
pub struct VolumeRenderParams {
    pub enabled: bool,
    pub deadband: f32,
    pub density: f32,
    pub steps: u32,
    pub crop_il: [f32; 2],
    pub crop_xl: [f32; 2],
    pub crop_z: [f32; 2],
    pub survey_half: Vec3,
    pub opacity_mode: VolumeOpacityMode,
    /// Gradient-magnitude boundary sculpting weight `[0.0..1.0]`.
    pub gradient_weight: f32,
    /// 5-step directional volumetric self-shadowing strength `[0.0..1.0]`.
    pub shadow_strength: f32,
    /// Fast 8-fetch Sigg-Hadwiger Tricubic B-Spline filtering (zero ringing, C2 smooth).
    pub tricubic: bool,
    /// 16^3 Min-Max Macro-Cell 3D DDA Empty-Space Skipping.
    pub empty_space_skipping: bool,
}

impl Default for VolumeRenderParams {
    fn default() -> Self {
        Self {
            enabled: false,
            deadband: 0.44,
            density: 1.65,
            steps: 1024,
            crop_il: [0.0, 1.0],
            crop_xl: [0.0, 1.0],
            crop_z: [0.0, 1.0],
            survey_half: Vec3::new(0.5, 0.35, 0.5),
            opacity_mode: VolumeOpacityMode::BrightSpotsVCurve,
            gradient_weight: 0.0,
            shadow_strength: 0.22,
            tricubic: true,
            empty_space_skipping: true,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SliceVertex {
    pos: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LineVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

/// Upload payload for a user-added georeferenced 3D slice object with its own colormap & position.
#[derive(Debug, Clone)]
pub struct ExtraSliceUpload {
    pub id: u64,
    pub axis: SliceAxis,
    pub index: usize,
    pub data: Arc<SliceData>,
    pub mapper: ColorMapper,
    pub border_color: [f32; 4],
    pub visible: bool,
}

/// Live frame parameters passed from the UI to the GPU renderer.
#[derive(Debug, Clone)]
pub struct RenderFrameParams {
    pub camera: OrbitCamera,
    pub show_inline: bool,
    pub show_crossline: bool,
    pub show_zslice: bool,
    pub show_bbox: bool,
    pub smooth_interp: bool,
    pub highlighted_slice: Option<SliceAxis>,
    pub highlighted_extra_slice: Option<u64>,
    pub primary_mapper: ColorMapper,
    pub overlay_mapper: ColorMapper,
    pub overlay_enabled: bool,
    pub volume: VolumeRenderParams,
    pub show_horizon_contours: bool,
    pub contour_opacity: f32,
    /// World-Y spacing of one minor contour interval (computed from physical survey Z interval).
    pub contour_spacing_world_y: f32,
    /// World-Y coordinate corresponding to physical `Z = 0` so contours snap to round elevations.
    pub contour_origin_world_y: f32,
    pub background: [f64; 3],
}

struct ExtraSliceGpu {
    id: u64,
    axis: SliceAxis,
    index: usize,
    visible: bool,
    mapper: ColorMapper,
    plane: SlicePlaneGpu,
    lut_tex: wgpu::Texture,
}

struct SlicePlaneGpu {
    vertex_buffer: wgpu::Buffer,
    uniform_buffer: wgpu::Buffer,
    prim_tex: wgpu::Texture,
    ovl_tex: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    prim_dims: (u32, u32),
    ovl_dims: (u32, u32),
    border_color: [f32; 4],
}

/// Hardware-accelerated `wgpu` 3D seismic scene renderer with depth-tested offscreen target
/// and zero-copy fullscreen blit into the target render pass.
struct OffscreenTargetSet {
    size: (u32, u32),
    msaa_color: wgpu::Texture,
    msaa_color_view: wgpu::TextureView,
    color: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth: wgpu::Texture,
    depth_view: wgpu::TextureView,
    blit_bg: wgpu::BindGroup,
}

const MAX_CACHED_OFFSCREEN_SETS: usize = 3;

pub struct SeismicRenderer {
    backdrop_pipeline: wgpu::RenderPipeline,
    slice_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    mesh_pipeline: wgpu::RenderPipeline,
    mesh_translucent_pipeline: wgpu::RenderPipeline,
    volume_pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,

    slice_bgl: wgpu::BindGroupLayout,
    volume_bgl: wgpu::BindGroupLayout,
    blit_bgl: wgpu::BindGroupLayout,
    scene_sampler: wgpu::Sampler,
    vol_sampler: wgpu::Sampler,

    camera_buffer: wgpu::Buffer,
    lut_format: wgpu::TextureFormat,
    prim_lut_tex: wgpu::Texture,
    ovl_lut_tex: wgpu::Texture,
    global_bg: wgpu::BindGroup,

    inline_plane: SlicePlaneGpu,
    crossline_plane: SlicePlaneGpu,
    zslice_plane: SlicePlaneGpu,
    extra_slices: Vec<ExtraSliceGpu>,

    vol_cube_vb: wgpu::Buffer,
    vol_uniform_buf: wgpu::Buffer,
    vol_tex: wgpu::Texture,
    vol_minmax_tex: wgpu::Texture,
    vol_preint_tex: wgpu::Texture,
    vol_preint_key: Option<u64>,
    vol_tex_min: [f32; 3],
    vol_tex_max: [f32; 3],
    vol_bg: wgpu::BindGroup,
    vol_value_scale: f32,
    dummy_pool_tex: wgpu::Texture,
    dummy_page_table_tex: wgpu::Texture,
    brick_pool: Option<VirtualBrickPool>,

    bbox_vertex_buffer: wgpu::Buffer,
    bbox_vertex_count: u32,

    interp_mesh_vb: Option<wgpu::Buffer>,
    interp_mesh_ib: Option<wgpu::Buffer>,
    interp_mesh_index_count: u32,
    interp_mesh_translucent_ib: Option<wgpu::Buffer>,
    interp_mesh_translucent_index_count: u32,
    interp_line_vb: Option<wgpu::Buffer>,
    interp_line_count: u32,

    // Dedicated lightweight GPU buffers for dynamic active-slice intersection curves/tubes
    // so scrubbing slices updates in < 1 ms without touching static horizon/fault/geobody meshes!
    slice_interp_mesh_vb: Option<wgpu::Buffer>,
    slice_interp_mesh_ib: Option<wgpu::Buffer>,
    slice_interp_mesh_index_count: u32,
    slice_interp_line_vb: Option<wgpu::Buffer>,
    slice_interp_line_count: u32,

    offscreen_format: wgpu::TextureFormat,
    offscreen_size: (u32, u32),
    offscreen_msaa_color: wgpu::Texture,
    offscreen_msaa_color_view: wgpu::TextureView,
    offscreen_color: wgpu::Texture,
    offscreen_color_view: wgpu::TextureView,
    offscreen_depth: wgpu::Texture,
    offscreen_depth_view: wgpu::TextureView,
    blit_bg: wgpu::BindGroup,
    /// Small LRU pool of inactive offscreen render targets (prevents VRAM churn when flipping
    /// between interactive preview scale and settled full resolution, or across split 3D tabs).
    offscreen_cache: Vec<OffscreenTargetSet>,
}

impl SeismicRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("seistect_shaders"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });

        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera_uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // True 16-bit Linear HDR offscreen rendering + hardware exact sRGB->Linear LUT decoding!
        let offscreen_format = wgpu::TextureFormat::Rgba16Float;
        let lut_format = wgpu::TextureFormat::Rgba8UnormSrgb;

        let prim_lut_tex = create_lut_texture(device, "primary_lut", lut_format);
        let ovl_lut_tex = create_lut_texture(device, "overlay_lut", lut_format);
        let lut_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lut_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("global_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("global_bg"),
            layout: &global_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &prim_lut_tex.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &ovl_lut_tex.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&lut_sampler),
                },
            ],
        });

        let slice_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("slice_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let backdrop_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("backdrop_pipeline_layout"),
                bind_group_layouts: &[],
                immediate_size: 0,
            });

        let msaa_state = wgpu::MultisampleState {
            count: MSAA_SAMPLES,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };

        let backdrop_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("backdrop_pipeline"),
            layout: Some(&backdrop_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_blit"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_backdrop"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: offscreen_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            multiview_mask: None,
            cache: None,
        });

        let slice_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("slice_pipeline_layout"),
                bind_group_layouts: &[Some(&global_bgl), Some(&slice_bgl)],
                immediate_size: 0,
            });

        let slice_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("slice_pipeline"),
            layout: Some(&slice_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_slice"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SliceVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_slice"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: offscreen_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None, // Slices are visible from both front and back!
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            multiview_mask: None,
            cache: None,
        });

        let line_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("line_pipeline_layout"),
            bind_group_layouts: &[Some(&global_bgl)],
            immediate_size: 0,
        });

        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("line_pipeline"),
            layout: Some(&line_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_line"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<LineVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_line"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: offscreen_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            multiview_mask: None,
            cache: None,
        });

        let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("interp_mesh_pipeline"),
            layout: Some(&line_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<MeshVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3,
                        1 => Float32x3,
                        2 => Float32x4
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: offscreen_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            multiview_mask: None,
            cache: None,
        });

        let mesh_translucent_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("interp_mesh_translucent_pipeline"),
                layout: Some(&line_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_mesh"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<MeshVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x3,
                            1 => Float32x3,
                            2 => Float32x4
                        ],
                    })],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_mesh"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: offscreen_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: msaa_state,
                multiview_mask: None,
                cache: None,
            });

        // Zero-copy blit pipeline targeting the output texture format.
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let blit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit_pipeline_layout"),
            bind_group_layouts: &[Some(&blit_bgl)],
            immediate_size: 0,
        });

        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit_pipeline"),
            layout: Some(&blit_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_blit"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_blit"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let scene_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scene_blit_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // 3D Volume Raymarching pipeline (Pass 2, depth-composited against offscreen_depth)
        let vol_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vol_trilinear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let volume_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("volume_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: true,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let volume_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("volume_pipeline_layout"),
                bind_group_layouts: &[Some(&global_bgl), Some(&volume_bgl)],
                immediate_size: 0,
            });

        let volume_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("volume_pipeline"),
            layout: Some(&volume_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_volume"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<VolVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_volume"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: offscreen_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Front), // Render back faces so flying inside works!
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let cube_verts = build_unit_cube_verts();
        let vol_cube_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vol_cube_vb"),
            size: (cube_verts.len() * std::mem::size_of::<VolVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&vol_cube_vb, 0, bytemuck::cast_slice(&cube_verts));

        let vol_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vol_uniform_buf"),
            size: std::mem::size_of::<VolumeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let vol_tex = create_r16_volume_texture(device, 2, 2, 2);
        let vol_minmax_tex = create_rg16_minmax_texture(device, 1, 1, 1);
        let vol_preint_tex = create_preint_texture(device);

        let inline_plane =
            create_slice_plane(device, &slice_bgl, &prim_lut_tex, [0.95, 0.35, 0.30, 1.0]);
        let crossline_plane =
            create_slice_plane(device, &slice_bgl, &prim_lut_tex, [0.25, 0.85, 0.45, 1.0]);
        let zslice_plane =
            create_slice_plane(device, &slice_bgl, &prim_lut_tex, [0.25, 0.65, 0.98, 1.0]);

        let bbox_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bbox_verts"),
            size: (2048 * std::mem::size_of::<LineVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (
            offscreen_msaa_color,
            offscreen_msaa_color_view,
            offscreen_color,
            offscreen_color_view,
            offscreen_depth,
            offscreen_depth_view,
            blit_bg,
        ) = create_offscreen_targets(device, &blit_bgl, &scene_sampler, offscreen_format, 256, 256);

        let dummy_pool_tex = create_r16_volume_texture(device, 1, 1, 1);
        let dummy_page_table_tex = create_dummy_page_table_texture(device);
        let vol_bg = build_volume_bind_group(
            device,
            &volume_bgl,
            &vol_tex,
            &vol_sampler,
            &vol_uniform_buf,
            &offscreen_depth_view,
            &vol_preint_tex,
            &vol_minmax_tex,
            &dummy_pool_tex,
            &dummy_page_table_tex,
        );

        let mut renderer = Self {
            backdrop_pipeline,
            slice_pipeline,
            line_pipeline,
            mesh_pipeline,
            mesh_translucent_pipeline,
            volume_pipeline,
            blit_pipeline,
            slice_bgl,
            volume_bgl,
            blit_bgl,
            scene_sampler,
            vol_sampler,
            camera_buffer,
            lut_format,
            prim_lut_tex,
            ovl_lut_tex,
            global_bg,
            inline_plane,
            crossline_plane,
            zslice_plane,
            extra_slices: Vec::new(),
            vol_cube_vb,
            vol_uniform_buf,
            vol_tex,
            vol_minmax_tex,
            vol_preint_tex,
            vol_preint_key: None,
            vol_tex_min: [0.0, 0.0, 0.0],
            vol_tex_max: [1.0, 1.0, 1.0],
            vol_bg,
            vol_value_scale: 1.0,
            dummy_pool_tex,
            dummy_page_table_tex,
            brick_pool: None,
            bbox_vertex_buffer,
            bbox_vertex_count: 0,
            interp_mesh_vb: None,
            interp_mesh_ib: None,
            interp_mesh_index_count: 0,
            interp_mesh_translucent_ib: None,
            interp_mesh_translucent_index_count: 0,
            interp_line_vb: None,
            interp_line_count: 0,
            slice_interp_mesh_vb: None,
            slice_interp_mesh_ib: None,
            slice_interp_mesh_index_count: 0,
            slice_interp_line_vb: None,
            slice_interp_line_count: 0,
            offscreen_format,
            offscreen_size: (256, 256),
            offscreen_msaa_color,
            offscreen_msaa_color_view,
            offscreen_color,
            offscreen_color_view,
            offscreen_depth,
            offscreen_depth_view,
            blit_bg,
            offscreen_cache: Vec::new(),
        };

        renderer.update_luts(queue, &ColorMapper::default(), &ColorMapper::default());
        renderer
    }

    pub fn update_luts(
        &mut self,
        queue: &wgpu::Queue,
        primary: &ColorMapper,
        overlay: &ColorMapper,
    ) {
        let p_lut = primary.build_lut_256();
        upload_lut(queue, &self.prim_lut_tex, &p_lut);
        let o_lut = overlay.build_lut_256();
        upload_lut(queue, &self.ovl_lut_tex, &o_lut);
    }

    pub fn upload_slice(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        axis: SliceAxis,
        primary: &SliceData,
        overlay: Option<&SliceData>,
    ) {
        let plane = match axis {
            SliceAxis::Inline => &mut self.inline_plane,
            SliceAxis::Crossline => &mut self.crossline_plane,
            SliceAxis::ZSlice => &mut self.zslice_plane,
        };

        let mut rebuild_bg = false;
        let pw = (primary.width as u32).max(1);
        let ph = (primary.height as u32).max(1);
        if plane.prim_dims != (pw, ph) {
            plane.prim_tex = create_r32_texture(device, pw, ph, "slice_prim");
            plane.prim_dims = (pw, ph);
            rebuild_bg = true;
        }
        upload_r32(queue, &plane.prim_tex, pw, ph, &primary.values);

        if let Some(ov) = overlay {
            let ow = (ov.width as u32).max(1);
            let oh = (ov.height as u32).max(1);
            if plane.ovl_dims != (ow, oh) {
                plane.ovl_tex = create_r32_texture(device, ow, oh, "slice_ovl");
                plane.ovl_dims = (ow, oh);
                rebuild_bg = true;
            }
            upload_r32(queue, &plane.ovl_tex, ow, oh, &ov.values);
        }

        if rebuild_bg {
            plane.bind_group = build_slice_bind_group(
                device,
                &self.slice_bgl,
                &plane.prim_tex,
                &plane.ovl_tex,
                &plane.uniform_buffer,
                &self.prim_lut_tex,
            );
        }
    }

    /// Synchronize arbitrary user-added georeferenced 3D slice objects (each with its own
    /// axis, index, float data, colormap LUT, and visibility). Reuses GPU resources by `id`.
    pub fn sync_extra_slices(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        survey: &SurvInfo,
        z_exaggeration: f32,
        uploads: &[ExtraSliceUpload],
    ) {
        let mut old = std::mem::take(&mut self.extra_slices);
        let mut next = Vec::with_capacity(uploads.len());

        for up in uploads {
            let mut gpu = if let Some(pos) = old.iter().position(|e| e.id == up.id) {
                old.swap_remove(pos)
            } else {
                let lut_tex = create_lut_texture(device, "extra_slice_lut", self.lut_format);
                let plane =
                    create_slice_plane(device, &self.slice_bgl, &lut_tex, up.border_color);
                ExtraSliceGpu {
                    id: up.id,
                    axis: up.axis,
                    index: up.index,
                    visible: up.visible,
                    mapper: up.mapper.clone(),
                    plane,
                    lut_tex,
                }
            };

            gpu.axis = up.axis;
            gpu.index = up.index;
            gpu.visible = up.visible;
            gpu.mapper = up.mapper.clone();
            gpu.plane.border_color = up.border_color;

            let pw = (up.data.width as u32).max(1);
            let ph = (up.data.height as u32).max(1);
            if gpu.plane.prim_dims != (pw, ph) {
                gpu.plane.prim_tex = create_r32_texture(device, pw, ph, "extra_slice_prim");
                gpu.plane.prim_dims = (pw, ph);
                gpu.plane.bind_group = build_slice_bind_group(
                    device,
                    &self.slice_bgl,
                    &gpu.plane.prim_tex,
                    &gpu.plane.ovl_tex,
                    &gpu.plane.uniform_buffer,
                    &gpu.lut_tex,
                );
            }
            upload_r32(queue, &gpu.plane.prim_tex, pw, ph, &up.data.values);

            let lut = up.mapper.build_lut_256();
            upload_lut(queue, &gpu.lut_tex, &lut);

            write_slice_quad(
                queue,
                &gpu.plane.vertex_buffer,
                survey,
                up.axis,
                up.index,
                z_exaggeration,
            );
            next.push(gpu);
        }

        self.extra_slices = next;
    }

    pub fn upload_volume_3d(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        brick: &VolumeBrick,
    ) {
        self.upload_volume_3d_subregion(device, queue, brick, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    }

    /// Upload a full-survey or ROI-cropped 3D volume into the GPU `R16Float` texture up to `512³`
    /// using anti-aliased box-filter downsampling (NEVER nearest-neighbor point decimation!), and
    /// build the halo-dilated `16³` Min-Max Macro-Cell 3D acceleration texture for 3D DDA empty-space skipping.
    pub fn upload_volume_3d_subregion(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        brick: &VolumeBrick,
        tex_min: [f32; 3],
        tex_max: [f32; 3],
    ) {
        if brick.layout.n_il == 0
            || brick.layout.n_xl == 0
            || brick.layout.n_z == 0
            || brick.data.is_empty()
        {
            return;
        }
        const MAX_DIM: usize = 512;
        let src_il = brick.layout.n_il;
        let src_xl = brick.layout.n_xl;
        let src_z = brick.layout.n_z;

        let dst_il = src_il.min(MAX_DIM);
        let dst_xl = src_xl.min(MAX_DIM);
        let dst_z = src_z.min(MAX_DIM);

        // Normalize voxels into safe f16 range so large raw SEG-Y amplitudes (>65504) don't
        // overflow to ±Inf and tiny attributes (<1e-4) don't flush to zero in R16Float.
        let max_abs = brick
            .data
            .par_iter()
            .filter(|v| v.is_finite())
            .map(|v| v.abs())
            .reduce(|| 0.0f32, f32::max);
        let scale = if max_abs > 16_384.0 || (max_abs > 0.0 && max_abs < 1e-3) {
            max_abs / 1000.0
        } else {
            1.0
        };
        self.vol_value_scale = scale;
        self.vol_tex_min = tex_min;
        self.vol_tex_max = tex_max;
        let inv_scale = 1.0 / scale;

        // Single-pass pack into GPU `R16Float` [IL][Z][XL] + per-cell 16^3 min/max (eliminates
        // intermediate 98 MB `f32_vol` copy and 20^3 halo voxel re-scan).
        const CELL: usize = 16;
        let mx = dst_xl.div_ceil(CELL).max(1);
        let my = dst_z.div_ceil(CELL).max(1);
        let mz = dst_il.div_ceil(CELL).max(1);
        let needs_aa = dst_il < src_il || dst_xl < src_xl || dst_z < src_z;
        let plane_len = dst_z * dst_xl;
        let mut f16_bits = vec![0u16; dst_il * plane_len];
        let mut raw_cells = vec![(f32::INFINITY, f32::NEG_INFINITY); mz * my * mx];
        let cell_plane = my * mx;

        f16_bits
            .par_chunks_mut(CELL * plane_len)
            .zip(raw_cells.par_chunks_mut(cell_plane))
            .enumerate()
            .for_each(|(cz, (slab_f16, cell_slice))| {
                let il_start = cz * CELL;
                let il_end = (il_start + CELL).min(dst_il);
                for il in il_start..il_end {
                    let il_lo = (il * src_il) / dst_il;
                    let il_hi = (((il + 1) * src_il) / dst_il).max(il_lo + 1).min(src_il);
                    let plane = &mut slab_f16[(il - il_start) * plane_len..][..plane_len];
                    for z in 0..dst_z {
                        let z_lo = (z * src_z) / dst_z;
                        let z_hi = (((z + 1) * src_z) / dst_z).max(z_lo + 1).min(src_z);
                        let cy = z / CELL;
                        let cell_row = cy * mx;
                        let row_off = z * dst_xl;
                        for xl in 0..dst_xl {
                            let v = if !needs_aa {
                                let raw = brick.get(il_lo, xl, z_lo);
                                if raw.is_finite() { raw * inv_scale } else { 0.0 }
                            } else {
                                let xl_lo = (xl * src_xl) / dst_xl;
                                let xl_hi =
                                    (((xl + 1) * src_xl) / dst_xl).max(xl_lo + 1).min(src_xl);
                                let mut sum = 0.0f32;
                                let mut cnt = 0u32;
                                for si in il_lo..il_hi {
                                    for sx in xl_lo..xl_hi {
                                        let trc = brick.trace(si, sx);
                                        for &raw in &trc[z_lo..z_hi] {
                                            if raw.is_finite() {
                                                sum += raw;
                                                cnt += 1;
                                            }
                                        }
                                    }
                                }
                                if cnt > 0 {
                                    (sum / cnt as f32) * inv_scale
                                } else {
                                    0.0
                                }
                            };
                            plane[row_off + xl] = f16::from_f32(v).to_bits();
                            let c_entry = &mut cell_slice[cell_row + (xl / CELL)];
                            if v < c_entry.0 {
                                c_entry.0 = v;
                            }
                            if v > c_entry.1 {
                                c_entry.1 = v;
                            }
                        }
                    }
                }
            });

        self.vol_tex = create_r16_volume_texture(device, dst_xl as u32, dst_z as u32, dst_il as u32);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.vol_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&f16_bits),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((dst_xl * 2) as u32),
                rows_per_image: Some(dst_z as u32),
            },
            wgpu::Extent3d {
                width: dst_xl as u32,
                height: dst_z as u32,
                depth_or_array_layers: dst_il as u32,
            },
        );

        // Dilate the compact macro-cell grid by 3x3x3 neighbors (conservative superset of the
        // 2-voxel tricubic B-spline halo in <0.1 ms instead of re-scanning tens of millions of voxels).
        let mut mm_bits = vec![0u16; mz * my * mx * 2];
        let mm_plane = my * mx * 2;
        mm_bits
            .par_chunks_mut(mm_plane)
            .enumerate()
            .for_each(|(cz, plane)| {
                let cz0 = cz.saturating_sub(1);
                let cz1 = (cz + 1).min(mz - 1);
                for cy in 0..my {
                    let cy0 = cy.saturating_sub(1);
                    let cy1 = (cy + 1).min(my - 1);
                    for cx in 0..mx {
                        let cx0 = cx.saturating_sub(1);
                        let cx1 = (cx + 1).min(mx - 1);
                        let mut lo = f32::INFINITY;
                        let mut hi = f32::NEG_INFINITY;
                        for nz in cz0..=cz1 {
                            let z_off = nz * cell_plane;
                            for ny in cy0..=cy1 {
                                let y_off = z_off + ny * mx;
                                for nx in cx0..=cx1 {
                                    let (c_lo, c_hi) = raw_cells[y_off + nx];
                                    if c_lo < lo {
                                        lo = c_lo;
                                    }
                                    if c_hi > hi {
                                        hi = c_hi;
                                    }
                                }
                            }
                        }
                        if !lo.is_finite() {
                            lo = 0.0;
                            hi = 0.0;
                        }
                        let dst_idx = (cy * mx + cx) * 2;
                        plane[dst_idx] = f16::from_f32(lo).to_bits();
                        plane[dst_idx + 1] = f16::from_f32(hi).to_bits();
                    }
                }
            });

        self.vol_minmax_tex =
            create_rg16_minmax_texture(device, mx as u32, my as u32, mz as u32);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.vol_minmax_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&mm_bits),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((mx * 4) as u32),
                rows_per_image: Some(my as u32),
            },
            wgpu::Extent3d {
                width: mx as u32,
                height: my as u32,
                depth_or_array_layers: mz as u32,
            },
        );

        self.rebuild_volume_bind_group(device);
    }

    fn rebuild_volume_bind_group(&mut self, device: &wgpu::Device) {
        let (pool_tex, pt_tex) = if let Some(ref pool) = self.brick_pool {
            (pool.pool_texture(), pool.page_table_texture())
        } else {
            (&self.dummy_pool_tex, &self.dummy_page_table_tex)
        };
        self.vol_bg = build_volume_bind_group(
            device,
            &self.volume_bgl,
            &self.vol_tex,
            &self.vol_sampler,
            &self.vol_uniform_buf,
            &self.offscreen_depth_view,
            &self.vol_preint_tex,
            &self.vol_minmax_tex,
            pool_tex,
            pt_tex,
        );
    }

    /// Upload a batch of padded `68³` native LOD-0 bricks into the GPU `VirtualBrickPool` and
    /// update the 3D `Rgba8Uint` page table. Lazily allocates the fixed-budget pool on first use.
    pub fn upload_brick_pool_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batch: &BrickPoolBatch,
    ) {
        let scale = if batch.value_scale.is_finite() && batch.value_scale > 0.0 {
            batch.value_scale
        } else {
            self.vol_value_scale
        };
        let requested_grid = batch.slot_grid.unwrap_or(DEFAULT_POOL_SLOT_GRID);
        let mut needs_rebind = false;

        let recreate = self.brick_pool.as_ref().is_none_or(|p| {
            batch.slot_grid.is_some_and(|sg| p.slot_grid() != sg)
        });
        if recreate {
            self.brick_pool = Some(VirtualBrickPool::new(
                device,
                queue,
                requested_grid,
                batch.survey_dims,
                scale,
            ));
            needs_rebind = true;
        } else if let Some(ref mut pool) = self.brick_pool
            && (batch.reset
                || pool.survey_dims() != batch.survey_dims
                || (pool.value_scale() - scale).abs() > 1e-6)
        {
            if pool.reconfigure_survey(device, queue, batch.survey_dims, scale) {
                needs_rebind = true;
            }
        }

        if let Some(ref mut pool) = self.brick_pool {
            for up in &batch.bricks {
                let _ = pool.upload_brick(queue, up.brick_coord, &up.padded_f32);
            }
        }
        if needs_rebind {
            self.rebuild_volume_bind_group(device);
        }
    }

    /// Release the out-of-core GPU virtual brick pool and revert to single-texture `u_vol_tex`.
    pub fn clear_brick_pool(&mut self, device: &wgpu::Device) {
        if self.brick_pool.take().is_some() {
            self.rebuild_volume_bind_group(device);
        }
    }

    /// Number of `64³` native LOD-0 bricks currently resident in GPU VRAM.
    pub fn brick_pool_resident_count(&self) -> usize {
        self.brick_pool
            .as_ref()
            .map_or(0, |p| p.resident_count())
    }

    /// Upload data into an existing GPU buffer in-place when its capacity fits cleanly,
    /// avoiding repeated `device.create_buffer` churn during interactive edits & slice scrubbing.
    fn write_or_grow_buffer(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: &mut Option<wgpu::Buffer>,
        label: &'static str,
        usage: wgpu::BufferUsages,
        bytes: &[u8],
    ) {
        if bytes.is_empty() {
            return;
        }
        let needed = bytes.len() as u64;
        let can_reuse = slot.as_ref().is_some_and(|b| {
            let cap = b.size();
            cap >= needed && cap <= needed.saturating_mul(4).max(65_536)
        });
        if !can_reuse {
            let alloc_size = needed.next_power_of_two().max(needed).max(256);
            *slot = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: alloc_size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(buf) = slot.as_ref() {
            queue.write_buffer(buf, 0, bytes);
        }
    }

    pub fn upload_interp_geometry(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh_verts: &[MeshVertex],
        mesh_indices: &[u32],
        line_verts: &[LineVertex],
    ) {
        if !mesh_verts.is_empty() && !mesh_indices.is_empty() {
            Self::write_or_grow_buffer(
                device,
                queue,
                &mut self.interp_mesh_vb,
                "interp_mesh_vb",
                wgpu::BufferUsages::VERTEX,
                bytemuck::cast_slice(mesh_verts),
            );

            // Partition triangles into opaque (depth-writing) vs translucent (depth-read-only)
            // so translucent faults, polygons & dimmed layers never punch Z-buffer holes!
            let mut opaque_idx: Vec<u32> = Vec::with_capacity(mesh_indices.len());
            let mut trans_idx: Vec<u32> = Vec::new();
            for tri in mesh_indices.chunks_exact(3) {
                let a0 = mesh_verts
                    .get(tri[0] as usize)
                    .map(|v| v.color[3])
                    .unwrap_or(1.0);
                let a1 = mesh_verts
                    .get(tri[1] as usize)
                    .map(|v| v.color[3])
                    .unwrap_or(1.0);
                let a2 = mesh_verts
                    .get(tri[2] as usize)
                    .map(|v| v.color[3])
                    .unwrap_or(1.0);
                if (a0 + a1 + a2) >= 2.55 {
                    opaque_idx.extend_from_slice(tri);
                } else {
                    trans_idx.extend_from_slice(tri);
                }
            }

            if !opaque_idx.is_empty() {
                Self::write_or_grow_buffer(
                    device,
                    queue,
                    &mut self.interp_mesh_ib,
                    "interp_mesh_ib",
                    wgpu::BufferUsages::INDEX,
                    bytemuck::cast_slice(&opaque_idx),
                );
                self.interp_mesh_index_count = opaque_idx.len() as u32;
            } else {
                self.interp_mesh_index_count = 0;
            }
            if !trans_idx.is_empty() {
                Self::write_or_grow_buffer(
                    device,
                    queue,
                    &mut self.interp_mesh_translucent_ib,
                    "interp_mesh_translucent_ib",
                    wgpu::BufferUsages::INDEX,
                    bytemuck::cast_slice(&trans_idx),
                );
                self.interp_mesh_translucent_index_count = trans_idx.len() as u32;
            } else {
                self.interp_mesh_translucent_index_count = 0;
            }
        } else {
            self.interp_mesh_index_count = 0;
            self.interp_mesh_translucent_index_count = 0;
        }

        if !line_verts.is_empty() {
            Self::write_or_grow_buffer(
                device,
                queue,
                &mut self.interp_line_vb,
                "interp_line_vb",
                wgpu::BufferUsages::VERTEX,
                bytemuck::cast_slice(line_verts),
            );
            self.interp_line_count = line_verts.len() as u32;
        } else {
            self.interp_line_count = 0;
        }
    }

    /// Upload ONLY the dynamic active-slice intersection curves/tubes (a few KB, reusing buffers
    /// in-place so scrubbing IL/XL/Z slices never touches static horizon/fault/geobody VRAM!).
    pub fn upload_slice_interp_geometry(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh_verts: &[MeshVertex],
        mesh_indices: &[u32],
        line_verts: &[LineVertex],
    ) {
        if !mesh_verts.is_empty() && !mesh_indices.is_empty() {
            Self::write_or_grow_buffer(
                device,
                queue,
                &mut self.slice_interp_mesh_vb,
                "slice_interp_mesh_vb",
                wgpu::BufferUsages::VERTEX,
                bytemuck::cast_slice(mesh_verts),
            );
            Self::write_or_grow_buffer(
                device,
                queue,
                &mut self.slice_interp_mesh_ib,
                "slice_interp_mesh_ib",
                wgpu::BufferUsages::INDEX,
                bytemuck::cast_slice(mesh_indices),
            );
            self.slice_interp_mesh_index_count = mesh_indices.len() as u32;
        } else {
            self.slice_interp_mesh_index_count = 0;
        }

        if !line_verts.is_empty() {
            Self::write_or_grow_buffer(
                device,
                queue,
                &mut self.slice_interp_line_vb,
                "slice_interp_line_vb",
                wgpu::BufferUsages::VERTEX,
                bytemuck::cast_slice(line_verts),
            );
            self.slice_interp_line_count = line_verts.len() as u32;
        } else {
            self.slice_interp_line_count = 0;
        }
    }

    pub fn update_geometry(
        &mut self,
        queue: &wgpu::Queue,
        survey: &SurvInfo,
        il_idx: usize,
        xl_idx: usize,
        z_idx: usize,
        z_exaggeration: f32,
    ) {
        write_slice_quad(
            queue,
            &self.inline_plane.vertex_buffer,
            survey,
            SliceAxis::Inline,
            il_idx,
            z_exaggeration,
        );
        write_slice_quad(
            queue,
            &self.crossline_plane.vertex_buffer,
            survey,
            SliceAxis::Crossline,
            xl_idx,
            z_exaggeration,
        );
        write_slice_quad(
            queue,
            &self.zslice_plane.vertex_buffer,
            survey,
            SliceAxis::ZSlice,
            z_idx,
            z_exaggeration,
        );
        for extra in &self.extra_slices {
            write_slice_quad(
                queue,
                &extra.plane.vertex_buffer,
                survey,
                extra.axis,
                extra.index,
                z_exaggeration,
            );
        }

        // Survey wireframe bounding box + PaleoScan/Petrel 3D coordinate grid cage + axis ticks.
        let h = survey.scene_half_extents(z_exaggeration);
        let mut verts = build_bbox_lines(h, survey);
        // Keep vertex count within fixed 2048-vertex buffer capacity (even pair count for LineList).
        if verts.len() > 2048 {
            verts.truncate(2048);
        }
        verts.truncate(verts.len() & !1);
        self.bbox_vertex_count = verts.len() as u32;
        queue.write_buffer(&self.bbox_vertex_buffer, 0, bytemuck::cast_slice(&verts));
    }

    pub fn render_offscreen(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
        params: &RenderFrameParams,
    ) {
        let w = width.clamp(16, 4096);
        let h = height.clamp(16, 4096);
        if self.offscreen_size != (w, h) {
            let next = if let Some(pos) = self.offscreen_cache.iter().position(|t| t.size == (w, h)) {
                self.offscreen_cache.remove(pos)
            } else {
                let (mc, mcv, c, cv, d, dv, bg) = create_offscreen_targets(
                    device,
                    &self.blit_bgl,
                    &self.scene_sampler,
                    self.offscreen_format,
                    w,
                    h,
                );
                OffscreenTargetSet {
                    size: (w, h),
                    msaa_color: mc,
                    msaa_color_view: mcv,
                    color: c,
                    color_view: cv,
                    depth: d,
                    depth_view: dv,
                    blit_bg: bg,
                }
            };
            let prev = OffscreenTargetSet {
                size: self.offscreen_size,
                msaa_color: std::mem::replace(&mut self.offscreen_msaa_color, next.msaa_color),
                msaa_color_view: std::mem::replace(
                    &mut self.offscreen_msaa_color_view,
                    next.msaa_color_view,
                ),
                color: std::mem::replace(&mut self.offscreen_color, next.color),
                color_view: std::mem::replace(&mut self.offscreen_color_view, next.color_view),
                depth: std::mem::replace(&mut self.offscreen_depth, next.depth),
                depth_view: std::mem::replace(&mut self.offscreen_depth_view, next.depth_view),
                blit_bg: std::mem::replace(&mut self.blit_bg, next.blit_bg),
            };
            if self.offscreen_cache.len() >= MAX_CACHED_OFFSCREEN_SETS {
                self.offscreen_cache.remove(0);
            }
            self.offscreen_cache.push(prev);
            self.offscreen_size = next.size;
            self.rebuild_volume_bind_group(device);
        }

        let aspect = w as f32 / h as f32;
        let vp: Mat4 = params.camera.view_proj(aspect);
        let eye = params.camera.eye();
        let cam_u = CameraUniform {
            view_proj: vp.to_cols_array_2d(),
            camera_eye: [eye.x, eye.y, eye.z, 1.0],
            contour_params: [
                if params.show_horizon_contours { 1.0 } else { 0.0 },
                if params.contour_spacing_world_y.is_finite()
                    && params.contour_spacing_world_y > 1e-4
                {
                    params.contour_spacing_world_y.clamp(0.001, 2.0)
                } else {
                    0.024
                },
                params.contour_opacity.clamp(0.0, 1.0),
                params.contour_origin_world_y,
            ],
        };
        queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam_u));

        let (p_min, p_max) = params.primary_mapper.effective_range();
        let (o_min, o_max) = params.overlay_mapper.effective_range();

        for (axis, plane) in [
            (SliceAxis::Inline, &self.inline_plane),
            (SliceAxis::Crossline, &self.crossline_plane),
            (SliceAxis::ZSlice, &self.zslice_plane),
        ] {
            let is_hl = params.highlighted_slice == Some(axis);
            let border_color = if is_hl {
                [1.0, 0.94, 0.45, 2.2]
            } else {
                plane.border_color
            };
            let su = SliceUniform {
                prim_clip_min: p_min,
                prim_clip_max: p_max,
                prim_opacity: params.primary_mapper.opacity,
                smooth_interp: u32::from(params.smooth_interp),
                ovl_clip_min: o_min,
                ovl_clip_max: o_max,
                ovl_opacity: params.overlay_mapper.opacity,
                ovl_enabled: u32::from(params.overlay_enabled),
                border_color,
                gain_params: [
                    params.primary_mapper.gain_softness.clamp(0.0, 1.0),
                    if params.primary_mapper.symmetric { 1.0 } else { 0.0 },
                    params.overlay_mapper.gain_softness.clamp(0.0, 1.0),
                    if params.overlay_mapper.symmetric { 1.0 } else { 0.0 },
                ],
            };
            queue.write_buffer(&plane.uniform_buffer, 0, bytemuck::bytes_of(&su));
        }

        for extra in &self.extra_slices {
            if !extra.visible {
                continue;
            }
            let (e_min, e_max) = extra.mapper.effective_range();
            let is_hl = params.highlighted_extra_slice == Some(extra.id);
            let border_color = if is_hl {
                [1.0, 0.94, 0.45, 2.4]
            } else {
                extra.plane.border_color
            };
            let su = SliceUniform {
                prim_clip_min: e_min,
                prim_clip_max: e_max,
                prim_opacity: extra.mapper.opacity,
                smooth_interp: u32::from(params.smooth_interp),
                ovl_clip_min: 0.0,
                ovl_clip_max: 1.0,
                ovl_opacity: 0.0,
                ovl_enabled: 0,
                border_color,
                gain_params: [
                    extra.mapper.gain_softness.clamp(0.0, 1.0),
                    if extra.mapper.symmetric { 1.0 } else { 0.0 },
                    0.0,
                    0.0,
                ],
            };
            queue.write_buffer(&extra.plane.uniform_buffer, 0, bytemuck::bytes_of(&su));
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("seismic_3d_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.offscreen_msaa_color_view,
                resolve_target: Some(&self.offscreen_color_view),
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: params.background[0],
                        g: params.background[1],
                        b: params.background[2],
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Discard,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.offscreen_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        // 0. Draw studio radial gradient backdrop (depth-write disabled).
        pass.set_pipeline(&self.backdrop_pipeline);
        pass.draw(0..3, 0..1);

        // 1. Draw orthogonal seismic slices with full 32-bit Z-buffer depth testing.
        pass.set_pipeline(&self.slice_pipeline);
        pass.set_bind_group(0, &self.global_bg, &[]);

        if params.show_inline {
            pass.set_bind_group(1, &self.inline_plane.bind_group, &[]);
            pass.set_vertex_buffer(0, self.inline_plane.vertex_buffer.slice(..));
            pass.draw(0..6, 0..1);
        }
        if params.show_crossline {
            pass.set_bind_group(1, &self.crossline_plane.bind_group, &[]);
            pass.set_vertex_buffer(0, self.crossline_plane.vertex_buffer.slice(..));
            pass.draw(0..6, 0..1);
        }
        if params.show_zslice {
            pass.set_bind_group(1, &self.zslice_plane.bind_group, &[]);
            pass.set_vertex_buffer(0, self.zslice_plane.vertex_buffer.slice(..));
            pass.draw(0..6, 0..1);
        }
        for extra in &self.extra_slices {
            if extra.visible {
                pass.set_bind_group(1, &extra.plane.bind_group, &[]);
                pass.set_vertex_buffer(0, extra.plane.vertex_buffer.slice(..));
                pass.draw(0..6, 0..1);
            }
        }

        // 2. Draw opaque lit 3D interpretation meshes (Horizons, Geobodies, Well Tubes, Markers + Slice Cut Tubes).
        let has_static_opaque = self.interp_mesh_vb.is_some()
            && self.interp_mesh_ib.is_some()
            && self.interp_mesh_index_count > 0;
        let has_slice_opaque = self.slice_interp_mesh_vb.is_some()
            && self.slice_interp_mesh_ib.is_some()
            && self.slice_interp_mesh_index_count > 0;
        if has_static_opaque || has_slice_opaque {
            pass.set_pipeline(&self.mesh_pipeline);
            pass.set_bind_group(0, &self.global_bg, &[]);
            if let (Some(vb), Some(ib)) = (&self.interp_mesh_vb, &self.interp_mesh_ib)
                && self.interp_mesh_index_count > 0
            {
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.interp_mesh_index_count, 0, 0..1);
            }
            if let (Some(vb), Some(ib)) = (&self.slice_interp_mesh_vb, &self.slice_interp_mesh_ib)
                && self.slice_interp_mesh_index_count > 0
            {
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.slice_interp_mesh_index_count, 0, 0..1);
            }
        }

        // 3. Draw survey bounding box, colored axes, and interpretation + slice-intersection lines.
        pass.set_pipeline(&self.line_pipeline);
        pass.set_bind_group(0, &self.global_bg, &[]);
        if params.show_bbox && self.bbox_vertex_count > 0 {
            pass.set_vertex_buffer(0, self.bbox_vertex_buffer.slice(..));
            pass.draw(0..self.bbox_vertex_count, 0..1);
        }
        if let Some(lb) = &self.interp_line_vb
            && self.interp_line_count > 0
        {
            pass.set_vertex_buffer(0, lb.slice(..));
            pass.draw(0..self.interp_line_count, 0..1);
        }
        if let Some(slb) = &self.slice_interp_line_vb
            && self.slice_interp_line_count > 0
        {
            pass.set_vertex_buffer(0, slb.slice(..));
            pass.draw(0..self.slice_interp_line_count, 0..1);
        }

        // 4. Draw translucent lit 3D interpretation meshes (Fault Surfaces, Polygons, Dimmed Layers)
        //    with depth-read enabled and depth-write disabled so nothing behind them is occluded!
        if let (Some(vb), Some(tib)) = (&self.interp_mesh_vb, &self.interp_mesh_translucent_ib)
            && self.interp_mesh_translucent_index_count > 0
        {
            pass.set_pipeline(&self.mesh_translucent_pipeline);
            pass.set_bind_group(0, &self.global_bg, &[]);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.set_index_buffer(tib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.interp_mesh_translucent_index_count, 0, 0..1);
        }
        drop(pass);

        // Pass 2: Pre-Integrated Tricubic Shaded 3D Volume Raymarching (depth-clamped against opaque Pass 1!)
        if params.volume.enabled {
            self.ensure_preint_lut(queue, &params.primary_mapper, &params.volume);

            let sh = params.volume.survey_half;
            let xl0 = (params.volume.crop_xl[0].clamp(0.0, 0.99) * 2.0 - 1.0) * sh.x;
            let xl1 = (params.volume.crop_xl[1].clamp(0.01, 1.0) * 2.0 - 1.0) * sh.x;
            let il0 = (params.volume.crop_il[0].clamp(0.0, 0.99) * 2.0 - 1.0) * sh.z;
            let il1 = (params.volume.crop_il[1].clamp(0.01, 1.0) * 2.0 - 1.0) * sh.z;
            // Remember Z=0 is top (+sh.y) and Z=1 is bottom (-sh.y)
            let y_top = (1.0 - params.volume.crop_z[0].clamp(0.0, 0.99) * 2.0) * sh.y;
            let y_bot = (1.0 - params.volume.crop_z[1].clamp(0.01, 1.0) * 2.0) * sh.y;

            let crop_min = [xl0.min(xl1), y_bot.min(y_top), il0.min(il1)];
            let crop_max = [xl0.max(xl1), y_bot.max(y_top), il0.max(il1)];
            let eye = params.camera.eye();
            let inv_vp = vp.inverse();

            // Adaptive sub-voxel step size: 0.5 voxel on refined frames (2x Nyquist!), 0.9 voxel in fast preview
            let voxel_step_mult = if params.volume.steps <= 160 { 0.90 } else { 0.50 };
            let max_steps = params.volume.steps.clamp(96, 2048) as f32;

            let (use_pool, pool_params, survey_voxels) = match &self.brick_pool {
                Some(pool) if pool.resident_count() > 0 => {
                    let sg = pool.slot_grid();
                    let sd = pool.survey_dims();
                    (
                        1.0f32,
                        [
                            sg[0] as f32,
                            sg[1] as f32,
                            sg[2] as f32,
                            POOL_BRICK_INNER as f32,
                        ],
                        [
                            sd[0] as f32,
                            sd[1] as f32,
                            sd[2] as f32,
                            POOL_APRON as f32,
                        ],
                    )
                }
                _ => (
                    0.0f32,
                    [0.0, 0.0, 0.0, POOL_BRICK_INNER as f32],
                    [0.0, 0.0, 0.0, POOL_APRON as f32],
                ),
            };

            let vu = VolumeUniform {
                inv_view_proj: inv_vp.to_cols_array_2d(),
                camera_eye: [
                    eye.x,
                    eye.y,
                    eye.z,
                    params.primary_mapper.gain_softness.clamp(0.0, 1.0),
                ],
                survey_half: [sh.x, sh.y, sh.z, PREINT_REF_STEP_WORLD],
                crop_min: [
                    crop_min[0],
                    crop_min[1],
                    crop_min[2],
                    if params.primary_mapper.symmetric { 1.0 } else { 0.0 },
                ],
                crop_max: [crop_max[0], crop_max[1], crop_max[2], max_steps],
                tex_min: [
                    self.vol_tex_min[0],
                    self.vol_tex_min[1],
                    self.vol_tex_min[2],
                    voxel_step_mult,
                ],
                tex_max: [
                    self.vol_tex_max[0],
                    self.vol_tex_max[1],
                    self.vol_tex_max[2],
                    params.volume.opacity_mode.code() as f32,
                ],
                clip_min: p_min / self.vol_value_scale,
                clip_max: p_max / self.vol_value_scale,
                deadband: params.volume.deadband,
                density: params.volume.density,
                viewport_size: [
                    w as f32,
                    h as f32,
                    params.volume.gradient_weight.clamp(0.0, 1.0),
                    params.volume.shadow_strength.clamp(0.0, 1.0),
                ],
                flags: [
                    if params.volume.tricubic { 1.0 } else { 0.0 },
                    if params.volume.empty_space_skipping { 1.0 } else { 0.0 },
                    use_pool,
                    0.0,
                ],
                pool_params,
                survey_voxels,
            };
            queue.write_buffer(&self.vol_uniform_buf, 0, bytemuck::bytes_of(&vu));

            let mut vol_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("seismic_volume_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.offscreen_color_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            vol_pass.set_pipeline(&self.volume_pipeline);
            vol_pass.set_bind_group(0, &self.global_bg, &[]);
            vol_pass.set_bind_group(1, &self.vol_bg, &[]);
            vol_pass.set_vertex_buffer(0, self.vol_cube_vb.slice(..));
            vol_pass.draw(0..36, 0..1);
        }
    }

    pub fn paint_blit(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        render_pass.set_pipeline(&self.blit_pipeline);
        render_pass.set_bind_group(0, &self.blit_bg, &[]);
        render_pass.draw(0..3, 0..1);
    }

    pub fn offscreen_color_texture(&self) -> &wgpu::Texture {
        &self.offscreen_color
    }

    pub fn offscreen_size(&self) -> (u32, u32) {
        self.offscreen_size
    }

    /// Recompute and upload the `128x128` `Rgba16Float` 2D Pre-Integrated Transfer Function LUT
    /// (Engel, Kraus & Ertl) whenever palette, opacity mode, deadband, or density changes (~0.15 ms).
    fn ensure_preint_lut(
        &mut self,
        queue: &wgpu::Queue,
        mapper: &ColorMapper,
        vol: &VolumeRenderParams,
    ) {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        mapper.preset.hash(&mut h);
        mapper.symmetric.hash(&mut h);
        mapper.reverse.hash(&mut h);
        vol.opacity_mode.hash(&mut h);
        ((vol.deadband * 1000.0).round() as i32).hash(&mut h);
        ((vol.density * 1000.0).round() as i32).hash(&mut h);
        let key = h.finish();
        if self.vol_preint_key == Some(key) {
            return;
        }
        self.vol_preint_key = Some(key);
        let bits = build_preint_table_f16(mapper, vol.opacity_mode, vol.deadband, vol.density);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.vol_preint_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&bits),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((PREINT_DIM * 8) as u32),
                rows_per_image: Some(PREINT_DIM as u32),
            },
            wgpu::Extent3d {
                width: PREINT_DIM as u32,
                height: PREINT_DIM as u32,
                depth_or_array_layers: 1,
            },
        );
    }
}

const PREINT_DIM: usize = 256;
const PREINT_REF_STEP_WORLD: f32 = 0.004;

/// Exact 8-substep front-to-back analytical slab pre-integration table (`128x128` `Rgba16Float`)
/// storing premultiplied linear HDR `(R, G, B, A)` for every `(s_front, s_back)` pair in `[0, 1]^2`.
fn build_preint_table_f16(
    mapper: &ColorMapper,
    mode: VolumeOpacityMode,
    deadband: f32,
    density: f32,
) -> Vec<u16> {
    let lut = mapper.build_lut_256();
    let db = deadband.clamp(0.0, 0.96);
    let inv_d = 1.0 / (1.0 - db).max(0.04);
    // OpendTect-calibrated volumetric extinction: translucent enough to inspect multi-horizon
    // 3D geology without clogging into an opaque solid brick of fog.
    let dens = density.max(0.05) * 9.0;
    let is_sym = mapper.symmetric;
    let lift_petrel_peaks = matches!(mapper.preset, seis_core::ColormapPreset::PetrelRwb)
        && mode != VolumeOpacityMode::SolidSubvolume;

    // Precompute linear RGB + extinction tau(u) over 256 table points
    let mut tf_rgb = [[0.0f32; 3]; 256];
    let mut tf_tau = [0.0f32; 256];
    for i in 0..256 {
        let t = i as f32 / 255.0;
        let px = lut[i];
        let mut r = (px[0] as f32 / 255.0).powf(2.2);
        let mut g = (px[1] as f32 / 255.0).powf(2.2);
        let mut b = (px[2] as f32 / 255.0).powf(2.2);

        // In PetrelRwb, positive peaks are jet charcoal (0.02, 0.03, 0.05) which read crisply
        // against white zero-crossings on 2D slices & SolidSubvolume, but become invisible
        // black-on-black mud in transparent 3D clouds on a dark studio canvas. Map dark peaks
        // smoothly onto luminous ice-steel-blue in transparent volumetric modes!
        if lift_petrel_peaks {
            let peak_t = if mapper.reverse { 1.0 - t } else { t };
            if peak_t > 0.54 {
                let p = ((peak_t - 0.54) / 0.46).clamp(0.0, 1.0);
                // Smooth crisp Ice-Cyan -> Electric Cobalt-Ice luminance ramp (linear light)
                r = (0.48 - 0.34 * p).max(0.06);
                g = (0.64 - 0.14 * p).max(0.28);
                b = 0.88 + 0.12 * p;
            }
        }
        tf_rgb[i] = [r, g, b];
        let lut_a = px[3] as f32 / 255.0;
        let op = match mode {
            VolumeOpacityMode::BrightSpotsVCurve => {
                let mag = if is_sym { (2.0 * t - 1.0).abs() } else { t };
                let s = ((mag - db) * inv_d).clamp(0.0, 1.0);
                // OpendTect-style gentle power ramp: smooth fade at reflector flanks, crisp peaks!
                s * s * s
            }
            VolumeOpacityMode::PeaksOnly => {
                let s = (((2.0 * t - 1.0) - db) * inv_d).clamp(0.0, 1.0);
                s * s * (3.0 - 2.0 * s)
            }
            VolumeOpacityMode::TroughsOnly => {
                let s = (((1.0 - 2.0 * t) - db) * inv_d).clamp(0.0, 1.0);
                s * s * (3.0 - 2.0 * s)
            }
            VolumeOpacityMode::SculptedAnomalies => {
                let mag = if is_sym { (2.0 * t - 1.0).abs() } else { t };
                let s = ((mag - db) * inv_d).clamp(0.0, 1.0);
                s * s * s * s
            }
            VolumeOpacityMode::SolidSubvolume => 1.0,
        };
        tf_tau[i] = op * lut_a * dens;
    }

    let sample_tf = |u: f32| -> ([f32; 3], f32) {
        let f = u.clamp(0.0, 1.0) * 255.0;
        let i0 = (f.floor() as usize).min(255);
        let i1 = (i0 + 1).min(255);
        let frac = f - i0 as f32;
        let rgb = [
            tf_rgb[i0][0] + (tf_rgb[i1][0] - tf_rgb[i0][0]) * frac,
            tf_rgb[i0][1] + (tf_rgb[i1][1] - tf_rgb[i0][1]) * frac,
            tf_rgb[i0][2] + (tf_rgb[i1][2] - tf_rgb[i0][2]) * frac,
        ];
        let tau = tf_tau[i0] + (tf_tau[i1] - tf_tau[i0]) * frac;
        (rgb, tau)
    };

    const SUBSTEPS: usize = 8;
    let sub_dt = PREINT_REF_STEP_WORLD / SUBSTEPS as f32;
    let mut out = vec![0u16; PREINT_DIM * PREINT_DIM * 4];
    for sb_i in 0..PREINT_DIM {
        let sb = sb_i as f32 / (PREINT_DIM - 1) as f32;
        for sf_i in 0..PREINT_DIM {
            let sf = sf_i as f32 / (PREINT_DIM - 1) as f32;
            let mut acc_r = 0.0f32;
            let mut acc_g = 0.0f32;
            let mut acc_b = 0.0f32;
            let mut acc_a = 0.0f32;
            for k in 0..SUBSTEPS {
                let frac = (k as f32 + 0.5) / SUBSTEPS as f32;
                let s = sf + (sb - sf) * frac;
                let (rgb, tau) = sample_tf(s);
                if tau > 1e-6 {
                    let a = 1.0 - (-tau * sub_dt).exp();
                    let w = (1.0 - acc_a) * a;
                    acc_r += w * rgb[0];
                    acc_g += w * rgb[1];
                    acc_b += w * rgb[2];
                    acc_a += w;
                }
            }
            let base = (sb_i * PREINT_DIM + sf_i) * 4;
            out[base] = f16::from_f32(acc_r).to_bits();
            out[base + 1] = f16::from_f32(acc_g).to_bits();
            out[base + 2] = f16::from_f32(acc_b).to_bits();
            out[base + 3] = f16::from_f32(acc_a.clamp(0.0, 1.0)).to_bits();
        }
    }
    out
}

fn write_slice_quad(
    queue: &wgpu::Queue,
    vertex_buffer: &wgpu::Buffer,
    survey: &SurvInfo,
    axis: SliceAxis,
    index: usize,
    z_exaggeration: f32,
) {
    let quad = match axis {
        SliceAxis::Inline => {
            let u_il = if survey.n_il() > 1 {
                (index as f32 / (survey.n_il() - 1) as f32).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let p00 = survey.norm_to_scene(u_il, 0.0, 0.0, z_exaggeration);
            let p10 = survey.norm_to_scene(u_il, 1.0, 0.0, z_exaggeration);
            let p01 = survey.norm_to_scene(u_il, 0.0, 1.0, z_exaggeration);
            let p11 = survey.norm_to_scene(u_il, 1.0, 1.0, z_exaggeration);
            make_quad(p00, p10, p01, p11)
        }
        SliceAxis::Crossline => {
            let u_xl = if survey.n_xl() > 1 {
                (index as f32 / (survey.n_xl() - 1) as f32).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let c00 = survey.norm_to_scene(0.0, u_xl, 0.0, z_exaggeration);
            let c10 = survey.norm_to_scene(1.0, u_xl, 0.0, z_exaggeration);
            let c01 = survey.norm_to_scene(0.0, u_xl, 1.0, z_exaggeration);
            let c11 = survey.norm_to_scene(1.0, u_xl, 1.0, z_exaggeration);
            make_quad(c00, c10, c01, c11)
        }
        SliceAxis::ZSlice => {
            let u_z = if survey.n_z() > 1 {
                (index as f32 / (survey.n_z() - 1) as f32).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let z00 = survey.norm_to_scene(0.0, 0.0, u_z, z_exaggeration);
            let z10 = survey.norm_to_scene(0.0, 1.0, u_z, z_exaggeration);
            let z01 = survey.norm_to_scene(1.0, 0.0, u_z, z_exaggeration);
            let z11 = survey.norm_to_scene(1.0, 1.0, u_z, z_exaggeration);
            make_quad(z00, z10, z01, z11)
        }
    };
    queue.write_buffer(vertex_buffer, 0, bytemuck::cast_slice(&quad));
}

fn make_quad(p00: Vec3, p10: Vec3, p01: Vec3, p11: Vec3) -> [SliceVertex; 6] {
    let v00 = SliceVertex {
        pos: p00.to_array(),
        uv: [0.0, 0.0],
    };
    let v10 = SliceVertex {
        pos: p10.to_array(),
        uv: [1.0, 0.0],
    };
    let v01 = SliceVertex {
        pos: p01.to_array(),
        uv: [0.0, 1.0],
    };
    let v11 = SliceVertex {
        pos: p11.to_array(),
        uv: [1.0, 1.0],
    };
    [v00, v10, v11, v00, v11, v01]
}

fn nice_ticks_3d(
    full_min: f32,
    full_max: f32,
    target_major: usize,
    integer_only: bool,
) -> (Vec<f32>, Vec<f32>) {
    let full_span = full_max - full_min;
    if !full_span.is_finite() || full_span.abs() < 1e-6 {
        return (Vec::new(), Vec::new());
    }
    let lo = full_min.min(full_max);
    let hi = full_min.max(full_max);
    let span = (hi - lo).max(1e-6);
    let raw_step = span / (target_major.max(2) as f32);
    let exp = 10f32.powf(raw_step.log10().floor());
    let mant = raw_step / exp;
    let (mult, mut minor_divs): (f32, i64) = if mant <= 1.25 {
        (1.0, 5)
    } else if mant <= 2.2 {
        (2.0, 4)
    } else if mant <= 3.5 {
        (2.5, 5)
    } else if mant <= 7.0 {
        (5.0, 5)
    } else {
        (10.0, 5)
    };
    let mut major_step = mult * exp;
    if integer_only {
        major_step = major_step.round().max(1.0);
        if major_step < 4.0 {
            minor_divs = 1;
        } else if (major_step as i64) % 5 == 0 {
            minor_divs = 5;
        } else if (major_step as i64) % 4 == 0 {
            minor_divs = 4;
        } else if (major_step as i64) % 2 == 0 {
            minor_divs = 2;
        } else {
            minor_divs = 1;
        }
    }

    let k0 = (lo / major_step).ceil() as i64;
    let k1 = (hi / major_step).floor() as i64;
    let mut major = Vec::new();
    if k1 >= k0 && (k1 - k0) <= 32 {
        for k in k0..=k1 {
            let val = k as f32 * major_step;
            let u = (val - full_min) / full_span;
            if (-1e-4..=1.0001).contains(&u) {
                major.push(u.clamp(0.0, 1.0));
            }
        }
    }
    let mut minor = Vec::new();
    if minor_divs > 1 {
        let minor_step = major_step / (minor_divs as f32);
        let mk0 = (lo / minor_step).ceil() as i64;
        let mk1 = (hi / minor_step).floor() as i64;
        if mk1 >= mk0 && (mk1 - mk0) <= 96 {
            for mk in mk0..=mk1 {
                if mk.rem_euclid(minor_divs) == 0 {
                    continue;
                }
                let val = mk as f32 * minor_step;
                let u = (val - full_min) / full_span;
                if (-1e-4..=1.0001).contains(&u) {
                    minor.push(u.clamp(0.0, 1.0));
                }
            }
        }
    }
    (major, minor)
}

fn build_bbox_lines(h: Vec3, survey: &SurvInfo) -> Vec<LineVertex> {
    let frame_top = [0.46, 0.54, 0.65, 0.78];
    let frame_bot = [0.58, 0.67, 0.80, 0.92];
    let frame_vert = [0.48, 0.56, 0.68, 0.82];
    let p = [
        [-h.x, -h.y, -h.z], // 0: bot NW
        [h.x, -h.y, -h.z],  // 1: bot NE
        [h.x, h.y, -h.z],   // 2: top NE
        [-h.x, h.y, -h.z],  // 3: top NW
        [-h.x, -h.y, h.z],  // 4: bot SW
        [h.x, -h.y, h.z],   // 5: bot SE
        [h.x, h.y, h.z],    // 6: top SE
        [-h.x, h.y, h.z],   // 7: top SW
    ];
    let mut out = Vec::with_capacity(512);
    let mut push_seg = |a: [f32; 3], b: [f32; 3], color: [f32; 4]| {
        out.push(LineVertex { pos: a, color });
        out.push(LineVertex { pos: b, color });
    };

    // Bottom datum frame (slightly crisper for visual grounding)
    for (a, b) in [(0, 1), (4, 5), (0, 4), (1, 5)] {
        push_seg(p[a], p[b], frame_bot);
    }
    // Top frame
    for (a, b) in [(2, 3), (6, 7), (3, 7), (2, 6)] {
        push_seg(p[a], p[b], frame_top);
    }
    // Vertical depth pillars
    for (a, b) in [(0, 3), (1, 2), (4, 7), (5, 6)] {
        push_seg(p[a], p[b], frame_vert);
    }

    // Highlighted axis origin triad at top-north-west corner (-hx, +hy, -hz):
    let o = [-h.x, h.y, -h.z];
    // Crossline (+X): emerald green
    push_seg(o, [-h.x + h.x * 0.45, h.y, -h.z], [0.25, 0.90, 0.45, 1.0]);
    // Inline (+Z): coral red
    push_seg(o, [-h.x, h.y, -h.z + h.z * 0.45], [0.95, 0.35, 0.30, 1.0]);
    // Z / Time (-Y downward): sky blue
    push_seg(o, [-h.x, h.y - h.y * 0.45, -h.z], [0.25, 0.65, 0.98, 1.0]);

    // Physically-snapped PaleoScan / Petrel nice-interval 3D Coordinate Grid Cage
    let (xl_maj, xl_min) = nice_ticks_3d(
        survey.crossline.start as f32,
        survey.crossline.stop as f32,
        6,
        true,
    );
    let (il_maj, il_min) = nice_ticks_3d(
        survey.inline.start as f32,
        survey.inline.stop as f32,
        6,
        true,
    );
    let (z_maj, z_min) = nice_ticks_3d(survey.z.start, survey.z.stop(), 5, false);

    let grid_y = -h.y - 0.002;
    let minor_floor = [0.22, 0.28, 0.38, 0.20];
    let major_floor = [0.38, 0.47, 0.60, 0.46];
    let tick_len_h = h.x.min(h.z) * 0.036;
    let tick_len_v = tick_len_h * 0.85;
    let xl_tick_col = [0.30, 0.84, 0.52, 0.78];
    let il_tick_col = [0.92, 0.42, 0.38, 0.78];
    let z_tick_col = [0.38, 0.70, 0.96, 0.74];
    let z_minor_col = [0.36, 0.48, 0.64, 0.36];
    let back_wall_col = [0.24, 0.31, 0.42, 0.18];

    // Floor minor XL & IL gridlines
    for &u in &xl_min {
        if u > 0.01 && u < 0.99 {
            let gx = (u * 2.0 - 1.0) * h.x;
            push_seg([gx, grid_y, -h.z], [gx, grid_y, h.z], minor_floor);
        }
    }
    for &u in &il_min {
        if u > 0.01 && u < 0.99 {
            let gz = (u * 2.0 - 1.0) * h.z;
            push_seg([-h.x, grid_y, gz], [h.x, grid_y, gz], minor_floor);
        }
    }

    // Floor major XL gridlines + outward XL datum ticks along both front (+Z) & back (-Z) edges
    for &u in &xl_maj {
        let gx = (u * 2.0 - 1.0) * h.x;
        if u > 0.01 && u < 0.99 {
            push_seg([gx, grid_y, -h.z], [gx, grid_y, h.z], major_floor);
        }
        push_seg([gx, grid_y, h.z], [gx, grid_y, h.z + tick_len_h], xl_tick_col);
        push_seg([gx, grid_y, -h.z], [gx, grid_y, -h.z - tick_len_h], xl_tick_col);
    }

    // Floor major IL gridlines + outward IL datum ticks along both left (-X) & right (+X) edges
    for &u in &il_maj {
        let gz = (u * 2.0 - 1.0) * h.z;
        if u > 0.01 && u < 0.99 {
            push_seg([-h.x, grid_y, gz], [h.x, grid_y, gz], major_floor);
        }
        push_seg([-h.x, grid_y, gz], [-h.x - tick_len_h, grid_y, gz], il_tick_col);
        push_seg([h.x, grid_y, gz], [h.x + tick_len_h, grid_y, gz], il_tick_col);
    }

    // Depth/TWT major ticks on all 4 vertical pillars + subtle back-wall horizontal elevation lines
    for &uz in &z_maj {
        let gy = (1.0 - uz * 2.0) * h.y;
        for &(sx, sz) in &[(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let px = sx * h.x;
            let pz = sz * h.z;
            push_seg([px, gy, pz], [px + sx * tick_len_v, gy, pz], z_tick_col);
            push_seg([px, gy, pz], [px, gy, pz + sz * tick_len_v], z_tick_col);
        }
        // Subtle horizon-reference depth hairlines on the NW back walls (x = -h.x and z = -h.z)
        if uz > 0.02 && uz < 0.98 {
            push_seg([-h.x, gy, -h.z], [h.x, gy, -h.z], back_wall_col);
            push_seg([-h.x, gy, -h.z], [-h.x, gy, h.z], back_wall_col);
        }
    }
    // Delicate minor ticks along the 4 vertical Z pillars
    for &uz in &z_min {
        let gy = (1.0 - uz * 2.0) * h.y;
        let t_min = tick_len_v * 0.5;
        for &(sx, sz) in &[(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let px = sx * h.x;
            let pz = sz * h.z;
            push_seg([px, gy, pz], [px + sx * t_min, gy, pz], z_minor_col);
        }
    }

    out
}

fn create_slice_plane(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    lut_tex: &wgpu::Texture,
    border_color: [f32; 4],
) -> SlicePlaneGpu {
    let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("slice_quad_vb"),
        size: (6 * std::mem::size_of::<SliceVertex>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("slice_ub"),
        size: std::mem::size_of::<SliceUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let prim_tex = create_r32_texture(device, 2, 2, "slice_prim_init");
    let ovl_tex = create_r32_texture(device, 2, 2, "slice_ovl_init");
    let bind_group =
        build_slice_bind_group(device, bgl, &prim_tex, &ovl_tex, &uniform_buffer, lut_tex);

    SlicePlaneGpu {
        vertex_buffer,
        uniform_buffer,
        prim_tex,
        ovl_tex,
        bind_group,
        prim_dims: (2, 2),
        ovl_dims: (2, 2),
        border_color,
    }
}

fn build_slice_bind_group(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    prim_tex: &wgpu::Texture,
    ovl_tex: &wgpu::Texture,
    uniform_buffer: &wgpu::Buffer,
    lut_tex: &wgpu::Texture,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("slice_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(
                    &prim_tex.create_view(&Default::default()),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(
                    &ovl_tex.create_view(&Default::default()),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(
                    &lut_tex.create_view(&Default::default()),
                ),
            },
        ],
    })
}

fn create_lut_texture(
    device: &wgpu::Device,
    label: &str,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: 256,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn upload_lut(queue: &wgpu::Queue, tex: &wgpu::Texture, lut: &[[u8; 4]; 256]) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(lut),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(256 * 4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 256,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
}

fn create_r32_texture(device: &wgpu::Device, width: u32, height: u32, label: &str) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn upload_r32(queue: &wgpu::Queue, tex: &wgpu::Texture, width: u32, height: u32, values: &[f32]) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(values),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

#[allow(clippy::type_complexity)]
fn create_offscreen_targets(
    device: &wgpu::Device,
    blit_bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    color_format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::BindGroup,
) {
    let msaa_color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("seismic_offscreen_msaa_color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: MSAA_SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format: color_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let msaa_color_view = msaa_color.create_view(&Default::default());

    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("seismic_offscreen_color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: color_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let color_view = color.create_view(&Default::default());

    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("seismic_offscreen_depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: MSAA_SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let depth_view = depth.create_view(&Default::default());

    let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("seismic_blit_bg"),
        layout: blit_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&color_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });

    (
        msaa_color,
        msaa_color_view,
        color,
        color_view,
        depth,
        depth_view,
        blit_bg,
    )
}

fn create_r16_volume_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    depth: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("seismic_volume_3d"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: depth.max(1),
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn create_rg16_minmax_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    depth: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("seismic_volume_minmax_3d"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: depth.max(1),
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rg16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn create_preint_texture(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("seismic_volume_preint_2d"),
        size: wgpu::Extent3d {
            width: PREINT_DIM as u32,
            height: PREINT_DIM as u32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn create_dummy_page_table_texture(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dummy_page_table_rgba8u"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

#[allow(clippy::too_many_arguments)]
fn build_volume_bind_group(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    vol_tex: &wgpu::Texture,
    sampler: &wgpu::Sampler,
    uniform_buf: &wgpu::Buffer,
    depth_view: &wgpu::TextureView,
    preint_tex: &wgpu::Texture,
    minmax_tex: &wgpu::Texture,
    brick_pool_tex: &wgpu::Texture,
    page_table_tex: &wgpu::Texture,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("volume_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(
                    &vol_tex.create_view(&Default::default()),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(
                    &preint_tex.create_view(&Default::default()),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(
                    &minmax_tex.create_view(&Default::default()),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(
                    &brick_pool_tex.create_view(&Default::default()),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(
                    &page_table_tex.create_view(&Default::default()),
                ),
            },
        ],
    })
}

fn build_unit_cube_verts() -> [VolVertex; 36] {
    // 12 triangles (CCW outward winding) for unit cube [0, 1]^3.
    let c = [
        [0.0, 0.0, 0.0], // 0
        [1.0, 0.0, 0.0], // 1
        [1.0, 1.0, 0.0], // 2
        [0.0, 1.0, 0.0], // 3
        [0.0, 0.0, 1.0], // 4
        [1.0, 0.0, 1.0], // 5
        [1.0, 1.0, 1.0], // 6
        [0.0, 1.0, 1.0], // 7
    ];
    let idx: [usize; 36] = [
        // +Z front
        4, 5, 6, 4, 6, 7,
        // -Z back
        1, 0, 3, 1, 3, 2,
        // +X right
        5, 1, 2, 5, 2, 6,
        // -X left
        0, 4, 7, 0, 7, 3,
        // +Y top
        7, 6, 2, 7, 2, 3,
        // -Y bottom
        0, 1, 5, 0, 5, 4,
    ];
    let mut out = [VolVertex { unit_pos: [0.0; 3] }; 36];
    for (i, &vi) in idx.iter().enumerate() {
        out[i] = VolVertex { unit_pos: c[vi] };
    }
    out
}
