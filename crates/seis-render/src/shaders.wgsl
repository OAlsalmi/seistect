// ============================================================================
// SeisTect Studio 3D Shaders (Linear HDR Rgba16Float Pipeline -> Final sRGB Blit)
// ============================================================================
// All scene passes (Backdrop, Bicubic Slices, Lit Interpretation Meshes, Lines,
// and Pre-Integrated Tricubic Shaded 3D Volume Raycasting) operate in true
// 16-bit floating-point linear light (Rgba16Float, 4x MSAA) and convert once
// to display sRGB with gentle filmic highlight rolloff in `fs_blit`.

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(x, vec3<f32>(1.0 / 2.2));
}

// Gentle shoulder-only highlight rolloff: preserves exact seismic colormaps in [0..0.92]
// while keeping bright specular/HDR volume peaks rich instead of flat-clipping to white.
fn filmic_display_map(hdr: vec3<f32>) -> vec3<f32> {
    let x = max(hdr, vec3<f32>(0.0));
    let knee = vec3<f32>(0.90);
    let over = max(x - knee, vec3<f32>(0.0));
    let rolled = knee + (over / (vec3<f32>(1.0) + over * 1.65)) * 0.10;
    return select(x, rolled, x > knee);
}

// ============================================================================
// 1. Seismic 3D Slice Shader (16-Tap Bicubic Catmull-Rom + Linear LUT)
// ============================================================================

struct CameraUniform {
    view_proj: mat4x4<f32>,
    camera_eye: vec4<f32>,
    contour_params: vec4<f32>, // x = enabled (0/1), y = spacing_world_y, z = opacity, w = origin_world_y
};

struct SliceUniform {
    prim_clip_min: f32,
    prim_clip_max: f32,
    prim_opacity: f32,
    smooth_interp: u32,
    ovl_clip_min: f32,
    ovl_clip_max: f32,
    ovl_opacity: f32,
    ovl_enabled: u32,
    border_color: vec4<f32>,
    gain_params: vec4<f32>, // x = prim_gain_softness, y = prim_symmetric, z = ovl_gain_softness, w = ovl_symmetric
};

@group(0) @binding(0) var<uniform> u_cam: CameraUniform;
@group(0) @binding(1) var u_prim_lut: texture_2d<f32>;
@group(0) @binding(2) var u_ovl_lut: texture_2d<f32>;
@group(0) @binding(3) var u_lut_sampler: sampler;

@group(1) @binding(0) var u_prim_tex: texture_2d<f32>;
@group(1) @binding(1) var u_ovl_tex: texture_2d<f32>;
@group(1) @binding(2) var<uniform> u_slice: SliceUniform;
@group(1) @binding(3) var u_slice_lut: texture_2d<f32>;

struct SliceVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

struct SliceVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_slice(in: SliceVertIn) -> SliceVertOut {
    var out: SliceVertOut;
    out.clip_pos = u_cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.uv = in.uv;
    return out;
}

// 1D Catmull-Rom cubic weights (C1-smooth, exact peak/zero-crossing preservation).
fn catmull_rom_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        -0.5 * t + t2 - 0.5 * t3,
         1.0 - 2.5 * t2 + 1.5 * t3,
         0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    );
}

// Portable 16-tap Bicubic Catmull-Rom interpolation for non-filterable R32Float seismic slices.
fn sample_r32_bicubic(tex: texture_2d<f32>, uv: vec2<f32>, smooth_flag: u32) -> f32 {
    let dims = vec2<i32>(textureDimensions(tex, 0));
    let max_coord = max(dims - vec2<i32>(1, 1), vec2<i32>(0, 0));
    let fcoord = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(max_coord);

    if (smooth_flag == 0u || dims.x < 4 || dims.y < 4) {
        if (smooth_flag == 0u) {
            let p = clamp(vec2<i32>(round(fcoord)), vec2<i32>(0, 0), max_coord);
            return textureLoad(tex, p, 0).r;
        }
        let p0 = clamp(vec2<i32>(floor(fcoord)), vec2<i32>(0, 0), max_coord);
        let p1 = min(p0 + vec2<i32>(1, 1), max_coord);
        let frac = fcoord - vec2<f32>(p0);
        let v00 = textureLoad(tex, vec2<i32>(p0.x, p0.y), 0).r;
        let v10 = textureLoad(tex, vec2<i32>(p1.x, p0.y), 0).r;
        let v01 = textureLoad(tex, vec2<i32>(p0.x, p1.y), 0).r;
        let v11 = textureLoad(tex, vec2<i32>(p1.x, p1.y), 0).r;
        return mix(mix(v00, v10, frac.x), mix(v01, v11, frac.x), frac.y);
    }

    let base = vec2<i32>(floor(fcoord));
    let frac = fcoord - vec2<f32>(base);
    let wx = catmull_rom_weights(frac.x);
    let wy = catmull_rom_weights(frac.y);

    let xs = array<i32, 4>(
        clamp(base.x - 1, 0, max_coord.x),
        clamp(base.x,     0, max_coord.x),
        clamp(base.x + 1, 0, max_coord.x),
        clamp(base.x + 2, 0, max_coord.x),
    );
    let ys = array<i32, 4>(
        clamp(base.y - 1, 0, max_coord.y),
        clamp(base.y,     0, max_coord.y),
        clamp(base.y + 1, 0, max_coord.y),
        clamp(base.y + 2, 0, max_coord.y),
    );

    var acc = 0.0;
    for (var j = 0; j < 4; j = j + 1) {
        let row_val =
            textureLoad(tex, vec2<i32>(xs[0], ys[j]), 0).r * wx.x +
            textureLoad(tex, vec2<i32>(xs[1], ys[j]), 0).r * wx.y +
            textureLoad(tex, vec2<i32>(xs[2], ys[j]), 0).r * wx.z +
            textureLoad(tex, vec2<i32>(xs[3], ys[j]), 0).r * wx.w;
        let wy_j = select(select(select(wy.w, wy.z, j == 2), wy.y, j == 1), wy.x, j == 0);
        acc = acc + row_val * wy_j;
    }
    return acc;
}

// Matches ColorMapper::normalize_value identically (linear or symmetric soft-knee tanh seismic gain).
fn normalize_seismic_val(val: f32, clip_min: f32, clip_max: f32, soft: f32, is_sym: f32) -> f32 {
    let span = max(clip_max - clip_min, 1e-6);
    if (is_sym > 0.5 && soft > 0.005) {
        let mid = 0.5 * (clip_min + clip_max);
        let half_s = max(0.5 * span, 1e-6);
        let x = clamp((val - mid) / half_s, -3.5, 3.5);
        let k = 1.0 + clamp(soft, 0.0, 1.0) * 2.4;
        let y = tanh(x * k) / max(tanh(k), 1e-5);
        return clamp(0.5 + 0.5 * y, 0.0, 1.0);
    }
    return clamp((val - clip_min) / span, 0.0, 1.0);
}

fn eval_slice_color_at(uv: vec2<f32>) -> vec4<f32> {
    let val = sample_r32_bicubic(u_prim_tex, uv, u_slice.smooth_interp);
    let t = normalize_seismic_val(
        val,
        u_slice.prim_clip_min,
        u_slice.prim_clip_max,
        u_slice.gain_params.x,
        u_slice.gain_params.y,
    );
    // u_slice_lut & u_ovl_lut use Rgba8UnormSrgb -> hardware decodes straight to linear light!
    var col = textureSampleLevel(u_slice_lut, u_lut_sampler, vec2<f32>(t, 0.5), 0.0);
    col.a = col.a * u_slice.prim_opacity;

    if (u_slice.ovl_enabled != 0u && u_slice.ovl_opacity > 0.001) {
        let ov = sample_r32_bicubic(u_ovl_tex, uv, u_slice.smooth_interp);
        let ot = normalize_seismic_val(
            ov,
            u_slice.ovl_clip_min,
            u_slice.ovl_clip_max,
            u_slice.gain_params.z,
            u_slice.gain_params.w,
        );
        let ocol = textureSampleLevel(u_ovl_lut, u_lut_sampler, vec2<f32>(ot, 0.5), 0.0);
        let alpha = clamp(ocol.a * u_slice.ovl_opacity, 0.0, 1.0);
        let rgb = mix(col.rgb, ocol.rgb, alpha);
        col = vec4<f32>(rgb, max(col.a, alpha));
    }
    return col;
}

@fragment
fn fs_slice(in: SliceVertOut) -> @location(0) vec4<f32> {
    let d_uv_x = dpdx(in.uv);
    let d_uv_y = dpdy(in.uv);
    let duv = max(abs(d_uv_x) + abs(d_uv_y), vec2<f32>(1e-5));
    let px_edge = min(
        min(in.uv.x, 1.0 - in.uv.x) / duv.x,
        min(in.uv.y, 1.0 - in.uv.y) / duv.y,
    );
    let border_px = 1.55 * max(u_slice.border_color.a, 1.0);
    if (px_edge < border_px) {
        return vec4<f32>(srgb_to_linear(u_slice.border_color.rgb), 1.0);
    }

    // Screen-space anisotropic RGSS supersampling in linear HDR light when minified at oblique
    // 3D angles (eliminates sub-pixel dotted moire on thin dipping seismic reflectors while
    // preserving full reflector polarity contrast!).
    let tex_dims = vec2<f32>(textureDimensions(u_prim_tex, 0));
    let footprint = max(length(d_uv_x * tex_dims), length(d_uv_y * tex_dims));

    var col: vec4<f32>;
    if (footprint > 0.78 && u_slice.smooth_interp != 0u) {
        let offs = array<vec2<f32>, 4>(
            vec2<f32>(-0.375, -0.125),
            vec2<f32>( 0.125, -0.375),
            vec2<f32>( 0.375,  0.125),
            vec2<f32>(-0.125,  0.375),
        );
        var acc = vec4<f32>(0.0);
        for (var i = 0; i < 4; i = i + 1) {
            let suv = clamp(
                in.uv + d_uv_x * offs[i].x + d_uv_y * offs[i].y,
                vec2<f32>(0.0),
                vec2<f32>(1.0),
            );
            acc = acc + eval_slice_color_at(suv);
        }
        col = acc * 0.25;
    } else {
        col = eval_slice_color_at(in.uv);
    }

    if (col.a < 0.01) {
        discard;
    }

    return col;
}

// ============================================================================
// 2. Wireframe Survey Bounding Box, Axes & Interpretation Curves Shader
// ============================================================================

struct LineVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_line(in: LineVertIn) -> LineVertOut {
    var out: LineVertOut;
    out.clip_pos = u_cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_line(in: LineVertOut) -> @location(0) vec4<f32> {
    return vec4<f32>(srgb_to_linear(in.color.rgb), in.color.a);
}

// ============================================================================
// 3. Final HDR Linear -> Display sRGB Fullscreen Blit Shader
// ============================================================================

@group(0) @binding(0) var u_scene_tex: texture_2d<f32>;
@group(0) @binding(1) var u_scene_sampler: sampler;

struct BlitOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blit(@builtin(vertex_index) vid: u32) -> BlitOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let p = pos[vid];
    var out: BlitOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_blit(in: BlitOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(u_scene_tex, u_scene_sampler, in.uv);
    let mapped = filmic_display_map(hdr.rgb);
    return vec4<f32>(linear_to_srgb(mapped), 1.0);
}

// ============================================================================
// 4. Studio-Grade 3D Seismic Volume Raymarching Shader
//    - 16^3 Min-Max Macro-Cell 3D DDA Empty-Space Skipping
//    - Constant Sub-Voxel Stepping (0.5 voxel refined / 0.9 voxel preview)
//    - Fast 8-Fetch Zero-Ringing Tricubic B-Spline Filtering (Sigg & Hadwiger)
//    - 2D Pre-Integrated Transfer Function Lookup (Engel, Kraus & Ertl)
//    - Smooth 3D Gradients + Gradient-Magnitude Sculpting
//    - 5-Step Volumetric Directional Self-Shadowing + Solid Cut-Face Shading
// ============================================================================

struct VolumeUniform {
    inv_view_proj: mat4x4<f32>,
    camera_eye: vec4<f32>,       // xyz = eye, w = gain_softness
    survey_half: vec4<f32>,      // xyz = full survey half-extents, w = ref_step_world
    crop_min: vec4<f32>,         // xyz = cropped AABB min in scene space, w = symmetric (0/1)
    crop_max: vec4<f32>,         // xyz = cropped AABB max in scene space, w = max_steps
    tex_min: vec4<f32>,          // xyz = survey UVW min covered by u_vol_tex, w = voxel_step_mult (0.5..1.0)
    tex_max: vec4<f32>,          // xyz = survey UVW max covered by u_vol_tex, w = opacity_mode (0..4)
    clip_min: f32,
    clip_max: f32,
    deadband: f32,
    density: f32,
    viewport_size: vec4<f32>,    // xy = offscreen w/h, z = gradient_weight, w = shadow_strength
    flags: vec4<f32>,            // x = tricubic (0/1), y = empty_space_skip (0/1), z = use_brick_pool (0/1), w = reserved
    pool_params: vec4<f32>,      // xyz = pool slot grid (sx, sy, sz), w = brick_inner (64.0)
    survey_voxels: vec4<f32>,    // xyz = native survey voxels (n_xl, n_z, n_il), w = apron (2.0)
};

@group(1) @binding(0) var u_vol_tex: texture_3d<f32>;
@group(1) @binding(1) var u_vol_sampler: sampler;
@group(1) @binding(2) var<uniform> u_vol: VolumeUniform;
@group(1) @binding(3) var u_depth_tex: texture_depth_multisampled_2d;
@group(1) @binding(4) var u_preint_tex: texture_2d<f32>;
@group(1) @binding(5) var u_minmax_tex: texture_3d<f32>;
@group(1) @binding(6) var u_brick_pool_tex: texture_3d<f32>;
@group(1) @binding(7) var u_page_table_tex: texture_3d<u32>;

struct VolVertIn {
    @location(0) unit_pos: vec3<f32>,
};

struct VolVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_volume(in: VolVertIn) -> VolVertOut {
    let world_pos = mix(u_vol.crop_min.xyz, u_vol.crop_max.xyz, in.unit_pos);
    var out: VolVertOut;
    out.clip_pos = u_cam.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    return out;
}

fn intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let safe_rd = select(rd, vec3<f32>(1e-7), abs(rd) < vec3<f32>(1e-7));
    let inv_rd = 1.0 / safe_rd;
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let t_enter = max(max(tmin.x, tmin.y), tmin.z);
    let t_exit = min(min(tmax.x, tmax.y), tmax.z);
    return vec2<f32>(t_enter, t_exit);
}

// Interleaved Gradient Noise (IGN) — smooth high-frequency dithering with zero salt-and-pepper static.
fn ign_dither(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Strictly non-negative C2 Cubic B-Spline weights (ZERO ringing / overshoot on sharp seismic contrasts).
fn bspline_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        (1.0 - 3.0 * t + 3.0 * t2 - t3) * (1.0 / 6.0),
        (4.0 - 6.0 * t2 + 3.0 * t3) * (1.0 / 6.0),
        (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) * (1.0 / 6.0),
        t3 * (1.0 / 6.0),
    );
}

// Fast 8-Fetch Tricubic B-Spline 3D Filtering (Sigg & Hadwiger, GPU Gems 2 Ch. 20).
// Evaluates the full 4x4x4 = 64-voxel C2 cubic B-spline kernel via 8 hardware trilinear fetches!
fn sample_vol_tricubic(uvw: vec3<f32>, dims: vec3<f32>) -> f32 {
    let inv_dims = 1.0 / dims;
    let tc = uvw * dims - vec3<f32>(0.5);
    let base = floor(tc);
    let f = tc - base;

    let wx = bspline_weights(f.x);
    let wy = bspline_weights(f.y);
    let wz = bspline_weights(f.z);

    let g0x = wx.x + wx.y;
    let g1x = wx.z + wx.w;
    let g0y = wy.x + wy.y;
    let g1y = wy.z + wy.w;
    let g0z = wz.x + wz.y;
    let g1z = wz.z + wz.w;

    let h0x = (base.x - 0.5 + wx.y / max(g0x, 1e-5)) * inv_dims.x;
    let h1x = (base.x + 1.5 + wx.w / max(g1x, 1e-5)) * inv_dims.x;
    let h0y = (base.y - 0.5 + wy.y / max(g0y, 1e-5)) * inv_dims.y;
    let h1y = (base.y + 1.5 + wy.w / max(g1y, 1e-5)) * inv_dims.y;
    let h0z = (base.z - 0.5 + wz.y / max(g0z, 1e-5)) * inv_dims.z;
    let h1z = (base.z + 1.5 + wz.w / max(g1z, 1e-5)) * inv_dims.z;

    let s000 = textureSampleLevel(u_vol_tex, u_vol_sampler, vec3<f32>(h0x, h0y, h0z), 0.0).r;
    let s100 = textureSampleLevel(u_vol_tex, u_vol_sampler, vec3<f32>(h1x, h0y, h0z), 0.0).r;
    let s010 = textureSampleLevel(u_vol_tex, u_vol_sampler, vec3<f32>(h0x, h1y, h0z), 0.0).r;
    let s110 = textureSampleLevel(u_vol_tex, u_vol_sampler, vec3<f32>(h1x, h1y, h0z), 0.0).r;
    let s001 = textureSampleLevel(u_vol_tex, u_vol_sampler, vec3<f32>(h0x, h0y, h1z), 0.0).r;
    let s101 = textureSampleLevel(u_vol_tex, u_vol_sampler, vec3<f32>(h1x, h0y, h1z), 0.0).r;
    let s011 = textureSampleLevel(u_vol_tex, u_vol_sampler, vec3<f32>(h0x, h1y, h1z), 0.0).r;
    let s111 = textureSampleLevel(u_vol_tex, u_vol_sampler, vec3<f32>(h1x, h1y, h1z), 0.0).r;

    let x00 = mix(s000, s100, g1x);
    let x10 = mix(s010, s110, g1x);
    let x01 = mix(s001, s101, g1x);
    let x11 = mix(s011, s111, g1x);
    let y0 = mix(x00, x10, g1y);
    let y1 = mix(x01, x11, g1y);
    return mix(y0, y1, g1z);
}

// Fast 8-Fetch Tricubic B-Spline directly inside a padded 68^3 Virtual Brick Pool slot.
// With apron = 2, `pool_tc` in [slot_origin + 2, slot_origin + 66) guarantees all 8 hardware
// trilinear fetches stay strictly inside [slot_origin + 0.5, slot_origin + 67.5] (ZERO cross-slot bleed!).
fn sample_pool_tricubic(pool_tc: vec3<f32>, pool_dims: vec3<f32>) -> f32 {
    let inv_dims = 1.0 / pool_dims;
    let tc = pool_tc - vec3<f32>(0.5);
    let base = floor(tc);
    let f = tc - base;

    let wx = bspline_weights(f.x);
    let wy = bspline_weights(f.y);
    let wz = bspline_weights(f.z);

    let g0x = wx.x + wx.y;
    let g1x = wx.z + wx.w;
    let g0y = wy.x + wy.y;
    let g1y = wy.z + wy.w;
    let g0z = wz.x + wz.y;
    let g1z = wz.z + wz.w;

    let h0x = (base.x - 0.5 + wx.y / max(g0x, 1e-5)) * inv_dims.x;
    let h1x = (base.x + 1.5 + wx.w / max(g1x, 1e-5)) * inv_dims.x;
    let h0y = (base.y - 0.5 + wy.y / max(g0y, 1e-5)) * inv_dims.y;
    let h1y = (base.y + 1.5 + wy.w / max(g1y, 1e-5)) * inv_dims.y;
    let h0z = (base.z - 0.5 + wz.y / max(g0z, 1e-5)) * inv_dims.z;
    let h1z = (base.z + 1.5 + wz.w / max(g1z, 1e-5)) * inv_dims.z;

    let s000 = textureSampleLevel(u_brick_pool_tex, u_vol_sampler, vec3<f32>(h0x, h0y, h0z), 0.0).r;
    let s100 = textureSampleLevel(u_brick_pool_tex, u_vol_sampler, vec3<f32>(h1x, h0y, h0z), 0.0).r;
    let s010 = textureSampleLevel(u_brick_pool_tex, u_vol_sampler, vec3<f32>(h0x, h1y, h0z), 0.0).r;
    let s110 = textureSampleLevel(u_brick_pool_tex, u_vol_sampler, vec3<f32>(h1x, h1y, h0z), 0.0).r;
    let s001 = textureSampleLevel(u_brick_pool_tex, u_vol_sampler, vec3<f32>(h0x, h0y, h1z), 0.0).r;
    let s101 = textureSampleLevel(u_brick_pool_tex, u_vol_sampler, vec3<f32>(h1x, h0y, h1z), 0.0).r;
    let s011 = textureSampleLevel(u_brick_pool_tex, u_vol_sampler, vec3<f32>(h0x, h1y, h1z), 0.0).r;
    let s111 = textureSampleLevel(u_brick_pool_tex, u_vol_sampler, vec3<f32>(h1x, h1y, h1z), 0.0).r;

    let x00 = mix(s000, s100, g1x);
    let x10 = mix(s010, s110, g1x);
    let x01 = mix(s001, s101, g1x);
    let x11 = mix(s011, s111, g1x);
    let y0 = mix(x00, x10, g1y);
    let y1 = mix(x01, x11, g1y);
    return mix(y0, y1, g1z);
}

fn world_to_survey_uvw(pos: vec3<f32>) -> vec3<f32> {
    let half_ext = max(u_vol.survey_half.xyz, vec3<f32>(1e-4));
    return clamp(
        vec3<f32>(
            (pos.x / half_ext.x) * 0.5 + 0.5,
            0.5 - (pos.y / half_ext.y) * 0.5,
            (pos.z / half_ext.z) * 0.5 + 0.5,
        ),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

fn survey_to_vol_uvw(survey_uvw: vec3<f32>) -> vec3<f32> {
    let span = max(u_vol.tex_max.xyz - u_vol.tex_min.xyz, vec3<f32>(1e-5));
    return clamp((survey_uvw - u_vol.tex_min.xyz) / span, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Unified volume sampler: resolves resident native LOD-0 bricks from the 64^3 virtual brick pool
// via the 3D Rgba8Uint page table, falling back seamlessly to `u_vol_tex` for distant bricks.
fn sample_volume_at(
    survey_uvw: vec3<f32>,
    vol_dims: vec3<f32>,
    use_tricubic: bool,
    use_pool: bool,
) -> f32 {
    if (use_pool) {
        let sv = max(u_vol.survey_voxels.xyz, vec3<f32>(1.0));
        let brick_inner = max(u_vol.pool_params.w, 1.0);
        let apron = u_vol.survey_voxels.w;
        let padded = brick_inner + 2.0 * apron;
        let pt_dims = max(vec3<i32>(textureDimensions(u_page_table_tex, 0)), vec3<i32>(1));
        let voxel_pos = clamp(survey_uvw * sv, vec3<f32>(0.0), sv - vec3<f32>(1e-4));
        let brick_id = clamp(
            vec3<i32>(floor(voxel_pos / brick_inner)),
            vec3<i32>(0),
            pt_dims - vec3<i32>(1),
        );
        let pt = textureLoad(u_page_table_tex, brick_id, 0);
        if (pt.w >= 1u) {
            let local_pos = clamp(
                voxel_pos - vec3<f32>(brick_id) * brick_inner,
                vec3<f32>(0.0),
                vec3<f32>(brick_inner - 1e-4),
            );
            let slot_origin = vec3<f32>(pt.xyz) * padded;
            let pool_tc = slot_origin + vec3<f32>(apron) + local_pos;
            let pool_dims = max(vec3<f32>(textureDimensions(u_brick_pool_tex, 0)), vec3<f32>(2.0));
            if (use_tricubic) {
                return sample_pool_tricubic(pool_tc, pool_dims);
            }
            return textureSampleLevel(u_brick_pool_tex, u_vol_sampler, pool_tc / pool_dims, 0.0).r;
        }
    }
    let vol_uvw = survey_to_vol_uvw(survey_uvw);
    if (use_tricubic) {
        return sample_vol_tricubic(vol_uvw, vol_dims);
    }
    return textureSampleLevel(u_vol_tex, u_vol_sampler, vol_uvw, 0.0).r;
}

fn eval_scalar_norm(raw_val: f32) -> f32 {
    return normalize_seismic_val(
        raw_val,
        u_vol.clip_min,
        u_vol.clip_max,
        u_vol.camera_eye.w,
        u_vol.crop_min.w,
    );
}

// Fast conservative visibility test for a 16^3 macro-cell's (min_val, max_val) range.
fn macro_cell_is_empty(mm: vec2<f32>, opacity_mode: u32, extra_margin: f32) -> bool {
    if (opacity_mode == 4u) {
        return false; // SolidSubvolume is always opaque
    }
    let t_lo = eval_scalar_norm(mm.x);
    let t_hi = eval_scalar_norm(mm.y);
    let db = clamp(u_vol.deadband, 0.0, 0.96) - extra_margin;
    let is_sym = u_vol.crop_min.w > 0.5;

    if (opacity_mode == 1u) {
        // PeaksOnly: visible when (2*t - 1) > db
        return (2.0 * t_hi - 1.0) <= db - 0.015;
    }
    if (opacity_mode == 2u) {
        // TroughsOnly: visible when (1 - 2*t) > db
        return (1.0 - 2.0 * t_lo) <= db - 0.015;
    }
    if (is_sym) {
        let max_mag = max(abs(2.0 * t_lo - 1.0), abs(2.0 * t_hi - 1.0));
        return max_mag <= db - 0.015;
    }
    return t_hi <= db - 0.015;
}

// Fast 1D scalar opacity approximation used strictly for the 5-step directional shadow ray.
fn shadow_extinction(t_norm: f32, opacity_mode: u32) -> f32 {
    let db = clamp(u_vol.deadband, 0.0, 0.96);
    let inv_d = 1.0 / max(1.0 - db, 0.04);
    if (opacity_mode == 4u) {
        return 1.0;
    }
    if (opacity_mode == 1u) {
        let s = clamp(((2.0 * t_norm - 1.0) - db) * inv_d, 0.0, 1.0);
        return s * s;
    }
    if (opacity_mode == 2u) {
        let s = clamp(((1.0 - 2.0 * t_norm) - db) * inv_d, 0.0, 1.0);
        return s * s;
    }
    let is_sym = u_vol.crop_min.w > 0.5;
    let mag = select(t_norm, abs(2.0 * t_norm - 1.0), is_sym);
    let s = clamp((mag - db) * inv_d, 0.0, 1.0);
    if (opacity_mode == 3u) {
        return s * s * s;
    }
    return s * s * (3.0 - 2.0 * s);
}

@fragment
fn fs_volume(in: VolVertOut) -> @location(0) vec4<f32> {
    let ro = u_vol.camera_eye.xyz;
    let rd = normalize(in.world_pos - ro);
    let hit = intersect_aabb(ro, rd, u_vol.crop_min.xyz, u_vol.crop_max.xyz);
    let t_start = max(hit.x, 0.0);

    // Precompute screen-space entry-point derivatives in uniform control flow for anisotropic
    // RGSS anti-aliasing of SolidSubvolume (Mode 4) chair-cut faces!
    let entry_pos = ro + rd * (t_start + 1e-4);
    let d_entry_x = dpdx(entry_pos);
    let d_entry_y = dpdy(entry_pos);

    // Clamp ray exit cleanly against opaque Pass-1 scene depth (slices, horizons, wells).
    let px = clamp(
        vec2<i32>(floor(in.clip_pos.xy)),
        vec2<i32>(0, 0),
        max(vec2<i32>(u_vol.viewport_size.xy) - vec2<i32>(1, 1), vec2<i32>(0, 0)),
    );
    let d0 = textureLoad(u_depth_tex, px, 0);
    let d1 = textureLoad(u_depth_tex, px, 1);
    let d2 = textureLoad(u_depth_tex, px, 2);
    let d3 = textureLoad(u_depth_tex, px, 3);
    let depth_z = min(min(d0, d1), min(d2, d3));
    var t_end = hit.y;
    if (depth_z < 0.99999) {
        let ndc_xy = vec2<f32>(
            (in.clip_pos.x / max(u_vol.viewport_size.x, 1.0)) * 2.0 - 1.0,
            1.0 - (in.clip_pos.y / max(u_vol.viewport_size.y, 1.0)) * 2.0,
        );
        let world_h = u_vol.inv_view_proj * vec4<f32>(ndc_xy, depth_z, 1.0);
        let world_opaque = world_h.xyz / max(world_h.w, 1e-6);
        let t_opaque = dot(world_opaque - ro, rd);
        t_end = min(t_end, t_opaque);
    }

    if (t_end <= t_start + 1e-5) {
        discard;
    }

    let vol_dims = max(vec3<f32>(textureDimensions(u_vol_tex, 0)), vec3<f32>(2.0));
    let mm_dims_i = max(vec3<i32>(textureDimensions(u_minmax_tex, 0)), vec3<i32>(1));
    let mm_dims_f = vec3<f32>(mm_dims_i);
    let opacity_mode = u32(round(u_vol.tex_max.w));
    let use_pool = u_vol.flags.z > 0.5 && u_vol.pool_params.x >= 1.0 && u_vol.survey_voxels.x >= 2.0;
    let use_tricubic = u_vol.flags.x > 0.5 && (use_pool || (vol_dims.x >= 4.0 && vol_dims.y >= 4.0 && vol_dims.z >= 4.0));
    let use_ess = u_vol.flags.y > 0.5 && mm_dims_i.x >= 2 && opacity_mode != 4u;
    let ess_margin = select(0.0, 0.08, use_pool);
    let key_dir = normalize(vec3<f32>(0.50, 0.80, 0.34));
    let view_dir = -rd;

    // Mode 4: OpendTect/Petrel Solid Subvolume / Chair-Cut Block -> razor-sharp tricubic +
    // anisotropic RGSS anti-aliased cut faces with clean studio lighting!
    if (opacity_mode == 4u) {
        let pos = entry_pos;
        let eff_dims = select(vol_dims, max(u_vol.survey_voxels.xyz, vec3<f32>(2.0)), use_pool);
        let suvw0 = world_to_survey_uvw(pos);
        let duvw_x = world_to_survey_uvw(pos + d_entry_x) - suvw0;
        let duvw_y = world_to_survey_uvw(pos + d_entry_y) - suvw0;
        let footprint = max(length(duvw_x * eff_dims), length(duvw_y * eff_dims));

        var base_lin = vec3<f32>(0.0);
        // Clamp upper footprint (< 3.5) so 2x2 quads straddling box corners never blur across faces!
        if (footprint > 0.78 && footprint < 3.5) {
            let offs = array<vec2<f32>, 4>(
                vec2<f32>(-0.375, -0.125),
                vec2<f32>( 0.125, -0.375),
                vec2<f32>( 0.375,  0.125),
                vec2<f32>(-0.125,  0.375),
            );
            for (var i = 0; i < 4; i = i + 1) {
                let sp = pos + d_entry_x * offs[i].x + d_entry_y * offs[i].y;
                let sv = sample_volume_at(world_to_survey_uvw(sp), vol_dims, use_tricubic, use_pool);
                let tn = eval_scalar_norm(sv);
                base_lin = base_lin + textureSampleLevel(u_prim_lut, u_lut_sampler, vec2<f32>(tn, 0.5), 0.0).rgb;
            }
            base_lin = base_lin * 0.25;
        } else {
            let val = sample_volume_at(suvw0, vol_dims, use_tricubic, use_pool);
            let t_norm = eval_scalar_norm(val);
            base_lin = textureSampleLevel(u_prim_lut, u_lut_sampler, vec2<f32>(t_norm, 0.5), 0.0).rgb;
        }

        // Compute exact outward normal of the cropped box face we entered
        let d_min = abs(pos - u_vol.crop_min.xyz);
        let d_max = abs(pos - u_vol.crop_max.xyz);
        let m_x = min(d_min.x, d_max.x);
        let m_y = min(d_min.y, d_max.y);
        let m_z = min(d_min.z, d_max.z);
        var n_face = vec3<f32>(0.0, 1.0, 0.0);
        if (m_x <= m_y && m_x <= m_z) {
            n_face = vec3<f32>(select(1.0, -1.0, d_min.x < d_max.x), 0.0, 0.0);
        } else if (m_y <= m_x && m_y <= m_z) {
            n_face = vec3<f32>(0.0, select(1.0, -1.0, d_min.y < d_max.y), 0.0);
        } else {
            n_face = vec3<f32>(0.0, 0.0, select(1.0, -1.0, d_min.z < d_max.z));
        }
        if (dot(n_face, view_dir) < 0.0) {
            n_face = -n_face;
        }
        let diff = clamp((dot(n_face, key_dir) + 0.65) / 1.65, 0.0, 1.0);
        let lit = base_lin * (0.58 + 0.48 * diff);
        return vec4<f32>(lit, 1.0);
    }

    // OpendTect-style guaranteed full-ray traversal: compute exact voxel span across [t_start..t_end]
    // and adapt `dt = ray_len / num_steps` up to 2048 steps so rays NEVER terminate mid-volume!
    let tex_span_uvw = max(u_vol.tex_max.xyz - u_vol.tex_min.xyz, vec3<f32>(1e-5));
    let tex_span_world = max(tex_span_uvw * (2.0 * u_vol.survey_half.xyz), vec3<f32>(1e-4));
    let voxel_world = select(
        tex_span_world / vol_dims,
        (2.0 * u_vol.survey_half.xyz) / max(u_vol.survey_voxels.xyz, vec3<f32>(2.0)),
        use_pool,
    );
    let survey_grad_step = select(
        tex_span_uvw / vol_dims,
        vec3<f32>(1.0) / max(u_vol.survey_voxels.xyz, vec3<f32>(2.0)),
        use_pool,
    ) * 1.80;
    let ray_voxels_per_world = length(rd / max(voxel_world, vec3<f32>(1e-5)));
    let step_voxels = clamp(u_vol.tex_min.w, 0.35, 1.5);
    let max_steps = clamp(u32(u_vol.crop_max.w), 96u, 2048u);
    let ray_len_world = t_end - t_start;
    let desired_steps = ceil((ray_len_world * ray_voxels_per_world) / step_voxels);
    let num_steps_f = clamp(desired_steps, 32.0, f32(max_steps));
    let dt = ray_len_world / num_steps_f;
    let ref_dt = max(u_vol.survey_half.w, 1e-4);

    let val_span = max(u_vol.clip_max - u_vol.clip_min, 1e-6);
    let grad_weight = clamp(u_vol.viewport_size.z, 0.0, 1.0);
    let shadow_str = clamp(u_vol.viewport_size.w, 0.0, 1.0);

    // Sub-voxel IGN jitter breaks any residual regular sampling patterns cleanly.
    var t = t_start + ign_dither(in.clip_pos.xy) * dt;
    if (t >= t_end) {
        discard;
    }

    // Prime front scalar sample with the same reconstruction filter used inside the loop.
    var prev_suvw = world_to_survey_uvw(ro + rd * t);
    var prev_s = eval_scalar_norm(sample_volume_at(prev_suvw, vol_dims, use_tricubic, use_pool));
    var accum_rgb = vec3<f32>(0.0); // Premultiplied linear HDR color
    var accum_a = 0.0;

    // Exact CELL = 16.0 macro-cell dimensions matching CPU `upload_volume_3d_subregion` bit-for-bit
    // even when `vol_dims` is NOT a multiple of 16 (e.g. F3 Netherlands 151 x 226 x 255)!
    let cell_uv_step = vec3<f32>(16.0) / vol_dims;
    let sh = u_vol.survey_half.xyz;
    let safe_rd = select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));

    for (var step_i = 0u; step_i < max_steps + 2u; step_i = step_i + 1u) {
        let t_next = min(t + dt, t_end);
        let seg_dt = t_next - t;
        if (seg_dt <= 1e-6) {
            break;
        }
        let pos_mid = ro + rd * (0.5 * (t + t_next));
        let suvw_next = world_to_survey_uvw(ro + rd * t_next);

        // Exact 16^3 Min-Max Macro-Cell 3D DDA Empty-Space Skipping (zero drift on non-mod-16 cubes!)
        if (use_ess) {
            let vol_uvw_mid = survey_to_vol_uvw(world_to_survey_uvw(pos_mid));
            let cell = clamp(
                vec3<i32>(floor((vol_uvw_mid * vol_dims) / 16.0)),
                vec3<i32>(0),
                mm_dims_i - vec3<i32>(1),
            );
            let mm = textureLoad(u_minmax_tex, cell, 0).rg;
            if (macro_cell_is_empty(mm, opacity_mode, ess_margin)) {
                let cell_uv0 = vec3<f32>(cell) * cell_uv_step;
                let cell_uv1 = min(cell_uv0 + cell_uv_step, vec3<f32>(1.0));
                let s_uv0 = u_vol.tex_min.xyz + cell_uv0 * tex_span_uvw;
                let s_uv1 = u_vol.tex_min.xyz + cell_uv1 * tex_span_uvw;
                let cmin = vec3<f32>(
                    (s_uv0.x * 2.0 - 1.0) * sh.x,
                    (1.0 - s_uv1.y * 2.0) * sh.y,
                    (s_uv0.z * 2.0 - 1.0) * sh.z,
                );
                let cmax = vec3<f32>(
                    (s_uv1.x * 2.0 - 1.0) * sh.x,
                    (1.0 - s_uv0.y * 2.0) * sh.y,
                    (s_uv1.z * 2.0 - 1.0) * sh.z,
                );
                let t_box = intersect_aabb(ro, safe_rd, cmin, cmax);
                let leap_t = max(t_next, t_box.y + 0.15 * dt);
                t = leap_t;
                if (t >= t_end) {
                    break;
                }
                prev_suvw = world_to_survey_uvw(ro + rd * t);
                prev_s = eval_scalar_norm(sample_volume_at(prev_suvw, vol_dims, use_tricubic, use_pool));
                continue;
            }
        }

        // Active non-empty voxel: evaluate 8-fetch zero-ringing Tricubic B-Spline (or fast trilinear during drag)
        let raw_next = sample_volume_at(suvw_next, vol_dims, use_tricubic, use_pool);
        let cur_s = eval_scalar_norm(raw_next);

        // Exact 2D Pre-Integrated Transfer Function slab lookup (Engel, Kraus & Ertl)!
        let pre = textureSampleLevel(u_preint_tex, u_lut_sampler, vec2<f32>(prev_s, cur_s), 0.0);
        var slab_a = pre.a;

        if (slab_a > 0.0005) {
            // Exact physical opacity step-length correction (invariant across view angles & resolutions)
            let seg_ratio = seg_dt / ref_dt;
            let corr_a = 1.0 - pow(max(1.0 - clamp(slab_a, 0.0, 0.9999), 1e-5), seg_ratio);
            var col_lin = pre.rgb / max(slab_a, 1e-4);
            slab_a = corr_a;

            // Only evaluate 3D gradients when sculpting or directional shading is active
            var grad_norm = 0.0;
            var g = vec3<f32>(0.0);
            var glen = 0.0;
            if (grad_weight > 0.01 || shadow_str > 0.01) {
                let suvw_mid = 0.5 * (prev_suvw + suvw_next);
                let gs = survey_grad_step;
                let gx = sample_volume_at(suvw_mid + vec3<f32>(gs.x, 0.0, 0.0), vol_dims, false, use_pool)
                       - sample_volume_at(suvw_mid - vec3<f32>(gs.x, 0.0, 0.0), vol_dims, false, use_pool);
                let gy = sample_volume_at(suvw_mid - vec3<f32>(0.0, gs.y, 0.0), vol_dims, false, use_pool)
                       - sample_volume_at(suvw_mid + vec3<f32>(0.0, gs.y, 0.0), vol_dims, false, use_pool);
                let gz = sample_volume_at(suvw_mid + vec3<f32>(0.0, 0.0, gs.z), vol_dims, false, use_pool)
                       - sample_volume_at(suvw_mid - vec3<f32>(0.0, 0.0, gs.z), vol_dims, false, use_pool);
                g = vec3<f32>(gx, gy, gz);
                glen = length(g);
                grad_norm = glen / val_span;
            }

            // Optional 2D Gradient-Magnitude Boundary Sculpting (off by default on oscillating seismic
            // amplitudes so peak/trough crests stay continuous; ideal for Envelope/Sweetness geobodies)
            if (grad_weight > 0.01) {
                let gw = smoothstep(0.025, 0.28, grad_norm);
                slab_a = slab_a * mix(1.0, gw, grad_weight);
            }

            if (slab_a > 0.0004) {
                // Gentle seismic-aware volumetric depth shading & optional 5-step self-shadowing
                // (never crushes luminous reflectors into dark charcoal mud like harsh CT shading!)
                if (shadow_str > 0.01) {
                    var shadow_t = 1.0;
                    if (slab_a > 0.012) {
                        let vox_len = min(voxel_world.x, min(voxel_world.y, voxel_world.z));
                        let offs = array<f32, 5>(2.0, 4.5, 8.5, 14.0, 22.0);
                        var occ = 0.0;
                        for (var si = 0; si < 5; si = si + 1) {
                            let sp = pos_mid + key_dir * (offs[si] * vox_len);
                            if (any(sp < u_vol.crop_min.xyz) || any(sp > u_vol.crop_max.xyz)) {
                                break;
                            }
                            let suvw = world_to_survey_uvw(sp);
                            let sv = sample_volume_at(suvw, vol_dims, false, use_pool);
                            occ = occ + shadow_extinction(eval_scalar_norm(sv), opacity_mode);
                        }
                        shadow_t = mix(1.0, exp(-occ * u_vol.density * 0.16), shadow_str);
                    }

                    if (grad_norm > 0.015) {
                        var n_v = g / max(glen, 1e-6);
                        if (dot(n_v, view_dir) < 0.0) {
                            n_v = -n_v;
                        }
                        let shade_w = smoothstep(0.015, 0.16, grad_norm) * clamp(shadow_str * 1.4, 0.0, 0.65);
                        let diff = clamp((dot(n_v, key_dir) + 0.55) / 1.55, 0.0, 1.0);
                        let half_v = normalize(key_dir + view_dir);
                        let spec = pow(max(dot(n_v, half_v), 0.0), 28.0) * 0.16 * shadow_t;
                        let lit = col_lin * (0.64 + 0.44 * diff * shadow_t) + vec3<f32>(spec);
                        col_lin = mix(col_lin * (0.72 + 0.28 * shadow_t), lit, shade_w);
                    } else {
                        col_lin = col_lin * (0.72 + 0.28 * shadow_t);
                    }
                }

                // Front-to-back premultiplied linear HDR compositing
                let weight = (1.0 - accum_a) * slab_a;
                accum_rgb = accum_rgb + weight * col_lin;
                accum_a = accum_a + weight;
                if (accum_a >= 0.992) {
                    accum_a = 1.0;
                    break;
                }
            }
        }

        t = t_next;
        prev_suvw = suvw_next;
        prev_s = cur_s;
    }

    if (accum_a < 0.002) {
        discard;
    }
    // Output premultiplied linear HDR color (matched with BlendState::PREMULTIPLIED_ALPHA_BLENDING!)
    return vec4<f32>(accum_rgb, accum_a);
}

// ============================================================================
// 5. Lit 3D Interpretation Mesh Shader (Linear HDR -> Final Blit sRGB)
// ============================================================================

struct MeshVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct MeshVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

@vertex
fn vs_mesh(in: MeshVertIn) -> MeshVertOut {
    var out: MeshVertOut;
    out.clip_pos = u_cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.normal = in.normal;
    out.color = in.color;
    return out;
}

@fragment
fn fs_mesh(in: MeshVertOut) -> @location(0) vec4<f32> {
    var n = normalize(in.normal);
    let view_dir = normalize(u_cam.camera_eye.xyz - in.world_pos);
    if (dot(n, view_dir) < 0.0) {
        n = -n;
    }

    let albedo = srgb_to_linear(in.color.rgb);
    let key_dir = normalize(vec3<f32>(0.50, 0.80, 0.32));
    let fill_dir = normalize(vec3<f32>(-0.68, 0.34, -0.56));
    let back_dir = normalize(vec3<f32>(-0.20, -0.62, 0.75));

    let hemi_t = n.y * 0.5 + 0.5;
    let ambient = mix(vec3<f32>(0.08, 0.11, 0.17), vec3<f32>(0.26, 0.28, 0.32), hemi_t);

    let diff_key = clamp((dot(n, key_dir) + 0.25) / 1.25, 0.0, 1.0);
    let diff_fill = max(dot(n, fill_dir), 0.0) * 0.26;
    let diff_back = max(dot(n, back_dir), 0.0) * 0.12;

    let half_key = normalize(key_dir + view_dir);
    let ndh = max(dot(n, half_key), 0.0);
    // Matte-satin OpendTect / Petrel geological surface finish (eliminates harsh plastic glare
    // while keeping anticlinal ridges & fault throws sculpted in 3D).
    let is_horizon_surf = in.color.a >= 0.85 && in.color.a < 0.995;
    let spec_broad = pow(ndh, 18.0) * select(0.09, 0.065, is_horizon_surf);
    let spec_crisp = pow(ndh, 64.0) * select(0.16, 0.075, is_horizon_surf);

    let ndv = clamp(dot(n, view_dir), 0.0, 1.0);
    let is_translucent = in.color.a < 0.85;
    let fresnel_pow = pow(1.0 - ndv, select(3.4, 2.4, is_translucent));
    let fresnel = fresnel_pow * select(select(0.14, 0.09, is_horizon_surf), 0.34, is_translucent);
    let rim_tint = mix(albedo, vec3<f32>(0.88, 0.94, 1.0), select(0.50, 0.62, is_translucent));

    let key_tint = vec3<f32>(1.03, 0.99, 0.94);
    let fill_tint = vec3<f32>(0.70, 0.83, 1.04);
    let lit = albedo * (ambient + key_tint * (0.88 * diff_key) + fill_tint * (diff_fill + diff_back));
    let spec_col = mix(albedo, vec3<f32>(1.0), 0.75) * (spec_broad + spec_crisp);
    var rgb = lit + spec_col + rim_tint * fresnel;

    // Anti-aliased Petrel / OpendTect topographic elevation contours + whisper-fine surface gridlines
    if (u_cam.contour_params.x > 0.5 && is_horizon_surf) {
        let horiz_w = smoothstep(0.32, 0.62, abs(n.y));
        let spacing = max(u_cam.contour_params.y, 0.001);
        let z_steps = (u_cam.contour_params.w - in.world_pos.y) / spacing;

        let fw_minor = max(fwidth(z_steps), 1e-4);
        let d_minor = abs(fract(z_steps - 0.5) - 0.5) / fw_minor;
        let minor_aa_fade = 1.0 - smoothstep(0.28, 0.50, fw_minor);
        let minor_line = (1.0 - smoothstep(0.48, 1.22, d_minor)) * 0.52 * minor_aa_fade;

        let v_major = z_steps * 0.2;
        let fw_major = max(fwidth(v_major), 1e-4);
        let d_major = abs(fract(v_major - 0.5) - 0.5) / fw_major;
        let major_aa_fade = 1.0 - smoothstep(0.32, 0.58, fw_major);
        let major_core = (1.0 - smoothstep(0.88, 1.72, d_major)) * 0.85 * major_aa_fade;
        let major_halo = (1.0 - smoothstep(1.72, 2.70, d_major)) * 0.20 * major_aa_fade;

        // Subtle OpendTect-style world XZ surface gridlines (delicate 10% hairlines, fades cleanly at distance)
        let grid_freq = 4.0;
        let gx = in.world_pos.x * grid_freq;
        let gz = in.world_pos.z * grid_freq;
        let fgx = max(fwidth(gx), 1e-4);
        let fgz = max(fwidth(gz), 1e-4);
        let lgx = (1.0 - smoothstep(0.45, 1.25, abs(fract(gx - 0.5) - 0.5) / fgx)) * (1.0 - smoothstep(0.28, 0.52, fgx));
        let lgz = (1.0 - smoothstep(0.45, 1.25, abs(fract(gz - 0.5) - 0.5) / fgz)) * (1.0 - smoothstep(0.28, 0.52, fgz));
        let grid_alpha = max(lgx, lgz) * 0.10 * horiz_w * u_cam.contour_params.z;

        let c_alpha = clamp(max(minor_line, major_core) * horiz_w * u_cam.contour_params.z, 0.0, 0.88);
        let h_alpha = clamp(major_halo * horiz_w * u_cam.contour_params.z, 0.0, 0.28);

        // Adaptive high-contrast ink + subtle counter-bevel halo on major index contours
        let lum = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let dark_ink = rgb * 0.06;
        let light_ink = vec3<f32>(0.84, 0.90, 0.97);
        let ink_w = smoothstep(0.022, 0.10, lum);
        let ink_col = mix(light_ink, dark_ink, ink_w);
        let halo_col = mix(dark_ink, vec3<f32>(0.92, 0.94, 0.97), ink_w);

        rgb = mix(rgb, ink_col, grid_alpha);
        rgb = mix(rgb, halo_col, h_alpha);
        rgb = mix(rgb, ink_col, c_alpha);
    }

    // Studio Fresnel glass opacity for translucent interpretation meshes (fault planes, glass
    // geobodies, tinted polygons & semi-transparent horizons): crystal-clear face-on so seismic
    // slices stay vibrant behind them, crisp sculpted rims on folds & silhouettes.
    var out_alpha = select(in.color.a, 1.0, in.color.a >= 0.96);
    if (is_translucent) {
        let edge_boost = mix(0.56, 1.44, fresnel_pow);
        out_alpha = clamp(in.color.a * edge_boost, 0.05, 0.88);
    }
    return vec4<f32>(rgb, out_alpha);
}

// ============================================================================
// 6. Studio Radial Gradient Backdrop Shader (Linear HDR)
// ============================================================================

@fragment
fn fs_backdrop(in: BlitOut) -> @location(0) vec4<f32> {
    let center = vec2<f32>(0.5, 0.44);
    let d = length((in.uv - center) * vec2<f32>(1.35, 1.0));
    let inner = srgb_to_linear(vec3<f32>(0.095, 0.118, 0.158));
    let outer = srgb_to_linear(vec3<f32>(0.038, 0.046, 0.064));
    let t = smoothstep(0.0, 1.05, d);
    return vec4<f32>(mix(inner, outer, t), 1.0);
}
