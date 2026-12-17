// ============================================================================
// 1. Seismic 3D Slice Shader (Dual-Attribute R32Float + GPU ColTab LUT)
// ============================================================================

struct CameraUniform {
    view_proj: mat4x4<f32>,
    camera_eye: vec4<f32>,
    contour_params: vec4<f32>, // x = enabled (0/1), y = spacing_world_y, z = opacity, w = reserved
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

// 1D Catmull-Rom cubic interpolation weights (C1-smooth, exact peak/zero-crossing preservation).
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
// Eliminates bilinear blurring and diamond/staircase aliasing on dipping wavelets (Petrel-grade sharpness).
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

// Matches ColorMapper::normalize_value exactly (linear or symmetric soft-knee tanh seismic gain).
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

@fragment
fn fs_slice(in: SliceVertOut) -> @location(0) vec4<f32> {
    // Evaluate screen-space derivatives in uniform control flow for razor-sharp uniform-pixel borders.
    let duv = max(fwidth(in.uv), vec2<f32>(1e-5));
    let px_edge = min(
        min(in.uv.x, 1.0 - in.uv.x) / duv.x,
        min(in.uv.y, 1.0 - in.uv.y) / duv.y,
    );
    let border_px = 1.55 * max(u_slice.border_color.a, 1.0);
    if (px_edge < border_px) {
        return vec4<f32>(u_slice.border_color.rgb, 1.0);
    }

    let val = sample_r32_bicubic(u_prim_tex, in.uv, u_slice.smooth_interp);
    let t = normalize_seismic_val(
        val,
        u_slice.prim_clip_min,
        u_slice.prim_clip_max,
        u_slice.gain_params.x,
        u_slice.gain_params.y,
    );
    var col = textureSample(u_slice_lut, u_lut_sampler, vec2<f32>(t, 0.5));
    col.a = col.a * u_slice.prim_opacity;

    if (u_slice.ovl_enabled != 0u && u_slice.ovl_opacity > 0.001) {
        let ov = sample_r32_bicubic(u_ovl_tex, in.uv, u_slice.smooth_interp);
        let ot = normalize_seismic_val(
            ov,
            u_slice.ovl_clip_min,
            u_slice.ovl_clip_max,
            u_slice.gain_params.z,
            u_slice.gain_params.w,
        );
        let ocol = textureSample(u_ovl_lut, u_lut_sampler, vec2<f32>(ot, 0.5));
        let alpha = clamp(ocol.a * u_slice.ovl_opacity, 0.0, 1.0);
        let rgb = mix(col.rgb, ocol.rgb, alpha);
        col = vec4<f32>(rgb, max(col.a, alpha));
    }

    if (col.a < 0.01) {
        discard;
    }

    return col;
}

// ============================================================================
// 2. Wireframe Survey Bounding Box & Coordinate Triad Shader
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
    return in.color;
}

// ============================================================================
// 3. Fullscreen Zero-Copy Blit Shader (Offscreen 3D Target -> Output Pass)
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
    return textureSample(u_scene_tex, u_scene_sampler, in.uv);
}

// ============================================================================
// 4. 3D Volume Raymarching Shader (visSurvey::VolumeDisplay, Depth-Composited)
// ============================================================================

struct VolumeUniform {
    inv_view_proj: mat4x4<f32>,
    camera_eye: vec4<f32>,      // xyz = eye, w = unused
    survey_half: vec4<f32>,     // xyz = full survey half-extents, w = unused
    crop_min: vec4<f32>,        // xyz = cropped AABB min in scene space, w = symmetric (0/1)
    crop_max: vec4<f32>,        // xyz = cropped AABB max in scene space, w = step_count
    clip_min: f32,
    clip_max: f32,
    deadband: f32,              // [0..0.95] transparency deadband around 0 (or below threshold)
    density: f32,               // opacity density gain
    viewport_size: vec4<f32>,   // xy = offscreen width/height
};

@group(1) @binding(0) var u_vol_tex: texture_3d<f32>;
@group(1) @binding(1) var u_vol_sampler: sampler;
@group(1) @binding(2) var<uniform> u_vol: VolumeUniform;
@group(1) @binding(3) var u_depth_tex: texture_depth_multisampled_2d;

struct VolVertIn {
    @location(0) unit_pos: vec3<f32>, // [0, 1]^3 unit cube corner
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

// Interleaved Gradient Noise (IGN) eliminates grainy white-noise dithering in volume clouds.
fn ign_dither(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

@fragment
fn fs_volume(in: VolVertOut) -> @location(0) vec4<f32> {
    let ro = u_vol.camera_eye.xyz;
    let rd = normalize(in.world_pos - ro);
    let hit = intersect_aabb(ro, rd, u_vol.crop_min.xyz, u_vol.crop_max.xyz);
    let t_start = max(hit.x, 0.0);

    // Clamp ray exit against opaque scene depth (slices, horizons, wells, bbox)!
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

    if (t_end <= t_start) {
        discard;
    }

    let steps = max(u32(u_vol.crop_max.w), 16u);
    let span_t = t_end - t_start;
    let dt = span_t / f32(steps);
    let jitter = ign_dither(in.clip_pos.xy) * dt;

    let half_ext = max(u_vol.survey_half.xyz, vec3<f32>(1e-4));
    let val_span = max(u_vol.clip_max - u_vol.clip_min, 1e-6);
    let is_sym = u_vol.crop_min.w > 0.5;
    let deadband = clamp(u_vol.deadband, 0.0, 0.96);
    let vol_dims = max(vec3<f32>(textureDimensions(u_vol_tex, 0)), vec3<f32>(4.0));
    let texel_step = 1.0 / vol_dims;
    let key_dir = normalize(vec3<f32>(0.50, 0.78, 0.36));
    let view_dir = -rd;

    var accum_rgb = vec3<f32>(0.0);
    var accum_a = 0.0;

    for (var i = 0u; i < steps; i = i + 1u) {
        let t = t_start + (f32(i) + 0.5) * dt + jitter;
        if (t > t_end) {
            break;
        }
        let pos = ro + rd * t;
        let u = (pos.x / half_ext.x) * 0.5 + 0.5;
        let v = 0.5 - (pos.y / half_ext.y) * 0.5;
        let w = (pos.z / half_ext.z) * 0.5 + 0.5;
        let uvw = vec3<f32>(u, v, w);

        let val = textureSampleLevel(u_vol_tex, u_vol_sampler, uvw, 0.0).r;
        let norm_v = clamp((val - u_vol.clip_min) / val_span, 0.0, 1.0);

        var strength = 0.0;
        if (is_sym) {
            let mag = abs(norm_v * 2.0 - 1.0);
            strength = clamp((mag - deadband) / max(1.0 - deadband, 0.04), 0.0, 1.0);
        } else {
            strength = clamp((norm_v - deadband) / max(1.0 - deadband, 0.04), 0.0, 1.0);
        }

        if (strength > 0.002) {
            let lut_col = textureSampleLevel(u_prim_lut, u_lut_sampler, vec2<f32>(norm_v, 0.5), 0.0);
            var sample_rgb = srgb_to_linear(lut_col.rgb);
            // Petrel-grade 3D gradient Blinn-Phong shading for visible voxels (sculptural depth, zero empty-space cost).
            if (strength > 0.04) {
                let gx = textureSampleLevel(u_vol_tex, u_vol_sampler, uvw + vec3<f32>(texel_step.x, 0.0, 0.0), 0.0).r
                       - textureSampleLevel(u_vol_tex, u_vol_sampler, uvw - vec3<f32>(texel_step.x, 0.0, 0.0), 0.0).r;
                let gy = textureSampleLevel(u_vol_tex, u_vol_sampler, uvw - vec3<f32>(0.0, texel_step.y, 0.0), 0.0).r
                       - textureSampleLevel(u_vol_tex, u_vol_sampler, uvw + vec3<f32>(0.0, texel_step.y, 0.0), 0.0).r;
                let gz = textureSampleLevel(u_vol_tex, u_vol_sampler, uvw + vec3<f32>(0.0, 0.0, texel_step.z), 0.0).r
                       - textureSampleLevel(u_vol_tex, u_vol_sampler, uvw - vec3<f32>(0.0, 0.0, texel_step.z), 0.0).r;
                let g = vec3<f32>(gx, gy, gz);
                let glen = length(g);
                if (glen > val_span * 0.015) {
                    var n_v = g / glen;
                    if (dot(n_v, view_dir) < 0.0) {
                        n_v = -n_v;
                    }
                    let shade_w = smoothstep(val_span * 0.015, val_span * 0.14, glen);
                    let diff = clamp((dot(n_v, key_dir) + 0.35) / 1.35, 0.0, 1.0);
                    let half_v = normalize(key_dir + view_dir);
                    let spec = pow(max(dot(n_v, half_v), 0.0), 28.0) * 0.24;
                    let lit_col = sample_rgb * (0.42 + 0.72 * diff) + vec3<f32>(spec);
                    sample_rgb = mix(sample_rgb, lit_col, shade_w * 0.85);
                }
            }
            let local_op = strength * strength * lut_col.a;
            let step_a = 1.0 - exp(-local_op * u_vol.density * dt * 22.0);
            accum_rgb = accum_rgb + (1.0 - accum_a) * sample_rgb * step_a;
            accum_a = accum_a + (1.0 - accum_a) * step_a;
            if (accum_a >= 0.985) {
                break;
            }
        }
    }

    if (accum_a < 0.004) {
        discard;
    }
    return vec4<f32>(linear_to_srgb(accum_rgb / max(accum_a, 1e-4)), accum_a);
}

// ============================================================================
// 5. Lit 3D Interpretation Mesh Shader (Horizons, Fault Surfaces, Well Tubes)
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
    // Flip normal for back-facing surfaces so undersides of horizons/faults catch clean studio light too.
    if (dot(n, view_dir) < 0.0) {
        n = -n;
    }

    // True Linear-Light 3-Point Studio + Hemisphere Shading -> sRGB output (silky CAD/Petrel depth)
    let albedo = srgb_to_linear(in.color.rgb);
    let key_dir = normalize(vec3<f32>(0.50, 0.80, 0.32));
    let fill_dir = normalize(vec3<f32>(-0.68, 0.34, -0.56));
    let back_dir = normalize(vec3<f32>(-0.20, -0.62, 0.75));

    // Hemisphere ambient in linear light: cool slate bounce below, neutral studio dome above
    let hemi_t = n.y * 0.5 + 0.5;
    let ambient = mix(vec3<f32>(0.08, 0.11, 0.17), vec3<f32>(0.26, 0.28, 0.32), hemi_t);

    // Soft-wrapped key diffuse + subtle cool fill eliminates harsh shadow bands on curved domes
    let diff_key = clamp((dot(n, key_dir) + 0.25) / 1.25, 0.0, 1.0);
    let diff_fill = max(dot(n, fill_dir), 0.0) * 0.26;
    let diff_back = max(dot(n, back_dir), 0.0) * 0.12;

    // Satin geological specular (broad micro-sheen + tight specular highlight)
    let half_key = normalize(key_dir + view_dir);
    let ndh = max(dot(n, half_key), 0.0);
    let spec_broad = pow(ndh, 22.0) * 0.09;
    let spec_crisp = pow(ndh, 88.0) * 0.16;

    // Subtle Fresnel rim in linear space for clean silhouette separation
    let ndv = clamp(dot(n, view_dir), 0.0, 1.0);
    let fresnel = pow(1.0 - ndv, 3.2) * 0.14;
    let rim_tint = mix(albedo, vec3<f32>(0.85, 0.92, 1.0), 0.55);

    let key_tint = vec3<f32>(1.04, 0.99, 0.93);
    let fill_tint = vec3<f32>(0.68, 0.82, 1.05);
    let lit = albedo * (ambient + key_tint * (0.86 * diff_key) + fill_tint * (diff_fill + diff_back));
    let spec_col = mix(albedo, vec3<f32>(1.0), 0.80) * (spec_broad + spec_crisp);
    var rgb = lit + spec_col + rim_tint * fresnel;

    // Crisp screen-space-derivative topographic elevation contour lines on gently-dipping surfaces
    // (horizons, domes, closures, salt tops) with zero aliasing and zero vertical-tube striping!
    if (u_cam.contour_params.x > 0.5 && in.color.a >= 0.80) {
        let horiz_w = smoothstep(0.35, 0.74, abs(n.y));
        let spacing = max(u_cam.contour_params.y, 0.005);
        let v_minor = in.world_pos.y / spacing;
        let fw_minor = max(fwidth(v_minor), 1e-4);
        let d_minor = abs(fract(v_minor - 0.5) - 0.5) / fw_minor;
        let minor_line = (1.0 - smoothstep(0.55, 1.45, d_minor)) * 0.55;

        let v_major = in.world_pos.y / (spacing * 5.0);
        let fw_major = max(fwidth(v_major), 1e-4);
        let d_major = abs(fract(v_major - 0.5) - 0.5) / fw_major;
        let major_line = (1.0 - smoothstep(0.75, 1.65, d_major));

        let c_alpha = clamp(max(minor_line, major_line) * horiz_w * u_cam.contour_params.z, 0.0, 0.75);
        rgb = mix(rgb, rgb * 0.16, c_alpha);
    }

    return vec4<f32>(linear_to_srgb(rgb), in.color.a);
}

// ============================================================================
// 6. Studio Radial Gradient Backdrop Shader
// ============================================================================

@fragment
fn fs_backdrop(in: BlitOut) -> @location(0) vec4<f32> {
    let center = vec2<f32>(0.5, 0.44);
    let d = length((in.uv - center) * vec2<f32>(1.35, 1.0));
    let inner = vec3<f32>(0.095, 0.118, 0.158);
    let outer = vec3<f32>(0.038, 0.046, 0.064);
    let t = smoothstep(0.0, 1.05, d);
    return vec4<f32>(mix(inner, outer, t), 1.0);
}

