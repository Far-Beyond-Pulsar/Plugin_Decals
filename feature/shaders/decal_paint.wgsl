// What a decal does to the surface under it (`//!use decal_paint`), the same
// for a G-buffer texel (`decal_collect.wgsl`) and for a surface a drawer is
// about to light (`decal_change.wgsl`). The reader has Helio's prelude and the
// scene texture table's reads, and `//!use decal_rows` with what it binds.

const DECAL_TRANSLUCENT: u32 = 0u; const DECAL_ALPHA: u32 = 1u; const DECAL_ADD: u32 = 2u; const DECAL_MULTIPLY: u32 = 3u;
const DECAL_COLOUR: u32 = 0u; const DECAL_NORMAL: u32 = 1u; const DECAL_EMISSION: u32 = 2u; const DECAL_ALL: u32 = 3u;
// Colour (and normal) and roughness.
const DECAL_COLOUR_ROUGHNESS: u32 = 4u;

// Matches GpuMaterial::NO_TEXTURE — decal uses tint only.
const DECAL_NO_TEXTURE: u32 = 0xFFFFFFFFu;

// No reader has implicit derivatives here: `dx` and `dy` are how far the
// decal's UV moves to the next pixel across and down.
fn sample_decal_texture(texture_index: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    return scene_texture_sample_grad(texture_index, uv, dx, dy);
}

/// A step in decal space as a step in the decal's UV.
fn decal_uv_step(transform: mat4x4<f32>, step: vec3<f32>) -> vec2<f32> {
    return (transform * vec4<f32>(step, 0.0)).xy * vec2<f32>(0.5, -0.5);
}

fn decal_fade_opacity(age: f32, delay: f32, time: f32) -> f32 {
    if time <= 0.0 { return 1.0; }
    if age < delay { return 1.0; }
    return clamp(1.0 - (age - delay) / time, 0.0, 1.0);
}

/// What is left of a decal at depth `z` of its box (-1..1): it fades to nothing
/// over the last `fade` of the way to an end face. Without a fade, a surface
/// that crosses the face shows the cut as a line.
fn decal_depth_opacity(z: f32, fade: f32) -> f32 {
    if fade <= 0.0 { return 1.0; }
    return clamp((1.0 - abs(z)) / fade, 0.0, 1.0);
}

/// What is left of a decal on a surface with this `normal`, by its `facing` word: all of it
/// where the surface lies along the image, and nothing from the decal's steepest angle on,
/// fading over the 15 degrees before. Past it the image is smeared along the surface: a
/// floor's stain down the wall beside it. Either way round: a decal has no back.
fn decal_angle_opacity(m: mat4x4<f32>, normal: vec3<f32>, facing: u32) -> f32 {
    let least = f32(facing >> 16u) * (1.0 / 65535.0);
    if least <= 0.0 { return 1.0; }
    let along = abs(dot(normalize(vec3<f32>(m[0][2], m[1][2], m[2][2])), normal));
    // The cosine 15 degrees sooner.
    let whole = min(least * 0.9659258 + sqrt(max(1.0 - least * least, 0.0)) * 0.2588190, 1.0);
    return clamp((along - least) / max(whole - least, 1e-4), 0.0, 1.0);
}

fn decal_blend_over(back: vec4<f32>, front: vec4<f32>) -> vec4<f32> {
    let a = clamp(front.a, 0.0, 1.0);
    return vec4<f32>(mix(back.rgb, front.rgb, a), back.a);
}
fn decal_blend_add(back: vec4<f32>, front: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(back.rgb + front.rgb * front.a, back.a);
}
fn decal_blend_mul(back: vec4<f32>, front: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(back.rgb * mix(vec3<f32>(1.0), front.rgb, front.a), back.a);
}
fn decal_blend_normal(back: vec3<f32>, front: vec3<f32>, a: f32) -> vec3<f32> {
    return normalize(mix(back, front, a));
}

/// Rotate a decal tangent-space normal into world space.
///
/// `transform` maps world -> decal space, so the *rows* of its upper 3x3 are the
/// decal's axes in world space (row i dotted with a world position gives decal
/// coordinate i). Rotating by the transpose therefore takes decal space back to
/// world. `m[c][r]` is column c, row r, hence the indexing below.
///
/// The projection axis (row 2) is deliberately not used to *replace* the surface
/// normal: its sign depends on how the caller built the transform, and a decal
/// with no normal map should leave the shading normal alone regardless.
fn decal_tangent_to_world(m: mat4x4<f32>, n: vec3<f32>) -> vec3<f32> {
    let tx = normalize(vec3<f32>(m[0][0], m[1][0], m[2][0]));
    let ty = normalize(vec3<f32>(m[0][1], m[1][1], m[2][1]));
    let tz = normalize(vec3<f32>(m[0][2], m[1][2], m[2][2]));
    return normalize(n.x * tx + n.y * ty + n.z * tz);
}

// A point a decal may lie on, in the world of what the pixel shows.
struct DecalPlace {
    position:   vec3<f32>,
    // To the next pixel across and down at the same depth: the least of the
    // surface a pixel covers, so a decal is never softer than its surface.
    step_x:     vec3<f32>,
    step_y:     vec3<f32>,
    // The normal of the surface before any decal.
    normal:     vec3<f32>,
    // From the space `DecalPaint::normal` is in to that world.
    to_content: mat3x3<f32>,
    eye:        vec3<f32>,
}

// The surface as the decals leave it.
struct DecalPaint {
    albedo:           vec4<f32>,
    normal:           vec3<f32>,
    // Occlusion, roughness, metallic, and what the reader keeps there.
    orm:              vec4<f32>,
    emission:         vec4<f32>,
    // Whether a decal said anything of these two.
    normal_painted:   bool,
    emission_painted: bool,
}

/// `paint` with decal `row` over it.
fn decal_paint(paint: DecalPaint, row: u32, place: DecalPlace) -> DecalPaint {
    var out = paint;
    let d = decals[row];
    let da = decal_fade_opacity(d.age, d.fade_start_delay, d.fade_time);
    if da <= 0.0 { return paint; }

    let dl = d.transform * vec4<f32>(place.position, 1.0);
    if abs(dl.x) > 1.0 || abs(dl.y) > 1.0 || dl.z < -1.0 || dl.z > 1.0 { return paint; }

    let duv = vec2<f32>(dl.x*0.5+0.5, 0.5-dl.y*0.5);
    let duvc = clamp(duv, vec2<f32>(0.0), vec2<f32>(1.0));

    let duv_dx = decal_uv_step(d.transform, place.step_x);
    let duv_dy = decal_uv_step(d.transform, place.step_y);

    let tint = d.color;

    var decal_albedo = vec4<f32>(1.0);
    if d.albedo_texture_index != DECAL_NO_TEXTURE {
        decal_albedo = sample_decal_texture(d.albedo_texture_index, duvc, duv_dx, duv_dy);
    }

    // The texture's alpha is the decal's shape mask, so it gates every
    // channel below (including emissive) rather than just albedo.
    let opa = tint.a * da * decal_albedo.a * decal_depth_opacity(dl.z, d.depth_fade)
        * decal_angle_opacity(d.transform, place.normal, d.facing) * decal_screen_opacity(row, place.eye);
    if opa <= 0.0 { return paint; }

    let wn = place.normal;
    let dc = vec4<f32>(decal_albedo.rgb * tint.rgb, opa);

    // Only a decal that carries a normal map may perturb the shading normal.
    // Without one there is nothing to say about the surface's orientation, so
    // the G-buffer normal is left exactly as the geometry pass wrote it.
    let has_normal_map = d.normal_texture_index != DECAL_NO_TEXTURE;
    var fnrm = wn;
    if has_normal_map {
        let tn = sample_decal_texture(d.normal_texture_index, duvc, duv_dx, duv_dy).xyz * 2.0 - 1.0;
        // `facing`'s first bit re-anchors the perturbation to the surface the decal
        // landed on, rather than the decal's own projection frame.
        fnrm = select(
            decal_tangent_to_world(d.transform, tn),
            decal_blend_normal(wn, decal_tangent_to_world(d.transform, tn), 0.5),
            (d.facing & 1u) != 0u,
        );
    }

    if d.decal_type == DECAL_COLOUR || d.decal_type == DECAL_ALL || d.decal_type == DECAL_COLOUR_ROUGHNESS {
        if d.blend_mode == DECAL_TRANSLUCENT || d.blend_mode == DECAL_ALPHA { out.albedo = decal_blend_over(out.albedo, dc); }
        else if d.blend_mode == DECAL_ADD { out.albedo = decal_blend_add(out.albedo, dc); }
        else if d.blend_mode == DECAL_MULTIPLY { out.albedo = decal_blend_mul(out.albedo, dc); }
        if has_normal_map {
            out.normal = transpose(place.to_content) * decal_blend_normal(wn, fnrm, opa);
            out.normal_painted = true;
        }
    }
    if d.decal_type == DECAL_NORMAL && has_normal_map {
        out.normal = transpose(place.to_content) * decal_blend_normal(wn, fnrm, opa);
        out.normal_painted = true;
    }
    if d.decal_type == DECAL_EMISSION || d.decal_type == DECAL_ALL {
        // Weighted by the decal's own opacity.
        let de = vec4<f32>(tint.rgb, opa);
        out.emission = select(decal_blend_over(out.emission, de), decal_blend_add(out.emission, de), d.blend_mode == DECAL_ADD);
        out.emission_painted = true;
    }
    if (d.decal_type == DECAL_ALL || d.decal_type == DECAL_COLOUR_ROUGHNESS) && (d.blend_mode == DECAL_TRANSLUCENT || d.blend_mode == DECAL_ALPHA) {
        // The decal's own roughness, scaled by its texture's green
        // channel. A decal that writes roughness is not metal there.
        var rough = d.roughness;
        if d.roughness_texture_index != DECAL_NO_TEXTURE {
            rough *= sample_decal_texture(d.roughness_texture_index, duvc, duv_dx, duv_dy).g;
        }
        // `All` also clears the occlusion under it.
        let occlusion = select(out.orm.r, mix(out.orm.r, 1.0, opa), d.decal_type == DECAL_ALL);
        out.orm = vec4<f32>(occlusion, mix(out.orm.g, clamp(rough, 0.0, 1.0), opa), mix(out.orm.b, 0.0, opa), out.orm.a);
    }
    return out;
}
