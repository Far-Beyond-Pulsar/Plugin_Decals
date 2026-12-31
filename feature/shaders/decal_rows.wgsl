// A decal's row (`//!use decal_rows`; `crate::GpuDecal`) and what its size on
// screen leaves of it. The reader has Helio's prelude and binds
// `cameras: array<Camera, 2>` and `decals: array<GpuDecal>`.

struct GpuDecal {
    transform: mat4x4<f32>, color: vec4<f32>,
    albedo_texture_index: u32, normal_texture_index: u32,
    roughness_texture_index: u32, roughness: f32,
    blend_mode: u32, decal_type: u32,
    fade_time: f32, fade_start_delay: f32, age: f32,
    // Whether its normals follow the surface's (bit 0), and the cosine of the
    // steepest surface that shows it (high 16 bits, unorm): `facing`.
    facing: u32, depth_fade: f32,
    // Sort order (low 16 bits, signed) and screen size limit (high, unorm):
    // `order_limit` of `gpu_types.rs`.
    order_limit: u32,
}

/// What is left of decal `row` by its size on screen, seen from `eye`: the
/// diameter of its box's bounding sphere as a share of the view's height. Gone
/// at its limit and below, whole from twice the limit (all of it with none).
fn decal_screen_opacity(row: u32, eye: vec3<f32>) -> f32 {
    let limit = f32(decals[row].order_limit >> 16u) / 65535.0;
    if limit <= 0.0 { return 1.0; }
    let m = decals[row].transform;
    // Row `i` of the matrix is the box's axis `i` over its half extent.
    var center = vec3<f32>(0.0);
    var radius2 = 0.0;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let axis = vec3<f32>(m[0][i], m[1][i], m[2][i]);
        let inverse2 = 1.0 / dot(axis, axis);
        center -= axis * (m[3][i] * inverse2);
        radius2 += inverse2;
    }
    // By the distance to the eye, so turning the camera changes nothing; an
    // orthographic view draws every distance alike.
    var away = 1.0;
    if cameras[0].proj[3][3] == 0.0 { away = max(length(center - eye), 1e-6); }
    let share = sqrt(radius2) * abs(cameras[0].proj[1][1]) / away;
    return clamp(share / limit - 1.0, 0.0, 1.0);
}
