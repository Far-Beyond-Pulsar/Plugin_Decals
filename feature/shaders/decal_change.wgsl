// The decals on a surface a drawer is about to light
// (`helio_frame_api::surface_change`): what `decal_collect.wgsl` does to a
// G-buffer, with the same `decal_paint`. The drawer binds `cameras`; `decals` and
// `decal_tiles` are the change's own buffers.

/// `paint` with every decal of the tile round `frag_xy` over it.
fn decal_paint_tile(start: DecalPaint, place: DecalPlace, frag_xy: vec2<f32>) -> DecalPaint {
    var paint = start;
    let count = decal_tiles[0];
    let tile = vec2<u32>(frag_xy) / DECAL_TILE;
    let at = DECAL_TILES_HEADER + (tile.y * decal_tiles[1] + tile.x) * decal_tile_stride(count);
    let summary_words = decal_tile_summary_words(count);
    let order = arrayLength(&decal_tiles) - DECAL_ORDER_WORDS;
    for (var s = 0u; s < summary_words; s = s + 1u) {
        var words = decal_tiles[at + s];
        while words != 0u {
            let word = s * 32u + firstTrailingBit(words);
            words = words & (words - 1u);
            var bits = decal_tiles[at + summary_words + word];
            while bits != 0u {
                let row = decal_tiles[order + word * 32u + firstTrailingBit(bits)];
                bits = bits & (bits - 1u);
                paint = decal_paint(paint, row, place);
            }
        }
    }
    return paint;
}

/// The place of a surface of normal `normal` drawn at `world_pos`.
fn decal_place(world_pos: vec3<f32>, normal: vec3<f32>) -> DecalPlace {
    let view = cameras[0].view;
    // One pixel at the surface's depth. An upscaled view reads finer levels
    // (`UpscaleOptions`).
    let w = (cameras[0].view_proj * vec4<f32>(world_pos, 1.0)).w
        * exp2(bitcast<f32>(cameras[0].view_info.x));
    let across = vec3<f32>(view[0][0], view[1][0], view[2][0]) * (2.0 * w / (f32(decal_tiles[2]) * cameras[0].proj[0][0]));
    let down = vec3<f32>(view[0][1], view[1][1], view[2][1]) * (-2.0 * w / (f32(decal_tiles[3]) * cameras[0].proj[1][1]));
    let same = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    return DecalPlace(world_pos, across, down, normal, same, cameras[0].position_near.xyz);
}

fn surface_change_decals(surface: SurfaceData, world_pos: vec3<f32>, frag_xy: vec2<f32>) -> SurfaceData {
    if decal_tiles[0] == 0u || (surface.flags & SURFACE_FLAG_NO_OVERLAYS) != 0u { return surface; }
    let start = DecalPaint(
        surface.albedo, surface.normal, vec4<f32>(surface.ao, surface.roughness, surface.metallic, 0.0),
        vec4<f32>(surface.emissive, 0.0), false, false);
    let paint = decal_paint_tile(start, decal_place(world_pos, surface.normal), frag_xy);
    // The reflectance at normal incidence stays the material's, as in the
    // G-buffer, whose targets hold no colour past 1.
    var out = surface;
    out.albedo = vec4<f32>(clamp(paint.albedo.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), surface.albedo.a);
    out.normal = paint.normal;
    out.ao = paint.orm.r;
    out.roughness = paint.orm.g;
    out.metallic = paint.orm.b;
    out.emissive = paint.emission.rgb;
    return out;
}
