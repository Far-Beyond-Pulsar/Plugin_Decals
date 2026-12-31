enable wgpu_binding_array;
//!use helio_prelude
//!use frame_surface
//!use texture_demand
//!use scene_texture_table
//!use decal_rows
//!use decal_paint
//!use decal_sort

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> globals: DecalGlobals;
@group(0) @binding(2) var<storage, read> decals: array<GpuDecal>;
// This frame's depth, after every surface (not the Hi-Z: that is the frame
// before's). Bound as an unfilterable float, which a depth texture may be: a
// `texture_depth_2d` has no `textureLoad` on WGPU's GL/GLES backend.
@group(0) @binding(3) var scene_depth: texture_2d<f32>;
@group(0) @binding(4) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(5) var gbuf_normal: texture_2d<u32>;
@group(0) @binding(6) var gbuf_orm: texture_2d<f32>;
@group(0) @binding(7) var gbuf_emissive: texture_2d<u32>;
@group(0) @binding(8) var temp_albedo: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(9) var temp_normal: texture_storage_2d<r32uint, write>;
@group(0) @binding(10) var temp_orm: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(11) var temp_emissive: texture_storage_2d<r32uint, write>;
// The G-buffer's surface tags: a pixel drawn through a remap (a portal
// chain's content) says which (`gbuffer_remap_of`).
@group(0) @binding(12) var gbuf_surface: texture_2d<f32>;
// `helio_frame_api::lighting::VIEW_REMAPS`: per remap, the drawn space to the
// content's own world. A uniform: the compute stage binds enough storage.
@group(0) @binding(13) var<uniform> view_remaps: array<mat4x4<f32>, 1024>;
// Holds `SURFACE_FLAG_NO_OVERLAYS` (`gbuffer_surface_texels`).
@group(0) @binding(14) var gbuf_specular: texture_2d<u32>;
// Per tile, row by row: 1 where a decal reaches it (`decal_apply.wgsl` copies
// those back and leaves the others alone). The last `MAX_ROWS` words are the
// decals' rows in the order they blend in (`cs_sort_*` writes them).
@group(0) @binding(15) var<storage, read_write> tiles: array<u32>;
// Scene-wide bindless texture table, shared with the GBuffer pass. Indexed by
// GpuDecal::albedo_texture_index, which is a texture slot (TextureId::slot()).
//!declare scene_texture_table(1, 0)
// The mip each table slot is read at this frame (`texture_demand.wgsl`).
//!declare texture_demand(1, 0)

// Per sort key and block: the block's rows with that key, then where the next of
// them goes. Zero between sorts.
@group(0) @binding(16) var<storage, read_write> bins: array<atomic<u32>>;

/// The world position at `ndc` (xy) and `depth`.
fn world_at(ndc: vec2<f32>, depth: f32) -> vec3<f32> {
    let world = cameras[0].view_proj_inv * vec4<f32>(ndc, depth, 1.0);
    return world.xyz / world.w;
}

/// Whether the object the pixel shows takes decals (`SURFACE_FLAG_NO_OVERLAYS`).
fn takes_decals(pxl: vec2<i32>) -> bool {
    return (textureLoad(gbuf_specular, pxl, 0).x & GBUFFER_SPECULAR_NO_OVERLAYS) == 0u;
}

// ── Tiled culling ──────────────────────────────────────────────────────────────
// A workgroup is a 16 x 16 tile. It bounds the positions its pixels show, tests
// every decal against that box once (its invocations sharing the rows), and
// each pixel then visits only the decals that reach the tile, in the order they
// blend in. The list is a bit per place in that order, so no tile overflows it.

const TILE_PIXELS: u32 = 256u;
const NOWHERE: f32 = 1e30;

// Per invocation, its pixel's content position (`w` 1) or nothing (`w` 0).
var<workgroup> tile_positions: array<vec4<f32>, 256>;
var<workgroup> tile_lo: vec3<f32>;
var<workgroup> tile_hi: vec3<f32>;
var<workgroup> tile_mask: array<atomic<u32>, 512>;
var<workgroup> tile_reached: atomic<u32>;
// 1 where a pixel of the tile shows content through a remap.
var<workgroup> tile_remapped: atomic<u32>;

/// Whether decal `row`'s box may reach the box `lo`..`hi`: the box's bounds in
/// decal space against the decal's -1..1 (with a margin for rounding).
fn decal_reaches(row: u32, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    // Empty and fully transparent rows draw nothing (an empty row's zero
    // transform would otherwise contain every point).
    if decals[row].color.a <= 0.0 { return false; }
    let m = decals[row].transform;
    let half = (hi - lo) * 0.5;
    let center = (m * vec4<f32>(lo + half, 1.0)).xyz;
    let reach = abs(m[0].xyz) * half.x + abs(m[1].xyz) * half.y + abs(m[2].xyz) * half.z;
    return all(abs(center) - reach <= vec3<f32>(1.001));
}

@compute @workgroup_size(16, 16, 1)
fn cs_main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) tile: vec3<u32>,
) {
    let pxl = vec2<i32>(id.xy);
    let sz = textureDimensions(gbuf_albedo);
    // No early return before the last barrier: every invocation takes part.
    var drawn = id.x < u32(sz.x) && id.y < u32(sz.y);
    var depth = 0.0;
    if drawn {
        depth = textureLoad(scene_depth, pxl, 0).x;
        drawn = !helio_is_sky(depth);
    }

    // Decals land in the world a pixel shows: a pixel drawn through a remap
    // (what a portal chain shows) is taken back to its content's world, its
    // position and normal both, so the decals there paint it and the decals
    // here do not. The G-buffer keeps its normal in the drawn space.
    var to_content = mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    var content_pos = vec3<f32>(0.0);
    // To the next pixel across and down at the same depth: the least of the
    // surface a pixel covers, so a decal is never softer than its surface.
    var step_x = vec3<f32>(0.0);
    var step_y = vec3<f32>(0.0);
    if drawn {
        let uv_scr = vec2<f32>((f32(pxl.x)+0.5)/f32(sz.x), (f32(pxl.y)+0.5)/f32(sz.y));
        let ndc = vec2<f32>(uv_scr.x*2.0-1.0, 1.0-uv_scr.y*2.0);
        let world_pos = world_at(ndc, depth);
        let remap = gbuffer_remap_of(textureLoad(gbuf_surface, pxl, 0).rg);
        if remap >= 0 {
            to_content = view_remaps[remap];
            atomicStore(&tile_remapped, 1u);
        }
        content_pos = (to_content * vec4<f32>(world_pos, 1.0)).xyz;
        // An upscaled view reads finer levels (`UpscaleOptions`).
        let footprint = exp2(bitcast<f32>(cameras[0].view_info.x));
        let across = world_at(ndc + vec2<f32>(2.0 / f32(sz.x), 0.0), depth) - world_pos;
        let down = world_at(ndc - vec2<f32>(0.0, 2.0 / f32(sz.y)), depth) - world_pos;
        step_x = (to_content * vec4<f32>(across * footprint, 0.0)).xyz;
        step_y = (to_content * vec4<f32>(down * footprint, 0.0)).xyz;
    }
    tile_positions[lane] = vec4<f32>(content_pos, select(0.0, 1.0, drawn));
    workgroupBarrier();

    if lane == 0u {
        var lo = vec3<f32>(NOWHERE);
        var hi = vec3<f32>(-NOWHERE);
        for (var i = 0u; i < TILE_PIXELS; i = i + 1u) {
            let p = tile_positions[i];
            if p.w > 0.0 {
                lo = min(lo, p.xyz);
                hi = max(hi, p.xyz);
            }
        }
        tile_lo = lo;
        tile_hi = hi;
    }
    workgroupBarrier();

    let count = min(globals.decal_count, MAX_ROWS);
    let base = sorted_base();
    let lo = tile_lo;
    let hi = tile_hi;
    // A decal too small to show is left out here, so it costs its tiles nothing.
    // A tile that shows remapped content has more than one eye: its pixels say.
    let one_eye = atomicLoad(&tile_remapped) == 0u;
    if lo.x <= hi.x {
        for (var rank = lane; rank < count; rank = rank + TILE_PIXELS) {
            let row = tiles[base + rank];
            if decal_reaches(row, lo, hi)
                && (!one_eye || decal_screen_opacity(row, cameras[0].position_near.xyz) > 0.0) {
                atomicOr(&tile_mask[rank / 32u], 1u << (rank % 32u));
                atomicStore(&tile_reached, 1u);
            }
        }
    }
    workgroupBarrier();

    let reached = atomicLoad(&tile_reached);
    if lane == 0u {
        tiles[tile.y * ((u32(sz.x) + 15u) / 16u) + tile.x] = reached;
    }
    if reached == 0u { return; }

    // Every pixel under a decal reads the same few textures: they take turns to
    // say so, or they wait on each other's words.
    texture_demand_take_turn(id.y * u32(sz.x) + id.x, globals.frame);
    let ea = textureLoad(gbuf_albedo, pxl, 0);
    let en = textureLoad(gbuf_normal, pxl, 0);
    let surface_normal = helio_gbuffer_normal(en);
    let eo = textureLoad(gbuf_orm, pxl, 0);
    let ee = textureLoad(gbuf_emissive, pxl, 0);

    // The normal and emission stay the words they are where no decal says anything of them.
    var paint = DecalPaint(ea, surface_normal, eo, vec4<f32>(scene_unpack_radiance(ee.x), 0.0), false, false);
    let content_rotation = mat3x3<f32>(to_content[0].xyz, to_content[1].xyz, to_content[2].xyz);
    let words = (count + 31u) / 32u;
    // The eye as the pixel's content sees it.
    let eye = (to_content * vec4<f32>(cameras[0].position_near.xyz, 1.0)).xyz;
    let place = DecalPlace(content_pos, step_x, step_y, normalize(content_rotation * surface_normal), content_rotation, eye);
    let paints = drawn && takes_decals(pxl);
    for (var word = 0u; word < select(0u, words, paints); word = word + 1u) {
        var bits = atomicLoad(&tile_mask[word]);
        while bits != 0u {
            let row = tiles[base + word * 32u + firstTrailingBit(bits)];
            bits = bits & (bits - 1u);
            paint = decal_paint(paint, row, place);
        }
    }

    // Written whatever the pixel shows: `decal_apply.wgsl` copies every pixel of
    // the tile back, so one left out would get what an earlier frame left here.
    textureStore(temp_albedo, pxl, paint.albedo);
    textureStore(temp_normal, pxl, vec4<u32>(select(en.x, scene_pack_unit(paint.normal), paint.normal_painted), 0u, 0u, 0u));
    textureStore(temp_orm, pxl, paint.orm);
    textureStore(temp_emissive, pxl, vec4<u32>(select(ee.x, scene_pack_radiance(paint.emission.rgb), paint.emission_painted), 0u, 0u, 0u));
}
