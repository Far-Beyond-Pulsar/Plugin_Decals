enable wgpu_binding_array;
//!use helio_prelude
//!use frame_surface
//!use texture_demand
//!use scene_texture_table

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

const BT: u32 = 0u; const BA: u32 = 1u; const BADD: u32 = 2u; const BMUL: u32 = 3u;
const DT_AN: u32 = 0u; const DT_NO: u32 = 1u; const DT_EM: u32 = 2u; const DT_AL: u32 = 3u;
// Colour (and normal) and roughness.
const DT_AR: u32 = 4u;

// Matches GpuMaterial::NO_TEXTURE — decal uses tint only.
const NO_TEXTURE: u32 = 0xFFFFFFFFu;

struct DecalGlobals { decal_count: u32, frame: u32, _pad0: u32, _pad1: u32 }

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

// A compute stage has no implicit derivatives: `dx` and `dy` are how far the
// decal's UV moves to the next pixel across and down.
fn sample_decal_texture(texture_index: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    return scene_texture_sample_grad(texture_index, uv, dx, dy);
}

/// The world position at `ndc` (xy) and `depth`.
fn world_at(ndc: vec2<f32>, depth: f32) -> vec3<f32> {
    let world = cameras[0].view_proj_inv * vec4<f32>(ndc, depth, 1.0);
    return world.xyz / world.w;
}

/// A step in decal space as a step in the decal's UV.
fn decal_uv_step(transform: mat4x4<f32>, step: vec3<f32>) -> vec2<f32> {
    return (transform * vec4<f32>(step, 0.0)).xy * vec2<f32>(0.5, -0.5);
}

fn fade_opacity(age: f32, delay: f32, time: f32) -> f32 {
    if time <= 0.0 { return 1.0; }
    if age < delay { return 1.0; }
    return clamp(1.0 - (age - delay) / time, 0.0, 1.0);
}

/// What is left of a decal at depth `z` of its box (-1..1): it fades to nothing
/// over the last `fade` of the way to an end face. Without a fade, a surface
/// that crosses the face shows the cut as a line.
fn depth_opacity(z: f32, fade: f32) -> f32 {
    if fade <= 0.0 { return 1.0; }
    return clamp((1.0 - abs(z)) / fade, 0.0, 1.0);
}

/// What is left of a decal on a surface with this `normal`, by its `facing` word: all of it
/// where the surface lies along the image, and nothing from the decal's steepest angle on,
/// fading over the 15 degrees before. Past it the image is smeared along the surface: a
/// floor's stain down the wall beside it. Either way round: a decal has no back.
fn angle_opacity(m: mat4x4<f32>, normal: vec3<f32>, facing: u32) -> f32 {
    let least = f32(facing >> 16u) * (1.0 / 65535.0);
    if least <= 0.0 { return 1.0; }
    let along = abs(dot(normalize(vec3<f32>(m[0][2], m[1][2], m[2][2])), normal));
    // The cosine 15 degrees sooner.
    let whole = min(least * 0.9659258 + sqrt(max(1.0 - least * least, 0.0)) * 0.2588190, 1.0);
    return clamp((along - least) / max(whole - least, 1e-4), 0.0, 1.0);
}

fn blend_over(back: vec4<f32>, front: vec4<f32>) -> vec4<f32> {
    let a = clamp(front.a, 0.0, 1.0);
    return vec4<f32>(mix(back.rgb, front.rgb, a), back.a);
}
fn blend_add(back: vec4<f32>, front: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(back.rgb + front.rgb * front.a, back.a);
}
fn blend_mul(back: vec4<f32>, front: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(back.rgb * mix(vec3<f32>(1.0), front.rgb, front.a), back.a);
}
fn blend_nrm(back: vec3<f32>, front: vec3<f32>, a: f32) -> vec3<f32> {
    return normalize(mix(back, front, a));
}

/// Whether the object the pixel shows takes decals (`SURFACE_FLAG_NO_OVERLAYS`).
fn takes_decals(pxl: vec2<i32>) -> bool {
    return (textureLoad(gbuf_specular, pxl, 0).x & GBUFFER_SPECULAR_NO_OVERLAYS) == 0u;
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

// ── Blend order ────────────────────────────────────────────────────────────────
// Decals blend by sort order, rows of one order in row order. The rows are
// sorted once a frame, before the tiles are filled: a counting sort over blocks
// of rows, so a tile's list is a bit per place in that order and neither a tile
// nor a pixel pays for the orders. No thread loops over more than a few hundred.

// Rows the tile mask holds: `crate::MAX_DECAL_LIMIT`.
const DECAL_MASK_WORDS: u32 = 512u;
const MAX_ROWS: u32 = DECAL_MASK_WORDS * 32u;
// Rows a sort block holds (`crate::SORT_BLOCK`), and the blocks of the most rows.
const SORT_BLOCK: u32 = 256u;
const SORT_BLOCKS: u32 = MAX_ROWS / SORT_BLOCK;
const SORT_KEYS: u32 = 256u;

// Per sort key and block: the block's rows with that key, then where the next of
// them goes. Zero between sorts.
@group(0) @binding(16) var<storage, read_write> bins: array<atomic<u32>>;

var<workgroup> key_totals: array<u32, 256>;

/// Where `tiles` keeps the sorted rows.
fn sorted_base() -> u32 {
    return arrayLength(&tiles) - MAX_ROWS;
}

/// Decal `row`'s sort order as 0..255, the lowest first.
fn order_key(row: u32) -> u32 {
    let order = extractBits(bitcast<i32>(decals[row].order_limit), 0u, 16u);
    return u32(clamp(order + 128, 0, 255));
}

/// One workgroup a block: counts its rows by key.
@compute @workgroup_size(256)
fn cs_sort_count(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.x;
    if row >= min(globals.decal_count, MAX_ROWS) { return; }
    atomicAdd(&bins[order_key(row) * SORT_BLOCKS + row / SORT_BLOCK], 1u);
}

/// One workgroup, an invocation a key: turns the counts into where each block's
/// rows of a key start, lower keys first and then earlier blocks.
@compute @workgroup_size(256)
fn cs_sort_scan(@builtin(local_invocation_index) key: u32) {
    let blocks = (min(globals.decal_count, MAX_ROWS) + SORT_BLOCK - 1u) / SORT_BLOCK;
    var total = 0u;
    for (var block = 0u; block < blocks; block = block + 1u) {
        total += atomicLoad(&bins[key * SORT_BLOCKS + block]);
    }
    key_totals[key] = total;
    workgroupBarrier();
    var next = 0u;
    for (var lower = 0u; lower < key; lower = lower + 1u) {
        next += key_totals[lower];
    }
    for (var block = 0u; block < blocks; block = block + 1u) {
        let count = atomicLoad(&bins[key * SORT_BLOCKS + block]);
        atomicStore(&bins[key * SORT_BLOCKS + block], next);
        next += count;
    }
}

/// One invocation a block: places its rows, in row order, and clears its bins.
@compute @workgroup_size(1)
fn cs_sort_place(@builtin(workgroup_id) group: vec3<u32>) {
    let block = group.x;
    let first = block * SORT_BLOCK;
    let end = min(first + SORT_BLOCK, min(globals.decal_count, MAX_ROWS));
    let base = sorted_base();
    for (var row = first; row < end; row = row + 1u) {
        let place = atomicAdd(&bins[order_key(row) * SORT_BLOCKS + block], 1u);
        tiles[base + place] = row;
    }
    for (var key = 0u; key < SORT_KEYS; key = key + 1u) {
        atomicStore(&bins[key * SORT_BLOCKS + block], 0u);
    }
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

/// What is left of decal `row` by its size on screen, seen from `eye`: the
/// diameter of its box's bounding sphere as a share of the view's height. Gone
/// at its limit and below, whole from twice the limit (all of it with none).
fn screen_opacity(row: u32, eye: vec3<f32>) -> f32 {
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
                && (!one_eye || screen_opacity(row, cameras[0].position_near.xyz) > 0.0) {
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
    var ra = ea; var ro = eo;
    var rn = surface_normal; var normal_painted = false;
    var re = vec4<f32>(scene_unpack_radiance(ee.x), 0.0); var emission_painted = false;
    let content_rotation = mat3x3<f32>(to_content[0].xyz, to_content[1].xyz, to_content[2].xyz);
    let content_normal = normalize(content_rotation * surface_normal);
    let words = (count + 31u) / 32u;
    // The eye as the pixel's content sees it.
    let eye = (to_content * vec4<f32>(cameras[0].position_near.xyz, 1.0)).xyz;
    let paints = drawn && takes_decals(pxl);
    for (var word = 0u; word < select(0u, words, paints); word = word + 1u) {
        var bits = atomicLoad(&tile_mask[word]);
        while bits != 0u {
            let row = tiles[base + word * 32u + firstTrailingBit(bits)];
            bits = bits & (bits - 1u);
            let d = decals[row];
            let da = fade_opacity(d.age, d.fade_start_delay, d.fade_time);
            if da <= 0.0 { continue; }

            let dl = d.transform * vec4<f32>(content_pos, 1.0);
            if abs(dl.x) > 1.0 || abs(dl.y) > 1.0 || dl.z < -1.0 || dl.z > 1.0 { continue; }

            let duv = vec2<f32>(dl.x*0.5+0.5, 0.5-dl.y*0.5);
            let duvc = clamp(duv, vec2<f32>(0.0), vec2<f32>(1.0));

            let duv_dx = decal_uv_step(d.transform, step_x);
            let duv_dy = decal_uv_step(d.transform, step_y);

            let tint = d.color;

            var decal_albedo = vec4<f32>(1.0);
            if d.albedo_texture_index != NO_TEXTURE {
                decal_albedo = sample_decal_texture(d.albedo_texture_index, duvc, duv_dx, duv_dy);
            }

            // The texture's alpha is the decal's shape mask, so it gates every
            // channel below (including emissive) rather than just albedo.
            let opa = tint.a * da * decal_albedo.a * depth_opacity(dl.z, d.depth_fade)
                * angle_opacity(d.transform, content_normal, d.facing) * screen_opacity(row, eye);
            if opa <= 0.0 { continue; }

            let wn = content_normal;
            let dc = vec4<f32>(decal_albedo.rgb * tint.rgb, opa);

            // Only a decal that carries a normal map may perturb the shading normal.
            // Without one there is nothing to say about the surface's orientation, so
            // the G-buffer normal is left exactly as the geometry pass wrote it.
            let has_normal_map = d.normal_texture_index != NO_TEXTURE;
            var fnrm = wn;
            if has_normal_map {
                let tn = sample_decal_texture(d.normal_texture_index, duvc, duv_dx, duv_dy).xyz * 2.0 - 1.0;
                // `facing`'s first bit re-anchors the perturbation to the surface the decal
                // landed on, rather than the decal's own projection frame.
                fnrm = select(
                    decal_tangent_to_world(d.transform, tn),
                    blend_nrm(wn, decal_tangent_to_world(d.transform, tn), 0.5),
                    (d.facing & 1u) != 0u,
                );
            }

            if d.decal_type == DT_AN || d.decal_type == DT_AL || d.decal_type == DT_AR {
                if d.blend_mode == BT || d.blend_mode == BA { ra = blend_over(ra, dc); }
                else if d.blend_mode == BADD { ra = blend_add(ra, dc); }
                else if d.blend_mode == BMUL { ra = blend_mul(ra, dc); }
                if has_normal_map {
                    rn = transpose(content_rotation) * blend_nrm(wn, fnrm, opa);
                    normal_painted = true;
                }
            }
            if d.decal_type == DT_NO && has_normal_map {
                rn = transpose(content_rotation) * blend_nrm(wn, fnrm, opa);
                normal_painted = true;
            }
            if d.decal_type == DT_EM || d.decal_type == DT_AL {
                // Weighted by the decal's own opacity.
                let de = vec4<f32>(tint.rgb, opa);
                re = select(blend_over(re, de), blend_add(re, de), d.blend_mode == BADD);
                emission_painted = true;
            }
            if (d.decal_type == DT_AL || d.decal_type == DT_AR) && (d.blend_mode == BT || d.blend_mode == BA) {
                // The decal's own roughness, scaled by its texture's green
                // channel. A decal that writes roughness is not metal there.
                var rough = d.roughness;
                if d.roughness_texture_index != NO_TEXTURE {
                    rough *= sample_decal_texture(d.roughness_texture_index, duvc, duv_dx, duv_dy).g;
                }
                // `All` also clears the occlusion under it.
                let occlusion = select(ro.r, mix(ro.r, 1.0, opa), d.decal_type == DT_AL);
                ro = vec4<f32>(occlusion, mix(ro.g, clamp(rough, 0.0, 1.0), opa), mix(ro.b, 0.0, opa), ro.a);
            }
        }
    }

    // Written whatever the pixel shows: `decal_apply.wgsl` copies every pixel of
    // the tile back, so one left out would get what an earlier frame left here.
    textureStore(temp_albedo, pxl, ra);
    textureStore(temp_normal, pxl, vec4<u32>(select(en.x, scene_pack_unit(rn), normal_painted), 0u, 0u, 0u));
    textureStore(temp_orm, pxl, ro);
    textureStore(temp_emissive, pxl, vec4<u32>(select(ee.x, scene_pack_radiance(re.rgb), emission_painted), 0u, 0u, 0u));
}
