//!use helio_prelude
//!use decal_rows
//!use decal_sort
//!use decal_tiles
// Which decals reach each screen tile, for surfaces that take their decals while
// they are drawn (`decal_change.wgsl`). There is no depth yet, so a tile is the
// whole pyramid of the view behind it, and a pixel tests the boxes it is given.

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> globals: DecalGlobals;
@group(0) @binding(2) var<storage, read> decals: array<GpuDecal>;
// `decal_tiles.wgsl`.
@group(0) @binding(15) var<storage, read_write> tiles: array<u32>;
// Per sort key and block: the block's rows with that key, then where the next of
// them goes. Zero between sorts.
@group(0) @binding(16) var<storage, read_write> bins: array<atomic<u32>>;

const LANES: u32 = 64u;

var<workgroup> tile_mask: array<atomic<u32>, DECAL_MASK_WORDS>;
var<workgroup> tile_summary: array<atomic<u32>, 16>;

/// Whether decal `row`'s box may reach the pyramid inside `sides` (each with
/// the inside where it is positive): its nearest corner against each plane.
fn decal_in_view(row: u32, sides: array<vec4<f32>, 4>) -> bool {
    var planes = sides;
    // An empty row's transform has no box.
    if decals[row].color.a <= 0.0 { return false; }
    let m = decals[row].transform;
    // The box's half axes: the columns of the inverse of the matrix, whose
    // rows need not be at right angles.
    let r0 = vec3<f32>(m[0][0], m[1][0], m[2][0]);
    let r1 = vec3<f32>(m[0][1], m[1][1], m[2][1]);
    let r2 = vec3<f32>(m[0][2], m[1][2], m[2][2]);
    let volume = dot(r0, cross(r1, r2));
    if volume == 0.0 { return false; }
    let ax = cross(r1, r2) / volume;
    let ay = cross(r2, r0) / volume;
    let az = cross(r0, r1) / volume;
    let center = -(ax * m[3][0] + ay * m[3][1] + az * m[3][2]);
    for (var i = 0u; i < 4u; i = i + 1u) {
        let n = planes[i].xyz;
        let reach = abs(dot(n, ax)) + abs(dot(n, ay)) + abs(dot(n, az));
        // A margin for rounding.
        if dot(n, center) + planes[i].w < -1.001 * reach { return false; }
    }
    return true;
}

@compute @workgroup_size(64)
fn cs_bin(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) tile: vec3<u32>) {
    let count = min(globals.decal_count, MAX_ROWS);
    let screen = vec2<f32>(f32(globals.width), f32(globals.height));
    let across = (globals.width + DECAL_TILE - 1u) / DECAL_TILE;

    // The tile's edges, a pixel wider, as planes through the eye.
    let first = vec2<f32>(tile.xy * DECAL_TILE) - 1.0;
    let last = first + f32(DECAL_TILE) + 2.0;
    let lo = vec2<f32>(first.x / screen.x * 2.0 - 1.0, 1.0 - last.y / screen.y * 2.0);
    let hi = vec2<f32>(last.x / screen.x * 2.0 - 1.0, 1.0 - first.y / screen.y * 2.0);
    let rows = transpose(cameras[0].view_proj);
    let planes = array<vec4<f32>, 4>(
        rows[0] - rows[3] * lo.x, rows[3] * hi.x - rows[0],
        rows[1] - rows[3] * lo.y, rows[3] * hi.y - rows[1]);

    let base = sorted_base();
    for (var rank = lane; rank < count; rank = rank + LANES) {
        let row = tiles[base + rank];
        if decal_in_view(row, planes) && decal_screen_opacity(row, cameras[0].position_near.xyz) > 0.0 {
            atomicOr(&tile_mask[rank / 32u], 1u << (rank % 32u));
            atomicOr(&tile_summary[rank / 1024u], 1u << (rank / 32u % 32u));
        }
    }
    workgroupBarrier();

    let at = DECAL_TILES_HEADER + (tile.y * across + tile.x) * decal_tile_stride(count);
    let summary_words = decal_tile_summary_words(count);
    if lane < summary_words { tiles[at + lane] = atomicLoad(&tile_summary[lane]); }
    for (var word = lane; word < decal_tile_mask_words(count); word = word + LANES) {
        tiles[at + summary_words + word] = atomicLoad(&tile_mask[word]);
    }
    if lane == 0u && all(tile.xy == vec2<u32>(0u)) {
        tiles[0] = count;
        tiles[1] = across;
        tiles[2] = globals.width;
        tiles[3] = globals.height;
    }
}
