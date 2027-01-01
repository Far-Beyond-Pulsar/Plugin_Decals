// The kernels that sort the decals' rows into blend order (`//!use decal_sort`,
// with `//!use decal_rows`). The reader binds `globals: DecalGlobals`,
// `decals`, `tiles` (whose last `MAX_ROWS` words the order goes into) and
// `bins`.

struct DecalGlobals { decal_count: u32, frame: u32, width: u32, height: u32 }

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

