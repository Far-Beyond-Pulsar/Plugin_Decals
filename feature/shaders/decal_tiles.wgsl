// The decals of each screen tile in a frame that lights surfaces as it draws
// them (`//!use decal_tiles`): the layout of the buffer that `decal_bin.wgsl`
// writes and the surfaces' shaders (`decal_change.wgsl`) read.
//
//   header  DECAL_TILES_HEADER words: the rows in use (0: no decals, nothing
//           after it is read), the tiles in a row of the screen, the screen's
//           width and height in pixels
//   tiles   row by row, `decal_tile_stride` words each: a bit per word of the
//           mask that has any, then the mask, a bit per place in blend order
//   order   the last 16384 words (`MAX_ROWS` of `decal_sort.wgsl`): the
//           decals' rows in blend order

const DECAL_TILES_HEADER: u32 = 4u;
// `crate::bin::TILE`.
const DECAL_TILE: u32 = 32u;
const DECAL_ORDER_WORDS: u32 = 16384u;

fn decal_tile_mask_words(count: u32) -> u32 {
    return (count + 31u) / 32u;
}

fn decal_tile_summary_words(count: u32) -> u32 {
    return (decal_tile_mask_words(count) + 31u) / 32u;
}

fn decal_tile_stride(count: u32) -> u32 {
    return decal_tile_summary_words(count) + decal_tile_mask_words(count);
}
