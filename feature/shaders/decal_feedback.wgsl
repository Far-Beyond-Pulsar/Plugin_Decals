enable wgpu_binding_array;
//!use helio_prelude
//!use frame_surface
//!use texture_demand
//!use scene_texture_table
//!use decal_rows
//!use decal_paint
//!use decal_tiles
//!use decal_change
// Which mip of each decal texture the frame's surfaces read, where the surfaces'
// own shaders paint the decals (`decal_change.wgsl`): a shading program notes
// nothing (`texture_demand.wgsl`), so this looks at one pixel in a block of the
// finished depth, another one each frame, and paints it for the notes alone.

struct DecalFeedback { frame: u32, _pad0: u32, _pad1: u32, _pad2: u32 }

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> globals: DecalFeedback;
@group(0) @binding(2) var<storage, read> decals: array<GpuDecal>;
@group(0) @binding(3) var scene_depth: texture_depth_2d;
@group(0) @binding(4) var<storage, read> decal_tiles: array<u32>;
//!declare scene_texture_table(1, 0)
//!declare texture_demand(1, 0)

// `crate::feedback::BLOCK`.
const BLOCK: u32 = 4u;

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if decal_tiles[0] == 0u { return; }
    // Every pixel of a block within 16 frames.
    let turn = (globals.frame * 7u) % (BLOCK * BLOCK);
    let pixel = id.xy * BLOCK + vec2<u32>(turn % BLOCK, turn / BLOCK);
    let size = vec2<u32>(decal_tiles[2], decal_tiles[3]);
    if any(pixel >= size) { return; }
    let depth = textureLoad(scene_depth, vec2<i32>(pixel), 0);
    if helio_is_sky(depth) { return; }
    let at = vec2<f32>(pixel) + 0.5;
    let ndc = vec2<f32>(at.x / f32(size.x) * 2.0 - 1.0, 1.0 - at.y / f32(size.y) * 2.0);
    let world = cameras[0].view_proj_inv * vec4<f32>(ndc, depth, 1.0);
    // `var`: with a constant here naga folds `bare.normal` away when it sets the
    // pipeline's constants, and the emit that ended with it is no longer valid.
    var bare = DecalPaint(vec4<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), vec4<f32>(0.0), vec4<f32>(0.0), false, false);
    let place = decal_place(world.xyz / world.w, bare.normal);
    _ = decal_paint_tile(bare, place, at);
}
