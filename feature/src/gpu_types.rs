//! GPU decal types.

use bytemuck::{Pod, Zeroable};

/// GPU decal type discriminant.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecalType {
    AlbedoNormal = 0,
    NormalOnly = 1,
    Emissive = 2,
    All = 3,
    /// Colour (and normal, from a normal map) and roughness.
    AlbedoRoughness = 4,
}

/// GPU decal blend mode.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecalBlendMode {
    Translucent = 0,
    AlphaBlend = 1,
    Additive = 2,
    Multiply = 3,
}

/// Per-decal GPU data. 128 bytes.
///
/// # WGSL equivalent
/// ```wgsl
/// struct GpuDecal {
///     transform:          mat4x4<f32>,  // world-to-decal-space (affine, ortho projection)
///     color:              vec4<f32>,    // tint + opacity
///     albedo_texture_index: u32,        // bindless index, 0xFFFFFFFF = use color only
///     normal_texture_index: u32,
///     roughness_texture_index: u32,
///     roughness:          f32,          // what a decal that writes roughness writes
///     blend_mode:         u32,          // DecalBlendMode
///     decal_type:         u32,          // DecalType
///     fade_time:          f32,          // lifetime (0 = persistent)
///     fade_start_delay:   f32,          // seconds before fade begins
///     age:                f32,          // updated per frame on CPU or GPU
///     facing:             u32,          // normals and steepest surface ([`facing`])
///     depth_fade:         f32,          // share of the half depth it fades over (0 = none)
///     order_limit:        u32,          // order and screen size limit ([`order_limit`])
/// }
/// ```
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuDecal {
    /// World-to-decal-space transform (affine, ortho projection)
    pub transform: [f32; 16],
    /// Tint color (xyz) + opacity (w)
    pub color: [f32; 4],
    /// Bindless texture index for albedo (u32::MAX = use color only)
    pub albedo_texture_index: u32,
    /// Bindless texture index for normal map
    pub normal_texture_index: u32,
    /// Bindless texture index for roughness (u32::MAX = the value alone)
    pub roughness_texture_index: u32,
    /// The roughness a decal that writes it gives the surface, 0 to 1; a
    /// roughness texture's green channel scales it.
    pub roughness: f32,
    /// DecalBlendMode discriminant
    pub blend_mode: u32,
    /// DecalType discriminant
    pub decal_type: u32,
    /// Fade duration in seconds (0 = persistent)
    pub fade_time: f32,
    /// Seconds before fade begins
    pub fade_start_delay: f32,
    /// Age in seconds (updated per frame)
    pub age: f32,
    /// Whether its normals follow the surface's and the steepest surface it shows
    /// on, packed by [`facing`] (0: its own normals, on any surface)
    pub facing: u32,
    /// How much of the box's half depth the decal fades over toward its two end
    /// faces, 0 to 1 (0: opaque up to the faces)
    pub depth_fade: f32,
    /// Sort order and screen size limit, packed by [`order_limit`] (0: order 0,
    /// no limit)
    pub order_limit: u32,
}

/// [`GpuDecal::facing`]: `adapt` (its normal map's normals follow the surface it lies on) in
/// the lowest bit, and in the high 16 the cosine of `steepest`, the angle in degrees between
/// a surface and the image from which the surface shows nothing of it (fading over the 15
/// degrees before; 90 and more: every surface does).
pub fn facing(adapt: bool, steepest: f32) -> u32 {
    let cosine = steepest.clamp(0.0, 90.0).to_radians().cos();
    // 90 degrees is not quite 0 in 32 bits, and the limit is none.
    let cosine = if steepest >= 90.0 { 0.0 } else { cosine };
    u32::from(adapt) | ((cosine * f32::from(u16::MAX)).round() as u32) << 16
}

/// The orders a decal can have: further ones are held at the nearest.
pub const SORT_ORDERS: std::ops::RangeInclusive<i32> = -128..=127;

/// [`GpuDecal::order_limit`]: `order` (higher lies on top; held in
/// [`SORT_ORDERS`]) in the low 16 bits, and in the high 16 `fade_screen_size`,
/// the share of the view's height under which the decal is not drawn (0 to 1;
/// 0: no limit).
pub fn order_limit(order: i32, fade_screen_size: f32) -> u32 {
    let order = order.clamp(*SORT_ORDERS.start(), *SORT_ORDERS.end()) as u16;
    let size = (fade_screen_size.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16;
    u32::from(order) | u32::from(size) << 16
}
