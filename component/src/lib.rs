//! Decals (`pulsar.decals`): the component crate of the plugin that owns
//! decals.
//!
//! - The component ([`component`]): `DecalComponent`, an image or a tint
//!   projected onto the surfaces inside a box at its owner, and its script
//!   method `fade_by`.
//! - Its row ([`DecalSourceRow`]): the decal pass row SceneDB derives from
//!   the authored value, with the albedo image's texture store slot; the
//!   plugin's join builds its world-to-decal transform from the owner
//!   (`helio_pass_decal::scene_rows`).
//! - What the engine runs for them: the plugin's Helio feature
//!   ([`render_features`]: `helio_pass_decal::DecalFeature`, a G-buffer
//!   drawer), its scene rows ([`register_columns`], [`decal_rows`]) and how
//!   a decal takes in a loaded image ([`register_texture_binding`]).
//!
//! This crate registers nothing itself but its types' SceneDB attachments
//! (GPU mirror and clear, handle ledger, script methods): the plugin's root
//! crate (`decals_plugin`) submits the component class and every
//! registration above, in one place.

pub mod component;

pub use component::*;

use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore};
use pulsar_scenedb_derive::SceneStore;

/// Where the decals' source rows live.
pub const DECAL_SOURCES_BUFFER: &str = "decal_sources";

/// A decal: its box's local size (`xyz`, full extent before the owner's
/// scale), then the decal pass row with a zero transform, which the join
/// replaces with the world-to-decal transform of the owner-placed box. A
/// disabled decal has a zero size, which the join skips.
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "decal_sources")]
pub struct DecalSourceRow {
    #[gpu]
    pub size: [f32; 4],
    /// The pass row's transform: zero here, the join's to write.
    #[gpu]
    pub transform: [f32; 16],
    /// The rest of the pass row: colour and opacity, texture slots, blend,
    /// type, fade, age and normal adaptation.
    #[gpu]
    pub params: [f32; 16],
}

impl DecalSourceRow {
    /// The row of `decal` with its albedo texture at `albedo_slot`
    /// (`u32::MAX`: none).
    pub fn of(decal: &DecalComponent, albedo_slot: u32) -> Self {
        if !decal.enabled {
            return bytemuck::Zeroable::zeroed();
        }
        let size = [decal.size[0], decal.size[1], decal.size[2], 0.0];
        bytemuck::pod_read_unaligned(
            &[
                bytemuck::bytes_of(&size),
                bytemuck::bytes_of(&decal.to_row(albedo_slot)),
            ]
            .concat(),
        )
    }
}

// A decal's image is registered in the scene's texture store as its row is
// derived, so the row carries its bindless slot. The world loaded the image
// (a texture asset) and bound it into the decal; nothing reads the file here.
fn decal_dispatch(mirror: &GpuMirrorHandle, row: u32, data: *const (), is_new_insert: bool) {
    // SAFETY: SceneDB reaches this only through `DecalComponent`'s own
    // `ComponentId`, with a pointer to a live value.
    let decal = unsafe { &*(data as *const DecalComponent) };
    let albedo_slot = helio_component::texture_assets::texture_slot(
        &decal.albedo_image,
        &decal.albedo_texture,
        decal.texture_options(),
        mirror,
        "decal",
    );
    pulsar_scenedb::gpu::write_derived_row(
        mirror,
        row,
        &DecalSourceRow::of(decal, albedo_slot),
        is_new_insert,
    );
}

fn decal_clear(mirror: &GpuMirrorHandle, row: u32) {
    pulsar_scenedb::gpu::clear_derived_row::<DecalSourceRow>(mirror, row);
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuMirrorRegistration {
        component_id: pulsar_scenedb::component_id::<DecalComponent>,
        dispatch: decal_dispatch,
    }
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::gpu::GpuClearRegistration {
        component_id: pulsar_scenedb::component_id::<DecalComponent>,
        clear: decal_clear,
    }
}

/// Registers how a decal takes in a loaded image (its albedo texture).
pub fn register_texture_binding() {
    pulsar_scenedb::register_binding::<DecalComponent>(
        helio_component::texture_assets::TEXTURE_ASSET_KIND,
        bind_decal_texture,
    );
}

/// Registers the decals' source-row columns.
pub fn register_columns(store: &mut SceneGpuStore, device: &std::sync::Arc<wgpu::Device>) {
    DecalSourceRow::register_gpu_columns_growable(store, 64, device);
}

/// The decals' scene rows: the plugin's join from source rows to the decal
/// pass's rows, placed in their owners' boxes.
pub fn decal_rows(
    device: &wgpu::Device,
    keys: helio_scene_join::RowJoinKeys,
) -> helio_scene_join::RowJoin {
    helio_pass_decal::scene_rows::scene_rows(
        device,
        keys,
        helio_scene_join::BufferKey::of(DECAL_SOURCES_BUFFER),
    )
}

/// The decal limit setting, for the plugin root to register and apply.
pub use helio_pass_decal::{decal_limit, DECAL_SETTINGS};

/// The decals' feature: the decal drawer after the G-buffer's.
pub fn render_features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new().with(helio_pass_decal::DecalFeature)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_source_row_is_its_size_and_the_pass_row() {
        assert_eq!(std::mem::size_of::<DecalSourceRow>(), 36 * 4);
        assert_eq!(
            std::mem::size_of::<DecalSourceRow>() as u64,
            helio_pass_decal::scene_rows::DECAL_SOURCE_ROW_BYTES
        );
        assert_eq!(std::mem::size_of::<helio_pass_decal::DecalRow>(), 32 * 4);
    }

    #[test]
    fn a_disabled_decal_derives_an_inert_row() {
        let mut decal = DecalComponent::default();
        assert_eq!(
            DecalSourceRow::of(&decal, u32::MAX).size,
            [1.0, 1.0, 1.0, 0.0]
        );
        decal.enabled = false;
        let row = DecalSourceRow::of(&decal, u32::MAX);
        assert!(bytemuck::bytes_of(&row).iter().all(|byte| *byte == 0));
    }
}
