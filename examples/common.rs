//! What the decals plugin's examples add to the shared example scene:
//! the atmosphere, its decal rows, and the preset with the plugin's features.
#![allow(dead_code)]

pub use example_scene::*;

use helio_pass_sky::host_rows::AtmosphereComponent;
use pulsar_scenedb::{Entity, World};
use std::sync::Arc;

/// [`example_scene::new_scene_db`] with the atmosphere's column.
pub fn new_scene_db_with_gpu_mirror(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
) -> pulsar_scenedb::SceneDb {
    new_scene_db_with_gpu_mirror_and(device, queue, |_| {})
}

/// [`new_scene_db_with_gpu_mirror`] plus extra column registrations made
/// before the mirror is attached (registration needs the store mutably).
pub fn new_scene_db_with_gpu_mirror_and(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    register_extra: impl FnOnce(&mut pulsar_scenedb::gpu::SceneGpuStore),
) -> pulsar_scenedb::SceneDb {
    new_scene_db(device, queue, |gpu_store| {
        AtmosphereComponent::register_gpu_columns_growable(gpu_store, 4, device);
        register_extra(gpu_store);
    })
}

/// Insert the scene's atmosphere: Earth's air, its Rayleigh scattering
/// tinted towards `tint` (each channel scaled by `tint` over its largest
/// channel). The sky is scene content too: the renderer only receives the
/// keyed SceneDB buffer, and the scene's first directional light is its sun;
/// without one the sky is black.
pub fn spawn_sky(world: &mut World, tint: [f32; 3]) -> Entity {
    let mut sky = AtmosphereComponent::from(helio_pass_sky::AtmosphereRow::earth());
    let peak = tint[0].max(tint[1]).max(tint[2]).max(f32::EPSILON);
    for (scattering, channel) in sky.rayleigh_scattering.iter_mut().zip(tint) {
        *scattering *= channel / peak;
    }
    let entity = world.spawn();
    world.insert(entity, sky);
    entity
}

/// Spawn a decal record. `DecalComponent` mirrors
/// `helio_pass_decal::GpuDecal` byte-for-byte, so any already-built `GpuDecal` value
/// (as constructed for the removed `Scene::insert_texture` bindless-table
/// path) can be spawned directly -- only per-decal *textures* (an
/// `albedo_texture_index` other than `u32::MAX`) have no SceneDB-authored
/// replacement yet, since no component owns a bindless texture table.
pub fn spawn_decal(world: &mut World, decal: helio_pass_decal::GpuDecal) -> Entity {
    let entity = world.spawn();
    world.insert(
        entity,
        DecalComponent::from(helio_pass_decal::DecalRow::from(decal)),
    );
    entity
}

/// Spawn the atmosphere shared by the indoor-cathedral demo family: a dim,
/// blue-tinted air. (Its
/// cloud layer went with the procedural sky pass; clouds will return as
/// part of the atmosphere.)
pub fn spawn_indoor_cathedral_sky(world: &mut World) -> Entity {
    spawn_sky(world, [0.05, 0.05, 0.1])
}

// ── The decals plugin ─────────────────────────────────────────────────────

/// The deferred preset with the plugin's features (Helio's presets do not
/// list them: the decals are a Pulsar plugin's).
pub fn preset() -> helio_presets::PresetGraph {
    helio_mesh_host::presets::with(
        helio_presets::Preset::Deferred,
        &helio_feature_api::FeatureSet::new()
            .with(helio_pass_decal::DecalFeature)
            // The lighting plugins' (Helio's presets list neither).
            .with(helio_pass_sky::SkyFeature)
            .with(helio_pass_gi::GiFeature),
    )
}

// The plugin's rows as standalone hosts author them (contract rows, as
// `helio_components` does for Helio's own kinds).
use pulsar_scenedb_derive::SceneStore;

/// Ties a component to its contract row: same size, every field at the same
/// offset, stored under the contract's key. Adds the conversions. (As
/// `helio_components::same_layout!`, for rows Helio no longer has.)
macro_rules! same_layout {
    ($component:ident, $row:path, $contract:path, $key:literal; $($field:ident),* $(,)?) => {
        const _: () = {
            assert!(::core::mem::size_of::<$component>() == ::core::mem::size_of::<$row>());
            assert!(::core::mem::align_of::<$component>() == ::core::mem::align_of::<$row>());
            $(
                assert!(
                    ::core::mem::offset_of!($component, $field)
                        == ::core::mem::offset_of!($row, $field)
                );
            )*
            $contract.assert_producer::<$component>($key);
        };

        impl ::core::convert::From<$row> for $component {
            fn from(row: $row) -> Self {
                ::bytemuck::cast(row)
            }
        }

        impl ::core::convert::From<$component> for $row {
            fn from(component: $component) -> Self {
                ::bytemuck::cast(component)
            }
        }

        impl $component {
            /// This component as its contract row.
            pub fn row(&self) -> $row {
                ::bytemuck::cast(*self)
            }
        }

        impl ::core::ops::Deref for $component {
            type Target = $row;
            fn deref(&self) -> &$row {
                ::bytemuck::cast_ref(self)
            }
        }

        impl ::core::ops::DerefMut for $component {
            fn deref_mut(&mut self) -> &mut $row {
                ::bytemuck::cast_mut(self)
            }
        }
    };
}

#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "decals")]
pub struct DecalComponent {
    #[gpu]
    pub transform: [f32; 16],
    #[gpu]
    pub color: [f32; 4],
    #[gpu]
    pub albedo_texture_index: u32,
    #[gpu]
    pub normal_texture_index: u32,
    #[gpu]
    pub roughness_texture_index: u32,
    #[gpu]
    pub roughness: f32,
    #[gpu]
    pub blend_mode: u32,
    #[gpu]
    pub decal_type: u32,
    #[gpu]
    pub fade_time: f32,
    #[gpu]
    pub fade_start_delay: f32,
    #[gpu]
    pub age: f32,
    #[gpu]
    pub facing: u32,
    #[gpu]
    pub depth_fade: f32,
    #[gpu]
    pub order_limit: u32,
}
same_layout!(DecalComponent, helio_pass_decal::DecalRow, helio_pass_decal::DECALS, "decals"; transform, color, albedo_texture_index, normal_texture_index, roughness_texture_index, roughness, blend_mode, decal_type, fade_time, fade_start_delay, age, facing, depth_fade, order_limit);

impl From<helio_pass_decal::GpuDecal> for DecalComponent {
    fn from(value: helio_pass_decal::GpuDecal) -> Self {
        helio_pass_decal::DecalRow::from(value).into()
    }
}

impl From<DecalComponent> for helio_pass_decal::GpuDecal {
    fn from(value: DecalComponent) -> Self {
        helio_pass_decal::DecalRow::from(value).into()
    }
}
