//! A surface lit while it is drawn shows the decals the G-buffer would have:
//! the same scene through Deferred and Forward gives the same picture, within
//! what the G-buffer's packing rounds, and the forward frame has no G-buffer
//! for it. A device that cannot hand a surface's shader the decals takes the
//! G-buffer's way as before.
//!
//! `FORWARD_PICTURES=<dir>` keeps the pictures there, as PPM.

use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};
use helio::{required_wgpu_limits, Camera, RendererBuilder, RendererConfig};
use helio_feature_api::FeatureSet;
use helio_light_host::LightComponent;
use helio_mats::host_rows::MaterialComponent;
use helio_mats::BINDLESS_MATERIAL_FEATURES;
use helio_mesh_api::{INSTANCE_FLAG_CASTS_SHADOW, INSTANCE_FLAG_NO_DECALS};
use helio_mesh_host::{presets, MeshComponent, StaticObjectComponent};
use helio_pass_decal::{order_limit, DecalBlendMode, DecalFeature, DecalType, GpuDecal};
use helio_presets::{AoQuality, AoSettings, Preset};
use pulsar_scenedb_derive::SceneStore;

const SIZE: [u32; 2] = [320, 180];
/// Frames before the picture is read, once no pipeline compiles any more: the
/// shadow maps have their final size.
const FRAMES: u32 = 40;

/// A decal pass row as a SceneDB component, as the plugin's join writes it.
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "decals")]
struct DecalRowComponent {
    #[gpu]
    transform: [f32; 16],
    #[gpu]
    color: [f32; 4],
    #[gpu]
    textures: [u32; 4],
    #[gpu]
    blend_type_fade: [u32; 4],
    #[gpu]
    age_adapt_pad: [u32; 4],
}

const _: () = assert!(
    std::mem::size_of::<DecalRowComponent>() == std::mem::size_of::<helio_pass_decal::DecalRow>()
);

/// A box of half extent 1.
fn solid() -> (Vec<helio_mesh_api::PackedVertex>, Vec<u32>) {
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    let mut face = |n: Vec3, u: Vec3, v: Vec3| {
        let base = vertices.len() as u32;
        for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            vertices.push(helio_mesh_api::PackedVertex::from_components(
                (n + u * a + v * b).to_array(),
                n.to_array(),
                [(a + 1.0) * 0.5, (b + 1.0) * 0.5],
                u.to_array(),
                1.0,
            ));
        }
        indices.extend([0, 1, 2, 0, 2, 3].map(|corner: u32| base + corner));
    };
    for (n, u) in [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X)] {
        face(n, u, n.cross(u));
        face(-n, n.cross(u), u);
    }
    (vertices, indices)
}

fn populate(world: &mut pulsar_scenedb::World, decals: bool) {
    let mesh = world.spawn();
    let (vertices, indices) = solid();
    world.insert(mesh, MeshComponent { vertices, indices });
    let store = world.gpu_mirror().cloned().unwrap();
    let vertices = MeshComponent::vertices_gpu_handle(store.store(), mesh.index()).unwrap();
    let indices = MeshComponent::indices_gpu_handle(store.store(), mesh.index()).unwrap();
    // The ground, a box that takes the decals and one that takes none.
    for (half, turn, centre, color, flags) in [
        ([20.0, 0.5, 20.0], 0.0, [0.0, -0.5, 0.0], [0.5, 0.5, 0.5], 0),
        ([0.8, 1.0, 0.8], 0.4, [-1.5, 1.0, 0.0], [0.2, 0.3, 0.8], 0),
        (
            [0.8, 1.0, 0.8],
            0.2,
            [1.8, 1.0, 0.0],
            [0.8, 0.7, 0.2],
            INSTANCE_FLAG_NO_DECALS,
        ),
    ] {
        let (half, centre) = (Vec3::from(half), Vec3::from(centre));
        let [r, g, b] = color;
        let material = helio_mats::MaterialRow::new([r, g, b, 1.0], 0.7, 0.0, [0.0; 3], 0.0);
        let class = material.material_class;
        let material_entity = world.spawn();
        world.insert(material_entity, MaterialComponent::from(material));
        let row = helio_mesh_api::StaticObjectRow::new(
            mesh.index(),
            mesh.generation().wrapping_add(1),
            material_entity.index(),
            material_entity.generation().wrapping_add(1),
            Mat4::from_scale_rotation_translation(half, Quat::from_rotation_y(turn), centre),
            [centre.x, centre.y, centre.z, half.length()],
            indices.count,
            indices.offset,
            vertices.offset as i32,
            class,
            0,
            INSTANCE_FLAG_CASTS_SHADOW | flags,
        );
        let entity = world.spawn();
        world.insert(entity, StaticObjectComponent::from(row));
    }

    let sun = Vec3::new(0.5, -0.8, -0.35).normalize();
    for light in [
        helio_light_api::GpuLight {
            direction_outer: [sun.x, sun.y, sun.z, 0.0],
            color_intensity: [1.0, 0.95, 0.9, 3.0],
            shadow_index: 0,
            light_type: helio_light_api::LightType::Directional as u32,
            ..Default::default()
        },
        // Lights the sides that face the camera.
        helio_light_api::GpuLight {
            position_range: [0.0, 2.5, 5.0, 14.0],
            color_intensity: [1.0, 0.9, 0.8, 30.0],
            shadow_index: 0,
            light_type: helio_light_api::LightType::Point as u32,
            ..Default::default()
        },
    ] {
        let entity = world.spawn();
        world.insert(
            entity,
            LightComponent::from(helio_light_api::LightRow::from(light)),
        );
    }

    if !decals {
        return;
    }
    let down = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
    let mut decal = |place: Mat4, color: [f32; 4], kind, blend, order| {
        let row = GpuDecal {
            transform: place.inverse().to_cols_array(),
            color,
            albedo_texture_index: u32::MAX,
            normal_texture_index: u32::MAX,
            roughness_texture_index: u32::MAX,
            roughness: 0.2,
            blend_mode: blend as u32,
            decal_type: kind as u32,
            depth_fade: 0.3,
            order_limit: order_limit(order, 0.0),
            ..bytemuck::Zeroable::zeroed()
        };
        let entity = world.spawn();
        world.insert(entity, bytemuck::cast::<_, DecalRowComponent>(row));
    };
    let at = |half: [f32; 3], turn, centre: [f32; 3]| {
        Mat4::from_scale_rotation_translation(half.into(), turn, centre.into())
    };
    // Over the ground and both boxes, half through, with roughness.
    decal(
        at([3.0, 1.0, 2.5], down, [0.0, 0.5, 0.3]),
        [0.9, 0.1, 0.1, 0.6],
        DecalType::AlbedoRoughness,
        DecalBlendMode::Translucent,
        0,
    );
    // Green over blue by their order, though blue is the later row.
    decal(
        at([0.6, 0.6, 1.0], down, [0.2, 0.0, 1.5]),
        [0.1, 0.8, 0.2, 0.9],
        DecalType::AlbedoNormal,
        DecalBlendMode::AlphaBlend,
        5,
    );
    decal(
        at([1.0, 1.0, 1.0], down, [0.4, 0.0, 1.9]),
        [0.1, 0.1, 0.9, 0.9],
        DecalType::AlbedoNormal,
        DecalBlendMode::AlphaBlend,
        3,
    );
    // A glow on the box's side, and one that darkens the ground.
    decal(
        at(
            [0.4, 0.4, 0.6],
            Quat::from_rotation_y(0.4),
            [-1.2, 1.2, 0.8],
        ),
        [0.2, 0.9, 1.0, 0.8],
        DecalType::Emissive,
        DecalBlendMode::Additive,
        0,
    );
    decal(
        at([0.7, 0.7, 0.5], down, [-3.0, 0.0, 1.5]),
        [0.3, 0.3, 0.3, 1.0],
        DecalType::AlbedoNormal,
        DecalBlendMode::Multiply,
        0,
    );
}

fn scene(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    decals: bool,
) -> pulsar_scenedb::SceneDb {
    let mut scene = pulsar_scenedb::SceneDb::new();
    let ctx = pulsar_scenedb::gpu::EngineGpuContext::new(device.clone(), queue.clone());
    let store = pulsar_scenedb::gpu::SceneGpuStore::new(
        &ctx,
        pulsar_scenedb::gpu::SceneGpuConfig {
            classes: Vec::new(),
            tombstone_headroom: 0,
            max_cells_metadata: 0,
        },
    );
    MeshComponent::register_gpu_columns_growable(&store, 64, device);
    MaterialComponent::register_gpu_columns_growable(&store, 64, device);
    StaticObjectComponent::register_gpu_columns_growable(&store, 64, device);
    LightComponent::register_gpu_columns_growable(&store, helio_light_api::MAX_LIGHTS, device);
    DecalRowComponent::register_gpu_columns_growable(&store, 64, device);
    scene
        .world
        .attach_gpu_mirror(pulsar_scenedb::gpu::GpuMirrorHandle::new(
            Arc::new(store),
            queue.clone(),
        ));
    populate(&mut scene.world, decals);
    scene.world.flush_gpu_mirror(queue);
    scene
}

/// The last of [`FRAMES`] frames of `preset` on a device with `features`: RGBA
/// bytes, row by row, and the passes of the frame.
async fn picture(
    adapter: &wgpu::Adapter,
    features: wgpu::Features,
    preset: Preset,
    decals: bool,
) -> (Vec<u8>, Vec<&'static str>) {
    let mut limits = required_wgpu_limits(adapter.limits());
    // A device without texture handles binds one texture a table slot, and
    // every real one binds few (GL and baseline WebGPU: 16). Left at this
    // adapter's count, the table is hundreds of bindings, which DirectX takes
    // most of an hour to compile and then loses the device over.
    if !features.contains(BINDLESS_MATERIAL_FEATURES) {
        limits.max_sampled_textures_per_shader_stage =
            limits.max_sampled_textures_per_shader_stage.min(48);
    }
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            required_limits: limits,
            experimental_features: helio::required_experimental_features(features),
            ..Default::default()
        })
        .await
        .expect("device");
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let scene = scene(&device, &queue, decals);
    let [width, height] = SIZE;
    let config = RendererConfig::new(width, height, wgpu::TextureFormat::Rgba8Unorm)
        .with_ssr(false)
        .with_planar_reflections(false)
        .with_feature(AoSettings {
            quality: AoQuality::Off,
            ..AoSettings::default()
        })
        .with_feature(helio_light_api::ShadowSettings {
            contact_distance: 0.0,
            // Deferred reads the same maps with an edge one texel wide.
            forward_sun_edge_texels: 0.5,
            ..Default::default()
        });
    let extra = FeatureSet::new().with(DecalFeature);
    let mut renderer = RendererBuilder::new(
        config.clone(),
        scene.world.gpu_mirror().cloned().expect("mirror"),
    )
    .with_pass_build_context(Box::new(move |ctx| {
        presets::with(preset, &extra).build(ctx)
    }))
    .with_external_device()
    .build(
        Arc::clone(&device),
        Arc::clone(&queue),
        width,
        height,
        config.surface_format,
    );
    renderer.set_jitter_enabled(false);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: config.surface_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&Default::default());
    let camera = Camera::perspective_look_at(
        Vec3::new(0.0, 3.0, 8.0),
        Vec3::new(0.2, 0.9, 0.0),
        Vec3::Y,
        0.9,
        width as f32 / height as f32,
        0.1,
        200.0,
    );
    let mut settled = 0;
    while settled < FRAMES {
        renderer.render(&camera, &view).expect("frame");
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        // The material variants compile off the frame.
        settled = if helio_core::compile::in_flight() == 0 {
            settled + 1
        } else {
            0
        };
    }
    if let Some(error) = errors.pop().await {
        panic!("{preset:?}: {error}");
    }
    if let helio::PipelineStatus::Invalid {
        reason, details, ..
    } = renderer.pipeline_status()
    {
        panic!("{preset:?}: {reason}: {}", details.join("\n"));
    }

    let row = width * 4;
    let stride = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride * height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = staging.slice(..).get_mapped_range().expect("range");
    let rows = mapped.chunks(stride as usize);
    let bytes: Vec<u8> = rows
        .flat_map(|line| &line[..row as usize])
        .copied()
        .collect();
    // A pipeline that did not build draws black, like any other.
    let lit = bytes.chunks(4).filter(|p| p[..3].iter().any(|&c| c > 16));
    assert!(lit.count() * 8 > bytes.len(), "{preset:?} drew nothing");
    (bytes, renderer.graph_members())
}

fn keep(name: &str, picture: &[u8]) {
    let Some(folder) = std::env::var_os("FORWARD_PICTURES") else {
        return;
    };
    let mut ppm = format!("P6 {} {} 255\n", SIZE[0], SIZE[1]).into_bytes();
    ppm.extend(picture.chunks(4).flat_map(|pixel| &pixel[..3]));
    std::fs::write(std::path::Path::new(&folder).join(name), ppm).expect("picture");
}

fn mean_difference(a: &[u8], b: &[u8]) -> f64 {
    let off = a.iter().zip(b).map(|(a, b)| f64::from(a.abs_diff(*b)));
    off.sum::<f64>() / a.len() as f64
}

/// The two pictures differ by rounding.
fn assert_alike(a: &[u8], b: &[u8]) {
    let off: Vec<u8> = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).collect();
    let mean = mean_difference(a, b);
    let far = off.chunks(4).filter(|p| p.iter().any(|d| *d > 8)).count();
    let share = far as f64 / (off.len() / 4) as f64;
    eprintln!("mean difference {mean:.3} of 255, {share:.4} of the pixels off by over 8");
    assert!(
        mean < 0.25 && share < 0.002,
        "mean {mean:.3}, share {share:.4}"
    );
}

/// The adapter and the least features the tests draw with.
async fn adapter(test: &str) -> Option<(wgpu::Adapter, wgpu::Features)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let Ok(adapter) = instance.request_adapter(&Default::default()).await else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: {test}");
        return None;
    };
    let needed = wgpu::Features::INDIRECT_FIRST_INSTANCE | BINDLESS_MATERIAL_FEATURES;
    if !adapter.features().contains(needed) {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_BINDLESS_TIER: {test}");
        return None;
    }
    Some((adapter, needed))
}

#[test]
fn a_forward_frame_shows_the_decals_without_a_gbuffer() {
    pollster::block_on(async {
        let Some((adapter, needed)) = adapter("decals on forward surfaces").await else {
            return;
        };
        let (deferred, passes) = picture(&adapter, needed, Preset::DeferredFxaa, true).await;
        assert!(passes.contains(&"DecalApply"), "{passes:?}");
        assert!(!passes.contains(&"DecalBin"), "{passes:?}");
        let (forward, passes) = picture(&adapter, needed, Preset::Forward, true).await;
        keep("deferred_decals.ppm", &deferred);
        keep("forward_decals.ppm", &forward);
        for own in ["DecalBin", "ForwardLit", "DecalFeedback"] {
            assert!(passes.contains(&own), "{own}: {passes:?}");
        }
        for of_the_gbuffer in ["GBufferClear", "GBuffer", "DecalApply", "ForwardResolve"] {
            assert!(!passes.contains(&of_the_gbuffer), "{passes:?}");
        }
        assert_alike(&deferred, &forward);

        let (bare, passes) = picture(&adapter, needed, Preset::Forward, false).await;
        assert!(!passes.contains(&"DecalBin"), "{passes:?}");
        let changed = mean_difference(&forward, &bare);
        assert!(changed > 2.0, "the decals change {changed:.3} of 255");
    });
}

/// Without a texture table by handle the surfaces' shaders take no decals:
/// they are painted into the G-buffer, and still seen.
#[test]
fn a_device_without_texture_handles_paints_them_in_the_gbuffer() {
    pollster::block_on(async {
        let Some((adapter, needed)) = adapter("decals without texture handles").await else {
            return;
        };
        let least = needed - BINDLESS_MATERIAL_FEATURES;
        let (forward, passes) = picture(&adapter, least, Preset::Forward, true).await;
        assert!(!passes.contains(&"DecalBin"), "{passes:?}");
        for of_the_gbuffer in ["GBuffer", "DecalApply", "ForwardResolve"] {
            assert!(passes.contains(&of_the_gbuffer), "{passes:?}");
        }
        let (bare, _) = picture(&adapter, least, Preset::Forward, false).await;
        let changed = mean_difference(&forward, &bare);
        assert!(changed > 2.0, "the decals change {changed:.3} of 255");
    });
}
