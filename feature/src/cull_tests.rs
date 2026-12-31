//! The production kernels on a GPU over a synthetic G-buffer: every pixel
//! against a CPU loop over every decal, and what no decal paints left as it
//! was. Skips without an adapter.

use glam::{Mat4, Quat, Vec3};
use helio_frame_api::gbuffer;
use wgpu::util::DeviceExt;

use super::{bind_buf, bind_tex, build_texture_bind_group, DecalPass, TILE};
use crate::{DecalGlobals, GpuDecal, MAX_DECAL_LIMIT};

// Three tiles by two, the last of each partial.
const WIDTH: u32 = 44;
const HEIGHT: u32 = 24;
const BASE: [f32; 3] = [0.2, 0.2, 0.2];

/// The depth at a column: a near and a far surface (so some tiles span both),
/// and a strip of sky.
fn depth(x: u32) -> f32 {
    match x {
        0..=19 => 0.5,
        20..=22 => 0.0,
        _ => 0.9,
    }
}

/// The position pixel (`x`, `y`) shows: with an identity inverse
/// view-projection, its NDC and depth.
fn position(x: u32, y: u32) -> Vec3 {
    Vec3::new(
        (x as f32 + 0.5) / WIDTH as f32 * 2.0 - 1.0,
        1.0 - (y as f32 + 0.5) / HEIGHT as f32 * 2.0,
        depth(x),
    )
}

fn decal(center: Vec3, half: Vec3, turn: f32, color: [f32; 4]) -> GpuDecal {
    let to_world = Mat4::from_scale_rotation_translation(half, Quat::from_rotation_z(turn), center);
    GpuDecal {
        transform: to_world.inverse().to_cols_array(),
        color,
        albedo_texture_index: u32::MAX,
        normal_texture_index: u32::MAX,
        roughness_texture_index: u32::MAX,
        roughness: 0.5,
        ..bytemuck::Zeroable::zeroed()
    }
}

/// `rows` rows: small turned boxes scattered over both surfaces with empty and
/// transparent rows between them, translucent so their order shows, and one
/// in the very last row.
fn scatter(rows: u32) -> Vec<GpuDecal> {
    let mut state = 0x2545_f491_u32;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / (1 << 24) as f32
    };
    let mut decals: Vec<GpuDecal> = (0..rows)
        .map(|row| {
            let center = Vec3::new(
                random() * 2.0 - 1.0,
                random() * 2.0 - 1.0,
                if random() < 0.5 { 0.5 } else { 0.9 },
            );
            let half = Vec3::new(0.03 + random() * 0.2, 0.03 + random() * 0.2, 0.05);
            let color = [random(), random(), random(), 0.35];
            let turn = random() * std::f32::consts::TAU;
            match row % 7 {
                0 => bytemuck::Zeroable::zeroed(),
                1 => decal(center, half, turn, [color[0], color[1], color[2], 0.0]),
                _ => decal(center, half, turn, color),
            }
        })
        .collect();
    *decals.last_mut().unwrap() = decal(
        position(30, 10),
        Vec3::new(0.15, 0.2, 0.05),
        0.4,
        [1.0, 0.0, 0.0, 0.8],
    );
    decals
}

/// The albedo every decal leaves at a pixel, blended by sort order and then
/// row, and how close the pixel came to a decal's edge (rounding decides there).
fn expected(decals: &[GpuDecal], x: u32, y: u32) -> ([f32; 3], f32) {
    let mut albedo = BASE;
    let mut margin = f32::MAX;
    let mut ordered: Vec<&GpuDecal> = decals.iter().filter(|d| d.color[3] > 0.0).collect();
    // Stable: equal orders keep row order.
    ordered.sort_by_key(|d| d.order_limit as u16 as i16);
    for d in ordered {
        let local = Mat4::from_cols_array(&d.transform).transform_point3(position(x, y));
        let outside = local.abs().max_element() - 1.0;
        margin = margin.min(outside.abs());
        if outside <= 0.0 {
            for (channel, tint) in albedo.iter_mut().zip(d.color) {
                *channel += (tint - *channel) * d.color[3];
            }
        }
    }
    (albedo, margin)
}

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: adapter.features() & helio_mats::BINDLESS_MATERIAL_FEATURES,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()
}

/// What the decals sample: white, unless a test says otherwise.
const PLAIN: &[&[u8]] = &[&[255; 4]];

/// The G-buffer's albedo after both kernels ran with `decals` in the rows.
fn collect(device: &wgpu::Device, queue: &wgpu::Queue, decals: &[GpuDecal]) -> Vec<[u8; 4]> {
    collect_from(device, queue, decals, |_| 0, PLAIN)
}

/// [`collect`] over surfaces whose specular texel is `specular` of the column,
/// with the square texture of `levels` (RGBA8, the largest first) in every slot.
fn collect_from(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    decals: &[GpuDecal],
    specular: impl Fn(u32) -> u32,
    levels: &[&[u8]],
) -> Vec<[u8; 4]> {
    collect_seen(device, queue, decals, specular, levels, None)
}

/// [`collect_from`] through a perspective view: its eye and the vertical scale
/// of its projection. Positions stay what [`position`] says.
fn collect_seen(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    decals: &[GpuDecal],
    specular: impl Fn(u32) -> u32,
    levels: &[&[u8]],
    seen: Option<(Vec3, f32)>,
) -> Vec<[u8; 4]> {
    run(device, queue, decals, specular, levels, false, seen)
}

/// [`collect_from`], reading back the G-buffer's surface values (occlusion,
/// roughness, metallic) instead of its albedo where `surface_values`, seen
/// through `seen` where it is given ([`collect_seen`]).
fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    decals: &[GpuDecal],
    specular: impl Fn(u32) -> u32,
    levels: &[&[u8]],
    surface_values: bool,
    seen: Option<(Vec3, f32)>,
) -> Vec<[u8; 4]> {
    let camera = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 2 * std::mem::size_of::<helio_core::GpuCameraUniforms>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut view: helio_core::GpuCameraUniforms = bytemuck::Zeroable::zeroed();
    view.inv_view_proj = Mat4::IDENTITY.to_cols_array();
    if let Some((eye, scale)) = seen {
        view.position_near = [eye.x, eye.y, eye.z, 0.1];
        view.proj[5] = scale;
    }
    queue.write_buffer(&camera, 0, bytemuck::bytes_of(&view));

    let pass = DecalPass::new(device, queue, &camera, WIDTH, HEIGHT);
    queue.write_buffer(
        &pass.globals_buf,
        0,
        bytemuck::bytes_of(&DecalGlobals {
            decal_count: decals.len() as u32,
            frame: 0,
            _pad0: 0,
            _pad1: 0,
        }),
    );
    let rows = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(decals),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let texture = |format, usage, bytes: &[u8]| {
        let descriptor = wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        };
        device.create_texture_with_data(
            queue,
            &descriptor,
            wgpu::util::TextureDataOrder::LayerMajor,
            bytes,
        )
    };
    let pixels = (WIDTH * HEIGHT) as usize;
    let sampled = wgpu::TextureUsages::TEXTURE_BINDING;
    let depths: Vec<f32> = (0..HEIGHT).flat_map(|_| (0..WIDTH).map(depth)).collect();
    let depths = texture(
        wgpu::TextureFormat::R32Float,
        sampled,
        bytemuck::cast_slice(&depths),
    );
    // The G-buffer is read by the first kernel and written by the second.
    let storage = wgpu::TextureUsages::STORAGE_BINDING;
    let base: Vec<u8> = [51, 51, 51, 255].repeat(pixels);
    let albedo = texture(
        wgpu::TextureFormat::Rgba8Unorm,
        sampled | storage | wgpu::TextureUsages::COPY_SRC,
        &base,
    );
    let normal = texture(
        gbuffer::NORMAL_FORMAT,
        sampled | storage,
        &vec![0; pixels * 4],
    );
    let orm = texture(
        wgpu::TextureFormat::Rgba8Unorm,
        sampled | storage | wgpu::TextureUsages::COPY_SRC,
        &vec![0; pixels * 4],
    );
    let emissive = texture(
        gbuffer::EMISSIVE_FORMAT,
        sampled | storage,
        &vec![0; pixels * 4],
    );
    let surface = texture(
        wgpu::TextureFormat::Rg16Float,
        sampled,
        &vec![0; pixels * 4],
    );
    let specular: Vec<u32> = (0..HEIGHT)
        .flat_map(|_| (0..WIDTH).map(&specular))
        .collect();
    let specular = texture(
        gbuffer::SPECULAR_FORMAT,
        sampled,
        bytemuck::cast_slice(&specular),
    );
    // The temporaries hold what an earlier frame left there.
    let stale = [
        gbuffer::ALBEDO_FORMAT,
        gbuffer::NORMAL_FORMAT,
        gbuffer::ORM_FORMAT,
        gbuffer::EMISSIVE_FORMAT,
    ]
    .map(|format| texture(format, sampled | storage, &vec![0; pixels * 4]));
    let inputs = [
        &depths, &albedo, &normal, &orm, &emissive, &surface, &specular,
    ]
    .map(|t| t.create_view(&Default::default()));
    let output_views = stale.each_ref().map(|t| t.create_view(&Default::default()));
    let tiles = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: super::tiles_bytes(WIDTH, HEIGHT),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pass.bgl_collect,
        entries: &[
            bind_buf(0, &camera),
            bind_buf(1, &pass.globals_buf),
            bind_buf(2, &rows),
            bind_tex(3, &inputs[0]),
            bind_tex(4, &inputs[1]),
            bind_tex(5, &inputs[2]),
            bind_tex(6, &inputs[3]),
            bind_tex(7, &inputs[4]),
            bind_tex(8, &output_views[0]),
            bind_tex(9, &output_views[1]),
            bind_tex(10, &output_views[2]),
            bind_tex(11, &output_views[3]),
            bind_tex(12, &inputs[5]),
            bind_buf(13, &pass.no_remaps),
            bind_tex(14, &inputs[6]),
            bind_buf(15, &tiles),
        ],
    });
    let sort = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pass.bgl_sort,
        entries: &[
            bind_buf(1, &pass.globals_buf),
            bind_buf(2, &rows),
            bind_buf(15, &tiles),
            bind_buf(16, &pass.sort_bins),
        ],
    });
    let apply = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pass.bgl_apply,
        entries: &[
            bind_buf(0, &tiles),
            bind_tex(3, &output_views[0]),
            bind_tex(4, &output_views[1]),
            bind_tex(5, &output_views[2]),
            bind_tex(6, &output_views[3]),
            bind_tex(7, &inputs[1]),
            bind_tex(8, &inputs[2]),
            bind_tex(9, &inputs[3]),
            bind_tex(10, &inputs[4]),
        ],
    });
    let side = 1u32 << (levels.len() - 1);
    let image = device
        .create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: sampled,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &levels.concat(),
        )
        .create_view(&Default::default());
    let sampler = device.create_sampler(&Default::default());
    let demand = helio_mats::create_demand_buffer(device, pass.material_binding.max_textures);
    let feedback = helio_mats::create_feedback_buffer(device);
    let table = vec![&image; pass.material_binding.max_textures];
    let identity = helio_mats::create_identity_entries(device, pass.material_binding.max_textures);
    let graph_textures = helio_mats::create_empty_graph_textures(device);
    let textures = build_texture_bind_group(
        device,
        &pass.bgl_textures,
        &helio_mats::MaterialTextureBindings {
            material_textures: &rows,
            texture_views: &table,
            sampler: &sampler,
            entries: &identity,
            graph_textures: &graph_textures,
            demand: &demand,
            feedback: &feedback,
            feedback_origin: [0, 0],
            version: 0,
        },
        pass.material_binding,
    );

    let stride = (WIDTH * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride * HEIGHT),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut compute =
            helio_core::ComputeCmds::from_wgpu(encoder.begin_compute_pass(&Default::default()));
        // Twice, as frame after frame: a sort leaves its counters ready for the next.
        for _ in 0..2 {
            pass.sort_rows(&mut compute, &sort, decals.len() as u32);
        }
        compute.set_pipeline(&pass.collect_pipeline);
        compute.set_bind_group(0, &bind_group, &[]);
        compute.set_bind_group(1, &textures, &[]);
        compute.dispatch_workgroups(WIDTH.div_ceil(TILE), HEIGHT.div_ceil(TILE), 1);
        compute.set_pipeline(&pass.apply_pipeline);
        compute.set_bind_group(0, &apply, &[]);
        compute.dispatch_workgroups(WIDTH.div_ceil(TILE), HEIGHT.div_ceil(TILE), 1);
    }
    let read = if surface_values { &orm } else { &albedo };
    encoder.copy_texture_to_buffer(
        read.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        read.size(),
    );
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the device finishes");
    let data = readback.slice(..).get_mapped_range().unwrap();
    (0..HEIGHT)
        .flat_map(|y| {
            let row = &data[(y * stride) as usize..][..(WIDTH * 4) as usize];
            row.chunks_exact(4)
                .map(|p| [p[0], p[1], p[2], p[3]])
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Culling leaves out nothing a loop over every decal draws, and blends them by
/// sort order and then row (many orders, each shared by many rows, across the
/// sort's blocks), at the default limit, past one lane's share of rows, and at
/// the largest limit.
#[test]
fn every_pixel_matches_a_loop_over_every_decal() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    for rows in [64, 1024, MAX_DECAL_LIMIT] {
        // Fewer visible decals at the largest limit, or every pixel saturates.
        let mut decals = scatter(rows);
        for (row, d) in decals.iter_mut().enumerate() {
            if rows > 1024 && row % 29 != 0 && row + 1 != rows as usize {
                *d = bytemuck::Zeroable::zeroed();
            }
        }
        for (row, d) in decals.iter_mut().enumerate() {
            d.order_limit = crate::order_limit((row * 7 % 11) as i32 - 5, 0.0);
        }
        // The last block's last row lies on top of everything.
        decals.last_mut().unwrap().order_limit = crate::order_limit(127, 0.0);
        let written = collect(&device, &queue, &decals);
        let (mut painted, mut compared) = (0, 0);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                if depth(x) == 0.0 {
                    continue;
                }
                let (albedo, margin) = expected(&decals, x, y);
                if margin < 1e-4 {
                    continue;
                }
                let got = written[(y * WIDTH + x) as usize];
                for channel in 0..3 {
                    let want = albedo[channel] * 255.0;
                    assert!(
                        (f32::from(got[channel]) - want).abs() <= 2.0,
                        "{rows} rows, pixel ({x}, {y}): wrote {got:?}, expected {albedo:?}"
                    );
                }
                painted += usize::from(albedo != BASE);
                compared += 1;
            }
        }
        // The comparison means something: most pixels compared, many painted.
        assert!(compared > 900, "{rows}: {compared} compared");
        assert!(painted > 100, "{rows}: {painted} painted");
        let (spot, _) = expected(&decals, 30, 10);
        assert!(spot[0] > 0.7, "the last row's decal shows: {spot:?}");
    }
}

/// Where two decals overlap the higher order lies on top, whichever row it is
/// in; equal orders keep row order.
#[test]
fn the_higher_sort_order_lies_on_top() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let over = |color: [f32; 4], order| {
        let mut row = decal(position(5, 10), Vec3::new(0.2, 0.2, 0.05), 0.0, color);
        row.order_limit = crate::order_limit(order, 0.0);
        row
    };
    let (red, blue) = ([1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
    for (first, second, top) in [
        (0, 0, 2),
        (7, 7, 2),
        (1, 0, 0),
        (0, 1, 2),
        (-1, -2, 0),
        (127, -128, 0),
        (-128, 127, 2),
        (1000, 127, 2),
    ] {
        let rows = [over(red, first), over(blue, second)];
        let got = collect(&device, &queue, &rows)[(10 * WIDTH + 5) as usize];
        assert!(
            got[top] > 250 && got[2 - top] < 5,
            "orders {first} and {second}: {got:?}"
        );
    }
    // Three orders in one tile, none of them in row order.
    let green = [0.0, 1.0, 0.0, 1.0];
    let rows = [over(red, 40), over(green, 90), over(blue, -3)];
    let got = collect(&device, &queue, &rows)[(10 * WIDTH + 5) as usize];
    assert!(got[1] > 250 && got[0] < 5 && got[2] < 5, "{got:?}");
}

/// A decal under its screen size limit is not drawn and leaves every pixel as
/// it was; from twice the limit it is whole, and in between partly there.
#[test]
fn a_decal_too_small_on_screen_fades_out() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let center = position(5, 10);
    let mut row = decal(center, Vec3::new(0.1, 0.1, 0.05), 0.0, [1.0, 0.0, 0.0, 1.0]);
    // The bounding sphere's radius is 0.15: `distance` away, with a projection
    // scale of 1, it spans 0.15 / distance of the view's height.
    let at = |limit: f32, distance: f32| {
        let mut row = row;
        row.order_limit = crate::order_limit(0, limit);
        let eye = center + Vec3::Z * distance;
        collect_seen(&device, &queue, &[row], |_| 0, PLAIN, Some((eye, 1.0)))
    };
    let red = |pixels: &[[u8; 4]]| f32::from(pixels[(10 * WIDTH + 5) as usize][0]);
    assert!(red(&at(0.1, 0.5)) > 250.0, "near: whole");
    let half = red(&at(0.1, 1.0));
    assert!((half - 0.6 * 255.0).abs() <= 2.0, "halfway: {half}");
    assert!(
        at(0.1, 3.0).iter().all(|p| *p == [51, 51, 51, 255]),
        "far: gone"
    );
    assert!(
        red(&at(0.0, 3.0)) > 250.0,
        "no limit: whole at any distance"
    );
    row.order_limit = 0;
    assert!(red(&collect(&device, &queue, &[row])) > 250.0);
}

/// A decal with a depth fade is whole in the middle of its box, half gone half
/// way through the fade and gone at the face; without one it is whole up to the
/// face.
#[test]
fn a_depth_fade_takes_a_decal_out_toward_its_end_faces() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    // The near surface (depth 0.5) at `z` of a box that covers all of it.
    for (z, fade, left) in [
        (0.0, 0.25, 1.0),
        (0.7, 0.25, 1.0),
        (0.875, 0.25, 0.5),
        (-0.875, 0.25, 0.5),
        (0.995, 0.25, 0.02),
        (0.995, 0.0, 1.0),
    ] {
        let half = Vec3::new(3.0, 3.0, 0.1);
        let center = Vec3::new(0.0, 0.0, 0.5 - z * half.z);
        let mut row = decal(center, half, 0.0, [1.0, 0.0, 0.0, 1.0]);
        row.depth_fade = fade;
        let written = collect(&device, &queue, &[row])[(10 * WIDTH + 5) as usize];
        let want = (BASE[0] + (1.0 - BASE[0]) * left) * 255.0;
        assert!(
            (f32::from(written[0]) - want).abs() <= 2.0,
            "z {z}, fade {fade}: wrote {written:?}, expected red {want}"
        );
    }
}

/// A decal shows whole on a surface along its image, fades as the surface turns away and is gone
/// from its steepest angle on, whichever way round it lies; without one it shows on any.
#[test]
fn a_surface_too_steep_for_a_decal_shows_nothing_of_it() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let ease = |degrees: f32, steepest: f32| {
        let cos = |angle: f32| angle.to_radians().cos();
        let (at, none, whole) = (cos(degrees), cos(steepest), cos(steepest - 15.0));
        ((at - none) / (whole - none)).clamp(0.0, 1.0)
    };
    for (degrees, steepest, left) in [
        (0.0, 80.0, 1.0),
        (180.0, 80.0, 1.0),
        (60.0, 80.0, 1.0),
        (72.0, 80.0, ease(72.0, 80.0)),
        (108.0, 80.0, ease(72.0, 80.0)),
        (81.0, 80.0, 0.0),
        (90.0, 80.0, 0.0),
        (40.0, 45.0, ease(40.0, 45.0)),
        (89.0, 90.0, 1.0),
    ] {
        // Every surface of the test faces along z; the box is turned to it, and flat.
        let turned = Quat::from_rotation_x(f32::to_radians(degrees));
        let to_world = Mat4::from_scale_rotation_translation(
            Vec3::new(8.0, 4.0, 3.0),
            turned,
            Vec3::new(0.0, 0.0, 0.5),
        );
        let mut row = decal(Vec3::ZERO, Vec3::ONE, 0.0, [1.0, 0.0, 0.0, 1.0]);
        row.transform = to_world.inverse().to_cols_array();
        row.facing = crate::facing(true, steepest);
        let written = collect(&device, &queue, &[row])[(10 * WIDTH + 5) as usize];
        let want = (BASE[0] + (1.0 - BASE[0]) * left) * 255.0;
        assert!(
            (f32::from(written[0]) - want).abs() <= 2.0,
            "{degrees} of {steepest} degrees: wrote {written:?}, expected red {want}"
        );
    }
}

/// A decal paints the object that takes decals and leaves the one beside it, whose surface
/// says it takes none, as it was; its reflectance changes nothing.
#[test]
fn a_surface_that_takes_no_decals_keeps_its_own_look() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    // One box over the whole near surface, which columns 4 to 7 share between two objects.
    let row = decal(
        Vec3::new(0.0, 0.0, 0.5),
        Vec3::new(3.0, 3.0, 0.1),
        0.0,
        [1.0, 0.0, 0.0, 1.0],
    );
    // Every bit of the reflectance, and the bit past it that keeps decals off.
    const REFLECTANCE: u32 = (1 << 30) - 1;
    const NO_OVERLAYS: u32 = 1 << 30;
    let written = collect_from(
        &device,
        &queue,
        &[row],
        |x| if x < 6 { REFLECTANCE } else { NO_OVERLAYS },
        PLAIN,
    );
    let at = |x: u32| written[(10 * WIDTH + x) as usize];
    for x in [4, 5] {
        assert!(at(x)[0] > 250, "column {x} takes the decal: {:?}", at(x));
    }
    for x in [6, 7] {
        assert_eq!(at(x), [51, 51, 51, 255], "column {x} takes none");
    }
}

/// A pixel no decal paints keeps what the G-buffer held, whatever the temporaries hold from
/// earlier frames: in a tile a decal reaches, sky or surface, and in one none reaches.
#[test]
fn a_pixel_no_decal_paints_is_left_as_it_was() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    // On the near surface of the second tile, beside its strip of sky.
    let row = decal(
        position(30, 10),
        Vec3::new(0.1, 0.1, 0.05),
        0.0,
        [1.0, 0.0, 0.0, 1.0],
    );
    let written = collect(&device, &queue, &[row]);
    let at = |x: u32, y: u32| written[(y * WIDTH + x) as usize];
    assert!(at(30, 10)[0] > 250, "the decal shows: {:?}", at(30, 10));
    for (x, y, what) in [
        (21, 10, "sky beside the decal"),
        (24, 1, "a surface beside the decal"),
        (5, 5, "a tile without a decal"),
        (40, 20, "a partial tile without a decal"),
    ] {
        assert_eq!(at(x, y), [51, 51, 51, 255], "{what} ({x}, {y})");
    }
}

/// A decal is read at the level a pixel covers: one that spans few pixels from a small level,
/// one that spans many times the screen from the largest.
#[test]
fn a_decal_reads_the_level_a_pixel_covers() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    // 64 texels a side: red at the largest level, green at every other.
    let levels: Vec<Vec<u8>> = (0..7)
        .map(|level| {
            let texel = if level == 0 {
                [255, 0, 0, 255]
            } else {
                [0, 255, 0, 255]
            };
            texel.repeat(1 << (2 * (6 - level)))
        })
        .collect();
    let levels: Vec<&[u8]> = levels.iter().map(Vec::as_slice).collect();
    // The screen is 2 wide and 44 pixels across: a box of half size 0.25 spans 11 of them.
    for (half, near, far) in [(0.25, 1, 0), (20.0, 0, 1)] {
        let mut row = decal(position(30, 10), Vec3::new(half, half, 0.05), 0.0, [1.0; 4]);
        row.albedo_texture_index = 1;
        let texel =
            collect_from(&device, &queue, &[row], |_| 0, &levels)[(10 * WIDTH + 30) as usize];
        assert!(
            texel[near] > 250 && texel[far] < 5,
            "half size {half}: {texel:?}"
        );
    }
}

/// The pass reads this frame's depth: the Hi-Z is the frame before's, and a surface that was sky
/// then is not to be missed.
#[test]
fn the_pass_reads_this_frames_depth() {
    use helio_core::RenderPass;
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let camera = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let pass = DecalPass::new(&device, &queue, &camera, WIDTH, HEIGHT);
    let columns: Vec<_> = pass.ports().iter().map(|p| p.column).collect();
    assert!(
        columns.contains(&helio_frame_api::depth::DEPTH.name),
        "{columns:?}"
    );
    assert!(
        !columns.contains(&helio_frame_api::depth::HIZ.name),
        "{columns:?}"
    );
}

/// The kernel's decal walk is bounded by its mask, which holds exactly the
/// most rows the pass accepts: no decal is cut.
#[test]
fn the_tile_mask_holds_every_decal_the_pass_accepts() {
    let source = include_str!("../shaders/decal_collect.wgsl");
    assert!(source.contains(&format!(
        "const DECAL_MASK_WORDS: u32 = {}u;",
        MAX_DECAL_LIMIT / 32
    )));
    assert!(source.contains("const MAX_ROWS: u32 = DECAL_MASK_WORDS * 32u;"));
    assert!(source.contains("min(globals.decal_count, MAX_ROWS)"));
    // The sort's blocks and bins are the shader's.
    assert!(source.contains(&format!("const SORT_BLOCK: u32 = {}u;", super::SORT_BLOCK)));
}

/// A decal writes roughness only as its kind says: its own value, scaled by the
/// roughness texture's green, with the occlusion under it left alone unless it
/// is `All`.
#[test]
fn a_roughness_decal_writes_its_roughness_and_the_others_do_not() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let kinds = [
        (crate::DecalType::AlbedoNormal, u32::MAX, [0, 0, 0, 0]),
        (crate::DecalType::AlbedoRoughness, u32::MAX, [0, 204, 0, 0]),
        // Every slot holds the texture below: green 128 of 255.
        (crate::DecalType::AlbedoRoughness, 0, [0, 102, 0, 0]),
        (crate::DecalType::All, u32::MAX, [255, 204, 0, 0]),
    ];
    let half_green: &[&[u8]] = &[&[255, 128, 255, 255]];
    for (kind, texture, want) in kinds {
        let mut whole = decal(Vec3::ZERO, Vec3::splat(4.0), 0.0, [1.0, 1.0, 1.0, 1.0]);
        whole.decal_type = kind as u32;
        whole.roughness = 0.8;
        whole.roughness_texture_index = texture;
        let written = run(&device, &queue, &[whole], |_| 0, half_green, true, None);
        let x = (0..WIDTH).find(|x| depth(*x) != 0.0).unwrap();
        let got = written[x as usize];
        for channel in 0..3 {
            assert!(
                got[channel].abs_diff(want[channel]) <= 1,
                "{kind:?} texture {texture}: wrote {got:?}, expected {want:?}"
            );
        }
    }
}
