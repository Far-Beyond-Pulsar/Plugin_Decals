//! Decals in a frame that lights surfaces as it draws them: the change the
//! surfaces' own shaders make ([`DECAL_CHANGE`]) and the pass before them that
//! hands the decals out to the screen's tiles ([`DecalBinPass`]).
//!
//! A drawer has no finished surface to project a decal onto, so its shader
//! looks the decals of its tile up and paints them with the code the G-buffer's
//! pass runs (`decal_paint.wgsl`): both pipelines show the same decal. The tiles
//! are binned without a depth, so a pixel under a decal it does not touch pays
//! for one box test.
//!
//! Others: Doom and Unity's HDRP keep decals in clusters their forward shaders
//! read, as here; Unreal's DBuffer draws them into three targets first, which
//! needs the whole scene's depth beforehand and stores and loads those targets,
//! what a tile-based chip does worst. Our textures need no atlas: they come by
//! handle from the scene's table.

use helio_core::graph::ports::{Access, Buffer, Io, Port, PortDecl, Ports, Value};
use helio_core::graph::PassIo;
use helio_core::shader::ShaderSnippet;
use helio_core::{PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::surface_change::{
    ChangeBuffer, ChangeBuffers, SurfaceChange, SURFACE_CHANGES,
};

use crate::sort::RowSort;
use crate::{
    bgl_entry_buf, bind_buf, row_count, DecalGlobals, DECALS, MAX_DECAL_LIMIT, PAINT_SNIPPET,
    ROWS_SNIPPET, SORT_SNIPPET,
};

/// `//!use decal_tiles`: the layout of the tiles' buffer.
pub(crate) const TILES_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!("//!use decal_tiles", "../shaders/decal_tiles.wgsl");
/// `//!use decal_change`: a surface with its tile's decals.
pub(crate) const CHANGE_SNIPPET: ShaderSnippet =
    helio_core::wgsl_snippet!("//!use decal_change", "../shaders/decal_change.wgsl");

/// The node that bins the decals.
pub const BIN_NODE: &str = "decal_bin";

/// The decals as the surfaces' shaders paint them.
pub const DECAL_CHANGE: SurfaceChange = SurfaceChange {
    id: "decals",
    order: 100,
    node: "helio.pass.decal_bin",
    gbuffer_node: "helio.pass.decal",
    wgsl: &[ROWS_SNIPPET, PAINT_SNIPPET, TILES_SNIPPET, CHANGE_SNIPPET],
    buffers: &[
        ChangeBuffer {
            name: "decals",
            ty: "array<GpuDecal>",
        },
        ChangeBuffer {
            name: "decal_tiles",
            ty: "array<u32>",
        },
    ],
};

/// The side of a tile, in pixels (`decal_tiles.wgsl`).
const TILE: u32 = 32;

/// The bytes of the tiles' buffer (`decal_tiles.wgsl`) of a `width` x `height`
/// screen with `rows` rows.
fn tiles_bytes(width: u32, height: u32, rows: u32) -> u64 {
    let mask = rows.div_ceil(32);
    let stride = u64::from(mask + mask.div_ceil(32));
    let tiles = u64::from(width.div_ceil(TILE)) * u64::from(height.div_ceil(TILE));
    (4 + tiles * stride + u64::from(MAX_DECAL_LIMIT)) * 4
}

/// The rows it bins, and this frame's changes.
#[derive(Clone, Copy)]
pub(crate) struct DecalBinPorts {
    decals: Port<Buffer>,
    changes: Port<Value<ChangeBuffers>>,
}

impl Ports for DecalBinPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            decals: io.scene(DECALS),
            changes: io.contribute("surface_changes", SURFACE_CHANGES, Access::Cpu),
        }
    }
}

/// Fills [`DECAL_CHANGE`]'s buffers (module docs). Its cost is one box test a
/// decal and tile.
pub struct DecalBinPass {
    decls: Vec<PortDecl>,
    io: DecalBinPorts,
    globals: wgpu::Buffer,
    sort: RowSort,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    group: helio_core::CachedBindGroup,
    /// The tiles, and the size and rows they are made for.
    tiles: Option<([u32; 3], wgpu::Buffer)>,
}

impl DecalBinPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "Decal Bin",
            helio_core::include_wgsl!("../shaders/decal_bin.wgsl"),
            &[ROWS_SNIPPET, SORT_SNIPPET, TILES_SNIPPET],
        );
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Decal Bin BGL"),
            entries: &[
                bgl_entry_buf(0, read),
                bgl_entry_buf(1, wgpu::BufferBindingType::Uniform),
                bgl_entry_buf(2, read),
                bgl_entry_buf(15, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Decal Bin PL"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Decal Bin"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("cs_bin"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let (decls, io) = DecalBinPorts::declared(Vec::new());
        Self {
            decls,
            io,
            globals: crate::globals_buffer(device),
            sort: RowSort::new(device, &module),
            pipeline,
            layout,
            group: Default::default(),
            tiles: None,
        }
    }
}

impl RenderPass for DecalBinPass {
    fn name(&self) -> &'static str {
        "DecalBin"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        scene.holds_rows(DECALS.name())
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.group.clear();
        self.sort.group.clear();
        self.tiles = None;
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let count = row_count(ctx.rows(self.io.decals));
        let size = [ctx.width.max(1), ctx.height.max(1), count];
        if count == 0 {
            self.tiles = None;
            return Ok(());
        }
        if self.tiles.as_ref().is_none_or(|(made, _)| *made != size) {
            let [width, height, rows] = size;
            let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Decal Bin Tiles"),
                size: tiles_bytes(width, height, rows),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.tiles = Some((size, buffer));
        }
        ctx.write_buffer(
            &self.globals,
            0,
            bytemuck::bytes_of(&DecalGlobals {
                decal_count: count,
                frame: ctx.frame_num as u32,
                width: size[0],
                height: size[1],
            }),
        );
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        let mut changes = if ports.read().written(self.io.changes) {
            (*ports.read().value(self.io.changes)).clone()
        } else {
            ChangeBuffers::default()
        };
        if let Some((_, tiles)) = &self.tiles {
            let rows = ports.read().buffer(self.io.decals);
            changes = changes.with(DECAL_CHANGE.id, vec![rows.clone(), tiles.clone()]);
        }
        ports.publish(self.io.changes, changes);
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(([width, height, count], tiles)) = &self.tiles else {
            return Ok(());
        };
        let rows = ctx.buffer(self.io.decals);
        self.sort.bind(ctx.device, [&self.globals, &rows, tiles]);
        self.group.get_or_create(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Decal Bin BG"),
                layout: &self.layout,
                entries: &[
                    bind_buf(0, ctx.camera),
                    bind_buf(1, &self.globals),
                    bind_buf(2, &rows),
                    bind_buf(15, tiles),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        let mut compute = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("DecalBin"),
            timestamp_writes: None,
        });
        self.sort.run(&mut compute, *count);
        compute.set_pipeline(&self.pipeline);
        compute.set_bind_group(0, self.group.get().expect("bound"), &[]);
        compute.dispatch_workgroups(width.div_ceil(TILE), height.div_ceil(TILE), 1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use glam::{Mat4, Quat, Vec3};
    use wgpu::util::DeviceExt;

    use super::*;
    use crate::{order_limit, GpuDecal};

    const WIDTH: u32 = 200;
    const HEIGHT: u32 = 120;

    fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        pollster::block_on(adapter.request_device(&Default::default())).ok()
    }

    /// Turned boxes round a view down -Z, some of them behind it or empty.
    fn scatter(rows: u32) -> (Vec<GpuDecal>, Vec<Mat4>) {
        let mut state = 0x9e37_79b9_u32;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / (1 << 24) as f32
        };
        (0..rows)
            .map(|row| {
                let place = Vec3::new(random() - 0.5, random() - 0.5, 0.2 - random());
                let half = Vec3::new(random(), random(), random()) * 0.6 + 0.05;
                let turn = Quat::from_euler(
                    glam::EulerRot::XYZ,
                    random() * 6.0,
                    random() * 6.0,
                    random() * 6.0,
                );
                let to_world = Mat4::from_scale_rotation_translation(half, turn, place * 20.0);
                let decal = GpuDecal {
                    transform: to_world.inverse().to_cols_array(),
                    color: [1.0, 1.0, 1.0, if row % 11 == 0 { 0.0 } else { 1.0 }],
                    order_limit: order_limit((row % 5) as i32 - 2, 0.0),
                    ..bytemuck::Zeroable::zeroed()
                };
                (decal, to_world)
            })
            .unzip()
    }

    #[test]
    fn the_layout_is_the_shaders() {
        let source = include_str!("../shaders/decal_tiles.wgsl");
        assert!(source.contains(&format!("const DECAL_TILE: u32 = {TILE}u;")));
        // A header, one tile of one word and its summary, and the order.
        let least = (4 + 2 + u64::from(MAX_DECAL_LIMIT)) * 4;
        assert_eq!(tiles_bytes(TILE, TILE, 1), least);
        assert_eq!(tiles_bytes(TILE + 1, TILE, 32), least + 8);
        assert_eq!(tiles_bytes(TILE, TILE, 33), least + 4);
    }

    /// Every tile holds the decals that any point of it can lie in, in blend
    /// order, and not all of them.
    #[test]
    fn a_tile_holds_the_decals_that_reach_it() {
        let Some((device, queue)) = device() else {
            eprintln!("skipping: no GPU adapter available");
            return;
        };
        // More rows than one word of a tile's summary stands for.
        let count = 1100;
        let (decals, places) = scatter(count);
        let mut view: helio_core::GpuCameraUniforms = bytemuck::Zeroable::zeroed();
        let aspect = WIDTH as f32 / HEIGHT as f32;
        let proj = Mat4::perspective_infinite_reverse_rh(1.0, aspect, 0.1);
        view.proj = proj.to_cols_array();
        view.view_proj = proj.to_cols_array();

        let mut pass = DecalBinPass::new(&device);
        let globals = DecalGlobals {
            decal_count: count,
            frame: 0,
            width: WIDTH,
            height: HEIGHT,
        };
        queue.write_buffer(&pass.globals, 0, bytemuck::bytes_of(&globals));
        let storage = |bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let camera = storage(bytemuck::cast_slice(&[view, view]));
        let rows = storage(bytemuck::cast_slice(&decals));
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: tiles_bytes(WIDTH, HEIGHT, count),
                usage,
                mapped_at_creation: false,
            })
        };
        let tiles = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let staging = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        pass.sort.bind(&device, [&pass.globals, &rows, &tiles]);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pass.layout,
            entries: &[
                bind_buf(0, &camera),
                bind_buf(1, &pass.globals),
                bind_buf(2, &rows),
                bind_buf(15, &tiles),
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let compute = encoder.begin_compute_pass(&Default::default());
            let mut compute = helio_core::ComputeCmds::from_wgpu(compute);
            pass.sort.run(&mut compute, count);
            compute.set_pipeline(&pass.pipeline);
            compute.set_bind_group(0, &group, &[]);
            compute.dispatch_workgroups(WIDTH.div_ceil(TILE), HEIGHT.div_ceil(TILE), 1);
        }
        encoder.copy_buffer_to_buffer(&tiles, 0, &staging, 0, tiles.size());
        queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mapped = staging.slice(..).get_mapped_range().expect("range");
        let words: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();

        let across = WIDTH.div_ceil(TILE);
        assert_eq!(words[..4], [count, across, WIDTH, HEIGHT]);
        let order = &words[words.len() - MAX_DECAL_LIMIT as usize..][..count as usize];
        let mut sorted: Vec<u32> = (0..count).collect();
        sorted.sort_by_key(|&row| decals[row as usize].order_limit as u16 as i16);
        assert_eq!(order, sorted);

        let mask = count.div_ceil(32) as usize;
        let summary = mask.div_ceil(32);
        let held = |tile: u32| -> Vec<u32> {
            let at = 4 + tile as usize * (summary + mask);
            let (over, bits) = words[at..at + summary + mask].split_at(summary);
            (0..count as usize)
                .filter(|place| {
                    let word = place / 32;
                    let there = bits[word] >> (place % 32) & 1 == 1;
                    // The summary has a bit for every word that is not empty.
                    assert_eq!(over[word / 32] >> (word % 32) & 1 == 1, bits[word] != 0);
                    there
                })
                .map(|place| order[place])
                .collect()
        };
        let tile_count = across * HEIGHT.div_ceil(TILE);
        let held: Vec<Vec<u32>> = (0..tile_count).map(held).collect();
        let steps = || (0..=6).map(|step| step as f32 / 3.0 - 1.0);
        let mut seen = 0;
        for (row, (decal, place)) in decals.iter().zip(&places).enumerate() {
            let row = row as u32;
            if decal.color[3] == 0.0 {
                assert!(held.iter().all(|tile| !tile.contains(&row)), "empty {row}");
                continue;
            }
            for (x, y, z) in steps()
                .flat_map(|x| steps().map(move |y| (x, y)))
                .flat_map(|(x, y)| steps().map(move |z| (x, y, z)))
            {
                let clip = proj * place.transform_point3(Vec3::new(x, y, z)).extend(1.0);
                let at = clip.truncate() / clip.w;
                if clip.w <= 0.1 || at.x.abs() >= 1.0 || at.y.abs() >= 1.0 {
                    continue;
                }
                let pixel_x = ((at.x * 0.5 + 0.5) * WIDTH as f32) as u32;
                let pixel_y = ((0.5 - at.y * 0.5) * HEIGHT as f32) as u32;
                let tile = pixel_y / TILE * across + pixel_x / TILE;
                assert!(held[tile as usize].contains(&row), "{row} in tile {tile}");
                seen += 1;
            }
        }
        assert!(seen > 1000, "{seen} points in view");
        let mean = held.iter().map(Vec::len).sum::<usize>() / held.len();
        assert!(mean < count as usize / 4, "{mean} decals a tile of {count}");
    }
}
