//! Which mip of each decal texture a forward frame reads
//! ([`DecalFeedbackPass`]): the surfaces' shaders paint the decals there
//! ([`crate::bin`]), and a shading program records no texture demand
//! (`helio_mats::feedback`). The G-buffer's pass notes its reads itself.

use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Ports, Texture, Value};
use helio_core::{PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::gbuffer;
use helio_frame_api::surface_change::{ChangeBuffers, SURFACE_CHANGES};

use crate::bin::{CHANGE_SNIPPET, DECAL_CHANGE, TILES_SNIPPET};
use crate::{bgl_entry_buf, bind_buf, bind_tex, TextureGroup, DECALS, PAINT_SNIPPET, ROWS_SNIPPET};

/// The side of the block of pixels it looks at one of in a frame, and of its
/// workgroup (`decal_feedback.wgsl`).
const BLOCK: u32 = 4;
const GROUP: u32 = 8;

#[derive(Clone, Copy)]
pub(crate) struct DecalFeedbackPorts {
    depth: Port<Texture>,
    materials: Port<Value<helio_mats::MaterialTable>>,
    changes: Port<Value<ChangeBuffers>>,
    decals: Port<Buffer>,
}

impl Ports for DecalFeedbackPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            depth: io.read("depth", gbuffer::DEPTH),
            materials: io.read("material_textures", helio_mats::MATERIAL_TABLE),
            changes: io.optional("surface_changes", SURFACE_CHANGES),
            decals: io.scene(DECALS),
        }
    }
}

/// Paints one pixel in sixteen for its notes alone (module docs).
pub struct DecalFeedbackPass {
    decls: Vec<PortDecl>,
    io: DecalFeedbackPorts,
    globals: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    group: helio_core::CachedBindGroup,
    textures: TextureGroup,
}

impl DecalFeedbackPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let textures = TextureGroup::new(device);
        let source = textures.program(&helio_core::shader::source_text(
            "Decal Feedback",
            helio_core::include_wgsl!("../shaders/decal_feedback.wgsl"),
        ));
        let module = helio_core::shader::module_with(
            device,
            "Decal Feedback",
            &source,
            &[
                gbuffer::SURFACE_SNIPPET,
                ROWS_SNIPPET,
                PAINT_SNIPPET,
                TILES_SNIPPET,
                CHANGE_SNIPPET,
            ],
        );
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Decal Feedback BGL"),
            entries: &[
                bgl_entry_buf(0, read),
                bgl_entry_buf(1, wgpu::BufferBindingType::Uniform),
                bgl_entry_buf(2, read),
                crate::bgl_entry_tex(3, wgpu::TextureSampleType::Depth),
                bgl_entry_buf(4, read),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Decal Feedback PL"),
            bind_group_layouts: &[Some(&layout), Some(&textures.layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Decal Feedback"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let (decls, io) = DecalFeedbackPorts::declared(Vec::new());
        Self {
            decls,
            io,
            globals: crate::globals_buffer(device),
            pipeline,
            layout,
            group: Default::default(),
            textures,
        }
    }
}

/// `DecalFeedback` (`decal_feedback.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecalFeedback {
    frame: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

impl RenderPass for DecalFeedbackPass {
    fn name(&self) -> &'static str {
        "DecalFeedback"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        scene.holds_rows(DECALS.name())
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.group.clear();
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let frame = DecalFeedback {
            frame: ctx.frame_num as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        ctx.write_buffer(&self.globals, 0, bytemuck::bytes_of(&frame));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let changes = ctx.value(self.io.changes);
        let Some([rows, tiles]) = changes.of(DECAL_CHANGE.id) else {
            return Ok(());
        };
        let table = ctx.value(self.io.materials);
        self.textures.bind(ctx.device, &table);
        let depth = ctx.view(self.io.depth);
        self.group.get_or_create(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Decal Feedback BG"),
                layout: &self.layout,
                entries: &[
                    bind_buf(0, ctx.camera),
                    bind_buf(1, &self.globals),
                    bind_buf(2, rows),
                    bind_tex(3, &depth),
                    bind_buf(4, tiles),
                ],
            },
        );
        let [x, y] = [ctx.width, ctx.height].map(|side| side.div_ceil(BLOCK * GROUP));
        let mut cmds = ctx.graphics_cmds();
        let mut compute = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("DecalFeedback"),
            timestamp_writes: None,
        });
        compute.set_pipeline(&self.pipeline);
        compute.set_bind_group(0, self.group.get().expect("bound"), &[]);
        compute.set_bind_group(1, self.textures.group(), &[]);
        compute.dispatch_workgroups(x, y, 1);
        Ok(())
    }
}
