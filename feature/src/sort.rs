//! The decals' rows in blend order (`decal_sort.wgsl`): a counting sort on the
//! GPU over blocks of rows, run by each pass that then hands the rows out to
//! its screen tiles.

use crate::{bgl_entry_buf, bind_buf, MAX_DECAL_LIMIT};

/// The rows a block of the sort holds (`decal_sort.wgsl`).
pub(crate) const SORT_BLOCK: u32 = 256;

/// The sort's kernels and counters. The program they are in binds the globals
/// at 1, the rows at 2, the buffer whose end takes the order at 15 and the
/// counters at 16, all in group 0.
pub(crate) struct RowSort {
    /// In the order they run.
    pipelines: [wgpu::ComputePipeline; 3],
    pub(crate) layout: wgpu::BindGroupLayout,
    /// A counter for each of the sort's 256 keys in each block.
    pub(crate) bins: wgpu::Buffer,
    pub(crate) group: helio_core::CachedBindGroup,
}

impl RowSort {
    /// `module` holds the kernels.
    pub(crate) fn new(device: &wgpu::Device, module: &wgpu::ShaderModule) -> Self {
        let written = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Decal Sort BGL"),
            entries: &[
                bgl_entry_buf(1, wgpu::BufferBindingType::Uniform),
                bgl_entry_buf(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry_buf(15, written),
                bgl_entry_buf(16, written),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Decal Sort PL"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = ["cs_sort_count", "cs_sort_scan", "cs_sort_place"].map(|entry| {
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some("Decal Sort"),
                    layout: Some(&pipeline_layout),
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        });
        Self {
            pipelines,
            layout,
            bins: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Decal Sort Bins"),
                size: u64::from(MAX_DECAL_LIMIT.div_ceil(SORT_BLOCK)) * 256 * 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            group: Default::default(),
        }
    }

    /// Binds this frame's buffers for [`Self::run`].
    pub(crate) fn bind(
        &mut self,
        device: &wgpu::Device,
        [globals, rows, tiles]: [&wgpu::Buffer; 3],
    ) {
        self.group.get_or_create(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("Decal Sort BG"),
                layout: &self.layout,
                entries: &[
                    bind_buf(1, globals),
                    bind_buf(2, rows),
                    bind_buf(15, tiles),
                    bind_buf(16, &self.bins),
                ],
            },
        );
    }

    /// Sorts the first `count` rows.
    pub(crate) fn run(&self, compute: &mut helio_core::ComputeCmds<'_>, count: u32) {
        let blocks = count.div_ceil(SORT_BLOCK);
        compute.set_bind_group(0, self.group.get().expect("bound"), &[]);
        for (pipeline, groups) in self.pipelines.iter().zip([blocks, 1, blocks]) {
            compute.set_pipeline(pipeline);
            compute.dispatch_workgroups(groups, 1, 1);
        }
    }
}
