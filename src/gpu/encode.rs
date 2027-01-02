//! Writes work for the GPU into a command buffer: the raster passes that find what each pixel shows, and single kernels
//! with their buffers, textures and ray structures. profiler.rs sends the finished command buffer.
use super::*;

/// Ends the program when the GPU did not finish what it was given (out of memory, a fault, too long): the picture would
/// be black or an old one. Called for every command buffer that has ended, before anything made from it is written.
pub fn exit_on_gpu_error(command: &CommandBuffer) {
    if command.status() == MTLCommandBufferStatus::Error {
        let error_text = command.error().map_or("no reason given".into(), |error| {
            error.localizedDescription().to_string()
        });
        crate::disk_full::end_with_error(&format!("the GPU stopped the work: {error_text}"));
    }
}

/// The time the GPU took for it.
pub fn gpu_ms(command: &CommandBuffer) -> f64 {
    exit_on_gpu_error(command);
    (command.GPUEndTime() - command.GPUStartTime()) * 1e3
}

/// What a kernel reads and writes, each with its number in the shaders.
pub struct KernelArguments<'a> {
    /// what its rays are traced through, number 0
    pub top_structure: &'a RayStructure,
    /// all that `top` refers to
    pub lower_structures: &'a [RayStructure],
    /// the textures that the materials name by their ids
    pub material_textures: &'a [GpuTexture],
    pub buffers: Vec<(usize, &'a GpuBuffer)>,
    /// small records, copied into the commands
    pub small_records: Vec<(usize, &'a [u8])>,
    pub slot_textures: Vec<(usize, &'a GpuTexture)>,
}

/// The number of the picture's record (`FrameRecord`) in the shaders.
const FRAME_BUFFER_SLOT: usize = 13;

/// What stands behind the picture's record for the intersection functions, which get no buffers of their own; `IntersectionArguments` in
/// the shaders: the addresses of the bound buffers by their number, and the function tables.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct IntersectionArguments {
    buffer_addresses: [u64; 32],
    function_tables: [u64; INTERSECTION_FUNCTIONS.len()],
    padding: u64,
}

/// An object for the raster.
#[derive(Clone, Copy)]
pub struct MeshDraw {
    pub first_index: usize,
    pub triangle_count: usize,
    pub first_vertex: isize,
    pub instance_index: usize,
    pub needs_alpha_test: bool,
    /// a bit for each camera sample; a sample past the 32nd has the bit of its number modulo 32
    pub seeing_sample_bits: u32,
}

impl MeshDraw {
    fn is_seen_by(&self, sample_index: usize) -> bool {
        self.seeing_sample_bits >> (sample_index % 32) & 1 != 0
    }

    /// The next instance of the same mesh, which the same draw can show.
    fn extends_draw(&self, previous_draw: &MeshDraw, sample_index: usize) -> bool {
        let mesh_range_of = |draw: &MeshDraw| {
            (
                draw.first_index,
                draw.triangle_count,
                draw.first_vertex,
                draw.needs_alpha_test,
            )
        };
        mesh_range_of(self) == mesh_range_of(previous_draw)
            && self.instance_index == previous_draw.instance_index + 1
            && self.is_seen_by(sample_index) == previous_draw.is_seen_by(sample_index)
    }
}

/// The raster's work for one picture.
pub struct RasterWork<'a> {
    pub targets: &'a RasterTextures,
    pub vertex_indices: &'a GpuBuffer,
    pub draws: &'a [MeshDraw],
    pub vertex_buffers: &'a [(usize, &'a GpuBuffer)],
    pub fragment_buffers: &'a [(usize, &'a GpuBuffer)],
    pub material_textures: &'a [GpuTexture],
    pub frame_record: &'a [u8],
    /// one pass each, into a layer of the targets
    pub sample_records: &'a [&'a [u8]],
}

const SAMPLE_BUFFER_SLOT: usize = 14;

pub fn encode_raster(gpu: &Gpu, command: &CommandBuffer, work: &RasterWork) {
    for sample_index in 0..work.sample_records.len() {
        let render_pass = MTLRenderPassDescriptor::new();
        work.targets.attach_to_pass(&render_pass, sample_index);
        crate::profiler::stamp_raster(&render_pass);
        // Neighbours in the list with one mesh go as one draw of several instances: `instance_id` counts on from the
        // first instance, `primitive_id` begins anew with each (probe.rs asks the GPU whether it does).
        let draws = work.draws;
        let has_joinable_draws = draws
            .windows(2)
            .any(|pair| pair[1].extends_draw(&pair[0], sample_index));
        let joins_instances = has_joinable_draws
            && *gpu
                .can_draw_several_instances
                .get_or_init(|| probe::can_draw_several_instances(gpu));
        let instance_runs = draws
            .chunk_by(|previous_draw, draw| joins_instances && draw.extends_draw(previous_draw, sample_index))
            .filter(|instance_run| instance_run[0].is_seen_by(sample_index));
        let encoder = command.renderCommandEncoderWithDescriptor(&render_pass).unwrap();
        bind_raster_resources(gpu, &encoder, work, work.sample_records[sample_index]);
        let mut alpha_test_is_set = None;
        // (in the order of the list: of two faces at one depth the first one wins)
        for instance_run in instance_runs {
            let draw = instance_run[0];
            if alpha_test_is_set != Some(draw.needs_alpha_test) {
                encoder.setRenderPipelineState(if draw.needs_alpha_test {
                    &gpu.raster_pipelines.with_alpha_test
                } else {
                    &gpu.raster_pipelines.solid
                });
                alpha_test_is_set = Some(draw.needs_alpha_test);
            }
            draw_instances(&encoder, work.vertex_indices, &draw, instance_run.len());
        }
        encoder.endEncoding();
    }
}

pub(super) fn bind_raster_resources(
    gpu: &Gpu,
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    work: &RasterWork,
    sample_record: &[u8],
) {
    encoder.setDepthStencilState(Some(&gpu.depth_state));
    encoder.setCullMode(MTLCullMode::None);
    encoder.setFrontFacingWinding(MTLWinding::CounterClockwise);
    unsafe {
        for (buffer_slot, buffer) in work.vertex_buffers {
            encoder.setVertexBuffer_offset_atIndex(Some(buffer), 0, *buffer_slot);
        }
        for (buffer_slot, buffer) in work.fragment_buffers {
            encoder.setFragmentBuffer_offset_atIndex(Some(buffer), 0, *buffer_slot);
        }
        for (buffer_slot, record) in [
            (FRAME_BUFFER_SLOT, work.frame_record),
            (SAMPLE_BUFFER_SLOT, sample_record),
        ] {
            encoder.setVertexBytes_length_atIndex(pointer_to(record), record.len(), buffer_slot);
        }
    }
    for texture in work.material_textures {
        encoder.useResource_usage_stages(
            ProtocolObject::from_ref(&**texture),
            MTLResourceUsage::Read,
            MTLRenderStages::Fragment,
        );
    }
}

/// `count` instances of a mesh, from the draw's own on.
pub(super) fn draw_instances(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    vertex_indices: &GpuBuffer,
    draw: &MeshDraw,
    instance_count: usize,
) {
    unsafe {
        encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
            MTLPrimitiveType::Triangle,
            draw.triangle_count * 3,
            MTLIndexType::UInt32,
            vertex_indices,
            draw.first_index * 4,
            instance_count,
            draw.first_vertex,
            draw.instance_index,
        )
    };
}

pub(super) fn pointer_to<T>(values: &[T]) -> NonNull<c_void> {
    NonNull::new(values.as_ptr() as *mut c_void).unwrap()
}

/// How many threads a kernel runs on.
enum ThreadCounts<'a> {
    Grid {
        thread_counts: MTLSize,
        group_size: MTLSize,
    },
    /// as many groups of 32 as the GPU has written there (three u32 from this byte on)
    FromBuffer {
        group_counts: &'a GpuBuffer,
        counts_byte_offset: usize,
    },
}

pub fn encode_over_grid(
    command: &CommandBuffer,
    pipeline: &Pipeline,
    arguments: &KernelArguments,
    thread_counts: MTLSize,
    group_size: MTLSize,
) {
    encode_kernel(
        command,
        pipeline,
        &[(0, arguments.top_structure)],
        arguments,
        ThreadCounts::Grid {
            thread_counts,
            group_size,
        },
    )
}

/// A kernel that traces through more than `arguments.top`.
pub fn encode_with_more_structures(
    command: &CommandBuffer,
    pipeline: &Pipeline,
    arguments: &KernelArguments,
    more_structures: &[(usize, &RayStructure)],
    thread_counts: MTLSize,
    group_size: MTLSize,
) {
    let all_structures = [&[(0, arguments.top_structure)], more_structures].concat();
    encode_kernel(
        command,
        pipeline,
        &all_structures,
        arguments,
        ThreadCounts::Grid {
            thread_counts,
            group_size,
        },
    )
}

/// A kernel that traces nothing.
pub fn encode_over_grid_without_rays(
    command: &CommandBuffer,
    pipeline: &Pipeline,
    arguments: &KernelArguments,
    thread_counts: MTLSize,
    group_size: MTLSize,
) {
    encode_kernel(
        command,
        pipeline,
        &[],
        arguments,
        ThreadCounts::Grid {
            thread_counts,
            group_size,
        },
    )
}

/// A kernel over a list whose length the GPU has written into `group_counts`.
pub fn encode_over_list(
    command: &CommandBuffer,
    pipeline: &Pipeline,
    arguments: &KernelArguments,
    group_counts: &GpuBuffer,
    counts_byte_offset: usize,
) {
    encode_kernel(
        command,
        pipeline,
        &[(0, arguments.top_structure)],
        arguments,
        ThreadCounts::FromBuffer {
            group_counts,
            counts_byte_offset,
        },
    )
}

pub fn encode_over_list_without_rays(
    command: &CommandBuffer,
    pipeline: &Pipeline,
    arguments: &KernelArguments,
    group_counts: &GpuBuffer,
    counts_byte_offset: usize,
) {
    encode_kernel(
        command,
        pipeline,
        &[],
        arguments,
        ThreadCounts::FromBuffer {
            group_counts,
            counts_byte_offset,
        },
    )
}

fn encode_kernel(
    command: &CommandBuffer,
    pipeline: &Pipeline,
    traced_structures: &[(usize, &RayStructure)],
    arguments: &KernelArguments,
    thread_counts: ThreadCounts,
) {
    crate::memory_book::note_kernel(pipeline.kernel_name);
    let encoder = crate::profiler::compute_encoder(command, pipeline);
    encoder.setComputePipelineState(pipeline);
    unsafe {
        for (buffer_slot, structure) in traced_structures {
            encoder.setAccelerationStructure_atBufferIndex(Some(*structure), *buffer_slot);
        }
        for (buffer_slot, buffer) in &arguments.buffers {
            encoder.setBuffer_offset_atIndex(Some(buffer), 0, *buffer_slot);
        }
        for (buffer_slot, record) in &arguments.small_records {
            if *buffer_slot == FRAME_BUFFER_SLOT && !pipeline.intersection_tables.is_empty() {
                let frame_record = frame_with_intersection_arguments(record, pipeline, arguments);
                encoder.setBytes_length_atIndex(pointer_to(&frame_record), frame_record.len(), *buffer_slot);
            } else {
                encoder.setBytes_length_atIndex(pointer_to(record), record.len(), *buffer_slot);
            }
        }
        for (buffer_slot, texture) in &arguments.slot_textures {
            encoder.setTexture_atIndex(Some(texture), *buffer_slot);
        }
    }
    let use_resource = |resource: &ProtocolObject<dyn MTLResource>| {
        encoder.useResource_usage(resource, MTLResourceUsage::Read);
    };
    for intersection_table in &pipeline.intersection_tables {
        use_resource(ProtocolObject::from_ref(&**intersection_table));
    }
    for structure in arguments.lower_structures {
        use_resource(ProtocolObject::from_ref(&**structure));
    }
    for texture in arguments.material_textures {
        use_resource(ProtocolObject::from_ref(&**texture));
    }
    match thread_counts {
        ThreadCounts::Grid {
            thread_counts,
            group_size,
        } => encoder.dispatchThreads_threadsPerThreadgroup(thread_counts, group_size),
        ThreadCounts::FromBuffer {
            group_counts,
            counts_byte_offset,
        } => unsafe {
            const ROOM_FOR_32_SAMPLES: usize = 4096; // (of `render_list`)
            encoder.setThreadgroupMemoryLength_atIndex(ROOM_FOR_32_SAMPLES, 0);
            encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                group_counts,
                counts_byte_offset,
                threads_in_row(32),
            )
        },
    }
    encoder.endEncoding();
}

/// The picture's record with `IntersectionArguments` in its end, which is left empty for it.
fn frame_with_intersection_arguments(frame_record: &[u8], pipeline: &Pipeline, arguments: &KernelArguments) -> Vec<u8> {
    let (used_start, empty_end) =
        frame_record.split_at(frame_record.len() - std::mem::size_of::<IntersectionArguments>());
    assert!(
        empty_end.iter().all(|byte| *byte == 0),
        "slot {FRAME_BUFFER_SLOT} is the frame's record, whose end is left empty for `Rays`"
    );
    let mut intersection_arguments = IntersectionArguments::default();
    for (buffer_slot, buffer) in &arguments.buffers {
        intersection_arguments.buffer_addresses[*buffer_slot] = buffer.gpuAddress();
    }
    for (table_id, table) in intersection_arguments
        .function_tables
        .iter_mut()
        .zip(&pipeline.intersection_tables)
    {
        *table_id = unsafe { std::mem::transmute::<MTLResourceID, u64>(table.gpuResourceID()) };
    }
    [used_start, bytemuck::bytes_of(&intersection_arguments)].concat()
}

/// Fills a whole buffer with zeros, on the GPU.
pub fn encode_clear(command: &CommandBuffer, buffer: &GpuBuffer) {
    let encoder = command.blitCommandEncoder().unwrap();
    encoder.fillBuffer_range_value(buffer, objc2_foundation::NSRange::new(0, buffer.length()), 0);
    encoder.endEncoding();
}

/// Cuts a range into blocks of at most `size`, so that no command keeps the GPU for too long. Out: start and end of
/// each.
pub fn split_into_blocks(range: std::ops::Range<usize>, block_length: usize) -> impl Iterator<Item = (usize, usize)> {
    let range_end = range.end;
    range
        .step_by(block_length)
        .map(move |block_start| (block_start, (block_start + block_length).min(range_end)))
}

impl Gpu {
    /// Runs a kernel over `count` threads, in groups of 64, and waits for it. Out: the GPU's ms.
    pub fn run_kernel_and_wait(&self, pipeline: &Pipeline, arguments: &KernelArguments, thread_count: usize) -> f64 {
        let command = self.queue.commandBuffer().unwrap();
        encode_over_grid(
            &command,
            pipeline,
            arguments,
            threads_in_row(thread_count),
            threads_in_row(64),
        );
        crate::profiler::run_and_wait(&command, "compute");
        gpu_ms(&command)
    }
}
