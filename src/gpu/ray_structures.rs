//! The structures that rays are traced through (Metal's acceleration structures): one for each mesh or group of meshes,
//! built once, and one over all placed objects, built for every picture in which something moved.
use super::*;

/// A mesh's triangles in the buffers of vertices and indices.
#[derive(Clone, Copy, Default)]
pub struct Geometry {
    pub first_vertex: usize,
    pub first_index: usize,
    pub triangle_count: usize,
}

/// A placed structure: MTLAccelerationStructureInstanceDescriptor, 64 bytes.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PlacedStructure {
    /// four columns
    pub transform: [[f32; 3]; 4],
    pub options: u32,
    /// which rays meet it
    pub ray_mask: u32,
    pub function_table_offset: u32,
    /// its place in the list of structures
    pub structure_index: u32,
}

/// The options of a placed structure with this ray mask: no culling, and every triangle stops a ray, but for panes,
/// where a shadow ray calls the shader (`transmittance` there). (Metal's default winding is Blender's front)
pub fn options_for_ray_mask(ray_mask: u32) -> u32 {
    const NO_CULLING: u32 = 1;
    const OPAQUE: u32 = 4;
    const NOT_OPAQUE: u32 = 8;
    const PANE_RAYS: u32 = 8;
    NO_CULLING | if ray_mask & PANE_RAYS != 0 { NOT_OPAQUE } else { OPAQUE }
}

const MEGABYTE: f64 = 1048576.0;

impl Gpu {
    /// A structure per group of geometries (the shaders' geometry_id is the place in the group). `compacts`: Metal
    /// builds into room for the worst case; the structure is then copied into as much as it takes. Out: also the GPU's
    /// ms.
    #[track_caller]
    pub fn build_structures(
        &self,
        positions: &GpuBuffer,
        indices: &GpuBuffer,
        geometry_groups: &[Vec<Geometry>],
        compacts_result: bool,
    ) -> (Vec<RayStructure>, f64) {
        let caller = std::panic::Location::caller();
        // the pool frees the scratch memory now (without one, Metal's autoreleased objects stay until the program ends)
        let (structures, gpu_ms) = objc2::rc::autoreleasepool(|_| {
            let (structures, total_byte_count, mut gpu_ms) =
                self.build_at_full_size(positions, indices, geometry_groups);
            let may_compact = std::env::var("REEVEE_COMPACT").map_or(true, |setting| setting != "0");
            if !(compacts_result && may_compact && !structures.is_empty()) {
                return (structures, gpu_ms);
            }
            let (compacted, compacting_ms) = self.compact_structures(&structures, total_byte_count);
            gpu_ms += compacting_ms;
            (compacted, gpu_ms)
        });
        structures
            .iter()
            .for_each(|structure| crate::memory_book::note_structure(structure, caller));
        (structures, gpu_ms)
    }

    /// Out: the structures, their sizes in bytes together, and the GPU's ms.
    fn build_at_full_size(
        &self,
        positions: &GpuBuffer,
        indices: &GpuBuffer,
        geometry_groups: &[Vec<Geometry>],
    ) -> (Vec<RayStructure>, usize, f64) {
        // an empty mesh gets a stand-in (no instance uses it; its place in the list must exist)
        let all_geometries = geometry_groups.iter().flatten();
        let filled_geometry = all_geometries.clone().find(|geometry| geometry.triangle_count > 0);
        let filled_geometry = filled_geometry.copied().unwrap_or_default();
        let stand_in_geometry = Geometry {
            triangle_count: filled_geometry.triangle_count.min(1),
            ..filled_geometry
        };
        let descriptors: Vec<_> = geometry_groups
            .iter()
            .map(|geometry_group| {
                let geometries = geometry_group
                    .iter()
                    .map(|geometry| {
                        if geometry.triangle_count == 0 {
                            &stand_in_geometry
                        } else {
                            geometry
                        }
                    })
                    .map(|geometry| geometry_descriptor(positions, indices, geometry));
                structure_descriptor(&geometries.collect::<Vec<_>>())
            })
            .collect();
        let structure_sizes: Vec<_> = descriptors
            .iter()
            .map(|descriptor| self.device.accelerationStructureSizesWithDescriptor(descriptor))
            .collect();
        let scratch_bytes_of = |structure_sizes: &MTLAccelerationStructureSizes| {
            structure_sizes.buildScratchBufferSize.next_multiple_of(256)
        };
        let scratch_buffer = self.new_private_buffer(structure_sizes.iter().map(scratch_bytes_of).sum());
        let command = self.queue.commandBuffer().unwrap();
        let encoder = command.accelerationStructureCommandEncoder().unwrap();
        let mut scratch_offset = 0;
        let structures = descriptors
            .iter()
            .zip(&structure_sizes)
            .map(|(descriptor, structure_sizes)| {
                let structure = self.new_structure(structure_sizes.accelerationStructureSize);
                encoder.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                    &structure,
                    descriptor,
                    &scratch_buffer,
                    scratch_offset,
                );
                scratch_offset += scratch_bytes_of(structure_sizes);
                structure
            })
            .collect();
        encoder.endEncoding();
        crate::profiler::run_and_wait(&command, "BLAS build");
        let total_byte_count = structure_sizes
            .iter()
            .map(|structure_sizes| structure_sizes.accelerationStructureSize)
            .sum();
        (structures, total_byte_count, gpu_ms(&command))
    }

    fn compact_structures(&self, structures: &[RayStructure], bytes_before: usize) -> (Vec<RayStructure>, f64) {
        let compacted_sizes = self.new_shared_buffer(structures.len() * 4);
        let size_command = self.queue.commandBuffer().unwrap();
        let encoder = size_command.accelerationStructureCommandEncoder().unwrap();
        for (structure_index, structure) in structures.iter().enumerate() {
            encoder.writeCompactedAccelerationStructureSize_toBuffer_offset(
                structure,
                &compacted_sizes,
                structure_index * 4,
            );
        }
        encoder.endEncoding();
        crate::profiler::run_and_wait(&size_command, "BLAS build");
        let compacted_sizes: &[u32] = Gpu::read_buffer(&compacted_sizes, structures.len());
        let copy_command = self.queue.commandBuffer().unwrap();
        let encoder = copy_command.accelerationStructureCommandEncoder().unwrap();
        let compacted_structure = structures
            .iter()
            .zip(compacted_sizes)
            .map(|(structure, &byte_count)| {
                let compacted_structure = self.new_structure(byte_count as usize);
                encoder.copyAndCompactAccelerationStructure_toAccelerationStructure(structure, &compacted_structure);
                compacted_structure
            })
            .collect();
        encoder.endEncoding();
        crate::profiler::run_and_wait(&copy_command, "BLAS build");
        if crate::memory_book::detail_level() > 0 {
            eprintln!(
                "compacted: {} structures, {:.1} -> {:.1} MB, {:.1} ms GPU",
                structures.len(),
                bytes_before as f64 / MEGABYTE,
                compacted_sizes.iter().map(|&byte_count| byte_count as f64).sum::<f64>() / MEGABYTE,
                gpu_ms(&copy_command)
            );
        }
        (compacted_structure, gpu_ms(&size_command) + gpu_ms(&copy_command))
    }

    fn new_structure(&self, byte_count: usize) -> RayStructure {
        self.device
            .newAccelerationStructureWithSize(byte_count)
            .unwrap_or_else(|| self.exit_out_of_memory(byte_count))
    }

    /// One structure over `count` placed ones. Its commands are sent, not waited for.
    #[track_caller]
    pub fn build_top_structure(
        &self,
        structures: &[RayStructure],
        placed_structure_buffer: &GpuBuffer,
        placed_count: usize,
    ) -> RayStructure {
        let caller = std::panic::Location::caller();
        let top_structure = objc2::rc::autoreleasepool(|_| {
            let descriptor = MTLInstanceAccelerationStructureDescriptor::descriptor();
            descriptor.setInstancedAccelerationStructures(Some(&NSArray::from_retained_slice(structures)));
            descriptor.setInstanceCount(placed_count);
            descriptor.setInstanceDescriptorBuffer(Some(placed_structure_buffer));
            descriptor.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::Default);
            let structure_sizes = self.device.accelerationStructureSizesWithDescriptor(&descriptor);
            let scratch_buffer = self.new_private_buffer(structure_sizes.buildScratchBufferSize);
            let top_structure = self.new_structure(structure_sizes.accelerationStructureSize);
            let command = self.queue.commandBuffer().unwrap();
            let encoder = command.accelerationStructureCommandEncoder().unwrap();
            encoder.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                &top_structure,
                &descriptor,
                &scratch_buffer,
                0,
            );
            encoder.endEncoding();
            crate::profiler::send_to_gpu_and_keep(
                &command,
                "TLAS build",
                vec![placed_structure_buffer.clone(), scratch_buffer],
            );
            top_structure
        });
        crate::memory_book::note_structure(&top_structure, caller);
        top_structure
    }
}

fn geometry_descriptor(
    positions: &GpuBuffer,
    indices: &GpuBuffer,
    geometry: &Geometry,
) -> Retained<MTLAccelerationStructureGeometryDescriptor> {
    const BYTES_OF_POSITION: usize = 12;
    let descriptor = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
    descriptor.setVertexBuffer(Some(positions));
    descriptor.setVertexFormat(MTLAttributeFormat::Float3);
    descriptor.setIndexBuffer(Some(indices));
    descriptor.setIndexType(MTLIndexType::UInt32);
    descriptor.setOpaque(true);
    // (`pass_pane` sums and `count_ways_in` counts: once per triangle)
    descriptor.setAllowDuplicateIntersectionFunctionInvocation(false);
    unsafe {
        descriptor.setVertexBufferOffset(geometry.first_vertex * BYTES_OF_POSITION);
        descriptor.setVertexStride(BYTES_OF_POSITION);
        descriptor.setIndexBufferOffset(geometry.first_index * 4);
        descriptor.setTriangleCount(geometry.triangle_count);
    }
    Retained::into_super(descriptor)
}

fn structure_descriptor(
    geometries: &[Retained<MTLAccelerationStructureGeometryDescriptor>],
) -> Retained<MTLPrimitiveAccelerationStructureDescriptor> {
    let descriptor = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
    descriptor.setGeometryDescriptors(Some(&NSArray::from_retained_slice(geometries)));
    descriptor.setUsage(if std::env::var("REEVEE_AS_DEFAULT").is_ok() {
        MTLAccelerationStructureUsage::None
    } else {
        MTLAccelerationStructureUsage::PreferFastIntersection
    });
    descriptor
}
