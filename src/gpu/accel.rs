//! The trees that rays are traced through: one for each mesh or group of meshes (BLAS), and one over all placed objects (TLAS). In: buffers of corners and triangles, or a table of objects.
//! The meshes' trees are built once, the objects' tree for every picture in which something moved.
use super::*;

/// Matches MTLAccelerationStructureInstanceDescriptor (Default type, 64 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstDesc {
    pub transform: [[f32; 3]; 4], // column-major 4x3 (MTLPackedFloat4x3)
    pub options: u32,
    pub mask: u32,
    pub ift_offset: u32,
    pub as_index: u32,
}

/// An instance's options for its ray mask: a shadow ray calls the shader for panes only (mask bit 8), any other triangle stops it (shaders, `transmittance`).
pub fn as_options(mask: u32) -> u32 {
    if mask & 8 != 0 { 1 | 8 } else { AS_OPTIONS }
}

const AS_OPTIONS: u32 = 1 | 4; // no culling, opaque; Metal's default winding = Blender's front (tested on the test scene)

impl Gpu {
    /// One primitive acceleration structure per mesh (one triangle geometry each), built in one command buffer.
    /// Returns the structures and the GPU time in ms.
    #[track_caller]
    pub fn build_blas(&self, pos: &Buf, idx: &Buf, meshes: &[(usize, usize, usize)]) -> (Vec<Accel>, f64) {
        let groups: Vec<Vec<(usize, usize, usize)>> = meshes.iter().map(|m| vec![*m]).collect();
        self.build_blas_groups(pos, idx, &groups, true)
    }

    /// One BLAS per group; a group's entries become its geometries (geometry_id = entry index).
    /// Entry: (vertex offset in vertices, index offset in u32, triangle count).
    #[track_caller]
    pub fn build_blas_groups(&self, pos: &Buf, idx: &Buf, groups: &[Vec<(usize, usize, usize)>], squeeze: bool) -> (Vec<Accel>, f64) {
        // the pool frees the scratch memory now (without one, Metal's autoreleased objects stay until the program ends)
        let at = std::panic::Location::caller();
        let r = objc2::rc::autoreleasepool(|_| self.build_blas_groups_inner(pos, idx, groups, squeeze));
        r.0.iter().for_each(|a| crate::book::accel(a, at));
        r
    }

    fn build_blas_groups_inner(&self, pos: &Buf, idx: &Buf, groups: &[Vec<(usize, usize, usize)>], squeeze: bool) -> (Vec<Accel>, f64) {
        let mut descs = Vec::new();
        let mut scratch_total = 0usize;
        let mut plan = Vec::new();
        let first_ok = groups.iter().flatten().find(|m| m.2 > 0).copied().unwrap_or((0, 0, 0));
        for grp in groups {
          let mut geos = Vec::new();
          for &(vo, io, nt) in grp {
            // an empty mesh gets a stand-in (no instance uses it; the array index must exist)
            let (vo, io, nt) = if nt == 0 { (first_ok.0, first_ok.1, first_ok.2.min(1)) } else { (vo, io, nt) };
            let geo = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
            geo.setVertexBuffer(Some(pos));
            geo.setVertexFormat(MTLAttributeFormat::Float3);
            geo.setIndexBuffer(Some(idx));
            geo.setIndexType(MTLIndexType::UInt32);
            geo.setOpaque(true);
            geo.setAllowDuplicateIntersectionFunctionInvocation(false); // `fn_pane` sums and `fn_lift` counts: once per triangle
            unsafe {
                geo.setVertexBufferOffset(vo * 12);
                geo.setVertexStride(12);
                geo.setIndexBufferOffset(io * 4);
                geo.setTriangleCount(nt);
            }
            geos.push(Retained::into_super(geo));
          }
            let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
            let arr = NSArray::from_retained_slice(&geos);
            desc.setGeometryDescriptors(Some(&arr));
            desc.setUsage(if std::env::var("REEVEE_AS_DEFAULT").is_ok() { MTLAccelerationStructureUsage::None } else { MTLAccelerationStructureUsage::PreferFastIntersection });
            let sizes = self.device.accelerationStructureSizesWithDescriptor(&desc);
            let off = scratch_total;
            scratch_total += (sizes.buildScratchBufferSize + 255) & !255;
            plan.push((sizes.accelerationStructureSize, off));
            descs.push(desc);
        }
        let mut out = Vec::new();
        let scratch = self.private_buffer(scratch_total);
        let cmd = self.queue.commandBuffer().unwrap();
        let enc = cmd.accelerationStructureCommandEncoder().unwrap();
        for (desc, (size, off)) in descs.iter().zip(plan.iter()) {
            let a = self.device.newAccelerationStructureWithSize(*size).unwrap_or_else(|| self.no_room(*size));
            enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&a, desc, &scratch, *off);
            out.push(a);
        }
        enc.endEncoding();
        // Metal builds into room for the worst case; the same tree is copied into as much as it takes
        let sizes = self.buffer(out.len() * 4);
        let squeeze = squeeze && !out.is_empty() && std::env::var("REEVEE_COMPACT").map_or(true, |v| v != "0");
        if squeeze {
            let enc = cmd.accelerationStructureCommandEncoder().unwrap();
            for (i, a) in out.iter().enumerate() {
                enc.writeCompactedAccelerationStructureSize_toBuffer_offset(a, &sizes, i * 4);
            }
            enc.endEncoding();
        }
        crate::prof::run(&cmd, "BLAS build");
        let mut ms = gpu_ms(&cmd);
        drop(scratch);
        if squeeze {
            let was: usize = plan.iter().map(|p| p.0).sum();
            let sizes: &[u32] = Gpu::read(&sizes, out.len());
            let cmd = self.queue.commandBuffer().unwrap();
            let enc = cmd.accelerationStructureCommandEncoder().unwrap();
            let small: Vec<Accel> = out.iter().zip(sizes).map(|(a, &n)| {
                let b = self.device.newAccelerationStructureWithSize(n as usize).unwrap_or_else(|| self.no_room(n as usize));
                enc.copyAndCompactAccelerationStructure_toAccelerationStructure(a, &b);
                b
            }).collect();
            enc.endEncoding();
            crate::prof::run(&cmd, "BLAS build");
            ms += gpu_ms(&cmd);
            if crate::book::level() > 0 {
                eprintln!("compacted: {} structures, {:.1} -> {:.1} MB, {:.1} ms GPU", out.len(), was as f64 / 1048576.0, sizes.iter().map(|&n| n as f64).sum::<f64>() / 1048576.0, gpu_ms(&cmd));
            }
            out = small;
        }
        (out, ms)
    }

    /// (sent, not waited for: `prof::send`)
    #[track_caller]
    pub fn build_tlas(&self, blas: &[Accel], inst: &Buf, count: usize) -> Accel {
        let at = std::panic::Location::caller();
        let r = objc2::rc::autoreleasepool(|_| self.build_tlas_inner(blas, inst, count));
        crate::book::accel(&r, at);
        r
    }

    fn build_tlas_inner(&self, blas: &[Accel], inst: &Buf, count: usize) -> Accel {
        let desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
        let arr = NSArray::from_retained_slice(blas);
        desc.setInstancedAccelerationStructures(Some(&arr));
        desc.setInstanceCount(count);
        desc.setInstanceDescriptorBuffer(Some(inst));
        desc.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::Default);
        let sizes = self.device.accelerationStructureSizesWithDescriptor(&desc);
        let scratch = self.private_buffer(sizes.buildScratchBufferSize);
        let a = self.device.newAccelerationStructureWithSize(sizes.accelerationStructureSize).unwrap_or_else(|| self.no_room(sizes.accelerationStructureSize));
        let cmd = self.queue.commandBuffer().unwrap();
        let enc = cmd.accelerationStructureCommandEncoder().unwrap();
        enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&a, &desc, &scratch, 0);
        enc.endEncoding();
        crate::prof::send_with(&cmd, "TLAS build", vec![inst.clone(), scratch]);
        a
    }
}
