//! Writes work for the chip into a command buffer: the raster passes that say what each pixel shows, and one kernel with its buffers, pictures and trees. `check` ends the program when
//! the chip could not finish. Runs many times a picture; `prof.rs` sends the finished command buffer.
use super::*;

/// Ends the program when the GPU did not finish what it was given (out of memory, a fault, too long): the picture would be black or an old one. Called
/// for every command buffer before anything made from it is written; `cmd` has ended.
pub fn check(cmd: &Cmd) {
    if cmd.status() == MTLCommandBufferStatus::Error {
        let why = cmd.error().map_or("no reason given".into(), |e| e.localizedDescription().to_string());
        crate::room::end(&format!("the GPU stopped the work: {why}"));
    }
}

/// The time the GPU took for it.
pub fn gpu_ms(cmd: &Cmd) -> f64 {
    check(cmd);
    (cmd.GPUEndTime() - cmd.GPUStartTime()) * 1e3
}

/// The resources every kernel binds (buffers by index, as in the shaders).
pub struct Bound<'a> {
    pub tlas: &'a Accel,
    pub blas: &'a [Accel],
    pub textures: &'a [Tex],
    pub buffers: Vec<(usize, &'a Buf)>,
    pub bytes: Vec<(usize, &'a [u8])>,
    pub tex_slots: Vec<(usize, &'a Tex)>,
}

pub type Draw = (usize, usize, isize, usize, bool, u32);

/// One raster pass per sample into slice s of `vis`: every draw is (index offset, triangle count, base vertex,
/// object index, whether its hits need the alpha test, the samples that can see it as bits). `vbuf`/`fbuf` are the vertex and fragment buffers by index; `frame` and `samples[s]` go by bytes.
#[allow(clippy::too_many_arguments)]
pub fn encode_vis(gpu: &Gpu, cmd: &Cmd, vis: &Tex, depth: &Tex, idx: &Buf, draws: &[Draw], vbuf: &[(usize, &Buf)], fbuf: &[(usize, &Buf)], textures: &[Tex], frame: &[u8], samples: &[&[u8]]) {
    for (s, sp) in samples.iter().enumerate() {
        if sp.is_empty() {
            continue; // (this frame does not shade that sample)
        }
        let rpd = MTLRenderPassDescriptor::new();
        let ca = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(0) };
        ca.setTexture(Some(vis));
        ca.setSlice(s);
        ca.setLoadAction(MTLLoadAction::Clear);
        ca.setClearColor(MTLClearColor { red: 4294967295.0, green: 0.0, blue: 0.0, alpha: 0.0 });
        ca.setStoreAction(MTLStoreAction::Store);
        let da = rpd.depthAttachment();
        da.setTexture(Some(depth));
        da.setLoadAction(MTLLoadAction::Clear);
        da.setClearDepth(0.0);
        da.setStoreAction(MTLStoreAction::DontCare);
        crate::prof::render_pass(&rpd);
        // Neighbours in the list with one mesh go as one draw of several instances (`instance_id` counts on from the base instance, `primitive_id` begins anew with each: `probe.rs` asks the chip)
        let seen = |d: &Draw| d.5 >> (s % 32) & 1 != 0;
        let like = |a: &Draw, b: &Draw| (a.0, a.1, a.2, a.4) == (b.0, b.1, b.2, b.4) && b.3 == a.3 + 1 && seen(a) == seen(b);
        let one = draws.windows(2).any(|d| like(&d[0], &d[1])) && *gpu.one_draw.get_or_init(|| probe::one_draw(gpu));
        let runs: Vec<&[Draw]> = draws.chunk_by(|a, b| one && like(a, b)).filter(|r| seen(&r[0])).collect();
        let write = |enc: &ProtocolObject<dyn MTLRenderCommandEncoder>, runs: &[&[Draw]]| {
            enc.setDepthStencilState(Some(&gpu.vis_ds));
            enc.setCullMode(MTLCullMode::None);
            enc.setFrontFacingWinding(MTLWinding::CounterClockwise);
            unsafe {
                for (i, b) in vbuf {
                    enc.setVertexBuffer_offset_atIndex(Some(b), 0, *i);
                }
                for (i, b) in fbuf {
                    enc.setFragmentBuffer_offset_atIndex(Some(b), 0, *i);
                }
                enc.setVertexBytes_length_atIndex(NonNull::new(frame.as_ptr() as *mut c_void).unwrap(), frame.len(), 13);
                enc.setVertexBytes_length_atIndex(NonNull::new(sp.as_ptr() as *mut c_void).unwrap(), sp.len(), 14);
            }
            for t in textures {
                enc.useResource_usage_stages(ProtocolObject::from_ref(&**t), MTLResourceUsage::Read, MTLRenderStages::Fragment);
            }
            let mut set = None; // (the order of the draws stays: of two faces at one depth the first one wins)
            for run in runs {
                let (ioff, ntri, bv, k, test, _) = run[0];
                if set != Some(test) {
                    enc.setRenderPipelineState(&gpu.vis_pso[test as usize]);
                    set = Some(test);
                }
                unsafe { enc.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(MTLPrimitiveType::Triangle, ntri * 3, MTLIndexType::UInt32, idx, ioff * 4, run.len(), bv, k) };
            }
            enc.endEncoding();
        };
        write(&cmd.renderCommandEncoderWithDescriptor(&rpd).unwrap(), &runs);
    }
}

pub fn encode(cmd: &Cmd, pso: &Pso, b: &Bound, grid: MTLSize, group: MTLSize) {
    encode_opt(cmd, pso, &[(0, b.tlas)], b, grid, group, None)
}

/// As many threadgroups of 32 as the GPU wrote into `args` at byte `at` (three u32).
pub fn encode_indirect(cmd: &Cmd, pso: &Pso, b: &Bound, args: &Buf, at: usize) {
    let g = MTLSize { width: 32, height: 1, depth: 1 };
    encode_opt(cmd, pso, &[(0, b.tlas)], b, g, g, Some((args, at)))
}

/// The same without an acceleration structure.
pub fn encode_indirect_plain(cmd: &Cmd, pso: &Pso, b: &Bound, args: &Buf, at: usize) {
    let g = MTLSize { width: 32, height: 1, depth: 1 };
    encode_opt(cmd, pso, &[], b, g, g, Some((args, at)))
}

/// A kernel without an acceleration structure (`b.tlas` is not bound).
pub fn encode_plain(cmd: &Cmd, pso: &Pso, b: &Bound, grid: MTLSize, group: MTLSize) {
    encode_opt(cmd, pso, &[], b, grid, group, None)
}

/// A kernel with more acceleration structures than `b.tlas` (which is bound at 0).
pub fn encode_with(cmd: &Cmd, pso: &Pso, b: &Bound, more: &[(usize, &Accel)], grid: MTLSize, group: MTLSize) {
    let all: Vec<(usize, &Accel)> = std::iter::once((0, b.tlas)).chain(more.iter().copied()).collect();
    encode_opt(cmd, pso, &all, b, grid, group, None)
}

fn encode_opt(cmd: &Cmd, pso: &Pso, tlas: &[(usize, &Accel)], b: &Bound, grid: MTLSize, group: MTLSize, indirect: Option<(&Buf, usize)>) {
    crate::book::used(pso.name);
    let enc = crate::prof::encoder(cmd, pso);
    enc.setComputePipelineState(pso);
    unsafe {
        for (i, t) in tlas {
            enc.setAccelerationStructure_atBufferIndex(Some(*t), *i);
        }
        for (i, buf) in &b.buffers {
            enc.setBuffer_offset_atIndex(Some(buf), 0, *i);
        }
        for (i, by) in &b.bytes {
            if *i == FRAME_SLOT && !pso.tables.is_empty() {
                let n = by.len() - std::mem::size_of::<Rays>();
                assert!(by[n..].iter().all(|x| *x == 0), "slot {FRAME_SLOT} is the frame's record, whose end is left empty for `Rays`");
                let mut r = Rays { at: [0; 32], tables: [0; FNS.len()], pad: 0 };
                b.buffers.iter().for_each(|(k, buf)| r.at[*k] = buf.gpuAddress());
                for (id, t) in r.tables.iter_mut().zip(&pso.tables) {
                    *id = std::mem::transmute::<MTLResourceID, u64>(t.gpuResourceID());
                    enc.useResource_usage(ProtocolObject::from_ref(&**t), MTLResourceUsage::Read);
                }
                let all = [&by[..n], bytemuck::bytes_of(&r)].concat();
                enc.setBytes_length_atIndex(NonNull::new(all.as_ptr() as *mut c_void).unwrap(), all.len(), *i);
                continue;
            }
            enc.setBytes_length_atIndex(NonNull::new(by.as_ptr() as *mut c_void).unwrap(), by.len(), *i);
        }
        for (i, t) in &b.tex_slots {
            enc.setTexture_atIndex(Some(t), *i);
        }
    }
    if indirect.is_some() {
        unsafe { enc.setThreadgroupMemoryLength_atIndex(4096, 0) }; // (render_list's 32 samples)
    }
    for a in b.blas {
        enc.useResource_usage(ProtocolObject::from_ref(&**a), MTLResourceUsage::Read);
    }
    for t in b.textures {
        enc.useResource_usage(ProtocolObject::from_ref(&**t), MTLResourceUsage::Read);
    }
    match indirect {
        Some((a, at)) => unsafe { enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(a, at, group) },
        None => enc.dispatchThreads_threadsPerThreadgroup(grid, group),
    }
    enc.endEncoding();
}

/// Fills a whole buffer with zeros, on the GPU.
pub fn clear(cmd: &Cmd, b: &Buf) {
    let e = cmd.blitCommandEncoder().unwrap();
    e.fillBuffer_range_value(b, objc2_foundation::NSRange::new(0, b.length()), 0);
    e.endEncoding();
}
