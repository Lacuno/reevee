//! `one_draw`: may several objects go to the raster as one draw of several instances? For that the chip must count a draw's triangles anew for each instance (`primitive_id`) and number
//! the instances on from the base instance. Apple documents the second, not the first (Metal Shading Language Specification of June 2026: "the per-primitive identifier"), so the chip is asked once,
//! with a picture of four pixels: two triangles, shown by the objects 1 and 2. Another answer than expected: each object is a draw of its own, the same picture, only slower.
use super::*;
use crate::types::{Frame, GInst, SampleP};

pub(super) fn one_draw(gpu: &Gpu) -> bool {
    if std::env::var("REEVEE_ONE_DRAW").is_ok_and(|v| v == "0") {
        return false; // (test: as if the chip had answered otherwise)
    }
    // triangle t covers the middle of pixel t; object 2 shows both two pixels further right
    let pos: Vec<[f32; 3]> = (0..2).flat_map(|t| { let x = t as f32 * 0.25 - 0.5; [[x, -2.0, 1.0], [x + 0.25, -2.0, 1.0], [x + 0.125, 2.0, 1.0]] }).collect();
    let at = |x: f32| GInst { m: [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], ..Default::default() };
    let (pos, idx, inst) = (gpu.buffer_from(&pos), gpu.buffer_from(&[0u32, 1, 2, 3, 4, 5]), gpu.buffer_from(&[at(9.0), at(0.0), at(0.5)]));
    let frame = Frame { width: 4, height: 1, clip_start: 0.5, ..bytemuck::Zeroable::zeroed() };
    let eye = SampleP { cam_x: [1.0, 0.0, 0.0, 0.0], cam_y: [0.0, 1.0, 0.0, 0.0], cam_fwd: [0.0, 0.0, 1.0, 0.0], cam_z: [0.0, 0.0, 1.0, 0.0], ..Default::default() };
    let (vis, depth) = gpu.vis_targets(4, 1, 1);
    let out = gpu.buffer(256);
    let cmd = gpu.queue.commandBuffer().unwrap();
    let rpd = MTLRenderPassDescriptor::new();
    let (ca, da) = (unsafe { rpd.colorAttachments().objectAtIndexedSubscript(0) }, rpd.depthAttachment());
    ca.setTexture(Some(&vis));
    ca.setLoadAction(MTLLoadAction::Clear);
    ca.setClearColor(MTLClearColor { red: 4294967295.0, green: 0.0, blue: 0.0, alpha: 0.0 });
    ca.setStoreAction(MTLStoreAction::Store);
    da.setTexture(Some(&depth));
    da.setLoadAction(MTLLoadAction::Clear);
    da.setClearDepth(0.0);
    let enc = cmd.renderCommandEncoderWithDescriptor(&rpd).unwrap();
    enc.setDepthStencilState(Some(&gpu.vis_ds));
    enc.setRenderPipelineState(&gpu.vis_pso[0]);
    unsafe {
        enc.setVertexBuffer_offset_atIndex(Some(&pos), 0, 1);
        enc.setVertexBuffer_offset_atIndex(Some(&inst), 0, 7);
        enc.setVertexBytes_length_atIndex(NonNull::from(&frame).cast(), size_of::<Frame>(), 13);
        enc.setVertexBytes_length_atIndex(NonNull::from(&eye).cast(), size_of::<SampleP>(), 14);
        enc.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(MTLPrimitiveType::Triangle, 6, MTLIndexType::UInt32, &idx, 0, 2, 0, 1);
    }
    enc.endEncoding();
    let blit = cmd.blitCommandEncoder().unwrap();
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            &vis, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, MTLSize { width: 4, height: 1, depth: 1 }, &out, 0, 256, 256);
    }
    blit.endEncoding();
    cmd.commit();
    cmd.waitUntilCompleted();
    check(&cmd);
    let got: &[[u32; 2]] = Gpu::read(&out, 4);
    let good = got == [[1, 0], [1, 1], [2, 0], [2, 1]];
    if !good {
        eprintln!("note: this chip numbers the triangles of several instances in its own way ({got:?}): every object is drawn on its own");
    }
    good
}
