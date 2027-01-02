//! Textures: the scene's images with their smaller copies, the sky, the table of colours, and what the raster writes.
use super::*;

/// The values of an image's pixels, four each, row by row.
pub enum Pixels<'a> {
    Bytes(&'a [u8]),
    /// bytes in sRGB, which the GPU turns to linear light
    SrgbBytes(&'a [u8]),
    HalfFloats(&'a [u16]),
    Floats(&'a [f32]),
}

impl Gpu {
    #[track_caller]
    pub fn new_texture(&self, width: u32, height: u32, pixels: Pixels, has_smaller_copies: bool) -> GpuTexture {
        let (format, pixel_bytes): (_, &[u8]) = match pixels {
            Pixels::Bytes(values) => (MTLPixelFormat::RGBA8Unorm, values),
            Pixels::SrgbBytes(values) => (MTLPixelFormat::RGBA8Unorm_sRGB, values),
            Pixels::HalfFloats(values) => (MTLPixelFormat::RGBA16Float, bytemuck::cast_slice(values)),
            Pixels::Floats(values) => (MTLPixelFormat::RGBA32Float, bytemuck::cast_slice(values)),
        };
        let bytes_of_pixel = match format {
            MTLPixelFormat::RGBA32Float => 16,
            MTLPixelFormat::RGBA16Float => 8,
            _ => 4,
        };
        let (columns, rows) = (width as usize, height as usize);
        assert_eq!(pixel_bytes.len(), columns * rows * bytes_of_pixel);
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format,
                columns,
                rows,
                has_smaller_copies,
            )
        };
        descriptor.setUsage(MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Shared);
        let texture = self.device.newTextureWithDescriptor(&descriptor);
        let texture = texture
            .unwrap_or_else(|| exit_with_error(&format!("no room on the GPU for a picture of {width}x{height}")));
        crate::memory_book::note_texture(&texture, std::panic::Location::caller());
        unsafe {
            texture.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                region_from_origin(columns, rows, 1),
                0,
                pointer_to(pixel_bytes),
                columns * bytes_of_pixel,
            );
        }
        if has_smaller_copies && (width > 1 || height > 1) {
            let command = self.queue.commandBuffer().unwrap();
            let encoder = command.blitCommandEncoder().unwrap();
            encoder.generateMipmapsForTexture(&texture);
            encoder.endEncoding();
            crate::profiler::run_and_wait(&command, "texture mipmaps");
        }
        texture
    }

    /// A cube of `side` pixels each way, of four floats each.
    #[track_caller]
    pub fn new_cube_texture(&self, side_length: u32, values: &[f32]) -> GpuTexture {
        const BYTES_OF_PIXEL: usize = 16;
        let side_length = side_length as usize;
        let descriptor = MTLTextureDescriptor::new();
        descriptor.setTextureType(MTLTextureType::Type3D);
        descriptor.setPixelFormat(MTLPixelFormat::RGBA32Float);
        unsafe {
            descriptor.setWidth(side_length);
            descriptor.setHeight(side_length);
            descriptor.setDepth(side_length);
        }
        descriptor.setUsage(MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Shared);
        let texture = self
            .device
            .newTextureWithDescriptor(&descriptor)
            .unwrap_or_else(|| self.exit_out_of_memory(side_length * side_length * side_length * BYTES_OF_PIXEL));
        crate::memory_book::note_texture(&texture, std::panic::Location::caller());
        unsafe {
            texture.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                region_from_origin(side_length, side_length, side_length),
                0,
                0,
                pointer_to(values),
                side_length * BYTES_OF_PIXEL,
                side_length * side_length * BYTES_OF_PIXEL,
            );
        }
        texture
    }

    /// The number by which the shaders find a texture in a table.
    pub fn resource_id(texture: &GpuTexture) -> u64 {
        unsafe { std::mem::transmute::<MTLResourceID, u64>(texture.gpuResourceID()) }
    }
}

const ORIGIN: MTLOrigin = MTLOrigin { x: 0, y: 0, z: 0 };

fn region_from_origin(width: usize, height: usize, depth: usize) -> MTLRegion {
    MTLRegion {
        origin: ORIGIN,
        size: MTLSize { width, height, depth },
    }
}

/// What the raster writes: object and triangle of each sample's first hit, a layer for each sample; and its depth,
/// which only the raster itself needs.
pub struct RasterTextures {
    pub first_hits: GpuTexture,
    depths: GpuTexture,
}

impl RasterTextures {
    #[track_caller]
    pub fn new(gpu: &Gpu, width: u32, height: u32, sample_count: u32) -> RasterTextures {
        let descriptor = MTLTextureDescriptor::new();
        descriptor.setTextureType(MTLTextureType::Type2DArray);
        descriptor.setPixelFormat(MTLPixelFormat::RG32Uint);
        unsafe {
            descriptor.setWidth(width as usize);
            descriptor.setHeight(height as usize);
            descriptor.setArrayLength(sample_count as usize);
        }
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Private);
        let first_hits = gpu.device.newTextureWithDescriptor(&descriptor).unwrap_or_else(|| {
            exit_with_error(&format!(
                "{width}x{height} with {sample_count} samples at once is more than this GPU takes in one piece: render it \
                 smaller, or in tiles (a camera with shift_x and shift_y for each)"
            ))
        });
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::Depth32Float,
                width as usize,
                height as usize,
                false,
            )
        };
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        descriptor.setStorageMode(MTLStorageMode::Private);
        let depths = gpu.device.newTextureWithDescriptor(&descriptor).unwrap_or_else(|| {
            exit_with_error(&format!(
                "no room on the GPU for a depth picture of {width}x{height}: render it smaller"
            ))
        });
        crate::memory_book::note_texture(&first_hits, std::panic::Location::caller());
        crate::memory_book::note_texture(&depths, std::panic::Location::caller());
        RasterTextures { first_hits, depths }
    }

    /// Makes them the targets of a pass for one sample, which begins with "nothing hit" everywhere, infinitely far
    /// away.
    pub(super) fn attach_to_pass(&self, render_pass: &MTLRenderPassDescriptor, sample_index: usize) {
        const NOTHING_HIT: f64 = u32::MAX as f64;
        let color_attachment = unsafe { render_pass.colorAttachments().objectAtIndexedSubscript(0) };
        color_attachment.setTexture(Some(&self.first_hits));
        color_attachment.setSlice(sample_index);
        color_attachment.setLoadAction(MTLLoadAction::Clear);
        color_attachment.setClearColor(MTLClearColor {
            red: NOTHING_HIT,
            green: 0.0,
            blue: 0.0,
            alpha: 0.0,
        });
        color_attachment.setStoreAction(MTLStoreAction::Store);
        let depth_attachment = render_pass.depthAttachment();
        depth_attachment.setTexture(Some(&self.depths));
        depth_attachment.setLoadAction(MTLLoadAction::Clear);
        depth_attachment.setClearDepth(0.0);
        depth_attachment.setStoreAction(MTLStoreAction::DontCare);
    }

    /// One row of a sample's hits, written into a buffer.
    pub(super) fn copy_row_to_buffer(&self, command: &CommandBuffer, width: usize, destination: &GpuBuffer) {
        const ROW_BYTES: usize = 256;
        let encoder = command.blitCommandEncoder().unwrap();
        unsafe {
            encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &self.first_hits, 0, 0, ORIGIN, thread_grid(width, 1), destination, 0, ROW_BYTES, ROW_BYTES,
            );
        }
        encoder.endEncoding();
    }
}
