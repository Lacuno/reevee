//! Memory the chip can read: buffers, pictures with their smaller copies, and `Pool`, buffers that go round from picture to picture.
//! Where the chip has no more room the program ends here with a sentence.
use super::*;

impl Gpu {
    #[track_caller]
    pub fn buffer_from<T: bytemuck::Pod>(&self, data: &[T]) -> Buf {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.is_empty() {
            return self.buffer(16);
        }
        let b = unsafe {
            self.device
                .newBufferWithBytes_length_options(NonNull::new(bytes.as_ptr() as *mut c_void).unwrap(), bytes.len(), MTLResourceOptions::StorageModeShared)
                .unwrap_or_else(|| self.no_room(bytes.len()))
        };
        crate::book::buf(&b, std::panic::Location::caller());
        b
    }

    /// A true limit: said, not a panic.
    pub(super) fn no_room(&self, len: usize) -> ! {
        let gb = |n: usize| n as f64 / (1u64 << 30) as f64;
        stop(&format!("the scene needs {:.2} GB of memory in one piece; this GPU gives up to {:.2} GB, or the Mac's memory is full. Fewer light points help (--texel larger, --cache-budget smaller), or a smaller --res", gb(len), gb(self.device.maxBufferLength())))
    }

    #[track_caller]
    pub fn buffer(&self, len: usize) -> Buf {
        let b = self.device.newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared).unwrap_or_else(|| self.no_room(len));
        crate::book::buf(&b, std::panic::Location::caller());
        b
    }

    /// Asks the driver not to keep these buffers resident any longer: by itself it does so about a second after their last use. (A set that cannot be made changes nothing.)
    pub fn let_go<'a>(&self, bufs: impl Iterator<Item = &'a Buf>) {
        let Ok(set) = self.device.newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new()) else { return };
        bufs.for_each(|b| set.addAllocation(ProtocolObject::from_ref(&**b)));
        set.commit();
        set.endResidency();
    }

    #[track_caller]
    pub fn private_buffer(&self, len: usize) -> Buf {
        let b = self.device.newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModePrivate).unwrap_or_else(|| self.no_room(len));
        crate::book::buf(&b, std::panic::Location::caller());
        b
    }

    pub fn write<T: bytemuck::Pod>(buf: &Buf, data: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        assert!(bytes.len() <= buf.length());
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.contents().as_ptr() as *mut u8, bytes.len()) };
    }

    /// Writes `data` at element offset `at` (counted in T) of a shared buffer.
    pub fn write_at<T: bytemuck::Pod>(buf: &Buf, at: usize, data: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let off = at * std::mem::size_of::<T>();
        assert!(off + bytes.len() <= buf.length());
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (buf.contents().as_ptr() as *mut u8).add(off), bytes.len()) };
    }

    /// A buffer's memory to write into (no command that uses it may be running).
    #[allow(clippy::mut_from_ref)]
    pub fn bytes_mut(buf: &Buf, n: usize) -> &mut [u8] {
        assert!(n <= buf.length());
        unsafe { std::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut u8, n) }
    }
    /// The GPU and the macOS version: a stored cache of another one is not used.
    pub fn machine(&self) -> String {
        format!("{} {}", self.device.name(), std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist").unwrap_or_default())
    }

    pub fn read<T: bytemuck::Pod>(buf: &Buf, n: usize) -> &[T] {
        unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const T, n) }
    }

    /// 2D texture with a full mip chain (mips made by a blit). rgba8 (sRGB or not) or rgba32f.
    #[track_caller]
    pub fn texture2d(&self, w: u32, h: u32, rgba8: Option<&[u8]>, rgbaf: Option<&[f32]>, srgb: bool, mips: bool) -> Tex {
        let (fmt, size) = if rgbaf.is_some() { (MTLPixelFormat::RGBA32Float, 16) } else if srgb { (MTLPixelFormat::RGBA8Unorm_sRGB, 4) } else { (MTLPixelFormat::RGBA8Unorm, 4) };
        self.texture2d_of(w, h, fmt, size, rgbaf.map(bytemuck::cast_slice).or(rgba8), mips)
    }
    /// ... of 16-bit floats, with mips.
    #[track_caller]
    pub fn texture2d_half(&self, w: u32, h: u32, v: &[u16]) -> Tex {
        self.texture2d_of(w, h, MTLPixelFormat::RGBA16Float, 8, Some(bytemuck::cast_slice(v)), true)
    }
    #[track_caller]
    fn texture2d_of(&self, w: u32, h: u32, fmt: MTLPixelFormat, size: usize, data: Option<&[u8]>, mips: bool) -> Tex {
        let d = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(fmt, w as usize, h as usize, mips) };
        d.setUsage(MTLTextureUsage::ShaderRead);
        d.setStorageMode(MTLStorageMode::Shared);
        let t = self.device.newTextureWithDescriptor(&d).unwrap_or_else(|| stop(&format!("no room on the GPU for a picture of {w}x{h}")));
        crate::book::tex(&t, std::panic::Location::caller());
        let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: w as usize, height: h as usize, depth: 1 } };
        unsafe {
            if let Some(b) = data {
                assert_eq!(b.len(), w as usize * h as usize * size);
                t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, NonNull::new(b.as_ptr() as *mut c_void).unwrap(), w as usize * size);
            }
        }
        if mips && (w > 1 || h > 1) {
            let cmd = self.queue.commandBuffer().unwrap();
            let blit = cmd.blitCommandEncoder().unwrap();
            blit.generateMipmapsForTexture(&t);
            blit.endEncoding();
            crate::prof::run(&cmd, "texture mipmaps");
        }
        t
    }

    #[track_caller]
    pub fn texture3d(&self, n: u32, rgbaf: &[f32]) -> Tex {
        let d = MTLTextureDescriptor::new();
        d.setTextureType(MTLTextureType::Type3D);
        d.setPixelFormat(MTLPixelFormat::RGBA32Float);
        unsafe {
            d.setWidth(n as usize);
            d.setHeight(n as usize);
            d.setDepth(n as usize);
        }
        d.setUsage(MTLTextureUsage::ShaderRead);
        d.setStorageMode(MTLStorageMode::Shared);
        let t = self.device.newTextureWithDescriptor(&d).unwrap_or_else(|| self.no_room((n * n * n) as usize * 16));
        crate::book::tex(&t, std::panic::Location::caller());
        let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: n as usize, height: n as usize, depth: n as usize } };
        unsafe {
            t.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(region, 0, 0, NonNull::new(rgbaf.as_ptr() as *mut c_void).unwrap(), n as usize * 16, (n * n) as usize * 16);
        }
        t
    }

    /// Private render targets for the visibility raster: an RG32Uint array (one slice per sample) and a depth.
    #[track_caller]
    pub fn vis_targets(&self, w: u32, h: u32, n: u32) -> (Tex, Tex) {
        let d = MTLTextureDescriptor::new();
        d.setTextureType(MTLTextureType::Type2DArray);
        d.setPixelFormat(MTLPixelFormat::RG32Uint);
        unsafe {
            d.setWidth(w as usize);
            d.setHeight(h as usize);
            d.setArrayLength(n as usize);
        }
        d.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        d.setStorageMode(MTLStorageMode::Private);
        let vis = self.device.newTextureWithDescriptor(&d).unwrap_or_else(|| stop(&format!("{w}x{h} with {n} samples at once is more than this GPU takes in one piece: render it smaller, or in tiles (a camera with shift_x and shift_y for each)")));
        let dd = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(MTLPixelFormat::Depth32Float, w as usize, h as usize, false) };
        dd.setUsage(MTLTextureUsage::RenderTarget);
        dd.setStorageMode(MTLStorageMode::Private);
        let depth = self.device.newTextureWithDescriptor(&dd).unwrap_or_else(|| stop(&format!("no room on the GPU for a depth picture of {w}x{h}: render it smaller")));
        crate::book::tex(&vis, std::panic::Location::caller());
        crate::book::tex(&depth, std::panic::Location::caller());
        (vis, depth)
    }

    pub fn resource_id(t: &Tex) -> u64 {
        let id = t.gpuResourceID();
        unsafe { std::mem::transmute::<MTLResourceID, u64>(id) }
    }
}

/// Buffers of one size that go round: who has done with one drops it, and the next picture gets it. (A new private buffer is zeroed and mapped by the system
/// each time; `--tween` took 150 MB a picture.) What is in it is what its last user left.
pub struct Pool {
    len: usize,
    shared: bool,
    back: Arc<Mutex<Vec<Kept>>>,
}

struct Kept(Buf);

// (Metal's buffers may be used and released from any thread)
unsafe impl Send for Kept {}

pub struct Lent {
    buf: Kept,
    back: Arc<Mutex<Vec<Kept>>>,
}

unsafe impl Sync for Lent {}

impl Pool {
    pub fn new(len: usize, shared: bool) -> Pool {
        Pool { len, shared, back: Default::default() }
    }
    #[track_caller]
    pub fn take(&self, gpu: &Gpu) -> Arc<Lent> {
        let old = self.back.lock().unwrap().pop();
        let buf = old.unwrap_or_else(|| Kept(if self.shared { gpu.buffer(self.len) } else { gpu.private_buffer(self.len) }));
        Arc::new(Lent { buf, back: self.back.clone() })
    }
}

impl Drop for Lent {
    fn drop(&mut self) {
        self.back.lock().unwrap().push(Kept(self.buf.0.clone()));
    }
}

impl std::ops::Deref for Lent {
    type Target = Buf;
    fn deref(&self) -> &Buf {
        &self.buf.0
    }
}

/// Ends the program with a message.
pub(super) fn stop(why: &str) -> ! {
    eprintln!("error: {why}");
    std::process::exit(1)
}

/// The process's memory footprint now (macOS: what Activity Monitor shows as Memory), in MB; 0 when not known.
pub fn footprint_mb() -> f64 {
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
    }
    // rusage_info_v0: a 16 byte uuid, then u64 fields; ri_phys_footprint is the eighth
    let mut b = [0u64; 32];
    let ok = unsafe { proc_pid_rusage(std::process::id() as i32, 0, b.as_mut_ptr()) } == 0;
    if ok { b[2 + 7] as f64 / 1048576.0 } else { 0.0 }
}
