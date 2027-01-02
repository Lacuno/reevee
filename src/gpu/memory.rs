//! Buffers: memory that the GPU can read. Where it has no more room the program ends here with a sentence.
use super::*;

impl Gpu {
    /// A buffer that the program can read and write too.
    #[track_caller]
    pub fn new_shared_buffer(&self, byte_count: usize) -> GpuBuffer {
        self.new_buffer_in_mode(byte_count, MTLResourceOptions::StorageModeShared)
    }

    /// A buffer that only the GPU reads and writes.
    #[track_caller]
    pub fn new_private_buffer(&self, byte_count: usize) -> GpuBuffer {
        self.new_buffer_in_mode(byte_count, MTLResourceOptions::StorageModePrivate)
    }

    #[track_caller]
    fn new_buffer_in_mode(&self, byte_count: usize, storage_mode: MTLResourceOptions) -> GpuBuffer {
        const SMALLEST_BYTE_COUNT: usize = 16; // (Metal makes no empty buffers)
        let buffer = self
            .device
            .newBufferWithLength_options(byte_count.max(SMALLEST_BYTE_COUNT), storage_mode)
            .unwrap_or_else(|| self.exit_out_of_memory(byte_count));
        crate::memory_book::note_buffer(&buffer, std::panic::Location::caller());
        buffer
    }

    #[track_caller]
    pub fn new_buffer_with<T: bytemuck::Pod>(&self, values: &[T]) -> GpuBuffer {
        let value_bytes: &[u8] = bytemuck::cast_slice(values);
        if value_bytes.is_empty() {
            return self.new_shared_buffer(0);
        }
        let storage_mode = MTLResourceOptions::StorageModeShared;
        let buffer = unsafe {
            self.device
                .newBufferWithBytes_length_options(pointer_to(value_bytes), value_bytes.len(), storage_mode)
        };
        let buffer = buffer.unwrap_or_else(|| self.exit_out_of_memory(value_bytes.len()));
        crate::memory_book::note_buffer(&buffer, std::panic::Location::caller());
        buffer
    }

    /// A limit that the scene has met: said in plain words, not as a fault of the program.
    pub(super) fn exit_out_of_memory(&self, byte_count: usize) -> ! {
        let in_gigabytes = |byte_count: usize| byte_count as f64 / (1u64 << 30) as f64;
        exit_with_error(&format!(
            "the scene needs {:.2} GB of memory in one piece; this GPU gives up to {:.2} GB, or the Mac's memory is \
             full. Fewer light points help (--texel larger, --cache-budget smaller), or a smaller --res",
            in_gigabytes(byte_count),
            in_gigabytes(self.device.maxBufferLength())
        ))
    }

    /// Asks the driver not to keep these buffers resident any longer: by itself it does so about a second after their
    /// last use. (A set that cannot be made changes nothing.)
    pub fn end_residency<'a>(&self, buffers: impl Iterator<Item = &'a GpuBuffer>) {
        let descriptor = MTLResidencySetDescriptor::new();
        let Ok(residency_set) = self.device.newResidencySetWithDescriptor_error(&descriptor) else {
            return;
        };
        buffers.for_each(|buffer| residency_set.addAllocation(ProtocolObject::from_ref(&**buffer)));
        residency_set.commit();
        residency_set.endResidency();
    }

    pub fn write_buffer<T: bytemuck::Pod>(buffer: &GpuBuffer, values: &[T]) {
        Gpu::write_buffer_at(buffer, 0, values);
    }

    /// Writes `values` from the element `first` on (counted in T).
    pub fn write_buffer_at<T: bytemuck::Pod>(buffer: &GpuBuffer, first_value: usize, values: &[T]) {
        let value_bytes: &[u8] = bytemuck::cast_slice(values);
        let byte_offset = first_value * std::mem::size_of::<T>();
        Gpu::buffer_bytes_mut(buffer, byte_offset + value_bytes.len())[byte_offset..].copy_from_slice(value_bytes);
    }

    /// A buffer's memory to write into (no command that uses it may be running).
    #[allow(clippy::mut_from_ref)]
    pub fn buffer_bytes_mut(buffer: &GpuBuffer, byte_count: usize) -> &mut [u8] {
        assert!(byte_count <= buffer.length());
        unsafe { std::slice::from_raw_parts_mut(buffer.contents().as_ptr() as *mut u8, byte_count) }
    }

    /// The first `count` values (no command that writes them may be running).
    pub fn read_buffer<T: bytemuck::Pod>(buffer: &GpuBuffer, value_count: usize) -> &[T] {
        unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr() as *const T, value_count) }
    }
}

/// Buffers of one size that go round: who has done with one drops it, and the next picture gets it. (A new private
/// buffer is zeroed and mapped by the system each time; `--tween` took 150 MB a picture.) In it is what its last user
/// left.
pub struct BufferPool {
    bytes_per_buffer: usize,
    /// the program reads and writes them too
    is_shared: bool,
    free_buffers: Arc<Mutex<Vec<PooledBuffer>>>,
}

struct PooledBuffer(GpuBuffer);

// SAFETY: Metal's buffers may be used and released from any thread
unsafe impl Send for PooledBuffer {}
unsafe impl Sync for PooledBuffer {}

/// A buffer of a pool, which it goes back to when it is dropped.
pub struct LentBuffer {
    buffer: PooledBuffer,
    free_buffers: Arc<Mutex<Vec<PooledBuffer>>>,
}

impl BufferPool {
    pub fn new(bytes_per_buffer: usize, is_shared: bool) -> BufferPool {
        BufferPool {
            bytes_per_buffer,
            is_shared,
            free_buffers: Default::default(),
        }
    }

    #[track_caller]
    pub fn take_buffer(&self, gpu: &Gpu) -> Arc<LentBuffer> {
        let free_buffer = self.free_buffers.lock().unwrap().pop();
        let buffer = match free_buffer {
            Some(buffer) => buffer,
            None if self.is_shared => PooledBuffer(gpu.new_shared_buffer(self.bytes_per_buffer)),
            None => PooledBuffer(gpu.new_private_buffer(self.bytes_per_buffer)),
        };
        Arc::new(LentBuffer {
            buffer,
            free_buffers: self.free_buffers.clone(),
        })
    }
}

impl Drop for LentBuffer {
    fn drop(&mut self) {
        self.free_buffers
            .lock()
            .unwrap()
            .push(PooledBuffer(self.buffer.0.clone()));
    }
}

impl std::ops::Deref for LentBuffer {
    type Target = GpuBuffer;
    fn deref(&self) -> &GpuBuffer {
        &self.buffer.0
    }
}

/// The memory that the process takes now (what macOS's Activity Monitor shows), in MB; 0 when not known.
pub fn footprint_mb() -> f64 {
    unsafe extern "C" {
        fn proc_pid_rusage(process: i32, version: i32, usage_fields: *mut u64) -> i32;
    }
    // rusage_info_v0: an id of 16 bytes, then numbers of 8 bytes; the eighth is ri_phys_footprint
    const FOOTPRINT_FIELD: usize = 2 + 7;
    let mut usage_fields = [0u64; 32];
    let is_known = unsafe { proc_pid_rusage(std::process::id() as i32, 0, usage_fields.as_mut_ptr()) } == 0;
    if is_known {
        usage_fields[FOOTPRINT_FIELD] as f64 / 1048576.0
    } else {
        0.0
    }
}
