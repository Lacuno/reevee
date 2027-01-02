//! A thin layer over Metal: the device, its memory, the kernels, the ray structures, and how work is handed over.
mod device;
mod encode;
mod later;
mod library;
mod memory;
mod pipelines;
mod probe;
mod ray_structures;
mod textures;
pub(crate) use device::*;
pub(crate) use encode::*;
pub(crate) use later::*;
pub(crate) use library::*;
pub(crate) use memory::*;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::*;
pub(crate) use pipelines::*;
pub(crate) use ray_structures::*;
use std::cell::OnceCell;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex};
pub(crate) use textures::*;

pub type GpuBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type GpuTexture = Retained<ProtocolObject<dyn MTLTexture>>;
/// A tree that rays are traced through.
pub type RayStructure = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;
/// Work written down for the GPU, sent off as one.
pub type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// So many threads in one row: one for each light point, ray or list entry.
pub fn threads_in_row(width: usize) -> MTLSize {
    thread_grid(width, 1)
}

/// One thread for each pixel of a picture, or the size of one group of them.
pub fn thread_grid(width: usize, height: usize) -> MTLSize {
    MTLSize {
        width,
        height,
        depth: 1,
    }
}
