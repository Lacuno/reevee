//! Thin Metal layer (objc2-metal): device, buffers, textures, acceleration structures, compute dispatch.
mod later;
mod device;
mod mem;
mod accel;
mod encode;
mod probe;
pub(crate) use later::*;
pub(crate) use device::*;
pub(crate) use mem::*;
pub(crate) use accel::*;
pub(crate) use encode::*;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::*;
use std::ffi::c_void;
use std::cell::OnceCell;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex};

const METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/reevee.metallib"));

pub type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type Tex = Retained<ProtocolObject<dyn MTLTexture>>;
pub type Accel = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;
/// A compute pipeline and the tables of its intersection functions (`FNS`; none: the kernel sends no such rays).
/// These functions replace the shaders' intersection queries. A kernel that merely contains a query is slower in all its rays (a test shot's pictures 21 %).
pub struct Pso {
    pub pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    tables: Vec<Retained<ProtocolObject<dyn MTLIntersectionFunctionTable>>>,
    name: &'static str,
}
impl std::ops::Deref for Pso {
    type Target = ProtocolObject<dyn MTLComputePipelineState>;
    fn deref(&self) -> &Self::Target {
        &self.pso
    }
}
/// The intersection functions of the shaders, one table each, in the order of `Rays` there.
/// kernels that trace nothing
const NO_RAYS: [&str; 24] = ["mirror_mean", "cache_add", "cache_fill", "lamps_ask", "lamps_sum", "cache_combine", "cache_copy", "cache_mix", "cache_lamps", "quick_decide", "lean_plan", "lean_look", "lean_join", "late_ask", "layers_sum", "lean_sum", "lean_lamps", "tween", "tween_test", "tween_mask_x", "tween_mask_y", "tween_keep", "tween_lin", "tween_half"];
const FNS: [&str; 7] = ["fn_tie", "fn_pane", "fn_skin", "fn_lift", "fn_solid", "fn_thru", "fn_via"];
/// The first so many are linked into every kernel that traces, the others into `tween_seen` alone (each function linked costs time to compile).
const FNS_ALL: usize = 5;
/// What `encode_opt` adds behind the frame's record for those functions (`Rays`): the bound buffers' addresses by slot, the tables.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Rays {
    at: [u64; 32],
    tables: [u64; FNS.len()],
    pad: u64,
}
pub const FRAME_SLOT: usize = 13;
pub type Cmd = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// --lean
/// The shot has probably lamps with a buffer of their own: `cache_own` is begun at the start instead of `cache` (else each is made when it is asked for).
pub static OWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static LEAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// --tween: its kernels are begun at the start like the others (before, each shot waited for them in its first two pictures: 200 s of a finished film's 2,028)
pub static TWEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// ... and with --exr, which needs two more of them
pub static TWEEN_EXR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

