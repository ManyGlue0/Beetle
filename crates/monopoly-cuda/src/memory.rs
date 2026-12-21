//! Device and pinned host buffers.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{CudaStream, result, sys};

use crate::budget::{Budget, Reservation};

/// Types without padding for which every bit pattern is a value.
///
/// # Safety
/// The type must be exactly that.
pub unsafe trait Plain: Copy + Default + 'static {}
macro_rules! plain {
    ($($t:ty)*) => { $(unsafe impl Plain for $t {})* };
}
plain!(u8 i8 u16 i16 u32 i32 u64 i64 f32 f64);

pub fn as_bytes<T: Plain>(v: &[T]) -> &[u8] {
    // SAFETY: Plain types have no padding
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

/// Device memory, addressed by raw pointer. Freed when dropped, after the stream has finished its work. (Waiting for the
/// whole context would spoil a graph that another `Gpu` is recording.)
pub struct DevBuf {
    pub ptr: u64,
    pub bytes: usize,
    stream: Arc<CudaStream>,
    _reservation: Reservation,
}

impl DevBuf {
    pub(crate) fn new(stream: &Arc<CudaStream>, budget: &Arc<Budget>, bytes: usize) -> Result<Self> {
        let reservation = budget.reserve(bytes)?;
        stream.context().bind_to_thread()?;
        let ptr = unsafe { result::malloc_sync(bytes.max(1)) }
            .with_context(|| format!("allocating {} MiB of VRAM", bytes >> 20))?;
        Ok(Self { ptr, bytes, stream: stream.clone(), _reservation: reservation })
    }

    /// The address `offset` bytes into the buffer.
    pub fn at(&self, offset: usize) -> u64 {
        assert!(offset <= self.bytes, "offset {offset} is past a buffer of {} bytes", self.bytes);
        self.ptr + offset as u64
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        // nothing useful can be done about an error here
        let _ = self.stream.synchronize();
        let _ = unsafe { result::free_sync(self.ptr) };
    }
}

/// Pinned (page-locked) host memory: the GPU copies to and from it at full PCIe speed, and kernels can use it directly
/// through `dev`.
pub struct HostBuf {
    pub ptr: *mut u8,
    /// Its address for kernels.
    pub dev: u64,
    pub bytes: usize,
    /// Set for memory of our own registered with the driver, unset for memory from cuMemHostAlloc.
    own: Option<Layout>,
    stream: Arc<CudaStream>,
    _reservation: Reservation,
}

// SAFETY: plain memory; reads and writes through `ptr` are up to the user of the buffer
unsafe impl Send for HostBuf {}
unsafe impl Sync for HostBuf {}

impl HostBuf {
    /// Zeroed memory.
    pub(crate) fn new(stream: &Arc<CudaStream>, budget: &Arc<Budget>, bytes: usize) -> Result<Self> {
        let reservation = budget.reserve(bytes)?;
        stream.context().bind_to_thread()?;
        let (ptr, own) = pin(bytes.max(1))?;
        let mut buf = Self { ptr, dev: 0, bytes, own, stream: stream.clone(), _reservation: reservation };
        unsafe { sys::cuMemHostGetDevicePointer_v2(&mut buf.dev, ptr.cast(), 0) }
            .result()
            .context("mapping pinned memory for the GPU")?;
        Ok(buf)
    }
}

fn pin(bytes: usize) -> Result<(*mut u8, Option<Layout>)> {
    let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
    let first = match unsafe { result::malloc_host(bytes, flags) } {
        Ok(p) => {
            unsafe { std::ptr::write_bytes(p.cast::<u8>(), 0, bytes) };
            return Ok((p.cast(), None));
        }
        Err(e) => e,
    };
    // On Windows cuMemHostAlloc now and then fails with CUDA_ERROR_ALREADY_MAPPED and keeps failing. Pinning memory of
    // our own still works then.
    const ALIGN: usize = 1 << 16;
    let layout = Layout::from_size_align(bytes.next_multiple_of(ALIGN), ALIGN)?;
    let p = unsafe { alloc_zeroed(layout) };
    ensure!(!p.is_null(), "allocating {} MiB of RAM failed", bytes >> 20);
    let flags = sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP;
    if let Err(second) = unsafe { sys::cuMemHostRegister_v2(p.cast(), layout.size(), flags) }.result() {
        unsafe { dealloc(p, layout) };
        bail!("pinning {} MiB of RAM failed ({first}, then {second})", bytes >> 20);
    }
    Ok((p, Some(layout)))
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        let p: *mut c_void = self.ptr.cast();
        match self.own {
            None => {
                let _ = unsafe { result::free_host(p) };
            }
            Some(layout) => unsafe {
                let _ = sys::cuMemHostUnregister(p);
                dealloc(self.ptr, layout);
            },
        }
    }
}
