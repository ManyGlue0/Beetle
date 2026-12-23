//! Device and pinned host buffers.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{CudaStream, result, sys};

use crate::Gpu;
use crate::budget::{Budget, Reservation};
use crate::pool::Pool;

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

/// Device memory, addressed by raw pointer. Freed when dropped, after the stream has finished its work. (Waiting for
/// the whole context would spoil a graph that another `Gpu` is recording.)
pub struct DevBuf {
    pub ptr: u64,
    pub bytes: usize,
    pool: Arc<Pool>,
    _reservation: Reservation,
}

impl DevBuf {
    pub(crate) fn new(pool: &Arc<Pool>, budget: &Arc<Budget>, bytes: usize) -> Result<Self> {
        let reservation = budget.reserve(bytes)?;
        Ok(Self { ptr: pool.take(bytes)?, bytes, pool: pool.clone(), _reservation: reservation })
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
        let _ = self.pool.stream.synchronize();
        self.pool.give_back(self.ptr, self.bytes);
    }
}

/// A buffer with a part for each stream, one after the other.
pub struct PerStream {
    buf: DevBuf,
    /// Bytes of a part.
    pub part: usize,
}

impl PerStream {
    pub fn new(gpu: &Gpu, streams: usize, part: usize) -> Result<Self> {
        Ok(Self { buf: gpu.alloc(streams * part)?, part })
    }

    /// The address of a stream's part.
    pub fn of(&self, stream: usize) -> u64 {
        self.buf.at(stream * self.part)
    }

    /// The address of the first part, for the kernels that find each row's.
    pub fn all(&self) -> u64 {
        self.buf.ptr
    }

    /// 4-byte values of a part.
    pub fn stride(&self) -> usize {
        self.part / 4
    }
}

/// Host memory. Pinned (page-locked), the GPU copies to and from it at full PCIe speed, and kernels can use it directly
/// through `dev`.
pub struct HostBuf {
    pub ptr: *mut u8,
    /// Its address for kernels; 0 if it is not pinned.
    pub dev: u64,
    pub bytes: usize,
    /// Set for memory of our own, unset for memory from cuMemHostAlloc.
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
        Self::map(Self { ptr, dev: 0, bytes, own, stream: stream.clone(), _reservation: reservation })
    }

    /// Zeroed memory, pinned if the system lets us: Windows pins only about half of the RAM.
    pub(crate) fn pinned_if_possible(stream: &Arc<CudaStream>, budget: &Arc<Budget>, bytes: usize) -> Result<Self> {
        let reservation = budget.reserve(bytes)?;
        stream.context().bind_to_thread()?;
        let buf = |ptr, own| Self { ptr, dev: 0, bytes, own, stream: stream.clone(), _reservation: reservation };
        if let Ok((ptr, own)) = pin(bytes.max(1)) {
            return Self::map(buf(ptr, own));
        }
        let (ptr, layout) = allocate(bytes.max(1))?;
        Ok(buf(ptr, Some(layout)))
    }

    fn map(mut buf: Self) -> Result<Self> {
        let ptr = buf.ptr;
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
    let (p, layout) = allocate(bytes)?;
    let flags = sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP;
    if let Err(second) = unsafe { sys::cuMemHostRegister_v2(p.cast(), layout.size(), flags) }.result() {
        unsafe { dealloc(p, layout) };
        bail!("pinning {} MiB of RAM failed ({first}, then {second})", bytes >> 20);
    }
    Ok((p, Some(layout)))
}

/// Zeroed memory of our own.
fn allocate(bytes: usize) -> Result<(*mut u8, Layout)> {
    const ALIGN: usize = 1 << 16;
    let layout = Layout::from_size_align(bytes.max(1).next_multiple_of(ALIGN), ALIGN)?;
    // SAFETY: the layout is not empty
    let p = unsafe { alloc_zeroed(layout) };
    ensure!(!p.is_null(), "allocating {} MiB of RAM failed", bytes >> 20);
    Ok((p, layout))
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
                if self.dev != 0 {
                    let _ = sys::cuMemHostUnregister(p);
                }
                dealloc(self.ptr, layout);
            },
        }
    }
}
