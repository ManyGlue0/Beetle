//! Work beside the launches: functions the CPU runs in their order, and copies that run at the same time.

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaEvent, CudaStream, result, sys};

use crate::{Gpu, HostBuf};

/// A function the CPU runs between launches.
pub struct HostFn(Box<Inner>);

struct Inner {
    run: Box<dyn Fn() + Send + Sync>,
    panicked: AtomicBool,
}

impl HostFn {
    pub fn new(run: impl Fn() + Send + Sync + 'static) -> Self {
        Self(Box::new(Inner { run: Box::new(run), panicked: AtomicBool::new(false) }))
    }

    /// Whether it has panicked since this was last asked. The GPU goes on after that.
    pub fn panicked(&self) -> bool {
        self.0.panicked.swap(false, Ordering::AcqRel)
    }
}

unsafe extern "C" fn call(inner: *mut c_void) {
    // SAFETY: `launch_host` was promised that it still exists
    let inner = unsafe { &*inner.cast::<Inner>() };
    if catch_unwind(AssertUnwindSafe(&inner.run)).is_err() {
        inner.panicked.store(true, Ordering::Release);
    }
}

/// Copies from pinned memory that run while the GPU computes. There can be one at a time.
pub struct SideCopy {
    stream: Arc<CudaStream>,
    free: CudaEvent,
    done: CudaEvent,
}

impl Gpu {
    /// Let the CPU run `f` after the work queued so far; later work waits for it. It can be recorded too.
    ///
    /// # Safety
    /// `f` must not be dropped before this work, or a graph it is recorded in, is done, and it must not use the GPU.
    pub unsafe fn launch_host(&self, f: &HostFn) -> Result<()> {
        self.ctx.bind_to_thread()?;
        let data = std::ptr::from_ref(&*f.0).cast_mut().cast();
        unsafe { sys::cuLaunchHostFunc(self.stream.cu_stream(), Some(call), data) }
            .result()
            .context("queueing work for the CPU")
    }

    pub fn side_copy(&self) -> Result<SideCopy> {
        let event = || self.ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING));
        Ok(SideCopy { stream: self.ctx.new_stream()?, free: event()?, done: event()? })
    }

    /// Copy the first `bytes` bytes of pinned memory to the device, in order with the launches. The memory must not
    /// change before that is done.
    pub fn copy_pinned(&self, dst: u64, src: &HostBuf, bytes: usize) -> Result<()> {
        self.not_recording()?;
        copy(&self.stream, dst, src, bytes)
    }
}

fn copy(stream: &CudaStream, dst: u64, src: &HostBuf, bytes: usize) -> Result<()> {
    ensure!(bytes <= src.bytes, "{bytes} bytes of a buffer of {}", src.bytes);
    stream.context().bind_to_thread()?;
    // SAFETY: the buffer is that long
    let data = unsafe { std::slice::from_raw_parts(src.ptr, bytes) };
    Ok(unsafe { result::memcpy_htod_async(dst, data, stream.cu_stream()) }?)
}

impl SideCopy {
    /// Start to copy as soon as the GPU has done what is queued now.
    pub fn start(&self, gpu: &Gpu, dst: u64, src: &HostBuf, bytes: usize) -> Result<()> {
        gpu.not_recording()?;
        self.free.record(&gpu.stream)?;
        self.stream.wait(&self.free)?;
        copy(&self.stream, dst, src, bytes)?;
        Ok(self.done.record(&self.stream)?)
    }

    /// Let the launches from now on wait for the copy.
    pub fn wait(&self, gpu: &Gpu) -> Result<()> {
        gpu.not_recording()?;
        Ok(gpu.stream.wait(&self.done)?)
    }
}

impl Drop for SideCopy {
    fn drop(&mut self) {
        // nothing useful can be done about an error here
        let _ = self.stream.synchronize();
    }
}
