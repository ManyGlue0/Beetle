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

/// A point in the work of the launches or of a copy queue, which the other one or the CPU can wait for. One that was
/// never marked counts as reached.
pub struct Event(CudaEvent);

impl Event {
    pub fn reached(&self) -> Result<bool> {
        Ok(self.0.try_is_complete()?)
    }

    /// Let the CPU wait for it.
    pub fn sync(&self) -> Result<()> {
        Ok(self.0.synchronize()?)
    }
}

/// Copies from the host that run while the GPU computes.
pub struct CopyQueue(Arc<CudaStream>);

/// One copy at a time that runs while the GPU computes.
pub struct SideCopy {
    queue: CopyQueue,
    free: Event,
    done: Event,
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

    pub fn event(&self) -> Result<Event> {
        Ok(Event(self.ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))?))
    }

    /// Set an event to the end of the work queued so far.
    pub fn mark(&self, event: &Event) -> Result<()> {
        self.not_recording()?;
        Ok(event.0.record(&self.stream)?)
    }

    /// Let the launches from now on wait for what an event was last set to.
    pub fn wait_for(&self, event: &Event) -> Result<()> {
        self.not_recording()?;
        Ok(self.stream.wait(&event.0)?)
    }

    pub fn copy_queue(&self) -> Result<CopyQueue> {
        Ok(CopyQueue(self.ctx.new_stream()?))
    }

    pub fn side_copy(&self) -> Result<SideCopy> {
        Ok(SideCopy { queue: self.copy_queue()?, free: self.event()?, done: self.event()? })
    }

    /// Copy the first `bytes` bytes of host memory to the device, in order with the launches. The memory must not
    /// change before that is done.
    pub fn copy_from(&self, dst: u64, src: &HostBuf, bytes: usize) -> Result<()> {
        self.not_recording()?;
        copy(&self.stream, dst, src, 0, bytes)
    }
}

fn copy(stream: &CudaStream, dst: u64, src: &HostBuf, offset: usize, bytes: usize) -> Result<()> {
    let end = offset.checked_add(bytes).filter(|&end| end <= src.bytes);
    ensure!(end.is_some(), "{bytes} bytes from {offset} on of a buffer of {}", src.bytes);
    stream.context().bind_to_thread()?;
    // SAFETY: the buffer is that long
    let data = unsafe { std::slice::from_raw_parts(src.ptr.add(offset), bytes) };
    Ok(unsafe { result::memcpy_htod_async(dst, data, stream.cu_stream()) }?)
}

impl CopyQueue {
    /// Queue a copy of `bytes` bytes of a buffer, `offset` bytes from its start. The memory must not change before
    /// that is done.
    pub fn copy(&self, dst: u64, src: &HostBuf, offset: usize, bytes: usize) -> Result<()> {
        copy(&self.0, dst, src, offset, bytes)
    }

    /// Set an event to the end of the copies queued so far.
    pub fn mark(&self, event: &Event) -> Result<()> {
        Ok(event.0.record(&self.0)?)
    }

    /// Let the copies from now on wait for what an event was last set to.
    pub fn wait_for(&self, event: &Event) -> Result<()> {
        Ok(self.0.wait(&event.0)?)
    }

    /// Let the CPU wait for every copy.
    pub fn sync(&self) -> Result<()> {
        Ok(self.0.synchronize()?)
    }
}

impl Drop for CopyQueue {
    fn drop(&mut self) {
        // nothing useful can be done about an error here
        let _ = self.0.synchronize();
    }
}

impl SideCopy {
    /// Start to copy as soon as the GPU has done what is queued now.
    pub fn start(&self, gpu: &Gpu, dst: u64, src: &HostBuf, bytes: usize) -> Result<()> {
        gpu.mark(&self.free)?;
        self.queue.wait_for(&self.free)?;
        self.queue.copy(dst, src, 0, bytes)?;
        self.queue.mark(&self.done)
    }

    /// Let the launches from now on wait for the copy.
    pub fn wait(&self, gpu: &Gpu) -> Result<()> {
        gpu.wait_for(&self.done)
    }
}
