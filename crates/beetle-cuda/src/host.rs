//! Work beside the launches: functions the CPU runs in their order, and copies that run at the same time.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaEvent, CudaStream, result, sys};

use crate::{Gpu, HostBuf, args};

/// A function the CPU runs between launches.
#[derive(Clone)]
pub struct HostFn(Arc<Inner>);

struct Inner {
    run: Box<dyn Fn() + Send + Sync>,
    panicked: AtomicBool,
}

impl HostFn {
    /// `run` must not use the GPU.
    pub fn new(run: impl Fn() + Send + Sync + 'static) -> Self {
        Self(Arc::new(Inner { run: Box::new(run), panicked: AtomicBool::new(false) }))
    }

    /// Whether it has panicked since this was last asked. The GPU goes on after that.
    pub fn panicked(&self) -> bool {
        self.0.panicked.swap(false, Ordering::AcqRel)
    }

    fn call(&self) {
        if catch_unwind(AssertUnwindSafe(&self.0.run)).is_err() {
            self.0.panicked.store(true, Ordering::Release);
        }
    }
}

/// How long the thread looks for new work before it sleeps.
const SPIN: Duration = Duration::from_millis(10);

/// A thread that runs functions between launches. A kernel (`bt_call_host`) asks for each in memory that both sides
/// see, and waits there for the answer. Unlike CUDA's own host functions, this does not go through the driver.
pub(crate) struct Desk {
    shared: Arc<Shared>,
    /// Two numbers in different cache lines: the question and the answer.
    flags: HostBuf,
    /// The last question is still to be waited for.
    asked: AtomicBool,
    thread: Option<JoinHandle<()>>,
}

#[derive(Default)]
struct Shared {
    /// What the launches will ask for, in their order.
    calls: Mutex<VecDeque<HostFn>>,
    waiting: AtomicUsize,
    wake: Condvar,
    stop: AtomicBool,
}

const FLAGS: usize = 256;

/// The question and the answer on the host.
#[derive(Clone, Copy)]
struct Flags(*const AtomicU32, *const AtomicU32);

// SAFETY: they are atomics, which live as long as the thread that they are sent to
unsafe impl Send for Flags {}

impl Desk {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let flags = gpu.alloc_pinned(FLAGS)?;
        // SAFETY: the buffer is that long and new
        unsafe { flags.ptr.write_bytes(0, FLAGS) };
        let at = |i: usize| unsafe { flags.ptr.add(i * FLAGS / 2) }.cast::<AtomicU32>().cast_const();
        let (shared, sides) = (Arc::new(Shared::default()), Flags(at(0), at(1)));
        let of_thread = shared.clone();
        let serve = move || {
            let sides = sides;
            // SAFETY: `Desk` ends the thread before it frees the memory
            let (question, answer) = unsafe { (&*sides.0, &*sides.1) };
            of_thread.serve(question, answer);
        };
        let thread = std::thread::Builder::new().name("beetle-host".into()).spawn(serve)?;
        Ok(Self { shared, flags, asked: AtomicBool::new(false), thread: Some(thread) })
    }

    /// Expect these calls from what `launch` queues. The thread knows them before, as the GPU may ask for the first one
    /// while the driver is still busy with the launch.
    pub fn expect(&self, calls: &[HostFn], launch: impl FnOnce() -> Result<()>) -> Result<()> {
        if calls.is_empty() {
            return launch();
        }
        self.change(|queue| queue.extend(calls.iter().cloned()));
        self.shared.wake.notify_one();
        launch().inspect_err(|_| self.change(|queue| queue.truncate(queue.len().saturating_sub(calls.len()))))
    }

    fn change(&self, f: impl FnOnce(&mut VecDeque<HostFn>)) {
        let mut queue = self.shared.calls.lock().unwrap();
        f(&mut queue);
        self.shared.waiting.store(queue.len(), Ordering::Release);
    }
}

impl Shared {
    fn serve(&self, question: &AtomicU32, answer: &AtomicU32) {
        while let Some(call) = self.next() {
            while question.load(Ordering::Acquire) == 0 {
                if self.stop.load(Ordering::Relaxed) {
                    return;
                }
                std::hint::spin_loop();
            }
            question.store(0, Ordering::Relaxed);
            call.call();
            answer.store(1, Ordering::Release);
        }
    }

    /// The next call that a launch will ask for; None at the end.
    fn next(&self) -> Option<HostFn> {
        let start = Instant::now();
        while self.waiting.load(Ordering::Acquire) == 0 && start.elapsed() < SPIN {
            std::hint::spin_loop();
        }
        let mut calls = self.calls.lock().unwrap();
        loop {
            if self.stop.load(Ordering::Relaxed) {
                return None;
            }
            if let Some(call) = calls.pop_front() {
                self.waiting.store(calls.len(), Ordering::Release);
                return Some(call);
            }
            calls = self.wake.wait(calls).unwrap();
        }
    }
}

impl Drop for Desk {
    fn drop(&mut self) {
        {
            let _calls = self.shared.calls.lock().unwrap();
            self.shared.stop.store(true, Ordering::Relaxed);
            self.shared.wake.notify_one();
        }
        self.thread.take().into_iter().for_each(|thread| drop(thread.join()));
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

/// Copies between the host and the GPU that run while it computes.
pub struct CopyQueue(Arc<CudaStream>);

/// One copy at a time that runs while the GPU computes.
pub struct SideCopy {
    queue: CopyQueue,
    free: Event,
    done: Event,
}

impl Gpu {
    /// Let the CPU run `f` after the work queued so far; later work waits for it. It can be recorded too.
    pub fn launch_host(&self, f: &HostFn) -> Result<()> {
        self.ask(f, true)
    }

    /// The same, but later work does not wait: that has to call `wait_host` before it uses what `f` writes, and before
    /// the CPU is asked for something else.
    pub fn start_host(&self, f: &HostFn) -> Result<()> {
        self.ask(f, false)
    }

    /// Let the launches from now on wait for what `start_host` started.
    pub fn wait_host(&self) -> Result<()> {
        let desk = self.desk.get().filter(|desk| desk.asked.swap(false, Ordering::Relaxed));
        let desk = desk.context("the CPU was not asked for anything")?;
        self.launch("bt_call_host", 1, 1, args![0u64, desk.flags.dev + (FLAGS / 2) as u64, 1])
    }

    fn ask(&self, f: &HostFn, wait: bool) -> Result<()> {
        if self.desk.get().is_none() {
            // buffers cannot be made while work is recorded, but this one is not for the launches
            let _ = self.desk.set(Desk::new(self)?);
        }
        let desk = self.desk.get().expect("it was just made");
        ensure!(!desk.asked.load(Ordering::Relaxed), "the CPU still has something else to do");
        desk.asked.store(!wait, Ordering::Relaxed);
        let [question, answer] = [0, FLAGS / 2].map(|i| desk.flags.dev + i as u64);
        let launch = || self.launch("bt_call_host", 1, 1, args![question, answer, i32::from(wait)]);
        if self.recording.load(Ordering::Relaxed) {
            launch()?;
            self.recorded.lock().unwrap().push(f.clone());
            return Ok(());
        }
        desk.expect(std::slice::from_ref(f), launch)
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

    /// Copy parts of host memory (first byte and how many) to where they are in a buffer at `dst`, in order with the
    /// launches. The memory must not change before that is done.
    pub fn copy_from(&self, dst: u64, src: &HostBuf, parts: &[(usize, usize)]) -> Result<()> {
        self.not_recording()?;
        parts.iter().try_for_each(|&(first, bytes)| copy(&self.stream, dst + first as u64, src, first, bytes))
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

    /// Queue a copy of `bytes` bytes at `src` on the GPU into a buffer, `offset` bytes from its start.
    ///
    /// # Safety
    /// Nothing may use that part of the buffer until the copy is done.
    pub unsafe fn copy_back(&self, dst: &HostBuf, offset: usize, src: u64, bytes: usize) -> Result<()> {
        let end = offset.checked_add(bytes).filter(|&end| end <= dst.bytes);
        ensure!(end.is_some(), "{bytes} bytes from {offset} on of a buffer of {}", dst.bytes);
        self.0.context().bind_to_thread()?;
        // SAFETY: the buffer is that long, and nothing else uses it
        let to = unsafe { std::slice::from_raw_parts_mut(dst.ptr.add(offset), bytes) };
        Ok(unsafe { result::memcpy_dtoh_async(to, src, self.0.cu_stream()) }?)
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
    /// Start to copy as soon as the GPU has done what is queued now: parts of a buffer (first byte and how many) to
    /// where they are in one at `dst`.
    pub fn start(&self, gpu: &Gpu, dst: u64, src: &HostBuf, parts: &[(usize, usize)]) -> Result<()> {
        gpu.mark(&self.free)?;
        self.queue.wait_for(&self.free)?;
        for &(first, bytes) in parts {
            self.queue.copy(dst + first as u64, src, first, bytes)?;
        }
        self.queue.mark(&self.done)
    }

    /// Let the launches from now on wait for the copy.
    pub fn wait(&self, gpu: &Gpu) -> Result<()> {
        gpu.wait_for(&self.done)
    }
}
