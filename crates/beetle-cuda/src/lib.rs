//! The GPU layer: a device with its kernels, memory under a budget, and launches.
//!
//! Work runs in order on one stream and buffers are raw device pointers, so that a whole decode step can be recorded
//! into a CUDA graph.

pub mod attention;
pub mod budget;
pub mod check;
pub mod gated;
mod host;
pub mod kept;
pub mod kv;
pub mod landing;
pub mod lora;
mod memory;
mod nvml;
pub mod ops;
mod pool;
pub mod recent;
pub mod sampler;
pub mod selector;
pub mod shortconv;
pub mod woven;

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result, ensure};
use cudarc::driver::sys::CUdevice_attribute as Attr;
use cudarc::driver::{CudaContext, CudaEvent, CudaGraph, CudaStream, result, sys};

use budget::Budget;
use pool::{Pool, patient};
pub use cudarc;
use host::Desk;
pub use host::{CopyQueue, Event, HostFn, SideCopy};
pub use memory::{DevBuf, HostBuf, PerStream, Plain, as_bytes};

// KERNELS: the kernels every family shares (this crate's `kernels/*.cu`)
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// Largest `Gpu::read` that goes through the pinned buffer.
const SMALL_READ: usize = 64 << 10;
/// Copies of up to so many bytes are launches.
const SMALL_COPY: usize = 1 << 20;

/// A kernel argument, passed by value. Buffers are passed as their `ptr`.
///
/// # Safety
/// The type must be laid out as the kernel's parameter is: a scalar, or a `repr(C)` struct matching the kernel's.
pub unsafe trait Param {}
macro_rules! params {
    ($($t:ty)*) => { $(unsafe impl Param for $t {})* };
}
params!(u32 i32 u64 i64 f32);

/// The arguments of a launch: `args![buf.ptr, n as i32, eps]`.
#[macro_export]
macro_rules! args {
    ($($arg:expr),* $(,)?) => { &[$(&$arg as &dyn $crate::Param),*] };
}

/// Blocks of a launch: `n`, `(x, y)` or `(x, y, z)`.
#[derive(Clone, Copy, Debug)]
pub struct Grid(u32, u32, u32);

impl From<usize> for Grid {
    fn from(x: usize) -> Self {
        (x, 1, 1).into()
    }
}

impl From<(usize, usize)> for Grid {
    fn from((x, y): (usize, usize)) -> Self {
        (x, y, 1).into()
    }
}

impl From<(usize, usize, usize)> for Grid {
    fn from((x, y, z): (usize, usize, usize)) -> Self {
        Self(x as u32, y as u32, z as u32)
    }
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub compute_capability: (i32, i32),
    pub total_vram: usize,
    /// Streaming multiprocessors.
    pub sm_count: usize,
    pub l2_bytes: usize,
    /// The most shared memory a block can have, with `launch_shared`.
    pub shared: usize,
}

/// The most memory the engine's buffers may take, in bytes.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub vram: usize,
    pub pinned: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self { vram: usize::MAX, pinned: usize::MAX }
    }
}

struct Module(sys::CUmodule);

#[derive(Clone)]
struct Kernel {
    func: sys::CUfunction,
    /// Size of each parameter.
    params: Arc<[usize]>,
    /// The shared memory it has asked for.
    shared: Arc<AtomicUsize>,
}

/// Launches and copies recorded with `Gpu::record`, which replay as one.
pub struct Graph {
    graph: CudaGraph,
    /// What it asks the CPU for.
    calls: Vec<HostFn>,
}

// SAFETY: a graph may be used from any thread, one at a time, and `Graph` is not Sync
unsafe impl Send for Graph {}

/// As in `bt_copies`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CopyPart {
    src: u64,
    dst: u64,
    n: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CopyParts([CopyPart; 4]);

// SAFETY: it is laid out like the struct of the kernel
unsafe impl Param for CopyParts {}

/// Time spent in one kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelTime {
    pub kernel: String,
    pub launches: usize,
    pub ms: f64,
}

pub struct Gpu {
    pub info: DeviceInfo,
    pool: Arc<Pool>,
    vram: Arc<Budget>,
    pinned: Arc<Budget>,
    /// Where small reads land: a kernel copies into it right behind the work before it. A copy into ordinary memory
    /// waits for the host to stage it, and on Windows a copy-engine transfer starts late.
    landing: Mutex<HostBuf>,
    kernels: Mutex<HashMap<String, Kernel>>,
    /// While profiling, the events around each launch.
    profile: Mutex<Option<Vec<(String, CudaEvent, CudaEvent)>>>,
    /// Launches go into a graph instead of running.
    recording: AtomicBool,
    /// The CPU's work in it so far.
    recorded: Mutex<Vec<HostFn>>,
    /// Runs the CPU's work, if there has been any.
    desk: OnceLock<Desk>,
    modules: Vec<Module>,
    stream: Arc<CudaStream>,
    ctx: Arc<CudaContext>,
}

// SAFETY: module and function handles may be used from any thread that has the context bound, as every method does
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Drop for Gpu {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        drop(self.desk.take());
        for m in &self.modules {
            let _ = unsafe { result::module::unload(m.0) };
        }
    }
}

/// The compute capability that `BEETLE_COMPUTE_CAPABILITY=7.5` says instead of the GPU's own: to try what an older
/// one does on a newer one, with kernels that are built for the older one (docs/RELEASING.md).
fn pretended() -> Option<(i32, i32)> {
    let text = std::env::var("BEETLE_COMPUTE_CAPABILITY").ok()?;
    let (major, minor) = text.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

impl Gpu {
    /// Open a device with the shared kernels and those of `fatbins`.
    pub fn new(ordinal: usize, fatbins: &[&[&[u8]]], limits: Limits) -> Result<Self> {
        spin_on_sync(ordinal);
        let ctx = CudaContext::new(ordinal).context("opening the GPU (is an NVIDIA driver installed?)")?;
        // SAFETY: cudarc's own buffers, which the tracking is for, are not used
        unsafe { ctx.disable_event_tracking() };
        let mut info = DeviceInfo {
            name: ctx.name()?,
            compute_capability: pretended().unwrap_or(ctx.compute_capability()?),
            total_vram: ctx.total_mem()?,
            sm_count: ctx.attribute(Attr::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize,
            l2_bytes: ctx.attribute(Attr::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)? as usize,
            shared: ctx.attribute(Attr::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as usize,
        };
        if pretended().is_some_and(|(major, _)| major < 8) {
            info.shared = info.shared.min(64 << 10);
        }
        let (major, minor) = info.compute_capability;
        ensure!(
            (major, minor) >= (7, 5),
            "the {} is too old (compute capability {major}.{minor}): 7.5 is needed, an RTX 20 or GTX 16 card or later",
            info.name
        );
        let vram = Budget::new("VRAM", limits.vram, 64 << 10);
        let pinned = Budget::new("pinned RAM", limits.pinned, 4 << 10);
        // not the default stream, whose work cannot be recorded into a graph
        let stream = ctx.new_stream()?;
        let mut gpu = Self {
            landing: Mutex::new(HostBuf::new(&stream, &pinned, SMALL_READ)?),
            pool: Pool::new(stream.clone()),
            stream,
            info,
            vram,
            pinned,
            kernels: Default::default(),
            profile: Default::default(),
            recording: Default::default(),
            recorded: Default::default(),
            desk: OnceLock::new(),
            modules: Vec::new(),
            ctx,
        };
        for fatbin in [KERNELS, fatbins].concat() {
            let load = |code: &&[u8]| unsafe { result::module::load_data(code.as_ptr().cast()) };
            let mut tries = fatbin.iter().map(load);
            let first = tries.next().context("a file without kernels")?;
            let module = first
                .or_else(|error| tries.find_map(Result::ok).ok_or(error))
                .context("loading the kernels (this build may leave out your GPU: see BEETLE_CUDA_ARCHS)")?;
            gpu.modules.push(Module(module));
        }
        Ok(gpu)
    }

    pub fn vram(&self) -> &Budget {
        &self.vram
    }

    pub fn pinned(&self) -> &Budget {
        &self.pinned
    }

    /// VRAM that is really free: the smaller of CUDA's figure and the device-wide one, because on Windows CUDA counts
    /// memory of other programs that the driver could move to RAM.
    pub fn free_vram(&self) -> Result<usize> {
        let (free, _) = self.ctx.mem_get_info()?;
        let mut id = [0; 32];
        let got = unsafe { sys::cuDeviceGetPCIBusId(id.as_mut_ptr(), id.len() as i32, self.ctx.cu_device()) }.result();
        let device_wide = got.ok().and_then(|()| {
            // SAFETY: cuDeviceGetPCIBusId wrote a NUL-terminated string
            nvml::free_bytes(unsafe { CStr::from_ptr(id.as_ptr()) })
        });
        Ok(device_wide.map_or(free, |n| free.min(n as usize)))
    }

    /// Device memory that is zero for the launches; a copy queue must wait for them before it writes there.
    pub fn alloc(&self, bytes: usize) -> Result<DevBuf> {
        self.not_recording()?;
        let buf = DevBuf::new(&self.pool, &self.vram, bytes)?;
        self.clear(&buf)?;
        Ok(buf)
    }

    /// Set a buffer to zero, in order with the launches.
    pub fn clear(&self, buf: &DevBuf) -> Result<()> {
        self.clear_at(buf.ptr, buf.bytes)
    }

    /// Set `bytes` bytes from an address on to zero, in order with the launches.
    pub fn clear_at(&self, ptr: u64, bytes: usize) -> Result<()> {
        self.not_recording()?;
        self.ctx.bind_to_thread()?;
        Ok(unsafe { result::memset_d8_async(ptr, 0, bytes, self.stream.cu_stream()) }?)
    }

    pub fn alloc_pinned(&self, bytes: usize) -> Result<HostBuf> {
        HostBuf::new(&self.stream, &self.pinned, bytes)
    }

    /// Memory for `copy_from`, pinned if the system lets us.
    pub fn alloc_host(&self, bytes: usize) -> Result<HostBuf> {
        HostBuf::pinned_if_possible(&self.stream, &self.pinned, bytes)
    }

    /// A new buffer with a copy of `data`.
    pub fn upload<T: Plain>(&self, data: &[T]) -> Result<DevBuf> {
        self.not_recording()?;
        let buf = DevBuf::new(&self.pool, &self.vram, size_of_val(data))?;
        self.write(buf.ptr, data)?;
        Ok(buf)
    }

    /// Copy `data` to the device, in order with the launches. `data` must be ordinary memory: it can be reused at once,
    /// which does not hold for pinned memory.
    pub fn write<T: Plain>(&self, dst: u64, data: &[T]) -> Result<()> {
        self.not_recording()?;
        if data.is_empty() {
            return Ok(());
        }
        self.ctx.bind_to_thread()?;
        Ok(patient(0, || unsafe { result::memcpy_htod_async(dst, data, self.stream.cu_stream()) })?)
    }

    /// Copy between places on the device, in order with the launches. They must not overlap.
    pub fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        if (1..=SMALL_COPY).contains(&bytes) {
            return self.copies(&[(dst, src, bytes)]);
        }
        self.ctx.bind_to_thread()?;
        Ok(unsafe { result::memcpy_dtod_async(dst, src, bytes, self.stream.cu_stream()) }?)
    }

    /// Copies (destination, source, bytes) as a launch, which starts right behind the one before it. On Windows the
    /// driver's own copies start tens of microseconds late, which matters for small ones. The places can be in pinned
    /// memory too.
    pub fn copies(&self, copies: &[(u64, u64, usize)]) -> Result<()> {
        for copies in copies.chunks(4) {
            let mut parts = CopyParts::default();
            parts.0.iter_mut().zip(copies).for_each(|(p, &(dst, src, n))| *p = CopyPart { src, dst, n: n as i64 });
            let most = copies.iter().map(|c| c.2).max().unwrap_or(0);
            self.launch("bt_copies", (most.div_ceil(16 * 256).min(64), copies.len()), 256, args![parts])?;
        }
        Ok(())
    }

    /// Wait for the work so far and copy `n` values back.
    pub fn read<T: Plain>(&self, src: u64, n: usize) -> Result<Vec<T>> {
        self.not_recording()?;
        let mut out = vec![T::default(); n];
        let bytes = size_of_val(&out[..]);
        if bytes == 0 {
            return Ok(out);
        }
        if bytes <= SMALL_READ {
            let landing = self.landing.lock().unwrap();
            let blocks = bytes.div_ceil(16 * 256).min(64);
            self.launch("bt_copy", blocks, 256, args![src, landing.dev, bytes as i64])?;
            self.sync()?;
            // SAFETY: both hold `bytes` bytes, and the GPU is done writing
            unsafe { std::ptr::copy_nonoverlapping(landing.ptr, out.as_mut_ptr().cast(), bytes) };
        } else {
            self.ctx.bind_to_thread()?;
            unsafe { result::memcpy_dtoh_async(&mut out, src, self.stream.cu_stream()) }?;
            self.sync()?;
        }
        Ok(out)
    }

    /// Wait until the GPU has done everything queued.
    pub fn sync(&self) -> Result<()> {
        self.not_recording()?;
        Ok(self.stream.synchronize()?)
    }

    /// Record the launches and copies of `work` instead of running them. Only they can be recorded, not allocations or
    /// transfers from and to the host. The buffers must outlive the graph.
    pub fn record(&self, work: impl FnOnce() -> Result<()>) -> Result<Graph> {
        self.not_recording()?;
        ensure!(!self.profiling(), "launches cannot be recorded while they are timed");
        self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
        self.recording.store(true, Ordering::Relaxed);
        let worked = work();
        self.recording.store(false, Ordering::Relaxed);
        let calls = std::mem::take(&mut *self.recorded.lock().unwrap());
        let graph = self.stream.end_capture(sys::CUgraphInstantiate_flags(0));
        worked?;
        let graph = graph.context("recording a graph")?.context("no work was recorded")?;
        patient(0, || graph.upload())?;
        Ok(Graph { graph, calls })
    }

    /// Run a recorded graph, in order with the launches.
    pub fn replay(&self, graph: &Graph) -> Result<()> {
        self.not_recording()?;
        let launch = || Ok(patient(0, || graph.graph.launch()).context("replaying a recorded pass")?);
        match self.desk.get() {
            Some(desk) => desk.expect(&graph.calls, launch),
            None => launch(),
        }
    }

    fn not_recording(&self) -> Result<()> {
        ensure!(!self.recording.load(Ordering::Relaxed), "only launches and copies can be recorded");
        Ok(())
    }

    fn kernel(&self, name: &str) -> Result<Kernel> {
        let mut kernels = self.kernels.lock().unwrap();
        if let Some(k) = kernels.get(name) {
            return Ok(k.clone());
        }
        let symbol = CString::new(name)?;
        let func = self
            .modules
            .iter()
            .find_map(|m| unsafe { result::module::get_function(m.0, symbol.clone()) }.ok())
            .with_context(|| format!("no kernel `{name}`"))?;
        let size = |i| {
            let (mut offset, mut size) = (0, 0);
            // fails past the last parameter
            unsafe { sys::cuFuncGetParamInfo(func, i, &mut offset, &mut size) }.result().ok().map(|()| size)
        };
        let kernel = Kernel { func, params: (0..).map_while(size).collect(), shared: Arc::default() };
        kernels.insert(name.to_owned(), kernel.clone());
        Ok(kernel)
    }

    /// How many blocks of `block` threads the GPU runs at once, for kernels whose blocks wait for each other.
    pub fn blocks_at_once(&self, name: &str, block: usize) -> Result<usize> {
        self.ctx.bind_to_thread()?;
        let (kernel, mut per_sm) = (self.kernel(name)?, 0);
        // SAFETY: a valid function handle, and room for the answer
        unsafe { sys::cuOccupancyMaxActiveBlocksPerMultiprocessor(&mut per_sm, kernel.func, block as i32, 0) }
            .result()
            .with_context(|| format!("asking how many blocks of {name} fit"))?;
        Ok(per_sm as usize * self.info.sm_count as usize)
    }

    /// Launch a kernel on `grid` blocks of `block` threads. The arguments must match the kernel's parameters in number
    /// and size.
    pub fn launch(&self, name: &str, grid: impl Into<Grid>, block: usize, args: &[&dyn Param]) -> Result<()> {
        self.launch_shared(name, grid, block, 0, args)
    }

    /// `launch` of a kernel with an `extern __shared__` array, of `shared` bytes.
    pub fn launch_shared(
        &self,
        name: &str,
        grid: impl Into<Grid>,
        block: usize,
        shared: usize,
        args: &[&dyn Param],
    ) -> Result<()> {
        let Grid(x, y, z) = grid.into();
        self.ctx.bind_to_thread()?;
        let kernel = self.kernel(name)?;
        ensure!(
            args.iter().map(|a| size_of_val(*a)).eq(kernel.params.iter().copied()),
            "{name} takes parameters of {:?} bytes, not {:?}",
            kernel.params,
            args.iter().map(|a| size_of_val(*a)).collect::<Vec<_>>()
        );
        ensure!(
            shared <= self.info.shared,
            "{name} needs {} KiB of shared memory per block, and the {} has {}",
            shared.div_ceil(1024),
            self.info.name,
            self.info.shared >> 10
        );
        // asked for once, since that waits for copies that are still running
        if shared > 48 << 10 && kernel.shared.load(Ordering::Relaxed) < shared {
            // more than every block may have without asking; how much there is depends on the architecture
            let most = sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
            unsafe { sys::cuFuncSetAttribute(kernel.func, most, shared as i32) }
                .result()
                .with_context(|| format!("{name} needs {} KiB of shared memory per block", shared.div_ceil(1024)))?;
            kernel.shared.store(shared, Ordering::Relaxed);
        }
        let mut ptrs: Vec<*mut c_void> = args.iter().map(|&a| (a as *const dyn Param).cast_mut().cast()).collect();
        let mut profile = self.profile.lock().unwrap();
        let start = profile.is_some().then(|| self.timestamp()).transpose()?;
        // SAFETY: the parameters were checked above; the addresses in them are the caller's
        patient(0, || unsafe {
            let block = (block as u32, 1, 1);
            result::launch_kernel(kernel.func, (x, y, z), block, shared as u32, self.stream.cu_stream(), &mut ptrs)
        })
        .with_context(|| format!("launching {name}"))?;
        if let (Some(launches), Some(start)) = (profile.as_mut(), start) {
            launches.push((name.to_owned(), start, self.timestamp()?));
        }
        Ok(())
    }

    fn timestamp(&self) -> Result<CudaEvent> {
        Ok(self.stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?)
    }

    pub fn profiling(&self) -> bool {
        self.profile.lock().unwrap().is_some()
    }

    /// Time every launch from now on.
    pub fn profile_start(&self) {
        *self.profile.lock().unwrap() = Some(Vec::new());
    }

    /// Stop timing. The kernels by time, longest first.
    pub fn profile_stop(&self) -> Result<Vec<KernelTime>> {
        let launches = self.profile.lock().unwrap().take().unwrap_or_default();
        self.sync()?;
        let mut kernels: HashMap<String, KernelTime> = HashMap::new();
        for (kernel, start, end) in launches {
            let ms = start.elapsed_ms(&end)? as f64;
            let t = kernels.entry(kernel.clone()).or_insert(KernelTime { kernel, launches: 0, ms: 0.0 });
            t.launches += 1;
            t.ms += ms;
        }
        let mut kernels: Vec<KernelTime> = kernels.into_values().collect();
        kernels.sort_by(|a, b| b.ms.total_cmp(&a.ms));
        Ok(kernels)
    }
}

/// Make waits spin instead of sleep: a step's result reaches the host tens of microseconds sooner. Has to happen before
/// the context exists. A failure only costs that time, and `CudaContext::new` reports a real problem.
fn spin_on_sync(ordinal: usize) {
    let mut device = 0;
    unsafe {
        if sys::cuInit(0).result().is_ok() && sys::cuDeviceGet(&mut device, ordinal as i32).result().is_ok() {
            let _ = sys::cuDevicePrimaryCtxSetFlags_v2(device, sys::CUctx_flags_enum::CU_CTX_SCHED_SPIN as u32);
        }
    }
}
