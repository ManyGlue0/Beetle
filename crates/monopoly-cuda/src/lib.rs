//! The GPU layer: a device with its kernels, memory under a budget, and launches.
//!
//! Work runs in order on one stream and buffers are raw device pointers, so that a whole decode step can be recorded
//! into a CUDA graph.

pub mod budget;
pub mod check;
mod memory;
mod nvml;
pub mod ops;

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, ensure};
use cudarc::driver::sys::CUdevice_attribute as Attr;
use cudarc::driver::{CudaContext, CudaEvent, CudaStream, result, sys};

use budget::Budget;
pub use cudarc;
pub use memory::{DevBuf, HostBuf, Plain, as_bytes};

/// The kernels every family shares (this crate's `kernels/*.cu`).
static SHARED_KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.fatbin"));

/// Largest `Gpu::read` that goes through the pinned buffer.
const SMALL_READ: usize = 64 << 10;

/// A kernel argument, passed by value. Buffers are passed as their `ptr`.
///
/// # Safety
/// The type must be laid out as the kernel's parameter is: a scalar, or a `repr(C)` struct matching the kernel's.
pub unsafe trait Param {}
macro_rules! params {
    ($($t:ty)*) => { $(unsafe impl Param for $t {})* };
}
params!(u32 i32 u64 i64 f32);

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub compute_capability: (i32, i32),
    pub total_vram: usize,
    /// Streaming multiprocessors.
    pub sm_count: usize,
    pub l2_bytes: usize,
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
}

/// Time spent in one kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelTime {
    pub kernel: String,
    pub launches: usize,
    pub ms: f64,
}

pub struct Gpu {
    pub info: DeviceInfo,
    vram: Arc<Budget>,
    pinned: Arc<Budget>,
    /// Where small reads land: a kernel copies into it right behind the work before it. A copy into ordinary memory
    /// waits for the host to stage it, and on Windows a copy-engine transfer starts late.
    landing: Mutex<HostBuf>,
    kernels: Mutex<HashMap<String, Kernel>>,
    /// While profiling, the events around each launch.
    profile: Mutex<Option<Vec<(String, CudaEvent, CudaEvent)>>>,
    modules: Vec<Module>,
    stream: Arc<CudaStream>,
    ctx: Arc<CudaContext>,
}

// SAFETY: module and function handles may be used from any thread that has the context bound, as every method does
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Drop for Gpu {
    fn drop(&mut self) {
        let _ = self.ctx.synchronize();
        for m in &self.modules {
            let _ = unsafe { result::module::unload(m.0) };
        }
    }
}

impl Gpu {
    /// Open a device with the shared kernels and those of `fatbins`.
    pub fn new(ordinal: usize, fatbins: &[&[u8]], limits: Limits) -> Result<Self> {
        spin_on_sync(ordinal);
        let ctx = CudaContext::new(ordinal).context("opening the GPU (is an NVIDIA driver installed?)")?;
        // SAFETY: cudarc's own buffers, which the tracking is for, are not used
        unsafe { ctx.disable_event_tracking() };
        let info = DeviceInfo {
            name: ctx.name()?,
            compute_capability: ctx.compute_capability()?,
            total_vram: ctx.total_mem()?,
            sm_count: ctx.attribute(Attr::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize,
            l2_bytes: ctx.attribute(Attr::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)? as usize,
        };
        let (major, minor) = info.compute_capability;
        ensure!(
            (major, minor) >= (7, 5),
            "the {} is too old (compute capability {major}.{minor}): 7.5 is needed, an RTX 20 or GTX 16 card or later",
            info.name
        );
        let vram = Budget::new("VRAM", limits.vram, 64 << 10);
        let pinned = Budget::new("pinned RAM", limits.pinned, 4 << 10);
        let mut gpu = Self {
            landing: Mutex::new(HostBuf::new(&ctx, &pinned, SMALL_READ)?),
            // not the default stream, whose work cannot be recorded into a graph
            stream: ctx.new_stream()?,
            info,
            vram,
            pinned,
            kernels: Default::default(),
            profile: Default::default(),
            modules: Vec::new(),
            ctx,
        };
        for fatbin in [&[SHARED_KERNELS], fatbins].concat() {
            let module = unsafe { result::module::load_data(fatbin.as_ptr().cast()) }
                .context("loading the kernels (this build may leave out your GPU: see MONOPOLY_CUDA_ARCHS)")?;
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

    /// Zeroed device memory.
    pub fn alloc(&self, bytes: usize) -> Result<DevBuf> {
        let buf = DevBuf::new(&self.ctx, &self.vram, bytes)?;
        unsafe { result::memset_d8_async(buf.ptr, 0, bytes, self.stream.cu_stream()) }?;
        Ok(buf)
    }

    pub fn alloc_pinned(&self, bytes: usize) -> Result<HostBuf> {
        HostBuf::new(&self.ctx, &self.pinned, bytes)
    }

    /// A new buffer with a copy of `data`.
    pub fn upload<T: Plain>(&self, data: &[T]) -> Result<DevBuf> {
        let buf = DevBuf::new(&self.ctx, &self.vram, size_of_val(data))?;
        self.write(buf.ptr, data)?;
        Ok(buf)
    }

    /// Copy `data` to the device, in order with the launches. `data` must be ordinary memory: it can be reused at once,
    /// which does not hold for pinned memory.
    pub fn write<T: Plain>(&self, dst: u64, data: &[T]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        self.ctx.bind_to_thread()?;
        Ok(unsafe { result::memcpy_htod_async(dst, data, self.stream.cu_stream()) }?)
    }

    /// Wait for the work so far and copy `n` values back.
    pub fn read<T: Plain>(&self, src: u64, n: usize) -> Result<Vec<T>> {
        let mut out = vec![T::default(); n];
        let bytes = size_of_val(&out[..]);
        if bytes == 0 {
            return Ok(out);
        }
        if bytes <= SMALL_READ {
            let landing = self.landing.lock().unwrap();
            let blocks = bytes.div_ceil(16 * 256).min(64) as u32;
            self.launch("mp_copy", (blocks, 1, 1), 256, &[&src, &landing.dev, &(bytes as i64)])?;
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
        Ok(self.stream.synchronize()?)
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
        let kernel = Kernel { func, params: (0..).map_while(size).collect() };
        kernels.insert(name.to_owned(), kernel.clone());
        Ok(kernel)
    }

    /// Launch a kernel on `grid` blocks of `block` threads. The arguments must match the kernel's parameters in number
    /// and size.
    pub fn launch(&self, name: &str, grid: (u32, u32, u32), block: u32, args: &[&dyn Param]) -> Result<()> {
        self.ctx.bind_to_thread()?;
        let kernel = self.kernel(name)?;
        ensure!(
            args.iter().map(|a| size_of_val(*a)).eq(kernel.params.iter().copied()),
            "{name} takes parameters of {:?} bytes, not {:?}",
            kernel.params,
            args.iter().map(|a| size_of_val(*a)).collect::<Vec<_>>()
        );
        let mut ptrs: Vec<*mut c_void> = args.iter().map(|&a| (a as *const dyn Param).cast_mut().cast()).collect();
        let mut profile = self.profile.lock().unwrap();
        let start = profile.is_some().then(|| self.timestamp()).transpose()?;
        // SAFETY: the parameters were checked above; the addresses in them are the caller's
        unsafe {
            result::launch_kernel(kernel.func, grid, (block, 1, 1), 0, self.stream.cu_stream(), &mut ptrs)
        }
        .with_context(|| format!("launching {name}"))?;
        if let (Some(launches), Some(start)) = (profile.as_mut(), start) {
            launches.push((name.to_owned(), start, self.timestamp()?));
        }
        Ok(())
    }

    fn timestamp(&self) -> Result<CudaEvent> {
        Ok(self.stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?)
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
