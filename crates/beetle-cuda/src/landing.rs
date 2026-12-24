//! Where the CPU sees the drafts of a drafter before the pass that checks them, with how sure the drafter is of each,
//! to leave out those that are not worth it.

use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};

use crate::{DevBuf, Gpu, HostBuf, args};

pub struct Landing {
    /// How likely each draft is right if those before it are, f32, for the drafter to fill.
    pub chances: DevBuf,
    /// Room for so many drafts, then for their chances, and a flag that the GPU sets after them.
    most: usize,
    host: HostBuf,
}

impl Landing {
    pub fn new(gpu: &Gpu, most: usize) -> Result<Self> {
        Ok(Self { chances: gpu.alloc(most * 4)?, most, host: gpu.alloc_pinned((2 * most + 1) * 4)? })
    }

    fn flag(&self) -> *mut u32 {
        // SAFETY: the buffer has room for that
        unsafe { self.host.ptr.cast::<u32>().add(2 * self.most) }
    }

    /// Before the GPU is asked for drafts. It has to be done with the last ones.
    pub fn clear(&self) {
        // SAFETY: as above
        unsafe { self.flag().write_volatile(0) };
    }

    /// Bring the `n` drafts at `drafts` (i32) and their chances here. Can be recorded.
    pub fn land(&self, gpu: &Gpu, drafts: u64, n: usize) -> Result<()> {
        ensure!(n <= self.most, "{n} drafts, but there is room for {}", self.most);
        let args = args![drafts, self.chances.ptr, n as i32, self.most as i32, self.host.dev];
        gpu.launch("bt_land", 1, 32, args)
    }

    /// Wait for the `n` drafts, and give their chances.
    pub fn wait(&self, gpu: &Gpu, n: usize) -> Result<Vec<f32>> {
        let start = Instant::now();
        // SAFETY: as above
        while unsafe { self.flag().read_volatile() } == 0 {
            std::hint::spin_loop();
            if start.elapsed() > Duration::from_secs(10) {
                gpu.sync()?;
                ensure!(unsafe { self.flag().read_volatile() } != 0, "the drafts never arrived");
            }
        }
        fence(Ordering::Acquire);
        let chances = self.host.ptr.cast::<f32>();
        // SAFETY: as above
        Ok((0..n).map(|i| unsafe { chances.add(self.most + i).read_volatile() }).collect())
    }
}
