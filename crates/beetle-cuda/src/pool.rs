//! Device memory in small pieces. The driver gives it out in steps of 2 MiB, which a model with a thousand small
//! matrices would waste a gigabyte on. So buffers share slabs, and only large ones have an allocation of their own.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use cudarc::driver::sys::CUresult;
use cudarc::driver::{CudaStream, DriverError, result};

const SLAB: usize = 64 << 20;
/// Buffers from this size on are on their own.
const LARGE: usize = 16 << 20;
const ALIGN: usize = 256;
/// What Windows should be able to promise beyond what we have: the driver needs a little now and then, for the code of
/// a kernel that is launched for the first time or for a recorded pass.
const SPARE_COMMIT: usize = 1 << 30;

/// What Windows can still promise, if that may be why `bytes` bytes were refused.
fn short_of_commit(bytes: usize) -> Option<usize> {
    beetle_core::free_commit().filter(|&left| left < bytes + SPARE_COMMIT)
}

/// Do something in the driver that takes up to `bytes` bytes. Windows counts VRAM as memory of the program, and refuses
/// it while the page file is still growing.
pub(crate) fn patient<T>(bytes: usize, mut run: impl FnMut() -> Result<T, DriverError>) -> Result<T, DriverError> {
    let mut got = run();
    let start = Instant::now();
    while matches!(got, Err(DriverError(CUresult::CUDA_ERROR_OUT_OF_MEMORY)))
        && short_of_commit(bytes).is_some()
        && start.elapsed() < Duration::from_secs(5)
    {
        beetle_core::grow_commit(bytes + SPARE_COMMIT);
        std::thread::sleep(Duration::from_millis(100));
        got = run();
    }
    got
}

pub(crate) struct Pool {
    pub stream: Arc<CudaStream>,
    slabs: Mutex<Vec<Slab>>,
}

struct Slab {
    ptr: u64,
    /// Where the free ranges start, and how long they are. No two touch.
    free: BTreeMap<usize, usize>,
}

impl Slab {
    fn take(&mut self, bytes: usize) -> Option<u64> {
        let (&start, &len) = self.free.iter().find(|(_, len)| **len >= bytes)?;
        self.free.remove(&start);
        if len > bytes {
            self.free.insert(start + bytes, len - bytes);
        }
        Some(self.ptr + start as u64)
    }

    fn give_back(&mut self, mut start: usize, mut bytes: usize) {
        if let Some(len) = self.free.remove(&(start + bytes)) {
            bytes += len;
        }
        if let Some((&before, &len)) = self.free.range(..start).next_back()
            && before + len == start
        {
            (start, bytes) = (before, bytes + len);
        }
        self.free.insert(start, bytes);
    }

    fn is_empty(&self) -> bool {
        self.free.get(&0) == Some(&SLAB)
    }
}

impl Pool {
    pub fn new(stream: Arc<CudaStream>) -> Arc<Self> {
        Arc::new(Self { stream, slabs: Mutex::default() })
    }

    fn slabs(&self) -> MutexGuard<'_, Vec<Slab>> {
        self.slabs.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn driver(&self, bytes: usize) -> Result<u64> {
        self.stream.context().bind_to_thread()?;
        let got = patient(bytes, || unsafe { result::malloc_sync(bytes) });
        beetle_core::grow_commit(SPARE_COMMIT);
        got.with_context(|| {
            let what = format!("allocating {} MiB of VRAM", bytes >> 20);
            short_of_commit(bytes).map_or(what.clone(), |left| {
                let left = left >> 20;
                format!(
                    "{what}: Windows needs as much for it in RAM and the page file, and {left} MiB are left. Closing \
                     programs helps, or a larger page file, or more room on its disk"
                )
            })
        })
    }

    pub fn take(&self, bytes: usize) -> Result<u64> {
        let bytes = size(bytes);
        if bytes >= LARGE {
            return self.driver(bytes);
        }
        let mut slabs = self.slabs();
        if let Some(ptr) = slabs.iter_mut().find_map(|slab| slab.take(bytes)) {
            return Ok(ptr);
        }
        let mut slab = Slab { ptr: self.driver(SLAB)?, free: BTreeMap::from([(0, SLAB)]) };
        let ptr = slab.take(bytes).expect("a slab is larger than what goes into it");
        slabs.push(slab);
        Ok(ptr)
    }

    /// Give back what `take` gave for `bytes` bytes, when the GPU is done with it.
    pub fn give_back(&self, ptr: u64, bytes: usize) {
        let bytes = size(bytes);
        if bytes >= LARGE {
            // nothing useful can be done about an error here
            let _ = unsafe { result::free_sync(ptr) };
            return;
        }
        let mut slabs = self.slabs();
        let of_it = |slab: &Slab| (slab.ptr..slab.ptr + SLAB as u64).contains(&ptr);
        let Some(i) = slabs.iter().position(of_it) else { return };
        let start = (ptr - slabs[i].ptr) as usize;
        slabs[i].give_back(start, bytes);
        if slabs[i].is_empty() {
            let slab = slabs.swap_remove(i);
            let _ = unsafe { result::free_sync(slab.ptr) };
        }
    }
}

fn size(bytes: usize) -> usize {
    bytes.max(1).next_multiple_of(ALIGN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slab_is_whole_again_in_the_end() {
        let mut slab = Slab { ptr: 1 << 40, free: BTreeMap::from([(0, SLAB)]) };
        for order in [[0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2], [2, 0, 3, 1]] {
            let pieces = [256, 4096, 512, 8192].map(|bytes| (slab.take(bytes).unwrap(), bytes));
            for (i, (ptr, bytes)) in pieces.iter().enumerate() {
                assert!(pieces[i + 1..].iter().all(|(p, b)| p + *b as u64 <= *ptr || ptr + *bytes as u64 <= *p));
            }
            assert!(!slab.is_empty() && slab.take(SLAB).is_none());
            for i in order {
                slab.give_back((pieces[i].0 - slab.ptr) as usize, pieces[i].1);
            }
            assert!(slab.is_empty() && slab.free.len() == 1);
        }
        // a hole is used again
        let [a, b] = [slab.take(1024).unwrap(), slab.take(1024).unwrap()];
        slab.give_back((a - slab.ptr) as usize, 1024);
        assert_eq!((slab.take(2048).unwrap(), slab.take(512).unwrap()), (b + 1024, a));
    }
}
