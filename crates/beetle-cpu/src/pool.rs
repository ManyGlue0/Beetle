//! Threads that stay ready between pieces of work which are only some 100 us apart.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long a thread looks for new work before it sleeps. That is longer than the GPU needs between two layers, or from
/// one pass to the next.
const SPIN: Duration = Duration::from_millis(10);

pub struct Pool {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

#[derive(Clone, Copy)]
struct Work(*const (dyn Fn(usize) + Sync));

// SAFETY: the function is Sync, and `run` keeps it alive for as long as a thread may use it
unsafe impl Send for Work {}

struct Shared {
    /// Counts the pieces of work.
    epoch: AtomicUsize,
    /// Threads that have not finished the current one.
    pending: AtomicUsize,
    panicked: AtomicBool,
    stop: AtomicBool,
    work: Mutex<Option<Work>>,
    wake: Condvar,
}

impl Pool {
    /// `n` threads, the caller of `run` included.
    pub fn new(n: usize) -> Self {
        let shared = Arc::new(Shared {
            epoch: AtomicUsize::new(0),
            pending: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            work: Mutex::new(None),
            wake: Condvar::new(),
        });
        let spawn = |i| {
            let shared = shared.clone();
            let name = format!("beetle-cpu-{i}");
            std::thread::Builder::new().name(name).spawn(move || shared.serve(i)).expect("starting a thread")
        };
        Self { threads: (1..n).map(spawn).collect(), shared }
    }

    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }

    /// Call `f` for `0..n` in ranges of up to `piece`, each on the thread that is free first, and wait for all of them.
    pub fn share(&self, n: usize, piece: usize, f: &(dyn Fn(Range<usize>) + Sync)) {
        let next = AtomicUsize::new(0);
        self.run(&|_| {
            loop {
                let first = next.fetch_add(piece, Ordering::Relaxed);
                if first >= n {
                    return;
                }
                f(first..n.min(first + piece));
            }
        });
    }

    /// Call `f` with the number of each thread, on that thread, and wait for all of them. One caller at a time.
    pub fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        let s = &*self.shared;
        if self.threads.is_empty() {
            return f(0);
        }
        // SAFETY: only the lifetime changes, and no thread uses the function after `pending` is 0, which is awaited
        // below even if this thread's own part panics
        let work = Work(unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(f) });
        {
            // under the lock, so that no thread goes to sleep between its last look at the epoch and the call to wake
            let mut current = s.work.lock().unwrap();
            assert_eq!(s.pending.load(Ordering::Acquire), 0, "two callers of a pool");
            *current = Some(work);
            s.pending.store(self.threads.len(), Ordering::Release);
            s.epoch.fetch_add(1, Ordering::AcqRel);
            s.wake.notify_all();
        }
        let own = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0)));
        while s.pending.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        if let Err(panic) = own {
            std::panic::resume_unwind(panic);
        }
        assert!(!s.panicked.swap(false, Ordering::AcqRel), "a thread of the pool panicked");
    }
}

impl Shared {
    fn serve(&self, i: usize) {
        let mut seen = 0;
        loop {
            let start = Instant::now();
            while self.epoch.load(Ordering::Acquire) == seen && start.elapsed() < SPIN {
                std::hint::spin_loop();
            }
            let work = {
                let mut work = self.work.lock().unwrap();
                while self.epoch.load(Ordering::Acquire) == seen && !self.stop.load(Ordering::Acquire) {
                    work = self.wake.wait(work).unwrap();
                }
                *work
            };
            if self.stop.load(Ordering::Acquire) {
                return;
            }
            seen = self.epoch.load(Ordering::Acquire);
            let Work(f) = work.expect("the epoch changes with the work");
            // SAFETY: `run` waits for this thread
            let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*f)(i) }));
            if done.is_err() {
                self.panicked.store(true, Ordering::Release);
            }
            self.pending.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        {
            let _work = self.shared.work.lock().unwrap();
            self.shared.stop.store(true, Ordering::Release);
            self.shared.wake.notify_all();
        }
        self.threads.drain(..).for_each(|thread| drop(thread.join()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_thread_does_its_part() {
        for n in [1, 2, 5] {
            let pool = Pool::new(n);
            let sums: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            for round in 0..2000 {
                pool.run(&|i| {
                    sums[i].fetch_add(round, Ordering::Relaxed);
                });
                if round % 500 == 0 {
                    // long enough for the threads to fall asleep
                    std::thread::sleep(SPIN * 5);
                }
            }
            assert!(sums.iter().all(|s| s.load(Ordering::Relaxed) == 1999 * 1000), "{n} threads");
        }
    }

    #[test]
    fn every_piece_once() {
        let pool = Pool::new(3);
        for (n, piece) in [(0, 4), (1, 4), (100, 7), (64, 1)] {
            let seen: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.share(n, piece, &|range| {
                assert!(range.len() <= piece);
                range.for_each(|i| _ = seen[i].fetch_add(1, Ordering::Relaxed));
            });
            assert!(seen.iter().all(|s| s.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn a_panic_reaches_the_caller() {
        let pool = Pool::new(3);
        for culprit in 0..3 {
            let run = || pool.run(&|i| assert_ne!(i, culprit));
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).is_err());
            pool.run(&|_| ());
        }
    }
}
