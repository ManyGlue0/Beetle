//! Memory limits: every buffer reserves its size from a budget and gives it back when it is freed.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use anyhow::{Context, Result, bail};

pub struct Budget {
    kind: &'static str,
    limit: usize,
    /// What the smallest allocation takes; sizes are rounded up to it.
    page: usize,
    used: AtomicUsize,
}

impl Budget {
    pub(crate) fn new(kind: &'static str, limit: usize, page: usize) -> Arc<Self> {
        Arc::new(Self { kind, limit, page, used: AtomicUsize::new(0) })
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    pub fn used(&self) -> usize {
        self.used.load(Relaxed)
    }

    pub fn remaining(&self) -> usize {
        self.limit - self.used()
    }

    /// What a buffer of `bytes` counts for.
    pub fn charge(&self, bytes: usize) -> Result<usize> {
        bytes.max(1).checked_next_multiple_of(self.page).context("allocation size overflows")
    }

    pub(crate) fn reserve(self: &Arc<Self>, bytes: usize) -> Result<Reservation> {
        let bytes = self.charge(bytes)?;
        let grow = |used: usize| used.checked_add(bytes).filter(|&n| n <= self.limit);
        if let Err(used) = self.used.try_update(Relaxed, Relaxed, grow) {
            bail!("over the {} limit: {} MiB wanted, {} MiB left", self.kind, bytes >> 20, (self.limit - used) >> 20);
        }
        Ok(Reservation { budget: self.clone(), bytes })
    }
}

pub(crate) struct Reservation {
    budget: Arc<Budget>,
    bytes: usize,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservations_stay_inside_the_limit() {
        let b = Budget::new("test", 1024, 256);
        let first = b.reserve(700).unwrap(); // counts as 768
        assert_eq!((b.used(), b.remaining()), (768, 256));
        assert!(b.reserve(257).is_err());
        assert!(b.reserve(usize::MAX).is_err());
        let last = b.reserve(0).unwrap(); // at least a page
        assert_eq!(b.remaining(), 0);
        drop((first, last));
        assert!(b.reserve(1024).is_ok());
    }
}
