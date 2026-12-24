//! How much RAM is free.

/// RAM that programs can still take, with what the system uses only to keep files at hand; None if it does not tell.
#[cfg(windows)]
pub fn free_ram() -> Option<usize> {
    status().map(|status| status.available as usize)
}

/// What Windows can still promise to programs, in RAM and the page file. It counts VRAM too. None on other systems.
pub fn free_commit() -> Option<usize> {
    #[cfg(windows)]
    return status().map(|status| status.commit as usize);
    #[cfg(not(windows))]
    None
}

/// Have Windows grow the page file until it can promise `bytes` more. It does that when a program asks for memory, but
/// not when a driver does, which then fails. The memory is not used, and given back at once.
pub fn grow_commit(bytes: usize) {
    if free_commit().is_some_and(|left| left < bytes) {
        let mut asked: Vec<u8> = Vec::new();
        // if there is no more to be had, that is not an error yet
        let _ = asked.try_reserve_exact(bytes);
        std::hint::black_box(&asked);
    }
}

#[cfg(windows)]
#[repr(C)]
#[derive(Default)]
struct MemoryStatusEx {
    length: u32,
    load: u32,
    total: u64,
    available: u64,
    most_commit: u64,
    commit: u64,
    /// The address space and what is left of it.
    others: [u64; 3],
}

#[cfg(windows)]
fn status() -> Option<MemoryStatusEx> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx { length: size_of::<MemoryStatusEx>() as u32, ..Default::default() };
    // SAFETY: the struct is MEMORYSTATUSEX, with its length set
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    ok.then_some(status)
}

/// RAM that programs can still take, with what the system uses only to keep files at hand; None if it does not tell.
#[cfg(not(windows))]
pub fn free_ram() -> Option<usize> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find(|line| line.starts_with("MemAvailable:"))?;
    line.split_whitespace().nth(1)?.parse::<usize>().ok().map(|kib| kib << 10)
}

#[cfg(test)]
#[test]
fn there_is_some() {
    let free = free_ram().unwrap();
    assert!(free > 64 << 20 && free < 1 << 46, "{free} bytes");
    grow_commit(1 << 20);
    assert!(free_commit().is_none_or(|commit| commit > 64 << 20 && commit < 1 << 46));
}
