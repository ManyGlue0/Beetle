//! How much RAM is free.

/// RAM that programs can still take, with what the system uses only to keep files at hand; None if it does not tell.
#[cfg(windows)]
pub fn free_ram() -> Option<usize> {
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatusEx {
        length: u32,
        load: u32,
        total: u64,
        available: u64,
        /// The page file, the address space and what is left of it.
        others: [u64; 5],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx { length: size_of::<MemoryStatusEx>() as u32, ..Default::default() };
    // SAFETY: the struct is MEMORYSTATUSEX, with its length set
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    ok.then_some(status.available as usize)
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
}
