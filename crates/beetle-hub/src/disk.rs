//! Room on disks, and files that take none for what was not written yet.

use std::fs::File;
use std::path::Path;

/// Bytes that can still be written to the disk with this folder, or the nearest one above it that exists; None if the
/// system does not tell.
pub fn free_space(folder: &Path) -> Option<u64> {
    let folder = std::path::absolute(folder).ok()?;
    system::free_space(folder.ancestors().find(|f| f.is_dir())?)
}

/// Let the parts of a file that were not written take no room. Without it, writing far into a new file makes Windows
/// fill everything before with zeros first, for which all downloads of a hard disk wait.
pub fn set_sparse(file: &File) {
    system::set_sparse(file);
}

/// Write at a position, from many threads at the same time.
pub fn write_at(file: &File, data: &[u8], offset: u64) -> std::io::Result<()> {
    system::write_at(file, data, offset)
}

#[cfg(windows)]
mod system {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::{ffi::OsStrExt, fs::FileExt, io::AsRawHandle};
    use std::path::Path;
    use std::ptr::{null, null_mut};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(folder: *const u16, free: *mut u64, size: *mut u64, all_free: *mut u64) -> i32;
        fn DeviceIoControl(
            file: *mut c_void, code: u32, input: *const c_void, input_len: u32, output: *mut c_void, output_len: u32,
            returned: *mut u32, overlapped: *mut c_void,
        ) -> i32;
    }

    pub fn free_space(folder: &Path) -> Option<u64> {
        let wide: Vec<u16> = folder.as_os_str().encode_wide().chain([0]).collect();
        let mut free = 0;
        // SAFETY: the path ends with a zero, and the results that are not wanted may be null
        let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, null_mut(), null_mut()) } != 0;
        ok.then_some(free)
    }

    pub fn set_sparse(file: &File) {
        const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;
        let mut returned = 0;
        // SAFETY: the handle is open, and this call takes no buffers. If it fails, the file is an ordinary one.
        unsafe {
            DeviceIoControl(
                file.as_raw_handle(), FSCTL_SET_SPARSE, null(), 0, null_mut(), 0, &mut returned, null_mut(),
            );
        }
    }

    pub fn write_at(file: &File, mut data: &[u8], mut offset: u64) -> io::Result<()> {
        while !data.is_empty() {
            let n = file.seek_write(data, offset)?;
            if n == 0 {
                return Err(io::ErrorKind::WriteZero.into());
            }
            data = &data[n..];
            offset += n as u64;
        }
        Ok(())
    }
}

#[cfg(not(windows))]
mod system {
    use std::fs::File;
    use std::os::unix::fs::FileExt;
    use std::path::Path;
    use std::process::Command;

    /// From `df`, whose output POSIX lays down: the layout of `struct statvfs` differs between systems.
    pub fn free_space(folder: &Path) -> Option<u64> {
        let output = Command::new("df").args(["-P", "-k"]).arg(folder).output().ok()?;
        let text = String::from_utf8_lossy(&output.stdout).into_owned();
        text.lines().nth(1)?.split_whitespace().nth(3)?.parse::<u64>().ok().map(|kib| kib << 10)
    }

    /// Files are sparse as they are.
    pub fn set_sparse(_: &File) {}

    pub fn write_at(file: &File, data: &[u8], offset: u64) -> std::io::Result<()> {
        file.write_all_at(data, offset)
    }
}

#[cfg(test)]
#[test]
fn there_is_some() {
    let free = free_space(&std::env::temp_dir().join("not/there")).unwrap();
    assert!(free < 1 << 60, "{free} bytes");
}
