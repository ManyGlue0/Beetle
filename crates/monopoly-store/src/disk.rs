//! Reads that bypass the system's file cache, on a few threads. The store keeps its own copies in RAM, and a second
//! one in the file cache would only take memory away from them.

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, ensure};

/// Offsets, lengths and addresses of direct reads are multiples of this.
pub const PAGE: usize = 4096;

/// Open a file for direct reads (or direct writes, which replace what it holds).
pub fn open_direct(path: &Path, write: bool) -> Result<File> {
    let mut options = OpenOptions::new();
    options.read(!write).write(write).create(write).truncate(write);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const NO_BUFFERING: u32 = 0x2000_0000;
        const RANDOM_ACCESS: u32 = 0x1000_0000;
        options.custom_flags(if write { NO_BUFFERING } else { NO_BUFFERING | RANDOM_ACCESS });
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        const O_DIRECT: i32 = 0o40000;
        let buffered = options.clone();
        options.custom_flags(O_DIRECT);
        // some file systems, such as one in RAM, know no direct reads
        if let Err(e) = options.open(path)
            && e.kind() == io::ErrorKind::InvalidInput
        {
            options = buffered;
        }
    }
    options.open(path).with_context(|| format!("opening {}", path.display()))
}

/// Fill the buffer from `offset` on, in a file opened with `open_direct`. Fewer bytes than its length mean
/// that the file ends there.
pub fn read_at(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
    let mut got = 0;
    while got < buf.len() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, &mut buf[got..], offset + got as u64);
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, &mut buf[got..], offset + got as u64);
        match n {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
        // the end of a file is seldom a multiple of a page, and nothing can follow it
        if !got.is_multiple_of(PAGE) {
            break;
        }
    }
    Ok(got)
}

pub fn write_at(file: &File, offset: u64, buf: &[u8]) -> io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_write(file, &buf[done..], offset + done as u64)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::write_at(file, &buf[done..], offset + done as u64)?;
        done += n;
    }
    Ok(())
}

/// Bytes per second that a file's disk reads in pieces of the size of experts from all over the file. It takes about
/// half a second.
pub fn speed(path: &Path) -> Result<f64> {
    const PIECE: usize = 2 << 20;
    let file = open_direct(path, false)?;
    let pieces = file.metadata()?.len() / PIECE as u64;
    ensure!(pieces > 0, "{} is too small to measure", path.display());
    let next = AtomicU64::new(0);
    let start = Instant::now();
    let read = std::thread::scope(|s| {
        let work = || -> io::Result<usize> {
            let (mut buffer, mut bytes) = (Pages::new(PIECE), 0);
            while start.elapsed() < Duration::from_millis(500) {
                // steps by the golden ratio come near to no earlier piece
                let i = next.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let piece = ((u128::from(i) * u128::from(pieces)) >> 64) as u64;
                bytes += read_at(&file, piece * PIECE as u64, buffer.get())?;
            }
            Ok(bytes)
        };
        let threads: Vec<_> = (0..8).map(|_| s.spawn(work)).collect();
        threads.into_iter().map(|t| t.join().expect("reading does not panic")).sum::<io::Result<usize>>()
    });
    Ok(read? as f64 / start.elapsed().as_secs_f64())
}

/// Memory for direct reads and writes.
pub struct Pages {
    raw: Vec<u8>,
    start: usize,
    len: usize,
}

impl Pages {
    pub fn new(len: usize) -> Self {
        let len = len.next_multiple_of(PAGE);
        let raw = vec![0; len + PAGE];
        let start = raw.as_ptr().align_offset(PAGE);
        Self { raw, start, len }
    }

    pub fn get(&mut self) -> &mut [u8] {
        &mut self.raw[self.start..self.start + self.len]
    }
}

/// Bytes of a file and where they go.
pub struct Read {
    /// Which of the readers' files.
    pub file: usize,
    pub offset: u64,
    /// May go past the end of the file.
    pub len: usize,
    /// How many of them the file must have.
    pub need: usize,
    pub dst: *mut u8,
}

struct Job {
    id: u64,
    read: Read,
}

// SAFETY: whoever queues a read promises that the memory is there and that nothing else uses it
unsafe impl Send for Job {}

#[derive(Default)]
struct Queue {
    urgent: VecDeque<Job>,
    early: VecDeque<Job>,
    quit: bool,
    running: usize,
    /// Time with at least one read running, and since when there is one.
    busy: Duration,
    since: Option<Instant>,
}

type Shared = (Mutex<Queue>, Condvar);

fn lock(shared: &Shared) -> MutexGuard<'_, Queue> {
    shared.0.lock().unwrap_or_else(|e| e.into_inner())
}

/// Threads that read, urgent reads first.
pub struct Readers {
    shared: Arc<Shared>,
    finished: mpsc::Receiver<(u64, Result<usize, String>)>,
    threads: Vec<JoinHandle<()>>,
    next_id: u64,
}

impl Readers {
    pub fn new(paths: &[PathBuf], threads: usize) -> Result<Self> {
        let shared: Arc<Shared> = Arc::default();
        let (send, finished) = mpsc::channel();
        let mut readers = Self { shared, finished, threads: Vec::new(), next_id: 0 };
        for i in 0..threads.max(1) {
            let files = paths.iter().map(|p| open_direct(p, false)).collect::<Result<Vec<_>>>()?;
            let (shared, send) = (readers.shared.clone(), send.clone());
            let work = move || {
                while let Some(job) = take(&shared) {
                    let got = run(&files, &job.read);
                    end(&shared);
                    if send.send((job.id, got)).is_err() {
                        return;
                    }
                }
            };
            readers.threads.push(std::thread::Builder::new().name(format!("reader-{i}")).spawn(work)?);
        }
        Ok(readers)
    }

    /// Queue reads that belong together; each finishes on its own, under the id returned here.
    ///
    /// # Safety
    /// The memory must stay, and nothing may use it, until the read has finished or the readers are gone.
    pub unsafe fn submit(&mut self, reads: impl IntoIterator<Item = Read>, urgent: bool) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let mut queue = lock(&self.shared);
        let jobs = reads.into_iter().map(|read| Job { id, read });
        if urgent { queue.urgent.extend(jobs) } else { queue.early.extend(jobs) }
        drop(queue);
        self.shared.1.notify_all();
        id
    }

    /// Make reads urgent that were not.
    pub fn promote(&self, id: u64) {
        let queue = &mut *lock(&self.shared);
        while let Some(i) = queue.early.iter().position(|job| job.id == id) {
            queue.urgent.extend(queue.early.remove(i));
        }
    }

    /// The next read that has finished, with its bytes; None if there is none yet and `wait` is not set.
    pub fn next(&self, wait: bool) -> Result<Option<(u64, Result<usize, String>)>> {
        match wait {
            true => self.finished.recv().map(Some).map_err(|_| anyhow!("the reader threads are gone")),
            false => Ok(self.finished.try_recv().ok()),
        }
    }

    /// How long at least one read was running.
    pub fn busy(&self) -> Duration {
        let queue = lock(&self.shared);
        queue.busy + queue.since.map_or(Duration::ZERO, |t| t.elapsed())
    }
}

impl Drop for Readers {
    /// Waits for the reads that are running; those still queued are dropped.
    fn drop(&mut self) {
        let mut queue = lock(&self.shared);
        queue.quit = true;
        queue.urgent.clear();
        queue.early.clear();
        drop(queue);
        self.shared.1.notify_all();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

fn take(shared: &Shared) -> Option<Job> {
    let mut queue = lock(shared);
    loop {
        if queue.quit {
            return None;
        }
        if let Some(job) = queue.urgent.pop_front().or_else(|| queue.early.pop_front()) {
            queue.running += 1;
            queue.since.get_or_insert_with(Instant::now);
            return Some(job);
        }
        queue = shared.1.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

fn end(shared: &Shared) {
    let mut queue = lock(shared);
    queue.running -= 1;
    if queue.running == 0 {
        let since = queue.since.take();
        queue.busy += since.map_or(Duration::ZERO, |t| t.elapsed());
    }
}

fn run(files: &[File], read: &Read) -> Result<usize, String> {
    // SAFETY: `submit` was promised that the memory is there and unused
    let buf = unsafe { std::slice::from_raw_parts_mut(read.dst, read.len) };
    match read_at(&files[read.file], read.offset, buf) {
        Ok(got) if got < read.need => {
            Err(format!("the file ends early: {got} of {} bytes at {} (is it complete?)", read.need, read.offset))
        }
        Ok(got) => Ok(got),
        Err(e) => Err(format!("reading {} bytes at {}: {e}", read.len, read.offset)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str, len: usize) -> PathBuf {
        let path = std::env::temp_dir().join(format!("monopoly-disk-{}-{name}", std::process::id()));
        std::fs::write(&path, (0..len).map(|i| (i % 251) as u8).collect::<Vec<_>>()).unwrap();
        path
    }

    #[test]
    fn reads_land_where_they_should() {
        let path = file("land", 10 * PAGE + 100);
        let mut readers = Readers::new(std::slice::from_ref(&path), 3).unwrap();
        let mut bufs: Vec<Pages> = (0..10).map(|_| Pages::new(2 * PAGE)).collect();
        let read = |i: usize, need, dst: &mut Pages| Read {
            file: 0,
            offset: (i * PAGE) as u64,
            len: 2 * PAGE,
            need,
            dst: dst.get().as_mut_ptr(),
        };
        for (i, buf) in bufs.iter_mut().enumerate() {
            let id = unsafe { readers.submit([read(i, PAGE + 100, buf)], i % 2 == 0) };
            assert_eq!(id, i as u64);
            readers.promote(id);
        }
        for _ in 0..10 {
            let (id, got) = readers.next(true).unwrap().unwrap();
            assert_eq!(got.unwrap(), if id == 9 { PAGE + 100 } else { 2 * PAGE });
        }
        for (i, buf) in bufs.iter_mut().enumerate() {
            assert!(buf.get()[..PAGE + 100].iter().enumerate().all(|(k, &b)| b == ((i * PAGE + k) % 251) as u8));
        }
        // more than the file has
        unsafe { readers.submit([read(9, PAGE + 101, &mut bufs[0])], true) };
        assert!(readers.next(true).unwrap().unwrap().1.unwrap_err().contains("ends early"));
        assert!(readers.next(false).unwrap().is_none());
        assert!(readers.busy() > Duration::ZERO);
        drop(readers);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn no_thread_writes_after_the_readers_are_gone() {
        let path = file("gone", 4 << 20);
        let mut readers = Readers::new(std::slice::from_ref(&path), 4).unwrap();
        let mut bufs: Vec<Pages> = (0..64).map(|_| Pages::new(1 << 20)).collect();
        for (i, buf) in bufs.iter_mut().enumerate() {
            let dst = buf.get().as_mut_ptr();
            let read = Read { file: 0, offset: ((i % 4) << 20) as u64, len: 1 << 20, need: 1 << 20, dst };
            unsafe { readers.submit([read], i % 2 == 0) };
        }
        let shared = readers.shared.clone();
        drop(readers);
        // every thread has given back its share of the queue
        assert_eq!(Arc::strong_count(&shared), 1);
        assert_eq!(lock(&shared).running, 0);
        std::fs::remove_file(path).unwrap();
    }
}
