//! GGUF (v2 and v3) reader. A model split into `name-00001-of-0000N.gguf` files opens as one model, from any of its
//! files.
//!
//! [`Header`] is the metadata and the tensor directory, all that planning and tokenizing need. [`Gguf`] adds the
//! memory-mapped tensor data.
//!
//! Files are untrusted: every count, length and size is bounded and computed with checked arithmetic, so a crafted
//! header gives an error, not a panic, a huge allocation or a wrapped size that passes the bounds checks.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;

use crate::types::GgmlType;

/// Threads that read a large tensor.
const READERS: usize = 4;
/// Most tensors or metadata keys a header may declare.
const MAX_COUNT: u64 = 1 << 20;
/// Longest metadata string, in bytes.
const MAX_STRING: u64 = 1 << 26;
/// Longest metadata array, in elements.
const MAX_ARRAY: u64 = 1 << 24;
/// Most elements allocated from a declared count before they are read.
const MAX_PREALLOC: u64 = 65536;
/// Deepest array nesting (an array of arrays).
const MAX_DEPTH: u32 = 2;
/// Largest `general.alignment`.
const MAX_ALIGN: u64 = 1 << 20;
const PAGE: usize = 4096;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v.into()),
            Value::U16(v) => Some(v.into()),
            Value::U32(v) => Some(v.into()),
            Value::U64(v) => Some(v),
            Value::I8(v) => v.try_into().ok(),
            Value::I16(v) => v.try_into().ok(),
            Value::I32(v) => v.try_into().ok(),
            Value::I64(v) => v.try_into().ok(),
            Value::Bool(v) => Some(v.into()),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v.into()),
            Value::F64(v) => Some(v),
            Value::I8(v) => Some(v.into()),
            Value::I16(v) => Some(v.into()),
            Value::I32(v) => Some(v.into()),
            Value::I64(v) => Some(v as f64),
            _ => self.as_u64().map(|v| v as f64),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self { Some(s) } else { None }
    }

    pub fn as_arr(&self) -> Option<&[Value]> {
        if let Value::Arr(a) = self { Some(a) } else { None }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: `dims[0]` is the contiguous (row) dimension. 1 to 4 dimensions, none of them 0.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Which of the model's files holds the data.
    pub shard: usize,
    /// Absolute byte offset in that file.
    pub offset: u64,
    pub n_bytes: u64,
}

impl TensorInfo {
    /// Values in a row.
    pub fn row_len(&self) -> usize {
        self.dims[0] as usize
    }

    /// Rows, over all the other dimensions.
    pub fn n_rows(&self) -> usize {
        self.dims[1..].iter().product::<u64>() as usize
    }

    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    pub fn row_bytes(&self) -> usize {
        self.n_bytes as usize / self.n_rows()
    }
}

/// Metadata (the first file's) and the tensors of all the model's files.
#[derive(Default)]
pub struct Header {
    pub kv: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub paths: Vec<PathBuf>,
    index: HashMap<String, usize>,
}

impl Header {
    /// Read the headers of a model. The tensor data does not have to be there (a header-only copy, a download still
    /// running).
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::read_files(parts(path.as_ref())?, false)
    }

    /// Read one file on its own, without looking for the other parts of a split model.
    pub fn read_part(path: impl AsRef<Path>) -> Result<Self> {
        let file = open(path.as_ref())?;
        let (kv, tensors) = read_header(&file, path.as_ref(), 0, false)?;
        Self::new(kv, tensors, vec![path.as_ref().to_path_buf()])
    }

    /// The family of the model a file belongs to, without reading the rest of its header.
    pub fn read_arch(path: impl AsRef<Path>) -> Result<String> {
        let file = open(path.as_ref())?;
        let len = file.metadata()?.len();
        let mut r = Reader { r: BufReader::new(file), pos: 0, len };
        let (_, n_kv) = r.start()?;
        for _ in 0..n_kv {
            let (key, value) = r.entry()?;
            if key == "general.architecture" {
                return value.as_str().map(str::to_owned).context("general.architecture is not a text");
            }
        }
        bail!("no general.architecture")
    }

    /// Read the headers of a model from its files, opened by `open` in their order. Of a file somewhere else, no more
    /// than the header is read.
    pub fn read_from<R: Read>(paths: Vec<PathBuf>, mut open: impl FnMut(usize) -> Result<(R, u64)>) -> Result<Self> {
        Self::join(paths, |shard, path| {
            let (r, len) = open(shard)?;
            let r = BufReader::with_capacity(1 << 16, r);
            parse_header(r, len, shard, true).with_context(|| format!("reading {}", path.display()))
        })
    }

    fn read_files(paths: Vec<PathBuf>, check_len: bool) -> Result<Self> {
        Self::join(paths, |shard, path| read_header(&open(path)?, path, shard, check_len))
    }

    fn join(paths: Vec<PathBuf>, mut read: impl FnMut(usize, &Path) -> Result<RawHeader>) -> Result<Self> {
        let mut kv = HashMap::new();
        let mut tensors = Vec::new();
        for (shard, path) in paths.iter().enumerate() {
            let (shard_kv, mut t) = read(shard, path)?;
            if shard == 0 {
                kv = shard_kv;
            }
            tensors.append(&mut t);
        }
        if let Some(n) = kv.get("split.count").and_then(Value::as_u64) {
            // a file whose name lost its -0000X-of-0000N suffix would otherwise open with most tensors missing
            ensure!(
                n.max(1) == paths.len() as u64,
                "{} is part of a model in {n} files; keep their original names",
                paths[0].display()
            );
        }
        if let Some(n) = kv.get("split.tensors.count").and_then(Value::as_u64) {
            ensure!(n == tensors.len() as u64, "the model lists {n} tensors, its files hold {}", tensors.len());
        }
        Self::new(kv, tensors, paths)
    }

    /// Metadata without tensors, for tests.
    pub fn from_metadata(kv: HashMap<String, Value>) -> Self {
        Self { kv, ..Default::default() }
    }

    pub fn new(kv: HashMap<String, Value>, tensors: Vec<TensorInfo>, paths: Vec<PathBuf>) -> Result<Self> {
        let mut index = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            ensure!(index.insert(t.name.clone(), i).is_none(), "tensor `{}` appears twice", t.name);
        }
        Ok(Self { kv, tensors, paths, index })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn require(&self, name: &str) -> Result<&TensorInfo> {
        self.tensor(name).with_context(|| format!("missing tensor `{name}`"))
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.kv.get(key)
    }

    pub fn u64(&self, key: &str) -> Result<u64> {
        self.get(key).and_then(Value::as_u64).with_context(|| format!("missing or invalid metadata `{key}`"))
    }

    pub fn f64(&self, key: &str) -> Result<f64> {
        self.get(key).and_then(Value::as_f64).with_context(|| format!("missing or invalid metadata `{key}`"))
    }

    pub fn str(&self, key: &str) -> Result<&str> {
        self.get(key).and_then(Value::as_str).with_context(|| format!("missing or invalid metadata `{key}`"))
    }

    pub fn arr(&self, key: &str) -> Result<&[Value]> {
        self.get(key).and_then(Value::as_arr).with_context(|| format!("missing or invalid metadata `{key}`"))
    }

    /// `general.architecture`, which decides the model family.
    pub fn arch(&self) -> Result<&str> {
        self.str("general.architecture")
    }
}

type Warmer = (Arc<AtomicBool>, JoinHandle<()>);

fn read_at(file: &File, offset: u64, out: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::read_exact_at(file, out, offset);
    #[cfg(windows)]
    {
        let mut done = 0;
        while done < out.len() {
            match std::os::windows::fs::FileExt::seek_read(file, &mut out[done..], offset + done as u64)? {
                0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                n => done += n,
            }
        }
        Ok(())
    }
}

/// A model whose tensor data is mapped into memory.
pub struct Gguf {
    header: Header,
    /// Background reads started by `warm`: stop flag and thread. Stopped and joined before the maps go.
    warmers: Mutex<Vec<Warmer>>,
    maps: Vec<Mmap>,
    files: Vec<File>,
}

impl Deref for Gguf {
    type Target = Header;
    fn deref(&self) -> &Header {
        &self.header
    }
}

impl Drop for Gguf {
    fn drop(&mut self) {
        let warmers = std::mem::take(self.warmers.get_mut().unwrap_or_else(|e| e.into_inner()));
        warmers.iter().for_each(|(stop, _)| stop.store(true, Ordering::Relaxed));
        for (_, thread) in warmers {
            let _ = thread.join();
        }
    }
}

impl Gguf {
    /// Open a model from any of its files. Every tensor must lie inside its file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let header = Header::read_files(parts(path.as_ref())?, true)?;
        let files = header.paths.iter().map(|p| open(p)).collect::<Result<Vec<_>>>()?;
        let maps = files
            .iter()
            .zip(&header.paths)
            // SAFETY: a read-only map of a model file, which nothing here modifies.
            .map(|(file, p)| unsafe { Mmap::map(file) }.with_context(|| format!("mapping {}", p.display())))
            .collect::<Result<Vec<_>>>()?;
        for t in &header.tensors {
            ensure!(t.offset + t.n_bytes <= maps[t.shard].len() as u64, "{}: the file changed while opening", t.name);
        }
        Ok(Self { header, maps, files, warmers: Default::default() })
    }

    /// The raw bytes of one of this model's tensors.
    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        &self.maps[t.shard][t.offset as usize..(t.offset + t.n_bytes) as usize]
    }

    /// Drop a tensor's pages from this process's working set once it has been copied elsewhere. Otherwise loading
    /// keeps the whole file resident until the model closes. The pages stay in the OS file cache, and reading the
    /// tensor again faults them back in.
    pub fn release(&self, t: &TensorInfo) {
        #[cfg(windows)]
        {
            let data = self.data(t);
            // on pages that are not locked, VirtualUnlock removes them from the working set (and returns an error)
            unsafe { win::VirtualUnlock(data.as_ptr().cast(), data.len()) };
        }
        #[cfg(unix)]
        {
            let (off, len) = (t.offset as usize, t.n_bytes as usize);
            let _ =
                unsafe { self.maps[t.shard].unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, off, len) };
        }
    }

    /// Read a tensor with several threads. `memory` is only there to be used again. For large tensors that are copied
    /// elsewhere only once this is much faster than going through the map, which takes a page fault every 4 KiB.
    pub fn read<'a>(&self, t: &TensorInfo, memory: &'a mut Vec<u8>) -> Result<&'a [u8]> {
        const PART: usize = 1 << 20;
        let n = t.n_bytes as usize;
        if memory.len() < n {
            memory.resize(n, 0);
        }
        let out = &mut memory[..n];
        let part = out.len().div_ceil(READERS).next_multiple_of(PART);
        let read = |(i, out): (usize, &mut [u8])| read_at(&self.files[t.shard], t.offset + (i * part) as u64, out);
        let done = match out.len() <= part {
            true => read((0, &mut *out)),
            false => std::thread::scope(|s| {
                let threads: Vec<_> = out.chunks_mut(part).enumerate().map(|p| s.spawn(move || read(p))).collect();
                threads.into_iter().try_for_each(|t| t.join().expect("reading does not panic"))
            }),
        };
        done.with_context(|| format!("reading {}", t.name))?;
        Ok(out)
    }

    /// Ask the OS to read byte ranges (offset into `t`, length) all at once: random rows then load with concurrent
    /// I/O, not one page fault after another. On Windows only pages outside the working set are asked for, since the
    /// call costs ~0.2 ms even for cached pages.
    pub fn prefetch(&self, t: &TensorInfo, ranges: &[(usize, usize)]) {
        let data = self.data(t);
        let inside = |&&(o, n): &&(usize, usize)| o.checked_add(n).is_some_and(|end| end <= data.len());
        #[cfg(windows)]
        {
            let base = data.as_ptr() as usize;
            let mut pages: Vec<win::WorkingSetInfo> = Vec::new();
            for &(o, n) in ranges.iter().filter(inside) {
                let (a, b) = ((base + o) & !(PAGE - 1), base + o + n.max(1));
                pages.extend((a..b).step_by(PAGE).map(|addr| win::WorkingSetInfo { addr, attr: 0 }));
            }
            unsafe {
                let process = win::GetCurrentProcess();
                let bytes = std::mem::size_of_val(&pages[..]) as u32;
                let known = win::K32QueryWorkingSetEx(process, pages.as_mut_ptr(), bytes) != 0;
                // attr bit 0: the page is in the working set
                let missing: Vec<win::Range> = pages
                    .iter()
                    .filter(|p| !known || p.attr & 1 == 0)
                    .map(|p| win::Range { addr: p.addr, len: PAGE })
                    .collect();
                if !missing.is_empty() {
                    win::PrefetchVirtualMemory(process, missing.len(), missing.as_ptr(), 0);
                }
            }
        }
        #[cfg(unix)]
        for &(o, n) in ranges.iter().filter(inside) {
            let _ = self.maps[t.shard].advise_range(memmap2::Advice::WillNeed, t.offset as usize + o, n);
        }
    }

    /// Read a tensor in on a background thread, touching every page so that it stays in the working set: a table
    /// read at random rows is then served from RAM. Until it is through, reads still work, page by page.
    pub fn warm(&self, t: &TensorInfo) {
        let data = self.data(t);
        let (base, len) = (data.as_ptr() as usize, data.len());
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let thread = std::thread::spawn(move || {
            #[cfg(windows)]
            unsafe {
                win::SetThreadPriority(win::GetCurrentThread(), win::THREAD_PRIORITY_BELOW_NORMAL);
            }
            const CHUNK: usize = 16 << 20;
            const WARM_SPARE: usize = 3 << 30;
            for start in (0..len).step_by(CHUNK) {
                // more than there is room for would only push something else out
                if flag.load(Ordering::Relaxed) || crate::free_ram().is_some_and(|free| free < WARM_SPARE) {
                    return;
                }
                let n = CHUNK.min(len - start);
                #[cfg(windows)]
                unsafe {
                    let range = win::Range { addr: base + start, len: n };
                    win::PrefetchVirtualMemory(win::GetCurrentProcess(), 1, &range, 0);
                }
                for p in (start..start + n).step_by(PAGE) {
                    // SAFETY: inside the map, which outlives this thread (joined in drop)
                    unsafe { std::ptr::read_volatile((base + p) as *const u8) };
                }
            }
        });
        self.warmers.lock().unwrap().push((stop, thread));
    }

    /// Wait for the reads started by `warm` (benchmarks: a cold table skews them).
    pub fn wait_warm(&self) {
        for (_, thread) in self.warmers.lock().unwrap().drain(..) {
            let _ = thread.join();
        }
    }
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;

    pub const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
    #[repr(C)]
    pub struct Range {
        pub addr: usize,
        pub len: usize,
    }
    #[repr(C)]
    pub struct WorkingSetInfo {
        pub addr: usize,
        pub attr: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn GetCurrentThread() -> *mut c_void;
        pub fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32;
        pub fn PrefetchVirtualMemory(process: *mut c_void, n: usize, ranges: *const Range, flags: u32) -> i32;
        pub fn K32QueryWorkingSetEx(process: *mut c_void, info: *mut WorkingSetInfo, bytes: u32) -> i32;
        pub fn VirtualUnlock(addr: *const c_void, len: usize) -> i32;
    }
}

fn open(path: &Path) -> Result<File> {
    File::open(path).with_context(|| format!("opening {}", path.display()))
}

/// `foo-00002-of-00004` gives `("foo", 4)`; None without the pattern, an error when its numbers make no sense.
pub fn split_name(stem: &str) -> Result<Option<(&str, usize)>> {
    const TAIL: usize = "-00001-of-00002".len();
    let bytes = stem.as_bytes();
    let Some(cut) = bytes.len().checked_sub(TAIL).filter(|&c| c > 0) else { return Ok(None) };
    let tail = &bytes[cut..];
    let number = |s: &[u8]| {
        s.iter().try_fold(0usize, |a, &c| c.is_ascii_digit().then(|| a * 10 + (c - b'0') as usize))
    };
    let (Some(no), Some(total)) = (number(&tail[1..6]), number(&tail[10..])) else { return Ok(None) };
    if tail[0] != b'-' || &tail[6..10] != b"-of-" {
        return Ok(None);
    }
    ensure!((1..=9999).contains(&total) && (1..=total).contains(&no), "{stem}: part {no} of {total} makes no sense");
    Ok(Some((&stem[..cut], total))) // the tail is ASCII, so this is a char boundary
}

/// The folder beside a model's files with the last part of it, if all its quantizations share that: the n-gram table of
/// Qwen4 in some repositories. The file can have any name.
pub const SHARED: &str = "ngram";

/// All files of the model `path` belongs to.
pub fn parts(path: &Path) -> Result<Vec<PathBuf>> {
    let name = path.file_name().and_then(|n| n.to_str()).with_context(|| format!("bad path {}", path.display()))?;
    let Some((base, total)) = split_name(name.strip_suffix(".gguf").unwrap_or(name))? else {
        return Ok(vec![path.to_path_buf()]);
    };
    let mut paths: Vec<PathBuf> =
        (1..=total).map(|i| path.with_file_name(format!("{base}-{i:05}-of-{total:05}.gguf"))).collect();
    if let Some(last) = paths.last_mut().filter(|last| total > 1 && !last.is_file())
        && let Some(shared) = shared(path)
    {
        *last = shared;
    }
    if let Some(p) = paths.iter().find(|p| !p.is_file()) {
        bail!("missing {} (a split model needs all its {total} files in one folder)", p.display());
    }
    Ok(paths)
}

/// The most exact of the last parts that the quantizations beside `path` share.
fn shared(path: &Path) -> Option<PathBuf> {
    let files = std::fs::read_dir(path.with_file_name(SHARED)).ok()?.filter_map(|entry| Some(entry.ok()?.path()));
    let files = files.filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "gguf"));
    files.max_by_key(|p| std::fs::metadata(p).map_or(0, |m| m.len()))
}

struct Reader<R: Read> {
    r: R,
    pos: u64,
    /// Length of the input: nothing inside it can be longer than what is left.
    len: u64,
}

impl<R: Read> Reader<R> {
    fn remaining(&self) -> u64 {
        self.len.saturating_sub(self.pos)
    }

    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b).with_context(|| format!("the header ends at byte {}", self.pos))?;
        self.pos += N as u64;
        Ok(b)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    /// The start of a file: how many tensors and metadata keys it has.
    fn start(&mut self) -> Result<(u64, u64)> {
        ensure!(&self.bytes::<4>()? == b"GGUF", "not a GGUF file");
        let version = self.u32()?;
        ensure!((2..=3).contains(&version), "GGUF version {version} is not supported");
        let (n_tensors, n_kv) = (self.u64()?, self.u64()?);
        ensure!(
            n_tensors <= MAX_COUNT && n_kv <= MAX_COUNT,
            "implausible header: {n_tensors} tensors, {n_kv} metadata keys"
        );
        Ok((n_tensors, n_kv))
    }

    /// A metadata key with its value.
    fn entry(&mut self) -> Result<(String, Value)> {
        let key = self.string()?;
        let ty = self.u32()?;
        let value = self.value(ty, 0).with_context(|| format!("metadata `{key}`"))?;
        Ok((key, value))
    }

    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        ensure!(n <= MAX_STRING && n <= self.remaining(), "string too long ({n} bytes)");
        let mut v = Vec::new();
        (&mut self.r).take(n).read_to_end(&mut v)?;
        ensure!(v.len() as u64 == n, "truncated string");
        self.pos += n;
        Ok(String::from_utf8(v).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }

    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(u8::from_le_bytes(self.bytes()?)),
            1 => Value::I8(i8::from_le_bytes(self.bytes()?)),
            2 => Value::U16(u16::from_le_bytes(self.bytes()?)),
            3 => Value::I16(i16::from_le_bytes(self.bytes()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.bytes()?)),
            6 => Value::F32(f32::from_le_bytes(self.bytes()?)),
            7 => Value::Bool(self.bytes::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                ensure!(depth < MAX_DEPTH, "metadata arrays nested too deeply");
                let (elem, n) = (self.u32()?, self.u64()?);
                // every element takes at least one byte of the file
                ensure!(n <= MAX_ARRAY && n <= self.remaining(), "metadata array too long ({n} elements)");
                let mut v = Vec::with_capacity(n.min(MAX_PREALLOC) as usize);
                for _ in 0..n {
                    v.push(self.value(elem, depth + 1)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.bytes()?)),
            12 => Value::F64(f64::from_le_bytes(self.bytes()?)),
            _ => bail!("unknown GGUF value type {ty}"),
        })
    }
}

type RawHeader = (HashMap<String, Value>, Vec<TensorInfo>);

fn read_header(file: &File, path: &Path, shard: usize, check_len: bool) -> Result<RawHeader> {
    let len = file.metadata()?.len();
    parse_header(BufReader::with_capacity(1 << 20, file), len, shard, check_len)
        .with_context(|| format!("reading {}", path.display()))
}

/// Parse the header of a file of `len` bytes. With `check_len` every tensor must lie inside it.
fn parse_header(r: impl Read, len: u64, shard: usize, check_len: bool) -> Result<RawHeader> {
    let mut r = Reader { r, pos: 0, len };
    let (n_tensors, n_kv) = r.start()?;
    let mut kv = HashMap::with_capacity(n_kv.min(MAX_PREALLOC) as usize);
    for _ in 0..n_kv {
        let (key, value) = r.entry()?;
        kv.insert(key, value);
    }
    let align = match kv.get("general.alignment") {
        None => 32,
        Some(v) => v
            .as_u64()
            .filter(|a| a.is_power_of_two() && *a <= MAX_ALIGN)
            .with_context(|| format!("invalid general.alignment {v:?}"))?,
    };
    let mut tensors = Vec::with_capacity(n_tensors.min(MAX_PREALLOC) as usize);
    for _ in 0..n_tensors {
        let name = r.string()?;
        let n_dims = r.u32()?;
        ensure!((1..=4).contains(&n_dims), "tensor {name}: {n_dims} dimensions");
        let dims = (0..n_dims).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
        ensure!(!dims.contains(&0), "tensor {name}: zero dimension in {dims:?}");
        let id = r.u32()?;
        let ty = GgmlType::from_id(id).with_context(|| format!("tensor {name}: unknown ggml type {id}"))?;
        let offset = r.u64()?; // from the start of the data for now
        let n_bytes = dims[1..]
            .iter()
            .try_fold(ty.row_bytes(dims[0]).unwrap_or(0), |a, &d| a.checked_mul(d))
            .filter(|&n| n > 0 && dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).is_some())
            .with_context(|| format!("tensor {name}: bad shape {dims:?} for {ty}"))?;
        tensors.push(TensorInfo { name, dims, ty, shard, offset, n_bytes });
    }
    let data_start = r.pos.div_ceil(align) * align; // r.pos <= len: no overflow
    for t in &mut tensors {
        let end = data_start.checked_add(t.offset).and_then(|o| Some((o, o.checked_add(t.n_bytes)?)));
        let (offset, end) = end.with_context(|| format!("tensor {}: offset overflows", t.name))?;
        ensure!(!check_len || end <= len, "tensor {} runs past the end of the file (incomplete download?)", t.name);
        t.offset = offset;
    }
    Ok((kv, tensors))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny GGUF writer.
    #[derive(Default)]
    struct Writer {
        kv: Vec<u8>,
        n_kv: u64,
        tensors: Vec<u8>,
        n_tensors: u64,
    }

    fn put_str(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }

    impl Writer {
        fn kv(mut self, key: &str, ty: u32, body: &[u8]) -> Self {
            put_str(&mut self.kv, key);
            self.kv.extend(ty.to_le_bytes());
            self.kv.extend(body);
            self.n_kv += 1;
            self
        }

        fn tensor(mut self, name: &str, dims: &[u64], ty: u32, offset: u64) -> Self {
            put_str(&mut self.tensors, name);
            self.tensors.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| self.tensors.extend(d.to_le_bytes()));
            self.tensors.extend(ty.to_le_bytes());
            self.tensors.extend(offset.to_le_bytes());
            self.n_tensors += 1;
            self
        }

        fn build(self, data: usize) -> Vec<u8> {
            let (n_tensors, n_kv) = (self.n_tensors, self.n_kv);
            self.build_counts(n_tensors, n_kv, data)
        }

        /// The header with these counts, then `data` zero bytes from the aligned data start on.
        fn build_counts(self, n_tensors: u64, n_kv: u64, data: usize) -> Vec<u8> {
            let mut b = b"GGUF".to_vec();
            b.extend(3u32.to_le_bytes());
            b.extend(n_tensors.to_le_bytes());
            b.extend(n_kv.to_le_bytes());
            b.extend(&self.kv);
            b.extend(&self.tensors);
            b.resize(b.len().next_multiple_of(32) + data, 0);
            b
        }
    }

    fn w() -> Writer {
        Writer::default()
    }

    fn parse(b: &[u8]) -> Result<RawHeader> {
        parse_header(b, b.len() as u64, 0, true)
    }

    fn rejected(b: &[u8], why: &str) {
        let e = format!("{:#}", parse(b).expect_err("must be rejected"));
        assert!(e.contains(why), "expected `{why}` in `{e}`");
    }

    /// An array value: element type, declared length, elements.
    fn array(elem: u32, n: u64, body: &[u8]) -> Vec<u8> {
        [&elem.to_le_bytes()[..], &n.to_le_bytes()[..], body].concat()
    }

    #[test]
    fn valid_file() {
        let b = w().kv("general.alignment", 4, &32u32.to_le_bytes()).tensor("a", &[64, 2], 0, 0);
        let b = b.tensor("q", &[256, 3], 8, 512).build(512 + 3 * 272);
        let (kv, t) = parse(&b).unwrap();
        assert_eq!(kv["general.alignment"], Value::U32(32));
        assert_eq!((t[0].n_bytes, t[1].n_bytes), (64 * 2 * 4, 3 * 272));
        assert_eq!((t[1].row_bytes(), t[1].n_rows(), t[1].row_len()), (272, 3, 256));
        assert_eq!(t[1].offset, t[0].offset + 512);
        // one byte short: fine for a header, not for a model
        let short = &b[..b.len() - 1];
        rejected(short, "past the end");
        assert!(parse_header(short, short.len() as u64, 0, false).is_ok());
    }

    #[test]
    fn implausible_counts() {
        rejected(&w().build_counts(u64::MAX, 0, 0), "implausible");
        rejected(&w().build_counts(0, MAX_COUNT + 1, 0), "implausible");
        rejected(&w().build_counts(MAX_COUNT, 0, 0), "header ends"); // no huge allocation first
    }

    #[test]
    fn bad_shapes() {
        rejected(&w().tensor("t", &[], 0, 0).build(64), "dimensions");
        rejected(&w().tensor("t", &[1; 5], 0, 0).build(64), "dimensions");
        rejected(&w().tensor("t", &[32, 0], 0, 0).build(64), "zero dimension");
        rejected(&w().tensor("t", &[1 << 32, 1 << 32, 4], 0, 0).build(64), "bad shape");
        rejected(&w().tensor("t", &[u64::MAX / 32 * 32], 8, 0).build(64), "bad shape");
        rejected(&w().tensor("t", &[33], 8, 0).build(64), "bad shape");
        // the element count overflows, the bytes do not
        rejected(&w().tensor("t", &[1 << 40, 1 << 30], 16, 0).build(64), "bad shape");
        rejected(&w().tensor("t", &[32], 4, 0).build(64), "unknown ggml type");
    }

    #[test]
    fn bad_offsets() {
        let b = w().tensor("t", &[64], 0, u64::MAX - 8).build(64);
        rejected(&b, "overflows");
        assert!(parse_header(&b[..], b.len() as u64, 0, false).is_err());
        rejected(&w().tensor("t", &[64], 0, 1 << 20).build(64), "past the end");
    }

    #[test]
    fn bad_alignment() {
        for a in [0u32, 3, 1 << 21] {
            rejected(&w().kv("general.alignment", 4, &a.to_le_bytes()).build(0), "alignment");
        }
    }

    #[test]
    fn metadata_limits() {
        let flat = array(0, 1, &[7]);
        let nested = array(9, 1, &flat);
        assert!(parse(&w().kv("two", 9, &nested).build(0)).is_ok());
        rejected(&w().kv("three", 9, &array(9, 1, &nested)).build(0), "nested");
        rejected(&w().kv("long", 9, &array(0, 1 << 40, &[])).build(0), "too long");
        let body = vec![0; MAX_ARRAY as usize + 1];
        rejected(&w().kv("long", 9, &array(0, MAX_ARRAY + 1, &body)).build(0), "too long");
        rejected(&w().kv("s", 8, &u64::MAX.to_le_bytes()).build(0), "too long");
    }

    #[test]
    fn split_names() {
        assert_eq!(split_name("modèle-00001-of-00002").unwrap(), Some(("modèle", 2)));
        for stem in ["mmproj-BF16", "a-1-of-2", "ééééééééééééééééé", "x€€€€€-of-€€€€€", "-00001-of-00002"] {
            assert_eq!(split_name(stem).unwrap(), None, "{stem}");
        }
        for stem in ["m-00001-of-00000", "m-00000-of-00002", "m-00003-of-00002", "m-00001-of-10000"] {
            assert!(split_name(stem).is_err(), "{stem}");
        }
    }

    #[test]
    fn opens_split_models_and_checks_their_parts() {
        let dir = std::env::temp_dir().join(format!("beetle-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = |i: usize| dir.join(format!("m-{i:05}-of-00002.gguf"));
        let part = |name: &str, fill: u8| {
            let mut b = w().kv("split.count", 2, &2u16.to_le_bytes()).tensor(name, &[4], 0, 0).build(16);
            let n = b.len();
            b[n - 16..].fill(fill);
            b
        };
        std::fs::write(path(1), part("a", 1)).unwrap();
        assert!(format!("{:#}", Header::read(path(1)).err().unwrap()).contains("missing"));
        std::fs::write(path(2), part("b", 2)).unwrap();
        let g = Gguf::open(path(2)).unwrap();
        assert_eq!(g.data(g.require("a").unwrap()), [1; 16]);
        let b = g.require("b").unwrap();
        g.warm(b);
        g.prefetch(b, &[(0, 16), (8, usize::MAX)]);
        g.wait_warm();
        g.release(b);
        assert_eq!((b.shard, g.data(b)), (1, &[2u8; 16][..]));
        assert_eq!(Header::read_part(path(2)).unwrap().tensors.len(), 1);
        drop(g);
        // renamed: the other part cannot be found any more
        std::fs::copy(path(1), dir.join("renamed.gguf")).unwrap();
        let error = Header::read(dir.join("renamed.gguf")).err().unwrap();
        assert!(format!("{error:#}").contains("original names"));
        // the same tensor in both parts
        std::fs::write(path(2), part("a", 2)).unwrap();
        assert!(format!("{:#}", Header::read(path(1)).err().unwrap()).contains("twice"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
