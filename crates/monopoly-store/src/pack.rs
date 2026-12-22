//! A file with every expert in one piece, so that loading one takes a single large read. In a GGUF its three matrices
//! are far apart.
//!
//! The format is GLM-SSD's: a header, then every layer's experts as the store lays them out. The header is filled up to
//! a page and little-endian: `GLMSSDX1`, version (u32), layers (u32), 8 bytes that GLM-SSD fills with a hash of the
//! model's files, experts per layer (u64); then per layer its index (u32), experts (u32), offset (u64), bytes per
//! expert (u64) and bytes of the three matrices (u64 each).
//!
//! Whether a file belongs to a model is decided by the layout and by the first page of every tensor.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::mpsc;

use anyhow::{Context, Result, anyhow, ensure};
use monopoly_core::gguf::Header;

use crate::disk::{PAGE, Pages, open_direct, read_at, write_at};
use crate::layout::{Layer, Shape};

const MAGIC: &[u8; 8] = b"GLMSSDX1";
const VERSION: u32 = 1;
/// Experts written at a time.
const BATCH: usize = 16;

/// A packed file that belongs to a model.
pub struct Packed {
    pub path: PathBuf,
    /// Where the experts of each of the model's layers start.
    pub offsets: Vec<u64>,
}

/// The name of a model's packed file, from its first file's.
pub fn packed_path(model: &Path) -> PathBuf {
    with_extension(model, "experts")
}

fn with_extension(model: &Path, extension: &str) -> PathBuf {
    let stem = model.file_stem().unwrap_or_default().to_string_lossy();
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    // Name-00001-of-00004 -> Name
    let base = stem
        .rsplit_once("-of-")
        .filter(|(_, count)| digits(count))
        .and_then(|(rest, _)| rest.rsplit_once('-'))
        .filter(|(_, part)| digits(part))
        .map_or(&*stem, |(base, _)| base);
    model.with_file_name(format!("{base}.{extension}"))
}

/// The packed file next to a model, Monopoly's or GLM-SSD's, if there is one. It is an error if it belongs to another.
pub fn find(model: &Header, layers: &[Layer]) -> Result<Option<Packed>> {
    let first = model.paths.first().context("the model has no files")?;
    let candidates = [packed_path(first), with_extension(first, "glm-ssd-experts")];
    let Some(path) = candidates.into_iter().find(|p| p.exists()) else { return Ok(None) };
    let offsets = check(&path, model, layers).with_context(|| format!("{} is not of use", path.display()))?;
    Ok(Some(Packed { path, offsets }))
}

struct Entry {
    index: usize,
    experts: usize,
    offset: u64,
    stride: usize,
    shape: Shape,
}

fn header_bytes(layers: usize) -> usize {
    (32 + 48 * layers).next_multiple_of(PAGE)
}

fn read_page(file: &File, offset: u64, page: &mut Pages) -> Result<()> {
    let got = read_at(file, offset, page.get())?;
    ensure!(got == PAGE, "the file ends early, at {}", offset + got as u64);
    Ok(())
}

fn entries(file: &File) -> Result<Vec<Entry>> {
    let mut page = Pages::new(PAGE);
    read_page(file, 0, &mut page)?;
    let head = page.get();
    let u32_at = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().expect("four bytes")) as usize;
    let u64_at = |b: &[u8], at: usize| u64::from_le_bytes(b[at..at + 8].try_into().expect("eight bytes"));
    ensure!(head[..8] == MAGIC[..], "it does not hold packed experts");
    let (version, n) = (u32_at(head, 8), u32_at(head, 12));
    ensure!(version == VERSION as usize, "it has version {version} of the format; this program reads {VERSION}");
    ensure!(n <= 4096, "it claims to hold {n} layers");
    let mut whole = Pages::new(header_bytes(n));
    let got = read_at(file, 0, whole.get())?;
    ensure!(got == header_bytes(n), "the file ends inside its header");
    let entry = |b: &[u8]| Entry {
        index: u32_at(b, 0),
        experts: u32_at(b, 4),
        offset: u64_at(b, 8),
        stride: u64_at(b, 16) as usize,
        shape: Shape { parts: [24, 32, 40].map(|at| u64_at(b, at) as usize) },
    };
    Ok(whole.get()[32..].chunks_exact(48).take(n).map(entry).collect())
}

/// Where each layer's experts start, if the file holds this model's.
fn check(path: &Path, model: &Header, layers: &[Layer]) -> Result<Vec<u64>> {
    let file = open_direct(path, false)?;
    let len = std::fs::metadata(path)?.len();
    let entries = entries(&file)?;
    let sources = model.paths.iter().map(|p| open_direct(p, false)).collect::<Result<Vec<_>>>()?;
    let (mut packed, mut source) = (Pages::new(PAGE), Pages::new(2 * PAGE));
    let mut offsets = Vec::new();
    for l in layers {
        let i = l.index;
        let e = entries.iter().find(|e| e.index == i).with_context(|| format!("it has no layer {i}"))?;
        let same = e.experts == l.experts && e.shape == l.shape && e.stride == l.shape.slot();
        ensure!(same, "layer {i} has another layout: it was made from another model");
        let end = (e.stride as u64).checked_mul(e.experts as u64).and_then(|n| n.checked_add(e.offset));
        ensure!(end.is_some_and(|end| end <= len), "it ends before layer {i} does: it is not complete");
        ensure!(e.offset.is_multiple_of(PAGE as u64), "layer {i} does not start at a page");
        for (t, start) in l.tensors.iter().zip(l.shape.starts()) {
            let n = PAGE.min(t.n_bytes as usize / l.experts);
            let skip = t.offset as usize % PAGE;
            let got = read_at(&sources[t.shard], t.offset - skip as u64, source.get())?;
            ensure!(got >= skip + n, "{} ends early", model.paths[t.shard].display());
            read_page(&file, e.offset + start as u64, &mut packed)?;
            let same = packed.get()[..n] == source.get()[skip..skip + n];
            ensure!(same, "{} has other values: it was made from another model", t.name);
        }
        offsets.push(e.offset);
    }
    Ok(offsets)
}

fn header(layers: &[Layer], offsets: &[u64]) -> Vec<u8> {
    let mut h = MAGIC.to_vec();
    h.extend(VERSION.to_le_bytes());
    h.extend((layers.len() as u32).to_le_bytes());
    h.extend(0u64.to_le_bytes());
    h.extend((layers[0].experts as u64).to_le_bytes());
    for (l, offset) in layers.iter().zip(offsets) {
        h.extend((l.index as u32).to_le_bytes());
        h.extend((l.experts as u32).to_le_bytes());
        h.extend(offset.to_le_bytes());
        h.extend((l.shape.slot() as u64).to_le_bytes());
        l.shape.parts.iter().for_each(|&n| h.extend((n as u64).to_le_bytes()));
    }
    h.resize(header_bytes(layers.len()), 0);
    h
}

/// Write a model's experts to `path`, calling `progress` with the bytes written and their total. The file gets its name
/// when it is complete.
pub fn pack(model: &Header, layers: &[Layer], path: &Path, mut progress: impl FnMut(u64, u64)) -> Result<()> {
    let sources = model.paths.iter().map(|p| open_direct(p, false)).collect::<Result<Vec<_>>>()?;
    let mut total = header_bytes(layers.len()) as u64;
    let mut offsets = Vec::new();
    for l in layers {
        offsets.push(total);
        total += (l.shape.slot() * l.experts) as u64;
    }
    let slot = layers.iter().map(|l| l.shape.slot()).max().context("no layers to pack")?;
    let part = layers.iter().flat_map(|l| l.shape.parts).max().unwrap_or(0);

    let mut name = path.file_name().context("no file name")?.to_owned();
    name.push(".part");
    let unfinished = path.with_file_name(name);
    let out = open_direct(&unfinished, true)?;
    // on Windows this fails right away if the disk is too full
    if let Err(e) = out.set_len(total) {
        drop(out);
        let _ = std::fs::remove_file(&unfinished);
        return Err(e).with_context(|| format!("{:.1} GiB for the experts", total as f64 / (1u64 << 30) as f64));
    }
    let mut head = Pages::new(header_bytes(layers.len()));
    head.get().copy_from_slice(&header(layers, &offsets));
    write_at(&out, 0, head.get())?;

    // one batch is written while the next one is read
    let (full, to_write) = mpsc::sync_channel::<(u64, Pages, usize)>(1);
    let (empty, spare) = mpsc::channel();
    (0..3).for_each(|_| drop(empty.send(Pages::new(BATCH * slot))));
    std::thread::scope(|s| -> Result<()> {
        let writer = s.spawn(move || -> Result<()> {
            for (offset, mut batch, len) in to_write {
                write_at(&out, offset, &batch.get()[..len]).context("writing the packed experts")?;
                let _ = empty.send(batch);
            }
            Ok(out.sync_all()?)
        });
        let mut source = Pages::new(BATCH * part + 2 * PAGE);
        let mut read = || -> Result<()> {
            for (l, start) in layers.iter().zip(&offsets) {
                for first in (0..l.experts).step_by(BATCH) {
                    let n = BATCH.min(l.experts - first);
                    let mut batch = spare.recv().map_err(|_| anyhow!("the writer stopped"))?;
                    gather(&sources, l, first, n, &mut source, &mut batch.get()[..n * l.shape.slot()])?;
                    let offset = start + (first * l.shape.slot()) as u64;
                    let len = n * l.shape.slot();
                    full.send((offset, batch, len)).map_err(|_| anyhow!("the writer stopped"))?;
                    progress(offset + len as u64, total);
                }
            }
            Ok(())
        };
        let read = read();
        drop(full);
        // its own error says more than that it stopped
        writer.join().map_err(|_| anyhow!("the writer panicked"))??;
        read
    })?;
    std::fs::rename(&unfinished, path).with_context(|| format!("naming {}", path.display()))
}

/// Lay out `n` experts of a layer from its three tensors.
fn gather(files: &[File], l: &Layer, first: usize, n: usize, source: &mut Pages, out: &mut [u8]) -> Result<()> {
    out.fill(0);
    for ((t, bytes), start) in l.tensors.iter().zip(l.shape.parts).zip(l.shape.starts()) {
        let offset = t.offset + (first * bytes) as u64;
        let skip = offset as usize % PAGE;
        let wanted = skip + n * bytes;
        let buf = &mut source.get()[..wanted.next_multiple_of(PAGE)];
        let got = read_at(&files[t.shard], offset - skip as u64, buf).with_context(|| format!("reading {}", t.name))?;
        ensure!(got >= wanted, "{} ends early: is the model complete?", t.name);
        for (expert, matrix) in out.chunks_exact_mut(l.shape.slot()).zip(buf[skip..].chunks_exact(bytes)) {
            expert[start..start + bytes].copy_from_slice(matrix);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        let name = |model| packed_path(Path::new(model)).to_string_lossy().into_owned();
        assert_eq!(name("GLM-UD-IQ2-00001-of-00004.gguf"), "GLM-UD-IQ2.experts");
        assert_eq!(name("GLM-5.3.gguf"), "GLM-5.3.experts");
        assert_eq!(name("one-of-a-kind.gguf"), "one-of-a-kind.experts");
        assert_eq!(name("x-of-3.gguf"), "x-of-3.experts");
    }
}
