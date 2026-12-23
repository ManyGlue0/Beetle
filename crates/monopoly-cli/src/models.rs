//! Models by name: finding them on this machine, and downloading them.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use monopoly_core::{Header, gib};
use monopoly_cuda::{Gpu, Limits};
use monopoly_hub::{Entry, Hub, Name, Quant, RemoteFile, Repo};
use monopoly_runtime::{Family, Free, Options, Place, Plan};

/// Whether a family runs this architecture.
fn known(arch: &str) -> bool {
    monopoly_families::FAMILIES.iter().any(|f| f.architectures().contains(&arch))
}

/// What is free on this machine.
pub fn free() -> Result<Free> {
    Ok(Free { vram: Gpu::new(0, &[], Limits::default())?.free_vram()?, ram: monopoly_core::free_ram() })
}

/// The file of a model given by path or by name. A person can have it downloaded if it is not here yet.
pub fn find(model: &Path, folders: &[PathBuf]) -> Result<PathBuf> {
    let text = model.to_string_lossy();
    if let Some(path) = monopoly_hub::resolve(&text, folders, &known)? {
        return Ok(path);
    }
    ensure!(
        std::io::stdin().is_terminal() && std::io::stderr().is_terminal(),
        "{text} is not on this machine; `monopoly pull {text}` downloads it"
    );
    eprintln!("{text} is not on this machine.");
    pull(&text, folders, false, Then::Ask)?.context("not downloaded")
}

/// Print the models that are here, and those that could be.
pub fn list(folders: &[PathBuf]) {
    let models = monopoly_hub::scan(folders, &known);
    let width = models.iter().map(|m| m.name().len()).max().unwrap_or(0);
    for model in &models {
        println!("{:width$}  {:6.1} GiB  {}", model.name(), gib(model.size as usize), model.path.display());
    }
    let here = |entry: &Entry| models.iter().any(|m| entry.quant(&m.stem).is_some());
    let missing: Vec<Entry> = Entry::all().filter(|entry| !here(entry)).collect();
    if models.is_empty() {
        let folders: Vec<String> = folders.iter().map(|f| f.display().to_string()).collect();
        println!("no models in {}", folders.join(" or "));
    }
    if !missing.is_empty() {
        println!("\nto download with `monopoly pull`:");
        for entry in missing {
            println!("{}  from huggingface.co/{}", entry.name, entry.repo);
        }
    }
}

/// What to do once it is clear which files to download.
#[derive(PartialEq)]
pub enum Then {
    Download,
    /// Only if the person at the terminal agrees.
    Ask,
    /// Leave it at telling which.
    Stop,
}

/// Download a model into the first folder and give its file; None if it was only to tell which one.
pub fn pull(text: &str, folders: &[PathBuf], images: bool, then: Then) -> Result<Option<PathBuf>> {
    let name = Name::parse(text);
    let entry = name.entry()?;
    let mut folder = folders.first().context("no folder for models")?.clone();
    folder.extend(entry.repo.split('/'));
    let hub = Hub::default();
    let all = hub.files(Repo::model(&entry.repo))?;
    let quants: Vec<Quant> = monopoly_hub::quants(&entry, &all);
    ensure!(!quants.is_empty(), "{} has no GGUF files named {}*", entry.repo, entry.prefix);
    let drafter = drafter(&hub, &entry, &all)?;
    let quant = match name.quant {
        Some(_) => {
            let quant = &quants[name.choose(&quants.iter().map(|q| q.name.as_str()).collect::<Vec<_>>())?];
            let model = hub.header(Repo::model(&entry.repo), quant)?;
            known_formats(monopoly_families::of(&model)?, &model)?;
            quant
        }
        None => suitable(&hub, &entry, &quants, drafter.as_ref().map_or(0, |f| f.size as usize))?,
    };
    let mut files = quant.files.clone();
    let elsewhere = entry.drafter_repo != entry.repo;
    let (own, other) = if elsewhere { (None, drafter) } else { (drafter, None) };
    files.extend(own);
    if images {
        files.push(encoder(&entry, &all)?);
        files.extend(["vocoder-", "tokenizer-"].iter().filter_map(|part| voice(part, &all)));
    }

    let size: u64 = files.iter().chain(&other).map(|f| f.size).sum();
    let (label, gibs) = (&quant.name, gib(size as usize));
    println!("{label} of {}, {gibs:.1} GiB, into {}", entry.repo, folder.display());
    if then == Then::Stop {
        return Ok(None);
    }
    if then == Then::Ask {
        eprint!("Download it? [y/N] ");
        std::io::stderr().flush()?;
        let mut answer = String::new();
        std::io::stdin().read_line(&mut answer)?;
        ensure!(matches!(answer.trim().to_lowercase().as_str(), "y" | "yes"), "not downloaded");
    }
    download(&hub, Repo::model(&entry.repo), &files, &folder)?;
    if let Some(drafter) = other {
        println!("and the drafter from {}", entry.drafter_repo);
        download(&hub, Repo::model(&entry.drafter_repo), &[drafter], &folder)?;
    }
    Ok(Some(folder.join(files[0].path.split('/').collect::<PathBuf>())))
}

/// Tokens of context that a larger quantization is not worth giving up.
const ROOMY: usize = 1 << 17;

/// How much smaller a version of a dense model may be to have all of it in VRAM: much less costs too much quality.
const SMALLER: f64 = 0.6;

/// The largest quantization that is all in VRAM but for the embeddings, without giving up drafts or much context for
/// it. If the one the catalogue recommends isn't either, that one if it runs here, or for a dense model a smaller one
/// that is, and else the largest that runs. `drafter`: the bytes of a model that goes with it.
fn suitable<'a>(hub: &Hub, entry: &Entry, quants: &'a [Quant], drafter: usize) -> Result<&'a Quant> {
    // the kernels need quantized weights, and know no Q4_1
    let without = ["BF16", "F16", "F32", "Q4_1"];
    let quants: Vec<&Quant> = quants.iter().filter(|q| !without.contains(&q.name.as_str())).collect();
    let names = || quants.iter().map(|q| q.name.as_str()).collect::<Vec<_>>().join(", ");
    let default = entry.default.as_ref().and_then(|name| quants.iter().position(|q| q.name == *name));
    let Some(default) = default else {
        ensure!(quants.len() == 1, "say which one, as in {}:{}; there are {}", entry.name, quants[0].name, names());
        return Ok(quants[0]);
    };
    let Ok(free) = free() else { return Ok(quants[default]) };
    eprintln!("looking for the version that suits this machine, with {:.1} GiB of VRAM free", gib(free.vram));
    let free = Free { vram: free.vram.saturating_sub(drafter), ..free };
    // None if it does not run here, else whether the experts are all in VRAM and whether there are drafts, and the
    // context
    let fits = |quant: &Quant| -> Result<Option<((bool, bool), usize)>> {
        let model: Header = 
            hub.header(Repo::model(&entry.repo), quant).with_context(|| format!("looking at {}", quant.name))?;
        // repositories have parts and helpers of models too, with names like theirs
        let Ok(family) = monopoly_families::of(&model) else { return Ok(None) };
        if known_formats(family, &model).is_err() {
            return Ok(None);
        }
        let plan = family.plan(&model, &Options { streams: 1, ..Options::default() }, free);
        let in_vram = |plan: &Plan| plan.count(Place::Cpu) + plan.count(Place::Disk) == 0;
        Ok(plan.ok().map(|plan| ((in_vram(&plan), plan.head), plan.context)))
    };
    match fits(quants[default])? {
        Some(((true, drafts), context)) => {
            let good = |(kind, room)| kind == (true, drafts) && room >= context.min(ROOMY);
            let (mut low, mut high) = (default, quants.len()); // low fits, high does not
            while high - low > 1 {
                let middle = (low + high) / 2;
                if fits(quants[middle])?.is_some_and(good) { low = middle } else { high = middle }
            }
            Ok(quants[low])
        }
        Some(((false, _), _)) => {
            // the CPU has to read all of a dense layer for every token, and not only the experts that it goes to
            let dense = |quant: &Quant| -> Result<bool> {
                let model = hub.header(Repo::model(&entry.repo), quant)?;
                Ok(!model.tensors.iter().any(|t| t.name.contains("_exps.")))
            };
            if dense(quants[default])? {
                let smaller = |q: &&&Quant| q.size() as f64 >= SMALLER * quants[default].size() as f64;
                for quant in quants[..default].iter().rev().take_while(smaller) {
                    if let Some(((true, _), _)) = fits(quant)? {
                        return Ok(quant);
                    }
                }
            }
            Ok(quants[default])
        }
        None => {
            for quant in quants[..default].iter().rev() {
                if fits(quant)?.is_some() {
                    return Ok(quant);
                }
            }
            let model = hub.header(Repo::model(&entry.repo), quants[default])?;
            let why = monopoly_families::of(&model)
                .and_then(|family| known_formats(family, &model).map(|()| family))
                .and_then(|family| family.plan(&model, &Options { streams: 1, ..Options::default() }, free));
            let why = why.err().map_or(String::new(), |e| format!(" {}: {e:#}.", quants[default].name));
            bail!("no version of {} runs with the memory that is free here.{why} There are {}", entry.name, names())
        }
    }
}

/// Whether there are kernels for all matrices of a model.
fn known_formats(family: &dyn Family, model: &Header) -> Result<()> {
    match model.tensors.iter().filter(|t| t.dims.len() > 1).find(|t| !family.reads(t)) {
        Some(t) => bail!("`{}` is in the format {}, which Monopoly does not read", t.name, t.ty),
        None => Ok(()),
    }
}

/// The file with the drafter, from the repository's files or those of its own.
fn drafter(hub: &Hub, entry: &Entry, files: &[RemoteFile]) -> Result<Option<RemoteFile>> {
    let Some(name) = &entry.drafter else { return Ok(None) };
    let of = |files: &[RemoteFile]| files.iter().find(|f| f.path == *name).cloned();
    if entry.drafter_repo == entry.repo {
        return Ok(of(files));
    }
    Ok(of(&hub.files(Repo::model(&entry.drafter_repo))?))
}

fn encoder(entry: &Entry, files: &[RemoteFile]) -> Result<RemoteFile> {
    let named = files.iter().find(|f| Some(&f.path) == entry.encoder.as_ref());
    let any = || files.iter().find(|f| f.path.starts_with("mmproj") && f.path.ends_with("F16.gguf"));
    named.or_else(any).cloned().with_context(|| format!("{} has no image encoder", entry.repo))
}

/// The file with a part of a model's voice, if that is not in the encoder's: the largest up to 8 bits.
fn voice(part: &str, files: &[RemoteFile]) -> Option<RemoteFile> {
    let of_it = files.iter().filter(|f| f.path.starts_with(part) && f.path.ends_with(".gguf"));
    of_it.max_by_key(|f| (!f.path.ends_with("F16.gguf") && !f.path.ends_with("F32.gguf"), f.size)).cloned()
}

pub fn download(hub: &Hub, repo: Repo, files: &[RemoteFile], folder: &Path) -> Result<()> {
    let there = |f: &&RemoteFile| std::fs::metadata(folder.join(&f.path)).is_ok_and(|m| m.len() == f.size);
    let missing: u64 = files.iter().filter(|f| !there(f)).map(|f| f.size).sum();
    if missing == 0 {
        println!("it is there already");
        return Ok(());
    }
    // parts of an earlier download count as missing here: they take their room as they arrive
    let started = files.iter().any(|f| folder.join(format!("{}.chunks", f.path)).exists());
    if let Some(space) = monopoly_hub::free_space(folder).filter(|&space| space < missing && !started) {
        bail!("{:.1} GiB are missing, but the disk has room for {:.1}", gib(missing as usize), gib(space as usize));
    }
    let all: u64 = files.iter().map(|f| f.size).sum();
    let (done, ended) = (AtomicU64::new(0), AtomicBool::new(false));
    let start = Instant::now();
    let result = std::thread::scope(|scope| {
        if std::io::stderr().is_terminal() {
            scope.spawn(|| show(&done, all, &ended));
        }
        let result = hub.download(repo, files, folder, &done);
        ended.store(true, Relaxed);
        result
    });
    result?;
    println!("downloaded and checked in {}", time(start.elapsed().as_secs_f64()));
    Ok(())
}

/// Keep a line about the progress up to date until it `ended`.
fn show(done: &AtomicU64, all: u64, ended: &AtomicBool) {
    const STEP: Duration = Duration::from_millis(250);
    let (mut last, mut speed, mut steps) = (0, 0.0, 0);
    let mut started = false;
    while !ended.load(Relaxed) {
        std::thread::sleep(STEP);
        let now = done.load(Relaxed);
        // what was there from an earlier time arrives all at once
        if started {
            let current = (now - last) as f64 / STEP.as_secs_f64();
            steps += 1;
            speed += (current - speed) / f64::from(steps.min(40));
        }
        started |= now > 0;
        last = now;
        let line = if now >= all {
            "checking the files".to_owned()
        } else {
            let left = if speed > 0.0 { time((all - now) as f64 / speed) } else { "?".into() };
            let [now, all] = [now, all].map(|bytes| gib(bytes as usize));
            format!("{now:.2} of {all:.2} GiB, {:.1} MB/s, {left} left", speed / 1e6)
        };
        eprint!("\r{line:60}");
    }
    eprint!("\r{:60}\r", "");
}

fn time(seconds: f64) -> String {
    let s = seconds.round() as u64;
    match s {
        0..60 => format!("{s} s"),
        60..3600 => format!("{}:{:02} min", s / 60, s % 60),
        _ => format!("{}:{:02} h", s / 3600, s % 3600 / 60),
    }
}

#[cfg(test)]
#[test]
fn times() {
    assert_eq!([4.4, 75.0, 7500.0].map(time), ["4 s", "1:15 min", "2:05 h"]);
}
