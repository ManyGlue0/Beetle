//! For build scripts: compiles a crate's `kernels/*.cu`, each file to a fatbin of its own. Kernels can include
//! monopoly-cuda's shared `.cuh` files.
//!
//! `MONOPOLY_CUDA_ARCHS` lists the target architectures ("75,80,86,89,90,120"). The default, `native`, builds only for
//! the GPUs of this machine. A release needs the full list; PTX for the newest one is added, so that later GPUs work.

use std::collections::BTreeSet;
use std::env;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

const SHARED_KERNELS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../monopoly-cuda/kernels");

fn nvcc() -> PathBuf {
    let from_cuda_path = || {
        let bin = PathBuf::from(env::var_os("CUDA_PATH")?).join("bin");
        Some(bin.join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" })).filter(|p| p.is_file())
    };
    env::var_os("NVCC").map(PathBuf::from).or_else(from_cuda_path).unwrap_or_else(|| "nvcc".into())
}

/// Compile the calling crate's `kernels/*.cu` and write `$OUT_DIR/kernels.rs`, which defines `KERNELS: &[&[&[u8]]]`,
/// the fatbins to open a `Gpu` with: for each file those that hold its kernels, of which the first that the GPU can run
/// is taken. A file is compiled again only when it or something it includes has changed.
pub fn build() {
    build_as(false, true);
}

/// `build` with exact division, roots and denormals (no `--use_fast_math`), for a family whose original computes with
/// them. Where a model's activations are rounded to 8 bits between the operations, a different last bit before the
/// rounding makes visibly different logits.
pub fn build_exact() {
    build_as(false, false);
}

/// `build` in two steps, as programs with kernels in several files are built: compile, then link. It changes how many
/// registers nvcc gives a kernel. Whole-program compilation takes few so that many blocks fit on the GPU at once, even
/// if there are few blocks and it has to spill the rest to memory: GLM's scan of a prompt got 40 registers and was
/// several times slower than with 255.
pub fn build_linked() {
    build_as(true, true);
}

fn build_as(linked: bool, fast_math: bool) {
    let kernels = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("kernels");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed={}", kernels.display());
    println!("cargo:rerun-if-changed={SHARED_KERNELS}");
    for var in ["MONOPOLY_CUDA_ARCHS", "NVCC", "NVCC_CCBIN", "CUDA_PATH"] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let mut sources: Vec<PathBuf> = std::fs::read_dir(&kernels)
        .unwrap_or_else(|e| panic!("reading {}: {e}", kernels.display()))
        .map(|entry| entry.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "cu"))
        .collect();
    sources.sort();
    let fatbin = |source: &Path| out_dir.join(source.file_name().unwrap()).with_extension("fatbin");

    let dirs = [kernels.as_path(), Path::new(SHARED_KERNELS)];
    let (gpus, later) = architectures();
    let options = options(&dirs, fast_math);
    let whole = [&options[..], &gpus, &later].concat();
    // linking leaves the PTX out, so that needs a file of its own
    let ptx = |fatbin: &Path| fatbin.with_extension("ptx.fatbin");
    let build = |source: &Path| {
        let fatbin = fatbin(source);
        if !linked {
            return compile(source, &fatbin, &whole, &dirs, false);
        }
        compile(source, &fatbin, &[&options[..], &gpus].concat(), &dirs, true);
        if !later.is_empty() {
            compile(source, &ptx(&fatbin), &[&options[..], &later].concat(), &dirs, false);
        }
    };
    let next = AtomicUsize::new(0);
    let jobs = env::var("NUM_JOBS").ok().and_then(|n| n.parse().ok()).unwrap_or(4).min(sources.len());
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                while let Some(source) = sources.get(next.fetch_add(1, Ordering::Relaxed)) {
                    build(source);
                }
            });
        }
    });

    let entry = |source: &PathBuf| {
        let fatbin = fatbin(source);
        let other = if linked && !later.is_empty() { format!(", include_bytes!({:?})", ptx(&fatbin)) } else { String::new() };
        format!("    &[include_bytes!({fatbin:?}){other}],\n")
    };
    let list: String = sources.iter().map(entry).collect();
    std::fs::write(out_dir.join("kernels.rs"), format!("static KERNELS: &[&[&[u8]]] = &[\n{list}];\n")).unwrap();
}

/// nvcc's options, all but the files and the architectures. Compressed for size the kernels take a fraction of the
/// space, which needs a driver of CUDA 12.4 or later. No `-lineinfo`: it would make them several times larger and put
/// this machine's paths into them.
fn options(include: &[&Path], fast_math: bool) -> Vec<String> {
    let mut options: Vec<String> = ["--fatbin", "-O3", "-std=c++17", "--compress-mode=size"].map(String::from).into();
    options.extend(fast_math.then(|| "--use_fast_math".into()));
    options.extend(include.iter().map(|dir| format!("-I{}", dir.display())));
    options
}

/// The options for the GPUs to build for, and those that add PTX for later ones.
fn architectures() -> (Vec<String>, Vec<String>) {
    let archs = env::var("MONOPOLY_CUDA_ARCHS").unwrap_or_else(|_| "native".into());
    if archs == "native" {
        return (vec!["-arch=native".into()], Vec::new());
    }
    let list: Vec<u32> = archs
        .split(',')
        .map(|a| a.trim().parse().unwrap_or_else(|_| panic!("MONOPOLY_CUDA_ARCHS: `{a}` is not like 86")))
        .collect();
    let newest = list.iter().max().unwrap();
    (
        list.iter().map(|a| format!("-gencode=arch=compute_{a},code=sm_{a}")).collect(),
        vec![format!("-gencode=arch=compute_{newest},code=compute_{newest}")],
    )
}

fn compile(source: &Path, fatbin: &Path, options: &[String], dirs: &[&Path], linked: bool) {
    let mut hasher = DefaultHasher::new();
    (nvcc(), options, linked).hash(&mut hasher);
    hash_source(source, dirs, &mut BTreeSet::new(), &mut hasher);
    let hash = hasher.finish().to_string();
    let hash_file = fatbin.with_extension("hash");
    if fatbin.is_file() && std::fs::read_to_string(&hash_file).is_ok_and(|h| h == hash) {
        return;
    }

    if linked {
        let parts = fatbin.with_extension("parts.fatbin");
        run(source, options, &["--device-c"], &parts);
        run(&parts, options, &["--device-link"], fatbin);
    } else {
        run(source, options, &[], fatbin);
    }
    std::fs::write(hash_file, hash).unwrap();
}

fn run(source: &Path, options: &[String], step: &[&str], out: &Path) {
    let mut cmd = Command::new(nvcc());
    cmd.args(options).args(step).arg("-o").arg(out).arg(source);
    // nvcc needs the host compiler; on Windows it is rarely on the PATH
    if let Some(ccbin) = env::var_os("NVCC_CCBIN") {
        cmd.arg("-ccbin").arg(ccbin);
    } else if cfg!(windows)
        && let Some(cl) = cc::windows_registry::find_tool(&env::var("TARGET").unwrap(), "cl.exe")
    {
        cmd.arg("-ccbin").arg(cl.path().parent().unwrap());
        cmd.envs(cl.get_envs());
    }
    let status = cmd.status().unwrap_or_else(|e| panic!("cannot run nvcc ({e}): install the CUDA toolkit or set NVCC"));
    assert!(status.success(), "nvcc could not compile {}", source.display());
}

/// Hash a kernel file and, once each, the files it includes from `dirs`.
fn hash_source(path: &Path, dirs: &[&Path], seen: &mut BTreeSet<PathBuf>, hasher: &mut DefaultHasher) {
    if !seen.insert(path.to_owned()) {
        return;
    }
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    text.hash(hasher);
    for line in text.lines() {
        let name = line.strip_prefix("#include \"").and_then(|rest| rest.split('"').next());
        if let Some(file) = name.and_then(|n| dirs.iter().map(|d| d.join(n)).find(|p| p.is_file())) {
            hash_source(&file, dirs, seen, hasher);
        }
    }
}
