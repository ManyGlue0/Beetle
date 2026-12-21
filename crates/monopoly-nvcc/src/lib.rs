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

/// Compile the calling crate's `kernels/*.cu` and write `$OUT_DIR/kernels.rs`, which defines
/// `KERNELS: &[&[u8]]`, the fatbins to open a `Gpu` with. A file is compiled again only when it or something it includes
/// has changed.
pub fn build() {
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
    let options = options(&dirs);
    let next = AtomicUsize::new(0);
    let jobs = env::var("NUM_JOBS").ok().and_then(|n| n.parse().ok()).unwrap_or(4).min(sources.len());
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                while let Some(source) = sources.get(next.fetch_add(1, Ordering::Relaxed)) {
                    compile(source, &fatbin(source), &options, &dirs);
                }
            });
        }
    });

    let list: String = sources.iter().map(|s| format!("    include_bytes!({:?}),\n", fatbin(s))).collect();
    std::fs::write(out_dir.join("kernels.rs"), format!("static KERNELS: &[&[u8]] = &[\n{list}];\n")).unwrap();
}

/// nvcc's options, all but the files.
fn options(include: &[&Path]) -> Vec<String> {
    let mut options: Vec<String> =
        ["--fatbin", "-O3", "-std=c++17", "--use_fast_math", "-lineinfo"].map(String::from).into();
    options.extend(include.iter().map(|dir| format!("-I{}", dir.display())));
    let archs = env::var("MONOPOLY_CUDA_ARCHS").unwrap_or_else(|_| "native".into());
    if archs == "native" {
        options.push("-arch=native".into());
    } else {
        let list: Vec<u32> = archs
            .split(',')
            .map(|a| a.trim().parse().unwrap_or_else(|_| panic!("MONOPOLY_CUDA_ARCHS: `{a}` is not like 86")))
            .collect();
        options.extend(list.iter().map(|a| format!("-gencode=arch=compute_{a},code=sm_{a}")));
        let newest = list.iter().max().unwrap();
        options.push(format!("-gencode=arch=compute_{newest},code=compute_{newest}"));
    }
    options
}

fn compile(source: &Path, fatbin: &Path, options: &[String], dirs: &[&Path]) {
    let mut hasher = DefaultHasher::new();
    (nvcc(), options).hash(&mut hasher);
    hash_source(source, dirs, &mut BTreeSet::new(), &mut hasher);
    let hash = hasher.finish().to_string();
    let hash_file = fatbin.with_extension("hash");
    if fatbin.is_file() && std::fs::read_to_string(&hash_file).is_ok_and(|h| h == hash) {
        return;
    }

    let mut cmd = Command::new(nvcc());
    cmd.args(options).arg("-o").arg(fatbin).arg(source);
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
    std::fs::write(hash_file, hash).unwrap();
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
