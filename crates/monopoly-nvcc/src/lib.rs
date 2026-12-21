//! For build scripts: compiles a crate's `kernels/*.cu` into one fatbin. Kernels can include monopoly-cuda's shared
//! `.cuh` files.
//!
//! `MONOPOLY_CUDA_ARCHS` lists the target architectures ("75,80,86,89,90,120"). The default, `native`, builds only for
//! the GPUs of this machine. A release needs the full list; PTX for the newest one is added, so that later GPUs work.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const SHARED_KERNELS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../monopoly-cuda/kernels");

fn nvcc() -> PathBuf {
    let from_cuda_path = || {
        let bin = PathBuf::from(env::var_os("CUDA_PATH")?).join("bin");
        Some(bin.join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" })).filter(|p| p.is_file())
    };
    env::var_os("NVCC").map(PathBuf::from).or_else(from_cuda_path).unwrap_or_else(|| "nvcc".into())
}

/// Compile the calling crate's `kernels/*.cu` to `$OUT_DIR/kernels.fatbin`.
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
    // nvcc makes a fatbin from a single file: one that includes them all
    let all = out_dir.join("all_kernels.cu");
    let include = |p: &PathBuf| format!("#include \"{}\"\n", p.display().to_string().replace('\\', "/"));
    std::fs::write(&all, sources.iter().map(include).collect::<String>()).unwrap();

    let mut cmd = Command::new(nvcc());
    cmd.args(["--fatbin", "-O3", "-std=c++17", "--use_fast_math", "-lineinfo"]);
    cmd.arg("-I").arg(&kernels).arg("-I").arg(Path::new(SHARED_KERNELS));
    cmd.arg("-o").arg(out_dir.join("kernels.fatbin")).arg(&all);

    let archs = env::var("MONOPOLY_CUDA_ARCHS").unwrap_or_else(|_| "native".into());
    if archs == "native" {
        cmd.arg("-arch=native");
    } else {
        let list: Vec<u32> = archs
            .split(',')
            .map(|a| a.trim().parse().unwrap_or_else(|_| panic!("MONOPOLY_CUDA_ARCHS: `{a}` is not like 86")))
            .collect();
        cmd.args(list.iter().map(|a| format!("-gencode=arch=compute_{a},code=sm_{a}")));
        let newest = list.iter().max().unwrap();
        cmd.arg(format!("-gencode=arch=compute_{newest},code=compute_{newest}"));
    }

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
    assert!(status.success(), "nvcc could not compile the kernels of {}", kernels.display());
}
