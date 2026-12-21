//! These need an NVIDIA GPU.

use monopoly_core::codecs::{self, BF16, F16, F32, QUANTIZED};
use monopoly_cuda::{Gpu, Limits, check};

fn gpu() -> Gpu {
    Gpu::new(0, &[], Limits::default()).unwrap()
}

#[test]
fn every_format_matches_the_cpu() {
    let gpu = gpu();
    let mut failed = Vec::new();
    for &fmt in QUANTIZED.iter().chain(&[F32, F16, BF16]) {
        // 100 rows fill no whole number of blocks; 1280 values are 40 groups, uneven for 64 and 128 threads
        let mut sizes = vec![(1280, 100), (256, 3)];
        if codecs::is_float(fmt) {
            sizes.push((96, 11)); // the path for sizes that are no multiple of 128
        }
        for (k, n) in sizes {
            let d = check::compare(&gpu, fmt, k, &codecs::random_rows(fmt, k, n, fmt as u64)).unwrap();
            println!("format {fmt:>3}, {n:>3} rows of {k:>4}: {d:?}");
            if !d.ok() {
                failed.push((fmt, k, d));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

#[test]
fn reads_return_what_was_written() {
    let gpu = gpu();
    // through the pinned buffer (whole and odd sizes) and past it
    for n in [0, 1, 7, 4096, 65536, 65537, 300_000] {
        let data: Vec<u8> = (0..n).map(|i| (i * 31 % 251) as u8).collect();
        let buf = gpu.upload(&data).unwrap();
        assert_eq!(gpu.read::<u8>(buf.ptr, n).unwrap(), data, "{n} bytes");
    }
    let buf = gpu.upload(&[1.5f32, -2.0, 3.25]).unwrap();
    assert_eq!(gpu.read::<f32>(buf.at(4), 2).unwrap(), [-2.0, 3.25]);
    assert_eq!(gpu.read::<u8>(gpu.alloc(100).unwrap().ptr, 100).unwrap(), [0; 100]);
}

#[test]
fn buffers_stay_inside_the_limits() {
    let gpu = Gpu::new(0, &[], Limits { vram: 1 << 20, pinned: 1 << 20 }).unwrap();
    let a = gpu.alloc(700 << 10).unwrap();
    assert!(gpu.alloc(400 << 10).is_err());
    drop(a);
    assert_eq!(gpu.vram().used(), 0);
    let whole = gpu.alloc(1 << 20).unwrap();
    assert_eq!(gpu.vram().remaining(), 0);
    drop(whole);
    let used = gpu.pinned().used(); // the read buffer
    assert!(gpu.alloc_pinned(1 << 20).is_err());
    let pinned = gpu.alloc_pinned(4096).unwrap();
    assert_eq!(gpu.pinned().used(), used + 4096);
    // SAFETY: the buffer is 4096 bytes and nothing else uses it
    let bytes = unsafe { std::slice::from_raw_parts_mut(pinned.ptr, 4096) };
    assert!(bytes.iter().all(|&b| b == 0));
    bytes.fill(9);
    assert_eq!(gpu.read::<u8>(pinned.dev, 4096).unwrap(), [9; 4096]);
}

#[test]
fn launches_with_wrong_arguments_are_refused() {
    let gpu = gpu();
    let buf = gpu.alloc(64).unwrap();
    let launch = |args: &[&dyn monopoly_cuda::Param]| gpu.launch("mp_copy", (1, 1, 1), 256, args);
    assert!(launch(&[&buf.ptr, &buf.at(32), &32i64]).is_ok());
    assert!(launch(&[&buf.ptr, &buf.at(32), &32i32]).is_err());
    assert!(launch(&[&buf.ptr, &buf.at(32)]).is_err());
    assert!(gpu.launch("mp_nothing", (1, 1, 1), 256, &[]).is_err());
}

#[test]
fn profiling_counts_launches() {
    let gpu = gpu();
    let buf = gpu.alloc(1 << 20).unwrap();
    gpu.profile_start();
    for _ in 0..3 {
        gpu.launch("mp_copy", (64, 1, 1), 256, &[&buf.ptr, &buf.at(1 << 19), &(1i64 << 19)]).unwrap();
    }
    let times = gpu.profile_stop().unwrap();
    assert_eq!((times.len(), times[0].kernel.as_str(), times[0].launches), (1, "mp_copy", 3));
    assert!(times[0].ms > 0.0);
    assert!(gpu.profile_stop().unwrap().is_empty());
    assert!(gpu.free_vram().unwrap() <= gpu.info.total_vram);
}
