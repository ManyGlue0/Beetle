//! These need an NVIDIA GPU.

use monopoly_core::codecs::{self, BF16, F16, F32, QUANTIZED};
use monopoly_cuda::{Gpu, Limits, args, check};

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
    let launch = |args: &[&dyn monopoly_cuda::Param]| gpu.launch("mp_copy", 1, 256, args);
    assert!(launch(args![buf.ptr, buf.at(32), 32i64]).is_ok());
    assert!(launch(args![buf.ptr, buf.at(32), 32i32]).is_err());
    assert!(launch(args![buf.ptr, buf.at(32)]).is_err());
    assert!(gpu.launch("mp_nothing", 1, 256, &[]).is_err());
}

#[test]
fn profiling_counts_launches() {
    let gpu = gpu();
    let buf = gpu.alloc(1 << 20).unwrap();
    gpu.profile_start();
    for _ in 0..3 {
        gpu.launch("mp_copy", 64, 256, args![buf.ptr, buf.at(1 << 19), 1i64 << 19]).unwrap();
    }
    let times = gpu.profile_stop().unwrap();
    assert_eq!((times.len(), times[0].kernel.as_str(), times[0].launches), (1, "mp_copy", 3));
    assert!(times[0].ms > 0.0);
    assert!(gpu.profile_stop().unwrap().is_empty());
    assert!(gpu.free_vram().unwrap() <= gpu.info.total_vram);
}

#[test]
fn the_cpu_works_in_a_recorded_pass() {
    use monopoly_cuda::HostFn;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let gpu = gpu();
    let (block, n) = (Arc::new(gpu.alloc_pinned(256).unwrap()), 64);
    let shared = block.clone();
    // SAFETY: only this function and the copies around it use the buffer, in turn
    let double = HostFn::new(move || unsafe {
        std::slice::from_raw_parts_mut(shared.ptr.cast::<i32>(), n).iter_mut().for_each(|v| *v *= 2);
    });
    let x = gpu.upload(&vec![3i32; n]).unwrap();
    let work = || {
        gpu.copy(block.dev, x.ptr, 256)?;
        gpu.launch_host(&double)?;
        gpu.copy(x.ptr, block.dev, 256)
    };
    let graph = gpu.record(work).unwrap();
    for _ in 0..5 {
        gpu.replay(&graph).unwrap();
    }
    assert_eq!(gpu.read::<i32>(x.ptr, n).unwrap(), vec![3 * 32; n]);
    assert!(!double.panicked());
    // many in a row, recorded and not, with the thread asleep in between
    gpu.write(x.ptr, &vec![1i32; n]).unwrap();
    let (count, seen) = (Arc::new(AtomicUsize::new(0)), block.clone());
    let counted = count.clone();
    // SAFETY: as above
    let next = HostFn::new(move || unsafe {
        let v = std::slice::from_raw_parts_mut(seen.ptr.cast::<i32>(), n);
        assert!(v.iter().all(|&x| x == v[0]), "{v:?}");
        v.iter_mut().for_each(|x| *x += 1);
        counted.fetch_add(1, Ordering::Relaxed);
    });
    let y = gpu.upload(&vec![0i32; n]).unwrap();
    let one = || {
        gpu.copy(block.dev, x.ptr, 256)?;
        // other launches beside it
        gpu.start_host(&next)?;
        assert!(gpu.launch_host(&next).is_err(), "a second question before the first answer");
        gpu.copy(y.ptr, x.ptr, 256)?;
        gpu.wait_host()?;
        gpu.copy(x.ptr, block.dev, 256)
    };
    let graph = gpu.record(|| (0..20).try_for_each(|_| one())).unwrap();
    for round in 0..100 {
        gpu.replay(&graph).unwrap();
        one().unwrap();
        if round % 25 == 0 {
            gpu.sync().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(3));
        }
    }
    assert_eq!(gpu.read::<i32>(x.ptr, n).unwrap(), vec![1 + 100 * 21; n]);
    assert_eq!(gpu.read::<i32>(y.ptr, n).unwrap(), vec![100 * 21; n]);
    assert!(!next.panicked() && count.load(Ordering::Relaxed) == 2100);

    let wrong = HostFn::new(|| panic!("on purpose"));
    gpu.launch_host(&wrong).unwrap();
    gpu.sync().unwrap();
    assert!(wrong.panicked() && !wrong.panicked());
}

#[test]
fn copies_beside_the_launches() {
    let gpu = gpu();
    let (side, bytes) = (gpu.side_copy().unwrap(), 8 << 20);
    let sources: Vec<_> = (1..4u8)
        .map(|v| {
            let buf = if v == 2 { gpu.alloc_host(bytes) } else { gpu.alloc_pinned(bytes) }.unwrap();
            // SAFETY: the buffer is that long and new
            unsafe { buf.ptr.write_bytes(v, bytes) };
            buf
        })
        .collect();
    let (target, seen) = (gpu.alloc(bytes).unwrap(), gpu.alloc(3 * 64).unwrap());
    for (i, source) in sources.iter().enumerate() {
        side.start(&gpu, target.ptr, source, bytes).unwrap();
        side.wait(&gpu).unwrap();
        // the end of the copy, before the next one replaces it
        gpu.copy(seen.at(i * 64), target.at(bytes - 64), 64).unwrap();
    }
    assert_eq!(gpu.read::<u8>(seen.ptr, 3 * 64).unwrap(), [[1u8; 64], [2; 64], [3; 64]].concat());
}
