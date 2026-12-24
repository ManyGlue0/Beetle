//! Experts in slots: however they change, a pass finds the right ones there, and a layer can be put together again.

use beetle_core::sampling::Rng;
use beetle_cuda::recent::{Part, Recent, Source};
use beetle_cuda::{Gpu, HostBuf, Limits};

const COUNT: usize = 40;
const USED: usize = 4;
/// Bytes of an expert in the two matrices: the second ones start at no multiple of 16.
const BYTES: [usize; 2] = [4096, 1236];

fn bytes(memory: &HostBuf) -> &[u8] {
    // SAFETY: it is that long, and nobody writes to it any more
    unsafe { std::slice::from_raw_parts(memory.ptr, memory.bytes) }
}

/// A layer whose bytes are all noise.
fn layer(gpu: &Gpu, rng: &mut Rng) -> HostBuf {
    let memory = gpu.alloc_host(COUNT * (BYTES[0] + BYTES[1])).unwrap();
    // SAFETY: as above
    let all = unsafe { std::slice::from_raw_parts_mut(memory.ptr, memory.bytes) };
    all.iter_mut().for_each(|b| *b = (rng.uniform() * 256.0) as u8);
    memory
}

#[test]
fn slots_have_what_the_tables_say() {
    let gpu = Gpu::new(0, &[], Limits::default()).unwrap();
    let mut rng = Rng::new(3);
    let memory = [layer(&gpu, &mut rng), layer(&gpu, &mut rng)];
    let parts = [Part { first: 0, bytes: BYTES[0] }, Part { first: COUNT * BYTES[0], bytes: BYTES[1] }];
    let source = |l: usize| Some(Source { memory: &memory[l], parts: parts.to_vec(), count: COUNT });
    let layers = [source(0), None, source(1)];
    let of = |l: usize| &memory[l / 2];
    assert!(Recent::new(&gpu, &layers, 1000, USED).unwrap().is_none(), "room for no expert");
    let recent = Recent::new(&gpu, &layers, 2 * (12 * (BYTES[0] + BYTES[1]) + 1024), USED).unwrap().unwrap();
    assert!(recent.of(1).is_none());

    let host = gpu.alloc_pinned(2 * USED * 4).unwrap();
    let whole = gpu.alloc(memory[0].bytes).unwrap();
    let (mut hits, mut late) = (0, 0);
    for pass in 0..200 {
        for l in [0, 2] {
            let held = recent.of(l).unwrap();
            assert_eq!(held.slots(), 12);
            // eight experts are popular, others for each half of the time
            let start = pass / 100 * 20 + l;
            let picks: Vec<i32> = (0..USED).map(|i| (start + 2 * i + (rng.uniform() * 2.0) as usize) as i32).collect();
            let weights = [0.1f32, 0.2, 0.3, 0.4];
            let (ids, shares) = (gpu.upload(&picks).unwrap(), gpu.upload(&weights).unwrap());
            held.split(&gpu, (ids.ptr, shares.ptr), USED, (host.dev, host.dev + 4 * USED as u64)).unwrap();
            let (slots, left) = (gpu.read::<i32>(ids.ptr, USED).unwrap(), gpu.read::<f32>(shares.ptr, USED).unwrap());
            let for_cpu: Vec<i32> = bytes(&host).chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
            for (i, &e) in picks.iter().enumerate() {
                assert_eq!(f32::from_bits(for_cpu[USED + i] as u32), weights[i]);
                assert!((0..12).contains(&slots[i]));
                if for_cpu[i] == e {
                    assert_eq!(left[i], 0.0);
                    late += usize::from(pass % 100 > 20);
                    continue;
                }
                assert_eq!((for_cpu[i], left[i]), (!e, weights[i]));
                hits += 1;
                for (p, part) in parts.iter().enumerate() {
                    let slot = held.ptr(p) + (slots[i] as usize * part.bytes) as u64;
                    let at = part.first + e as usize * part.bytes;
                    assert!(gpu.read::<u8>(slot, part.bytes).unwrap() == bytes(of(l))[at..][..part.bytes]);
                }
            }
            recent.uses.note(l, &for_cpu[..USED]);
            if pass % 20 == 0 {
                gpu.clear(&whole).unwrap();
                gpu.copy_from(whole.ptr, of(l), &held.missing()).unwrap();
                held.gather(&gpu, whole.ptr).unwrap();
                assert!(gpu.read::<u8>(whole.ptr, whole.bytes).unwrap() == bytes(of(l)), "layer {l}, pass {pass}");
            }
        }
        recent.renew(&gpu, of).unwrap();
        gpu.sync().unwrap();
    }
    assert!(hits > 1300 && late < 20, "{hits} of 1600 found, {late} missing late");
}
