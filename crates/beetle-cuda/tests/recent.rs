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
    let source = |l: usize| Some(Source { memory: vec![&memory[l]; 2], parts: parts.to_vec(), count: COUNT });
    let layers = [source(0), None, source(1)];
    let of = |l: usize, _: usize| &memory[l / 2];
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
                    assert!(gpu.read::<u8>(slot, part.bytes).unwrap() == bytes(of(l, 0))[at..][..part.bytes]);
                }
            }
            recent.uses.note(l, &for_cpu[..USED]);
            if pass % 20 == 0 {
                gpu.clear(&whole).unwrap();
                gpu.copy_from(whole.ptr, of(l, 0), &held.missing()).unwrap();
                held.gather(&gpu, whole.ptr).unwrap();
                assert!(gpu.read::<u8>(whole.ptr, whole.bytes).unwrap() == bytes(of(l, 0)), "layer {l}, pass {pass}");
            }
        }
        recent.renew(&gpu, of).unwrap();
        gpu.sync().unwrap();
    }
    assert!(hits > 1300 && late < 20, "{hits} of 1600 found, {late} missing late");
}

/// After a chunk the slots have the experts that it used most, also while others were on their way.
#[test]
fn a_chunk_refills_the_slots() {
    let gpu = Gpu::new(0, &[], Limits::default()).unwrap();
    let mut rng = Rng::new(5);
    let memory = layer(&gpu, &mut rng);
    let parts = [Part { first: 0, bytes: BYTES[0] }, Part { first: COUNT * BYTES[0], bytes: BYTES[1] }];
    let layers = [None, Some(Source { memory: vec![&memory; 2], parts: parts.to_vec(), count: COUNT })];
    let recent = Recent::new(&gpu, &layers, 12 * (BYTES[0] + BYTES[1]) + 1024, USED).unwrap().unwrap();
    let (held, whole) = (recent.of(1).unwrap(), gpu.upload(bytes(&memory)).unwrap());
    let host = gpu.alloc_pinned(COUNT * 4).unwrap();
    // the experts from `first` on, the first one `most` times, and each next one once less
    let picks = |first: usize, most: usize| -> Vec<i32> {
        (0..most).flat_map(|i| std::iter::repeat_n((first + i) as i32, most - i)).collect()
    };
    // which experts have slots, by asking for each
    let found = || -> Vec<usize> {
        let all: Vec<i32> = (0..COUNT as i32).collect();
        let ids = gpu.upload(&all).unwrap();
        held.split(&gpu, (ids.ptr, 0), COUNT, (host.dev, 0)).unwrap();
        let slots = gpu.read::<i32>(ids.ptr, COUNT).unwrap();
        let there = |e: &usize| {
            let missing = i32::from_le_bytes(bytes(&host)[4 * e..][..4].try_into().unwrap()) >= 0;
            for (p, part) in parts.iter().enumerate().filter(|_| !missing) {
                let slot = held.ptr(p) + (slots[*e] as usize * part.bytes) as u64;
                let want = &bytes(&memory)[part.first + e * part.bytes..][..part.bytes];
                assert!(gpu.read::<u8>(slot, part.bytes).unwrap() == want, "expert {e}, matrix {p}");
            }
            !missing
        };
        (0..COUNT).filter(there).collect()
    };
    let refill = |picks: &[i32]| {
        let ids = gpu.upload(picks).unwrap();
        recent.refill(&gpu, 1, whole.ptr, (ids.ptr, picks.len())).unwrap();
    };
    assert_eq!(found(), Vec::from_iter(0..12));
    // more than there are slots
    refill(&picks(20, 15));
    assert_eq!(found(), Vec::from_iter(20..32));
    // fewer: the ones that nobody asked for go, in the order in which the CPU learns that they were used
    refill(&picks(0, 5));
    let five = found();
    assert_eq!((five.len(), &five[..5]), (12, &[0, 1, 2, 3, 4][..]));
    recent.learn(&gpu, 1).unwrap();
    let missing: usize = held.missing().iter().map(|(_, bytes)| bytes).sum();
    assert_eq!(missing, (COUNT - 12) * (BYTES[0] + BYTES[1]));
    // the CPU asks for two others, and a chunk comes before their copies are entered
    for _ in 0..2 {
        recent.uses.note(1, &[35, 36]);
    }
    recent.renew(&gpu, |_, _| &memory).unwrap();
    assert!((0..5).all(|e| found().contains(&e)), "the ones that were used most went first");
    refill(&picks(10, 3));
    let now = found();
    assert!(now.len() == 12 && [10, 11, 12].iter().all(|e| now.contains(e)));
    recent.renew(&gpu, |_, _| &memory).unwrap();
    assert_eq!(found(), now);
    // the same with the copies left to the caller
    let picks: Vec<i32> = (15..30).flat_map(|e| [e; 2]).chain([16, 29, 30]).collect();
    let moves = recent.make_room(&gpu, 1, &picks).unwrap();
    assert!(moves.iter().all(|(e, slot)| !held.has(*e) && *slot < 12) && !moves.is_empty());
    assert_eq!(found().len() + moves.len(), 12);
    for &(e, slot) in &moves {
        for (p, part) in parts.iter().enumerate() {
            let from = whole.at(part.first + e * part.bytes);
            gpu.copy(held.ptr(p) + (slot * part.bytes) as u64, from, part.bytes).unwrap();
        }
    }
    recent.enter(&gpu, 1, &moves).unwrap();
    let mut want = Vec::from_iter(15..26);
    want.push(29);
    assert_eq!(found(), want);
}
