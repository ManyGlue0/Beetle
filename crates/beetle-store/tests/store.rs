//! These need an NVIDIA GPU.

use std::path::PathBuf;

use beetle_core::{GgmlType, Header, TensorInfo};
use beetle_cuda::{Gpu, Limits};
use beetle_store::{Config, Key, Layer, Packed, Profile, Store, find, layers, pack, packed_path};

const NAMES: [&str; 3] = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
const EXPERTS: usize = 60;

/// A model with experts in layers 2 to 5, in two files; the even layers have larger down matrices.
struct Model {
    header: Header,
    layers: Vec<Layer>,
    dir: PathBuf,
}

fn sizes(layer: usize) -> [usize; 3] {
    [5000, 5000, if layer.is_multiple_of(2) { 9001 } else { 4096 }]
}

/// Byte `i` of a matrix.
fn value(layer: usize, expert: usize, part: usize, i: usize) -> u8 {
    let x = (((layer * 64 + expert) * 4 + part) * 16384 + i) as u64;
    (x.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8
}

impl Model {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("beetle-store-{}-{name}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let mut files = [vec![7; 32], vec![9; 4096 + 96]];
        let mut tensors = Vec::new();
        for layer in 2..6 {
            let shard = layer / 4;
            for (part, (bytes, name)) in sizes(layer).into_iter().zip(NAMES).enumerate() {
                let file = &mut files[shard];
                file.resize(file.len().next_multiple_of(32), 0);
                tensors.push(TensorInfo {
                    name: format!("blk.{layer}.{name}"),
                    dims: vec![bytes as u64, 1, EXPERTS as u64],
                    ty: GgmlType::I8,
                    shard,
                    offset: file.len() as u64,
                    n_bytes: (bytes * EXPERTS) as u64,
                });
                (0..EXPERTS).for_each(|e| file.extend((0..bytes).map(|i| value(layer, e, part, i))));
            }
        }
        let paths: Vec<_> = (1..3).map(|i| dir.join(format!("model-0000{i}-of-00002.gguf"))).collect();
        files.iter().zip(&paths).for_each(|(file, path)| std::fs::write(path, file).unwrap());
        let header = Header::new(Default::default(), tensors, paths).unwrap();
        let layers = layers(&header, &NAMES).unwrap();
        assert_eq!(layers.iter().map(|l| l.index).collect::<Vec<_>>(), [2, 3, 4, 5]);
        Self { header, layers, dir }
    }

    fn pack(&self) -> Packed {
        let path = packed_path(&self.header.paths[0]);
        assert!(find(&self.header, &self.layers).unwrap().is_none());
        let mut last = (0, 0);
        pack(&self.header, &self.layers, &path, |n, total| last = (n, total)).unwrap();
        assert_eq!((last.0, last.0), (last.1, std::fs::metadata(&path).unwrap().len()));
        find(&self.header, &self.layers).unwrap().unwrap()
    }

    fn store(&self, gpu: &Gpu, packed: Option<Packed>, slots: usize, profile: Profile) -> Store {
        // the two sizes of expert take 10 and 8 pages; each has a buffer of its own in VRAM
        let bytes = slots * (18 << 12);
        let rounding = 2 * (gpu.vram().charge(1).unwrap() + 4096);
        let config = Config { vram: rounding + bytes, ram: bytes, readers: 4, profile };
        Store::new(gpu, &self.header, self.layers.clone(), packed, config).unwrap()
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize % n
    }
}

/// Fetch experts and compare every byte that arrives.
fn check(gpu: &Gpu, store: &mut Store, layer: usize, experts: &[u16], most: usize) {
    store.picked(layer, [experts.iter().copied()]).unwrap();
    let mut fetch = store.fetch(layer, experts).unwrap();
    let mut seen = Vec::new();
    loop {
        let batch = store.next(gpu, &mut fetch, most).unwrap();
        if batch.is_empty() {
            break;
        }
        assert!(batch.len() <= most);
        for &(expert, matrices) in &batch {
            for (part, (at, bytes)) in matrices.into_iter().zip(sizes(layer)).enumerate() {
                let got = gpu.read::<u8>(at, bytes).unwrap();
                let bad = (0..bytes).filter(|&i| got[i] != value(layer, usize::from(expert), part, i)).count();
                assert_eq!(bad, 0, "matrix {part} of expert {expert} of layer {layer}");
            }
            seen.push(expert);
        }
        store.done(gpu, layer, batch.into_iter().map(|(e, _)| e)).unwrap();
    }
    seen.sort_unstable();
    let mut experts = experts.to_vec();
    experts.sort_unstable();
    experts.dedup();
    assert_eq!(seen, experts);
}

fn random_use(gpu: &Gpu, store: &mut Store, rounds: usize) {
    let mut random = Random(rounds as u64);
    for round in 0..rounds {
        for layer in 2..6 {
            // low numbers are more popular
            let mut pick = || (random.below(EXPERTS) * random.below(EXPERTS) / EXPERTS) as u16;
            let (now, next): (Vec<_>, Vec<_>) = (0..8).map(|_| (pick(), pick())).unzip();
            if layer < 5 {
                store.read_early(layer + 1, &next[..3]).unwrap();
            }
            check(gpu, store, layer, &now, 1 + round % 9);
        }
        store.advance(1);
        if round % 16 == 5 {
            let all: Vec<u16> = (0..EXPERTS as u16).rev().collect();
            check(gpu, store, 2 + round / 16 % 4, &all, 16);
        }
    }
}

#[test]
fn experts_arrive_whole() {
    let gpu = Gpu::new(0, &[], Limits::default()).unwrap();
    let model = Model::new("whole");
    let mut runs = Vec::new();
    for packed in [None, Some(model.pack())] {
        let mut store = model.store(&gpu, packed, 30, Profile::default());
        assert_eq!(store.capacity(), [(60, 30 * (18 << 12)); 2]);
        random_use(&gpu, &mut store, 40);
        let s = store.stats;
        println!("{s:?}, disk busy {:?}", store.disk_busy());
        assert!(s.in_vram > 100 && s.in_ram > 100 && s.early > 20 && s.early_used > 5 && s.kept > 100);
        assert!(s.in_vram + s.in_ram < s.uses && s.early_used <= s.early);
        runs.push(store.profile());
    }
    assert_eq!(runs[0], runs[1]);
    assert_eq!(runs[0].tokens, 40);
}

#[test]
fn a_store_starts_with_the_experts_used_most() {
    let gpu = Gpu::new(0, &[], Limits::default()).unwrap();
    let model = Model::new("preload");
    // experts 10 to 49 of every layer, the later the more, and some the model does not have
    let mut profile = Profile { tokens: 1000, ..Default::default() };
    let keys = (2..6).flat_map(|layer| (10..50).map(move |e| (layer, e)));
    profile.uses.extend(keys.map(|k: Key| (k, u64::from(k.1) * 4 + u64::from(k.0))));
    profile.uses.extend([((9, 0), 1 << 40), ((2, 60), 1 << 40), ((0, 1), 1 << 40)]);
    let mut store = model.store(&gpu, None, 30, profile);
    let mut progress = Vec::new();
    store.preload(|n, total| progress.push((n, total))).unwrap();
    let &(n, total) = progress.last().unwrap();
    assert_eq!(n, total);
    // 18 slots per size and tier at least: the best 9 experts of each layer in VRAM, the next 9 in RAM
    check(&gpu, &mut store, 4, &[49, 48, 47, 46, 45, 44, 43, 42, 41], 16);
    assert_eq!((store.stats.uses, store.stats.in_vram), (9, 9));
    check(&gpu, &mut store, 5, &[38, 37, 36, 35, 34, 33], 16);
    assert_eq!((store.stats.uses, store.stats.in_vram, store.stats.in_ram), (15, 9, 6));
    assert!(!store.has(5, 0) && !store.has(1, 0) && store.has(5, 49));
    let profile = store.profile();
    assert_eq!((profile.uses[&(4, 49)], profile.uses.contains_key(&(9, 0))), (49 * 4 + 4 + 1, false));
    random_use(&gpu, &mut store, 10);
}

#[test]
fn experts_picked_lately_stay() {
    let gpu = Gpu::new(0, &[], Limits::default()).unwrap();
    let model = Model::new("lately");
    // earlier runs used others
    let uses = (2..6).flat_map(|layer| (30..60).map(move |e| ((layer, e), 1000))).collect();
    let mut store = model.store(&gpu, None, 30, Profile { tokens: 1000, uses });
    store.preload(|_, _| {}).unwrap();
    // a long pass picks many experts once and a few again and again
    let token = |t: u16| [1, 2, 3, 4, 5 + t % 20];
    store.picked(2, (0..40).map(token)).unwrap();
    let all: Vec<u16> = (1..25).collect();
    let mut fetch = store.fetch(2, &all).unwrap();
    while let ready = store.next(&gpu, &mut fetch, 4).unwrap()
        && !ready.is_empty()
    {
        store.done(&gpu, 2, ready.iter().map(|r| r.0)).unwrap();
    }
    // others of the same size come and go
    for round in 0..12 {
        let experts: Vec<u16> = (0..4).map(|i| 5 + (round * 4 + i) % 50).collect();
        check(&gpu, &mut store, 3, &experts, 4);
    }
    assert!((1..5).all(|e| store.has(2, e)));
    store.stats = Default::default();
    check(&gpu, &mut store, 2, &[1, 2, 3, 4], 4);
    assert_eq!(store.stats.in_vram + store.stats.in_ram, 4);
    assert!(store.picked(2, [[60]]).is_err() && store.picked(1, [[0]]).is_err());
}

#[test]
fn damaged_files_are_reported() {
    let gpu = Gpu::new(0, &[], Limits::default()).unwrap();
    let model = Model::new("damaged");
    let packed = model.pack();
    let whole = std::fs::read(&packed.path).unwrap();
    let error = |bytes: &[u8]| {
        std::fs::write(&packed.path, bytes).unwrap();
        find(&model.header, &model.layers).err().map(|e| format!("{e:#}")).unwrap_or_default()
    };
    let changed = |at: usize| {
        let mut bytes = whole.clone();
        bytes[at] ^= 1;
        error(&bytes)
    };
    assert_eq!(error(&whole), "");
    assert!(error(&whole[..whole.len() - 1]).contains("not complete"));
    assert!(error(&whole[..100]).contains("ends early"));
    assert!(changed(0).contains("does not hold packed experts"));
    assert!(changed(8).contains("version"));
    assert!(changed(32).contains("no layer 2"));
    assert!(changed(32 + 24).contains("another layout"));
    assert!(changed(packed.offsets[1] as usize + 17).contains("other values"));

    // a model that lost its end after it was opened
    let mut store = model.store(&gpu, None, 30, Profile::default());
    let path = &model.header.paths[1];
    let bytes = std::fs::read(path).unwrap();
    std::fs::write(path, &bytes[..bytes.len() - 5000]).unwrap();
    let mut fetch = store.fetch(5, &[1, 59]).unwrap();
    let e = loop {
        match store.next(&gpu, &mut fetch, 1) {
            Ok(batch) => assert_eq!(batch[0].0, 1),
            Err(e) => break format!("{e:#}"),
        }
    };
    assert!(e.contains("expert 59 of layer 5") && e.contains("ends early"), "{e}");
    // the rest still works
    check(&gpu, &mut store, 5, &[1, 2, 3], 2);
    std::fs::write(path, &bytes).unwrap();
    check(&gpu, &mut store, 5, &[59, 58], 2);
}

/// `BEETLE_MODEL` is the first file of a model with a packed file beside it.
#[test]
#[ignore = "needs a model"]
fn a_real_packed_file() {
    let header = Header::read(std::env::var_os("BEETLE_MODEL").unwrap()).unwrap();
    let layers = layers(&header, &NAMES).unwrap();
    let packed = find(&header, &layers).unwrap().expect("a packed file");
    println!("{}: {} layers, {} experts", packed.path.display(), layers.len(), layers[0].experts);
}
