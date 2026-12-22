use monopoly_cuda::{DevBuf, Gpu, Limits, args};

use super::{close, noise};

fn gpu() -> Gpu {
    Gpu::new(0, crate::KERNELS, Limits::default()).unwrap()
}

fn read(gpu: &Gpu, buf: &DevBuf) -> Vec<f32> {
    gpu.read(buf.ptr, buf.bytes / 4).unwrap()
}

#[test]
fn best_blocks() {
    let gpu = gpu();
    // few levels make ties, which go to the earlier block; the second case takes several passes over the scores
    for (blocks, top, levels) in [(1500usize, 512usize, 5.0f32), (40000, 2048, 1e9), (300, 512, 5.0)] {
        let block = 4;
        let last = blocks * block + 1;
        let scores: Vec<f32> = noise(blocks, 1).iter().map(|v| (v * levels).round().max(0.0) / levels).collect();
        let (bs, position) = (gpu.upload(&scores).unwrap(), gpu.upload(&[last as i32]).unwrap());
        let (cells, count) = (gpu.alloc((top + 1) * block * 4).unwrap(), gpu.alloc(4).unwrap());
        let args = args![
            bs.ptr, blocks as i32, position.ptr, top as i32, block as i32, cells.ptr, ((top + 1) * block) as i32,
            count.ptr, 0i32, 0i32,
        ];
        gpu.launch("qw_select", 1, 1024, args).unwrap();
        let n = gpu.read::<i32>(count.ptr, 1).unwrap()[0] as usize;
        let got: Vec<i32> = gpu.read(cells.ptr, n).unwrap();
        let mut best: Vec<usize> = (0..blocks).collect();
        best.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        best.truncate(top);
        best.sort();
        let want = best.iter().flat_map(|b| b * block..(b + 1) * block).chain(blocks * block..last + 1);
        assert!(got.iter().map(|&c| c as usize).eq(want), "the best {top} of {blocks}");
    }
}

/// The routing of a chunk, and the router kernel that also does the product and quantizes.
#[test]
fn routing() {
    let gpu = gpu();
    let (d, experts, used) = (512usize, 256usize, 8usize);
    let (w, x) = (noise((experts + 1) * d, 1), noise(d, 2));
    let logits: Vec<f32> = w.chunks(d).map(|row| row.iter().zip(&x).map(|(a, b)| a * b).sum()).collect();
    let mut best: Vec<usize> = (0..experts).collect();
    best.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    best.truncate(used);
    let sum: f32 = best.iter().map(|&e| (logits[e] - logits[best[0]]).exp()).sum();
    let shares: Vec<f32> = best.iter().map(|&e| (logits[e] - logits[best[0]]).exp() / sum).collect();

    let (bw, bx, y) = (gpu.upload(&w).unwrap(), gpu.upload(&x).unwrap(), gpu.alloc((experts + 1) * 4).unwrap());
    let (ids, weights) = (gpu.alloc(used * 4).unwrap(), gpu.alloc(used * 4).unwrap());
    let (xq, xd, done) = (gpu.alloc(d).unwrap(), gpu.alloc(d / 32 * 4).unwrap(), gpu.alloc(4).unwrap());
    let check = |what: &str| {
        let got: Vec<i32> = gpu.read(ids.ptr, used).unwrap();
        assert!(got.iter().map(|&e| e as usize).eq(best.iter().copied()), "{what}");
        close(what, &read(&gpu, &weights), &shares, 1e-4);
        gpu.clear(&ids).unwrap();
    };
    let (n, k, e, u) = ((experts + 1) as i32, d as i32, experts as i32, used as i32);
    for _ in 0..2 {
        let args = args![bw.ptr, bx.ptr, y.ptr, n, k, xq.ptr, xd.ptr, ids.ptr, weights.ptr, e, u, done.ptr];
        gpu.launch("qw_router", (experts + 1).div_ceil(4), 256, args).unwrap();
        close("router", &read(&gpu, &y), &logits, 1e-5);
        check("one token");
        let q: Vec<i8> = gpu.read(xq.ptr, d).unwrap();
        let off = monopoly_core::codecs::quant_q8_1(&x).0.iter().zip(&q).map(|(a, b)| (a - b).abs()).max();
        assert!(off <= Some(1));
    }
    gpu.launch("qw_route", 1, 32, args![y.ptr, n, ids.ptr, weights.ptr, e, u]).unwrap();
    check("a chunk");
}
