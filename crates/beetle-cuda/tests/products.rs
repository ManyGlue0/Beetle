//! Every way to multiply several rows at once against one matvec per row, which `gpu.rs` checks against the CPU. These
//! need an NVIDIA GPU.

use beetle_core::codecs::{self, BF16, F16, F32, QUANTIZED};
use beetle_cuda::ops::{self, GroupBuf, Matrix, Q8, Q8Buf, Routed, Rows, SharedExpert, Weights};
use beetle_cuda::{DevBuf, Gpu, Limits, woven};

/// Not a multiple of the 512 that a wide tile takes the offsets of at once.
const K: usize = 768;
/// Rows of an expert: no whole number of tiles.
const N: usize = 200;
const EXPERTS: usize = 4;
/// Formats of a shared expert that can go with the routed ones: Q5_K, Q6_K, Q8_0, and Q4_K, which cannot.
const SHARED: [u32; 4] = [13, 14, 8, 12];

struct Bench {
    gpu: Gpu,
    x: DevBuf,
    q: Q8Buf,
    y: DevBuf,
    one: DevBuf,
    scratch: DevBuf,
}

fn noise(n: usize, mut seed: u64) -> Vec<f32> {
    let mut uniform = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    (0..n).map(|_| uniform() + uniform() + uniform()).collect()
}

/// Largest difference relative to the largest value.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let size = want.iter().fold(f32::MIN_POSITIVE, |m, v| m.max(v.abs()));
    let differences = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    differences.fold(0.0, |m: f32, d| if d.is_nan() || m.is_nan() { f32::NAN } else { m.max(d) }) / size
}

impl Bench {
    /// Room for `rows` rows of activations and of products.
    fn new(rows: usize) -> Self {
        let gpu = Gpu::new(0, &[], Limits::default()).unwrap();
        let x = gpu.upload(&noise(rows * K, 1)).unwrap();
        let q = Q8Buf::new(&gpu, rows * K).unwrap();
        q.q8().quantize(&gpu, x.ptr, rows * K).unwrap();
        let y = gpu.alloc(rows * N * 4).unwrap();
        let one = gpu.alloc(N * 4).unwrap();
        let scratch = gpu.alloc(16 * rows * N * 4).unwrap();
        Self { gpu, x, q, y, one, scratch }
    }

    fn matrix(&self, fmt: u32, n: usize) -> Matrix {
        Matrix::upload(&self.gpu, fmt, K, &codecs::random_rows(fmt, K, n, fmt as u64)).unwrap()
    }

    fn product(&self, w: Weights, row: usize) -> Vec<f32> {
        let x = self.x.at(row * K * 4);
        ops::matvec(&self.gpu, &w, x, self.q.q8().at(row * K), self.one.ptr, false).unwrap();
        self.gpu.read(self.one.ptr, w.n).unwrap()
    }

    fn y(&self) -> Rows {
        Rows { ptr: self.y.ptr, stride: N }
    }

    fn result(&self, rows: usize) -> Vec<f32> {
        self.gpu.read(self.y.ptr, rows * N).unwrap()
    }

    fn clear(&self) {
        self.gpu.write(self.y.ptr, &vec![f32::NAN; self.y.bytes / 4]).unwrap();
    }
}

#[test]
fn dense_batches_match_single_products() {
    let t = 137;
    let b = Bench::new(t);
    for &fmt in QUANTIZED {
        let w = b.matrix(fmt, N);
        let want: Vec<f32> = (0..t).flat_map(|row| b.product(*w, row)).collect();
        let check = |what: &str, t: usize| {
            let e = error(&b.result(t), &want[..t * N]);
            // wide tiles multiply the offsets of these as halves; the rounding of the activations is far more than that
            let limit = if t > 64 && [3, 7, 12, 13, 19].contains(&fmt) { 1e-4 } else { 1e-5 };
            assert!(e < limit, "format {fmt}, {t} tokens, {what}: {e}");
            b.clear();
        };
        for t in [1, 3, 8, 9, t] {
            ops::matmul(&b.gpu, &w, b.q.q8(), b.y(), t, None).unwrap();
            check("whole", t);
            ops::matmul(&b.gpu, &w, b.q.q8(), b.y(), t, Some(&b.scratch)).unwrap();
            check("split along K", t);
        }
        for width in [8, 16, 32, 64, 128] {
            ops::matmul_with(&b.gpu, &[(*w, b.y())], b.q.q8(), t, None, width).unwrap();
            check(&format!("tiles of {width}"), t);
        }
    }
}

/// Woven, a matrix has the same products, whole and of its first rows, alone and with others.
#[test]
fn woven_matrices_match_single_products() {
    let t = 137;
    let b = Bench::new(t);
    let mut formats = 0;
    for &fmt in QUANTIZED {
        let rows = codecs::random_rows(fmt, K, N, fmt as u64);
        let whole = Matrix::upload(&b.gpu, fmt, K, &rows).unwrap();
        let (first, last) = rows.split_at(64 * rows.len() / N);
        let w = Matrix::for_products(&b.gpu, fmt, K, &[first, last]).unwrap();
        if !w.is_woven() {
            continue;
        }
        formats += 1;
        let want: Vec<f32> = (0..t).flat_map(|row| b.product(*whole, row)).collect();
        let check = |what: &str, t: usize| {
            let e = error(&b.result(t), &want[..t * N]);
            // offsets as halves, as above
            let limit = if t > 64 && [12, 13].contains(&fmt) { 1e-4 } else { 1e-5 };
            assert!(e < limit, "format {fmt}, {t} tokens, {what}: {e}");
            b.clear();
        };
        for t in [1, 2, 3, 5, 8, 9, 40, t] {
            ops::matmul(&b.gpu, &w, b.q.q8(), b.y(), t, None).unwrap();
            check("whole", t);
            ops::matmul(&b.gpu, &w, b.q.q8(), b.y(), t, Some(&b.scratch)).unwrap();
            check("split along K", t);
            let parts = [w.rows(64, N - 64), w.rows(0, 64)];
            let ys = [Rows { ptr: b.y.at(64 * 4), stride: N }, b.y()];
            ops::matmuls(&b.gpu, &[(parts[0], ys[0]), (parts[1], ys[1])], b.q.q8(), t, None).unwrap();
            check("two parts", t);
        }
        for split in [1, 2] {
            woven::few(&b.gpu, &[(*w, b.y())], b.q.q8(), 7, split).unwrap();
            check(&format!("{split} parts of K"), 7);
        }
        assert!(error(&b.product(*w, 5), &want[5 * N..6 * N]) < 1e-5, "format {fmt}, matvec");
        let two = [(w.rows(0, 64), b.y.ptr), (w.rows(64, N - 64), b.y.at(64 * 4))];
        ops::matvecs(&b.gpu, &two, b.x.ptr, b.q.q8()).unwrap();
        check("matvecs", 1);
    }
    let expected = if b.gpu.info.compute_capability.0 >= 8 { 11 } else { 0 };
    assert_eq!(formats, expected);
}

/// Woven matrices of several formats share launches, also with ones that are not woven beside them.
#[test]
fn woven_matrices_of_several_formats_match_single_products() {
    let b = Bench::new(9);
    let rows = |i: usize| [N, 33, 1, 64, 16][i % 5];
    let load = |(i, &fmt): (usize, &u32)| {
        let data = codecs::random_rows(fmt, K, rows(i), fmt as u64);
        let whole = Matrix::upload(&b.gpu, fmt, K, &data).unwrap();
        (Matrix::for_products(&b.gpu, fmt, K, &[&data]).unwrap(), whole)
    };
    let matrices: Vec<_> = QUANTIZED.iter().enumerate().map(load).collect();
    let stride: usize = matrices.iter().map(|(w, _)| w.n).sum();
    let y = b.gpu.alloc(9 * stride * 4).unwrap();
    let mut start = 0;
    let place = |(w, _): &(Matrix, Matrix)| {
        start += w.n;
        (**w, Rows { ptr: y.at((start - w.n) * 4), stride })
    };
    let products: Vec<(Weights, Rows)> = matrices.iter().map(place).collect();
    for t in [1, 2, 5, 6, 8, 9] {
        b.gpu.write(y.ptr, &vec![f32::NAN; 9 * stride]).unwrap();
        if t == 1 {
            let products: Vec<_> = products.iter().map(|&(w, y)| (w, y.ptr)).collect();
            ops::matvecs(&b.gpu, &products, b.x.ptr, b.q.q8()).unwrap();
        } else {
            ops::products(&b.gpu, &products, b.x.ptr, b.q.q8(), t, Some(&b.scratch)).unwrap();
        }
        let got: Vec<f32> = b.gpu.read(y.ptr, 9 * stride).unwrap();
        for ((_, to), (_, whole)) in products.iter().zip(&matrices) {
            for i in 0..t {
                let first = (to.ptr - y.ptr) as usize / 4 + i * stride;
                let e = error(&got[first..first + whole.n], &b.product(**whole, i));
                assert!(e < 1e-5, "format {}, token {i} of {t}: {e}", whole.fmt);
            }
        }
        assert!(got[t * stride..].iter().all(|v| v.is_nan()), "tokens past the last");
    }
}

#[test]
fn float_batches_match_single_products() {
    let t = 137;
    let b = Bench::new(t);
    for fmt in [F32, F16, BF16] {
        let w = b.matrix(fmt, N);
        let want: Vec<f32> = (0..t).flat_map(|row| b.product(*w, row)).collect();
        for t in [1, 3, 8, 9, t] {
            for scratch in [None, Some(&b.scratch)] {
                let x = Rows { ptr: b.x.ptr, stride: K };
                ops::matmul_float(&b.gpu, &w, x, b.y(), t, scratch).unwrap();
                let e = error(&b.result(t), &want[..t * N]);
                assert!(e < 1e-5, "format {fmt}, {t} tokens, scratch {}: {e}", scratch.is_some());
                b.clear();
            }
        }
    }
}

#[test]
fn several_matrices_match_one_at_a_time() {
    let b = Bench::new(4);
    for &fmt in QUANTIZED.iter().chain(&[F32, F16, BF16]) {
        let w = b.matrix(fmt, N);
        for sizes in [vec![N], vec![N, 64], vec![128, 16, 33], vec![200, 1, 64, 7], vec![8; 5]] {
            let products: Vec<_> =
                sizes.iter().enumerate().map(|(i, &n)| (w.rows(N - n, n), b.y.at(i * N * 4))).collect();
            // five do not fit into the rows of y, so the last goes over the first
            let products = &products[..products.len().min(4)];
            ops::matvecs(&b.gpu, products, b.x.ptr, b.q.q8()).unwrap();
            for &(w, y) in products {
                let e = error(&b.gpu.read(y, w.n).unwrap(), &b.product(w, 0));
                assert!(e < 1e-5, "format {fmt}, rows {sizes:?}: {e}");
            }
        }
    }
}

/// The same with several rows of activations, in tiles, whole and in slices, with rows of the results that are apart.
#[test]
fn several_matrices_in_tiles_match_single_products() {
    let t = 37;
    let b = Bench::new(t);
    for &fmt in QUANTIZED {
        let w = b.matrix(fmt, N);
        let want: Vec<Vec<f32>> = (0..t).map(|row| b.product(*w, row)).collect();
        for sizes in [vec![200], vec![64, 1, 65], vec![1, 2, 3, 128], vec![40; 5]] {
            let mut end = 0;
            let place = |&n: &usize| {
                end += n;
                (w.rows(end - n, n), Rows { ptr: b.y.at((end - n) * 4), stride: N })
            };
            let products: Vec<_> = sizes.iter().map(place).collect();
            for t in [2, 8, 16, t] {
                for scratch in [None, Some(&b.scratch)] {
                    ops::matmuls(&b.gpu, &products, b.q.q8(), t, scratch).unwrap();
                    let got = b.result(t);
                    for (got, want) in got.chunks(N).zip(&want) {
                        let e = error(&got[..end], &want[..end]);
                        let cut = scratch.is_some();
                        assert!(e < 1e-5, "format {fmt}, rows {sizes:?}, {t} tokens, slices {cut}: {e}");
                    }
                    assert!(got.chunks(N).all(|row| row[end..].iter().all(|v| v.is_nan())), "rows past the last");
                    b.clear();
                }
            }
        }
    }
}

/// Rows long enough for the kernels that a pass over a few tokens uses: alone, and with matrices of other formats.
#[test]
fn a_few_tokens_match_single_products() {
    const K: usize = 1024;
    let (gpu, most) = (Gpu::new(0, &[], Limits::default()).unwrap(), 8);
    let x = gpu.upload(&noise(most * K, 1)).unwrap();
    let q = Q8Buf::new(&gpu, most * K).unwrap();
    q.q8().quantize(&gpu, x.ptr, most * K).unwrap();
    let formats: Vec<u32> = QUANTIZED.iter().copied().chain([F32, F16, BF16]).collect();
    let rows = |i: usize| [N, 33, 1, 64][i % 4];
    let stride: usize = (0..formats.len()).map(rows).sum();
    let load = |(i, &fmt): (usize, &u32)| {
        Matrix::upload(&gpu, fmt, K, &codecs::random_rows(fmt, K, rows(i), fmt as u64)).unwrap()
    };
    let matrices: Vec<Matrix> = formats.iter().enumerate().map(load).collect();
    let (y, one) = (gpu.alloc(most * stride * 4).unwrap(), gpu.alloc(N * 4).unwrap());
    let single = |w: &Matrix, t: usize| -> Vec<f32> {
        ops::matvec(&gpu, w, x.at(t * K * 4), q.q8().at(t * K), one.ptr, false).unwrap();
        gpu.read(one.ptr, w.n).unwrap()
    };
    let mut start = 0;
    let place = |w: &Matrix| {
        start += w.n;
        (**w, Rows { ptr: y.at((start - w.n) * 4), stride })
    };
    let products: Vec<(Weights, Rows)> = matrices.iter().map(place).collect();
    let alone = products.iter().map(|p| vec![*p]).collect::<Vec<_>>();
    for t in 2..=most {
        for (what, launches) in [("alone", &alone), ("together", &vec![products.clone()])] {
            gpu.write(y.ptr, &vec![f32::NAN; most * stride]).unwrap();
            launches.iter().for_each(|all| ops::products(&gpu, all, x.ptr, q.q8(), t, None).unwrap());
            let got: Vec<f32> = gpu.read(y.ptr, most * stride).unwrap();
            for ((w, to), matrix) in products.iter().zip(&matrices) {
                for i in 0..t {
                    let first = (to.ptr - y.ptr) as usize / 4 + i * stride;
                    let e = error(&got[first..first + w.n], &single(matrix, i));
                    assert!(e < 1e-5, "format {}, token {i} of {t}, {what}: {e}", w.fmt);
                }
            }
            assert!(got[t * stride..].iter().all(|v| v.is_nan()), "tokens past the last");
        }
    }
}

/// More than fit into one launch, with a format in between that has to go on its own.
#[test]
fn matrices_of_several_formats_match_one_at_a_time() {
    let b = Bench::new(11);
    let formats = [13, F32, 108, 14, 10, 23, BF16, 12, 12, 13, F16];
    for sizes in [[64; 11], [N, 1, 33, 7, 9, N, 16, 128, 5, 2, 40]] {
        let matrices: Vec<_> = formats.iter().zip(sizes).map(|(&fmt, n)| b.matrix(fmt, n)).collect();
        let products: Vec<_> = matrices.iter().enumerate().map(|(i, w)| (**w, b.y.at(i * N * 4))).collect();
        ops::matvecs(&b.gpu, &products, b.x.ptr, b.q.q8()).unwrap();
        for &(w, y) in &products {
            let e = error(&b.gpu.read(y, w.n).unwrap(), &b.product(w, 0));
            assert!(e < 1e-5, "format {}, {} rows: {e}", w.fmt, w.n);
        }
    }
}

#[test]
fn routed_experts_match_single_products() {
    let slots = 3;
    let b = Bench::new(slots + 1);
    let ids = b.gpu.upload(&[2i32, 0, 3]).unwrap();
    for &fmt in QUANTIZED {
        let w = b.matrix(fmt, EXPERTS * N);
        let with_shared = SHARED.map(|s| (K, Some(s)));
        for (stride, shared) in [(0, None), (K, None)].into_iter().chain(with_shared).chain([(0, Some(8))]) {
            let routed = Routed { n: N, ids: ids.ptr, slots, stride };
            let row = |slot: usize| slot * stride / K;
            let mut want: Vec<f32> =
                [2, 0, 3].iter().enumerate().flat_map(|(s, e)| b.product(w.rows(e * N, N), row(s))).collect();
            if let Some(shared) = shared {
                let shared = b.matrix(shared, N);
                want.extend(b.product(*shared, row(slots)));
                ops::experts_and_shared(&b.gpu, &w, &shared, routed, b.q.q8(), b.y()).unwrap();
            } else {
                ops::experts(&b.gpu, &w, routed, b.q.q8(), b.y()).unwrap();
            }
            let e = error(&b.result(want.len() / N), &want);
            assert!(e < 1e-5, "format {fmt}, stride {stride}, shared {shared:?}: {e}");
            b.clear();
        }
    }
}

#[test]
fn grouped_experts_match_single_products() {
    const USED: usize = 2;
    let most = 60;
    let b = Bench::new(most * (USED + 1));
    let groups = GroupBuf::new(&b.gpu, most * USED).unwrap();
    for &fmt in QUANTIZED {
        let w = b.matrix(fmt, EXPERTS * N);
        for (t, width) in [(1, 8), (3, 8), (8, 8), (most, 8), (most, 16), (most, 32), (most, 64)] {
            // expert 1 is used by most tokens, 3 by few
            let expert = |e: usize| if e % USED == 0 { 1 } else { [0, 2, 0, 3][e / USED % 4] };
            let ids: Vec<i32> = (0..t * USED).map(expert).collect();
            let on_gpu = b.gpu.upload(&ids).unwrap();
            let g = groups.group(&b.gpu, on_gpu.ptr, t, USED, EXPERTS, width).unwrap();
            for share in [1, USED] {
                let product = |(e, &x): (usize, &i32)| b.product(w.rows(x as usize * N, N), e / share);
                let want: Vec<f32> = ids.iter().enumerate().flat_map(product).collect();
                ops::matmul_experts(&b.gpu, &w, N, b.q.q8(), b.y(), &g, share).unwrap();
                let e = error(&b.result(ids.len()), &want);
                assert!(e < 1e-5, "format {fmt}, {t} tokens, tiles of {width}, share {share}: {e}");
                b.clear();

                for shared in SHARED {
                    let ws = b.matrix(shared, N);
                    let q: Q8 = b.q.q8().at(ids.len() * K);
                    let y = Rows { ptr: b.y.at(ids.len() * N * 4), stride: N };
                    let expert = SharedExpert { w: *ws, q, y, t };
                    ops::matmul_experts_and_shared(&b.gpu, &w, b.q.q8(), b.y(), &g, share, expert, None).unwrap();
                    let rows = (0..t).flat_map(|i| b.product(*ws, ids.len() + i));
                    let e = error(&b.result(ids.len() + t), &want.iter().copied().chain(rows).collect::<Vec<_>>());
                    assert!(e < 1e-5, "format {fmt} and {shared}, {t} tokens, tiles of {width}: {e}");
                    b.clear();
                }
            }
        }
    }
}

#[test]
fn pinned_matrices_are_read_from_ram() {
    let b = Bench::new(1);
    let data = codecs::random_rows(8, K, 100, 3);
    let (vram, ram) = (Matrix::upload(&b.gpu, 8, K, &data).unwrap(), Matrix::pin(&b.gpu, 8, K, &data).unwrap());
    let ids = b.gpu.upload(&[99i32, 0, 42]).unwrap();
    let rows = [&vram, &ram].map(|w| {
        let out = b.gpu.alloc(3 * K * 4).unwrap();
        ops::gather_rows(&b.gpu, w, ids.ptr, 3, out.ptr).unwrap();
        b.gpu.read::<f32>(out.ptr, 3 * K).unwrap()
    });
    assert!(rows[0] == rows[1] && rows[0].iter().any(|&v| v != 0.0));
}

/// A few rows against a matrix that is large enough for the kernels that take several of its rows per thread.
#[test]
fn large_products_of_a_few_rows_equal_single_ones() {
    // no whole number of blocks, and groups that 32 threads do not share evenly
    let (gpu, n, k) = (Gpu::new(0, &[], Limits::default()).unwrap(), 2150, 1280);
    let q = Q8Buf::new(&gpu, 8 * k).unwrap();
    q.q8().quantize(&gpu, gpu.upload(&noise(8 * k, 1)).unwrap().ptr, 8 * k).unwrap();
    let (y, one) = (gpu.alloc(8 * n * 4).unwrap(), gpu.alloc(n * 4).unwrap());
    for &fmt in QUANTIZED {
        let w = Matrix::upload(&gpu, fmt, k, &codecs::random_rows(fmt, k, n, fmt as u64)).unwrap();
        for t in 1..=8 {
            gpu.write(y.ptr, &vec![f32::NAN; 8 * n]).unwrap();
            ops::matmul(&gpu, &w, q.q8(), Rows { ptr: y.ptr, stride: n }, t, None).unwrap();
            for row in 0..t {
                ops::matvec(&gpu, &w, 0, q.q8().at(row * k), one.ptr, false).unwrap();
                let (got, want) = (gpu.read(y.at(row * n * 4), n), gpu.read(one.ptr, n));
                let (got, want): (Vec<f32>, Vec<f32>) = (got.unwrap(), want.unwrap());
                assert!(got == want, "format {fmt}, row {row} of {t}: {}", error(&got, &want));
            }
        }
    }
}

/// As in the file, or woven with `WOVEN` in the environment.
fn weights(gpu: &Gpu, fmt: u32, k: usize, rows: &[u8]) -> Matrix {
    match std::env::var_os("WOVEN") {
        Some(_) => Matrix::for_products(gpu, fmt, k, &[rows]).unwrap(),
        None => Matrix::upload(gpu, fmt, k, rows).unwrap(),
    }
}

/// Numbers separated by commas from the environment.
fn list(name: &str, usual: &str) -> Vec<usize> {
    let given = std::env::var(name).unwrap_or(usual.into());
    given.split(',').map(|v| v.parse().unwrap()).collect()
}

/// Prints how the time of a product grows with the number of tokens, and how fast a matvec reads W: `cargo test
/// --release -p beetle-cuda --test products -- --ignored --nocapture`. `FORMATS` and `SHAPES` (rows, values to a row,
/// and so on) in the environment say which. The best of many rounds counts, in case something else uses the GPU too.
#[test]
#[ignore = "a measurement"]
fn speed_of_short_products() {
    let gpu = Gpu::new(0, &[], Limits::default()).unwrap();
    let split = list("SPLIT", "0")[0];
    if split > 0 {
        let free = |fmt: &usize| gpu.blocks_at_once(&format!("bt_wv_{fmt}"), 256).unwrap();
        println!("blocks at once: {:?}", list("FORMATS", "12").iter().map(free).collect::<Vec<_>>());
    }
    for shape in list("SHAPES", "17408,5120,5120,17408,1024,2048").chunks(2) {
        let (n, k) = (shape[0], shape[1]);
        let q = Q8Buf::new(&gpu, 9 * k).unwrap();
        q.q8().quantize(&gpu, gpu.upload(&noise(9 * k, 1)).unwrap().ptr, 9 * k).unwrap();
        let y = gpu.alloc(9 * n * 4).unwrap();
        for fmt in list("FORMATS", "11,12,13,14,23,108") {
            let fmt = fmt as u32;
            let rows = codecs::random_rows(fmt, k, n, 1);
            let w = weights(&gpu, fmt, k, &rows);
            let time = |t: usize| {
                let once = || match t {
                    1..=8 if split > 0 => {
                        woven::few(&gpu, &[(*w, Rows { ptr: y.ptr, stride: n })], q.q8(), t, split).unwrap()
                    }
                    0 => ops::matvec(&gpu, &w, 0, q.q8(), y.ptr, false).unwrap(),
                    _ => ops::matmul(&gpu, &w, q.q8(), Rows { ptr: y.ptr, stride: n }, t, None).unwrap(),
                };
                let round = |_| {
                    let start = std::time::Instant::now();
                    (0..20).for_each(|_| once());
                    gpu.sync().unwrap();
                    start.elapsed().as_secs_f64() * 1e6 / 20.0
                };
                (0..40).map(round).fold(f64::MAX, f64::min)
            };
            let times: Vec<f64> = (0..=9).map(time).collect();
            let all: Vec<String> = times[1..].iter().map(|t| format!("{t:>6.1}")).collect();
            let speed = rows.len() as f64 / times[0] / 1e3;
            println!(
                "{n:>5} x {k:>5}, format {fmt:>3}: matvec {:>6.1} us, {speed:>4.0} GB/s, then 1 to 9 tokens {}",
                times[0],
                all.join(" ")
            );
        }
    }
}

/// The same for batches: ms, and 10^12 products of values per second. `FORMATS`, `TOKENS` and `SHAPES` (rows, values to
/// a row, and so on) in the environment say which.
#[test]
#[ignore = "a measurement"]
fn speed_of_batches() {
    let gpu = Gpu::new(0, &[], Limits::default()).unwrap();
    let tokens = list("TOKENS", "1,8,16,32,64,256,1024");
    let most = *tokens.iter().max().unwrap();
    for shape in list("SHAPES", "39936,6656,8192,6656").chunks(2) {
        let (n, k) = (shape[0], shape[1]);
        let q = Q8Buf::new(&gpu, most * k).unwrap();
        q.q8().quantize(&gpu, gpu.upload(&noise(most * k, 1)).unwrap().ptr, most * k).unwrap();
        let (y, parts) = (gpu.alloc(most * n * 4).unwrap(), gpu.alloc(1024 * 2048 * 4).unwrap());
        for fmt in list("FORMATS", "12") {
            let w = weights(&gpu, fmt as u32, k, &codecs::random_rows(fmt as u32, k, n, 1));
            for &t in &tokens {
                let go = || {
                    let y = Rows { ptr: y.ptr, stride: n };
                    ops::matmul(&gpu, &w, q.q8(), y, t, Some(&parts)).unwrap()
                };
                go();
                gpu.sync().unwrap();
                // the best of many rounds; several products each, because to wait for the GPU takes a while on Windows
                let (begin, mut s) = (std::time::Instant::now(), f64::MAX);
                let round = (200 / t).clamp(2, 20);
                while begin.elapsed().as_secs_f64() < 0.5 {
                    let start = std::time::Instant::now();
                    (0..round).for_each(|_| go());
                    gpu.sync().unwrap();
                    s = s.min(start.elapsed().as_secs_f64() / round as f64);
                }
                let rate = (n * k * t) as f64 / s / 1e12;
                println!("{n:>5} x {k:>5}, format {fmt:>3}, {t:>4} tokens: {:>7.3} ms {rate:>6.1}", s * 1e3);
            }
        }
    }
}
