//! The scorer against plain CPU code, with random weights.

use std::collections::HashMap;
use std::path::PathBuf;

use monopoly_core::sampling::Rng;
use monopoly_core::{Gguf, Writer, codecs};
use monopoly_cuda::{Gpu, Limits};
use monopoly_vision::{Scorer, ScorerShape, kernels};

const D: usize = 192;
const HEADS: usize = 3;
const HIDDEN: usize = 160;
const T: usize = 90;

type Rows = Vec<Vec<f32>>;

struct Cpu(HashMap<String, Vec<f32>>);

impl Cpu {
    fn linear(&self, name: &str, x: &Rows) -> Rows {
        let (w, b) = (&self.0[&format!("{name}.weight")], &self.0[&format!("{name}.bias")]);
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
        x.iter().map(|x| w.chunks(x.len()).zip(b).map(|(w, b)| dot(w, x) + b).collect()).collect()
    }

    fn norm(&self, name: &str, x: &Rows) -> Rows {
        let (w, b) = (&self.0[&format!("{name}.weight")], &self.0[&format!("{name}.bias")]);
        let row = |x: &Vec<f32>| {
            let mean = x.iter().sum::<f32>() / D as f32;
            let deviation = (x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / D as f32 + 1e-5).sqrt();
            (0..D).map(|i| (x[i] - mean) / deviation * w[i] + b[i]).collect()
        };
        x.iter().map(row).collect()
    }

    fn scores(&self, x: &Rows, kind: usize) -> Vec<f32> {
        let of_kind = &self.0["token_types.weight"][kind * D..][..D];
        let add = |x: &Rows, y: &Rows| -> Rows {
            x.iter().zip(y).map(|(x, y)| x.iter().zip(y).map(|(x, y)| x + y).collect()).collect()
        };
        let mut x = add(x, &vec![of_kind.to_vec(); T]);
        for l in [4, 5] {
            let name = |s: &str| format!("blk.{l}.{s}");
            let qkv = self.linear(&name("attn_qkv"), &self.norm(&name("attn_norm"), &x));
            let size = D / HEADS;
            let attended = |t: usize| -> Vec<f32> {
                let head = |h: usize| {
                    let part = |t: usize, which: usize| &qkv[t][which * D + h * size..][..size];
                    let score = |k: usize| -> f32 { part(t, 0).iter().zip(part(k, 1)).map(|(a, b)| a * b).sum() };
                    let scores: Vec<f32> = (0..T).map(|k| score(k) / (size as f32).sqrt()).collect();
                    let most = scores.iter().copied().fold(f32::MIN, f32::max);
                    let shares: Vec<f32> = scores.iter().map(|s| (s - most).exp()).collect();
                    let sum: f32 = shares.iter().sum();
                    (0..size).map(|i| (0..T).map(|k| shares[k] / sum * part(k, 2)[i]).sum()).collect::<Vec<f32>>()
                };
                (0..HEADS).flat_map(head).collect()
            };
            x = add(&x, &self.linear(&name("attn_output"), &(0..T).map(attended).collect()));
            let up = self.linear(&name("ffn_up"), &self.norm(&name("ffn_norm"), &x));
            let up = up.into_iter().map(|row| row.into_iter().map(|v| v.max(0.0)).collect()).collect();
            x = add(&x, &self.linear(&name("ffn_down"), &up));
        }
        // a GELU, whose error function is a sum over small steps
        let gelu = |v: f32| {
            let steps = 400;
            let step = f64::from(v) / f64::from(steps);
            let density = |i: i32| (-0.5 * ((f64::from(i) + 0.5) * step).powi(2)).exp();
            let below = 0.5 + (0..steps).map(density).sum::<f64>() * step / (2.0 * std::f64::consts::PI).sqrt();
            (f64::from(v) * below) as f32
        };
        let inner = self.linear("cls", &self.norm("cls.norm", &x));
        let inner = inner.into_iter().map(|row| row.into_iter().map(gelu).collect()).collect();
        self.linear("cls.output", &inner).concat()
    }
}

#[test]
fn scores() {
    let (mut rng, mut file, mut cpu) = (Rng::new(4), Writer::default(), Cpu(HashMap::new()));
    let mut some = |n: usize, mean: f32, spread: f32| -> Vec<f32> {
        (0..n).map(|_| mean + spread * (2.0 * rng.uniform() as f32 - 1.0)).collect()
    };
    let mut tensor = |name: String, dims: &[usize], mean: f32| {
        // sums that stay about as large as what goes in
        let spread = if dims.len() > 1 { 1.7 / (dims[0] as f32).sqrt() } else { 0.3 };
        let values = some(dims.iter().product(), mean, spread);
        file.tensor(&name, dims, codecs::F32, values.iter().flat_map(|v| v.to_le_bytes()).collect());
        cpu.0.insert(name, values);
    };
    let blocks = [4, 5].map(|l| format!("blk.{l}."));
    let norms = blocks.iter().flat_map(|b| [format!("{b}attn_norm"), format!("{b}ffn_norm")]);
    for name in norms.chain(["cls.norm".into()]) {
        tensor(format!("{name}.weight"), &[D], 1.0);
        tensor(format!("{name}.bias"), &[D], 0.0);
    }
    let of_block = [("attn_qkv", D, 3 * D), ("attn_output", D, D), ("ffn_up", D, HIDDEN), ("ffn_down", HIDDEN, D)];
    let matrices = blocks.iter().flat_map(|b| of_block.map(|(name, k, n)| (format!("{b}{name}"), k, n)));
    for (name, k, n) in matrices.chain([("cls".into(), D, D), ("cls.output".into(), D, 1)]) {
        tensor(format!("{name}.weight"), &[k, n], 0.0);
        tensor(format!("{name}.bias"), &[n], 0.0);
    }
    tensor("token_types.weight".into(), &[D, 3], 0.0);
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("scorer.gguf");
    file.write(&path).unwrap();
    let x: Rows = (0..T).map(|_| some(D, 0.0, 1.0)).collect();

    let gpu = Gpu::new(0, kernels(), Limits::default()).unwrap();
    let shape =
        ScorerShape { blocks: (4, 6), width: D, heads: HEADS, hidden: HIDDEN, kinds: 3, epsilon: 1e-5 };
    let scorer = Scorer::load(&gpu, &Gguf::open(&path).unwrap(), shape).unwrap();
    let rows = gpu.upload(&x.concat()).unwrap();
    let places = [0, 7, 64, T - 1];
    for kind in 0..3 {
        let got = scorer.scores(&gpu, rows.ptr, T, kind, &places).unwrap();
        let all = cpu.scores(&x, kind);
        for (at, got) in places.into_iter().zip(got) {
            assert!((got - all[at]).abs() < 0.01, "kind {kind}, row {at}: {got} and {}", all[at]);
        }
    }
    assert!(scorer.scores(&gpu, rows.ptr, T, 3, &places).is_err());
    assert!(scorer.scores(&gpu, rows.ptr, T, 0, &[T]).is_err());
}
