//! The sound encoders against plain CPU code, on small models with random weights.

use std::path::PathBuf;
use std::sync::Arc;

use monopoly_core::Gguf;
use monopoly_core::codecs::dequant_row;
use monopoly_core::sampling::Rng;
use monopoly_cuda::{Gpu, Limits};
use monopoly_runtime::{Cut, Placed, Prepared, Sound};
use monopoly_vision::{Home, Placeholders, Senses, tiny};

/// Values of an embedding of the text model, and of a row in the blocks.
const WIDTH: usize = 96;
const D: usize = 64;
const HEAD: usize = D / 2;

/// Rows of values, all of the same length.
type Rows = Vec<Vec<f32>>;

struct Cpu {
    file: Gguf,
    name: &'static str,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// With an error of less than 1.5e-7.
fn gelu(x: f32) -> f32 {
    let z = f64::from(x.abs()) / 2f64.sqrt();
    let t = 1.0 / (1.0 + 0.5 * z);
    let terms = [
        0.17087277, -0.82215223, 1.48851587, -1.13520398, 0.27886807, -0.18628806, 0.09678418, 0.37409196, 1.00002368,
    ];
    let sum = terms.iter().fold(0.0, |sum, term| sum * t + term);
    let erfc = t * (-z * z - 1.26551223 + t * sum).exp();
    let erf = if x > 0.0 { 1.0 - erfc } else { erfc - 1.0 };
    (0.5 * f64::from(x) * (1.0 + erf)) as f32
}

impl Cpu {
    fn has(&self, name: &str) -> bool {
        self.file.tensor(name).is_some()
    }

    fn values(&self, name: &str) -> Vec<f32> {
        let t = self.file.require(name).unwrap();
        dequant_row(t.ty.id(), self.file.data(t), t.n_elements() as usize)
    }

    fn or(&self, name: &str, n: usize, value: f32) -> Vec<f32> {
        if self.has(name) { self.values(name) } else { vec![value; n] }
    }

    fn linear(&self, name: &str, x: &Rows) -> Rows {
        let limit = |of: &str, x: &Rows| -> Rows {
            let [low, high] = ["min", "max"].map(|end| self.or(&format!("{name}.{of}_{end}"), 1, 0.0)[0]);
            let limited = self.has(&format!("{name}.{of}_min"));
            x.iter().map(|x| x.iter().map(|v| if limited { v.clamp(low, high) } else { *v }).collect()).collect()
        };
        let (w, k) = (self.values(&format!("{name}.weight")), x[0].len());
        let bias = self.or(&format!("{name}.bias"), w.len() / k, 0.0);
        let row = |x: &Vec<f32>| w.chunks(k).zip(&bias).map(|(w, b)| dot(w, x) + b).collect();
        limit("output", &limit("input", x).iter().map(row).collect())
    }

    fn norm(&self, name: &str, x: &Rows, rms: bool, epsilon: f32) -> Rows {
        let n = x[0].len();
        let (w, bias) = (self.or(&format!("{name}.weight"), n, 1.0), self.or(&format!("{name}.bias"), n, 0.0));
        let row = |x: &Vec<f32>| {
            let mean = if rms { 0.0 } else { x.iter().sum::<f32>() / n as f32 };
            let deviation = (x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n as f32 + epsilon).sqrt();
            (0..n).map(|i| (x[i] - mean) / deviation * w[i] + bias[i]).collect()
        };
        x.iter().map(row).collect()
    }

    fn usual(&self, name: &str, x: &Rows) -> Rows {
        let conformer = ["lfm2a", "d1omni_a"].contains(&self.name);
        self.norm(name, x, !conformer, if self.name == "gemma4a" { 1e-6 } else { 1e-5 })
    }

    /// A convolution in steps of two over [moments][frequencies][channels], with zeros around.
    fn convolution(&self, name: &str, x: &[Rows]) -> Vec<Rows> {
        let w = self.values(&format!("{name}.weight"));
        let bias = self.or(&format!("{name}.bias"), 32, 0.0);
        let (inputs, turned) = (w.len() / 9 / 32, self.name == "lfm3a");
        let one = |t: usize, f: usize, c: usize| {
            let mut sum = bias[c];
            for (i, k, l) in (0..inputs).flat_map(|i| (0..9).map(move |at| (i, at / 3, at % 3))) {
                let row = (2 * t + k).checked_sub(1).and_then(|t| x.get(t));
                let at = (2 * f + l).checked_sub(1);
                let Some(value) = row.zip(at).and_then(|(row, at)| row.get(at)) else { continue };
                let from = if inputs == 1 && value.len() > 1 { c } else { i };
                sum += value[from] * w[(c * inputs + i) * 9 + if turned { l * 3 + k } else { k * 3 + l }];
            }
            sum
        };
        let (moments, frequencies) = (x.len().div_ceil(2), x[0].len().div_ceil(2));
        let row = |t: usize| (0..frequencies).map(|f| (0..32).map(|c| one(t, f, c)).collect()).collect();
        (0..moments).map(row).collect()
    }

    fn enter(&self, sound: &Prepared) -> Rows {
        let mut x: Vec<Rows> =
            sound.pixels.chunks(sound.height).map(|row| row.iter().map(|&v| vec![v]).collect()).collect();
        let act = |x: Rows| -> Rows {
            let one = |v: f32| if self.name == "lfm3a" { silu(v) } else { v.max(0.0) };
            x.into_iter().map(|x| x.into_iter().map(one).collect()).collect()
        };
        if self.name == "gemma4a" {
            for i in 0..2 {
                x = self.convolution(&format!("a.conv1d.{i}"), &x);
                x = x.iter().map(|x| act(self.norm(&format!("a.conv1d.{i}.norm"), x, false, 1e-6))).collect();
            }
            return self.linear("a.input_projection", &x.iter().map(|x| x.concat()).collect());
        }
        x = self.convolution("a.conv1d.0", &x).into_iter().map(act).collect();
        for i in [2, 5] {
            x = self.convolution(&format!("a.conv1d.{i}"), &x);
            x = x.iter().map(|x| act(self.linear(&format!("a.conv1d.{}", i + 1), x))).collect();
        }
        let flat = |x: &Rows| (0..32).flat_map(|c| x.iter().map(move |x| x[c])).collect();
        self.linear("a.pre_encode.out", &x.iter().map(flat).collect())
    }

    fn attention(&self, l: usize, x: &Rows) -> Rows {
        let name = |s: &str| format!("a.blk.{l}.{s}");
        let [mut q, mut k, v] = ["attn_q", "attn_k", "attn_v"].map(|s| self.linear(&name(s), x));
        let (gemma, lfm) = (self.name == "gemma4a", self.name == "lfm3a");
        let n = x.len();
        if lfm {
            for (x, of) in [(&mut q, "attn_q_norm"), (&mut k, "attn_k_norm")] {
                for (t, x) in x.iter_mut().enumerate() {
                    let heads: Rows = x.chunks(HEAD).map(<[f32]>::to_vec).collect();
                    let mut heads = self.norm(&name(of), &heads, true, 1e-5);
                    for head in &mut heads {
                        for i in 0..HEAD / 2 {
                            let angle = t as f32 * 1e6f32.powf(-2.0 * i as f32 / HEAD as f32);
                            let (sin, cos) = angle.sin_cos();
                            let (a, b) = (head[i], head[i + HEAD / 2]);
                            (head[i], head[i + HEAD / 2]) = (a * cos - b * sin, a * sin + b * cos);
                        }
                    }
                    *x = heads.concat();
                }
            }
        }
        let wave = |distance: i32| -> Vec<f32> {
            let at = |i: usize| {
                let (pair, second) = if gemma { (i % (D / 2), i >= D / 2) } else { (i / 2, i % 2 == 1) };
                let last = if gemma { D as f32 / 2.0 - 1.0 } else { D as f32 / 2.0 };
                let angle = distance as f32 * 10000f32.powf(-(pair as f32) / last);
                if second { angle.cos() } else { angle.sin() }
            };
            (0..D).map(at).collect()
        };
        let distances: Rows = (0..2 * n as i32).map(|i| wave(i - n as i32)).collect();
        let keys = match (gemma, lfm) {
            (true, _) => self.linear(&name("attn_k_rel"), &distances),
            (_, true) => vec![vec![0.0; D]; 2 * n],
            _ => self.linear(&name("linear_pos"), &distances),
        };
        let window = if gemma { 12 } else if lfm { 5 } else { usize::MAX };
        let factors = self.or(&name("per_dim_scale.weight"), HEAD, 1.0);
        let [of_keys, of_distances] = ["pos_bias_u", "pos_bias_v"].map(|s| self.or(&name(s), D, 0.0));
        let kv = k[0].len() / HEAD;
        let one = |t: usize, h: usize| -> Vec<f32> {
            let part = |x: &[f32], h: usize| x[h * HEAD..][..HEAD].to_vec();
            let (q, last) = (part(&q[t], h), if window == usize::MAX { n } else { t + 1 });
            let q: Vec<f32> = q.iter().zip(&factors).map(|(q, f)| q * f).collect();
            let first = (t + 1).saturating_sub(window);
            let score = |j: usize| {
                let (key, pos) = (part(&k[j], h % kv), part(&keys[t + n - j], h));
                let scale = if gemma { (1.0 + 1f32.exp()).ln() / 2f32.ln() } else { 1.0 };
                let sum = dot(&q, &key) * scale + dot(&part(&of_keys, h), &key) + dot(&q, &pos)
                    + dot(&part(&of_distances, h), &pos);
                let score = sum / (HEAD as f32).sqrt();
                if gemma { 50.0 * (score / 2f32.ln() / 50.0).tanh() } else { score }
            };
            let scores: Vec<f32> = (first..last).map(|j| score(j).exp()).collect();
            let all: f32 = scores.iter().sum();
            let of = |i: usize| (first..last).map(|j| scores[j - first] / all * v[j][h % kv * HEAD + i]).sum();
            (0..HEAD).map(of).collect()
        };
        self.linear(&name("attn_out"), &(0..n).map(|t| [one(t, 0), one(t, 1)].concat()).collect())
    }

    /// The convolution over the time.
    fn shift(&self, l: usize, x: &Rows) -> Rows {
        let name = |s: &str| format!("a.blk.{l}.{s}");
        let (x, w) = (self.linear(&name("conv_pw1"), x), self.values(&name("conv_dw.weight")));
        let bias = self.or(&name("conv_dw.bias"), D, 0.0);
        let (reach, lfm) = (w.len() / D, self.name == "lfm3a");
        let left = if ["lfm2a", "d1omni_a"].contains(&self.name) { reach / 2 } else { reach - 1 };
        let gated = |x: &[f32], i: usize| if lfm { x[i] * x[2 * D + i] } else { x[i] / (1.0 + (-x[D + i]).exp()) };
        let one = |t: usize, i: usize| {
            let at = |k: usize| (t + k).checked_sub(left).and_then(|t| x.get(t));
            let sum: f32 = (0..reach).filter_map(|k| at(k).map(|x| w[i * reach + k] * gated(x, i))).sum();
            if lfm { sum * x[t][D + i] } else { sum + bias[i] }
        };
        let mut y: Rows = (0..x.len()).map(|t| (0..D).map(|i| one(t, i)).collect()).collect();
        if self.name == "gemma4a" {
            y = self.usual(&name("norm_conv"), &y);
        } else if !lfm {
            let (w, b) = (self.values(&name("conv_norm.weight")), self.values(&name("conv_norm.bias")));
            y.iter_mut().for_each(|y| y.iter_mut().enumerate().for_each(|(i, v)| *v = *v * w[i] + b[i]));
        }
        if !lfm {
            y.iter_mut().flatten().for_each(|v| *v = silu(*v));
        }
        self.linear(&name("conv_pw2"), &y)
    }

    fn mlp(&self, l: usize, end: &str, x: &Rows) -> Rows {
        let name = |s: &str| format!("a.blk.{l}.{s}{end}");
        if self.name == "lfm3a" {
            let y = self.usual(&name("ln2"), x);
            let [gate, mut up] = ["ffn_gate", "ffn_up"].map(|s| self.linear(&name(s), &y));
            up.iter_mut().flatten().zip(gate.iter().flatten()).for_each(|(v, gate)| *v *= silu(*gate));
            return self.linear(&name("ffn_down"), &up);
        }
        let mut y = self.linear(&name("ffn_up"), &self.usual(&name("ffn_norm"), x));
        y.iter_mut().flatten().for_each(|v| *v = silu(*v));
        let mut y = self.linear(&name("ffn_down"), &y);
        if self.name == "gemma4a" {
            y = self.usual(&name("ffn_post_norm"), &y);
        }
        y.iter_mut().flatten().for_each(|v| *v *= 0.5);
        y
    }

    fn encode(&self, sound: &Prepared) -> Vec<f32> {
        if self.name == "gemma4ua" {
            let x: Rows = sound.pixels.chunks(640).map(<[f32]>::to_vec).collect();
            return self.linear("mm.a.input_projection", &self.norm("none", &x, true, 1e-6)).concat();
        }
        let add = |x: &mut Rows, y: Rows| x.iter_mut().flatten().zip(y.concat()).for_each(|(x, y)| *x += y);
        let mut x = self.enter(sound);
        let lfm = self.name == "lfm3a";
        for l in 0..2 {
            let name = |s: &str| format!("a.blk.{l}.{s}");
            if !lfm {
                let y = self.mlp(l, "", &x);
                add(&mut x, y);
            }
            if self.has(&name("attn_q.weight")) {
                let before = if self.name == "gemma4a" { "attn_pre_norm" } else { "ln1" };
                let mut y = self.attention(l, &self.usual(&name(before), &x));
                if self.name == "gemma4a" {
                    y = self.usual(&name("attn_post_norm"), &y);
                }
                add(&mut x, y);
            }
            if self.has(&name("conv_dw.weight")) {
                let before = if lfm { "ln1" } else if self.name == "gemma4a" { "conv_norm" } else { "norm_conv" };
                let y = self.shift(l, &self.usual(&name(before), &x));
                add(&mut x, y);
            }
            let y = self.mlp(l, if lfm { "" } else { "_1" }, &x);
            add(&mut x, y);
            if !lfm {
                x = self.usual(&name("ln2"), &x);
            }
        }
        if self.name == "gemma4a" {
            let x = self.norm("none", &self.linear("a.pre_encode.out", &x), true, 1e-6);
            return self.linear("mm.a.input_projection", &x).concat();
        }
        if lfm {
            x = self.usual("a.post_ln", &x);
        }
        let two = |x: &Rows, [norm, up, down]: [&str; 3]| {
            let mut y = self.linear(up, &self.norm(norm, x, false, 1e-5));
            y.iter_mut().flatten().for_each(|v| *v = gelu(*v));
            self.linear(down, &y)
        };
        let mut x = two(&x, ["mm.a.mlp.0", "mm.a.mlp.1", "mm.a.mlp.3"]);
        if self.name == "d1omni_a" {
            let y = two(&x, ["mm.a.mlp.4", "mm.a.mlp.5", "mm.a.mlp.6"]);
            add(&mut x, y);
        }
        x.concat()
    }
}

fn check(name: &'static str, home: Home, seconds: &[f32]) {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("small-{name}-{home:?}.gguf"));
    tiny::write_hearing(&path, name, WIDTH).unwrap();
    let gpu = Gpu::new(0, monopoly_vision::kernels(), Limits::default()).unwrap();
    let tokens = Placeholders { image: Some(1), sound: Some(2), speech: None };
    let senses = Senses::load(&gpu, &path, tokens, WIDTH, home).unwrap();
    let reader = senses.readers().sounds.unwrap();
    assert!(senses.vision.is_none() && reader.placeholder() == 2);
    let cpu = Cpu { file: Gguf::open(&path).unwrap(), name };
    for &seconds in seconds {
        let mut rng = Rng::new(7);
        let n = (seconds * Sound::RATE as f32) as usize;
        let noise = (0..n).map(|i| (0.4 * (i as f64 * 0.05).sin() + 0.3 * (rng.uniform() - 0.5)) as f32).collect();
        for part in reader.parts(&Sound { samples: noise }) {
            let (got, want) = (senses.encode(&gpu, &part).unwrap(), cpu.encode(&part));
            assert_eq!((got.len(), want.len()), (part.tokens() * WIDTH, part.tokens() * WIDTH));
            let largest = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            let off = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / largest;
            assert!(off < 1e-2, "{name}, {seconds} s, {} tokens: off by {off}", part.tokens());
        }
    }
}

#[test]
fn conformers() {
    check("lfm2a", Home::Vram, &[0.02, 0.33, 2.0]);
    check("d1omni_a", Home::Vram, &[0.1, 1.27]);
}

#[test]
fn lfm() {
    // the last one goes through the convolutions in pieces
    check("lfm3a", Home::Vram, &[0.01, 0.4, 12.03]);
}

#[test]
fn gemma() {
    check("gemma4a", Home::Vram, &[0.01, 0.9, 11.0]);
    check("gemma4ua", Home::Vram, &[0.01, 1.0]);
}

#[test]
fn from_ram() {
    check("gemma4a", Home::Ram, &[1.0]);
}

#[test]
fn parts() {
    let gpu = Gpu::new(0, monopoly_vision::kernels(), Limits::default()).unwrap();
    // seconds of a sound, and the tokens of its parts
    for (name, seconds, want) in [
        ("lfm2a", 60, vec![376, 376]),
        ("lfm2a", 64, vec![267, 267, 267]),
        ("d1omni_a", 64, vec![375]),
        ("lfm3a", 64, vec![800]),
        ("gemma4a", 64, vec![750, 750, 100]),
        ("gemma4ua", 64, vec![1600]),
    ] {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("parts-{name}.gguf"));
        tiny::write_hearing(&path, name, WIDTH).unwrap();
        let tokens = Placeholders { image: None, sound: Some(2), speech: None };
        let senses = Senses::load(&gpu, &path, tokens, WIDTH, Home::Vram).unwrap();
        let sound = Sound { samples: vec![0.1; seconds * Sound::RATE] };
        let parts = senses.readers().sounds.unwrap().parts(&sound);
        assert_eq!(parts.iter().map(Prepared::tokens).collect::<Vec<_>>(), want, "{name}");
        assert!(parts.windows(2).all(|two| two[0].hash != two[1].hash));
    }
}

/// Pieces of a sound, as between the frames of a video, have the tokens of the whole.
#[test]
fn pieces() {
    let gpu = Gpu::new(0, monopoly_vision::kernels(), Limits::default()).unwrap();
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("pieces.gguf");
    tiny::write_hearing(&path, "lfm3a", WIDTH).unwrap();
    let tokens = Placeholders { image: None, sound: Some(2), speech: None };
    let senses = Senses::load(&gpu, &path, tokens, WIDTH, Home::Vram).unwrap();
    let samples = (0..2 * Sound::RATE).map(|i| (i as f32 * 0.03).sin()).collect();
    let whole = Arc::new(senses.readers().sounds.unwrap().parts(&Sound { samples }).remove(0));
    let want = senses.encode(&gpu, &whole).unwrap();
    let piece = |(first, columns)| {
        let cut = Some(Cut { whole: whole.clone(), first });
        let image = Prepared { columns, rows: 1, sound: true, cut, ..Prepared::default() };
        Placed { first: 3 * first, image: Arc::new(image) }
    };
    let placed: Vec<Placed> = [(0, 10), (10, 1), (11, whole.columns - 11)].map(piece).to_vec();
    let rows = senses.encode_new(&gpu, &placed, 0).unwrap();
    assert!(rows.iter().map(|rows| (rows.first, rows.sound)).eq([(0, true), (30, true), (33, true)]));
    assert!(rows.iter().flat_map(|rows| &rows.values).eq(&want));
    assert_eq!(senses.encode(&gpu, &placed[1].image).unwrap(), want[10 * WIDTH..][..WIDTH]);
}
