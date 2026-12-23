//! The voices against plain CPU code, with random weights.

use std::path::PathBuf;

use monopoly_core::Gguf;
use monopoly_core::codecs::dequant_row;
use monopoly_core::sampling::Rng;
use monopoly_cuda::{Gpu, Limits};
use monopoly_runtime::{Prepared, Tone};
use monopoly_vision::{Home, Mouth, Placeholders, Senses, Speaking, tiny};

/// Values of a row of the text model, and of a head.
const WIDTH: usize = 384;
const HEAD: usize = 32;
const CODES: usize = tiny::VOICE.0;
const CODEBOOKS: usize = tiny::VOICE.1;
const END: usize = CODES - 1;
/// Values of a window of sound, how many come before the next one, and windows of a frame.
const WINDOW: usize = 1280;
const HOP: usize = 320;
const STEPS: usize = 6;

type Rows = Vec<Vec<f32>>;

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn add(x: &mut Rows, y: &Rows) {
    x.iter_mut().flatten().zip(y.iter().flatten()).for_each(|(x, y)| *x += y);
}

/// The names of the tensors of layers.
struct Names {
    before: &'static str,
    norms: [&'static str; 2],
    after: [&'static str; 2],
    feed_forward: [&'static str; 3],
    /// Queries, keys, values and gates.
    products: &'static [&'static str],
    out: &'static str,
    of_heads: [&'static str; 2],
    conv: [&'static str; 3],
    /// The values that turn together are neighbours.
    neighbours: bool,
}

const LFM3: Names = Names {
    before: "a.gen.code.blk",
    norms: ["ln1", "ln2"],
    after: ["attn_post_norm", "ffn_post_norm"],
    feed_forward: ["ffn_gate", "ffn_up", "ffn_down"],
    products: &["attn_q", "attn_k", "attn_v", "attn_gate"],
    out: "attn_out",
    of_heads: ["attn_q_norm", "attn_k_norm"],
    conv: ["conv_pw1", "conv_dw", "conv_pw2"],
    neighbours: false,
};
const LFM2_CODES: Names = Names {
    before: "depthformer.layers",
    norms: ["operator_norm", "ffn_norm"],
    after: ["none", "none"],
    feed_forward: ["feed_forward.w1", "feed_forward.w3", "feed_forward.w2"],
    products: &["operator.qkv_proj"],
    out: "operator.out_proj",
    of_heads: ["operator.attention.q_layernorm", "operator.attention.k_layernorm"],
    conv: ["none", "none", "none"],
    neighbours: true,
};
const LFM2_WAVES: Names = Names {
    before: "blk",
    norms: ["attn_norm", "ffn_norm"],
    products: &["attn_q", "attn_k", "attn_v"],
    out: "attn_output",
    of_heads: ["attn_q_norm", "attn_k_norm"],
    conv: ["shortconv.in_proj", "shortconv.conv", "shortconv.out_proj"],
    feed_forward: LFM3.feed_forward,
    neighbours: false,
    ..LFM2_CODES
};

/// What a layer keeps of all rows before: keys and values of a head, or what a convolution goes over.
type Kept = Vec<(Vec<f32>, Vec<f32>)>;

struct Cpu {
    files: Vec<Gguf>,
    lfm3: bool,
}

impl Cpu {
    fn find(&self, name: &str) -> Option<Vec<f32>> {
        let (file, t) = self.files.iter().find_map(|file| Some((file, file.tensor(name)?)))?;
        Some(dequant_row(t.ty.id(), file.data(t), t.n_elements() as usize))
    }

    fn values(&self, name: &str) -> Vec<f32> {
        self.find(name).unwrap_or_else(|| panic!("no {name}"))
    }

    fn linear(&self, name: &str, x: &Rows) -> Rows {
        let (w, k) = (self.values(&format!("{name}.weight")), x[0].len());
        let bias = self.find(&format!("{name}.bias")).unwrap_or(vec![0.0; w.len() / k]);
        x.iter().map(|x| w.chunks(k).zip(&bias).map(|(w, b)| dot(w, x) + b).collect()).collect()
    }

    fn scaled(w: &[f32], x: &[f32]) -> Vec<f32> {
        let scale = (dot(x, x) / x.len() as f32 + 1e-5).sqrt();
        x.iter().zip(w).map(|(x, w)| x / scale * w).collect()
    }

    fn norm(&self, name: &str, x: &Rows) -> Rows {
        let w = self.values(&format!("{name}.weight"));
        x.iter().map(|x| Self::scaled(&w, x)).collect()
    }

    /// Take rows through both layers after those that are kept; each sees the `window` last, or all.
    fn layers(&self, names: &Names, before: &str, x: &mut Rows, kept: &mut [Kept; 2], window: Option<usize>) {
        for (l, kept) in kept.iter_mut().enumerate() {
            let name = |s: &str| format!("{before}.{l}.{s}");
            let there = |s: &str| self.find(&format!("{}.weight", name(s))).is_some();
            let after = |s: &str, y: Rows| if there(s) { self.norm(&name(s), &y) } else { y };
            let y = self.norm(&name(names.norms[0]), x);
            let y = if there(names.conv[0]) {
                self.convolution(names.conv.map(name), &y, kept)
            } else {
                self.attention(names, &name, &y, kept, window)
            };
            add(x, &after(names.after[0], y));
            let y = self.norm(&name(names.norms[1]), x);
            let [gate, up, down] = names.feed_forward.map(name);
            let (gate, mut y) = (self.linear(&gate, &y), self.linear(&up, &y));
            y.iter_mut().flatten().zip(gate.iter().flatten()).for_each(|(y, g)| *y *= g / (1.0 + (-g).exp()));
            add(x, &after(names.after[1], self.linear(&down, &y)));
        }
    }

    fn convolution(&self, [first, over, last]: [String; 3], x: &Rows, kept: &mut Kept) -> Rows {
        let (abc, w, d) = (self.linear(&first, x), self.values(&format!("{over}.weight")), x[0].len());
        let k = w.len() / d;
        let row = |abc: &Vec<f32>| -> Vec<f32> {
            kept.push(((0..d).map(|i| abc[i] * abc[2 * d + i]).collect(), vec![]));
            let from = |j: usize| (kept.len() + j).checked_sub(k).map(|at| &kept[at].0);
            let sum = |i: usize| (0..k).filter_map(|j| Some(w[i * k + j] * from(j)?[i])).sum::<f32>();
            (0..d).map(|i| abc[d + i] * sum(i)).collect()
        };
        self.linear(&last, &abc.iter().map(row).collect())
    }

    fn attention(
        &self,
        names: &Names,
        name: &dyn Fn(&str) -> String,
        x: &Rows,
        kept: &mut Kept,
        window: Option<usize>,
    ) -> Rows {
        let (d, first) = (x[0].len(), kept.len());
        let products: Vec<Rows> = names.products.iter().map(|s| self.linear(&name(s), x)).collect();
        let products: Rows = (0..x.len()).map(|t| products.iter().flat_map(|p| p[t].clone()).collect()).collect();
        let [of_q, of_k] = names.of_heads.map(|s| self.values(&format!("{}.weight", name(s))));
        let turned = |w: &[f32], x: &[f32], pos: usize| {
            let mut x = Self::scaled(w, x);
            for i in 0..HEAD / 2 {
                let (sin, cos) = (pos as f32 * 1e6f32.powf(-2.0 * i as f32 / HEAD as f32)).sin_cos();
                let (a, b) = if names.neighbours { (2 * i, 2 * i + 1) } else { (i, i + HEAD / 2) };
                (x[a], x[b]) = (x[a] * cos - x[b] * sin, x[a] * sin + x[b] * cos);
            }
            x
        };
        for (t, row) in products.iter().enumerate() {
            kept.push((turned(&of_k, &row[d..][..HEAD], first + t), row[d + HEAD..][..HEAD].to_vec()));
        }
        let head = |t: usize, h: usize| -> Vec<f32> {
            let (row, pos) = (&products[t], first + t);
            let q = turned(&of_q, &row[h * HEAD..][..HEAD], pos);
            let seen = window.map_or(&kept[..], |n| &kept[(pos + 1).saturating_sub(n)..=pos]);
            let scores: Vec<f32> = seen.iter().map(|(k, _)| (dot(&q, k) / (HEAD as f32).sqrt()).exp()).collect();
            let gate = row.get(d + 2 * HEAD + h).map_or(1.0, |g| 1.0 / (1.0 + (-g).exp()));
            let all = scores.iter().sum::<f32>() / gate;
            (0..HEAD).map(|i| scores.iter().zip(seen).map(|(s, (_, v))| s / all * v[i]).sum()).collect()
        };
        let row = |t: usize| (0..d / HEAD).flat_map(|h| head(t, h)).collect();
        self.linear(&name(names.out), &(0..x.len()).map(row).collect())
    }

    /// The logits of codebook `c`, given the codes that are known.
    fn logits(&self, hidden: &[f32], known: &[Option<usize>], c: usize) -> Vec<f32> {
        let mut kept = <[Kept; 2]>::default();
        let at = |table: &[f32], c: usize, code: usize, d: usize| table[(c * CODES + code) * d..][..d].to_vec();
        if self.lfm3 {
            let mut x = self.linear("a.gen.code.proj_in", &vec![hidden.to_vec()]);
            let d = x[0].len() / CODEBOOKS;
            x = x[0].chunks(d).map(<[f32]>::to_vec).collect();
            let (table, mask) = (self.values("a.gen.code.embd.weight"), self.values("a.gen.code.mask_embd"));
            let own = known.iter().enumerate();
            add(&mut x, &own.map(|(c, code)| code.map_or(mask.clone(), |code| at(&table, c, code, d))).collect());
            self.layers(&LFM3, LFM3.before, &mut x, &mut kept, None);
            let x = Self::scaled(&self.values("a.gen.code.output_norm.weight"), &x[c]);
            let x = Self::scaled(&self.values("a.gen.code.head_norm.weight")[c * d..][..d], &x);
            return table[c * CODES * d..][..CODES * d].chunks(d).map(|w| dot(w, &x)).collect();
        }
        let all = self.linear("depth_linear", &vec![hidden.to_vec()]).remove(0);
        let d = all.len() / CODEBOOKS;
        let mut x: Rows = all.chunks(d).take(c + 1).map(<[f32]>::to_vec).collect();
        for (i, x) in x.iter_mut().enumerate().skip(1) {
            let table = self.values(&format!("depth_embeddings.{}.embedding.weight", i - 1));
            let row = at(&table, 0, known[i - 1].unwrap(), d);
            x.iter_mut().zip(row).for_each(|(x, v)| *x += v);
        }
        // one after the other, each of which sees those before it
        self.layers(&LFM2_CODES, LFM2_CODES.before, &mut x, &mut kept, Some(CODEBOOKS));
        let name = |s: &str| format!("depth_embeddings.{c}.{s}");
        let x = self.norm(&name("embedding_norm"), &vec![x[c].clone()]);
        self.linear(&name("to_logits"), &x).remove(0)
    }

    /// What the decoder reads for a frame.
    fn heard(&self, codes: &[u16]) -> Vec<f32> {
        let codes = codes.iter().map(|&c| usize::from(c)).enumerate();
        if self.lfm3 {
            let levels = self.values("a.gen.wav.quant.first.codebook.weight");
            let x = codes.flat_map(|(_, code)| levels[code * 4..][..4].to_vec()).collect();
            let x = self.linear("a.gen.wav.quant.first.out_proj", &vec![x]);
            return self.linear("a.gen.wav.tfm.in_proj", &x).remove(0);
        }
        let table = self.values("emb.emb.weight");
        let d = table.len() / CODEBOOKS / END;
        // an end that does not count, since it is not the first code, has no sound
        let codes = codes.filter(|(_, code)| *code < END);
        let rows: Rows = codes.map(|(c, code)| table[(c * END + code) * d..][..d].to_vec()).collect();
        (0..d).map(|i| rows.iter().map(|row| row[i]).sum::<f32>() / CODEBOOKS as f32).collect()
    }

    /// The sound of frames after each other.
    fn sound(&self, frames: &[u16]) -> Vec<f32> {
        let mut x: Rows = frames.chunks(CODEBOOKS).flat_map(|codes| vec![self.heard(codes); STEPS]).collect();
        let mut kept = <[Kept; 2]>::default();
        let (names, before) = if self.lfm3 { (&LFM3, "a.gen.wav.tfm.blk") } else { (&LFM2_WAVES, "blk") };
        self.layers(names, before, &mut x, &mut kept, Some(30));
        let lfm3 = ["a.gen.wav.tfm.output_norm", "a.gen.wav.tfm.out_proj"];
        let [norm, out] = if self.lfm3 { lfm3 } else { ["token_embd_norm", "dense_2"] };
        let polar = self.linear(out, &self.norm(norm, &x));
        let turn = std::f64::consts::TAU / WINDOW as f64;
        let turns: Vec<(f32, f32)> =
            (0..WINDOW).map(|i| (i as f64 * turn).sin_cos()).map(|(s, c)| (s as f32, c as f32)).collect();
        let mut sum = vec![(0f32, 0f32); (x.len() - 1) * HOP + WINDOW];
        let bins = WINDOW / 2 + 1;
        for (t, polar) in polar.iter().enumerate() {
            let parts: Vec<(f32, f32)> = (0..bins)
                .map(|k| {
                    let size = polar[k].exp() * if k % (bins - 1) == 0 { 1.0 } else { 2.0 };
                    let (sin, cos) = polar[bins + k].sin_cos();
                    (size * sin, size * cos)
                })
                .collect();
            for i in 0..WINDOW {
                let hann = 0.5 - 0.5 * turns[i].1;
                let wave = parts.iter().enumerate().map(|(k, (a, b))| {
                    let (sin, cos) = turns[k * i % WINDOW];
                    b * cos - a * sin
                });
                let (value, weight) = &mut sum[t * HOP + i];
                *value += wave.sum::<f32>() / WINDOW as f32 * hann;
                *weight += hann * hann;
            }
        }
        let trim = (WINDOW - HOP) / 2;
        sum[trim..sum.len() - trim].iter().map(|(value, weight)| value / weight).collect()
    }
}

fn load(name: &str, test: &str) -> (Gpu, Senses, Cpu) {
    let folder = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("voice-{name}-{test}"));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("small.gguf");
    tiny::write_voice(&path, name, WIDTH).unwrap();
    let gpu = Gpu::new(0, monopoly_vision::kernels(), Limits::default()).unwrap();
    let tokens = Placeholders { image: None, sound: Some(1), speech: Some(2) };
    let senses = Senses::load(&gpu, &path, tokens, WIDTH, Home::Vram).unwrap();
    assert_eq!(senses.readers().speech, Some(2));
    let lfm3 = name == "lfm3a";
    let others = ["vocoder-small.gguf", "tokenizer-small.gguf"].map(|file| folder.join(file));
    let files = [vec![path], if lfm3 { vec![] } else { others.to_vec() }].concat();
    (gpu, senses, Cpu { files: files.iter().map(|f| Gguf::open(f).unwrap()).collect(), lfm3 })
}

fn hidden(n: usize) -> Vec<f32> {
    let mut rng = Rng::new(4);
    (0..n * WIDTH).map(|_| (rng.uniform() * 4.0 - 2.0) as f32).collect()
}

fn check(name: &str) {
    let (gpu, senses, cpu) = load(name, "check");
    let speaking = senses.speaking.as_ref().unwrap();
    let outputs = hidden(40);
    let (codes, samples) = speaking.speak(&gpu, &outputs).unwrap();
    let frames: Vec<&[u16]> = codes.chunks(CODEBOOKS).collect();
    assert_eq!(frames.len(), 40);

    let mut spoken = 0;
    for (t, (outputs, codes)) in outputs.chunks(WIDTH).zip(&frames).enumerate() {
        let ends = usize::from(codes[0]) == END;
        // LFM3 chooses four in each pass, in an order that `speak` takes from the frame
        let (at_once, first) = if cpu.lfm3 { (4, t % CODEBOOKS) } else { (1, 0) };
        let mut known = vec![None; CODEBOOKS];
        let mut end = false;
        for pass in 0..CODEBOOKS / at_once {
            let before = known.clone();
            for c in (0..at_once).map(|i| (first + pass * at_once + i) % CODEBOOKS) {
                let mut logits = cpu.logits(outputs, &before, c);
                if cpu.lfm3 {
                    logits = penalized(logits, &frames[..t], c);
                }
                let best = (0..CODES).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap();
                let code = if ends { best } else { usize::from(codes[c]) };
                assert!(logits[best] - logits[code] < 0.02, "{name}, frame {t}, codebook {c}: {code}, not {best}");
                known[c] = Some(code);
                end |= code == END && (cpu.lfm3 || c == 0);
            }
            if end {
                break;
            }
        }
        assert_eq!(end, ends, "{name}, frame {t}");
        spoken += usize::from(!ends);
    }
    assert!(spoken < 40 && spoken > 20, "{name}: {spoken} frames of 40");

    let mut want = Vec::new();
    for said in frames.split(|codes| usize::from(codes[0]) == END).filter(|said| !said.is_empty()) {
        want.extend(cpu.sound(&said.concat()));
    }
    assert_eq!((samples.len(), want.len()), (spoken * STEPS * HOP, spoken * STEPS * HOP));
    let largest = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let off = samples.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / largest;
    assert!(off < 1e-2, "{name}: the sound is off by {off}");

    // what the model reads
    let table = cpu.values(if cpu.lfm3 { "a.gen.code.out_embd.weight" } else { "audio_embedding.embedding.weight" });
    let two = codes[..2 * CODEBOOKS].to_vec();
    let image = Prepared { columns: 2, rows: 1, sound: true, codes: two.clone(), ..Prepared::default() };
    let got = senses.encode(&gpu, &image).unwrap();
    let rows = two.chunks(CODEBOOKS).flat_map(|codes| {
        let row = |(c, &code): (usize, &u16)| &table[(c * CODES + usize::from(code)) * WIDTH..][..WIDTH];
        let rows: Vec<&[f32]> = codes.iter().enumerate().map(row).collect();
        (0..WIDTH).map(|i| rows.iter().map(|row| row[i]).sum::<f32>()).collect::<Vec<_>>()
    });
    assert_eq!(got.len(), 2 * WIDTH);
    assert!(got.iter().zip(rows).all(|(a, b)| (a - b).abs() < 2e-3));
    let unknown = Prepared { codes: vec![CODES as u16; CODEBOOKS], ..image };
    assert!(senses.encode(&gpu, &unknown).is_err());
}

/// Codes of the last three frames are less likely; `write_voice` says so.
fn penalized(mut logits: Vec<f32>, before: &[&[u16]], c: usize) -> Vec<f32> {
    let said = before.iter().rev().take(3).filter(|codes| usize::from(codes[0]) != END);
    let mut recent: Vec<u16> = said.map(|codes| codes[c]).collect();
    recent.sort();
    recent.dedup();
    for code in recent {
        let l = &mut logits[usize::from(code)];
        *l = if *l > 0.0 { *l / 1.3 } else { *l * 1.3 };
    }
    logits
}

#[test]
fn lfm3() {
    check("lfm3a");
}

#[test]
fn lfm2() {
    check("lfm2a");
}

/// Codes of frames that are all made from the same output.
fn frames(gpu: &Gpu, speaking: &Speaking, mouth: &mut Mouth, tone: Tone, n: usize) -> Vec<Vec<u16>> {
    let row = gpu.upload(&hidden(1)).unwrap();
    speaking.begin(gpu, mouth).unwrap();
    let one = |_| {
        speaking.ask(gpu, mouth, &tone).unwrap();
        speaking.frame(gpu, row.ptr, mouth).unwrap();
        speaking.take(gpu, mouth).unwrap().codes
    };
    (0..n).map(one).collect()
}

/// Codes come up as often as they should.
#[test]
fn drawn() {
    let (gpu, senses, cpu) = load("lfm2a", "drawn");
    let speaking = senses.speaking.as_ref().unwrap();
    let mut mouth = speaking.mouth(&gpu).unwrap();
    let mut draw = |tone, n| frames(&gpu, speaking, &mut mouth, tone, n);
    let tone = Tone { temperature: 0.8, top_k: 0, penalty: 1.0, window: 0, seed: 1 };
    let some = draw(tone, 6);
    assert_eq!(draw(tone, 6), some);
    assert_ne!(draw(Tone { seed: 2, ..tone }, 6), some);
    let best = draw(Tone { temperature: 0.0, ..tone }, 1);
    assert_eq!(draw(Tone { top_k: 1, ..tone }, 1), best);

    let logits = cpu.logits(&hidden(1), &[None; CODEBOOKS], 0);
    let mut order: Vec<usize> = (0..CODES).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    for top_k in [0, 5] {
        const N: usize = 1500;
        let kept = &order[..if top_k == 0 { CODES } else { top_k }];
        let drawn = draw(Tone { top_k: top_k as u32, ..tone }, N);
        let odds = |code: usize| (logits[code] / 0.8).exp();
        let all: f32 = kept.iter().map(|&code| odds(code)).sum();
        for code in 0..CODES {
            let share = drawn.iter().filter(|codes| usize::from(codes[0]) == code).count() as f32 / N as f32;
            let want = if kept.contains(&code) { odds(code) / all } else { 0.0 };
            assert!((share - want).abs() < 0.05, "code {code}, best {top_k}: {share} and not {want}");
        }
    }
}
