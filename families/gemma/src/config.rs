//! Model hyperparameters from the GGUF metadata (`gemma4.*`), checked against what the kernels can run.

use anyhow::{Context, Result, ensure};
use monopoly_core::{Header, Value};
use monopoly_cuda::attention::Heads;
use monopoly_cuda::kv::{KvFormat, KvFormats};
use monopoly_engine::{Gating, Memory, Mixture, Rope, Shape, Soften};

/// `general.architecture` of the models.
pub const ARCHITECTURE: &str = "gemma4";
/// What the pairs of values turn slower by in the layers that attend to everything: most do not turn at all.
const FACTORS: &str = "rope_freqs.weight";

/// What differs from layer to layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layer {
    /// Its attention is over the last so many positions, 0 for all.
    pub window: usize,
    /// The layer whose keys and values it reads: often itself.
    pub source: usize,
    pub kv: usize,
    pub n_ff: usize,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub n_embd: usize,
    pub n_vocab: usize,
    pub layers: Vec<Layer>,
    pub experts: Option<Mixture>,
    pub rms_eps: f32,
    pub context_length: usize,
    /// Values that each layer reads about a token besides the sums; 0 for none.
    pub per_layer: usize,
    /// Of the layers without a window, and of those with one; with one KV head.
    heads: [Heads; 2],
    ropes: Vec<Rope>,
    cap: Option<f32>,
}

/// Numbers of an architecture whose keys are Gemma's.
pub(crate) struct Numbers<'a> {
    pub file: &'a Header,
    pub arch: &'a str,
    /// Layers.
    pub count: usize,
}

impl Numbers<'_> {
    pub fn key(&self, s: &str) -> String {
        format!("{}.{s}", self.arch)
    }

    pub fn int(&self, s: &str) -> Result<usize> {
        self.file.u64(&self.key(s)).map(|v| v as usize)
    }

    pub fn float(&self, s: &str) -> Result<f32> {
        self.file.f64(&self.key(s)).map(|v| v as f32)
    }

    /// A number for each layer, or one for all.
    pub fn each(&self, s: &str) -> Result<Vec<usize>> {
        let Some(Value::Arr(all)) = self.file.get(&self.key(s)) else { return Ok(vec![self.int(s)?; self.count]) };
        let all: Option<Vec<usize>> = all.iter().map(|v| v.as_u64().map(|v| v as usize)).collect();
        let all = all.filter(|all| all.len() >= self.count);
        all.with_context(|| format!("{s} is not a number for each of {} layers", self.count))
    }

    /// The window of each layer, 0 for none.
    pub fn windows(&self) -> Result<Vec<usize>> {
        let (window, list) = (self.int("attention.sliding_window")?, "attention.sliding_window_pattern");
        ensure!((1..=1 << 24).contains(&window), "a window of {window} tokens");
        let list = self.file.arr(&self.key(list))?;
        ensure!(list.len() >= self.count, "{} windows for {} layers", list.len(), self.count);
        let of = |v: &Value| if matches!(v, Value::Bool(true)) || v.as_u64() == Some(1) { window } else { 0 };
        Ok(list[..self.count].iter().map(of).collect())
    }

    /// The heads without a window, and those with one, with one KV head.
    pub fn heads(&self) -> Result<[Heads; 2]> {
        let (queries, eps) = (self.int("attention.head_count")?, self.float("attention.layer_norm_rms_epsilon")?);
        ensure!((1..=256).contains(&queries), "{queries} heads");
        let of = |end: &str| {
            let sizes = ["key", "value"].map(|s| self.int(&format!("attention.{s}_length{end}")));
            let [size, values] = sizes;
            let (size, values) = (size?, values?);
            ensure!(size == values, "keys of {size} and values of {values}");
            let n_rot = self.int(&format!("rope.dimension_count{end}")).unwrap_or(size);
            Ok(Heads { scale: 1.0, ..Heads::new(queries, 1, size, n_rot, eps) })
        };
        Ok([of("")?, of("_swa")?])
    }

    /// The rope of the layers without a window, and of those with one.
    pub fn ropes(&self, heads: &[Heads; 2], factors: Option<&'static str>) -> Result<[Rope; 2]> {
        let base = self.float("rope.freq_base")?;
        let windowed = self.float("rope.freq_base_swa").unwrap_or(base);
        ensure!(base > 0.0 && windowed > 0.0, "a rope base that is not positive");
        let of = |base, h: Heads, factors| Rope { base, n_rot: h.n_rot, sections: [0; 4], neighbours: false, factors };
        Ok([of(base, heads[0], factors), of(windowed, heads[1], None)])
    }
}

impl monopoly_engine::Config for Config {
    fn from_gguf(g: &Header) -> Result<Self> {
        let arch = g.arch()?;
        ensure!(arch == ARCHITECTURE, "a `{arch}` model is not a Gemma 4 model");
        let count = g.u64(&format!("{arch}.block_count"))? as usize;
        ensure!((1..=1024).contains(&count), "{count} layers");
        let n = Numbers { file: g, arch, count };
        let own = count.checked_sub(n.int("attention.shared_kv_layers").unwrap_or(0));
        let own = own.context("more layers without keys and values than layers")?;
        let (windows, kv, n_ff) = (n.windows()?, n.each("attention.head_count_kv")?, n.each("feed_forward_length")?);
        let layer = |l: usize| {
            // the last layer of its kind that has some
            let like = |&other: &usize| windows[other] == windows[l];
            let source = if l < own { Some(l) } else { (0..own).rev().find(like) };
            let source = source.with_context(|| format!("no layer has keys and values for layer {l}"))?;
            Ok(Layer { window: windows[l], source, kv: kv[source], n_ff: n_ff[l] })
        };
        let heads = n.heads()?;
        let c = Self {
            n_embd: n.int("embedding_length")?,
            n_vocab: g.tensor("token_embd.weight").context("there is no token_embd.weight")?.n_rows(),
            layers: (0..count).map(layer).collect::<Result<_>>()?,
            experts: Mixture::from_gguf(g)?.map(|of| Mixture { gating: Gating::Gelu, ..of }),
            rms_eps: n.float("attention.layer_norm_rms_epsilon")?,
            context_length: n.int("context_length")?,
            per_layer: n.int("embedding_length_per_layer_input").unwrap_or(0),
            ropes: n.ropes(&heads, g.tensor(FACTORS).map(|_| FACTORS))?.to_vec(),
            heads,
            cap: n.float("final_logit_softcapping").ok().filter(|&cap| cap != 0.0),
        };
        c.check().context("the model's hyperparameters are outside what the kernels can run")?;
        Ok(c)
    }

    fn shape(&self, kv: KvFormats) -> Shape {
        let layer = |(l, layer): (usize, &Layer)| {
            let rows = |f: KvFormat| layer.kv * f.row_bytes(self.heads_of(l).size);
            let own = [kv.keys, kv.values].map(|f| Memory::Rows { bytes: rows(f), window: layer.window });
            if layer.source == l { own.to_vec() } else { Vec::new() }
        };
        let inner = self.widest_ff().max(self.experts.map_or(0, |of| of.widest()));
        Shape {
            vocab: self.n_vocab,
            width: self.n_embd,
            context: self.context_length,
            layers: self.layers.iter().enumerate().map(layer).collect(),
            ropes: self.ropes.clone(),
            widest: self.n_embd.max(inner).max(self.widest_heads()),
            parts: (2 * self.widest_ff()).max(self.about()).max(self.widest_heads()),
            drafting: Vec::new(),
        }
    }

    /// That of what the layers read besides the sums, which stays there for the whole pass, and with it in turn: the
    /// product it is made with; the attention's; the feed-forward block's; that and the experts' with room for the
    /// output of the first; or what is between the products of `Model::told`.
    fn scratch(&self, chunks: &dyn Fn(usize) -> usize) -> Vec<Vec<usize>> {
        let mut attention = [0; 7];
        for l in 0..self.layers.len() {
            let h = self.heads_of(l);
            attention.iter_mut().zip(h.scratch(chunks(h.kv))).for_each(|(most, n)| *most = n.max(*most));
        }
        let ff = self.widest_ff();
        let mut lists = vec![vec![self.about()], attention.to_vec(), vec![2 * ff, ff]];
        if let Some(of) = self.experts {
            lists.push([&[2 * ff, ff][..], &of.scratch(self.n_embd), &[self.n_embd]].concat());
        } else {
            lists.push(vec![self.per_layer; 2]);
        }
        lists.into_iter().map(|list| [vec![self.about()], list].concat()).collect()
    }
}

impl Config {
    /// The kernels trust the sizes they get, so everything that sizes a buffer is checked here.
    fn check(&self) -> Result<()> {
        let c = self;
        ensure!((1..=1 << 24).contains(&c.n_vocab), "vocabulary size {}", c.n_vocab);
        let sizes = c.layers.iter().map(|layer| ("feed-forward", layer.n_ff)).chain([("embedding", c.n_embd)]);
        for (name, n) in sizes {
            // what the kernels for batches need; 26B has 2112
            ensure!(n > 0 && n % 64 == 0 && n <= 1 << 16, "{name} size {n} (a multiple of 64, up to 65536)");
        }
        ensure!(c.per_layer % 32 == 0 && c.per_layer <= 1024, "{} values for each layer", c.per_layer);
        ensure!(c.per_layer == 0 || c.experts.is_none(), "experts and embeddings for each layer");
        (0..c.layers.len()).try_for_each(|l| c.heads_of(l).check())?;
        ensure!(c.rms_eps.is_finite() && c.rms_eps >= 0.0, "epsilon {}", c.rms_eps);
        ensure!(c.context_length > 0, "a context of 0 tokens");
        Ok(())
    }

    /// The heads of the attention of layer `l`.
    pub fn heads_of(&self, l: usize) -> Heads {
        let Layer { window, kv, .. } = self.layers[l];
        Heads { kv, ..self.heads[(window > 0) as usize] }
    }

    fn widest_heads(&self) -> usize {
        self.heads.iter().map(Heads::values).max().expect("there are two")
    }

    fn widest_ff(&self) -> usize {
        self.layers.iter().map(|layer| layer.n_ff).max().unwrap_or(0)
    }

    /// Values that all layers together read about a token besides the sums.
    pub fn about(&self) -> usize {
        self.per_layer * self.layers.len()
    }

    /// The last layer that remembers keys and values, among those with or without a window.
    pub fn last_like(&self, windowed: bool) -> Option<usize> {
        let like = |&l: &usize| self.layers[l].source == l && (self.layers[l].window > 0) == windowed;
        (0..self.layers.len()).rev().find(like)
    }

    pub fn soften(&self) -> Option<Soften> {
        self.cap.map(|cap| Soften { scale: 1.0, cap })
    }
}
