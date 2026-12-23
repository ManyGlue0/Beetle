//! Model hyperparameters from the GGUF metadata (`lfm2.*`, `lfm2moe.*`, `lfm3.*`), checked against what the kernels can
//! run.

use anyhow::{Context, Result, ensure};
use monopoly_core::{Header, Value};
use monopoly_cuda::attention::{Heads, Sets};
use monopoly_cuda::kv::KvFormats;
use monopoly_cuda::shortconv::ShortConv;
use monopoly_engine::{Memory, Mixture, Rope, Shape};
use monopoly_vision::ScorerShape;

/// `general.architecture` of the models.
pub const ARCHITECTURES: [&str; 3] = ["lfm2", "lfm2moe", "lfm3"];
/// In LFM3: what the pairs of values turn slower by in the layers that attend to everything.
const FACTORS: &str = "rope_freqs.weight";

/// What takes information from token to token in a layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mixer {
    Conv,
    /// Over the last so many positions, 0 for all.
    Attention { kv: usize, window: usize },
}

#[derive(Debug, Clone)]
pub struct Config {
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_ff: usize,
    /// The experts, and the number of layers before the first that has them.
    pub experts: Option<(Mixture, usize)>,
    pub rms_eps: f32,
    pub context_length: usize,
    pub mixers: Vec<Mixer>,
    /// Of the attention layers, but for the number of KV heads.
    heads: Heads,
    /// Tokens a convolution spans.
    pub conv: usize,
    /// For attention to everything, and with a window where that has another.
    ropes: Vec<Rope>,
    /// Attention to everything is also to what follows.
    both_ways: bool,
    /// Of an LFM2 that reads both ways, whose convolutions do so too. Its last blocks are not layers like the others,
    /// but score the answers.
    pub scorer: Option<ScorerShape>,
}

impl monopoly_engine::Config for Config {
    fn from_gguf(g: &Header) -> Result<Self> {
        let arch = g.arch()?;
        ensure!(ARCHITECTURES.contains(&arch), "a `{arch}` model is not an LFM model");
        let key = |s: &str| format!("{arch}.{s}");
        let int = |s: &str| g.u64(&key(s)).map(|v| v as usize);
        let float = |s: &str| g.f64(&key(s)).map(|v| v as f32);
        let both_ways = matches!(g.get(&key("attention.causal")), Some(Value::Bool(false)));
        let scoring = int("decision.block_count").unwrap_or(0);
        ensure!(!both_ways || (arch == "lfm3") == (scoring == 0), "a model that reads both ways, of an unknown type");

        let (n_embd, blocks) = (int("embedding_length")?, int("block_count")?);
        let queries = int("attention.head_count")?;
        let n_layer = blocks.saturating_sub(scoring);
        ensure!((1..=1024).contains(&n_layer) && queries > 0, "{n_layer} layers with {queries} heads");
        // the scoring blocks have a size of their own
        let widths = match g.arr(&key("feed_forward_length")) {
            Ok(list) => list.iter().filter_map(Value::as_u64).map(|n| n as usize).collect(),
            Err(_) => vec![int("feed_forward_length")?; blocks],
        };
        let same = widths.len() == blocks && widths[..n_layer].iter().all(|n| *n == widths[0]);
        ensure!(same, "layers with feed-forward blocks of different sizes");
        let scorer = (scoring > 0 && both_ways).then(|| -> Result<ScorerShape> {
            Ok(ScorerShape {
                blocks: (n_layer, blocks),
                width: n_embd,
                heads: queries,
                hidden: widths[n_layer],
                kinds: g.tensor("token_types.weight").context("there is no token_types.weight")?.n_rows(),
                epsilon: float("attention.layer_norm_epsilon")?,
            })
        });
        let kv = g.arr(&key("attention.head_count_kv"))?;
        let window = int("attention.sliding_window").unwrap_or(0);
        ensure!(window <= 1 << 24, "a window of {window} tokens");
        // without a list, the window is for all attention
        let windowed = g.arr(&key("attention.sliding_window_pattern")).ok();
        let in_window = |l: usize| match windowed {
            Some(list) => list.get(l).is_some_and(|v| matches!(v, Value::Bool(true)) || v.as_u64() == Some(1)),
            None => true,
        };
        ensure!(kv.len() >= n_layer, "{} numbers of KV heads for {n_layer} layers", kv.len());
        let mixer = |l: usize| match kv[l].as_u64().context("numbers of KV heads")? as usize {
            0 => Ok(Mixer::Conv),
            kv => Ok(Mixer::Attention { kv, window: if in_window(l) { window } else { 0 } }),
        };
        let mixers = (0..n_layer).map(mixer).collect::<Result<Vec<_>>>()?;

        let size = int("attention.key_length").unwrap_or(n_embd / queries);
        let n_rot = int("rope.dimension_count").unwrap_or(size);
        let rms_eps = float("attention.layer_norm_rms_epsilon")?;
        let rope = |base: f32, factors| Rope { base, n_rot, sections: [0; 4], neighbours: false, factors };
        let base = float("rope.freq_base")?;
        let mut ropes = vec![rope(base, g.tensor(FACTORS).map(|_| FACTORS))];
        if arch == "lfm3" {
            ropes.push(rope(float("rope.freq_base_swa").unwrap_or(base), None));
        }
        let c = Self {
            n_embd,
            n_vocab: g.tensor("token_embd.weight").context("there is no token_embd.weight")?.n_rows(),
            n_ff: widths[0],
            experts: Mixture::from_gguf(g)?.map(|of| (of, int("leading_dense_block_count").unwrap_or(0))),
            rms_eps,
            context_length: int("context_length")?,
            mixers,
            heads: Heads::new(queries, queries, size, n_rot, rms_eps),
            conv: int("shortconv.l_cache")?,
            ropes,
            both_ways,
            scorer: scorer.transpose()?,
        };
        c.check().context("the model's hyperparameters are outside what the kernels can run")?;
        Ok(c)
    }

    fn shape(&self, kv: KvFormats) -> Shape {
        let layer = |&mixer: &Mixer| match mixer {
            Mixer::Conv => vec![Memory::Last { bytes: self.n_embd * size_of::<f32>(), reach: self.conv - 1 }],
            Mixer::Attention { kv: heads, window } => {
                let rows = |f: monopoly_cuda::kv::KvFormat| heads * f.row_bytes(self.heads.size);
                [kv.keys, kv.values].map(|f| Memory::Rows { bytes: rows(f), window }).to_vec()
            }
        };
        let experts = self.experts.map_or(0, |(of, _)| of.widest());
        Shape {
            vocab: self.n_vocab,
            width: self.n_embd,
            context: self.context_length,
            layers: self.mixers.iter().map(layer).collect(),
            ropes: self.ropes.clone(),
            widest: self.n_embd.max(self.n_ff).max(self.heads.values()).max(experts),
            parts: (2 * self.n_ff).max(3 * self.n_embd),
            drafting: Vec::new(),
        }
    }

    fn both_ways(&self) -> bool {
        self.both_ways
    }

    fn shared_apart(&self) -> bool {
        self.scorer.is_some()
    }

    /// The convolution's, the attention's, the feed-forward block's, the experts'.
    fn scratch(&self, chunks: &dyn Fn(usize) -> usize) -> Vec<Vec<usize>> {
        let kv = |mixer: &Mixer| if let Mixer::Attention { kv, .. } = *mixer { Some(kv) } else { None };
        let kv = self.mixers.iter().filter_map(kv).max().unwrap_or(1);
        vec![
            ShortConv::scratch(self.n_embd).to_vec(),
            self.heads_of(kv).scratch(chunks(kv)).to_vec(),
            vec![2 * self.n_ff, self.n_ff],
            self.experts.map_or(Vec::new(), |(of, _)| of.scratch(self.n_embd).to_vec()),
        ]
    }
}

impl Config {
    /// The kernels trust the sizes they get, so everything that sizes a buffer is checked here.
    fn check(&self) -> Result<()> {
        let c = self;
        ensure!((1..=1 << 24).contains(&c.n_vocab), "vocabulary size {}", c.n_vocab);
        for (name, n) in [("embedding", c.n_embd), ("feed-forward", c.n_ff)] {
            // what the kernels for batches need
            ensure!(n > 0 && n % 128 == 0 && n <= 1 << 16, "{name} size {n} (a multiple of 128, up to 65536)");
        }
        ensure!((2..=32).contains(&c.conv), "a convolution over {} tokens", c.conv);
        let mut heads: Vec<usize> = Vec::new();
        for mixer in &c.mixers {
            if let Mixer::Attention { kv, .. } = *mixer {
                c.heads_of(kv).check()?;
                if c.both_ways {
                    Sets::check(c.heads_of(kv))?;
                }
                heads.push(kv);
            }
        }
        heads.dedup();
        ensure!(heads.len() <= 1, "layers with {heads:?} KV heads");
        c.scorer.map_or(Ok(()), |scorer| scorer.check())?;
        ensure!(c.scorer.is_none() || c.conv % 2 == 1, "a convolution over {} tokens both ways", c.conv);
        ensure!(c.ropes.iter().all(|r| r.base > 0.0), "a rope base that is not positive");
        ensure!(c.rms_eps.is_finite() && c.rms_eps >= 0.0, "epsilon {}", c.rms_eps);
        ensure!(c.context_length > 0, "a context of 0 tokens");
        Ok(())
    }

    /// Of an attention layer with so many KV heads.
    pub fn heads_of(&self, kv: usize) -> Heads {
        Heads { kv, ..self.heads }
    }

    /// The experts of layer `l`, if it has any.
    pub fn experts_of(&self, l: usize) -> Option<Mixture> {
        self.experts.filter(|&(_, dense)| l >= dense).map(|(of, _)| of)
    }

    /// The number of the rope table of an attention layer.
    pub fn rope_of(&self, window: usize) -> usize {
        if window > 0 { self.ropes.len() - 1 } else { 0 }
    }
}
