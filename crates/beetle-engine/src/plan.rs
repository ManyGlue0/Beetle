//! How a model is loaded with the memory there is.

use std::path::PathBuf;

use anyhow::{Result, ensure};
use beetle_core::{Header, Lora};
use beetle_cuda::kept;
use beetle_cuda::kv::KvFormats;
use beetle_runtime::{Footprint, Free, Place, Plan, SPARE_RAM, Wishes};
use beetle_vision::Needs;

use crate::SHORT;
use crate::load::{adapter_bytes, ram_bytes, room, vram_bytes};
use crate::network::{Config, DrafterShape, Network, Shape};
use crate::offload;
use crate::state::{Rooms, Scratch, State};

const F32: usize = size_of::<f32>();
const PLACES: &[Place] = &[Place::Gpu, Place::Cpu, Place::Disk];
/// Context that is worth more than an image encoder that is always in VRAM. From RAM it takes a moment longer.
const ROOMY: usize = 131_072;
const MIB: usize = 1 << 20;
/// Tokens of a prompt that are processed at once, and when room is short; half as many again if need be.
const CHUNK: usize = 1024;
const SMALL_CHUNK: usize = 512;
/// The same with experts on the disk, if there is room (measured with Mistral 5 Nano: twice as fast for long prompts).
const LONG_CHUNKS: &[usize] = &[4096, 2048];
/// VRAM to leave free: Windows moves memory out to RAM before the last of it is used. The rest is for recorded passes
/// and the allocator's slack.
const RESERVE: usize = if cfg!(windows) { 1000 * MIB } else { 300 * MIB };

#[derive(Clone)]
pub struct Options {
    /// Positions of each stream's context; as many as fit if not given.
    pub context: Option<usize>,
    pub kv: KvFormats,
    /// Sequences that can be written at the same time, up to 8.
    pub streams: usize,
    /// Tokens of a prompt that are processed at once. If not given: 1024, or 512 or 256 if only then everything fits.
    pub chunk: Option<usize>,
    /// Most tokens to draft per pass; 0 leaves the drafter out. If not given: as many as pay, when it fits.
    pub drafts: Option<usize>,
    /// The file of a separate model that drafts.
    pub drafter: Option<PathBuf>,
    /// The file of a LoRA adapter.
    pub lora: Option<PathBuf>,
    /// The file with the image encoder; without it there are no images.
    pub images: Option<PathBuf>,
    /// VRAM to use, in bytes; all that is free if not given.
    pub vram: Option<usize>,
    /// Layers whose feed-forward blocks stay in RAM, for the CPU to compute; as few as needed if not given.
    pub cpu_layers: Option<usize>,
    /// The most RAM for experts, in bytes. If they need more, they stay on the disk, and the ones used most are kept in
    /// VRAM and RAM.
    pub ram: Option<usize>,
    /// VRAM for the experts of layers in RAM that were used lately, in bytes; chosen if not given.
    pub recent: Option<usize>,
    /// Read the experts from the disk even if there is room for them, with so many bytes of VRAM for the ones used
    /// most.
    pub stream: Option<usize>,
    /// Threads that read experts from the disk.
    pub readers: usize,
    /// Keep note, in a file beside the model, of the experts that were used, if they are read from the disk.
    pub learn: bool,
    /// Record the passes that are repeated and replay them. Without, every kernel is launched on its own.
    pub record: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            context: None,
            kv: KvFormats::default(),
            streams: 1,
            chunk: None,
            drafts: None,
            drafter: None,
            lora: None,
            images: None,
            vram: None,
            cpu_layers: None,
            ram: None,
            recent: None,
            stream: None,
            readers: 8,
            learn: false,
            record: true,
        }
    }
}

impl Options {
    /// Most drafts per pass, if the drafter is loaded.
    pub(crate) fn drafts(&self, drafter: Option<&DrafterShape>) -> usize {
        self.drafts.unwrap_or(drafter.map_or(0, |d| d.usual))
    }
}

/// Bytes of the largest layer that is not all in VRAM, if there is one.
pub(crate) fn largest_outside(model: &Header, places: &[Place]) -> Option<usize> {
    let outside = |l: &usize| match places[*l] {
        Place::Gpu => false,
        Place::Cpu => true,
        Place::Disk => offload::has_experts(model, *l),
    };
    (0..places.len()).filter(outside).map(|l| offload::tensors(model, l).iter().map(|t| t.n_bytes as usize).sum()).max()
}

/// What a model takes, or what is wrong with the options.
fn footprint<'a, C: Config>(
    model: &'a Header,
    cfg: &'a C,
    shape: &'a Shape,
    drafter: Option<&'a DrafterShape>,
    options: &Options,
) -> Result<Footprint<'a>> {
    let streams = options.streams;
    ensure!(options.chunk != Some(0), "chunks of 0 tokens");
    ensure!((1..=SHORT).contains(&streams), "{streams} streams (1 to {SHORT} are supported)");
    let (drafts, most) = (options.drafts(drafter), drafter.map_or(0, |d| d.most));
    ensure!(drafts == 0 || most > 0, "this model has no head for drafting");
    ensure!(drafts <= most, "{drafts} drafts per pass (up to {most} are supported)");
    let context = options.context.unwrap_or(1);
    ensure!((1..=shape.context).contains(&context), "the model's context has {} tokens", shape.context);

    let adapter = options.lora.as_ref().map(|path| Lora::open(path, model)).transpose()?;
    let short = SHORT.max(1 + drafts);
    // for each draft; the logits of a short pass, and of each stream's copy
    let changing = State::changing_bytes(shape.layers.iter().flatten());
    let logits = shape.vocab * F32;
    let fixed = (streams + short) * logits + RESERVE;
    let layers = 0..shape.layers.len();
    let dense = !layers.clone().any(|l| offload::has_experts(model, l));
    // where some layers have experts the blocks of the others stay: they are small, and all of one is read every time
    let moves = |l: &usize| dense || offload::has_experts(model, *l);
    let block = |l| if moves(&l) { room(offload::tensors(model, l).into_iter()) } else { 0 };
    let experts: Vec<usize> = layers.map(block).collect();
    let all = vram_bytes(model, shape) - experts.iter().sum::<usize>();
    let rest = move |context: usize, chunk: usize, head| {
        let drafter = drafter.filter(|_| head);
        let memory = drafter.map_or(&[][..], |d| &d.memory);
        let of_drafter = drafter.map_or(0, |d| d.vram + drafts * changing + logits);
        let states = streams * State::bytes(shape, memory, Rooms::new(context, chunk.max(short)));
        let scratch: usize = [1, short, chunk].iter().map(|&cap| Scratch::bytes(cfg, shape, drafter, cap)).sum();
        let adapter = adapter.as_ref().map_or(0, |a| adapter_bytes(a, chunk.max(short)));
        all + adapter + of_drafter + fixed + scratch + states + cfg.by_position() * context
    };
    Ok(Footprint {
        experts,
        rest: Box::new(rest),
        ram: ram_bytes(model),
        chunks: vec![CHUNK, SMALL_CHUNK, SMALL_CHUNK / 2],
        long_chunks: LONG_CHUNKS,
        longest: shape.context,
        places: match options.stream {
            _ if dense => &PLACES[..2],
            None => PLACES,
            Some(_) => &PLACES[2..],
        },
        order: None,
        // a row of dense weights is read once for all tokens of a pass
        keep_head: dense,
        recent: !dense,
        buffer: Box::new(|_, bytes| kept::room(bytes)),
    })
}

/// Most context for a model that reads a prompt at once, if not told otherwise: that takes much more room per token.
const WHOLE: usize = 32_768;

/// How a model is loaded with so much free memory.
pub fn plan<N: Network>(model: &Header, cfg: &N::Config, options: &Options, free: Free) -> Result<Plan> {
    if !cfg.both_ways() {
        return plan_with::<N>(model, cfg, options, free);
    }
    let of = |context: usize| {
        let whole = Options { context: Some(context), chunk: Some(context), ..options.clone() };
        plan_with::<N>(model, cfg, &whole, free)
    };
    let most = options.context.unwrap_or(cfg.shape(options.kv).context.min(WHOLE));
    let mut plan = of(most);
    let mut context = most / 2;
    while plan.is_err() && options.context.is_none() && context >= SMALL_CHUNK {
        plan = of(context);
        context /= 2;
    }
    plan
}

fn plan_with<N: Network>(model: &Header, cfg: &N::Config, options: &Options, free: Free) -> Result<Plan> {
    let shape = cfg.shape(options.kv);
    let drafter = N::drafter_shape(model, cfg, options)?;
    let vram = free.vram.min(options.vram.unwrap_or(usize::MAX));
    let decided = options.drafts.is_some() || drafter.is_none();
    let head = decided.then_some(options.drafts(drafter.as_ref()) > 0);
    let &Options { context, chunk, cpu_layers, ram, recent, .. } = options;
    let wishes = Wishes { context, chunk, head, cpu_layers, ram, recent };
    let footprint = footprint(model, cfg, &shape, drafter.as_ref(), options)?;
    let plan = |taken: usize| footprint.plan(&wishes, Free { vram: vram.saturating_sub(taken), ..free });
    let Some(path) = &options.images else { return plan(0) };

    let (sight, sound) = (!N::IMAGE.is_empty(), !N::SOUND.is_empty());
    let Needs { weights, scratch, visiting, voice } = Needs::of_senses(path, sight, sound, N::SPEECH.is_some())?;
    // it takes the room of the scratch for chunks
    let scratch = |weights: usize| (scratch + weights).saturating_sub(Scratch::bytes(cfg, &shape, None, SMALL_CHUNK));
    let with = |taken: usize| plan(taken).map(|plan| Plan { rest: plan.rest + taken, ..plan });
    // the voice always stays in VRAM
    let (beside, without) = (with(voice + weights + scratch(0)), with(voice + scratch(visiting)));
    let as_good = |a: &Plan, b: &Plan| {
        let kind = |p: &Plan| (p.head, p.chunk, p.in_vram + p.recent);
        // experts from the disk have more use for the VRAM
        kind(a) == kind(b) && a.context >= b.context.min(ROOMY) && a.count(Place::Disk) == 0
    };
    let fits_in_ram = |layers| free.ram.is_none_or(|ram| weights + ram_bytes(model) + layers + SPARE_RAM <= ram);
    match (beside, without) {
        (Ok(beside), Ok(without)) if as_good(&beside, &without) => Ok(beside),
        (_, Ok(without)) if fits_in_ram(without.in_ram) => {
            // experts from the disk would take all the RAM there is
            let [vram, ram] = without.cache;
            Ok(Plan { encoder_in_ram: weights, cache: [vram, ram.saturating_sub(weights)], ..without })
        }
        (beside, _) => beside,
    }
}

impl TryFrom<&beetle_runtime::Options> for Options {
    type Error = anyhow::Error;

    fn try_from(o: &beetle_runtime::Options) -> Result<Self> {
        Ok(Self {
            context: o.context,
            kv: o.kv.as_deref().map(str::parse).transpose()?.unwrap_or_default(),
            streams: o.streams,
            chunk: o.chunk,
            drafts: o.draft,
            drafter: o.drafter.clone(),
            lora: o.lora.clone(),
            images: o.images.clone(),
            vram: o.vram,
            cpu_layers: o.cpu_layers,
            ram: o.ram,
            learn: !o.forget,
            record: !o.no_record,
            ..Self::default()
        })
    }
}
