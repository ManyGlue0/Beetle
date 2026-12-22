//! How a model is loaded with the memory there is.

use std::path::PathBuf;

use anyhow::{Result, ensure};
use monopoly_core::Header;
use monopoly_cuda::kv::KvFormats;
use monopoly_runtime::{Footprint, Free, Place, Plan, Wishes};

use crate::SHORT;
use crate::load::{ram_bytes, vram_bytes};
use crate::network::{Config, DrafterShape, Network, Shape, Vision};
use crate::state::{Rooms, Scratch, State};

const F32: usize = size_of::<f32>();
const MIB: usize = 1 << 20;
/// Tokens of a prompt that are processed at once, and as few when room is short.
const CHUNK: usize = 1024;
const SMALL_CHUNK: usize = 512;
/// VRAM to leave free: Windows moves memory out to RAM before the last of it is used. The rest is for recorded passes
/// and the allocator's slack.
const RESERVE: usize = if cfg!(windows) { 1000 * MIB } else { 300 * MIB };

pub struct Options {
    /// Positions of each stream's context; as many as fit if not given.
    pub context: Option<usize>,
    pub kv: KvFormats,
    /// Sequences that can be written at the same time, up to 8.
    pub streams: usize,
    /// Tokens of a prompt that are processed at once. If not given: 1024, or 512 if only then everything fits.
    pub chunk: Option<usize>,
    /// Most tokens to draft per pass; 0 leaves the drafter out. If not given: as many as pay, when it fits.
    pub drafts: Option<usize>,
    /// The file of a separate model that drafts.
    pub drafter: Option<PathBuf>,
    /// The file with the image encoder; without it there are no images.
    pub images: Option<PathBuf>,
    /// VRAM to use, in bytes; all that is free if not given.
    pub vram: Option<usize>,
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
            images: None,
            vram: None,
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

    let short = SHORT.max(1 + drafts);
    let scratch = Scratch::bytes(cfg, shape, 1) + Scratch::bytes(cfg, shape, short);
    // for each draft; the logits of a short pass, and of each stream's copy
    let changing = State::changing_bytes(shape.layers.iter().flatten());
    let logits = shape.vocab * F32;
    let fixed = scratch + (streams + short) * logits + RESERVE;
    let rest = move |context: usize, chunk: usize, head| {
        let drafter = drafter.filter(|_| head);
        let memory = drafter.map_or(&[][..], |d| &d.memory);
        let of_drafter = drafter.map_or(0, |d| d.vram + drafts * changing + logits);
        let states = streams * State::bytes(shape, memory, Rooms::new(context, chunk.max(short)));
        vram_bytes(model, shape) + of_drafter + fixed + Scratch::bytes(cfg, shape, chunk) + states
    };
    Ok(Footprint {
        experts: Vec::new(),
        rest: Box::new(rest),
        ram: ram_bytes(model),
        chunks: [CHUNK, SMALL_CHUNK],
        longest: shape.context,
        places: &[Place::Gpu],
        order: None,
        buffer: Box::new(|_, _| 0),
    })
}

/// How a model is loaded with so much free memory.
pub fn plan<N: Network>(model: &Header, cfg: &N::Config, options: &Options, free: Free) -> Result<Plan> {
    let shape = cfg.shape(options.kv);
    let drafter = N::drafter_shape(model, cfg, options)?;
    let images = options.images.as_deref().map(N::Vision::vram_bytes).transpose()?.unwrap_or(0);
    let vram = free.vram.min(options.vram.unwrap_or(usize::MAX)).saturating_sub(images);
    let decided = options.drafts.is_some() || drafter.is_none();
    let head = decided.then_some(options.drafts(drafter.as_ref()) > 0);
    let wishes = Wishes { context: options.context, chunk: options.chunk, head, ..Wishes::default() };
    footprint(model, cfg, &shape, drafter.as_ref(), options)?.plan(&wishes, Free { vram, ..free })
}

impl TryFrom<&monopoly_runtime::Options> for Options {
    type Error = anyhow::Error;

    fn try_from(o: &monopoly_runtime::Options) -> Result<Self> {
        Ok(Self {
            context: o.context,
            kv: o.kv.as_deref().map(str::parse).transpose()?.unwrap_or_default(),
            streams: o.streams,
            chunk: o.chunk,
            drafts: o.draft,
            drafter: o.drafter.clone(),
            images: o.images.clone(),
            vram: o.vram,
            record: !o.no_record,
        })
    }
}
