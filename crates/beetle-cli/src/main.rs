mod chat;
mod decide;
mod generate;
mod models;
mod npy;
mod speech;
mod train;

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use beetle_core::chat::{Effort, Message, Role};
use beetle_core::{Gguf, Header, Sampling, Tokenizer, Value, gib};
use beetle_cuda::{Gpu, Limits, check};
use beetle_runtime::{Engine, Film, Image, Input, Options, Place, Prepared, Sound};
use beetle_server::Server;
use clap::{Args, Parser, Subcommand};

/// How many of the last tokens a penalty is for, as in llama.cpp.
const PENALIZED: usize = 64;

/// One inference engine for several families of large models.
#[derive(Parser)]
#[command(name = "beetle", version)]
struct Cli {
    /// Folders with models, of which the first takes the downloads; ~/.beetle/models if none is given. Several are
    /// separated as in PATH
    #[arg(long, global = true, env = "BEETLE_MODELS", value_name = "FOLDERS", hide_env_values = true)]
    models: Option<OsString>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Continue a text
    Run {
        #[command(flatten)]
        load: Load,
        prompt: String,
        /// Tokens to write at most
        #[arg(short, default_value_t = 256)]
        n: usize,
        #[command(flatten)]
        sampling: SamplingArgs,
    },
    /// Talk with a model
    Chat {
        #[command(flatten)]
        load: Load,
        /// Instructions for the whole conversation
        #[arg(long)]
        system: Option<String>,
        /// How long to think before answering: off, low, medium, high or xhigh, as far as the model knows them
        #[arg(long)]
        think: Option<Effort>,
        /// Hear the answers, from a model that can speak; it can be named whose voice, as for `say`
        #[arg(long, value_name = "VOICE", num_args = 0..=1, require_equals = true)]
        voice: Option<Option<String>>,
        #[command(flatten)]
        sound: speech::VoiceArgs,
        #[command(flatten)]
        sampling: SamplingArgs,
    },
    /// Let a model that can speak read a text aloud
    Say {
        #[command(flatten)]
        load: Load,
        text: String,
        /// Write a WAV file instead of playing it
        #[arg(short, long, value_name = "FILE")]
        output: Option<PathBuf>,
        /// Who speaks: female or male; LFM2.5: us-female, us-male, uk-female or uk-male
        #[arg(long)]
        voice: Option<String>,
        #[command(flatten)]
        sound: speech::VoiceArgs,
        /// The same seed gives the same speech; random if not given
        #[arg(long)]
        seed: Option<u64>,
    },
    /// Ask a model that answers questions instead of writing, such as d1, and get how likely each answer is
    Decide {
        #[command(flatten)]
        load: Load,
        #[command(flatten)]
        questions: decide::Questions,
    },
    /// Serve a model with the OpenAI API
    Serve {
        #[command(flatten)]
        load: Load,
        /// Requests that are answered at the same time, 1 to 8, each with a context of its own
        #[arg(long, default_value_t = 1)]
        parallel: usize,
        #[command(flatten)]
        server: ServerArgs,
        #[command(flatten)]
        sampling: SamplingArgs,
    },
    /// Measure the speed of prompts and of decoding
    Bench {
        #[command(flatten)]
        load: Load,
        /// Lengths of the prompts
        #[arg(short, long, value_delimiter = ',', default_value = "512,2048")]
        prompts: Vec<usize>,
        /// Tokens to decode after each
        #[arg(short, default_value_t = 256)]
        n: usize,
        /// How often to read each prompt, of which the fastest counts
        #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
        runs: u32,
        /// Time every kernel instead, with the first prompt
        #[arg(long)]
        profile: bool,
    },
    /// Tell how a model would be loaded, without loading it. The other commands' options change it
    Plan {
        #[command(flatten)]
        load: Load,
        /// Requests to answer at the same time
        #[arg(long, default_value_t = 1)]
        parallel: usize,
    },
    /// Download a model
    Pull {
        /// A name from the catalogue, as `list` shows them, or a repository on Hugging Face, owner/name. After a colon
        /// the quantization, as in qwen4-35b:UD-Q4_K_XL; the largest that suits this machine if not given
        model: String,
        /// Its encoder of images and sound too, and its voice
        #[arg(long)]
        images: bool,
        /// Only tell which files it would be
        #[arg(long)]
        dry_run: bool,
    },
    /// Show the models on this machine
    List,
    /// Teach a model a style or a subject from examples. It writes a LoRA adapter, to load with --lora; the model stays
    /// as it is
    Train(train::TrainArgs),
    /// Copy the experts of a model that is read from the disk while it runs into one file beside it, from which they
    /// load faster
    Pack {
        /// Its name, its folder or its GGUF file
        model: PathBuf,
        /// Where to write them; only a file beside the model is found when it is loaded
        #[arg(short)]
        output: Option<PathBuf>,
    },
    /// Tools for working on Beetle itself
    #[command(subcommand)]
    Dev(Dev),
}

/// What is not given is as the model's file recommends, and without randomness if it doesn't.
#[derive(Args)]
struct SamplingArgs {
    /// 0 always takes the most likely token, higher values vary more
    #[arg(long)]
    temperature: Option<f32>,
    /// Choose among the most likely tokens that make up this probability
    #[arg(long)]
    top_p: Option<f32>,
    /// Choose among this many of the most likely tokens; 0: all
    #[arg(long)]
    top_k: Option<u32>,
    /// The same seed gives the same choices; random if not given
    #[arg(long)]
    seed: Option<u64>,
}

impl SamplingArgs {
    fn get(&self, model: &Header) -> Sampling {
        let recommended = |key: &str| model.f64(&format!("general.sampling.{key}")).ok();
        let temperature = self.temperature.or(recommended("temp").map(|v| v as f32)).unwrap_or(0.0);
        // who asks for the most likely token gets that
        let penalty = recommended("penalty_repeat").filter(|&v| v > 0.0 && temperature > 0.0);
        Sampling {
            temperature,
            repeat_penalty: penalty.map_or(1.0, |v| v as f32),
            window: PENALIZED,
            top_p: self.top_p.or(recommended("top_p").map(|v| v as f32)).unwrap_or(1.0),
            top_k: self.top_k.or(recommended("top_k").map(|v| v as u32)).unwrap_or(0),
            seed: self.seed.unwrap_or_else(random_seed),
            ..Sampling::GREEDY
        }
    }
}

#[derive(Args)]
struct ServerArgs {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Answer only requests with this key; needed if other machines can reach the server
    #[arg(long, env = "BEETLE_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    /// Answer everyone who can reach the server, without a key
    #[arg(long, conflicts_with = "api_key")]
    open: bool,
    /// Let web pages from anywhere use the server
    #[arg(long)]
    cors: bool,
    /// The model's name in the API; its file's if not given
    #[arg(long)]
    name: Option<String>,
    /// Tokens the model may think before it has to answer
    #[arg(long)]
    reasoning_budget: Option<usize>,
    /// Let the model think on when its reasoning goes in circles
    #[arg(long)]
    no_loop_guard: bool,
    /// Do not tell what every request took
    #[arg(long)]
    quiet: bool,
}

/// How to load a model.
#[derive(Args)]
struct Load {
    /// Its name, as `list` shows them, its folder or its GGUF file
    model: PathBuf,
    /// Tokens of context; as many as fit if not given
    #[arg(long)]
    ctx: Option<usize>,
    /// Tokens to guess ahead per pass; Qwen4: 0 to 7, 2 if there is room for the head that guesses; GLM: 0 or 1;
    /// Inkling: 0 to 7, all if there is a model that guesses and room for it; Qwen3.5: 0 to 7, as many as pay (up to 5)
    /// if there is a head that guesses and room for it
    #[arg(long)]
    draft: Option<usize>,
    /// Tokens of a prompt to process at once: fewer take less memory, more are faster
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=4096))]
    chunk: Option<u32>,
    /// VRAM to use, in GiB; all that is free if not given
    #[arg(long)]
    vram: Option<f64>,
    #[command(flatten)]
    special: Special,
}

/// What only some families know.
#[derive(Args)]
#[command(next_help_heading = "Options of some families")]
struct Special {
    /// KV cache format: f16, q8, q6 or q4, or two of them for keys and values, as in q8:q4; Inkling also q5; GLM: only
    /// f16 or q8; DeepSeek: none
    #[arg(long)]
    kv: Option<String>,
    /// Qwen4: let the guesses look at only so many of the last tokens, which leaves room for more context
    #[arg(long)]
    draft_window: Option<usize>,
    /// Not for GLM and DeepSeek: layers whose experts, or feed-forward weights, stay in RAM for the CPU to compute; as
    /// few as needed if not given
    #[arg(long)]
    cpu_layers: Option<usize>,
    /// Not for GLM and DeepSeek: take images too, and sound if the model can hear, with the encoder in this file
    /// (mmproj-*.gguf); the one beside the model if none is named
    #[arg(long, value_name = "FILE", num_args = 0..=1, require_equals = true)]
    images: Option<Option<PathBuf>>,
    /// The model that guesses tokens; the one beside the model if none is named. Inkling: a DSpark file (dspark-*.gguf)
    /// or the folder of a DFlash2; Muse and LFM: a DFlash file (*dflash*.gguf); Gemma and Mistral: an mtp-*.gguf
    #[arg(long, value_name = "PATH")]
    drafter: Option<PathBuf>,
    /// Qwen3.5, Muse, LFM, Gemma, Inkling: a LoRA adapter in llama.cpp's GGUF format, which changes how the model
    /// writes
    #[arg(long, value_name = "FILE")]
    lora: Option<PathBuf>,
    /// Models with experts but Inkling: RAM for them, in GiB; most of what is free if not given. If they fit neither in
    /// VRAM nor there, they are read from the disk
    #[arg(long)]
    ram: Option<f64>,
    /// GLM: tokens of a prompt that go through all layers before the next ones do; each time all experts are read
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    sweep: Option<u32>,
    /// GLM, DeepSeek: use an expert in memory instead of one on the disk if its score is lower by no more than this:
    /// faster, but not quite what the model would do
    #[arg(long)]
    margin: Option<f32>,
    /// Experts from the disk: do not note in hot-experts.txt beside the model which experts were used
    #[arg(long)]
    forget: bool,
    /// Launch every kernel on its own instead of replaying a recorded step
    #[arg(long, hide = true)]
    no_record: bool,
    /// Compute in the same order every time, so that runs repeat to the bit
    #[arg(long, hide = true)]
    repeatable: bool,
}

/// A seed that is another one every time.
fn random_seed() -> u64 {
    std::time::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_nanos() as u64)
}

impl Load {
    /// The options, with the encoder beside the model if it is `needed` and none is named.
    fn with_encoder(&self, needed: bool) -> Result<Options> {
        let mut options = self.options()?;
        if options.images.is_none() && needed {
            options.images = Some(encoder_beside(&self.model)?);
        }
        Ok(options)
    }

    fn options(&self) -> Result<Options> {
        let special = &self.special;
        let images = match &special.images {
            Some(None) => Some(encoder_beside(&self.model)?),
            Some(Some(file)) => Some(file.clone()),
            None => None,
        };
        let bytes = |gib: f64| (gib * (1u64 << 30) as f64) as usize;
        Ok(Options {
            context: self.ctx,
            streams: 1,
            vram: self.vram.map(bytes),
            draft: self.draft,
            drafter: special.drafter.clone(),
            chunk: self.chunk.map(|n| n as usize),
            kv: special.kv.clone(),
            draft_window: special.draft_window,
            sweep: special.sweep.map(|n| n as usize),
            cpu_layers: special.cpu_layers,
            ram: special.ram.map(bytes),
            margin: special.margin,
            images,
            lora: special.lora.clone(),
            forget: special.forget,
            no_record: special.no_record,
            repeatable: special.repeatable,
        })
    }
}

/// The file with the image encoder for a model.
fn encoder_beside(model: &Path) -> Result<PathBuf> {
    let encoder = beetle_runtime::beside(model, |_, name| {
        // half the size of F32, and as good
        let order = (!name.contains("bf16"), !name.contains("f16"), name.to_owned());
        (name.starts_with("mmproj") && name.ends_with(".gguf")).then_some(order)
    });
    encoder.context("there is no mmproj-*.gguf beside the model; name the file of its image encoder with --images=FILE")
}

#[derive(Subcommand)]
enum Dev {
    /// Write the logits after every token of a text as NumPy files, tokens.npy and logits.npy
    Logits {
        #[command(flatten)]
        load: Load,
        text: PathBuf,
        out: PathBuf,
        /// Tokens of the text to take
        #[arg(short, default_value_t = 256)]
        n: usize,
        /// Process the tokens one by one instead of as a batch
        #[arg(long)]
        steps: bool,
        /// Only the logits after the last LAST tokens, which come one by one after all others as one prompt
        #[arg(long)]
        last: Option<usize>,
        /// Turn special-token strings in the text into their tokens
        #[arg(long)]
        special: bool,
    },
    /// How well a model foresees each next token of a text: the mean loss and how often its best guess was right, for
    /// every BLOCK tokens
    Loss {
        #[command(flatten)]
        load: Load,
        text: PathBuf,
        /// Tokens of the text to take
        #[arg(short, default_value_t = 2048)]
        n: usize,
        /// Tokens to report together
        #[arg(long, default_value_t = 256)]
        block: usize,
        /// Turn special-token strings in the text into their tokens
        #[arg(long)]
        special: bool,
    },
    /// Follow what another engine or version wrote and tell where this one would have gone on with another token
    Replay {
        #[command(flatten)]
        load: Load,
        /// JSON with `prompt_tokens`, `output_tokens` and, if known, the best `logits` before some of them
        recordings: Vec<PathBuf>,
    },
    /// Show a model's metadata and tensor formats
    Inspect {
        model: PathBuf,
        /// List every tensor
        #[arg(long)]
        tensors: bool,
        /// Print only this metadata text, whole
        #[arg(long)]
        key: Option<String>,
    },
    /// Print the prompt for a conversation: a JSON file with `messages` and `tools` as the OpenAI API writes them
    Render {
        model: PathBuf,
        conversation: PathBuf,
        #[arg(long, default_value_t = Effort::High)]
        think: Effort,
    },
    /// Write the embeddings of the tokens of an image, a sound or a video as a NumPy file, img_embd.npy, and time the
    /// encoder
    Image {
        model: PathBuf,
        encoder: PathBuf,
        image: PathBuf,
        out: PathBuf,
    },
    /// Make speech from a model's outputs, a file of floats: the most likely codes, chosen in the order of the
    /// codebooks turned by one more for each frame. Writes codes.npy and samples.npy
    Speak {
        model: PathBuf,
        encoder: PathBuf,
        outputs: PathBuf,
        out: PathBuf,
    },
    /// Print a text file's token ids as JSON
    Tokenize {
        model: PathBuf,
        text: PathBuf,
        /// Turn special-token strings in the text into their tokens
        #[arg(long)]
        special: bool,
    },
    /// Check the GPU decoders on a model's own weights
    Codecs { model: PathBuf },
}

impl Command {
    /// The model a command is for, by name or path.
    fn model(&mut self) -> Option<&mut PathBuf> {
        match self {
            Self::Run { load, .. }
            | Self::Chat { load, .. }
            | Self::Say { load, .. }
            | Self::Decide { load, .. }
            | Self::Serve { load, .. }
            | Self::Bench { load, .. }
            | Self::Plan { load, .. }
            | Self::Dev(Dev::Logits { load, .. } | Dev::Loss { load, .. } | Dev::Replay { load, .. }) => {
                Some(&mut load.model)
            }
            Self::Pack { model, .. }
            | Self::Train(train::TrainArgs { model, .. })
            | Self::Dev(
                Dev::Render { model, .. }
                | Dev::Image { model, .. }
                | Dev::Speak { model, .. }
                | Dev::Tokenize { model, .. }
                | Dev::Codecs { model },
            ) => Some(model),
            // `inspect` is for files of any kind
            Self::Pull { .. } | Self::List | Self::Dev(Dev::Inspect { .. }) => None,
        }
    }
}

/// Leave without a word when whoever reads the output has seen enough, as in `beetle plan qwen4-35b | head -1`.
fn end_with_the_reader() {
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic| {
        if panic.payload_as_str().is_some_and(|text| text.starts_with("failed printing to stdout")) {
            std::process::exit(0);
        }
        report(panic);
    }));
}

fn main() -> Result<()> {
    end_with_the_reader();
    let Cli { models, mut command } = Cli::parse();
    let mut folders: Vec<PathBuf> = models.iter().flat_map(std::env::split_paths).collect();
    folders.retain(|folder| !folder.as_os_str().is_empty());
    if folders.is_empty() {
        folders.extend(beetle_hub::default_folder());
    }
    if let Some(model) = command.model() {
        *model = models::find(model, &folders)?;
    }
    match command {
        Command::Run { load, prompt, n, sampling } => {
            let mut engine = generate::load(&load.model, &load.options()?)?;
            ensure_writes(&*engine)?;
            let sampling = sampling.get(engine.file());
            generate::run(&mut *engine, &prompt, n, &sampling)
        }
        Command::Say { load, text, output, voice, sound, seed } => {
            let mut engine = generate::load(&load.model, &load.with_encoder(true)?)?;
            let seed = seed.unwrap_or_else(random_seed);
            speech::say(&mut *engine, &text, voice.as_deref(), &sound, seed, output.as_deref())
        }
        Command::Decide { load, questions } => {
            let options = load.with_encoder(questions.has_media())?;
            decide::decide(&mut *generate::load(&load.model, &options)?, &questions)
        }
        Command::Chat { load, system, think, voice, sound, sampling } => {
            let mut engine = generate::load(&load.model, &load.with_encoder(voice.is_some())?)?;
            ensure_writes(&*engine)?;
            let (format, tokenizer) = (engine.chat()?, engine.tokenizer().clone());
            let (mut system, mut tone) = (system, None);
            // it speaks right away
            let usual = if voice.is_some() { format.closest_effort(Effort::Off) } else { format.default_effort() };
            let wanted = think.unwrap_or(usual);
            let effort = format.closest_effort(wanted);
            if effort != wanted {
                let known: Vec<String> = format.efforts().iter().map(Effort::to_string).collect();
                eprintln!("This model does not know `--think {wanted}`, only {}: it gets {effort}.", known.join(", "));
            }
            if let Some(voice) = voice {
                let speaker = speech::speaker(&*format)?;
                let text = speaker.system(voice.as_deref(), sound.lang.as_deref(), system.as_deref().unwrap_or(""))?;
                system = Some(text).filter(|text| !text.is_empty());
                tone = Some(sound.tone(speaker.tones()[1], sampling.seed.unwrap_or_else(random_seed)));
            }
            chat::Chat {
                system: system.map(|text| Message::new(Role::System, text)),
                effort,
                sampling: sampling.get(engine.file()),
                model: &mut *engine,
                format: &*format,
                tokenizer: &tokenizer,
                read: Input::default(),
                media: Vec::new(),
                open: false,
                tone,
                said: Vec::new(),
            }
            .run()
        }
        Command::Serve { load, parallel, server, sampling } => serve(&load, parallel, server, &sampling),
        Command::Bench { load, prompts, n, runs, profile } => {
            ensure!(!prompts.is_empty() && !prompts.contains(&0), "prompts of 0 tokens");
            let mut engine = generate::load(&load.model, &load.options()?)?;
            if engine.chat()?.decisions().is_some() {
                ensure!(!profile, "there is no profile of a model that answers questions");
                return decide::bench(&mut *engine, &prompts, runs as usize);
            }
            if profile {
                return generate::profile(&mut *engine, prompts[0], 8);
            }
            generate::bench(&mut *engine, &prompts, n, runs as usize)
        }
        Command::Plan { load, parallel } => plan(&load, parallel),
        Command::Pull { model, images, dry_run } => {
            let then = if dry_run { models::Then::Stop } else { models::Then::Download };
            if let Some(path) = models::pull(&model, &folders, images, then)? {
                println!("{}\n`beetle chat {model}` talks with it", path.display());
            }
            Ok(())
        }
        Command::List => {
            models::list(&folders);
            Ok(())
        }
        Command::Train(args) => train::train(args),
        Command::Pack { model, output } => pack(&model, output),
        Command::Dev(command) => dev(command),
    }
}

/// Refuse a model that only answers questions.
fn ensure_writes(engine: &dyn Engine) -> Result<()> {
    let answers = engine.chat()?.decisions().is_some();
    ensure!(!answers, "this model answers questions and does not write; `beetle decide` asks it");
    Ok(())
}

fn serve(load: &Load, parallel: usize, args: ServerArgs, sampling: &SamplingArgs) -> Result<()> {
    let server = Server::bind(beetle_server::Options {
        host: args.host,
        port: args.port,
        api_key: args.api_key,
        open: args.open,
        cors: args.cors,
        name: args.name.unwrap_or_else(|| model_name(&load.model)),
        sampling: sampling.get(&Header::read_part(&load.model)?),
        seed: sampling.seed,
        reasoning_budget: args.reasoning_budget,
        loop_guard: !args.no_loop_guard,
        log: !args.quiet,
    })?;
    let mut engine = generate::load(&load.model, &Options { streams: parallel, ..load.options()? })?;
    let (format, tokenizer) = (engine.chat()?, engine.tokenizer().clone());
    let path = if format.decisions().is_some() { "/systemone" } else { "" };
    println!("listening on http://{}/v1{path}, Ctrl+C ends the server", server.address()?);
    server.run(&mut *engine, format, tokenizer)?;
    engine.remember()
}

fn plan(load: &Load, parallel: usize) -> Result<()> {
    let model = Header::read(&load.model)?;
    let family = beetle_families::of(&model)?;
    let options = Options { streams: parallel, ..load.options()? };
    options.check(family)?;
    let free = models::free()?;
    let plan = family.plan(&model, &options, free)?;

    let size: u64 = model.tensors.iter().map(|t| t.n_bytes).sum();
    let ram = free.ram.map_or(String::new(), |ram| format!(" and {:.1} GiB of RAM", gib(ram)));
    let (name, size, vram) = (family.name(), gib(size as usize), gib(free.vram));
    println!("{name} model of {size:.1} GiB, with {vram:.1} GiB of VRAM{ram} free");
    let each = if parallel > 1 { " for each request" } else { "" };
    let drafts = if plan.head { "with the head that guesses tokens" } else { "none" };
    println!("context   {} tokens{each}", plan.context);
    println!("prompts   in chunks of {} tokens", plan.chunk);
    println!("drafts    {drafts}");
    let [gpu, cpu, disk] = [Place::Gpu, Place::Cpu, Place::Disk].map(|place| plan.count(place));
    let kind = if model.tensors.iter().any(|t| t.name.contains("_exps.")) { "experts" } else { "feed-forward weights" };
    if disk > 0 {
        let names = family.streamed(&model).context("a family that streams has experts")?;
        let layers = beetle_store::layers(&model, &names)?;
        let packed = beetle_store::find(&model, &layers)?;
        let file = packed.as_ref().map_or(&model.paths[0], |p| &p.path);
        let speed = beetle_store::disk::speed(file)?;
        let [vram, ram] = plan.cache.map(gib);
        println!("experts   on the disk, with room for {vram:.1} GiB of them in VRAM and {ram:.1} GiB in RAM");
        println!("disk      reads {:.1} GiB/s", gib(speed as usize));
        if speed < 1e9 {
            println!("          That is slow: every token needs experts from there. Better move the model to an SSD.");
        }
        if packed.is_none() {
            println!("          `beetle pack` would copy the experts into one file, from which they load faster.");
        }
    } else if cpu > 0 {
        let size = gib(plan.in_ram);
        println!("layers    {gpu} in VRAM, and {cpu} with their {kind} in RAM, {size:.1} GiB, for the CPU");
        if plan.recent > 0 {
            println!("          and room for {:.1} GiB of these in VRAM, for the ones used lately", gib(plan.recent));
        }
    } else if gpu > 0 {
        println!("layers    all in VRAM");
    }
    if plan.encoder_in_ram > 0 {
        println!("images    with the encoder in RAM, {:.1} GiB, from where it visits the GPU", gib(plan.encoder_in_ram));
    }
    let used = plan.rest + plan.in_vram + plan.recent + plan.cache[0];
    let experts = match plan.places.len() {
        0 => String::new(),
        _ => format!(", of which the {kind} take {:.1} GiB", gib(used - plan.rest)),
    };
    println!("VRAM      {:.1} GiB{experts}", gib(used));
    Ok(())
}

fn pack(model: &Path, output: Option<PathBuf>) -> Result<()> {
    let model = Header::read(model)?;
    let family = beetle_families::of(&model)?;
    let Some(names) = family.streamed(&model) else {
        bail!("this {} model is loaded whole, so packing its experts gains nothing", family.name())
    };
    let layers = beetle_store::layers(&model, &names)?;
    if output.is_none()
        && let Some(packed) = beetle_store::find(&model, &layers)?
    {
        println!("the experts are already packed, in {}", packed.path.display());
        return Ok(());
    }
    let path = output.unwrap_or_else(|| beetle_store::packed_path(&model.paths[0]));
    ensure!(!path.exists(), "{} exists already", path.display());
    let (start, shown) = (Instant::now(), std::io::stderr().is_terminal());
    let gib = |bytes: u64| gib(bytes as usize);
    let mut size = 0;
    let result = beetle_store::pack(&model, &layers, &path, |done, all| {
        size = all;
        if shown {
            eprint!("\r{:.1} of {:.1} GiB ", gib(done), gib(all));
        }
    });
    if shown {
        eprint!("\r{:30}\r", "");
    }
    result?;
    println!("{}: {:.1} GiB in {:.0} s", path.display(), gib(size), start.elapsed().as_secs_f64());
    Ok(())
}

/// The name of a model's file, without the number of its part.
fn model_name(path: &Path) -> String {
    let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    match beetle_core::split_name(&name) {
        Ok(Some((name, _))) => name.to_owned(),
        _ => name,
    }
}

fn dev(command: Dev) -> Result<()> {
    match command {
        Dev::Logits { load, text, out, n, steps, last, special } => {
            let mut engine = generate::load(&load.model, &load.options()?)?;
            let (text, tokenizer) = (std::fs::read_to_string(text)?, engine.tokenizer());
            let mut tokens = if special { tokenizer.encode_start(&text)? } else { tokenizer.encode_text(&text)? };
            tokens.truncate(n);
            let logits = match last {
                Some(last) => generate::last_logits(engine.as_mut(), &tokens, last)?,
                None => engine.all_logits(&tokens, steps)?,
            };
            std::fs::create_dir_all(&out)?;
            npy::write(&out.join("tokens.npy"), "<i4", &[tokens.len()], &tokens)?;
            let rows = last.map_or(tokens.len(), |last| last.clamp(1, tokens.len()));
            npy::write(&out.join("logits.npy"), "<f4", &[rows, logits.len() / rows], &logits)?;
        }
        Dev::Loss { load, text, n, block, special } => {
            let mut engine = generate::load(&load.model, &load.options()?)?;
            let (text, tokenizer) = (std::fs::read_to_string(text)?, engine.tokenizer());
            let mut tokens = if special { tokenizer.encode_start(&text)? } else { tokenizer.encode_text(&text)? };
            tokens.truncate(n);
            generate::loss(engine.as_mut(), &tokens, block.max(1))?;
        }
        Dev::Replay { load, recordings } => {
            let mut engine = generate::load(&load.model, &load.options()?)?;
            for path in recordings {
                println!("{}", path.display());
                engine.reset(0)?;
                generate::replay(engine.as_mut(), &generate::Recording::open(&path)?)?;
            }
        }
        Dev::Inspect { model, key: Some(key), .. } => match Header::read_part(model)?.get(&key) {
            Some(Value::Str(text)) => print!("{text}"),
            Some(value) => println!("{value:?}"),
            None => bail!("the file has no `{key}`"),
        },
        Dev::Inspect { model, tensors, key: None } => inspect(&Header::read(model)?, tensors),
        Dev::Render { model, conversation, think } => {
            let model = Header::read_part(model)?;
            let format = beetle_families::of(&model)?.chat(&model, Arc::new(Tokenizer::from_gguf(&model)?))?;
            let request: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(conversation)?)?;
            let list = |key: &str| request[key].as_array().cloned().unwrap_or_default();
            let messages = list("messages").iter().map(Message::from_json).collect::<Result<Vec<_>>>()?;
            print!("{}", format.prompt(&messages, &list("tools"), format.closest_effort(think))?.text);
        }
        Dev::Image { model, encoder, image, out } => {
            let model = Header::read_part(model)?;
            let encoder = beetle_families::of(&model)?.image_encoder(&model, &encoder)?;
            let (readers, start) = (encoder.readers(), Instant::now());
            let file: Arc<[u8]> = std::fs::read(image)?.into();
            let film = readers.images.filter(|reader| reader.films()).and_then(|_| Film::open(file.clone()).ok());
            let parts = match (Image::decode(&file), film, readers.images, readers.sounds) {
                (Ok(image), _, Some(reader), _) => vec![reader.prepare(&image)],
                (_, Some(film), Some(reader), _) => {
                    reader.film(&film)?.parts.into_iter().map(|(_, part)| part).collect()
                }
                (_, _, _, Some(reader)) => reader.parts(&Sound::decode(&file)?),
                _ => bail!("the encoder is not for such a file"),
            };
            let tokens: usize = parts.iter().map(Prepared::tokens).sum();
            println!("{parts:?}, {tokens} tokens, prepared in {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
            let mut values = Vec::new();
            for _ in 0..3 {
                let start = Instant::now();
                values = parts.iter().map(|part| encoder.encode(part)).collect::<Result<Vec<_>>>()?.concat();
                println!("encoded in {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
            }
            std::fs::create_dir_all(&out)?;
            npy::write(&out.join("img_embd.npy"), "<f4", &[tokens, values.len() / tokens], &values)?;
        }
        Dev::Speak { model, encoder, outputs, out } => {
            let model = Header::read_part(model)?;
            let encoder = beetle_families::of(&model)?.image_encoder(&model, &encoder)?;
            let values = std::fs::read(outputs)?;
            let values = values.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]));
            let start = Instant::now();
            let (codes, samples) = encoder.speak(&values.collect::<Vec<_>>())?;
            println!("{} samples in {:.1} ms", samples.len(), start.elapsed().as_secs_f64() * 1e3);
            std::fs::create_dir_all(&out)?;
            npy::write(&out.join("codes.npy"), "<u2", &[codes.len()], &codes)?;
            npy::write(&out.join("samples.npy"), "<f4", &[samples.len()], &samples)?;
        }
        Dev::Tokenize { model, text, special } => {
            // the first file of a split model is enough
            let tokenizer = Tokenizer::from_gguf(&Header::read_part(model)?)?;
            let text = std::fs::read_to_string(text)?;
            let ids = if special { tokenizer.encode_prompt(&text, &[])? } else { tokenizer.encode_text(&text)? };
            println!("{ids:?}");
            ensure!(tokenizer.decode(&ids) == text, "the tokens do not decode to the text");
        }
        Dev::Codecs { model } => {
            let gpu = Gpu::new(0, &[], Limits::default())?;
            let mut ok = true;
            for (t, difference) in check::model(&gpu, &Gguf::open(model)?)? {
                let result = match difference {
                    None => "no decoder".to_owned(),
                    Some(d) => {
                        let verdict = if d.ok() { "ok" } else { "WRONG" };
                        format!("{verdict}, product error {:.1e}, {} values differ", d.product, d.values)
                    }
                };
                ok &= difference.is_some_and(|d| d.ok());
                println!("{:<8} {:<40} {result}", t.ty, t.name);
            }
            ensure!(ok, "not every format of this model works");
        }
    }
    Ok(())
}

fn inspect(model: &Header, all: bool) {
    let mut kv: Vec<_> = model.kv.iter().collect();
    kv.sort_by_key(|(key, _)| *key);
    for (key, value) in kv {
        match value {
            Value::Arr(items) if items.len() > 8 => println!("{key} = [{} items]", items.len()),
            Value::Str(s) if s.len() > 100 => println!("{key} = ({} characters)", s.chars().count()),
            _ => println!("{key} = {value:?}"),
        }
    }
    let mut formats: BTreeMap<_, (usize, u64)> = BTreeMap::new();
    for t in &model.tensors {
        let f = formats.entry(t.ty).or_default();
        *f = (f.0 + 1, f.1 + t.n_bytes);
        if all {
            println!("{:<48} {:<8} {:?}", t.name, t.ty, t.dims);
        }
    }
    println!("\n{} tensors in {} files", model.tensors.len(), model.paths.len());
    for (ty, (n, bytes)) in formats {
        println!("{ty:<8} {n:>5} tensors {:>9.2} GiB", gib(bytes as usize));
    }
}
