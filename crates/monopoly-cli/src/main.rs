mod chat;
mod generate;
mod npy;

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Result, ensure};
use clap::{Args, Parser, Subcommand};
use monopoly_core::chat::Message;
use monopoly_core::{Gguf, Header, Sampling, Tokenizer, Value};
use monopoly_cuda::{Gpu, Limits, check};
use monopoly_qwen4::chat::Effort;
use monopoly_qwen4::{KvFormats, Options};

/// One inference engine for several families of large models.
#[derive(Parser)]
#[command(version)]
struct Cli {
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
        /// How long to think before answering: off, low, high or xhigh
        #[arg(long, default_value_t)]
        think: Effort,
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
        /// Time every kernel instead, with the first prompt
        #[arg(long)]
        profile: bool,
    },
    /// Tools for working on Monopoly itself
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
        let now = || std::time::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_nanos() as u64);
        Sampling {
            temperature: self.temperature.or(recommended("temp").map(|v| v as f32)).unwrap_or(0.0),
            top_p: self.top_p.or(recommended("top_p").map(|v| v as f32)).unwrap_or(1.0),
            top_k: self.top_k.or(recommended("top_k").map(|v| v as u32)).unwrap_or(0),
            seed: self.seed.unwrap_or_else(now),
            ..Sampling::GREEDY
        }
    }
}

/// How to load a model.
#[derive(Args)]
struct Load {
    /// A GGUF file; any part of a split one
    model: PathBuf,
    /// Tokens of context; as many as fit if not given
    #[arg(long)]
    ctx: Option<usize>,
    /// KV cache format: f16, q8, q6 or q4, or two of them for keys and values, as in q8:q4
    #[arg(long, default_value_t)]
    kv: KvFormats,
    /// Tokens to guess ahead per pass, 0 to 7; 2 if there is room for the head that guesses, unless given
    #[arg(long)]
    draft: Option<usize>,
    /// Let the guesses look at only so many of the last tokens, which leaves room for more context
    #[arg(long)]
    draft_window: Option<usize>,
    /// Tokens of a prompt to process at once: fewer take less memory, more are faster
    #[arg(long, default_value_t = 1024, value_parser = clap::value_parser!(u32).range(1..=4096))]
    chunk: u32,
    /// Launch every kernel on its own instead of replaying a recorded step
    #[arg(long, hide = true)]
    no_record: bool,
}

impl Load {
    fn options(&self) -> Options {
        Options {
            context: self.ctx,
            kv: self.kv,
            streams: 1,
            drafts: self.draft,
            draft_window: self.draft_window,
            chunk: self.chunk as usize,
            record: !self.no_record,
        }
    }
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
        conversation: PathBuf,
        #[arg(long, default_value_t)]
        think: Effort,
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

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Run { load, prompt, n, sampling } => {
            let mut engine = generate::load(&load.model, &load.options())?;
            let sampling = sampling.get(engine.model());
            generate::run(&mut engine, &prompt, n, &sampling)
        }
        Command::Chat { load, system, think, sampling } => {
            let engine = generate::load(&load.model, &load.options())?;
            let sampling = sampling.get(engine.model());
            chat::Chat::new(engine, system, think, sampling).run()
        }
        Command::Bench { load, prompts, n, profile } => {
            ensure!(!prompts.is_empty() && !prompts.contains(&0), "prompts of 0 tokens");
            let mut engine = generate::load(&load.model, &load.options())?;
            if profile {
                return generate::profile(&mut engine, prompts[0], 8);
            }
            generate::bench(&mut engine, &prompts, n)
        }
        Command::Dev(command) => dev(command),
    }
}

fn dev(command: Dev) -> Result<()> {
    match command {
        Dev::Logits { load, text, out, n, steps } => {
            let mut engine = generate::load(&load.model, &load.options())?;
            let mut tokens = engine.tokenizer().encode_text(&std::fs::read_to_string(text)?)?;
            tokens.truncate(n);
            let logits = if steps {
                let mut all = Vec::new();
                for &token in &tokens {
                    engine.step(0, token)?;
                    all.extend(engine.logits()?);
                }
                all
            } else {
                engine.prefill_logits(&tokens)?
            };
            std::fs::create_dir_all(&out)?;
            npy::write(&out.join("tokens.npy"), "<i4", &[tokens.len()], &tokens)?;
            npy::write(&out.join("logits.npy"), "<f4", &[tokens.len(), logits.len() / tokens.len()], &logits)?;
        }
        Dev::Inspect { model, key: Some(key), .. } => print!("{}", Header::read_part(model)?.str(&key)?),
        Dev::Inspect { model, tensors, key: None } => inspect(&Header::read(model)?, tensors),
        Dev::Render { conversation, think } => {
            let request: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(conversation)?)?;
            let list = |key: &str| request[key].as_array().cloned().unwrap_or_default();
            let messages = list("messages").iter().map(Message::from_json).collect::<Result<Vec<_>>>()?;
            print!("{}", monopoly_qwen4::chat::prompt(&messages, &list("tools"), think)?.text);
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
        println!("{ty:<8} {n:>5} tensors {:>9.2} GiB", bytes as f64 / (1u64 << 30) as f64);
    }
}
