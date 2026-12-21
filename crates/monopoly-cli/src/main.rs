mod generate;
mod npy;

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Result, ensure};
use clap::{Args, Parser, Subcommand};
use monopoly_core::{Gguf, Header, Sampling, Tokenizer, Value};
use monopoly_cuda::{Gpu, Limits, check};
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
        /// 0 always takes the most likely token
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 20)]
        top_k: u32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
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
    /// Tokens of a prompt to process at once: fewer take less memory, more are faster
    #[arg(long, default_value_t = 1024, value_parser = clap::value_parser!(u32).range(1..=4096))]
    chunk: u32,
    /// Launch every kernel on its own instead of replaying a recorded step
    #[arg(long, hide = true)]
    no_record: bool,
}

impl Load {
    fn options(&self) -> Options {
        Options { context: self.ctx, kv: self.kv, chunk: self.chunk as usize, record: !self.no_record }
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
        Command::Run { load, prompt, n, temperature, top_p, top_k, seed } => {
            let sampling = Sampling { temperature, top_p, top_k, seed, ..Sampling::GREEDY };
            let (mut engine, tokenizer) = generate::load(&load.model, &load.options())?;
            generate::run(&mut engine, &tokenizer, &prompt, n, &sampling)
        }
        Command::Bench { load, prompts, n, profile } => {
            ensure!(!prompts.is_empty() && !prompts.contains(&0), "prompts of 0 tokens");
            let (mut engine, tokenizer) = generate::load(&load.model, &load.options())?;
            if profile {
                return generate::profile(&mut engine, &tokenizer, prompts[0], 8);
            }
            generate::bench(&mut engine, &tokenizer, &prompts, n)
        }
        Command::Dev(command) => dev(command),
    }
}

fn dev(command: Dev) -> Result<()> {
    match command {
        Dev::Logits { load, text, out, n, steps } => {
            let (mut engine, tokenizer) = generate::load(&load.model, &load.options())?;
            let mut tokens = tokenizer.encode_text(&std::fs::read_to_string(text)?)?;
            tokens.truncate(n);
            let logits = if steps {
                let mut all = Vec::new();
                for &token in &tokens {
                    engine.step(token)?;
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
        Dev::Inspect { model, tensors } => inspect(&Header::read(model)?, tensors),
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
