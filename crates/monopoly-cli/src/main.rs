use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use monopoly_core::{Gguf, Header, Tokenizer, Value};
use monopoly_cuda::{Gpu, Limits, check};

/// One inference engine for several families of large models.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Tools for working on Monopoly itself
    #[command(subcommand)]
    Dev(Dev),
}

#[derive(Subcommand)]
enum Dev {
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
    let Command::Dev(command) = Cli::parse().command;
    match command {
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
