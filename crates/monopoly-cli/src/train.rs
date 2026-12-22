//! `train`.

use std::io::IsTerminal;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use monopoly_core::chat::Effort;
use monopoly_core::{Gguf, Header, Tokenizer};
use monopoly_hub::{Dataset, Hub, dataset_id};
use monopoly_runtime::Adapter;
use monopoly_train::{Data, Examples, Training};

use crate::{generate, models};

#[derive(Args)]
pub struct TrainArgs {
    /// The model's name, as `list` shows them, its folder or its GGUF file
    pub model: PathBuf,
    /// What to learn from: files or folders with conversations or texts (.json, .jsonl, .parquet, .txt, .md), or a
    /// dataset on Hugging Face, owner/name
    #[arg(required = true)]
    data: Vec<String>,
    /// The adapter to write; DATA-lora.gguf in this folder if not given
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// Only read the data and show what would be learned
    #[arg(long)]
    dry_run: bool,
    /// Examples to show before the training
    #[arg(long, default_value_t = 2)]
    show: usize,
    /// Subset of a dataset on Hugging Face
    #[arg(long)]
    config: Option<String>,
    /// Split of a dataset on Hugging Face; the one for training if not given
    #[arg(long)]
    split: Option<String>,
    /// Rows to read of each file at most
    #[arg(long)]
    limit: Option<usize>,
    /// Tokens of an example at most; longer ones are cut after an answer. More take more VRAM
    #[arg(long, default_value_t = 2048, value_parser = clap::value_parser!(u32).range(64..))]
    max_len: u32,
    /// The effort to think with that the model is told in the examples; its usual one if not given
    #[arg(long)]
    think: Option<Effort>,
    /// How often to go through the examples; parts are possible
    #[arg(long, default_value_t = 1.0)]
    epochs: f32,
    /// Steps to do, whatever --epochs says
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    steps: Option<u32>,
    /// Examples to learn from in each step
    #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..))]
    batch: u32,
    /// The highest learning rate
    #[arg(long, default_value_t = 2e-4)]
    rate: f32,
    /// How much the adapter can hold
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(1..=256))]
    rank: u32,
    /// The adapter's strength is this divided by the rank; twice the rank if not given
    #[arg(long)]
    alpha: Option<f32>,
    /// Write the adapter also after every so many steps
    #[arg(long, default_value_t = 100)]
    save_every: usize,
    /// Another one takes the examples in another order
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

pub fn train(args: TrainArgs) -> Result<()> {
    let out = args.out.clone().unwrap_or_else(|| adapter_name(&args.data[0]).into());
    ensure!(args.dry_run || !out.exists(), "{} exists already; name another file with --out", out.display());
    ensure!(args.epochs > 0.0 && args.rate > 0.0, "--epochs and --rate have to be above 0");
    let model = Header::read(&args.model)?;
    let family = monopoly_families::of(&model)?;
    let tokenizer = std::sync::Arc::new(Tokenizer::from_gguf(&model)?);
    let chat = family.chat(&model, tokenizer.clone())?;
    let effort = args.think.unwrap_or(chat.default_effort());
    ensure!(chat.efforts().contains(&effort), "this model does not know the effort {effort}");

    let mut files = Vec::new();
    for source in &args.data {
        files.extend(find(source, &args)?);
    }
    let examples = Examples { tokenizer: &tokenizer, chat: &*chat, effort, longest: args.max_len as usize };
    let data = Data::read(&files, args.limit.unwrap_or(usize::MAX), &examples)?;
    print!("{data}");
    let color = std::io::stdout().is_terminal();
    for example in data.some(args.show) {
        println!("\n{}", example.show(color));
    }
    println!();
    ensure!(!data.examples.is_empty(), "there is nothing to learn");
    if args.dry_run {
        return Ok(());
    }

    let rank = args.rank as usize;
    let training = Training {
        adapter: Adapter { rank, scale: args.alpha.unwrap_or(2.0 * rank as f32) / rank as f32 },
        epochs: args.epochs,
        steps: args.steps.map(|n| n as usize),
        batch: args.batch as usize,
        rate: args.rate,
        seed: args.seed,
        name: out.file_stem().unwrap_or_default().to_string_lossy().into_owned(),
        out,
        save_every: args.save_every,
        architecture: model.arch()?.to_owned(),
    };
    monopoly_train::train(data.examples, &training, |longest| {
        let model = Gguf::open(&args.model)?;
        generate::with_progress(|progress| family.trainer(model, training.adapter, longest, progress))
    })
}

/// The files of something to learn from, downloaded if they are on Hugging Face.
fn find(source: &str, args: &TrainArgs) -> Result<Vec<PathBuf>> {
    let path = Path::new(source);
    if path.exists() {
        return monopoly_train::files(path);
    }
    let Some(id) = dataset_id(source) else {
        bail!("there is no {source}; a dataset on Hugging Face is named owner/name");
    };
    // beside the folder for models
    let folder = monopoly_hub::default_folder()?.with_file_name("datasets");
    let hub = Hub::default();
    let dataset = Dataset::find(&hub, &id, args.config.as_deref(), args.split.as_deref(), &folder)?;
    let license = match &dataset.license {
        Some(license) => format!(", license: {license}"),
        None if dataset.offline => String::new(),
        None => ", which names no license".into(),
    };
    println!("dataset   huggingface.co/datasets/{id}{license}");
    for (what, chosen, all) in
        [("subset", &dataset.config, &dataset.configs), ("split", &dataset.split, &dataset.splits)]
    {
        let Some(chosen) = chosen else { continue };
        let others: Vec<&str> = all.iter().filter(|name| *name != chosen).map(String::as_str).collect();
        let others = match others.len() {
            0 => String::new(),
            1..=12 => format!("; there are also {}", others.join(", ")),
            n => format!("; there are {n} more, such as {}", others[..8].join(", ")),
        };
        println!("{what:10}{chosen}{others}");
    }
    if dataset.partial {
        println!("          The hub has only the first part of it in a form to train on.");
    }
    if dataset.offline {
        println!("          The hub does not answer; these are the files of an earlier download.");
    } else {
        models::download(&hub, dataset.repo(), &dataset.files, &dataset.folder).with_context(|| {
            let terms = "; its authors want their terms accepted first, on its page";
            format!("downloading {id}{}", if dataset.gated { terms } else { "" })
        })?;
    }
    Ok(dataset.files.iter().map(|file| dataset.folder.join(&file.path)).collect())
}

/// What an adapter is called if nobody says.
fn adapter_name(source: &str) -> String {
    let last = source.trim_end_matches(['/', '\\']).rsplit(['/', '\\']).next().unwrap_or_default();
    let name = last.trim_start_matches('.').split('.').next().unwrap_or_default();
    let clean = |c: char| if c.is_alphanumeric() || "-_".contains(c) { c } else { '-' };
    let name: String = name.chars().map(clean).collect();
    if name.is_empty() { "adapter.gguf".into() } else { format!("{name}-lora.gguf") }
}

#[cfg(test)]
mod tests {
    use super::adapter_name;

    #[test]
    fn names() {
        assert_eq!(adapter_name("some/my.data.jsonl"), "my-lora.gguf");
        assert_eq!(adapter_name("C:\\my chats\\"), "my-chats-lora.gguf");
        assert_eq!(adapter_name(".."), "adapter.gguf");
    }
}
