//! `run` and `bench`.

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use monopoly_core::chat::Utf8Stream;
use monopoly_core::{Gguf, Sampling, Tokenizer};
use monopoly_qwen4::{Engine, Options};
use monopoly_runtime::{Input, Model, Row};

/// Load a model with its progress on the terminal.
pub fn load(model: &Path, options: &Options) -> Result<Engine> {
    let start = Instant::now();
    let engine =
        Engine::load(Gguf::open(model)?, options, &mut |done, of| eprint!("\rloading: layer {done} of {of}"))?;
    let seconds = start.elapsed().as_secs_f64();
    let drafts = match engine.drafts() {
        0 => String::new(),
        n => format!(", {n} drafts per pass"),
    };
    let cpu = match engine.cpu_layers() {
        0 => String::new(),
        n => format!(", the experts of {n} layers in RAM"),
    };
    let (context, kv) = (engine.context(), options.kv);
    let images = if engine.images().is_some() { ", takes images" } else { "" };
    eprintln!("\rloaded in {seconds:.1} s, context of {context} tokens, {kv} KV cache{drafts}{cpu}{images}");
    Ok(engine)
}

/// Tokens written after a prompt, and how long everything took.
pub struct Generated {
    pub tokens: usize,
    /// Tokens of the prompt that had to be read.
    pub read: usize,
    pub reading: f64,
    pub writing: f64,
}

impl Generated {
    /// Tokens per second, without the first, which comes with the prompt.
    pub fn speed(&self) -> f64 {
        self.tokens.saturating_sub(1) as f64 / self.writing.max(1e-9)
    }
}

/// Write up to `n` tokens after `prompt`, until the context is full or `each` returns false for a token.
pub fn generate(
    model: &mut dyn Model,
    prompt: &Input,
    sampling: &Sampling,
    n: usize,
    each: &mut dyn FnMut(u32) -> Result<bool>,
) -> Result<Generated> {
    let n = n.min(model.context() + 1 - prompt.len().min(model.context()));
    let row = |most| Row { stream: 0, sampling, allowed: None, most };
    let start = Instant::now();
    let begun = model.begin(row(n.max(1)), prompt, true, &mut |_| true)?.context("the prompt was not read")?;
    let (read, reading) = (prompt.len() - begun.reused, start.elapsed().as_secs_f64());
    let start = Instant::now();
    let mut tokens = 0;
    let mut result = Ok(());
    let mut take = |token| {
        tokens += 1;
        let more = each(token).unwrap_or_else(|e| {
            result = Err(e);
            false
        });
        more && tokens < n
    };
    let mut more = n > 0 && take(begun.token);
    while more {
        let left = model.context() - model.tokens(0).len();
        model.decode(&[row(left)], &mut |_, token| {
            more = take(token);
            more
        })?;
    }
    result?;
    Ok(Generated { tokens, read, reading, writing: start.elapsed().as_secs_f64() })
}

/// Continue `prompt` by up to `n` tokens.
pub fn run(engine: &mut Engine, prompt: &str, n: usize, sampling: &Sampling) -> Result<()> {
    let tokenizer = engine.tokenizer().clone();
    let tokens = tokenizer.encode_prompt(prompt, &[])?.into();
    let eos = engine.model().u64("tokenizer.ggml.eos_token_id").ok();
    print!("{prompt}");
    let mut text = Utf8Stream::default();
    let done = generate(engine, &tokens, sampling, n, &mut |token| {
        if eos == Some(token.into()) {
            return Ok(false);
        }
        print!("{}", text.push(&tokenizer.token_bytes(token)));
        std::io::stdout().flush()?;
        Ok(true)
    })?;
    println!("{}", text.finish());
    let drafted = engine.drafted(0);
    let drafts = match drafted.drafts {
        0 => String::new(),
        n => format!(", {:.0}% of the drafts were right", 100.0 * drafted.accepted as f64 / n as f64),
    };
    eprintln!(
        "prompt: {} tokens, {:.1} tok/s; output: {} tokens, {:.1} tok/s{drafts}",
        done.read,
        done.read as f64 / done.reading,
        done.tokens,
        done.speed()
    );
    Ok(())
}

/// About `n` tokens of prose.
pub fn long_prompt(tokenizer: &Tokenizer, n: usize) -> Result<Vec<u32>> {
    const SENTENCES: [&str; 6] = [
        "The river runs past the old mill, where the miller keeps a ledger of every sack of grain.",
        "In the spring the meadows flood, and the children count the herons standing in the shallows.",
        "A merchant from the coast arrived with salt, copper pots and news of a ship lost near the cape.",
        "The council met in the long hall to decide whether the bridge should be rebuilt in stone.",
        "Each winter the observatory on the hill records the positions of Jupiter's four largest moons.",
        "The baker's daughter wrote the figures in a careful hand: rye, barley, oats and a little wheat.",
    ];
    // every sentence is more than 10 tokens
    let text: String = (0..n / 10 + 1).map(|i| format!("{}. {} ", i + 1, SENTENCES[i % SENTENCES.len()])).collect();
    let mut tokens = tokenizer.encode_text(&text)?;
    ensure!(tokens.len() >= n, "the text has only {} tokens", tokens.len());
    tokens.truncate(n);
    Ok(tokens)
}

const WINDOW: usize = 32;

/// Measure prompts of the given lengths, each followed by `n` greedy steps, and `n` tokens written with drafts.
pub fn bench(engine: &mut Engine, prompts: &[usize], n: usize) -> Result<()> {
    engine.wait_ready();
    let titles = ["prompt tok/s", "median tok/s", "best tok/s"].map(|t| format!("{t:>14}")).join(" ");
    println!("{:>8} {titles} {:>12} {:>12} {:>9}", "prompt", "ms per step", "with drafts", "accepted");
    for &length in prompts {
        let prompt = long_prompt(engine.tokenizer(), length)?;
        let mut prefill = f64::MAX;
        // the first run allocates the scratch and wakes the GPU up
        for _ in 0..3 {
            engine.reset(0)?;
            let start = Instant::now();
            engine.prefill(0, &prompt, &mut |_| true)?;
            engine.best()?;
            prefill = prefill.min(start.elapsed().as_secs_f64());
        }
        let mut token = engine.best()?;
        // The display uses the GPU too, so the median and the best of short windows say more than the mean.
        let mut windows = Vec::new();
        for _ in 0..n.div_ceil(WINDOW) {
            let start = Instant::now();
            for _ in 0..WINDOW {
                engine.step(0, token)?;
                token = engine.best()?;
            }
            windows.push(start.elapsed().as_secs_f64() / WINDOW as f64);
        }
        windows.sort_by(f64::total_cmp);
        let (median, best) = (windows[windows.len() / 2], windows[0]);
        let speed = length as f64 / prefill;
        print!("{length:>8} {speed:>14.1} {:>14.1} {:>14.1} {:>12.3}", 1.0 / median, 1.0 / best, median * 1e3);
        if engine.drafts() == 0 {
            println!();
            continue;
        }
        let done = generate(engine, &prompt.into(), &Sampling::GREEDY, n, &mut |_| Ok(true))?;
        let drafted = engine.drafted(0);
        let accepted = 100.0 * drafted.accepted as f64 / drafted.drafts.max(1) as f64;
        println!(" {:>12.1} {accepted:>8.0}%", done.speed());
    }
    Ok(())
}

/// Time every kernel of `steps` decode steps after a prompt of `length` tokens, and of that prompt.
pub fn profile(engine: &mut Engine, length: usize, steps: usize) -> Result<()> {
    let prompt = long_prompt(engine.tokenizer(), length)?;
    engine.wait_ready();
    engine.prefill(0, &prompt, &mut |_| true)?;
    engine.reset(0)?;
    engine.gpu().profile_start();
    engine.prefill(0, &prompt, &mut |_| true)?;
    let times = engine.gpu().profile_stop()?;
    print_profile(&format!("a prompt of {length} tokens"), &times, 1);
    let mut token = engine.best()?;
    engine.gpu().profile_start();
    for _ in 0..steps {
        engine.step(0, token)?;
        token = engine.best()?;
    }
    let times = engine.gpu().profile_stop()?;
    print_profile("a step", &times, steps);
    Ok(())
}

fn print_profile(what: &str, times: &[monopoly_cuda::KernelTime], runs: usize) {
    let total: f64 = times.iter().map(|k| k.ms).sum();
    let launches: usize = times.iter().map(|k| k.launches).sum();
    println!("\n{what}: {} launches, {:.3} ms in kernels", launches / runs, total / runs as f64);
    for k in times {
        let (ms, share) = (k.ms / runs as f64, 100.0 * k.ms / total);
        println!("{:<28} {:>6} {ms:>9.3} ms {share:>5.1}%", k.kernel, k.launches / runs);
    }
}
