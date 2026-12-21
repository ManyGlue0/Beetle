//! `run` and `bench`.

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, ensure};
use monopoly_core::{Gguf, Sampling, Tokenizer};
use monopoly_qwen4::{Engine, Options};

/// Load a model with its progress on the terminal.
pub fn load(model: &Path, options: &Options) -> Result<(Engine, Tokenizer)> {
    let start = Instant::now();
    let model = Gguf::open(model)?;
    let tokenizer = Tokenizer::from_gguf(&model)?;
    let engine = Engine::load(model, options, &mut |done, of| eprint!("\rloading: layer {done} of {of}"))?;
    let seconds = start.elapsed().as_secs_f64();
    eprintln!("\rloaded in {seconds:.1} s, context of {} tokens, {} KV cache", engine.context(), options.kv);
    Ok((engine, tokenizer))
}

/// Continue `prompt` by up to `n` tokens.
pub fn run(engine: &mut Engine, tokenizer: &Tokenizer, prompt: &str, n: usize, sampling: &Sampling) -> Result<()> {
    let mut history = tokenizer.encode_prompt(prompt, &[])?;
    let eos = engine.model().u64("tokenizer.ggml.eos_token_id").ok();
    let prompt_tokens = history.len();
    let start = Instant::now();
    engine.prefill(&history)?;
    let mut token = engine.choose(sampling, &history, 0)?;
    let prefill = start.elapsed().as_secs_f64();
    print!("{prompt}");

    let mut text = Vec::new();
    let start = Instant::now();
    for i in 1..=n {
        if eos == Some(token.into()) {
            break;
        }
        history.push(token);
        text.extend(tokenizer.token_bytes(token));
        print_whole(&mut text)?;
        if i < n {
            engine.step(token)?;
            token = engine.choose(sampling, &history, i as u64)?;
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    println!("{}", String::from_utf8_lossy(&text));
    let steps = (history.len() - prompt_tokens).saturating_sub(1);
    eprintln!(
        "prompt: {prompt_tokens} tokens, {:.1} tok/s; output: {:.1} tok/s",
        prompt_tokens as f64 / prefill,
        steps as f64 / seconds
    );
    Ok(())
}

/// Print the text up to the last whole character: a token can end in the middle of one.
fn print_whole(text: &mut Vec<u8>) -> Result<()> {
    let whole = match std::str::from_utf8(text) {
        Ok(_) => text.len(),
        // bytes that no further byte can complete are printed as they are
        Err(e) if e.error_len().is_some() => text.len(),
        Err(e) => e.valid_up_to(),
    };
    print!("{}", String::from_utf8_lossy(&text[..whole]));
    text.drain(..whole);
    Ok(std::io::stdout().flush()?)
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

/// Measure prompts of the given lengths, each followed by `n` greedy steps.
pub fn bench(engine: &mut Engine, tokenizer: &Tokenizer, prompts: &[usize], n: usize) -> Result<()> {
    engine.wait_ready();
    let titles = ["prompt tok/s", "median tok/s", "best tok/s"].map(|t| format!("{t:>14}")).join(" ");
    println!("{:>8} {titles} {:>12}", "prompt", "ms per step");
    for &length in prompts {
        let prompt = long_prompt(tokenizer, length)?;
        let mut prefill = f64::MAX;
        // the first run allocates the scratch and wakes the GPU up
        for _ in 0..3 {
            engine.reset()?;
            let start = Instant::now();
            engine.prefill(&prompt)?;
            engine.best()?;
            prefill = prefill.min(start.elapsed().as_secs_f64());
        }
        let mut token = engine.best()?;
        // The display uses the GPU too, so the median and the best of short windows say more than the mean.
        let mut windows = Vec::new();
        for _ in 0..n.div_ceil(WINDOW) {
            let start = Instant::now();
            for _ in 0..WINDOW {
                engine.step(token)?;
                token = engine.best()?;
            }
            windows.push(start.elapsed().as_secs_f64() / WINDOW as f64);
        }
        windows.sort_by(f64::total_cmp);
        let (median, best) = (windows[windows.len() / 2], windows[0]);
        let speed = length as f64 / prefill;
        println!("{length:>8} {speed:>14.1} {:>14.1} {:>14.1} {:>12.3}", 1.0 / median, 1.0 / best, median * 1e3);
    }
    Ok(())
}

/// Time every kernel of `steps` decode steps after a prompt of `length` tokens, and of that prompt.
pub fn profile(engine: &mut Engine, tokenizer: &Tokenizer, length: usize, steps: usize) -> Result<()> {
    let prompt = long_prompt(tokenizer, length)?;
    engine.wait_ready();
    engine.prefill(&prompt)?;
    engine.reset()?;
    engine.gpu().profile_start();
    engine.prefill(&prompt)?;
    let times = engine.gpu().profile_stop()?;
    print_profile(&format!("a prompt of {length} tokens"), &times, 1);
    let mut token = engine.best()?;
    engine.gpu().profile_start();
    for _ in 0..steps {
        engine.step(token)?;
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
