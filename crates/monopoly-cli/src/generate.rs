//! `run` and `bench`.

use std::collections::BTreeMap;
use std::io::{IsTerminal, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use monopoly_core::chat::Utf8Stream;
use monopoly_core::{Gguf, Sampling, Tokenizer};
use monopoly_runtime::{Aloud, Engine, Input, Model, Options, Row, Spoken};
use serde_json::Value;

/// Load something with its progress on the terminal.
pub fn with_progress<T>(load: impl FnOnce(&mut dyn FnMut(&str, usize, usize)) -> Result<T>) -> Result<T> {
    let (mut width, shown) = (0, std::io::stderr().is_terminal());
    let loaded = load(&mut |what, done, all| {
        let line = format!("loading: {what} {done} of {all}");
        if shown {
            eprint!("\r{line:width$}");
            width = line.len();
        }
    })?;
    if shown {
        eprint!("\r{:width$}\r", "");
    }
    Ok(loaded)
}

pub fn load(model: &Path, options: &Options) -> Result<Box<dyn Engine>> {
    let start = Instant::now();
    let model = Gguf::open(model)?;
    let engine = with_progress(|progress| monopoly_families::load(model, options, progress))?;
    let drafts = match engine.drafts() {
        0 => String::new(),
        1 => ", 1 draft per pass".to_owned(),
        n => format!(", up to {n} drafts per pass"),
    };
    let (seconds, context) = (start.elapsed().as_secs_f64(), engine.context());
    eprintln!("loaded in {seconds:.1} s, context of {context} tokens, {}{drafts}", engine.summary());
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

/// Write up to `n` tokens after `prompt`, until the context is full or `each` returns false for a token. It also gets
/// what was said with that one, if the answer is to be spoken.
pub fn generate(
    model: &mut dyn Model,
    prompt: &Input,
    sampling: &Sampling,
    aloud: Option<Aloud>,
    n: usize,
    each: &mut dyn FnMut(u32, &Spoken) -> Result<bool>,
) -> Result<Generated> {
    let n = n.min(model.context() + 1 - prompt.len().min(model.context()));
    let row = |most| Row { stream: 0, sampling, allowed: None, aloud, most };
    let start = Instant::now();
    let begun = model.begin(row(n.max(1)), prompt, true, &mut |_| true)?.context("the prompt was not read")?;
    let (read, reading) = (prompt.len() - begun.reused, start.elapsed().as_secs_f64());
    let start = Instant::now();
    let mut tokens = 0;
    let mut result = Ok(());
    let mut take = |token, spoken: &Spoken| {
        tokens += 1;
        let more = each(token, spoken).unwrap_or_else(|e| {
            result = Err(e);
            false
        });
        more && tokens < n
    };
    let mut more = n > 0 && take(begun.token, &model.spoken(0));
    while more {
        let left = model.context() - model.tokens(0).len();
        // what is said can only be asked for after the pass, which gives one token then
        let mut last = None;
        model.decode(&[row(left)], &mut |_, token| {
            if aloud.is_some() {
                last = Some(token);
                return false;
            }
            more = take(token, &Spoken::default());
            more
        })?;
        if let Some(token) = last {
            more = take(token, &model.spoken(0));
        }
    }
    result?;
    Ok(Generated { tokens, read, reading, writing: start.elapsed().as_secs_f64() })
}

/// Continue `prompt` by up to `n` tokens.
pub fn run(engine: &mut dyn Engine, prompt: &str, n: usize, sampling: &Sampling) -> Result<()> {
    let tokenizer = engine.tokenizer().clone();
    let tokens = tokenizer.encode_start(prompt)?.into();
    // the end of the text, or of a turn if the prompt has the format of a conversation
    let mut ends = engine.chat().map_or(Vec::new(), |format| format.markers().ends.clone());
    ends.extend(tokenizer.eos);
    print!("{prompt}");
    let mut text = Utf8Stream::default();
    let done = generate(engine, &tokens, sampling, None, n, &mut |token, _| {
        if ends.contains(&token) {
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
    if let Some(report) = engine.report() {
        eprintln!("{report}");
    }
    engine.remember()
}

/// `n` tokens of prose.
pub fn long_text(tokenizer: &Tokenizer, n: usize) -> Result<String> {
    Ok(tokenizer.decode(&long_prompt(tokenizer, n)?))
}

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

const ONE: Row = Row { stream: 0, sampling: &Sampling::GREEDY, allowed: None, aloud: None, most: 1 };

/// Read a prompt from its start on.
fn read(engine: &mut dyn Engine, prompt: &Input) -> Result<()> {
    engine.reset(0)?;
    engine.begin(ONE, prompt, false, &mut |_| true)?.context("the prompt was not read")?;
    Ok(())
}

/// Measure prompts of the given lengths, each `runs` times and followed by `n` greedy steps, and `n` tokens written
/// with drafts.
pub fn bench(engine: &mut dyn Engine, prompts: &[usize], n: usize, runs: usize) -> Result<()> {
    engine.wait_ready()?;
    engine.report();
    let titles = ["prompt tok/s", "median tok/s", "best tok/s"].map(|t| format!("{t:>14}")).join(" ");
    println!("{:>8} {titles} {:>12} {:>12} {:>9}", "prompt", "ms per step", "with drafts", "accepted");
    let mut reports = Vec::new();
    for &length in prompts {
        let prompt = Input::from(long_prompt(engine.tokenizer(), length)?);
        let mut prefill = f64::MAX;
        // the first run allocates the scratch and wakes the GPU up
        for _ in 0..runs {
            let start = Instant::now();
            read(engine, &prompt)?;
            prefill = prefill.min(start.elapsed().as_secs_f64());
        }
        reports.extend(engine.report().map(|r| format!("{length}, prompt: {r}")));
        // The display uses the GPU too, so the median and the best of short windows say more than the mean.
        let mut windows = Vec::new();
        for at in (0..n).step_by(WINDOW) {
            let steps = WINDOW.min(n - at);
            let start = Instant::now();
            for _ in 0..steps {
                engine.decode(&[ONE], &mut |_, _| true)?;
            }
            windows.push(start.elapsed().as_secs_f64() / steps as f64);
        }
        reports.extend(engine.report().map(|r| format!("{length}, steps: {r}")));
        windows.sort_by(f64::total_cmp);
        let (median, best) = (windows[windows.len() / 2], windows[0]);
        let speed = length as f64 / prefill;
        print!("{length:>8} {speed:>14.1} {:>14.2} {:>14.2} {:>12.3}", 1.0 / median, 1.0 / best, median * 1e3);
        if engine.drafts() == 0 {
            println!();
            continue;
        }
        engine.reset(0)?;
        engine.drafted(0);
        let done = generate(engine, &prompt, &Sampling::GREEDY, None, n, &mut |_, _| Ok(true))?;
        let drafted = engine.drafted(0);
        let accepted = 100.0 * drafted.accepted as f64 / drafted.drafts.max(1) as f64;
        println!(" {:>12.2} {accepted:>8.0}%", done.speed());
        reports.extend(engine.report().map(|r| format!("{length}, with drafts: {r}")));
    }
    for report in reports {
        println!("{report}");
    }
    Ok(())
}

/// What an engine wrote after a prompt, and the best logits before some of the tokens.
pub struct Recording {
    prompt: Vec<u32>,
    output: Vec<u32>,
    /// By the index of the token that was chosen from them.
    logits: BTreeMap<usize, Vec<(u32, f32)>>,
}

impl Recording {
    /// Read JSON with `prompt_tokens`, `output_tokens` and `logits`, a list of `{"position", "logits": [[id, logit]]}`.
    pub fn open(path: &Path) -> Result<Self> {
        let json: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
        let id = |v: &Value| v.as_u64().and_then(|id| u32::try_from(id).ok()).context("a token that is no number");
        let tokens = |key: &str| list(&json[key]).iter().map(id).collect::<Result<Vec<_>>>();
        let mut logits = BTreeMap::new();
        for best in list(&json["logits"]) {
            let position = best["position"].as_u64().context("logits without a position")? as usize;
            let pair = |v: &Value| Ok((id(&v[0])?, v[1].as_f64().context("a logit that is no number")? as f32));
            logits.insert(position, list(&best["logits"]).iter().map(pair).collect::<Result<_>>()?);
        }
        let (prompt, output) = (tokens("prompt_tokens")?, tokens("output_tokens")?);
        ensure!(!prompt.is_empty() && !output.is_empty(), "{} has no prompt or no output", path.display());
        Ok(Self { prompt, output, logits })
    }
}

/// The logits after each of the `last` tokens, of which all but the first are read one by one.
pub fn last_logits(engine: &mut dyn Engine, tokens: &[u32], last: usize) -> Result<Vec<f32>> {
    ensure!(!tokens.is_empty(), "there are no tokens to read");
    engine.wait_ready()?;
    let mut logits = Vec::new();
    for end in tokens.len() - last.clamp(1, tokens.len())..tokens.len() {
        engine.begin(ONE, &tokens[..=end].to_vec().into(), false, &mut |_| true)?.context("not read")?;
        logits.extend(engine.last_logits()?);
    }
    Ok(logits)
}

/// Print the mean loss of the next tokens and how many of them were the best guess, for every `block` tokens.
pub fn loss(engine: &mut dyn Engine, tokens: &[u32], block: usize) -> Result<()> {
    ensure!(tokens.len() > 1, "the text has to have two tokens or more");
    engine.wait_ready()?;
    let logits = engine.all_logits(tokens, false)?;
    let rows: Vec<(f64, bool)> = logits
        .chunks_exact(logits.len() / tokens.len())
        .zip(&tokens[1..])
        .map(|(row, &next)| {
            let most = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = row.iter().map(|&v| f64::from(v - most).exp()).sum();
            (sum.ln() - f64::from(row[next as usize] - most), row[next as usize] == most)
        })
        .collect();
    let line = |rows: &[(f64, bool)]| {
        let n = rows.len() as f64;
        let right = rows.iter().filter(|r| r.1).count() as f64;
        format!("loss {:.3}, right {:.1}%", rows.iter().map(|r| r.0).sum::<f64>() / n, 100.0 * right / n)
    };
    for (i, rows) in rows.chunks(block).enumerate() {
        println!("tokens {:>6} to {:>6}: {}", i * block + 1, i * block + rows.len(), line(rows));
    }
    println!("all: {}", line(&rows));
    Ok(())
}

/// Follow a recording and tell where this engine would have gone on with another token.
pub fn replay(engine: &mut dyn Engine, recording: &Recording) -> Result<()> {
    let Recording { prompt, output, logits } = recording;
    engine.wait_ready()?;
    engine.report();
    let mut tokens = prompt.clone();
    let start = Instant::now();
    let mut next = engine.begin(ONE, &tokens.clone().into(), false, &mut |_| true)?.context("not read")?.token;
    println!("prompt: {:.1} tok/s", prompt.len() as f64 / start.elapsed().as_secs_f64());
    let start = Instant::now();
    let (mut same, mut checking) = (0, 0.0);
    for (i, &wanted) in output.iter().enumerate() {
        let check = Instant::now();
        let known = logits.get(&i);
        if next != wanted || known.is_some() {
            let now = engine.last_logits()?;
            if let Some(best) = known {
                let list = best.iter().map(|&(id, old)| format!("{old:.3} {:+.3}", now[id as usize] - old));
                println!("token {i}: logits {}", list.collect::<Vec<_>>().join(", "));
            }
            if next != wanted {
                let behind = now[next as usize] - now[wanted as usize];
                println!("token {i}: {next} instead of {wanted}, which is {behind:.3} behind");
            }
        }
        checking += check.elapsed().as_secs_f64();
        same += usize::from(next == wanted);
        tokens.push(wanted);
        if i + 1 == output.len() {
            break;
        }
        if next == wanted {
            engine.decode(&[ONE], &mut |_, token| {
                next = token;
                true
            })?;
        } else {
            next = engine.begin(ONE, &tokens.clone().into(), false, &mut |_| true)?.context("not read")?.token;
        }
    }
    let speed = (output.len() - 1) as f64 / (start.elapsed().as_secs_f64() - checking);
    println!("{same} of {} tokens are the same, {speed:.2} tok/s", output.len());
    if let Some(report) = engine.report() {
        println!("{report}");
    }
    Ok(())
}

/// Time every kernel of a prompt of `length` tokens, of `steps` decode steps after it, and of as many with drafts.
pub fn profile(engine: &mut dyn Engine, length: usize, steps: usize) -> Result<()> {
    let prompt = Input::from(long_prompt(engine.tokenizer(), length)?);
    engine.wait_ready()?;
    engine.report();
    read(engine, &prompt)?;
    engine.gpu().profile_start();
    read(engine, &prompt)?;
    let times = engine.gpu().profile_stop()?;
    print_profile(&format!("a prompt of {length} tokens"), &times, 1);
    engine.gpu().profile_start();
    for _ in 0..steps {
        engine.decode(&[ONE], &mut |_, _| true)?;
    }
    let times = engine.gpu().profile_stop()?;
    print_profile("a step", &times, steps);
    if engine.drafts() > 0 {
        engine.drafted(0);
        engine.gpu().profile_start();
        for _ in 0..steps {
            engine.decode(&[Row { most: usize::MAX, ..ONE }], &mut |_, _| true)?;
        }
        let times = engine.gpu().profile_stop()?;
        print_profile("drafts and the pass that checks them", &times, engine.drafted(0).passes.max(1));
    }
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
