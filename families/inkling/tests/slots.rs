//! Experts of the CPU's layers that are in VRAM too, because they were used lately, change nothing but the speed:
//!
//! `INKLING_MODEL=model.gguf cargo test --release -p beetle-inkling --test slots -- --ignored --nocapture`
//!
//! `CPU_LAYERS=n` leaves the experts of n layers to the CPU instead of 12, and `RECENT=n` gives n MiB to those used
//! lately instead of 2048.

use std::path::Path;

use beetle_core::Gguf;
use beetle_inkling::{Engine, Options};

const N: usize = 48;

fn number(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |n| n.parse().unwrap())
}

/// The logits after the prompt and after each of the tokens that follow: the likeliest, or the given ones.
fn write(engine: &mut Engine, stream: usize, prompt: &[u32], given: Option<&[u32]>) -> (Vec<u32>, Vec<Vec<f32>>) {
    assert!(engine.prefill(stream, prompt, &mut |_| true).unwrap());
    let mut logits = vec![engine.logits().unwrap()];
    let mut tokens = vec![];
    for i in 0..N {
        let last = &logits[i];
        let best = (0..last.len()).max_by(|&a, &b| last[a].total_cmp(&last[b])).unwrap() as u32;
        tokens.push(given.map_or(best, |g| g[i]));
        engine.step(stream, tokens[i]).unwrap();
        logits.push(engine.logits().unwrap());
    }
    (tokens, logits)
}

/// How far the probabilities are apart: the largest difference of one, over all steps.
fn apart(a: &[Vec<f32>], b: &[Vec<f32>]) -> (f64, usize) {
    let probabilities = |l: &[f32]| {
        let most = l.iter().copied().fold(f32::MIN, f32::max);
        let e = l.iter().map(|x| f64::from(x - most).exp()).collect::<Vec<_>>();
        let sum = e.iter().sum::<f64>();
        e.into_iter().map(move |x| x / sum).collect::<Vec<_>>()
    };
    let step = |(a, b): (&Vec<f32>, &Vec<f32>)| {
        let pairs = probabilities(a).into_iter().zip(probabilities(b));
        pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
    };
    let steps = a.iter().zip(b).map(step).collect::<Vec<_>>();
    let most = steps.iter().copied().fold(0.0, f64::max);
    (most, steps.iter().position(|&s| s == most).unwrap())
}

#[test]
#[ignore = "needs a model and a GPU"]
fn slots_change_nothing() {
    let path = std::env::var("INKLING_MODEL").expect("INKLING_MODEL names a GGUF file");
    let layers = number("CPU_LAYERS", 12);
    let load = |cpu_layers, recent| {
        let model = Gguf::open(Path::new(&path)).unwrap();
        let options = Options {
            context: Some(8192),
            streams: 3,
            cpu_layers: Some(cpu_layers),
            recent: Some(recent),
            draft: Some(0),
            ..Options::default()
        };
        Engine::load(model, &options, &mut |_, _| {}).unwrap()
    };
    let long = (0..400).map(|i| format!("{i}. The number {i} comes after {}.\n", i - 1)).collect::<String>();
    let texts = ["The three largest moons of Jupiter are", &long, "Bread is made from flour, water and"];

    let mut engine = load(0, 0);
    let prompts = texts.map(|t| engine.tokenizer().encode_prompt(t, &[]).unwrap());
    let on_the_gpu = [0, 1, 2].map(|i| write(&mut engine, i, &prompts[i], None));
    drop(engine);
    for recent in [0, number("RECENT", 2048) << 20] {
        let mut engine = load(layers, recent);
        println!("{} layers in RAM, {} experts in slots", engine.cpu_layers(), engine.recent_experts());
        assert_eq!(engine.recent_experts() > 0, recent > 0);
        for (i, (prompt, (tokens, expected))) in prompts.iter().zip(&on_the_gpu).enumerate() {
            let (_, logits) = write(&mut engine, i, prompt, Some(tokens));
            let (most, step) = apart(expected, &logits);
            println!("  prompt of {}: probabilities differ by up to {most:.4}, after token {step}", prompt.len());
            assert!(most < 0.1);
        }
    }
}
