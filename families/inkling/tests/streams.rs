//! Several streams at once, and coming back to an earlier prompt:
//!
//! `INKLING_MODEL=model.gguf cargo test --release -p beetle-inkling --test streams -- --ignored --nocapture`
//!
//! `DRAFTER=path` adds a model that guesses tokens, `LORA=file` an adapter, and `CPU_LAYERS=n` leaves the experts of n
//! layers to the CPU, of which `RECENT=n` keeps n MiB in VRAM that were used lately.

use std::path::Path;

use beetle_core::{Gguf, Sampling};
use beetle_inkling::{Engine, Options};
use beetle_runtime::{Input, Model, Row};

const N: usize = 64;

fn row(sampling: &Sampling, stream: usize) -> Row<'_> {
    Row { stream, sampling, allowed: None, aloud: None, most: usize::MAX }
}

fn same(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

#[test]
#[ignore = "needs a model and a GPU"]
fn streams_do_not_disturb_each_other() {
    let path = std::env::var("INKLING_MODEL").expect("INKLING_MODEL names a GGUF file");
    let model = Gguf::open(Path::new(&path)).unwrap();
    let cpu_layers = std::env::var("CPU_LAYERS").ok().map(|n| n.parse().unwrap());
    let recent = std::env::var("RECENT").ok().map(|n| n.parse::<usize>().unwrap() << 20);
    let drafter = std::env::var("DRAFTER").ok().map(Into::into);
    let draft = Some(if drafter.is_some() { 3 } else { 0 });
    let lora = std::env::var("LORA").ok().map(Into::into);
    let (context, streams) = (Some(16384), 3);
    let options = Options { context, streams, cpu_layers, recent, drafter, draft, lora, ..Options::default() };
    let mut engine = Engine::load(model, &options, &mut |_, _| {}).unwrap();
    let greedy = Sampling::GREEDY;

    // the second one is longer than the caches of the layers with a window
    let long = (0..700).map(|i| format!("{i}. The number {i} comes after {}.\n", i - 1)).collect::<String>();
    let texts = ["The three largest moons of Jupiter are", &long, "Bread is made from flour, water and"];
    let prompts = texts.map(|t| Input::from(engine.tokenizer().encode_prompt(t, &[]).unwrap()));
    println!("prompts of {:?} tokens", prompts.each_ref().map(|p| p.len()));

    let mut write = |stream: usize, prompt: &Input, keep: bool| {
        let begun = engine.begin(row(&greedy, stream), prompt, keep, &mut |_| true).unwrap().unwrap();
        let mut out = vec![begun.token];
        while out.len() < N {
            engine.decode(&[row(&greedy, stream)], &mut |_, t| { out.push(t); out.len() < N }).unwrap();
        }
        let drafted = engine.drafted(stream);
        println!("stream {stream}: {} reused, {} of {} guesses right", begun.reused, drafted.accepted, drafted.drafts);
        (begun.reused, out)
    };
    let alone = [0, 1, 2].map(|i| write(i, &prompts[i], true).1);

    // back to the prompt, on another way, and back again
    let mut repeated = vec![];
    for i in 0..3 {
        let mut other = prompts[i].clone();
        other.extend(vec![100, 200, 300].into());
        let (reused, _) = write(i, &other, false);
        assert_eq!(reused, prompts[i].len());
        let (reused, again) = write(i, &prompts[i], true);
        assert_eq!(reused, prompts[i].len());
        repeated.push(again);
    }
    let close = |engine: &mut Engine, i: usize, other: &[u32]| {
        let n = same(&alone[i], other);
        println!("stream {i}: the same for {n} of {N} tokens");
        if n < N {
            // sums in another order may tip a close call, but only that
            let before = [&prompts[i].tokens, &alone[i][..n]].concat();
            engine.begin(row(&greedy, i), &before.into(), false, &mut |_| true).unwrap();
            let logits = engine.logits().unwrap();
            let [a, b] = [alone[i][n], other[n]].map(|t| logits[t as usize]);
            println!("  then {a} against {b}");
            assert!((a - b).abs() < 0.5);
        }
    };
    for (i, again) in repeated.iter().enumerate() {
        // the experts in slots are other ones now, and the GPU rounds differently from the CPU
        assert!(engine.recent_experts() > 0 || *again == alone[i]);
        close(&mut engine, i, again);
    }

    let rows = [2, 0, 1].map(|s| row(&greedy, s));
    let mut together = [0, 1, 2].map(|i| {
        vec![engine.begin(row(&greedy, i), &prompts[i], true, &mut |_| true).unwrap().unwrap().token]
    });
    for _ in 1..N {
        engine.decode(&rows, &mut |i, t| { together[rows[i].stream].push(t); true }).unwrap();
    }
    for (i, text) in together.iter().enumerate() {
        println!("  {:?}", engine.tokenizer().decode(text));
        close(&mut engine, i, text);
    }
}
