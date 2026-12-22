//! Continues a text greedily, and processes prompts in chunks:
//! `INKLING_MODEL=file.gguf cargo test --release -p monopoly-inkling --test decode -- --ignored --nocapture`

use std::time::Instant;

use monopoly_core::{Gguf, Tokenizer};
use monopoly_cuda::Limits;
use monopoly_cuda::sampler::Sampler;
use monopoly_inkling::chunk::{Chunk, Room};
use monopoly_inkling::decode::Step;
use monopoly_inkling::kv::KvFormats;
use monopoly_inkling::state::{Scratch, State};
use monopoly_inkling::{Config, Weights};
use monopoly_runtime::Place;

const PROMPT: &str = "The three largest moons of Jupiter are";
const TOKENS: usize = 128;

#[test]
#[ignore = "needs a model and a GPU"]
fn continues_a_text() {
    let model = Gguf::open(std::env::var("INKLING_MODEL").unwrap()).unwrap();
    let cfg = Config::from_gguf(&model).unwrap();
    let tokenizer = Tokenizer::from_gguf(&model).unwrap();
    let gpu = monopoly_inkling::gpu(Limits::default()).unwrap();
    let weights = Weights::load(&gpu, &model, &cfg, &vec![Place::Gpu; cfg.n_layer], &mut |_| ()).unwrap();
    let state = State::new(&gpu, &cfg, KvFormats::default(), 9216, 3).unwrap();
    let scratch = Scratch::new(&gpu, &cfg).unwrap();
    println!("{} blocks for the experts, {} splits", scratch.expert_blocks, scratch.splits);
    let sampler = Sampler::new(&gpu).unwrap();
    let (step, out) = (gpu.alloc(16).unwrap(), gpu.alloc(4).unwrap());
    let next = Some((step.ptr, step.at(4)));
    let prompt = tokenizer.encode_prompt(PROMPT, &[]).unwrap();
    println!("prompt: {prompt:?}");

    let mut texts = Vec::new();
    // each launch by itself, then recorded
    for stream in 0..2 {
        let pass =
            Step { gpu: &gpu, cfg: &cfg, weights: &weights, state: &state, b: &scratch, stream, token: step.ptr };
        let all = || {
            pass.run()?;
            sampler.greedy(&gpu, scratch.logits.ptr, cfg.n_tokens, out.ptr, next)
        };
        let graph = (stream == 1).then(|| gpu.record(all).unwrap());
        let run = || graph.as_ref().map_or_else(all, |g| gpu.replay(g)).unwrap();
        for (i, &token) in prompt.iter().enumerate() {
            gpu.write(step.ptr, &[token as i32, i as i32]).unwrap();
            run();
        }
        let mut tokens: Vec<i32> = gpu.read(out.ptr, 1).unwrap();
        let start = Instant::now();
        for _ in 1..TOKENS {
            run();
            tokens.extend(gpu.read::<i32>(out.ptr, 1).unwrap());
        }
        println!("{:.1} tokens/s", (TOKENS - 1) as f32 / start.elapsed().as_secs_f32());
        texts.push(tokenizer.decode(&tokens.iter().map(|&t| t as u32).collect::<Vec<_>>()));
    }
    println!("{}", texts[0]);
    assert_eq!(texts[0], texts[1]);

    // the prompt in chunks, whose arithmetic differs in the last bits
    let room = Room::new(&gpu, &cfg, &scratch).unwrap();
    let stream = 2;
    let chunk = |state: &State, tokens: &[u32], position| {
        room.set(&gpu, tokens, position).unwrap();
        let (gpu, cfg, weights, b, n) = (&gpu, &cfg, &weights, &room, tokens.len());
        Chunk { gpu, cfg, weights, state, b, n, stream, streams: None, history: None, taps: None }.run().unwrap();
    };
    let one = |state: &State, token: u32, position: usize| {
        gpu.write(step.ptr, &[token as i32, position as i32]).unwrap();
        let (gpu, cfg, weights, b, token) = (&gpu, &cfg, &weights, &scratch, step.ptr);
        Step { gpu, cfg, weights, state, b, stream, token }.run().unwrap();
    };
    let greedy = || sampler.greedy(&gpu, scratch.logits.ptr, cfg.n_tokens, out.ptr, None).unwrap();
    let last = prompt.len() - 1;
    chunk(&state, &prompt[..last], 0);
    one(&state, prompt[last], last);
    let mut tokens = Vec::new();
    for i in 0..TOKENS {
        greedy();
        let token = gpu.read::<i32>(out.ptr, 1).unwrap()[0] as u32;
        tokens.push(token);
        one(&state, token, last + 1 + i);
    }
    println!("prompt in a chunk: {}", tokenizer.decode(&tokens));

    // chunks of every size there is a kernel for give nearly the logits of single tokens
    let text = tokenizer.encode_prompt(&texts[0], &[]).unwrap();
    let after = |sizes: &[usize]| -> Vec<f32> {
        let state = State::new(&gpu, &cfg, KvFormats::default(), 4096, 3).unwrap();
        let (mut at, mut sizes, last) = (0, sizes.iter().cycle(), text.len() - 1);
        while at < last {
            let n = (*sizes.next().unwrap()).min(last - at);
            if n == 0 {
                one(&state, text[at], at);
                at += 1;
            } else {
                chunk(&state, &text[at..at + n], at);
                at += n;
            }
        }
        one(&state, text[last], last);
        gpu.read(scratch.logits.ptr, cfg.n_tokens).unwrap()
    };
    let expected = after(&[0]);
    for sizes in [&[1][..], &[2, 4], &[5, 6], &[7, 8], &[9, 16], &[17, 30], &[500]] {
        let got = after(sizes);
        let (mut dot, mut a, mut b, mut most) = (0f64, 0f64, 0f64, 0f32);
        for (&x, &y) in expected.iter().zip(&got) {
            (dot, a, b) = (dot + (x * y) as f64, a + (x * x) as f64, b + (y * y) as f64);
            most = most.max((x - y).abs());
        }
        let similar = dot / (a * b).sqrt();
        println!("chunks of {sizes:?}: similarity {similar:.6}, largest difference {most:.3}");
        assert!(similar > 0.99);
    }

    // speed
    let long: Vec<u32> = (0..8192).map(|i| text[i % text.len()]).collect();
    for _ in 0..3 {
        gpu.sync().unwrap();
        let start = Instant::now();
        for (i, tokens) in long.chunks(2048).enumerate() {
            chunk(&state, tokens, i * 2048);
        }
        gpu.sync().unwrap();
        println!("prompt: {:.0} tokens/s", long.len() as f32 / start.elapsed().as_secs_f32());
    }
}
