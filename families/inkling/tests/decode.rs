//! Continues a text greedily, a token at a time:
//! `INKLING_MODEL=file.gguf cargo test --release -p monopoly-inkling --test decode -- --ignored --nocapture`

use std::time::Instant;

use monopoly_core::{Gguf, Tokenizer};
use monopoly_cuda::Limits;
use monopoly_cuda::sampler::Sampler;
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
    let state = State::new(&gpu, &cfg, KvFormats::default(), 9216, 2).unwrap();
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
}
