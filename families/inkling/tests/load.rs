//! Loads a real model: `INKLING_MODEL=file.gguf cargo test --release -p beetle-inkling -- --ignored`

use std::time::Instant;

use beetle_core::Gguf;
use beetle_cuda::Limits;
use beetle_inkling::{Config, Weights};
use beetle_runtime::Place;

#[test]
#[ignore = "needs a model and a GPU"]
fn loads_the_weights() {
    let model = Gguf::open(std::env::var("INKLING_MODEL").unwrap()).unwrap();
    let cfg = Config::from_gguf(&model).unwrap();
    let gpu = beetle_inkling::gpu(Limits::default()).unwrap();
    let start = Instant::now();
    let weights = Weights::load(&gpu, &model, &cfg, (&vec![Place::Gpu; cfg.n_layer], 0), &mut |_| ()).unwrap();
    gpu.sync().unwrap();
    println!("{} layers in {:.1} s, {} free", weights.layers.len(), start.elapsed().as_secs_f32(), gpu.free_vram().unwrap());
}
