//! A small DFlash or DFlash2 with random weights, and the check of an engine that has one.

use std::path::{Path, PathBuf};

use monopoly_core::Value;
use monopoly_engine::{Engine, Network, Options};
use monopoly_runtime::{Model, Row};

use crate::{Build, GREEDY, begin, go_on, leads_to, text};

/// Rows of the drafter's blocks.
pub const BLOCK: usize = 8;

/// Write a drafter for a model with rows of `width` and a vocabulary of `vocabulary`, with a layer that sees a window
/// and one that sees everything. `taps`: the layers of the model whose inputs it reads; `second`: a DFlash2.
pub fn write(path: &Path, width: usize, vocabulary: usize, taps: [i32; 2], second: bool) -> PathBuf {
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const SIZE: usize = 128;
    const FF: usize = 640;
    let mut b = Build::new(6);
    b.file.kv("general.architecture", Value::Str("dflash".into()));
    for (key, v) in [
        ("block_count", 2),
        ("embedding_length", width),
        ("feed_forward_length", FF),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", SIZE),
        ("attention.sliding_window", 40),
        ("block_size", BLOCK),
    ] {
        b.number(&format!("dflash.{key}"), v);
    }
    let sizes = [("conv_kernel_size", 2), ("conv_group_size", 16), ("selector_rank", 256), ("selector_top_k", 16)];
    for (key, v) in sizes.into_iter().filter(|_| second) {
        b.number(&format!("dflash.{key}"), v);
    }
    b.float("dflash.attention.layer_norm_rms_epsilon", 1e-5);
    b.float("dflash.rope.freq_base", 5e5);
    b.file.kv("dflash.attention.sliding_window_pattern", Value::Arr(vec![Value::Bool(true), Value::Bool(false)]));
    b.file.kv("dflash.target_layers", Value::Arr(taps.map(Value::I32).to_vec()));
    b.number("tokenizer.ggml.mask_token_id", 270);

    b.matrix("fc.weight", 2 * width, width, false);
    if second {
        b.matrix("selector_hidden.weight", width, 256, true);
        b.matrix("selector_predecessor.weight", 256, vocabulary, true);
        b.matrix("selector_successor.weight", 256, vocabulary, true);
    }
    b.values("enc.output_norm.weight", &[width], 1.0, 0.1);
    b.values("output_norm.weight", &[width], 1.0, 0.1);
    for l in 0..2 {
        let name = |s: &str| format!("blk.{l}.{s}");
        for part in ["attn", "ffn"] {
            b.values(&name(&format!("{part}_norm.weight")), &[width], 1.0, 0.1);
            if second {
                b.values(&name(&format!("{part}_conv_base")), &[width, 2, 2], 0.5, 0.2);
                b.matrix(&name(&format!("{part}_conv_proj.weight")), width, width / 4, true);
            }
        }
        b.matrix(&name("attn_q.weight"), width, HEADS * SIZE, false);
        b.matrix(&name("attn_k.weight"), width, KV_HEADS * SIZE, false);
        b.matrix(&name("attn_v.weight"), width, KV_HEADS * SIZE, false);
        b.matrix(&name("attn_output.weight"), HEADS * SIZE, width, false);
        b.values(&name("attn_q_norm.weight"), &[SIZE], 1.0, 0.1);
        b.values(&name("attn_k_norm.weight"), &[SIZE], 1.0, 0.1);
        b.matrix(&name("ffn_gate.weight"), width, FF, false);
        b.matrix(&name("ffn_up.weight"), width, FF, false);
        b.matrix(&name("ffn_down.weight"), FF, width, false);
    }
    b.file.write(path).unwrap();
    path.to_owned()
}

/// The drafter in the file `drafter` guesses the same whatever way it got to know the text (rounding can change some,
/// as the candidates of a random model are close to each other), and its guesses do not change what is written.
pub fn drafts<N: Network>(load_with: impl Fn(Options) -> Engine<N>, drafter: &Path, vocabulary: usize) {
    let drafter = || Some(drafter.to_owned());
    let load = |chunk, streams, drafts| {
        load_with(Options { chunk: Some(chunk), streams, drafts, drafter: drafter(), ..Options::default() })
    };
    let prompt = text(150, 11, vocabulary);
    let mut plain = load(16, 1, Some(0));
    let mut written = vec![begin(&mut plain, 0, &prompt).1];
    written.extend(go_on(&mut plain, 0, 30));

    // also with layers in RAM
    let drafts = Some(BLOCK - 1);
    let some = Options { chunk: Some(16), drafts, drafter: drafter(), cpu_layers: Some(2), ..Options::default() };
    let mut e = load(16, 2, drafts);
    let mut drafted = Vec::new();
    for e in [&mut load_with(some), &mut e] {
        begin(e, 0, &prompt);
        // the same text, unless rounding decides between two tokens
        drafted = go_on(e, 0, 30);
        if let Some(i) = (0..30).find(|&i| drafted[i] != written[1 + i]) {
            leads_to(&mut plain, &[&prompt[..], &written[..=i]].concat(), drafted[i]);
        }
    }
    written.truncate(1);
    written.extend(drafted);
    let guesses = e.guesses(0, written[30], BLOCK - 1).unwrap();
    let alike = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(a, b)| a == b).count();
    let same = |other: Vec<u32>| alike(&other, &guesses);
    // all of it as a prompt, in chunks of other sizes
    let all = [&prompt[..], &written[..30]].concat();
    for chunk in [16, 7, 512] {
        let mut e = load(chunk, 1, None);
        leads_to(&mut e, &all, written[30]);
        assert!(same(e.guesses(0, written[30], BLOCK - 1).unwrap()) >= 3, "chunks of {chunk}");
    }
    // the end of it token by token, and together with another stream
    begin(&mut e, 0, &all[..160]);
    for &token in &all[160..] {
        e.step(0, token).unwrap();
    }
    assert!(same(e.guesses(0, written[30], BLOCK - 1).unwrap()) >= 3, "steps");
    begin(&mut e, 0, &prompt);
    begin(&mut e, 1, &text(90, 12, vocabulary));
    for _ in 0..30 {
        e.decode(&[GREEDY, Row { stream: 1, ..GREEDY }], &mut |_, _| true).unwrap();
    }
    let together = e.guesses(0, written[30], BLOCK - 1).unwrap();
    // rounding can have led to another text
    let all = e.read(0).to_vec();
    begin(&mut e, 0, &all);
    assert!(alike(&together, &e.guesses(0, written[30], BLOCK - 1).unwrap()) >= 3, "together");
    // another text leads to other guesses
    begin(&mut e, 0, &text(180, 13, vocabulary));
    assert!(same(e.guesses(0, written[30], BLOCK - 1).unwrap()) < 2);
}
