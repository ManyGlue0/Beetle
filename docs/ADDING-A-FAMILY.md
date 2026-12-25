# Adding a family

A family is a set of models with the same structure, run by one crate in `families/`. Everything around the forward
pass is there already: files, tokenizer, planner, server, chat, downloads. A family brings the forward pass, how the
model writes conversations, and what it needs in memory. Five lines elsewhere make it known. More changes only if the
model needs something the core does not know, such as a tokenizer or a weight format, or shares a part with another
family: that part then moves to the core.

A model whose `general.architecture` is already in `FAMILIES` (`crates/beetle-families`) needs none of this: it runs
by path, and gets a short name with a line in the catalogue ([step 8](#8-a-name-to-download-it-by)).

[DESIGN.md](DESIGN.md) says why things are as they are. The families differ in what they are an example of:

| crate | look there for |
|---|---|
| `families/deepseek` | the plainest engine: no recorded graphs, no drafts, everything in the order of the steps below |
| `families/glm` | experts from the disk with drafts, kernels compiled and linked in two steps |
| `families/qwen4` | recorded graphs, experts in all three places, images, drafts, parallel requests |
| `families/muse` | a dense model on the shared engine, with a drafter in a file of its own: the least there is to write |
| `families/qwen35` | the same with recurrent layers and a head that drafts |
| `families/inkling` | layers that run several times, separate drafters, LoRA, training |

## 0. Know the model

Before any code, look at a real file:

```
beetle dev inspect model.gguf --tensors     # metadata, names, shapes and formats of the tensors
beetle dev codecs model.gguf                # every tensor decodes the same on the CPU and the GPU
beetle dev tokenize model.gguf text.txt     # fails if the tokenizer is not known yet
beetle dev inspect model.gguf --key tokenizer.chat_template
```

Then find something to compare with: the engine the family comes from, llama.cpp, or the authors' code. Write down its
logits and its greedy text for a short and for a long prompt first. Without them there is no telling a bug from
rounding.

llama.cpp is a reference for most models. Its `llama-server` takes token ids as the prompt and tells how likely the next
ones are (`/completion` with `n_predict` 1 and `n_probs`), so the two can be compared after each token of a text. Its
source for the architecture also shows where the file's names and the usual ones differ.

**Look for what is there already.** A new model often shares parts with one that Beetle runs. These are in the core
because two families use them:

| | |
|---|---|
| `beetle_cuda::gated` | gated DeltaNets and gated attention, with their states and rope |
| `beetle_cuda::kv` | formats of a KV cache |
| `beetle_engine` | everything around the layers of a model that fits in VRAM: [see below](#a-model-that-fits-in-vram) |
| `beetle_cuda::attention` | attention with fewer KV heads than queries, windows, norms and a gate, for prompts, single tokens and streams |
| `beetle_cuda::shortconv` | short convolutions over the last few tokens |
| `beetle_engine::experts` | feed-forward blocks with routed experts, all in VRAM |
| `beetle_vision` | image encoders: a new one is usually a new `Kind` in `kinds.rs`, and a small random one in `tiny.rs` for its test; `tiles.rs` cuts large pictures up |
| `beetle_runtime::TagParser`, `function_tags` | answers with `<think>`, and calls as `<function=...>` |
| `beetle_runtime::Rarity`, `Pace` | which part of the vocabulary to draft from, and how many drafts pay |

If another family has a kernel, a format or a piece of host code that the new one needs, move it there first, check that
the other family's tests and speed are as before, and commit that alone. A family never depends on another.

**An image encoder that is not known** is mostly answers to the questions that the fields of `Kind` ask: how pictures are
resized and their values scaled, how positions enter (tables, rotations, or both), how many patches make a token and
whether they are joined or averaged, and which norms and activations there are. Compare its output with llama.cpp's before
anything else, on the CPU too: its GPU version can be the less exact one.

**A tokenizer that is not known** is a new entry in `PRE_TOKENIZERS` in `crates/beetle-core/src/tokenizer.rs`: the
names `tokenizer.ggml.pre` has, llama.cpp's split patterns for them, and whether a piece that is a token itself is taken
whole. There is byte-level BPE (`tokenizer.ggml.model` = `gpt2`), and Gemma's, which merges characters and falls back to
bytes (`gemma4`). A family whose texts start with a token although the file does not say so belongs in `STARTED` too.

**A weight format that is not known** has to be added to `codecs.rs` in `beetle-core` and to `codecs.cuh` in
`beetle-cuda`. `cargo test` compares the two.

## A model that fits in VRAM

Dense models need steps 3 to 5 only for their layers: `beetle-engine` loads and plans, reads prompts in chunks, writes
for several streams, records passes, checks drafts, places images and adds LoRA adapters. The family says what is
different, in two traits:

- **`Config`**: `from_gguf` reads and checks the numbers. `shape` tells the engine the sizes, what each layer remembers of a
  stream (`Memory::Rows` for keys and values, with a window or without; `Memory::Changing` for a state that cannot be
  taken back) and the rope tables. `scratch` lists the room a layer needs between its kernels.
- **`Network`**: `load` makes the layers with a `Loader`, which knows the usual names of tensors (`attention`,
  `feed_forward`, `trunk`). `layer` takes the tokens of a `Pass` through layer `l`, from the sums in `b.h` to an output in
  `b.y`. The output stays pending: the next norm adds it, as `after` says, because it reads the sums anyway. `Pass` has the
  parts most layers are made of: `norm`, `attention`, `feed_forward`. Start a layer with `enter` instead of `norm` if a
  drafter reads the sums between layers.

Then:

- **Images:** the token for a part of an image as `Network::IMAGE`, and `place_images` if positions depend on images.
- **Sounds:** the token for a part of a sound as `Network::SOUND`, and `ChatFormat::sounds`. The encoders are in
  `crates/beetle-vision/src/hearing.rs`; what differs between them is a `Kind`.
- **Videos:** the encoder's `Kind` says which frames are looked at, how large they are and whether two become one, and a
  `Viewer` in the chat format says what is written between them (`families/gemma`).
- **Speech:** the tokens that say when text and speech follow as `Network::SPEECH`, and `ChatFormat::speaker` for the prompts,
  voices and languages (`families/lfm/src/speech.rs`). The part that makes codes from the model's output and sound from the
  codes is in `crates/beetle-vision/src/speaking.rs`.
- **Drafts:** `drafter_shape` and `drafter`. A head that guesses one token after the other is a `Chain`; a DFlash or DFlash2 file,
  which guesses a block at once, is a `DFlash`, and `dflash::beside` finds it next to the model; the tests have
  a small one in `beetle_testing::dflash`. Anything else implements `Drafter`.
- **Experts:** `Loader::experts` and `Pass::experts` in place of the feed-forward block (`families/lfm`).
- **Decisions**, if the model scores answers instead of writing: `ChatFormat::decisions` returns what turns a request into
  prompts and scores into answers. `Config::both_ways` tells that tokens see those after them too, and
  `Config::shared_apart` that images and sounds do not see the text. A model with a part of its own for the scores makes
  them in `Network::scores`.
- **Adapters:** nothing, as long as matrices are loaded by the `Loader` and multiplied by `Step::product` or `products`.
- **Layers in RAM:** what `Loader::feed_forward` and `Loader::experts` load can stay in RAM for the CPU, and
  `Pass::feed_forward` and `Pass::experts` see to it. The family only lists `cpu-layers` among its options.
- **Experts on the SSD:** `Family::streamed` names them; see step 4.
- **Tests:** `beetle-testing` writes small models with `Build` and has what all families check, such as `adapters`,
  `on_the_disk`, `on_the_cpu`, `halves`, `hearing` and `speaking`.

`families/muse/src/model.rs` shows all of it. Steps 1, 2 and 6 to 9 are the same as for any family.

## 1. The crate

The workspace takes every folder in `families/` as a member. Copy `Cargo.toml` from `families/deepseek`, without
`beetle-store` and `beetle-cpu` if no experts leave the VRAM. `build.rs` is one line:

| | |
|---|---|
| `beetle_nvcc::build()` | the usual one: fast math, every `kernels/*.cu` a program of its own |
| `beetle_nvcc::build_exact()` | without fast math, if the logits have to match an engine that is built so |
| `beetle_nvcc::build_linked()` | compile and link apart, which gives large kernels more registers |

It compiles `kernels/*.cu` and writes a `KERNELS` constant, which `lib.rs` includes and opens the GPU with:

```rust
pub fn gpu(limits: beetle_cuda::Limits) -> anyhow::Result<beetle_cuda::Gpu> {
    beetle_cuda::Gpu::new(0, KERNELS, limits)
}

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
```

The shared kernels are always loaded too. Kernels are `extern "C" __global__` functions with a prefix of the family's
own, since all names share one table. They can include the shared `common.cuh`, `codecs.cuh` and `matmul.cuh`.

The files most families have, in the order to write them:

| file | |
|---|---|
| `config.rs` | the numbers from the metadata |
| `weights.rs` | tensors to the GPU |
| `state.rs` | what a stream remembers, and the buffers of a pass |
| `kernels/*.cu`, `pass.rs` | tokens through the layers |
| `engine.rs` | load, plan, read, logits, choose |
| `stream.rs` | the `Model` trait: prompts, what is reused of them, writing |
| `chat.rs` | the `ChatFormat` trait |
| `family.rs` | the `Family` and `Engine` traits |

## 2. Config and weights

`Config::from_gguf(&Header)` reads the numbers with `model.u64(key)` and `f64`, which name a key that is missing. Check
here what the code takes for granted, such as multiples of 32: a variant of the model then fails with a sentence, not
with nonsense. It must not need the tensors' data, because `beetle plan` has only the header.

`Matrix::load(gpu, model, tensor)` in `beetle_cuda::ops` puts a tensor on the GPU in the file's own format. After each
layer call `model.release(tensor)` for what was uploaded, or the file stays in RAM. A table that a pass takes a few rows
from, such as embeddings, can stay in RAM with `Matrix::pin`.

A function that tells how much VRAM the weights take, from the header alone, belongs beside the one that loads them, and
so for the state and the buffers: the planner needs them.

## 3. The pass

A pass takes some tokens of some streams through all layers. A prompt is a pass per chunk of one stream; writing is a
pass with one token of each stream that writes. Write one that can do both. A second one, fused and recorded, for single
tokens can come later if it is worth it.

What `beetle_cuda` has for it:

| | |
|---|---|
| `ops::matvec`, `matvecs` | weights times one token |
| `ops::matmul` | quantized weights times a batch; `matmul_float` for float weights |
| `ops::Q8`, `Q8Buf` | activations as 8-bit integers, 32 to a scale, which all quantized weights are multiplied with |
| `ops::gather_rows` | rows of a table, such as embeddings |
| `ops::experts`, `matmul_experts`, `GroupBuf` | routed experts of one token, and of a batch |
| `sampler::Sampler` | `greedy` and `draw`, on the GPU |
| `Gpu::launch(name, grid, block, args![..])` | any kernel; the number and sizes of the arguments are checked |
| `Gpu::record`, `replay` | a pass as one CUDA graph; nothing in it may allocate, read or write from the host |
| `PerStream` | a buffer with a part for each stream |

Norms, attention and what else a model has of its own are the family's kernels.

What has cost time before:

- Quantized products read `Q8` activations, float ones read the f32 values. A file can mix both in one layer.
- `Gpu::alloc` clears memory, in order with the launches.
- Every thread of a block has to get to a `block_sum`, also those past the end of a row. One that has returned leaves its
  part of the shared memory as it was, and the sum is sometimes wrong and sometimes NaN.
- Fast math changes the last bit. Where activations are rounded to 8 bits afterwards, that shows in the logits.
- Leave some 800 MiB of VRAM free. Windows moves memory out to RAM before the GPU is full, and everything gets slow
  without an error.
- `beetle bench <model> --profile` lists the time of each kernel, for a prompt, for a step and for a pass with drafts.

## 4. The engine and the planner

`Family::plan` answers from a `Header`, before anything is loaded, and `load` uses the same function. It fills in a
`Footprint` (`crates/beetle-runtime/src/plan.rs`) and calls `footprint.plan(&wishes, free)`:

- `rest(context, chunk, head)`: the bytes of VRAM of everything but the routed experts: weights, state, buffers.
- `experts`: the bytes of the routed experts of each layer, or of the feed-forward block for a dense model.
- `places`: where the family can have them: `Gpu`, `Cpu`, `Disk`. The shared engine knows all three; a family on it only
  has to name its tensors with experts in `Family::streamed`, with `beetle_engine::expert_names`.
- `keep_head`: whether drafting still pays when layers are on the CPU, as for dense models.
- `recent`: whether experts of layers in RAM that were used lately can be in VRAM too, in the slots of
  `beetle_cuda::recent`. The shared engine sees to it; a family with an engine of its own uses `beetle_cuda::kept`.
- `chunks`: how many tokens of a prompt to process at once, and a smaller number for when room is short.
- `long_chunks`: larger numbers for experts on the SSD, where a prompt reads faster the more of it shares a read. One is
  taken if it leaves most of the VRAM for experts.
- `longest`: the most tokens a context can have.

The plan says how long a context there is room for, what chunk to take, and where each layer's experts go.

`load` then opens the GPU with a budget (`Limits`), plans, loads weights and allocates everything a pass needs. Nothing
is allocated later.

## 5. Streams

`Model` (`crates/beetle-runtime/src/model.rs`) is what the server and the terminal use. A stream is a sequence of
tokens with a state of its own. `begin` makes a prompt the sequence of a stream, reading only what is new, and chooses
the token after it. `decode` reads the last chosen token of several streams and chooses the next ones.

What to get right:

- The token that `begin` or `decode` returned has not been read yet. The stream keeps it, and the next `decode` reads it.
- `reusable` must tell what `begin` would do, since the server chooses a stream by it.
- After a prompt whose start is known, the logits after the last token are needed even if every token of it is.
- What only grows by position, such as a KV cache, can be cut back to any length. Recurrent state and windows cannot:
  for a prompt with `keep`, store a copy to come back to. Look at how the template writes the end of the prompt once the
  answer is in the conversation. If it leaves out the `<think>` a prompt ends with, a copy from after it never fits, and
  every question reads the whole conversation again: take the copy from before it (`stays` in `families/qwen35`).
- When a pass fails halfway, forget the stream. Some layers have read a token that others have not.
- If `reading` returns false, stop and return `None`. The tokens read so far stay valid.
- A grammar gives `row.allowed`, a bit for each token. `sample_allowed` in `beetle-core` chooses with it.

## 6. The chat format

`ChatFormat` (`crates/beetle-runtime/src/chat.rs`) writes prompts and reads answers. The model's own chat template is
the reference: render some conversations with it (a system message, tools, a tool's answer, several turns, reasoning on
and off), and compare with `beetle dev render`.

`Family::chat` gets the file's header, because the format can depend on the version of a model. Qwen3.5 and 3.8 have the
same architecture and different templates; `families/qwen35` tells them apart by what the template in the file contains.

- Build a prompt with `Prompt::format` for the template's text and `Prompt::words` for what people wrote. Only the first
  can contain special tokens, so nobody can write one into a message.
- `Markers` are the tokens around reasoning, answers and tool calls, several in a row where the format has no single one.
  The server uses them to limit reasoning and for grammars. `may_think` is for models that open the reasoning themselves
  or leave it out: a grammar has to begin at once if they do. `calls` tells how a call can start, if there is more than one
  way.
- `next_turn` is what follows an answer the model has just written. Together with the tokens it wrote it must read like
  what the template gives, or the prompt cache has nothing to reuse.
- `opened` tells whether a prompt already opens the reasoning, for models that otherwise do that themselves. `parser` gets
  that, and then begins inside it.
- `TagParser` in `tags.rs` reads answers with `<think>` and tool calls in XML.

## 7. The family

`Family` has the name, the architectures, `plan`, `load` and `chat`. `options` lists the flags it knows of those that
not every family has; all others are refused with an error, so list only what works. Flags every family gets, such as
`--draft`, it has to refuse itself if they mean nothing to it. `Engine` is mostly getters; `all_logits` and
`last_logits` are for `beetle dev` and for tests.

To make it known:

1. `Cargo.toml` of the workspace: the crate among `[workspace.dependencies]`.
2. `crates/beetle-families/Cargo.toml`: the dependency.
3. `crates/beetle-families/src/lib.rs`: a line in `FAMILIES`.

## 8. A name to download it by

4. A line in `CATALOGUE` in `crates/beetle-hub/src/catalogue.rs`: the short name, the repository on Hugging Face, what
   the names of the files start with, the quantization to take by default, and the image encoder's file.
5. The family in the README's table.

`beetle pull <name> --dry-run` shows what it would download. On a large card that is a larger file than the usual one, so try
that one too: the largest have some matrices in F16 or BF16, and so do small ones made with GSQ and RCO.
`Loader::quantized` turns those into Q8_0 where the kernels need it. If the family cannot read some format,
`Family::reads` has to say so, and `pull` passes over such files. `Family::drafter` knows the names of files with
drafters, so that `pull` takes one along from repositories that are not in the catalogue.

## 9. Tests

In the order in which they help:

1. **Kernels** against a plain Rust version of the same sums, on random data (`families/deepseek/tests/kernels.rs`).
2. **The engine against itself**, on a small model with random weights that the test writes with
   `beetle_core::Writer` (`families/deepseek/tests/engine.rs`). A prompt in one chunk, in several and token by token;
   several streams together and each alone; a prompt after another one with the same start; drafts and none. All must
   give the same tokens, and logits that differ by rounding only. Rounding is not small here: products round their input
   to 8 bits, which turns a different last bit into differences of up to 4% of the largest logit on a small random model,
   and the tokens change at near-ties. So measure before setting a tolerance, and look at the two best logits before
   blaming rounding. A NaN, or a result that changes from run to run, is a bug. Give parameters values they could have:
   with a positive `ssm_a` a DeltaNet's state grows without end.
3. **The real model against the reference**: `beetle dev logits model.gguf text.txt out` writes the logits after each
   token as `.npy`, with `--steps` token by token. Compare the top token, and the largest and the mean difference. A
   long prompt finds what a short one does not, such as windows and positions beyond the first chunk;
   `--last 24` writes only the last 24, since all of them take a lot of room. Take plain text or the model's own answers:
   many models foresee a user's words badly, and there every rounding shows. `beetle dev loss` tells how well a model
   foresees a text, which also finds a mistake that both engines make.
4. **Greedy text** of a few hundred tokens: `beetle run model.gguf "..." -n 300 --temperature 0`. Where it leaves the
   reference's, the two best logits have to be close.
5. **The programs**: `chat` over several turns, `serve` with tools, JSON output and `--parallel`.

Tests 1 and 2 run with `cargo test` and need a GPU but no files. Speeds and differences measured with 3 and 4 go into
[PORTS.md](PORTS.md).
