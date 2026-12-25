# Beetle: design

One inference engine for many model families. It replaces FlashQwen, InklingEngine, GLM-SSD and DeepSeek-SSD, and
makes adding a family a matter of writing one crate instead of one engine.

Status: all milestones are done but the release itself. The four ported families are as fast as in their engines, and those
written for Beetle are measured against llama.cpp ([PORTS.md](PORTS.md), [PERFORMANCE.md](PERFORMANCE.md)).
Sections marked **open** are not decided yet.

## Decisions

| | |
|---|---|
| Adding a model | a shared core plus one crate per family, with its own fused kernels where speed needs them |
| Speed | a family counts as ported when it is within 2-3% of the original engine's speed and memory use |
| Correctness | same greedy tokens as the original on a fixed prompt set (near-ties excepted); logits within the original's own margin against llama.cpp |
| Language | Rust host, CUDA kernels |
| Placement | GPU, CPU and SSD for every MoE family, chosen by one automatic planner |
| Platforms | Windows and Linux, NVIDIA |
| Port order | Qwen4, GLM-5.3-Flash, Inkling 2, DeepSeek V4 Flash |
| Features | OpenAI-compatible server, reasoning, tool calls, prompt cache, speculative decoding, images, parallel requests, LoRA, training |
| Later models | new versions of these families, other large MoE models, small dense models |
| Old engines | archived with a link here, each once its family has matched it |
| Release | no target; the repo is worked on in milestones |

## What the four engines have in common

| | FlashQwen | InklingEngine | GLM-SSD | DeepSeek-SSD |
|---|---|---|---|---|
| Host | Rust | Rust | Rust | C++17 |
| Kernel launch | driver API, embedded fatbin, CUDA graphs | same | CUDA runtime, statically linked | CUDA runtime |
| Experts live in | VRAM, some layers in RAM | VRAM, some layers in RAM | SSD, cached in RAM and VRAM | SSD, cached in VRAM (RAM optional) |
| Experts run on | GPU, or CPU per layer | GPU, or CPU per layer | GPU | GPU |
| Routing decided by | GPU | GPU | CPU, one sync per layer | CPU |
| Token mixers | Gated DeltaNet, sparse attention | relative-bias attention with short convs | KDA, sparse MLA | compressed KV plus a sliding window |
| Residual | 4 hyper-connection streams | depth attention, looped layers | hyper-connections | hyper-connections |
| Drafting | MTP | DFlash2, DSpark | MTP | none |
| Parallel requests | 8 | 8 | 1 | 1 |

FlashQwen started from InklingEngine, and it shows: the codebook tables are identical, and the tokenizer, GGUF reader,
codecs and build script are 85-96% the same. Everything below the model is therefore shareable. The forward passes
have almost nothing in common, and that is where the speed comes from.

So the line is drawn there: **the core owns everything around the forward pass, a family owns the forward pass.**
There is no graph of generic layers, because the fast paths fuse across layer boundaries (FlashQwen folds the MoE sum
and the pending residual into the next layer's norm).

## Crates

```
crates/
  beetle-core      GGUF, tokenizer, quant codecs and tables, chat types, sampling rules. No GPU.
  beetle-cuda      driver API wrapper: buffers, streams, events, graphs, memory budgets, profiling.
                     The shared kernels: codecs, matvec, matmul, norms, sampling, KV formats.
  beetle-nvcc      build-script helper that compiles a crate's kernels.
  beetle-cpu       feed-forward blocks and experts on the CPU: products of rows, a thread pool. No GPU.
  beetle-store     experts in VRAM, in RAM and on the SSD: packed files, direct reads, what to keep where.
  beetle-runtime   planner, generation loop, prompt cache, parallel streams, speculative decoding,
                     the traits a family implements.
  beetle-server    the OpenAI-compatible API, structured output, access rules.
  beetle-engine    the engine of families that keep everything in VRAM: loading, streams, prompts, recorded
                     passes, drafts and adapters. A family brings its sizes and its layers.
  beetle-vision    the encoders of images, videos and sound, with a description of what sets each apart, and the
                     voices of models that speak.
  beetle-hub       model catalogue, downloads of models and datasets, local model lookup.
  beetle-train     from data in many forms to examples, and the training loop. The passes are the family's.
  beetle-families  the list of the families.
  beetle-testing   small models with random weights, and what the families' tests share.
  beetle-cli       the `beetle` program.
families/
  qwen4  glm  inkling  deepseek  qwen35  muse  lfm   one crate each: config, weights, forward pass, kernels, chat format.
```

A family depends on `core`, `cuda` and `runtime`, never on another family. Code two families need moves down into the
core when the second one needs it, not before.

**Kernels.** One launch path for all: the driver API with an embedded fatbin, since CUDA graphs and per-format kernel
lookup already work that way in the two fastest engines. GLM's and DeepSeek's kernels keep their bodies and lose their
runtime-API launchers. The kernels every family launches as they are belong to `beetle-cuda`: copies, products of
weights with one row, a few rows or a whole batch, routed experts, and sampling. A family's own kernels are in its crate,
with the shared `.cuh` files on the include path. Every `.cu` file compiles to its own fatbin, side by side with the
others and only when it or a file it includes has changed. A `Gpu` loads the shared fatbins and the running family's, and
checks the number and size of the arguments of every launch against the kernel.

**Woven weights.** The GGUF formats keep a row's values together. The tensor cores multiply 16 rows at a time, and each thread
wants 8 values of two of them. So when a matrix that is only used for products goes to the GPU, `beetle_cuda::woven` sorts the
bytes of 16 rows at a time into the order in which the threads read them. The values and the size stay the same. Checking
several drafts then takes little longer than reading the weights once. Woven matrices that read the same activations share a
launch, whatever their formats. Matrices of which some rows are read alone stay as they
are in the file: embeddings, and experts. So do those in RAM, in rare formats, and on cards before the RTX 30.

**The shared engine.** Qwen4, GLM, Inkling and DeepSeek have engines of their own, as they had before. Dense models differ
far less from each other: around the layers everything is the same. `beetle-engine` has that part, generic over a
`Network`, so Muse Glimmer is a config, a chat format and a hundred lines for its layers. What a layer is made of
(norms, attention, feed-forward blocks) can come from there too, with the fused kernels, or be the family's own.

**Adapters.** What a LoRA adapter changes belongs to the matrix it is for: any product of the shared engine with such a
matrix adds it. A family does nothing for it. The changes are not merged into the weights, where most of them would be
rounded away. Inkling, whose kernels fuse more, has its own code for them.

**Images.** One encoder runs all vision transformers so far. They have the same skeleton, and `kinds.rs` describes the
rest: how a picture is resized, how places are learned and rotated, which layers see only a window, how patches become
tokens. It stays in VRAM, or in RAM if the context or the drafter needs the room; a picture then takes a moment longer.

**Decisions.** Some models answer with scores of a few tokens at certain places of the prompt. The family turns a request
into `Reading`s, prompts with the places and tokens to score, and the scores into answers; the server and `decide` know
nothing else about it. Several questions share what they are about. A model that reads from left to right keeps that part
and reads each question after it; one that sees its whole prompt reads all at once, with a mask between the questions.

**Weight formats.** `codecs.rs` and `codecs.cuh` decode the same formats, 32 values at a time, and `cargo test` compares
them on random data; `beetle dev codecs <model>` does it on a real model. They cover every format of the four engines
in the file's own layout. InklingEngine's "split" layout for expert tensors comes with that family.

**Tokenizers.** One BPE for all, with a table of pre-tokenizers. DeepSeek-SSD splits words with its own approximation,
which takes all non-ASCII characters for letters; Beetle uses the model's real patterns instead, so prompts with
such characters can give other tokens than in DeepSeek-SSD.

**Options.** The current engines are configured partly through environment variables (39 names in FlashQwen, 61 in
InklingEngine) and process-wide flags. Beetle passes one typed `Options` value down instead. Environment variables
stay for developer diagnostics only.

## The family interface

`beetle-runtime` has the traits, `beetle-families` the list of the families. Everything outside of a family's crate
uses only these:

- **`Family`**: the architectures it runs, the options it knows beyond those every family has, how to load a model, and
  the chat format without a model.
- **`Model`**: a loaded model as the server uses it. `begin` makes a prompt the sequence of a stream and reuses what the
  stream still knows of it; `decode` is one pass over several streams, with drafts where they help.
- **`Engine`**: a `Model` with what the programs need besides, such as its tokenizer, a summary of what was loaded where,
  and measurements.
- **`ChatFormat`**: prompts, reasoning markers and tool calls.
- **`Trainer`**: the passes of a training, for a family that can learn an adapter: `learn` goes through a sequence and
  back and adds to the gradients, `update` takes a step. Data, order, learning rate and files are `beetle-train`'s.
- **`Family::plan`** tells what would go where with so much free memory, before anything is loaded. A family describes
  itself with a `Footprint`, and the planner in `beetle-runtime` decides.

Calls are per pass, not per layer, so the indirection costs nothing measurable and a family is free to run a whole
step as one CUDA graph. The prompt cache is the family's, because all but the simplest of these models carry recurrent
state, which cannot be rewound.

A dense model has the feed-forward blocks of its layers in the place of experts: two thirds to three quarters of the
weights, and nothing that a stream remembers.

## Placement

A `Footprint` holds the bytes of each layer's experts, the VRAM for everything else as a function of the context, the
chunk size and whether the drafting head is there, the RAM for other things than experts, the places the family can have
experts in, and the VRAM through which experts in RAM or on the disk get to the GPU, if it needs any.

Each MoE layer gets one of three modes:

| mode | experts are | a token costs | comes from |
|---|---|---|---|
| `Gpu` | all in VRAM | nothing extra; the step stays one CUDA graph | FlashQwen, InklingEngine |
| `Cpu` | all in RAM, computed by the CPU | one pass over the used experts in RAM | FlashQwen, InklingEngine |
| `Stream` | on the SSD, cached in RAM and VRAM, computed by the GPU | a router sync, plus reads for the misses | GLM-SSD, DeepSeek-SSD |

The planner takes the free VRAM and RAM, reserves a context of 32768 tokens, or of 16384 if only then everything fits in
VRAM or the head that drafts does, and then:

1. If everything fits in VRAM, every layer is `Gpu`.
2. If the rest fits in RAM, and in what `--ram` allows, the fewest layers that make it fit become `Cpu`, spread over the depth as today.
3. Otherwise the layers stream, and the caches take what is left of both budgets.

Qwen4 can be in all three places, Inkling and the families of `beetle-engine` in the first two, GLM and DeepSeek in the
third. `beetle plan <model>` prints
the result without loading anything, with the read speed of the model's disk if experts come from there, and flags
override each choice.

**Dense layers on the CPU.** Every token needs all of a dense block, so the RAM sets the pace: about 37 GB/s with two
channels of DDR4-3200, or 4 ms for 150 MB. Three things keep it bearable:

- A row of weights is read once for all tokens of a pass, so four or five tokens take little longer than one. Drafts are
  worth much more there than in VRAM, and the planner gives up the drafting head only if everything else then fits in
  VRAM.
- Attention and what it remembers stay on the GPU, so a long context does not get slower.
- A prompt is computed on the GPU. It gets the weights of these layers one after the other, each while it computes the
  layers before.

**Experts used lately.** A text keeps going to the same few experts for a while. In Mistral 5 Nano, of the 10 that a token
picks in a layer, 1.3 are not among the 40% of all that were used last, and 7 are not among the 25% that are used most on
average. So the planner puts up to twice as many layers in RAM as have to be there, as far as that leaves 4 GiB of it free,
and the VRAM they leave holds the experts used lately of each (`beetle_cuda::recent`). The GPU computes those and the CPU
the others at the same time, mostly while the GPU has something else to do in that layer. An expert that comes back within
64 passes takes the slot of the one that was not used for the longest time, and is copied beside the passes. With 13 layers
in RAM instead of 8 that made Mistral 5 Nano write 130 tokens per second instead of 90. A prompt takes the experts in slots
from there, and only the others over PCIe.

Such a chunk has all experts of each layer in VRAM for a moment. The last one of a prompt therefore fills the slots with
the experts that it used most, by copies within VRAM. Without that, writing starts with those of the last text: after a
prompt of 512 tokens, Qwen4 with 12 GiB of VRAM wrote its first 64 at 48 tokens per second, and with it at 100.

Windows counts VRAM and pinned RAM as memory that it has promised, up to the size of RAM and page file together. It grows
the page file when a program asks for more, but not when the driver does: that gets "out of memory", even for the code of a
kernel with gigabytes of VRAM free. So after each allocation we make sure that 1 GiB is left, by asking for it ourselves and
giving it back (`grow_commit`).

The head that drafts stays with layers in RAM if there is room for a quarter of their experts: a draft that finds its
experts in VRAM costs little.

**Drafts by confidence.** A drafter that writes a whole block at once (Inkling's, and DFlash2 for Muse and LFM3) costs
about the same for one guess as for all of them, but each guess that is checked makes the pass longer: by a fifth for
Inkling in VRAM, and by two thirds with layers in RAM, where more tokens need more experts. So the drafter guesses as many
as it can and also says how likely each one is. The CPU reads that before it starts the pass and leaves out the guesses
that are not worth their time (`worth_checking`), for Inkling sometimes all of them. The head of Qwen4 works the same way.

**From the GPU to the CPU and back.** The step stays one recorded graph. A kernel copies the activations to pinned
memory, another sets a flag there and waits for the answer, and a thread of the CPU sees the flag. That takes some 20 us
per layer. Copies by the driver between kernels had taken more than 100 us on Windows.

**Not mixed: `Cpu` and `Stream`.** When an expert is already in RAM, running it on the CPU might beat copying it to the
GPU. For GLM there is little to gain: about 18% of the 336 experts a token uses come from RAM. That is some 450 MB,
which PCIe 4 copies in roughly 20 ms of a token's 270, largely while the disk is still reading others. This is an
estimate from the counts, not a measurement of experts on the CPU.

**Expert store.** GLM-SSD's two-tier cache is the base: a learned profile of hot experts, prefetch of the next layer's
likely experts, demand reads ahead of prefetches, and an optional repacked file with one read per expert. It is already
independent of the model apart from three tensor names. Reads go through one interface with two backends: unbuffered
overlapped reads on Windows, `O_DIRECT` reads from several threads on Linux.

What it keeps was changed after 0.1.0, with a recording of the experts that GLM-5.3-Flash picks in eight chats, of which
about a third fit in memory. 75% of its writing time was spent waiting for the SSD.

- **By token, and soon forgotten.** GLM-SSD counted a use per pass, for hundreds of tokens, and what earlier runs had
  used weighed as much. Now each token's picks count, also those of a prompt, and half as much after 17 tokens. The
  profile only decides between experts that were not picked lately, and what is there before the first prompt. In the
  recording that takes the misses from 30% to 21%; knowing the future would give 9%. The router's scores of the experts
  it did not pick add nothing to that.
- **Back to RAM.** The room in RAM and VRAM is for different experts, as RAM gives up those that are in VRAM too. So an
  expert that left VRAM was gone, though RAM still had others that had not been picked for longer. Now it is copied back,
  in the other direction of PCIe, while others come. A few slots are emptied ahead of need, so that nothing waits for it.

Together they halve what is read per token, 0.9 GiB before. The picks of the model are the same.

**Budgets.** Every device and pinned allocation is charged to a budget and refused beyond it, as in the newest
GLM-SSD. Its hard cap on resident RAM is a Windows call, and Linux needs an equivalent (**open**).

## Command line

```
beetle pull  qwen4-35b            # picks the largest quant that suits this PC; qwen4-35b:UD-Q4_K_XL to choose
beetle chat  qwen4-35b
beetle serve qwen4-35b --parallel 4
beetle run   qwen4-35b "The three largest moons of Jupiter are" -n 64
beetle bench qwen4-35b
beetle train inkling-2-mini data.jsonl
beetle list | plan <model> | pack <model>
```

- `<model>` is a catalogue name, a folder or a `.gguf` file. The family always comes from the file's metadata, so an
  uncatalogued fine-tune works by path.
- The same flag means the same thing for every family: `--ctx`, `--kv`, `--vram`, `--ram`, `--draft`, `--parallel`,
  `--drafter`, `--images`, `--lora`, `--host`, `--port`, `--api-key`.
- A flag a family cannot honour is an error naming the family, never silently ignored.
- Developer tools (`inspect`, `tokenize`, `codecs`, `validate`, kernel benchmarks) sit under `beetle dev`.

## Checking a port

Before a family is ported, its original engine is run once and recorded: greedy tokens and top logits for a fixed
prompt set, and prefill and decode speed, VRAM and RAM for a fixed set of cases. Then each port must pass:

1. **Kernels:** every GPU codec and kernel against its CPU reference.
2. **Tokens:** the same greedy tokens as the recording. A difference is allowed only where the top two logits were
   within the original's own noise.
3. **Logits:** no further from llama.cpp than the original engine.
4. **Self-consistency:** chunked prefill against single steps, parallel streams against single ones, drafting on
   against off.
5. **Speed and memory:** within 2-3% of the recording, measured back to back on the same machine.

GLM-SSD's benchmark suite, which locks budgets and requires identical tokens between repeats, is the model for step 5.

## Milestones

1. **Foundation.** Workspace, `core`, `cuda`. Done; GLM-SSD is recorded in milestone 4.
2. **Qwen4 on the GPU.** Prefill, decode, sampling, `run`, `bench`, `chat`. Done.
3. **Qwen4 complete.** Server, CPU experts, prompt cache, MTP, parallel requests, images. Done; FlashQwen can
   be archived.
4. **GLM-5.3-Flash.** Expert store on Windows, then the port with MTP. The family interface settles here. Done;
   GLM-SSD can be archived.
5. **One planner.** Linux SSD reads, `pull` and the catalogue. Done. Qwen4 streams too, for PCs with too little
   RAM for its experts. Linux was checked in WSL: all tests pass, Qwen4 and GLM run, but the models were on a Windows
   disk, so the speed of the reads is not known.
6. **Inkling 2.** With the DFlash2 and DSpark drafters, images, LoRA and training. Done; InklingEngine can be archived.
7. **DeepSeek V4 Flash.** Host side rewritten in Rust. Done; DeepSeek-SSD can be archived.
8. **A small dense model**, written from the [guide](ADDING-A-FAMILY.md), to test that the guide and the core hold up.
   Done, with Qwen3.5 to 3.8. Its layers are gated DeltaNets and attention as in Qwen4, so those and Qwen4's image
   encoder moved to the core. What the guide had left out is in it now.

Before the first release, each family with text, images, drafts and LoRA adapters:

9. **Muse Glimmer 1.5** and 1.0. Dense, with a sliding window in most layers, and a DFlash2 drafter like Inkling's, or a
   DFlash. Done.
10. **LFM 2 to 3**, and Liquid AI's d1: short convolutions and attention, dense or with experts, with DFlash2 drafters for
    LFM3. Done.
11. **Dense layers on the CPU**, for all dense families, when a model does not fit in VRAM. Done.
12. **Gemma 4**, all sizes: dense or with experts, embeddings per layer in the small ones, and drafters in files of their
    own. Done.
13. **Mistral 5 Nano**: DeltaNets, sparse attention, hyper-connections and 512 experts in a small space, in VRAM, in RAM and
    on the SSD. Done.
14. **Audio input**, in the server, in `chat`, and in the questions for the d1-Omni models. Done.
15. **Video input**, as a series of pictures, in the same places. FFmpeg decodes the files. Done.
16. **Spoken answers**, for the models that can speak: LFM3-Audio, LFM3-Omni and LFM2.5-Audio. Done.
17. **The release.** Programs for Windows and Linux that run on RTX 20 to 50 cards, a one-line installer, and
    [PERFORMANCE.md](PERFORMANCE.md) with speeds against other engines ([RELEASING.md](RELEASING.md)).

Training adapters for the new families comes later.

## Risks

- **The interface is shaped by Qwen4 alone.** GLM comes second because it is the most different; no interface is
  treated as final before it runs.
- **Sharing kernels costs speed.** A shared kernel replaces a family's own only when the benchmark shows no loss.
- **Streaming with images** does not exist in any engine yet. It works in `Gpu` and `Cpu` modes first.
- **Turing cards (RTX 20xx).** Their blocks have less shared memory, and they lack some tensor core products, so several
  kernels have a second version for them. All tests pass with those on a newer card that is told to act like one
  ([RELEASING.md](RELEASING.md)); no RTX 20 was at hand. Only training needs an RTX 30.
