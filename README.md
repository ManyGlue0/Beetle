# Monopoly

**One fast inference engine for many model families, on a single NVIDIA GPU.** It chats in the terminal and serves an
OpenAI-compatible API, with pictures, sounds, videos, speech, tools and structured output. Models that are larger than your
VRAM run too: part of them on the CPU, or their experts straight from the SSD.

![A chat with Gemma 4 26B in the terminal, at the speed of an RTX 3090](https://raw.githubusercontent.com/ManyGlue0/Monopoly/main/docs/images/chat.gif)

RTX 3090 (24 GB), Windows 11, tokens per second written, without and with drafts:

| | Size | llama.cpp | Monopoly |
|---|--:|--:|--:|
| Qwen4-35B, UD-IQ4_XS | 32 GB | 110 / 138 | **183 / 230** |
| Inkling 2 Mini, UD-Q4_K_XL | 18 GB | 89 / 100 | **125 / 143** |
| Gemma 4 26B-A4B, UD-Q4_K_XL | 17 GB | 121 / 169 | **156 / 233** |
| Gemma 4 12B, UD-Q4_K_XL | 7 GB | 78 / 137 | **87 / 165** |
| Qwen3.8-27B, UD-Q4_K_XL | 17 GB | 41 / 77 | **43 / 85** |
| Muse Glimmer 1.5, UD-Q4_K_XL | 16 GB | 45 / **111** | **47** / 101 |
| LFM2.5-24B-A2B, UD-Q4_K_XL | 15 GB | 213 | **274** |
| Mistral 5 Nano, UD-IQ3_XXS | 41 GB | 31 | **52** |
| DeepSeek V4 Flash, IQ2_XXS | 87 GB | | 7.5 |
| GLM-5.3-Flash, UD-IQ2_XXS | 95 GB | | 5.2 |

The experts of the last three do not fit in VRAM, and llama.cpp was not measured with the last two.
[docs/PERFORMANCE.md](docs/PERFORMANCE.md) has all models, prompts, long contexts, and how it was measured.

## Install

Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/ManyGlue0/Monopoly/main/install.ps1 | iex
```

Linux:

```sh
curl -fsSL https://raw.githubusercontent.com/ManyGlue0/Monopoly/main/install.sh | sh
```

You need an RTX 20 or GTX 16 card or later, and driver 570 or later; no CUDA toolkit. Both only touch your own user's
folders. The programs are also on the [releases page](https://github.com/ManyGlue0/Monopoly/releases/latest), to unpack
and start by hand.

## Start

```
monopoly chat gemma-4-12b                      # asks whether to download it, then talks with you
monopoly serve qwen4-35b --images              # an OpenAI API at http://127.0.0.1:8080/v1
monopoly say lfm3-audio-2b "Good morning!"     # speaks
monopoly plan qwen4-35b                        # what of it goes to VRAM, RAM and the SSD
```

Nothing has to be set up: Monopoly picks the largest file that suits your card, and works out what goes where. GGUF files
that you already have, from LM Studio for example, work too. [docs/USAGE.md](docs/USAGE.md) tells more.

## Models

| Family | Names for `pull`, `chat` and `serve` | Besides text |
|---|---|---|
| **Qwen4** | `qwen4-35b` | pictures, videos, drafts |
| **Qwen3.5 to 3.8**, dense | `qwen3.8-27b`, `qwen3.5-0.8b` | pictures, videos, drafts, LoRA |
| **Gemma 4** | `gemma-4-e2b`, `-e4b`, `-12b`, `-26b`, `-31b` | pictures, videos, drafts, LoRA; sounds up to 12B |
| **Mistral 5 Nano** | `mistral-5-nano` | pictures, drafts, experts from the SSD |
| **Muse Glimmer** | `muse-glimmer-1.5`, `muse-glimmer` | pictures, videos, drafts, LoRA |
| **LFM 2 to 3** | `lfm3-1.7b`, `lfm3-vl-2b`, `lfm3-omni-2b`, `lfm3-audio-2b`, `lfm2.5-1.2b`, `-8b`, `-24b`, `-vl-3b`, `-audio-1.5b`, `lfm2-1.2b` | pictures, sounds, videos, **speech**, LoRA |
| **Inkling 2** | `inkling-2-mini` | pictures, drafts, LoRA and [training it](docs/TRAINING.md) |
| **GLM-5.3-Flash** | `glm-5.3-flash` | experts from the SSD |
| **DeepSeek V4 Flash** | `deepseek-v4-flash` | experts from the SSD |
| **d1**, decisions with probabilities | `d1-2b`, `d1-3b`, `d1-omni-2b`, `d1-omni-600m` | pictures, sounds, videos |

"Drafts" means speculative decoding: a small model or head guesses the next tokens and the large one checks them at once,
which makes writing faster and changes nothing about it.

## Documentation

- [Using Monopoly](docs/USAGE.md): models, memory, pictures and sounds, speech, adapters, decisions
- [The server](docs/SERVER.md): what it understands of the OpenAI API
- [Performance](docs/PERFORMANCE.md), and [how it compares in detail](docs/PORTS.md) with the engines it is checked against
- [Training a LoRA adapter](docs/TRAINING.md)
- For developers: [design](docs/DESIGN.md), [adding a family](docs/ADDING-A-FAMILY.md), [making a release](docs/RELEASING.md)

## Building it yourself

Needs Rust, the CUDA toolkit (tested with 12.9) and, on Windows, the Visual Studio C++ build tools.

```
cargo build --release     # target/release/monopoly, with kernels for the GPU of this machine
cargo test --release      # needs the GPU
```

`MONOPOLY_CUDA_ARCHS=75,80,86,89,90,100,120` builds the kernels for other GPUs too, as the programs of a release have them.

## Credits

- Monopoly brings [FlashQwen](https://github.com/ManyGlue0/FlashQwen), [InklingEngine](https://github.com/ManyGlue0/InklingEngine),
  [GLM-SSD](https://github.com/ManyGlue0/GLM-SSD) and [DeepSeek-SSD](https://github.com/ManyGlue0/DeepSeek-SSD) together.
- [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) (MIT): the GGUF format, its quantizations with their
  tables, and the reference that all families are checked against.
- [DwarfStar, `ds4`](https://github.com/antirez/ds4) (MIT), by Salvatore Sanfilippo and contributors: the mathematics of
  DeepSeek V4 Flash, and some of its kernels.
- [liquid-audio](https://github.com/Liquid4All/liquid-audio), which shows how LFM2.5-Audio speaks.
- [llguidance](https://github.com/guidance-ai/llguidance) (MIT) for structured output, and
  [Symphonia](https://github.com/pdeljanov/Symphonia) (MPL-2.0) for decoding sounds.
- The makers of the models, and [Unsloth](https://huggingface.co/unsloth) for most of the GGUF files.

## License

MIT, see [LICENSE](LICENSE). Third-party material is listed in [NOTICE](NOTICE). Monopoly is an independent project, not
affiliated with the makers of the models, which have licenses of their own.
