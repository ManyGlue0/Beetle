# Monopoly

One inference engine for many model families, on a single NVIDIA GPU. Models that don't fit in VRAM run their experts
on the CPU or stream them from an SSD.

**Status: early development.** Qwen4 runs in the terminal and as a server, with speculative decoding by its drafting
head. What does not fit in VRAM of its experts stays in RAM, and the CPU computes it. For the other families the base
is there: GGUF files, tokenizers, and weight formats on CPU and GPU. The plan is in [docs/DESIGN.md](docs/DESIGN.md).

Monopoly will bring these engines together:

| Family | Today |
|---|---|
| Qwen4 | [FlashQwen](https://github.com/ManyGlue0/FlashQwen) |
| Inkling 2 | [InklingEngine](https://github.com/ManyGlue0/InklingEngine) |
| GLM-5.3-Flash | [GLM-SSD](https://github.com/ManyGlue0/GLM-SSD) |
| DeepSeek V4 Flash | [DeepSeek-SSD](https://github.com/ManyGlue0/DeepSeek-SSD) |

## Building

Needs Rust, the CUDA toolkit (tested with 12.9) and, on Windows, the Visual Studio C++ build tools. To run it, an RTX 20
or GTX 16 card or later with a driver for CUDA 12.4 or later.

```
cargo build --release
cargo test                      # needs the GPU
```

```
monopoly chat model.gguf
monopoly run model.gguf "The three largest moons of Jupiter are"
monopoly bench model.gguf
monopoly serve model.gguf --parallel 4
```

## The server

`monopoly serve` speaks the OpenAI API at `http://127.0.0.1:8080/v1`: `/chat/completions`, `/completions` and `/models`,
whole or streamed.

- **Reasoning** comes as `reasoning_content`. A request sets how much with `reasoning_effort` and limits it with
  `thinking_token_budget`. Reasoning that goes in circles is closed, so that the model answers.
- **Tools**, with `tool_choice` as `auto`, `none`, `required` or a function.
- **Structured output** with `response_format`: `json_object` or `json_schema`.
- **Prompt cache:** a request that goes on from an earlier one reads only what is new.
- **`--parallel N`** answers up to 8 requests at the same time, each with a context of its own. Others wait.
- **Access:** without a key it answers this machine only. To let others in, give it `--host` and a key in
  `MONOPOLY_API_KEY`.

The kernels are compiled for the GPU of the building machine. Set `MONOPOLY_CUDA_ARCHS=75,80,86,89,90,120` for others.

## License

MIT, see [LICENSE](LICENSE). Third-party material is listed in [NOTICE](NOTICE).
