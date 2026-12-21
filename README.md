# Monopoly

One inference engine for many model families, on a single NVIDIA GPU. Models that don't fit in VRAM run their experts
on the CPU or stream them from an SSD.

**Status: early development.** Qwen4 runs when it fits in VRAM, in the terminal only, with
speculative decoding by its drafting head. For the other families the base is
there: GGUF files, tokenizers, and weight formats on CPU and GPU. The plan is in [docs/DESIGN.md](docs/DESIGN.md).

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
```

The kernels are compiled for the GPU of the building machine. Set `MONOPOLY_CUDA_ARCHS=75,80,86,89,90,120` for others.

## License

MIT, see [LICENSE](LICENSE). Third-party material is listed in [NOTICE](NOTICE).
