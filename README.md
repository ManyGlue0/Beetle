# Monopoly

One inference engine for many model families, on a single NVIDIA GPU. Models that don't fit in VRAM run their experts
on the CPU or stream them from an SSD.

**Status: design stage, nothing runs yet.** The plan is in [docs/DESIGN.md](docs/DESIGN.md).

Monopoly will bring these engines together:

| Family | Today |
|---|---|
| Qwen4 | [FlashQwen](https://github.com/ManyGlue0/FlashQwen) |
| Inkling 2 | [InklingEngine](https://github.com/ManyGlue0/InklingEngine) |
| GLM-5.3-Flash | [GLM-SSD](https://github.com/ManyGlue0/GLM-SSD) |
| DeepSeek V4 Flash | [DeepSeek-SSD](https://github.com/ManyGlue0/DeepSeek-SSD) |
