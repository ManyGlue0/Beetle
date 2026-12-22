# How the ports compare with their originals

Each family is measured against the engine it comes from, on the same machine and with the same model file, one run of
each after the other. The rules are in [DESIGN.md](DESIGN.md#checking-a-port).

Machine: RTX 3090 (24 GB), Ryzen 9 5950X, 32 GB DDR4-3200, Windows 11.

## Qwen4, against FlashQwen 0.2.1

Qwen4-35B-A3B UD-IQ4_XS, greedy, q6 KV cache, context of 16384 tokens, December 2026. Downloads were running on another
drive at the same time, for both engines.

| | FlashQwen | Monopoly |
|---|---|---|
| Prompt of 2048 tokens, without the drafting head | 4851, 4908 tok/s | 4912, 4926 tok/s |
| Prompt of 8192 tokens, without the drafting head | 3608, 3597 tok/s | 3609, 3615 tok/s |
| Decoding after 2048 tokens (median) | 178.4, 180.4 tok/s | 178.2, 178.3 tok/s |
| README of 530 tokens, 400 tokens written with 2 drafts | 185.8, 184.6 tok/s | 185.9, 184.5 tok/s |
| README of 6486 tokens, 400 tokens written with 2 drafts | 186.1, 184.7 tok/s | 187.5, 185.3 tok/s |
| The experts of 7 or 8 layers on the CPU, long prompt | 2556 and 93.3 tok/s (7) | 2536 and 90.6 tok/s (8) |
| Four questions about images, prompt | 1318 to 1840 tok/s | 1319 to 1981 tok/s |
| Peak VRAM with the drafting head | 20.0 GiB | 20.3 GiB |

- **Tokens:** the same text as FlashQwen for the prompts above, with drafts, with experts on the CPU and for the images.
- **Logits:** identical to the last bit for single steps and for chunks of the same size. Image embeddings too, if the
  picture is a PNG; the JPEG decoder is a later version and rounds differently.
- **Rounding:** with 8 layers on the CPU the logits differ from the GPU's by a KL divergence of 0.011 on average. That is
  less than between single steps and chunks on the GPU, 0.018.

What is different on purpose:

- The automatic context leaves Windows 640 MiB more VRAM, so FlashQwen's is longer. With less, Windows moved memory to
  RAM: always when only 300 MiB were free, with decoding at 61 to 90 tok/s instead of 180, and in some runs when 500
  MiB were.
- Experts on the CPU work together with parallel requests and with drafting.
- If Windows does not let the experts in RAM be pinned, they are copied from ordinary memory. FlashQwen stops there.
