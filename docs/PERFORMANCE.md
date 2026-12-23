# Performance

Measured in December 2026 on one PC: RTX 3090 (24 GB, of which the desktop uses 1 to 2), Ryzen 9 5950X, 32 GB DDR4-3200, an
NVMe drive that reads 6.5 GB/s, Windows 11. llama.cpp is its official CUDA build, b13638, unless a table says otherwise. Both
get the same files, one after the other. All numbers are tokens per second, higher is better.

[All in VRAM](#models-that-fit-in-vram) · [Larger than VRAM](#models-larger-than-vram) · [Less VRAM](#cards-with-less-vram) ·
[Long contexts](#long-contexts) · [Several requests](#several-requests-at-once) ·
[Sound and decisions](#speech-hearing-and-decisions) · [Measure your own](#measure-your-own)

## Models that fit in VRAM

Writing is the mean of eight chat prompts, from code to a story, with 300 tokens each. "With drafts" is speculative decoding
with the model's own head or drafter, with the number of drafts that is fastest in llama.cpp, and with Monopoly's own
choice. Prompts have 4096 tokens, and llama.cpp reads them with `-ub 1024 -fa 1`, which is faster than its defaults.

| | Size | Writing, llama.cpp | Monopoly | With drafts, llama.cpp | Monopoly | Prompt, llama.cpp | Monopoly |
|---|--:|--:|--:|--:|--:|--:|--:|
| Qwen4-35B, UD-IQ4_XS | 32.0 GB | 110 | **183** | 138 | **230** | 3,150 | **3,730** |
| Inkling 2 Mini, UD-Q4_K_XL | 17.6 GB | 89 | **125** | 100 | **143** | 2,620 | **4,290** |
| Gemma 4 E2B, UD-Q4_K_XL | 3.2 GB | 213 | **256** | 240 | **301** | 23,800 | **28,500** |
| Gemma 4 E4B, UD-Q4_K_XL | 5.1 GB | 124 | **162** | 209 | **251** | 10,000 | **11,000** |
| Gemma 4 12B, UD-Q4_K_XL | 7.4 GB | 78 | **87** | 137 | **165** | 2,590 | **2,980** |
| Gemma 4 26B-A4B, UD-Q4_K_XL | 17.0 GB | 121 | **156** | 169 | **233** | 4,590 | **5,590** |
| Gemma 4 31B, UD-Q4_K_XL | 18.8 GB | 34.5 | **37.3** | 74 | **88** | 945 | **1,060** |
| Qwen3.8-27B, UD-Q4_K_XL | 17.4 GB | 41.2 | **42.6** | 77 | **85** | **1,580** | 1,410 |
| Muse Glimmer 1.5, UD-Q4_K_XL | 15.7 GB | 45.0 | **47.1** | **111** | 101 | **1,600** | 1,570 |
| LFM2-1.2B, Q4_K_M | 0.7 GB | 626 | **784** | | | **30,600** | 29,500 |
| LFM3-1.7B, Q8_0 | 1.8 GB | 251 | **328** | 329 | **541** | **20,700** | 18,300 |
| LFM2.5-8B-A1B, UD-Q4_K_XL | 5.4 GB | 349 | **436** | | | 15,900 | **16,700** |
| LFM2.5-24B-A2B, UD-Q4_K_XL | 14.9 GB | 213 | **274** | | | **9,540** | 9,410 |

Of Qwen4's 32 GB, 11.5 are a table that both programs look up in the file, which stays in RAM as far as there is room.

Monopoly writes faster with all of them, by 3 to 5% with the two large dense models that the card itself limits, and by 8 to
66% with the others. Where llama.cpp is ahead: with Muse's drafter, by 9%, and with the prompts of five models, by 13% for
LFM3 at Q8_0, 12% for Qwen3.8, and 1 to 4% for the others.

## Models larger than VRAM

**Mistral 5 Nano** (NemoChonk Nano 95B A7B, by Unsloth) fits in no size. llama.cpp has as many layers on the GPU as fit
(`-ncmoe`) and the other experts in RAM. Monopoly computes some layers' experts on the CPU for the smallest file, and reads
the experts of the other two from the SSD as they are needed. A prompt of 6000 tokens, and three chats of 200, with about
20 GB of RAM free. With less, both are slower:

| | Writing, llama.cpp | Monopoly | Prompt, llama.cpp | Monopoly |
|---|--:|--:|--:|--:|
| UD-IQ2_XXS, 27 GB | 61 | **97** | 1,700 | **2,250** |
| UD-IQ3_XXS, 41 GB | 31 | **52** | 870 | **1,070** |
| UD-Q4_K_XL, 53 GB | 24 | **32** | about 55 | **870** |

**GLM-5.3-Flash** and **DeepSeek V4 Flash** are far larger than VRAM and RAM together. They are compared with the engines
made for them, which Monopoly replaces, with the same memory for experts in both:

| | | Older engine | Monopoly |
|---|---|--:|--:|
| GLM-5.3-Flash UD-IQ2_XXS, 95 GB of experts | prompt of 8192 tokens | 268 | 265 |
| | writing | 4.3 to 4.6 | **5.1 to 5.3** |
| DeepSeek V4 Flash IQ2_XXS, 87 GB | prompt of 3220 tokens | 26.2 | **39.9** |
| | writing, 21 GiB of experts in memory | 6.7 | **7.2** |
| | writing, with Monopoly's own choice of memory | | 7.5 |

## Cards with less VRAM

The same card, but Monopoly may only use so much of it (`--vram`), and computes the experts that do not fit on the CPU. A
prompt of 2048 tokens, and writing without drafts:

| | 24 GB | 16 GiB | 12 GiB | 8 GiB | 6 GiB |
|---|--:|--:|--:|--:|--:|
| Qwen4-35B, writing | 178 | 97 | 73 | 55 | 48 |
| Qwen4-35B, prompt | 5,250 | 4,150 | 2,480 | 1,740 | 1,460 |
| Inkling 2 Mini, writing | 125 | | 51 | 28 | |

A smaller card also computes more slowly, so take these as the most that it could reach with this CPU and RAM. Dense models
suffer much more, because all of their weights are needed for every token: the Qwen3.8-27B with 24 of its 64 feed-forward
blocks in RAM writes 8 tok/s in both programs, and Monopoly reads prompts at 1,215 tok/s where llama.cpp reads 658.

## Long contexts

Qwen4-35B, UD-IQ4_XS, with the KV cache at 6 bits, which is the default:

| Tokens in the context | 2,048 | 32,768 | 131,072 | 262,144 |
|---|--:|--:|--:|--:|
| Reading them | 5,250 | 2,660 | 1,980 | 1,490 |
| Writing after them, without drafts | 178 | 169 | 157 | 131 |
| llama.cpp, KV cache at 8 bits, writing | | 109 | 99 | |

On this card the context that fits is 278,000 tokens, or 188,000 with the drafting head.

## Several requests at once

All tokens written, together, in chats of 300 tokens:

| Requests | 1 | 2 | 4 | 8 |
|---|--:|--:|--:|--:|
| Qwen4-35B | 220 | 237 | 347 | 462 |
| Qwen4-35B, llama.cpp | | | 239 | |
| Inkling 2 Mini | | | 231 | |

## Speech, hearing and decisions

| | llama.cpp | Monopoly |
|---|--:|--:|
| LFM3-Audio reads aloud, times as fast as it is spoken | 10 | **17** |
| 64 seconds of sound for LFM3-Omni, encoder | | 26 ms |
| 64 seconds of sound for Gemma 4 E2B and E4B, encoder | | 79 ms |
| d1-2B, one question | 12.9 ms | **9.7 ms** |
| d1-2B, 20 questions | 48 ms | **38 ms** |
| d1-3B, two questions about two pictures | 1,275 ms | **856 ms** |
| d1-Omni-2B, a spoken question and a written one | 94 ms | **33 ms** |
| d1-omni-600M, 20 questions | **57 ms** | 70 ms |

## Measure your own

```
monopoly bench qwen4-35b -p 4096,32768      # prompts of 4096 and 32768 tokens, and 256 tokens written after each
monopoly plan qwen4-35b                     # what goes where, before anything is loaded
```

Close what else uses the GPU, and look at a second run: the first may read the model from the disk. For comparisons give
both programs the same file, context and KV cache (`--kv q8` is llama.cpp's `-ctk q8_0 -ctv q8_0`).

[PORTS.md](PORTS.md) has the details for each family, and how closely the results agree with those of the other engines, which
matters as much as the speed.
