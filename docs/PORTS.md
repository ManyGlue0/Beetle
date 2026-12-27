# How the ports compare with their originals

Each family is measured against the engine it comes from, or llama.cpp if it comes from none, on the same machine and
with the same model file, one run of each after the other. The rules are in [DESIGN.md](DESIGN.md#checking-a-port).
The speeds are those of the version that was ported then, 0.1.0 or before; [PERFORMANCE.md](PERFORMANCE.md) has the current ones.

Machine: RTX 3090 (24 GB), Ryzen 9 5950X, 32 GB DDR4-3200, Windows 11.

## Qwen4, against FlashQwen 0.2.1

Qwen4-35B-A3B UD-IQ4_XS, greedy, q6 KV cache, context of 16384 tokens, December 2026. Downloads were running on another
drive at the same time, for both engines.

| | FlashQwen | Beetle |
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

What FlashQwen cannot do is read the experts from the disk while it runs. Beetle does so when they fit neither in VRAM
nor in RAM. A prompt of 2711 tokens and 200 tokens written without drafts, with an NVMe drive, the experts used most
loaded at the start, and at most so much VRAM:

| VRAM | experts that do not fit in VRAM | prompt | writing |
|---|---|---|---|
| 24 GB | none | 2879 tok/s | 157.8 tok/s |
| 10 GiB | 27 layers in RAM, for the CPU (11 GiB) | 1777 to 1802 tok/s | 54.9 to 60.3 tok/s |
| 10 GiB | 10.5 GiB of RAM, packed file | 605, 648 tok/s | 50.5, 48.7 tok/s |
| 10 GiB | 4 GiB of RAM, packed file | 530, 562 tok/s | 42.1, 42.1 tok/s |
| 10 GiB | 4 GiB of RAM, packed file, chunks of 4096 | 827, 823 tok/s | 34.7, 35.1 tok/s |
| 10 GiB | 4 GiB of RAM, model file | 261, 268 tok/s | 35.2, 35.2 tok/s |
| 6 GiB | 37 layers in RAM, for the CPU (15 GiB) | 1270 tok/s | 43.9 to 44.1 tok/s |
| 6 GiB | 12 GiB of RAM, packed file | 611, 606 tok/s | 33.8, 33.6 tok/s |
| 6 GiB | 4 GiB of RAM, packed file | 452, 451 tok/s | 25.4, 25.1 tok/s |

The rows for the CPU are from the end of December, with the faster way there and back; before, writing took place at 43 to 44
and 32 to 34 tok/s.

Reading them from the disk does not change the logits by a bit, for 200 tokens in chunks and for 60 single steps.

## GLM-5.3-Flash, against GLM-SSD (November 2026, 25 commits after 0.2.0)

GLM-5.3-Flash UD-IQ2_XXS with packed experts (88.8 GiB) on an NVMe drive that reads 6.5 GB/s, greedy, f16 KV cache,
December 2026. The first four rows are with the same peak VRAM (20.0 GiB, the desktop included), 7 to 8 GiB of RAM for
experts, a context of 8448 tokens and the hot experts loaded before the start. The last two are what each engine does
with its default settings.

| | GLM-SSD | Beetle |
|---|---|---|
| Prompt of 512 tokens | 40.9, 41.0 tok/s | 40.9 tok/s |
| Prompt of 2048 tokens | 125.4 tok/s | 125.3 tok/s |
| Prompt of 8192 tokens | 267.5 tok/s | 265 tok/s |
| Decoding after 512 tokens | 4.57 tok/s | 5.09 tok/s |
| Defaults: prompt of 2485 tokens | 126.4, 126.2 tok/s | 129.7, 129.9 tok/s |
| Defaults: 64 tokens after it | 4.34, 4.59 tok/s | 5.3, 5.1 tok/s |

- **Tokens:** with `--repeatable`, and GLM-SSD in its deterministic mode, the same 256 tokens after prompts of 512 and of
  8192 tokens.
- **Logits:** in those runs, and for prompts of 2 to 130 tokens, identical in every digit that GLM-SSD prints.
- **Rounding:** normally the experts' results are added up in the order in which they arrive from the drive, in both
  engines. Then 121 to 125 of 128 tokens are the same, and the others are near-ties.

What is different on purpose:

- The experts that earlier runs used most are always loaded, in the background: the first prompt can start after 6 to 7
  seconds, and in a chat or a server the loading goes on while nobody asks anything. GLM-SSD loads them only with
  `--preload`, and before anything else.
- `--vram` does not count the 0.3 GiB that CUDA itself takes. GLM-SSD's budget does.
- Drafting is off unless asked for: with 86 to 89% of the drafts right it made no real difference (5.5 against 5.4
  tok/s), because the experts of a second token have to be read too.

Not ported: conversations saved to disk, and unloading the model when the server is idle.

## Inkling 2 Mini, against InklingEngine 0.6.0

Inkling-2-Mini UD-Q4_K_XL (16.4 GiB, whole in VRAM), greedy, q6 KV cache, December 2026.

| | InklingEngine | Beetle |
|---|---|---|
| Text of 5344 tokens as the prompt | 4157 tok/s | 3841 tok/s |
| 200 tokens written after it | 121.1 tok/s | 118.9 tok/s |
| 128 tokens written after a short prompt | 128 tok/s | 126.2 tok/s |
| Prompt of 8192 tokens (`bench`) | 4218 tok/s | 4242 tok/s |
| Four requests at once, together | 252 tok/s | 252 tok/s |

- **Tokens:** the same text as InklingEngine for the prompts above, also past the sliding window's ring of 3072 tokens.
- **Streams:** three at once write what each writes alone, except where two tokens are as good as equal.

With the experts of some layers in RAM, computed by a Ryzen 9 5950X with DDR4-3200:

| | InklingEngine | Beetle |
|---|---|---|
| 4 layers in RAM (4.0 GiB): 128 tokens | 63.9 tok/s | 64.0 tok/s |
| 14 layers in RAM (9.4 GiB): 128 tokens | 32.8 tok/s | 32.9 tok/s |
| 14 layers in RAM: prompt of 85 tokens | 147 tok/s | 145 tok/s |
| 14 layers in RAM: prompt of 5344 tokens | 2143 tok/s | 2324 tok/s |

- **Tokens:** the same text as InklingEngine in each case. After the long prompt both write another text with 14 layers
  in RAM than with none, and it is the same other text.
- **Planner:** `--vram 16`, `12` and `10` keep 3, 10 and 14 layers in RAM and write 72, 45 and 33 tok/s.

With a drafter, 3 guesses in each pass:

| | InklingEngine | Beetle |
|---|---|---|
| DFlash2: 128 tokens of code | 156 tok/s | 156 tok/s |
| DSpark: 128 tokens of code | 182 tok/s | 177 tok/s |
| DFlash2: 200 tokens after a prompt of 5344 | 133 tok/s | 133 tok/s |
| DSpark: 200 tokens after a prompt of 5344 | 157 tok/s | 158 tok/s |
| LoRA adapter, no drafter: 80 tokens | 114 tok/s | 114 tok/s |
| LoRA adapter and DFlash2: 80 tokens | 106 tok/s | 105 tok/s |

- **Tokens:** the same text as InklingEngine in each case. With a drafter it can leave the text without one where two
  tokens are as good as equal, and then both engines leave it at the same place for the same other text.
- **Formats:** all 13 quantizations tried, from IQ1_S to Q5_K, write the same 128 tokens in both engines.
- **KV cache:** f16, q8, q5, q4, q8 keys with q4 values and the reverse: the same 200 tokens in both engines.
- **7 guesses in each pass,** 300 tokens: 141.3 tok/s with InklingEngine and 136 with Beetle. Each repeats itself
  exactly, but they leave the text without a drafter at different near-ties, so they don't write the same text.
- **VRAM limits:** with `--vram 14` and `--vram 18` the peak stayed 0.9 to 1.3 GiB below the limit, with and without a
  drafter. A drafter that moves layers to the CPU costs more than it gains (93 against 99 tok/s at 18 GiB), so it is
  then only used if it is named or `--draft` is given.
- **Images:** the encoder's output for a test image is the same to the last digit printed. A picture of 2560 x 2560
  pixels takes 655 ms, 729 ms in InklingEngine.
  Through the server, six requests with one or two pictures, a follow-up question and `reasoning_effort: none` get the
  same answers from both engines when neither drafts. Beetle also drafts in conversations with pictures, which
  InklingEngine does not: 130 to 180 tok/s instead of 125.
- **Linux** writes the same 200 tokens as Windows to the last character, with DFlash2 at 173 tok/s and with `--vram 14`,
  which keeps 5 layers in RAM.
- **Several requests** at once write what each writes alone, also with a drafter, an adapter and 4 layers on the CPU
  together. The one exception found was a choice between two tokens 0.07 apart.
- **Without reasoning** (`none`, or a closed budget) and without tools to call, Beetle opens the answer for the model.
  InklingEngine leaves that to the model, which may then write its thoughts, unseen, where a tool's name would stand.

Training, 8 examples in each step, rank 16:

| | InklingEngine | Beetle |
|---|---|---|
| Conversations of about 600 tokens | 536 tok/s, 20.0 GiB | 534 tok/s, 18.9 GiB |
| Tweets of about 90 tokens | 175 tok/s, 19.2 GiB | 175 tok/s, 18.1 GiB |

- **Adapter:** after 6 steps on conversations it was the same to the last bit. The tweets came out as close to
  InklingEngine's as two runs of InklingEngine are to each other. Beetle's runs are now all the same: InklingEngine
  adds up the size of the gradient in an order that changes from run to run.

## DeepSeek V4 Flash, against DeepSeek-SSD (its only commit, 1f09840)

DeepSeek-V4-Flash IQ2XXS (80.8 GiB) on an NVMe drive that reads 6.5 GB/s, greedy, 64 tokens written, December 2026.
Both engines get the same memory for experts. Beetle needs at least 0.16 GiB of RAM for them, so in the first two rows
it has 0.2 GiB where DeepSeek-SSD has none.

| Experts in VRAM + RAM | | DeepSeek-SSD | Beetle |
|---|---|---|---|
| 4 GiB, prompt of 87 tokens | prompt | 7.6 tok/s | 10.1 tok/s |
| | decoding | 4.2 tok/s | 4.1 tok/s |
| | peak VRAM, the desktop included | 13.7 GiB | 13.0 GiB |
| 4 GiB, prompt of 3220 tokens | prompt | 26.2 tok/s | 39.9 tok/s |
| | decoding | 3.6 tok/s | 3.6 tok/s |
| | peak VRAM | 13.8 GiB | 13.1 GiB |
| 9.9 + 4 GiB, prompt of 87 tokens | prompt | 7.4 tok/s | 10.1 tok/s |
| | decoding | 5.8 tok/s | 6.1 tok/s |
| | peak VRAM | 19.7 GiB | 19.1 GiB |
| 12.9 + 8 GiB, prompt of 87 tokens | prompt | 7.1 tok/s | 10.1 tok/s |
| | decoding | 6.7 tok/s | 7.2 tok/s |
| | peak VRAM | 23.0 GiB | 22.4 GiB |

Without any options Beetle takes 13.9 GiB of VRAM and 12.4 GiB of RAM for experts here and writes 7.5 tok/s.

- **Tokens:** the same text as DeepSeek-SSD for a short question, for code and after a prompt of 3224 tokens.
- **Logits:** identical to the last bit, on Windows, where the two were compared.
- **Rounding:** this model is unusually sensitive, because its activations are rounded to 8 bits between the operations.
  One different last bit before that moves the logits by 0.2 to 0.5 (root mean square), and at a near-tie the text takes
  another turn. Three things do so:
  - *Fast math.* The other families' kernels are compiled with `--use_fast_math`, as in their engines. DeepSeek-SSD's
    are not, so these are built with `build_exact`.
  - *A long prompt in one go or token by token.* Beyond 128 tokens the two add up the window's values in different
    orders. DeepSeek-SSD does the same.
  - *Windows or Linux.* The weights of the chosen experts come from the `exp` and `ln_1p` of the system's library, whose
    last bits differ. Computed in 64 bits and then rounded, all logits are equal on both. The 32-bit ones stayed, since
    they are what DeepSeek-SSD uses.

What is different on purpose:

- Memory for experts is chosen automatically. In DeepSeek-SSD it is a number of slots, and none in RAM unless asked for.
- Parallel requests, a prompt cache, a server with tool calls, and `--margin`, which takes an expert in memory instead of
  one on the drive if its score is nearly as high. With a margin of 0.05 one short chat ran at 9.4 tok/s instead of 7.5.
- Prompts go through in chunks of 2048 tokens. `--chunk 4096` read 3220 tokens at 46.0 instead of 39.5 tok/s, for 0.4 GiB
  more VRAM.

## Qwen3.5 to 3.8, against llama.cpp

This family comes from no other engine. It is compared with llama.cpp b13638: a Qwen3.8-27B at UD-Q4_K_XL (16.2 GiB), greedy,
December 2026. When it writes, the card is at its limit of 390 W. llama.cpp reads the prompt with `-ub 1024 -fa 1`, and its
drafts are 4 per pass, which is its fastest.

| | llama.cpp | Beetle |
|---|---|---|
| Prompt of 4096 tokens | 1575 tok/s | 1405 tok/s |
| Writing, mean of eight chat prompts, without drafts | 41.2 tok/s | 42.6 tok/s |
| The same with drafts | 77.3 tok/s | 85.0 tok/s |

Several requests at once, all tokens together:

| Requests | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| with drafts where they pay | 104 to 108 tok/s | 78 to 82 tok/s | 95 tok/s | 120 tok/s |
| without | 39 tok/s | 64 tok/s | 96 tok/s | 124 tok/s |

- **Logits:** of 256 tokens read one by one, the same one is the most likely after 253, and after 251 when they are read in
  chunks. Where they differ the two best are within 0.1 of each other. The KL divergence is 0.0012 on average and 0.015
  at most. With Qwen3.5-0.8B it is 500 to 503 of 512, and 0.0013 to 0.0014.
- **Tokens:** 200 tokens are the same with drafts and without.
- **Images:** the same answers to questions about a test picture, in slightly different words after some 50 to 600
  characters. Only the 27B's encoder was tried.
- **Prompts:** 18 conversations for Qwen3.5 and 36 for Qwen3.8, with tools and reasoning, are written as the templates in
  the files write them.

How many drafts pay is learned from how many of the last ones were right, up to 5 per pass; `--draft` sets a number. With
two requests, drafting for each in turn is faster than one pass for both; from three on, one pass is.

The automatic context has 135168 tokens on this card, or 102400 with the image encoder.

With the feed-forward blocks of 24 of the 64 layers in RAM, a context of 8192 tokens, and llama.cpp with the same tensors
in RAM (`-ot`):

| | llama.cpp | Beetle |
|---|---|---|
| Prompt of 512 tokens | 547 tok/s | 1077 to 1131 tok/s |
| Prompt of 4096 tokens | 658 tok/s | 1215 tok/s |
| Writing without drafts | 7.8 to 8.0 tok/s | 7.5 to 8.1 tok/s |
| Four prompts of a sentence, with drafts (4 in llama.cpp) | 17.7 to 21.5 tok/s | 17.2 to 21.3 tok/s |

Whole layers in RAM (`-ngl 50`), which take as much VRAM, are no faster in llama.cpp. Both are as fast as the RAM, which
other programs use too. The logits differ by a KL divergence of 0.0008 from those of a chunk in VRAM, and those of single
steps in VRAM by 0.0007.

LoRA adapters: with a random one for all 186 matrices of the 0.8B, of rank 16 and large enough to change 9 of 40 tokens, the
most likely token is the same as in llama.cpp with the same adapter after 39 of 40, and in the last case the two best are
0.004 apart. The difference is as large as without the adapter.

## Muse Glimmer, against llama.cpp

Compared in the same way: both 30B models at UD-Q4_K_XL, greedy, December 2026, each with its drafter from the same
repository in both programs, a DFlash2 at Q4_K_M for 1.5 and a DFlash for 1.0.

| Muse Glimmer 1.5 | llama.cpp | Beetle |
|---|---|---|
| Prompt of 4096 tokens | 1601 tok/s | 1574 tok/s |
| Writing, mean of eight chat prompts, without drafts | 45.0 tok/s | 47.1 tok/s |
| The same with drafts | 110.5 tok/s (7 per pass), 108.6 (15) | 101.3 tok/s |

| Muse Glimmer 1.0 | llama.cpp | Beetle |
|---|---|---|
| Writing without drafts | 42.7 tok/s | 46.0 tok/s |
| Mean of the eight prompts, with drafts | 109 tok/s (7), 112 (15) | 103 tok/s |

Beetle chooses between 7 and 15 drafts by itself; the numbers for llama.cpp are with one or the other set by hand. The
texts are not the same in both, and how much of them can be guessed differs: a pass with 15 drafts takes 41.5 ms in
Beetle and 40.6 in llama.cpp.

- **Logits:** the most likely token is the same after all 24 tokens that were compared, also after 2700 tokens, where the
  windows of most layers have moved on. With 1.0 it is after all 40, with a KL divergence of 0.0012 on average.
- **Images:** prompts have the same number of tokens, and the answers are the same for the first 150 to 290 characters. An
  invoice's number and total are read right. A picture and 300 tokens take 4.1 s, and 8.5 s in llama.cpp, which had no
  drafter in that comparison. With 1.0 it is 4.9 s and 8.6 s.
- **Prompts:** 18 conversations are written as the template in the file writes them. The template of 1.0 leaves out what the
  model wrote before a call; Beetle keeps it.
- **Adapters:** one for all 416 matrices of the layers, of rank 16, makes prompts 6% and writing 5% slower.

The automatic context has 786432 tokens with the drafter, and 143360 with the image encoder in VRAM too. For more, the
encoder stays in RAM.

## LFM 2 to 3, against llama.cpp

Compared in the same way, greedy, December 2026. All of the model is in VRAM. Prompts have 4096 tokens, and llama.cpp reads them
with `-ub 1024 -fa 1`. Writing is the mean of eight chat prompts with 300 tokens each.

| | Prompt, llama.cpp | Beetle | Writing, llama.cpp | Beetle |
|---|---|---|---|---|
| LFM2-1.2B, Q4_K_M | 30,600 tok/s | 29,500 tok/s | 626 tok/s | 784 tok/s |
| LFM3-1.7B, Q8_0 | 20,700 tok/s | 18,300 tok/s | 251 tok/s | 328 tok/s |
| LFM2.5-8B-A1B, UD-Q4_K_XL | 15,900 tok/s | 16,700 tok/s | 349 tok/s | 436 tok/s |
| LFM2.5-24B-A2B, UD-Q4_K_XL | 9,540 tok/s | 9,410 tok/s | 213 tok/s | 274 tok/s |

With `--chunk 2048` LFM3 reads 20,200 tok/s.

Liquid AI's DFlash2 drafters for LFM3-1.7B and LFM3-VL-2B, at Q8_0, with the same eight chat prompts:

| | llama.cpp, without | with 7 drafts | Beetle, without | with 7 or 15, as it chooses |
|---|--:|--:|--:|--:|
| LFM3-1.7B, Q8_0 | 251 tok/s | 329 tok/s | 328 tok/s | 541 tok/s |
| LFM3-VL-2B, Q8_0 | 253 tok/s | 298 tok/s | 332 tok/s | 481 tok/s |

A pass with 7 drafts takes 5.4 ms and one with 15 takes 5.9 ms, where a token without drafts takes 3.0. Greedy texts of 300
tokens leave the ones without drafts only where two tokens are nearly alike: the other one was at most 0.15 behind in
eight comparisons. Both programs check one series of guesses; Liquid AI's own programs check a tree of them, which
accepts more. The DSpark drafters, which are meant for slower devices, are not supported for LFM3.

With the experts of 20 of the 24B's 40 layers in RAM, llama.cpp reads 4096 tokens at 861 tok/s and writes 50 to 51 tok/s, and
Beetle 3270 to 3310 and 57 to 60 tok/s.

- **Logits:** the most likely token is the same after all 40 tokens that were compared with LFM2-1.2B, and after 39 with
  LFM3-1.7B; the KL divergence is 0.003 and 0.007 on average. With experts, a small difference can choose another expert,
  in llama.cpp too: with the 8B, 37 to 38 of 40 are the same and the divergence is 0.04 to 0.05, while llama.cpp on the CPU
  and on the GPU agree with each other after 32, with 0.064. With the 24B the divergence is as large as between those two.
- **Images:** prompts have the same number of tokens. LFM2.5-VL-3B and LFM3-VL-2B answer 33 of 40 short questions about two
  pictures word for word the same, and the others in other words.
- **Prompts:** 18 conversations for LFM3 and 9 for each of the 8B, the 24B and LFM2.5-VL-3B are written as the templates in the
  files write them. The template of LFM2.5-1.2B-Instruct leaves out the calls a model has made; Beetle writes them.
- **Tools:** calls, forced calls, JSON of a schema and three requests at once were tried through the server with LFM2-1.2B,
  LFM3-1.7B, LFM2.5-VL-3B, the 8B and the 24B.

**The decision models**, both at Q8_0. The time is that of a whole request that is new to the server; for d1-2B, the best of
three. For d1-3B llama.cpp had `-np 4 --kv-unified`, with which it too reads only once what several questions share:

| | Tokens | llama.cpp | Beetle |
|---|---|---|---|
| d1-2B, one question | | 12.9 ms | 9.7 ms |
| d1-2B, 20 questions | | 47.6 ms | 38.4 ms |
| d1-2B, a long text | 2982 | 210 ms | 154 ms |
| d1-2B, a picture and two questions | 594 | 90 ms | 83 ms |
| d1-2B, 16 boxes in a picture | | 135 ms | 113 ms |
| d1-3B, three questions, the first after loading | 220 | 60 ms | 43 ms |
| d1-3B, three questions about a long text | 8754 | 301 ms | 281 ms |
| d1-3B, two questions about two pictures | 7294 | 1275 ms | 856 ms |

The tokens of d1-3B are those of all questions, each with the whole text. The probabilities differ by at most 0.012 with
d1-2B, over 18 requests of all kinds, and by at most 0.032 with d1-3B, over 12. One end of a range that d1-2B gave for a
number was three steps of 0.5 away.

The two that hear, at Q8_0 with an encoder in F16, the best of three:

| | Tokens | llama.cpp | Beetle |
|---|---|---|---|
| d1-Omni-2B, one question | | 10.6 ms | 9.9 ms |
| d1-Omni-2B, 20 questions | | 44.5 ms | 36.9 ms |
| d1-Omni-2B, a long text | 2982 | 198 ms | 158 ms |
| d1-Omni-2B, a sound of 9 s and three questions | 207 | 34 ms | 32 ms |
| d1-Omni-2B, a sound of 64 s | 826 | 165 ms | 108 ms |
| d1-Omni-2B, a spoken question and a written one | 121 | 94 ms | 33 ms |
| d1-omni-600M, one question | | 8.6 ms | 5.6 ms |
| d1-omni-600M, 20 questions | | 57 ms | 70 ms |
| d1-omni-600M, three questions about a long text | 8738 | 411 ms | 132 ms |
| d1-omni-600M, a picture and two questions | 3615 | 320 ms | 170 ms |
| d1-omni-600M, a sound of 9 s and three questions | 434 | 57 ms | 39 ms |

All prompts have the same number of tokens as in llama.cpp. Over 26 requests the probabilities of d1-Omni-2B differ by at most
0.019, and how sure it is of a box by 0.035; one end of a range was a step of 1 away. With d1-omni-600M they differ by up to
0.08 over 17 requests, and llama.cpp's own on the CPU and on the GPU by up to 0.05. It answers one question per pass, which is
why many short ones take longer.

If a client's text has the name of a control token in it, such as `<|im_end|>`, llama.cpp gives d1-3B the token itself.
Beetle gives it the characters, as everywhere, and the answers can differ then.

## Gemma 4, against llama.cpp

Compared in the same way, December 2026, with Unsloth's UD-Q4_K_XL files and their drafters. All of the model is in VRAM.
Prompts have 4096 tokens, and llama.cpp reads them with `-ub 1024`, which is faster than its default. Writing is the mean
of eight chat prompts with 300 tokens each. llama.cpp's drafts are 3 or 7 per pass, whichever is faster: 7 with
E4B, and 3 with the others.

| | Prompt, llama.cpp | Beetle | Writing, llama.cpp | Beetle | With drafts, llama.cpp | Beetle |
|---|---|---|---|---|---|---|
| E2B | 23,750 tok/s | 28,500 tok/s | 213 tok/s | 256 tok/s | 240 tok/s | 301 tok/s |
| E4B | 10,000 tok/s | 11,000 tok/s | 124 tok/s | 162 tok/s | 209 tok/s | 251 tok/s |
| 12B | 2,590 tok/s | 2,980 tok/s | 78 tok/s | 87 tok/s | 137 tok/s | 165 tok/s |
| 26B-A4B | 4,590 tok/s | 5,590 tok/s | 121 tok/s | 156 tok/s | 169 tok/s | 233 tok/s |
| 31B | 945 tok/s | 1,060 tok/s | 34.5 tok/s | 37.3 tok/s | 73.7 tok/s | 88.4 tok/s |

With the experts of 24 of the 26B's 30 layers in RAM, llama.cpp writes 31.5 tok/s, or 39.5 with drafts, and Beetle 39.8,
without drafts, which do not pay there (three of the prompts, 100 tokens each). The 31B with 48 of its 60 layers in RAM writes 3.6 tok/s, which is what the RAM
gives.

- **Logits:** over the last 100 of 660 tokens of a conversation, the most likely token is the same after all with the 12B and
  the 31B, with a KL divergence of 0.0011 and 0.0002 on average, and after all with the 26B at 0.0023; llama.cpp differs
  from itself by 0.0005 and 0.0015 with the 12B and the 26B when it reads in other chunks. With E4B it is 59 of 60. These
  numbers are with the usual q8 KV cache. E2B differs more, by up to 0.05, but llama.cpp on the CPU or with other chunks
  differs from itself by 0.07 to 0.17 there.
- **Images:** the encoder's output is within 0.4% of llama.cpp's with E2B, E4B and the 12B. With the 26B and the 31B it
  is within 0.5% of llama.cpp's on the CPU, while llama.cpp's on the GPU is 2 to 3% away from both. Prompts have the same
  number of tokens. Of ten short answers about each of two pictures, 6 to 10 are the same word for word, and the others
  say the same in other words. A picture of 273 tokens takes 33 ms with E2B and E4B, 3 ms with the 12B, and 82 ms with the
  26B and the 31B.
- **Tokens:** the same for a text of 620 KB, and for one of 20 KB that is made of odd characters and special tokens.
- **Prompts:** 26 conversations are written as each of the two templates in the files writes them.
- **Tools:** calls, forced calls, JSON of a schema, three requests at once, also with pictures, and a call from a picture were
  tried through the server with the 26B, and those with pictures with E4B too.

On a card with 24 GB that also runs the desktop, the 31B gets a context of 16384 tokens with its drafter, and the image
encoder visits the GPU from RAM.

## Mistral 5 Nano, against llama.cpp

Compared in December 2026 with Unsloth's files of NemoChonk Nano 95B A7B. None fits in 24 GB of VRAM. llama.cpp has as
many layers in VRAM as fit (`-ncmoe`) and the other experts in RAM, which it reads from the file again when RAM is short;
Beetle keeps the experts of 6 layers in RAM for the CPU with the smallest file, and streams those of the other two from
the SSD. About 20 GB of RAM were free. The prompt has 6000 tokens, and llama.cpp reads it with `-ub 2048`. Writing is the
mean of three chat prompts with 200 tokens each, through the servers, after both have written before.

| | Prompt, llama.cpp | Beetle | Writing, llama.cpp | Beetle | Loss |
|---|---|---|---|---|---|
| UD-IQ2_XXS, 27 GB | 1,700 tok/s | 2,250 tok/s | 61 tok/s | 97 tok/s | 2.10 |
| UD-IQ3_XXS, 41 GB | 870 tok/s | 1,070 tok/s | 31 tok/s | 52 tok/s | 2.00 |
| UD-Q4_K_XL, 53 GB | about 55 tok/s | 870 tok/s | 24 tok/s | 32 tok/s | 1.99 |

The loss is that of `beetle dev loss` over 4000 tokens of this project's texts and code; lower is better. With the 53 GB
file packed (45 GB more on the SSD), prompts of 2048 and 8192 tokens go from 630 and 910 to 930 and 1,100 tok/s, and
writing gets 7 to 10% faster. All of this is of 0.1.0, where drafts did not pay. Since 0.1.1
the 27 GB file writes about 130 tok/s without them and 150 with them.

- **Logits:** after 6000 tokens of plain text, where the attention picks 2048 of the positions, the most likely token is the
  same 24 times out of 24 with 27 GB, with a KL divergence of 0.0007 on average; llama.cpp differs from itself by 0.0005
  when it reads in other chunks. With 41 GB it is the same 40 times out of 40 over a short chat (0.021), and with 53 GB 12
  out of 12 after 500 tokens (0.005).
- **What to compare on:** the model foresees the words of a user badly, with a loss above 6 where the same text outside of a
  message has 2.2. There both engines differ a lot from each other and from themselves, by 0.4 on average.
- **Images:** the encoder's output is 3 to 5% away from llama.cpp's on the CPU, and llama.cpp's on the GPU 7 to 21%. With the
  same effort the answers about a picture are the same. A picture of 747 tokens takes 0.25 s.
- **Tools:** calls, forced calls, JSON of a schema, three requests at once, also with pictures, and a call from a picture were
  tried through the server with 27 GB.
- **Reasoning:** `reasoning_effort` `none` is `low` here, the least the model knows; its own template takes it for
  `high`.

## Hearing, against llama.cpp

Compared in December 2026 on speech of 9 and 64 seconds, as WAV files with 16,000 samples a second. The difference is that of
the embeddings from llama.cpp's on the CPU, relative to their size.

| | Tokens a second of sound | Difference | 64 s of sound take |
|---|---|---|---|
| Gemma 4 E2B, E4B | 25 | 0.3% | 79 ms |
| Gemma 4 12B, which has no encoder but a matrix | 25 | 0.02% | |
| LFM3-Omni, LFM3-Audio | 12.5 | 0.06 to 0.08% | 26 ms |
| LFM2.5-Audio | 12.5 | 0.08 to 0.16% | 68 ms |

Before that, the spectrogram takes 30 to 50 ms on the CPU. Prompts have the same number of tokens as llama.cpp's, also from
an MP3 file with 44,100 samples a second. All five write down the speech as llama.cpp does, but for a word here and there in
the MP3, which each program converts to 16,000 samples a second in its own way.

## Speaking, against llama.cpp

Compared in December 2026 with LFM3-Audio and LFM3-Omni. A moment of speech lasts 80 ms and has 12 codes, from which a second
network makes the sound.

- **Codes:** from the same 71 outputs of the model, choosing the best code each time and in the same order, Beetle chooses the
  codes that llama.cpp chooses on the CPU, but for 1 to 3 of 852 that are exact ties. The samples differ by 0.15 to 0.5%.
- **Speed:** LFM3-Audio reads aloud at 4.8 ms for a moment, 17 times as fast as it is spoken. llama-server takes 7.7 ms,
  10 times. LFM2.5-Audio takes about 4.6 ms. Streamed by the server, the first sound comes about 9 ms after the request.
- **Content:** LFM3-Audio writes down what the three models say word for word right in short sentences, and LFM3's
  German too. In longer answers it gets a few names and short words wrong.
- **LFM2.5-Audio** could not be compared with llama.cpp, which does not speak with it. It was written after Liquid AI's own code,
  and both kinds are checked against plain code on the CPU with small random models.

## Videos, against llama.cpp

Compared in December 2026 on films of 10 to 60 seconds. Both programs let FFmpeg decode them. Beetle only takes the frames
that the model looks at out of it, and prepares them on all cores.

| | Frames, at most | Of a film of 10 s, 720 x 358 | Difference |
|---|---|---|---|
| LFM3-VL, LFM3-Omni | 2 a second, 768 or 384 | 2420 tokens | 0.4% |
| Qwen3.5 to 3.8 | 2 a second, 768 | 2420 | 1.2% |
| Qwen4 | 2 a second, 768 | 2420 | 2.4% |
| Muse Glimmer 1.5 | 2 a second, 600 | 720 | 7% |
| Muse Glimmer 1.0 | 2 a second, 96 | 1280 | 9% |
| Gemma 4 | 32 | about 2200 | |

- **Difference:** of the embeddings from llama.cpp's, relative to their size, for frames that need no resizing but Muse's.
  LFM3's and Muse 1.5's are compared with llama.cpp on the CPU, from which its own ones on the GPU are 1.6% and 10% away. Where
  frames are resized the difference grows to 5%, as FFmpeg does that for llama.cpp, and Beetle does it as Pillow does.
- **Prompts** have the same tokens as llama.cpp's, times included, for LFM3, Qwen and Muse, and the models tell the same story.
  LFM3-Omni hears the speech in a film word for word alike. d1-2B and d1-Omni-2B give the same answers, their probabilities
  within 0.03, in 0.5 s instead of 0.67 s.
- **Gemma** gets 32 frames of 70 tokens with their times as in Google's own code. llama.cpp shows it four frames a second as
  images of up to 280 tokens, with a time every five seconds: twice the tokens for a film of 10 seconds, and E2B then got the
  times wrong that it told right here.
- **Speed:** a minute in full HD becomes 11,400 tokens for LFM3-VL in 2.1 s, and in 4.0 s in llama.cpp.
- **Another rate:** the times come from the average number of frames a second and not from the one that the file names, which
  for videos of a phone can be several times higher.

## The image encoder

The families' encoders are one now. It computes in half precision on the tensor cores, as Inkling's did before. Times on
the RTX 3090:

| | Tokens of the picture | Before | Now |
|---|---|---|---|
| Qwen4 | 532 | 136 ms | 50 ms |
| Qwen4 | 2088 | 943 ms | 321 ms |
| Inkling 2 | 1024 | 99 ms | 88 ms |
| Inkling 2 | 4096 | 661 ms | 628 ms |
| Muse Glimmer 1.5 | 1089 | | 384 ms, or 555 ms from RAM |

Qwen4's embeddings have a cosine of at least 0.9996 with those from before, and Inkling's have the same first four digits.
Muse's differ by 2% from those of a version in single precision.
