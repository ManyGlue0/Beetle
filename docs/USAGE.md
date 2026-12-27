# Using Beetle

[Models](#models) · [What goes where](#what-goes-where) · [KV cache](#kv-cache) · [Chatting](#chatting) ·
[Pictures, sounds and videos](#pictures-sounds-and-videos) · [Speech](#speech) · [Drafts](#drafts) ·
[LoRA adapters](#lora-adapters) · [Decisions](#decisions) · [Updating and removing](#updating-and-removing) ·
the server has [a page of its own](SERVER.md)

`beetle --help` lists the commands, and `beetle run --help` the options, with those that only some families have
apart.

## Models

`pull` downloads the largest version that fits in VRAM, or the one after a colon, as in
`qwen4-35b:UD-Q4_K_XL`; `--dry-run` only tells which, `--images` adds the image encoder. A download that was interrupted
goes on with the same command. Models go to `~/.beetle/models`, or to the first of the folders in `BEETLE_MODELS`;
`beetle list` shows those that are there, in LM Studio's folder too if it is named in `BEETLE_MODELS`. Any model can
also be given by its `.gguf` file or folder, and one from another repository on Hugging Face as
`owner/name:quantization`.

## Whose files

It does not matter who made a GGUF file, only which family the model is of and which formats its matrices have. Files by
Unsloth, Atomic Chat and others work, and so do those made with GSQ and RCO, which choose better values and a format for
each matrix, but no new formats:

```
beetle pull ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF:IQ3_S
beetle pull AtomicChat/Qwen4-35B-A3B-GGUF:AD-IQ4_XS
```

`pull` looks at the formats first and says so if there is one that Beetle does not read. It takes a drafter along if the
repository has one, and the n-gram table of Qwen4 if that is in a folder `ngram` for all versions together: the smallest,
if there are several. If you download by hand, leave that folder beside the model's file.

| | Formats |
|---|---|
| Most families | F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q5_1, Q5_0, Q4_K, Q4_1, Q4_0, Q3_K, Q2_K, Q2_0, all IQ1 to IQ4, MXFP4 |
| Inkling | the same without Q4_1, Q4_0 and Q2_K, but with NVFP4 for the experts, which cannot be floats |
| GLM | F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, IQ4_XS, IQ3_XXS, IQ2_S, IQ2_XXS |
| DeepSeek | only files like antirez's: experts in IQ2_XXS and Q2_K, the rest in Q8_0, F16 and F32 |

The ternary formats TQ1_0 and TQ2_0 are not read. Names like Q4_K_M or UD-Q4_K_XL stand for a mix of these formats.

## What goes where

What does not fit is worked out when the model is loaded: smaller chunks of the prompt come first, then a context of
16384 tokens instead of 32768, then no drafting, then experts in RAM. Dense models keep parts of some layers in RAM too,
and draft all the same, which pays there most. `--ctx`, `--kv`, `--draft`, `--cpu-layers` and `--vram` decide it
instead. `beetle plan qwen4-35b` tells what goes where without loading anything.

GLM's experts are kept where they are used most: in VRAM, in RAM (`--ram` GiB) or on the SSD. Which ones those are is
noted in `hot-experts.txt` beside the model, so that the next run starts with them; `--forget` leaves the file alone.
`beetle pack glm-5.3-flash` copies all experts into one file beside the model, once: each then takes one read instead
of three. It takes as much room as the experts do in the model, 89 GiB for GLM-5.3-Flash.

The other families but Inkling do the same when their experts fit neither in VRAM nor in the free RAM, or need more RAM
than `--ram` allows. Packing helps them too: Qwen4 then reads prompts twice as fast, and Mistral 5 Nano up to one and a
half times. For Qwen4, `--chunk 4096` makes long prompts faster still, but takes VRAM from the experts.

Of Mistral 5 Nano, `mistral-5-nano:UD-IQ2_XXS` (27 GB) writes fastest. The usual `UD-IQ3_XXS` (41 GB) foresees texts
almost as well as `UD-Q4_K_XL` (53 GB) and is much faster than that: [the
numbers](PORTS.md#mistral-5-nano-against-llamacpp).

## KV cache

What a model has read is kept in the KV cache, and `--kv` says how exactly. Smaller formats leave room for a longer context:

| `--kv` | Size | |
|---|--:|---|
| `f16` | 100% | the most exact |
| `q8` | 53% | |
| `q6` | 41% | |
| `q5` | 34% | |
| `q4` | 28% | the least exact |

Two of them with a colon are for keys and values, as in `--kv q8:q4`. If nothing is said, Gemma, Mistral and LFM have `q8`,
Qwen, Inkling and Muse `q6`, and d1 and GLM `f16`. GLM can only have `f16` or `q8`, and DeepSeek has a compressed cache of its
own, without a choice. `beetle plan qwen4-35b --kv q4` tells how much context fits.

## Chatting

```
beetle chat qwen4-35b --system "Answer in one sentence." --think low
beetle run qwen4-35b "The three largest moons of Jupiter are" -n 100 --temperature 0
```

`chat` holds a conversation, in which only what is new has to be read. `/new` starts another one, `/exit` leaves, and
Ctrl+C stops an answer. `run` just continues a text. `--think` tells how long a reasoning model may think: `off`, `low`,
`medium`, `high` or `xhigh`, as far as the model knows them.

`--temperature`, `--top-p`, `--top-k` and `--seed` choose how the next token is drawn. Without them it is done as the
model's file recommends.

## Pictures, sounds and videos

`--images` loads the image encoder, an `mmproj-*.gguf` in the model's folder or the one above, or the file named with
`--images=FILE`. In `chat`, `/image FILE` then shows the model a picture. The same option gives ears to the models whose
file has them, and `/audio FILE` plays them a WAV, MP3, FLAC, Ogg Vorbis or AAC file: Gemma 4 E2B, E4B and 12B,
LFM3-Omni, LFM3-Audio and LFM2.5-Audio. The last two write down what they hear with `--system "Perform ASR."`.

`/video FILE` shows a video to Gemma 4, Muse, LFM3-VL, LFM3-Omni, Qwen3.5 to 3.8 and Qwen4. They get some of its frames
with their times, two a second for most; only LFM3-Omni hears its sound too. [FFmpeg](https://ffmpeg.org) has to be
installed for that: `winget install Gyan.FFmpeg` on Windows, `sudo apt install ffmpeg` on Ubuntu.

## Speech

LFM3-Audio, LFM3-Omni and LFM2.5-Audio also speak:

```
beetle pull lfm3-audio-2b --images
beetle say lfm3-audio-2b "Good morning! The coffee is ready." --voice male -o morning.wav
beetle chat lfm3-audio-2b --voice
```

`say` reads a text aloud, or writes the speech to a WAV file with `-o`. In `chat`, `--voice` has the answers spoken
while they are written, and `/save FILE` keeps the last one. The LFM3 models have a female and a male voice and speak 18
languages, which `--lang de` chooses; LFM2.5-Audio speaks English with four voices, from `us-female` to `uk-male`, and
has one voice of its own in `chat`. FFmpeg plays the sound, so it has to be installed for all but `-o`.

## Drafts

Inkling, Muse, Gemma, LFM3-1.7B and LFM3-VL-2B write faster with a second, small model that guesses their next tokens.
For Inkling that is a DSpark file (`dspark-*.gguf`) or the folder of a DFlash2, for Muse and LFM a DFlash or DFlash2 file
(`*dflash*.gguf`), and for Gemma the assistant of its size (`mtp-*.gguf`). `pull` downloads it with the model. One in the
model's folder or the one above is used without asking;
`--drafter` names another, and `--draft 0` does without. Mistral 5 Nano has one too (`mtp-*.gguf`), used if enough of its
experts still fit in VRAM beside it: on a card with 24 GB, `UD-IQ2_XXS` writes about 150 tokens per second with it and 130
without.

## LoRA adapters

`--lora FILE` loads an adapter, in llama.cpp's format, that changes how Qwen3.5 to 3.8, Muse, LFM, Gemma or Inkling
write. `beetle train` makes one for Inkling from your own examples or from a dataset on Hugging Face: see
[docs/TRAINING.md](TRAINING.md).

## Decisions

Liquid AI's d1 models do not write. They read a text, pictures, a video or a sound, and tell how likely each answer to a
question is:

```
beetle decide d1-2b "I was charged twice and nobody answers!" --ask "Is the customer angry?" \
    --ask "Which team should handle this? billing | shipping | technical"
```

`--image FILE` shows a picture, and `--audio FILE` plays a sound to d1-Omni-2B or d1-omni-600M. The second is the
smallest and fastest, but understands less, speech above all. `--video FILE` shows a video, without its sound, to d1-2B
or d1-Omni-2B. `--request FILE.json` takes a request as the server does, with more kinds of questions: scores, and with
d1-2B and d1-Omni-2B also numbers, places in a picture, and several answers at once. The question itself can be spoken
for d1-Omni-2B.

## Updating and removing

The command that installed Beetle also updates it; close Beetle first. The models stay where they are.

To remove it, delete its folder, and `.beetle` in your home folder, which has the downloaded models:

- **Windows:** `%LOCALAPPDATA%\Programs\Beetle`, and its entry in your `Path`, under "Edit environment variables for your
  account".
- **Linux:** `~/.local/share/beetle`, and the link `~/.local/bin/beetle`.
