# Monopoly

One inference engine for many model families, on a single NVIDIA GPU. Models that don't fit in VRAM run some
layers or their experts on the CPU, or stream the experts from an SSD.

**Status: early development.** Qwen4 is complete and [as fast as in FlashQwen](docs/PORTS.md): in the terminal and as a
server, with images, parallel requests and speculative decoding by its drafting head. If a model does not fit in VRAM,
the experts of some layers stay in RAM, where the CPU computes them, and most families can stream them from an SSD.
GLM-5.3-Flash, with 89 GiB of experts streamed from an SSD, is as fast as in GLM-SSD and gives the same tokens. Inkling
2 has everything InklingEngine has: both of its drafters, images, LoRA adapters and [training them](docs/TRAINING.md),
and experts in RAM if VRAM is short. DeepSeek V4 Flash, 81 GiB and streamed from an SSD too, gives the same tokens as
DeepSeek-SSD, reads prompts faster and writes about as fast or a little faster. The dense models from Qwen3.5 to 3.8,
Muse Glimmer, LFM from 2 to 3, Gemma 4 and Mistral 5 Nano are new here, with images, parallel requests and LoRA
adapters, and all but LFM with drafts. Layers that do not fit in VRAM run on the CPU. Some of these models take sounds and
videos too, and three of LFM's speak. So is d1 new, which answers questions with probabilities instead of writing.

The plan is in [docs/DESIGN.md](docs/DESIGN.md), and [docs/ADDING-A-FAMILY.md](docs/ADDING-A-FAMILY.md) tells how to
add a family.

Monopoly brings four engines together, and adds to them:

| Family | Comes from |
|---|---|
| Qwen4 | [FlashQwen](https://github.com/ManyGlue0/FlashQwen) |
| Inkling 2 | [InklingEngine](https://github.com/ManyGlue0/InklingEngine) |
| GLM-5.3-Flash | [GLM-SSD](https://github.com/ManyGlue0/GLM-SSD) |
| DeepSeek V4 Flash | [DeepSeek-SSD](https://github.com/ManyGlue0/DeepSeek-SSD) |
| Qwen3.5 to 3.8, the dense ones (tried: 3.5 with 0.8B and 3.8 with 27B) | written for Monopoly |
| Muse Glimmer 1.0 and 1.5 | written for Monopoly |
| Gemma 4: E2B, E4B, 12B, 26B-A4B and 31B | written for Monopoly |
| Mistral 5 Nano | written for Monopoly |
| LFM 2, 2.5 and 3, dense, with experts, with images, with ears and with a voice; the decision models d1-2B, d1-3B, d1-Omni-2B and d1-omni-600M | written for Monopoly |

## Building

Needs Rust, the CUDA toolkit (tested with 12.9) and, on Windows, the Visual Studio C++ build tools. To run it, an RTX 20
or GTX 16 card or later with a driver for CUDA 12.4 or later. Developed on Windows; on Linux it was tested in WSL.

```
cargo build --release
cargo test                      # needs the GPU
```

```
monopoly pull qwen4-35b
monopoly chat qwen4-35b
monopoly run qwen4-35b "The three largest moons of Jupiter are"
monopoly bench qwen4-35b
monopoly serve qwen4-35b --parallel 4 --images
```

`pull` downloads the largest version that fits in VRAM, or the one after a colon, as in
`qwen4-35b:UD-Q4_K_XL`; `--dry-run` only tells which, `--images` adds the image encoder. A download that was interrupted
goes on with the same command. Models go to `~/.monopoly/models`, or to the first of the folders in `MONOPOLY_MODELS`;
`monopoly list` shows those that are there, in LM Studio's folder too if it is named in `MONOPOLY_MODELS`. Any model can
also be given by its `.gguf` file or folder, and one from another repository on Hugging Face as
`owner/name:quantization`.

What does not fit is worked out when the model is loaded: smaller chunks of the prompt come first, then a context of
16384 tokens instead of 32768, then no drafting, then experts in RAM. Dense models keep parts of some layers in RAM too, and draft all the same, which pays there most.
`--ctx`, `--kv`, `--draft`, `--cpu-layers` and `--vram` decide it instead. `monopoly run --help` lists the options, with
those that only some families have apart. `monopoly plan qwen4-35b` tells what goes where without loading anything.

GLM's experts are kept where they are used most: in VRAM, in RAM (`--ram` GiB) or on the SSD. Which ones those are is
noted in `hot-experts.txt` beside the model, so that the next run starts with them; `--forget` leaves the file alone.
`monopoly pack glm-5.3-flash` copies all experts into one file beside the model, once: each then takes one read instead of
three. It takes as much room as the experts do in the model, 89 GiB for GLM-5.3-Flash.

The other families but Inkling do the same when their experts fit neither in VRAM nor in the free RAM, or need more RAM
than `--ram` allows. Packing helps them too: Qwen4 then reads prompts twice as fast, and Mistral 5 Nano up to one and a
half times. For Qwen4, `--chunk 4096` makes long prompts faster still, but takes VRAM from the experts.

Of Mistral 5 Nano, `mistral-5-nano:UD-IQ2_XXS` (27 GB) writes fastest. The usual `UD-IQ3_XXS` (41 GB) foresees texts almost
as well as `UD-Q4_K_XL` (53 GB) and is much faster than that: [the numbers](docs/PORTS.md#mistral-5-nano-against-llamacpp).

`--images` loads the image encoder, an `mmproj-*.gguf` in the model's folder or the one above, or the file named with
`--images=FILE`. In `chat`, `/image FILE` then shows the model a picture. The same option gives ears to the models whose
file has them, and `/audio FILE` plays them a WAV, MP3, FLAC, Ogg Vorbis or AAC file: Gemma 4 E2B, E4B and 12B, LFM3-Omni,
LFM3-Audio and LFM2.5-Audio. The last two write down what they hear with `--system "Perform ASR."`.

`/video FILE` shows a video to Gemma 4, Muse, LFM3-VL, LFM3-Omni, Qwen3.5 to 3.8 and Qwen4. They get some of its frames with
their times, two a second for most; only LFM3-Omni hears its sound too. [FFmpeg](https://ffmpeg.org) has to be installed for
that: `winget install Gyan.FFmpeg` on Windows, `sudo apt install ffmpeg` on Ubuntu.

Inkling, Muse and Gemma write faster with a second, small model that guesses their next tokens. For Inkling that is a
DSpark file (`dspark-*.gguf`) or the folder of a DFlash2, for Muse a DFlash or DFlash2 file (`dflash-*.gguf`), and for
Gemma the assistant of its size (`mtp-*.gguf`). One in the model's folder or the one above is used without asking;
`--drafter` names another, and `--draft 0` does without. Mistral 5 Nano has one too (`mtp-*.gguf`), but on a card with 24 GB
its experts need the room more, and it writes faster without.

LFM3-Audio, LFM3-Omni and LFM2.5-Audio also speak:

```
monopoly pull lfm3-audio-2b --images
monopoly say lfm3-audio-2b "Good morning! The coffee is ready." --voice male -o morning.wav
monopoly chat lfm3-audio-2b --voice
```

`say` reads a text aloud, or writes the speech to a WAV file with `-o`. In `chat`, `--voice` has the answers spoken while they
are written, and `/save FILE` keeps the last one. The LFM3 models have a female and a male voice and speak 18 languages, which
`--lang de` chooses; LFM2.5-Audio speaks English with four voices, from `us-female` to `uk-male`, and has one voice of its own
in `chat`. FFmpeg plays the sound, so it has to be installed for all but `-o`.

`--lora FILE` loads an adapter, in llama.cpp's format, that changes how Qwen3.5 to 3.8, Muse, LFM, Gemma or Inkling write.
`monopoly train` makes one for Inkling from your own examples or from a dataset on Hugging Face: see [docs/TRAINING.md](docs/TRAINING.md).

Liquid AI's d1 models do not write. They read a text, pictures, a video or a sound, and tell how likely each answer to a question is:

```
monopoly decide d1-2b "I was charged twice and nobody answers!" --ask "Is the customer angry?" \
    --ask "Which team should handle this? billing | shipping | technical"
```

`--image FILE` shows a picture, and `--audio FILE` plays a sound to d1-Omni-2B or d1-omni-600M. The second is the smallest and
fastest, but understands less, speech above all. `--video FILE` shows a video, without its sound, to d1-2B or d1-Omni-2B.
`--request FILE.json` takes a request as the server does, with more kinds of questions: scores, and with d1-2B and
d1-Omni-2B also numbers, places in a picture, and several answers at once. The question itself can be spoken for d1-Omni-2B.

## The server

`monopoly serve` speaks the OpenAI API at `http://127.0.0.1:8080/v1`: `/chat/completions`, `/completions`, `/audio/speech` and
`/models`, whole or streamed.

- **Reasoning** comes as `reasoning_content`. A request sets how much with `reasoning_effort` and limits it with
  `thinking_token_budget`. Reasoning that goes in circles is closed, so that the model answers.
- **Images** as `image_url` parts with a base64 `data:` URL. Other URLs are refused: the server fetches nothing.
- **Sounds** as `input_audio` parts, with the file in base64, for models that can hear.
- **Videos** as `video_url` parts, also with a `data:` URL, if FFmpeg is installed. They can have about 190 MB.
- **Speech:** `/audio/speech` reads a text aloud as `wav`, `pcm`, `mp3`, `opus`, `aac` or `flac`; the last four need FFmpeg.
  Chat answers are spoken with `"modalities": ["text", "audio"]`, and a later request can name one by its `id` instead of
  sending it back. The server remembers the last 1000.
- **Tools**, with `tool_choice` as `auto`, `none`, `required` or a function.
- **Structured output** with `response_format`: `json_object` or `json_schema`.
- **Prompt cache:** a request that goes on from an earlier one reads only what is new.
- **Decisions:** with a d1 model, `/v1/systemone` answers questions about a `state`, in the format llama.cpp has for it.
- **`--parallel N`** answers up to 8 requests at the same time, each with a context of its own. Others wait.
- **Access:** without a key it answers this machine only. To let others in, give it `--host` and a key in
  `MONOPOLY_API_KEY`.

The kernels are compiled for the GPU of the building machine. Set `MONOPOLY_CUDA_ARCHS=75,80,86,89,90,120` for others.

## License

MIT, see [LICENSE](LICENSE). Third-party material is listed in [NOTICE](NOTICE).
