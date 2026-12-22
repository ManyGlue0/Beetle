# Training a LoRA adapter

`monopoly train` teaches a model a style or a subject from examples, on your own GPU. It writes a LoRA adapter, a small
file that is loaded beside the model with `--lora`; the model itself stays as it is. It learns on the quantized file you
already run, so there is nothing else to download or convert. For now it works with Inkling 2.

```
monopoly train inkling-2-mini tweets.jsonl --dry-run
monopoly train inkling-2-mini tweets.jsonl
monopoly chat  inkling-2-mini --lora tweets-lora.gguf
```

Start with `--dry-run`: it reads the data and trains nothing. It tells how many rows were kept and how many were left
out, with the reason and an example, how many tokens there are, and shows a few examples as the model will see them,
with the parts it learns marked.

## Data

Files, folders of files, or a dataset on Hugging Face as `owner/name`: `.json`, `.jsonl`, `.parquet`, and `.txt` or
`.md` documents.

- **Hugging Face:** a dataset is downloaded once, to `~/.monopoly/datasets`. `--config` and `--split` choose a part of
  it; the dry run lists them. If a dataset's files have different columns, those with conversations or with questions
  and answers are used, and the others are named. The token in `HF_TOKEN`, or the one `hf auth login` saved, is sent
  only for a dataset that asks for it.
- **Conversations** in OpenAI's or ShareGPT's form, with tool calls, their results and `<think>` reasoning.
- **Pairs:** `prompt` and `completion`, Alpaca's `instruction`, `input` and `output`, and other columns that are named
  like a question and an answer.
- **Text in another model's chat format:** ChatML, Llama 2 and 3, Gemma, Zephyr, Alpaca, Human / Assistant.
- **Plain text:** all of it is learned, in pieces of `--max-len` tokens.
- **Tools** in a `tools` column or in a system prompt in Hermes' form become the model's own tool list.
- **Left out:** rows with images, with tool calls in a form only another model knows or that are not valid JSON, and
  repeated rows.

Conversations are written in the model's own chat format, and only the assistant's turns are learned: answers, tool
calls and reasoning. One longer than `--max-len` ends at the last answer that fits.

The examples tell the model to think as hard as it does when a request doesn't say; `--think` sets another effort. If
the data has no reasoning, the model learns to answer without it at that effort.

## Options

| Option | If not given | |
|---|---|---|
| `--out FILE` | `DATA-lora.gguf` | the adapter; also written every `--save-every` steps. A file that exists is not replaced |
| `--epochs N` | 1 | how often to go through the examples, `0.5` for half of them; or `--steps N` |
| `--batch N` | 8 | examples in each step |
| `--rate X` | 2e-4 | the highest learning rate: it rises over the first 5% of the steps, then falls to a tenth |
| `--rank N`, `--alpha X` | 16, twice the rank | size and strength of the adapter, on the attention matrices of every layer |
| `--max-len N` | 2048 | tokens of an example at most |
| `--limit N` | all | rows to read of each file |
| `--seed N` | 0 | order of the examples and first values of the adapter |

The optimizer is AdamW without weight decay, with gradients clipped to a norm of 1. With 200 examples or more, 5% of
them (100 at most) are kept aside, and the loss on them is shown before and after the training.

## Memory and speed

The whole model has to be in VRAM, on an RTX 30 card or later. On a card with 24 GB that means a file up to the size of
UD-Q4_K_XL, with about 3 GiB beside it for `--max-len 2048`. Whether it fits is worked out before anything is loaded; if
it doesn't, the message names a `--max-len` that does.

An RTX 3090 learns from 530 tokens per second with conversations of about 600 tokens. Very short examples take longer
for each token, as each one is a pass through the whole model: 175 tokens per second for tweets of 90.

The same data, options and seed give the same adapter, to the last bit.

## How it works

The weights stay quantized. A product decodes them to bf16 as it goes and runs on the tensor cores; everything between
products is f32. Of the forward pass only the input of each of the 48 layer passes is kept. The backward pass computes
each of them again, with the experts that were chosen the first time, and goes back through it.
