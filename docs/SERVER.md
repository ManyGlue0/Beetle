# The server

`monopoly serve` speaks the OpenAI API at `http://127.0.0.1:8080/v1`: `/chat/completions`, `/completions`,
`/audio/speech` and `/models`, whole or streamed. Any program that lets you set the address of an OpenAI server can use
it.

```
monopoly serve qwen4-35b --images --parallel 4

curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"messages": [{"role": "user", "content": "Name three moons of Jupiter."}]}'
```

- **Reasoning** comes as `reasoning_content`. A request sets how much with `reasoning_effort` and limits it with
  `thinking_token_budget`. Reasoning that goes in circles is closed, so that the model answers.
- **Images** as `image_url` parts with a base64 `data:` URL. Other URLs are refused: the server fetches nothing.
- **Sounds** as `input_audio` parts, with the file in base64, for models that can hear.
- **Videos** as `video_url` parts, also with a `data:` URL, if FFmpeg is installed. They can have about 190 MB.
- **Speech:** `/audio/speech` reads a text aloud as `wav`, `pcm`, `mp3`, `opus`, `aac` or `flac`; the last four need
  FFmpeg. Chat answers are spoken with `"modalities": ["text", "audio"]`, and a later request can name one by its `id`
  instead of sending it back. The server remembers the last 1000.
- **Tools**, with `tool_choice` as `auto`, `none`, `required` or a function.
- **Structured output** with `response_format`: `json_object` or `json_schema`.
- **Prompt cache:** a request that goes on from an earlier one reads only what is new.
- **Decisions:** with a d1 model, `/v1/systemone` answers questions about a `state`, in the format llama.cpp has for it.
- **`--parallel N`** answers up to 8 requests at the same time, each with a context of its own. Others wait.
- **Access:** without a key it answers this machine only. To let others in, give it `--host` and a key in
  `MONOPOLY_API_KEY`.
