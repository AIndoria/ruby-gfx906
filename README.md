<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/ruby-logo-dark.svg">
    <img alt="ruby" src="assets/brand/ruby-logo-light.svg" width="420">
  </picture>
</p>

<p align="center"><b>A fast LLM inference engine for AMD gfx906 GPUs (Instinct MI50).</b></p>

---

ruby runs GGUF models on gfx906 with its own GPU kernels: native-quant matvecs, int8 prefill GEMMs, fused
Gated DeltaNet layers, split-K attention and MTP speculative decoding. Output quality is held to llama.cpp's:
every kernel has to pass a KLD gate against a llama.cpp reference before it ships.

## Status

Pre-release. The engine code lands here with v1.0.

## v1.0 scope

| | |
|---|---|
| Models | Qwen3.8-27B and its fine-tunes, Inkling 2 Mini (UD-Q4_K_XL), Qwen 4 when it ships |
| Decoding | MTP speculative decoding (lossless), GPU sampling |
| Server | OpenAI-compatible, tool calls, thinking, up to 8 parallel slots |
| Context | Up to 262K, f16 or q8_0 KV cache |
| Input | Text and images |

## Requirements

- A gfx906 GPU. Developed and tested on an Instinct MI50 32 GB.
- ROCm with gfx906 support, CMake 3.21 or newer.

## Build

Coming with v1.0.

## Credits

ruby vendors [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT, CPU only) for the GGUF reader, the reference
dequantisers, the tokenizer, chat templates and the sampler. All GPU code is ruby's own.

## License

[MIT](LICENSE)
