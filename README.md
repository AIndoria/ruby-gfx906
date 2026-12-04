<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-dark.svg">
    <img alt="Ruby: fast LLM inference for AMD gfx906 GPUs" src="assets/brand/banner-light.svg" width="100%">
  </picture>
</p>

<h3 align="center">An LLM inference engine written only for the AMD MI50 / MI60 / Radeon VII.</h3>
<p align="center">Loads the GGUF files you already use, matches llama.cpp's output quality, and runs faster.</p>

<p align="center">
  <a href="#status"><b>Status</b></a> · <a href="docs/architecture.md">Architecture</a> ·
  <a href="#benchmarks">Benchmarks</a> · <a href="docs/env.md">Settings</a> ·
  <a href="https://github.com/G0ldd1/ruby-gfx906/discussions">Discussions</a>
</p>

<p align="center">
  <img alt="gfx906" src="https://img.shields.io/badge/GPU-MI50%20%2F%20MI60%20%2F%20Radeon%20VII-d4143f">
  <img alt="ROCm 7.14" src="https://img.shields.io/badge/ROCm-7.14-informational">
  <img alt="tested on MI50 32 GB" src="https://img.shields.io/badge/tested%20on-MI50%2032%20GB-success">
  <img alt="status: pre-release" src="https://img.shields.io/badge/status-pre--release-orange">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-blue"></a>
  <a href="https://ko-fi.com/g0ldd1"><img alt="Support on Ko-fi" src="https://img.shields.io/badge/Ko--fi-support%20Ruby-ff5e5b?logo=ko-fi&logoColor=white"></a>
</p>

---

Ruby runs GGUF models on gfx906 with its own GPU kernels: native-quant matvecs, int8 prefill GEMMs, fused
Gated DeltaNet layers, split-K attention and MTP speculative decoding. Weights are repacked losslessly at load,
so there are no special model files. Output quality is held to llama.cpp's: every kernel has to pass a KLD gate
against a llama.cpp reference before it ships.

## Status

Pre-release. v1.0 is the first public release. Qwen3.8-27B (text and images) and Inkling 2 Mini are done; the
release checks are running. Follow along in the [progress thread](https://github.com/G0ldd1/mi50-playground/discussions/3).

| | v1.0 scope |
|---|---|
| Models | Qwen3.8-27B and its fine-tunes, Inkling 2 Mini (UD-Q4_K_XL) and its fine-tune Caveling 2 Mini (Q4_K_M) |
| Decoding | MTP speculative decoding (lossless), GPU sampling |
| Server | OpenAI-compatible, streaming, tool calls, thinking |
| Context | Up to 262K, f16 or q8_0 KV cache; q8_0 is the faster one at long context |
| Input | Text and images (v1.0 encodes images on the CPU: a few seconds an image; GPU encoder in v1.1) |

### Roadmap

- **Done:** Qwen3.8-27B (decode, prefill, MTP, four files), image input, context up to 262K with f16 or q8_0 KV,
  a new long-context attention kernel, Docker and a fit check
- **Done for Inkling 2 Mini:** decode and prefill kernels, a captured decode graph, split attention past 2K keys,
  an optional q8_0 KV cache, MoE prefill on int8 MMQ, chat with thinking and tool calls, and the Caveling 2 Mini
  fine-tune (KLD 0.0046, same top 98 %)
- **Before v1.0:** a long-context quality check (KLD at 128K+), a sustained-load test, a speed and quality table
  for popular Qwen and Inkling fine-tunes, then the public release
- **v1.1:** Qwen3.6-35B-A3B (MoE: groundwork for Qwen 4) and the Qwen3.5-9B family; Qwen's main decode kernel
  handles several tokens per weight read (cheaper MTP, better scaling to 8 slots), then n-gram drafting; faster
  Qwen prefill; the image encoder on the GPU; speed fixes for fine-tunes that run slower than llama.cpp
- **Later:** Qwen 4 when it ships

## How it works

Ruby repacks the GGUF weights at load, runs decode, prefill and MTP on its own gfx906 kernels, and serves
the result over an OpenAI-compatible API. See the [architecture diagram](docs/architecture.md).

## Benchmarks

Every measured result goes into [`bench/results.csv`](bench/results.csv), with the commit, the KLD and a same-day
llama.cpp-gfx906 baseline on the same file. [`bench/chart.py`](bench/chart.py) draws the charts and
[`bench/README.md`](bench/README.md) (per-model tables and the full run history).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/decode_mtp-dark.svg">
  <img alt="Decode speed with MTP, Ruby vs llama.cpp-gfx906, per model" src="bench/charts/decode_mtp-light.svg" width="100%">
</picture>

## Requirements

- A gfx906 GPU. Developed and tested on an Instinct MI50 32 GB. 16 GB cards run Qwen3.8-27B at IQ3_XXS
  with about 38K of context (`--kv q8_0`; checked with a simulated 16 GB limit).
- ROCm with gfx906 support (developed on ROCm 7.14), CMake 3.21 or newer.

## Build

The easiest route is Docker: the image brings a ROCm build that still supports gfx906, so the host only needs the
`amdgpu` driver. [docs/quickstart.md](docs/quickstart.md) goes from a fresh machine to a running server, and
[docs/clients.md](docs/clients.md) covers Open WebUI, SillyTavern, pi and the OpenAI SDK.

```bash
docker build -t ruby .
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 -v ~/models:/models -e MODEL=Qwen3.8-27B-UD-IQ3_XXS.gguf ruby
```

Native build, with a ROCm whose rocBLAS includes gfx906:

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
ninja -C build g9-server
build/bin/g9-server Qwen3.8-27B-UD-IQ3_XXS.gguf --mtp 1
```

Ruby checks that the model fits before loading it, picks the largest context that fits when you don't set one,
and says what to change when something doesn't fit.

## Help

- [Troubleshooting](docs/troubleshooting.md): GPU not found, out of memory, model won't load, server unreachable,
  slow speed.
- [FAQ](docs/faq.md): which file to download, other GPUs, several GPUs, RAM offload, fine-tunes, apps.
- [Security](SECURITY.md): API key, binding, and how to report a vulnerability.

## Support

Questions, results from your own card and model requests go in
[Discussions](https://github.com/G0ldd1/ruby-gfx906/discussions). Bugs go in Issues. If Ruby saves you time or
money, you can [support it on Ko-fi](https://ko-fi.com/g0ldd1).

## Credits

Ruby vendors [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT, CPU only) for the GGUF reader, the reference
dequantisers, the tokenizer, chat templates, the sampler and the image encoder (mtmd, run on the CPU); see
[third_party/README.md](third_party/README.md) for the version, the local changes and the libraries it brings.
Ruby's GPU kernels are its own, built on ggml's quant formats, lookup tables and per-block dot products
(`vecdotq.cuh`). The decode matvec in `src/mv_row.inc` is ported from the gfx906 patch in
[mi50-playground](https://github.com/G0ldd1/mi50-playground) and keeps the ggml MIT notice.

## Licence

[MIT](LICENSE)
