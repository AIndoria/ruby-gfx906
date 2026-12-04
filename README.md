<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-dark.svg">
    <img alt="Ruby: fast LLM inference for AMD gfx906 GPUs" src="assets/brand/banner-light.svg" width="100%">
  </picture>
</p>

<h3 align="center">An LLM inference engine for AMD gfx906 GPUs (MI50, MI60, Radeon VII).</h3>

<p align="center">
  <a href="docs/quickstart.md"><b>Quickstart</b></a> · <a href="#speed">Speed</a> ·
  <a href="docs/architecture.md">Architecture</a> · <a href="docs/env.md">Settings</a> ·
  <a href="https://github.com/G0ldd1/ruby-gfx906/discussions">Discussions</a>
</p>

<p align="center">
  <img alt="v1.0" src="https://img.shields.io/badge/release-v1.0-d4143f">
  <img alt="gfx906" src="https://img.shields.io/badge/GPU-MI50%20%2F%20MI60%20%2F%20Radeon%20VII-d4143f">
  <img alt="ROCm 7.14" src="https://img.shields.io/badge/ROCm-7.14-informational">
  <img alt="tested on MI50 32 GB" src="https://img.shields.io/badge/tested%20on-MI50%2032%20GB-success">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-blue"></a>
  <a href="https://ko-fi.com/g0ldd1"><img alt="Support on Ko-fi" src="https://img.shields.io/badge/Ko--fi-support%20Ruby-ff5e5b?logo=ko-fi&logoColor=white"></a>
</p>

---

Ruby runs GGUF models on gfx906 with its own GPU kernels: native-quant matvecs, int8 prefill GEMMs, fused Gated
DeltaNet layers, split-K attention and MTP speculative decoding. It repacks the weights losslessly at load and serves
an OpenAI-compatible API.

Every kernel is checked against llama.cpp on the same file with a KLD gate, at short context and at 128K.

## Speed

One Instinct MI50 32 GB, both engines measured in the same session on the same GGUF file, cool GPU, 190 W cap.

| Model | | Ruby | llama.cpp | |
|---|---|--:|--:|--:|
| **Qwen3.8-27B** UD-IQ3_XXS | Decode | 38.9 tok/s | 30.3 | **1.28×** |
| | Decode with MTP | 57.6 tok/s | 30.3 | **1.90×** |
| | Prefill, 512 tokens | 336 tok/s | 235 | **1.43×** |
| | Prefill, 8K tokens (sustained) | 289 tok/s | 193 | **1.50×** |
| **Inkling 2 Mini** UD-Q4_K_XL | Decode | 84.1 tok/s | 28.1 | **2.99×** |
| | Prefill, 1.5K tokens | 691 tok/s | 445 | **1.55×** |

llama.cpp is llama.cpp-gfx906 for Qwen (llama.cpp with the gfx906 kernels from
[mi50-playground](https://github.com/G0ldd1/mi50-playground)) and upstream llama.cpp for Inkling. Its MTP
drafts nothing on this Qwen file, so its plain decode is the comparison. MTP speed depends on the text: the
number above is a prose prompt; a code prompt gives 55.1. Every run, with its commit and notes, is in
[bench/](bench/README.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/decode_mtp-dark.svg">
  <img alt="Decode speed with MTP, Ruby vs llama.cpp-gfx906, per model" src="bench/charts/decode_mtp-light.svg" width="100%">
</picture>

## Quality

Mean KL divergence of Ruby's next-token distribution against llama.cpp's on the same file (0 is identical; the
gate is 0.01 with the same top token at least 95 % of the time):

| Model | Short context | 128K context |
|---|--:|--:|
| Qwen3.8-27B UD-IQ3_XXS | 0.0005 | 0.0031 |
| Inkling 2 Mini UD-Q4_K_XL | 0.0059 | 0.0028 |

## What's in v1.0

- **Models:** Qwen3.8-27B (text and images) and Inkling 2 Mini, plus
  [7 tested fine-tunes](docs/fine-tunes.md) of the two
- **Speculative decoding:** MTP, lossless (the output is what the model would pick anyway)
- **Server:** OpenAI-compatible, streaming, tool calls, thinking
- **Context:** up to 262K, with an f16 or q8_0 KV cache
- **Fit check:** Ruby checks that the model fits before it loads, picks the largest context that does, and says
  what to change when something doesn't
- **Docker:** one image with a ROCm that still supports gfx906, so the host needs only the `amdgpu` driver

## Quickstart

```bash
docker build -t ruby .
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 -v ~/models:/models -e MODEL=Qwen3.8-27B-UD-IQ3_XXS.gguf ruby
```

Then point any OpenAI client at `http://127.0.0.1:8080/v1`. [docs/quickstart.md](docs/quickstart.md) goes from a
fresh machine to a running server, and [docs/clients.md](docs/clients.md) covers Open WebUI, SillyTavern, pi and the
OpenAI SDK.

Native build, with a ROCm whose rocBLAS includes gfx906 (CMake 3.21 or newer):

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
ninja -C build g9-server
build/bin/g9-server Qwen3.8-27B-UD-IQ3_XXS.gguf --mtp 1
```

**Hardware:** developed and tested on an Instinct MI50 32 GB. A 16 GB card runs Qwen3.8-27B at IQ3_XXS with about
38K of context (`--kv q8_0`; checked with a simulated 16 GB limit). Other gfx906 cards should work but are untested.

## What's next

Qwen4-35B-A3B comes first in v1.1, then the Qwen3.5-9B family. Also planned: cheaper MTP (one weight read for several
tokens), n-gram drafting, faster Qwen prefill, and the image encoder on the GPU (v1.0 encodes images on the CPU, a
few seconds an image).

## How it works

Ruby repacks the GGUF weights at load, runs decode, prefill and MTP on its own gfx906 kernels, and serves the
result over an OpenAI-compatible API. See the [architecture diagram](docs/architecture.md).

## Help

- [Troubleshooting](docs/troubleshooting.md): GPU not found, out of memory, model won't load, server unreachable,
  slow speed.
- [FAQ](docs/faq.md): which file to download, other GPUs, several GPUs, RAM offload, fine-tunes, apps.
- [Security](SECURITY.md): API key, binding, and how to report a vulnerability.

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
