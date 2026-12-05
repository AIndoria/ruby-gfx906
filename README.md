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
  <img alt="v1.1" src="https://img.shields.io/badge/release-v1.1-d4143f">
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

<a href="models/qwen4-35b-a3b/README.md">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/qwen4-dark.svg">
    <img alt="New in v1.1: Qwen4-35B-A3B on one MI50. 161 tok/s decode with MTP (2.7x llama.cpp), 127 without (2.1x), 1718 tok/s prefill (1.5x). MTP is lossless, quality matches llama.cpp, more Qwen4 quants coming soon." src="assets/qwen4-light.svg" width="100%">
  </picture>
</a>

**Qwen4-35B-A3B** is new in v1.1. On one MI50 32 GB (UD-Q4_K_XL, measured in the same session as llama.cpp
15dd330): 161 tok/s decode with MTP, 2.7x llama.cpp; 127 tok/s without MTP, 2.1x; 1718 tok/s prefill (pp512),
1.5x. This release supports the UD-Q4_K_XL file; more Qwen4 quants are coming soon. Details:
[Qwen4-35B-A3B](models/qwen4-35b-a3b/README.md).

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/headline-dark.svg">
  <img alt="Ruby vs llama.cpp, decode and prefill speed, same session" src="bench/charts/headline-light.svg" width="100%">
</picture>

One Instinct MI50 32 GB, both engines measured in the same session on the same GGUF file, cool GPU, 190 W cap.

| Model | Test | Ruby | llama.cpp | Speed-up | Compared with | Details |
|---|---|--:|--:|--:|---|---|
| **Qwen4-35B-A3B** UD-Q4_K_XL | Decode | 127.2 tok/s | 59.9 tok/s | **2.12×** | upstream llama.cpp | [qwen4-35b-a3b](models/qwen4-35b-a3b) |
| **Qwen4-35B-A3B** UD-Q4_K_XL | Decode with MTP | 160.9 tok/s | 59.9 tok/s | **2.68×** | upstream llama.cpp | [qwen4-35b-a3b](models/qwen4-35b-a3b) |
| **Qwen4-35B-A3B** UD-Q4_K_XL | Prefill, 512 tokens | 1718 tok/s | 1150 tok/s | **1.49×** | upstream llama.cpp | [qwen4-35b-a3b](models/qwen4-35b-a3b) |
| **Qwen3.8-27B** UD-IQ3_XXS | Decode | 38.9 tok/s | 30.3 tok/s | **1.28×** | llama.cpp-gfx906 | [qwen3.8-27b](models/qwen3.8-27b) |
| **Qwen3.8-27B** UD-IQ3_XXS | Decode with MTP | 57.6 tok/s | 30.3 tok/s | **1.90×** | llama.cpp-gfx906 | [qwen3.8-27b](models/qwen3.8-27b) |
| **Qwen3.8-27B** UD-IQ3_XXS | Prefill, 512 tokens | 336 tok/s | 235 tok/s | **1.43×** | llama.cpp-gfx906 | [qwen3.8-27b](models/qwen3.8-27b) |
| **Qwen3.8-27B** UD-IQ3_XXS | Prefill, 8K tokens (sustained) | 289 tok/s | 193 tok/s | **1.50×** | llama.cpp-gfx906 | [qwen3.8-27b](models/qwen3.8-27b) |
| **Inkling 2 Mini** UD-Q4_K_XL | Decode | 84.1 tok/s | 28.1 tok/s | **2.99×** | upstream llama.cpp | [inkling-2-mini](models/inkling-2-mini) |
| **Inkling 2 Mini** UD-Q4_K_XL | Prefill, 1.5K tokens | 691 tok/s | 445 tok/s | **1.55×** | upstream llama.cpp | [inkling-2-mini](models/inkling-2-mini) |

llama.cpp-gfx906 is llama.cpp with the gfx906 kernels from [mi50-playground](https://github.com/G0ldd1/mi50-playground).
Its MTP drafts nothing on this Qwen file, so its plain decode is the comparison. MTP speed depends on the text: the
number above is a prose prompt; a code prompt gives 55.1. Each model folder has the logs and the scripts to
reproduce these numbers; every run over time, with its commit and notes, is in [bench/](bench/README.md).

## Quality

Mean KL divergence of Ruby's next-token distribution against llama.cpp's on the same file, with how often both pick
the same top token. 0 is identical. The gate is a KLD of at most 0.01 and the same top token at least 95 % of the
time; every file below passes. Qwen4-35B-A3B's own quantisation noise is larger (llama.cpp differs from
itself by 0.018), so its gate is relative to that noise; see [its page](models/qwen4-35b-a3b). Decode feeds one token at a time, prefill a whole prompt at once.

| Model | File | Decode KLD (same top) | Prefill KLD (same top) | 128K decode KLD (same top) | 128K prefill KLD (same top) |
|---|---|--:|--:|--:|--:|
| Qwen4-35B-A3B | [unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 0.01641 (96.1 %) | 0.01757 (96.0 %) | | |
| Qwen3.8-27B | [unsloth UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | 0.00052 (98.0 %) | 0.00049 (98.4 %) | 0.00311 (98.9 %) | 0.00315 (98.6 %) |
| Qwen3.8-27B | [GSQ-RCO IQ2_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) | 0.00033 (98.8 %) | 0.00034 (99.1 %) | | |
| Qwen3.8-27B | [GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) | 0.00045 (98.0 %) | 0.00045 (98.3 %) | | |
| Qwen3.8-27B | Huihui abliterated UD-DW-Q4_K_M | 0.00045 (99.2 %) | 0.00047 (98.7 %) | | |
| Inkling 2 Mini | [unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 0.00589 (97.2 %) | 0.00541 (97.1 %) | 0.00278 (99.1 %) | 0.00284 (99.2 %) |
| Inkling 2 Mini | [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) | 0.00532 (96.4 %) | 0.00479 (96.8 %) | | |

Short context is 4 × 512 tokens; 128K is one 131,072-token window, scored at its end.

## Fine-tunes

These fine-tunes pass the same KLD gate, a speed check and a 10-minute server run. Methods and the full numbers are
in [docs/fine-tunes.md](docs/fine-tunes.md).

| Base model | File | KLD (same top) | Decode tok/s, Ruby vs llama.cpp | Speed-up |
|---|---|--:|--:|--:|
| Qwen3.8-27B | [0bserverx RVN-Q4_K_M-mtp](https://huggingface.co/0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF) | 0.00050 (98.7 %) | 35.4 vs 31.7 | 1.12× |
| Qwen3.8-27B | [peculiar-ragdoll Dirk UD-Q4_K_M](https://huggingface.co/peculiar-ragdoll/Dirk-Qwen3.8-27B-GGUF) | 0.00080 (98.3 %) | 35.5 vs 30.5 | 1.16× |
| Qwen3.8-27B | [unsloth UD-Q4_K_M](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | 0.00080 (98.3 %) | 35.5 vs 30.5 | 1.16× |
| Inkling 2 Mini | [Abiray Uncensored Q4_K_M](https://huggingface.co/Abiray/Inkling-2-Mini-Uncensored-GGUF) | 0.00525 (96.4 %) | 77.8 vs 30.2 | 2.58× |
| Inkling 2 Mini | [nokeepai Unbound v3.1 Q4_K_M](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF) | 0.00551 (97.1 %) | 77.3 vs 29.8 | 2.59× |
| Inkling 2 Mini | [AtomicChat Uncensored AD Q4_K](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) | 0.00577 (97.2 %) | 74.4 vs 30.2 | 2.47× |
| Inkling 2 Mini | [caveman-so Caveling 2 Mini Q4_K_M](https://huggingface.co/caveman-so/caveling-2-mini-GGUF) | 0.00452 (98.4 %) | 66.5 vs 28.6 | 2.33× |

The fine-tunes run on the same kernels and backend as their base model. Their smaller speed-ups mean the weight
types they use haven't had the model-specific tuning the main files have had, not that they take a different code
path. That tuning is on hold for now: a Qwen4 27B model is expected soon, and the tuning time goes there first.

Model files are not in this repository; the links go to where each one is published on Hugging Face.

## What's in v1.1

- **Models:** Qwen4-35B-A3B (new in v1.1: text and MTP, UD-Q4_K_XL, one request at a time), Qwen3.8-27B (text and
  images) and Inkling 2 Mini (text; for images use [mi50-playground](https://github.com/G0ldd1/mi50-playground) for
  now), plus [7 tested fine-tunes](#fine-tunes) of the two
- **Speculative decoding:** MTP, lossless (the output is what the model would pick anyway)
- **Server:** OpenAI-compatible, streaming, tool calls, thinking
- **Context:** up to 262K, with an f16 or q8_0 KV cache
- **Fit check:** Ruby checks that the model fits before it loads, picks the largest context that does, and says
  what to change when something doesn't
- **Docker:** a prebuilt image with a ROCm that still supports gfx906, so the host needs only the `amdgpu` driver

## Quickstart

```bash
docker pull ghcr.io/g0ldd1/ruby-gfx906:latest
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 -v ~/models:/models -e MODEL=Qwen3.8-27B-UD-IQ3_XXS.gguf ghcr.io/g0ldd1/ruby-gfx906:latest
```

For Qwen4-35B-A3B, put both parts of the file in `~/models` and set `MODEL` to the first
(`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`); it needs about 12 GB of free system RAM besides the GPU.

Then point any OpenAI client at `http://127.0.0.1:8080/v1`. The prebuilt image runs on any x86-64 CPU with AVX. To
tune the CPU side (tokenizer, sampler, image encoder) for your own CPU, build it instead: `docker build -t ruby .` in
a clone of this repo, then use `ruby` as the image name. [docs/quickstart.md](docs/quickstart.md) goes from a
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

**Multi-GPU support is coming soon.** A second card is on its way for development and testing, so Ruby can split a
model across several gfx906 cards: bigger models and quants, and more context. Follow it in
[Discussions](https://github.com/G0ldd1/ruby-gfx906/discussions).

**Several requests at once for Inkling and Qwen4 is coming too.** Qwen3.8 already decodes up to 4 requests
together (`SLOTS`); Inkling serves one at a time for now and queues the rest, and Qwen4 needs `SLOTS` unset or 1.

More Qwen4-35B-A3B quants come next, then the Qwen3.5-9B family. Also planned: cheaper MTP (one weight read for several
tokens), n-gram drafting, faster Qwen prefill, and the image encoder on the GPU (v1.0 encodes images on the CPU, a
few seconds an image).

## How it works

Ruby repacks the GGUF weights at load, runs decode, prefill and MTP on its own gfx906 kernels, and serves the
result over an OpenAI-compatible API. [How Ruby runs a model](docs/architecture.md) has the diagram and a map of the
code.

## Help and feedback

Ruby is a one-person project. If it's useful to you, please star it and share it with anyone running MI50s or other
gfx906 cards; that's the best way to help it improve.

Sorry if something doesn't work for you. If you get stuck, hit a bug, or see numbers that don't match, please
[open an issue](https://github.com/G0ldd1/ruby-gfx906/issues). Every report helps, and I read them all. Questions,
results from your own card and model requests go in [Discussions](https://github.com/G0ldd1/ruby-gfx906/discussions).

- [Troubleshooting](docs/troubleshooting.md): GPU not found, out of memory, model won't load, server unreachable,
  slow speed.
- [FAQ](docs/faq.md): which file to download, other GPUs, several GPUs, RAM offload, fine-tunes, apps.
- [Security](SECURITY.md): API key, binding, and how to report a vulnerability.

If Ruby saves you time or money, you can [support it on Ko-fi](https://ko-fi.com/g0ldd1).

## Credits

Ruby vendors [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) for CPU-side code: the GGUF reader,
tokenizer, chat templates, sampler and image encoder ([details](third_party/README.md)). The GPU kernels are Ruby's
own, built on ggml's quant formats; the decode matvec in `src/kernels/mv_row.inc` is ported from
[mi50-playground](https://github.com/G0ldd1/mi50-playground) and keeps the ggml MIT notice.

## Licence

[MIT](LICENSE)
