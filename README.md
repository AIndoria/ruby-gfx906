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
  <img alt="v1.1.8" src="https://img.shields.io/badge/release-v1.1.8-d4143f">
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

Every kernel is checked against llama.cpp on the same file with a KLD gate, at short context and at 128K
([results](models/README.md#quality)).

<a href="models/qwen4-35b-a3b/README.md">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/qwen4-dark.svg">
    <img alt="New in v1.1: Qwen4-35B-A3B on one MI50. 161 tok/s decode with MTP (2.7x llama.cpp), 127 without (2.1x), 1718 tok/s prefill (1.5x). MTP is lossless, quality matches llama.cpp, more Qwen4 quants coming soon." src="assets/qwen4-light.svg" width="100%">
  </picture>
</a>

**Qwen4-35B-A3B** is new in v1.1. On one MI50 32 GB (UD-Q4_K_XL, measured in the same session as llama.cpp
15dd330): 161 tok/s decode with MTP, 2.7x llama.cpp; 127 tok/s without MTP, 2.1x; 1718 tok/s prefill (pp512),
1.5x. Seven Qwen4 quants are tested, UD-IQ2_M to UD-Q5_K_XL, and context goes up to 1M tokens with the KV cache
in host RAM. Details:
[Qwen4-35B-A3B](models/qwen4-35b-a3b/README.md).

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/charts/headline-dark.svg">
  <img alt="Ruby vs llama.cpp, decode and prefill speed, same session" src="bench/charts/headline-light.svg" width="100%">
</picture>

One Instinct MI50 32 GB, both engines measured in the same session on the same GGUF file, cool GPU, 190 W cap.

Click a model for its quants. Speed is Ruby's, with the speed-up over llama.cpp on the same file in brackets.
Quality is the mean KL divergence against llama.cpp's own output (0 is identical).

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen4-35B-A3B</b> · 7 quants · up to 2.7× llama.cpp · 1M context</summary>

| Quant | Size | Decode | Decode with MTP | Prefill (512) | Quality (KLD) |
|---|--:|--:|--:|--:|--:|
| UD-IQ2_M | 26.6 GB | 80.7 (1.5×) | 111.2 (2.1×) | 1158 (1.2×) | 0.0106 (0.0112) |
| UD-IQ3_XXS | 28.7 GB | 104.4 (1.9×) | 133.3 (2.5×) | 1696 (1.8×) | 0.0109 (0.0108) |
| UD-Q3_K_XL | 30.9 GB | 99.9 (1.8×) | 138.1 (2.4×) | 1767 (1.7×) | 0.0129 (0.0126) |
| UD-IQ4_XS | 32.0 GB | 87.7 (1.5×) | 122.6 (2.1×) | 1626 (1.4×) | 0.0185 (0.0190) |
| UD-Q4_K_M | 35.2 GB | 121.3 (2.0×) | 152.5 (2.6×) | 1748 (1.6×) | 0.0166 (0.0183) |
| **UD-Q4_K_XL** | 36.2 GB | **127.2 (2.1×)** | **160.9 (2.7×)** | **1718 (1.5×)** | 0.0164 (0.0176) |
| UD-Q5_K_XL | 43.2 GB | 109.9 (1.8×) | 132.7 (2.2×) | 1606 (1.4×) | 0.0176 (0.0187) |

Against upstream llama.cpp (54 to 60 tok/s decode). Sizes are both file parts; the per-layer embeddings part stays
in system RAM. Quality in brackets is llama.cpp's own noise (its default batch against batch 1); every quant is within it. Context to 1M tokens, logs, and the memory table:
[models/qwen4-35b-a3b](models/qwen4-35b-a3b).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" alt="Qwen" width="20" height="20" align="absmiddle">&nbsp;<b>Qwen3.8-27B</b> · text and images · up to 1.9× llama.cpp-gfx906</summary>

| Quant | Size | Decode | Decode with MTP | Prefill (512) | Quality (KLD) |
|---|--:|--:|--:|--:|--:|
| **unsloth UD-IQ3_XXS** | 10.9 GB | **38.9 (1.28×)** | **57.6 (1.90×)** | **336 (1.43×)** | 0.00052 |
| ISTA-DASLab GSQ-RCO IQ2_S | 9.3 GB | 39.0 (1.29×) | 47.3 ¹ | 289 (1.25×) | 0.00033 |
| ISTA-DASLab GSQ-RCO IQ3_XXS | 10.1 GB | 38.7 (1.32×) ¹ | 48.0 ¹ | 287 ¹ | 0.00045 |
| Huihui abliterated UD-DW-Q4_K_M | 16.6 GB | 34.9 (1.15×) ¹ | 43.5 ¹ | 279 ¹ | 0.00045 |

Against llama.cpp-gfx906 (llama.cpp with the gfx906 kernels from
[mi50-playground](https://github.com/G0ldd1/mi50-playground)); its MTP drafts nothing on this file, so its plain
decode (30.3 tok/s) is the comparison. An 8K prompt, sustained, prefills at 289 tok/s (1.50×) on UD-IQ3_XXS. MTP speed depends on the text: the number above is a prose prompt; a code
prompt gives 55.1. ¹ Measured on development builds (2026-11-30 to 12-02) against llama.cpp-gfx906 numbers from an
earlier session; fresh same-session numbers on v1.1.1 are on the way. Details: [models/qwen3.8-27b](models/qwen3.8-27b); fine-tunes: [docs/fine-tunes.md](docs/fine-tunes.md).

</details>

<details>
<summary><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/680a76de1b8d08640089fab0/r60-JyW_pv4llgjEyDYj9.png" alt="Thinking Machines" width="20" height="20" align="absmiddle">&nbsp;<b>Inkling 2 Mini</b> · up to 3.0× llama.cpp</summary>

| Quant | Size | Decode | Decode with MTP | Prefill (512) | Quality (KLD) |
|---|--:|--:|--:|--:|--:|
| **unsloth UD-Q4_K_XL** | 17.6 GB | **84.1 (2.99×)** | – | **691 (1.55×)** ² | 0.00589 |
| ISTA-DASLab GSQ-RCO IQ3_S | 11.4 GB | 78.1 ¹ | – | – | 0.00532 |

Against upstream llama.cpp (28.1 tok/s decode). ¹ Ruby on a development build (2026-12-02), llama.cpp not measured
with it yet; a same-session run on v1.1.1 is on the way. ² A 1.5K-token prompt. Inkling has no MTP head. Fine-tunes: [docs/fine-tunes.md](docs/fine-tunes.md).
Details: [models/inkling-2-mini](models/inkling-2-mini).

</details>

Each model folder has the logs and the scripts to reproduce these numbers; every run over time, with its commit
and notes, is in [bench/](bench/README.md).

## What's in v1.1

**v1.1.8:** the Docker image now ships the per-model tune tables (`tune/`); every earlier image ran without them.
Reported, with the fix, by [@wlatic](https://github.com/wlatic) ([#13](https://github.com/G0ldd1/ruby-gfx906/issues/13)).

**v1.1.7:** Inkling replies no longer end in a literal `<|end_message|>` (v1.1.4 to v1.1.6); fix by
[@AIndoria](https://github.com/AIndoria).

**v1.1.6 (tool calls):** with tools in a request, a Qwen tool call can now only be written well formed and with a
tool that exists (a grammar on the sampler, `G9_TOOL_GRAMMAR`); thinking that merely mentions `<tool_call>` no
longer breaks the reply, and a call that cannot be read to its end is never handed to the client to run.

**v1.1.5:** Qwen4-35B-A3B reads [images](docs/qwen4-vision.md) (`--mmproj`; `G9_VISION_GPU=1` encodes them on
the GPU), thanks to @kamuiun-source. Long chats no longer time out while the server reads the prompt, Qwen tool calls
accept Python `True` / `False`, and `GET /` answers like `/health` (for llama-swap); thanks to @andyelka-creator for
the last two.

**v1.1.4 (fix):** a chat could stop right after the thinking when the model wrote a broken tool call: the reply was
lost without an error. It now arrives as text and is logged. Qwen tool-call parameters are accepted in any order, and
the first request after the server starts is no longer slower.

**v1.1.3 (fix):** a streamed reply with tool calls could stop partway with `Invalid diff: now finding less tool
calls!`, which ended a coding agent's turn. v1.1.3 fixes it.

**v1.1.2 (fix):** with thinking on (the default), the server put Qwen4's whole reply in the reasoning and its tool
calls never arrived as tool calls, so coding agents such as Qwen Code stopped. v1.1.2 fixes it. It also adds
`GET /metrics` (Prometheus, llama-server's metric names) and long context through the server: `-e G9_KV_HOST=1`
keeps Qwen4's KV cache in host RAM, tested to about 800K tokens. Other models are unchanged.

**v1.1.1 (fix):** v1.1 stopped with an error once a Qwen4 conversation passed 2051 tokens. v1.1.1 adds Qwen4's
sparse attention (QSA block selection, as in llama.cpp), so long prompts and chats work; 6 more Qwen4 quants are
tested; and `g9-gen --kv-host` keeps the KV cache in host RAM for up to 1M tokens of context. Speed below 2051
tokens and every other model are unchanged.

- **Models:** Qwen4-35B-A3B (new in v1.1: text, MTP and, since v1.1.5, [images](docs/qwen4-vision.md); 7 UD quants, one request at a time), Qwen3.8-27B (text and
  images) and Inkling 2 Mini (text; for images use [mi50-playground](https://github.com/G0ldd1/mi50-playground) for
  now), plus [7 tested fine-tunes](docs/fine-tunes.md) of the two
- **Speculative decoding:** MTP, lossless (the output is what the model would pick anyway)
- **Server:** OpenAI-compatible, streaming, tool calls, thinking, `/metrics`
- **Context:** up to 262K, with an f16 or q8_0 KV cache; Qwen4-35B-A3B up to 1M with the KV cache in host RAM
- **Fit check:** Ruby checks that the model fits before it loads, picks the largest context that does, and says
  what to change when something doesn't
- **Docker:** a prebuilt image with a ROCm that still supports gfx906, so the host needs only the `amdgpu` driver

## Quickstart

```bash
docker pull ghcr.io/g0ldd1/ruby-gfx906:latest
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \
  --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined \
  -p 127.0.0.1:8080:8080 -v ~/models:/models -e MODEL=Qwen3.8-27B-UD-IQ3_XXS.gguf --name ruby ghcr.io/g0ldd1/ruby-gfx906:latest
```

Then, in a second terminal, chat with it, tools included: `docker exec -it ruby ruby-harness` (or `chat`). Ruby-Harness
also runs on its own against any OpenAI-compatible server or Anthropic's API ([harness/](harness/README.md)).

For Qwen4-35B-A3B, put both parts of the file in `~/models` and set `MODEL` to the first
(`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`); it needs about 12 GB of free system RAM besides the GPU. For
faster MTP, also put the new MTP head file in the same folder: Ruby picks it up by itself (see
[docs/mtp-head.md](docs/mtp-head.md); download location to be announced).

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
tokens), n-gram drafting and faster Qwen prefill. Qwen4 can already encode images on the GPU (`G9_VISION_GPU=1`); the
other models still encode them on the CPU.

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
