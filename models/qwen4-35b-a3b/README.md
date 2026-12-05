# Qwen4-35B-A3B on gfx906

[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), file
`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (two parts; keep both in the same folder and point Ruby at the first).
Text, MTP speculative decoding (the MTP head is in the file). Other quants of this model aren't supported in this
release; they're coming soon.

Several requests at once (`SLOTS` above 1) isn't supported for this model yet: the server stops at load with
`n_slots > 1 not drafted` if you set it. It's coming soon; until then leave `SLOTS` unset or at 1.

The first request after the server starts is slower: about 1.2 to 1.4 s extra before the reply begins, because the
GPU kernels load on first use. Decode speed is not affected, and every later request runs at full speed. The next
version warms the server up at load, so the first request is as fast as the rest.

The code is in [src/models/qwen4-35b-a3b](../../src/models/qwen4-35b-a3b): `qwen4_dec.inc` holds the fused one-token
decode step (mixer, router, fused MoE experts), `qwen4.inc` and `qwen4_host.inc` the layers and the MTP draft and
verify. It shares the Gated DeltaNet and attention code with Qwen3.8-27B and the K-quant MoE prefill kernels in
[src/kernels](../../src/kernels). The per-layer token embeddings (the second file part, 11.5 GB) stay in host memory,
as they do in llama.cpp.

## Results (one MI50 32 GB)

Ruby and upstream llama.cpp (`15dd330`) measured in the same session on the same file, cool GPU (idle, then rested
to a junction of 40 C or less before every run), build 3a2578e, 2026-12-05:

| | llama.cpp | **Ruby** | |
|---|--:|--:|--:|
| Decode, 128 tokens | 59.9 tok/s | **127.2 tok/s** | **2.1×** |
| Decode with MTP depth 1 | 59.9 tok/s | **160.9 tok/s** | **2.7×** |
| Prefill, 512 tokens | 1150 tok/s | **1718 tok/s** | **1.5×** |

- llama.cpp runs with `-ngl 99 -fa 1 -ot per_layer_token_embd=CPU` (the per-layer embeddings on the host, as in Ruby).
- MTP speed depends on how often the draft is accepted, so on the text.

Log: [bench-mi50.txt](bench-mi50.txt).

## Quality: KL divergence

Qwen4's own quantisation noise is larger than Qwen3.8's: upstream llama.cpp run with its default batch size already
differs from its own one-token reference by a mean KLD of about 0.018. A fixed 0.01 limit would fail llama.cpp
itself, so the gate for this model is relative: Ruby's mean KLD must be within llama.cpp's own run-to-run noise
(upstream default batch vs one-token reference, plus two standard errors), and its same-top rate within 1.5 points.

| 64 × 512 tokens | Mean KLD | Same top |
|---|--:|--:|
| llama.cpp, default batch (the noise floor) | 0.017575 ± 0.000543 | 95.93 % |
| **Ruby decode** | **0.016410 ± 0.000488** | **96.12 %** |
| **Ruby prefill** | **0.017572 ± 0.000545** | **95.95 %** |

MTP is lossless: `g9-gen --check-n --mtp 1` checks every multi-token column against one-token decode (0 of 2113
columns differ), and greedy text is identical with `--mtp 0`, `1` and `2`. Log: [kld-mi50.txt](kld-mi50.txt).

## Reproduce

1. Build Ruby (see the [quickstart](../../docs/quickstart.md)); the binaries land in `build/bin`.
2. Build upstream llama.cpp (ROCm, gfx906) for the baseline.
3. Download both parts of `Qwen4-35B-A3B-UD-Q4_K_XL`.
4. Speed (about 20 minutes, most of it cool-down):
   ```bash
   ./bench.sh /path/to/ruby/build/bin /path/to/llama.cpp/build/bin Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
   ```
5. Quality: `../kld.sh` as for the other models, with `--chunks 64`; compare against llama.cpp's own default-batch
   KLD on the same text, as above.

Run on an idle GPU. Speed depends on cooling and the power cap: `bench.sh` prints both before every run, and never
changes them.
