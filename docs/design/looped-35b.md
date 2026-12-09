# Looped Qwen4-35B-A3B in Ruby (design, research only)

Status: research and design, 2026-12-09. Nothing was downloaded, built or run on a GPU. Every tok/s figure below
is an **ESTIMATE** unless it says *measured*. Measured inputs are Ruby's own numbers (README, sibling session notes)
and HF/GitHub metadata read over HTTP (model cards, configs, the adapter's safetensors header via a range request).

## 1. Which model

"Looped 35B" = **[sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)**
(Jason Titus, code [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next)). It is a small
recurrent-depth **adapter** for the stock Qwen4-35B-A3B, not a new set of weights.

| | |
|---|---|
| Created / current | 2026-12-05 (v1.0); v2.2 retrained and re-evaluated 2026-12-07 |
| License | MIT (adapter); base Qwen4-35B-A3B is Apache-2.0 (released 2026-12-03) |
| Popularity | 350 likes; nearly every other "looped Qwen4" repo repackages it |
| Files | `ckpt_best.safetensors` 51.25 MB (F32, 46 tensors, 12.81 M params); MLX / sushi / vLLM variants of the same |
| GGUF | none for the adapter itself (it is not a GGUF). GGUF routes: [netprojects/Looped-Qwen4](https://huggingface.co/netprojects/Looped-Qwen4) (adapter packaged for llama.cpp), [TheBi11iona1re/...-OBLITERATED-Looped-Q4_K_M-GGUF](https://huggingface.co/TheBi11iona1re/Qwen4-35B-A3B-OBLITERATED-Looped-Q4_K_M-GGUF) (abliterated base Q4_K_M + this adapter + a llama.cpp patch), `llama-modchip v3.4.0 --loop-adapter`. For Ruby: our existing UD GGUFs + the 51 MB adapter file |

**Published results (self-reported, v2.2 controlled scorecard, H100 FP8, 4,305 rollouts):**
- T=3 vs stock (`xhigh`): 82.57 % vs 81.98 % macro over 8 suites, W/L +31/-28, p = 0.795: **a tie**. LiveCodeBench v6
  66.7 vs 65.0, AIME 2024 / 2025 91.1 / 93.3 vs 93.3 / 95.6. The v1.0 "+18.3 pp LCB" headline was single-seed noise
  (the author retracted it).
- T=3 beats stock `low` effort (+2.75 pp, p = 0.009) and T=2 (+1.54 pp, p = 0.033).
- Thinking tokens: -48.9 % (agentic planner), -45.8 % (HumanEvalFix); ~0 % mean on AIME / LCB (median -15..-24 %).
- H100 batched throughput: stock 2,164 tok/s, T=2 1,459 (1.48x slower), T=3 1,210 (1.79x slower).
- Author's own advice: T=3 for planning / tool / bug-fix work, T=1 for olympiad math and competition code.

**Other candidates** (all Qwen4-35B-A3B, all Dec 4-8):

| Repo | What | Verdict |
|---|---|---|
| [Shokou1/Looped-Qwen4-35B-A3B-2x/3x-q4/q3](https://huggingface.co/Shokou1/Looped-Qwen4-35B-A3B-3x-q4) | **training-free**: layers 20-23 run 2-3x, no adapter; ships ggml-org Q4_K_M + llama.cpp patch. Most downloads (6.9 K) | Own report: GPQA-D no-think 54 vs 66 correct (156 items) - worse than stock |
| [AtomicChat/Qwen4-35B-A3B-Looped-AD-Q4](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Looped-AD-Q4) | Shokou1's patch, 2x over 20-23, 38.6 GB GGUF | Measured on A6000: decode -7.6 % with the loop (a useful cost check, section 3.3) |
| [0xBakeer/Loop4-HC-v3.0-*](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B-BF16) | separate 17.4 M-param zero-LoRA adapter, same L12..27 core, "Depth-AttnRes" bridges; EXL3/MLX/NVFP4/FP8 bundles | Second lineage; claims +1.19 pp macro; smaller following |
| [halofx/Qwen4-35B-A3B-Looping-Adapter](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter) | 1.57 M params, loop L16..23, T=3, exit gate | WIP; LCB 32/60 vs 31/60 |
| xupremix, emee-ai, yhfgyyf, jayyun98 (MLX), SargeDev, WaveCut (NInfer overlay of slider's ckpt) | variants / repackagings | - |

**Engram.** There is no separate "engram" in the looped model. The engram is the **base Qwen4-35B-A3B's** n-gram
per-layer embedding (`per_layer_token_embd`, "PLE", vLLM's `--engram-config`). Ruby already supports it (section 3.1).
The loop never touches it: the PLE layer (blk.1) is in the prelude and runs once a token.

## 2. Architecture (from the adapter header, `ckpt_best.json` and the vLLM plugin source)

Base: 40 layers = 10 macro-blocks of [GDN, GDN, GDN, QSA]; hidden 2048, 4 hyper-connection streams (residual
4 x 2048 = 8192 floats a token); 256 experts top-8 + shared expert; QSA attention (2 KV heads x 256) with an
indexer (pool 4, top 2048 tokens); MTP head (1 layer, blk.40).

- **Which layers loop:** prelude L0..11 once, **core L12..27 (16 layers = 4 macro-blocks: 12 GDN + 4 QSA)** T times,
  coda L28..39 once. Effective depth 40 / 56 / 72 layers at T = 1 / 2 / 3.
- **Loop count: fixed**, chosen at load (`num_passes` 3, `max_passes` 8 slots in the tensors, `max_trained_passes` 3;
  pass indices above 2 are clamped). **No early exit / halting.** T=1 is bit-identical to stock (author: max logit
  diff 0.0).
- **Extra parameters** (all F32, 12.8 M; base weights 100 % frozen, `lora_rank = 0`):
  - `workspace_entry` (once per extra pass): grouped RMSNorms `norm_s`, `norm_a` [4, 2048]; low-rank
    `entry_a` [128, 16384] / `entry_b` [8192, 128]; gates `g_state_*`, `g_mix_*` = base [4, 2048] + per-pass [7, 4, 2048]
    + per-"remaining-passes" [7, 4, 2048].
  - `cross_pass_mixers.{15,19,23,27}` (before each core QSA layer, extra passes only): norm [4, 2048], low-rank
    `mix_a` [128, 8192] / `mix_b` [8192, 128], gates `gamma_*`, `delta_kappa`/`dkappa_*` (same base + pass + rem layout).
  - Gates fold at load for a fixed (p, T): `g = tanh(base + pass[p-1] + rem[T-1-p])` (vLLM `PreFolded*`).
- **Pass math** (per token, per stream s, `x4` = [4][2048] view, fp32):
  - anchor A = residual entering L12 (prelude output, combine materialized); s0 = residual leaving L27 on pass 0.
  - entry (pass p >= 1): `ns = gnorm_s(s_prev)`, `na = gnorm_a(A)`, `s_hat = rms_match(ns, A)`,
    `d = ([ns ; na] @ entry_a^T) @ entry_b^T`, `d = rms_match(d, A)`; `R = A + tanh(gs) (s_hat - A) + tanh(gm) d`.
  - mixer before layer l in {15, 19, 23, 27} (`mixer_source = core_exit`: reads the previous pass's core exit):
    `d = rms_match((gnorm(s_prev) @ mix_a^T) @ mix_b^T, R)`; `R = R + tanh(dk) R + tanh(g) d`.
  - after the pass, s_prev = R; after pass T-1, R goes to the coda (LoopCD off in v2.2: `cd_omega = 0`).
  - Positions: every pass uses the token's own position (same RoPE).
- **KV cache / state per pass: separate.** Each extra pass has its own GDN recurrent + conv state for the 12 core GDN
  layers and its own QSA K/V + indexer caches for the 4 core attention layers (vLLM allocates
  `loop_pass_{p}.layers.{lid}` cache entries; Shokou1's llama.cpp patch does the same with appended layer indices).
  A third-party report ([OrcaRouter](https://www.orcarouter.ai/blog/looped-qwen4-35b-a3b-sglang-leak)) says SGLang's
  looped support advanced one shared state per pass, which is the bug to avoid.
- **MTP:** the base's own 1-layer MTP head is reused unchanged (v2.2 ships no MTP calibration; the training plan had
  one). It reads the final residual after the coda. Reported: 83 % acceptance at T=3 with MTP on 2x RTX 3080 (Strata,
  discussion #7; not verified).

**Engram / PLE details** (config + Ruby's code): 2-grams and 3-grams, 8 hash heads each = 16 heads, each a 128-wide
row; table 20.48 B params = ~160 M rows (~10 M a head, `ngram_vocab_size_base` 10 M). Index: `mixed = x_i m0 ^ x_{i-1} m1
[^ x_{i-2} m2]` (uint64), head h reads row `mixed % vocab[h] + offset[h]`; the 16 rows concatenate to 2048 floats ->
`ple_key` / `ple_value`, a sigmoid gate against the residual, a depthwise causal conv (kernel 4, dilation 3), added to
the residual at blk.1. Sizes: BF16 41 GB, Q8_0 20.3 GiB, IQ4_NL 10.7 GiB (Ruby's file part 2, 11.5 GB). Per token:
16 rows x 72 B = 1.15 KB read from host RAM.

## 3. Ruby fit

### 3.1 What Ruby has today (read from `rel` 19026fd)

- `q4_body` (`src/models/qwen4-35b-a3b/qwen4_host.inc`) runs blk 0..39 in one loop: `hc_pre` mixer -> GDN / QSA ->
  `hc_pre` mixer -> fused MoE; each block's combine is deferred into the next mixer (`pend`), except before PLE and a
  layer-split hop (`hc_post` materializes it). The final residual goes to `hbuf_` (the MTP input).
- Engram: done. Table mmapped from file part 2, host gather (`ple_prep` / `ple_gather`, MADV_WILLNEED prefetch, measured
  0.04-0.3 ms a token when cached, 5.4 ms when the pages were evicted), `ple_apply` at `c.ple_layer`.
- Per-layer state is indexed by the **weight's** layer number everywhere: `ssm_[il]`, `conv_[il]`, `kv_k_/kv_v_[il]`,
  indexer `ik_/ip_[il]`, host-KV `kmap_/krev_[il]`, commit table `cl_` (built from `ssm_/conv_`), forward_n scratch
  `gsv_/qkvs_` per recurrent layer (`n_recr_`), slot copies `S.kv_k/S.ssm/...` (swapped in `use_slot`),
  `state_regions()` for checkpoints.

### 3.2 What is missing

1. **Weight index vs state index.** Run L12..27 again with the same weight names `L(il, ...)` but new state. Proposal:
   "virtual layers" vl = 41 + 16 (p-1) + (il - 12) for pass p; `layer_gdn / layer_gdn_n / layer_gdn_pf / layer_attn /
   qsa_index / q4_gdn_b / q4_attn_b` take (weight il, state vl). Allocate `ssm_/conv_/kv_/ik_/ip_/kmap_` for the
   virtual layers in the constructor (same code as the real ones), extend `is_recr`, `n_recr_`, `build_commit_table`,
   `state_regions`, `qsa_init` / `kvh_*` loops, and slot `S.*` vectors. This is most of the work and touches
   `qwen35.hip` (shared with the 27B): keep it behind `c.qwen4 && loop_on_`.
2. **Pass loop in `q4_body`** (and the batched `q4_decode_batch` copy of it): materialize at the L11->L12 boundary
   (`hc_post`, like PLE) and copy R -> `anchor_`; after L27 materialize, copy R -> `sprev_`; for p = 1..T-1: entry kernel,
   16 layers with state vl, `hc_post` + mixer kernel before 15/19/23/27, materialize after 27, copy to `sprev_`. Buffers:
   2 x nt x 8192 x 4 B (prefill chunk 1024: 64 MB).
3. **Kernels** (new `qwen4_loop.inc`): `k_loop_gnorm` (grouped one-plus RMSNorm, 4 x 2048), the two low-rank products
   as `mv` (decode, K = 16384 / 8192 -> 128 -> 8192) or `gemm` (prefill), `k_loop_entry_out` / `k_loop_mix_out`
   (rms_match + blend). Store the low-rank matrices as F16 (25 MB), or Q8_0 if it passes KLD.
4. **Loader.** A 30-line converter `scripts/loop_to_gguf.py` (safetensors -> `loop-*.gguf`, keys `loop.core_start/end`,
   `loop.mixers`, `loop.max_trained`) so Ruby keeps one file format; fold the tanh gates for (p, T) at load.
   Options `--loop FILE --loop-passes T` (server + gen), env `G9_LOOP`, `G9_LOOP_T`.
5. **Layer split** (`G9_SPLIT`): K must not fall inside 13..27 (each pass would hop twice) - reject, as PLE is rejected.
   Tensor split (`G9_TSPLIT`): the adapter math is per token and tiny: run it replicated on both cards.
6. **Gate.** (a) `--loop-passes 1` bit-identical to no adapter (check by text and logits). (b) A reference for T=2/3:
   top-1 agreement and KLD against an independent implementation on CPU (llama-modchip v3.4.0 or the PyTorch reference
   on the 123 GB server, short prompts; needs the BF16 base or their GGUF - ask before any download). (c) check-n (decode
   == forward_n bits) with the loop on. (d) MTP 1/2/3 greedy == plain. (e) host KV == VRAM KV text. (f) 2 slots == 1 slot.
   (g) RULER-style needle at 32K to catch a state leak between passes.

### 3.3 How loops interact with the rest

| Feature | Effect | Change needed |
|---|---|---|
| **KV cache (VRAM)** | +4 QSA layers a pass: f16 K/V 2 KiB + raw indexer key 256 B a token a layer -> **+9 KiB/token a pass**; Ruby's 20 KiB/token -> ~29 (T=2) / ~38 (T=3). In-VRAM context on 32 GB: ~405 K -> ~280 K / ~215 K tokens (estimate, same fit rule). Pooled indexer keys per pass too. | virtual-layer alloc (3.2.1) |
| **GDN state** | 12 GDN layers a pass x (2 MiB state + 0.2 MB conv ping-pong) = **+27 MB a slot a pass** (T=3: +55 MB) | same |
| **MTP** | draft unchanged (blk.40 reads `hbuf_` after the coda). Verify (`forward_n`, n = d+1 columns) runs all passes; rejected drafts roll back every pass's state: `k_gdn_commit` over virtual GDN layers, KV rows past n_past rewritten as today. Acceptance may drop a little (head trained on stock residuals). | commit table over virtual layers |
| **Slots** (`decode_batch`, `--slots`) | each slot carries all passes' state; batched columns share each pass's weight reads like pass 0 | `S.*` vectors include virtual layers |
| **Host KV** (`--kv-host`) | ring + block cache + pinned rows per virtual QSA layer; pinned host RAM per token x1.8 at T=3 (1M tokens: 24.2 -> ~44 GB; server has 123 GB, PLE mmap uses 11.5) | `qsa_init` / `kvh_*` loops over virtual layers |
| **Checkpoints / prefix cache** | `state_regions()` must list virtual GDN layers | yes |
| **PLE / vision** | unaffected (prelude, runs once) | none |

### 3.4 Speed (ESTIMATES; arithmetic shown)

**Bytes a token, measured from the local UD-Q4_K_XL header** (8 of 256 experts a layer): blk 12-15 GDN 65.6 MB,
QSA 61.3; blk 16-23 66.7 / 62.4; blk 24-39 68.8 / 64.5; lm_head 417 MB. Total ~3.06 GB a token; the core L12..27 is
**1.054 GB a pass** (34 % of the token's bytes, 40 % of its layers). At today's 127.2 tok/s (measured, README) that is
3.06 GB / 7.86 ms = **~390 GB/s effective**: decode is per-layer latency plus bandwidth, so cost scales with layers run.

**Is there a bandwidth win? No.** A pass needs the previous pass's output for the same token, so passes are serial and
each re-reads its 1.05 GB. On-chip memory on the MI50 is ~8 MB (4 MB L2 + 60 x 64 KB LDS) - three orders of
magnitude short of holding the core (even 8 experts of one layer, ~15 MB, do not fit). Weight reads are shared only
across *tokens* (MTP verify columns, slots, prefill), which works the same with or without the loop. The loop buys
depth per stored byte (VRAM), not speed.

**One card, decode without MTP** (base 127.2 tok/s = 7.86 ms; lm_head + final mixer ~0.65 ms -> body 7.2 ms = 0.18 ms
a layer):
- extra pass = 16 x 0.18 + adapter ~0.15 (5 low-rank ops, ~25 MB F16, 3 extra `hc_post`, ~12 launches) = **3.03 ms**
  (bytes check: 1.054 GB / 390 GB/s = 2.7 ms).
- T=2: 7.86 + 3.03 = 10.89 ms -> **~92 tok/s**. T=3: 13.92 ms -> **~72 tok/s** (1.77x slower).
- Cross-checks: author's H100 throughput ratio 1.79x at T=3, 1.48x at T=2; AtomicChat A6000 +4 layers (10 %) measured
  -7.6 % decode (model: -9 %); netprojects MLX 90 / 68 / 54 tok/s at T=1/2/3 (1.32x / 1.67x).

**One card, decode with MTP** (base ~170 tok/s on code, given). Cycle model from the q4-200 profile (d2, measured):
verify body 11.5 ms, draft + lm heads + host ~2.95 ms with the 1207 head -> cycle ~14.45 ms. An extra pass adds 40 % of
the verify body + adapter: 0.4 x 11.5 + 0.2 = 4.8 ms.
- T=2: 19.25 / 14.45 = 1.33x -> **~128 tok/s**; T=3: 24.05 / 14.45 = 1.66x -> **~102 tok/s**, if acceptance holds.
  With 5 % fewer accepted tokens a cycle: ~122 / ~97. Range: **T=2 120-130, T=3 95-105** on code. MTP hides the loop
  a little better than plain decode because the draft does not loop.

**One card, prefill at 4K** (base ~1560 tok/s, given; compute-bound, per-layer cost roughly uniform, ~95 % of the time
in the 40 layers): T=2 x(1 + 0.4 x 0.95) = 1.38 -> **~1130 tok/s**; T=3 x1.76 -> **~890 tok/s**. Adapter GEMMs are
~11.5 M MAC a token a pass vs ~1.1 G for the 16 core layers: noise.

**Two cards** (VRAM is not the reason: the looped model fits one 32 GB card with room; adapter 25 MB, state +55 MB a slot):
- Single-stream decode: layer split is serial (no gain); tensor split measured +1 % plain / +7 % MTP1 on the 35B.
  -> T=3 **~72-73 plain, ~100-110 with MTP**; T=2 ~93 / ~125-135.
- Prefill: today the layer split is serial (MoE host sync each layer) and tensor split measured -5 % (pp512). With the
  split-pipe session's chunk pipelining (estimated 1.6-1.8x on prompts of 2+ chunks, not landed) the loop splits evenly
  if the core is **duplicated on both cards** (+1.05 GB): card A = prelude + pass 0 + first half of pass 1 (36
  layer-steps), card B = rest of pass 1 + pass 2 + coda (36). T=3 -> **~1400-1600 tok/s**, T=2 -> ~1800-2000 tok/s.
- Batched slots on two cards: pipelined groups (split-pipe / q4-slots work) apply unchanged.

| (estimates) | Decode | Decode + MTP (code) | Prefill 4K |
|---|--:|--:|--:|
| Stock, 1 card (measured / given) | 127 | ~170 | ~1560 |
| T=2, 1 card | ~92 | 120-130 | ~1130 |
| T=3, 1 card | ~72 | 95-105 | ~890 |
| T=3, 2 cards, tensor split | ~73 | 100-110 | ~850 |
| T=3, 2 cards, pipelined layer split + duplicated core | ~72 | 95-105 | 1400-1600 |

**End-to-end, not per token:** on the tasks where v2.2 cuts thinking tokens ~47 % (planning, tool use, bug fixing),
T=3 takes 0.53 x 1.66-1.77 = **0.88-0.94x** the stock wall-clock with MTP / without (author's H100: ~9 % faster). On
math / competition code (thinking tokens flat) it is **~1.7x slower**. Accuracy over stock `xhigh`: a tie.

### 3.5 Recommendation

Worth adding as an opt-in mode after the release, not before: no speed upside, accuracy tie, a clear win only on
agent / tool / bug-fix thinking length. Effort estimate: ~2-3 sessions (virtual-layer state 1, pass loop + kernels +
loader 1, gate incl. a CPU reference 1). It needs one 51 MB download (`ckpt_best.safetensors`) and, for the reference
check, either a CPU runtime build or the BF16 base: **ask first**.

## 4. A Qwen4 27B with an engram table and looping (ESTIMATES)

Status: Qwen4-27B is announced (2026-09-22 per DataLearner) but **not released**: no weights, card, config or date.
Leaked kernel PRs (Kie.ai, unverified) suggest dense, hidden 5120, FF 14336, native MTP. Whether it has an engram table
is unconfirmed. A looped **Qwen3.8-27B** adapter exists ([sliderforthewin/Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B):
core L24..39 of 64 = 25 %, T up to 3-4, with rank-16 LoRA ~240 MB a pass), which gives the geometry to assume.

Assumptions: dense trunk ~27 B (like Qwen3.8-27B: Ruby's UD-IQ3_XXS reads ~10 GB a token, measured 38.9 tok/s plain,
57.6 with MTP on prose), engram table in host RAM like the 35B, loop core fraction f = 0.25 (Qwen3.8 adapter) or 0.40
(35B adapter), T passes. Bytes a token = trunk x (1 + (T-1) f) (+ ~0.24 GB a pass if the adapter carries LoRA).

**The engram does not move the GPU ceiling.** Its per-token cost is a host gather of ~16 rows (~1-2 KB) and two small
matvecs at one layer, measured ~0.05 ms a token on the 35B when the table is in the page cache. It can only *raise* the
ceiling indirectly: if Qwen puts part of the "27B" into the table, the dense trunk shrinks and every number below
scales by 27 / trunk-billions. It needs ~11-20 GB of free host RAM to stay cached (else 5 ms a token).

**Looping lowers it**, by the same argument as 3.4 (no on-chip reuse; dense layers are ~400 MB a layer at IQ3, far
beyond 8 MB on-chip).

Ceilings for one MI50 (1024 GB/s peak HBM2):

| (estimates, tok/s) | T=1 | T=2 f=.25 | T=3 f=.25 | T=2 f=.40 | T=3 f=.40 |
|---|--:|--:|--:|--:|--:|
| Bytes multiplier | 1.00 | 1.25 | 1.50 | 1.40 | 1.80 |
| Theoretical ceiling, IQ3-class (~10 GB) | ~102 | ~82 | ~68 | ~73 | ~57 |
| Theoretical ceiling, Q4-class (~16.6 GB) | ~62 | ~49 | ~41 | ~44 | ~34 |
| Ruby today's efficiency (~390 GB/s), IQ3, plain | 38.9 (measured, 3.8) | ~31 | ~26 | ~28 | ~22 |
| Same, with MTP (draft not looped: 1 + 0.92 (multiplier - 1)) | 57.6 (measured, 3.8) | ~47 | ~40 | ~42 | ~33 |
| At Ruby's big-kernel rate (~600 GB/s), IQ3, plain | ~60 | ~48 | ~40 | ~43 | ~33 |
| 2 cards, tensor split (+26 % measured on Qwen3.8-27B), IQ3, plain | ~49 | ~39 | ~33 | ~35 | ~28 |

Prefill is compute-bound and drops by the same multiplier (Qwen3.8-27B 336 tok/s pp512 measured -> T=3 f=.25 ~225,
f=.40 ~185). The realistic target for a looped Qwen4 27B at T=3 on one card is **~33-40 tok/s with MTP (~22-26
without)**, theoretical ceiling ~57-68 at IQ3; the engram is free on the GPU side and should be treated as a host-RAM requirement, not a speed lever.

## Sources

- [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (card, `ckpt_best.json`, `eval_v22/SCORECARD_QWEN4_35B.md`, safetensors header)
- [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next) (`vllm_looped_qwen4_exp/modeling_looped_qwen4_exp.py`, `layers.py`, `docs/QWEN4_ENGINE_OPTIMIZATIONS.md`), [jasontitus/loopedqwen `docs/QWEN4_35B_LOOP_PLAN.md`](https://github.com/jasontitus/loopedqwen/blob/main/docs/QWEN4_35B_LOOP_PLAN.md)
- [Qwen/Qwen4-35B-A3B config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Shokou1/Looped-Qwen4-35B-A3B-3x-q4](https://huggingface.co/Shokou1/Looped-Qwen4-35B-A3B-3x-q4) (card, `llama-qwen4-loop.patch`), [AtomicChat/Qwen4-35B-A3B-Looped-AD-Q4](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Looped-AD-Q4), [0xBakeer/Loop4-HC-v3.0](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B-BF16), [halofx adapter](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter), [netprojects/Looped-Qwen4](https://huggingface.co/netprojects/Looped-Qwen4), [TheBi11iona1re GGUF](https://huggingface.co/TheBi11iona1re/Qwen4-35B-A3B-OBLITERATED-Looped-Q4_K_M-GGUF)
- [master-is-six/Qwen4-35B-A3B-Shared-Engram-PLE](https://huggingface.co/master-is-six/Qwen4-35B-A3B-Shared-Engram-PLE) (table size 20.48 B params)
- [sliderforthewin/Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B)
- Qwen4-27B status: [DataLearner](https://www.datalearner.com/ai-models/pretrained-models/qwen4-27b), [Kie.ai leak analysis](https://kie.ai/blog/qwen4-27b-architecture-analysis), [Yotta Labs](https://www.yottalabs.ai/post/qwen-4-27b-release-date-specs-hardware-what-is-known-2026)
- [OrcaRouter: looped Qwen4 SGLang state bug](https://www.orcarouter.ai/blog/looped-qwen4-35b-a3b-sglang-leak) (third-party, not verified)
- Ruby: `src/models/qwen4-35b-a3b/*.inc`, `src/models/qwen3.8-27b/qwen35.hip` at rel 19026fd; README tables; session notes qwen4-decode, q4-200, qwen4-kvhost, split-pipe, flash-next-speed-research, qwen4-new-mtp.
