# Release gate

`tests/release.sh IMAGE [--prev IMAGE] [--quick]` decides whether an image can ship. Run it through gpuq on one GPU:

    gpuq add -n gate --gpu 1 -- tests/release.sh ghcr.io/g0ldd1/ruby-gfx906:1.1.9-rc --prev ghcr.io/g0ldd1/ruby-gfx906:1.1.8

It writes `tests/out/<image>-<time>/SUMMARY.txt` (one PASS / FAIL / WAIVED line a check) and `results.jsonl`, and exits
non-zero if anything failed. No tag without a green SUMMARY in the release notes.

| Layer | What |
|---|---|
| A | the CPU test programs (`g9-*-test`, `g9-q4fuzz`), built from this tree |
| B | what is in the image: binaries, every `tune/*.tune` of the tree, entrypoint, labels |
| C | per model (`tests/models.conf`): golden replies at temperature 0, streamed = non-streamed, no special tokens or tool markup, finish reason, usage, thinking on, `/`, `/health`, `/v1/models`, `/metrics`, error format, keep-alive, a client hanging up mid-stream |
| F | the server log: the tune table loaded when the tree has one, no errors or warnings |
| D–I | tool calls, vision, numerics, speed, long context: not written yet (the gate fails until they are) |

Rules:

1. **Exact, not "contains".** Golden replies (`tests/golden/<model>.json`) are compared byte for byte. When an engine
   change moves the numerics, re-bless with `--bless`, read the diff, and commit the new goldens with the change.
2. **Every check has been seen to fail.** The gate is proven on old images with known bugs (`tests/README.md`, below).
3. **Can't run = FAIL.** A missing model, a server that does not come up, a request that errors: all FAIL.
4. **Clean GPU in and out.** Before and after every server: no test containers, VRAM under 1 GB.
5. **Known failures go in `tests/waivers.txt`** with a reason and an expiry; they show as WAIVED.

## Proven on

| Image | Known bug | Gate result |
|---|---|---|
| 1.1.8 | none known | PASS |
| 1.1.7 | Qwen4 tune tables missing from the image | FAIL: B.tune-tables, F.qwen4.tune-loaded |
| 1.1.6 | same, plus Inkling leaks `<\|end_message\|>` | FAIL: the two above + 12 Inkling golden/no-markers checks |
| 1.1.5 | same as 1.1.6 | FAIL: same 14 checks |

Run 2026-12-08 with `tests/out-proof.sh` (quick gate, all three models).
