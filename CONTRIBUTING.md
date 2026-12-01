# Contributing

## Quality

Every kernel or numerics change must pass the KLD gate: decode-path KLD against a frozen llama.cpp reference on the
same GGUF. Report mean KLD before and after in the pull request.

Speed changes also need token identity: `g9-gen --check-n` (0 columns differ), MTP greedy output identical to
plain greedy, and a fresh process fed a prompt longer than one prefill chunk (over 1024 tokens) giving the same
greedy text with `--mtp 1` and `--mtp 0`. The first chunk of a cold process runs a different GEMM path from the
chunks after it, and a short prompt never reaches the second.

## Benchmarks

- Run only on an idle GPU (no other jobs, `gpu_busy_percent` under 10).
- Cool down 120 s, one warm-up run, then two measured runs. Report both.
- Compare against a same-day llama.cpp baseline on the same file and the same power cap.
- Report decode (tok/s), pp512 and pp8192, plus the power cap and clocks if prefill is power-bound.

## Commits

One change a commit, with the measured effect in the message.
