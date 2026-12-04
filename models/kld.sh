#!/bin/bash
# The KLD gate: Ruby's next-token distribution against llama.cpp's on the same GGUF file and the same text.
#
#   ./kld.sh RUBY_BIN_DIR LLAMA_BIN_DIR MODEL.gguf TEXT.txt [OUT_DIR]
#
# 1. Reference, once per file (kept in OUT_DIR, default .): llama.cpp's llama-perplexity over 4 chunks of 512 tokens
#    of TEXT.txt, one token at a time (-ub 1), saving its log-probs (MODEL.kldbase, about 1 GB).
# 2. Ruby on the same chunks: g9-kld feeds the tokens one at a time (decode), then as whole chunks (--prefill).
# Gate: mean KLD at most 0.01 and the same top token at least 95 % of the time, for both.
# Env: RUN= prefix for every command, e.g. RUN="$RUBY/scripts/run.sh" to run inside Ruby's container.
set -eu
RB=$1; LB=$2; M=$3; T=$4; OUT=${5:-.}
RUN=${RUN:-}
B="$OUT/$(basename "$M" .gguf).kldbase"
if [ ! -s "$B" ]; then
  echo "reference: llama-perplexity -> $B"
  $RUN $LB/llama-perplexity -m "$M" -ngl 99 -fa 1 -f "$T" -c 512 --chunks 4 -b 512 -ub 1 --kl-divergence-base "$B" \
    > "$B.ref.log" 2>&1
  grep -aE "Final estimate" "$B.ref.log" || { echo "reference failed: see $B.ref.log"; exit 1; }
fi
for mode in decode prefill; do
  x=""; [ $mode = prefill ] && x=--prefill
  echo "$mode: $($RUN $RB/g9-kld "$M" "$B" --chunks 4 $x 2>&1 | grep -aE "Mean KLD|Same top p|GATE" | tr -s ' ' | tr '\n' ' ')"
done
