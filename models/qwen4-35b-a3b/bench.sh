#!/bin/bash
# Ruby vs llama.cpp on Qwen4-35B-A3B, same session, same file: decode (128 tokens) with and without MTP, and prefill
# of 512 tokens (llama-bench -p 512 -n 128). Three Ruby runs each.
#
#   ./bench.sh RUBY_BIN_DIR LLAMA_BIN_DIR MODEL-00001-of-00002.gguf
#
# RUBY_BIN_DIR   Ruby's build/bin (g9-gen)
# LLAMA_BIN_DIR  llama.cpp's bin (llama-bench). The numbers in README.md use upstream llama.cpp.
# Env:  COOL=40   before every run wait for an idle GPU, then until the junction is at or below this many C
#                 (at most 10 min); 0: don't wait
#       RUN=      prefix for every command, e.g. RUN="$RUBY/scripts/run.sh" to run inside Ruby's container
# The power cap is read and printed, never changed.
set -u
RB=$1; LB=$2; M=$3
COOL=${COOL:-40}; RUN=${RUN:-}
D=$(for c in /sys/class/drm/card[0-9]*/device; do [ -f $c/gpu_busy_percent ] || continue; [ -n "${ROCR_VISIBLE_DEVICES:-}" ] && [ "GPU-$(cat $c/unique_id 2>/dev/null)" != "${ROCR_VISIBLE_DEVICES%%,*}" ] && continue; echo $c; break; done); H=$(ls -d $D/hwmon/hwmon* | head -1)
tl() { for t in $H/temp*_label; do [ "$(cat $t)" = $1 ] && cat ${t%_label}_input && return; done; echo 0; }
rest() { [ "$COOL" = 0 ] && return
  while [ "$(cat $D/gpu_busy_percent)" -ge 10 ]; do sleep 5; done; sleep 60
  for i in $(seq 120); do [ $(tl junction) -le $((COOL * 1000)) ] && break; sleep 5; done; }
st() { echo "[cap $(($(cat $H/power1_cap) / 1000000)) W, junction $(($(tl junction) / 1000)) C]"; }
P="The history of the Roman Empire"

echo "== $(basename "$M") $(st)"
rest; s=$(st)
echo "llama.cpp pp512 tg128: $($RUN $LB/llama-bench -m "$M" -ngl 99 -fa 1 -ot per_layer_token_embd=CPU -p 512 -n 128 -r 3 2>/dev/null |
  grep -E 'pp512|tg128' | awk -F'|' '{print $(NF-1)}' | tr -s ' ' | tr '\n' ' ') $s"
for r in 1 2 3; do rest; s=$(st)
  echo "ruby prefill 512 r$r: $($RUN $RB/g9-gen "$M" --pp 512 2>&1 | grep -oE 'run 2: [0-9.]+ s \([0-9.]+ tok/s\)') $s"; done
for d in 0 1; do for r in 1 2 3; do rest; s=$(st)
  echo "ruby decode mtp $d r$r: $($RUN $RB/g9-gen "$M" -p "$P" --temp 0 -n 128 --mtp $d 2>&1 |
    grep -oE 'decode [0-9]+ tokens.*' | tail -1) $s"; done; done
echo "== done"
