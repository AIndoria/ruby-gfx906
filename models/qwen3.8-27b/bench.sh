#!/bin/bash
# Ruby vs llama.cpp on one Qwen3.8-27B GGUF, same session, same file: decode (128 tokens), decode with MTP depth 1
# (a prose and a code prompt), prefill of 512 tokens, and sustained prefill of 8192 tokens (two runs; the second,
# warmed-up run is the number).
#
#   ./bench.sh RUBY_BIN_DIR LLAMA_BIN_DIR MODEL.gguf
#
# RUBY_BIN_DIR   Ruby's build/bin (g9-gen)
# LLAMA_BIN_DIR  llama.cpp's bin (llama-bench). The numbers in README.md use llama.cpp-gfx906.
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
PROSE="The history of the Roman Empire"
CODE=$(printf '%s\n' "// C++: a thread-safe LRU cache with get, put and a capacity limit" "#include <list>" \
  "#include <unordered_map>" "#include <mutex>" "")

echo "== $(basename "$M") $(st)"
rest; s=$(st)
echo "llama.cpp pp512 tg128: $($RUN $LB/llama-bench -m "$M" -ngl 99 -fa 1 -p 512 -n 128 -r 3 2>/dev/null |
  grep -E 'pp512|tg128' | awk -F'|' '{print $(NF-1)}' | tr -s ' ' | tr '\n' ' ') $s"
for r in 1 2; do rest; s=$(st)
  echo "ruby decode r$r: $($RUN $RB/g9-gen "$M" -p "$PROSE" --temp 0 -n 128 2>&1 | grep -oE 'decode [0-9]+ tokens.*') $s"; done
rest; s=$(st)
echo "ruby pp512: $($RUN $RB/g9-gen "$M" --pp 512 --ctx 1400 2>&1 | grep -E 'run [12]' | tr '\n' ' ') $s"
for k in prose code; do
  [ $k = prose ] && P="$PROSE" || P="$CODE"
  rest; s=$(st)
  echo "ruby mtp1 $k: $($RUN $RB/g9-gen "$M" -p "$P" --temp 0 -n 128 --mtp 1 2>&1 |
    grep -oE 'decode [0-9]+ tokens.*|accept[^,]*' | tr '\n' ' ') $s"
done
for eng in llama ruby; do
  rest; s=$(st)
  if [ $eng = llama ]; then
    echo "llama.cpp pp8192 runs: $($RUN $LB/llama-bench -m "$M" -ngl 99 -fa 1 -p 8192 -n 0 -r 2 -o json 2>/dev/null |
      grep -A3 samples_ts | tr -s ' \n' ' ') $s"
  else
    echo "ruby pp8192: $($RUN $RB/g9-gen "$M" --pp 8192 --ctx 8992 2>&1 | grep -E 'run [12]' | tr '\n' ' ') $s"
  fi
done
echo "== done"
