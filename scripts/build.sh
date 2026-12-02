#!/bin/bash
# scripts/build.sh [targets...]: configure + build in a ROCm gfx906 container (cmake / ninja), at most 8 jobs.
# Same settings as scripts/run.sh (G9_IMAGE, G9_MOUNT, scripts/local.env).
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
[ -f scripts/local.env ] && . scripts/local.env
MNT=${G9_MOUNT:-$(dirname "$ROOT")}
docker run --rm --user "$(id -u):$(id -g)" -v "$MNT:$MNT" -w "$ROOT" ${G9_IMAGE:-mixa3607/rocm-gfx906:7.14-complete} bash -c "
  set -e
  if [ ! -f build/build.ninja ]; then
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
      -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_PREFIX_PATH=/opt/rocm > build/../.cmake.log 2>&1 || { tail -40 .cmake.log; exit 1; }
  fi
  ninja -C build -j8 $*
"
