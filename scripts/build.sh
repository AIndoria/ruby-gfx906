#!/bin/bash
# scripts/build.sh [targets...]: configure + build in the rocm-gfx906 image (cmake/ninja), at most 8 jobs.
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
docker run --rm --user "$(id -u):$(id -g)" -v /home/user/LLMs:/home/user/LLMs -w "$ROOT" rocm-gfx906:latest bash -c "
  set -e
  if [ ! -f build/build.ninja ]; then
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
      -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_PREFIX_PATH=/opt/rocm > build/../.cmake.log 2>&1 || { tail -40 .cmake.log; exit 1; }
  fi
  ninja -C build -j8 $*
"
