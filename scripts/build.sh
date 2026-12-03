#!/bin/bash
# scripts/build.sh [targets...]: configure + build in a ROCm gfx906 container (cmake / ninja), at most 8 jobs.
# Same settings as scripts/run.sh (G9_IMAGE, G9_MOUNT, scripts/local.env). The default image is ruby-dev: the
# Dockerfile's toolchain stage (its ROCm base plus cmake / ninja), built here on first use.
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
[ -f scripts/local.env ] && . scripts/local.env
MNT=${G9_MOUNT:-$(dirname "$ROOT")}
IMG=${G9_IMAGE:-ruby-dev}
if [ "$IMG" = ruby-dev ] && ! docker image inspect ruby-dev > /dev/null 2>&1; then
  echo "building the ruby-dev image (the Dockerfile's toolchain stage), once"
  docker build -q --target toolchain -t ruby-dev . > /dev/null
fi
mkdir -p build
docker run --rm --user "$(id -u):$(id -g)" -v "$MNT:$MNT" -w "$ROOT" "$IMG" bash -c "
  set -e
  command -v cmake > /dev/null && command -v ninja > /dev/null ||
    { echo 'image $IMG has no cmake / ninja: unset G9_IMAGE to use ruby-dev, or use an image that has them'; exit 1; }
  if [ ! -f build/build.ninja ]; then
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
      -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_PREFIX_PATH=/opt/rocm > build/cmake.log 2>&1 || { tail -40 build/cmake.log; exit 1; }
  fi
  ninja -C build -j8 $*
"
