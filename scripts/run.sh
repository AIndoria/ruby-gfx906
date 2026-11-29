#!/bin/bash
# scripts/run.sh CMD...: run an engine binary in the GPU container (ROCm 7.14 image), repo as working dir.
cd "$(dirname "$0")/.."
ROOT=$(pwd)
exec docker run --rm --user "$(id -u):$(id -g)" --device=/dev/kfd --device=/dev/dri --group-add 44 --group-add 991 --ipc=host \
  --security-opt seccomp=unconfined --ulimit core=0 -e HOME=/tmp ${G9_ENV} -v /home/user/LLMs:/home/user/LLMs -w "$ROOT" \
  ${G9_IMAGE:-rocm-gfx906:latest} "$@"
