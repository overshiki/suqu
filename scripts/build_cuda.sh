#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
arch="${SUQU_CUDA_ARCH:-native}"
cmake -S cpp -B _build_cuda -DCMAKE_BUILD_TYPE=Release \
  -DSUQU_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch"
cmake --build _build_cuda -j
