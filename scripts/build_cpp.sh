#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cmake -S cpp -B _build_cpp -DCMAKE_BUILD_TYPE=Release
cmake --build _build_cpp -j
