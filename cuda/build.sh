#!/usr/bin/env bash
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
arch=${MOE_PP_SM:-89}
"${NVCC:-nvcc}" -O3 -std=c++17 "-arch=sm_$arch" -Xcompiler=-fPIC -shared \
  "$dir/../moe-ep-topology-study/high-concurrency/boundary.cu" -o "$dir/libboundary.so"
sha256sum "$dir/../moe-ep-topology-study/high-concurrency/boundary.cu" "$dir/libboundary.so"
"${NVCC:-nvcc}" -O3 -std=c++17 "-arch=sm_$arch" -Xcompiler=-fPIC -shared \
  "$dir/row_boundary.cu" -o "$dir/libboundary_rows.so"
sha256sum "$dir/row_boundary.cu" "$dir/libboundary_rows.so"
