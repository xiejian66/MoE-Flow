#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
nvcc_bin=${NVCC:-nvcc}
"$nvcc_bin" --version
tmp="$(mktemp ./libb1k.so.XXXXXX)"
trap 'rm -f -- "$tmp"' EXIT
"$nvcc_bin" -O3 -std=c++17 --shared -Xcompiler=-fPIC --cudart=shared \
  -gencode arch=compute_89,code=sm_89 -Xptxas=-v -lineinfo down.cu -o "$tmp"
mv -f -- "$tmp" ./libb1k.so
sha256sum down.cu libb1k.so
