// B1-K. Qwen3 MoE W2, symmetric Marlin uint4b8 / G128, SM89 only.
// A warp owns 64 output channels x 8 sorted routes. The full reduction
// stays in registers. The grid is static even when expert occupancy changes.
#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#endif

namespace b1k {
using U = unsigned;
using H = unsigned short;
constexpr int K = 768, N = 2048, GROUP = 128, WARPS = 4, MAX_ROWS = 64;
__device__ unsigned long long launches[MAX_ROWS + 1];

__device__ __forceinline__ U bf16(float x) {
  H bits;
  asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(bits) : "f"(x));
  return bits;
}

__device__ __forceinline__ U mul2(U x, U y) {
  U out;
  asm("fma.rn.bf16x2 %0,%1,%2,%3;"
      : "=r"(out) : "r"(x), "r"(y), "r"(0u));
  return out;
}

// Each half of bits contains a nibble in the low four bits. Encoding
// 128 + nibble in BF16 and subtracting 136 gives exactly [-8,7].
__device__ __forceinline__ U dequant_pair(U bits, U scale) {
  U q = (bits & 0x000f000fu) | 0x43004300u;
  U unbiased;
  asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(unbiased)
      : "r"(q), "r"(0x3f803f80u), "r"(0xc308c308u));
  return mul2(unbiased, scale);
}

__device__ __forceinline__ void update(float (&c)[4], U q, U scales, U x0, U x1) {
  const U lo = (scales & 0xffffu) * 0x10001u;
  const U hi = (scales >> 16) * 0x10001u;
  // MMA row.col: rows are channels, columns are routes. The Marlin word's
  // successive nibble pairs (same nibble in each half) are A0,A2,A1,A3.
  const U a0 = dequant_pair(q, lo);
  const U a1 = dequant_pair(q >> 8, hi);
  const U a2 = dequant_pair(q >> 4, lo);
  const U a3 = dequant_pair(q >> 12, hi);
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x0), "r"(x1));
}

__global__ __launch_bounds__(WARPS * 32) void b1k_down_sm89(
    const U* __restrict__ x, H* __restrict__ out,
    const uint4* __restrict__ w, const uint4* __restrict__ s,
    const int* __restrict__ sorted, const int* __restrict__ experts,
    const int* __restrict__ padded, const float* __restrict__ router,
    int routes, int local_e, int count) {
  if (count && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
    atomicAdd(launches + routes / 8, 1ULL);
  const int base = blockIdx.y * 8;
  if (base + 8 > *padded) return;
  const int e = experts[blockIdx.y];
  if (static_cast<U>(e) >= static_cast<U>(local_e)) return;

  const int lane = threadIdx.x & 31;
  const int row = lane / 4, sub = lane & 3;
  const int tile = blockIdx.x * WARPS + threadIdx.x / 32;
  const int id = sorted[base + row];
  const bool valid = static_cast<U>(id) < static_cast<U>(routes);
  const U* xr = x + (valid ? id : 0) * (K / 2) + sub;
  // Packed weight shape [E,48,4096] int32. Each tile has 32 uint4.
  const uint4* wr = w + (e * (K / 16) * (N / 64) + tile) * 32 + lane;
  // Group scales are 8x8-transposed inside each 64-column tile.
  const uint4* sr = s + (e * (K / GROUP) * (N / 64) + tile) * 8 + row;
  float acc[4][4] = {};
#pragma unroll 1
  for (int g = 0; g < K / GROUP; ++g) {
    const uint4 sc = sr[g * (N / 8)];
#pragma unroll
    for (int t = 0; t < GROUP / 16; ++t) {
      const int kt = g * (GROUP / 16) + t;
      const uint4 q = wr[kt * (N / 2)];
      const U x0 = valid ? xr[kt * 8] : 0;
      const U x1 = valid ? xr[kt * 8 + 4] : 0;
      update(acc[0], q.x, sc.x, x0, x1);
      update(acc[1], q.y, sc.y, x0, x1);
      update(acc[2], q.z, sc.z, x0, x1);
      update(acc[3], q.w, sc.w, x0, x1);
    }
  }
  // C fragments hold two consecutive routes, each at channel row and row+8.
  // Match vLLM's BF16 round-before-router-multiply. No writes for absent
  // EP routes. The normal masked moe_sum remains responsible for them.
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = sorted[base + sub * 2 + i];
    if (static_cast<U>(r) < static_cast<U>(routes)) {
      const U a = bf16(router[r]) * 0x10001u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const U v = bf16(acc[j][i]) | (bf16(acc[j][i + 2]) << 16);
        const U y = mul2(v, a);
        const int idx = r * N + tile * 64 + j * 16 + row;
        out[idx] = H(y);
        out[idx + 8] = H(y >> 16);
      }
    }
  }
}
}  // namespace b1k

#ifndef __CUDACC_RTC__
extern "C" int b1k_launch(
    const void* x, void* out, const void* w, const void* s,
    const int* sorted, const int* experts, const int* padded,
    const float* router, int routes, int local_e, int blocks, int count,
    cudaStream_t stream) {
  using namespace b1k;
  if (!x || !out || !w || !s || !sorted || !experts || !padded || !router ||
      routes < 8 || routes > MAX_ROWS * 8 || routes % 8 ||
      (local_e != 128 && local_e != 22 && local_e != 21) ||
      blocks <= 0 || blocks > (routes + 128 * 7) / 8)
    return int(cudaErrorInvalidValue);
  const dim3 grid(N / (64 * WARPS), blocks);
  b1k_down_sm89<<<grid, WARPS * 32, 0, stream>>>(
      static_cast<const U*>(x), static_cast<H*>(out),
      static_cast<const uint4*>(w), static_cast<const uint4*>(s),
      sorted, experts, padded, router, routes, local_e, count);
  return int(cudaPeekAtLastError());
}

// Drain-time diagnostics only. Never called from a forward or graph capture.
extern "C" int b1k_read(unsigned long long* host) {
  return int(cudaMemcpyFromSymbol(host, b1k::launches, sizeof(b1k::launches)));
}
#endif
