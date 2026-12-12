#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
using BF = __nv_bfloat16;
struct alignas(8) FourBF { BF v[4]; };
struct alignas(4) FourI8 { int8_t v[4]; };
constexpr int width = 2048;
constexpr int group_width = 128;
constexpr int raw_bytes = 8192;
constexpr int compressed_bytes = 6176;

__device__ __forceinline__ size_t row_offset(int row, int raw_rows) {
    return size_t(min(row, raw_rows)) * raw_bytes
         + size_t(max(row - raw_rows, 0)) * compressed_bytes;
}

// One warp covers 128 values. Every lane owns four consecutive elements.
// Two 256-thread blocks cover one Qwen hidden-state row.
template<bool copy_exact, bool write_quant>
__global__ void pack_kernel(const BF* __restrict__ hidden, const BF* __restrict__ residual,
                            uint8_t* __restrict__ wire, int raw_rows) {
    const int row = blockIdx.x;
    const int vec = blockIdx.y * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x % warpSize;
    const int group = vec / warpSize;
    const size_t index = size_t(row) * width / 4 + vec;
    uint8_t* packet = wire + row_offset(row, raw_rows);
    uint8_t* payload = packet + width * sizeof(BF);
    if constexpr (copy_exact) {
        reinterpret_cast<FourBF*>(packet)[vec] = reinterpret_cast<const FourBF*>(residual)[index];
        if (row < raw_rows) {
            reinterpret_cast<FourBF*>(payload)[vec] = reinterpret_cast<const FourBF*>(hidden)[index];
        }
    }
    if constexpr (write_quant) {
        if (row >= raw_rows) {
            const FourBF input = reinterpret_cast<const FourBF*>(hidden)[index];
            float peak = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                peak = fmaxf(peak, fabsf(__bfloat162float(input.v[i])));
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
            }
            BF scale = __float2bfloat16_rn(peak / 127.0f);
            if (__bfloat162float(scale) == 0.0f) scale = __float2bfloat16_rn(1.0f);
            if (lane == 0) reinterpret_cast<BF*>(payload + width)[group] = scale;
            FourI8 q;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float z = __bfloat162float(input.v[i]) / __bfloat162float(scale);
                q.v[i] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, z))));
            }
            reinterpret_cast<FourI8*>(payload)[vec] = q;
        }
    }
}

__global__ void unpack_kernel(const uint8_t* __restrict__ wire, BF* __restrict__ hidden,
                              BF* __restrict__ residual, int raw_rows) {
    const int row = blockIdx.x;
    const int vec = blockIdx.y * blockDim.x + threadIdx.x;
    const int group = vec / (group_width / 4);
    const size_t index = size_t(row) * width / 4 + vec;
    const uint8_t* packet = wire + row_offset(row, raw_rows);
    const uint8_t* payload = packet + width * sizeof(BF);
    reinterpret_cast<FourBF*>(residual)[index] = reinterpret_cast<const FourBF*>(packet)[vec];
    FourBF h;
    if (row < raw_rows) {
        h = reinterpret_cast<const FourBF*>(payload)[vec];
    } else {
        const float scale = __bfloat162float(reinterpret_cast<const BF*>(payload + width)[group]);
        const FourI8 q = reinterpret_cast<const FourI8*>(payload)[vec];
        #pragma unroll
        for (int i = 0; i < 4; ++i) h.v[i] = __float2bfloat16_rn(q.v[i] * scale);
    }
    reinterpret_cast<FourBF*>(hidden)[index] = h;
}
}  // namespace

extern "C" int pack_boundary(const BF* hidden, const BF* residual, uint8_t* wire,
                             int rows, int raw_rows, int split, cudaStream_t stream) {
    if (rows < 0 || raw_rows < 0 || raw_rows > rows) return cudaErrorInvalidValue;
    if (!rows) return cudaSuccess;
    const dim3 grid(rows, 2);
    if (split) {
        pack_kernel<false,true><<<grid,256,0,stream>>>(hidden,residual,wire,raw_rows);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        pack_kernel<true,false><<<grid,256,0,stream>>>(hidden,residual,wire,raw_rows);
    } else {
        pack_kernel<true,true><<<grid,256,0,stream>>>(hidden,residual,wire,raw_rows);
    }
    return cudaGetLastError();
}

extern "C" int unpack_boundary(const uint8_t* wire, BF* hidden, BF* residual, int rows,
                               int raw_rows, cudaStream_t stream) {
    if (rows < 0 || raw_rows < 0 || raw_rows > rows) return cudaErrorInvalidValue;
    if (!rows) return cudaSuccess;
    unpack_kernel<<<dim3(rows,2),256,0,stream>>>(wire,hidden,residual,raw_rows);
    return cudaGetLastError();
}
