// Matrix-vector products on v4-packed weights.
#pragma once
#include <hip/hip_runtime.h>
#include "repack.h"

namespace g9 {

// a weight matrix (or stack of experts) on the device, v4 layout
struct DevMat {
    V4Layout L;
    const uint8_t * d = nullptr;
    bool quant() const;            // activations go in as q8_1 (else fp32)
    const uint8_t * mat(int64_t m) const { return d + (size_t) m * L.mat_bytes; }
};

constexpr int QK8 = 32;            // q8_1 block: half2 (d, d * sum q) + 32 int8
constexpr size_t Q8_BYTES = 36;
inline size_t q8_bytes(int64_t K) { return (size_t) (K / QK8) * Q8_BYTES; }

// x [nt][K] fp32 -> y [nt][K/32] q8_1 (ggml-cuda's quantize_q8_1 math). K % 32 == 0.
void quantize_q8_1(const float * x, void * y, int64_t K, int nt, hipStream_t s);

// out[t][n] = sum_k W[n][k] * x[t][k] for t < nt; mat = expert index.
//   quant types: y = q8_1 of x (y_stride = blocks per token); float types: x fp32 (x_stride = floats per token)
// out_stride: floats between tokens' outputs.
void mv_q8(const DevMat & W, int64_t mat, const void * y, int64_t y_stride_blocks, float * out, int64_t out_stride, int nt, hipStream_t s);
void mv_f32(const DevMat & W, int64_t mat, const float * x, int64_t x_stride, float * out, int64_t out_stride, int nt, hipStream_t s);

void mv_force_generic(bool on);   // A/B: the vecdotq baseline for every type (also G9_GENERIC=1)

} // namespace g9
