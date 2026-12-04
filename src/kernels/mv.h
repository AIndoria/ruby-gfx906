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
// ks > 1: split K over ks blocks per row group; out gets ks partial results, ps floats apart (sum them in fixed order)
void mv_q8(const DevMat & W, int64_t mat, const void * y, int64_t y_stride_blocks, float * out, int64_t out_stride, int nt, hipStream_t s,
           int ks = 1, int64_t ps = 0);
void mv_f32(const DevMat & W, int64_t mat, const float * x, int64_t x_stride, float * out, int64_t out_stride, int nt, hipStream_t s);

// MoE decode: out + z * oz = W[ids[z]] . (y + z * yz q8_1 blocks) for z < nz, one launch; ids on the device (no host
// sync). v4 quant layouts only: false (nothing run) for ROW or float matrices.
bool mv_q8_ids(const DevMat & W, const int * ids, int nz, const void * y, int64_t yz, float * out, int64_t oz, hipStream_t s);
// two one-column matvecs in one launch (blockIdx.z = which): oa = A . ya, ob = B . yb, each with mv_q8's arithmetic.
// v4 layouts with a fast kernel, A and B of one type and layout only: false (nothing run) otherwise. G9_PAIR=0: off.
bool mv_q8_pair(const DevMat & A, const void * ya, float * oa, const DevMat & B, const void * yb, float * ob, hipStream_t s);
// MoE prefill: n items (expert e, row r0) on the device (int pairs), one launch: out rows r0 .. r0 + nt - 1 (os floats
// apart) = W[e] . y rows r0 .. (ys q8_1 blocks apart), nt = mv_q8_items_nt(W) columns an item (the same per-column
// arithmetic as mv_q8). v4 quant layouts only: nt 0 / false (nothing run) for ROW or float matrices.
int mv_q8_items_nt(const DevMat & W);
bool mv_q8_items(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s);
// MoE prefill MMQ (mv_mmq.inc): n items (e | rows << 16, r0) on the device (int pairs), one launch: out rows
// r0 .. r0 + rows - 1 (os floats apart) = W[e] . y rows r0 .. (ys q8_1 blocks apart); rows a multiple of 8 and <=
// mv_mmq_cols(W). A wave a 64-row group: each superblock's weights loaded and decoded once an item, the activations
// through scalar loads. NVFP4 / Q8_0 v4 layouts of whole superblocks only: 0 / false (nothing run) otherwise.
// G9_MMQ_NC = 8 | 16 (default) | 32 | 64: the columns (rows of y) an item.
int mv_mmq_cols(const DevMat & W);
bool mv_mmq_items(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s);

// The layout a matrix is uploaded in: ROW (the fork's kernel, mv_row.inc) or v4. G9_LAYOUT=v4|row overrides; the
// default per type and shape comes from g9-mvtest side-by-side numbers (the faster one).
V4Layout pick_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat);
bool row_possible(ggml_type t, int64_t K, int64_t n_mat);   // the fork kernel takes this matrix

// out[n] = (up . x)[n] * silu((gate . x)[n]), one token, the fork's fused kernel. false (nothing run) unless both are ROW
// and of one type and shape. G9_NO_GLU=1 turns it off.
bool mv_q8_glu(const DevMat & up, const DevMat & gate, const void * y, float * out, hipStream_t s);

bool mv_q8_glu_ok(const DevMat & up, const DevMat & gate);   // mv_q8_glu would run (not just false) for this pair
// multi-column use (MTP verify, chunked prefill): ROW layout wherever a ROW kernel exists and 4 rows a block for 2..4
// columns (UD-IQ3_XXS MTP depth 1: 36.4 -> 44.6 tok/s). Call before loading weights. G9_MULTI=0 / G9_LAYOUT / G9_ROW_RNC override.
void mv_set_multi(bool on);
int mv_splits(const DevMat & W);   // a good ks for mv_q8 (1 unless the matrix has few row groups)
void mv_force_generic(bool on);   // A/B: the vecdotq baseline for every type (also G9_GENERIC=1)

} // namespace g9
