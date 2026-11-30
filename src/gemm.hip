// Batched prefill matmuls (ruby): fp16 dequantisation of any weight layout + rocBLAS GEMM. The per-type value
// formulas are ggml's dequantize_row_* (ggml-quants.c, MIT), one 32-weight sub-block a thread.
#include "common.cuh"
#include "gemm.h"
#include <hip/hip_fp16.h>
#include "device.h"
#include <rocblas/rocblas.h>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace g9 {

struct DqP {
    int64_t N, K;
    size_t row_bytes;      // ROW / R4: bytes a row
    int layout;            // 0 ROW, 1 v4, 2 R4
    int r4;                // R4 kind (row4_layout)
    int W;                 // v4: dwords a full superblock
    int64_t nsb_full;
    size_t rg_bytes;
    int blck, bs;          // ggml block: elements, bytes
};

static __device__ __forceinline__ uint32_t ld16(const uint8_t * p) { return (uint32_t) p[0] | (uint32_t) p[1] << 8; }
static __device__ __forceinline__ uint32_t ld32(const uint8_t * p) { return ld16(p) | ld16(p + 2) << 16; }
static __device__ __forceinline__ float ldh(const uint8_t * p) { __half_raw h; h.x = (uint16_t) ld16(p); return __half2float(__half(h)); }

// byte offset of (row, superblock sb, word w) in a v4 matrix (repack.h v4_word_offset)
static __device__ __forceinline__ size_t v4_off(const DqP & p, int64_t row, int64_t sb, int w) {
    const int64_t rg = row / 64, lane = row % 64;
    const size_t base = (size_t) rg * p.rg_bytes + (size_t) sb * p.W * 256;
    if (sb >= p.nsb_full) return base + (size_t) w * 256 + lane * 4;
    const int Q = p.W / 4;
    if (w < 4 * Q) return base + (size_t) (w / 4) * 1024 + lane * 16 + (w % 4) * 4;
    return base + (size_t) Q * 1024 + (size_t) (w - 4 * Q) * 256 + lane * 4;
}
// the dword holding byte `byte` of row `row` (GGUF row order) in a v4 matrix
static __device__ __forceinline__ uint32_t v4_word(const uint8_t * mat, const DqP & p, int64_t row, int64_t byte) {
    const int64_t w = byte / 4;
    return *(const uint32_t *) (mat + v4_off(p, row, w / p.W, (int) (w % p.W)));
}

template <ggml_type T> struct DQ;
#define G9_DQ(T, QK, BS) template <> struct DQ<T> { static constexpr int qk = QK, bs = BS; \
    static __device__ __forceinline__ void run(const uint8_t * b, int s, float * y); }; \
    __device__ __forceinline__ void DQ<T>::run(const uint8_t * b, int s, float * y)

G9_DQ(GGML_TYPE_Q8_0, 32, 34) { const float d = ldh(b); for (int j = 0; j < 32; ++j) y[j] = (float) (int8_t) b[2 + j] * d; }
G9_DQ(GGML_TYPE_Q4_0, 32, 18) {
    const float d = ldh(b);
    for (int j = 0; j < 16; ++j) { y[j] = ((int) (b[2 + j] & 0xF) - 8) * d; y[j + 16] = ((int) (b[2 + j] >> 4) - 8) * d; }
}
G9_DQ(GGML_TYPE_Q4_1, 32, 20) {
    const float d = ldh(b), m = ldh(b + 2);
    for (int j = 0; j < 16; ++j) { y[j] = (b[4 + j] & 0xF) * d + m; y[j + 16] = (b[4 + j] >> 4) * d + m; }
}
G9_DQ(GGML_TYPE_Q5_0, 32, 22) {
    const float d = ldh(b); const uint32_t qh = ld32(b + 2);
    for (int j = 0; j < 16; ++j) {
        const int x0 = ((b[6 + j] & 0xF) | (((qh >> j) << 4) & 0x10)) - 16, x1 = ((b[6 + j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16;
        y[j] = x0 * d; y[j + 16] = x1 * d;
    }
}
G9_DQ(GGML_TYPE_Q5_1, 32, 24) {
    const float d = ldh(b), m = ldh(b + 2); const uint32_t qh = ld32(b + 4);
    for (int j = 0; j < 16; ++j) {
        const int x0 = (b[8 + j] & 0xF) | (((qh >> j) << 4) & 0x10), x1 = (b[8 + j] >> 4) | ((qh >> (j + 12)) & 0x10);
        y[j] = x0 * d + m; y[j + 16] = x1 * d + m;
    }
}
G9_DQ(GGML_TYPE_IQ4_NL, 32, 18) {
    const float d = ldh(b);
    for (int j = 0; j < 16; ++j) { y[j] = d * kvalues_iq4nl[b[2 + j] & 0xF]; y[j + 16] = d * kvalues_iq4nl[b[2 + j] >> 4]; }
}
G9_DQ(GGML_TYPE_IQ4_XS, 256, 136) {
    const float d = ldh(b);
    const int ls = ((b[4 + s / 2] >> 4 * (s % 2)) & 0xF) | (((ld16(b + 2) >> 2 * s) & 3) << 4);
    const float dl = d * (ls - 32);
    const uint8_t * q = b + 8 + 16 * s;
    for (int j = 0; j < 16; ++j) { y[j] = dl * kvalues_iq4nl[q[j] & 0xF]; y[j + 16] = dl * kvalues_iq4nl[q[j] >> 4]; }
}
G9_DQ(GGML_TYPE_Q2_K, 256, 84) {
    const float d = ldh(b + 80), mn = ldh(b + 82);
    const int n = s / 4, j4 = s % 4, sh = 2 * j4;
    for (int h = 0; h < 2; ++h) {
        const uint8_t sc = b[8 * n + 2 * j4 + h];
        const float dl = d * (sc & 0xF), ml = mn * (sc >> 4);
        const uint8_t * q = b + 16 + 32 * n + 16 * h;
        for (int l = 0; l < 16; ++l) y[16 * h + l] = dl * ((int8_t) ((q[l] >> sh) & 3)) - ml;
    }
}
G9_DQ(GGML_TYPE_Q3_K, 256, 110) {
    const float dall = ldh(b + 108);
    uint32_t aux[4];
    aux[0] = ld32(b + 96); aux[1] = ld32(b + 100); const uint32_t tmp = ld32(b + 104);
    const uint32_t km1 = 0x03030303, km2 = 0x0f0f0f0f;
    aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
    aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
    const int8_t * sc = (const int8_t *) aux;
    const int n = s / 4, j4 = s % 4, sh = 2 * j4;
    const uint8_t m = (uint8_t) (1u << (4 * n + j4));
    for (int h = 0; h < 2; ++h) {
        const float dl = dall * (sc[8 * n + 2 * j4 + h] - 32);
        const uint8_t * q = b + 32 + 32 * n + 16 * h, * hm = b + 16 * h;
        for (int l = 0; l < 16; ++l) y[16 * h + l] = dl * ((int8_t) ((q[l] >> sh) & 3) - ((hm[l] & m) ? 0 : 4));
    }
}
static __device__ __forceinline__ void scale_min_k4(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
G9_DQ(GGML_TYPE_Q4_K, 256, 144) {
    const float d = ldh(b), mn = ldh(b + 2);
    int sc, m; scale_min_k4(s, b + 4, sc, m);
    const float d1 = d * sc, m1 = mn * m;
    const uint8_t * q = b + 16 + 32 * (s / 2);
    for (int l = 0; l < 32; ++l) y[l] = d1 * ((s & 1) ? q[l] >> 4 : q[l] & 0xF) - m1;
}
G9_DQ(GGML_TYPE_Q5_K, 256, 176) {
    const float d = ldh(b), mn = ldh(b + 2);
    int sc, m; scale_min_k4(s, b + 4, sc, m);
    const float d1 = d * sc, m1 = mn * m;
    const uint8_t * q = b + 48 + 32 * (s / 2), * qh = b + 16;
    for (int l = 0; l < 32; ++l) y[l] = d1 * (((s & 1) ? q[l] >> 4 : q[l] & 0xF) + ((qh[l] >> s) & 1 ? 16 : 0)) - m1;
}
G9_DQ(GGML_TYPE_Q6_K, 256, 210) {
    const float d = ldh(b + 208);
    const int n = s / 4, k = s % 4;
    const uint8_t * ql = b + 64 * n + (k & 1) * 32, * qh = b + 128 + 32 * n;
    const int8_t * sc = (const int8_t *) (b + 192 + 8 * n);
    for (int l = 0; l < 32; ++l) {
        const int nib = k >= 2 ? ql[l] >> 4 : ql[l] & 0xF;
        const int q = (int8_t) ((nib | (((qh[l] >> (2 * k)) & 3) << 4))) - 32;
        y[l] = d * sc[l / 16 + 2 * k] * q;
    }
}
G9_DQ(GGML_TYPE_IQ2_XXS, 256, 66) {
    const float d = ldh(b);
    const uint32_t a0 = ld32(b + 2 + 8 * s), a1 = ld32(b + 6 + 8 * s);
    const float db = d * (0.5f + (a1 >> 28)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *) (iq2xxs_grid + ((a0 >> 8 * l) & 255));
        const uint8_t signs = ksigns_iq2xs[(a1 >> 7 * l) & 127];
        for (int j = 0; j < 8; ++j) y[8 * l + j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
    }
}
G9_DQ(GGML_TYPE_IQ2_XS, 256, 74) {
    const float d = ldh(b);
    const float db[2] = {d * (0.5f + (b[66 + s] & 0xF)) * 0.25f, d * (0.5f + (b[66 + s] >> 4)) * 0.25f};
    for (int l = 0; l < 4; ++l) {
        const uint32_t q = ld16(b + 2 + 2 * (4 * s + l));
        const uint8_t * grid = (const uint8_t *) (iq2xs_grid + (q & 511));
        const uint8_t signs = ksigns_iq2xs[q >> 9];
        for (int j = 0; j < 8; ++j) y[8 * l + j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
    }
}
G9_DQ(GGML_TYPE_IQ2_S, 256, 82) {
    const float d = ldh(b);
    const float db[2] = {d * (0.5f + (b[74 + s] & 0xF)) * 0.25f, d * (0.5f + (b[74 + s] >> 4)) * 0.25f};
    const uint8_t * qs = b + 2 + 4 * s, * sg = b + 34 + 4 * s;
    const uint32_t qh = b[66 + s];
    for (int l = 0; l < 4; ++l) {
        const uint8_t * grid = (const uint8_t *) (iq2s_grid + (qs[l] | ((qh << (8 - 2 * l)) & 0x300)));
        for (int j = 0; j < 8; ++j) y[8 * l + j] = db[l / 2] * grid[j] * (sg[l] & kmask_iq2xs[j] ? -1.f : 1.f);
    }
}
G9_DQ(GGML_TYPE_IQ3_XXS, 256, 98) {
    const float d = ldh(b);
    const uint8_t * qs = b + 2 + 8 * s;
    const uint32_t a = ld32(b + 66 + 4 * s);
    const float db = d * (0.5f + (a >> 28)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
        const uint8_t signs = ksigns_iq2xs[(a >> 7 * l) & 127];
        const uint8_t * g1 = (const uint8_t *) (iq3xxs_grid + qs[2 * l]), * g2 = (const uint8_t *) (iq3xxs_grid + qs[2 * l + 1]);
        for (int j = 0; j < 4; ++j) {
            y[8 * l + j] = db * g1[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            y[8 * l + j + 4] = db * g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
        }
    }
}
G9_DQ(GGML_TYPE_IQ3_S, 256, 110) {
    const float d = ldh(b);
    const uint8_t * qs = b + 2 + 8 * s, * sg = b + 74 + 4 * s;
    const uint32_t qh = b[66 + s];
    const float db = d * (1 + 2 * ((b[106 + s / 2] >> 4 * (s & 1)) & 0xF));
    for (int l = 0; l < 4; ++l) {
        const uint8_t * g1 = (const uint8_t *) (iq3s_grid + (qs[2 * l] | ((qh << (8 - 2 * l)) & 256)));
        const uint8_t * g2 = (const uint8_t *) (iq3s_grid + (qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)));
        for (int j = 0; j < 4; ++j) {
            y[8 * l + j] = db * g1[j] * (sg[l] & kmask_iq2xs[j] ? -1.f : 1.f);
            y[8 * l + j + 4] = db * g2[j] * (sg[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
        }
    }
}

// iq1s_grid value j (-1, 0, 1) from the GPU table (nibbles: values 0-3 low, 4-7 high; stored + 1)
static __device__ __forceinline__ int g1(uint32_t g, int j) { return (int) ((g >> (j < 4 ? 8 * j : 8 * (j - 4) + 4)) & 0xF) - 1; }
G9_DQ(GGML_TYPE_IQ1_S, 256, 50) {
    const float d = ldh(b);
    const uint32_t qh = ld16(b + 34 + 2 * s);
    const float dl = d * (2 * ((qh >> 12) & 7) + 1), delta = qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
    for (int l = 0; l < 4; ++l) {
        const uint32_t g = iq1s_grid_gpu[b[2 + 4 * s + l] | (((qh >> 3 * l) & 7) << 8)];
        for (int j = 0; j < 8; ++j) y[8 * l + j] = dl * (g1(g, j) + delta);
    }
}
G9_DQ(GGML_TYPE_IQ1_M, 256, 56) {
    uint32_t sc[4];
    for (int k = 0; k < 4; ++k) sc[k] = ld16(b + 48 + 2 * k);
    __half_raw hr; hr.x = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    const float d = __half2float(__half(hr));
    const float dl1 = d * (2 * ((sc[s / 2] >> (6 * (s % 2) + 0)) & 7) + 1), dl2 = d * (2 * ((sc[s / 2] >> (6 * (s % 2) + 3)) & 7) + 1);
    const uint8_t * qs = b + 4 * s, * qh = b + 32 + 2 * s;
    const int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700), qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700)};
    const float dlt[4] = {qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA, qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA,
                          qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA, qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA};
    for (int l = 0; l < 4; ++l) {
        const uint32_t g = iq1s_grid_gpu[idx[l]];
        for (int j = 0; j < 8; ++j) y[8 * l + j] = (l < 2 ? dl1 : dl2) * (g1(g, j) + dlt[l]);
    }
}

// R4 super-block (repack.h): d, 2 zero bytes, scales, then 16 code bytes a sub-block
static __device__ __forceinline__ void dq_r4(const uint8_t * b, int kind, int s, float * y) {
    const float d = ldh(b);
    const bool H = kind >= 4;
    int s0, s1;
    if (H) { s0 = b[4 + s] & 15; s1 = b[4 + s] >> 4; }
    else   { s0 = s1 = (ld32(b + 4) >> 4 * s) & 15; }
    const uint8_t * q = b + (H ? 16 : 8) + 16 * s;
    for (int j = 0; j < 32; ++j) {
        const int sh = j < 16 ? s0 : s1;
        const float db = kind == 1 ? d * (0.5f + (float) sh) * 0.5f : kind == 2 ? d * (float) (1 + 2 * sh) : d * (0.5f + (float) sh) * 0.25f;
        const int code = (q[j & 15] >> (j < 16 ? 0 : 4)) & 15, mi = code & 7;
        const int mag = kind == 1 ? (mi == 7 ? 62 : 4 + 8 * mi) : kind == 2 ? 1 + 2 * mi : (mi == 0 ? 8 : mi == 1 ? 25 : 43);   // repack.cpp MX / MS / M2
        y[j] = db * (float) (code & 8 ? -mag : mag);
    }
}

static __device__ __forceinline__ void put32(__half * out, const DqP & p, int64_t n, int s, const float * y, bool trans) {
    if (trans) {
        __half * o = out + (int64_t) s * 32 * p.N + n;
#pragma unroll
        for (int j = 0; j < 32; ++j) o[(int64_t) j * p.N] = __float2half(y[j]);
    } else {
        __half2 * o = (__half2 *) (out + n * p.K + (int64_t) s * 32);
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j] = __floats2half2_rn(y[2 * j], y[2 * j + 1]);
    }
}

// one 32-weight sub-block a thread; trans: consecutive threads take consecutive rows (coalesced [K][N] stores)
template <ggml_type T>
__global__ void __launch_bounds__(256) k_dq(const uint8_t * __restrict__ mat, DqP p, __half * __restrict__ out, int trans) {
    const int64_t ns = p.K / 32, i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= p.N * ns) return;
    const int64_t n = trans ? i % p.N : i / ns;
    const int s = (int) (trans ? i / p.N : i % ns);
    float y[32];
    if (p.layout == 2) {
        const int rbs = p.r4 >= 4 ? 144 : 136;
        dq_r4(mat + n * p.row_bytes + (int64_t) (s / 8) * rbs, p.r4, s % 8, y);
    } else {
        constexpr int QK = DQ<T>::qk, BS = DQ<T>::bs;
        const int64_t blk = (int64_t) s * 32 / QK;
        const int sub = (s * 32 % QK) / 32;
        if (p.layout == 0) DQ<T>::run(mat + n * p.row_bytes + blk * BS, sub, y);
        else {
            uint32_t lb[(BS + 3) / 4 + 1];
            const int64_t off = blk * BS, w0 = off / 4, w1 = (off + BS - 1) / 4;
            for (int64_t w = w0; w <= w1; ++w) lb[w - w0] = v4_word(mat, p, n, 4 * w);
            DQ<T>::run((const uint8_t *) lb + (off & 3), sub, y);
        }
    }
    put32(out, p, n, s, y, trans);
}

// transposed dequant of ROW / R4 matrices, tiled: a block takes 64 rows x 256 k; the tile's raw bytes are staged in LDS
// with coalesced 16-bit loads (each row's 256 k are contiguous), then wave w decodes sub-blocks 2w, 2w + 1 of every
// row (lane = row) and stores them as [k][N] (a wave writes 128 contiguous bytes an instruction).
template <ggml_type T, bool R4>
__global__ void __launch_bounds__(256) k_dqt(const uint8_t * __restrict__ mat, DqP p, __half * __restrict__ out) {
    constexpr int QK = DQ<T>::qk, BS = DQ<T>::bs, RB = R4 ? 144 : (256 / QK) * BS;
    __shared__ uint16_t raw[64 * RB / 2];
    const int t = threadIdx.x;
    const int64_t n0 = (int64_t) blockIdx.x * 64, kt = blockIdx.y;
    const int rbt = R4 ? (p.r4 >= 4 ? 144 : 136) : RB;   // bytes of this tile in a row
    for (int i = t; i < 64 * rbt / 2; i += 256) {
        const int r = i / (rbt / 2), c = i % (rbt / 2);
        if (n0 + r < p.N) raw[r * (RB / 2) + c] = ((const uint16_t *) (mat + (n0 + r) * p.row_bytes + kt * rbt))[c];
    }
    __syncthreads();
    const int r = t & 63, w = t >> 6;
    if (n0 + r >= p.N) return;
    const uint8_t * rb = (const uint8_t *) raw + r * RB;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int sl = 2 * w + u;
        float y[32];
        if (R4) dq_r4(rb, p.r4, sl, y);
        else if (QK == 32) DQ<T>::run(rb + sl * BS, 0, y);
        else DQ<T>::run(rb, sl, y);
        __half * o = out + (kt * 256 + sl * 32) * p.N + n0 + r;
#pragma unroll
        for (int j = 0; j < 32; ++j) o[(int64_t) j * p.N] = __float2half(y[j]);
    }
}

// fp32 / fp16 / bf16 weights
template <int E>   // 0 f32, 1 f16, 2 bf16
__global__ void __launch_bounds__(256) k_dq_f(const uint8_t * __restrict__ mat, DqP p, __half * __restrict__ out, int trans) {
    const int64_t ns = p.K / 32, i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= p.N * ns) return;
    const int64_t n = trans ? i % p.N : i / ns;
    const int s = (int) (trans ? i / p.N : i % ns);
    constexpr int ES = E == 0 ? 4 : 2;
    float y[32];
    for (int j = 0; j < 32; ++j) {
        const int64_t byte = ((int64_t) s * 32 + j) * ES;
        uint32_t u;
        if (p.layout == 0) u = ES == 4 ? ld32(mat + n * p.row_bytes + byte) : ld16(mat + n * p.row_bytes + byte);
        else { u = v4_word(mat, p, n, byte); if (ES == 2) u = (byte & 2) ? u >> 16 : u & 0xFFFF; }
        if (E == 0) y[j] = __uint_as_float(u);
        else if (E == 1) { __half_raw h; h.x = (uint16_t) u; y[j] = __half2float(__half(h)); }
        else y[j] = __uint_as_float(u << 16);
    }
    put32(out, p, n, s, y, trans);
}

bool dq_supported(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16: case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: return true;
        default: return false;
    }
}

void dq_f16(const DevMat & W, int64_t m, void * outv, bool trans, hipStream_t st) {
    __half * out = (__half *) outv;
    const V4Layout & L = W.L;
    if (L.K % 32) throw std::runtime_error("dq_f16: K % 32");
    DqP p{L.N, L.K, L.row_bytes, L.row ? (L.r4 ? 2 : 0) : 1, L.r4, L.W, L.nsb_full, L.rg_bytes, L.blck, L.bs};
    const int64_t n = L.N * (L.K / 32);
    const dim3 gr((unsigned) ((n + 255) / 256));
    const uint8_t * mat = W.mat(m);
    const int tr = trans ? 1 : 0;
    static const bool tiled = getenv("G9_DQ_UNTILED") == nullptr;
    // Q3_K: the tiled kernel's results differ from ggml (cause not found yet; the untiled kernel is exact) -> untiled
    if (tiled && trans && L.row && L.K % 256 == 0 && L.type != GGML_TYPE_F32 && L.type != GGML_TYPE_F16 && L.type != GGML_TYPE_BF16 &&
        L.type != GGML_TYPE_Q3_K) {
        const dim3 gt((unsigned) ((L.N + 63) / 64), (unsigned) (L.K / 256));
        if (L.r4) { k_dqt<GGML_TYPE_IQ3_XXS, true><<<gt, 256, 0, st>>>(mat, p, out); return; }
        switch (L.type) {
#define G9_C(T) case T: k_dqt<T, false><<<gt, 256, 0, st>>>(mat, p, out); return;
            G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
            G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
            G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
            G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M)
#undef G9_C
            default: break;
        }
    }
    switch (L.type) {
#define G9_C(T) case T: k_dq<T><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        G9_C(GGML_TYPE_Q8_0) G9_C(GGML_TYPE_Q4_0) G9_C(GGML_TYPE_Q4_1) G9_C(GGML_TYPE_Q5_0) G9_C(GGML_TYPE_Q5_1) G9_C(GGML_TYPE_IQ4_NL)
        G9_C(GGML_TYPE_IQ4_XS) G9_C(GGML_TYPE_Q2_K) G9_C(GGML_TYPE_Q3_K) G9_C(GGML_TYPE_Q4_K) G9_C(GGML_TYPE_Q5_K) G9_C(GGML_TYPE_Q6_K)
        G9_C(GGML_TYPE_IQ2_XXS) G9_C(GGML_TYPE_IQ2_XS) G9_C(GGML_TYPE_IQ2_S) G9_C(GGML_TYPE_IQ3_XXS) G9_C(GGML_TYPE_IQ3_S)
        G9_C(GGML_TYPE_IQ1_S) G9_C(GGML_TYPE_IQ1_M)
#undef G9_C
        case GGML_TYPE_F32:  k_dq_f<0><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        case GGML_TYPE_F16:  k_dq_f<1><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        case GGML_TYPE_BF16: k_dq_f<2><<<gr, 256, 0, st>>>(mat, p, out, tr); break;
        default: throw std::runtime_error(std::string("dq_f16: type ") + ggml_type_name(L.type));
    }
}

__global__ void k_f2h(const float * __restrict__ x, int64_t ldx, __half * __restrict__ y, int64_t K, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = __float2half(x[(i / K) * ldx + i % K]);
}
__global__ void k_h2f(const __half * __restrict__ x, int64_t N, float * __restrict__ y, int64_t ldo, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[(i / N) * ldo + i % N] = __half2float(x[i]);
}
void f32_to_f16(const float * x, void * y, int64_t n, hipStream_t s) {
    k_f2h<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, n, (__half *) y, n, n);
}

#define G9_RB(x) do { rocblas_status e_ = (x); if (e_ != rocblas_status_success) \
    throw std::runtime_error(std::string("rocblas: ") + rocblas_status_to_string(e_) + " at " #x); } while (0)

Gemm::Gemm(hipStream_t s) : st_(s) {
    rocblas_handle h;
    G9_RB(rocblas_create_handle(&h));
    G9_RB(rocblas_set_stream(h, s));
    h_ = h;
    prof_ = getenv("G9_GEMM_PROF") != nullptr;
}
Gemm::~Gemm() { if (h_) rocblas_destroy_handle((rocblas_handle) h_); }

static void grow(DevBuf & b, size_t bytes, hipStream_t s) {
    if (b.n >= bytes) return;
    G9_CK(hipStreamSynchronize(s));
    b.alloc(bytes);
}

void Gemm::run(const DevMat & W, const float * x, int64_t ldx, float * out, int64_t ldo, int nt) {
    const int64_t N = W.L.N, K = W.L.K;
    static const bool f32out = getenv("G9_GEMM_OUT") && !strcmp(getenv("G9_GEMM_OUT"), "f32");
    static const bool notrans = getenv("G9_GEMM_NT") != nullptr;   // weights [N][K] (T, N GEMM) instead of [K][N] (N, N)
    grow(wh_, (size_t) N * K * 2, st_); grow(xh_, (size_t) nt * K * 2, st_);
    if (!f32out) grow(oh_, (size_t) nt * N * 2, st_);
    hipEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    if (prof_) { G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1)); G9_CK(hipEventCreate(&e2)); G9_CK(hipEventRecord(e0, st_)); }
    const int64_t nx = (int64_t) nt * K;
    k_f2h<<<(unsigned) ((nx + 255) / 256), 256, 0, st_>>>(x, ldx, xh_.as<__half>(), K, nx);
    dq_f16(W, 0, wh_.as<__half>(), !notrans, st_);
    if (prof_) G9_CK(hipEventRecord(e1, st_));
    const float a = 1.0f, b = 0.0f;
    const rocblas_operation opA = notrans ? rocblas_operation_transpose : rocblas_operation_none;
    const rocblas_int lda = notrans ? (rocblas_int) K : (rocblas_int) N;
    rocblas_handle h = (rocblas_handle) h_;
    if (f32out)
        G9_RB(rocblas_gemm_ex(h, opA, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) K, &a, wh_.p, rocblas_datatype_f16_r, lda,
            xh_.p, rocblas_datatype_f16_r, (rocblas_int) K, &b, out, rocblas_datatype_f32_r, (rocblas_int) ldo, out, rocblas_datatype_f32_r,
            (rocblas_int) ldo, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    else {
        G9_RB(rocblas_gemm_ex(h, opA, rocblas_operation_none, (rocblas_int) N, nt, (rocblas_int) K, &a, wh_.p, rocblas_datatype_f16_r, lda,
            xh_.p, rocblas_datatype_f16_r, (rocblas_int) K, &b, oh_.p, rocblas_datatype_f16_r, (rocblas_int) N, oh_.p, rocblas_datatype_f16_r,
            (rocblas_int) N, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        const int64_t no = (int64_t) nt * N;
        k_h2f<<<(unsigned) ((no + 255) / 256), 256, 0, st_>>>(oh_.as<__half>(), N, out, ldo, no);
    }
    if (prof_) {
        G9_CK(hipEventRecord(e2, st_)); G9_CK(hipEventSynchronize(e2));
        float t1, t2; G9_CK(hipEventElapsedTime(&t1, e0, e1)); G9_CK(hipEventElapsedTime(&t2, e1, e2));
        dq_ms += t1; mm_ms += t2;
        (void) hipEventDestroy(e0); (void) hipEventDestroy(e1); (void) hipEventDestroy(e2);
    }
}

} // namespace g9
