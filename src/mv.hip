// Generic v4 matvec: one lane per row, split-K over the waves of a block, LDS reduce (no float atomics: gfx906 has
// none, they become CAS loops). The per-block arithmetic is ggml-cuda's vec_dot_*_q8_1 (vecdotq.cuh, vendored,
// MIT), so the result is llama.cpp's MMVQ math up to float summation order. Fast per-type kernels (LDS grids,
// v_perm sign decode) replace these for the hot types; this one is the exact-math baseline and the fallback.
#include "common.cuh"
#include "vecdotq.cuh"
#include "mv.h"
#include "device.h"

namespace g9 {

bool DevMat::quant() const {
    return !(L.type == GGML_TYPE_F32 || L.type == GGML_TYPE_F16 || L.type == GGML_TYPE_BF16);
}

template <ggml_type T> struct QT;
#define G9_QT(T, BLK, VD, VDR) template <> struct QT<T> { \
    static constexpr int bs = sizeof(BLK); static constexpr int qk = ggml_cuda_type_traits<T>::qk; \
    static constexpr int qi = ggml_cuda_type_traits<T>::qi; static constexpr int vdr = VDR; \
    static __device__ __forceinline__ float vd(const void * x, const block_q8_1 * y, int iqs) { return VD(x, y, 0, iqs); } };
G9_QT(GGML_TYPE_Q4_0,    block_q4_0,    vec_dot_q4_0_q8_1,    VDR_Q4_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q4_1,    block_q4_1,    vec_dot_q4_1_q8_1,    VDR_Q4_1_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_0,    block_q5_0,    vec_dot_q5_0_q8_1,    VDR_Q5_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_1,    block_q5_1,    vec_dot_q5_1_q8_1,    VDR_Q5_1_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q8_0,    block_q8_0,    vec_dot_q8_0_q8_1,    VDR_Q8_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q1_0,    block_q1_0,    vec_dot_q1_0_q8_1,    VDR_Q1_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q2_0,    block_q2_0,    vec_dot_q2_0_q8_1,    VDR_Q2_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_MXFP4,   block_mxfp4,   vec_dot_mxfp4_q8_1,   VDR_MXFP4_Q8_1_MMVQ)
G9_QT(GGML_TYPE_NVFP4,   block_nvfp4,   vec_dot_nvfp4_q8_1,   VDR_NVFP4_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q2_K,    block_q2_K,    vec_dot_q2_K_q8_1,    VDR_Q2_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q3_K,    block_q3_K,    vec_dot_q3_K_q8_1,    VDR_Q3_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q4_K,    block_q4_K,    vec_dot_q4_K_q8_1,    VDR_Q4_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_K,    block_q5_K,    vec_dot_q5_K_q8_1,    VDR_Q5_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q6_K,    block_q6_K,    vec_dot_q6_K_q8_1,    VDR_Q6_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_XXS, block_iq2_xxs, vec_dot_iq2_xxs_q8_1, VDR_IQ2_XXS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_XS,  block_iq2_xs,  vec_dot_iq2_xs_q8_1,  VDR_IQ2_XS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_S,   block_iq2_s,   vec_dot_iq2_s_q8_1,   VDR_IQ2_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ3_XXS, block_iq3_xxs, vec_dot_iq3_xxs_q8_1, VDR_IQ3_XXS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ3_S,   block_iq3_s,   vec_dot_iq3_s_q8_1,   VDR_IQ3_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ1_S,   block_iq1_s,   vec_dot_iq1_s_q8_1,   VDR_IQ1_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ1_M,   block_iq1_m,   vec_dot_iq1_m_q8_1,   VDR_IQ1_M_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ4_NL,  block_iq4_nl,  vec_dot_iq4_nl_q8_1,  VDR_IQ4_NL_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ4_XS,  block_iq4_xs,  vec_dot_iq4_xs_q8_1,  VDR_IQ4_XS_Q8_1_MMVQ)

static constexpr int g_of(int bs) { return bs % 4 == 0 ? 1 : bs % 2 == 0 ? 2 : 4; }

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
#define GAS __attribute__((address_space(1)))

// load one superblock's W words for this lane (full superblock: quads then dwords)
template <int W>
static __device__ __forceinline__ void load_sb(const uint8_t * sb, int lane, uint32_t (&wv)[W]) {
    constexpr int Q = W / 4, R = W % 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const u32x4 v = __builtin_nontemporal_load((const GAS u32x4 *) (sb + q * 1024) + lane);
        wv[4 * q + 0] = v.x; wv[4 * q + 1] = v.y; wv[4 * q + 2] = v.z; wv[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) wv[4 * Q + r] = __builtin_nontemporal_load((const GAS uint32_t *) (sb + Q * 1024 + r * 256) + lane);
}

template <ggml_type T>
static __device__ __forceinline__ float block_dot(const void * x, const block_q8_1 * y) {
    float s = 0.0f;
#pragma unroll
    for (int kqs = 0; kqs < QT<T>::qi; kqs += QT<T>::vdr) s += QT<T>::vd(x, y, kqs);
    return s;
}

template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) k_mv_q8(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, int64_t ystride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1;
    extern __shared__ float red[];
    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int j = wave; j < nsb_full; j += S) {
        uint32_t wv[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
        for (int b = 0; b < G; ++b)
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] += block_dot<T>((const uint8_t *) wv + b * BS, y + t * ystride + (int64_t) (j * G + b) * BPQ);
    }
    if (rem && wave == nsb_full % S) {
        const int j = nsb_full;
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
#pragma unroll
        for (int b = 0; b < G - 1; ++b)
            if (b < rem)
#pragma unroll
                for (int t = 0; t < NT; ++t) acc[t] += block_dot<T>((const uint8_t *) wv + b * BS, y + t * ystride + (int64_t) (j * G + b) * BPQ);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(t * S + wave) * 64 + lane] = acc[t];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float s = 0.0f;
            for (int w = 0; w < S; ++w) s += red[(t * S + w) * 64 + lane];
            if (row < N) out[t * ostride + row] = s;
        }
    }
}

template <ggml_type T> struct FT;
template <> struct FT<GGML_TYPE_F32>  { static constexpr int E = 32; static __device__ __forceinline__ float get(const uint32_t * w, int i) { return __uint_as_float(w[i]); } };
template <> struct FT<GGML_TYPE_BF16> { static constexpr int E = 64; static __device__ __forceinline__ float get(const uint32_t * w, int i) { return __uint_as_float((i & 1 ? w[i / 2] >> 16 : w[i / 2] & 0xFFFFu) << 16); } };
template <> struct FT<GGML_TYPE_F16>  { static constexpr int E = 64; static __device__ __forceinline__ float get(const uint32_t * w, int i) {
    __half_raw h; h.x = (uint16_t) (i & 1 ? w[i / 2] >> 16 : w[i / 2] & 0xFFFFu); return __half2float(__half(h)); } };

template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) k_mv_f(const uint8_t * __restrict__ Wm, const float * __restrict__ x, int64_t xstride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    constexpr int W = 32, E = FT<T>::E;
    extern __shared__ float red[];
    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int j = wave; j < nsb_full; j += S) {
        uint32_t wv[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float * xt = x + t * xstride + (int64_t) j * E;
#pragma unroll
            for (int i = 0; i < E; ++i) acc[t] = fmaf(FT<T>::get(wv, i), xt[i], acc[t]);
        }
    }
    if (rem && wave == nsb_full % S) {
        const int j = nsb_full;
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
        for (int t = 0; t < NT; ++t) {
            const float * xt = x + t * xstride + (int64_t) j * E;
            for (int i = 0; i < rem; ++i) acc[t] = fmaf(FT<T>::get(wv, i), xt[i], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(t * S + wave) * 64 + lane] = acc[t];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        for (int t = 0; t < NT; ++t) {
            float s = 0.0f;
            for (int w = 0; w < S; ++w) s += red[(t * S + w) * 64 + lane];
            if (row < N) out[t * ostride + row] = s;
        }
    }
}

// ggml-cuda quantize_q8_1 math: d = amax / 127, q = round(x / d), ds = (d, d * sum q)
__global__ void k_quantize_q8_1(const float * __restrict__ x, block_q8_1 * __restrict__ y, int64_t K, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n % 32 == 0, so whole 32-groups exit together
    const float xi = x[i];
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    const int64_t t = i / K, k = i % K;
    block_q8_1 * b = y + t * (K / QK8_1) + k / QK8_1;
    b->qs[k % QK8_1] = q;
    if (k % QK8_1 == 0) b->ds = make_half2(d, d * sum);
}

void quantize_q8_1(const float * x, void * y, int64_t K, int nt, hipStream_t s) {
    const int64_t n = K * nt;
    k_quantize_q8_1<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, (block_q8_1 *) y, K, n);
}

#include "mv_fast.inc"

static bool g_generic = getenv("G9_GENERIC") != nullptr;
void mv_force_generic(bool on) { g_generic = on; }

static int waves_for(const V4Layout & L) {
    static const int64_t target = getenv("G9_WAVES") ? atoi(getenv("G9_WAVES")) : 960;   // total waves per matvec
    const int64_t want = (target + L.n_rg - 1) / L.n_rg;
    int64_t S = std::min<int64_t>(8, std::max<int64_t>(1, want));
    S = std::min<int64_t>(S, std::max<int64_t>(1, L.nsb()));
    return (int) S;
}

template <ggml_type T, int NT>
static void launch_q8(const DevMat & Wd, int64_t m, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = Wd.L;
    const int S = waves_for(L);
    if constexpr (Fast<T>::ok) {
        if (!g_generic) {
            k_mv_fast<T, NT><<<(unsigned) L.n_rg, 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), (const block_q8_1 *) y, ys, out, os,
                (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes);
            return;
        }
    }
    k_mv_q8<T, NT><<<(unsigned) L.n_rg, 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), (const block_q8_1 *) y, ys, out, os,
        (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes);
}

template <ggml_type T, int NT>
static void launch_f(const DevMat & Wd, int64_t m, const float * x, int64_t xs, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = Wd.L;
    const int S = waves_for(L);
    k_mv_f<T, NT><<<(unsigned) L.n_rg, 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), x, xs, out, os,
        (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes);
}

template <int NT>
static void dispatch_q8(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    switch (W.L.type) {
#define C(T) case T: launch_q8<T, NT>(W, m, y, ys, out, os, s); break;
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: throw std::runtime_error(std::string("mv_q8: no kernel for ") + ggml_type_name(W.L.type));
    }
}

template <int NT>
static void dispatch_f(const DevMat & W, int64_t m, const float * x, int64_t xs, float * out, int64_t os, hipStream_t s) {
    switch (W.L.type) {
        case GGML_TYPE_F32:  launch_f<GGML_TYPE_F32, NT>(W, m, x, xs, out, os, s); break;
        case GGML_TYPE_F16:  launch_f<GGML_TYPE_F16, NT>(W, m, x, xs, out, os, s); break;
        case GGML_TYPE_BF16: launch_f<GGML_TYPE_BF16, NT>(W, m, x, xs, out, os, s); break;
        default: throw std::runtime_error(std::string("mv_f32: not a float type: ") + ggml_type_name(W.L.type));
    }
}

void mv_q8(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s) {
    const block_q8_1 * yb = (const block_q8_1 *) y;
    while (nt > 0) {
        const int c = nt >= 8 ? 8 : nt >= 4 ? 4 : nt >= 2 ? 2 : 1;
        if (c == 8) dispatch_q8<8>(W, m, yb, ys, out, os, s);
        else if (c == 4) dispatch_q8<4>(W, m, yb, ys, out, os, s);
        else if (c == 2) dispatch_q8<2>(W, m, yb, ys, out, os, s);
        else dispatch_q8<1>(W, m, yb, ys, out, os, s);
        yb += c * ys; out += c * os; nt -= c;
    }
}

void mv_f32(const DevMat & W, int64_t m, const float * x, int64_t xs, float * out, int64_t os, int nt, hipStream_t s) {
    while (nt > 0) {
        const int c = nt >= 4 ? 4 : nt >= 2 ? 2 : 1;
        if (c == 4) dispatch_f<4>(W, m, x, xs, out, os, s);
        else if (c == 2) dispatch_f<2>(W, m, x, xs, out, os, s);
        else dispatch_f<1>(W, m, x, xs, out, os, s);
        x += c * xs; out += c * os; nt -= c;
    }
}

} // namespace g9
