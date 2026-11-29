// Fast v4 matvecs (included by mv.hip). Same integer math per 32-weight sub-block as vecdotq.cuh, same float
// summation order as the generic kernel, so the output is bit-identical to it; the speed comes from:
//  - codebook grids in LDS (from global: 259 vs 550 GB/s in E1b),
//  - signs decoded in ALU (parity bit + v_perm byte masks) instead of the ksigns table,
//  - activations through scalar loads (address space 4), shared by the 64 lanes (rows) of a wave,
//  - compile-time byte offsets into the superblock registers (alignbyte for 2-byte aligned fields).

#define CAS __attribute__((address_space(4)))
#ifndef G9_FAST_WPE
#define G9_FAST_WPE 4   // waves per SIMD the fast kernels are built for (4: <= 64 VGPRs, 3: <= 84)
#endif

// byte reads from the superblock registers; offsets are compile-time after unrolling
static __device__ __forceinline__ uint32_t rd32_(const uint32_t * w, int B) {
    return B % 4 == 0 ? w[B / 4] : __builtin_amdgcn_alignbyte(w[B / 4 + 1], w[B / 4], B % 4);
}
static __device__ __forceinline__ uint32_t rd16_(const uint32_t * w, int B) { return (w[B / 4] >> (8 * (B % 4))) & 0xFFFFu; }
static __device__ __forceinline__ uint32_t rd8_(const uint32_t * w, int B) { return (w[B / 4] >> (8 * (B % 4))) & 0xFFu; }
#define rd32(B) rd32_(w, (B))
#define rd16(B) rd16_(w, (B))
#define rd8(B) rd8_(w, (B))

static __device__ __forceinline__ float h2f_bits(uint32_t h) { __half_raw r; r.x = (uint16_t) h; return __half2float(__half(r)); }

// 4 sign bits -> bytes of 0/1 (t) and 0x00/0xFF (m); (g ^ m) + t negates the bytes whose bit is set (no byte is 0)
static __device__ __forceinline__ uint32_t sgn_t(uint32_t nib) { return __umul24(nib, 0x00204081u) & 0x01010101u; }
static __device__ __forceinline__ uint32_t sgn_m(uint32_t t) { return __builtin_amdgcn_perm(0u, 0u, t | 0x0C0C0C0Cu); }
static __device__ __forceinline__ int apply_sgn(uint32_t g, uint32_t nib) { const uint32_t t = sgn_t(nib); return (int) ((g ^ sgn_m(t)) + t); }
// vecdotq unpack_ksigns: 7 stored bits + parity as the 8th
static __device__ __forceinline__ uint32_t ksigns8(uint32_t s7) { return s7 | ((__builtin_popcount(s7) & 1u) << 7); }

// y: the block's q8_1 sub-blocks as ints (9 per sub-block: ds, 8 x qs)
#define YQ(ib, i) yq[(ib) * 9 + 1 + (i)]
#define YD(ib) h2f_bits((uint32_t) yq[(ib) * 9] & 0xFFFFu)

template <ggml_type T> struct Fast { static constexpr bool ok = false; };

// ---- IQ3_XXS: d@0, qs[64]@2, aux32[8]@66 (7-bit signs x4 + 4-bit scale)
template <> struct Fast<GGML_TYPE_IQ3_XXS> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 256;
    static __device__ void init(uint32_t * lds) { for (int i = threadIdx.x; i < 256; i += blockDim.x) lds[i] = iq3xxs_grid[i]; }
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t * lds) {
        const float dw = h2f_bits(rd16(BO));
        float s = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t aux = rd32(BO + 66 + 4 * ib);
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = lds[rd8(BO + 2 + 8 * ib + 2 * l)], g2 = lds[rd8(BO + 2 + 8 * ib + 2 * l + 1)];
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * l, 7));
                sumi = __builtin_amdgcn_sdot4(apply_sgn(g1, s8 & 15), YQ(ib, 2 * l), sumi, false);
                sumi = __builtin_amdgcn_sdot4(apply_sgn(g2, s8 >> 4), YQ(ib, 2 * l + 1), sumi, false);
            }
            const int ls = aux >> 28;
            sumi = (ls * sumi + sumi / 2) / 2;
            s += dw * YD(ib) * sumi;
        }
        return s;
    }
};

// ---- IQ3_S: d@0, qs[64]@2, qh[8]@66, signs[32]@74, scales[4]@106
template <> struct Fast<GGML_TYPE_IQ3_S> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 512;
    static __device__ void init(uint32_t * lds) { for (int i = threadIdx.x; i < 512; i += blockDim.x) lds[i] = iq3s_grid[i]; }
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t * lds) {
        const float dw = h2f_bits(rd16(BO));
        float s = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qh = rd8(BO + 66 + ib);
            const uint32_t sg = rd32(BO + 74 + 4 * ib);
            const uint32_t qa = rd32(BO + 2 + 8 * ib), qb = rd32(BO + 2 + 8 * ib + 4);
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qq = l < 2 ? qa : qb;
                const uint32_t i1 = ((qq >> (16 * (l & 1))) & 0xFF) | ((qh << (8 - 2 * l)) & 0x100);
                const uint32_t i2 = ((qq >> (16 * (l & 1) + 8)) & 0xFF) | ((qh << (7 - 2 * l)) & 0x100);
                const uint32_t sp = (sg >> (8 * l)) & 0xFF;
                sumi = __builtin_amdgcn_sdot4(apply_sgn(lds[i1], sp & 15), YQ(ib, 2 * l), sumi, false);
                sumi = __builtin_amdgcn_sdot4(apply_sgn(lds[i2], sp >> 4), YQ(ib, 2 * l + 1), sumi, false);
            }
            sumi *= 1 + 2 * ((rd8(BO + 106 + ib / 2) >> (4 * (ib & 1))) & 0x0F);
            s += dw * YD(ib) * sumi;
        }
        return s;
    }
};

// ---- IQ2_S: d@0, qs[32]@2 (grid low bytes), signs[32]@34, qh[8]@66, scales[8]@74
template <> struct Fast<GGML_TYPE_IQ2_S> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 2048;
    static __device__ void init(uint32_t * lds) { const uint32_t * g = (const uint32_t *) iq2s_grid; for (int i = threadIdx.x; i < 2048; i += blockDim.x) lds[i] = g[i]; }
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t * lds) {
        const float dw = h2f_bits(rd16(BO));
        float s = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qs = rd32(BO + 2 + 4 * ib), sg = rd32(BO + 34 + 4 * ib);
            const uint32_t qh = rd8(BO + 66 + ib), sc = rd8(BO + 74 + ib);
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t gi = ((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
                const uint32_t sp = (sg >> (8 * l)) & 0xFF;
                int & acc = l < 2 ? s0 : s1;
                acc = __builtin_amdgcn_sdot4(apply_sgn(lds[2 * gi], sp & 15), YQ(ib, 2 * l), acc, false);
                acc = __builtin_amdgcn_sdot4(apply_sgn(lds[2 * gi + 1], sp >> 4), YQ(ib, 2 * l + 1), acc, false);
            }
            const int ls0 = sc & 0x0F, ls1 = sc >> 4;
            const int sumi = (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
            s += dw * YD(ib) * sumi;
        }
        return s;
    }
};

// ---- IQ2_XXS: d@0, then per sub-block 8 bytes @2+8ib: 4 grid indices + aux32 (7-bit signs x4, scale in the top 4 bits)
template <> struct Fast<GGML_TYPE_IQ2_XXS> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 512;
    static __device__ void init(uint32_t * lds) { const uint32_t * g = (const uint32_t *) iq2xxs_grid; for (int i = threadIdx.x; i < 512; i += blockDim.x) lds[i] = g[i]; }
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t * lds) {
        const float dw = h2f_bits(rd16(BO));
        float s = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t q2 = rd32(BO + 2 + 8 * ib), aux = rd32(BO + 2 + 8 * ib + 4);
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t gi = (q2 >> (8 * k)) & 0xFF;
                const uint32_t s8 = ksigns8(__builtin_amdgcn_ubfe(aux, 7 * k, 7));
                sumi = __builtin_amdgcn_sdot4(apply_sgn(lds[2 * gi], s8 & 15), YQ(ib, 2 * k), sumi, false);
                sumi = __builtin_amdgcn_sdot4(apply_sgn(lds[2 * gi + 1], s8 >> 4), YQ(ib, 2 * k + 1), sumi, false);
            }
            const int ls = aux >> 27 | 1;
            sumi = sumi * ls / 8;
            s += dw * YD(ib) * sumi;
        }
        return s;
    }
};

// ---- IQ2_XS: d@0, qs[32] uint16 @2 (9-bit grid index + 7-bit signs), scales[8]@66
template <> struct Fast<GGML_TYPE_IQ2_XS> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 1024;
    static __device__ void init(uint32_t * lds) { const uint32_t * g = (const uint32_t *) iq2xs_grid; for (int i = threadIdx.x; i < 1024; i += blockDim.x) lds[i] = g[i]; }
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t * lds) {
        const float dw = h2f_bits(rd16(BO));
        float s = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qa = rd32(BO + 2 + 8 * ib), qb = rd32(BO + 2 + 8 * ib + 4);
            const uint32_t sc = rd8(BO + 66 + ib);
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t q = ((l < 2 ? qa : qb) >> (16 * (l & 1))) & 0xFFFF;
                const uint32_t gi = q & 0x1FF;
                const uint32_t s8 = ksigns8(q >> 9);
                int & acc = l < 2 ? s0 : s1;
                acc = __builtin_amdgcn_sdot4(apply_sgn(lds[2 * gi], s8 & 15), YQ(ib, 2 * l), acc, false);
                acc = __builtin_amdgcn_sdot4(apply_sgn(lds[2 * gi + 1], s8 >> 4), YQ(ib, 2 * l + 1), acc, false);
            }
            const int ls0 = sc & 0x0F, ls1 = sc >> 4;
            const int sumi = (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
            s += dw * YD(ib) * sumi;
        }
        return s;
    }
};

// 16-entry signed byte table lookup of the 4 nibbles in the bytes of n (n & 0x0F0F0F0F); tab = 4 words of the table
static __device__ __forceinline__ int tab16(uint32_t n, const uint32_t (&tab)[4]) {
    const uint32_t lo = __builtin_amdgcn_perm(tab[1], tab[0], n & 0x07070707u);
    const uint32_t hi = __builtin_amdgcn_perm(tab[3], tab[2], n & 0x07070707u);
    const uint32_t m = __builtin_amdgcn_perm(0u, 0u, ((n >> 3) & 0x01010101u) | 0x0C0C0C0Cu);
    return (int) ((hi & m) | (lo & ~m));
}

// ---- IQ4_XS: d@0, scales_h@2 (u16), scales_l[4]@4, qs[128]@8
template <> struct Fast<GGML_TYPE_IQ4_XS> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 0;
    static __device__ void init(uint32_t *) {}
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t *) {
        const uint32_t t[4] = {0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u};   // kvalues_iq4nl
        const float dw = h2f_bits(rd16(BO));
        const uint32_t sh = rd16(BO + 2);
        float s = 0.0f;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t q = rd32(BO + 8 + 16 * ib + 4 * j);
                sumi = __builtin_amdgcn_sdot4(tab16(q & 0x0F0F0F0Fu, t), YQ(ib, j), sumi, false);
                sumi = __builtin_amdgcn_sdot4(tab16((q >> 4) & 0x0F0F0F0Fu, t), YQ(ib, j + 4), sumi, false);
            }
            const int ls = ((rd8(BO + 4 + ib / 2) >> (4 * (ib & 1))) & 0x0F) | (((sh >> (2 * ib)) & 0x03) << 4);
            sumi *= ls - 32;
            s += dw * YD(ib) * sumi;
        }
        return s;
    }
};

// ---- IQ4_NL (32-weight blocks, g = 2): d@0, qs[16]@2; one "block" call = one 32-sub-block
template <> struct Fast<GGML_TYPE_IQ4_NL> {
    static constexpr bool ok = true;
    static constexpr int lds_words = 0;
    static __device__ void init(uint32_t *) {}
    template <int BO> static __device__ __forceinline__ float block(const uint32_t * w, const CAS int * yq, const uint32_t *) {
        const uint32_t t[4] = {0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u};   // kvalues_iq4nl
        // generic: 2 vec_dot calls (iqs 0, 2), each 2 qs ints; summed in float
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const uint32_t q = rd32(BO + 2 + 4 * (2 * h + l));
                sumi = __builtin_amdgcn_sdot4(tab16(q & 0x0F0F0F0Fu, t), YQ(0, 2 * h + l), sumi, false);
                sumi = __builtin_amdgcn_sdot4(tab16((q >> 4) & 0x0F0F0F0Fu, t), YQ(0, 2 * h + l + 4), sumi, false);
            }
            s += h2f_bits(rd16(BO)) * YD(0) * sumi;
        }
        return s;
    }
};

// load the words [LO, HI) of a full superblock (every quad that holds one of them; tail dwords one by one)
template <int W, int LO, int HI>
static __device__ __forceinline__ void load_words(const uint8_t * sb, int lane, uint32_t (&wv)[W]) {
    constexpr int Q = W / 4;
#pragma unroll
    for (int q = LO / 4; q <= (HI - 1) / 4 && q < Q; ++q) {
        const u32x4 v = __builtin_nontemporal_load((const GAS u32x4 *) (sb + q * 1024) + lane);
        wv[4 * q + 0] = v.x; wv[4 * q + 1] = v.y; wv[4 * q + 2] = v.z; wv[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int w = 4 * Q > LO ? 4 * Q : LO; w < HI; ++w) wv[w] = __builtin_nontemporal_load((const GAS uint32_t *) (sb + Q * 1024 + (w - 4 * Q) * 256) + lane);
}

// one ggml block at a time: only its words are live (a whole g = 2 superblock in registers costs occupancy)
template <ggml_type T, int NT, int B, int G, int BS, int BPQ, int W>
static __device__ __forceinline__ void fast_blocks(const uint8_t * sb, int lane, const CAS int * y0, int64_t ystride, int64_t yoff,
                                                   float (&acc)[NT], const uint32_t * lds) {
    if constexpr (B < G) {
        uint32_t wv[W];
        load_words<W, B * BS / 4, ((B + 1) * BS + 3) / 4>(sb, lane, wv);
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] += Fast<T>::template block<B * BS>(wv, y0 + (t * ystride + yoff + B * BPQ) * 9, lds);
        fast_blocks<T, NT, B + 1, G, BS, BPQ, W>(sb, lane, y0, ystride, yoff, acc, lds);
    }
}

template <ggml_type T, int B, int G, int BS, int BPQ>
static __device__ __forceinline__ void fast_blocks_tail(const uint32_t * wv, const CAS int * yb, float & acc, const uint32_t * lds, int rem) {
    if constexpr (B < G - 1) {
        if (B < rem) acc += Fast<T>::template block<B * BS>(wv, yb + B * BPQ * 9, lds);
        fast_blocks_tail<T, B + 1, G, BS, BPQ>(wv, yb, acc, lds, rem);
    }
}

template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, int64_t ystride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1;
    extern __shared__ float red[];
    __shared__ uint32_t lds[Fast<T>::lds_words > 0 ? Fast<T>::lds_words : 1];
    Fast<T>::init(lds);
    __syncthreads();
    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int wg = blockIdx.y * S + wave, SG = S * gridDim.y;   // split-K over blockIdx.y too (partials)
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    const CAS int * y0 = (const CAS int *) y;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int j = wg; j < nsb_full; j += SG)
        fast_blocks<T, NT, 0, G, BS, BPQ, W>(base + (size_t) j * W * 256, lane, y0, ystride, (int64_t) j * G * BPQ, acc, lds);
    if (rem && wg == nsb_full % SG) {
        const int j = nsb_full;
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
#pragma unroll
        for (int t = 0; t < NT; ++t) fast_blocks_tail<T, 0, G, BS, BPQ>(wv, y0 + (t * ystride + (int64_t) j * G * BPQ) * 9, acc[t], lds, rem);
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
            if (row < N) out[blockIdx.y * pstride + t * ostride + row] = s;
        }
    }
}

