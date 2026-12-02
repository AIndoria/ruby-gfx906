// MoE prefill MMQ (Inkling expert matrices). Included by mv.hip after mv_fast.inc (uses its helpers).
//
// One item = (expert e, first row r0, rows nr <= NC) of the rows gathered by expert (inkling.hip). One wave a block,
// one lane a weight row (a v4 64-row group, blockIdx.x), so a lane's weights are its own registers as in the matvecs.
// Per superblock (64 weights for NVFP4 and Q8_0) the lane loads its row's words once, decodes them once to 16 int8
// dwords + the block scales, then dots them against all nr columns; the columns' q8_1 activations go through scalar
// loads (uniform addresses: SGPR operands of v_dot4, shared by the 64 lanes, no LDS). The next superblock's words are
// loaded while this one is computed. The weight tile is reused NC times (the items kernel: 8 times, and it decodes the
// weights once a column unless the compiler merges the decodes), there is no split-K and no reduction.
//
// Arithmetic: integer sums of 16 (NVFP4, one ue4m3 scale each) or 32 (Q8_0) weights, then float scaling; the K order
// is sequential (the matvecs split K over the waves of a block), so the results differ from the matvec path by
// rounding only (KLD gate, not bit-identity).
//   NVFP4, a q8_1 block ib (32 weights, halves a / b): acc += (dw_a * float(sum_a) + dw_b * float(sum_b)) * dy
//   Q8_0,  a q8_1 block ib (one Q8_0 block):            acc += (dw * dy) * float(sum)

#ifndef G9_MMQ_WPE
#define G9_MMQ_WPE 2   // waves per SIMD the MMQ kernels are built for (2: <= 128 VGPRs; 3 (<= 84) may fit NC <= 32: try it)
#endif

// plain (temporal) loads: unlike the matvecs, an expert's next item reads the same weights again, so let L2 keep them
template <int W>
static __device__ __forceinline__ void mmq_load(const uint8_t * sb, int lane, uint32_t (&wv)[W]) {
    constexpr int Q = W / 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const u32x4 v = ((const GAS u32x4 *) (sb + q * 1024))[lane];
        wv[4 * q + 0] = v.x; wv[4 * q + 1] = v.y; wv[4 * q + 2] = v.z; wv[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int w = 4 * Q; w < W; ++w) wv[w] = ((const GAS uint32_t *) (sb + Q * 1024 + (w - 4 * Q) * 256))[lane];
}

// a column's q8_1 block ib of the superblock: yq[ib * 9] = ds (half2: d, d * sum), yq[ib * 9 + 1 + i] = qs ints
#define MQ(ib, i) yq[(ib) * 9 + 1 + (i)]
#define MD(ib) h2f_bits((uint32_t) yq[(ib) * 9] & 0xFFFFu)

template <ggml_type T> struct Mmq { static constexpr bool ok = false; };

// ---- NVFP4 (g = 1, W = 9): d[4] ue4m3 @0 (one a 16 weights), qs[32] @4. Sub-block is (16 weights): bytes 4 + 8 is ..
// + 7, low nibbles weights 0..7, high nibbles 8..15 (Fast<NVFP4>::block). q[8 ib + i] pairs with the q8_1 int MQ(ib, i).
template <> struct Mmq<GGML_TYPE_NVFP4> {
    static constexpr bool ok = true;
    static constexpr int NS = 4;
    static __device__ __forceinline__ void decode(const uint32_t * w, int (&q)[16], float (&d)[NS]) {
        const uint32_t t[4] = {0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu};   // kvalues_fp4 (as Fast<NVFP4>)
#pragma unroll
        for (int is = 0; is < 4; ++is) {
            const uint32_t q0 = w[1 + 2 * is], q1 = w[2 + 2 * is];
            q[4 * is + 0] = tab16(q0 & 0x0F0F0F0Fu, t);          // weights 0..3   <-> MQ(ib, i8 + 0)
            q[4 * is + 1] = tab16(q1 & 0x0F0F0F0Fu, t);          // weights 4..7   <-> MQ(ib, i8 + 1)
            q[4 * is + 2] = tab16((q0 >> 4) & 0x0F0F0F0Fu, t);   // weights 8..11  <-> MQ(ib, i8 + 2)
            q[4 * is + 3] = tab16((q1 >> 4) & 0x0F0F0F0Fu, t);   // weights 12..15 <-> MQ(ib, i8 + 3)
            d[is] = ggml_cuda_ue4m3_to_fp32((uint8_t) (w[0] >> (8 * is)));   // ggml's conversion (the Fast LDS table's)
        }
    }
    static __device__ __forceinline__ void dot(const int (&q)[16], const float (&d)[NS], const CAS int * yq, float & acc) {
#pragma unroll
        for (int ib = 0; ib < 2; ++ib) {
            int sa = 0, sb = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) sa = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), sa, false);
#pragma unroll
            for (int i = 4; i < 8; ++i) sb = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), sb, false);
            const float c = fmaf(d[2 * ib + 1], (float) sb, d[2 * ib] * (float) sa);
            acc = fmaf(c, MD(ib), acc);
        }
    }
};

// ---- Q8_0 (g = 2, W = 17): block 0 d @0, qs @2..33 (unaligned: alignbyte); block 1 d @34, qs @36..67 (aligned)
template <> struct Mmq<GGML_TYPE_Q8_0> {
    static constexpr bool ok = true;
    static constexpr int NS = 2;
    static __device__ __forceinline__ void decode(const uint32_t * w, int (&q)[16], float (&d)[NS]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { q[i] = (int) rd32_(w, 2 + 4 * i); q[8 + i] = (int) w[9 + i]; }
        d[0] = h2f_bits(w[0] & 0xFFFFu);
        d[1] = h2f_bits(w[8] >> 16);
    }
    static __device__ __forceinline__ void dot(const int (&q)[16], const float (&d)[NS], const CAS int * yq, float & acc) {
#pragma unroll
        for (int ib = 0; ib < 2; ++ib) {
            int s = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) s = __builtin_amdgcn_sdot4(q[8 * ib + i], MQ(ib, i), s, false);
            acc = fmaf(d[ib] * MD(ib), (float) s, acc);
        }
    }
};
#undef MQ
#undef MD

// items[blockIdx.y] = (e | nr << 16, r0); out row r0 + t (os floats apart), weight row blockIdx.x * 64 + lane
template <ggml_type T, int NC>
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(G9_MMQ_WPE))) k_mmq_items(const uint8_t * __restrict__ W0,
        size_t mat_bytes, const int2 * __restrict__ items, const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os,
        int N, int nsb, size_t rg_bytes) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1, SBQ = G * BPQ;
    static_assert(SBQ == 2 && W * 4 == G * BS, "MMQ: a superblock is 64 weights, whole words");
    const int2 it = items[blockIdx.y];
    const int e = it.x & 0xFFFF, nr = it.x >> 16, r0 = it.y;
    if (nr == 0) return;   // a (0, 0) filler item: item lists built on the device, launched with an upper-bound count
    const int lane = threadIdx.x;
    const uint8_t * base = W0 + (size_t) e * mat_bytes + (size_t) blockIdx.x * rg_bytes;
    const CAS int * y0 = (const CAS int *) (y + (int64_t) r0 * ys);
    const int64_t yc = ys * 9;   // ints between columns
    float acc[NC];
#pragma unroll
    for (int t = 0; t < NC; ++t) acc[t] = 0.0f;
    uint32_t wa[W], wb[W];
    mmq_load<W>(base, lane, wa);
    for (int j = 0; j < nsb; ++j) {
        if (j + 1 < nsb) mmq_load<W>(base + (size_t) (j + 1) * W * 256, lane, wb);
        int q[16];
        float d[Mmq<T>::NS];
        Mmq<T>::decode(wa, q, d);
        const CAS int * yj = y0 + (int64_t) j * SBQ * 9;
#pragma unroll
        for (int c = 0; c < NC / 8; ++c)
            if (c * 8 < nr)   // uniform: nr is a multiple of 8 (rows padded by expert)
#pragma unroll
                for (int t = 0; t < 8; ++t) Mmq<T>::dot(q, d, yj + (int64_t) (c * 8 + t) * yc, acc[c * 8 + t]);
#pragma unroll
        for (int w = 0; w < W; ++w) wa[w] = wb[w];
    }
    const int row = blockIdx.x * 64 + lane;
    if (row >= N) return;
    float * o = out + (int64_t) r0 * os + row;
#pragma unroll
    for (int c = 0; c < NC / 8; ++c)
        if (c * 8 < nr)
#pragma unroll
            for (int t = 0; t < 8; ++t) o[(int64_t) (c * 8 + t) * os] = acc[c * 8 + t];
}
