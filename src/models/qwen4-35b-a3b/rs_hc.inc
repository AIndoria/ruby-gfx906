// rs_hc: the one-column hc mixer (k_q4_hcf<3>, qwen4_dec.inc) with its weight stream kept in flight. G9_RS_HC (default 1;
// 0: k_q4_hcf exactly as in v2). Every value is k_q4_hcf's: the same operations in the same order per output element.
//
// Why k_q4_hcf sits at ~300 GB/s: on gfx906 every s_barrier (__syncthreads) and every agent fence first waits for all of
// the wave's outstanding loads (s_waitcnt vmcnt(0): the target has no barrier back-off), and vmcnt counts in issue order.
// k_q4_hcf issues the up weights first, so the norm, block_sum, the down dot and the grid barrier all wait for the
// whole 5 MB: load, then a serial chain of norm, dot, barrier, up.
//
// k_rshc_f, same grid (n_rg 12 blocks, all resident, 256 threads), wave roles fixed per wave (readfirstlane: uniform):
//   - loads in the order they are needed: the norm inputs and the up half's column values, the down weights, then the
//     up weights; inside the down half the waves sync through an LDS counter (lgkmcnt only), never s_barrier, so the
//     norm and the down dot wait only for their own loads while the up weights stream;
//   - wave 0 holds no up weights: it writes the partials, does the agent fence and the grid barrier (its fence and spin
//     wait for nothing but its own stores) while waves 1 .. 3 still receive up weights; wave 1 computes the gates of
//     streams 1 and 0 (stream 0's weights are issued right after its down dot), waves 2 and 3 their own stream;
//   - blocks without an up part (blockIdx >= E / 64) arrive at the grid barrier and leave without waiting.
// Every spin has a deadline (wall clock, 30 s) and counts a miss in err; the host aborts on a non-zero err.

__device__ unsigned long long g9_rshc_arrive[64];   // indexed by gridDim.x (at most 60); never reset, as k_q4_hcf's

static __device__ __forceinline__ void rshc_arrive(unsigned * cnt) {
    __asm__ volatile("" ::: "memory");
    if ((threadIdx.x & 63) == 0) __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    __asm__ volatile("" ::: "memory");
}
// wait until the LDS counter reaches target (the block's waves only; LDS operations of a wave execute in order)
static __device__ __forceinline__ void rshc_wait(unsigned * cnt, unsigned target, int * err, unsigned long long lim) {
    __asm__ volatile("" ::: "memory");
    const unsigned long long t0 = wall_clock64();
    while (__builtin_amdgcn_readfirstlane(__hip_atomic_load(cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP)) < target) {
        __builtin_amdgcn_s_sleep(1);
        if (wall_clock64() - t0 > lim) { if ((threadIdx.x & 63) == 0) atomicAdd(err, 1); break; }
    }
    __asm__ volatile("" ::: "memory");
}

struct RsHcLds {
    unsigned sb, gd;                   // down-half sync counter; grid barrier passed (wave 0 -> the others)
    float sh[4];
    block_q8_1 yq[Q4_E / 32];
    float red[4][64];
    block_q8_1 yl[Q4_RK / 32];
    float gs[Q4_HC][64];
};

// ROLE 0: wave 0 (no up weights; partials, grid barrier, final mix); 1: wave 1 (gates of streams 1 and 0); 2: waves 2, 3
template <bool UP, int ROLE>
static __device__ __forceinline__ void rshc_f_body(RsHcLds & L, const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const uint8_t * __restrict__ Wu, size_t rgu_bytes, int n_rg, float * __restrict__ R, const float * __restrict__ bo,
        const float * __restrict__ inj, float * __restrict__ inj_new, const float * __restrict__ w, float * __restrict__ part, int64_t ps,
        int NL, float * __restrict__ scb, float eps, float * __restrict__ xo, block_q8_1 * __restrict__ qo, int * err, unsigned long long lim,
        int wave) {
    constexpr int m = 3, ks = 4 * m;
    constexpr int NSB = Q4_E / 64, NI = (NSB + 4 * m - 1) / (4 * m);
    constexpr int NS = ROLE == 0 ? 0 : ROLE == 1 ? 2 : 1;   // up streams of this wave (role 1: [0] = stream 1, [1] = stream 0)
    const int tid = threadIdx.x, lane = tid % 64;
    const int bx = blockIdx.x % n_rg, by = blockIdx.x / n_rg;
    const int s = by / m, p = by % m;
    const int c = blockIdx.x * 64 + lane;   // up column (UP blocks)
    // ---- 1. small loads first: the norm inputs (k_q4_hcdown's), then the up half's column values (k_q4_hcup's)
    const float * xr = R + (int64_t) s * Q4_E, * wr = w + (int64_t) s * Q4_E;
    const float4 * x4 = (const float4 *) xr + 2 * tid, * w4 = (const float4 *) wr + 2 * tid;
    const float4 xa = x4[0], xb = x4[1], wa = w4[0], wb = w4[1];
    float4 ba = make_float4(0.0f, 0.0f, 0.0f, 0.0f), bb = ba;
    float wi = 0.0f;
    if (bo) {
        const float4 * b4 = (const float4 *) bo + 2 * tid;
        ba = b4[0]; bb = b4[1];
        wi = 2.0f * (1.0f / (1.0f + expf(-inj[s])));
    }
    float ux[NS > 0 ? NS : 1], ub[NS > 0 ? NS : 1], uw[NS > 0 ? NS : 1], ui[NS > 0 ? NS : 1];
    if (UP) {
#pragma unroll
        for (int u = 0; u < NS; ++u) {
            const int su = ROLE == 1 ? 1 - u : wave;
            ux[u] = R[(int64_t) su * Q4_E + c];
            uw[u] = w[(int64_t) su * Q4_E + c];
            ub[u] = 0.0f; ui[u] = 0.0f;
            if (bo) { ub[u] = bo[c]; ui[u] = inj[su]; }
        }
    }
    // ---- 2. the down weights (k_q4_hcdown<3>'s superblocks of this wave)
    uint32_t wv[NI][17];
    {
        const uint8_t * base = Wd + (size_t) bx * rg_bytes;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int js = p * 4 + wave + i * 4 * m;
            if (js < NSB) q8v4_load(base + (size_t) (s * NSB + js) * 17 * 256, lane, wv[i]);
        }
    }
    // ---- 3. the up weights of this wave's own stream (role 1: stream 1; stream 0 follows its down dot)
    uint32_t wu[NS > 0 ? NS : 1][Q4_RK / 64][17];
    if (UP && NS > 0) {
        const int su = ROLE == 1 ? 1 : wave;
        const uint8_t * base = Wu + (size_t) (su * (Q4_E / 64) + blockIdx.x) * rgu_bytes;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(base + (size_t) j * 17 * 256, lane, wu[0][j]);
    }
    // ---- 4. norm (k_q4_hcdown's per-thread code; block_sum<256>'s order: wave butterfly, then 0 + w0 + w1 + w2 + w3)
    float v[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    const float wv8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    if (bo) {
        const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
    }
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 64);
    if (lane == 0) L.sh[wave] = ss;
    rshc_arrive(&L.sb);
    rshc_wait(&L.sb, 4, err, lim);
    ss = 0.0f;
    for (int i = 0; i < 4; ++i) ss += L.sh[i];
    const float sc = rsqrtf(ss / Q4_E + eps);
    if (ROLE == 0 && bx == 0 && p == 0 && tid == 0) scb[s] = sc;
    {
        float y[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = sc * v[k] * wv8[k];
        q8_1_store8(y, L.yq, tid);
    }
    rshc_arrive(&L.sb);
    rshc_wait(&L.sb, 8, err, lim);
    // ---- 5. down dot, the wave sums in k_q4_hcdown's order
    {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int js = p * 4 + wave + i * 4 * m;
            if (js < NSB) q8v4_dot(wv[i], (const int *) (L.yq + 2 * js), acc);
        }
        L.red[wave][lane] = acc;
    }
    rshc_arrive(&L.sb);
    if (ROLE != 0) {
        if (!UP) return;
        if (ROLE == 1) {   // stream 0's up weights, in flight during the grid barrier
            const uint8_t * base = Wu + (size_t) (0 * (Q4_E / 64) + blockIdx.x) * rgu_bytes;
#pragma unroll
            for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(base + (size_t) j * 17 * 256, lane, wu[NS > 1 ? 1 : 0][j]);
        }
        rshc_wait(&L.gd, 1, err, lim);
    } else {
        rshc_wait(&L.sb, 12, err, lim);
        {
            const float a = ((L.red[0][lane] + L.red[1][lane]) + L.red[2][lane]) + L.red[3][lane];
            const int row = bx * 64 + lane;
            if (row < NL) part[by * ps + row] = a;
        }
        // ---- grid barrier (k_q4_hcf's counting: each launch waits for the next multiple of its grid)
        __threadfence();
        if (!UP) {
            if (lane == 0) atomicAdd(&g9_rshc_arrive[gridDim.x], 1ull);
            return;
        }
        if (lane == 0) {
            const unsigned long long a = atomicAdd(&g9_rshc_arrive[gridDim.x], 1ull), G = gridDim.x, target = (a / G + 1) * G;
            const unsigned long long t0 = wall_clock64();
            while (__hip_atomic_load(&g9_rshc_arrive[gridDim.x], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
                __builtin_amdgcn_s_sleep(1);
                if (wall_clock64() - t0 > lim) { atomicAdd(err, 1); break; }
            }
        }
        __builtin_amdgcn_buffer_wbinvl1();   // the partials and scb were written by other CUs
        __asm__ volatile("" ::: "memory");
        if (lane == 0) __hip_atomic_store(&L.gd, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    if (!UP) return;
    // (the cross-CU reads below are agent-scope atomic loads: no L1; wave 0 invalidated the CU's L1 above as k_q4_hcf does)
    // ---- 6. k_q4_hcup<12>'s block blockIdx.x, t = 0 (lo, silu, q8_1; gates; mix), every wave
    {
        const float * b = part;
        float pv[ks];
#pragma unroll
        for (int q = 0; q < ks; ++q) pv[q] = __hip_atomic_load(b + q * ps + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < ks; ++q) a += pv[q];
        const float vv = a * (1.0f / (float) Q4_HC);
        q8_1_store_f(vv / (1.0f + expf(-vv)), L.yl, tid);
        if (inj_new && blockIdx.x == 0 && tid < Q4_HC) {
            float ci = 0.0f;
#pragma unroll
            for (int q = 0; q < ks; ++q) ci += __hip_atomic_load(b + q * ps + Q4_RK + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            inj_new[tid] = ci * (1.0f / (float) Q4_HC);
        }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < NS; ++u) {
        const int su = ROLE == 1 ? 1 - u : wave;
        float g = 0.0f;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_dot(wu[u][j], (const int *) (L.yl + 2 * j), g);
        float x = ux[u];
        if (bo) {
            const float wis = 2.0f * (1.0f / (1.0f + expf(-ui[u])));
            x += ub[u] * wis;
            R[(int64_t) su * Q4_E + c] = x;
        }
        const float xn = __hip_atomic_load(scb + su, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) * x * uw[u];
        L.gs[su][lane] = xn * (1.0f / (1.0f + expf(-g)));
    }
    __syncthreads();
    if (ROLE == 0) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += L.gs[k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[c] = a;
        q8_1_store_f(a, qo, c);
    }
}

__global__ void __launch_bounds__(256) k_rshc_f(const uint8_t * __restrict__ Wd, size_t rg_bytes, const uint8_t * __restrict__ Wu,
        size_t rgu_bytes, int n_rg, float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        float * __restrict__ inj_new, const float * __restrict__ w, float * __restrict__ part, int64_t ps, int NL,
        float * __restrict__ scb, float eps, float * __restrict__ xo, block_q8_1 * __restrict__ qo, int * err, unsigned long long lim) {
    __shared__ RsHcLds L;
    if (threadIdx.x == 0) { L.sb = 0u; L.gd = 0u; }
    __syncthreads();   // before any load is issued: costs no wait
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
#define RSHC_B(U_, R_) rshc_f_body<U_, R_>(L, Wd, rg_bytes, Wu, rgu_bytes, n_rg, R, bo, inj, inj_new, w, part, ps, NL, scb, eps, xo, qo, err, lim, wave)
    if (blockIdx.x < Q4_E / 64) {
        if (wave == 0) RSHC_B(true, 0); else if (wave == 1) RSHC_B(true, 1); else RSHC_B(true, 2);
    } else {
        if (wave == 0) RSHC_B(false, 0); else if (wave == 1) RSHC_B(false, 1); else RSHC_B(false, 2);
    }
#undef RSHC_B
}

// ---------------------------------------------------------------- host
static bool rs_hc_on() { static const bool on = !getenv("G9_RS_HC") || atoi(getenv("G9_RS_HC")) != 0; return on; }

// k_rshc_f in place of k_q4_hcf<3> (same arguments, same conditions at the call); false: G9_RS_HC=0, the caller runs k_q4_hcf
static bool rs_hc_f(const uint8_t * Wd, size_t rg_bytes, const uint8_t * Wu, size_t rgu_bytes, int n_rg, float * R, const float * bo,
        const float * inj, float * inj_new, const float * w, float * part, int64_t ps, int NL, float * scb, float eps, float * xo,
        block_q8_1 * qo, hipStream_t st) {
    if (!rs_hc_on()) return false;
    static std::mutex mu;
    static int * herr = nullptr;
    static int * derr[64] = {};
    static unsigned long long lim[64] = {};
    int dev = 0;
    G9_CK(hipGetDevice(&dev));
    if (dev < 0 || dev >= 64) return false;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (!herr) {
            G9_CK(hipHostMalloc((void **) &herr, 64, hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped));
            *(volatile int *) herr = 0;
        }
        if (!derr[dev]) {
            G9_CK(hipHostGetDevicePointer((void **) &derr[dev], herr, 0));
            int khz = 0;
            G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev));
            lim[dev] = (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * 30ull;   // 30 s
        }
    }
    if (*(volatile int *) herr) {
        fprintf(stderr, "g9: hc mixer (G9_RS_HC): a barrier waited 30 s (%d misses): not all 60 blocks resident? G9_RS_HC=0 runs k_q4_hcf\n",
                *(volatile int *) herr);
        abort();
    }
    k_rshc_f<<<dim3((unsigned) n_rg * 12), 256, 0, st>>>(Wd, rg_bytes, Wu, rgu_bytes, n_rg, R, bo, inj, inj_new, w, part, ps, NL, scb, eps,
                                                         xo, qo, derr[dev], lim[dev]);
    return true;
}
