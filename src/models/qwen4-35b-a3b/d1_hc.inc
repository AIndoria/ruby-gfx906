// d1_hc: the one-card hc mixer of NT draft columns (k_hcfn<NT>) with its up half in blocks of its own. G9_D1_HC (default 1;
// 0: k_hcfn exactly as before; 2: also the one-column inject mixers, see d1_hc_mode). Every value is k_hcfn's: the same
// operations in the same order per output element.
//
// k_hcfn<NT> runs 60 blocks of 256 threads, one a CU; blocks 0 .. 31 also do the up half. They issue the up weights only
// after the down dot, and on gfx906 every s_barrier / agent fence first waits for all of the wave's loads (s_waitcnt
// vmcnt(0), in issue order), so barrier 2 waits for the whole 2.2 MB up stream after the down half: the up stream and the
// down half run one after the other.
//
// k_d1hc_fn<NT>: 92 blocks, two a CU (105 .. 119 VGPRs, no spills; k_hcfn was 121 .. 128 and could already hold two, but
// launched one). Blocks 0 .. 31 are the up blocks (k_hcfn's up part of block b: wave s = stream s): they issue their up
// weights at launch and wait at barrier 3. Blocks 32 .. 91 are k_hcfn's 60 blocks without the up part (norm | barrier 1 |
// down, split-K 12 | barrier 2 | lo), so their barriers wait only for the down weights. The up stream thus runs beside the
// norm and the whole down half, and the up blocks' weights are in registers when barrier 3 opens.
// Grid barriers: 64-bit counters never reset, a fixed number of arrivals a launch (each waits for the next multiple, as
// k_hcfn). Barrier 1 counts all 92 (the up blocks arrive at their start, without waiting), barrier 2 the 60 down blocks,
// barrier 3 all 92 (the down blocks arrive after lo and leave). Needs all 92 resident: two blocks a CU (VGPRs <= 128,
// LDS <= 25.6 KB a block) and no other stream on the card, as k_hcfn.

__device__ unsigned long long g9_d1hcn_arrive[3];   // k_d1hc_fn's three barriers

static __device__ __forceinline__ void d1hc_spin(unsigned long long * cnt, unsigned long long target) {
    while (__hip_atomic_load(cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(1);
}
// arrive (one per block) and wait for the launch's G arrivals; k_hcfn's hcfn_bar with G given
static __device__ __forceinline__ void d1hc_bar(unsigned long long * cnt, unsigned long long G) {
    __threadfence(); __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned long long a = atomicAdd(cnt, 1ull), target = (a / G + 1) * G;
        d1hc_spin(cnt, target);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
}

// ---------------------------------------------------------------- NT = 1 .. 8 columns (k_hcfn<NT>'s values)
// grid 32 + 60: block b < 32 is k_hcfn's up part of block b; block 32 + mb is k_hcfn's block mb without its up part (norm |
// barrier 1 | down, split-K 12 | barrier 2 | lo), all 60 of them. Barrier 1 counts every block (the up blocks arrive at
// their start), barrier 2 the 60 down blocks, barrier 3 every block (the down blocks after their lo step; the up blocks
// wait there before they read R, the lo outputs and scb).
template <int NT> __global__ void __launch_bounds__(256, 2) k_d1hc_fn(const uint8_t * __restrict__ Wd, size_t rg_bytes,
        const uint8_t * __restrict__ Wu, size_t rgu_bytes, float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        float * __restrict__ inj_new, const float * __restrict__ w, block_q8_1 * yq, float * part, int64_t ps, int NL, float * scb, float eps,
        block_q8_1 * yl8, float * __restrict__ xo, block_q8_1 * __restrict__ qo) {
    constexpr int m = 3, ks = 12, NSB = Q4_E / 64, NI = (NSB + 4 * m - 1) / (4 * m), NY = Q4_RK / 32 * 9, NU = Q4_E / 64, ND = 60;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid / 64), lane = tid % 64;
    if (blockIdx.x < NU) {
        // ---- k_hcfn's up part of block b
        const int b = blockIdx.x;
        if (tid == 0) __hip_atomic_fetch_add(&g9_d1hcn_arrive[0], 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);   // barrier 1
        const int c = b * 64 + lane;   // stream = wave
        uint32_t wu[Q4_RK / 64][17]; float x[NT], wc;
        {
            const uint8_t * bu = Wu + (size_t) (wave * (Q4_E / 64) + b) * rgu_bytes;
#pragma unroll
            for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(bu + (size_t) j * 17 * 256, lane, wu[j]);
            wc = w[(int64_t) wave * Q4_E + c];
        }
        if (tid == 0) {   // barrier 3
            const unsigned long long a = atomicAdd(&g9_d1hcn_arrive[2], 1ull), G = gridDim.x, target = (a / G + 1) * G;
            d1hc_spin(&g9_d1hcn_arrive[2], target);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
#pragma unroll
        for (int t = 0; t < NT; ++t) x[t] = __hip_atomic_load(R + ((int64_t) t * Q4_HC + wave) * Q4_E + c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __shared__ int yg[NT * NY];
        for (int k = tid; k < NT * NY; k += 256) yg[k] = ((const int *) yl8)[k];
        float sc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) sc[t] = scb[t * Q4_HC + wave];
        __shared__ float gs[NT][Q4_HC][64];
        __syncthreads();
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float g = 0.0f;
#pragma unroll
            for (int j = 0; j < Q4_RK / 64; ++j) q8v4_dot(wu[j], yg + t * NY + j * 18, g);
            const float xn = sc[t] * x[t] * wc;
            gs[t][wave][lane] = xn * (1.0f / (1.0f + expf(-g)));
        }
        __syncthreads();
        for (int t = wave; t < NT; t += 4) {
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < Q4_HC; ++k) a += gs[t][k][lane];
            a *= 1.0f / (float) Q4_HC;
            xo[(int64_t) t * Q4_E + c] = a;
            q8_1_store_f(a, qo + (int64_t) t * (Q4_E / 32), c);
        }
        return;
    }
    // ---- k_hcfn's block b without the up part
    const int b = blockIdx.x - NU;
    const int bx = b % 5, by = b / 5, s = by / m, p = by % m;
    uint32_t wv[NI][17];
    const uint8_t * base = Wd + (size_t) bx * rg_bytes;
#pragma unroll
    for (int i = 0; i < NI; ++i) { const int js = p * 4 + wave + i * 4 * m; if (js < NSB) q8v4_load(base + (size_t) (s * NSB + js) * 17 * 256, lane, wv[i]); }
    if (b < NT * Q4_HC) {
        __shared__ float sh[4];
        const int c = b % Q4_HC, t = b / Q4_HC;
        float4 * x4 = (float4 *) (R + ((int64_t) t * Q4_HC + c) * Q4_E) + 2 * tid; const float4 * w4 = (const float4 *) (w + (int64_t) c * Q4_E) + 2 * tid;
        const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[t * Q4_HC + c]))) : 0.0f;
        const float4 xa = x4[0], xb = x4[1], wa = w4[0], wb = w4[1];
        float v[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        const float wv8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        if (bo) {
            const float4 * b4 = (const float4 *) (bo + (int64_t) t * Q4_E) + 2 * tid; const float4 ba = b4[0], bb = b4[1];
            const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
            x4[0] = make_float4(v[0], v[1], v[2], v[3]); x4[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
        ss = block_sum<256>(ss, sh);
        const float sc = rsqrtf(ss / Q4_E + eps);
        if (tid == 0) scb[t * Q4_HC + c] = sc;
        float y[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = sc * v[k] * wv8[k];
        q8_1_store8(y, yq + ((int64_t) t * Q4_HC + c) * (Q4_E / 32), tid);
    }
    d1hc_bar(&g9_d1hcn_arrive[0], gridDim.x);   // barrier 1: every block (the up blocks arrived at their start)
    {
        __shared__ int yl[NT][4][NI][18];
        __shared__ float red[NT][4][64];
        for (int k = lane; k < NT * NI * 18; k += 64) {
            const int t = k / (NI * 18), i = k / 18 % NI, js = p * 4 + wave + i * 4 * m;
            if (js < NSB) yl[t][wave][i][k % 18] = ((const int *) (yq + ((int64_t) t * Q4_HC + s) * (Q4_E / 32) + 2 * js))[k % 18];
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < NI; ++i) if (p * 4 + wave + i * 4 * m < NSB) q8v4_dot(wv[i], yl[t][wave][i], acc);
            red[t][wave][lane] = acc;
        }
        __syncthreads();
        const int row = bx * 64 + lane;
        if (row < NL) for (int t = wave; t < NT; t += 4) part[by * ps + (int64_t) t * NL + row] = ((red[t][0][lane] + red[t][1][lane]) + red[t][2][lane]) + red[t][3][lane];
    }
    d1hc_bar(&g9_d1hcn_arrive[1], ND);   // barrier 2: the 60 down blocks
    if (b >= 60 - NT) {   // k_hcfn's lo(59 - b)
        const int t = 59 - b;
        const float * q0 = part + (int64_t) t * NL;
        float pv[ks], pi[ks];
#pragma unroll
        for (int q = 0; q < ks; ++q) pv[q] = q0[q * ps + tid];
        const bool in = tid < Q4_HC;
        if (in) {
#pragma unroll
            for (int q = 0; q < ks; ++q) pi[q] = q0[q * ps + Q4_RK + tid];
        }
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < ks; ++q) a += pv[q];
        const float v = a * (1.0f / (float) Q4_HC);
        q8_1_store_f(v / (1.0f + expf(-v)), yl8 + t * (Q4_RK / 32), tid);
        if (in) {
            float e = 0.0f;
#pragma unroll
            for (int q = 0; q < ks; ++q) e += pi[q];
            inj_new[t * Q4_HC + tid] = e * (1.0f / (float) Q4_HC);
        }
    }
    // barrier 3: arrive and leave
    __threadfence(); __syncthreads();
    if (tid == 0) atomicAdd(&g9_d1hcn_arrive[2], 1ull);
}

// G9_D1_HC: 1 (default) k_d1hc_fn for the MTP mixer of 2 .. G9_HC_FN columns; 2: also the one-column mixer of the inject
// layers (k_d1hc_fn<1> in place of k_q4_hcf<3>: k_hcfn's 3-barrier structure, every value k_q4_hcf's); 0: off
static int d1_hc_mode() { static const int v = getenv("G9_D1_HC") ? atoi(getenv("G9_D1_HC")) : 1; return v; }

// k_d1hc_fn<nt> in place of k_hcfn<nt> (same arguments, same conditions at the call: n_rg 5, inject); nt 1 only with
// G9_D1_HC=2. false: the caller runs its own kernel
static bool d1_hc_fn(int nt, const uint8_t * Wd, size_t rg_bytes, const uint8_t * Wu, size_t rgu_bytes, float * R, const float * bo,
        const float * inj, float * inj_new, const float * w, block_q8_1 * yq, float * part, int64_t ps, int NL, float * scb, float eps,
        block_q8_1 * yl8, float * xo, block_q8_1 * qo, hipStream_t st) {
    const int md = d1_hc_mode();
    if (md == 0 || nt < 1 || nt > 8 || (nt == 1 && md != 2)) return false;
#define D1HCN_L(N_) case N_: k_d1hc_fn<N_><<<Q4_E / 64 + 60, 256, 0, st>>>(Wd, rg_bytes, Wu, rgu_bytes, R, bo, inj, inj_new, w, yq, part, ps, NL, \
                                                                          scb, eps, yl8, xo, qo); break;
    switch (nt) { D1HCN_L(1) D1HCN_L(2) D1HCN_L(3) D1HCN_L(4) D1HCN_L(5) D1HCN_L(6) D1HCN_L(7) default: D1HCN_L(8) }
#undef D1HCN_L
    return true;
}
