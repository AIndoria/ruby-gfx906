<<<<<<< HEAD
// GDN decode head, column-split and with the row split's output exchange inside (G9_RS_GDN, default on; =0: the v2
// path, k_gdn_head then k_rs_join). Included by qwen35.hip just before Qwen35::layer_gdn (inside namespace g9).
//
// v2 runs k_gdn_head as one 512-thread block a v head: 32 blocks on one card, 16 a card with G9_RSPLIT, on 60 CUs, and
// each block streams its head's whole 128 x 128 state (64 KiB in, 64 KiB out) through one CU. Here a head's 128 state
// columns are cut over P blocks (P = 4 for 16 heads, 2 for 32: H P = 64 blocks, every CU busy):
//  - every block of a head repeats steps 1-3 (alpha / beta, conv + silu, l2norm: the same values, so the same math);
//    only block 0 of the head writes the conv window;
//  - step 4 runs on the block's SV / P columns, each column with k_gdn_head's lanes, order and formulas;
//  - the head's outputs go through a global scratch; the last of its P blocks to finish (a counter) reads all SV of
//    them and does step 5 (gated rms norm + q8_1) exactly as k_gdn_head does;
//  - row split: the last head to finish does k_rs_join's work (nb = 1) in the same launch: its half to the host buffer
//    and to rsj_, the flag, the wait for the other card, the other half into rsj_. Same buffers, flags and sequence
//    numbers as TsComm::join, so it pairs with a k_rs_join on the other card as well.
// Bit-identical to v2: every number is computed by the same expression in the same order; only who computes it moves.
// G9_RS_GDN_P=1|2|4 forces P (1: no column split, only the fused exchange).

struct RsgJoin {
    int * dst; int64_t ds; int w, n, rank;
    int * mine; const int * other; int * fm; const int * fo; int seq; int * err; unsigned long long limit;
};

template <int SV, int BF, int P, bool JOIN>
__global__ void __launch_bounds__(512) k_rsg_head(const block_q8_1 * __restrict__ xq, const float * __restrict__ xf, const uint8_t * __restrict__ wa,
        const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt, const float * __restrict__ sa,
        const float * __restrict__ qkv, const float * __restrict__ sin, float * __restrict__ sout, const float * __restrict__ cw,
        int KC, int key_dim, float * __restrict__ S, const float * __restrict__ z, const float * __restrict__ nw,
        float * __restrict__ y, block_q8_1 * __restrict__ yq, int Hk, float eps, float scale,
        float * __restrict__ sog, unsigned * __restrict__ cnt, RsgJoin J) {
    __shared__ float sq[SV], sk[SV], sv[SV], so[SV], red[16], gb[2];
    __shared__ int last;
    const int h = blockIdx.x / P, pc = blockIdx.x % P;
    const int t = threadIdx.x, hk = h % Hk, wv = t / 64;
    constexpr int LPC = 16, CPP = 512 / LPC, CPB = SV / P, RPL = SV / LPC, NP = CPB / CPP;
    static_assert(CPB % CPP == 0, "a block's columns: whole passes");
    const int cb = pc * CPB;
    // the block's state rows (step 4's), loaded first: in flight during steps 1-3
    float mm[NP][RPL];
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const float * row = S + ((int64_t) h * SV + cb + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) mm[pp][r] = row[r * LPC + t % LPC];
    }
    // 1. alpha (threads 0..255), beta (threads 256..511): gdn_head_body's step 1
    {
        const int i = t & 255;
        float p = 0.0f;
        if constexpr (BF == 2) {
            const float * w = (const float *) ((t < 256 ? wa : wb) + (int64_t) h * rowb);
            for (int j = 2 * i; j < 32 * nbE; j += 512) { const float2 u = *(const float2 *) (w + j); p += u.x * xf[j] + u.y * xf[j + 1]; }
        } else if constexpr (BF) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb;
            for (int j = 2 * i; j < 32 * nbE; j += 512) {
                const uint32_t u = *(const uint32_t *) (w + 2 * j);
                p += __uint_as_float(u << 16) * xf[j] + __uint_as_float(u & 0xFFFF0000u) * xf[j + 1];
            }
        } else if (i < nbE) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb + (int64_t) i * 34;
            __half_raw hr; hr.x = *(const uint16_t *) w;
            const float d8_0 = __half2float(__half(hr));
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sumi = __builtin_amdgcn_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xq[i].qs + 4 * k), sumi, false);
            p = d8_0 * __low2float(xq[i].ds) * (float) sumi;
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
        if ((t & 63) == 0) red[wv] = p;
        __syncthreads();
        if (t == 0 || t == 256) {
            float s = 0.0f;
            for (int w = t / 64; w < t / 64 + 4; ++w) s += red[w];
            if (t == 0) { const float x = s + dt[h]; const float sp = x > 20.0f ? x : log1pf(expf(x)); gb[0] = sp * sa[h]; }
            else gb[1] = 1.0f / (1.0f + expf(-s));
        }
    }
    // 2. conv + silu (the window written by the head's block 0 only)
    if (t < 3 * SV) {
        const int part = t / SV, j = t % SV;
        const int ch = part == 0 ? hk * SV + j : part == 1 ? key_dim + hk * SV + j : 2 * key_dim + h * SV + j;
        float win[8];
        for (int i = 0; i < KC - 1; ++i) win[i] = sin[ch * (KC - 1) + i];
        win[KC - 1] = qkv[ch];
        float s = 0.0f;
        for (int i = 0; i < KC; ++i) s += win[i] * cw[ch * KC + i];
        const float o = s / (1.0f + expf(-s));
        if (part == 0) sq[j] = o; else if (part == 1) sk[j] = o; else sv[j] = o;
        if (pc == 0 && (part == 2 || h < Hk))
            for (int i = 0; i < KC - 1; ++i) sout[ch * (KC - 1) + i] = win[i + 1];
    }
    __syncthreads();
    // 3. l2norm q (waves 0-1), k (waves 2-3)
    {
        float v = 0.0f;
        if (t < 2 * SV) v = t < SV ? sq[t] : sk[t - SV];
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) red[wv] = s;
        __syncthreads();
        float r = 0.0f;
        if (t < 2 * SV) {
            const int b0 = t < SV ? 0 : SV / 64;
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[b0 + i];
            const float sc = rsqrtf(ss / SV + eps / SV);
            r = (v * sc) * (1.0f / sqrtf((float) SV));
        }
        __syncthreads();
        if (t < SV) sq[t] = r; else if (t < 2 * SV) sk[t - SV] = r;
    }
    __syncthreads();
    // 4. the step on this block's columns: 16 lanes a column, 32 columns a pass
    {
        const float eg = expf(gb[0]), be = gb[1];
        const int lc = t % LPC;
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {
            const int col = cb + pp * CPP + t / LPC;
            float * row = S + ((int64_t) h * SV + col) * SV;
            float m[RPL];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) m[r] = mm[pp][r];
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[r] * sk[r * LPC + lc];
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (sv[col] - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { m[r] = eg * m[r] + sk[r * LPC + lc] * delta; at += m[r] * sq[r * LPC + lc]; }
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
            if (lc == 0) { if constexpr (P > 1) sog[h * SV + col] = at * scale; else so[col] = at * scale; }
#pragma unroll
            for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
        }
    }
    if constexpr (P > 1) {   // the head's last block to get here does step 5 on all SV outputs
        __threadfence();
        __syncthreads();
        if (t == 0) {
            const unsigned o = atomicAdd(cnt + h, 1u);
            last = o == (unsigned) (P - 1);
            if (last) cnt[h] = 0u;
        }
        __syncthreads();
        if (!last) return;
        __builtin_amdgcn_buffer_wbinvl1();
        if (t < SV) so[t] = sog[h * SV + t];
    }
    __syncthreads();
    // 5. gated rms norm + q8_1: gdn_head_body's step 5
    {
        const float v = t < SV ? so[t] : 0.0f;
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) red[wv] = s;
        __syncthreads();
        if (t < SV) {
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[i];
            const float sc = rsqrtf(ss / SV + eps);
            const float zz = z[h * SV + t];
            const float yi = (sc * v * nw[t]) * gdn_gate(zz);
            const int i = h * SV + t;
            y[i] = yi;
            float amax = fabsf(yi);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            const float d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
            int sum = q;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
            block_q8_1 * bq = yq + i / 32;
            bq->qs[i % 32] = q;
            if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
        }
    }
    if constexpr (JOIN) {   // the last head to finish: k_rs_join's work (one block) on yq [n][w ints]
        __threadfence();
        __syncthreads();
        if (t == 0) {
            const unsigned o = atomicAdd(cnt + 63, 1u);
            last = o == (unsigned) (gridDim.x / P - 1);
            if (last) cnt[63] = 0u;
        }
        __syncthreads();
        if (!last) return;
        __builtin_amdgcn_buffer_wbinvl1();
        const int n4 = J.n * J.w / 4, w4 = J.w / 4;
        const int * src = (const int *) yq;
        for (int i = t; i < n4; i += 512) {
            const int r = i / w4, c = (i % w4) * 4;
            const int4 v = ((const int4 *) src)[i];
            ((int4 *) J.mine)[i] = v;
            *(int4 *) (J.dst + r * J.ds + J.rank * J.w + c) = v;
        }
        __threadfence_system();
        __syncthreads();
        if (t == 0) {
            *(volatile int *) J.fm = J.seq;
            __threadfence_system();
            const volatile int * fo = J.fo;
            const unsigned long long t0 = wall_clock64();
            while (*fo - J.seq < 0) {
                __builtin_amdgcn_s_sleep(2);
                if (wall_clock64() - t0 > J.limit) { *(volatile int *) J.err = J.seq; break; }
            }
        }
        __syncthreads();
        __threadfence_system();
        for (int i = t; i < n4; i += 512) *(int4 *) (J.dst + (i / w4) * J.ds + (J.rank ^ 1) * J.w + (i % w4) * 4) = ((const int4 *) J.other)[i];
    }
}

static bool rs_gdn_on() {
    static const bool on = !getenv("G9_RS_GDN") || atoi(getenv("G9_RS_GDN")) != 0;
    return on;
}

// layer il's GDN decode head (one column) + ssm_out into t_; false: not applicable, nothing run (the v2 path follows).
// Called from layer_gdn's fused branch (its conditions hold: row-layout alpha / beta of q8_0 / bf16 / f32, SV 128, conv <= 8).
bool Qwen35::rs_gdn(int il, float * zp) {
    if (!rs_gdn_on() || split_) return false;   // layer split: its two groups in flight may share a card (the counters)
    static const bool gpf = !getenv("G9_GDN_PF") || atoi(getenv("G9_GDN_PF")) != 0;
    if (!gpf) return false;   // G9_GDN_PF=0 asks for v2's late state loads
    const QwenConfig & c = c_;
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state;
    if (H > 63 || H < 1 || il < 0 || il >= c.n_layer_all) return false;
    static const int pe = getenv("G9_RS_GDN_P") ? atoi(getenv("G9_RS_GDN_P")) : 0;
    const int P = pe == 1 || pe == 2 || pe == 4 ? pe : H <= 16 ? 4 : H <= 32 ? 2 : 1;
    // the exchange in the launch: TsComm::join's one-chunk, one-block case only (else the v2 join after it)
    const int KD = c.key_dim(), w = KD / 32 * 9, n = c.ssm_inner / KD;
    static const size_t dma = (size_t) (getenv("G9_RS_DMA") ? atoll(getenv("G9_RS_DMA")) : 128) << 10;
    // G9_RS_OUT on: out_gdn cuts ssm_out by rows with its own input exchange (rs_out.inc), so the join is not fused here
    static const bool rs_out_on = getenv("G9_RS_OUT") && atoi(getenv("G9_RS_OUT")) != 0;
    const bool join = !rs_out_on && rs_ && comm_ && KD % 32 == 0 && c.ssm_inner % KD == 0 && w % 4 == 0 && (size_t) n * w <= 2048 &&
                      (size_t) n * w <= TS_FLOATS && !(dma && (size_t) n * w * 4 >= dma);
    if (P == 1 && !join) return false;   // nothing gained over v2
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16, ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    // counters (64 a layer: one a head, [63] the exchange) and the heads' step outputs; counters go back to 0 after each use
    const size_t cb = (size_t) c.n_layer_all * 64 * 4, need = cb + (size_t) H * SV * 4;
    if (rsg_.n < need) { rsg_.alloc(need); G9_CK(hipMemsetAsync(rsg_.p, 0, need, st_)); }
    unsigned * cnt = (unsigned *) rsg_.p + (size_t) il * 64;
    float * sog = (float *) ((char *) rsg_.p + cb);
    RsgJoin J{};
    if (join) {
        const int r = ts_rank_;
        const uint32_t q = ++comm_->seq[r];
        const int slot = q & 1;
        J.dst = rsj_.as<int>(); J.ds = 2 * w; J.w = w; J.n = n; J.rank = r;
        J.mine = (int *) comm_->dbuf[r][r] + slot * TS_FLOATS; J.other = (const int *) comm_->dbuf[r][r ^ 1] + slot * TS_FLOATS;
        J.fm = comm_->dflags[r] + (size_t) (r * 2 + slot) * TS_NB * TS_FS; J.fo = comm_->dflags[r] + (size_t) ((r ^ 1) * 2 + slot) * TS_NB * TS_FS;
        J.seq = (int) q; J.err = comm_->derr[r]; J.limit = comm_->limit[r];
    }
    const size_t half = (size_t) c.conv_dim() * (c.ssm_conv - 1);
    float * cs = conv_[il].as<float>();
    const int p = n_past_ & 1;
#define RSG_K(BF, PP, JN) k_rsg_head<128, BF, PP, JN>
#define RSG_P(BF, JN) (P == 4 ? RSG_K(BF, 4, JN) : P == 2 ? RSG_K(BF, 2, JN) : RSG_K(BF, 1, JN))
#define RSG_J(BF) (join ? RSG_P(BF, true) : RSG_P(BF, false))
    auto * kern = ff32 ? RSG_J(2) : fbf ? RSG_J(1) : RSG_J(0);
#undef RSG_J
#undef RSG_P
#undef RSG_K
    kern<<<H * P, 512, 0, st_>>>((const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
        Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>(), cs + p * half, cs + (p ^ 1) * half,
        Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), ssm_[il].as<float>(), zp,
        Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, Hk, c.eps, 1.0f / sqrtf((float) SV), sog, cnt, J);
    if (!join) { out_gdn(il, 1); return true; }
    part(PGDN);   // the exchange is inside the launch: counted as GDN
    const DevMat & Wo = M(L(il, "ssm_out.weight"));
    mv_q8(Wo, 0, rsj_.p, Wo.L.K / QK8, t_.as<float>(), Wo.L.N, 1, st_);
    return true;
}
=======
// GDN decode head, column-split and with the row split's output exchange inside (G9_RS_GDN=1; default off until it is
// measured bit-identical: unset or 0 is the v2 path, k_gdn_head then k_rs_join). Included by qwen35.hip just before Qwen35::layer_gdn (inside namespace g9).
//
// v2 runs k_gdn_head as one 512-thread block a v head: 32 blocks on one card, 16 a card with G9_RSPLIT, on 60 CUs, and
// each block streams its head's whole 128 x 128 state (64 KiB in, 64 KiB out) through one CU. Here a head's 128 state
// columns are cut over P blocks (P = 4 for 16 heads, 2 for 32: H P = 64 blocks, every CU busy):
//  - every block of a head repeats steps 1-3 (alpha / beta, conv + silu, l2norm: the same values, so the same math);
//    only block 0 of the head writes the conv window;
//  - step 4 runs on the block's SV / P columns, each column with k_gdn_head's lanes, order and formulas;
//  - the head's outputs go through a global scratch; the last of its P blocks to finish (a counter) reads all SV of
//    them and does step 5 (gated rms norm + q8_1) exactly as k_gdn_head does;
//  - row split: the last head to finish does k_rs_join's work (nb = 1) in the same launch: its half to the host buffer
//    and to rsj_, the flag, the wait for the other card, the other half into rsj_. Same buffers, flags and sequence
//    numbers as TsComm::join, so it pairs with a k_rs_join on the other card as well.
// Bit-identical to v2: every number is computed by the same expression in the same order; only who computes it moves.
// G9_RS_GDN_P=1|2|4 forces P (1: no column split, only the fused exchange).
// G9_RS_GDN_J=0: the exchange stays a k_rs_join launch. Every global input is loaded at the start (v2 loads the conv
// window, z and the norm weight only when it gets to them); the cross-block values go through L2 (agent-scope atomics).

struct RsgJoin {
    int * dst; int64_t ds; int w, n, rank;
    int * mine; const int * other; int * fm; const int * fo; int seq; int * err; unsigned long long limit;
};

template <int SV, int BF, int P, bool JOIN>
__global__ void __launch_bounds__(512) k_rsg_head(const block_q8_1 * __restrict__ xq, const float * __restrict__ xf, const uint8_t * __restrict__ wa,
        const uint8_t * __restrict__ wb, int nbE, int64_t rowb, const float * __restrict__ dt, const float * __restrict__ sa,
        const float * __restrict__ qkv, const float * __restrict__ sin, float * __restrict__ sout, const float * __restrict__ cw,
        int KC, int key_dim, float * __restrict__ S, const float * __restrict__ z, const float * __restrict__ nw,
        float * __restrict__ y, block_q8_1 * yq, int Hk, float eps, float scale,
        float * sog, unsigned * cnt, RsgJoin J) {
    __shared__ float sq[SV], sk[SV], sv[SV], so[SV], red[16], gb[2], rab[8], rl[8];
    __shared__ int last;
    __shared__ block_q8_1 yl[JOIN ? SV / 32 : 1];   // JOIN: this head's q8_1 output
    const int h = blockIdx.x / P, pc = blockIdx.x % P;
    const int t = threadIdx.x, hk = h % Hk, wv = t / 64;
    constexpr int LPC = 16, CPP = 512 / LPC, CPB = SV / P, RPL = SV / LPC, NP = CPB / CPP;
    static_assert(CPB % CPP == 0, "a block's columns: whole passes");
    const int cb = pc * CPB;
    // the block's state rows (step 4's), loaded first: in flight during steps 1-3
    float mm[NP][RPL];
#pragma unroll
    for (int pp = 0; pp < NP; ++pp) {
        const float * row = S + ((int64_t) h * SV + cb + pp * CPP + t / LPC) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) mm[pp][r] = row[r * LPC + t % LPC];
    }
    // everything else the block reads, loaded up front as well (v2 waits for each in turn): the conv window and
    // weights, z and the norm weight, dt and a. The same values, read earlier: the arithmetic below is unchanged.
    constexpr int KCC = 4;   // conv width (rs_gdn checks ssm_conv == 4)
    const int cpart = t / SV, cj = t % SV;
    const int ch = cpart == 0 ? hk * SV + cj : cpart == 1 ? key_dim + hk * SV + cj : 2 * key_dim + h * SV + cj;
    float win[KCC], cwv[KCC];
    if (t < 3 * SV) {
#pragma unroll
        for (int i = 0; i < KCC - 1; ++i) win[i] = sin[ch * (KCC - 1) + i];
        win[KCC - 1] = qkv[ch];
#pragma unroll
        for (int i = 0; i < KCC; ++i) cwv[i] = cw[ch * KCC + i];
    }
    const float zz = t < SV ? z[h * SV + t] : 0.0f, nwt = t < SV ? nw[t] : 0.0f;
    const float dth = dt[h], sah = sa[h];
    // 1. alpha (threads 0..255), beta (threads 256..511): gdn_head_body's step 1
    {
        const int i = t & 255;
        float p = 0.0f;
        if constexpr (BF == 2) {
            const float * w = (const float *) ((t < 256 ? wa : wb) + (int64_t) h * rowb);
            for (int j = 2 * i; j < 32 * nbE; j += 512) { const float2 u = *(const float2 *) (w + j); p += u.x * xf[j] + u.y * xf[j + 1]; }
        } else if constexpr (BF) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb;
            for (int j = 2 * i; j < 32 * nbE; j += 512) {
                const uint32_t u = *(const uint32_t *) (w + 2 * j);
                p += __uint_as_float(u << 16) * xf[j] + __uint_as_float(u & 0xFFFF0000u) * xf[j + 1];
            }
        } else if (i < nbE) {
            const uint8_t * w = (t < 256 ? wa : wb) + (int64_t) h * rowb + (int64_t) i * 34;
            __half_raw hr; hr.x = *(const uint16_t *) w;
            const float d8_0 = __half2float(__half(hr));
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sumi = __builtin_amdgcn_sdot4(*(const int *) (w + 2 + 4 * k), *(const int *) (xq[i].qs + 4 * k), sumi, false);
            p = d8_0 * __low2float(xq[i].ds) * (float) sumi;
        }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) p += __shfl_xor(p, o, 64);
        if ((t & 63) == 0) rab[wv] = p;
    }
    // 2. conv + silu (the window written by the head's block 0 only); 3. l2norm's sums straight from the conv output (the
    // values v2 reads back from sq / sk: thread t < 2 SV holds q[t] or k[t - SV] itself). Two barriers instead of six.
    float v = 0.0f;
    if (t < 3 * SV) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < KCC; ++i) s += win[i] * cwv[i];
        const float o = s / (1.0f + expf(-s));
        if (cpart == 2) sv[cj] = o; else v = o;
        if (pc == 0 && (cpart == 2 || h < Hk)) {
#pragma unroll
            for (int i = 0; i < KCC - 1; ++i) sout[ch * (KCC - 1) + i] = win[i + 1];
        }
    }
    {
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) rl[wv] = s;
    }
    __syncthreads();
    if (t == 0 || t == 256) {
        float s = 0.0f;
        for (int w = t / 64; w < t / 64 + 4; ++w) s += rab[w];
        if (t == 0) { const float x = s + dth; const float sp = x > 20.0f ? x : log1pf(expf(x)); gb[0] = sp * sah; }
        else gb[1] = 1.0f / (1.0f + expf(-s));
    }
    if (t < 2 * SV) {
        const int b0 = t < SV ? 0 : SV / 64;
        float ss = 0.0f;
        for (int i = 0; i < SV / 64; ++i) ss += rl[b0 + i];
        const float sc = rsqrtf(ss / SV + eps / SV);
        const float r = (v * sc) * (1.0f / sqrtf((float) SV));
        if (t < SV) sq[t] = r; else sk[t - SV] = r;
    }
    __syncthreads();
    // 4. the step on this block's columns: 16 lanes a column, 32 columns a pass
    {
        const float eg = expf(gb[0]), be = gb[1];
        const int lc = t % LPC;
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {
            const int col = cb + pp * CPP + t / LPC;
            float * row = S + ((int64_t) h * SV + col) * SV;
            float m[RPL];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) m[r] = mm[pp][r];
#pragma unroll
            for (int r = 0; r < RPL; ++r) kv += m[r] * sk[r * LPC + lc];
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) kv += __shfl_xor(kv, o, 64);
            const float delta = (sv[col] - eg * kv) * be;
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) { m[r] = eg * m[r] + sk[r * LPC + lc] * delta; at += m[r] * sq[r * LPC + lc]; }
#pragma unroll
            for (int o = LPC / 2; o > 0; o >>= 1) at += __shfl_xor(at, o, 64);
            if (lc == 0) { if constexpr (P > 1) __hip_atomic_store(sog + h * SV + col, at * scale, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); else so[col] = at * scale; }
            if constexpr (P > 1) {   // stored after the count below
#pragma unroll
                for (int r = 0; r < RPL; ++r) mm[pp][r] = m[r];
            } else {
#pragma unroll
                for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
            }
        }
    }
    if constexpr (P > 1) {   // the head's last block to get here does step 5 on all SV outputs
        __threadfence();
        __syncthreads();
        if (t == 0) {
            const unsigned o = __hip_atomic_fetch_add(cnt + h, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            last = o == (unsigned) (P - 1);
            if (last) __hip_atomic_store(cnt + h, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
#pragma unroll
        for (int pp = 0; pp < NP; ++pp) {   // the new state, written while the count is in flight
            float * row = S + ((int64_t) h * SV + cb + pp * CPP + t / LPC) * SV;
#pragma unroll
            for (int r = 0; r < RPL; ++r) row[r * LPC + t % LPC] = mm[pp][r];
        }
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (t < SV) so[t] = __hip_atomic_load(sog + h * SV + t, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);   // from L2, never a stale L1 line
    }
    __syncthreads();
    // 5. gated rms norm + q8_1: gdn_head_body's step 5
    {
        const float v = t < SV ? so[t] : 0.0f;
        float s = v * v;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        if ((t & 63) == 0) red[wv] = s;
        __syncthreads();
        if (t < SV) {
            float ss = 0.0f;
            for (int i = 0; i < SV / 64; ++i) ss += red[i];
            const float sc = rsqrtf(ss / SV + eps);
            const float yi = (sc * v * nwt) * gdn_gate(zz);
            const int i = h * SV + t;
            y[i] = yi;
            float amax = fabsf(yi);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            const float d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(yi / d);
            int sum = q;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
            block_q8_1 * bq = yq + i / 32;
            bq->qs[i % 32] = q;
            if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
            if constexpr (JOIN) {   // the same bytes in LDS, for the exchange below
                yl[t / 32].qs[t % 32] = q;
                if (t % 32 == 0) yl[t / 32].ds = make_half2(d, d * sum);
            }
        }
    }
    if constexpr (JOIN) {   // k_rs_join's work: each head puts its own ints out, the last head to finish raises the flag
        constexpr int NI = SV / 32 * 9;   // the head's ints of yq (packed [n][w] = the host buffer's layout)
        __syncthreads();
        if (t < NI) {
            const int i = h * NI + t, v = ((const int *) yl)[t];
            J.mine[i] = v;
            J.dst[(i / J.w) * J.ds + J.rank * J.w + i % J.w] = v;
        }
        __threadfence_system();
        __syncthreads();
        if (t == 0) {
            const unsigned o = __hip_atomic_fetch_add(cnt + 63, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            last = o == (unsigned) (gridDim.x / P - 1);
            if (last) __hip_atomic_store(cnt + 63, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (!last) return;
        __threadfence_system();
        const int n4 = J.n * J.w / 4, w4 = J.w / 4;
        if (t == 0) {
            *(volatile int *) J.fm = J.seq;
            __threadfence_system();
            const volatile int * fo = J.fo;
            const unsigned long long t0 = wall_clock64();
            while (*fo - J.seq < 0) {
                __builtin_amdgcn_s_sleep(2);
                if (wall_clock64() - t0 > J.limit) { *(volatile int *) J.err = J.seq; break; }
            }
        }
        __syncthreads();
        __threadfence_system();
        for (int i = t; i < n4; i += 512) *(int4 *) (J.dst + (i / w4) * J.ds + (J.rank ^ 1) * J.w + (i % w4) * 4) = ((const int4 *) J.other)[i];
    }
}

static bool rs_gdn_on() {
    static const bool on = !getenv("G9_RS_GDN") || atoi(getenv("G9_RS_GDN")) != 0;   // off until proven bit-identical
    return on;
}

// layer il's GDN decode head (one column) + ssm_out into t_; false: not applicable, nothing run (the v2 path follows).
// Called from layer_gdn's fused branch (its conditions hold: row-layout alpha / beta of q8_0 / bf16 / f32, SV 128, conv <= 8).
bool Qwen35::rs_gdn(int il, float * zp) {
    if (!rs_gdn_on() || split_) return false;   // layer split: its two groups in flight may share a card (the counters)
    static const bool gpf = !getenv("G9_GDN_PF") || atoi(getenv("G9_GDN_PF")) != 0;
    if (!gpf) return false;   // G9_GDN_PF=0 asks for v2's late state loads
    const QwenConfig & c = c_;
    const int E = c.n_embd, H = c.ssm_v_heads, Hk = c.ssm_k_heads, SV = c.ssm_state;
    if (c.ssm_conv != 4 || H > 63 || H < 1 || il < 0 || il >= c.n_layer_all) return false;
    static const int pe = getenv("G9_RS_GDN_P") ? atoi(getenv("G9_RS_GDN_P")) : 0;
    const int P = pe == 1 || pe == 2 || pe == 4 ? pe : H <= 16 ? 4 : H <= 32 ? 2 : 1;
    // the exchange in the launch: TsComm::join's one-chunk, one-block case only (else the v2 join after it)
    const int KD = c.key_dim(), w = KD / 32 * 9, n = c.ssm_inner / KD;
    static const size_t dma = (size_t) (getenv("G9_RS_DMA") ? atoll(getenv("G9_RS_DMA")) : 128) << 10;
    static const bool jon = getenv("G9_RS_GDN_J") && atoi(getenv("G9_RS_GDN_J")) != 0;   // 0: the exchange stays k_rs_join's
    const bool join = jon && rs_ && comm_ && KD % 32 == 0 && c.ssm_inner % KD == 0 && w % 4 == 0 && (size_t) n * w <= 2048 &&
                      (size_t) n * w <= TS_FLOATS && !(dma && (size_t) n * w * 4 >= dma);
    if (P == 1 && !join) return false;   // nothing gained over v2
    const DevMat & Wa = M(L(il, "ssm_alpha.weight")), & Wb = M(L(il, "ssm_beta.weight"));
    const bool fbf = Wa.L.type == GGML_TYPE_BF16 && Wb.L.type == GGML_TYPE_BF16, ff32 = Wa.L.type == GGML_TYPE_F32 && Wb.L.type == GGML_TYPE_F32;
    // counters (64 a layer: one a head, [63] the exchange) and the heads' step outputs; counters go back to 0 after each use
    const size_t cb = (size_t) c.n_layer_all * 64 * 4, need = cb + (size_t) H * SV * 4;
    if (rsg_.n < need) { rsg_.alloc(need); G9_CK(hipMemsetAsync(rsg_.p, 0, need, st_)); }
    unsigned * cnt = (unsigned *) rsg_.p + (size_t) il * 64;
    float * sog = (float *) ((char *) rsg_.p + cb);
    RsgJoin J{};
    if (join) {
        const int r = ts_rank_;
        const uint32_t q = ++comm_->seq[r];
        const int slot = q & 1;
        J.dst = rsj_.as<int>(); J.ds = 2 * w; J.w = w; J.n = n; J.rank = r;
        J.mine = (int *) comm_->dbuf[r][r] + slot * TS_FLOATS; J.other = (const int *) comm_->dbuf[r][r ^ 1] + slot * TS_FLOATS;
        J.fm = comm_->dflags[r] + (size_t) (r * 2 + slot) * TS_NB * TS_FS; J.fo = comm_->dflags[r] + (size_t) ((r ^ 1) * 2 + slot) * TS_NB * TS_FS;
        J.seq = (int) q; J.err = comm_->derr[r]; J.limit = comm_->limit[r];
    }
    const size_t half = (size_t) c.conv_dim() * (c.ssm_conv - 1);
    float * cs = conv_[il].as<float>();
    const int p = n_past_ & 1;
#define RSG_K(BF, PP, JN) k_rsg_head<128, BF, PP, JN>
#define RSG_P(BF, JN) (P == 4 ? RSG_K(BF, 4, JN) : P == 2 ? RSG_K(BF, 2, JN) : RSG_K(BF, 1, JN))
#define RSG_J(BF) (join ? RSG_P(BF, true) : RSG_P(BF, false))
    auto * kern = ff32 ? RSG_J(2) : fbf ? RSG_J(1) : RSG_J(0);
#undef RSG_J
#undef RSG_P
#undef RSG_K
    kern<<<H * P, 512, 0, st_>>>((const block_q8_1 *) q8_.p, xn_.as<float>(), Wa.mat(0), Wb.mat(0), E / 32, (int64_t) Wa.L.row_bytes,
        Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv_.as<float>(), cs + p * half, cs + (p ^ 1) * half,
        Vv(L(il, "ssm_conv1d.weight")), c.ssm_conv, c.key_dim(), ssm_[il].as<float>(), zp,
        Vv(L(il, "ssm_norm.weight")), gn_.as<float>(), (block_q8_1 *) q8b_.p, Hk, c.eps, 1.0f / sqrtf((float) SV), sog, cnt, J);
    if (!join) { out_gdn(il, 1); return true; }
    part(PGDN);   // the exchange is inside the launch: counted as GDN
    const DevMat & Wo = M(L(il, "ssm_out.weight"));
    mv_q8(Wo, 0, rsj_.p, Wo.L.K / QK8, t_.as<float>(), Wo.L.N, 1, st_);
    return true;
}
>>>>>>> 53c6d11
