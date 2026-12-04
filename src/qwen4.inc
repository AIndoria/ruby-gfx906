// qwen4exp (Qwen4-35B-A3B) kernels, included by qwen35.hip after the MoE kernels. Reference: llama.cpp
// src/models/qwen4exp.cpp (build_hc_mix, build_hc_combine, build_ple, graph_mtp, the indexer cache). DRAFT (qwen4-draft
// branch): not compiled or run yet; scratch/v11/qwen4-bringup.md has the test plan and the open questions.
//
// Layouts: the residual R holds hc streams of E floats a token, [t][s][i] (ggml [n_embd, hc, T]); per-stream weights
// (hc_*_norm, ple_norm_*, nextn.hnorm) are [s][i] (hc E floats).

// ---------------------------------------------------------------- hyper-connections

// xn[t][s] = rms(R[t][s]) * w[s] (ggml_rms_norm over one stream, then the [E, hc] gamma the converter folded to 1 + w).
// Block (s, t).
template <int BS>
__global__ void __launch_bounds__(BS) k_hc_norm(const float * __restrict__ R, const float * __restrict__ w, float * __restrict__ y,
                                                int E, float eps) {
    __shared__ float sh[BS / 64];
    const int64_t r = ((int64_t) blockIdx.y * gridDim.x + blockIdx.x) * E;
    const float * xr = R + r, * wr = w + (int64_t) blockIdx.x * E;
    float s = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) s += xr[i] * xr[i];
    s = block_sum<BS>(s, sh);
    const float sc = rsqrtf(s / E + eps);
    for (int i = threadIdx.x; i < E; i += BS) y[r + i] = sc * xr[i] * wr[i];
}

// li: the down_inject (or down) matvec, NL floats a token = rank lo rows then hc inject rows. Both scaled by 1 / hc
// (ggml_scale before the split); lo2 = silu(lo) (rank floats a token); inj (hc a token; null for the final mixers,
// which have no inject rows). Block t.
__global__ void k_hc_lo(const float * __restrict__ li, int NL, int rank, int hc, float * __restrict__ lo2, float * __restrict__ inj) {
    const int t = blockIdx.x;
    const float sc = 1.0f / (float) hc;
    li += (int64_t) t * NL;
    for (int j = threadIdx.x; j < rank; j += blockDim.x) {
        const float v = li[j] * sc;
        lo2[(int64_t) t * rank + j] = v / (1.0f + expf(-v));
    }
    if (inj) for (int s = threadIdx.x; s < hc; s += blockDim.x) inj[t * hc + s] = li[rank + s] * sc;
}

// block input x[t][i] = (sum over the streams, in order, of xn[t][s][i] sigmoid(g[t][s][i])) / hc (the unfused ggml
// path: the stream views added one by one, then ggml_scale); also as q8_1 rows (q; null: none). Grid ((E + 255) / 256,
// nt), block 256; E % 32 == 0 (whole 32-groups exit together for q8_1_store).
__global__ void k_hc_mix(const float * __restrict__ xn, const float * __restrict__ g, int E, int hc, float * __restrict__ x,
                         block_q8_1 * __restrict__ q) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= E) return;
    const int64_t b = (int64_t) t * hc * E + i;
    float a = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const float gg = g[b + (int64_t) s * E];
        a += xn[b + (int64_t) s * E] * (1.0f / (1.0f + expf(-gg)));
    }
    a *= 1.0f / (float) hc;
    x[(int64_t) t * E + i] = a;
    if (q) q8_1_store(a, q + (int64_t) t * (E / 32), i);
}

// build_hc_combine: R[t][s] += block_out[t] * 2 sigmoid(inj[t][s]). Grid ((E + 255) / 256, nt), block 256.
__global__ void k_hc_post(float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj, int E, int hc) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= E) return;
    const float b = bo[(int64_t) t * E + i];
    for (int s = 0; s < hc; ++s) {
        const float w = 2.0f * (1.0f / (1.0f + expf(-inj[t * hc + s])));
        R[((int64_t) t * hc + s) * E + i] += b * w;
    }
}

// the residual at the first layer: every stream a copy of the token's embedding row. Grid ((E + 255) / 256, nt).
__global__ void k_hc_bcast(const float * __restrict__ e, float * __restrict__ R, int E, int hc) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= E) return;
    const float v = e[(int64_t) t * E + i];
    for (int s = 0; s < hc; ++s) R[((int64_t) t * hc + s) * E + i] = v;
}

// MTP input (graph_mtp): row (t, s) of cat = [rms(e[t]) enorm ; rms(h[t][s]) hnorm[s]] (2 E floats), the eh_proj input of
// stream s. Block (s, t).
template <int BS>
__global__ void __launch_bounds__(BS) k_mtp_cat(const float * __restrict__ e, const float * __restrict__ en, const float * __restrict__ h,
                                                const float * __restrict__ hn, float * __restrict__ cat, int E, float eps) {
    __shared__ float sh[BS / 64];
    const int s = blockIdx.x, t = blockIdx.y, hc = gridDim.x;
    const float * er = e + (int64_t) t * E, * hr = h + ((int64_t) t * hc + s) * E, * hw = hn + (int64_t) s * E;
    float * o = cat + ((int64_t) t * hc + s) * 2 * E;
    float a = 0.0f, b = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) { a += er[i] * er[i]; b += hr[i] * hr[i]; }
    a = block_sum<BS>(a, sh);
    b = block_sum<BS>(b, sh);
    const float sa = rsqrtf(a / E + eps), sb = rsqrtf(b / E + eps);
    for (int i = threadIdx.x; i < E; i += BS) { o[i] = sa * er[i] * en[i]; o[E + i] = sb * hr[i] * hw[i]; }
}

// ---------------------------------------------------------------- PLE (n-gram embedding, build_ple)

// block (s, t). key (hc E a token) and val (E a token): the ple_key / ple_value matvecs of the gathered n-gram rows.
// sc = sum_i (rms(key_s) nk_s)_i (rms(R_s) nq_s)_i / sqrt(E); g = sigmoid(sgn(sc) sqrt(max(|sc|, 1e-6)));
// pg[t][s] = g val[t] (the gated value); pn[t][s] = rms(pg[t][s]) ncv_s (the conv input)
template <int BS>
__global__ void __launch_bounds__(BS) k_ple_gate(const float * __restrict__ key, const float * __restrict__ val, const float * __restrict__ R,
        const float * __restrict__ nk, const float * __restrict__ nq, const float * __restrict__ ncv, float * __restrict__ pg,
        float * __restrict__ pn, int E, float eps) {
    __shared__ float sh[BS / 64];
    const int s = blockIdx.x, t = blockIdx.y, hc = gridDim.x;
    const int64_t r = ((int64_t) t * hc + s) * E;
    const float * kr = key + r, * xr = R + r, * vr = val + (int64_t) t * E;
    const float * wk = nk + (int64_t) s * E, * wq = nq + (int64_t) s * E, * wc = ncv + (int64_t) s * E;
    float a = 0.0f, b = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) { a += kr[i] * kr[i]; b += xr[i] * xr[i]; }
    a = block_sum<BS>(a, sh);
    b = block_sum<BS>(b, sh);
    const float sa = rsqrtf(a / E + eps), sb = rsqrtf(b / E + eps);
    float d = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) d += (sa * kr[i] * wk[i]) * (sb * xr[i] * wq[i]);
    d = block_sum<BS>(d, sh) * (1.0f / sqrtf((float) E));
    const float mag = sqrtf(fmaxf(fabsf(d), 1e-6f));
    const float sg = d > 0.0f ? 1.0f : d < 0.0f ? -1.0f : 0.0f;
    const float g = 1.0f / (1.0f + expf(-(sg * mag)));
    float c = 0.0f;
    for (int i = threadIdx.x; i < E; i += BS) { const float v = vr[i] * g; pg[r + i] = v; c += v * v; }
    c = block_sum<BS>(c, sh);
    const float scn = rsqrtf(c / E + eps);
    for (int i = threadIdx.x; i < E; i += BS) pn[r + i] = scn * pg[r + i] * wc[i];
}

// depthwise causal conv over time (im2col + mul_mat in build_ple): channel c of C = hc E, kernel KC, dilation D;
// y[t] = sum_k w[c KC + k] x[t - (KC - 1 - k) D], x = pn (this chunk) or hist (the HN = (KC - 1) D rows before it, oldest
// first); R[t][c] += pg[t][c] + silu(y). One thread a channel, the chunk's tokens in order.
__global__ void k_ple_conv(const float * __restrict__ pn, const float * __restrict__ pg, const float * __restrict__ hist,
                           const float * __restrict__ w, float * __restrict__ R, int nt, int C, int KC, int D) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int HN = (KC - 1) * D;
    for (int t = 0; t < nt; ++t) {
        float y = 0.0f;
        for (int k = 0; k < KC; ++k) {
            const int o = t - (KC - 1 - k) * D;
            const float x = o >= 0 ? pn[(int64_t) o * C + c] : hist[(int64_t) (HN + o) * C + c];
            y += w[(int64_t) c * KC + k] * x;
        }
        R[(int64_t) t * C + c] += pg[(int64_t) t * C + c] + y / (1.0f + expf(-y));
    }
}

// the conv history after a committed tokens: the last HN rows of [hist ; pn[0 .. a)] into ho (a different buffer: the
// per-slot pair ping-pongs)
__global__ void k_ple_hist(const float * __restrict__ hist, const float * __restrict__ pn, int a, int C, int HN, float * __restrict__ ho) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    for (int j = 0; j < HN; ++j) {
        const int src = a + j;
        ho[(int64_t) j * C + c] = src < HN ? hist[(int64_t) src * C + c] : pn[(int64_t) (src - HN) * C + c];
    }
}

// ---------------------------------------------------------------- QSA indexer cache (phase 2 groundwork)
// The indexer cache tracks the KV rows: raw keys k_proj . x (DI = 128 floats, f16) a row; every complete block of P rows
// gets a pooled key = rope(rms(mean of the P raw keys) * k_norm, position of the first member), f16. A block's pooled key
// is (re)computed whenever its last member is written, so rows rolled back after a rejected draft are recomputed, never
// kept (open question 4 of the plan, resolved this way).

// raw keys of nt tokens at rows pbase .. : f16. Grid nt, block DI.
__global__ void k_idx_raw(const float * __restrict__ kr, __half * __restrict__ ik, int pbase, int DI) {
    const int t = blockIdx.x, i = threadIdx.x;
    ik[(int64_t) (pbase + t) * DI + i] = __float2half(kr[(int64_t) t * DI + i]);
}

// pooled keys of blocks j0 .. j0 + gridDim.x - 1 (each complete: rows j P .. j P + P - 1 written). Block DI (= 128) threads.
// pos: the KV row's RoPE position minus the row (pos_off; image rows: TODO, open question 5). The mean is a sum in
// member order, then / P (ggml_mean / pool_1d avg: to check against upstream's op, open question 6).
__global__ void __launch_bounds__(128) k_idx_pool(const __half * __restrict__ ik, const float * __restrict__ kn, __half * __restrict__ ip,
                                                  int j0, int P, int DI, float eps, RopeP rp, int pos_off) {
    __shared__ float sh[128 + 8];
    const int j = j0 + blockIdx.x, t = threadIdx.x;
    float m = 0.0f;
    for (int r = 0; r < P; ++r) m += __half2float(ik[((int64_t) j * P + r) * DI + t]);
    m *= 1.0f / (float) P;
    float s = m * m;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if (t % 64 == 0) sh[DI + t / 64] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < DI / 64; ++i) s += sh[DI + i];
    const float xn = rsqrtf(s / DI + eps) * m * kn[t];
    sh[t] = xn;
    __syncthreads();
    float r = xn;
    const int half = rp.n_dims / 2, p0 = j * P + pos_off;   // text: all four M-RoPE components equal
    if (t < rp.n_dims) {   // k_attn_prep's rotation (only the first n_dims of the head rotate)
        const int i = t < half ? t : t - half;
        const float theta = p0 * powf(rp.theta_scale, (float) i);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = sh[i], x1 = sh[i + half];
        r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    ip[(int64_t) j * DI + t] = __float2half(r);
}
