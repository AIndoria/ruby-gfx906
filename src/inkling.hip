// Inkling 2 Mini plain decode graph (see inkling.h), checked against the llama.cpp KLD reference. The selected experts
// run in grouped launches (ids on the device, no host sync); the stream and block states are pool rows (no copies).
#include "inkling.h"
#include "device.h"
#include "mv.h"
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace g9 {

namespace {

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}

template <int BS>
__device__ float block_sum(float v, float * sh) {
    v = wave_sum(v);
    const int w = threadIdx.x >> 6, l = threadIdx.x & 63;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < BS / 64; ++i) s += sh[i];
    return s;
}

// y[row] = x[row] * rsqrt(mean(x[row]^2) + eps) (* w); a block a row, rows n apart
__global__ void k_rms(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y, int n, float eps) {
    __shared__ float sh[4];
    x += (int64_t) blockIdx.x * n; y += (int64_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) s += x[i] * x[i];
    s = block_sum<256>(s, sh);
    const float sc = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) y[i] = w ? x[i] * sc * w[i] : x[i] * sc;
}

// q8_1 (the layout of ggml's block_q8_1: half2 (d, d * sum q) + 32 int8), the math of mv.hip's k_quantize_q8_1:
// called by 32 consecutive lanes holding one 32-block, k the element index within the row
struct Q8B { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q8B) == 36, "q8_1 block");
__device__ __forceinline__ void q8_store(float xi, Q8B * __restrict__ row, int k) {
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    Q8B * b = row + k / 32;
    b->qs[k % 32] = q;
    if (k % 32 == 0) b->ds = make_half2(d, d * sum);   // as mv.hip (round to nearest)
}

// k_rms for up to 3 rows (blockIdx.y), blocks over n: each block redoes the row's sum of squares (k_rms's order, so
// the same scale), then writes its slice of y and of y's q8_1 (n % 32 == 0). x and y must not overlap.
struct RmsRows { const float * x[3]; const float * w[3]; float * y[3]; Q8B * q[3]; };
__global__ void k_rms_q8(RmsRows r, int n, float eps) {
    __shared__ float sh[4];
    const int j = blockIdx.y;
    const float * x = r.x[j];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) s += x[i] * x[i];
    s = block_sum<256>(s, sh);
    const float sc = rsqrtf(s / n + eps);
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;   // whole 32-groups exit together
    const float * w = r.w[j];
    const float yi = w ? x[i] * sc * w[i] : x[i] * sc;
    r.y[j][i] = yi;
    q8_store(yi, r.q[j], i);
}

constexpr int MAXS = 16;
struct Ptrs { const float * p[MAXS]; };

// attention residual over the depth: states s (S of them, n floats) each RMS-normed (no weight), for each of nq
// queries q_j: softmax_s(q_j . norm(s) / sqrt(n)), out_j = sum_s p * norm(s).
// Pass 1, blocks (state s, chunk ch of 256): part[s][ch][0] = the chunk's sum of squares, [1 + j] = its q_j . s.
__global__ void k_ares_dot(Ptrs st, const float * __restrict__ q, int nq, int n, float * __restrict__ part) {
    __shared__ float sh[5][4];
    const int s = blockIdx.x, ch = blockIdx.y, CH = gridDim.y, i = ch * 256 + threadIdx.x;
    float a[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (i < n) {
        const float v = st.p[s][i];
        a[0] = v * v;
#pragma unroll
        for (int j = 0; j < 4; ++j) if (j < nq) a[1 + j] = q[(int64_t) j * n + i] * v;
    }
    const int w = threadIdx.x >> 6, l = threadIdx.x & 63;
#pragma unroll
    for (int j = 0; j < 5; ++j) { a[j] = wave_sum(a[j]); if (l == 0) sh[j][w] = a[j]; }
    __syncthreads();
    if (threadIdx.x <= nq) {
        const int j = threadIdx.x;
        part[((int64_t) s * CH + ch) * 5 + j] = sh[j][0] + sh[j][1] + sh[j][2] + sh[j][3];
    }
}

// pass 2, blocks over n: each block sums the chunks (rms scale, logits q_j . norm(s) / sqrt(n)), redoes the softmax
// over the states (S <= 16), then the weighted sums
__global__ void k_ares_out(Ptrs st, int S, int CH, const float * __restrict__ part, int nq, int n, float eps, float * __restrict__ out) {
    __shared__ float wt[4][MAXS], lg[4][MAXS], scs[MAXS];
    const int t = threadIdx.x;
    if (t < S) {
        float a[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int ch = 0; ch < CH; ++ch)
            for (int j = 0; j <= nq; ++j) a[j] += part[((int64_t) t * CH + ch) * 5 + j];
        const float sc = rsqrtf(a[0] / n + eps);
        scs[t] = sc;
        for (int j = 0; j < nq; ++j) lg[j][t] = a[1 + j] * sc * rsqrtf((float) n);
    }
    __syncthreads();
    if (t < nq) {
        const int j = t;
        float m = -INFINITY;
        for (int s = 0; s < S; ++s) m = fmaxf(m, lg[j][s]);
        float z = 0.0f;
        for (int s = 0; s < S; ++s) { const float e = expf(lg[j][s] - m); wt[j][s] = e; z += e; }
        for (int s = 0; s < S; ++s) wt[j][s] = wt[j][s] / z * scs[s];
    }
    __syncthreads();
    const int i = blockIdx.x * 256 + t;
    if (i >= n) return;
    for (int j = 0; j < nq; ++j) {
        float a = 0.0f;
        for (int s = 0; s < S; ++s) a += wt[j][s] * st.p[s][i];
        out[(int64_t) j * n + i] = a;
    }
}

// the loop controls (up to 4 at once, c = blockIdx.y): g = down . [rms(x); rms(m)] (weightless, eps), then
// out = (1 - tanh(forget . g)) x + tanh(gain . g) m
struct Ctl { const float * x[4]; const float * m[4]; const float * down[4]; const float * gain[4]; const float * fgt[4]; float * out[4]; };

// pass 1, a block a (rank row, control): each block redoes the two norms (n floats each, from cache)
__global__ void k_ctl_down(Ctl t, int n, int R, float eps, float * __restrict__ cg) {
    __shared__ float sh[4][4];
    const int r = blockIdx.x, c = blockIdx.y;
    const float * x = t.x[c], * m = t.m[c], * w = t.down[c] + (int64_t) r * 2 * n;
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = threadIdx.x; i < n; i += 256) {
        const float xv = x[i], mv = m[i];
        a[0] += xv * xv; a[1] += mv * mv; a[2] += w[i] * xv; a[3] += w[n + i] * mv;
    }
    const int wv = threadIdx.x >> 6, l = threadIdx.x & 63;
#pragma unroll
    for (int j = 0; j < 4; ++j) { a[j] = wave_sum(a[j]); if (l == 0) sh[j][wv] = a[j]; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float s[4];
        for (int j = 0; j < 4; ++j) s[j] = sh[j][0] + sh[j][1] + sh[j][2] + sh[j][3];
        cg[c * R + r] = s[2] * rsqrtf(s[0] / n + eps) + s[3] * rsqrtf(s[1] / n + eps);
    }
}

// pass 2, threads over n: gain / forget rows [n][R] (R <= 128)
template <bool V4>
__global__ void k_ctl_out(Ctl t, int n, int R, const float * __restrict__ cg) {
    __shared__ float g[128];
    const int c = blockIdx.y;
    for (int r = threadIdx.x; r < R; r += 256) g[r] = cg[c * R + r];
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float * gw = t.gain[c] + (int64_t) i * R, * fw = t.fgt[c] + (int64_t) i * R;
    float a = 0.0f, f = 0.0f;
    if (V4) {   // R % 4 == 0 and 16-byte aligned rows: the same order, a quarter of the loads
        const float4 * g4 = (const float4 *) gw, * f4 = (const float4 *) fw;
        for (int r = 0; r < R / 4; ++r) {
            const float4 u = g4[r], v = f4[r];
            a += u.x * g[4 * r]; a += u.y * g[4 * r + 1]; a += u.z * g[4 * r + 2]; a += u.w * g[4 * r + 3];
            f += v.x * g[4 * r]; f += v.y * g[4 * r + 1]; f += v.z * g[4 * r + 2]; f += v.w * g[4 * r + 3];
        }
    } else {
        for (int r = 0; r < R; ++r) { a += gw[r] * g[r]; f += fw[r] * g[r]; }
    }
    const float x = t.x[c][i];
    t.out[c][i] = x - tanhf(f) * x + tanhf(a) * t.m[c][i];
}

// y[r] = sum_k W[r][k] x[k], fp32, a wave a row
__global__ void k_mv_f32(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int K, int N) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 6), l = threadIdx.x & 63;
    if (r >= N) return;
    const float * w = W + (int64_t) r * K;
    float a = 0.0f;
    for (int k = l; k < K; k += 64) a += w[k] * x[k];
    a = wave_sum(a);
    if (l == 0) y[r] = a;
}

// the same, a block a row (long rows: the router, the control down projections)
__global__ void k_mv_f32_blk(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int K) {
    __shared__ float sh[4];
    const float * w = W + (int64_t) blockIdx.x * K;
    float a = 0.0f;
    for (int k = threadIdx.x; k < K; k += 256) a += w[k] * x[k];
    a = block_sum<256>(a, sh);
    if (threadIdx.x == 0) y[blockIdx.x] = a;
}

// the short conv, one token: taps [C][4] (tap 3 the current token), state [3][C] the last 3 inputs (oldest first);
// dyn [heads][4] by lag (lag 0 current) shared by a head's channels; state shifts.
__device__ __forceinline__ float conv1(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ st, int C, int c,
                                       const float * __restrict__ d, float scale) {
    const float x0 = st[c], x1 = st[C + c], x2 = st[2 * C + c], x3 = x[c];
    float y = w[c * 4 + 0] * x0 + w[c * 4 + 1] * x1 + w[c * 4 + 2] * x2 + w[c * 4 + 3] * x3;
    if (d) y += d[0] * x3 + d[1] * x2 + d[2] * x1 + d[3] * x0;
    st[c] = x1; st[C + c] = x2; st[2 * C + c] = x3;
    return scale * (x3 + y);
}

// out = res + scale (x + conv + dyn) (res optional: the residual add fused)
__global__ void k_conv(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ st, int C,
                       const float * __restrict__ dyn, int heads, float scale, float * __restrict__ out, const float * __restrict__ res) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const float y = conv1(x, w, st, C, c, dyn ? dyn + (c / (C / heads)) * 4 : nullptr, scale);
    out[c] = res ? res[c] + y : y;
}

// 128 floats a block (2 waves): the sum of squares
__device__ __forceinline__ float sum128(float v, float * sh) {
    v = wave_sum(v);
    if ((threadIdx.x & 63) == 0) sh[threadIdx.x >> 6] = v;
    __syncthreads();
    return sh[0] + sh[1];
}

// K and V of one token, a block a (kv head, K or V), D = 128 threads: conv (+ dynamic taps), then K clip
// x thr / max(|x|, thr) or V rms norm, stored f16 into the cache row
__global__ void __launch_bounds__(128) k_kv(const float * __restrict__ kp, const float * __restrict__ vp, const float * __restrict__ wk,
        const float * __restrict__ wv, float * __restrict__ sk, float * __restrict__ sv, int HK, const float * __restrict__ dk,
        const float * __restrict__ dv, float scale, float thr, float eps, __half * __restrict__ kc, __half * __restrict__ vc) {
    __shared__ float sh[2];
    const bool isv = blockIdx.x >= HK;
    const int hk = isv ? blockIdx.x - HK : blockIdx.x, C = HK * 128, c = hk * 128 + threadIdx.x;
    const float * dyn = isv ? dv : dk;
    const float y = conv1(isv ? vp : kp, isv ? wv : wk, isv ? sv : sk, C, c, dyn ? dyn + hk * 4 : nullptr, scale);
    const float ss = sum128(y * y, sh);
    if (isv) vc[c] = __float2half(y * rsqrtf(ss / 128 + eps));
    else kc[c] = __float2half(y * (thr / fmaxf(sqrtf(ss), thr)));
}

// blocks < H: q head h (D = 128 threads): x q_clip -> x thr / max(|x|, thr) x tau, in place.
// blocks >= H: r of head h (nr <= 64 values) x rel_clip -> clip (rthr) x tau, then tbl[h][d] = sum_r bias[d][r] r_r, d < nd
__global__ void __launch_bounds__(128) k_qr(float * __restrict__ q, const float * __restrict__ qs, float thr, const float * __restrict__ rr,
        const float * __restrict__ rs, int nr, float rthr, float tau, const float * __restrict__ bias, int ext, int nd, float * __restrict__ tbl, int H) {
    __shared__ float sh[2], rv[64];
    const int t = threadIdx.x;
    if (blockIdx.x < H) {
        const int i = blockIdx.x * 128 + t;
        const float v = q[i] * qs[i];
        const float ss = sum128(v * v, sh);
        q[i] = v * (thr / fmaxf(sqrtf(ss), thr) * tau);
        return;
    }
    const int h = blockIdx.x - H;
    const float v = t < nr ? rr[h * nr + t] * rs[h * nr + t] : 0.0f;
    const float ss = sum128(v * v, sh);
    if (t < nr) rv[t] = v * (rthr / fmaxf(sqrtf(ss), rthr) * tau);
    __syncthreads();
    for (int d = t; d < nd; d += 128) {
        float a = 0.0f;
        for (int r = 0; r < nr; ++r) a += bias[(int64_t) d * nr + r] * rv[r];
        tbl[(int64_t) h * ext + d] = a;
    }
}

// decode attention, a block a q head, D = 128: 4 waves, a wave 16 keys at a time, 4 lanes a key (32 dims each);
// logits q.k scale + tbl[h][dist] (dist < ext), keys kp0 .. pos (row kp % ring, ring 0: kp), a sink logit sink[h]
// (value zero). Each 4-lane group keeps its own online softmax; groups, then waves, merge at the end.
__global__ void __launch_bounds__(256) k_attn(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int HK, int gqa, int pos, int kp0, int ring, const float * __restrict__ tbl, int ext, const float * __restrict__ sink,
        float scale, const float * __restrict__ gate, float * __restrict__ o) {
    constexpr int D = 128, DL = 32;
    __shared__ float sm[4], sl[4], sa[4][D];
    const int h = blockIdx.x, hk = h / gqa, w = threadIdx.x >> 6, l = threadIdx.x & 63, g = l >> 2, part = l & 3;
    float qr[DL], acc[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) { qr[i] = q[h * D + part * DL + i]; acc[i] = 0.0f; }
    float m = -INFINITY, z = 0.0f;
    for (int kp = kp0 + w * 16 + g; kp <= pos; kp += 64) {
        const int64_t row = ((int64_t) (ring ? kp % ring : kp) * HK + hk) * D + part * DL;
        const uint4 * kr = (const uint4 *) (kc + row);
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 u = kr[c];
            const __half2 * hh = (const __half2 *) &u;
#pragma unroll
            for (int t = 0; t < 4; ++t) { const float2 f = __half22float2(hh[t]); s += qr[c * 8 + 2 * t] * f.x + qr[c * 8 + 2 * t + 1] * f.y; }
        }
        s += __shfl_xor(s, 1, 64);
        s += __shfl_xor(s, 2, 64);
        s *= scale;
        const int dist = pos - kp;
        if (dist < ext) s += tbl[(int64_t) h * ext + dist];
        const float mn = fmaxf(m, s), cf = expf(m - mn), e = expf(s - mn);
        z = z * cf + e; m = mn;
        const uint4 * vr = (const uint4 *) (vc + row);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 u = vr[c];
            const __half2 * hh = (const __half2 *) &u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const float2 f = __half22float2(hh[t]);
                acc[c * 8 + 2 * t] = acc[c * 8 + 2 * t] * cf + e * f.x;
                acc[c * 8 + 2 * t + 1] = acc[c * 8 + 2 * t + 1] * cf + e * f.y;
            }
        }
    }
    // merge the 16 groups of the wave (lanes with the same part)
    float M = m;
#pragma unroll
    for (int o2 = 4; o2 < 64; o2 <<= 1) M = fmaxf(M, __shfl_xor(M, o2, 64));
    const float cf = m == -INFINITY ? 0.0f : expf(m - M);
    z *= cf;
#pragma unroll
    for (int i = 0; i < DL; ++i) acc[i] *= cf;
#pragma unroll
    for (int o2 = 4; o2 < 64; o2 <<= 1) {
        z += __shfl_xor(z, o2, 64);
#pragma unroll
        for (int i = 0; i < DL; ++i) acc[i] += __shfl_xor(acc[i], o2, 64);
    }
    if (l < 4) {
        if (l == 0) { sm[w] = M; sl[w] = z; }
#pragma unroll
        for (int i = 0; i < DL; ++i) sa[w][part * DL + i] = acc[i];
    }
    __syncthreads();
    if (threadIdx.x < D) {
        const int d = threadIdx.x;
        float Mx = sink[h];
        for (int i = 0; i < 4; ++i) Mx = fmaxf(Mx, sm[i]);
        float Z = expf(sink[h] - Mx), b = 0.0f;
        for (int i = 0; i < 4; ++i) {
            if (sm[i] == -INFINITY) continue;
            const float c = expf(sm[i] - Mx);
            Z += sl[i] * c; b += sa[i][d] * c;
        }
        o[h * D + d] = b / Z * (1.0f / (1.0f + expf(-gate[h * D + d])));   // the output gate, sigmoid
    }
}

// router: s = sigmoid(l); the K largest s + b (ties: lower id), in that order; weights s / (sum + 1e-20) * scale.
// A block of 256 (n <= 256): each expert counts the keys ranked above it.
__global__ void __launch_bounds__(256) k_route(const float * __restrict__ lg, const float * __restrict__ b, int n, int K, float scale,
                                               int * __restrict__ ids, float * __restrict__ wts) {
    __shared__ float ks[256], pw[32];
    __shared__ int pid[32];
    const int e = threadIdx.x;
    const float sv = e < n ? 1.0f / (1.0f + expf(-lg[e])) : 0.0f;
    const float key = e < n ? sv + (b ? b[e] : 0.0f) : -INFINITY;
    ks[e] = key;
    __syncthreads();
    if (e < n) {
        int rank = 0;
        for (int j = 0; j < n; ++j) { const float kj = ks[j]; rank += kj > key || (kj == key && j < e); }
        if (rank < K) { pid[rank] = e; pw[rank] = sv; }
    }
    __syncthreads();
    if (e == 0) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += pw[k];
        for (int k = 0; k < K; ++k) { ids[k] = pid[k]; wts[k] = pw[k] / (sum + 1e-20f) * scale; }
    }
}

// SiTU for slot z = blockIdx.y: h = cg tanh(g / cg) sigmoid(g) * cu tanh(u / cu), g and u (rows [0, F) and [F, 2F)
// of the slot's gate_up output) times the expert's scale (sc[ids[z]], none: 1), written as q8_1 rows of F (h: fp32 too)
__global__ void k_situ(const float * __restrict__ gu, int F, const int * __restrict__ ids, const float * __restrict__ sc, float cg, float cu,
                       float * __restrict__ h, Q8B * __restrict__ hq) {
    const int i = blockIdx.x * 256 + threadIdx.x, z = blockIdx.y;
    if (i >= F) return;   // F % 32 == 0
    const float s = sc ? sc[ids[z]] : 1.0f;
    const float g = gu[(int64_t) z * 2 * F + i] * s, u = gu[(int64_t) z * 2 * F + F + i] * s;
    const float v = cg * tanhf(g / cg) / (1.0f + expf(-g)) * cu * tanhf(u / cu);
    if (h) h[(int64_t) z * F + i] = v;
    q8_store(v, hq + (int64_t) z * (F / 32), i);
}

// out = sum over the slots, in slot order, of (w[z] * sc[ids[z]]) * dn[z]. (Fusing the ffn post conv in here
// changed the results in the last bits, cause not found; kept separate so the arithmetic stays that of k_conv.)
__global__ void k_moe_sum(const float * __restrict__ dn, int K, int n, const int * __restrict__ ids, const float * __restrict__ w,
                          const float * __restrict__ sc, float * __restrict__ out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float a = 0.0f;
    for (int z = 0; z < K; ++z) a += (w[z] * (sc ? sc[ids[z]] : 1.0f)) * dn[(int64_t) z * n + i];
    out[i] = a;
}

__global__ void k_softcap(float * __restrict__ x, int n, float cap) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

inline unsigned nb(int64_t n) { return (unsigned) ((n + 255) / 256); }

} // namespace

Inkling::Inkling(const GGUFFile & f, const InklingConfig & c, const InkOptions & o) : f_(f), c_(c), o_(o) {
    if (c.head_dim != 128) throw std::runtime_error("inkling: head_dim 128 only");
    if (c.l_cache != 4) throw std::runtime_error("inkling: short conv of 4 taps only");
    G9_CK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
    auto has = [](const std::string & n, const char * s) { return n.find(s) != std::string::npos; };
    w_.load(f,
        [&](const TensorInfo & t) {
            const std::string & n = t.name;
            if (n == "output.weight") return true;
            for (const char * s : {".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight", ".attn_gate.weight",
                                   // attn_rel / attn_sink_proj / attn_{k,v}_conv_proj (BF16, 24-384 rows): fp32 arrays,
                                   // the block-per-row kernel (the v4 kernel had too few row groups for them)
                                   "_exps.weight"})
                if (has(n, s)) return true;
            return false;
        },
        [&](const TensorInfo & t) { return t.name == "token_embd.weight"; });
    emb_ = &f.at("token_embd.weight");
    // the visits: blocks before the core once, the core loop_count times, the rest once
    std::vector<int> order;
    for (int b = 0; b < c.loop_start; ++b) order.push_back(b);
    for (int p = 0; p < c.loop_count; ++p) for (int b = c.loop_start; b < c.loop_end; ++b) order.push_back(b);
    for (int b = c.loop_end; b < c.n_block; ++b) order.push_back(b);
    if ((int) order.size() != c.n_eval) throw std::runtime_error("inkling: visit count");
    const int HK = c.n_head_kv[0], D = c.head_dim;
    for (int b = 0; b < c.n_block; ++b)
        if (c.n_head_kv[b] != HK || c.n_head[b] != c.n_head[0]) throw std::runtime_error("inkling: per-block head counts differ");
    const int CK = HK * D, E = c.n_embd;
    vis_.resize(order.size());
    for (size_t i = 0; i < order.size(); ++i) {
        Visit & v = vis_[i];
        v.block = order[i]; v.swa = c.is_swa[v.block];
        v.kv_rows = v.swa ? std::min(o.n_ctx, c.n_swa) : o.n_ctx;
        v.k.alloc((size_t) v.kv_rows * CK * 2); v.v.alloc((size_t) v.kv_rows * CK * 2);
        v.conv.alloc((size_t) 3 * (2 * CK + 2 * E) * 4);
    }
    const int H = c.n_head[0], CQ = H * D, F = c.expert_ff;
    const size_t mx = (size_t) std::max({CQ, 2 * E, 2 * F, E});
    for (DevBuf * b : {&inp_, &xm_, &moe_, &att_, &ao_, &gate_, &q_, &ctl_})
        b->alloc(mx * 4);
    const int KU = c.n_expert_used;   // the expert slots: gate_up out [KU][2F], SiTU [KU][F] (+ q8_1), down out [KU][E]
    if (F % QK8) throw std::runtime_error("inkling: expert_ff % 32");
    hh_.alloc((size_t) KU * F * 4); dn_.alloc((size_t) KU * E * 4); q8h_.alloc(q8_bytes((int64_t) KU * F) + 64);
    in3_.alloc(3 * mx * 4); xn3_.alloc(3 * mx * 4); msg_.alloc(4 * (size_t) E * 4);
    kc_.alloc((size_t) CK * 4); vc_.alloc((size_t) CK * 4);
    rr_.alloc((size_t) H * c.rel_length * 4); sink_.alloc((size_t) H * 4);
    dk_.alloc((size_t) 4 * HK * 4); dv_.alloc((size_t) 4 * HK * 4);
    tbl_.alloc((size_t) H * std::max(c.rel_extent, c.n_swa) * 4);
    cg_.alloc((size_t) 4 * std::max(c.gate_rank, 1) * 4);   // up to 4 controls at once
    gu_.alloc((size_t) KU * 2 * F * 4);
    route_.alloc((size_t) c.n_expert * 4); sel_.alloc(64 * 4);
    logit_.alloc((size_t) c.n_vocab * 4);
    pool_rows_ = 2 * c.n_eval + 8;   // per visit: its input and its post-attention stream; prelude h, bank outputs, output
    pool_.alloc((size_t) pool_rows_ * E * 4);
    ares_.alloc((size_t) MAXS * nb(E) * 5 * 4);
    q8_.alloc(q8_bytes(mx) + 64);
    q8n_.alloc(3 * q8_bytes(E) + 64); ctl3_.alloc((size_t) 3 * E * 4);
    hrow_.resize(E);
    reset();
}

Inkling::~Inkling() { if (st_) (void) hipStreamDestroy(st_); }

void Inkling::reset() {
    for (Visit & v : vis_) G9_CK(hipMemsetAsync(v.conv.p, 0, v.conv.n, st_));
    n_past_ = 0;
}

float * Inkling::pool_new() {
    if (pool_n_ >= pool_rows_) throw std::runtime_error("inkling: block state pool full");
    return pool_.as<float>() + (size_t) pool_n_++ * c_.n_embd;
}

void Inkling::attn_res(const std::vector<const float *> & states, const float * q, int nq, float * out) {
    if (states.size() > MAXS || nq > 4) throw std::runtime_error("inkling: attn_res sizes");
    Ptrs ps{};
    for (size_t i = 0; i < states.size(); ++i) ps.p[i] = states[i];
    const int S = (int) states.size(), n = c_.n_embd;
    const int CH = (int) nb(n);
    k_ares_dot<<<dim3(S, CH), 256, 0, st_>>>(ps, q, nq, n, ares_.as<float>());
    k_ares_out<<<CH, 256, 0, st_>>>(ps, S, CH, ares_.as<float>(), nq, n, 1e-6f, out);
}

void Inkling::mvd(const float * W, int K, int N, const float * x, float * out) {
    if (K >= 1024) k_mv_f32_blk<<<N, 256, 0, st_>>>(W, x, out, K);
    else k_mv_f32<<<(N + 3) / 4, 256, 0, st_>>>(W, x, out, K, N);
}

void Inkling::control(int nc, const float * const * x, const float * const * msg, const std::string * pre, float * const * out) {
    const int E = c_.n_embd, R = c_.gate_rank;
    if (nc > 4 || R > 128) throw std::runtime_error("inkling: control sizes");
    Ctl t{};
    for (int c = 0; c < nc; ++c) {
        t.x[c] = x[c]; t.m[c] = msg[c]; t.out[c] = out[c];
        t.down[c] = V(pre[c] + "down.weight"); t.gain[c] = V(pre[c] + "gain.weight"); t.fgt[c] = V(pre[c] + "forget.weight");
    }
    k_ctl_down<<<dim3(R, nc), 256, 0, st_>>>(t, E, R, 1e-6f, cg_.as<float>());
    bool v4 = R % 4 == 0;
    for (int c = 0; c < nc; ++c) v4 = v4 && (uintptr_t) t.gain[c] % 16 == 0 && (uintptr_t) t.fgt[c] % 16 == 0;
    if (v4) k_ctl_out<true><<<dim3(nb(E), nc), 256, 0, st_>>>(t, E, R, cg_.as<float>());
    else k_ctl_out<false><<<dim3(nb(E), nc), 256, 0, st_>>>(t, E, R, cg_.as<float>());
}

void Inkling::mvq(const DevMat & W, const float * x, const void * xq, float * out) {
    if (!W.quant()) { mv_f32(W, 0, x, W.L.K, out, W.L.N, 1, st_); return; }
    mv_q8(W, 0, xq, W.L.K / QK8, out, W.L.N, 1, st_);
}

void Inkling::rms_q8(int nr, const float * const * x, const float * const * w, float * y, void * yq) {
    const int E = c_.n_embd;
    RmsRows r{};
    for (int j = 0; j < nr; ++j) { r.x[j] = x[j]; r.w[j] = w[j]; r.y[j] = y + (size_t) j * E; r.q[j] = (Q8B *) yq + (size_t) j * (E / QK8); }
    k_rms_q8<<<dim3(nb(E), nr), 256, 0, st_>>>(r, E, c_.eps);
}

void Inkling::mvx(const DevMat & W, int64_t e, const float * x, float * out) {
    const int64_t K = W.L.K;
    if (!W.quant()) { mv_f32(W, e, x, K, out, W.L.N, 1, st_); return; }
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, K, 1, st_); q8_src_ = x; }
    mv_q8(W, e, q8_.p, K / QK8, out, W.L.N, 1, st_);
}

void Inkling::conv(const float * x, const float * w, float * st, int C, const float * dyn, int heads, float * out, const float * res) {
    const float scale = 1.0f / sqrtf((dyn ? 2.0f : 1.0f) * c_.l_cache + 1.0f);
    k_conv<<<nb(C), 256, 0, st_>>>(x, w, st, C, dyn, heads, scale, out, res);
}

void Inkling::moe(int blk, const float * x, const void * xq, float * cst, const float * res, float * out) {
    const InklingConfig & c = c_;
    const std::string p = "blk." + std::to_string(blk) + ".";
    const int E = c.n_embd, F = c.expert_ff, K = c.n_expert_used;
    mvd(V(p + "ffn_gate_inp.weight"), E, c.n_expert, x, route_.as<float>());
    int * ids = sel_.as<int>();
    float * wts = (float *) (sel_.as<int>() + 32);
    if (c.n_expert > 256 || K > 32) throw std::runtime_error("inkling: router sizes");
    k_route<<<1, 256, 0, st_>>>(route_.as<float>(), Vf(p + "exp_probs_b.bias"), c.n_expert, K, c.expert_weights_scale, ids, wts);
    // the K experts at once, their ids read on the device (no host sync)
    const DevMat & Wgu = M(p + "ffn_gate_up_exps.weight");
    const DevMat & Wdn = M(p + "ffn_down_exps.weight");
    if (!Wgu.quant() || !Wdn.quant()) throw std::runtime_error("inkling: float expert matrices not supported");
    if (!mv_q8_ids(Wgu, ids, K, xq, 0, gu_.as<float>(), 2 * F, st_)) throw std::runtime_error("inkling: no grouped kernel for gate_up");
    static const bool check = getenv("G9_INK_CHECK") != nullptr;   // debug: grouped vs one expert a launch
    if (check && n_past_ == 0) {
        int hid[32];
        std::vector<float> a((size_t) 2 * F), bref((size_t) 2 * F);
        DevBuf t((size_t) 2 * F * 4);
        G9_CK(hipMemcpyAsync(hid, ids, (size_t) K * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        for (int z = 0; z < K; ++z) {
            mv_q8(Wgu, hid[z], xq, E / QK8, t.as<float>(), 2 * F, 1, st_);
            G9_CK(hipMemcpyAsync(bref.data(), t.p, (size_t) 2 * F * 4, hipMemcpyDeviceToHost, st_));
            G9_CK(hipMemcpyAsync(a.data(), gu_.as<float>() + (size_t) z * 2 * F, (size_t) 2 * F * 4, hipMemcpyDeviceToHost, st_));
            G9_CK(hipStreamSynchronize(st_));
            float md = 0, mr = 0;
            for (int i = 0; i < 2 * F; ++i) { md = fmaxf(md, fabsf(a[i] - bref[i])); mr = fmaxf(mr, fabsf(bref[i])); }
            fprintf(stderr, "check blk %d slot %d expert %d (%s %s): gate_up max diff %g (max %g)\n", blk, z, hid[z], ggml_type_name(Wgu.L.type),
                    Wgu.L.row ? "row" : "v4", md, mr);
        }
    }
    k_situ<<<dim3(nb(F), K), 256, 0, st_>>>(gu_.as<float>(), F, ids, Vf(p + "ffn_gate_up_exps.scale"), c.situ_beta, c.situ_linear_beta,
                                           check ? hh_.as<float>() : nullptr, (Q8B *) q8h_.p);
    if (!mv_q8_ids(Wdn, ids, K, q8h_.p, F / QK8, dn_.as<float>(), E, st_)) throw std::runtime_error("inkling: no grouped kernel for down");
    if (check && n_past_ == 0) {
        int hid[32];
        std::vector<float> a(E), bref(E);
        DevBuf t((size_t) E * 4), tq(q8_bytes(F) + 64);
        G9_CK(hipMemcpyAsync(hid, ids, (size_t) K * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        for (int z = 0; z < K; ++z) {
            quantize_q8_1(hh_.as<float>() + (size_t) z * F, tq.p, F, 1, st_);
            mv_q8(Wdn, hid[z], tq.p, F / QK8, t.as<float>(), E, 1, st_);
            G9_CK(hipMemcpyAsync(bref.data(), t.p, (size_t) E * 4, hipMemcpyDeviceToHost, st_));
            G9_CK(hipMemcpyAsync(a.data(), dn_.as<float>() + (size_t) z * E, (size_t) E * 4, hipMemcpyDeviceToHost, st_));
            G9_CK(hipStreamSynchronize(st_));
            float md = 0, mr = 0;
            for (int i = 0; i < E; ++i) { md = fmaxf(md, fabsf(a[i] - bref[i])); mr = fmaxf(mr, fabsf(bref[i])); }
            fprintf(stderr, "check blk %d slot %d expert %d (%s): down max diff %g (max %g)\n", blk, z, hid[z], ggml_type_name(Wdn.L.type), md, mr);
        }
    }
    k_moe_sum<<<nb(E), 256, 0, st_>>>(dn_.as<float>(), K, E, ids, wts, Vf(p + "ffn_down_exps.scale"), moe_.as<float>());
    conv(moe_.as<float>(), V(p + "ffn_post_conv.weight"), cst, E, nullptr, 1, out, res);
}

// one visit: the stream curp_ in and out (pool rows). blocks_ / the pool are managed by decode().

void Inkling::layer(int vi, const float * const * msgs) {
    const InklingConfig & c = c_;
    Visit & vs = vis_[vi];
    const int b = vs.block, E = c.n_embd, H = c.n_head[b], HK = c.n_head_kv[b], D = c.head_dim, CQ = H * D, CK = HK * D;
    const std::string p = "blk." + std::to_string(b) + ".";
    std::vector<const float *> & blocks = blocks_;
    q8_src_ = nullptr;   // the input buffers below are rewritten each visit
    const float * inp = curp_;   // inpSA: a pool row, never rewritten this token (it may become a block state)
    // attention inputs
    const float * in[3] = {inp, inp, inp};
    float * in3 = in3_.as<float>();
    if (b > 0) {
        const int nq = vs.swa ? 1 : 3;
        std::vector<const float *> st = blocks; st.push_back(inp);
        attn_res(st, V(p + "attn_res_query.weight"), nq, in3);
        for (int j = 0; j < 3; ++j) in[j] = in3 + (size_t) (vs.swa ? 0 : j) * E;
    }
    float * xn = xn3_.as<float>();
    if (msgs) {
        // q, k, v controls in one launch pair, into xn (the norms below run in place there)
        const std::string pre[3] = {p + "loop_q_ctrl_", p + "loop_k_ctrl_", p + "loop_v_ctrl_"};
        float * cx = ctl3_.as<float>();   // not xn: the multi-block norms below must not run in place
        float * outs[3] = {cx, cx + E, cx + 2 * E};
        control(3, in, msgs, pre, outs);
        for (int j = 0; j < 3; ++j) in[j] = outs[j];
    }
    // the norms, fp32 (for the fp32 projections) and q8_1 (for the quantized ones), one launch
    const int nr = vs.swa && !msgs ? 1 : 3;
    const float * nw[3];
    if (vs.swa) nw[0] = nw[1] = nw[2] = V(p + "attn_norm.weight");
    else { nw[0] = V(p + "attn_q_inp_norm.weight"); nw[1] = V(p + "attn_k_inp_norm.weight"); nw[2] = V(p + "attn_v_inp_norm.weight"); }
    rms_q8(nr, in, nw, xn, q8n_.p);
    const size_t qr = (size_t) (E / QK8) * Q8_BYTES;   // q8_1 bytes a row
    const float * xq = xn, * xk = nr == 3 ? xn + E : xn, * xv = nr == 3 ? xn + 2 * E : xn;
    const char * qb = (const char *) q8n_.p;
    const void * qq = qb, * qk = nr == 3 ? qb + qr : qb, * qv = nr == 3 ? qb + 2 * qr : qb;
    // projections
    float * q = q_.as<float>(), * rr = rr_.as<float>();
    if (c.rel_length > 64 || D != 128) throw std::runtime_error("inkling: k_qr / k_kv sizes");
    mvq(M(p + "attn_q.weight"), xq, qq, q);
    mvd(V(p + "attn_rel.weight"), E, H * c.rel_length, xq, rr);
    mvq(M(p + "attn_gate.weight"), xq, qq, gate_.as<float>());
    mvd(V(p + "attn_sink_proj.weight"), E, H, xq, sink_.as<float>());
    mvq(M(p + "attn_k.weight"), xk, qk, kc_.as<float>());
    mvq(M(p + "attn_v.weight"), xv, qv, vc_.as<float>());
    const float * dk = nullptr, * dv = nullptr;
    if (!vs.swa) {
        mvd(V(p + "attn_k_conv_proj.weight"), E, c.l_cache * HK, xk, dk_.as<float>()); dk = dk_.as<float>();
        mvd(V(p + "attn_v_conv_proj.weight"), E, c.l_cache * HK, xv, dv_.as<float>()); dv = dv_.as<float>();
    }
    // the conv states live in separate [3][C] slabs: k | v | attn out | ffn out
    float * cs = vs.conv.as<float>();
    float * sk = cs, * sv = cs + 3 * CK, * sa = cs + 6 * CK, * sf = cs + 6 * CK + 3 * E;
    const int pos = n_past_;
    const float tau = vs.swa ? 1.0f : 1.0f + c.log_scale_alpha * logf(fmaxf(1.0f, (float) (pos + 1) / (float) c.log_scale_floor));
    const int ext = vs.swa ? c.n_swa : c.rel_extent;
    const int row = vs.swa ? pos % vs.kv_rows : pos;
    if (!vs.swa && pos >= vs.kv_rows) throw std::runtime_error("inkling: context full");
    // K / V: conv (+ dynamic taps), K clip / V rms norm, into the f16 cache; q clip (x tau); r clip (x tau) + the table
    const float cscale = 1.0f / sqrtf((dk ? 2.0f : 1.0f) * c.l_cache + 1.0f);
    k_kv<<<2 * HK, 128, 0, st_>>>(kc_.as<float>(), vc_.as<float>(), V(p + "attn_k_conv.weight"), V(p + "attn_v_conv.weight"), sk, sv, HK, dk, dv,
                                  cscale, c.qk_clip, c.eps, vs.k.as<__half>() + (size_t) row * CK, vs.v.as<__half>() + (size_t) row * CK);
    k_qr<<<2 * H, 128, 0, st_>>>(q, V(p + "attn_q_clip.weight"), c.qk_clip, rr, V(p + "attn_rel_clip.weight"), c.rel_length, c.rel_clip, tau,
                                 V(p + "attn_rel_bias.weight"), ext, std::min(ext, pos + 1), tbl_.as<float>(), H);
    const int kp0 = vs.swa ? std::max(0, pos - c.n_swa + 1) : 0;
    k_attn<<<H, 256, 0, st_>>>(q, vs.k.as<__half>(), vs.v.as<__half>(), HK, H / HK, pos, kp0, vs.swa ? vs.kv_rows : 0,
                               tbl_.as<float>(), ext, sink_.as<float>(), 1.0f / sqrtf((float) D), gate_.as<float>(), att_.as<float>());
    mvx(M(p + "attn_output.weight"), 0, att_.as<float>(), ao_.as<float>());
    // post conv + residual: a block's first layer restarts the stream (its input joins the blocks)
    const bool restart = b % c.attn_res_block == 0;
    if (restart) blocks.push_back(inp);
    float * rk = pool_new();
    conv(ao_.as<float>(), V(p + "attn_post_conv.weight"), sa, E, nullptr, 1, rk, restart ? nullptr : inp);
    // MoE
    std::vector<const float *> st = blocks; st.push_back(rk);
    float * mi = xm_.as<float>();
    attn_res(st, V(p + "ffn_res_query.weight"), 1, mi);
    if (msgs) {
        const std::string pre = p + "loop_ffn_ctrl_";
        const float * xs[1] = {mi}, * ms[1] = {msgs[3]};
        float * os[1] = {ctl_.as<float>()};
        control(1, xs, ms, &pre, os);
        mi = ctl_.as<float>();
    }
    float * xf = inp_.as<float>();
    const float * mis[1] = {mi}, * fw[1] = {V(p + "ffn_norm.weight")};
    rms_q8(1, mis, fw, xf, q8n_.p);
    float * out = pool_new();
    moe(b, xf, q8n_.p, sf, rk, out);   // out = rk + post conv (moe)
    curp_ = out;
}

const float * Inkling::decode(int token) {
    const InklingConfig & c = c_;
    const int E = c.n_embd;
    if (n_past_ >= o_.n_ctx) throw std::runtime_error("inkling: context full");
    embed_row(f_, *emb_, token, hrow_.data());
    G9_CK(hipMemcpyAsync(inp_.p, hrow_.data(), (size_t) E * 4, hipMemcpyHostToDevice, st_));
    pool_n_ = 0;
    float * h0 = pool_new();
    k_rms<<<1, 256, 0, st_>>>(inp_.as<float>(), V("token_embd_norm.weight"), h0, E, c.eps);
    curp_ = h0;
    std::vector<const float *> & blocks = blocks_;
    blocks.clear();
    int vi = 0;
    for (int b = 0; b < c.loop_start; ++b) layer(vi++, nullptr);
    if (c.loop_count > 1 || c.loop_start < c.loop_end) {
        const float * pre_h = curp_;   // pool rows are written once a token: pointers, no copies
        const std::vector<const float *> pre_blocks = blocks;
        std::vector<const float *> bank; const float * last = nullptr;
        for (int pass = 0; pass < c.loop_count; ++pass) {
            if (pass > 0) {
                bank.assign(blocks.begin() + pre_blocks.size() + 1, blocks.end());
                last = curp_;
                curp_ = pre_h;
                blocks = pre_blocks;
            }
            for (int b = c.loop_start; b < c.loop_end; ++b) {
                if (pass == 0) { layer(vi++, nullptr); continue; }
                std::vector<const float *> st = bank; st.push_back(last);
                float * m = msg_.as<float>();   // 4 messages: q, k, v, ffn
                attn_res(st, V("blk." + std::to_string(b) + ".loop_msg_query.weight"), 4, m);
                const float * msgs[4] = {m, m + E, m + 2 * E, m + 3 * E};
                layer(vi++, msgs);
            }
        }
    }
    for (int b = c.loop_end; b < c.n_block; ++b) layer(vi++, nullptr);
    // output
    std::vector<const float *> st = blocks; st.push_back(curp_);
    attn_res(st, V("output_res_query.weight"), 1, xm_.as<float>());
    {
        const float * xs[1] = {xm_.as<float>()}, * ow[1] = {V("output_norm.weight")};
        rms_q8(1, xs, ow, inp_.as<float>(), q8n_.p);
    }
    mvq(M("output.weight"), inp_.as<float>(), q8n_.p, logit_.as<float>());
    k_softcap<<<nb(c.n_vocab), 256, 0, st_>>>(logit_.as<float>(), c.n_vocab, c.softcap);
    ++n_past_;
    q8_src_ = nullptr;
    return logit_.as<float>();
}

void Inkling::logits_to_host(float * out) const {
    G9_CK(hipMemcpyAsync(out, logit_.p, (size_t) c_.n_vocab_unpadded * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
}

} // namespace g9
