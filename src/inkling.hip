// Inkling 2 Mini plain decode graph (see inkling.h). First version: correctness against the llama.cpp KLD reference;
// one launch per op and per expert, the expert ids read back to the host once a layer.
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

constexpr int MAXS = 16;
struct Ptrs { const float * p[MAXS]; };

// attention residual over the depth: states s (S of them, n floats) each RMS-normed (no weight), for each of nq
// queries q_j: softmax_s(q_j . norm(s) / sqrt(n)), out_j = sum_s p * norm(s). One block.
__global__ void k_attn_res(Ptrs st, int S, const float * __restrict__ q, int nq, int n, float eps, float * __restrict__ out) {
    __shared__ float sh[4], sc[MAXS], p[4][MAXS];
    for (int s = 0; s < S; ++s) {
        float a = 0.0f;
        for (int i = threadIdx.x; i < n; i += 256) a += st.p[s][i] * st.p[s][i];
        a = block_sum<256>(a, sh);
        if (threadIdx.x == 0) sc[s] = rsqrtf(a / n + eps);
    }
    __syncthreads();
    const float inv = rsqrtf((float) n);
    for (int j = 0; j < nq; ++j)
        for (int s = 0; s < S; ++s) {
            float a = 0.0f;
            for (int i = threadIdx.x; i < n; i += 256) a += q[(int64_t) j * n + i] * st.p[s][i];
            a = block_sum<256>(a, sh);
            if (threadIdx.x == 0) p[j][s] = a * sc[s] * inv;
        }
    __syncthreads();
    if (threadIdx.x < nq) {
        const int j = threadIdx.x;
        float m = -INFINITY;
        for (int s = 0; s < S; ++s) m = fmaxf(m, p[j][s]);
        float z = 0.0f;
        for (int s = 0; s < S; ++s) { p[j][s] = expf(p[j][s] - m); z += p[j][s]; }
        for (int s = 0; s < S; ++s) p[j][s] /= z;
    }
    __syncthreads();
    for (int j = 0; j < nq; ++j)
        for (int i = threadIdx.x; i < n; i += 256) {
            float a = 0.0f;
            for (int s = 0; s < S; ++s) a += p[j][s] * sc[s] * st.p[s][i];
            out[(int64_t) j * n + i] = a;
        }
}

// cat = [rms(x); rms(m)] (weightless, eps)
__global__ void k_cat_rms(const float * __restrict__ x, const float * __restrict__ m, float * __restrict__ cat, int n, float eps) {
    __shared__ float sh[4];
    const float * a = blockIdx.x ? m : x;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) s += a[i] * a[i];
    s = block_sum<256>(s, sh);
    const float sc = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) cat[(int64_t) blockIdx.x * n + i] = a[i] * sc;
}

// out = (1 - tanh(f)) x + tanh(g) m
__global__ void k_control(const float * __restrict__ x, const float * __restrict__ m, const float * __restrict__ g,
                          const float * __restrict__ f, float * __restrict__ out, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = x[i] - tanhf(f[i]) * x[i] + tanhf(g[i]) * m[i];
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

// the short conv, one token: taps [C][4] (tap 3 the current token), state [3][C] the last 3 inputs (oldest first);
// dyn [heads][4] by lag (lag 0 current) shared by a head's channels; out = scale (x + conv + dyn); state shifts
__global__ void k_conv(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ st, int C,
                       const float * __restrict__ dyn, int heads, float scale, float * __restrict__ out) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const float x0 = st[c], x1 = st[C + c], x2 = st[2 * C + c], x3 = x[c];
    float y = w[c * 4 + 0] * x0 + w[c * 4 + 1] * x1 + w[c * 4 + 2] * x2 + w[c * 4 + 3] * x3;
    if (dyn) {
        const float * d = dyn + (c / (C / heads)) * 4;
        y += d[0] * x3 + d[1] * x2 + d[2] * x1 + d[3] * x0;
    }
    out[c] = scale * (x3 + y);
    st[c] = x1; st[C + c] = x2; st[2 * C + c] = x3;
}

// a row of dim floats per block: x = x * s (s per row, optional) -> x * thr / max(|x|, thr) * mul (ggml l2_norm + scale)
__global__ void k_clip(float * __restrict__ x, const float * __restrict__ s, int dim, float thr, float mul) {
    __shared__ float sh[2];
    float * r = x + (int64_t) blockIdx.x * dim;
    const float * sr = s ? s + (int64_t) blockIdx.x * dim : nullptr;
    float a = 0.0f;
    for (int i = threadIdx.x; i < dim; i += 128) { const float v = sr ? r[i] * sr[i] : r[i]; a += v * v; }
    a = wave_sum(a);
    if ((threadIdx.x & 63) == 0) sh[threadIdx.x >> 6] = a;
    __syncthreads();
    const float f = thr / fmaxf(sqrtf(sh[0] + sh[1]), thr) * mul;
    for (int i = threadIdx.x; i < dim; i += 128) r[i] = (sr ? r[i] * sr[i] : r[i]) * f;
}

// tbl[h][d] = sum_r bias[d][r] R[h][r], d < ext
__global__ void k_reltab(const float * __restrict__ bias, const float * __restrict__ R, int nr, int ext, float * __restrict__ tbl) {
    const int h = blockIdx.x;
    for (int d = threadIdx.x; d < ext; d += 256) {
        float a = 0.0f;
        for (int r = 0; r < nr; ++r) a += bias[(int64_t) d * nr + r] * R[h * nr + r];
        tbl[(int64_t) h * ext + d] = a;
    }
}

__global__ void k_store_kv(const float * __restrict__ k, const float * __restrict__ v, __half * __restrict__ kc, __half * __restrict__ vc, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) { kc[i] = __float2half(k[i]); vc[i] = __float2half(v[i]); }
}

// decode attention, a block a q head (4 waves split the keys, lanes 2 dims each, D = 128): logits q.k scale +
// tbl[h][dist] (dist < ext), keys kp0 .. pos (row kp % ring, ring 0: kp), a sink logit sink[h] (value zero)
__global__ void __launch_bounds__(256) k_attn(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int HK, int gqa, int pos, int kp0, int ring, const float * __restrict__ tbl, int ext, const float * __restrict__ sink,
        float scale, float * __restrict__ o) {
    constexpr int D = 128;
    __shared__ float sm[4], sl[4], sa[4][D];
    const int h = blockIdx.x, hk = h / gqa, w = threadIdx.x >> 6, l = threadIdx.x & 63;
    const float q0 = q[h * D + 2 * l], q1 = q[h * D + 2 * l + 1];
    float m = -INFINITY, z = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (int kp = kp0 + w; kp <= pos; kp += 4) {
        const int64_t row = ((int64_t) (ring ? kp % ring : kp) * HK + hk) * D;
        const __half2 kk = *(const __half2 *) (kc + row + 2 * l), vv = *(const __half2 *) (vc + row + 2 * l);
        float s = wave_sum(q0 * __low2float(kk) + q1 * __high2float(kk)) * scale;
        const int dist = pos - kp;
        if (dist < ext) s += tbl[(int64_t) h * ext + dist];
        const float mn = fmaxf(m, s), c = expf(m - mn), e = expf(s - mn);
        z = z * c + e; a0 = a0 * c + e * __low2float(vv); a1 = a1 * c + e * __high2float(vv); m = mn;
    }
    if (l == 0) { sm[w] = m; sl[w] = z; }
    sa[w][2 * l] = a0; sa[w][2 * l + 1] = a1;
    __syncthreads();
    if (w == 0) {
        float M = sink[h];
        for (int i = 0; i < 4; ++i) M = fmaxf(M, sm[i]);
        float Z = expf(sink[h] - M), b0 = 0.0f, b1 = 0.0f;
        for (int i = 0; i < 4; ++i) {
            if (sm[i] == -INFINITY) continue;
            const float c = expf(sm[i] - M);
            Z += sl[i] * c; b0 += sa[i][2 * l] * c; b1 += sa[i][2 * l + 1] * c;
        }
        o[h * D + 2 * l] = b0 / Z; o[h * D + 2 * l + 1] = b1 / Z;
    }
}

__global__ void k_mul_sigmoid(float * __restrict__ x, const float * __restrict__ g, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] *= 1.0f / (1.0f + expf(-g[i]));
}

__global__ void k_add(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ y, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

__global__ void k_axpy(float * __restrict__ y, const float * __restrict__ x, float a, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

// router: s = sigmoid(l); the K largest s + b (ties: lower id); weights s / (sum + 1e-20) * scale. One block of n (<= 256).
__global__ void k_route(const float * __restrict__ lg, const float * __restrict__ b, int n, int K, float scale, int * __restrict__ ids, float * __restrict__ wts) {
    __shared__ float key[256], sv[256], pw[16];
    __shared__ int pid[16];
    const int t = threadIdx.x;
    if (t < n) { sv[t] = 1.0f / (1.0f + expf(-lg[t])); key[t] = sv[t] + (b ? b[t] : 0.0f); }
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            int bi = -1; float bv = -INFINITY;
            for (int i = 0; i < n; ++i) if (key[i] > bv) { bv = key[i]; bi = i; }
            pid[k] = bi; pw[k] = sv[bi]; sum += sv[bi]; key[bi] = -INFINITY;
        }
        for (int k = 0; k < K; ++k) { ids[k] = pid[k]; wts[k] = pw[k] / (sum + 1e-20f) * scale; }
    }
}

// SiTU: h = cg tanh(g / cg) sigmoid(g) * cu tanh(u / cu), g and u (rows [0, F) and [F, 2F) of gu) times s
__global__ void k_situ(const float * __restrict__ gu, int F, float s, float cg, float cu, float * __restrict__ h) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= F) return;
    const float g = gu[i] * s, u = gu[F + i] * s;
    h[i] = cg * tanhf(g / cg) / (1.0f + expf(-g)) * cu * tanhf(u / cu);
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
                                   ".attn_rel.weight", ".attn_sink_proj.weight", ".attn_k_conv_proj.weight", ".attn_v_conv_proj.weight",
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
    sgu_.resize(c.n_block); sdn_.resize(c.n_block);
    for (int b = 0; b < c.n_block; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        for (auto pr : {std::make_pair(&sgu_[b], p + "ffn_gate_up_exps.scale"), std::make_pair(&sdn_[b], p + "ffn_down_exps.scale")}) {
            const float * s = Vf(pr.second);
            if (!s) continue;
            pr.first->resize(c.n_expert);
            G9_CK(hipMemcpy(pr.first->data(), s, (size_t) c.n_expert * 4, hipMemcpyDeviceToHost));
        }
    }
    const int H = c.n_head[0], CQ = H * D, F = c.expert_ff;
    const size_t mx = (size_t) std::max({CQ, 2 * E, 2 * F, E});
    for (DevBuf * b : {&cur_, &inp_, &r_, &mres_, &xm_, &moe_, &dn_, &hh_, &att_, &ao_, &gate_, &q_, &ctl_, &cgain_, &cfgt_})
        b->alloc(mx * 4);
    in3_.alloc(3 * mx * 4); xn3_.alloc(3 * mx * 4); msg_.alloc(4 * (size_t) E * 4); cat_.alloc(2 * (size_t) E * 4);
    k_.alloc((size_t) CK * 4); v_.alloc((size_t) CK * 4); kc_.alloc((size_t) CK * 4); vc_.alloc((size_t) CK * 4);
    rr_.alloc((size_t) H * c.rel_length * 4); sink_.alloc((size_t) H * 4);
    dk_.alloc((size_t) 4 * HK * 4); dv_.alloc((size_t) 4 * HK * 4);
    tbl_.alloc((size_t) H * std::max(c.rel_extent, c.n_swa) * 4);
    cg_.alloc((size_t) std::max(c.gate_rank, 1) * 4);
    gu_.alloc((size_t) 2 * F * 4);
    route_.alloc((size_t) c.n_expert * 4); sel_.alloc(64 * 4);
    logit_.alloc((size_t) c.n_vocab * 4);
    pool_rows_ = 2 * c.n_eval + 8;   // per visit: its input and its post-attention stream; prelude h, bank outputs, output
    pool_.alloc((size_t) pool_rows_ * E * 4);
    q8_.alloc(q8_bytes(mx) + 64);
    hrow_.resize(E);
    reset();
}

Inkling::~Inkling() { if (st_) (void) hipStreamDestroy(st_); }

void Inkling::reset() {
    for (Visit & v : vis_) G9_CK(hipMemsetAsync(v.conv.p, 0, v.conv.n, st_));
    n_past_ = 0;
}

const float * Inkling::pool_copy(const float * x) {
    if (pool_n_ >= pool_rows_) throw std::runtime_error("inkling: block state pool full");
    float * p = pool_.as<float>() + (size_t) pool_n_++ * c_.n_embd;
    G9_CK(hipMemcpyAsync(p, x, (size_t) c_.n_embd * 4, hipMemcpyDeviceToDevice, st_));
    return p;
}

void Inkling::attn_res(const std::vector<const float *> & states, const float * q, int nq, float * out) {
    if (states.size() > MAXS || nq > 4) throw std::runtime_error("inkling: attn_res sizes");
    Ptrs ps{};
    for (size_t i = 0; i < states.size(); ++i) ps.p[i] = states[i];
    k_attn_res<<<1, 256, 0, st_>>>(ps, (int) states.size(), q, nq, c_.n_embd, 1e-6f, out);
}

void Inkling::mvd(const float * W, int K, int N, const float * x, float * out) {
    k_mv_f32<<<(N + 3) / 4, 256, 0, st_>>>(W, x, out, K, N);
}

void Inkling::control(const float * x, const float * msg, const std::string & pre, float * out) {
    const int E = c_.n_embd, R = c_.gate_rank;
    k_cat_rms<<<2, 256, 0, st_>>>(x, msg, cat_.as<float>(), E, 1e-6f);
    mvd(V(pre + "down.weight"), 2 * E, R, cat_.as<float>(), cg_.as<float>());
    mvd(V(pre + "gain.weight"), R, E, cg_.as<float>(), cgain_.as<float>());
    mvd(V(pre + "forget.weight"), R, E, cg_.as<float>(), cfgt_.as<float>());
    k_control<<<nb(E), 256, 0, st_>>>(x, msg, cgain_.as<float>(), cfgt_.as<float>(), out, E);
}

void Inkling::mvx(const DevMat & W, int64_t e, const float * x, float * out) {
    const int64_t K = W.L.K;
    if (!W.quant()) { mv_f32(W, e, x, K, out, W.L.N, 1, st_); return; }
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, K, 1, st_); q8_src_ = x; }
    mv_q8(W, e, q8_.p, K / QK8, out, W.L.N, 1, st_);
}

void Inkling::conv(const float * x, const float * w, float * st, int C, const float * dyn, int heads, float * out) {
    const float scale = 1.0f / sqrtf((dyn ? 2.0f : 1.0f) * c_.l_cache + 1.0f);
    k_conv<<<nb(C), 256, 0, st_>>>(x, w, st, C, dyn, heads, scale, out);
}

void Inkling::moe(int blk, const float * x, float * out) {
    const InklingConfig & c = c_;
    const std::string p = "blk." + std::to_string(blk) + ".";
    const int E = c.n_embd, F = c.expert_ff, K = c.n_expert_used;
    mvd(V(p + "ffn_gate_inp.weight"), E, c.n_expert, x, route_.as<float>());
    int * ids = sel_.as<int>();
    float * wts = (float *) (sel_.as<int>() + 32);
    k_route<<<1, 256, 0, st_>>>(route_.as<float>(), Vf(p + "exp_probs_b.bias"), c.n_expert, K, c.expert_weights_scale, ids, wts);
    int hid[32]; float hw[32];
    G9_CK(hipMemcpyAsync(hid, ids, (size_t) K * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipMemcpyAsync(hw, wts, (size_t) K * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    G9_CK(hipMemsetAsync(out, 0, (size_t) E * 4, st_));
    const DevMat & Wgu = M(p + "ffn_gate_up_exps.weight");
    const DevMat & Wdn = M(p + "ffn_down_exps.weight");
    for (int j = 0; j < K; ++j) {
        const int e = hid[j];
        mvx(Wgu, e, x, gu_.as<float>());
        const float sg = sgu_[blk].empty() ? 1.0f : sgu_[blk][e], sd = sdn_[blk].empty() ? 1.0f : sdn_[blk][e];
        k_situ<<<nb(F), 256, 0, st_>>>(gu_.as<float>(), F, sg, c.situ_beta, c.situ_linear_beta, hh_.as<float>());
        mvx(Wdn, e, hh_.as<float>(), dn_.as<float>());
        k_axpy<<<nb(E), 256, 0, st_>>>(out, dn_.as<float>(), hw[j] * sd, E);
    }
}

// one visit; cur_ in and out. blocks_ / pool are managed by decode().
static std::vector<const float *> * g_blocks = nullptr;

void Inkling::layer(int vi, const float * const * msgs) {
    const InklingConfig & c = c_;
    Visit & vs = vis_[vi];
    const int b = vs.block, E = c.n_embd, H = c.n_head[b], HK = c.n_head_kv[b], D = c.head_dim, CQ = H * D, CK = HK * D;
    const std::string p = "blk." + std::to_string(b) + ".";
    std::vector<const float *> & blocks = *g_blocks;
    const float * inp = pool_copy(cur_.as<float>());   // inpSA (kept: it may become a block state)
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
        static const char * mod[3] = {"loop_q_ctrl_", "loop_k_ctrl_", "loop_v_ctrl_"};
        for (int j = 0; j < 3; ++j) control(in[j], msgs[j], p + mod[j], xn + (size_t) j * E);
        for (int j = 0; j < 3; ++j) G9_CK(hipMemcpyAsync(in3 + (size_t) j * E, xn + (size_t) j * E, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
        for (int j = 0; j < 3; ++j) in[j] = in3 + (size_t) j * E;
    }
    const float * xq, * xk, * xv;
    if (vs.swa && msgs) {
        for (int j = 0; j < 3; ++j) k_rms<<<1, 256, 0, st_>>>(in[j], V(p + "attn_norm.weight"), xn + (size_t) j * E, E, c.eps);
        xq = xn; xk = xn + E; xv = xn + 2 * E;
    } else if (vs.swa) {
        k_rms<<<1, 256, 0, st_>>>(in[0], V(p + "attn_norm.weight"), xn, E, c.eps);
        xq = xk = xv = xn;
    } else {
        k_rms<<<1, 256, 0, st_>>>(in[0], V(p + "attn_q_inp_norm.weight"), xn, E, c.eps);
        k_rms<<<1, 256, 0, st_>>>(in[1], V(p + "attn_k_inp_norm.weight"), xn + E, E, c.eps);
        k_rms<<<1, 256, 0, st_>>>(in[2], V(p + "attn_v_inp_norm.weight"), xn + 2 * E, E, c.eps);
        xq = xn; xk = xn + E; xv = xn + 2 * E;
    }
    // projections
    float * q = q_.as<float>(), * k = k_.as<float>(), * v = v_.as<float>(), * rr = rr_.as<float>();
    mvx(M(p + "attn_q.weight"), 0, xq, q);
    mvx(M(p + "attn_rel.weight"), 0, xq, rr);
    mvx(M(p + "attn_gate.weight"), 0, xq, gate_.as<float>());
    mvx(M(p + "attn_sink_proj.weight"), 0, xq, sink_.as<float>());
    mvx(M(p + "attn_k.weight"), 0, xk, kc_.as<float>());
    mvx(M(p + "attn_v.weight"), 0, xv, vc_.as<float>());
    const float * dk = nullptr, * dv = nullptr;
    if (!vs.swa) {
        mvx(M(p + "attn_k_conv_proj.weight"), 0, xk, dk_.as<float>()); dk = dk_.as<float>();
        mvx(M(p + "attn_v_conv_proj.weight"), 0, xv, dv_.as<float>()); dv = dv_.as<float>();
    }
    float * cs = vs.conv.as<float>();   // [3][k | v | attn | ffn]
    const int CC = 2 * CK + 2 * E;
    // the state is [3 taps][CC]: each conv gets its column range; k_conv indexes st[t * C + c] with its own C, so the
    // states live in separate [3][C] slabs instead
    float * sk = cs, * sv = cs + 3 * CK, * sa = cs + 6 * CK, * sf = cs + 6 * CK + 3 * E;
    (void) CC;
    conv(kc_.as<float>(), V(p + "attn_k_conv.weight"), sk, CK, dk, HK, k);
    conv(vc_.as<float>(), V(p + "attn_v_conv.weight"), sv, CK, dv, HK, v);
    // clips, norms, tau
    const int pos = n_past_;
    const float tau = vs.swa ? 1.0f : 1.0f + c.log_scale_alpha * logf(fmaxf(1.0f, (float) (pos + 1) / (float) c.log_scale_floor));
    k_clip<<<H, 128, 0, st_>>>(q, V(p + "attn_q_clip.weight"), D, c.qk_clip, tau);
    k_clip<<<HK, 128, 0, st_>>>(k, nullptr, D, c.qk_clip, 1.0f);
    k_rms<<<HK, 256, 0, st_>>>(v, nullptr, v, D, c.eps);
    k_clip<<<H, 128, 0, st_>>>(rr, V(p + "attn_rel_clip.weight"), c.rel_length, c.rel_clip, tau);
    const int ext = vs.swa ? c.n_swa : c.rel_extent;
    k_reltab<<<H, 256, 0, st_>>>(V(p + "attn_rel_bias.weight"), rr, c.rel_length, ext, tbl_.as<float>());
    // KV
    const int row = vs.swa ? pos % vs.kv_rows : pos;
    if (!vs.swa && pos >= vs.kv_rows) throw std::runtime_error("inkling: context full");
    k_store_kv<<<nb(CK), 256, 0, st_>>>(k, v, vs.k.as<__half>() + (size_t) row * CK, vs.v.as<__half>() + (size_t) row * CK, CK);
    const int kp0 = vs.swa ? std::max(0, pos - c.n_swa + 1) : 0;
    k_attn<<<H, 256, 0, st_>>>(q, vs.k.as<__half>(), vs.v.as<__half>(), HK, H / HK, pos, kp0, vs.swa ? vs.kv_rows : 0,
                               tbl_.as<float>(), ext, sink_.as<float>(), 1.0f / sqrtf((float) D), att_.as<float>());
    k_mul_sigmoid<<<nb(CQ), 256, 0, st_>>>(att_.as<float>(), gate_.as<float>(), CQ);
    mvx(M(p + "attn_output.weight"), 0, att_.as<float>(), ao_.as<float>());
    float * a = mres_.as<float>();
    conv(ao_.as<float>(), V(p + "attn_post_conv.weight"), sa, E, nullptr, 1, a);
    // residual: a block's first layer restarts the stream (its input joins the blocks)
    float * r = r_.as<float>();
    if (b % c.attn_res_block == 0) { blocks.push_back(inp); G9_CK(hipMemcpyAsync(r, a, (size_t) E * 4, hipMemcpyDeviceToDevice, st_)); }
    else k_add<<<nb(E), 256, 0, st_>>>(inp, a, r, E);
    // MoE
    const float * rk = pool_copy(r);
    std::vector<const float *> st = blocks; st.push_back(rk);
    float * mi = xm_.as<float>();
    attn_res(st, V(p + "ffn_res_query.weight"), 1, mi);
    if (msgs) { control(mi, msgs[3], p + "loop_ffn_ctrl_", ctl_.as<float>()); mi = ctl_.as<float>(); }
    float * xf = inp_.as<float>();
    k_rms<<<1, 256, 0, st_>>>(mi, V(p + "ffn_norm.weight"), xf, E, c.eps);
    moe(b, xf, moe_.as<float>());
    conv(moe_.as<float>(), V(p + "ffn_post_conv.weight"), sf, E, nullptr, 1, dn_.as<float>());
    k_add<<<nb(E), 256, 0, st_>>>(rk, dn_.as<float>(), cur_.as<float>(), E);
}

const float * Inkling::decode(int token) {
    const InklingConfig & c = c_;
    const int E = c.n_embd;
    if (n_past_ >= o_.n_ctx) throw std::runtime_error("inkling: context full");
    embed_row(f_, *emb_, token, hrow_.data());
    G9_CK(hipMemcpyAsync(inp_.p, hrow_.data(), (size_t) E * 4, hipMemcpyHostToDevice, st_));
    k_rms<<<1, 256, 0, st_>>>(inp_.as<float>(), V("token_embd_norm.weight"), cur_.as<float>(), E, c.eps);
    pool_n_ = 0;
    std::vector<const float *> blocks;
    g_blocks = &blocks;
    int vi = 0;
    for (int b = 0; b < c.loop_start; ++b) layer(vi++, nullptr);
    if (c.loop_count > 1 || c.loop_start < c.loop_end) {
        const float * pre_h = pool_copy(cur_.as<float>());
        const std::vector<const float *> pre_blocks = blocks;
        std::vector<const float *> bank; const float * last = nullptr;
        for (int pass = 0; pass < c.loop_count; ++pass) {
            if (pass > 0) {
                bank.assign(blocks.begin() + pre_blocks.size() + 1, blocks.end());
                last = pool_copy(cur_.as<float>());
                G9_CK(hipMemcpyAsync(cur_.p, pre_h, (size_t) E * 4, hipMemcpyDeviceToDevice, st_));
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
    std::vector<const float *> st = blocks; st.push_back(pool_copy(cur_.as<float>()));
    attn_res(st, V("output_res_query.weight"), 1, xm_.as<float>());
    k_rms<<<1, 256, 0, st_>>>(xm_.as<float>(), V("output_norm.weight"), inp_.as<float>(), E, c.eps);
    mvx(M("output.weight"), 0, inp_.as<float>(), logit_.as<float>());
    k_softcap<<<nb(c.n_vocab), 256, 0, st_>>>(logit_.as<float>(), c.n_vocab, c.softcap);
    ++n_past_;
    g_blocks = nullptr;
    q8_src_ = nullptr;
    return logit_.as<float>();
}

void Inkling::logits_to_host(float * out) const {
    G9_CK(hipMemcpyAsync(out, logit_.p, (size_t) c_.n_vocab_unpadded * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
}

} // namespace g9
