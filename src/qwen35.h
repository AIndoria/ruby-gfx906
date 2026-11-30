// Qwen3.8 (arch qwen35) forward pass, plain (unfused) decode graph: one token at a time per sequence.
// Blocks (attention, gated delta net, MLP, MTP) are separate functions so a new release can reuse what matches.
#pragma once
#include <memory>
#include <vector>
#include "config.h"
#include "gguf_file.h"
#include "model.h"

namespace g9 {

struct QwenOptions {
    int n_ctx = 4096;
    bool load_mtp = true;
};

class Qwen35 {
public:
    Qwen35(const GGUFFile & f, const QwenConfig & c, const QwenOptions & o);
    ~Qwen35();

    const QwenConfig & cfg() const { return c_; }
    int n_vocab() const { return c_.n_vocab; }
    int n_ctx() const { return o_.n_ctx; }
    int n_past() const { return n_past_; }

    void reset();                                   // empty sequence: zero GDN/conv state, KV length 0
    // one decode step; token >= 0 looks up the embedding, else embd (n_embd floats, host) is the input row.
    // pos4: M-RoPE (t, h, w, e) position; nullptr = text (all four = n_past). Returns device logits.
    const float * decode(int token, const float * embd = nullptr, const int * pos4 = nullptr);
    void logits_to_host(float * out) const;         // n_vocab floats, synchronous
    // the K (1..64) largest logits, ids and values, largest first (equal values: lower id first), synchronous
    void topk_to_host(int K, int32_t * ids, float * vals);
    hipStream_t stream() const { return st_; }

private:
    void layer_gdn(int il);
    void layer_attn(int il, const int pos4[4]);
    void layer_ffn(int il);
    void mv(const std::string & name, const float * x, int64_t K, float * out);   // quantise x (if needed) + matvec
    void mvq(const DevMat & W, float * out);
    int mv_split(const std::string & name, const float * x, int64_t K, float * out);   // split-K partials; returns their count
    void norm_q8(const float * add, const float * w);                              // x += add; xn = rms(x) * w (+ q8)                                       // matvec on the current q8 buffer

    const GGUFFile & f_;
    QwenConfig c_;
    QwenOptions o_;
    Weights w_;
    const TensorInfo * emb_ = nullptr;
    hipStream_t st_ = nullptr;
    int n_past_ = 0;

    // per layer state
    std::vector<DevBuf> kv_k_, kv_v_;      // f16 [n_ctx][n_head_kv][head_dim], attention layers
    std::vector<DevBuf> ssm_, conv_;       // fp32 [v_heads][128][128], [conv_dim][kernel-1], recurrent layers
    // scratch
    DevBuf xres_[2];                       // residual stream, ping-pong (the fused add+norm writes the other one)
    int cur_ = 0;
    DevBuf xn_, q8_, t_, qkv_, z_, beta_, alpha_, co_, g_, b_, go_, gn_, qg_, kk_, vv_, q_, gate_, ao_, fg_, fu_, fh_, logits_, scores_;
    std::vector<float> hrow_;
    DevBuf q8b_;                           // a second q8_1 buffer (fused kernels write it while q8_ is still read)
    DevBuf tkv_, tki_;                     // top-K: per-block candidates (topk_to_host)
    float * tk_host_ = nullptr;            // pinned: K values then K ids
    DevBuf attn_part_;                     // split-K attention partials (k_attn_split)
    bool attn_old_ = false;                // G9_ATTN_OLD=1: the one-block-a-head kernel
    bool fuse_ = true;                     // fused small-op kernels (G9_NO_FUSE=1: the separate kernels, for A/B)
    const float * q8_src_ = nullptr;       // what q8_ currently holds (to reuse a quantisation)
};

} // namespace g9
