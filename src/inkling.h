// Inkling 2 Mini (arch inkling2 / inkling2_loop) forward pass, plain decode graph: one token at a time.
// The arithmetic is llama.cpp's (src/models/inkling2.cpp + inkling2-loop.cpp, the KLD reference) and the float64
// spec's (ref/inkling2.py): attention residuals over the depth, short convs with state, relative-bias attention with
// a sink logit, a sigmoid-routed MoE with the SiTU activation, the core layers looped with gated messages.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "config.h"
#include "gguf_file.h"
#include "model.h"

namespace g9 {

struct InkOptions {
    int n_ctx = 4096;
};

class Inkling {
public:
    Inkling(const GGUFFile & f, const InklingConfig & c, const InkOptions & o);
    ~Inkling();

    const InklingConfig & cfg() const { return c_; }
    int n_vocab() const { return c_.n_vocab_unpadded; }   // logits past this (padding) are never returned
    int n_ctx() const { return o_.n_ctx; }
    int n_past() const { return n_past_; }
    void reset();                                          // empty sequence: conv state zero, KV length 0
    const float * decode(int token);                       // device logits (n_vocab_unpadded used), softcapped
    void logits_to_host(float * out) const;                // n_vocab() floats, synchronous
    hipStream_t stream() const { return st_; }

private:
    struct Visit {            // a layer evaluation: its block's weights, its own state
        int block = 0;
        bool swa = false;
        int kv_rows = 0;      // ring of n_swa rows (swa) or n_ctx rows
        DevBuf k, v;          // f16 [kv_rows][n_head_kv][head_dim]
        DevBuf conv;          // fp32 [3 taps][k | v | attn out | ffn out channels]
    };
    void layer(int vi, const float * const * msgs);        // curp_ <- visit vi on curp_ (msgs: 4 messages or null)
    float * pool_new();                                    // a fresh n_embd row for this token (stream / block states)
    void attn_res(const std::vector<const float *> & states, const float * q, int nq, float * out);
    void control(int nc, const float * const * x, const float * const * msg, const std::string * pre, float * const * out);   // nc <= 4 at once
    void mvx(const DevMat & W, int64_t e, const float * x, float * out);
    void mvq(const DevMat & W, const float * x, const void * xq, float * out);   // x's q8_1 given (K = n_embd)
    void rms_q8(int nr, const float * const * x, const float * const * w, float * y, void * yq);   // nr <= 3 rows of n_embd
    void mvd(const float * W, int K, int N, const float * x, float * out);   // fp32 dense [N][K]
    void conv(const float * x, const float * w, float * st, int C, const float * dyn, int heads, float * out, const float * res);   // out = res + conv
    void moe(int blk, const float * x, const void * xq, float * cst, const float * res, float * out);   // out = res + post conv (moe x)
    const DevMat & M(const std::string & n) const { return w_.mat(n); }
    const float * V(const std::string & n) const { return w_.vec(n); }
    const float * Vf(const std::string & n) const { return w_.find_vec(n); }

    const GGUFFile & f_;
    InklingConfig c_;
    InkOptions o_;
    Weights w_;
    const TensorInfo * emb_ = nullptr;
    hipStream_t st_ = nullptr;
    int n_past_ = 0;
    std::vector<Visit> vis_;
    // scratch (device)
    DevBuf inp_, in3_, xn3_, q_, rr_, gate_, sink_, dk_, dv_, kc_, vc_, tbl_, att_, ao_, xm_;
    DevBuf logit_, route_, sel_, gu_, hh_, dn_, moe_, cg_, ctl_, msg_, pool_, q8_, ares_, q8h_, q8n_, ctl3_;
    int pool_n_ = 0, pool_rows_ = 0;
    const float * q8_src_ = nullptr;
    const float * curp_ = nullptr;   // the stream (a pool row)
    std::vector<const float *> blocks_;   // this token's block states (pool rows), for the depth mixing
    std::vector<float> hrow_;
};

} // namespace g9
