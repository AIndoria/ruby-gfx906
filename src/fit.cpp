#include "fit.h"
#include "device.h"
#include "mv.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace g9 {

static constexpr size_t MB = 1u << 20;
static constexpr int CHUNK = 1024;               // QwenOptions::prefill_chunk default
static constexpr size_t SPARE = 512 * MB;        // safety margin (measured peak: weights + KV + ~2.1 GB at chunk 1024)
static constexpr size_t MISC = 384 * MB;         // logits, split-K partials, top-k, rocBLAS workspace

static double gb(size_t b) { return b / 1e9; }

size_t FitPlan::need(int n_ctx, int n_slots) const {
    return weights + fixed + (size_t) n_ctx * per_token_all + (size_t) n_slots * (per_slot + (size_t) n_ctx * per_token);
}

int FitPlan::max_ctx(int n_slots) const {
    const size_t base = weights + fixed + (size_t) n_slots * per_slot;
    if (base >= free) return 0;
    const size_t per = per_token_all + (size_t) n_slots * per_token;
    return (int) std::min<size_t>(((free - base) / per) / 1024 * 1024, 1 << 22);
}

static size_t mat_bytes(const TensorInfo & t) {
    size_t b;
    if (t.n_dims >= 2 && t.name.find("ssm_conv1d") == std::string::npos) b = pick_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]).bytes;
    else b = (size_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] * 4;
    return ((b + 255) & ~(size_t) 255) + 256;
}

FitPlan fit_qwen(const GGUFFile & f, const QwenConfig & c, bool load_mtp, bool kv_q8, int ckpt_per_slot, const std::string & mtp_path) {
    FitPlan p;
    // weights: the same tensors and layouts as Weights::load in the Qwen35 constructor
    const bool tied = f.find("output.weight") == nullptr;
    for (auto & t : f.tensors()) {
        if (t.name == "token_embd.weight" && !tied) continue;
        if (!load_mtp && t.name.rfind("blk.", 0) == 0 && std::stoi(t.name.substr(4)) >= c.n_layer) continue;
        p.weights += mat_bytes(t);
    }
    // KV: every attention layer of the trunk, plus the MTP block when loaded (from this file or --mtp-file)
    int n_attn = c.n_attn_layers();
    if (load_mtp) for (int il = c.n_layer; il < c.n_layer_all; ++il) n_attn += !c.is_recr[il];
    if (load_mtp && !c.has_mtp && !mtp_path.empty()) {
        GGUFFile m;
        m.open(mtp_path);
        const std::string pre = "blk." + std::to_string(c.n_layer) + ".";
        for (auto & t : m.tensors()) if (t.name.rfind(pre, 0) == 0) p.weights += mat_bytes(t);
        n_attn += 1;
    }
    const size_t rb = kv_q8 ? 16 + c.head_dim : 2 * c.head_dim;
    p.per_token = (size_t) n_attn * 2 * c.n_head_kv * rb;
    p.per_token_all = (size_t) c.n_head * 4;
    const size_t state = c.gdn_state_bytes() + (size_t) (c.n_layer - c.n_attn_layers()) * c.conv_dim() * (c.ssm_conv - 1) * 4;  // conv ping-pong
    p.per_slot = state * (1 + std::max(0, ckpt_per_slot));
    // prefill chunk buffers, as sized in the Qwen35 constructor
    const size_t E = c.n_embd, F = c.n_ff, hd = c.head_dim;
    const size_t row = 4 * (6 * E + c.conv_dim() + 2 * c.ssm_inner + 5 * c.n_head * hd + 2 * c.n_head_kv * hd + 3 * F +
                            2 * c.key_dim() + 2 * c.ssm_v_heads * c.ssm_state) + 2 * q8_bytes(std::max<int64_t>(F, 2 * E)) + 2 * (F + 2 * F);
    p.fixed = (size_t) CHUNK * row + 2 * (2 * F * E * 2) + 512 * MB + SPARE + MISC;
    p.free = device_free_bytes();
    p.total = device_total_bytes();
    return p;
}

int fit_ctx(const FitPlan & p, int n_ctx, bool ctx_given, int n_slots, const std::string & model_path) {
    const int mx = p.max_ctx(n_slots);
    const std::string name = model_path.substr(model_path.find_last_of('/') + 1);
    if (mx < 4096) {
        char b[1024];
        snprintf(b, sizeof b,
                 "%s does not fit on this card: it needs %.1f GB with a minimal context (weights %.1f GB) and %.1f GB is free (of %.1f GB).\n"
                 "  Try a smaller quant (on a 16 GB card: an IQ3_XXS or IQ2_S file of Qwen3.8-27B), --mtp 0 to leave the\n"
                 "  MTP head off, or close other programs using the GPU.",
                 name.c_str(), gb(p.need(4096, n_slots)), gb(p.weights), gb(p.free), gb(p.total));
        throw std::runtime_error(b);
    }
    auto summary = [&](int ctx) {
        fprintf(stderr, "fit: weights %.1f GB + buffers %.1f GB + KV %.0f KiB a token x %d tokens%s: %.1f of %.1f GB free (most that fits: --ctx %d)\n",
                gb(p.weights), gb(p.fixed + (size_t) n_slots * p.per_slot), (p.per_token + p.per_token_all) / 1024.0, ctx,
                n_slots > 1 ? " x slots" : "", gb(p.need(ctx, n_slots)), gb(p.free), mx);
    };
    if (p.need(n_ctx, n_slots) <= p.free) { summary(n_ctx); return n_ctx; }
    if (!ctx_given) {
        summary(mx);
        fprintf(stderr, "fit: --ctx %d does not fit in %.1f GB free; using --ctx %d (the most that fits%s)\n", n_ctx, gb(p.free), mx,
                n_slots > 1 ? ", per slot" : "");
        return mx;
    }
    char b[1024];
    snprintf(b, sizeof b,
             "--ctx %d does not fit: it needs %.1f GB and %.1f GB is free (of %.1f GB). The most that fits is --ctx %d%s.\n"
             "  --kv q8_0 halves the KV cache, and fewer --slots need less.",
             n_ctx, gb(p.need(n_ctx, n_slots)), gb(p.free), gb(p.total), mx, n_slots > 1 ? " per slot" : "");
    throw std::runtime_error(b);
}

void vram_limit_from_env() {
    const char * e = getenv("G9_VRAM_LIMIT_GB");
    if (!e || !*e) return;
    const size_t lim = (size_t) (atof(e) * 1073741824.0), tot = device_total_bytes(), fr = device_free_bytes();   // a "16 GB" card is 16 GiB
    if (lim >= tot) return;
    const size_t ballast = std::min(tot - lim, fr);
    void * p = nullptr;
    G9_CK(hipMalloc(&p, ballast));   // held for the life of the process
    fprintf(stderr, "G9_VRAM_LIMIT_GB=%s: %.1f GB set aside, %.1f GB left free\n", e, gb(ballast), gb(device_free_bytes()));
}

void print_vram_use(const char * tool) {
    const size_t fr = device_free_bytes(), tot = device_total_bytes();
    const char * e = getenv("G9_VRAM_LIMIT_GB");
    const size_t lim = e && *e ? std::min<size_t>((size_t) (atof(e) * 1073741824.0), tot) : tot;
    fprintf(stderr, "%s: VRAM %.1f of %.1f GB in use\n", tool, gb(lim > fr ? lim - fr : 0), gb(lim));
}

} // namespace g9
