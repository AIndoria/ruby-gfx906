#include "model.h"
#include "repack.h"
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace g9 {

static size_t align256(size_t n) { return (n + 255) & ~(size_t) 255; }

void Weights::load(const GGUFFile & f, const std::function<bool(const TensorInfo &)> & is_mat,
                   const std::function<bool(const TensorInfo &)> & skip, bool verbose) {
    auto t0 = std::chrono::steady_clock::now();
    struct Item { const TensorInfo * t; bool mat; V4Layout L; size_t off, bytes; };
    std::vector<Item> items;
    size_t total = 0, stage = 0;
    for (auto & t : f.tensors()) {
        if (skip(t)) continue;
        Item it{&t, is_mat(t), {}, 0, 0};
        if (it.mat) {
            it.L = pick_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]);
            // bf16 GDN alpha / beta (the GSQ files): raw rows for the fused k_gdn_head (qwen35.hip), as q8_0 in pick_layout
            if (t.type == GGML_TYPE_BF16 && t.ne[1] <= 64 && t.ne[2] * t.ne[3] == 1 && !getenv("G9_NO_FUSE") &&
                (t.name.find("ssm_alpha") != std::string::npos || t.name.find("ssm_beta") != std::string::npos))
                it.L = row_layout(t.type, t.ne[0], t.ne[1], 1);
            it.bytes = it.L.bytes;
        } else {
            it.bytes = (size_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] * 4;
        }
        it.off = total;
        total += align256(it.bytes) + 256;   // slack: kernels may read a full superblock past a partial one
        stage = std::max(stage, it.bytes);
        items.push_back(it);
    }
    arena_.alloc(total);
    void * host = nullptr;
    G9_CK(hipHostMalloc(&host, stage));
    uint8_t * h = (uint8_t *) host;
    for (auto & it : items) {
        const TensorInfo & t = *it.t;
        if (it.mat) {
            v4_pack(it.L, f.data(t), h);
        } else {
            const int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
            if (t.type == GGML_TYPE_F32) memcpy(h, f.data(t), n * 4);
            else {
                const auto * tr = ggml_get_type_traits(t.type);
                if (!tr->to_float) throw std::runtime_error("weights: cannot convert " + t.name);
                tr->to_float(f.data(t), (float *) h, n);
            }
        }
        uint8_t * d = arena_.as<uint8_t>() + it.off;
        G9_CK(hipMemcpy(d, h, it.bytes, hipMemcpyHostToDevice));
        if (it.mat) mats_[t.name] = DevMat{it.L, d};
        else vecs_[t.name] = (const float *) d;
    }
    G9_CK(hipHostFree(host));
    if (verbose) {
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "weights: %zu matrices + %zu arrays, %.2f GB on the device, %.1f s\n", mats_.size(), vecs_.size(), total / 1e9, s);
    }
}

const DevMat * Weights::find_mat(const std::string & n) const { auto it = mats_.find(n); return it == mats_.end() ? nullptr : &it->second; }
const float * Weights::find_vec(const std::string & n) const { auto it = vecs_.find(n); return it == vecs_.end() ? nullptr : it->second; }

const DevMat & Weights::mat(const std::string & n) const {
    const DevMat * m = find_mat(n);
    if (!m) throw std::runtime_error("weights: missing matrix " + n);
    return *m;
}

const float * Weights::vec(const std::string & n) const {
    const float * v = find_vec(n);
    if (!v) throw std::runtime_error("weights: missing array " + n);
    return v;
}

void embed_row(const GGUFFile & f, const TensorInfo & emb, int64_t token, float * out) {
    if (token < 0 || token >= emb.ne[1]) throw std::runtime_error("embed: token out of range");
    const size_t rb = ggml_row_size(emb.type, emb.ne[0]);
    const uint8_t * row = f.data(emb) + (size_t) token * rb;
    if (emb.type == GGML_TYPE_F32) { memcpy(out, row, emb.ne[0] * 4); return; }
    ggml_get_type_traits(emb.type)->to_float(row, out, emb.ne[0]);
}

} // namespace g9
