// g9-info MODEL.gguf [--keys] [--tensors] [--layouts]: config from metadata, type histogram, v4 coverage.
// --layouts: one tab-separated line per matrix the engine uploads, with the layout it picks (input for kernel tuning):
//   M name type_id type K N n_mat used visits role layout ktype glu
// type_id / type: the GGUF type; K: row length; N: rows a matrix; n_mat: matrices (experts) in the tensor;
// used: matrices a decoded token multiplies (n_expert_used for an expert stack, else 1); visits: times a decoded token
// runs the block (Inkling's loop core: loop_count); role: trunk | head | mtp (nextn blocks: loaded with MTP only);
// layout: row | r4 (ROW + R4 repack) | v4 | raw (raw rows, not a matvec: the fused GDN alpha / beta) | none;
// ktype: the kernel's type id (R4: ruby pseudo types); glu: 1 on ffn_gate / ffn_up when single-token decode runs
// the pair as one fused gate + up + SWIGLU kernel (mv_q8_glu), else 0. G9_LAYOUT / G9_R4 / G9_NO_FUSE apply as in
// the engine; a tune table (G9_TUNE) is not loaded, so tuned kernel choices are not shown. One card, no split.
// No GPU needed.
#include "gguf_file.h"
#include "config.h"
#include "repack.h"
#include "model.h"
#include "mv.h"
#include "qwen35.h"
#include "inkling.h"
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>

using namespace g9;

static int block_of(const std::string & n) {   // blk.<i>. -> i, else -1
    if (n.rfind("blk.", 0) != 0) return -1;
    return atoi(n.c_str() + 4);
}

static void layouts(const GGUFFile & f, const ModelConfig & mc) {
    const bool qwen = mc.arch == Arch::QWEN35;
    std::map<int, int> visits;   // block -> evaluations a token
    if (!qwen) for (int b : mc.ink.eval_block()) visits[b]++;
    const bool tied = f.find("output.weight") == nullptr;
    const int used = qwen ? (mc.qwen.moe ? mc.qwen.n_expert_used : 1) : mc.ink.n_expert_used;
    printf("# arch %s tied %d n_expert_used %d\n", qwen ? (mc.qwen.qwen4 ? "qwen4" : "qwen35") : "inkling", tied ? 1 : 0, used);
    std::map<std::string, V4Layout> L;
    std::vector<const TensorInfo *> mats;
    for (auto & t : f.tensors()) {
        if (!(qwen ? qwen35_is_mat(t, mc.qwen.qwen4) : inkling_is_mat(t))) continue;
        if (t.name == "token_embd.weight" && (!qwen || !tied)) continue;   // looked up on the host, not a matvec
        if (t.name == "per_layer_token_embd.weight") continue;            // Qwen4 n-gram table: host mmap, not a matvec
        mats.push_back(&t);
        try { L[t.name] = weight_layout(t); } catch (std::exception &) {}
    }
    for (const TensorInfo * tp : mats) {
        const TensorInfo & t = *tp;
        const int b = block_of(t.name);
        const char * role = b < 0 ? "head" : qwen && b >= mc.qwen.n_layer ? "mtp" : "trunk";
        const int64_t n_mat = t.ne[2] * t.ne[3];
        const int vis = b < 0 || qwen ? 1 : visits.count(b) ? visits[b] : 0;
        const char * lay = "none";
        int kt = (int) t.type, glu = 0;
        auto it = L.find(t.name);
        if (it != L.end()) {
            const V4Layout & l = it->second;
            lay = !l.row ? "v4" : l.r4 ? "r4" : row_possible(l.type, t.ne[0], n_mat) ? "row" : "raw";
            kt = row_kernel_type(l);
            if (qwen && b >= 0) {
                const bool up = t.name.find("ffn_up.weight") != std::string::npos, gate = t.name.find("ffn_gate.weight") != std::string::npos;
                if (up || gate) {
                    const std::string pre = t.name.substr(0, t.name.rfind(up ? "ffn_up" : "ffn_gate"));
                    auto u = L.find(pre + "ffn_up.weight"), g = L.find(pre + "ffn_gate.weight");
                    if (u != L.end() && g != L.end()) glu = mv_q8_glu_ok(DevMat{u->second, nullptr}, DevMat{g->second, nullptr}) ? 1 : 0;
                }
            }
        }
        printf("M\t%s\t%d\t%s\t%lld\t%lld\t%lld\t%d\t%d\t%s\t%s\t%d\t%d\n", t.name.c_str(), (int) t.type, type_name(t.type),
               (long long) t.ne[0], (long long) t.ne[1], (long long) n_mat, n_mat > 1 ? used : 1, vis, role, lay, kt, glu);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-info MODEL.gguf [--keys] [--tensors] [--layouts]\n"); return 1; }
    bool keys = false, tens = false, lays = false;
    for (int i = 2; i < argc; ++i) {
        keys |= !strcmp(argv[i], "--keys"); tens |= !strcmp(argv[i], "--tensors"); lays |= !strcmp(argv[i], "--layouts");
    }
    try {
        GGUFFile f;
        f.open(argv[1]);
        if (lays) { layouts(f, load_config(f)); return 0; }
        printf("%s\n  arch %s, %zu tensors, %.2f GB\n", f.path().c_str(), f.arch().c_str(), f.tensors().size(), f.file_size() / 1e9);
        if (keys) for (auto & k : f.keys()) if (k.rfind("tokenizer.", 0) != 0) printf("  %s = %s\n", k.c_str(), f.describe(k).c_str());
        ModelConfig mc = load_config(f);
        printf("%s\n", mc.summary().c_str());
        std::map<std::string, std::pair<size_t, int>> hist;
        size_t total = 0, unsup = 0;
        for (auto & t : f.tensors()) {
            auto & h = hist[type_name(t.type)];
            h.first += t.nbytes; h.second++; total += t.nbytes;
            const bool mat = t.n_dims >= 2;
            std::string note;
            if (mat) {
                try { v4_layout(t.type, t.ne[0], t.ne[1], t.ne[2]); }
                catch (std::exception & e) { note = e.what(); unsup += t.nbytes; }
            }
            if (tens || !note.empty())
                printf("  %-40s %-8s [%lld, %lld, %lld] %zu %s\n", t.name.c_str(), type_name(t.type), (long long) t.ne[0], (long long) t.ne[1],
                       (long long) t.ne[2], t.nbytes, note.c_str());
        }
        printf("  types:");
        for (auto & [k, v] : hist) printf(" %s %.1f%% (%d)", k.c_str(), 100.0 * v.first / total, v.second);
        printf("\n  matrices without a v4 layout: %.3f GB\n", unsup / 1e9);
    } catch (std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
