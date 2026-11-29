// g9-info MODEL.gguf [--keys] [--tensors]: config from metadata, type histogram, v4 coverage.
#include "gguf_file.h"
#include "config.h"
#include "repack.h"
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>

using namespace g9;

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-info MODEL.gguf [--keys] [--tensors]\n"); return 1; }
    bool keys = false, tens = false;
    for (int i = 2; i < argc; ++i) { keys |= !strcmp(argv[i], "--keys"); tens |= !strcmp(argv[i], "--tensors"); }
    try {
        GGUFFile f;
        f.open(argv[1]);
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
