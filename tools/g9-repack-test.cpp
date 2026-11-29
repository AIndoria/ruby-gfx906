// g9-repack-test MODEL.gguf...: v4 pack -> unpack round trip of every matrix, byte-exact; padding must be zero.
#include "gguf_file.h"
#include "repack.h"
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>
#include <chrono>
#include <stdexcept>

using namespace g9;

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-repack-test MODEL.gguf...\n"); return 1; }
    int fails = 0;
    for (int a = 1; a < argc; ++a) {
        GGUFFile f;
        try { f.open(argv[a]); } catch (std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
        std::map<std::string, std::pair<int, size_t>> ok;
        size_t bytes = 0, packed = 0;
        auto t0 = std::chrono::steady_clock::now();
        std::vector<uint8_t> pk, un;
        for (auto & t : f.tensors()) {
            if (t.n_dims < 2 || !v4_supported(t.type)) continue;
            V4Layout L;
            try { L = v4_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]); }
            catch (std::exception & e) { printf("  SKIP %s %s: %s\n", t.name.c_str(), type_name(t.type), e.what()); continue; }
            pk.resize(L.bytes); un.assign(t.nbytes, 0xAB);
            v4_pack(L, f.data(t), pk.data());
            v4_unpack(L, pk.data(), un.data());
            bool good = memcmp(un.data(), f.data(t), t.nbytes) == 0;
            // padded rows of the last group must be zero
            if (good && L.N % 64) {
                for (int64_t m = 0; m < L.n_mat && good; ++m)
                    for (int64_t r = L.N; r < L.n_rg * 64 && good; ++r)
                        for (int64_t j = 0; j < L.nsb() && good; ++j)
                            for (int w = 0; w < L.words(j); ++w) {
                                uint32_t v; memcpy(&v, pk.data() + m * L.mat_bytes + v4_word_offset(L, r, j, w), 4);
                                if (v) { good = false; break; }
                            }
            }
            if (!good) { printf("  FAIL %s %s\n", t.name.c_str(), type_name(t.type)); ++fails; continue; }
            auto & o = ok[type_name(t.type)]; o.first++; o.second += t.nbytes;
            bytes += t.nbytes; packed += L.bytes;
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("%s: round trip byte-exact for %.2f GB (packed %.2f GB, +%.3f%% row padding), %.1f s\n  ", f.path().c_str(), bytes / 1e9,
               packed / 1e9, 100.0 * (packed - (double) bytes) / bytes, s);
        for (auto & [k, v] : ok) printf(" %s:%d", k.c_str(), v.first);
        printf("\n");
    }
    printf("REPACK %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
