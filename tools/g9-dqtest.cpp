// g9-dqtest MODEL.gguf: the prefill GEMM path against ggml's CPU dequantisers (ruby). For every matrix: dq_f16 rows
// (both orientations) vs to_float -> fp16 on sampled rows; then Gemm::run on 16 random columns vs a CPU dot product
// of the same fp16 values. Layout from G9_LAYOUT / G9_R4 as in the engine.
#include "gguf_file.h"
#include "model.h"
#include "gemm.h"
#include "device.h"
#include <cstdio>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

using namespace g9;

static float h2f(uint16_t h) { return ggml_fp16_to_fp32(h); }
static uint16_t f2h(float x) { return ggml_fp32_to_fp16(x); }

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-dqtest MODEL.gguf [--multi]\n"); return 1; }
    for (int i = 2; i < argc; ++i) if (!strcmp(argv[i], "--multi")) mv_set_multi(true);
    GGUFFile f; f.open(argv[1]);
    Weights w;
    w.load(f, [](const TensorInfo & t) { return t.n_dims >= 2 && t.name.find("ssm_conv1d") == std::string::npos; },
           [](const TensorInfo & t) { return t.n_dims < 2 || t.name == "token_embd.weight" || t.name == "output.weight"; });
    hipStream_t st; G9_CK(hipStreamCreate(&st));
    Gemm gm(st);
    std::mt19937 rng(1);
    int bad_mats = 0, n_mats = 0;
    DevBuf a, b, xd, od;
    for (auto & t : f.tensors()) {
        const DevMat * M = w.find_mat(t.name);
        if (!M || t.ne[0] % 32 || t.ne[2] * t.ne[3] != 1 || !dq_supported(t.type)) continue;
        ++n_mats;
        const int64_t N = M->L.N, K = M->L.K;
        a.alloc((size_t) N * K * 2); b.alloc((size_t) N * K * 2);
        dq_f16(*M, 0, a.p, false, st);
        dq_f16(*M, 0, b.p, true, st);
        std::vector<uint16_t> ha((size_t) N * K), hb((size_t) N * K);
        G9_CK(hipMemcpyAsync(ha.data(), a.p, a.n, hipMemcpyDeviceToHost, st));
        G9_CK(hipMemcpyAsync(hb.data(), b.p, b.n, hipMemcpyDeviceToHost, st));
        G9_CK(hipStreamSynchronize(st));
        const auto * tr = ggml_get_type_traits(t.type);
        std::vector<float> ref(K);
        long mism = 0, tmis = 0;
        std::vector<int64_t> rows;
        for (int64_t r = 0; r < std::min<int64_t>(N, 64); ++r) rows.push_back(r);
        for (int i = 0; i < 64; ++i) rows.push_back(rng() % N);
        for (int64_t r = std::max<int64_t>(0, N - 64); r < N; ++r) rows.push_back(r);
        for (int64_t r : rows) {
            const uint8_t * src = f.data(t) + (size_t) r * t.row_bytes();
            if (t.type == GGML_TYPE_F32) memcpy(ref.data(), src, K * 4); else tr->to_float(src, ref.data(), K);
            for (int64_t k = 0; k < K; ++k) {
                const float g = h2f(ha[(size_t) r * K + k]), e = h2f(f2h(ref[k]));
                if (g != e && !(std::isnan(g) && std::isnan(e))) ++mism;
                if (memcmp(&ha[(size_t) r * K + k], &hb[(size_t) k * N + r], 2)) ++tmis;
            }
        }
        // GEMM: 16 random columns, rows sampled, vs a double dot of the fp16 values
        const int nt = 16;
        std::vector<float> x((size_t) nt * K);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto & v : x) v = nd(rng);
        xd.alloc(x.size() * 4); od.alloc((size_t) nt * N * 4);
        G9_CK(hipMemcpy(xd.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        gm.run(*M, xd.as<float>(), K, od.as<float>(), N, nt);
        std::vector<float> o((size_t) nt * N);
        G9_CK(hipStreamSynchronize(st));
        G9_CK(hipMemcpy(o.data(), od.p, o.size() * 4, hipMemcpyDeviceToHost));
        double maxrel = 0;
        for (int i = 0; i < 64; ++i) {
            const int64_t r = rows[i * rows.size() / 64];
            for (int c = 0; c < nt; ++c) {
                double s = 0, sa = 0;
                for (int64_t k = 0; k < K; ++k) {
                    const double p = (double) h2f(ha[(size_t) r * K + k]) * h2f(f2h(x[(size_t) c * K + k]));
                    s += p; sa += fabs(p);
                }
                maxrel = std::max(maxrel, fabs(o[(size_t) c * N + r] - s) / (sa + 1e-30));
            }
        }
        const bool ok = mism == 0 && tmis == 0 && maxrel < 2e-3;
        if (!ok) ++bad_mats;
        if (!ok || n_mats <= 12)
            printf("%-34s %-8s %6lld x %6lld %s: dq mismatches %ld, trans %ld, gemm max err / sum|p| %.2e %s\n", t.name.c_str(),
                   ggml_type_name(t.type), (long long) N, (long long) K, M->L.row ? (M->L.r4 ? "R4 " : "ROW") : "v4 ", mism, tmis, maxrel, ok ? "ok" : "FAIL");
    }
    printf("dqtest: %d matrices, %d failed -> %s\n", n_mats, bad_mats, bad_mats ? "FAIL" : "PASS");
    return bad_mats ? 2 : 0;
}
