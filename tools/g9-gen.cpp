// g9-gen MODEL.gguf [-p PROMPT] [--chat] [--no-think] [-n N] [--temp T] [--top-k K] [--top-p P] [--seed S] [--ctx N] [--show-prompt]
// Generate text with our engine (plain decode graph). --chat wraps PROMPT as a user turn with the model's template.
// Prints prefill and decode speed (prefill is token-at-a-time until the prefill GEMM lands).
#include "gguf_file.h"
#include "config.h"
#include "qwen35.h"
#include "text.h"
#include <cstdio>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include <cmath>
#include <algorithm>
#include <cstdlib>

using namespace g9;
using clk = std::chrono::steady_clock;

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-gen MODEL.gguf [-p PROMPT] [--chat] [--no-think] [-n N] [--temp T] ...\n"); return 1; }
    std::string prompt = "The capital of France is";
    bool chat = false, think = true, show = false;
    int n_gen = 128, n_ctx = 4096, mtp_d = 0;
    bool check_n = false;
    std::string mtp_file;
    int depth = 0, pp = 0;
    bool kv_q8 = false;
    SamplerParams sp;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "-p") prompt = next();
        else if (a == "--chat") chat = true;
        else if (a == "--no-think") think = false;
        else if (a == "--show-prompt") show = true;
        else if (a == "-n") n_gen = std::stoi(next());
        else if (a == "--mtp") mtp_d = std::stoi(next());     // MTP speculative decoding, draft depth 1..4 (greedy)
        else if (a == "--check-n") check_n = true;
        else if (a == "--depth") depth = std::stoi(next());
        else if (a == "--pp") pp = std::stoi(next());   // bench: prefill of pp random tokens (warm-up + 2 timed runs), then exit
        else if (a == "--kv") kv_q8 = next() == "q8_0";            // KV cache type: f16 (default) or q8_0   // bench: start at KV depth N (zero rows), tg at depth
        else if (a == "--mtp-file") mtp_file = next();       // MTP head from another GGUF (files without nextn)            // forward_n / commit vs decode(), logits bit for bit
        else if (a == "--ctx") n_ctx = std::stoi(next());
        else if (a == "--temp") sp.temp = std::stof(next());
        else if (a == "--top-k") sp.top_k = std::stoi(next());
        else if (a == "--top-p") sp.top_p = std::stof(next());
        else if (a == "--min-p") sp.min_p = std::stof(next());
        else if (a == "--seed") sp.seed = (uint32_t) std::stoul(next());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    Text tx(argv[1]);
    std::vector<int32_t> toks;
    std::string rendered;
    if (chat) toks = tx.chat_tokens({{"user", prompt}}, true, think, &rendered);
    else { toks = tx.tokenize(prompt, true, true); rendered = prompt; }
    if (show) fprintf(stderr, "--- prompt (%zu tokens) ---\n%s\n---\n", toks.size(), rendered.c_str());

    GGUFFile f;
    f.open(argv[1]);
    ModelConfig mc = load_config(f);
    if (mc.arch != Arch::QWEN35) { fprintf(stderr, "g9-gen: only qwen35 so far\n"); return 1; }
    QwenOptions o; o.n_ctx = n_ctx; o.load_mtp = mtp_d > 0; o.mtp_path = mtp_file; o.kv_q8 = kv_q8;
    Qwen35 m(f, mc.qwen, o);
    if (pp > 0) {
        std::vector<int32_t> rt(pp);
        uint32_t r = 12345;
        for (auto & t : rt) { r = r * 1664525u + 1013904223u; t = (int32_t) (r % (uint32_t) m.n_vocab()); }
        for (int run = 0; run < 3; ++run) {
            m.reset();
            if (depth > 0) m.bench_depth(depth);
            auto a = std::chrono::steady_clock::now();
            m.prefill(rt.data(), pp, o.load_mtp);
            G9_CK(hipStreamSynchronize(m.stream()));
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
            fprintf(stderr, "pp%d @ depth %d run %d: %.3f s (%.1f tok/s)\n", pp, depth, run, s, pp / s);
        }
        return 0;
    }
    if (depth + (int) toks.size() + n_gen > n_ctx) { fprintf(stderr, "depth + prompt + n exceeds ctx %d\n", n_ctx); return 1; }
    if (depth > 0) m.bench_depth(depth);

    const int V = m.n_vocab(), E = mc.qwen.n_embd, NM = Qwen35::NMAX;
    if (check_n) {   // decode() logits of every prompt position vs forward_n chunks of 4 with alternating partial commits
        std::vector<std::vector<float>> la;
        std::vector<float> row(V);
        for (int32_t t : toks) { m.decode(t); m.logits_to_host(row.data()); la.push_back(row); }
        m.reset();
        size_t s = 0; int it = 0, bad = 0, cols = 0; double md = 0;
        while (s < toks.size()) {
            const int n = (int) std::min<size_t>(4, toks.size() - s);
            m.forward_n(&toks[s], n);
            G9_CK(hipStreamSynchronize(m.stream()));
            for (int i = 0; i < n; ++i) {
                G9_CK(hipMemcpy(row.data(), m.logits_n(i), (size_t) V * 4, hipMemcpyDeviceToHost));
                int nb = 0;
                for (int v = 0; v < V; ++v) if (row[v] != la[s + i][v]) { ++nb; md = std::max(md, (double) std::fabs(row[v] - la[s + i][v])); }
                bad += nb != 0; ++cols;
            }
            const int a = (it++ & 1) ? std::max(1, n / 2) : n;
            m.commit(a);
            s += a;
        }
        printf("check-n: %d of %d columns differ from decode() (max |diff| %.3g) -> %s\n", bad, cols, md, bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    }
    Sampler smp(sp, m.n_vocab());
    std::vector<float> lg(m.n_vocab());
    if (mtp_d > 0) {   // greedy MTP: draft mtp_d tokens with the nextn head, verify them in one forward_n
        if (!m.has_mtp()) { fprintf(stderr, "g9-gen: this file has no MTP head\n"); return 1; }
        if (mtp_d > NM - 1) { fprintf(stderr, "g9-gen: --mtp 1..%d\n", NM - 1); return 1; }
        if (sp.temp > 0) fprintf(stderr, "g9-gen: --mtp decodes greedy (temp ignored)\n");
        const hipStream_t st = m.stream();
        auto t0 = clk::now();
        const int P = (int) toks.size();
        int nl = 0;
        const float * lg0 = nullptr;
        if (m.pchunk() > 0 && P > NM && !getenv("G9_PREFILL_N")) lg0 = m.prefill(toks.data(), P, true);   // GEMM prefill (+ MTP pairs)
        for (int s = lg0 ? P : 0; s < P;) {   // prefill: forward_n chunks; MTP pairs (h_{j-1}, x_j) at MTP position j
            const int n = std::min(NM, P - s);
            m.forward_n(&toks[s], n);
            m.commit(n);
            G9_CK(hipMemcpyAsync(m.hcat(), m.hpend(), E * 4, hipMemcpyDeviceToDevice, st));
            if (n > 1) G9_CK(hipMemcpyAsync(m.hcat() + E, m.h_n(0), (size_t) (n - 1) * E * 4, hipMemcpyDeviceToDevice, st));
            G9_CK(hipMemcpyAsync(m.hpend(), m.h_n(n - 1), E * 4, hipMemcpyDeviceToDevice, st));
            m.mtp(m.hcat(), &toks[s], n, s, false);
            nl = n; s += n;
        }
        int32_t y; float yv;
        m.topk_rows(lg0 ? lg0 : m.logits_n(nl - 1), 0, 1, 1, &y, &yv);
        auto t1 = clk::now();
        if (!chat) printf("%s", prompt.c_str());
        fflush(stdout);
        // pending MTP pairs: h rows (device, contiguous) and their tokens; the last pair's logits give draft 0
        const float * ph = m.hpend();
        std::vector<int32_t> pt{y};
        int n_out = 0, cycles = 0, acc_tot = 0;
        std::vector<int> hist(NM, 0);
        bool done = false;
        auto emit = [&](int32_t t) {
            if (tx.is_eog(t) || n_out >= n_gen) { done = true; return; }
            printf("%s", tx.piece(t).c_str()); fflush(stdout); ++n_out;
        };
        emit(y);
        std::vector<int32_t> d(NM), in(NM), ys(NM); std::vector<float> vs(NM);
        while (!done) {
            if (m.n_past() + mtp_d + 1 > n_ctx) break;
            const int np = (int) pt.size();
            const float * lgd = m.mtp(ph, pt.data(), np, m.n_past() - np + 1, true);
            m.topk_rows(lgd, 0, 1, 1, &d[0], &vs[0]);
            for (int k = 1; k < mtp_d; ++k) {
                lgd = m.mtp(m.mtp_h(), &d[k - 1], 1, m.n_past() + k, true);
                m.topk_rows(lgd, 0, 1, 1, &d[k], &vs[0]);
            }
            in[0] = y;
            for (int k = 0; k < mtp_d; ++k) in[k + 1] = d[k];
            m.forward_n(in.data(), mtp_d + 1);
            m.topk_rows(m.logits_n(0), V, mtp_d + 1, 1, ys.data(), vs.data());
            int a = 0;
            while (a < mtp_d && d[a] == ys[a]) ++a;
            m.commit(a + 1);
            ++cycles; acc_tot += a; ++hist[a];
            for (int k = 0; k < a && !done; ++k) emit(d[k]);
            y = ys[a];
            if (!done) emit(y);
            ph = m.h_n(0);
            pt.assign(d.begin(), d.begin() + a); pt.push_back(y);
        }
        auto t2 = clk::now();
        const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
        fprintf(stderr, "\n\nprefill %d tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", P, tp, P / tp, n_out, tg, n_out / tg);
        fprintf(stderr, "mtp depth %d: %d cycles, %.2f drafts accepted a cycle (%.1f %%), %.2f tokens a cycle; accepted-count histogram:",
                mtp_d, cycles, (double) acc_tot / std::max(1, cycles), 100.0 * acc_tot / std::max(1, cycles * mtp_d),
                (double) (acc_tot + cycles) / std::max(1, cycles));
        for (int k = 0; k <= mtp_d; ++k) fprintf(stderr, " %d", hist[k]);
        fprintf(stderr, "\n");
        return 0;
    }
    auto t0 = clk::now();
    {   // prefill: forward_n chunks (bit-identical to decode(), several columns a matvec), the last token by decode()
        static const bool one = getenv("G9_PREFILL_1") != nullptr;
        const int P = (int) toks.size();
        int s = 0;
        try {
            if (!one && m.pchunk() > 0 && P > NM && !getenv("G9_PREFILL_N")) { m.prefill(toks.data(), P, false); s = P; }   // GEMM prefill
            while (!one && s + 1 < P) { const int n = std::min(NM, P - 1 - s); m.forward_n(&toks[s], n); m.commit(n); s += n; }
        } catch (const std::exception & e) { fprintf(stderr, "g9-gen: chunked prefill off (%s)\n", e.what()); m.reset(); s = 0; }
        for (; s < P; ++s) m.decode(toks[s]);
        for (int32_t t : toks) smp.accept(t);
    }
    const int K = smp.topk_needed();
    std::vector<int32_t> tki(64); std::vector<float> tkv(64);
    auto next = [&]() { if (K) m.topk_to_host(K, tki.data(), tkv.data()); else m.logits_to_host(lg.data()); };
    next();
    auto t1 = clk::now();
    if (!chat) printf("%s", prompt.c_str());
    fflush(stdout);
    int n = 0;
    for (; n < n_gen; ++n) {
        const int32_t t = K ? smp.sample_topk(tki.data(), tkv.data(), K) : smp.sample(lg.data());
        smp.accept(t);
        if (tx.is_eog(t)) break;
        printf("%s", tx.piece(t).c_str());
        fflush(stdout);
        m.decode(t);
        next();
    }
    auto t2 = clk::now();
    const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
    fprintf(stderr, "\n\nprefill %zu tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n", toks.size(), tp,
            toks.size() / tp, n, tg, n / tg);
    return 0;
}
