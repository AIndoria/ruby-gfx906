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

using namespace g9;
using clk = std::chrono::steady_clock;

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-gen MODEL.gguf [-p PROMPT] [--chat] [--no-think] [-n N] [--temp T] ...\n"); return 1; }
    std::string prompt = "The capital of France is";
    bool chat = false, think = true, show = false;
    int n_gen = 128, n_ctx = 4096;
    SamplerParams sp;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "-p") prompt = next();
        else if (a == "--chat") chat = true;
        else if (a == "--no-think") think = false;
        else if (a == "--show-prompt") show = true;
        else if (a == "-n") n_gen = std::stoi(next());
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
    QwenOptions o; o.n_ctx = n_ctx; o.load_mtp = false;
    Qwen35 m(f, mc.qwen, o);
    if ((int) toks.size() + n_gen > n_ctx) { fprintf(stderr, "prompt + n exceeds ctx %d\n", n_ctx); return 1; }

    Sampler smp(sp, m.n_vocab());
    std::vector<float> lg(m.n_vocab());
    auto t0 = clk::now();
    for (int32_t t : toks) { m.decode(t); smp.accept(t); }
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
