// g9-server MODEL.gguf [--host H] [--port P] [--ctx N] [--mtp D] [--mtp-file F] [--alias NAME] [--no-think]
//                 [--kv q8_0] [--api-key KEY | --api-key-file F]
// Listens on 127.0.0.1 unless --host says otherwise; with an API key every route but /health needs "Authorization: Bearer KEY".
// OpenAI-compatible HTTP server on ruby: GET /health, GET /v1/models, POST /v1/chat/completions (streaming SSE and
// not). Chat template, tool calls and the reasoning split come from llama.cpp common/chat (Jinja + its output parser
// + its streaming diffs), so they behave as in llama-server. One slot: requests run one at a time, later ones wait.
// The slot keeps its tokens; a request sharing a prefix continues from it, else the longest saved checkpoint of the
// recurrent state (taken after each prompt) is restored. --mtp D: greedy requests (temperature 0) decode with MTP.
#include "httplib.h"
#include <nlohmann/json.hpp>
#include "chat.h"
#include "common.h"
#include "gguf_file.h"
#include "config.h"
#include "qwen35.h"
#include "text.h"
#include "ckpt.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <cmath>
#include <random>

using namespace g9;
using json = nlohmann::ordered_json;
using clk = std::chrono::steady_clock;

struct GenReq {
    SamplerParams sp;
    int max_tokens = 4096;
    std::vector<std::string> stop;
};
struct GenOut {
    std::string text, finish = "stop";
    int n_prompt = 0, n_gen = 0, n_reused = 0, cycles = 0, accepted = 0;
    double t_prompt = 0, t_gen = 0;
};

// length of the valid UTF-8 prefix of s (a piece may end inside a multi-byte character)
static size_t utf8_ok(const std::string & s) {
    size_t i = s.size(), back = 0;
    while (i > 0 && back < 4) {
        const unsigned char c = (unsigned char) s[i - 1];
        if ((c & 0xC0) != 0x80) {   // a lead byte (or ASCII): is its sequence complete?
            const size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
            return back + 1 >= need ? s.size() : i - 1;
        }
        --i; ++back;
    }
    return s.size();
}

// the request's sampling distribution over the K largest logits (sorted, largest first): llama.cpp's chain order
// top_k -> top_p -> min_p (on the raw logits' softmax) -> temp -> softmax. Returns (id, p) of the kept tokens.
static std::vector<std::pair<int32_t, float>> sample_dist(const int32_t * ids, const float * v, int K, const SamplerParams & sp) {
    int n = sp.top_k > 0 ? std::min(K, sp.top_k) : K;
    std::vector<double> p(n);
    auto soft = [&](double t) { double s = 0; for (int i = 0; i < n; ++i) { p[i] = std::exp((v[i] - v[0]) / t); s += p[i]; } for (int i = 0; i < n; ++i) p[i] /= s; };
    if (sp.top_p < 1.f) { soft(1.0); double c = 0; int k = 0; while (k < n) { c += p[k++]; if (c >= sp.top_p) break; } n = std::max(1, k); }
    if (sp.min_p > 0.f) { soft(1.0); int k = 1; while (k < n && p[k] >= sp.min_p * p[0]) ++k; n = k; }
    soft(std::max(1e-6, (double) sp.temp));
    std::vector<std::pair<int32_t, float>> r(n);
    for (int i = 0; i < n; ++i) r[i] = {ids[i], (float) p[i]};
    return r;
}
static int32_t draw(const std::vector<std::pair<int32_t, float>> & d, std::mt19937 & rng, int32_t skip = -1) {
    double tot = 0;
    for (auto & e : d) if (e.first != skip) tot += e.second;
    if (tot <= 0) return d[0].first;
    double u = std::uniform_real_distribution<double>(0.0, tot)(rng);
    for (auto & e : d) { if (e.first == skip) continue; u -= e.second; if (u <= 0) return e.first; }
    for (auto it = d.rbegin(); it != d.rend(); ++it) if (it->first != skip) return it->first;
    return d[0].first;
}

class Engine {
public:
    Engine(const std::string & path, int n_ctx, int mtp_d, const std::string & mtp_file, bool kv_q8) : mtp_d_(mtp_d), n_ctx_(n_ctx) {
        tx = std::make_unique<Text>(path);
        f_.open(path);
        mc_ = load_config(f_);
        if (mc_.arch != Arch::QWEN35) throw std::runtime_error("g9-server: only qwen35 so far");
        QwenOptions o; o.n_ctx = n_ctx; o.load_mtp = mtp_d > 0; o.mtp_path = mtp_file; o.kv_q8 = kv_q8;
        m_ = std::make_unique<Qwen35>(f_, mc_.qwen, o);
        if (mtp_d_ > 0 && !m_->has_mtp()) { fprintf(stderr, "g9-server: no MTP head: --mtp off\n"); mtp_d_ = 0; }
        ck_ = std::make_unique<CheckpointStore>(m_->state_regions(), 4, (size_t) 4 << 30);
    }
    std::unique_ptr<Text> tx;

    // run one request: on_text(text so far, final) after every token; it returns false to cancel (client gone)
    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) {
        std::lock_guard<std::mutex> lk(mu_);
        GenOut out;
        const int N = (int) T.size();
        out.n_prompt = N;
        if (N == 0) throw std::runtime_error("empty prompt");
        if (N + 8 > n_ctx_) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        const int max_new = std::min(r.max_tokens, n_ctx_ - N - 8);
        Qwen35 & m = *m_;
        const hipStream_t st = m.stream();
        const int E = mc_.qwen.n_embd, NM = Qwen35::NMAX, V = m.n_vocab();
        auto t0 = clk::now();
        // ---- prefix reuse
        size_t L = 0;
        while (L < cur_.size() && L < T.size() && cur_[L] == T[L]) ++L;
        if (L < cur_.size() || L >= (size_t) N) {   // the state went past the shared prefix (or covers all of T): restore
            std::vector<int32_t> pre(T.begin(), T.begin() + std::min<size_t>(L, N - 1));
            const size_t rr = ck_->restore_longest(pre, st);
            if (rr == 0) m.reset();
            m.set_n_past((int) rr);
            cur_.assign(T.begin(), T.begin() + rr);
            L = rr;
        }
        out.n_reused = (int) L;
        // ---- prefill T[L..N): forward_n chunks (+ MTP pairs); checkpoint after N - 1 tokens
        int nl = 0;
        auto feed = [&](int s, int e) {
            if (m.pchunk() > 0 && e - s > NM && !getenv("G9_PREFILL_N")) { m.prefill(&T[s], e - s, mtp_d_ > 0); return; }   // GEMM prefill
            while (s < e) {
                const int n = std::min(NM, e - s);
                m.forward_n(&T[s], n);
                m.commit(n);
                if (mtp_d_ > 0) {
                    G9_CK(hipMemcpyAsync(m.hcat(), m.hpend(), E * 4, hipMemcpyDeviceToDevice, st));
                    if (n > 1) G9_CK(hipMemcpyAsync(m.hcat() + E, m.h_n(0), (size_t) (n - 1) * E * 4, hipMemcpyDeviceToDevice, st));
                    G9_CK(hipMemcpyAsync(m.hpend(), m.h_n(n - 1), E * 4, hipMemcpyDeviceToDevice, st));
                    m.mtp(m.hcat(), &T[s], n, s, false);
                }
                nl = n; s += n;
            }
        };
        if ((int) L < N - 1) { feed((int) L, N - 1); ck_->save(std::vector<int32_t>(T.begin(), T.end() - 1), st); }
        feed(N - 1, N);
        cur_ = T;
        const float * row = m.logits_n(nl - 1);
        auto t1 = clk::now();
        out.t_prompt = std::chrono::duration<double>(t1 - t0).count();
        // ---- generation
        size_t maxstop = 0;
        for (auto & s : r.stop) maxstop = std::max(maxstop, s.size());
        bool done = false;
        auto emit = [&](int32_t t) {   // false: stop
            if (done) return false;
            if (tx->is_eog(t)) { out.finish = "stop"; done = true; return false; }
            out.text += tx->piece(t);
            ++out.n_gen;
            for (auto & s : r.stop) {
                const size_t from = out.text.size() > s.size() + 64 ? out.text.size() - s.size() - 64 : 0;
                const size_t p = s.empty() ? std::string::npos : out.text.find(s, from);
                if (p != std::string::npos) { out.text.resize(p); out.finish = "stop"; done = true; return false; }
            }
            if (out.n_gen >= max_new) { out.finish = "length"; done = true; }
            // hold back a possible stop-string start and an unfinished UTF-8 character
            const size_t safe = utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
            if (!on_text(out.text.substr(0, safe), false)) { out.finish = "cancelled"; done = true; }
            return !done;
        };
        const bool use_mtp = mtp_d_ > 0 && r.sp.temp <= 0.f;
        const bool use_smtp = mtp_d_ > 0 && r.sp.temp > 0.f && !getenv("G9_NO_SMTP");
        if (use_smtp) {   // sampled MTP: greedy drafts, accept d with p(d), else draw from p without d
            std::mt19937 rng(r.sp.seed == 0xFFFFFFFFu ? std::random_device{}() : r.sp.seed);
            const int K = std::min(64, r.sp.top_k > 0 ? r.sp.top_k : 64), D = mtp_d_;
            std::vector<int32_t> ki((size_t) (D + 1) * K), d(NM), in(NM);
            std::vector<float> kv((size_t) (D + 1) * K), vs(NM);
            m.topk_rows(row, 0, 1, K, ki.data(), kv.data());
            int32_t y = draw(sample_dist(ki.data(), kv.data(), K, r.sp), rng);
            const float * ph = m.hpend();
            std::vector<int32_t> pt{y};
            if (emit(y)) {
                while (!done && m.n_past() + D + 1 < n_ctx_) {
                    const int np = (int) pt.size();
                    const float * lgd = m.mtp(ph, pt.data(), np, m.n_past() - np + 1, true);
                    m.topk_rows(lgd, 0, 1, 1, &d[0], &vs[0]);
                    for (int k = 1; k < D; ++k) {
                        lgd = m.mtp(m.mtp_h(), &d[k - 1], 1, m.n_past() + k, true);
                        m.topk_rows(lgd, 0, 1, 1, &d[k], &vs[0]);
                    }
                    in[0] = y;
                    for (int k = 0; k < D; ++k) in[k + 1] = d[k];
                    m.forward_n(in.data(), D + 1);
                    m.topk_rows(m.logits_n(0), V, D + 1, K, ki.data(), kv.data());
                    int a = 0;
                    int32_t nxt = -1;
                    for (; a < D; ++a) {
                        const auto pd = sample_dist(ki.data() + (size_t) a * K, kv.data() + (size_t) a * K, K, r.sp);
                        float p = 0.f;
                        for (auto & e : pd) if (e.first == d[a]) p = e.second;
                        if (std::uniform_real_distribution<float>(0.f, 1.f)(rng) < p) continue;   // accepted
                        nxt = draw(pd, rng, d[a]);
                        break;
                    }
                    if (nxt < 0) nxt = draw(sample_dist(ki.data() + (size_t) a * K, kv.data() + (size_t) a * K, K, r.sp), rng);
                    m.commit(a + 1);
                    cur_.push_back(y);
                    for (int k = 0; k < a; ++k) cur_.push_back(d[k]);
                    ++out.cycles; out.accepted += a;
                    for (int k = 0; k < a; ++k) if (!emit(d[k])) break;
                    y = nxt;
                    if (!done) emit(y);
                    ph = m.h_n(0);
                    pt.assign(d.begin(), d.begin() + a); pt.push_back(y);
                }
            }
        } else if (use_mtp) {
            int32_t y; float yv;
            m.topk_rows(row, 0, 1, 1, &y, &yv);
            const float * ph = m.hpend();
            std::vector<int32_t> pt{y}, d(NM), in(NM), ys(NM);
            std::vector<float> vs(NM);
            if (emit(y)) {
                while (!done && m.n_past() + mtp_d_ + 1 < n_ctx_) {
                    const int np = (int) pt.size();
                    const float * lgd = m.mtp(ph, pt.data(), np, m.n_past() - np + 1, true);
                    m.topk_rows(lgd, 0, 1, 1, &d[0], &vs[0]);
                    for (int k = 1; k < mtp_d_; ++k) {
                        lgd = m.mtp(m.mtp_h(), &d[k - 1], 1, m.n_past() + k, true);
                        m.topk_rows(lgd, 0, 1, 1, &d[k], &vs[0]);
                    }
                    in[0] = y;
                    for (int k = 0; k < mtp_d_; ++k) in[k + 1] = d[k];
                    m.forward_n(in.data(), mtp_d_ + 1);
                    m.topk_rows(m.logits_n(0), V, mtp_d_ + 1, 1, ys.data(), vs.data());
                    int a = 0;
                    while (a < mtp_d_ && d[a] == ys[a]) ++a;
                    m.commit(a + 1);
                    cur_.push_back(y);
                    for (int k = 0; k < a; ++k) cur_.push_back(d[k]);
                    ++out.cycles; out.accepted += a;
                    for (int k = 0; k < a; ++k) if (!emit(d[k])) break;
                    y = ys[a];
                    if (!done) emit(y);
                    ph = m.h_n(0);
                    pt.assign(d.begin(), d.begin() + a); pt.push_back(y);
                }
            }
        } else {
            Sampler smp(r.sp, V);
            const int K = smp.topk_needed();
            std::vector<int32_t> ki(64); std::vector<float> kv(64), lg;
            while (!done) {
                int32_t t;
                if (K) { m.topk_rows(row, 0, 1, K, ki.data(), kv.data()); t = smp.sample_topk(ki.data(), kv.data(), K); }
                else { lg.resize(V); G9_CK(hipMemcpy(lg.data(), row, (size_t) V * 4, hipMemcpyDeviceToHost)); t = smp.sample(lg.data()); }
                smp.accept(t);
                if (!emit(t) || m.n_past() + 1 >= n_ctx_) break;
                row = m.decode(t);
                cur_.push_back(t);
            }
        }
        out.t_gen = std::chrono::duration<double>(clk::now() - t1).count();
        on_text(out.text, true);
        return out;
    }

private:
    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<Qwen35> m_;
    std::unique_ptr<CheckpointStore> ck_;
    std::vector<int32_t> cur_;   // the tokens the slot's state holds (n_past of them)
    std::mutex mu_;
    int mtp_d_, n_ctx_;
};

static std::string rand_id(const char * pre) {
    static std::atomic<uint64_t> n{0};
    char b[64]; snprintf(b, sizeof b, "%s%llx%llx", pre, (unsigned long long) time(nullptr), (unsigned long long) ++n);
    return b;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: g9-server MODEL.gguf [--host H] [--port P] [--ctx N] [--mtp D] [--mtp-file F] [--alias NAME] [--no-think]\n"
                        "                 [--kv q8_0] [--api-key KEY | --api-key-file F]\n");
        return 1;
    }
    std::string host = "127.0.0.1", alias, mtp_file, api_key;
    int port = 8080, n_ctx = 32768, mtp_d = 0;
    bool think_default = true, kv_q8 = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() {
            if (i + 1 >= argc) { fprintf(stderr, "g9-server: %s needs a value\n", a.c_str()); exit(1); }
            return std::string(argv[++i]);
        };
        if (a == "--host") host = next();
        else if (a == "--api-key") api_key = next();
        else if (a == "--api-key-file") {   // keeps the key out of the process list
            const std::string p = next();
            FILE * f = fopen(p.c_str(), "rb");
            if (!f) { fprintf(stderr, "g9-server: cannot read %s\n", p.c_str()); return 1; }
            char buf[512]; const size_t n = fread(buf, 1, sizeof buf, f); fclose(f);
            api_key.assign(buf, n);
            while (!api_key.empty() && isspace((unsigned char) api_key.back())) api_key.pop_back();
            if (api_key.empty()) { fprintf(stderr, "g9-server: %s is empty\n", p.c_str()); return 1; }
        }
        else if (a == "--port") port = std::stoi(next());
        else if (a == "--ctx") n_ctx = std::stoi(next());
        else if (a == "--mtp") mtp_d = std::stoi(next());
        else if (a == "--mtp-file") mtp_file = next();
        else if (a == "--alias") alias = next();
        else if (a == "--no-think") think_default = false;
        else if (a == "--kv") kv_q8 = next() == "q8_0";
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (alias.empty()) { alias = argv[1]; alias = alias.substr(alias.find_last_of('/') + 1); }
    Engine eng(argv[1], n_ctx, mtp_d, mtp_file, kv_q8);
    Text & tx = *eng.tx;

    httplib::Server svr;
    if (!api_key.empty())   // every route but /health needs "Authorization: Bearer KEY" (compared in constant time)
        svr.set_pre_routing_handler([&](const httplib::Request & rq, httplib::Response & res) {
            if (rq.path == "/health") return httplib::Server::HandlerResponse::Unhandled;
            const std::string h = rq.get_header_value("Authorization"), want = "Bearer " + api_key;
            unsigned diff = (unsigned) (h.size() ^ want.size());
            for (size_t i = 0; i < want.size(); ++i) diff |= (unsigned) (unsigned char) want[i] ^ (unsigned) (i < h.size() ? (unsigned char) h[i] : 0);
            if (diff == 0) return httplib::Server::HandlerResponse::Unhandled;
            res.status = 401;
            res.set_content("{\"error\":{\"message\":\"invalid or missing API key\",\"type\":\"invalid_request_error\",\"code\":\"invalid_api_key\"}}",
                            "application/json");
            return httplib::Server::HandlerResponse::Handled;
        });
    else if (host != "127.0.0.1" && host != "localhost" && host != "::1")
        fprintf(stderr, "g9-server: warning: listening on %s with no --api-key; anyone who can reach this port can use it\n", host.c_str());
    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
    svr.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        json j = {{"object", "list"}, {"data", json::array({json{{"id", alias}, {"object", "model"}, {"created", (int64_t) time(nullptr)}, {"owned_by", "ruby"}}})}};
        res.set_content(j.dump(), "application/json");
    });
    svr.Post("/v1/chat/completions", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        try { body = json::parse(rq.body); } catch (const std::exception & e) {
            res.status = 400; res.set_content(json{{"error", {{"message", std::string("bad json: ") + e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json"); return;
        }
        // ---- template + parser (llama.cpp common/chat)
        auto cp = std::make_shared<common_chat_params>();
        auto pp = std::make_shared<common_chat_parser_params>();
        std::vector<int32_t> toks;
        GenReq g;
        bool stream = false;
        try {
            common_chat_templates_inputs in;
            in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(body.at("messages").dump()));
            if (body.contains("tools") && !body["tools"].is_null()) in.tools = common_chat_tools_parse_oaicompat(common_json::parse(body["tools"].dump()));
            if (body.contains("tool_choice") && body["tool_choice"].is_string()) in.tool_choice = common_chat_tool_choice_parse_oaicompat(body["tool_choice"].get<std::string>());
            in.parallel_tool_calls = body.value("parallel_tool_calls", false);
            in.add_generation_prompt = true;
            in.use_jinja = true;
            in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
            bool think = think_default;
            if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].contains("enable_thinking")) think = body["chat_template_kwargs"]["enable_thinking"].get<bool>();
            if (body.contains("enable_thinking")) think = body["enable_thinking"].get<bool>();
            in.enable_thinking = think;
            *cp = common_chat_templates_apply(tx.templates(), in);
            *pp = common_chat_parser_params(*cp);
            pp->parser = cp->parser;
            toks = tx.prompt_tokens(*cp);
            stream = body.value("stream", false);
            g.sp.temp = body.value("temperature", 0.6f);
            g.sp.top_p = body.value("top_p", 0.95f);
            g.sp.top_k = body.value("top_k", 20);
            g.sp.min_p = body.value("min_p", 0.0f);
            if (body.contains("seed") && body["seed"].is_number_integer()) g.sp.seed = body["seed"].get<uint32_t>();
            g.max_tokens = body.value("max_completion_tokens", body.value("max_tokens", 8192));
            if (body.contains("stop")) {
                if (body["stop"].is_string()) g.stop.push_back(body["stop"].get<std::string>());
                else if (body["stop"].is_array()) for (auto & s : body["stop"]) g.stop.push_back(s.get<std::string>());
            }
            for (auto & s : cp->additional_stops) g.stop.push_back(s);
        } catch (const std::exception & e) {
            res.status = 400; res.set_content(json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json"); return;
        }
        const std::string id = rand_id("chatcmpl-");
        const int64_t created = time(nullptr);
        auto parse = [pp](const std::string & text, bool partial) {
            try { return common_chat_parse(common_chat_input(text), partial, *pp); }
            catch (const std::exception &) { common_chat_msg m; m.role = "assistant"; m.content = text; return m; }
        };
        auto usage = [](const GenOut & o) {
            return json{{"prompt_tokens", o.n_prompt}, {"completion_tokens", o.n_gen}, {"total_tokens", o.n_prompt + o.n_gen}};
        };
        auto timings = [](const GenOut & o) {
            json t = {{"prompt_n", o.n_prompt - o.n_reused}, {"cache_n", o.n_reused}, {"prompt_ms", o.t_prompt * 1e3},
                      {"predicted_n", o.n_gen}, {"predicted_ms", o.t_gen * 1e3}, {"predicted_per_second", o.t_gen > 0 ? o.n_gen / o.t_gen : 0.0}};
            if (o.cycles) t["draft_accepted_per_cycle"] = (double) o.accepted / o.cycles;
            return t;
        };
        if (!stream) {
            GenOut o;
            try { o = eng.generate(toks, g, [](const std::string &, bool) { return true; }); }
            catch (const std::exception & e) { res.status = 500; res.set_content(json{{"error", {{"message", e.what()}}}}.dump(), "application/json"); return; }
            const common_chat_msg msg = parse(o.text, false);
            json mj = json::parse(msg.to_json_oaicompat().dump());
            mj["role"] = "assistant";
            if (mj.contains("tool_calls")) for (auto & tc : mj["tool_calls"]) if (!tc.contains("id") || tc["id"].get<std::string>().empty()) tc["id"] = rand_id("call_");
            const std::string fin = !msg.tool_calls.empty() ? "tool_calls" : o.finish;
            json j = {{"id", id}, {"object", "chat.completion"}, {"created", created}, {"model", alias},
                      {"choices", json::array({json{{"index", 0}, {"message", mj}, {"finish_reason", fin}}})},
                      {"usage", usage(o)}, {"timings", timings(o)}};
            res.set_content(j.dump(), "application/json");
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [&eng, toks, g, id, created, alias, parse, usage, timings](size_t, httplib::DataSink & sink) {
            auto send = [&](const json & j) { const std::string s = "data: " + j.dump() + "\n\n"; return sink.write(s.data(), s.size()); };
            auto chunk = [&](const json & delta, const json & fin) {
                return json{{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", alias},
                            {"choices", json::array({json{{"index", 0}, {"delta", delta}, {"finish_reason", fin}}})}};
            };
            send(chunk(json{{"role", "assistant"}, {"content", nullptr}}, nullptr));
            common_chat_msg prev;
            bool any_tool = false;
            auto push = [&](const std::string & text, bool final) {
                const common_chat_msg cur = parse(text, !final);
                for (auto & d : common_chat_msg_diff::compute_diffs(prev, cur)) {
                    json delta = json::object();
                    if (!d.reasoning_content_delta.empty()) delta["reasoning_content"] = d.reasoning_content_delta;
                    if (!d.content_delta.empty()) delta["content"] = d.content_delta;
                    if (d.tool_call_index != std::string::npos) {
                        any_tool = true;
                        json tc = {{"index", d.tool_call_index}};
                        if (!d.tool_call_delta.id.empty() || !d.tool_call_delta.name.empty()) {   // a call's first delta: its id
                            tc["id"] = d.tool_call_delta.id.empty() ? rand_id("call_") : d.tool_call_delta.id; tc["type"] = "function";
                        }
                        json fn = json::object();
                        if (!d.tool_call_delta.name.empty()) fn["name"] = d.tool_call_delta.name;
                        fn["arguments"] = d.tool_call_delta.arguments;
                        tc["function"] = fn;
                        delta["tool_calls"] = json::array({tc});
                    }
                    if (!delta.empty() && !send(chunk(delta, nullptr))) return false;
                }
                prev = cur;
                return true;
            };
            GenOut o;
            try { o = eng.generate(toks, g, push); }
            catch (const std::exception & e) { send(json{{"error", {{"message", e.what()}}}}); sink.done(); return false; }
            json last = chunk(json::object(), any_tool ? std::string("tool_calls") : o.finish);
            last["usage"] = usage(o); last["timings"] = timings(o);
            send(last);
            const std::string dn = "data: [DONE]\n\n";
            sink.write(dn.data(), dn.size());
            sink.done();
            return true;
        });
    });
    fprintf(stderr, "g9-server: %s on http://%s:%d (ctx %d, mtp %d)\n", alias.c_str(), host.c_str(), port, n_ctx, mtp_d);
    if (!svr.listen(host, port)) { fprintf(stderr, "g9-server: cannot listen on %s:%d\n", host.c_str(), port); return 1; }
    return 0;
}
