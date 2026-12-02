#include "text.h"
#include "llama.h"
#include "common.h"
#include "chat.h"
#include <stdexcept>
#include <cstdlib>
#include <cstdio>
#include "gguf.h"

namespace g9 {

Text::Text(const std::string & path) {
    static bool inited = false;
    if (!inited) { llama_backend_init(); llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_WARN) fputs(t, stderr); }, nullptr); inited = true; }
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    // the vendored llama.cpp knows inkling2 but not its looped variant; the vocabulary and template are the same
    // (tokenizer.* keys, no arch prefix), and a vocab-only load reads nothing arch-specific, so load it as inkling2
    std::vector<llama_model_kv_override> ov;
    {
        gguf_init_params gp = {true, nullptr};
        if (gguf_context * g = gguf_init_from_file(path.c_str(), gp)) {
            const int64_t k = gguf_find_key(g, "general.architecture");
            if (k >= 0 && std::string(gguf_get_val_str(g, k)) == "inkling2_loop") {
                llama_model_kv_override o{};
                o.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
                snprintf(o.key, sizeof(o.key), "general.architecture");
                snprintf(o.val_str, sizeof(o.val_str), "inkling2");
                ov.push_back(o);
                ov.push_back(llama_model_kv_override{});   // terminator: empty key
            }
            gguf_free(g);
        }
    }
    if (!ov.empty()) mp.kv_overrides = ov.data();
    model_ = llama_model_load_from_file(path.c_str(), mp);
    if (!model_) throw std::runtime_error("Text: could not load vocab from " + path);
    vocab_ = llama_model_get_vocab(model_);
    tmpl_ = common_chat_templates_init(model_, "").release();
}

Text::~Text() {
    if (tmpl_) common_chat_templates_deleter()(tmpl_);
    if (model_) llama_model_free(model_);
}

std::vector<int32_t> Text::tokenize(const std::string & s, bool add_special, bool parse_special) const {
    return common_tokenize(vocab_, s, add_special, parse_special);
}

std::string Text::piece(int32_t tok, bool special) const { return common_token_to_piece(vocab_, tok, special); }
bool Text::is_eog(int32_t tok) const { return llama_vocab_is_eog(vocab_, tok); }
int Text::n_vocab() const { return llama_vocab_n_tokens(vocab_); }

std::vector<int32_t> Text::chat_tokens(const std::vector<ChatMsg> & msgs, bool add_gen, bool thinking, std::string * rendered) const {
    const common_chat_params p = chat_params(msgs, add_gen, thinking);
    if (rendered) *rendered = p.prompt.str();
    return prompt_tokens(p);
}

common_chat_params Text::chat_params(const std::vector<ChatMsg> & msgs, bool add_gen, bool thinking) const {
    common_chat_templates_inputs in;
    for (auto & m : msgs) {
        common_chat_msg cm;
        cm.role = m.role;
        cm.content = m.content;
        in.messages.push_back(cm);
    }
    in.add_generation_prompt = add_gen;
    in.use_jinja = true;
    in.enable_thinking = thinking;
    if (!thinking && inkling_chat()) in.chat_template_kwargs["reasoning_effort"] = "0";   // the template ignores enable_thinking
    return common_chat_templates_apply(tmpl_, in);
}

bool Text::inkling_chat() const {
    const std::string s = common_chat_templates_source(tmpl_);
    return s.find("<|content_thinking|>") != std::string::npos && s.find("reasoning_effort") != std::string::npos;
}

common_chat_msg Text::inkling_parse(const std::string & text) {
    static const std::string H = "<|message_model|>", TH = "<|content_thinking|>", TX = "<|content_text|>", END = "<|end_message|>";
    common_chat_msg m;
    m.role = "assistant";
    std::string * cur = nullptr;   // the open block; none: text goes to the content
    size_t i = 0;
    while (i < text.size()) {
        const size_t p = text.find("<|", i);
        (cur ? *cur : m.content) += text.substr(i, p == std::string::npos ? std::string::npos : p - i);
        if (p == std::string::npos) break;
        auto at = [&](const std::string & t) { return text.compare(p, t.size(), t) == 0; };
        if (at(TH)) { cur = &m.reasoning_content; i = p + TH.size(); }
        else if (at(TX)) { cur = &m.content; i = p + TX.size(); }
        else if (at(END)) { cur = nullptr; i = p + END.size(); }
        else if (at(H)) i = p + H.size();
        else { (cur ? *cur : m.content) += "<|"; i = p + 2; }
    }
    return m;
}

std::vector<int32_t> Text::prompt_tokens(const common_chat_params & p) const {
    std::vector<int32_t> out;
    bool first = true;
    for (auto & part : p.prompt.parts) {
        // BOS only once, at the start (tokenize adds it when the vocab says so)
        auto t = common_tokenize(vocab_, part.text, first, !part.is_input);
        out.insert(out.end(), t.begin(), t.end());
        first = false;
    }
    return out;
}

Sampler::Sampler(const SamplerParams & p, int n_vocab) : n_vocab_(n_vocab) {
    chain_ = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (p.temp <= 0.f) {
        llama_sampler_chain_add(chain_, llama_sampler_init_greedy());
    } else {
        if (p.top_k > 0) llama_sampler_chain_add(chain_, llama_sampler_init_top_k(p.top_k));
        if (p.top_p < 1.f) llama_sampler_chain_add(chain_, llama_sampler_init_top_p(p.top_p, 1));
        if (p.min_p > 0.f) llama_sampler_chain_add(chain_, llama_sampler_init_min_p(p.min_p, 1));
        llama_sampler_chain_add(chain_, llama_sampler_init_temp(p.temp));
        llama_sampler_chain_add(chain_, llama_sampler_init_dist(p.seed));
    }
    cand_.resize(sizeof(llama_token_data) * n_vocab);
    k_need_ = p.temp <= 0.f ? 1 : p.top_k > 0 && p.top_k <= 64 ? p.top_k : 0;
    if (getenv("G9_NO_TOPK")) k_need_ = 0;
}

Sampler::~Sampler() { if (chain_) llama_sampler_free(chain_); }

int32_t Sampler::sample(const float * logits) {
    auto * c = (llama_token_data *) cand_.data();
    for (int i = 0; i < n_vocab_; ++i) c[i] = {i, logits[i], 0.f};
    llama_token_data_array a{c, (size_t) n_vocab_, -1, false};
    llama_sampler_apply(chain_, &a);
    return a.data[a.selected].id;
}

int32_t Sampler::sample_topk(const int32_t * ids, const float * vals, int k) {
    auto * c = (llama_token_data *) cand_.data();
    for (int i = 0; i < k; ++i) c[i] = {ids[i], vals[i], 0.f};
    llama_token_data_array a{c, (size_t) k, -1, true};   // sorted, largest first
    llama_sampler_apply(chain_, &a);
    return a.data[a.selected].id;
}

void Sampler::accept(int32_t tok) { llama_sampler_accept(chain_, tok); }

} // namespace g9
