#include "text.h"
#include "llama.h"
#include "common.h"
#include "chat.h"
#include <stdexcept>
#include <cstdlib>
#include <cstdio>
#include <cctype>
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

// end of the JSON value at s[i] (after leading whitespace): one past it, npos if s ends first; *bad: it is malformed
static size_t ink_json_end(const std::string & s, size_t i, bool * bad) {
    *bad = false;
    while (i < s.size() && isspace((unsigned char) s[i])) ++i;
    if (i >= s.size()) return std::string::npos;
    const char c = s[i];
    if (c != '{' && c != '[' && c != '"') {   // a scalar ends at a delimiter, so not at the end of s
        size_t j = i;
        while (j < s.size() && (isalnum((unsigned char) s[j]) || s[j] == '-' || s[j] == '+' || s[j] == '.')) ++j;
        if (j == i) *bad = true;
        return j < s.size() || j == i ? j : std::string::npos;
    }
    int depth = 0;
    bool str = false;
    for (size_t j = i; j < s.size(); ++j) {
        const char x = s[j];
        if (str) {
            if (x == '\\') ++j;
            else if (x == '"') { str = false; if (depth == 0) return j + 1; }
        } else if (x == '"') str = true;
        else if (x == '{' || x == '[') ++depth;
        else if (x == '}' || x == ']') { if (--depth <= 0) { if (depth < 0) *bad = true; return j + 1; } }
    }
    return std::string::npos;
}

// the JSON of one <|content_invoke_tool_json|> block, so far. The call is known once the JSON's "name" is
// (the template writes {"name":"NAME","args":{...}}); from then on it only grows (streaming diffs need that): args
// = the raw args text so far. Returns false while nothing can be said yet (partial) or when the block is no call.
static bool ink_tool_call(const std::string & body, common_chat_tool_call & tc) {
    size_t i = 0;
    auto ws = [&]() { while (i < body.size() && isspace((unsigned char) body[i])) ++i; };
    auto lit = [&](const char * t) {   // 1: matched, 0: body ended inside it, -1: mismatch
        ws();
        for (size_t k = 0; t[k]; ++k, ++i) {
            if (i >= body.size()) return 0;
            if (body[i] != t[k]) return -1;
        }
        return 1;
    };
    if (lit("{") != 1 || lit("\"name\"") != 1 || lit(":") != 1) return false;
    ws();
    bool bad = false;
    const size_t ne = ink_json_end(body, i, &bad);
    if (ne == std::string::npos || bad || body[i] != '"') return false;
    try { tc.name = common_json::parse(body.substr(i, ne - i)).get<std::string>(); } catch (const std::exception &) { return false; }
    i = ne;
    tc.arguments.clear();
    if (lit(",") != 1 || lit("\"args\"") != 1 || lit(":") != 1) return true;   // the name alone, so far
    ws();
    const size_t ae = ink_json_end(body, i, &bad);
    tc.arguments = body.substr(i, ae == std::string::npos ? std::string::npos : ae - i);
    return true;
}

// the whole block, closed, that ink_tool_call could not read (keys in another order, say): the call if the JSON has a
// string "name" and an "args" object, else false
static bool ink_tool_call_any(const std::string & body, common_chat_tool_call & tc) {
    try {
        const common_json j = common_json::parse(body);
        if (!j.is_object() || !j.contains("name") || !j.at("name").is_string()) return false;
        tc.name = j.at("name").get<std::string>();
        tc.arguments = j.contains("args") ? j.at("args").dump() : "{}";
        return true;
    } catch (const std::exception &) { return false; }
}

common_chat_msg Text::inkling_parse(const std::string & text, bool tools, bool partial, size_t * end_at) {
    if (end_at) *end_at = std::string::npos;
    static const std::string H = "<|message_model|>", TH = "<|content_thinking|>", TX = "<|content_text|>",
                             TJ = "<|content_invoke_tool_json|>", END = "<|end_message|>";
    common_chat_msg m;
    m.role = "assistant";
    enum { OUT, HEAD, THINK, CONTENT, TOOL } st = OUT;
    std::string label, body;   // HEAD: the text after the header; TOOL: the label and the JSON so far
    auto sink = [&](const std::string & s) {
        if (st == THINK) m.reasoning_content += s;
        else if (st == HEAD) label += s;
        else if (st == TOOL) body += s;
        else m.content += s;
    };
    auto close_tool = [&](bool closed) {   // a tool block ends (or the text does, inside one)
        common_chat_tool_call tc;
        if (tools && (ink_tool_call(body, tc) || ((closed || !partial) && ink_tool_call_any(body, tc)))) m.tool_calls.push_back(tc);
        else if (!partial || closed || !tools) m.content += label + TJ + body + (closed ? END : "");   // not a call: as text
        label.clear(); body.clear();
    };
    size_t i = 0;
    while (i < text.size()) {
        const size_t p = text.find("<|", i);
        if (p == std::string::npos) {   // partial: a last '<' may start a control token
            sink(text.substr(i, text.size() - i - (partial && text.back() == '<' ? 1 : 0)));
            break;
        }
        sink(text.substr(i, p - i));
        auto at = [&](const std::string & t) { return text.compare(p, t.size(), t) == 0; };
        if (at(TH) || at(TX) || at(TJ)) {
            const bool tj = at(TJ);
            if (st == TOOL) close_tool(true);   // a block token inside an open tool block: that block is over
            if (!tj) { m.content += label; label.clear(); }   // a name before a thinking or text block: kept as text
            i = p + (at(TH) ? TH.size() : at(TX) ? TX.size() : TJ.size());
            st = at(TH) ? THINK : at(TX) ? CONTENT : TOOL;
        } else if (at(END)) {
            if (st == TOOL) close_tool(true);
            else if (st == HEAD) { m.content += label; label.clear(); }
            st = OUT; i = p + END.size();
            if (end_at) *end_at = i;
        } else if (at(H)) {
            if (st == TOOL) close_tool(true);   // a header inside an open tool block: that block is over
            else if (st == HEAD) { m.content += label; label.clear(); }
            st = HEAD; i = p + H.size();
        } else if (partial && text.find("|>", p) == std::string::npos) {
            break;   // a control token cut off at the end: wait for the rest
        } else { sink("<|"); i = p + 2; }
    }
    if (st == TOOL) close_tool(false);
    else if (st == HEAD && !partial) m.content += label;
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
