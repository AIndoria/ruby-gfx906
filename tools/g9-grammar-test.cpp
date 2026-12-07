// g9-grammar-test MODEL.gguf (vocab only, CPU): the tool-call grammar on the sampler (issue 11: a shell command written
// where the function name belongs)
#include "text.h"
#include "chat.h"
#include <cstdio>
#include <cmath>
using namespace g9;
static int fails = 0;
#define CHECK(c, what) do { const bool ok_ = (c); printf("%s: %s\n", ok_ ? "PASS" : "FAIL", what); if (!ok_) ++fails; } while (0)
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-grammar-test MODEL.gguf\n"); return 2; }
    Text tx(argv[1]);
    common_chat_templates_inputs in;
    in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(R"([{"role":"user","content":"run apiq"}])"));
    in.tools = common_chat_tools_parse_oaicompat(common_json::parse(R"([{"type":"function","function":{"name":"bash","description":"run a command","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}},"required":["command"]}}}])"));
    in.add_generation_prompt = true; in.use_jinja = true; in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK; in.enable_thinking = true;
    const common_chat_params cp = common_chat_templates_apply(tx.templates(), in);
    printf("grammar %zu bytes, lazy %d, triggers %zu\n", cp.grammar.size(), (int) cp.grammar_lazy, cp.grammar_triggers.size());
    SamplerParams sp; sp.temp = 0;
    Sampler s(sp, tx.n_vocab());
    CHECK(s.set_tool_grammar(tx, cp), "grammar set");
    auto ids = [&](const std::string & t) { return tx.tokenize(t, false, true); };
    auto feed = [&](const std::string & t) { for (int32_t k : ids(t)) { if (!s.allowed(k)) return false; s.accept(k); } return true; };
    CHECK(!s.constrained(), "idle while the template's thinking is open");
    CHECK(feed("I will call <tool_call>\n<function=nonsense in the thinking\n"), "thinking is free, a <tool_call> in it too");
    CHECK(feed("</think>\n\nOK.\n\n"), "end of thinking and plain content");
    CHECK(feed("<tool_call>\n<function="), "<tool_call> then <function=");
    CHECK(!s.allowed(ids("apiq")[0]), "a command where the function name belongs is rejected");
    CHECK(!s.allowed(ids("<|im_end|>")[0]), "cannot stop inside a call");
    {
        std::vector<float> lg(tx.n_vocab(), 0.f); lg[ids("apiq")[0]] = 50.f; lg[ids("bash")[0]] = 10.f;
        int32_t ki[64]; float kv[64];
        const int n = s.topk_allowed(lg.data(), 64, ki, kv);
        CHECK(n >= 1 && ki[0] == ids("bash")[0], "the fallback picks the allowed tool name");
    }
    CHECK(feed("bash>\n<parameter=command>\napiq -n 20 'org.cef.browser.CefPaintEvent.*'\n</parameter>\n"), "a well-formed command parameter");
    CHECK(feed("<parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call>"), "integer parameter and close");
    CHECK(s.allowed(ids("<|im_end|>")[0]), "may stop after the call");
    {   // a thought that names the tags, then a real call: the call must be read, the mention stays reasoning
        common_chat_parser_params pp(cp);
        pp.parser = cp.parser;
        const std::string think = "The text has <tool_call> and </tool_call> in it. Just write it.";
        const std::string reply = think + "\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>";
        const common_chat_msg m = common_chat_parse(common_chat_input(reply), false, pp);
        CHECK(m.tool_calls.size() == 1 && m.tool_calls[0].name == "bash" && m.content.empty(), "<tool_call> named in the thinking does not break the call after it");
        CHECK(m.reasoning_content.find("</tool_call> in it") != std::string::npos, "the mention stays in the reasoning");
        bool grows = true;
        common_chat_msg prev;
        for (size_t n = 1; n <= reply.size(); ++n) {
            try { const common_chat_msg s = common_chat_parse(common_chat_input(reply.substr(0, n)), true, pp);
                  if (s.reasoning_content.compare(0, prev.reasoning_content.size(), prev.reasoning_content) != 0 || !s.content.empty()) grows = false;
                  prev = s; }
            catch (const std::exception &) {}
        }
        CHECK(grows, "streamed byte by byte the reasoning only grows and nothing leaks into the content");
    }
    {   // a value with its own </parameter> line: do not force a cut-off call, but still correct an invented parameter
        auto start = [&](Sampler & q) {
            q.set_tool_grammar(tx, cp);
            for (int32_t k : ids("x</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\n<a>\n</parameter>\n")) q.accept(k);
        };
        auto walk = [&](Sampler & q, const std::string & t) {   // feeds t; true once the grammar let go
            for (int32_t k : ids(t)) { if (!q.allowed(k) && q.release_if_cut(k)) return true; if (!q.allowed(k)) return false; q.accept(k); }
            return false;
        };
        Sampler a(sp, tx.n_vocab()); start(a);
        CHECK(walk(a, "</a>\n</parameter>\n</function>\n</tool_call>") && !a.constrained(), "content going on after </parameter>: grammar released");
        Sampler b(sp, tx.n_vocab()); start(b);
        CHECK(!walk(b, "</function>\n</tool_call>") && b.constrained(), "a normal end of call is untouched");
        Sampler c(sp, tx.n_vocab()); start(c);
        CHECK(!walk(c, "<parameter=bogus>") && c.constrained(), "an invented parameter name is still refused, not released");
        common_chat_parser_params pp(cp);
        pp.parser = cp.parser;
        bool call = false;
        try { call = !common_chat_parse(common_chat_input("x\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\n<a>\n</parameter>\n</a>\n</parameter>\n</function>\n</tool_call>"), false, pp).tool_calls.empty(); }
        catch (const std::exception &) {}
        CHECK(!call, "the released reply is not read as a cut-off call");
    }
    printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails != 0;
}
