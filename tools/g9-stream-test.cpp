// g9-stream-test: CPU only. Drives tools/g9-stream.h with scripted parses: steps that lose a tool call or text, parses
// that throw, and the final-step fallback.
#include "g9-stream.h"
#include <cstdio>
#include <stdexcept>

static int fails = 0;

static common_chat_msg msg(const std::string & r, const std::string & c, const std::string & args = "") {
    common_chat_msg m;
    m.role = "assistant"; m.reasoning_content = r; m.content = c;
    if (!args.empty()) { common_chat_tool_call t; t.name = "read"; t.arguments = args; t.id = "c1"; m.tool_calls.push_back(t); }
    return m;
}

struct Client {
    StreamGuard g;
    std::string r, c, a;
    void step(const std::string & text, bool final, const common_chat_msg * m) {   // m null: the parse throws
        auto d = g.step(text, final, [&](const std::string &, bool) -> common_chat_msg {
            if (!m) throw std::runtime_error("no parse");
            return *m;
        });
        for (auto & x : d) { r += x.reasoning_content_delta; c += x.content_delta; a += x.tool_call_delta.arguments; }
    }
    void want(const char * name, const std::string & wr, const std::string & wc, const std::string & wa) {
        const bool ok = r == wr && c == wc && a == wa;
        printf("%s %s\n", ok ? "PASS" : "FAIL", name);
        if (!ok) { ++fails; printf("  reasoning [%s] content [%s] args [%s]\n", r.c_str(), c.c_str(), a.c_str()); }
    }
};

int main() {
    {   // the reported failure: a step loses the call, the next one has it again
        Client k; auto m1 = msg("hm", "", "{"), m2 = msg("hm", ""), m3 = msg("hm", "", "{\"p\":1}");
        k.step("aaaa", false, &m1); k.step("aaaaa", false, &m2); k.step("aaaaaaaa", true, &m3);
        k.want("lost call skipped, then caught up", "hm", "", "{\"p\":1}");
    }
    {
        Client k; auto m1 = msg("", "He"), m2 = msg("", "Hello");
        k.step("He", false, &m1); k.step("Hel", false, nullptr); k.step("Hello", true, &m2);
        k.want("a throwing partial parse is skipped", "", "Hello", "");
    }
    {   // final fails after reasoning and content were sent: only the unsent tail, no thinking again
        Client k; auto m1 = msg("think", "Hi");
        k.step("think</think>Hi", false, &m1); k.step("think</think>Hi there", true, nullptr);
        k.want("final throws: only the tail", "think", "Hi there", "");
    }
    {
        Client k;
        k.step("raw <x", false, nullptr); k.step("raw <x> reply", true, nullptr);
        k.want("final throws, nothing sent: the whole reply", "", "raw <x> reply", "");
    }
    {   // nothing visible sent yet although a partial parse succeeded
        Client k; auto m0 = msg("", "");
        k.step("<tool", false, &m0); k.step("<tool junk", true, nullptr);
        k.want("final throws, only empty steps: the whole reply", "", "<tool junk", "");
    }
    {
        Client k; auto m1 = msg("hm", "", "{\"p\""), m2 = msg("hm", "");
        k.step("abc", false, &m1); k.step("abcdef", true, &m2);
        k.want("final loses a sent call: call kept, no text", "hm", "", "{\"p\"");
    }
    {
        Client k; auto m1 = msg("", "Hello");
        k.step("Hello STOP", false, &m1); k.step("Hello", true, nullptr);
        k.want("final text cut by a stop string: nothing extra", "", "Hello", "");
    }
    printf(fails ? "FAILED: %d\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
