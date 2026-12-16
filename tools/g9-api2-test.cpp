// g9-api2-test: CPU only, no model. The 16 Dec audit's API fixes:
// - G9_PEN_ONCE: the penalties see each reply token once (2.1.2 counted it twice: frequency_penalty doubled, the
//   repeat_last_n window halved);
// - G9_CUT_CALL: a reply that reached max_tokens inside a tool call is a cut reply, not a call.
// Run with G9_PEN_ONCE=0 or G9_CUT_CALL=0 to see 2.1.2's behaviour fail the matching case.
#include "g9-stream.h"
#include "text.h"
#include <cstdio>
#include <vector>

static int fails = 0;
static void check(bool ok, const char * name) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++fails;
}

int main() {
    const int V = 16;
    {   // frequency_penalty 1: a token the reply holds once loses 1 (2.1.2: 2)
        g9::SamplerParams sp;
        sp.temp = 0; sp.freq_pen = 1.0f;
        g9::Sampler s(sp, V);
        s.accept(5);
        std::vector<float> lg(V, -5.f);
        lg[5] = 2.0f; lg[7] = 0.5f;
        const int32_t t = s.sample(lg.data());
        check(t == 5, "frequency_penalty counts a token once (5: 2.0 - 1 > 0.5)");
    }
    {   // repeat_last_n 2: the last two tokens are penalised (2.1.2: only the last one)
        g9::SamplerParams sp;
        sp.temp = 0; sp.pres_pen = 1.0f; sp.pen_last_n = 2;
        g9::Sampler s(sp, V);
        s.accept(3); s.accept(4);
        std::vector<float> lg(V, -5.f);
        lg[3] = 1.5f; lg[9] = 1.0f;
        const int32_t t = s.sample(lg.data());
        check(t == 9, "repeat_last_n 2 covers the last two tokens (3 penalised: 0.5 < 1.0)");
    }
    {   // a call cut by max_tokens: its arguments never closed
        StreamGuard half, whole, none;
        common_chat_tool_call c; c.name = "write_file"; c.id = "c1";
        c.arguments = "{\"path\":\"/a.txt\",\"content\":\"line one\\nline";
        half.prev.tool_calls.push_back(c);
        c.arguments = "{\"path\":\"/a.txt\",\"content\":\"line one\"}";
        whole.prev.tool_calls.push_back(c);
        none.prev.content = "Hi";
        check(cut_in_call(half, "length"), "a call cut by max_tokens is a cut reply");
        check(!cut_in_call(half, "stop"), "... not on a stop end (2.1.2's own check handles that)");
        check(!cut_in_call(whole, "length"), "a whole call at max_tokens stays a call");
        check(!cut_in_call(none, "length"), "a text reply at max_tokens: nothing to do");
    }
    printf(fails ? "FAILED: %d\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
