// g9-inktools-test [chat_template.jinja]
// CPU only, no model weights, no GPU. Checks Text::inkling_parse (Inkling 2 Mini / Caveling reply blocks) on sample
// raw replies: reasoning / content / tool calls, and that streaming it byte by byte gives diffs that add up to the
// final message (common_chat_msg_diff throws when a later parse does not extend an earlier one).
// With the Inkling chat template file: renders a tools request and a multi-turn tool conversation (OpenAI JSON, as
// g9-server gets it) and checks the tool declaration, the assistant's call block and the tool result, then parses
// the rendered call block back.
#include "text.h"
#include "chat.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using g9::Text;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; printf("  FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); printf(__VA_ARGS__); printf("\n"); } } while (0)

static std::string norm(const std::string & j) {   // a JSON text, canonical ("<bad>" if not JSON)
    try { return common_json::parse(j).dump(); } catch (const std::exception &) { return "<bad>"; }
}

struct Want {
    std::string reasoning, content;
    std::vector<std::pair<std::string, std::string>> calls;   // name, args JSON (compared parsed); args "=raw:..." compares text
};

static void run(const char * name, const std::string & text, bool tools, const Want & w) {
    printf("[%s]\n", name);
    const common_chat_msg fin = Text::inkling_parse(text, tools, false);
    CHECK(fin.reasoning_content == w.reasoning, "reasoning '%s'", fin.reasoning_content.c_str());
    CHECK(fin.content == w.content, "content '%s'", fin.content.c_str());
    CHECK(fin.tool_calls.size() == w.calls.size(), "%zu calls", fin.tool_calls.size());
    for (size_t k = 0; k < fin.tool_calls.size() && k < w.calls.size(); ++k) {
        const auto & tc = fin.tool_calls[k];
        CHECK(tc.name == w.calls[k].first, "call %zu name '%s'", k, tc.name.c_str());
        const std::string & wa = w.calls[k].second;
        if (wa.rfind("=raw:", 0) == 0) CHECK(tc.arguments == wa.substr(5), "call %zu args '%s'", k, tc.arguments.c_str());
        else CHECK(norm(tc.arguments) == norm(wa), "call %zu args '%s' want %s", k, tc.arguments.c_str(), wa.c_str());
    }
    // stream it: every byte prefix (cuts control tokens too, as a stop-string hold-back can), then the final text
    common_chat_msg prev;
    std::string r, c;
    std::vector<std::string> nm, args;
    bool ok = true;
    for (size_t n = 1; n <= text.size() + 1 && ok; ++n) {
        const bool last = n == text.size() + 1;
        const common_chat_msg cur = Text::inkling_parse(last ? text : text.substr(0, n), tools, !last);
        try {
            for (auto & d : common_chat_msg_diff::compute_diffs(prev, cur)) {
                r += d.reasoning_content_delta;
                c += d.content_delta;
                if (d.tool_call_index != std::string::npos) {
                    if (d.tool_call_index >= nm.size()) { nm.resize(d.tool_call_index + 1); args.resize(d.tool_call_index + 1); }
                    if (!d.tool_call_delta.name.empty()) nm[d.tool_call_index] = d.tool_call_delta.name;
                    args[d.tool_call_index] += d.tool_call_delta.arguments;
                }
            }
        } catch (const std::exception & e) {
            CHECK(false, "stream diff at %zu bytes: %s", n, e.what());
            ok = false;
        }
        prev = cur;
    }
    if (!ok) return;
    CHECK(r == fin.reasoning_content, "streamed reasoning '%s'", r.c_str());
    CHECK(c == fin.content, "streamed content '%s'", c.c_str());
    CHECK(nm.size() == fin.tool_calls.size(), "streamed %zu calls", nm.size());
    for (size_t k = 0; k < nm.size() && k < fin.tool_calls.size(); ++k) {
        CHECK(nm[k] == fin.tool_calls[k].name, "streamed call %zu name '%s'", k, nm[k].c_str());
        CHECK(args[k] == fin.tool_calls[k].arguments, "streamed call %zu args '%s'", k, args[k].c_str());
    }
}

static const std::string H = "<|message_model|>", TH = "<|content_thinking|>", TX = "<|content_text|>",
                         TJ = "<|content_invoke_tool_json|>", E = "<|end_message|>";

static void parser_cases() {
    run("think + text", H + TH + "The user greets me." + E + H + TX + "Hello! <b>hi</b> a<|b" + E, true,
        {"The user greets me.", "Hello! <b>hi</b> a<|b", {}});
    run("think + call", H + TH + "Need the weather." + E + H + "get_weather" + TJ + R"({"name":"get_weather","args":{"city":"Paris","unit":"c"}})" + E, true,
        {"Need the weather.", "", {{"get_weather", R"({"city":"Paris","unit":"c"})"}}});
    run("text + 2 calls, nested args",
        H + TX + "Checking both." + E +
        H + "search" + TJ + R"({"name":"search","args":{"q":"a } b \" c","opts":{"n":3,"tags":["x","y"]},"exact":true}})" + E +
        H + "get_time" + TJ + R"({"name":"get_time","args":{}})" + E, true,
        {"", "Checking both.", {{"search", R"({"q":"a } b \" c","opts":{"n":3,"tags":["x","y"]},"exact":true})"}, {"get_time", "{}"}}});
    run("no name before the token", H + TJ + R"({"name":"get_weather","args":{"city":"Oslo"}})" + E, true,
        {"", "", {{"get_weather", R"({"city":"Oslo"})"}}});
    run("spaces in the JSON", H + "f" + TJ + "{ \"name\" : \"f\" ,\n \"args\" : { \"a\" : 1 } }" + E, true,
        {"", "", {{"f", "=raw:{ \"a\" : 1 }"}}});
    run("keys in another order", H + "f" + TJ + R"({"args":{"a":[1,2]},"name":"f"})" + E, true,
        {"", "", {{"f", R"({"a":[1,2]})"}}});
    run("tools off: block stays text", H + "f" + TJ + R"({"name":"f","args":{}})" + E, false,
        {"", "f" + TJ + R"({"name":"f","args":{}})" + E, {}});
    run("not JSON: block as text", H + "f" + TJ + "call f please" + E, true,
        {"", "f" + TJ + "call f please" + E, {}});
    run("cut off in the args (length)", H + TH + "x" + E + H + "f" + TJ + R"({"name":"f","args":{"text":"abc)", true,
        {"x", "", {{"f", "=raw:{\"text\":\"abc"}}});
    run("text after a call", H + "f" + TJ + R"({"name":"f","args":{"a":"b"}})" + E + H + TX + "done" + E, true,
        {"", "done", {{"f", R"({"a":"b"})"}}});
    run("plain text, no blocks", "just text", true, {"", "just text", {}});
}

// ---- template: tools + a multi-turn tool conversation, as g9-server renders it
static void template_cases(const std::string & path) {
    std::ifstream f(path);
    std::stringstream ss; ss << f.rdbuf();
    const std::string src = ss.str();
    printf("[template %s, %zu bytes]\n", path.c_str(), src.size());
    CHECK(!src.empty(), "empty template");
    if (src.empty()) return;
    auto tm = common_chat_templates_init(nullptr, src, "", "");
    const std::string tools = R"([{"type":"function","function":{"name":"get_weather","description":"Current weather",
        "parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["c","f"]}},"required":["city"]}}}])";
    const std::string msgs = R"([
        {"role":"system","content":"You are terse."},
        {"role":"user","content":"Weather in Paris?"},
        {"role":"assistant","content":null,"reasoning_content":"Need the tool.",
         "tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"unit\":\"c\",\"city\":\"Paris\"}"}}]},
        {"role":"tool","tool_call_id":"call_1","content":"18 C, cloudy"},
        {"role":"user","content":"And in Oslo?"}])";
    for (int variant = 0; variant < 3; ++variant) {   // 0: the full conversation, 1: tools + one user turn, 2: tool_choice none
        common_chat_templates_inputs in;
        auto jm = common_json::parse(msgs);
        if (variant > 0) { auto one = common_json::parse(R"([{"role":"user","content":"Weather in Paris?"}])"); jm = one; }
        in.messages = common_chat_msgs_parse_oaicompat(jm);
        in.tools = common_chat_tools_parse_oaicompat(common_json::parse(tools));
        if (variant == 2) in.tool_choice = common_chat_tool_choice_parse_oaicompat("none");
        in.add_generation_prompt = true;
        in.use_jinja = true;
        in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        in.enable_thinking = true;
        in.chat_template_kwargs["reasoning_effort"] = "\"high\"";
        std::string p;
        try { p = common_chat_templates_apply(tm.get(), in).prompt.str(); }
        catch (const std::exception & e) { CHECK(false, "variant %d: apply threw: %s", variant, e.what()); continue; }
        printf("  variant %d prompt (%zu chars):\n%s\n", variant, p.size(), p.c_str());
        CHECK(p.find("<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Current weather\",\"name\":\"get_weather\",\"parameters\":") != std::string::npos,
              "variant %d: tool declaration", variant);
        CHECK(p.find("Thinking effort level: 0.9") != std::string::npos, "variant %d: effort", variant);
        if (variant != 0) continue;
        const std::string call = H + "get_weather" + TJ + R"({"name":"get_weather","args":{"city":"Paris","unit":"c"}})" + E;
        CHECK(p.find(H + TH + "Need the tool." + E + call + "<|content_model_end_sampling|>") != std::string::npos,
              "assistant turn: reasoning, then the call block with sorted compact args");
        CHECK(p.find("<|message_tool|>get_weather" + TX + "18 C, cloudy" + E) != std::string::npos, "tool result named by its call id");
        CHECK(p.find("<|message_user|>" + TX + "And in Oslo?" + E) != std::string::npos, "last user turn");
        // the rendered call parses back to the same call
        const common_chat_msg back = Text::inkling_parse(H + TH + "Need the tool." + E + call, true, false);
        CHECK(back.tool_calls.size() == 1 && back.tool_calls[0].name == "get_weather" &&
              norm(back.tool_calls[0].arguments) == norm(R"({"city":"Paris","unit":"c"})"), "round trip");   // the template sorts the keys
        CHECK(back.reasoning_content == "Need the tool." && back.content.empty(), "round trip reasoning/content");
    }
}

int main(int argc, char ** argv) {
    parser_cases();
    if (argc > 1) template_cases(argv[1]);
    printf(fails ? "FAILED: %d\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
