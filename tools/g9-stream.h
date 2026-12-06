// The streaming step of g9-server: from the reply text so far to the deltas to send.
// A parse of a longer prefix can come back with *less* than the prefix before it (llama.cpp's PEG parser loses a
// half-written tool call at some chunk boundaries; its diff then throws "Invalid diff: now finding less tool calls!",
// which ended the client's turn mid-stream). Such a step, or one that throws, is never sent: the last good message is
// kept and the next chunk catches up. If the final text still can't be used, the text that came after the last good
// step is sent as content (all of it if nothing was sent), unless a tool call was already sent.
#pragma once
#include "chat.h"
#include <cstdio>
#include <string>
#include <vector>

struct StreamGuard {
    common_chat_msg prev;       // what the client has
    size_t good_len = 0;        // reply bytes behind prev
    bool warned = false;

    template <class Parse>      // parse(text, partial) -> common_chat_msg, may throw
    std::vector<common_chat_msg_diff> step(const std::string & text, bool final, Parse && parse) {
        try {
            const common_chat_msg cur = parse(text, !final);
            if (!goes_back(cur)) {
                auto d = common_chat_msg_diff::compute_diffs(prev, cur);
                prev = cur;
                good_len = text.size();
                return d;
            }
        } catch (const std::exception &) {}
        if (!warned) {          // once a request is enough for the log
            warned = true;
            fprintf(stderr, "g9-server: a partial parse failed or lost text or a tool call - step skipped, kept %zu call(s)\n", prev.tool_calls.size());
        }
        std::vector<common_chat_msg_diff> d;
        const bool sent = !prev.content.empty() || !prev.reasoning_content.empty() || !prev.tool_calls.empty();
        const size_t from = sent ? good_len : 0;
        if (final && prev.tool_calls.empty() && text.size() > from) {
            common_chat_msg_diff t;
            t.content_delta = text.substr(from);
            d.push_back(t);
            prev.content += t.content_delta;
            good_len = text.size();
        }
        return d;
    }

    static bool extends(const std::string & a, const std::string & b) { return b.size() >= a.size() && b.compare(0, a.size(), a) == 0; }

    bool goes_back(const common_chat_msg & cur) const {
        if (cur.tool_calls.size() < prev.tool_calls.size()) return true;
        if (!extends(prev.content, cur.content) || !extends(prev.reasoning_content, cur.reasoning_content)) return true;
        for (size_t i = 0; i < prev.tool_calls.size(); i++)
            if (!extends(prev.tool_calls[i].arguments, cur.tool_calls[i].arguments)) return true;
        return false;
    }
};
