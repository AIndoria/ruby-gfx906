// The streaming step of g9-server: from the reply text so far to the deltas to send.
// A parse of a longer prefix can come back with *less* than the prefix before it (llama.cpp's PEG parser loses a
// half-written tool call at some chunk boundaries; its diff then throws "Invalid diff: now finding less tool calls!",
// which ended the client's turn mid-stream). Such a step, or one that throws, is never sent: the last good message is
// kept and the next chunk catches up.
// The other way a reply gets lost: the parse of a *longer* text returns exactly the message before it (the model wrote
// something the parser maps to neither a call nor content), so every delta is empty and the turn ends with no answer
// at all - a chat that "just stops". In both cases the reply text behind the last good parse (all of the text if
// nothing was sent yet) is sent as content, unless a tool call was already sent - raw markup appended to a call would
// confuse the client - and its bytes are logged either way.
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
        const size_t prev_good = good_len;
        std::vector<common_chat_msg_diff> d;
        try {
            common_chat_msg cur = parse(text, !final);
            if (final) {
                // a tool call the strict parse of the whole reply rejects (malformed JSON, a call written after a
                // second thinking block, ...) is often still readable by the lenient parser: keep whichever found more
                try {
                    common_chat_msg alt = parse(text, true);
                    if (richer(alt, cur) && !goes_back(alt)) cur = alt;
                } catch (const std::exception &) {}
            }
            if (!goes_back(cur)) {
                d = common_chat_msg_diff::compute_diffs(prev, cur);
                prev = cur;
                good_len = text.size();
                if (final && d.empty() && text.size() > prev_good && has_text(text, prev_good))
                    send_unused(text, nothing_sent() ? 0 : prev_good, d, "final step parsed new bytes into nothing:");
                return d;
            }
        } catch (const std::exception &) {}
        if (!warned) {          // once a request is enough for the log
            warned = true;
            fprintf(stderr, "g9-server: a partial parse failed or lost text or a tool call - step skipped, kept %zu call(s)\n", prev.tool_calls.size());
        }
        if (final) send_unused(text, nothing_sent() ? 0 : good_len, d, "final step:");
        return d;
    }

    static bool richer(const common_chat_msg & a, const common_chat_msg & b) {   // more calls, else more content
        if (a.tool_calls.size() != b.tool_calls.size()) return a.tool_calls.size() > b.tool_calls.size();
        return a.content.size() > b.content.size();
    }

    bool nothing_sent() const { return prev.content.empty() && prev.reasoning_content.empty() && prev.tool_calls.empty(); }

    // send the reply text the parse did not use: as content, unless a tool call was already sent (raw markup would
    // land in the middle of it); logged in both cases, one line, so a lost reply can always be diagnosed
    void send_unused(const std::string & text, size_t from, std::vector<common_chat_msg_diff> & d, const char * why) {
        if (text.size() <= from || !has_text(text, from)) return;
        const std::string tail = text.substr(from);
        if (!prev.tool_calls.empty()) {
            fprintf(stderr, "g9-server: %s dropped %zu byte(s) after a sent tool call: [%s]\n", why, tail.size(), preview(tail).c_str());
            return;
        }
        common_chat_msg_diff t;
        t.content_delta = tail;
        fprintf(stderr, "g9-server: %s sent %zu byte(s) as content: [%s]\n", why, tail.size(), preview(tail).c_str());
        d.push_back(t);
        prev.content += tail;
        good_len = text.size();
    }

    static bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
    static bool has_text(const std::string & s, size_t from) {
        for (size_t i = from; i < s.size(); i++) if (!is_space(s[i])) return true;
        return false;
    }
    static std::string preview(const std::string & s) {   // one log line, at most 300 chars
        std::string o;
        for (char c : s) {
            if (o.size() >= 300) { o += "..."; break; }
            if (c == '\n') o += "\\n"; else if (c == '\r') o += "\\r"; else if (c == '\t') o += "\\t"; else o += c;
        }
        return o;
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
