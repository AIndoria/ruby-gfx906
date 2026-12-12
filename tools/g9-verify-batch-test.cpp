// Run each of solo-a, solo-b, ab, ba in a fresh process on the same binary.
// Compare the ROW and KEEP lines by conversation and round. Forced commits cover
// every accepted count independently, including the next cycle after rejection.
// This deliberately synchronizes. Use the HTTP server for performance timing.
#include "qwen35.h"
#include "device.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace g9;

static uint64_t digest(const void *ptr, size_t bytes, hipStream_t stream) {
    std::vector<uint8_t> host(bytes);
    G9_CK(hipMemcpyAsync(host.data(), ptr, bytes, hipMemcpyDeviceToHost, stream));
    G9_CK(hipStreamSynchronize(stream));
    uint64_t hash = 14695981039346656037ull;
    for (uint8_t byte : host) hash = (hash ^ byte) * 1099511628211ull;
    return hash;
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 4) return 2;
    const std::string mode = argv[2];
    const bool both = mode == "ab" || mode == "ba";
    if (!both && mode != "solo-a" && mode != "solo-b") return 2;
    const int prompt = argc == 4 ? std::stoi(argv[3]) : 128;
    if (prompt < 16 || prompt > 94208) return 2;
    GGUFFile file;
    file.open(argv[1]);
    QwenOptions opts;
    opts.n_ctx = 98304;
    opts.n_slots = both ? 2 : 1;
    opts.kv_q8 = true;
    opts.load_mtp = true;
    Qwen35 model(file, load_config(file).qwen, opts);
    if (!model.cfg().qwen4 || !model.has_mtp() || (both && !model.enable_verify_batch())) return 1;
    std::vector<int> order = both ? std::vector<int>{0,1} : std::vector<int>{mode == "solo-b" ? 1 : 0};
    if (mode == "ba") std::reverse(order.begin(), order.end());
    struct Stream {
        DevBuf hidden;
        std::vector<int32_t> pending, history;
        bool primed = true;
    };
    std::array<Stream, 2> streams;
    for (int s : order) {
        model.use_slot(both ? s : 0);
        model.reset();
        std::vector<int32_t> prefix(prompt + 5*s);
        for (size_t i = 0; i < prefix.size(); ++i) prefix[i] = 100 + (i*17 + s*59) % 7027;
        model.prefill(prefix.data(), (int)prefix.size(), true);
        auto &stream = streams[s];
        stream.hidden.alloc((size_t)Qwen35::NMAX * model.h_width() * sizeof(float));
        stream.history = prefix;
        stream.pending = {201 + s};

    }

    // Include all ordered depth pairs. Rotate rejection at the first, interior
    // and bonus row so each lane, independently, sometimes rewinds its own tail.
    for (int r = 0; r < 36; ++r) {
        VerifyBatch batch;
        std::array<int,2> keep{};
        for (int s : order) {
            const int depth = 1 + (s ? r / 3 : r) % 3;
            model.use_slot(both ? s : 0);
            auto &stream = streams[s];
            const float *h = stream.primed ? model.hpend() : stream.hidden.as<float>();
            int32_t proposal[3];
            const int np = (int)stream.pending.size(), pos = model.n_past();
            const float *draft = model.mtp(h, stream.pending.data(), np, pos - np + 1, true);
            stream.primed = false;
            // The test alternates native head proposals and supplied triples
            // from the request history. The HTTP path uses the real controller.
            for (int j = 0; j < depth; ++j) {
                int32_t head;
                float value;
                if (j) draft = model.mtp(model.mtp_h(), &proposal[j-1], 1, pos + j, true);
                model.topk_rows(draft, 0, 1, 1, &head, &value, model.mtp_nlog());
                printf("HEAD %d %02d %d %d %016llx\n", s, r, j, head,
                       (unsigned long long)digest(draft, (size_t)model.mtp_nlog()*sizeof(float), model.stream()));
                proposal[j] = (r+s)%2 ? stream.history[r+j] : head;
            }
            keep[batch.count] = 1 + (r/9 + s) % (depth+1);
            batch.add(both ? s : 0, stream.pending.back(), proposal, depth);
        }
        if (both) model.forward_verify(batch);
        else model.forward_n(batch.tokens.data(), batch.rows);
        for (int i = 0; i < batch.count; ++i) {
            const auto &l = batch.lanes[i];
            for (int j = 0; j < l.width; ++j) {
                const int row = l.first + j;
                auto logits = digest(model.logits_n(row), (size_t)model.n_vocab()*sizeof(float), model.stream());
                auto hidden = digest(model.h_n(row), (size_t)model.h_width()*sizeof(float), model.stream());
                printf("ROW %d %02d %d %016llx %016llx\n", order[i], r, j,
                    (unsigned long long)logits, (unsigned long long)hidden);
            }
        }
        if (both) model.commit_verify(keep.data());
        else model.commit(keep[0]);
        for (int i = 0; i < batch.count; ++i) {
            model.use_slot(batch.lanes[i].slot);
            printf("KEEP %d %02d %d %d\n", order[i], r, keep[i], model.n_past());
            auto &stream = streams[order[i]];
            auto &l = batch.lanes[i];
            const auto first = batch.tokens.begin() + l.first;
            stream.history.insert(stream.history.end(), first, first + keep[i]);
            stream.pending.assign(first + 1, first + keep[i]);
            int32_t next;
            float value;
            model.topk_rows(model.logits_n(l.first + keep[i]-1), 0, 1, 1, &next, &value);
            stream.pending.push_back(next);
            G9_CK(hipMemcpyAsync(stream.hidden.p, model.h_n(l.first),
                    (size_t)keep[i] * model.h_width() * sizeof(float), hipMemcpyDeviceToDevice, model.stream()));

        }
    }
}
