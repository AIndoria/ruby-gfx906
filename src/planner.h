// Memory planner: weights + per-slot KV / recurrent state + checkpoints + scratch against free VRAM.
#pragma once
#include <cstddef>
#include <string>
#include "config.h"

namespace g9 {

enum class KvType { F16, Q8_0, Q4_0 };
const char * kv_type_name(KvType t);
double kv_bytes_per_elem(KvType t);   // 2, 34/32, 18/32

struct MemPlan {
    size_t weights = 0;
    size_t kv_per_token = 0;      // one slot, all KV-cached layer evaluations (K + V)
    size_t state_per_slot = 0;    // recurrent state that is not KV (Qwen GDN + conv; Inkling conv + SWA rings)
    size_t ckpt_bytes = 0;        // one checkpoint (copy of state_per_slot)
    size_t scratch = 0;
    int n_ctx = 0, n_slots = 1, n_ckpt_vram = 0;
    KvType kv = KvType::F16;
    size_t total() const;
    std::string summary() const;
};

// want_ctx 0: largest context that fits (capped at the model's training context). Throws if nothing fits.
MemPlan plan_memory(const ModelConfig & mc, size_t weight_bytes, size_t free_bytes, int want_ctx, int n_slots, KvType kv,
                    int n_ckpt_vram, size_t reserve = (size_t) 512 << 20);

} // namespace g9
