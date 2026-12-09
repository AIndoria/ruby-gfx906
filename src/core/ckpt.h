// Checkpoints of a sequence's recurrent state, tied to the token prefix they were taken at, for prefix reuse.
// Recurrent state cannot be rolled back, so a regenerate/edit restores the longest saved prefix and re-runs the
// rest. Qwen: GDN + conv state (~157 MB). Inkling: short-conv states + SWA ring buffers. Full-attention KV needs no
// copy (positions past the prefix are simply overwritten). Checkpoints live in VRAM (0.4 ms copy) and spill to
// pinned host RAM (~11 ms) when the VRAM slots are full; least recently used ones go first.
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <list>
#include <hip/hip_runtime.h>
#include "device.h"

namespace g9 {

// s: the region lives on another card and is copied on that card's stream s (tensor split). A store with such a region
// keeps every checkpoint in host RAM (a VRAM copy across cards would be a peer copy).
struct StateRegion { void * dev; size_t bytes; hipStream_t s = nullptr; };

class CheckpointStore {
public:
    CheckpointStore(std::vector<StateRegion> regions, int n_vram, size_t host_budget);
    ~CheckpointStore();
    size_t bytes_per_checkpoint() const { return per_; }

    // snapshot the regions as the state after `prefix` (all tokens fed so far)
    void save(const std::vector<int32_t> & prefix, hipStream_t s);
    // restore the longest checkpoint whose prefix is a prefix of `tokens` (strictly shorter or equal);
    // returns its length, 0 if none (state untouched then)
    size_t restore_longest(const std::vector<int32_t> & tokens, hipStream_t s);
    void clear();
    size_t count() const { return items_.size(); }

private:
    struct Item { std::vector<int32_t> prefix; void * vram = nullptr; void * host = nullptr; };
    void * alloc_host();
    void copy_out(void * dst, hipMemcpyKind k, hipStream_t s);
    void copy_in(const void * src, hipMemcpyKind k, hipStream_t s);
    void sync_all(hipStream_t s);
    std::vector<StateRegion> regions_;
    size_t per_ = 0;
    int n_vram_;
    size_t host_budget_, host_used_ = 0;
    std::vector<void *> free_vram_;
    std::list<Item> items_;   // front = most recently used
};

} // namespace g9
