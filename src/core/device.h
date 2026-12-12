// GPU helpers shared by host code: error checks, device buffers, streams.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#define G9_CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(e_), __FILE__, __LINE__, #x); abort(); } } while (0)

// ROCm sends a host-device copy over 16 KB through the SDMA engine, which stalls a busy stream ~2 ms (the PLE rows of a
// step with 3+ columns): copies up to 64 KB run as shader blits instead. Set before the first HIP call (ROCclr reads it
// when the runtime starts), in every program that includes this header; a value the user set wins.
inline const bool g9_blit_copy_default = (setenv("GPU_FORCE_BLIT_COPY_SIZE", "64", 0), true);
// The runtime's host memory (queues, signals, hipHostMalloc) as driver memory, not as pages of this process: when Linux moves
// or swaps such a page (another program reads large files), the driver stops all GPU queues of the process until it is
// mapped again, 10 ms to seconds each (/sys/class/kfd/kfd/proc/*/stats_*/evicted_ms). Read when the runtime starts.
inline const bool g9_userptr_default = (setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 0), true);

namespace g9 {

[[noreturn]] void out_of_vram(size_t bytes);   // a readable message (sizes, what to try) and exit(2)

// one device allocation; move-only
struct DevBuf {
    void * p = nullptr;
    size_t n = 0;
    DevBuf() = default;
    explicit DevBuf(size_t bytes) { alloc(bytes); }
    ~DevBuf() { release(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    DevBuf(DevBuf && o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    DevBuf & operator=(DevBuf && o) noexcept { release(); p = o.p; n = o.n; o.p = nullptr; o.n = 0; return *this; }
    void alloc(size_t bytes) {
        release();
        if (bytes) { hipError_t e = hipMalloc(&p, bytes); if (e == hipErrorOutOfMemory) out_of_vram(bytes); G9_CK(e); }
        n = bytes;
    }
    void release() { if (p) (void) hipFree(p); p = nullptr; n = 0; }
    template <class T> T * as() const { return (T *) p; }
};

size_t device_free_bytes();
size_t device_total_bytes();

} // namespace g9
