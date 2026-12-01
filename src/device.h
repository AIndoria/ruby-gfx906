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
