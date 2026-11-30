// Batched prefill matmuls (ruby): weights dequantised to fp16 on the fly (any layout: ROW, R4, v4) and multiplied by
// rocBLAS. ggml's dequantisers define the values (the same numbers ggml's CPU / CUDA paths produce), so the GEMM
// differs from llama.cpp's MMQ only in activation precision (fp16 here, q8_1 there) and summation order.
#pragma once
#include <hip/hip_runtime.h>
#include "mv.h"
#include "device.h"

namespace g9 {

bool dq_supported(ggml_type t);
// matrix mat of W -> out, fp16. trans = false: [N][K] row-major; trans = true: [K][N] row-major
void dq_f16(const DevMat & W, int64_t mat, void * out, bool trans, hipStream_t s);   // out: fp16
void f32_to_f16(const float * x, void * y, int64_t n, hipStream_t s);

class Gemm {
public:
    explicit Gemm(hipStream_t s);
    ~Gemm();
    // out[nt][N] (fp32, ldo floats between tokens) = x[nt][K] (fp32, ldx) . W^T
    void run(const DevMat & W, const float * x, int64_t ldx, float * out, int64_t ldo, int nt);
    double dq_ms = 0, mm_ms = 0;   // G9_GEMM_PROF=1: per-phase times (synchronising)
private:
    hipStream_t st_;
    void * h_ = nullptr;           // rocblas_handle
    DevBuf wh_, xh_, oh_;          // fp16 weight / activation / output scratch
    bool prof_ = false;
};

} // namespace g9
