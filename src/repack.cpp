#include "repack.h"
#include <stdexcept>
#include <string>
#include <cstring>
#include <omp.h>

namespace g9 {

bool v4_supported(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4: case GGML_TYPE_NVFP4: case GGML_TYPE_Q1_0: case GGML_TYPE_Q2_0:
        case GGML_TYPE_BF16: case GGML_TYPE_F16: case GGML_TYPE_F32:
            return true;
        default:
            return false;
    }
}

V4Layout v4_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat) {
    if (!v4_supported(t)) throw std::runtime_error(std::string("v4: unsupported type ") + ggml_type_name(t));
    V4Layout L;
    L.type = t; L.K = K; L.N = N; L.n_mat = n_mat;
    L.blck = (int) ggml_blck_size(t);
    L.bs = (int) ggml_type_size(t);
    if (K % L.blck) throw std::runtime_error("v4: K not a multiple of the block size");
    const int64_t nb = K / L.blck;
    if (L.blck == 1) {
        // float types: 32 words per superblock
        L.g = 128 / L.bs;
    } else {
        L.g = 1;
        while ((L.g * L.bs) % 4) L.g *= 2;
    }
    L.W = L.g * L.bs / 4;
    L.nsb_full = nb / L.g;
    L.rem = (int) (nb % L.g);
    L.W_tail = (L.rem * L.bs + 3) / 4;
    L.n_rg = (N + 63) / 64;
    L.rg_bytes = ((size_t) L.nsb_full * L.W + L.W_tail) * 256;
    L.mat_bytes = (size_t) L.n_rg * L.rg_bytes;
    L.bytes = L.mat_bytes * n_mat;
    return L;
}

V4Layout row_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat) {
    V4Layout L = v4_layout(t, K, N, n_mat);   // keeps the block fields (n_rg etc.) for callers that size by them
    L.row = true;
    L.row_bytes = (size_t) (K / L.blck) * L.bs;
    L.rg_bytes = 0;
    L.mat_bytes = L.row_bytes * N;
    L.bytes = L.mat_bytes * n_mat;
    return L;
}

void v4_pack(const V4Layout & L, const uint8_t * src, uint8_t * dst) {
    if (L.row) { memcpy(dst, src, L.bytes); return; }
    const size_t rb = (size_t) (L.K / L.blck) * L.bs;   // ggml_row_size
    memset(dst, 0, L.bytes);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t m = 0; m < L.n_mat; ++m) {
        for (int64_t r = 0; r < L.N; ++r) {
            const uint8_t * row = src + ((size_t) m * L.N + r) * rb;
            uint8_t * mat = dst + (size_t) m * L.mat_bytes;
            for (int64_t j = 0; j < L.nsb(); ++j)
                for (int w = 0; w < L.words(j); ++w) {
                    const size_t o = ((size_t) j * L.W + w) * 4;
                    memcpy(mat + v4_word_offset(L, r, j, w), row + o, o + 4 <= rb ? 4 : rb - o);
                }
        }
    }
}

void v4_unpack(const V4Layout & L, const uint8_t * src, uint8_t * dst) {
    if (L.row) { memcpy(dst, src, L.bytes); return; }
    const size_t rb = (size_t) (L.K / L.blck) * L.bs;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t m = 0; m < L.n_mat; ++m) {
        for (int64_t r = 0; r < L.N; ++r) {
            uint8_t * row = dst + ((size_t) m * L.N + r) * rb;
            const uint8_t * mat = src + (size_t) m * L.mat_bytes;
            for (int64_t j = 0; j < L.nsb(); ++j)
                for (int w = 0; w < L.words(j); ++w) {
                    const size_t o = ((size_t) j * L.W + w) * 4;
                    memcpy(row + o, mat + v4_word_offset(L, r, j, w), o + 4 <= rb ? 4 : rb - o);
                }
        }
    }
}

} // namespace g9
