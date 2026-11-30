#include "repack.h"
#include <stdexcept>
#include <string>
#include <cstring>
#include <omp.h>
#include <cmath>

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

bool r4_type(ggml_type t) { return t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S; }

V4Layout row4_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat) {
    if (!r4_type(t) || K % 256) throw std::runtime_error("r4: IQ3_XXS / IQ3_S rows of whole super-blocks only");
    V4Layout L = row_layout(t, K, N, n_mat);
    L.r4 = t == GGML_TYPE_IQ3_XXS ? 1 : 2;
    L.row_bytes = (size_t) (K / 256) * 136;
    L.mat_bytes = L.row_bytes * N;
    L.bytes = L.mat_bytes * n_mat;
    return L;
}

// one 256-weight super-block -> R4 (throws if a value is not exactly d' (1 + 2 s) m, m one of the 8 magnitudes)
static void r4_block(int kind, const uint8_t * b, uint8_t * o, const ggml_type_traits * tr) {
    static const int MX[8] = {4, 12, 20, 28, 36, 44, 52, 62}, MS[8] = {1, 3, 5, 7, 9, 11, 13, 15};
    const int * M = kind == 1 ? MX : MS;
    float y[256];
    tr->to_float(b, y, 256);
    uint16_t dh; memcpy(&dh, b, 2);
    const float d = ggml_fp16_to_fp32(dh);
    uint32_t sc = 0;
    memset(o, 0, 136);
    memcpy(o, &dh, 2);
    for (int c = 0; c < 8; ++c) {
        int s;
        float db;
        if (kind == 1) {   // IQ3_XXS: scales_and_signs at 2 + 64, a dword a sub-block, scale = bits 28..31
            uint32_t a; memcpy(&a, b + 2 + 64 + 4 * c, 4);
            s = (int) (a >> 28);
            db = d * (0.5f + (float) s) * 0.5f;   // as dequantize_row_iq3_xxs
        } else {           // IQ3_S: scales[4] at 106, low nibble = even sub-block
            s = (b[106 + c / 2] >> (4 * (c & 1))) & 15;
            db = d * (float) (1 + 2 * s);         // as dequantize_row_iq3_s
        }
        sc |= (uint32_t) s << (4 * c);
        for (int j = 0; j < 32; ++j) {
            const float v = y[32 * c + j];
            int code = 0;
            if (db != 0.0f) {
                const int q = (int) lrintf(v / db), a = q < 0 ? -q : q;
                int mi = -1;
                for (int k = 0; k < 8; ++k) if (M[k] == a) mi = k;
                if (mi < 0 || db * (float) q != v) throw std::runtime_error("r4: value off the grid");
                code = (q < 0 ? 8 : 0) | mi;
            } else if (v != 0.0f) throw std::runtime_error("r4: zero scale with a non-zero value");
            uint8_t & by = o[8 + 16 * c + (j & 15)];
            by |= (uint8_t) (code << (j < 16 ? 0 : 4));
        }
    }
    memcpy(o + 4, &sc, 4);
}

void v4_pack(const V4Layout & L, const uint8_t * src, uint8_t * dst) {
    if (L.row && L.r4) {
        const ggml_type_traits * tr = ggml_get_type_traits(L.type);
        const size_t rb = (size_t) (L.K / L.blck) * L.bs;
        const int64_t nsb = L.K / 256, rows = L.N * L.n_mat;
        #pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t i = 0; i < nsb; ++i) r4_block(L.r4, src + r * rb + i * L.bs, dst + r * L.row_bytes + i * 136, tr);
        return;
    }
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
    if (L.r4) throw std::runtime_error("r4: no unpack");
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
