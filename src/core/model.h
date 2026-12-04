// Weights on the device: matrices in v4 layout, everything else as fp32.
#pragma once
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>
#include "gguf_file.h"
#include "mv.h"
#include "device.h"

namespace g9 {

class Weights {
public:
    // is_mat: tensors multiplied as matrices (v4 layout); others with n_dims <= 2 become fp32 arrays.
    // skip: tensors not uploaded at all (e.g. the token embedding, looked up on the host).
    void load(const GGUFFile & f, const std::function<bool(const TensorInfo &)> & is_mat,
              const std::function<bool(const TensorInfo &)> & skip, bool verbose = true);

    const DevMat & mat(const std::string & name) const;
    const DevMat * find_mat(const std::string & name) const;
    const float * vec(const std::string & name) const;
    const float * find_vec(const std::string & name) const;
    size_t bytes() const { return arena_.n; }

private:
    DevBuf arena_;
    std::unordered_map<std::string, DevMat> mats_;
    std::unordered_map<std::string, const float *> vecs_;
};

// one embedding row on the host, from the mmapped GGUF (ggml's dequantiser)
void embed_row(const GGUFFile & f, const TensorInfo & emb, int64_t token, float * out);

} // namespace g9
