// GGUF file: metadata + tensor table (via vendored gguf.cpp) and a read-only mmap of the data.
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <unordered_map>
#include "ggml.h"

struct gguf_context;

namespace g9 {

struct TensorInfo {
    std::string name;
    ggml_type   type;
    int         n_dims = 0;
    int64_t     ne[4] = {1, 1, 1, 1};
    size_t      offset = 0;   // from the start of the file
    size_t      nbytes = 0;
    int64_t     nrows() const { return ne[1] * ne[2] * ne[3]; }
    size_t      row_bytes() const { return ggml_row_size(type, ne[0]); }
};

class GGUFFile {
public:
    GGUFFile() = default;
    ~GGUFFile();
    GGUFFile(const GGUFFile &) = delete;
    GGUFFile & operator=(const GGUFFile &) = delete;

    void open(const std::string & path);   // throws std::runtime_error

    const std::string & path() const { return path_; }
    const std::string & arch() const { return arch_; }
    size_t file_size() const { return size_; }

    // metadata; keys starting with '.' get the arch prefix ("." + "block_count" -> "qwen35.block_count")
    bool        has(const std::string & key) const;
    int64_t     get_int(const std::string & key) const;                 // any integer or bool type; throws if missing
    int64_t     get_int(const std::string & key, int64_t def) const;
    double      get_f(const std::string & key) const;                   // any numeric type
    double      get_f(const std::string & key, double def) const;
    std::string get_str(const std::string & key, const std::string & def = "") const;
    // scalar or array of numbers/bools; a scalar is broadcast to n (when n > 0)
    std::vector<int64_t> get_int_arr(const std::string & key, size_t n = 0) const;
    std::vector<double>  get_f_arr(const std::string & key, size_t n = 0) const;
    std::vector<std::string> keys() const;
    std::string describe(const std::string & key) const;                // printable value

    const std::vector<TensorInfo> & tensors() const { return tensors_; }
    const TensorInfo * find(const std::string & name) const;
    const TensorInfo & at(const std::string & name) const;              // throws if missing
    const uint8_t * data(const TensorInfo & t) const { return map_ + t.offset; }

private:
    std::string key_(const std::string & k) const;
    int64_t     id_(const std::string & k) const;

    std::string path_, arch_;
    gguf_context * g_ = nullptr;
    ggml_context * meta_ = nullptr;
    const uint8_t * map_ = nullptr;
    size_t size_ = 0;
    int fd_ = -1;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, size_t> idx_;
};

const char * type_name(ggml_type t);

} // namespace g9
