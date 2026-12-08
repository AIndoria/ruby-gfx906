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
    size_t      offset = 0;   // from the start of its file
    int         file = 0;     // split GGUFs: 0 the first file, k the (k + 1)-th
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

    // throws std::runtime_error. A split model (<stem>-00001-of-0000N.gguf, split.count N): the first file; the other
    // N - 1 are opened next to it and their tensors join the table (metadata comes from the first file).
    void open(const std::string & path);

    const std::string & path() const { return path_; }
    const std::string & arch() const { return arch_; }
    size_t file_size() const { return size_ + extra_size_; }   // all files of a split model
    int n_files() const { return 1 + (int) extra_.size(); }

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
    const uint8_t * data(const TensorInfo & t) const { return (t.file ? extra_[t.file - 1].map : map_) + t.offset; }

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
    struct Extra {   // a further file of a split model
        gguf_context * g = nullptr;
        ggml_context * meta = nullptr;
        const uint8_t * map = nullptr;
        size_t size = 0;
        int fd = -1;
    };
    std::vector<Extra> extra_;
    size_t extra_size_ = 0;
    void add_tensors(gguf_context * g, ggml_context * meta, size_t size, int file, const std::string & path);
    std::unordered_map<std::string, size_t> idx_;
};

const char * type_name(ggml_type t);

} // namespace g9
