#include "gguf_file.h"
#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdexcept>
#include <sstream>
#include <cstring>
#include <cstdio>

namespace g9 {

const char * type_name(ggml_type t) { return ggml_type_name(t); }

GGUFFile::~GGUFFile() {
    if (map_) munmap((void *) map_, size_);
    if (fd_ >= 0) close(fd_);
    if (g_) gguf_free(g_);
    if (meta_) ggml_free(meta_);
    for (auto & e : extra_) {
        if (e.map) munmap((void *) e.map, e.size);
        if (e.fd >= 0) close(e.fd);
        if (e.g) gguf_free(e.g);
        if (e.meta) ggml_free(e.meta);
    }
}

static const uint8_t * map_file(const std::string & path, int & fd, size_t & size) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("gguf: cannot open " + path);
    struct stat st;
    fstat(fd, &st);
    size = (size_t) st.st_size;
    void * m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) throw std::runtime_error("gguf: mmap failed " + path);
    return (const uint8_t *) m;
}

void GGUFFile::add_tensors(gguf_context * g, ggml_context * meta, size_t size, int file, const std::string & path) {
    const size_t data_off = gguf_get_data_offset(g);
    const int64_t n = gguf_get_n_tensors(g);
    tensors_.reserve(tensors_.size() + n);
    for (int64_t i = 0; i < n; ++i) {
        TensorInfo t;
        t.name = gguf_get_tensor_name(g, i);
        ggml_tensor * gt = ggml_get_tensor(meta, t.name.c_str());
        t.type = gt->type;
        t.n_dims = ggml_n_dims(gt);
        for (int d = 0; d < 4; ++d) t.ne[d] = gt->ne[d];
        t.offset = data_off + gguf_get_tensor_offset(g, i);
        t.nbytes = ggml_nbytes(gt);
        t.file = file;
        if (t.offset + t.nbytes > size) throw std::runtime_error("gguf: tensor past end of file: " + t.name + " in " + path);
        if (idx_.count(t.name)) throw std::runtime_error("gguf: tensor " + t.name + " twice (" + path + ")");
        idx_[t.name] = tensors_.size();
        tensors_.push_back(std::move(t));
    }
}

void GGUFFile::open(const std::string & path) {
    path_ = path;
    gguf_init_params ip = {/*no_alloc*/ true, &meta_};
    g_ = gguf_init_from_file(path.c_str(), ip);
    if (!g_) throw std::runtime_error("gguf: cannot read " + path);
    arch_ = get_str("general.architecture");
    map_ = map_file(path, fd_, size_);
    add_tensors(g_, meta_, size_, 0, path);
    const int64_t ns = get_int("split.count", 1), no = get_int("split.no", 0);
    if (ns <= 1) return;
    // <stem>-00001-of-0000N.gguf (llama.cpp llama_split_path): the others are <stem>-0000k-of-0000N.gguf
    char tail[32];
    snprintf(tail, sizeof tail, "-of-%05d.gguf", (int) ns);
    const size_t tl = strlen(tail);
    if (path.size() < tl + 6 || path.compare(path.size() - tl, tl, tail) != 0 || path[path.size() - tl - 6] != '-')
        throw std::runtime_error("gguf: " + path + " is part of a " + std::to_string(ns) + "-file model but not named <stem>-0000k" + tail);
    const size_t at = path.size() - tl - 5;   // the 5 digits of this file's number
    if (no != 0) {
        std::string first = path;
        first.replace(at, 5, "00001");
        throw std::runtime_error("gguf: " + path + " is file " + std::to_string(no + 1) + " of " + std::to_string(ns) + ": open " + first);
    }
    for (int k = 2; k <= ns; ++k) {
        std::string p = path;
        p.replace(at, 5, std::to_string(100000 + k).substr(1));
        Extra e;
        gguf_init_params ip2 = {/*no_alloc*/ true, &e.meta};
        e.g = gguf_init_from_file(p.c_str(), ip2);
        if (!e.g) throw std::runtime_error("gguf: cannot read " + p + " (file " + std::to_string(k) + " of " + std::to_string(ns) + ")");
        e.map = map_file(p, e.fd, e.size);
        extra_.push_back(e);
        extra_size_ += e.size;
        add_tensors(e.g, e.meta, e.size, k - 1, p);
    }
}

std::string GGUFFile::key_(const std::string & k) const { return (!k.empty() && k[0] == '.') ? arch_ + k : k; }

int64_t GGUFFile::id_(const std::string & k) const { return gguf_find_key(g_, key_(k).c_str()); }

bool GGUFFile::has(const std::string & key) const { return id_(key) >= 0; }

static double num_at(gguf_context * g, int64_t id, gguf_type t, size_t i, bool arr) {
    const void * p = arr ? gguf_get_arr_data(g, id) : nullptr;
    switch (t) {
        case GGUF_TYPE_UINT8:   return arr ? ((const uint8_t  *) p)[i] : gguf_get_val_u8 (g, id);
        case GGUF_TYPE_INT8:    return arr ? ((const int8_t   *) p)[i] : gguf_get_val_i8 (g, id);
        case GGUF_TYPE_UINT16:  return arr ? ((const uint16_t *) p)[i] : gguf_get_val_u16(g, id);
        case GGUF_TYPE_INT16:   return arr ? ((const int16_t  *) p)[i] : gguf_get_val_i16(g, id);
        case GGUF_TYPE_UINT32:  return arr ? ((const uint32_t *) p)[i] : gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT32:   return arr ? ((const int32_t  *) p)[i] : gguf_get_val_i32(g, id);
        case GGUF_TYPE_UINT64:  return (double) (arr ? ((const uint64_t *) p)[i] : gguf_get_val_u64(g, id));
        case GGUF_TYPE_INT64:   return (double) (arr ? ((const int64_t  *) p)[i] : gguf_get_val_i64(g, id));
        case GGUF_TYPE_FLOAT32: return arr ? ((const float    *) p)[i] : gguf_get_val_f32(g, id);
        case GGUF_TYPE_FLOAT64: return arr ? ((const double   *) p)[i] : gguf_get_val_f64(g, id);
        case GGUF_TYPE_BOOL:    return arr ? (((const int8_t  *) p)[i] != 0) : gguf_get_val_bool(g, id);
        default: throw std::runtime_error("gguf: not a numeric value");
    }
}

static int64_t num_int_at(gguf_context * g, int64_t id, gguf_type t, size_t i, bool arr) {
    if (t == GGUF_TYPE_UINT64 && !arr) return (int64_t) gguf_get_val_u64(g, id);
    if (t == GGUF_TYPE_INT64 && !arr) return gguf_get_val_i64(g, id);
    if (t == GGUF_TYPE_UINT64) return (int64_t) ((const uint64_t *) gguf_get_arr_data(g, id))[i];
    if (t == GGUF_TYPE_INT64) return ((const int64_t *) gguf_get_arr_data(g, id))[i];
    return (int64_t) num_at(g, id, t, i, arr);
}

int64_t GGUFFile::get_int(const std::string & key) const {
    const int64_t id = id_(key);
    if (id < 0) throw std::runtime_error("gguf: missing key " + key_(key));
    gguf_type t = gguf_get_kv_type(g_, id);
    if (t == GGUF_TYPE_ARRAY) throw std::runtime_error("gguf: key is an array: " + key_(key));
    return num_int_at(g_, id, t, 0, false);
}

int64_t GGUFFile::get_int(const std::string & key, int64_t def) const { return has(key) ? get_int(key) : def; }

double GGUFFile::get_f(const std::string & key) const {
    const int64_t id = id_(key);
    if (id < 0) throw std::runtime_error("gguf: missing key " + key_(key));
    gguf_type t = gguf_get_kv_type(g_, id);
    if (t == GGUF_TYPE_ARRAY) throw std::runtime_error("gguf: key is an array: " + key_(key));
    return num_at(g_, id, t, 0, false);
}

double GGUFFile::get_f(const std::string & key, double def) const { return has(key) ? get_f(key) : def; }

std::string GGUFFile::get_str(const std::string & key, const std::string & def) const {
    const int64_t id = id_(key);
    if (id < 0) return def;
    if (gguf_get_kv_type(g_, id) != GGUF_TYPE_STRING) throw std::runtime_error("gguf: not a string: " + key_(key));
    return gguf_get_val_str(g_, id);
}

std::vector<int64_t> GGUFFile::get_int_arr(const std::string & key, size_t n) const {
    const int64_t id = id_(key);
    if (id < 0) throw std::runtime_error("gguf: missing key " + key_(key));
    gguf_type t = gguf_get_kv_type(g_, id);
    std::vector<int64_t> r;
    if (t == GGUF_TYPE_ARRAY) {
        gguf_type at = gguf_get_arr_type(g_, id);
        size_t m = gguf_get_arr_n(g_, id);
        for (size_t i = 0; i < m; ++i) r.push_back(num_int_at(g_, id, at, i, true));
        if (n && m != n) throw std::runtime_error("gguf: array " + key_(key) + " has " + std::to_string(m) + " entries, want " + std::to_string(n));
    } else {
        r.assign(n ? n : 1, num_int_at(g_, id, t, 0, false));
    }
    return r;
}

std::vector<double> GGUFFile::get_f_arr(const std::string & key, size_t n) const {
    const int64_t id = id_(key);
    if (id < 0) throw std::runtime_error("gguf: missing key " + key_(key));
    gguf_type t = gguf_get_kv_type(g_, id);
    std::vector<double> r;
    if (t == GGUF_TYPE_ARRAY) {
        gguf_type at = gguf_get_arr_type(g_, id);
        size_t m = gguf_get_arr_n(g_, id);
        for (size_t i = 0; i < m; ++i) r.push_back(num_at(g_, id, at, i, true));
        if (n && m != n) throw std::runtime_error("gguf: array " + key_(key) + " wrong length");
    } else {
        r.assign(n ? n : 1, num_at(g_, id, t, 0, false));
    }
    return r;
}

std::vector<std::string> GGUFFile::keys() const {
    std::vector<std::string> r;
    for (int64_t i = 0; i < gguf_get_n_kv(g_); ++i) r.push_back(gguf_get_key(g_, i));
    return r;
}

std::string GGUFFile::describe(const std::string & key) const {
    const int64_t id = id_(key);
    if (id < 0) return "<missing>";
    gguf_type t = gguf_get_kv_type(g_, id);
    std::ostringstream o;
    if (t == GGUF_TYPE_STRING) {
        std::string s = gguf_get_val_str(g_, id);
        if (s.size() > 80) s = s.substr(0, 77) + "...";
        o << s;
    } else if (t == GGUF_TYPE_ARRAY) {
        gguf_type at = gguf_get_arr_type(g_, id);
        size_t m = gguf_get_arr_n(g_, id);
        o << "[" << m << "]";
        if (at != GGUF_TYPE_STRING && at != GGUF_TYPE_ARRAY) {
            o << " {";
            for (size_t i = 0; i < m && i < 12; ++i) o << (i ? "," : "") << num_at(g_, id, at, i, true);
            if (m > 12) o << ",...";
            o << "}";
        }
    } else {
        o << num_at(g_, id, t, 0, false);
    }
    return o.str();
}

const TensorInfo * GGUFFile::find(const std::string & name) const {
    auto it = idx_.find(name);
    return it == idx_.end() ? nullptr : &tensors_[it->second];
}

const TensorInfo & GGUFFile::at(const std::string & name) const {
    const TensorInfo * t = find(name);
    if (!t) throw std::runtime_error("gguf: missing tensor " + name + " in " + path_);
    return *t;
}

} // namespace g9
