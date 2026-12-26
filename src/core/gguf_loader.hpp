#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#if defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <fcntl.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

namespace pcore::core {

enum class GgufType : uint32_t {
    UINT8   = 0, INT8    = 1, UINT16 = 2, INT16  = 3,
    UINT32  = 4, INT32   = 5, FLOAT32 = 6, BOOL  = 7,
    STRING  = 8, ARRAY   = 9, UINT64 = 10, INT64 = 11,
    FLOAT64 = 12
};

enum class TensorType : uint32_t {
    F32  = 0,
    F16  = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q8_0 = 8,
    Q4_K = 12,
    Q6_K = 14
};

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    TensorType type = TensorType::F32;
    uint64_t offset = 0;
    const uint8_t* data = nullptr;
};

using MetaValue = std::variant<
    uint64_t, int64_t, double, bool, std::string,
    std::vector<std::string>, std::vector<float>, std::vector<int32_t>
>;

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile() { close(); }
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    bool open(const std::string& path) {
        close();
        if (!map_file(path)) return false;

        size_t pos = 0;
        if (file_size_ < 24) return false;

        uint32_t magic = read_pod<uint32_t>(pos);
        if (magic != 0x46554747u) return false;

        version_ = read_pod<uint32_t>(pos);
        if (version_ < 2 || version_ > 3) return false;

        uint64_t tensor_count = read_pod<uint64_t>(pos);
        uint64_t kv_count = read_pod<uint64_t>(pos);

        for (uint64_t i = 0; i < kv_count; ++i) {
            std::string key = read_string(pos);
            auto vtype = static_cast<GgufType>(read_pod<uint32_t>(pos));
            meta_[key] = read_value(pos, vtype);
        }

        tensors_.reserve(static_cast<size_t>(tensor_count));
        for (uint64_t i = 0; i < tensor_count; ++i) {
            TensorInfo ti;
            ti.name = read_string(pos);
            uint32_t n_dims = read_pod<uint32_t>(pos);
            ti.dims.resize(n_dims);
            for (uint32_t d = 0; d < n_dims; ++d) {
                ti.dims[d] = read_pod<uint64_t>(pos);
            }
            ti.type = static_cast<TensorType>(read_pod<uint32_t>(pos));
            ti.offset = read_pod<uint64_t>(pos);
            tensors_.push_back(ti);
        }

        uint64_t alignment = get_u64("general.alignment", 32);
        data_offset_ = (pos + alignment - 1) & ~(static_cast<size_t>(alignment) - 1);

        for (auto& t : tensors_) {
            t.data = base_ptr_ + data_offset_ + static_cast<size_t>(t.offset);
            tensor_map_[t.name] = &t;
        }
        return true;
    }

    void close() {
        tensor_map_.clear();
        tensors_.clear();
        meta_.clear();
#if defined(_WIN32)
        if (base_ptr_) { UnmapViewOfFile(base_ptr_); base_ptr_ = nullptr; }
        if (h_map_) { CloseHandle(h_map_); h_map_ = nullptr; }
        if (h_file_ != INVALID_HANDLE_VALUE) { CloseHandle(h_file_); h_file_ = INVALID_HANDLE_VALUE; }
#else
        if (base_ptr_) { munmap(const_cast<uint8_t*>(base_ptr_), file_size_); base_ptr_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        file_size_ = 0;
    }

    uint32_t version() const { return version_; }
    size_t tensor_count() const { return tensors_.size(); }
    const std::vector<TensorInfo>& tensors() const { return tensors_; }

    const TensorInfo* find_tensor(const std::string& name) const {
        auto it = tensor_map_.find(name);
        return (it != tensor_map_.end()) ? it->second : nullptr;
    }

    uint64_t get_u64(const std::string& key, uint64_t def = 0) const {
        auto it = meta_.find(key);
        if (it == meta_.end()) return def;
        if (auto* v = std::get_if<uint64_t>(&it->second)) return *v;
        if (auto* v = std::get_if<int64_t>(&it->second)) return static_cast<uint64_t>(*v);
        return def;
    }

    double get_f64(const std::string& key, double def = 0.0) const {
        auto it = meta_.find(key);
        if (it == meta_.end()) return def;
        if (auto* v = std::get_if<double>(&it->second)) return *v;
        return def;
    }

    std::string get_str(const std::string& key, const std::string& def = "") const {
        auto it = meta_.find(key);
        if (it == meta_.end()) return def;
        if (auto* v = std::get_if<std::string>(&it->second)) return *v;
        return def;
    }

    const std::vector<std::string>* get_str_array(const std::string& key) const {
        auto it = meta_.find(key);
        return (it != meta_.end()) ? std::get_if<std::vector<std::string>>(&it->second) : nullptr;
    }

    const std::vector<float>* get_f32_array(const std::string& key) const {
        auto it = meta_.find(key);
        return (it != meta_.end()) ? std::get_if<std::vector<float>>(&it->second) : nullptr;
    }

private:
    bool map_file(const std::string& path) {
#if defined(_WIN32)
        h_file_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_file_ == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(h_file_, &sz)) return false;
        file_size_ = static_cast<size_t>(sz.QuadPart);
        h_map_ = CreateFileMappingA(h_file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map_) return false;
        base_ptr_ = static_cast<const uint8_t*>(MapViewOfFile(h_map_, FILE_MAP_READ, 0, 0, 0));
        return base_ptr_ != nullptr;
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st{};
        if (fstat(fd_, &st) != 0) return false;
        file_size_ = static_cast<size_t>(st.st_size);
        void* p = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) return false;
        base_ptr_ = static_cast<const uint8_t*>(p);
        return true;
#endif
    }

    template <typename T>
    T read_pod(size_t& pos) const {
        if (pos + sizeof(T) > file_size_) throw std::runtime_error("GGUF: Unexpected EOF");
        T val{};
        std::memcpy(&val, base_ptr_ + pos, sizeof(T));
        pos += sizeof(T);
        return val;
    }

    std::string read_string(size_t& pos) const {
        uint64_t len = read_pod<uint64_t>(pos);
        if (pos + len > file_size_) throw std::runtime_error("GGUF: String out of bounds");
        std::string s(reinterpret_cast<const char*>(base_ptr_ + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return s;
    }

    void skip_scalar(size_t& pos, GgufType t) const {
        switch (t) {
            case GgufType::UINT8: case GgufType::INT8: case GgufType::BOOL: pos += 1; break;
            case GgufType::UINT16: case GgufType::INT16: pos += 2; break;
            case GgufType::UINT32: case GgufType::INT32: case GgufType::FLOAT32: pos += 4; break;
            case GgufType::UINT64: case GgufType::INT64: case GgufType::FLOAT64: pos += 8; break;
            case GgufType::STRING: (void)read_string(pos); break;
            default: break;
        }
    }

    MetaValue read_value(size_t& pos, GgufType t) const {
        switch (t) {
            case GgufType::UINT8:   return static_cast<uint64_t>(read_pod<uint8_t>(pos));
            case GgufType::INT8:    return static_cast<int64_t>(read_pod<int8_t>(pos));
            case GgufType::UINT16:  return static_cast<uint64_t>(read_pod<uint16_t>(pos));
            case GgufType::INT16:   return static_cast<int64_t>(read_pod<int16_t>(pos));
            case GgufType::UINT32:  return static_cast<uint64_t>(read_pod<uint32_t>(pos));
            case GgufType::INT32:   return static_cast<int64_t>(read_pod<int32_t>(pos));
            case GgufType::UINT64:  return read_pod<uint64_t>(pos);
            case GgufType::INT64:   return read_pod<int64_t>(pos);
            case GgufType::FLOAT32: return static_cast<double>(read_pod<float>(pos));
            case GgufType::FLOAT64: return read_pod<double>(pos);
            case GgufType::BOOL:    return read_pod<uint8_t>(pos) != 0;
            case GgufType::STRING:  return read_string(pos);
            case GgufType::ARRAY: {
                auto elem_type = static_cast<GgufType>(read_pod<uint32_t>(pos));
                uint64_t count = read_pod<uint64_t>(pos);
                if (elem_type == GgufType::STRING) {
                    std::vector<std::string> arr;
                    arr.reserve(static_cast<size_t>(count));
                    for (uint64_t i = 0; i < count; ++i) arr.push_back(read_string(pos));
                    return arr;
                } else if (elem_type == GgufType::FLOAT32) {
                    std::vector<float> arr(static_cast<size_t>(count));
                    for (uint64_t i = 0; i < count; ++i) arr[i] = read_pod<float>(pos);
                    return arr;
                } else if (elem_type == GgufType::INT32) {
                    std::vector<int32_t> arr(static_cast<size_t>(count));
                    for (uint64_t i = 0; i < count; ++i) arr[i] = read_pod<int32_t>(pos);
                    return arr;
                } else {
                    for (uint64_t i = 0; i < count; ++i) skip_scalar(pos, elem_type);
                    return uint64_t{count};
                }
            }
        }
        return uint64_t{0};
    }

#if defined(_WIN32)
    HANDLE h_file_ = INVALID_HANDLE_VALUE;
    HANDLE h_map_ = nullptr;
#else
    int fd_ = -1;
#endif
    const uint8_t* base_ptr_ = nullptr;
    size_t file_size_ = 0;
    size_t data_offset_ = 0;
    uint32_t version_ = 0;
    std::unordered_map<std::string, MetaValue> meta_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, const TensorInfo*> tensor_map_;
};

} // namespace pcore::core
