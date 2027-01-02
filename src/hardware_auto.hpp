#pragma once
#include "cpu_topology.hpp"
#include "ggml-cpu.h"
#include "llama.h"
#include "offload_plan.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

#if defined(_WIN32)
    #include <windows.h>
#elif defined(__linux__)
    #include <sys/sysinfo.h>
#elif defined(__APPLE__)
    #include <sys/sysctl.h>
#endif

namespace pcore {

enum class ComputeMode {
    HYBRID_AUTO,
    GPU_ONLY,
    CPU_ONLY
};

inline const char* compute_mode_name(ComputeMode m) {
    switch (m) {
        case ComputeMode::HYBRID_AUTO: return "hybrid";
        case ComputeMode::GPU_ONLY:    return "gpu";
        case ComputeMode::CPU_ONLY:    return "cpu";
    }
    return "hybrid";
}

inline const char* compute_mode_label(ComputeMode m) {
    switch (m) {
        case ComputeMode::HYBRID_AUTO: return "Hybrid (GPU + CPU)";
        case ComputeMode::GPU_ONLY:    return "GPU Only";
        case ComputeMode::CPU_ONLY:    return "CPU Only";
    }
    return "Hybrid (GPU + CPU)";
}

inline bool parse_compute_mode(const std::string& raw, ComputeMode& out) {
    std::string s;
    s.reserve(raw.size());
    for (unsigned char c : raw) {
        s.push_back(static_cast<char>(std::tolower(c)));
    }
    if (s == "hybrid" || s == "auto") {
        out = ComputeMode::HYBRID_AUTO;
        return true;
    }
    if (s == "gpu") {
        out = ComputeMode::GPU_ONLY;
        return true;
    }
    if (s == "cpu") {
        out = ComputeMode::CPU_ONLY;
        return true;
    }
    return false;
}

struct HardwareProfile {
    int p_cores = 4;
    int e_cores = 0;
    int total_cores = 4;
    int draft_threads = 4;
    int numa_nodes = 1;
    uint64_t total_ram_mb = 16384;
    uint64_t avail_ram_mb = 8192;
    bool has_gpu_backend = false;
    bool is_cuda = false;
    int gpu_count = 0;
    int recommended_ngl_main = 0;
    int recommended_ngl_draft = 0;
    int recommended_ctx = 4096;
    int n_layer = 0;
    int moe_gpu_expert_layers = 0;
    uint64_t main_gpu_mb = 0;
    uint64_t cpu_resident_mb = 0;
    uint64_t kv_main_mb = 0;
    bool use_moe_cpu_override = false;
    bool skip_neural_draft = false;
    bool auto_kv_q4 = false;
    bool cpu_repack_active = false;
    bool swa_compact = true;
    int active_n_batch = 1024;
    int active_n_ubatch = 512;
    std::string cpu_simd;
    std::string summary;

    ComputeMode requested_mode = ComputeMode::HYBRID_AUTO;
    ComputeMode compute_mode = ComputeMode::HYBRID_AUTO;
    bool gpu_probed = false;
    bool gpu_available = false;
    std::string gpu_backend;
    std::string gpu_name;
    std::string build_gpu_backend;
    uint64_t gpu_free_mb = 0;
    uint64_t gpu_total_mb = 0;
    std::string offload_detail;
    std::string warning;
    std::string notice;
};

class HardwareAuto {
public:
    static std::string normalize_backend_name(const char* raw) {
        if (!raw) return "";
        std::string s(raw);
        if (s == "MTL" || s == "Metal") return "Metal";
        return s;
    }

    static bool is_cpu_only_reg(const char* raw) {
        if (!raw) return true;
        return std::strcmp(raw, "CPU") == 0
            || std::strcmp(raw, "BLAS") == 0
            || std::strcmp(raw, "RPC") == 0;
    }

    static std::string detect_cpu_simd() {
        std::string s;
        auto add = [&](const char* tok) {
            if (!s.empty()) s += " + ";
            s += tok;
        };
        if (ggml_cpu_has_avx512()) {
            add("AVX-512");
            if (ggml_cpu_has_avx512_vnni()) add("VNNI");
            if (ggml_cpu_has_amx_int8()) add("AMX");
        } else if (ggml_cpu_has_avx2()) {
            add("AVX2");
            if (ggml_cpu_has_avx_vnni()) add("VNNI");
            else if (ggml_cpu_has_fma()) add("FMA");
        } else if (ggml_cpu_has_neon()) {
            add("NEON");
            if (ggml_cpu_has_dotprod()) add("DOTPROD");
        } else if (ggml_cpu_has_avx()) {
            add("AVX");
        } else {
            add("Scalar");
        }
        return s;
    }

    static void refresh_ram(HardwareProfile& p) {
#if defined(_WIN32)
        MEMORYSTATUSEX mem{};
        mem.dwLength = sizeof(mem);
        if (GlobalMemoryStatusEx(&mem)) {
            p.total_ram_mb = mem.ullTotalPhys / (1024ULL * 1024ULL);
            p.avail_ram_mb = mem.ullAvailPhys / (1024ULL * 1024ULL);
        }
#elif defined(__linux__)
        struct sysinfo si{};
        if (sysinfo(&si) == 0) {
            p.total_ram_mb = (static_cast<uint64_t>(si.totalram) * si.mem_unit) / (1024ULL * 1024ULL);
            p.avail_ram_mb = (static_cast<uint64_t>(si.freeram) * si.mem_unit) / (1024ULL * 1024ULL);
        }
        // Prefer MemAvailable from /proc/meminfo since Linux page cache counts as reclaimable RAM.
        std::ifstream mi("/proc/meminfo");
        if (mi) {
            std::string key;
            uint64_t val_kb = 0;
            std::string unit;
            while (mi >> key >> val_kb >> unit) {
                if (key == "MemAvailable:") {
                    p.avail_ram_mb = val_kb / 1024ULL;
                    break;
                }
            }
        }
#elif defined(__APPLE__)
        uint64_t memsize = 0;
        size_t len = sizeof(memsize);
        if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0) {
            p.total_ram_mb = memsize / (1024ULL * 1024ULL);
            p.avail_ram_mb = (p.total_ram_mb * 2) / 3;
        }
#endif
    }

    // Queries free/total VRAM via ggml's backend-agnostic device API.
    // On CUDA this delegates to cudaMemGetInfo; on Vulkan it uses VK_EXT_memory_budget.
    static void probe_gpu(HardwareProfile& p) {
        p.gpu_probed = true;
        p.gpu_available = false;
        p.gpu_count = 0;
        p.gpu_backend.clear();
        p.gpu_name.clear();
        p.build_gpu_backend.clear();
        p.gpu_free_mb = 0;
        p.gpu_total_mb = 0;
        p.is_cuda = false;

        const size_t reg_count = ggml_backend_reg_count();
        for (size_t i = 0; i < reg_count; ++i) {
            ggml_backend_reg_t reg = ggml_backend_reg_get(i);
            const char* rname = reg ? ggml_backend_reg_name(reg) : nullptr;
            if (rname && !is_cpu_only_reg(rname)) {
                p.build_gpu_backend = normalize_backend_name(rname);
                break;
            }
        }

        const size_t dev_count = ggml_backend_dev_count();
        auto scan_type = [&](enum ggml_backend_dev_type want) -> bool {
            uint64_t sum_free = 0;
            uint64_t sum_total = 0;
            int count = 0;
            for (size_t i = 0; i < dev_count; ++i) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (!dev || ggml_backend_dev_type(dev) != want) continue;
                size_t free_b = 0;
                size_t total_b = 0;
                ggml_backend_dev_memory(dev, &free_b, &total_b);
                if (count == 0) {
                    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                    const char* rname = reg ? ggml_backend_reg_name(reg) : nullptr;
                    p.gpu_backend = normalize_backend_name(rname);
                    const char* desc = ggml_backend_dev_description(dev);
                    p.gpu_name = desc ? desc : "";
                }
                count++;
                sum_free += static_cast<uint64_t>(free_b);
                sum_total += static_cast<uint64_t>(total_b);
            }
            if (count > 0) {
                constexpr uint64_t kMiB = 1024ULL * 1024ULL;
                p.gpu_count = count;
                p.gpu_free_mb = sum_free / kMiB;
                p.gpu_total_mb = sum_total / kMiB;
                p.gpu_available = true;
                p.is_cuda = (p.gpu_backend == "CUDA");
                return true;
            }
            return false;
        };

        if (!scan_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
            scan_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        }
    }

    static int detect_numa_nodes() {
#if defined(__linux__)
        std::error_code ec;
        const std::filesystem::path root("/sys/devices/system/node");
        if (!std::filesystem::exists(root, ec) || !std::filesystem::is_directory(root, ec)) {
            return 1;
        }
        int count = 0;
        for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
            if (ec) break;
            const std::string name = entry.path().filename().string();
            if (name.rfind("node", 0) == 0 && name.size() > 4 &&
                std::isdigit(static_cast<unsigned char>(name[4]))) {
                count++;
            }
        }
        return (count > 0) ? count : 1;
#else
        return 1;
#endif
    }

    static std::string make_summary(const HardwareProfile& p) {
        const std::string numa = (p.numa_nodes > 1)
            ? (" | " + std::to_string(p.numa_nodes) + " NUMA")
            : "";
        const std::string cores_str = (p.e_cores > 0)
            ? (std::to_string(p.p_cores) + "P+" + std::to_string(p.e_cores) + "E Cores")
            : (std::to_string(p.p_cores) + " P-Cores");
        if (p.compute_mode == ComputeMode::CPU_ONLY) {
            return "CPU-Only: " + cores_str + numa;
        }
#if defined(__APPLE__)
        return "Apple Silicon: Metal GPU (Unified Memory) + " + cores_str;
#else
        const std::string backend = p.gpu_backend.empty() ? "GPU" : p.gpu_backend;
        const std::string gpu_str = (p.gpu_count > 1)
            ? (std::to_string(p.gpu_count) + "x " + backend + " GPU")
            : (backend + " GPU");
        if (p.compute_mode == ComputeMode::GPU_ONLY) {
            return "GPU-Only: " + gpu_str + numa;
        }
        return "Hybrid: " + gpu_str + " + " + cores_str + numa;
#endif
    }

    static HardwareProfile detect(ComputeMode mode = ComputeMode::HYBRID_AUTO) {
        HardwareProfile p;

        // 1. Detect P-Cores, E-Cores, SIMD ISA & NUMA nodes
        auto cores = CpuTopology::detect();
        int p_cnt = 0;
        for (const auto& c : cores) {
            if (c.is_p_core) p_cnt++;
        }
        p.p_cores = (p_cnt > 0) ? p_cnt : 4;
        p.total_cores = (std::max)(p.p_cores, CpuTopology::total_physical_cores());
        p.e_cores = (std::max)(0, p.total_cores - p.p_cores);
        p.draft_threads = (std::max)(1, (std::min)(4, p.p_cores));
        p.numa_nodes = detect_numa_nodes();
        p.cpu_simd = detect_cpu_simd();

        // 2. Detect RAM (prefers MemAvailable on Linux)
        refresh_ram(p);

        // 3. Choose safe context size based on RAM
        if (p.total_ram_mb >= 30000) p.recommended_ctx = 8192;
        else if (p.total_ram_mb >= 15000) p.recommended_ctx = 4096;
        else p.recommended_ctx = 2048;

        // 4. Compute mode & GPU backend detection
        // Do NOT probe the backend registry in CPU_ONLY mode so headless CI smoke tests
        // never initialize Vulkan/CUDA drivers.
        ComputeMode effective = mode;
        if (mode != ComputeMode::CPU_ONLY) {
            probe_gpu(p);
            if (!p.gpu_available) {
                effective = ComputeMode::CPU_ONLY;
                p.notice = "No GPU backend available (CPU-only build or no GPU detected) - falling back to CPU-only.";
            }
        }

        p.requested_mode = mode;
        p.compute_mode = effective;
        p.has_gpu_backend = (effective != ComputeMode::CPU_ONLY);
        p.use_moe_cpu_override = false;

        if (effective == ComputeMode::CPU_ONLY) {
            p.recommended_ngl_main = 0;
            p.recommended_ngl_draft = 0;
        } else {
            // Provisional values; final hybrid split is computed by plan_offload() at load time.
            // On Apple Silicon unified memory, full Metal offload (ngl = 999) is always preferred.
            p.recommended_ngl_main = 999;
            p.recommended_ngl_draft = 999;
        }

        p.summary = make_summary(p);
        return p;
    }

    static HardwareProfile detect(bool force_cpu_only) {
        return detect(force_cpu_only ? ComputeMode::CPU_ONLY : ComputeMode::HYBRID_AUTO);
    }

    static uint32_t read_gguf_u32(const struct gguf_context* ctx, const std::string& key, uint32_t fallback) {
        const int64_t id = gguf_find_key(ctx, key.c_str());
        if (id < 0) return fallback;
        switch (gguf_get_kv_type(ctx, id)) {
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(ctx, id);
            case GGUF_TYPE_INT32: {
                const int32_t v = gguf_get_val_i32(ctx, id);
                return (v > 0) ? static_cast<uint32_t>(v) : fallback;
            }
            case GGUF_TYPE_UINT64: return static_cast<uint32_t>(gguf_get_val_u64(ctx, id));
            default:               return fallback;
        }
    }

    static std::vector<uint32_t> read_gguf_u32_arr(const struct gguf_context* ctx, const std::string& key) {
        std::vector<uint32_t> out;
        const int64_t id = gguf_find_key(ctx, key.c_str());
        if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) return out;
        const enum gguf_type et = gguf_get_arr_type(ctx, id);
        const size_t n = gguf_get_arr_n(ctx, id);
        const void* data = gguf_get_arr_data(ctx, id);
        if (!data || n == 0) return out;
        out.reserve(n);
        if (et == GGUF_TYPE_UINT32) {
            const auto* p = static_cast<const uint32_t*>(data);
            for (size_t i = 0; i < n; ++i) out.push_back(p[i]);
        } else if (et == GGUF_TYPE_INT32) {
            const auto* p = static_cast<const int32_t*>(data);
            for (size_t i = 0; i < n; ++i) out.push_back(p[i] > 0 ? static_cast<uint32_t>(p[i]) : 0u);
        } else if (et == GGUF_TYPE_UINT64) {
            const auto* p = static_cast<const uint64_t*>(data);
            for (size_t i = 0; i < n; ++i) out.push_back(static_cast<uint32_t>(p[i]));
        } else if (et == GGUF_TYPE_INT64) {
            const auto* p = static_cast<const int64_t*>(data);
            for (size_t i = 0; i < n; ++i) out.push_back(p[i] > 0 ? static_cast<uint32_t>(p[i]) : 0u);
        }
        return out;
    }

    static std::vector<uint8_t> read_gguf_bool_arr(const struct gguf_context* ctx, const std::string& key) {
        std::vector<uint8_t> out;
        const int64_t id = gguf_find_key(ctx, key.c_str());
        if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) return out;
        const enum gguf_type et = gguf_get_arr_type(ctx, id);
        const size_t n = gguf_get_arr_n(ctx, id);
        const void* data = gguf_get_arr_data(ctx, id);
        if (!data || n == 0) return out;
        out.reserve(n);
        if (et == GGUF_TYPE_BOOL) {
            const auto* p = static_cast<const bool*>(data);
            for (size_t i = 0; i < n; ++i) out.push_back(p[i] ? 1u : 0u);
        } else if (et == GGUF_TYPE_INT8 || et == GGUF_TYPE_UINT8) {
            const auto* p = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < n; ++i) out.push_back(p[i] ? 1u : 0u);
        } else if (et == GGUF_TYPE_INT32) {
            const auto* p = static_cast<const int32_t*>(data);
            for (size_t i = 0; i < n; ++i) out.push_back(p[i] ? 1u : 0u);
        } else if (et == GGUF_TYPE_UINT32) {
            const auto* p = static_cast<const uint32_t*>(data);
            for (size_t i = 0; i < n; ++i) out.push_back(p[i] ? 1u : 0u);
        }
        return out;
    }

    static GgufLayout inspect_gguf(const std::string& path) {
        GgufLayout l;
        if (path.empty()) return l;

        std::error_code ec;
        const auto sz = std::filesystem::file_size(path, ec);
        if (!ec) {
            l.file_bytes = static_cast<uint64_t>(sz);
        }

        struct gguf_init_params params = { true, nullptr };
        struct gguf_context* ctx = gguf_init_from_file(path.c_str(), params);
        if (!ctx) return l;

        std::string arch;
        const int64_t arch_id = gguf_find_key(ctx, "general.architecture");
        if (arch_id >= 0 && gguf_get_kv_type(ctx, arch_id) == GGUF_TYPE_STRING) {
            const char* a = gguf_get_val_str(ctx, arch_id);
            if (a) arch = a;
        }

        if (!arch.empty()) {
            const std::string pfx = arch + ".";
            const uint32_t n_layer = read_gguf_u32(ctx, pfx + "block_count", 0);
            const uint32_t n_embd = read_gguf_u32(ctx, pfx + "embedding_length", 0);
            const uint32_t n_head = read_gguf_u32(ctx, pfx + "attention.head_count", 0);
            const auto kv_arr = read_gguf_u32_arr(ctx, pfx + "attention.head_count_kv");
            const uint32_t n_head_kv = !kv_arr.empty()
                ? kv_arr.front()
                : read_gguf_u32(ctx, pfx + "attention.head_count_kv", n_head);
            const uint32_t default_hd = (n_head > 0) ? (n_embd / n_head) : 0;
            const uint32_t hd_k = read_gguf_u32(ctx, pfx + "attention.key_length", default_hd);
            const uint32_t hd_v = read_gguf_u32(ctx, pfx + "attention.value_length", hd_k);
            const uint32_t hd_k_swa = read_gguf_u32(ctx, pfx + "attention.key_length_swa", hd_k);
            const uint32_t hd_v_swa = read_gguf_u32(ctx, pfx + "attention.value_length_swa", hd_v);
            const uint32_t expert_count = read_gguf_u32(ctx, pfx + "expert_count", 0);
            uint32_t shared_kv = read_gguf_u32(ctx, pfx + "attention.shared_kv_layers", 0);
            if (shared_kv == 0 && arch == "gemma3n" && n_layer > 20) {
                // Match llama.cpp gemma3n.cpp: n_layer_kv_from_start = 20
                shared_kv = n_layer - 20;
            }
            const uint32_t swa = read_gguf_u32(ctx, pfx + "attention.sliding_window", 0);
            std::vector<uint8_t> swa_arr = read_gguf_bool_arr(ctx, pfx + "attention.sliding_window_pattern");
            if (swa_arr.empty() && swa > 0 && n_layer > 0) {
                uint32_t swa_pat = read_gguf_u32(ctx, pfx + "attention.sliding_window_pattern", 0);
                if (swa_pat <= 1) {
                    // Match llama.cpp load_swa_pattern() defaults for known architectures.
                    if (arch == "gemma3") swa_pat = 6;
                    else if (arch == "gemma3n") swa_pat = 5;
                    else if (arch == "openai-moe") swa_pat = 2;
                }
                if (swa_pat > 1) {
                    swa_arr.reserve(n_layer);
                    for (uint32_t i = 0; i < n_layer; ++i) {
                        swa_arr.push_back(((i + 1) % swa_pat != 0) ? 1u : 0u);
                    }
                }
            }

            // Hybrid linear-attention / recurrent layers (Qwen3.5, Qwen3.5 MoE, Qwen3-Next)
            std::vector<uint8_t> rec_arr = read_gguf_bool_arr(ctx, pfx + "attention.recurrent_layers");
            if (rec_arr.empty() && n_layer > 0) {
                uint32_t full_interval = read_gguf_u32(ctx, pfx + "full_attention_interval", 0);
                if (full_interval == 0 && (arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3next")) {
                    full_interval = 4;
                }
                if (full_interval > 1) {
                    rec_arr.reserve(n_layer);
                    for (uint32_t i = 0; i < n_layer; ++i) {
                        rec_arr.push_back(((i + 1) % full_interval != 0) ? 1u : 0u);
                    }
                }
            }

            // MLA (Multi-head Latent Attention, e.g. GLM-4.7 / DeepSeek)
            const uint32_t kv_lora_rank = read_gguf_u32(ctx, pfx + "attention.kv_lora_rank", 0);
            const uint32_t rope_dim = read_gguf_u32(ctx, pfx + "rope.dimension_count", 0);

            l.n_layer = static_cast<int>(n_layer);
            l.shared_kv_layers = shared_kv;
            l.sliding_window = swa;
            l.n_head_kv = n_head_kv;
            l.head_dim_k = hd_k;
            l.head_dim_v = hd_v;
            l.head_dim_k_swa = hd_k_swa;
            l.head_dim_v_swa = hd_v_swa;
            l.kv_lora_rank = kv_lora_rank;
            l.mla_rope_dim = (kv_lora_rank > 0) ? rope_dim : 0;
            l.head_count_kv_arr = kv_arr;
            l.is_swa_arr = std::move(swa_arr);
            l.is_recurrent_arr = std::move(rec_arr);
            l.is_moe = (expert_count > 0);
        }

        const int64_t n_tensors = gguf_get_n_tensors(ctx);
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char* name_c = gguf_get_tensor_name(ctx, i);
            const uint64_t tsize = static_cast<uint64_t>(gguf_get_tensor_size(ctx, i));
            if (name_c && std::strncmp(name_c, "blk.", 4) == 0) {
                l.layer_bytes += tsize;
                const std::string tname(name_c);
                if (tname.find(".ffn_") != std::string::npos &&
                    tname.find("_exps.weight") != std::string::npos) {
                    l.expert_bytes += tsize;
                }
            } else {
                l.other_bytes += tsize;
            }
        }
        if (l.expert_bytes > 0) l.is_moe = true;

        gguf_free(ctx);
        l.ok = (l.n_layer > 0) || (l.layer_bytes + l.other_bytes > 0);
        return l;
    }

    static void plan_offload(HardwareProfile& hw,
                             const std::string& main_path,
                             const std::string& draft_path,
                             int n_ctx,
                             bool kv_q4,
                             bool allow_auto_skip_draft = true,
                             bool allow_auto_kv_q4 = false) {
        refresh_ram(hw);
        hw.warning.clear();
        hw.offload_detail.clear();
        hw.skip_neural_draft = false;
        hw.auto_kv_q4 = false;
        hw.cpu_repack_active = false;
        hw.swa_compact = true;
        hw.n_layer = 0;
        hw.moe_gpu_expert_layers = 0;
        hw.main_gpu_mb = 0;
        hw.cpu_resident_mb = 0;
        hw.kv_main_mb = 0;

        if (hw.compute_mode == ComputeMode::CPU_ONLY) {
            hw.recommended_ngl_main = 0;
            hw.recommended_ngl_draft = 0;
            hw.use_moe_cpu_override = false;
            hw.cpu_resident_mb = bytes_to_mib_ceil(inspect_gguf(main_path).file_bytes);
            hw.offload_detail = "All layers on " + std::to_string(hw.p_cores)
                              + " pinned P-Cores (2-stage drafting on CPU)";
            hw.summary = make_summary(hw);
            return;
        }

#if defined(__APPLE__)
        // Unified Memory on Apple Silicon: full Metal GPU offload without CPU split.
        const GgufLayout apple_layout = inspect_gguf(main_path);
        hw.n_layer = apple_layout.n_layer;
        hw.main_gpu_mb = bytes_to_mib_ceil(apple_layout.file_bytes);
        hw.cpu_resident_mb = 0;
        hw.kv_main_mb = estimate_kv_mb(apple_layout, n_ctx, kv_q4);
        hw.recommended_ngl_main = 999;
        hw.recommended_ngl_draft = 999;
        hw.use_moe_cpu_override = false;
        hw.offload_detail = "Unified Memory: full Metal offload";
        hw.summary = make_summary(hw);
        return;
#else
        // Refresh free VRAM after any previous model was unloaded.
        probe_gpu(hw);
        if (!hw.gpu_available) {
            hw.compute_mode = ComputeMode::CPU_ONLY;
            hw.has_gpu_backend = false;
            hw.recommended_ngl_main = 0;
            hw.recommended_ngl_draft = 0;
            hw.use_moe_cpu_override = false;
            hw.cpu_resident_mb = bytes_to_mib_ceil(inspect_gguf(main_path).file_bytes);
            hw.notice = "No GPU backend available (CPU-only build or no GPU detected) - falling back to CPU-only.";
            hw.offload_detail = "All layers on " + std::to_string(hw.p_cores)
                              + " pinned P-Cores (2-stage drafting on CPU)";
            hw.summary = make_summary(hw);
            return;
        }

        const GgufLayout main_layout = inspect_gguf(main_path);
        GgufLayout draft_layout;
        const GgufLayout* draft_ptr = nullptr;
        if (!draft_path.empty()) {
            draft_layout = inspect_gguf(draft_path);
            draft_ptr = &draft_layout;
        }

        OffloadPlan plan;
        if (hw.compute_mode == ComputeMode::GPU_ONLY) {
            plan = plan_gpu_only(hw.gpu_free_mb, main_layout, draft_ptr, n_ctx, kv_q4);
        } else {
            const uint64_t reserve_mb = kVramReserveMb
                + ((hw.gpu_count > 1) ? static_cast<uint64_t>(hw.gpu_count - 1) * 400ULL : 0ULL);
            plan = plan_hybrid_smart(hw.gpu_free_mb, hw.gpu_total_mb, main_layout, draft_ptr,
                                     n_ctx, kv_q4, allow_auto_kv_q4, allow_auto_skip_draft, reserve_mb);
        }

        hw.n_layer = main_layout.n_layer;
        hw.moe_gpu_expert_layers = plan.moe_cpu_start_layer;
        hw.main_gpu_mb = plan.main_gpu_mb;
        hw.cpu_resident_mb = plan.cpu_resident_mb;
        hw.kv_main_mb = plan.kv_main_mb;
        hw.recommended_ngl_main = plan.ngl_main;
        hw.recommended_ngl_draft = plan.ngl_draft;
        hw.use_moe_cpu_override = plan.moe_cpu_override;
        hw.skip_neural_draft = plan.skip_neural_draft;
        hw.auto_kv_q4 = plan.auto_kv_q4;
        hw.offload_detail = plan.detail;
        hw.warning = plan.warning;
        hw.summary = make_summary(hw);
#endif
    }
};

} // namespace pcore
