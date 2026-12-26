#pragma once
#include "cpu_topology.hpp"
#include "llama.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
    #include <windows.h>
#elif defined(__linux__)
    #include <sys/sysinfo.h>
#elif defined(__APPLE__)
    #include <sys/sysctl.h>
#endif

namespace pcore {

struct HardwareProfile {
    int p_cores = 4;
    int total_cores = 4;
    int draft_threads = 4;
    uint64_t total_ram_mb = 16384;
    uint64_t avail_ram_mb = 8192;
    bool has_gpu_backend = false;
    bool is_cuda = false;
    int recommended_ngl_main = 0;
    int recommended_ngl_draft = 0;
    int recommended_ctx = 4096;
    bool use_moe_cpu_override = false; // Nur bei CUDA sinnvoll (vermeidet Vulkan-Regression)
    std::string summary;
};

class HardwareAuto {
public:
    static HardwareProfile detect(bool force_cpu_only = false) {
        HardwareProfile p;

        // 1. P-Cores erkennen
        auto cores = CpuTopology::detect();
        int p_cnt = 0;
        for (const auto& c : cores) {
            if (c.is_p_core) p_cnt++;
        }
        p.p_cores = (p_cnt > 0) ? p_cnt : 4;
        p.total_cores = std::max(p.p_cores, CpuTopology::total_physical_cores());
        p.draft_threads = std::max(1, std::min(4, p.p_cores));

        // 2. RAM erkennen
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
#elif defined(__APPLE__)
        uint64_t memsize = 0;
        size_t len = sizeof(memsize);
        if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0) {
            p.total_ram_mb = memsize / (1024ULL * 1024ULL);
            p.avail_ram_mb = (p.total_ram_mb * 2) / 3;
        }
#endif

        // 3. Sicheres Context-Fenster nach freiem RAM wählen
        if (p.total_ram_mb >= 30000) p.recommended_ctx = 8192;
        else if (p.total_ram_mb >= 15000) p.recommended_ctx = 4096;
        else p.recommended_ctx = 2048;

        // 4. GPU-Offload-Strategie wählen
        if (!force_cpu_only && llama_supports_gpu_offload()) {
            p.has_gpu_backend = true;
#if defined(GGML_USE_CUDA)
            p.is_cuda = true;
            p.recommended_ngl_draft = 999;   // Mini-Draft komplett in den VRAM (~1-2 ms!)
            p.recommended_ngl_main = 999;    // Attention + KV-Cache auf GPU
            p.use_moe_cpu_override = true;   // MoE-Experten auf P-Cores/DDR5 (CUDA-Optimal)
            p.summary = "Hybrid CUDA + P-Cores (Draft/Attention on GPU, MoE Experts on CPU)";
#elif defined(__APPLE__)
            p.is_cuda = false;
            p.recommended_ngl_draft = 999;
            p.recommended_ngl_main = 999;    // Unified Memory: full offload onto Metal GPU
            p.use_moe_cpu_override = false;  // No CPU split needed with Unified Memory
            p.summary = "Apple Silicon Unified Memory (Full Metal GPU + Draft)";
#else
            // Vulkan (AMD / Intel iGPU / dGPU): Draft in VRAM, konservativer Layer-Split
            p.is_cuda = false;
            p.recommended_ngl_draft = 999;
            p.recommended_ngl_main = 16;     // Beschleunigt Prefill & Attention ohne VRAM-Überlauf
            p.use_moe_cpu_override = false;  // Vermeidet bekannte Vulkan exps=CPU Regression
            p.summary = "Hybrid Vulkan + P-Cores (Draft & Prefill on GPU/iGPU, Rest on CPU)";
#endif
        } else {
            p.has_gpu_backend = false;
            p.recommended_ngl_main = 0;
            p.recommended_ngl_draft = 0;
            p.summary = "CPU-Only Full-Stack (P-Core Pinning + Q8_0 KV-Cache + 2-Stage Draft)";
        }

        return p;
    }
};

} // namespace pcore
