#pragma once
#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>

#if defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
#elif defined(__linux__)
    #include <fstream>
    #include <sched.h>
    #include <string>
#endif

struct CpuCoreInfo {
    int logical_id = 0;
    uint8_t efficiency_class = 0;
    bool is_p_core = true;
};

class CpuTopology {
public:
    static std::vector<CpuCoreInfo> detect() {
        std::vector<CpuCoreInfo> cores;

#if defined(_WIN32)
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        if (len > 0) {
            std::vector<uint8_t> buf(len);
            if (GetLogicalProcessorInformationEx(
                    RelationProcessorCore,
                    reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                    &len))
            {
                uint8_t max_eff = 0;
                size_t offset = 0;
                struct RawCore { int first_logical; uint8_t eff; };
                std::vector<RawCore> raw_cores;

                while (offset < len) {
                    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
                    if (info->Relationship == RelationProcessorCore) {
                        uint8_t eff = info->Processor.EfficiencyClass;
                        if (eff > max_eff) max_eff = eff;
                        KAFFINITY mask = info->Processor.GroupMask[0].Mask;
                        int first_id = -1;
                        for (int bit = 0; bit < 64; ++bit) {
                            if (mask & (static_cast<KAFFINITY>(1) << bit)) {
                                first_id = bit;
                                break;
                            }
                        }
                        if (first_id >= 0) raw_cores.push_back({first_id, eff});
                    }
                    offset += info->Size;
                }

                for (const auto& rc : raw_cores) {
                    cores.push_back({rc.first_logical, rc.eff, rc.eff == max_eff});
                }
                if (!cores.empty()) return cores;
            }
        }
#endif
        // Fallback: Physische Kerne schätzen (Halbe Hardware-Concurrency bei SMT)
        unsigned int hw = std::thread::hardware_concurrency();
        int phys = std::max(1, static_cast<int>(hw > 2 ? hw / 2 : hw));
        for (int i = 0; i < phys; ++i) {
            cores.push_back({i * 2, 1, true});
        }
        return cores;
    }

    static bool pin_process_to_p_cores() {
        auto cores = detect();
#if defined(_WIN32)
        DWORD_PTR mask = 0;
        for (const auto& c : cores) {
            if (c.is_p_core && c.logical_id < 64) {
                mask |= (static_cast<DWORD_PTR>(1) << c.logical_id);
            }
        }
        if (mask == 0) return false;
        return SetProcessAffinityMask(GetCurrentProcess(), mask) != 0;
#elif defined(__linux__)
        cpu_set_t set;
        CPU_ZERO(&set);
        int added = 0;
        for (const auto& c : cores) {
            if (c.is_p_core && c.logical_id < CPU_SETSIZE) {
                CPU_SET(c.logical_id, &set);
                added++;
            }
        }
        if (added == 0) return false;
        return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
        return false;
#endif
    }
};
