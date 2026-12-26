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
#elif defined(__APPLE__)
    #include <pthread.h>
    #include <sys/sysctl.h>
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
#elif defined(__APPLE__)
        int p_cores = 0;
        size_t len = sizeof(p_cores);
        if (sysctlbyname("hw.perflevel0.physicalcpu", &p_cores, &len, nullptr, 0) != 0 || p_cores <= 0) {
            len = sizeof(p_cores);
            if (sysctlbyname("hw.physicalcpu", &p_cores, &len, nullptr, 0) != 0 || p_cores <= 0) {
                p_cores = static_cast<int>(std::thread::hardware_concurrency());
            }
        }
        p_cores = std::max(1, p_cores);
        for (int i = 0; i < p_cores; ++i) {
            cores.push_back({i, 1, true});
        }
        return cores;
#endif
        // Fallback: estimate physical cores (half hardware_concurrency for SMT)
        unsigned int hw = std::thread::hardware_concurrency();
        int phys = std::max(1, static_cast<int>(hw > 2 ? hw / 2 : hw));
        for (int i = 0; i < phys; ++i) {
            cores.push_back({i * 2, 1, true});
        }
        return cores;
    }

    static int total_physical_cores() {
#if defined(_WIN32)
        auto cores = detect();
        return std::max(1, static_cast<int>(cores.size()));
#elif defined(__APPLE__)
        int phys = 0;
        size_t len = sizeof(phys);
        if (sysctlbyname("hw.physicalcpu", &phys, &len, nullptr, 0) == 0 && phys > 0) {
            return phys;
        }
        return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
#else
        unsigned int hw = std::thread::hardware_concurrency();
        return std::max(1, static_cast<int>(hw > 2 ? hw / 2 : hw));
#endif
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
#elif defined(__APPLE__)
        return pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0;
#else
        return false;
#endif
    }
};
