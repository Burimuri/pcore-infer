#pragma once
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <set>
#include <string>
#include <thread>
#include <unordered_set>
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
    #include <filesystem>
    #include <fstream>
    #include <sched.h>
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
#if defined(__linux__)
    // Parses Linux sysfs CPU list syntax like "0-3,8,10-11" into integer IDs.
    static std::vector<int> parse_cpu_list(const std::string& raw) {
        std::vector<int> ids;
        size_t i = 0;
        const size_t n = raw.size();
        while (i < n) {
            while (i < n && !std::isdigit(static_cast<unsigned char>(raw[i]))) ++i;
            if (i >= n) break;
            int a = 0;
            while (i < n && std::isdigit(static_cast<unsigned char>(raw[i]))) {
                a = a * 10 + (raw[i++] - '0');
            }
            int b = a;
            if (i < n && raw[i] == '-') {
                ++i;
                b = 0;
                while (i < n && std::isdigit(static_cast<unsigned char>(raw[i]))) {
                    b = b * 10 + (raw[i++] - '0');
                }
            }
            if (b >= a && (b - a) <= 4096) {
                for (int id = a; id <= b; ++id) ids.push_back(id);
            }
        }
        return ids;
    }

    static std::string read_first_line(const std::string& path) {
        std::ifstream in(path);
        if (!in) return "";
        std::string line;
        std::getline(in, line);
        return line;
    }
#endif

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
                if (!cores.empty()) {
                    std::sort(cores.begin(), cores.end(), [](const CpuCoreInfo& a, const CpuCoreInfo& b) {
                        if (a.is_p_core != b.is_p_core) return a.is_p_core > b.is_p_core;
                        return a.logical_id < b.logical_id;
                    });
                    return cores;
                }
            }
        }
#elif defined(__linux__)
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path cpu_root("/sys/devices/system/cpu");
        if (fs::exists(cpu_root, ec) && fs::is_directory(cpu_root, ec)) {
            std::unordered_set<int> p_core_set;
            const std::string hybrid_line = read_first_line("/sys/devices/cpu_core/cpus");
            const bool has_hybrid = !hybrid_line.empty();
            if (has_hybrid) {
                for (int id : parse_cpu_list(hybrid_line)) p_core_set.insert(id);
            }

            std::set<int> phys_first_ids;
            for (const auto& entry : fs::directory_iterator(cpu_root, ec)) {
                if (ec) break;
                const std::string name = entry.path().filename().string();
                if (name.rfind("cpu", 0) != 0 || name.size() <= 3) continue;
                bool all_digits = true;
                for (size_t k = 3; k < name.size(); ++k) {
                    if (!std::isdigit(static_cast<unsigned char>(name[k]))) { all_digits = false; break; }
                }
                if (!all_digits) continue;

                const std::string topo_dir = (entry.path() / "topology").string();
                std::string sibs = read_first_line(topo_dir + "/core_cpus_list");
                if (sibs.empty()) sibs = read_first_line(topo_dir + "/thread_siblings_list");
                const auto parsed = parse_cpu_list(sibs);
                if (!parsed.empty()) {
                    phys_first_ids.insert(*std::min_element(parsed.begin(), parsed.end()));
                } else {
                    phys_first_ids.insert(std::stoi(name.substr(3)));
                }
            }

            for (int id : phys_first_ids) {
                const bool is_p = !has_hybrid || (p_core_set.count(id) > 0);
                cores.push_back({id, static_cast<uint8_t>(is_p ? 1 : 0), is_p});
            }
            if (!cores.empty()) {
                // Guard in case cpu_core/cpus was empty/unexpected
                bool any_p = false;
                for (const auto& c : cores) if (c.is_p_core) { any_p = true; break; }
                if (!any_p) {
                    for (auto& c : cores) { c.is_p_core = true; c.efficiency_class = 1; }
                }
                std::sort(cores.begin(), cores.end(), [](const CpuCoreInfo& a, const CpuCoreInfo& b) {
                    if (a.is_p_core != b.is_p_core) return a.is_p_core > b.is_p_core;
                    return a.logical_id < b.logical_id;
                });
                return cores;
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
        p_cores = (std::max)(1, p_cores);
        for (int i = 0; i < p_cores; ++i) {
            cores.push_back({i, 1, true});
        }
        return cores;
#endif
        // Fallback: estimate physical cores (half hardware_concurrency for SMT)
        unsigned int hw = std::thread::hardware_concurrency();
        int phys = (std::max)(1, static_cast<int>(hw > 2 ? hw / 2 : hw));
        for (int i = 0; i < phys; ++i) {
            cores.push_back({i * 2, 1, true});
        }
        return cores;
    }

    static std::vector<int> p_core_ids() {
        auto cores = detect();
        std::vector<int> ids;
        for (const auto& c : cores) {
            if (c.is_p_core) ids.push_back(c.logical_id);
        }
        if (ids.empty()) {
            for (const auto& c : cores) ids.push_back(c.logical_id);
        }
        return ids;
    }

    static std::vector<int> all_physical_core_ids() {
        auto cores = detect();
        std::vector<int> ids;
        ids.reserve(cores.size());
        for (const auto& c : cores) ids.push_back(c.logical_id);
        return ids;
    }

    static int total_physical_cores() {
#if defined(__APPLE__)
        int phys = 0;
        size_t len = sizeof(phys);
        if (sysctlbyname("hw.physicalcpu", &phys, &len, nullptr, 0) == 0 && phys > 0) {
            return phys;
        }
        return (std::max)(1, static_cast<int>(std::thread::hardware_concurrency()));
#else
        auto cores = detect();
        return (std::max)(1, static_cast<int>(cores.size()));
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
