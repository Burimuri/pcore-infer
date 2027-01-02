#pragma once
#include "engine_core.hpp"
#include "web_assets.hpp"
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
    #include <windows.h>
#else
    #include <signal.h>
    #include <sys/types.h>
    #include <sys/wait.h>
    #include <unistd.h>
#endif

namespace pcore {

struct ModelPreset {
    std::string id;
    std::string name;
    std::string family;
    std::string category;
    int ram_gb = 8;
    std::string quant;
    std::string draft_label;
    std::string main_file;
    std::string main_url;
    uint64_t main_bytes = 0;
    std::string draft_file;
    std::string draft_url;
    uint64_t draft_bytes = 0;
    bool is_latest = false;
    std::string mmproj_file;
    std::string mmproj_url;
    uint64_t mmproj_bytes = 0;
};

inline const std::vector<ModelPreset>& get_presets() {
    static const std::vector<ModelPreset> presets = {
        // --- Newest 2025-2026 models (requires llama.cpp v1.2.0+) ---
        {
            "gemma4-e2b", "Gemma 4 E2B IT", "Gemma 4", "Fast", 6, "Q4_K_M",
            "N-gram Draft",
            "models/gemma-4-E2B-it-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf",
            3106738272ULL, "", "", 0ULL, true,
            "models/gemma-4-E2B-it-mmproj-F16.gguf",
            "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/mmproj-F16.gguf",
            1034944512ULL
        },
        {
            "gemma4-e4b", "Gemma 4 E4B IT", "Gemma 4", "Fast", 8, "Q4_K_M",
            "N-gram Draft",
            "models/gemma-4-E4B-it-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf",
            4977171584ULL, "", "", 0ULL, true,
            "models/gemma-4-E4B-it-mmproj-F16.gguf",
            "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/mmproj-F16.gguf",
            1040187392ULL
        },
        {
            "gemma4-26b-a4b", "Gemma 4 26B-A4B IT (MoE, 4B active)", "Gemma 4", "MoE", 24, "UD-Q4_K_M",
            "N-gram Draft",
            "models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
            16947541728ULL, "", "", 0ULL, true,
            "models/gemma-4-26B-A4B-it-mmproj-F16.gguf",
            "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/mmproj-F16.gguf",
            1279262720ULL
        },
        {
            "gemma4-31b", "Gemma 4 31B IT", "Gemma 4", "Large", 32, "Q4_K_M",
            "N-gram Draft",
            "models/gemma-4-31B-it-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/main/gemma-4-31B-it-Q4_K_M.gguf",
            18323733440ULL, "", "", 0ULL, true,
            "models/gemma-4-31B-it-mmproj-F16.gguf",
            "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/main/mmproj-F16.gguf",
            1279262720ULL
        },
        {
            "lfm2.5-1.2b", "Liquid LFM2.5 1.2B Instruct", "LFM2.5", "Fast", 4, "Q4_K_M",
            "N-gram Draft",
            "models/LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/LFM2.5-1.2B-Instruct-GGUF/resolve/main/LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
            730895584ULL, "", "", 0ULL, true, "", "", 0ULL
        },
        {
            "qwen3.5-2b", "Qwen3.5 2B", "Qwen3.5", "Fast", 4, "Q4_K_M",
            "N-gram Draft",
            "models/Qwen3.5-2B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
            1280835840ULL, "", "", 0ULL, true, "", "", 0ULL
        },
        {
            "smollm3-3b", "SmolLM3 3B", "SmolLM3", "Fast", 6, "Q4_K_M",
            "N-gram Draft",
            "models/SmolLM3-3B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/SmolLM3-3B-GGUF/resolve/main/SmolLM3-3B-Q4_K_M.gguf",
            1915306528ULL, "", "", 0ULL, false, "", "", 0ULL
        },
        {
            "qwen3.5-4b", "Qwen3.5 4B", "Qwen3.5", "Fast", 8, "Q4_K_M",
            "+ Qwen3.5 0.8B Draft",
            "models/Qwen3.5-4B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf",
            2740937888ULL,
            "models/Qwen3.5-0.8B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
            532517120ULL, true,
            "models/Qwen3.5-4B-mmproj-F16.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/mmproj-F16.gguf",
            708837376ULL
        },
        {
            "gemma3n-e4b", "Gemma 3n E4B IT", "Gemma 3n", "Fast", 8, "Q4_K_M",
            "N-gram Draft",
            "models/gemma-3n-E4B-it-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gemma-3n-E4B-it-GGUF/resolve/main/gemma-3n-E4B-it-Q4_K_M.gguf",
            4539054208ULL, "", "", 0ULL, false, "", "", 0ULL
        },
        {
            "qwen3.5-9b", "Qwen3.5 9B", "Qwen3.5", "Balanced", 12, "Q4_K_M",
            "+ Qwen3.5 0.8B Draft",
            "models/Qwen3.5-9B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf",
            5680522464ULL,
            "models/Qwen3.5-0.8B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
            532517120ULL, true,
            "models/Qwen3.5-9B-mmproj-F16.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/mmproj-F16.gguf",
            966787072ULL
        },
        {
            "deepseek-r1-0528-8b", "DeepSeek-R1-0528 Qwen3 8B", "DeepSeek-R1", "Reasoning", 12, "Q4_K_M",
            "+ Qwen3 0.6B Draft",
            "models/DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF/resolve/main/DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf",
            5027785216ULL,
            "models/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            396705472ULL, false, "", "", 0ULL
        },
        {
            "gpt-oss-20b", "OpenAI gpt-oss 20B (MoE)", "OpenAI", "MoE", 16, "Q4_K_M",
            "N-gram Draft",
            "models/gpt-oss-20b-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-Q4_K_M.gguf",
            11624759488ULL, "", "", 0ULL, true, "", "", 0ULL
        },
        {
            "mistral-small-3.2-24b", "Mistral Small 3.2 24B Instruct", "Mistral", "Large", 24, "Q4_K_M",
            "N-gram Draft",
            "models/Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF/resolve/main/Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf",
            14333922848ULL, "", "", 0ULL, false, "", "", 0ULL
        },
        {
            "devstral-small-24b", "Devstral Small 24B (2507)", "Mistral", "Coding", 24, "Q4_K_M",
            "N-gram Draft",
            "models/Devstral-Small-2507-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Devstral-Small-2507-GGUF/resolve/main/Devstral-Small-2507-Q4_K_M.gguf",
            14333918432ULL, "", "", 0ULL, false, "", "", 0ULL
        },
        {
            "magistral-small-24b", "Magistral Small 24B", "Mistral", "Reasoning", 24, "Q4_K_M",
            "N-gram Draft",
            "models/Magistral-Small-2506-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Magistral-Small-2506-GGUF/resolve/main/Magistral-Small-2506-Q4_K_M.gguf",
            14333910560ULL, "", "", 0ULL, false, "", "", 0ULL
        },
        {
            "inkling-2-mini", "Inkling 2 Mini (MoE, 3.4B active)", "Thinking Machines", "MoE", 24, "UD-Q4_K_M",
            "N-gram Draft",
            "models/Inkling-2-Mini-UD-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q4_K_M.gguf",
            16610544608ULL, "", "", 0ULL, true, "", "", 0ULL
        },
        {
            "qwen3.5-27b", "Qwen3.5 27B", "Qwen3.5", "Large", 32, "Q4_K_M",
            "+ Qwen3.5 0.8B Draft",
            "models/Qwen3.5-27B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/resolve/main/Qwen3.5-27B-Q4_K_M.gguf",
            16740812704ULL,
            "models/Qwen3.5-0.8B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
            532517120ULL, true,
            "models/Qwen3.5-27B-mmproj-F16.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/resolve/main/mmproj-F16.gguf",
            976224256ULL
        },
        {
            "qwen3.6-27b", "Qwen3.6 27B", "Qwen3.6", "Coding", 32, "Q4_K_M",
            "N-gram Draft",
            "models/Qwen3.6-27B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/resolve/main/Qwen3.6-27B-Q4_K_M.gguf",
            16817244384ULL, "", "", 0ULL, true, "", "", 0ULL
        },
        {
            "qwen3.8-27b", "Qwen3.8 27B", "Qwen3.8", "Reasoning", 32, "UD-Q4_K_M",
            "N-gram Draft",
            "models/Qwen3.8-27B-UD-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_M.gguf",
            16564259744ULL, "", "", 0ULL, true, "", "", 0ULL
        },
        {
            "glm-4.7-flash", "GLM-4.7 Flash (MoE 30B-A3B)", "GLM", "MoE", 32, "Q4_K_M",
            "N-gram Draft",
            "models/GLM-4.7-Flash-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/resolve/main/GLM-4.7-Flash-Q4_K_M.gguf",
            18312339808ULL, "", "", 0ULL, true, "", "", 0ULL
        },
        {
            "qwen3-coder-30b-a3b", "Qwen3-Coder 30B-A3B (MoE)", "Qwen3 Coder", "Coding", 32, "Q4_K_M",
            "+ Qwen3 0.6B Draft",
            "models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
            18556689568ULL,
            "models/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            396705472ULL, true, "", "", 0ULL
        },
        {
            "qwen3.5-35b-a3b", "Qwen3.5 35B-A3B (MoE, 3B active)", "Qwen3.5 MoE", "MoE", 32, "Q4_K_M",
            "+ Qwen3.5 0.8B Draft",
            "models/Qwen3.5-35B-A3B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/resolve/main/Qwen3.5-35B-A3B-Q4_K_M.gguf",
            22016023168ULL,
            "models/Qwen3.5-0.8B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
            532517120ULL, true, "", "", 0ULL
        },
        {
            "qwen3-coder-next", "Qwen3-Coder-Next (MoE 80B-A3B)", "Qwen3 Coder", "Coding", 64, "Q4_K_M",
            "N-gram Draft",
            "models/Qwen3-Coder-Next-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF/resolve/main/Qwen3-Coder-Next-Q4_K_M.gguf",
            48528320544ULL, "", "", 0ULL, true, "", "", 0ULL
        },
        // --- Classic verified models ---
        {
            "qwen2.5-1.5b", "Qwen2.5 1.5B Instruct", "Qwen2.5", "Fast", 4, "Q4_K_M",
            "N-gram Draft",
            "models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
            986048768ULL, "", "", 0ULL, false, "", "", 0ULL
        },
        {
            "qwen3-1.7b", "Qwen3 1.7B", "Qwen3", "Fast", 4, "Q4_K_M",
            "N-gram Draft",
            "models/Qwen3-1.7B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
            1107409472ULL, "", "", 0ULL, false, "", "", 0ULL
        },
        {
            "qwen2.5-3b", "Qwen2.5 3B Instruct", "Qwen2.5", "Fast", 8, "Q4_K_M",
            "+ Qwen2.5 0.5B Draft",
            "models/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
            1929903264ULL,
            "models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            397808192ULL, false, "", "", 0ULL
        },
        {
            "llama3.2-3b", "Llama 3.2 3B Instruct", "Llama 3.2", "Fast", 8, "Q4_K_M",
            "+ Llama 3.2 1B Draft",
            "models/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            2019377696ULL,
            "models/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            807694464ULL, false, "", "", 0ULL
        },
        {
            "qwen3-4b", "Qwen3 4B", "Qwen3", "Fast", 8, "Q4_K_M",
            "+ Qwen3 0.6B Draft",
            "models/Qwen3-4B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
            2497281312ULL,
            "models/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            396705472ULL, false, "", "", 0ULL
        },
        {
            "gemma3-4b", "Gemma 3 4B IT", "Gemma 3", "Fast", 8, "Q4_K_M",
            "+ Gemma 3 1B Draft",
            "models/google_gemma-3-4b-it-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/google_gemma-3-4b-it-GGUF/resolve/main/google_gemma-3-4b-it-Q4_K_M.gguf",
            2489758112ULL,
            "models/google_gemma-3-1b-it-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q4_K_M.gguf",
            806058496ULL, false, "", "", 0ULL
        },
        {
            "qwen2.5-7b", "Qwen2.5 7B Instruct", "Qwen2.5", "Balanced", 12, "Q4_K_M",
            "+ Qwen2.5 0.5B Draft",
            "models/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            4683074240ULL,
            "models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            397808192ULL, false, "", "", 0ULL
        },
        {
            "qwen2.5-coder-7b", "Qwen2.5 Coder 7B Instruct", "Qwen2.5 Coder", "Coding", 12, "Q4_K_M",
            "+ Coder 0.5B Draft",
            "models/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
            4683074336ULL,
            "models/Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
            397808288ULL, false, "", "", 0ULL
        },
        {
            "qwen3-8b", "Qwen3 8B", "Qwen3", "Balanced", 12, "Q4_K_M",
            "+ Qwen3 0.6B Draft",
            "models/Qwen3-8B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
            5027784512ULL,
            "models/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            396705472ULL, false, "", "", 0ULL
        },
        {
            "llama3.1-8b", "Llama 3.1 8B Instruct", "Llama 3.1", "Balanced", 12, "Q4_K_M",
            "+ Llama 3.2 1B Draft",
            "models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
            4920739232ULL,
            "models/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            807694464ULL, false, "", "", 0ULL
        },
        {
            "deepseek-r1-7b", "DeepSeek-R1 Distill Qwen 7B", "DeepSeek-R1", "Reasoning", 12, "Q4_K_M",
            "N-gram Draft",
            "models/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
            4683073504ULL, "", "", 0ULL, false, "", "", 0ULL
        },
        {
            "gemma3-12b", "Gemma 3 12B IT", "Gemma 3", "Balanced", 16, "Q4_K_M",
            "+ Gemma 3 1B Draft",
            "models/google_gemma-3-12b-it-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/google_gemma-3-12b-it-GGUF/resolve/main/google_gemma-3-12b-it-Q4_K_M.gguf",
            7300575264ULL,
            "models/google_gemma-3-1b-it-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q4_K_M.gguf",
            806058496ULL, false, "", "", 0ULL
        },
        {
            "mistral-nemo-12b", "Mistral Nemo 12B Instruct", "Mistral", "Balanced", 16, "Q4_K_M",
            "N-gram Draft",
            "models/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Mistral-Nemo-Instruct-2407-GGUF/resolve/main/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
            7477208192ULL, "", "", 0ULL, false, "", "", 0ULL
        },
        {
            "phi4-14b", "Phi-4 14B", "Phi-4", "Reasoning", 16, "Q4_K_M",
            "N-gram Draft",
            "models/phi-4-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/phi-4-GGUF/resolve/main/phi-4-Q4_K_M.gguf",
            9053114816ULL, "", "", 0ULL, false, "", "", 0ULL
        },
        {
            "qwen2.5-14b", "Qwen2.5 14B Instruct", "Qwen2.5", "Large", 24, "Q4_K_M",
            "+ Qwen2.5 0.5B Draft",
            "models/Qwen2.5-14B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf",
            8988110976ULL,
            "models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            397808192ULL, false, "", "", 0ULL
        },
        {
            "qwen2.5-coder-14b", "Qwen2.5 Coder 14B Instruct", "Qwen2.5 Coder", "Coding", 24, "Q4_K_M",
            "+ Coder 0.5B Draft",
            "models/Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf",
            8988111072ULL,
            "models/Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
            397808288ULL, false, "", "", 0ULL
        },
        {
            "qwen3-14b", "Qwen3 14B", "Qwen3", "Large", 24, "Q4_K_M",
            "+ Qwen3 0.6B Draft",
            "models/Qwen3-14B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf",
            9001753984ULL,
            "models/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            396705472ULL, false, "", "", 0ULL
        },
        {
            "deepseek-r1-14b", "DeepSeek-R1 Distill Qwen 14B", "DeepSeek-R1", "Reasoning", 24, "Q4_K_M",
            "N-gram Draft",
            "models/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
            8988110240ULL, "", "", 0ULL, false, "", "", 0ULL
        },
        {
            "gemma3-27b", "Gemma 3 27B IT", "Gemma 3", "Large", 32, "Q4_K_M",
            "+ Gemma 3 1B Draft",
            "models/google_gemma-3-27b-it-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/google_gemma-3-27b-it-GGUF/resolve/main/google_gemma-3-27b-it-Q4_K_M.gguf",
            16546404992ULL,
            "models/google_gemma-3-1b-it-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q4_K_M.gguf",
            806058496ULL, false, "", "", 0ULL
        },
        {
            "qwen3-30b-a3b", "Qwen3 30B-A3B (MoE, ~3B active)", "Qwen3 MoE", "MoE", 32, "Q4_K_M",
            "+ Qwen3 0.6B Draft",
            "models/Qwen3-30B-A3B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf",
            18556686912ULL,
            "models/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            396705472ULL, false, "", "", 0ULL
        },
        {
            "qwen2.5-32b", "Qwen2.5 32B Instruct", "Qwen2.5", "Large", 32, "Q4_K_M",
            "+ Qwen2.5 0.5B Draft",
            "models/Qwen2.5-32B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/resolve/main/Qwen2.5-32B-Instruct-Q4_K_M.gguf",
            19851336576ULL,
            "models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            397808192ULL, false, "", "", 0ULL
        },
        {
            "qwen2.5-coder-32b", "Qwen2.5 Coder 32B Instruct", "Qwen2.5 Coder", "Coding", 32, "Q4_K_M",
            "+ Coder 0.5B Draft",
            "models/Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-Coder-32B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
            19851336672ULL,
            "models/Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
            397808288ULL, false, "", "", 0ULL
        },
        {
            "qwen3-32b", "Qwen3 32B", "Qwen3", "Large", 32, "Q4_K_M",
            "+ Qwen3 0.6B Draft",
            "models/Qwen3-32B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-32B-GGUF/resolve/main/Qwen3-32B-Q4_K_M.gguf",
            19762150048ULL,
            "models/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            396705472ULL, false, "", "", 0ULL
        },
        {
            "llama3.3-70b", "Llama 3.3 70B Instruct", "Llama 3.3", "Large", 64, "Q4_K_M",
            "+ Llama 3.2 1B Draft",
            "models/Llama-3.3-70B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Llama-3.3-70B-Instruct-GGUF/resolve/main/Llama-3.3-70B-Instruct-Q4_K_M.gguf",
            42520398816ULL,
            "models/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            807694464ULL, false, "", "", 0ULL
        }
    };
    return presets;
}

inline std::string to_lower_copy(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

inline std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

inline double bytes_to_mb(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

inline uint64_t file_size_or_zero(const std::string& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) return 0;
    auto sz = std::filesystem::file_size(path, ec);
    return ec ? 0ULL : static_cast<uint64_t>(sz);
}

inline bool is_file_complete(const std::string& path) {
    return file_size_or_zero(path) > 1024ULL * 1024ULL;
}

inline bool is_safe_gguf_filename(const std::string& name) {
    if (name.empty() || name.size() > 240) return false;
    if (name.find("..") != std::string::npos) return false;
    for (unsigned char c : name) {
        if (c < 0x20 || c == '/' || c == '\\' || c == ':' || c == '\"' || c == '\'' || c == '?' || c == '*') {
            return false;
        }
    }
    if (name.size() < 6) return false;
    return to_lower_copy(name.substr(name.size() - 5)) == ".gguf";
}

inline int parse_ctx_param(const std::string& raw) {
    if (raw.empty()) return 0;
    char* end = nullptr;
    long v = std::strtol(raw.c_str(), &end, 10);
    if (end == raw.c_str() || v <= 0) return 0;
    return std::clamp(static_cast<int>(v), 512, 131072);
}

inline void parse_kv_mode(const std::string& kv_mode_raw,
                          const std::string& kv_q4_raw,
                          bool has_kv_q4,
                          bool& kv_q4_out,
                          bool& allow_auto_kv_q4_out) {
    const std::string m = to_lower_copy(kv_mode_raw);
    if (m == "q4") {
        kv_q4_out = true;
        allow_auto_kv_q4_out = false;
        return;
    }
    if (m == "q8") {
        kv_q4_out = false;
        allow_auto_kv_q4_out = false;
        return;
    }
    if (m == "auto") {
        kv_q4_out = false;
        allow_auto_kv_q4_out = true;
        return;
    }
    if (has_kv_q4) {
        kv_q4_out = (kv_q4_raw == "1" || to_lower_copy(kv_q4_raw) == "true");
        allow_auto_kv_q4_out = false;
        return;
    }
    kv_q4_out = false;
    allow_auto_kv_q4_out = true;
}

inline bool base64_decode(const std::string& input, std::vector<uint8_t>& out, size_t max_bytes) {
    static const int8_t kTable[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };

    out.clear();
    out.reserve((std::min)(max_bytes, (input.size() * 3) / 4 + 4));
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : input) {
        if (c == '=') break;
        if (std::isspace(c)) continue;
        const int8_t d = kTable[c];
        if (d == -1) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            if (out.size() >= max_bytes) return false;
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return !out.empty();
}

inline bool extract_messages_json(const nlohmann::json& j,
                                  std::vector<ChatMessage>& msgs,
                                  size_t& total_images_out,
                                  std::string& err_out) {
    msgs.clear();
    total_images_out = 0;
    if (!j.contains("messages") || !j["messages"].is_array()) {
        err_out = "Missing messages array";
        return false;
    }

    constexpr size_t kMaxImagesPerMessage = 4;
    constexpr size_t kMaxImageBytes = 16ULL * 1024ULL * 1024ULL;

    for (const auto& item : j["messages"]) {
        if (!item.is_object()) continue;
        ChatMessage cm;
        if (item.contains("role") && item["role"].is_string()) {
            cm.role = item["role"].get<std::string>();
        }
        if (cm.role.empty()) continue;

        if (item.contains("content")) {
            const auto& content = item["content"];
            if (content.is_string()) {
                cm.content = content.get<std::string>();
            } else if (content.is_array()) {
                for (const auto& part : content) {
                    if (!part.is_object()) continue;
                    const std::string ptype = part.value("type", "");
                    if (ptype == "text" && part.contains("text") && part["text"].is_string()) {
                        if (!cm.content.empty()) cm.content += '\n';
                        cm.content += part["text"].get<std::string>();
                    } else if (ptype == "image_url" && part.contains("image_url")) {
                        std::string url;
                        if (part["image_url"].is_object() && part["image_url"].contains("url") && part["image_url"]["url"].is_string()) {
                            url = part["image_url"]["url"].get<std::string>();
                        } else if (part["image_url"].is_string()) {
                            url = part["image_url"].get<std::string>();
                        }
                        if (url.rfind("data:image/", 0) != 0) {
                            err_out = "Only base64 data:image/* URLs are supported.";
                            return false;
                        }
                        const size_t b64_marker = url.find(";base64,");
                        if (b64_marker == std::string::npos) {
                            err_out = "Malformed image data URL (missing ;base64,).";
                            return false;
                        }
                        if (cm.images.size() >= kMaxImagesPerMessage) {
                            err_out = "Maximum 4 images per message allowed.";
                            return false;
                        }
                        std::vector<uint8_t> decoded;
                        if (!base64_decode(url.substr(b64_marker + 8), decoded, kMaxImageBytes)) {
                            err_out = "Failed to decode base64 image (or exceeds 16 MB limit).";
                            return false;
                        }
                        cm.images.push_back(std::move(decoded));
                    }
                }
            }
        }
        total_images_out += cm.images.size();
        msgs.push_back(std::move(cm));
    }
    if (msgs.empty()) {
        err_out = "Missing messages";
        return false;
    }
    return true;
}

inline bool normalize_gguf_url(const std::string& raw,
                               std::string& out_url,
                               std::string& out_filename,
                               std::string& err_out) {
    std::string s = trim_copy(raw);
    if (s.empty()) {
        err_out = "Please enter a Hugging Face GGUF URL or owner/repo/file.gguf shorthand.";
        return false;
    }
    for (unsigned char c : s) {
        if (c <= 0x20 || c == '\"' || c == '\'' || c == '`' || c == '\\') {
            err_out = "URL contains invalid whitespace or characters.";
            return false;
        }
    }

    // Expand shorthand: owner/repo/path/to/file.gguf -> Hugging Face resolve/main URL
    if (s.find("://") == std::string::npos) {
        const size_t s1 = s.find('/');
        const size_t s2 = (s1 != std::string::npos) ? s.find('/', s1 + 1) : std::string::npos;
        if (s1 == std::string::npos || s2 == std::string::npos || s.find("..") != std::string::npos) {
            err_out = "Invalid format. Use https://.../*.gguf or owner/repo/file.gguf.";
            return false;
        }
        const std::string owner_repo = s.substr(0, s2);
        const std::string file_part = s.substr(s2 + 1);
        s = "https://huggingface.co/" + owner_repo + "/resolve/main/" + file_part;
    }

    if (s.rfind("https://", 0) != 0) {
        err_out = "Only https:// URLs are allowed.";
        return false;
    }
    if (s.find("..") != std::string::npos) {
        err_out = "URL path traversal ('..') is not allowed.";
        return false;
    }

    // Convert Hugging Face web /blob/ links to direct /resolve/ links
    if (s.find("https://huggingface.co/") == 0 || s.find("https://www.huggingface.co/") == 0) {
        const size_t blob_pos = s.find("/blob/");
        if (blob_pos != std::string::npos) {
            s.replace(blob_pos, 6, "/resolve/");
        }
    }

    std::string path_only = s;
    const size_t qpos = path_only.find_first_of("?#");
    if (qpos != std::string::npos) path_only = path_only.substr(0, qpos);
    const size_t slash = path_only.rfind('/');
    if (slash == std::string::npos || slash + 1 >= path_only.size()) {
        err_out = "Could not extract .gguf filename from URL.";
        return false;
    }
    const std::string fname = path_only.substr(slash + 1);
    if (!is_safe_gguf_filename(fname)) {
        err_out = "URL must point to a safe .gguf filename.";
        return false;
    }

    out_url = s;
    out_filename = fname;
    return true;
}

struct LocalModelEntry {
    std::string file;
    std::string path;
    uint64_t bytes = 0;
};

inline std::vector<LocalModelEntry> scan_local_gguf_files() {
    namespace fs = std::filesystem;
    std::vector<LocalModelEntry> out;
    std::unordered_set<std::string> known;
    for (const auto& p : get_presets()) {
        if (!p.main_file.empty()) known.insert(fs::path(p.main_file).filename().string());
        if (!p.draft_file.empty()) known.insert(fs::path(p.draft_file).filename().string());
        if (!p.mmproj_file.empty()) known.insert(fs::path(p.mmproj_file).filename().string());
    }
    std::error_code ec;
    if (!fs::exists("models", ec) || !fs::is_directory("models", ec)) return out;
    for (const auto& entry : fs::directory_iterator("models", ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        std::string fname = entry.path().filename().string();
        if (!is_safe_gguf_filename(fname)) continue;
        if (known.count(fname)) continue;
        if (to_lower_copy(fname).find("mmproj") != std::string::npos) continue;
        uint64_t sz = static_cast<uint64_t>(entry.file_size(ec));
        if (ec || sz <= 1024ULL * 1024ULL) continue;
        out.push_back({fname, (fs::path("models") / fname).string(), sz});
    }
    std::sort(out.begin(), out.end(),
              [](const LocalModelEntry& a, const LocalModelEntry& b) { return a.file < b.file; });
    return out;
}

struct DownloadState {
    std::mutex mu;
    bool busy = false;
    std::atomic<bool> cancel_requested{false};
    std::string phase = "idle"; // idle | downloading | loading | ready | error | cancelled
    std::string preset_id;
    std::string preset_name;
    std::string current_file;
    int file_index = 0;
    int file_count = 0;
    uint64_t file_downloaded_bytes = 0;
    uint64_t file_total_bytes = 0;
    uint64_t total_downloaded_bytes = 0;
    uint64_t total_bytes = 0;
    double speed_mbps = 0.0;
    std::string message = "Select a model to download and start";
    std::string active_model;
    std::string active_preset_id;
    std::string active_model_file;
    std::string status = "Select a model preset";
};

#if defined(_WIN32)
inline std::string win_quote_arg(const std::string& arg) {
    if (arg.find_first_of(" \t\"") == std::string::npos) return arg;
    std::string out = "\"";
    for (char c : arg) {
        if (c == '\"') out += "\\\"";
        else out.push_back(c);
    }
    out += "\"";
    return out;
}
#endif

// Spawns curl directly via argv (no shell) so user URLs are safe and downloads can be cancelled cleanly.
inline bool download_file_with_progress(
    const std::string& url,
    const std::string& dest,
    uint64_t expected_bytes,
    int file_index,
    int file_count,
    uint64_t bytes_before_this_file,
    uint64_t grand_total_bytes,
    DownloadState& state)
{
    namespace fs = std::filesystem;
    if (is_file_complete(dest)) {
        uint64_t existing = file_size_or_zero(dest);
        uint64_t effective = expected_bytes > 0 ? expected_bytes : existing;
        std::lock_guard<std::mutex> lock(state.mu);
        state.file_index = file_index;
        state.file_count = file_count;
        state.current_file = fs::path(dest).filename().string();
        state.file_downloaded_bytes = effective;
        state.file_total_bytes = effective;
        state.total_downloaded_bytes = (std::min)(grand_total_bytes, bytes_before_this_file + effective);
        state.speed_mbps = 0.0;
        state.message = "Already downloaded: " + state.current_file;
        return true;
    }

    std::error_code ec;
    const auto parent = fs::path(dest).parent_path();
    if (!parent.empty()) fs::create_directories(parent, ec);
    const std::string part = dest + ".part";
    const std::string fname = fs::path(dest).filename().string();

    {
        std::lock_guard<std::mutex> lock(state.mu);
        state.phase = "downloading";
        state.file_index = file_index;
        state.file_count = file_count;
        state.current_file = fname;
        state.file_downloaded_bytes = file_size_or_zero(part);
        state.file_total_bytes = expected_bytes;
        state.total_downloaded_bytes = bytes_before_this_file + state.file_downloaded_bytes;
        state.speed_mbps = 0.0;
        state.message = "Downloading file " + std::to_string(file_index) + "/" +
                        std::to_string(file_count) + ": " + fname;
        state.status = state.message;
    }

    using Clock = std::chrono::steady_clock;
    auto prev_time = Clock::now();
    uint64_t prev_bytes = file_size_or_zero(part);
    double smooth_speed = 0.0;
    auto update_progress = [&]() {
        uint64_t cur_bytes = file_size_or_zero(part);
        auto now = Clock::now();
        double dt = std::chrono::duration<double>(now - prev_time).count();
        if (dt >= 0.4) {
            double delta_mb = bytes_to_mb(cur_bytes > prev_bytes ? (cur_bytes - prev_bytes) : 0ULL);
            double inst_speed = delta_mb / dt;
            smooth_speed = (smooth_speed > 0.0) ? (0.65 * smooth_speed + 0.35 * inst_speed) : inst_speed;
            prev_bytes = cur_bytes;
            prev_time = now;
        }
        std::lock_guard<std::mutex> lock(state.mu);
        state.file_downloaded_bytes = cur_bytes;
        if (expected_bytes > 0 && cur_bytes > state.file_total_bytes) {
            state.file_total_bytes = cur_bytes;
        }
        uint64_t effective_total = (std::max)(grand_total_bytes, bytes_before_this_file + cur_bytes);
        state.total_bytes = effective_total;
        state.total_downloaded_bytes = bytes_before_this_file + cur_bytes;
        state.speed_mbps = smooth_speed;
    };

    int exit_code = -1;
    bool cancelled = false;

#if defined(_WIN32)
    std::string cmdline = "curl.exe -L --fail -C - --silent --show-error -o " +
                          win_quote_arg(part) + " " + win_quote_arg(url);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::vector<char> mutable_cmd(cmdline.begin(), cmdline.end());
    mutable_cmd.push_back('\0');
    if (!CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        return false;
    }
    CloseHandle(pi.hThread);
    while (true) {
        DWORD w = WaitForSingleObject(pi.hProcess, 200);
        if (w == WAIT_OBJECT_0) {
            DWORD code = 1;
            GetExitCodeProcess(pi.hProcess, &code);
            exit_code = static_cast<int>(code);
            break;
        }
        if (state.cancel_requested.load(std::memory_order_relaxed)) {
            cancelled = true;
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 2000);
            break;
        }
        update_progress();
    }
    CloseHandle(pi.hProcess);
#else
    pid_t pid = fork();
    if (pid < 0) {
        return false;
    }
    if (pid == 0) {
        std::vector<std::string> args = {
            "curl", "-L", "--fail", "-C", "-", "--silent", "--show-error",
            "-o", part, url
        };
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (auto& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);
        execvp("curl", argv.data());
        _exit(127);
    }

    int status = 0;
    while (true) {
        pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid) {
            if (WIFEXITED(status)) exit_code = WEXITSTATUS(status);
            break;
        }
        if (r < 0) break;
        if (state.cancel_requested.load(std::memory_order_relaxed)) {
            cancelled = true;
            kill(pid, SIGTERM);
            bool reaped = false;
            for (int i = 0; i < 10; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                if (waitpid(pid, &status, WNOHANG) == pid) {
                    reaped = true;
                    break;
                }
            }
            if (!reaped) {
                kill(pid, SIGKILL);
                waitpid(pid, &status, 0);
            }
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        update_progress();
    }
#endif

    if (cancelled) return false;
    uint64_t final_bytes = file_size_or_zero(part);
    if (exit_code != 0 || final_bytes <= 1024ULL * 1024ULL) {
        return false;
    }

    if (fs::exists(dest, ec)) fs::remove(dest, ec);
    fs::rename(part, dest, ec);
    if (ec) return false;

    uint64_t completed = file_size_or_zero(dest);
    std::lock_guard<std::mutex> lock(state.mu);
    state.file_downloaded_bytes = completed;
    state.file_total_bytes = (std::max)(expected_bytes, completed);
    state.total_downloaded_bytes = bytes_before_this_file + state.file_total_bytes;
    state.speed_mbps = 0.0;
    return true;
}

inline const ModelPreset* find_preset_by_id(const std::string& id) {
    for (const auto& p : get_presets()) {
        if (p.id == id) return &p;
    }
    return nullptr;
}

inline void start_web_server(InferenceEngine& engine, int port, float conf_threshold, const std::string& host = "127.0.0.1") {
    {
        auto hw = engine.hardware();
        if (!hw.gpu_probed) {
            HardwareAuto::probe_gpu(hw);
            engine.set_hardware(hw);
        }
    }

    auto make_mode_hw = [&](ComputeMode m) -> HardwareProfile {
        HardwareProfile nhw = HardwareAuto::detect(m);
        if (m == ComputeMode::CPU_ONLY) {
            // Preserve GPU capability info so the UI never locks out switching back to Hybrid/GPU.
            HardwareProfile prev = engine.hardware();
            if (!prev.gpu_probed) {
                HardwareAuto::probe_gpu(prev);
            }
            nhw.gpu_probed = prev.gpu_probed;
            nhw.gpu_available = prev.gpu_available;
            nhw.gpu_backend = prev.gpu_backend;
            nhw.gpu_name = prev.gpu_name;
            nhw.build_gpu_backend = prev.build_gpu_backend;
            nhw.gpu_free_mb = prev.gpu_free_mb;
            nhw.gpu_total_mb = prev.gpu_total_mb;
            nhw.is_cuda = prev.is_cuda;
        }
        return nhw;
    };

    httplib::Server svr;
    DownloadState dl;
    std::thread worker;
    std::mutex worker_mu;
    std::mutex chats_mu;
    const std::string chats_path = "chats.json";

    if (engine.is_loaded()) {
        std::lock_guard<std::mutex> lock(dl.mu);
        const std::string fname = std::filesystem::path(engine.model_name()).filename().string();
        dl.active_model_file = fname;
        dl.active_model = fname;
        dl.active_preset_id.clear();
        for (const auto& p : get_presets()) {
            if (std::filesystem::path(p.main_file).filename().string() == fname) {
                dl.active_preset_id = p.id;
                dl.active_model = p.name;
                break;
            }
        }
        dl.status = "Ready: " + dl.active_model;
        dl.message = dl.status;
    }

    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Cache-Control", "no-cache");
        res.set_content(reinterpret_cast<const char*>(assets::kWebIndexHtml),
                        assets::kWebIndexHtmlLen,
                        "text/html; charset=utf-8");
    });

    svr.Get("/styles.css", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Cache-Control", "no-cache");
        res.set_content(reinterpret_cast<const char*>(assets::kWebStylesCss),
                        assets::kWebStylesCssLen,
                        "text/css; charset=utf-8");
    });

    svr.Get("/app.js", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Cache-Control", "no-cache");
        res.set_content(reinterpret_cast<const char*>(assets::kWebAppJs),
                        assets::kWebAppJsLen,
                        "application/javascript; charset=utf-8");
    });

    svr.Get("/api/info", [&](const httplib::Request&, httplib::Response& res) {
        const HardwareProfile hw = engine.hardware();
        nlohmann::json j;
        j["version"] = "4.1.0";
        j["p_cores"] = hw.p_cores;
        j["e_cores"] = hw.e_cores;
        j["total_cores"] = hw.total_cores;
        j["numa_nodes"] = hw.numa_nodes;
        j["ram_mb"] = hw.total_ram_mb;
        j["avail_ram_mb"] = hw.avail_ram_mb;
        j["gpu_count"] = hw.gpu_count;
        j["cpu_simd"] = hw.cpu_simd;
        j["cpu_repack"] = hw.cpu_repack_active;
        j["swa_compact"] = hw.swa_compact;
        j["auto_kv_q4"] = hw.auto_kv_q4;
        j["n_batch"] = hw.active_n_batch;
        j["n_ubatch"] = hw.active_n_ubatch;
        j["loaded"] = engine.is_loaded();
        j["n_ctx"] = engine.n_ctx();
        j["kv_q4"] = engine.is_kv_q4();
        j["has_neural_draft"] = engine.has_neural_draft();
        j["skip_neural_draft"] = hw.skip_neural_draft;
        j["neural_auto_paused"] = engine.neural_auto_paused();
        j["supports_thinking_toggle"] = engine.supports_thinking_toggle();
        j["think_start"] = engine.think_start_tag();
        j["think_end"] = engine.think_end_tag();
        j["compute_mode"] = compute_mode_name(hw.compute_mode);
        j["requested_mode"] = compute_mode_name(hw.requested_mode);
        j["gpu_available"] = hw.gpu_available;
        j["gpu_backend"] = hw.gpu_backend;
        j["gpu_name"] = hw.gpu_name;
        j["gpu_free_mb"] = hw.gpu_free_mb;
        j["gpu_total_mb"] = hw.gpu_total_mb;
        j["build_gpu_backend"] = hw.build_gpu_backend;
        j["ngl_main"] = hw.recommended_ngl_main;
        j["ngl_draft"] = hw.recommended_ngl_draft;
        j["n_layer"] = hw.n_layer;
        j["main_gpu_mb"] = hw.main_gpu_mb;
        j["kv_main_mb"] = hw.kv_main_mb;
        j["moe_gpu_expert_layers"] = hw.moe_gpu_expert_layers;
        j["moe_cpu_override"] = hw.use_moe_cpu_override;
        j["offload_detail"] = hw.offload_detail;
        j["warning"] = hw.warning;
        j["summary"] = hw.summary;
#ifdef PCORE_ENABLE_MTMD
        j["mtmd_enabled"] = true;
#else
        j["mtmd_enabled"] = false;
#endif
        j["has_vision"] = engine.has_vision();
        j["active_mmproj_name"] = engine.mmproj_name();

        std::string active_preset_id;
        {
            std::lock_guard<std::mutex> lock(dl.mu);
            active_preset_id = dl.active_preset_id;
            const double total_dl_mb = bytes_to_mb(dl.total_downloaded_bytes);
            const double total_mb = bytes_to_mb(dl.total_bytes);
            const double file_dl_mb = bytes_to_mb(dl.file_downloaded_bytes);
            const double file_total_mb = bytes_to_mb(dl.file_total_bytes);
            double pct = (dl.total_bytes > 0)
                ? (std::min)(100.0, 100.0 * static_cast<double>(dl.total_downloaded_bytes) / static_cast<double>(dl.total_bytes))
                : 0.0;
            if (dl.phase == "loading" || dl.phase == "ready") pct = 100.0;

            j["active_model"] = dl.active_model;
            j["active_preset_id"] = dl.active_preset_id;
            j["active_model_file"] = dl.active_model_file;
            j["status"] = dl.status;
            j["download"] = {
                {"busy", dl.busy},
                {"phase", dl.phase},
                {"preset_id", dl.preset_id},
                {"preset_name", dl.preset_name},
                {"current_file", dl.current_file},
                {"file_index", dl.file_index},
                {"file_count", dl.file_count},
                {"file_downloaded_mb", file_dl_mb},
                {"file_total_mb", file_total_mb},
                {"total_downloaded_mb", total_dl_mb},
                {"total_mb", total_mb},
                {"percent", pct},
                {"speed_mbps", dl.speed_mbps},
                {"message", dl.message}
            };
        }

        bool active_supports_vision = false;
        bool active_mmproj_downloaded = false;
        if (!active_preset_id.empty()) {
            if (const ModelPreset* ap = find_preset_by_id(active_preset_id)) {
                active_supports_vision = !ap->mmproj_file.empty();
                active_mmproj_downloaded = active_supports_vision && is_file_complete(ap->mmproj_file);
            }
        }
        j["active_supports_vision"] = active_supports_vision;
        j["active_mmproj_downloaded"] = active_mmproj_downloaded;

        nlohmann::json presets_arr = nlohmann::json::array();
        for (const auto& p : get_presets()) {
            const bool has_draft = !p.draft_file.empty();
            const bool main_ok = is_file_complete(p.main_file);
            const bool draft_ok = !has_draft || is_file_complete(p.draft_file);
            const bool all_ok = main_ok && draft_ok;
            const bool supports_vision = !p.mmproj_file.empty();
            const bool mmproj_ok = supports_vision && is_file_complete(p.mmproj_file);
            uint64_t on_disk = main_ok ? p.main_bytes : file_size_or_zero(p.main_file + ".part");
            if (has_draft) {
                on_disk += draft_ok ? p.draft_bytes : file_size_or_zero(p.draft_file + ".part");
            }
            presets_arr.push_back({
                {"id", p.id},
                {"name", p.name},
                {"family", p.family},
                {"category", p.category},
                {"ram_gb", p.ram_gb},
                {"quant", p.quant},
                {"draft_label", p.draft_label},
                {"main_mb", bytes_to_mb(p.main_bytes)},
                {"draft_mb", bytes_to_mb(p.draft_bytes)},
                {"total_mb", bytes_to_mb(p.main_bytes + p.draft_bytes)},
                {"downloaded", all_ok},
                {"is_latest", p.is_latest},
                {"partial_mb", bytes_to_mb(on_disk)},
                {"supports_vision", supports_vision},
                {"mmproj_downloaded", mmproj_ok},
                {"mmproj_mb", bytes_to_mb(p.mmproj_bytes)}
            });
        }
        j["presets"] = std::move(presets_arr);

        nlohmann::json locals_arr = nlohmann::json::array();
        for (const auto& l : scan_local_gguf_files()) {
            locals_arr.push_back({{"file", l.file}, {"mb", bytes_to_mb(l.bytes)}});
        }
        j["local_models"] = std::move(locals_arr);
        res.set_content(j.dump(), "application/json");
    });

    svr.Post("/api/reset", [&](const httplib::Request&, httplib::Response& res) {
        engine.reset_chat();
        res.set_content("{\"ok\":true}", "application/json");
    });

    svr.Post("/api/stop", [&](const httplib::Request&, httplib::Response& res) {
        engine.request_cancel();
        res.set_content("{\"ok\":true}", "application/json");
    });

    svr.Post("/api/cancel_download", [&](const httplib::Request&, httplib::Response& res) {
        dl.cancel_requested.store(true, std::memory_order_relaxed);
        res.set_content("{\"ok\":true,\"cancelling\":true}", "application/json");
    });

    svr.Get("/api/chats", [&](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::mutex> lock(chats_mu);
        std::ifstream in(chats_path, std::ios::binary);
        if (!in) {
            res.set_content("[]", "application/json; charset=utf-8");
            return;
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        const std::string data = ss.str();
        try {
            auto parsed = nlohmann::json::parse(data);
            if (!parsed.is_array()) {
                res.set_content("[]", "application/json; charset=utf-8");
                return;
            }
            res.set_content(data, "application/json; charset=utf-8");
        } catch (...) {
            res.set_content("[]", "application/json; charset=utf-8");
        }
    });

    svr.Post("/api/chats", [&](const httplib::Request& req, httplib::Response& res) {
        constexpr size_t kMaxChatsBytes = 16ULL * 1024ULL * 1024ULL;
        if (req.body.size() > kMaxChatsBytes) {
            res.status = 413;
            res.set_content("{\"ok\":false,\"message\":\"Chat history too large.\"}", "application/json");
            return;
        }
        try {
            auto parsed = nlohmann::json::parse(req.body);
            if (!parsed.is_array()) {
                res.status = 400;
                res.set_content("{\"ok\":false,\"message\":\"Expected JSON array.\"}", "application/json");
                return;
            }
        } catch (...) {
            res.status = 400;
            res.set_content("{\"ok\":false,\"message\":\"Invalid JSON payload.\"}", "application/json");
            return;
        }
        std::lock_guard<std::mutex> lock(chats_mu);
        const std::string tmp_path = chats_path + ".tmp";
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            if (!out) {
                res.status = 500;
                res.set_content("{\"ok\":false,\"message\":\"Failed to write chat history.\"}", "application/json");
                return;
            }
            out.write(req.body.data(), static_cast<std::streamsize>(req.body.size()));
            if (!out.good()) {
                res.status = 500;
                res.set_content("{\"ok\":false,\"message\":\"Failed to flush chat history.\"}", "application/json");
                return;
            }
        }
        std::error_code ec;
        std::filesystem::rename(tmp_path, chats_path, ec);
        if (ec) {
            std::filesystem::remove(chats_path, ec);
            ec.clear();
            std::filesystem::rename(tmp_path, chats_path, ec);
        }
        res.set_content("{\"ok\":true}", "application/json");
    });

    svr.Post("/api/set_mode", [&](const httplib::Request& req, httplib::Response& res) {
        const std::string mode_str = req.get_param_value("mode");
        ComputeMode m = ComputeMode::HYBRID_AUTO;
        if (!parse_compute_mode(mode_str, m)) {
            res.status = 400;
            res.set_content("{\"ok\":false,\"message\":\"mode must be hybrid, gpu or cpu\"}", "application/json");
            return;
        }

        std::lock_guard<std::mutex> wlock(worker_mu);
        {
            std::lock_guard<std::mutex> lock(dl.mu);
            if (dl.busy) {
                res.status = 409;
                res.set_content("{\"ok\":false,\"message\":\"A download or model load is already in progress.\"}", "application/json");
                return;
            }
        }

        auto nhw = make_mode_hw(m);
        if (m != ComputeMode::CPU_ONLY && !nhw.gpu_available) {
            res.set_content("{\"ok\":false,\"message\":\"No GPU available (CPU-only build or no GPU detected).\"}", "application/json");
            return;
        }

        if (!engine.is_loaded()) {
            engine.set_hardware(nhw);
            const std::string msg = std::string("Compute mode set to ") + compute_mode_label(m) + " (applies on next model load).";
            res.set_content(nlohmann::json({{"ok", true}, {"reloaded", false}, {"message", msg}}).dump(), "application/json");
            return;
        }

        {
            std::lock_guard<std::mutex> lock(dl.mu);
            dl.busy = true;
            dl.phase = "loading";
            dl.speed_mbps = 0.0;
            dl.message = std::string("Switching to ") + compute_mode_label(m) + " - reloading model...";
            dl.status = dl.message;
        }
        if (worker.joinable()) worker.join();
        worker = std::thread([&engine, &dl, nhw, m]() {
            const bool ok = engine.reload(nhw);
            std::lock_guard<std::mutex> lock(dl.mu);
            dl.busy = false;
            if (ok) {
                dl.phase = "ready";
                dl.message = std::string("Active mode: ") + compute_mode_label(m);
                dl.status = "Active: " + dl.active_model;
            } else {
                dl.phase = "error";
                const std::string err = engine.last_error();
                dl.message = err.empty() ? "Failed to reload model in requested mode." : err;
                dl.status = dl.message;
            }
        });
        res.set_content("{\"ok\":true,\"started\":true,\"message\":\"Reloading model in new compute mode...\"}", "application/json");
    });

    svr.Post("/api/apply_load_settings", [&](const httplib::Request& req, httplib::Response& res) {
        const int ctx_ov = parse_ctx_param(req.get_param_value("ctx"));
        bool kv_q4 = false;
        bool allow_auto_kv = true;
        parse_kv_mode(req.get_param_value("kv_mode"), req.get_param_value("kv_q4"),
                      req.has_param("kv_q4"), kv_q4, allow_auto_kv);
        if (!engine.is_loaded()) {
            res.set_content(nlohmann::json({{"ok", true}, {"reloaded", false}, {"message", "Settings saved for next model load."}}).dump(),
                            "application/json");
            return;
        }
        std::lock_guard<std::mutex> wlock(worker_mu);
        {
            std::lock_guard<std::mutex> lock(dl.mu);
            if (dl.busy) {
                res.status = 409;
                res.set_content("{\"ok\":false,\"message\":\"A download or model load is already in progress.\"}", "application/json");
                return;
            }
            dl.busy = true;
            dl.phase = "loading";
            dl.speed_mbps = 0.0;
            dl.message = "Reloading model with new context/KV settings...";
            dl.status = dl.message;
        }
        if (worker.joinable()) worker.join();
        const HardwareProfile hw = make_mode_hw(engine.hardware().requested_mode);
        worker = std::thread([&engine, &dl, hw, ctx_ov, kv_q4, allow_auto_kv]() {
            const bool ok = engine.reload_with_options(hw, ctx_ov, kv_q4, "", allow_auto_kv);
            std::lock_guard<std::mutex> lock(dl.mu);
            dl.busy = false;
            if (ok) {
                const bool active_q4 = engine.is_kv_q4();
                const bool auto_q4 = engine.hardware().auto_kv_q4;
                const char* kv_lbl = active_q4 ? (auto_q4 ? ", KV Q4 (auto)" : ", KV Q4") : ", KV Q8";
                dl.phase = "ready";
                dl.message = "Model reloaded (ctx=" + std::to_string(engine.n_ctx()) + kv_lbl + ").";
                dl.status = "Active: " + dl.active_model;
            } else {
                dl.phase = "error";
                const std::string err = engine.last_error();
                dl.message = err.empty() ? "Failed to reload model with new settings." : err;
                dl.status = dl.message;
            }
        });
        res.set_content("{\"ok\":true,\"started\":true,\"message\":\"Reloading model...\"}", "application/json");
    });

    svr.Post("/api/enable_vision", [&](const httplib::Request&, httplib::Response& res) {
#ifndef PCORE_ENABLE_MTMD
        res.status = 400;
        res.set_content("{\"ok\":false,\"message\":\"This build does not include Vision (mtmd) support.\"}", "application/json");
        return;
#else
        std::string active_id;
        {
            std::lock_guard<std::mutex> lock(dl.mu);
            active_id = dl.active_preset_id;
        }
        if (!engine.is_loaded() || active_id.empty()) {
            res.status = 400;
            res.set_content("{\"ok\":false,\"message\":\"Load a vision-capable model preset first.\"}", "application/json");
            return;
        }
        const ModelPreset* selected = find_preset_by_id(active_id);
        if (!selected || selected->mmproj_file.empty()) {
            res.status = 400;
            res.set_content("{\"ok\":false,\"message\":\"Active model does not have a Vision projector preset.\"}", "application/json");
            return;
        }

        std::lock_guard<std::mutex> wlock(worker_mu);
        {
            std::lock_guard<std::mutex> lock(dl.mu);
            if (dl.busy) {
                res.status = 409;
                res.set_content("{\"ok\":false,\"message\":\"A download or model load is already in progress.\"}", "application/json");
                return;
            }
            dl.cancel_requested.store(false, std::memory_order_relaxed);
            dl.busy = true;
            dl.phase = is_file_complete(selected->mmproj_file) ? "loading" : "downloading";
            dl.preset_id = selected->id;
            dl.preset_name = selected->name + " (Vision)";
            dl.current_file = std::filesystem::path(selected->mmproj_file).filename().string();
            dl.file_index = 1;
            dl.file_count = 1;
            dl.file_downloaded_bytes = 0;
            dl.file_total_bytes = selected->mmproj_bytes;
            dl.total_downloaded_bytes = 0;
            dl.total_bytes = selected->mmproj_bytes;
            dl.speed_mbps = 0.0;
            dl.message = "Enabling Vision for " + selected->name + "...";
            dl.status = dl.message;
        }
        if (worker.joinable()) worker.join();
        const ModelPreset preset = *selected;
        const HardwareProfile hw = make_mode_hw(engine.hardware().requested_mode);
        worker = std::thread([&engine, &dl, preset, hw]() {
            const bool ok_dl = download_file_with_progress(
                preset.mmproj_url, preset.mmproj_file, preset.mmproj_bytes,
                1, 1, 0ULL, preset.mmproj_bytes, dl);
            if (!ok_dl) {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.busy = false;
                dl.speed_mbps = 0.0;
                if (dl.cancel_requested.load(std::memory_order_relaxed)) {
                    dl.phase = "cancelled";
                    dl.message = "Vision download cancelled (partial file kept for Resume).";
                } else {
                    dl.phase = "error";
                    dl.message = "Vision projector download failed. Click + Vision to retry.";
                }
                dl.status = dl.message;
                return;
            }
            {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.phase = "loading";
                dl.speed_mbps = 0.0;
                dl.total_downloaded_bytes = dl.total_bytes;
                dl.message = "Loading Vision projector for " + preset.name + "...";
                dl.status = dl.message;
            }
            const bool ok = engine.reload_with_options(
                hw, -1, engine.is_kv_q4() && !engine.hardware().auto_kv_q4,
                preset.mmproj_file, engine.hardware().auto_kv_q4);
            std::lock_guard<std::mutex> lock(dl.mu);
            dl.busy = false;
            if (ok && engine.has_vision()) {
                dl.phase = "ready";
                dl.message = "Vision enabled for " + preset.name + "!";
                dl.status = "Active: " + preset.name + " (Vision)";
            } else {
                dl.phase = "error";
                const std::string err = engine.last_error();
                dl.message = err.empty() ? "Model reloaded, but Vision projector failed to initialize." : err;
                dl.status = dl.message;
            }
        });
        res.set_content("{\"ok\":true,\"started\":true,\"message\":\"Downloading & enabling Vision...\"}", "application/json");
#endif
    });

    svr.Post("/api/load_preset", [&](const httplib::Request& req, httplib::Response& res) {
        const std::string id = req.get_param_value("id");
        const ModelPreset* selected = find_preset_by_id(id);
        if (!selected) {
            res.set_content("{\"ok\":false,\"message\":\"Unknown model preset.\"}", "application/json");
            return;
        }
        const bool with_vision = (req.get_param_value("with_vision") == "1") && !selected->mmproj_file.empty();
        const bool want_mmproj = with_vision || (!selected->mmproj_file.empty() && is_file_complete(selected->mmproj_file));
        const int ctx_ov = parse_ctx_param(req.get_param_value("ctx"));
        bool kv_q4 = false;
        bool allow_auto_kv = true;
        parse_kv_mode(req.get_param_value("kv_mode"), req.get_param_value("kv_q4"),
                      req.has_param("kv_q4"), kv_q4, allow_auto_kv);

        std::lock_guard<std::mutex> wlock(worker_mu);
        {
            std::lock_guard<std::mutex> lock(dl.mu);
            if (dl.busy) {
                res.status = 409;
                res.set_content("{\"ok\":false,\"message\":\"A download or model load is already in progress.\"}", "application/json");
                return;
            }
            const bool has_draft = !selected->draft_file.empty();
            const int file_count = 1 + (has_draft ? 1 : 0) + (with_vision ? 1 : 0);
            const uint64_t total_b = selected->main_bytes + (has_draft ? selected->draft_bytes : 0ULL) +
                                     (with_vision ? selected->mmproj_bytes : 0ULL);
            dl.cancel_requested.store(false, std::memory_order_relaxed);
            dl.busy = true;
            dl.phase = "downloading";
            dl.preset_id = selected->id;
            dl.preset_name = selected->name;
            dl.current_file = std::filesystem::path(selected->main_file).filename().string();
            dl.file_index = 1;
            dl.file_count = file_count;
            dl.file_downloaded_bytes = 0;
            dl.file_total_bytes = selected->main_bytes;
            dl.total_downloaded_bytes = 0;
            dl.total_bytes = total_b;
            dl.speed_mbps = 0.0;
            dl.message = "Starting download for " + selected->name + "...";
            dl.status = dl.message;
        }

        if (worker.joinable()) worker.join();
        const std::string mode_param = req.get_param_value("mode");
        ComputeMode req_mode = ComputeMode::HYBRID_AUTO;
        if (!mode_param.empty() && parse_compute_mode(mode_param, req_mode)) {
            auto nhw = make_mode_hw(req_mode);
            if (req_mode != ComputeMode::CPU_ONLY && !nhw.gpu_available) {
                nhw = make_mode_hw(ComputeMode::CPU_ONLY);
            }
            engine.set_hardware(nhw);
        }
        const ModelPreset preset = *selected;
        worker = std::thread([&engine, &dl, preset, kv_q4, allow_auto_kv, ctx_ov, with_vision, want_mmproj]() {
            const bool has_draft = !preset.draft_file.empty();
            const int file_count = 1 + (has_draft ? 1 : 0) + (with_vision ? 1 : 0);
            const uint64_t grand_total = preset.main_bytes + (has_draft ? preset.draft_bytes : 0ULL) +
                                         (with_vision ? preset.mmproj_bytes : 0ULL);

            bool ok = download_file_with_progress(
                preset.main_url, preset.main_file, preset.main_bytes,
                1, file_count, 0ULL, grand_total, dl);
            uint64_t done_bytes = (std::max)(preset.main_bytes, file_size_or_zero(preset.main_file));
            int next_idx = 2;

            if (ok && has_draft) {
                ok = download_file_with_progress(
                    preset.draft_url, preset.draft_file, preset.draft_bytes,
                    next_idx++, file_count, done_bytes, (std::max)(grand_total, done_bytes + preset.draft_bytes), dl);
                done_bytes += (std::max)(preset.draft_bytes, file_size_or_zero(preset.draft_file));
            }
            if (ok && with_vision) {
                ok = download_file_with_progress(
                    preset.mmproj_url, preset.mmproj_file, preset.mmproj_bytes,
                    next_idx++, file_count, done_bytes, (std::max)(grand_total, done_bytes + preset.mmproj_bytes), dl);
            }

            if (!ok) {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.busy = false;
                dl.speed_mbps = 0.0;
                if (dl.cancel_requested.load(std::memory_order_relaxed)) {
                    dl.phase = "cancelled";
                    dl.message = "Download cancelled (partial file kept for Resume).";
                } else {
                    dl.phase = "error";
                    dl.message = "Download failed (check internet connection / curl). Click Resume to retry.";
                }
                dl.status = dl.message;
                return;
            }

            {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.phase = "loading";
                dl.speed_mbps = 0.0;
                dl.total_downloaded_bytes = dl.total_bytes;
                dl.message = "Loading " + preset.name + " into memory...";
                dl.status = dl.message;
            }

            const std::string mmproj_to_load = (want_mmproj && is_file_complete(preset.mmproj_file)) ? preset.mmproj_file : "";
            if (engine.load(preset.main_file, preset.draft_file, engine.hardware(), ctx_ov, true,
                            kv_q4, true, mmproj_to_load, allow_auto_kv)) {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.busy = false;
                dl.phase = "ready";
                dl.active_model = preset.name;
                dl.active_preset_id = preset.id;
                dl.active_model_file = std::filesystem::path(preset.main_file).filename().string();
                dl.message = engine.has_vision() ? "Model + Vision loaded and ready!" : "Model loaded and ready!";
                dl.status = "Active: " + preset.name + (engine.has_vision() ? " (Vision)" : "");
            } else {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.busy = false;
                dl.phase = "error";
                dl.active_model.clear();
                dl.active_preset_id.clear();
                dl.active_model_file.clear();
                const std::string err = engine.last_error();
                dl.message = err.empty() ? "Failed to load model into memory (check available RAM/VRAM)." : err;
                dl.status = dl.message;
            }
        });

        res.set_content("{\"ok\":true,\"started\":true,\"message\":\"Download started...\"}", "application/json");
    });

    svr.Post("/api/download_url", [&](const httplib::Request& req, httplib::Response& res) {
        std::string raw_url = req.get_param_value("url");
        std::string mode_param = req.get_param_value("mode");
        std::string kv_mode_param = req.get_param_value("kv_mode");
        std::string kv_q4_param = req.get_param_value("kv_q4");
        bool has_kv_q4 = req.has_param("kv_q4");
        int ctx_ov = parse_ctx_param(req.get_param_value("ctx"));
        if (raw_url.empty() && !req.body.empty()) {
            try {
                auto j = nlohmann::json::parse(req.body);
                if (j.contains("url") && j["url"].is_string()) raw_url = j["url"].get<std::string>();
                if (j.contains("mode") && j["mode"].is_string()) mode_param = j["mode"].get<std::string>();
                if (j.contains("kv_mode") && j["kv_mode"].is_string()) kv_mode_param = j["kv_mode"].get<std::string>();
                if (j.contains("ctx") && j["ctx"].is_number_integer()) {
                    ctx_ov = std::clamp(j["ctx"].get<int>(), 0, 131072);
                }
                if (j.contains("kv_q4") && j["kv_q4"].is_boolean()) {
                    has_kv_q4 = true;
                    kv_q4_param = j["kv_q4"].get<bool>() ? "1" : "0";
                }
            } catch (...) {}
        }
        bool kv_q4 = false;
        bool allow_auto_kv = true;
        parse_kv_mode(kv_mode_param, kv_q4_param, has_kv_q4, kv_q4, allow_auto_kv);

        std::string norm_url;
        std::string fname;
        std::string err;
        if (!normalize_gguf_url(raw_url, norm_url, fname, err)) {
            res.status = 400;
            res.set_content(nlohmann::json({{"ok", false}, {"message", err}}).dump(), "application/json");
            return;
        }
        const std::string dest = (std::filesystem::path("models") / fname).string();

        std::lock_guard<std::mutex> wlock(worker_mu);
        {
            std::lock_guard<std::mutex> lock(dl.mu);
            if (dl.busy) {
                res.status = 409;
                res.set_content("{\"ok\":false,\"message\":\"A download or model load is already in progress.\"}", "application/json");
                return;
            }
            dl.cancel_requested.store(false, std::memory_order_relaxed);
            dl.busy = true;
            dl.phase = "downloading";
            dl.preset_id.clear();
            dl.preset_name = fname;
            dl.current_file = fname;
            dl.file_index = 1;
            dl.file_count = 1;
            dl.file_downloaded_bytes = 0;
            dl.file_total_bytes = 0;
            dl.total_downloaded_bytes = 0;
            dl.total_bytes = 0;
            dl.speed_mbps = 0.0;
            dl.message = "Starting download for " + fname + "...";
            dl.status = dl.message;
        }
        if (worker.joinable()) worker.join();
        ComputeMode req_mode = ComputeMode::HYBRID_AUTO;
        if (!mode_param.empty() && parse_compute_mode(mode_param, req_mode)) {
            auto nhw = make_mode_hw(req_mode);
            if (req_mode != ComputeMode::CPU_ONLY && !nhw.gpu_available) {
                nhw = make_mode_hw(ComputeMode::CPU_ONLY);
            }
            engine.set_hardware(nhw);
        }
        worker = std::thread([&engine, &dl, norm_url, dest, fname, ctx_ov, kv_q4, allow_auto_kv]() {
            const bool ok = download_file_with_progress(norm_url, dest, 0ULL, 1, 1, 0ULL, 0ULL, dl);
            if (!ok) {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.busy = false;
                dl.speed_mbps = 0.0;
                if (dl.cancel_requested.load(std::memory_order_relaxed)) {
                    dl.phase = "cancelled";
                    dl.message = "Download cancelled (partial file kept for Resume).";
                } else {
                    dl.phase = "error";
                    dl.message = "Custom URL download failed. Verify the link is a public GGUF file.";
                }
                dl.status = dl.message;
                return;
            }
            {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.phase = "loading";
                dl.speed_mbps = 0.0;
                dl.message = "Loading " + fname + " into memory...";
                dl.status = dl.message;
            }
            if (engine.load(dest, "", engine.hardware(), ctx_ov, true, kv_q4, true, "", allow_auto_kv)) {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.busy = false;
                dl.phase = "ready";
                dl.active_model = fname;
                dl.active_preset_id.clear();
                dl.active_model_file = fname;
                dl.message = "Model loaded and ready!";
                dl.status = "Active: " + fname;
            } else {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.busy = false;
                dl.phase = "error";
                dl.active_model.clear();
                dl.active_preset_id.clear();
                dl.active_model_file.clear();
                const std::string lerr = engine.last_error();
                dl.message = lerr.empty() ? "Failed to load downloaded GGUF file." : lerr;
                dl.status = dl.message;
            }
        });
        res.set_content(nlohmann::json({{"ok", true}, {"started", true}, {"file", fname}, {"message", "Custom download started..."}}).dump(),
                        "application/json");
    });

    svr.Post("/api/load_local", [&](const httplib::Request& req, httplib::Response& res) {
        const std::string file = req.get_param_value("file");
        bool kv_q4 = false;
        bool allow_auto_kv = true;
        parse_kv_mode(req.get_param_value("kv_mode"), req.get_param_value("kv_q4"),
                      req.has_param("kv_q4"), kv_q4, allow_auto_kv);
        const int ctx_ov = parse_ctx_param(req.get_param_value("ctx"));
        if (!is_safe_gguf_filename(file)) {
            res.set_content("{\"ok\":false,\"message\":\"Invalid GGUF filename.\"}", "application/json");
            return;
        }
        const std::string full_path = (std::filesystem::path("models") / file).string();
        if (!is_file_complete(full_path)) {
            res.set_content("{\"ok\":false,\"message\":\"Local model file not found.\"}", "application/json");
            return;
        }

        std::lock_guard<std::mutex> wlock(worker_mu);
        {
            std::lock_guard<std::mutex> lock(dl.mu);
            if (dl.busy) {
                res.status = 409;
                res.set_content("{\"ok\":false,\"message\":\"A download or model load is already in progress.\"}", "application/json");
                return;
            }
            dl.busy = true;
            dl.phase = "loading";
            dl.preset_id = "";
            dl.preset_name = file;
            dl.current_file = file;
            dl.file_index = 1;
            dl.file_count = 1;
            dl.file_downloaded_bytes = file_size_or_zero(full_path);
            dl.file_total_bytes = dl.file_downloaded_bytes;
            dl.total_downloaded_bytes = dl.file_downloaded_bytes;
            dl.total_bytes = dl.file_downloaded_bytes;
            dl.speed_mbps = 0.0;
            dl.message = "Loading " + file + " into memory...";
            dl.status = dl.message;
        }

        if (worker.joinable()) worker.join();
        const std::string mode_param = req.get_param_value("mode");
        ComputeMode req_mode = ComputeMode::HYBRID_AUTO;
        if (!mode_param.empty() && parse_compute_mode(mode_param, req_mode)) {
            auto nhw = make_mode_hw(req_mode);
            if (req_mode != ComputeMode::CPU_ONLY && !nhw.gpu_available) {
                nhw = make_mode_hw(ComputeMode::CPU_ONLY);
            }
            engine.set_hardware(nhw);
        }
        worker = std::thread([&engine, &dl, full_path, file, kv_q4, allow_auto_kv, ctx_ov]() {
            if (engine.load(full_path, "", engine.hardware(), ctx_ov, true, kv_q4, true, "", allow_auto_kv)) {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.busy = false;
                dl.phase = "ready";
                dl.active_model = file;
                dl.active_preset_id.clear();
                dl.active_model_file = file;
                dl.message = "Model loaded and ready!";
                dl.status = "Active: " + file;
            } else {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.busy = false;
                dl.phase = "error";
                dl.active_model.clear();
                dl.active_preset_id.clear();
                dl.active_model_file.clear();
                const std::string err = engine.last_error();
                dl.message = err.empty() ? "Failed to load local model into memory." : err;
                dl.status = dl.message;
            }
        });

        res.set_content("{\"ok\":true,\"started\":true,\"message\":\"Loading local model...\"}", "application/json");
    });

    svr.Post("/api/delete_model", [&](const httplib::Request& req, httplib::Response& res) {
        namespace fs = std::filesystem;
        std::lock_guard<std::mutex> wlock(worker_mu);
        {
            std::lock_guard<std::mutex> lock(dl.mu);
            if (dl.busy) {
                res.status = 409;
                res.set_content("{\"ok\":false,\"message\":\"Cannot delete while downloading or loading.\"}", "application/json");
                return;
            }
        }

        const std::string id = req.get_param_value("id");
        const std::string file = req.get_param_value("file");
        std::error_code ec;

        auto remove_with_part = [&](const std::string& p) {
            if (fs::exists(p, ec)) fs::remove(p, ec);
            if (fs::exists(p + ".part", ec)) fs::remove(p + ".part", ec);
        };

        if (!id.empty()) {
            const ModelPreset* selected = find_preset_by_id(id);
            if (!selected) {
                res.set_content("{\"ok\":false,\"message\":\"Unknown model preset.\"}", "application/json");
                return;
            }
            const std::string loaded_name = fs::path(engine.model_name()).filename().string();
            const std::string main_name = fs::path(selected->main_file).filename().string();
            if (!loaded_name.empty() && loaded_name == main_name) {
                engine.unload();
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.active_model.clear();
                dl.active_preset_id.clear();
                dl.active_model_file.clear();
                dl.phase = "idle";
                dl.status = "Model deleted. Select a model preset.";
            }
            remove_with_part(selected->main_file);
            if (!selected->mmproj_file.empty()) {
                remove_with_part(selected->mmproj_file);
            }
            if (!selected->draft_file.empty()) {
                bool shared = false;
                for (const auto& other : get_presets()) {
                    if (other.id == selected->id) continue;
                    if (other.draft_file == selected->draft_file && is_file_complete(other.main_file)) {
                        shared = true;
                        break;
                    }
                }
                if (!shared) remove_with_part(selected->draft_file);
            }
            res.set_content(nlohmann::json({{"ok", true}, {"message", "Deleted " + selected->name + "."}}).dump(), "application/json");
            return;
        }

        if (!file.empty()) {
            if (!is_safe_gguf_filename(file)) {
                res.set_content("{\"ok\":false,\"message\":\"Invalid GGUF filename.\"}", "application/json");
                return;
            }
            const std::string full_path = (fs::path("models") / file).string();
            if (!fs::exists(full_path, ec) && !fs::exists(full_path + ".part", ec)) {
                res.set_content("{\"ok\":false,\"message\":\"File not found.\"}", "application/json");
                return;
            }
            const std::string loaded_name = fs::path(engine.model_name()).filename().string();
            if (!loaded_name.empty() && loaded_name == file) {
                engine.unload();
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.active_model.clear();
                dl.active_preset_id.clear();
                dl.active_model_file.clear();
                dl.phase = "idle";
                dl.status = "Model deleted. Select a model preset.";
            }
            remove_with_part(full_path);
            res.set_content(nlohmann::json({{"ok", true}, {"message", "Deleted " + file + "."}}).dump(), "application/json");
            return;
        }

        res.set_content("{\"ok\":false,\"message\":\"Missing id or file parameter.\"}", "application/json");
    });

    auto set_cors = [](httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
    };

    svr.Options("/v1/models", [set_cors](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        res.status = 204;
    });

    svr.Options("/v1/chat/completions", [set_cors](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        res.status = 204;
    });

    svr.Get("/v1/models", [set_cors](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        res.set_content("{\"object\":\"list\",\"data\":[{\"id\":\"local\",\"object\":\"model\"}]}", "application/json");
    });

    svr.Post("/v1/chat/completions", [&, set_cors](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        {
            std::lock_guard<std::mutex> lock(dl.mu);
            if (dl.busy) {
                res.status = 409;
                res.set_content("{\"error\":\"Model is currently loading/switching. Please wait a moment.\"}", "application/json");
                return;
            }
        }
        if (!engine.is_loaded()) {
            res.status = 503;
            res.set_content("{\"error\":\"No model loaded. Please select a model in the browser.\"}", "application/json");
            return;
        }

        nlohmann::json body_json;
        try {
            body_json = nlohmann::json::parse(req.body);
        } catch (...) {
            res.status = 400;
            res.set_content("{\"error\":\"Invalid JSON request body.\"}", "application/json");
            return;
        }

        std::vector<ChatMessage> messages;
        size_t total_images = 0;
        std::string parse_err;
        if (!extract_messages_json(body_json, messages, total_images, parse_err)) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", parse_err}}).dump(), "application/json");
            return;
        }
        if (total_images > 0 && !engine.has_vision()) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", "Images attached, but no Vision projector (mmproj) is loaded. Click '+ Vision' to enable it."}}).dump(),
                            "application/json");
            return;
        }

        GenerationConfig cfg;
        cfg.conf_threshold = conf_threshold;
        const double max_tok_d = (body_json.contains("max_tokens") && body_json["max_tokens"].is_number())
            ? body_json["max_tokens"].get<double>() : 1024.0;
        const double temp_d = (body_json.contains("temperature") && body_json["temperature"].is_number())
            ? body_json["temperature"].get<double>() : 0.0;
        const double top_p_d = (body_json.contains("top_p") && body_json["top_p"].is_number())
            ? body_json["top_p"].get<double>() : 0.90;
        cfg.max_tokens = std::clamp(static_cast<int>(max_tok_d), 1, 4096);
        cfg.temperature = std::clamp(static_cast<float>(temp_d), 0.0f, 2.0f);
        cfg.top_p = std::clamp(static_cast<float>(top_p_d), 0.05f, 1.0f);
        const bool stream = (body_json.contains("stream") && body_json["stream"].is_boolean())
            ? body_json["stream"].get<bool>() : true;
        const std::string dm = (body_json.contains("draft_mode") && body_json["draft_mode"].is_string())
            ? body_json["draft_mode"].get<std::string>() : "auto";
        if (dm == "ngram") cfg.draft_mode = DraftMode::NgramOnly;
        else if (dm == "neural") cfg.draft_mode = DraftMode::Neural;
        else if (dm == "off") cfg.draft_mode = DraftMode::Off;
        else cfg.draft_mode = DraftMode::Auto;

        QualityPreset quality = QualityPreset::Balanced;
        const std::string qstr = (body_json.contains("quality") && body_json["quality"].is_string())
            ? body_json["quality"].get<std::string>() : "balanced";
        parse_quality(qstr, quality);
        apply_quality(cfg, quality);

        const std::string cm_str = (body_json.contains("compute_mode") && body_json["compute_mode"].is_string())
            ? body_json["compute_mode"].get<std::string>() : "";
        ComputeMode req_cm = ComputeMode::HYBRID_AUTO;
        if (!cm_str.empty() && parse_compute_mode(cm_str, req_cm)) {
            const HardwareProfile cur_hw = engine.hardware();
            if (req_cm != cur_hw.requested_mode) {
                const auto nhw = make_mode_hw(req_cm);
                if (nhw.compute_mode != cur_hw.compute_mode &&
                    (req_cm == ComputeMode::CPU_ONLY || nhw.gpu_available)) {
                    std::lock_guard<std::mutex> wlock(worker_mu);
                    {
                        std::lock_guard<std::mutex> lock(dl.mu);
                        if (dl.busy) {
                            res.status = 409;
                            res.set_content("{\"error\":\"A download or model load is already in progress.\"}", "application/json");
                            return;
                        }
                    }
                    if (!engine.reload(nhw)) {
                        const std::string err = engine.last_error();
                        res.status = 500;
                        res.set_content(nlohmann::json({{"error", err.empty() ? "Failed to switch compute mode." : err}}).dump(), "application/json");
                        return;
                    }
                    std::lock_guard<std::mutex> lock(dl.mu);
                    dl.status = "Active: " + dl.active_model;
                }
            }
        }
        const std::string active_q = quality_name(quality);
        const std::string active_cm = compute_mode_name(engine.hardware().compute_mode);

        if (!stream) {
            std::string full_text;
            auto stats = engine.generate_chat(messages, cfg, [&](const std::string& piece) {
                full_text += piece;
            });
            nlohmann::json resp = {
                {"id", "chatcmpl-pcore"},
                {"object", "chat.completion"},
                {"model", "local"},
                {"choices", nlohmann::json::array({{
                    {"index", 0},
                    {"message", {{"role", "assistant"}, {"content", full_text}}},
                    {"finish_reason", "stop"}
                }})},
                {"usage", {
                    {"prompt_tokens", stats.prompt_tokens},
                    {"completion_tokens", stats.tokens_generated},
                    {"total_tokens", stats.prompt_tokens + stats.tokens_generated}
                }},
                {"pcore_stats", {
                    {"tokens", stats.tokens_generated},
                    {"tok_per_sec", stats.tok_per_sec},
                    {"ttft_ms", stats.ttft_ms},
                    {"ram_passes", stats.ram_passes},
                    {"draft_hits", stats.draft_hits},
                    {"draft_proposed", stats.draft_proposed},
                    {"auto_paused", stats.neural_auto_paused},
                    {"cancelled", stats.cancelled},
                    {"quality", active_q},
                    {"compute_mode", active_cm}
                }}
            };
            res.set_content(resp.dump(), "application/json");
            return;
        }

        res.set_chunked_content_provider("text/event-stream",
            [&engine, messages, cfg, active_q, active_cm](size_t, httplib::DataSink& sink) {
                auto stats = engine.generate_chat(messages, cfg, [&](const std::string& piece) {
                    if (!sink.is_writable()) {
                        engine.request_cancel();
                        return;
                    }
                    nlohmann::json chunk_j = {
                        {"choices", nlohmann::json::array({{{"delta", {{"content", piece}}}}})}
                    };
                    std::string chunk = "data: " + chunk_j.dump() + "\n\n";
                    if (!sink.write(chunk.data(), chunk.size())) {
                        engine.request_cancel();
                    }
                });
                if (sink.is_writable()) {
                    nlohmann::json stats_j = {
                        {"choices", nlohmann::json::array()},
                        {"pcore_stats", {
                            {"tokens", stats.tokens_generated},
                            {"tok_per_sec", stats.tok_per_sec},
                            {"ttft_ms", stats.ttft_ms},
                            {"ram_passes", stats.ram_passes},
                            {"draft_hits", stats.draft_hits},
                            {"draft_proposed", stats.draft_proposed},
                            {"auto_paused", stats.neural_auto_paused},
                            {"cancelled", stats.cancelled},
                            {"quality", active_q},
                            {"compute_mode", active_cm}
                        }}
                    };
                    const std::string s = "data: " + stats_j.dump() + "\n\n";
                    sink.write(s.data(), s.size());
                    const std::string done = "data: [DONE]\n\n";
                    sink.write(done.data(), done.size());
                }
                sink.done();
                return true;
            });
    });

    std::cout << "\n===========================================================\n";
    std::cout << "  pcore-infer v4.1.0 ready!\n";
    std::cout << "  Browser UI : http://localhost:" << port << "\n";
    std::cout << "  OpenAI API : http://localhost:" << port << "/v1\n";
    if (host != "127.0.0.1") {
        std::cout << "  Listening  : " << host << ":" << port << "\n";
    }
    std::cout << "===========================================================\n";
    svr.listen(host.c_str(), port);

    std::lock_guard<std::mutex> wlock(worker_mu);
    if (worker.joinable()) worker.join();
}

} // namespace pcore
