#pragma once
#include "engine_core.hpp"
#include <httplib.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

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
};

inline const std::vector<ModelPreset>& get_presets() {
    static const std::vector<ModelPreset> presets = {
        // --- Newest 2025-2026 models (requires llama.cpp v1.2.0+) ---
        {
            "gemma4-e2b", "Gemma 4 E2B IT", "Gemma 4", "Fast", 6, "Q4_K_M",
            "N-gram Draft",
            "models/gemma-4-E2B-it-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf",
            3106738272ULL, "", "", 0ULL, true
        },
        {
            "gemma4-e4b", "Gemma 4 E4B IT", "Gemma 4", "Fast", 8, "Q4_K_M",
            "N-gram Draft",
            "models/gemma-4-E4B-it-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf",
            4977171584ULL, "", "", 0ULL, true
        },
        {
            "gemma4-26b-a4b", "Gemma 4 26B-A4B IT (MoE, 4B active)", "Gemma 4", "MoE", 24, "UD-Q4_K_M",
            "N-gram Draft",
            "models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
            16947541728ULL, "", "", 0ULL, true
        },
        {
            "gemma4-31b", "Gemma 4 31B IT", "Gemma 4", "Large", 32, "Q4_K_M",
            "N-gram Draft",
            "models/gemma-4-31B-it-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/main/gemma-4-31B-it-Q4_K_M.gguf",
            18323733440ULL, "", "", 0ULL, true
        },
        {
            "lfm2.5-1.2b", "Liquid LFM2.5 1.2B Instruct", "LFM2.5", "Fast", 4, "Q4_K_M",
            "N-gram Draft",
            "models/LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/LFM2.5-1.2B-Instruct-GGUF/resolve/main/LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
            730895584ULL, "", "", 0ULL, true
        },
        {
            "qwen3.5-2b", "Qwen3.5 2B", "Qwen3.5", "Fast", 4, "Q4_K_M",
            "N-gram Draft",
            "models/Qwen3.5-2B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
            1280835840ULL, "", "", 0ULL, true
        },
        {
            "smollm3-3b", "SmolLM3 3B", "SmolLM3", "Fast", 6, "Q4_K_M",
            "N-gram Draft",
            "models/SmolLM3-3B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/SmolLM3-3B-GGUF/resolve/main/SmolLM3-3B-Q4_K_M.gguf",
            1915306528ULL, "", "", 0ULL, false
        },
        {
            "qwen3.5-4b", "Qwen3.5 4B", "Qwen3.5", "Fast", 8, "Q4_K_M",
            "+ Qwen3.5 0.8B Draft",
            "models/Qwen3.5-4B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf",
            2740937888ULL,
            "models/Qwen3.5-0.8B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
            532517120ULL, true
        },
        {
            "gemma3n-e4b", "Gemma 3n E4B IT", "Gemma 3n", "Fast", 8, "Q4_K_M",
            "N-gram Draft",
            "models/gemma-3n-E4B-it-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gemma-3n-E4B-it-GGUF/resolve/main/gemma-3n-E4B-it-Q4_K_M.gguf",
            4539054208ULL, "", "", 0ULL, false
        },
        {
            "qwen3.5-9b", "Qwen3.5 9B", "Qwen3.5", "Balanced", 12, "Q4_K_M",
            "+ Qwen3.5 0.8B Draft",
            "models/Qwen3.5-9B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf",
            5680522464ULL,
            "models/Qwen3.5-0.8B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
            532517120ULL, true
        },
        {
            "deepseek-r1-0528-8b", "DeepSeek-R1-0528 Qwen3 8B", "DeepSeek-R1", "Reasoning", 12, "Q4_K_M",
            "+ Qwen3 0.6B Draft",
            "models/DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF/resolve/main/DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf",
            5027785216ULL,
            "models/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            396705472ULL, false
        },
        {
            "gpt-oss-20b", "OpenAI gpt-oss 20B (MoE)", "OpenAI", "MoE", 16, "Q4_K_M",
            "N-gram Draft",
            "models/gpt-oss-20b-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-Q4_K_M.gguf",
            11624759488ULL, "", "", 0ULL, true
        },
        {
            "mistral-small-3.2-24b", "Mistral Small 3.2 24B Instruct", "Mistral", "Large", 24, "Q4_K_M",
            "N-gram Draft",
            "models/Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF/resolve/main/Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf",
            14333922848ULL, "", "", 0ULL, false
        },
        {
            "devstral-small-24b", "Devstral Small 24B (2507)", "Mistral", "Coding", 24, "Q4_K_M",
            "N-gram Draft",
            "models/Devstral-Small-2507-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Devstral-Small-2507-GGUF/resolve/main/Devstral-Small-2507-Q4_K_M.gguf",
            14333918432ULL, "", "", 0ULL, false
        },
        {
            "magistral-small-24b", "Magistral Small 24B", "Mistral", "Reasoning", 24, "Q4_K_M",
            "N-gram Draft",
            "models/Magistral-Small-2506-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Magistral-Small-2506-GGUF/resolve/main/Magistral-Small-2506-Q4_K_M.gguf",
            14333910560ULL, "", "", 0ULL, false
        },
        {
            "inkling-2-mini", "Inkling 2 Mini (MoE, 3.4B active)", "Thinking Machines", "MoE", 24, "UD-Q4_K_M",
            "N-gram Draft",
            "models/Inkling-2-Mini-UD-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q4_K_M.gguf",
            16610544608ULL, "", "", 0ULL, true
        },
        {
            "qwen3.5-27b", "Qwen3.5 27B", "Qwen3.5", "Large", 32, "Q4_K_M",
            "+ Qwen3.5 0.8B Draft",
            "models/Qwen3.5-27B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/resolve/main/Qwen3.5-27B-Q4_K_M.gguf",
            16740812704ULL,
            "models/Qwen3.5-0.8B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
            532517120ULL, true
        },
        {
            "qwen3.6-27b", "Qwen3.6 27B", "Qwen3.6", "Coding", 32, "Q4_K_M",
            "N-gram Draft",
            "models/Qwen3.6-27B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/resolve/main/Qwen3.6-27B-Q4_K_M.gguf",
            16817244384ULL, "", "", 0ULL, true
        },
        {
            "qwen3.8-27b", "Qwen3.8 27B", "Qwen3.8", "Reasoning", 32, "UD-Q4_K_M",
            "N-gram Draft",
            "models/Qwen3.8-27B-UD-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_M.gguf",
            16564259744ULL, "", "", 0ULL, true
        },
        {
            "glm-4.7-flash", "GLM-4.7 Flash (MoE 30B-A3B)", "GLM", "MoE", 32, "Q4_K_M",
            "N-gram Draft",
            "models/GLM-4.7-Flash-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/resolve/main/GLM-4.7-Flash-Q4_K_M.gguf",
            18312339808ULL, "", "", 0ULL, true
        },
        {
            "qwen3-coder-30b-a3b", "Qwen3-Coder 30B-A3B (MoE)", "Qwen3 Coder", "Coding", 32, "Q4_K_M",
            "+ Qwen3 0.6B Draft",
            "models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
            18556689568ULL,
            "models/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            396705472ULL, true
        },
        {
            "qwen3.5-35b-a3b", "Qwen3.5 35B-A3B (MoE, 3B active)", "Qwen3.5 MoE", "MoE", 32, "Q4_K_M",
            "+ Qwen3.5 0.8B Draft",
            "models/Qwen3.5-35B-A3B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/resolve/main/Qwen3.5-35B-A3B-Q4_K_M.gguf",
            22016023168ULL,
            "models/Qwen3.5-0.8B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
            532517120ULL, true
        },
        {
            "qwen3-coder-next", "Qwen3-Coder-Next (MoE 80B-A3B)", "Qwen3 Coder", "Coding", 64, "Q4_K_M",
            "N-gram Draft",
            "models/Qwen3-Coder-Next-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF/resolve/main/Qwen3-Coder-Next-Q4_K_M.gguf",
            48528320544ULL, "", "", 0ULL, true
        },
        // --- Classic verified models ---
        {
            "qwen2.5-1.5b", "Qwen2.5 1.5B Instruct", "Qwen2.5", "Fast", 4, "Q4_K_M",
            "N-gram Draft",
            "models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
            986048768ULL, "", "", 0ULL
        },
        {
            "qwen3-1.7b", "Qwen3 1.7B", "Qwen3", "Fast", 4, "Q4_K_M",
            "N-gram Draft",
            "models/Qwen3-1.7B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
            1107409472ULL, "", "", 0ULL
        },
        {
            "qwen2.5-3b", "Qwen2.5 3B Instruct", "Qwen2.5", "Fast", 8, "Q4_K_M",
            "+ Qwen2.5 0.5B Draft",
            "models/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
            1929903264ULL,
            "models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            397808192ULL
        },
        {
            "llama3.2-3b", "Llama 3.2 3B Instruct", "Llama 3.2", "Fast", 8, "Q4_K_M",
            "+ Llama 3.2 1B Draft",
            "models/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            2019377696ULL,
            "models/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            807694464ULL
        },
        {
            "qwen3-4b", "Qwen3 4B", "Qwen3", "Fast", 8, "Q4_K_M",
            "+ Qwen3 0.6B Draft",
            "models/Qwen3-4B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
            2497281312ULL,
            "models/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            396705472ULL
        },
        {
            "gemma3-4b", "Gemma 3 4B IT", "Gemma 3", "Fast", 8, "Q4_K_M",
            "+ Gemma 3 1B Draft",
            "models/google_gemma-3-4b-it-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/google_gemma-3-4b-it-GGUF/resolve/main/google_gemma-3-4b-it-Q4_K_M.gguf",
            2489758112ULL,
            "models/google_gemma-3-1b-it-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q4_K_M.gguf",
            806058496ULL
        },
        {
            "qwen2.5-7b", "Qwen2.5 7B Instruct", "Qwen2.5", "Balanced", 12, "Q4_K_M",
            "+ Qwen2.5 0.5B Draft",
            "models/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            4683074240ULL,
            "models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            397808192ULL
        },
        {
            "qwen2.5-coder-7b", "Qwen2.5 Coder 7B Instruct", "Qwen2.5 Coder", "Coding", 12, "Q4_K_M",
            "+ Coder 0.5B Draft",
            "models/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
            4683074336ULL,
            "models/Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
            397808288ULL
        },
        {
            "qwen3-8b", "Qwen3 8B", "Qwen3", "Balanced", 12, "Q4_K_M",
            "+ Qwen3 0.6B Draft",
            "models/Qwen3-8B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
            5027784512ULL,
            "models/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            396705472ULL
        },
        {
            "llama3.1-8b", "Llama 3.1 8B Instruct", "Llama 3.1", "Balanced", 12, "Q4_K_M",
            "+ Llama 3.2 1B Draft",
            "models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
            4920739232ULL,
            "models/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            807694464ULL
        },
        {
            "deepseek-r1-7b", "DeepSeek-R1 Distill Qwen 7B", "DeepSeek-R1", "Reasoning", 12, "Q4_K_M",
            "N-gram Draft",
            "models/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
            4683073504ULL, "", "", 0ULL
        },
        {
            "gemma3-12b", "Gemma 3 12B IT", "Gemma 3", "Balanced", 16, "Q4_K_M",
            "+ Gemma 3 1B Draft",
            "models/google_gemma-3-12b-it-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/google_gemma-3-12b-it-GGUF/resolve/main/google_gemma-3-12b-it-Q4_K_M.gguf",
            7300575264ULL,
            "models/google_gemma-3-1b-it-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q4_K_M.gguf",
            806058496ULL
        },
        {
            "mistral-nemo-12b", "Mistral Nemo 12B Instruct", "Mistral", "Balanced", 16, "Q4_K_M",
            "N-gram Draft",
            "models/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Mistral-Nemo-Instruct-2407-GGUF/resolve/main/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
            7477208192ULL, "", "", 0ULL
        },
        {
            "phi4-14b", "Phi-4 14B", "Phi-4", "Reasoning", 16, "Q4_K_M",
            "N-gram Draft",
            "models/phi-4-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/phi-4-GGUF/resolve/main/phi-4-Q4_K_M.gguf",
            9053114816ULL, "", "", 0ULL
        },
        {
            "qwen2.5-14b", "Qwen2.5 14B Instruct", "Qwen2.5", "Large", 24, "Q4_K_M",
            "+ Qwen2.5 0.5B Draft",
            "models/Qwen2.5-14B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf",
            8988110976ULL,
            "models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            397808192ULL
        },
        {
            "qwen2.5-coder-14b", "Qwen2.5 Coder 14B Instruct", "Qwen2.5 Coder", "Coding", 24, "Q4_K_M",
            "+ Coder 0.5B Draft",
            "models/Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf",
            8988111072ULL,
            "models/Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
            397808288ULL
        },
        {
            "qwen3-14b", "Qwen3 14B", "Qwen3", "Large", 24, "Q4_K_M",
            "+ Qwen3 0.6B Draft",
            "models/Qwen3-14B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf",
            9001753984ULL,
            "models/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            396705472ULL
        },
        {
            "deepseek-r1-14b", "DeepSeek-R1 Distill Qwen 14B", "DeepSeek-R1", "Reasoning", 24, "Q4_K_M",
            "N-gram Draft",
            "models/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
            8988110240ULL, "", "", 0ULL
        },
        {
            "gemma3-27b", "Gemma 3 27B IT", "Gemma 3", "Large", 32, "Q4_K_M",
            "+ Gemma 3 1B Draft",
            "models/google_gemma-3-27b-it-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/google_gemma-3-27b-it-GGUF/resolve/main/google_gemma-3-27b-it-Q4_K_M.gguf",
            16546404992ULL,
            "models/google_gemma-3-1b-it-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q4_K_M.gguf",
            806058496ULL
        },
        {
            "qwen3-30b-a3b", "Qwen3 30B-A3B (MoE, ~3B active)", "Qwen3 MoE", "MoE", 32, "Q4_K_M",
            "+ Qwen3 0.6B Draft",
            "models/Qwen3-30B-A3B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf",
            18556686912ULL,
            "models/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            396705472ULL
        },
        {
            "qwen2.5-32b", "Qwen2.5 32B Instruct", "Qwen2.5", "Large", 32, "Q4_K_M",
            "+ Qwen2.5 0.5B Draft",
            "models/Qwen2.5-32B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/resolve/main/Qwen2.5-32B-Instruct-Q4_K_M.gguf",
            19851336576ULL,
            "models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            397808192ULL
        },
        {
            "qwen2.5-coder-32b", "Qwen2.5 Coder 32B Instruct", "Qwen2.5 Coder", "Coding", 32, "Q4_K_M",
            "+ Coder 0.5B Draft",
            "models/Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-Coder-32B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
            19851336672ULL,
            "models/Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
            397808288ULL
        },
        {
            "qwen3-32b", "Qwen3 32B", "Qwen3", "Large", 32, "Q4_K_M",
            "+ Qwen3 0.6B Draft",
            "models/Qwen3-32B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-32B-GGUF/resolve/main/Qwen3-32B-Q4_K_M.gguf",
            19762150048ULL,
            "models/Qwen3-0.6B-Q4_K_M.gguf",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            396705472ULL
        },
        {
            "llama3.3-70b", "Llama 3.3 70B Instruct", "Llama 3.3", "Large", 64, "Q4_K_M",
            "+ Llama 3.2 1B Draft",
            "models/Llama-3.3-70B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Llama-3.3-70B-Instruct-GGUF/resolve/main/Llama-3.3-70B-Instruct-Q4_K_M.gguf",
            42520398816ULL,
            "models/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            807694464ULL
        }
    };
    return presets;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: if (c >= 0x20) out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

inline std::string parse_json_str(const std::string& body, size_t& pos) {
    pos = body.find('\"', pos);
    if (pos == std::string::npos) return "";
    ++pos;
    std::string res;
    while (pos < body.size()) {
        char c = body[pos++];
        if (c == '\\' && pos < body.size()) {
            char next = body[pos++];
            if (next == 'n') res.push_back('\n');
            else if (next == 't') res.push_back('\t');
            else res.push_back(next);
        } else if (c == '\"') {
            break;
        } else {
            res.push_back(c);
        }
    }
    return res;
}

inline std::vector<ChatMessage> extract_messages(const std::string& body) {
    std::vector<ChatMessage> msgs;
    size_t pos = 0;
    while (true) {
        size_t rpos = body.find("\"role\"", pos);
        if (rpos == std::string::npos) break;
        rpos = body.find(':', rpos);
        if (rpos == std::string::npos) break;
        std::string role = parse_json_str(body, rpos);

        size_t cpos = body.find("\"content\"", rpos);
        if (cpos == std::string::npos) break;
        cpos = body.find(':', cpos);
        if (cpos == std::string::npos) break;
        std::string content = parse_json_str(body, cpos);

        if (!role.empty()) msgs.push_back({role, content});
        pos = cpos;
    }
    return msgs;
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

inline size_t skip_json_ws(const std::string& s, size_t pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    return pos;
}

inline size_t find_top_level_json_value(const std::string& body, const std::string& key) {
    int depth = 0;
    size_t i = skip_json_ws(body, 0);
    if (i >= body.size() || body[i] != '{') return std::string::npos;
    ++i;
    depth = 1;
    while (i < body.size()) {
        char c = body[i];
        if (c == '\"') {
            if (depth == 1) {
                size_t kpos = i;
                std::string k = parse_json_str(body, kpos);
                size_t after_key = skip_json_ws(body, kpos);
                if (after_key < body.size() && body[after_key] == ':') {
                    if (k == key) return skip_json_ws(body, after_key + 1);
                    i = after_key + 1;
                    continue;
                }
                i = kpos;
                continue;
            }
            ++i;
            while (i < body.size()) {
                if (body[i] == '\\') { i += 2; continue; }
                if (body[i] == '\"') { ++i; break; }
                ++i;
            }
            continue;
        }
        if (c == '{' || c == '[') ++depth;
        else if (c == '}' || c == ']') {
            --depth;
            if (depth <= 0) break;
        }
        ++i;
    }
    return std::string::npos;
}

inline bool extract_json_bool(const std::string& body, const std::string& key, bool default_val) {
    size_t p = find_top_level_json_value(body, key);
    if (p == std::string::npos) return default_val;
    if (body.compare(p, 4, "true") == 0) return true;
    if (body.compare(p, 5, "false") == 0) return false;
    return default_val;
}

inline double extract_json_number(const std::string& body, const std::string& key, double default_val) {
    size_t p = find_top_level_json_value(body, key);
    if (p == std::string::npos) return default_val;
    char* end = nullptr;
    double val = std::strtod(body.c_str() + p, &end);
    if (end == body.c_str() + p || !std::isfinite(val)) return default_val;
    return val;
}

inline std::string extract_json_string(const std::string& body, const std::string& key, const std::string& default_val) {
    size_t p = find_top_level_json_value(body, key);
    if (p == std::string::npos || p >= body.size() || body[p] != '\"') return default_val;
    return parse_json_str(body, p);
}

inline bool is_safe_gguf_filename(const std::string& name) {
    if (name.empty() || name.size() > 240) return false;
    if (name.find("..") != std::string::npos) return false;
    for (unsigned char c : name) {
        if (c < 0x20 || c == '/' || c == '\\' || c == ':') return false;
    }
    if (name.size() < 6) return false;
    std::string ext = name.substr(name.size() - 5);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return ext == ".gguf";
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
    }
    std::error_code ec;
    if (!fs::exists("models", ec) || !fs::is_directory("models", ec)) return out;
    for (const auto& entry : fs::directory_iterator("models", ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        std::string fname = entry.path().filename().string();
        if (!is_safe_gguf_filename(fname)) continue;
        if (known.count(fname)) continue;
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
    std::string phase = "idle"; // idle | downloading | loading | ready | error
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
        state.total_downloaded_bytes = std::min(grand_total_bytes, bytes_before_this_file + effective);
        state.speed_mbps = 0.0;
        state.message = "Already downloaded: " + state.current_file;
        return true;
    }

    std::error_code ec;
    fs::create_directories(fs::path(dest).parent_path(), ec);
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

#if defined(_WIN32)
    std::string cmd = "curl.exe -L --fail -C - --silent --show-error -o \"" + part + "\" \"" + url + "\"";
#else
    std::string cmd = "curl -L --fail -C - --silent --show-error -o \"" + part + "\" \"" + url + "\"";
#endif

    std::atomic<bool> done{false};
    std::atomic<int> rc{-1};
    std::thread curl_thread([&]() {
        rc.store(std::system(cmd.c_str()), std::memory_order_release);
        done.store(true, std::memory_order_release);
    });

    using Clock = std::chrono::steady_clock;
    auto prev_time = Clock::now();
    uint64_t prev_bytes = file_size_or_zero(part);
    double smooth_speed = 0.0;

    while (!done.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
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
        uint64_t effective_total = std::max(grand_total_bytes, bytes_before_this_file + cur_bytes);
        state.total_bytes = effective_total;
        state.total_downloaded_bytes = bytes_before_this_file + cur_bytes;
        state.speed_mbps = smooth_speed;
    }

    curl_thread.join();
    uint64_t final_bytes = file_size_or_zero(part);
    if (rc.load(std::memory_order_acquire) != 0 || final_bytes <= 1024ULL * 1024ULL) {
        return false;
    }

    if (fs::exists(dest, ec)) fs::remove(dest, ec);
    fs::rename(part, dest, ec);
    if (ec) return false;

    uint64_t completed = file_size_or_zero(dest);
    std::lock_guard<std::mutex> lock(state.mu);
    state.file_downloaded_bytes = completed;
    state.file_total_bytes = std::max(expected_bytes, completed);
    state.total_downloaded_bytes = bytes_before_this_file + state.file_total_bytes;
    state.speed_mbps = 0.0;
    return true;
}

static const char* kChatHtmlHead = R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>pcore-infer v3.8.1 — Local AI</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;background:#0d1117;color:#e6edf3;font-family:system-ui,-apple-system,Segoe UI,sans-serif;display:flex;flex-direction:column;height:100vh}
  header{padding:11px 20px;background:#161b22;border-bottom:1px solid #30363d;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;z-index:30}
  .hdr-left,.hdr-right{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
  .badge{font-size:12px;background:#238636;color:#fff;padding:4px 10px;border-radius:12px}
  .badge-dim{font-size:12px;background:#21262d;border:1px solid #30363d;color:#c9d1d9;padding:3px 9px;border-radius:12px}
  .badge-info{font-size:11px;background:#1f2d3d;border:1px solid #2c4d75;color:#79c0ff;padding:3px 9px;border-radius:12px}
  .mdl-wrap{position:relative;display:inline-flex}
  .mdl-btn{cursor:pointer;display:inline-flex;align-items:center;gap:6px;font-family:inherit;font-size:12px;padding:4px 10px;border-radius:12px;background:#21262d;border:1px solid #30363d;color:#e6edf3}
  .mdl-btn:hover{border-color:#58a6ff;background:#293038}
  .mdl-btn.loaded{border-color:#2ea043;background:#122d1b;color:#e6edf3}
  .mdl-btn.busy{border-color:#1f6feb;background:#13233a;color:#79c0ff}
  .mdl-dot{width:7px;height:7px;border-radius:50%;background:#8b949e;flex-shrink:0}
  .mdl-btn.loaded .mdl-dot{background:#3fb950}
  .mdl-btn.busy .mdl-dot{background:#58a6ff}
  #model-menu{display:none;position:absolute;top:calc(100% + 6px);left:0;min-width:280px;max-width:360px;max-height:360px;overflow-y:auto;background:#161b22;border:1px solid #30363d;border-radius:10px;padding:6px;box-shadow:0 12px 32px rgba(0,0,0,.65);z-index:60}
  #model-menu.open{display:block}
  .mm-hdr{font-size:11px;color:#8b949e;padding:4px 8px 6px;font-weight:600;text-transform:uppercase;letter-spacing:.03em}
  .mm-item{width:100%;display:flex;justify-content:space-between;align-items:center;gap:8px;text-align:left;background:transparent;border:1px solid transparent;border-radius:7px;color:#e6edf3;padding:7px 9px;font-size:12px;cursor:pointer;font-family:inherit}
  .mm-item:hover:not(:disabled){background:#21262d;border-color:#30363d}
  .mm-item.act{background:#122d1b;border-color:#238636}
  .mm-item:disabled{opacity:.65;cursor:default}
  .mm-name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1}
  .mm-tag{font-size:10px;color:#8b949e;white-space:nowrap}
  .mm-item.act .mm-tag{color:#3fb950;font-weight:600}
  .mm-empty{font-size:12px;color:#8b949e;padding:8px}
  .mm-sep{height:1px;background:#30363d;margin:6px 0}
  .mm-browse{width:100%;background:#1f6feb;color:#fff;border:none;border-radius:7px;padding:8px 10px;font-size:12px;font-weight:600;cursor:pointer}
  .mm-browse:hover{background:#388bfd}
  .btn-sec{background:#21262d;color:#e6edf3;border:1px solid #30363d;padding:6px 12px;border-radius:6px;cursor:pointer;font-size:13px}
  .btn-sec:hover{background:#30363d}
  #app{flex:1;display:flex;min-height:0;overflow:hidden}
  #sidebar{width:270px;background:#161b22;border-right:1px solid #30363d;display:flex;flex-direction:column;flex-shrink:0;overflow:hidden}
  #sidebar.hidden{display:none}
  .sb-hdr{display:flex;justify-content:space-between;align-items:center;padding:10px 12px;border-bottom:1px solid #30363d;gap:8px}
  .sb-hdr strong{font-size:13px}
  #chat-list{flex:1;overflow-y:auto;padding:8px;display:flex;flex-direction:column;gap:6px}
  .sb-empty{font-size:12px;color:#8b949e;padding:16px 8px;text-align:center}
  .ci{padding:9px 10px;border-radius:8px;border:1px solid #30363d;background:#0d1117;cursor:pointer}
  .ci:hover{border-color:#58a6ff}
  .ci.active{border-color:#1f6feb;background:#13233a}
  .ci-top{display:flex;justify-content:space-between;align-items:flex-start;gap:6px}
  .ci-title{font-size:13px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:1}
  .ci-del{background:transparent;border:none;color:#8b949e;cursor:pointer;font-size:14px;line-height:1;padding:0 3px;border-radius:4px}
  .ci-del:hover{color:#ff7b72;background:#3d1a1e}
  .ci-models{display:flex;flex-wrap:wrap;gap:4px;margin-top:5px}
  .ci-m{font-size:10px;background:#1f2d3d;border:1px solid #2c4d75;color:#79c0ff;padding:1px 6px;border-radius:999px;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .ci-m.last{background:#122d1b;border-color:#238636;color:#3fb950;font-weight:600}
  .ci-meta{font-size:10px;color:#8b949e;margin-top:4px}
  #main-pane{flex:1;display:flex;flex-direction:column;min-width:0;min-height:0}
  #chat-model-bar{display:none;font-size:12px;color:#c9d1d9;background:#1f2d3d;border-bottom:1px solid #2c4d75;padding:7px 14px;align-items:center;justify-content:center;gap:8px;flex-wrap:wrap}
  #chat-model-bar.busy{background:#13233a;border-bottom-color:#1f6feb;color:#79c0ff}
  #chat-model-bar.err{background:#3d1a1e;border-bottom-color:#f85149;color:#ffa198}
  .bar-btn{background:#238636;color:#fff;border:none;border-radius:6px;padding:4px 10px;font-size:11px;font-weight:600;cursor:pointer}
  .bar-btn:hover{background:#2ea043}
  .bar-btn.sec{background:#21262d;border:1px solid #30363d;color:#e6edf3;font-weight:500}
  .bar-btn.sec:hover{background:#30363d}
  .bar-btn:disabled{opacity:.5;cursor:not-allowed}
  .msg-model{font-size:11px;color:#79c0ff;margin-bottom:5px;font-weight:600}
  .panel{padding:18px 20px;max-width:960px;width:calc(100% - 32px);margin:14px auto 0;background:#161b22;border:1px solid #30363d;border-radius:12px;display:none}
  #setup{max-height:72vh;overflow-y:auto}
  .setup-hdr{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px}
  .setup-hdr h3{margin:0;font-size:17px}
  .search{padding:8px 12px;border-radius:8px;border:1px solid #30363d;background:#0d1117;color:#e6edf3;font-size:14px;min-width:220px}
  .filters{display:flex;gap:7px;flex-wrap:wrap;margin-bottom:12px}
  .chip{background:#21262d;color:#c9d1d9;border:1px solid #30363d;padding:5px 11px;border-radius:999px;font-size:12px;cursor:pointer}
  .chip.active{background:#1f6feb;border-color:#1f6feb;color:#fff}
  #progress-box{display:none;background:#0d1117;border:1px solid #1f6feb;border-radius:10px;padding:13px;margin-bottom:12px}
  #progress-box.error{border-color:#f85149}
  #progress-box.ready{border-color:#238636}
  .prog-top{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:13px;margin-bottom:8px}
  .prog-track{height:10px;background:#21262d;border-radius:999px;overflow:hidden}
  .prog-fill{height:100%;width:0%;background:linear-gradient(90deg,#1f6feb,#3fb950);transition:width .25s ease}
  .prog-meta{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:12px;color:#8b949e;margin-top:6px}
  #presets{display:grid;grid-template-columns:repeat(auto-fill,minmax(390px,1fr));gap:10px}
  .preset{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:12px 14px;background:#0d1117;border:1px solid #30363d;border-radius:10px}
  .preset.downloaded{border-color:#2ea043}
  .preset.active-mdl{border-color:#58a6ff;background:#0f1d2e}
  .p-info{min-width:0}
  .p-title{font-weight:600;font-size:14px;margin-bottom:5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .p-tags{display:flex;gap:5px;flex-wrap:wrap;font-size:11px;color:#8b949e;align-items:center}
  .tag{background:#21262d;border:1px solid #30363d;padding:1px 7px;border-radius:6px;color:#c9d1d9}
  .tag-cat{background:#1f2d3d;border-color:#2c4d75;color:#79c0ff}
  .tag-new{background:#2d1f47;border-color:#8957e5;color:#d2a8ff;font-weight:600}
  .tag-ok{background:#122d1b;border-color:#238636;color:#3fb950}
  .tag-act{background:#13233a;border-color:#58a6ff;color:#79c0ff;font-weight:600}
  .tag-local{background:#302310;border-color:#9e6a03;color:#e3b341}
  .p-size{margin-top:6px;font-size:12px;color:#8b949e}
  .p-actions{display:flex;gap:6px;flex-shrink:0}
  .p-btn{padding:7px 12px;border-radius:8px;border:none;background:#238636;color:#fff;font-weight:600;font-size:12px;cursor:pointer;white-space:nowrap}
  .p-btn:hover{background:#2ea043}
  .p-btn.resume{background:#1f6feb}
  .p-btn.del{background:#21262d;border:1px solid #f85149;color:#ff7b72}
  .p-btn.del:hover{background:#3d1a1e}
  .p-btn:disabled{opacity:.5;cursor:not-allowed}
  .s-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
  .s-field{display:flex;flex-direction:column;gap:5px;font-size:12px;color:#c9d1d9}
  .s-field.full{grid-column:1 / -1}
  .s-check{flex-direction:row;align-items:center;gap:8px;cursor:pointer}
  .s-check input{width:15px;height:15px;accent-color:#1f6feb}
  .s-field input,.s-field select,.s-field textarea{background:#0d1117;border:1px solid #30363d;border-radius:8px;color:#e6edf3;padding:8px 10px;font-size:13px;font-family:inherit}
  .s-field textarea{min-height:68px;resize:vertical}
  .s-hint{font-size:11px;color:#8b949e}
  #chat{flex:1;overflow-y:auto;padding:20px;max-width:960px;width:100%;margin:0 auto}
  .msg{margin-bottom:16px;padding:12px 16px;border-radius:10px;line-height:1.55;word-break:break-word}
  .user{background:#1f6feb;margin-left:15%;white-space:pre-wrap}
  .bot{background:#161b22;border:1px solid #30363d;margin-right:8%}
  .msg-body p{margin:0 0 8px 0}.msg-body p:last-child{margin-bottom:0}
  .msg-body h1,.msg-body h2,.msg-body h3{margin:10px 0 6px;font-size:1.05em}
  .msg-body ul{margin:6px 0;padding-left:20px}
  .msg-body code.inl{background:#21262d;padding:1px 5px;border-radius:5px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:.9em}
  .code-blk{margin:8px 0;border:1px solid #30363d;border-radius:8px;overflow:hidden;background:#0d1117}
  .code-hdr{display:flex;justify-content:space-between;align-items:center;padding:5px 10px;background:#21262d;font-size:11px;color:#8b949e}
  .copy-btn{background:#30363d;color:#e6edf3;border:none;border-radius:5px;padding:2px 8px;font-size:11px;cursor:pointer}
  .copy-btn:hover{background:#484f58}
  .code-blk pre{margin:0;padding:10px 12px;overflow-x:auto;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:13px;line-height:1.45}
  details.think{margin:0 0 10px;background:#0d1117;border:1px solid #30363d;border-radius:8px;padding:6px 10px}
  details.think summary{cursor:pointer;font-size:12px;color:#8b949e;user-select:none}
  .think-body{margin-top:6px;font-size:13px;color:#8b949e;white-space:pre-wrap}
  .stats{font-size:12px;color:#8b949e;margin-top:8px}
  form{display:flex;gap:10px;padding:14px 20px;background:#161b22;border-top:1px solid #30363d;max-width:960px;width:100%;margin:0 auto}
  input#inp{flex:1;padding:12px;border-radius:8px;border:1px solid #30363d;background:#0d1117;color:#fff;font-size:15px}
  button.send{padding:12px 22px;border-radius:8px;border:none;background:#238636;color:#fff;font-weight:600;cursor:pointer}
  button.send:hover{background:#2ea043}
  button.send.stop{background:#da3633}
  button.send.stop:hover{background:#f85149}
  .seg{display:inline-flex;border:1px solid #30363d;border-radius:8px;overflow:hidden;background:#0d1117}
  .seg button{background:transparent;border:none;color:#c9d1d9;padding:6px 10px;font-size:12px;cursor:pointer;white-space:nowrap}
  .seg button.on{background:#1f6feb;color:#fff}
  .seg button:disabled{opacity:.4;cursor:not-allowed}
  form .seg{align-self:center;flex-shrink:0}
  @media(max-width:860px){#sidebar{position:fixed;top:52px;bottom:0;left:0;z-index:20;box-shadow:0 0 24px rgba(0,0,0,.6)}}
</style>
</head>
)HTML";

static const char* kChatHtmlBody = R"HTML(<body>
<header>
  <div class="hdr-left">
    <button class="btn-sec" type="button" onclick="toggleSidebar()" title="Toggle saved chats">&#9776; Chats</button>
    <strong>&#9889; pcore-infer v3.8.1</strong>
    <span class="badge" id="hw">Loading...</span>
    <div class="mdl-wrap" id="mdl-wrap">
      <button type="button" class="mdl-btn" id="active-model-btn" onclick="toggleModelMenu(event)" title="Change active model or download new models">
        <span class="mdl-dot"></span>
        <span id="active-model">No model loaded</span>
        <span>&#9662;</span>
      </button>
      <div id="model-menu"></div>
    </div>
    <span class="badge-info" id="draft-badge" style="display:none"></span>
  </div>
  <div class="hdr-right">
    <div class="seg" id="mode-seg" title="Compute mode">
      <button type="button" data-v="hybrid" onclick="setMode('hybrid')">Hybrid (GPU + CPU)</button>
      <button type="button" data-v="gpu" onclick="setMode('gpu')">GPU Only</button>
      <button type="button" data-v="cpu" onclick="setMode('cpu')">CPU Only</button>
    </div>
    <button class="btn-sec" type="button" onclick="newChat()">+ New Chat</button>
    <button class="btn-sec" type="button" onclick="toggleSettings()">Settings</button>
    <button class="btn-sec" type="button" onclick="toggleSetup()" title="Download, manage, or switch models">Models</button>
  </div>
</header>
<div id="app">
<aside id="sidebar">
  <div class="sb-hdr">
    <strong>Saved Chats</strong>
    <button class="btn-sec" type="button" style="padding:3px 8px;font-size:12px" onclick="newChat()">+ New</button>
  </div>
  <div id="chat-list"><div class="sb-empty">No saved chats yet.</div></div>
</aside>
<main id="main-pane">
<div id="settings" class="panel">
  <div class="setup-hdr">
    <h3>Generation Settings</h3>
    <button class="btn-sec" type="button" onclick="toggleSettings()">Close</button>
  </div>
  <div class="s-grid">
    <label class="s-field full">System Prompt
      <textarea id="s-sys" placeholder="Optional system instructions..." onchange="saveSettings()"></textarea>
    </label>
    <label class="s-field">Drafting Mode
      <select id="s-draft" onchange="saveSettings()">
        <option value="auto">Auto (Smart)</option>
        <option value="ngram">N-Gram Only</option>
        <option value="neural">N-Gram + Neural</option>
        <option value="off">Off</option>
      </select>
      <span class="s-hint">Auto pauses slow neural or low-hit N-gram drafts.</span>
    </label>
    <label class="s-field">KV-Cache Quant
      <select id="s-kv" onchange="saveSettings()">
        <option value="q8">Q8_0 (Default)</option>
        <option value="q4">Q4_0 (Half RAM)</option>
      </select>
      <span class="s-hint">Applies on next model load.</span>
    </label>
    <label class="s-field">Max Tokens
      <input id="s-max" type="number" min="128" max="4096" step="64" onchange="saveSettings()"/>
      <span class="s-hint">Fast caps at 512; Max Quality uses &ge; 2048.</span>
    </label>
    <label class="s-field"><span>Temperature (<span id="s-temp-v">0.0</span>)</span>
      <input id="s-temp" type="range" min="0" max="1.2" step="0.1" oninput="updateRangeLabels()" onchange="saveSettings()"/>
      <span class="s-hint">0.0 enables lossless 2-stage drafting.</span>
    </label>
    <label class="s-field"><span>Top-P (<span id="s-topp-v">0.90</span>)</span>
      <input id="s-topp" type="range" min="0.1" max="1.0" step="0.05" oninput="updateRangeLabels()" onchange="saveSettings()"/>
    </label>
    <label class="s-field full s-check">
      <input id="s-autosw" type="checkbox" onchange="saveSettings()"/>
      <span>Auto-switch to each chat&rsquo;s last-used model when opening a saved chat</span>
    </label>
  </div>
</div>
<div id="setup" class="panel">
  <div class="setup-hdr">
    <h3>Choose a Model Preset (1-Click Download &amp; Start)</h3>
    <input class="search" id="search" placeholder="Search models..." oninput="renderPresets()"/>
  </div>
  <div class="filters" id="filters"></div>
  <div id="progress-box">
    <div class="prog-top">
      <strong id="prog-title">Downloading...</strong>
      <span id="prog-pct">0.0%</span>
    </div>
    <div class="prog-track"><div class="prog-fill" id="prog-fill"></div></div>
    <div class="prog-meta">
      <span id="prog-mb">0.0 MB / 0.0 MB</span>
      <span id="prog-speed"></span>
    </div>
    <div class="prog-meta">
      <span id="prog-file"></span>
      <span id="prog-eta"></span>
    </div>
  </div>
  <p id="dl-status" style="color:#58a6ff;font-size:13px;margin:0 0 12px 0"></p>
  <div id="presets"></div>
</div>
<div id="chat-model-bar"></div>
<div id="chat"></div>
<form id="f"><input id="inp" placeholder="Type a message..." autocomplete="off"/><div class="seg" id="q-seg" title="Speed / Quality"><button type="button" data-v="fast" title="No reasoning, aggressive drafting, max 512 tokens" onclick="setQuality('fast')">Fast</button><button type="button" data-v="balanced" title="Normal reasoning, adaptive drafting, uses Max Tokens setting" onclick="setQuality('balanced')">Balanced</button><button type="button" data-v="max" title="Full reasoning, conservative drafting, at least 2048 tokens" onclick="setQuality('max')">Max Quality</button></div><button class="send" id="send-btn" type="submit">Send</button></form>
</main>
</div>
)HTML";

static const char* kChatHtmlScript1 = R"HTML(<script>
let history = [];
let allPresets = [];
let localModels = [];
let activeCategory = 'All';
let isBusy = false;
let isGenerating = false;
let abortCtrl = null;
let pollTimer = null;
const SETTINGS_KEY = 'pcore_settings_v33';
const categories = ['All','Latest','Fast','Balanced','Large','Coding','Reasoning','MoE','Downloaded','Local'];
const chat = document.getElementById('chat');
const inp = document.getElementById('inp');
const setup = document.getElementById('setup');
const settingsEl = document.getElementById('settings');
const sendBtn = document.getElementById('send-btn');

function loadSettings(){
  let s = {sys:'', draft:'auto', kv:'q8', max:1024, temp:0.0, topp:0.9, autosw:false};
  try { Object.assign(s, JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}')); } catch {}
  document.getElementById('s-sys').value = s.sys || '';
  document.getElementById('s-draft').value = s.draft || 'auto';
  document.getElementById('s-kv').value = (s.kv === 'q4') ? 'q4' : 'q8';
  document.getElementById('s-max').value = Math.max(128, Math.min(4096, Number(s.max) || 1024));
  document.getElementById('s-temp').value = Math.max(0, Math.min(1.2, Number(s.temp) || 0));
  document.getElementById('s-topp').value = Math.max(0.1, Math.min(1.0, Number(s.topp) || 0.9));
  const aw = document.getElementById('s-autosw');
  if(aw) aw.checked = !!s.autosw;
  updateRangeLabels();
  return s;
}
function getSettings(){
  const aw = document.getElementById('s-autosw');
  return {
    sys: document.getElementById('s-sys').value.trim(),
    draft: document.getElementById('s-draft').value,
    kv: document.getElementById('s-kv').value,
    max: Math.max(128, Math.min(4096, parseInt(document.getElementById('s-max').value, 10) || 1024)),
    temp: parseFloat(document.getElementById('s-temp').value) || 0,
    topp: parseFloat(document.getElementById('s-topp').value) || 0.9,
    autosw: !!(aw && aw.checked)
  };
}
function updateRangeLabels(){
  document.getElementById('s-temp-v').textContent = (parseFloat(document.getElementById('s-temp').value) || 0).toFixed(1);
  document.getElementById('s-topp-v').textContent = (parseFloat(document.getElementById('s-topp').value) || 0.9).toFixed(2);
}
function saveSettings(){ try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(getSettings())); } catch {} }

function fmtMB(mb){
  if(mb >= 1024) return `${mb.toFixed(1)} MB (${(mb/1024).toFixed(2)} GB)`;
  return `${mb.toFixed(1)} MB`;
}
function fmtETA(remMB, speed){
  if(!speed || speed < 0.05 || remMB <= 0) return '';
  const sec = Math.round(remMB / speed);
  if(sec < 60) return `ETA ~${sec}s`;
  return `ETA ~${Math.floor(sec/60)}m ${sec%60}s`;
}
function esc(s){
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
function copyCode(btn){
  const code = btn.closest('.code-blk').querySelector('code').textContent;
  const done = () => { const o = btn.textContent; btn.textContent = 'Copied!'; setTimeout(()=>btn.textContent=o, 1200); };
  if(navigator.clipboard && navigator.clipboard.writeText){
    navigator.clipboard.writeText(code).then(done).catch(() => fallbackCopy(code, done));
  } else { fallbackCopy(code, done); }
}
function fallbackCopy(text, cb){
  const ta = document.createElement('textarea');
  ta.value = text; document.body.appendChild(ta); ta.select();
  try { document.execCommand('copy'); } catch {}
  document.body.removeChild(ta); cb();
}
function fmtInline(raw){
  let s = esc(raw);
  s = s.replace(/`([^`\n]+)`/g, '<code class="inl">$1</code>');
  s = s.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^\*])\*([^*\n]+)\*(?!\*)/g, '$1<em>$2</em>');
  return s;
}
function renderBlocks(text){
  const parts = text.split(/(```[\s\S]*?```)/g);
  return parts.map(part => {
    if(part.startsWith('```') && part.endsWith('```') && part.length >= 6){
      const inner = part.slice(3, -3);
      const nl = inner.indexOf('\n');
      const lang = (nl >= 0 ? inner.slice(0, nl) : '').trim() || 'code';
      const body = nl >= 0 ? inner.slice(nl + 1) : inner;
      return `<div class="code-blk"><div class="code-hdr"><span>${esc(lang)}</span><button class="copy-btn" type="button" onclick="copyCode(this)">Copy</button></div><pre><code>${esc(body)}</code></pre></div>`;
    }
    const openFence = part.indexOf('```');
    if(openFence >= 0){
      const before = part.slice(0, openFence);
      const tail = part.slice(openFence + 3);
      const nl = tail.indexOf('\n');
      const lang = (nl >= 0 ? tail.slice(0, nl) : '').trim() || 'code';
      const body = nl >= 0 ? tail.slice(nl + 1) : '';
      return renderBlocks(before) + `<div class="code-blk"><div class="code-hdr"><span>${esc(lang)}</span><button class="copy-btn" type="button" onclick="copyCode(this)">Copy</button></div><pre><code>${esc(body)}</code></pre></div>`;
    }
    const lines = part.split('\n');
    let out = '', inList = false;
    const closeList = () => { if(inList){ out += '</ul>'; inList = false; } };
    for(const line of lines){
      const hm = line.match(/^(#{1,3})\s+(.+)$/);
      const lm = line.match(/^\s*[-*]\s+(.+)$/);
      if(hm){ closeList(); out += `<h${hm[1].length}>${fmtInline(hm[2])}</h${hm[1].length}>`; }
      else if(lm){ if(!inList){ out += '<ul>'; inList = true; } out += `<li>${fmtInline(lm[1])}</li>`; }
      else if(line.trim() === ''){ closeList(); }
      else { closeList(); out += `<p>${fmtInline(line)}</p>`; }
    }
    closeList();
    return out;
  }).join('');
}
function renderMarkdown(full, tStart, tEnd){
  let html = '', src = String(full || '');
  const sTag = (tStart !== undefined) ? tStart : activeThinkStart;
  const eTag = (tEnd !== undefined) ? tEnd : activeThinkEnd;
  if(sTag && eTag && sTag !== '<think>'){
    src = src.split(sTag + '\n').join('<think>').split(sTag).join('<think>').split(eTag).join('</think>');
  }
  src = src.split('<|channel>thought\n').join('<think>')
           .split('<|channel>thought').join('<think>')
           .split('<channel|>').join('</think>');
  while(src.includes('<think>')){
    const s = src.indexOf('<think>');
    if(s > 0) html += renderBlocks(src.slice(0, s));
    const e = src.indexOf('</think>', s + 7);
    if(e < 0){
      html += `<details class="think" open><summary>Reasoning / Thinking...</summary><div class="think-body">${esc(src.slice(s + 7))}</div></details>`;
      return html;
    }
    html += `<details class="think"><summary>Reasoning / Thinking</summary><div class="think-body">${esc(src.slice(s + 7, e))}</div></details>`;
    src = src.slice(e + 8);
  }
  return html + renderBlocks(src);
}
</script>
)HTML";

static const char* kChatHtmlScript2 = R"HTML(<script>
function renderFilters(){
  document.getElementById('filters').innerHTML = categories.map(c =>
    `<button class="chip ${activeCategory===c?'active':''}" onclick="setCat('${c}')">${c}</button>`
  ).join('');
}
function setCat(c){ activeCategory = c; renderFilters(); renderPresets(); }

function renderPresets(){
  const q = (document.getElementById('search').value || '').trim().toLowerCase();
  const cards = [];
  if(activeCategory !== 'Local'){
    for(const p of allPresets){
      if(activeCategory === 'Downloaded' && !p.downloaded) continue;
      if(activeCategory === 'Latest' && !p.is_latest) continue;
      if(activeCategory !== 'All' && activeCategory !== 'Downloaded' && activeCategory !== 'Latest' && p.category !== activeCategory) continue;
      if(q && !(p.name.toLowerCase().includes(q) || (p.family||'').toLowerCase().includes(q) || p.category.toLowerCase().includes(q) || p.draft_label.toLowerCase().includes(q))) continue;
      const sizeTxt = p.draft_mb > 0
        ? `Main: ${fmtMB(p.main_mb)} &middot; Draft: ${fmtMB(p.draft_mb)} &middot; Total: ${fmtMB(p.total_mb)}`
        : `Download: ${fmtMB(p.total_mb)}`;
      const hasPartial = !p.downloaded && p.partial_mb > 0.5;
      const isAct = !!(activePresetId && activePresetId === p.id);
      const btnCls = hasPartial ? 'p-btn resume' : 'p-btn';
      const btnLabel = isAct ? 'Active' : (p.downloaded ? 'Load' : (hasPartial ? `Resume (${p.partial_mb.toFixed(0)} MB)` : `Download (${p.total_mb.toFixed(0)} MB)`));
      const newTag = p.is_latest ? '<span class="tag tag-new">NEW</span>' : '';
      const actTag = isAct ? '<span class="tag tag-act">Active</span>' : '';
      const dlTag = p.downloaded ? '<span class="tag tag-ok">Downloaded</span>' : '';
      const extraInfo = hasPartial ? ` &middot; On disk: ${p.partial_mb.toFixed(1)} MB / ${p.total_mb.toFixed(1)} MB` : '';
      const delBtn = (p.downloaded || hasPartial)
        ? `<button class="p-btn del" ${isBusy||isGenerating?'disabled':''} onclick="deletePreset('${esc(p.id)}','${esc(p.name)}')">Delete</button>` : '';
      cards.push(`<div class="preset ${isAct?'active-mdl':(p.downloaded?'downloaded':'')}">
        <div class="p-info">
          <div class="p-title" title="${esc(p.name)}">${esc(p.name)}</div>
          <div class="p-tags">${actTag}${newTag}<span class="tag tag-cat">${esc(p.category)}</span><span class="tag">${p.ram_gb} GB RAM</span><span class="tag">${esc(p.quant)}</span><span class="tag">${esc(p.draft_label)}</span>${dlTag}</div>
          <div class="p-size">${sizeTxt}${extraInfo}</div>
        </div>
        <div class="p-actions">
          <button class="${btnCls}" ${isBusy||isGenerating||isAct?'disabled':''} onclick="loadPreset('${esc(p.id)}')">${btnLabel}</button>${delBtn}
        </div>
      </div>`);
    }
  }
  if(activeCategory === 'All' || activeCategory === 'Downloaded' || activeCategory === 'Local'){
    for(const m of localModels){
      if(q && !m.file.toLowerCase().includes(q)) continue;
      const isAct = (!activePresetId && activeModelFile === m.file);
      cards.push(`<div class="preset ${isAct?'active-mdl':'downloaded'}">
        <div class="p-info">
          <div class="p-title" title="${esc(m.file)}">${esc(m.file)}</div>
          <div class="p-tags">${isAct?'<span class="tag tag-act">Active</span>':''}<span class="tag tag-local">Local GGUF</span><span class="tag tag-ok">On Disk</span></div>
          <div class="p-size">Size: ${fmtMB(m.mb)}</div>
        </div>
        <div class="p-actions">
          <button class="p-btn" ${isBusy||isGenerating||isAct?'disabled':''} onclick="loadLocal('${esc(m.file)}')">${isAct?'Active':'Load'}</button>
          <button class="p-btn del" ${isBusy||isGenerating?'disabled':''} onclick="deleteLocal('${esc(m.file)}')">Delete</button>
        </div>
      </div>`);
    }
  }
  document.getElementById('presets').innerHTML = cards.length ? cards.join('') : '<p style="color:#8b949e;font-size:13px">No matching models.</p>';
}

function updateProgress(dl){
  const box = document.getElementById('progress-box');
  if(!dl || dl.phase === 'idle'){ box.style.display = 'none'; return; }
  box.style.display = 'block';
  box.className = dl.phase === 'error' ? 'error' : (dl.phase === 'ready' ? 'ready' : '');
  const pct = Math.max(0, Math.min(100, dl.percent || 0));
  document.getElementById('prog-fill').style.width = pct.toFixed(1) + '%';
  document.getElementById('prog-pct').textContent = pct.toFixed(1) + '%';
  document.getElementById('prog-title').textContent =
    dl.phase === 'loading' ? `Loading into RAM: ${dl.preset_name}` :
    dl.phase === 'ready' ? `Ready: ${dl.preset_name}` :
    dl.phase === 'error' ? `Error: ${dl.message}` :
    `Downloading: ${dl.preset_name}`;
  document.getElementById('prog-mb').textContent = `${(dl.total_downloaded_mb||0).toFixed(1)} MB / ${(dl.total_mb||0).toFixed(1)} MB downloaded`;
  document.getElementById('prog-speed').textContent = dl.speed_mbps > 0.01 ? `${dl.speed_mbps.toFixed(1)} MB/s` : '';
  document.getElementById('prog-file').textContent =
    dl.file_count > 0 && dl.current_file
      ? `File ${dl.file_index}/${dl.file_count}: ${dl.current_file} (${(dl.file_downloaded_mb||0).toFixed(1)} / ${(dl.file_total_mb||0).toFixed(1)} MB)`
      : (dl.message || '');
  const rem = Math.max(0, (dl.total_mb || 0) - (dl.total_downloaded_mb || 0));
  document.getElementById('prog-eta').textContent = dl.phase === 'downloading' ? fmtETA(rem, dl.speed_mbps) : '';
}

async function refreshInfo(){
  const d = await fetch('/api/info').then(r => r.json());
  activeModelName = d.loaded ? (d.active_model || 'Local model') : '';
  activePresetId = d.loaded ? (d.active_preset_id || '') : '';
  activeModelFile = d.loaded ? (d.active_model_file || '') : '';
  activeThinkStart = d.think_start || '';
  activeThinkEnd = d.think_end || '';
  lastDlState = d.download || null;
  applyHw(d);
  updateModelBtn(d);
  const db = document.getElementById('draft-badge');
  if(d.loaded){
    db.style.display = 'inline-block';
    db.textContent = d.has_neural_draft ? (d.neural_auto_paused ? 'Draft: Auto N-gram' : 'Draft: 2-Stage Ready') : 'Draft: N-gram';
  } else { db.style.display = 'none'; }
  document.getElementById('dl-status').textContent = d.status || '';
  isBusy = !!(d.download && d.download.busy);
  allPresets = d.presets || [];
  localModels = d.local_models || [];
  if(!d.loaded || (d.download && (d.download.phase === 'downloading' || d.download.phase === 'error'))){
    setup.style.display = 'block';
  }
  updateProgress(d.download);
  renderFilters();
  renderPresets();
  renderModelMenu();
  updateChatModelBar();
  if(isBusy && !pollTimer){
    pollTimer = setInterval(refreshInfo, 500);
  } else if(!isBusy){
    const hadPoll = !!pollTimer;
    if(hadPoll){ clearInterval(pollTimer); pollTimer = null; }
    if(d.download && d.download.phase === 'ready' && d.loaded){
      if(pendingChatAssignId) onModelReadyAssign();
      if(hadPoll) setTimeout(() => { if(!isBusy) setup.style.display = 'none'; }, 900);
    } else if(d.download && d.download.phase === 'error'){
      pendingChatAssignId = null;
    }
  }
}

function toggleSetup(){ closeModelMenu(); setup.style.display = (setup.style.display === 'block') ? 'none' : 'block'; if(setup.style.display==='block') settingsEl.style.display='none'; }
function toggleSettings(){ closeModelMenu(); settingsEl.style.display = (settingsEl.style.display === 'block') ? 'none' : 'block'; if(settingsEl.style.display==='block') setup.style.display='none'; }
async function newChat(){ await startNewChat(); }
async function loadPreset(id, opts){
  if(isBusy || isGenerating) return;
  markChatAssign(opts);
  const kv = (getSettings().kv === 'q4') ? '&kv_q4=1' : '';
  const r = await fetch('/api/load_preset?id=' + encodeURIComponent(id) + kv + modeParam(), {method:'POST'}).then(x => x.json()).catch(() => ({ok:false, message:'Failed to start model switch.'}));
  document.getElementById('dl-status').textContent = r.message || '';
  if(!r.ok) pendingChatAssignId = null;
  refreshInfo();
}
async function loadLocal(file, opts){
  if(isBusy || isGenerating) return;
  markChatAssign(opts);
  const kv = (getSettings().kv === 'q4') ? '&kv_q4=1' : '';
  const r = await fetch('/api/load_local?file=' + encodeURIComponent(file) + kv + modeParam(), {method:'POST'}).then(x => x.json()).catch(() => ({ok:false, message:'Failed to start model switch.'}));
  document.getElementById('dl-status').textContent = r.message || '';
  if(!r.ok) pendingChatAssignId = null;
  refreshInfo();
}
async function deletePreset(id, name){
  if(isBusy || isGenerating || !confirm(`Delete downloaded files for ${name}?`)) return;
  const r = await fetch('/api/delete_model?id=' + encodeURIComponent(id), {method:'POST'}).then(x => x.json());
  document.getElementById('dl-status').textContent = r.message || '';
  refreshInfo();
}
async function deleteLocal(file){
  if(isBusy || isGenerating || !confirm(`Delete models/${file}?`)) return;
  const r = await fetch('/api/delete_model?file=' + encodeURIComponent(file), {method:'POST'}).then(x => x.json());
  document.getElementById('dl-status').textContent = r.message || '';
  refreshInfo();
}
async function stopGen(){
  if(!isGenerating) return;
  await fetch('/api/stop', {method:'POST'}).catch(()=>{});
  if(abortCtrl) abortCtrl.abort();
}
function setGenState(on){
  isGenerating = on;
  sendBtn.textContent = on ? 'Stop' : 'Send';
  sendBtn.className = on ? 'send stop' : 'send';
  sendBtn.type = on ? 'button' : 'submit';
  sendBtn.onclick = on ? stopGen : null;
}

document.getElementById('f').onsubmit = async (e) => {
  e.preventDefault();
  if(isGenerating || isBusy || !activeModelName) return;
  const q = inp.value.trim();
  if(!q) return;
  inp.value = '';
  const cfg = getSettings();
  const usedModel = activeModelName || 'Local model';
  const usedRef = getCurrentModelRef();
  const cur = ensureActiveChat(q, usedModel, usedRef);
  const userMsg = {role:'user', content:q};
  history.push(userMsg);
  cur.messages.push(userMsg);
  cur.updatedAt = Date.now();
  saveChats();
  renderChatList();
  chat.insertAdjacentHTML('beforeend', `<div class="msg user">${esc(q)}</div>`);
  const bot = document.createElement('div');
  bot.className = 'msg bot';
  const mdlEl = document.createElement('div');
  mdlEl.className = 'msg-model';
  mdlEl.textContent = usedModel;
  const bodyEl = document.createElement('div');
  bodyEl.className = 'msg-body';
  const statsEl = document.createElement('div');
  statsEl.className = 'stats';
  bot.appendChild(mdlEl);
  bot.appendChild(bodyEl);
  bot.appendChild(statsEl);
  chat.appendChild(bot);

  const apiMsgs = history.map(m => ({role:m.role, content:m.content}));
  const reqMsgs = cfg.sys ? [{role:'system', content:cfg.sys}, ...apiMsgs] : apiMsgs;
  abortCtrl = new AbortController();
  setGenState(true);
  const t0 = performance.now();
  let toks = 0, full = '', srvStats = null, buf = '';
  try {
    const res = await fetch('/v1/chat/completions', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      signal: abortCtrl.signal,
      body: JSON.stringify({
        model:'local', stream:true, messages:reqMsgs,
        max_tokens:cfg.max, temperature:cfg.temp, top_p:cfg.topp, draft_mode:cfg.draft,
        quality:curQuality, compute_mode:curMode
      })
    });
    if(!res.ok){
      bodyEl.textContent = 'Error: ' + await res.text();
      setGenState(false); abortCtrl = null;
      return;
    }
    const reader = res.body.getReader(), dec = new TextDecoder();
    while(true){
      const {done, value} = await reader.read();
      if(done) break;
      buf += dec.decode(value, {stream:true});
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for(const line of lines){
        if(!line.startsWith('data: ') || line.includes('[DONE]')) continue;
        try {
          const j = JSON.parse(line.slice(6));
          if(j.pcore_stats) srvStats = j.pcore_stats;
          const c = j.choices?.[0]?.delta?.content || '';
          if(c){
            toks++; full += c;
            bodyEl.innerHTML = renderMarkdown(full);
            const sec = (performance.now() - t0) / 1000;
            statsEl.textContent = `Generating... ${(toks / Math.max(sec, 0.05)).toFixed(1)} tok/s (${toks} tokens)`;
            chat.scrollTop = chat.scrollHeight;
          }
        } catch {}
      }
    }
  } catch (err) {
    if(err && err.name !== 'AbortError'){
      if(full) bodyEl.innerHTML = renderMarkdown(full);
      else bodyEl.textContent = 'Error: ' + err;
    }
  }
  setGenState(false); abortCtrl = null;
  const sec = (performance.now() - t0) / 1000;
  let statsHtml = '';
  if(srvStats){
    const tps = (srvStats.tok_per_sec || (toks / Math.max(sec, 0.01))).toFixed(1);
    const hits = `${srvStats.draft_hits||0}/${srvStats.draft_proposed||0} draft hits`;
    const note = srvStats.auto_paused ? ' · Auto N-gram' : (srvStats.cancelled ? ' · Stopped' : '');
    statsHtml = `&#9889; ${tps} tok/s &middot; ${srvStats.tokens||toks} tokens &middot; ${hits}${note}`;
  } else {
    statsHtml = `&#9889; ${(toks / Math.max(sec, 0.01)).toFixed(1)} tok/s &middot; ${toks} tokens in ${sec.toFixed(1)}s`;
  }
  statsEl.innerHTML = statsHtml;
  if(full){
    const botMsg = {role:'assistant', content:full, model:usedModel, stats:statsHtml, ts:activeThinkStart, te:activeThinkEnd};
    history.push(botMsg);
    cur.messages.push(botMsg);
    recordChatModel(cur, usedModel, usedRef);
    cur.updatedAt = Date.now();
    saveChats();
    renderChatList();
    updateChatModelBar();
  }
  refreshInfo();
};
</script>)HTML";

static const char* kChatHtmlScript3 = R"HTML(<script>
const MODE_KEY = 'pcore_compute_mode';
const Q_KEY = 'pcore_quality';
let curMode = localStorage.getItem(MODE_KEY) || 'hybrid';
let curQuality = localStorage.getItem(Q_KEY) || 'balanced';
if(!['hybrid','gpu','cpu'].includes(curMode)) curMode = 'hybrid';
if(!['fast','balanced','max'].includes(curQuality)) curQuality = 'balanced';
let modeSynced = false;
let srvMode = 'cpu';

function modeParam(){ return '&mode=' + encodeURIComponent(curMode); }
function paintSeg(id, val){
  const el = document.getElementById(id);
  if(!el) return;
  for(const b of el.querySelectorAll('button')){
    b.classList.toggle('on', b.dataset.v === val);
  }
}
function setQuality(q){
  curQuality = q;
  localStorage.setItem(Q_KEY, q);
  paintSeg('q-seg', q);
}
async function setMode(m){
  if(isBusy || isGenerating) return;
  if(m === curMode && m === srvMode) return;
  const r = await fetch('/api/set_mode?mode=' + encodeURIComponent(m), {method:'POST'}).then(x => x.json()).catch(() => ({ok:false, message:'Failed to change compute mode.'}));
  if(r.ok){
    curMode = m;
    srvMode = m;
    localStorage.setItem(MODE_KEY, m);
    paintSeg('mode-seg', m);
  }
  const st = document.getElementById('dl-status');
  if(st && r.message) st.textContent = r.message;
  refreshInfo();
}
function applyHw(d){
  const seg = document.getElementById('mode-seg');
  if(seg){
    const tip = !d.build_gpu_backend
      ? 'This build is CPU-only. Use pcore-infer-windows-x64-vulkan.zip for Hybrid / GPU modes.'
      : ('No GPU detected by the ' + d.build_gpu_backend + ' backend.');
    for(const b of seg.querySelectorAll('button')){
      if(b.dataset.v === 'cpu'){
        b.disabled = false;
        b.title = 'Run all layers on pinned P-Cores (you can switch back anytime)';
      } else {
        b.disabled = !d.gpu_available;
        b.title = d.gpu_available
          ? (b.dataset.v === 'hybrid' ? 'Dynamic VRAM offload + P-Cores' : 'Full GPU offload')
          : tip;
      }
    }
  }
  srvMode = d.requested_mode || d.compute_mode || 'cpu';
  if(!modeSynced){
    modeSynced = true;
    const want = (!d.gpu_available && curMode !== 'cpu') ? 'cpu' : curMode;
    if(d.loaded){
      curMode = srvMode;
      localStorage.setItem(MODE_KEY, curMode);
    } else if(want !== srvMode){
      fetch('/api/set_mode?mode=' + encodeURIComponent(want), {method:'POST'}).then(x => x.json()).then(r => {
        if(r.ok){
          curMode = want;
          srvMode = want;
          localStorage.setItem(MODE_KEY, curMode);
          paintSeg('mode-seg', curMode);
        }
      }).catch(() => {});
    } else {
      curMode = want;
      localStorage.setItem(MODE_KEY, curMode);
    }
  } else if(!(d.download && d.download.busy)){
    curMode = srvMode;
  }
  paintSeg('mode-seg', curMode);
  const hwEl = document.getElementById('hw');
  hwEl.textContent = d.summary + ' | ' + (d.ram_mb / 1024).toFixed(0) + ' GB RAM';
  let tip = d.offload_detail || '';
  if(d.warning) tip = tip ? (tip + '\n' + d.warning) : d.warning;
  hwEl.title = tip;
  hwEl.style.background = d.warning ? '#9e6a03' : '';
}
paintSeg('q-seg', curQuality);
paintSeg('mode-seg', curMode);
</script>)HTML";

static const char* kChatHtmlScript4 = R"HTML(<script>
const CHATS_KEY = 'pcore_chats_v1';
let chats = [];
let activeChatId = null;
let activeModelName = '';
let activePresetId = '';
let activeModelFile = '';
let activeThinkStart = '';
let activeThinkEnd = '';
let lastDlState = null;
let pendingChatAssignId = null;

function getCurrentModelRef(){
  if(activePresetId) return {kind:'preset', id:activePresetId};
  if(activeModelFile) return {kind:'local', file:activeModelFile};
  return null;
}
function getChatLastModel(c){
  if(!c) return '';
  if(c.lastModel) return c.lastModel;
  if(Array.isArray(c.models) && c.models.length) return c.models[c.models.length - 1];
  return c.startedModel || '';
}
function resolveModelRef(ref, name){
  if(ref && ref.kind === 'preset' && ref.id){
    const p = allPresets.find(x => x.id === ref.id);
    if(p) return {kind:'preset', id:p.id, name:p.name, downloaded:!!p.downloaded, partial_mb:p.partial_mb || 0};
  }
  if(ref && ref.kind === 'local' && ref.file){
    const m = localModels.find(x => x.file === ref.file);
    if(m) return {kind:'local', file:m.file, name:m.file, downloaded:true, partial_mb:0};
  }
  if(name){
    const lo = String(name).toLowerCase();
    const p = allPresets.find(x => x.id.toLowerCase() === lo || x.name.toLowerCase() === lo);
    if(p) return {kind:'preset', id:p.id, name:p.name, downloaded:!!p.downloaded, partial_mb:p.partial_mb || 0};
    const m = localModels.find(x => x.file.toLowerCase() === lo);
    if(m) return {kind:'local', file:m.file, name:m.file, downloaded:true, partial_mb:0};
  }
  return null;
}
function isRefActive(ref, name){
  if(!activeModelName) return false;
  if(ref && ref.kind === 'preset' && ref.id) return activePresetId === ref.id;
  if(ref && ref.kind === 'local' && ref.file) return !activePresetId && activeModelFile === ref.file;
  return !!(name && (activeModelName === name || activeModelFile === name));
}
function markChatAssign(opts){
  const assign = (!opts || opts.assignToChat !== false);
  pendingChatAssignId = (assign && activeChatId) ? activeChatId : null;
}
function onModelReadyAssign(){
  const cid = pendingChatAssignId;
  pendingChatAssignId = null;
  if(!cid || !activeModelName) return;
  const c = chats.find(x => x.id === cid);
  if(!c) return;
  recordChatModel(c, activeModelName, getCurrentModelRef());
  c.updatedAt = Date.now();
  saveChats();
  renderChatList();
  updateChatModelBar();
}

function updateModelBtn(d){
  const btn = document.getElementById('active-model-btn');
  const txt = document.getElementById('active-model');
  if(!btn || !txt) return;
  const busy = !!(d && d.download && d.download.busy);
  if(busy){
    const dl = d.download;
    btn.className = 'mdl-btn busy';
    txt.textContent = dl.phase === 'downloading'
      ? `Downloading ${(dl.percent||0).toFixed(0)}%...`
      : `Switching to ${dl.preset_name || 'model'}...`;
  } else if(d && d.loaded){
    btn.className = 'mdl-btn loaded';
    txt.textContent = activeModelName + ' \u00b7 Change';
  } else {
    btn.className = 'mdl-btn';
    txt.textContent = 'Select Model';
  }
  const lock = busy || !(d && d.loaded);
  if(inp){
    inp.disabled = lock;
    inp.placeholder = busy
      ? 'Loading model, please wait...'
      : ((d && d.loaded) ? 'Type a message...' : 'Select a model to start chatting...');
  }
  if(sendBtn && !isGenerating){
    sendBtn.disabled = lock;
  }
}
function toggleModelMenu(ev){
  if(ev) ev.stopPropagation();
  const menu = document.getElementById('model-menu');
  if(!menu) return;
  const open = !menu.classList.contains('open');
  if(open){ renderModelMenu(); menu.classList.add('open'); }
  else menu.classList.remove('open');
}
function closeModelMenu(){
  const menu = document.getElementById('model-menu');
  if(menu) menu.classList.remove('open');
}
function openModelBrowser(){
  closeModelMenu();
  setup.style.display = 'block';
  settingsEl.style.display = 'none';
}
function renderModelMenu(){
  const menu = document.getElementById('model-menu');
  if(!menu) return;
  const rows = [];
  const dis = (isBusy || isGenerating) ? 'disabled' : '';
  for(const p of allPresets){
    if(!p.downloaded) continue;
    const act = (activePresetId && activePresetId === p.id);
    rows.push(`<button type="button" class="mm-item${act?' act':''}" ${act||dis?'disabled':''} onclick="closeModelMenu();loadPreset('${esc(p.id)}')">`
      + `<span class="mm-name" title="${esc(p.name)}">${esc(p.name)}</span>`
      + `<span class="mm-tag">${act?'Active':esc(p.quant)}</span></button>`);
  }
  for(const m of localModels){
    const act = (!activePresetId && activeModelFile === m.file);
    rows.push(`<button type="button" class="mm-item${act?' act':''}" ${act||dis?'disabled':''} onclick="closeModelMenu();loadLocal('${esc(m.file)}')">`
      + `<span class="mm-name" title="${esc(m.file)}">${esc(m.file)}</span>`
      + `<span class="mm-tag">${act?'Active':'Local'}</span></button>`);
  }
  menu.innerHTML = `<div class="mm-hdr">Switch Model (No Restart)</div>`
    + (rows.length ? rows.join('') : '<div class="mm-empty">No downloaded models yet.</div>')
    + `<div class="mm-sep"></div>`
    + `<button type="button" class="mm-browse" onclick="openModelBrowser()">Browse / Download Models...</button>`;
}
document.addEventListener('click', (e) => {
  const wrap = document.getElementById('mdl-wrap');
  if(wrap && !wrap.contains(e.target)) closeModelMenu();
});
document.addEventListener('keydown', (e) => { if(e.key === 'Escape') closeModelMenu(); });

function toggleSidebar(){
  document.getElementById('sidebar').classList.toggle('hidden');
}
function fmtChatTime(ts){
  if(!ts) return '';
  const d = new Date(ts);
  const pad = n => String(n).padStart(2, '0');
  return pad(d.getDate()) + '.' + pad(d.getMonth() + 1) + ' ' + pad(d.getHours()) + ':' + pad(d.getMinutes());
}
function recordChatModel(c, name, ref){
  if(!c || !name) return;
  if(!c.startedModel) c.startedModel = name;
  c.lastModel = name;
  if(ref) c.lastModelRef = ref;
  if(!Array.isArray(c.models)) c.models = [];
  if(!c.models.includes(name)) c.models.push(name);
}
function ensureActiveChat(firstText, modelName, ref){
  let c = chats.find(x => x.id === activeChatId);
  if(c) return c;
  const id = 'c_' + Date.now() + '_' + Math.random().toString(36).slice(2, 7);
  const title = String(firstText || 'New chat').replace(/\s+/g, ' ').trim().slice(0, 48) || 'New chat';
  c = {
    id, title,
    startedModel: modelName || '',
    lastModel: modelName || '',
    lastModelRef: ref || null,
    models: modelName ? [modelName] : [],
    createdAt: Date.now(),
    updatedAt: Date.now(),
    messages: []
  };
  chats.unshift(c);
  activeChatId = id;
  return c;
}
function saveChats(){
  const payload = JSON.stringify(chats.slice(0, 100));
  try { localStorage.setItem(CHATS_KEY, payload); } catch {}
  fetch('/api/chats', {method:'POST', headers:{'Content-Type':'application/json'}, body:payload}).catch(() => {});
}
async function loadChats(){
  let local = [];
  try { const p = JSON.parse(localStorage.getItem(CHATS_KEY) || '[]'); if(Array.isArray(p)) local = p; } catch {}
  let server = [];
  try { const r = await fetch('/api/chats'); if(r.ok){ const p = await r.json(); if(Array.isArray(p)) server = p; } } catch {}
  const map = new Map();
  for(const c of [...local, ...server]){
    if(!c || !c.id || !Array.isArray(c.messages)) continue;
    const prev = map.get(c.id);
    if(!prev || (c.updatedAt || 0) >= (prev.updatedAt || 0)) map.set(c.id, c);
  }
  chats = Array.from(map.values()).sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
  renderChatList();
}
function renderChatList(){
  const el = document.getElementById('chat-list');
  if(!el) return;
  if(!chats.length){
    el.innerHTML = '<div class="sb-empty">No saved chats yet.</div>';
    return;
  }
  el.innerHTML = chats.map(c => {
    const cls = c.id === activeChatId ? 'ci active' : 'ci';
    const last = getChatLastModel(c);
    const all = Array.isArray(c.models) && c.models.length ? c.models : (c.startedModel ? [c.startedModel] : []);
    const ordered = last ? [last, ...all.filter(m => m !== last)] : all;
    const badges = ordered.map(m => {
      const isLast = (m === last);
      const tip = isLast ? ('Last used: ' + m) : (m === c.startedModel ? ('Started with: ' + m) : ('Also used: ' + m));
      return `<span class="ci-m${isLast ? ' last' : ''}" title="${esc(tip)}">${esc(m)}</span>`;
    }).join('');
    const cnt = Array.isArray(c.messages) ? c.messages.length : 0;
    return `<div class="${cls}" onclick="openChat('${esc(c.id)}')">`
      + `<div class="ci-top"><span class="ci-title" title="${esc(c.title)}">${esc(c.title)}</span>`
      + `<button class="ci-del" type="button" title="Delete chat" onclick="deleteChat('${esc(c.id)}',event)">&times;</button></div>`
      + (badges ? `<div class="ci-models">${badges}</div>` : '')
      + `<div class="ci-meta">${cnt} msg${cnt === 1 ? '' : 's'} &middot; ${fmtChatTime(c.updatedAt || c.createdAt)}</div>`
      + `</div>`;
  }).join('');
}
function switchToChatModel(chatId){
  const c = chats.find(x => x.id === chatId);
  if(!c || isBusy || isGenerating) return;
  const r = resolveModelRef(c.lastModelRef, getChatLastModel(c));
  if(!r){ openModelBrowser(); return; }
  if(r.kind === 'preset') loadPreset(r.id, {assignToChat:false});
  else loadLocal(r.file, {assignToChat:false});
}
function updateChatModelBar(){
  const bar = document.getElementById('chat-model-bar');
  if(!bar) return;
  bar.className = '';
  if(lastDlState && lastDlState.busy){
    bar.className = 'busy';
    bar.style.display = 'flex';
    const pct = lastDlState.phase === 'downloading' ? ` (${(lastDlState.percent||0).toFixed(0)}%)` : '';
    bar.innerHTML = `<span>${esc(lastDlState.message || 'Switching model...')}${pct}</span>`;
    return;
  }
  const c = chats.find(x => x.id === activeChatId);
  const last = getChatLastModel(c);
  if(!c || !last){ bar.style.display = 'none'; return; }
  const ref = resolveModelRef(c.lastModelRef, last);
  if(isRefActive(ref || c.lastModelRef, last)){
    bar.style.display = 'none';
    return;
  }
  const dis = (isBusy || isGenerating) ? 'disabled' : '';
  const cur = activeModelName || 'none';
  let actBtn = '';
  if(ref){
    const lbl = ref.downloaded ? ('Switch to ' + last) : ('Download ' + last);
    actBtn = `<button type="button" class="bar-btn" ${dis} onclick="switchToChatModel('${esc(c.id)}')">${esc(lbl)}</button>`;
  } else {
    actBtn = `<button type="button" class="bar-btn sec" ${dis} onclick="openModelBrowser()">Find Model</button>`;
  }
  bar.style.display = 'flex';
  bar.innerHTML = `<span>Last used: <strong>${esc(last)}</strong> &middot; Active: <strong>${esc(cur)}</strong></span>`
    + actBtn
    + `<button type="button" class="bar-btn sec" ${dis} onclick="openModelBrowser()">Change Model</button>`;
}
async function openChat(id){
  if(isGenerating) return;
  const c = chats.find(x => x.id === id);
  if(!c) return;
  activeChatId = c.id;
  history = c.messages.slice();
  chat.innerHTML = '';
  for(const m of history){
    if(m.role === 'user'){
      chat.insertAdjacentHTML('beforeend', `<div class="msg user">${esc(m.content || '')}</div>`);
    } else {
      const bot = document.createElement('div');
      bot.className = 'msg bot';
      if(m.model){
        const me = document.createElement('div');
        me.className = 'msg-model';
        me.textContent = m.model;
        bot.appendChild(me);
      }
      const be = document.createElement('div');
      be.className = 'msg-body';
      be.innerHTML = renderMarkdown(m.content || '', m.ts || '', m.te || '');
      bot.appendChild(be);
      if(m.stats){
        const se = document.createElement('div');
        se.className = 'stats';
        se.innerHTML = m.stats;
        bot.appendChild(se);
      }
      chat.appendChild(bot);
    }
  }
  chat.scrollTop = chat.scrollHeight;
  renderChatList();
  updateChatModelBar();
  if(window.innerWidth <= 860) document.getElementById('sidebar').classList.add('hidden');
  await fetch('/api/reset', {method:'POST'}).catch(() => {});
  if(getSettings().autosw && !isBusy && !isGenerating){
    const last = getChatLastModel(c);
    const ref = resolveModelRef(c.lastModelRef, last);
    if(ref && ref.downloaded && !isRefActive(ref, last)){
      switchToChatModel(c.id);
    }
  }
}
async function deleteChat(id, ev){
  if(ev) ev.stopPropagation();
  const c = chats.find(x => x.id === id);
  if(!c || !confirm('Delete chat "' + c.title + '"?')) return;
  chats = chats.filter(x => x.id !== id);
  saveChats();
  if(activeChatId === id) await startNewChat();
  else renderChatList();
}
async function startNewChat(){
  if(isGenerating) return;
  activeChatId = null;
  history = [];
  chat.innerHTML = '';
  updateChatModelBar();
  renderChatList();
  await fetch('/api/reset', {method:'POST'}).catch(() => {});
}
if(window.innerWidth <= 860) document.getElementById('sidebar').classList.add('hidden');
loadSettings();
loadChats();
refreshInfo();
</script></body></html>)HTML";

inline std::string build_chat_html() {
    std::string html;
    html.reserve(49152);
    html += kChatHtmlHead;
    html += kChatHtmlBody;
    html += kChatHtmlScript1;
    html += kChatHtmlScript2;
    html += kChatHtmlScript3;
    html += kChatHtmlScript4;
    return html;
}

inline std::string fmt_num(double v, int prec) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(prec) << v;
    return os.str();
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

    const std::string html_page = build_chat_html();

    svr.Get("/", [html_page](const httplib::Request&, httplib::Response& res) {
        res.set_content(html_page, "text/html; charset=utf-8");
    });

    svr.Get("/api/info", [&](const httplib::Request&, httplib::Response& res) {
        const HardwareProfile hw = engine.hardware();
        std::ostringstream os;
        {
            std::lock_guard<std::mutex> lock(dl.mu);
            double total_dl_mb = bytes_to_mb(dl.total_downloaded_bytes);
            double total_mb = bytes_to_mb(dl.total_bytes);
            double file_dl_mb = bytes_to_mb(dl.file_downloaded_bytes);
            double file_total_mb = bytes_to_mb(dl.file_total_bytes);
            double pct = (dl.total_bytes > 0)
                ? std::min(100.0, 100.0 * static_cast<double>(dl.total_downloaded_bytes) / static_cast<double>(dl.total_bytes))
                : 0.0;
            if (dl.phase == "loading" || dl.phase == "ready") pct = 100.0;

            os << "{\"version\":\"3.8.1\""
               << ",\"p_cores\":" << hw.p_cores
               << ",\"numa_nodes\":" << hw.numa_nodes
               << ",\"ram_mb\":" << hw.total_ram_mb
               << ",\"loaded\":" << (engine.is_loaded() ? "true" : "false")
               << ",\"kv_q4\":" << (engine.is_kv_q4() ? "true" : "false")
               << ",\"has_neural_draft\":" << (engine.has_neural_draft() ? "true" : "false")
               << ",\"skip_neural_draft\":" << (hw.skip_neural_draft ? "true" : "false")
               << ",\"neural_auto_paused\":" << (engine.neural_auto_paused() ? "true" : "false")
               << ",\"supports_thinking_toggle\":" << (engine.supports_thinking_toggle() ? "true" : "false")
               << ",\"think_start\":\"" << json_escape(engine.think_start_tag()) << "\""
               << ",\"think_end\":\"" << json_escape(engine.think_end_tag()) << "\""
               << ",\"compute_mode\":\"" << compute_mode_name(hw.compute_mode) << "\""
               << ",\"requested_mode\":\"" << compute_mode_name(hw.requested_mode) << "\""
               << ",\"gpu_available\":" << (hw.gpu_available ? "true" : "false")
               << ",\"gpu_backend\":\"" << json_escape(hw.gpu_backend) << "\""
               << ",\"gpu_name\":\"" << json_escape(hw.gpu_name) << "\""
               << ",\"gpu_free_mb\":" << hw.gpu_free_mb
               << ",\"gpu_total_mb\":" << hw.gpu_total_mb
               << ",\"build_gpu_backend\":\"" << json_escape(hw.build_gpu_backend) << "\""
               << ",\"ngl_main\":" << hw.recommended_ngl_main
               << ",\"ngl_draft\":" << hw.recommended_ngl_draft
               << ",\"moe_cpu_override\":" << (hw.use_moe_cpu_override ? "true" : "false")
               << ",\"offload_detail\":\"" << json_escape(hw.offload_detail) << "\""
               << ",\"warning\":\"" << json_escape(hw.warning) << "\""
               << ",\"active_model\":\"" << json_escape(dl.active_model) << "\""
               << ",\"active_preset_id\":\"" << json_escape(dl.active_preset_id) << "\""
               << ",\"active_model_file\":\"" << json_escape(dl.active_model_file) << "\""
               << ",\"status\":\"" << json_escape(dl.status) << "\""
               << ",\"summary\":\"" << json_escape(hw.summary) << "\""
               << ",\"download\":{"
               << "\"busy\":" << (dl.busy ? "true" : "false")
               << ",\"phase\":\"" << json_escape(dl.phase) << "\""
               << ",\"preset_id\":\"" << json_escape(dl.preset_id) << "\""
               << ",\"preset_name\":\"" << json_escape(dl.preset_name) << "\""
               << ",\"current_file\":\"" << json_escape(dl.current_file) << "\""
               << ",\"file_index\":" << dl.file_index
               << ",\"file_count\":" << dl.file_count
               << ",\"file_downloaded_mb\":" << fmt_num(file_dl_mb, 1)
               << ",\"file_total_mb\":" << fmt_num(file_total_mb, 1)
               << ",\"total_downloaded_mb\":" << fmt_num(total_dl_mb, 1)
               << ",\"total_mb\":" << fmt_num(total_mb, 1)
               << ",\"percent\":" << fmt_num(pct, 1)
               << ",\"speed_mbps\":" << fmt_num(dl.speed_mbps, 2)
               << ",\"message\":\"" << json_escape(dl.message) << "\""
               << "},\"presets\":[";
        }
        const auto& presets = get_presets();
        for (size_t i = 0; i < presets.size(); ++i) {
            const auto& p = presets[i];
            const bool has_draft = !p.draft_file.empty();
            const bool main_ok = is_file_complete(p.main_file);
            const bool draft_ok = !has_draft || is_file_complete(p.draft_file);
            const bool all_ok = main_ok && draft_ok;
            uint64_t on_disk = 0;
            on_disk += main_ok ? p.main_bytes : file_size_or_zero(p.main_file + ".part");
            if (has_draft) {
                on_disk += draft_ok ? p.draft_bytes : file_size_or_zero(p.draft_file + ".part");
            }
            if (i > 0) os << ",";
            os << "{\"id\":\"" << json_escape(p.id) << "\""
               << ",\"name\":\"" << json_escape(p.name) << "\""
               << ",\"family\":\"" << json_escape(p.family) << "\""
               << ",\"category\":\"" << json_escape(p.category) << "\""
               << ",\"ram_gb\":" << p.ram_gb
               << ",\"quant\":\"" << json_escape(p.quant) << "\""
               << ",\"draft_label\":\"" << json_escape(p.draft_label) << "\""
               << ",\"main_mb\":" << fmt_num(bytes_to_mb(p.main_bytes), 1)
               << ",\"draft_mb\":" << fmt_num(bytes_to_mb(p.draft_bytes), 1)
               << ",\"total_mb\":" << fmt_num(bytes_to_mb(p.main_bytes + p.draft_bytes), 1)
               << ",\"downloaded\":" << (all_ok ? "true" : "false")
               << ",\"is_latest\":" << (p.is_latest ? "true" : "false")
               << ",\"partial_mb\":" << fmt_num(bytes_to_mb(on_disk), 1)
               << "}";
        }
        os << "],\"local_models\":[";
        auto locals = scan_local_gguf_files();
        for (size_t i = 0; i < locals.size(); ++i) {
            if (i > 0) os << ",";
            os << "{\"file\":\"" << json_escape(locals[i].file) << "\""
               << ",\"mb\":" << fmt_num(bytes_to_mb(locals[i].bytes), 1)
               << "}";
        }
        os << "]}";
        res.set_content(os.str(), "application/json");
    });

    svr.Post("/api/reset", [&](const httplib::Request&, httplib::Response& res) {
        engine.reset_chat();
        res.set_content("{\"ok\":true}", "application/json");
    });

    svr.Post("/api/stop", [&](const httplib::Request&, httplib::Response& res) {
        engine.request_cancel();
        res.set_content("{\"ok\":true}", "application/json");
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
        const size_t first = skip_json_ws(data, 0);
        if (first >= data.size() || data[first] != '[') {
            res.set_content("[]", "application/json; charset=utf-8");
            return;
        }
        res.set_content(data, "application/json; charset=utf-8");
    });

    svr.Post("/api/chats", [&](const httplib::Request& req, httplib::Response& res) {
        constexpr size_t kMaxChatsBytes = 16ULL * 1024ULL * 1024ULL;
        if (req.body.size() > kMaxChatsBytes) {
            res.status = 413;
            res.set_content("{\"ok\":false,\"message\":\"Chat history too large.\"}", "application/json");
            return;
        }
        const size_t first = skip_json_ws(req.body, 0);
        if (first >= req.body.size() || req.body[first] != '[') {
            res.status = 400;
            res.set_content("{\"ok\":false,\"message\":\"Expected JSON array.\"}", "application/json");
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
            res.set_content("{\"ok\":true,\"reloaded\":false,\"message\":\"" + json_escape(msg) + "\"}", "application/json");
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

    svr.Post("/api/load_preset", [&](const httplib::Request& req, httplib::Response& res) {
        const std::string id = req.get_param_value("id");
        const ModelPreset* selected = nullptr;
        for (const auto& p : get_presets()) {
            if (p.id == id) { selected = &p; break; }
        }
        if (!selected) {
            res.set_content("{\"ok\":false,\"message\":\"Unknown model preset.\"}", "application/json");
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
            const bool has_draft = !selected->draft_file.empty();
            dl.busy = true;
            dl.phase = "downloading";
            dl.preset_id = selected->id;
            dl.preset_name = selected->name;
            dl.current_file = std::filesystem::path(selected->main_file).filename().string();
            dl.file_index = 1;
            dl.file_count = has_draft ? 2 : 1;
            dl.file_downloaded_bytes = 0;
            dl.file_total_bytes = selected->main_bytes;
            dl.total_downloaded_bytes = 0;
            dl.total_bytes = selected->main_bytes + selected->draft_bytes;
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
        const bool kv_q4 = (req.get_param_value("kv_q4") == "1");
        const ModelPreset preset = *selected;
        worker = std::thread([&engine, &dl, preset, kv_q4]() {
            const bool has_draft = !preset.draft_file.empty();
            const int file_count = has_draft ? 2 : 1;
            const uint64_t grand_total = preset.main_bytes + preset.draft_bytes;

            bool ok1 = download_file_with_progress(
                preset.main_url, preset.main_file, preset.main_bytes,
                1, file_count, 0ULL, grand_total, dl);
            bool ok2 = true;
            if (ok1 && has_draft) {
                uint64_t main_done = std::max(preset.main_bytes, file_size_or_zero(preset.main_file));
                ok2 = download_file_with_progress(
                    preset.draft_url, preset.draft_file, preset.draft_bytes,
                    2, file_count, main_done, std::max(grand_total, main_done + preset.draft_bytes), dl);
            }

            if (!ok1 || !ok2) {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.busy = false;
                dl.phase = "error";
                dl.speed_mbps = 0.0;
                dl.message = "Download failed (check internet connection / curl). Click Resume to retry.";
                dl.status = dl.message;
                return;
            }

            {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.phase = "loading";
                dl.speed_mbps = 0.0;
                dl.total_downloaded_bytes = dl.total_bytes;
                dl.message = "Loading " + preset.name + " into RAM...";
                dl.status = dl.message;
            }

            if (engine.load(preset.main_file, preset.draft_file, engine.hardware(), 0, true, kv_q4)) {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.busy = false;
                dl.phase = "ready";
                dl.active_model = preset.name;
                dl.active_preset_id = preset.id;
                dl.active_model_file = std::filesystem::path(preset.main_file).filename().string();
                dl.message = "Model loaded and ready!";
                dl.status = "Active: " + preset.name;
            } else {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.busy = false;
                dl.phase = "error";
                dl.active_model.clear();
                dl.active_preset_id.clear();
                dl.active_model_file.clear();
                const std::string err = engine.last_error();
                dl.message = err.empty() ? "Failed to load model into RAM (check available memory)." : err;
                dl.status = dl.message;
            }
        });

        res.set_content("{\"ok\":true,\"started\":true,\"message\":\"Download started...\"}", "application/json");
    });

    svr.Post("/api/load_local", [&](const httplib::Request& req, httplib::Response& res) {
        const std::string file = req.get_param_value("file");
        const bool kv_q4 = (req.get_param_value("kv_q4") == "1");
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
            dl.message = "Loading " + file + " into RAM...";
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
        worker = std::thread([&engine, &dl, full_path, file, kv_q4]() {
            if (engine.load(full_path, "", engine.hardware(), 0, true, kv_q4)) {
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
                dl.message = err.empty() ? "Failed to load local model into RAM." : err;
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
            const ModelPreset* selected = nullptr;
            for (const auto& p : get_presets()) {
                if (p.id == id) { selected = &p; break; }
            }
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
            res.set_content("{\"ok\":true,\"message\":\"Deleted " + json_escape(selected->name) + ".\"}", "application/json");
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
            res.set_content("{\"ok\":true,\"message\":\"Deleted " + json_escape(file) + ".\"}", "application/json");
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
        auto messages = extract_messages(req.body);
        if (messages.empty()) {
            res.status = 400;
            res.set_content("{\"error\":\"Missing messages\"}", "application/json");
            return;
        }

        GenerationConfig cfg;
        cfg.conf_threshold = conf_threshold;
        cfg.max_tokens = std::clamp(static_cast<int>(extract_json_number(req.body, "max_tokens", 1024.0)), 1, 4096);
        cfg.temperature = std::clamp(static_cast<float>(extract_json_number(req.body, "temperature", 0.0)), 0.0f, 2.0f);
        cfg.top_p = std::clamp(static_cast<float>(extract_json_number(req.body, "top_p", 0.90)), 0.05f, 1.0f);
        const bool stream = extract_json_bool(req.body, "stream", true);
        const std::string dm = extract_json_string(req.body, "draft_mode", "auto");
        if (dm == "ngram") cfg.draft_mode = DraftMode::NgramOnly;
        else if (dm == "neural") cfg.draft_mode = DraftMode::Neural;
        else if (dm == "off") cfg.draft_mode = DraftMode::Off;
        else cfg.draft_mode = DraftMode::Auto;

        QualityPreset quality = QualityPreset::Balanced;
        const std::string qstr = extract_json_string(req.body, "quality", "balanced");
        parse_quality(qstr, quality);
        apply_quality(cfg, quality);

        const std::string cm_str = extract_json_string(req.body, "compute_mode", "");
        ComputeMode req_cm = ComputeMode::HYBRID_AUTO;
        if (!cm_str.empty() && parse_compute_mode(cm_str, req_cm)) {
            const HardwareProfile cur_hw = engine.hardware();
            if (req_cm != cur_hw.requested_mode) {
                const auto nhw = make_mode_hw(req_cm);
                // Skip reload when effective mode is unchanged (e.g. hybrid vs cpu on a CPU-only host).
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
                        res.set_content("{\"error\":\"" + json_escape(err.empty() ? "Failed to switch compute mode." : err) + "\"}", "application/json");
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
            std::ostringstream os;
            os << "{\"id\":\"chatcmpl-pcore\",\"object\":\"chat.completion\",\"model\":\"local\","
               << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
               << json_escape(full_text) << "\"},\"finish_reason\":\"stop\"}],"
               << "\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
               << ",\"completion_tokens\":" << stats.tokens_generated
               << ",\"total_tokens\":" << (stats.prompt_tokens + stats.tokens_generated) << "},"
               << "\"pcore_stats\":{\"tokens\":" << stats.tokens_generated
               << ",\"tok_per_sec\":" << fmt_num(stats.tok_per_sec, 2)
               << ",\"ram_passes\":" << stats.ram_passes
               << ",\"draft_hits\":" << stats.draft_hits
               << ",\"draft_proposed\":" << stats.draft_proposed
               << ",\"auto_paused\":" << (stats.neural_auto_paused ? "true" : "false")
               << ",\"cancelled\":" << (stats.cancelled ? "true" : "false")
               << ",\"quality\":\"" << active_q << "\""
               << ",\"compute_mode\":\"" << active_cm << "\"}}";
            res.set_content(os.str(), "application/json");
            return;
        }

        res.set_chunked_content_provider("text/event-stream",
            [&engine, messages, cfg, active_q, active_cm](size_t, httplib::DataSink& sink) {
                auto stats = engine.generate_chat(messages, cfg, [&](const std::string& piece) {
                    if (!sink.is_writable()) {
                        engine.request_cancel();
                        return;
                    }
                    std::string chunk = "data: {\"choices\":[{\"delta\":{\"content\":\""
                                      + json_escape(piece) + "\"}}]}\n\n";
                    if (!sink.write(chunk.data(), chunk.size())) {
                        engine.request_cancel();
                    }
                });
                if (sink.is_writable()) {
                    std::ostringstream st;
                    st << "data: {\"choices\":[],\"pcore_stats\":{"
                       << "\"tokens\":" << stats.tokens_generated
                       << ",\"tok_per_sec\":" << fmt_num(stats.tok_per_sec, 2)
                       << ",\"ram_passes\":" << stats.ram_passes
                       << ",\"draft_hits\":" << stats.draft_hits
                       << ",\"draft_proposed\":" << stats.draft_proposed
                       << ",\"auto_paused\":" << (stats.neural_auto_paused ? "true" : "false")
                       << ",\"cancelled\":" << (stats.cancelled ? "true" : "false")
                       << ",\"quality\":\"" << active_q << "\""
                       << ",\"compute_mode\":\"" << active_cm << "\""
                       << "}}\n\n";
                    const std::string s = st.str();
                    sink.write(s.data(), s.size());
                    const std::string done = "data: [DONE]\n\n";
                    sink.write(done.data(), done.size());
                }
                sink.done();
                return true;
            });
    });

    std::cout << "\n===========================================================\n";
    std::cout << "  pcore-infer v3.8.1 ready!\n";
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
