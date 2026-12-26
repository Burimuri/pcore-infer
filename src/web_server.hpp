#pragma once
#include "engine_core.hpp"
#include <httplib.h>
#include <algorithm>
#include <atomic>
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
<title>pcore-infer v3.0 — Local AI</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;background:#0d1117;color:#e6edf3;font-family:system-ui,-apple-system,Segoe UI,sans-serif;display:flex;flex-direction:column;height:100vh}
  header{padding:12px 20px;background:#161b22;border-bottom:1px solid #30363d;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
  .hdr-left{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
  .badge{font-size:12px;background:#238636;color:#fff;padding:4px 10px;border-radius:12px}
  .badge-dim{font-size:12px;background:#21262d;border:1px solid #30363d;color:#c9d1d9;padding:3px 9px;border-radius:12px}
  .btn-sec{background:#21262d;color:#e6edf3;border:1px solid #30363d;padding:6px 12px;border-radius:6px;cursor:pointer;font-size:13px}
  .btn-sec:hover{background:#30363d}
  #setup{padding:20px;max-width:960px;width:calc(100% - 32px);margin:18px auto;background:#161b22;border:1px solid #30363d;border-radius:12px;display:none;max-height:76vh;overflow-y:auto}
  .setup-hdr{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px}
  .setup-hdr h3{margin:0;font-size:18px}
  .search{padding:8px 12px;border-radius:8px;border:1px solid #30363d;background:#0d1117;color:#e6edf3;font-size:14px;min-width:220px}
  .filters{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}
  .chip{background:#21262d;color:#c9d1d9;border:1px solid #30363d;padding:5px 12px;border-radius:999px;font-size:12px;cursor:pointer}
  .chip.active{background:#1f6feb;border-color:#1f6feb;color:#fff}
  #progress-box{display:none;background:#0d1117;border:1px solid #1f6feb;border-radius:10px;padding:14px;margin-bottom:14px}
  #progress-box.error{border-color:#f85149}
  #progress-box.ready{border-color:#238636}
  .prog-top{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:13px;margin-bottom:8px}
  .prog-track{height:10px;background:#21262d;border-radius:999px;overflow:hidden}
  .prog-fill{height:100%;width:0%;background:linear-gradient(90deg,#1f6feb,#3fb950);transition:width .25s ease}
  .prog-meta{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:12px;color:#8b949e;margin-top:8px}
  #presets{display:grid;grid-template-columns:repeat(auto-fill,minmax(390px,1fr));gap:10px}
  .preset{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:12px 14px;background:#0d1117;border:1px solid #30363d;border-radius:10px}
  .preset.downloaded{border-color:#2ea043}
  .p-info{min-width:0}
  .p-title{font-weight:600;font-size:14px;margin-bottom:5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .p-tags{display:flex;gap:6px;flex-wrap:wrap;font-size:11px;color:#8b949e;align-items:center}
  .tag{background:#21262d;border:1px solid #30363d;padding:1px 7px;border-radius:6px;color:#c9d1d9}
  .tag-cat{background:#1f2d3d;border-color:#2c4d75;color:#79c0ff}
  .tag-new{background:#2d1f47;border-color:#8957e5;color:#d2a8ff;font-weight:600}
  .tag-ok{background:#122d1b;border-color:#238636;color:#3fb950}
  .p-size{margin-top:6px;font-size:12px;color:#8b949e}
  .p-btn{padding:8px 13px;border-radius:8px;border:none;background:#238636;color:#fff;font-weight:600;font-size:12px;cursor:pointer;white-space:nowrap}
  .p-btn:hover{background:#2ea043}
  .p-btn.resume{background:#1f6feb}
  .p-btn:disabled{opacity:.5;cursor:not-allowed}
  #chat{flex:1;overflow-y:auto;padding:20px;max-width:960px;width:100%;margin:0 auto}
  .msg{margin-bottom:16px;padding:12px 16px;border-radius:10px;white-space:pre-wrap;line-height:1.5}
  .user{background:#1f6feb;margin-left:15%}
  .bot{background:#161b22;border:1px solid #30363d;margin-right:10%}
  .stats{font-size:12px;color:#8b949e;margin-top:6px}
  form{display:flex;gap:10px;padding:14px 20px;background:#161b22;border-top:1px solid #30363d;max-width:960px;width:100%;margin:0 auto}
  input#inp{flex:1;padding:12px;border-radius:8px;border:1px solid #30363d;background:#0d1117;color:#fff;font-size:15px}
  button.send{padding:12px 22px;border-radius:8px;border:none;background:#238636;color:#fff;font-weight:600;cursor:pointer}
  button.send:hover{background:#2ea043}
</style>
</head>
)HTML";

static const char* kChatHtmlBody = R"HTML(<body>
<header>
  <div class="hdr-left">
    <strong>&#9889; pcore-infer v3.0</strong>
    <span class="badge" id="hw">Loading...</span>
    <span class="badge-dim" id="active-model">No model loaded</span>
  </div>
  <div>
    <button class="btn-sec" onclick="newChat()">+ New Chat</button>
    <button class="btn-sec" onclick="toggleSetup()">Models</button>
  </div>
</header>
<div id="setup">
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
<div id="chat"></div>
<form id="f"><input id="inp" placeholder="Type a message..." autocomplete="off"/><button class="send">Send</button></form>
)HTML";

static const char* kChatHtmlScript = R"HTML(<script>
let history = [];
let allPresets = [];
let activeCategory = 'All';
let isBusy = false;
let pollTimer = null;
const categories = ['All','Latest','Fast','Balanced','Large','Coding','Reasoning','MoE','Downloaded'];
const chat = document.getElementById('chat');
const inp = document.getElementById('inp');
const setup = document.getElementById('setup');

function fmtMB(mb){
  if(mb >= 1024) return `${mb.toFixed(1)} MB (${(mb/1024).toFixed(2)} GB)`;
  return `${mb.toFixed(1)} MB`;
}
function fmtETA(remMB, speed){
  if(!speed || speed < 0.05 || remMB <= 0) return '';
  const sec = Math.round(remMB / speed);
  if(sec < 60) return `ETA ~${sec}s`;
  const m = Math.floor(sec / 60), s = sec % 60;
  return `ETA ~${m}m ${s}s`;
}
function esc(s){
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
function renderFilters(){
  document.getElementById('filters').innerHTML = categories.map(c =>
    `<button class="chip ${activeCategory===c?'active':''}" onclick="setCat('${c}')">${c}</button>`
  ).join('');
}
function setCat(c){ activeCategory = c; renderFilters(); renderPresets(); }

function renderPresets(){
  const q = (document.getElementById('search').value || '').trim().toLowerCase();
  const list = allPresets.filter(p => {
    if(activeCategory === 'Downloaded' && !p.downloaded) return false;
    if(activeCategory === 'Latest' && !p.is_latest) return false;
    if(activeCategory !== 'All' && activeCategory !== 'Downloaded' && activeCategory !== 'Latest' && p.category !== activeCategory) return false;
    if(q && !(p.name.toLowerCase().includes(q) || (p.family||'').toLowerCase().includes(q) || p.category.toLowerCase().includes(q) || p.draft_label.toLowerCase().includes(q))) return false;
    return true;
  });
  const pBox = document.getElementById('presets');
  if(!list.length){ pBox.innerHTML = '<p style="color:#8b949e;font-size:13px">No matching models.</p>'; return; }
  pBox.innerHTML = list.map(p => {
    const sizeTxt = p.draft_mb > 0
      ? `Main: ${fmtMB(p.main_mb)} &middot; Draft: ${fmtMB(p.draft_mb)} &middot; Total: ${fmtMB(p.total_mb)}`
      : `Download: ${fmtMB(p.total_mb)}`;
    const hasPartial = !p.downloaded && p.partial_mb > 0.5;
    const btnCls = hasPartial ? 'p-btn resume' : 'p-btn';
    const btnLabel = p.downloaded ? 'Load' : (hasPartial ? `Resume (${p.partial_mb.toFixed(0)} MB)` : `Download (${p.total_mb.toFixed(0)} MB)`);
    const newTag = p.is_latest ? '<span class="tag tag-new">NEW</span>' : '';
    const dlTag = p.downloaded ? '<span class="tag tag-ok">Downloaded</span>' : '';
    const extraInfo = hasPartial ? ` &middot; On disk: ${p.partial_mb.toFixed(1)} MB / ${p.total_mb.toFixed(1)} MB` : '';
    return `<div class="preset ${p.downloaded?'downloaded':''}">
      <div class="p-info">
        <div class="p-title" title="${esc(p.name)}">${esc(p.name)}</div>
        <div class="p-tags">
          ${newTag}
          <span class="tag tag-cat">${esc(p.category)}</span>
          <span class="tag">${p.ram_gb} GB RAM</span>
          <span class="tag">${esc(p.quant)}</span>
          <span class="tag">${esc(p.draft_label)}</span>
          ${dlTag}
        </div>
        <div class="p-size">${sizeTxt}${extraInfo}</div>
      </div>
      <button class="${btnCls}" ${isBusy?'disabled':''} onclick="loadPreset('${esc(p.id)}')">${btnLabel}</button>
    </div>`;
  }).join('');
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
  document.getElementById('prog-mb').textContent =
    `${(dl.total_downloaded_mb||0).toFixed(1)} MB / ${(dl.total_mb||0).toFixed(1)} MB downloaded`;
  document.getElementById('prog-speed').textContent =
    dl.speed_mbps > 0.01 ? `${dl.speed_mbps.toFixed(1)} MB/s` : '';
  document.getElementById('prog-file').textContent =
    dl.file_count > 0 && dl.current_file
      ? `File ${dl.file_index}/${dl.file_count}: ${dl.current_file} (${(dl.file_downloaded_mb||0).toFixed(1)} / ${(dl.file_total_mb||0).toFixed(1)} MB)`
      : (dl.message || '');
  const rem = Math.max(0, (dl.total_mb || 0) - (dl.total_downloaded_mb || 0));
  document.getElementById('prog-eta').textContent =
    dl.phase === 'downloading' ? fmtETA(rem, dl.speed_mbps) : '';
}

async function refreshInfo(){
  const d = await fetch('/api/info').then(r => r.json());
  document.getElementById('hw').textContent = d.summary + ' | ' + d.p_cores + ' P-Cores | ' + (d.ram_mb/1024).toFixed(0) + ' GB RAM';
  document.getElementById('active-model').textContent = d.loaded ? ('Active: ' + (d.active_model || 'Local model')) : 'No model loaded';
  document.getElementById('dl-status').textContent = d.status || '';
  isBusy = !!(d.download && d.download.busy);
  allPresets = d.presets || [];
  if(!d.loaded) setup.style.display = 'block';
  updateProgress(d.download);
  renderFilters();
  renderPresets();
  if(isBusy && !pollTimer){
    pollTimer = setInterval(refreshInfo, 500);
  } else if(!isBusy && pollTimer){
    clearInterval(pollTimer);
    pollTimer = null;
    if(d.download && d.download.phase === 'ready' && d.loaded){
      setTimeout(() => { if(!isBusy) setup.style.display = 'none'; }, 1200);
    }
  }
}

function toggleSetup(){ setup.style.display = (setup.style.display === 'block') ? 'none' : 'block'; }
async function newChat(){ history = []; chat.innerHTML = ''; await fetch('/api/reset', {method:'POST'}); }
async function loadPreset(id){
  if(isBusy) return;
  const r = await fetch('/api/load_preset?id=' + encodeURIComponent(id), {method:'POST'}).then(x => x.json());
  document.getElementById('dl-status').textContent = r.message || '';
  if(r.ok){ refreshInfo(); }
}

document.getElementById('f').onsubmit = async (e) => {
  e.preventDefault();
  const q = inp.value.trim();
  if(!q) return;
  inp.value = '';
  history.push({role:'user', content:q});
  chat.innerHTML += `<div class="msg user">${esc(q)}</div>`;
  const bot = document.createElement('div');
  bot.className = 'msg bot';
  chat.appendChild(bot);
  const t0 = performance.now();
  let toks = 0, full = '';
  const res = await fetch('/v1/chat/completions', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({model:'local', stream:true, messages:history})
  });
  if(!res.ok){
    const err = await res.text();
    bot.textContent = 'Error: ' + err;
    return;
  }
  const reader = res.body.getReader(), dec = new TextDecoder();
  while(true){
    const {done, value} = await reader.read();
    if(done) break;
    for(const line of dec.decode(value).split('\n')){
      if(!line.startsWith('data: ') || line.includes('[DONE]')) continue;
      try {
        const j = JSON.parse(line.slice(6));
        const c = j.choices?.[0]?.delta?.content || '';
        if(c){ toks++; full += c; bot.textContent = full; chat.scrollTop = chat.scrollHeight; }
      } catch {}
    }
  }
  history.push({role:'assistant', content:full});
  const sec = (performance.now() - t0) / 1000;
  bot.innerHTML += `<div class="stats">&#9889; ${(toks / Math.max(sec, 0.01)).toFixed(1)} tok/s (${toks} tokens in ${sec.toFixed(1)}s)</div>`;
};
refreshInfo();
</script></body></html>)HTML";

inline std::string build_chat_html() {
    std::string html;
    html.reserve(16384);
    html += kChatHtmlHead;
    html += kChatHtmlBody;
    html += kChatHtmlScript;
    return html;
}

inline std::string fmt_num(double v, int prec) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(prec) << v;
    return os.str();
}

inline void start_web_server(InferenceEngine& engine, int port, float conf_threshold) {
    httplib::Server svr;
    DownloadState dl;
    std::thread worker;
    std::mutex worker_mu;

    if (engine.is_loaded()) {
        std::lock_guard<std::mutex> lock(dl.mu);
        dl.active_model = std::filesystem::path(engine.model_name()).filename().string();
        dl.status = "Ready: " + dl.active_model;
        dl.message = dl.status;
    }

    const std::string html_page = build_chat_html();

    svr.Get("/", [html_page](const httplib::Request&, httplib::Response& res) {
        res.set_content(html_page, "text/html; charset=utf-8");
    });

    svr.Get("/api/info", [&](const httplib::Request&, httplib::Response& res) {
        const auto& hw = engine.hardware();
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

            os << "{\"p_cores\":" << hw.p_cores
               << ",\"ram_mb\":" << hw.total_ram_mb
               << ",\"loaded\":" << (engine.is_loaded() ? "true" : "false")
               << ",\"active_model\":\"" << json_escape(dl.active_model) << "\""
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
        os << "]}";
        res.set_content(os.str(), "application/json");
    });

    svr.Post("/api/reset", [&](const httplib::Request&, httplib::Response& res) {
        engine.reset_chat();
        res.set_content("{\"ok\":true}", "application/json");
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
        const ModelPreset preset = *selected;
        worker = std::thread([&engine, &dl, preset]() {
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

            if (engine.load(preset.main_file, preset.draft_file, engine.hardware(), 0, true)) {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.busy = false;
                dl.phase = "ready";
                dl.active_model = preset.name;
                dl.message = "Model loaded and ready!";
                dl.status = "Active: " + preset.name;
            } else {
                std::lock_guard<std::mutex> lock(dl.mu);
                dl.busy = false;
                dl.phase = "error";
                dl.message = "Failed to load model into RAM (check available memory).";
                dl.status = dl.message;
            }
        });

        res.set_content("{\"ok\":true,\"started\":true,\"message\":\"Download started...\"}", "application/json");
    });

    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content("{\"object\":\"list\",\"data\":[{\"id\":\"local\",\"object\":\"model\"}]}", "application/json");
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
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

        res.set_chunked_content_provider("text/event-stream",
            [&engine, messages, conf_threshold](size_t, httplib::DataSink& sink) {
                engine.generate_chat(messages, 512, conf_threshold, false, [&](const std::string& piece) {
                    std::string chunk = "data: {\"choices\":[{\"delta\":{\"content\":\""
                                      + json_escape(piece) + "\"}}]}\n\n";
                    sink.write(chunk.data(), chunk.size());
                });
                const std::string done = "data: [DONE]\n\n";
                sink.write(done.data(), done.size());
                sink.done();
                return true;
            });
    });

    std::cout << "\n===========================================================\n";
    std::cout << "  pcore-infer v3.0 ready!\n";
    std::cout << "  Browser UI : http://localhost:" << port << "\n";
    std::cout << "  OpenAI API : http://localhost:" << port << "/v1\n";
    std::cout << "===========================================================\n";
    svr.listen("127.0.0.1", port);

    std::lock_guard<std::mutex> wlock(worker_mu);
    if (worker.joinable()) worker.join();
}

} // namespace pcore
