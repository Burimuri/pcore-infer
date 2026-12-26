#include "engine_core.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Chat = std::vector<pcore::ChatMessage>;

struct BenchConfig {
    std::string main_path;
    std::string draft_path;
    std::string label;
    int tokens = 96;
    int reps = 3;
    int ctx = 2048;
    float conf = 0.60f;
    bool strict_exact = false;
    pcore::ComputeMode mode = pcore::ComputeMode::CPU_ONLY;
};

struct Run {
    pcore::GenerationStats stats{};
    std::vector<llama_token> ids;
    std::string text;
    double ttft_ms = 0.0;
    double decode_tps = 0.0;
    double accept_pct = 0.0;
    size_t match_prefix = 0;
};

struct SummaryRow {
    int mode = 0;
    int scenario = 0;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int new_tokens = 0;
    double ttft_ms = 0.0;
    double decode_tps = 0.0;
    double proposed = 0.0;
    double hits = 0.0;
    double accept_pct = 0.0;
    size_t min_match = 0;
    size_t match_total = 0;
};

void print_usage() {
    std::cerr << "Usage: pcore-chat-bench <main.gguf> <draft.gguf> "
                 "[--tokens N] [--reps R] [--ctx C] [--conf F] [--mode cpu|hybrid|gpu] "
                 "[--label NAME] [--strict-exact]\n";
}

int parse_int_arg(const char* flag, const char* value, int min_val) {
    try {
        size_t idx = 0;
        std::string s(value);
        int parsed = std::stoi(s, &idx);
        if (idx != s.size() || parsed < min_val) throw std::invalid_argument("range");
        return parsed;
    } catch (...) {
        throw std::invalid_argument(std::string("Invalid value for ") + flag + ": " + value);
    }
}

float parse_float_arg(const char* flag, const char* value, float min_val, float max_val) {
    try {
        size_t idx = 0;
        std::string s(value);
        float parsed = std::stof(s, &idx);
        if (idx != s.size() || !std::isfinite(parsed) || parsed < min_val || parsed > max_val)
            throw std::invalid_argument("range");
        return parsed;
    } catch (...) {
        throw std::invalid_argument(std::string("Invalid value for ") + flag + ": " + value);
    }
}

BenchConfig parse_args(int argc, char** argv) {
    BenchConfig cfg;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if (arg == "--tokens") {
            cfg.tokens = parse_int_arg("--tokens", need_val("--tokens"), 2);
        } else if (arg == "--reps") {
            cfg.reps = parse_int_arg("--reps", need_val("--reps"), 1);
        } else if (arg == "--ctx") {
            cfg.ctx = parse_int_arg("--ctx", need_val("--ctx"), 512);
        } else if (arg == "--conf") {
            cfg.conf = parse_float_arg("--conf", need_val("--conf"), 0.0f, 1.0f);
        } else if (arg == "--mode") {
            const std::string mv = need_val("--mode");
            if (!pcore::parse_compute_mode(mv, cfg.mode)) {
                throw std::invalid_argument("Invalid value for --mode: " + mv + " (expected cpu, hybrid, or gpu)");
            }
        } else if (arg == "--label") {
            cfg.label = need_val("--label");
        } else if (arg == "--strict-exact") {
            cfg.strict_exact = true;
        } else if (arg == "-h" || arg == "--help") {
            throw std::runtime_error("HELP");
        } else if (!arg.empty() && arg[0] == '-') {
            throw std::invalid_argument("Unknown option: " + arg);
        } else {
            positional.push_back(std::move(arg));
        }
    }
    if (positional.size() != 2) {
        throw std::invalid_argument("Expected exactly two positional arguments: <main.gguf> <draft.gguf>");
    }
    cfg.main_path = positional[0];
    cfg.draft_path = positional[1];
    return cfg;
}

size_t common_prefix_len(const std::vector<llama_token>& a, const std::vector<llama_token>& b) {
    size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    size_t mid = values.size() / 2;
    if (values.size() % 2 == 1) return values[mid];
    return 0.5 * (values[mid - 1] + values[mid]);
}

Run run_chat(pcore::InferenceEngine& engine, const Chat& chat, int limit, float conf) {
    Run r;
    auto start = Clock::now(), first = start, last = start;
    r.stats = engine.generate_chat(chat, limit, conf, false, [&](const std::string& piece) {
        last = Clock::now();
        if (r.ids.empty()) first = last;
        r.text += piece;
    }, &r.ids);
    if (r.ids.empty()) throw std::runtime_error("No output tokens generated");
    r.ttft_ms = std::chrono::duration<double, std::milli>(first - start).count();
    r.decode_tps = r.ids.size() < 2 ? 0.0
        : static_cast<double>(r.ids.size() - 1) / std::chrono::duration<double>(last - first).count();
    r.accept_pct = r.stats.draft_proposed > 0
        ? (100.0 * static_cast<double>(r.stats.draft_hits) / static_cast<double>(r.stats.draft_proposed))
        : 0.0;
    return r;
}

std::string fmt_fixed(double val, int prec) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << val;
    return oss.str();
}
} // namespace

int main(int argc, char** argv) try {
    BenchConfig cfg;
    try {
        cfg = parse_args(argc, argv);
    } catch (const std::exception& e) {
        if (std::string(e.what()) != "HELP") std::cerr << "Error: " << e.what() << '\n';
        print_usage();
        return 2;
    }

    auto hw = pcore::HardwareAuto::detect(cfg.mode);
    CpuTopology::pin_process_to_p_cores();

    uint64_t vram_free_before = 0;
    uint64_t vram_total_mb = 0;
    uint64_t max_vram_used_mb = 0;
    int reported_ngl_main = 0;
    int reported_ngl_draft = 0;
    const bool measure_vram = (hw.compute_mode != pcore::ComputeMode::CPU_ONLY);
    if (measure_vram) {
        pcore::HardwareProfile probe = hw;
        pcore::HardwareAuto::probe_gpu(probe);
        vram_free_before = probe.gpu_free_mb;
        vram_total_mb = probe.gpu_total_mb;
    }

    const Chat text_chat{
        {"user", "Explain in concise paragraphs how CPU cache hierarchies (L1, L2, L3) and DDR5 memory bandwidth affect local LLM token generation speed."}
    };

    const Chat code_chat{
        {"user",
         "Refactor the following C++ function into clean, bounds-checked C++20 while preserving the exact struct name `KvPair`, function name `parse_key_values`, and all edge-case behavior (skipping empty lines, trimming whitespace around keys and values, ignoring lines starting with '#', and keeping '=' inside values). Return only the refactored code.\n\n"
         "```cpp\n"
         "#include <cstring>\n"
         "#include <string>\n"
         "#include <vector>\n\n"
         "struct KvPair {\n"
         "    std::string key;\n"
         "    std::string value;\n"
         "};\n\n"
         "std::vector<KvPair> parse_key_values(const char* src, size_t len) {\n"
         "    std::vector<KvPair> out;\n"
         "    size_t i = 0;\n"
         "    while (i < len) {\n"
         "        size_t start = i;\n"
         "        while (i < len && src[i] != '\\n') ++i;\n"
         "        size_t end = i;\n"
         "        if (i < len && src[i] == '\\n') ++i;\n"
         "        while (start < end && (src[start] == ' ' || src[start] == '\\t' || src[start] == '\\r')) ++start;\n"
         "        while (end > start && (src[end - 1] == ' ' || src[end - 1] == '\\t' || src[end - 1] == '\\r')) --end;\n"
         "        if (start >= end || src[start] == '#') continue;\n"
         "        size_t eq = start;\n"
         "        while (eq < end && src[eq] != '=') ++eq;\n"
         "        if (eq == end) continue;\n"
         "        size_t k_end = eq;\n"
         "        while (k_end > start && (src[k_end - 1] == ' ' || src[k_end - 1] == '\\t')) --k_end;\n"
         "        size_t v_start = eq + 1;\n"
         "        while (v_start < end && (src[v_start] == ' ' || src[v_start] == '\\t')) ++v_start;\n"
         "        KvPair p;\n"
         "        p.key.assign(src + start, k_end - start);\n"
         "        p.value.assign(src + v_start, end - v_start);\n"
         "        out.push_back(p);\n"
         "    }\n"
         "    return out;\n"
         "}\n"
         "```"}
    };

    std::string paragraph;
    for (int i = 1; i <= 12; ++i)
        paragraph += "Record " + std::to_string(i) + ": a red bicycle arrived at the station.\n";
    const Chat history{{"user", paragraph + "What color were the bicycles?"}};

    constexpr int kModes = 3;
    constexpr int kScenarios = 3;
    const char* mode_labels[kModes] = {"off", "ngram", "ngram+neural"};
    const char* scenario_labels[kScenarios] = {"text", "code", "follow"};

    std::array<std::vector<llama_token>, kScenarios> reference;
    std::array<std::array<std::vector<Run>, kScenarios>, kModes> all_runs;

    std::cout << "CPU threads=" << hw.p_cores
              << ", draft_threads=" << hw.draft_threads
              << ", ctx=" << cfg.ctx
              << ", tokens=" << cfg.tokens
              << ", reps=" << cfg.reps
              << ", conf=" << fmt_fixed(cfg.conf, 2)
              << ", compute=" << pcore::compute_mode_name(hw.compute_mode) << '\n'
              << "mode,scenario,rep,prompt,cached,new,ttft_ms,decode_tok_s,passes,proposed,hits,accept_pct,greedy_match\n";

    for (int mode = 0; mode < kModes; ++mode) {
        pcore::InferenceEngine engine;
        if (!engine.load(cfg.main_path, mode == 2 ? cfg.draft_path : "", hw, cfg.ctx, mode != 0, false, false) ||
            (mode == 2 && !engine.has_neural_draft())) {
            throw std::runtime_error("Failed to load main/draft model (check matching tokenizer/vocab)");
        }
        if (measure_vram) {
            pcore::HardwareProfile after = hw;
            pcore::HardwareAuto::probe_gpu(after);
            const uint64_t used = (vram_free_before > after.gpu_free_mb) ? (vram_free_before - after.gpu_free_mb) : 0ULL;
            max_vram_used_mb = (std::max)(max_vram_used_mb, used);
            vram_total_mb = (std::max)(vram_total_mb, after.gpu_total_mb);
        }
        if (mode == 2) {
            const pcore::HardwareProfile loaded = engine.hardware();
            reported_ngl_main = loaded.recommended_ngl_main;
            reported_ngl_draft = loaded.recommended_ngl_draft;
        }
        run_chat(engine, {{"user", "Count to ten."}}, 4, cfg.conf); // warm weights; never reuse prefix

        for (int rep = 1; rep <= cfg.reps; ++rep) {
            engine.reset_chat();
            Run text_run = run_chat(engine, text_chat, cfg.tokens, cfg.conf);

            engine.reset_chat();
            Run code_run = run_chat(engine, code_chat, cfg.tokens, cfg.conf);

            engine.reset_chat();
            Run initial = run_chat(engine, history, 1, cfg.conf);
            Chat follow = history;
            follow.push_back({"assistant", initial.text});
            follow.push_back({"user", "List the record numbers and colors, one per line."});
            Run cached = run_chat(engine, follow, std::min(cfg.tokens, 64), cfg.conf);

            if (cached.stats.cached_prefix_tokens != initial.stats.prompt_tokens) {
                throw std::runtime_error("KV cache after 1 output token does not match evaluated prompt");
            }
            if (rep == 1) {
                engine.reset_chat();
                Run uncached = run_chat(engine, follow, std::min(cfg.tokens, 64), cfg.conf);
                size_t cache_prefix = common_prefix_len(uncached.ids, cached.ids);
                if (cached.ids != uncached.ids) {
                    if (cfg.strict_exact) {
                        throw std::runtime_error("KV prefix cache changed greedy token IDs");
                    }
                    std::cerr << "[info] follow cache vs uncached matched prefix "
                              << cache_prefix << '/' << cached.ids.size()
                              << " tokens (batch-size FP rounding)\n";
                }
            }

            Run* cases[kScenarios] = {&text_run, &code_run, &cached};
            for (int sc = 0; sc < kScenarios; ++sc) {
                auto& r = *cases[sc];
                if (r.ids.size() < 2) {
                    throw std::runtime_error(std::string("Too few output tokens for throughput in scenario ") + scenario_labels[sc]);
                }
                if (mode == 0 && rep == 1) {
                    reference[sc] = r.ids;
                    r.match_prefix = r.ids.size();
                } else {
                    r.match_prefix = common_prefix_len(r.ids, reference[sc]);
                    if (cfg.strict_exact && r.ids != reference[sc]) {
                        throw std::runtime_error(std::string("Greedy token ID mismatch in mode ") + mode_labels[mode] +
                                                 ", scenario " + scenario_labels[sc]);
                    }
                }
                all_runs[mode][sc].push_back(r);
                std::cout << mode_labels[mode] << ',' << scenario_labels[sc] << ',' << rep << ','
                          << r.stats.prompt_tokens << ',' << r.stats.cached_prefix_tokens << ',' << r.ids.size() << ','
                          << fmt_fixed(r.ttft_ms, 2) << ',' << fmt_fixed(r.decode_tps, 2) << ','
                          << r.stats.ram_passes << ',' << r.stats.draft_proposed << ',' << r.stats.draft_hits << ','
                          << fmt_fixed(r.accept_pct, 1) << ','
                          << r.match_prefix << '/' << reference[sc].size() << std::endl;
            }
        }
    }

    std::array<std::array<SummaryRow, kScenarios>, kModes> summary{};
    for (int mode = 0; mode < kModes; ++mode) {
        for (int sc = 0; sc < kScenarios; ++sc) {
            std::vector<double> ttfts, tps, props, hits, accs;
            size_t min_match = reference[sc].size();
            for (const auto& r : all_runs[mode][sc]) {
                ttfts.push_back(r.ttft_ms);
                tps.push_back(r.decode_tps);
                props.push_back(static_cast<double>(r.stats.draft_proposed));
                hits.push_back(static_cast<double>(r.stats.draft_hits));
                accs.push_back(r.accept_pct);
                min_match = std::min(min_match, r.match_prefix);
            }
            auto& row = summary[mode][sc];
            row.mode = mode;
            row.scenario = sc;
            row.prompt_tokens = all_runs[mode][sc].front().stats.prompt_tokens;
            row.cached_tokens = all_runs[mode][sc].front().stats.cached_prefix_tokens;
            row.new_tokens = static_cast<int>(all_runs[mode][sc].front().ids.size());
            row.ttft_ms = median(std::move(ttfts));
            row.decode_tps = median(std::move(tps));
            row.proposed = median(std::move(props));
            row.hits = median(std::move(hits));
            row.accept_pct = median(std::move(accs));
            row.min_match = min_match;
            row.match_total = reference[sc].size();
        }
    }

    std::cout << "VRAM," << pcore::compute_mode_name(hw.compute_mode)
              << ',' << max_vram_used_mb
              << ',' << vram_total_mb
              << ',' << reported_ngl_main
              << ',' << reported_ngl_draft << '\n';
    for (int mode = 0; mode < kModes; ++mode) {
        for (int sc = 0; sc < kScenarios; ++sc) {
            const auto& row = summary[mode][sc];
            std::cout << "SUMMARY," << mode_labels[mode]
                      << ',' << scenario_labels[sc]
                      << ',' << fmt_fixed(row.ttft_ms, 2)
                      << ',' << fmt_fixed(row.decode_tps, 2)
                      << ',' << fmt_fixed(row.accept_pct, 1) << '\n';
        }
    }

    std::cout << '\n';
    if (!cfg.label.empty()) {
        std::cout << "### " << cfg.label << "\n\n";
    }
    std::cout << "Median of " << cfg.reps << " warm runs (greedy prefix match shown; pass --strict-exact to fail on FP batch-size tie-flips).\n\n"
              << "| Scenario | Prompt / Cached / New | Mode | TTFT (ms) | Decode (tok/s) | Speedup vs Off | Draft Hits / Proposed | Acceptance (%) | Greedy Match |\n"
              << "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n";

    for (int sc = 0; sc < kScenarios; ++sc) {
        const double base_tps = summary[0][sc].decode_tps;
        for (int mode = 0; mode < kModes; ++mode) {
            const auto& row = summary[mode][sc];
            const std::string speedup = (base_tps > 0.0) ? (fmt_fixed(row.decode_tps / base_tps, 2) + "x") : "-";
            const std::string drafts = std::to_string(static_cast<long long>(std::llround(row.hits))) + " / " +
                                       std::to_string(static_cast<long long>(std::llround(row.proposed)));
            const std::string accept = (row.proposed > 0.0) ? (fmt_fixed(row.accept_pct, 1) + "%") : "-";
            const std::string gmatch = std::to_string(row.min_match) + "/" + std::to_string(row.match_total);
            std::cout << "| " << scenario_labels[sc]
                      << " | " << row.prompt_tokens << " / " << row.cached_tokens << " / " << row.new_tokens
                      << " | " << mode_labels[mode]
                      << " | " << fmt_fixed(row.ttft_ms, 1)
                      << " | " << fmt_fixed(row.decode_tps, 1)
                      << " | " << speedup
                      << " | " << drafts
                      << " | " << accept
                      << " | " << gmatch << " |\n";
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
