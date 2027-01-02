#include "hardware_auto.hpp"
#include "engine_core.hpp"
#include "web_server.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::string model_path;
    std::string draft_path;
    std::string mmproj_path;
    std::string prompt;
    std::string host = "127.0.0.1";
    int port = 8080;
    int max_tokens = 256;
    int ctx_override = 0;
    float conf_threshold = 0.60f;
    float temperature = 0.0f;
    float top_p = 0.90f;
    pcore::DraftMode draft_mode = pcore::DraftMode::Auto;
    pcore::ComputeMode compute_mode = pcore::ComputeMode::HYBRID_AUTO;
    pcore::QualityPreset quality = pcore::QualityPreset::Balanced;
    bool use_draft = true;
    bool cli_mode = false;
    bool kv_q4 = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "-md" && i + 1 < argc) draft_path = argv[++i];
        else if (arg == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
        else if (arg == "-p" && i + 1 < argc) { prompt = argv[++i]; cli_mode = true; }
        else if (arg == "-n" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (arg == "-c" && i + 1 < argc) ctx_override = std::stoi(argv[++i]);
        else if (arg == "--host" && i + 1 < argc) host = argv[++i];
        else if (arg == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (arg == "--conf" && i + 1 < argc) conf_threshold = std::stof(argv[++i]);
        else if (arg == "--temp" && i + 1 < argc) temperature = std::stof(argv[++i]);
        else if (arg == "--top-p" && i + 1 < argc) top_p = std::stof(argv[++i]);
        else if (arg == "--mode" && i + 1 < argc) {
            const std::string mv = argv[++i];
            if (!pcore::parse_compute_mode(mv, compute_mode)) {
                std::cerr << "Error: --mode must be hybrid, gpu or cpu.\n";
                return 1;
            }
        }
        else if (arg == "--quality" && i + 1 < argc) {
            const std::string qv = argv[++i];
            if (!pcore::parse_quality(qv, quality)) {
                std::cerr << "Error: --quality must be fast, balanced or max.\n";
                return 1;
            }
        }
        else if (arg == "--draft-mode" && i + 1 < argc) {
            std::string dm = argv[++i];
            if (dm == "auto") draft_mode = pcore::DraftMode::Auto;
            else if (dm == "ngram") draft_mode = pcore::DraftMode::NgramOnly;
            else if (dm == "neural") draft_mode = pcore::DraftMode::Neural;
            else if (dm == "off") { draft_mode = pcore::DraftMode::Off; use_draft = false; }
        }
        else if (arg == "--no-draft") { use_draft = false; draft_mode = pcore::DraftMode::Off; }
        else if (arg == "--kv-q4") kv_q4 = true;
        else if (arg == "--cpu-only") compute_mode = pcore::ComputeMode::CPU_ONLY;
        else if (arg == "--cli") cli_mode = true;
    }

    auto hw = pcore::HardwareAuto::detect(compute_mode);
#if defined(__APPLE__)
    const bool pinned = CpuTopology::pin_process_to_p_cores();
    const char* pin_label = pinned ? "ACTIVE (QoS)" : "Auto";
#else
    const char* pin_label = "Per-Pool (P decode / P+E prefill)";
#endif

    std::cout << "=== pcore-infer v4.1.0 ===\n";
    std::cout << "Hardware : " << hw.p_cores << " P-Cores";
    if (hw.e_cores > 0) std::cout << " + " << hw.e_cores << " E-Cores";
    std::cout << " (Pinning: " << pin_label << ")";
    if (!hw.cpu_simd.empty()) std::cout << " | ISA: " << hw.cpu_simd;
    std::cout << " | RAM: " << (hw.avail_ram_mb / 1024) << "/" << (hw.total_ram_mb / 1024) << " GB free";
    if (hw.numa_nodes > 1) {
        std::cout << " | NUMA: " << hw.numa_nodes << " nodes";
    }
    std::cout << "\n";
    std::cout << "Compute  : " << pcore::compute_mode_label(hw.compute_mode);
    if (hw.gpu_probed && hw.gpu_available) {
        std::cout << " | GPU: ";
        if (hw.gpu_count > 1) std::cout << hw.gpu_count << "x ";
        std::cout << hw.gpu_backend;
        if (!hw.gpu_name.empty()) std::cout << " " << hw.gpu_name;
        std::cout << " (" << hw.gpu_free_mb << "/" << hw.gpu_total_mb << " MB free)";
    }
    std::cout << "\n";
    std::cout << "Strategy : " << hw.summary << "\n";
    if (!hw.notice.empty()) {
        std::cout << "Notice   : " << hw.notice << "\n";
    }

    pcore::InferenceEngine engine;
    engine.set_hardware(hw);

    if (!model_path.empty()) {
        const bool allow_auto_skip = (draft_mode != pcore::DraftMode::Neural);
        const bool allow_auto_kv_q4 = !kv_q4;
        if (!engine.load(model_path, draft_path, hw, ctx_override, use_draft, kv_q4,
                         allow_auto_skip, mmproj_path, allow_auto_kv_q4)) {
            std::cerr << "Error: Failed to load model.\n";
            return 1;
        }
        const auto loaded_hw = engine.hardware();
        if (!loaded_hw.offload_detail.empty()) {
            std::cout << "Offload  : " << loaded_hw.offload_detail << "\n";
        }
        std::cout << "Tuning   : batch=" << loaded_hw.active_n_batch << "/" << loaded_hw.active_n_ubatch
                  << ", swa_compact=" << (loaded_hw.swa_compact ? "ON" : "OFF")
                  << ", cpu_repack=" << (loaded_hw.cpu_repack_active ? "ON" : "OFF")
                  << ", kv=" << (engine.is_kv_q4() ? (loaded_hw.auto_kv_q4 ? "Q4_0(auto)" : "Q4_0") : "Q8_0")
                  << "\n";
        if (engine.has_vision()) {
            std::cout << "Vision   : ACTIVE (" << engine.mmproj_name() << ")\n";
        }
    }

    if (cli_mode) {
        if (!engine.is_loaded()) {
            std::cerr << "Error: In --cli mode, -m <model.gguf> is required.\n";
            return 1;
        }
        if (prompt.empty()) prompt = "Briefly explain the difference between TCP and UDP.";
        pcore::GenerationConfig cfg;
        cfg.max_tokens = max_tokens;
        cfg.conf_threshold = conf_threshold;
        cfg.temperature = temperature;
        cfg.top_p = top_p;
        cfg.draft_mode = draft_mode;
        pcore::apply_quality(cfg, quality);
        auto stats = engine.generate_chat({{"user", prompt}}, cfg,
            [](const std::string& piece) { std::cout << piece << std::flush; });
        std::cout << "\n\n--- Stats: " << stats.tok_per_sec << " tok/s ("
                  << stats.tokens_generated << " tokens, " << stats.ram_passes
                  << " passes, " << stats.draft_hits << "/" << stats.draft_proposed
                  << " draft hits, quality=" << pcore::quality_name(quality)
                  << ", mode=" << pcore::compute_mode_name(engine.hardware().compute_mode)
                  << (stats.neural_auto_paused ? ", auto-paused neural draft" : "")
                  << ") ---\n";
        return 0;
    }

#if defined(_WIN32)
    std::string cmd = "start http://localhost:" + std::to_string(port);
    std::system(cmd.c_str());
#elif defined(__APPLE__)
    std::string cmd = "open http://localhost:" + std::to_string(port);
    std::system(cmd.c_str());
#endif
    pcore::start_web_server(engine, port, conf_threshold, host);
    return 0;
}
