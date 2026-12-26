#include "hardware_auto.hpp"
#include "engine_core.hpp"
#include "web_server.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::string model_path;
    std::string draft_path;
    std::string prompt;
    int port = 8080;
    int max_tokens = 256;
    int ctx_override = 0;
    float conf_threshold = 0.60f;
    float temperature = 0.0f;
    float top_p = 0.90f;
    pcore::DraftMode draft_mode = pcore::DraftMode::Auto;
    bool use_draft = true;
    bool force_cpu = false;
    bool cli_mode = false;
    bool kv_q4 = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "-md" && i + 1 < argc) draft_path = argv[++i];
        else if (arg == "-p" && i + 1 < argc) { prompt = argv[++i]; cli_mode = true; }
        else if (arg == "-n" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (arg == "-c" && i + 1 < argc) ctx_override = std::stoi(argv[++i]);
        else if (arg == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (arg == "--conf" && i + 1 < argc) conf_threshold = std::stof(argv[++i]);
        else if (arg == "--temp" && i + 1 < argc) temperature = std::stof(argv[++i]);
        else if (arg == "--top-p" && i + 1 < argc) top_p = std::stof(argv[++i]);
        else if (arg == "--draft-mode" && i + 1 < argc) {
            std::string dm = argv[++i];
            if (dm == "auto") draft_mode = pcore::DraftMode::Auto;
            else if (dm == "ngram") draft_mode = pcore::DraftMode::NgramOnly;
            else if (dm == "neural") draft_mode = pcore::DraftMode::Neural;
            else if (dm == "off") { draft_mode = pcore::DraftMode::Off; use_draft = false; }
        }
        else if (arg == "--no-draft") { use_draft = false; draft_mode = pcore::DraftMode::Off; }
        else if (arg == "--kv-q4") kv_q4 = true;
        else if (arg == "--cpu-only") force_cpu = true;
        else if (arg == "--cli") cli_mode = true;
    }

    auto hw = pcore::HardwareAuto::detect(force_cpu);
    bool pinned = CpuTopology::pin_process_to_p_cores();

    std::cout << "=== pcore-infer v3.3 ===\n";
    std::cout << "Hardware : " << hw.p_cores << " P-Cores (Pinning: " << (pinned ? "ACTIVE" : "Auto")
              << ") | RAM: " << (hw.total_ram_mb / 1024) << " GB\n";
    std::cout << "Strategy : " << hw.summary << "\n";

    pcore::InferenceEngine engine;
    engine.set_hardware(hw);

    if (!model_path.empty()) {
        if (!engine.load(model_path, draft_path, hw, ctx_override, use_draft, kv_q4)) {
            std::cerr << "Error: Failed to load model.\n";
            return 1;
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
        auto stats = engine.generate_chat({{"user", prompt}}, cfg,
            [](const std::string& piece) { std::cout << piece << std::flush; });
        std::cout << "\n\n--- Stats: " << stats.tok_per_sec << " tok/s ("
                  << stats.tokens_generated << " tokens, " << stats.ram_passes
                  << " passes, " << stats.draft_hits << "/" << stats.draft_proposed
                  << " draft hits"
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
    pcore::start_web_server(engine, port, conf_threshold);
    return 0;
}
