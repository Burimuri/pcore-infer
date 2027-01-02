#include "gguf_loader.hpp"
#include "tokenizer.hpp"
#include "transformer.hpp"
#include "../cpu_topology.hpp"

#include <charconv>
#include <chrono>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

static int32_t argmax(const float* logits, int n) {
    int32_t best = 0;
    float max_v = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > max_v) { max_v = logits[i]; best = i; }
    }
    return best;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Usage: pcore-core <model_q4_0_or_q8_0.gguf> [\"Prompt\"] [max_tokens]\n";
        return 1;
    }

    std::string model_path = argv[1];
    std::string prompt = (argc >= 3) ? argv[2] : "The future of local AI on CPUs is";
    int max_tokens = 128;
    if (argc >= 4) {
        const std::string_view value(argv[3]);
        auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), max_tokens);
        if (error != std::errc{} || end != value.data() + value.size() || max_tokens < 0) {
            std::cerr << "Fehler: max_tokens muss eine nichtnegative Ganzzahl sein.\n";
            return 1;
        }
    }

    auto cores = CpuTopology::detect();
    int p_cores = 0;
    for (const auto& c : cores) if (c.is_p_core) p_cores++;
    if (p_cores <= 0) p_cores = 4;
    bool pinned = CpuTopology::pin_process_to_p_cores();

    pcore::core::GgufFile gguf;
    if (!gguf.open(model_path)) {
        std::cerr << "Fehler: Konnte GGUF nicht oeffnen.\n";
        return 1;
    }

    pcore::core::BpeTokenizer tok;
    if (!tok.load_from_gguf(gguf)) {
        std::cerr << "Fehler: Tokenizer nicht geladen.\n";
        return 1;
    }

    pcore::core::TransformerEngine engine;
    if (!engine.load(gguf, p_cores, 2048)) {
        std::cerr << "Fehler: Modell-Tensoren nicht unterstuetzt (aktuell Q4_0, Q8_0, F16, F32).\n";
        return 1;
    }

    std::cout << "=== pcore-core v2.0 (100% Eigene Engine, Zero Dependencies) ===\n";
    std::cout << "P-Cores: " << p_cores << " (Pinning: " << (pinned ? "AKTIV" : "Auto")
              << ") | ISA: " << pcore::core::active_simd_name()
              << " | KV: FP16 | Layers: " << engine.config().n_layers << "\n\n";

    auto prompt_tokens = tok.encode(prompt, true);
    const int context = engine.config().max_seq_len;
    if (prompt_tokens.empty() || prompt_tokens.size() > static_cast<size_t>(context)) {
        std::cerr << "Fehler: Prompt hat " << prompt_tokens.size()
                  << " Tokens (inkl. BOS); erlaubt sind 1 bis " << context << ".\n";
        return 1;
    }
    int pos = static_cast<int>(prompt_tokens.size());
    const int budget = std::min(max_tokens, context - pos);
    int generated = 0, decode_steps = 0;
    using Clock = std::chrono::steady_clock;
    Clock::duration decode_time{};
    const auto start = Clock::now();
    const float* logits;
    try {
        logits = engine.prefill(prompt_tokens);
    } catch (const std::out_of_range& e) {
        std::cerr << "Fehler: " << e.what() << '\n';
        return 1;
    }
    const double prefill_sec = std::chrono::duration<double>(Clock::now() - start).count();

    std::cout << prompt << std::flush;
    while (generated < budget) {
        const int32_t next = argmax(logits, engine.config().vocab_size);
        if (next == tok.eos_id()) break;
        std::cout << tok.decode_token(next) << std::flush;
        if (++generated == budget) break; // No one will consume another logit row.
        const auto step = Clock::now();
        logits = engine.forward(next, pos++);
        decode_time += Clock::now() - step;
        ++decode_steps;
    }

    const double decode_sec = std::chrono::duration<double>(decode_time).count();
    std::cout << "\n\nPrefill: " << prompt_tokens.size() << " Tokens in " << prefill_sec
              << " s (" << (prefill_sec > 0 ? prompt_tokens.size() / prefill_sec : 0) << " tok/s)"
              << "\nDecode: " << decode_steps << " Schritte in " << decode_sec
              << " s (" << (decode_sec > 0 ? decode_steps / decode_sec : 0) << " tok/s)"
              << " | Ausgabe: " << generated << " Tokens\n";
    return 0;
}
