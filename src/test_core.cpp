#include "core/gguf_loader.hpp"
#include "core/tokenizer.hpp"
#include "core/transformer.hpp"
#include "cpu_topology.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <string_view>

namespace {

using namespace pcore::core;

bool compare_prefill(const GgufFile& gguf, const BpeTokenizer& tok) {
    constexpr int n = 65, steps = 8; // Several tiles plus a tail; decode up to the last KV slot.
    std::string text;
    while (text.size() < n * 10) text += "The quick brown fox jumps over the lazy dog. ";
    auto prompt = tok.encode(text, true);
    if (prompt.size() < n) return false;
    prompt.resize(n);

    const auto cores = CpuTopology::detect();
    const int threads = std::max(1, static_cast<int>(std::count_if(
        cores.begin(), cores.end(), [](const auto& c) { return c.is_p_core; })));
    const bool pinned = CpuTopology::pin_process_to_p_cores();
    TransformerEngine engine;
    if (!engine.load(gguf, threads, n + steps) || engine.config().max_seq_len != n + steps) {
        std::cerr << "Prefill-Vergleich braucht ein unterstuetztes Modell mit Kontext >= 73.\n";
        return false;
    }
    auto rejected = [](auto&& call) {
        try { call(); } catch (const std::out_of_range&) { return true; }
        return false;
    };
    if (!rejected([&] { engine.forward(prompt[0], -1); }) ||
        !rejected([&] { engine.forward(prompt[0], n + steps); }) ||
        !rejected([&] { engine.prefill(prompt, steps + 1); })) {
        std::cerr << "Kontextgrenze wurde nicht eingehalten.\n";
        return false;
    }

    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    std::array<int32_t, steps> reference{};
    std::array<std::array<double, 3>, 2> prefill_ms{}, decode_ms{};
    for (int run = 0; run < 4; ++run) { // Warm up both paths; alternate order afterwards.
        for (int pass = 0; pass < 2; ++pass) {
            const int batch = (pass + run) % 2;
            auto start = Clock::now();
            const float* logits = nullptr;
            if (batch) {
                logits = engine.prefill(prompt);
            } else {
                for (int i = 0; i < n; ++i) logits = engine.forward(prompt[i], i);
            }
            auto first = Clock::now();
            for (int i = 0; i < steps; ++i) {
                const int32_t id = static_cast<int32_t>(
                    std::max_element(logits, logits + engine.config().vocab_size) - logits);
                if (run == 0 && pass == 0) reference[i] = id;
                else if (id != reference[i]) {
                    std::cerr << "Greedy-Abweichung an Position " << i << ": " << id
                              << " statt " << reference[i] << '\n';
                    return false;
                }
                logits = engine.forward(id, n + i);
            }
            auto end = Clock::now();
            if (run) {
                prefill_ms[batch][run - 1] = Ms(first - start).count();
                decode_ms[batch][run - 1] = Ms(end - first).count();
            }
        }
    }
    std::cout << "Prefill-Vergleich: " << threads << " Threads, Pinning: " << pinned
              << ", " << n << " Prompt-Tokens, " << steps << " Decode-Schritte, gleiche Greedy-IDs:";
    for (auto id : reference) std::cout << ' ' << id;
    std::cout << '\n';
    for (int batch = 0; batch <= 1; ++batch) {
        std::sort(prefill_ms[batch].begin(), prefill_ms[batch].end());
        std::sort(decode_ms[batch].begin(), decode_ms[batch].end());
        std::cout << (batch ? "Batch" : "Seriell") << " (Median aus 3): Prefill "
                  << prefill_ms[batch][1] << " ms, Decode " << decode_ms[batch][1] << " ms\n";
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && std::string_view(argv[2]) != "--compare-prefill")) {
        std::cout << "Usage: pcore-core-test <model.gguf> [--compare-prefill]\n";
        return 1;
    }

    pcore::core::GgufFile gguf;
    if (!gguf.open(argv[1])) {
        std::cerr << "Fehler beim Oeffnen der GGUF-Datei.\n";
        return 1;
    }

    std::string arch = gguf.get_str("general.architecture", "unknown");
    std::cout << "=== pcore-core (100% Eigene Basis) ===\n";
    std::cout << "GGUF Version : v" << gguf.version() << "\n";
    std::cout << "Architektur  : " << arch << "\n";
    std::cout << "Layers       : " << gguf.get_u64(arch + ".block_count") << "\n";
    std::cout << "Embedding Dim: " << gguf.get_u64(arch + ".embedding_length") << "\n";
    std::cout << "Tensoren     : " << gguf.tensor_count() << "\n";

    pcore::core::BpeTokenizer tok;
    if (!tok.load_from_gguf(gguf)) {
        std::cerr << "Tokenizer konnte nicht geladen werden.\n";
        return 1;
    }

    std::string sample = "Hallo Welt, pcore-core laeuft komplett ohne llama.cpp!";
    auto ids = tok.encode(sample);
    std::cout << "Vokabular    : " << tok.vocab_size() << " Tokens\n";
    if (tok.decode(ids) != sample) {
        std::cerr << "Tokenizer-Roundtrip fehlgeschlagen: " << tok.decode(ids) << '\n';
        return 1;
    }
    if (gguf.get_str("general.name") == "qwen2.5-0.5b-instruct") {
        // Qwen/Qwen2.5-0.5B-Instruct vocab.json: "Hello", "Ġworld", "!" (no BOS).
        if (tok.encode("Hello world!") != std::vector<int32_t>{9707, 1879, 0}) {
            std::cerr << "Qwen2.5-Referenz-IDs fuer 'Hello world!' stimmen nicht.\n";
            return 1;
        }
    }
    std::cout << "Tokenizer-Roundtrip OK (" << ids.size() << " Tokens).\n";
    return (argc == 3 && !compare_prefill(gguf, tok)) ? 1 : 0;
}
