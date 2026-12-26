#include "engine_core.hpp"
#include <array>
#include <iomanip>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;
using Chat = std::vector<pcore::ChatMessage>;
struct Run {
    pcore::GenerationStats stats;
    std::vector<llama_token> ids;
    std::string text;
    double ttft_ms, decode_tps;
};

Run run(pcore::InferenceEngine& engine, const Chat& chat, int limit) {
    Run r{};
    auto start = Clock::now(), first = start, last = start;
    r.stats = engine.generate_chat(chat, limit, 0.60f, false, [&](const std::string& piece) {
        last = Clock::now();
        if (r.ids.empty()) first = last;
        r.text += piece;
    }, &r.ids);
    if (r.ids.empty()) throw std::runtime_error("Keine Ausgabetokens");
    r.ttft_ms = std::chrono::duration<double, std::milli>(first - start).count();
    r.decode_tps = r.ids.size() < 2 ? 0 : (r.ids.size() - 1) / std::chrono::duration<double>(last - first).count();
    return r;
}
}

int main(int argc, char** argv) try {
    if (argc != 3) {
        std::cerr << "Usage: pcore-chat-bench main.gguf draft.gguf\n";
        return 2;
    }
    auto hw = pcore::HardwareAuto::detect(true);
    CpuTopology::pin_process_to_p_cores();
    const Chat short_chat{{"user", "Name ten cities in Germany as a numbered list."}};
    std::string paragraph;
    for (int i = 1; i <= 12; ++i)
        paragraph += "Record " + std::to_string(i) + ": a red bicycle arrived at the station.\n";
    const Chat history{{"user", paragraph + "What color were the bicycles?"}};
    std::array<std::vector<llama_token>, 2> reference;
    const char* labels[] = {"off", "ngram", "ngram+neural"};
    std::cout << "CPU threads=" << hw.p_cores << ", draft_threads=" << hw.draft_threads << '\n'
              << "mode,scenario,rep,prompt,cached,new,ttft_ms,decode_tok_s,hits\n";
    for (int mode = 0; mode < 3; ++mode) {
        pcore::InferenceEngine engine;
        if (!engine.load(argv[1], mode == 2 ? argv[2] : "", hw, 1024, mode != 0) ||
            (mode == 2 && !engine.has_neural_draft())) throw std::runtime_error("Modell/Draft nicht geladen");
        run(engine, {{"user", "Count to ten."}}, 4); // warm weights; never reuse this prefix
        for (int rep = 1; rep <= 3; ++rep) {
            engine.reset_chat();
            auto short_run = run(engine, short_chat, 16);
            engine.reset_chat();
            auto initial = run(engine, history, 1);
            Chat follow = history;
            follow.push_back({"assistant", initial.text});
            follow.push_back({"user", "List the record numbers and colors, one per line."});
            auto cached = run(engine, follow, 16);
            if (cached.stats.cached_prefix_tokens != initial.stats.prompt_tokens)
                throw std::runtime_error("Cache nach 1 Ausgabetoken enthaelt nicht genau den ausgewerteten Prompt");
            if (rep == 1) {
                engine.reset_chat();
                if (run(engine, follow, 16).ids != cached.ids)
                    throw std::runtime_error("Cache veraendert die Greedy-Token-IDs");
            }
            const Run* cases[] = {&short_run, &cached};
            for (int i = 0; i < 2; ++i) {
                const auto& r = *cases[i];
                if (r.ids.size() < 2) throw std::runtime_error("Zu wenige Tokens fuer Durchsatzmessung");
                if (mode == 0 && rep == 1) reference[i] = r.ids;
                else if (r.ids != reference[i]) throw std::runtime_error("Token-IDs weichen von der Referenz ab");
                std::cout << labels[mode] << ',' << (i ? "follow" : "short") << ',' << rep << ','
                          << r.stats.prompt_tokens << ',' << r.stats.cached_prefix_tokens << ',' << r.ids.size()
                          << ',' << std::fixed << std::setprecision(2) << r.ttft_ms << ',' << r.decode_tps
                          << ',' << r.stats.draft_hits << std::endl;
            }
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
