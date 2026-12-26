#pragma once
#include "llama.h"
#include "ggml-cpu.h"
#include "hardware_auto.hpp"
#include "zero_draft.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

namespace pcore {

struct ChatMessage {
    std::string role;
    std::string content;
};

struct GenerationStats {
    int tokens_generated = 0;
    double elapsed_sec = 0.0;
    double tok_per_sec = 0.0;
    int ram_passes = 0;
    int draft_proposed = 0;
    int draft_hits = 0;
    int cached_prefix_tokens = 0;
    int prompt_tokens = 0;
};

struct SampleResult {
    llama_token token = 0;
    float prob = 0.0f;
};

class InferenceEngine {
public:
    InferenceEngine() = default;
    ~InferenceEngine() { unload(); }

    bool is_loaded() const {
        std::lock_guard<std::mutex> lock(mu_);
        return ctx_main_ != nullptr;
    }

    bool load(const std::string& main_path,
              const std::string& draft_path,
              const HardwareProfile& hw,
              int ctx_override = 0,
              bool enable_draft = true)
    {
        std::lock_guard<std::mutex> lock(mu_);
        unload_unlocked();
        hw_ = hw;
        n_ctx_ = (ctx_override > 0) ? ctx_override : hw.recommended_ctx;
        use_draft_ = enable_draft;

        llama_backend_init();

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = hw.recommended_ngl_main;
        mparams.load_mode = (hw.avail_ram_mb > 12000) ? LLAMA_LOAD_MODE_MMAP_MLOCK : LLAMA_LOAD_MODE_MMAP;

        static llama_model_tensor_buft_override moe_overrides[] = {
            { "\\.ffn_.*_exps\\.", ggml_backend_cpu_buffer_type() },
            { nullptr, nullptr }
        };
        if (hw.use_moe_cpu_override) {
            mparams.tensor_buft_overrides = moe_overrides;
        }

        model_main_ = llama_model_load_from_file(main_path.c_str(), mparams);
        if (!model_main_) return false;

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(n_ctx_);
        cparams.n_batch = static_cast<uint32_t>(n_batch_);
        cparams.n_threads = hw.p_cores;
        cparams.n_threads_batch = hw.p_cores;
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

        ctx_main_ = llama_init_from_model(model_main_, cparams);
        if (!ctx_main_) {
            unload_unlocked();
            return false;
        }

        vocab_main_ = llama_model_get_vocab(model_main_);
        n_vocab_ = llama_vocab_n_tokens(vocab_main_);

        if (use_draft_ && !draft_path.empty()) {
            llama_model_params d_mparams = llama_model_default_params();
            d_mparams.n_gpu_layers = hw.recommended_ngl_draft;
            d_mparams.load_mode = LLAMA_LOAD_MODE_MMAP;

            model_draft_ = llama_model_load_from_file(draft_path.c_str(), d_mparams);
            if (model_draft_) {
                const llama_vocab* v_draft = llama_model_get_vocab(model_draft_);
                if (vocabs_compatible(vocab_main_, v_draft)) {
                    llama_context_params dparams = cparams;
                    dparams.n_threads = hw.draft_threads;
                    dparams.n_threads_batch = hw.draft_threads;
                    ctx_draft_ = llama_init_from_model(model_draft_, dparams);
                    if (ctx_draft_) {
                        vocab_draft_ = v_draft;
                        n_vocab_draft_ = llama_vocab_n_tokens(v_draft);
                    } else {
                        llama_model_free(model_draft_);
                        model_draft_ = nullptr;
                    }
                } else {
                    llama_model_free(model_draft_);
                    model_draft_ = nullptr;
                }
            }
        }

        batch_main_ = llama_batch_init(n_batch_, 0, 1);
        if (ctx_draft_) batch_draft_ = llama_batch_init(n_batch_, 0, 1);
        model_name_ = main_path;
        cached_tokens_.clear();
        n_past_draft_ = 0;
        return true;
    }

    void unload() {
        std::lock_guard<std::mutex> lock(mu_);
        unload_unlocked();
    }

    void reset_chat() {
        std::lock_guard<std::mutex> lock(mu_);
        clear_cache_unlocked();
    }

    bool has_neural_draft() const {
        std::lock_guard<std::mutex> lock(mu_);
        return ctx_draft_ != nullptr;
    }
    const HardwareProfile& hardware() const { return hw_; }
    void set_hardware(const HardwareProfile& hw) { hw_ = hw; }
    std::string model_name() const {
        std::lock_guard<std::mutex> lock(mu_);
        return model_name_;
    }

    // Multi-Turn Generierung mit automatischem KV-Cache Prefix-Caching
    GenerationStats generate_chat(
        const std::vector<ChatMessage>& messages,
        int max_tokens,
        float conf_threshold,
        bool raw_mode,
        const std::function<void(const std::string&)>& on_token,
        std::vector<llama_token>* output_ids = nullptr)
    {
        std::lock_guard<std::mutex> lock(mu_);
        GenerationStats stats;
        if (!ctx_main_ || messages.empty() || max_tokens <= 0) return stats;

        std::string formatted = format_chat(messages, raw_mode);
        std::vector<llama_token> tokens(formatted.size() + 64);
        int n_prompt = llama_tokenize(vocab_main_, formatted.c_str(), static_cast<int32_t>(formatted.size()),
                                      tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
        if (n_prompt < 0) {
            tokens.resize(static_cast<size_t>(-n_prompt));
            n_prompt = llama_tokenize(vocab_main_, formatted.c_str(), static_cast<int32_t>(formatted.size()),
                                      tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
        }
        if (n_prompt <= 0 || n_prompt >= n_ctx_ - 32) return stats;
        tokens.resize(static_cast<size_t>(n_prompt));
        stats.prompt_tokens = n_prompt;

        // 1. Prefix-Caching: Gemeinsamen Anfang mit dem KV-Cache finden
        int common_len = 0;
        int max_cmp = std::min(static_cast<int>(cached_tokens_.size()), n_prompt - 1);
        while (common_len < max_cmp && cached_tokens_[common_len] == tokens[common_len]) {
            common_len++;
        }
        if ((common_len < static_cast<int>(cached_tokens_.size()) &&
             !llama_memory_seq_rm(llama_get_memory(ctx_main_), 0, common_len, -1)) ||
            (ctx_draft_ && n_past_draft_ > common_len &&
             !llama_memory_seq_rm(llama_get_memory(ctx_draft_), 0, common_len, -1))) {
            clear_cache_unlocked();
            common_len = 0;
        }
        n_past_draft_ = std::min(n_past_draft_, common_len);
        stats.cached_prefix_tokens = common_len;

        auto& history = tokens;
        history.reserve(n_prompt + std::min(max_tokens, n_ctx_ - n_prompt));
        ZeroModelDrafter zero_drafter;
        if (use_draft_) {
            for (size_t n = 3; n <= history.size(); ++n)
                zero_drafter.observe(std::span<const llama_token>(history).first(n));
        }
        auto emit = [&](llama_token t) {
            on_token(token_to_str(t));
            if (output_ids) output_ids->push_back(t);
            history.push_back(t);
            if (use_draft_) zero_drafter.observe(history);
            ++stats.tokens_generated;
        };

        // 2. Chunked Prefill NUR für die neuen Tokens ab common_len
        for (int pos = common_len; pos < n_prompt; pos += n_batch_) {
            int chunk = std::min(n_batch_, n_prompt - pos);
            batch_main_.n_tokens = 0;
            for (int i = 0; i < chunk; ++i) {
                batch_add(batch_main_, tokens[pos + i], pos + i, (pos + i == n_prompt - 1));
            }
            if (llama_decode(ctx_main_, batch_main_) != 0) {
                clear_cache_unlocked();
                return stats;
            }
        }

        llama_token current_tok = greedy(llama_get_logits_ith(ctx_main_, batch_main_.n_tokens - 1));
        std::vector<llama_token> guessed;

        int n_past_main = n_prompt;
        int adaptive_k = 6;
        auto t0 = std::chrono::high_resolution_clock::now();

        // 3. Generierungsschleife (2-Stufen-Drafting + Confidence-Stop)
        while (stats.tokens_generated < max_tokens) {
            if (llama_vocab_is_eog(vocab_main_, current_tok)) break;
            if (n_past_main + 2 >= n_ctx_) break;

            emit(current_tok);
            if (stats.tokens_generated >= max_tokens) break;

            int max_allowed = std::min(adaptive_k, std::max(0, n_ctx_ - n_past_main - 2));
            guessed.clear();
            if (use_draft_ && max_allowed > 0) {
                zero_drafter.draft(history, static_cast<size_t>(max_allowed), guessed);
                if (guessed.size() < 2) guessed.clear();
                if (guessed.empty() && ctx_draft_) {
                    int hist_len = static_cast<int>(history.size());
                    bool ok = true;
                    while (n_past_draft_ < hist_len) {
                        int chunk = std::min(n_batch_, hist_len - n_past_draft_);
                        batch_draft_.n_tokens = 0;
                        for (int i = 0; i < chunk; ++i) {
                            llama_token tok = static_cast<llama_token>(history[n_past_draft_ + i]);
                            if (tok < 0 || tok >= n_vocab_draft_) { ok = false; break; }
                            bool last = (n_past_draft_ + i == hist_len - 1);
                            batch_add(batch_draft_, tok, n_past_draft_ + i, last);
                        }
                        if (!ok || llama_decode(ctx_draft_, batch_draft_) != 0) { ok = false; break; }
                        n_past_draft_ += chunk;
                    }
                    if (ok) {
                        auto d_res = sample_conf(
                            llama_get_logits_ith(ctx_draft_, batch_draft_.n_tokens - 1));
                        for (int k = 0; k < max_allowed; ++k) {
                            if (d_res.token < 0 || d_res.token >= n_vocab_) break;
                            if (llama_vocab_is_eog(vocab_main_, d_res.token)) break;
                            if (vocab_draft_ && llama_vocab_is_eog(vocab_draft_, d_res.token)) break;
                            if (d_res.prob < conf_threshold) break;
                            guessed.push_back(d_res.token);
                            if (k + 1 >= max_allowed || n_past_draft_ + 1 >= n_ctx_) break;
                            batch_draft_.n_tokens = 0;
                            batch_add(batch_draft_, d_res.token, n_past_draft_, true);
                            if (llama_decode(ctx_draft_, batch_draft_) != 0) break;
                            ++n_past_draft_;
                            d_res = sample_conf(llama_get_logits_ith(ctx_draft_, 0));
                        }
                    }
                }
            }

            batch_main_.n_tokens = 0;
            batch_add(batch_main_, current_tok, n_past_main, true);
            for (size_t i = 0; i < guessed.size(); ++i) {
                batch_add(batch_main_, guessed[i], n_past_main + 1 + static_cast<int>(i), true);
            }
            stats.draft_proposed += static_cast<int>(guessed.size());
            if (llama_decode(ctx_main_, batch_main_) != 0) {
                clear_cache_unlocked();
                return stats;
            }
            stats.ram_passes++;

            int accepted = 0;
            llama_token next_tok = greedy_penalized(llama_get_logits_ith(ctx_main_, 0), history);

            for (size_t i = 0; i < guessed.size(); ++i) {
                if (next_tok == guessed[i] && !llama_vocab_is_eog(vocab_main_, next_tok)) {
                    accepted++;
                    stats.draft_hits++;
                    emit(next_tok);
                    if (stats.tokens_generated >= max_tokens) break;
                    next_tok = greedy_penalized(llama_get_logits_ith(ctx_main_, static_cast<int32_t>(i + 1)), history);
                } else {
                    break;
                }
            }

            if (!guessed.empty()) {
                if (accepted == static_cast<int>(guessed.size()) && adaptive_k < 10) adaptive_k++;
                else if (accepted == 0 && adaptive_k > 2) adaptive_k--;
            }

            int new_past = n_past_main + 1 + accepted;
            if (accepted < static_cast<int>(guessed.size())) {
                llama_memory_seq_rm(llama_get_memory(ctx_main_), 0, new_past, -1);
            }
            if (ctx_draft_ && n_past_draft_ > new_past) {
                llama_memory_seq_rm(llama_get_memory(ctx_draft_), 0, new_past, -1);
                n_past_draft_ = new_past;
            }

            n_past_main = new_past;
            current_tok = next_tok;
        }

        // KV-Cache Zustand für den nächsten Chat-Turn merken
        history.resize(static_cast<size_t>(n_past_main));
        cached_tokens_ = std::move(history);

        auto t1 = std::chrono::high_resolution_clock::now();
        stats.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
        stats.tok_per_sec = (stats.elapsed_sec > 0.0) ? (stats.tokens_generated / stats.elapsed_sec) : 0.0;
        return stats;
    }

private:
    void clear_cache_unlocked() {
        if (ctx_main_) llama_memory_clear(llama_get_memory(ctx_main_), true);
        if (ctx_draft_) llama_memory_clear(llama_get_memory(ctx_draft_), true);
        cached_tokens_.clear();
        n_past_draft_ = 0;
    }

    void unload_unlocked() {
        if (batch_main_.token) { llama_batch_free(batch_main_); batch_main_ = {}; }
        if (batch_draft_.token) { llama_batch_free(batch_draft_); batch_draft_ = {}; }
        if (ctx_draft_) { llama_free(ctx_draft_); ctx_draft_ = nullptr; }
        if (model_draft_) { llama_model_free(model_draft_); model_draft_ = nullptr; }
        if (ctx_main_) { llama_free(ctx_main_); ctx_main_ = nullptr; }
        if (model_main_) { llama_model_free(model_main_); model_main_ = nullptr; }
        vocab_main_ = nullptr;
        vocab_draft_ = nullptr;
        n_vocab_ = 0;
        n_vocab_draft_ = 0;
        cached_tokens_.clear();
        n_past_draft_ = 0;
        model_name_.clear();
    }

    static bool vocabs_compatible(const llama_vocab* main_v, const llama_vocab* draft_v) {
        if (!main_v || !draft_v) return false;
        if (llama_vocab_type(main_v) != llama_vocab_type(draft_v)) return false;
        if (llama_vocab_get_add_bos(main_v) != llama_vocab_get_add_bos(draft_v) ||
            (llama_vocab_get_add_bos(main_v) && llama_vocab_bos(main_v) != llama_vocab_bos(draft_v))) {
            return false;
        }
        if (llama_vocab_get_add_eos(main_v) != llama_vocab_get_add_eos(draft_v) ||
            (llama_vocab_get_add_eos(main_v) && llama_vocab_eos(main_v) != llama_vocab_eos(draft_v))) {
            return false;
        }
        const int32_t n_main = llama_vocab_n_tokens(main_v);
        const int32_t n_draft = llama_vocab_n_tokens(draft_v);
        if (n_main <= 0 || n_draft <= 0 || std::abs(n_main - n_draft) > 256) return false;
        const int32_t n_cmp = std::min(n_main, n_draft);
        for (int32_t i = 5; i < n_cmp; ++i) {
            const char* tm = llama_vocab_get_text(main_v, i);
            const char* td = llama_vocab_get_text(draft_v, i);
            if ((tm == nullptr) != (td == nullptr)) return false;
            if (tm && std::strcmp(tm, td) != 0) return false;
        }
        return true;
    }

    static void batch_add(llama_batch& b, llama_token tok, int pos, bool logits) {
        int idx = b.n_tokens++;
        b.token[idx] = tok;
        b.pos[idx] = pos;
        b.n_seq_id[idx] = 1;
        b.seq_id[idx][0] = 0;
        b.logits[idx] = logits;
    }

    std::string token_to_str(llama_token tok) const {
        char buf[256];
        int n = llama_token_to_piece(vocab_main_, tok, buf, sizeof(buf), 0, true);
        return (n > 0) ? std::string(buf, static_cast<size_t>(n)) : "";
    }

    std::string format_chat(const std::vector<ChatMessage>& msgs, bool raw) const {
        if (raw) return msgs.back().content;
        const char* tmpl = llama_model_chat_template(model_main_, nullptr);
        if (!tmpl) return msgs.back().content;

        std::vector<llama_chat_message> c_msgs;
        c_msgs.reserve(msgs.size());
        size_t total_len = 0;
        for (const auto& m : msgs) {
            c_msgs.push_back({m.role.c_str(), m.content.c_str()});
            total_len += m.content.size() + 32;
        }

        std::vector<char> buf(total_len * 2 + 256);
        int32_t n = llama_chat_apply_template(
            tmpl, c_msgs.data(), c_msgs.size(), true, buf.data(), static_cast<int32_t>(buf.size()));
        if (n > static_cast<int32_t>(buf.size())) {
            buf.resize(static_cast<size_t>(n) + 1);
            n = llama_chat_apply_template(
                tmpl, c_msgs.data(), c_msgs.size(), true, buf.data(), static_cast<int32_t>(buf.size()));
        }
        return (n > 0) ? std::string(buf.data(), static_cast<size_t>(n)) : msgs.back().content;
    }

    static llama_token greedy_vocab(const float* logits, int32_t n_vocab) {
        return static_cast<llama_token>(std::max_element(logits, logits + n_vocab) - logits);
    }

    llama_token greedy(const float* logits) const {
        return greedy_vocab(logits, n_vocab_);
    }

    llama_token greedy_penalized(float* logits, std::span<const llama_token> history) const {
        // Jede Ziel-Logit-Zeile wird genau einmal ausgewertet und danach verworfen.
        for (llama_token id : history.last(std::min<size_t>(64, history.size()))) {
            if (id >= 0 && id < n_vocab_) {
                logits[id] = logits[id] > 0.0f ? logits[id] / 1.08f : logits[id] * 1.08f;
            }
        }
        return greedy(logits);
    }

    SampleResult sample_conf(const float* src) const {
        const int32_t nv = (n_vocab_draft_ > 0) ? n_vocab_draft_ : n_vocab_;
        const llama_token best_id = greedy_vocab(src, nv);
        const float max_val = src[best_id];
        double sum_exp = 0.0;
        for (int32_t i = 0; i < nv; ++i) {
            float diff = src[i] - max_val;
            if (diff > -20.0f) sum_exp += std::exp(static_cast<double>(diff));
        }
        float prob = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
        return {best_id, prob};
    }

    mutable std::mutex mu_;
    HardwareProfile hw_;
    std::string model_name_;
    llama_model* model_main_ = nullptr;
    llama_context* ctx_main_ = nullptr;
    llama_model* model_draft_ = nullptr;
    llama_context* ctx_draft_ = nullptr;
    const llama_vocab* vocab_main_ = nullptr;
    const llama_vocab* vocab_draft_ = nullptr;
    llama_batch batch_main_{};
    llama_batch batch_draft_{};
    std::vector<llama_token> cached_tokens_;
    int n_past_draft_ = 0;
    int32_t n_vocab_ = 0;
    int32_t n_vocab_draft_ = 0;
    int n_ctx_ = 4096;
    const int n_batch_ = 512;
    bool use_draft_ = true;
};

} // namespace pcore
