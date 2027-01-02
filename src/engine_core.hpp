#pragma once
#include "llama.h"
#include "ggml-cpu.h"
#include "chat.h"
#include "hardware_auto.hpp"
#include "zero_draft.hpp"
#ifdef PCORE_ENABLE_MTMD
#include "mtmd.h"
#include "mtmd-helper.h"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace pcore {

struct ChatMessage {
    std::string role;
    std::string content;
    std::vector<std::vector<uint8_t>> images;

    ChatMessage() = default;
    ChatMessage(std::string r, std::string c, std::vector<std::vector<uint8_t>> imgs = {})
        : role(std::move(r)), content(std::move(c)), images(std::move(imgs)) {}
};

enum class DraftMode {
    Auto,
    NgramOnly,
    Neural,
    Off
};

enum class QualityPreset {
    Fast,
    Balanced,
    Max
};

inline bool parse_quality(const std::string& raw, QualityPreset& out) {
    std::string s;
    s.reserve(raw.size());
    for (unsigned char c : raw) {
        s.push_back(static_cast<char>(std::tolower(c)));
    }
    if (s == "fast") {
        out = QualityPreset::Fast;
        return true;
    }
    if (s == "balanced") {
        out = QualityPreset::Balanced;
        return true;
    }
    if (s == "max" || s == "max_quality" || s == "quality") {
        out = QualityPreset::Max;
        return true;
    }
    return false;
}

inline const char* quality_name(QualityPreset q) {
    switch (q) {
        case QualityPreset::Fast:     return "fast";
        case QualityPreset::Balanced: return "balanced";
        case QualityPreset::Max:      return "max";
    }
    return "balanced";
}

struct GenerationConfig {
    int max_tokens = 1024;
    float conf_threshold = 0.60f;
    float temperature = 0.0f;
    float top_p = 0.90f;
    float repeat_penalty = 1.08f;
    bool raw_mode = false;
    bool disable_thinking = false;
    DraftMode draft_mode = DraftMode::Auto;
    std::atomic<bool>* cancel_flag = nullptr;
};

inline void apply_quality(GenerationConfig& cfg, QualityPreset q) {
    switch (q) {
        case QualityPreset::Fast:
            cfg.conf_threshold = 0.45f;
            cfg.max_tokens = (std::min)(cfg.max_tokens, 512);
            cfg.disable_thinking = true;
            break;
        case QualityPreset::Balanced:
            break;
        case QualityPreset::Max:
            cfg.conf_threshold = 0.75f;
            cfg.max_tokens = (std::min)(4096, (std::max)(cfg.max_tokens, 2048));
            cfg.disable_thinking = false;
            break;
    }
}

struct GenerationStats {
    int tokens_generated = 0;
    double elapsed_sec = 0.0;
    double ttft_ms = 0.0;
    double tok_per_sec = 0.0;
    int ram_passes = 0;
    int draft_proposed = 0;
    int draft_hits = 0;
    int cached_prefix_tokens = 0;
    int prompt_tokens = 0;
    bool cancelled = false;
    bool neural_auto_paused = false;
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
              bool enable_draft = true,
              bool kv_q4 = false,
              bool allow_auto_skip_draft = true,
              const std::string& mmproj_path = "",
              bool allow_auto_kv_q4 = false)
    {
        std::lock_guard<std::mutex> lock(mu_);
        unload_unlocked();
        last_main_ = main_path;
        last_draft_ = draft_path;
        last_mmproj_ = mmproj_path;
        last_ctx_override_ = ctx_override;
        last_enable_draft_ = enable_draft;
        last_kv_q4_ = kv_q4;
        last_allow_auto_skip_draft_ = allow_auto_skip_draft;
        last_allow_auto_kv_q4_ = allow_auto_kv_q4;
        n_ctx_ = (ctx_override > 0) ? ctx_override : hw.recommended_ctx;
        use_draft_ = enable_draft;

        llama_backend_init();
#if defined(__linux__)
        static std::once_flag numa_flag;
        std::call_once(numa_flag, []() {
            llama_numa_init(GGML_NUMA_STRATEGY_DISTRIBUTE);
        });
#endif

        HardwareProfile planned = hw;
        HardwareAuto::plan_offload(planned, main_path, (enable_draft ? draft_path : ""),
                                   n_ctx_, kv_q4, allow_auto_skip_draft, allow_auto_kv_q4);
        const bool effective_kv_q4 = kv_q4 || planned.auto_kv_q4;
        kv_q4_ = effective_kv_q4;
        {
            std::lock_guard<std::mutex> hlock(hw_mu_);
            hw_ = planned;
            last_error_.clear();
        }
        if (!planned.offload_detail.empty()) {
            std::cerr << "[pcore] " << planned.offload_detail << "\n";
        }
        if (!planned.warning.empty()) {
            std::cerr << "[pcore] " << planned.warning << "\n";
        }

        uint64_t main_file_mb = 0;
        {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(main_path, ec);
            if (!ec) main_file_mb = static_cast<uint64_t>(sz) / (1024ULL * 1024ULL);
        }

        const bool cpu_does_weights = (planned.recommended_ngl_main < 999) || planned.use_moe_cpu_override;
        const uint64_t cpu_wt_mb = (planned.compute_mode == ComputeMode::CPU_ONLY)
            ? main_file_mb
            : planned.cpu_resident_mb;
        const bool ram_fits_repack = (planned.avail_ram_mb == 0)
            || (cpu_wt_mb == 0)
            || (cpu_wt_mb <= (planned.avail_ram_mb * 80ULL) / 100ULL);
        planned.cpu_repack_active = cpu_does_weights && ram_fits_repack;

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = planned.recommended_ngl_main;
        if (cpu_does_weights) {
            // Prevent llama.cpp from downgrading GPU_Host/CPU_REPACK buffers back to plain CPU
            // when mmap is active; skip extra repack buffers if RAM headroom is tight.
            mparams.no_host = true;
            mparams.use_extra_bufts = ram_fits_repack;
        }
#if defined(__APPLE__)
        // Unified Memory on Apple Silicon: mmap is zero-copy; mlock risks memory pressure/swap.
        mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
#else
        const bool safe_mlock = (planned.recommended_ngl_main < 999) &&
                                (planned.avail_ram_mb > 12000) &&
                                (main_file_mb > 0) &&
                                (main_file_mb <= planned.avail_ram_mb / 2) &&
                                (main_file_mb <= 12288);
        mparams.load_mode = safe_mlock ? LLAMA_LOAD_MODE_MMAP_MLOCK : LLAMA_LOAD_MODE_MMAP;
#endif

        std::vector<std::string> moe_patterns;
        std::vector<llama_model_tensor_buft_override> moe_overrides;
        if (planned.use_moe_cpu_override) {
            if (planned.moe_gpu_expert_layers > 0 && planned.n_layer > planned.moe_gpu_expert_layers) {
                moe_patterns.reserve(static_cast<size_t>(planned.n_layer - planned.moe_gpu_expert_layers));
                for (int i = planned.moe_gpu_expert_layers; i < planned.n_layer; ++i) {
                    moe_patterns.push_back("^blk\\." + std::to_string(i) + "\\.ffn_.*_exps\\.weight$");
                }
            } else {
                moe_patterns.push_back("blk\\..*\\.ffn_.*_exps\\.weight");
            }
            moe_overrides.reserve(moe_patterns.size() + 1);
            for (const auto& pat : moe_patterns) {
                moe_overrides.push_back({ pat.c_str(), ggml_backend_cpu_buffer_type() });
            }
            moe_overrides.push_back({ nullptr, nullptr });
            mparams.tensor_buft_overrides = moe_overrides.data();
        }

        model_main_ = llama_model_load_from_file(main_path.c_str(), mparams);
        if (!model_main_) {
            const std::string err = (planned.compute_mode == ComputeMode::GPU_ONLY)
                ? "GPU-only load failed (likely out of VRAM). Switch to Hybrid mode."
                : "Failed to load model.";
            {
                std::lock_guard<std::mutex> hlock(hw_mu_);
                last_error_ = err;
            }
            std::cerr << "[pcore] " << err << "\n";
            return false;
        }

        // Adaptive batch/ubatch sizing based on compute residency & VRAM headroom.
        const bool full_gpu_fast = (planned.compute_mode != ComputeMode::CPU_ONLY) &&
                                   (planned.recommended_ngl_main >= 999) &&
                                   !planned.use_moe_cpu_override &&
                                   (planned.is_cuda || planned.gpu_free_mb >= 6144
#if defined(__APPLE__)
                                    || true
#endif
                                   );
        if (planned.compute_mode == ComputeMode::CPU_ONLY) {
            n_batch_ = 512;
            n_ubatch_ = 512;
        } else if (full_gpu_fast) {
            n_batch_ = 2048;
            n_ubatch_ = 1024;
        } else {
            n_batch_ = 1024;
            n_ubatch_ = 512;
        }
        n_batch_ = (std::max)(1, (std::min)(n_batch_, n_ctx_));
        n_ubatch_ = (std::max)(1, (std::min)(n_ubatch_, n_batch_));
        planned.active_n_batch = n_batch_;
        planned.active_n_ubatch = n_ubatch_;
        planned.swa_compact = true;

        {
            std::lock_guard<std::mutex> hlock(hw_mu_);
            hw_ = planned;
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(n_ctx_);
        cparams.n_batch = static_cast<uint32_t>(n_batch_);
        cparams.n_ubatch = static_cast<uint32_t>(n_ubatch_);
        cparams.n_seq_max = 1;
        cparams.n_threads = planned.p_cores;
        cparams.n_threads_batch = (std::max)(planned.p_cores, planned.total_cores);
        cparams.type_k = effective_kv_q4 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
        cparams.type_v = effective_kv_q4 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cparams.swa_full = false;
        cparams.no_perf = true;
        cparams.op_offload = true;
        cparams.offload_kqv = (planned.compute_mode != ComputeMode::CPU_ONLY);
        cparams.abort_callback = &InferenceEngine::abort_cb;
        cparams.abort_callback_data = this;

        ctx_main_ = llama_init_from_model(model_main_, cparams);
        if (!ctx_main_) {
            const std::string err = (planned.compute_mode == ComputeMode::GPU_ONLY)
                ? "GPU-only context allocation failed (likely out of VRAM). Switch to Hybrid mode."
                : "Failed to allocate model context.";
            unload_unlocked();
            {
                std::lock_guard<std::mutex> hlock(hw_mu_);
                last_error_ = err;
            }
            std::cerr << "[pcore] " << err << "\n";
            return false;
        }

        // Phase-aware dual threadpools:
        // - tp_decode_: pinned strictly to P-Cores for low-latency decode & speculative verify
        // - tp_batch_: uses all physical P+E cores during prompt prefill & vision eval
        const auto p_ids = CpuTopology::p_core_ids();
        const auto all_ids = CpuTopology::all_physical_core_ids();
        tp_decode_ = create_threadpool(p_ids, planned.p_cores, cpu_does_weights, cpu_does_weights ? 50u : 0u, true);
        if (planned.total_cores > planned.p_cores) {
            tp_batch_ = create_threadpool(all_ids, planned.total_cores, false, 0u, false);
        }
        if (tp_decode_) {
            llama_attach_threadpool(ctx_main_, tp_decode_, tp_batch_ ? tp_batch_ : tp_decode_);
        }

        vocab_main_ = llama_model_get_vocab(model_main_);
        n_vocab_ = llama_vocab_n_tokens(vocab_main_);

        if (use_draft_ && !draft_path.empty() && !planned.skip_neural_draft) {
            llama_model_params d_mparams = llama_model_default_params();
            d_mparams.n_gpu_layers = planned.recommended_ngl_draft;
            d_mparams.load_mode = LLAMA_LOAD_MODE_MMAP;

            model_draft_ = llama_model_load_from_file(draft_path.c_str(), d_mparams);
            if (model_draft_) {
                const llama_vocab* v_draft = llama_model_get_vocab(model_draft_);
                if (vocabs_compatible(vocab_main_, v_draft)) {
                    llama_context_params dparams = cparams;
                    dparams.n_threads = planned.draft_threads;
                    dparams.n_threads_batch = planned.draft_threads;
                    ctx_draft_ = llama_init_from_model(model_draft_, dparams);
                    if (ctx_draft_) {
                        tp_draft_ = create_threadpool(p_ids, planned.draft_threads, false, 0u, false);
                        if (tp_draft_) {
                            llama_attach_threadpool(ctx_draft_, tp_draft_, tp_draft_);
                        }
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

#ifdef PCORE_ENABLE_MTMD
        if (!mmproj_path.empty()) {
            std::error_code ec;
            if (std::filesystem::exists(mmproj_path, ec) && std::filesystem::is_regular_file(mmproj_path, ec)) {
                mtmd_context_params mp = mtmd_context_params_default();
                mp.use_gpu = (planned.compute_mode != ComputeMode::CPU_ONLY);
                mp.n_threads = (std::max)(planned.p_cores, planned.total_cores);
                mp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                mp.warmup = false;
                mtmd_ctx_ = mtmd_init_from_file(mmproj_path.c_str(), model_main_, mp);
                if (mtmd_ctx_) {
                    if (mtmd_support_vision(mtmd_ctx_)) {
                        mmproj_name_ = std::filesystem::path(mmproj_path).filename().string();
                        std::cerr << "[pcore] Vision projector loaded: " << mmproj_name_
                                  << (mp.use_gpu ? " (GPU)" : " (CPU)") << "\n";
                    } else {
                        std::cerr << "[pcore] WARNING: mmproj does not support vision: " << mmproj_path << "\n";
                        mtmd_free(mtmd_ctx_);
                        mtmd_ctx_ = nullptr;
                    }
                } else {
                    std::cerr << "[pcore] WARNING: Failed to initialize vision projector: " << mmproj_path << "\n";
                }
            }
        }
#endif

        bool think_cap = false;
        std::string t_start;
        std::string t_end;
        std::vector<std::string> t_ends;
        std::vector<std::string> add_stops;
        try {
            chat_tmpls_ = common_chat_templates_init(model_main_, "");
            if (chat_tmpls_) {
                common_chat_templates_inputs probe;
                common_chat_msg m;
                m.role = "user";
                m.content = "test";
                probe.messages = {m};
                probe.add_generation_prompt = true;
                probe.use_jinja = true;
                probe.enable_thinking = true;
                probe.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
                probe.add_bos = llama_vocab_get_add_bos(vocab_main_);
                probe.add_eos = llama_vocab_get_add_eos(vocab_main_);
                const common_chat_params cp = common_chat_templates_apply(chat_tmpls_.get(), probe);
                think_cap = cp.supports_thinking;
                t_start = cp.thinking_start_tag;
                t_ends = cp.thinking_end_tags;
                if (!t_ends.empty()) t_end = t_ends.front();
                add_stops = cp.additional_stops;
                std::cerr << "[pcore] Chat template: Jinja2"
                          << (think_cap ? (" (thinking: " + t_start + " ... " + t_end + ")") : "")
                          << "\n";
            }
        } catch (const std::exception& e) {
            chat_tmpls_.reset();
            std::cerr << "[pcore] WARNING: Jinja2 template init failed (" << e.what()
                      << "); falling back to built-in llama.cpp formatter.\n";
        }
        think_capable_.store(think_cap, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> hlock(hw_mu_);
            think_start_tag_ = t_start;
            think_end_tag_ = t_end;
        }
        think_end_tags_ = std::move(t_ends);
        additional_stops_ = std::move(add_stops);

        batch_main_ = llama_batch_init(n_batch_, 0, 1);
        if (ctx_draft_) batch_draft_ = llama_batch_init(n_batch_, 0, 1);
        model_name_ = main_path;
        cached_tokens_.clear();
        zero_drafter_.clear();
        observed_tokens_ = 0;
        n_past_draft_ = 0;
        neural_eval_rounds_ = 0;
        neural_draft_ms_ = 0.0;
        neural_main_ms_ = 0.0;
        neural_hits_total_ = 0;
        auto_neural_paused_ = false;
        std::cerr << "[pcore] Tuning: batch=" << n_batch_ << "/" << n_ubatch_
                  << ", swa_compact=ON"
                  << ", cpu_repack=" << (planned.cpu_repack_active ? "ON" : "OFF")
                  << ", kv=" << (effective_kv_q4 ? (planned.auto_kv_q4 ? "Q4_0(auto)" : "Q4_0") : "Q8_0")
                  << ", pools=P:" << planned.p_cores
                  << (tp_batch_ ? ("/Batch:" + std::to_string(planned.total_cores)) : "")
                  << "\n";
        return true;
    }

    bool reload(const HardwareProfile& hw) {
        std::string main_p;
        std::string draft_p;
        std::string mmproj_p;
        int ctx_ov = 0;
        bool en_draft = true;
        bool kv_q4 = false;
        bool auto_skip = true;
        bool auto_kv = false;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (last_main_.empty()) return false;
            main_p = last_main_;
            draft_p = last_draft_;
            mmproj_p = last_mmproj_;
            ctx_ov = last_ctx_override_;
            en_draft = last_enable_draft_;
            kv_q4 = last_kv_q4_;
            auto_skip = last_allow_auto_skip_draft_;
            auto_kv = last_allow_auto_kv_q4_;
        }
        return load(main_p, draft_p, hw, ctx_ov, en_draft, kv_q4, auto_skip, mmproj_p, auto_kv);
    }

    bool reload_with_options(const HardwareProfile& hw,
                             int ctx_override,
                             bool kv_q4,
                             const std::string& mmproj_override,
                             bool allow_auto_kv_q4 = false) {
        std::string main_p;
        std::string draft_p;
        std::string mmproj_p;
        int eff_ctx = 0;
        bool en_draft = true;
        bool auto_skip = true;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (last_main_.empty()) return false;
            main_p = last_main_;
            draft_p = last_draft_;
            mmproj_p = mmproj_override.empty() ? last_mmproj_ : mmproj_override;
            eff_ctx = (ctx_override >= 0) ? ctx_override : last_ctx_override_;
            en_draft = last_enable_draft_;
            auto_skip = last_allow_auto_skip_draft_;
        }
        return load(main_p, draft_p, hw, eff_ctx, en_draft, kv_q4, auto_skip, mmproj_p, allow_auto_kv_q4);
    }

    void unload() {
        std::lock_guard<std::mutex> lock(mu_);
        unload_unlocked();
    }

    void reset_chat() {
        std::lock_guard<std::mutex> lock(mu_);
        clear_cache_unlocked();
    }

    void request_cancel() {
        cancel_requested_.store(true, std::memory_order_relaxed);
    }

    bool has_neural_draft() const {
        std::lock_guard<std::mutex> lock(mu_);
        return ctx_draft_ != nullptr;
    }
    bool neural_auto_paused() const {
        std::lock_guard<std::mutex> lock(mu_);
        return auto_neural_paused_;
    }
    bool is_kv_q4() const {
        std::lock_guard<std::mutex> lock(mu_);
        return kv_q4_;
    }
    int n_ctx() const {
        std::lock_guard<std::mutex> lock(mu_);
        return n_ctx_;
    }
    bool has_vision() const {
        std::lock_guard<std::mutex> lock(mu_);
#ifdef PCORE_ENABLE_MTMD
        return mtmd_ctx_ != nullptr;
#else
        return false;
#endif
    }
    std::string mmproj_name() const {
        std::lock_guard<std::mutex> lock(mu_);
        return mmproj_name_;
    }
    std::string last_mmproj_path() const {
        std::lock_guard<std::mutex> lock(mu_);
        return last_mmproj_;
    }
    bool supports_thinking_toggle() const {
        return think_capable_.load(std::memory_order_relaxed);
    }
    std::string think_start_tag() const {
        std::lock_guard<std::mutex> lock(hw_mu_);
        return think_start_tag_;
    }
    std::string think_end_tag() const {
        std::lock_guard<std::mutex> lock(hw_mu_);
        return think_end_tag_;
    }
    std::string last_error() const {
        std::lock_guard<std::mutex> lock(hw_mu_);
        return last_error_;
    }
    HardwareProfile hardware() const {
        std::lock_guard<std::mutex> lock(hw_mu_);
        return hw_;
    }
    void set_hardware(const HardwareProfile& hw) {
        std::lock_guard<std::mutex> lock(hw_mu_);
        hw_ = hw;
    }
    std::string model_name() const {
        std::lock_guard<std::mutex> lock(mu_);
        return model_name_;
    }

    GenerationStats generate_chat(
        const std::vector<ChatMessage>& messages,
        int max_tokens,
        float conf_threshold,
        bool raw_mode,
        const std::function<void(const std::string&)>& on_token,
        std::vector<llama_token>* output_ids = nullptr)
    {
        GenerationConfig cfg;
        cfg.max_tokens = max_tokens;
        cfg.conf_threshold = conf_threshold;
        cfg.raw_mode = raw_mode;
        cfg.draft_mode = use_draft_ ? DraftMode::Neural : DraftMode::Off;
        return generate_chat(messages, cfg, on_token, output_ids);
    }

    // Multi-turn generation with KV prefix caching, smart 2-stage drafting, sampling, and cancellation
    GenerationStats generate_chat(
        const std::vector<ChatMessage>& messages,
        const GenerationConfig& cfg,
        const std::function<void(const std::string&)>& on_token,
        std::vector<llama_token>* output_ids = nullptr)
    {
        std::lock_guard<std::mutex> lock(mu_);
        cancel_requested_.store(false, std::memory_order_relaxed);
        struct AbortGuard {
            std::atomic<std::atomic<bool>*>& slot;
            explicit AbortGuard(std::atomic<std::atomic<bool>*>& s, std::atomic<bool>* flag) : slot(s) {
                slot.store(flag, std::memory_order_relaxed);
            }
            ~AbortGuard() { slot.store(nullptr, std::memory_order_relaxed); }
        } abort_guard(active_ext_cancel_, cfg.cancel_flag);
        const auto t_req_start = std::chrono::high_resolution_clock::now();
        GenerationStats stats;
        if (!ctx_main_ || messages.empty() || cfg.max_tokens <= 0) return stats;

        struct PoolGuard {
            ggml_threadpool_t tp_dec;
            ggml_threadpool_t tp_bat;
            ggml_threadpool_t tp_dft;
            bool dec_on = false;
            bool bat_on = false;
            bool dft_on = false;
            ~PoolGuard() {
                if (dft_on && tp_dft) ggml_threadpool_pause(tp_dft);
                if (bat_on && tp_bat) ggml_threadpool_pause(tp_bat);
                if (dec_on && tp_dec) ggml_threadpool_pause(tp_dec);
            }
        } pools{tp_decode_, tp_batch_, tp_draft_};

        auto is_cancelled = [&]() {
            return cancel_requested_.load(std::memory_order_relaxed) ||
                   (cfg.cancel_flag && cfg.cancel_flag->load(std::memory_order_relaxed));
        };

        size_t total_images = 0;
        for (const auto& m : messages) total_images += m.images.size();
        const bool has_vision_turn = (total_images > 0);

        const bool use_sampling = (cfg.temperature > 0.01f);
        const bool allow_ngram = !has_vision_turn && use_draft_ && (cfg.draft_mode != DraftMode::Off);
        const bool allow_neural_cfg = allow_ngram && ctx_draft_ != nullptr &&
            (cfg.draft_mode == DraftMode::Auto || cfg.draft_mode == DraftMode::Neural);
        const bool allow_auto_gate = (cfg.draft_mode == DraftMode::Auto);

        std::vector<llama_token> history;
        float* first_logits = nullptr;
        int n_past_main = 0;

        if (has_vision_turn) {
#ifdef PCORE_ENABLE_MTMD
            if (!mtmd_ctx_) return stats;
            clear_cache_unlocked();

            std::vector<ChatMessage> mtmd_msgs;
            mtmd_msgs.reserve(messages.size());
            using BitmapPtr = std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)>;
            std::vector<BitmapPtr> bitmaps;
            bitmaps.reserve(total_images);
            const std::string marker = mtmd_default_marker();

            for (const auto& m : messages) {
                ChatMessage cm;
                cm.role = m.role;
                if (!m.images.empty()) {
                    for (const auto& img : m.images) {
                        if (img.empty()) continue;
                        auto w = mtmd_helper_bitmap_init_from_buf(
                            mtmd_ctx_, img.data(), img.size(), false, mtmd_helper_init_opt_default());
                        if (!w.bitmap) {
                            std::cerr << "[pcore] WARNING: Failed to decode attached image (" << img.size() << " bytes).\n";
                            return stats;
                        }
                        bitmaps.emplace_back(w.bitmap, &mtmd_bitmap_free);
                        cm.content += marker;
                        cm.content += '\n';
                    }
                }
                cm.content += m.content;
                mtmd_msgs.push_back(std::move(cm));
            }
            if (bitmaps.empty()) return stats;

            std::vector<const mtmd_bitmap*> bitmap_ptrs;
            bitmap_ptrs.reserve(bitmaps.size());
            for (const auto& bp : bitmaps) bitmap_ptrs.push_back(bp.get());

            const std::string formatted = format_chat(mtmd_msgs, cfg.raw_mode, cfg.disable_thinking);
            std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
                mtmd_input_chunks_init(), &mtmd_input_chunks_free);
            if (!chunks) return stats;

            mtmd_input_text txt{};
            txt.text = formatted.c_str();
            txt.text_len = formatted.size();
            txt.add_special = true;
            txt.parse_special = true;

            const int32_t tok_rc = mtmd_tokenize(
                mtmd_ctx_, chunks.get(), &txt, bitmap_ptrs.data(), bitmap_ptrs.size());
            if (tok_rc != 0) {
                std::cerr << "[pcore] WARNING: mtmd_tokenize failed (" << tok_rc << ").\n";
                return stats;
            }
            const llama_pos n_pos = mtmd_helper_get_n_pos(chunks.get());
            const size_t n_tok = mtmd_helper_get_n_tokens(chunks.get());
            if (n_pos <= 0 || n_pos >= n_ctx_ - 32) {
                std::cerr << "[pcore] WARNING: Vision prompt exceeds context (" << n_pos << "/" << n_ctx_ << ").\n";
                return stats;
            }
            if (is_cancelled()) {
                clear_cache_unlocked();
                stats.cancelled = true;
                stats.neural_auto_paused = auto_neural_paused_;
                return stats;
            }

            if (pools.tp_bat) {
                ggml_threadpool_resume(pools.tp_bat);
                pools.bat_on = true;
                llama_attach_threadpool(ctx_main_, pools.tp_bat, pools.tp_bat);
            } else if (pools.tp_dec) {
                ggml_threadpool_resume(pools.tp_dec);
                pools.dec_on = true;
                llama_attach_threadpool(ctx_main_, pools.tp_dec, pools.tp_dec);
            }

            llama_pos new_n_past = 0;
            const int32_t eval_rc = mtmd_helper_eval_chunks(
                mtmd_ctx_, ctx_main_, chunks.get(), 0, 0, n_batch_, true, &new_n_past);
            if (eval_rc != 0) {
                std::cerr << "[pcore] WARNING: mtmd_helper_eval_chunks failed (" << eval_rc << ").\n";
                clear_cache_unlocked();
                return stats;
            }
            stats.prompt_tokens = static_cast<int>(n_tok);
            stats.cached_prefix_tokens = 0;
            n_past_main = static_cast<int>(new_n_past);
            first_logits = llama_get_logits_ith(ctx_main_, -1);
            if (!first_logits) {
                clear_cache_unlocked();
                return stats;
            }
            history.reserve(static_cast<size_t>(std::min(cfg.max_tokens, std::max(64, n_ctx_ - n_past_main))));
#else
            return stats;
#endif
        } else {
            std::string formatted = format_chat(messages, cfg.raw_mode, cfg.disable_thinking);
            std::vector<llama_token> tokens(formatted.size() + 64);
            int n_prompt = llama_tokenize(vocab_main_, formatted.c_str(), static_cast<int32_t>(formatted.size()),
                                          tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
            if (n_prompt < 0) {
                tokens.resize(static_cast<size_t>(-n_prompt));
                n_prompt = llama_tokenize(vocab_main_, formatted.c_str(), static_cast<int32_t>(formatted.size()),
                                          tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
            }
            if (n_prompt <= 0) return stats;
            tokens.resize(static_cast<size_t>(n_prompt));
            bool force_reset_cache = false;
            if (n_prompt >= n_ctx_ - 32 && n_ctx_ > 192) {
                const int keep = std::min(128, n_ctx_ / 4);
                const int tail = std::max(64, n_ctx_ - keep - 64);
                if (keep + tail < n_prompt) {
                    std::vector<llama_token> truncated;
                    truncated.reserve(static_cast<size_t>(keep + tail));
                    truncated.insert(truncated.end(), tokens.begin(), tokens.begin() + keep);
                    truncated.insert(truncated.end(), tokens.end() - tail, tokens.end());
                    tokens = std::move(truncated);
                    n_prompt = static_cast<int>(tokens.size());
                    force_reset_cache = true;
                }
            }
            if (n_prompt >= n_ctx_ - 32) return stats;
            stats.prompt_tokens = n_prompt;

            // 1. Prefix caching: find common prefix with KV cache
            int common_len = 0;
            if (force_reset_cache) {
                clear_cache_unlocked();
            } else {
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
            }
            n_past_draft_ = std::min(n_past_draft_, common_len);
            stats.cached_prefix_tokens = common_len;

            history = std::move(tokens);
            history.reserve(n_prompt + std::min(cfg.max_tokens, std::max(64, n_ctx_ - n_prompt)));
            if (allow_ngram) {
                if (static_cast<size_t>(common_len) < observed_tokens_) {
                    zero_drafter_.clear();
                    observed_tokens_ = 0;
                }
                const size_t start_n = std::max<size_t>(3, observed_tokens_ + 1);
                for (size_t n = start_n; n <= history.size(); ++n) {
                    zero_drafter_.observe(std::span<const llama_token>(history).first(n));
                }
                observed_tokens_ = history.size();
            }

            // 2. Chunked prefill only for new tokens starting at common_len
            const bool use_batch_pool = (pools.tp_bat != nullptr) && ((n_prompt - common_len) >= 16);
            if (use_batch_pool) {
                ggml_threadpool_resume(pools.tp_bat);
                pools.bat_on = true;
                llama_attach_threadpool(ctx_main_, pools.tp_bat, pools.tp_bat);
            } else if (pools.tp_dec) {
                ggml_threadpool_resume(pools.tp_dec);
                pools.dec_on = true;
                llama_attach_threadpool(ctx_main_, pools.tp_dec, pools.tp_dec);
            }
            for (int pos = common_len; pos < n_prompt; pos += n_batch_) {
                if (is_cancelled()) {
                    clear_cache_unlocked();
                    stats.cancelled = true;
                    stats.neural_auto_paused = auto_neural_paused_;
                    return stats;
                }
                int chunk = std::min(n_batch_, n_prompt - pos);
                batch_main_.n_tokens = 0;
                for (int i = 0; i < chunk; ++i) {
                    batch_add(batch_main_, history[pos + i], pos + i, (pos + i == n_prompt - 1));
                }
                if (llama_decode(ctx_main_, batch_main_) != 0) {
                    clear_cache_unlocked();
                    return stats;
                }
            }
            n_past_main = n_prompt;
            first_logits = llama_get_logits_ith(ctx_main_, batch_main_.n_tokens - 1);
        }

        std::string stop_tail;
        bool hit_stop = false;
        size_t max_stop_len = 0;
        for (const auto& s : additional_stops_) {
            max_stop_len = (std::max)(max_stop_len, s.size());
        }
        auto emit = [&](llama_token t) {
            const std::string piece = token_to_str(t);
            if (!additional_stops_.empty() && !piece.empty()) {
                stop_tail += piece;
                for (const auto& s : additional_stops_) {
                    if (!s.empty()) {
                        const size_t pos = stop_tail.find(s);
                        if (pos != std::string::npos) {
                            hit_stop = true;
                            const size_t prev_len = stop_tail.size() - piece.size();
                            if (pos > prev_len) {
                                on_token(piece.substr(0, pos - prev_len));
                            }
                            if (output_ids) output_ids->push_back(t);
                            history.push_back(t);
                            ++stats.tokens_generated;
                            return;
                        }
                    }
                }
                if (stop_tail.size() > max_stop_len + 64) {
                    stop_tail.erase(0, stop_tail.size() - (max_stop_len + 64));
                }
            }
            on_token(piece);
            if (output_ids) output_ids->push_back(t);
            history.push_back(t);
            if (allow_ngram) {
                zero_drafter_.observe(history);
                observed_tokens_ = history.size();
            }
            ++stats.tokens_generated;
        };

        llama_token current_tok = use_sampling
            ? sample_top_p(first_logits, history, cfg.temperature, cfg.top_p, cfg.repeat_penalty)
            : greedy(first_logits);
        std::vector<llama_token> guessed;

        int adaptive_k = 6;
        const bool huge_vocab = (n_vocab_ >= 128000);
        int ngram_max_k = (allow_auto_gate && huge_vocab) ? 8 : 16;
        int ngram_cooldown = 0;
        int ngram_win_proposed = 0;
        int ngram_win_hits = 0;
        float dyn_conf = cfg.conf_threshold;
        auto t0 = std::chrono::high_resolution_clock::now();
        stats.ttft_ms = std::chrono::duration<double, std::milli>(t0 - t_req_start).count();

        // Switch back from P+E batch pool to strictly pinned P-Core decode/verify pool.
        if (pools.bat_on && pools.tp_bat) {
            ggml_threadpool_pause(pools.tp_bat);
            pools.bat_on = false;
        }
        if (pools.tp_dec) {
            if (!pools.dec_on) {
                ggml_threadpool_resume(pools.tp_dec);
                pools.dec_on = true;
            }
            llama_attach_threadpool(ctx_main_, pools.tp_dec, pools.tp_dec);
        }

        // 3. Generation loop (2-stage drafting with smart auto-gating + context shifting)
        while (stats.tokens_generated < cfg.max_tokens) {
            if (is_cancelled()) {
                stats.cancelled = true;
                break;
            }
            if (llama_vocab_is_eog(vocab_main_, current_tok)) break;
            if (n_past_main + 4 >= n_ctx_) {
                if (!shift_context_unlocked(n_past_main, history)) break;
            }

            emit(current_tok);
            if (hit_stop || stats.tokens_generated >= cfg.max_tokens) break;

            const int ctx_room = std::max(0, n_ctx_ - n_past_main - 2);
            const int max_ngram_allowed = std::min(ngram_max_k, ctx_room);
            const int max_neural_allowed = std::min(adaptive_k, ctx_room);
            guessed.clear();
            bool ran_ngram_this_step = false;
            bool ran_neural_this_step = false;
            double dt_draft_ms = 0.0;

            if (allow_ngram && ctx_room > 0) {
                if (allow_auto_gate && ngram_cooldown > 0) {
                    --ngram_cooldown;
                } else if (max_ngram_allowed > 0) {
                    zero_drafter_.draft(history, static_cast<size_t>(max_ngram_allowed), guessed);
                    if (guessed.size() < 2) guessed.clear();
                    else ran_ngram_this_step = true;
                }
                if (guessed.empty() && allow_neural_cfg && max_neural_allowed > 0 &&
                    (!allow_auto_gate || !auto_neural_paused_)) {
                    if (pools.tp_dft && !pools.dft_on) {
                        ggml_threadpool_resume(pools.tp_dft);
                        pools.dft_on = true;
                    }
                    auto td0 = std::chrono::steady_clock::now();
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
                        ran_neural_this_step = true;
                        auto d_res = sample_conf(
                            llama_get_logits_ith(ctx_draft_, batch_draft_.n_tokens - 1));
                        for (int k = 0; k < max_neural_allowed; ++k) {
                            if (d_res.token < 0 || d_res.token >= n_vocab_) break;
                            if (llama_vocab_is_eog(vocab_main_, d_res.token)) break;
                            if (vocab_draft_ && llama_vocab_is_eog(vocab_draft_, d_res.token)) break;
                            if (d_res.prob < dyn_conf) break;
                            guessed.push_back(d_res.token);
                            if (k + 1 >= max_neural_allowed || n_past_draft_ + 1 >= n_ctx_) break;
                            batch_draft_.n_tokens = 0;
                            batch_add(batch_draft_, d_res.token, n_past_draft_, true);
                            if (llama_decode(ctx_draft_, batch_draft_) != 0) break;
                            ++n_past_draft_;
                            d_res = sample_conf(llama_get_logits_ith(ctx_draft_, 0));
                        }
                    }
                    auto td1 = std::chrono::steady_clock::now();
                    dt_draft_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                }
            }

            batch_main_.n_tokens = 0;
            batch_add(batch_main_, current_tok, n_past_main, true);
            for (size_t i = 0; i < guessed.size(); ++i) {
                batch_add(batch_main_, guessed[i], n_past_main + 1 + static_cast<int>(i), true);
            }
            stats.draft_proposed += static_cast<int>(guessed.size());
            auto tm0 = ran_neural_this_step ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (llama_decode(ctx_main_, batch_main_) != 0) {
                clear_cache_unlocked();
                return stats;
            }
            double dt_main_ms = 0.0;
            if (ran_neural_this_step) {
                auto tm1 = std::chrono::steady_clock::now();
                dt_main_ms = std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            }
            stats.ram_passes++;

            int accepted = 0;
            llama_token next_tok = 0;
            if (use_sampling) {
                for (size_t i = 0; ; ++i) {
                    float* row = llama_get_logits_ith(ctx_main_, static_cast<int32_t>(i));
                    if (i >= guessed.size()) {
                        next_tok = sample_top_p(row, history, cfg.temperature, cfg.top_p, cfg.repeat_penalty);
                        break;
                    }
                    const llama_token g = guessed[i];
                    if (llama_vocab_is_eog(vocab_main_, g)) {
                        next_tok = sample_top_p(row, history, cfg.temperature, cfg.top_p, cfg.repeat_penalty);
                        break;
                    }
                    bool accept = false;
                    const llama_token sampled = verify_or_sample_top_p(
                        row, history, cfg.temperature, cfg.top_p, cfg.repeat_penalty, g, accept);
                    if (accept) {
                        accepted++;
                        stats.draft_hits++;
                        emit(g);
                        if (hit_stop || stats.tokens_generated >= cfg.max_tokens) {
                            next_tok = g;
                            break;
                        }
                    } else {
                        next_tok = sampled;
                        break;
                    }
                }
            } else {
                next_tok = greedy_penalized(llama_get_logits_ith(ctx_main_, 0), history, cfg.repeat_penalty);
                for (size_t i = 0; i < guessed.size(); ++i) {
                    if (next_tok == guessed[i] && !llama_vocab_is_eog(vocab_main_, next_tok)) {
                        accepted++;
                        stats.draft_hits++;
                        emit(next_tok);
                        if (hit_stop || stats.tokens_generated >= cfg.max_tokens) break;
                        next_tok = greedy_penalized(llama_get_logits_ith(ctx_main_, static_cast<int32_t>(i + 1)),
                                                    history, cfg.repeat_penalty);
                    } else {
                        break;
                    }
                }
            }
            if (hit_stop) break;

            if (allow_auto_gate && ran_neural_this_step && !auto_neural_paused_) {
                neural_draft_ms_ += dt_draft_ms;
                neural_main_ms_ += dt_main_ms;
                neural_hits_total_ += accepted;
                ++neural_eval_rounds_;
                if (neural_eval_rounds_ >= 8) {
                    const double avg_main = neural_main_ms_ / static_cast<double>(neural_eval_rounds_);
                    const double saved_ms = static_cast<double>(neural_hits_total_) * avg_main;
                    if (saved_ms < neural_draft_ms_ * 1.05) {
                        auto_neural_paused_ = true;
                        if (pools.dft_on && pools.tp_dft) {
                            ggml_threadpool_pause(pools.tp_dft);
                            pools.dft_on = false;
                        }
                    }
                }
                if (guessed.size() >= 3 && accepted == static_cast<int>(guessed.size())) {
                    dyn_conf = std::max(0.45f, dyn_conf - 0.03f);
                } else if (guessed.size() >= 2 && accepted == 0) {
                    dyn_conf = std::min(0.78f, dyn_conf + 0.04f);
                }
            }

            if (allow_auto_gate && ran_ngram_this_step && !guessed.empty()) {
                ngram_win_proposed += static_cast<int>(guessed.size());
                ngram_win_hits += accepted;
                if (ngram_win_proposed >= 48) {
                    const double acc = static_cast<double>(ngram_win_hits) /
                                       static_cast<double>(ngram_win_proposed);
                    if (acc < 0.15) {
                        ngram_cooldown = 32;
                        ngram_max_k = huge_vocab ? 4 : 6;
                    } else if (acc >= 0.45) {
                        ngram_max_k = 16;
                    }
                    ngram_win_proposed = 0;
                    ngram_win_hits = 0;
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

        // Preserve KV cache state for the next text chat turn (vision turns reset cache cleanly)
        if (has_vision_turn) {
            clear_cache_unlocked();
        } else {
            history.resize(static_cast<size_t>(n_past_main));
            cached_tokens_ = std::move(history);
            if (allow_ngram) observed_tokens_ = cached_tokens_.size();
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        stats.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
        stats.tok_per_sec = (stats.elapsed_sec > 0.0) ? (stats.tokens_generated / stats.elapsed_sec) : 0.0;
        stats.neural_auto_paused = auto_neural_paused_;
        return stats;
    }

private:
    void clear_cache_unlocked() {
        if (ctx_main_) llama_memory_clear(llama_get_memory(ctx_main_), true);
        if (ctx_draft_) llama_memory_clear(llama_get_memory(ctx_draft_), true);
        cached_tokens_.clear();
        zero_drafter_.clear();
        observed_tokens_ = 0;
        n_past_draft_ = 0;
    }

    bool shift_context_unlocked(int& n_past_main, std::vector<llama_token>& history) {
        if (!ctx_main_) return false;
        auto mem_main = llama_get_memory(ctx_main_);
        if (!llama_memory_can_shift(mem_main)) return false;

        const int n_keep = std::min(128, n_past_main / 4);
        const int n_discard = std::max(64, (n_past_main - n_keep) / 2);
        if (n_discard <= 0 || n_keep + n_discard >= n_past_main) return false;

        if (!llama_memory_seq_rm(mem_main, 0, n_keep, n_keep + n_discard)) return false;
        llama_memory_seq_add(mem_main, 0, n_keep + n_discard, -1, -n_discard);

        if (ctx_draft_) {
            auto mem_draft = llama_get_memory(ctx_draft_);
            if (llama_memory_can_shift(mem_draft) && n_past_draft_ > n_keep + n_discard &&
                llama_memory_seq_rm(mem_draft, 0, n_keep, n_keep + n_discard)) {
                llama_memory_seq_add(mem_draft, 0, n_keep + n_discard, -1, -n_discard);
                n_past_draft_ -= n_discard;
            } else {
                llama_memory_clear(mem_draft, true);
                n_past_draft_ = 0;
            }
        }

        const size_t erase_start = std::min<size_t>(history.size(), static_cast<size_t>(n_keep));
        const size_t erase_end = std::min<size_t>(history.size(), static_cast<size_t>(n_keep + n_discard));
        if (erase_end > erase_start) {
            history.erase(history.begin() + static_cast<ptrdiff_t>(erase_start),
                          history.begin() + static_cast<ptrdiff_t>(erase_end));
        }
        n_past_main -= n_discard;
        zero_drafter_.clear();
        observed_tokens_ = 0;
        for (size_t n = 3; n <= history.size(); ++n) {
            zero_drafter_.observe(std::span<const llama_token>(history).first(n));
        }
        observed_tokens_ = history.size();
        return true;
    }

    void unload_unlocked() {
        if (batch_main_.token) { llama_batch_free(batch_main_); batch_main_ = {}; }
        if (batch_draft_.token) { llama_batch_free(batch_draft_); batch_draft_ = {}; }
#ifdef PCORE_ENABLE_MTMD
        if (mtmd_ctx_) { mtmd_free(mtmd_ctx_); mtmd_ctx_ = nullptr; }
#endif
        mmproj_name_.clear();
        if (ctx_draft_) {
            llama_detach_threadpool(ctx_draft_);
            llama_free(ctx_draft_);
            ctx_draft_ = nullptr;
        }
        if (model_draft_) { llama_model_free(model_draft_); model_draft_ = nullptr; }
        if (ctx_main_) {
            llama_detach_threadpool(ctx_main_);
            llama_free(ctx_main_);
            ctx_main_ = nullptr;
        }
        if (model_main_) { llama_model_free(model_main_); model_main_ = nullptr; }
        if (tp_draft_) { ggml_threadpool_free(tp_draft_); tp_draft_ = nullptr; }
        if (tp_batch_) { ggml_threadpool_free(tp_batch_); tp_batch_ = nullptr; }
        if (tp_decode_) { ggml_threadpool_free(tp_decode_); tp_decode_ = nullptr; }
        vocab_main_ = nullptr;
        vocab_draft_ = nullptr;
        n_vocab_ = 0;
        n_vocab_draft_ = 0;
        kv_q4_ = false;
        cached_tokens_.clear();
        zero_drafter_.clear();
        observed_tokens_ = 0;
        n_past_draft_ = 0;
        neural_eval_rounds_ = 0;
        neural_draft_ms_ = 0.0;
        neural_main_ms_ = 0.0;
        neural_hits_total_ = 0;
        auto_neural_paused_ = false;
        chat_tmpls_.reset();
        think_end_tags_.clear();
        additional_stops_.clear();
        think_capable_.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> hlock(hw_mu_);
            think_start_tag_.clear();
            think_end_tag_.clear();
        }
        model_name_.clear();
    }

    static bool abort_cb(void* data) {
        auto* self = static_cast<InferenceEngine*>(data);
        if (!self) return false;
        if (self->cancel_requested_.load(std::memory_order_relaxed)) return true;
        auto* ext = self->active_ext_cancel_.load(std::memory_order_relaxed);
        return ext && ext->load(std::memory_order_relaxed);
    }

    static ggml_threadpool_t create_threadpool(const std::vector<int>& core_ids,
                                               int n_threads,
                                               bool high_prio,
                                               uint32_t poll,
                                               bool strict_cpu) {
        const int nt = (std::max)(1, (std::min)(n_threads, GGML_MAX_N_THREADS));
        ggml_threadpool_params tp = ggml_threadpool_params_default(nt);
        tp.paused = true;
        tp.poll = poll;
#if defined(_WIN32)
        tp.prio = high_prio ? GGML_SCHED_PRIO_HIGH : GGML_SCHED_PRIO_NORMAL;
#else
        (void)high_prio;
        tp.prio = GGML_SCHED_PRIO_NORMAL;
#endif
#if !defined(__APPLE__)
        int set_cnt = 0;
        for (int id : core_ids) {
            if (set_cnt >= nt) break;
            if (id < 0 || id >= GGML_MAX_N_THREADS) continue;
#if defined(_WIN32)
            if (id >= 64) continue; // ggml-cpu Windows affinity mask uses 64-bit DWORD_PTR
#endif
            tp.cpumask[id] = true;
            ++set_cnt;
        }
        if (set_cnt < nt) {
            std::memset(tp.cpumask, 0, sizeof(tp.cpumask));
            tp.strict_cpu = false;
        } else {
            tp.strict_cpu = strict_cpu;
        }
#else
        (void)core_ids;
        (void)strict_cpu;
        tp.strict_cpu = false;
#endif
        return ggml_threadpool_new(&tp);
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

    static std::string trim_ws(const std::string& s) {
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
        return s.substr(a, b - a);
    }

    std::string strip_assistant_thinking(const std::string& s) const {
        std::string out = s;
        auto remove_span = [&](const std::string& open_tag, const std::string& close_tag) {
            if (open_tag.empty() || close_tag.empty()) return;
            size_t pos = 0;
            while ((pos = out.find(open_tag, pos)) != std::string::npos) {
                const size_t end = out.find(close_tag, pos + open_tag.size());
                if (end == std::string::npos) break;
                out.erase(pos, (end + close_tag.size()) - pos);
            }
        };
        remove_span("<|channel>thought", "<channel|>");
        remove_span("<think>", "</think>");
        if (!think_start_tag_.empty()) {
            for (const auto& end_tag : think_end_tags_) {
                remove_span(think_start_tag_, end_tag);
            }
        }
        return trim_ws(out);
    }

    std::string format_chat(const std::vector<ChatMessage>& msgs, bool raw, bool disable_thinking = false) const {
        if (raw) return msgs.back().content;

        // Primary path: llama.cpp's official Jinja2 template engine supports every GGUF model
        // (Gemma 4, Qwen3/3.5/3.6/3.8, GLM-4, gpt-oss, LFM2.5, DeepSeek-R1, SmolLM3, Mistral, Llama, ...).
        if (chat_tmpls_) {
            try {
                common_chat_templates_inputs inputs;
                inputs.messages.reserve(msgs.size());
                for (const auto& m : msgs) {
                    common_chat_msg cm;
                    cm.role = (m.role == "model") ? "assistant" : m.role;
                    cm.content = (cm.role == "assistant") ? strip_assistant_thinking(m.content) : m.content;
                    inputs.messages.push_back(std::move(cm));
                }
                inputs.add_generation_prompt = true;
                inputs.use_jinja = true;
                inputs.enable_thinking = !disable_thinking;
                inputs.reasoning_format = COMMON_REASONING_FORMAT_NONE;
                inputs.add_bos = vocab_main_ && llama_vocab_get_add_bos(vocab_main_);
                inputs.add_eos = vocab_main_ && llama_vocab_get_add_eos(vocab_main_);
                const common_chat_params cp = common_chat_templates_apply(chat_tmpls_.get(), inputs);
                const std::string rendered = cp.prompt.str();
                if (!rendered.empty()) {
                    return rendered;
                }
            } catch (const std::exception& e) {
                std::cerr << "[pcore] WARNING: Jinja2 chat template failed (" << e.what()
                          << "); falling back to built-in llama.cpp formatter.\n";
            }
        }

        // Secondary fallback: legacy built-in C formatter in llama.cpp.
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
        if (n > 0) {
            return std::string(buf.data(), static_cast<size_t>(n));
        }
        std::cerr << "[pcore] WARNING: Chat template could not be applied; sending raw prompt text.\n";
        return msgs.back().content;
    }

    static llama_token greedy_vocab(const float* logits, int32_t n_vocab) {
        return static_cast<llama_token>(std::max_element(logits, logits + n_vocab) - logits);
    }

    llama_token greedy(const float* logits) const {
        return greedy_vocab(logits, n_vocab_);
    }

    llama_token greedy_penalized(float* logits, std::span<const llama_token> history, float repeat_penalty = 1.08f) const {
        if (repeat_penalty > 1.0f) {
            for (llama_token id : history.last(std::min<size_t>(64, history.size()))) {
                if (id >= 0 && id < n_vocab_) {
                    logits[id] = logits[id] > 0.0f ? logits[id] / repeat_penalty : logits[id] * repeat_penalty;
                }
            }
        }
        return greedy(logits);
    }

    size_t prepare_top_p_distribution(float* logits,
                                      std::span<const llama_token> history,
                                      float temp,
                                      float top_p,
                                      float repeat_penalty,
                                      llama_token& best_id_out) const {
        if (repeat_penalty > 1.0f) {
            for (llama_token id : history.last(std::min<size_t>(64, history.size()))) {
                if (id >= 0 && id < n_vocab_) {
                    logits[id] = logits[id] > 0.0f ? logits[id] / repeat_penalty : logits[id] * repeat_penalty;
                }
            }
        }
        float max_val = logits[0];
        llama_token best_id = 0;
        for (int32_t i = 1; i < n_vocab_; ++i) {
            if (logits[i] > max_val) {
                max_val = logits[i];
                best_id = i;
            }
        }
        best_id_out = best_id;
        if (temp <= 0.01f) return 0;

        const float cutoff = max_val - 12.0f * temp;
        sample_cands_.clear();
        for (int32_t i = 0; i < n_vocab_; ++i) {
            if (logits[i] >= cutoff) {
                sample_cands_.push_back({logits[i], i});
            }
        }
        if (sample_cands_.empty()) return 0;

        auto cmp = [](const auto& a, const auto& b) { return a.first > b.first; };
        if (sample_cands_.size() > 128) {
            std::partial_sort(sample_cands_.begin(), sample_cands_.begin() + 128, sample_cands_.end(), cmp);
            sample_cands_.resize(128);
        } else {
            std::sort(sample_cands_.begin(), sample_cands_.end(), cmp);
        }

        const double inv_temp = 1.0 / static_cast<double>(temp);
        sample_probs_.resize(sample_cands_.size());
        double total = 0.0;
        for (size_t i = 0; i < sample_cands_.size(); ++i) {
            double p = std::exp((static_cast<double>(sample_cands_[i].first) - static_cast<double>(max_val)) * inv_temp);
            sample_probs_[i] = p;
            total += p;
        }
        if (total <= 0.0) return 0;

        const double target_mass = static_cast<double>(std::clamp(top_p, 0.05f, 1.0f)) * total;
        size_t keep = 0;
        double cum = 0.0;
        for (; keep < sample_probs_.size(); ++keep) {
            cum += sample_probs_[keep];
            if (cum >= target_mass) {
                ++keep;
                break;
            }
        }
        if (keep == 0) keep = 1;
        if (keep > sample_probs_.size()) keep = sample_probs_.size();

        double kept_sum = 0.0;
        for (size_t i = 0; i < keep; ++i) kept_sum += sample_probs_[i];
        if (kept_sum <= 0.0) return 0;
        const double inv_sum = 1.0 / kept_sum;
        for (size_t i = 0; i < keep; ++i) sample_probs_[i] *= inv_sum;
        return keep;
    }

    llama_token sample_top_p(float* logits,
                             std::span<const llama_token> history,
                             float temp,
                             float top_p,
                             float repeat_penalty) const {
        llama_token best_id = 0;
        const size_t keep = prepare_top_p_distribution(logits, history, temp, top_p, repeat_penalty, best_id);
        if (keep == 0) return best_id;

        std::uniform_real_distribution<double> dist(0.0, 1.0);
        double r = dist(rng_);
        double acc = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            acc += sample_probs_[i];
            if (r <= acc) return sample_cands_[i].second;
        }
        return sample_cands_[keep - 1].second;
    }

    // Exact speculative rejection sampling for a deterministic (greedy/n-gram) draft token g.
    // Accepts with probability p(g), otherwise resamples from p(x) normalized without g.
    llama_token verify_or_sample_top_p(float* logits,
                                       std::span<const llama_token> history,
                                       float temp,
                                       float top_p,
                                       float repeat_penalty,
                                       llama_token guessed_tok,
                                       bool& accepted_out) const {
        llama_token best_id = 0;
        const size_t keep = prepare_top_p_distribution(logits, history, temp, top_p, repeat_penalty, best_id);
        if (keep == 0) {
            accepted_out = (guessed_tok == best_id);
            return best_id;
        }

        double p_guess = 0.0;
        size_t guess_idx = keep;
        for (size_t i = 0; i < keep; ++i) {
            if (sample_cands_[i].second == guessed_tok) {
                p_guess = sample_probs_[i];
                guess_idx = i;
                break;
            }
        }

        std::uniform_real_distribution<double> dist(0.0, 1.0);
        if (p_guess >= 1.0 - 1e-12 || (p_guess > 0.0 && dist(rng_) < p_guess)) {
            accepted_out = true;
            return guessed_tok;
        }

        accepted_out = false;
        const double rem_mass = 1.0 - p_guess;
        if (rem_mass <= 1e-12) {
            return best_id;
        }
        double r = dist(rng_) * rem_mass;
        double acc = 0.0;
        llama_token fallback = best_id;
        for (size_t i = 0; i < keep; ++i) {
            if (i == guess_idx) continue;
            fallback = sample_cands_[i].second;
            acc += sample_probs_[i];
            if (r <= acc) return sample_cands_[i].second;
        }
        return fallback;
    }

    SampleResult sample_conf(const float* src) const {
        const int32_t nv = (n_vocab_draft_ > 0) ? n_vocab_draft_ : n_vocab_;
        float max_val = src[0];
        float second_max = -1e30f;
        llama_token best_id = 0;
        for (int32_t i = 1; i < nv; ++i) {
            const float v = src[i];
            if (v > max_val) {
                second_max = max_val;
                max_val = v;
                best_id = i;
            } else if (v > second_max) {
                second_max = v;
            }
        }
        if (max_val - second_max >= 12.0f) {
            return {best_id, 0.99999f};
        }
        double sum_exp = 0.0;
        for (int32_t i = 0; i < nv; ++i) {
            const float diff = src[i] - max_val;
            if (diff > -10.0f) sum_exp += std::exp(static_cast<double>(diff));
        }
        float prob = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
        return {best_id, prob};
    }

    mutable std::mutex mu_;
    mutable std::mutex hw_mu_;
    std::atomic<bool> cancel_requested_{false};
    std::atomic<std::atomic<bool>*> active_ext_cancel_{nullptr};
    std::atomic<bool> think_capable_{false};
    common_chat_templates_ptr chat_tmpls_;
    std::string think_start_tag_;
    std::string think_end_tag_;
    std::vector<std::string> think_end_tags_;
    std::vector<std::string> additional_stops_;
    mutable std::mt19937 rng_{std::random_device{}()};
    mutable std::vector<std::pair<float, llama_token>> sample_cands_;
    mutable std::vector<double> sample_probs_;
    HardwareProfile hw_;
    std::string last_error_;
    std::string last_main_;
    std::string last_draft_;
    std::string last_mmproj_;
    int last_ctx_override_ = 0;
    bool last_enable_draft_ = true;
    bool last_kv_q4_ = false;
    bool last_allow_auto_skip_draft_ = true;
    bool last_allow_auto_kv_q4_ = false;
    std::string model_name_;
    std::string mmproj_name_;
    llama_model* model_main_ = nullptr;
    llama_context* ctx_main_ = nullptr;
    llama_model* model_draft_ = nullptr;
    llama_context* ctx_draft_ = nullptr;
    ggml_threadpool_t tp_decode_ = nullptr;
    ggml_threadpool_t tp_batch_ = nullptr;
    ggml_threadpool_t tp_draft_ = nullptr;
#ifdef PCORE_ENABLE_MTMD
    mtmd_context* mtmd_ctx_ = nullptr;
#endif
    const llama_vocab* vocab_main_ = nullptr;
    const llama_vocab* vocab_draft_ = nullptr;
    llama_batch batch_main_{};
    llama_batch batch_draft_{};
    std::vector<llama_token> cached_tokens_;
    ZeroModelDrafter zero_drafter_;
    size_t observed_tokens_ = 0;
    int n_past_draft_ = 0;
    int32_t n_vocab_ = 0;
    int32_t n_vocab_draft_ = 0;
    int n_ctx_ = 4096;
    int n_batch_ = 1024;
    int n_ubatch_ = 512;
    bool use_draft_ = true;
    bool kv_q4_ = false;
    int neural_eval_rounds_ = 0;
    double neural_draft_ms_ = 0.0;
    double neural_main_ms_ = 0.0;
    int neural_hits_total_ = 0;
    bool auto_neural_paused_ = false;
};

} // namespace pcore
