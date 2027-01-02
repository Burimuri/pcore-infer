#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace pcore {

constexpr uint64_t kVramReserveMb = 1200;
constexpr uint64_t kComputeMainMb = 512;
constexpr uint64_t kComputeDraftMb = 128;
constexpr uint64_t kSmallFullGpuMaxMb = 4200;

struct GgufLayout {
    bool ok = false;
    bool is_moe = false;
    int n_layer = 0;
    uint32_t shared_kv_layers = 0;
    uint32_t sliding_window = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim_k = 0;
    uint32_t head_dim_v = 0;
    uint32_t head_dim_k_swa = 0;
    uint32_t head_dim_v_swa = 0;
    uint32_t kv_lora_rank = 0;
    uint32_t mla_rope_dim = 0;
    std::vector<uint32_t> head_count_kv_arr;
    std::vector<uint8_t> is_swa_arr;
    std::vector<uint8_t> is_recurrent_arr;
    uint64_t file_bytes = 0;
    uint64_t layer_bytes = 0;   // sum of blk.* tensors
    uint64_t expert_bytes = 0;  // sum of blk.*.ffn_*_exps.weight tensors
    uint64_t other_bytes = 0;   // sum of non-blk.* tensors
};

struct OffloadPlan {
    int ngl_main = 0;
    int ngl_draft = 0;
    bool moe_cpu_override = false;
    int moe_cpu_start_layer = 0;
    bool skip_neural_draft = false;
    bool shared_kv_aligned = false;
    bool auto_kv_q4 = false;
    uint64_t kv_main_mb = 0;
    uint64_t kv_draft_mb = 0;
    uint64_t main_gpu_mb = 0;
    uint64_t cpu_resident_mb = 0;
    uint64_t need_full_mb = 0;
    std::string detail;
    std::string warning;
};

inline uint64_t bytes_to_mib_ceil(uint64_t bytes) {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    return (bytes == 0) ? 0ULL : ((bytes + kMiB - 1ULL) / kMiB);
}

inline uint64_t estimate_kv_mb(const GgufLayout& l, int n_ctx, bool kv_q4) {
    if (!l.ok || l.n_layer <= 0 || n_ctx <= 0) {
        return 0;
    }
    const int n_kv_layers = (l.shared_kv_layers < static_cast<uint32_t>(l.n_layer))
        ? (l.n_layer - static_cast<int>(l.shared_kv_layers))
        : l.n_layer;
    const double bpe = kv_q4 ? (18.0 / 32.0) : (34.0 / 32.0);
    // Match engine_core.hpp n_ubatch = 512 so SWA KV sizing stays conservative.
    const uint64_t swa_ctx = (l.sliding_window > 0)
        ? (std::min)(static_cast<uint64_t>(n_ctx), static_cast<uint64_t>(l.sliding_window) + uint64_t{512})
        : static_cast<uint64_t>(n_ctx);

    double elems = 0.0;
    for (int il = 0; il < n_kv_layers; ++il) {
        const size_t idx = static_cast<size_t>(il);
        // Recurrent / linear-attention layers (e.g., Qwen3.5 Gated DeltaNet) keep a tiny
        // fixed state rather than a growing token KV cache.
        if (idx < l.is_recurrent_arr.size() && l.is_recurrent_arr[idx] != 0) {
            continue;
        }
        const bool swa = (idx < l.is_swa_arr.size()) && (l.is_swa_arr[idx] != 0) && (l.sliding_window > 0);
        const uint64_t layer_ctx = swa ? swa_ctx : static_cast<uint64_t>(n_ctx);
        if (l.kv_lora_rank > 0) {
            // MLA (Multi-head Latent Attention, e.g. GLM/DeepSeek) caches one latent vector per token.
            const uint32_t width = l.kv_lora_rank + l.mla_rope_dim;
            elems += static_cast<double>(layer_ctx) * static_cast<double>(width);
            continue;
        }
        const uint32_t kv_h = (idx < l.head_count_kv_arr.size())
            ? l.head_count_kv_arr[idx]
            : l.n_head_kv;
        if (kv_h == 0) continue;
        const uint32_t hd_k = (swa && l.head_dim_k_swa > 0) ? l.head_dim_k_swa : l.head_dim_k;
        const uint32_t hd_v = (swa && l.head_dim_v_swa > 0) ? l.head_dim_v_swa : l.head_dim_v;
        elems += static_cast<double>(layer_ctx)
               * static_cast<double>(kv_h)
               * static_cast<double>(hd_k + hd_v);
    }
    if (elems <= 0.0) return 0ULL;
    const double mib = (elems * bpe) / (1024.0 * 1024.0);
    return (mib <= 0.0) ? 0ULL : static_cast<uint64_t>(mib + 0.999);
}

inline OffloadPlan plan_hybrid(uint64_t free_mb,
                               uint64_t total_mb,
                               const GgufLayout& main,
                               const GgufLayout* draft,
                               int n_ctx,
                               bool kv_q4,
                               bool allow_auto_skip_draft = true,
                               uint64_t vram_reserve_mb = kVramReserveMb) {
    (void)total_mb;
    OffloadPlan plan;
    plan.kv_main_mb = estimate_kv_mb(main, n_ctx, kv_q4);
    uint64_t budget = (free_mb > vram_reserve_mb) ? (free_mb - vram_reserve_mb) : 0ULL;

    const uint64_t main_file_mb = bytes_to_mib_ceil(main.file_bytes);
    const uint64_t main_overhead = plan.kv_main_mb + kComputeMainMb;
    const uint64_t main_full_need = main_file_mb + main_overhead;
    plan.need_full_mb = main_full_need;

    const bool has_draft = (draft != nullptr && draft->ok);
    uint64_t draft_need = 0;
    if (has_draft) {
        plan.kv_draft_mb = estimate_kv_mb(*draft, n_ctx, kv_q4);
        draft_need = bytes_to_mib_ceil(draft->file_bytes) + plan.kv_draft_mb + kComputeDraftMb;
    }

    // Small/medium models (<= ~4B Q4) that fit completely in free VRAM run lowest-latency
    // directly on the GPU with lightweight N-gram drafting instead of loading an extra draft model.
    if (allow_auto_skip_draft && main.ok && main.n_layer > 0 &&
        main_file_mb <= kSmallFullGpuMaxMb && main_full_need <= budget) {
        plan.ngl_main = 999;
        plan.ngl_draft = 0;
        plan.skip_neural_draft = has_draft;
        plan.main_gpu_mb = main_file_mb;
        plan.cpu_resident_mb = 0;
        plan.detail = "Hybrid plan: main all " + std::to_string(main.n_layer) + "/"
                    + std::to_string(main.n_layer) + " layers on GPU";
        if (plan.skip_neural_draft) {
            plan.detail += ", N-gram drafting (skipping neural draft for small full-GPU model)";
        }
        plan.detail += ", KV " + std::to_string(plan.kv_main_mb) + " MB, "
                     + std::to_string(vram_reserve_mb) + " MB VRAM reserve, "
                     + std::to_string(free_mb) + " MB free";
        return plan;
    }

    // Never let a draft model kick a fitting main model off the GPU:
    // if main fits alone in VRAM, keep 100% of main on GPU and only load draft on GPU if both fit.
    if (main.ok && main.n_layer > 0 && main_full_need <= budget) {
        plan.ngl_main = 999;
        plan.main_gpu_mb = main_file_mb;
        plan.cpu_resident_mb = 0;
        bool draft_on_gpu = false;
        if (has_draft) {
            if (main_full_need + draft_need <= budget) {
                plan.ngl_draft = 999;
                draft_on_gpu = true;
            } else {
                plan.ngl_draft = 0;
                plan.skip_neural_draft = allow_auto_skip_draft;
            }
        }
        plan.detail = "Hybrid plan: main all " + std::to_string(main.n_layer) + "/"
                    + std::to_string(main.n_layer) + " layers on GPU";
        if (has_draft) {
            plan.detail += draft_on_gpu ? ", draft on GPU"
                         : (plan.skip_neural_draft ? ", N-gram drafting (keeping 100% of main on GPU)" : ", draft on CPU");
        }
        plan.detail += ", KV " + std::to_string(plan.kv_main_mb) + " MB, "
                     + std::to_string(vram_reserve_mb) + " MB VRAM reserve, "
                     + std::to_string(free_mb) + " MB free";
        return plan;
    }

    if (!main.ok || main.n_layer <= 0) {
        if (has_draft && draft_need <= budget) {
            plan.ngl_draft = 999;
        }
        plan.ngl_main = 0;
        plan.cpu_resident_mb = main_file_mb;
        plan.detail = "Hybrid plan: unknown GGUF layout, keeping main model on CPU ("
                    + std::to_string(free_mb) + " MB free, "
                    + std::to_string(vram_reserve_mb) + " MB reserve)";
        return plan;
    }

    const uint64_t main_budget = (budget > main_overhead) ? (budget - main_overhead) : 0ULL;

    // For any MoE model larger than the remaining VRAM budget (regardless of GPU size:
    // 4 GB, 8 GB, 12 GB, 16 GB, 24 GB+), keep Attention/Router/Shared Experts/KV/output
    // on the GPU and offload only the large expert tensors to pinned P-Cores.
    plan.moe_cpu_override = main.is_moe && (main_file_mb > main_budget);

    const uint64_t active_layer_bytes =
        (plan.moe_cpu_override && main.layer_bytes > main.expert_bytes)
            ? (main.layer_bytes - main.expert_bytes)
            : main.layer_bytes;
    const uint64_t per_layer_mb = (std::max)(
        uint64_t{1},
        bytes_to_mib_ceil(active_layer_bytes / static_cast<uint64_t>(main.n_layer)));
    const uint64_t other_mb = bytes_to_mib_ceil(main.other_bytes);
    const uint64_t all_active_need = per_layer_mb * static_cast<uint64_t>(main.n_layer) + other_mb;

    bool draft_on_gpu = false;
    uint64_t layer_budget = main_budget;
    if (has_draft) {
        if (plan.moe_cpu_override && all_active_need <= main_budget && all_active_need + draft_need > main_budget) {
            // Keep all active MoE layers on GPU instead of sacrificing layers for the draft model.
            plan.ngl_draft = 0;
            plan.skip_neural_draft = allow_auto_skip_draft;
        } else if (draft_need <= layer_budget) {
            plan.ngl_draft = 999;
            layer_budget -= draft_need;
            draft_on_gpu = true;
        } else {
            plan.ngl_draft = 0;
        }
    }

    const uint64_t fit = layer_budget / per_layer_mb;
    if (fit >= static_cast<uint64_t>(main.n_layer)) {
        const uint64_t used_layers_mb = per_layer_mb * static_cast<uint64_t>(main.n_layer);
        const uint64_t rem = (layer_budget > used_layers_mb) ? (layer_budget - used_layers_mb) : 0ULL;
        if (rem >= other_mb) {
            plan.ngl_main = 999;
            plan.main_gpu_mb = used_layers_mb + other_mb;
            if (plan.moe_cpu_override && main.expert_bytes > 0 && main.n_layer > 1) {
                const uint64_t rem_exp = rem - other_mb;
                const uint64_t per_exp_mb = (std::max)(
                    uint64_t{1},
                    bytes_to_mib_ceil(main.expert_bytes / static_cast<uint64_t>(main.n_layer)));
                const uint64_t max_gpu_exp = static_cast<uint64_t>(main.n_layer - 1);
                const uint64_t gpu_exp = (std::min)(max_gpu_exp, rem_exp / per_exp_mb);
                if (gpu_exp > 0) {
                    plan.moe_cpu_start_layer = static_cast<int>(gpu_exp);
                    plan.main_gpu_mb += gpu_exp * per_exp_mb;
                }
            }
        } else {
            plan.ngl_main = main.n_layer;
            plan.main_gpu_mb = used_layers_mb;
        }
    } else {
        plan.ngl_main = static_cast<int>(fit);
        plan.main_gpu_mb = per_layer_mb * static_cast<uint64_t>(plan.ngl_main);
    }

    // Protect models with shared KV caches (e.g., Gemma 4, Gemma 3n) from splitting consumer
    // layers away from their KV producer layers across CPU and GPU.
    if (main.shared_kv_layers > 0 &&
        main.shared_kv_layers < static_cast<uint32_t>(main.n_layer) &&
        plan.ngl_main < main.n_layer) {
        const int n_kv_owned = main.n_layer - static_cast<int>(main.shared_kv_layers);
        if (plan.ngl_main > n_kv_owned) {
            plan.ngl_main = n_kv_owned;
            plan.main_gpu_mb = per_layer_mb * static_cast<uint64_t>(plan.ngl_main);
            plan.shared_kv_aligned = true;
        }
    }

    plan.cpu_resident_mb = (main_file_mb > plan.main_gpu_mb) ? (main_file_mb - plan.main_gpu_mb) : 0ULL;

    std::string layers_str = (plan.ngl_main >= 999)
        ? ("all " + std::to_string(main.n_layer) + "/" + std::to_string(main.n_layer))
        : (std::to_string(plan.ngl_main) + "/" + std::to_string(main.n_layer));

    plan.detail = "Hybrid plan: main " + layers_str + " layers on GPU";
    if (has_draft) {
        plan.detail += draft_on_gpu ? ", draft on GPU"
                     : (plan.skip_neural_draft ? ", N-gram drafting (keeping active MoE layers on GPU)" : ", draft on CPU");
    }
    if (plan.moe_cpu_override) {
        if (plan.moe_cpu_start_layer > 0) {
            plan.detail += ", MoE experts " + std::to_string(plan.moe_cpu_start_layer)
                        + "/" + std::to_string(main.n_layer) + " on GPU";
        } else {
            plan.detail += ", MoE experts on CPU";
        }
    }
    if (plan.shared_kv_aligned) {
        plan.detail += ", shared-KV aligned";
    }
    plan.detail += ", KV " + std::to_string(plan.kv_main_mb) + " MB, "
                 + std::to_string(vram_reserve_mb) + " MB VRAM reserve, "
                 + std::to_string(free_mb) + " MB free";
    return plan;
}

inline OffloadPlan plan_hybrid_smart(uint64_t free_mb,
                                     uint64_t total_mb,
                                     const GgufLayout& main,
                                     const GgufLayout* draft,
                                     int n_ctx,
                                     bool kv_q4_forced,
                                     bool allow_auto_kv_q4,
                                     bool allow_auto_skip_draft = true,
                                     uint64_t vram_reserve_mb = kVramReserveMb) {
    OffloadPlan plan = plan_hybrid(free_mb, total_mb, main, draft, n_ctx, kv_q4_forced,
                                   allow_auto_skip_draft, vram_reserve_mb);
    if (!kv_q4_forced && allow_auto_kv_q4 && main.ok && main.n_layer > 0 &&
        (plan.ngl_main < 999 || plan.moe_cpu_override)) {
        OffloadPlan q4 = plan_hybrid(free_mb, total_mb, main, draft, n_ctx, true,
                                     allow_auto_skip_draft, vram_reserve_mb);
        const bool q4_full = (q4.ngl_main >= 999 && !q4.moe_cpu_override);
        const bool q4_more_layers = (q4.ngl_main > plan.ngl_main + 1);
        const bool q4_more_experts = (q4.moe_cpu_override && plan.moe_cpu_override &&
                                      q4.moe_cpu_start_layer > plan.moe_cpu_start_layer + 1);
        if (q4_full || q4_more_layers || q4_more_experts) {
            q4.auto_kv_q4 = true;
            q4.detail += ", auto KV Q4_0";
            return q4;
        }
    }
    return plan;
}

inline OffloadPlan plan_gpu_only(uint64_t free_mb,
                                 const GgufLayout& main,
                                 const GgufLayout* draft,
                                 int n_ctx,
                                 bool kv_q4) {
    OffloadPlan plan;
    plan.ngl_main = 999;
    plan.ngl_draft = 999;
    plan.moe_cpu_override = false;
    plan.kv_main_mb = estimate_kv_mb(main, n_ctx, kv_q4);

    uint64_t need = bytes_to_mib_ceil(main.file_bytes) + plan.kv_main_mb + kComputeMainMb;
    if (draft && draft->ok) {
        plan.kv_draft_mb = estimate_kv_mb(*draft, n_ctx, kv_q4);
        need += bytes_to_mib_ceil(draft->file_bytes) + plan.kv_draft_mb + kComputeDraftMb;
    }
    plan.need_full_mb = need;
    plan.main_gpu_mb = bytes_to_mib_ceil(main.file_bytes);

    plan.detail = "GPU-Only plan: full offload (ngl=999), est. " + std::to_string(need)
                + " MB needed, " + std::to_string(free_mb) + " MB free";
    if (need > free_mb) {
        plan.warning = "WARNING: GPU-only mode needs ~" + std::to_string(need)
                     + " MB VRAM but only " + std::to_string(free_mb)
                     + " MB is free. The driver may spill into slow shared memory or the load may fail. "
                       "Use --mode hybrid (or the Hybrid button) for automatic GPU+CPU splitting.";
    }
    return plan;
}

} // namespace pcore
