#pragma once
#include "gguf_loader.hpp"
#include "kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace pcore::core {

struct ModelConfig {
    int n_layers = 0;
    int dim = 0;
    int hidden_dim = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int vocab_size = 0;
    int max_seq_len = 2048;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
};

struct LayerWeights {
    const TensorInfo* attn_norm = nullptr;
    const TensorInfo* wq = nullptr;
    const TensorInfo* wk = nullptr;
    const TensorInfo* wv = nullptr;
    const TensorInfo* wo = nullptr;
    const TensorInfo* bq = nullptr;
    const TensorInfo* bk = nullptr;
    const TensorInfo* bv = nullptr;
    const TensorInfo* ffn_norm = nullptr;
    const TensorInfo* w_gate = nullptr;
    const TensorInfo* w_up = nullptr;
    const TensorInfo* w_down = nullptr;
};

class TransformerEngine {
public:
    bool load(const GgufFile& gguf, int n_threads, int max_seq_len = 2048) {
        std::string arch = gguf.get_str("general.architecture", "llama");
        cfg_.n_layers   = static_cast<int>(gguf.get_u64(arch + ".block_count"));
        cfg_.dim        = static_cast<int>(gguf.get_u64(arch + ".embedding_length"));
        cfg_.hidden_dim = static_cast<int>(gguf.get_u64(arch + ".feed_forward_length"));
        cfg_.n_heads    = static_cast<int>(gguf.get_u64(arch + ".attention.head_count"));
        cfg_.n_kv_heads = static_cast<int>(gguf.get_u64(arch + ".attention.head_count_kv", cfg_.n_heads));
        cfg_.head_dim   = cfg_.dim / std::max(1, cfg_.n_heads);
        cfg_.rms_eps    = static_cast<float>(gguf.get_f64(arch + ".attention.layer_norm_rms_epsilon", 1e-5));
        cfg_.rope_theta = static_cast<float>(gguf.get_f64(arch + ".rope.freq_base", 10000.0));
        if (max_seq_len <= 0) return false;
        cfg_.max_seq_len = static_cast<int>(std::min<uint64_t>(
            max_seq_len, gguf.get_u64(arch + ".context_length", max_seq_len)));
        if (cfg_.max_seq_len == 0) return false;

        tok_embd_   = gguf.find_tensor("token_embd.weight");
        output_norm_= gguf.find_tensor("output_norm.weight");
        output_w_   = gguf.find_tensor("output.weight");
        if (!output_w_) output_w_ = tok_embd_;

        if (cfg_.n_layers <= 0 || cfg_.dim <= 0 || cfg_.hidden_dim <= 0 ||
            cfg_.n_heads <= 0 || cfg_.n_kv_heads <= 0 || cfg_.dim % cfg_.n_heads != 0 ||
            cfg_.n_heads % cfg_.n_kv_heads != 0 || cfg_.head_dim % 2 != 0) return false;
        if (!tok_embd_ || tok_embd_->dims.size() != 2) return false;
        cfg_.vocab_size = static_cast<int>(tok_embd_->dims[1]);
        if (cfg_.vocab_size <= 0 || !matrix(tok_embd_, cfg_.dim, cfg_.vocab_size) ||
            !matrix(output_w_, cfg_.dim, cfg_.vocab_size) || !f32_vector(output_norm_, cfg_.dim))
            return false;
        const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;

        layers_.resize(cfg_.n_layers);
        for (int l = 0; l < cfg_.n_layers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            auto& lw = layers_[l];
            lw.attn_norm = gguf.find_tensor(p + "attn_norm.weight");
            lw.wq        = gguf.find_tensor(p + "attn_q.weight");
            lw.wk        = gguf.find_tensor(p + "attn_k.weight");
            lw.wv        = gguf.find_tensor(p + "attn_v.weight");
            lw.wo        = gguf.find_tensor(p + "attn_output.weight");
            lw.bq        = gguf.find_tensor(p + "attn_q.bias");
            lw.bk        = gguf.find_tensor(p + "attn_k.bias");
            lw.bv        = gguf.find_tensor(p + "attn_v.bias");
            lw.ffn_norm  = gguf.find_tensor(p + "ffn_norm.weight");
            lw.w_gate    = gguf.find_tensor(p + "ffn_gate.weight");
            lw.w_up      = gguf.find_tensor(p + "ffn_up.weight");
            lw.w_down    = gguf.find_tensor(p + "ffn_down.weight");
            if (!f32_vector(lw.attn_norm, cfg_.dim) || !f32_vector(lw.ffn_norm, cfg_.dim) ||
                !matrix(lw.wq, cfg_.dim, cfg_.dim) || !matrix(lw.wo, cfg_.dim, cfg_.dim) ||
                !matrix(lw.wk, cfg_.dim, kv_dim) || !matrix(lw.wv, cfg_.dim, kv_dim) ||
                !matrix(lw.w_gate, cfg_.dim, cfg_.hidden_dim) || !matrix(lw.w_up, cfg_.dim, cfg_.hidden_dim) ||
                !matrix(lw.w_down, cfg_.hidden_dim, cfg_.dim) || (lw.bq && !f32_vector(lw.bq, cfg_.dim)) ||
                (lw.bk && !f32_vector(lw.bk, kv_dim)) || (lw.bv && !f32_vector(lw.bv, kv_dim))) return false;
        }

        const size_t lanes = std::min(prompt_tile, cfg_.max_seq_len);
        x_.resize(lanes * cfg_.dim);
        xb_.resize(lanes * cfg_.dim);
        q_.resize(lanes * cfg_.dim);
        att_.resize(static_cast<size_t>(cfg_.n_heads) * cfg_.max_seq_len);
        hb_.resize(lanes * cfg_.hidden_dim);
        hb2_.resize(lanes * cfg_.hidden_dim);
        logits_.resize(cfg_.vocab_size);

        k_cache_.resize(static_cast<size_t>(cfg_.n_layers) * cfg_.max_seq_len * kv_dim);
        v_cache_.resize(static_cast<size_t>(cfg_.n_layers) * cfg_.max_seq_len * kv_dim);

        rope_cache_.init(cfg_.max_seq_len, cfg_.head_dim, cfg_.rope_theta);
        pool_ = std::make_unique<ThreadPool>(n_threads);
        return true;
    }

    const ModelConfig& config() const { return cfg_; }

    const float* forward(int32_t token, int pos) {
        return prefill(std::span<const int32_t>(&token, 1), pos);
    }

    // Only the last logit row is needed to predict a continuation. Validate
    // the whole range before any tile can change the caller's KV prefix.
    const float* prefill(std::span<const int32_t> tokens, int pos = 0) {
        if (tokens.empty()) throw std::invalid_argument("Leerer Prompt");
        if (pos < 0 || pos >= cfg_.max_seq_len ||
            tokens.size() > static_cast<size_t>(cfg_.max_seq_len - pos))
            throw std::out_of_range("Tokenposition ausserhalb des Kontexts");
        for (int32_t token : tokens)
            if (token < 0 || token >= cfg_.vocab_size)
                throw std::out_of_range("Token-ID ausserhalb des Vokabulars");

        int last = 0;
        while (!tokens.empty()) {
            const int count = static_cast<int>(std::min<size_t>(tokens.size(), prompt_tile));
            run_tile(tokens.data(), count, pos);
            tokens = tokens.subspan(count);
            pos += count;
            last = count - 1;
        }
        float* x = x_.data() + last * cfg_.dim;
        rmsnorm(x, x, reinterpret_cast<const float*>(output_norm_->data), cfg_.dim, cfg_.rms_eps);
        project(*pool_, logits_.data(), output_w_, x, cfg_.vocab_size, cfg_.dim, 1);
        return logits_.data();
    }

private:
    static constexpr int prompt_tile = 8;

    static bool matrix(const TensorInfo* t, int in, int out) {
        if (!t || t->dims.size() != 2 || t->dims[0] != static_cast<uint64_t>(in) ||
            t->dims[1] != static_cast<uint64_t>(out)) return false;
        return t->type == TensorType::F32 || t->type == TensorType::F16 ||
               ((t->type == TensorType::Q4_0 || t->type == TensorType::Q8_0) && in % 32 == 0);
    }

    static bool f32_vector(const TensorInfo* t, int size) {
        return t && t->type == TensorType::F32 && t->dims.size() == 1 &&
               t->dims[0] == static_cast<uint64_t>(size);
    }

    void attention(const float* q, float* out, const float* kc, const float* vc, int pos) {
        const int hd = cfg_.head_dim, kv_dim = cfg_.n_kv_heads * hd;
        const int kv_mul = cfg_.n_heads / cfg_.n_kv_heads;
        pool_->parallel_for(cfg_.n_heads, [&](int start, int end) {
            const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
            for (int h = start; h < end; ++h) {
                const float* qh = q + h * hd;
                const int offset = (h / kv_mul) * hd;
                float* scores = att_.data() + static_cast<size_t>(h) * cfg_.max_seq_len;
                for (int t = 0; t <= pos; ++t) {
                    const float* kh = kc + static_cast<size_t>(t) * kv_dim + offset;
                    float score = 0.0f;
                    for (int i = 0; i < hd; ++i) score += qh[i] * kh[i];
                    scores[t] = score * scale;
                }
                softmax(scores, pos + 1);
                float* oh = out + h * hd;
                std::fill(oh, oh + hd, 0.0f);
                for (int t = 0; t <= pos; ++t) {
                    const float* vh = vc + static_cast<size_t>(t) * kv_dim + offset;
                    for (int i = 0; i < hd; ++i) oh[i] += scores[t] * vh[i];
                }
            }
        });
    }

    void run_tile(const int32_t* tokens, int count, int pos) {
        const int dim = cfg_.dim, hidden = cfg_.hidden_dim;
        const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
        for (int t = 0; t < count; ++t)
            load_embedding_row(x_.data() + t * dim, tok_embd_, tokens[t], dim);

        auto normalize = [&](const TensorInfo* weight) {
            const auto* w = reinterpret_cast<const float*>(weight->data);
            for (int t = 0; t < count; ++t)
                rmsnorm(xb_.data() + t * dim, x_.data() + t * dim, w, dim, cfg_.rms_eps);
        };
        for (int l = 0; l < cfg_.n_layers; ++l) {
            const auto& lw = layers_[l];
            normalize(lw.attn_norm);
            const size_t off = static_cast<size_t>(l) * cfg_.max_seq_len * kv_dim;
            float* kc = k_cache_.data() + off;
            float* vc = v_cache_.data() + off;
            const size_t start = static_cast<size_t>(pos) * kv_dim;
            project(*pool_, q_.data(), lw.wq, xb_.data(), dim, dim, count);
            project(*pool_, kc + start, lw.wk, xb_.data(), kv_dim, dim, count);
            project(*pool_, vc + start, lw.wv, xb_.data(), kv_dim, dim, count);
            for (int t = 0; t < count; ++t) {
                float* q = q_.data() + t * dim;
                float* k = kc + start + t * kv_dim;
                if (lw.bq) add_bias(q, lw.bq, dim);
                if (lw.bk) add_bias(k, lw.bk, kv_dim);
                if (lw.bv) add_bias(vc + start + t * kv_dim, lw.bv, kv_dim);
                apply_rope(q, cfg_.n_heads, cfg_.head_dim, pos + t, rope_cache_);
                apply_rope(k, cfg_.n_kv_heads, cfg_.head_dim, pos + t, rope_cache_);
                attention(q, xb_.data() + t * dim, kc, vc, pos + t);
            }
            project(*pool_, q_.data(), lw.wo, xb_.data(), dim, dim, count);
            for (int i = 0; i < count * dim; ++i) x_[i] += q_[i];

            normalize(lw.ffn_norm);
            project(*pool_, hb_.data(), lw.w_gate, xb_.data(), hidden, dim, count);
            project(*pool_, hb2_.data(), lw.w_up, xb_.data(), hidden, dim, count);
            for (int i = 0; i < count * hidden; ++i) {
                float val = hb_[i];
                hb_[i] = (val / (1.0f + std::exp(-val))) * hb2_[i];
            }
            project(*pool_, xb_.data(), lw.w_down, hb_.data(), dim, hidden, count);
            for (int i = 0; i < count * dim; ++i) x_[i] += xb_[i];
        }
    }
    static void add_bias(float* y, const TensorInfo* b, int n) {
        const auto* bp = reinterpret_cast<const float*>(b->data);
        for (int i = 0; i < n; ++i) y[i] += bp[i];
    }

    static void load_embedding_row(float* out, const TensorInfo* emb, int32_t tok, int dim) {
        if (emb->type == TensorType::F32) {
            const auto* src = reinterpret_cast<const float*>(emb->data) + static_cast<size_t>(tok) * dim;
            std::memcpy(out, src, dim * sizeof(float));
        } else if (emb->type == TensorType::F16) {
            const auto* src = reinterpret_cast<const uint16_t*>(emb->data) + static_cast<size_t>(tok) * dim;
            for (int i = 0; i < dim; ++i) out[i] = fp16_to_fp32(src[i]);
        } else if (emb->type == TensorType::Q4_0) {
            int nb = dim / 32;
            const auto* row = reinterpret_cast<const BlockQ4_0*>(emb->data) + static_cast<size_t>(tok) * nb;
            for (int b = 0; b < nb; ++b) {
                float s = fp16_to_fp32(row[b].d);
                for (int j = 0; j < 16; ++j) {
                    out[b * 32 + j]      = (static_cast<int>(row[b].qs[j] & 0x0F) - 8) * s;
                    out[b * 32 + j + 16] = (static_cast<int>(row[b].qs[j] >> 4) - 8) * s;
                }
            }
        } else if (emb->type == TensorType::Q8_0) {
            int nb = dim / 32;
            const auto* row = reinterpret_cast<const BlockQ8_0*>(emb->data) + static_cast<size_t>(tok) * nb;
            for (int b = 0; b < nb; ++b) {
                float s = fp16_to_fp32(row[b].d);
                for (int j = 0; j < 32; ++j) out[b * 32 + j] = static_cast<float>(row[b].qs[j]) * s;
            }
        }
    }

    ModelConfig cfg_;
    const TensorInfo* tok_embd_ = nullptr;
    const TensorInfo* output_norm_ = nullptr;
    const TensorInfo* output_w_ = nullptr;
    std::vector<LayerWeights> layers_;
    RopeCache rope_cache_;
    std::unique_ptr<ThreadPool> pool_;

    std::vector<float> x_, xb_, q_, att_, hb_, hb2_, logits_;
    std::vector<float> k_cache_, v_cache_;
};

} // namespace pcore::core
