#pragma once
#include "gguf_loader.hpp"
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace pcore::core {

class BpeTokenizer {
public:
    bool load_from_gguf(const GgufFile& gguf) {
        const auto* toks = gguf.get_str_array("tokenizer.ggml.tokens");
        if (!toks || toks->empty()) return false;

        vocab_ = *toks;
        token_to_id_.clear();
        token_to_id_.reserve(vocab_.size());
        for (size_t i = 0; i < vocab_.size(); ++i) {
            token_to_id_[vocab_[i]] = static_cast<int32_t>(i);
        }

        bos_id_ = static_cast<int32_t>(gguf.get_u64("tokenizer.ggml.bos_token_id", 1));
        eos_id_ = static_cast<int32_t>(gguf.get_u64("tokenizer.ggml.eos_token_id", 2));

        merge_ranks_.clear();
        if (const auto* merges = gguf.get_str_array("tokenizer.ggml.merges")) {
            merge_ranks_.reserve(merges->size());
            for (size_t i = 0; i < merges->size(); ++i) {
                merge_ranks_[(*merges)[i]] = static_cast<uint32_t>(i);
            }
        }

        if (const auto* scores = gguf.get_f32_array("tokenizer.ggml.scores")) {
            scores_ = *scores;
        }
        return true;
    }

    size_t vocab_size() const { return vocab_.size(); }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }

    std::vector<int32_t> encode(const std::string& text, bool add_bos = false) const {
        std::vector<int32_t> out;
        if (add_bos && bos_id_ >= 0) out.push_back(bos_id_);
        if (text.empty()) return out;

        const bool uses_gpt2_space = token_to_id_.count("\xC4\xA0") > 0;
        std::vector<std::string> symbols;
        symbols.reserve(text.size());

        for (size_t i = 0; i < text.size(); ) {
            unsigned char c = static_cast<unsigned char>(text[i]);
            if (uses_gpt2_space && c == ' ') {
                symbols.emplace_back("\xC4\xA0");
                ++i;
            } else if (uses_gpt2_space && c == '\n') {
                symbols.emplace_back("\xC4\x8A");
                ++i;
            } else {
                size_t char_len = 1;
                if ((c & 0xE0) == 0xC0) char_len = 2;
                else if ((c & 0xF0) == 0xE0) char_len = 3;
                else if ((c & 0xF8) == 0xF0) char_len = 4;
                if (i + char_len > text.size()) char_len = 1;
                symbols.emplace_back(text.substr(i, char_len));
                i += char_len;
            }
        }

        while (symbols.size() >= 2) {
            size_t best_idx = std::string::npos;
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();

            for (size_t i = 0; i + 1 < symbols.size(); ++i) {
                std::string pair_key = symbols[i] + " " + symbols[i + 1];
                auto it = merge_ranks_.find(pair_key);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }

            if (best_idx == std::string::npos) break;
            symbols[best_idx] += symbols[best_idx + 1];
            symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
        }

        for (const auto& sym : symbols) {
            auto it = token_to_id_.find(sym);
            if (it != token_to_id_.end()) {
                out.push_back(it->second);
            } else {
                for (unsigned char b : sym) {
                    char hex[8];
                    std::snprintf(hex, sizeof(hex), "<0x%02X>", b);
                    auto bit = token_to_id_.find(hex);
                    if (bit != token_to_id_.end()) out.push_back(bit->second);
                }
            }
        }
        return out;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) return "";
        const std::string& raw = vocab_[static_cast<size_t>(id)];
        std::string res;
        res.reserve(raw.size());

        for (size_t i = 0; i < raw.size(); ++i) {
            if (i + 1 < raw.size() && static_cast<unsigned char>(raw[i]) == 0xC4 &&
                static_cast<unsigned char>(raw[i + 1]) == 0xA0) {
                res.push_back(' ');
                ++i;
            }
            else if (i + 1 < raw.size() && static_cast<unsigned char>(raw[i]) == 0xC4 &&
                     static_cast<unsigned char>(raw[i + 1]) == 0x8A) {
                res.push_back('\n');
                ++i;
            }
            else if (i + 2 < raw.size() && static_cast<unsigned char>(raw[i]) == 0xE2 &&
                     static_cast<unsigned char>(raw[i + 1]) == 0x96 &&
                     static_cast<unsigned char>(raw[i + 2]) == 0x81) {
                res.push_back(' ');
                i += 2;
            } else {
                res.push_back(raw[i]);
            }
        }
        return res;
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id);
        return out;
    }

private:
    std::vector<std::string> vocab_;
    std::vector<float> scores_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, uint32_t> merge_ranks_;
    int32_t bos_id_ = 1;
    int32_t eos_id_ = 2;
};

} // namespace pcore::core
