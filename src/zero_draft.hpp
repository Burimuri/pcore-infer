#pragma once
#include <algorithm>
#include <array>
#include <span>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace pcore {

// Zero-Model N-Gram Drafter (Stufe 1 des 2-Stufen-Hybrid-Draftings)
// Merkt sich Fortsetzungen für die letzten zwei bis vier Tokens.
class ZeroModelDrafter {
public:
    void observe(std::span<const int32_t> history) {
        size_t n = history.size();
        if (n < 3) return;
        for (int gram = 2; gram <= 4; ++gram) {
            if (n < static_cast<size_t>(gram + 1)) continue;
            uint64_t key = hash_ngram(history, n - 1 - gram, gram);
            next_token_[key] = history[n - 1];
        }
    }

    void draft(std::span<const int32_t> history, size_t max_tokens, std::vector<int32_t>& out) const {
        if (history.size() < 2 || max_tokens == 0) return;
        std::array<int32_t, 4> tail;
        size_t used = std::min(history.size(), tail.size());
        std::copy_n(history.end() - used, used, tail.begin());
        for (size_t step = 0; step < max_tokens; ++step) {
            bool found = false;
            for (int gram = 4; gram >= 2; --gram) {
                if (used < static_cast<size_t>(gram)) continue;
                uint64_t key = hash_ngram(tail, used - gram, gram);
                auto it = next_token_.find(key);
                if (it != next_token_.end()) {
                    out.push_back(it->second);
                    if (used == tail.size()) {
                        std::move(tail.begin() + 1, tail.end(), tail.begin());
                    } else {
                        ++used;
                    }
                    tail[used - 1] = it->second;
                    found = true;
                    break;
                }
            }
            if (!found) break;
        }
    }

private:
    static uint64_t hash_ngram(std::span<const int32_t> v, size_t start, int len) {
        uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(len);
        for (int i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(v[start + i]));
            h *= 1099511628211ULL;
        }
        return h;
    }

    std::unordered_map<uint64_t, int32_t> next_token_;
};

} // namespace pcore
