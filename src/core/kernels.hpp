#pragma once
#include "gguf_loader.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX2__)
    #include <immintrin.h>
#endif

namespace pcore::core {

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

class ThreadPool {
public:
    explicit ThreadPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
        for (int i = 1; i < n_threads_; ++i) {
            workers_.emplace_back([this, i] { worker_loop(i); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            gen_++;
        }
        cv_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
    }

    int size() const { return n_threads_; }

    void parallel_for(int total, const std::function<void(int, int)>& fn) {
        if (n_threads_ <= 1 || total < 32) {
            fn(0, total);
            return;
        }
        task_fn_ = &fn;
        total_ = total;
        active_workers_.store(n_threads_ - 1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            gen_++;
        }
        cv_.notify_all();

        run_slice(0);
        while (active_workers_.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
    }

private:
    void run_slice(int tid) {
        int chunk = (total_ + n_threads_ - 1) / n_threads_;
        int start = tid * chunk;
        int end = std::min(total_, start + chunk);
        if (start < end) (*task_fn_)(start, end);
    }

    void worker_loop(int tid) {
        uint64_t local_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || gen_ != local_gen; });
                if (stop_) return;
                local_gen = gen_;
            }
            run_slice(tid);
            active_workers_.fetch_sub(1, std::memory_order_release);
        }
    }

    int n_threads_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    std::atomic<int> active_workers_{0};
    const std::function<void(int, int)>* task_fn_ = nullptr;
    int total_ = 0;
};

#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
#pragma pack(pop)

// Reuse each unpacked weight block across up to four prompt tokens. N=1 is
// the decode kernel, with the same FMA/reduction order as the batched path.
template<int N>
inline void dot_q4_0_rows(const BlockQ4_0* row, const float* x, int n_blocks,
                          float* y, int out_stride) {
#if defined(__AVX2__)
    __m256 acc[N]{};
    const __m128i offset8 = _mm_set1_epi8(8);

    for (int b = 0; b < n_blocks; ++b) {
        float scale = fp16_to_fp32(row[b].d);
        __m256 vscale = _mm256_set1_ps(scale);
        const float* xb = x + b * 32;

        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
        __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, _mm_set1_epi8(0x0F)), offset8);
        __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0F)), offset8);

        __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
        q0 = _mm256_mul_ps(q0, vscale);
        q1 = _mm256_mul_ps(q1, vscale);
        q2 = _mm256_mul_ps(q2, vscale);
        q3 = _mm256_mul_ps(q3, vscale);
        for (int n = 0; n < N; ++n) {
            const float* p = xb + n * n_blocks * 32;
            acc[n] = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p), acc[n]);
            acc[n] = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p + 8), acc[n]);
            acc[n] = _mm256_fmadd_ps(q2, _mm256_loadu_ps(p + 16), acc[n]);
            acc[n] = _mm256_fmadd_ps(q3, _mm256_loadu_ps(p + 24), acc[n]);
        }
    }
    for (int n = 0; n < N; ++n) {
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, acc[n]);
        float sum = 0.0f;
        for (float a : tmp) sum += a;
        y[n * out_stride] = sum;
    }
#else
    for (int n = 0; n < N; ++n) {
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const float* xb = x + (n * n_blocks + b) * 32;
            float bsum = 0.0f;
            for (int j = 0; j < 16; ++j) {
                int v0 = static_cast<int>(row[b].qs[j] & 0x0F) - 8;
                int v1 = static_cast<int>(row[b].qs[j] >> 4) - 8;
                bsum += v0 * xb[j] + v1 * xb[j + 16];
            }
            sum += bsum * fp16_to_fp32(row[b].d);
        }
        y[n * out_stride] = sum;
    }
#endif
}

inline float dot_q8_0_row(const BlockQ8_0* row, const float* x, int n_blocks) {
    float sum = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        float scale = fp16_to_fp32(row[b].d);
        const float* xb = x + b * 32;
        float bsum = 0.0f;
        for (int j = 0; j < 32; ++j) bsum += static_cast<float>(row[b].qs[j]) * xb[j];
        sum += bsum * scale;
    }
    return sum;
}

inline void project(ThreadPool& pool, float* y, const TensorInfo* W, const float* x,
                    int out_dim, int in_dim, int tokens) {
    pool.parallel_for(out_dim, [&](int start, int end) {
        if (W->type == TensorType::Q4_0) {
            int nb = in_dim / 32;
            const auto* base = reinterpret_cast<const BlockQ4_0*>(W->data);
            for (int r = start; r < end; ++r) {
                const auto* row = base + static_cast<size_t>(r) * nb;
                int t = 0;
                for (; t + 4 <= tokens; t += 4)
                    dot_q4_0_rows<4>(row, x + t * in_dim, nb, y + t * out_dim + r, out_dim);
                for (; t < tokens; ++t)
                    dot_q4_0_rows<1>(row, x + t * in_dim, nb, y + t * out_dim + r, out_dim);
            }
        } else if (W->type == TensorType::Q8_0) {
            int nb = in_dim / 32;
            const auto* base = reinterpret_cast<const BlockQ8_0*>(W->data);
            for (int r = start; r < end; ++r)
                for (int t = 0; t < tokens; ++t)
                    y[t * out_dim + r] = dot_q8_0_row(base + static_cast<size_t>(r) * nb, x + t * in_dim, nb);
        } else if (W->type == TensorType::F16) {
            const auto* base = reinterpret_cast<const uint16_t*>(W->data);
            for (int r = start; r < end; ++r) {
                const uint16_t* row = base + static_cast<size_t>(r) * in_dim;
                for (int t = 0; t < tokens; ++t) {
                    const float* in = x + t * in_dim;
                    float s = 0.0f;
                    for (int c = 0; c < in_dim; ++c) s += fp16_to_fp32(row[c]) * in[c];
                    y[t * out_dim + r] = s;
                }
            }
        } else {
            const auto* base = reinterpret_cast<const float*>(W->data);
            for (int r = start; r < end; ++r) {
                const float* row = base + static_cast<size_t>(r) * in_dim;
                for (int t = 0; t < tokens; ++t) {
                    const float* in = x + t * in_dim;
                    float s = 0.0f;
                    for (int c = 0; c < in_dim; ++c) s += row[c] * in[c];
                    y[t * out_dim + r] = s;
                }
            }
        }
    });
}

inline void rmsnorm(float* out, const float* x, const float* w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

inline void softmax(float* x, int n) {
    float max_val = x[0];
    for (int i = 1; i < n; ++i) if (x[i] > max_val) max_val = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) { x[i] = std::exp(x[i] - max_val); sum += x[i]; }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

inline void apply_rope(float* vec, int n_heads, int head_dim, int pos, float freq_base) {
    for (int h = 0; h < n_heads; ++h) {
        float* v = vec + h * head_dim;
        for (int i = 0; i < head_dim; i += 2) {
            float freq = 1.0f / std::pow(freq_base, static_cast<float>(i) / static_cast<float>(head_dim));
            float angle = static_cast<float>(pos) * freq;
            float c = std::cos(angle);
            float s = std::sin(angle);
            float v0 = v[i];
            float v1 = v[i + 1];
            v[i]     = v0 * c - v1 * s;
            v[i + 1] = v0 * s + v1 * c;
        }
    }
}

} // namespace pcore::core
