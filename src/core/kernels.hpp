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

#if defined(__AVX2__) || defined(__x86_64__) || defined(_M_X64)
    #include <immintrin.h>
#elif defined(__ARM_NEON)
    #include <arm_neon.h>
#endif

namespace pcore::core {

inline float fp16_to_fp32(uint16_t h) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#elif defined(__ARM_FP16_FORMAT_IEEE) || (defined(__APPLE__) && defined(__aarch64__))
    __fp16 f16;
    std::memcpy(&f16, &h, sizeof(f16));
    return static_cast<float>(f16);
#else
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
#endif
}

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield");
#else
    std::this_thread::yield();
#endif
}

class ThreadPool {
public:
    explicit ThreadPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
        for (int i = 1; i < n_threads_; ++i) {
            workers_.emplace_back([this, i] { worker_loop(i); });
        }
    }

    ~ThreadPool() {
        stop_atomic_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            gen_atomic_.fetch_add(1, std::memory_order_release);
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
        gen_atomic_.fetch_add(1, std::memory_order_release);
        if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        run_slice(0);
        while (active_workers_.load(std::memory_order_acquire) > 0) {
            cpu_relax();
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
            uint64_t next_gen = local_gen;
            bool woke = false;
            for (int spin = 0; spin < 4000; ++spin) {
                if (stop_atomic_.load(std::memory_order_acquire)) return;
                next_gen = gen_atomic_.load(std::memory_order_acquire);
                if (next_gen != local_gen) { woke = true; break; }
                cpu_relax();
            }
            if (!woke) {
                sleeping_workers_.fetch_add(1, std::memory_order_acq_rel);
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&] {
                        return stop_atomic_.load(std::memory_order_acquire) ||
                               gen_atomic_.load(std::memory_order_acquire) != local_gen;
                    });
                }
                sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
                if (stop_atomic_.load(std::memory_order_acquire)) return;
                next_gen = gen_atomic_.load(std::memory_order_acquire);
            }
            local_gen = next_gen;
            run_slice(tid);
            active_workers_.fetch_sub(1, std::memory_order_release);
        }
    }

    int n_threads_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_atomic_{0};
    std::atomic<bool> stop_atomic_{false};
    std::atomic<int> sleeping_workers_{0};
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

        __m256 q0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vscale);
        __m256 q1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vscale);
        __m256 q2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vscale);
        __m256 q3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vscale);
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
#elif defined(__ARM_NEON)
    float32x4_t acc[N];
    for (int n = 0; n < N; ++n) acc[n] = vdupq_n_f32(0.0f);
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t off8 = vdupq_n_s8(8);

    for (int b = 0; b < n_blocks; ++b) {
        const float32x4_t vscale = vdupq_n_f32(fp16_to_fp32(row[b].d));
        const float* xb = x + b * 32;

        const uint8x16_t raw = vld1q_u8(row[b].qs);
        const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), off8);
        const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), off8);

        const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo));
        const int16x8_t lo1 = vmovl_s8(vget_high_s8(lo));
        const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi));
        const int16x8_t hi1 = vmovl_s8(vget_high_s8(hi));

        const float32x4_t q0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), vscale);
        const float32x4_t q1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vscale);
        const float32x4_t q2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), vscale);
        const float32x4_t q3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vscale);
        const float32x4_t q4 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), vscale);
        const float32x4_t q5 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vscale);
        const float32x4_t q6 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), vscale);
        const float32x4_t q7 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vscale);

        for (int n = 0; n < N; ++n) {
            const float* p = xb + n * n_blocks * 32;
            acc[n] = vfmaq_f32(acc[n], q0, vld1q_f32(p));
            acc[n] = vfmaq_f32(acc[n], q1, vld1q_f32(p + 4));
            acc[n] = vfmaq_f32(acc[n], q2, vld1q_f32(p + 8));
            acc[n] = vfmaq_f32(acc[n], q3, vld1q_f32(p + 12));
            acc[n] = vfmaq_f32(acc[n], q4, vld1q_f32(p + 16));
            acc[n] = vfmaq_f32(acc[n], q5, vld1q_f32(p + 20));
            acc[n] = vfmaq_f32(acc[n], q6, vld1q_f32(p + 24));
            acc[n] = vfmaq_f32(acc[n], q7, vld1q_f32(p + 28));
        }
    }
    for (int n = 0; n < N; ++n) {
        alignas(16) float tmp[4];
        vst1q_f32(tmp, acc[n]);
        y[n * out_stride] = tmp[0] + tmp[1] + tmp[2] + tmp[3];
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

template<int N>
inline void dot_q8_0_rows(const BlockQ8_0* row, const float* x, int n_blocks,
                          float* y, int out_stride) {
#if defined(__AVX2__)
    __m256 acc[N]{};
    for (int b = 0; b < n_blocks; ++b) {
        const __m256 vscale = _mm256_set1_ps(fp16_to_fp32(row[b].d));
        const float* xb = x + b * 32;
        const int8_t* qs = row[b].qs;

        __m256 q0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs)))), vscale);
        __m256 q1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8)))), vscale);
        __m256 q2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16)))), vscale);
        __m256 q3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24)))), vscale);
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
#elif defined(__ARM_NEON)
    float32x4_t acc[N];
    for (int n = 0; n < N; ++n) acc[n] = vdupq_n_f32(0.0f);
    for (int b = 0; b < n_blocks; ++b) {
        const float32x4_t vscale = vdupq_n_f32(fp16_to_fp32(row[b].d));
        const float* xb = x + b * 32;
        const int8x16_t raw0 = vld1q_s8(row[b].qs);
        const int8x16_t raw1 = vld1q_s8(row[b].qs + 16);

        const int16x8_t a0 = vmovl_s8(vget_low_s8(raw0));
        const int16x8_t a1 = vmovl_s8(vget_high_s8(raw0));
        const int16x8_t a2 = vmovl_s8(vget_low_s8(raw1));
        const int16x8_t a3 = vmovl_s8(vget_high_s8(raw1));

        const float32x4_t q0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))), vscale);
        const float32x4_t q1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a0))), vscale);
        const float32x4_t q2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))), vscale);
        const float32x4_t q3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a1))), vscale);
        const float32x4_t q4 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a2))), vscale);
        const float32x4_t q5 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a2))), vscale);
        const float32x4_t q6 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a3))), vscale);
        const float32x4_t q7 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a3))), vscale);

        for (int n = 0; n < N; ++n) {
            const float* p = xb + n * n_blocks * 32;
            acc[n] = vfmaq_f32(acc[n], q0, vld1q_f32(p));
            acc[n] = vfmaq_f32(acc[n], q1, vld1q_f32(p + 4));
            acc[n] = vfmaq_f32(acc[n], q2, vld1q_f32(p + 8));
            acc[n] = vfmaq_f32(acc[n], q3, vld1q_f32(p + 12));
            acc[n] = vfmaq_f32(acc[n], q4, vld1q_f32(p + 16));
            acc[n] = vfmaq_f32(acc[n], q5, vld1q_f32(p + 20));
            acc[n] = vfmaq_f32(acc[n], q6, vld1q_f32(p + 24));
            acc[n] = vfmaq_f32(acc[n], q7, vld1q_f32(p + 28));
        }
    }
    for (int n = 0; n < N; ++n) {
        alignas(16) float tmp[4];
        vst1q_f32(tmp, acc[n]);
        y[n * out_stride] = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    }
#else
    for (int n = 0; n < N; ++n) {
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            float scale = fp16_to_fp32(row[b].d);
            const float* xb = x + (n * n_blocks + b) * 32;
            float bsum = 0.0f;
            for (int j = 0; j < 32; ++j) bsum += static_cast<float>(row[b].qs[j]) * xb[j];
            sum += bsum * scale;
        }
        y[n * out_stride] = sum;
    }
#endif
}

inline float dot_q8_0_row(const BlockQ8_0* row, const float* x, int n_blocks) {
    float out = 0.0f;
    dot_q8_0_rows<1>(row, x, n_blocks, &out, 1);
    return out;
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
            for (int r = start; r < end; ++r) {
                const auto* row = base + static_cast<size_t>(r) * nb;
                int t = 0;
                for (; t + 4 <= tokens; t += 4)
                    dot_q8_0_rows<4>(row, x + t * in_dim, nb, y + t * out_dim + r, out_dim);
                for (; t < tokens; ++t)
                    dot_q8_0_rows<1>(row, x + t * in_dim, nb, y + t * out_dim + r, out_dim);
            }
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

struct RopeCache {
    int max_seq_len = 0;
    int half_dim = 0;
    std::vector<float> cos_tab;
    std::vector<float> sin_tab;

    void init(int seq_len, int head_dim, float freq_base) {
        max_seq_len = seq_len;
        half_dim = head_dim / 2;
        cos_tab.resize(static_cast<size_t>(max_seq_len) * half_dim);
        sin_tab.resize(static_cast<size_t>(max_seq_len) * half_dim);
        std::vector<float> freqs(half_dim);
        for (int k = 0; k < half_dim; ++k) {
            freqs[k] = 1.0f / std::pow(freq_base, static_cast<float>(2 * k) / static_cast<float>(head_dim));
        }
        for (int pos = 0; pos < max_seq_len; ++pos) {
            const size_t base = static_cast<size_t>(pos) * half_dim;
            for (int k = 0; k < half_dim; ++k) {
                float angle = static_cast<float>(pos) * freqs[k];
                cos_tab[base + k] = std::cos(angle);
                sin_tab[base + k] = std::sin(angle);
            }
        }
    }
};

inline void apply_rope(float* vec, int n_heads, int head_dim, int pos, const RopeCache& cache) {
    const size_t base = static_cast<size_t>(pos) * cache.half_dim;
    const float* cs = cache.cos_tab.data() + base;
    const float* sn = cache.sin_tab.data() + base;
    for (int h = 0; h < n_heads; ++h) {
        float* v = vec + h * head_dim;
        for (int k = 0; k < cache.half_dim; ++k) {
            const int i = 2 * k;
            const float c = cs[k];
            const float s = sn[k];
            const float v0 = v[i];
            const float v1 = v[i + 1];
            v[i]     = v0 * c - v1 * s;
            v[i + 1] = v0 * s + v1 * c;
        }
    }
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
