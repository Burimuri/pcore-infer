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

inline uint16_t fp32_to_fp16(float value) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    return static_cast<uint16_t>(_mm_cvtsi128_si32(
        _mm_cvtps_ph(_mm_set_ss(value), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
#elif defined(__ARM_FP16_FORMAT_IEEE) || (defined(__APPLE__) && defined(__aarch64__))
    const __fp16 f16 = static_cast<__fp16>(value);
    uint16_t out = 0;
    std::memcpy(&out, &f16, sizeof(out));
    return out;
#else
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        if (((bits >> 23) & 0xFFu) == 0xFFu && mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (rounded & 0x00800000u) {
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
#endif
}

inline const char* active_simd_name() {
#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
    return "AVX2+FMA+F16C";
#elif defined(__AVX2__)
    return "AVX2+FMA";
#elif defined(__ARM_NEON)
    return "ARM NEON";
#else
    return "Scalar";
#endif
}

inline void vec_fp32_to_fp16(uint16_t* dst, const float* src, int n) {
    int i = 0;
#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
#endif
    for (; i < n; ++i) dst[i] = fp32_to_fp16(src[i]);
}

inline void vec_fp16_to_fp32(float* dst, const uint16_t* src, int n) {
    int i = 0;
#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m256 v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, v);
    }
#endif
    for (; i < n; ++i) dst[i] = fp16_to_fp32(src[i]);
}

inline float dot_f32_f16(const float* a, const uint16_t* b, int n) {
    int i = 0;
#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m128i hb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m256 fb = _mm256_cvtph_ps(hb);
        const __m256 fa = _mm256_loadu_ps(a + i);
        acc = _mm256_fmadd_ps(fa, fb, acc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    float sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#elif defined(__ARM_NEON) && (defined(__ARM_FP16_FORMAT_IEEE) || (defined(__APPLE__) && defined(__aarch64__)))
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        float16x4_t hb = vld1_f16(reinterpret_cast<const __fp16*>(b + i));
        float32x4_t fb = vcvt_f32_f16(hb);
        float32x4_t fa = vld1q_f32(a + i);
        acc = vfmaq_f32(acc, fa, fb);
    }
    alignas(16) float tmp[4];
    vst1q_f32(tmp, acc);
    float sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#else
    float sum = 0.0f;
#endif
    for (; i < n; ++i) sum += a[i] * fp16_to_fp32(b[i]);
    return sum;
}

inline void axpy_f32_f16(float* dst, float weight, const uint16_t* src, int n) {
    int i = 0;
#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
    const __m256 vw = _mm256_set1_ps(weight);
    for (; i + 8 <= n; i += 8) {
        const __m128i hs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m256 fs = _mm256_cvtph_ps(hs);
        const __m256 fd = _mm256_loadu_ps(dst + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vw, fs, fd));
    }
#elif defined(__ARM_NEON) && (defined(__ARM_FP16_FORMAT_IEEE) || (defined(__APPLE__) && defined(__aarch64__)))
    const float32x4_t vw = vdupq_n_f32(weight);
    for (; i + 4 <= n; i += 4) {
        float16x4_t hs = vld1_f16(reinterpret_cast<const __fp16*>(src + i));
        float32x4_t fs = vcvt_f32_f16(hs);
        float32x4_t fd = vld1q_f32(dst + i);
        vst1q_f32(dst + i, vfmaq_f32(fd, vw, fs));
    }
#endif
    for (; i < n; ++i) dst[i] += weight * fp16_to_fp32(src[i]);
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
        if (b + 2 < n_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(&row[b + 2]), _MM_HINT_T0);
        }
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
        if (b + 2 < n_blocks) {
            __builtin_prefetch(&row[b + 2], 0, 1);
        }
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
        if (b + 2 < n_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(&row[b + 2]), _MM_HINT_T0);
        }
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
        if (b + 2 < n_blocks) {
            __builtin_prefetch(&row[b + 2], 0, 1);
        }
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

inline void project_row_range(const TensorInfo* W, float* y, const float* x,
                              int out_dim, int in_dim, int tokens, int start, int end) {
    if (W->type == TensorType::Q4_0) {
        const int nb = in_dim / 32;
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
        const int nb = in_dim / 32;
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
                y[t * out_dim + r] = dot_f32_f16(x + t * in_dim, row, in_dim);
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
}

inline void project(ThreadPool& pool, float* y, const TensorInfo* W, const float* x,
                    int out_dim, int in_dim, int tokens) {
    pool.parallel_for(out_dim, [&](int start, int end) {
        project_row_range(W, y, x, out_dim, in_dim, tokens, start, end);
    });
}

inline void project_qkv(ThreadPool& pool,
                        float* q, float* k, float* v,
                        const TensorInfo* wq, const TensorInfo* wk, const TensorInfo* wv,
                        const float* x,
                        int q_dim, int kv_dim, int in_dim, int tokens) {
    const int qk_dim = q_dim + kv_dim;
    const int total_rows = qk_dim + kv_dim;
    pool.parallel_for(total_rows, [&](int start, int end) {
        if (start < q_dim) {
            project_row_range(wq, q, x, q_dim, in_dim, tokens, start, std::min(end, q_dim));
        }
        if (end > q_dim && start < qk_dim) {
            project_row_range(wk, k, x, kv_dim, in_dim, tokens,
                              std::max(0, start - q_dim), std::min(kv_dim, end - q_dim));
        }
        if (end > qk_dim) {
            project_row_range(wv, v, x, kv_dim, in_dim, tokens,
                              std::max(0, start - qk_dim), end - qk_dim);
        }
    });
}

inline void project_gate_up_silu(ThreadPool& pool,
                                 float* hb,
                                 const TensorInfo* w_gate,
                                 const TensorInfo* w_up,
                                 const float* x,
                                 int hidden_dim,
                                 int in_dim,
                                 int tokens) {
    auto eval_row = [&](const TensorInfo* W, int r, int t_start, int count, float* out_buf) {
        if (W->type == TensorType::Q4_0) {
            const int nb = in_dim / 32;
            const auto* row = reinterpret_cast<const BlockQ4_0*>(W->data) + static_cast<size_t>(r) * nb;
            if (count == 4) dot_q4_0_rows<4>(row, x + t_start * in_dim, nb, out_buf, 1);
            else dot_q4_0_rows<1>(row, x + t_start * in_dim, nb, out_buf, 1);
        } else if (W->type == TensorType::Q8_0) {
            const int nb = in_dim / 32;
            const auto* row = reinterpret_cast<const BlockQ8_0*>(W->data) + static_cast<size_t>(r) * nb;
            if (count == 4) dot_q8_0_rows<4>(row, x + t_start * in_dim, nb, out_buf, 1);
            else dot_q8_0_rows<1>(row, x + t_start * in_dim, nb, out_buf, 1);
        } else if (W->type == TensorType::F16) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(W->data) + static_cast<size_t>(r) * in_dim;
            for (int i = 0; i < count; ++i) {
                out_buf[i] = dot_f32_f16(x + (t_start + i) * in_dim, row, in_dim);
            }
        } else {
            const float* row = reinterpret_cast<const float*>(W->data) + static_cast<size_t>(r) * in_dim;
            for (int i = 0; i < count; ++i) {
                const float* in = x + (t_start + i) * in_dim;
                float s = 0.0f;
                for (int c = 0; c < in_dim; ++c) s += row[c] * in[c];
                out_buf[i] = s;
            }
        }
    };

    pool.parallel_for(hidden_dim, [&](int start, int end) {
        float g[4]{};
        float u[4]{};
        for (int r = start; r < end; ++r) {
            int t = 0;
            for (; t + 4 <= tokens; t += 4) {
                eval_row(w_gate, r, t, 4, g);
                eval_row(w_up, r, t, 4, u);
                for (int i = 0; i < 4; ++i) {
                    const float gv = g[i];
                    hb[(t + i) * hidden_dim + r] = (gv / (1.0f + std::exp(-gv))) * u[i];
                }
            }
            for (; t < tokens; ++t) {
                eval_row(w_gate, r, t, 1, g);
                eval_row(w_up, r, t, 1, u);
                const float gv = g[0];
                hb[t * hidden_dim + r] = (gv / (1.0f + std::exp(-gv))) * u[0];
            }
        }
    });
}

inline void rmsnorm(float* out, const float* x, const float* w, int n, float eps) {
    float ss = 0.0f;
    int i = 0;
#if defined(__AVX2__)
    __m256 vacc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        vacc = _mm256_fmadd_ps(vx, vx, vacc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vacc);
    ss = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#elif defined(__ARM_NEON)
    float32x4_t vacc = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t vx = vld1q_f32(x + i);
        vacc = vfmaq_f32(vacc, vx, vx);
    }
    alignas(16) float tmp[4];
    vst1q_f32(tmp, vacc);
    ss = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#endif
    for (; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    i = 0;
#if defined(__AVX2__)
    const __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 8 <= n; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        const __m256 vw = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
#elif defined(__ARM_NEON)
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t vx = vld1q_f32(x + i);
        const float32x4_t vw = vld1q_f32(w + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vx, vinv), vw));
    }
#endif
    for (; i < n; ++i) out[i] = x[i] * inv * w[i];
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
