#pragma once
// Spectral-Stream-CPP v12.0 (B-11): Polar 2-Bit KV Cache + OCP FP4/FP8/UE8M0 Quantization Primitives
// Preserves `KvPolar2BitCache` (32-token column-interleaved AVX2 vpshufb, zero per-call heap allocs)
// and provides exact OCP FP8 E4M3, UE8M0, and FP4 E2M1 LUTs/packers for `Csa2KvHierarchy` (890 B/tok).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_fwht.hpp"
#include "../kernels/avx2_lut_gemm.hpp"
#include "../kernels/avx2_primitives.hpp"

namespace spectral::compression {

namespace kv_detail {

inline constexpr std::array<float, 256> make_e4m3_lut() noexcept {
    std::array<float, 256> lut{};
    for (uint32_t x = 0; x < 256u; ++x) {
        const uint32_t sign = (x >> 7) & 1u;
        const uint32_t exp  = (x >> 3) & 0xFu;
        const uint32_t mant = x & 0x7u;
        if (exp == 15u && mant == 7u) {
            lut[x] = std::numeric_limits<float>::quiet_NaN();
        } else if (exp == 0u && mant == 0u) {
            lut[x] = sign ? -0.0f : 0.0f;
        } else if (exp == 0u) {
            const float val = (static_cast<float>(mant) * 0.125f) * (1.0f / 64.0f);
            lut[x] = sign ? -val : val;
        } else {
            const int shift = static_cast<int>(exp) - 7;
            const float p2 = (shift >= 0) ? static_cast<float>(1u << shift)
                                          : (1.0f / static_cast<float>(1u << (-shift)));
            const float val = (1.0f + static_cast<float>(mant) * 0.125f) * p2;
            lut[x] = sign ? -val : val;
        }
    }
    return lut;
}
inline constexpr std::array<float, 256> kE4M3Lut = make_e4m3_lut();

inline constexpr std::array<float, 256> make_e8m0_lut() noexcept {
    std::array<float, 256> lut{};
    for (uint32_t e = 0; e < 256u; ++e) {
        if (e == 255u) {
            lut[e] = std::numeric_limits<float>::quiet_NaN();
        } else {
            float f = 1.0f;
            if (e >= 127u) {
                for (uint32_t k = 127u; k < e; ++k) f *= 2.0f;
            } else {
                for (uint32_t k = e; k < 127u; ++k) f *= 0.5f;
            }
            lut[e] = f;
        }
    }
    return lut;
}
inline constexpr std::array<float, 256> kE8M0Lut = make_e8m0_lut();

inline constexpr std::array<float, 16> kE2M1Lut = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float max_abs_16_avx2(const float* __restrict x) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 m = _mm256_max_ps(
        _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x)),
        _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + 8)));
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    return _mm_cvtss_f32(m128);
}

inline float max_abs_32_avx2(const float* __restrict x) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 m0 = _mm256_max_ps(
        _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + 0)),
        _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + 8)));
    const __m256 m1 = _mm256_max_ps(
        _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + 16)),
        _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + 24)));
    const __m256 m = _mm256_max_ps(m0, m1);
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    return _mm_cvtss_f32(m128);
}

// Encode positive float into closest non-zero, non-NaN FP8 E4M3 byte (0x01..0x7E)
inline uint8_t encode_pos_e4m3(float v) noexcept {
    if (!(v > 0.0f)) return 0x01u;
    if (v >= 448.0f) return 0x7Eu;
    int best_b = 0x01;
    float best_d = std::abs(v - kE4M3Lut[0x01]);
    // Binary search on monotonic positive LUT[1..126]
    int lo = 1, hi = 126;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        float mv = kE4M3Lut[mid];
        float d = std::abs(v - mv);
        if (d < best_d) { best_d = d; best_b = mid; }
        if (mv < v) lo = mid + 1;
        else        hi = mid - 1;
    }
    return static_cast<uint8_t>(best_b);
}

inline uint8_t encode_signed_e4m3(float v) noexcept {
    if (v == 0.0f) return 0x00u;
    const uint8_t sbit = (v < 0.0f) ? 0x80u : 0x00u;
    const float av = std::abs(v);
    if (av < 0.5f * kE4M3Lut[1]) return sbit;
    return static_cast<uint8_t>(sbit | encode_pos_e4m3(av));
}

inline uint8_t encode_ue8m0(float s) noexcept {
    if (!(s > 0.0f)) return 0u;
    int exp_i = 0;
    float m = std::frexp(s, &exp_i); // s = m * 2^exp_i, m in [0.5, 1)
    int e = (m > 0.5f) ? exp_i : (exp_i - 1);
    if (m > 0.75f) ++e; // round up when closer to next power of 2
    const int biased = std::clamp(e + 127, 0, 254);
    return static_cast<uint8_t>(biased);
}

inline uint8_t encode_e2m1_nibble(float z) noexcept {
    const uint8_t sbit = (z < 0.0f) ? 8u : 0u;
    const float az = std::abs(z);
    // Thresholds between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    uint8_t mag = 0u;
    if      (az < 0.25f) mag = 0u;
    else if (az < 0.75f) mag = 1u;
    else if (az < 1.25f) mag = 2u;
    else if (az < 1.75f) mag = 3u;
    else if (az < 2.50f) mag = 4u;
    else if (az < 3.50f) mag = 5u;
    else if (az < 5.00f) mag = 6u;
    else                 mag = 7u;
    return static_cast<uint8_t>(sbit | mag);
}

// Quantize `dim` floats into packed FP4 E2M1 (dim/2 B) + 1x16 FP8 E4M3 scales (dim/16 B) = 288 B for dim=512
inline void quantize_fp4_e4m3_16(
    const float* __restrict src,
    uint32_t dim,
    uint8_t* __restrict fp4_out,
    uint8_t* __restrict scales_e4m3_out) noexcept
{
    const uint32_t n_grp = dim / 16u;
    for (uint32_t g = 0; g < n_grp; ++g) {
        const float* x = src + g * 16u;
        const float max_a = max_abs_16_avx2(x);
        const uint8_t sb = encode_pos_e4m3(std::max(max_a / 6.0f, 1e-6f));
        scales_e4m3_out[g] = sb;
        const float inv_s = 1.0f / std::max(kE4M3Lut[sb], 1e-8f);
        uint8_t* dst = fp4_out + g * 8u;
        for (uint32_t b = 0; b < 8u; ++b) {
            const uint8_t lo = encode_e2m1_nibble(x[2u * b] * inv_s);
            const uint8_t hi = encode_e2m1_nibble(x[2u * b + 1u] * inv_s);
            dst[b] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

inline void dequantize_fp4_e4m3_16(
    const uint8_t* __restrict fp4_in,
    const uint8_t* __restrict scales_e4m3_in,
    uint32_t dim,
    float* __restrict dst) noexcept
{
    const __m128i lut_x2 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const uint32_t n_grp = dim / 16u;
    for (uint32_t g = 0; g < n_grp; ++g) {
        const __m256 vsc = _mm256_set1_ps(0.5f * kE4M3Lut[scales_e4m3_in[g]]);
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(fp4_in + g * 8u));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i nib16 = _mm_unpacklo_epi8(lo, hi);
        const __m128i w_i8 = _mm_shuffle_epi8(lut_x2, nib16);
        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_i8));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_i8, 8)));
        float* out = dst + g * 16u;
        _mm256_storeu_ps(out + 0, _mm256_mul_ps(vsc, w0));
        _mm256_storeu_ps(out + 8, _mm256_mul_ps(vsc, w1));
    }
}

inline float dot_fp4_e4m3_16_f32(
    const float* __restrict q,
    const uint8_t* __restrict fp4_in,
    const uint8_t* __restrict scales_e4m3_in,
    uint32_t dim) noexcept
{
    const __m128i lut_x2 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const uint32_t n_grp = dim / 16u;
    __m256 vtot = _mm256_setzero_ps();
    for (uint32_t g = 0; g < n_grp; ++g) {
        const __m256 vsc = _mm256_set1_ps(0.5f * kE4M3Lut[scales_e4m3_in[g]]);
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(fp4_in + g * 8u));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i nib16 = _mm_unpacklo_epi8(lo, hi);
        const __m128i w_i8 = _mm_shuffle_epi8(lut_x2, nib16);
        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_i8));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_i8, 8)));
        const float* qg = q + g * 16u;
        const __m256 prod = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 8), w1,
                                            _mm256_mul_ps(_mm256_loadu_ps(qg + 0), w0));
        vtot = _mm256_fmadd_ps(prod, vsc, vtot);
    }
    return spectral::simd::hsum256_ps(vtot);
}

// Quantize `dim` floats into packed FP4 E2M1 (dim/2 B) + 1x32 UE8M0 scales (dim/32 B) = 68 B for dim=128
inline void quantize_fp4_ue8m0_32(
    const float* __restrict src,
    uint32_t dim,
    uint8_t* __restrict fp4_out,
    uint8_t* __restrict scales_ue8m0_out) noexcept
{
    const uint32_t n_grp = dim / 32u;
    for (uint32_t g = 0; g < n_grp; ++g) {
        const float* x = src + g * 32u;
        const float max_a = max_abs_32_avx2(x);
        const uint8_t sb = encode_ue8m0(std::max(max_a / 6.0f, 1e-12f));
        scales_ue8m0_out[g] = sb;
        const float inv_s = 1.0f / std::max(kE8M0Lut[sb], 1e-12f);
        uint8_t* dst = fp4_out + g * 16u;
        for (uint32_t b = 0; b < 16u; ++b) {
            const uint8_t lo = encode_e2m1_nibble(x[2u * b] * inv_s);
            const uint8_t hi = encode_e2m1_nibble(x[2u * b + 1u] * inv_s);
            dst[b] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

inline float dot_fp4_ue8m0_32_f32(
    const float* __restrict q,
    const uint8_t* __restrict fp4_in,
    const uint8_t* __restrict scales_ue8m0_in,
    uint32_t dim) noexcept
{
    const __m128i lut_x2 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const uint32_t n_grp = dim / 32u;
    __m256 vtot = _mm256_setzero_ps();
    for (uint32_t g = 0; g < n_grp; ++g) {
        const __m256 vsc = _mm256_set1_ps(0.5f * kE8M0Lut[scales_ue8m0_in[g]]);
        const uint8_t* src = fp4_in + g * 16u;
        const float* qg = q + g * 32u;

        const __m128i raw0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + 0));
        const __m128i nib0 = _mm_unpacklo_epi8(_mm_and_si128(raw0, mask0f),
                                               _mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f));
        const __m128i w0_i8 = _mm_shuffle_epi8(lut_x2, nib0);
        const __m256 p0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(qg + 8), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0_i8, 8))),
            _mm256_mul_ps(_mm256_loadu_ps(qg + 0), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0_i8))));

        const __m128i raw1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + 8));
        const __m128i nib1 = _mm_unpacklo_epi8(_mm_and_si128(raw1, mask0f),
                                               _mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f));
        const __m128i w1_i8 = _mm_shuffle_epi8(lut_x2, nib1);
        const __m256 p1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(qg + 24), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w1_i8, 8))),
            _mm256_mul_ps(_mm256_loadu_ps(qg + 16), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w1_i8))));

        vtot = _mm256_fmadd_ps(_mm256_add_ps(p0, p1), vsc, vtot);
    }
    return spectral::simd::hsum256_ps(vtot);
}

// Quantize `dim` floats into FP8 E4M3 (dim B) + 1x32 UE8M0 scales (dim/32 B) = 528 B for dim=512 (SWA-128!)
inline void quantize_fp8_ue8m0_32(
    const float* __restrict src,
    uint32_t dim,
    uint8_t* __restrict fp8_out,
    uint8_t* __restrict scales_ue8m0_out) noexcept
{
    const uint32_t n_grp = dim / 32u;
    for (uint32_t g = 0; g < n_grp; ++g) {
        const float* x = src + g * 32u;
        const float max_a = max_abs_32_avx2(x);
        const uint8_t sb = encode_ue8m0(std::max(max_a / 448.0f, 1e-12f));
        scales_ue8m0_out[g] = sb;
        const float inv_s = 1.0f / std::max(kE8M0Lut[sb], 1e-12f);
        uint8_t* dst = fp8_out + g * 32u;
        for (uint32_t i = 0; i < 32u; ++i) {
            dst[i] = encode_signed_e4m3(x[i] * inv_s);
        }
    }
}

inline void dequantize_fp8_ue8m0_32(
    const uint8_t* __restrict fp8_in,
    const uint8_t* __restrict scales_ue8m0_in,
    uint32_t dim,
    float* __restrict dst) noexcept
{
    const uint32_t n_grp = dim / 32u;
    for (uint32_t g = 0; g < n_grp; ++g) {
        const __m256 vsc = _mm256_set1_ps(kE8M0Lut[scales_ue8m0_in[g]]);
        const uint8_t* src = fp8_in + g * 32u;
        float* out = dst + g * 32u;
        for (uint32_t i = 0; i < 32u; i += 8u) {
            const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
            const __m256i idx = _mm256_cvtepu8_epi32(b8);
            const __m256 val = _mm256_i32gather_ps(kE4M3Lut.data(), idx, 4);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(vsc, val));
        }
    }
}

} // namespace kv_detail

// Preserved Legacy v6.0-v11.0 2-Bit Polar KV Cache (with zero-alloc `acc_rot_buf_`)
class KvPolar2BitCache {
public:
    KvPolar2BitCache(size_t head_dim, size_t max_tokens, uint64_t rht_seed = 0x4B563242ULL)
        : head_dim_(head_dim),
          max_tokens_(max_tokens),
          rht_seed_(rht_seed),
          num_tokens_(0),
          bytes_per_tok_(head_dim / 4),
          k_packed_(max_tokens * (head_dim / 4), 0),
          k_tiled_(((max_tokens + 31) / 32) * (head_dim / 4) * 32, 0),
          v_packed_(max_tokens * (head_dim / 4), 0),
          k_scales_f16_(((max_tokens + 7) & ~size_t(7)), 0),
          v_scales_f16_(((max_tokens + 7) & ~size_t(7)), 0),
          cum_attn_score_(max_tokens, 0.0f),
          q_rot_buf_(head_dim, 0.0f),
          acc_rot_buf_(head_dim, 0.0f),
          compress_rot_buf_(head_dim, 0.0f) {}

    void reset() noexcept {
        num_tokens_ = 0;
        std::fill(cum_attn_score_.begin(), cum_attn_score_.end(), 0.0f);
    }

    void append_token(const float* k_in, const float* v_in) {
        if (max_tokens_ == 0) return;
        size_t slot = num_tokens_;
        if (slot >= max_tokens_) {
            slot = select_h2o_eviction_slot();
        } else {
            ++num_tokens_;
        }
        uint8_t* kp = k_packed_.data() + slot * bytes_per_tok_;
        compress_vec(k_in, kp, k_scales_f16_[slot]);
        compress_vec(v_in, v_packed_.data() + slot * bytes_per_tok_, v_scales_f16_[slot]);

        const size_t tile = slot >> 5;
        const size_t lane = slot & 31u;
        uint8_t* kt = k_tiled_.data() + tile * bytes_per_tok_ * 32 + lane;
        for (size_t b = 0; b < bytes_per_tok_; ++b) {
            kt[b * 32] = kp[b];
        }
        cum_attn_score_[slot] = 0.0f;
    }

    void score_queries_compressed_scalar(const float* q_in, float* scores_out) const {
        AlignedVec<float> q_rot(head_dim_);
        std::copy(q_in, q_in + head_dim_, q_rot.data());
        kernels::rht_forward_avx2(q_rot.data(), head_dim_, rht_seed_);

        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim_));
        for (size_t t = 0; t < num_tokens_; ++t) {
            const uint8_t* kp = k_packed_.data() + t * bytes_per_tok_;
            const float ks = kernels::f16_to_float(k_scales_f16_[t]);
            float dot = 0.0f;
            for (size_t b = 0; b < bytes_per_tok_; ++b) {
                uint8_t byte = kp[b];
                dot += q_rot[4 * b + 0] * kernels::kGaussianCentroids2Bit[byte & 0x3u]
                     + q_rot[4 * b + 1] * kernels::kGaussianCentroids2Bit[(byte >> 2) & 0x3u]
                     + q_rot[4 * b + 2] * kernels::kGaussianCentroids2Bit[(byte >> 4) & 0x3u]
                     + q_rot[4 * b + 3] * kernels::kGaussianCentroids2Bit[(byte >> 6) & 0x3u];
            }
            scores_out[t] = dot * ks * inv_sqrt_d;
        }
    }

    void score_queries_compressed(const float* q_in, float* scores_out) {
        if (num_tokens_ == 0) return;
        if (head_dim_ < 64 || (head_dim_ % 64) != 0) {
            score_queries_compressed_scalar(q_in, scores_out);
            return;
        }

        std::copy(q_in, q_in + head_dim_, q_rot_buf_.data());
        kernels::rht_forward_avx2(q_rot_buf_.data(), head_dim_, rht_seed_);
        kernels::build_activation_lut2(q_rot_buf_.data(), head_dim_, q_lut_buf_);

        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim_));
        const size_t n_groups  = head_dim_ / 64;
        const __m256i mask_lo  = _mm256_set1_epi8(0x0F);
        const __m256i v_one    = _mm256_set1_epi8(1);

        size_t t = 0;
        for (; t + 32 <= num_tokens_; t += 32) {
            const uint8_t* k_tile = k_tiled_.data() + (t >> 5) * bytes_per_tok_ * 32;
            if (t + 64 <= num_tokens_) {
                const char* nxt = reinterpret_cast<const char*>(k_tile + bytes_per_tok_ * 32);
                for (size_t off = 0; off < bytes_per_tok_ * 32; off += 64) {
                    _mm_prefetch(nxt + off, _MM_HINT_T0);
                }
            }

            __m256 f_acc0 = _mm256_setzero_ps(), f_acc1 = _mm256_setzero_ps();
            __m256 f_acc2 = _mm256_setzero_ps(), f_acc3 = _mm256_setzero_ps();

            for (size_t g = 0; g < n_groups; ++g) {
                const __m256 vg_deq = _mm256_set1_ps(q_lut_buf_.group_act_scales[g] * inv_sqrt_d);
                const int8_t* lut_grp = q_lut_buf_.lut_i8.data() + g * 32 * 16;
                __m256i sum_lo = _mm256_setzero_si256();
                __m256i sum_hi = _mm256_setzero_si256();

                for (size_t b = 0; b < 16; ++b) {
                    const __m256i w = _mm256_load_si256(
                        reinterpret_cast<const __m256i*>(k_tile + (g * 16 + b) * 32));
                    const __m256i v_lo = _mm256_and_si256(w, mask_lo);
                    const __m256i v_hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask_lo);

                    const __m256i lut0 = _mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_grp + (2 * b) * 16)));
                    const __m256i lut1 = _mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_grp + (2 * b + 1) * 16)));

                    const __m256i p0 = _mm256_shuffle_epi8(lut0, v_lo);
                    const __m256i p1 = _mm256_shuffle_epi8(lut1, v_hi);
                    sum_lo = _mm256_add_epi16(sum_lo, _mm256_maddubs_epi16(v_one, _mm256_unpacklo_epi8(p0, p1)));
                    sum_hi = _mm256_add_epi16(sum_hi, _mm256_maddubs_epi16(v_one, _mm256_unpackhi_epi8(p0, p1)));
                }

                f_acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum_lo))), vg_deq, f_acc0);
                f_acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum_hi))), vg_deq, f_acc1);
                f_acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum_lo, 1))), vg_deq, f_acc2);
                f_acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum_hi, 1))), vg_deq, f_acc3);
            }

            _mm256_storeu_ps(scores_out + t +  0, _mm256_mul_ps(f_acc0, kernels::unpack_f16x8_avx2(&k_scales_f16_[t +  0])));
            _mm256_storeu_ps(scores_out + t +  8, _mm256_mul_ps(f_acc1, kernels::unpack_f16x8_avx2(&k_scales_f16_[t +  8])));
            _mm256_storeu_ps(scores_out + t + 16, _mm256_mul_ps(f_acc2, kernels::unpack_f16x8_avx2(&k_scales_f16_[t + 16])));
            _mm256_storeu_ps(scores_out + t + 24, _mm256_mul_ps(f_acc3, kernels::unpack_f16x8_avx2(&k_scales_f16_[t + 24])));
        }

        const __m256 vcent = _mm256_setr_ps(
            kernels::kGaussianCentroids2Bit[0], kernels::kGaussianCentroids2Bit[1],
            kernels::kGaussianCentroids2Bit[2], kernels::kGaussianCentroids2Bit[3],
            0.0f, 0.0f, 0.0f, 0.0f);
        for (; t < num_tokens_; ++t) {
            const uint8_t* kp = k_packed_.data() + t * bytes_per_tok_;
            const float ks = kernels::f16_to_float(k_scales_f16_[t]);
            __m256 vacc = _mm256_setzero_ps();
            size_t b = 0;
            for (; b + 2 <= bytes_per_tok_; b += 2) {
                const uint8_t b0 = kp[b];
                const uint8_t b1 = kp[b + 1];
                const __m256i idx = _mm256_setr_epi32(
                    b0 & 3, (b0 >> 2) & 3, (b0 >> 4) & 3, (b0 >> 6) & 3,
                    b1 & 3, (b1 >> 2) & 3, (b1 >> 4) & 3, (b1 >> 6) & 3);
                const __m256 vc = _mm256_permutevar8x32_ps(vcent, idx);
                vacc = _mm256_fmadd_ps(_mm256_loadu_ps(q_rot_buf_.data() + 4 * b), vc, vacc);
            }
            float dot = spectral::simd::hsum256_ps(vacc);
            for (; b < bytes_per_tok_; ++b) {
                uint8_t byte = kp[b];
                dot += q_rot_buf_[4 * b + 0] * kernels::kGaussianCentroids2Bit[byte & 0x3u]
                     + q_rot_buf_[4 * b + 1] * kernels::kGaussianCentroids2Bit[(byte >> 2) & 0x3u]
                     + q_rot_buf_[4 * b + 2] * kernels::kGaussianCentroids2Bit[(byte >> 4) & 0x3u]
                     + q_rot_buf_[4 * b + 3] * kernels::kGaussianCentroids2Bit[(byte >> 6) & 0x3u];
            }
            scores_out[t] = dot * ks * inv_sqrt_d;
        }
    }

    void weighted_value_sum(const float* attn_probs, float* out_v) noexcept {
        std::fill_n(acc_rot_buf_.data(), head_dim_, 0.0f);
        const __m256 vcent = _mm256_setr_ps(
            kernels::kGaussianCentroids2Bit[0], kernels::kGaussianCentroids2Bit[1],
            kernels::kGaussianCentroids2Bit[2], kernels::kGaussianCentroids2Bit[3],
            0.0f, 0.0f, 0.0f, 0.0f);
        for (size_t t = 0; t < num_tokens_; ++t) {
            const float p = attn_probs[t];
            cum_attn_score_[t] += p;
            if (p < 1e-6f) continue;
            const float ps = p * kernels::f16_to_float(v_scales_f16_[t]);
            const __m256 vps = _mm256_set1_ps(ps);
            const uint8_t* vp = v_packed_.data() + t * bytes_per_tok_;
            size_t b = 0;
            for (; b + 2 <= bytes_per_tok_; b += 2) {
                const uint8_t b0 = vp[b];
                const uint8_t b1 = vp[b + 1];
                const __m256i idx = _mm256_setr_epi32(
                    b0 & 3, (b0 >> 2) & 3, (b0 >> 4) & 3, (b0 >> 6) & 3,
                    b1 & 3, (b1 >> 2) & 3, (b1 >> 4) & 3, (b1 >> 6) & 3);
                const __m256 vc = _mm256_permutevar8x32_ps(vcent, idx);
                float* dst = acc_rot_buf_.data() + 4 * b;
                _mm256_storeu_ps(dst, _mm256_fmadd_ps(vps, vc, _mm256_loadu_ps(dst)));
            }
            for (; b < bytes_per_tok_; ++b) {
                uint8_t byte = vp[b];
                acc_rot_buf_[4 * b + 0] += ps * kernels::kGaussianCentroids2Bit[byte & 0x3u];
                acc_rot_buf_[4 * b + 1] += ps * kernels::kGaussianCentroids2Bit[(byte >> 2) & 0x3u];
                acc_rot_buf_[4 * b + 2] += ps * kernels::kGaussianCentroids2Bit[(byte >> 4) & 0x3u];
                acc_rot_buf_[4 * b + 3] += ps * kernels::kGaussianCentroids2Bit[(byte >> 6) & 0x3u];
            }
        }
        kernels::rht_inverse_avx2(acc_rot_buf_.data(), head_dim_, rht_seed_);
        std::copy(acc_rot_buf_.data(), acc_rot_buf_.data() + head_dim_, out_v);
    }

    size_t num_tokens() const noexcept { return num_tokens_; }
    size_t serialized_nbytes() const noexcept {
        return num_tokens_ * (2 * bytes_per_tok_ + 2 * sizeof(uint16_t));
    }
    size_t raw_fp16_bytes() const noexcept {
        return num_tokens_ * 2 * head_dim_ * sizeof(uint16_t);
    }
    double compression_ratio_fp16() const noexcept {
        size_t s = serialized_nbytes();
        return s > 0 ? static_cast<double>(raw_fp16_bytes()) / static_cast<double>(s) : 0.0;
    }

private:
    void compress_vec(const float* src, uint8_t* dst_packed, uint16_t& scale_f16) noexcept {
        std::copy(src, src + head_dim_, compress_rot_buf_.data());
        kernels::rht_forward_avx2(compress_rot_buf_.data(), head_dim_, rht_seed_);

        const double s2 = static_cast<double>(
            spectral::simd::dot_f32_avx2(compress_rot_buf_.data(), compress_rot_buf_.data(), head_dim_));
        float scale = std::max(1e-8f, static_cast<float>(std::sqrt(s2 / static_cast<double>(head_dim_))));
        float inv_s = 1.0f / scale;
        scale_f16 = kernels::float_to_f16(scale);

        for (size_t b = 0; b < bytes_per_tok_; ++b) {
            uint8_t byte = 0;
            for (int k = 0; k < 4; ++k) {
                float z = compress_rot_buf_[4 * b + k] * inv_s;
                uint8_t q = (z >= 0.0f)
                    ? (z >= kernels::kGaussianThresholds2Bit[2] ? 3u : 2u)
                    : (z >= kernels::kGaussianThresholds2Bit[0] ? 1u : 0u);
                byte |= static_cast<uint8_t>(q << (2 * k));
            }
            dst_packed[b] = byte;
        }
    }

    size_t select_h2o_eviction_slot() const noexcept {
        const size_t sink = std::min<size_t>(4, max_tokens_ / 4);
        const size_t recent = std::min<size_t>(16, max_tokens_ / 4);
        size_t best_evict = sink;
        float min_score = 1e30f;
        for (size_t i = sink; i + recent < max_tokens_; ++i) {
            if (cum_attn_score_[i] < min_score) {
                min_score = cum_attn_score_[i];
                best_evict = i;
            }
        }
        return best_evict;
    }

    size_t head_dim_;
    size_t max_tokens_;
    uint64_t rht_seed_;
    size_t num_tokens_;
    size_t bytes_per_tok_;
    AlignedVec<uint8_t> k_packed_;
    AlignedVec<uint8_t> k_tiled_;
    AlignedVec<uint8_t> v_packed_;
    AlignedVec<uint16_t> k_scales_f16_;
    AlignedVec<uint16_t> v_scales_f16_;
    std::vector<float> cum_attn_score_;
    AlignedVec<float> q_rot_buf_;
    AlignedVec<float> acc_rot_buf_;
    AlignedVec<float> compress_rot_buf_;
    kernels::ActivationLut2 q_lut_buf_;
};

} // namespace spectral::compression
