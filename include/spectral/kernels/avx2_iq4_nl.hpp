#pragma once
// Spectral-Stream-CPP v18.0: 4-Bit Non-Linear Gaussian `IQ4_NL` CPU AVX2 Kernel
// High-fidelity production anchor (~4.50 bpw, ~21 dB SNR, rel_mse < 0.008) for
// Attention Q/K/V/O, MoE Routers, and LM Head — matching our RDNA 2 `iq4_nl_gemv.comp` shader!
// Phase 3: Eliminates scalar inner-loop codebook lookups via `_mm256_shuffle_epi8` split-byte
// int16 LUTs and adds `+256B` `_mm_prefetch(..., _MM_HINT_T0)` for Zen+ L1d streaming.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#include "../aligned_arena.hpp"
#include "avx2_primitives.hpp"
#include "avx2_lut_gemm.hpp"
#include "ccx_threadpool.hpp"

namespace spectral::kernels {

// Optimal 16-level non-linear Gaussian codebook (exact match with shaders/iq4_nl_gemv.comp)
inline constexpr float kIQ4_NL_Codebook[16] = {
    -1.0000f, -0.7165f, -0.5318f, -0.3849f, -0.2647f, -0.1636f, -0.0757f, -0.0080f,
     0.0684f,  0.1492f,  0.2421f,  0.3511f,  0.4836f,  0.6540f,  0.8819f,  1.2400f
};

// Exact decision midpoints between adjacent strictly increasing codebook centroids
inline constexpr float kIQ4_NL_Midpoints[15] = {
    0.5f * (kIQ4_NL_Codebook[0]  + kIQ4_NL_Codebook[1]),
    0.5f * (kIQ4_NL_Codebook[1]  + kIQ4_NL_Codebook[2]),
    0.5f * (kIQ4_NL_Codebook[2]  + kIQ4_NL_Codebook[3]),
    0.5f * (kIQ4_NL_Codebook[3]  + kIQ4_NL_Codebook[4]),
    0.5f * (kIQ4_NL_Codebook[4]  + kIQ4_NL_Codebook[5]),
    0.5f * (kIQ4_NL_Codebook[5]  + kIQ4_NL_Codebook[6]),
    0.5f * (kIQ4_NL_Codebook[6]  + kIQ4_NL_Codebook[7]),
    0.5f * (kIQ4_NL_Codebook[7]  + kIQ4_NL_Codebook[8]),
    0.5f * (kIQ4_NL_Codebook[8]  + kIQ4_NL_Codebook[9]),
    0.5f * (kIQ4_NL_Codebook[9]  + kIQ4_NL_Codebook[10]),
    0.5f * (kIQ4_NL_Codebook[10] + kIQ4_NL_Codebook[11]),
    0.5f * (kIQ4_NL_Codebook[11] + kIQ4_NL_Codebook[12]),
    0.5f * (kIQ4_NL_Codebook[12] + kIQ4_NL_Codebook[13]),
    0.5f * (kIQ4_NL_Codebook[13] + kIQ4_NL_Codebook[14]),
    0.5f * (kIQ4_NL_Codebook[14] + kIQ4_NL_Codebook[15])
};

// Exact 10000x integer representation of kIQ4_NL_Codebook split into lo/hi bytes for `_mm256_shuffle_epi8`
// Values: {-10000, -7165, -5318, -3849, -2647, -1636, -757, -80, 684, 1492, 2421, 3511, 4836, 6540, 8819, 12400}
inline constexpr int16_t kIQ4_NL_Q10000[16] = {
    -10000, -7165, -5318, -3849, -2647, -1636, -757, -80,
       684,  1492,  2421,  3511,  4836,  6540, 8819, 12400
};

struct PackedIQ4NLMatrix {
    static constexpr size_t kGroupSize = 32; // 32 weights = 16 bytes + 1 FP16 scale = 4.50 bpw
    size_t rows = 0;
    size_t cols = 0;
    size_t groups_per_row = 0;

    AlignedVec<uint8_t> packed_4bit;     // rows * (cols / 2)
    AlignedVec<uint16_t> group_scales_f16; // rows * groups_per_row

    size_t serialized_nbytes() const noexcept {
        return 32 + packed_4bit.size() + group_scales_f16.size() * sizeof(uint16_t);
    }
};

inline uint8_t iq4_nearest(float z) noexcept {
    uint8_t best = 0;
    float best_d = std::abs(z - kIQ4_NL_Codebook[0]);
    for (uint8_t k = 1; k < 16; ++k) {
        float d = std::abs(z - kIQ4_NL_Codebook[k]);
        if (d < best_d) { best_d = d; best = k; }
    }
    return best;
}

inline PackedIQ4NLMatrix quantize_iq4_nl(const float* W, size_t rows, size_t cols) {
    PackedIQ4NLMatrix out;
    out.rows = rows;
    out.cols = cols;
    out.groups_per_row = cols / PackedIQ4NLMatrix::kGroupSize;
    out.packed_4bit.resize(rows * (cols / 2), 0);
    out.group_scales_f16.resize(rows * out.groups_per_row, 0);

    const size_t groups_per_row = out.groups_per_row;
    const size_t row_bytes = cols / 2;

    auto quantize_rows = [&](size_t r_begin, size_t r_end, size_t) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 v_sign    = _mm256_set1_ps(-0.0f);
        const __m256 v_cb_lo   = _mm256_loadu_ps(kIQ4_NL_Codebook);
        const __m256 v_cb_hi   = _mm256_loadu_ps(kIQ4_NL_Codebook + 8);
        const __m256i v_nib_mul = _mm256_set1_epi16(0x1001);
        __m256 v_mid[15];
        for (int t = 0; t < 15; ++t) {
            v_mid[t] = _mm256_set1_ps(kIQ4_NL_Midpoints[t]);
        }

        auto lookup_cb = [&](const __m256i& qi) noexcept -> __m256 {
            const __m256 lo = _mm256_permutevar8x32_ps(v_cb_lo, qi);
            const __m256 hi = _mm256_permutevar8x32_ps(v_cb_hi, qi);
            const __m256 hm = _mm256_castsi256_ps(_mm256_slli_epi32(qi, 28));
            return _mm256_blendv_ps(lo, hi, hm);
        };

        for (size_t r = r_begin; r < r_end; ++r) {
            const float* row = W + r * cols;
            uint8_t* dst_row = out.packed_4bit.data() + r * row_bytes;
            uint16_t* dst_scales = out.group_scales_f16.data() + r * groups_per_row;

            for (size_t g = 0; g < groups_per_row; ++g) {
                const float* grp = row + g * PackedIQ4NLMatrix::kGroupSize;
                const __m256 w0 = _mm256_loadu_ps(grp + 0);
                const __m256 w1 = _mm256_loadu_ps(grp + 8);
                const __m256 w2 = _mm256_loadu_ps(grp + 16);
                const __m256 w3 = _mm256_loadu_ps(grp + 24);

                // Branchless AVX2 max_abs across all 32 weights
                const __m256 a0 = _mm256_andnot_ps(v_sign, w0);
                const __m256 a1 = _mm256_andnot_ps(v_sign, w1);
                const __m256 a2 = _mm256_andnot_ps(v_sign, w2);
                const __m256 a3 = _mm256_andnot_ps(v_sign, w3);
                const __m256 amax = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
                __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(amax), _mm256_extractf128_ps(amax, 1));
                m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
                m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
                const float max_abs = std::max(1e-8f, _mm_cvtss_f32(m128));
                float scale = max_abs / 1.15f;

                __m256i q0 = _mm256_setzero_si256();
                __m256i q1 = _mm256_setzero_si256();
                __m256i q2 = _mm256_setzero_si256();
                __m256i q3 = _mm256_setzero_si256();

                for (int it = 0; it < 2; ++it) {
                    const __m256 v_inv_s = _mm256_set1_ps(1.0f / std::max(scale, 1e-8f));
                    const __m256 z0 = _mm256_mul_ps(w0, v_inv_s);
                    const __m256 z1 = _mm256_mul_ps(w1, v_inv_s);
                    const __m256 z2 = _mm256_mul_ps(w2, v_inv_s);
                    const __m256 z3 = _mm256_mul_ps(w3, v_inv_s);

                    q0 = _mm256_setzero_si256();
                    q1 = _mm256_setzero_si256();
                    q2 = _mm256_setzero_si256();
                    q3 = _mm256_setzero_si256();
                    for (int t = 0; t < 15; ++t) {
                        const __m256 vt = v_mid[t];
                        q0 = _mm256_sub_epi32(q0, _mm256_castps_si256(_mm256_cmp_ps(z0, vt, _CMP_GT_OQ)));
                        q1 = _mm256_sub_epi32(q1, _mm256_castps_si256(_mm256_cmp_ps(z1, vt, _CMP_GT_OQ)));
                        q2 = _mm256_sub_epi32(q2, _mm256_castps_si256(_mm256_cmp_ps(z2, vt, _CMP_GT_OQ)));
                        q3 = _mm256_sub_epi32(q3, _mm256_castps_si256(_mm256_cmp_ps(z3, vt, _CMP_GT_OQ)));
                    }

                    const __m256 c0 = lookup_cb(q0);
                    const __m256 c1 = lookup_cb(q1);
                    const __m256 c2 = lookup_cb(q2);
                    const __m256 c3 = lookup_cb(q3);

                    auto hsum256_pd = [](__m256d v) noexcept -> double {
                        const __m128d lo = _mm256_castpd256_pd128(v);
                        const __m128d hi = _mm256_extractf128_pd(v, 1);
                        const __m128d s  = _mm_add_pd(lo, hi);
                        return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
                    };
                    __m256d vn0 = _mm256_setzero_pd(), vn1 = _mm256_setzero_pd();
                    __m256d vd0 = _mm256_setzero_pd(), vd1 = _mm256_setzero_pd();
                    auto accum_pd = [&](__m256 vw, __m256 vc) noexcept {
                        const __m256d w_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vw));
                        const __m256d w_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vw, 1));
                        const __m256d c_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vc));
                        const __m256d c_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vc, 1));
                        vn0 = _mm256_fmadd_pd(w_lo, c_lo, vn0);
                        vn1 = _mm256_fmadd_pd(w_hi, c_hi, vn1);
                        vd0 = _mm256_fmadd_pd(c_lo, c_lo, vd0);
                        vd1 = _mm256_fmadd_pd(c_hi, c_hi, vd1);
                    };
                    accum_pd(w0, c0);
                    accum_pd(w1, c1);
                    accum_pd(w2, c2);
                    accum_pd(w3, c3);
                    const double num = hsum256_pd(_mm256_add_pd(vn0, vn1));
                    const double den = hsum256_pd(_mm256_add_pd(vd0, vd1));

                    if (den > 1e-12) scale = static_cast<float>(std::max(1e-8, num / den));
                }

                dst_scales[g] = float_to_f16(scale);

                // Pack 32 4-bit indices into 16 contiguous bytes in-register
                const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packus_epi32(q0, q1), 0xD8);
                const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packus_epi32(q2, q3), 0xD8);
                const __m256i b03 = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);
                const __m256i nib16 = _mm256_maddubs_epi16(b03, v_nib_mul);
                const __m128i out16 = _mm_packus_epi16(
                    _mm256_castsi256_si128(nib16), _mm256_extracti128_si256(nib16, 1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + g * 16), out16);
            }
        }
#else
        for (size_t r = r_begin; r < r_end; ++r) {
            const float* row = W + r * cols;
            uint8_t* dst_row = out.packed_4bit.data() + r * row_bytes;

            for (size_t g = 0; g < groups_per_row; ++g) {
                const float* grp = row + g * PackedIQ4NLMatrix::kGroupSize;
                float max_abs = 1e-8f;
                for (size_t k = 0; k < PackedIQ4NLMatrix::kGroupSize; ++k) {
                    float a = std::abs(grp[k]);
                    if (a > max_abs) max_abs = a;
                }
                float scale = max_abs / 1.15f;

                uint8_t q[PackedIQ4NLMatrix::kGroupSize];
                for (int it = 0; it < 2; ++it) {
                    float inv_s = 1.0f / std::max(scale, 1e-8f);
                    double num = 0.0, den = 0.0;
                    for (size_t k = 0; k < PackedIQ4NLMatrix::kGroupSize; ++k) {
                        q[k] = iq4_nearest(grp[k] * inv_s);
                        float c = kIQ4_NL_Codebook[q[k]];
                        num += static_cast<double>(grp[k]) * c;
                        den += static_cast<double>(c) * c;
                    }
                    if (den > 1e-12) scale = static_cast<float>(std::max(1e-8, num / den));
                }
                out.group_scales_f16[r * groups_per_row + g] = float_to_f16(scale);

                uint8_t* dst = dst_row + g * 16;
                for (size_t b = 0; b < 16; ++b) {
                    dst[b] = static_cast<uint8_t>(q[2 * b] | (q[2 * b + 1] << 4));
                }
            }
        }
#endif
    };

    if (rows >= 64u) {
        CCXThreadPool::global().parallel_for(rows, quantize_rows);
    } else {
        quantize_rows(0u, rows, 0u);
    }
    return out;
}

inline void dequantize_iq4_nl(const PackedIQ4NLMatrix& mat, float* out_W) noexcept {
    const size_t rows = mat.rows;
    const size_t cols = mat.cols;
    const size_t groups_per_row = mat.groups_per_row;
    const size_t row_bytes = cols / 2u;

    auto dequant_rows = [&](size_t r_begin, size_t r_end, size_t) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 v_cb_lo = _mm256_loadu_ps(kIQ4_NL_Codebook);
        const __m256 v_cb_hi = _mm256_loadu_ps(kIQ4_NL_Codebook + 8);
        const __m128i mask0f = _mm_set1_epi8(0x0F);

        auto lookup_cb = [&](const __m256i& qi) noexcept -> __m256 {
            const __m256 lo = _mm256_permutevar8x32_ps(v_cb_lo, qi);
            const __m256 hi = _mm256_permutevar8x32_ps(v_cb_hi, qi);
            const __m256 hm = _mm256_castsi256_ps(_mm256_slli_epi32(qi, 28));
            return _mm256_blendv_ps(lo, hi, hm);
        };

        for (size_t r = r_begin; r < r_end; ++r) {
            const uint8_t* src_row = mat.packed_4bit.data() + r * row_bytes;
            const uint16_t* src_scales = mat.group_scales_f16.data() + r * groups_per_row;
            float* dst_row = out_W + r * cols;

            for (size_t g = 0; g < groups_per_row; ++g) {
                const uint8_t* src = src_row + g * 16u;
                float* dst = dst_row + g * 32u;
                _mm_prefetch(reinterpret_cast<const char*>(src) + 256, _MM_HINT_T0);

                const __m256 vs = _mm256_set1_ps(f16_to_float(src_scales[g]));
                const __m128i raw    = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
                const __m128i lo_nib = _mm_and_si128(raw, mask0f);
                const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                const __m128i idx0   = _mm_unpacklo_epi8(lo_nib, hi_nib);
                const __m128i idx1   = _mm_unpackhi_epi8(lo_nib, hi_nib);

                const __m256i q0 = _mm256_cvtepu8_epi32(idx0);
                const __m256i q1 = _mm256_cvtepu8_epi32(_mm_srli_si128(idx0, 8));
                const __m256i q2 = _mm256_cvtepu8_epi32(idx1);
                const __m256i q3 = _mm256_cvtepu8_epi32(_mm_srli_si128(idx1, 8));

                _mm256_storeu_ps(dst +  0, _mm256_mul_ps(vs, lookup_cb(q0)));
                _mm256_storeu_ps(dst +  8, _mm256_mul_ps(vs, lookup_cb(q1)));
                _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vs, lookup_cb(q2)));
                _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vs, lookup_cb(q3)));
            }
        }
#else
        for (size_t r = r_begin; r < r_end; ++r) {
            const uint8_t* src_row = mat.packed_4bit.data() + r * row_bytes;
            float* dst_row = out_W + r * cols;
            for (size_t g = 0; g < groups_per_row; ++g) {
                float s = f16_to_float(mat.group_scales_f16[r * groups_per_row + g]);
                const uint8_t* src = src_row + g * 16u;
                float* dst = dst_row + g * 32u;
                for (size_t b = 0; b < 16u; ++b) {
                    dst[2 * b + 0] = s * kIQ4_NL_Codebook[src[b] & 0x0Fu];
                    dst[2 * b + 1] = s * kIQ4_NL_Codebook[src[b] >> 4];
                }
            }
        }
#endif
    };

    if (rows >= 64u) {
        CCXThreadPool::global().parallel_for(rows, dequant_rows);
    } else {
        dequant_rows(0u, rows, 0u);
    }
}

inline void gemv_iq4_nl_avx2(const PackedIQ4NLMatrix& mat, const float* x, float* y,
                             size_t row_start = 0, size_t row_end = 0) noexcept {
    if (row_end == 0) row_end = mat.rows;
    const size_t n_groups = mat.groups_per_row;
    const size_t row_stride = mat.cols / 2;

    // Build split-byte 16-entry AVX2 vpshufb LUTs for exact 10000x codebook decode
    alignas(16) uint8_t lo8[16], hi8[16];
    for (int k = 0; k < 16; ++k) {
        const uint16_t u = static_cast<uint16_t>(kIQ4_NL_Q10000[k]);
        lo8[k] = static_cast<uint8_t>(u & 0xFFu);
        hi8[k] = static_cast<uint8_t>(u >> 8u);
    }
    const __m256i lut_lo = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(lo8)));
    const __m256i lut_hi = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(hi8)));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    constexpr float kInv10000 = 1e-4f;

    for (size_t r = row_start; r < row_end; ++r) {
        const uint8_t* wr = mat.packed_4bit.data() + r * row_stride;
        float acc = 0.0f;
        for (size_t g = 0; g < n_groups; ++g) {
            const uint8_t* wg = wr + g * 16;
            const float* xg = x + g * 32;
            _mm_prefetch(reinterpret_cast<const char*>(wg) + 256, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(xg) + 256, _MM_HINT_T0);

            // Unpack 16 packed bytes -> 32 nibble indices [w0..w15 | w16..w31] in-register
            const __m128i raw    = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wg));
            const __m128i lo_nib = _mm_and_si128(raw, mask0f);
            const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
            const __m128i idx0   = _mm_unpacklo_epi8(lo_nib, hi_nib);
            const __m128i idx1   = _mm_unpackhi_epi8(lo_nib, hi_nib);
            const __m256i idx    = _mm256_set_m128i(idx1, idx0);

            // Pure `_mm256_shuffle_epi8` 16-entry int16 LUT lookup (zero scalar table lookups!)
            const __m256i bl = _mm256_shuffle_epi8(lut_lo, idx);
            const __m256i bh = _mm256_shuffle_epi8(lut_hi, idx);
            const __m256i w16_a = _mm256_unpacklo_epi8(bl, bh); // lane0: w[0..7],  lane1: w[16..23]
            const __m256i w16_b = _mm256_unpackhi_epi8(bl, bh); // lane0: w[8..15], lane1: w[24..31]

            const __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(w16_a)));
            const __m256 wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(w16_b)));
            const __m256 wf2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(w16_a, 1)));
            const __m256 wf3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(w16_b, 1)));

            __m256 s0 = _mm256_mul_ps(wf0, _mm256_loadu_ps(xg + 0));
            __m256 s1 = _mm256_mul_ps(wf1, _mm256_loadu_ps(xg + 8));
            __m256 s2 = _mm256_mul_ps(wf2, _mm256_loadu_ps(xg + 16));
            __m256 s3 = _mm256_mul_ps(wf3, _mm256_loadu_ps(xg + 24));
            __m256 sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
            float gdot = hsum256_ps(sum);
            acc += gdot * (f16_to_float(mat.group_scales_f16[r * n_groups + g]) * kInv10000);
        }
        y[r] = acc;
    }
}

} // namespace spectral::kernels
