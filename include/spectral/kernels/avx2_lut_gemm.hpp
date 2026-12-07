#pragma once
// Spectral-Stream-CPP: Hand-Tuned AVX2 T-MAC / IQ2_KS 2-Bit LUT GEMM Kernel
// Implements in-lane `_mm256_shuffle_epi8` (vpshufb) lookup-table matrix-vector
// and small-batch (M=1..4) multiplication with ZERO AVX-VNNI or AVX-512 instructions.
//
// Encoding per block of 64 weights (group_size = 64):
//   - Quantized levels: 2-bit non-uniform optimal Gaussian centroids (Lloyd-Max for N(0,1)):
//       c = {-1.5104f, -0.4528f, +0.4528f, +1.5104f}
//     (Because Hadamard RHT flattens heavy-tailed weights into near-i.i.d. Gaussian!)
//   - For each pair of adjacent weights (w0, w1), 4 bits index 1 of 16 combinations:
//       idx = q0 | (q1 << 2)   in [0..15]
//   - Packed byte layout: 2 pairs (4 weights) per byte:
//       lo_nibble = byte & 0x0F   -> weights (2g, 2g+1)
//       hi_nibble = byte >> 4     -> weights (2g+2, 2g+3)
//   - Per-block metadata: 1 FP16/FP32 scale + optional BCOS channel bias/gain.
//   - Fast AVX2 LUT evaluation:
//       Precompute 16-entry int8 LUT per activation pair (a0, a1) scaled by act_scale:
//         LUT[q0 | (q1<<2)] = round(act_scale * (c[q0]*a0 + c[q1]*a1))
//       Duplicate 16-byte LUT into both 128-bit lanes of YMM, then execute pure
//       in-lane `_mm256_shuffle_epi8` (1 cycle latency, 0.5 CPI throughput on Zen+!).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

#include "../aligned_arena.hpp"
#include "avx2_primitives.hpp"
#include "ccx_threadpool.hpp"

namespace spectral::kernels {

// Optimal 2-bit Lloyd-Max centroids for unit-variance Gaussian N(0,1)
// Distortion = 0.1175 (vs 0.175 for uniform 2-bit) -> ~1.7 dB higher SNR for free!
inline constexpr float kGaussianCentroids2Bit[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};
inline constexpr float kGaussianThresholds2Bit[3] = {
    -0.9815988f, 0.0f, 0.9815988f
};

// Packed 2-bit LUT matrix with per-group scale (group_size = 64) and optional BCOS affine params.
struct PackedLut2Matrix {
    static constexpr size_t kGroupSize = 64; // 64 weights = 16 bytes packed!
    size_t rows = 0;
    size_t cols = 0;
    size_t groups_per_row = 0;
    uint64_t rht_seed = 0;      // 0 = no RHT, non-zero = blockwise RHT(64)
    bool use_bcos = false;

    // 32-byte aligned packed 2-bit weights: rows * (cols / 4) bytes
    // Stored in interleaved 32-byte tiles for contiguous AVX2 loads
    AlignedVec<uint8_t> packed_weights;
    // Per-group FP16 (stored as uint16_t IEEE-754 half) scales: rows * groups_per_row
    AlignedVec<uint16_t> group_scales_f16;
    // Per-row BCOS affine correction (alpha, beta) to eliminate quantization bias/variance drift
    AlignedVec<float> bcos_alpha;
    AlignedVec<float> bcos_beta;

    size_t serialized_nbytes() const noexcept {
        size_t hdr = 40; // dimensions + flags + seed
        size_t bcos_bytes = use_bcos ? (bcos_alpha.size() + bcos_beta.size()) * sizeof(float) : 0;
        return hdr + packed_weights.size() + group_scales_f16.size() * sizeof(uint16_t) + bcos_bytes;
    }
};

// float_to_f16, f16_to_float, and unpack_f16x8_avx2 are provided by avx2_primitives.hpp.

inline PackedLut2Matrix quantize_lut2_matrix(
    const float* W, size_t rows, size_t cols, bool use_bcos = true, uint64_t rht_seed = 0
) {
    PackedLut2Matrix out;
    out.rows = rows;
    out.cols = cols;
    out.groups_per_row = cols / PackedLut2Matrix::kGroupSize;
    out.rht_seed = rht_seed;
    out.use_bcos = use_bcos;

    out.packed_weights.resize(rows * (cols / 4), 0);
    out.group_scales_f16.resize(rows * out.groups_per_row, 0);
    if (use_bcos) {
        out.bcos_alpha.resize(rows, 1.0f);
        out.bcos_beta.resize(rows, 0.0f);
    }

    const size_t groups_per_row = out.groups_per_row;
    const size_t row_bytes = cols / 4;

    auto quantize_rows = [&](size_t r_begin, size_t r_end, size_t) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 vt0 = _mm256_set1_ps(kGaussianThresholds2Bit[0]);
        const __m256 vt1 = _mm256_set1_ps(kGaussianThresholds2Bit[1]);
        const __m256 vt2 = _mm256_set1_ps(kGaussianThresholds2Bit[2]);
        const __m256 vc0 = _mm256_set1_ps(kGaussianCentroids2Bit[0]);
        const __m256 vc1 = _mm256_set1_ps(kGaussianCentroids2Bit[1]);
        const __m256 vc2 = _mm256_set1_ps(kGaussianCentroids2Bit[2]);
        const __m256 vc3 = _mm256_set1_ps(kGaussianCentroids2Bit[3]);
        const __m256i v_zero     = _mm256_setzero_si256();
        const __m256i v_pair_mul = _mm256_set1_epi16(0x0401);
        const __m256i v_nib_mul  = _mm256_set1_epi16(0x1001);

        for (size_t r = r_begin; r < r_end; ++r) {
            const float* row = W + r * cols;
            uint8_t* dst_row = out.packed_weights.data() + r * row_bytes;
            uint16_t* dst_scales = out.group_scales_f16.data() + r * groups_per_row;

            double sum_w = 0.0, sum_q = 0.0, sum_wq = 0.0, sum_qq = 0.0;

            for (size_t g = 0; g < groups_per_row; ++g) {
                const float* grp = row + g * PackedLut2Matrix::kGroupSize;

                __m256 w[8];
                for (size_t j = 0; j < 8; ++j) {
                    w[j] = _mm256_loadu_ps(grp + j * 8);
                }

                auto hsum256_pd = [](__m256d v) noexcept -> double {
                    const __m128d lo = _mm256_castpd256_pd128(v);
                    const __m128d hi = _mm256_extractf128_pd(v, 1);
                    const __m128d s  = _mm_add_pd(lo, hi);
                    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
                };

                // Compute RMS std of group via AVX2 FP64 FMA (exact double parity)
                __m256d sq0 = _mm256_setzero_pd(), sq1 = _mm256_setzero_pd();
                __m256d sw0 = _mm256_setzero_pd(), sw1 = _mm256_setzero_pd();
                for (size_t j = 0; j < 8; ++j) {
                    const __m256d w_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(w[j]));
                    const __m256d w_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(w[j], 1));
                    sq0 = _mm256_fmadd_pd(w_lo, w_lo, sq0);
                    sq1 = _mm256_fmadd_pd(w_hi, w_hi, sq1);
                    if (use_bcos) {
                        sw0 = _mm256_add_pd(sw0, w_lo);
                        sw1 = _mm256_add_pd(sw1, w_hi);
                    }
                }
                const double sum_sq = hsum256_pd(_mm256_add_pd(sq0, sq1));
                float scale = static_cast<float>(std::sqrt(sum_sq / PackedLut2Matrix::kGroupSize));
                if (scale < 1e-8f) scale = 1e-8f;

                __m256i q[8];
                double last_num = 0.0;
                double last_den = 0.0;
                double sum_c_grp = 0.0;

                // 2 iterations of branchless AVX2 Lloyd-Max assignment + least-squares scale update
                for (int iter = 0; iter < 2; ++iter) {
                    const __m256 v_inv_s = _mm256_set1_ps(1.0f / scale);
                    __m256d vn0 = _mm256_setzero_pd(), vn1 = _mm256_setzero_pd();
                    __m256d vd0 = _mm256_setzero_pd(), vd1 = _mm256_setzero_pd();
                    __m256d vsc0 = _mm256_setzero_pd(), vsc1 = _mm256_setzero_pd();

                    for (size_t j = 0; j < 8; ++j) {
                        const __m256 vz = _mm256_mul_ps(w[j], v_inv_s);
                        const __m256 m0 = _mm256_cmp_ps(vz, vt0, _CMP_GE_OQ);
                        const __m256 m1 = _mm256_cmp_ps(vz, vt1, _CMP_GE_OQ);
                        const __m256 m2 = _mm256_cmp_ps(vz, vt2, _CMP_GE_OQ);
                        const __m256 c_neg = _mm256_blendv_ps(vc0, vc1, m0);
                        const __m256 c_pos = _mm256_blendv_ps(vc2, vc3, m2);
                        const __m256 vc    = _mm256_blendv_ps(c_neg, c_pos, m1);

                        const __m256d w_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(w[j]));
                        const __m256d w_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(w[j], 1));
                        const __m256d c_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vc));
                        const __m256d c_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vc, 1));
                        vn0 = _mm256_fmadd_pd(w_lo, c_lo, vn0);
                        vn1 = _mm256_fmadd_pd(w_hi, c_hi, vn1);
                        vd0 = _mm256_fmadd_pd(c_lo, c_lo, vd0);
                        vd1 = _mm256_fmadd_pd(c_hi, c_hi, vd1);

                        if (iter == 1) {
                            const __m256i m01 = _mm256_add_epi32(_mm256_castps_si256(m0), _mm256_castps_si256(m1));
                            q[j] = _mm256_sub_epi32(v_zero, _mm256_add_epi32(m01, _mm256_castps_si256(m2)));
                            if (use_bcos) {
                                vsc0 = _mm256_add_pd(vsc0, c_lo);
                                vsc1 = _mm256_add_pd(vsc1, c_hi);
                            }
                        }
                    }

                    last_num = hsum256_pd(_mm256_add_pd(vn0, vn1));
                    last_den = hsum256_pd(_mm256_add_pd(vd0, vd1));
                    if (iter == 1 && use_bcos) sum_c_grp = hsum256_pd(_mm256_add_pd(vsc0, vsc1));
                    if (last_den > 1e-12) scale = static_cast<float>(std::max(1e-8, last_num / last_den));
                }

                const uint16_t s16 = float_to_f16(scale);
                dst_scales[g] = s16;

                // Pack 64 2-bit codes into 16 bytes in-register
                const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packus_epi32(q[0], q[1]), 0xD8);
                const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packus_epi32(q[2], q[3]), 0xD8);
                const __m256i b0  = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);

                const __m256i p45 = _mm256_permute4x64_epi64(_mm256_packus_epi32(q[4], q[5]), 0xD8);
                const __m256i p67 = _mm256_permute4x64_epi64(_mm256_packus_epi32(q[6], q[7]), 0xD8);
                const __m256i b1  = _mm256_permute4x64_epi64(_mm256_packus_epi16(p45, p67), 0xD8);

                const __m256i n0  = _mm256_maddubs_epi16(b0, v_pair_mul);
                const __m256i n1  = _mm256_maddubs_epi16(b1, v_pair_mul);
                const __m256i n01 = _mm256_permute4x64_epi64(_mm256_packus_epi16(n0, n1), 0xD8);
                const __m256i bytes16 = _mm256_maddubs_epi16(n01, v_nib_mul);
                const __m128i out16 = _mm_packus_epi16(
                    _mm256_castsi256_si128(bytes16), _mm256_extracti128_si256(bytes16, 1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + g * 16), out16);

                if (use_bcos) {
                    const double s_eff = static_cast<double>(f16_to_float(s16));
                    sum_w  += hsum256_pd(_mm256_add_pd(sw0, sw1));
                    sum_q  += s_eff * sum_c_grp;
                    sum_wq += s_eff * last_num;
                    sum_qq += (s_eff * s_eff) * last_den;
                }
            }

            if (use_bcos) {
                const double inv_n = 1.0 / static_cast<double>(cols);
                const double mw = sum_w * inv_n;
                const double mq = sum_q * inv_n;
                const double var_q = sum_qq * inv_n - mq * mq;
                const double cov_wq = sum_wq * inv_n - mw * mq;
                const float alpha = (var_q > 1e-12) ? static_cast<float>(cov_wq / var_q) : 1.0f;
                const float beta = static_cast<float>(mw - alpha * mq);
                out.bcos_alpha[r] = alpha;
                out.bcos_beta[r] = beta;
            }
        }
#else
        for (size_t r = r_begin; r < r_end; ++r) {
            const float* row = W + r * cols;
            uint8_t* dst_row = out.packed_weights.data() + r * row_bytes;

            double sum_w = 0.0, sum_q = 0.0, sum_wq = 0.0, sum_qq = 0.0;

            for (size_t g = 0; g < groups_per_row; ++g) {
                const float* grp = row + g * PackedLut2Matrix::kGroupSize;

                double sum_sq = 0.0;
                for (size_t k = 0; k < PackedLut2Matrix::kGroupSize; ++k) {
                    sum_sq += static_cast<double>(grp[k]) * grp[k];
                }
                float scale = static_cast<float>(std::sqrt(sum_sq / PackedLut2Matrix::kGroupSize));
                if (scale < 1e-8f) scale = 1e-8f;

                uint8_t q[PackedLut2Matrix::kGroupSize];
                for (int iter = 0; iter < 2; ++iter) {
                    const float inv_s = 1.0f / scale;
                    double num = 0.0, den = 0.0;
                    for (size_t k = 0; k < PackedLut2Matrix::kGroupSize; ++k) {
                        const float z = grp[k] * inv_s;
                        uint8_t code = (z >= kGaussianThresholds2Bit[1])
                            ? (z >= kGaussianThresholds2Bit[2] ? 3u : 2u)
                            : (z >= kGaussianThresholds2Bit[0] ? 1u : 0u);
                        q[k] = code;
                        const float c = kGaussianCentroids2Bit[code];
                        num += static_cast<double>(grp[k]) * c;
                        den += static_cast<double>(c) * c;
                    }
                    if (den > 1e-12) scale = static_cast<float>(std::max(1e-8, num / den));
                }

                uint16_t s16 = float_to_f16(scale);
                out.group_scales_f16[r * groups_per_row + g] = s16;
                const float s_eff = f16_to_float(s16);

                uint8_t* dst_grp = dst_row + g * 16;
                for (size_t b = 0; b < 16; ++b) {
                    uint8_t lo = static_cast<uint8_t>(q[4 * b] | (q[4 * b + 1] << 2));
                    uint8_t hi = static_cast<uint8_t>(q[4 * b + 2] | (q[4 * b + 3] << 2));
                    dst_grp[b] = static_cast<uint8_t>(lo | (hi << 4));
                }

                if (use_bcos) {
                    for (size_t k = 0; k < PackedLut2Matrix::kGroupSize; ++k) {
                        const double qhat = static_cast<double>(s_eff) * kGaussianCentroids2Bit[q[k]];
                        sum_w += grp[k];
                        sum_q += qhat;
                        sum_wq += grp[k] * qhat;
                        sum_qq += qhat * qhat;
                    }
                }
            }

            if (use_bcos) {
                const double inv_n = 1.0 / static_cast<double>(cols);
                const double mw = sum_w * inv_n;
                const double mq = sum_q * inv_n;
                const double var_q = sum_qq * inv_n - mq * mq;
                const double cov_wq = sum_wq * inv_n - mw * mq;
                float alpha = (var_q > 1e-12) ? static_cast<float>(cov_wq / var_q) : 1.0f;
                float beta = static_cast<float>(mw - alpha * mq);
                out.bcos_alpha[r] = alpha;
                out.bcos_beta[r] = beta;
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

// Dequantize full matrix back to float32 (for honest_metrics verification)
inline void dequantize_lut2_matrix(const PackedLut2Matrix& mat, float* out_W) noexcept {
    const size_t rows = mat.rows;
    const size_t cols = mat.cols;
    const size_t groups_per_row = mat.groups_per_row;
    const size_t row_bytes = cols / 4u;

    auto dequant_rows = [&](size_t r_begin, size_t r_end, size_t) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 v_cb = _mm256_setr_ps(
            kGaussianCentroids2Bit[0], kGaussianCentroids2Bit[1],
            kGaussianCentroids2Bit[2], kGaussianCentroids2Bit[3],
            0.0f, 0.0f, 0.0f, 0.0f);
        const __m128i mask03 = _mm_set1_epi8(0x03);

        for (size_t r = r_begin; r < r_end; ++r) {
            const uint8_t* src_row = mat.packed_weights.data() + r * row_bytes;
            const uint16_t* src_scales = mat.group_scales_f16.data() + r * groups_per_row;
            float* dst_row = out_W + r * cols;
            const __m256 v_alpha = _mm256_set1_ps(mat.use_bcos ? mat.bcos_alpha[r] : 1.0f);
            const __m256 v_beta  = _mm256_set1_ps(mat.use_bcos ? mat.bcos_beta[r]  : 0.0f);

            for (size_t g = 0; g < groups_per_row; ++g) {
                const uint8_t* src_grp = src_row + g * 16u;
                float* dst_grp = dst_row + g * PackedLut2Matrix::kGroupSize;
                _mm_prefetch(reinterpret_cast<const char*>(src_grp) + 256, _MM_HINT_T0);

                const __m256 vs = _mm256_set1_ps(f16_to_float(src_scales[g]));

                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_grp));
                const __m128i p0  = _mm_and_si128(raw, mask03);
                const __m128i p1  = _mm_and_si128(_mm_srli_epi16(raw, 2), mask03);
                const __m128i p2  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask03);
                const __m128i p3  = _mm_and_si128(_mm_srli_epi16(raw, 6), mask03);

                const __m128i p01_lo = _mm_unpacklo_epi8(p0, p1);
                const __m128i p01_hi = _mm_unpackhi_epi8(p0, p1);
                const __m128i p23_lo = _mm_unpacklo_epi8(p2, p3);
                const __m128i p23_hi = _mm_unpackhi_epi8(p2, p3);

                const __m128i w0 = _mm_unpacklo_epi16(p01_lo, p23_lo);
                const __m128i w1 = _mm_unpackhi_epi16(p01_lo, p23_lo);
                const __m128i w2 = _mm_unpacklo_epi16(p01_hi, p23_hi);
                const __m128i w3 = _mm_unpackhi_epi16(p01_hi, p23_hi);

                auto store16 = [&](const __m128i& idx16, float* dst) noexcept {
                    const __m256i q_lo = _mm256_cvtepu8_epi32(idx16);
                    const __m256i q_hi = _mm256_cvtepu8_epi32(_mm_srli_si128(idx16, 8));
                    const __m256 c_lo  = _mm256_permutevar8x32_ps(v_cb, q_lo);
                    const __m256 c_hi  = _mm256_permutevar8x32_ps(v_cb, q_hi);
                    _mm256_storeu_ps(dst + 0, _mm256_fmadd_ps(v_alpha, _mm256_mul_ps(vs, c_lo), v_beta));
                    _mm256_storeu_ps(dst + 8, _mm256_fmadd_ps(v_alpha, _mm256_mul_ps(vs, c_hi), v_beta));
                };

                store16(w0, dst_grp +  0);
                store16(w1, dst_grp + 16);
                store16(w2, dst_grp + 32);
                store16(w3, dst_grp + 48);
            }
        }
#else
        for (size_t r = r_begin; r < r_end; ++r) {
            const uint8_t* src_row = mat.packed_weights.data() + r * row_bytes;
            float* dst_row = out_W + r * cols;
            const float alpha = mat.use_bcos ? mat.bcos_alpha[r] : 1.0f;
            const float beta  = mat.use_bcos ? mat.bcos_beta[r]  : 0.0f;

            for (size_t g = 0; g < groups_per_row; ++g) {
                const float s = f16_to_float(mat.group_scales_f16[r * groups_per_row + g]);
                const uint8_t* src_grp = src_row + g * 16u;
                float* dst_grp = dst_row + g * PackedLut2Matrix::kGroupSize;
                for (size_t b = 0; b < 16u; ++b) {
                    uint8_t byte = src_grp[b];
                    uint8_t q0 = byte & 0x3u;
                    uint8_t q1 = (byte >> 2) & 0x3u;
                    uint8_t q2 = (byte >> 4) & 0x3u;
                    uint8_t q3 = (byte >> 6) & 0x3u;
                    dst_grp[4 * b + 0] = alpha * (s * kGaussianCentroids2Bit[q0]) + beta;
                    dst_grp[4 * b + 1] = alpha * (s * kGaussianCentroids2Bit[q1]) + beta;
                    dst_grp[4 * b + 2] = alpha * (s * kGaussianCentroids2Bit[q2]) + beta;
                    dst_grp[4 * b + 3] = alpha * (s * kGaussianCentroids2Bit[q3]) + beta;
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

// Precomputed Activation LUT for T-MAC AVX2 vpshufb GEMV.
// Built ONCE per token (O(K)), reused across all N rows (amortized to ~0% overhead!).
struct ActivationLut2 {
    size_t cols = 0;
    size_t num_pairs = 0;
    // For each pair p in [0, cols/2), 16 int8 LUT entries stored contiguously (16 bytes/pair)
    AlignedVec<int8_t> lut_i8;
    // Per-group (64 weights = 32 pairs) dequantization scale to map int8 LUT sums back to float32
    AlignedVec<float> group_act_scales;
    float sum_x = 0.0f; // For BCOS beta * sum(x) term
};

inline void build_activation_lut2(const float* x, size_t cols, ActivationLut2& out) {
    out.cols = cols;
    out.num_pairs = cols / 2;
    const size_t num_groups = cols / PackedLut2Matrix::kGroupSize;
    out.lut_i8.resize(out.num_pairs * 16);
    out.group_act_scales.resize(num_groups);

    double sx = 0.0;
    for (size_t i = 0; i < cols; ++i) sx += x[i];
    out.sum_x = static_cast<float>(sx);

    for (size_t g = 0; g < num_groups; ++g) {
        const float* xg = x + g * PackedLut2Matrix::kGroupSize;
        // Max possible pair dot product magnitude in this group: 1.5104 * (|a0| + |a1|)
        float max_pair = 1e-8f;
        for (size_t p = 0; p < 32; ++p) {
            float m = 1.5104176f * (std::abs(xg[2 * p]) + std::abs(xg[2 * p + 1]));
            if (m > max_pair) max_pair = m;
        }
        const float inv_scale = 127.0f / max_pair;
        out.group_act_scales[g] = max_pair / 127.0f;

        for (size_t p = 0; p < 32; ++p) {
            const float a0 = xg[2 * p] * inv_scale;
            const float a1 = xg[2 * p + 1] * inv_scale;
            int8_t* dst = out.lut_i8.data() + (g * 32 + p) * 16;
            for (int q1 = 0; q1 < 4; ++q1) {
                const float v1 = kGaussianCentroids2Bit[q1] * a1;
                for (int q0 = 0; q0 < 4; ++q0) {
                    float val = kGaussianCentroids2Bit[q0] * a0 + v1;
                    int iv = static_cast<int>(std::lrintf(val));
                    dst[q0 | (q1 << 2)] = static_cast<int8_t>(std::clamp(iv, -127, 127));
                }
            }
        }
    }
}

// High-throughput AVX2 T-MAC GEMV: y = W * x using pure in-lane vpshufb.
// Processes 4 rows simultaneously (4x register blocking) so each activation LUT
// load is reused 4 times in YMM registers, cutting L1D traffic by 4x!
inline void gemv_lut2_avx2(
    const PackedLut2Matrix& mat,
    const ActivationLut2& act_lut,
    float* y,
    size_t row_start = 0,
    size_t row_end = 0
) noexcept {
    if (row_end == 0) row_end = mat.rows;
    const size_t n_groups = mat.groups_per_row;
    const size_t row_stride = mat.cols / 4;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);

    size_t r = row_start;
    // 4-row unrolled AVX2 kernel (each YMM holds 2 copies of the 16-byte LUT: lo lane & hi lane)
    for (; r + 4 <= row_end; r += 4) {
        const uint8_t* w0 = mat.packed_weights.data() + (r + 0) * row_stride;
        const uint8_t* w1 = mat.packed_weights.data() + (r + 1) * row_stride;
        const uint8_t* w2 = mat.packed_weights.data() + (r + 2) * row_stride;
        const uint8_t* w3 = mat.packed_weights.data() + (r + 3) * row_stride;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (size_t g = 0; g < n_groups; ++g) {
            const int8_t* lut_base = act_lut.lut_i8.data() + g * 32 * 16;
            const uint8_t* g0 = w0 + g * 16;
            const uint8_t* g1 = w1 + g * 16;
            const uint8_t* g2 = w2 + g * 16;
            const uint8_t* g3 = w3 + g * 16;

            _mm_prefetch(reinterpret_cast<const char*>(g0) + 256, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(g1) + 256, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(g2) + 256, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(g3) + 256, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(lut_base) + 256, _MM_HINT_T0);

            // Load 16 bytes for each of 4 rows and transpose 4x16 -> 16x4 bytes in-register
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g0));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g1));
            const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g2));
            const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g3));

            const __m128i t01_lo = _mm_unpacklo_epi8(v0, v1);
            const __m128i t23_lo = _mm_unpacklo_epi8(v2, v3);
            const __m128i t01_hi = _mm_unpackhi_epi8(v0, v1);
            const __m128i t23_hi = _mm_unpackhi_epi8(v2, v3);
            const __m128i q[4] = {
                _mm_unpacklo_epi16(t01_lo, t23_lo), // bytes b=0..3 for rows 0..3
                _mm_unpackhi_epi16(t01_lo, t23_lo), // bytes b=4..7 for rows 0..3
                _mm_unpacklo_epi16(t01_hi, t23_hi), // bytes b=8..11 for rows 0..3
                _mm_unpackhi_epi16(t01_hi, t23_hi)  // bytes b=12..15 for rows 0..3
            };

            // Pure `_mm256_shuffle_epi8` inner loop (zero scalar table lookups!)
            __m128i acc4 = _mm_setzero_si128();
            for (size_t blk = 0; blk < 4; ++blk) {
                __m128i cur = q[blk];
                for (size_t sub = 0; sub < 4; ++sub) {
                    const size_t b = blk * 4 + sub;
                    const __m128i wb4 = _mm_cvtsi32_si128(_mm_cvtsi128_si32(cur));
                    cur = _mm_srli_si128(cur, 4);
                    const __m256i idx = _mm256_and_si256(
                        _mm256_set_m128i(_mm_srli_epi16(wb4, 4), wb4), mask_lo);
                    const __m256i lut_pair = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(lut_base + (2 * b) * 16));
                    const __m256i res = _mm256_shuffle_epi8(lut_pair, idx);
                    const __m128i r_lo = _mm_cvtepi8_epi32(_mm256_castsi256_si128(res));
                    const __m128i r_hi = _mm_cvtepi8_epi32(_mm256_extracti128_si256(res, 1));
                    acc4 = _mm_add_epi32(acc4, _mm_add_epi32(r_lo, r_hi));
                }
            }
            alignas(16) int32_t sums4[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(sums4), acc4);
            const int32_t s0 = sums4[0], s1 = sums4[1], s2 = sums4[2], s3 = sums4[3];

            const float a_s = act_lut.group_act_scales[g];
            acc0 += static_cast<float>(s0) * a_s * f16_to_float(mat.group_scales_f16[(r + 0) * n_groups + g]);
            acc1 += static_cast<float>(s1) * a_s * f16_to_float(mat.group_scales_f16[(r + 1) * n_groups + g]);
            acc2 += static_cast<float>(s2) * a_s * f16_to_float(mat.group_scales_f16[(r + 2) * n_groups + g]);
            acc3 += static_cast<float>(s3) * a_s * f16_to_float(mat.group_scales_f16[(r + 3) * n_groups + g]);
        }

        if (mat.use_bcos) {
            acc0 = mat.bcos_alpha[r + 0] * acc0 + mat.bcos_beta[r + 0] * act_lut.sum_x;
            acc1 = mat.bcos_alpha[r + 1] * acc1 + mat.bcos_beta[r + 1] * act_lut.sum_x;
            acc2 = mat.bcos_alpha[r + 2] * acc2 + mat.bcos_beta[r + 2] * act_lut.sum_x;
            acc3 = mat.bcos_alpha[r + 3] * acc3 + mat.bcos_beta[r + 3] * act_lut.sum_x;
        }
        y[r + 0] = acc0;
        y[r + 1] = acc1;
        y[r + 2] = acc2;
        y[r + 3] = acc3;
    }

    // Remainder rows
    for (; r < row_end; ++r) {
        const uint8_t* wr = mat.packed_weights.data() + r * row_stride;
        float acc = 0.0f;
        for (size_t g = 0; g < n_groups; ++g) {
            const int8_t* lut_base = act_lut.lut_i8.data() + g * 32 * 16;
            const uint8_t* gr = wr + g * 16;
            _mm_prefetch(reinterpret_cast<const char*>(gr) + 256, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(lut_base) + 256, _MM_HINT_T0);
            int32_t s = 0;
            for (size_t b = 0; b < 16; ++b) {
                const uint8_t byte = gr[b];
                const __m256i idx = _mm256_set_m128i(
                    _mm_cvtsi32_si128(static_cast<int>(byte >> 4)),
                    _mm_cvtsi32_si128(static_cast<int>(byte & 0x0Fu)));
                const __m256i lut_pair = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(lut_base + (2 * b) * 16));
                const __m256i res = _mm256_shuffle_epi8(lut_pair, idx);
                const int8_t v_lo = static_cast<int8_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(res)) & 0xFF);
                const int8_t v_hi = static_cast<int8_t>(_mm_cvtsi128_si32(_mm256_extracti128_si256(res, 1)) & 0xFF);
                s += static_cast<int32_t>(v_lo) + static_cast<int32_t>(v_hi);
            }
            acc += static_cast<float>(s) * act_lut.group_act_scales[g]
                 * f16_to_float(mat.group_scales_f16[r * n_groups + g]);
        }
        if (mat.use_bcos) {
            acc = mat.bcos_alpha[r] * acc + mat.bcos_beta[r] * act_lut.sum_x;
        }
        y[r] = acc;
    }
}

// ============================================================================
// TRUE 32-ROW COLUMN-INTERLEAVED T-MAC AVX2 VPSHUFB ENGINE (MAXIMUM PERFORMANCE)
// ============================================================================
// Transposes every 32 rows into a 32-byte vector per pair-index!
// Now 1 single `_mm256_shuffle_epi8(lut_broadcast, w_indices_32rows)` computes
// 32 output rows SIMULTANEOUSLY in 1 clock cycle (64 MACs per vpshufb!).
struct TiledLut2Matrix {
    static constexpr size_t kRowTile = 32;   // 32 rows processed per YMM register
    static constexpr size_t kGroupSize = 64; // 64 cols per scale group
    size_t rows = 0;
    size_t cols = 0;
    size_t row_tiles = 0;
    size_t groups_per_row = 0;
    bool use_bcos = false;

    // Layout: [row_tile][group][16 byte-positions][32 rows] -> 32-byte aligned!
    AlignedVec<uint8_t> tiled_weights;
    // Layout: [row_tile][group][32 rows] float32 scales for direct AVX2 _mm256_fmadd_ps
    AlignedVec<uint16_t> tiled_scales_f16;
    AlignedVec<float> bcos_alpha;
    AlignedVec<float> bcos_beta;

    size_t serialized_nbytes() const noexcept {
        size_t hdr = 40;
        size_t bcos_bytes = use_bcos ? (bcos_alpha.size() + bcos_beta.size()) * sizeof(float) : 0;
        return hdr + tiled_weights.size() + tiled_scales_f16.size() * sizeof(uint16_t) + bcos_bytes;
    }

    static TiledLut2Matrix from_packed(const PackedLut2Matrix& src) {
        TiledLut2Matrix dst;
        dst.rows = src.rows;
        dst.cols = src.cols;
        dst.row_tiles = (src.rows + kRowTile - 1) / kRowTile;
        dst.groups_per_row = src.groups_per_row;
        dst.use_bcos = src.use_bcos;
        dst.tiled_weights.assign(dst.row_tiles * dst.groups_per_row * 16 * kRowTile, 0);
        dst.tiled_scales_f16.assign(dst.row_tiles * dst.groups_per_row * kRowTile, 0);
        dst.bcos_alpha = src.bcos_alpha;
        dst.bcos_beta = src.bcos_beta;

        const size_t row_stride = src.cols / 4;
        for (size_t rt = 0; rt < dst.row_tiles; ++rt) {
            for (size_t g = 0; g < dst.groups_per_row; ++g) {
                uint8_t* tile_w = dst.tiled_weights.data() + ((rt * dst.groups_per_row + g) * 16) * kRowTile;
                uint16_t* tile_s = dst.tiled_scales_f16.data() + (rt * dst.groups_per_row + g) * kRowTile;
                for (size_t rr = 0; rr < kRowTile; ++rr) {
                    const size_t r = rt * kRowTile + rr;
                    if (r >= src.rows) break;
                    tile_s[rr] = src.group_scales_f16[r * dst.groups_per_row + g];
                    const uint8_t* src_grp = src.packed_weights.data() + r * row_stride + g * 16;
                    for (size_t b = 0; b < 16; ++b) {
                        tile_w[b * kRowTile + rr] = src_grp[b];
                    }
                }
            }
        }
        return dst;
    }
};

// Pure in-lane AVX2 vpshufb GEMV: 32 rows computed in parallel per YMM instruction!
// Zero horizontal reductions in the inner loop; 100% 32-byte aligned loads (`_mm256_load_si256`).
inline void gemv_tmac_tiled_avx2(
    const TiledLut2Matrix& mat,
    const ActivationLut2& act_lut,
    float* y,
    size_t tile_start = 0,
    size_t tile_end = 0
) noexcept {
    if (tile_end == 0) tile_end = mat.row_tiles;
    const size_t n_groups = mat.groups_per_row;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);

    for (size_t rt = tile_start; rt < tile_end; ++rt) {
        // 4 float32 accumulators holding 32 output rows (8 floats each)
        __m256 f_acc0 = _mm256_setzero_ps();
        __m256 f_acc1 = _mm256_setzero_ps();
        __m256 f_acc2 = _mm256_setzero_ps();
        __m256 f_acc3 = _mm256_setzero_ps();

        for (size_t g = 0; g < n_groups; ++g) {
            const uint8_t* tile_w = mat.tiled_weights.data() + ((rt * n_groups + g) * 16) * 32;
            const int8_t* lut_base = act_lut.lut_i8.data() + g * 32 * 16;

            if (g + 2 < n_groups) {
                const char* np = reinterpret_cast<const char*>(mat.tiled_weights.data() + ((rt * n_groups + g + 2) * 16) * 32);
                for (size_t off = 0; off < 512; off += 64) _mm_prefetch(np + off, _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(mat.tiled_scales_f16.data() + (rt * n_groups + g + 2) * 32), _MM_HINT_T0);
            }
            const __m256i v_one = _mm256_set1_epi8(1);
            __m256i acc16_lo = _mm256_setzero_si256(); // lane0: rows 0..7,  lane1: rows 16..23
            __m256i acc16_hi = _mm256_setzero_si256(); // lane0: rows 8..15, lane1: rows 24..31

            for (size_t b = 0; b < 16; ++b) {
                __m256i w_bytes = _mm256_load_si256(reinterpret_cast<const __m256i*>(tile_w + b * 32));
                __m256i idx_lo = _mm256_and_si256(w_bytes, mask_lo);
                __m256i idx_hi = _mm256_and_si256(_mm256_srli_epi16(w_bytes, 4), mask_lo);
                __m256i lut_lo = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_base + (2 * b) * 16)));
                __m256i lut_hi = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_base + (2 * b + 1) * 16)));
                __m256i res_lo = _mm256_shuffle_epi8(lut_lo, idx_lo);
                __m256i res_hi = _mm256_shuffle_epi8(lut_hi, idx_hi);
                acc16_lo = _mm256_add_epi16(acc16_lo, _mm256_maddubs_epi16(v_one, _mm256_unpacklo_epi8(res_lo, res_hi)));
                acc16_hi = _mm256_add_epi16(acc16_hi, _mm256_maddubs_epi16(v_one, _mm256_unpackhi_epi8(res_lo, res_hi)));
            }

            __m256 s_act = _mm256_set1_ps(act_lut.group_act_scales[g]);
            const uint16_t* s16_ptr = mat.tiled_scales_f16.data() + (rt * n_groups + g) * 32;
            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_lo)));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_hi)));
            __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_lo, 1)));
            __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_hi, 1)));

            f_acc0 = _mm256_fmadd_ps(f0, _mm256_mul_ps(s_act, unpack_f16x8_avx2(s16_ptr +  0)), f_acc0);
            f_acc1 = _mm256_fmadd_ps(f1, _mm256_mul_ps(s_act, unpack_f16x8_avx2(s16_ptr +  8)), f_acc1);
            f_acc2 = _mm256_fmadd_ps(f2, _mm256_mul_ps(s_act, unpack_f16x8_avx2(s16_ptr + 16)), f_acc2);
            f_acc3 = _mm256_fmadd_ps(f3, _mm256_mul_ps(s_act, unpack_f16x8_avx2(s16_ptr + 24)), f_acc3);
        }

        alignas(32) float out_buf[32];
        _mm256_store_ps(out_buf + 0,  f_acc0);
        _mm256_store_ps(out_buf + 8,  f_acc1);
        _mm256_store_ps(out_buf + 16, f_acc2);
        _mm256_store_ps(out_buf + 24, f_acc3);

        const size_t base_r = rt * 32;
        const size_t lim = std::min<size_t>(32, mat.rows - base_r);
        for (size_t rr = 0; rr < lim; ++rr) {
            float val = out_buf[rr];
            if (mat.use_bcos) {
                val = mat.bcos_alpha[base_r + rr] * val + mat.bcos_beta[base_r + rr] * act_lut.sum_x;
            }
            y[base_r + rr] = val;
        }
    }
}

// ============================================================================
// Wave 3: TmacBitSerialLutGemv — T-MAC / BitNet.cpp TL2 4-Weight Bit-Serial
//         AVX2 vpshufb LUT-GEMV with Mirror Consolidation & Zen+ 32 KB L1d Tiling
// ============================================================================
// Encoding per scale group of 64 weights (16 four-weight groups = 8 packed bytes/bit-plane):
//   - Bit-serial decomposition for B in {1, 2, 3, 4} bits:
//       w_hat = s_grp * sum_{b=0}^{B-1} 2^b * sigma_b,   sigma_b in {-1, +1}
//   - 4-weight mirror consolidation:
//       (s0, s1, s2, s3) -> mirror_sign = (s0 < 0), idx3 = ((s1!=s0)<<0) | ((s2!=s0)<<1) | ((s3!=s0)<<2)
//       code4 = idx3 | (mirror_sign << 3) in [0..15]
//     Only 8 positive combinations are computed per 4-activation group; entries [8..15] are
//     exact negated mirrors (-lut[0..7]), halving LUT construction FLOPs and guaranteeing symmetry.
//   - Zen+ 32 KB L1d-friendly tiling:
//       kRowTile = 32 rows (1 YMM = 32 output rows in parallel per vpshufb)
//       kColTile = 256 cols (4 scale groups = 1 KiB LUT + 2 KiB weights/plane << 32 KiB L1d).
//   - Bit-exact / 0-ULP parity between `gemv_avx2` and `tmac_lut_gemv_scalar`.
struct TmacBitSerialMatrix {
    static constexpr size_t kGroupWeights     = 4u;   // 4 weights per TL2 LUT entry
    static constexpr size_t kScaleGroup       = 64u;  // 64 weights = 16 4-weight groups = 8 packed bytes
    static constexpr size_t kBytesPerGroup    = 8u;   // 2 four-weight nibbles per byte
    static constexpr size_t kRowTile          = 32u;  // 32 rows per YMM register
    static constexpr size_t kGroupsPerColTile = 4u;   // 4 * 64 = 256 cols per Zen+ L1d tile

    size_t   rows           = 0u;
    size_t   cols           = 0u;
    size_t   row_tiles      = 0u;
    size_t   groups_per_row = 0u;
    uint32_t bits           = 2u; // 1..4 bit-planes

    // Layout: [row_tile][group][bit_plane][8 packed byte positions][32 rows] -> 32-byte aligned
    AlignedVec<uint8_t>  tiled_planes;
    // Layout: [row_tile][group][32 rows] IEEE-754 FP16 scales
    AlignedVec<uint16_t> tiled_scales_f16;

    size_t serialized_nbytes() const noexcept {
        return 32u + tiled_planes.size() + tiled_scales_f16.size() * sizeof(uint16_t);
    }
};

struct TmacMirrorLut {
    size_t cols       = 0u;
    size_t num_groups = 0u; // cols / 64
    // Per 4-weight group: 16 int8 entries where [0..7] = +pos, [8..15] = -pos (mirror consolidated)
    AlignedVec<int8_t> lut_i8;
    // Per 64-weight scale group: float32 dequantization scale
    AlignedVec<float>  group_act_scales;
};

class TmacBitSerialLutGemv {
public:
    static TmacBitSerialMatrix quantize(
        const float* W, size_t rows, size_t cols, uint32_t bits = 2u)
    {
        TmacBitSerialMatrix out{};
        if (!W || rows == 0u || cols == 0u || (cols % TmacBitSerialMatrix::kScaleGroup) != 0u) {
            return out;
        }
        bits = std::clamp(bits, 1u, 4u);
        out.rows           = rows;
        out.cols           = cols;
        out.bits           = bits;
        out.row_tiles      = (rows + TmacBitSerialMatrix::kRowTile - 1u) / TmacBitSerialMatrix::kRowTile;
        out.groups_per_row = cols / TmacBitSerialMatrix::kScaleGroup;

        const size_t plane_stride = static_cast<size_t>(bits) * TmacBitSerialMatrix::kBytesPerGroup * TmacBitSerialMatrix::kRowTile;
        out.tiled_planes.assign(out.row_tiles * out.groups_per_row * plane_stride, 0u);
        out.tiled_scales_f16.assign(out.row_tiles * out.groups_per_row * TmacBitSerialMatrix::kRowTile, 0u);

        const int max_odd = (1 << bits) - 1; // 1, 3, 7, 15
        const float max_odd_f = static_cast<float>(max_odd);
        const size_t groups_per_row = out.groups_per_row;

        auto quantize_tiles = [&](size_t rt_begin, size_t rt_end, size_t) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
            const __m256 v_sign        = _mm256_set1_ps(-0.0f);
            const __m256 v_max_odd_f   = _mm256_set1_ps(max_odd_f);
            const __m256 v_neg_max_odd = _mm256_set1_ps(-max_odd_f);
            const __m256 v_half        = _mm256_set1_ps(0.5f);
            const __m256i v_zero_i     = _mm256_setzero_si256();
            const __m256i v_max_odd_i  = _mm256_set1_epi32(max_odd);
            const __m128i v_mask0f     = _mm_set1_epi8(0x0F);
            // 4-bit raw bit-plane nibble (b0|b1<<1|b2<<2|b3<<3) -> mirror-consolidated code4
            const __m128i v_enc_lut    = _mm_setr_epi8(
                8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15, 0);

            for (size_t rt = rt_begin; rt < rt_end; ++rt) {
                const size_t base_r = rt * TmacBitSerialMatrix::kRowTile;
                const size_t lim_rr = std::min<size_t>(TmacBitSerialMatrix::kRowTile, rows - base_r);

                for (size_t g = 0u; g < groups_per_row; ++g) {
                    uint8_t*  tile_p = out.tiled_planes.data() + (rt * groups_per_row + g) * plane_stride;
                    uint16_t* tile_s = out.tiled_scales_f16.data() + (rt * groups_per_row + g) * TmacBitSerialMatrix::kRowTile;

                    for (size_t rr = 0u; rr < lim_rr; ++rr) {
                        const float* grp = W + (base_r + rr) * cols + g * TmacBitSerialMatrix::kScaleGroup;
                        __m256 w[8];
                        __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps();
                        for (size_t j = 0u; j < 8u; ++j) {
                            w[j] = _mm256_loadu_ps(grp + j * 8u);
                            const __m256 a = _mm256_andnot_ps(v_sign, w[j]);
                            if ((j & 1u) == 0u) m0 = _mm256_max_ps(m0, a);
                            else                m1 = _mm256_max_ps(m1, a);
                        }
                        const __m256 amax = _mm256_max_ps(m0, m1);
                        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(amax), _mm256_extractf128_ps(amax, 1));
                        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
                        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
                        const float max_abs = _mm_cvtss_f32(m128);

                        const float sc = (max_abs > 1e-8f) ? (max_abs / max_odd_f) : 1e-8f;
                        const uint16_t s16 = float_to_f16(sc);
                        tile_s[rr] = s16;
                        const __m256 v_inv_s = _mm256_set1_ps(1.0f / std::max(1e-8f, f16_to_float(s16)));

                        __m256i u[8];
                        for (size_t j = 0u; j < 8u; ++j) {
                            const __m256 z = _mm256_min_ps(
                                _mm256_max_ps(_mm256_mul_ps(w[j], v_inv_s), v_neg_max_odd), v_max_odd_f);
                            const __m256 t = _mm256_mul_ps(_mm256_add_ps(z, v_max_odd_f), v_half);
                            const __m256i ui = _mm256_cvttps_epi32(_mm256_add_ps(t, v_half));
                            u[j] = _mm256_min_epi32(_mm256_max_epi32(ui, v_zero_i), v_max_odd_i);
                        }

                        // Pack 64 quantized uint8 codes into 2 YMM registers in exact order
                        const __m256i p01  = _mm256_permute4x64_epi64(_mm256_packus_epi32(u[0], u[1]), 0xD8);
                        const __m256i p23  = _mm256_permute4x64_epi64(_mm256_packus_epi32(u[2], u[3]), 0xD8);
                        const __m256i u_lo = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);

                        const __m256i p45  = _mm256_permute4x64_epi64(_mm256_packus_epi32(u[4], u[5]), 0xD8);
                        const __m256i p67  = _mm256_permute4x64_epi64(_mm256_packus_epi32(u[6], u[7]), 0xD8);
                        const __m256i u_hi = _mm256_permute4x64_epi64(_mm256_packus_epi16(p45, p67), 0xD8);

                        // Extract each bit-plane via movemask and mirror-encode all 16 quads via vpshufb
                        for (uint32_t b = 0u; b < bits; ++b) {
                            const int shift = 7 - static_cast<int>(b);
                            const uint32_t m_lo = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_slli_epi16(u_lo, shift)));
                            const uint32_t m_hi = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_slli_epi16(u_hi, shift)));
                            const uint64_t plane_bits = static_cast<uint64_t>(m_lo) | (static_cast<uint64_t>(m_hi) << 32u);

                            const __m128i raw8 = _mm_cvtsi64_si128(static_cast<long long>(plane_bits));
                            const __m128i lo_n = _mm_shuffle_epi8(v_enc_lut, _mm_and_si128(raw8, v_mask0f));
                            const __m128i hi_n = _mm_shuffle_epi8(v_enc_lut, _mm_and_si128(_mm_srli_epi16(raw8, 4), v_mask0f));
                            const uint64_t enc_u64 = static_cast<uint64_t>(
                                _mm_cvtsi128_si64(_mm_or_si128(lo_n, _mm_slli_epi16(hi_n, 4))));

                            uint8_t* plane_dst = tile_p + static_cast<size_t>(b) * (TmacBitSerialMatrix::kBytesPerGroup * TmacBitSerialMatrix::kRowTile) + rr;
                            plane_dst[0u * TmacBitSerialMatrix::kRowTile] = static_cast<uint8_t>((enc_u64 >>  0u) & 0xFFu);
                            plane_dst[1u * TmacBitSerialMatrix::kRowTile] = static_cast<uint8_t>((enc_u64 >>  8u) & 0xFFu);
                            plane_dst[2u * TmacBitSerialMatrix::kRowTile] = static_cast<uint8_t>((enc_u64 >> 16u) & 0xFFu);
                            plane_dst[3u * TmacBitSerialMatrix::kRowTile] = static_cast<uint8_t>((enc_u64 >> 24u) & 0xFFu);
                            plane_dst[4u * TmacBitSerialMatrix::kRowTile] = static_cast<uint8_t>((enc_u64 >> 32u) & 0xFFu);
                            plane_dst[5u * TmacBitSerialMatrix::kRowTile] = static_cast<uint8_t>((enc_u64 >> 40u) & 0xFFu);
                            plane_dst[6u * TmacBitSerialMatrix::kRowTile] = static_cast<uint8_t>((enc_u64 >> 48u) & 0xFFu);
                            plane_dst[7u * TmacBitSerialMatrix::kRowTile] = static_cast<uint8_t>((enc_u64 >> 56u) & 0xFFu);
                        }
                    }
                }
            }
#else
            for (size_t rt = rt_begin; rt < rt_end; ++rt) {
                for (size_t g = 0u; g < groups_per_row; ++g) {
                    uint8_t*  tile_p = out.tiled_planes.data() + (rt * groups_per_row + g) * plane_stride;
                    uint16_t* tile_s = out.tiled_scales_f16.data() + (rt * groups_per_row + g) * TmacBitSerialMatrix::kRowTile;

                    for (size_t rr = 0u; rr < TmacBitSerialMatrix::kRowTile; ++rr) {
                        const size_t r = rt * TmacBitSerialMatrix::kRowTile + rr;
                        if (r >= rows) break;

                        const float* grp = W + r * cols + g * TmacBitSerialMatrix::kScaleGroup;
                        float max_abs = 0.0f;
                        for (size_t k = 0u; k < TmacBitSerialMatrix::kScaleGroup; ++k) {
                            max_abs = std::max(max_abs, std::abs(grp[k]));
                        }
                        const float sc = (max_abs > 1e-8f) ? (max_abs / max_odd_f) : 1e-8f;
                        const uint16_t s16 = float_to_f16(sc);
                        tile_s[rr] = s16;
                        const float inv_s = 1.0f / std::max(1e-8f, f16_to_float(s16));

                        uint8_t u_codes[TmacBitSerialMatrix::kScaleGroup];
                        for (size_t k = 0u; k < TmacBitSerialMatrix::kScaleGroup; ++k) {
                            const float z = std::clamp(grp[k] * inv_s, -max_odd_f, max_odd_f);
                            const int u = std::clamp(static_cast<int>(std::lround((z + max_odd_f) * 0.5f)), 0, max_odd);
                            u_codes[k] = static_cast<uint8_t>(u);
                        }

                        for (uint32_t b = 0u; b < bits; ++b) {
                            uint8_t* plane_dst = tile_p + static_cast<size_t>(b) * (TmacBitSerialMatrix::kBytesPerGroup * TmacBitSerialMatrix::kRowTile);
                            for (size_t p = 0u; p < TmacBitSerialMatrix::kBytesPerGroup; ++p) {
                                auto encode_quad = [&](size_t base_k) -> uint8_t {
                                    const uint8_t b0 = static_cast<uint8_t>((u_codes[base_k + 0u] >> b) & 1u);
                                    const uint8_t b1 = static_cast<uint8_t>((u_codes[base_k + 1u] >> b) & 1u);
                                    const uint8_t b2 = static_cast<uint8_t>((u_codes[base_k + 2u] >> b) & 1u);
                                    const uint8_t b3 = static_cast<uint8_t>((u_codes[base_k + 3u] >> b) & 1u);
                                    const uint8_t sign = static_cast<uint8_t>(b0 ^ 1u);
                                    const uint8_t m1   = static_cast<uint8_t>(b1 ^ b0);
                                    const uint8_t m2   = static_cast<uint8_t>(b2 ^ b0);
                                    const uint8_t m3   = static_cast<uint8_t>(b3 ^ b0);
                                    return static_cast<uint8_t>(m1 | (m2 << 1u) | (m3 << 2u) | (sign << 3u));
                                };
                                const uint8_t lo = encode_quad(p * 8u);
                                const uint8_t hi = encode_quad(p * 8u + 4u);
                                plane_dst[p * TmacBitSerialMatrix::kRowTile + rr] = static_cast<uint8_t>(lo | (hi << 4u));
                            }
                        }
                    }
                }
            }
#endif
        };

        if (rows >= 64u) {
            CCXThreadPool::global().parallel_for(out.row_tiles, quantize_tiles);
        } else {
            quantize_tiles(0u, out.row_tiles, 0u);
        }
        return out;
    }

    static void dequantize(const TmacBitSerialMatrix& mat, float* out_W) noexcept {
        if (!out_W || mat.rows == 0u || mat.cols == 0u) return;
        const size_t plane_stride = static_cast<size_t>(mat.bits) * TmacBitSerialMatrix::kBytesPerGroup * TmacBitSerialMatrix::kRowTile;

        alignas(32) static constexpr float kMirrorSignF32[16][4] = {
            { 1.0f,  1.0f,  1.0f,  1.0f}, { 1.0f, -1.0f,  1.0f,  1.0f},
            { 1.0f,  1.0f, -1.0f,  1.0f}, { 1.0f, -1.0f, -1.0f,  1.0f},
            { 1.0f,  1.0f,  1.0f, -1.0f}, { 1.0f, -1.0f,  1.0f, -1.0f},
            { 1.0f,  1.0f, -1.0f, -1.0f}, { 1.0f, -1.0f, -1.0f, -1.0f},
            {-1.0f, -1.0f, -1.0f, -1.0f}, {-1.0f,  1.0f, -1.0f, -1.0f},
            {-1.0f, -1.0f,  1.0f, -1.0f}, {-1.0f,  1.0f,  1.0f, -1.0f},
            {-1.0f, -1.0f, -1.0f,  1.0f}, {-1.0f,  1.0f, -1.0f,  1.0f},
            {-1.0f, -1.0f,  1.0f,  1.0f}, {-1.0f,  1.0f,  1.0f,  1.0f}
        };

        auto dequantize_tiles = [&](size_t rt_begin, size_t rt_end, size_t) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
            for (size_t rt = rt_begin; rt < rt_end; ++rt) {
                const size_t base_r = rt * TmacBitSerialMatrix::kRowTile;
                const size_t lim_rr = std::min<size_t>(TmacBitSerialMatrix::kRowTile, mat.rows - base_r);

                for (size_t g = 0u; g < mat.groups_per_row; ++g) {
                    const uint8_t*  tile_p = mat.tiled_planes.data() + (rt * mat.groups_per_row + g) * plane_stride;
                    const uint16_t* tile_s = mat.tiled_scales_f16.data() + (rt * mat.groups_per_row + g) * TmacBitSerialMatrix::kRowTile;

                    for (size_t rr = 0u; rr < lim_rr; ++rr) {
                        const float sc = f16_to_float(tile_s[rr]);
                        float* dst_grp = out_W + (base_r + rr) * mat.cols + g * TmacBitSerialMatrix::kScaleGroup;

                        __m256 acc[8];
                        {
                            const __m256 v_pw0 = _mm256_set1_ps(sc);
                            const uint8_t* plane0 = tile_p + rr;
                            for (size_t p = 0u; p < TmacBitSerialMatrix::kBytesPerGroup; ++p) {
                                const uint8_t byte = plane0[p * TmacBitSerialMatrix::kRowTile];
                                const __m256 v_sgn = _mm256_insertf128_ps(
                                    _mm256_castps128_ps256(_mm_load_ps(kMirrorSignF32[byte & 0x0Fu])),
                                    _mm_load_ps(kMirrorSignF32[byte >> 4u]), 1);
                                acc[p] = _mm256_mul_ps(v_pw0, v_sgn);
                            }
                        }

                        for (uint32_t b = 1u; b < mat.bits; ++b) {
                            const __m256 v_pw = _mm256_set1_ps(sc * static_cast<float>(1u << b));
                            const uint8_t* plane_src = tile_p + static_cast<size_t>(b) * (TmacBitSerialMatrix::kBytesPerGroup * TmacBitSerialMatrix::kRowTile) + rr;
                            for (size_t p = 0u; p < TmacBitSerialMatrix::kBytesPerGroup; ++p) {
                                const uint8_t byte = plane_src[p * TmacBitSerialMatrix::kRowTile];
                                const __m256 v_sgn = _mm256_insertf128_ps(
                                    _mm256_castps128_ps256(_mm_load_ps(kMirrorSignF32[byte & 0x0Fu])),
                                    _mm_load_ps(kMirrorSignF32[byte >> 4u]), 1);
                                acc[p] = _mm256_fmadd_ps(v_pw, v_sgn, acc[p]);
                            }
                        }

                        for (size_t p = 0u; p < TmacBitSerialMatrix::kBytesPerGroup; ++p) {
                            _mm256_storeu_ps(dst_grp + p * 8u, acc[p]);
                        }
                    }
                }
            }
#else
            for (size_t rt = rt_begin; rt < rt_end; ++rt) {
                const size_t base_r = rt * TmacBitSerialMatrix::kRowTile;
                const size_t lim_rr = std::min<size_t>(TmacBitSerialMatrix::kRowTile, mat.rows - base_r);
                for (size_t rr = 0u; rr < lim_rr; ++rr) {
                    std::fill_n(out_W + (base_r + rr) * mat.cols, mat.cols, 0.0f);
                }
                for (size_t g = 0u; g < mat.groups_per_row; ++g) {
                    const uint8_t*  tile_p = mat.tiled_planes.data() + (rt * mat.groups_per_row + g) * plane_stride;
                    const uint16_t* tile_s = mat.tiled_scales_f16.data() + (rt * mat.groups_per_row + g) * TmacBitSerialMatrix::kRowTile;

                    for (size_t rr = 0u; rr < lim_rr; ++rr) {
                        const float sc = f16_to_float(tile_s[rr]);
                        float* dst_grp = out_W + (base_r + rr) * mat.cols + g * TmacBitSerialMatrix::kScaleGroup;

                        for (uint32_t b = 0u; b < mat.bits; ++b) {
                            const float pw = sc * static_cast<float>(1u << b);
                            const uint8_t* plane_src = tile_p + static_cast<size_t>(b) * (TmacBitSerialMatrix::kBytesPerGroup * TmacBitSerialMatrix::kRowTile);
                            for (size_t p = 0u; p < TmacBitSerialMatrix::kBytesPerGroup; ++p) {
                                const uint8_t byte = plane_src[p * TmacBitSerialMatrix::kRowTile + rr];
                                const float* slo = kMirrorSignF32[byte & 0x0Fu];
                                const float* shi = kMirrorSignF32[byte >> 4u];
                                for (size_t k = 0u; k < 4u; ++k) dst_grp[p * 8u + k]      += pw * slo[k];
                                for (size_t k = 0u; k < 4u; ++k) dst_grp[p * 8u + 4u + k] += pw * shi[k];
                            }
                        }
                    }
                }
            }
#endif
        };

        if (mat.rows >= 64u) {
            CCXThreadPool::global().parallel_for(mat.row_tiles, dequantize_tiles);
        } else {
            dequantize_tiles(0u, mat.row_tiles, 0u);
        }
    }

    // Build mirror-consolidated 4-weight activation LUT once per token (O(K))
    static void build_mirror_lut(const float* x, size_t cols, TmacMirrorLut& out) {
        out.cols       = cols;
        out.num_groups = cols / TmacBitSerialMatrix::kScaleGroup;
        out.lut_i8.resize(out.num_groups * 16u * 16u);
        out.group_act_scales.resize(out.num_groups);

        for (size_t g = 0u; g < out.num_groups; ++g) {
            const float* xg = x + g * TmacBitSerialMatrix::kScaleGroup;
            float max_quad = 1e-8f;
            for (size_t q = 0u; q < 16u; ++q) {
                const float m = std::abs(xg[4u * q + 0u]) + std::abs(xg[4u * q + 1u]) +
                                std::abs(xg[4u * q + 2u]) + std::abs(xg[4u * q + 3u]);
                if (m > max_quad) max_quad = m;
            }
            const float inv_scale = 127.0f / max_quad;
            out.group_act_scales[g] = max_quad / 127.0f;

            for (size_t q = 0u; q < 16u; ++q) {
                const float a0 = xg[4u * q + 0u] * inv_scale;
                const float a1 = xg[4u * q + 1u] * inv_scale;
                const float a2 = xg[4u * q + 2u] * inv_scale;
                const float a3 = xg[4u * q + 3u] * inv_scale;
                int8_t* dst = out.lut_i8.data() + (g * 16u + q) * 16u;

                // Mirror consolidation: compute only the 8 positive entries, negate for [8..15]
                for (uint32_t idx3 = 0u; idx3 < 8u; ++idx3) {
                    const float s1 = (idx3 & 1u) ? -a1 : a1;
                    const float s2 = (idx3 & 2u) ? -a2 : a2;
                    const float s3 = (idx3 & 4u) ? -a3 : a3;
                    const int iv = std::clamp(static_cast<int>(std::lrintf(a0 + s1 + s2 + s3)), -127, 127);
                    const int8_t pos_v = static_cast<int8_t>(iv);
                    dst[idx3]      = pos_v;
                    dst[idx3 + 8u] = static_cast<int8_t>(-pos_v);
                }
            }
        }
    }

    // Exact scalar reference (bit-exact / 0-ULP parity with gemv_avx2)
    static void gemv_scalar(
        const TmacBitSerialMatrix& mat,
        const TmacMirrorLut& lut,
        float* y,
        size_t tile_start = 0u,
        size_t tile_end   = 0u) noexcept
    {
        if (!y || mat.rows == 0u || mat.cols == 0u) return;
        if (tile_end == 0u || tile_end > mat.row_tiles) tile_end = mat.row_tiles;
        const size_t n_groups     = mat.groups_per_row;
        const size_t plane_stride = static_cast<size_t>(mat.bits) * TmacBitSerialMatrix::kBytesPerGroup * TmacBitSerialMatrix::kRowTile;

        for (size_t rt = tile_start; rt < tile_end; ++rt) {
            float acc[TmacBitSerialMatrix::kRowTile];
            std::fill_n(acc, TmacBitSerialMatrix::kRowTile, 0.0f);

            for (size_t gt = 0u; gt < n_groups; gt += TmacBitSerialMatrix::kGroupsPerColTile) {
                const size_t g_end = std::min(n_groups, gt + TmacBitSerialMatrix::kGroupsPerColTile);
                for (size_t g = gt; g < g_end; ++g) {
                    const uint8_t*  tile_p   = mat.tiled_planes.data() + (rt * n_groups + g) * plane_stride;
                    const uint16_t* tile_s   = mat.tiled_scales_f16.data() + (rt * n_groups + g) * TmacBitSerialMatrix::kRowTile;
                    const int8_t*   lut_base = lut.lut_i8.data() + g * 16u * 16u;
                    const float     a_s      = lut.group_act_scales[g];

                    for (uint32_t b = 0u; b < mat.bits; ++b) {
                        const uint8_t* plane_w = tile_p + static_cast<size_t>(b) * (TmacBitSerialMatrix::kBytesPerGroup * TmacBitSerialMatrix::kRowTile);
                        const float ab_scale   = a_s * static_cast<float>(1u << b);

                        for (size_t rr = 0u; rr < TmacBitSerialMatrix::kRowTile; ++rr) {
                            int32_t sum = 0;
                            for (size_t p = 0u; p < TmacBitSerialMatrix::kBytesPerGroup; ++p) {
                                const uint8_t wb = plane_w[p * TmacBitSerialMatrix::kRowTile + rr];
                                sum += static_cast<int32_t>(lut_base[(2u * p) * 16u + (wb & 0x0Fu)]);
                                sum += static_cast<int32_t>(lut_base[(2u * p + 1u) * 16u + (wb >> 4u)]);
                            }
                            const float sc = ab_scale * f16_to_float(tile_s[rr]);
                            acc[rr] = std::fmaf(static_cast<float>(sum), sc, acc[rr]);
                        }
                    }
                }
            }

            const size_t base_r = rt * TmacBitSerialMatrix::kRowTile;
            const size_t lim    = std::min<size_t>(TmacBitSerialMatrix::kRowTile, mat.rows - base_r);
            for (size_t rr = 0u; rr < lim; ++rr) {
                y[base_r + rr] = acc[rr];
            }
        }
    }

    // Hand-tuned AVX2 vpshufb 4-weight bit-serial LUT-GEMV with Zen+ 32 KB L1d tiling
    // (automatic #ifdef __AVX2__ fallback to gemv_scalar)
    static void gemv_avx2(
        const TmacBitSerialMatrix& mat,
        const TmacMirrorLut& lut,
        float* y,
        size_t tile_start = 0u,
        size_t tile_end   = 0u) noexcept
    {
#ifdef __AVX2__
        if (!y || mat.rows == 0u || mat.cols == 0u) return;
        if (tile_end == 0u || tile_end > mat.row_tiles) tile_end = mat.row_tiles;
        const size_t  n_groups     = mat.groups_per_row;
        const size_t  plane_stride = static_cast<size_t>(mat.bits) * TmacBitSerialMatrix::kBytesPerGroup * TmacBitSerialMatrix::kRowTile;
        const __m256i mask_lo      = _mm256_set1_epi8(0x0F);
        const __m256i v_one        = _mm256_set1_epi8(1);

        for (size_t rt = tile_start; rt < tile_end; ++rt) {
            __m256 f_acc0 = _mm256_setzero_ps();
            __m256 f_acc1 = _mm256_setzero_ps();
            __m256 f_acc2 = _mm256_setzero_ps();
            __m256 f_acc3 = _mm256_setzero_ps();

            // Zen+ 32 KB L1d-friendly column tiling (kGroupsPerColTile = 4 => 256 cols = ~3 KiB hot set)
            for (size_t gt = 0u; gt < n_groups; gt += TmacBitSerialMatrix::kGroupsPerColTile) {
                const size_t g_end = std::min(n_groups, gt + TmacBitSerialMatrix::kGroupsPerColTile);
                for (size_t g = gt; g < g_end; ++g) {
                    const uint8_t*  tile_p   = mat.tiled_planes.data() + (rt * n_groups + g) * plane_stride;
                    const uint16_t* s16_ptr  = mat.tiled_scales_f16.data() + (rt * n_groups + g) * TmacBitSerialMatrix::kRowTile;
                    const int8_t*   lut_base = lut.lut_i8.data() + g * 16u * 16u;

                    if (g + 1u < g_end) {
                        const char* np = reinterpret_cast<const char*>(
                            mat.tiled_planes.data() + (rt * n_groups + g + 1u) * plane_stride);
                        _mm_prefetch(np, _MM_HINT_T0);
                        _mm_prefetch(np + 64, _MM_HINT_T0);
                        _mm_prefetch(np + 256, _MM_HINT_T0);
                    }

                    const __m256 gs0 = unpack_f16x8_avx2(s16_ptr + 0u);
                    const __m256 gs1 = unpack_f16x8_avx2(s16_ptr + 8u);
                    const __m256 gs2 = unpack_f16x8_avx2(s16_ptr + 16u);
                    const __m256 gs3 = unpack_f16x8_avx2(s16_ptr + 24u);
                    const float  a_s = lut.group_act_scales[g];

                    for (uint32_t b = 0u; b < mat.bits; ++b) {
                        const uint8_t* plane_w = tile_p + static_cast<size_t>(b) * (TmacBitSerialMatrix::kBytesPerGroup * TmacBitSerialMatrix::kRowTile);
                        __m256i acc16_lo = _mm256_setzero_si256(); // lane0: rows 0..7,  lane1: rows 16..23
                        __m256i acc16_hi = _mm256_setzero_si256(); // lane0: rows 8..15, lane1: rows 24..31

                        for (size_t p = 0u; p < TmacBitSerialMatrix::kBytesPerGroup; ++p) {
                            const __m256i w_bytes = _mm256_load_si256(
                                reinterpret_cast<const __m256i*>(plane_w + p * TmacBitSerialMatrix::kRowTile));
                            const __m256i idx_lo  = _mm256_and_si256(w_bytes, mask_lo);
                            const __m256i idx_hi  = _mm256_and_si256(_mm256_srli_epi16(w_bytes, 4), mask_lo);
                            const __m256i lut_lo  = _mm256_broadcastsi128_si256(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_base + (2u * p) * 16u)));
                            const __m256i lut_hi  = _mm256_broadcastsi128_si256(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_base + (2u * p + 1u) * 16u)));
                            const __m256i res_lo  = _mm256_shuffle_epi8(lut_lo, idx_lo);
                            const __m256i res_hi  = _mm256_shuffle_epi8(lut_hi, idx_hi);
                            acc16_lo = _mm256_add_epi16(acc16_lo, _mm256_maddubs_epi16(v_one, _mm256_unpacklo_epi8(res_lo, res_hi)));
                            acc16_hi = _mm256_add_epi16(acc16_hi, _mm256_maddubs_epi16(v_one, _mm256_unpackhi_epi8(res_lo, res_hi)));
                        }

                        const __m256 v_ab = _mm256_set1_ps(a_s * static_cast<float>(1u << b));
                        const __m256 f0   = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_lo)));
                        const __m256 f1   = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_hi)));
                        const __m256 f2   = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_lo, 1)));
                        const __m256 f3   = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_hi, 1)));

                        f_acc0 = _mm256_fmadd_ps(f0, _mm256_mul_ps(v_ab, gs0), f_acc0);
                        f_acc1 = _mm256_fmadd_ps(f1, _mm256_mul_ps(v_ab, gs1), f_acc1);
                        f_acc2 = _mm256_fmadd_ps(f2, _mm256_mul_ps(v_ab, gs2), f_acc2);
                        f_acc3 = _mm256_fmadd_ps(f3, _mm256_mul_ps(v_ab, gs3), f_acc3);
                    }
                }
            }

            alignas(32) float out_buf[TmacBitSerialMatrix::kRowTile];
            _mm256_store_ps(out_buf + 0u,  f_acc0);
            _mm256_store_ps(out_buf + 8u,  f_acc1);
            _mm256_store_ps(out_buf + 16u, f_acc2);
            _mm256_store_ps(out_buf + 24u, f_acc3);

            const size_t base_r = rt * TmacBitSerialMatrix::kRowTile;
            const size_t lim    = std::min<size_t>(TmacBitSerialMatrix::kRowTile, mat.rows - base_r);
            for (size_t rr = 0u; rr < lim; ++rr) {
                y[base_r + rr] = out_buf[rr];
            }
        }
#else
        gemv_scalar(mat, lut, y, tile_start, tile_end);
#endif
    }
};

// Free-function exact scalar reference alias required by Wave 3 parity verification
inline void tmac_lut_gemv_scalar(
    const TmacBitSerialMatrix& mat,
    const TmacMirrorLut& lut,
    float* y,
    size_t tile_start = 0u,
    size_t tile_end   = 0u) noexcept
{
    TmacBitSerialLutGemv::gemv_scalar(mat, lut, y, tile_start, tile_end);
}

} // namespace spectral::kernels
