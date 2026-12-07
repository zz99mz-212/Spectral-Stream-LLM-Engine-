#pragma once
// Spectral-Stream-CPP v12.0 — Unified Multi-Tenant BQ-LoRA 1-Bit Serving Kernel (B-10 & B-15 Fix)
// Fixes:
//   - Unified onto SpectralLowRankAdapter & avx2_primitives.hpp (zero tmp[8] stack spills).
//   - Fixed inverted sign-mask bug: bit == 1 encodes +1.0f (>= 0), bit == 0 encodes -1.0f (< 0).
//   - Fixed rank % 8 != 0 tail padding corruption via exact rank_mask & zeroing tail lanes z[rank..31].

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "spectral_lora.hpp"

namespace spectral::finetune {

struct BqLora1BitAdapter {
    size_t rows = 0; // out_dim
    size_t cols = 0; // in_dim
    size_t rank = 16; // <= 32
    float alpha = 16.0f;
    float scale_A = 1.0f;
    float scale_B = 1.0f;

    // Bit-packed ±1 signs (bit==1 -> +1.0f, bit==0 -> -1.0f) for lanes 0..rank-1
    AlignedVec<uint32_t> A_col_bits; // [cols] (bits 0..rank-1)
    AlignedVec<uint32_t> B_row_bits; // [rows] (bits 0..rank-1)

    uint32_t rank_mask() const noexcept {
        if (rank == 0) return 0u;
        return (rank >= 32u) ? 0xFFFFFFFFu : ((1u << rank) - 1u);
    }

    size_t serialized_nbytes() const noexcept {
        return 24 + ((rows + cols) * rank + 7) / 8;
    }

    size_t fp16_lora_nbytes() const noexcept {
        return (rows + cols) * rank * sizeof(uint16_t);
    }

    static BqLora1BitAdapter from_spectral_adapter(const SpectralLowRankAdapter& src) {
        const size_t r_clamped = std::min<size_t>(src.rank, 32u);
        BqLora1BitAdapter ad;
        ad.rows = src.rows;
        ad.cols = src.cols;
        ad.rank = r_clamped;
        ad.alpha = src.alpha;
        ad.A_col_bits.assign(src.cols, 0u);
        ad.B_row_bits.assign(src.rows, 0u);

        double sum_a = 0.0, sum_b = 0.0;
        for (size_t k = 0; k < r_clamped; ++k) {
            for (size_t c = 0; c < src.cols; ++c) sum_a += std::abs(src.A[k * src.cols + c]);
        }
        for (size_t r = 0; r < src.rows; ++r) {
            for (size_t k = 0; k < r_clamped; ++k) sum_b += std::abs(src.B[r * src.rank + k]);
        }
        ad.scale_A = static_cast<float>(sum_a / static_cast<double>(std::max<size_t>(1, r_clamped * src.cols)));
        ad.scale_B = static_cast<float>(sum_b / static_cast<double>(std::max<size_t>(1, src.rows * r_clamped)));

        for (size_t c = 0; c < src.cols; ++c) {
            uint32_t bits = 0u;
            for (size_t k = 0; k < r_clamped; ++k) {
                if (src.A[k * src.cols + c] >= 0.0f) bits |= (1u << k);
            }
            ad.A_col_bits[c] = bits;
        }
        for (size_t r = 0; r < src.rows; ++r) {
            uint32_t bits = 0u;
            for (size_t k = 0; k < r_clamped; ++k) {
                if (src.B[r * src.rank + k] >= 0.0f) bits |= (1u << k);
            }
            ad.B_row_bits[r] = bits;
        }
        return ad;
    }
};

using SpectralLowRank1BitAdapter = BqLora1BitAdapter;

inline BqLora1BitAdapter quantize_bq_lora_1bit(
    const float* A_fp32, // [rank x cols]
    const float* B_fp32, // [rows x rank]
    size_t rows,
    size_t cols,
    size_t rank,
    float alpha = 16.0f
) {
    rank = std::min<size_t>(rank, 32);
    BqLora1BitAdapter ad;
    ad.rows = rows; ad.cols = cols; ad.rank = rank; ad.alpha = alpha;
    ad.A_col_bits.assign(cols, 0u);
    ad.B_row_bits.assign(rows, 0u);

    double sum_a = 0.0, sum_b = 0.0;
    for (size_t i = 0; i < rank * cols; ++i) sum_a += std::abs(A_fp32[i]);
    for (size_t i = 0; i < rows * rank; ++i) sum_b += std::abs(B_fp32[i]);
    ad.scale_A = static_cast<float>(sum_a / static_cast<double>(std::max<size_t>(1, rank * cols)));
    ad.scale_B = static_cast<float>(sum_b / static_cast<double>(std::max<size_t>(1, rows * rank)));

    // B-10 Fix: bit == 1 encodes +1.0f (>= 0.0f), bit == 0 encodes -1.0f (< 0.0f)
    for (size_t c = 0; c < cols; ++c) {
        uint32_t bits = 0u;
        for (size_t k = 0; k < rank; ++k) {
            if (A_fp32[k * cols + c] >= 0.0f) bits |= (1u << k);
        }
        ad.A_col_bits[c] = bits;
    }
    for (size_t r = 0; r < rows; ++r) {
        uint32_t bits = 0u;
        for (size_t k = 0; k < rank; ++k) {
            if (B_fp32[r * rank + k] >= 0.0f) bits |= (1u << k);
        }
        ad.B_row_bits[r] = bits;
    }
    return ad;
}

// Scalar reference for B-10 parity testing across odd ranks {1, 3, 7, 8, 13, 16, 31}
inline void bq_lora_sgmv_add_ref(
    const BqLora1BitAdapter& ad,
    const float* x,
    float* y_inout
) noexcept {
    if (ad.rank == 0 || ad.rows == 0 || ad.cols == 0) return;
    std::array<float, 32> z{};
    for (size_t c = 0; c < ad.cols; ++c) {
        const uint32_t ab = ad.A_col_bits[c];
        const float xc = x[c];
        for (size_t k = 0; k < ad.rank; ++k) {
            const float sgn = ((ab >> k) & 1u) ? 1.0f : -1.0f;
            z[k] += sgn * xc;
        }
    }
    const float coeff = (ad.alpha / static_cast<float>(ad.rank)) * ad.scale_A * ad.scale_B;
    for (size_t k = 0; k < ad.rank; ++k) z[k] *= coeff;

    for (size_t r = 0; r < ad.rows; ++r) {
        const uint32_t bb = ad.B_row_bits[r];
        float acc = 0.0f;
        for (size_t k = 0; k < ad.rank; ++k) {
            const float sgn = ((bb >> k) & 1u) ? 1.0f : -1.0f;
            acc += sgn * z[k];
        }
        y_inout[r] += acc;
    }
}

// Branchless AVX2 BQ-SGMV forward pass: y[r] += (alpha/r) * sB * sA * (B_±1 * (A_±1 * x))[r]
// Zero tmp[8] spills, exact tail masking for rank % 8 != 0!
inline void bq_lora_sgmv_add_avx2(
    const BqLora1BitAdapter& ad,
    const float* x,
    float* y_inout
) noexcept {
    if (ad.rank == 0 || ad.rows == 0 || ad.cols == 0) return;
    alignas(32) float z[32] = {};
    const size_t n_grp = (ad.rank + 7u) / 8u;
    const uint32_t rmask = ad.rank_mask();

    for (size_t c = 0; c < ad.cols; ++c) {
        const __m256 vxc = _mm256_set1_ps(x[c]);
        const uint32_t ab = ad.A_col_bits[c] & rmask;
        for (size_t g = 0; g < n_grp; ++g) {
            const __m256 m = kernels::bitmask8_to_sign_xor(static_cast<uint8_t>((ab >> (g * 8u)) & 0xFFu));
            const __m256 cur = _mm256_load_ps(z + g * 8u);
            _mm256_store_ps(z + g * 8u, _mm256_add_ps(cur, _mm256_xor_ps(vxc, m)));
        }
    }

    const float coeff = (ad.alpha / static_cast<float>(ad.rank)) * ad.scale_A * ad.scale_B;
    for (size_t k = 0; k < ad.rank; ++k) z[k] *= coeff;
    // Mask unused rank % 8 tail lanes strictly to +0.0f
    for (size_t k = ad.rank; k < n_grp * 8u; ++k) z[k] = 0.0f;

    for (size_t r = 0; r < ad.rows; ++r) {
        const uint32_t bb = ad.B_row_bits[r] & rmask;
        __m256 acc = _mm256_setzero_ps();
        for (size_t g = 0; g < n_grp; ++g) {
            const __m256 m  = kernels::bitmask8_to_sign_xor(static_cast<uint8_t>((bb >> (g * 8u)) & 0xFFu));
            const __m256 vz = _mm256_load_ps(z + g * 8u);
            acc = _mm256_add_ps(acc, _mm256_xor_ps(vz, m));
        }
        y_inout[r] += kernels::hsum256_ps(acc);
    }
}

} // namespace spectral::finetune
