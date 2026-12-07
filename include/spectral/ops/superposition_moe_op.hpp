#pragma once
// Spectral-Stream-CPP — SuperpositionMoeOp ("SUP1")
// Full-Rank Operator Superposition + Diagonal Gauge Phases for MoE Expert Pools:
//   W_e ≈ diag(u_e) * (sum_{j=0..K-1} alpha_{e,j} * B_j) * diag(v_e)
//
// Basis matrices B_0..B_{K-1} [M x N] are stored in 2-bit block-32 Lloyd-Max symmetric
// quantization with 1 FP16 scale per 32 weights (10 bytes / 32 weights = 2.50 bpw;
// 2.00 bpw code payload). Per-expert parameters store compact diagonal input/output
// gauge scales v_e [N], u_e [M] (FP16 or 4-bit block-32) and K FP16 mixing weights
// alpha_{e,j}. Wire format "SUP1" is CRC32C-verified via spectral::kernels::crc32c_castagnoli.

#include "spectral/kernels/canonical_ops.hpp"
#include "spectral/kernels/avx2_primitives.hpp"
#include "spectral/kernels/ccx_threadpool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <vector>

namespace spectral::ops {

// Canonical 2-bit symmetric Gaussian Lloyd-Max centroids (unit variance)
inline constexpr std::array<float, 4> kSuperpositionLloydMax2b = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};
inline constexpr float kSuperpositionLloydMax2bThresh = 0.9815988f;

// Canonical 4-bit symmetric uniform-clipped levels in [-7, +7] / 7 for optional 4-bit gauges
inline constexpr float kSuperpositionGauge4bInvMax = 1.0f / 7.0f;

struct SuperpositionWireHeader {
    char     magic[4]         = {'S', 'U', 'P', '1'};
    uint16_t version          = 1u;
    uint16_t flags            = 0u; // bit 0: 4-bit block-32 gauges (0 => FP16 gauges)
    uint32_t num_experts      = 0u;
    uint32_t out_dim          = 0u;
    uint32_t in_dim           = 0u;
    uint16_t num_bases        = 0u;
    uint16_t block_size       = 32u;
    uint64_t total_wire_bytes = 0u;
};

inline constexpr size_t kSuperpositionHeaderBytes = 32u;
inline constexpr uint16_t kSup1FlagGauge4Bit = 1u << 0u;

struct SuperpositionFitConfig {
    uint8_t  als_iters  = 2u;   // Refinement passes after Pass 1 template build (1 => 2 total passes, 2 => 3 passes)
    uint8_t  gauge_bits = 16u;  // 16 (FP16) or 4 (4-bit block-32)
    float    ridge      = 1e-4f;
    float    als_step   = 0.85f;
    uint64_t seed       = 0x535550314D4F4501ULL;
};

struct SuperpositionBlock32Q2 {
    uint16_t scale_fp16 = 0u;
    uint8_t  codes[8]   = {};
};
static_assert(sizeof(SuperpositionBlock32Q2) == 10u, "Block-32 2-bit layout must be 10 bytes");

struct SuperpositionBlock32Q4 {
    uint16_t scale_fp16 = 0u;
    uint8_t  codes[16]  = {};
};
static_assert(sizeof(SuperpositionBlock32Q4) == 18u, "Block-32 4-bit layout must be 18 bytes");

struct SuperpositionBasisQ2 {
    uint32_t out_dim        = 0u;
    uint32_t in_dim         = 0u;
    uint32_t blocks_per_row = 0u;
    std::vector<SuperpositionBlock32Q2> blocks; // [out_dim * blocks_per_row]

    void allocate(uint32_t M, uint32_t N) {
        out_dim = M;
        in_dim = N;
        blocks_per_row = (N + 31u) / 32u;
        blocks.assign(static_cast<size_t>(M) * blocks_per_row, SuperpositionBlock32Q2{});
    }

    size_t wire_bytes() const noexcept {
        return blocks.size() * sizeof(SuperpositionBlock32Q2);
    }

    static SuperpositionBlock32Q2 quantize_block32(const float* src, uint32_t count) noexcept {
        SuperpositionBlock32Q2 blk{};
#if defined(__AVX2__) && defined(__FMA__)
        if (count == 32u) {
            const __m256 v_zero = _mm256_setzero_ps();
            auto load_finite = [&](const float* p) noexcept -> __m256 {
                const __m256 v = _mm256_loadu_ps(p);
                // (v - v) == 0.0f iff v is finite (filters both NaN and +/-Inf)
                const __m256 fin = _mm256_cmp_ps(_mm256_sub_ps(v, v), v_zero, _CMP_EQ_OQ);
                return _mm256_and_ps(v, fin);
            };
            const __m256 v0 = load_finite(src +  0u);
            const __m256 v1 = load_finite(src +  8u);
            const __m256 v2 = load_finite(src + 16u);
            const __m256 v3 = load_finite(src + 24u);

            const __m256 sq01 = _mm256_fmadd_ps(v0, v0, _mm256_mul_ps(v1, v1));
            const __m256 sq23 = _mm256_fmadd_ps(v2, v2, _mm256_mul_ps(v3, v3));
            const float sum_sq = spectral::kernels::hsum256_ps(_mm256_add_ps(sq01, sq23));
            const float rms = std::sqrt(sum_sq * (1.0f / 32.0f));
            if (rms < 1e-12f || !std::isfinite(rms)) {
                blk.scale_fp16 = 0u;
                return blk;
            }

            const float thr = kSuperpositionLloydMax2bThresh * rms;
            const __m256 v_thr  = _mm256_set1_ps(thr);
            const __m256 v_nthr = _mm256_set1_ps(-thr);
            const __m256 v_lut  = _mm256_setr_ps(
                kSuperpositionLloydMax2b[0],
                kSuperpositionLloydMax2b[1],
                kSuperpositionLloydMax2b[2],
                kSuperpositionLloydMax2b[3],
                0.0f, 0.0f, 0.0f, 0.0f);
            const __m256i v_shift = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
            const __m256i v_izero = _mm256_setzero_si256();

            __m256 v_num = _mm256_setzero_ps();
            __m256 v_den = _mm256_setzero_ps();

            auto quant8 = [&](__m256 v) noexcept -> uint16_t {
                const __m256i ge_nthr = _mm256_castps_si256(_mm256_cmp_ps(v, v_nthr, _CMP_GE_OQ));
                const __m256i ge_zero = _mm256_castps_si256(_mm256_cmp_ps(v, v_zero, _CMP_GE_OQ));
                const __m256i ge_thr  = _mm256_castps_si256(_mm256_cmp_ps(v, v_thr,  _CMP_GE_OQ));
                const __m256i neg_code = _mm256_add_epi32(_mm256_add_epi32(ge_nthr, ge_zero), ge_thr);
                const __m256i code = _mm256_sub_epi32(v_izero, neg_code);
                const __m256 c = _mm256_permutevar8x32_ps(v_lut, code);
                v_num = _mm256_fmadd_ps(v, c, v_num);
                v_den = _mm256_fmadd_ps(c, c, v_den);
                const __m256i shifted = _mm256_sllv_epi32(code, v_shift);
                return static_cast<uint16_t>(spectral::kernels::hsum_epi32(shifted));
            };

            const uint16_t p0 = quant8(v0);
            const uint16_t p1 = quant8(v1);
            const uint16_t p2 = quant8(v2);
            const uint16_t p3 = quant8(v3);

            std::memcpy(blk.codes + 0u, &p0, 2u);
            std::memcpy(blk.codes + 2u, &p1, 2u);
            std::memcpy(blk.codes + 4u, &p2, 2u);
            std::memcpy(blk.codes + 6u, &p3, 2u);

            const float num = spectral::kernels::hsum256_ps(v_num);
            const float den = spectral::kernels::hsum256_ps(v_den);
            const float opt_scale = (den > 1e-12f) ? (num / den) : rms;
            blk.scale_fp16 = spectral::simd::float_to_f16(opt_scale);
            return blk;
        }
#endif
        alignas(32) float vals[32] = {};
        double sum_sq = 0.0;
        for (uint32_t i = 0u; i < count; ++i) {
            const float w = std::isfinite(src[i]) ? src[i] : 0.0f;
            vals[i] = w;
            sum_sq += static_cast<double>(w) * static_cast<double>(w);
        }
        const float rms = static_cast<float>(std::sqrt(sum_sq / 32.0));
        if (rms < 1e-12f || !std::isfinite(rms)) {
            blk.scale_fp16 = 0u;
            return blk;
        }
        const float thr = kSuperpositionLloydMax2bThresh * rms;
        uint8_t q[32] = {};
        double num = 0.0;
        double den = 0.0;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const float w = vals[i];
            uint8_t code = 0u;
            if (w < -thr) {
                code = 0u;
            } else if (w < 0.0f) {
                code = 1u;
            } else if (w < thr) {
                code = 2u;
            } else {
                code = 3u;
            }
            q[i] = code;
            const double c = static_cast<double>(kSuperpositionLloydMax2b[code]);
            num += static_cast<double>(w) * c;
            den += c * c;
        }
        const float opt_scale = (den > 1e-12) ? static_cast<float>(num / den) : rms;
        blk.scale_fp16 = spectral::simd::float_to_f16(opt_scale);
        for (uint32_t b = 0u; b < 8u; ++b) {
            const uint32_t base = b * 4u;
            blk.codes[b] = static_cast<uint8_t>(
                (q[base + 0u] & 0x3u) |
                ((q[base + 1u] & 0x3u) << 2u) |
                ((q[base + 2u] & 0x3u) << 4u) |
                ((q[base + 3u] & 0x3u) << 6u));
        }
        return blk;
    }

    void quantize_from_f32(const float* mat, uint32_t M, uint32_t N) {
        allocate(M, N);
        const uint32_t full_blocks = N / 32u;
        auto quant_rows = [&](size_t m_lo, size_t m_hi) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
            const __m256 v_zero = _mm256_setzero_ps();
            const __m256 v_lut  = _mm256_setr_ps(
                kSuperpositionLloydMax2b[0],
                kSuperpositionLloydMax2b[1],
                kSuperpositionLloydMax2b[2],
                kSuperpositionLloydMax2b[3],
                0.0f, 0.0f, 0.0f, 0.0f);
            const __m256i v_shift = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
            const __m256i v_izero = _mm256_setzero_si256();
            auto load_finite = [&](const float* p) noexcept -> __m256 {
                const __m256 v = _mm256_loadu_ps(p);
                const __m256 fin = _mm256_cmp_ps(_mm256_sub_ps(v, v), v_zero, _CMP_EQ_OQ);
                return _mm256_and_ps(v, fin);
            };
            for (size_t m = m_lo; m < m_hi; ++m) {
                const float* row = mat + m * static_cast<size_t>(N);
                SuperpositionBlock32Q2* dst = blocks.data() + m * static_cast<size_t>(blocks_per_row);
                for (uint32_t b = 0u; b < full_blocks; ++b) {
                    const float* src = row + static_cast<size_t>(b) * 32u;
                    const __m256 v0 = load_finite(src +  0u);
                    const __m256 v1 = load_finite(src +  8u);
                    const __m256 v2 = load_finite(src + 16u);
                    const __m256 v3 = load_finite(src + 24u);

                    const __m256 sq01 = _mm256_fmadd_ps(v0, v0, _mm256_mul_ps(v1, v1));
                    const __m256 sq23 = _mm256_fmadd_ps(v2, v2, _mm256_mul_ps(v3, v3));
                    const float sum_sq = spectral::kernels::hsum256_ps(_mm256_add_ps(sq01, sq23));
                    const float rms = std::sqrt(sum_sq * (1.0f / 32.0f));
                    if (rms < 1e-12f || !std::isfinite(rms)) {
                        dst[b] = SuperpositionBlock32Q2{};
                        continue;
                    }

                    const float thr = kSuperpositionLloydMax2bThresh * rms;
                    const __m256 v_thr  = _mm256_set1_ps(thr);
                    const __m256 v_nthr = _mm256_set1_ps(-thr);
                    __m256 v_num = _mm256_setzero_ps();
                    __m256 v_den = _mm256_setzero_ps();

                    auto quant8 = [&](__m256 v) noexcept -> uint16_t {
                        const __m256i ge_nthr = _mm256_castps_si256(_mm256_cmp_ps(v, v_nthr, _CMP_GE_OQ));
                        const __m256i ge_zero = _mm256_castps_si256(_mm256_cmp_ps(v, v_zero, _CMP_GE_OQ));
                        const __m256i ge_thr  = _mm256_castps_si256(_mm256_cmp_ps(v, v_thr,  _CMP_GE_OQ));
                        const __m256i neg_code = _mm256_add_epi32(_mm256_add_epi32(ge_nthr, ge_zero), ge_thr);
                        const __m256i code = _mm256_sub_epi32(v_izero, neg_code);
                        const __m256 c = _mm256_permutevar8x32_ps(v_lut, code);
                        v_num = _mm256_fmadd_ps(v, c, v_num);
                        v_den = _mm256_fmadd_ps(c, c, v_den);
                        const __m256i shifted = _mm256_sllv_epi32(code, v_shift);
                        return static_cast<uint16_t>(spectral::kernels::hsum_epi32(shifted));
                    };

                    const uint16_t p0 = quant8(v0);
                    const uint16_t p1 = quant8(v1);
                    const uint16_t p2 = quant8(v2);
                    const uint16_t p3 = quant8(v3);

                    std::memcpy(dst[b].codes + 0u, &p0, 2u);
                    std::memcpy(dst[b].codes + 2u, &p1, 2u);
                    std::memcpy(dst[b].codes + 4u, &p2, 2u);
                    std::memcpy(dst[b].codes + 6u, &p3, 2u);

                    const float num = spectral::kernels::hsum256_ps(v_num);
                    const float den = spectral::kernels::hsum256_ps(v_den);
                    const float opt_scale = (den > 1e-12f) ? (num / den) : rms;
                    dst[b].scale_fp16 = spectral::simd::float_to_f16(opt_scale);
                }
                if (full_blocks < blocks_per_row) {
                    const uint32_t col = full_blocks * 32u;
                    dst[full_blocks] = quantize_block32(row + col, N - col);
                }
            }
#else
            (void)full_blocks;
            for (size_t m = m_lo; m < m_hi; ++m) {
                const float* row = mat + m * static_cast<size_t>(N);
                SuperpositionBlock32Q2* dst = blocks.data() + m * static_cast<size_t>(blocks_per_row);
                for (uint32_t b = 0u; b < blocks_per_row; ++b) {
                    const uint32_t col = b * 32u;
                    const uint32_t cnt = std::min<uint32_t>(32u, N - col);
                    dst[b] = quantize_block32(row + col, cnt);
                }
            }
#endif
        };
        const size_t MN = static_cast<size_t>(M) * static_cast<size_t>(N);
        if (MN >= 32768u && M >= 8u) {
            spectral::kernels::CCXThreadPool::global().parallel_for_zero_alloc(
                0u, M, MN * sizeof(float), quant_rows);
        } else {
            quant_rows(0u, M);
        }
    }

    void dequantize_row(uint32_t m, float* dst) const noexcept {
        const SuperpositionBlock32Q2* row_blks = blocks.data() + static_cast<size_t>(m) * blocks_per_row;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 v_lut = _mm256_setr_ps(
            kSuperpositionLloydMax2b[0],
            kSuperpositionLloydMax2b[1],
            kSuperpositionLloydMax2b[2],
            kSuperpositionLloydMax2b[3],
            0.0f, 0.0f, 0.0f, 0.0f);
        const __m256i v_shift = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i v_mask  = _mm256_set1_epi32(3);

        const uint32_t full_blocks = in_dim / 32u;
        for (uint32_t b = 0u; b < full_blocks; ++b) {
            const float sc = spectral::simd::f16_to_float(row_blks[b].scale_fp16);
            const __m256 v_sc_lut = _mm256_mul_ps(_mm256_set1_ps(sc), v_lut);
            uint64_t code64 = 0u;
            std::memcpy(&code64, row_blks[b].codes, 8u);

            const __m256i idx0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(static_cast<uint32_t>(code64))),       v_shift), v_mask);
            const __m256i idx1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(static_cast<uint32_t>(code64 >> 16))), v_shift), v_mask);
            const __m256i idx2 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(static_cast<uint32_t>(code64 >> 32))), v_shift), v_mask);
            const __m256i idx3 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(static_cast<uint32_t>(code64 >> 48))), v_shift), v_mask);

            float* db = dst + static_cast<size_t>(b) * 32u;
            _mm256_storeu_ps(db +  0u, _mm256_permutevar8x32_ps(v_sc_lut, idx0));
            _mm256_storeu_ps(db +  8u, _mm256_permutevar8x32_ps(v_sc_lut, idx1));
            _mm256_storeu_ps(db + 16u, _mm256_permutevar8x32_ps(v_sc_lut, idx2));
            _mm256_storeu_ps(db + 24u, _mm256_permutevar8x32_ps(v_sc_lut, idx3));
        }
        if (full_blocks < blocks_per_row) {
            const uint32_t b = full_blocks;
            const float sc = spectral::simd::f16_to_float(row_blks[b].scale_fp16);
            const uint32_t col_base = b * 32u;
            const uint32_t cnt = in_dim - col_base;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint8_t byte = row_blks[b].codes[i >> 2u];
                const uint8_t code = static_cast<uint8_t>((byte >> ((i & 3u) * 2u)) & 0x3u);
                dst[col_base + i] = sc * kSuperpositionLloydMax2b[code];
            }
        }
#else
        for (uint32_t b = 0u; b < blocks_per_row; ++b) {
            const float sc = spectral::simd::f16_to_float(row_blks[b].scale_fp16);
            const uint32_t col_base = b * 32u;
            const uint32_t cnt = std::min<uint32_t>(32u, in_dim - col_base);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint8_t byte = row_blks[b].codes[i >> 2u];
                const uint8_t code = static_cast<uint8_t>((byte >> ((i & 3u) * 2u)) & 0x3u);
                dst[col_base + i] = sc * kSuperpositionLloydMax2b[code];
            }
        }
#endif
    }

    float dot_row_scalar(uint32_t m, const float* x) const noexcept {
        const SuperpositionBlock32Q2* row_blks = blocks.data() + static_cast<size_t>(m) * blocks_per_row;
        double total = 0.0;
        for (uint32_t b = 0u; b < blocks_per_row; ++b) {
            const float sc = spectral::simd::f16_to_float(row_blks[b].scale_fp16);
            if (sc == 0.0f) continue;
            const uint32_t col_base = b * 32u;
            const uint32_t cnt = std::min<uint32_t>(32u, in_dim - col_base);
            float blk_sum = 0.0f;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint8_t byte = row_blks[b].codes[i >> 2u];
                const uint8_t code = static_cast<uint8_t>((byte >> ((i & 3u) * 2u)) & 0x3u);
                blk_sum += kSuperpositionLloydMax2b[code] * x[col_base + i];
            }
            total += static_cast<double>(sc * blk_sum);
        }
        return static_cast<float>(total);
    }

    float dot_row_avx2(uint32_t m, const float* __restrict x) const noexcept {
#if defined(__AVX2__) && defined(__FMA__)
        const SuperpositionBlock32Q2* row_blks = blocks.data() + static_cast<size_t>(m) * blocks_per_row;
        const __m256 v_lut = _mm256_setr_ps(
            kSuperpositionLloydMax2b[0],
            kSuperpositionLloydMax2b[1],
            kSuperpositionLloydMax2b[2],
            kSuperpositionLloydMax2b[3],
            0.0f, 0.0f, 0.0f, 0.0f);
        const __m256i v_shift = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i v_mask  = _mm256_set1_epi32(3);

        __m256 acc = _mm256_setzero_ps();

        const uint32_t full_blocks = in_dim / 32u;
        for (uint32_t b = 0u; b < full_blocks; ++b) {
            const float sc = spectral::simd::f16_to_float(row_blks[b].scale_fp16);
            uint64_t code64 = 0u;
            std::memcpy(&code64, row_blks[b].codes, 8u);

            const __m256i idx0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(code64)),       v_shift), v_mask);
            const __m256i idx1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(code64 >> 16)), v_shift), v_mask);
            const __m256i idx2 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(code64 >> 32)), v_shift), v_mask);
            const __m256i idx3 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(code64 >> 48)), v_shift), v_mask);

            const float* xb = x + static_cast<size_t>(b) * 32u;
            __m256 bsum = _mm256_mul_ps(_mm256_permutevar8x32_ps(v_lut, idx0), _mm256_loadu_ps(xb +  0u));
            bsum = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, idx1), _mm256_loadu_ps(xb +  8u), bsum);
            bsum = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, idx2), _mm256_loadu_ps(xb + 16u), bsum);
            bsum = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, idx3), _mm256_loadu_ps(xb + 24u), bsum);

            acc = _mm256_fmadd_ps(_mm256_set1_ps(sc), bsum, acc);
        }

        float total = spectral::kernels::hsum256_ps(acc);

        // Scalar tail for N % 32 != 0
        if (full_blocks < blocks_per_row) {
            const uint32_t b = full_blocks;
            const float sc = spectral::simd::f16_to_float(row_blks[b].scale_fp16);
            if (sc != 0.0f) {
                const uint32_t col_base = b * 32u;
                const uint32_t cnt = in_dim - col_base;
                float tail_sum = 0.0f;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint8_t byte = row_blks[b].codes[i >> 2u];
                    const uint8_t code = static_cast<uint8_t>((byte >> ((i & 3u) * 2u)) & 0x3u);
                    tail_sum += kSuperpositionLloydMax2b[code] * x[col_base + i];
                }
                total += sc * tail_sum;
            }
        }
        return total;
#else
        return dot_row_scalar(m, x);
#endif
    }
};

struct SuperpositionExpertParams {
    std::vector<uint16_t>               alpha_fp16; // [K]
    std::vector<uint16_t>               u_fp16;     // [M] when gauge_bits == 16
    std::vector<uint16_t>               v_fp16;     // [N] when gauge_bits == 16
    std::vector<SuperpositionBlock32Q4> u_q4;       // [(M+31)/32] when gauge_bits == 4
    std::vector<SuperpositionBlock32Q4> v_q4;       // [(N+31)/32] when gauge_bits == 4
};

class SuperpositionMoeOp {
public:
    using ExpertLoaderFn = std::function<bool(uint32_t e, float* out_mn)>;

    SuperpositionWireHeader                header{};
    std::vector<SuperpositionBasisQ2>      bases;   // [K]
    std::vector<SuperpositionExpertParams> experts; // [E]

    bool is_gauge_4bit() const noexcept {
        return (header.flags & kSup1FlagGauge4Bit) != 0u;
    }

    size_t expected_wire_bytes() const noexcept {
        if (header.num_experts == 0u || header.out_dim == 0u ||
            header.in_dim == 0u || header.num_bases == 0u) {
            return 0u;
        }
        const uint64_t bpr = (static_cast<uint64_t>(header.in_dim) + 31u) / 32u;
        const uint64_t basis_bytes = static_cast<uint64_t>(header.num_bases) *
                                     static_cast<uint64_t>(header.out_dim) * bpr *
                                     sizeof(SuperpositionBlock32Q2);
        const uint64_t alpha_bytes = static_cast<uint64_t>(header.num_bases) * sizeof(uint16_t);
        uint64_t gauge_bytes = 0u;
        if (is_gauge_4bit()) {
            const uint64_t ub = (static_cast<uint64_t>(header.out_dim) + 31u) / 32u;
            const uint64_t vb = (static_cast<uint64_t>(header.in_dim) + 31u) / 32u;
            gauge_bytes = (ub + vb) * sizeof(SuperpositionBlock32Q4);
        } else {
            gauge_bytes = (static_cast<uint64_t>(header.out_dim) +
                           static_cast<uint64_t>(header.in_dim)) * sizeof(uint16_t);
        }
        const uint64_t exp_bytes = static_cast<uint64_t>(header.num_experts) * (alpha_bytes + gauge_bytes);
        return static_cast<size_t>(kSuperpositionHeaderBytes + basis_bytes + exp_bytes + 4u);
    }

    // ------------------------------------------------------------------------
    // Streaming 2-pass fitter (AVX2+FMA vectorized + CCXThreadPool parallelized):
    //   Pass 1: Strided fingerprint clustering + router-weighted template means B_0..B_{K-1}
    //           followed by Gram-Schmidt orthogonalization across the K basis templates.
    //   Pass 2 (+ optional extra ALS pass): Alternating least squares solving per-expert
    //           (alpha_{e,j}, u_e, v_e) and damped Gauss-Newton residual update of B_j,
    //           followed by 2-bit block-32 Lloyd-Max quantization of B_0..B_{K-1}.
    // Peak RAM strictly bounded to O(K * M * N) floats.
    // ------------------------------------------------------------------------
    static SuperpositionMoeOp fit_streaming(
        uint32_t E,
        uint32_t M,
        uint32_t N,
        uint16_t K,
        const ExpertLoaderFn& load_expert,
        const float* X_calib = nullptr,
        uint32_t T_calib = 0u,
        const float* opt_pi = nullptr,
        const SuperpositionFitConfig& cfg = {})
    {
        SuperpositionMoeOp op;
        if (E == 0u || M == 0u || N == 0u || K < 2u || K > 8u || !load_expert) {
            return op;
        }
        const uint16_t K_eff = static_cast<uint16_t>(std::min<uint32_t>(K, E));
        const bool use_q4_gauge = (cfg.gauge_bits == 4u);

        op.header.magic[0] = 'S';
        op.header.magic[1] = 'U';
        op.header.magic[2] = 'P';
        op.header.magic[3] = '1';
        op.header.version = 1u;
        op.header.flags = use_q4_gauge ? kSup1FlagGauge4Bit : 0u;
        op.header.num_experts = E;
        op.header.out_dim = M;
        op.header.in_dim = N;
        op.header.num_bases = K_eff;
        op.header.block_size = 32u;

        const size_t MN = static_cast<size_t>(M) * static_cast<size_t>(N);
        auto& pool = spectral::kernels::CCXThreadPool::global();
        const size_t max_threads = std::max<size_t>(1u, pool.num_threads());
        const bool use_mt = (MN >= 32768u && M >= 8u && max_threads > 1u);
        const size_t ws_bytes = MN * sizeof(float) * static_cast<size_t>(K_eff + 1u);

        // Diagonal calibration activation energy h_diag[N] (mean = 1.0)
        std::vector<float> h_diag(N, 1.0f);
        if (X_calib != nullptr && T_calib > 0u) {
            std::vector<float> acc_f32(N, 0.0f);
            for (uint32_t t = 0u; t < T_calib; ++t) {
                const float* xt = X_calib + static_cast<size_t>(t) * N;
                uint32_t n = 0u;
#if defined(__AVX2__) && defined(__FMA__)
                for (; n + 8u <= N; n += 8u) {
                    const __m256 vx = _mm256_loadu_ps(xt + n);
                    const __m256 va = _mm256_loadu_ps(acc_f32.data() + n);
                    _mm256_storeu_ps(acc_f32.data() + n, _mm256_fmadd_ps(vx, vx, va));
                }
#endif
                for (; n < N; ++n) {
                    acc_f32[n] += xt[n] * xt[n];
                }
            }
            double mean_h = 0.0;
            std::vector<double> acc(N, 0.0);
            for (uint32_t n = 0u; n < N; ++n) {
                acc[n] = static_cast<double>(acc_f32[n]) / static_cast<double>(T_calib) + 1e-6;
                mean_h += acc[n];
            }
            mean_h = std::max(mean_h / static_cast<double>(N), 1e-12);
            for (uint32_t n = 0u; n < N; ++n) {
                h_diag[n] = static_cast<float>(std::clamp(acc[n] / mean_h, 0.1, 10.0));
            }
        }

        // Router-weighted expert priors w_pi[E] (mean = 1.0)
        std::vector<float> w_pi(E, 1.0f);
        if (opt_pi != nullptr) {
            double sum_pi = 0.0;
            for (uint32_t e = 0u; e < E; ++e) {
                const double p = (std::isfinite(opt_pi[e]) && opt_pi[e] > 0.0f) ? static_cast<double>(opt_pi[e]) : 1e-6;
                w_pi[e] = static_cast<float>(p);
                sum_pi += p;
            }
            const double inv_mean = static_cast<double>(E) / std::max(sum_pi, 1e-12);
            for (uint32_t e = 0u; e < E; ++e) {
                w_pi[e] = static_cast<float>(static_cast<double>(w_pi[e]) * inv_mean);
            }
        }

        // Allocate O(K * M * N) FP32 basis templates + single expert buffer
        std::vector<std::vector<float>> B(K_eff, std::vector<float>(MN, 0.0f));
        std::vector<float> W_buf(MN, 0.0f);

        // Pass 1: Zipf-weighted farthest-point seeding + strided fingerprint clustering
        {
            constexpr uint32_t kFpDim = 1024u;
            const uint32_t fp_dim = static_cast<uint32_t>(std::min<size_t>(kFpDim, MN));
            const size_t fp_stride = std::max<size_t>(1u, MN / fp_dim);
            std::vector<std::vector<float>> fp_all(E, std::vector<float>(fp_dim, 0.0f));
            std::vector<uint8_t> fp_valid(E, 0u);

            uint32_t num_valid = 0u;
            for (uint32_t e = 0u; e < E; ++e) {
                if (!load_expert(e, W_buf.data())) continue;
                extract_strided_fp_avx2(W_buf.data(), fp_all[e].data(), fp_dim, fp_stride);
                fp_valid[e] = 1u;
                ++num_valid;
            }

            // Zipf-weighted farthest-point seeding:
            //   seed[0] = argmax_e w_pi[e]
            //   seed[j] = argmax_e (w_pi[e] * min_{s < j} (1 - cos^2(fp_e, fp_{seed_s})))
            // Gracefully falls back to pure farthest-point seeding when opt_pi is uniform/null.
            std::vector<uint32_t> seed_experts;
            seed_experts.reserve(K_eff);
            std::vector<uint8_t> is_seed(E, 0u);
            std::vector<float> min_orth(E, 1.0f);

            if (num_valid > 0u) {
                uint32_t best0 = 0u;
                float best_w = -1.0f;
                for (uint32_t e = 0u; e < E; ++e) {
                    if (!fp_valid[e]) continue;
                    if (w_pi[e] > best_w) {
                        best_w = w_pi[e];
                        best0 = e;
                    }
                }
                seed_experts.push_back(best0);
                is_seed[best0] = 1u;

                for (uint16_t j = 1u; j < K_eff && seed_experts.size() < num_valid; ++j) {
                    const uint32_t prev_seed = seed_experts.back();
                    const float* prev_fp = fp_all[prev_seed].data();
                    uint32_t best_e = best0;
                    float best_score = -1.0f;
                    for (uint32_t e = 0u; e < E; ++e) {
                        if (!fp_valid[e] || is_seed[e]) continue;
                        const float c = spectral::simd::dot_f32_avx2(fp_all[e].data(), prev_fp, fp_dim);
                        const float orth = std::max(0.0f, 1.0f - c * c);
                        if (orth < min_orth[e]) min_orth[e] = orth;
                        const float score = w_pi[e] * min_orth[e];
                        if (score > best_score) {
                            best_score = score;
                            best_e = e;
                        }
                    }
                    if (!is_seed[best_e]) {
                        seed_experts.push_back(best_e);
                        is_seed[best_e] = 1u;
                    }
                }
            }

            const uint16_t active_seeds = static_cast<uint16_t>(seed_experts.size());
            std::vector<std::vector<float>> centroids(K_eff, std::vector<float>(fp_dim, 0.0f));
            std::vector<double> cluster_weight(K_eff, 0.0);
            std::vector<int16_t> seed_cluster_of(E, -1);
            for (uint16_t j = 0u; j < active_seeds; ++j) {
                const uint32_t se = seed_experts[j];
                centroids[j] = fp_all[se];
                cluster_weight[j] = static_cast<double>(w_pi[se]);
                seed_cluster_of[se] = static_cast<int16_t>(j);
            }

            for (uint32_t e = 0u; e < E; ++e) {
                if (!fp_valid[e] || !load_expert(e, W_buf.data())) continue;

                uint16_t best_j = 0u;
                float best_sign = 1.0f;
                const bool is_seed_e = (seed_cluster_of[e] >= 0);

                if (is_seed_e) {
                    best_j = static_cast<uint16_t>(seed_cluster_of[e]);
                    best_sign = 1.0f;
                } else if (active_seeds > 0u) {
                    double best_abs_sim = -1.0;
                    for (uint16_t j = 0u; j < active_seeds; ++j) {
                        const double sim = static_cast<double>(
                            spectral::simd::dot_f32_avx2(fp_all[e].data(), centroids[j].data(), fp_dim));
                        const double abs_sim = std::abs(sim);
                        if (abs_sim > best_abs_sim) {
                            best_abs_sim = abs_sim;
                            best_j = j;
                            best_sign = (sim >= 0.0) ? 1.0f : -1.0f;
                        }
                    }
                }

                const float w_acc = w_pi[e] * best_sign;
                float* Bj = B[best_j].data();
                const float* Wp = W_buf.data();
                auto axpy_rows = [&](size_t m_lo, size_t m_hi) noexcept {
                    const size_t lo = m_lo * static_cast<size_t>(N);
                    const size_t hi = m_hi * static_cast<size_t>(N);
                    axpy_f32_avx2(Bj + lo, Wp + lo, w_acc, hi - lo);
                };
                if (use_mt) {
                    pool.parallel_for_zero_alloc(0u, M, MN * sizeof(float) * 2u, axpy_rows);
                } else {
                    axpy_rows(0u, M);
                }

                if (!is_seed_e) {
                    cluster_weight[best_j] += static_cast<double>(w_pi[e]);
                    const float cw = static_cast<float>(cluster_weight[best_j]);
                    const float blend = (cw > 1e-6f) ? (w_pi[e] / cw) : 0.0f;
                    scale_f32_avx2(centroids[best_j].data(), 1.0f - blend, fp_dim);
                    axpy_f32_avx2(centroids[best_j].data(), fp_all[e].data(), blend * best_sign, fp_dim);
                    const double cn2 = static_cast<double>(
                        spectral::simd::dot_f32_avx2(centroids[best_j].data(), centroids[best_j].data(), fp_dim));
                    const float inv_cn = (cn2 > 1e-18) ? static_cast<float>(1.0 / std::sqrt(cn2)) : 0.0f;
                    scale_f32_avx2(centroids[best_j].data(), inv_cn, fp_dim);
                }
            }
        }

        // Normalize and Modified Gram-Schmidt orthogonalize B_0..B_{K-1} (unit RMS)
        orthonormalize_bases(B, MN, cfg.seed);

        // Per-expert floating parameters across ALS passes
        std::vector<std::vector<float>> alpha_f32(E, std::vector<float>(K_eff, 0.0f));
        std::vector<std::vector<float>> u_f32(E, std::vector<float>(M, 1.0f));
        std::vector<std::vector<float>> v_f32(E, std::vector<float>(N, 1.0f));

        // Pre-allocate all reusable ALS scratch buffers ONCE (zero inner-loop heap allocations)
        const uint8_t n_als = std::clamp<uint8_t>(cfg.als_iters, 1u, 3u);
        std::vector<std::vector<float>> B_delta;
        if (n_als > 1u) {
            B_delta.resize(K_eff);
            for (uint16_t j = 0u; j < K_eff; ++j) {
                B_delta[j].assign(MN, 0.0f);
            }
        }
        std::vector<double> B_diag_den(K_eff, 0.0);
        std::vector<double> G0(static_cast<size_t>(K_eff) * K_eff, 0.0);
        std::vector<double> G_loc(static_cast<size_t>(K_eff) * K_eff, 0.0);
        std::vector<double> rhs_loc(K_eff, 0.0);

        struct alignas(64) ThreadAccum {
            double G[64];
            double rhs[8];
        };
        std::vector<ThreadAccum> t_acc(max_threads);
        std::vector<float> hv(N, 0.0f);
        std::vector<float> hv2(N, 0.0f);
        std::vector<float> v_num_tl(max_threads * static_cast<size_t>(N), 0.0f);
        std::vector<float> v_den_tl(max_threads * static_cast<size_t>(N), 0.0f);

        const float* B_ptrs[8] = {};
        float* Bd_ptrs[8] = {};
        for (uint16_t j = 0u; j < K_eff; ++j) {
            B_ptrs[j] = B[j].data();
            if (n_als > 1u) Bd_ptrs[j] = B_delta[j].data();
        }

        const double u_ridge = static_cast<double>(cfg.ridge) * static_cast<double>(N);
        const double v_ridge = static_cast<double>(cfg.ridge) * static_cast<double>(M);

        // Pass 2 (+ optional Pass 3): Alternating Least Squares refinement
        for (uint8_t iter = 0u; iter < n_als; ++iter) {
            const bool update_bases = (iter + 1u < n_als);
            if (update_bases) {
                if (iter > 0u) {
                    for (uint16_t j = 0u; j < K_eff; ++j) {
                        std::memset(Bd_ptrs[j], 0, MN * sizeof(float));
                    }
                }
                std::fill(B_diag_den.begin(), B_diag_den.end(), 0.0);
            }

            // Precompute unweighted Gram matrix G0[K x K] of B under h_diag for initial alpha solve
            if (iter == 0u) {
                for (size_t t = 0u; t < max_threads; ++t) {
                    std::memset(t_acc[t].G, 0, sizeof(t_acc[t].G));
                }
                const float* hd = h_diag.data();
                auto compute_g0 = [&](size_t m_lo, size_t m_hi, size_t tid) noexcept {
                    double* g_t = t_acc[tid].G;
                    for (size_t m = m_lo; m < m_hi; ++m) {
                        const size_t roff = m * static_cast<size_t>(N);
                        for (uint16_t j = 0u; j < K_eff; ++j) {
                            const float* Bjm = B_ptrs[j] + roff;
                            for (uint16_t k = j; k < K_eff; ++k) {
                                const float* Bkm = B_ptrs[k] + roff;
                                g_t[static_cast<size_t>(j) * K_eff + k] +=
                                    static_cast<double>(weighted_dot_f32_avx2(hd, Bjm, Bkm, N));
                            }
                        }
                    }
                };
                if (use_mt) {
                    pool.parallel_for_adaptive(M, ws_bytes, compute_g0);
                } else {
                    compute_g0(0u, M, 0u);
                }
                std::fill(G0.begin(), G0.end(), 0.0);
                for (uint16_t j = 0u; j < K_eff; ++j) {
                    for (uint16_t k = j; k < K_eff; ++k) {
                        double s = 0.0;
                        for (size_t t = 0u; t < max_threads; ++t) {
                            s += t_acc[t].G[static_cast<size_t>(j) * K_eff + k];
                        }
                        G0[static_cast<size_t>(j) * K_eff + k] = s;
                        G0[static_cast<size_t>(k) * K_eff + j] = s;
                    }
                }
            }

            for (uint32_t e = 0u; e < E; ++e) {
                if (!load_expert(e, W_buf.data())) continue;

                auto& ae = alpha_f32[e];
                auto& ue = u_f32[e];
                auto& ve = v_f32[e];
                const float* Wp = W_buf.data();
                const float* hd = h_diag.data();

                // Step A: Solve initial alpha_e (on iter 0, u=v=1 so reuse G0)
                if (iter == 0u) {
                    for (size_t t = 0u; t < max_threads; ++t) {
                        std::memset(t_acc[t].rhs, 0, sizeof(t_acc[t].rhs));
                    }
                    auto compute_rhs0 = [&](size_t m_lo, size_t m_hi, size_t tid) noexcept {
                        double* r_t = t_acc[tid].rhs;
                        for (size_t m = m_lo; m < m_hi; ++m) {
                            const size_t roff = m * static_cast<size_t>(N);
                            const float* wm = Wp + roff;
                            rhs_row_weighted_avx2(hd, wm, B_ptrs, roff, N, K_eff, 1.0, r_t);
                        }
                    };
                    if (use_mt) {
                        pool.parallel_for_adaptive(M, ws_bytes, compute_rhs0);
                    } else {
                        compute_rhs0(0u, M, 0u);
                    }
                    for (uint16_t j = 0u; j < K_eff; ++j) {
                        double r = 0.0;
                        for (size_t t = 0u; t < max_threads; ++t) r += t_acc[t].rhs[j];
                        rhs_loc[j] = r;
                    }
                    solve_spd_kxk(G0, rhs_loc, K_eff, static_cast<double>(cfg.ridge), ae);
                } else {
                    solve_alpha_with_gauge_parallel(
                        Wp, B_ptrs, ue.data(), ve.data(), hd, hv.data(), hv2.data(),
                        M, N, K_eff, static_cast<double>(cfg.ridge),
                        t_acc, max_threads, use_mt, ws_bytes, G_loc, rhs_loc, ae);
                }

                // Step B1: Closed-form diagonal gauge phase update for u_e (fused with S_row in registers)
                precompute_hv_hv2_avx2(hd, ve.data(), hv.data(), hv2.data(), N);
                const float* hv_p = hv.data();
                const float* hv2_p = hv2.data();
                float a_loc[8] = {};
                for (uint16_t j = 0u; j < K_eff; ++j) a_loc[j] = ae[j];

                auto update_u_rows = [&](size_t m_lo, size_t m_hi) noexcept {
                    for (size_t m = m_lo; m < m_hi; ++m) {
                        const size_t roff = m * static_cast<size_t>(N);
                        const float* wm = Wp + roff;
                        double num = 0.0, den = 0.0;
                        fused_u_row_avx2(B_ptrs, a_loc, K_eff, roff, wm, hv_p, hv2_p, N, num, den);
                        ue[m] = static_cast<float>(num / (den + u_ridge));
                    }
                };
                if (use_mt) {
                    pool.parallel_for_zero_alloc(0u, M, ws_bytes, update_u_rows);
                } else {
                    update_u_rows(0u, M);
                }

                // Step B2: Closed-form diagonal gauge phase update for v_e (fused with S_row in registers)
                const size_t active_tl = use_mt ? max_threads : 1u;
                std::memset(v_num_tl.data(), 0, active_tl * static_cast<size_t>(N) * sizeof(float));
                std::memset(v_den_tl.data(), 0, active_tl * static_cast<size_t>(N) * sizeof(float));

                auto update_v_rows = [&](size_t m_lo, size_t m_hi, size_t tid) noexcept {
                    float* vn_t = v_num_tl.data() + tid * static_cast<size_t>(N);
                    float* vd_t = v_den_tl.data() + tid * static_cast<size_t>(N);
                    for (size_t m = m_lo; m < m_hi; ++m) {
                        const float um = ue[m];
                        if (um * um < 1e-18f) continue;
                        const size_t roff = m * static_cast<size_t>(N);
                        const float* wm = Wp + roff;
                        fused_v_row_avx2(B_ptrs, a_loc, K_eff, roff, wm, um, N, vn_t, vd_t);
                    }
                };
                if (use_mt) {
                    pool.parallel_for_adaptive(M, ws_bytes, update_v_rows);
                } else {
                    update_v_rows(0u, M, 0u);
                }
                for (uint32_t n = 0u; n < N; ++n) {
                    double num = 0.0, den = 0.0;
                    for (size_t t = 0u; t < active_tl; ++t) {
                        num += static_cast<double>(v_num_tl[t * static_cast<size_t>(N) + n]);
                        den += static_cast<double>(v_den_tl[t * static_cast<size_t>(N) + n]);
                    }
                    ve[n] = static_cast<float>(num / (den + v_ridge));
                }

                // Balance gauge norms so rms(u_e) == rms(v_e) and both stay cleanly in FP16 range
                const double u_sq = static_cast<double>(spectral::simd::dot_f32_avx2(ue.data(), ue.data(), M));
                const double v_sq = static_cast<double>(spectral::simd::dot_f32_avx2(ve.data(), ve.data(), N));
                const double u_rms = std::sqrt(u_sq / static_cast<double>(M) + 1e-12);
                const double v_rms = std::sqrt(v_sq / static_cast<double>(N) + 1e-12);
                const float g_ratio = static_cast<float>(std::sqrt(u_rms / v_rms));
                const float inv_g_ratio = 1.0f / std::max(g_ratio, 1e-6f);
                scale_f32_avx2(ue.data(), inv_g_ratio, M);
                scale_f32_avx2(ve.data(), g_ratio, N);

                // Step C: Re-solve alpha_e with updated gauges
                solve_alpha_with_gauge_parallel(
                    Wp, B_ptrs, ue.data(), ve.data(), hd, hv.data(), hv2.data(),
                    M, N, K_eff, static_cast<double>(cfg.ridge),
                    t_acc, max_threads, use_mt, ws_bytes, G_loc, rhs_loc, ae);

                // Step D: Accumulate damped Gauss-Newton residual update for B_j
                if (update_bases) {
                    const double w_e = static_cast<double>(w_pi[e]);
                    const double uv_rms2 = u_rms * v_rms;
                    float w_ae[8] = {};
                    for (uint16_t j = 0u; j < K_eff; ++j) {
                        B_diag_den[j] += w_e * static_cast<double>(ae[j]) * static_cast<double>(ae[j]) * uv_rms2;
                        a_loc[j] = ae[j];
                        w_ae[j] = static_cast<float>(w_e) * ae[j];
                    }
                    const float* ve_p = ve.data();
                    auto accum_bdelta_rows = [&](size_t m_lo, size_t m_hi) noexcept {
                        for (size_t m = m_lo; m < m_hi; ++m) {
                            const float um = ue[m];
                            if (std::abs(um) < 1e-12f) continue;
                            const size_t roff = m * static_cast<size_t>(N);
                            const float* wm = Wp + roff;
                            fused_bdelta_row_avx2(B_ptrs, Bd_ptrs, a_loc, w_ae, K_eff, roff, wm, um, ve_p, N);
                        }
                    };
                    if (use_mt) {
                        pool.parallel_for_zero_alloc(0u, M, ws_bytes, accum_bdelta_rows);
                    } else {
                        accum_bdelta_rows(0u, M);
                    }
                }
            }

            if (update_bases) {
                const float step = std::clamp(cfg.als_step, 0.1f, 1.0f);
                for (uint16_t j = 0u; j < K_eff; ++j) {
                    const double denom = B_diag_den[j] + static_cast<double>(cfg.ridge);
                    const float inv_d = static_cast<float>(static_cast<double>(step) / denom);
                    float* Bj = B[j].data();
                    const float* Bd = B_delta[j].data();
                    auto step_rows = [&](size_t m_lo, size_t m_hi) noexcept {
                        const size_t lo = m_lo * static_cast<size_t>(N);
                        const size_t hi = m_hi * static_cast<size_t>(N);
                        axpy_f32_avx2(Bj + lo, Bd + lo, inv_d, hi - lo);
                    };
                    if (use_mt) {
                        pool.parallel_for_zero_alloc(0u, M, MN * sizeof(float) * 2u, step_rows);
                    } else {
                        step_rows(0u, M);
                    }
                }
            }
        }

        // Quantize B_0..B_{K-1} to 2-bit block-32 Lloyd-Max + FP16 scale
        op.bases.resize(K_eff);
        for (uint16_t j = 0u; j < K_eff; ++j) {
            op.bases[j].quantize_from_f32(B[j].data(), M, N);
        }

        // Pack per-expert diagonal gauges u_e, v_e (FP16 or 4-bit block-32)
        op.experts.resize(E);
        auto pack_gauges = [&](size_t e_lo, size_t e_hi) noexcept {
            for (size_t e = e_lo; e < e_hi; ++e) {
                auto& ex = op.experts[e];
                ex.alpha_fp16.resize(K_eff);
                if (use_q4_gauge) {
                    quantize_gauge_q4(u_f32[e].data(), M, ex.u_q4);
                    quantize_gauge_q4(v_f32[e].data(), N, ex.v_q4);
                } else {
                    ex.u_fp16.resize(M);
                    ex.v_fp16.resize(N);
                    pack_f32_to_f16_avx2(u_f32[e].data(), ex.u_fp16.data(), M);
                    pack_f32_to_f16_avx2(v_f32[e].data(), ex.v_fp16.data(), N);
                }
            }
        };
        if (E >= 8u && max_threads > 1u && static_cast<size_t>(E) * (M + N) >= 16384u) {
            pool.parallel_for_zero_alloc(0u, E, static_cast<size_t>(E) * (M + N) * sizeof(float), pack_gauges);
        } else {
            pack_gauges(0u, E);
        }

        // Post-quantization exact per-expert Wiener gain debiasing:
        // Dequantize quantized 2-bit bases back into B[0..K-1] (zero extra RAM) and re-solve
        // exact alpha_e + scalar Wiener gain gamma_e against quantized (B_q, u_q, v_q).
        for (uint16_t j = 0u; j < K_eff; ++j) {
            float* Bj = B[j].data();
            const auto& bq = op.bases[j];
            auto deq_rows = [&](size_t m_lo, size_t m_hi) noexcept {
                for (size_t m = m_lo; m < m_hi; ++m) {
                    bq.dequantize_row(static_cast<uint32_t>(m), Bj + m * static_cast<size_t>(N));
                }
            };
            if (use_mt) {
                pool.parallel_for_zero_alloc(0u, M, MN * sizeof(float), deq_rows);
            } else {
                deq_rows(0u, M);
            }
        }

        std::vector<float> u_q(M, 0.0f);
        std::vector<float> v_q(N, 0.0f);
        const float* hd_post = h_diag.data();
        const double post_ridge = std::min<double>(static_cast<double>(cfg.ridge), 1e-5);
        for (uint32_t e = 0u; e < E; ++e) {
            auto& ex = op.experts[e];
            auto& ae = alpha_f32[e];
            if (load_expert(e, W_buf.data())) {
                if (use_q4_gauge) {
                    decode_gauge_q4_avx2(ex.u_q4, u_q.data(), M);
                    decode_gauge_q4_avx2(ex.v_q4, v_q.data(), N);
                } else {
                    unpack_f16_to_f32_avx2(ex.u_fp16.data(), u_q.data(), M);
                    unpack_f16_to_f32_avx2(ex.v_fp16.data(), v_q.data(), N);
                }
                solve_alpha_with_gauge_parallel(
                    W_buf.data(), B_ptrs, u_q.data(), v_q.data(), hd_post, hv.data(), hv2.data(),
                    M, N, K_eff, post_ridge,
                    t_acc, max_threads, use_mt, ws_bytes, G_loc, rhs_loc, ae);
                apply_wiener_gain_kxk(G_loc, rhs_loc, K_eff, ae);
            }
            for (uint16_t j = 0u; j < K_eff; ++j) {
                ex.alpha_fp16[j] = spectral::simd::float_to_f16(ae[j]);
            }
        }

        op.header.total_wire_bytes = static_cast<uint64_t>(op.expected_wire_bytes());
        return op;
    }

    // ------------------------------------------------------------------------
    // Wire Serialization ("SUP1" + exact byte count + Castagnoli CRC32C)
    // ------------------------------------------------------------------------
    std::vector<uint8_t> serialize() const {
        const size_t total = expected_wire_bytes();
        if (total == 0u || bases.size() != header.num_bases || experts.size() != header.num_experts) {
            return {};
        }
        std::vector<uint8_t> out(total, 0u);
        size_t off = 0u;

        std::memcpy(out.data() + off, "SUP1", 4u); off += 4u;
        spectral::kernels::write_le<uint16_t>(out.data() + off, header.version); off += 2u;
        spectral::kernels::write_le<uint16_t>(out.data() + off, header.flags); off += 2u;
        spectral::kernels::write_le<uint32_t>(out.data() + off, header.num_experts); off += 4u;
        spectral::kernels::write_le<uint32_t>(out.data() + off, header.out_dim); off += 4u;
        spectral::kernels::write_le<uint32_t>(out.data() + off, header.in_dim); off += 4u;
        spectral::kernels::write_le<uint16_t>(out.data() + off, header.num_bases); off += 2u;
        spectral::kernels::write_le<uint16_t>(out.data() + off, header.block_size); off += 2u;
        spectral::kernels::write_le<uint64_t>(out.data() + off, static_cast<uint64_t>(total)); off += 8u;

        // Write K bases
        for (uint16_t j = 0u; j < header.num_bases; ++j) {
            const auto& bj = bases[j];
            for (const auto& blk : bj.blocks) {
                spectral::kernels::write_le<uint16_t>(out.data() + off, blk.scale_fp16);
                off += 2u;
                std::memcpy(out.data() + off, blk.codes, 8u);
                off += 8u;
            }
        }

        // Write E experts
        const bool q4 = is_gauge_4bit();
        for (uint32_t e = 0u; e < header.num_experts; ++e) {
            const auto& ex = experts[e];
            for (uint16_t j = 0u; j < header.num_bases; ++j) {
                spectral::kernels::write_le<uint16_t>(out.data() + off, ex.alpha_fp16[j]);
                off += 2u;
            }
            if (q4) {
                for (const auto& blk : ex.u_q4) {
                    spectral::kernels::write_le<uint16_t>(out.data() + off, blk.scale_fp16);
                    off += 2u;
                    std::memcpy(out.data() + off, blk.codes, 16u);
                    off += 16u;
                }
                for (const auto& blk : ex.v_q4) {
                    spectral::kernels::write_le<uint16_t>(out.data() + off, blk.scale_fp16);
                    off += 2u;
                    std::memcpy(out.data() + off, blk.codes, 16u);
                    off += 16u;
                }
            } else {
                for (uint32_t m = 0u; m < header.out_dim; ++m) {
                    spectral::kernels::write_le<uint16_t>(out.data() + off, ex.u_fp16[m]);
                    off += 2u;
                }
                for (uint32_t n = 0u; n < header.in_dim; ++n) {
                    spectral::kernels::write_le<uint16_t>(out.data() + off, ex.v_fp16[n]);
                    off += 2u;
                }
            }
        }

        const uint32_t crc = spectral::kernels::crc32c_castagnoli(out.data(), off);
        spectral::kernels::write_le<uint32_t>(out.data() + off, crc);
        off += 4u;
        if (off != total) return {};
        return out;
    }

    // ------------------------------------------------------------------------
    // Fail-closed Wire Deserialization with exact byte-count & CRC32C check
    // ------------------------------------------------------------------------
    bool deserialize(const uint8_t* data, size_t nbytes) {
        if (!data || nbytes < 36u) return false;
        if (std::memcmp(data, "SUP1", 4u) != 0) return false;

        SuperpositionWireHeader hdr{};
        size_t off = 4u;
        hdr.version          = spectral::kernels::read_le<uint16_t>(data + off); off += 2u;
        hdr.flags            = spectral::kernels::read_le<uint16_t>(data + off); off += 2u;
        hdr.num_experts      = spectral::kernels::read_le<uint32_t>(data + off); off += 4u;
        hdr.out_dim          = spectral::kernels::read_le<uint32_t>(data + off); off += 4u;
        hdr.in_dim           = spectral::kernels::read_le<uint32_t>(data + off); off += 4u;
        hdr.num_bases        = spectral::kernels::read_le<uint16_t>(data + off); off += 2u;
        hdr.block_size       = spectral::kernels::read_le<uint16_t>(data + off); off += 2u;
        hdr.total_wire_bytes = spectral::kernels::read_le<uint64_t>(data + off); off += 8u;

        if (hdr.version != 1u || hdr.block_size != 32u ||
            hdr.num_experts == 0u || hdr.out_dim == 0u || hdr.in_dim == 0u ||
            hdr.num_bases == 0u || hdr.num_bases > 8u) {
            return false;
        }

        const uint64_t bpr = (static_cast<uint64_t>(hdr.in_dim) + 31u) / 32u;
        const uint64_t basis_bytes = static_cast<uint64_t>(hdr.num_bases) *
                                     static_cast<uint64_t>(hdr.out_dim) * bpr *
                                     sizeof(SuperpositionBlock32Q2);
        const uint64_t alpha_bytes = static_cast<uint64_t>(hdr.num_bases) * sizeof(uint16_t);
        const bool q4 = (hdr.flags & kSup1FlagGauge4Bit) != 0u;
        const uint64_t ub = (static_cast<uint64_t>(hdr.out_dim) + 31u) / 32u;
        const uint64_t vb = (static_cast<uint64_t>(hdr.in_dim) + 31u) / 32u;
        const uint64_t gauge_bytes = q4
            ? (ub + vb) * sizeof(SuperpositionBlock32Q4)
            : (static_cast<uint64_t>(hdr.out_dim) + static_cast<uint64_t>(hdr.in_dim)) * sizeof(uint16_t);
        const uint64_t exp_bytes = static_cast<uint64_t>(hdr.num_experts) * (alpha_bytes + gauge_bytes);
        const uint64_t exact_bytes = kSuperpositionHeaderBytes + basis_bytes + exp_bytes + 4ULL;

        if (hdr.total_wire_bytes != exact_bytes || static_cast<uint64_t>(nbytes) != exact_bytes) {
            return false;
        }

        const uint32_t stored_crc = spectral::kernels::read_le<uint32_t>(data + nbytes - 4u);
        const uint32_t calc_crc = spectral::kernels::crc32c_castagnoli(data, nbytes - 4u);
        if (stored_crc != calc_crc) return false;

        header = hdr;
        bases.resize(hdr.num_bases);
        for (uint16_t j = 0u; j < hdr.num_bases; ++j) {
            bases[j].allocate(hdr.out_dim, hdr.in_dim);
            for (auto& blk : bases[j].blocks) {
                blk.scale_fp16 = spectral::kernels::read_le<uint16_t>(data + off);
                off += 2u;
                std::memcpy(blk.codes, data + off, 8u);
                off += 8u;
            }
        }

        experts.resize(hdr.num_experts);
        for (uint32_t e = 0u; e < hdr.num_experts; ++e) {
            auto& ex = experts[e];
            ex.alpha_fp16.resize(hdr.num_bases);
            for (uint16_t j = 0u; j < hdr.num_bases; ++j) {
                ex.alpha_fp16[j] = spectral::kernels::read_le<uint16_t>(data + off);
                off += 2u;
            }
            if (q4) {
                ex.u_fp16.clear();
                ex.v_fp16.clear();
                ex.u_q4.resize(static_cast<size_t>(ub));
                ex.v_q4.resize(static_cast<size_t>(vb));
                for (auto& blk : ex.u_q4) {
                    blk.scale_fp16 = spectral::kernels::read_le<uint16_t>(data + off);
                    off += 2u;
                    std::memcpy(blk.codes, data + off, 16u);
                    off += 16u;
                }
                for (auto& blk : ex.v_q4) {
                    blk.scale_fp16 = spectral::kernels::read_le<uint16_t>(data + off);
                    off += 2u;
                    std::memcpy(blk.codes, data + off, 16u);
                    off += 16u;
                }
            } else {
                ex.u_q4.clear();
                ex.v_q4.clear();
                ex.u_fp16.resize(hdr.out_dim);
                ex.v_fp16.resize(hdr.in_dim);
                for (uint32_t m = 0u; m < hdr.out_dim; ++m) {
                    ex.u_fp16[m] = spectral::kernels::read_le<uint16_t>(data + off);
                    off += 2u;
                }
                for (uint32_t n = 0u; n < hdr.in_dim; ++n) {
                    ex.v_fp16[n] = spectral::kernels::read_le<uint16_t>(data + off);
                    off += 2u;
                }
            }
        }
        return (off + 4u == nbytes);
    }

    // ------------------------------------------------------------------------
    // Exact Scalar Forward GEMV: y = diag(u_e) * (sum_j alpha_{e,j} B_j) * diag(v_e) * x
    // ------------------------------------------------------------------------
    void forward_expert_gemv_scalar(uint16_t e, const float* x, float* y) const noexcept {
        if (!x || !y || e >= header.num_experts) return;
        const uint32_t M = header.out_dim;
        const uint32_t N = header.in_dim;
        const uint16_t K = header.num_bases;
        const auto& ex = experts[e];
        const bool q4 = is_gauge_4bit();

        float alphas[8] = {};
        for (uint16_t j = 0u; j < K; ++j) {
            alphas[j] = spectral::simd::f16_to_float(ex.alpha_fp16[j]);
        }

        // Zero-alloc stack buffer for N <= 8192; fallback to on-the-fly v_e*x if N > 8192
        alignas(32) float stack_xv[8192];
        const bool use_stack = (N <= 8192u);
        if (use_stack) {
            for (uint32_t n = 0u; n < N; ++n) {
                const float vn = q4 ? decode_gauge_q4_elem(ex.v_q4, n)
                                    : spectral::simd::f16_to_float(ex.v_fp16[n]);
                stack_xv[n] = vn * x[n];
            }
        }

        for (uint32_t m = 0u; m < M; ++m) {
            double row_acc = 0.0;
            if (use_stack) {
                for (uint16_t j = 0u; j < K; ++j) {
                    if (std::abs(alphas[j]) < 1e-12f) continue;
                    row_acc += static_cast<double>(alphas[j]) *
                               static_cast<double>(bases[j].dot_row_scalar(m, stack_xv));
                }
            } else {
                for (uint16_t j = 0u; j < K; ++j) {
                    if (std::abs(alphas[j]) < 1e-12f) continue;
                    const auto& bj = bases[j];
                    const SuperpositionBlock32Q2* row_blks =
                        bj.blocks.data() + static_cast<size_t>(m) * bj.blocks_per_row;
                    double dot_j = 0.0;
                    for (uint32_t b = 0u; b < bj.blocks_per_row; ++b) {
                        const float sc = spectral::simd::f16_to_float(row_blks[b].scale_fp16);
                        if (sc == 0.0f) continue;
                        const uint32_t col_base = b * 32u;
                        const uint32_t cnt = std::min<uint32_t>(32u, N - col_base);
                        float blk_sum = 0.0f;
                        for (uint32_t i = 0u; i < cnt; ++i) {
                            const uint8_t byte = row_blks[b].codes[i >> 2u];
                            const uint8_t code = static_cast<uint8_t>((byte >> ((i & 3u) * 2u)) & 0x3u);
                            const uint32_t col = col_base + i;
                            const float vn = q4 ? decode_gauge_q4_elem(ex.v_q4, col)
                                                : spectral::simd::f16_to_float(ex.v_fp16[col]);
                            blk_sum += kSuperpositionLloydMax2b[code] * (vn * x[col]);
                        }
                        dot_j += static_cast<double>(sc * blk_sum);
                    }
                    row_acc += static_cast<double>(alphas[j]) * dot_j;
                }
            }
            const float um = q4 ? decode_gauge_q4_elem(ex.u_q4, m)
                                : spectral::simd::f16_to_float(ex.u_fp16[m]);
            y[m] = um * static_cast<float>(row_acc);
        }
    }

    // ------------------------------------------------------------------------
    // Zero-Alloc 4-Row Unrolled AVX2/FMA Forward GEMV (< 1e-5 parity with scalar)
    // `opt_scratch` (optional, >= N floats) avoids stack buffer usage for large N.
    // ------------------------------------------------------------------------
    void forward_expert_gemv_avx2(
        uint16_t e,
        const float* __restrict x,
        float* __restrict y,
        float* __restrict opt_scratch = nullptr) const noexcept
    {
        if (!x || !y || e >= header.num_experts) return;
        const uint32_t M = header.out_dim;
        const uint32_t N = header.in_dim;
        const uint16_t K = header.num_bases;
        const auto& ex = experts[e];
        const bool q4 = is_gauge_4bit();

        alignas(32) float stack_xv[8192];
        float* xv = opt_scratch;
        if (!xv) {
            if (N <= 8192u) {
                xv = stack_xv;
            } else {
                forward_expert_gemv_scalar(e, x, y);
                return;
            }
        }

        // Step 1: Pre-scale xv = diag(v_e) * x once using AVX2
        if (!q4) {
            uint32_t n = 0u;
#if defined(__AVX2__) && defined(__FMA__)
            for (; n + 32u <= N; n += 32u) {
                const __m256 vv0 = spectral::simd::unpack_f16x8_avx2(ex.v_fp16.data() + n +  0u);
                const __m256 vv1 = spectral::simd::unpack_f16x8_avx2(ex.v_fp16.data() + n +  8u);
                const __m256 vv2 = spectral::simd::unpack_f16x8_avx2(ex.v_fp16.data() + n + 16u);
                const __m256 vv3 = spectral::simd::unpack_f16x8_avx2(ex.v_fp16.data() + n + 24u);
                _mm256_storeu_ps(xv + n +  0u, _mm256_mul_ps(vv0, _mm256_loadu_ps(x + n +  0u)));
                _mm256_storeu_ps(xv + n +  8u, _mm256_mul_ps(vv1, _mm256_loadu_ps(x + n +  8u)));
                _mm256_storeu_ps(xv + n + 16u, _mm256_mul_ps(vv2, _mm256_loadu_ps(x + n + 16u)));
                _mm256_storeu_ps(xv + n + 24u, _mm256_mul_ps(vv3, _mm256_loadu_ps(x + n + 24u)));
            }
            for (; n + 8u <= N; n += 8u) {
                const __m256 vv = spectral::simd::unpack_f16x8_avx2(ex.v_fp16.data() + n);
                _mm256_storeu_ps(xv + n, _mm256_mul_ps(vv, _mm256_loadu_ps(x + n)));
            }
#endif
            for (; n < N; ++n) {
                xv[n] = spectral::simd::f16_to_float(ex.v_fp16[n]) * x[n];
            }
        } else {
            scale_x_by_gauge_q4_avx2(ex.v_q4, x, xv, N);
        }

        // Gather active bases (skipping |alpha| < 1e-12)
        float active_alpha[8] = {};
        const SuperpositionBlock32Q2* active_blocks[8] = {};
        uint16_t active_k = 0u;
        for (uint16_t j = 0u; j < K; ++j) {
            const float aj = spectral::simd::f16_to_float(ex.alpha_fp16[j]);
            if (std::abs(aj) >= 1e-12f) {
                active_alpha[active_k] = aj;
                active_blocks[active_k] = bases[j].blocks.data();
                ++active_k;
            }
        }
        if (active_k == 0u) {
            std::memset(y, 0, static_cast<size_t>(M) * sizeof(float));
            return;
        }

#if defined(__AVX2__) && defined(__FMA__)
        const uint32_t bpr = bases[0].blocks_per_row;
        const uint32_t full_blocks = N / 32u;
        const bool has_tail = (full_blocks < bpr);

        auto run_gemv_tiles = [&](size_t tile_lo, size_t tile_hi) noexcept {
            const __m256 v_lut = _mm256_setr_ps(
                kSuperpositionLloydMax2b[0],
                kSuperpositionLloydMax2b[1],
                kSuperpositionLloydMax2b[2],
                kSuperpositionLloydMax2b[3],
                0.0f, 0.0f, 0.0f, 0.0f);
            const __m256i v_shift = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
            const __m256i v_mask  = _mm256_set1_epi32(3);

            const uint32_t m_start = static_cast<uint32_t>(tile_lo * 4u);
            const uint32_t m_end   = std::min<uint32_t>(M, static_cast<uint32_t>(tile_hi * 4u));
            uint32_t m = m_start;

            // 4-row unrolled hot loop: zero register spills, reuses x0..x3 across 4 rows,
            // accumulates across K bases in double for tight (< 6e-6) scalar parity
            for (; m + 4u <= m_end; m += 4u) {
                double row_sum[4] = {0.0, 0.0, 0.0, 0.0};

                for (uint16_t a = 0u; a < active_k; ++a) {
                    const double aj = static_cast<double>(active_alpha[a]);
                    const SuperpositionBlock32Q2* r0 = active_blocks[a] + static_cast<size_t>(m) * bpr;
                    const SuperpositionBlock32Q2* r1 = r0 + bpr;
                    const SuperpositionBlock32Q2* r2 = r1 + bpr;
                    const SuperpositionBlock32Q2* r3 = r2 + bpr;

                    __m256 acc0 = _mm256_setzero_ps();
                    __m256 acc1 = _mm256_setzero_ps();
                    __m256 acc2 = _mm256_setzero_ps();
                    __m256 acc3 = _mm256_setzero_ps();

                    for (uint32_t b = 0u; b < full_blocks; ++b) {
                        const float* xb = xv + static_cast<size_t>(b) * 32u;
                        const __m256 x0 = _mm256_loadu_ps(xb +  0u);
                        const __m256 x1 = _mm256_loadu_ps(xb +  8u);
                        const __m256 x2 = _mm256_loadu_ps(xb + 16u);
                        const __m256 x3 = _mm256_loadu_ps(xb + 24u);

                        auto accum_blk = [&](const SuperpositionBlock32Q2* blk, __m256& acc) noexcept {
                            const float sc = spectral::simd::f16_to_float(blk->scale_fp16);
                            uint64_t code64 = 0u;
                            std::memcpy(&code64, blk->codes, 8u);
                            const __m256i i0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(code64)),       v_shift), v_mask);
                            const __m256i i1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(code64 >> 16)), v_shift), v_mask);
                            const __m256i i2 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(code64 >> 32)), v_shift), v_mask);
                            const __m256i i3 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(code64 >> 48)), v_shift), v_mask);
                            __m256 bsum = _mm256_mul_ps(_mm256_permutevar8x32_ps(v_lut, i0), x0);
                            bsum = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, i1), x1, bsum);
                            bsum = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, i2), x2, bsum);
                            bsum = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, i3), x3, bsum);
                            acc = _mm256_fmadd_ps(_mm256_set1_ps(sc), bsum, acc);
                        };

                        accum_blk(r0 + b, acc0);
                        accum_blk(r1 + b, acc1);
                        accum_blk(r2 + b, acc2);
                        accum_blk(r3 + b, acc3);
                    }

                    // Parallel 4x8 horizontal reduction -> 4 row sums
                    const __m256 h01   = _mm256_hadd_ps(acc0, acc1);
                    const __m256 h23   = _mm256_hadd_ps(acc2, acc3);
                    const __m256 h0123 = _mm256_hadd_ps(h01, h23);
                    const __m128 sums  = _mm_add_ps(_mm256_castps256_ps128(h0123), _mm256_extractf128_ps(h0123, 1));
                    alignas(16) float s_arr[4];
                    _mm_store_ps(s_arr, sums);

                    if (has_tail) {
                        const uint32_t col_base = full_blocks * 32u;
                        const uint32_t cnt = N - col_base;
                        const SuperpositionBlock32Q2* rt[4] = {
                            r0 + full_blocks, r1 + full_blocks, r2 + full_blocks, r3 + full_blocks
                        };
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            const float sc = spectral::simd::f16_to_float(rt[r]->scale_fp16);
                            if (sc == 0.0f) continue;
                            float tail_sum = 0.0f;
                            for (uint32_t i = 0u; i < cnt; ++i) {
                                const uint8_t byte = rt[r]->codes[i >> 2u];
                                const uint8_t code = static_cast<uint8_t>((byte >> ((i & 3u) * 2u)) & 0x3u);
                                tail_sum += kSuperpositionLloydMax2b[code] * xv[col_base + i];
                            }
                            s_arr[r] += sc * tail_sum;
                        }
                    }

                    row_sum[0] += aj * static_cast<double>(s_arr[0]);
                    row_sum[1] += aj * static_cast<double>(s_arr[1]);
                    row_sum[2] += aj * static_cast<double>(s_arr[2]);
                    row_sum[3] += aj * static_cast<double>(s_arr[3]);
                }

                const __m128 v_sums = _mm_setr_ps(
                    static_cast<float>(row_sum[0]),
                    static_cast<float>(row_sum[1]),
                    static_cast<float>(row_sum[2]),
                    static_cast<float>(row_sum[3]));

                // Apply output gauge u_e[m..m+3] at write-out
                if (!q4) {
#if defined(__F16C__)
                    uint64_t u4_bits = 0u;
                    std::memcpy(&u4_bits, ex.u_fp16.data() + m, 8u);
                    const __m128 vu = _mm_cvtph_ps(_mm_cvtsi64_si128(static_cast<int64_t>(u4_bits)));
                    _mm_storeu_ps(y + m, _mm_mul_ps(vu, v_sums));
#else
                    const __m128 vu = _mm_setr_ps(
                        spectral::simd::f16_to_float(ex.u_fp16[m + 0u]),
                        spectral::simd::f16_to_float(ex.u_fp16[m + 1u]),
                        spectral::simd::f16_to_float(ex.u_fp16[m + 2u]),
                        spectral::simd::f16_to_float(ex.u_fp16[m + 3u]));
                    _mm_storeu_ps(y + m, _mm_mul_ps(vu, v_sums));
#endif
                } else {
                    const __m128 vu = _mm_setr_ps(
                        decode_gauge_q4_elem(ex.u_q4, m + 0u),
                        decode_gauge_q4_elem(ex.u_q4, m + 1u),
                        decode_gauge_q4_elem(ex.u_q4, m + 2u),
                        decode_gauge_q4_elem(ex.u_q4, m + 3u));
                    _mm_storeu_ps(y + m, _mm_mul_ps(vu, v_sums));
                }
            }

            // Remaining tail rows (M % 4)
            for (; m < m_end; ++m) {
                double row_acc = 0.0;
                for (uint16_t a = 0u; a < active_k; ++a) {
                    const SuperpositionBlock32Q2* rm = active_blocks[a] + static_cast<size_t>(m) * bpr;
                    __m256 acc = _mm256_setzero_ps();
                    for (uint32_t b = 0u; b < full_blocks; ++b) {
                        const float* xb = xv + static_cast<size_t>(b) * 32u;
                        uint64_t code64 = 0u;
                        std::memcpy(&code64, rm[b].codes, 8u);
                        const __m256i i0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(code64)),       v_shift), v_mask);
                        const __m256i i1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(code64 >> 16)), v_shift), v_mask);
                        const __m256i i2 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(code64 >> 32)), v_shift), v_mask);
                        const __m256i i3 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(code64 >> 48)), v_shift), v_mask);
                        __m256 bsum = _mm256_mul_ps(_mm256_permutevar8x32_ps(v_lut, i0), _mm256_loadu_ps(xb +  0u));
                        bsum = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, i1), _mm256_loadu_ps(xb +  8u), bsum);
                        bsum = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, i2), _mm256_loadu_ps(xb + 16u), bsum);
                        bsum = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, i3), _mm256_loadu_ps(xb + 24u), bsum);
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(spectral::simd::f16_to_float(rm[b].scale_fp16)), bsum, acc);
                    }
                    float dot_a = spectral::kernels::hsum256_ps(acc);
                    if (has_tail) {
                        const uint32_t col_base = full_blocks * 32u;
                        const uint32_t cnt = N - col_base;
                        const SuperpositionBlock32Q2& blk = rm[full_blocks];
                        const float sc = spectral::simd::f16_to_float(blk.scale_fp16);
                        if (sc != 0.0f) {
                            float tail_sum = 0.0f;
                            for (uint32_t i = 0u; i < cnt; ++i) {
                                const uint8_t byte = blk.codes[i >> 2u];
                                const uint8_t code = static_cast<uint8_t>((byte >> ((i & 3u) * 2u)) & 0x3u);
                                tail_sum += kSuperpositionLloydMax2b[code] * xv[col_base + i];
                            }
                            dot_a += sc * tail_sum;
                        }
                    }
                    row_acc += static_cast<double>(active_alpha[a]) * static_cast<double>(dot_a);
                }
                const float um = q4 ? decode_gauge_q4_elem(ex.u_q4, m)
                                    : spectral::simd::f16_to_float(ex.u_fp16[m]);
                y[m] = um * static_cast<float>(row_acc);
            }
        };

        const size_t n_tiles = (static_cast<size_t>(M) + 3u) / 4u;
        const size_t gemv_bytes = static_cast<size_t>(active_k) * static_cast<size_t>(M) *
                                  static_cast<size_t>(bpr) * sizeof(SuperpositionBlock32Q2);
        auto& pool = spectral::kernels::CCXThreadPool::global();
        if (gemv_bytes >= 196608u && n_tiles >= 16u && pool.num_threads() > 1u) {
            pool.parallel_for_zero_alloc(0u, n_tiles, gemv_bytes, run_gemv_tiles);
        } else {
            run_gemv_tiles(0u, n_tiles);
        }
#else
        for (uint32_t m = 0u; m < M; ++m) {
            float row_acc = 0.0f;
            for (uint16_t j = 0u; j < K; ++j) {
                const float aj = spectral::simd::f16_to_float(ex.alpha_fp16[j]);
                if (std::abs(aj) < 1e-12f) continue;
                row_acc += aj * bases[j].dot_row_scalar(m, xv);
            }
            const float um = q4 ? decode_gauge_q4_elem(ex.u_q4, m)
                                : spectral::simd::f16_to_float(ex.u_fp16[m]);
            y[m] = um * row_acc;
        }
#endif
    }

    // Materialize a single reconstructed expert W_hat [M x N] for diagnostics/W_cos
    void materialize_expert_f32(uint16_t e, float* out_mn) const noexcept {
        if (!out_mn || e >= header.num_experts) return;
        const uint32_t M = header.out_dim;
        const uint32_t N = header.in_dim;
        const uint16_t K = header.num_bases;
        const auto& ex = experts[e];
        const bool q4 = is_gauge_4bit();

        float alphas[8] = {};
        for (uint16_t j = 0u; j < K; ++j) {
            alphas[j] = spectral::simd::f16_to_float(ex.alpha_fp16[j]);
        }
        std::vector<float> v_dec(N, 0.0f);
        for (uint32_t n = 0u; n < N; ++n) {
            v_dec[n] = q4 ? decode_gauge_q4_elem(ex.v_q4, n)
                          : spectral::simd::f16_to_float(ex.v_fp16[n]);
        }
        std::vector<float> row_tmp(N, 0.0f);
        for (uint32_t m = 0u; m < M; ++m) {
            float* dst = out_mn + static_cast<size_t>(m) * N;
            std::fill(dst, dst + N, 0.0f);
            for (uint16_t j = 0u; j < K; ++j) {
                if (std::abs(alphas[j]) < 1e-12f) continue;
                bases[j].dequantize_row(m, row_tmp.data());
                const float aj = alphas[j];
                for (uint32_t n = 0u; n < N; ++n) {
                    dst[n] += aj * row_tmp[n];
                }
            }
            const float um = q4 ? decode_gauge_q4_elem(ex.u_q4, m)
                                : spectral::simd::f16_to_float(ex.u_fp16[m]);
            for (uint32_t n = 0u; n < N; ++n) {
                dst[n] *= (um * v_dec[n]);
            }
        }
    }

private:
    // ------------------------------------------------------------------------
    // AVX2+FMA Helper Kernels for fit_streaming & Gauge Quantization/Decoding
    // ------------------------------------------------------------------------
    static inline void axpy_f32_avx2(float* __restrict dst, const float* __restrict src,
                                     float alpha, size_t n) noexcept {
        size_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 va = _mm256_set1_ps(alpha);
        for (; i + 32u <= n; i += 32u) {
            _mm256_storeu_ps(dst + i +  0u, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i +  0u), _mm256_loadu_ps(dst + i +  0u)));
            _mm256_storeu_ps(dst + i +  8u, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i +  8u), _mm256_loadu_ps(dst + i +  8u)));
            _mm256_storeu_ps(dst + i + 16u, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i + 16u), _mm256_loadu_ps(dst + i + 16u)));
            _mm256_storeu_ps(dst + i + 24u, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i + 24u), _mm256_loadu_ps(dst + i + 24u)));
        }
        for (; i + 8u <= n; i += 8u) {
            _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
        }
#endif
        for (; i < n; ++i) dst[i] += alpha * src[i];
    }

    static inline void scale_f32_avx2(float* __restrict dst, float alpha, size_t n) noexcept {
        size_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 va = _mm256_set1_ps(alpha);
        for (; i + 32u <= n; i += 32u) {
            _mm256_storeu_ps(dst + i +  0u, _mm256_mul_ps(_mm256_loadu_ps(dst + i +  0u), va));
            _mm256_storeu_ps(dst + i +  8u, _mm256_mul_ps(_mm256_loadu_ps(dst + i +  8u), va));
            _mm256_storeu_ps(dst + i + 16u, _mm256_mul_ps(_mm256_loadu_ps(dst + i + 16u), va));
            _mm256_storeu_ps(dst + i + 24u, _mm256_mul_ps(_mm256_loadu_ps(dst + i + 24u), va));
        }
        for (; i + 8u <= n; i += 8u) {
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), va));
        }
#endif
        for (; i < n; ++i) dst[i] *= alpha;
    }

    static inline void pack_f32_to_f16_avx2(const float* __restrict src, uint16_t* __restrict dst, uint32_t n) noexcept {
        uint32_t i = 0u;
#if defined(__AVX2__) && defined(__F16C__)
        for (; i + 8u <= n; i += 8u) {
            const __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
        }
#endif
        for (; i < n; ++i) {
            dst[i] = spectral::simd::float_to_f16(src[i]);
        }
    }

    static inline void unpack_f16_to_f32_avx2(const uint16_t* __restrict src, float* __restrict dst, uint32_t n) noexcept {
        uint32_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        for (; i + 8u <= n; i += 8u) {
            _mm256_storeu_ps(dst + i, spectral::simd::unpack_f16x8_avx2(src + i));
        }
#endif
        for (; i < n; ++i) {
            dst[i] = spectral::simd::f16_to_float(src[i]);
        }
    }

    static inline void extract_strided_fp_avx2(const float* __restrict src,
                                               float* __restrict dst,
                                               uint32_t fp_dim,
                                               size_t fp_stride) noexcept {
        uint32_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        if (fp_dim >= 8u && (static_cast<size_t>(fp_dim - 1u) * fp_stride) <= 0x7FFFFFFFu) {
            const int32_t st = static_cast<int32_t>(fp_stride);
            const __m256i v_step = _mm256_set1_epi32(st * 8);
            __m256i v_idx = _mm256_setr_epi32(0, st, st * 2, st * 3, st * 4, st * 5, st * 6, st * 7);
            for (; i + 8u <= fp_dim; i += 8u) {
                _mm256_storeu_ps(dst + i, _mm256_i32gather_ps(src, v_idx, 4));
                v_idx = _mm256_add_epi32(v_idx, v_step);
            }
        }
#endif
        for (; i < fp_dim; ++i) {
            dst[i] = src[static_cast<size_t>(i) * fp_stride];
        }
        const double norm_sq = static_cast<double>(
            spectral::simd::dot_f32_avx2(dst, dst, fp_dim));
        const float inv_fp = (norm_sq > 1e-18) ? static_cast<float>(1.0 / std::sqrt(norm_sq)) : 0.0f;
        scale_f32_avx2(dst, inv_fp, fp_dim);
    }

    // Exact scalar Wiener gain debiasing: gamma = clamp(dot(W, W_hat) / ||W_hat||^2, 0.5, 2.0)
    // using the assembled quantized normal equations (G, rhs), folded directly into alpha.
    static inline void apply_wiener_gain_kxk(
        const std::vector<double>& G,
        const std::vector<double>& rhs,
        uint16_t K,
        std::vector<float>& alpha) noexcept
    {
        alignas(32) double a_pad[8] = {};
        double num = 0.0;
        for (uint16_t j = 0u; j < K; ++j) {
            a_pad[j] = static_cast<double>(alpha[j]);
            num += a_pad[j] * rhs[j];
        }
        double den = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256d va0 = _mm256_load_pd(a_pad + 0u);
        const __m256d va1 = _mm256_load_pd(a_pad + 4u);
        __m256d vd0 = _mm256_setzero_pd();
        __m256d vd1 = _mm256_setzero_pd();
        for (uint16_t j = 0u; j < K; ++j) {
            alignas(32) double g_row[8] = {};
            std::memcpy(g_row, G.data() + static_cast<size_t>(j) * K, static_cast<size_t>(K) * sizeof(double));
            const __m256d vaj = _mm256_set1_pd(a_pad[j]);
            vd0 = _mm256_fmadd_pd(_mm256_mul_pd(vaj, _mm256_load_pd(g_row + 0u)), va0, vd0);
            vd1 = _mm256_fmadd_pd(_mm256_mul_pd(vaj, _mm256_load_pd(g_row + 4u)), va1, vd1);
        }
        const __m256d vsum = _mm256_add_pd(vd0, vd1);
        const __m128d lo = _mm256_castpd256_pd128(vsum);
        const __m128d hi = _mm256_extractf128_pd(vsum, 1);
        const __m128d s2 = _mm_add_pd(lo, hi);
        den = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
#else
        for (uint16_t j = 0u; j < K; ++j) {
            const double* gj = G.data() + static_cast<size_t>(j) * K;
            for (uint16_t k = 0u; k < K; ++k) {
                den += a_pad[j] * gj[k] * a_pad[k];
            }
        }
#endif
        if (den > 1e-18 && std::isfinite(num) && std::isfinite(den)) {
            const float gamma = static_cast<float>(std::clamp(num / den, 0.5, 2.0));
            for (uint16_t j = 0u; j < K; ++j) {
                alpha[j] *= gamma;
            }
        }
    }

    static inline void precompute_hv_hv2_avx2(const float* __restrict hd, const float* __restrict v,
                                              float* __restrict hv, float* __restrict hv2, uint32_t N) noexcept {
        uint32_t n = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        for (; n + 8u <= N; n += 8u) {
            const __m256 vh = _mm256_loadu_ps(hd + n);
            const __m256 vv = _mm256_loadu_ps(v + n);
            const __m256 vhv = _mm256_mul_ps(vh, vv);
            _mm256_storeu_ps(hv + n, vhv);
            _mm256_storeu_ps(hv2 + n, _mm256_mul_ps(vhv, vv));
        }
#endif
        for (; n < N; ++n) {
            const float t = hd[n] * v[n];
            hv[n] = t;
            hv2[n] = t * v[n];
        }
    }

    // Computes sum_n (w[n] * a[n] * b[n]) in AVX2+FMA
    static inline float weighted_dot_f32_avx2(const float* __restrict w,
                                              const float* __restrict a,
                                              const float* __restrict b,
                                              uint32_t N) noexcept {
        uint32_t n = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; n + 16u <= N; n += 16u) {
            const __m256 wa0 = _mm256_mul_ps(_mm256_loadu_ps(w + n),      _mm256_loadu_ps(a + n));
            const __m256 wa1 = _mm256_mul_ps(_mm256_loadu_ps(w + n + 8u), _mm256_loadu_ps(a + n + 8u));
            acc0 = _mm256_fmadd_ps(wa0, _mm256_loadu_ps(b + n),      acc0);
            acc1 = _mm256_fmadd_ps(wa1, _mm256_loadu_ps(b + n + 8u), acc1);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        for (; n + 8u <= N; n += 8u) {
            const __m256 wa = _mm256_mul_ps(_mm256_loadu_ps(w + n), _mm256_loadu_ps(a + n));
            acc0 = _mm256_fmadd_ps(wa, _mm256_loadu_ps(b + n), acc0);
        }
        float sum = spectral::kernels::hsum256_ps(acc0);
        for (; n < N; ++n) sum += w[n] * a[n] * b[n];
        return sum;
#else
        double sum = 0.0;
        for (; n < N; ++n) sum += static_cast<double>(w[n]) * static_cast<double>(a[n]) * static_cast<double>(b[n]);
        return static_cast<float>(sum);
#endif
    }

    // Single-pass row RHS: rhs[j] += scale * sum_n (w_col[n] * wm[n] * B_j[roff + n]) for all j=0..K-1
    static inline void rhs_row_weighted_avx2(const float* __restrict w_col,
                                             const float* __restrict wm,
                                             const float* const* B_ptrs,
                                             size_t roff,
                                             uint32_t N,
                                             uint16_t K,
                                             double scale,
                                             double* __restrict rhs_acc) noexcept {
        uint32_t n = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 vr[8];
        for (uint16_t j = 0u; j < K; ++j) vr[j] = _mm256_setzero_ps();
        for (; n + 8u <= N; n += 8u) {
            const __m256 vhw = _mm256_mul_ps(_mm256_loadu_ps(w_col + n), _mm256_loadu_ps(wm + n));
            for (uint16_t j = 0u; j < K; ++j) {
                vr[j] = _mm256_fmadd_ps(vhw, _mm256_loadu_ps(B_ptrs[j] + roff + n), vr[j]);
            }
        }
        float row_r[8];
        for (uint16_t j = 0u; j < K; ++j) row_r[j] = spectral::kernels::hsum256_ps(vr[j]);
        for (; n < N; ++n) {
            const float hw = w_col[n] * wm[n];
            for (uint16_t j = 0u; j < K; ++j) row_r[j] += hw * B_ptrs[j][roff + n];
        }
        for (uint16_t j = 0u; j < K; ++j) {
            rhs_acc[j] += scale * static_cast<double>(row_r[j]);
        }
#else
        for (uint16_t j = 0u; j < K; ++j) {
            const float* Bjm = B_ptrs[j] + roff;
            double rj = 0.0;
            for (uint32_t i = 0u; i < N; ++i) {
                rj += static_cast<double>(w_col[i]) * static_cast<double>(wm[i]) * static_cast<double>(Bjm[i]);
            }
            rhs_acc[j] += scale * rj;
        }
#endif
    }

    // Fused S_row composition + u_num/u_den accumulation in registers (zero S_row buffer traffic)
    static inline void fused_u_row_avx2(const float* const* B_ptrs,
                                        const float* a_loc,
                                        uint16_t K,
                                        size_t roff,
                                        const float* __restrict wm,
                                        const float* __restrict hv,
                                        const float* __restrict hv2,
                                        uint32_t N,
                                        double& out_num,
                                        double& out_den) noexcept {
        uint32_t n = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 v_num = _mm256_setzero_ps();
        __m256 v_den = _mm256_setzero_ps();
        __m256 va[8];
        for (uint16_t j = 0u; j < K; ++j) va[j] = _mm256_set1_ps(a_loc[j]);

        for (; n + 8u <= N; n += 8u) {
            __m256 vs = _mm256_mul_ps(va[0], _mm256_loadu_ps(B_ptrs[0] + roff + n));
            for (uint16_t j = 1u; j < K; ++j) {
                vs = _mm256_fmadd_ps(va[j], _mm256_loadu_ps(B_ptrs[j] + roff + n), vs);
            }
            const __m256 vhv  = _mm256_loadu_ps(hv + n);
            const __m256 vhv2 = _mm256_loadu_ps(hv2 + n);
            const __m256 vw   = _mm256_loadu_ps(wm + n);
            v_num = _mm256_fmadd_ps(_mm256_mul_ps(vhv, vw), vs, v_num);
            v_den = _mm256_fmadd_ps(_mm256_mul_ps(vhv2, vs), vs, v_den);
        }
        double num = static_cast<double>(spectral::kernels::hsum256_ps(v_num));
        double den = static_cast<double>(spectral::kernels::hsum256_ps(v_den));
        for (; n < N; ++n) {
            float s = a_loc[0] * B_ptrs[0][roff + n];
            for (uint16_t j = 1u; j < K; ++j) s += a_loc[j] * B_ptrs[j][roff + n];
            num += static_cast<double>(hv[n]) * static_cast<double>(wm[n]) * static_cast<double>(s);
            den += static_cast<double>(hv2[n]) * static_cast<double>(s) * static_cast<double>(s);
        }
        out_num = num;
        out_den = den;
#else
        double num = 0.0, den = 0.0;
        for (; n < N; ++n) {
            float s = a_loc[0] * B_ptrs[0][roff + n];
            for (uint16_t j = 1u; j < K; ++j) s += a_loc[j] * B_ptrs[j][roff + n];
            num += static_cast<double>(hv[n]) * static_cast<double>(wm[n]) * static_cast<double>(s);
            den += static_cast<double>(hv2[n]) * static_cast<double>(s) * static_cast<double>(s);
        }
        out_num = num;
        out_den = den;
#endif
    }

    // Fused S_row composition + v_num/v_den accumulation into thread-local buffers
    static inline void fused_v_row_avx2(const float* const* B_ptrs,
                                        const float* a_loc,
                                        uint16_t K,
                                        size_t roff,
                                        const float* __restrict wm,
                                        float um,
                                        uint32_t N,
                                        float* __restrict v_num_t,
                                        float* __restrict v_den_t) noexcept {
        const float um2 = um * um;
        uint32_t n = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 v_um  = _mm256_set1_ps(um);
        const __m256 v_um2 = _mm256_set1_ps(um2);
        __m256 va[8];
        for (uint16_t j = 0u; j < K; ++j) va[j] = _mm256_set1_ps(a_loc[j]);

        for (; n + 8u <= N; n += 8u) {
            __m256 vs = _mm256_mul_ps(va[0], _mm256_loadu_ps(B_ptrs[0] + roff + n));
            for (uint16_t j = 1u; j < K; ++j) {
                vs = _mm256_fmadd_ps(va[j], _mm256_loadu_ps(B_ptrs[j] + roff + n), vs);
            }
            const __m256 v_uw = _mm256_mul_ps(v_um, _mm256_loadu_ps(wm + n));
            _mm256_storeu_ps(v_num_t + n, _mm256_fmadd_ps(v_uw, vs, _mm256_loadu_ps(v_num_t + n)));
            const __m256 v_u2s = _mm256_mul_ps(v_um2, vs);
            _mm256_storeu_ps(v_den_t + n, _mm256_fmadd_ps(v_u2s, vs, _mm256_loadu_ps(v_den_t + n)));
        }
#endif
        for (; n < N; ++n) {
            float s = a_loc[0] * B_ptrs[0][roff + n];
            for (uint16_t j = 1u; j < K; ++j) s += a_loc[j] * B_ptrs[j][roff + n];
            v_num_t[n] += um * wm[n] * s;
            v_den_t[n] += um2 * s * s;
        }
    }

    // Fused S_row + residual + B_delta accumulation across all K bases in one pass over row m
    static inline void fused_bdelta_row_avx2(const float* const* B_ptrs,
                                             float* const* Bd_ptrs,
                                             const float* a_loc,
                                             const float* w_ae,
                                             uint16_t K,
                                             size_t roff,
                                             const float* __restrict wm,
                                             float um,
                                             const float* __restrict ve,
                                             uint32_t N) noexcept {
        float coeff[8];
        for (uint16_t j = 0u; j < K; ++j) coeff[j] = w_ae[j] * um;
        uint32_t n = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 v_um = _mm256_set1_ps(um);
        __m256 va[8], vc[8];
        for (uint16_t j = 0u; j < K; ++j) {
            va[j] = _mm256_set1_ps(a_loc[j]);
            vc[j] = _mm256_set1_ps(coeff[j]);
        }
        for (; n + 8u <= N; n += 8u) {
            __m256 vs = _mm256_mul_ps(va[0], _mm256_loadu_ps(B_ptrs[0] + roff + n));
            for (uint16_t j = 1u; j < K; ++j) {
                vs = _mm256_fmadd_ps(va[j], _mm256_loadu_ps(B_ptrs[j] + roff + n), vs);
            }
            const __m256 v_ve = _mm256_loadu_ps(ve + n);
            const __m256 v_wm = _mm256_loadu_ps(wm + n);
            const __m256 v_resid = _mm256_fnmadd_ps(_mm256_mul_ps(v_um, v_ve), vs, v_wm);
            const __m256 v_rv = _mm256_mul_ps(v_ve, v_resid);
            for (uint16_t j = 0u; j < K; ++j) {
                float* bd = Bd_ptrs[j] + roff + n;
                _mm256_storeu_ps(bd, _mm256_fmadd_ps(vc[j], v_rv, _mm256_loadu_ps(bd)));
            }
        }
#endif
        for (; n < N; ++n) {
            float s = a_loc[0] * B_ptrs[0][roff + n];
            for (uint16_t j = 1u; j < K; ++j) s += a_loc[j] * B_ptrs[j][roff + n];
            const float rv = ve[n] * (wm[n] - um * ve[n] * s);
            for (uint16_t j = 0u; j < K; ++j) {
                Bd_ptrs[j][roff + n] += coeff[j] * rv;
            }
        }
    }

    template <typename ThreadAccumT>
    static void solve_alpha_with_gauge_parallel(
        const float* W,
        const float* const* B_ptrs,
        const float* u,
        const float* v,
        const float* h_diag,
        float* hv,
        float* hv2,
        uint32_t M,
        uint32_t N,
        uint16_t K,
        double ridge,
        std::vector<ThreadAccumT>& t_acc,
        size_t max_threads,
        bool use_mt,
        size_t ws_bytes,
        std::vector<double>& G_loc,
        std::vector<double>& rhs_loc,
        std::vector<float>& alpha_out) noexcept
    {
        precompute_hv_hv2_avx2(h_diag, v, hv, hv2, N);
        const size_t active_t = use_mt ? max_threads : 1u;
        for (size_t t = 0u; t < active_t; ++t) {
            std::memset(t_acc[t].G, 0, sizeof(t_acc[t].G));
            std::memset(t_acc[t].rhs, 0, sizeof(t_acc[t].rhs));
        }

        auto accum_rows = [&](size_t m_lo, size_t m_hi, size_t tid) noexcept {
            double* g_t = t_acc[tid].G;
            double* r_t = t_acc[tid].rhs;
            for (size_t m = m_lo; m < m_hi; ++m) {
                const double um = static_cast<double>(u[m]);
                const double um2 = um * um;
                if (um2 < 1e-18) continue;
                const size_t roff = m * static_cast<size_t>(N);
                const float* wm = W + roff;

#if defined(__AVX2__) && defined(__FMA__)
                if (K == 2u) {
                    // Single-pass fused RHS + Gram for K=2 (reads W, B0, B1, hv, hv2 ONCE)
                    const float* B0 = B_ptrs[0] + roff;
                    const float* B1 = B_ptrs[1] + roff;
                    __m256 vr0 = _mm256_setzero_ps(), vr1 = _mm256_setzero_ps();
                    __m256 vg00 = _mm256_setzero_ps(), vg01 = _mm256_setzero_ps(), vg11 = _mm256_setzero_ps();
                    uint32_t n = 0u;
                    for (; n + 8u <= N; n += 8u) {
                        const __m256 vhw  = _mm256_mul_ps(_mm256_loadu_ps(hv + n), _mm256_loadu_ps(wm + n));
                        const __m256 vhv2 = _mm256_loadu_ps(hv2 + n);
                        const __m256 vb0  = _mm256_loadu_ps(B0 + n);
                        const __m256 vb1  = _mm256_loadu_ps(B1 + n);
                        vr0 = _mm256_fmadd_ps(vhw, vb0, vr0);
                        vr1 = _mm256_fmadd_ps(vhw, vb1, vr1);
                        const __m256 vb0h = _mm256_mul_ps(vhv2, vb0);
                        vg00 = _mm256_fmadd_ps(vb0h, vb0, vg00);
                        vg01 = _mm256_fmadd_ps(vb0h, vb1, vg01);
                        vg11 = _mm256_fmadd_ps(_mm256_mul_ps(vhv2, vb1), vb1, vg11);
                    }
                    float r0 = spectral::kernels::hsum256_ps(vr0);
                    float r1 = spectral::kernels::hsum256_ps(vr1);
                    float g00 = spectral::kernels::hsum256_ps(vg00);
                    float g01 = spectral::kernels::hsum256_ps(vg01);
                    float g11 = spectral::kernels::hsum256_ps(vg11);
                    for (; n < N; ++n) {
                        const float hw = hv[n] * wm[n];
                        const float h2 = hv2[n];
                        const float b0 = B0[n], b1 = B1[n];
                        r0 += hw * b0; r1 += hw * b1;
                        g00 += h2 * b0 * b0; g01 += h2 * b0 * b1; g11 += h2 * b1 * b1;
                    }
                    r_t[0] += um * static_cast<double>(r0);
                    r_t[1] += um * static_cast<double>(r1);
                    g_t[0] += um2 * static_cast<double>(g00);
                    g_t[1] += um2 * static_cast<double>(g01);
                    g_t[3] += um2 * static_cast<double>(g11);
                    continue;
                }
#endif

                // General K: Single-pass RHS for all K bases
                rhs_row_weighted_avx2(hv, wm, B_ptrs, roff, N, K, um, r_t);

                // Gram matrix upper triangle: one pass over n per j for all k >= j
                for (uint16_t j = 0u; j < K; ++j) {
                    const float* Bjm = B_ptrs[j] + roff;
                    uint32_t n = 0u;
#if defined(__AVX2__) && defined(__FMA__)
                    __m256 vg[8];
                    for (uint16_t k = j; k < K; ++k) vg[k] = _mm256_setzero_ps();
                    for (; n + 8u <= N; n += 8u) {
                        const __m256 vbj_h = _mm256_mul_ps(_mm256_loadu_ps(hv2 + n), _mm256_loadu_ps(Bjm + n));
                        for (uint16_t k = j; k < K; ++k) {
                            vg[k] = _mm256_fmadd_ps(vbj_h, _mm256_loadu_ps(B_ptrs[k] + roff + n), vg[k]);
                        }
                    }
                    float row_g[8];
                    for (uint16_t k = j; k < K; ++k) row_g[k] = spectral::kernels::hsum256_ps(vg[k]);
                    for (; n < N; ++n) {
                        const float bjh = hv2[n] * Bjm[n];
                        for (uint16_t k = j; k < K; ++k) row_g[k] += bjh * B_ptrs[k][roff + n];
                    }
                    for (uint16_t k = j; k < K; ++k) {
                        g_t[static_cast<size_t>(j) * K + k] += um2 * static_cast<double>(row_g[k]);
                    }
#else
                    for (uint16_t k = j; k < K; ++k) {
                        const float* Bkm = B_ptrs[k] + roff;
                        double gjk = 0.0;
                        for (uint32_t i = 0u; i < N; ++i) {
                            gjk += static_cast<double>(hv2[i]) * static_cast<double>(Bjm[i]) * static_cast<double>(Bkm[i]);
                        }
                        g_t[static_cast<size_t>(j) * K + k] += um2 * gjk;
                    }
#endif
                }
            }
        };

        if (use_mt) {
            spectral::kernels::CCXThreadPool::global().parallel_for_adaptive(M, ws_bytes, accum_rows);
        } else {
            accum_rows(0u, M, 0u);
        }

        for (uint16_t j = 0u; j < K; ++j) {
            double r = 0.0;
            for (size_t t = 0u; t < active_t; ++t) r += t_acc[t].rhs[j];
            rhs_loc[j] = r;
            for (uint16_t k = j; k < K; ++k) {
                double g = 0.0;
                for (size_t t = 0u; t < active_t; ++t) g += t_acc[t].G[static_cast<size_t>(j) * K + k];
                G_loc[static_cast<size_t>(j) * K + k] = g;
                G_loc[static_cast<size_t>(k) * K + j] = g;
            }
        }
        solve_spd_kxk(G_loc, rhs_loc, K, ridge, alpha_out);
    }

    static void quantize_gauge_q4(const float* src, uint32_t len,
                                  std::vector<SuperpositionBlock32Q4>& out) {
        const uint32_t nb = (len + 31u) / 32u;
        out.assign(nb, SuperpositionBlock32Q4{});
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 v_zero = _mm256_setzero_ps();
        const __m256 v_sign = _mm256_set1_ps(-0.0f);
        const __m256i v_min7 = _mm256_set1_epi32(-7);
        const __m256i v_max7 = _mm256_set1_epi32(7);
        const __m256i v_off8 = _mm256_set1_epi32(8);
        const __m256i v_sh4  = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        const uint32_t full_nb = len / 32u;
        for (uint32_t b = 0u; b < full_nb; ++b) {
            const float* p = src + static_cast<size_t>(b) * 32u;
            auto load_fin = [&](const float* ptr) noexcept -> __m256 {
                const __m256 v = _mm256_loadu_ps(ptr);
                const __m256 fin = _mm256_cmp_ps(_mm256_sub_ps(v, v), v_zero, _CMP_EQ_OQ);
                return _mm256_and_ps(v, fin);
            };
            const __m256 v0 = load_fin(p +  0u);
            const __m256 v1 = load_fin(p +  8u);
            const __m256 v2 = load_fin(p + 16u);
            const __m256 v3 = load_fin(p + 24u);

            const __m256 a01 = _mm256_max_ps(_mm256_andnot_ps(v_sign, v0), _mm256_andnot_ps(v_sign, v1));
            const __m256 a23 = _mm256_max_ps(_mm256_andnot_ps(v_sign, v2), _mm256_andnot_ps(v_sign, v3));
            const __m256 am  = _mm256_max_ps(a01, a23);
            const __m128 lo  = _mm256_castps256_ps128(am);
            const __m128 hi  = _mm256_extractf128_ps(am, 1);
            __m128 m4 = _mm_max_ps(lo, hi);
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            const float max_abs = _mm_cvtss_f32(m4);

            out[b].scale_fp16 = spectral::simd::float_to_f16(max_abs);
            const float inv = (max_abs > 1e-12f) ? (7.0f / max_abs) : 0.0f;
            const __m256 v_inv = _mm256_set1_ps(inv);

            auto pack8_q4 = [&](__m256 v) noexcept -> uint32_t {
                const __m256 scaled = _mm256_mul_ps(v, v_inv);
                const __m256i q = _mm256_cvtps_epi32(_mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                const __m256i qc = _mm256_add_epi32(_mm256_min_epi32(_mm256_max_epi32(q, v_min7), v_max7), v_off8);
                return static_cast<uint32_t>(spectral::kernels::hsum_epi32(_mm256_sllv_epi32(qc, v_sh4)));
            };

            const uint32_t w0 = pack8_q4(v0);
            const uint32_t w1 = pack8_q4(v1);
            const uint32_t w2 = pack8_q4(v2);
            const uint32_t w3 = pack8_q4(v3);
            std::memcpy(out[b].codes +  0u, &w0, 4u);
            std::memcpy(out[b].codes +  4u, &w1, 4u);
            std::memcpy(out[b].codes +  8u, &w2, 4u);
            std::memcpy(out[b].codes + 12u, &w3, 4u);
        }
        const uint32_t b_start = full_nb;
#else
        const uint32_t b_start = 0u;
#endif
        for (uint32_t b = b_start; b < nb; ++b) {
            const uint32_t base = b * 32u;
            const uint32_t cnt = std::min<uint32_t>(32u, len - base);
            float max_abs = 0.0f;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const float av = std::isfinite(src[base + i]) ? std::abs(src[base + i]) : 0.0f;
                if (av > max_abs) max_abs = av;
            }
            out[b].scale_fp16 = spectral::simd::float_to_f16(max_abs);
            const float inv = (max_abs > 1e-12f) ? (7.0f / max_abs) : 0.0f;
            uint8_t nib[32] = {};
            for (uint32_t i = 0u; i < cnt; ++i) {
                const float v = std::isfinite(src[base + i]) ? src[base + i] : 0.0f;
                const int q = std::clamp(static_cast<int>(std::lround(v * inv)), -7, 7);
                nib[i] = static_cast<uint8_t>(q + 8); // stored in [1..15], 8 == 0
            }
            for (uint32_t i = cnt; i < 32u; ++i) nib[i] = 8u;
            for (uint32_t p = 0u; p < 16u; ++p) {
                out[b].codes[p] = static_cast<uint8_t>((nib[2u * p] & 0x0Fu) | ((nib[2u * p + 1u] & 0x0Fu) << 4u));
            }
        }
    }

    static inline void scale_x_by_gauge_q4_avx2(const std::vector<SuperpositionBlock32Q4>& blks,
                                                const float* __restrict x,
                                                float* __restrict xv,
                                                uint32_t N) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
        const uint32_t full_nb = N / 32u;
        const __m128i m_lo = _mm_set1_epi8(0x0F);
        const __m128i m_8  = _mm_set1_epi8(8);
        for (uint32_t b = 0u; b < full_nb; ++b) {
            const uint32_t col = b * 32u;
            const float sc = spectral::simd::f16_to_float(blks[b].scale_fp16) * kSuperpositionGauge4bInvMax;
            if (sc == 0.0f) {
                const __m256 vz = _mm256_setzero_ps();
                _mm256_storeu_ps(xv + col +  0u, vz);
                _mm256_storeu_ps(xv + col +  8u, vz);
                _mm256_storeu_ps(xv + col + 16u, vz);
                _mm256_storeu_ps(xv + col + 24u, vz);
                continue;
            }
            const __m256 v_sc = _mm256_set1_ps(sc);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].codes));
            const __m128i lo  = _mm_and_si128(raw, m_lo);
            const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo);
            const __m128i b0_15  = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), m_8);
            const __m128i b16_31 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), m_8);

            const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0_15));
            const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0_15, 8)));
            const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b16_31));
            const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b16_31, 8)));

            _mm256_storeu_ps(xv + col +  0u, _mm256_mul_ps(_mm256_mul_ps(v_sc, f0), _mm256_loadu_ps(x + col +  0u)));
            _mm256_storeu_ps(xv + col +  8u, _mm256_mul_ps(_mm256_mul_ps(v_sc, f1), _mm256_loadu_ps(x + col +  8u)));
            _mm256_storeu_ps(xv + col + 16u, _mm256_mul_ps(_mm256_mul_ps(v_sc, f2), _mm256_loadu_ps(x + col + 16u)));
            _mm256_storeu_ps(xv + col + 24u, _mm256_mul_ps(_mm256_mul_ps(v_sc, f3), _mm256_loadu_ps(x + col + 24u)));
        }
        for (uint32_t n = full_nb * 32u; n < N; ++n) {
            xv[n] = decode_gauge_q4_elem(blks, n) * x[n];
        }
#else
        for (uint32_t n = 0u; n < N; ++n) {
            xv[n] = decode_gauge_q4_elem(blks, n) * x[n];
        }
#endif
    }

    static inline void decode_gauge_q4_avx2(const std::vector<SuperpositionBlock32Q4>& blks,
                                            float* __restrict dst,
                                            uint32_t N) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
        const uint32_t full_nb = N / 32u;
        const __m128i m_lo = _mm_set1_epi8(0x0F);
        const __m128i m_8  = _mm_set1_epi8(8);
        for (uint32_t b = 0u; b < full_nb; ++b) {
            const uint32_t col = b * 32u;
            const float sc = spectral::simd::f16_to_float(blks[b].scale_fp16) * kSuperpositionGauge4bInvMax;
            if (sc == 0.0f) {
                const __m256 vz = _mm256_setzero_ps();
                _mm256_storeu_ps(dst + col +  0u, vz);
                _mm256_storeu_ps(dst + col +  8u, vz);
                _mm256_storeu_ps(dst + col + 16u, vz);
                _mm256_storeu_ps(dst + col + 24u, vz);
                continue;
            }
            const __m256 v_sc = _mm256_set1_ps(sc);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[b].codes));
            const __m128i lo  = _mm_and_si128(raw, m_lo);
            const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m_lo);
            const __m128i b0_15  = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), m_8);
            const __m128i b16_31 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), m_8);

            const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0_15));
            const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0_15, 8)));
            const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b16_31));
            const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b16_31, 8)));

            _mm256_storeu_ps(dst + col +  0u, _mm256_mul_ps(v_sc, f0));
            _mm256_storeu_ps(dst + col +  8u, _mm256_mul_ps(v_sc, f1));
            _mm256_storeu_ps(dst + col + 16u, _mm256_mul_ps(v_sc, f2));
            _mm256_storeu_ps(dst + col + 24u, _mm256_mul_ps(v_sc, f3));
        }
        for (uint32_t n = full_nb * 32u; n < N; ++n) {
            dst[n] = decode_gauge_q4_elem(blks, n);
        }
#else
        for (uint32_t n = 0u; n < N; ++n) {
            dst[n] = decode_gauge_q4_elem(blks, n);
        }
#endif
    }

    static float decode_gauge_q4_elem(const std::vector<SuperpositionBlock32Q4>& blks, uint32_t idx) noexcept {
        const uint32_t b = idx >> 5u;
        const uint32_t i = idx & 31u;
        const float sc = spectral::simd::f16_to_float(blks[b].scale_fp16);
        const uint8_t byte = blks[b].codes[i >> 1u];
        const uint8_t nib = static_cast<uint8_t>((i & 1u) ? (byte >> 4u) : (byte & 0x0Fu));
        return sc * (static_cast<float>(static_cast<int>(nib) - 8) * kSuperpositionGauge4bInvMax);
    }

    static void orthonormalize_bases(std::vector<std::vector<float>>& B, size_t MN, uint64_t seed) {
        const size_t K = B.size();
        const double target_norm = std::sqrt(static_cast<double>(MN));
        uint64_t rng = seed;
        for (size_t j = 0u; j < K; ++j) {
            for (size_t k = 0u; k < j; ++k) {
                const double dot = static_cast<double>(
                    spectral::simd::dot_f32_avx2(B[j].data(), B[k].data(), MN));
                const float proj = static_cast<float>(dot / static_cast<double>(MN));
                axpy_f32_avx2(B[j].data(), B[k].data(), -proj, MN);
            }
            double n2 = static_cast<double>(
                spectral::simd::dot_f32_avx2(B[j].data(), B[j].data(), MN));
            if (n2 < 1e-12) {
                // Deterministic Rademacher fallback if a cluster received zero experts
                for (size_t i = 0u; i < MN; ++i) {
                    B[j][i] = (spectral::simd::splitmix64_next(rng) & 1ULL) ? 1.0f : -1.0f;
                }
                for (size_t k = 0u; k < j; ++k) {
                    const double dot = static_cast<double>(
                        spectral::simd::dot_f32_avx2(B[j].data(), B[k].data(), MN));
                    const float proj = static_cast<float>(dot / static_cast<double>(MN));
                    axpy_f32_avx2(B[j].data(), B[k].data(), -proj, MN);
                }
                n2 = static_cast<double>(
                    spectral::simd::dot_f32_avx2(B[j].data(), B[j].data(), MN));
            }
            const float scale = static_cast<float>(target_norm / std::sqrt(std::max(n2, 1e-18)));
            scale_f32_avx2(B[j].data(), scale, MN);
        }
    }

    // Solve (G + ridge*diag) x = rhs via Gaussian elimination with partial pivoting (K <= 8)
    static void solve_spd_kxk(
        const std::vector<double>& G,
        const std::vector<double>& rhs,
        uint16_t K,
        double ridge,
        std::vector<float>& out) noexcept
    {
        double A[8][9] = {};
        double diag_scale = 0.0;
        for (uint16_t i = 0u; i < K; ++i) diag_scale += std::abs(G[static_cast<size_t>(i) * K + i]);
        const double reg = ridge * std::max(diag_scale / static_cast<double>(K), 1.0);

        for (uint16_t i = 0u; i < K; ++i) {
            for (uint16_t j = 0u; j < K; ++j) {
                A[i][j] = G[static_cast<size_t>(i) * K + j];
            }
            A[i][i] += reg;
            A[i][K] = rhs[i];
        }

        for (uint16_t col = 0u; col < K; ++col) {
            uint16_t piv = col;
            double best = std::abs(A[col][col]);
            for (uint16_t r = static_cast<uint16_t>(col + 1u); r < K; ++r) {
                if (std::abs(A[r][col]) > best) {
                    best = std::abs(A[r][col]);
                    piv = r;
                }
            }
            if (piv != col) {
                for (uint16_t j = col; j <= K; ++j) std::swap(A[col][j], A[piv][j]);
            }
            const double diag = (std::abs(A[col][col]) > 1e-18) ? A[col][col] : 1e-18;
            for (uint16_t r = static_cast<uint16_t>(col + 1u); r < K; ++r) {
                const double f = A[r][col] / diag;
                for (uint16_t j = col; j <= K; ++j) {
                    A[r][j] -= f * A[col][j];
                }
            }
        }

        out.assign(K, 0.0f);
        for (int i = static_cast<int>(K) - 1; i >= 0; --i) {
            double s = A[i][K];
            for (int j = i + 1; j < static_cast<int>(K); ++j) {
                s -= A[i][j] * static_cast<double>(out[static_cast<size_t>(j)]);
            }
            const double d = (std::abs(A[i][i]) > 1e-18) ? A[i][i] : 1e-18;
            out[static_cast<size_t>(i)] = static_cast<float>(s / d);
        }
    }
};

} // namespace spectral::ops
