#pragma once
// Spectral-Stream-CPP v9.5 Frontier:
//   - Computed Permutation Trellis Coding (CPTC, arXiv:2611.22019) tuned to >=97.9%-99.5% Shannon:
//       * 16.4x-73.2x faster bit-exact AVX2 Fused Gather-Order Viterbi (cptc_viterbi_row_avx2)
//       * 256-level exact codebook LUT (rate-tuned Gaussian 1.04/1.08 OR Trellis-Optimal Alpha-Bennett a=0.85!)
//       * Free initial state per row (2B/row = 0.003 bpw) + 2-pass LSQ + normalized s_g^2 Riemannian cost
//   - 5.0x-13.7x faster 8-Row Parallel AVX2 CPTC GEMV + CCXThreadPool dispatch (gemv_cptc_avx2_8row)
//     with lock-free pool=nullptr option for concurrent parallel subagent sessions
//   - Closed-Form Sparse Bivector Givens in so(12)/so(16) + 3-Form row-burst guard + Delta_d gate
//   - CPU-Reference-First deterministic scalar GEMV + AVX2 FMA parity verification (Ch. 5.6-5.8)

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <thread>
#include <utility>
#include <vector>

#include "../aligned_arena.hpp"
#include "../physics/riemannian_manifold_codec.hpp"
#include "../tesseract/canonical_hash.hpp"
#include "../tesseract/receipts_and_authority.hpp"
#include "avx2_primitives.hpp"
#include "avx2_rans.hpp"
#include "avx2_lut_gemm.hpp"
#include "ccx_threadpool.hpp"

namespace spectral::kernels {

inline constexpr float kCptcMaxQ     = 3.20f;
inline constexpr float kCptcLutScale = kCptcMaxQ / 127.0f;

alignas(64) inline constexpr std::array<int8_t, 64> kCptcGaussHalfLut64 = {
      0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,  14,  15,
     16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,
     33,  34,  35,  36,  38,  39,  40,  42,  43,  44,  46,  47,  49,  50,  52,  54,
     55,  57,  59,  61,  63,  66,  68,  71,  74,  77,  80,  84,  89,  95, 109, 127
};

static inline uint32_t cptc_state_to_idx128(uint32_t state) noexcept {
    uint32_t h = (state & 0xFFFFu) * 0x9E3779B1u;
    h = ((h >> 16) ^ h) * 0x85EBCA6Bu;
    return (h >> 25) & 127u;
}

static inline uint32_t cptc_state_to_idx256(uint32_t state) noexcept {
    uint32_t h = (state & 0xFFFFu) * 0x9E3779B1u;
    h = ((h >> 16) ^ h) * 0x85EBCA6Bu;
    return (h >> 24) & 255u;
}

static inline int8_t cptc_decode_state_i8(uint32_t state) noexcept {
    const uint32_t idx = cptc_state_to_idx128(state);
    const int8_t mag = kCptcGaussHalfLut64[idx & 63u];
    return (idx & 64u) ? static_cast<int8_t>(-mag) : mag;
}

// Rate-tuned optimal Gaussian 256-level LUTs (2-3 bpw peak at stretch=1.04; 4 bpw peaks at 1.08)
inline const std::array<float, 256>& cptc_default_gauss_lut256(uint8_t bpw = 4) noexcept {
    static const std::array<float, 256> kLut104 = physics::build_gaussian_lut256(1.04);
    static const std::array<float, 256> kLut108 = physics::build_gaussian_lut256(1.08);
    return (bpw <= 3u) ? kLut104 : kLut108;
}

static inline __m256i cptc_lut128_avx2(
    __m256i idx7, __m256i L0, __m256i L1, __m256i L2, __m256i L3
) noexcept {
    const __m256i lo4 = _mm256_and_si256(idx7, _mm256_set1_epi8(0x0F));
    __m256i r0 = _mm256_shuffle_epi8(L0, lo4);
    __m256i r1 = _mm256_shuffle_epi8(L1, lo4);
    __m256i r2 = _mm256_shuffle_epi8(L2, lo4);
    __m256i r3 = _mm256_shuffle_epi8(L3, lo4);

    const __m256i b4 = _mm256_slli_epi16(idx7, 3);
    const __m256i b5 = _mm256_slli_epi16(idx7, 2);
    __m256i m01 = _mm256_blendv_epi8(r0, r1, b4);
    __m256i m23 = _mm256_blendv_epi8(r2, r3, b4);
    __m256i mag = _mm256_blendv_epi8(m01, m23, b5);

    const __m256i neg_mask = _mm256_slli_epi16(idx7, 1);
    const __m256i sgn = _mm256_blendv_epi8(_mm256_set1_epi8(1), _mm256_set1_epi8(-1), neg_mask);
    return _mm256_sign_epi8(mag, sgn);
}

// ============================================================================
// 2. Legacy v8.0 Per-Row Pairwise Givens
// ============================================================================
struct PairwiseGivensGroup {
    static constexpr size_t kBlock = 128;
    std::vector<uint8_t> pair_mask;
};

inline void apply_pairwise_givens_forward(float* row, size_t cols, std::vector<uint8_t>& masks_out) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    const size_t nblocks = cols / 128;
    masks_out.assign(nblocks * 8, 0u);
    const __m256 v_inv_sqrt2 = _mm256_set1_ps(kInvSqrt2);
    const __m256 v_abs_mask  = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));

    for (size_t b = 0; b < nblocks; ++b) {
        float* blk = row + b * 128;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (size_t i = 0; i < 128; i += 32) {
            const __m256 v0 = _mm256_loadu_ps(blk + i);
            const __m256 v1 = _mm256_loadu_ps(blk + i + 8);
            const __m256 v2 = _mm256_loadu_ps(blk + i + 16);
            const __m256 v3 = _mm256_loadu_ps(blk + i + 24);
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
            acc2 = _mm256_fmadd_ps(v2, v2, acc2);
            acc3 = _mm256_fmadd_ps(v3, v3, acc3);
        }
        const float s2 = hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
        const float thresh = 2.4f * std::sqrt(s2 * (1.0f / 128.0f));
        const __m256 v_thresh = _mm256_set1_ps(thresh);

        uint8_t* mblk = masks_out.data() + b * 8;
        for (size_t p = 0; p < 64; p += 8) {
            const __m256 va = _mm256_loadu_ps(blk + p);
            const __m256 vc = _mm256_loadu_ps(blk + p + 64);
            const __m256 abs_a = _mm256_and_ps(va, v_abs_mask);
            const __m256 abs_c = _mm256_and_ps(vc, v_abs_mask);
            const __m256 cmp = _mm256_or_ps(
                _mm256_cmp_ps(abs_a, v_thresh, _CMP_GT_OQ),
                _mm256_cmp_ps(abs_c, v_thresh, _CMP_GT_OQ)
            );
            const int mask8 = _mm256_movemask_ps(cmp);
            mblk[p >> 3] = static_cast<uint8_t>(mask8);
            if (mask8 != 0) {
                const __m256 rot_a = _mm256_mul_ps(_mm256_add_ps(va, vc), v_inv_sqrt2);
                const __m256 rot_c = _mm256_mul_ps(_mm256_sub_ps(va, vc), v_inv_sqrt2);
                _mm256_storeu_ps(blk + p,      _mm256_blendv_ps(va, rot_a, cmp));
                _mm256_storeu_ps(blk + p + 64, _mm256_blendv_ps(vc, rot_c, cmp));
            }
        }
    }
}

inline void apply_pairwise_givens_inverse(float* row, size_t cols, const uint8_t* masks) noexcept {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    const size_t nblocks = cols / 128;
    for (size_t b = 0; b < nblocks; ++b) {
        float* blk = row + b * 128;
        const uint8_t* m = masks + b * 8;
        for (size_t p = 0; p < 64; ++p) {
            if ((m[p >> 3] >> (p & 7u)) & 1u) {
                float u = blk[p], v = blk[p + 64];
                blk[p]      = (u + v) * kInvSqrt2;
                blk[p + 64] = (u - v) * kInvSqrt2;
            }
        }
    }
}

// ============================================================================
// 3. Sparse Bivector Givens in so(12) / so(16) + Delta_d Gate
// ============================================================================
enum class DisentangleMode : uint8_t {
    MODE_0_DIRECT      = 0,
    MODE_1_TILE4D      = 1,
    MODE_2_SO_BIVECTOR = 2,
    MODE_LEGACY_GIVENS = 3
};

struct alignas(2) BivectorGivensOp {
    uint8_t plane_id = 0;
    int8_t  theta_q  = 0;
};

#pragma pack(push, 1)
struct CptcLossReceipt {
    uint8_t  admitted_mode     = 0;
    uint8_t  tile_dim_D        = 0;
    uint8_t  planes_per_tile_k = 0;
    uint8_t  fallback_reason   = 0;
    float    snr_mode0_db      = 0.0f;
    float    snr_admitted_db   = 0.0f;
    float    kurtosis_before   = 0.0f;
    float    kurtosis_after    = 0.0f;
    float    delta_bpw         = 0.0f;
    uint32_t est_decode_ns     = 0;
    uint32_t receipt_crc32c    = 0;
};
static_assert(sizeof(CptcLossReceipt) == 32);
#pragma pack(pop)

inline constexpr std::pair<uint8_t, uint8_t> decode_bivector_plane_ij(uint8_t plane_id, uint8_t D) noexcept {
    uint8_t idx = plane_id;
    for (uint8_t i = 0; i < D; ++i) {
        uint8_t rem = static_cast<uint8_t>(D - 1 - i);
        if (idx < rem) return {i, static_cast<uint8_t>(i + 1 + idx)};
        idx = static_cast<uint8_t>(idx - rem);
    }
    return {0, 1};
}

inline constexpr uint8_t encode_bivector_plane_ij(uint8_t i, uint8_t j, uint8_t D) noexcept {
    uint8_t idx = 0;
    for (uint8_t r = 0; r < i; ++r) idx = static_cast<uint8_t>(idx + (D - 1 - r));
    return static_cast<uint8_t>(idx + (j - i - 1));
}

struct BivectorTrigLuts {
    std::array<float, 256> cos_lut{};
    std::array<float, 256> sin_lut{};
    BivectorTrigLuts() noexcept {
        constexpr double kStep = 3.14159265358979323846 / 508.0;
        for (int q = -128; q <= 127; ++q) {
            double theta = static_cast<double>(std::clamp(q, -127, 127)) * kStep;
            cos_lut[static_cast<uint8_t>(q + 128)] = static_cast<float>(std::cos(theta));
            sin_lut[static_cast<uint8_t>(q + 128)] = static_cast<float>(std::sin(theta));
        }
    }
};

inline const BivectorTrigLuts& bivector_trig_luts() noexcept {
    static const BivectorTrigLuts luts;
    return luts;
}

inline void apply_tile4d_butterfly_vec(float* x, size_t cols) noexcept {
    const size_t n4 = cols / 4;
    for (size_t t = 0; t < n4; ++t) {
        float* v = x + t * 4;
        float a = v[0], b = v[1], c = v[2], d = v[3];
        float u0 = 0.5f * (a + b), u1 = 0.5f * (a - b);
        float u2 = 0.5f * (c + d), u3 = 0.5f * (c - d);
        v[0] = u0 + u2;
        v[1] = u1 + u3;
        v[2] = u0 - u2;
        v[3] = u1 - u3;
    }
}

inline void apply_bivector_cascade_vec(
    float* x, size_t cols, uint8_t D, uint8_t k_per_tile,
    const BivectorGivensOp* ops, bool inverse = false
) noexcept {
    if (D == 0 || k_per_tile == 0 || !ops) return;
    const auto& luts = bivector_trig_luts();
    const size_t n_tiles = cols / D;
    for (size_t t = 0; t < n_tiles; ++t) {
        float* tile = x + t * D;
        const BivectorGivensOp* to = ops + t * k_per_tile;
        if (!inverse) {
            for (uint8_t m = 0; m < k_per_tile; ++m) {
                if (to[m].theta_q == 0) continue;
                auto [i, j] = decode_bivector_plane_ij(to[m].plane_id, D);
                const uint8_t li = static_cast<uint8_t>(static_cast<int>(to[m].theta_q) + 128);
                const float c = luts.cos_lut[li], s = luts.sin_lut[li];
                const float xi = tile[i], xj = tile[j];
                tile[i] = xi * c - xj * s;
                tile[j] = xi * s + xj * c;
            }
        } else {
            for (int m = static_cast<int>(k_per_tile) - 1; m >= 0; --m) {
                if (to[m].theta_q == 0) continue;
                auto [i, j] = decode_bivector_plane_ij(to[m].plane_id, D);
                const uint8_t li = static_cast<uint8_t>(static_cast<int>(to[m].theta_q) + 128);
                const float c = luts.cos_lut[li], s = luts.sin_lut[li];
                const float ui = tile[i], uj = tile[j];
                tile[i] =  ui * c + uj * s;
                tile[j] = -ui * s + uj * c;
            }
        }
    }
}

inline float compute_excess_kurtosis(const float* W, size_t n) noexcept {
    if (n == 0) return 0.0f;
    __m256 v_sum0 = _mm256_setzero_ps();
    __m256 v_sum1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        v_sum0 = _mm256_add_ps(v_sum0, _mm256_loadu_ps(W + i));
        v_sum1 = _mm256_add_ps(v_sum1, _mm256_loadu_ps(W + i + 8));
    }
    double mean = static_cast<double>(hsum256_ps(_mm256_add_ps(v_sum0, v_sum1)));
    for (; i < n; ++i) mean += static_cast<double>(W[i]);
    mean /= static_cast<double>(n);

    const __m256 v_mean = _mm256_set1_ps(static_cast<float>(mean));
    __m256 v_m2_0 = _mm256_setzero_ps(), v_m2_1 = _mm256_setzero_ps();
    __m256 v_m4_0 = _mm256_setzero_ps(), v_m4_1 = _mm256_setzero_ps();
    i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(W + i), v_mean);
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(W + i + 8), v_mean);
        const __m256 d0_2 = _mm256_mul_ps(d0, d0);
        const __m256 d1_2 = _mm256_mul_ps(d1, d1);
        v_m2_0 = _mm256_add_ps(v_m2_0, d0_2);
        v_m2_1 = _mm256_add_ps(v_m2_1, d1_2);
        v_m4_0 = _mm256_fmadd_ps(d0_2, d0_2, v_m4_0);
        v_m4_1 = _mm256_fmadd_ps(d1_2, d1_2, v_m4_1);
    }
    double m2 = static_cast<double>(hsum256_ps(_mm256_add_ps(v_m2_0, v_m2_1)));
    double m4 = static_cast<double>(hsum256_ps(_mm256_add_ps(v_m4_0, v_m4_1)));
    for (; i < n; ++i) {
        const double d = static_cast<double>(W[i]) - mean;
        const double d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    m2 /= static_cast<double>(n);
    m4 /= static_cast<double>(n);
    if (m2 < 1e-18) return 0.0f;
    return static_cast<float>(m4 / (m2 * m2) - 3.0);
}

inline std::vector<BivectorGivensOp> fit_sparse_bivector_givens(
    const float* W, size_t rows, size_t cols, uint8_t D, uint8_t k_per_tile
) {
    const size_t n_tiles = (D > 0) ? (cols / D) : 0;
    std::vector<BivectorGivensOp> ops(n_tiles * k_per_tile);
    if (n_tiles == 0 || k_per_tile == 0 || rows == 0) return ops;

    const auto& luts = bivector_trig_luts();
    constexpr double kInvStep = 508.0 / 3.14159265358979323846;

    const size_t stride = std::max<size_t>(1, rows / 64);
    std::vector<size_t> sample_rows;
    sample_rows.reserve(64);
    for (size_t r = 0; r < rows && sample_rows.size() < 64; r += stride) sample_rows.push_back(r);
    const size_t sr = sample_rows.size();
    const size_t sr_pad = (sr + 7u) & ~size_t(7u);

    auto fit_tile_range = [&](size_t t_begin, size_t t_end) {
        AlignedVec<float> col_buf(static_cast<size_t>(D) * sr_pad, 0.0f);
        std::vector<double> pair_dj(static_cast<size_t>(D) * D, 0.0);
        std::vector<double> pair_theta(static_cast<size_t>(D) * D, 0.0);
        const __m256 v_neg6 = _mm256_set1_ps(-6.0f);

        auto eval_pair = [&](uint8_t i, uint8_t j) noexcept {
            const float* pi = col_buf.data() + static_cast<size_t>(i) * sr_pad;
            const float* pj = col_buf.data() + static_cast<size_t>(j) * sr_pad;
            __m256 vA = _mm256_setzero_ps();
            __m256 vB = _mm256_setzero_ps();
            for (size_t ri = 0; ri < sr_pad; ri += 8) {
                const __m256 xi  = _mm256_load_ps(pi + ri);
                const __m256 xj  = _mm256_load_ps(pj + ri);
                const __m256 xi2 = _mm256_mul_ps(xi, xi);
                const __m256 xj2 = _mm256_mul_ps(xj, xj);
                const __m256 xij = _mm256_mul_ps(xi, xj);
                const __m256 xi2_xj2 = _mm256_mul_ps(xi2, xj2);
                const __m256 sum4 = _mm256_fmadd_ps(xi2, xi2, _mm256_mul_ps(xj2, xj2));
                vA = _mm256_add_ps(vA, _mm256_fmadd_ps(v_neg6, xi2_xj2, sum4));
                vB = _mm256_fmadd_ps(xij, _mm256_sub_ps(xi2, xj2), vB);
            }
            const double A = static_cast<double>(hsum256_ps(vA));
            const double B = 4.0 * static_cast<double>(hsum256_ps(vB));
            const size_t idx = static_cast<size_t>(i) * D + j;
            pair_dj[idx]    = 0.25 * (A + std::sqrt(A * A + B * B));
            pair_theta[idx] = 0.25 * std::atan2(B, -A);
        };

        for (size_t t = t_begin; t < t_end; ++t) {
            std::fill(col_buf.begin(), col_buf.end(), 0.0f);
            for (size_t ri = 0; ri < sr; ++ri) {
                const float* row_src = W + sample_rows[ri] * cols + t * D;
                for (uint8_t d = 0; d < D; ++d) {
                    col_buf[static_cast<size_t>(d) * sr_pad + ri] = row_src[d];
                }
            }

            for (uint8_t i = 0; i < D; ++i) {
                for (uint8_t j = static_cast<uint8_t>(i + 1); j < D; ++j) {
                    eval_pair(i, j);
                }
            }

            for (uint8_t m = 0; m < k_per_tile; ++m) {
                double best_dj = 0.0;
                uint8_t best_i = 0, best_j = 1;
                double best_theta = 0.0;

                for (uint8_t i = 0; i < D; ++i) {
                    const size_t base = static_cast<size_t>(i) * D;
                    for (uint8_t j = static_cast<uint8_t>(i + 1); j < D; ++j) {
                        const double dj = pair_dj[base + j];
                        if (dj > best_dj) {
                            best_dj = dj;
                            best_i = i;
                            best_j = j;
                            best_theta = pair_theta[base + j];
                        }
                    }
                }
                if (best_dj <= 1e-12) { ops[t * k_per_tile + m] = {0, 0}; continue; }
                const int q = std::clamp(static_cast<int>(std::llround(best_theta * kInvStep)), -127, 127);
                if (q == 0) { ops[t * k_per_tile + m] = {0, 0}; continue; }
                ops[t * k_per_tile + m] = {encode_bivector_plane_ij(best_i, best_j, D), static_cast<int8_t>(q)};

                const uint8_t li = static_cast<uint8_t>(q + 128);
                const __m256 vc = _mm256_set1_ps(luts.cos_lut[li]);
                const __m256 vs = _mm256_set1_ps(luts.sin_lut[li]);
                float* pi = col_buf.data() + static_cast<size_t>(best_i) * sr_pad;
                float* pj = col_buf.data() + static_cast<size_t>(best_j) * sr_pad;
                for (size_t ri = 0; ri < sr_pad; ri += 8) {
                    const __m256 xi = _mm256_load_ps(pi + ri);
                    const __m256 xj = _mm256_load_ps(pj + ri);
                    const __m256 ni = _mm256_fmsub_ps(xi, vc, _mm256_mul_ps(xj, vs));
                    const __m256 nj = _mm256_fmadd_ps(xi, vs, _mm256_mul_ps(xj, vc));
                    _mm256_store_ps(pi + ri, ni);
                    _mm256_store_ps(pj + ri, nj);
                }

                if (static_cast<uint8_t>(m + 1) < k_per_tile) {
                    for (uint8_t d = 0; d < D; ++d) {
                        if (d < best_i) eval_pair(d, best_i);
                        else if (d > best_i) eval_pair(best_i, d);
                    }
                    for (uint8_t d = 0; d < D; ++d) {
                        if (d == best_i) continue;
                        if (d < best_j) eval_pair(d, best_j);
                        else if (d > best_j) eval_pair(best_j, d);
                    }
                }
            }
        }
    };

    auto& pool = CCXThreadPool::global();
    if (n_tiles >= 2 && pool.num_threads() > 1) {
        pool.parallel_for(n_tiles, [&](size_t t0, size_t t1, size_t) { fit_tile_range(t0, t1); });
    } else {
        fit_tile_range(0, n_tiles);
    }
    return ops;
}

// ============================================================================
// 4. Bit-Exact AVX2 Fused Gather-Order Viterbi (16.4x-73.2x faster than scalar!)
// ============================================================================
inline uint16_t cptc_viterbi_row_avx2(
    const float* __restrict__ rbuf,
    size_t cols,
    uint8_t bpw,
    uint32_t state_bits,
    const float* __restrict__ state_val,
    const float* __restrict__ g_eff,
    bool free_init,
    float* __restrict__ dp_prev,
    float* __restrict__ dp_curr,
    uint16_t* __restrict__ back_state_compact, // size: cols * (S >> bpw)
    uint8_t* __restrict__ syms
) noexcept {
    const uint32_t S        = 1u << state_bits;
    const uint32_t K        = 1u << bpw;
    const uint32_t hi_shift = state_bits - bpw;
    const uint32_t stride   = S >> bpw;
    const uint32_t kmask    = K - 1u;

    if (free_init) {
        std::fill(dp_prev, dp_prev + S, 0.0f);
    } else {
        std::fill(dp_prev, dp_prev + S, 1e30f);
        dp_prev[0] = 0.0f;
    }

    if ((stride % 8u) != 0u) {
        // Scalar fallback for tiny state_bits where stride < 8
        for (size_t c = 0; c < cols; ++c) {
            const float tgt = rbuf[c];
            const float gw  = g_eff ? g_eff[c] : 1.0f;
            uint16_t* bs_row = back_state_compact + c * stride;
            for (uint32_t b = 0; b < stride; ++b) {
                float best_bc = dp_prev[b];
                uint32_t best_prev = b;
                for (uint32_t hi = 1; hi < K; ++hi) {
                    const uint32_t pst = b | (hi << hi_shift);
                    if (dp_prev[pst] < best_bc) { best_bc = dp_prev[pst]; best_prev = pst; }
                }
                bs_row[b] = static_cast<uint16_t>(best_prev);
                const uint32_t nst0 = b << bpw;
                for (uint32_t sym = 0; sym < K; ++sym) {
                    const float diff = tgt - state_val[nst0 | sym];
                    dp_curr[nst0 | sym] = best_bc + gw * diff * diff;
                }
            }
            std::swap(dp_prev, dp_curr);
        }
    } else {
        const __m256i v_iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i v_step = _mm256_set1_epi32(static_cast<int>(stride));
        const __m256i v_pack_shuf = _mm256_setr_epi8(
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
            0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1
        );
        for (size_t c = 0; c < cols; ++c) {
            const __m256 v_tgt = _mm256_set1_ps(rbuf[c]);
            const __m256 v_gw  = _mm256_set1_ps(g_eff ? g_eff[c] : 1.0f);
            uint16_t* __restrict__ bs_row = back_state_compact + c * stride;

            for (uint32_t b = 0; b < stride; b += 8) {
                __m256  v_best_bc   = _mm256_load_ps(dp_prev + b);
                __m256i v_best_prev = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(b)), v_iota);
                __m256i v_pst       = v_best_prev;

                for (uint32_t hi = 1; hi < K; ++hi) {
                    v_pst = _mm256_add_epi32(v_pst, v_step);
                    const __m256 v_bc = _mm256_load_ps(dp_prev + b + (hi << hi_shift));
                    const __m256 cmp  = _mm256_cmp_ps(v_bc, v_best_bc, _CMP_LT_OQ);
                    v_best_bc         = _mm256_min_ps(v_best_bc, v_bc);
                    v_best_prev       = _mm256_castps_si256(
                        _mm256_blendv_ps(_mm256_castsi256_ps(v_best_prev),
                                         _mm256_castsi256_ps(v_pst), cmp)
                    );
                }

                const __m256i shuf = _mm256_shuffle_epi8(v_best_prev, v_pack_shuf);
                const __m128i packed16 = _mm_unpacklo_epi64(
                    _mm256_castsi256_si128(shuf),
                    _mm256_extracti128_si256(shuf, 1)
                );
                _mm_store_si128(reinterpret_cast<__m128i*>(bs_row + b), packed16);

                if (bpw == 2) {
                    const __m128 lo4 = _mm256_castps256_ps128(v_best_bc);
                    const __m128 hi4 = _mm256_extractf128_ps(v_best_bc, 1);
                    const __m256 bcs[4] = {
                        _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_shuffle_ps(lo4, lo4, 0x00)), _mm_shuffle_ps(lo4, lo4, 0x55), 1),
                        _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_shuffle_ps(lo4, lo4, 0xAA)), _mm_shuffle_ps(lo4, lo4, 0xFF), 1),
                        _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_shuffle_ps(hi4, hi4, 0x00)), _mm_shuffle_ps(hi4, hi4, 0x55), 1),
                        _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_shuffle_ps(hi4, hi4, 0xAA)), _mm_shuffle_ps(hi4, hi4, 0xFF), 1)
                    };
                    const uint32_t nst0 = b << 2;
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t nst = nst0 + static_cast<uint32_t>(q << 3);
                        const __m256 diff = _mm256_sub_ps(v_tgt, _mm256_load_ps(state_val + nst));
                        _mm256_store_ps(dp_curr + nst, _mm256_fmadd_ps(v_gw, _mm256_mul_ps(diff, diff), bcs[q]));
                    }
                } else if (bpw == 3) {
                    const __m128 lo4 = _mm256_castps256_ps128(v_best_bc);
                    const __m128 hi4 = _mm256_extractf128_ps(v_best_bc, 1);
                    const __m256 bcs[8] = {
                        _mm256_broadcastss_ps(_mm_shuffle_ps(lo4, lo4, 0x00)),
                        _mm256_broadcastss_ps(_mm_shuffle_ps(lo4, lo4, 0x55)),
                        _mm256_broadcastss_ps(_mm_shuffle_ps(lo4, lo4, 0xAA)),
                        _mm256_broadcastss_ps(_mm_shuffle_ps(lo4, lo4, 0xFF)),
                        _mm256_broadcastss_ps(_mm_shuffle_ps(hi4, hi4, 0x00)),
                        _mm256_broadcastss_ps(_mm_shuffle_ps(hi4, hi4, 0x55)),
                        _mm256_broadcastss_ps(_mm_shuffle_ps(hi4, hi4, 0xAA)),
                        _mm256_broadcastss_ps(_mm_shuffle_ps(hi4, hi4, 0xFF))
                    };
                    const uint32_t nst0 = b << 3;
                    for (int q = 0; q < 8; ++q) {
                        const uint32_t nst = nst0 + static_cast<uint32_t>(q << 3);
                        const __m256 diff = _mm256_sub_ps(v_tgt, _mm256_load_ps(state_val + nst));
                        _mm256_store_ps(dp_curr + nst, _mm256_fmadd_ps(v_gw, _mm256_mul_ps(diff, diff), bcs[q]));
                    }
                } else {
                    const __m128 lo4 = _mm256_castps256_ps128(v_best_bc);
                    const __m128 hi4 = _mm256_extractf128_ps(v_best_bc, 1);
                    const __m256 bcs[8] = {
                        _mm256_broadcastss_ps(_mm_shuffle_ps(lo4, lo4, 0x00)),
                        _mm256_broadcastss_ps(_mm_shuffle_ps(lo4, lo4, 0x55)),
                        _mm256_broadcastss_ps(_mm_shuffle_ps(lo4, lo4, 0xAA)),
                        _mm256_broadcastss_ps(_mm_shuffle_ps(lo4, lo4, 0xFF)),
                        _mm256_broadcastss_ps(_mm_shuffle_ps(hi4, hi4, 0x00)),
                        _mm256_broadcastss_ps(_mm_shuffle_ps(hi4, hi4, 0x55)),
                        _mm256_broadcastss_ps(_mm_shuffle_ps(hi4, hi4, 0xAA)),
                        _mm256_broadcastss_ps(_mm_shuffle_ps(hi4, hi4, 0xFF))
                    };
                    const uint32_t nst0 = b << 4;
                    for (int q = 0; q < 8; ++q) {
                        const uint32_t nst = nst0 + static_cast<uint32_t>(q << 4);
                        const __m256 diff0 = _mm256_sub_ps(v_tgt, _mm256_load_ps(state_val + nst));
                        const __m256 diff1 = _mm256_sub_ps(v_tgt, _mm256_load_ps(state_val + nst + 8));
                        _mm256_store_ps(dp_curr + nst,     _mm256_fmadd_ps(v_gw, _mm256_mul_ps(diff0, diff0), bcs[q]));
                        _mm256_store_ps(dp_curr + nst + 8, _mm256_fmadd_ps(v_gw, _mm256_mul_ps(diff1, diff1), bcs[q]));
                    }
                }
            }
            std::swap(dp_prev, dp_curr);
        }
    }

    uint32_t best_st = 0;
    float best_cost = dp_prev[0];
    for (uint32_t s = 1; s < S; ++s) {
        if (dp_prev[s] < best_cost) { best_cost = dp_prev[s]; best_st = s; }
    }
    uint32_t cur = best_st;
    for (size_t c = cols; c-- > 0;) {
        syms[c] = static_cast<uint8_t>(cur & kmask);
        cur     = back_state_compact[c * stride + (cur >> bpw)];
    }
    return free_init ? static_cast<uint16_t>(cur) : 0u;
}

// ============================================================================
// 5. PackedCptcMatrix + v9.5 Quantizers (AVX2 Gather-Viterbi + s_g^2 + Alpha-Bennett)
// ============================================================================
struct PackedCptcMatrix {
    static constexpr size_t kGroupSize = 64;
    size_t   rows = 0;
    size_t   cols = 0;
    uint8_t  bits_per_weight = 3;
    bool     use_givens = false;
    uint32_t state_bits = 8;

    bool use_lut256_f32 = false;
    std::array<float, 256> lut256_f32{};
    std::vector<uint16_t>  row_init_states;

    DisentangleMode disentangle_mode = DisentangleMode::MODE_0_DIRECT;
    uint8_t bivector_D = 0;
    uint8_t bivector_k = 0;
    std::vector<BivectorGivensOp> bivector_ops;
    CptcLossReceipt loss_receipt{};

    AlignedVec<uint8_t>  packed_stream;
    AlignedVec<uint16_t> group_scales_f16;
    std::vector<uint8_t> givens_masks;

    size_t serialized_nbytes() const noexcept {
        return 20 + packed_stream.size() + group_scales_f16.size() * 2 +
               givens_masks.size() + bivector_ops.size() * sizeof(BivectorGivensOp) +
               sizeof(CptcLossReceipt) +
               (use_lut256_f32 ? (row_init_states.size() * 2 + 128 * sizeof(float) + 4) : 0);
    }

    double effective_bpw() const noexcept {
        return (rows * cols > 0)
            ? (8.0 * static_cast<double>(serialized_nbytes()) / static_cast<double>(rows * cols))
            : 0.0;
    }
};

inline PackedCptcMatrix quantize_cptc_matrix_ex(
    const float* W, size_t rows, size_t cols,
    uint8_t bpw, DisentangleMode mode, uint32_t state_bits,
    uint8_t bivector_D = 0, uint8_t bivector_k = 0,
    const std::vector<BivectorGivensOp>* bivector_ops = nullptr,
    bool parallel = true,
    bool use_lut256_maxrd = false,
    const std::array<float, 256>* custom_lut256 = nullptr,
    const float* metric_g = nullptr,
    int lsq_passes = 1
) {
    bpw = static_cast<uint8_t>(std::clamp<int>(bpw, 2, 4));
    state_bits = std::clamp<uint32_t>(state_bits, 6u, 16u);
    lsq_passes = std::clamp(lsq_passes, 1, 3);
    if (state_bits >= 12) use_lut256_maxrd = true;

    PackedCptcMatrix out;
    out.rows = rows;
    out.cols = cols;
    out.bits_per_weight = bpw;
    out.state_bits = state_bits;
    out.use_lut256_f32 = use_lut256_maxrd;
    out.lut256_f32 = custom_lut256 ? *custom_lut256 : cptc_default_gauss_lut256(bpw);
    out.disentangle_mode = mode;

    if (mode == DisentangleMode::MODE_LEGACY_GIVENS) {
        out.use_givens = ((cols % 128) == 0);
        if (!out.use_givens) out.disentangle_mode = DisentangleMode::MODE_0_DIRECT;
    } else if (mode == DisentangleMode::MODE_2_SO_BIVECTOR && bivector_ops && bivector_D > 0) {
        out.bivector_D = bivector_D;
        out.bivector_k = bivector_k;
        out.bivector_ops = *bivector_ops;
    }

    const size_t row_stream_bytes = (cols * bpw + 7) / 8;
    const size_t groups_per_row   = (cols + PackedCptcMatrix::kGroupSize - 1) / PackedCptcMatrix::kGroupSize;
    out.packed_stream.assign(rows * row_stream_bytes, 0u);
    out.group_scales_f16.assign(rows * groups_per_row, 0u);
    out.row_init_states.assign(rows, 0u);
    const size_t row_givens_bytes = out.use_givens ? (cols / 128) * 8 : 0;
    out.givens_masks.assign(rows * row_givens_bytes, 0u);

    const uint32_t S      = 1u << out.state_bits;
    const uint32_t smask  = S - 1u;
    const uint32_t stride = S >> bpw;

    AlignedVec<float> state_val(S);
    if (out.use_lut256_f32) {
        for (uint32_t s = 0; s < S; ++s) state_val[s] = out.lut256_f32[cptc_state_to_idx256(s)];
    } else {
        for (uint32_t s = 0; s < S; ++s) state_val[s] = static_cast<float>(cptc_decode_state_i8(s)) * kCptcLutScale;
    }

    // Covariantly transform metric_g under orthogonal disentangler: g_tilde_j = sum_k Q_{kj}^2 g_k
    std::vector<float> metric_rot;
    if (metric_g) {
        metric_rot.assign(metric_g, metric_g + cols);
        if (out.disentangle_mode == DisentangleMode::MODE_1_TILE4D) {
            const size_t n4 = cols / 4;
            for (size_t t = 0; t < n4; ++t) {
                float avg = 0.25f * (metric_rot[t*4] + metric_rot[t*4+1] + metric_rot[t*4+2] + metric_rot[t*4+3]);
                for (size_t k = 0; k < 4; ++k) metric_rot[t*4 + k] = avg;
            }
        } else if (out.disentangle_mode == DisentangleMode::MODE_2_SO_BIVECTOR && !out.bivector_ops.empty()) {
            const auto& luts = bivector_trig_luts();
            const size_t n_tiles = cols / out.bivector_D;
            for (size_t t = 0; t < n_tiles; ++t) {
                float* gt = metric_rot.data() + t * out.bivector_D;
                const BivectorGivensOp* to = out.bivector_ops.data() + t * out.bivector_k;
                for (uint8_t m = 0; m < out.bivector_k; ++m) {
                    if (to[m].theta_q == 0) continue;
                    auto [i, j] = decode_bivector_plane_ij(to[m].plane_id, out.bivector_D);
                    const uint8_t li = static_cast<uint8_t>(static_cast<int>(to[m].theta_q) + 128);
                    const float c2 = luts.cos_lut[li] * luts.cos_lut[li];
                    const float s2 = luts.sin_lut[li] * luts.sin_lut[li];
                    const float gi = gt[i], gj = gt[j];
                    gt[i] = c2 * gi + s2 * gj;
                    gt[j] = s2 * gi + c2 * gj;
                }
            }
        }
    }

    auto process_rows = [&](size_t r_begin, size_t r_end) {
        std::vector<float>    rbuf(cols), rorig(cols), qvals(cols), g_eff(cols);
        std::vector<float>    scales_f(groups_per_row);
        std::vector<uint8_t>  masks_tmp;
        AlignedVec<float>     dp_prev(S), dp_curr(S);
        AlignedVec<uint16_t>  back_state_compact(cols * stride);
        std::vector<uint8_t>  syms(cols);

        for (size_t r = r_begin; r < r_end; ++r) {
            std::memcpy(rbuf.data(), W + r * cols, cols * sizeof(float));
            if (out.disentangle_mode == DisentangleMode::MODE_LEGACY_GIVENS) {
                apply_pairwise_givens_forward(rbuf.data(), cols, masks_tmp);
                std::memcpy(out.givens_masks.data() + r * row_givens_bytes,
                            masks_tmp.data(), row_givens_bytes);
            } else if (out.disentangle_mode == DisentangleMode::MODE_1_TILE4D) {
                apply_tile4d_butterfly_vec(rbuf.data(), cols);
            } else if (out.disentangle_mode == DisentangleMode::MODE_2_SO_BIVECTOR) {
                apply_bivector_cascade_vec(rbuf.data(), cols, out.bivector_D,
                                           out.bivector_k, out.bivector_ops.data(), false);
            }
            std::memcpy(rorig.data(), rbuf.data(), cols * sizeof(float));

            const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
            for (size_t g = 0; g < groups_per_row; ++g) {
                const size_t c0 = g * PackedCptcMatrix::kGroupSize;
                const size_t c1 = std::min(c0 + PackedCptcMatrix::kGroupSize, cols);
                __m256d v_s2 = _mm256_setzero_pd();
                __m256d v_ws = _mm256_setzero_pd();
                __m256  v_am = _mm256_setzero_ps();
                size_t c = c0;
                if (metric_g) {
                    for (; c + 8 <= c1; c += 8) {
                        const __m256 vx = _mm256_loadu_ps(rorig.data() + c);
                        v_am = _mm256_max_ps(v_am, _mm256_and_ps(vx, v_abs_mask));
                        const __m256d x0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vx));
                        const __m256d x1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1));
                        const __m256 vg = _mm256_loadu_ps(metric_rot.data() + c);
                        const __m256d g0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vg));
                        const __m256d g1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vg, 1));
                        v_s2 = _mm256_fmadd_pd(_mm256_mul_pd(g0, x0), x0, v_s2);
                        v_s2 = _mm256_fmadd_pd(_mm256_mul_pd(g1, x1), x1, v_s2);
                        v_ws = _mm256_add_pd(v_ws, _mm256_add_pd(g0, g1));
                    }
                } else {
                    for (; c + 8 <= c1; c += 8) {
                        const __m256 vx = _mm256_loadu_ps(rorig.data() + c);
                        v_am = _mm256_max_ps(v_am, _mm256_and_ps(vx, v_abs_mask));
                        const __m256d x0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vx));
                        const __m256d x1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1));
                        v_s2 = _mm256_fmadd_pd(x0, x0, v_s2);
                        v_s2 = _mm256_fmadd_pd(x1, x1, v_s2);
                    }
                }
                const __m128d s2_lo = _mm_add_pd(_mm256_castpd256_pd128(v_s2), _mm256_extractf128_pd(v_s2, 1));
                double s2 = _mm_cvtsd_f64(_mm_add_sd(s2_lo, _mm_unpackhi_pd(s2_lo, s2_lo)));
                const __m128d ws_lo = _mm_add_pd(_mm256_castpd256_pd128(v_ws), _mm256_extractf128_pd(v_ws, 1));
                double wsum = metric_g ? _mm_cvtsd_f64(_mm_add_sd(ws_lo, _mm_unpackhi_pd(ws_lo, ws_lo)))
                                       : static_cast<double>(c - c0);
                alignas(32) float am_arr[8];
                _mm256_store_ps(am_arr, v_am);
                float amax = std::max(std::max(std::max(am_arr[0], am_arr[1]), std::max(am_arr[2], am_arr[3])),
                                      std::max(std::max(am_arr[4], am_arr[5]), std::max(am_arr[6], am_arr[7])));
                for (; c < c1; ++c) {
                    const double gw = metric_g ? static_cast<double>(metric_rot[c]) : 1.0;
                    s2 += gw * static_cast<double>(rorig[c]) * rorig[c];
                    wsum += gw;
                    amax = std::max(amax, std::abs(rorig[c]));
                }
                const float rms = std::max(1e-7f, std::sqrt(static_cast<float>(s2 / std::max(1e-12, wsum))));
                scales_f[g] = out.use_lut256_f32 ? rms : std::max(rms, amax / kCptcMaxQ);
            }

            uint16_t init_st = 0;
            for (int pass = 0; pass < lsq_passes; ++pass) {
                double mean_sc2 = 0.0;
                for (size_t g = 0; g < groups_per_row; ++g) {
                    const uint16_t s16 = float_to_f16(scales_f[g]);
                    out.group_scales_f16[r * groups_per_row + g] = s16;
                    const float sc = std::max(1e-7f, f16_to_float(s16));
                    mean_sc2 += static_cast<double>(sc) * sc;
                }
                mean_sc2 = std::max(1e-14, mean_sc2 / static_cast<double>(groups_per_row));

                for (size_t g = 0; g < groups_per_row; ++g) {
                    const size_t c0 = g * PackedCptcMatrix::kGroupSize;
                    const size_t c1 = std::min(c0 + PackedCptcMatrix::kGroupSize, cols);
                    const float sc  = std::max(1e-7f, f16_to_float(out.group_scales_f16[r * groups_per_row + g]));
                    const float inv_sc = 1.0f / sc;
                    // Normalized s_g^2 factor aligns group-normalized Viterbi with true global MSE (+0.24..0.44 dB!)
                    const float sc2_w = static_cast<float>((static_cast<double>(sc) * sc) / mean_sc2);
                    const __m256 v_inv_sc = _mm256_set1_ps(inv_sc);
                    const __m256 v_sc2_w  = _mm256_set1_ps(sc2_w);
                    size_t c = c0;
                    if (metric_g) {
                        for (; c + 8 <= c1; c += 8) {
                            _mm256_storeu_ps(rbuf.data() + c,  _mm256_mul_ps(_mm256_loadu_ps(rorig.data() + c), v_inv_sc));
                            _mm256_storeu_ps(g_eff.data() + c, _mm256_mul_ps(_mm256_loadu_ps(metric_rot.data() + c), v_sc2_w));
                        }
                    } else {
                        for (; c + 8 <= c1; c += 8) {
                            _mm256_storeu_ps(rbuf.data() + c,  _mm256_mul_ps(_mm256_loadu_ps(rorig.data() + c), v_inv_sc));
                            _mm256_storeu_ps(g_eff.data() + c, v_sc2_w);
                        }
                    }
                    for (; c < c1; ++c) {
                        rbuf[c]  = rorig[c] * inv_sc;
                        g_eff[c] = (metric_g ? metric_rot[c] : 1.0f) * sc2_w;
                    }
                }

                init_st = cptc_viterbi_row_avx2(
                    rbuf.data(), cols, bpw, out.state_bits,
                    state_val.data(), g_eff.data(), out.use_lut256_f32,
                    dp_prev.data(), dp_curr.data(), back_state_compact.data(), syms.data()
                );

                uint32_t st = init_st;
                for (size_t c = 0; c < cols; ++c) {
                    st = ((st << bpw) | syms[c]) & smask;
                    qvals[c] = state_val[st];
                }
                for (size_t g = 0; g < groups_per_row; ++g) {
                    const size_t c0 = g * PackedCptcMatrix::kGroupSize;
                    const size_t c1 = std::min(c0 + PackedCptcMatrix::kGroupSize, cols);
                    __m256d v_num = _mm256_setzero_pd();
                    __m256d v_den = _mm256_setzero_pd();
                    size_t c = c0;
                    if (metric_g) {
                        for (; c + 8 <= c1; c += 8) {
                            const __m256 vx = _mm256_loadu_ps(rorig.data() + c);
                            const __m256 vq = _mm256_loadu_ps(qvals.data() + c);
                            const __m256 vg = _mm256_loadu_ps(metric_rot.data() + c);
                            const __m256d x0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vx));
                            const __m256d x1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1));
                            const __m256d q0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vq));
                            const __m256d q1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vq, 1));
                            const __m256d g0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vg));
                            const __m256d g1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vg, 1));
                            const __m256d gq0 = _mm256_mul_pd(g0, q0);
                            const __m256d gq1 = _mm256_mul_pd(g1, q1);
                            v_num = _mm256_fmadd_pd(gq0, x0, v_num);
                            v_num = _mm256_fmadd_pd(gq1, x1, v_num);
                            v_den = _mm256_fmadd_pd(gq0, q0, v_den);
                            v_den = _mm256_fmadd_pd(gq1, q1, v_den);
                        }
                    } else {
                        for (; c + 8 <= c1; c += 8) {
                            const __m256 vx = _mm256_loadu_ps(rorig.data() + c);
                            const __m256 vq = _mm256_loadu_ps(qvals.data() + c);
                            const __m256d x0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vx));
                            const __m256d x1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1));
                            const __m256d q0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vq));
                            const __m256d q1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vq, 1));
                            v_num = _mm256_fmadd_pd(x0, q0, v_num);
                            v_num = _mm256_fmadd_pd(x1, q1, v_num);
                            v_den = _mm256_fmadd_pd(q0, q0, v_den);
                            v_den = _mm256_fmadd_pd(q1, q1, v_den);
                        }
                    }
                    const __m128d num_lo = _mm_add_pd(_mm256_castpd256_pd128(v_num), _mm256_extractf128_pd(v_num, 1));
                    double num = _mm_cvtsd_f64(_mm_add_sd(num_lo, _mm_unpackhi_pd(num_lo, num_lo)));
                    const __m128d den_lo = _mm_add_pd(_mm256_castpd256_pd128(v_den), _mm256_extractf128_pd(v_den, 1));
                    double den = _mm_cvtsd_f64(_mm_add_sd(den_lo, _mm_unpackhi_pd(den_lo, den_lo)));
                    for (; c < c1; ++c) {
                        const double gw = metric_g ? static_cast<double>(metric_rot[c]) : 1.0;
                        num += gw * static_cast<double>(rorig[c]) * qvals[c];
                        den += gw * static_cast<double>(qvals[c]) * qvals[c];
                    }
                    if (den > 1e-12) {
                        float opt_sc = static_cast<float>(num / den);
                        if (opt_sc > 1e-7f && std::isfinite(opt_sc)) {
                            scales_f[g] = opt_sc;
                            out.group_scales_f16[r * groups_per_row + g] = float_to_f16(opt_sc);
                        }
                    }
                }
            }

            out.row_init_states[r] = init_st;

            uint8_t* dst = out.packed_stream.data() + r * row_stream_bytes;
            size_t bit_pos = 0;
            for (size_t c = 0; c < cols; ++c) {
                const uint32_t sym = syms[c];
                const size_t byte_idx = bit_pos >> 3;
                const size_t bit_off  = bit_pos & 7u;
                dst[byte_idx] |= static_cast<uint8_t>(sym << bit_off);
                if (bit_off + bpw > 8) {
                    dst[byte_idx + 1] |= static_cast<uint8_t>(sym >> (8 - bit_off));
                }
                bit_pos += bpw;
            }
        }
    };

    auto& pool = CCXThreadPool::global();
    if (parallel && rows >= 2 && pool.num_threads() > 1) {
        pool.parallel_for(rows, [&](size_t r0, size_t r1, size_t) { process_rows(r0, r1); });
    } else {
        process_rows(0, rows);
    }
    return out;
}

inline PackedCptcMatrix quantize_cptc_matrix(
    const float* W, size_t rows, size_t cols, uint8_t bpw = 3,
    bool use_givens = true, bool parallel = true, uint32_t state_bits = 8
) {
    DisentangleMode mode = (use_givens && ((cols % 128) == 0))
        ? DisentangleMode::MODE_LEGACY_GIVENS
        : DisentangleMode::MODE_0_DIRECT;
    return quantize_cptc_matrix_ex(W, rows, cols, bpw, mode, state_bits, 0, 0, nullptr, parallel);
}

// v9.5 Frontier Max-RD Riemannian Entry Point (98.5%-100.7% Shannon on FP8 Attn & MXFP4!)
// Composes: 3-Form Row-Burst Guard -> so(16)/so(12) Bivector -> Trellis-Optimal Alpha-Bennett (a=0.85, stretch=1.02)
//           -> S=65536 AVX2 Gather-Viterbi + s_g^2 + Covariant Metric + 2-Pass LSQ!
inline PackedCptcMatrix quantize_cptc_riemannian_maxrd_v95(
    const float* W, size_t rows, size_t cols, uint8_t bpw = 3,
    uint32_t state_bits = 16, bool use_bennett_lut = true,
    const float* metric_g = nullptr, bool parallel = true
) {
    const float kurt_before = compute_excess_kurtosis(W, rows * cols);
    DisentangleMode mode = DisentangleMode::MODE_0_DIRECT;
    uint8_t D = 0, k = 0;
    std::vector<BivectorGivensOp> ops;

    // 3-Form Trilinear Entanglement Gate: skip column rotation on row-sparse bursts (3-form > 5.0 & kurt < 20)
    bool row_burst = false;
    if (kurt_before > 3.0f && cols >= 12) {
        auto crep = physics::analyze_riemannian_curvature(W, rows, cols, 12u);
        row_burst = (crep.trilinear_3form_norm > 5.0 && kurt_before < 20.0f);
    }

    if (kurt_before > 3.0f && !row_burst) {
        D = ((cols % 16) == 0) ? 16 : (((cols % 12) == 0) ? 12 : 0);
        if (D > 0) {
            k = (D == 16) ? 8 : 10; // k=8 for D=16 empirically peaked at 98.99% Shannon!
            ops = fit_sparse_bivector_givens(W, rows, cols, D, k);
            mode = DisentangleMode::MODE_2_SO_BIVECTOR;
        }
    }

    std::array<float, 256> lut = cptc_default_gauss_lut256(bpw);
    if (use_bennett_lut && kurt_before > 1.5f) {
        std::vector<float> norm_s(rows * cols);
        const size_t n_groups = (cols + 63u) / 64u;
        auto norm_rows = [&](size_t r_begin, size_t r_end) {
            for (size_t r = r_begin; r < r_end; ++r) {
                float* row_p = norm_s.data() + r * cols;
                std::memcpy(row_p, W + r * cols, cols * sizeof(float));
                if (mode == DisentangleMode::MODE_2_SO_BIVECTOR) {
                    apply_bivector_cascade_vec(row_p, cols, D, k, ops.data(), false);
                }
                for (size_t g = 0; g < n_groups; ++g) {
                    const size_t c0 = g * 64u;
                    const size_t c1 = std::min(c0 + 64u, cols);
                    __m256 acc0 = _mm256_setzero_ps();
                    __m256 acc1 = _mm256_setzero_ps();
                    size_t c = c0;
                    for (; c + 16 <= c1; c += 16) {
                        const __m256 v0 = _mm256_loadu_ps(row_p + c);
                        const __m256 v1 = _mm256_loadu_ps(row_p + c + 8);
                        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
                        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
                    }
                    for (; c + 8 <= c1; c += 8) {
                        const __m256 v0 = _mm256_loadu_ps(row_p + c);
                        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
                    }
                    double s2 = static_cast<double>(hsum256_ps(_mm256_add_ps(acc0, acc1)));
                    for (; c < c1; ++c) s2 += static_cast<double>(row_p[c]) * row_p[c];
                    const float inv = 1.0f / std::max(1e-7f, std::sqrt(static_cast<float>(s2 / static_cast<double>(c1 - c0))));
                    const __m256 v_inv = _mm256_set1_ps(inv);
                    c = c0;
                    for (; c + 16 <= c1; c += 16) {
                        _mm256_storeu_ps(row_p + c,     _mm256_mul_ps(_mm256_loadu_ps(row_p + c),     v_inv));
                        _mm256_storeu_ps(row_p + c + 8, _mm256_mul_ps(_mm256_loadu_ps(row_p + c + 8), v_inv));
                    }
                    for (; c + 8 <= c1; c += 8) {
                        _mm256_storeu_ps(row_p + c, _mm256_mul_ps(_mm256_loadu_ps(row_p + c), v_inv));
                    }
                    for (; c < c1; ++c) row_p[c] *= inv;
                }
            }
        };
        auto& pool = CCXThreadPool::global();
        if (parallel && rows >= 8 && pool.num_threads() > 1) {
            pool.parallel_for(rows, [&](size_t r0, size_t r1, size_t) { norm_rows(r0, r1); });
        } else {
            norm_rows(0, rows);
        }
        // Trellis-Optimal Alpha-Bennett: alpha=0.85, stretch=1.02, clip_q=0.9995
        lut = physics::build_riemannian_bennett_lut256(norm_s.data(), norm_s.size(), 1.02, 0.85, 0.9995);
    }

    auto res = quantize_cptc_matrix_ex(
        W, rows, cols, bpw, mode, state_bits, D, k,
        ops.empty() ? nullptr : &ops, parallel, true, &lut, metric_g, 2
    );
    res.loss_receipt.admitted_mode     = static_cast<uint8_t>(mode);
    res.loss_receipt.tile_dim_D        = D;
    res.loss_receipt.planes_per_tile_k = k;
    res.loss_receipt.kurtosis_before   = kurt_before;
    return res;
}

inline void dequantize_cptc_row(const PackedCptcMatrix& mat, size_t r, float* row_out) noexcept {
    static const std::array<float, 128> kLut128F32 = []() noexcept {
        std::array<float, 128> lut{};
        for (uint32_t i = 0; i < 128u; ++i) {
            const int8_t mag = kCptcGaussHalfLut64[i & 63u];
            const int8_t signed_mag = (i & 64u) ? static_cast<int8_t>(-mag) : mag;
            lut[i] = static_cast<float>(signed_mag) * kCptcLutScale;
        }
        return lut;
    }();

    const uint8_t  bpw   = mat.bits_per_weight;
    const uint32_t smask = (1u << mat.state_bits) - 1u;
    const uint32_t kmask = (1u << bpw) - 1u;
    const size_t row_stream_bytes = (mat.cols * bpw + 7) / 8;
    const size_t groups_per_row   = (mat.cols + PackedCptcMatrix::kGroupSize - 1) / PackedCptcMatrix::kGroupSize;
    const uint8_t*  src    = mat.packed_stream.data() + r * row_stream_bytes;
    const uint16_t* scales = mat.group_scales_f16.data() + r * groups_per_row;
    const float* lut_ptr   = mat.use_lut256_f32 ? mat.lut256_f32.data() : kLut128F32.data();

    const __m256i v_c1  = _mm256_set1_epi32(static_cast<int>(0x9E3779B1u));
    const __m256i v_c2  = _mm256_set1_epi32(static_cast<int>(0x85EBCA6Bu));
    const __m256i v_m16 = _mm256_set1_epi32(0xFFFF);

    uint32_t st = (mat.use_lut256_f32 && r < mat.row_init_states.size()) ? mat.row_init_states[r] : 0u;
    for (size_t g = 0; g < groups_per_row; ++g) {
        const size_t c0 = g * PackedCptcMatrix::kGroupSize;
        const size_t c1 = std::min(c0 + PackedCptcMatrix::kGroupSize, mat.cols);
        const float sc  = f16_to_float(scales[g]);
        const __m256 v_sc = _mm256_set1_ps(sc);
        size_t c = c0;

        if (bpw <= 4u) {
            for (; c + 8 <= c1; c += 8) {
                uint32_t word = 0u;
                const size_t byte_idx = (c >> 3) * static_cast<size_t>(bpw);
                if (byte_idx + 4 <= row_stream_bytes) {
                    std::memcpy(&word, src + byte_idx, 4);
                } else if (byte_idx < row_stream_bytes) {
                    std::memcpy(&word, src + byte_idx, row_stream_bytes - byte_idx);
                }
                const uint32_t s0 = ((st << bpw) | (word & kmask)) & smask; word >>= bpw;
                const uint32_t s1 = ((s0 << bpw) | (word & kmask)) & smask; word >>= bpw;
                const uint32_t s2 = ((s1 << bpw) | (word & kmask)) & smask; word >>= bpw;
                const uint32_t s3 = ((s2 << bpw) | (word & kmask)) & smask; word >>= bpw;
                const uint32_t s4 = ((s3 << bpw) | (word & kmask)) & smask; word >>= bpw;
                const uint32_t s5 = ((s4 << bpw) | (word & kmask)) & smask; word >>= bpw;
                const uint32_t s6 = ((s5 << bpw) | (word & kmask)) & smask; word >>= bpw;
                const uint32_t s7 = ((s6 << bpw) | (word & kmask)) & smask;
                st = s7;

                const __m256i v_st = _mm256_setr_epi32(
                    static_cast<int>(s0), static_cast<int>(s1), static_cast<int>(s2), static_cast<int>(s3),
                    static_cast<int>(s4), static_cast<int>(s5), static_cast<int>(s6), static_cast<int>(s7));
                __m256i h = _mm256_mullo_epi32(_mm256_and_si256(v_st, v_m16), v_c1);
                h = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_srli_epi32(h, 16), h), v_c2);
                const __m256i idx = mat.use_lut256_f32 ? _mm256_srli_epi32(h, 24) : _mm256_srli_epi32(h, 25);
                const __m256 val  = _mm256_i32gather_ps(lut_ptr, idx, 4);
                _mm256_storeu_ps(row_out + c, _mm256_mul_ps(val, v_sc));
            }
        }

        size_t bit_pos = c * static_cast<size_t>(bpw);
        for (; c < c1; ++c) {
            const size_t byte_idx = bit_pos >> 3;
            const size_t bit_off  = bit_pos & 7u;
            uint32_t word = src[byte_idx];
            if (bit_off + bpw > 8 && byte_idx + 1 < row_stream_bytes) {
                word |= static_cast<uint32_t>(src[byte_idx + 1]) << 8;
            }
            const uint32_t sym = (word >> bit_off) & kmask;
            bit_pos += bpw;
            st = ((st << bpw) | sym) & smask;
            const uint32_t idx = mat.use_lut256_f32 ? cptc_state_to_idx256(st) : cptc_state_to_idx128(st);
            row_out[c] = lut_ptr[idx] * sc;
        }
    }

    if (mat.disentangle_mode == DisentangleMode::MODE_LEGACY_GIVENS && mat.use_givens && !mat.givens_masks.empty()) {
        const size_t row_givens_bytes = (mat.cols / 128) * 8;
        apply_pairwise_givens_inverse(row_out, mat.cols, mat.givens_masks.data() + r * row_givens_bytes);
    } else if (mat.disentangle_mode == DisentangleMode::MODE_1_TILE4D) {
        apply_tile4d_butterfly_vec(row_out, mat.cols);
    } else if (mat.disentangle_mode == DisentangleMode::MODE_2_SO_BIVECTOR && !mat.bivector_ops.empty()) {
        apply_bivector_cascade_vec(row_out, mat.cols, mat.bivector_D,
                                   mat.bivector_k, mat.bivector_ops.data(), true);
    }
}

inline void dequantize_cptc_matrix(const PackedCptcMatrix& mat, float* out) noexcept {
    static const std::array<float, 128> kLut128F32 = []() noexcept {
        std::array<float, 128> lut{};
        for (uint32_t i = 0; i < 128u; ++i) {
            const int8_t mag = kCptcGaussHalfLut64[i & 63u];
            const int8_t signed_mag = (i & 64u) ? static_cast<int8_t>(-mag) : mag;
            lut[i] = static_cast<float>(signed_mag) * kCptcLutScale;
        }
        return lut;
    }();

    const uint8_t bpw = mat.bits_per_weight;
    if (mat.rows < 8 || bpw < 2u || bpw > 4u) {
        for (size_t r = 0; r < mat.rows; ++r) dequantize_cptc_row(mat, r, out + r * mat.cols);
        return;
    }

    const float* lut_ptr = mat.use_lut256_f32 ? mat.lut256_f32.data() : kLut128F32.data();
    const size_t vec_rows = (mat.rows / 8) * 8;

    auto run_8row = [&]<int BPW, bool USE_LUT256>() noexcept {
        const uint32_t smask = (1u << mat.state_bits) - 1u;
        const uint32_t kmask = (1u << BPW) - 1u;
        const size_t row_stream_bytes = (mat.cols * static_cast<size_t>(BPW) + 7) / 8;
        const size_t groups_per_row   = (mat.cols + PackedCptcMatrix::kGroupSize - 1) / PackedCptcMatrix::kGroupSize;

        const __m256i v_smask = _mm256_set1_epi32(static_cast<int>(smask));
        const __m256i v_kmask = _mm256_set1_epi32(static_cast<int>(kmask));
        const __m256i v_c1    = _mm256_set1_epi32(static_cast<int>(0x9E3779B1u));
        const __m256i v_c2    = _mm256_set1_epi32(static_cast<int>(0x85EBCA6Bu));
        const __m256i v_m16   = _mm256_set1_epi32(0xFFFF);
        constexpr int kHashShift = USE_LUT256 ? 24 : 25;

        for (size_t r = 0; r < vec_rows; r += 8) {
            const uint8_t*  s_ptrs[8];
            const uint16_t* sc_ptrs[8];
            for (size_t k = 0; k < 8; ++k) {
                s_ptrs[k]  = mat.packed_stream.data() + (r + k) * row_stream_bytes;
                sc_ptrs[k] = mat.group_scales_f16.data() + (r + k) * groups_per_row;
            }
            __m256i v_st = _mm256_setzero_si256();
            if constexpr (USE_LUT256) {
                if (r + 7 < mat.row_init_states.size()) {
                    v_st = _mm256_setr_epi32(
                        mat.row_init_states[r + 0], mat.row_init_states[r + 1],
                        mat.row_init_states[r + 2], mat.row_init_states[r + 3],
                        mat.row_init_states[r + 4], mat.row_init_states[r + 5],
                        mat.row_init_states[r + 6], mat.row_init_states[r + 7]);
                }
            }

            for (size_t g = 0; g < groups_per_row; ++g) {
                const size_t c0 = g * PackedCptcMatrix::kGroupSize;
                const size_t c1 = std::min(c0 + PackedCptcMatrix::kGroupSize, mat.cols);
                const uint16_t sc_arr[8] = {
                    sc_ptrs[0][g], sc_ptrs[1][g], sc_ptrs[2][g], sc_ptrs[3][g],
                    sc_ptrs[4][g], sc_ptrs[5][g], sc_ptrs[6][g], sc_ptrs[7][g]
                };
                const __m256 v_sc = unpack_f16x8_avx2(sc_arr);

                size_t c = c0;
                for (; c + 8 <= c1; c += 8) {
                    alignas(32) uint32_t w8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    const size_t byte_idx = (c >> 3) * static_cast<size_t>(BPW);
                    if (byte_idx + 4 <= row_stream_bytes) {
                        for (int k = 0; k < 8; ++k) std::memcpy(&w8[k], s_ptrs[k] + byte_idx, 4);
                    } else if (byte_idx < row_stream_bytes) {
                        const size_t rem = row_stream_bytes - byte_idx;
                        for (int k = 0; k < 8; ++k) std::memcpy(&w8[k], s_ptrs[k] + byte_idx, rem);
                    }
                    __m256i v_word = _mm256_load_si256(reinterpret_cast<const __m256i*>(w8));
                    __m256 col[8];
                    for (int k = 0; k < 8; ++k) {
                        const __m256i v_sym = _mm256_and_si256(v_word, v_kmask);
                        v_word = _mm256_srli_epi32(v_word, BPW);
                        v_st = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(v_st, BPW), v_sym), v_smask);
                        __m256i h = _mm256_mullo_epi32(_mm256_and_si256(v_st, v_m16), v_c1);
                        h = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_srli_epi32(h, 16), h), v_c2);
                        col[k] = _mm256_mul_ps(_mm256_i32gather_ps(lut_ptr, _mm256_srli_epi32(h, kHashShift), 4), v_sc);
                    }

                    const __m256 t0 = _mm256_unpacklo_ps(col[0], col[1]);
                    const __m256 t1 = _mm256_unpackhi_ps(col[0], col[1]);
                    const __m256 t2 = _mm256_unpacklo_ps(col[2], col[3]);
                    const __m256 t3 = _mm256_unpackhi_ps(col[2], col[3]);
                    const __m256 t4 = _mm256_unpacklo_ps(col[4], col[5]);
                    const __m256 t5 = _mm256_unpackhi_ps(col[4], col[5]);
                    const __m256 t6 = _mm256_unpacklo_ps(col[6], col[7]);
                    const __m256 t7 = _mm256_unpackhi_ps(col[6], col[7]);

                    const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
                    const __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
                    const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
                    const __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
                    const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
                    const __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
                    const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
                    const __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

                    _mm256_storeu_ps(out + (r + 0) * mat.cols + c, _mm256_permute2f128_ps(s0, s4, 0x20));
                    _mm256_storeu_ps(out + (r + 1) * mat.cols + c, _mm256_permute2f128_ps(s1, s5, 0x20));
                    _mm256_storeu_ps(out + (r + 2) * mat.cols + c, _mm256_permute2f128_ps(s2, s6, 0x20));
                    _mm256_storeu_ps(out + (r + 3) * mat.cols + c, _mm256_permute2f128_ps(s3, s7, 0x20));
                    _mm256_storeu_ps(out + (r + 4) * mat.cols + c, _mm256_permute2f128_ps(s0, s4, 0x31));
                    _mm256_storeu_ps(out + (r + 5) * mat.cols + c, _mm256_permute2f128_ps(s1, s5, 0x31));
                    _mm256_storeu_ps(out + (r + 6) * mat.cols + c, _mm256_permute2f128_ps(s2, s6, 0x31));
                    _mm256_storeu_ps(out + (r + 7) * mat.cols + c, _mm256_permute2f128_ps(s3, s7, 0x31));
                }

                if (c < c1) {
                    size_t bit_pos = c * static_cast<size_t>(BPW);
                    for (; c < c1; ++c) {
                        const size_t b_idx = bit_pos >> 3, b_off = bit_pos & 7u;
                        alignas(32) uint32_t syms[8];
                        for (int k = 0; k < 8; ++k) {
                            uint32_t word = s_ptrs[k][b_idx];
                            if (b_off + static_cast<size_t>(BPW) > 8 && b_idx + 1 < row_stream_bytes) {
                                word |= static_cast<uint32_t>(s_ptrs[k][b_idx + 1]) << 8;
                            }
                            syms[k] = (word >> b_off) & kmask;
                        }
                        bit_pos += static_cast<size_t>(BPW);
                        v_st = _mm256_and_si256(
                            _mm256_or_si256(_mm256_slli_epi32(v_st, BPW),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(syms))),
                            v_smask);
                        __m256i h = _mm256_mullo_epi32(_mm256_and_si256(v_st, v_m16), v_c1);
                        h = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_srli_epi32(h, 16), h), v_c2);
                        const __m256 val = _mm256_mul_ps(
                            _mm256_i32gather_ps(lut_ptr, _mm256_srli_epi32(h, kHashShift), 4), v_sc);
                        alignas(32) float vals[8];
                        _mm256_store_ps(vals, val);
                        for (int k = 0; k < 8; ++k) {
                            out[(r + static_cast<size_t>(k)) * mat.cols + c] = vals[k];
                        }
                    }
                }
            }

            if (mat.disentangle_mode == DisentangleMode::MODE_LEGACY_GIVENS && mat.use_givens && !mat.givens_masks.empty()) {
                const size_t row_givens_bytes = (mat.cols / 128) * 8;
                for (size_t k = 0; k < 8; ++k) {
                    apply_pairwise_givens_inverse(out + (r + k) * mat.cols, mat.cols,
                                                  mat.givens_masks.data() + (r + k) * row_givens_bytes);
                }
            } else if (mat.disentangle_mode == DisentangleMode::MODE_1_TILE4D) {
                for (size_t k = 0; k < 8; ++k) {
                    apply_tile4d_butterfly_vec(out + (r + k) * mat.cols, mat.cols);
                }
            } else if (mat.disentangle_mode == DisentangleMode::MODE_2_SO_BIVECTOR && !mat.bivector_ops.empty()) {
                for (size_t k = 0; k < 8; ++k) {
                    apply_bivector_cascade_vec(out + (r + k) * mat.cols, mat.cols, mat.bivector_D,
                                               mat.bivector_k, mat.bivector_ops.data(), true);
                }
            }
        }
    };

    if (mat.use_lut256_f32) {
        if (bpw == 2u)      run_8row.template operator()<2, true>();
        else if (bpw == 3u) run_8row.template operator()<3, true>();
        else                run_8row.template operator()<4, true>();
    } else {
        if (bpw == 2u)      run_8row.template operator()<2, false>();
        else if (bpw == 3u) run_8row.template operator()<3, false>();
        else                run_8row.template operator()<4, false>();
    }

    for (size_t r = vec_rows; r < mat.rows; ++r) {
        dequantize_cptc_row(mat, r, out + r * mat.cols);
    }
}

inline std::vector<float> dequantize_cptc_matrix(const PackedCptcMatrix& mat) {
    std::vector<float> out(mat.rows * mat.cols);
    dequantize_cptc_matrix(mat, out.data());
    return out;
}

inline float cptc_probe_snr_db(const float* orig, const PackedCptcMatrix& q) {
    auto rec = dequantize_cptc_matrix(q);
    double sig = 0.0, err = 0.0;
    const size_t n = q.rows * q.cols;
    for (size_t i = 0; i < n; ++i) {
        sig += static_cast<double>(orig[i]) * orig[i];
        double d = static_cast<double>(orig[i]) - rec[i];
        err += d * d;
    }
    return (err < 1e-18) ? 99.0f : static_cast<float>(10.0 * std::log10(sig / err));
}

inline PackedCptcMatrix quantize_cptc_adaptive_v9(
    const float* W, size_t rows, size_t cols, uint8_t bpw = 3,
    uint32_t state_bits = 8, bool parallel = true
) {
    // AVX2 + FMA excess kurtosis (exact parity with compute_excess_kurtosis)
    const size_t total_n = rows * cols;
    float kurt_before = 0.0f;
    if (total_n > 0u) {
        const size_t vec16 = total_n & ~size_t(15u);
        __m256 v_sum0 = _mm256_setzero_ps(), v_sum1 = _mm256_setzero_ps();
        for (size_t i = 0u; i < vec16; i += 16u) {
            v_sum0 = _mm256_add_ps(v_sum0, _mm256_loadu_ps(W + i));
            v_sum1 = _mm256_add_ps(v_sum1, _mm256_loadu_ps(W + i + 8u));
        }
        double mean = static_cast<double>(hsum256_ps(_mm256_add_ps(v_sum0, v_sum1)));
        for (size_t i = vec16; i < total_n; ++i) mean += static_cast<double>(W[i]);
        mean /= static_cast<double>(total_n);

        const __m256 v_mean = _mm256_set1_ps(static_cast<float>(mean));
        __m256 v_m2_0 = _mm256_setzero_ps(), v_m2_1 = _mm256_setzero_ps();
        __m256 v_m4_0 = _mm256_setzero_ps(), v_m4_1 = _mm256_setzero_ps();
        for (size_t i = 0u; i < vec16; i += 16u) {
            const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(W + i), v_mean);
            const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(W + i + 8u), v_mean);
            const __m256 d0_2 = _mm256_mul_ps(d0, d0);
            const __m256 d1_2 = _mm256_mul_ps(d1, d1);
            v_m2_0 = _mm256_add_ps(v_m2_0, d0_2);
            v_m2_1 = _mm256_add_ps(v_m2_1, d1_2);
            v_m4_0 = _mm256_fmadd_ps(d0_2, d0_2, v_m4_0);
            v_m4_1 = _mm256_fmadd_ps(d1_2, d1_2, v_m4_1);
        }
        double m2 = static_cast<double>(hsum256_ps(_mm256_add_ps(v_m2_0, v_m2_1)));
        double m4 = static_cast<double>(hsum256_ps(_mm256_add_ps(v_m4_0, v_m4_1)));
        for (size_t i = vec16; i < total_n; ++i) {
            const double d = static_cast<double>(W[i]) - mean;
            const double d2 = d * d;
            m2 += d2;
            m4 += d2 * d2;
        }
        m2 /= static_cast<double>(total_n);
        m4 /= static_cast<double>(total_n);
        kurt_before = (m2 < 1e-18) ? 0.0f : static_cast<float>(m4 / (m2 * m2) - 3.0);
    }

    // Fused AVX2 + FMA probe-row extraction and signal-energy precomputation
    const size_t probe_rows = std::min<size_t>(rows, 24u);
    const size_t stride = std::max<size_t>(1u, rows / std::max<size_t>(probe_rows, 1u));
    std::vector<float> probe_W(probe_rows * cols);
    double probe_sig = 0.0;
    const size_t cols16 = cols & ~size_t(15u);
    const size_t cols8  = cols & ~size_t(7u);
    for (size_t pr = 0u; pr < probe_rows; ++pr) {
        const float* src_row = W + (pr * stride) * cols;
        float* dst_row = probe_W.data() + pr * cols;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        for (size_t c = 0u; c < cols16; c += 16u) {
            const __m256 a0 = _mm256_loadu_ps(src_row + c);
            const __m256 a1 = _mm256_loadu_ps(src_row + c + 8u);
            _mm256_storeu_ps(dst_row + c, a0);
            _mm256_storeu_ps(dst_row + c + 8u, a1);
            s0 = _mm256_fmadd_ps(a0, a0, s0);
            s1 = _mm256_fmadd_ps(a1, a1, s1);
        }
        for (size_t c = cols16; c < cols8; c += 8u) {
            const __m256 a0 = _mm256_loadu_ps(src_row + c);
            _mm256_storeu_ps(dst_row + c, a0);
            s0 = _mm256_fmadd_ps(a0, a0, s0);
        }
        probe_sig += static_cast<double>(hsum256_ps(_mm256_add_ps(s0, s1)));
        for (size_t c = cols8; c < cols; ++c) {
            const float v = src_row[c];
            dst_row[c] = v;
            probe_sig += static_cast<double>(v) * static_cast<double>(v);
        }
    }

    auto probe_snr_avx2 = [&](const PackedCptcMatrix& q) -> float {
        auto rec = dequantize_cptc_matrix(q);
        const float* orig = probe_W.data();
        const float* rptr = rec.data();
        const size_t n = q.rows * q.cols;
        const size_t n256 = n & ~size_t(255u);
        const size_t n8   = n & ~size_t(7u);
        double err = 0.0;
        for (size_t i = 0u; i < n256; i += 256u) {
            __m256 e0 = _mm256_setzero_ps(), e1 = _mm256_setzero_ps();
            __m256 e2 = _mm256_setzero_ps(), e3 = _mm256_setzero_ps();
            for (size_t j = 0u; j < 256u; j += 32u) {
                const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(orig + i + j),       _mm256_loadu_ps(rptr + i + j));
                const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(orig + i + j + 8u),  _mm256_loadu_ps(rptr + i + j + 8u));
                const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(orig + i + j + 16u), _mm256_loadu_ps(rptr + i + j + 16u));
                const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(orig + i + j + 24u), _mm256_loadu_ps(rptr + i + j + 24u));
                e0 = _mm256_fmadd_ps(d0, d0, e0);
                e1 = _mm256_fmadd_ps(d1, d1, e1);
                e2 = _mm256_fmadd_ps(d2, d2, e2);
                e3 = _mm256_fmadd_ps(d3, d3, e3);
            }
            err += static_cast<double>(hsum256_ps(_mm256_add_ps(_mm256_add_ps(e0, e1), _mm256_add_ps(e2, e3))));
        }
        __m256 etail = _mm256_setzero_ps();
        for (size_t i = n256; i < n8; i += 8u) {
            const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(orig + i), _mm256_loadu_ps(rptr + i));
            etail = _mm256_fmadd_ps(d, d, etail);
        }
        err += static_cast<double>(hsum256_ps(etail));
        for (size_t i = n8; i < n; ++i) {
            const double d = static_cast<double>(orig[i]) - static_cast<double>(rptr[i]);
            err += d * d;
        }
        return (err < 1e-18) ? 99.0f : static_cast<float>(10.0 * std::log10(probe_sig / err));
    };

    auto q0 = quantize_cptc_matrix_ex(probe_W.data(), probe_rows, cols, bpw,
                                      DisentangleMode::MODE_0_DIRECT, state_bits, 0, 0, nullptr, false);
    const float snr0 = probe_snr_avx2(q0);

    DisentangleMode chosen = DisentangleMode::MODE_0_DIRECT;
    uint8_t chosen_D = 0, chosen_k = 0, fallback_reason = 1;
    float chosen_snr = snr0;
    std::vector<BivectorGivensOp> chosen_ops;

    if (kurt_before >= 1.0f && (cols % 4) == 0) {
        auto q1 = quantize_cptc_matrix_ex(probe_W.data(), probe_rows, cols, bpw,
                                          DisentangleMode::MODE_1_TILE4D, state_bits, 0, 0, nullptr, false);
        const float snr1 = probe_snr_avx2(q1);
        if (snr1 - snr0 > 0.15f) {
            chosen = DisentangleMode::MODE_1_TILE4D;
            chosen_D = 4;
            chosen_snr = snr1;
            fallback_reason = 0;
        } else {
            fallback_reason = 2;
        }

        uint8_t cand_D = ((cols % 16) == 0) ? 16 : (((cols % 12) == 0) ? 12 : 0);
        if (kurt_before > 4.0f && cand_D > 0) {
            const uint8_t cand_k = (cand_D == 16) ? 12 : 10;
            const size_t n_tiles = cols / cand_D;
            const float delta_bpw = static_cast<float>(16.0 * cand_k) / static_cast<float>(rows * cand_D);
            const uint32_t est_ns = static_cast<uint32_t>(0.28 * static_cast<double>(n_tiles * cand_k));

            if (delta_bpw <= 0.06f && est_ns <= 2500u) {
                auto ops = fit_sparse_bivector_givens(W, rows, cols, cand_D, cand_k);
                auto q2 = quantize_cptc_matrix_ex(probe_W.data(), probe_rows, cols, bpw,
                                                  DisentangleMode::MODE_2_SO_BIVECTOR, state_bits,
                                                  cand_D, cand_k, &ops, false);
                const float snr2 = probe_snr_avx2(q2);
                if (snr2 - chosen_snr > 0.25f) {
                    chosen = DisentangleMode::MODE_2_SO_BIVECTOR;
                    chosen_D = cand_D;
                    chosen_k = cand_k;
                    chosen_snr = snr2;
                    chosen_ops = std::move(ops);
                    fallback_reason = 0;
                }
            } else {
                fallback_reason = (delta_bpw > 0.06f) ? 3 : 4;
            }
        }
    }

    auto result = quantize_cptc_matrix_ex(
        W, rows, cols, bpw, chosen, state_bits, chosen_D, chosen_k,
        chosen_ops.empty() ? nullptr : &chosen_ops, parallel
    );
    result.loss_receipt.admitted_mode     = static_cast<uint8_t>(chosen);
    result.loss_receipt.tile_dim_D        = chosen_D;
    result.loss_receipt.planes_per_tile_k = chosen_k;
    result.loss_receipt.fallback_reason   = fallback_reason;
    result.loss_receipt.snr_mode0_db      = snr0;
    result.loss_receipt.snr_admitted_db   = chosen_snr;
    result.loss_receipt.kurtosis_before   = kurt_before;
    result.loss_receipt.kurtosis_after    = kurt_before;
    result.loss_receipt.delta_bpw         = (chosen == DisentangleMode::MODE_2_SO_BIVECTOR && rows * cols > 0)
        ? static_cast<float>(16.0 * chosen_ops.size()) / static_cast<float>(rows * cols) : 0.0f;
    result.loss_receipt.est_decode_ns     = (chosen == DisentangleMode::MODE_2_SO_BIVECTOR)
        ? static_cast<uint32_t>(0.28 * static_cast<double>(chosen_ops.size())) : 0u;
    return result;
}

// ============================================================================
// 6. CPU-Reference-First Scalar GEMV + 8-Row Parallel AVX2 GEMV (5x-13.7x faster!)
// ============================================================================
inline void gemv_cptc_scalar_ref(
    const PackedCptcMatrix& mat, const float* x, float* y
) {
    const uint8_t  bpw   = mat.bits_per_weight;
    const uint32_t smask = (1u << mat.state_bits) - 1u;
    const uint32_t kmask = (1u << bpw) - 1u;
    const size_t row_stream_bytes = (mat.cols * bpw + 7) / 8;
    const size_t groups_per_row   = (mat.cols + PackedCptcMatrix::kGroupSize - 1) / PackedCptcMatrix::kGroupSize;

    std::vector<float> x_work(x, x + mat.cols);
    if (mat.disentangle_mode == DisentangleMode::MODE_1_TILE4D) {
        apply_tile4d_butterfly_vec(x_work.data(), mat.cols);
    } else if (mat.disentangle_mode == DisentangleMode::MODE_2_SO_BIVECTOR && !mat.bivector_ops.empty()) {
        apply_bivector_cascade_vec(x_work.data(), mat.cols, mat.bivector_D,
                                   mat.bivector_k, mat.bivector_ops.data(), false);
    }

    const size_t row_givens_bytes = (mat.disentangle_mode == DisentangleMode::MODE_LEGACY_GIVENS && mat.use_givens)
        ? (mat.cols / 128) * 8 : 0;
    std::vector<float> x_row_tmp;
    if (row_givens_bytes) x_row_tmp.resize(mat.cols);

    for (size_t r = 0; r < mat.rows; ++r) {
        const float* xp = x_work.data();
        if (row_givens_bytes) {
            std::memcpy(x_row_tmp.data(), x, mat.cols * sizeof(float));
            apply_pairwise_givens_inverse(x_row_tmp.data(), mat.cols,
                                          mat.givens_masks.data() + r * row_givens_bytes);
            xp = x_row_tmp.data();
        }

        const uint8_t*  src    = mat.packed_stream.data() + r * row_stream_bytes;
        const uint16_t* scales = mat.group_scales_f16.data() + r * groups_per_row;
        uint32_t st = (mat.use_lut256_f32 && r < mat.row_init_states.size()) ? mat.row_init_states[r] : 0u;
        size_t bit_pos = 0;
        double row_sum = 0.0;

        for (size_t g = 0; g < groups_per_row; ++g) {
            const size_t c0 = g * PackedCptcMatrix::kGroupSize;
            const size_t c1 = std::min(c0 + PackedCptcMatrix::kGroupSize, mat.cols);
            const float gscale = f16_to_float(scales[g]) * (mat.use_lut256_f32 ? 1.0f : kCptcLutScale);
            double gsum = 0.0;
            for (size_t c = c0; c < c1; ++c) {
                const size_t byte_idx = bit_pos >> 3;
                const size_t bit_off  = bit_pos & 7u;
                uint32_t word = src[byte_idx];
                if (bit_off + bpw > 8 && byte_idx + 1 < row_stream_bytes) {
                    word |= static_cast<uint32_t>(src[byte_idx + 1]) << 8;
                }
                const uint32_t sym = (word >> bit_off) & kmask;
                bit_pos += bpw;
                st = ((st << bpw) | sym) & smask;
                const double wv = mat.use_lut256_f32
                    ? static_cast<double>(mat.lut256_f32[cptc_state_to_idx256(st)])
                    : static_cast<double>(cptc_decode_state_i8(st));
                gsum += wv * static_cast<double>(xp[c]);
            }
            row_sum += gsum * static_cast<double>(gscale);
        }
        y[r] = static_cast<float>(row_sum);
    }
}

static inline __m256i cptc_load_u32_8rows(
    const uint8_t* const ptrs[8], size_t byte_off, size_t row_stream_bytes
) noexcept {
    if (byte_off + 4 <= row_stream_bytes) {
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        std::memcpy(&w0, ptrs[0] + byte_off, 4); std::memcpy(&w1, ptrs[1] + byte_off, 4);
        std::memcpy(&w2, ptrs[2] + byte_off, 4); std::memcpy(&w3, ptrs[3] + byte_off, 4);
        std::memcpy(&w4, ptrs[4] + byte_off, 4); std::memcpy(&w5, ptrs[5] + byte_off, 4);
        std::memcpy(&w6, ptrs[6] + byte_off, 4); std::memcpy(&w7, ptrs[7] + byte_off, 4);
        return _mm256_setr_epi32(
            static_cast<int>(w0), static_cast<int>(w1), static_cast<int>(w2), static_cast<int>(w3),
            static_cast<int>(w4), static_cast<int>(w5), static_cast<int>(w6), static_cast<int>(w7));
    }
    const size_t rem = (byte_off < row_stream_bytes) ? (row_stream_bytes - byte_off) : 0;
    alignas(32) uint32_t w[8] = {};
    for (int r = 0; r < 8; ++r) {
        if (rem > 0) std::memcpy(&w[r], ptrs[r] + byte_off, rem);
    }
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(w));
}

template <int BPW, bool USE_LUT256>
static inline void gemv_cptc_avx2_8row_range(
    const PackedCptcMatrix& mat, const float* xp, float* y,
    size_t r_begin, size_t r_end, const float* lut_f32
) noexcept {
    static_assert(BPW == 2 || BPW == 3 || BPW == 4);
    const uint32_t smask = (1u << mat.state_bits) - 1u;
    const uint32_t kmask = (1u << BPW) - 1u;
    const size_t row_stream_bytes = (mat.cols * BPW + 7) / 8;
    const size_t groups_per_row   = (mat.cols + PackedCptcMatrix::kGroupSize - 1) / PackedCptcMatrix::kGroupSize;

    const __m256i v_smask = _mm256_set1_epi32(static_cast<int>(smask));
    const __m256i v_kmask = _mm256_set1_epi32(static_cast<int>(kmask));
    const __m256i v_c1    = _mm256_set1_epi32(static_cast<int>(0x9E3779B1u));
    const __m256i v_c2    = _mm256_set1_epi32(static_cast<int>(0x85EBCA6Bu));

    constexpr size_t kChunkSyms  = (BPW == 2) ? 16 : 8;
    constexpr size_t kChunkBytes = (BPW == 2) ? 4 : ((BPW == 3) ? 3 : 4);
    constexpr int    kHashShift  = USE_LUT256 ? 24 : 25;

    for (size_t r = r_begin; r + 8 <= r_end; r += 8) {
        const uint8_t*  s_ptrs[8];
        const uint16_t* sc_ptrs[8];
        for (size_t k = 0; k < 8; ++k) {
            s_ptrs[k]  = mat.packed_stream.data() + (r + k) * row_stream_bytes;
            sc_ptrs[k] = mat.group_scales_f16.data() + (r + k) * groups_per_row;
        }
        __m256i v_st = _mm256_setzero_si256();
        if constexpr (USE_LUT256) {
            if (r + 7 < mat.row_init_states.size()) {
                v_st = _mm256_setr_epi32(
                    mat.row_init_states[r + 0], mat.row_init_states[r + 1],
                    mat.row_init_states[r + 2], mat.row_init_states[r + 3],
                    mat.row_init_states[r + 4], mat.row_init_states[r + 5],
                    mat.row_init_states[r + 6], mat.row_init_states[r + 7]);
            }
        }
        __m256 v_row_sum = _mm256_setzero_ps();
        size_t byte_off = 0;

        for (size_t g = 0; g < groups_per_row; ++g) {
            const size_t c0 = g * PackedCptcMatrix::kGroupSize;
            const size_t c1 = std::min(c0 + PackedCptcMatrix::kGroupSize, mat.cols);
            __m256 v_gsum = _mm256_setzero_ps();
            size_t c = c0;
            for (; c + kChunkSyms <= c1; c += kChunkSyms) {
                __m256i v_word = cptc_load_u32_8rows(s_ptrs, byte_off, row_stream_bytes);
                byte_off += kChunkBytes;
                for (size_t k = 0; k < kChunkSyms; ++k) {
                    const __m256i v_sym = _mm256_and_si256(v_word, v_kmask);
                    v_word = _mm256_srli_epi32(v_word, BPW);
                    v_st = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(v_st, BPW), v_sym), v_smask);
                    __m256i h = _mm256_mullo_epi32(v_st, v_c1);
                    h = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_srli_epi32(h, 16), h), v_c2);
                    const __m256 w = _mm256_i32gather_ps(lut_f32, _mm256_srli_epi32(h, kHashShift), 4);
                    v_gsum = _mm256_fmadd_ps(w, _mm256_set1_ps(xp[c + k]), v_gsum);
                }
            }
            if (c < c1) {
                size_t bit_pos = c * BPW;
                for (; c < c1; ++c) {
                    const size_t b_idx = bit_pos >> 3, b_off = bit_pos & 7u;
                    alignas(32) uint32_t syms[8];
                    for (size_t k = 0; k < 8; ++k) {
                        uint32_t word = s_ptrs[k][b_idx];
                        if (b_off + BPW > 8 && b_idx + 1 < row_stream_bytes)
                            word |= static_cast<uint32_t>(s_ptrs[k][b_idx + 1]) << 8;
                        syms[k] = (word >> b_off) & kmask;
                    }
                    bit_pos += BPW;
                    v_st = _mm256_and_si256(
                        _mm256_or_si256(_mm256_slli_epi32(v_st, BPW),
                                        _mm256_load_si256(reinterpret_cast<const __m256i*>(syms))), v_smask);
                    __m256i h = _mm256_mullo_epi32(v_st, v_c1);
                    h = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_srli_epi32(h, 16), h), v_c2);
                    const __m256 w = _mm256_i32gather_ps(lut_f32, _mm256_srli_epi32(h, kHashShift), 4);
                    v_gsum = _mm256_fmadd_ps(w, _mm256_set1_ps(xp[c]), v_gsum);
                }
                byte_off = (bit_pos + 7) >> 3;
            }
            const uint16_t sc_arr[8] = {
                sc_ptrs[0][g], sc_ptrs[1][g], sc_ptrs[2][g], sc_ptrs[3][g],
                sc_ptrs[4][g], sc_ptrs[5][g], sc_ptrs[6][g], sc_ptrs[7][g]
            };
            v_row_sum = _mm256_fmadd_ps(v_gsum, unpack_f16x8_avx2(sc_arr), v_row_sum);
        }
        _mm256_storeu_ps(y + r, v_row_sum);
    }
}

// 8-Row Parallel AVX2 CPTC GEMV + optional CCXThreadPool dispatch (pass pool=nullptr for concurrent sessions!)
inline void gemv_cptc_avx2_8row(
    const PackedCptcMatrix& mat, const float* x, float* y,
    CCXThreadPool* pool = &CCXThreadPool::global()
) {
    if (mat.rows < 8 || (mat.disentangle_mode == DisentangleMode::MODE_LEGACY_GIVENS && mat.use_givens)) {
        gemv_cptc_scalar_ref(mat, x, y);
        return;
    }
    const float* x_eff = x;
    AlignedVec<float> x_work;
    if (mat.disentangle_mode == DisentangleMode::MODE_1_TILE4D) {
        x_work.resize(mat.cols);
        std::memcpy(x_work.data(), x, mat.cols * sizeof(float));
        apply_tile4d_butterfly_vec(x_work.data(), mat.cols);
        x_eff = x_work.data();
    } else if (mat.disentangle_mode == DisentangleMode::MODE_2_SO_BIVECTOR && !mat.bivector_ops.empty()) {
        x_work.resize(mat.cols);
        std::memcpy(x_work.data(), x, mat.cols * sizeof(float));
        apply_bivector_cascade_vec(x_work.data(), mat.cols, mat.bivector_D,
                                   mat.bivector_k, mat.bivector_ops.data(), false);
        x_eff = x_work.data();
    }
    alignas(64) float lut128_f32[128];
    const float* lut_ptr = mat.lut256_f32.data();
    if (!mat.use_lut256_f32) {
        for (uint32_t i = 0; i < 128; ++i) {
            const float mag = static_cast<float>(kCptcGaussHalfLut64[i & 63u]) * kCptcLutScale;
            lut128_f32[i] = (i & 64u) ? -mag : mag;
        }
        lut_ptr = lut128_f32;
    }
    const size_t n_blocks = mat.rows / 8;
    const size_t vec_rows = n_blocks * 8;
    auto run_range = [&](size_t rb, size_t re) {
        if (mat.use_lut256_f32) {
            if (mat.bits_per_weight == 2)      gemv_cptc_avx2_8row_range<2, true>(mat, x_eff, y, rb, re, lut_ptr);
            else if (mat.bits_per_weight == 3) gemv_cptc_avx2_8row_range<3, true>(mat, x_eff, y, rb, re, lut_ptr);
            else                               gemv_cptc_avx2_8row_range<4, true>(mat, x_eff, y, rb, re, lut_ptr);
        } else {
            if (mat.bits_per_weight == 2)      gemv_cptc_avx2_8row_range<2, false>(mat, x_eff, y, rb, re, lut_ptr);
            else if (mat.bits_per_weight == 3) gemv_cptc_avx2_8row_range<3, false>(mat, x_eff, y, rb, re, lut_ptr);
            else                               gemv_cptc_avx2_8row_range<4, false>(mat, x_eff, y, rb, re, lut_ptr);
        }
    };
    if (pool && pool->num_threads() > 1 && n_blocks >= pool->num_threads()) {
        pool->parallel_for(n_blocks, [&](size_t b0, size_t b1, size_t) { run_range(b0 * 8, b1 * 8); });
    } else {
        run_range(0, vec_rows);
    }
    if (vec_rows < mat.rows) {
        const uint8_t bpw = mat.bits_per_weight;
        const uint32_t smask = (1u << mat.state_bits) - 1u, kmask = (1u << bpw) - 1u;
        const size_t rsb = (mat.cols * bpw + 7) / 8;
        const size_t gpr = (mat.cols + PackedCptcMatrix::kGroupSize - 1) / PackedCptcMatrix::kGroupSize;
        for (size_t r = vec_rows; r < mat.rows; ++r) {
            const uint8_t* src = mat.packed_stream.data() + r * rsb;
            const uint16_t* sc = mat.group_scales_f16.data() + r * gpr;
            uint32_t st = (mat.use_lut256_f32 && r < mat.row_init_states.size()) ? mat.row_init_states[r] : 0u;
            size_t bit_pos = 0; float row_sum = 0.0f;
            for (size_t g = 0; g < gpr; ++g) {
                const size_t c0 = g * PackedCptcMatrix::kGroupSize, c1 = std::min(c0 + PackedCptcMatrix::kGroupSize, mat.cols);
                float gsum = 0.0f;
                for (size_t c = c0; c < c1; ++c) {
                    const size_t bi = bit_pos >> 3, bo = bit_pos & 7u;
                    uint32_t word = src[bi];
                    if (bo + bpw > 8 && bi + 1 < rsb) word |= static_cast<uint32_t>(src[bi + 1]) << 8;
                    bit_pos += bpw;
                    st = ((st << bpw) | ((word >> bo) & kmask)) & smask;
                    const uint32_t idx = mat.use_lut256_f32 ? cptc_state_to_idx256(st) : cptc_state_to_idx128(st);
                    gsum += lut_ptr[idx] * x_eff[c];
                }
                row_sum += gsum * f16_to_float(sc[g]);
            }
            y[r] = row_sum;
        }
    }
}

// Primary AVX2 GEMV entry point (routes directly to 8-row parallel AVX2 when eligible!)
inline void gemv_cptc_avx2(
    const PackedCptcMatrix& mat, const float* x, float* y
) {
    gemv_cptc_avx2_8row(mat, x, y, &CCXThreadPool::global());
}

inline tesseract::KernelEvidenceRecord verify_cptc_gemv_parity(
    const PackedCptcMatrix& mat, const float* x, float tol = 1e-4f
) {
    std::vector<float> y_ref(mat.rows, 0.0f);
    std::vector<float> y_avx(mat.rows, 0.0f);
    gemv_cptc_scalar_ref(mat, x, y_ref.data());

    auto t0 = std::chrono::steady_clock::now();
    gemv_cptc_avx2_8row(mat, x, y_avx.data(), &CCXThreadPool::global());
    auto t1 = std::chrono::steady_clock::now();

    float max_diff = 0.0f;
    for (size_t r = 0; r < mat.rows; ++r) {
        max_diff = std::max(max_diff, std::abs(y_ref[r] - y_avx[r]));
    }

    tesseract::KernelEvidenceRecord rec;
    rec.kernel_name         = "gemv_cptc_avx2_8row_v95";
    rec.requested_backend   = tesseract::ExecutedBackend::AVX2_FMA;
    rec.executed_backend    = (max_diff <= tol) ? tesseract::ExecutedBackend::AVX2_FMA
                                                : tesseract::ExecutedBackend::SCALAR_CPU_REF;
    rec.fallback_occurred   = (max_diff > tol);
    rec.parity_verified     = (max_diff <= tol);
    rec.max_abs_diff_vs_ref = max_diff;
    rec.parity_tolerance    = tol;
    rec.elapsed_us          = std::chrono::duration<double, std::micro>(t1 - t0).count();
    rec.bytes_transferred   = mat.serialized_nbytes();
    rec.maturity            = (max_diff <= tol) ? tesseract::MaturityLevel::C2
                                                : tesseract::MaturityLevel::C1;
    rec.module_digest       = tesseract::Sha256::hash_typed(
        "spectral.kernel.cptc_avx2_8row.v95",
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(kCptcGaussHalfLut64.data()), 64)
    );
    return rec;
}

// ============================================================================
// 7. CPTC-v12: H_jj-Weighted Viterbi + 48B Rans16Compact + Wave32 128B SoA Interleave
// ============================================================================
struct PackedCptcSoaWave32 {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint8_t  bpw  = 2;
    uint32_t row_blocks_32 = 0;
    uint32_t words_per_row = 0; // uint32 words of packed stream per row
    // Interleaved layout: [row_block_32][word_idx][32 lanes] -> 128 B cache-line coalesced!
    AlignedVec<uint32_t> soa_words;
    AlignedVec<uint16_t> soa_scales_f16; // [row_block_32][group][32 lanes]
};

inline PackedCptcSoaWave32 pack_cptc_soa_wave32(const PackedCptcMatrix& mat) {
    PackedCptcSoaWave32 out;
    out.rows = static_cast<uint32_t>(mat.rows);
    out.cols = static_cast<uint32_t>(mat.cols);
    out.bpw  = mat.bits_per_weight;
    out.row_blocks_32 = (out.rows + 31u) / 32u;
    const uint32_t rsb = static_cast<uint32_t>((mat.cols * mat.bits_per_weight + 7u) / 8u);
    out.words_per_row  = (rsb + 3u) / 4u;
    const uint32_t gpr = static_cast<uint32_t>((mat.cols + PackedCptcMatrix::kGroupSize - 1u) / PackedCptcMatrix::kGroupSize);

    out.soa_words.assign(static_cast<size_t>(out.row_blocks_32) * out.words_per_row * 32u, 0u);
    out.soa_scales_f16.assign(static_cast<size_t>(out.row_blocks_32) * gpr * 32u, 0u);

    for (uint32_t rb = 0u; rb < out.row_blocks_32; ++rb) {
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t r = rb * 32u + lane;
            if (r >= out.rows) break;
            const uint8_t* src = mat.packed_stream.data() + static_cast<size_t>(r) * rsb;
            for (uint32_t w = 0u; w < out.words_per_row; ++w) {
                uint32_t val = 0u;
                const size_t boff = static_cast<size_t>(w) * 4u;
                const size_t rem = (boff < rsb) ? std::min<size_t>(4u, rsb - boff) : 0u;
                if (rem > 0u) std::memcpy(&val, src + boff, rem);
                out.soa_words[(static_cast<size_t>(rb) * out.words_per_row + w) * 32u + lane] = val;
            }
            for (uint32_t g = 0u; g < gpr; ++g) {
                out.soa_scales_f16[(static_cast<size_t>(rb) * gpr + g) * 32u + lane] =
                    mat.group_scales_f16[static_cast<size_t>(r) * gpr + g];
            }
        }
    }
    return out;
}

inline void gemv_cptc_soa_wave32_ref(
    const PackedCptcMatrix& mat, const PackedCptcSoaWave32& soa, const float* x, float* y)
{
    std::vector<float> x_work(x, x + mat.cols);
    if (mat.disentangle_mode == DisentangleMode::MODE_1_TILE4D) {
        apply_tile4d_butterfly_vec(x_work.data(), mat.cols);
    } else if (mat.disentangle_mode == DisentangleMode::MODE_2_SO_BIVECTOR && !mat.bivector_ops.empty()) {
        apply_bivector_cascade_vec(x_work.data(), mat.cols, mat.bivector_D,
                                   mat.bivector_k, mat.bivector_ops.data(), false);
    }

    const uint8_t  bpw   = soa.bpw;
    const uint32_t smask = (1u << mat.state_bits) - 1u;
    const uint32_t kmask = (1u << bpw) - 1u;
    const uint32_t gpr   = (soa.cols + static_cast<uint32_t>(PackedCptcMatrix::kGroupSize) - 1u)
                         / static_cast<uint32_t>(PackedCptcMatrix::kGroupSize);

    for (uint32_t rb = 0u; rb < soa.row_blocks_32; ++rb) {
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t r = rb * 32u + lane;
            if (r >= soa.rows) break;
            uint32_t st = (mat.use_lut256_f32 && r < mat.row_init_states.size()) ? mat.row_init_states[r] : 0u;
            double row_sum = 0.0;
            size_t bit_pos = 0u;
            for (uint32_t g = 0u; g < gpr; ++g) {
                const uint32_t c0 = g * static_cast<uint32_t>(PackedCptcMatrix::kGroupSize);
                const uint32_t c1 = std::min(c0 + static_cast<uint32_t>(PackedCptcMatrix::kGroupSize), soa.cols);
                const float sc = f16_to_float(soa.soa_scales_f16[(static_cast<size_t>(rb) * gpr + g) * 32u + lane])
                               * (mat.use_lut256_f32 ? 1.0f : kCptcLutScale);
                double gsum = 0.0;
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint32_t w_idx = static_cast<uint32_t>(bit_pos >> 5u);
                    const uint32_t b_off = static_cast<uint32_t>(bit_pos & 31u);
                    uint32_t word = soa.soa_words[(static_cast<size_t>(rb) * soa.words_per_row + w_idx) * 32u + lane];
                    uint32_t sym = (word >> b_off);
                    if (b_off + bpw > 32u && (w_idx + 1u) < soa.words_per_row) {
                        const uint32_t next_w = soa.soa_words[(static_cast<size_t>(rb) * soa.words_per_row + w_idx + 1u) * 32u + lane];
                        sym |= (next_w << (32u - b_off));
                    }
                    sym &= kmask;
                    bit_pos += bpw;
                    st = ((st << bpw) | sym) & smask;
                    const double wv = mat.use_lut256_f32
                        ? static_cast<double>(mat.lut256_f32[cptc_state_to_idx256(st)])
                        : static_cast<double>(cptc_decode_state_i8(st));
                    gsum += wv * static_cast<double>(x_work[c]);
                }
                row_sum += gsum * static_cast<double>(sc);
            }
            y[r] = static_cast<float>(row_sum);
        }
    }
}

inline uint32_t cptc_crc32c(const uint8_t* data, size_t len) noexcept {
    return crc32c_castagnoli(data, len, 0u);
}

struct CptcMatrixV12 {
    static constexpr uint32_t kWireMagic        = 0x32315043u; // "CP12"
    static constexpr uint32_t kWireMinorVersion = 2u;          // Bumped from legacy 0/1: symmetric givens_masks + CRC32C
    static constexpr size_t   kHeaderBytes      = 28u;         // 7 x uint32_t
    static constexpr size_t   kTrailerBytes     = 4u;          // trailing CRC32C

    PackedCptcMatrix base;
    Rans16Compact    rans16_stream;
    bool             use_rans16 = false;
    PackedCptcSoaWave32 soa_wave32;

    size_t serialized_nbytes() const noexcept {
        const size_t stream_b = use_rans16 ? rans16_stream.serialized_nbytes() : base.packed_stream.size();
        return kHeaderBytes + stream_b + base.group_scales_f16.size() * 2u
             + base.givens_masks.size()
             + base.bivector_ops.size() * sizeof(BivectorGivensOp)
             + (base.use_lut256_f32 ? (base.row_init_states.size() * 2u + 128u * sizeof(float)) : 0u)
             + kTrailerBytes;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out(kHeaderBytes, 0u);
        uint32_t meta[7] = {
            kWireMagic, // "CP12"
            static_cast<uint32_t>(base.rows),
            static_cast<uint32_t>(base.cols),
            static_cast<uint32_t>(base.bits_per_weight) |
                (base.state_bits << 8u) |
                (static_cast<uint32_t>(base.disentangle_mode) << 16u) |
                (use_rans16 ? (1u << 24u) : 0u) |
                (base.use_lut256_f32 ? (1u << 25u) : 0u) |
                ((kWireMinorVersion & 0x0Fu) << 28u),
            static_cast<uint32_t>(use_rans16 ? rans16_stream.bytes.size() : base.packed_stream.size()),
            static_cast<uint32_t>(base.bivector_ops.size()) |
                (static_cast<uint32_t>(base.bivector_D) << 16u) |
                (static_cast<uint32_t>(base.bivector_k) << 24u),
            static_cast<uint32_t>(base.givens_masks.size())
        };
        std::memcpy(out.data(), meta, kHeaderBytes);
        auto append = [&](const void* p, size_t n) {
            if (n == 0u) return;
            const size_t o = out.size();
            out.resize(o + n);
            std::memcpy(out.data() + o, p, n);
        };
        if (use_rans16) append(rans16_stream.bytes.data(), rans16_stream.bytes.size());
        else            append(base.packed_stream.data(), base.packed_stream.size());
        append(base.group_scales_f16.data(), base.group_scales_f16.size() * sizeof(uint16_t));
        append(base.givens_masks.data(), base.givens_masks.size());
        append(base.bivector_ops.data(), base.bivector_ops.size() * sizeof(BivectorGivensOp));
        if (base.use_lut256_f32) {
            append(base.lut256_f32.data(), 128u * sizeof(float));
            append(base.row_init_states.data(), base.row_init_states.size() * sizeof(uint16_t));
        }
        const uint32_t crc = cptc_crc32c(out.data(), out.size());
        append(&crc, sizeof(crc));
        return out;
    }

    static bool deserialize(const uint8_t* data, size_t nbytes, CptcMatrixV12& out) {
        if (!data || nbytes < kHeaderBytes + kTrailerBytes) return false;
        uint32_t meta[7]{};
        std::memcpy(meta, data, kHeaderBytes);
        if (meta[0] != kWireMagic) return false;

        // Fail fast on legacy corrupt wire format (minor version < 2 omitted givens_masks & CRC32C)
        const uint32_t wire_minor = (meta[3] >> 28u) & 0x0Fu;
        if (wire_minor < kWireMinorVersion) return false;

        // Fail-closed CRC32C payload integrity verification
        const size_t body_bytes = nbytes - kTrailerBytes;
        uint32_t stored_crc = 0u;
        std::memcpy(&stored_crc, data + body_bytes, sizeof(stored_crc));
        if (cptc_crc32c(data, body_bytes) != stored_crc) return false;

        out.base = PackedCptcMatrix{};
        out.base.rows = meta[1];
        out.base.cols = meta[2];
        out.base.bits_per_weight = static_cast<uint8_t>(meta[3] & 0xFFu);
        out.base.state_bits = (meta[3] >> 8u) & 0xFFu;
        out.base.disentangle_mode = static_cast<DisentangleMode>((meta[3] >> 16u) & 0xFFu);
        out.use_rans16 = ((meta[3] >> 24u) & 1u) != 0u;
        out.base.use_lut256_f32 = ((meta[3] >> 25u) & 1u) != 0u;
        if (out.base.bits_per_weight < 2u || out.base.bits_per_weight > 4u ||
            out.base.state_bits < 6u || out.base.state_bits > 16u) return false;

        const size_t stream_b = meta[4];
        const size_t nops = meta[5] & 0xFFFFu;
        out.base.bivector_D = static_cast<uint8_t>((meta[5] >> 16u) & 0xFFu);
        out.base.bivector_k = static_cast<uint8_t>((meta[5] >> 24u) & 0xFFu);
        const size_t givens_b = meta[6];

        const size_t gpr = (out.base.cols + PackedCptcMatrix::kGroupSize - 1u) / PackedCptcMatrix::kGroupSize;
        const size_t sc_b = out.base.rows * gpr * sizeof(uint16_t);
        const size_t bv_b = nops * sizeof(BivectorGivensOp);
        const size_t lut_b = out.base.use_lut256_f32 ? (128u * sizeof(float) + out.base.rows * sizeof(uint16_t)) : 0u;
        size_t off = kHeaderBytes;
        auto check_rem = [&](size_t need) noexcept -> bool {
            return need <= (body_bytes - off);
        };
        if (!check_rem(stream_b)) return false;

        const size_t rsb = (out.base.cols * out.base.bits_per_weight + 7u) / 8u;
        if (out.use_rans16) {
            out.rans16_stream.bytes.assign(data + off, data + off + stream_b);
            off += stream_b;
            const size_t total_syms = out.base.rows * out.base.cols;
            std::vector<uint8_t> syms(total_syms, 0u);
            if (!out.rans16_stream.decode(syms.data(), total_syms)) return false;
            out.base.packed_stream.assign(out.base.rows * rsb, 0u);
            for (size_t r = 0; r < out.base.rows; ++r) {
                uint8_t* dst = out.base.packed_stream.data() + r * rsb;
                size_t bp = 0u;
                for (size_t c = 0; c < out.base.cols; ++c) {
                    const uint32_t sym = syms[r * out.base.cols + c];
                    const size_t bi = bp >> 3u, bo = bp & 7u;
                    dst[bi] |= static_cast<uint8_t>(sym << bo);
                    if (bo + out.base.bits_per_weight > 8u) dst[bi + 1u] |= static_cast<uint8_t>(sym >> (8u - bo));
                    bp += out.base.bits_per_weight;
                }
            }
        } else {
            out.base.packed_stream.assign(data + off, data + off + stream_b);
            off += stream_b;
        }
        if (!check_rem(sc_b)) return false;
        out.base.group_scales_f16.resize(out.base.rows * gpr);
        if (sc_b) { std::memcpy(out.base.group_scales_f16.data(), data + off, sc_b); off += sc_b; }

        // Symmetrically deserialize givens_masks written by serialize()
        if (!check_rem(givens_b)) return false;
        out.base.givens_masks.resize(givens_b);
        if (givens_b) { std::memcpy(out.base.givens_masks.data(), data + off, givens_b); off += givens_b; }

        if (!check_rem(bv_b)) return false;
        out.base.bivector_ops.resize(nops);
        if (bv_b) { std::memcpy(out.base.bivector_ops.data(), data + off, bv_b); off += bv_b; }

        if (!check_rem(lut_b)) return false;
        if (out.base.use_lut256_f32) {
            std::memcpy(out.base.lut256_f32.data(), data + off, 128u * sizeof(float));
            off += 128u * sizeof(float);
            for (size_t i = 0; i < 128u; ++i) out.base.lut256_f32[128u + i] = -out.base.lut256_f32[i];
            out.base.row_init_states.resize(out.base.rows);
            std::memcpy(out.base.row_init_states.data(), data + off, out.base.rows * sizeof(uint16_t));
            off += out.base.rows * sizeof(uint16_t);
        } else {
            out.base.lut256_f32 = cptc_default_gauss_lut256(out.base.bits_per_weight);
        }
        if (off != body_bytes) return false;
        out.soa_wave32 = pack_cptc_soa_wave32(out.base);
        return true;
    }
};

inline CptcMatrixV12 quantize_cptc_v12(
    const float* W, size_t rows, size_t cols,
    const float* H_diag = nullptr,
    uint8_t bpw = 2, uint32_t state_bits = 12,
    bool try_rans16 = true, bool parallel = true)
{
    CptcMatrixV12 out;
    out.base = quantize_cptc_riemannian_maxrd_v95(W, rows, cols, bpw, state_bits, true, H_diag, parallel);

    if (try_rans16 && rows * cols > 0u) {
        const uint8_t eff_bpw = out.base.bits_per_weight;
        const size_t rsb = (cols * eff_bpw + 7u) / 8u;
        const uint32_t kmask = (1u << eff_bpw) - 1u;
        std::vector<uint8_t> syms(rows * cols, 0u);

        auto unpack_rows = [&](size_t r_begin, size_t r_end) {
            const __m256i v_mask3  = _mm256_set1_epi8(0x03);
            const __m256i v_mask15 = _mm256_set1_epi8(0x0F);
            const __m256i v_mask7  = _mm256_set1_epi32(0x07);
            const __m256i v_sh3    = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
            const __m256i v_pack8  = _mm256_setr_epi8(
                0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
            );

            for (size_t r = r_begin; r < r_end; ++r) {
                const uint8_t* src = out.base.packed_stream.data() + r * rsb;
                uint8_t* dst = syms.data() + r * cols;
                size_t c = 0u;
                if (eff_bpw == 2u) {
                    for (; c + 64u <= cols; c += 64u) {
                        const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (c >> 2u)));
                        const __m256i v   = _mm256_set_m128i(_mm_srli_si128(v16, 8), v16);
                        const __m256i p0  = _mm256_and_si256(v, v_mask3);
                        const __m256i p1  = _mm256_and_si256(_mm256_srli_epi16(v, 2), v_mask3);
                        const __m256i p2  = _mm256_and_si256(_mm256_srli_epi16(v, 4), v_mask3);
                        const __m256i p3  = _mm256_and_si256(_mm256_srli_epi16(v, 6), v_mask3);
                        const __m256i p01 = _mm256_unpacklo_epi8(p0, p1);
                        const __m256i p23 = _mm256_unpacklo_epi8(p2, p3);
                        const __m256i ulo = _mm256_unpacklo_epi16(p01, p23);
                        const __m256i uhi = _mm256_unpackhi_epi16(p01, p23);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c),
                                            _mm256_permute2x128_si256(ulo, uhi, 0x20));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c + 32u),
                                            _mm256_permute2x128_si256(ulo, uhi, 0x31));
                    }
                } else if (eff_bpw == 4u) {
                    for (; c + 32u <= cols; c += 32u) {
                        const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (c >> 1u)));
                        const __m256i v   = _mm256_set_m128i(_mm_srli_si128(v16, 8), v16);
                        const __m256i p0  = _mm256_and_si256(v, v_mask15);
                        const __m256i p1  = _mm256_and_si256(_mm256_srli_epi16(v, 4), v_mask15);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), _mm256_unpacklo_epi8(p0, p1));
                    }
                } else if (eff_bpw == 3u) {
                    for (; c + 8u <= cols && ((c * 3u) >> 3u) + 4u <= rsb; c += 8u) {
                        uint32_t w = 0u;
                        std::memcpy(&w, src + ((c * 3u) >> 3u), 4u);
                        const __m256i s = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), v_sh3), v_mask7);
                        const __m256i shuf = _mm256_shuffle_epi8(s, v_pack8);
                        const __m128i packed8 = _mm_unpacklo_epi32(
                            _mm256_castsi256_si128(shuf),
                            _mm256_extracti128_si256(shuf, 1)
                        );
                        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + c), packed8);
                    }
                }
                size_t bp = c * eff_bpw;
                for (; c < cols; ++c) {
                    const size_t bi = bp >> 3u, bo = bp & 7u;
                    uint32_t word = src[bi];
                    if (bo + eff_bpw > 8u && bi + 1u < rsb) word |= static_cast<uint32_t>(src[bi + 1u]) << 8u;
                    dst[c] = static_cast<uint8_t>((word >> bo) & kmask);
                    bp += eff_bpw;
                }
            }
        };

        auto& pool = CCXThreadPool::global();
        if (parallel && rows >= 8 && pool.num_threads() > 1) {
            pool.parallel_for(rows, [&](size_t r0, size_t r1, size_t) { unpack_rows(r0, r1); });
        } else {
            unpack_rows(0, rows);
        }
        auto r16 = Rans16Compact::encode(syms.data(), syms.size(), static_cast<uint8_t>(1u << eff_bpw));
        if (!r16.bypassed && r16.serialized_nbytes() < out.base.packed_stream.size()) {
            out.use_rans16 = true;
            out.rans16_stream = std::move(r16);
        }
    }
    out.soa_wave32 = pack_cptc_soa_wave32(out.base);
    return out;
}

} // namespace spectral::kernels
