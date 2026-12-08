#pragma once
// Spectral-Stream-CPP v18.0: AVX2 Fast Walsh-Hadamard Transform (FWHT), RHT & 64-Perm Integer FWHT
// Used for:
//   1. QuIP#/QTIP/KBVQ-MoE incoherence processing (flattening heavy-tailed weight outliers to Gaussian)
//   2. Frontier Rung 3 Holographic FWHT Superposition (orthogonal key-binding & unbinding)
//   3. Exact Integer FWHT + 64-Permutation Sequency Search (fixed-point Q14, 6 bits / 256 weights = 0.023 bpw)
// Strictly uses 32-byte aligned AVX2 registers (no AVX-512), O(N log N) additions/subtractions.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#include "avx2_primitives.hpp"

namespace spectral::kernels {

// In-place orthonormal Fast Walsh-Hadamard Transform on power-of-2 length n (n >= 8).
// Vectorizes all butterfly stages using `_mm256_add_ps`/`_mm256_sub_ps` + in-register shuffles.
inline void fwht_inplace_avx2(float* x, size_t n, bool normalize = true) noexcept {
    if (n == 0) return;
    if ((n & (n - 1)) != 0) {
        // Non-power-of-two length: FWHT butterflies are only defined for pow2.
        // Use the largest pow2 block, then recurse on the remainder. This is a
        // block-diagonal orthogonal transform (exact inverse, norm-preserving)
        // and never reads past x[n].
        size_t block = 1;
        while (block <= n / 2) block <<= 1;
        size_t off = 0;
        for (; off + block <= n; off += block) fwht_inplace_avx2(x + off, block, true);
        if (off < n) fwht_inplace_avx2(x + off, n - off, true);
        return;
    }
    if (n < 8) {
        // Scalar fallback for tiny power-of-two sizes (n = 1, 2, 4).
        for (size_t len = 1; len < n; len <<= 1) {
            for (size_t i = 0; i < n; i += (len << 1)) {
                for (size_t j = 0; j < len; ++j) {
                    float u = x[i + j];
                    float v = x[i + j + len];
                    x[i + j] = u + v;
                    x[i + j + len] = u - v;
                }
            }
        }
        if (normalize && n > 1) {
            float inv = 1.0f / std::sqrt(static_cast<float>(n));
            for (size_t i = 0; i < n; ++i) x[i] *= inv;
        }
        return;
    }

    // Stages 1, 2, 3 fused inside each 8-float YMM register via add_ps/sub_ps + in-register shuffles
    for (size_t i = 0; i < n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);

        // Stage 1 (stride 1): pairs (0,1), (2,3), (4,5), (6,7)
        const __m256 even1 = _mm256_moveldup_ps(v); // [x0,x0,x2,x2,x4,x4,x6,x6]
        const __m256 odd1  = _mm256_movehdup_ps(v); // [x1,x1,x3,x3,x5,x5,x7,x7]
        v = _mm256_blend_ps(_mm256_add_ps(even1, odd1), _mm256_sub_ps(even1, odd1), 0xAA);

        // Stage 2 (stride 2): quads (0,2), (1,3), (4,6), (5,7)
        const __m256 lo2 = _mm256_shuffle_ps(v, v, 0x44); // [v0,v1,v0,v1, v4,v5,v4,v5]
        const __m256 hi2 = _mm256_shuffle_ps(v, v, 0xEE); // [v2,v3,v2,v3, v6,v7,v6,v7]
        v = _mm256_blend_ps(_mm256_add_ps(lo2, hi2), _mm256_sub_ps(lo2, hi2), 0xCC);

        // Stage 3 (stride 4): 128-bit lane butterfly
        const __m256 lo4 = _mm256_permute2f128_ps(v, v, 0x00); // [L, L]
        const __m256 hi4 = _mm256_permute2f128_ps(v, v, 0x11); // [H, H]
        v = _mm256_blend_ps(_mm256_add_ps(lo4, hi4), _mm256_sub_ps(lo4, hi4), 0xF0);

        _mm256_storeu_ps(x + i, v);
    }

    // Stages 4..log2(n): stride >= 8 (pure vector add/sub across full YMM registers)
    for (size_t len = 8; len < n; len <<= 1) {
        const size_t step = len << 1;
        for (size_t i = 0; i < n; i += step) {
            float* p0 = x + i;
            float* p1 = x + i + len;
            for (size_t j = 0; j < len; j += 8) {
                __m256 u = _mm256_loadu_ps(p0 + j);
                __m256 v = _mm256_loadu_ps(p1 + j);
                _mm256_storeu_ps(p0 + j, _mm256_add_ps(u, v));
                _mm256_storeu_ps(p1 + j, _mm256_sub_ps(u, v));
            }
        }
    }

    if (normalize) {
        const float inv = 1.0f / std::sqrt(static_cast<float>(n));
        const __m256 vinv = _mm256_set1_ps(inv);
        for (size_t i = 0; i < n; i += 8) {
            __m256 v = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(v, vinv));
        }
    }
}

// ============================================================================
// Phase 3: Exact Integer FWHT (256-pt AVX2) + 64-Permutation Sequency Search
//   - Permutation family (bijection mod 256 since 2*(v%16)+1 is always odd):
//       p(i) = (i * (2 * (v % 16) + 1) + 101 * v) mod 256,   v in [0, 63]
//   - Overhead: 6 bits per 256 weights = 6 / 256 = 0.0234375 bpw (~0.023 bpw).
//   - Pre-normalizes float blocks by `amax` before Q14 fixed-point quantization
//     so |x_norm| <= 1.0f (prevents |v| > 4.0f Q14 overflow/abort).
//   - Exact integer round-trip: H_256(H_256(q)) >> 8 == q with 0-LSB bit-exactness!
// ============================================================================

inline constexpr uint32_t fwht_perm64_index(uint32_t i, uint32_t v) noexcept {
    return (i * (2u * (v & 15u) + 1u) + 101u * v) & 255u;
}

// In-place unnormalized 256-point exact int32 FWHT using AVX2 add_epi32/sub_epi32 + shuffles
inline void fwht256_int32_avx2(int32_t* x) noexcept {
    // Stages 1, 2, 3 fused inside each 8-int32 YMM register
    for (size_t i = 0; i < 256; i += 8) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));

        // Stage 1 (stride 1)
        const __m256i e1 = _mm256_shuffle_epi32(v, 0xA0); // [0,0,2,2, 4,4,6,6]
        const __m256i o1 = _mm256_shuffle_epi32(v, 0xF5); // [1,1,3,3, 5,5,7,7]
        v = _mm256_blend_epi32(_mm256_add_epi32(e1, o1), _mm256_sub_epi32(e1, o1), 0xAA);

        // Stage 2 (stride 2)
        const __m256i lo2 = _mm256_shuffle_epi32(v, 0x44); // [0,1,0,1, 4,5,4,5]
        const __m256i hi2 = _mm256_shuffle_epi32(v, 0xEE); // [2,3,2,3, 6,7,6,7]
        v = _mm256_blend_epi32(_mm256_add_epi32(lo2, hi2), _mm256_sub_epi32(lo2, hi2), 0xCC);

        // Stage 3 (stride 4)
        const __m256i lo4 = _mm256_permute2x128_si256(v, v, 0x00);
        const __m256i hi4 = _mm256_permute2x128_si256(v, v, 0x11);
        v = _mm256_blend_epi32(_mm256_add_epi32(lo4, hi4), _mm256_sub_epi32(lo4, hi4), 0xF0);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), v);
    }

    // Stages 4..8 (stride 8..128)
    for (size_t len = 8; len < 256; len <<= 1) {
        const size_t step = len << 1;
        for (size_t i = 0; i < 256; i += step) {
            int32_t* p0 = x + i;
            int32_t* p1 = x + i + len;
            for (size_t j = 0; j < len; j += 8) {
                const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j));
                const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j), _mm256_add_epi32(u, w));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j), _mm256_sub_epi32(u, w));
            }
        }
    }
}

// Exact inverse of `fwht256_int32_avx2`: since H_256 * H_256 = 256 * I, `>> 8` is bit-exact!
inline void fwht256_int32_inverse_avx2(int32_t* x) noexcept {
    fwht256_int32_avx2(x);
    for (size_t i = 0; i < 256; i += 8) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), _mm256_srai_epi32(v, 8));
    }
}

struct FwhtPerm64Block {
    static constexpr size_t kBlockSize = 256;
    static constexpr int32_t kQ14Scale = 16384; // 2^14
    static constexpr float kMetadataBpw = 6.0f / 256.0f; // 0.0234375 bpw

    uint8_t best_perm_v = 0;  // 6 bits in [0, 63]
    float   amax        = 0.0f;
    alignas(32) std::array<int32_t, kBlockSize> coeffs{}; // Exact integer FWHT spectrum
};

// Exact Q14 integer 64-permutation sequency search (bit-exact round-trip with `fwht256_perm64_inverse_q14`)
inline FwhtPerm64Block fwht256_perm64_forward_q14(const int32_t q14_in[256], float amax = 1.0f) noexcept {
    FwhtPerm64Block out{};
    out.amax = amax;

    int32_t best_peak = INT32_MAX;
    uint8_t best_v = 0;
    alignas(32) std::array<int32_t, 256> cand{};

    for (uint32_t v = 0; v < 64u; ++v) {
        for (uint32_t i = 0; i < 256u; ++i) {
            cand[i] = q14_in[fwht_perm64_index(i, v)];
        }
        fwht256_int32_avx2(cand.data());

        // Compute L-infinity peak in AVX2 to pick minimum-outlier permutation
        __m256i vmax = _mm256_setzero_si256();
        for (size_t i = 0; i < 256; i += 8) {
            const __m256i c = _mm256_load_si256(reinterpret_cast<const __m256i*>(cand.data() + i));
            vmax = _mm256_max_epi32(vmax, _mm256_abs_epi32(c));
        }
        alignas(32) int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), vmax);
        int32_t peak = lanes[0];
        for (int k = 1; k < 8; ++k) peak = std::max(peak, lanes[k]);

        if (peak < best_peak) {
            best_peak = peak;
            best_v = static_cast<uint8_t>(v);
            out.coeffs = cand;
        }
    }
    out.best_perm_v = best_v;
    return out;
}

inline void fwht256_perm64_inverse_q14(const FwhtPerm64Block& blk, int32_t q14_out[256]) noexcept {
    alignas(32) std::array<int32_t, 256> tmp = blk.coeffs;
    fwht256_int32_inverse_avx2(tmp.data());
    const uint32_t v = blk.best_perm_v & 63u;
    for (uint32_t i = 0; i < 256u; ++i) {
        q14_out[fwht_perm64_index(i, v)] = tmp[i];
    }
}

// Float wrapper: pre-normalizes by block `amax` (preventing |v| > 4.0f Q14 overflow/abort),
// quantizes to Q14, and runs exact 64-permutation integer FWHT search.
inline FwhtPerm64Block fwht256_perm64_forward(const float x_in[256]) noexcept {
    const __m256i v_abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i v_inf      = _mm256_set1_epi32(0x7F800000);
    __m256 vmax0 = _mm256_setzero_ps();
    __m256 vmax1 = _mm256_setzero_ps();
    __m256 vmax2 = _mm256_setzero_ps();
    __m256 vmax3 = _mm256_setzero_ps();

    for (size_t i = 0; i < 256; i += 32) {
        const __m256i a0 = _mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(x_in + i)),      v_abs_mask);
        const __m256i a1 = _mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(x_in + i + 8)),  v_abs_mask);
        const __m256i a2 = _mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(x_in + i + 16)), v_abs_mask);
        const __m256i a3 = _mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(x_in + i + 24)), v_abs_mask);
        vmax0 = _mm256_max_ps(vmax0, _mm256_castsi256_ps(_mm256_and_si256(a0, _mm256_cmpgt_epi32(v_inf, a0))));
        vmax1 = _mm256_max_ps(vmax1, _mm256_castsi256_ps(_mm256_and_si256(a1, _mm256_cmpgt_epi32(v_inf, a1))));
        vmax2 = _mm256_max_ps(vmax2, _mm256_castsi256_ps(_mm256_and_si256(a2, _mm256_cmpgt_epi32(v_inf, a2))));
        vmax3 = _mm256_max_ps(vmax3, _mm256_castsi256_ps(_mm256_and_si256(a3, _mm256_cmpgt_epi32(v_inf, a3))));
    }
    const __m256 vmax01 = _mm256_max_ps(vmax0, vmax1);
    const __m256 vmax23 = _mm256_max_ps(vmax2, vmax3);
    const __m256 vmax   = _mm256_max_ps(vmax01, vmax23);
    __m128 v128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    v128 = _mm_max_ps(v128, _mm_movehl_ps(v128, v128));
    v128 = _mm_max_ss(v128, _mm_shuffle_ps(v128, v128, 0x01));
    const float amax = _mm_cvtss_f32(v128);

    if (amax <= 0.0f) {
        return FwhtPerm64Block{};
    }

    alignas(32) int32_t q14[256];
    const float inv_amax = static_cast<float>(FwhtPerm64Block::kQ14Scale) / amax;
    const __m256  v_inv  = _mm256_set1_ps(inv_amax);
    const __m256i v_minq = _mm256_set1_epi32(-FwhtPerm64Block::kQ14Scale);
    const __m256i v_maxq = _mm256_set1_epi32(FwhtPerm64Block::kQ14Scale);

    for (size_t i = 0; i < 256; i += 32) {
        const __m256 x0 = _mm256_loadu_ps(x_in + i);
        const __m256 x1 = _mm256_loadu_ps(x_in + i + 8);
        const __m256 x2 = _mm256_loadu_ps(x_in + i + 16);
        const __m256 x3 = _mm256_loadu_ps(x_in + i + 24);

        const __m256 m0 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(v_inf, _mm256_and_si256(_mm256_castps_si256(x0), v_abs_mask)));
        const __m256 m1 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(v_inf, _mm256_and_si256(_mm256_castps_si256(x1), v_abs_mask)));
        const __m256 m2 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(v_inf, _mm256_and_si256(_mm256_castps_si256(x2), v_abs_mask)));
        const __m256 m3 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(v_inf, _mm256_and_si256(_mm256_castps_si256(x3), v_abs_mask)));

        const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_and_ps(x0, m0), v_inv));
        const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_and_ps(x1, m1), v_inv));
        const __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_and_ps(x2, m2), v_inv));
        const __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_and_ps(x3, m3), v_inv));

        _mm256_store_si256(reinterpret_cast<__m256i*>(q14 + i),      _mm256_max_epi32(v_minq, _mm256_min_epi32(v_maxq, q0)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(q14 + i + 8),  _mm256_max_epi32(v_minq, _mm256_min_epi32(v_maxq, q1)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(q14 + i + 16), _mm256_max_epi32(v_minq, _mm256_min_epi32(v_maxq, q2)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(q14 + i + 24), _mm256_max_epi32(v_minq, _mm256_min_epi32(v_maxq, q3)));
    }

    FwhtPerm64Block out{};
    out.amax = amax;
    int32_t best_peak = INT32_MAX;
    uint8_t best_v = 0;
    alignas(32) std::array<int32_t, 256> cand{};

    const __m256i v_m255  = _mm256_set1_epi32(255);
    const __m256i v_iota0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i v_iota1 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    const __m256i v_step  = _mm256_set1_epi32(16);

    for (uint32_t v = 0; v < 64u; ++v) {
        const __m256i v_a = _mm256_set1_epi32(static_cast<int>(2u * (v & 15u) + 1u));
        const __m256i v_b = _mm256_set1_epi32(static_cast<int>(101u * v));
        __m256i vi0 = v_iota0;
        __m256i vi1 = v_iota1;
        for (size_t i = 0; i < 256; i += 16) {
            const __m256i idx0 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(vi0, v_a), v_b), v_m255);
            const __m256i idx1 = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(vi1, v_a), v_b), v_m255);
            _mm256_store_si256(reinterpret_cast<__m256i*>(cand.data() + i),     _mm256_i32gather_epi32(q14, idx0, 4));
            _mm256_store_si256(reinterpret_cast<__m256i*>(cand.data() + i + 8), _mm256_i32gather_epi32(q14, idx1, 4));
            vi0 = _mm256_add_epi32(vi0, v_step);
            vi1 = _mm256_add_epi32(vi1, v_step);
        }
        fwht256_int32_avx2(cand.data());

        __m256i vp0 = _mm256_setzero_si256();
        __m256i vp1 = _mm256_setzero_si256();
        for (size_t i = 0; i < 256; i += 16) {
            vp0 = _mm256_max_epi32(vp0, _mm256_abs_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(cand.data() + i))));
            vp1 = _mm256_max_epi32(vp1, _mm256_abs_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(cand.data() + i + 8))));
        }
        const __m256i vp = _mm256_max_epi32(vp0, vp1);
        __m128i p128 = _mm_max_epi32(_mm256_castsi256_si128(vp), _mm256_extracti128_si256(vp, 1));
        p128 = _mm_max_epi32(p128, _mm_shuffle_epi32(p128, 0x4E));
        p128 = _mm_max_epi32(p128, _mm_shuffle_epi32(p128, 0xB1));
        const int32_t peak = _mm_cvtsi128_si32(p128);

        if (peak < best_peak) {
            best_peak = peak;
            best_v = static_cast<uint8_t>(v);
            out.coeffs = cand;
        }
    }
    out.best_perm_v = best_v;
    return out;
}

inline void fwht256_perm64_inverse(const FwhtPerm64Block& blk, float x_out[256]) noexcept {
    alignas(32) std::array<int32_t, 256> tmp = blk.coeffs;
    fwht256_int32_inverse_avx2(tmp.data());

    const uint32_t v = blk.best_perm_v & 63u;
    const uint32_t a = 2u * (v & 15u) + 1u;
    const uint32_t b = (101u * v) & 255u;
    uint32_t a_inv = a;
    a_inv *= 2u - a * a_inv;
    a_inv *= 2u - a * a_inv;
    a_inv &= 255u;

    const __m256  v_scale = _mm256_set1_ps(blk.amax / static_cast<float>(FwhtPerm64Block::kQ14Scale));
    const __m256i v_ainv  = _mm256_set1_epi32(static_cast<int>(a_inv));
    const __m256i v_b     = _mm256_set1_epi32(static_cast<int>(b));
    const __m256i v_m255  = _mm256_set1_epi32(255);
    const __m256i v_step  = _mm256_set1_epi32(16);
    __m256i vj0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i vj1 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);

    for (size_t j = 0; j < 256; j += 16) {
        const __m256i idx0 = _mm256_and_si256(_mm256_mullo_epi32(_mm256_sub_epi32(vj0, v_b), v_ainv), v_m255);
        const __m256i idx1 = _mm256_and_si256(_mm256_mullo_epi32(_mm256_sub_epi32(vj1, v_b), v_ainv), v_m255);
        const __m256i q0   = _mm256_i32gather_epi32(tmp.data(), idx0, 4);
        const __m256i q1   = _mm256_i32gather_epi32(tmp.data(), idx1, 4);
        _mm256_storeu_ps(x_out + j,     _mm256_mul_ps(_mm256_cvtepi32_ps(q0), v_scale));
        _mm256_storeu_ps(x_out + j + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(q1), v_scale));
        vj0 = _mm256_add_epi32(vj0, v_step);
        vj1 = _mm256_add_epi32(vj1, v_step);
    }
}

// Deterministic SplitMix64 Rademacher sign mask (+1.0f / -1.0f) applied in-place via pure AVX2 XOR
inline void apply_rademacher_signs_avx2(float* x, size_t n, uint64_t seed) noexcept {
    uint64_t state = seed ^ SPECTRAL_SPLITMIX_GAMMA;
    const __m256i vshift = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const __m256i vsign  = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint64_t z = splitmix64_next(state);
        // Shift bit k of z into bit 31 of lane k (zero stack store-forwarding stall, exact bit parity)
        const __m256i vz = _mm256_set1_epi32(static_cast<int>(static_cast<uint32_t>(z)));
        const __m256  m  = _mm256_castsi256_ps(_mm256_and_si256(_mm256_sllv_epi32(vz, vshift), vsign));
        const __m256  v  = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(x + i, _mm256_xor_ps(v, m));
    }
    for (; i < n; ++i) {
        const uint64_t z = splitmix64_next(state);
        if (z & 1ULL) x[i] = -x[i];
    }
}

// Forward Randomized Hadamard Transform (RHT): y = H * D * x
// Self-inverse order: inverse is D * H * y (since H = H^T = H^-1 and D = D^-1).
inline void rht_forward_avx2(float* x, size_t n, uint64_t seed) noexcept {
    apply_rademacher_signs_avx2(x, n, seed);
    fwht_inplace_avx2(x, n, true);
}

inline void rht_inverse_avx2(float* x, size_t n, uint64_t seed) noexcept {
    fwht_inplace_avx2(x, n, true);
    apply_rademacher_signs_avx2(x, n, seed);
}

// Blockwise RHT along rows of length `cols` using power-of-2 block size `block_size` (e.g., 64 or 256).
inline void rht_rows_forward_avx2(float* mat, size_t rows, size_t cols, size_t block_size, uint64_t seed) noexcept {
    for (size_t r = 0; r < rows; ++r) {
        float* row = mat + r * cols;
        for (size_t c = 0; c + block_size <= cols; c += block_size) {
            rht_forward_avx2(row + c, block_size, seed ^ (c * SPECTRAL_SPLITMIX_GAMMA));
        }
    }
}

inline void rht_rows_inverse_avx2(float* mat, size_t rows, size_t cols, size_t block_size, uint64_t seed) noexcept {
    for (size_t r = 0; r < rows; ++r) {
        float* row = mat + r * cols;
        for (size_t c = 0; c + block_size <= cols; c += block_size) {
            rht_inverse_avx2(row + c, block_size, seed ^ (c * SPECTRAL_SPLITMIX_GAMMA));
        }
    }
}

} // namespace spectral::kernels
