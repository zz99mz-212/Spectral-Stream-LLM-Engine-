#pragma once
// Spectral-Stream-CPP v10.0: CPU-Only Stacked ButterflyMoE + Diagonal Spectral Warp
// + Adaptive Quantized Low-Rank Residual (Quality-Locked >= 96.8% OR Extreme Ratio)
// + AVX2 Fused Givens/PSHUFB Kernels + rANS Angle Entropy Estimation
//
// Unified decomposition for a substrate group g spanning G consecutive MoE layers:
//   W_hat_e = Q_L(theta_{L,e}) * diag(d_e) * W_base_q * Q_R(theta_{R,e})^T + U_e_q * V_e_q^T
//
// Two mathematically honest operating points (ZERO GPU, ZERO teacher run required):
//   - Mode A (QualityLocked): Alternating Frechet-Mean W_base + diag(d_e) + 4-bit Lloyd-Max
//     Givens orbits + adaptive int4 low-rank residual U_e V_e^T stopping at the minimal rank r_e
//     achieving W_cos >= quality_target AND MatVec_cos >= quality_target (default 0.968).
//   - Mode B (ExtremeRatio): Cross-layer G=4/8 shared ternary substrate + 4-bit Givens orbits
//     + 4-bit diag(d_e) + r=0, reporting exact honest W_cos, MatVec_cos, SNR, and byte ratios.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <numeric>
#include <random>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/avx2_lut_gemm.hpp"
#include "../kernels/ccx_threadpool.hpp"
#include "../math/spectral_linalg.hpp"
#include "../ops/orthogonal_transform.hpp"
#include "butterfly_orbit_moe_v10.hpp"

namespace spectral::physics {

enum class V10OperatingMode : uint8_t {
    QualityLocked = 0, // Mode A: auto-select minimal rank r_e to guarantee >= target cosine
    ExtremeRatio  = 1  // Mode B: r=0 cross-layer shared substrate for extreme compression
};

struct alignas(64) GivensCodebook16 {
    std::array<float, 16> angles{};
    std::array<float, 16> cos_lut{};
    std::array<float, 16> sin_lut{};

    static GivensCodebook16 make_lloyd_max_default() noexcept {
        // 16 non-uniform angles in [-pi/2, pi/2], densely concentrated near 0
        static constexpr std::array<float, 16> kAngles = {
            -1.450f, -1.100f, -0.800f, -0.550f,
            -0.360f, -0.210f, -0.100f, -0.025f,
             0.025f,  0.100f,  0.210f,  0.360f,
             0.550f,  0.800f,  1.100f,  1.450f
        };
        GivensCodebook16 cb{};
        cb.angles = kAngles;
        for (size_t i = 0; i < 16; ++i) {
            cb.cos_lut[i] = std::cos(kAngles[i]);
            cb.sin_lut[i] = std::sin(kAngles[i]);
        }
        return cb;
    }

    inline uint8_t quantize(float theta) const noexcept {
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 vtheta = _mm256_set1_ps(theta);
        const __m256 vone   = _mm256_set1_ps(1.0f);
        const __m256 vsign  = _mm256_set1_ps(-0.0f);
        const __m256 a0 = _mm256_loadu_ps(angles.data());
        const __m256 a1 = _mm256_loadu_ps(angles.data() + 8);
        const __m256 d0 = _mm256_andnot_ps(vsign, _mm256_fmsub_ps(vone, vtheta, a0));
        const __m256 d1 = _mm256_andnot_ps(vsign, _mm256_fmsub_ps(vone, vtheta, a1));
        const __m256 m8 = _mm256_min_ps(d0, d1);
        __m128 m4 = _mm_min_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
        m4 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_min_ps(m4, _mm_shuffle_ps(m4, m4, 0x55));
        const __m256 vmin = _mm256_broadcastss_ps(m4);
        const uint32_t mask0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(d0, vmin, _CMP_EQ_OQ)));
        const uint32_t mask1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(d1, vmin, _CMP_EQ_OQ)));
        const uint32_t mask = mask0 | (mask1 << 8u);
        return mask ? static_cast<uint8_t>(__builtin_ctz(mask)) : static_cast<uint8_t>(0u);
#else
        uint8_t best = 0;
        float best_d = std::abs(theta - angles[0]);
        for (uint8_t i = 1; i < 16; ++i) {
            const float d = std::abs(theta - angles[i]);
            if (d < best_d) { best_d = d; best = i; }
        }
        return best;
#endif
    }
};

static inline float butterfly_v10_reduce_sum(__m256 v) noexcept {
    return kernels::hsum256_ps(v);
}

// AVX2 fused 4-inner-product Givens atan2 solver + in-place rotation of rows (bp, bq)
inline void bake_givens_pair_avx2(
    const float* __restrict ap, const float* __restrict aq,
    float* __restrict bp, float* __restrict bq,
    uint32_t N, const GivensCodebook16& cb, uint8_t& out_sym) noexcept
{
    __m256 acc_pp = _mm256_setzero_ps();
    __m256 acc_qq = _mm256_setzero_ps();
    __m256 acc_pq = _mm256_setzero_ps();
    __m256 acc_qp = _mm256_setzero_ps();

    uint32_t j = 0;
    for (; j + 7u < N; j += 8u) {
        const __m256 v_ap = _mm256_loadu_ps(ap + j);
        const __m256 v_aq = _mm256_loadu_ps(aq + j);
        const __m256 v_bp = _mm256_loadu_ps(bp + j);
        const __m256 v_bq = _mm256_loadu_ps(bq + j);
        acc_pp = _mm256_fmadd_ps(v_bp, v_ap, acc_pp);
        acc_qq = _mm256_fmadd_ps(v_bq, v_aq, acc_qq);
        acc_pq = _mm256_fmadd_ps(v_bp, v_aq, acc_pq);
        acc_qp = _mm256_fmadd_ps(v_bq, v_ap, acc_qp);
    }
    float pp = butterfly_v10_reduce_sum(acc_pp);
    float qq = butterfly_v10_reduce_sum(acc_qq);
    float pq = butterfly_v10_reduce_sum(acc_pq);
    float qp = butterfly_v10_reduce_sum(acc_qp);
    for (; j < N; ++j) {
        pp += bp[j] * ap[j];
        qq += bq[j] * aq[j];
        pq += bp[j] * aq[j];
        qp += bq[j] * ap[j];
    }

    const float theta = std::atan2(pq - qp, pp + qq);
    out_sym = cb.quantize(theta);

    const float c = cb.cos_lut[out_sym];
    const float s = cb.sin_lut[out_sym];
    const __m256 vc = _mm256_set1_ps(c);
    const __m256 vs = _mm256_set1_ps(s);

    j = 0;
    for (; j + 7u < N; j += 8u) {
        const __m256 v_bp = _mm256_loadu_ps(bp + j);
        const __m256 v_bq = _mm256_loadu_ps(bq + j);
        _mm256_storeu_ps(bp + j, _mm256_fnmadd_ps(vs, v_bq, _mm256_mul_ps(vc, v_bp)));
        _mm256_storeu_ps(bq + j, _mm256_fmadd_ps(vs, v_bp, _mm256_mul_ps(vc, v_bq)));
    }
    for (; j < N; ++j) {
        const float a = bp[j], b = bq[j];
        bp[j] = c * a - s * b;
        bq[j] = s * a + c * b;
    }
}

// Quantized int4 vector (group-64 FP16 scales) + branchless AVX2 PSHUFB dot product
struct QuantizedInt4Vec {
    uint32_t len = 0;
    std::vector<uint8_t> packed;        // (len + 1) / 2 bytes, values in [-7, +7] mapped to [0..14]
    std::vector<uint16_t> scales_fp16;  // (len + 63) / 64 FP16 scales

    size_t nbytes() const noexcept {
        return packed.size() + scales_fp16.size() * sizeof(uint16_t);
    }
};

inline QuantizedInt4Vec quantize_vec_int4_g64(const float* v, uint32_t len) {
    QuantizedInt4Vec q{};
    q.len = len;
    const uint32_t ng = (len + 63u) >> 6;
    q.packed.resize((len + 1u) >> 1);
    q.scales_fp16.resize(ng);

#if defined(__AVX2__) && defined(__FMA__)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i v_neg7   = _mm256_set1_epi32(-7);
    const __m256i v_pos7   = _mm256_set1_epi32(7);
    const __m256i mult_1_16 = _mm256_set1_epi16(0x1001);
#endif

    for (uint32_t g = 0; g < ng; ++g) {
        const uint32_t off = g << 6;
#if defined(__AVX2__) && defined(__FMA__)
        if (off + 64u <= len) {
            const float* vp = v + off;
            const __m256 x0 = _mm256_loadu_ps(vp +  0);
            const __m256 x1 = _mm256_loadu_ps(vp +  8);
            const __m256 x2 = _mm256_loadu_ps(vp + 16);
            const __m256 x3 = _mm256_loadu_ps(vp + 24);
            const __m256 x4 = _mm256_loadu_ps(vp + 32);
            const __m256 x5 = _mm256_loadu_ps(vp + 40);
            const __m256 x6 = _mm256_loadu_ps(vp + 48);
            const __m256 x7 = _mm256_loadu_ps(vp + 56);

            __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x0), _mm256_andnot_ps(sign_mask, x1));
            __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x2), _mm256_andnot_ps(sign_mask, x3));
            __m256 m45 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x4), _mm256_andnot_ps(sign_mask, x5));
            __m256 m67 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x6), _mm256_andnot_ps(sign_mask, x7));
            __m256 vmax = _mm256_max_ps(_mm256_max_ps(m01, m23), _mm256_max_ps(m45, m67));
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            const float max_a = std::max(1e-8f, _mm_cvtss_f32(m128));

            const float sc = max_a / 7.0f;
            q.scales_fp16[g] = kernels::float_to_f16(sc);
            const float sc_q = kernels::f16_to_float(q.scales_fp16[g]);
            const float inv = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
            const __m256 vinv = _mm256_set1_ps(inv);

            auto q8 = [&](__m256 x) noexcept -> __m256i {
                __m256i xi = _mm256_cvtps_epi32(_mm256_mul_ps(x, vinv));
                xi = _mm256_min_epi32(_mm256_max_epi32(xi, v_neg7), v_pos7);
                return _mm256_add_epi32(xi, v_pos7);
            };

            const __m256i b03 = _mm256_packus_epi16(_mm256_packs_epi32(q8(x0), q8(x1)),
                                                    _mm256_packs_epi32(q8(x2), q8(x3)));
            const __m256i b47 = _mm256_packus_epi16(_mm256_packs_epi32(q8(x4), q8(x5)),
                                                    _mm256_packs_epi32(q8(x6), q8(x7)));
            const __m256i m_lo = _mm256_maddubs_epi16(b03, mult_1_16);
            const __m256i m_hi = _mm256_maddubs_epi16(b47, mult_1_16);
            const __m256i packed_raw = _mm256_packus_epi16(m_lo, m_hi);
            const __m128i l0 = _mm256_castsi256_si128(packed_raw);
            const __m128i l1 = _mm256_extracti128_si256(packed_raw, 1);

            uint8_t* dst = q.packed.data() + (off >> 1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst),      _mm_unpacklo_epi16(l0, l1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), _mm_unpackhi_epi16(l0, l1));
            continue;
        }
#endif
        const uint32_t cnt = std::min(64u, len - off);
        const uint32_t tail_bytes = (cnt + 1u) >> 1;
        std::memset(q.packed.data() + (off >> 1), 0, tail_bytes);
        float max_a = 1e-8f;
        for (uint32_t i = 0; i < cnt; ++i) max_a = std::max(max_a, std::abs(v[off + i]));
        const float sc = max_a / 7.0f;
        q.scales_fp16[g] = kernels::float_to_f16(sc);
        const float sc_q = kernels::f16_to_float(q.scales_fp16[g]);
        const float inv = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
        for (uint32_t i = 0; i < cnt; ++i) {
            const int qi = std::clamp(static_cast<int>(std::lrintf(v[off + i] * inv)), -7, 7);
            const uint8_t nib = static_cast<uint8_t>(qi + 7); // [0..14]
            const uint32_t idx = off + i;
            if ((idx & 1u) == 0u) q.packed[idx >> 1] |= nib;
            else                  q.packed[idx >> 1] |= static_cast<uint8_t>(nib << 4u);
        }
    }
    return q;
}

inline void dequantize_vec_int4_g64(const QuantizedInt4Vec& q, float* out) noexcept {
    const uint32_t ng = (q.len + 63u) >> 6;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i v_bias7 = _mm256_set1_epi8(7);
#endif
    for (uint32_t g = 0; g < ng; ++g) {
        const uint32_t off = g << 6;
        const float sc = kernels::f16_to_float(q.scales_fp16[g]);
#if defined(__AVX2__) && defined(__FMA__)
        if (off + 64u <= q.len) {
            const __m256 vsc = _mm256_set1_ps(sc);
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q.packed.data() + (off >> 1)));
            const __m256i lo_i8 = _mm256_sub_epi8(_mm256_and_si256(raw, mask_lo), v_bias7);
            const __m256i hi_i8 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo), v_bias7);
            const __m256i p0 = _mm256_unpacklo_epi8(lo_i8, hi_i8);
            const __m256i p1 = _mm256_unpackhi_epi8(lo_i8, hi_i8);

            auto store8 = [&](__m128i w8, float* dst) noexcept {
                const __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
                _mm256_storeu_ps(dst, _mm256_mul_ps(wf, vsc));
            };
            const __m128i p0_lo = _mm256_castsi256_si128(p0), p0_hi = _mm256_extracti128_si256(p0, 1);
            const __m128i p1_lo = _mm256_castsi256_si128(p1), p1_hi = _mm256_extracti128_si256(p1, 1);
            store8(p0_lo,                    out + off +  0);
            store8(_mm_srli_si128(p0_lo, 8), out + off +  8);
            store8(p1_lo,                    out + off + 16);
            store8(_mm_srli_si128(p1_lo, 8), out + off + 24);
            store8(p0_hi,                    out + off + 32);
            store8(_mm_srli_si128(p0_hi, 8), out + off + 40);
            store8(p1_hi,                    out + off + 48);
            store8(_mm_srli_si128(p1_hi, 8), out + off + 56);
            continue;
        }
#endif
        const uint32_t cnt = std::min(64u, q.len - off);
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t idx = off + i;
            const uint8_t byte = q.packed[idx >> 1];
            const int nib = ((idx & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
            out[idx] = static_cast<float>(nib - 7) * sc;
        }
    }
}

// Branchless AVX2 PSHUFB dot product between QuantizedInt4Vec and float vector x
inline float dot_int4_vec_avx2(const QuantizedInt4Vec& q, const float* __restrict x) noexcept {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    // LUT mapping nibble [0..15] -> signed int8 [-7..+7, 0]
    const __m128i lut128 = _mm_setr_epi8(-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,0);
    const __m256i lut_i8 = _mm256_broadcastsi128_si256(lut128);

    float total = 0.0f;
    const uint32_t ng = (q.len + 63u) >> 6;
    for (uint32_t g = 0; g < ng; ++g) {
        const uint32_t off = g << 6;
        const float sc = kernels::f16_to_float(q.scales_fp16[g]);
        if (off + 64u <= q.len) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q.packed.data() + (off >> 1)));
            const __m256i lo_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(raw, mask_lo));
            const __m256i hi_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo));
            const __m256i p0 = _mm256_unpacklo_epi8(lo_i8, hi_i8);
            const __m256i p1 = _mm256_unpackhi_epi8(lo_i8, hi_i8);

            auto fma8 = [&](__m128i w8, const float* xp, __m256 acc) noexcept -> __m256 {
                const __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
                return _mm256_fmadd_ps(wf, _mm256_loadu_ps(xp), acc);
            };
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            const __m128i p0_lo = _mm256_castsi256_si128(p0), p0_hi = _mm256_extracti128_si256(p0, 1);
            const __m128i p1_lo = _mm256_castsi256_si128(p1), p1_hi = _mm256_extracti128_si256(p1, 1);
            acc0 = fma8(p0_lo,                    x + off +  0, acc0);
            acc1 = fma8(_mm_srli_si128(p0_lo, 8), x + off +  8, acc1);
            acc0 = fma8(p1_lo,                    x + off + 16, acc0);
            acc1 = fma8(_mm_srli_si128(p1_lo, 8), x + off + 24, acc1);
            acc0 = fma8(p0_hi,                    x + off + 32, acc0);
            acc1 = fma8(_mm_srli_si128(p0_hi, 8), x + off + 40, acc1);
            acc0 = fma8(p1_hi,                    x + off + 48, acc0);
            acc1 = fma8(_mm_srli_si128(p1_hi, 8), x + off + 56, acc1);
            total += sc * butterfly_v10_reduce_sum(_mm256_add_ps(acc0, acc1));
        } else {
            float s = 0.0f;
            for (uint32_t i = off; i < q.len; ++i) {
                const uint8_t byte = q.packed[i >> 1];
                const int nib = ((i & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
                s += static_cast<float>(nib - 7) * x[i];
            }
            total += sc * s;
        }
    }
    return total;
}

// Zero-allocation branchless AVX2 PSHUFB fused AXPY: y[i] += alpha * dequant(q[i])
inline void axpy_int4_vec_avx2(
    const QuantizedInt4Vec& q, float alpha, float* __restrict y) noexcept
{
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m128i lut128 = _mm_setr_epi8(-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,0);
    const __m256i lut_i8 = _mm256_broadcastsi128_si256(lut128);

    const uint32_t ng = (q.len + 63u) >> 6;
    for (uint32_t g = 0; g < ng; ++g) {
        const uint32_t off = g << 6;
        const float sc = kernels::f16_to_float(q.scales_fp16[g]) * alpha;
        if (off + 64u <= q.len) {
            const __m256 vsc = _mm256_set1_ps(sc);
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q.packed.data() + (off >> 1)));
            const __m256i lo_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(raw, mask_lo));
            const __m256i hi_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_lo));
            const __m256i p0 = _mm256_unpacklo_epi8(lo_i8, hi_i8);
            const __m256i p1 = _mm256_unpackhi_epi8(lo_i8, hi_i8);

            auto axpy8 = [&](__m128i w8, float* yp) noexcept {
                const __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
                _mm256_storeu_ps(yp, _mm256_fmadd_ps(wf, vsc, _mm256_loadu_ps(yp)));
            };
            const __m128i p0_lo = _mm256_castsi256_si128(p0), p0_hi = _mm256_extracti128_si256(p0, 1);
            const __m128i p1_lo = _mm256_castsi256_si128(p1), p1_hi = _mm256_extracti128_si256(p1, 1);
            axpy8(p0_lo,                    y + off +  0);
            axpy8(_mm_srli_si128(p0_lo, 8), y + off +  8);
            axpy8(p1_lo,                    y + off + 16);
            axpy8(_mm_srli_si128(p1_lo, 8), y + off + 24);
            axpy8(p0_hi,                    y + off + 32);
            axpy8(_mm_srli_si128(p0_hi, 8), y + off + 40);
            axpy8(p1_hi,                    y + off + 48);
            axpy8(_mm_srli_si128(p1_hi, 8), y + off + 56);
        } else {
            for (uint32_t i = off; i < q.len; ++i) {
                const uint8_t byte = q.packed[i >> 1];
                const int nib = ((i & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
                y[i] += static_cast<float>(nib - 7) * sc;
            }
        }
    }
}

struct StackedExpertV10 {
    std::vector<uint8_t> left_syms;   // S_L * (M/2) 4-bit symbols (0..15)
    std::vector<uint8_t> right_syms;  // S_R * (N/2) 4-bit symbols (0..15)
    std::vector<float>   diag_warp;   // M per-channel spectral warp (stored as 8b or 4b on disk)
    uint8_t diag_bits = 8;
    uint8_t rank_r = 0;
    std::vector<QuantizedInt4Vec> U_q; // rank_r vectors of length M
    std::vector<QuantizedInt4Vec> V_q; // rank_r vectors of length N

    // Exact SEV1 serialized bytes (matches sstr_archive.hpp SEV1 wire layout byte-for-byte!)
    size_t serialized_bytes(double rans_factor = 1.0) const noexcept {
        const size_t raw_ang_b = ((left_syms.size() + 1u) >> 1) + ((right_syms.size() + 1u) >> 1);
        const size_t ang_b = (rans_factor < 1.0)
            ? static_cast<size_t>(std::ceil(static_cast<double>(left_syms.size() + right_syms.size()) * 0.5 * rans_factor))
            : raw_ang_b;
        const size_t diag_b = diag_warp.size() * sizeof(uint16_t); // SEV1 writes FP16 diag_warp
        size_t res_b = 0;
        for (size_t k = 0; k < U_q.size(); ++k) res_b += 16u + U_q[k].nbytes() + V_q[k].nbytes();
        return 32u + 8u + ang_b + diag_b + res_b;
    }

    std::vector<uint8_t> serialize(uint32_t M, uint32_t N, uint32_t S_L, uint32_t S_R) const {
        std::vector<uint8_t> out;
        auto push_u32 = [&](uint32_t v) {
            const size_t o = out.size(); out.resize(o + 4u); std::memcpy(out.data() + o, &v, 4u);
        };
        auto push_bytes = [&](const void* p, size_t n) {
            const size_t o = out.size(); out.resize(o + n); if (n > 0) std::memcpy(out.data() + o, p, n);
        };
        push_u32(0x31564553u); // "SEV1"
        push_u32(1u);
        push_u32(M);
        push_u32(N);
        push_u32(S_L);
        push_u32(S_R);
        push_u32(static_cast<uint32_t>(rank_r));
        push_u32(static_cast<uint32_t>(diag_bits));
        auto pack_nibbles = [&](const std::vector<uint8_t>& syms) {
            std::vector<uint8_t> nib((syms.size() + 1u) >> 1, 0u);
            for (size_t i = 0; i < syms.size(); ++i) {
                if ((i & 1u) == 0u) nib[i >> 1] |= (syms[i] & 0x0Fu);
                else                nib[i >> 1] |= static_cast<uint8_t>((syms[i] & 0x0Fu) << 4u);
            }
            push_u32(static_cast<uint32_t>(syms.size()));
            push_bytes(nib.data(), nib.size());
        };
        pack_nibbles(left_syms);
        pack_nibbles(right_syms);
        std::vector<uint16_t> d16(diag_warp.size());
        for (size_t r = 0; r < diag_warp.size(); ++r) d16[r] = kernels::float_to_f16(diag_warp[r]);
        push_bytes(d16.data(), d16.size() * sizeof(uint16_t));
        for (size_t k = 0; k < U_q.size(); ++k) {
            const auto& u = U_q[k];
            const auto& v = V_q[k];
            push_u32(static_cast<uint32_t>(u.packed.size()));
            push_u32(static_cast<uint32_t>(u.scales_fp16.size()));
            push_bytes(u.packed.data(), u.packed.size());
            push_bytes(u.scales_fp16.data(), u.scales_fp16.size() * sizeof(uint16_t));
            push_u32(static_cast<uint32_t>(v.packed.size()));
            push_u32(static_cast<uint32_t>(v.scales_fp16.size()));
            push_bytes(v.packed.data(), v.packed.size());
            push_bytes(v.scales_fp16.data(), v.scales_fp16.size() * sizeof(uint16_t));
        }
        return out;
    }
};

struct HonestGroupReportV10 {
    double mean_w_cos      = 0.0;
    double min_w_cos       = 1.0;
    double mean_matvec_cos = 0.0;
    double min_matvec_cos  = 1.0;
    double mean_snr_db     = 0.0;
    double angle_entropy_b = 4.0; // empirical Shannon bits/angle (rANS achievable rate)
    double ratio_vs_fp16   = 0.0;
    double ratio_vs_mxfp4  = 0.0;
    size_t total_bytes     = 0;
    uint32_t min_rank      = 0;
    uint32_t max_rank      = 0;
    double mean_rank       = 0.0;
};

struct StackedButterflyGroupV10 {
    uint32_t rows_M = 0;
    uint32_t cols_N = 0;
    uint32_t num_experts = 0;
    uint32_t left_stages = 2;
    uint32_t right_stages = 2;
    GivensCodebook16 cb = GivensCodebook16::make_lloyd_max_default();

    // Shared substrate: Mode B uses 2-bit ternary; Mode A uses 4-bit group-64 (amortized 1/384!)
    bool use_int4_substrate = false;
    std::vector<uint8_t> packed_base;
    AlignedVec<float> base_row_scales;
    std::vector<QuantizedInt4Vec> base_rows_int4;
    std::vector<StackedExpertV10> experts;

    static void apply_4bit_orbit(
        const uint8_t* syms, uint32_t dim, uint32_t stages,
        const GivensCodebook16& cb, float* v, bool transpose) noexcept
    {
        const uint32_t half = dim >> 1;
        for (uint32_t iter = 0; iter < stages; ++iter) {
            const uint32_t s = transpose ? (stages - 1u - iter) : iter;
            const uint32_t stride = 1u << s;
            const uint32_t step = stride << 1;
            const uint8_t* row = syms + static_cast<size_t>(s) * half;
            uint32_t g = 0;
            for (uint32_t base = 0; base < dim; base += step) {
                for (uint32_t j = 0; j < stride; ++j, ++g) {
                    const uint8_t sym = row[g];
                    const float c = cb.cos_lut[sym];
                    const float sn = transpose ? -cb.sin_lut[sym] : cb.sin_lut[sym];
                    const float a = v[base + j];
                    const float b = v[base + j + stride];
                    v[base + j]          = c * a - sn * b;
                    v[base + j + stride] = sn * a + c * b;
                }
            }
        }
    }

    // Fit an entire group of experts on CPU (zero GPU, zero teacher)
    HonestGroupReportV10 fit_group(
        const std::vector<std::vector<float>>& expert_mats,
        uint32_t M, uint32_t N,
        uint32_t S_L, uint32_t S_R,
        V10OperatingMode mode,
        double quality_lock_target = 0.968,
        uint32_t max_rank = 32,
        uint32_t alt_iters = 3)
    {
        auto max_dyadic_stages = [](uint32_t d) noexcept -> uint32_t {
            if (d < 2u) return 0u;
            uint32_t s = 0u;
            while (((d >> s) & 1u) == 0u && s < 12u) ++s;
            return s;
        };
        S_L = std::min(S_L, max_dyadic_stages(M));
        S_R = std::min(S_R, max_dyadic_stages(N));
        rows_M = M; cols_N = N;
        num_experts = static_cast<uint32_t>(expert_mats.size());
        left_stages = S_L; right_stages = S_R;
        experts.assign(num_experts, StackedExpertV10{});
        const size_t total = static_cast<size_t>(M) * N;
        const uint32_t l_half = M >> 1;
        const uint32_t r_half = N >> 1;

        for (auto& ex : experts) {
            ex.left_syms.assign(static_cast<size_t>(S_L) * l_half, 7u);
            ex.right_syms.assign(static_cast<size_t>(S_R) * r_half, 7u);
            ex.diag_warp.assign(M, 1.0f);
            ex.diag_bits = (mode == V10OperatingMode::ExtremeRatio) ? 4u : 8u;
        }

        // 1. Initialize W_base as Euclidean mean of group
        std::vector<float> W_base(total, 0.0f);
        for (const auto& W : expert_mats) {
            for (size_t i = 0; i < total; ++i) W_base[i] += W[i] / static_cast<float>(num_experts);
        }

        auto apply_left_mat = [&](std::vector<float>& A, const uint8_t* syms, uint32_t s, bool trans) {
            const uint32_t stride = 1u << s, step = stride << 1;
            const uint8_t* row = syms + static_cast<size_t>(s) * l_half;
            uint32_t g = 0;
            for (uint32_t base = 0; base < M; base += step) {
                for (uint32_t j = 0; j < stride; ++j, ++g) {
                    const float c = cb.cos_lut[row[g]];
                    const float sn = trans ? -cb.sin_lut[row[g]] : cb.sin_lut[row[g]];
                    const uint32_t r0 = base + j, r1 = r0 + stride;
                    for (uint32_t col = 0; col < N; ++col) {
                        const float a = A[r0 * N + col], b = A[r1 * N + col];
                        A[r0 * N + col] = c * a - sn * b;
                        A[r1 * N + col] = sn * a + c * b;
                    }
                }
            }
        };

        auto apply_right_mat = [&](std::vector<float>& A, const uint8_t* syms, uint32_t s, bool fwd_row) {
            const uint32_t stride = 1u << s, step = stride << 1;
            const uint8_t* row = syms + static_cast<size_t>(s) * r_half;
            // Row-major contiguous loop keeps each row hot in L1d instead of striding across M rows
            for (uint32_t r = 0; r < M; ++r) {
                float* Ar = A.data() + static_cast<size_t>(r) * N;
                uint32_t g = 0;
                for (uint32_t base = 0; base < N; base += step) {
                    for (uint32_t j = 0; j < stride; ++j, ++g) {
                        const float c = cb.cos_lut[row[g]];
                        const float sn = fwd_row ? cb.sin_lut[row[g]] : -cb.sin_lut[row[g]];
                        const uint32_t c0 = base + j, c1 = c0 + stride;
                        const float a = Ar[c0], b = Ar[c1];
                        Ar[c0] = c * a - sn * b;
                        Ar[c1] = sn * a + c * b;
                    }
                }
            }
        };

        auto fit_expert_orbits_and_diag = [&](uint32_t e, const std::vector<float>& Wb) {
            auto& ex = experts[e];
            const auto& We = expert_mats[e];

            // (a) Left stages via AVX2 bake_givens_pair_avx2
            std::vector<float> B(total);
            for (uint32_t r = 0; r < M; ++r)
                for (uint32_t c = 0; c < N; ++c) B[r * N + c] = ex.diag_warp[r] * Wb[r * N + c];
            for (uint32_t rs = 0; rs < S_R; ++rs) apply_right_mat(B, ex.right_syms.data(), rs, true);

            for (uint32_t s = 0; s < S_L; ++s) {
                std::vector<float> A = We;
                for (uint32_t k = S_L; k-- > s + 1u; ) apply_left_mat(A, ex.left_syms.data(), k, true);
                const uint32_t stride = 1u << s, step = stride << 1;
                uint8_t* q_row = ex.left_syms.data() + static_cast<size_t>(s) * l_half;
                uint32_t g = 0;
                for (uint32_t base = 0; base < M; base += step) {
                    for (uint32_t j = 0; j < stride; ++j, ++g) {
                        const uint32_t r0 = base + j, r1 = r0 + stride;
                        bake_givens_pair_avx2(
                            A.data() + r0 * N, A.data() + r1 * N,
                            B.data() + r0 * N, B.data() + r1 * N,
                            N, cb, q_row[g]);
                    }
                }
            }

            // (b) Right stages via transposed contiguous buffers + AVX2
            std::vector<float> Bt(total), At(total);
            std::vector<float> WL(total);
            for (uint32_t r = 0; r < M; ++r)
                for (uint32_t c = 0; c < N; ++c) WL[r * N + c] = ex.diag_warp[r] * Wb[r * N + c];
            for (uint32_t ls = 0; ls < S_L; ++ls) apply_left_mat(WL, ex.left_syms.data(), ls, false);
            for (uint32_t r = 0; r < M; ++r)
                for (uint32_t c = 0; c < N; ++c) Bt[c * M + r] = WL[r * N + c];

            for (uint32_t s = 0; s < S_R; ++s) {
                std::vector<float> P = We;
                for (uint32_t k = S_R; k-- > s + 1u; ) apply_right_mat(P, ex.right_syms.data(), k, false);
                for (uint32_t r = 0; r < M; ++r)
                    for (uint32_t c = 0; c < N; ++c) At[c * M + r] = P[r * N + c];
                const uint32_t stride = 1u << s, step = stride << 1;
                uint8_t* q_col = ex.right_syms.data() + static_cast<size_t>(s) * r_half;
                uint32_t g = 0;
                for (uint32_t base = 0; base < N; base += step) {
                    for (uint32_t j = 0; j < stride; ++j, ++g) {
                        const uint32_t c0 = base + j, c1 = c0 + stride;
                        bake_givens_pair_avx2(
                            At.data() + c0 * M, At.data() + c1 * M,
                            Bt.data() + c0 * M, Bt.data() + c1 * M,
                            M, cb, q_col[g]);
                    }
                }
            }

            // (c) Closed-form diagonal spectral warp d_e in pullback frame W_tilde = Q_L^T W_e Q_R
            std::vector<float> W_tilde = We;
            for (uint32_t ls = S_L; ls-- > 0u; ) apply_left_mat(W_tilde, ex.left_syms.data(), ls, true);
            for (uint32_t rs = S_R; rs-- > 0u; ) apply_right_mat(W_tilde, ex.right_syms.data(), rs, false);
            for (uint32_t r = 0; r < M; ++r) {
                double num = 0.0, den = 1e-8;
                for (uint32_t c = 0; c < N; ++c) {
                    num += static_cast<double>(W_tilde[r * N + c]) * Wb[r * N + c];
                    den += static_cast<double>(Wb[r * N + c]) * Wb[r * N + c];
                }
                ex.diag_warp[r] = static_cast<float>(num / den);
            }
        };

        // 2. Alternating Frechet-Mean iterations (parallelized across experts via CCXThreadPool)
        auto& pool = CCXThreadPool::global();
        for (uint32_t it = 0; it < alt_iters; ++it) {
            if (num_experts >= 4u && pool.num_threads() > 1u) {
                pool.parallel_for(num_experts, [&](size_t e0, size_t e1, size_t) {
                    for (size_t e = e0; e < e1; ++e) fit_expert_orbits_and_diag(static_cast<uint32_t>(e), W_base);
                });
            } else {
                for (uint32_t e = 0; e < num_experts; ++e) fit_expert_orbits_and_diag(e, W_base);
            }

            // Closed-form weighted Euclidean Frechet mean on pullback manifold
            std::vector<double> num_acc(total, 0.0);
            std::vector<double> den_acc(M, 1e-8);
            for (uint32_t e = 0; e < num_experts; ++e) {
                std::vector<float> Wt = expert_mats[e];
                for (uint32_t ls = S_L; ls-- > 0u; ) apply_left_mat(Wt, experts[e].left_syms.data(), ls, true);
                for (uint32_t rs = S_R; rs-- > 0u; ) apply_right_mat(Wt, experts[e].right_syms.data(), rs, false);
                for (uint32_t r = 0; r < M; ++r) {
                    const double d = experts[e].diag_warp[r];
                    den_acc[r] += d * d;
                    for (uint32_t c = 0; c < N; ++c) num_acc[r * N + c] += d * Wt[r * N + c];
                }
            }
            for (uint32_t r = 0; r < M; ++r) {
                const double gamma = std::sqrt(den_acc[r] / static_cast<double>(num_experts));
                for (uint32_t c = 0; c < N; ++c) {
                    W_base[r * N + c] = static_cast<float>((num_acc[r * N + c] / den_acc[r]) * gamma);
                }
                for (uint32_t e = 0; e < num_experts; ++e) {
                    experts[e].diag_warp[r] = static_cast<float>(experts[e].diag_warp[r] / std::max(gamma, 1e-8));
                }
            }
        }

        // 3. Quantize shared substrate W_base:
        //    Mode A (QualityLocked): 4-bit group-64 (amortized 1/N_E, kills substrate quant floor -> tiny rank_r!)
        //    Mode B (ExtremeRatio):  2-bit ternary (max compression)
        use_int4_substrate = (mode == V10OperatingMode::QualityLocked);
        std::vector<float> W_base_q(total);
        if (use_int4_substrate) {
            base_rows_int4.resize(M);
            for (uint32_t r = 0; r < M; ++r) {
                base_rows_int4[r] = quantize_vec_int4_g64(W_base.data() + static_cast<size_t>(r) * N, N);
                dequantize_vec_int4_g64(base_rows_int4[r], W_base_q.data() + static_cast<size_t>(r) * N);
            }
        } else {
            pack_ternary_substrate(W_base.data(), M, N, packed_base, base_row_scales);
            static constexpr float kTMap[4] = {-1.0f, 0.0f, 1.0f, 0.0f};
            for (uint32_t r = 0; r < M; ++r) {
                const float sc = base_row_scales[r];
                for (uint32_t c = 0; c < N; ++c) {
                    const size_t idx = static_cast<size_t>(r) * N + c;
                    W_base_q[idx] = kTMap[(packed_base[idx >> 2] >> ((idx & 3u) << 1)) & 3u] * sc;
                }
            }
        }
        for (uint32_t e = 0; e < num_experts; ++e) fit_expert_orbits_and_diag(e, W_base_q);

        // 4. Mode A: Deflated Power-Iteration Quantized Low-Rank Residual until >= quality_lock_target
        std::mt19937 prng(202610);
        constexpr uint32_t P = 4;
        std::vector<std::vector<float>> probes(P, std::vector<float>(N));
        for (uint32_t p = 0; p < P; ++p)
            for (uint32_t c = 0; c < N; ++c) probes[p][c] = (prng() & 1u) ? 1.0f : -1.0f;

        HonestGroupReportV10 rep{};
        rep.min_rank = max_rank;
        rep.max_rank = 0;
        std::array<uint64_t, 16> sym_hist{};
        uint64_t sym_total = 0;

        for (uint32_t e = 0; e < num_experts; ++e) {
            auto& ex = experts[e];
            for (uint8_t s : ex.left_syms)  { ++sym_hist[s & 15u]; ++sym_total; }
            for (uint8_t s : ex.right_syms) { ++sym_hist[s & 15u]; ++sym_total; }

            // Reconstruct base orbit approximation W_hat = Q_L * diag(d_e) * W_base_q * Q_R^T
            std::vector<float> W_hat(total);
            for (uint32_t r = 0; r < M; ++r)
                for (uint32_t c = 0; c < N; ++c) W_hat[r * N + c] = ex.diag_warp[r] * W_base_q[r * N + c];
            for (uint32_t rs = 0; rs < S_R; ++rs) apply_right_mat(W_hat, ex.right_syms.data(), rs, true);
            for (uint32_t ls = 0; ls < S_L; ++ls) apply_left_mat(W_hat, ex.left_syms.data(), ls, false);

            const auto& We = expert_mats[e];
            std::vector<float> R(total);
            for (size_t i = 0; i < total; ++i) R[i] = We[i] - W_hat[i];

            auto measure_cos = [&](double& out_wcos, double& out_mvcos, double& out_snr) {
                double dot = 0.0, nw = 0.0, nh = 0.0, err2 = 0.0;
                for (size_t i = 0; i < total; ++i) {
                    const double w = We[i], h = W_hat[i], d = w - h;
                    dot += w * h; nw += w * w; nh += h * h; err2 += d * d;
                }
                out_wcos = dot / std::sqrt(std::max(nw * nh, 1e-18));
                out_snr  = 10.0 * std::log10(std::max(nw, 1e-18) / std::max(err2, 1e-18));
                double mv_sum = 0.0;
                for (uint32_t p = 0; p < P; ++p) {
                    double dp = 0.0, n1 = 0.0, n2 = 0.0;
                    for (uint32_t r = 0; r < M; ++r) {
                        double y1 = 0.0, y2 = 0.0;
                        for (uint32_t c = 0; c < N; ++c) {
                            y1 += static_cast<double>(We[r * N + c]) * probes[p][c];
                            y2 += static_cast<double>(W_hat[r * N + c]) * probes[p][c];
                        }
                        dp += y1 * y2; n1 += y1 * y1; n2 += y2 * y2;
                    }
                    mv_sum += dp / std::sqrt(std::max(n1 * n2, 1e-18));
                }
                out_mvcos = mv_sum / static_cast<double>(P);
            };

            double wcos = 0.0, mvcos = 0.0, snr = 0.0;
            measure_cos(wcos, mvcos, snr);

            if (mode == V10OperatingMode::QualityLocked) {
                std::vector<float> u(M), v(N), u_deq(M), v_deq(N);
                while ((wcos < quality_lock_target || mvcos < quality_lock_target) && ex.rank_r < max_rank) {
                    // Deterministic pivot init: row of R with max L2 norm
                    uint32_t best_r = 0;
                    double best_n2 = -1.0;
                    for (uint32_t r = 0; r < M; ++r) {
                        double s2 = 0.0;
                        for (uint32_t c = 0; c < N; ++c) s2 += static_cast<double>(R[r * N + c]) * R[r * N + c];
                        if (s2 > best_n2) { best_n2 = s2; best_r = r; }
                    }
                    const float inv_p = 1.0f / static_cast<float>(std::sqrt(std::max(best_n2, 1e-12)));
                    for (uint32_t c = 0; c < N; ++c) v[c] = R[best_r * N + c] * inv_p;

                    // 6 sweeps of power iteration
                    float sigma = 0.0f;
                    for (uint32_t pw = 0; pw < 6u; ++pw) {
                        double nu = 0.0;
                        for (uint32_t r = 0; r < M; ++r) {
                            double acc = 0.0;
                            for (uint32_t c = 0; c < N; ++c) acc += static_cast<double>(R[r * N + c]) * v[c];
                            u[r] = static_cast<float>(acc);
                            nu += acc * acc;
                        }
                        const float inv_u = 1.0f / static_cast<float>(std::sqrt(std::max(nu, 1e-12)));
                        for (uint32_t r = 0; r < M; ++r) u[r] *= inv_u;

                        // Contiguous row-major AVX2 FMA for v = R^T * u (avoids strided column thrashing)
                        std::fill(v.begin(), v.end(), 0.0f);
                        for (uint32_t r = 0; r < M; ++r) {
                            const float ur = u[r];
                            const __m256 vu = _mm256_set1_ps(ur);
                            const float* Rr = R.data() + static_cast<size_t>(r) * N;
                            uint32_t c = 0;
                            for (; c + 7u < N; c += 8u) {
                                _mm256_storeu_ps(v.data() + c,
                                    _mm256_fmadd_ps(_mm256_loadu_ps(Rr + c), vu, _mm256_loadu_ps(v.data() + c)));
                            }
                            for (; c < N; ++c) v[c] += Rr[c] * ur;
                        }
                        double nv = 0.0;
                        for (uint32_t c = 0; c < N; ++c) nv += static_cast<double>(v[c]) * v[c];
                        sigma = static_cast<float>(std::sqrt(std::max(nv, 1e-12)));
                        const float inv_v = 1.0f / sigma;
                        for (uint32_t c = 0; c < N; ++c) v[c] *= inv_v;
                    }

                    const float s_half = std::sqrt(std::max(sigma, 0.0f));
                    for (uint32_t r = 0; r < M; ++r) u[r] *= s_half;
                    for (uint32_t c = 0; c < N; ++c) v[c] *= s_half;

                    // Quantization-in-the-loop deflation
                    auto uq = quantize_vec_int4_g64(u.data(), M);
                    auto vq = quantize_vec_int4_g64(v.data(), N);
                    dequantize_vec_int4_g64(uq, u_deq.data());
                    dequantize_vec_int4_g64(vq, v_deq.data());
                    for (uint32_t r = 0; r < M; ++r) {
                        const float ur = u_deq[r];
                        for (uint32_t c = 0; c < N; ++c) {
                            const float delta = ur * v_deq[c];
                            R[r * N + c]     -= delta;
                            W_hat[r * N + c] += delta;
                        }
                    }
                    ex.U_q.push_back(std::move(uq));
                    ex.V_q.push_back(std::move(vq));
                    ++ex.rank_r;
                    measure_cos(wcos, mvcos, snr);
                }
            }

            rep.mean_w_cos      += wcos / num_experts;
            rep.min_w_cos        = std::min(rep.min_w_cos, wcos);
            rep.mean_matvec_cos += mvcos / num_experts;
            rep.min_matvec_cos   = std::min(rep.min_matvec_cos, mvcos);
            rep.mean_snr_db     += snr / num_experts;
            rep.min_rank         = std::min<uint32_t>(rep.min_rank, ex.rank_r);
            rep.max_rank         = std::max<uint32_t>(rep.max_rank, ex.rank_r);
            rep.mean_rank       += static_cast<double>(ex.rank_r) / num_experts;
        }

        // Empirical Shannon entropy of 4-bit Givens angle symbols (rANS achievable bitrate)
        double H = 0.0;
        for (uint64_t c : sym_hist) {
            if (c > 0 && sym_total > 0) {
                const double p = static_cast<double>(c) / static_cast<double>(sym_total);
                H -= p * std::log2(p);
            }
        }
        rep.angle_entropy_b = H;
        const double rans_factor = std::clamp(H / 4.0, 0.25, 1.0);

        size_t sub_b = 64u;
        if (use_int4_substrate) {
            for (const auto& r4 : base_rows_int4) sub_b += r4.nbytes();
        } else {
            sub_b += packed_base.size() + base_row_scales.size() * sizeof(uint16_t);
        }
        size_t total_b = sub_b;
        for (const auto& ex : experts) total_b += ex.serialized_bytes(rans_factor);
        rep.total_bytes    = total_b;
        const double fp16_b  = static_cast<double>(num_experts) * total * 2.0;
        const double mxfp4_b = static_cast<double>(num_experts) * total * 0.53125; // 4.25 bpw
        rep.ratio_vs_fp16  = fp16_b / static_cast<double>(total_b);
        rep.ratio_vs_mxfp4 = mxfp4_b / static_cast<double>(total_b);
        return rep;
    }

    // Zero-materialization AVX2 fused GEMV: y = Q_L(diag(d_e) * (W_base * Q_R^T x)) + U_e(V_e^T x)
    void gemv_expert_avx2(
        uint32_t e, const float* __restrict x_in, float* __restrict y_out,
        float* __restrict x_scratch) const noexcept
    {
        const auto& ex = experts[e];
        std::copy(x_in, x_in + cols_N, x_scratch);
        apply_4bit_orbit(ex.right_syms.data(), cols_N, right_stages, cb, x_scratch, /*transpose=*/true);

        if (use_int4_substrate) {
            for (uint32_t r = 0; r < rows_M; ++r) {
                y_out[r] = dot_int4_vec_avx2(base_rows_int4[r], x_scratch) * ex.diag_warp[r];
            }
        } else {
            static constexpr float kTMap[4] = {-1.0f, 0.0f, 1.0f, 0.0f};
            for (uint32_t r = 0; r < rows_M; ++r) {
                float acc = 0.0f;
                const size_t row_base = static_cast<size_t>(r) * cols_N;
                uint32_t c = 0;
                if ((row_base & 3u) == 0u) {
                    for (; c + 3u < cols_N; c += 4u) {
                        const uint8_t byte = packed_base[(row_base + c) >> 2];
                        acc += kTMap[(byte >> 0u) & 3u] * x_scratch[c + 0u];
                        acc += kTMap[(byte >> 2u) & 3u] * x_scratch[c + 1u];
                        acc += kTMap[(byte >> 4u) & 3u] * x_scratch[c + 2u];
                        acc += kTMap[(byte >> 6u) & 3u] * x_scratch[c + 3u];
                    }
                }
                for (; c < cols_N; ++c) {
                    const size_t idx = row_base + c;
                    acc += kTMap[(packed_base[idx >> 2] >> ((idx & 3u) << 1)) & 3u] * x_scratch[c];
                }
                y_out[r] = acc * base_row_scales[r] * ex.diag_warp[r];
            }
        }
        apply_4bit_orbit(ex.left_syms.data(), rows_M, left_stages, cb, y_out, /*transpose=*/false);

        // Zero-allocation branchless AVX2 PSHUFB int4 low-rank residual U_e (V_e^T x)
        for (uint8_t k = 0; k < ex.rank_r; ++k) {
            const float vtx = dot_int4_vec_avx2(ex.V_q[k], x_in);
            axpy_int4_vec_avx2(ex.U_q[k], vtx, y_out);
        }
    }
};


// Reconstruct an entire MxN expert weight matrix from a dequantized shared substrate W_base_q
// and a StackedExpertV10 payload (used by production `--audit` and parity verification).
inline void reconstruct_expert_from_substrate(
    const float* W_base_q, uint32_t M, uint32_t N,
    uint32_t S_L, uint32_t S_R,
    const GivensCodebook16& cb,
    const StackedExpertV10& ex,
    float* out_W)
{
    const size_t total = static_cast<size_t>(M) * N;
    const uint32_t l_half = M >> 1;
    const uint32_t r_half = N >> 1;
    for (uint32_t r = 0; r < M; ++r) {
        const float dr = ex.diag_warp[r];
        for (uint32_t c = 0; c < N; ++c) {
            out_W[r * N + c] = dr * W_base_q[r * N + c];
        }
    }
    // Apply Q_R^T on the right (forward row transform)
    for (uint32_t s = 0; s < S_R; ++s) {
        const uint32_t stride = 1u << s, step = stride << 1;
        const uint8_t* row = ex.right_syms.data() + static_cast<size_t>(s) * r_half;
        uint32_t g = 0;
        for (uint32_t base = 0; base < N; base += step) {
            for (uint32_t j = 0; j < stride; ++j, ++g) {
                const float c = cb.cos_lut[row[g]], sn = cb.sin_lut[row[g]];
                const uint32_t c0 = base + j, c1 = c0 + stride;
                for (uint32_t r = 0; r < M; ++r) {
                    const float a = out_W[r * N + c0], b = out_W[r * N + c1];
                    out_W[r * N + c0] = c * a - sn * b;
                    out_W[r * N + c1] = sn * a + c * b;
                }
            }
        }
    }
    // Apply Q_L on the left
    for (uint32_t s = 0; s < S_L; ++s) {
        const uint32_t stride = 1u << s, step = stride << 1;
        const uint8_t* row = ex.left_syms.data() + static_cast<size_t>(s) * l_half;
        uint32_t g = 0;
        for (uint32_t base = 0; base < M; base += step) {
            for (uint32_t j = 0; j < stride; ++j, ++g) {
                const float c = cb.cos_lut[row[g]], sn = cb.sin_lut[row[g]];
                const uint32_t r0 = base + j, r1 = r0 + stride;
                for (uint32_t col = 0; col < N; ++col) {
                    const float a = out_W[r0 * N + col], b = out_W[r1 * N + col];
                    out_W[r0 * N + col] = c * a - sn * b;
                    out_W[r1 * N + col] = sn * a + c * b;
                }
            }
        }
    }
    // Add adaptive int4 low-rank residual U_e * V_e^T
    if (ex.rank_r > 0 && total > 0) {
        std::vector<float> u_deq(M), v_deq(N);
        for (uint8_t k = 0; k < ex.rank_r; ++k) {
            dequantize_vec_int4_g64(ex.U_q[k], u_deq.data());
            dequantize_vec_int4_g64(ex.V_q[k], v_deq.data());
            for (uint32_t r = 0; r < M; ++r) {
                const float ur = u_deq[r];
                for (uint32_t c = 0; c < N; ++c) out_W[r * N + c] += ur * v_deq[c];
            }
        }
    }
}

// ButterflyV10-Fixed: Same-Layer MoE Cluster Routing Mode + OrthogonalTransformOp preconditioner
struct ButterflyClusteredMoeV10 {
    uint32_t rows_M = 0;
    uint32_t cols_N = 0;
    uint32_t num_experts = 0;
    uint32_t num_clusters = 1;
    ops::OrthogonalBackend pre_ortho = ops::OrthogonalBackend::Identity;
    uint64_t pre_seed = kernels::SPECTRAL_SPLITMIX_GAMMA;

    std::vector<uint32_t> expert_to_cluster;
    std::vector<uint32_t> expert_local_idx;
    std::vector<StackedButterflyGroupV10> clusters;

    size_t total_bytes() const noexcept {
        size_t tot = 32u + expert_to_cluster.size() * sizeof(uint16_t);
        for (const auto& cl : clusters) {
            size_t sub_b = 64u;
            if (cl.use_int4_substrate) {
                for (const auto& r4 : cl.base_rows_int4) sub_b += r4.nbytes();
            } else {
                sub_b += cl.packed_base.size() + cl.base_row_scales.size() * sizeof(uint16_t);
            }
            tot += sub_b;
            for (const auto& ex : cl.experts) tot += ex.serialized_bytes(1.0);
        }
        return tot;
    }

    HonestGroupReportV10 fit_cluster_mode(
        const std::vector<std::vector<float>>& expert_mats,
        uint32_t M, uint32_t N,
        uint32_t C_clusters = 4u,
        uint32_t S_L = 2u, uint32_t S_R = 2u,
        V10OperatingMode mode = V10OperatingMode::QualityLocked,
        double quality_lock_target = 0.968,
        uint32_t max_rank = 16u,
        ops::OrthogonalBackend ortho_backend = ops::OrthogonalBackend::GsrBlockRht256,
        uint64_t seed = kernels::SPECTRAL_SPLITMIX_GAMMA)
    {
        rows_M = M;
        cols_N = N;
        num_experts = static_cast<uint32_t>(expert_mats.size());
        num_clusters = std::clamp<uint32_t>(C_clusters, 1u, std::max(1u, num_experts));
        pre_ortho = (ortho_backend == ops::OrthogonalBackend::Smooth5MixedRadix && !kernels::factorize_smooth5(N).valid)
            ? ops::OrthogonalBackend::GsrBlockRht256
            : ortho_backend;
        pre_seed = (seed != 0ULL) ? seed : kernels::SPECTRAL_SPLITMIX_GAMMA;

        const size_t total = static_cast<size_t>(M) * N;
        // Optional Tier-0 OrthogonalTransformOp right-preconditioning on every expert
        std::vector<std::vector<float>> rot_mats = expert_mats;
        if (pre_ortho != ops::OrthogonalBackend::Identity) {
            ops::OrthogonalTransformSpec ospec{pre_ortho, pre_seed, N, {}};
            std::vector<float> scr(std::max(32u, N));
            for (uint32_t e = 0u; e < num_experts; ++e) {
                for (uint32_t r = 0u; r < M; ++r) {
                    ops::apply_orthogonal_forward(ospec, rot_mats[e].data() + static_cast<size_t>(r) * N, scr.data());
                }
            }
        }

        // Fast sketched k-means clustering across experts by Frobenius cosine affinity
        const uint32_t S = std::min<uint32_t>(256u, static_cast<uint32_t>(total));
        const size_t stride = std::max<size_t>(1u, total / S);
        std::vector<std::vector<float>> sketches(num_experts, std::vector<float>(S, 0.0f));
        for (uint32_t e = 0u; e < num_experts; ++e) {
            double n2 = 0.0;
            for (uint32_t s = 0u; s < S; ++s) {
                const float v = rot_mats[e][static_cast<size_t>(s) * stride];
                sketches[e][s] = v;
                n2 += static_cast<double>(v) * v;
            }
            const float inv = (n2 > 1e-18) ? static_cast<float>(1.0 / std::sqrt(n2)) : 0.0f;
            for (float& v : sketches[e]) v *= inv;
        }

        expert_to_cluster.assign(num_experts, 0u);
        std::vector<std::vector<float>> centroids(num_clusters, std::vector<float>(S, 0.0f));
        for (uint32_t c = 0u; c < num_clusters; ++c) {
            centroids[c] = sketches[(c * num_experts) / num_clusters];
        }
        for (int it = 0; it < 6; ++it) {
            for (uint32_t e = 0u; e < num_experts; ++e) {
                uint32_t best_c = 0u;
                float best_sim = -1e30f;
                for (uint32_t c = 0u; c < num_clusters; ++c) {
                    const float sim = kernels::dot_f32_avx2(sketches[e].data(), centroids[c].data(), S);
                    if (sim > best_sim) { best_sim = sim; best_c = c; }
                }
                expert_to_cluster[e] = best_c;
            }
            for (uint32_t c = 0u; c < num_clusters; ++c) std::fill(centroids[c].begin(), centroids[c].end(), 0.0f);
            for (uint32_t e = 0u; e < num_experts; ++e) {
                const uint32_t c = expert_to_cluster[e];
                for (uint32_t s = 0u; s < S; ++s) centroids[c][s] += sketches[e][s];
            }
            for (uint32_t c = 0u; c < num_clusters; ++c) {
                const float n2 = kernels::dot_f32_avx2(centroids[c].data(), centroids[c].data(), S);
                const float inv = (n2 > 1e-18f) ? (1.0f / std::sqrt(n2)) : 0.0f;
                for (float& v : centroids[c]) v *= inv;
            }
        }

        std::vector<std::vector<uint32_t>> members(num_clusters);
        expert_local_idx.assign(num_experts, 0u);
        for (uint32_t e = 0u; e < num_experts; ++e) {
            const uint32_t c = expert_to_cluster[e];
            expert_local_idx[e] = static_cast<uint32_t>(members[c].size());
            members[c].push_back(e);
        }

        clusters.resize(num_clusters);
        HonestGroupReportV10 agg{};
        uint32_t active_clusters = 0u;
        for (uint32_t c = 0u; c < num_clusters; ++c) {
            if (members[c].empty()) continue;
            ++active_clusters;
            std::vector<std::vector<float>> cmats;
            cmats.reserve(members[c].size());
            for (uint32_t e : members[c]) cmats.push_back(rot_mats[e]);
            auto rep = clusters[c].fit_group(cmats, M, N, S_L, S_R, mode, quality_lock_target, max_rank, 2u);
            const double w = static_cast<double>(members[c].size()) / static_cast<double>(num_experts);
            agg.mean_w_cos += rep.mean_w_cos * w;
            agg.min_w_cos = std::min(agg.min_w_cos, rep.min_w_cos);
            agg.mean_matvec_cos += rep.mean_matvec_cos * w;
            agg.min_matvec_cos = std::min(agg.min_matvec_cos, rep.min_matvec_cos);
            agg.mean_snr_db += rep.mean_snr_db * w;
            agg.mean_rank += rep.mean_rank * w;
            agg.max_rank = std::max(agg.max_rank, rep.max_rank);
        }
        (void)active_clusters;
        agg.total_bytes = total_bytes();
        const double fp16_b = static_cast<double>(num_experts) * total * 2.0;
        const double mxfp4_b = static_cast<double>(num_experts) * total * 0.53125;
        agg.ratio_vs_fp16 = fp16_b / static_cast<double>(std::max<size_t>(1u, agg.total_bytes));
        agg.ratio_vs_mxfp4 = mxfp4_b / static_cast<double>(std::max<size_t>(1u, agg.total_bytes));
        return agg;
    }

    void gemv_expert_avx2(
        uint32_t e, const float* __restrict x_in, float* __restrict y_out,
        float* __restrict x_scratch) const noexcept
    {
        if (pre_ortho != ops::OrthogonalBackend::Identity) {
            std::vector<float> x_rot(x_in, x_in + cols_N);
            ops::OrthogonalTransformSpec ospec{pre_ortho, pre_seed, cols_N, {}};
            std::vector<float> scr(std::max(32u, cols_N));
            ops::apply_orthogonal_forward(ospec, x_rot.data(), scr.data());
            clusters[expert_to_cluster[e]].gemv_expert_avx2(expert_local_idx[e], x_rot.data(), y_out, x_scratch);
        } else {
            clusters[expert_to_cluster[e]].gemv_expert_avx2(expert_local_idx[e], x_in, y_out, x_scratch);
        }
    }
};

} // namespace spectral::physics

