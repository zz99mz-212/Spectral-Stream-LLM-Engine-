#pragma once
// Spectral-Stream-CPP v10.0: ButterflyMoE Shared-Substrate + O(d log d) Givens-Orbit Engine
//
// Breaks Industry Assumption #2 ("MoE experts are independent O(d^2) blocks"):
//   W_e = B(phi_e) * W_base * B(theta_e)^T
// where W_base is ONE shared ternary/2-bit quantized substrate and each expert e stores
// only O(d log d) int8 Givens rotation angles (phi_e, theta_e) plus per-expert scale.
//
// Memory scaling for N_E = 384 routed experts (DeepSeek-V4.1-Flash):
//   Native MXFP4 (4.25 bpw): 384 * R * C * 0.53125 B
//   ButterflyMoE (1.58 bpw shared + K-stage int8 orbits):
//     R * C * 0.25 B + 384 * (R/2 * log2(R) + C/2 * log2(C)) B
//   -> 20x-40x over native MXFP4 (80x-150x over FP16) with zero naive-averaging collapse.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../ops/orthogonal_transform.hpp"

namespace spectral::physics {

struct ButterflyOrbitAngles {
    uint32_t dim = 0;
    uint32_t stages = 0; // <= log2(dim)
    std::vector<int8_t> theta_q8; // stages * (dim / 2), mapped [-127, 127] -> [-pi/2, pi/2]

    static constexpr float kHalfPi = 1.5707963267948966f;

    static inline int8_t quantize(float rad) noexcept {
        const float clamped = std::clamp(rad / kHalfPi, -1.0f, 1.0f);
        return static_cast<int8_t>(std::lrintf(clamped * 127.0f));
    }

    static inline float dequantize(int8_t q) noexcept {
        return (static_cast<float>(q) / 127.0f) * kHalfPi;
    }

    size_t nbytes() const noexcept { return theta_q8.size(); }
};

struct ButterflySharedSubstrate {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t num_experts = 0;
    uint32_t left_stages = 0;
    uint32_t right_stages = 0;

    // 2-bit packed ternary/quaternary substrate: 4 weights per byte {-1, 0, +1} or 2-bit
    std::vector<uint8_t> packed_base;
    AlignedVec<float> row_scales;

    std::vector<ButterflyOrbitAngles> left_orbits;
    std::vector<ButterflyOrbitAngles> right_orbits;
    std::vector<float> expert_scales;

    size_t substrate_bytes() const noexcept {
        return packed_base.size() + row_scales.size() * sizeof(uint16_t);
    }

    size_t orbits_bytes() const noexcept {
        size_t b = expert_scales.size() * sizeof(uint16_t);
        for (const auto& o : left_orbits)  b += o.nbytes();
        for (const auto& o : right_orbits) b += o.nbytes();
        return b;
    }

    size_t total_bytes() const noexcept {
        return 64 + substrate_bytes() + orbits_bytes();
    }
};

// In-place O(d * stages) butterfly rotation B(theta) * v (or B(theta)^T * v if transpose=true).
// Strictly orthogonal: ||B(theta) v||_2 == ||v||_2.
inline void apply_butterfly_orbit_f32(
    const ButterflyOrbitAngles& orbit,
    float* __restrict v,
    bool transpose = false) noexcept
{
    const uint32_t dim = orbit.dim;
    const uint32_t half = dim >> 1;
    const uint32_t S = orbit.stages;
    if (S == 0 || dim < 2) return;

    for (uint32_t iter = 0; iter < S; ++iter) {
        const uint32_t s = transpose ? (S - 1u - iter) : iter;
        const uint32_t stride = 1u << s;
        const uint32_t step = stride << 1;
        const int8_t* q_row = orbit.theta_q8.data() + static_cast<size_t>(s) * half;

        uint32_t g = 0;
        for (uint32_t base = 0; base < dim; base += step) {
            for (uint32_t j = 0; j < stride; ++j, ++g) {
                const float ang = ButterflyOrbitAngles::dequantize(q_row[g]);
                const float c = std::cos(ang);
                const float sn = transpose ? -std::sin(ang) : std::sin(ang);
                const float a = v[base + j];
                const float b = v[base + j + stride];
                v[base + j]          = c * a - sn * b;
                v[base + j + stride] = sn * a + c * b;
            }
        }
    }
}

// Pack float matrix into ternary {-1, 0, +1} 2-bit codes (4 weights/byte) with AbsMean row scales.
inline void pack_ternary_substrate(
    const float* W_base, uint32_t rows, uint32_t cols,
    std::vector<uint8_t>& packed_out, AlignedVec<float>& scales_out)
{
    const size_t total = static_cast<size_t>(rows) * cols;
    packed_out.assign((total + 3u) >> 2, 0u);
    scales_out.resize(rows);

    for (uint32_t r = 0; r < rows; ++r) {
        const float* row = W_base + static_cast<size_t>(r) * cols;
        double abs_sum = 0.0;
        for (uint32_t c = 0; c < cols; ++c) abs_sum += std::abs(static_cast<double>(row[c]));
        const float scale = static_cast<float>(std::max(abs_sum / static_cast<double>(cols), 1e-8));
        scales_out[r] = scale;
        const float inv = 1.0f / scale;

        for (uint32_t c = 0; c < cols; ++c) {
            const float n = row[c] * inv;
            uint8_t code = 1u; // 0 -> 1, -1 -> 0, +1 -> 2
            if (n > 0.5f) code = 2u;
            else if (n < -0.5f) code = 0u;
            const size_t idx = static_cast<size_t>(r) * cols + c;
            packed_out[idx >> 2] |= static_cast<uint8_t>(code << ((idx & 3u) << 1));
        }
    }
}

inline void dequantize_ternary_substrate(
    const ButterflySharedSubstrate& sub, std::vector<float>& out)
{
    const uint32_t R = sub.rows;
    const uint32_t C = sub.cols;
    const size_t total = static_cast<size_t>(R) * C;
    out.resize(total);
    static constexpr float kMap[4] = {-1.0f, 0.0f, 1.0f, 0.0f};
    const uint8_t* __restrict packed = sub.packed_base.data();
    float* __restrict dst = out.data();

#if defined(__AVX2__) && defined(__FMA__)
    const __m256  v_kmap   = _mm256_setr_ps(-1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    const __m256i v_shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i v_mask3  = _mm256_set1_epi32(3);
#endif

    for (uint32_t r = 0; r < R; ++r) {
        const float sc = sub.row_scales[r];
        const size_t row_base = static_cast<size_t>(r) * C;
        float* __restrict out_row = dst + row_base;
        uint32_t c = 0;

#if defined(__AVX2__) && defined(__FMA__)
        while (c < C && ((row_base + c) & 3u) != 0u) {
            const size_t idx = row_base + c;
            const uint8_t code = (packed[idx >> 2] >> ((idx & 3u) << 1)) & 3u;
            out_row[c] = kMap[code] * sc;
            ++c;
        }
        const __m256 v_lut = _mm256_mul_ps(v_kmap, _mm256_set1_ps(sc));
        for (; c + 16u <= C; c += 16u) {
            uint32_t w32 = 0;
            std::memcpy(&w32, packed + ((row_base + c) >> 2), sizeof(w32));
            const __m256i c0 = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w32 & 0xFFFFu)), v_shifts), v_mask3);
            const __m256i c1 = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w32 >> 16u)), v_shifts), v_mask3);
            _mm256_storeu_ps(out_row + c,      _mm256_permutevar8x32_ps(v_lut, c0));
            _mm256_storeu_ps(out_row + c + 8u, _mm256_permutevar8x32_ps(v_lut, c1));
        }
        for (; c + 8u <= C; c += 8u) {
            uint16_t w16 = 0;
            std::memcpy(&w16, packed + ((row_base + c) >> 2), sizeof(w16));
            const __m256i c0 = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w16)), v_shifts), v_mask3);
            _mm256_storeu_ps(out_row + c, _mm256_permutevar8x32_ps(v_lut, c0));
        }
#endif
        for (; c < C; ++c) {
            const size_t idx = row_base + c;
            const uint8_t code = (packed[idx >> 2] >> ((idx & 3u) << 1)) & 3u;
            out_row[c] = kMap[code] * sc;
        }
    }
}

// Fit a multi-stage Givens orbit to align target matrix T to base matrix W_base:
//   min_{phi, theta} || B(phi) * W_base * B(theta)^T - T ||_F^2
// Uses exact layer-by-layer alternating coordinate descent (peeling outer->inner stages)
// so every 2x2 Givens angle has a closed-form atan2 optimum. Zero GPU required!
inline void fit_butterfly_orbit_to_expert(
    const float* W_base, const float* T_expert,
    uint32_t rows, uint32_t cols,
    uint32_t left_stages, uint32_t right_stages,
    ButterflyOrbitAngles& left_out,
    ButterflyOrbitAngles& right_out,
    float& scale_out,
    uint32_t coord_iters = 4)
{
    left_out.dim = rows;
    left_out.stages = left_stages;
    left_out.theta_q8.assign(static_cast<size_t>(left_stages) * (rows >> 1), 0);

    right_out.dim = cols;
    right_out.stages = right_stages;
    right_out.theta_q8.assign(static_cast<size_t>(right_stages) * (cols >> 1), 0);

    const size_t total = static_cast<size_t>(rows) * cols;
    const uint32_t l_half = rows >> 1;
    const uint32_t r_half = cols >> 1;

    // Pre-allocated reusable scratch buffers (zero inner-loop heap allocations)
    std::vector<float> W_rot(total);
    std::vector<float> P(total);
    std::vector<float> cos_buf(std::max(l_half, r_half));
    std::vector<float> sin_buf(std::max(l_half, r_half));
    std::vector<float> a_cos_buf(r_half);
    std::vector<float> b_sin_buf(r_half);

    // Exact 256-entry int8_t angle cos/sin LUT (eliminates libm trig in inner loops, bit-identical)
    struct TrigLut256 {
        float c[256];
        float s[256];
        TrigLut256() noexcept {
            for (int q = -128; q <= 127; ++q) {
                const float ang = ButterflyOrbitAngles::dequantize(static_cast<int8_t>(q));
                c[static_cast<uint8_t>(static_cast<int8_t>(q))] = std::cos(ang);
                s[static_cast<uint8_t>(static_cast<int8_t>(q))] = std::sin(ang);
            }
        }
    };
    static const TrigLut256 kTrigLut{};

    auto apply_left_stage = [&](float* __restrict A, uint32_t s, const int8_t* q_row, bool trans) {
        const uint32_t stride = 1u << s;
        const uint32_t step = stride << 1;
        uint32_t g = 0;
        for (uint32_t base = 0; base < rows; base += step) {
            for (uint32_t j = 0; j < stride; ++j, ++g) {
                const uint8_t qi = static_cast<uint8_t>(q_row[g]);
                const float ca = kTrigLut.c[qi];
                const float sa = trans ? -kTrigLut.s[qi] : kTrigLut.s[qi];
                float* __restrict row0 = A + static_cast<size_t>(base + j) * cols;
                float* __restrict row1 = A + static_cast<size_t>(base + j + stride) * cols;
                uint32_t c = 0;
#if defined(__AVX2__) && defined(__FMA__)
                const __m256 vca = _mm256_set1_ps(ca);
                const __m256 vsa = _mm256_set1_ps(sa);
                for (; c + 8u <= cols; c += 8u) {
                    const __m256 va = _mm256_loadu_ps(row0 + c);
                    const __m256 vb = _mm256_loadu_ps(row1 + c);
                    const __m256 na = _mm256_fmsub_ps(vca, va, _mm256_mul_ps(vsa, vb));
                    const __m256 nb = _mm256_fmadd_ps(vsa, va, _mm256_mul_ps(vca, vb));
                    _mm256_storeu_ps(row0 + c, na);
                    _mm256_storeu_ps(row1 + c, nb);
                }
#endif
                for (; c < cols; ++c) {
                    const float a = row0[c], b = row1[c];
                    row0[c] = ca * a - sa * b;
                    row1[c] = sa * a + ca * b;
                }
            }
        }
    };

    // Right-multiply A <- A * R_s^T (if forward_row=true, i.e. forward row transform R_s * row)
    // or A <- A * R_s (if forward_row=false, i.e. inverse row transform R_s^T * row)
    auto apply_right_stage = [&](float* __restrict A, uint32_t s, const int8_t* q_col, bool forward_row) {
        const uint32_t stride = 1u << s;
        const uint32_t step = stride << 1;
        for (uint32_t g = 0; g < r_half; ++g) {
            const uint8_t qi = static_cast<uint8_t>(q_col[g]);
            cos_buf[g] = kTrigLut.c[qi];
            sin_buf[g] = forward_row ? kTrigLut.s[qi] : -kTrigLut.s[qi];
        }
        const float* __restrict cb = cos_buf.data();
        const float* __restrict sb = sin_buf.data();
        for (uint32_t r = 0; r < rows; ++r) {
            float* __restrict row = A + static_cast<size_t>(r) * cols;
            uint32_t g = 0;
            for (uint32_t base = 0; base < cols; base += step) {
                uint32_t j = 0;
#if defined(__AVX2__) && defined(__FMA__)
                if (stride >= 8u) {
                    for (; j + 8u <= stride; j += 8u, g += 8u) {
                        const __m256 vca = _mm256_loadu_ps(cb + g);
                        const __m256 vsa = _mm256_loadu_ps(sb + g);
                        const __m256 va  = _mm256_loadu_ps(row + base + j);
                        const __m256 vb  = _mm256_loadu_ps(row + base + j + stride);
                        const __m256 na  = _mm256_fmsub_ps(vca, va, _mm256_mul_ps(vsa, vb));
                        const __m256 nb  = _mm256_fmadd_ps(vsa, va, _mm256_mul_ps(vca, vb));
                        _mm256_storeu_ps(row + base + j, na);
                        _mm256_storeu_ps(row + base + j + stride, nb);
                    }
                }
#endif
                for (; j < stride; ++j, ++g) {
                    const float ca = cb[g], sa = sb[g];
                    const float a = row[base + j], b = row[base + j + stride];
                    row[base + j]          = ca * a - sa * b;
                    row[base + j + stride] = sa * a + ca * b;
                }
            }
        }
    };

    for (uint32_t it = 0; it < coord_iters; ++it) {
        // 1. Optimize each left stage s from 0..left_stages-1 with exact sandwiches:
        //    max_{L_s} < L_s * (L_{s-1}..L_0 * W_base * B(theta)^T), (L_{s+1}^T..L_{S-1}^T * T) >
        std::memcpy(W_rot.data(), W_base, total * sizeof(float));
        for (uint32_t rs = 0; rs < right_stages; ++rs) {
            apply_right_stage(W_rot.data(), rs, right_out.theta_q8.data() + static_cast<size_t>(rs) * r_half, true);
        }
        for (uint32_t s = 0; s < left_stages; ++s) {
            // Compute target peeled from outside down to s+1: P = L_{s+1}^T .. L_{S-1}^T T
            std::memcpy(P.data(), T_expert, total * sizeof(float));
            for (uint32_t k = left_stages; k-- > s + 1u; ) {
                apply_left_stage(P.data(), k, left_out.theta_q8.data() + static_cast<size_t>(k) * l_half, true);
            }
            const uint32_t stride = 1u << s;
            const uint32_t step = stride << 1;
            int8_t* q_row = left_out.theta_q8.data() + static_cast<size_t>(s) * l_half;
            uint32_t g = 0;
            for (uint32_t base = 0; base < rows; base += step) {
                for (uint32_t j = 0; j < stride; ++j, ++g) {
                    const float* __restrict w0 = W_rot.data() + static_cast<size_t>(base + j) * cols;
                    const float* __restrict w1 = W_rot.data() + static_cast<size_t>(base + j + stride) * cols;
                    const float* __restrict p0 = P.data()     + static_cast<size_t>(base + j) * cols;
                    const float* __restrict p1 = P.data()     + static_cast<size_t>(base + j + stride) * cols;
                    double A_cos = 0.0, B_sin = 0.0;
                    uint32_t c = 0;
#if defined(__AVX2__) && defined(__FMA__)
                    __m256 vac = _mm256_setzero_ps();
                    __m256 vbs = _mm256_setzero_ps();
                    for (; c + 8u <= cols; c += 8u) {
                        const __m256 vw0 = _mm256_loadu_ps(w0 + c);
                        const __m256 vw1 = _mm256_loadu_ps(w1 + c);
                        const __m256 vp0 = _mm256_loadu_ps(p0 + c);
                        const __m256 vp1 = _mm256_loadu_ps(p1 + c);
                        vac = _mm256_fmadd_ps(vw0, vp0, vac);
                        vac = _mm256_fmadd_ps(vw1, vp1, vac);
                        vbs = _mm256_fmadd_ps(vw0, vp1, vbs);
                        vbs = _mm256_fnmadd_ps(vw1, vp0, vbs);
                    }
                    A_cos = static_cast<double>(simd::hsum256_ps(vac));
                    B_sin = static_cast<double>(simd::hsum256_ps(vbs));
#endif
                    for (; c < cols; ++c) {
                        const double dw0 = w0[c], dw1 = w1[c];
                        const double dp0 = p0[c], dp1 = p1[c];
                        A_cos += dw0 * dp0 + dw1 * dp1;
                        B_sin += dw0 * dp1 - dw1 * dp0;
                    }
                    q_row[g] = ButterflyOrbitAngles::quantize(static_cast<float>(std::atan2(B_sin, A_cos)));
                }
            }
            apply_left_stage(W_rot.data(), s, q_row, false);
        }

        // 2. Optimize each right stage s from 0..right_stages-1 with exact sandwiches:
        //    B(phi) * W_base * R_0^T .. R_{S-1}^T  ~  T
        std::memcpy(W_rot.data(), W_base, total * sizeof(float));
        for (uint32_t ls = 0; ls < left_stages; ++ls) {
            apply_left_stage(W_rot.data(), ls, left_out.theta_q8.data() + static_cast<size_t>(ls) * l_half, false);
        }
        for (uint32_t s = 0; s < right_stages; ++s) {
            std::memcpy(P.data(), T_expert, total * sizeof(float));
            for (uint32_t k = right_stages; k-- > s + 1u; ) {
                apply_right_stage(P.data(), k, right_out.theta_q8.data() + static_cast<size_t>(k) * r_half, false);
            }
            const uint32_t stride = 1u << s;
            const uint32_t step = stride << 1;
            int8_t* q_col = right_out.theta_q8.data() + static_cast<size_t>(s) * r_half;
            std::fill(a_cos_buf.begin(), a_cos_buf.end(), 0.0f);
            std::fill(b_sin_buf.begin(), b_sin_buf.end(), 0.0f);
            float* __restrict ac_ptr = a_cos_buf.data();
            float* __restrict bs_ptr = b_sin_buf.data();
            for (uint32_t r = 0; r < rows; ++r) {
                const float* __restrict wl_row = W_rot.data() + static_cast<size_t>(r) * cols;
                const float* __restrict p_row  = P.data()     + static_cast<size_t>(r) * cols;
                uint32_t g = 0;
                for (uint32_t base = 0; base < cols; base += step) {
                    uint32_t j = 0;
#if defined(__AVX2__) && defined(__FMA__)
                    if (stride >= 8u) {
                        for (; j + 8u <= stride; j += 8u, g += 8u) {
                            const __m256 vw0 = _mm256_loadu_ps(wl_row + base + j);
                            const __m256 vw1 = _mm256_loadu_ps(wl_row + base + j + stride);
                            const __m256 vp0 = _mm256_loadu_ps(p_row  + base + j);
                            const __m256 vp1 = _mm256_loadu_ps(p_row  + base + j + stride);
                            __m256 vac = _mm256_loadu_ps(ac_ptr + g);
                            __m256 vbs = _mm256_loadu_ps(bs_ptr + g);
                            vac = _mm256_fmadd_ps(vw0, vp0, vac);
                            vac = _mm256_fmadd_ps(vw1, vp1, vac);
                            vbs = _mm256_fmadd_ps(vw0, vp1, vbs);
                            vbs = _mm256_fnmadd_ps(vw1, vp0, vbs);
                            _mm256_storeu_ps(ac_ptr + g, vac);
                            _mm256_storeu_ps(bs_ptr + g, vbs);
                        }
                    }
#endif
                    for (; j < stride; ++j, ++g) {
                        const float w0 = wl_row[base + j], w1 = wl_row[base + j + stride];
                        const float p0 = p_row[base + j],  p1 = p_row[base + j + stride];
                        ac_ptr[g] += w0 * p0 + w1 * p1;
                        bs_ptr[g] += w0 * p1 - w1 * p0;
                    }
                }
            }
            for (uint32_t g = 0; g < r_half; ++g) {
                q_col[g] = ButterflyOrbitAngles::quantize(std::atan2(bs_ptr[g], ac_ptr[g]));
            }
            apply_right_stage(W_rot.data(), s, q_col, true);
        }
    }

    // Optimal scalar gain alpha = <B(phi)*W_base*B(theta)^T, T> / ||W_base||_F^2
    if (coord_iters == 0u) {
        std::memcpy(W_rot.data(), W_base, total * sizeof(float));
        for (uint32_t rs = 0; rs < right_stages; ++rs)
            apply_right_stage(W_rot.data(), rs, right_out.theta_q8.data() + static_cast<size_t>(rs) * r_half, true);
        for (uint32_t ls = 0; ls < left_stages; ++ls)
            apply_left_stage(W_rot.data(), ls, left_out.theta_q8.data() + static_cast<size_t>(ls) * l_half, false);
    }

    const double dot   = static_cast<double>(simd::dot_f32_avx2(W_rot.data(), T_expert, total));
    const double norm2 = static_cast<double>(simd::dot_f32_avx2(W_rot.data(), W_rot.data(), total));
    scale_out = static_cast<float>(dot / std::max(norm2, 1e-12));
}

// Fused ButterflyMoE GEMV: y = alpha_e * B(phi_e) * W_base_ternary * B(theta_e)^T * x
// Zero full-matrix materialization! Runs in O(R*C/4 bytes + (R+C) log d) ops.
inline void butterfly_moe_gemv_f32(
    const ButterflySharedSubstrate& sub,
    uint32_t expert_id,
    const float* __restrict x_in,
    float* __restrict y_out,
    float* __restrict x_scratch) noexcept
{
    const uint32_t R = sub.rows;
    const uint32_t C = sub.cols;
    std::copy(x_in, x_in + C, x_scratch);
    apply_butterfly_orbit_f32(sub.right_orbits[expert_id], x_scratch, /*transpose=*/true);

    static constexpr float kMap[4] = {-1.0f, 0.0f, 1.0f, 0.0f};
    const float alpha = sub.expert_scales[expert_id];
    const uint8_t* __restrict packed = sub.packed_base.data();

#if defined(__AVX2__) && defined(__FMA__)
    const __m256  v_kmap   = _mm256_setr_ps(-1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    const __m256i v_shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i v_mask3  = _mm256_set1_epi32(3);
#endif

    for (uint32_t r = 0; r < R; ++r) {
        float acc = 0.0f;
        const size_t row_base = static_cast<size_t>(r) * C;
        uint32_t c = 0;

#if defined(__AVX2__) && defined(__FMA__)
        while (c < C && ((row_base + c) & 3u) != 0u) {
            const size_t idx = row_base + c;
            const uint8_t code = (packed[idx >> 2] >> ((idx & 3u) << 1)) & 3u;
            acc += kMap[code] * x_scratch[c];
            ++c;
        }
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (; c + 32u <= C; c += 32u) {
            uint64_t w64 = 0;
            std::memcpy(&w64, packed + ((row_base + c) >> 2), sizeof(w64));
            const __m256i c0 = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>( w64         & 0xFFFFu)), v_shifts), v_mask3);
            const __m256i c1 = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>((w64 >> 16u) & 0xFFFFu)), v_shifts), v_mask3);
            const __m256i c2 = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>((w64 >> 32u) & 0xFFFFu)), v_shifts), v_mask3);
            const __m256i c3 = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>((w64 >> 48u) & 0xFFFFu)), v_shifts), v_mask3);
            acc0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_kmap, c0), _mm256_loadu_ps(x_scratch + c +  0u), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_kmap, c1), _mm256_loadu_ps(x_scratch + c +  8u), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_kmap, c2), _mm256_loadu_ps(x_scratch + c + 16u), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_kmap, c3), _mm256_loadu_ps(x_scratch + c + 24u), acc3);
        }
        acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        for (; c + 8u <= C; c += 8u) {
            uint16_t w16 = 0;
            std::memcpy(&w16, packed + ((row_base + c) >> 2), sizeof(w16));
            const __m256i c0 = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w16)), v_shifts), v_mask3);
            acc0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_kmap, c0), _mm256_loadu_ps(x_scratch + c), acc0);
        }
        acc += simd::hsum256_ps(acc0);
#else
        for (; c + 3u < C; c += 4u) {
            const uint8_t byte = packed[(row_base + c) >> 2];
            acc += kMap[(byte >> 0u) & 3u] * x_scratch[c + 0u];
            acc += kMap[(byte >> 2u) & 3u] * x_scratch[c + 1u];
            acc += kMap[(byte >> 4u) & 3u] * x_scratch[c + 2u];
            acc += kMap[(byte >> 6u) & 3u] * x_scratch[c + 3u];
        }
#endif
        for (; c < C; ++c) {
            const size_t idx = row_base + c;
            const uint8_t code = (packed[idx >> 2] >> ((idx & 3u) << 1)) & 3u;
            acc += kMap[code] * x_scratch[c];
        }
        y_out[r] = acc * sub.row_scales[r] * alpha;
    }

    apply_butterfly_orbit_f32(sub.left_orbits[expert_id], y_out, /*transpose=*/false);
}

// H-weighted orbit fitting + Tier-0 OrthogonalTransformOp delegation helper
inline void fit_butterfly_orbit_weighted(
    const float* W_base, const float* T_expert, const float* H_diag,
    uint32_t rows, uint32_t cols,
    uint32_t left_stages, uint32_t right_stages,
    ButterflyOrbitAngles& left_out, ButterflyOrbitAngles& right_out,
    float& scale_out, uint32_t coord_iters = 4)
{
    if (!H_diag) {
        fit_butterfly_orbit_to_expert(W_base, T_expert, rows, cols, left_stages, right_stages,
                                      left_out, right_out, scale_out, coord_iters);
        return;
    }
    const size_t total = static_cast<size_t>(rows) * cols;
    std::vector<float> Wb_w(total), Te_w(total);
    std::vector<float> sh(cols);
    float* __restrict sh_ptr = sh.data();
    uint32_t c0 = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 v_eps = _mm256_set1_ps(1e-12f);
    for (; c0 + 8u <= cols; c0 += 8u) {
        const __m256 vh = _mm256_max_ps(v_eps, _mm256_loadu_ps(H_diag + c0));
        _mm256_storeu_ps(sh_ptr + c0, _mm256_sqrt_ps(vh));
    }
#endif
    for (; c0 < cols; ++c0) sh_ptr[c0] = std::sqrt(std::max(1e-12f, H_diag[c0]));

    for (uint32_t r = 0u; r < rows; ++r) {
        const size_t row_off = static_cast<size_t>(r) * cols;
        const float* __restrict wb_row = W_base   + row_off;
        const float* __restrict te_row = T_expert + row_off;
        float* __restrict wbw_row      = Wb_w.data() + row_off;
        float* __restrict tew_row      = Te_w.data() + row_off;
        uint32_t c = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        for (; c + 16u <= cols; c += 16u) {
            const __m256 vs0 = _mm256_loadu_ps(sh_ptr + c);
            const __m256 vs1 = _mm256_loadu_ps(sh_ptr + c + 8u);
            _mm256_storeu_ps(wbw_row + c,      _mm256_mul_ps(_mm256_loadu_ps(wb_row + c),      vs0));
            _mm256_storeu_ps(wbw_row + c + 8u, _mm256_mul_ps(_mm256_loadu_ps(wb_row + c + 8u), vs1));
            _mm256_storeu_ps(tew_row + c,      _mm256_mul_ps(_mm256_loadu_ps(te_row + c),      vs0));
            _mm256_storeu_ps(tew_row + c + 8u, _mm256_mul_ps(_mm256_loadu_ps(te_row + c + 8u), vs1));
        }
        for (; c + 8u <= cols; c += 8u) {
            const __m256 vs0 = _mm256_loadu_ps(sh_ptr + c);
            _mm256_storeu_ps(wbw_row + c, _mm256_mul_ps(_mm256_loadu_ps(wb_row + c), vs0));
            _mm256_storeu_ps(tew_row + c, _mm256_mul_ps(_mm256_loadu_ps(te_row + c), vs0));
        }
#endif
        for (; c < cols; ++c) {
            wbw_row[c] = wb_row[c] * sh_ptr[c];
            tew_row[c] = te_row[c] * sh_ptr[c];
        }
    }
    fit_butterfly_orbit_to_expert(Wb_w.data(), Te_w.data(), rows, cols, left_stages, right_stages,
                                  left_out, right_out, scale_out, coord_iters);
}

inline void apply_tier0_plimpton_orbits(
    uint32_t dim, uint64_t seed, float* v, bool transpose = false) noexcept
{
    ops::OrthogonalTransformSpec spec{
        ops::OrthogonalBackend::PlimptonGivens,
        seed ? seed : kernels::SPECTRAL_SPLITMIX_GAMMA,
        dim, {}
    };
    if (!transpose) ops::apply_orthogonal_forward(spec, v);
    else            ops::apply_orthogonal_transpose(spec, v);
}

} // namespace spectral::physics
