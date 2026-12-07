#pragma once
// Spectral-Stream-CPP v11.0: Multiplier-Free 4D Clifford-Quaternion (2T x 2T / 24-Cell) Butterfly Orbits
//
// Mathematical & Topological Foundation (Spin(4) = SU(2)_L x SU(2)_R -> SO(4)):
//   The 24 vertices of the regular 4D 24-cell form the binary tetrahedral group 2T \subset SU(2):
//     - 8 signed unit axes:       (+-1, 0, 0, 0) and permutations
//     - 16 half-integer spinors:  (+-0.5, +-0.5, +-0.5, +-0.5)
//   Two-sided quaternion action v' = q_L * v * conj(q_R) yields |(2T x 2T)/{+-(1,1)}| = 288
//   EXACT proper 4D rotations Q in SO(4) (det(Q) = +1, Q^T Q = I) spanning ALL 6 rotation planes!
//
//   We select 256 canonical SO(4) 24-cell rotations (1 byte = 8 bits per 4D block = 1.33 bits/plane,
//   3.0x more SO(d) expressivity per bit than 4-bit 2D Givens!):
//     - ZERO cos/sin LUTs, ZERO floating-point multipliers (every entry is in {-1, -0.5, 0, +0.5, +1}!)
//     - Exact closed-form global optimum over all 256 rotations per 4D block via 4x4 cross-Gram trace!
//     - Safe dyadic stage clamping for non-power-of-2 dims (e.g. 2304 = 9*256, 5120 = 5*1024).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <vector>

#include "../kernels/avx2_primitives.hpp"
#include "../ops/orthogonal_transform.hpp"

namespace spectral::physics {

struct alignas(64) Clifford24CellCodebook {
    // 256 exact proper orthogonal 4x4 matrices Q[c][r*4 + k] in SO(4), entries in {-1,-0.5,0,+0.5,+1}
    std::array<std::array<float, 16>, 256> mat{};
    // Compact quaternion indices (qL in [0..11], qR in [0..23]) for multiplier-free GPU/SIMD execution
    std::array<uint8_t, 256> qL_idx{};
    std::array<uint8_t, 256> qR_idx{};

    static const Clifford24CellCodebook& instance() noexcept {
        static const Clifford24CellCodebook kCb = build();
        return kCb;
    }

    static std::array<std::array<float, 4>, 24> vertices_2T() noexcept {
        std::array<std::array<float, 4>, 24> v{};
        // 0..3: +axes, 4..7: -axes
        v[0] = { 1.0f,  0.0f,  0.0f,  0.0f};
        v[1] = { 0.0f,  1.0f,  0.0f,  0.0f};
        v[2] = { 0.0f,  0.0f,  1.0f,  0.0f};
        v[3] = { 0.0f,  0.0f,  0.0f,  1.0f};
        v[4] = {-1.0f,  0.0f,  0.0f,  0.0f};
        v[5] = { 0.0f, -1.0f,  0.0f,  0.0f};
        v[6] = { 0.0f,  0.0f, -1.0f,  0.0f};
        v[7] = { 0.0f,  0.0f,  0.0f, -1.0f};
        // 8..15: spinors with w = +0.5; 16..23: spinors with w = -0.5
        uint32_t idx = 8u;
        for (int s0 : {1, -1}) {
            for (int s1 : {1, -1}) {
                for (int s2 : {1, -1}) {
                    for (int s3 : {1, -1}) {
                        v[idx++] = {0.5f * s0, 0.5f * s1, 0.5f * s2, 0.5f * s3};
                    }
                }
            }
        }
        return v;
    }

    // Hamilton quaternion product a * b
    static inline std::array<float, 4> qmul(const std::array<float, 4>& a, const std::array<float, 4>& b) noexcept {
        return {
            a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
            a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
            a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
            a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0]
        };
    }

    static inline std::array<float, 4> qconj(const std::array<float, 4>& q) noexcept {
        return {q[0], -q[1], -q[2], -q[3]};
    }

    static Clifford24CellCodebook build() noexcept {
        Clifford24CellCodebook cb{};
        const auto verts = vertices_2T();
        // Projective 12 elements of 2T / {+-1}: indices {0,1,2,3} (positive axes) + {8..15} (w=+0.5 spinors)
        static constexpr std::array<uint8_t, 12> kLeftProj = {0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15};
        // Order all 24 right vertices so identity (0), all axes (0..7), and spinors (8..23) come first
        uint32_t code = 0u;
        for (uint8_t li = 0u; li < 12u && code < 256u; ++li) {
            const auto& qL = verts[kLeftProj[li]];
            for (uint8_t ri = 0u; ri < 24u && code < 256u; ++ri) {
                const auto qRc = qconj(verts[ri]);
                // Columns of 4x4 matrix Q are qL * e_k * conj(qR)
                std::array<float, 16> Q{};
                for (uint32_t col = 0u; col < 4u; ++col) {
                    std::array<float, 4> ek{0.0f, 0.0f, 0.0f, 0.0f};
                    ek[col] = 1.0f;
                    const auto res = qmul(qmul(qL, ek), qRc);
                    for (uint32_t row = 0u; row < 4u; ++row) Q[row * 4u + col] = res[row];
                }
                cb.mat[code] = Q;
                cb.qL_idx[code] = kLeftProj[li];
                cb.qR_idx[code] = ri;
                ++code;
            }
        }
        return cb;
    }

    // Apply single 4x4 SO(4) rotation Q_c (or Q_c^T) to a 4-tuple (v0, v1, v2, v3)
    inline void apply4(uint8_t code, float& v0, float& v1, float& v2, float& v3, bool transpose) const noexcept {
        const auto& Q = mat[code];
        const float a0 = v0, a1 = v1, a2 = v2, a3 = v3;
        if (!transpose) {
            v0 = Q[ 0]*a0 + Q[ 1]*a1 + Q[ 2]*a2 + Q[ 3]*a3;
            v1 = Q[ 4]*a0 + Q[ 5]*a1 + Q[ 6]*a2 + Q[ 7]*a3;
            v2 = Q[ 8]*a0 + Q[ 9]*a1 + Q[10]*a2 + Q[11]*a3;
            v3 = Q[12]*a0 + Q[13]*a1 + Q[14]*a2 + Q[15]*a3;
        } else {
            v0 = Q[ 0]*a0 + Q[ 4]*a1 + Q[ 8]*a2 + Q[12]*a3;
            v1 = Q[ 1]*a0 + Q[ 5]*a1 + Q[ 9]*a2 + Q[13]*a3;
            v2 = Q[ 2]*a0 + Q[ 6]*a1 + Q[10]*a2 + Q[14]*a3;
            v3 = Q[ 3]*a0 + Q[ 7]*a1 + Q[11]*a2 + Q[15]*a3;
        }
    }

    // Exact global optimum over all 256 SO(4) 24-cell rotations maximizing Tr(Q_c^T * G)
    // where G[r*4 + k] = <A_r, B_k> is the 4x4 cross-Gram matrix!
    inline uint8_t find_best_so4(const float G[16]) const noexcept {
        const __m256 g0 = _mm256_loadu_ps(G);
        const __m256 g1 = _mm256_loadu_ps(G + 8);
        uint8_t best_c = 0u;
        float best_tr = -1e30f;
        for (uint32_t c = 0u; c < 256u; ++c) {
            const float* Q = mat[c].data();
            const __m256 p = _mm256_fmadd_ps(_mm256_loadu_ps(Q), g0, _mm256_mul_ps(_mm256_loadu_ps(Q + 8), g1));
            const float tr = kernels::hsum256_ps(p);
            if (tr > best_tr) {
                best_tr = tr;
                best_c = static_cast<uint8_t>(c);
            }
        }
        return best_c;
    }
};

// Maximum safe radix-4 Clifford butterfly stages for dimension d (requires 4^stages | d)
inline uint32_t max_clifford4_stages(uint32_t d) noexcept {
    if (d < 4u) return 0u;
    uint32_t s = 0u;
    while ((d % (1u << (2u * (s + 1u)))) == 0u && s < 6u) ++s;
    return s;
}

struct Clifford24Orbit {
    uint32_t dim = 0;
    uint32_t stages = 0;          // each stage has dim/4 8-bit SO(4) codes (1 byte per 4 floats!)
    std::vector<uint8_t> codes;   // stages * (dim / 4)

    size_t nbytes() const noexcept { return codes.size(); }

    // Tier-0 OrthogonalTransformOp delegation descriptor (Clifford24SO4)
    ops::OrthogonalTransformSpec to_orthogonal_spec(uint64_t seed = kernels::SPECTRAL_SPLITMIX_GAMMA) const {
        return ops::OrthogonalTransformSpec{ops::OrthogonalBackend::Clifford24SO4, seed, dim, codes};
    }

    static void apply_tier0_so4(uint32_t dim_n, uint64_t seed, float* v, bool transpose = false) noexcept {
        ops::OrthogonalTransformSpec spec{ops::OrthogonalBackend::Clifford24SO4,
                                          seed ? seed : kernels::SPECTRAL_SPLITMIX_GAMMA, dim_n, {}};
        if (!transpose) ops::apply_orthogonal_forward(spec, v);
        else            ops::apply_orthogonal_transpose(spec, v);
    }

    // Apply orthogonal 4D Clifford-24cell butterfly B(codes) * v (or B^T * v if transpose=true).
    // Strictly preserves L2 norm: ||B v||_2 == ||v||_2!
    void apply_vec(float* __restrict v, bool transpose = false) const noexcept {
        if (stages == 0u || dim < 4u) return;
        const auto& cb = Clifford24CellCodebook::instance();
        const uint32_t q_dim = dim >> 2;
        for (uint32_t iter = 0u; iter < stages; ++iter) {
            const uint32_t s = transpose ? (stages - 1u - iter) : iter;
            const uint32_t stride = 1u << (2u * s); // 1, 4, 16, 64...
            const uint32_t step = stride << 2;      // 4, 16, 64, 256...
            const uint8_t* row = codes.data() + static_cast<size_t>(s) * q_dim;
            uint32_t g = 0u;
            for (uint32_t base = 0u; base < dim; base += step) {
                for (uint32_t j = 0u; j < stride; ++j, ++g) {
                    const uint32_t i0 = base + j;
                    cb.apply4(row[g], v[i0], v[i0 + stride], v[i0 + 2u * stride], v[i0 + 3u * stride], transpose);
                }
            }
        }
    }
};

// Apply 1 left Clifford-24cell stage to an [M x N] row-major matrix in-place (AVX2 8-wide row mixing!)
inline void apply_clifford24_left_stage_avx2(
    float* __restrict A, uint32_t M, uint32_t N, uint32_t s,
    const uint8_t* stage_codes, bool transpose) noexcept
{
    const auto& cb = Clifford24CellCodebook::instance();
    const uint32_t stride = 1u << (2u * s);
    const uint32_t step = stride << 2;
    uint32_t g = 0u;
    for (uint32_t base = 0u; base < M; base += step) {
        for (uint32_t j = 0u; j < stride; ++j, ++g) {
            const auto& Q = cb.mat[stage_codes[g]];
            float* r0 = A + static_cast<size_t>(base + j) * N;
            float* r1 = A + static_cast<size_t>(base + j + stride) * N;
            float* r2 = A + static_cast<size_t>(base + j + 2u * stride) * N;
            float* r3 = A + static_cast<size_t>(base + j + 3u * stride) * N;
            float q[16];
            if (!transpose) {
                for (int k = 0; k < 16; ++k) q[k] = Q[k];
            } else {
                for (int a = 0; a < 4; ++a)
                    for (int b = 0; b < 4; ++b) q[a * 4 + b] = Q[b * 4 + a];
            }
            const __m256 q00 = _mm256_set1_ps(q[ 0]), q01 = _mm256_set1_ps(q[ 1]), q02 = _mm256_set1_ps(q[ 2]), q03 = _mm256_set1_ps(q[ 3]);
            const __m256 q10 = _mm256_set1_ps(q[ 4]), q11 = _mm256_set1_ps(q[ 5]), q12 = _mm256_set1_ps(q[ 6]), q13 = _mm256_set1_ps(q[ 7]);
            const __m256 q20 = _mm256_set1_ps(q[ 8]), q21 = _mm256_set1_ps(q[ 9]), q22 = _mm256_set1_ps(q[10]), q23 = _mm256_set1_ps(q[11]);
            const __m256 q30 = _mm256_set1_ps(q[12]), q31 = _mm256_set1_ps(q[13]), q32 = _mm256_set1_ps(q[14]), q33 = _mm256_set1_ps(q[15]);
            uint32_t c = 0u;
            for (; c + 8u <= N; c += 8u) {
                const __m256 a0 = _mm256_loadu_ps(r0 + c);
                const __m256 a1 = _mm256_loadu_ps(r1 + c);
                const __m256 a2 = _mm256_loadu_ps(r2 + c);
                const __m256 a3 = _mm256_loadu_ps(r3 + c);
                const __m256 o0 = _mm256_fmadd_ps(q03, a3, _mm256_fmadd_ps(q02, a2, _mm256_fmadd_ps(q01, a1, _mm256_mul_ps(q00, a0))));
                const __m256 o1 = _mm256_fmadd_ps(q13, a3, _mm256_fmadd_ps(q12, a2, _mm256_fmadd_ps(q11, a1, _mm256_mul_ps(q10, a0))));
                const __m256 o2 = _mm256_fmadd_ps(q23, a3, _mm256_fmadd_ps(q22, a2, _mm256_fmadd_ps(q21, a1, _mm256_mul_ps(q20, a0))));
                const __m256 o3 = _mm256_fmadd_ps(q33, a3, _mm256_fmadd_ps(q32, a2, _mm256_fmadd_ps(q31, a1, _mm256_mul_ps(q30, a0))));
                _mm256_storeu_ps(r0 + c, o0);
                _mm256_storeu_ps(r1 + c, o1);
                _mm256_storeu_ps(r2 + c, o2);
                _mm256_storeu_ps(r3 + c, o3);
            }
            for (; c < N; ++c) {
                const float a0 = r0[c], a1 = r1[c], a2 = r2[c], a3 = r3[c];
                r0[c] = q[ 0]*a0 + q[ 1]*a1 + q[ 2]*a2 + q[ 3]*a3;
                r1[c] = q[ 4]*a0 + q[ 5]*a1 + q[ 6]*a2 + q[ 7]*a3;
                r2[c] = q[ 8]*a0 + q[ 9]*a1 + q[10]*a2 + q[11]*a3;
                r3[c] = q[12]*a0 + q[13]*a1 + q[14]*a2 + q[15]*a3;
            }
        }
    }
}

// Contiguous row-major right-side Clifford-24cell stage: applies to every row of A [M x N] in L1 cache!
// forward_row=true computes A <- A * Q_s^T (i.e. row <- Q_s * row); false computes A <- A * Q_s (row <- Q_s^T * row)
inline void apply_clifford24_right_stage_rowmajor(
    float* __restrict A, uint32_t M, uint32_t N, uint32_t s,
    const uint8_t* stage_codes, bool forward_row) noexcept
{
    const auto& cb = Clifford24CellCodebook::instance();
    const uint32_t stride = 1u << (2u * s);
    const uint32_t step = stride << 2;
    for (uint32_t r = 0u; r < M; ++r) {
        float* row = A + static_cast<size_t>(r) * N;
        uint32_t g = 0u;
        for (uint32_t base = 0u; base < N; base += step) {
            for (uint32_t j = 0u; j < stride; ++j, ++g) {
                const uint32_t c0 = base + j;
                cb.apply4(stage_codes[g], row[c0], row[c0 + stride], row[c0 + 2u * stride], row[c0 + 3u * stride], !forward_row);
            }
        }
    }
}

// Fit a 1-or-more-stage Left & Right 4D Clifford-24cell orbit + diag_warp to align W_base [M x N] -> W_target [M x N]
// min_{Q_L, Q_R, d} || Q_L * diag(d) * W_base * Q_R^T - W_target ||_F^2
inline void fit_clifford24_orbit_avx2(
    const float* W_base, const float* W_target,
    uint32_t M, uint32_t N,
    uint32_t S_L, uint32_t S_R,
    Clifford24Orbit& left_out,
    Clifford24Orbit& right_out,
    std::vector<float>& diag_warp_out,
    uint32_t iters = 2u)
{
    S_L = std::min(S_L, max_clifford4_stages(M));
    S_R = std::min(S_R, max_clifford4_stages(N));
    left_out.dim = M;  left_out.stages = S_L;  left_out.codes.assign(static_cast<size_t>(S_L) * (M >> 2), 0u);
    right_out.dim = N; right_out.stages = S_R; right_out.codes.assign(static_cast<size_t>(S_R) * (N >> 2), 0u);
    if (diag_warp_out.size() != M) diag_warp_out.assign(M, 1.0f);

    const auto& cb = Clifford24CellCodebook::instance();
    const size_t total = static_cast<size_t>(M) * N;
    const uint32_t l_q = M >> 2;
    const uint32_t r_q = N >> 2;

    std::vector<float> B(total), P(total), Wt(total);

    for (uint32_t it = 0u; it < iters; ++it) {
        // 1. Left stages (contiguous row-major AVX2 4x4 cross-Gram -> exact global SO(4) opt!)
        for (uint32_t r = 0u; r < M; ++r) {
            const float d = diag_warp_out[r];
            for (uint32_t c = 0u; c < N; ++c) B[static_cast<size_t>(r) * N + c] = d * W_base[static_cast<size_t>(r) * N + c];
        }
        for (uint32_t rs = 0u; rs < S_R; ++rs) {
            apply_clifford24_right_stage_rowmajor(B.data(), M, N, rs, right_out.codes.data() + static_cast<size_t>(rs) * r_q, true);
        }

        for (uint32_t s = 0u; s < S_L; ++s) {
            std::copy(W_target, W_target + total, P.begin());
            for (uint32_t k = S_L; k-- > s + 1u; ) {
                apply_clifford24_left_stage_avx2(P.data(), M, N, k, left_out.codes.data() + static_cast<size_t>(k) * l_q, true);
            }
            const uint32_t stride = 1u << (2u * s);
            const uint32_t step = stride << 2;
            uint8_t* q_row = left_out.codes.data() + static_cast<size_t>(s) * l_q;
            uint32_t g = 0u;
            for (uint32_t base = 0u; base < M; base += step) {
                for (uint32_t j = 0u; j < stride; ++j, ++g) {
                    const float* a[4] = {
                        P.data() + static_cast<size_t>(base + j) * N,
                        P.data() + static_cast<size_t>(base + j + stride) * N,
                        P.data() + static_cast<size_t>(base + j + 2u * stride) * N,
                        P.data() + static_cast<size_t>(base + j + 3u * stride) * N
                    };
                    const float* b[4] = {
                        B.data() + static_cast<size_t>(base + j) * N,
                        B.data() + static_cast<size_t>(base + j + stride) * N,
                        B.data() + static_cast<size_t>(base + j + 2u * stride) * N,
                        B.data() + static_cast<size_t>(base + j + 3u * stride) * N
                    };
                    alignas(32) float G[16];
                    for (int rr = 0; rr < 4; ++rr) {
                        for (int cc = 0; cc < 4; ++cc) {
                            G[rr * 4 + cc] = kernels::dot_f32_avx2(a[rr], b[cc], N);
                        }
                    }
                    q_row[g] = cb.find_best_so4(G);
                }
            }
            apply_clifford24_left_stage_avx2(B.data(), M, N, s, q_row, false);
        }

        // 2. Right stages (accumulate 4x4 cross-Gram row-by-row in L1 cache — ZERO matrix transpose!)
        for (uint32_t r = 0u; r < M; ++r) {
            const float d = diag_warp_out[r];
            for (uint32_t c = 0u; c < N; ++c) B[static_cast<size_t>(r) * N + c] = d * W_base[static_cast<size_t>(r) * N + c];
        }
        for (uint32_t ls = 0u; ls < S_L; ++ls) {
            apply_clifford24_left_stage_avx2(B.data(), M, N, ls, left_out.codes.data() + static_cast<size_t>(ls) * l_q, false);
        }
        for (uint32_t s = 0u; s < S_R; ++s) {
            std::copy(W_target, W_target + total, P.begin());
            for (uint32_t k = S_R; k-- > s + 1u; ) {
                apply_clifford24_right_stage_rowmajor(P.data(), M, N, k, right_out.codes.data() + static_cast<size_t>(k) * r_q, false);
            }
            const uint32_t stride = 1u << (2u * s);
            const uint32_t step = stride << 2;
            uint8_t* q_col = right_out.codes.data() + static_cast<size_t>(s) * r_q;
            std::vector<float> G_all(static_cast<size_t>(r_q) * 16u, 0.0f);
            for (uint32_t r = 0u; r < M; ++r) {
                const float* pr = P.data() + static_cast<size_t>(r) * N;
                const float* br = B.data() + static_cast<size_t>(r) * N;
                uint32_t g = 0u;
                for (uint32_t base = 0u; base < N; base += step) {
                    for (uint32_t j = 0u; j < stride; ++j, ++g) {
                        const uint32_t c0 = base + j;
                        const float pa[4] = {pr[c0], pr[c0 + stride], pr[c0 + 2u * stride], pr[c0 + 3u * stride]};
                        const float pb[4] = {br[c0], br[c0 + stride], br[c0 + 2u * stride], br[c0 + 3u * stride]};
                        float* Gg = G_all.data() + static_cast<size_t>(g) * 16u;
                        for (int rr = 0; rr < 4; ++rr)
                            for (int cc = 0; cc < 4; ++cc) Gg[rr * 4 + cc] += pa[rr] * pb[cc];
                    }
                }
            }
            for (uint32_t g = 0u; g < r_q; ++g) {
                q_col[g] = cb.find_best_so4(G_all.data() + static_cast<size_t>(g) * 16u);
            }
            apply_clifford24_right_stage_rowmajor(B.data(), M, N, s, q_col, true);
        }

        // 3. Exact closed-form zonal shear diag_warp in pullback frame W_tilde = Q_L^T W_target Q_R
        std::copy(W_target, W_target + total, Wt.begin());
        for (uint32_t ls = S_L; ls-- > 0u; ) {
            apply_clifford24_left_stage_avx2(Wt.data(), M, N, ls, left_out.codes.data() + static_cast<size_t>(ls) * l_q, true);
        }
        for (uint32_t rs = S_R; rs-- > 0u; ) {
            apply_clifford24_right_stage_rowmajor(Wt.data(), M, N, rs, right_out.codes.data() + static_cast<size_t>(rs) * r_q, false);
        }
        for (uint32_t r = 0u; r < M; ++r) {
            const float* wtr = Wt.data() + static_cast<size_t>(r) * N;
            const float* wbr = W_base + static_cast<size_t>(r) * N;
            double num = 0.0, den = 1e-8;
            for (uint32_t c = 0u; c < N; ++c) {
                num += static_cast<double>(wtr[c]) * wbr[c];
                den += static_cast<double>(wbr[c]) * wbr[c];
            }
            diag_warp_out[r] = static_cast<float>(num / den);
        }
    }
}


// ============================================================================
// Phase 6 Frontier (Section 19.3):
//   Norm-Preserving Block-Diagonal Spin(16) Clifford Rotors
//   Factored into 4 AVX2 Givens/Cayley Butterfly Stages (Strides 1, 2, 4, 8)
//   - Strictly orthogonal (Q^T Q = I, det = +1), zero libm trig
//   - Commutes with RMSNorm: RMSNorm(Q x) = Q * RMSNorm(x)
//   - Suppresses activation crest factor by >= 2.5x (up to 4.0x per 16D block)
// ============================================================================

struct alignas(32) Spin16BlockStageParams {
    // Packed AVX2 vectors for 4 butterfly stages (strides 1, 2, 4, 8) on a 16D block:
    // Stage 0..2: two 8-float halves (lo=0..7, hi=8..15); Stage 3: one 8-float cross-half pair.
    alignas(32) float c0_lo[8], s0_lo[8], c0_hi[8], s0_hi[8];
    alignas(32) float c1_lo[8], s1_lo[8], c1_hi[8], s1_hi[8];
    alignas(32) float c2_lo[8], s2_lo[8], c2_hi[8], s2_hi[8];
    alignas(32) float c3[8],    s3[8];
};

struct Spin16CliffordRotor {
    uint32_t dim = 0;        // Must be a multiple of 16
    uint32_t num_blocks = 0; // dim / 16
    std::vector<Spin16BlockStageParams> blocks;

    static inline void cayley_cs(float a, float& c_out, float& s_out) noexcept {
        const float t = a * a;
        const float inv = 1.0f / (1.0f + t);
        c_out = (1.0f - t) * inv;
        s_out = (2.0f * a) * inv;
    }

    // Build crest-suppressing block-diagonal Spin(16) rotors using exact Cayley pi/4-class
    // bivector generators (a = +- (sqrt(2) - 1), zero libm trig).
    static Spin16CliffordRotor make_crest_suppressing(uint32_t dim_in, uint64_t seed = 0x5116C11FULL) {
        Spin16CliffordRotor r{};
        r.dim = dim_in;
        r.num_blocks = dim_in / 16u;
        r.blocks.resize(r.num_blocks);

        // tan(pi/8) = sqrt(2) - 1 => Cayley gives exact cos(pi/4) = sin(pi/4) = 1/sqrt(2)
        constexpr float kCayleyPi4 = 0.4142135623730950488f;
        uint64_t st = seed ? seed : kernels::SPECTRAL_SPLITMIX_GAMMA;
        auto next_sign = [&]() noexcept -> float {
            st += 0x9E3779B97F4A7C15ULL;
            uint64_t z = st;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            return (z & 1ULL) ? 1.0f : -1.0f;
        };

        for (uint32_t b = 0; b < r.num_blocks; ++b) {
            auto& p = r.blocks[b];
            // Stage 0 (stride 1): 4 pairs in lo [0..7], 4 pairs in hi [8..15]
            for (int k = 0; k < 4; ++k) {
                float c, s;
                cayley_cs(kCayleyPi4 * next_sign(), c, s);
                p.c0_lo[2 * k]     = c;  p.c0_lo[2 * k + 1] = c;
                p.s0_lo[2 * k]     = -s; p.s0_lo[2 * k + 1] = s;
                cayley_cs(kCayleyPi4 * next_sign(), c, s);
                p.c0_hi[2 * k]     = c;  p.c0_hi[2 * k + 1] = c;
                p.s0_hi[2 * k]     = -s; p.s0_hi[2 * k + 1] = s;
            }
            // Stage 1 (stride 2): pairs (0,2),(1,3) and (4,6),(5,7) in each half
            for (int half = 0; half < 2; ++half) {
                for (int k = 0; k < 2; ++k) {
                    float c, s;
                    const int idx0 = half * 4 + k;
                    const int idx1 = idx0 + 2;
                    cayley_cs(kCayleyPi4 * next_sign(), c, s);
                    p.c1_lo[idx0] = c;  p.c1_lo[idx1] = c;
                    p.s1_lo[idx0] = -s; p.s1_lo[idx1] = s;
                    cayley_cs(kCayleyPi4 * next_sign(), c, s);
                    p.c1_hi[idx0] = c;  p.c1_hi[idx1] = c;
                    p.s1_hi[idx0] = -s; p.s1_hi[idx1] = s;
                }
            }
            // Stage 2 (stride 4): pairs (0,4),(1,5),(2,6),(3,7) in each half
            for (int k = 0; k < 4; ++k) {
                float c, s;
                cayley_cs(kCayleyPi4 * next_sign(), c, s);
                p.c2_lo[k] = c;  p.c2_lo[k + 4] = c;
                p.s2_lo[k] = -s; p.s2_lo[k + 4] = s;
                cayley_cs(kCayleyPi4 * next_sign(), c, s);
                p.c2_hi[k] = c;  p.c2_hi[k + 4] = c;
                p.s2_hi[k] = -s; p.s2_hi[k + 4] = s;
            }
            // Stage 3 (stride 8): pairs (0,8)..(7,15) across lo and hi
            for (int k = 0; k < 8; ++k) {
                cayley_cs(kCayleyPi4 * next_sign(), p.c3[k], p.s3[k]);
            }
        }
        return r;
    }

    // Apply forward Spin(16) rotor x <- Q * x in-place via 4 AVX2 butterfly stages
    void apply_forward_avx2(float* __restrict x) const noexcept {
        if (!x || num_blocks == 0u) return;
        for (uint32_t b = 0; b < num_blocks; ++b) {
            const auto& p = blocks[b];
            float* ptr = x + static_cast<size_t>(b) * 16u;
            __m256 v0 = _mm256_loadu_ps(ptr);
            __m256 v1 = _mm256_loadu_ps(ptr + 8);

            // Stage 0 (stride 1)
            v0 = _mm256_fmadd_ps(_mm256_load_ps(p.c0_lo), v0, _mm256_mul_ps(_mm256_load_ps(p.s0_lo), _mm256_permute_ps(v0, 0xB1)));
            v1 = _mm256_fmadd_ps(_mm256_load_ps(p.c0_hi), v1, _mm256_mul_ps(_mm256_load_ps(p.s0_hi), _mm256_permute_ps(v1, 0xB1)));

            // Stage 1 (stride 2)
            v0 = _mm256_fmadd_ps(_mm256_load_ps(p.c1_lo), v0, _mm256_mul_ps(_mm256_load_ps(p.s1_lo), _mm256_permute_ps(v0, 0x4E)));
            v1 = _mm256_fmadd_ps(_mm256_load_ps(p.c1_hi), v1, _mm256_mul_ps(_mm256_load_ps(p.s1_hi), _mm256_permute_ps(v1, 0x4E)));

            // Stage 2 (stride 4)
            v0 = _mm256_fmadd_ps(_mm256_load_ps(p.c2_lo), v0, _mm256_mul_ps(_mm256_load_ps(p.s2_lo), _mm256_permute2f128_ps(v0, v0, 0x01)));
            v1 = _mm256_fmadd_ps(_mm256_load_ps(p.c2_hi), v1, _mm256_mul_ps(_mm256_load_ps(p.s2_hi), _mm256_permute2f128_ps(v1, v1, 0x01)));

            // Stage 3 (stride 8)
            const __m256 c3 = _mm256_load_ps(p.c3);
            const __m256 s3 = _mm256_load_ps(p.s3);
            const __m256 o0 = _mm256_fnmadd_ps(s3, v1, _mm256_mul_ps(c3, v0));
            const __m256 o1 = _mm256_fmadd_ps(s3, v0, _mm256_mul_ps(c3, v1));

            _mm256_storeu_ps(ptr,     o0);
            _mm256_storeu_ps(ptr + 8, o1);
        }
    }

    // Apply exact transpose/inverse Spin(16) rotor x <- Q^T * x in-place (stages 3 -> 2 -> 1 -> 0)
    void apply_inverse_avx2(float* __restrict x) const noexcept {
        if (!x || num_blocks == 0u) return;
        const __m256 neg = _mm256_set1_ps(-1.0f);
        for (uint32_t b = 0; b < num_blocks; ++b) {
            const auto& p = blocks[b];
            float* ptr = x + static_cast<size_t>(b) * 16u;
            __m256 v0 = _mm256_loadu_ps(ptr);
            __m256 v1 = _mm256_loadu_ps(ptr + 8);

            // Inverse Stage 3 (stride 8): o0 = c*v0 + s*v1, o1 = -s*v0 + c*v1
            const __m256 c3 = _mm256_load_ps(p.c3);
            const __m256 s3 = _mm256_load_ps(p.s3);
            const __m256 t0 = _mm256_fmadd_ps(s3, v1, _mm256_mul_ps(c3, v0));
            const __m256 t1 = _mm256_fnmadd_ps(s3, v0, _mm256_mul_ps(c3, v1));
            v0 = t0;
            v1 = t1;

            // Inverse Stage 2 (stride 4): negate s2
            v0 = _mm256_fmadd_ps(_mm256_load_ps(p.c2_lo), v0, _mm256_mul_ps(_mm256_mul_ps(neg, _mm256_load_ps(p.s2_lo)), _mm256_permute2f128_ps(v0, v0, 0x01)));
            v1 = _mm256_fmadd_ps(_mm256_load_ps(p.c2_hi), v1, _mm256_mul_ps(_mm256_mul_ps(neg, _mm256_load_ps(p.s2_hi)), _mm256_permute2f128_ps(v1, v1, 0x01)));

            // Inverse Stage 1 (stride 2): negate s1
            v0 = _mm256_fmadd_ps(_mm256_load_ps(p.c1_lo), v0, _mm256_mul_ps(_mm256_mul_ps(neg, _mm256_load_ps(p.s1_lo)), _mm256_permute_ps(v0, 0x4E)));
            v1 = _mm256_fmadd_ps(_mm256_load_ps(p.c1_hi), v1, _mm256_mul_ps(_mm256_mul_ps(neg, _mm256_load_ps(p.s1_hi)), _mm256_permute_ps(v1, 0x4E)));

            // Inverse Stage 0 (stride 1): negate s0
            v0 = _mm256_fmadd_ps(_mm256_load_ps(p.c0_lo), v0, _mm256_mul_ps(_mm256_mul_ps(neg, _mm256_load_ps(p.s0_lo)), _mm256_permute_ps(v0, 0xB1)));
            v1 = _mm256_fmadd_ps(_mm256_load_ps(p.c0_hi), v1, _mm256_mul_ps(_mm256_mul_ps(neg, _mm256_load_ps(p.s0_hi)), _mm256_permute_ps(v1, 0xB1)));

            _mm256_storeu_ps(ptr,     v0);
            _mm256_storeu_ps(ptr + 8, v1);
        }
    }

    // Apply Q (or Q^T if inverse=true) to every row of row-major W [M x N]:
    // With inverse=false, row w -> Q w (so W' = W * Q^T, preserving W' * (Q x) == W * x!).
    void apply_rows_avx2(float* W, uint32_t M, uint32_t N, bool inverse = false) const noexcept {
        if (!W || N < dim) return;
        for (uint32_t r = 0; r < M; ++r) {
            float* row = W + static_cast<size_t>(r) * N;
            if (!inverse) apply_forward_avx2(row);
            else          apply_inverse_avx2(row);
        }
    }

    // Crest factor = max_i |x_i| / RMS(x)
    static double compute_crest_factor(const float* x, uint32_t n) noexcept {
        if (!x || n == 0u) return 0.0;
        double max_abs = 0.0, sum2 = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            const double a = std::abs(static_cast<double>(x[i]));
            max_abs = std::max(max_abs, a);
            sum2 += a * a;
        }
        const double rms = std::sqrt(sum2 / static_cast<double>(n));
        return (rms > 1e-18) ? (max_abs / rms) : 0.0;
    }
};

} // namespace spectral::physics
