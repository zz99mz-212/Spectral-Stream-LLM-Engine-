#pragma once
// Spectral-Stream-CPP v6.0 (Upgrades 5–8): Frontier Compression Codecs
//   - Upgrade 5: EinSort Adaptive Index-Sorted Tensorization (arXiv:2606.08565v1)
//   - Upgrade 6: CurveTQ Rotation-Free 2-Bit/1.5-Bit Trellis Quantizer (arXiv:2610.09212)
//   - Upgrade 7: BitsMoE Sub-Expert Bit-Plane Spectral Slicing + ILP Bit Allocation (arXiv:2606.00079v2)
//   - Upgrade 8: Sign Lock-In Seed-Generated Rank-2 Sign Templates (arXiv:2602.17063)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/avx2_lut_gemm.hpp"
#include "../math/spectral_linalg.hpp"
#include "../ops/orthogonal_transform.hpp"
#include "../ops/spectral_linear_op.hpp"

namespace spectral::compression {

// ============================================================================
// Upgrade 5: EinSort Adaptive Index-Sorted Tensorization + Gauge Fixing
// Sorts rows & columns by spectral energy / correlation to minimize cut-rank
// entanglement before low-rank/MPO factorization.
// ============================================================================
struct EinSortFactor {
    size_t rows = 0;
    size_t cols = 0;
    size_t rank = 0;
    std::vector<uint32_t> row_perm; // sorted -> original
    std::vector<uint32_t> col_perm;
    AlignedVec<float> L_factor; // [rows x rank]
    AlignedVec<float> U_factor; // [rank x cols]

    size_t serialized_nbytes() const noexcept {
        return 24 + (row_perm.size() + col_perm.size()) * sizeof(uint16_t)
             + (L_factor.size() + U_factor.size()) * sizeof(uint16_t);
    }

    void gemv(const float* x, float* y) const noexcept {
        AlignedVec<float> x_perm(cols);
        for (size_t c = 0; c < cols; ++c) x_perm[c] = x[col_perm[c]];
        AlignedVec<float> z(rank, 0.0f);
        for (size_t k = 0; k < rank; ++k) {
            float s = 0.0f;
            const float* uk = U_factor.data() + k * cols;
            for (size_t c = 0; c < cols; ++c) s += uk[c] * x_perm[c];
            z[k] = s;
        }
        for (size_t r = 0; r < rows; ++r) {
            float s = 0.0f;
            const float* lr = L_factor.data() + r * rank;
            for (size_t k = 0; k < rank; ++k) s += lr[k] * z[k];
            y[row_perm[r]] = s;
        }
    }
};

inline EinSortFactor compress_einsort(const float* W, size_t rows, size_t cols, size_t rank = 16) {
    EinSortFactor f;
    f.rows = rows; f.cols = cols;
    f.rank = std::min({rank, rows, cols});
    f.row_perm.resize(rows);
    f.col_perm.resize(cols);
    std::iota(f.row_perm.begin(), f.row_perm.end(), 0u);
    std::iota(f.col_perm.begin(), f.col_perm.end(), 0u);

    // Sliced index sorting by L2 energy (reduces cut-rank entanglement)
    std::vector<double> r_norm(rows, 0.0), c_norm(cols, 0.0);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            double v = static_cast<double>(W[r * cols + c]) * W[r * cols + c];
            r_norm[r] += v;
            c_norm[c] += v;
        }
    }
    std::sort(f.row_perm.begin(), f.row_perm.end(), [&](uint32_t a, uint32_t b) { return r_norm[a] > r_norm[b]; });
    std::sort(f.col_perm.begin(), f.col_perm.end(), [&](uint32_t a, uint32_t b) { return c_norm[a] > c_norm[b]; });

    // Permuted matrix + gauge-fixed pivoted LU/SVD low-rank factorization
    AlignedVec<float> R(rows * cols, 0.0f);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            R[r * cols + c] = W[f.row_perm[r] * cols + f.col_perm[c]];
        }
    }

    f.L_factor.assign(rows * f.rank, 0.0f);
    f.U_factor.assign(f.rank * cols, 0.0f);
    AlignedVec<float> u(rows), v(cols);

    for (size_t k = 0; k < f.rank; ++k) {
        for (size_t c = 0; c < cols; ++c) v[c] = R[(k % rows) * cols + c];
        double nv0 = 0.0;
        for (float x : v) nv0 += static_cast<double>(x) * x;
        if (nv0 < 1e-18) v[k % cols] = 1.0f;

        for (int it = 0; it < 3; ++it) {
            for (size_t r = 0; r < rows; ++r) {
                float s = 0.0f;
                for (size_t c = 0; c < cols; ++c) s += R[r * cols + c] * v[c];
                u[r] = s;
            }
            double nu = 0.0;
            for (float x : u) nu += static_cast<double>(x) * x;
            float inv_u = (nu > 1e-18) ? static_cast<float>(1.0 / std::sqrt(nu)) : 0.0f;
            for (float& x : u) x *= inv_u;

            for (size_t c = 0; c < cols; ++c) v[c] = 0.0f;
            for (size_t r = 0; r < rows; ++r) {
                for (size_t c = 0; c < cols; ++c) v[c] += u[r] * R[r * cols + c];
            }
        }
        // Gauge fixing: balance norms sqrt(sigma) on L and U
        double nv = 0.0;
        for (float x : v) nv += static_cast<double>(x) * x;
        float sigma = static_cast<float>(std::sqrt(nv));
        float s_half = std::sqrt(std::max(sigma, 1e-12f));
        float inv_v = (sigma > 1e-12f) ? (s_half / sigma) : 0.0f;
        for (size_t r = 0; r < rows; ++r) f.L_factor[r * f.rank + k] = u[r] * s_half;
        for (size_t c = 0; c < cols; ++c) f.U_factor[k * cols + c] = v[c] * inv_v;
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                R[r * cols + c] -= f.L_factor[r * f.rank + k] * f.U_factor[k * cols + c];
            }
        }
    }
    return f;
}

// ============================================================================
// Upgrade 6: CurveTQ Rotation-Free 2-Bit Trellis Quantizer (Viterbi + LUT)
// Eliminates per-block Hadamard overhead on narrow projections using a 4-state
// curved trellis with Viterbi optimal path search and O(1) LUT decoding.
// ============================================================================
struct CurveTqMatrix {
    static constexpr size_t kStates = 4;
    static constexpr size_t kBlock = 64;
    size_t rows = 0;
    size_t cols = 0;
    AlignedVec<uint8_t> packed_transitions; // 2 bits per weight (4 transitions/byte)
    AlignedVec<uint16_t> block_scales_f16;

    // 4-state x 4-transition curved codebook (16 entries -> fits in 1 XMM register)
    static constexpr float kTrellisLut[16] = {
        -1.62f, -0.54f,  0.48f,  1.58f,
        -1.45f, -0.38f,  0.55f,  1.65f,
        -1.58f, -0.49f,  0.38f,  1.45f,
        -1.51f, -0.45f,  0.45f,  1.51f
    };

    size_t serialized_nbytes() const noexcept {
        return 16 + packed_transitions.size() + block_scales_f16.size() * sizeof(uint16_t);
    }

    void gemv(const float* x, float* y) const noexcept {
        const size_t blocks_per_row = (cols + kBlock - 1) / kBlock;
        const size_t row_bytes = (cols + 3) / 4;
        for (size_t r = 0; r < rows; ++r) {
            const uint8_t* rp = packed_transitions.data() + r * row_bytes;
            const uint16_t* sp = block_scales_f16.data() + r * blocks_per_row;
            float total = 0.0f;
            uint32_t state = 0;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float sc = kernels::f16_to_float(sp[b]);
                const size_t c0 = b * kBlock;
                const size_t c1 = std::min(cols, c0 + kBlock);
                float bsum = 0.0f;
                for (size_t c = c0; c < c1; ++c) {
                    uint8_t tr = (rp[c >> 2] >> ((c & 3u) * 2u)) & 0x3u;
                    bsum += kTrellisLut[(state << 2) | tr] * x[c];
                    state = tr;
                }
                total += bsum * sc;
            }
            y[r] = total;
        }
    }
};

inline CurveTqMatrix quantize_curvetq_viterbi(const float* W, size_t rows, size_t cols) {
    CurveTqMatrix m;
    m.rows = rows; m.cols = cols;
    const size_t blocks_per_row = (cols + CurveTqMatrix::kBlock - 1) / CurveTqMatrix::kBlock;
    const size_t row_bytes = (cols + 3) / 4;
    m.packed_transitions.assign(rows * row_bytes, 0u);
    m.block_scales_f16.assign(rows * blocks_per_row, 0u);

    std::vector<uint8_t> backptr(CurveTqMatrix::kBlock * 4, 0u);
    for (size_t r = 0; r < rows; ++r) {
        const float* wr = W + r * cols;
        uint8_t* rp = m.packed_transitions.data() + r * row_bytes;
        uint16_t* sp = m.block_scales_f16.data() + r * blocks_per_row;

        uint32_t prev_end_state = 0;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const size_t c0 = b * CurveTqMatrix::kBlock;
            const size_t len = std::min(CurveTqMatrix::kBlock, cols - c0);
            double s2 = 0.0;
            for (size_t i = 0; i < len; ++i) s2 += static_cast<double>(wr[c0 + i]) * wr[c0 + i];
            float sc = std::max(1e-7f, static_cast<float>(std::sqrt(s2 / static_cast<double>(std::max<size_t>(1, len)))));
            sp[b] = kernels::float_to_f16(sc);
            const float inv_sc = 1.0f / sc;

            // Viterbi forward pass over 4 trellis states
            float dp_prev[4] = {1e30f, 1e30f, 1e30f, 1e30f};
            dp_prev[prev_end_state] = 0.0f;
            for (size_t i = 0; i < len; ++i) {
                const float target = wr[c0 + i] * inv_sc;
                float dp_cur[4] = {1e30f, 1e30f, 1e30f, 1e30f};
                for (uint32_t next_s = 0; next_s < 4; ++next_s) {
                    uint8_t best_prev = 0;
                    float best_cost = 1e30f;
                    for (uint32_t s = 0; s < 4; ++s) {
                        float diff = target - CurveTqMatrix::kTrellisLut[(s << 2) | next_s];
                        float cost = dp_prev[s] + diff * diff;
                        if (cost < best_cost) {
                            best_cost = cost;
                            best_prev = static_cast<uint8_t>(s);
                        }
                    }
                    dp_cur[next_s] = best_cost;
                    backptr[i * 4 + next_s] = best_prev;
                }
                for (int s = 0; s < 4; ++s) dp_prev[s] = dp_cur[s];
            }

            // Backtrack optimal state sequence
            uint32_t best_s = 0;
            for (uint32_t s = 1; s < 4; ++s) if (dp_prev[s] < dp_prev[best_s]) best_s = s;
            prev_end_state = best_s;

            std::vector<uint8_t> path(len);
            uint32_t cur = best_s;
            for (size_t i = len; i-- > 0;) {
                path[i] = static_cast<uint8_t>(cur);
                cur = backptr[i * 4 + cur];
            }
            for (size_t i = 0; i < len; ++i) {
                size_t c = c0 + i;
                rp[c >> 2] |= static_cast<uint8_t>((path[i] & 0x3u) << ((c & 3u) * 2u));
            }
        }
    }
    return m;
}

// ============================================================================
// Upgrade 7: BitsMoE Sub-Expert Bit-Plane Spectral Slicing + ILP Bit Allocation
// Allocates heterogeneous bit-widths b in {0, 1, 2, 3, 4} per spectral direction
// under a hard average bit budget via greedy marginal-distortion ILP.
// ============================================================================
struct BitsMoESlicePlan {
    std::vector<uint8_t> bit_widths; // b_k in {0,1,2,3,4} per spectral direction
    double avg_bits = 0.0;
    double est_distortion = 0.0;
};

inline BitsMoESlicePlan solve_bitsmoe_ilp(
    const std::vector<double>& singular_values,
    double target_avg_bits
) {
    BitsMoESlicePlan plan;
    const size_t K = singular_values.size();
    plan.bit_widths.assign(K, 0u);
    if (K == 0) return plan;

    const double total_budget = target_avg_bits * static_cast<double>(K);
    double used_bits = 0.0;

    // Distortion of direction k at b bits ~= s_k^2 * 4^{-b} (rate-distortion bound)
    auto delta_gain = [&](size_t k, uint8_t b) -> double {
        double e = singular_values[k] * singular_values[k];
        return e * (std::pow(4.0, -static_cast<double>(b)) - std::pow(4.0, -static_cast<double>(b + 1)));
    };

    while (used_bits + 1.0 <= total_budget + 1e-9) {
        size_t best_k = K;
        double best_gain = -1.0;
        for (size_t k = 0; k < K; ++k) {
            if (plan.bit_widths[k] < 4u) {
                double g = delta_gain(k, plan.bit_widths[k]);
                if (g > best_gain) {
                    best_gain = g;
                    best_k = k;
                }
            }
        }
        if (best_k == K) break;
        plan.bit_widths[best_k]++;
        used_bits += 1.0;
    }

    plan.avg_bits = used_bits / static_cast<double>(K);
    plan.est_distortion = 0.0;
    for (size_t k = 0; k < K; ++k) {
        plan.est_distortion += singular_values[k] * singular_values[k] * std::pow(4.0, -static_cast<double>(plan.bit_widths[k]));
    }
    return plan;
}

// ============================================================================
// Upgrade 8: Sign Lock-In Seed-Generated Rank-2 Sign Templates (~0 bpw signs)
// Generates deterministic sign template T[r, c] = sign(g0[r]*h0[c] + g1[r]*h1[c])
// from a 64-bit seed + compact per-row/col magnitude scales.
// ============================================================================
struct SignLockInMatrix {
    size_t rows = 0;
    size_t cols = 0;
    uint64_t seed = 0x516E10C0ULL;
    AlignedVec<float> g0, g1; // [rows]
    AlignedVec<float> h0, h1; // [cols]
    AlignedVec<uint16_t> row_mag_f16; // [rows]

    size_t serialized_nbytes() const noexcept {
        // Only rank-2 template vectors + row magnitudes -> < 0.10 bpw for large matrices!
        return 24 + (rows * 3 + cols * 2) * sizeof(uint16_t);
    }

    void gemv(const float* x, float* y) const noexcept {
        for (size_t r = 0; r < rows; ++r) {
            const float gr0 = g0[r], gr1 = g1[r];
            const float mag = kernels::f16_to_float(row_mag_f16[r]);
            float acc = 0.0f;
            for (size_t c = 0; c < cols; ++c) {
                float s = (gr0 * h0[c] + gr1 * h1[c] >= 0.0f) ? 1.0f : -1.0f;
                acc += s * x[c];
            }
            y[r] = acc * mag;
        }
    }
};

inline SignLockInMatrix fit_sign_lock_in(const float* W, size_t rows, size_t cols, uint64_t seed = 0x516E10C0ULL) {
    SignLockInMatrix sm;
    sm.rows = rows; sm.cols = cols; sm.seed = seed;
    sm.g0.assign(rows, 0.0f); sm.g1.assign(rows, 0.0f);
    sm.h0.assign(cols, 0.0f); sm.h1.assign(cols, 0.0f);
    sm.row_mag_f16.assign(rows, 0u);

    // Extract rank-2 sign template via 2-step power iteration
    for (size_t c = 0; c < cols; ++c) {
        uint64_t z = (seed ^ (c * kernels::SPECTRAL_SPLITMIX_GAMMA));
        sm.h0[c] = (z & 1ULL) ? 1.0f : -1.0f;
        sm.h1[c] = ((z >> 1) & 1ULL) ? 1.0f : -1.0f;
    }
    for (int it = 0; it < 3; ++it) {
        for (size_t r = 0; r < rows; ++r) {
            float s0 = 0.0f, s1 = 0.0f;
            for (size_t c = 0; c < cols; ++c) {
                float w = W[r * cols + c];
                s0 += w * sm.h0[c];
                s1 += w * sm.h1[c];
            }
            sm.g0[r] = s0; sm.g1[r] = s1;
        }
        for (size_t c = 0; c < cols; ++c) {
            float s0 = 0.0f, s1 = 0.0f;
            for (size_t r = 0; r < rows; ++r) {
                float w = W[r * cols + c];
                s0 += w * sm.g0[r];
                s1 += w * sm.g1[r];
            }
            sm.h0[c] = s0; sm.h1[c] = s1;
        }
    }
    for (size_t r = 0; r < rows; ++r) {
        double num = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            float sgn = (sm.g0[r] * sm.h0[c] + sm.g1[r] * sm.h1[c] >= 0.0f) ? 1.0f : -1.0f;
            num += static_cast<double>(W[r * cols + c]) * sgn;
        }
        float mag = static_cast<float>(num / static_cast<double>(std::max<size_t>(1, cols)));
        sm.row_mag_f16[r] = kernels::float_to_f16(mag);
    }
    return sm;
}

// ============================================================================
// v12.0 Rescued & Upgraded Codecs: CurveTQ-v12, BitsMoE-v12, SignLockIn-v12
// ============================================================================

// CurveTQ-v12: Smooth5/GSR-RHT pre-rotation + H_diag-weighted spline/Lloyd-Max QuantVecB
struct CurveTqMatrixV12 {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint8_t  bits = 2;
    ops::OrthogonalBackend ortho_backend = ops::OrthogonalBackend::GsrBlockRht256;
    uint64_t seed = kernels::SPECTRAL_SPLITMIX_GAMMA;
    std::vector<uint16_t> col_sqrt_h_fp16; // empty if unweighted
    std::vector<simd::QuantVecB> row_vecs;

    size_t serialized_nbytes() const noexcept {
        size_t sz = 24u + col_sqrt_h_fp16.size() * sizeof(uint16_t);
        for (const auto& qv : row_vecs) sz += 7u + qv.payload.size();
        return sz;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out(24u, 0u);
        uint32_t meta[4] = {
            0x32315443u, // "CT12"
            rows, cols,
            static_cast<uint32_t>(bits) |
                (static_cast<uint32_t>(static_cast<uint8_t>(ortho_backend)) << 8u) |
                (col_sqrt_h_fp16.empty() ? 0u : (1u << 16u))
        };
        std::memcpy(out.data(), meta, 16u);
        std::memcpy(out.data() + 16u, &seed, 8u);
        auto append = [&](const void* p, size_t n) {
            if (n == 0u) return;
            const size_t o = out.size(); out.resize(o + n); std::memcpy(out.data() + o, p, n);
        };
        if (!col_sqrt_h_fp16.empty()) append(col_sqrt_h_fp16.data(), col_sqrt_h_fp16.size() * sizeof(uint16_t));
        for (const auto& qv : row_vecs) {
            const uint8_t m = static_cast<uint8_t>((qv.bits & 0x0Fu) | ((static_cast<uint8_t>(qv.mode) & 0x07u) << 4u) | ((qv.rans_compressed ? 1u : 0u) << 7u));
            const uint32_t plen = static_cast<uint32_t>(qv.payload.size());
            append(&qv.scale_fp16, 2u);
            append(&m, 1u);
            append(&plen, 4u);
            append(qv.payload.data(), plen);
        }
        return out;
    }

    static bool deserialize(const uint8_t* data, size_t nbytes, CurveTqMatrixV12& out) {
        if (!data || nbytes < 24u) return false;
        uint32_t meta[4]{};
        std::memcpy(meta, data, 16u);
        if (meta[0] != 0x32315443u) return false;
        out.rows = meta[1];
        out.cols = meta[2];
        out.bits = static_cast<uint8_t>(meta[3] & 0xFFu);
        out.ortho_backend = static_cast<ops::OrthogonalBackend>((meta[3] >> 8u) & 0xFFu);
        const bool has_h = ((meta[3] >> 16u) & 1u) != 0u;
        std::memcpy(&out.seed, data + 16u, 8u);
        size_t off = 24u;
        out.col_sqrt_h_fp16.clear();
        if (has_h) {
            const size_t hb = static_cast<size_t>(out.cols) * sizeof(uint16_t);
            if (off + hb > nbytes) return false;
            out.col_sqrt_h_fp16.resize(out.cols);
            std::memcpy(out.col_sqrt_h_fp16.data(), data + off, hb);
            off += hb;
        }
        out.row_vecs.resize(out.rows);
        for (uint32_t r = 0u; r < out.rows; ++r) {
            if (off + 7u > nbytes) return false;
            auto& qv = out.row_vecs[r];
            qv.dim = out.cols;
            std::memcpy(&qv.scale_fp16, data + off, 2u);
            const uint8_t m = data[off + 2u];
            qv.bits = static_cast<uint8_t>(m & 0x0Fu);
            qv.mode = static_cast<simd::VectorQuantMode>((m >> 4u) & 0x07u);
            qv.rans_compressed = static_cast<uint8_t>((m >> 7u) & 0x01u);
            uint32_t plen = 0u;
            std::memcpy(&plen, data + off + 3u, 4u);
            off += 7u;
            if (off + plen > nbytes) return false;
            qv.payload.assign(data + off, data + off + plen);
            off += plen;
        }
        return off == nbytes;
    }

    void reconstruct(float* out_W) const {
        ops::OrthogonalTransformSpec ospec{ortho_backend, seed, cols, {}};
        std::vector<float> scr(std::max(32u, cols));
        std::vector<float> inv_sh(cols, 1.0f);
        if (!col_sqrt_h_fp16.empty()) {
            for (uint32_t c = 0u; c < cols; ++c) inv_sh[c] = 1.0f / std::max(1e-8f, kernels::f16_to_float(col_sqrt_h_fp16[c]));
        }
        for (uint32_t r = 0u; r < rows; ++r) {
            float* dst = out_W + static_cast<size_t>(r) * cols;
            simd::dequantize_vec_b(row_vecs[r], dst);
            ops::apply_orthogonal_transpose(ospec, dst, scr.data());
            if (!col_sqrt_h_fp16.empty()) {
                for (uint32_t c = 0u; c < cols; ++c) dst[c] *= inv_sh[c];
            }
        }
    }

    void gemv(const float* x_in, float* y_out) const {
        std::vector<float> x_rot(x_in, x_in + cols);
        if (!col_sqrt_h_fp16.empty()) {
            for (uint32_t c = 0u; c < cols; ++c) {
                x_rot[c] /= std::max(1e-8f, kernels::f16_to_float(col_sqrt_h_fp16[c]));
            }
        }
        ops::OrthogonalTransformSpec ospec{ortho_backend, seed, cols, {}};
        std::vector<float> scr(std::max(32u, cols));
        ops::apply_orthogonal_forward(ospec, x_rot.data(), scr.data());
        for (uint32_t r = 0u; r < rows; ++r) {
            y_out[r] = simd::dot_quantvec_avx2(row_vecs[r], x_rot.data());
        }
    }
};

inline CurveTqMatrixV12 quantize_curvetq_v12(
    const float* W, uint32_t rows, uint32_t cols,
    const float* H_diag = nullptr, uint8_t bits = 2,
    uint64_t seed = kernels::SPECTRAL_SPLITMIX_GAMMA)
{
    CurveTqMatrixV12 m;
    m.rows = rows; m.cols = cols;
    m.bits = std::clamp<uint8_t>(bits, 1u, 4u);
    m.seed = (seed != 0ULL) ? seed : kernels::SPECTRAL_SPLITMIX_GAMMA;
    m.ortho_backend = kernels::factorize_smooth5(cols).valid
        ? ops::OrthogonalBackend::Smooth5MixedRadix
        : ops::OrthogonalBackend::GsrBlockRht256;

    std::vector<float> sh(cols, 1.0f);
    if (H_diag) {
        m.col_sqrt_h_fp16.resize(cols);
        for (uint32_t c = 0u; c < cols; ++c) {
            m.col_sqrt_h_fp16[c] = kernels::float_to_f16(std::sqrt(std::max(1e-12f, H_diag[c])));
            sh[c] = std::max(1e-8f, kernels::f16_to_float(m.col_sqrt_h_fp16[c]));
        }
    }
    ops::OrthogonalTransformSpec ospec{m.ortho_backend, m.seed, cols, {}};
    std::vector<float> row_buf(cols), scr(std::max(32u, cols));
    m.row_vecs.resize(rows);
    const auto qmode = (m.bits == 2u) ? simd::VectorQuantMode::E8Lattice2b : simd::VectorQuantMode::LloydMaxScalar;
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* wr = W + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0u; c < cols; ++c) row_buf[c] = wr[c] * sh[c];
        ops::apply_orthogonal_forward(ospec, row_buf.data(), scr.data());
        m.row_vecs[r] = simd::quantize_vec_b(row_buf.data(), cols, m.bits, qmode, nullptr, false);
    }
    return m;
}

// BitsMoE-v12: Whitened spectral SVD + ILP bit allocation + QuantVecB (E8 / Lloyd-Max / HQubo1b)
struct BitsMoEMatrixV12 {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t rank = 0;
    uint64_t seed_u = kernels::SPECTRAL_SPLITMIX_GAMMA;
    uint64_t seed_v = kernels::SPECTRAL_SPLITMIX_GAMMA ^ 0xA5A5A5A5A5A5A5A5ULL;
    std::vector<uint16_t> sigma_fp16;
    std::vector<simd::QuantVecB> U_q;
    std::vector<simd::QuantVecB> V_q;

    size_t serialized_nbytes() const noexcept {
        size_t sz = 32u + sigma_fp16.size() * sizeof(uint16_t);
        for (const auto& q : U_q) sz += 7u + q.payload.size();
        for (const auto& q : V_q) sz += 7u + q.payload.size();
        return sz;
    }

    void reconstruct(float* out_W) const {
        std::fill_n(out_W, static_cast<size_t>(rows) * cols, 0.0f);
        ops::OrthogonalTransformSpec su{ops::OrthogonalBackend::GsrBlockRht256, seed_u, rows, {}};
        ops::OrthogonalTransformSpec sv{ops::OrthogonalBackend::GsrBlockRht256, seed_v, cols, {}};
        std::vector<float> u(rows), v(cols), scr_u(std::max(32u, rows)), scr_v(std::max(32u, cols));
        for (uint32_t k = 0u; k < rank; ++k) {
            simd::dequantize_vec_b(U_q[k], u.data());
            simd::dequantize_vec_b(V_q[k], v.data());
            ops::apply_orthogonal_transpose(su, u.data(), scr_u.data());
            ops::apply_orthogonal_transpose(sv, v.data(), scr_v.data());
            const float sig = kernels::f16_to_float(sigma_fp16[k]);
            for (uint32_t r = 0u; r < rows; ++r) {
                const float su_r = sig * u[r];
                float* dst = out_W + static_cast<size_t>(r) * cols;
                for (uint32_t c = 0u; c < cols; ++c) dst[c] += su_r * v[c];
            }
        }
    }

    void gemv(const float* x_in, float* y_out) const {
        std::fill_n(y_out, rows, 0.0f);
        std::vector<float> x_rot(x_in, x_in + cols);
        ops::OrthogonalTransformSpec su{ops::OrthogonalBackend::GsrBlockRht256, seed_u, rows, {}};
        ops::OrthogonalTransformSpec sv{ops::OrthogonalBackend::GsrBlockRht256, seed_v, cols, {}};
        std::vector<float> scr(std::max(32u, std::max(rows, cols)));
        ops::apply_orthogonal_forward(sv, x_rot.data(), scr.data());

        std::vector<float> y_rot(rows, 0.0f);
        std::vector<float> u(rows);
        for (uint32_t k = 0u; k < rank; ++k) {
            const float coeff = kernels::f16_to_float(sigma_fp16[k]) * simd::dot_quantvec_avx2(V_q[k], x_rot.data());
            simd::dequantize_vec_b(U_q[k], u.data());
            for (uint32_t r = 0u; r < rows; ++r) y_rot[r] += coeff * u[r];
        }
        ops::apply_orthogonal_transpose(su, y_rot.data(), scr.data());
        std::copy(y_rot.begin(), y_rot.end(), y_out);
    }
};

inline BitsMoEMatrixV12 quantize_bitsmoe_v12(
    const float* W, uint32_t rows, uint32_t cols,
    const float* X_calib = nullptr, uint32_t T_calib = 0u,
    uint32_t rank = 64u, double target_avg_bits = 2.0)
{
    BitsMoEMatrixV12 bm;
    bm.rows = rows; bm.cols = cols;
    bm.rank = std::min({rank, rows, cols});
    if (bm.rank == 0u) return bm;

    const bool has_h = (X_calib != nullptr && T_calib >= 2u);
    math::WoodburyWhitener ww;
    std::vector<double> W_work(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < W_work.size(); ++i) W_work[i] = static_cast<double>(W[i]);
    std::vector<double> A(W_work.size());
    if (has_h) {
        ww.init(X_calib, T_calib, cols, 0.03);
        ww.apply_sqrt_right(W_work.data(), rows, A.data());
    } else {
        A = std::move(W_work);
    }

    auto svd = ops::detail::fast_thin_svd_f64(A.data(), rows, cols, bm.rank);
    bm.rank = std::min(bm.rank, svd.K);
    std::vector<double> sv_sub(svd.S.begin(), svd.S.begin() + bm.rank);
    auto plan = solve_bitsmoe_ilp(sv_sub, target_avg_bits);

    std::vector<double> V_unw(static_cast<size_t>(bm.rank) * cols);
    if (has_h) ww.apply_inv_sqrt_right(svd.V_rows.data(), bm.rank, V_unw.data());
    else       std::copy(svd.V_rows.begin(), svd.V_rows.begin() + static_cast<size_t>(bm.rank) * cols, V_unw.begin());

    bm.sigma_fp16.resize(bm.rank);
    bm.U_q.resize(bm.rank);
    bm.V_q.resize(bm.rank);

    ops::OrthogonalTransformSpec su{ops::OrthogonalBackend::GsrBlockRht256, bm.seed_u, rows, {}};
    ops::OrthogonalTransformSpec sv{ops::OrthogonalBackend::GsrBlockRht256, bm.seed_v, cols, {}};
    std::vector<float> u(rows), v(cols), scr(std::max(32u, std::max(rows, cols)));
    for (uint32_t k = 0u; k < bm.rank; ++k) {
        const uint8_t b = std::max<uint8_t>(1u, plan.bit_widths[k]);
        bm.sigma_fp16[k] = kernels::float_to_f16(static_cast<float>(svd.S[k]));
        for (uint32_t r = 0u; r < rows; ++r) u[r] = static_cast<float>(svd.U_rows[static_cast<size_t>(k) * rows + r]);
        for (uint32_t c = 0u; c < cols; ++c) v[c] = static_cast<float>(V_unw[static_cast<size_t>(k) * cols + c]);
        ops::apply_orthogonal_forward(su, u.data(), scr.data());
        ops::apply_orthogonal_forward(sv, v.data(), scr.data());
        const auto vmode = (b == 2u) ? simd::VectorQuantMode::E8Lattice2b : simd::VectorQuantMode::LloydMaxScalar;
        bm.U_q[k] = simd::quantize_vec_b(u.data(), rows, b, vmode, nullptr, false);
        bm.V_q[k] = simd::quantize_vec_b(v.data(), cols, b, vmode, nullptr, false);
    }
    return bm;
}

// SignLockIn-v12: H_lambda-weighted Sign Lock-In (rank-2 sign template + H-optimal row scales)
struct SignLockInMatrixV12 {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t seed = 0x516E10C1ULL;
    AlignedVec<float> g0, g1;
    AlignedVec<float> h0, h1;
    AlignedVec<uint16_t> row_mag_f16;

    size_t serialized_nbytes() const noexcept {
        return 24u + (static_cast<size_t>(rows) * 3u + static_cast<size_t>(cols) * 2u) * sizeof(uint16_t);
    }

    void reconstruct(float* out_W) const noexcept {
        for (uint32_t r = 0u; r < rows; ++r) {
            const float gr0 = g0[r], gr1 = g1[r];
            const float mag = kernels::f16_to_float(row_mag_f16[r]);
            float* dst = out_W + static_cast<size_t>(r) * cols;
            for (uint32_t c = 0u; c < cols; ++c) {
                dst[c] = ((gr0 * h0[c] + gr1 * h1[c] >= 0.0f) ? 1.0f : -1.0f) * mag;
            }
        }
    }

    void gemv(const float* x, float* y) const noexcept {
        for (uint32_t r = 0u; r < rows; ++r) {
            const float gr0 = g0[r], gr1 = g1[r];
            const float mag = kernels::f16_to_float(row_mag_f16[r]);
            float acc = 0.0f;
            for (uint32_t c = 0u; c < cols; ++c) {
                const float s = (gr0 * h0[c] + gr1 * h1[c] >= 0.0f) ? 1.0f : -1.0f;
                acc += s * x[c];
            }
            y[r] = acc * mag;
        }
    }
};

inline SignLockInMatrixV12 fit_sign_lock_in_v12(
    const float* W, uint32_t rows, uint32_t cols,
    const float* H_diag = nullptr, uint64_t seed = 0x516E10C1ULL)
{
    SignLockInMatrixV12 sm;
    sm.rows = rows; sm.cols = cols; sm.seed = seed;
    sm.g0.assign(rows, 0.0f); sm.g1.assign(rows, 0.0f);
    sm.h0.assign(cols, 0.0f); sm.h1.assign(cols, 0.0f);
    sm.row_mag_f16.assign(rows, 0u);

    std::vector<float> hw(cols, 1.0f);
    if (H_diag) for (uint32_t c = 0u; c < cols; ++c) hw[c] = std::max(1e-8f, H_diag[c]);

    for (uint32_t c = 0u; c < cols; ++c) {
        uint64_t z = (seed ^ (static_cast<uint64_t>(c) * kernels::SPECTRAL_SPLITMIX_GAMMA));
        sm.h0[c] = (z & 1ULL) ? 1.0f : -1.0f;
        sm.h1[c] = ((z >> 1) & 1ULL) ? 1.0f : -1.0f;
    }
    for (int it = 0; it < 4; ++it) {
        for (uint32_t r = 0u; r < rows; ++r) {
            float s0 = 0.0f, s1 = 0.0f;
            const float* wr = W + static_cast<size_t>(r) * cols;
            for (uint32_t c = 0u; c < cols; ++c) {
                const float w = wr[c] * hw[c];
                s0 += w * sm.h0[c];
                s1 += w * sm.h1[c];
            }
            sm.g0[r] = s0; sm.g1[r] = s1;
        }
        for (uint32_t c = 0u; c < cols; ++c) {
            float s0 = 0.0f, s1 = 0.0f;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float w = W[static_cast<size_t>(r) * cols + c] * hw[c];
                s0 += w * sm.g0[r];
                s1 += w * sm.g1[r];
            }
            sm.h0[c] = s0; sm.h1[c] = s1;
        }
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        double num = 0.0, den = 0.0;
        const float* wr = W + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0u; c < cols; ++c) {
            const float sgn = (sm.g0[r] * sm.h0[c] + sm.g1[r] * sm.h1[c] >= 0.0f) ? 1.0f : -1.0f;
            num += static_cast<double>(hw[c]) * wr[c] * sgn;
            den += static_cast<double>(hw[c]);
        }
        const float mag = static_cast<float>(num / std::max(1e-12, den));
        sm.row_mag_f16[r] = kernels::float_to_f16(mag);
    }
    return sm;
}

} // namespace spectral::compression
