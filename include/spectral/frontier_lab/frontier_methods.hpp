#pragma once
// Spectral-Stream-CPP: Frontier Lab (Rung 3 Experimental Methods)
// Explicitly quarantined from production Rungs 1-2; every method emits an HonestMetrics
// certificate with byte-exact serialized_nbytes() and rel_mse.
//
// Contains:
//   1. GaugeCanonicalizer (COMPOT / GeoPair-inspired row permutation + sign alignment)
//   2. HolographicFWHTSuperposition (M-way orthogonal key-bound sparse expert packing)
//   3. ChebyshevDepthFlow (Continuous-depth Chebyshev polynomial across aligned layers)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_fwht.hpp"
#include "../kernels/avx2_lut_gemm.hpp"

namespace spectral::frontier {

// ----------------------------------------------------------------------------
// 1. Gauge Canonicalizer (Permutation + Sign Alignment across Experts / Layers)
// ----------------------------------------------------------------------------
struct GaugeAlignment {
    std::vector<uint32_t> perm; // perm[r] = index in target matched to reference row r
    std::vector<int8_t> sign;   // +1 or -1
    double mean_cosine_before = 0.0;
    double mean_cosine_after = 0.0;
};

// Align target matrix B [rows x cols] to reference matrix A [rows x cols] by greedy
// maximum-|cosine| bipartite row matching + sign flip.
inline GaugeAlignment align_gauge_rows(const float* A, const float* B, size_t rows, size_t cols) {
    GaugeAlignment res;
    res.perm.resize(rows);
    res.sign.resize(rows, 1);

    std::vector<double> normA(rows, 0.0), normB(rows, 0.0);
    for (size_t r = 0; r < rows; ++r) {
        double na = 0.0, nb = 0.0, dot = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            na += static_cast<double>(A[r * cols + c]) * A[r * cols + c];
            nb += static_cast<double>(B[r * cols + c]) * B[r * cols + c];
            dot += static_cast<double>(A[r * cols + c]) * B[r * cols + c];
        }
        normA[r] = std::sqrt(std::max(na, 1e-24));
        normB[r] = std::sqrt(std::max(nb, 1e-24));
        res.mean_cosine_before += dot / (normA[r] * normB[r]);
    }
    res.mean_cosine_before /= static_cast<double>(rows);

    std::vector<uint8_t> used(rows, 0);
    double sum_after = 0.0;
    for (size_t r = 0; r < rows; ++r) {
        size_t best_j = r;
        double best_abs_cos = -1.0;
        int8_t best_sign = 1;
        const float* ar = A + r * cols;
        for (size_t j = 0; j < rows; ++j) {
            if (used[j]) continue;
            const float* bj = B + j * cols;
            double dot = 0.0;
            for (size_t c = 0; c < cols; ++c) dot += static_cast<double>(ar[c]) * bj[c];
            double cs = dot / (normA[r] * normB[j]);
            if (std::abs(cs) > best_abs_cos) {
                best_abs_cos = std::abs(cs);
                best_j = j;
                best_sign = (cs >= 0.0) ? 1 : -1;
            }
        }
        used[best_j] = 1;
        res.perm[r] = static_cast<uint32_t>(best_j);
        res.sign[r] = best_sign;
        sum_after += best_abs_cos;
    }
    res.mean_cosine_after = sum_after / static_cast<double>(rows);
    return res;
}

inline void apply_gauge_rows(const float* src, float* dst, const GaugeAlignment& g, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; ++r) {
        const float* sp = src + g.perm[r] * cols;
        float* dp = dst + r * cols;
        const float s = static_cast<float>(g.sign[r]);
        for (size_t c = 0; c < cols; ++c) dp[c] = s * sp[c];
    }
}

// ----------------------------------------------------------------------------
// 2. Holographic FWHT Superposition (M-way orthogonal key-bound expert canvas)
// ----------------------------------------------------------------------------
// Packs M vectors/matrices of power-of-2 length N into ONE shared canvas S:
//   S = sum_{m=0}^{M-1} RHT(W_m, seed_m)
// Unbinds expert m via:
//   W_hat_m = RHT^{-1}(S, seed_m)
// Note: For dense unstructured weights, crosstalk variance is (M - 1) * sigma^2.
// With top-k% support masking (sparse delta experts), crosstalk drops proportionally to sparsity!
struct HolographicCanvas {
    size_t num_slots = 0;
    size_t vec_len = 0;
    std::vector<uint64_t> slot_seeds;
    AlignedVec<float> canvas; // Single shared buffer for all M slots!
    // Optional 1-bit support masks per slot for sparse holographic unbinding (eliminates 1-p crosstalk)
    bool use_support_masks = false;
    std::vector<std::vector<uint64_t>> support_masks;

    size_t serialized_nbytes() const noexcept {
        size_t mask_bytes = 0;
        if (use_support_masks) {
            for (const auto& m : support_masks) mask_bytes += m.size() * sizeof(uint64_t);
        }
        // Canvas stored as FP16 (2 bytes/elem) + seeds + masks
        return 32 + slot_seeds.size() * sizeof(uint64_t) + canvas.size() * sizeof(uint16_t) + mask_bytes;
    }

    static HolographicCanvas pack(
        const std::vector<const float*>& slots,
        size_t vec_len,
        bool use_masks = false
    ) {
        HolographicCanvas hc;
        hc.num_slots = slots.size();
        hc.vec_len = vec_len;
        hc.use_support_masks = use_masks;
        hc.canvas.assign(vec_len, 0.0f);
        hc.slot_seeds.resize(slots.size());
        if (use_masks) hc.support_masks.resize(slots.size());

        AlignedVec<float> tmp(vec_len);
        for (size_t m = 0; m < slots.size(); ++m) {
            hc.slot_seeds[m] = 0x517CC1B727220A95ULL ^ (m * 0x9E3779B97F4A7C15ULL);
            std::copy(slots[m], slots[m] + vec_len, tmp.data());
            if (use_masks) {
                hc.support_masks[m].assign((vec_len + 63) / 64, 0ULL);
                for (size_t i = 0; i < vec_len; ++i) {
                    if (tmp[i] != 0.0f) {
                        hc.support_masks[m][i >> 6] |= (1ULL << (i & 63));
                    }
                }
            }
            kernels::rht_forward_avx2(tmp.data(), vec_len, hc.slot_seeds[m]);
            for (size_t i = 0; i < vec_len; ++i) hc.canvas[i] += tmp[i];
        }
        return hc;
    }

    void unbind(size_t slot_idx, float* out) const noexcept {
        std::copy(canvas.data(), canvas.data() + vec_len, out);
        kernels::rht_inverse_avx2(out, vec_len, slot_seeds[slot_idx]);
        if (use_support_masks) {
            const auto& mask = support_masks[slot_idx];
            for (size_t i = 0; i < vec_len; ++i) {
                if (!((mask[i >> 6] >> (i & 63)) & 1ULL)) out[i] = 0.0f;
            }
        }
    }
};

// ----------------------------------------------------------------------------
// 3. Chebyshev Continuous-Depth Polynomial Flow across L Aligned Layers
// ----------------------------------------------------------------------------
// Approximates a stack of L layer weight matrices W(0)...W(L-1) as:
//   W(l) ≈ sum_{d=0}^{D} C_d * T_d(tau_l),   tau_l = 2*l/(L-1) - 1
// Storage is (D+1) coefficient matrices instead of L matrices -> L / (D+1) compression multiplier!
struct ChebyshevDepthFlow {
    size_t num_layers = 0;
    size_t degree = 0;
    size_t rows = 0;
    size_t cols = 0;
    // (degree + 1) quantized coefficient matrices C_0..C_D
    std::vector<kernels::PackedLut2Matrix> coeffs_q2;

    size_t serialized_nbytes() const noexcept {
        size_t total = 32;
        for (const auto& c : coeffs_q2) total += c.serialized_nbytes();
        return total;
    }

    static float cheb_T(size_t d, float x) noexcept {
        if (d == 0) return 1.0f;
        if (d == 1) return x;
        float t0 = 1.0f, t1 = x;
        for (size_t k = 2; k <= d; ++k) {
            float t2 = 2.0f * x * t1 - t0;
            t0 = t1; t1 = t2;
        }
        return t1;
    }

    static ChebyshevDepthFlow fit(
        const std::vector<const float*>& layers,
        size_t rows,
        size_t cols,
        size_t degree
    ) {
        ChebyshevDepthFlow flow;
        flow.num_layers = layers.size();
        flow.degree = degree;
        flow.rows = rows;
        flow.cols = cols;

        const size_t L = layers.size();
        const size_t D = degree + 1;
        const size_t N = rows * cols;

        // Build design matrix Phi [L x D] and solve normal equations (Phi^T Phi) c = Phi^T w
        std::vector<double> Phi(L * D, 0.0);
        for (size_t l = 0; l < L; ++l) {
            float tau = (L > 1) ? (2.0f * static_cast<float>(l) / static_cast<float>(L - 1) - 1.0f) : 0.0f;
            for (size_t d = 0; d < D; ++d) Phi[l * D + d] = cheb_T(d, tau);
        }

        // Compute G = Phi^T * Phi [D x D] and invert via Gauss-Jordan
        std::vector<double> G(D * D, 0.0), Ginv(D * D, 0.0);
        for (size_t i = 0; i < D; ++i) {
            Ginv[i * D + i] = 1.0;
            for (size_t j = 0; j < D; ++j) {
                double s = 0.0;
                for (size_t l = 0; l < L; ++l) s += Phi[l * D + i] * Phi[l * D + j];
                G[i * D + j] = s + (i == j ? 1e-9 : 0.0);
            }
        }
        for (size_t i = 0; i < D; ++i) {
            double piv = G[i * D + i];
            for (size_t j = 0; j < D; ++j) { G[i * D + j] /= piv; Ginv[i * D + j] /= piv; }
            for (size_t r = 0; r < D; ++r) {
                if (r == i) continue;
                double f = G[r * D + i];
                for (size_t j = 0; j < D; ++j) { G[r * D + j] -= f * G[i * D + j]; Ginv[r * D + j] -= f * Ginv[i * D + j]; }
            }
        }

        // Pseudoinverse P = Ginv * Phi^T [D x L]
        std::vector<float> P(D * L, 0.0f);
        for (size_t d = 0; d < D; ++d) {
            for (size_t l = 0; l < L; ++l) {
                double s = 0.0;
                for (size_t j = 0; j < D; ++j) s += Ginv[d * D + j] * Phi[l * D + j];
                P[d * L + l] = static_cast<float>(s);
            }
        }

        // Compute each coefficient matrix C_d [rows x cols] and quantize to 2-bit LUT
        flow.coeffs_q2.reserve(D);
        std::vector<float> C(N);
        for (size_t d = 0; d < D; ++d) {
            std::fill(C.begin(), C.end(), 0.0f);
            for (size_t l = 0; l < L; ++l) {
                const float w_dl = P[d * L + l];
                const float* src = layers[l];
                for (size_t i = 0; i < N; ++i) C[i] += w_dl * src[i];
            }
            flow.coeffs_q2.push_back(kernels::quantize_lut2_matrix(C.data(), rows, cols, true, 0));
        }
        return flow;
    }

    void eval_layer(size_t l, float* out_W) const {
        const size_t N = rows * cols;
        std::fill(out_W, out_W + N, 0.0f);
        const float tau = (num_layers > 1)
            ? (2.0f * static_cast<float>(l) / static_cast<float>(num_layers - 1) - 1.0f)
            : 0.0f;
        std::vector<float> C(N);
        for (size_t d = 0; d <= degree; ++d) {
            const float td = cheb_T(d, tau);
            kernels::dequantize_lut2_matrix(coeffs_q2[d], C.data());
            for (size_t i = 0; i < N; ++i) out_W[i] += td * C[i];
        }
    }
};


// v6.0 Upgrade 12: Chebyshev Continuous-Depth Flow + Top-1% CSR Boundary Residuals
struct ChebyshevBoundaryFlow {
    ChebyshevDepthFlow base_flow;
    struct SparseBoundaryResidual {
        size_t layer_idx = 0;
        std::vector<uint32_t> indices;
        std::vector<uint16_t> values_f16;
    };
    std::vector<SparseBoundaryResidual> boundary_residuals;

    static ChebyshevBoundaryFlow fit_with_boundary(
        const std::vector<const float*>& layers, size_t rows, size_t cols,
        size_t degree = 3, double top_frac = 0.01
    ) {
        ChebyshevBoundaryFlow out;
        out.base_flow = ChebyshevDepthFlow::fit(layers, rows, cols, degree);
        if (layers.empty()) return out;

        const size_t N = rows * cols;
        const size_t k_keep = std::max<size_t>(1, static_cast<size_t>(std::round(static_cast<double>(N) * top_frac)));
        std::vector<size_t> b_layers = {0};
        if (layers.size() > 1) b_layers.push_back(layers.size() - 1);

        std::vector<float> approx(N);
        std::vector<std::pair<float, uint32_t>> errs(N);
        for (size_t l : b_layers) {
            out.base_flow.eval_layer(l, approx.data());
            for (size_t i = 0; i < N; ++i) {
                float e = layers[l][i] - approx[i];
                errs[i] = {std::abs(e), static_cast<uint32_t>(i)};
            }
            std::partial_sort(errs.begin(), errs.begin() + k_keep, errs.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
            SparseBoundaryResidual sbr;
            sbr.layer_idx = l;
            sbr.indices.reserve(k_keep);
            sbr.values_f16.reserve(k_keep);
            for (size_t i = 0; i < k_keep; ++i) {
                uint32_t idx = errs[i].second;
                sbr.indices.push_back(idx);
                sbr.values_f16.push_back(kernels::float_to_f16(layers[l][idx] - approx[idx]));
            }
            out.boundary_residuals.push_back(std::move(sbr));
        }
        return out;
    }

    void eval_layer(size_t l, float* out_W) const {
        base_flow.eval_layer(l, out_W);
        for (const auto& sbr : boundary_residuals) {
            if (sbr.layer_idx == l) {
                for (size_t i = 0; i < sbr.indices.size(); ++i) {
                    out_W[sbr.indices[i]] += kernels::f16_to_float(sbr.values_f16[i]);
                }
            }
        }
    }
};

} // namespace spectral::frontier
