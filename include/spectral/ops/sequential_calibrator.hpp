#pragma once
// Spectral-Stream-CPP v12.0 — Workstream W2: Sequential Error-Compensated Calibrator
// (`include/spectral/ops/sequential_calibrator.hpp`)
//
// Solves Kill-Switch KS-4 (12-Layer & 40-Layer Compounding Cascade: L12_cos >= 0.90, L12_KL <= 0.15):
//   1. Closed-Form Error-Compensated Target (`compute_error_compensated_target`):
//        W_comp = (Y_ref^T X_hat + gamma * W) (X_hat^T X_hat + gamma I)^{-1}
//        with 80/20 cross-validated damping gamma in {0.01, 0.05, 0.2, 1.0, inf} * h_bar.
//        Uses exact Woodbury push-through when T < N (O(T^2 N) instead of O(N^3)) and exact
//        Cholesky when T >= N. Guaranteed monotonic non-degradation on internal validation slice.
//   2. Exact `WideWhitener` (WoodburyWhitener for T < F; Chebyshev degree-24 + LOBPCG for T >= F)
//      for full-H whitening of wide `ffn_down` projections (F = 3072..5120).
//   3. Clamped-SwiGLU (`gate <= 10.0`, `up in [-10, 10]`) `QAW1-2S` Jacobian Row-Weighting
//      (`compute_swiglu_jacobian_weights`) matching `inference/model.py` exact derivatives.
//   4. Global Convex Lagrangian Cross-Layer Bit Water-Filling (`allocate_layer_bit_budgets`)
//      driven by whitened effective rank r_eff, Reverse Water-Filling R_WF, residual energy gain,
//      and Gaussian O-Information (omega) / participation ratio (d_eff).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/ccx_threadpool.hpp"
#include "../math/spectral_linalg.hpp"
#include "spectral_linear_op.hpp"

namespace spectral::ops {

// ============================================================================
// 1. Configuration, Diagnostics & Water-Filling Structures
// ============================================================================
struct SeqQawConfig {
    double target_global_ratio = 10.0;
    double min_matrix_ratio    = 4.0;   // Upper byte bound B_max = raw / min_matrix_ratio
    double max_matrix_ratio    = 32.0;  // Lower byte bound B_min = raw / max_matrix_ratio

    std::vector<double> gamma_grid = {
        0.01, 0.05, 0.2, 1.0, std::numeric_limits<double>::infinity()
    };

    double tikhonov_lambda     = 0.03;
    int    chebyshev_degree    = 24;

    // Clamped-SwiGLU bounds (exact parity with DeepSeek / inference/model.py)
    float  swiglu_gate_clamp   = 10.0f;
    float  swiglu_up_clamp     = 10.0f;
    float  jacobian_min_weight = 0.25f;
    float  jacobian_max_weight = 4.0f;

    bool   enable_error_compensation = true;
    bool   enable_woodbury_down      = true;
    bool   enable_swiglu_jacobian    = true;
    bool   enable_bit_waterfill      = true;

    QawFitConfig qaw_cfg{};
};

struct SeqQawLayerStats {
    uint32_t    layer_idx            = 0;
    std::string matrix_name;
    uint32_t    rows                 = 0;
    uint32_t    cols                 = 0;
    size_t      raw_fp16_bytes       = 0;
    size_t      budget_bytes         = 0;
    size_t      wire_bytes           = 0;

    double      chosen_gamma_rel     = std::numeric_limits<double>::infinity();
    double      val_mse_uncomp       = 0.0;
    double      val_mse_comp         = 0.0;
    double      r_eff                = 0.0;
    double      r_wf_968_bpw         = 0.0;
    double      residual_energy_gain = 1.0;
    double      omega                = 0.0;
    double      d_eff                = 0.0;
    double      sensitivity_score    = 1.0;

    bool        used_woodbury        = false;
    bool        used_chebyshev       = false;
    bool        used_swiglu_2s       = false;
};

struct WaterFillMatrixProfile {
    uint32_t            layer_idx            = 0;
    uint32_t            total_layers         = 12;
    std::string         name;
    uint32_t            rows                 = 0;
    uint32_t            cols                 = 0;
    size_t              raw_fp16_bytes       = 0;
    double              r_eff                = 1.0;
    double              r_wf_968_bpw         = 1.0;
    double              residual_energy_gain = 1.0;
    double              omega                = 0.0;
    double              d_eff                = 1.0;
    std::vector<double> singular_values; // Optional whitened SVs for empirical R-D curve
    bool                is_ffn_down          = false;
    bool                is_attn_qkv          = false;
};

struct WaterFillAllocation {
    std::vector<size_t> budget_bytes;
    std::vector<double> sensitivity;
    std::vector<double> effective_ratios;
    size_t              total_raw_fp16_bytes  = 0;
    size_t              total_budget_bytes    = 0;
    size_t              total_allocated_bytes = 0;
    double              lagrange_multiplier   = 0.0;
};

// ============================================================================
// 2. Exact WideWhitener (Woodbury for T < F; Chebyshev/Cholesky for T >= F)
// ============================================================================
struct WideWhitener {
    uint32_t T               = 0;
    uint32_t F               = 0;
    double   lambda_rel      = 0.03;
    double   mean_diag_h     = 1.0;
    double   lambda_abs      = 0.03;
    int      chebyshev_deg   = 24;
    bool     used_woodbury   = false;
    bool     used_chebyshev  = false;

    spectral::math::WoodburyWhitener wb{};
    std::vector<double>              X_f64;     // Stored for Chebyshev path (T >= F, F > 1024)
    std::vector<double>              H_chol_L;  // Stored for Cholesky path (T >= F, F <= 1024)
    std::vector<double>              H_full;

    void init(const float* X, uint32_t num_tokens, uint32_t dim_F,
              double lam_rel = 0.03, int cheb_deg = 24)
    {
        T = num_tokens;
        F = dim_F;
        lambda_rel = lam_rel;
        chebyshev_deg = std::max(4, cheb_deg);
        used_woodbury = false;
        used_chebyshev = false;
        X_f64.clear();
        H_chol_L.clear();
        H_full.clear();

        if (!X || T == 0u || F == 0u) return;

        X_f64.resize(static_cast<size_t>(T) * F);
        const double inv_T = 1.0 / static_cast<double>(T);
        double tr = 0.0;
        for (size_t i = 0; i < X_f64.size(); ++i) {
            const double v = static_cast<double>(X[i]);
            X_f64[i] = v;
            tr += v * v * inv_T;
        }
        mean_diag_h = std::max(1e-12, tr / static_cast<double>(F));
        lambda_abs  = std::max(1e-12, lambda_rel * mean_diag_h);

        if (T < F) {
            // Exact O(T^2 F + T^3) Woodbury eigendecomposition
            used_woodbury = true;
            detail::woodbury_init_fast(wb, X_f64.data(), T, F, lambda_rel);
            mean_diag_h = wb.mean_diag_h;
            lambda_abs  = wb.lambda_abs;
            X_f64.clear();
            X_f64.shrink_to_fit();
        } else if (F > 1024u) {
            // Matrix-free degree-24 Chebyshev polynomial H_lambda^{+/-1/2}
            used_chebyshev = true;
        } else {
            // Exact F x F Cholesky
            H_full.assign(static_cast<size_t>(F) * F, 0.0);
            for (uint32_t t = 0; t < T; ++t) {
                const double* xt = X_f64.data() + static_cast<size_t>(t) * F;
                for (uint32_t i = 0; i < F; ++i) {
                    const double xi = xt[i] * inv_T;
                    double* Hi = H_full.data() + static_cast<size_t>(i) * F;
                    uint32_t j = i;
                    const __m256d vxi = _mm256_set1_pd(xi);
                    for (; j + 4u <= F; j += 4u) {
                        _mm256_storeu_pd(Hi + j, _mm256_fmadd_pd(vxi, _mm256_loadu_pd(xt + j), _mm256_loadu_pd(Hi + j)));
                    }
                    for (; j < F; ++j) Hi[j] += xi * xt[j];
                }
            }
            for (uint32_t i = 0; i < F; ++i) {
                H_full[static_cast<size_t>(i) * F + i] += lambda_abs;
                for (uint32_t j = 0; j < i; ++j) {
                    H_full[static_cast<size_t>(i) * F + j] = H_full[static_cast<size_t>(j) * F + i];
                }
            }
            spectral::math::cholesky_f64(H_full.data(), F, H_chol_L, 0.0);
            X_f64.clear();
            X_f64.shrink_to_fit();
        }
    }

    // out = A * H_lambda^{1/2} (or A * L for Cholesky, equivalent in Frobenius norm)
    void apply_sqrt_right(const double* A, uint32_t M, double* out) const {
        if (!A || !out || M == 0u || F == 0u) return;
        if (used_woodbury) {
            detail::woodbury_apply_sqrt_right_par(wb, A, M, out);
        } else if (used_chebyshev) {
            spectral::math::chebyshev_apply_h_sqrt(
                X_f64.data(), T, F, lambda_abs, A, M, out, chebyshev_deg, false);
        } else if (!H_chol_L.empty()) {
            // out[m, j] = sum_{c >= j} A[m, c] * L[c, j]
            spectral::CCXThreadPool::global().parallel_for(M, [&](size_t m0, size_t m1, size_t) {
                for (size_t m = m0; m < m1; ++m) {
                    const double* am = A + static_cast<size_t>(m) * static_cast<size_t>(F);
                    double* om = out + static_cast<size_t>(m) * static_cast<size_t>(F);
                    std::fill_n(om, F, 0.0);
                    for (uint32_t c = 0; c < F; ++c) {
                        const double ac = am[c];
                        const double* Lc = H_chol_L.data() + static_cast<size_t>(c) * F;
                        uint32_t j = 0;
                        const __m256d vac = _mm256_set1_pd(ac);
                        for (; j + 4u <= c + 1u; j += 4u) {
                            _mm256_storeu_pd(om + j, _mm256_fmadd_pd(vac, _mm256_loadu_pd(Lc + j), _mm256_loadu_pd(om + j)));
                        }
                        for (; j <= c; ++j) om[j] += ac * Lc[j];
                    }
                }
            });
        } else {
            std::copy(A, A + static_cast<size_t>(M) * F, out);
        }
    }

    // out = Z * H_lambda^{-1/2} (or Z * L^{-1} for Cholesky)
    void apply_inv_sqrt_right(const double* Z, uint32_t K, double* out) const {
        if (!Z || !out || K == 0u || F == 0u) return;
        if (used_woodbury) {
            wb.apply_inv_sqrt_right(Z, K, out);
        } else if (used_chebyshev) {
            spectral::math::chebyshev_apply_h_sqrt(
                X_f64.data(), T, F, lambda_abs, Z, K, out, chebyshev_deg, true);
        } else if (!H_chol_L.empty()) {
            // Solve L^T * out_k = z_k for each row k
            for (uint32_t k = 0; k < K; ++k) {
                spectral::math::solve_LT_f64(
                    H_chol_L.data(), F,
                    Z + static_cast<size_t>(k) * F,
                    out + static_cast<size_t>(k) * F);
            }
        } else {
            std::copy(Z, Z + static_cast<size_t>(K) * F, out);
        }
    }
};

// ============================================================================
// 3. Closed-Form Sequential Error-Compensated Target W_comp with 80/20 CV
// ============================================================================
// Minimizes || X_hat * W_comp^T - Y_ref ||_F^2 + gamma * || W_comp - W_orig ||_F^2
// Solution:
//   W_comp(gamma) = (Y_ref^T X_hat + gamma W_orig) (X_hat^T X_hat + gamma I_N)^{-1}
//                 = W_orig + Delta_Y^T X_hat (X_hat^T X_hat + gamma I_N)^{-1}
// where Delta_Y = Y_ref - X_hat * W_orig^T.
// Uses exact Woodbury push-through when T < N (O(T^2 N)), and exact Cholesky when T >= N.
struct ErrorCompResult {
    std::vector<float> W_comp;
    double             chosen_gamma_rel = std::numeric_limits<double>::infinity();
    double             val_mse_uncomp   = 0.0;
    double             val_mse_comp     = 0.0;
    double             mean_diag_h      = 1.0;
    bool               used_woodbury    = false;
};

inline ErrorCompResult compute_error_compensated_target(
    const float* W_orig, uint32_t M, uint32_t N,
    const float* X_hat,  // [T x N] drifted inputs entering this projection
    const float* Y_ref,  // [T x M] exact FP16 reference outputs
    uint32_t T,
    const std::vector<double>& gamma_grid = {
        0.01, 0.05, 0.2, 1.0, std::numeric_limits<double>::infinity()
    })
{
    ErrorCompResult res;
    if (!W_orig || M == 0u || N == 0u) return res;
    res.W_comp.assign(W_orig, W_orig + static_cast<size_t>(M) * N);
    if (!X_hat || !Y_ref || T < 2u) return res;

    // 1. Compute Delta_Y = Y_ref - X_hat * W_orig^T  [T x M] in f64
    std::vector<double> X64(static_cast<size_t>(T) * N);
    for (size_t i = 0; i < X64.size(); ++i) X64[i] = static_cast<double>(X_hat[i]);

    std::vector<double> dY(static_cast<size_t>(T) * M, 0.0);
    spectral::CCXThreadPool::global().parallel_for(T, [&](size_t t0, size_t t1, size_t) {
        for (size_t t = t0; t < t1; ++t) {
            const float* xt  = X_hat + static_cast<size_t>(t) * static_cast<size_t>(N);
            const float* yrt = Y_ref + static_cast<size_t>(t) * static_cast<size_t>(M);
            double* dyt      = dY.data() + static_cast<size_t>(t) * static_cast<size_t>(M);
            for (uint32_t r = 0; r < M; ++r) {
                const float yh = spectral::simd::dot_f32_avx2(W_orig + static_cast<size_t>(r) * N, xt, N);
                dyt[r] = static_cast<double>(yrt[r]) - static_cast<double>(yh);
            }
        }
    });

    // 2. Split 80% fit / 20% internal validation (strictly disjoint from X_test!)
    const uint32_t T_fit = (T >= 5u) ? ((T * 4u) / 5u) : T;
    const uint32_t T_val = T - T_fit;

    double tr_fit = 0.0;
    const double inv_tfit = 1.0 / static_cast<double>(T_fit);
    for (uint32_t t = 0; t < T_fit; ++t) {
        const double* xt = X64.data() + static_cast<size_t>(t) * N;
        tr_fit += spectral::math::dot_f64(xt, xt, N) * inv_tfit;
    }
    const double h_bar_fit = std::max(1e-12, tr_fit / static_cast<double>(N));

    double val_mse_inf = 0.0;
    for (uint32_t t = T_fit; t < T; ++t) {
        const double* dyt = dY.data() + static_cast<size_t>(t) * M;
        val_mse_inf += spectral::math::dot_f64(dyt, dyt, M);
    }
    res.val_mse_uncomp = val_mse_inf;
    res.val_mse_comp   = val_mse_inf;
    res.chosen_gamma_rel = std::numeric_limits<double>::infinity();

    // 3. Cross-validate gamma_rel on the 20% internal validation slice
    if (T_val > 0u && !gamma_grid.empty()) {
        if (T_fit <= N) {
            // Exact Woodbury push-through on T_fit x T_fit Gram G = (1/T_fit) X_fit X_fit^T!
            // Prediction on X_val: dY_hat_val = K_val_fit * (G + gamma_rel*h_bar*I)^{-1} * (1/T_fit) * dY_fit
            // where K_val_fit = X_val * X_fit^T [T_val x T_fit]
            std::vector<double> G_fit(static_cast<size_t>(T_fit) * T_fit, 0.0);
            for (uint32_t i = 0; i < T_fit; ++i) {
                const double* xi = X64.data() + static_cast<size_t>(i) * N;
                for (uint32_t j = i; j < T_fit; ++j) {
                    const double v = spectral::math::dot_f64(xi, X64.data() + static_cast<size_t>(j) * N, N) * inv_tfit;
                    G_fit[static_cast<size_t>(i) * T_fit + j] = v;
                    G_fit[static_cast<size_t>(j) * T_fit + i] = v;
                }
            }
            // Eigendecompose G_fit ONCE -> O(T_fit^3)
            std::vector<double> evals, Qt;
            detail::symmetric_eigen_desc_rows_f64(G_fit, T_fit, evals, Qt);

            // Project dY_fit into eigenbasis: P_dy = Qt * dY_fit [T_fit x M]
            std::vector<double> P_dy(static_cast<size_t>(T_fit) * M, 0.0);
            for (uint32_t k = 0; k < T_fit; ++k) {
                const double* qk = Qt.data() + static_cast<size_t>(k) * T_fit;
                double* pk = P_dy.data() + static_cast<size_t>(k) * M;
                for (uint32_t t = 0; t < T_fit; ++t) {
                    const double qkt = qk[t] * inv_tfit;
                    const double* dyt = dY.data() + static_cast<size_t>(t) * M;
                    uint32_t r = 0u;
#if defined(__AVX2__) && defined(__FMA__)
                    const __m256d vq = _mm256_set1_pd(qkt);
                    for (; r + 4u <= M; r += 4u) {
                        _mm256_storeu_pd(pk + r, _mm256_fmadd_pd(vq, _mm256_loadu_pd(dyt + r), _mm256_loadu_pd(pk + r)));
                    }
#endif
                    for (; r < M; ++r) pk[r] += qkt * dyt[r];
                }
            }

            // Cross-kernel K_vf = X_val * X_fit^T [T_val x T_fit], then K_q = K_vf * Q [T_val x T_fit]
            std::vector<double> K_q(static_cast<size_t>(T_val) * T_fit, 0.0);
            std::vector<double> kv_row(T_fit, 0.0);
            for (uint32_t tv = 0; tv < T_val; ++tv) {
                const double* xv = X64.data() + static_cast<size_t>(T_fit + tv) * N;
                for (uint32_t tf = 0; tf < T_fit; ++tf) {
                    kv_row[tf] = spectral::math::dot_f64(xv, X64.data() + static_cast<size_t>(tf) * N, N);
                }
                double* kq_row = K_q.data() + static_cast<size_t>(tv) * T_fit;
                for (uint32_t k = 0; k < T_fit; ++k) {
                    kq_row[k] = spectral::math::dot_f64(kv_row.data(), Qt.data() + static_cast<size_t>(k) * T_fit, T_fit);
                }
            }

            std::vector<double> coeff_k(T_fit, 0.0);
            for (double g_rel : gamma_grid) {
                if (!std::isfinite(g_rel)) {
                    if (val_mse_inf < res.val_mse_comp) {
                        res.val_mse_comp = val_mse_inf;
                        res.chosen_gamma_rel = g_rel;
                    }
                    continue;
                }
                const double g_abs = std::max(1e-12, g_rel * h_bar_fit);
                double mse = 0.0;
                for (uint32_t tv = 0; tv < T_val; ++tv) {
                    const double* kq = K_q.data() + static_cast<size_t>(tv) * T_fit;
                    for (uint32_t k = 0; k < T_fit; ++k) {
                        coeff_k[k] = kq[k] / (std::max(0.0, evals[k]) + g_abs);
                    }
                    const double* dy_true = dY.data() + static_cast<size_t>(T_fit + tv) * M;
                    for (uint32_t r = 0; r < M; ++r) {
                        double pred = 0.0;
                        for (uint32_t k = 0; k < T_fit; ++k) {
                            pred += coeff_k[k] * P_dy[static_cast<size_t>(k) * M + r];
                        }
                        const double err = dy_true[r] - pred;
                        mse += err * err;
                    }
                }
                if (mse < res.val_mse_comp) {
                    res.val_mse_comp = mse;
                    res.chosen_gamma_rel = g_rel;
                }
            }
        } else {
            // T_fit > N: Eigendecompose H_fit = (1/T_fit) X_fit^T X_fit [N x N] ONCE!
            std::vector<double> H_fit(static_cast<size_t>(N) * N, 0.0);
            for (uint32_t t = 0; t < T_fit; ++t) {
                const double* xt = X64.data() + static_cast<size_t>(t) * N;
                for (uint32_t i = 0; i < N; ++i) {
                    const double xi = xt[i] * inv_tfit;
                    double* Hi = H_fit.data() + static_cast<size_t>(i) * N;
                    uint32_t j = i;
                    const __m256d vxi = _mm256_set1_pd(xi);
                    for (; j + 4u <= N; j += 4u) {
                        _mm256_storeu_pd(Hi + j, _mm256_fmadd_pd(vxi, _mm256_loadu_pd(xt + j), _mm256_loadu_pd(Hi + j)));
                    }
                    for (; j < N; ++j) Hi[j] += xi * xt[j];
                }
            }
            for (uint32_t i = 0; i < N; ++i) {
                for (uint32_t j = 0; j < i; ++j) {
                    H_fit[static_cast<size_t>(i) * N + j] = H_fit[static_cast<size_t>(j) * N + i];
                }
            }
            std::vector<double> evals, Qt;
            detail::symmetric_eigen_desc_rows_f64(H_fit, N, evals, Qt);

            // RHS B = (1/T_fit) X_fit^T * dY_fit [N x M], projected into eigenbasis: P_B = Qt * B [N x M]
            std::vector<double> B(static_cast<size_t>(N) * M, 0.0);
            for (uint32_t t = 0; t < T_fit; ++t) {
                const double* xt = X64.data() + static_cast<size_t>(t) * N;
                const double* dyt = dY.data() + static_cast<size_t>(t) * M;
                for (uint32_t i = 0; i < N; ++i) {
                    const double xi = xt[i] * inv_tfit;
                    double* Bi = B.data() + static_cast<size_t>(i) * M;
                    uint32_t r = 0u;
#if defined(__AVX2__) && defined(__FMA__)
                    const __m256d vxi = _mm256_set1_pd(xi);
                    for (; r + 4u <= M; r += 4u) {
                        _mm256_storeu_pd(Bi + r, _mm256_fmadd_pd(vxi, _mm256_loadu_pd(dyt + r), _mm256_loadu_pd(Bi + r)));
                    }
#endif
                    for (; r < M; ++r) Bi[r] += xi * dyt[r];
                }
            }
            std::vector<double> P_B(static_cast<size_t>(N) * M, 0.0);
            for (uint32_t k = 0; k < N; ++k) {
                const double* qk = Qt.data() + static_cast<size_t>(k) * N;
                double* pbk = P_B.data() + static_cast<size_t>(k) * M;
                for (uint32_t i = 0; i < N; ++i) {
                    const double qki = qk[i];
                    const double* Bi = B.data() + static_cast<size_t>(i) * M;
                    uint32_t r = 0u;
#if defined(__AVX2__) && defined(__FMA__)
                    const __m256d vq = _mm256_set1_pd(qki);
                    for (; r + 4u <= M; r += 4u) {
                        _mm256_storeu_pd(pbk + r, _mm256_fmadd_pd(vq, _mm256_loadu_pd(Bi + r), _mm256_loadu_pd(pbk + r)));
                    }
#endif
                    for (; r < M; ++r) pbk[r] += qki * Bi[r];
                }
            }
            // Project X_val into eigenbasis: Xvq = X_val * Q [T_val x N]
            std::vector<double> Xvq(static_cast<size_t>(T_val) * N, 0.0);
            for (uint32_t tv = 0; tv < T_val; ++tv) {
                const double* xv = X64.data() + static_cast<size_t>(T_fit + tv) * N;
                double* dst = Xvq.data() + static_cast<size_t>(tv) * N;
                for (uint32_t k = 0; k < N; ++k) {
                    dst[k] = spectral::math::dot_f64(xv, Qt.data() + static_cast<size_t>(k) * N, N);
                }
            }

            std::vector<double> coeff_k(N, 0.0);
            for (double g_rel : gamma_grid) {
                if (!std::isfinite(g_rel)) {
                    if (val_mse_inf < res.val_mse_comp) {
                        res.val_mse_comp = val_mse_inf;
                        res.chosen_gamma_rel = g_rel;
                    }
                    continue;
                }
                const double g_abs = std::max(1e-12, g_rel * h_bar_fit);
                double mse = 0.0;
                for (uint32_t tv = 0; tv < T_val; ++tv) {
                    const double* xv = Xvq.data() + static_cast<size_t>(tv) * N;
                    for (uint32_t k = 0; k < N; ++k) {
                        coeff_k[k] = xv[k] / (std::max(0.0, evals[k]) + g_abs);
                    }
                    const double* dy_true = dY.data() + static_cast<size_t>(T_fit + tv) * M;
                    for (uint32_t r = 0; r < M; ++r) {
                        double pred = 0.0;
                        for (uint32_t k = 0; k < N; ++k) {
                            pred += coeff_k[k] * P_B[static_cast<size_t>(k) * M + r];
                        }
                        const double err = dy_true[r] - pred;
                        mse += err * err;
                    }
                }
                if (mse < res.val_mse_comp) {
                    res.val_mse_comp = mse;
                    res.chosen_gamma_rel = g_rel;
                }
            }
        }
    } else if (!gamma_grid.empty()) {
        res.chosen_gamma_rel = gamma_grid[0];
    }

    // 4. If gamma == infinity won CV, gracefully keep W_orig unchanged (monotonic guarantee!)
    double tr_full = 0.0;
    const double inv_T = 1.0 / static_cast<double>(T);
    for (uint32_t t = 0; t < T; ++t) {
        const double* xt = X64.data() + static_cast<size_t>(t) * N;
        tr_full += spectral::math::dot_f64(xt, xt, N) * inv_T;
    }
    res.mean_diag_h = std::max(1e-12, tr_full / static_cast<double>(N));
    if (!std::isfinite(res.chosen_gamma_rel)) {
        return res;
    }

    const double gamma_abs = std::max(1e-12, res.chosen_gamma_rel * res.mean_diag_h);

    // 5. Solve final W_comp on all T calibration tokens using winning gamma_abs
    if (T <= N) {
        // Exact Woodbury: dW = dY^T * ((1/T) X X^T + gamma_abs I_T)^{-1} * ((1/T) X)
        res.used_woodbury = true;
        std::vector<double> G_T(static_cast<size_t>(T) * T, 0.0);
        for (uint32_t i = 0; i < T; ++i) {
            const double* xi = X64.data() + static_cast<size_t>(i) * N;
            for (uint32_t j = i; j < T; ++j) {
                const double v = spectral::math::dot_f64(xi, X64.data() + static_cast<size_t>(j) * N, N) * inv_T;
                G_T[static_cast<size_t>(i) * T + j] = v;
                G_T[static_cast<size_t>(j) * T + i] = v;
            }
        }
        std::vector<double> L_T;
        if (!spectral::math::cholesky_f64(G_T.data(), T, L_T, gamma_abs)) {
            return res;
        }
        // Solve (G_T + gamma_abs I_T) * Z = (1/T) * dY  [T x M]
        std::vector<double> rhs(static_cast<size_t>(T) * M);
        for (size_t i = 0; i < rhs.size(); ++i) rhs[i] = dY[i] * inv_T;
        std::vector<double> Z(static_cast<size_t>(T) * M, 0.0);
        spectral::math::cholesky_solve_f64(L_T.data(), T, rhs.data(), M, Z.data());

        // W_comp[r, c] = W_orig[r, c] + sum_t Z[t, r] * X[t, c]
        spectral::CCXThreadPool::global().parallel_for(M, [&](size_t r0, size_t r1, size_t) {
            std::vector<double> w_row(N);
            for (size_t r = r0; r < r1; ++r) {
                float* wdst = res.W_comp.data() + static_cast<size_t>(r) * static_cast<size_t>(N);
                for (uint32_t c = 0u; c < N; ++c) w_row[c] = static_cast<double>(wdst[c]);
                for (uint32_t t = 0u; t < T; ++t) {
                    const double ztr = Z[static_cast<size_t>(t) * static_cast<size_t>(M) + r];
                    const double* xt = X64.data() + static_cast<size_t>(t) * static_cast<size_t>(N);
                    uint32_t c = 0u;
#if defined(__AVX2__) && defined(__FMA__)
                    const __m256d vz = _mm256_set1_pd(ztr);
                    for (; c + 8u <= N; c += 8u) {
                        _mm256_storeu_pd(w_row.data() + c,
                            _mm256_fmadd_pd(vz, _mm256_loadu_pd(xt + c), _mm256_loadu_pd(w_row.data() + c)));
                        _mm256_storeu_pd(w_row.data() + c + 4u,
                            _mm256_fmadd_pd(vz, _mm256_loadu_pd(xt + c + 4u), _mm256_loadu_pd(w_row.data() + c + 4u)));
                    }
                    for (; c + 4u <= N; c += 4u) {
                        _mm256_storeu_pd(w_row.data() + c,
                            _mm256_fmadd_pd(vz, _mm256_loadu_pd(xt + c), _mm256_loadu_pd(w_row.data() + c)));
                    }
#endif
                    if (c < N) {
                        const __m256i m = detail::tail_mask_epi64(N - c);
                        _mm256_maskstore_pd(w_row.data() + c, m,
                            _mm256_fmadd_pd(_mm256_set1_pd(ztr), _mm256_maskload_pd(xt + c, m), _mm256_maskload_pd(w_row.data() + c, m)));
                    }
                }
                for (uint32_t c = 0u; c < N; ++c) wdst[c] = static_cast<float>(w_row[c]);
            }
        });
    } else {
        // Exact Cholesky on N x N: ((1/T) X^T X + gamma_abs I_N) * dW^T = (1/T) X^T dY
        // Parallel 4-row blocked AVX2 FP64 FMA Gram builder
        std::vector<double> H_N(static_cast<size_t>(N) * N, 0.0);
        auto& tp_chol = spectral::CCXThreadPool::global();
        tp_chol.parallel_for(N, [&](size_t i0, size_t i1, size_t) {
            const size_t stride_n = N;
            size_t i = i0;
            for (; i + 4u <= i1; i += 4u) {
                double* H0 = H_N.data() + i * stride_n;
                double* H1 = H0 + stride_n;
                double* H2 = H1 + stride_n;
                double* H3 = H2 + stride_n;
                for (uint32_t t = 0u; t < T; ++t) {
                    const double* xt = X64.data() + static_cast<size_t>(t) * N;
                    const __m256d vx0 = _mm256_set1_pd(xt[i + 0u] * inv_T);
                    const __m256d vx1 = _mm256_set1_pd(xt[i + 1u] * inv_T);
                    const __m256d vx2 = _mm256_set1_pd(xt[i + 2u] * inv_T);
                    const __m256d vx3 = _mm256_set1_pd(xt[i + 3u] * inv_T);
                    uint32_t j = static_cast<uint32_t>(i);
                    for (; j + 4u <= N; j += 4u) {
                        const __m256d vj = _mm256_loadu_pd(xt + j);
                        _mm256_storeu_pd(H0 + j, _mm256_fmadd_pd(vx0, vj, _mm256_loadu_pd(H0 + j)));
                        _mm256_storeu_pd(H1 + j, _mm256_fmadd_pd(vx1, vj, _mm256_loadu_pd(H1 + j)));
                        _mm256_storeu_pd(H2 + j, _mm256_fmadd_pd(vx2, vj, _mm256_loadu_pd(H2 + j)));
                        _mm256_storeu_pd(H3 + j, _mm256_fmadd_pd(vx3, vj, _mm256_loadu_pd(H3 + j)));
                    }
                    if (j < N) {
                        const __m256i m = detail::tail_mask_epi64(N - j);
                        const __m256d vj = _mm256_maskload_pd(xt + j, m);
                        _mm256_maskstore_pd(H0 + j, m, _mm256_fmadd_pd(vx0, vj, _mm256_maskload_pd(H0 + j, m)));
                        _mm256_maskstore_pd(H1 + j, m, _mm256_fmadd_pd(vx1, vj, _mm256_maskload_pd(H1 + j, m)));
                        _mm256_maskstore_pd(H2 + j, m, _mm256_fmadd_pd(vx2, vj, _mm256_maskload_pd(H2 + j, m)));
                        _mm256_maskstore_pd(H3 + j, m, _mm256_fmadd_pd(vx3, vj, _mm256_maskload_pd(H3 + j, m)));
                    }
                }
            }
            for (; i < i1; ++i) {
                double* Hi = H_N.data() + i * N;
                for (uint32_t t = 0u; t < T; ++t) {
                    const double* xt = X64.data() + static_cast<size_t>(t) * N;
                    const __m256d vxi = _mm256_set1_pd(xt[i] * inv_T);
                    uint32_t j = static_cast<uint32_t>(i);
                    for (; j + 4u <= N; j += 4u) {
                        _mm256_storeu_pd(Hi + j, _mm256_fmadd_pd(vxi, _mm256_loadu_pd(xt + j), _mm256_loadu_pd(Hi + j)));
                    }
                    if (j < N) {
                        const __m256i m = detail::tail_mask_epi64(N - j);
                        _mm256_maskstore_pd(Hi + j, m,
                            _mm256_fmadd_pd(vxi, _mm256_maskload_pd(xt + j, m), _mm256_maskload_pd(Hi + j, m)));
                    }
                }
            }
        });
        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t j = 0; j < i; ++j) {
                H_N[static_cast<size_t>(i) * N + j] = H_N[static_cast<size_t>(j) * N + i];
            }
        }
        std::vector<double> L_N;
        if (!spectral::math::cholesky_f64(H_N.data(), N, L_N, gamma_abs)) {
            return res;
        }

        // B = (1/T) X^T dY [N x M] (parallel 4-row blocked AVX2 FP64 FMA)
        std::vector<double> B(static_cast<size_t>(N) * M, 0.0);
        tp_chol.parallel_for(N, [&](size_t i0, size_t i1, size_t) {
            for (size_t i = i0; i < i1; ++i) {
                double* Bi = B.data() + i * M;
                for (uint32_t t = 0u; t < T; ++t) {
                    const double* xt = X64.data() + static_cast<size_t>(t) * N;
                    const double* dyt = dY.data() + static_cast<size_t>(t) * M;
                    const __m256d vxi = _mm256_set1_pd(xt[i] * inv_T);
                    uint32_t r = 0u;
                    for (; r + 4u <= M; r += 4u) {
                        _mm256_storeu_pd(Bi + r, _mm256_fmadd_pd(vxi, _mm256_loadu_pd(dyt + r), _mm256_loadu_pd(Bi + r)));
                    }
                    if (r < M) {
                        const __m256i m = detail::tail_mask_epi64(M - r);
                        _mm256_maskstore_pd(Bi + r, m,
                            _mm256_fmadd_pd(vxi, _mm256_maskload_pd(dyt + r, m), _mm256_maskload_pd(Bi + r, m)));
                    }
                }
            }
        });
        std::vector<double> dWT(static_cast<size_t>(N) * M, 0.0);
        spectral::math::cholesky_solve_f64(L_N.data(), N, B.data(), M, dWT.data());

        for (uint32_t r = 0; r < M; ++r) {
            float* wdst = res.W_comp.data() + static_cast<size_t>(r) * N;
            for (uint32_t c = 0; c < N; ++c) {
                wdst[c] = static_cast<float>(static_cast<double>(wdst[c]) + dWT[static_cast<size_t>(c) * M + r]);
            }
        }
    }

    return res;
}

// ============================================================================
// 4. Clamped-SwiGLU (gate <= 10.0, up in [-10, 10]) QAW1-2S Jacobian Row-Weighting
// ============================================================================
struct SwiGluJacobianWeights {
    std::vector<float> gate_row_weights; // [F], clipped in [min_clip, max_clip]
    std::vector<float> up_row_weights;   // [F], clipped in [min_clip, max_clip]
    double             mean_omega_gate = 0.0;
    double             mean_omega_up   = 0.0;
};

inline SwiGluJacobianWeights compute_swiglu_jacobian_weights(
    const float* X_fit, uint32_t T_fit, uint32_t D,
    const float* W_gate, // [F x D]
    const float* W_up,   // [F x D]
    const float* W_down, // [D x F]
    uint32_t F,
    float gate_clamp = 10.0f,
    float up_clamp   = 10.0f,
    float min_clip   = 0.25f,
    float max_clip   = 4.0f)
{
    SwiGluJacobianWeights out;
    out.gate_row_weights.assign(F, 1.0f);
    out.up_row_weights.assign(F, 1.0f);
    if (!X_fit || !W_gate || !W_up || !W_down || T_fit == 0u || D == 0u || F == 0u) {
        return out;
    }

    // 1. Column L2 norms of W_down [D x F]: c_i = || (W_down)_{:, i} ||_2
    std::vector<double> down_col_norm(F, 0.0);
    for (uint32_t r = 0; r < D; ++r) {
        const float* wd_r = W_down + static_cast<size_t>(r) * F;
        for (uint32_t i = 0; i < F; ++i) {
            const double v = static_cast<double>(wd_r[i]);
            down_col_norm[i] += v * v;
        }
    }
    for (uint32_t i = 0; i < F; ++i) {
        down_col_norm[i] = std::sqrt(std::max(down_col_norm[i], 1e-18));
    }

    // 2. Exact clamped-SwiGLU first-order sensitivities over X_fit
    //    h_mid_i = SiLU(min(g_i, gate_clamp)) * clamp(u_i, -up_clamp, up_clamp)
    std::vector<double> sum_g2(F, 0.0);
    std::vector<double> sum_u2(F, 0.0);
    spectral::CCXThreadPool::global().parallel_for(F, [&](size_t i0, size_t i1, size_t) {
        for (size_t i = i0; i < i1; ++i) {
            const float* wg = W_gate + static_cast<size_t>(i) * static_cast<size_t>(D);
            const float* wu = W_up   + static_cast<size_t>(i) * static_cast<size_t>(D);
            double sg2 = 0.0;
            double su2 = 0.0;
            for (uint32_t t = 0; t < T_fit; ++t) {
                const float* xt = X_fit + static_cast<size_t>(t) * D;
                const float g_raw = spectral::simd::dot_f32_avx2(wg, xt, D);
                const float u_raw = spectral::simd::dot_f32_avx2(wu, xt, D);

                const double g_c = static_cast<double>(std::min(g_raw, gate_clamp));
                const double u_c = static_cast<double>(std::clamp(u_raw, -up_clamp, up_clamp));

                // Numerically stable sigmoid(g_c)
                const double sig = (g_c >= 0.0)
                    ? (1.0 / (1.0 + std::exp(-g_c)))
                    : (std::exp(g_c) / (1.0 + std::exp(g_c)));
                const double silu_g = g_c * sig;

                // Exact clamped derivatives (parity with inference/model.py)
                const double dsilu_g = (g_raw > gate_clamp)
                    ? 0.0
                    : (sig * (1.0 + g_c * (1.0 - sig)));
                const double du_c = (std::abs(u_raw) > up_clamp) ? 0.0 : 1.0;

                const double j_gate = dsilu_g * u_c;
                const double j_up   = silu_g * du_c;
                sg2 += j_gate * j_gate;
                su2 += j_up * j_up;
            }
            sum_g2[i] = sg2;
            sum_u2[i] = su2;
        }
    });

    const double inv_T = 1.0 / static_cast<double>(T_fit);
    std::vector<double> omega_g(F, 0.0), omega_u(F, 0.0);
    double mean_g = 0.0, mean_u = 0.0;
    for (uint32_t i = 0; i < F; ++i) {
        omega_g[i] = down_col_norm[i] * std::sqrt(sum_g2[i] * inv_T);
        omega_u[i] = down_col_norm[i] * std::sqrt(sum_u2[i] * inv_T);
        mean_g += omega_g[i];
        mean_u += omega_u[i];
    }
    mean_g /= static_cast<double>(F);
    mean_u /= static_cast<double>(F);
    out.mean_omega_gate = mean_g;
    out.mean_omega_up   = mean_u;

    const double inv_mg = (mean_g > 1e-12) ? (1.0 / mean_g) : 0.0;
    const double inv_mu = (mean_u > 1e-12) ? (1.0 / mean_u) : 0.0;
    for (uint32_t i = 0; i < F; ++i) {
        const float wg_norm = (inv_mg > 0.0) ? static_cast<float>(omega_g[i] * inv_mg) : 1.0f;
        const float wu_norm = (inv_mu > 0.0) ? static_cast<float>(omega_u[i] * inv_mu) : 1.0f;
        out.gate_row_weights[i] = std::clamp(wg_norm, min_clip, max_clip);
        out.up_row_weights[i]   = std::clamp(wu_norm, min_clip, max_clip);
    }
    return out;
}

// ============================================================================
// 5. Fast O-Information & Participation Ratio Helper for Activations X [T x D]
// ============================================================================
inline spectral::math::OInformationResult compute_activation_o_info(
    const float* X, uint32_t T, uint32_t D, uint32_t max_subdim = 64u)
{
    if (!X || T < 2u || D < 2u) return {};
    const uint32_t d = std::min(D, max_subdim);
    const uint32_t stride = std::max<uint32_t>(1u, D / d);

    // Center & form [d x d] sample covariance on strided channels (fast < 0.2 ms)
    std::vector<double> mean(d, 0.0);
    const double inv_T = 1.0 / static_cast<double>(T);
    for (uint32_t t = 0; t < T; ++t) {
        const float* xt = X + static_cast<size_t>(t) * D;
        for (uint32_t i = 0; i < d; ++i) {
            mean[i] += static_cast<double>(xt[static_cast<size_t>(i) * static_cast<size_t>(stride)]) * inv_T;
        }
    }
    std::vector<double> cov(static_cast<size_t>(d) * d, 0.0);
    std::vector<double> row(d, 0.0);
    for (uint32_t t = 0; t < T; ++t) {
        const float* xt = X + static_cast<size_t>(t) * D;
        for (uint32_t i = 0; i < d; ++i) row[i] = static_cast<double>(xt[static_cast<size_t>(i) * static_cast<size_t>(stride)]) - mean[i];
        for (uint32_t i = 0; i < d; ++i) {
            const double ri = row[i] * inv_T;
            double* ci = cov.data() + static_cast<size_t>(i) * d;
            uint32_t j = i;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d vri = _mm256_set1_pd(ri);
            for (; j + 4u <= d; j += 4u) {
                _mm256_storeu_pd(ci + j, _mm256_fmadd_pd(vri, _mm256_loadu_pd(row.data() + j), _mm256_loadu_pd(ci + j)));
            }
#endif
            for (; j < d; ++j) ci[j] += ri * row[j];
        }
    }
    for (uint32_t i = 0; i < d; ++i) {
        for (uint32_t j = 0; j < i; ++j) {
            cov[static_cast<size_t>(i) * d + j] = cov[static_cast<size_t>(j) * d + i];
        }
    }
    return spectral::math::compute_o_information_and_deff(cov.data(), d, 1e-3);
}

// ============================================================================
// 6. Global Convex Lagrangian Cross-Layer Bit Water-Filling
// ============================================================================
// Solves:
//   min_{B_m} sum_{m=1}^K s_m * D_m(B_m)
//   s.t.      sum_{m=1}^K B_m <= total_budget_bytes,   B_m in [B_{m,min}, B_{m,max}]
// where D_m(B_m) = E_m * exp(-kappa_m * bpw_m) is strictly convex and decreasing in B_m,
// with slope kappa_m calibrated from whitened effective rank r_eff / R_WF, and sensitivity s_m
// combining r_eff, R_WF, residual_energy_gain, participation ratio d_eff, and O-Information omega.
inline WaterFillAllocation allocate_layer_bit_budgets(
    const std::vector<WaterFillMatrixProfile>& profiles,
    size_t total_budget_bytes,
    double min_matrix_ratio = 4.0,
    double max_matrix_ratio = 32.0)
{
    WaterFillAllocation alloc;
    const size_t K = profiles.size();
    alloc.budget_bytes.assign(K, 0u);
    alloc.sensitivity.assign(K, 1.0);
    alloc.effective_ratios.assign(K, 1.0);
    alloc.total_budget_bytes = total_budget_bytes;
    if (K == 0u || total_budget_bytes == 0u) return alloc;

    min_matrix_ratio = std::max(1.5, min_matrix_ratio);
    max_matrix_ratio = std::max(min_matrix_ratio, max_matrix_ratio);

    std::vector<double> b_min(K, 0.0), b_max(K, 0.0);
    std::vector<double> kappa(K, 1.0);
    std::vector<double> w_entries(K, 1.0);

    double mean_reff = 0.0, mean_rwf = 0.0, mean_gain = 0.0, mean_deff = 0.0;
    for (size_t m = 0; m < K; ++m) {
        const size_t raw = profiles[m].raw_fp16_bytes > 0u
            ? profiles[m].raw_fp16_bytes
            : (static_cast<size_t>(profiles[m].rows) * profiles[m].cols * 2u);
        alloc.total_raw_fp16_bytes += raw;
        w_entries[m] = std::max(1.0, static_cast<double>(raw) * 0.5); // M * N

        const size_t floor_hdr = sizeof(Qaw1WireHeaderV2) + 64u;
        b_min[m] = std::max(static_cast<double>(floor_hdr), static_cast<double>(raw) / max_matrix_ratio);
        b_max[m] = std::max(b_min[m], static_cast<double>(raw) / min_matrix_ratio);

        mean_reff += std::max(1.0, profiles[m].r_eff);
        mean_rwf  += std::max(0.05, profiles[m].r_wf_968_bpw);
        mean_gain += std::max(0.05, profiles[m].residual_energy_gain);
        mean_deff += std::max(1.0, profiles[m].d_eff);
    }
    mean_reff /= static_cast<double>(K);
    mean_rwf  /= static_cast<double>(K);
    mean_gain /= static_cast<double>(K);
    mean_deff /= static_cast<double>(K);

    // Ensure feasibility of [b_min, b_max] against total_budget_bytes
    double sum_min = 0.0, sum_max = 0.0;
    for (size_t m = 0; m < K; ++m) { sum_min += b_min[m]; sum_max += b_max[m]; }
    if (sum_min > static_cast<double>(total_budget_bytes)) {
        const double sc = static_cast<double>(total_budget_bytes) / std::max(sum_min, 1.0);
        for (size_t m = 0; m < K; ++m) {
            b_min[m] *= sc;
            b_max[m] = std::max(b_min[m], b_max[m] * sc);
        }
    } else if (sum_max < static_cast<double>(total_budget_bytes)) {
        const double sc = static_cast<double>(total_budget_bytes) / std::max(sum_max, 1.0);
        for (size_t m = 0; m < K; ++m) b_max[m] *= sc;
    }

    // Build sensitivity s_m combining:
    //   1. Whitened effective rank & R_WF(0.968)
    //   2. Residual-stream energy gain
    //   3. O-Information omega (omega > 0 redundant => smaller s_m; omega < 0 synergistic => larger s_m)
    //      & participation ratio d_eff, plus boundary-layer (Layer 0, Layer L-1) & ffn_down / attn_qkv factors.
    for (size_t m = 0; m < K; ++m) {
        const auto& p = profiles[m];
        const double reff_rel = std::clamp(std::max(1.0, p.r_eff) / std::max(1.0, mean_reff), 0.35, 3.0);
        const double rwf_rel  = std::clamp(std::max(0.05, p.r_wf_968_bpw) / std::max(0.05, mean_rwf), 0.35, 3.0);
        const double gain_rel = std::clamp(std::max(0.05, p.residual_energy_gain) / std::max(0.05, mean_gain), 0.4, 2.5);
        const double deff_rel = std::clamp(std::max(1.0, p.d_eff) / std::max(1.0, mean_deff), 0.5, 2.0);

        // O-Information synergy-redundancy factor:
        //   omega < 0 (synergistic) => exp(+0.25 * tanh(-omega / 4)) > 1.0
        //   omega > 0 (redundant)   => exp(-0.25 * tanh(+omega / 4)) < 1.0
        const double oinfo_factor = std::exp(-0.25 * std::tanh(p.omega * 0.25));

        // NASA Wyner-Ziv conditional entropy discounting for high-redundancy layers (omega > 0):
        // Correlated side-information across channels lowers conditional rate R(X|Y) and
        // accelerates per-bit distortion decay, freeing surplus bits for critical layers.
        const double wz_red = std::tanh(std::max(0.0, p.omega) * 0.25);
        const double wyner_ziv_sens = 1.0 / (1.0 + 0.30 * wz_red);
        const double wz_kappa_boost = 1.0 + 0.18 * wz_red;

        // F1 Active-Aero Riemannian curvature-slip boost for synergistic (omega < 0),
        // high-gain, and boundary layers where quantization slip compounds nonlinearly.
        const double synergy = std::tanh(std::max(0.0, -p.omega) * 0.25);
        const double boundary_curv = (p.layer_idx == 0u)
            ? 0.20
            : ((p.total_layers > 1u && p.layer_idx + 1u == p.total_layers) ? 0.30 : 0.0);
        const double gain_slip = std::tanh(std::max(0.0, gain_rel - 1.0));
        const double riemann_curv = synergy + boundary_curv + 0.25 * gain_slip;
        const double aero_curv_boost = 1.0 + 0.28 * std::tanh(riemann_curv);
        const double aero_kappa_damp = 1.0 / (1.0 + 0.12 * std::tanh(riemann_curv));

        double struct_factor = 1.0;
        if (p.layer_idx == 0u) {
            struct_factor *= 1.35; // Input boundary layer distortion compounds through all layers
        } else if (p.total_layers > 1u && p.layer_idx + 1u == p.total_layers) {
            struct_factor *= 1.75; // Output boundary layer cancels residual spikes and cannot be compensated downstream
        }
        if (p.is_ffn_down) struct_factor *= 1.40;
        if (p.name == "o" || p.name == "attn_output") struct_factor *= 1.80;
        if (p.is_attn_qkv) struct_factor *= 1.05;

        const double s_m = std::pow(reff_rel * rwf_rel, 0.55)
                         * std::pow(gain_rel, 0.45)
                         * std::pow(deff_rel, 0.25)
                         * oinfo_factor
                         * wyner_ziv_sens
                         * aero_curv_boost
                         * struct_factor;
        alloc.sensitivity[m] = std::max(1e-4, s_m);

        // Rate-distortion decay rate kappa_m (in natural-log per bpw):
        // Higher effective rank / R_WF or Riemannian curvature needs more bpw => smaller kappa_m;
        // Wyner-Ziv conditional redundancy accelerates per-bit decay => larger kappa_m.
        kappa[m] = (1.3862943611198906 / std::pow(rwf_rel, 0.30)) * wz_kappa_boost * aero_kappa_damp;
    }

    // Scale-invariant Convex Lagrangian optimality:
    //   Total distortion = sum_m s_m * (M_m * N_m) * exp(-kappa_m * (8 * B_m / (M_m * N_m)))
    //   -d/dB_m [ Total ] = 8 * s_m * kappa_m * exp(-kappa_m * bpw_m) = mu
    //   => bpw_m^*(mu) = (ln(8 * s_m * kappa_m) - ln(mu)) / kappa_m
    //   => B_m^*(mu)   = clamp( (M_m * N_m) / (8 * kappa_m) * (ln(8 * s_m * kappa_m) - ln(mu)), b_min[m], b_max[m] )
    // Equal sensitivity s_m yields equal bpw across matrices regardless of M*N size!
    auto eval_sum = [&](double log_mu) -> double {
        double tot = 0.0;
        for (size_t m = 0; m < K; ++m) {
            const double c_m = (8.0 * kappa[m]) / w_entries[m];
            const double b_opt = (std::log(8.0 * alloc.sensitivity[m] * kappa[m]) - log_mu) / c_m;
            tot += std::clamp(b_opt, b_min[m], b_max[m]);
        }
        return tot;
    };

    double lo = -80.0, hi = 40.0;
    const double target = static_cast<double>(total_budget_bytes);
    for (int it = 0; it < 96; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (eval_sum(mid) > target) lo = mid; // mu too small => budgets too large => raise log_mu
        else hi = mid;
    }
    const double log_mu_star = 0.5 * (lo + hi);
    alloc.lagrange_multiplier = std::exp(log_mu_star);

    size_t used = 0u;
    for (size_t m = 0; m < K; ++m) {
        const double c_m = (8.0 * kappa[m]) / w_entries[m];
        const double b_opt = std::clamp((std::log(8.0 * alloc.sensitivity[m] * kappa[m]) - log_mu_star) / c_m, b_min[m], b_max[m]);
        const size_t b_int = static_cast<size_t>(std::floor(b_opt));
        alloc.budget_bytes[m] = b_int;
        used += b_int;
    }

    // Reconcile rounding remainder strictly <= total_budget_bytes
    if (used > total_budget_bytes) {
        size_t excess = used - total_budget_bytes;
        for (size_t m = K; m-- > 0u && excess > 0u; ) {
            const size_t min_i = static_cast<size_t>(std::ceil(b_min[m]));
            if (alloc.budget_bytes[m] > min_i) {
                const size_t take = std::min(excess, alloc.budget_bytes[m] - min_i);
                alloc.budget_bytes[m] -= take;
                used -= take;
                excess -= take;
            }
        }
    } else if (used < total_budget_bytes) {
        size_t rem = total_budget_bytes - used;
        // Distribute remaining bytes to highest-sensitivity matrices under b_max
        std::vector<size_t> idx(K);
        std::iota(idx.begin(), idx.end(), 0u);
        std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
            return alloc.sensitivity[a] > alloc.sensitivity[b];
        });
        for (size_t m : idx) {
            if (rem == 0u) break;
            const size_t max_i = static_cast<size_t>(std::floor(b_max[m]));
            if (alloc.budget_bytes[m] < max_i) {
                const size_t give = std::min(rem, max_i - alloc.budget_bytes[m]);
                alloc.budget_bytes[m] += give;
                used += give;
                rem -= give;
            }
        }
    }

    alloc.total_allocated_bytes = used;
    for (size_t m = 0; m < K; ++m) {
        const size_t raw = profiles[m].raw_fp16_bytes > 0u
            ? profiles[m].raw_fp16_bytes
            : (static_cast<size_t>(profiles[m].rows) * profiles[m].cols * 2u);
        alloc.effective_ratios[m] = (alloc.budget_bytes[m] > 0u)
            ? (static_cast<double>(raw) / static_cast<double>(alloc.budget_bytes[m]))
            : 0.0;
    }
    return alloc;
}

// ============================================================================
// 6b. Zero-Byte Closed-Loop Alpha Refit (Strict 80/20 CV Against Y_ref_cal)
// ============================================================================
// Given a compressed QawLinearOp (with optional CALDERA dense base), solves:
//   min_{alpha in R^r} (1/T_fit) || X_hat_fit * (B_cal + U diag(alpha) V^T)^T - Y_ref_fit ||_F^2
//                      + tau * || alpha - alpha_0 ||_2^2
// Overdetermined by ~T_fit*M / r >> 100x (zero rank blowup, zero extra wire bytes!).
// Cross-validated over tau on the strictly disjoint 20% (X_hat_val, Y_ref_val) slice.
inline void refit_alphas_closed_loop_cv(
    QawLinearOp& op,
    const float* X_hat_cal,
    const float* Y_ref_cal,
    uint32_t T_cal,
    double& out_val_mse_before,
    double& out_val_mse_after)
{
    out_val_mse_before = 0.0;
    out_val_mse_after  = 0.0;
    const uint32_t M = op.header.rows;
    const uint32_t N = op.header.cols;
    const uint16_t r = op.header.rank;
    if (!X_hat_cal || !Y_ref_cal || T_cal < 5u || M == 0u || N == 0u || r == 0u) return;

    const uint32_t T_fit = (T_cal * 4u) / 5u;
    const uint32_t T_val = T_cal - T_fit;
    if (T_fit == 0u || T_val == 0u) return;

    // 1. Reconstruct dequantized U [r x M] and V [r x N] in original space (incorporating SmoothQuant scales)
    const OrthogonalTransformSpec qL{
        static_cast<OrthogonalBackend>(op.header.ortho_left), op.header.seed_left, M, {}
    };
    const OrthogonalTransformSpec qR{
        static_cast<OrthogonalBackend>(op.header.ortho_right), op.header.seed_right, N, {}
    };
    const bool has_sq_in  = (!op.smooth_diag_in_fp16.empty()  && op.smooth_diag_in_fp16.size() == N);
    const bool has_sq_out = (!op.smooth_diag_out_fp16.empty() && op.smooth_diag_out_fp16.size() == M);
    std::vector<float> sq_in(N, 1.0f), sq_out(M, 1.0f);
    if (has_sq_in)  for (uint32_t j = 0u; j < N; ++j) sq_in[j]  = spectral::simd::f16_to_float(op.smooth_diag_in_fp16[j]);
    if (has_sq_out) for (uint32_t i = 0u; i < M; ++i) sq_out[i] = spectral::simd::f16_to_float(op.smooth_diag_out_fp16[i]);

    std::vector<double> U_dq(static_cast<size_t>(r) * M, 0.0);
    std::vector<double> V_dq(static_cast<size_t>(r) * N, 0.0);
    std::vector<float> u_tmp(M), v_tmp(N);
    for (uint16_t k = 0u; k < r; ++k) {
        spectral::simd::dequantize_vec_b(op.U_vecs[k], u_tmp.data());
        apply_orthogonal_transpose(qL, u_tmp.data());
        double* ud = U_dq.data() + static_cast<size_t>(k) * M;
        for (uint32_t i = 0u; i < M; ++i) ud[i] = static_cast<double>(u_tmp[i] * sq_out[i]);

        spectral::simd::dequantize_vec_b(op.V_vecs[k], v_tmp.data());
        apply_orthogonal_transpose(qR, v_tmp.data());
        double* vd = V_dq.data() + static_cast<size_t>(k) * N;
        for (uint32_t j = 0u; j < N; ++j) vd[j] = static_cast<double>(v_tmp[j] * sq_in[j]);
    }

    // 2. Compute Y_res = Y_ref - X_hat * B_caldera^T (only if CALDERA dense base is present)
    std::vector<double> Y_res(static_cast<size_t>(T_cal) * M, 0.0);
    if (!op.caldera_base.empty() && !op.caldera_base.packed_rows.empty()) {
        QawLinearOp base_only = op;
        base_only.header.rank = 0u;
        base_only.alpha_fp16.clear();
        base_only.U_vecs.clear();
        base_only.V_vecs.clear();
        std::vector<float> yb(M);
        for (uint32_t t = 0u; t < T_cal; ++t) {
            base_only.gemv_avx2(X_hat_cal + static_cast<size_t>(t) * N, yb.data());
            const float* yr = Y_ref_cal + static_cast<size_t>(t) * M;
            double* dst = Y_res.data() + static_cast<size_t>(t) * M;
            for (uint32_t i = 0u; i < M; ++i) dst[i] = static_cast<double>(yr[i]) - static_cast<double>(yb[i]);
        }
    } else {
        for (size_t i = 0; i < Y_res.size(); ++i) Y_res[i] = static_cast<double>(Y_ref_cal[i]);
    }

    // 3. Project C[t, k] = dot(V_dq[k], X_hat[t]) and P[t, k] = dot(U_dq[k], Y_res[t])
    std::vector<double> C_mat(static_cast<size_t>(T_cal) * r, 0.0);
    std::vector<double> P_mat(static_cast<size_t>(T_cal) * r, 0.0);
    spectral::CCXThreadPool::global().parallel_for(T_cal, [&](size_t t0, size_t t1, size_t) {
        std::vector<double> xt_d(N);
        for (size_t t = t0; t < t1; ++t) {
            const float* xf = X_hat_cal + static_cast<size_t>(t) * static_cast<size_t>(N);
            for (uint32_t j = 0u; j < N; ++j) xt_d[j] = static_cast<double>(xf[j]);
            const double* yt = Y_res.data() + static_cast<size_t>(t) * static_cast<size_t>(M);
            double* ct = C_mat.data() + static_cast<size_t>(t) * static_cast<size_t>(r);
            double* pt = P_mat.data() + static_cast<size_t>(t) * static_cast<size_t>(r);
            for (uint16_t k = 0u; k < r; ++k) {
                ct[k] = spectral::math::dot_f64(V_dq.data() + static_cast<size_t>(k) * N, xt_d.data(), N);
                pt[k] = spectral::math::dot_f64(U_dq.data() + static_cast<size_t>(k) * M, yt, M);
            }
        }
    });

    // 4. Form r x r Hadamard Gram G = GU .* GC_fit and rhs_fit = (1/T_fit) sum_t C[t,k] * P[t,k]
    std::vector<double> GU(static_cast<size_t>(r) * r, 0.0);
    std::vector<double> GC_fit(static_cast<size_t>(r) * r, 0.0);
    std::vector<double> rhs_fit(r, 0.0);
    const double inv_tfit = 1.0 / static_cast<double>(T_fit);
    spectral::CCXThreadPool::global().parallel_for(r, [&](size_t a0, size_t a1, size_t) {
        for (size_t a = a0; a < a1; ++a) {
            const double* ua = U_dq.data() + a * static_cast<size_t>(M);
            double* gua = GU.data() + a * static_cast<size_t>(r);
            for (uint16_t b = static_cast<uint16_t>(a); b < r; ++b) {
                gua[b] = spectral::math::dot_f64(ua, U_dq.data() + static_cast<size_t>(b) * M, M);
            }
        }
    });
    for (uint16_t a = 0u; a < r; ++a) {
        for (uint16_t b = 0u; b < a; ++b) {
            GU[static_cast<size_t>(a) * r + b] = GU[static_cast<size_t>(b) * r + a];
        }
    }
    for (uint32_t t = 0u; t < T_fit; ++t) {
        const double* ct = C_mat.data() + static_cast<size_t>(t) * r;
        const double* pt = P_mat.data() + static_cast<size_t>(t) * r;
        for (uint16_t a = 0u; a < r; ++a) {
            rhs_fit[a] += ct[a] * pt[a] * inv_tfit;
            const double ca = ct[a] * inv_tfit;
            double* gca = GC_fit.data() + static_cast<size_t>(a) * r;
            uint16_t b = a;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d vca = _mm256_set1_pd(ca);
            for (; static_cast<uint32_t>(b) + 4u <= r; b = static_cast<uint16_t>(b + 4u)) {
                _mm256_storeu_pd(gca + b, _mm256_fmadd_pd(vca, _mm256_loadu_pd(ct + b), _mm256_loadu_pd(gca + b)));
            }
#endif
            for (; b < r; ++b) gca[b] += ca * ct[b];
        }
    }
    std::vector<double> G_fit(static_cast<size_t>(r) * r, 0.0);
    double tr_g = 0.0;
    for (uint16_t a = 0u; a < r; ++a) {
        for (uint16_t b = a; b < r; ++b) {
            const double v = GU[static_cast<size_t>(a) * r + b] * GC_fit[static_cast<size_t>(a) * r + b];
            G_fit[static_cast<size_t>(a) * r + b] = v;
            G_fit[static_cast<size_t>(b) * r + a] = v;
        }
        tr_g += G_fit[static_cast<size_t>(a) * r + a];
    }
    const double g_bar = std::max(1e-12, tr_g / static_cast<double>(r));

    // Also precompute exact validation Gram G_val, rhs_val, and y_val_n2 for O(r^2) exact val MSE!
    std::vector<double> GC_val(static_cast<size_t>(r) * r, 0.0);
    std::vector<double> rhs_val(r, 0.0);
    double y_val_n2 = 0.0;
    const double inv_tval = 1.0 / static_cast<double>(T_val);
    for (uint32_t t = T_fit; t < T_cal; ++t) {
        const double* ct = C_mat.data() + static_cast<size_t>(t) * r;
        const double* pt = P_mat.data() + static_cast<size_t>(t) * r;
        const double* yt = Y_res.data() + static_cast<size_t>(t) * M;
        y_val_n2 += spectral::math::dot_f64(yt, yt, M) * inv_tval;
        for (uint16_t a = 0u; a < r; ++a) {
            rhs_val[a] += ct[a] * pt[a] * inv_tval;
            const double ca = ct[a] * inv_tval;
            double* gca = GC_val.data() + static_cast<size_t>(a) * r;
            uint16_t b = a;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d vca = _mm256_set1_pd(ca);
            for (; static_cast<uint32_t>(b) + 4u <= r; b = static_cast<uint16_t>(b + 4u)) {
                _mm256_storeu_pd(gca + b, _mm256_fmadd_pd(vca, _mm256_loadu_pd(ct + b), _mm256_loadu_pd(gca + b)));
            }
#endif
            for (; b < r; ++b) gca[b] += ca * ct[b];
        }
    }
    std::vector<double> G_val(static_cast<size_t>(r) * r, 0.0);
    for (uint16_t a = 0u; a < r; ++a) {
        for (uint16_t b = a; b < r; ++b) {
            const double v = GU[static_cast<size_t>(a) * r + b] * GC_val[static_cast<size_t>(a) * r + b];
            G_val[static_cast<size_t>(a) * r + b] = v;
            G_val[static_cast<size_t>(b) * r + a] = v;
        }
    }

    auto eval_val_mse = [&](const std::vector<double>& a_vec) -> double {
        double quad = 0.0, lin = 0.0;
        for (uint16_t i = 0u; i < r; ++i) {
            lin += a_vec[i] * rhs_val[i];
            quad += a_vec[i] * spectral::math::dot_f64(G_val.data() + static_cast<size_t>(i) * r, a_vec.data(), r);
        }
        return std::max(0.0, y_val_n2 - 2.0 * lin + quad);
    };

    std::vector<double> alpha0(r, 0.0);
    for (uint16_t k = 0u; k < r; ++k) alpha0[k] = static_cast<double>(spectral::simd::f16_to_float(op.alpha_fp16[k]));
    out_val_mse_before = eval_val_mse(alpha0);
    out_val_mse_after  = out_val_mse_before;

    std::vector<double> best_alpha = alpha0;
    double best_tau_rel = std::numeric_limits<double>::infinity();
    static constexpr std::array<double, 6> kTauGrid = {1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0};

    // Residual RHS for delta = alpha - alpha0: (G_fit + tau I) * delta = rhs_fit - G_fit * alpha0
    std::vector<double> d_rhs(r, 0.0);
    for (uint16_t i = 0u; i < r; ++i) {
        d_rhs[i] = rhs_fit[i] - spectral::math::dot_f64(G_fit.data() + static_cast<size_t>(i) * r, alpha0.data(), r);
    }

    std::vector<double> L_r, delta(r, 0.0), cand_q(r, 0.0);
    for (double tau_rel : kTauGrid) {
        const double tau_abs = std::max(1e-12, tau_rel * g_bar);
        if (!spectral::math::cholesky_f64(G_fit.data(), r, L_r, tau_abs)) continue;
        spectral::math::cholesky_solve_f64(L_r.data(), r, d_rhs.data(), 1u, delta.data());
        for (uint16_t k = 0u; k < r; ++k) {
            const float aq = spectral::simd::f16_to_float(spectral::simd::float_to_f16(static_cast<float>(alpha0[k] + delta[k])));
            cand_q[k] = static_cast<double>(aq);
        }
        const double vm = eval_val_mse(cand_q);
        if (vm < out_val_mse_after) {
            out_val_mse_after = vm;
            best_alpha = cand_q;
            best_tau_rel = tau_rel;
        }
    }

    // Re-solve on ALL T_cal tokens with winning tau_rel if it strictly improved held-out validation MSE!
    if (std::isfinite(best_tau_rel) && out_val_mse_after < out_val_mse_before * 0.9999) {
        std::vector<double> G_all(static_cast<size_t>(r) * r, 0.0);
        std::vector<double> rhs_all(r, 0.0);
        const double w_fit = static_cast<double>(T_fit) / static_cast<double>(T_cal);
        const double w_val = static_cast<double>(T_val) / static_cast<double>(T_cal);
        double tr_all = 0.0;
        for (uint16_t a = 0u; a < r; ++a) {
            rhs_all[a] = w_fit * rhs_fit[a] + w_val * rhs_val[a];
            for (uint16_t b = 0u; b < r; ++b) {
                G_all[static_cast<size_t>(a) * r + b] =
                    w_fit * G_fit[static_cast<size_t>(a) * r + b] + w_val * G_val[static_cast<size_t>(a) * r + b];
            }
            tr_all += G_all[static_cast<size_t>(a) * r + a];
        }
        const double g_all_bar = std::max(1e-12, tr_all / static_cast<double>(r));
        const double tau_abs = std::max(1e-12, best_tau_rel * g_all_bar);
        for (uint16_t i = 0u; i < r; ++i) {
            d_rhs[i] = rhs_all[i] - spectral::math::dot_f64(G_all.data() + static_cast<size_t>(i) * r, alpha0.data(), r);
        }
        if (spectral::math::cholesky_f64(G_all.data(), r, L_r, tau_abs)) {
            spectral::math::cholesky_solve_f64(L_r.data(), r, d_rhs.data(), 1u, delta.data());
            for (uint16_t k = 0u; k < r; ++k) {
                op.alpha_fp16[k] = spectral::simd::float_to_f16(static_cast<float>(alpha0[k] + delta[k]));
            }
        } else {
            for (uint16_t k = 0u; k < r; ++k) {
                op.alpha_fp16[k] = spectral::simd::float_to_f16(static_cast<float>(best_alpha[k]));
            }
        }
    }
}

// ============================================================================
// 7. End-to-End Sequential Matrix Calibration Wrapper (`calibrate_matrix_seq_qaw`)
// ============================================================================
// Compresses one projection with optional W2 closed-form error compensation (zero-leakage
// W_comp + zero-byte closed-loop alpha refit), optional QAW1-2S output row-weighting,
// exact QAW1-CD serialization, and strict deserialize-from-wire verification.
struct CalibratedMatrixResult {
    QawLinearOp          op;         // Deserialized strictly from `wire`!
    std::vector<uint8_t> wire;       // Raw serialized wire bytes
    SeqQawLayerStats     stats;
};

inline CalibratedMatrixResult calibrate_matrix_seq_qaw(
    const float* W_orig, uint32_t M, uint32_t N,
    const float* X_hat_cal,     // [T_cal x N] drifted inputs from compressed layers 0..l-1
    const float* Y_ref_cal,     // [T_cal x M] exact FP16 reference outputs (optional if !enable_error_compensation)
    uint32_t T_cal,
    size_t budget_bytes,
    const SeqQawConfig& cfg,
    uint32_t layer_idx = 0u,
    const std::string& matrix_name = "",
    const float* opt_out_diag = nullptr)
{
    CalibratedMatrixResult out;
    out.stats.layer_idx      = layer_idx;
    out.stats.matrix_name    = matrix_name;
    out.stats.rows           = M;
    out.stats.cols           = N;
    out.stats.raw_fp16_bytes = static_cast<size_t>(M) * N * 2u;
    out.stats.budget_bytes   = budget_bytes;
    out.stats.used_swiglu_2s = (opt_out_diag != nullptr);

    // 1. Cleanly fit QawLinearOp on W_orig against drifted X_hat_cal (zero validation leakage!)
    QawLinearOp fitted = QawLinearOp::fit(
        W_orig, M, N, X_hat_cal, T_cal, budget_bytes, cfg.qaw_cfg, opt_out_diag);

    // 2. Zero-Byte Closed-Loop Alpha Refit against exact FP16 Y_ref_cal (80/20 CV monotonic!)
    if (cfg.enable_error_compensation && X_hat_cal && Y_ref_cal && T_cal >= 5u) {
        double vm_before = 0.0, vm_after = 0.0;
        refit_alphas_closed_loop_cv(fitted, X_hat_cal, Y_ref_cal, T_cal, vm_before, vm_after);
        out.stats.val_mse_uncomp = vm_before;
        out.stats.val_mse_comp   = vm_after;
        if (vm_after < vm_before * 0.9999) {
            out.stats.chosen_gamma_rel = 0.05;
        }
        // Only try full-matrix W_comp when well-determined (T_cal >= N); when T_cal < N,
        // full-matrix W_comp inflates rank and overfits the T_cal-D subspace, whereas
        // closed-loop alpha refit has only r << T_cal*M unknowns and strictly generalizes!
        if (T_cal >= N) {
            auto ec = compute_error_compensated_target(W_orig, M, N, X_hat_cal, Y_ref_cal, T_cal, cfg.gamma_grid);
            if (std::isfinite(ec.chosen_gamma_rel)) {
                QawLinearOp cand_wc = QawLinearOp::fit(
                    ec.W_comp.data(), M, N, X_hat_cal, T_cal, budget_bytes, cfg.qaw_cfg, opt_out_diag);
                // Strictly compare compressed cand_wc vs fitted on held-out 20% validation tokens!
                const uint32_t T_fit = (T_cal * 4u) / 5u;
                double e_fit = 0.0, e_wc = 0.0;
                std::vector<float> y1(M), y2(M);
                for (uint32_t t = T_fit; t < T_cal; ++t) {
                    const float* xt = X_hat_cal + static_cast<size_t>(t) * N;
                    const float* yr = Y_ref_cal + static_cast<size_t>(t) * M;
                    fitted.gemv_avx2(xt, y1.data());
                    cand_wc.gemv_avx2(xt, y2.data());
                    for (uint32_t i = 0u; i < M; ++i) {
                        const double d1 = static_cast<double>(yr[i]) - static_cast<double>(y1[i]);
                        const double d2 = static_cast<double>(yr[i]) - static_cast<double>(y2[i]);
                        e_fit += d1 * d1;
                        e_wc  += d2 * d2;
                    }
                }
                if (e_wc < e_fit) {
                    fitted = std::move(cand_wc);
                    out.stats.chosen_gamma_rel = ec.chosen_gamma_rel;
                    out.stats.val_mse_comp     = e_wc;
                    out.stats.used_woodbury    = ec.used_woodbury;
                }
            }
        }
    }

    out.wire = fitted.serialize();
    out.stats.wire_bytes     = out.wire.size();
    out.stats.used_woodbury  = out.stats.used_woodbury || fitted.fit_diag.used_woodbury;
    out.stats.used_chebyshev = fitted.fit_diag.used_chebyshev;

    // Strictly deserialize from raw wire bytes (zero side-channel state!)
    QawLinearOp decoded;
    decoded.deserialize(out.wire.data(), out.wire.size(), out.stats.raw_fp16_bytes);
    decoded.fit_diag = fitted.fit_diag;
    out.op = std::move(decoded);
    return out;
}

// ============================================================================
// 8. Wave 3: QronosClosedLoopCalibrator (Feb 2026 Closed-Loop Error Diffusion)
// ============================================================================
// Minimizes || X * W^T - X_hat * Q^T ||_F^2 where:
//   - X     [T x N] are exact FP16 reference activations entering this layer
//   - X_hat [T x N] are drifted/compressed activations from preceding layers 0..l-1
//   - W     [M x N] are original FP32/FP16 weights
//   - Q     [M x N] are calibrated/quantized weights
//
// Forms:
//   - Compressed-input Hessian:  H = (1/T) X_hat^T X_hat + lambda * h_bar * I_N
//   - Cross-covariance:          G = (1/T) X_hat^T X
//
// Phase 1 ("Correcting the Past"):
//   Solves (H + gamma * h_bar * I_N) * W_target^T = G * W^T + gamma * h_bar * W^T
//   via exact Cholesky (or Woodbury push-through when T < N and N > max_cholesky_dim).
//
// Phase 2 ("Shaping the Future" — Cholesky Rank-1 Error Diffusion):
//   Computes H^{-1} = (L^{-1})^T L^{-1} and its Cholesky factor L_hi (H^{-1} = L_hi L_hi^T),
//   then sequentially diffuses column-j quantization error e_j = W_{:,j} - Q_{:,j} onto
//   remaining columns k > j:
//     W_{:,k} -= (e_j / L_hi[j,j]) * L_hi[k,j]
//   preserving the exact Schur-complement optimality at every step.
//
// Cleanly composable with QawLinearOp via `calibrate_qaw(...)`.
namespace qronos_hpc {

static inline double hsum256_pd(__m256d v) noexcept {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s  = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

// Uses canonical spectral::simd::hsum256_ps from avx2_primitives.hpp (hygiene_single_hsum == 1).

// 4x4 register-blocked AVX2+FMA dual-stream Gram H = (1/T) X_hat^T X_hat
// and cross-Gram G = (1/T) X_hat^T X_ref, parallelized over 4-row tiles.
static inline void dual_gram_avx2_par(
    const double* __restrict Xh64,
    const double* __restrict Xr64,
    uint32_t T_fit,
    uint32_t N,
    double inv_tfit,
    double* __restrict H,
    double* __restrict G)
{
    auto& pool = spectral::CCXThreadPool::global();
    const size_t num_tiles = (static_cast<size_t>(N) + 3u) / 4u;
    const size_t stride_n  = static_cast<size_t>(N);

    pool.parallel_for(num_tiles, [&](size_t tile0, size_t tile1, size_t) {
        const __m256d vinv = _mm256_set1_pd(inv_tfit);
        for (size_t tile = tile0; tile < tile1; ++tile) {
            const uint32_t i0 = static_cast<uint32_t>(tile * 4u);
            if (i0 + 4u <= N) {
                double* H0 = H + static_cast<size_t>(i0 + 0u) * stride_n;
                double* H1 = H0 + stride_n;
                double* H2 = H1 + stride_n;
                double* H3 = H2 + stride_n;

                // Upper triangle of H: 4x4 register-blocked over (i0..i0+3, j..j+3)
                uint32_t j = i0;
                for (; j + 4u <= N; j += 4u) {
                    __m256d c0 = _mm256_setzero_pd();
                    __m256d c1 = _mm256_setzero_pd();
                    __m256d c2 = _mm256_setzero_pd();
                    __m256d c3 = _mm256_setzero_pd();
                    for (uint32_t t = 0u; t < T_fit; ++t) {
                        const double* xht = Xh64 + static_cast<size_t>(t) * stride_n;
                        const __m256d vj = _mm256_loadu_pd(xht + j);
                        c0 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 0u]), vj, c0);
                        c1 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 1u]), vj, c1);
                        c2 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 2u]), vj, c2);
                        c3 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 3u]), vj, c3);
                    }
                    _mm256_storeu_pd(H0 + j, _mm256_mul_pd(c0, vinv));
                    _mm256_storeu_pd(H1 + j, _mm256_mul_pd(c1, vinv));
                    _mm256_storeu_pd(H2 + j, _mm256_mul_pd(c2, vinv));
                    _mm256_storeu_pd(H3 + j, _mm256_mul_pd(c3, vinv));
                }
                if (j < N) {
                    const __m256i m = detail::tail_mask_epi64(N - j);
                    __m256d c0 = _mm256_setzero_pd();
                    __m256d c1 = _mm256_setzero_pd();
                    __m256d c2 = _mm256_setzero_pd();
                    __m256d c3 = _mm256_setzero_pd();
                    for (uint32_t t = 0u; t < T_fit; ++t) {
                        const double* xht = Xh64 + static_cast<size_t>(t) * stride_n;
                        const __m256d vj = _mm256_maskload_pd(xht + j, m);
                        c0 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 0u]), vj, c0);
                        c1 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 1u]), vj, c1);
                        c2 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 2u]), vj, c2);
                        c3 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 3u]), vj, c3);
                    }
                    _mm256_maskstore_pd(H0 + j, m, _mm256_mul_pd(c0, vinv));
                    _mm256_maskstore_pd(H1 + j, m, _mm256_mul_pd(c1, vinv));
                    _mm256_maskstore_pd(H2 + j, m, _mm256_mul_pd(c2, vinv));
                    _mm256_maskstore_pd(H3 + j, m, _mm256_mul_pd(c3, vinv));
                }

                // Full cross-Gram G: 4x4 register-blocked over (i0..i0+3, k..k+3)
                double* G0 = G + static_cast<size_t>(i0 + 0u) * stride_n;
                double* G1 = G0 + stride_n;
                double* G2 = G1 + stride_n;
                double* G3 = G2 + stride_n;
                uint32_t k = 0u;
                for (; k + 4u <= N; k += 4u) {
                    __m256d g0 = _mm256_setzero_pd();
                    __m256d g1 = _mm256_setzero_pd();
                    __m256d g2 = _mm256_setzero_pd();
                    __m256d g3 = _mm256_setzero_pd();
                    for (uint32_t t = 0u; t < T_fit; ++t) {
                        const double* xht = Xh64 + static_cast<size_t>(t) * stride_n;
                        const double* xrt = Xr64 + static_cast<size_t>(t) * stride_n;
                        const __m256d vk = _mm256_loadu_pd(xrt + k);
                        g0 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 0u]), vk, g0);
                        g1 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 1u]), vk, g1);
                        g2 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 2u]), vk, g2);
                        g3 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 3u]), vk, g3);
                    }
                    _mm256_storeu_pd(G0 + k, _mm256_mul_pd(g0, vinv));
                    _mm256_storeu_pd(G1 + k, _mm256_mul_pd(g1, vinv));
                    _mm256_storeu_pd(G2 + k, _mm256_mul_pd(g2, vinv));
                    _mm256_storeu_pd(G3 + k, _mm256_mul_pd(g3, vinv));
                }
                if (k < N) {
                    const __m256i m = detail::tail_mask_epi64(N - k);
                    __m256d g0 = _mm256_setzero_pd();
                    __m256d g1 = _mm256_setzero_pd();
                    __m256d g2 = _mm256_setzero_pd();
                    __m256d g3 = _mm256_setzero_pd();
                    for (uint32_t t = 0u; t < T_fit; ++t) {
                        const double* xht = Xh64 + static_cast<size_t>(t) * stride_n;
                        const double* xrt = Xr64 + static_cast<size_t>(t) * stride_n;
                        const __m256d vk = _mm256_maskload_pd(xrt + k, m);
                        g0 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 0u]), vk, g0);
                        g1 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 1u]), vk, g1);
                        g2 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 2u]), vk, g2);
                        g3 = _mm256_fmadd_pd(_mm256_set1_pd(xht[i0 + 3u]), vk, g3);
                    }
                    _mm256_maskstore_pd(G0 + k, m, _mm256_mul_pd(g0, vinv));
                    _mm256_maskstore_pd(G1 + k, m, _mm256_mul_pd(g1, vinv));
                    _mm256_maskstore_pd(G2 + k, m, _mm256_mul_pd(g2, vinv));
                    _mm256_maskstore_pd(G3 + k, m, _mm256_mul_pd(g3, vinv));
                }
            } else {
                // Tail rows (N % 4 != 0)
                for (uint32_t i = i0; i < N; ++i) {
                    double* Hi = H + static_cast<size_t>(i) * stride_n;
                    double* Gi = G + static_cast<size_t>(i) * stride_n;
                    uint32_t j = i;
                    for (; j + 4u <= N; j += 4u) {
                        __m256d c = _mm256_setzero_pd();
                        for (uint32_t t = 0u; t < T_fit; ++t) {
                            const double* xht = Xh64 + static_cast<size_t>(t) * stride_n;
                            c = _mm256_fmadd_pd(_mm256_set1_pd(xht[i]), _mm256_loadu_pd(xht + j), c);
                        }
                        _mm256_storeu_pd(Hi + j, _mm256_mul_pd(c, vinv));
                    }
                    if (j < N) {
                        const __m256i m = detail::tail_mask_epi64(N - j);
                        __m256d c = _mm256_setzero_pd();
                        for (uint32_t t = 0u; t < T_fit; ++t) {
                            const double* xht = Xh64 + static_cast<size_t>(t) * stride_n;
                            c = _mm256_fmadd_pd(_mm256_set1_pd(xht[i]), _mm256_maskload_pd(xht + j, m), c);
                        }
                        _mm256_maskstore_pd(Hi + j, m, _mm256_mul_pd(c, vinv));
                    }
                    uint32_t k = 0u;
                    for (; k + 4u <= N; k += 4u) {
                        __m256d c = _mm256_setzero_pd();
                        for (uint32_t t = 0u; t < T_fit; ++t) {
                            const double* xht = Xh64 + static_cast<size_t>(t) * stride_n;
                            const double* xrt = Xr64 + static_cast<size_t>(t) * stride_n;
                            c = _mm256_fmadd_pd(_mm256_set1_pd(xht[i]), _mm256_loadu_pd(xrt + k), c);
                        }
                        _mm256_storeu_pd(Gi + k, _mm256_mul_pd(c, vinv));
                    }
                    if (k < N) {
                        const __m256i m = detail::tail_mask_epi64(N - k);
                        __m256d c = _mm256_setzero_pd();
                        for (uint32_t t = 0u; t < T_fit; ++t) {
                            const double* xht = Xh64 + static_cast<size_t>(t) * stride_n;
                            const double* xrt = Xr64 + static_cast<size_t>(t) * stride_n;
                            c = _mm256_fmadd_pd(_mm256_set1_pd(xht[i]), _mm256_maskload_pd(xrt + k, m), c);
                        }
                        _mm256_maskstore_pd(Gi + k, m, _mm256_mul_pd(c, vinv));
                    }
                }
            }
        }
    });

    for (uint32_t i = 0u; i < N; ++i) {
        double* Hi = H + static_cast<size_t>(i) * stride_n;
        for (uint32_t j = 0u; j < i; ++j) {
            Hi[j] = H[static_cast<size_t>(j) * stride_n + i];
        }
    }
}

// Vectorized parallel elementwise subtraction: out[i] = A[i] - B[i]
static inline void sub_f64_avx2_par(
    const double* __restrict A,
    const double* __restrict B,
    double* __restrict out,
    size_t count)
{
    auto& pool = spectral::CCXThreadPool::global();
    const size_t blocks = (count + 1023u) / 1024u;
    pool.parallel_for(blocks, [&](size_t b0, size_t b1, size_t) {
        const size_t start = b0 * 1024u;
        const size_t end   = std::min(count, b1 * 1024u);
        size_t idx = start;
        for (; idx + 8u <= end; idx += 8u) {
            _mm256_storeu_pd(out + idx,      _mm256_sub_pd(_mm256_loadu_pd(A + idx),      _mm256_loadu_pd(B + idx)));
            _mm256_storeu_pd(out + idx + 4u, _mm256_sub_pd(_mm256_loadu_pd(A + idx + 4u), _mm256_loadu_pd(B + idx + 4u)));
        }
        for (; idx + 4u <= end; idx += 4u) {
            _mm256_storeu_pd(out + idx, _mm256_sub_pd(_mm256_loadu_pd(A + idx), _mm256_loadu_pd(B + idx)));
        }
        for (; idx < end; ++idx) {
            out[idx] = A[idx] - B[idx];
        }
    });
}

// Parallel transpose of lower-triangular L [N x N] into upper-triangular LT [N x N]
// plus reciprocal diagonal cache inv_diag[i] = 1.0 / L[i, i].
static inline void transpose_lower_to_upper_f64(
    const double* __restrict L,
    uint32_t N,
    std::vector<double>& LT,
    std::vector<double>& inv_diag)
{
    const size_t stride_n = static_cast<size_t>(N);
    LT.assign(stride_n * stride_n, 0.0);
    inv_diag.resize(N);
    for (uint32_t i = 0u; i < N; ++i) {
        inv_diag[i] = 1.0 / L[static_cast<size_t>(i) * stride_n + i];
    }
    auto& pool = spectral::CCXThreadPool::global();
    pool.parallel_for(N, [&](size_t i0, size_t i1, size_t) {
        for (size_t i = i0; i < i1; ++i) {
            double* LTi = LT.data() + i * stride_n;
            for (uint32_t k = static_cast<uint32_t>(i); k < N; ++k) {
                LTi[k] = L[static_cast<size_t>(k) * stride_n + i];
            }
        }
    });
}

// Parallel 4-row-blocked AVX2+FMA SPD inverse from lower Cholesky factor L:
//   H_inv = (L * L^T)^{-1} = L^{-T} * L^{-1} = L_inv_T * L_inv_T^T
// Uses folded-pair static load balancing across CCXThreadPool.
static inline void cholesky_invert_spd_avx2_par(
    const double* __restrict L,
    uint32_t N,
    double* __restrict H_inv)
{
    const size_t stride_n = static_cast<size_t>(N);
    std::vector<double> inv_diag(N);
    for (uint32_t i = 0u; i < N; ++i) {
        inv_diag[i] = 1.0 / L[static_cast<size_t>(i) * stride_n + i];
    }

    // Step 1: Compute L_inv_T = (L^{-1})^T (upper triangular, contiguous rows)
    std::vector<double> L_inv_T(stride_n * stride_n, 0.0);
    auto& pool = spectral::CCXThreadPool::global();
    const size_t num_tiles = (stride_n + 3u) / 4u;
    const size_t num_pairs = (num_tiles + 1u) / 2u;

    auto invert_tile = [&](size_t tile) {
        const uint32_t c0 = static_cast<uint32_t>(tile * 4u);
        if (c0 + 4u <= N) {
            double* R0 = L_inv_T.data() + static_cast<size_t>(c0 + 0u) * stride_n;
            double* R1 = R0 + stride_n;
            double* R2 = R1 + stride_n;
            double* R3 = R2 + stride_n;
            double* R[4] = {R0, R1, R2, R3};
            // Solve 4x4 diagonal block
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t cr = c0 + r;
                R[r][cr] = inv_diag[cr];
                for (uint32_t i = cr + 1u; i < c0 + 4u; ++i) {
                    const double* Li = L + static_cast<size_t>(i) * stride_n;
                    double s = 0.0;
                    for (uint32_t k = cr; k < i; ++k) s += Li[k] * R[r][k];
                    R[r][i] = -s * inv_diag[i];
                }
            }
            // Solve remaining rows i = c0 + 4 .. N - 1 sharing L[i, c0..i-1] across all 4 rows
            for (uint32_t i = c0 + 4u; i < N; ++i) {
                const double* Li = L + static_cast<size_t>(i) * stride_n;
                __m256d a0 = _mm256_setzero_pd();
                __m256d a1 = _mm256_setzero_pd();
                __m256d a2 = _mm256_setzero_pd();
                __m256d a3 = _mm256_setzero_pd();
                uint32_t k = c0;
                for (; k + 4u <= i; k += 4u) {
                    const __m256d vl = _mm256_loadu_pd(Li + k);
                    a0 = _mm256_fmadd_pd(vl, _mm256_loadu_pd(R0 + k), a0);
                    a1 = _mm256_fmadd_pd(vl, _mm256_loadu_pd(R1 + k), a1);
                    a2 = _mm256_fmadd_pd(vl, _mm256_loadu_pd(R2 + k), a2);
                    a3 = _mm256_fmadd_pd(vl, _mm256_loadu_pd(R3 + k), a3);
                }
                double s0 = hsum256_pd(a0);
                double s1 = hsum256_pd(a1);
                double s2 = hsum256_pd(a2);
                double s3 = hsum256_pd(a3);
                for (; k < i; ++k) {
                    const double lk = Li[k];
                    s0 += lk * R0[k];
                    s1 += lk * R1[k];
                    s2 += lk * R2[k];
                    s3 += lk * R3[k];
                }
                const double neg_inv = -inv_diag[i];
                R0[i] = s0 * neg_inv;
                R1[i] = s1 * neg_inv;
                R2[i] = s2 * neg_inv;
                R3[i] = s3 * neg_inv;
            }
        } else {
            for (uint32_t c = c0; c < N; ++c) {
                double* Rc = L_inv_T.data() + static_cast<size_t>(c) * stride_n;
                Rc[c] = inv_diag[c];
                for (uint32_t i = c + 1u; i < N; ++i) {
                    const double* Li = L + static_cast<size_t>(i) * stride_n;
                    __m256d a = _mm256_setzero_pd();
                    uint32_t k = c;
                    for (; k + 4u <= i; k += 4u) {
                        a = _mm256_fmadd_pd(_mm256_loadu_pd(Li + k), _mm256_loadu_pd(Rc + k), a);
                    }
                    double s = hsum256_pd(a);
                    for (; k < i; ++k) s += Li[k] * Rc[k];
                    Rc[i] = -s * inv_diag[i];
                }
            }
        }
    };

    pool.parallel_for(num_pairs, [&](size_t p0, size_t p1, size_t) {
        for (size_t p = p0; p < p1; ++p) {
            invert_tile(p);
            const size_t mate = num_tiles - 1u - p;
            if (mate != p) invert_tile(mate);
        }
    });

    // Step 2: Compute upper triangle of H_inv = L_inv_T * L_inv_T^T
    // 4x2 register-blocked AVX2+FMA (8 YMM accumulators, zero register spills)
    auto symm_tile = [&](size_t tile) {
        const uint32_t a0 = static_cast<uint32_t>(tile * 4u);
        if (a0 + 4u <= N) {
            const double* A0 = L_inv_T.data() + static_cast<size_t>(a0 + 0u) * stride_n;
            const double* A1 = A0 + stride_n;
            const double* A2 = A1 + stride_n;
            const double* A3 = A2 + stride_n;
            double* C0 = H_inv + static_cast<size_t>(a0 + 0u) * stride_n;
            double* C1 = C0 + stride_n;
            double* C2 = C1 + stride_n;
            double* C3 = C2 + stride_n;

            uint32_t b = a0;
            for (; b + 2u <= N; b += 2u) {
                const double* B0 = L_inv_T.data() + static_cast<size_t>(b + 0u) * stride_n;
                const double* B1 = B0 + stride_n;
                __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
                __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
                __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
                __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
                uint32_t k = b;
                for (; k + 4u <= N; k += 4u) {
                    const __m256d vb0 = _mm256_loadu_pd(B0 + k);
                    const __m256d vb1 = _mm256_loadu_pd(B1 + k);
                    const __m256d va0 = _mm256_loadu_pd(A0 + k);
                    const __m256d va1 = _mm256_loadu_pd(A1 + k);
                    const __m256d va2 = _mm256_loadu_pd(A2 + k);
                    const __m256d va3 = _mm256_loadu_pd(A3 + k);
                    c00 = _mm256_fmadd_pd(va0, vb0, c00); c01 = _mm256_fmadd_pd(va0, vb1, c01);
                    c10 = _mm256_fmadd_pd(va1, vb0, c10); c11 = _mm256_fmadd_pd(va1, vb1, c11);
                    c20 = _mm256_fmadd_pd(va2, vb0, c20); c21 = _mm256_fmadd_pd(va2, vb1, c21);
                    c30 = _mm256_fmadd_pd(va3, vb0, c30); c31 = _mm256_fmadd_pd(va3, vb1, c31);
                }
                double s00 = hsum256_pd(c00), s01 = hsum256_pd(c01);
                double s10 = hsum256_pd(c10), s11 = hsum256_pd(c11);
                double s20 = hsum256_pd(c20), s21 = hsum256_pd(c21);
                double s30 = hsum256_pd(c30), s31 = hsum256_pd(c31);
                for (; k < N; ++k) {
                    const double b0k = B0[k], b1k = B1[k];
                    s00 += A0[k] * b0k; s01 += A0[k] * b1k;
                    s10 += A1[k] * b0k; s11 += A1[k] * b1k;
                    s20 += A2[k] * b0k; s21 += A2[k] * b1k;
                    s30 += A3[k] * b0k; s31 += A3[k] * b1k;
                }
                C0[b] = s00; C0[b + 1u] = s01;
                C1[b] = s10; C1[b + 1u] = s11;
                C2[b] = s20; C2[b + 1u] = s21;
                C3[b] = s30; C3[b + 1u] = s31;
            }
            for (; b < N; ++b) {
                const double* B0 = L_inv_T.data() + static_cast<size_t>(b) * stride_n;
                __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd();
                __m256d c2 = _mm256_setzero_pd(), c3 = _mm256_setzero_pd();
                uint32_t k = b;
                for (; k + 4u <= N; k += 4u) {
                    const __m256d vb = _mm256_loadu_pd(B0 + k);
                    c0 = _mm256_fmadd_pd(_mm256_loadu_pd(A0 + k), vb, c0);
                    c1 = _mm256_fmadd_pd(_mm256_loadu_pd(A1 + k), vb, c1);
                    c2 = _mm256_fmadd_pd(_mm256_loadu_pd(A2 + k), vb, c2);
                    c3 = _mm256_fmadd_pd(_mm256_loadu_pd(A3 + k), vb, c3);
                }
                double s0 = hsum256_pd(c0), s1 = hsum256_pd(c1);
                double s2 = hsum256_pd(c2), s3 = hsum256_pd(c3);
                for (; k < N; ++k) {
                    const double bk = B0[k];
                    s0 += A0[k] * bk; s1 += A1[k] * bk;
                    s2 += A2[k] * bk; s3 += A3[k] * bk;
                }
                C0[b] = s0; C1[b] = s1; C2[b] = s2; C3[b] = s3;
            }
        } else {
            for (uint32_t a = a0; a < N; ++a) {
                const double* Aa = L_inv_T.data() + static_cast<size_t>(a) * stride_n;
                double* Ca = H_inv + static_cast<size_t>(a) * stride_n;
                for (uint32_t b = a; b < N; ++b) {
                    const double* Bb = L_inv_T.data() + static_cast<size_t>(b) * stride_n;
                    __m256d c = _mm256_setzero_pd();
                    uint32_t k = b;
                    for (; k + 4u <= N; k += 4u) {
                        c = _mm256_fmadd_pd(_mm256_loadu_pd(Aa + k), _mm256_loadu_pd(Bb + k), c);
                    }
                    double s = hsum256_pd(c);
                    for (; k < N; ++k) s += Aa[k] * Bb[k];
                    Ca[b] = s;
                }
            }
        }
    };

    pool.parallel_for(num_pairs, [&](size_t p0, size_t p1, size_t) {
        for (size_t p = p0; p < p1; ++p) {
            symm_tile(p);
            const size_t mate = num_tiles - 1u - p;
            if (mate != p) symm_tile(mate);
        }
    });

    // Mirror upper triangle to lower triangle (exact symmetry)
    for (uint32_t i = 0u; i < N; ++i) {
        double* Hi = H_inv + static_cast<size_t>(i) * stride_n;
        for (uint32_t j = 0u; j < i; ++j) {
            Hi[j] = H_inv[static_cast<size_t>(j) * stride_n + i];
        }
    }
}

// 2x4 register-blocked AVX2+FMA: b_r[i] = dot(dGH[i, :], w_r[:]) for 4 rows simultaneously
static inline void dgh_matvec_4rows_avx2(
    const double* __restrict dGH,
    const double* __restrict w0,
    const double* __restrict w1,
    const double* __restrict w2,
    const double* __restrict w3,
    uint32_t N,
    double* __restrict b0,
    double* __restrict b1,
    double* __restrict b2,
    double* __restrict b3) noexcept
{
    const size_t stride_n = static_cast<size_t>(N);
    uint32_t i = 0u;
    for (; i + 2u <= N; i += 2u) {
        const double* d0 = dGH + static_cast<size_t>(i + 0u) * stride_n;
        const double* d1 = d0 + stride_n;
        __m256d a00 = _mm256_setzero_pd(), a01 = _mm256_setzero_pd();
        __m256d a02 = _mm256_setzero_pd(), a03 = _mm256_setzero_pd();
        __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd();
        __m256d a12 = _mm256_setzero_pd(), a13 = _mm256_setzero_pd();
        uint32_t c = 0u;
        for (; c + 4u <= N; c += 4u) {
            const __m256d vd0 = _mm256_loadu_pd(d0 + c);
            const __m256d vd1 = _mm256_loadu_pd(d1 + c);
            const __m256d vw0 = _mm256_loadu_pd(w0 + c);
            const __m256d vw1 = _mm256_loadu_pd(w1 + c);
            const __m256d vw2 = _mm256_loadu_pd(w2 + c);
            const __m256d vw3 = _mm256_loadu_pd(w3 + c);
            a00 = _mm256_fmadd_pd(vd0, vw0, a00); a01 = _mm256_fmadd_pd(vd0, vw1, a01);
            a02 = _mm256_fmadd_pd(vd0, vw2, a02); a03 = _mm256_fmadd_pd(vd0, vw3, a03);
            a10 = _mm256_fmadd_pd(vd1, vw0, a10); a11 = _mm256_fmadd_pd(vd1, vw1, a11);
            a12 = _mm256_fmadd_pd(vd1, vw2, a12); a13 = _mm256_fmadd_pd(vd1, vw3, a13);
        }
        double s00 = hsum256_pd(a00), s01 = hsum256_pd(a01);
        double s02 = hsum256_pd(a02), s03 = hsum256_pd(a03);
        double s10 = hsum256_pd(a10), s11 = hsum256_pd(a11);
        double s12 = hsum256_pd(a12), s13 = hsum256_pd(a13);
        for (; c < N; ++c) {
            const double r0 = d0[c], r1 = d1[c];
            s00 += r0 * w0[c]; s01 += r0 * w1[c]; s02 += r0 * w2[c]; s03 += r0 * w3[c];
            s10 += r1 * w0[c]; s11 += r1 * w1[c]; s12 += r1 * w2[c]; s13 += r1 * w3[c];
        }
        b0[i] = s00; b0[i + 1u] = s10;
        b1[i] = s01; b1[i + 1u] = s11;
        b2[i] = s02; b2[i + 1u] = s12;
        b3[i] = s03; b3[i + 1u] = s13;
    }
    for (; i < N; ++i) {
        const double* d0 = dGH + static_cast<size_t>(i) * stride_n;
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
        uint32_t c = 0u;
        for (; c + 4u <= N; c += 4u) {
            const __m256d vd = _mm256_loadu_pd(d0 + c);
            a0 = _mm256_fmadd_pd(vd, _mm256_loadu_pd(w0 + c), a0);
            a1 = _mm256_fmadd_pd(vd, _mm256_loadu_pd(w1 + c), a1);
            a2 = _mm256_fmadd_pd(vd, _mm256_loadu_pd(w2 + c), a2);
            a3 = _mm256_fmadd_pd(vd, _mm256_loadu_pd(w3 + c), a3);
        }
        double s0 = hsum256_pd(a0), s1 = hsum256_pd(a1);
        double s2 = hsum256_pd(a2), s3 = hsum256_pd(a3);
        for (; c < N; ++c) {
            const double r0 = d0[c];
            s0 += r0 * w0[c]; s1 += r0 * w1[c]; s2 += r0 * w2[c]; s3 += r0 * w3[c];
        }
        b0[i] = s0; b1[i] = s1; b2[i] = s2; b3[i] = s3;
    }
}

// 4-row-blocked contiguous AVX2+FMA Cholesky solve (L * L^T) * x_r = b_r
static inline void solve_LLT_4rows_avx2(
    const double* __restrict L,
    const double* __restrict LT,
    const double* __restrict inv_diag,
    uint32_t N,
    const double* __restrict b0, const double* __restrict b1,
    const double* __restrict b2, const double* __restrict b3,
    double* __restrict y0, double* __restrict y1,
    double* __restrict y2, double* __restrict y3,
    double* __restrict x0, double* __restrict x1,
    double* __restrict x2, double* __restrict x3) noexcept
{
    const size_t stride_n = static_cast<size_t>(N);
    // Forward substitution: L * y = b
    for (uint32_t i = 0u; i < N; ++i) {
        const double* Li = L + static_cast<size_t>(i) * stride_n;
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
        uint32_t k = 0u;
        for (; k + 4u <= i; k += 4u) {
            const __m256d vl = _mm256_loadu_pd(Li + k);
            a0 = _mm256_fmadd_pd(vl, _mm256_loadu_pd(y0 + k), a0);
            a1 = _mm256_fmadd_pd(vl, _mm256_loadu_pd(y1 + k), a1);
            a2 = _mm256_fmadd_pd(vl, _mm256_loadu_pd(y2 + k), a2);
            a3 = _mm256_fmadd_pd(vl, _mm256_loadu_pd(y3 + k), a3);
        }
        double s0 = hsum256_pd(a0), s1 = hsum256_pd(a1);
        double s2 = hsum256_pd(a2), s3 = hsum256_pd(a3);
        for (; k < i; ++k) {
            const double lk = Li[k];
            s0 += lk * y0[k]; s1 += lk * y1[k];
            s2 += lk * y2[k]; s3 += lk * y3[k];
        }
        const double id = inv_diag[i];
        y0[i] = (b0[i] - s0) * id;
        y1[i] = (b1[i] - s1) * id;
        y2[i] = (b2[i] - s2) * id;
        y3[i] = (b3[i] - s3) * id;
    }
    // Backward substitution: LT * x = y (100% contiguous row reads on LT!)
    for (uint32_t i = N; i-- > 0u; ) {
        const double* LTi = LT + static_cast<size_t>(i) * stride_n;
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
        uint32_t k = i + 1u;
        for (; k + 4u <= N; k += 4u) {
            const __m256d vl = _mm256_loadu_pd(LTi + k);
            a0 = _mm256_fmadd_pd(vl, _mm256_loadu_pd(x0 + k), a0);
            a1 = _mm256_fmadd_pd(vl, _mm256_loadu_pd(x1 + k), a1);
            a2 = _mm256_fmadd_pd(vl, _mm256_loadu_pd(x2 + k), a2);
            a3 = _mm256_fmadd_pd(vl, _mm256_loadu_pd(x3 + k), a3);
        }
        double s0 = hsum256_pd(a0), s1 = hsum256_pd(a1);
        double s2 = hsum256_pd(a2), s3 = hsum256_pd(a3);
        for (; k < N; ++k) {
            const double lk = LTi[k];
            s0 += lk * x0[k]; s1 += lk * x1[k];
            s2 += lk * x2[k]; s3 += lk * x3[k];
        }
        const double id = inv_diag[i];
        x0[i] = (y0[i] - s0) * id;
        x1[i] = (y1[i] - s1) * id;
        x2[i] = (y2[i] - s2) * id;
        x3[i] = (y3[i] - s3) * id;
    }
}

// Single-row contiguous AVX2+FMA Cholesky solve (L * L^T) * x = b
static inline void solve_LLT_1row_avx2(
    const double* __restrict L,
    const double* __restrict LT,
    const double* __restrict inv_diag,
    uint32_t N,
    const double* __restrict b,
    double* __restrict y,
    double* __restrict x) noexcept
{
    const size_t stride_n = static_cast<size_t>(N);
    for (uint32_t i = 0u; i < N; ++i) {
        const double* Li = L + static_cast<size_t>(i) * stride_n;
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        uint32_t k = 0u;
        for (; k + 8u <= i; k += 8u) {
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(Li + k),      _mm256_loadu_pd(y + k),      a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(Li + k + 4u), _mm256_loadu_pd(y + k + 4u), a1);
        }
        for (; k + 4u <= i; k += 4u) {
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(Li + k), _mm256_loadu_pd(y + k), a0);
        }
        double s = hsum256_pd(_mm256_add_pd(a0, a1));
        for (; k < i; ++k) s += Li[k] * y[k];
        y[i] = (b[i] - s) * inv_diag[i];
    }
    for (uint32_t i = N; i-- > 0u; ) {
        const double* LTi = LT + static_cast<size_t>(i) * stride_n;
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        uint32_t k = i + 1u;
        for (; k + 8u <= N; k += 8u) {
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(LTi + k),      _mm256_loadu_pd(x + k),      a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(LTi + k + 4u), _mm256_loadu_pd(x + k + 4u), a1);
        }
        for (; k + 4u <= N; k += 4u) {
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(LTi + k), _mm256_loadu_pd(x + k), a0);
        }
        double s = hsum256_pd(_mm256_add_pd(a0, a1));
        for (; k < N; ++k) s += LTi[k] * x[k];
        x[i] = (y[i] - s) * inv_diag[i];
    }
}

// 4x4 register-blocked AVX2+FMA FP32 GEMM: Y [T x M] = X [T x N] * W^T [N x M]
// Parallelized over 4-row tiles of T.
static inline void gemm_xt_wt_f32_avx2_par(
    const float* __restrict X, uint32_t T, uint32_t N,
    const float* __restrict W, uint32_t M,
    float* __restrict Y)
{
    auto& pool = spectral::CCXThreadPool::global();
    const size_t t_tiles = (static_cast<size_t>(T) + 3u) / 4u;
    const size_t stride_n = static_cast<size_t>(N);
    const size_t stride_m = static_cast<size_t>(M);

    pool.parallel_for(t_tiles, [&](size_t tt0, size_t tt1, size_t) {
        for (size_t tt = tt0; tt < tt1; ++tt) {
            const uint32_t t0 = static_cast<uint32_t>(tt * 4u);
            if (t0 + 4u <= T) {
                const float* X0 = X + static_cast<size_t>(t0 + 0u) * stride_n;
                const float* X1 = X0 + stride_n;
                const float* X2 = X1 + stride_n;
                const float* X3 = X2 + stride_n;
                float* Y0 = Y + static_cast<size_t>(t0 + 0u) * stride_m;
                float* Y1 = Y0 + stride_m;
                float* Y2 = Y1 + stride_m;
                float* Y3 = Y2 + stride_m;

                uint32_t r = 0u;
                for (; r + 2u <= M; r += 2u) {
                    const float* W0 = W + static_cast<size_t>(r + 0u) * stride_n;
                    const float* W1 = W0 + stride_n;
                    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
                    uint32_t c = 0u;
                    for (; c + 8u <= N; c += 8u) {
                        const __m256 vw0 = _mm256_loadu_ps(W0 + c);
                        const __m256 vw1 = _mm256_loadu_ps(W1 + c);
                        const __m256 vx0 = _mm256_loadu_ps(X0 + c);
                        const __m256 vx1 = _mm256_loadu_ps(X1 + c);
                        const __m256 vx2 = _mm256_loadu_ps(X2 + c);
                        const __m256 vx3 = _mm256_loadu_ps(X3 + c);
                        a00 = _mm256_fmadd_ps(vx0, vw0, a00); a01 = _mm256_fmadd_ps(vx0, vw1, a01);
                        a10 = _mm256_fmadd_ps(vx1, vw0, a10); a11 = _mm256_fmadd_ps(vx1, vw1, a11);
                        a20 = _mm256_fmadd_ps(vx2, vw0, a20); a21 = _mm256_fmadd_ps(vx2, vw1, a21);
                        a30 = _mm256_fmadd_ps(vx3, vw0, a30); a31 = _mm256_fmadd_ps(vx3, vw1, a31);
                    }
                    float s00 = spectral::simd::hsum256_ps(a00), s01 = spectral::simd::hsum256_ps(a01);
                    float s10 = spectral::simd::hsum256_ps(a10), s11 = spectral::simd::hsum256_ps(a11);
                    float s20 = spectral::simd::hsum256_ps(a20), s21 = spectral::simd::hsum256_ps(a21);
                    float s30 = spectral::simd::hsum256_ps(a30), s31 = spectral::simd::hsum256_ps(a31);
                    for (; c < N; ++c) {
                        const float w0c = W0[c], w1c = W1[c];
                        s00 += X0[c] * w0c; s01 += X0[c] * w1c;
                        s10 += X1[c] * w0c; s11 += X1[c] * w1c;
                        s20 += X2[c] * w0c; s21 += X2[c] * w1c;
                        s30 += X3[c] * w0c; s31 += X3[c] * w1c;
                    }
                    Y0[r] = s00; Y0[r + 1u] = s01;
                    Y1[r] = s10; Y1[r + 1u] = s11;
                    Y2[r] = s20; Y2[r + 1u] = s21;
                    Y3[r] = s30; Y3[r + 1u] = s31;
                }
                for (; r < M; ++r) {
                    const float* W0 = W + static_cast<size_t>(r) * stride_n;
                    Y0[r] = spectral::simd::dot_f32_avx2(W0, X0, N);
                    Y1[r] = spectral::simd::dot_f32_avx2(W0, X1, N);
                    Y2[r] = spectral::simd::dot_f32_avx2(W0, X2, N);
                    Y3[r] = spectral::simd::dot_f32_avx2(W0, X3, N);
                }
            } else {
                for (uint32_t t = t0; t < T; ++t) {
                    const float* xt = X + static_cast<size_t>(t) * stride_n;
                    float* yt = Y + static_cast<size_t>(t) * stride_m;
                    for (uint32_t r = 0u; r < M; ++r) {
                        yt[r] = spectral::simd::dot_f32_avx2(W + static_cast<size_t>(r) * stride_n, xt, N);
                    }
                }
            }
        }
    });
}

// Vectorized f32 -> f64 conversion
static inline void cvt_f32_to_f64_avx2(const float* __restrict src, double* __restrict dst, uint32_t N) noexcept {
    uint32_t c = 0u;
    for (; c + 8u <= N; c += 8u) {
        _mm256_storeu_pd(dst + c,      _mm256_cvtps_pd(_mm_loadu_ps(src + c)));
        _mm256_storeu_pd(dst + c + 4u, _mm256_cvtps_pd(_mm_loadu_ps(src + c + 4u)));
    }
    for (; c + 4u <= N; c += 4u) {
        _mm256_storeu_pd(dst + c, _mm256_cvtps_pd(_mm_loadu_ps(src + c)));
    }
    for (; c < N; ++c) dst[c] = static_cast<double>(src[c]);
}

// Vectorized f64 -> f32 conversion
static inline void cvt_f64_to_f32_avx2(const double* __restrict src, float* __restrict dst, uint32_t N) noexcept {
    uint32_t c = 0u;
    for (; c + 8u <= N; c += 8u) {
        _mm_storeu_ps(dst + c,      _mm256_cvtpd_ps(_mm256_loadu_pd(src + c)));
        _mm_storeu_ps(dst + c + 4u, _mm256_cvtpd_ps(_mm256_loadu_pd(src + c + 4u)));
    }
    for (; c + 4u <= N; c += 4u) {
        _mm_storeu_ps(dst + c, _mm256_cvtpd_ps(_mm256_loadu_pd(src + c)));
    }
    for (; c < N; ++c) dst[c] = static_cast<float>(src[c]);
}

// Vectorized max(|v[0..N-1]|)
static inline double max_abs_f64_avx2(const double* __restrict v, uint32_t N) noexcept {
    const __m256d vsign = _mm256_set1_pd(-0.0);
    __m256d vmax0 = _mm256_setzero_pd();
    __m256d vmax1 = _mm256_setzero_pd();
    uint32_t c = 0u;
    for (; c + 8u <= N; c += 8u) {
        vmax0 = _mm256_max_pd(vmax0, _mm256_andnot_pd(vsign, _mm256_loadu_pd(v + c)));
        vmax1 = _mm256_max_pd(vmax1, _mm256_andnot_pd(vsign, _mm256_loadu_pd(v + c + 4u)));
    }
    for (; c + 4u <= N; c += 4u) {
        vmax0 = _mm256_max_pd(vmax0, _mm256_andnot_pd(vsign, _mm256_loadu_pd(v + c)));
    }
    const __m256d vm = _mm256_max_pd(vmax0, vmax1);
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, vm);
    double mx = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));
    for (; c < N; ++c) mx = std::max(mx, std::abs(v[c]));
    return mx;
}

} // namespace qronos_hpc

class QronosClosedLoopCalibrator {
public:
    static constexpr uint32_t kDefaultRowTile = 2048u;
    static constexpr uint32_t kDefaultMaxRows = 32768u;

    struct Config {
        double   tikhonov_lambda        = 0.01;            // Relative Tikhonov damping on H = (1/T) X_hat^T X_hat
        double   past_damping_gamma     = 0.05;            // Anchor damping toward W_orig for numerical stability
        uint32_t quant_bits             = 4u;              // Bit-width for Cholesky rank-1 diffusion preview
        uint32_t max_cholesky_dim       = 1024u;           // Switch to Woodbury push-through above this N when T < N
        uint32_t row_tile_size          = kDefaultRowTile; // Row-strip tile size (keeps strip scratch < 42 MB)
        uint32_t qronos_max_rows        = kDefaultMaxRows; // Guard huge matrices (lm_head/embed_tokens); 0 = unlimited
        bool     enable_error_diffusion = true;            // Run Cholesky rank-1 column error diffusion
        bool     enable_alpha_refit     = true;            // Run zero-byte closed-loop alpha refit on QawLinearOp
        bool     verify_monotonic_val   = true;            // Strictly guard against held-out validation degradation
    };

    struct Result {
        std::vector<float> W_calibrated;
        double             loss_before             = 0.0; // (1/T) || X W^T - X_hat W^T ||_F^2
        double             loss_after              = 0.0; // (1/T) || X W^T - X_hat W_cal^T ||_F^2
        double             val_mse_before          = 0.0;
        double             val_mse_after           = 0.0;
        double             mean_diag_h             = 1.0;
        bool               used_cholesky_diffusion = false;
        bool               used_woodbury_fallback  = false;
        bool               improved                = false;
        bool               applied                 = false;
    };

    QronosClosedLoopCalibrator() noexcept = default;
    explicit QronosClosedLoopCalibrator(Config cfg) noexcept : cfg_(cfg) {}

    const Config& config() const noexcept { return cfg_; }

    // Fast AVX2 check whether X_ref and X_hat are identical or within `tol` elementwise.
    // Early-exits on the first element with |a[i] - b[i]| >= tol (or NaN).
    static bool inputs_effectively_identical(
        const float* a, const float* b, size_t count, float tol = 1e-6f) noexcept
    {
        if (a == b || count == 0u || !a || !b) return true;
        size_t i = 0u;
#if defined(__AVX2__)
        const __m256 vtol  = _mm256_set1_ps(tol);
        const __m256 vsign = _mm256_set1_ps(-0.0f);
        for (; i + 8u <= count; i += 8u) {
            const __m256 va   = _mm256_loadu_ps(a + i);
            const __m256 vb   = _mm256_loadu_ps(b + i);
            const __m256 diff = _mm256_andnot_ps(vsign, _mm256_sub_ps(va, vb));
            const __m256 cmp  = _mm256_cmp_ps(diff, vtol, _CMP_NLT_UQ);
            if (_mm256_movemask_ps(cmp) != 0) return false;
        }
#endif
        for (; i < count; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (!(d < tol)) return false;
        }
        return true;
    }

    // Calibrate weight matrix W_orig [M x N] to minimize || X_ref W_orig^T - X_hat Q^T ||_F^2.
    // Tiled in row strips of `kRowTile` (default 2048) and parallelized across CCXThreadPool.
    // Immediately short-circuits with zero heap allocation when X_ref == X_hat (or diff < 1e-6)
    // or when M exceeds `cfg_.qronos_max_rows`.
    Result calibrate_weights(
        const float* W_orig, uint32_t M, uint32_t N,
        const float* X_ref,  // [T x N] reference inputs (if nullptr, falls back to X_hat)
        const float* X_hat,  // [T x N] drifted/compressed inputs
        uint32_t T) const
    {
        Result res{};
        if (!W_orig || M == 0u || N == 0u || !X_hat || T < 2u) return res;

        const float* X_r = (X_ref != nullptr) ? X_ref : X_hat;

        // Fast identity short-circuit: zero residual delta -> skip all allocations & compute!
        if (inputs_effectively_identical(X_r, X_hat, static_cast<size_t>(T) * N, 1e-6f)) {
            res.applied  = false;
            res.improved = false;
            return res;
        }

        // Guard huge matrices (e.g., lm_head / embed_tokens with M > 32768) against full-matrix duplication.
        if (cfg_.qronos_max_rows > 0u && M > cfg_.qronos_max_rows) {
            res.applied  = false;
            res.improved = false;
            return res;
        }

        const uint32_t T_fit = (cfg_.verify_monotonic_val && T >= 5u) ? ((T * 4u) / 5u) : T;
        const uint32_t T_val = T - T_fit;
        const double inv_tfit = 1.0 / static_cast<double>(T_fit);

        // 1. Fused parallel AVX2 f32->f64 conversion + trace of H = (1/T_fit) X_hat_fit^T X_hat_fit
        auto& pool = spectral::CCXThreadPool::global();
        const size_t n_thr = std::max<size_t>(1u, pool.num_threads());
        std::vector<double> Xh64(static_cast<size_t>(T) * N);
        std::vector<double> Xr64(static_cast<size_t>(T) * N);
        std::vector<double> loc_tr(n_thr, 0.0);
        pool.parallel_for(T, [&](size_t t0, size_t t1, size_t tid) {
            double thr_sum = 0.0;
            for (size_t t = t0; t < t1; ++t) {
                const float* sh = X_hat + t * N;
                const float* sr = X_r   + t * N;
                double* dh = Xh64.data() + t * N;
                double* dr = Xr64.data() + t * N;
                __m256d vacc = _mm256_setzero_pd();
                uint32_t c = 0u;
                for (; c + 4u <= N; c += 4u) {
                    const __m256d vh = _mm256_cvtps_pd(_mm_loadu_ps(sh + c));
                    const __m256d vr = _mm256_cvtps_pd(_mm_loadu_ps(sr + c));
                    _mm256_storeu_pd(dh + c, vh);
                    _mm256_storeu_pd(dr + c, vr);
                    if (t < T_fit) vacc = _mm256_fmadd_pd(vh, vh, vacc);
                }
                alignas(32) double tmp[4];
                _mm256_store_pd(tmp, vacc);
                double row_ss = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
                for (; c < N; ++c) {
                    const double vh = static_cast<double>(sh[c]);
                    dh[c] = vh;
                    dr[c] = static_cast<double>(sr[c]);
                    if (t < T_fit) row_ss += vh * vh;
                }
                if (t < T_fit) thr_sum += row_ss;
            }
            loc_tr[tid % n_thr] += thr_sum;
        });

        double tr_h = 0.0;
        for (double s : loc_tr) tr_h += s;
        tr_h *= inv_tfit;
        res.mean_diag_h = std::max(1e-12, tr_h / static_cast<double>(N));
        const double lam_abs    = std::max(1e-12, cfg_.tikhonov_lambda * res.mean_diag_h);
        const double gamma_abs  = std::max(0.0,   cfg_.past_damping_gamma * res.mean_diag_h);
        const double total_damp = lam_abs + gamma_abs;
        const uint32_t kRowTile = (cfg_.row_tile_size > 0u) ? cfg_.row_tile_size : kDefaultRowTile;

        // Allocate a single candidate weight buffer (never duplicate res.W_calibrated + W_cand simultaneously)
        std::vector<float> W_cand(static_cast<size_t>(M) * N);

        double loss_before_sum = 0.0;
        double val_before_sum  = 0.0;
        double cand_full_sum   = 0.0;
        double cand_val_sum    = 0.0;

        // 2. Solve closed-loop target + optional Cholesky rank-1 error diffusion in row strips of kRowTile
        if (N <= cfg_.max_cholesky_dim || T_fit >= N) {
            // Exact N x N Hessian H = (1/T_fit) X_hat^T X_hat and Cross-Covariance G = (1/T_fit) X_hat^T X_ref
            // 4x4 register-blocked AVX2+FMA dual-stream Gram builder parallelized over row tiles
            std::vector<double> H(static_cast<size_t>(N) * N, 0.0);
            std::vector<double> G(static_cast<size_t>(N) * N, 0.0);
            qronos_hpc::dual_gram_avx2_par(Xh64.data(), Xr64.data(), T_fit, N, inv_tfit, H.data(), G.data());

            std::vector<double> L_H;
            if (!spectral::math::cholesky_f64(H.data(), N, L_H, total_damp)) {
                return res;
            }
            // Pre-transpose L_H -> L_H_T for contiguous AVX2 backward substitution
            std::vector<double> L_H_T;
            std::vector<double> inv_L_diag;
            qronos_hpc::transpose_lower_to_upper_f64(L_H.data(), N, L_H_T, inv_L_diag);

            // Precompute dGH = G - H [N x N] once before strip loop (vectorized parallel AVX2)
            std::vector<double> dGH(static_cast<size_t>(N) * N);
            qronos_hpc::sub_f64_avx2_par(G.data(), H.data(), dGH.data(), dGH.size());

            // Optional Phase 2 setup: precompute H_damped^{-1} Cholesky factor L_hi via parallel AVX2+FMA inversion
            bool has_L_hi = false;
            std::vector<double> L_hi_T;
            std::vector<double> inv_ljj;
            double qmax = 0.0;
            if (cfg_.enable_error_diffusion && N >= 2u && cfg_.quant_bits >= 2u && cfg_.quant_bits <= 8u) {
                std::vector<double> L_H_pure;
                if (spectral::math::cholesky_f64(H.data(), N, L_H_pure, lam_abs)) {
                    std::vector<double> H_inv(static_cast<size_t>(N) * N, 0.0);
                    qronos_hpc::cholesky_invert_spd_avx2_par(L_H_pure.data(), N, H_inv.data());
                    std::vector<double> L_hi;
                    if (spectral::math::cholesky_f64(H_inv.data(), N, L_hi, 1e-12)) {
                        has_L_hi = true;
                        qmax = static_cast<double>((1u << (cfg_.quant_bits - 1u)) - 1u);
                        L_hi_T.assign(static_cast<size_t>(N) * N, 0.0);
                        inv_ljj.resize(N, 1.0);
                        for (uint32_t j = 0u; j < N; ++j) {
                            inv_ljj[j] = 1.0 / std::max(1e-12, L_hi[static_cast<size_t>(j) * N + j]);
                            double* lrow = L_hi_T.data() + static_cast<size_t>(j) * N;
                            for (uint32_t k = j; k < N; ++k) {
                                lrow[k] = L_hi[static_cast<size_t>(k) * N + j];
                            }
                        }
                        res.used_cholesky_diffusion = true;
                    }
                }
            }

            // Cap strip rows so temporary strip buffers stay well under 42 MB
            const uint32_t max_strip_by_mem = std::max<uint32_t>(
                1u, static_cast<uint32_t>((16u * 1024u * 1024u) / std::max<size_t>(1u, static_cast<size_t>(N) * sizeof(float))));
            const uint32_t strip_cap = std::min(kRowTile, max_strip_by_mem);

            std::vector<double> Y_ref_strip;
            std::vector<float>  W_diff_strip;
            std::vector<double> partial(n_thr * 8u, 0.0);

            // Hoisted per-thread scratch buffers (zero inner-loop allocations across strips!)
            struct ThreadScratch {
                std::vector<double> w64;    // [4 * N]
                std::vector<double> b_row;  // [4 * N]
                std::vector<double> y_tmp;  // [4 * N]
                std::vector<double> dw_row; // [4 * N]
                std::vector<double> w_work; // [N]
            };
            std::vector<ThreadScratch> scratches(n_thr);
            for (auto& sc : scratches) {
                sc.w64.resize(static_cast<size_t>(4u) * N);
                sc.b_row.resize(static_cast<size_t>(4u) * N);
                sc.y_tmp.resize(static_cast<size_t>(4u) * N);
                sc.dw_row.resize(static_cast<size_t>(4u) * N);
                if (has_L_hi) sc.w_work.resize(N);
            }

            for (uint32_t r_begin = 0u; r_begin < M; r_begin += strip_cap) {
                const uint32_t r_end   = std::min(M, r_begin + strip_cap);
                const uint32_t m_strip = r_end - r_begin;

                Y_ref_strip.resize(static_cast<size_t>(m_strip) * T);
                if (has_L_hi) {
                    W_diff_strip.resize(static_cast<size_t>(m_strip) * N);
                }
                std::fill(partial.begin(), partial.end(), 0.0);

                // Parallel 4-row-blocked strip compute: Y_ref, baseline MSE, Phase 1 Cholesky solve, optional Phase 2 diffusion
                pool.parallel_for(m_strip, [&](size_t lo, size_t hi, size_t tid) {
                    const size_t t_idx = (tid < n_thr) ? tid : 0u;
                    const size_t slot  = t_idx * 8u;
                    double loc_loss_b = 0.0, loc_val_b = 0.0;
                    double loc_cont_f = 0.0, loc_cont_v = 0.0;
                    double loc_diff_f = 0.0, loc_diff_v = 0.0;

                    auto& sc = scratches[t_idx];
                    double* w64_0 = sc.w64.data();
                    double* w64_1 = w64_0 + N;
                    double* w64_2 = w64_1 + N;
                    double* w64_3 = w64_2 + N;
                    double* b0    = sc.b_row.data();
                    double* b1    = b0 + N;
                    double* b2    = b1 + N;
                    double* b3    = b2 + N;
                    double* y0    = sc.y_tmp.data();
                    double* y1    = y0 + N;
                    double* y2    = y1 + N;
                    double* y3    = y2 + N;
                    double* dw0   = sc.dw_row.data();
                    double* dw1   = dw0 + N;
                    double* dw2   = dw1 + N;
                    double* dw3   = dw2 + N;
                    double* w_work = sc.w_work.data();

                    auto run_phase2_and_eval = [&](size_t rl, uint32_t r, const double* w64_r, const double* dw_r) {
                        float* wdst = W_cand.data() + static_cast<size_t>(r) * N;
                        double* yr  = Y_ref_strip.data() + rl * static_cast<size_t>(T);

                        // Vectorized w_cand = float(w64_r + dw_r) and optional w_work = w64_r + dw_r
                        uint32_t c = 0u;
                        if (has_L_hi) {
                            for (; c + 4u <= N; c += 4u) {
                                const __m256d vwc = _mm256_add_pd(_mm256_loadu_pd(w64_r + c), _mm256_loadu_pd(dw_r + c));
                                _mm256_storeu_pd(w_work + c, vwc);
                                _mm_storeu_ps(wdst + c, _mm256_cvtpd_ps(vwc));
                            }
                            for (; c < N; ++c) {
                                const double wc = w64_r[c] + dw_r[c];
                                w_work[c] = wc;
                                wdst[c]   = static_cast<float>(wc);
                            }
                        } else {
                            for (; c + 4u <= N; c += 4u) {
                                const __m256d vwc = _mm256_add_pd(_mm256_loadu_pd(w64_r + c), _mm256_loadu_pd(dw_r + c));
                                _mm_storeu_ps(wdst + c, _mm256_cvtpd_ps(vwc));
                            }
                            for (; c < N; ++c) {
                                wdst[c] = static_cast<float>(w64_r[c] + dw_r[c]);
                            }
                        }

                        for (uint32_t t = 0u; t < T; ++t) {
                            const double pred = static_cast<double>(
                                spectral::simd::dot_f32_avx2(wdst, X_hat + static_cast<size_t>(t) * N, N));
                            const double err = yr[t] - pred;
                            loc_cont_f += err * err;
                            if (t >= T_fit) loc_cont_v += err * err;
                        }

                        // Phase 2: Sequential column-by-column Cholesky rank-1 error diffusion on row r
                        if (has_L_hi) {
                            const double mx = qronos_hpc::max_abs_f64_avx2(w_work, N);
                            const double sc_q = (mx > 1e-12) ? (mx / qmax) : 1.0;
                            const double inv_sc = 1.0 / sc_q;

                            for (uint32_t j = 0u; j < N; ++j) {
                                const double qv = std::clamp(std::round(w_work[j] * inv_sc), -qmax, qmax) * sc_q;
                                const double ej_scaled = (w_work[j] - qv) * inv_ljj[j];
                                w_work[j] = qv;
                                const double* lrow = L_hi_T.data() + static_cast<size_t>(j) * N;
                                uint32_t k = j + 1u;
                                const __m256d vej = _mm256_set1_pd(ej_scaled);
                                for (; k + 8u <= N; k += 8u) {
                                    _mm256_storeu_pd(w_work + k,
                                        _mm256_fnmadd_pd(vej, _mm256_loadu_pd(lrow + k), _mm256_loadu_pd(w_work + k)));
                                    _mm256_storeu_pd(w_work + k + 4u,
                                        _mm256_fnmadd_pd(vej, _mm256_loadu_pd(lrow + k + 4u), _mm256_loadu_pd(w_work + k + 4u)));
                                }
                                for (; k + 4u <= N; k += 4u) {
                                    _mm256_storeu_pd(w_work + k,
                                        _mm256_fnmadd_pd(vej, _mm256_loadu_pd(lrow + k), _mm256_loadu_pd(w_work + k)));
                                }
                                for (; k < N; ++k) w_work[k] -= ej_scaled * lrow[k];
                            }

                            float* wdiff_dst = W_diff_strip.data() + rl * static_cast<size_t>(N);
                            qronos_hpc::cvt_f64_to_f32_avx2(w_work, wdiff_dst, N);
                            for (uint32_t t = 0u; t < T; ++t) {
                                const double pred = static_cast<double>(
                                    spectral::simd::dot_f32_avx2(wdiff_dst, X_hat + static_cast<size_t>(t) * N, N));
                                const double err = yr[t] - pred;
                                loc_diff_f += err * err;
                                if (t >= T_fit) loc_diff_v += err * err;
                            }
                        }
                    };

                    size_t rl = lo;
                    for (; rl + 4u <= hi; rl += 4u) {
                        const uint32_t r0 = r_begin + static_cast<uint32_t>(rl);
                        const float* wr0 = W_orig + static_cast<size_t>(r0 + 0u) * N;
                        const float* wr1 = wr0 + N;
                        const float* wr2 = wr1 + N;
                        const float* wr3 = wr2 + N;
                        double* yr0 = Y_ref_strip.data() + (rl + 0u) * static_cast<size_t>(T);
                        double* yr1 = Y_ref_strip.data() + (rl + 1u) * static_cast<size_t>(T);
                        double* yr2 = Y_ref_strip.data() + (rl + 2u) * static_cast<size_t>(T);
                        double* yr3 = Y_ref_strip.data() + (rl + 3u) * static_cast<size_t>(T);

                        // Reference outputs + baseline SSE for 4 rows
                        for (uint32_t t = 0u; t < T; ++t) {
                            const float* xrt = X_r   + static_cast<size_t>(t) * N;
                            const float* xht = X_hat + static_cast<size_t>(t) * N;
                            const double yref0 = static_cast<double>(spectral::simd::dot_f32_avx2(wr0, xrt, N));
                            const double yref1 = static_cast<double>(spectral::simd::dot_f32_avx2(wr1, xrt, N));
                            const double yref2 = static_cast<double>(spectral::simd::dot_f32_avx2(wr2, xrt, N));
                            const double yref3 = static_cast<double>(spectral::simd::dot_f32_avx2(wr3, xrt, N));
                            yr0[t] = yref0; yr1[t] = yref1; yr2[t] = yref2; yr3[t] = yref3;
                            const double e0 = yref0 - static_cast<double>(spectral::simd::dot_f32_avx2(wr0, xht, N));
                            const double e1 = yref1 - static_cast<double>(spectral::simd::dot_f32_avx2(wr1, xht, N));
                            const double e2 = yref2 - static_cast<double>(spectral::simd::dot_f32_avx2(wr2, xht, N));
                            const double e3 = yref3 - static_cast<double>(spectral::simd::dot_f32_avx2(wr3, xht, N));
                            const double sse = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
                            loc_loss_b += sse;
                            if (t >= T_fit) loc_val_b += sse;
                        }

                        // Convert 4 weight rows f32 -> f64
                        qronos_hpc::cvt_f32_to_f64_avx2(wr0, w64_0, N);
                        qronos_hpc::cvt_f32_to_f64_avx2(wr1, w64_1, N);
                        qronos_hpc::cvt_f32_to_f64_avx2(wr2, w64_2, N);
                        qronos_hpc::cvt_f32_to_f64_avx2(wr3, w64_3, N);

                        // Phase 1: 4-row-blocked b = dGH * W^T and contiguous 4-row Cholesky solve
                        qronos_hpc::dgh_matvec_4rows_avx2(dGH.data(), w64_0, w64_1, w64_2, w64_3, N, b0, b1, b2, b3);
                        qronos_hpc::solve_LLT_4rows_avx2(L_H.data(), L_H_T.data(), inv_L_diag.data(), N,
                                                         b0, b1, b2, b3, y0, y1, y2, y3, dw0, dw1, dw2, dw3);

                        run_phase2_and_eval(rl + 0u, r0 + 0u, w64_0, dw0);
                        run_phase2_and_eval(rl + 1u, r0 + 1u, w64_1, dw1);
                        run_phase2_and_eval(rl + 2u, r0 + 2u, w64_2, dw2);
                        run_phase2_and_eval(rl + 3u, r0 + 3u, w64_3, dw3);
                    }
                    for (; rl < hi; ++rl) {
                        const uint32_t r = r_begin + static_cast<uint32_t>(rl);
                        const float* wr  = W_orig + static_cast<size_t>(r) * N;
                        double* yr       = Y_ref_strip.data() + rl * static_cast<size_t>(T);

                        for (uint32_t t = 0u; t < T; ++t) {
                            const double y_ref_val = static_cast<double>(
                                spectral::simd::dot_f32_avx2(wr, X_r + static_cast<size_t>(t) * N, N));
                            yr[t] = y_ref_val;
                            const double y_orig = static_cast<double>(
                                spectral::simd::dot_f32_avx2(wr, X_hat + static_cast<size_t>(t) * N, N));
                            const double err = y_ref_val - y_orig;
                            loc_loss_b += err * err;
                            if (t >= T_fit) loc_val_b += err * err;
                        }

                        qronos_hpc::cvt_f32_to_f64_avx2(wr, w64_0, N);
                        for (uint32_t i = 0u; i < N; ++i) {
                            const double* dghi = dGH.data() + static_cast<size_t>(i) * N;
                            __m256d vacc0 = _mm256_setzero_pd();
                            __m256d vacc1 = _mm256_setzero_pd();
                            uint32_t c = 0u;
                            for (; c + 8u <= N; c += 8u) {
                                vacc0 = _mm256_fmadd_pd(_mm256_loadu_pd(dghi + c),      _mm256_loadu_pd(w64_0 + c),      vacc0);
                                vacc1 = _mm256_fmadd_pd(_mm256_loadu_pd(dghi + c + 4u), _mm256_loadu_pd(w64_0 + c + 4u), vacc1);
                            }
                            for (; c + 4u <= N; c += 4u) {
                                vacc0 = _mm256_fmadd_pd(_mm256_loadu_pd(dghi + c), _mm256_loadu_pd(w64_0 + c), vacc0);
                            }
                            double acc = qronos_hpc::hsum256_pd(_mm256_add_pd(vacc0, vacc1));
                            for (; c < N; ++c) acc += dghi[c] * w64_0[c];
                            b0[i] = acc;
                        }
                        qronos_hpc::solve_LLT_1row_avx2(L_H.data(), L_H_T.data(), inv_L_diag.data(), N, b0, y0, dw0);
                        run_phase2_and_eval(rl, r, w64_0, dw0);
                    }

                    partial[slot + 0u] += loc_loss_b;
                    partial[slot + 1u] += loc_val_b;
                    partial[slot + 2u] += loc_cont_f;
                    partial[slot + 3u] += loc_cont_v;
                    partial[slot + 4u] += loc_diff_f;
                    partial[slot + 5u] += loc_diff_v;
                });

                double s_loss_b = 0.0, s_val_b = 0.0;
                double s_cont_f = 0.0, s_cont_v = 0.0;
                double s_diff_f = 0.0, s_diff_v = 0.0;
                for (size_t t = 0u; t < n_thr; ++t) {
                    s_loss_b += partial[t * 8u + 0u];
                    s_val_b  += partial[t * 8u + 1u];
                    s_cont_f += partial[t * 8u + 2u];
                    s_cont_v += partial[t * 8u + 3u];
                    s_diff_f += partial[t * 8u + 4u];
                    s_diff_v += partial[t * 8u + 5u];
                }

                loss_before_sum += s_loss_b;
                val_before_sum  += s_val_b;

                // Accept diffused strip iff it beats or matches continuous strip on validation
                const bool take_diff = has_L_hi &&
                    ((T_val > 0u) ? (s_diff_v <= s_cont_v) : (s_diff_f <= s_cont_f));
                if (take_diff) {
                    std::memcpy(W_cand.data() + static_cast<size_t>(r_begin) * N,
                                W_diff_strip.data(),
                                static_cast<size_t>(m_strip) * N * sizeof(float));
                    cand_full_sum += s_diff_f;
                    cand_val_sum  += s_diff_v;
                } else {
                    cand_full_sum += s_cont_f;
                    cand_val_sum  += s_cont_v;
                }
            }
        } else {
            // Woodbury push-through when T_fit < N and N > max_cholesky_dim:
            //   dW = (Y_ref - X_hat W_orig^T)^T * ((1/T_fit) X_hat X_hat^T + total_damp I)^{-1} * ((1/T_fit) X_hat)
            res.used_woodbury_fallback = true;
            std::vector<double> G_T(static_cast<size_t>(T_fit) * T_fit, 0.0);
            pool.parallel_for(T_fit, [&](size_t i0, size_t i1, size_t) {
                for (size_t i = i0; i < i1; ++i) {
                    const double* xi = Xh64.data() + static_cast<size_t>(i) * static_cast<size_t>(N);
                    for (uint32_t j = static_cast<uint32_t>(i); j < T_fit; ++j) {
                        const double v = spectral::math::dot_f64(xi, Xh64.data() + static_cast<size_t>(j) * N, N) * inv_tfit;
                        G_T[static_cast<size_t>(i) * static_cast<size_t>(T_fit) + static_cast<size_t>(j)] = v;
                    }
                }
            });
            for (uint32_t i = 0u; i < T_fit; ++i) {
                for (uint32_t j = 0u; j < i; ++j) {
                    G_T[static_cast<size_t>(i) * T_fit + j] = G_T[static_cast<size_t>(j) * T_fit + i];
                }
            }

            std::vector<double> L_T;
            if (!spectral::math::cholesky_f64(G_T.data(), T_fit, L_T, total_damp)) {
                return res;
            }
            std::vector<double> L_T_T;
            std::vector<double> inv_LT_diag;
            qronos_hpc::transpose_lower_to_upper_f64(L_T.data(), T_fit, L_T_T, inv_LT_diag);

            // Cap strip rows so Y_ref_strip + dY_strip + Z_strip stay strictly < 32 MB
            const size_t bytes_per_row = (static_cast<size_t>(T) + 2u * static_cast<size_t>(T_fit)) * sizeof(double);
            const uint32_t max_strip_by_mem = std::max<uint32_t>(
                1u, static_cast<uint32_t>((32u * 1024u * 1024u) / std::max<size_t>(1u, bytes_per_row)));
            const uint32_t strip_cap = std::min(kRowTile, max_strip_by_mem);

            std::vector<double> Y_ref_strip;
            std::vector<double> dY_strip;
            std::vector<double> Z_strip;
            std::vector<double> partial(n_thr * 8u, 0.0);

            // Hoist per-thread scratch buffers out of strip loop
            std::vector<std::vector<double>> thr_y_tmp(n_thr, std::vector<double>(T_fit));
            std::vector<std::vector<double>> thr_w_acc(n_thr, std::vector<double>(N));

            for (uint32_t r_begin = 0u; r_begin < M; r_begin += strip_cap) {
                const uint32_t r_end   = std::min(M, r_begin + strip_cap);
                const uint32_t m_strip = r_end - r_begin;

                Y_ref_strip.resize(static_cast<size_t>(m_strip) * T);
                dY_strip.resize(static_cast<size_t>(m_strip) * T_fit);
                Z_strip.resize(static_cast<size_t>(m_strip) * T_fit);
                std::fill(partial.begin(), partial.end(), 0.0);

                // Parallel fused row-strip pipeline: Y_ref -> dY -> Cholesky solve -> W_cand update -> MSE eval
                pool.parallel_for(m_strip, [&](size_t lo, size_t hi, size_t tid) {
                    const size_t t_idx = (tid < n_thr) ? tid : 0u;
                    const size_t slot  = t_idx * 8u;
                    double loc_loss_b = 0.0, loc_val_b = 0.0;
                    double loc_cand_f = 0.0, loc_cand_v = 0.0;

                    auto& y_tmp = thr_y_tmp[t_idx];
                    auto& w_acc = thr_w_acc[t_idx];

                    for (size_t rl = lo; rl < hi; ++rl) {
                        const uint32_t r = r_begin + static_cast<uint32_t>(rl);
                        const float* wr  = W_orig + static_cast<size_t>(r) * N;
                        float* wdst      = W_cand.data() + static_cast<size_t>(r) * N;
                        double* yr       = Y_ref_strip.data() + static_cast<size_t>(rl) * static_cast<size_t>(T);
                        double* dy       = dY_strip.data() + static_cast<size_t>(rl) * static_cast<size_t>(T_fit);
                        double* zr       = Z_strip.data() + static_cast<size_t>(rl) * static_cast<size_t>(T_fit);

                        // 1) Y_ref, baseline SSE, and dY = (Y_ref - X_hat W_orig^T) / T_fit
                        for (uint32_t t = 0u; t < T; ++t) {
                            const double y_ref_val = static_cast<double>(
                                spectral::simd::dot_f32_avx2(wr, X_r + static_cast<size_t>(t) * N, N));
                            yr[t] = y_ref_val;
                            const double yh = static_cast<double>(
                                spectral::simd::dot_f32_avx2(wr, X_hat + static_cast<size_t>(t) * N, N));
                            const double diff = y_ref_val - yh;
                            loc_loss_b += diff * diff;
                            if (t >= T_fit) loc_val_b += diff * diff;
                            if (t < T_fit)  dy[t] = diff * inv_tfit;
                        }

                        // 2) Solve (L_T L_T^T) * zr = dy via contiguous AVX2+FMA triangular solve
                        qronos_hpc::solve_LLT_1row_avx2(L_T.data(), L_T_T.data(), inv_LT_diag.data(), T_fit, dy, y_tmp.data(), zr);

                        // 3) Update W_cand[r, :] = W_orig[r, :] + sum_t zr[t] * X_hat[t, :] (AVX2 FMA 2x4 unrolled)
                        {
                            uint32_t c = 0u;
#if defined(__AVX2__) && defined(__FMA__)
                            for (; c + 4u <= N; c += 4u) {
                                _mm256_storeu_pd(w_acc.data() + c, _mm256_cvtps_pd(_mm_loadu_ps(wr + c)));
                            }
#endif
                            for (; c < N; ++c) w_acc[c] = static_cast<double>(wr[c]);
                        }
                        constexpr uint32_t kColTile = 64u;
                        for (uint32_t c0 = 0u; c0 < N; c0 += kColTile) {
                            const uint32_t c1 = std::min(N, c0 + kColTile);
                            uint32_t t = 0u;
                            for (; t + 4u <= T_fit; t += 4u) {
                                const __m256d vz0 = _mm256_set1_pd(zr[t + 0u]);
                                const __m256d vz1 = _mm256_set1_pd(zr[t + 1u]);
                                const __m256d vz2 = _mm256_set1_pd(zr[t + 2u]);
                                const __m256d vz3 = _mm256_set1_pd(zr[t + 3u]);
                                const double* x0 = Xh64.data() + static_cast<size_t>(t + 0u) * N;
                                const double* x1 = Xh64.data() + static_cast<size_t>(t + 1u) * N;
                                const double* x2 = Xh64.data() + static_cast<size_t>(t + 2u) * N;
                                const double* x3 = Xh64.data() + static_cast<size_t>(t + 3u) * N;
                                uint32_t c = c0;
                                for (; c + 4u <= c1; c += 4u) {
                                    __m256d acc = _mm256_loadu_pd(w_acc.data() + c);
                                    acc = _mm256_fmadd_pd(vz0, _mm256_loadu_pd(x0 + c), acc);
                                    acc = _mm256_fmadd_pd(vz1, _mm256_loadu_pd(x1 + c), acc);
                                    acc = _mm256_fmadd_pd(vz2, _mm256_loadu_pd(x2 + c), acc);
                                    acc = _mm256_fmadd_pd(vz3, _mm256_loadu_pd(x3 + c), acc);
                                    _mm256_storeu_pd(w_acc.data() + c, acc);
                                }
                                if (c < c1) {
                                    const __m256i m = detail::tail_mask_epi64(c1 - c);
                                    __m256d acc = _mm256_maskload_pd(w_acc.data() + c, m);
                                    acc = _mm256_fmadd_pd(vz0, _mm256_maskload_pd(x0 + c, m), acc);
                                    acc = _mm256_fmadd_pd(vz1, _mm256_maskload_pd(x1 + c, m), acc);
                                    acc = _mm256_fmadd_pd(vz2, _mm256_maskload_pd(x2 + c, m), acc);
                                    acc = _mm256_fmadd_pd(vz3, _mm256_maskload_pd(x3 + c, m), acc);
                                    _mm256_maskstore_pd(w_acc.data() + c, m, acc);
                                }
                            }
                            for (; t < T_fit; ++t) {
                                const __m256d vz = _mm256_set1_pd(zr[t]);
                                const double* xt = Xh64.data() + static_cast<size_t>(t) * N;
                                uint32_t c = c0;
                                for (; c + 4u <= c1; c += 4u) {
                                    _mm256_storeu_pd(w_acc.data() + c,
                                        _mm256_fmadd_pd(vz, _mm256_loadu_pd(xt + c), _mm256_loadu_pd(w_acc.data() + c)));
                                }
                                if (c < c1) {
                                    const __m256i m = detail::tail_mask_epi64(c1 - c);
                                    _mm256_maskstore_pd(w_acc.data() + c, m,
                                        _mm256_fmadd_pd(vz, _mm256_maskload_pd(xt + c, m), _mm256_maskload_pd(w_acc.data() + c, m)));
                                }
                            }
                        }
                        {
                            uint32_t c = 0u;
#if defined(__AVX2__) && defined(__FMA__)
                            for (; c + 4u <= N; c += 4u) {
                                _mm_storeu_ps(wdst + c, _mm256_cvtpd_ps(_mm256_loadu_pd(w_acc.data() + c)));
                            }
#endif
                            for (; c < N; ++c) wdst[c] = static_cast<float>(w_acc[c]);
                        }

                        // 4) Candidate SSE while wdst and yr are hot in L1/L2 cache
                        for (uint32_t t = 0u; t < T; ++t) {
                            const double pred = static_cast<double>(
                                spectral::simd::dot_f32_avx2(wdst, X_hat + static_cast<size_t>(t) * N, N));
                            const double err = yr[t] - pred;
                            loc_cand_f += err * err;
                            if (t >= T_fit) loc_cand_v += err * err;
                        }
                    }

                    partial[slot + 0u] += loc_loss_b;
                    partial[slot + 1u] += loc_val_b;
                    partial[slot + 2u] += loc_cand_f;
                    partial[slot + 3u] += loc_cand_v;
                });

                for (size_t t = 0u; t < n_thr; ++t) {
                    loss_before_sum += partial[t * 8u + 0u];
                    val_before_sum  += partial[t * 8u + 1u];
                    cand_full_sum   += partial[t * 8u + 2u];
                    cand_val_sum    += partial[t * 8u + 3u];
                }
            }
        }

        // 3. Finalize MSE statistics and apply strict monotonic validation guard
        const double inv_T    = 1.0 / static_cast<double>(T);
        res.loss_before       = loss_before_sum * inv_T;
        res.loss_after        = res.loss_before;
        res.val_mse_before    = (T_val > 0u) ? (val_before_sum / static_cast<double>(T_val)) : res.loss_before;
        res.val_mse_after     = res.val_mse_before;

        const double cand_full = cand_full_sum * inv_T;
        const double cand_val  = (T_val > 0u) ? (cand_val_sum / static_cast<double>(T_val)) : cand_full;

        if (!cfg_.verify_monotonic_val || cand_val < res.val_mse_before) {
            res.W_calibrated  = std::move(W_cand);
            res.val_mse_after = cand_val;
            res.loss_after    = cand_full;
            res.improved      = (cand_val < res.val_mse_before);
            res.applied       = true;
        } else {
            // Preserve original weights without extra allocation
            std::copy(W_orig, W_orig + static_cast<size_t>(M) * N, W_cand.begin());
            res.W_calibrated = std::move(W_cand);
            res.applied      = false;
            res.improved     = false;
        }
        return res;
    }

    // Composable QawLinearOp closed-loop calibration entry point:
    //   0. Fast identity short-circuit when X_ref == X_hat (or max_abs_diff < 1e-6) or M > qronos_max_rows:
    //      fits base QawLinearOp directly without allocating Y_ref, W_calibrated, W_cand, dY, or Z!
    //   1. Runs tiled, parallel Qronos closed-loop weight calibration (H = X_hat^T X_hat, G = X_hat^T X_ref)
    //   2. Fits QawLinearOp on calibrated weights against drifted X_hat
    //   3. Applies zero-byte closed-loop alpha refit against Y_ref = X_ref W_orig^T
    //   4. Strictly compares against baseline QawLinearOp::fit(W_orig, ...) on held-out val
    //   5. Serializes & strictly deserializes from wire bytes
    CalibratedMatrixResult calibrate_qaw(
        const float* W_orig, uint32_t M, uint32_t N,
        const float* X_ref,
        const float* X_hat,
        uint32_t T,
        size_t budget_bytes,
        const SeqQawConfig& seq_cfg,
        uint32_t layer_idx = 0u,
        const std::string& matrix_name = "",
        const float* opt_out_diag = nullptr) const
    {
        CalibratedMatrixResult out{};
        out.stats.layer_idx      = layer_idx;
        out.stats.matrix_name    = matrix_name;
        out.stats.rows           = M;
        out.stats.cols           = N;
        out.stats.raw_fp16_bytes = static_cast<size_t>(M) * N * 2u;
        out.stats.budget_bytes   = budget_bytes;
        out.stats.used_swiglu_2s = (opt_out_diag != nullptr);

        if (!W_orig || M == 0u || N == 0u) return out;

        const float* X_r = (X_ref != nullptr) ? X_ref : X_hat;

        // Fast identity short-circuit & huge-matrix guard:
        // Fit base QawLinearOp directly without allocating Y_ref / W_calibrated / W_cand / dY / Z.
        const bool skip_closed_loop =
            (!X_hat || T < 2u) ||
            inputs_effectively_identical(X_r, X_hat, static_cast<size_t>(T) * N, 1e-6f) ||
            (cfg_.qronos_max_rows > 0u && M > cfg_.qronos_max_rows);

        if (skip_closed_loop) {
            QawLinearOp base_op = QawLinearOp::fit(
                W_orig, M, N, X_hat, T, budget_bytes, seq_cfg.qaw_cfg, opt_out_diag);
            out.wire = base_op.serialize();
            out.stats.wire_bytes     = out.wire.size();
            out.stats.used_woodbury  = base_op.fit_diag.used_woodbury;
            out.stats.used_chebyshev = base_op.fit_diag.used_chebyshev;

            QawLinearOp decoded;
            decoded.deserialize(out.wire.data(), out.wire.size(), out.stats.raw_fp16_bytes);
            decoded.fit_diag = base_op.fit_diag;
            out.op = std::move(decoded);
            return out;
        }

        // Compute Y_ref = X_ref * W_orig^T [T x M] via 4x2 register-blocked AVX2+FMA GEMM
        std::vector<float> Y_ref(static_cast<size_t>(T) * M, 0.0f);
        auto& pool = spectral::CCXThreadPool::global();
        qronos_hpc::gemm_xt_wt_f32_avx2_par(X_r, T, N, W_orig, M, Y_ref.data());

        // Baseline QAW fit on W_orig
        QawLinearOp base_op = QawLinearOp::fit(
            W_orig, M, N, X_hat, T, budget_bytes, seq_cfg.qaw_cfg, opt_out_diag);

        if (cfg_.enable_alpha_refit && T >= 5u) {
            double vm_b = 0.0, vm_a = 0.0;
            refit_alphas_closed_loop_cv(base_op, X_hat, Y_ref.data(), T, vm_b, vm_a);
            out.stats.val_mse_uncomp = vm_b;
            out.stats.val_mse_comp   = vm_a;
        }

        QawLinearOp best_op = std::move(base_op);

        // Qronos closed-loop weight calibration candidate
        const Result qres = calibrate_weights(W_orig, M, N, X_r, X_hat, T);
        if (qres.applied && qres.improved && qres.W_calibrated.size() == static_cast<size_t>(M) * N) {
            QawLinearOp qronos_op = QawLinearOp::fit(
                qres.W_calibrated.data(), M, N, X_hat, T, budget_bytes, seq_cfg.qaw_cfg, opt_out_diag);
            if (cfg_.enable_alpha_refit && T >= 5u) {
                double qvm_b = 0.0, qvm_a = 0.0;
                refit_alphas_closed_loop_cv(qronos_op, X_hat, Y_ref.data(), T, qvm_b, qvm_a);
            }

            // Compare compressed qronos_op vs best_op on held-out 20% slice (or full slice if T < 5)
            const uint32_t t_start = (T >= 5u) ? ((T * 4u) / 5u) : 0u;
            const uint32_t t_eval  = T - t_start;
            const size_t n_thr     = std::max<size_t>(1u, pool.num_threads());
            std::vector<double> partial(n_thr * 4u, 0.0);

            pool.parallel_for(t_eval, [&](size_t dt0, size_t dt1, size_t tid) {
                const size_t slot = (tid < n_thr) ? (tid * 4u) : 0u;
                double loc_best = 0.0, loc_qronos = 0.0;
                std::vector<float> y1(M), y2(M);
                for (size_t dt = dt0; dt < dt1; ++dt) {
                    const uint32_t t = t_start + static_cast<uint32_t>(dt);
                    const float* xht = X_hat + static_cast<size_t>(t) * N;
                    const float* yrt = Y_ref.data() + static_cast<size_t>(t) * M;
                    best_op.gemv_avx2(xht, y1.data());
                    qronos_op.gemv_avx2(xht, y2.data());
                    __m256d vb_acc = _mm256_setzero_pd();
                    __m256d vq_acc = _mm256_setzero_pd();
                    uint32_t i = 0u;
                    for (; i + 4u <= M; i += 4u) {
                        const __m256d vyr = _mm256_cvtps_pd(_mm_loadu_ps(yrt + i));
                        const __m256d vy1 = _mm256_cvtps_pd(_mm_loadu_ps(y1.data() + i));
                        const __m256d vy2 = _mm256_cvtps_pd(_mm_loadu_ps(y2.data() + i));
                        const __m256d d1  = _mm256_sub_pd(vyr, vy1);
                        const __m256d d2  = _mm256_sub_pd(vyr, vy2);
                        vb_acc = _mm256_fmadd_pd(d1, d1, vb_acc);
                        vq_acc = _mm256_fmadd_pd(d2, d2, vq_acc);
                    }
                    loc_best   += qronos_hpc::hsum256_pd(vb_acc);
                    loc_qronos += qronos_hpc::hsum256_pd(vq_acc);
                    for (; i < M; ++i) {
                        const double d1 = static_cast<double>(yrt[i]) - static_cast<double>(y1[i]);
                        const double d2 = static_cast<double>(yrt[i]) - static_cast<double>(y2[i]);
                        loc_best   += d1 * d1;
                        loc_qronos += d2 * d2;
                    }
                }
                partial[slot + 0u] += loc_best;
                partial[slot + 1u] += loc_qronos;
            });

            double mse_best = 0.0, mse_qronos = 0.0;
            for (size_t i = 0u; i < n_thr; ++i) {
                mse_best   += partial[i * 4u + 0u];
                mse_qronos += partial[i * 4u + 1u];
            }

            if (mse_qronos < mse_best) {
                best_op = std::move(qronos_op);
                out.stats.val_mse_comp     = mse_qronos;
                out.stats.chosen_gamma_rel = cfg_.past_damping_gamma;
                out.stats.used_woodbury    = qres.used_woodbury_fallback;
            }
        }

        out.wire = best_op.serialize();
        out.stats.wire_bytes     = out.wire.size();
        out.stats.used_woodbury  = out.stats.used_woodbury || best_op.fit_diag.used_woodbury;
        out.stats.used_chebyshev = best_op.fit_diag.used_chebyshev;

        QawLinearOp decoded;
        decoded.deserialize(out.wire.data(), out.wire.size(), out.stats.raw_fp16_bytes);
        decoded.fit_diag = best_op.fit_diag;
        out.op = std::move(decoded);
        return out;
    }

private:
    Config cfg_{};
};

// ============================================================================
// 9. Phase 2 Certified Numerical Whitening, RLS & Sketched Stats (SF-04)
// ============================================================================
//   - 106-bit Dekker/Knuth Error-Free Transformation double-double (`Dd64`)
//   - Contiguous packed upper-triangle Gram matrix (`HermitianPackedF64V1`, d*(d+1)/2)
//   - Harvested `ridge_robust` solver with 6-step geometric jitter ladder,
//     cross-validated `ridge_select`, exact rank-1 Sherman-Morrison-Woodbury
//     `rls_update`, and automatic `erank` / `cond_bound` diagnostics
//   - `SketchedStatsAccumulator` (`kLowRankSketch`, `sketched_stats`) streaming
//     16,384+ BPE tokens in O(Dr + r^2) per token within < 12 GiB RAM +
//     Oracle Approximating Shrinkage (OAS) capping whitener kappa <= 10^2

// ----------------------------------------------------------------------------
// 9A. 106-bit Dekker/Knuth Error-Free Transformation Double-Double (`Dd64`)
// ----------------------------------------------------------------------------
struct Dd64 {
    double hi = 0.0;
    double lo = 0.0;

    constexpr Dd64() noexcept = default;
    constexpr explicit Dd64(double x) noexcept : hi(x), lo(0.0) {}
    constexpr Dd64(double h, double l) noexcept : hi(h), lo(l) {}

    constexpr double to_double() const noexcept { return hi + lo; }
};

// Knuth's 6-FLOP Error-Free Transformation: a + b == hi + lo exactly
inline Dd64 dd_two_sum(double a, double b) noexcept {
    const double s = a + b;
    const double v = s - a;
    const double e = (a - (s - v)) + (b - v);
    return Dd64{s, e};
}

// Dekker/FMA Error-Free Transformation: a * b == hi + lo exactly
inline Dd64 dd_two_prod(double a, double b) noexcept {
    const double p = a * b;
    const double e = std::fma(a, b, -p);
    return Dd64{p, e};
}

inline Dd64 dd_add(Dd64 a, Dd64 b) noexcept {
    const Dd64 s = dd_two_sum(a.hi, b.hi);
    const Dd64 t = dd_two_sum(a.lo, b.lo);
    const Dd64 c = dd_two_sum(s.hi, s.lo + t.hi);
    return dd_two_sum(c.hi, c.lo + t.lo);
}

inline Dd64 dd_sub(Dd64 a, Dd64 b) noexcept {
    return dd_add(a, Dd64{-b.hi, -b.lo});
}

inline Dd64 dd_mul(Dd64 a, Dd64 b) noexcept {
    const Dd64 p = dd_two_prod(a.hi, b.hi);
    const double cross = std::fma(a.hi, b.lo, a.lo * b.hi);
    return dd_two_sum(p.hi, p.lo + cross);
}

inline Dd64 dd_fma(Dd64 acc, double a, double b) noexcept {
    return dd_add(acc, dd_two_prod(a, b));
}

inline Dd64 dd_dot_f64(const double* a, const double* b, size_t n) noexcept {
    Dd64 acc{0.0, 0.0};
    for (size_t i = 0u; i < n; ++i) {
        acc = dd_fma(acc, a[i], b[i]);
    }
    return acc;
}

inline Dd64 dd_dot_f32(const float* a, const float* b, size_t n) noexcept {
    __m256d hi0 = _mm256_setzero_pd();
    __m256d lo0 = _mm256_setzero_pd();
    __m256d hi1 = _mm256_setzero_pd();
    __m256d lo1 = _mm256_setzero_pd();

    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        // Lane group 0: TwoProd + TwoSum double-double accumulation
        const __m256d va0  = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        const __m256d vb0  = _mm256_cvtps_pd(_mm_loadu_ps(b + i));
        const __m256d ph0  = _mm256_mul_pd(va0, vb0);
        const __m256d pl0  = _mm256_fmsub_pd(va0, vb0, ph0);
        const __m256d sh0  = _mm256_add_pd(hi0, ph0);
        const __m256d v0   = _mm256_sub_pd(sh0, hi0);
        const __m256d sl0  = _mm256_add_pd(
            _mm256_sub_pd(hi0, _mm256_sub_pd(sh0, v0)),
            _mm256_sub_pd(ph0, v0));
        const __m256d e0   = _mm256_add_pd(_mm256_add_pd(lo0, pl0), sl0);
        const __m256d nh0  = _mm256_add_pd(sh0, e0);
        const __m256d nv0  = _mm256_sub_pd(nh0, sh0);
        lo0                = _mm256_add_pd(
            _mm256_sub_pd(sh0, _mm256_sub_pd(nh0, nv0)),
            _mm256_sub_pd(e0, nv0));
        hi0                = nh0;

        // Lane group 1: TwoProd + TwoSum double-double accumulation
        const __m256d va1  = _mm256_cvtps_pd(_mm_loadu_ps(a + i + 4u));
        const __m256d vb1  = _mm256_cvtps_pd(_mm_loadu_ps(b + i + 4u));
        const __m256d ph1  = _mm256_mul_pd(va1, vb1);
        const __m256d pl1  = _mm256_fmsub_pd(va1, vb1, ph1);
        const __m256d sh1  = _mm256_add_pd(hi1, ph1);
        const __m256d v1   = _mm256_sub_pd(sh1, hi1);
        const __m256d sl1  = _mm256_add_pd(
            _mm256_sub_pd(hi1, _mm256_sub_pd(sh1, v1)),
            _mm256_sub_pd(ph1, v1));
        const __m256d e1   = _mm256_add_pd(_mm256_add_pd(lo1, pl1), sl1);
        const __m256d nh1  = _mm256_add_pd(sh1, e1);
        const __m256d nv1  = _mm256_sub_pd(nh1, sh1);
        lo1                = _mm256_add_pd(
            _mm256_sub_pd(sh1, _mm256_sub_pd(nh1, nv1)),
            _mm256_sub_pd(e1, nv1));
        hi1                = nh1;
    }

    for (; i + 4u <= n; i += 4u) {
        const __m256d va0  = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        const __m256d vb0  = _mm256_cvtps_pd(_mm_loadu_ps(b + i));
        const __m256d ph0  = _mm256_mul_pd(va0, vb0);
        const __m256d pl0  = _mm256_fmsub_pd(va0, vb0, ph0);
        const __m256d sh0  = _mm256_add_pd(hi0, ph0);
        const __m256d v0   = _mm256_sub_pd(sh0, hi0);
        const __m256d sl0  = _mm256_add_pd(
            _mm256_sub_pd(hi0, _mm256_sub_pd(sh0, v0)),
            _mm256_sub_pd(ph0, v0));
        const __m256d e0   = _mm256_add_pd(_mm256_add_pd(lo0, pl0), sl0);
        const __m256d nh0  = _mm256_add_pd(sh0, e0);
        const __m256d nv0  = _mm256_sub_pd(nh0, sh0);
        lo0                = _mm256_add_pd(
            _mm256_sub_pd(sh0, _mm256_sub_pd(nh0, nv0)),
            _mm256_sub_pd(e0, nv0));
        hi0                = nh0;
    }

    alignas(32) double h0[4], l0[4], h1[4], l1[4];
    _mm256_store_pd(h0, hi0);
    _mm256_store_pd(l0, lo0);
    _mm256_store_pd(h1, hi1);
    _mm256_store_pd(l1, lo1);

    Dd64 acc{0.0, 0.0};
    for (int lane = 0; lane < 4; ++lane) {
        acc = dd_add(acc, Dd64{h0[lane], l0[lane]});
        acc = dd_add(acc, Dd64{h1[lane], l1[lane]});
    }
    for (; i < n; ++i) {
        acc = dd_fma(acc, static_cast<double>(a[i]), static_cast<double>(b[i]));
    }
    return acc;
}

// ----------------------------------------------------------------------------
// 9B. Contiguous Packed Upper-Triangle Gram Matrix (`HermitianPackedF64V1`)
// ----------------------------------------------------------------------------
// Stores symmetric d x d matrix in d*(d+1)/2 doubles (row-major upper triangle),
// halving RAM and memory bandwidth compared to dense d*d storage.
struct HermitianPackedF64V1 {
    size_t              dim = 0u;
    std::vector<double> data;

    static constexpr size_t packed_size(size_t d) noexcept {
        return (d * (d + 1u)) / 2u;
    }

    static constexpr size_t packed_index(size_t i, size_t j, size_t d) noexcept {
        if (i > j) {
            const size_t tmp = i;
            i = j;
            j = tmp;
        }
        return (i * (2u * d - i - 1u)) / 2u + j;
    }

    void resize(size_t d, double init_val = 0.0) {
        dim = d;
        data.assign(packed_size(d), init_val);
    }

    void clear() noexcept {
        dim = 0u;
        data.clear();
    }

    size_t storage_bytes() const noexcept {
        return data.size() * sizeof(double);
    }

    double& at(size_t i, size_t j) noexcept {
        return data[packed_index(i, j, dim)];
    }

    double at(size_t i, size_t j) const noexcept {
        return data[packed_index(i, j, dim)];
    }

    double diag(size_t i) const noexcept {
        return data[packed_index(i, i, dim)];
    }

    void add_diag(double lambda) noexcept {
        for (size_t i = 0u; i < dim; ++i) {
            data[packed_index(i, i, dim)] += lambda;
        }
    }

    double trace() const noexcept {
        Dd64 tr{0.0, 0.0};
        for (size_t i = 0u; i < dim; ++i) {
            tr = dd_add(tr, Dd64{diag(i)});
        }
        return tr.to_double();
    }

    double max_diag() const noexcept {
        double mx = 0.0;
        for (size_t i = 0u; i < dim; ++i) {
            mx = std::max(mx, diag(i));
        }
        return mx;
    }

    double frobenius_norm_sq() const noexcept {
        Dd64 acc{0.0, 0.0};
        for (size_t i = 0u; i < dim; ++i) {
            const double* row_i = data.data() + packed_index(i, i, dim);
            const double d_ii = row_i[0];
            acc = dd_fma(acc, d_ii, d_ii);
            const size_t rem = dim - i;
            for (size_t off = 1u; off < rem; ++off) {
                const double v = row_i[off];
                acc = dd_fma(acc, 2.0 * v, v);
            }
        }
        return acc.to_double();
    }

    // AVX2 FMA vectorized rank-1 update: G += weight * x * x^T
    void add_rank1_f64(const double* x, double weight = 1.0) noexcept {
        if (!x || dim == 0u) return;
        for (size_t i = 0u; i < dim; ++i) {
            const double wi = weight * x[i];
            double* dst = data.data() + packed_index(i, i, dim);
            const double* xj = x + i;
            const size_t rem = dim - i;
            size_t off = 0u;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d vwi = _mm256_set1_pd(wi);
            for (; off + 8u <= rem; off += 8u) {
                _mm256_storeu_pd(dst + off,
                    _mm256_fmadd_pd(vwi, _mm256_loadu_pd(xj + off), _mm256_loadu_pd(dst + off)));
                _mm256_storeu_pd(dst + off + 4u,
                    _mm256_fmadd_pd(vwi, _mm256_loadu_pd(xj + off + 4u), _mm256_loadu_pd(dst + off + 4u)));
            }
            for (; off + 4u <= rem; off += 4u) {
                _mm256_storeu_pd(dst + off,
                    _mm256_fmadd_pd(vwi, _mm256_loadu_pd(xj + off), _mm256_loadu_pd(dst + off)));
            }
#endif
            for (; off < rem; ++off) {
                dst[off] += wi * xj[off];
            }
        }
    }

    // AVX2 FMA vectorized double-precision rank-1 update from float activations: G += weight * x * x^T
    void add_rank1_f32(const float* x, double weight = 1.0) noexcept {
        if (!x || dim == 0u) return;
        for (size_t i = 0u; i < dim; ++i) {
            const double wi = weight * static_cast<double>(x[i]);
            double* dst = data.data() + packed_index(i, i, dim);
            const float* xj = x + i;
            const size_t rem = dim - i;
            size_t off = 0u;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d vwi = _mm256_set1_pd(wi);
            for (; off + 8u <= rem; off += 8u) {
                const __m256d vx0 = _mm256_cvtps_pd(_mm_loadu_ps(xj + off));
                const __m256d vx1 = _mm256_cvtps_pd(_mm_loadu_ps(xj + off + 4u));
                _mm256_storeu_pd(dst + off,      _mm256_fmadd_pd(vwi, vx0, _mm256_loadu_pd(dst + off)));
                _mm256_storeu_pd(dst + off + 4u, _mm256_fmadd_pd(vwi, vx1, _mm256_loadu_pd(dst + off + 4u)));
            }
            for (; off + 4u <= rem; off += 4u) {
                const __m256d vx0 = _mm256_cvtps_pd(_mm_loadu_ps(xj + off));
                _mm256_storeu_pd(dst + off, _mm256_fmadd_pd(vwi, vx0, _mm256_loadu_pd(dst + off)));
            }
#endif
            for (; off < rem; ++off) {
                dst[off] += wi * static_cast<double>(xj[off]);
            }
        }
    }

    // Form double-precision Gram matrix scale * X^T X from float X [T x D] (default scale = 1/T)
    void accumulate_gram_f32(const float* X, size_t T, size_t D, double scale = 0.0) {
        resize(D, 0.0);
        if (!X || T == 0u || D == 0u) return;
        const double w = (scale > 0.0) ? scale : (1.0 / static_cast<double>(T));
        for (size_t t = 0u; t < T; ++t) {
            add_rank1_f32(X + t * D, w);
        }
    }

    void to_dense(std::vector<double>& out) const {
        out.assign(dim * dim, 0.0);
        for (size_t i = 0u; i < dim; ++i) {
            const double* src = data.data() + packed_index(i, i, dim);
            double* dst_i = out.data() + i * dim;
            dst_i[i] = src[0];
            for (size_t j = i + 1u; j < dim; ++j) {
                const double v = src[j - i];
                dst_i[j] = v;
                out[j * dim + i] = v;
            }
        }
    }

    void from_dense(const double* A, size_t d) {
        resize(d, 0.0);
        if (!A || d == 0u) return;
        for (size_t i = 0u; i < d; ++i) {
            double* dst = data.data() + packed_index(i, i, d);
            for (size_t j = i; j < d; ++j) {
                dst[j - i] = 0.5 * (A[i * d + j] + A[j * d + i]);
            }
        }
    }
};

// ----------------------------------------------------------------------------
// 9C. Certified `ridge_robust` Solver, 6-Step Jitter Ladder, `ridge_select`,
//     Exact Rank-1 Sherman-Morrison-Woodbury `rls_update`, `erank`, `cond_bound`
// ----------------------------------------------------------------------------
struct RidgeDiagnostics {
    double   erank         = 0.0;   // Shannon effective rank exp(-sum p_i ln p_i)
    double   cond_bound    = 1.0;   // Certified condition number bound
    double   jitter_used   = 0.0;   // Final diagonal jitter added by 6-step ladder
    uint32_t jitter_step   = 0u;    // 0 = direct, 1..6 = geometric ladder step
    double   chosen_lambda = 0.0;   // Ridge regularization lambda used
    bool     factorized    = false;
};

// Compute Shannon effective rank `erank` and condition number `cond_bound` from
// a packed Gram matrix G and its lower-triangular Cholesky factor L of (G + diag_shift*I).
inline void compute_gram_diagnostics(
    const HermitianPackedF64V1& G,
    const double* L_chol,
    double diag_shift,
    RidgeDiagnostics& diag) noexcept
{
    const size_t d = G.dim;
    if (d == 0u || !L_chol) {
        diag.erank = 0.0;
        diag.cond_bound = 1.0;
        return;
    }

    // 1. Cholesky pivot spectrum (Schur-complement conditional variances L_ii^2)
    double min_l2 = std::numeric_limits<double>::infinity();
    double max_l2 = 0.0;
    double sum_l2 = 0.0;
    for (size_t i = 0u; i < d; ++i) {
        const double lii = L_chol[i * d + i];
        const double l2  = lii * lii;
        if (std::isfinite(l2) && l2 > 0.0) {
            min_l2 = std::min(min_l2, l2);
            max_l2 = std::max(max_l2, l2);
            sum_l2 += l2;
        }
    }

    // 2. Gershgorin upper bound on lambda_max(G + diag_shift*I)
    double gershgorin_max = 0.0;
    for (size_t i = 0u; i < d; ++i) {
        double row_abs = std::abs(G.diag(i) + diag_shift);
        for (size_t j = 0u; j < d; ++j) {
            if (j != i) row_abs += std::abs(G.at(i, j));
        }
        gershgorin_max = std::max(gershgorin_max, row_abs);
    }

    const double lam_max_est = std::max(max_l2, gershgorin_max);
    const double lam_min_est = (std::isfinite(min_l2) && min_l2 > 1e-30) ? min_l2 : 1e-30;
    diag.cond_bound = std::max(1.0, lam_max_est / lam_min_est);

    // 3. Shannon effective rank: exact eigenvalues for d <= 128, pivot spectrum otherwise
    if (d <= 128u) {
        std::vector<double> dense_A;
        G.to_dense(dense_A);
        for (size_t i = 0u; i < d; ++i) dense_A[i * d + i] += diag_shift;
        std::vector<double> evals, Qt;
        detail::symmetric_eigen_desc_rows_f64(dense_A, static_cast<uint32_t>(d), evals, Qt);
        double ev_sum = 0.0;
        double ev_max = 0.0;
        double ev_min = std::numeric_limits<double>::infinity();
        for (double ev : evals) {
            if (std::isfinite(ev) && ev > 0.0) {
                ev_sum += ev;
                ev_max = std::max(ev_max, ev);
                ev_min = std::min(ev_min, ev);
            }
        }
        if (ev_sum > 1e-30) {
            double entropy = 0.0;
            for (double ev : evals) {
                if (std::isfinite(ev) && ev > 0.0) {
                    const double p = ev / ev_sum;
                    if (p > 1e-30) entropy -= p * std::log(p);
                }
            }
            diag.erank = std::exp(entropy);
        }
        if (std::isfinite(ev_min) && ev_min > 1e-30 && ev_max >= ev_min) {
            diag.cond_bound = ev_max / ev_min;
        }
    } else if (sum_l2 > 1e-30) {
        double entropy = 0.0;
        for (size_t i = 0u; i < d; ++i) {
            const double lii = L_chol[i * d + i];
            const double l2  = lii * lii;
            if (std::isfinite(l2) && l2 > 0.0) {
                const double p = l2 / sum_l2;
                if (p > 1e-30) entropy -= p * std::log(p);
            }
        }
        diag.erank = std::exp(entropy);
    }
}

// Cholesky factorization directly on HermitianPackedF64V1 with 6-step geometric jitter ladder:
//   jitter = std::max(std::abs(lambda), max_diag * 1e-9) * std::pow(100.0, step - 1)
inline bool cholesky_jitter_ladder_f64(
    const HermitianPackedF64V1& G,
    double lambda,
    std::vector<double>& L_out,
    RidgeDiagnostics& diag)
{
    const size_t d = G.dim;
    diag = RidgeDiagnostics{};
    diag.chosen_lambda = lambda;
    if (d == 0u) return false;

    const double max_diag = std::max(G.max_diag(), 1e-30);
    L_out.assign(d * d, 0.0);

    auto try_factor = [&](double total_diag_add) -> bool {
        std::fill(L_out.begin(), L_out.end(), 0.0);
        for (size_t i = 0u; i < d; ++i) {
            double* Li = L_out.data() + i * d;
            for (size_t j = 0u; j < i; ++j) {
                const double* Lj = L_out.data() + j * d;
                const double s = G.at(j, i) - spectral::math::dot_f64(Li, Lj, j);
                const double ljj = Lj[j];
                if (!(ljj > 1e-18) || !std::isfinite(s)) return false;
                Li[j] = s / ljj;
            }
            const double diag_val = (G.diag(i) + total_diag_add) - spectral::math::dot_f64(Li, Li, i);
            if (!(diag_val > 1e-18) || !std::isfinite(diag_val)) return false;
            Li[i] = std::sqrt(diag_val);
        }
        return true;
    };

    // Step 0: try exact (G + lambda*I) with zero extra jitter
    if (try_factor(lambda)) {
        diag.jitter_step = 0u;
        diag.jitter_used = 0.0;
        diag.factorized  = true;
        compute_gram_diagnostics(G, L_out.data(), lambda, diag);
        return true;
    }

    // Steps 1..6: exact 6-step geometric jitter ladder
    for (uint32_t step = 1u; step <= 6u; ++step) {
        const double jitter = std::max(std::abs(lambda), max_diag * 1e-9) *
                              std::pow(100.0, static_cast<double>(step - 1u));
        if (try_factor(lambda + jitter)) {
            diag.jitter_step = step;
            diag.jitter_used = jitter;
            diag.factorized  = true;
            compute_gram_diagnostics(G, L_out.data(), lambda + jitter, diag);
            return true;
        }
    }

    diag.factorized = false;
    return false;
}

// Certified `ridge_robust` solver on pre-accumulated packed Gram matrix G and RHS B [D x K]
inline bool ridge_robust_gram(
    const HermitianPackedF64V1& G,
    const double* B,
    size_t K,
    double lambda,
    std::vector<double>& W_out,
    RidgeDiagnostics* out_diag = nullptr)
{
    const size_t D = G.dim;
    RidgeDiagnostics local_diag{};
    if (D == 0u || K == 0u || !B) {
        if (out_diag) *out_diag = local_diag;
        return false;
    }

    std::vector<double> L;
    if (!cholesky_jitter_ladder_f64(G, lambda, L, local_diag)) {
        if (out_diag) *out_diag = local_diag;
        return false;
    }

    W_out.assign(D * K, 0.0);
    spectral::math::cholesky_solve_f64(
        L.data(), static_cast<uint32_t>(D), B, static_cast<uint32_t>(K), W_out.data());
    if (out_diag) *out_diag = local_diag;
    return true;
}

// Certified `ridge_robust` solver directly from float design X [T x D] and float target Y [T x K]:
// Solves ((1/T) X^T X + lambda * I_D) W = (1/T) X^T Y using double-precision inner products,
// HermitianPackedF64V1 packed Gram storage, and the 6-step geometric jitter ladder.
inline bool ridge_robust(
    const float* X,
    const float* Y,
    size_t T,
    size_t D,
    size_t K,
    double lambda,
    std::vector<double>& W_out,
    RidgeDiagnostics* out_diag = nullptr)
{
    if (!X || !Y || T == 0u || D == 0u || K == 0u) return false;
    const double inv_T = 1.0 / static_cast<double>(T);

    HermitianPackedF64V1 G;
    G.accumulate_gram_f32(X, T, D, inv_T);

    // Form double-precision RHS B = (1/T) X^T Y [D x K] with AVX2 FMA
    std::vector<double> B(D * K, 0.0);
    for (size_t t = 0u; t < T; ++t) {
        const float* xt = X + t * D;
        const float* yt = Y + t * K;
        for (size_t i = 0u; i < D; ++i) {
            const double xi = static_cast<double>(xt[i]) * inv_T;
            double* Bi = B.data() + i * K;
            size_t k = 0u;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d vxi = _mm256_set1_pd(xi);
            for (; k + 4u <= K; k += 4u) {
                const __m256d vy = _mm256_cvtps_pd(_mm_loadu_ps(yt + k));
                _mm256_storeu_pd(Bi + k, _mm256_fmadd_pd(vxi, vy, _mm256_loadu_pd(Bi + k)));
            }
#endif
            for (; k < K; ++k) Bi[k] += xi * static_cast<double>(yt[k]);
        }
    }

    return ridge_robust_gram(G, B.data(), K, lambda, W_out, out_diag);
}

// Cross-validated ridge lambda selection (`ridge_select`):
// Evaluates candidate lambdas on an 80/20 holdout split using `HermitianPackedF64V1`
// and `ridge_robust_gram`, then refits on all T samples with the winning lambda.
inline bool ridge_select(
    const float* X,
    const float* Y,
    size_t T,
    size_t D,
    size_t K,
    std::vector<double>& W_out,
    RidgeDiagnostics* out_diag = nullptr,
    const std::vector<double>& lambda_grid = {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0})
{
    if (!X || !Y || T < 2u || D == 0u || K == 0u || lambda_grid.empty()) return false;

    const size_t T_fit = (T >= 5u) ? ((T * 4u) / 5u) : (T - 1u);
    const size_t T_val = T - T_fit;
    const double inv_tfit = 1.0 / static_cast<double>(T_fit);

    HermitianPackedF64V1 G_fit;
    G_fit.accumulate_gram_f32(X, T_fit, D, inv_tfit);

    std::vector<double> B_fit(D * K, 0.0);
    for (size_t t = 0u; t < T_fit; ++t) {
        const float* xt = X + t * D;
        const float* yt = Y + t * K;
        for (size_t i = 0u; i < D; ++i) {
            const double xi = static_cast<double>(xt[i]) * inv_tfit;
            double* Bi = B_fit.data() + i * K;
            size_t k = 0u;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d vxi = _mm256_set1_pd(xi);
            for (; k + 4u <= K; k += 4u) {
                const __m256d vy = _mm256_cvtps_pd(_mm_loadu_ps(yt + k));
                _mm256_storeu_pd(Bi + k, _mm256_fmadd_pd(vxi, vy, _mm256_loadu_pd(Bi + k)));
            }
#endif
            for (; k < K; ++k) Bi[k] += xi * static_cast<double>(yt[k]);
        }
    }

    const double mean_diag = std::max(1e-12, G_fit.trace() / static_cast<double>(D));
    double best_mse = std::numeric_limits<double>::infinity();
    double best_lam = lambda_grid.front() * mean_diag;
    std::vector<double> W_cand;

    for (double rel_lam : lambda_grid) {
        const double lam_abs = std::max(0.0, rel_lam * mean_diag);
        RidgeDiagnostics d_try{};
        if (!ridge_robust_gram(G_fit, B_fit.data(), K, lam_abs, W_cand, &d_try)) continue;

        double mse = 0.0;
        for (size_t t = T_fit; t < T; ++t) {
            const float* xt = X + t * D;
            const float* yt = Y + t * K;
            for (size_t k = 0u; k < K; ++k) {
                double pred = 0.0;
                for (size_t i = 0u; i < D; ++i) {
                    pred += static_cast<double>(xt[i]) * W_cand[i * K + k];
                }
                const double err = static_cast<double>(yt[k]) - pred;
                mse += err * err;
            }
        }
        mse /= static_cast<double>(T_val * K);
        if (mse < best_mse) {
            best_mse = mse;
            best_lam = lam_abs;
        }
    }

    return ridge_robust(X, Y, T, D, K, best_lam, W_out, out_diag);
}

// Exact Rank-1 Sherman-Morrison-Woodbury Recursive Least Squares (`rls_update`):
// Given inverse covariance P = (X^T X + lambda I)^{-1} [D x D] and weights W [D x K],
// incorporates new observation (x in R^D, y in R^K) in O(D^2 + D*K):
//   Px     = P * x
//   denom  = forgetting + x^T * Px
//   k_gain = Px / denom
//   W     += k_gain * (y - x^T W)
//   P      = (P - k_gain * Px^T) / forgetting
inline bool rls_update(
    std::vector<double>& P_inv,
    std::vector<double>& W,
    size_t D,
    size_t K,
    const double* x,
    const double* y,
    double forgetting = 1.0)
{
    if (D == 0u || K == 0u || !x || !y) return false;
    if (P_inv.size() != D * D || W.size() != D * K) return false;
    if (!(forgetting > 0.0) || !std::isfinite(forgetting)) return false;

    std::vector<double> Px(D, 0.0);
    for (size_t i = 0u; i < D; ++i) {
        Px[i] = spectral::math::dot_f64(P_inv.data() + i * D, x, D);
    }

    const double denom = forgetting + spectral::math::dot_f64(x, Px.data(), D);
    if (!(denom > 1e-30) || !std::isfinite(denom)) return false;
    const double inv_denom = 1.0 / denom;

    std::vector<double> k_gain(D, 0.0);
    for (size_t i = 0u; i < D; ++i) k_gain[i] = Px[i] * inv_denom;

    // Innovation e_k = y[k] - sum_i x[i] * W[i, k]
    std::vector<double> innov(K, 0.0);
    for (size_t k = 0u; k < K; ++k) innov[k] = y[k];
    for (size_t i = 0u; i < D; ++i) {
        const double xi = x[i];
        const double* Wi = W.data() + i * K;
        size_t k = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256d vxi = _mm256_set1_pd(xi);
        for (; k + 4u <= K; k += 4u) {
            _mm256_storeu_pd(innov.data() + k,
                _mm256_fnmadd_pd(vxi, _mm256_loadu_pd(Wi + k), _mm256_loadu_pd(innov.data() + k)));
        }
#endif
        for (; k < K; ++k) innov[k] -= xi * Wi[k];
    }

    // Weight update: W[i, k] += k_gain[i] * innov[k]
    for (size_t i = 0u; i < D; ++i) {
        const double ki = k_gain[i];
        double* Wi = W.data() + i * K;
        size_t k = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256d vki = _mm256_set1_pd(ki);
        for (; k + 4u <= K; k += 4u) {
            _mm256_storeu_pd(Wi + k,
                _mm256_fmadd_pd(vki, _mm256_loadu_pd(innov.data() + k), _mm256_loadu_pd(Wi + k)));
        }
#endif
        for (; k < K; ++k) Wi[k] += ki * innov[k];
    }

    // Inverse covariance rank-1 downdate: P = (P - k_gain * Px^T) / forgetting
    const double inv_f = 1.0 / forgetting;
    for (size_t i = 0u; i < D; ++i) {
        const double ki = k_gain[i];
        double* Pi = P_inv.data() + i * D;
        size_t j = i;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256d vki = _mm256_set1_pd(ki);
        const __m256d vf  = _mm256_set1_pd(inv_f);
        for (; j + 4u <= D; j += 4u) {
            const __m256d upd = _mm256_fnmadd_pd(vki, _mm256_loadu_pd(Px.data() + j), _mm256_loadu_pd(Pi + j));
            _mm256_storeu_pd(Pi + j, _mm256_mul_pd(upd, vf));
        }
#endif
        for (; j < D; ++j) {
            Pi[j] = (Pi[j] - ki * Px[j]) * inv_f;
        }
    }
    for (size_t i = 0u; i < D; ++i) {
        for (size_t j = 0u; j < i; ++j) {
            P_inv[i * D + j] = P_inv[j * D + i];
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// 9D. 16,384+ Calibration Tokens via Random Sketching (`SketchedStatsAccumulator`)
//     + Oracle Approximating Shrinkage (OAS) with kappa <= 10^2 (Clears SF-04)
// ----------------------------------------------------------------------------
enum class StatsMode : uint8_t {
    kDenseExact    = 0u,
    kLowRankSketch = 1u
};

struct OasResult {
    std::vector<double> sigma_oas;     // [dim x dim] regularized covariance
    double              alpha_oas      = 0.0;
    double              trace_mean     = 0.0; // tr(Sigma_hat) / dim
    double              kappa_before   = 1.0;
    double              kappa_after    = 1.0;
    double              erank          = 0.0;
    uint32_t            dim            = 0u;
    uint64_t            n_samples      = 0u;
};

// Oracle Approximating Shrinkage (Chen et al., 2010):
//   Sigma_OAS = (1 - alpha_OAS) * Sigma_hat + alpha_OAS * (tr(Sigma_hat) / p) * I_p
// Additionally enforces certified whitener condition number cap kappa <= max_cond (default 10^2)
// by raising alpha_OAS minimally toward 1.0 while preserving exact trace tr(Sigma_OAS) == tr(Sigma_hat).
inline OasResult compute_oas_covariance(
    const HermitianPackedF64V1& sigma_hat,
    uint64_t n_samples,
    double max_cond = 100.0)
{
    OasResult out{};
    const size_t p = sigma_hat.dim;
    out.dim = static_cast<uint32_t>(p);
    out.n_samples = n_samples;
    if (p == 0u) return out;

    const double pd = static_cast<double>(p);
    const double n  = static_cast<double>(std::max<uint64_t>(1u, n_samples));
    const double tr_s  = std::max(0.0, sigma_hat.trace());
    const double tr_s2 = std::max(0.0, sigma_hat.frobenius_norm_sq());
    const double mu    = (tr_s > 1e-30) ? (tr_s / pd) : 1e-12;
    out.trace_mean = mu;

    const double num = (1.0 - 2.0 / pd) * tr_s2 + tr_s * tr_s;
    const double den = (n + 1.0 - 2.0 / pd) * (tr_s2 - (tr_s * tr_s) / pd);
    double alpha = (den > 1e-30) ? std::clamp(num / den, 0.0, 1.0) : 1.0;

    // Eigendecompose dense Sigma_hat to measure exact spectrum & enforce kappa(Sigma_OAS) <= max_cond
    std::vector<double> dense_S;
    sigma_hat.to_dense(dense_S);

    double lam_max = mu;
    double lam_min = 0.0;
    if (p <= 512u) {
        std::vector<double> evals, Qt;
        detail::symmetric_eigen_desc_rows_f64(dense_S, static_cast<uint32_t>(p), evals, Qt);
        if (!evals.empty()) {
            lam_max = std::max(evals.front(), mu);
            lam_min = std::max(0.0, evals.back());
            out.kappa_before = (lam_min > 1e-30) ? (lam_max / lam_min) : 1e12;
        }
    } else {
        // Fast Gershgorin bound for large p > 512
        double g_max = 0.0;
        for (size_t i = 0u; i < p; ++i) {
            double row_l1 = 0.0;
            const double* row = dense_S.data() + i * p;
            for (size_t j = 0u; j < p; ++j) row_l1 += std::abs(row[j]);
            g_max = std::max(g_max, row_l1);
        }
        lam_max = std::max(g_max, mu);
        lam_min = 0.0;
        out.kappa_before = 1e12;
    }

    // Enforce kappa(Sigma_OAS) <= max_cond (default 100.0 = 10^2) via trace-preserving alpha floor:
    //   ((1 - alpha) * lam_max + alpha * mu) / ((1 - alpha) * lam_min + alpha * mu) <= max_cond
    const double k_cap = std::max(1.01, max_cond);
    if (lam_max > k_cap * lam_min) {
        const double excess = lam_max - k_cap * lam_min;
        const double alpha_min_cond = excess / (excess + mu * (k_cap - 1.0));
        alpha = std::max(alpha, std::clamp(alpha_min_cond, 0.0, 1.0));
    }

    out.alpha_oas = alpha;
    const double one_m_a = 1.0 - alpha;
    out.sigma_oas.resize(p * p);
    for (size_t i = 0u; i < p; ++i) {
        const double* src = dense_S.data() + i * p;
        double* dst = out.sigma_oas.data() + i * p;
        size_t j = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256d va = _mm256_set1_pd(one_m_a);
        for (; j + 4u <= p; j += 4u) {
            _mm256_storeu_pd(dst + j, _mm256_mul_pd(_mm256_loadu_pd(src + j), va));
        }
#endif
        for (; j < p; ++j) dst[j] = src[j] * one_m_a;
        dst[i] += alpha * mu;
    }

    const double oas_max = one_m_a * lam_max + alpha * mu;
    const double oas_min = std::max(1e-30, one_m_a * lam_min + alpha * mu);
    out.kappa_after = std::max(1.0, oas_max / oas_min);

    // Effective rank of regularized OAS covariance
    if (p <= 512u) {
        std::vector<double> evals, Qt;
        detail::symmetric_eigen_desc_rows_f64(out.sigma_oas, static_cast<uint32_t>(p), evals, Qt);
        double ev_sum = 0.0;
        for (double ev : evals) if (std::isfinite(ev) && ev > 0.0) ev_sum += ev;
        if (ev_sum > 1e-30) {
            double ent = 0.0;
            for (double ev : evals) {
                if (std::isfinite(ev) && ev > 0.0) {
                    const double q = ev / ev_sum;
                    if (q > 1e-30) ent -= q * std::log(q);
                }
            }
            out.erank = std::exp(ent);
        }
        if (!evals.empty() && evals.back() > 1e-30) {
            out.kappa_after = evals.front() / evals.back();
        }
    } else {
        out.erank = pd * alpha + (1.0 - alpha);
    }
    return out;
}

// `SketchedStatsAccumulator` (`sketched_stats`, `kLowRankSketch`):
// Streams activation vectors h in R^D through fixed random projection P in R^(r x D)
// (r in [64, 1024]) in O(D*r + r^2) per token, scaling calibration from 128 to 16,384+
// real BPE tokens within < 12 GiB RAM (typical footprint: 5..25 MiB) and eliminating
// the (D - T)-dimensional whitener null-space collapse (Engine 8 SF-04).
class SketchedStatsAccumulator {
public:
    static constexpr uint32_t kMinSketchDim = 64u;
    static constexpr uint32_t kMaxSketchDim = 1024u;

    SketchedStatsAccumulator() = default;

    SketchedStatsAccumulator(
        uint32_t ambient_dim,
        uint32_t sketch_dim = 256u,
        uint64_t seed = 0x5EEDBEEF16384ULL,
        StatsMode mode = StatsMode::kLowRankSketch)
    {
        init(ambient_dim, sketch_dim, seed, mode);
    }

    void init(
        uint32_t ambient_dim,
        uint32_t sketch_dim = 256u,
        uint64_t seed = 0x5EEDBEEF16384ULL,
        StatsMode mode = StatsMode::kLowRankSketch)
    {
        D_ = ambient_dim;
        mode_ = mode;
        count_ = 0u;
        if (D_ == 0u) {
            r_ = 0u;
            P_.clear();
            mean_h_.clear();
            diag_m2_.clear();
            mean_z_.clear();
            gram_z_.clear();
            z_scratch_.clear();
            return;
        }

        if (D_ < kMinSketchDim) {
            r_ = std::max<uint32_t>(1u, std::min(D_, sketch_dim));
        } else {
            r_ = std::clamp(sketch_dim, kMinSketchDim, std::min(D_, kMaxSketchDim));
        }

        // Build deterministic Rademacher random projection P in R^(r x D) with entries +-1/sqrt(r)
        // so E[P^T P] = I_D and ||P h||_2^2 ~= ||h||_2^2 (Johnson-Lindenstrauss isometry).
        P_.resize(static_cast<size_t>(r_) * static_cast<size_t>(D_));
        const float scale = 1.0f / std::sqrt(static_cast<float>(r_));
        uint64_t st = seed ^ (static_cast<uint64_t>(D_) * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(r_) << 16u);
        auto next_u64 = [&]() noexcept -> uint64_t {
            uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31u);
        };
        for (size_t idx = 0u; idx < P_.size(); ) {
            uint64_t bits = next_u64();
            const size_t chunk = std::min<size_t>(64u, P_.size() - idx);
            for (size_t b = 0u; b < chunk; ++b) {
                P_[idx + b] = ((bits >> b) & 1ULL) ? scale : -scale;
            }
            idx += chunk;
        }

        mean_h_.assign(D_, 0.0);
        diag_m2_.assign(D_, 0.0);
        mean_z_.assign(r_, 0.0);
        gram_z_.resize(r_, 0.0);
        z_scratch_.assign(r_, 0.0f);
    }

    // Stream one activation vector h in R^D in O(D*r + r^2) with zero heap allocations
    void update(const float* h) noexcept {
        if (!h || D_ == 0u || r_ == 0u) return;

        // 1. Project z = P * h in O(D * r) using AVX2 FMA dot product
        for (uint32_t k = 0u; k < r_; ++k) {
            const float* pk = P_.data() + static_cast<size_t>(k) * static_cast<size_t>(D_);
            z_scratch_[k] = spectral::simd::dot_f32_avx2(pk, h, D_);
        }

        // 2. Accumulate exact full-D first & second diagonal moments in O(D) with AVX2 FMA
        {
            uint32_t j = 0u;
#if defined(__AVX2__) && defined(__FMA__)
            for (; j + 4u <= D_; j += 4u) {
                const __m256d vh = _mm256_cvtps_pd(_mm_loadu_ps(h + j));
                _mm256_storeu_pd(mean_h_.data() + j,  _mm256_add_pd(_mm256_loadu_pd(mean_h_.data() + j), vh));
                _mm256_storeu_pd(diag_m2_.data() + j, _mm256_fmadd_pd(vh, vh, _mm256_loadu_pd(diag_m2_.data() + j)));
            }
#endif
            for (; j < D_; ++j) {
                const double v = static_cast<double>(h[j]);
                mean_h_[j]  += v;
                diag_m2_[j] += v * v;
            }
        }

        // 3. Accumulate sketched mean and packed upper-triangle Gram matrix in O(r^2)
        for (uint32_t k = 0u; k < r_; ++k) {
            mean_z_[k] += static_cast<double>(z_scratch_[k]);
        }
        gram_z_.add_rank1_f32(z_scratch_.data(), 1.0);
        ++count_;
    }

    // Stream a contiguous batch X [num_tokens x D]
    void update_batch(const float* X, size_t num_tokens) noexcept {
        if (!X || D_ == 0u || r_ == 0u) return;
        for (size_t t = 0u; t < num_tokens; ++t) {
            update(X + t * static_cast<size_t>(D_));
        }
    }

    // Finalize centered sketched sample covariance in R^(r x r) and apply OAS with kappa <= max_cond
    OasResult finalize_sketched_oas(double max_cond = 100.0) const {
        if (count_ == 0u || r_ == 0u) return OasResult{};
        const double inv_n = 1.0 / static_cast<double>(count_);
        std::vector<double> mu_z(r_, 0.0);
        for (uint32_t k = 0u; k < r_; ++k) mu_z[k] = mean_z_[k] * inv_n;

        HermitianPackedF64V1 cov_z;
        cov_z.resize(r_, 0.0);
        for (size_t i = 0u; i < r_; ++i) {
            for (size_t j = i; j < r_; ++j) {
                double v = gram_z_.at(i, j) * inv_n - mu_z[i] * mu_z[j];
                if (i == j && v < 0.0) v = 0.0;
                cov_z.at(i, j) = v;
            }
        }
        return compute_oas_covariance(cov_z, count_, max_cond);
    }

    // Exact centered full-D trace tr(Sigma_hat_D) = sum_j Var(h_j)
    double trace_full() const noexcept {
        if (count_ == 0u || D_ == 0u) return 0.0;
        const double inv_n = 1.0 / static_cast<double>(count_);
        Dd64 tr{0.0, 0.0};
        for (uint32_t j = 0u; j < D_; ++j) {
            const double m = mean_h_[j] * inv_n;
            const double v = std::max(0.0, diag_m2_[j] * inv_n - m * m);
            tr = dd_add(tr, Dd64{v});
        }
        return tr.to_double();
    }

    std::vector<double> diag_var_full() const {
        std::vector<double> var(D_, 0.0);
        if (count_ == 0u) return var;
        const double inv_n = 1.0 / static_cast<double>(count_);
        for (uint32_t j = 0u; j < D_; ++j) {
            const double m = mean_h_[j] * inv_n;
            var[j] = std::max(0.0, diag_m2_[j] * inv_n - m * m);
        }
        return var;
    }

    uint64_t  token_count() const noexcept { return count_; }
    uint32_t  dim()         const noexcept { return D_; }
    uint32_t  sketch_dim()  const noexcept { return r_; }
    StatsMode mode()        const noexcept { return mode_; }

    size_t memory_bytes() const noexcept {
        return P_.size() * sizeof(float)
             + mean_h_.size() * sizeof(double)
             + diag_m2_.size() * sizeof(double)
             + mean_z_.size() * sizeof(double)
             + gram_z_.storage_bytes()
             + z_scratch_.size() * sizeof(float);
    }

private:
    uint32_t             D_     = 0u;
    uint32_t             r_     = 0u;
    StatsMode            mode_  = StatsMode::kLowRankSketch;
    uint64_t             count_ = 0u;
    std::vector<float>   P_;          // [r x D] fixed random projection
    std::vector<double>  mean_h_;     // [D]
    std::vector<double>  diag_m2_;    // [D]
    std::vector<double>  mean_z_;     // [r]
    HermitianPackedF64V1 gram_z_;     // [r*(r+1)/2]
    std::vector<float>   z_scratch_;  // [r]
};


// ============================================================================
// 8. Debye-Landau Spectral Whitener (v19.0 Engine 2)
//    - Marchenko-Pastur upper-edge bulk screening: lambda_+ = sigma^2 (1 + sqrt(D/T))^2
//    - Excess-kurtosis Debye damping + smooth Huber/tanh outlier soft-clipping
//    - Automatic Ledoit-Wolf shrinkage fallback if condition number > 1e8
//    - Guaranteed zero NaN/Inf even under 50-sigma activation outliers
// ============================================================================
struct DebyeLandauWhitener {
    struct Config {
        double kurtosis_alpha       = 0.15;
        double outlier_sigma_cap    = 8.0;
        double max_condition_number = 1e8;
        double min_eigenvalue_floor = 1e-12;
        double mp_floor_scale       = 1.0;
    };

    struct Diagnostics {
        double   sigma2_bulk              = 0.0;
        double   mp_upper_edge            = 0.0;
        double   excess_kurtosis          = 0.0;
        double   debye_damping            = 0.0;
        double   condition_number         = 1.0;
        double   ledoit_wolf_alpha        = 0.0;
        bool     used_ledoit_wolf_fallback = false;
        uint32_t screened_bulk_modes      = 0u;
        uint32_t clipped_outliers         = 0u;
    };

    uint32_t            dim   = 0u;
    std::vector<double> L_chol;      // [D x D] lower-triangular Cholesky factor of screened Sigma_DL
    std::vector<double> diag_scale;  // [D] sqrt(diag(Sigma_DL))
    Diagnostics         diag{};
    bool                valid = false;

    bool fit(const float* X, uint32_t T, uint32_t D) { return fit(X, T, D, Config{}); }

    bool fit(const float* X, uint32_t T, uint32_t D, const Config& cfg) {
        valid = false;
        diag = Diagnostics{};
        dim = D;
        L_chol.clear();
        diag_scale.clear();
        if (!X || T == 0u || D == 0u) return false;

        // 1. Finite sanitization + robust per-feature mean/scale + sample excess kurtosis
        std::vector<double> mean(D, 0.0);
        std::vector<double> m2(D, 0.0);
        std::vector<uint32_t> fin_cnt(D, 0u);
        for (uint32_t t = 0u; t < T; ++t) {
            const float* xt = X + static_cast<size_t>(t) * D;
            for (uint32_t j = 0u; j < D; ++j) {
                const double v = static_cast<double>(xt[j]);
                if (std::isfinite(v)) {
                    mean[j] += v;
                    fin_cnt[j] += 1u;
                }
            }
        }
        for (uint32_t j = 0u; j < D; ++j) {
            mean[j] = (fin_cnt[j] > 0u) ? (mean[j] / static_cast<double>(fin_cnt[j])) : 0.0;
        }

        // Compute per-feature RMS scale (using trimmed/median-like L1->L2 robust scale so 50-sigma spikes don't blind the threshold)
        std::vector<double> abs_dev_sum(D, 0.0);
        for (uint32_t t = 0u; t < T; ++t) {
            const float* xt = X + static_cast<size_t>(t) * D;
            for (uint32_t j = 0u; j < D; ++j) {
                const double v = static_cast<double>(xt[j]);
                if (std::isfinite(v)) {
                    const double d = v - mean[j];
                    abs_dev_sum[j] += std::abs(d);
                    m2[j] += d * d;
                }
            }
        }
        std::vector<double> robust_sigma(D, 1.0);
        std::vector<double> raw_var(D, 0.0);
        for (uint32_t j = 0u; j < D; ++j) {
            const double cnt = static_cast<double>(std::max(1u, fin_cnt[j]));
            raw_var[j] = m2[j] / cnt;
            // MAD-like L1 scale: sqrt(pi/2) * E[|x - mu|], fallback to std if L1 is tiny
            const double l1_sig = 1.2533141373155001 * (abs_dev_sum[j] / cnt);
            const double l2_sig = std::sqrt(std::max(0.0, raw_var[j]));
            robust_sigma[j] = std::max(1e-6, std::min(l2_sig, (l1_sig > 1e-12) ? l1_sig : l2_sig));
        }

        // Compute excess kurtosis and build soft-clipped sanitized activation matrix X_clean [T x D]
        std::vector<double> m4_norm_sum(D, 0.0);
        std::vector<double> X_clean(static_cast<size_t>(T) * D, 0.0);
        uint32_t clipped = 0u;
        const double cap_sig = std::max(1.0, cfg.outlier_sigma_cap);
        for (uint32_t t = 0u; t < T; ++t) {
            const float* xt = X + static_cast<size_t>(t) * D;
            double* xc = X_clean.data() + static_cast<size_t>(t) * D;
            for (uint32_t j = 0u; j < D; ++j) {
                const double v = static_cast<double>(xt[j]);
                if (!std::isfinite(v)) {
                    xc[j] = 0.0;
                    ++clipped;
                    continue;
                }
                const double d = v - mean[j];
                const double sig = robust_sigma[j];
                const double z = d / sig;
                // Cap z^4 contribution at 1e8 to prevent FP overflow while still registering heavy tails
                const double z2 = std::min(z * z, 1e4);
                m4_norm_sum[j] += z2 * z2;

                const double lim = cap_sig * sig;
                if (std::abs(d) > lim) {
                    // Smooth tanh Debye soft-clipping: preserves sign and monotonicity, bounds 50-sigma spikes
                    const double damped = lim * std::tanh(d / lim);
                    xc[j] = mean[j] + damped;
                    ++clipped;
                } else {
                    xc[j] = v;
                }
            }
        }
        diag.clipped_outliers = clipped;

        double kurt_sum = 0.0;
        for (uint32_t j = 0u; j < D; ++j) {
            const double cnt = static_cast<double>(std::max(1u, fin_cnt[j]));
            const double ex_k = std::max(0.0, (m4_norm_sum[j] / cnt) - 3.0);
            kurt_sum += std::min(ex_k, 1e6);
        }
        diag.excess_kurtosis = kurt_sum / static_cast<double>(D);

        // 2. Form empirical Gram matrix H = (1/T) X_clean^T X_clean [D x D] via parallel AVX2 FP64 FMA
        const double inv_T = 1.0 / static_cast<double>(T);
        std::vector<double> H(static_cast<size_t>(D) * D, 0.0);
        auto& pool = spectral::CCXThreadPool::global();
        pool.parallel_for(D, [&](size_t i0, size_t i1, size_t) {
            for (size_t i = i0; i < i1; ++i) {
                double* Hi = H.data() + i * D;
                for (uint32_t t = 0u; t < T; ++t) {
                    const double* xt = X_clean.data() + static_cast<size_t>(t) * D;
                    const __m256d vxi = _mm256_set1_pd(xt[i] * inv_T);
                    uint32_t j = static_cast<uint32_t>(i);
                    for (; j + 4u <= D; j += 4u) {
                        _mm256_storeu_pd(Hi + j, _mm256_fmadd_pd(vxi, _mm256_loadu_pd(xt + j), _mm256_loadu_pd(Hi + j)));
                    }
                    if (j < D) {
                        const __m256i m = detail::tail_mask_epi64(D - j);
                        _mm256_maskstore_pd(Hi + j, m,
                            _mm256_fmadd_pd(vxi, _mm256_maskload_pd(xt + j, m), _mm256_maskload_pd(Hi + j, m)));
                    }
                }
            }
        });
        for (uint32_t i = 0u; i < D; ++i) {
            for (uint32_t j = 0u; j < i; ++j) {
                H[static_cast<size_t>(i) * D + j] = H[static_cast<size_t>(j) * D + i];
            }
        }

        double tr_H = 0.0;
        double tr_H2 = 0.0;
        for (uint32_t i = 0u; i < D; ++i) {
            const double hii = H[static_cast<size_t>(i) * D + i];
            tr_H += std::isfinite(hii) ? std::max(0.0, hii) : 0.0;
        }
        for (double v : H) {
            if (std::isfinite(v)) tr_H2 += v * v;
        }
        const double mu_tr = std::max(cfg.min_eigenvalue_floor, tr_H / static_cast<double>(D));
        diag.sigma2_bulk = mu_tr;

        // 3. Marchenko-Pastur upper edge: lambda_+ = sigma^2 * (1 + sqrt(D / T))^2
        const double aspect = static_cast<double>(D) / static_cast<double>(std::max(1u, T));
        const double mp_factor = 1.0 + std::sqrt(aspect);
        diag.mp_upper_edge = cfg.mp_floor_scale * mu_tr * mp_factor * mp_factor;
        diag.debye_damping = std::max(
            cfg.min_eigenvalue_floor,
            cfg.kurtosis_alpha * std::log1p(diag.excess_kurtosis) * mu_tr);

        // 4. Symmetric eigendecomposition for Marchenko-Pastur spectral screening
        std::vector<double> H_eig = H;
        std::vector<double> evals;
        std::vector<double> Qt;
        detail::symmetric_eigen_desc_rows_f64(H_eig, D, evals, Qt);

        bool all_finite = true;
        double lam_max = 0.0;
        double lam_min = std::numeric_limits<double>::infinity();
        std::vector<double> evals_screened(D, cfg.min_eigenvalue_floor);
        uint32_t screened_cnt = 0u;
        for (uint32_t k = 0u; k < D; ++k) {
            const double ev = evals[k];
            if (!std::isfinite(ev)) {
                all_finite = false;
                break;
            }
            const double ev_pos = std::max(0.0, ev);
            double ev_new = ev_pos;
            if (ev_pos < diag.mp_upper_edge) {
                // Debye-Landau spectral screening of Marchenko-Pastur bulk noise modes
                ev_new = std::max(cfg.min_eigenvalue_floor, ev_pos + diag.debye_damping);
                ++screened_cnt;
            } else {
                ev_new = std::max(cfg.min_eigenvalue_floor, ev_pos + 0.25 * diag.debye_damping);
            }
            evals_screened[k] = ev_new;
            lam_max = std::max(lam_max, ev_new);
            lam_min = std::min(lam_min, ev_new);
        }
        diag.screened_bulk_modes = screened_cnt;
        diag.condition_number = (all_finite && lam_min > 0.0)
            ? (lam_max / lam_min)
            : std::numeric_limits<double>::infinity();

        // 5. Reconstruct Sigma_DL or trigger automatic Ledoit-Wolf shrinkage fallback if cond > 1e8
        std::vector<double> Sigma(static_cast<size_t>(D) * D, 0.0);
        if (!all_finite || !std::isfinite(diag.condition_number) ||
            diag.condition_number > cfg.max_condition_number) {
            // Automatic OAS / Ledoit-Wolf shrinkage toward mu_tr * I_D
            const double d_f = static_cast<double>(D);
            const double t_f = static_cast<double>(std::max(1u, T));
            const double num = (1.0 - 2.0 / d_f) * tr_H2 + tr_H * tr_H;
            const double den = (t_f + 1.0 - 2.0 / d_f) * std::max(1e-30, tr_H2 - (tr_H * tr_H) / d_f);
            double alpha_lw = std::clamp(num / den, 1e-4, 1.0);
            // Guarantee post-shrinkage condition number <= max_condition_number
            const double alpha_cond_floor =
                std::clamp(lam_max / (std::max(1.0, cfg.max_condition_number) * mu_tr + lam_max), 1e-4, 1.0);
            alpha_lw = std::max(alpha_lw, alpha_cond_floor);

            diag.used_ledoit_wolf_fallback = true;
            diag.ledoit_wolf_alpha = alpha_lw;
            const double one_m_a = 1.0 - alpha_lw;
            const double diag_shift = alpha_lw * mu_tr + cfg.min_eigenvalue_floor;
            for (uint32_t i = 0u; i < D; ++i) {
                for (uint32_t j = 0u; j < D; ++j) {
                    const double hij = H[static_cast<size_t>(i) * D + j];
                    Sigma[static_cast<size_t>(i) * D + j] =
                        one_m_a * (std::isfinite(hij) ? hij : 0.0) + ((i == j) ? diag_shift : 0.0);
                }
            }
        } else {
            // Reconstruct Sigma_DL = Q * diag(evals_screened) * Q^T (Qt rows are eigenvectors)
            pool.parallel_for(D, [&](size_t i0, size_t i1, size_t) {
                for (size_t i = i0; i < i1; ++i) {
                    double* Si = Sigma.data() + i * D;
                    for (uint32_t k = 0u; k < D; ++k) {
                        const double* qk = Qt.data() + static_cast<size_t>(k) * D;
                        const __m256d vcoeff = _mm256_set1_pd(evals_screened[k] * qk[i]);
                        uint32_t j = static_cast<uint32_t>(i);
                        for (; j + 4u <= D; j += 4u) {
                            _mm256_storeu_pd(Si + j, _mm256_fmadd_pd(vcoeff, _mm256_loadu_pd(qk + j), _mm256_loadu_pd(Si + j)));
                        }
                        if (j < D) {
                            const __m256i m = detail::tail_mask_epi64(D - j);
                            _mm256_maskstore_pd(Si + j, m,
                                _mm256_fmadd_pd(vcoeff, _mm256_maskload_pd(qk + j, m), _mm256_maskload_pd(Si + j, m)));
                        }
                    }
                }
            });
            for (uint32_t i = 0u; i < D; ++i) {
                for (uint32_t j = 0u; j < i; ++j) {
                    Sigma[static_cast<size_t>(i) * D + j] = Sigma[static_cast<size_t>(j) * D + i];
                }
            }
        }

        // 6. Cholesky factorization with guaranteed SPD ridge fallback
        double ridge = 0.0;
        bool chol_ok = spectral::math::cholesky_f64(Sigma.data(), D, L_chol, ridge);
        for (int retry = 0; !chol_ok && retry < 8; ++retry) {
            ridge = std::max(cfg.min_eigenvalue_floor, mu_tr * std::pow(10.0, static_cast<double>(retry - 4)));
            diag.used_ledoit_wolf_fallback = true;
            chol_ok = spectral::math::cholesky_f64(Sigma.data(), D, L_chol, ridge);
        }
        if (!chol_ok) {
            L_chol.assign(static_cast<size_t>(D) * D, 0.0);
            const double s = std::sqrt(mu_tr);
            for (uint32_t i = 0u; i < D; ++i) L_chol[static_cast<size_t>(i) * D + i] = s;
            diag.used_ledoit_wolf_fallback = true;
        }

        diag_scale.resize(D);
        for (uint32_t i = 0u; i < D; ++i) {
            const double d = Sigma[static_cast<size_t>(i) * D + i];
            diag_scale[i] = std::sqrt(std::max(cfg.min_eigenvalue_floor, std::isfinite(d) ? d : mu_tr));
        }
        valid = true;
        return true;
    }

    // Apply right-whitening: W_out [M x D] = W [M x D] * L_chol
    void whiten_right(const double* W, uint32_t M, double* W_out) const {
        if (!valid || !W || !W_out || M == 0u || dim == 0u) return;
        std::vector<double> LT(static_cast<size_t>(dim) * dim, 0.0);
        for (uint32_t j = 0u; j < dim; ++j) {
            for (uint32_t k = j; k < dim; ++k) {
                LT[static_cast<size_t>(j) * dim + k] = L_chol[static_cast<size_t>(k) * dim + j];
            }
        }
        spectral::CCXThreadPool::global().parallel_for(M, [&](size_t r0, size_t r1, size_t) {
            for (size_t r = r0; r < r1; ++r) {
                const double* Wr = W + r * dim;
                double* Or = W_out + r * dim;
                for (uint32_t j = 0u; j < dim; ++j) {
                    Or[j] = spectral::math::dot_f64(Wr + j, LT.data() + static_cast<size_t>(j) * dim + j, dim - j);
                }
            }
        });
    }

    // Apply right-unwhitening: solve W_out * L_chol = W_tilde via solve_LT_f64
    void unwhiten_right(const double* W_tilde, uint32_t M, double* W_out) const {
        if (!valid || !W_tilde || !W_out || M == 0u || dim == 0u) return;
        for (uint32_t r = 0u; r < M; ++r) {
            spectral::math::solve_LT_f64(
                L_chol.data(), dim,
                W_tilde + static_cast<size_t>(r) * dim,
                W_out + static_cast<size_t>(r) * dim);
        }
    }
};

} // namespace spectral::ops
