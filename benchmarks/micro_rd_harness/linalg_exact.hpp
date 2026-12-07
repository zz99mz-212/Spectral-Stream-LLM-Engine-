#pragma once
// Double-precision numerical linear algebra facade for micro R-D experiments.
// Reuses Tier-0 canonical primitives from `spectral/kernels/avx2_primitives.hpp`
// and `spectral/math/spectral_linalg.hpp` (zero stack-spill tmp[8], zero
// -Werror=aggressive-loop-optimizations warnings under GCC -O3 -Werror).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "spectral/kernels/avx2_primitives.hpp"
#include "spectral/math/spectral_linalg.hpp"
#include "spectral/ops/spectral_linear_op.hpp"

namespace micro_rd {

inline double dot_f64(const double* a, const double* b, size_t n) noexcept {
    if (!a || !b || n == 0u) return 0.0;
    return spectral::math::dot_f64(a, b, n);
}

inline float dot_f32(const float* a, const float* b, size_t n) noexcept {
    if (!a || !b || n == 0u) return 0.0f;
    return spectral::simd::dot_f32_avx2(a, b, n);
}

// Exact symmetric eigendecomposition A = Q * diag(evals) * Q^T via Tier-0 Householder + Implicit QL.
inline void symmetric_eigen_desc(std::vector<double>& A, size_t n, std::vector<double>& evals) {
    spectral::math::symmetric_eigen_desc(A, n, evals);
}

struct ExactSvd {
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0; // min(M, N)
    // U stored as [K x M] row-major (row k is left singular vector u_k of length M)
    // V stored as [K x N] row-major (row k is right singular vector v_k of length N)
    std::vector<double> S;
    std::vector<double> U_rows;
    std::vector<double> V_rows;
};

// Exact double-precision thin SVD of W [M x N] row-major (AVX2 FMA + CCXThreadPool via fast_thin_svd_f64)
inline ExactSvd compute_exact_svd(const double* W, uint32_t M, uint32_t N, uint32_t max_vecs = 0) {
    ExactSvd svd;
    auto fast = spectral::ops::detail::fast_thin_svd_f64(W, M, N, max_vecs);
    svd.M = fast.M;
    svd.N = fast.N;
    svd.K = fast.K;
    svd.S = std::move(fast.S);
    svd.U_rows = std::move(fast.U_rows);
    svd.V_rows = std::move(fast.V_rows);
    return svd;
}

// Exact Cholesky decomposition H = L * L^T (lower triangular L [n x n] row-major)
inline std::vector<double> cholesky_lower(const std::vector<double>& H, size_t n, double ridge_rel = 1e-5) {
    if (n == 0u) return {};
    double tr = 0.0;
    for (size_t i = 0; i < n; ++i) tr += H[i * n + i];
    const double ridge = std::max(1e-12, (tr / static_cast<double>(n)) * ridge_rel);

    std::vector<double> L;
    if (spectral::math::cholesky_f64(H.data(), static_cast<uint32_t>(n), L, ridge)) {
        return L;
    }
    // Safe fallback with clamped diagonal if H is numerically indefinite
    L.assign(n * n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double s = H[i * n + j] + (i == j ? ridge : 0.0);
            for (size_t k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                L[i * n + j] = std::sqrt(std::max(s, 1e-14));
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    return L;
}

// Solve L^T * y = b for upper-triangular L^T (given lower-triangular L [n x n])
inline void solve_LT(const std::vector<double>& L, size_t n, const double* b, double* y) noexcept {
    if (n == 0u || !b || !y) return;
    spectral::math::solve_LT_f64(L.data(), static_cast<uint32_t>(n), b, y);
}

inline double reverse_waterfill_bpw(const std::vector<double>& S, uint32_t M, uint32_t N, double target_rel_mse) {
    return spectral::math::reverse_water_filling_bpw(S, M, N, target_rel_mse);
}

struct SpectralDiagnostics {
    double   frob_energy          = 0.0;
    double   effective_rank       = 0.0;
    double   stable_rank          = 0.0;
    double   mp_edge              = 0.0;
    double   above_mp_energy_frac = 0.0;
    uint32_t rank_for_968_cos     = 0;
    double   r_wf_968_bpw         = 0.0;
};

inline SpectralDiagnostics analyze_spectrum(const std::vector<double>& S, uint32_t M, uint32_t N) {
    const auto mp = spectral::math::marchenko_pastur_stats(S, M, N);
    SpectralDiagnostics d{};
    d.frob_energy          = mp.frob_energy;
    d.effective_rank       = mp.effective_rank;
    d.stable_rank          = mp.stable_rank;
    d.mp_edge              = mp.mp_edge;
    d.above_mp_energy_frac = mp.above_mp_energy_frac;
    d.rank_for_968_cos     = mp.rank_for_968_cos;
    d.r_wf_968_bpw         = mp.r_wf_968_bpw;
    return d;
}

} // namespace micro_rd
