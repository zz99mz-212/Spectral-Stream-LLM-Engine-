#pragma once
// Spectral-Stream-CPP v12.0: Tier-0 Exact Double-Precision Linear Algebra & RMT Oracle
//
// Provides production-grade numerical linear algebra shared between all solvers and harnesses:
//   - Exact f64 Householder+QL symmetric eigensolver (`symmetric_eigen_desc`, < 1e-13 ortho)
//   - Exact f64 Householder Bidiagonalization + Golub-Kahan QR thin SVD (`svd_thin_f64`, < 1e-13 ortho)
//   - Exact Cholesky (`cholesky_f64`, `cholesky_solve_f64`) & 80/20 CV Tikhonov Gram (`tikhonov_gram_f64`)
//   - Exact O(T^2 F + T^3) `WoodburyWhitener` for H_lambda^{+/-1/2} when T < F
//   - Matrix-free degree-24 `chebyshev_apply_h_sqrt` & `lobpcg_top_r` when T >= F
//   - Guhr / Gavish-Donoho optimal RMT shrinkage (`optimal_rmt_shrink_sv`)
//   - Marchenko-Pastur diagnostics (`marchenko_pastur_stats`), Reverse Water-Filling (`reverse_water_filling_bpw`),
//     and Gaussian O-Information + Effective Dimensionality (`compute_o_information_and_deff`).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace spectral::math {

inline double dot_f64(const double* a, const double* b, size_t n) noexcept {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    __m256d acc2 = _mm256_setzero_pd();
    __m256d acc3 = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i),      _mm256_loadu_pd(b + i),      acc0);
        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4),  _mm256_loadu_pd(b + i + 4),  acc1);
        acc2 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 8),  _mm256_loadu_pd(b + i + 8),  acc2);
        acc3 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 12), _mm256_loadu_pd(b + i + 12), acc3);
    }
    acc0 = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
    for (; i + 4 <= n; i += 4) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
    }
    const __m128d lo = _mm256_castpd256_pd128(acc0);
    const __m128d hi = _mm256_extractf128_pd(acc0, 1);
    const __m128d s1 = _mm_add_pd(lo, hi);
    const __m128d s2 = _mm_add_sd(s1, _mm_unpackhi_pd(s1, s1));
    double s = _mm_cvtsd_f64(s2);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

namespace detail {

inline double hsum256_pd(__m256d v) noexcept {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s1 = _mm_add_pd(lo, hi);
    const __m128d s2 = _mm_add_sd(s1, _mm_unpackhi_pd(s1, s1));
    return _mm_cvtsd_f64(s2);
}

// dst[k] += alpha * src[k]
inline void axpy_f64(double* dst, const double* src, double alpha, size_t n) noexcept {
    const __m256d va = _mm256_set1_pd(alpha);
    size_t k = 0;
    for (; k + 16 <= n; k += 16) {
        _mm256_storeu_pd(dst + k,      _mm256_fmadd_pd(va, _mm256_loadu_pd(src + k),      _mm256_loadu_pd(dst + k)));
        _mm256_storeu_pd(dst + k + 4,  _mm256_fmadd_pd(va, _mm256_loadu_pd(src + k + 4),  _mm256_loadu_pd(dst + k + 4)));
        _mm256_storeu_pd(dst + k + 8,  _mm256_fmadd_pd(va, _mm256_loadu_pd(src + k + 8),  _mm256_loadu_pd(dst + k + 8)));
        _mm256_storeu_pd(dst + k + 12, _mm256_fmadd_pd(va, _mm256_loadu_pd(src + k + 12), _mm256_loadu_pd(dst + k + 12)));
    }
    for (; k + 4 <= n; k += 4) {
        _mm256_storeu_pd(dst + k, _mm256_fmadd_pd(va, _mm256_loadu_pd(src + k), _mm256_loadu_pd(dst + k)));
    }
    for (; k < n; ++k) dst[k] += alpha * src[k];
}

// dst[k] -= alpha * src[k]
inline void fnmadd_axpy_f64(double* dst, const double* src, double alpha, size_t n) noexcept {
    const __m256d va = _mm256_set1_pd(alpha);
    size_t k = 0;
    for (; k + 16 <= n; k += 16) {
        _mm256_storeu_pd(dst + k,      _mm256_fnmadd_pd(va, _mm256_loadu_pd(src + k),      _mm256_loadu_pd(dst + k)));
        _mm256_storeu_pd(dst + k + 4,  _mm256_fnmadd_pd(va, _mm256_loadu_pd(src + k + 4),  _mm256_loadu_pd(dst + k + 4)));
        _mm256_storeu_pd(dst + k + 8,  _mm256_fnmadd_pd(va, _mm256_loadu_pd(src + k + 8),  _mm256_loadu_pd(dst + k + 8)));
        _mm256_storeu_pd(dst + k + 12, _mm256_fnmadd_pd(va, _mm256_loadu_pd(src + k + 12), _mm256_loadu_pd(dst + k + 12)));
    }
    for (; k + 4 <= n; k += 4) {
        _mm256_storeu_pd(dst + k, _mm256_fnmadd_pd(va, _mm256_loadu_pd(src + k), _mm256_loadu_pd(dst + k)));
    }
    for (; k < n; ++k) dst[k] -= alpha * src[k];
}

// Fused symmetric lower-triangle matvec row:
//   for k in [0, j): e[k] += Aj[k] * uj;  s += Aj[k] * u[k];
//   returns s + Aj[j] * uj
inline double sym_mv_row_f64(
    const double* Aj, const double* u, double* e, double uj, size_t j) noexcept
{
    const __m256d vuj = _mm256_set1_pd(uj);
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    size_t k = 0;
    for (; k + 8 <= j; k += 8) {
        const __m256d a0 = _mm256_loadu_pd(Aj + k);
        const __m256d a1 = _mm256_loadu_pd(Aj + k + 4);
        const __m256d u0 = _mm256_loadu_pd(u + k);
        const __m256d u1 = _mm256_loadu_pd(u + k + 4);
        const __m256d e0 = _mm256_loadu_pd(e + k);
        const __m256d e1 = _mm256_loadu_pd(e + k + 4);
        acc0 = _mm256_fmadd_pd(a0, u0, acc0);
        acc1 = _mm256_fmadd_pd(a1, u1, acc1);
        _mm256_storeu_pd(e + k,     _mm256_fmadd_pd(a0, vuj, e0));
        _mm256_storeu_pd(e + k + 4, _mm256_fmadd_pd(a1, vuj, e1));
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    for (; k + 4 <= j; k += 4) {
        const __m256d a0 = _mm256_loadu_pd(Aj + k);
        const __m256d u0 = _mm256_loadu_pd(u + k);
        const __m256d e0 = _mm256_loadu_pd(e + k);
        acc0 = _mm256_fmadd_pd(a0, u0, acc0);
        _mm256_storeu_pd(e + k, _mm256_fmadd_pd(a0, vuj, e0));
    }
    double s = hsum256_pd(acc0);
    for (; k < j; ++k) {
        const double ak = Aj[k];
        s += ak * u[k];
        e[k] += ak * uj;
    }
    return s + Aj[j] * uj;
}

// Aj[k] -= fj * ep[k] + gj * Ai[k]  for k in [0, len)
inline void rank2_sub_f64(
    double* Aj, const double* ep, const double* Ai, double fj, double gj, size_t len) noexcept
{
    const __m256d vfj = _mm256_set1_pd(fj);
    const __m256d vgj = _mm256_set1_pd(gj);
    size_t k = 0;
    for (; k + 8 <= len; k += 8) {
        __m256d va0 = _mm256_loadu_pd(Aj + k);
        __m256d va1 = _mm256_loadu_pd(Aj + k + 4);
        va0 = _mm256_fnmadd_pd(vfj, _mm256_loadu_pd(ep + k),     va0);
        va1 = _mm256_fnmadd_pd(vfj, _mm256_loadu_pd(ep + k + 4), va1);
        va0 = _mm256_fnmadd_pd(vgj, _mm256_loadu_pd(Ai + k),     va0);
        va1 = _mm256_fnmadd_pd(vgj, _mm256_loadu_pd(Ai + k + 4), va1);
        _mm256_storeu_pd(Aj + k,     va0);
        _mm256_storeu_pd(Aj + k + 4, va1);
    }
    for (; k + 4 <= len; k += 4) {
        __m256d va0 = _mm256_loadu_pd(Aj + k);
        va0 = _mm256_fnmadd_pd(vfj, _mm256_loadu_pd(ep + k), va0);
        va0 = _mm256_fnmadd_pd(vgj, _mm256_loadu_pd(Ai + k), va0);
        _mm256_storeu_pd(Aj + k, va0);
    }
    for (; k < len; ++k) {
        Aj[k] -= (fj * ep[k] + gj * Ai[k]);
    }
}

// Contiguous row-major Givens rotation:
//   r_plus[k]  = c * r_plus[k]  + s * r_minus[k]
//   r_minus[k] = c * r_minus[k] - s * r_plus[k]
inline void givens_rotate_rows_f64(
    double* r_plus, double* r_minus, size_t n, double c, double s) noexcept
{
    const __m256d vc = _mm256_set1_pd(c);
    const __m256d vs = _mm256_set1_pd(s);
    size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        const __m256d p0 = _mm256_loadu_pd(r_plus  + k);
        const __m256d m0 = _mm256_loadu_pd(r_minus + k);
        const __m256d p1 = _mm256_loadu_pd(r_plus  + k + 4);
        const __m256d m1 = _mm256_loadu_pd(r_minus + k + 4);
        const __m256d np0 = _mm256_fmadd_pd(vs, m0, _mm256_mul_pd(vc, p0));
        const __m256d nm0 = _mm256_fmsub_pd(vc, m0, _mm256_mul_pd(vs, p0));
        const __m256d np1 = _mm256_fmadd_pd(vs, m1, _mm256_mul_pd(vc, p1));
        const __m256d nm1 = _mm256_fmsub_pd(vc, m1, _mm256_mul_pd(vs, p1));
        _mm256_storeu_pd(r_plus  + k,     np0);
        _mm256_storeu_pd(r_minus + k,     nm0);
        _mm256_storeu_pd(r_plus  + k + 4, np1);
        _mm256_storeu_pd(r_minus + k + 4, nm1);
    }
    for (; k + 4 <= n; k += 4) {
        const __m256d p0 = _mm256_loadu_pd(r_plus  + k);
        const __m256d m0 = _mm256_loadu_pd(r_minus + k);
        const __m256d np0 = _mm256_fmadd_pd(vs, m0, _mm256_mul_pd(vc, p0));
        const __m256d nm0 = _mm256_fmsub_pd(vc, m0, _mm256_mul_pd(vs, p0));
        _mm256_storeu_pd(r_plus  + k, np0);
        _mm256_storeu_pd(r_minus + k, nm0);
    }
    for (; k < n; ++k) {
        const double p = r_plus[k];
        const double m = r_minus[k];
        r_plus[k]  = c * p + s * m;
        r_minus[k] = c * m - s * p;
    }
}

// Cache-tiled transpose: dst [cols x rows] = src^T where src is [rows x cols]
inline void transpose_f64(const double* src, double* dst, size_t rows, size_t cols) noexcept {
    constexpr size_t B = 16;
    for (size_t r0 = 0; r0 < rows; r0 += B) {
        const size_t r1 = std::min(r0 + B, rows);
        for (size_t c0 = 0; c0 < cols; c0 += B) {
            const size_t c1 = std::min(c0 + B, cols);
            for (size_t r = r0; r < r1; ++r) {
                const double* sr = src + r * cols;
                for (size_t c = c0; c < c1; ++c) {
                    dst[c * rows + r] = sr[c];
                }
            }
        }
    }
}

} // namespace detail

inline double pythag_f64(double a, double b) noexcept {
    const double aa = std::abs(a);
    const double ab = std::abs(b);
    if (aa > ab) {
        const double r = ab / aa;
        return aa * std::sqrt(1.0 + r * r);
    }
    return (ab == 0.0) ? 0.0 : ab * std::sqrt(1.0 + (aa / ab) * (aa / ab));
}

// ============================================================================
// 1. Exact Symmetric Eigendecomposition (Householder TRED2 + Implicit QL TQL2)
// ============================================================================
// Input `A` is symmetric [n x n] row-major; overwritten with orthonormal eigenvectors
// (column k of Q is A[r * n + k]). `evals` sorted DESCENDING.
inline void symmetric_eigen_desc(std::vector<double>& A, size_t n, std::vector<double>& evals) {
    evals.assign(n, 0.0);
    if (n == 0) return;
    std::vector<double> e(n, 0.0);

    for (size_t i = n; i-- > 1; ) {
        const size_t l = i - 1;
        double h = 0.0, scale = 0.0;
        double* Ai = A.data() + i * n;
        if (l > 0) {
            for (size_t k = 0; k <= l; ++k) scale += std::abs(Ai[k]);
            if (scale == 0.0) {
                e[i] = Ai[l];
            } else {
                const double inv_scale = 1.0 / scale;
                for (size_t k = 0; k <= l; ++k) Ai[k] *= inv_scale;
                h = dot_f64(Ai, Ai, l + 1);
                const double f = Ai[l];
                const double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                Ai[l] = f - g;

                // p = A[0..l, 0..l] * u using fused contiguous lower-triangle AVX2+FMA pass
                std::fill(e.begin(), e.begin() + static_cast<std::ptrdiff_t>(l + 1), 0.0);
                for (size_t j = 0; j <= l; ++j) {
                    A[j * n + i] = Ai[j] / h;
                    e[j] += detail::sym_mv_row_f64(A.data() + j * n, Ai, e.data(), Ai[j], j);
                }
                const double inv_h = 1.0 / h;
                for (size_t j = 0; j <= l; ++j) e[j] *= inv_h;
                const double f_dot = dot_f64(e.data(), Ai, l + 1);
                const double hh = f_dot / (h + h);

                // Symmetric rank-2 update A[j, k] -= u_j q_k + q_j u_k (AVX2+FMA)
                for (size_t j = 0; j <= l; ++j) {
                    const double fj = Ai[j];
                    const double gj = e[j] - hh * fj;
                    e[j] = gj;
                    detail::rank2_sub_f64(A.data() + j * n, e.data(), Ai, fj, gj, j + 1);
                }
            }
        } else {
            e[i] = Ai[l];
        }
        evals[i] = h;
    }
    evals[0] = 0.0;
    e[0] = 0.0;

    // Accumulate Householder reflectors into Q using contiguous row-major AVX2+FMA AXPYs
    std::vector<double> g_vec(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        if (evals[i] != 0.0) {
            std::fill(g_vec.begin(), g_vec.begin() + static_cast<std::ptrdiff_t>(i), 0.0);
            const double* Ai = A.data() + i * n;
            for (size_t k = 0; k < i; ++k) {
                detail::axpy_f64(g_vec.data(), A.data() + k * n, Ai[k], i);
            }
            for (size_t k = 0; k < i; ++k) {
                detail::fnmadd_axpy_f64(A.data() + k * n, g_vec.data(), A[k * n + i], i);
            }
        }
        evals[i] = A[i * n + i];
        A[i * n + i] = 1.0;
        for (size_t j = 0; j < i; ++j) {
            A[j * n + i] = 0.0;
            A[i * n + j] = 0.0;
        }
    }

    for (size_t i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    // Transpose Q -> QT so eigenvector columns become contiguous rows for AVX2 Givens rotations
    std::vector<double> QT(n * n);
    detail::transpose_f64(A.data(), QT.data(), n, n);

    for (size_t l = 0; l < n; ++l) {
        int iter = 0;
        size_t m = l;
        do {
            for (m = l; m + 1 < n; ++m) {
                const double dd = std::abs(evals[m]) + std::abs(evals[m + 1]);
                if (std::abs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (++iter > 64) break;
                double g = (evals[l + 1] - evals[l]) / (2.0 * e[l]);
                double r = pythag_f64(g, 1.0);
                g = evals[m] - evals[l] + e[l] / (g + (g >= 0.0 ? std::abs(r) : -std::abs(r)));
                double s = 1.0, c = 1.0, p = 0.0;
                for (size_t i = m; i-- > l; ) {
                    const double f = s * e[i];
                    const double b = c * e[i];
                    r = pythag_f64(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        evals[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = evals[i + 1] - p;
                    r = (evals[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    evals[i + 1] = g + p;
                    g = c * r - b;
                    detail::givens_rotate_rows_f64(
                        QT.data() + (i + 1) * n, QT.data() + i * n, n, c, s);
                }
                if (r == 0.0 && m > l) continue;
                evals[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }

    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return evals[a] > evals[b]; });
    std::vector<double> ev_sorted(n);
    std::vector<double> Q_sorted(n * n);
    for (size_t k = 0; k < n; ++k) ev_sorted[k] = evals[order[k]];
    for (size_t k = 0; k < n; ++k) {
        const double* qk = QT.data() + order[k] * n;
        for (size_t r = 0; r < n; ++r) Q_sorted[r * n + k] = qk[r];
    }
    evals.swap(ev_sorted);
    A.swap(Q_sorted);
}

// ============================================================================
// 2. Exact f64 Householder Bidiagonalization + Golub-Kahan QR Thin SVD
// ============================================================================
struct ThinSvdF64 {
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0; // min(M, N)
    std::vector<double> S;      // [K], descending >= 0
    std::vector<double> U_rows; // [K x M] row-major (row k is left singular vector u_k)
    std::vector<double> V_rows; // [K x N] row-major (row k is right singular vector v_k)
};

namespace detail {

// Core Golub-Kahan SVD for M >= N on row-major A [M x N].
// Outputs U_col [M x N] (orthonormal columns), S [N], V_col [N x N] (orthonormal columns).
inline void svd_tall_golub_kahan_f64(
    std::vector<double>& a, uint32_t m, uint32_t n,
    std::vector<double>& w, std::vector<double>& v)
{
    w.assign(n, 0.0);
    v.assign(static_cast<size_t>(n) * n, 0.0);
    std::vector<double> rv1(n, 0.0);
    std::vector<double> work(n, 0.0);

    double g = 0.0, scale = 0.0, anorm = 0.0;

    // Householder reduction to bidiagonal form (AVX2+FMA contiguous row passes)
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t l = i + 1;
        rv1[i] = scale * g;
        g = 0.0;
        double s = 0.0;
        scale = 0.0;

        for (uint32_t k = i; k < m; ++k) scale += std::abs(a[static_cast<size_t>(k) * n + i]);
        if (scale != 0.0) {
            const double inv_scale = 1.0 / scale;
            for (uint32_t k = i; k < m; ++k) {
                double& aik = a[static_cast<size_t>(k) * n + i];
                aik *= inv_scale;
                s += aik * aik;
            }
            const double f = a[static_cast<size_t>(i) * n + i];
            g = (f >= 0.0) ? -std::sqrt(s) : std::sqrt(s);
            const double h = f * g - s;
            a[static_cast<size_t>(i) * n + i] = f - g;
            if (l < n) {
                const size_t rem = static_cast<size_t>(n - l);
                std::fill(work.begin() + l, work.end(), 0.0);
                for (uint32_t k = i; k < m; ++k) {
                    const double* ak = a.data() + static_cast<size_t>(k) * n;
                    axpy_f64(work.data() + l, ak + l, ak[i], rem);
                }
                const double inv_h = 1.0 / h;
                for (uint32_t j = l; j < n; ++j) work[j] *= inv_h;
                for (uint32_t k = i; k < m; ++k) {
                    double* ak = a.data() + static_cast<size_t>(k) * n;
                    axpy_f64(ak + l, work.data() + l, ak[i], rem);
                }
            }
            for (uint32_t k = i; k < m; ++k) a[static_cast<size_t>(k) * n + i] *= scale;
        }
        w[i] = scale * g;
        g = 0.0;
        s = 0.0;
        scale = 0.0;

        if (i < m && l < n) {
            double* ai_l = a.data() + static_cast<size_t>(i) * n + l;
            const size_t rem = static_cast<size_t>(n - l);
            for (size_t k = 0; k < rem; ++k) scale += std::abs(ai_l[k]);
            if (scale != 0.0) {
                const double inv_scale = 1.0 / scale;
                for (size_t k = 0; k < rem; ++k) ai_l[k] *= inv_scale;
                s = dot_f64(ai_l, ai_l, rem);
                const double f = ai_l[0];
                g = (f >= 0.0) ? -std::sqrt(s) : std::sqrt(s);
                const double h = f * g - s;
                ai_l[0] = f - g;
                const double inv_h = 1.0 / h;
                for (size_t k = 0; k < rem; ++k) rv1[l + k] = ai_l[k] * inv_h;
                for (uint32_t j = l; j < m; ++j) {
                    double* aj_l = a.data() + static_cast<size_t>(j) * n + l;
                    const double acc = dot_f64(aj_l, ai_l, rem);
                    axpy_f64(aj_l, rv1.data() + l, acc, rem);
                }
                for (size_t k = 0; k < rem; ++k) ai_l[k] *= scale;
            }
        }
        anorm = std::max(anorm, std::abs(w[i]) + std::abs(rv1[i]));
    }

    // Accumulation of right-hand transformations into V [n x n] (AVX2+FMA)
    for (uint32_t i = n; i-- > 0; ) {
        const uint32_t l = i + 1;
        if (i + 1 < n) {
            if (g != 0.0) {
                const double inv_ail_g = 1.0 / (a[static_cast<size_t>(i) * n + l] * g);
                for (uint32_t j = l; j < n; ++j) {
                    v[static_cast<size_t>(j) * n + i] =
                        a[static_cast<size_t>(i) * n + j] * inv_ail_g;
                }
                const size_t rem = static_cast<size_t>(n - l);
                std::fill(work.begin() + l, work.end(), 0.0);
                for (uint32_t k = l; k < n; ++k) {
                    axpy_f64(work.data() + l, v.data() + static_cast<size_t>(k) * n + l,
                             a[static_cast<size_t>(i) * n + k], rem);
                }
                for (uint32_t k = l; k < n; ++k) {
                    double* vk = v.data() + static_cast<size_t>(k) * n;
                    axpy_f64(vk + l, work.data() + l, vk[i], rem);
                }
            }
            for (uint32_t j = l; j < n; ++j) {
                v[static_cast<size_t>(i) * n + j] = 0.0;
                v[static_cast<size_t>(j) * n + i] = 0.0;
            }
        }
        v[static_cast<size_t>(i) * n + i] = 1.0;
        g = rv1[i];
    }

    // Accumulation of left-hand transformations into U (in-place in `a` [m x n], AVX2+FMA)
    for (uint32_t i = n; i-- > 0; ) {
        const uint32_t l = i + 1;
        g = w[i];
        for (uint32_t j = l; j < n; ++j) a[static_cast<size_t>(i) * n + j] = 0.0;
        if (g != 0.0) {
            const double inv_g = 1.0 / g;
            if (l < n) {
                const size_t rem = static_cast<size_t>(n - l);
                std::fill(work.begin() + l, work.end(), 0.0);
                for (uint32_t k = l; k < m; ++k) {
                    const double* ak = a.data() + static_cast<size_t>(k) * n;
                    axpy_f64(work.data() + l, ak + l, ak[i], rem);
                }
                const double aii = a[static_cast<size_t>(i) * n + i];
                for (uint32_t j = l; j < n; ++j) work[j] = (work[j] / aii) * inv_g;
                for (uint32_t k = i; k < m; ++k) {
                    double* ak = a.data() + static_cast<size_t>(k) * n;
                    axpy_f64(ak + l, work.data() + l, ak[i], rem);
                }
            }
            for (uint32_t j = i; j < m; ++j) a[static_cast<size_t>(j) * n + i] *= inv_g;
        } else {
            for (uint32_t j = i; j < m; ++j) a[static_cast<size_t>(j) * n + i] = 0.0;
        }
        a[static_cast<size_t>(i) * n + i] += 1.0;
    }

    // Transpose U (a [m x n]) and V (v [n x n]) so columns are contiguous rows for AVX2 Givens rotations
    std::vector<double> at(static_cast<size_t>(n) * m);
    std::vector<double> vt(static_cast<size_t>(n) * n);
    transpose_f64(a.data(), at.data(), m, n);
    transpose_f64(v.data(), vt.data(), n, n);

    // Diagonalization of the bidiagonal form
    for (uint32_t k = n; k-- > 0; ) {
        for (int its = 0; its < 64; ++its) {
            bool flag = true;
            uint32_t l = 0;
            uint32_t nm = 0;
            for (l = k + 1; l-- > 0; ) {
                nm = (l > 0) ? (l - 1) : 0;
                if (std::abs(rv1[l]) + anorm == anorm) {
                    flag = false;
                    break;
                }
                if (l > 0 && (std::abs(w[nm]) + anorm == anorm)) break;
            }
            if (flag) {
                double c = 0.0, s = 1.0;
                for (uint32_t i = l; i <= k; ++i) {
                    const double f = s * rv1[i];
                    rv1[i] *= c;
                    if (std::abs(f) + anorm == anorm) break;
                    g = w[i];
                    const double h = pythag_f64(f, g);
                    w[i] = h;
                    const double inv_h = 1.0 / h;
                    c = g * inv_h;
                    s = -f * inv_h;
                    givens_rotate_rows_f64(
                        at.data() + static_cast<size_t>(nm) * m,
                        at.data() + static_cast<size_t>(i) * m,
                        m, c, s);
                }
            }
            double z = w[k];
            if (l == k) {
                if (z < 0.0) {
                    w[k] = -z;
                    double* vk = vt.data() + static_cast<size_t>(k) * n;
                    for (uint32_t j = 0; j < n; ++j) vk[j] = -vk[j];
                }
                break;
            }
            if (its == 63) break;

            double x = w[l];
            nm = k - 1;
            double y = w[nm];
            g = rv1[nm];
            double h = rv1[k];
            double f = ((y - z) * (y + z) + (g - h) * (g + h)) / (2.0 * h * y);
            g = pythag_f64(f, 1.0);
            f = ((x - z) * (x + z) + h * ((y / (f + (f >= 0.0 ? std::abs(g) : -std::abs(g)))) - h)) / x;

            double c = 1.0, s = 1.0;
            for (uint32_t j = l; j <= nm; ++j) {
                const uint32_t i = j + 1;
                g = rv1[i];
                y = w[i];
                h = s * g;
                g = c * g;
                double rz = pythag_f64(f, h);
                rv1[j] = rz;
                if (rz > 0.0) {
                    c = f / rz;
                    s = h / rz;
                } else {
                    c = 1.0;
                    s = 0.0;
                }
                f = x * c + g * s;
                g = g * c - x * s;
                h = y * s;
                y *= c;
                givens_rotate_rows_f64(
                    vt.data() + static_cast<size_t>(j) * n,
                    vt.data() + static_cast<size_t>(i) * n,
                    n, c, s);
                rz = pythag_f64(f, h);
                w[j] = rz;
                if (rz != 0.0) {
                    const double inv_rz = 1.0 / rz;
                    c = f * inv_rz;
                    s = h * inv_rz;
                }
                f = c * g + s * y;
                x = c * y - s * g;
                givens_rotate_rows_f64(
                    at.data() + static_cast<size_t>(j) * m,
                    at.data() + static_cast<size_t>(i) * m,
                    m, c, s);
            }
            rv1[l] = 0.0;
            rv1[k] = f;
            w[k] = x;
        }
    }

    transpose_f64(at.data(), a.data(), n, m);
    transpose_f64(vt.data(), v.data(), n, n);
}

} // namespace detail

inline ThinSvdF64 svd_thin_f64(const double* W, uint32_t M, uint32_t N) {
    ThinSvdF64 out;
    out.M = M;
    out.N = N;
    out.K = std::min(M, N);
    if (out.K == 0 || !W) return out;

    auto copy_f64_avx2 = [](const double* src, double* dst, size_t count) noexcept {
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            _mm256_storeu_pd(dst + i,      _mm256_loadu_pd(src + i));
            _mm256_storeu_pd(dst + i + 4,  _mm256_loadu_pd(src + i + 4));
            _mm256_storeu_pd(dst + i + 8,  _mm256_loadu_pd(src + i + 8));
            _mm256_storeu_pd(dst + i + 12, _mm256_loadu_pd(src + i + 12));
        }
        for (; i + 4 <= count; i += 4) {
            _mm256_storeu_pd(dst + i, _mm256_loadu_pd(src + i));
        }
        for (; i < count; ++i) {
            dst[i] = src[i];
        }
    };

    const bool transposed = (M < N);
    const uint32_t tm = transposed ? N : M;
    const uint32_t tn = transposed ? M : N; // tn == K <= tm

    std::vector<double> a(static_cast<size_t>(tm) * tn);
    if (!transposed) {
        copy_f64_avx2(W, a.data(), static_cast<size_t>(M) * N);
    } else {
        detail::transpose_f64(W, a.data(), M, N);
    }

    std::vector<double> w_sv, v_mat;
    detail::svd_tall_golub_kahan_f64(a, tm, tn, w_sv, v_mat);

    std::vector<uint32_t> order(tn);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t i, uint32_t j) { return w_sv[i] > w_sv[j]; });

    out.S.resize(tn);
    out.U_rows.resize(static_cast<size_t>(tn) * M);
    out.V_rows.resize(static_cast<size_t>(tn) * N);

    std::vector<double> at(static_cast<size_t>(tn) * tm);
    std::vector<double> vt(static_cast<size_t>(tn) * tn);
    detail::transpose_f64(a.data(), at.data(), tm, tn);
    detail::transpose_f64(v_mat.data(), vt.data(), tn, tn);

    for (uint32_t k = 0; k < tn; ++k) {
        const uint32_t src = order[k];
        out.S[k] = w_sv[src];
        if (!transposed) {
            copy_f64_avx2(at.data() + static_cast<size_t>(src) * M,
                          out.U_rows.data() + static_cast<size_t>(k) * M, M);
            copy_f64_avx2(vt.data() + static_cast<size_t>(src) * N,
                          out.V_rows.data() + static_cast<size_t>(k) * N, N);
        } else {
            copy_f64_avx2(at.data() + static_cast<size_t>(src) * N,
                          out.V_rows.data() + static_cast<size_t>(k) * N, N);
            copy_f64_avx2(vt.data() + static_cast<size_t>(src) * M,
                          out.U_rows.data() + static_cast<size_t>(k) * M, M);
        }
    }
    return out;
}

inline ThinSvdF64 svd_thin_f64(const float* W, uint32_t M, uint32_t N) {
    if (!W || M == 0 || N == 0) return ThinSvdF64{};
    const size_t total = static_cast<size_t>(M) * N;
    std::vector<double> W64(total);
    double* dst = W64.data();
    size_t i = 0;
    for (; i + 8 <= total; i += 8) {
        _mm256_storeu_pd(dst + i,     _mm256_cvtps_pd(_mm_loadu_ps(W + i)));
        _mm256_storeu_pd(dst + i + 4, _mm256_cvtps_pd(_mm_loadu_ps(W + i + 4)));
    }
    for (; i + 4 <= total; i += 4) {
        _mm256_storeu_pd(dst + i, _mm256_cvtps_pd(_mm_loadu_ps(W + i)));
    }
    for (; i < total; ++i) {
        dst[i] = static_cast<double>(W[i]);
    }
    return svd_thin_f64(W64.data(), M, N);
}

// ============================================================================
// 3. Exact Cholesky Factorization, Linear Solve & 80/20 CV Tikhonov Gram
// ============================================================================
inline bool cholesky_f64(
    const double* A, uint32_t n, std::vector<double>& L_out, double ridge_abs = 0.0)
{
    L_out.assign(static_cast<size_t>(n) * n, 0.0);
    if (n == 0 || !A) return false;
    for (uint32_t i = 0; i < n; ++i) {
        const double* Ai = A + static_cast<size_t>(i) * n;
        double* Li = L_out.data() + static_cast<size_t>(i) * n;
        uint32_t j = 0;
        for (; j + 4 <= i; j += 4) {
            const double* L0 = L_out.data() + static_cast<size_t>(j) * n;
            const double* L1 = L0 + n;
            const double* L2 = L1 + n;
            const double* L3 = L2 + n;
            __m256d acc0 = _mm256_setzero_pd();
            __m256d acc1 = _mm256_setzero_pd();
            __m256d acc2 = _mm256_setzero_pd();
            __m256d acc3 = _mm256_setzero_pd();
            uint32_t k = 0;
            for (; k + 4 <= j; k += 4) {
                const __m256d vli = _mm256_loadu_pd(Li + k);
                acc0 = _mm256_fmadd_pd(vli, _mm256_loadu_pd(L0 + k), acc0);
                acc1 = _mm256_fmadd_pd(vli, _mm256_loadu_pd(L1 + k), acc1);
                acc2 = _mm256_fmadd_pd(vli, _mm256_loadu_pd(L2 + k), acc2);
                acc3 = _mm256_fmadd_pd(vli, _mm256_loadu_pd(L3 + k), acc3);
            }
            double s0 = detail::hsum256_pd(acc0);
            double s1 = detail::hsum256_pd(acc1);
            double s2 = detail::hsum256_pd(acc2);
            double s3 = detail::hsum256_pd(acc3);
            for (; k < j; ++k) {
                const double lik = Li[k];
                s0 += lik * L0[k];
                s1 += lik * L1[k];
                s2 += lik * L2[k];
                s3 += lik * L3[k];
            }
            const double lij0 = (Ai[j] - s0) / L0[j];
            Li[j] = lij0;
            const double lij1 = (Ai[j + 1] - (s1 + lij0 * L1[j])) / L1[j + 1];
            Li[j + 1] = lij1;
            const double lij2 = (Ai[j + 2] - (s2 + lij0 * L2[j] + lij1 * L2[j + 1])) / L2[j + 2];
            Li[j + 2] = lij2;
            const double lij3 = (Ai[j + 3] - (s3 + lij0 * L3[j] + lij1 * L3[j + 1] + lij2 * L3[j + 2])) / L3[j + 3];
            Li[j + 3] = lij3;
        }
        for (; j < i; ++j) {
            const double* Lj = L_out.data() + static_cast<size_t>(j) * n;
            const double s = Ai[j] - dot_f64(Li, Lj, j);
            Li[j] = s / Lj[j];
        }
        const double diag = Ai[i] + ridge_abs - dot_f64(Li, Li, i);
        if (!(diag > 0.0) || !std::isfinite(diag)) return false;
        Li[i] = std::sqrt(diag);
    }
    return true;
}

// Solve L * y = b (forward substitution) for single rhs [n]
inline void solve_L_f64(const double* L, uint32_t n, const double* b, double* y) noexcept {
    for (uint32_t i = 0; i < n; ++i) {
        const double* Li = L + static_cast<size_t>(i) * n;
        double s = b[i] - dot_f64(Li, y, i);
        y[i] = s / Li[i];
    }
}

// Solve L^T * x = y (backward substitution) for single rhs [n]
inline void solve_LT_f64(const double* L, uint32_t n, const double* y, double* x) noexcept {
    for (uint32_t i = n; i-- > 0; ) {
        double s = y[i];
        for (uint32_t j = i + 1; j < n; ++j) s -= L[static_cast<size_t>(j) * n + i] * x[j];
        x[i] = s / L[static_cast<size_t>(i) * n + i];
    }
}

// Solve (L * L^T) * X = B where B, X are [n x nrhs] row-major (X may alias B)
inline void cholesky_solve_f64(
    const double* L, uint32_t n, const double* B, uint32_t nrhs, double* X)
{
    if (n == 0 || nrhs == 0) return;
    std::vector<double> inv_diag(n);
    for (uint32_t i = 0; i < n; ++i) {
        inv_diag[i] = 1.0 / L[static_cast<size_t>(i) * n + i];
    }

    uint32_t c = 0;
    for (; c + 16 <= nrhs; c += 16) {
        // Forward substitution: L * Y = B (stored in-place in X; alias-safe for X == B)
        for (uint32_t i = 0; i < n; ++i) {
            const double* Li = L + static_cast<size_t>(i) * n;
            const double* Bi = B + static_cast<size_t>(i) * nrhs + c;
            __m256d a0 = _mm256_loadu_pd(Bi);
            __m256d a1 = _mm256_loadu_pd(Bi + 4);
            __m256d a2 = _mm256_loadu_pd(Bi + 8);
            __m256d a3 = _mm256_loadu_pd(Bi + 12);
            for (uint32_t k = 0; k < i; ++k) {
                const __m256d vl = _mm256_set1_pd(Li[k]);
                const double* Xk = X + static_cast<size_t>(k) * nrhs + c;
                a0 = _mm256_fnmadd_pd(vl, _mm256_loadu_pd(Xk),      a0);
                a1 = _mm256_fnmadd_pd(vl, _mm256_loadu_pd(Xk + 4),  a1);
                a2 = _mm256_fnmadd_pd(vl, _mm256_loadu_pd(Xk + 8),  a2);
                a3 = _mm256_fnmadd_pd(vl, _mm256_loadu_pd(Xk + 12), a3);
            }
            const __m256d vd = _mm256_set1_pd(inv_diag[i]);
            double* Xi = X + static_cast<size_t>(i) * nrhs + c;
            _mm256_storeu_pd(Xi,      _mm256_mul_pd(a0, vd));
            _mm256_storeu_pd(Xi + 4,  _mm256_mul_pd(a1, vd));
            _mm256_storeu_pd(Xi + 8,  _mm256_mul_pd(a2, vd));
            _mm256_storeu_pd(Xi + 12, _mm256_mul_pd(a3, vd));
        }
        // Backward substitution: L^T * X = Y
        for (uint32_t i = n; i-- > 0; ) {
            double* Xi = X + static_cast<size_t>(i) * nrhs + c;
            __m256d a0 = _mm256_loadu_pd(Xi);
            __m256d a1 = _mm256_loadu_pd(Xi + 4);
            __m256d a2 = _mm256_loadu_pd(Xi + 8);
            __m256d a3 = _mm256_loadu_pd(Xi + 12);
            for (uint32_t k = i + 1; k < n; ++k) {
                const __m256d vl = _mm256_set1_pd(L[static_cast<size_t>(k) * n + i]);
                const double* Xk = X + static_cast<size_t>(k) * nrhs + c;
                a0 = _mm256_fnmadd_pd(vl, _mm256_loadu_pd(Xk),      a0);
                a1 = _mm256_fnmadd_pd(vl, _mm256_loadu_pd(Xk + 4),  a1);
                a2 = _mm256_fnmadd_pd(vl, _mm256_loadu_pd(Xk + 8),  a2);
                a3 = _mm256_fnmadd_pd(vl, _mm256_loadu_pd(Xk + 12), a3);
            }
            const __m256d vd = _mm256_set1_pd(inv_diag[i]);
            _mm256_storeu_pd(Xi,      _mm256_mul_pd(a0, vd));
            _mm256_storeu_pd(Xi + 4,  _mm256_mul_pd(a1, vd));
            _mm256_storeu_pd(Xi + 8,  _mm256_mul_pd(a2, vd));
            _mm256_storeu_pd(Xi + 12, _mm256_mul_pd(a3, vd));
        }
    }
    for (; c + 4 <= nrhs; c += 4) {
        for (uint32_t i = 0; i < n; ++i) {
            const double* Li = L + static_cast<size_t>(i) * n;
            __m256d a0 = _mm256_loadu_pd(B + static_cast<size_t>(i) * nrhs + c);
            for (uint32_t k = 0; k < i; ++k) {
                const __m256d vl = _mm256_set1_pd(Li[k]);
                a0 = _mm256_fnmadd_pd(vl, _mm256_loadu_pd(X + static_cast<size_t>(k) * nrhs + c), a0);
            }
            _mm256_storeu_pd(X + static_cast<size_t>(i) * nrhs + c,
                             _mm256_mul_pd(a0, _mm256_set1_pd(inv_diag[i])));
        }
        for (uint32_t i = n; i-- > 0; ) {
            double* Xi = X + static_cast<size_t>(i) * nrhs + c;
            __m256d a0 = _mm256_loadu_pd(Xi);
            for (uint32_t k = i + 1; k < n; ++k) {
                const __m256d vl = _mm256_set1_pd(L[static_cast<size_t>(k) * n + i]);
                a0 = _mm256_fnmadd_pd(vl, _mm256_loadu_pd(X + static_cast<size_t>(k) * nrhs + c), a0);
            }
            _mm256_storeu_pd(Xi, _mm256_mul_pd(a0, _mm256_set1_pd(inv_diag[i])));
        }
    }
    for (; c < nrhs; ++c) {
        for (uint32_t i = 0; i < n; ++i) {
            const double* Li = L + static_cast<size_t>(i) * n;
            double s = B[static_cast<size_t>(i) * nrhs + c];
            for (uint32_t k = 0; k < i; ++k) s -= Li[k] * X[static_cast<size_t>(k) * nrhs + c];
            X[static_cast<size_t>(i) * nrhs + c] = s * inv_diag[i];
        }
        for (uint32_t i = n; i-- > 0; ) {
            double s = X[static_cast<size_t>(i) * nrhs + c];
            for (uint32_t k = i + 1; k < n; ++k) {
                s -= L[static_cast<size_t>(k) * n + i] * X[static_cast<size_t>(k) * nrhs + c];
            }
            X[static_cast<size_t>(i) * nrhs + c] = s * inv_diag[i];
        }
    }
}

struct TikhonovGramResult {
    uint32_t dim_N = 0;
    double best_lambda_rel = 0.03;
    double mean_diag_h = 1.0;
    double lambda_abs = 0.03;
    double cv_score = 0.0;
    std::vector<double> H_lambda; // [N x N] symmetric SPD
    std::vector<double> L_chol;   // [N x N] lower Cholesky: H_lambda = L * L^T
};

// Build H_lambda = (1/T) X^T X + lambda * mean_diag * I_N with 80/20 cross-validation
// over lambda in {1e-3, 1e-2, 3e-2, 1e-1, 3e-1}.
// If `W` ([M x N]) is provided, CV selects lambda minimizing held-out 20% operator shrinkage error;
// otherwise CV selects lambda minimizing Frobenius covariance discrepancy between H_fit(lambda) and H_val.
inline TikhonovGramResult tikhonov_gram_f64(
    const double* X, uint32_t T, uint32_t N,
    const double* W = nullptr, uint32_t M = 0,
    const std::vector<double>& lambda_grid = {1e-3, 1e-2, 3e-2, 1e-1, 3e-1})
{
    TikhonovGramResult res;
    res.dim_N = N;
    if (T == 0 || N == 0 || !X) return res;

    const uint32_t T_fit = (T >= 5u) ? ((T * 4u) / 5u) : T;
    const uint32_t T_val = T - T_fit;

    auto build_gram = [&](const double* Xptr, uint32_t nrows, std::vector<double>& G) {
        G.assign(static_cast<size_t>(N) * N, 0.0);
        if (nrows == 0) return;
        const double inv_t = 1.0 / static_cast<double>(nrows);
        for (uint32_t t = 0; t < nrows; ++t) {
            const double* xt = Xptr + static_cast<size_t>(t) * N;
            for (uint32_t i = 0; i < N; ++i) {
                const double xi = xt[i] * inv_t;
                double* Gi = G.data() + static_cast<size_t>(i) * N;
                for (uint32_t j = i; j < N; ++j) Gi[j] += xi * xt[j];
            }
        }
        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t j = 0; j < i; ++j) {
                G[static_cast<size_t>(i) * N + j] = G[static_cast<size_t>(j) * N + i];
            }
        }
    };

    std::vector<double> H_fit, H_val, H_full;
    build_gram(X, T_fit, H_fit);
    if (T_val > 0) build_gram(X + static_cast<size_t>(T_fit) * N, T_val, H_val);
    build_gram(X, T, H_full);

    double tr_fit = 0.0;
    for (uint32_t i = 0; i < N; ++i) tr_fit += H_fit[static_cast<size_t>(i) * N + i];
    const double hbar_fit = std::max(1e-12, tr_fit / static_cast<double>(N));

    double best_lam = lambda_grid.empty() ? 0.03 : lambda_grid[0];
    double best_score = 1e300;

    if (T_val > 0 && lambda_grid.size() > 1) {
        // Optional rank-r probe on W for operator-aware CV, or Gram covariance Frobenius CV
        std::vector<double> L_try;
        for (double lam_rel : lambda_grid) {
            const double lam_abs = lam_rel * hbar_fit;
            if (!cholesky_f64(H_fit.data(), N, L_try, lam_abs)) continue;

            double score = 0.0;
            if (W && M > 0) {
                // Evaluate how closely H_fit(lambda) predicts held-out Y_val variance via tr(W H_val W^T) vs tr(W H_fit_lam W^T)
                // and condition-number stability via ||H_fit(lambda) - H_val||_F weighted by row energies of W
                const uint32_t m_sample = std::min<uint32_t>(M, 32u);
                const uint32_t r_step = std::max<uint32_t>(1u, M / m_sample);
                std::vector<double> wi_fit(N), wi_val(N);
                for (uint32_t r = 0; r < M; r += r_step) {
                    const double* wr = W + static_cast<size_t>(r) * N;
                    double ef = 0.0, ev = 0.0;
                    for (uint32_t i = 0; i < N; ++i) {
                        const double f_i = dot_f64(H_fit.data() + static_cast<size_t>(i) * N, wr, N) + lam_abs * wr[i];
                        const double v_i = dot_f64(H_val.data() + static_cast<size_t>(i) * N, wr, N);
                        const double d = f_i - v_i;
                        score += d * d;
                        ef += wr[i] * f_i;
                        ev += wr[i] * v_i;
                    }
                    score += 0.25 * (ef - ev) * (ef - ev);
                }
            } else {
                // Frobenius discrepancy || (H_fit + lam*I) - H_val ||_F^2
                for (uint32_t i = 0; i < N; ++i) {
                    for (uint32_t j = 0; j < N; ++j) {
                        const double f = H_fit[static_cast<size_t>(i) * N + j] + (i == j ? lam_abs : 0.0);
                        const double d = f - H_val[static_cast<size_t>(i) * N + j];
                        score += d * d;
                    }
                }
            }
            if (score < best_score) {
                best_score = score;
                best_lam = lam_rel;
            }
        }
    } else {
        best_score = 0.0;
    }

    double tr_full = 0.0;
    for (uint32_t i = 0; i < N; ++i) tr_full += H_full[static_cast<size_t>(i) * N + i];
    res.mean_diag_h = std::max(1e-12, tr_full / static_cast<double>(N));
    res.best_lambda_rel = best_lam;
    res.lambda_abs = best_lam * res.mean_diag_h;
    res.cv_score = best_score;

    res.H_lambda = std::move(H_full);
    for (uint32_t i = 0; i < N; ++i) res.H_lambda[static_cast<size_t>(i) * N + i] += res.lambda_abs;
    cholesky_f64(res.H_lambda.data(), N, res.L_chol, 0.0);
    return res;
}

inline TikhonovGramResult tikhonov_gram_f64(
    const float* X, uint32_t T, uint32_t N,
    const float* W = nullptr, uint32_t M = 0,
    const std::vector<double>& lambda_grid = {1e-3, 1e-2, 3e-2, 1e-1, 3e-1})
{
    std::vector<double> X64(static_cast<size_t>(T) * N);
    for (size_t i = 0; i < X64.size(); ++i) X64[i] = static_cast<double>(X[i]);
    std::vector<double> W64;
    if (W && M > 0) {
        W64.resize(static_cast<size_t>(M) * N);
        for (size_t i = 0; i < W64.size(); ++i) W64[i] = static_cast<double>(W[i]);
    }
    return tikhonov_gram_f64(X64.data(), T, N, W ? W64.data() : nullptr, M, lambda_grid);
}

// ============================================================================
// 4. Exact O(T^2 F + T^3) WoodburyWhitener for H_lambda^{+/-1/2} when T < F
// ============================================================================
// Exploits X / sqrt(T) = Q_T Sigma_T V_T^T so:
//   H_lambda = lambda * I_F + V_T^T diag(sigma_i^2) V_T
//   H_lambda^{1/2}  = sqrt(lambda) * I_F + sum_i (sqrt(sigma_i^2 + lambda) - sqrt(lambda)) v_i v_i^T
//   H_lambda^{-1/2} = (1/sqrt(lambda)) * I_F + sum_i (1/sqrt(sigma_i^2 + lambda) - 1/sqrt(lambda)) v_i v_i^T
// Algebraically 100% identical to full F x F EVD/Cholesky whitening to < 1e-12!
struct WoodburyWhitener {
    uint32_t T = 0;
    uint32_t F = 0;
    uint32_t rank_r = 0;
    double lambda_abs = 1e-4;
    double mean_diag_h = 1.0;
    double sqrt_lam = 1e-2;
    double inv_sqrt_lam = 1e2;

    std::vector<double> sigma2;     // [rank_r], eigenvalues of (1/T) X^T X
    std::vector<double> V_rows;     // [rank_r x F], orthonormal right singular vectors
    std::vector<double> coeff_fwd;  // [rank_r], sqrt(sigma_i^2 + lam) - sqrt(lam)
    std::vector<double> coeff_inv;  // [rank_r], 1/sqrt(sigma_i^2 + lam) - 1/sqrt(lam)
    std::vector<double> diag_xtx;   // [F], diagonal of (1/T) X^T X

    void init(const double* X, uint32_t num_tokens, uint32_t dim_F, double lambda_rel = 0.03) {
        T = num_tokens;
        F = dim_F;
        rank_r = 0;
        sigma2.clear();
        V_rows.clear();
        coeff_fwd.clear();
        coeff_inv.clear();
        diag_xtx.assign(F, 0.0);
        if (T == 0 || F == 0 || !X) return;

        const double inv_T = 1.0 / static_cast<double>(T);
        double tr = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            const double* xt = X + static_cast<size_t>(t) * F;
            for (uint32_t c = 0; c < F; ++c) {
                const double v = xt[c] * xt[c] * inv_T;
                diag_xtx[c] += v;
                tr += v;
            }
        }
        mean_diag_h = std::max(1e-12, tr / static_cast<double>(F));
        lambda_abs = std::max(1e-12, lambda_rel * mean_diag_h);
        sqrt_lam = std::sqrt(lambda_abs);
        inv_sqrt_lam = 1.0 / sqrt_lam;

        // Compute exact thin SVD of (1/sqrt(T)) * X ([T x F]) in O(T^2 F + T^3)
        // Avoiding squaring condition numbers!
        std::vector<double> Xs(static_cast<size_t>(T) * F);
        const double inv_sqrt_T = std::sqrt(inv_T);
        for (size_t i = 0; i < Xs.size(); ++i) Xs[i] = X[i] * inv_sqrt_T;
        ThinSvdF64 svd = svd_thin_f64(Xs.data(), T, F);

        const double sv_floor = (svd.K > 0) ? (svd.S[0] * 1e-12) : 1e-14;
        uint32_t keep = 0;
        for (uint32_t k = 0; k < svd.K; ++k) {
            if (svd.S[k] > sv_floor) ++keep;
            else break;
        }
        rank_r = keep;
        sigma2.resize(rank_r);
        V_rows.resize(static_cast<size_t>(rank_r) * F);
        coeff_fwd.resize(rank_r);
        coeff_inv.resize(rank_r);

        for (uint32_t k = 0; k < rank_r; ++k) {
            const double s2 = svd.S[k] * svd.S[k];
            sigma2[k] = s2;
            const double root = std::sqrt(s2 + lambda_abs);
            coeff_fwd[k] = root - sqrt_lam;
            coeff_inv[k] = (1.0 / root) - inv_sqrt_lam;
            std::copy(svd.V_rows.data() + static_cast<size_t>(k) * F,
                      svd.V_rows.data() + static_cast<size_t>(k + 1) * F,
                      V_rows.data() + static_cast<size_t>(k) * F);
        }
    }

    void init(const float* X, uint32_t num_tokens, uint32_t dim_F, double lambda_rel = 0.03) {
        if (num_tokens == 0 || dim_F == 0 || !X) {
            init(static_cast<const double*>(nullptr), 0, 0, lambda_rel);
            return;
        }
        std::vector<double> X64(static_cast<size_t>(num_tokens) * dim_F);
        for (size_t i = 0; i < X64.size(); ++i) X64[i] = static_cast<double>(X[i]);
        init(X64.data(), num_tokens, dim_F, lambda_rel);
    }

    // Compute out = A * H_lambda^{1/2} where A is [M x F] row-major (O(M * F * rank_r))
    void apply_sqrt_right(const double* A, uint32_t M, double* out) const {
        std::vector<double> proj(rank_r);
        for (uint32_t m = 0; m < M; ++m) {
            const double* am = A + static_cast<size_t>(m) * F;
            double* om = out + static_cast<size_t>(m) * F;
            for (uint32_t k = 0; k < rank_r; ++k) {
                proj[k] = coeff_fwd[k] * dot_f64(am, V_rows.data() + static_cast<size_t>(k) * F, F);
            }
            for (uint32_t c = 0; c < F; ++c) om[c] = sqrt_lam * am[c];
            for (uint32_t k = 0; k < rank_r; ++k) {
                const double pk = proj[k];
                const double* vk = V_rows.data() + static_cast<size_t>(k) * F;
                for (uint32_t c = 0; c < F; ++c) om[c] += pk * vk[c];
            }
        }
    }

    // Compute out = Z * H_lambda^{-1/2} where Z is [K x F] row-major (O(K * F * rank_r))
    void apply_inv_sqrt_right(const double* Z, uint32_t K, double* out) const {
        std::vector<double> proj(rank_r);
        for (uint32_t m = 0; m < K; ++m) {
            const double* zm = Z + static_cast<size_t>(m) * F;
            double* om = out + static_cast<size_t>(m) * F;
            for (uint32_t k = 0; k < rank_r; ++k) {
                proj[k] = coeff_inv[k] * dot_f64(zm, V_rows.data() + static_cast<size_t>(k) * F, F);
            }
            for (uint32_t c = 0; c < F; ++c) om[c] = inv_sqrt_lam * zm[c];
            for (uint32_t k = 0; k < rank_r; ++k) {
                const double pk = proj[k];
                const double* vk = V_rows.data() + static_cast<size_t>(k) * F;
                for (uint32_t c = 0; c < F; ++c) om[c] += pk * vk[c];
            }
        }
    }

    // Compute out = V * H_lambda where V is [K x F] row-major
    void apply_h_right(const double* V, uint32_t K, double* out) const {
        std::vector<double> proj(rank_r);
        for (uint32_t m = 0; m < K; ++m) {
            const double* vm = V + static_cast<size_t>(m) * F;
            double* om = out + static_cast<size_t>(m) * F;
            for (uint32_t k = 0; k < rank_r; ++k) {
                proj[k] = sigma2[k] * dot_f64(vm, V_rows.data() + static_cast<size_t>(k) * F, F);
            }
            for (uint32_t c = 0; c < F; ++c) om[c] = lambda_abs * vm[c];
            for (uint32_t k = 0; k < rank_r; ++k) {
                const double pk = proj[k];
                const double* vk = V_rows.data() + static_cast<size_t>(k) * F;
                for (uint32_t c = 0; c < F; ++c) om[c] += pk * vk[c];
            }
        }
    }

    std::vector<double> diag_h() const {
        std::vector<double> d = diag_xtx;
        for (double& v : d) v += lambda_abs;
        return d;
    }
};

// ============================================================================
// 5. Matrix-Free Degree-24 Chebyshev H_lambda^{+/-1/2} & Block-LOBPCG (T >= F)
// ============================================================================
namespace detail {

// Matrix-free apply Y = (1/T) (V * X^T) * X + lambda_abs * V  for V [K x F], X [T x F]
inline void apply_h_matfree(
    const double* X, uint32_t T, uint32_t F, double lambda_abs,
    const double* V, uint32_t K, double* Y)
{
    const double inv_T = 1.0 / static_cast<double>(T);
    std::vector<double> XV(T, 0.0);
    for (uint32_t k = 0; k < K; ++k) {
        const double* vk = V + static_cast<size_t>(k) * F;
        double* yk = Y + static_cast<size_t>(k) * F;
        for (uint32_t t = 0; t < T; ++t) {
            XV[t] = dot_f64(X + static_cast<size_t>(t) * F, vk, F);
        }
        for (uint32_t c = 0; c < F; ++c) yk[c] = lambda_abs * vk[c];
        for (uint32_t t = 0; t < T; ++t) {
            const double w = XV[t] * inv_T;
            const double* xt = X + static_cast<size_t>(t) * F;
            for (uint32_t c = 0; c < F; ++c) yk[c] += w * xt[c];
        }
    }
}

inline double estimate_h_lmax_matfree(
    const double* X, uint32_t T, uint32_t F, double lambda_abs)
{
    std::vector<double> q(F, 0.0), y(F, 0.0);
    for (uint32_t c = 0; c < F; ++c) {
        // Deterministic non-degenerate initial vector
        q[c] = std::sin(static_cast<double>(c + 1) * 0.6180339887498949);
    }
    double nrm = std::sqrt(std::max(dot_f64(q.data(), q.data(), F), 1e-30));
    for (double& v : q) v /= nrm;

    double ray = lambda_abs;
    for (int it = 0; it < 14; ++it) {
        apply_h_matfree(X, T, F, lambda_abs, q.data(), 1u, y.data());
        ray = dot_f64(q.data(), y.data(), F);
        nrm = std::sqrt(std::max(dot_f64(y.data(), y.data(), F), 1e-30));
        for (uint32_t c = 0; c < F; ++c) q[c] = y[c] / nrm;
    }
    return std::max(lambda_abs * 1.01, ray * 1.05);
}

} // namespace detail

// Evaluates out_rows = V_rows * H_lambda^{+/-1/2} via degree-K Chebyshev polynomial recurrence
// without ever materializing an F x F matrix!
inline void chebyshev_apply_h_sqrt(
    const double* X, uint32_t T, uint32_t F, double lambda_abs,
    const double* V_rows, uint32_t K_vecs, double* out_rows,
    int degree = 24, bool inverse_sqrt = false, double lmax_override = 0.0)
{
    if (T == 0 || F == 0 || K_vecs == 0 || !X || !V_rows || !out_rows) return;
    degree = std::max(degree, 2);
    const double a = std::max(1e-12, lambda_abs);
    const double b = (lmax_override > a) ? lmax_override : detail::estimate_h_lmax_matfree(X, T, F, a);

    const double half_span = 0.5 * (b - a);
    const double mid_point = 0.5 * (b + a);
    const double inv_half  = 1.0 / half_span;

    // Gauss-Chebyshev quadrature for polynomial coefficients c_0..c_degree
    const int nquad = degree + 16;
    std::vector<double> coeffs(static_cast<size_t>(degree + 1), 0.0);
    constexpr double kPi = 3.14159265358979323846;
    for (int j = 0; j < nquad; ++j) {
        const double theta = kPi * (static_cast<double>(j) + 0.5) / static_cast<double>(nquad);
        const double t = std::cos(theta);
        const double lam = std::max(1e-15, half_span * t + mid_point);
        const double fval = inverse_sqrt ? (1.0 / std::sqrt(lam)) : std::sqrt(lam);
        for (int k = 0; k <= degree; ++k) {
            coeffs[static_cast<size_t>(k)] += fval * std::cos(static_cast<double>(k) * theta);
        }
    }
    const double scale_q = 2.0 / static_cast<double>(nquad);
    for (int k = 0; k <= degree; ++k) coeffs[static_cast<size_t>(k)] *= scale_q;

    const size_t total = static_cast<size_t>(K_vecs) * F;
    std::vector<double> T0(V_rows, V_rows + total);
    std::vector<double> T1(total, 0.0), T2(total, 0.0), HT(total, 0.0);

    // T_1(H_tilde) * V = ((H - mid*I) / half_span) * V
    detail::apply_h_matfree(X, T, F, lambda_abs, T0.data(), K_vecs, HT.data());
    for (size_t i = 0; i < total; ++i) {
        T1[i] = (HT[i] - mid_point * T0[i]) * inv_half;
        out_rows[i] = 0.5 * coeffs[0] * T0[i] + coeffs[1] * T1[i];
    }

    for (int k = 2; k <= degree; ++k) {
        detail::apply_h_matfree(X, T, F, lambda_abs, T1.data(), K_vecs, HT.data());
        const double ck = coeffs[static_cast<size_t>(k)];
        for (size_t i = 0; i < total; ++i) {
            const double htilde_t1 = (HT[i] - mid_point * T1[i]) * inv_half;
            T2[i] = 2.0 * htilde_t1 - T0[i];
            out_rows[i] += ck * T2[i];
        }
        T0.swap(T1);
        T1.swap(T2);
    }
}

// Matrix-free Block-LOBPCG finding the top-r eigenpairs of H_lambda = (1/T) X^T X + lambda_abs * I_F
inline void lobpcg_top_r(
    const double* X, uint32_t T, uint32_t F, double lambda_abs, uint32_t r,
    std::vector<double>& eigvals_out, std::vector<double>& V_rows_out,
    uint32_t max_iters = 20)
{
    r = std::min(r, F);
    eigvals_out.assign(r, lambda_abs);
    V_rows_out.assign(static_cast<size_t>(r) * F, 0.0);
    if (T == 0 || F == 0 || r == 0 || !X) return;

    // Diagonal preconditioner D_inv = 1 / diag(H_lambda)
    std::vector<double> d_inv(F, lambda_abs);
    const double inv_T = 1.0 / static_cast<double>(T);
    for (uint32_t t = 0; t < T; ++t) {
        const double* xt = X + static_cast<size_t>(t) * F;
        for (uint32_t c = 0; c < F; ++c) d_inv[c] += xt[c] * xt[c] * inv_T;
    }
    for (uint32_t c = 0; c < F; ++c) d_inv[c] = 1.0 / std::max(d_inv[c], 1e-12);

    // Helper: Modified Gram-Schmidt orthonormalization of rows in Z [nrows x F], returns active count
    auto mgs_rows = [&](std::vector<double>& Z, uint32_t nrows) -> uint32_t {
        uint32_t kept = 0;
        for (uint32_t i = 0; i < nrows; ++i) {
            double* zi = Z.data() + static_cast<size_t>(i) * F;
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t j = 0; j < kept; ++j) {
                    const double* zj = Z.data() + static_cast<size_t>(j) * F;
                    const double d = dot_f64(zi, zj, F);
                    for (uint32_t c = 0; c < F; ++c) zi[c] -= d * zj[c];
                }
            }
            const double n2 = dot_f64(zi, zi, F);
            if (n2 > 1e-22) {
                const double inv = 1.0 / std::sqrt(n2);
                double* dst = Z.data() + static_cast<size_t>(kept) * F;
                for (uint32_t c = 0; c < F; ++c) dst[c] = zi[c] * inv;
                ++kept;
            }
        }
        Z.resize(static_cast<size_t>(kept) * F);
        return kept;
    };

    // Deterministic orthonormal initialization X_blk [r x F]
    std::vector<double> X_blk(static_cast<size_t>(r) * F, 0.0);
    for (uint32_t k = 0; k < r; ++k) {
        for (uint32_t c = 0; c < F; ++c) {
            X_blk[static_cast<size_t>(k) * F + c] =
                std::cos(static_cast<double>((k + 1u) * (c + 1u)) * 0.3712345 + static_cast<double>(k) * 0.71);
        }
    }
    mgs_rows(X_blk, r);

    std::vector<double> HX(static_cast<size_t>(r) * F);
    std::vector<double> P_blk; // search directions from prior step
    uint32_t p_cnt = 0;

    for (uint32_t it = 0; it < max_iters; ++it) {
        detail::apply_h_matfree(X, T, F, lambda_abs, X_blk.data(), r, HX.data());
        std::vector<double> mu(r, 0.0);
        std::vector<double> W_blk(static_cast<size_t>(r) * F, 0.0);
        double max_res = 0.0;
        for (uint32_t k = 0; k < r; ++k) {
            const double* xk  = X_blk.data() + static_cast<size_t>(k) * F;
            const double* hxk = HX.data()    + static_cast<size_t>(k) * F;
            mu[k] = dot_f64(xk, hxk, F);
            double* wk = W_blk.data() + static_cast<size_t>(k) * F;
            double rn2 = 0.0;
            for (uint32_t c = 0; c < F; ++c) {
                const double res = hxk[c] - mu[k] * xk[c];
                rn2 += res * res;
                wk[c] = d_inv[c] * res;
            }
            max_res = std::max(max_res, std::sqrt(rn2) / std::max(std::abs(mu[k]), 1.0));
        }
        eigvals_out = mu;
        if (max_res < 1e-8 && it >= 2u) break;

        // Build orthonormal trial basis S = orth([X_blk; W_blk; P_blk])
        std::vector<double> S = X_blk;
        S.insert(S.end(), W_blk.begin(), W_blk.end());
        if (p_cnt > 0) S.insert(S.end(), P_blk.begin(), P_blk.end());
        const uint32_t s_cnt = mgs_rows(S, r + r + p_cnt);
        if (s_cnt < r) break;

        std::vector<double> HS(static_cast<size_t>(s_cnt) * F);
        detail::apply_h_matfree(X, T, F, lambda_abs, S.data(), s_cnt, HS.data());

        // Projected symmetric matrix M_sub = S * HS^T [s_cnt x s_cnt]
        std::vector<double> M_sub(static_cast<size_t>(s_cnt) * s_cnt, 0.0);
        for (uint32_t i = 0; i < s_cnt; ++i) {
            for (uint32_t j = i; j < s_cnt; ++j) {
                const double val = dot_f64(S.data() + static_cast<size_t>(i) * F,
                                           HS.data() + static_cast<size_t>(j) * F, F);
                M_sub[static_cast<size_t>(i) * s_cnt + j] = val;
                M_sub[static_cast<size_t>(j) * s_cnt + i] = val;
            }
        }
        std::vector<double> sub_evals;
        symmetric_eigen_desc(M_sub, s_cnt, sub_evals); // Top eigenvectors are first r columns of M_sub

        std::vector<double> X_next(static_cast<size_t>(r) * F, 0.0);
        std::vector<double> P_next(static_cast<size_t>(r) * F, 0.0);
        for (uint32_t k = 0; k < r; ++k) {
            eigvals_out[k] = sub_evals[k];
            double* xnk = X_next.data() + static_cast<size_t>(k) * F;
            double* pnk = P_next.data() + static_cast<size_t>(k) * F;
            for (uint32_t i = 0; i < s_cnt; ++i) {
                const double coeff = M_sub[static_cast<size_t>(i) * s_cnt + k];
                const double* si = S.data() + static_cast<size_t>(i) * F;
                for (uint32_t c = 0; c < F; ++c) {
                    xnk[c] += coeff * si[c];
                    if (i >= r) pnk[c] += coeff * si[c];
                }
            }
        }
        X_blk.swap(X_next);
        P_blk.swap(P_next);
        p_cnt = mgs_rows(P_blk, r);
    }

    V_rows_out.swap(X_blk);
}

// ============================================================================
// 6. Guhr External-Field / Gavish-Donoho Optimal Singular-Value Shrinkage
// ============================================================================
// Exact Marchenko-Pastur median mu_beta via 64-point Gauss-Legendre / Simpson quadrature + bisection
inline double marchenko_pastur_median(double beta) noexcept {
    beta = std::clamp(beta, 1e-6, 1.0);
    const double sb = std::sqrt(beta);
    const double lp = (1.0 + sb) * (1.0 + sb);
    const double lm = (1.0 - sb) * (1.0 - sb);
    constexpr double kPi = 3.14159265358979323846;

    auto mp_cdf = [&](double x) noexcept -> double {
        if (x <= lm) return 0.0;
        if (x >= lp) return 1.0;
        // 64-step Simpson integration on [lm, x]
        constexpr int N = 64;
        const double h = (x - lm) / static_cast<double>(N);
        auto dens = [&](double t) noexcept -> double {
            const double num = std::max(0.0, (lp - t) * (t - lm));
            return std::sqrt(num) / (2.0 * kPi * beta * std::max(t, 1e-18));
        };
        double sum = dens(lm) + dens(x);
        for (int i = 1; i < N; ++i) {
            const double t = lm + static_cast<double>(i) * h;
            sum += ((i & 1) ? 4.0 : 2.0) * dens(t);
        }
        return std::clamp((h / 3.0) * sum, 0.0, 1.0);
    };

    double lo = lm, hi = lp;
    for (int it = 0; it < 48; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (mp_cdf(mid) < 0.5) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

struct RmtShrinkageReport {
    double beta = 1.0;
    double mp_median_mu = 0.4549;
    double sigma_bulk = 0.0;
    double sigma_plus = 0.0;
    double sigma_minus = 0.0;
    uint32_t num_spikes = 0;
    std::vector<double> shrunk_sv;
};

// Guhr / Gavish-Donoho Frobenius-optimal singular-value shrinkage on whitened W * H_lambda^{1/2}.
// Signals above sigma_plus undergo exact optimal bias correction:
//   sigma_i^* = sqrt((sigma_i^2 - sigma_+^2)(sigma_i^2 - sigma_-^2)) / sigma_i
// Bulk modes <= sigma_plus are shrunk to `gamma_tail * sigma_i` (0.0 for hard Gavish-Donoho cutoff).
inline RmtShrinkageReport optimal_rmt_shrink_sv(
    const std::vector<double>& S, uint32_t M, uint32_t N, double gamma_tail = 0.0)
{
    RmtShrinkageReport rep;
    const size_t K = S.size();
    if (K == 0 || M == 0 || N == 0) return rep;

    rep.beta = static_cast<double>(std::min(M, N)) / static_cast<double>(std::max(M, N));
    rep.mp_median_mu = marchenko_pastur_median(rep.beta);

    // S is assumed descending; pick median safely even if unsorted
    std::vector<double> s_sorted = S;
    std::sort(s_sorted.begin(), s_sorted.end(), std::greater<double>());
    const double s_med = (K & 1u) ? s_sorted[K / 2u] : 0.5 * (s_sorted[K / 2u - 1u] + s_sorted[K / 2u]);

    rep.sigma_bulk  = s_med / std::sqrt(std::max(rep.mp_median_mu, 1e-12));
    const double sb = std::sqrt(rep.beta);
    rep.sigma_plus  = rep.sigma_bulk * (1.0 + sb);
    rep.sigma_minus = rep.sigma_bulk * std::abs(1.0 - sb);

    rep.shrunk_sv.resize(K);
    const double sp2 = rep.sigma_plus * rep.sigma_plus;
    const double sm2 = rep.sigma_minus * rep.sigma_minus;

    for (size_t i = 0; i < K; ++i) {
        const double s = S[i];
        if (s > rep.sigma_plus && s > 1e-15) {
            const double s2 = s * s;
            const double val2 = std::max(0.0, (s2 - sp2) * (s2 - sm2));
            rep.shrunk_sv[i] = std::sqrt(val2) / s;
            ++rep.num_spikes;
        } else {
            rep.shrunk_sv[i] = gamma_tail * s;
        }
    }
    return rep;
}

// Ledoit-Peche / Voiculescu Free-Probability Nonlinear Marchenko-Pastur Shrinkage
// + Baik-Ben Arous-Peche (BBP) Phase-Transition Cutoff for finite-sample whitened spectra.
// When calibration sample count T < N (aspect gamma = min(N / max(T,1), 8.0)), finite-sample
// Wishart noise inflates empirical eigenvalues above true population modes. We evaluate the
// smoothed empirical Stieltjes/Hilbert transform m_hat(lam_i) directly over the observed
// eigenvalues {lam_j = s_j^2} and apply exact nonlinear shrinkage:
//   lam_i* = lam_i / |1 - c - c * lam_i * m_hat(lam_i)|^2   (for spikes > lam_BBP)
//   c_k^2  = max(0, (1 - c / tau_k^2) / (1 + c / tau_k))    (BBP cosine-squared attenuation)
inline RmtShrinkageReport free_prob_nonlinear_mp_shrink(
    const std::vector<double>& S, uint32_t M, uint32_t N, uint32_t T_samples, double gamma_tail = 0.0)
{
    if (T_samples == 0u || S.size() < 4u) {
        return optimal_rmt_shrink_sv(S, M, N, gamma_tail);
    }
    RmtShrinkageReport rep = optimal_rmt_shrink_sv(S, M, N, gamma_tail);
    const size_t K = S.size();
    // Concentration ratio c in (0, 1): effective Wishart distortion of the K-mode whitened subspace
    const double eff_n = static_cast<double>(std::min<uint32_t>(N, std::max<uint32_t>(1u, static_cast<uint32_t>(K))));
    const double c = std::clamp(eff_n / static_cast<double>(std::max<uint32_t>(T_samples, 1u)), 0.01, 0.92);

    // Precompute eigenvalues lam_j = s_j^2 and adaptive kernel bandwidth h_j = lam_j * K^(-0.35)
    std::vector<double> lam(K, 0.0);
    for (size_t i = 0; i < K; ++i) lam[i] = S[i] * S[i];
    const double bw_scale = std::pow(static_cast<double>(K), -0.35);
    const double lam_bbp  = rep.sigma_plus * rep.sigma_plus;
    const double bulk_var = std::max(1e-18, rep.sigma_bulk * rep.sigma_bulk);

    rep.num_spikes = 0u;
    rep.shrunk_sv.assign(K, 0.0);
    for (size_t i = 0; i < K; ++i) {
        const double li = lam[i];
        if (li <= 1e-24) {
            rep.shrunk_sv[i] = 0.0;
            continue;
        }
        if (li <= lam_bbp) {
            // Sub-BBP finite-sample Wishart noise: attenuate aggressively
            rep.shrunk_sv[i] = gamma_tail * S[i];
            continue;
        }
        // Evaluate empirical Stieltjes/Hilbert transform m_hat(li) = Re + i*Im
        double re_m = 0.0;
        double im_m = 0.0;
        for (size_t j = 0; j < K; ++j) {
            const double lj = lam[j];
            const double hj = std::max(1e-12, lj * bw_scale);
            const double diff = lj - li;
            const double denom = diff * diff + hj * hj;
            if (j != i) re_m += diff / denom;
            im_m += hj / denom;
        }
        const double inv_k = 1.0 / static_cast<double>(K);
        re_m *= inv_k;
        im_m *= inv_k;

        // Ledoit-Peche optimal nonlinear shrinkage denominator |1 - c - c * li * m_hat(li)|^2
        const double d_re = 1.0 - c - c * li * re_m;
        const double d_im = -c * li * im_m;
        const double denom2 = std::max(1.0, d_re * d_re + d_im * d_im);
        const double lam_lp = li / denom2;

        // BBP spike cosine-squared alignment factor c_k^2 = max(0, (1 - c/tau^2)/(1 + c/tau))
        const double tau = std::max(1e-6, (li / bulk_var) - 1.0);
        const double bbp_c2 = std::clamp((1.0 - c / (tau * tau + 1e-12)) / (1.0 + c / (tau + 1e-12)), 0.0, 1.0);

        // Blend geometric mean of Ledoit-Peche shrunk eigenvalue and BBP spike alignment (bounded <= li)
        const double lam_star = std::clamp(lam_lp * (0.5 + 0.5 * bbp_c2), 0.0, li);
        rep.shrunk_sv[i] = std::sqrt(lam_star);
        ++rep.num_spikes;
    }
    return rep;
}

// ============================================================================
// 7. Reverse Water-Filling, Marchenko-Pastur Stats & Gaussian O-Information
// ============================================================================
inline double reverse_water_filling_bpw(
    const std::vector<double>& S, uint32_t M, uint32_t N, double target_rel_mse)
{
    const uint32_t dim = std::min(M, N);
    if (dim == 0 || S.empty()) return 0.0;
    std::vector<double> lam(dim, 0.0);
    double total_e = 0.0;
    double max_lam = 0.0;
    for (uint32_t k = 0; k < dim && k < S.size(); ++k) {
        lam[k] = S[k] * S[k];
        total_e += lam[k];
        max_lam = std::max(max_lam, lam[k]);
    }
    if (total_e <= 1e-30 || target_rel_mse >= 1.0) return 0.0;
    if (target_rel_mse <= 0.0) target_rel_mse = 1e-12;

    const double target_err = target_rel_mse * total_e;
    double lo = 0.0, hi = max_lam;
    for (int it = 0; it < 80; ++it) {
        const double mid = 0.5 * (lo + hi);
        double err = 0.0;
        for (double l : lam) err += std::min(l, mid);
        if (err < target_err) lo = mid;
        else hi = mid;
    }
    const double theta = std::max(1e-30, 0.5 * (lo + hi));
    double sum_bits = 0.0;
    for (double l : lam) {
        if (l > theta) sum_bits += 0.5 * std::log2(l / theta);
    }
    return sum_bits / static_cast<double>(dim);
}

struct MarchenkoPasturStats {
    double frob_energy = 0.0;
    double effective_rank = 0.0;     // exp(Shannon entropy of normalized sigma_k^2)
    double stable_rank = 0.0;        // ||W||_F^2 / ||W||_2^2
    double participation_ratio = 0.0;// d_eff = (sum s_k^2)^2 / sum s_k^4
    double mp_edge = 0.0;            // Marchenko-Pastur upper bulk edge sigma_+
    double above_mp_energy_frac = 0.0;
    uint32_t rank_for_968_cos = 0;
    double r_wf_968_bpw = 0.0;
};

inline MarchenkoPasturStats marchenko_pastur_stats(
    const std::vector<double>& S, uint32_t M, uint32_t N)
{
    MarchenkoPasturStats d{};
    const size_t K = S.size();
    if (K == 0 || M == 0 || N == 0) return d;

    std::vector<double> s_desc = S;
    std::sort(s_desc.begin(), s_desc.end(), std::greater<double>());

    double sum_s4 = 0.0;
    for (double s : s_desc) {
        const double e = s * s;
        d.frob_energy += e;
        sum_s4 += e * e;
    }
    if (d.frob_energy <= 1e-30) return d;

    d.stable_rank = d.frob_energy / std::max(s_desc[0] * s_desc[0], 1e-30);
    d.participation_ratio = (d.frob_energy * d.frob_energy) / std::max(sum_s4, 1e-30);

    double ent = 0.0, cum = 0.0;
    const double target_e = 0.968 * 0.968 * d.frob_energy;
    d.rank_for_968_cos = static_cast<uint32_t>(K);
    for (size_t k = 0; k < K; ++k) {
        const double e = s_desc[k] * s_desc[k];
        const double p = e / d.frob_energy;
        if (p > 1e-18) ent -= p * std::log(p);
        cum += e;
        if (d.rank_for_968_cos == K && cum >= target_e) {
            d.rank_for_968_cos = static_cast<uint32_t>(k + 1);
        }
    }
    d.effective_rank = std::exp(ent);

    const double beta = static_cast<double>(std::min(M, N)) / static_cast<double>(std::max(M, N));
    const double mu_beta = marchenko_pastur_median(beta);
    const double s_med = (K & 1u) ? s_desc[K / 2u] : 0.5 * (s_desc[K / 2u - 1u] + s_desc[K / 2u]);
    const double sigma_bulk = s_med / std::sqrt(std::max(mu_beta, 1e-12));
    d.mp_edge = sigma_bulk * (1.0 + std::sqrt(beta));

    double above = 0.0;
    for (double s : s_desc) if (s > d.mp_edge) above += s * s;
    d.above_mp_energy_frac = above / d.frob_energy;
    d.r_wf_968_bpw = reverse_water_filling_bpw(s_desc, M, N, 1.0 - 0.968 * 0.968);
    return d;
}

struct OInformationResult {
    double omega = 0.0; // TC - DTC (>0: redundancy dominated; <0: synergy dominated)
    double tc = 0.0;    // Total Correlation (nats)
    double dtc = 0.0;   // Dual Total Correlation (nats)
    double d_eff = 0.0; // Spectral participation ratio (sum lam)^2 / sum lam^2
};

// Computes Gaussian O-Information (Omega = TC - DTC) and participation ratio d_eff
// from an [d x d] covariance matrix `cov` (regularized by `ridge_rel * mean_diag`).
inline OInformationResult compute_o_information_and_deff(
    const double* cov, uint32_t d, double ridge_rel = 1e-4)
{
    OInformationResult res{};
    if (!cov || d == 0) return res;

    // 1. Eigenvalues for exact participation ratio d_eff = (tr Sigma)^2 / tr(Sigma^2)
    double tr = 0.0, frob2 = 0.0;
    for (uint32_t i = 0; i < d; ++i) {
        tr += std::max(0.0, cov[static_cast<size_t>(i) * d + i]);
        for (uint32_t j = 0; j < d; ++j) {
            const double v = cov[static_cast<size_t>(i) * d + j];
            frob2 += v * v;
        }
    }
    res.d_eff = (frob2 > 1e-30) ? ((tr * tr) / frob2) : 0.0;
    if (d < 2u || tr <= 1e-30) return res;

    // 2. Build regularized correlation matrix R_reg so TC and DTC are scale-invariant
    const double mean_diag = tr / static_cast<double>(d);
    const double floor_diag = std::max(1e-12, ridge_rel * mean_diag);
    std::vector<double> inv_sd(d, 1.0);
    for (uint32_t i = 0; i < d; ++i) {
        inv_sd[i] = 1.0 / std::sqrt(std::max(cov[static_cast<size_t>(i) * d + i], floor_diag));
    }

    std::vector<double> R(static_cast<size_t>(d) * d, 0.0);
    for (uint32_t i = 0; i < d; ++i) {
        for (uint32_t j = 0; j < d; ++j) {
            R[static_cast<size_t>(i) * d + j] = cov[static_cast<size_t>(i) * d + j] * inv_sd[i] * inv_sd[j];
        }
        R[static_cast<size_t>(i) * d + i] = 1.0 + ridge_rel;
    }

    std::vector<double> L;
    if (!cholesky_f64(R.data(), d, L, 0.0)) return res;

    // ln det(R) = 2 * sum_i ln L[i, i]; note marginal variances of R are (1 + ridge_rel)
    const double log_marg = std::log(1.0 + ridge_rel);
    double log_det_R = 0.0;
    for (uint32_t i = 0; i < d; ++i) {
        log_det_R += 2.0 * std::log(L[static_cast<size_t>(i) * d + i]);
    }
    res.tc = 0.5 * (static_cast<double>(d) * log_marg - log_det_R);

    // Precision matrix P = R^{-1} = L^{-T} L^{-1}; diagonal P_ii = || column i of L^{-1} ||_2^2
    // Equivalently solve L * y = e_i for each i and sum y^2!
    double sum_log_pii = 0.0;
    std::vector<double> ei(d, 0.0), yi(d, 0.0);
    for (uint32_t i = 0; i < d; ++i) {
        ei[i] = 1.0;
        // Forward solve L * yi = ei (only rows >= i are nonzero!)
        for (uint32_t r = i; r < d; ++r) {
            double s = (r == i) ? 1.0 : 0.0;
            const double* Lr = L.data() + static_cast<size_t>(r) * d;
            for (uint32_t k = i; k < r; ++k) s -= Lr[k] * yi[k];
            yi[r] = s / Lr[r];
        }
        double pii = 0.0;
        for (uint32_t r = i; r < d; ++r) pii += yi[r] * yi[r];
        sum_log_pii += std::log(std::max(pii, 1e-18));
        ei[i] = 0.0;
    }

    // DTC = H(X) - sum_i H(X_i | X_{-i}) = 0.5 * ln det(R) + 0.5 * sum_i ln P_ii
    res.dtc   = 0.5 * (log_det_R + sum_log_pii);
    res.omega = res.tc - res.dtc;
    return res;
}

} // namespace spectral::math
