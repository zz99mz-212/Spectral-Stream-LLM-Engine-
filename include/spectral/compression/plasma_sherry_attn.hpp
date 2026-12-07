#pragma once
// Spectral-Stream-CPP v6.0 HPC (Upgrade 3): Hybrid PlasmaPhase + Sherry Codec (~1.6 bpw)
// Audited Quality Upgrades:
//   - Applies Hadamard RHT before Sherry 3:4 bulk quantization (and to `x` in GEMV) for higher SNR
//   - FP16 round-trip compensation on suprathermal tail & Debye factors
//   - Includes `dequantize_plasma_sherry()` for exact dense SNR/MSE evaluation

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/avx2_fwht.hpp"
#include "../kernels/avx2_lut_gemm.hpp"
#include "../kernels/avx2_sherry.hpp"
#include "../ops/orthogonal_transform.hpp"
#include "../physics/plasma_phase_codec.hpp"

namespace spectral::compression {

struct PlasmaSherryMatrix {
    size_t rows = 0;
    size_t cols = 0;
    size_t debye_rank = 8;
    uint64_t rht_seed = 0x91A55E44ULL;

    std::vector<uint32_t> tail_row_ptr;
    std::vector<uint16_t> tail_col_idx;
    std::vector<uint16_t> tail_val_f16;

    AlignedVec<float> debye_U;
    AlignedVec<float> debye_V;

    kernels::PackedSherryMatrix bulk_packed;
    kernels::TiledSherryMatrix bulk_sherry;

    double kurtosis_before = 0.0;
    double kurtosis_after_tail = 0.0;
    double outlier_fraction = 0.0;

    size_t serialized_nbytes() const noexcept {
        size_t hdr = 40;
        size_t tail_b = tail_row_ptr.size() * sizeof(uint32_t)
                      + (tail_col_idx.size() + tail_val_f16.size()) * sizeof(uint16_t);
        size_t debye_b = (debye_U.size() + debye_V.size()) * sizeof(uint16_t);
        return hdr + tail_b + debye_b + bulk_sherry.serialized_nbytes();
    }

    double effective_bpw() const noexcept {
        return (rows * cols > 0) ? (8.0 * static_cast<double>(serialized_nbytes()) / static_cast<double>(rows * cols)) : 0.0;
    }
};

inline PlasmaSherryMatrix compress_plasma_sherry(
    const float* W,
    size_t rows,
    size_t cols,
    double tail_sigma_threshold = 3.6,
    size_t debye_rank = 8
) {
    PlasmaSherryMatrix pm;
    pm.rows = rows;
    pm.cols = cols;
    pm.debye_rank = std::min({debye_rank, rows, cols});
    const size_t n = rows * cols;
    pm.kurtosis_before = physics::compute_excess_kurtosis(W, n);

    std::vector<float> abs_w(n);
    for (size_t i = 0; i < n; ++i) abs_w[i] = std::abs(W[i]);
    const size_t mid = n / 2;
    std::nth_element(abs_w.begin(), abs_w.begin() + mid, abs_w.end());
    const float mad_sigma = std::max(1e-7f, 1.4826f * abs_w[mid]);
    const float thresh = static_cast<float>(tail_sigma_threshold) * mad_sigma;

    AlignedVec<float> resid(W, W + n);
    pm.tail_row_ptr.assign(rows + 1, 0u);
    size_t nnz = 0;
    for (size_t r = 0; r < rows; ++r) {
        pm.tail_row_ptr[r] = static_cast<uint32_t>(nnz);
        for (size_t c = 0; c < cols; ++c) {
            float v = resid[r * cols + c];
            if (std::abs(v) > thresh) {
                uint16_t vh = kernels::float_to_f16(v);
                pm.tail_col_idx.push_back(static_cast<uint16_t>(c));
                pm.tail_val_f16.push_back(vh);
                // FP16 round-trip compensation: leave rounding error in residual!
                resid[r * cols + c] = v - kernels::f16_to_float(vh);
                ++nnz;
            }
        }
    }
    pm.tail_row_ptr[rows] = static_cast<uint32_t>(nnz);
    pm.outlier_fraction = static_cast<double>(nnz) / static_cast<double>(std::max<size_t>(1, n));
    pm.kurtosis_after_tail = physics::compute_excess_kurtosis(resid.data(), n);

    pm.debye_U.assign(rows * pm.debye_rank, 0.0f);
    pm.debye_V.assign(pm.debye_rank * cols, 0.0f);
    AlignedVec<float> u(rows), v(cols);

    for (size_t k = 0; k < pm.debye_rank; ++k) {
        // Seed from highest-energy residual row for faster power-iteration convergence
        size_t best_r = k % rows;
        double best_e = -1.0;
        for (size_t r = 0; r < rows; ++r) {
            double e = 0.0;
            const float* rr = resid.data() + r * cols;
            for (size_t c = 0; c < cols; ++c) e += static_cast<double>(rr[c]) * rr[c];
            if (e > best_e) { best_e = e; best_r = r; }
        }
        std::copy(resid.data() + best_r * cols, resid.data() + (best_r + 1) * cols, v.data());

        for (int it = 0; it < 6; ++it) {
            for (size_t r = 0; r < rows; ++r) {
                float s = 0.0f;
                const float* rr = resid.data() + r * cols;
                for (size_t c = 0; c < cols; ++c) s += rr[c] * v[c];
                u[r] = s;
            }
            double nu = 0.0;
            for (float x : u) nu += static_cast<double>(x) * x;
            float inv_u = (nu > 1e-18) ? static_cast<float>(1.0 / std::sqrt(nu)) : 0.0f;
            for (float& x : u) x *= inv_u;

            for (size_t c = 0; c < cols; ++c) v[c] = 0.0f;
            for (size_t r = 0; r < rows; ++r) {
                const float ur = u[r];
                const float* rr = resid.data() + r * cols;
                for (size_t c = 0; c < cols; ++c) v[c] += ur * rr[c];
            }
            double nv = 0.0;
            for (float x : v) nv += static_cast<double>(x) * x;
            float sigma = static_cast<float>(std::sqrt(nv));
            if (it == 5) {
                float inv_v = (sigma > 1e-9f) ? (1.0f / sigma) : 0.0f;
                for (size_t r = 0; r < rows; ++r) {
                    pm.debye_U[r * pm.debye_rank + k] = kernels::f16_to_float(kernels::float_to_f16(u[r] * sigma));
                }
                for (size_t c = 0; c < cols; ++c) {
                    pm.debye_V[k * cols + c] = kernels::f16_to_float(kernels::float_to_f16(v[c] * inv_v));
                }
                for (size_t r = 0; r < rows; ++r) {
                    const float us = pm.debye_U[r * pm.debye_rank + k];
                    float* rr = resid.data() + r * cols;
                    for (size_t c = 0; c < cols; ++c) rr[c] -= us * pm.debye_V[k * cols + c];
                }
            } else {
                float inv_v = (sigma > 1e-9f) ? (1.0f / sigma) : 0.0f;
                for (float& x : v) x *= inv_v;
            }
        }
    }

    // Apply Tier-0 OrthogonalTransformOp (Smooth5MixedRadix if 5-smooth else GsrBlockRht256) before Sherry 3:4 bulk!
    const auto ortho_backend = kernels::factorize_smooth5(cols).valid
        ? ops::OrthogonalBackend::Smooth5MixedRadix
        : ops::OrthogonalBackend::GsrBlockRht256;
    if (cols >= 8) {
        if (pm.rht_seed == 0ULL) pm.rht_seed = kernels::SPECTRAL_SPLITMIX_GAMMA;
        ops::OrthogonalTransformSpec ospec{ortho_backend, pm.rht_seed, static_cast<uint32_t>(cols), {}};
        std::vector<float> scr(std::max<size_t>(32u, cols));
        for (size_t r = 0; r < rows; ++r) {
            ops::apply_orthogonal_forward(ospec, resid.data() + r * cols, scr.data());
        }
    } else {
        pm.rht_seed = 0;
    }

    pm.bulk_packed = kernels::quantize_sherry_matrix(resid.data(), rows, cols, true);
    pm.bulk_sherry = kernels::TiledSherryMatrix::from_packed(pm.bulk_packed);
    return pm;
}

inline void dequantize_plasma_sherry(const PlasmaSherryMatrix& pm, float* out_W) {
    kernels::dequantize_sherry_matrix(pm.bulk_packed, out_W);
    const bool do_ortho = (pm.rht_seed != 0 && pm.cols >= 8);
    ops::OrthogonalTransformSpec ospec{};
    std::vector<float> scr;
    if (do_ortho) {
        const auto ortho_backend = kernels::factorize_smooth5(pm.cols).valid
            ? ops::OrthogonalBackend::Smooth5MixedRadix
            : ops::OrthogonalBackend::GsrBlockRht256;
        ospec = ops::OrthogonalTransformSpec{ortho_backend, pm.rht_seed, static_cast<uint32_t>(pm.cols), {}};
        scr.resize(std::max<size_t>(32u, pm.cols));
    }
    for (size_t r = 0; r < pm.rows; ++r) {
        float* wr = out_W + r * pm.cols;
        if (do_ortho) {
            ops::apply_orthogonal_transpose(ospec, wr, scr.data());
        }
        if (pm.debye_rank > 0u) {
            const float* u_row = pm.debye_U.data() + r * pm.debye_rank;
            const float* v_base = pm.debye_V.data();
#if defined(__AVX2__) && defined(__FMA__)
            size_t k = 0u;
            for (; k + 4u <= pm.debye_rank; k += 4u) {
                const __m256 u0 = _mm256_set1_ps(u_row[k]);
                const __m256 u1 = _mm256_set1_ps(u_row[k + 1u]);
                const __m256 u2 = _mm256_set1_ps(u_row[k + 2u]);
                const __m256 u3 = _mm256_set1_ps(u_row[k + 3u]);
                const float* v0 = v_base + (k + 0u) * pm.cols;
                const float* v1 = v_base + (k + 1u) * pm.cols;
                const float* v2 = v_base + (k + 2u) * pm.cols;
                const float* v3 = v_base + (k + 3u) * pm.cols;
                size_t c = 0u;
                for (; c + 16u <= pm.cols; c += 16u) {
                    __m256 w0 = _mm256_loadu_ps(wr + c);
                    __m256 w1 = _mm256_loadu_ps(wr + c + 8u);
                    w0 = _mm256_fmadd_ps(u0, _mm256_loadu_ps(v0 + c),      w0);
                    w1 = _mm256_fmadd_ps(u0, _mm256_loadu_ps(v0 + c + 8u), w1);
                    w0 = _mm256_fmadd_ps(u1, _mm256_loadu_ps(v1 + c),      w0);
                    w1 = _mm256_fmadd_ps(u1, _mm256_loadu_ps(v1 + c + 8u), w1);
                    w0 = _mm256_fmadd_ps(u2, _mm256_loadu_ps(v2 + c),      w0);
                    w1 = _mm256_fmadd_ps(u2, _mm256_loadu_ps(v2 + c + 8u), w1);
                    w0 = _mm256_fmadd_ps(u3, _mm256_loadu_ps(v3 + c),      w0);
                    w1 = _mm256_fmadd_ps(u3, _mm256_loadu_ps(v3 + c + 8u), w1);
                    _mm256_storeu_ps(wr + c,      w0);
                    _mm256_storeu_ps(wr + c + 8u, w1);
                }
                for (; c + 8u <= pm.cols; c += 8u) {
                    __m256 w0 = _mm256_loadu_ps(wr + c);
                    w0 = _mm256_fmadd_ps(u0, _mm256_loadu_ps(v0 + c), w0);
                    w0 = _mm256_fmadd_ps(u1, _mm256_loadu_ps(v1 + c), w0);
                    w0 = _mm256_fmadd_ps(u2, _mm256_loadu_ps(v2 + c), w0);
                    w0 = _mm256_fmadd_ps(u3, _mm256_loadu_ps(v3 + c), w0);
                    _mm256_storeu_ps(wr + c, w0);
                }
                for (; c < pm.cols; ++c) {
                    wr[c] += u_row[k] * v0[c] + u_row[k + 1u] * v1[c] + u_row[k + 2u] * v2[c] + u_row[k + 3u] * v3[c];
                }
            }
            for (; k < pm.debye_rank; ++k) {
                const float uk = u_row[k];
                const __m256 vuk = _mm256_set1_ps(uk);
                const float* vk = v_base + k * pm.cols;
                size_t c = 0u;
                for (; c + 32u <= pm.cols; c += 32u) {
                    _mm256_storeu_ps(wr + c,       _mm256_fmadd_ps(vuk, _mm256_loadu_ps(vk + c),       _mm256_loadu_ps(wr + c)));
                    _mm256_storeu_ps(wr + c + 8u,  _mm256_fmadd_ps(vuk, _mm256_loadu_ps(vk + c + 8u),  _mm256_loadu_ps(wr + c + 8u)));
                    _mm256_storeu_ps(wr + c + 16u, _mm256_fmadd_ps(vuk, _mm256_loadu_ps(vk + c + 16u), _mm256_loadu_ps(wr + c + 16u)));
                    _mm256_storeu_ps(wr + c + 24u, _mm256_fmadd_ps(vuk, _mm256_loadu_ps(vk + c + 24u), _mm256_loadu_ps(wr + c + 24u)));
                }
                for (; c + 8u <= pm.cols; c += 8u) {
                    _mm256_storeu_ps(wr + c, _mm256_fmadd_ps(vuk, _mm256_loadu_ps(vk + c), _mm256_loadu_ps(wr + c)));
                }
                for (; c < pm.cols; ++c) wr[c] += uk * vk[c];
            }
#else
            for (size_t k = 0u; k < pm.debye_rank; ++k) {
                const float uk = u_row[k];
                const float* vk = v_base + k * pm.cols;
                for (size_t c = 0u; c < pm.cols; ++c) wr[c] += uk * vk[c];
            }
#endif
        }
        uint32_t p = pm.tail_row_ptr[r];
        const uint32_t pend = pm.tail_row_ptr[r + 1u];
#if defined(__AVX2__) && defined(__FMA__)
        alignas(32) float tvals[8];
        for (; p + 8u <= pend; p += 8u) {
            _mm256_store_ps(tvals, kernels::unpack_f16x8_avx2(pm.tail_val_f16.data() + p));
            for (uint32_t j = 0u; j < 8u; ++j) {
                wr[pm.tail_col_idx[p + j]] += tvals[j];
            }
        }
#endif
        for (; p < pend; ++p) {
            wr[pm.tail_col_idx[p]] += kernels::f16_to_float(pm.tail_val_f16[p]);
        }
    }
}

inline void gemv_plasma_sherry_avx2(
    const PlasmaSherryMatrix& pm,
    const float* x,
    float* y
) {
    AlignedVec<float> x_rot(x, x + pm.cols);
    if (pm.rht_seed != 0 && pm.cols >= 8) {
        const auto ortho_backend = kernels::factorize_smooth5(pm.cols).valid
            ? ops::OrthogonalBackend::Smooth5MixedRadix
            : ops::OrthogonalBackend::GsrBlockRht256;
        ops::OrthogonalTransformSpec ospec{ortho_backend, pm.rht_seed, static_cast<uint32_t>(pm.cols), {}};
        std::vector<float> scr(std::max<size_t>(32u, pm.cols));
        ops::apply_orthogonal_forward(ospec, x_rot.data(), scr.data());
    }
    kernels::SherryActivationLut lut;
    kernels::build_sherry_activation_lut(x_rot.data(), pm.cols, lut);
    kernels::gemv_sherry_tiled_avx2(pm.bulk_sherry, lut, y);

    if (pm.debye_rank > 0) {
        AlignedVec<float> z(pm.debye_rank, 0.0f);
        for (size_t k = 0; k < pm.debye_rank; ++k) {
            z[k] = kernels::dot_f32_avx2(pm.debye_V.data() + k * pm.cols, x, pm.cols);
        }
        for (size_t r = 0; r < pm.rows; ++r) {
            y[r] += kernels::dot_f32_avx2(pm.debye_U.data() + r * pm.debye_rank, z.data(), pm.debye_rank);
        }
    }

    for (size_t r = 0; r < pm.rows; ++r) {
        const uint32_t beg = pm.tail_row_ptr[r];
        const uint32_t end = pm.tail_row_ptr[r + 1];
        float s = 0.0f;
        for (uint32_t p = beg; p < end; ++p) {
            s += kernels::f16_to_float(pm.tail_val_f16[p]) * x[pm.tail_col_idx[p]];
        }
        y[r] += s;
    }
}

// PlasmaPhase-v12 + Sherry 3:4 (Smooth5/GSR-RHT + 4B delta-COO selected by |dW|*sqrt(H_jj) + M=2 14-YMM)
struct PlasmaSherryMatrixV12 {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t debye_rank = 8;
    ops::OrthogonalBackend ortho_backend = ops::OrthogonalBackend::GsrBlockRht256;
    uint64_t rht_seed = 0x91A55E12ULL;

    AlignedVec<float> debye_U;
    AlignedVec<float> debye_V;
    kernels::PackedSherryMatrix bulk_packed;
    kernels::TiledSherryMatrix  bulk_sherry;
    std::vector<physics::PlasmaDeltaCoo4B> delta_coo;

    size_t serialized_nbytes() const noexcept {
        return 32u + (debye_U.size() + debye_V.size()) * sizeof(uint16_t)
             + bulk_packed.serialized_nbytes()
             + 4u + delta_coo.size() * sizeof(physics::PlasmaDeltaCoo4B);
    }
};

inline PlasmaSherryMatrixV12 compress_plasma_sherry_v12(
    const float* W, uint32_t rows, uint32_t cols,
    const float* H_diag = nullptr,
    double sparse_frac = 0.005,
    uint32_t debye_rank = 8u,
    uint64_t seed = 0x91A55E12ULL)
{
    PlasmaSherryMatrixV12 pm;
    pm.rows = rows;
    pm.cols = cols;
    pm.debye_rank = std::min({debye_rank, rows, cols});
    pm.ortho_backend = kernels::factorize_smooth5(cols).valid
        ? ops::OrthogonalBackend::Smooth5MixedRadix
        : ops::OrthogonalBackend::GsrBlockRht256;
    pm.rht_seed = (seed != 0ULL) ? seed : kernels::SPECTRAL_SPLITMIX_GAMMA;

    const size_t n = static_cast<size_t>(rows) * cols;
    AlignedVec<float> resid(W, W + n);

    pm.debye_U.assign(static_cast<size_t>(rows) * pm.debye_rank, 0.0f);
    pm.debye_V.assign(static_cast<size_t>(pm.debye_rank) * cols, 0.0f);
    AlignedVec<float> u(rows), v(cols);
    for (uint32_t k = 0u; k < pm.debye_rank; ++k) {
        for (uint32_t c = 0u; c < cols; ++c) {
            const float hw = H_diag ? std::sqrt(std::max(1e-12f, H_diag[c])) : 1.0f;
            v[c] = resid[static_cast<size_t>(k % rows) * cols + c] * hw;
        }
        double nv = kernels::dot_f32_avx2(v.data(), v.data(), cols);
        float inv_v = (nv > 1e-18) ? static_cast<float>(1.0 / std::sqrt(nv)) : 0.0f;
        for (float& x : v) x *= inv_v;
        for (int it = 0; it < 4; ++it) {
            for (uint32_t r = 0u; r < rows; ++r) u[r] = kernels::dot_f32_avx2(resid.data() + static_cast<size_t>(r) * cols, v.data(), cols);
            double nu = kernels::dot_f32_avx2(u.data(), u.data(), rows);
            float inv_u = (nu > 1e-18) ? static_cast<float>(1.0 / std::sqrt(nu)) : 0.0f;
            for (float& x : u) x *= inv_u;
            std::fill(v.begin(), v.end(), 0.0f);
            for (uint32_t r = 0u; r < rows; ++r) {
                const float ur = u[r];
                const float* rr = resid.data() + static_cast<size_t>(r) * cols;
                for (uint32_t c = 0u; c < cols; ++c) v[c] += ur * rr[c];
            }
            nv = kernels::dot_f32_avx2(v.data(), v.data(), cols);
            float sig = static_cast<float>(std::sqrt(nv));
            inv_v = (sig > 1e-12f) ? (1.0f / sig) : 0.0f;
            if (it == 3) {
                for (uint32_t r = 0u; r < rows; ++r) pm.debye_U[static_cast<size_t>(r) * pm.debye_rank + k] = kernels::f16_to_float(kernels::float_to_f16(u[r] * sig));
                for (uint32_t c = 0u; c < cols; ++c) pm.debye_V[static_cast<size_t>(k) * cols + c] = kernels::f16_to_float(kernels::float_to_f16(v[c] * inv_v));
                for (uint32_t r = 0u; r < rows; ++r) {
                    const float us = pm.debye_U[static_cast<size_t>(r) * pm.debye_rank + k];
                    float* rr = resid.data() + static_cast<size_t>(r) * cols;
                    for (uint32_t c = 0u; c < cols; ++c) rr[c] -= us * pm.debye_V[static_cast<size_t>(k) * cols + c];
                }
            } else {
                for (float& x : v) x *= inv_v;
            }
        }
    }

    ops::OrthogonalTransformSpec ospec{pm.ortho_backend, pm.rht_seed, cols, {}};
    std::vector<float> scr(std::max(32u, cols));
    for (uint32_t r = 0u; r < rows; ++r) {
        ops::apply_orthogonal_forward(ospec, resid.data() + static_cast<size_t>(r) * cols, scr.data());
    }

    pm.bulk_packed = kernels::quantize_sherry_matrix(resid.data(), rows, cols, true);
    pm.bulk_sherry = kernels::TiledSherryMatrix::from_packed(pm.bulk_packed);

    if (sparse_frac > 0.0) {
        AlignedVec<float> W_hat(n, 0.0f);
        kernels::dequantize_sherry_matrix(pm.bulk_packed, W_hat.data());
        for (uint32_t r = 0u; r < rows; ++r) {
            ops::apply_orthogonal_transpose(ospec, W_hat.data() + static_cast<size_t>(r) * cols, scr.data());
            float* wh = W_hat.data() + static_cast<size_t>(r) * cols;
            for (uint32_t k = 0u; k < pm.debye_rank; ++k) {
                const float uk = pm.debye_U[static_cast<size_t>(r) * pm.debye_rank + k];
                const float* vk = pm.debye_V.data() + static_cast<size_t>(k) * cols;
                for (uint32_t c = 0u; c < cols; ++c) wh[c] += uk * vk[c];
            }
        }
        std::vector<float> score(n);
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t c = 0u; c < cols; ++c) {
                const float hw = H_diag ? std::sqrt(std::max(1e-12f, H_diag[c])) : 1.0f;
                const size_t idx = static_cast<size_t>(r) * cols + c;
                score[idx] = std::abs(W[idx] - W_hat[idx]) * hw;
            }
        }
        const size_t k_keep = std::max<size_t>(1u, static_cast<size_t>(std::llround(static_cast<double>(n) * sparse_frac)));
        const size_t nth = (n > k_keep) ? (n - k_keep) : 0u;
        std::vector<float> tmp_s = score;
        std::nth_element(tmp_s.begin(), tmp_s.begin() + static_cast<std::ptrdiff_t>(nth), tmp_s.end());
        const float thresh = tmp_s[nth];

        size_t prev_lin = 0u, kept = 0u;
        for (size_t idx = 0u; idx < n && kept < k_keep; ++idx) {
            if (score[idx] >= thresh && score[idx] > 1e-9f) {
                size_t delta = idx - prev_lin;
                while (delta >= 65535u) {
                    pm.delta_coo.push_back(physics::PlasmaDeltaCoo4B{65535u, 0u});
                    delta -= 65535u;
                }
                pm.delta_coo.push_back(physics::PlasmaDeltaCoo4B{
                    static_cast<uint16_t>(delta),
                    kernels::float_to_f16(W[idx] - W_hat[idx])
                });
                prev_lin = idx;
                ++kept;
            }
        }
    }
    return pm;
}

inline void dequantize_plasma_sherry_v12(const PlasmaSherryMatrixV12& pm, float* out_W) {
    kernels::dequantize_sherry_matrix(pm.bulk_packed, out_W);
    ops::OrthogonalTransformSpec ospec{pm.ortho_backend, pm.rht_seed, pm.cols, {}};
    std::vector<float> scr(std::max(32u, pm.cols));
    for (uint32_t r = 0u; r < pm.rows; ++r) {
        float* wr = out_W + static_cast<size_t>(r) * pm.cols;
        ops::apply_orthogonal_transpose(ospec, wr, scr.data());
        if (pm.debye_rank > 0u) {
            const float* u_row = pm.debye_U.data() + static_cast<size_t>(r) * pm.debye_rank;
            const float* v_base = pm.debye_V.data();
#if defined(__AVX2__) && defined(__FMA__)
            uint32_t k = 0u;
            for (; k + 4u <= pm.debye_rank; k += 4u) {
                const __m256 u0 = _mm256_set1_ps(u_row[k]);
                const __m256 u1 = _mm256_set1_ps(u_row[k + 1u]);
                const __m256 u2 = _mm256_set1_ps(u_row[k + 2u]);
                const __m256 u3 = _mm256_set1_ps(u_row[k + 3u]);
                const float* v0 = v_base + static_cast<size_t>(k + 0u) * pm.cols;
                const float* v1 = v_base + static_cast<size_t>(k + 1u) * pm.cols;
                const float* v2 = v_base + static_cast<size_t>(k + 2u) * pm.cols;
                const float* v3 = v_base + static_cast<size_t>(k + 3u) * pm.cols;
                uint32_t c = 0u;
                for (; c + 16u <= pm.cols; c += 16u) {
                    __m256 w0 = _mm256_loadu_ps(wr + c);
                    __m256 w1 = _mm256_loadu_ps(wr + c + 8u);
                    w0 = _mm256_fmadd_ps(u0, _mm256_loadu_ps(v0 + c),      w0);
                    w1 = _mm256_fmadd_ps(u0, _mm256_loadu_ps(v0 + c + 8u), w1);
                    w0 = _mm256_fmadd_ps(u1, _mm256_loadu_ps(v1 + c),      w0);
                    w1 = _mm256_fmadd_ps(u1, _mm256_loadu_ps(v1 + c + 8u), w1);
                    w0 = _mm256_fmadd_ps(u2, _mm256_loadu_ps(v2 + c),      w0);
                    w1 = _mm256_fmadd_ps(u2, _mm256_loadu_ps(v2 + c + 8u), w1);
                    w0 = _mm256_fmadd_ps(u3, _mm256_loadu_ps(v3 + c),      w0);
                    w1 = _mm256_fmadd_ps(u3, _mm256_loadu_ps(v3 + c + 8u), w1);
                    _mm256_storeu_ps(wr + c,      w0);
                    _mm256_storeu_ps(wr + c + 8u, w1);
                }
                for (; c + 8u <= pm.cols; c += 8u) {
                    __m256 w0 = _mm256_loadu_ps(wr + c);
                    w0 = _mm256_fmadd_ps(u0, _mm256_loadu_ps(v0 + c), w0);
                    w0 = _mm256_fmadd_ps(u1, _mm256_loadu_ps(v1 + c), w0);
                    w0 = _mm256_fmadd_ps(u2, _mm256_loadu_ps(v2 + c), w0);
                    w0 = _mm256_fmadd_ps(u3, _mm256_loadu_ps(v3 + c), w0);
                    _mm256_storeu_ps(wr + c, w0);
                }
                for (; c < pm.cols; ++c) {
                    wr[c] += u_row[k] * v0[c] + u_row[k + 1u] * v1[c] + u_row[k + 2u] * v2[c] + u_row[k + 3u] * v3[c];
                }
            }
            for (; k < pm.debye_rank; ++k) {
                const float uk = u_row[k];
                const __m256 vuk = _mm256_set1_ps(uk);
                const float* vk = v_base + static_cast<size_t>(k) * pm.cols;
                uint32_t c = 0u;
                for (; c + 32u <= pm.cols; c += 32u) {
                    _mm256_storeu_ps(wr + c,       _mm256_fmadd_ps(vuk, _mm256_loadu_ps(vk + c),       _mm256_loadu_ps(wr + c)));
                    _mm256_storeu_ps(wr + c + 8u,  _mm256_fmadd_ps(vuk, _mm256_loadu_ps(vk + c + 8u),  _mm256_loadu_ps(wr + c + 8u)));
                    _mm256_storeu_ps(wr + c + 16u, _mm256_fmadd_ps(vuk, _mm256_loadu_ps(vk + c + 16u), _mm256_loadu_ps(wr + c + 16u)));
                    _mm256_storeu_ps(wr + c + 24u, _mm256_fmadd_ps(vuk, _mm256_loadu_ps(vk + c + 24u), _mm256_loadu_ps(wr + c + 24u)));
                }
                for (; c + 8u <= pm.cols; c += 8u) {
                    _mm256_storeu_ps(wr + c, _mm256_fmadd_ps(vuk, _mm256_loadu_ps(vk + c), _mm256_loadu_ps(wr + c)));
                }
                for (; c < pm.cols; ++c) wr[c] += uk * vk[c];
            }
#else
            for (uint32_t k = 0u; k < pm.debye_rank; ++k) {
                const float uk = u_row[k];
                const float* vk = v_base + static_cast<size_t>(k) * pm.cols;
                for (uint32_t c = 0u; c < pm.cols; ++c) wr[c] += uk * vk[c];
            }
#endif
        }
    }
    size_t lin = 0u;
    const size_t n = static_cast<size_t>(pm.rows) * pm.cols;
    for (const auto& e : pm.delta_coo) {
        lin += e.delta_idx;
        if (lin < n && e.val_f16 != 0u) out_W[lin] += kernels::f16_to_float(e.val_f16);
    }
}

inline void gemv_plasma_sherry_v12_avx2(const PlasmaSherryMatrixV12& pm, const float* x, float* y) {
    AlignedVec<float> x_rot(x, x + pm.cols);
    ops::OrthogonalTransformSpec ospec{pm.ortho_backend, pm.rht_seed, pm.cols, {}};
    std::vector<float> scr(std::max(32u, pm.cols));
    ops::apply_orthogonal_forward(ospec, x_rot.data(), scr.data());

    kernels::SherryActivationLut lut;
    kernels::build_sherry_activation_lut(x_rot.data(), pm.cols, lut);
    kernels::gemv_sherry_tiled_avx2(pm.bulk_sherry, lut, y);

    if (pm.debye_rank > 0u) {
        AlignedVec<float> z(pm.debye_rank, 0.0f);
        for (uint32_t k = 0u; k < pm.debye_rank; ++k) {
            z[k] = kernels::dot_f32_avx2(pm.debye_V.data() + static_cast<size_t>(k) * pm.cols, x, pm.cols);
        }
        for (uint32_t r = 0u; r < pm.rows; ++r) {
            y[r] += kernels::dot_f32_avx2(pm.debye_U.data() + static_cast<size_t>(r) * pm.debye_rank, z.data(), pm.debye_rank);
        }
    }
    size_t lin = 0u;
    const size_t n = static_cast<size_t>(pm.rows) * pm.cols;
    for (const auto& e : pm.delta_coo) {
        lin += e.delta_idx;
        if (lin < n && e.val_f16 != 0u) {
            const uint32_t r = static_cast<uint32_t>(lin / pm.cols);
            const uint32_t c = static_cast<uint32_t>(lin - static_cast<size_t>(r) * pm.cols);
            y[r] += kernels::f16_to_float(e.val_f16) * x[c];
        }
    }
}

inline void gemm_plasma_sherry_m2_avx2(const PlasmaSherryMatrixV12& pm, const float* X2, float* Y2) {
    ops::OrthogonalTransformSpec ospec{pm.ortho_backend, pm.rht_seed, pm.cols, {}};
    std::vector<float> scr(std::max(32u, pm.cols));
    kernels::SherryActivationLut luts[2];
    for (int m = 0; m < 2; ++m) {
        AlignedVec<float> x_rot(X2 + m * pm.cols, X2 + (m + 1) * pm.cols);
        ops::apply_orthogonal_forward(ospec, x_rot.data(), scr.data());
        kernels::build_sherry_activation_lut(x_rot.data(), pm.cols, luts[m]);
    }
    kernels::gemm_sherry_tiled_m2_avx2(pm.bulk_sherry, luts, Y2);
    for (int m = 0; m < 2; ++m) {
        const float* x = X2 + m * pm.cols;
        float* y = Y2 + m * pm.rows;
        if (pm.debye_rank > 0u) {
            AlignedVec<float> z(pm.debye_rank, 0.0f);
            for (uint32_t k = 0u; k < pm.debye_rank; ++k) {
                z[k] = kernels::dot_f32_avx2(pm.debye_V.data() + static_cast<size_t>(k) * pm.cols, x, pm.cols);
            }
            for (uint32_t r = 0u; r < pm.rows; ++r) {
                y[r] += kernels::dot_f32_avx2(pm.debye_U.data() + static_cast<size_t>(r) * pm.debye_rank, z.data(), pm.debye_rank);
            }
        }
        size_t lin = 0u;
        const size_t n = static_cast<size_t>(pm.rows) * pm.cols;
        for (const auto& e : pm.delta_coo) {
            lin += e.delta_idx;
            if (lin < n && e.val_f16 != 0u) {
                const uint32_t r = static_cast<uint32_t>(lin / pm.cols);
                const uint32_t c = static_cast<uint32_t>(lin - static_cast<size_t>(r) * pm.cols);
                y[r] += kernels::f16_to_float(e.val_f16) * x[c];
            }
        }
    }
}

// ============================================================================
// Phase 6 Frontier Extension (Section 18.4):
// Zero-Alloc AVX2 Grouped `wo_a -> wo_b` Projection Helper
//   - Pre-sized reusable scratchpad (`PlasmaSherryScratch`) -> 0 heap allocs on decode hot path
//   - Clean `gemv_plasma_sherry_avx2` overloads for single matrix and grouped `wo_a -> wo_b`
// ============================================================================

struct PlasmaSherryScratch {
    AlignedVec<float>          x_rot;
    AlignedVec<float>          ortho_scr;
    AlignedVec<float>          debye_z;
    AlignedVec<float>          mid_buf; // [o_groups * o_lora_rank]
    kernels::SherryActivationLut lut;

    void ensure(size_t max_cols, size_t max_rank, size_t total_mid = 0u) {
        if (x_rot.size() < max_cols) x_rot.resize(max_cols, 0.0f);
        const size_t scr_need = std::max<size_t>(32u, max_cols);
        if (ortho_scr.size() < scr_need) ortho_scr.resize(scr_need, 0.0f);
        if (debye_z.size() < max_rank) debye_z.resize(max_rank, 0.0f);
        if (total_mid > 0u && mid_buf.size() < total_mid) mid_buf.resize(total_mid, 0.0f);
    }
};

// Zero-alloc AVX2 GEMV overload for PlasmaSherryMatrix using caller-owned scratchpad
inline void gemv_plasma_sherry_avx2(
    const PlasmaSherryMatrix& pm,
    const float* __restrict x,
    float* __restrict y,
    PlasmaSherryScratch& scratch) noexcept
{
    if (pm.rows == 0u || pm.cols == 0u || !x || !y) return;
    std::memcpy(scratch.x_rot.data(), x, pm.cols * sizeof(float));
    if (pm.rht_seed != 0ULL && pm.cols >= 8u) {
        const auto ortho_backend = kernels::factorize_smooth5(pm.cols).valid
            ? ops::OrthogonalBackend::Smooth5MixedRadix
            : ops::OrthogonalBackend::GsrBlockRht256;
        ops::OrthogonalTransformSpec ospec{ortho_backend, pm.rht_seed, static_cast<uint32_t>(pm.cols), {}};
        ops::apply_orthogonal_forward(ospec, scratch.x_rot.data(), scratch.ortho_scr.data());
    }
    kernels::build_sherry_activation_lut(scratch.x_rot.data(), pm.cols, scratch.lut);
    kernels::gemv_sherry_tiled_avx2(pm.bulk_sherry, scratch.lut, y);

    if (pm.debye_rank > 0u) {
        float* z = scratch.debye_z.data();
        for (size_t k = 0u; k < pm.debye_rank; ++k) {
            z[k] = kernels::dot_f32_avx2(pm.debye_V.data() + k * pm.cols, x, pm.cols);
        }
        for (size_t r = 0u; r < pm.rows; ++r) {
            y[r] += kernels::dot_f32_avx2(pm.debye_U.data() + r * pm.debye_rank, z, pm.debye_rank);
        }
    }

    for (size_t r = 0u; r < pm.rows; ++r) {
        const uint32_t beg = pm.tail_row_ptr[r];
        const uint32_t end = pm.tail_row_ptr[r + 1u];
        float s = 0.0f;
        for (uint32_t p = beg; p < end; ++p) {
            s += kernels::f16_to_float(pm.tail_val_f16[p]) * x[pm.tail_col_idx[p]];
        }
        y[r] += s;
    }
}

struct PlasmaSherryGroupedWo {
    uint32_t o_groups     = 0u; // e.g. 8
    uint32_t o_lora_rank  = 0u; // e.g. 1024
    uint32_t group_in_dim = 0u; // e.g. 4096
    uint32_t hidden_size  = 0u; // e.g. 5120

    // Block-diagonal stage 1: wo_a_groups[g] is [o_lora_rank x group_in_dim]
    std::vector<PlasmaSherryMatrix> wo_a_groups;
    // Dense stage 2: wo_b is [hidden_size x (o_groups * o_lora_rank)]
    PlasmaSherryMatrix wo_b;

    void prepare_scratch(PlasmaSherryScratch& scratch) const {
        const size_t total_mid = static_cast<size_t>(o_groups) * o_lora_rank;
        size_t max_cols = std::max<size_t>(group_in_dim, total_mid);
        size_t max_rank = wo_b.debye_rank;
        for (const auto& g : wo_a_groups) {
            max_cols = std::max(max_cols, g.cols);
            max_rank = std::max(max_rank, g.debye_rank);
        }
        scratch.ensure(max_cols, max_rank, total_mid);
    }
};

// Zero-alloc AVX2 grouped `wo_a -> wo_b` output projection helper:
//   Stage 1: for g in [0, o_groups): mid[g * o_lora_rank ..] = wo_a[g] * o_flat[g * group_in_dim ..]
//   Stage 2: y_out[0 .. hidden_size) = wo_b * mid[0 .. o_groups * o_lora_rank)
inline void gemv_plasma_sherry_avx2(
    const PlasmaSherryGroupedWo& wo,
    const float* __restrict o_flat,
    float* __restrict y_out,
    PlasmaSherryScratch& scratch) noexcept
{
    if (wo.o_groups == 0u || wo.wo_a_groups.size() < wo.o_groups || !o_flat || !y_out) return;
    float* mid = scratch.mid_buf.data();
    for (uint32_t g = 0u; g < wo.o_groups; ++g) {
        const float* x_g = o_flat + static_cast<size_t>(g) * wo.group_in_dim;
        float*       m_g = mid    + static_cast<size_t>(g) * wo.o_lora_rank;
        gemv_plasma_sherry_avx2(wo.wo_a_groups[g], x_g, m_g, scratch);
    }
    gemv_plasma_sherry_avx2(wo.wo_b, mid, y_out, scratch);
}

} // namespace spectral::compression
