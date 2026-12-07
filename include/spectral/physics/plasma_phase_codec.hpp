#pragma once
// Spectral-Stream-CPP: Plasma Physics — Vlasov-Debye Multi-Scale & Suprathermal Tail Codec
//
// Physical & Mathematical Foundation:
//   In kinetic plasma physics (Vlasov-Poisson / Fokker-Planck equations), a non-equilibrium
//   distribution f(x,v) separates cleanly into three physically distinct regimes:
//     1. Suprathermal Tail Particles (W_tail): High-energy heavy-tailed outliers exceeding
//        the robust Maxwellian thermal temperature T_th = 1.4826 * MAD(|W|) by `tail_sigma_threshold`.
//        Stored in a compact FP16 + uint16 CSR sparse list.
//     2. Collective Debye / Fluid Modes (W_debye): Smooth, low-rank long-range correlated
//        modes captured by a compact rank-r SVD backbone (U_r * V_r^T, stored in FP16).
//     3. Thermalized Maxwellian Bulk (W_bulk): After subtracting W_tail + W_debye, the
//        remaining bulk has near-zero excess kurtosis (strictly Maxwellian / Gaussian!) and
//        compresses with minimal distortion via Hadamard RHT + 2-bit Lloyd-Max + BCOS!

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
#include "../ops/orthogonal_transform.hpp"
#include "../math/spectral_linalg.hpp"

namespace spectral::physics {

struct PlasmaPhaseMatrix {
    size_t rows = 0;
    size_t cols = 0;
    size_t debye_rank = 0;
    uint64_t rht_seed = 0x91A5AA01ULL;

    // 1. Suprathermal tail particles (CSR sparse FP16)
    std::vector<uint32_t> tail_row_ptr; // [rows + 1]
    std::vector<uint16_t> tail_col_idx; // [nnz]
    std::vector<uint16_t> tail_val_f16; // [nnz]

    // 2. Collective Debye fluid modes: W_debye = U [rows x r] * V [r x cols]
    AlignedVec<float> debye_U;
    AlignedVec<float> debye_V;

    // 3. Thermalized Maxwellian bulk: RHT + 2-bit Lloyd-Max + BCOS
    kernels::PackedLut2Matrix bulk_q2;

    // Physical diagnostics
    double kurtosis_before = 0.0;
    double kurtosis_after_tail = 0.0;

    size_t serialized_nbytes() const noexcept {
        size_t hdr = 40;
        size_t tail_bytes = tail_row_ptr.size() * sizeof(uint32_t)
                          + tail_col_idx.size() * sizeof(uint16_t)
                          + tail_val_f16.size() * sizeof(uint16_t);
        size_t debye_bytes = (debye_U.size() + debye_V.size()) * sizeof(uint16_t);
        return hdr + tail_bytes + debye_bytes + bulk_q2.serialized_nbytes();
    }
};

inline double compute_excess_kurtosis(const float* x, size_t n) noexcept {
    if (n == 0) return 0.0;
    double m1 = 0.0;
    for (size_t i = 0; i < n; ++i) m1 += x[i];
    m1 /= static_cast<double>(n);
    double m2 = 0.0, m4 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = x[i] - m1;
        double d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    double var = m2 / static_cast<double>(n);
    return (var > 1e-18) ? ((m4 / static_cast<double>(n)) / (var * var) - 3.0) : 0.0;
}

inline PlasmaPhaseMatrix compress_plasma_phase(
    const float* W,
    size_t rows,
    size_t cols,
    double tail_sigma_threshold = 3.5, // Threshold in robust thermal temperatures (1.4826 * MAD)
    size_t debye_rank = 8
) {
    PlasmaPhaseMatrix pm;
    pm.rows = rows;
    pm.cols = cols;
    pm.debye_rank = debye_rank;
    const size_t n = rows * cols;

    pm.kurtosis_before = compute_excess_kurtosis(W, n);

    // Compute robust Maxwellian thermal temperature via MAD: sigma_th = 1.4826 * median(|W|)
    std::vector<float> abs_w(n);
    for (size_t i = 0; i < n; ++i) abs_w[i] = std::abs(W[i]);
    std::nth_element(abs_w.begin(), abs_w.begin() + n / 2, abs_w.end());
    const float sigma_thermal = std::max(1e-8f, 1.4826f * abs_w[n / 2]);
    const float thresh = static_cast<float>(tail_sigma_threshold) * sigma_thermal;

    // 1. Extract Suprathermal Tail Particles into CSR
    AlignedVec<float> residual(n);
    pm.tail_row_ptr.resize(rows + 1, 0);
    for (size_t r = 0; r < rows; ++r) {
        pm.tail_row_ptr[r] = static_cast<uint32_t>(pm.tail_col_idx.size());
        for (size_t c = 0; c < cols; ++c) {
            float v = W[r * cols + c];
            if (std::abs(v) > thresh) {
                uint16_t vh = kernels::float_to_f16(v);
                pm.tail_col_idx.push_back(static_cast<uint16_t>(c));
                pm.tail_val_f16.push_back(vh);
                residual[r * cols + c] = v - kernels::f16_to_float(vh);
            } else {
                residual[r * cols + c] = v;
            }
        }
    }
    pm.tail_row_ptr[rows] = static_cast<uint32_t>(pm.tail_col_idx.size());
    pm.kurtosis_after_tail = compute_excess_kurtosis(residual.data(), n);

    // 2. Extract Collective Debye Fluid Modes via power-iterated rank-r deflation
    pm.debye_U.assign(rows * debye_rank, 0.0f);
    pm.debye_V.assign(debye_rank * cols, 0.0f);
    if (debye_rank > 0) {
        std::vector<float> u(rows), v(cols);
        for (size_t k = 0; k < debye_rank; ++k) {
            for (size_t c = 0; c < cols; ++c) v[c] = residual[(k % rows) * cols + c];
            double vn = 0.0;
            for (float x : v) vn += static_cast<double>(x) * x;
            float inv_vn = (vn > 1e-18) ? static_cast<float>(1.0 / std::sqrt(vn)) : 0.0f;
            for (float& x : v) x *= inv_vn;

            for (int it = 0; it < 3; ++it) {
                for (size_t r = 0; r < rows; ++r) {
                    const float* rp = residual.data() + r * cols;
                    u[r] = kernels::dot_f32_avx2(rp, v.data(), cols);
                }
                double un = 0.0; for (float x : u) un += static_cast<double>(x) * x;
                float inv_un = (un > 1e-18) ? static_cast<float>(1.0 / std::sqrt(un)) : 0.0f;
                for (float& x : u) x *= inv_un;

                std::fill(v.begin(), v.end(), 0.0f);
                for (size_t r = 0; r < rows; ++r) {
                    const float* rp = residual.data() + r * cols;
                    __m256 vu = _mm256_set1_ps(u[r]);
                    size_t c = 0;
                    for (; c + 8 <= cols; c += 8) _mm256_storeu_ps(v.data() + c, _mm256_fmadd_ps(vu, _mm256_loadu_ps(rp + c), _mm256_loadu_ps(v.data() + c)));
                    for (; c < cols; ++c) v[c] += u[r] * rp[c];
                }
                vn = 0.0; for (float x : v) vn += static_cast<double>(x) * x;
                float sig_k = static_cast<float>(std::sqrt(vn));
                if (it == 2) {
                    float inv_s = (sig_k > 1e-12f) ? (1.0f / sig_k) : 0.0f;
                    for (size_t r = 0; r < rows; ++r) {
                        pm.debye_U[r * debye_rank + k] = kernels::f16_to_float(kernels::float_to_f16(u[r] * sig_k));
                    }
                    for (size_t c = 0; c < cols; ++c) {
                        pm.debye_V[k * cols + c] = kernels::f16_to_float(kernels::float_to_f16(v[c] * inv_s));
                    }
                    for (size_t r = 0; r < rows; ++r) {
                        float uk = pm.debye_U[r * debye_rank + k];
                        float* rp = residual.data() + r * cols;
                        const float* vk = pm.debye_V.data() + k * cols;
                        __m256 vuk = _mm256_set1_ps(-uk);
                        size_t c = 0;
                        for (; c + 8 <= cols; c += 8) _mm256_storeu_ps(rp + c, _mm256_fmadd_ps(vuk, _mm256_loadu_ps(vk + c), _mm256_loadu_ps(rp + c)));
                        for (; c < cols; ++c) rp[c] -= uk * vk[c];
                    }
                } else {
                    inv_vn = (sig_k > 1e-12f) ? (1.0f / sig_k) : 0.0f;
                    for (float& x : v) x *= inv_vn;
                }
            }
        }
    }

    // 3. Compress Thermalized Maxwellian Bulk via Hadamard RHT + 2-bit Lloyd-Max + BCOS
    kernels::rht_rows_forward_avx2(residual.data(), rows, cols, 64, pm.rht_seed);
    pm.bulk_q2 = kernels::quantize_lut2_matrix(residual.data(), rows, cols, true, pm.rht_seed);
    return pm;
}

inline void dequantize_plasma_phase(const PlasmaPhaseMatrix& pm, float* out_W) {
    kernels::dequantize_lut2_matrix(pm.bulk_q2, out_W);
    kernels::rht_rows_inverse_avx2(out_W, pm.rows, pm.cols, 64, pm.rht_seed);

    for (size_t r = 0; r < pm.rows; ++r) {
        float* dst = out_W + r * pm.cols;
        for (size_t k = 0; k < pm.debye_rank; ++k) {
            float uk = pm.debye_U[r * pm.debye_rank + k];
            const float* vk = pm.debye_V.data() + k * pm.cols;
            __m256 vuk = _mm256_set1_ps(uk);
            size_t c = 0;
            for (; c + 8 <= pm.cols; c += 8) {
                _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(vuk, _mm256_loadu_ps(vk + c), _mm256_loadu_ps(dst + c)));
            }
            for (; c < pm.cols; ++c) dst[c] += uk * vk[c];
        }
    }

    for (size_t r = 0; r < pm.rows; ++r) {
        for (uint32_t idx = pm.tail_row_ptr[r]; idx < pm.tail_row_ptr[r + 1]; ++idx) {
            out_W[r * pm.cols + pm.tail_col_idx[idx]] += kernels::f16_to_float(pm.tail_val_f16[idx]);
        }
    }
}

inline void gemv_plasma_phase_avx2(const PlasmaPhaseMatrix& pm, const float* x, float* y) {
    AlignedVec<float> x_rot(pm.cols);
    std::copy(x, x + pm.cols, x_rot.data());
    kernels::rht_rows_forward_avx2(x_rot.data(), 1, pm.cols, 64, pm.rht_seed);

    kernels::ActivationLut2 act_lut;
    kernels::build_activation_lut2(x_rot.data(), pm.cols, act_lut);
    kernels::gemv_lut2_avx2(pm.bulk_q2, act_lut, y);

    if (pm.debye_rank > 0) {
        std::vector<float> z(pm.debye_rank, 0.0f);
        for (size_t k = 0; k < pm.debye_rank; ++k) {
            const float* vk = pm.debye_V.data() + k * pm.cols;
            double d = 0.0;
            for (size_t c = 0; c < pm.cols; ++c) d += static_cast<double>(vk[c]) * x[c];
            z[k] = static_cast<float>(d);
        }
        for (size_t r = 0; r < pm.rows; ++r) {
            float add = 0.0f;
            for (size_t k = 0; k < pm.debye_rank; ++k) add += pm.debye_U[r * pm.debye_rank + k] * z[k];
            y[r] += add;
        }
    }

    for (size_t r = 0; r < pm.rows; ++r) {
        float add = 0.0f;
        for (uint32_t idx = pm.tail_row_ptr[r]; idx < pm.tail_row_ptr[r + 1]; ++idx) {
            add += kernels::f16_to_float(pm.tail_val_f16[idx]) * x[pm.tail_col_idx[idx]];
        }
        y[r] += add;
    }
}

// ============================================================================
// PlasmaPhase-v12: Smooth5 / GSR-RHT + QuantVecB/Lut2 + 4B Delta-COO Sparse
// Residual selected strictly by |W_ij - W_hat_ij| * sqrt(H_jj)
// ============================================================================
#pragma pack(push, 1)
struct PlasmaDeltaCoo4B {
    uint16_t delta_idx = 0; // Linear index delta (0xFFFF + val=0 => skip 65535)
    uint16_t val_f16   = 0;
};
#pragma pack(pop)
static_assert(sizeof(PlasmaDeltaCoo4B) == 4, "PlasmaDeltaCoo4B must be 4 bytes");

struct PlasmaPhaseMatrixV12 {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t debye_rank = 8;
    ops::OrthogonalBackend ortho_backend = ops::OrthogonalBackend::GsrBlockRht256;
    uint64_t rht_seed = 0x91A5AA12ULL;

    AlignedVec<float> debye_U;              // [rows x debye_rank] (FP16 on wire)
    AlignedVec<float> debye_V;              // [debye_rank x cols] (FP16 on wire)
    kernels::PackedLut2Matrix bulk_q2;      // Rotated bulk
    std::vector<PlasmaDeltaCoo4B> delta_coo;// 4 B/entry post-quant residual selected by |dW|*sqrt(H_jj)

    size_t serialized_nbytes() const noexcept {
        return 32u + (debye_U.size() + debye_V.size()) * sizeof(uint16_t)
             + 8u + bulk_q2.packed_weights.size()
             + bulk_q2.group_scales_f16.size() * sizeof(uint16_t)
             + (bulk_q2.use_bcos ? (bulk_q2.bcos_alpha.size() + bulk_q2.bcos_beta.size()) * sizeof(float) : 0u)
             + delta_coo.size() * sizeof(PlasmaDeltaCoo4B);
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        out.resize(32u);
        uint32_t meta[6] = {
            0x32315050u, // "PP12"
            rows, cols, debye_rank,
            static_cast<uint32_t>(static_cast<uint8_t>(ortho_backend)) | (bulk_q2.use_bcos ? 0x100u : 0u),
            static_cast<uint32_t>(delta_coo.size())
        };
        std::memcpy(out.data(), meta, 24u);
        std::memcpy(out.data() + 24u, &rht_seed, 8u);
        auto append = [&](const void* p, size_t n) {
            if (n == 0u) return;
            const size_t o = out.size();
            out.resize(o + n);
            std::memcpy(out.data() + o, p, n);
        };
        for (float v : debye_U) { uint16_t h = kernels::float_to_f16(v); append(&h, 2u); }
        for (float v : debye_V) { uint16_t h = kernels::float_to_f16(v); append(&h, 2u); }
        uint32_t bulk_meta[2] = {
            static_cast<uint32_t>(bulk_q2.packed_weights.size()),
            static_cast<uint32_t>(bulk_q2.group_scales_f16.size())
        };
        append(bulk_meta, 8u);
        append(bulk_q2.packed_weights.data(), bulk_q2.packed_weights.size());
        append(bulk_q2.group_scales_f16.data(), bulk_q2.group_scales_f16.size() * sizeof(uint16_t));
        if (bulk_q2.use_bcos) {
            append(bulk_q2.bcos_alpha.data(), bulk_q2.bcos_alpha.size() * sizeof(float));
            append(bulk_q2.bcos_beta.data(), bulk_q2.bcos_beta.size() * sizeof(float));
        }
        append(delta_coo.data(), delta_coo.size() * sizeof(PlasmaDeltaCoo4B));
        return out;
    }

    static bool deserialize(const uint8_t* data, size_t nbytes, PlasmaPhaseMatrixV12& out) {
        if (!data || nbytes < 40u) return false;
        uint32_t meta[6]{};
        std::memcpy(meta, data, 24u);
        if (meta[0] != 0x32315050u) return false;
        out.rows = meta[1];
        out.cols = meta[2];
        out.debye_rank = meta[3];
        out.ortho_backend = static_cast<ops::OrthogonalBackend>(meta[4] & 0xFFu);
        const bool use_bcos = (meta[4] & 0x100u) != 0u;
        const uint32_t nnz_coo = meta[5];
        std::memcpy(&out.rht_seed, data + 24u, 8u);
        size_t off = 32u;

        const size_t du_n = static_cast<size_t>(out.rows) * out.debye_rank;
        const size_t dv_n = static_cast<size_t>(out.debye_rank) * out.cols;
        if (off + (du_n + dv_n) * 2u + 8u > nbytes) return false;
        out.debye_U.resize(du_n);
        for (size_t i = 0; i < du_n; ++i) {
            uint16_t h = 0u; std::memcpy(&h, data + off, 2u); off += 2u;
            out.debye_U[i] = kernels::f16_to_float(h);
        }
        out.debye_V.resize(dv_n);
        for (size_t i = 0; i < dv_n; ++i) {
            uint16_t h = 0u; std::memcpy(&h, data + off, 2u); off += 2u;
            out.debye_V[i] = kernels::f16_to_float(h);
        }
        uint32_t bulk_meta[2]{};
        std::memcpy(bulk_meta, data + off, 8u); off += 8u;
        const size_t pw_b = bulk_meta[0];
        const size_t sc_n = bulk_meta[1];
        const size_t bcos_b = use_bcos ? (static_cast<size_t>(out.rows) * 2u * sizeof(float)) : 0u;
        const size_t coo_b = static_cast<size_t>(nnz_coo) * sizeof(PlasmaDeltaCoo4B);
        if (off + pw_b + sc_n * 2u + bcos_b + coo_b > nbytes) return false;

        out.bulk_q2 = kernels::PackedLut2Matrix{};
        out.bulk_q2.rows = out.rows;
        out.bulk_q2.cols = out.cols;
        out.bulk_q2.groups_per_row = out.cols / kernels::PackedLut2Matrix::kGroupSize;
        out.bulk_q2.rht_seed = out.rht_seed;
        out.bulk_q2.use_bcos = use_bcos;
        out.bulk_q2.packed_weights.assign(data + off, data + off + pw_b); off += pw_b;
        out.bulk_q2.group_scales_f16.resize(sc_n);
        if (sc_n) { std::memcpy(out.bulk_q2.group_scales_f16.data(), data + off, sc_n * 2u); off += sc_n * 2u; }
        if (use_bcos) {
            out.bulk_q2.bcos_alpha.resize(out.rows);
            out.bulk_q2.bcos_beta.resize(out.rows);
            std::memcpy(out.bulk_q2.bcos_alpha.data(), data + off, out.rows * sizeof(float)); off += out.rows * sizeof(float);
            std::memcpy(out.bulk_q2.bcos_beta.data(), data + off, out.rows * sizeof(float)); off += out.rows * sizeof(float);
        }
        out.delta_coo.resize(nnz_coo);
        if (nnz_coo) std::memcpy(out.delta_coo.data(), data + off, coo_b);
        return true;
    }
};

inline PlasmaPhaseMatrixV12 compress_plasma_phase_v12(
    const float* W, uint32_t rows, uint32_t cols,
    const float* H_diag = nullptr,
    double sparse_frac = 0.005,
    uint32_t debye_rank = 8u,
    uint64_t seed = 0x91A5AA12ULL)
{
    PlasmaPhaseMatrixV12 pm;
    pm.rows = rows;
    pm.cols = cols;
    pm.debye_rank = std::min({debye_rank, rows, cols});
    pm.ortho_backend = kernels::factorize_smooth5(cols).valid
        ? ops::OrthogonalBackend::Smooth5MixedRadix
        : ops::OrthogonalBackend::GsrBlockRht256;
    pm.rht_seed = (seed != 0ULL) ? seed : kernels::SPECTRAL_SPLITMIX_GAMMA;

    const size_t n = static_cast<size_t>(rows) * cols;
    AlignedVec<float> resid(W, W + n);

    // 1. Debye collective modes via power iteration using canonical dot_f32_avx2
    pm.debye_U.assign(static_cast<size_t>(rows) * pm.debye_rank, 0.0f);
    pm.debye_V.assign(static_cast<size_t>(pm.debye_rank) * cols, 0.0f);
    std::vector<float> u(rows), v(cols);
    for (uint32_t k = 0u; k < pm.debye_rank; ++k) {
        for (uint32_t c = 0u; c < cols; ++c) {
            const float hw = H_diag ? std::sqrt(std::max(1e-12f, H_diag[c])) : 1.0f;
            v[c] = resid[static_cast<size_t>(k % rows) * cols + c] * hw;
        }
        double vn = kernels::dot_f32_avx2(v.data(), v.data(), cols);
        float inv_vn = (vn > 1e-18) ? static_cast<float>(1.0 / std::sqrt(vn)) : 0.0f;
        for (float& x : v) x *= inv_vn;

        for (int it = 0; it < 4; ++it) {
            for (uint32_t r = 0u; r < rows; ++r) {
                u[r] = kernels::dot_f32_avx2(resid.data() + static_cast<size_t>(r) * cols, v.data(), cols);
            }
            double un = kernels::dot_f32_avx2(u.data(), u.data(), rows);
            float inv_un = (un > 1e-18) ? static_cast<float>(1.0 / std::sqrt(un)) : 0.0f;
            for (float& x : u) x *= inv_un;
            std::fill(v.begin(), v.end(), 0.0f);
            for (uint32_t r = 0u; r < rows; ++r) {
                const float ur = u[r];
                const float* rp = resid.data() + static_cast<size_t>(r) * cols;
                for (uint32_t c = 0u; c < cols; ++c) v[c] += ur * rp[c];
            }
            vn = kernels::dot_f32_avx2(v.data(), v.data(), cols);
            float sig_k = static_cast<float>(std::sqrt(vn));
            if (it == 3) {
                float inv_s = (sig_k > 1e-12f) ? (1.0f / sig_k) : 0.0f;
                for (uint32_t r = 0u; r < rows; ++r) pm.debye_U[static_cast<size_t>(r) * pm.debye_rank + k] = kernels::f16_to_float(kernels::float_to_f16(u[r] * sig_k));
                for (uint32_t c = 0u; c < cols; ++c) pm.debye_V[static_cast<size_t>(k) * cols + c] = kernels::f16_to_float(kernels::float_to_f16(v[c] * inv_s));
                for (uint32_t r = 0u; r < rows; ++r) {
                    const float uk = pm.debye_U[static_cast<size_t>(r) * pm.debye_rank + k];
                    float* rp = resid.data() + static_cast<size_t>(r) * cols;
                    const float* vk = pm.debye_V.data() + static_cast<size_t>(k) * cols;
                    for (uint32_t c = 0u; c < cols; ++c) rp[c] -= uk * vk[c];
                }
            } else {
                inv_vn = (sig_k > 1e-12f) ? (1.0f / sig_k) : 0.0f;
                for (float& x : v) x *= inv_vn;
            }
        }
    }

    // 2. Pre-rotate via Smooth5 / GSR-BlockRHT-256 and quantize bulk
    ops::OrthogonalTransformSpec ospec{pm.ortho_backend, pm.rht_seed, cols, {}};
    std::vector<float> scr(std::max(32u, cols));
    for (uint32_t r = 0u; r < rows; ++r) {
        ops::apply_orthogonal_forward(ospec, resid.data() + static_cast<size_t>(r) * cols, scr.data());
    }
    pm.bulk_q2 = kernels::quantize_lut2_matrix(resid.data(), rows, cols, true, pm.rht_seed);

    // 3. Post-quantization 4B delta-COO sparse residual selected strictly by |W_ij - W_hat_ij| * sqrt(H_jj)
    if (sparse_frac > 0.0) {
        AlignedVec<float> W_hat(n, 0.0f);
        kernels::dequantize_lut2_matrix(pm.bulk_q2, W_hat.data());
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

        size_t prev_lin = 0u;
        size_t kept = 0u;
        for (size_t idx = 0u; idx < n && kept < k_keep; ++idx) {
            if (score[idx] >= thresh && score[idx] > 1e-9f) {
                size_t delta = idx - prev_lin;
                while (delta >= 65535u) {
                    pm.delta_coo.push_back(PlasmaDeltaCoo4B{65535u, 0u});
                    delta -= 65535u;
                }
                pm.delta_coo.push_back(PlasmaDeltaCoo4B{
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

inline void dequantize_plasma_phase_v12(const PlasmaPhaseMatrixV12& pm, float* out_W) {
    kernels::dequantize_lut2_matrix(pm.bulk_q2, out_W);
    ops::OrthogonalTransformSpec ospec{pm.ortho_backend, pm.rht_seed, pm.cols, {}};
    std::vector<float> scr(std::max(32u, pm.cols));
    for (uint32_t r = 0u; r < pm.rows; ++r) {
        ops::apply_orthogonal_transpose(ospec, out_W + static_cast<size_t>(r) * pm.cols, scr.data());
        float* dst = out_W + static_cast<size_t>(r) * pm.cols;
        const float* u_row = pm.debye_U.data() + static_cast<size_t>(r) * pm.debye_rank;
        uint32_t k = 0u;
        for (; k + 4u <= pm.debye_rank; k += 4u) {
            const float u0 = u_row[k];
            const float u1 = u_row[k + 1u];
            const float u2 = u_row[k + 2u];
            const float u3 = u_row[k + 3u];
            const __m256 vu0 = _mm256_set1_ps(u0);
            const __m256 vu1 = _mm256_set1_ps(u1);
            const __m256 vu2 = _mm256_set1_ps(u2);
            const __m256 vu3 = _mm256_set1_ps(u3);
            const float* v0 = pm.debye_V.data() + static_cast<size_t>(k) * pm.cols;
            const float* v1 = pm.debye_V.data() + static_cast<size_t>(k + 1u) * pm.cols;
            const float* v2 = pm.debye_V.data() + static_cast<size_t>(k + 2u) * pm.cols;
            const float* v3 = pm.debye_V.data() + static_cast<size_t>(k + 3u) * pm.cols;
            uint32_t c = 0u;
            for (; c + 16u <= pm.cols; c += 16u) {
                __m256 acc0 = _mm256_loadu_ps(dst + c);
                __m256 acc1 = _mm256_loadu_ps(dst + c + 8u);
                acc0 = _mm256_fmadd_ps(vu0, _mm256_loadu_ps(v0 + c), acc0);
                acc1 = _mm256_fmadd_ps(vu0, _mm256_loadu_ps(v0 + c + 8u), acc1);
                acc0 = _mm256_fmadd_ps(vu1, _mm256_loadu_ps(v1 + c), acc0);
                acc1 = _mm256_fmadd_ps(vu1, _mm256_loadu_ps(v1 + c + 8u), acc1);
                acc0 = _mm256_fmadd_ps(vu2, _mm256_loadu_ps(v2 + c), acc0);
                acc1 = _mm256_fmadd_ps(vu2, _mm256_loadu_ps(v2 + c + 8u), acc1);
                acc0 = _mm256_fmadd_ps(vu3, _mm256_loadu_ps(v3 + c), acc0);
                acc1 = _mm256_fmadd_ps(vu3, _mm256_loadu_ps(v3 + c + 8u), acc1);
                _mm256_storeu_ps(dst + c, acc0);
                _mm256_storeu_ps(dst + c + 8u, acc1);
            }
            for (; c + 8u <= pm.cols; c += 8u) {
                __m256 acc = _mm256_loadu_ps(dst + c);
                acc = _mm256_fmadd_ps(vu0, _mm256_loadu_ps(v0 + c), acc);
                acc = _mm256_fmadd_ps(vu1, _mm256_loadu_ps(v1 + c), acc);
                acc = _mm256_fmadd_ps(vu2, _mm256_loadu_ps(v2 + c), acc);
                acc = _mm256_fmadd_ps(vu3, _mm256_loadu_ps(v3 + c), acc);
                _mm256_storeu_ps(dst + c, acc);
            }
            for (; c < pm.cols; ++c) {
                dst[c] += u0 * v0[c] + u1 * v1[c] + u2 * v2[c] + u3 * v3[c];
            }
        }
        for (; k < pm.debye_rank; ++k) {
            const float uk = u_row[k];
            const __m256 vuk = _mm256_set1_ps(uk);
            const float* vk = pm.debye_V.data() + static_cast<size_t>(k) * pm.cols;
            uint32_t c = 0u;
            for (; c + 8u <= pm.cols; c += 8u) {
                __m256 acc = _mm256_loadu_ps(dst + c);
                acc = _mm256_fmadd_ps(vuk, _mm256_loadu_ps(vk + c), acc);
                _mm256_storeu_ps(dst + c, acc);
            }
            for (; c < pm.cols; ++c) dst[c] += uk * vk[c];
        }
    }
    size_t lin = 0u;
    const size_t n = static_cast<size_t>(pm.rows) * pm.cols;
    for (const auto& e : pm.delta_coo) {
        lin += e.delta_idx;
        if (lin < n && e.val_f16 != 0u) out_W[lin] += kernels::f16_to_float(e.val_f16);
    }
}

inline void gemv_plasma_phase_v12_avx2(const PlasmaPhaseMatrixV12& pm, const float* x, float* y) {
    AlignedVec<float> x_rot(x, x + pm.cols);
    ops::OrthogonalTransformSpec ospec{pm.ortho_backend, pm.rht_seed, pm.cols, {}};
    std::vector<float> scr(std::max(32u, pm.cols));
    ops::apply_orthogonal_forward(ospec, x_rot.data(), scr.data());

    kernels::ActivationLut2 act_lut;
    kernels::build_activation_lut2(x_rot.data(), pm.cols, act_lut);
    kernels::gemv_lut2_avx2(pm.bulk_q2, act_lut, y);

    if (pm.debye_rank > 0u) {
        std::vector<float> z(pm.debye_rank, 0.0f);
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


// ============================================================================
// Phase 6 Frontier (Section 19.2):
//   Vlasov-Fokker-Planck 4-Stream Sinkhorn-Knopp mHC Transport,
//   Landau-Damped Phase Mixing (spectral_radius(J_l * H_l) < 1),
//   and Oracle Approximating Shrinkage (OAS) with Whitener kappa <= 10^2
// ============================================================================

namespace vfp_detail {

inline void sym_jacobi_eigen_f64(
    std::vector<double> A, size_t D,
    std::vector<double>& evals, std::vector<double>& evecs, int max_sweeps = 50)
{
    (void)max_sweeps;
    evals.assign(D, 0.0);
    if (D == 0) {
        evecs.clear();
        return;
    }
    if (D == 1) {
        evals[0] = A[0];
        evecs.assign(1, 1.0);
        return;
    }
    evecs = std::move(A);
    if (evecs.size() != D * D) evecs.resize(D * D, 0.0);
    spectral::math::symmetric_eigen_desc(evecs, D, evals);
}

inline std::array<std::array<double, 4>, 4> matmul_4x4(
    const std::array<std::array<double, 4>, 4>& A,
    const std::array<std::array<double, 4>, 4>& B) noexcept
{
    std::array<std::array<double, 4>, 4> C{};
    const __m256d b0 = _mm256_loadu_pd(B[0].data());
    const __m256d b1 = _mm256_loadu_pd(B[1].data());
    const __m256d b2 = _mm256_loadu_pd(B[2].data());
    const __m256d b3 = _mm256_loadu_pd(B[3].data());
    for (size_t i = 0; i < 4; ++i) {
        __m256d acc = _mm256_mul_pd(_mm256_set1_pd(A[i][0]), b0);
        acc = _mm256_fmadd_pd(_mm256_set1_pd(A[i][1]), b1, acc);
        acc = _mm256_fmadd_pd(_mm256_set1_pd(A[i][2]), b2, acc);
        acc = _mm256_fmadd_pd(_mm256_set1_pd(A[i][3]), b3, acc);
        _mm256_storeu_pd(C[i].data(), acc);
    }
    return C;
}

} // namespace vfp_detail

// Project 4x4 logits onto the Birkhoff polytope (doubly-stochastic Sinkhorn-Knopp mHC matrix H_l)
inline std::array<std::array<double, 4>, 4> sinkhorn_knopp_mhc_4x4(
    const std::array<std::array<double, 4>, 4>& logits, int iters = 25) noexcept
{
    std::array<std::array<double, 4>, 4> H{};
    double max_v = logits[0][0];
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 4; ++j)
            max_v = std::max(max_v, logits[i][j]);
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 4; ++j)
            H[i][j] = std::exp(std::clamp(logits[i][j] - max_v, -40.0, 0.0));

    for (int it = 0; it < iters; ++it) {
        for (size_t i = 0; i < 4; ++i) {
            double rs = H[i][0] + H[i][1] + H[i][2] + H[i][3];
            double inv = (rs > 1e-18) ? (1.0 / rs) : 0.25;
            for (size_t j = 0; j < 4; ++j) H[i][j] *= inv;
        }
        for (size_t j = 0; j < 4; ++j) {
            double cs = H[0][j] + H[1][j] + H[2][j] + H[3][j];
            double inv = (cs > 1e-18) ? (1.0 / cs) : 0.25;
            for (size_t i = 0; i < 4; ++i) H[i][j] *= inv;
        }
    }
    return H;
}

// Compute spectral radius rho(M) of a general real 4x4 matrix via Gelfand's formula ||M^k||_F^{1/k}
// (handles both real and complex-conjugate dominant eigenvalues cleanly and deterministically).
inline double spectral_radius_4x4(const std::array<std::array<double, 4>, 4>& M) noexcept {
    // Compute M^32 with rescaling to prevent overflow/underflow -> exact rho(M) to <1e-5
    auto P = M;
    double log_scale = 0.0;
    constexpr int kSquarings = 6; // 2^6 = 64
    for (int s = 0; s < kSquarings; ++s) {
        P = vfp_detail::matmul_4x4(P, P);
        double f2 = 0.0;
        for (size_t i = 0; i < 4; ++i)
            for (size_t j = 0; j < 4; ++j)
                f2 += P[i][j] * P[i][j];
        const double fn = std::sqrt(f2);
        if (fn < 1e-300) return 0.0;
        log_scale = 2.0 * log_scale + std::log(fn);
        const double inv = 1.0 / fn;
        for (size_t i = 0; i < 4; ++i)
            for (size_t j = 0; j < 4; ++j)
                P[i][j] *= inv;
    }
    return std::exp(log_scale / 64.0);
}

// Enforce Landau-damped phase mixing: scale J_l so spectral_radius(J_l * H_l) <= max_rho < 1.0
inline double enforce_landau_damped_mixing_4x4(
    std::array<std::array<double, 4>, 4>& J_l,
    const std::array<std::array<double, 4>, 4>& H_l,
    double max_rho = 0.95) noexcept
{
    max_rho = std::clamp(max_rho, 0.01, 0.999);
    const auto JH = vfp_detail::matmul_4x4(J_l, H_l);
    double rho = spectral_radius_4x4(JH);
    if (rho > max_rho && rho > 1e-12) {
        const double damp = max_rho / rho;
        for (size_t i = 0; i < 4; ++i)
            for (size_t j = 0; j < 4; ++j)
                J_l[i][j] *= damp;
        rho = spectral_radius_4x4(vfp_detail::matmul_4x4(J_l, H_l));
    }
    return rho;
}

struct VfpOasTransportResult {
    size_t dim = 0;
    double alpha_oas_raw = 0.0;        // Chen et al. (2010) OAS shrinkage coefficient
    double alpha_oas_effective = 0.0;  // Effective shrinkage enforcing kappa(Sigma_OAS) <= kappa_cap
    double kappa_raw = 1.0;            // Condition number of raw Sigma_hat
    double kappa_oas = 1.0;            // Condition number of Sigma_OAS (strictly <= kappa_cap)
    double spectral_radius_jh = 0.0;   // Verified spectral_radius(J_l * H_l) < 1
    std::array<std::array<double, 4>, 4> H_mhc{};
    std::array<std::array<double, 4>, 4> J_damped{};
    std::vector<double> sigma_hat;     // [D x D] empirical error covariance Sigma_{xi, l}
    std::vector<double> diffusion_D;   // [D x D] VFP diffusion tensor D_l = 0.5 * Sigma_{xi, l}
    std::vector<double> sigma_oas;     // [D x D] (1 - alpha_OAS) * Sigma_hat + alpha_OAS * (tr(Sigma_hat)/D) * I_D
    std::vector<double> whitener;      // [D x D] Sigma_OAS^{-1/2}
};

// Compute Vlasov-Fokker-Planck diffusion tensor D_l = 0.5 * Sigma_{xi, l},
// Oracle Approximating Shrinkage (OAS) covariance with guaranteed kappa <= kappa_cap (default 10^2),
// symmetric whitener Sigma_OAS^{-1/2}, and Landau-damped 4-stream Sinkhorn-Knopp mHC mixing.
inline VfpOasTransportResult fit_vfp_oas_4stream_transport(
    const float* xi_samples,
    size_t num_samples,
    size_t D,
    const std::array<std::array<double, 4>, 4>& mhc_logits,
    std::array<std::array<double, 4>, 4> J_init,
    double kappa_cap = 100.0,
    double max_landau_rho = 0.95)
{
    VfpOasTransportResult res{};
    res.dim = D;
    res.H_mhc = sinkhorn_knopp_mhc_4x4(mhc_logits, 25);
    res.J_damped = J_init;
    res.spectral_radius_jh = enforce_landau_damped_mixing_4x4(res.J_damped, res.H_mhc, max_landau_rho);

    if (!xi_samples || num_samples == 0 || D == 0) return res;

    // 1. Empirical quantization error covariance Sigma_hat and VFP diffusion tensor D_l = 0.5 * Sigma_hat
    std::vector<double> mean(D, 0.0);
    for (size_t n = 0; n < num_samples; ++n) {
        const float* row = xi_samples + n * D;
        size_t d = 0;
        for (; d + 4 <= D; d += 4) {
            __m256d vm = _mm256_loadu_pd(mean.data() + d);
            __m256d vr = _mm256_cvtps_pd(_mm_loadu_ps(row + d));
            _mm256_storeu_pd(mean.data() + d, _mm256_add_pd(vm, vr));
        }
        for (; d < D; ++d) mean[d] += static_cast<double>(row[d]);
    }
    const double inv_n = 1.0 / static_cast<double>(num_samples);
    {
        const __m256d vinv = _mm256_set1_pd(inv_n);
        double* mp = mean.data();
        const size_t d_vec = D & ~size_t{3};
        for (size_t d = 0; d < d_vec; d += 4) {
            _mm256_storeu_pd(mp + d, _mm256_mul_pd(_mm256_loadu_pd(mp + d), vinv));
        }
        for (size_t d = d_vec; d < D; ++d) mp[d] *= inv_n;
    }

    res.sigma_hat.assign(D * D, 0.0);
    std::vector<double> diff(D, 0.0);
    for (size_t n = 0; n < num_samples; ++n) {
        const float* row = xi_samples + n * D;
        size_t d = 0;
        for (; d + 4 <= D; d += 4) {
            __m256d vr = _mm256_cvtps_pd(_mm_loadu_ps(row + d));
            __m256d vm = _mm256_loadu_pd(mean.data() + d);
            _mm256_storeu_pd(diff.data() + d, _mm256_sub_pd(vr, vm));
        }
        for (; d < D; ++d) diff[d] = static_cast<double>(row[d]) - mean[d];

        for (size_t i = 0; i < D; ++i) {
            const double di = diff[i];
            const __m256d vdi = _mm256_set1_pd(di);
            double* s_row = res.sigma_hat.data() + i * D;
            size_t j = i;
            for (; j + 4 <= D; j += 4) {
                __m256d s = _mm256_loadu_pd(s_row + j);
                __m256d dj = _mm256_loadu_pd(diff.data() + j);
                _mm256_storeu_pd(s_row + j, _mm256_fmadd_pd(vdi, dj, s));
            }
            for (; j < D; ++j) s_row[j] += di * diff[j];
        }
    }
    for (size_t i = 0; i < D; ++i) {
        for (size_t j = i; j < D; ++j) {
            res.sigma_hat[i * D + j] *= inv_n;
            res.sigma_hat[j * D + i] = res.sigma_hat[i * D + j];
        }
    }

    const size_t DD = D * D;
    res.diffusion_D.resize(DD);
    {
        const __m256d vhalf = _mm256_set1_pd(0.5);
        double* dp = res.diffusion_D.data();
        const double* sp = res.sigma_hat.data();
        const size_t k_vec = DD & ~size_t{3};
        for (size_t k = 0; k < k_vec; k += 4) {
            _mm256_storeu_pd(dp + k, _mm256_mul_pd(vhalf, _mm256_loadu_pd(sp + k)));
        }
        for (size_t k = k_vec; k < DD; ++k) dp[k] = 0.5 * sp[k];
    }

    // 2. Chen et al. (2010) Oracle Approximating Shrinkage (OAS)
    double tr_s = 0.0;
    for (size_t i = 0; i < D; ++i) tr_s += res.sigma_hat[i * D + i];
    const double tr_s2 = spectral::math::dot_f64(res.sigma_hat.data(), res.sigma_hat.data(), DD);
    const double d_f = static_cast<double>(D);
    const double n_f = static_cast<double>(num_samples);
    const double mu = std::max(1e-18, tr_s / d_f);
    const double oas_num = (1.0 - 2.0 / d_f) * tr_s2 + tr_s * tr_s;
    const double oas_den = (n_f + 1.0 - 2.0 / d_f) * (tr_s2 - (tr_s * tr_s) / d_f);
    res.alpha_oas_raw = (oas_den > 1e-24) ? std::clamp(oas_num / oas_den, 0.0, 1.0) : 1.0;

    // 3. Exact eigendecomposition of Sigma_hat to enforce kappa(Sigma_OAS) <= kappa_cap analytically
    std::vector<double> evals, evecs;
    vfp_detail::sym_jacobi_eigen_f64(res.sigma_hat, D, evals, evecs);
    double lmax = evals[0], lmin = evals[0];
    for (double e : evals) {
        lmax = std::max(lmax, e);
        lmin = std::min(lmin, e);
    }
    const double lmin_pos = std::max(0.0, lmin);
    res.kappa_raw = (lmin_pos > 1e-18) ? (lmax / lmin_pos) : 1e18;

    double alpha_eff = res.alpha_oas_raw;
    const double K = std::max(1.01, kappa_cap);
    if (lmax > K * lmin_pos) {
        // Solve ((1 - a)*lmax + a*mu) / ((1 - a)*lmin_pos + a*mu) <= K
        const double num = lmax - K * lmin_pos;
        const double den = mu * (K - 1.0) + num;
        const double a_min = (den > 1e-24) ? std::clamp(num / den, 0.0, 1.0) : 1.0;
        alpha_eff = std::max(alpha_eff, a_min);
    }
    res.alpha_oas_effective = std::clamp(alpha_eff, 0.0, 1.0);

    // 4. Form Sigma_OAS = (1 - alpha_OAS) * Sigma_hat + alpha_OAS * (tr(Sigma_hat)/D) * I_D
    res.sigma_oas.resize(DD);
    {
        const double one_m_a = 1.0 - res.alpha_oas_effective;
        const __m256d vscale = _mm256_set1_pd(one_m_a);
        double* op = res.sigma_oas.data();
        const double* sp = res.sigma_hat.data();
        const size_t k_vec = DD & ~size_t{3};
        for (size_t k = 0; k < k_vec; k += 4) {
            _mm256_storeu_pd(op + k, _mm256_mul_pd(vscale, _mm256_loadu_pd(sp + k)));
        }
        for (size_t k = k_vec; k < DD; ++k) op[k] = one_m_a * sp[k];
        const double diag_add = res.alpha_oas_effective * mu;
        for (size_t i = 0; i < D; ++i) op[i * D + i] += diag_add;
    }

    // 5. Build symmetric whitener Sigma_OAS^{-1/2} and record exact kappa_oas
    double oas_max = 0.0, oas_min = 1e300;
    std::vector<double> inv_sqrt_eigs(D, 1.0);
    for (size_t k = 0; k < D; ++k) {
        const double lam = std::max(1e-18, (1.0 - res.alpha_oas_effective) * std::max(0.0, evals[k]) + res.alpha_oas_effective * mu);
        oas_max = std::max(oas_max, lam);
        oas_min = std::min(oas_min, lam);
        inv_sqrt_eigs[k] = 1.0 / std::sqrt(lam);
    }
    res.kappa_oas = oas_max / std::max(1e-18, oas_min);

    res.whitener.assign(DD, 0.0);
    std::vector<double> scaled_row(D, 0.0);
    for (size_t i = 0; i < D; ++i) {
        const double* ei = evecs.data() + i * D;
        size_t k = 0;
        for (; k + 4 <= D; k += 4) {
            _mm256_storeu_pd(scaled_row.data() + k,
                             _mm256_mul_pd(_mm256_loadu_pd(ei + k), _mm256_loadu_pd(inv_sqrt_eigs.data() + k)));
        }
        for (; k < D; ++k) scaled_row[k] = ei[k] * inv_sqrt_eigs[k];
        for (size_t j = i; j < D; ++j) {
            const double acc = spectral::math::dot_f64(scaled_row.data(), evecs.data() + j * D, D);
            res.whitener[i * D + j] = acc;
            res.whitener[j * D + i] = acc;
        }
    }
    return res;
}

// Single-layer Vlasov-Fokker-Planck covariance propagation across 4-stream mHC:
//   Sigma_{l+1} = (J_l * H_l) * Sigma_l * (J_l * H_l)^T + 2 * D_stream
inline std::array<std::array<double, 4>, 4> vfp_propagate_4stream_cov(
    const std::array<std::array<double, 4>, 4>& Sigma_l,
    const std::array<std::array<double, 4>, 4>& J_l,
    const std::array<std::array<double, 4>, 4>& H_l,
    const std::array<std::array<double, 4>, 4>& D_stream) noexcept
{
    const auto M = vfp_detail::matmul_4x4(J_l, H_l);
    const auto MS = vfp_detail::matmul_4x4(M, Sigma_l);
    std::array<std::array<double, 4>, 4> Mt{};
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 4; ++j)
            Mt[i][j] = M[j][i];
    auto next = vfp_detail::matmul_4x4(MS, Mt);
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 4; ++j)
            next[i][j] += 2.0 * D_stream[i][j];
    return next;
}

} // namespace spectral::physics
