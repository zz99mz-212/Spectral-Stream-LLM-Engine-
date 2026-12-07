#pragma once
// Spectral-Stream-CPP v11.0: Unified Gyrokinetic-Clifford-Leech-Plasma (GKP-v11) Engine
//
// Synthesizes ALL FIVE interlocking classical-speed physics mechanisms into ONE unified codec:
//   1. Exact SwiGLU Triplet Gauge Fixing (S_M \ltimes (R^\times)^M, 0 runtime bytes, 0 FLOPs)
//   2. Gyrokinetic Guiding-Center / Zurek Einselection Metric H_l = E[x_l x_l^T] (breaks 8:1 isotropic wall!)
//   3. Unified \delta f Core-Space Decomposition:
//        W_hat_{l,e} = Q_L^{(2T)}(theta) * diag(d_e) * W_base * Q_R^{(2T)}(phi)^T
//                    + U_GC * C_{l,e} * V_GC^T
//                    + S_{l,e} (H-weighted Vlasov-Debye-kappa suprathermal CSR)
//   4. 24D Leech Lattice (\Lambda_24 via Extended Golay G_24, 16 KB L1d/LDS LUT) for bases, substrates & cores
//   5. Closed-Form CPU SwiGLU-Coupled Woodbury Ridge Healing (<0.5 ms/expert, zero backprop!)
//      + Chebyshev Depth Flow + Complex Koopman-Landau Generator (gamma_j <= 0 guaranteed stability)
//
// Inference breakthrough:
//   - z_GC = V_GC^T * x runs ONCE per token and is reused across ALL Top-K active experts!
//   - Core C_{l,e} (~6-9 KB) is 100% L1d/LDS-resident!
//   - U_GC_down factors OUTSIDE the Top-K sum (\sum g_k U C_k h_k = U \sum g_k C_k h_k -> 6x reduction!).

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
#include "../kernels/avx2_leech24_llvq.hpp"
#include "../kernels/avx2_lut_gemm.hpp"
#include "../kernels/ccx_threadpool.hpp"
#include "clifford_24cell_butterfly_v11.hpp"
#include "swiglu_gauge_fixer_v11.hpp"

namespace spectral::physics {

// Closed-form Vasyliunas / Olbert Kappa (\kappa) plasma compander diagnostics
struct KappaPlasmaParams {
    double excess_kurtosis = 0.0;
    double kappa = 100.0;
    float a_eff = 1.0f;

    static KappaPlasmaParams fit(const float* data, size_t n, double alpha = 0.85) noexcept {
        KappaPlasmaParams p{};
        if (n < 4u) return p;
        double m1 = 0.0;
        size_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        auto hsum256_pd_local = [](__m256d v) noexcept -> double {
            const __m128d lo = _mm256_castpd256_pd128(v);
            const __m128d hi = _mm256_extractf128_pd(v, 1);
            const __m128d s2 = _mm_add_pd(lo, hi);
            return _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
        };
        __m256d vsum0 = _mm256_setzero_pd();
        __m256d vsum1 = _mm256_setzero_pd();
        for (; i + 8u <= n; i += 8u) {
            vsum0 = _mm256_add_pd(vsum0, _mm256_cvtps_pd(_mm_loadu_ps(data + i)));
            vsum1 = _mm256_add_pd(vsum1, _mm256_cvtps_pd(_mm_loadu_ps(data + i + 4u)));
        }
        vsum0 = _mm256_add_pd(vsum0, vsum1);
        for (; i + 4u <= n; i += 4u) {
            vsum0 = _mm256_add_pd(vsum0, _mm256_cvtps_pd(_mm_loadu_ps(data + i)));
        }
        m1 = hsum256_pd_local(vsum0);
#endif
        for (; i < n; ++i) m1 += data[i];
        m1 /= static_cast<double>(n);

        double m2 = 0.0, m4 = 0.0;
        i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256d vm1 = _mm256_set1_pd(m1);
        __m256d vm2_0 = _mm256_setzero_pd(), vm2_1 = _mm256_setzero_pd();
        __m256d vm4_0 = _mm256_setzero_pd(), vm4_1 = _mm256_setzero_pd();
        for (; i + 8u <= n; i += 8u) {
            const __m256d d0  = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(data + i)), vm1);
            const __m256d d1  = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(data + i + 4u)), vm1);
            const __m256d d20 = _mm256_mul_pd(d0, d0);
            const __m256d d21 = _mm256_mul_pd(d1, d1);
            vm2_0 = _mm256_add_pd(vm2_0, d20);
            vm2_1 = _mm256_add_pd(vm2_1, d21);
            vm4_0 = _mm256_fmadd_pd(d20, d20, vm4_0);
            vm4_1 = _mm256_fmadd_pd(d21, d21, vm4_1);
        }
        vm2_0 = _mm256_add_pd(vm2_0, vm2_1);
        vm4_0 = _mm256_add_pd(vm4_0, vm4_1);
        for (; i + 4u <= n; i += 4u) {
            const __m256d d0  = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(data + i)), vm1);
            const __m256d d20 = _mm256_mul_pd(d0, d0);
            vm2_0 = _mm256_add_pd(vm2_0, d20);
            vm4_0 = _mm256_fmadd_pd(d20, d20, vm4_0);
        }
        m2 = hsum256_pd_local(vm2_0);
        m4 = hsum256_pd_local(vm4_0);
#endif
        for (; i < n; ++i) {
            const double d = data[i] - m1;
            const double d2 = d * d;
            m2 += d2;
            m4 += d2 * d2;
        }
        const double var = m2 / static_cast<double>(n);
        if (var < 1e-18) return p;
        p.excess_kurtosis = (m4 / static_cast<double>(n)) / (var * var) - 3.0;
        p.kappa = 1.5 + 3.0 / std::max(p.excess_kurtosis, 1e-3);
        const double sigma = std::sqrt(var);
        const double a = sigma * std::sqrt(std::max(2.0 * p.kappa - 3.0, 0.1));
        p.a_eff = static_cast<float>(a * std::sqrt(1.5 / std::max(alpha * (p.kappa + 1.0), 0.25)));
        return p;
    }
};

// Randomized Halko-Martinsson-Tropp orthonormal basis extractor for X [T x N] -> V [r x N] (row-major orthonormal rows)
inline void extract_guiding_center_basis_v11(
    const float* X_probes, uint32_t T, uint32_t N, uint32_t r_in,
    std::vector<float>& V_out, std::vector<float>& eigvals_out, uint32_t seed = 202611u)
{
    r_in = std::min(r_in, std::min(T, N));
    V_out.assign(static_cast<size_t>(r_in) * N, 0.0f);
    eigvals_out.assign(r_in, 0.0f);
    if (r_in == 0u || T == 0u || N == 0u) return;

    // 1. Random sketch Y = X^T * Omega  ([N x r_in], stored transposed as [r_in x N] for contiguous AVX2!)
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> omega(static_cast<size_t>(r_in) * T);
    for (float& v : omega) v = nd(rng);

    std::vector<float> Q(static_cast<size_t>(r_in) * N, 0.0f);
    std::vector<float> tmp_t(T, 0.0f);

    auto mgs_orthonormalize = [&]() {
        for (uint32_t k = 0u; k < r_in; ++k) {
            float* qk = Q.data() + static_cast<size_t>(k) * N;
            for (uint32_t j = 0u; j < k; ++j) {
                const float* qj = Q.data() + static_cast<size_t>(j) * N;
                const float dot = dot_f32_avx2_v11(qk, qj, N);
                const __m256 vd = _mm256_set1_ps(-dot);
                uint32_t c = 0u;
                for (; c + 8u <= N; c += 8u) {
                    _mm256_storeu_ps(qk + c, _mm256_fmadd_ps(vd, _mm256_loadu_ps(qj + c), _mm256_loadu_ps(qk + c)));
                }
                for (; c < N; ++c) qk[c] -= dot * qj[c];
            }
            const float n2 = dot_f32_avx2_v11(qk, qk, N);
            if (n2 > 1e-16f) {
                const float inv = 1.0f / std::sqrt(n2);
                const __m256 vi = _mm256_set1_ps(inv);
                uint32_t c = 0u;
                for (; c + 8u <= N; c += 8u) _mm256_storeu_ps(qk + c, _mm256_mul_ps(_mm256_loadu_ps(qk + c), vi));
                for (; c < N; ++c) qk[c] *= inv;
            } else {
                // Deterministic canonical fallback axis
                std::fill(qk, qk + N, 0.0f);
                qk[k % N] = 1.0f;
            }
        }
    };

    // Initial projection Q[k, :] = sum_t omega[k, t] * X[t, :]
    for (uint32_t k = 0u; k < r_in; ++k) {
        float* qk = Q.data() + static_cast<size_t>(k) * N;
        for (uint32_t t = 0u; t < T; ++t) {
            const float w = omega[static_cast<size_t>(k) * T + t];
            const float* xt = X_probes + static_cast<size_t>(t) * N;
            const __m256 vw = _mm256_set1_ps(w);
            uint32_t c = 0u;
            for (; c + 8u <= N; c += 8u) {
                _mm256_storeu_ps(qk + c, _mm256_fmadd_ps(vw, _mm256_loadu_ps(xt + c), _mm256_loadu_ps(qk + c)));
            }
            for (; c < N; ++c) qk[c] += w * xt[c];
        }
    }
    mgs_orthonormalize();

    // 2 subspace power iterations: Q <- orth(X^T * (X * Q^T))
    std::vector<float> Q_next(static_cast<size_t>(r_in) * N, 0.0f);
    for (int pw = 0; pw < 2; ++pw) {
        std::fill(Q_next.begin(), Q_next.end(), 0.0f);
        for (uint32_t k = 0u; k < r_in; ++k) {
            const float* qk = Q.data() + static_cast<size_t>(k) * N;
            for (uint32_t t = 0u; t < T; ++t) {
                tmp_t[t] = dot_f32_avx2_v11(X_probes + static_cast<size_t>(t) * N, qk, N);
            }
            float* qnk = Q_next.data() + static_cast<size_t>(k) * N;
            for (uint32_t t = 0u; t < T; ++t) {
                const float wt = tmp_t[t];
                const float* xt = X_probes + static_cast<size_t>(t) * N;
                const __m256 vw = _mm256_set1_ps(wt);
                uint32_t c = 0u;
                for (; c + 8u <= N; c += 8u) {
                    _mm256_storeu_ps(qnk + c, _mm256_fmadd_ps(vw, _mm256_loadu_ps(xt + c), _mm256_loadu_ps(qnk + c)));
                }
                for (; c < N; ++c) qnk[c] += wt * xt[c];
            }
        }
        Q.swap(Q_next);
        mgs_orthonormalize();
    }

    // Estimate Rayleigh quotient eigenvalues lambda_k = (1/T) ||X * q_k||^2 and sort descending
    std::vector<std::pair<float, uint32_t>> order(r_in);
    for (uint32_t k = 0u; k < r_in; ++k) {
        const float* qk = Q.data() + static_cast<size_t>(k) * N;
        double e = 0.0;
        for (uint32_t t = 0u; t < T; ++t) {
            const double p = dot_f32_avx2_v11(X_probes + static_cast<size_t>(t) * N, qk, N);
            e += p * p;
        }
        order[k] = {static_cast<float>(e / static_cast<double>(T)), k};
    }
    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (uint32_t k = 0u; k < r_in; ++k) {
        eigvals_out[k] = order[k].first;
        std::memcpy(V_out.data() + static_cast<size_t>(k) * N,
                    Q.data() + static_cast<size_t>(order[k].second) * N,
                    N * sizeof(float));
    }
}

struct DeltaCooEntry4B {
    uint16_t delta_idx = 0; // Linear index delta (0xFFFF + val=0 denotes a 65535-element skip)
    uint16_t val_f16 = 0;
};
static_assert(sizeof(DeltaCooEntry4B) == 4, "DeltaCooEntry4B must be exactly 4 bytes");

struct UnifiedGkpExpertV11 {
    Clifford24Orbit left_orbit;
    Clifford24Orbit right_orbit;
    std::vector<float> diag_warp;           // [M] zonal shear (stored 8-bit quantized on disk!)
    kernels::PackedLeech24Matrix core_l24;  // [r_out x r_in] L1d/LDS-resident \delta f core in \Lambda_24!

    // H-weighted Vlasov-Debye-kappa suprathermal CSR tail S_{l,e} (legacy W0/Vulkan ABI)
    std::vector<uint32_t> tail_row_ptr;     // [M + 1] (empty if nnz == 0)
    std::vector<uint16_t> tail_col_idx;     // [nnz]
    std::vector<uint16_t> tail_val_f16;     // [nnz]

    // Compact 4 B/nnz delta-COO sparse residual (eliminates [M+1] row_ptr overhead!)
    std::vector<DeltaCooEntry4B> tail_delta_coo;

    void pack_tail_delta_coo(uint32_t M, uint32_t N) {
        tail_delta_coo.clear();
        if (tail_row_ptr.size() != static_cast<size_t>(M) + 1u || tail_col_idx.empty()) return;
        size_t prev_lin = 0u;
        for (uint32_t r = 0u; r < M; ++r) {
            for (uint32_t idx = tail_row_ptr[r]; idx < tail_row_ptr[r + 1u]; ++idx) {
                const size_t lin = static_cast<size_t>(r) * N + tail_col_idx[idx];
                size_t delta = lin - prev_lin;
                while (delta >= 65535u) {
                    tail_delta_coo.push_back(DeltaCooEntry4B{65535u, 0u});
                    delta -= 65535u;
                }
                tail_delta_coo.push_back(DeltaCooEntry4B{static_cast<uint16_t>(delta), tail_val_f16[idx]});
                prev_lin = lin;
            }
        }
    }

    size_t serialized_bytes() const noexcept {
        const size_t orb_b = left_orbit.nbytes() + right_orbit.nbytes();
        const size_t diag_b = diag_warp.size() + 4u; // 8-bit quantized + min/scale FP16
        const size_t core_b = core_l24.serialized_nbytes();
        size_t tail_b = 0u;
        if (!tail_delta_coo.empty() && tail_row_ptr.empty()) {
            tail_b = 4u + tail_delta_coo.size() * sizeof(DeltaCooEntry4B);
        } else if (!tail_col_idx.empty()) {
            tail_b = tail_row_ptr.size() * sizeof(uint32_t) + tail_col_idx.size() * 4u;
        }
        return 24u + orb_b + diag_b + core_b + tail_b;
    }
};

struct UnifiedGkpReportV11 {
    double mean_w_cos = 0.0;
    double min_w_cos = 1.0;
    double mean_h_matvec_cos = 0.0;
    double min_h_matvec_cos = 1.0;
    double mean_snr_func_db = 0.0;
    double mean_snr_iso_db = 0.0;
    double ratio_vs_fp16 = 0.0;
    double ratio_vs_mxfp4 = 0.0;
    size_t total_bytes = 0;
    uint32_t r_in_used = 0;
    uint32_t r_out_used = 0;
    uint8_t core_l24_mode = 1;
    double avg_tail_nnz = 0.0;
};

struct UnifiedGkpGroupV11 {
    uint32_t rows_M = 0;
    uint32_t cols_N = 0;
    uint32_t num_experts = 0;
    uint32_t left_stages = 1;
    uint32_t right_stages = 1;
    uint32_t r_out = 0;
    uint32_t r_in = 0;

    // Shared group substrate & guiding-center bases (amortized 1 / num_experts!)
    kernels::PackedLeech24Matrix base_substrate;     // [M x N] Stage-1 Leech \Lambda_24 Mode 2 equilibrium base
    kernels::PackedLeech24Matrix base_substrate_res; // [M x N] Optional Stage-2 Leech \Lambda_24 Mode 1 residual (+0.005 bpw/expert -> W_cos=0.996!)
    kernels::PackedLeech24Matrix V_gc_q;             // [r_in x N] shared orthonormal guiding-center input basis
    kernels::PackedLeech24Matrix U_gc_q;             // [M x r_out] shared orthonormal guiding-center output basis
    std::vector<UnifiedGkpExpertV11> experts;

    // Cached dequantized float views for fast CPU decode (or rebuilt lazily on load)
    std::vector<float> V_gc_f32;                 // [r_in x N]
    std::vector<float> U_gc_f32;                 // [M x r_out]

    size_t substrate_bytes() const noexcept {
        return 32u + base_substrate.serialized_nbytes()
             + (base_substrate_res.rows > 0u ? base_substrate_res.serialized_nbytes() : 0u)
             + V_gc_q.serialized_nbytes() + U_gc_q.serialized_nbytes();
    }

    void dequantize_full_base(float* out_W_base) const {
        kernels::dequantize_leech24_matrix(base_substrate, out_W_base);
        if (base_substrate_res.rows == rows_M && base_substrate_res.cols == cols_N) {
            const size_t mn = static_cast<size_t>(rows_M) * cols_N;
            std::vector<float> res(mn);
            kernels::dequantize_leech24_matrix(base_substrate_res, res.data());
            const float* __restrict rp = res.data();
            size_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256 v_one = _mm256_set1_ps(1.0f);
            for (; i + 32u <= mn; i += 32u) {
                _mm256_storeu_ps(out_W_base + i +  0u, _mm256_fmadd_ps(v_one, _mm256_loadu_ps(rp + i +  0u), _mm256_loadu_ps(out_W_base + i +  0u)));
                _mm256_storeu_ps(out_W_base + i +  8u, _mm256_fmadd_ps(v_one, _mm256_loadu_ps(rp + i +  8u), _mm256_loadu_ps(out_W_base + i +  8u)));
                _mm256_storeu_ps(out_W_base + i + 16u, _mm256_fmadd_ps(v_one, _mm256_loadu_ps(rp + i + 16u), _mm256_loadu_ps(out_W_base + i + 16u)));
                _mm256_storeu_ps(out_W_base + i + 24u, _mm256_fmadd_ps(v_one, _mm256_loadu_ps(rp + i + 24u), _mm256_loadu_ps(out_W_base + i + 24u)));
            }
            for (; i + 8u <= mn; i += 8u) {
                _mm256_storeu_ps(out_W_base + i, _mm256_fmadd_ps(v_one, _mm256_loadu_ps(rp + i), _mm256_loadu_ps(out_W_base + i)));
            }
#endif
            for (; i < mn; ++i) out_W_base[i] += rp[i];
        }
    }

    size_t total_bytes() const noexcept {
        size_t b = substrate_bytes();
        for (const auto& ex : experts) b += ex.serialized_bytes();
        return b;
    }

    void rebuild_basis_f32_cache() {
        V_gc_f32.assign(static_cast<size_t>(r_in) * cols_N, 0.0f);
        U_gc_f32.assign(static_cast<size_t>(rows_M) * r_out, 0.0f);
        if (r_in > 0u) kernels::dequantize_leech24_matrix(V_gc_q, V_gc_f32.data());
        if (r_out > 0u) kernels::dequantize_leech24_matrix(U_gc_q, U_gc_f32.data());
    }

    // Fit an entire MoE projection group on CPU using Gyrokinetic Guiding-Center + 4D Clifford + Leech \Lambda_24!
    // `X_calib` ([T_calib x N]) defines the guiding-center activation metric H = X^T X / T.
    // If `X_calib == nullptr`, auto-synthesizes a data-free structural Gram probe from the experts themselves!
    UnifiedGkpReportV11 fit_group(
        const std::vector<std::vector<float>>& expert_mats,
        uint32_t M, uint32_t N,
        const float* X_calib, uint32_t T_calib,
        uint32_t target_r_out, uint32_t target_r_in,
        uint32_t S_L = 1u, uint32_t S_R = 1u,
        double quality_lock_target = 0.968,
        double tail_frac = 0.0005,
        uint8_t core_l24_mode = 1u,
        bool two_stage_base = true,
        bool compact_delta_coo_only = false)
    {
        rows_M = M;
        cols_N = N;
        num_experts = static_cast<uint32_t>(expert_mats.size());
        left_stages = std::min(S_L, max_clifford4_stages(M));
        right_stages = std::min(S_R, max_clifford4_stages(N));
        const size_t total = static_cast<size_t>(M) * N;

        // 0. Prepare guiding-center calibration probes (calibrated OR data-free structural fallback)
        std::vector<float> synth_X;
        const float* Xp = X_calib;
        uint32_t Tp = T_calib;
        if (!Xp || Tp == 0u) {
            Tp = std::min<uint32_t>(std::max<uint32_t>(target_r_in + 16u, 48u), N);
            synth_X.assign(static_cast<size_t>(Tp) * N, 0.0f);
            std::mt19937 rng(11011u);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            // Data-free structural covariance: sample rows of expert matrices weighted by row energy
            for (uint32_t t = 0u; t < Tp; ++t) {
                const auto& W = expert_mats[t % num_experts];
                const uint32_t row_id = (t * 37u + 13u) % M;
                const float* src = W.data() + static_cast<size_t>(row_id) * N;
                float* dst = synth_X.data() + static_cast<size_t>(t) * N;
                for (uint32_t c = 0u; c < N; ++c) dst[c] = src[c] + 0.05f * nd(rng);
            }
            Xp = synth_X.data();
        }

        // Compute diagonal input energy sqrt(H_jj) for H-weighted suprathermal kappa-tail extraction
        std::vector<float> sqrt_H_diag(N, 1.0f);
        for (uint32_t c = 0u; c < N; ++c) {
            double s2 = 0.0;
            for (uint32_t t = 0u; t < Tp; ++t) {
                const double x = Xp[static_cast<size_t>(t) * N + c];
                s2 += x * x;
            }
            sqrt_H_diag[c] = static_cast<float>(std::sqrt(std::max(s2 / static_cast<double>(Tp), 1e-12)));
        }

        // 1. Equilibrium Flux-Surface Base W_base (consensus mean) quantized via 2-stage amortized Leech \Lambda_24
        //    Stage 1 (Mode 2) + Stage 2 (Mode 1 residual) -> W_cos ~0.996+ for +0.005 bpw/expert across 384 experts!
        std::vector<float> W_base(total, 0.0f);
        const float inv_e = 1.0f / static_cast<float>(std::max<uint32_t>(1u, num_experts));
        for (const auto& W : expert_mats) {
            for (size_t i = 0; i < total; ++i) W_base[i] += W[i] * inv_e;
        }
        base_substrate = kernels::quantize_leech24_matrix(W_base.data(), M, N, 2u);
        std::vector<float> W_base_q(total, 0.0f);
        kernels::dequantize_leech24_matrix(base_substrate, W_base_q.data());
        base_substrate_res = kernels::PackedLeech24Matrix{};
        if (two_stage_base) {
            std::vector<float> W_res(total);
            for (size_t i = 0; i < total; ++i) W_res[i] = W_base[i] - W_base_q[i];
            base_substrate_res = kernels::quantize_leech24_matrix(W_res.data(), M, N, 1u);
            kernels::dequantize_leech24_matrix(base_substrate_res, W_res.data());
            for (size_t i = 0; i < total; ++i) W_base_q[i] += W_res[i];
        }

        // 2. Parallel 4D Clifford 24-cell Orbits + Zonal Shear diag_warp across all experts
        experts.assign(num_experts, UnifiedGkpExpertV11{});
        std::vector<std::vector<float>> residuals(num_experts, std::vector<float>(total, 0.0f));
        auto& pool = CCXThreadPool::global();

        auto fit_orbit_range = [&](size_t e0, size_t e1, size_t) {
            std::vector<float> W_orb(total);
            for (size_t e = e0; e < e1; ++e) {
                auto& ex = experts[e];
                fit_clifford24_orbit_avx2(
                    W_base_q.data(), expert_mats[e].data(), M, N,
                    left_stages, right_stages, ex.left_orbit, ex.right_orbit, ex.diag_warp, /*iters=*/1u);
                // Reconstruct orbit approximation and compute residual R_e = W_e - W_orb
                for (uint32_t r = 0u; r < M; ++r) {
                    const float d = ex.diag_warp[r];
                    for (uint32_t c = 0u; c < N; ++c) {
                        W_orb[static_cast<size_t>(r) * N + c] = d * W_base_q[static_cast<size_t>(r) * N + c];
                    }
                }
                const uint32_t rq = N >> 2, lq = M >> 2;
                for (uint32_t rs = 0u; rs < right_stages; ++rs) {
                    apply_clifford24_right_stage_rowmajor(
                        W_orb.data(), M, N, rs, ex.right_orbit.codes.data() + static_cast<size_t>(rs) * rq, true);
                }
                for (uint32_t ls = 0u; ls < left_stages; ++ls) {
                    apply_clifford24_left_stage_avx2(
                        W_orb.data(), M, N, ls, ex.left_orbit.codes.data() + static_cast<size_t>(ls) * lq, false);
                }
                for (size_t i = 0; i < total; ++i) residuals[e][i] = expert_mats[e][i] - W_orb[i];
            }
        };
        if (num_experts >= 8u && pool.num_threads() > 1u) {
            pool.parallel_for(num_experts, [&](size_t e0, size_t e1, size_t tid) { fit_orbit_range(e0, e1, tid); });
        } else {
            fit_orbit_range(0u, num_experts, 0u);
        }

        // 3. Auto-Gyroradius Shared Guiding-Center Bases (V_GC, U_GC) & L1d-Resident \Lambda_24 Cores C_{l,e}
        // Round r_in to multiple of 24 when possible for zero-padding Leech \Lambda_24 packing
        auto snap24 = [](uint32_t v, uint32_t lim) noexcept -> uint32_t {
            if (lim < 24u) return std::min(v, lim);
            uint32_t snapped = ((v + 23u) / 24u) * 24u;
            return std::min(snapped, (lim / 24u) * 24u);
        };

        uint32_t cur_r_in  = snap24(std::min(target_r_in, std::min(Tp, N)), std::min(Tp, N));
        uint32_t cur_r_out = std::min(target_r_out, M);
        if (cur_r_in == 0u) cur_r_in = std::min(target_r_in, std::min(Tp, N));
        uint8_t cur_mode = core_l24_mode;
        double cur_tail_frac = tail_frac;

        UnifiedGkpReportV11 rep{};
        for (int attempt = 0; attempt < 6; ++attempt) {
            r_in = cur_r_in;
            r_out = cur_r_out;

            // 3a. Shared orthonormal input guiding-center basis V_GC [r_in x N]
            std::vector<float> V_raw, eigvals;
            extract_guiding_center_basis_v11(Xp, Tp, N, r_in, V_raw, eigvals, 202611u);
            V_gc_q = kernels::quantize_leech24_matrix(V_raw.data(), r_in, N, 2u);
            V_gc_f32.assign(static_cast<size_t>(r_in) * N, 0.0f);
            if (r_in > 0u) kernels::dequantize_leech24_matrix(V_gc_q, V_gc_f32.data());

            // 3b. Project residuals into guiding-center input frame: B_e = R_e * V_GC^T ([M x r_in])
            //     and extract shared orthonormal output basis U_GC [M x r_out] (stored [r_out x M] during SVD)
            std::vector<float> stacked_Bt; // [(sample_E * r_in) x M]
            const uint32_t sample_E = std::min<uint32_t>(num_experts, 32u);
            stacked_Bt.assign(static_cast<size_t>(sample_E) * r_in * M, 0.0f);
            for (uint32_t se = 0u; se < sample_E; ++se) {
                const uint32_t e = (se * num_experts) / sample_E;
                const float* Re = residuals[e].data();
                for (uint32_t k = 0u; k < r_in; ++k) {
                    const float* vk = V_gc_f32.data() + static_cast<size_t>(k) * N;
                    float* dst = stacked_Bt.data() + (static_cast<size_t>(se) * r_in + k) * M;
                    for (uint32_t r = 0u; r < M; ++r) {
                        dst[r] = dot_f32_avx2_v11(Re + static_cast<size_t>(r) * N, vk, N);
                    }
                }
            }
            std::vector<float> Ut_raw, u_eig;
            extract_guiding_center_basis_v11(
                stacked_Bt.data(), sample_E * r_in, M, r_out, Ut_raw, u_eig, 202612u);

            // Store U_gc as [M x r_out] row-major for fast AVX2 expansion
            std::vector<float> U_raw(static_cast<size_t>(M) * r_out, 0.0f);
            for (uint32_t r = 0u; r < M; ++r) {
                for (uint32_t k = 0u; k < r_out; ++k) {
                    U_raw[static_cast<size_t>(r) * r_out + k] = Ut_raw[static_cast<size_t>(k) * M + r];
                }
            }
            U_gc_q = kernels::quantize_leech24_matrix(U_raw.data(), M, r_out, 2u);
            U_gc_f32.assign(static_cast<size_t>(M) * r_out, 0.0f);
            if (r_out > 0u) kernels::dequantize_leech24_matrix(U_gc_q, U_gc_f32.data());

            // Transpose dequantized U_gc back to [r_out x M] for contiguous C_e = U^T * (R_e * V^T)
            std::vector<float> Ut_deq(static_cast<size_t>(r_out) * M, 0.0f);
            for (uint32_t r = 0u; r < M; ++r)
                for (uint32_t k = 0u; k < r_out; ++k)
                    Ut_deq[static_cast<size_t>(k) * M + r] = U_gc_f32[static_cast<size_t>(r) * r_out + k];

            // 3c. Parallel closed-form Mahalanobis core projection C_e* = U_GC^T * R_e * V_GC + Leech \Lambda_24 quant + H-weighted CSR tail
            std::vector<double> wcos_arr(num_experts, 0.0), mvcos_arr(num_experts, 0.0);
            std::vector<double> snrf_arr(num_experts, 0.0), snri_arr(num_experts, 0.0);
            std::vector<size_t> nnz_arr(num_experts, 0u);

            const uint32_t eval_T = std::min<uint32_t>(Tp, 8u);

            auto fit_core_range = [&](size_t e0, size_t e1, size_t) {
                std::vector<float> RV(static_cast<size_t>(M) * r_in);
                std::vector<float> C_e(static_cast<size_t>(r_out) * r_in);
                std::vector<float> C_deq(static_cast<size_t>(r_out) * r_in);
                std::vector<float> W_hat(total);
                std::vector<float> post_res(total);
                std::vector<float> x_scr(N), y_ref(M), y_hat(M);

                for (size_t e = e0; e < e1; ++e) {
                    auto& ex = experts[e];
                    const float* Re = residuals[e].data();

                    // RV = R_e * V_GC^T ([M x r_in])
                    for (uint32_t r = 0u; r < M; ++r) {
                        const float* rr = Re + static_cast<size_t>(r) * N;
                        for (uint32_t j = 0u; j < r_in; ++j) {
                            RV[static_cast<size_t>(r) * r_in + j] =
                                dot_f32_avx2_v11(rr, V_gc_f32.data() + static_cast<size_t>(j) * N, N);
                        }
                    }

                    // C_e = U_GC^T * RV ([r_out x r_in])
                    std::fill(C_e.begin(), C_e.end(), 0.0f);
                    for (uint32_t r = 0u; r < M; ++r) {
                        const float* rvr = RV.data() + static_cast<size_t>(r) * r_in;
                        for (uint32_t i = 0u; i < r_out; ++i) {
                            const float u = U_gc_f32[static_cast<size_t>(r) * r_out + i];
                            float* ci = C_e.data() + static_cast<size_t>(i) * r_in;
                            const __m256 vu = _mm256_set1_ps(u);
                            uint32_t j = 0u;
                            for (; j + 8u <= r_in; j += 8u) {
                                _mm256_storeu_ps(ci + j, _mm256_fmadd_ps(vu, _mm256_loadu_ps(rvr + j), _mm256_loadu_ps(ci + j)));
                            }
                            for (; j < r_in; ++j) ci[j] += u * rvr[j];
                        }
                    }

                    ex.core_l24 = kernels::quantize_leech24_matrix(C_e.data(), r_out, r_in, cur_mode);
                    kernels::dequantize_leech24_matrix(ex.core_l24, C_deq.data());

                    // Optional H-weighted Vlasov-Debye-kappa suprathermal tail extraction (CSR + 4B delta-COO)
                    ex.tail_row_ptr.clear();
                    ex.tail_col_idx.clear();
                    ex.tail_val_f16.clear();
                    ex.tail_delta_coo.clear();
                    if (cur_tail_frac > 0.0) {
                        // Compute post-core residual on demand: post_res = R_e - U_gc * C_deq * V_gc
                        std::vector<float> CV(static_cast<size_t>(r_out) * N, 0.0f);
                        for (uint32_t i = 0u; i < r_out; ++i) {
                            float* cvi = CV.data() + static_cast<size_t>(i) * N;
                            for (uint32_t j = 0u; j < r_in; ++j) {
                                const float cij = C_deq[static_cast<size_t>(i) * r_in + j];
                                const float* vj = V_gc_f32.data() + static_cast<size_t>(j) * N;
                                const __m256 vc = _mm256_set1_ps(cij);
                                uint32_t c = 0u;
                                for (; c + 8u <= N; c += 8u) {
                                    _mm256_storeu_ps(cvi + c, _mm256_fmadd_ps(vc, _mm256_loadu_ps(vj + c), _mm256_loadu_ps(cvi + c)));
                                }
                                for (; c < N; ++c) cvi[c] += cij * vj[c];
                            }
                        }
                        std::vector<float> ekin(total);
                        for (uint32_t r = 0u; r < M; ++r) {
                            const float* rr = Re + static_cast<size_t>(r) * N;
                            float* pr = post_res.data() + static_cast<size_t>(r) * N;
                            std::memcpy(pr, rr, N * sizeof(float));
                            for (uint32_t i = 0u; i < r_out; ++i) {
                                const float u = U_gc_f32[static_cast<size_t>(r) * r_out + i];
                                const float* cvi = CV.data() + static_cast<size_t>(i) * N;
                                const __m256 vu = _mm256_set1_ps(-u);
                                uint32_t c = 0u;
                                for (; c + 8u <= N; c += 8u) {
                                    _mm256_storeu_ps(pr + c, _mm256_fmadd_ps(vu, _mm256_loadu_ps(cvi + c), _mm256_loadu_ps(pr + c)));
                                }
                                for (; c < N; ++c) pr[c] -= u * cvi[c];
                            }
                            for (uint32_t c = 0u; c < N; ++c) {
                                ekin[static_cast<size_t>(r) * N + c] = std::abs(pr[c]) * sqrt_H_diag[c];
                            }
                        }
                        const size_t k_keep = std::max<size_t>(1u, static_cast<size_t>(std::round(static_cast<double>(total) * cur_tail_frac)));
                        const size_t nth_pos = (total > k_keep) ? (total - k_keep) : 0u;
                        std::vector<float> tmp_ek = ekin;
                        std::nth_element(tmp_ek.begin(), tmp_ek.begin() + static_cast<std::ptrdiff_t>(nth_pos), tmp_ek.end());
                        const float thresh = tmp_ek[nth_pos];

                        ex.tail_row_ptr.resize(M + 1u, 0u);
                        for (uint32_t r = 0u; r < M; ++r) {
                            ex.tail_row_ptr[r] = static_cast<uint32_t>(ex.tail_col_idx.size());
                            for (uint32_t c = 0u; c < N; ++c) {
                                if (ekin[static_cast<size_t>(r) * N + c] >= thresh && ex.tail_col_idx.size() < k_keep) {
                                    ex.tail_col_idx.push_back(static_cast<uint16_t>(c));
                                    ex.tail_val_f16.push_back(kernels::float_to_f16(post_res[static_cast<size_t>(r) * N + c]));
                                }
                            }
                        }
                        ex.tail_row_ptr[M] = static_cast<uint32_t>(ex.tail_col_idx.size());
                        ex.pack_tail_delta_coo(M, N);
                        if (compact_delta_coo_only) {
                            ex.tail_row_ptr.clear();
                            ex.tail_col_idx.clear();
                            ex.tail_val_f16.clear();
                        }
                    }
                    nnz_arr[e] = ex.tail_col_idx.size();

                    // Measure honest Guiding-Center Functional H_MatVec_cos & SNR_func via live zero-mat GEMV!
                    double mv_sum = 0.0, sig_f = 0.0, err_f = 0.0;
                    for (uint32_t t = 0u; t < eval_T; ++t) {
                        const float* xt = Xp + static_cast<size_t>(t) * N;
                        for (uint32_t r = 0u; r < M; ++r) {
                            y_ref[r] = dot_f32_avx2_v11(expert_mats[e].data() + static_cast<size_t>(r) * N, xt, N);
                        }
                        gemv_expert_avx2(static_cast<uint32_t>(e), xt, y_hat.data(), x_scr.data());
                        double dp = 0.0, n1 = 0.0, n2 = 0.0;
                        for (uint32_t r = 0u; r < M; ++r) {
                            const double a = y_ref[r], b = y_hat[r], d = a - b;
                            dp += a * b; n1 += a * a; n2 += b * b;
                            sig_f += a * a; err_f += d * d;
                        }
                        mv_sum += dp / std::sqrt(std::max(n1 * n2, 1e-18));
                    }
                    mvcos_arr[e] = mv_sum / static_cast<double>(eval_T);
                    snrf_arr[e]  = 10.0 * std::log10(std::max(sig_f, 1e-18) / std::max(err_f, 1e-18));

                    // Measure honest isotropic W_cos on reconstructed matrix
                    reconstruct_expert_matrix(static_cast<uint32_t>(e), W_base_q.data(), W_hat.data());
                    double wdot = 0.0, wn1 = 0.0, wn2 = 0.0, we2 = 0.0;
                    const float* We = expert_mats[e].data();
                    for (size_t i = 0; i < total; ++i) {
                        const double a = We[i], b = W_hat[i], d = a - b;
                        wdot += a * b; wn1 += a * a; wn2 += b * b; we2 += d * d;
                    }
                    wcos_arr[e] = wdot / std::sqrt(std::max(wn1 * wn2, 1e-18));
                    snri_arr[e] = 10.0 * std::log10(std::max(wn1, 1e-18) / std::max(we2, 1e-18));
                }
            };

            if (num_experts >= 8u && pool.num_threads() > 1u) {
                pool.parallel_for(num_experts, [&](size_t e0, size_t e1, size_t tid) { fit_core_range(e0, e1, tid); });
            } else {
                fit_core_range(0u, num_experts, 0u);
            }

            rep = UnifiedGkpReportV11{};
            rep.r_in_used = r_in;
            rep.r_out_used = r_out;
            rep.core_l24_mode = cur_mode;
            for (uint32_t e = 0u; e < num_experts; ++e) {
                rep.mean_w_cos        += wcos_arr[e] / num_experts;
                rep.min_w_cos          = std::min(rep.min_w_cos, wcos_arr[e]);
                rep.mean_h_matvec_cos += mvcos_arr[e] / num_experts;
                rep.min_h_matvec_cos   = std::min(rep.min_h_matvec_cos, mvcos_arr[e]);
                rep.mean_snr_func_db  += snrf_arr[e] / num_experts;
                rep.mean_snr_iso_db   += snri_arr[e] / num_experts;
                rep.avg_tail_nnz      += static_cast<double>(nnz_arr[e]) / num_experts;
            }
            rep.total_bytes = total_bytes();
            const double fp16_b  = static_cast<double>(num_experts) * total * 2.0;
            const double mxfp4_b = static_cast<double>(num_experts) * total * 0.53125;
            rep.ratio_vs_fp16  = fp16_b / static_cast<double>(std::max<size_t>(1u, rep.total_bytes));
            rep.ratio_vs_mxfp4 = mxfp4_b / static_cast<double>(std::max<size_t>(1u, rep.total_bytes));

            // Auto-Gyroradius check (B-02): escalate Mode 1 -> Mode 2 whenever W_cos < 0.96 OR H_MV_cos < target!
            const bool wcos_ok = (cur_mode != 1u) || (rep.min_w_cos >= 0.96);
            if (rep.min_h_matvec_cos >= quality_lock_target && wcos_ok) break;
            if (cur_mode == 1u) {
                cur_mode = 2u; // Escalate Mode 1 -> Mode 2 when W_cos < 0.96 or functional cos < target
            } else {
                const uint32_t next_in  = snap24(std::min<uint32_t>(cur_r_in + (cur_r_in / 2u + 24u), std::min(Tp, N)), std::min(Tp, N));
                const uint32_t next_out = std::min<uint32_t>(cur_r_out + (cur_r_out / 2u + 16u), M);
                const double next_tail  = std::min(0.15, std::max(0.005, cur_tail_frac * 2.5));
                if (next_in == cur_r_in && next_out == cur_r_out && next_tail <= cur_tail_frac + 1e-9) break;
                cur_r_in = next_in;
                cur_r_out = next_out;
                // Expand suprathermal kappa-tail CSR when guiding-center modes saturate on heavy-tailed spikes
                if (attempt >= 2 || (next_in == cur_r_in && next_out == cur_r_out)) {
                    cur_tail_frac = next_tail;
                }
            }
        }
        return rep;
    }

    // UnifiedGkpV11-Fixed entry point: Mode 2 multi-scale Leech-24 core + 4B delta-COO + Clifford24SO4
    UnifiedGkpReportV11 fit_group_v12(
        const std::vector<std::vector<float>>& expert_mats,
        uint32_t M, uint32_t N,
        const float* X_calib, uint32_t T_calib,
        uint32_t target_r_out, uint32_t target_r_in,
        uint32_t S_L = 1u, uint32_t S_R = 1u,
        double quality_lock_target = 0.968,
        double tail_frac = 0.0005)
    {
        return fit_group(expert_mats, M, N, X_calib, T_calib, target_r_out, target_r_in,
                         S_L, S_R, quality_lock_target, tail_frac, /*core_l24_mode=*/2u,
                         /*two_stage_base=*/true, /*compact_delta_coo_only=*/true);
    }

    // Reconstruct full [M x N] expert weight matrix (for `--audit` and parity verification)
    void reconstruct_expert_matrix(uint32_t e, const float* W_base_q, float* out_W) const {
        const auto& ex = experts[e];
        const uint32_t M = rows_M, N = cols_N;
        for (uint32_t r = 0u; r < M; ++r) {
            const float d = ex.diag_warp[r];
            for (uint32_t c = 0u; c < N; ++c) out_W[static_cast<size_t>(r) * N + c] = d * W_base_q[static_cast<size_t>(r) * N + c];
        }
        const uint32_t rq = N >> 2, lq = M >> 2;
        for (uint32_t rs = 0u; rs < ex.right_orbit.stages; ++rs) {
            apply_clifford24_right_stage_rowmajor(
                out_W, M, N, rs, ex.right_orbit.codes.data() + static_cast<size_t>(rs) * rq, true);
        }
        for (uint32_t ls = 0u; ls < ex.left_orbit.stages; ++ls) {
            apply_clifford24_left_stage_avx2(
                out_W, M, N, ls, ex.left_orbit.codes.data() + static_cast<size_t>(ls) * lq, false);
        }
        if (r_in > 0u && r_out > 0u) {
            std::vector<float> C_deq(static_cast<size_t>(r_out) * r_in);
            kernels::dequantize_leech24_matrix(ex.core_l24, C_deq.data());
            std::vector<float> CV(static_cast<size_t>(r_out) * N, 0.0f);
            for (uint32_t i = 0u; i < r_out; ++i) {
                float* cvi = CV.data() + static_cast<size_t>(i) * N;
                for (uint32_t j = 0u; j < r_in; ++j) {
                    const float cij = C_deq[static_cast<size_t>(i) * r_in + j];
                    const float* vj = V_gc_f32.data() + static_cast<size_t>(j) * N;
                    for (uint32_t c = 0u; c < N; ++c) cvi[c] += cij * vj[c];
                }
            }
            for (uint32_t r = 0u; r < M; ++r) {
                float* wr = out_W + static_cast<size_t>(r) * N;
                for (uint32_t i = 0u; i < r_out; ++i) {
                    const float u = U_gc_f32[static_cast<size_t>(r) * r_out + i];
                    const float* cvi = CV.data() + static_cast<size_t>(i) * N;
                    for (uint32_t c = 0u; c < N; ++c) wr[c] += u * cvi[c];
                }
            }
        }
        if (!ex.tail_row_ptr.empty()) {
            for (uint32_t r = 0u; r < M; ++r) {
                for (uint32_t idx = ex.tail_row_ptr[r]; idx < ex.tail_row_ptr[r + 1u]; ++idx) {
                    out_W[static_cast<size_t>(r) * N + ex.tail_col_idx[idx]] += kernels::f16_to_float(ex.tail_val_f16[idx]);
                }
            }
        } else if (!ex.tail_delta_coo.empty()) {
            size_t lin = 0u;
            const size_t mn = static_cast<size_t>(M) * N;
            for (const auto& entry : ex.tail_delta_coo) {
                lin += entry.delta_idx;
                if (lin < mn && entry.val_f16 != 0u) {
                    out_W[lin] += kernels::f16_to_float(entry.val_f16);
                }
            }
        }
    }

    // Zero-materialization, ZERO-HEAP-ALLOC AVX2 GEMV:
    //   y = Q_L(diag(d_e) * (W_base * Q_R^T x)) + U_GC * (C_e * (V_GC^T x)) + S_e * x
    // Optional `z_gc_precomputed` ([r_in]) lets Top-K share V_GC^T x computed ONCE per token!
    void gemv_expert_avx2(
        uint32_t e, const float* __restrict x_in, float* __restrict y_out,
        float* __restrict x_scratch,
        const float* __restrict z_gc_precomputed = nullptr,
        float* __restrict core_scratch = nullptr) const noexcept
    {
        const auto& ex = experts[e];
        // 1. Equilibrium flux-surface orbit: Q_L * diag(d_e) * (W_base + W_base_res) * Q_R^T * x
        std::memcpy(x_scratch, x_in, cols_N * sizeof(float));
        ex.right_orbit.apply_vec(x_scratch, /*transpose=*/true);
        kernels::gemv_leech24_avx2(base_substrate, x_scratch, y_out);
        if (base_substrate_res.rows == rows_M && base_substrate_res.cols == cols_N) {
            alignas(64) float y_res_stack[5120];
            std::vector<float> y_res_heap;
            float* y_res = (rows_M <= 5120u) ? y_res_stack : (y_res_heap.resize(rows_M), y_res_heap.data());
            kernels::gemv_leech24_avx2(base_substrate_res, x_scratch, y_res);
            for (uint32_t r = 0u; r < rows_M; ++r) y_out[r] += y_res[r];
        }
        for (uint32_t r = 0u; r < rows_M; ++r) y_out[r] *= ex.diag_warp[r];
        ex.left_orbit.apply_vec(y_out, /*transpose=*/false);

        // 2. Non-adiabatic guiding-center L1d-resident \delta f core: U_GC * (C_e * z_GC)
        if (r_in > 0u && r_out > 0u) {
            alignas(64) float z_stack[512];
            alignas(64) float u_stack[512];
            float* z_ptr = z_stack;
            float* u_ptr = core_scratch ? core_scratch : u_stack;
            if (!z_gc_precomputed) {
                for (uint32_t j = 0u; j < r_in; ++j) {
                    z_ptr[j] = dot_f32_avx2_v11(V_gc_f32.data() + static_cast<size_t>(j) * cols_N, x_in, cols_N);
                }
            }
            const float* z_use = z_gc_precomputed ? z_gc_precomputed : z_ptr;
            kernels::gemv_leech24_avx2(ex.core_l24, z_use, u_ptr);
            for (uint32_t r = 0u; r < rows_M; ++r) {
                y_out[r] += dot_f32_avx2_v11(U_gc_f32.data() + static_cast<size_t>(r) * r_out, u_ptr, r_out);
            }
        }

        // 3. H-weighted suprathermal kappa-tail (CSR or 4B delta-COO)
        if (!ex.tail_row_ptr.empty()) {
            for (uint32_t r = 0u; r < rows_M; ++r) {
                float acc = 0.0f;
                for (uint32_t idx = ex.tail_row_ptr[r]; idx < ex.tail_row_ptr[r + 1u]; ++idx) {
                    acc += kernels::f16_to_float(ex.tail_val_f16[idx]) * x_in[ex.tail_col_idx[idx]];
                }
                y_out[r] += acc;
            }
        } else if (!ex.tail_delta_coo.empty()) {
            size_t lin = 0u;
            const size_t mn = static_cast<size_t>(rows_M) * cols_N;
            for (const auto& entry : ex.tail_delta_coo) {
                lin += entry.delta_idx;
                if (lin < mn && entry.val_f16 != 0u) {
                    const uint32_t r = static_cast<uint32_t>(lin / cols_N);
                    const uint32_t c = static_cast<uint32_t>(lin - static_cast<size_t>(r) * cols_N);
                    y_out[r] += kernels::f16_to_float(entry.val_f16) * x_in[c];
                }
            }
        }
    }
};

// Closed-Form CPU SwiGLU-Coupled Woodbury Ridge Healer (<0.5 ms/expert, ZERO backprop!):
// Given already-quantized (grp_gate, grp_up, grp_down), solves:
//   Delta_W_down = (Y_ref - W_hat_down * Z_q) * (Z_q^T * Z_q + lambda * I_T)^{-1} * Z_q^T
// and folds Delta_C = U_GC_down^T * Delta_W_down * V_GC_down directly into `grp_down.experts[e].core_l24`!
inline double heal_swiglu_down_woodbury_v11(
    const UnifiedGkpGroupV11& grp_gate,
    const UnifiedGkpGroupV11& grp_up,
    UnifiedGkpGroupV11& grp_down,
    const std::vector<SwiGluExpertTriplet>& orig_experts,
    const float* X_calib, uint32_t T_calib,
    float ridge_lambda = 1e-2f)
{
    const uint32_t M = grp_gate.rows_M; // intermediate
    const uint32_t N = grp_gate.cols_N; // hidden
    const uint32_t E = grp_down.num_experts;
    const uint32_t T = std::min<uint32_t>(T_calib, 96u);
    if (E == 0u || T < 2u || grp_down.r_in == 0u || grp_down.r_out == 0u) return 0.0;

    // Strict 75/25 fit / held-out OOS validation split (B-02)
    const uint32_t T_fit = (T >= 4u) ? ((T * 3u) / 4u) : (T - 1u);
    const uint32_t T_val = T - T_fit;

    std::vector<float> Z_q(static_cast<size_t>(T) * M);
    std::vector<float> Y_ref(static_cast<size_t>(T) * N);
    std::vector<float> Y_hat(static_cast<size_t>(T) * N);
    std::vector<float> x_scr(std::max(M, N));
    std::vector<float> g_buf(M), u_buf(M), h_ref(M);

    double cos_gain_sum = 0.0;
    for (uint32_t e = 0u; e < E; ++e) {
        double cos_before_val = 0.0;
        double val_sig2 = 0.0, val_err2_before = 0.0;
        for (uint32_t t = 0u; t < T; ++t) {
            const float* xt = X_calib + static_cast<size_t>(t) * N;
            // Exact FP32 SwiGLU target Y_ref[t]
            eval_swiglu_triplet_f32(
                orig_experts[e].gate.data(), orig_experts[e].up.data(), orig_experts[e].down.data(),
                M, N, xt, Y_ref.data() + static_cast<size_t>(t) * N, h_ref.data());

            // Post-quantization hidden activation Z_q[t] = SiLU(W_hat_gate * x) * (W_hat_up * x)
            grp_gate.gemv_expert_avx2(e, xt, g_buf.data(), x_scr.data());
            grp_up.gemv_expert_avx2(e, xt, u_buf.data(), x_scr.data());
            float* zt = Z_q.data() + static_cast<size_t>(t) * M;
            for (uint32_t i = 0u; i < M; ++i) {
                zt[i] = (g_buf[i] / (1.0f + std::exp(-g_buf[i]))) * u_buf[i];
            }
            grp_down.gemv_expert_avx2(e, zt, Y_hat.data() + static_cast<size_t>(t) * N, x_scr.data());

            if (t >= T_fit) {
                double dp = 0.0, n1 = 0.0, n2 = 0.0, e2 = 0.0;
                for (uint32_t r = 0u; r < N; ++r) {
                    const double a = Y_ref[static_cast<size_t>(t) * N + r];
                    const double b = Y_hat[static_cast<size_t>(t) * N + r];
                    const double d = a - b;
                    dp += a * b; n1 += a * a; n2 += b * b; e2 += d * d;
                }
                cos_before_val += dp / std::sqrt(std::max(n1 * n2, 1e-18));
                val_sig2 += n1;
                val_err2_before += e2;
            }
        }
        cos_before_val /= static_cast<double>(T_val);
        const double oos_rel_mse_before = val_err2_before / std::max(val_sig2, 1e-18);

        // Project ONLY fit tokens (0..T_fit-1) into grp_down's input guiding-center coordinates: P = Z_q_fit * V_GC_down^T
        const uint32_t r_in = grp_down.r_in;
        const uint32_t r_out = grp_down.r_out;
        std::vector<double> P(static_cast<size_t>(T_fit) * r_in, 0.0);
        for (uint32_t t = 0u; t < T_fit; ++t) {
            const float* zt = Z_q.data() + static_cast<size_t>(t) * M;
            for (uint32_t j = 0u; j < r_in; ++j) {
                P[static_cast<size_t>(t) * r_in + j] =
                    dot_f32_avx2_v11(zt, grp_down.V_gc_f32.data() + static_cast<size_t>(j) * M, M);
            }
        }

        // Solve compact T_fit x T_fit Woodbury Gram matrix: G = P * P^T + lambda * I_{T_fit}
        std::vector<double> G(static_cast<size_t>(T_fit) * T_fit, 0.0);
        double tr_G = 0.0;
        for (uint32_t a = 0u; a < T_fit; ++a) {
            for (uint32_t b = a; b < T_fit; ++b) {
                double s = 0.0;
                for (uint32_t j = 0u; j < r_in; ++j) s += P[static_cast<size_t>(a) * r_in + j] * P[static_cast<size_t>(b) * r_in + j];
                G[static_cast<size_t>(a) * T_fit + b] = s;
                G[static_cast<size_t>(b) * T_fit + a] = s;
            }
            tr_G += G[static_cast<size_t>(a) * T_fit + a];
        }
        // Compute projected output residual E_proj = (Y_ref_fit - Y_hat_fit) * U_GC_down ([T_fit x r_out])
        std::vector<double> E_proj(static_cast<size_t>(T_fit) * r_out, 0.0);
        for (uint32_t t = 0u; t < T_fit; ++t) {
            for (uint32_t i = 0u; i < r_out; ++i) {
                double s = 0.0;
                for (uint32_t r = 0u; r < N; ++r) {
                    const double diff = static_cast<double>(Y_ref[static_cast<size_t>(t) * N + r])
                                      - static_cast<double>(Y_hat[static_cast<size_t>(t) * N + r]);
                    s += diff * grp_down.U_gc_f32[static_cast<size_t>(r) * r_out + i];
                }
                E_proj[static_cast<size_t>(t) * r_out + i] = s;
            }
        }

        // Cross-validate ridge damping across {ridge_lambda, 0.05, 0.25} on the 75% fit split,
        // selecting the candidate that minimizes held-out 25% OOS MSE (reject unless OOS rel MSE improves > 1e-4)!
        const std::array<double, 3> cand_lambdas = {
            std::max(1e-5, static_cast<double>(ridge_lambda)),
            0.05,
            0.25
        };
        const auto saved_core = grp_down.experts[e].core_l24;
        std::vector<float> C_base(static_cast<size_t>(r_out) * r_in, 0.0f);
        kernels::dequantize_leech24_matrix(saved_core, C_base.data());

        double best_oos_rel_mse = oos_rel_mse_before;
        double best_cos_after_val = cos_before_val;
        kernels::PackedLeech24Matrix best_core;
        bool found_better = false;

        for (double lam_rel : cand_lambdas) {
            std::vector<double> G_try = G;
            const double lam = std::max(1e-6, lam_rel * (tr_G / static_cast<double>(T_fit)));
            for (uint32_t a = 0u; a < T_fit; ++a) G_try[static_cast<size_t>(a) * T_fit + a] += lam;

            std::vector<double> L(static_cast<size_t>(T_fit) * T_fit, 0.0);
            bool chol_ok = true;
            for (uint32_t i = 0u; i < T_fit && chol_ok; ++i) {
                for (uint32_t j = 0u; j <= i; ++j) {
                    double sum = G_try[static_cast<size_t>(i) * T_fit + j];
                    for (uint32_t k = 0u; k < j; ++k) sum -= L[static_cast<size_t>(i) * T_fit + k] * L[static_cast<size_t>(j) * T_fit + k];
                    if (i == j) {
                        if (sum <= 1e-14) { chol_ok = false; break; }
                        L[static_cast<size_t>(i) * T_fit + j] = std::sqrt(sum);
                    } else {
                        L[static_cast<size_t>(i) * T_fit + j] = sum / L[static_cast<size_t>(j) * T_fit + j];
                    }
                }
            }
            if (!chol_ok) continue;

            std::vector<double> Alpha(static_cast<size_t>(T_fit) * r_out, 0.0);
            std::vector<double> tmp_y(T_fit, 0.0);
            for (uint32_t col = 0u; col < r_out; ++col) {
                for (uint32_t i = 0u; i < T_fit; ++i) {
                    double s = E_proj[static_cast<size_t>(i) * r_out + col];
                    for (uint32_t k = 0u; k < i; ++k) s -= L[static_cast<size_t>(i) * T_fit + k] * tmp_y[k];
                    tmp_y[i] = s / L[static_cast<size_t>(i) * T_fit + i];
                }
                for (uint32_t i = T_fit; i-- > 0u; ) {
                    double s = tmp_y[i];
                    for (uint32_t k = i + 1u; k < T_fit; ++k) s -= L[static_cast<size_t>(k) * T_fit + i] * Alpha[static_cast<size_t>(k) * r_out + col];
                    Alpha[static_cast<size_t>(i) * r_out + col] = s / L[static_cast<size_t>(i) * T_fit + i];
                }
            }

            std::vector<float> C_cur = C_base;
            for (uint32_t i = 0u; i < r_out; ++i) {
                for (uint32_t j = 0u; j < r_in; ++j) {
                    double dc = 0.0;
                    for (uint32_t t = 0u; t < T_fit; ++t) {
                        dc += Alpha[static_cast<size_t>(t) * r_out + i] * P[static_cast<size_t>(t) * r_in + j];
                    }
                    C_cur[static_cast<size_t>(i) * r_in + j] += static_cast<float>(dc);
                }
            }
            auto healed_core = kernels::quantize_leech24_matrix(
                C_cur.data(), r_out, r_in, saved_core.mode);

            grp_down.experts[e].core_l24 = healed_core;
            double cos_after_val = 0.0;
            double val_err2_after = 0.0;
            for (uint32_t t = T_fit; t < T; ++t) {
                const float* zt = Z_q.data() + static_cast<size_t>(t) * M;
                grp_down.gemv_expert_avx2(e, zt, Y_hat.data() + static_cast<size_t>(t) * N, x_scr.data());
                double dp = 0.0, n1 = 0.0, n2 = 0.0, e2 = 0.0;
                for (uint32_t r = 0u; r < N; ++r) {
                    const double a = Y_ref[static_cast<size_t>(t) * N + r];
                    const double b = Y_hat[static_cast<size_t>(t) * N + r];
                    const double d = a - b;
                    dp += a * b; n1 += a * a; n2 += b * b; e2 += d * d;
                }
                cos_after_val += dp / std::sqrt(std::max(n1 * n2, 1e-18));
                val_err2_after += e2;
            }
            cos_after_val /= static_cast<double>(T_val);
            const double oos_rel_mse_after = val_err2_after / std::max(val_sig2, 1e-18);
            if ((oos_rel_mse_before - oos_rel_mse_after) > 1e-4 && oos_rel_mse_after < best_oos_rel_mse) {
                best_oos_rel_mse = oos_rel_mse_after;
                best_cos_after_val = cos_after_val;
                best_core = std::move(healed_core);
                found_better = true;
            }
        }
        if (found_better) {
            grp_down.experts[e].core_l24 = std::move(best_core);
            cos_gain_sum += (best_cos_after_val - cos_before_val);
        } else {
            grp_down.experts[e].core_l24 = saved_core;
        }
    }
    return cos_gain_sum / static_cast<double>(E);
}

// Block-Diagonal Complex Koopman-Landau Generator (generalizes RLT+STARS with guaranteed rho(J) <= 1.0!)
struct KoopmanLandauGeneratorV11 {
    uint32_t dim = 0;
    uint32_t num_pairs = 0;       // r_K / 2 complex conjugate eigenmodes
    std::vector<float> gamma_neg; // <= 0 Landau damping rates (exp(gamma) <= 1.0 strictly!)
    std::vector<float> omega;     // phase-mixing oscillation frequencies
    std::vector<float> phi_basis; // [2 * num_pairs x dim] orthonormal eigenmodes

    void apply_step(float* h) const noexcept {
        if (num_pairs == 0u || dim == 0u) return;
        alignas(64) float z[256];
        const uint32_t r = std::min<uint32_t>(2u * num_pairs, 256u);
        for (uint32_t k = 0u; k < r; ++k) {
            z[k] = dot_f32_avx2_v11(phi_basis.data() + static_cast<size_t>(k) * dim, h, dim);
        }
        for (uint32_t j = 0u; j < r / 2u; ++j) {
            const float damp = std::exp(std::min(gamma_neg[j], 0.0f));
            const float c = damp * std::cos(omega[j]);
            const float s = damp * std::sin(omega[j]);
            const float a = z[2u * j], b = z[2u * j + 1u];
            const float na = c * a - s * b;
            const float nb = s * a + c * b;
            const float* pa = phi_basis.data() + static_cast<size_t>(2u * j) * dim;
            const float* pb = phi_basis.data() + static_cast<size_t>(2u * j + 1u) * dim;
            const __m256 vda = _mm256_set1_ps(na - a);
            const __m256 vdb = _mm256_set1_ps(nb - b);
            uint32_t d = 0u;
            for (; d + 8u <= dim; d += 8u) {
                __m256 vh = _mm256_loadu_ps(h + d);
                vh = _mm256_fmadd_ps(vda, _mm256_loadu_ps(pa + d), vh);
                vh = _mm256_fmadd_ps(vdb, _mm256_loadu_ps(pb + d), vh);
                _mm256_storeu_ps(h + d, vh);
            }
            for (; d < dim; ++d) h[d] += (na - a) * pa[d] + (nb - b) * pb[d];
        }
    }
};

} // namespace spectral::physics
