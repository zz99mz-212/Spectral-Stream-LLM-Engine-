#pragma once
// Spectral-Stream-CPP v19.0 Wave A4: WKB / Instanton Quantum Tunneling Quantizer
//
// Escapes discrete local minima in sub-1.5 bpw / 2-bit quantization where single-bit
// greedy coordinate descent (RTN, GPTQ, Qronos) stalls behind coupled Hessian energy barriers:
//   min_{q in Q^N}  E(q) = 0.5 * (q - w)^T * H * (q - w)
//
// Algorithm (Pure C++20 + AVX2, Zero Python):
//   1. Build top-K normalized Hessian coupling graph N(i) once per layer:
//        |H_ij| / sqrt(H_ii * H_jj)
//   2. Maintain exact residual gradient g = H * (q - w) via stride-1 AVX2 FMA updates.
//   3. Execute annealed WKB sweeps (hbar_eff -> 0 on final 2 greedy sweeps):
//        - Hamming-1 coordinate descent
//        - Hamming-2 barrier-crossing instanton tunneling over top-K neighbors:
//            dE(i,j) = dE(i) + dE(j) + H_ij * d_i * d_j
//            S_E({i,j}) = |d_i|*sqrt(2*H_ii*max(0,dE_i)) + |d_j|*sqrt(2*H_jj*max(0,dE_j))
//        - Hamming-3 frustrated triad tunneling on top frustrated nodes
//   4. Strictly monotonic energy guarantee: energy_after <= energy_before.
//
// Hygiene: uses canonical spectral::simd::hsum256_ps / dot_f32_avx2 (0 local hsum definitions).

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <mutex>
#include <numeric>
#include <vector>

#include "../kernels/avx2_primitives.hpp"
#include "../kernels/ccx_threadpool.hpp"

namespace spectral::physics {

struct QuantumTunnelConfig {
    uint32_t max_sweeps      = 6u;
    uint32_t k_neighbors     = 16u;
    uint32_t max_frust_nodes = 64u;
    float    hbar_init       = 0.15f;
    float    min_gain_tol    = 1e-7f;
    uint64_t rng_seed        = 0x7044E11A57A4ULL;
};

struct QuantumTunnelStats {
    uint64_t hamming1_flips   = 0u;
    uint64_t hamming2_tunnels = 0u;
    uint64_t hamming3_tunnels = 0u;
    double   energy_before    = 0.0;
    double   energy_after     = 0.0;
    double   snr_gain_db      = 0.0;
};

struct HessianCouplingGraph {
    uint32_t cols = 0u;
    uint32_t k    = 16u;
    std::vector<float>    diag;    // [cols] H_ii
    std::vector<uint16_t> nbr_idx; // [cols * k]
    std::vector<float>    nbr_val; // [cols * k] H_ij

    static HessianCouplingGraph build(const float* H_dense, uint32_t cols, uint32_t k = 16u) {
        HessianCouplingGraph g;
        if (!H_dense || cols == 0u || k == 0u) return g;
        g.cols = cols;
        g.k    = k;
        g.diag.resize(cols, 0.0f);
        g.nbr_idx.assign(static_cast<size_t>(cols) * k, 0u);
        g.nbr_val.assign(static_cast<size_t>(cols) * k, 0.0f);

        std::vector<float> inv_sqrt_diag(cols, 0.0f);
        for (uint32_t i = 0u; i < cols; ++i) {
            const float hii = H_dense[static_cast<size_t>(i) * cols + i];
            g.diag[i] = hii;
            inv_sqrt_diag[i] = (hii > 1e-18f) ? (1.0f / std::sqrt(hii)) : 0.0f;
        }

        const uint32_t k_eff = std::min<uint32_t>(k, (cols > 1u) ? (cols - 1u) : 0u);
        struct NbrCand {
            float    score;
            uint16_t idx;
            float    val;
        };
        std::vector<NbrCand> cands;
        cands.reserve(cols);

        for (uint32_t i = 0u; i < cols; ++i) {
            cands.clear();
            const float* hi = H_dense + static_cast<size_t>(i) * cols;
            const float is_i = inv_sqrt_diag[i];
            for (uint32_t j = 0u; j < cols; ++j) {
                if (j == i) continue;
                const float hij = hi[j];
                const float norm_c = std::abs(hij) * is_i * inv_sqrt_diag[j];
                cands.push_back(NbrCand{norm_c, static_cast<uint16_t>(j), hij});
            }
            if (k_eff < cands.size()) {
                std::nth_element(
                    cands.begin(),
                    cands.begin() + static_cast<std::ptrdiff_t>(k_eff),
                    cands.end(),
                    [](const NbrCand& a, const NbrCand& b) {
                        if (a.score != b.score) return a.score > b.score;
                        return a.idx < b.idx;
                    });
            }
            std::sort(
                cands.begin(),
                cands.begin() + static_cast<std::ptrdiff_t>(k_eff),
                [](const NbrCand& a, const NbrCand& b) {
                    if (a.score != b.score) return a.score > b.score;
                    return a.idx < b.idx;
                });

            const size_t base = static_cast<size_t>(i) * k;
            for (uint32_t t = 0u; t < k_eff; ++t) {
                g.nbr_idx[base + t] = cands[t].idx;
                g.nbr_val[base + t] = cands[t].val;
            }
            for (uint32_t t = k_eff; t < k; ++t) {
                g.nbr_idx[base + t] = static_cast<uint16_t>(i);
                g.nbr_val[base + t] = 0.0f;
            }
        }
        return g;
    }
};

namespace qt_detail {

inline void axpy_f32_avx2(float* __restrict dst, const float* __restrict src,
                          float alpha, uint32_t n) noexcept {
    uint32_t c = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 va = _mm256_set1_ps(alpha);
    for (; c + 16u <= n; c += 16u) {
        _mm256_storeu_ps(dst + c,      _mm256_fmadd_ps(va, _mm256_loadu_ps(src + c),      _mm256_loadu_ps(dst + c)));
        _mm256_storeu_ps(dst + c + 8u, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + c + 8u), _mm256_loadu_ps(dst + c + 8u)));
    }
    for (; c + 8u <= n; c += 8u) {
        _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + c), _mm256_loadu_ps(dst + c)));
    }
#endif
    for (; c < n; ++c) dst[c] += alpha * src[c];
}

inline double compute_quad_energy(const float* __restrict r, const float* __restrict g, uint32_t n) noexcept {
    double acc = 0.0;
    uint32_t c = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 vsum = _mm256_setzero_ps();
    for (; c + 8u <= n; c += 8u) {
        vsum = _mm256_fmadd_ps(_mm256_loadu_ps(r + c), _mm256_loadu_ps(g + c), vsum);
    }
    acc = static_cast<double>(spectral::simd::hsum256_ps(vsum));
#endif
    for (; c < n; ++c) acc += static_cast<double>(r[c]) * static_cast<double>(g[c]);
    return 0.5 * acc;
}

inline double splitmix_u01(uint64_t& state) noexcept {
    const uint64_t z = spectral::simd::splitmix64_next(state);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

} // namespace qt_detail

// Refines quantized codebook indices q_idx_inout[cols] in-place via WKB Hamming-1/2/3
// instanton tunneling, monotonically guaranteeing energy_after <= energy_before.
inline QuantumTunnelStats quantum_tunnel_refine_row(
    const float* w_row,
    const float* codebook_levels,
    uint32_t n_levels,
    float row_scale,
    const HessianCouplingGraph& hgraph,
    const float* H_dense,
    uint8_t* q_idx_inout,
    const QuantumTunnelConfig& cfg = {})
{
    QuantumTunnelStats stats{};
    const uint32_t cols = hgraph.cols;
    if (!w_row || !codebook_levels || n_levels < 2u || cols == 0u || !H_dense || !q_idx_inout) {
        return stats;
    }

    std::vector<float> scaled_lvls(n_levels);
    for (uint32_t l = 0u; l < n_levels; ++l) {
        scaled_lvls[l] = row_scale * codebook_levels[l];
    }

    std::vector<float> q(cols, 0.0f);
    std::vector<float> r(cols, 0.0f);
    std::vector<float> g(cols, 0.0f);

    auto recompute_state = [&](const std::vector<uint8_t>& idx_vec) {
        for (uint32_t i = 0u; i < cols; ++i) {
            const uint8_t li = std::min<uint8_t>(idx_vec[i], static_cast<uint8_t>(n_levels - 1u));
            q[i] = scaled_lvls[li];
            r[i] = q[i] - w_row[i];
        }
        for (uint32_t i = 0u; i < cols; ++i) {
            g[i] = spectral::simd::dot_f32_avx2(H_dense + static_cast<size_t>(i) * cols, r.data(), cols);
        }
    };

    std::vector<uint8_t> cur_idx(q_idx_inout, q_idx_inout + cols);
    for (uint32_t i = 0u; i < cols; ++i) {
        if (cur_idx[i] >= n_levels) cur_idx[i] = static_cast<uint8_t>(n_levels - 1u);
    }
    recompute_state(cur_idx);

    const double e0 = qt_detail::compute_quad_energy(r.data(), g.data(), cols);
    stats.energy_before = e0;

    std::vector<uint8_t> best_idx = cur_idx;
    double best_energy = e0;

    auto apply_flip = [&](uint32_t u, uint8_t new_lvl) noexcept {
        const float new_q = scaled_lvls[new_lvl];
        const float du = new_q - q[u];
        cur_idx[u] = new_lvl;
        q[u] = new_q;
        r[u] += du;
        qt_detail::axpy_f32_avx2(g.data(), H_dense + static_cast<size_t>(u) * cols, du, cols);
    };

    const uint32_t k_nbr = hgraph.k;
    const uint32_t total_sweeps = std::max<uint32_t>(2u, cfg.max_sweeps);
    const uint32_t anneal_sweeps = (total_sweeps > 2u) ? (total_sweeps - 2u) : 0u;
    uint64_t rng = cfg.rng_seed ^ (static_cast<uint64_t>(cols) * 0x9E3779B97F4A7C15ULL);
    bool restored_best_for_polish = false;

    std::vector<uint32_t> frust_nodes;
    frust_nodes.reserve(cols);

    for (uint32_t sweep = 0u; sweep < total_sweeps; ++sweep) {
        const bool is_greedy_polish = (sweep >= anneal_sweeps);
        const float hbar_eff = is_greedy_polish
            ? 0.0f
            : cfg.hbar_init * (1.0f - static_cast<float>(sweep) / static_cast<float>(std::max<uint32_t>(1u, anneal_sweeps)));

        if (is_greedy_polish && !restored_best_for_polish) {
            const double cur_e = qt_detail::compute_quad_energy(r.data(), g.data(), cols);
            if (cur_e > best_energy) {
                cur_idx = best_idx;
                recompute_state(cur_idx);
            }
            restored_best_for_polish = true;
        }

        // 1. Hamming-1 coordinate descent sweep
        for (uint32_t i = 0u; i < cols; ++i) {
            const float hii = hgraph.diag[i];
            const float gi  = g[i];
            const float qi  = q[i];
            const uint8_t old_l = cur_idx[i];
            uint8_t best_l = old_l;
            double best_de = -static_cast<double>(cfg.min_gain_tol);

            for (uint32_t l = 0u; l < n_levels; ++l) {
                if (l == old_l) continue;
                const double du = static_cast<double>(scaled_lvls[l] - qi);
                const double de = 0.5 * static_cast<double>(hii) * du * du + du * static_cast<double>(gi);
                if (de < best_de) {
                    best_de = de;
                    best_l  = static_cast<uint8_t>(l);
                }
            }
            if (best_l != old_l) {
                apply_flip(i, best_l);
                ++stats.hamming1_flips;
            }
        }

        // 2. Hamming-2 barrier-crossing instanton sweep over top-K Hessian neighbors
        for (uint32_t i = 0u; i < cols; ++i) {
            const size_t base = static_cast<size_t>(i) * k_nbr;
            for (uint32_t t = 0u; t < k_nbr; ++t) {
                const uint32_t j = hgraph.nbr_idx[base + t];
                if (j <= i || j >= cols) continue;
                const float hij = hgraph.nbr_val[base + t];
                if (std::abs(hij) <= 1e-12f) continue;

                const float hii = hgraph.diag[i];
                const float hjj = hgraph.diag[j];
                const float gi  = g[i];
                const float gj  = g[j];
                const float qi  = q[i];
                const float qj  = q[j];
                const uint8_t old_li = cur_idx[i];
                const uint8_t old_lj = cur_idx[j];

                // Candidate levels for i and j (adjacent +/-1 when n_levels > 4, all levels when <= 4)
                uint8_t cand_i[4], cand_j[4];
                uint32_t n_ci = 0u, n_cj = 0u;
                if (n_levels <= 4u) {
                    for (uint32_t l = 0u; l < n_levels; ++l) {
                        if (l != old_li) cand_i[n_ci++] = static_cast<uint8_t>(l);
                        if (l != old_lj) cand_j[n_cj++] = static_cast<uint8_t>(l);
                    }
                } else {
                    if (old_li > 0u)             cand_i[n_ci++] = static_cast<uint8_t>(old_li - 1u);
                    if (old_li + 1u < n_levels)  cand_i[n_ci++] = static_cast<uint8_t>(old_li + 1u);
                    if (old_lj > 0u)             cand_j[n_cj++] = static_cast<uint8_t>(old_lj - 1u);
                    if (old_lj + 1u < n_levels)  cand_j[n_cj++] = static_cast<uint8_t>(old_lj + 1u);
                }

                double best_deij = 1e30;
                double best_se   = 1e30;
                uint8_t best_li = old_li, best_lj = old_lj;

                for (uint32_t a = 0u; a < n_ci; ++a) {
                    const uint8_t li = cand_i[a];
                    const double di  = static_cast<double>(scaled_lvls[li] - qi);
                    const double dei = 0.5 * static_cast<double>(hii) * di * di + di * static_cast<double>(gi);
                    for (uint32_t b = 0u; b < n_cj; ++b) {
                        const uint8_t lj = cand_j[b];
                        const double dj  = static_cast<double>(scaled_lvls[lj] - qj);
                        const double dej = 0.5 * static_cast<double>(hjj) * dj * dj + dj * static_cast<double>(gj);
                        const double deij = dei + dej + static_cast<double>(hij) * di * dj;
                        if (deij < best_deij) {
                            best_deij = deij;
                            best_li   = li;
                            best_lj   = lj;
                            const double se_i = std::abs(di) * std::sqrt(2.0 * std::max(0.0, static_cast<double>(hii)) * std::max(0.0, dei));
                            const double se_j = std::abs(dj) * std::sqrt(2.0 * std::max(0.0, static_cast<double>(hjj)) * std::max(0.0, dej));
                            best_se = se_i + se_j;
                        }
                    }
                }

                bool accept = false;
                if (best_deij < -static_cast<double>(cfg.min_gain_tol)) {
                    accept = true;
                } else if (hbar_eff > 0.0f && best_li != old_li && best_lj != old_lj && best_deij < 1e20) {
                    const double exponent = -(best_se + std::max(0.0, best_deij)) / static_cast<double>(hbar_eff);
                    if (exponent > -20.0) {
                        const double p_tun = std::exp(exponent);
                        if (qt_detail::splitmix_u01(rng) < p_tun) {
                            accept = true;
                        }
                    }
                }

                if (accept) {
                    apply_flip(i, best_li);
                    apply_flip(j, best_lj);
                    ++stats.hamming2_tunnels;
                }
            }
        }

        // 3. Hamming-3 frustrated triad tunneling on top frustrated nodes
        const uint32_t n_frust = std::min<uint32_t>(cfg.max_frust_nodes, cols);
        if (n_frust >= 3u && k_nbr >= 2u) {
            frust_nodes.resize(cols);
            std::iota(frust_nodes.begin(), frust_nodes.end(), 0u);
            auto frust_score = [&](uint32_t u) noexcept -> float {
                return std::abs(r[u] * g[u]);
            };
            if (n_frust < cols) {
                std::nth_element(
                    frust_nodes.begin(),
                    frust_nodes.begin() + static_cast<std::ptrdiff_t>(n_frust),
                    frust_nodes.end(),
                    [&](uint32_t a, uint32_t b) { return frust_score(a) > frust_score(b); });
            }

            for (uint32_t fi = 0u; fi < n_frust; ++fi) {
                const uint32_t i = frust_nodes[fi];
                const size_t base = static_cast<size_t>(i) * k_nbr;
                const uint32_t max_t = std::min<uint32_t>(k_nbr, 6u);

                for (uint32_t t1 = 0u; t1 < max_t; ++t1) {
                    const uint32_t j = hgraph.nbr_idx[base + t1];
                    if (j == i || j >= cols) continue;
                    const float hij = hgraph.nbr_val[base + t1];
                    if (std::abs(hij) <= 1e-12f) continue;

                    for (uint32_t t2 = t1 + 1u; t2 < max_t; ++t2) {
                        const uint32_t k = hgraph.nbr_idx[base + t2];
                        if (k == i || k == j || k >= cols) continue;
                        const float hik = hgraph.nbr_val[base + t2];
                        if (std::abs(hik) <= 1e-12f) continue;
                        const float hjk = H_dense[static_cast<size_t>(j) * cols + k];

                        const uint8_t old_li = cur_idx[i];
                        const uint8_t old_lj = cur_idx[j];
                        const uint8_t old_lk = cur_idx[k];

                        // Select best single-step direction for each of (i, j, k)
                        auto pick_adj = [&](uint32_t u, uint8_t old_l, uint8_t out_c[2]) -> uint32_t {
                            uint32_t cnt = 0u;
                            if (old_l > 0u)            out_c[cnt++] = static_cast<uint8_t>(old_l - 1u);
                            if (old_l + 1u < n_levels) out_c[cnt++] = static_cast<uint8_t>(old_l + 1u);
                            (void)u;
                            return cnt;
                        };
                        uint8_t ci[2], cj[2], ck[2];
                        const uint32_t nci = pick_adj(i, old_li, ci);
                        const uint32_t ncj = pick_adj(j, old_lj, cj);
                        const uint32_t nck = pick_adj(k, old_lk, ck);

                        double best_de3 = -static_cast<double>(cfg.min_gain_tol);
                        uint8_t bli = old_li, blj = old_lj, blk = old_lk;

                        for (uint32_t a = 0u; a < nci; ++a) {
                            const double di  = static_cast<double>(scaled_lvls[ci[a]] - q[i]);
                            const double dei = 0.5 * static_cast<double>(hgraph.diag[i]) * di * di + di * static_cast<double>(g[i]);
                            for (uint32_t b = 0u; b < ncj; ++b) {
                                const double dj  = static_cast<double>(scaled_lvls[cj[b]] - q[j]);
                                const double dej = 0.5 * static_cast<double>(hgraph.diag[j]) * dj * dj + dj * static_cast<double>(g[j]);
                                const double deij = dei + dej + static_cast<double>(hij) * di * dj;
                                for (uint32_t c = 0u; c < nck; ++c) {
                                    const double dk  = static_cast<double>(scaled_lvls[ck[c]] - q[k]);
                                    const double dek = 0.5 * static_cast<double>(hgraph.diag[k]) * dk * dk + dk * static_cast<double>(g[k]);
                                    const double de3 = deij + dek
                                                     + static_cast<double>(hik) * di * dk
                                                     + static_cast<double>(hjk) * dj * dk;
                                    if (de3 < best_de3) {
                                        best_de3 = de3;
                                        bli = ci[a];
                                        blj = cj[b];
                                        blk = ck[c];
                                    }
                                }
                            }
                        }

                        if (bli != old_li) {
                            apply_flip(i, bli);
                            apply_flip(j, blj);
                            apply_flip(k, blk);
                            ++stats.hamming3_tunnels;
                        }
                    }
                }
            }
        }

        const double cur_e = qt_detail::compute_quad_energy(r.data(), g.data(), cols);
        if (cur_e < best_energy) {
            best_energy = cur_e;
            best_idx    = cur_idx;
        }
    }

    // Final strictly monotonic guarantee: commit best_idx (energy_after <= energy_before)
    for (uint32_t i = 0u; i < cols; ++i) {
        q_idx_inout[i] = best_idx[i];
    }
    stats.energy_after = best_energy;
    if (stats.energy_before > 1e-18 && stats.energy_after > 1e-18) {
        stats.snr_gain_db = 10.0 * std::log10(stats.energy_before / stats.energy_after);
    } else if (stats.energy_before > 1e-18 && stats.energy_after <= 1e-18) {
        stats.snr_gain_db = 100.0;
    } else {
        stats.snr_gain_db = 0.0;
    }
    return stats;
}


struct Block32QuantumTunnelStats {
    uint64_t rows_refined     = 0u;
    uint64_t blocks_processed = 0u;
    uint64_t hamming1_flips   = 0u;
    uint64_t hamming2_tunnels = 0u;
    double   energy_before    = 0.0;
    double   energy_after     = 0.0;
    double   snr_gain_db      = 0.0;
};

// Block-32 diagonal-Hessian WKB Quantum Tunneling Quantizer for arbitrary N
// (e.g. N = 5120, N = 2304, or non-multiples of 32; O(M * N * 32) instead of O(N^2)).
// Partitions each row into 32-column diagonal Hessian blocks H_b [32 x 32] computed
// from X_calib [T_calib x N], runs symmetric 2-bit (4-level) or 1.75-bit (3-level)
// Lloyd-Max initialization + Hamming-1 / 2-spin Hessian-coupled tunneling swaps per
// 32-column block, strictly guaranteeing energy_after <= energy_before.
inline Block32QuantumTunnelStats quantum_tunnel_quantize_block32_rows(
    float* W_inout,
    uint32_t M,
    uint32_t N,
    const float* X_calib,
    uint32_t T_calib,
    double target_bpw = 2.0,
    const QuantumTunnelConfig& cfg = {})
{
    Block32QuantumTunnelStats stats{};
    if (!W_inout || M == 0u || N == 0u || !X_calib || T_calib == 0u) {
        return stats;
    }

    static constexpr uint32_t kBlk = 32u;
    // Exact symmetric Gaussian Lloyd-Max centroids:
    //   - 1.75-bit (3-level symmetric ternary): {-1.2240089, 0.0, 1.2240089}
    //   - 2.00-bit (4-level canonical):         spectral::simd::kLloydMax2
    static constexpr float kLloydMax175[3] = {-1.2240089f, 0.0f, 1.2240089f};
    const bool use_175bit = (target_bpw < 1.85);
    const float* base_lvls = use_175bit ? kLloydMax175 : spectral::simd::kLloydMax2.data();
    const uint32_t n_levels = use_175bit ? 3u : 4u;

    const uint32_t num_blocks = (N + kBlk - 1u) / kBlk;
    const float inv_t = 1.0f / static_cast<float>(T_calib);

    // Precompute block-32 Hessians H_b = (1/T) X_b^T X_b + 1e-4*I ONCE across all M rows
    struct BlockHessian32 {
        uint32_t c0 = 0u;
        uint32_t B  = 0u;
        alignas(32) float H[kBlk * kBlk]{};
        alignas(32) float diag[kBlk]{};
        alignas(32) float half_diag[kBlk]{};
        alignas(32) float inv_diag[kBlk]{};
    };

    std::vector<BlockHessian32> blocks(num_blocks);

    auto build_hessian_range = [&](size_t b0, size_t b1, size_t) noexcept {
        alignas(32) float xb[kBlk];
        for (size_t b = b0; b < b1; ++b) {
            auto& blk = blocks[b];
            blk.c0 = static_cast<uint32_t>(b) * kBlk;
            blk.B  = std::min<uint32_t>(kBlk, N - blk.c0);
            const uint32_t B = blk.B;

            for (uint32_t idx = 0u; idx < kBlk * kBlk; ++idx) blk.H[idx] = 0.0f;

            for (uint32_t t = 0u; t < T_calib; ++t) {
                const float* xt = X_calib + static_cast<size_t>(t) * N + blk.c0;
                for (uint32_t i = 0u; i < B; ++i) xb[i] = xt[i];
                for (uint32_t i = B; i < kBlk; ++i) xb[i] = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
                const __m256 x0 = _mm256_load_ps(xb +  0u);
                const __m256 x1 = _mm256_load_ps(xb +  8u);
                const __m256 x2 = _mm256_load_ps(xb + 16u);
                const __m256 x3 = _mm256_load_ps(xb + 24u);
                for (uint32_t i = 0u; i < B; ++i) {
                    const __m256 vxi = _mm256_set1_ps(xb[i] * inv_t);
                    float* hi = blk.H + (static_cast<size_t>(i) << 5);
                    _mm256_store_ps(hi +  0u, _mm256_fmadd_ps(vxi, x0, _mm256_load_ps(hi +  0u)));
                    _mm256_store_ps(hi +  8u, _mm256_fmadd_ps(vxi, x1, _mm256_load_ps(hi +  8u)));
                    _mm256_store_ps(hi + 16u, _mm256_fmadd_ps(vxi, x2, _mm256_load_ps(hi + 16u)));
                    _mm256_store_ps(hi + 24u, _mm256_fmadd_ps(vxi, x3, _mm256_load_ps(hi + 24u)));
                }
#else
                for (uint32_t i = 0u; i < B; ++i) {
                    const float xi = xb[i] * inv_t;
                    float* hi = blk.H + (static_cast<size_t>(i) << 5);
                    for (uint32_t j = 0u; j < B; ++j) {
                        hi[j] += xi * xb[j];
                    }
                }
#endif
            }

            for (uint32_t i = 0u; i < B; ++i) {
                const float hii = blk.H[(static_cast<size_t>(i) << 5) + i] + 1e-4f;
                blk.H[(static_cast<size_t>(i) << 5) + i] = hii;
                blk.diag[i]      = hii;
                blk.half_diag[i] = 0.5f * hii;
                blk.inv_diag[i]  = (hii > 1e-18f) ? (1.0f / hii) : 0.0f;
            }
            for (uint32_t i = B; i < kBlk; ++i) {
                blk.diag[i]      = 0.0f;
                blk.half_diag[i] = 0.0f;
                blk.inv_diag[i]  = 0.0f;
            }
        }
    };

    auto& pool = spectral::CCXThreadPool::global();
    if (num_blocks >= 16u && pool.num_threads() > 1u) {
        pool.parallel_for(num_blocks, build_hessian_range);
    } else {
        build_hessian_range(0u, num_blocks, 0u);
    }

    const uint32_t total_sweeps = std::max<uint32_t>(2u, cfg.max_sweeps);
    const float    min_tol_cfg  = cfg.min_gain_tol;
    std::mutex     stats_mtx;

    auto process_rows = [&](size_t r0, size_t r1, size_t) noexcept {
        // Zero per-row heap allocations: all scratch buffers are 32-byte aligned on stack
        alignas(32) float w_vec[kBlk];
        alignas(32) float q_vec[kBlk];
        alignas(32) float r_vec[kBlk];
        alignas(32) float g_vec[kBlk];
        alignas(32) float best_q[kBlk];
        alignas(32) float dj_up[kBlk];
        alignas(32) float c_up[kBlk];
        alignas(32) float dj_dn[kBlk];
        alignas(32) float c_dn[kBlk];
        uint8_t cur_idx[kBlk];
        uint8_t init_idx[kBlk];
        float   scaled_lvls[4];
        alignas(32) float hw_vec[kBlk]{};
        float   step_up[4];
        float   step_up_sq[4];
        float   step_dn[4];
        float   step_dn_sq[4];

        static constexpr float kBigE = 1e30f;

        uint64_t loc_rows_refined = 0u;
        uint64_t loc_blocks       = 0u;
        uint64_t loc_h1           = 0u;
        uint64_t loc_h2           = 0u;
        double   loc_e_before     = 0.0;
        double   loc_e_after      = 0.0;

        for (size_t row = r0; row < r1; ++row) {
            float* w_row = W_inout + row * N;
            double row_e_before = 0.0;
            double row_e_after  = 0.0;

            for (uint32_t b = 0u; b < num_blocks; ++b) {
                const auto& blk = blocks[b];
                const uint32_t B = blk.B;
                float* wb = w_row + blk.c0;

                // 1. Block RMS scale & padded local w_vec copy
                double sum_sq = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
                if (B == kBlk) {
                    const __m256 w0 = _mm256_loadu_ps(wb +  0u);
                    const __m256 w1 = _mm256_loadu_ps(wb +  8u);
                    const __m256 w2 = _mm256_loadu_ps(wb + 16u);
                    const __m256 w3 = _mm256_loadu_ps(wb + 24u);
                    _mm256_store_ps(w_vec +  0u, w0);
                    _mm256_store_ps(w_vec +  8u, w1);
                    _mm256_store_ps(w_vec + 16u, w2);
                    _mm256_store_ps(w_vec + 24u, w3);
                    __m256 s = _mm256_mul_ps(w0, w0);
                    s = _mm256_fmadd_ps(w1, w1, s);
                    s = _mm256_fmadd_ps(w2, w2, s);
                    s = _mm256_fmadd_ps(w3, w3, s);
                    sum_sq = static_cast<double>(spectral::simd::hsum256_ps(s));
                } else
#endif
                {
                    for (uint32_t i = 0u; i < B; ++i) {
                        const float wi = wb[i];
                        w_vec[i] = wi;
                        sum_sq += static_cast<double>(wi) * static_cast<double>(wi);
                    }
                    for (uint32_t i = B; i < kBlk; ++i) w_vec[i] = 0.0f;
                }

                const float bsc = static_cast<float>(std::sqrt(std::max(1e-12, sum_sq / static_cast<double>(B))));
                float init_scaled_lvls[4];
                for (uint32_t l = 0u; l < n_levels; ++l) {
                    scaled_lvls[l]      = bsc * base_lvls[l];
                    init_scaled_lvls[l] = scaled_lvls[l];
                }
                float mp0 = 0.5f * (scaled_lvls[0] + scaled_lvls[1]);
                float mp1 = 0.5f * (scaled_lvls[1] + scaled_lvls[2]);
                float mp2 = (n_levels == 4u) ? (0.5f * (scaled_lvls[2] + scaled_lvls[3])) : kBigE;

                auto rebuild_step_luts = [&]() noexcept {
                    for (uint32_t l = 0u; l < n_levels; ++l) {
                        if (l + 1u < n_levels) {
                            const float d = scaled_lvls[l + 1u] - scaled_lvls[l];
                            step_up[l]    = d;
                            step_up_sq[l] = d * d;
                        } else {
                            step_up[l]    = 0.0f;
                            step_up_sq[l] = kBigE;
                        }
                        if (l > 0u) {
                            const float d = scaled_lvls[l - 1u] - scaled_lvls[l];
                            step_dn[l]    = d;
                            step_dn_sq[l] = d * d;
                        } else {
                            step_dn[l]    = 0.0f;
                            step_dn_sq[l] = kBigE;
                        }
                    }
                };
                rebuild_step_luts();
                float cum_scale = 1.0f;

                // 2. Branchless sorted Lloyd-Max initialization
                for (uint32_t i = 0u; i < B; ++i) {
                    const float wi = w_vec[i];
                    const uint8_t l = static_cast<uint8_t>((wi > mp0) + (wi > mp1) + (wi > mp2));
                    cur_idx[i]  = l;
                    init_idx[i] = l;
                    q_vec[i]    = scaled_lvls[l];
                    r_vec[i]    = q_vec[i] - wi;
                    const float hd = blk.half_diag[i];
                    dj_up[i] = step_up[l];
                    c_up[i]  = (step_up[l] != 0.0f) ? (hd * step_up_sq[l]) : kBigE;
                    dj_dn[i] = step_dn[l];
                    c_dn[i]  = (step_dn[l] != 0.0f) ? (hd * step_dn_sq[l]) : kBigE;
                }
                for (uint32_t i = B; i < kBlk; ++i) {
                    cur_idx[i]  = 0u;
                    init_idx[i] = 0u;
                    q_vec[i]    = 0.0f;
                    r_vec[i]    = 0.0f;
                    dj_up[i]    = 0.0f;
                    c_up[i]     = kBigE;
                    dj_dn[i]    = 0.0f;
                    c_dn[i]     = kBigE;
                }

                auto update_cand = [&](uint32_t u) noexcept {
                    const uint8_t l = cur_idx[u];
                    const float hd  = blk.half_diag[u];
                    dj_up[u] = step_up[l];
                    c_up[u]  = (step_up[l] != 0.0f) ? (hd * step_up_sq[l]) : kBigE;
                    dj_dn[u] = step_dn[l];
                    c_dn[u]  = (step_dn[l] != 0.0f) ? (hd * step_dn_sq[l]) : kBigE;
                };

#if defined(__AVX2__) && defined(__FMA__)
                // Helper: 8-accumulator 2x-unrolled AVX2 matvec y = H * x (saturates 2 FMA/cycle)
                auto matvec_h_avx2 = [&](const float* __restrict x,
                                         __m256& y0, __m256& y1, __m256& y2, __m256& y3) noexcept {
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
                    __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
                    uint32_t j = 0u;
                    for (; j + 1u < B; j += 2u) {
                        const __m256 vx0 = _mm256_set1_ps(x[j]);
                        const __m256 vx1 = _mm256_set1_ps(x[j + 1u]);
                        const float* hj0 = blk.H + (static_cast<size_t>(j) << 5);
                        const float* hj1 = hj0 + kBlk;
                        a0 = _mm256_fmadd_ps(vx0, _mm256_load_ps(hj0 +  0u), a0);
                        a1 = _mm256_fmadd_ps(vx0, _mm256_load_ps(hj0 +  8u), a1);
                        a2 = _mm256_fmadd_ps(vx0, _mm256_load_ps(hj0 + 16u), a2);
                        a3 = _mm256_fmadd_ps(vx0, _mm256_load_ps(hj0 + 24u), a3);
                        b0 = _mm256_fmadd_ps(vx1, _mm256_load_ps(hj1 +  0u), b0);
                        b1 = _mm256_fmadd_ps(vx1, _mm256_load_ps(hj1 +  8u), b1);
                        b2 = _mm256_fmadd_ps(vx1, _mm256_load_ps(hj1 + 16u), b2);
                        b3 = _mm256_fmadd_ps(vx1, _mm256_load_ps(hj1 + 24u), b3);
                    }
                    if (j < B) {
                        const __m256 vx0 = _mm256_set1_ps(x[j]);
                        const float* hj0 = blk.H + (static_cast<size_t>(j) << 5);
                        a0 = _mm256_fmadd_ps(vx0, _mm256_load_ps(hj0 +  0u), a0);
                        a1 = _mm256_fmadd_ps(vx0, _mm256_load_ps(hj0 +  8u), a1);
                        a2 = _mm256_fmadd_ps(vx0, _mm256_load_ps(hj0 + 16u), a2);
                        a3 = _mm256_fmadd_ps(vx0, _mm256_load_ps(hj0 + 24u), a3);
                    }
                    y0 = _mm256_add_ps(a0, b0);
                    y1 = _mm256_add_ps(a1, b1);
                    y2 = _mm256_add_ps(a2, b2);
                    y3 = _mm256_add_ps(a3, b3);
                };

                // 3. Initial gradient g = H * r held in 4 AVX2 registers (g0..g3)
                __m256 g0, g1, g2, g3;
                matvec_h_avx2(r_vec, g0, g1, g2, g3);
                _mm256_store_ps(g_vec +  0u, g0);
                _mm256_store_ps(g_vec +  8u, g1);
                _mm256_store_ps(g_vec + 16u, g2);
                _mm256_store_ps(g_vec + 24u, g3);

                auto compute_energy_reg = [&]() noexcept -> double {
                    __m256 acc = _mm256_mul_ps(_mm256_load_ps(r_vec + 0u), g0);
                    acc = _mm256_fmadd_ps(_mm256_load_ps(r_vec +  8u), g1, acc);
                    acc = _mm256_fmadd_ps(_mm256_load_ps(r_vec + 16u), g2, acc);
                    acc = _mm256_fmadd_ps(_mm256_load_ps(r_vec + 24u), g3, acc);
                    return 0.5 * static_cast<double>(spectral::simd::hsum256_ps(acc));
                };

                const double e0 = compute_energy_reg();
                const float tol = std::max(min_tol_cfg, 1e-6f * static_cast<float>(std::max(0.0, e0)));
                const uint32_t valid_mask = (B == kBlk) ? 0xFFFFFFFFu : ((1u << B) - 1u);

                bool any_flip_ever = false;

                for (uint32_t sweep = 0u; sweep < total_sweeps; ++sweep) {
                    bool any_flip = false;

                    // (a) O(1) Hamming-1 coordinate descent (convex analytic minimizer q* = q_i - g_i / H_ii)
                    for (uint32_t i = 0u; i < B; ++i) {
                        const float qi = q_vec[i];
                        const float gi = g_vec[i];
                        const float q_star = qi - gi * blk.inv_diag[i];
                        const uint8_t best_l = static_cast<uint8_t>(
                            (q_star > mp0) + (q_star > mp1) + (q_star > mp2));
                        if (best_l != cur_idx[i]) {
                            const float du = scaled_lvls[best_l] - qi;
                            const float de = du * (gi + blk.half_diag[i] * du);
                            if (de < -tol) {
                                cur_idx[i] = best_l;
                                q_vec[i]   = scaled_lvls[best_l];
                                r_vec[i]  += du;
                                const __m256 vdu = _mm256_set1_ps(du);
                                const float* hi  = blk.H + (static_cast<size_t>(i) << 5);
                                g0 = _mm256_fmadd_ps(vdu, _mm256_load_ps(hi +  0u), g0);
                                g1 = _mm256_fmadd_ps(vdu, _mm256_load_ps(hi +  8u), g1);
                                g2 = _mm256_fmadd_ps(vdu, _mm256_load_ps(hi + 16u), g2);
                                g3 = _mm256_fmadd_ps(vdu, _mm256_load_ps(hi + 24u), g3);
                                _mm256_store_ps(g_vec +  0u, g0);
                                _mm256_store_ps(g_vec +  8u, g1);
                                _mm256_store_ps(g_vec + 16u, g2);
                                _mm256_store_ps(g_vec + 24u, g3);
                                update_cand(i);
                                ++loc_h1;
                                any_flip = true;
                                any_flip_ever = true;
                            }
                        }
                    }

                    // (b) AVX2 full-block Hamming-2 tunneling over all (i, j) pairs with vthresh = -tol - dei
                    if (B >= 2u) {
                        __m256 vdj_u0 = _mm256_load_ps(dj_up +  0u);
                        __m256 vdj_u1 = _mm256_load_ps(dj_up +  8u);
                        __m256 vdj_u2 = _mm256_load_ps(dj_up + 16u);
                        __m256 vdj_u3 = _mm256_load_ps(dj_up + 24u);
                        __m256 vdj_d0 = _mm256_load_ps(dj_dn +  0u);
                        __m256 vdj_d1 = _mm256_load_ps(dj_dn +  8u);
                        __m256 vdj_d2 = _mm256_load_ps(dj_dn + 16u);
                        __m256 vdj_d3 = _mm256_load_ps(dj_dn + 24u);

                        __m256 vde_u0 = _mm256_fmadd_ps(vdj_u0, g0, _mm256_load_ps(c_up +  0u));
                        __m256 vde_u1 = _mm256_fmadd_ps(vdj_u1, g1, _mm256_load_ps(c_up +  8u));
                        __m256 vde_u2 = _mm256_fmadd_ps(vdj_u2, g2, _mm256_load_ps(c_up + 16u));
                        __m256 vde_u3 = _mm256_fmadd_ps(vdj_u3, g3, _mm256_load_ps(c_up + 24u));
                        __m256 vde_d0 = _mm256_fmadd_ps(vdj_d0, g0, _mm256_load_ps(c_dn +  0u));
                        __m256 vde_d1 = _mm256_fmadd_ps(vdj_d1, g1, _mm256_load_ps(c_dn +  8u));
                        __m256 vde_d2 = _mm256_fmadd_ps(vdj_d2, g2, _mm256_load_ps(c_dn + 16u));
                        __m256 vde_d3 = _mm256_fmadd_ps(vdj_d3, g3, _mm256_load_ps(c_dn + 24u));

                        for (uint32_t i = 0u; i < B; ++i) {
                            const float* hi = blk.H + (static_cast<size_t>(i) << 5);
                            const __m256 hi0 = _mm256_load_ps(hi +  0u);
                            const __m256 hi1 = _mm256_load_ps(hi +  8u);
                            const __m256 hi2 = _mm256_load_ps(hi + 16u);
                            const __m256 hi3 = _mm256_load_ps(hi + 24u);
                            const uint32_t not_i_mask = valid_mask & ~(1u << i);

                            for (int dir_i = 1; dir_i >= -1; dir_i -= 2) {
                                const float di = (dir_i > 0) ? dj_up[i] : dj_dn[i];
                                if (di == 0.0f) continue;
                                const float ci  = (dir_i > 0) ? c_up[i] : c_dn[i];
                                const float dei = di * g_vec[i] + ci;
                                const __m256 vdi     = _mm256_set1_ps(di);
                                const __m256 vthresh = _mm256_set1_ps(-tol - dei);

                                const __m256 vh0 = _mm256_mul_ps(vdi, hi0);
                                const __m256 vh1 = _mm256_mul_ps(vdi, hi1);
                                const __m256 vh2 = _mm256_mul_ps(vdi, hi2);
                                const __m256 vh3 = _mm256_mul_ps(vdi, hi3);

                                const __m256 m0 = _mm256_min_ps(
                                    _mm256_fmadd_ps(vh0, vdj_u0, vde_u0),
                                    _mm256_fmadd_ps(vh0, vdj_d0, vde_d0));
                                const __m256 m1 = _mm256_min_ps(
                                    _mm256_fmadd_ps(vh1, vdj_u1, vde_u1),
                                    _mm256_fmadd_ps(vh1, vdj_d1, vde_d1));
                                const __m256 m2 = _mm256_min_ps(
                                    _mm256_fmadd_ps(vh2, vdj_u2, vde_u2),
                                    _mm256_fmadd_ps(vh2, vdj_d2, vde_d2));
                                const __m256 m3 = _mm256_min_ps(
                                    _mm256_fmadd_ps(vh3, vdj_u3, vde_u3),
                                    _mm256_fmadd_ps(vh3, vdj_d3, vde_d3));

                                uint32_t mask = (
                                      static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(m0, vthresh, _CMP_LT_OQ)))
                                    | (static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(m1, vthresh, _CMP_LT_OQ))) << 8u)
                                    | (static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(m2, vthresh, _CMP_LT_OQ))) << 16u)
                                    | (static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(m3, vthresh, _CMP_LT_OQ))) << 24u)
                                ) & not_i_mask;

                                if (mask != 0u) {
                                    uint32_t best_j = i;
                                    int best_dir_j = 0;
                                    float best_de2 = -tol;
                                    while (mask != 0u) {
                                        const uint32_t j = static_cast<uint32_t>(std::countr_zero(mask));
                                        mask &= (mask - 1u);
                                        const float hij_di = hi[j] * di;
                                        if (dj_up[j] != 0.0f) {
                                            const float de_u = dei + (dj_up[j] * g_vec[j] + c_up[j]) + hij_di * dj_up[j];
                                            if (de_u < best_de2) {
                                                best_de2   = de_u;
                                                best_j     = j;
                                                best_dir_j = 1;
                                            }
                                        }
                                        if (dj_dn[j] != 0.0f) {
                                            const float de_d = dei + (dj_dn[j] * g_vec[j] + c_dn[j]) + hij_di * dj_dn[j];
                                            if (de_d < best_de2) {
                                                best_de2   = de_d;
                                                best_j     = j;
                                                best_dir_j = -1;
                                            }
                                        }
                                    }

                                    if (best_dir_j != 0) {
                                        const uint8_t new_li = static_cast<uint8_t>(static_cast<int>(cur_idx[i]) + dir_i);
                                        const uint8_t new_lj = static_cast<uint8_t>(static_cast<int>(cur_idx[best_j]) + best_dir_j);
                                        const float dj = scaled_lvls[new_lj] - q_vec[best_j];

                                        cur_idx[i]      = new_li;
                                        q_vec[i]        = scaled_lvls[new_li];
                                        r_vec[i]       += di;
                                        cur_idx[best_j] = new_lj;
                                        q_vec[best_j]   = scaled_lvls[new_lj];
                                        r_vec[best_j]  += dj;

                                        const __m256 vdj = _mm256_set1_ps(dj);
                                        const float* hj  = blk.H + (static_cast<size_t>(best_j) << 5);
                                        g0 = _mm256_fmadd_ps(vdi, hi0, g0);
                                        g1 = _mm256_fmadd_ps(vdi, hi1, g1);
                                        g2 = _mm256_fmadd_ps(vdi, hi2, g2);
                                        g3 = _mm256_fmadd_ps(vdi, hi3, g3);
                                        g0 = _mm256_fmadd_ps(vdj, _mm256_load_ps(hj +  0u), g0);
                                        g1 = _mm256_fmadd_ps(vdj, _mm256_load_ps(hj +  8u), g1);
                                        g2 = _mm256_fmadd_ps(vdj, _mm256_load_ps(hj + 16u), g2);
                                        g3 = _mm256_fmadd_ps(vdj, _mm256_load_ps(hj + 24u), g3);
                                        _mm256_store_ps(g_vec +  0u, g0);
                                        _mm256_store_ps(g_vec +  8u, g1);
                                        _mm256_store_ps(g_vec + 16u, g2);
                                        _mm256_store_ps(g_vec + 24u, g3);

                                        update_cand(i);
                                        update_cand(best_j);
                                        vdj_u0 = _mm256_load_ps(dj_up +  0u);
                                        vdj_u1 = _mm256_load_ps(dj_up +  8u);
                                        vdj_u2 = _mm256_load_ps(dj_up + 16u);
                                        vdj_u3 = _mm256_load_ps(dj_up + 24u);
                                        vdj_d0 = _mm256_load_ps(dj_dn +  0u);
                                        vdj_d1 = _mm256_load_ps(dj_dn +  8u);
                                        vdj_d2 = _mm256_load_ps(dj_dn + 16u);
                                        vdj_d3 = _mm256_load_ps(dj_dn + 24u);
                                        vde_u0 = _mm256_fmadd_ps(vdj_u0, g0, _mm256_load_ps(c_up +  0u));
                                        vde_u1 = _mm256_fmadd_ps(vdj_u1, g1, _mm256_load_ps(c_up +  8u));
                                        vde_u2 = _mm256_fmadd_ps(vdj_u2, g2, _mm256_load_ps(c_up + 16u));
                                        vde_u3 = _mm256_fmadd_ps(vdj_u3, g3, _mm256_load_ps(c_up + 24u));
                                        vde_d0 = _mm256_fmadd_ps(vdj_d0, g0, _mm256_load_ps(c_dn +  0u));
                                        vde_d1 = _mm256_fmadd_ps(vdj_d1, g1, _mm256_load_ps(c_dn +  8u));
                                        vde_d2 = _mm256_fmadd_ps(vdj_d2, g2, _mm256_load_ps(c_dn + 16u));
                                        vde_d3 = _mm256_fmadd_ps(vdj_d3, g3, _mm256_load_ps(c_dn + 24u));

                                        ++loc_h2;
                                        any_flip = true;
                                        any_flip_ever = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    // Mid-sweep Hessian-optimal continuous scale adjustment after sweep 0
                    // so subsequent sweeps search discrete assignments at the Hessian-optimal scale.
                    // Also caches hw = H*w = H*q - g once so Step 4 avoids a redundant matvec.
                    if (sweep == 0u) {
                        __m256 mhq0, mhq1, mhq2, mhq3;
                        matvec_h_avx2(q_vec, mhq0, mhq1, mhq2, mhq3);
                        const __m256 mhw0 = _mm256_sub_ps(mhq0, g0);
                        const __m256 mhw1 = _mm256_sub_ps(mhq1, g1);
                        const __m256 mhw2 = _mm256_sub_ps(mhq2, g2);
                        const __m256 mhw3 = _mm256_sub_ps(mhq3, g3);
                        _mm256_store_ps(hw_vec +  0u, mhw0);
                        _mm256_store_ps(hw_vec +  8u, mhw1);
                        _mm256_store_ps(hw_vec + 16u, mhw2);
                        _mm256_store_ps(hw_vec + 24u, mhw3);

                        const __m256 mq0 = _mm256_load_ps(q_vec +  0u);
                        const __m256 mq1 = _mm256_load_ps(q_vec +  8u);
                        const __m256 mq2 = _mm256_load_ps(q_vec + 16u);
                        const __m256 mq3 = _mm256_load_ps(q_vec + 24u);

                        __m256 mvnum = _mm256_mul_ps(mq0, mhw0);
                        mvnum = _mm256_fmadd_ps(mq1, mhw1, mvnum);
                        mvnum = _mm256_fmadd_ps(mq2, mhw2, mvnum);
                        mvnum = _mm256_fmadd_ps(mq3, mhw3, mvnum);

                        __m256 mvden = _mm256_mul_ps(mq0, mhq0);
                        mvden = _mm256_fmadd_ps(mq1, mhq1, mvden);
                        mvden = _mm256_fmadd_ps(mq2, mhq2, mvden);
                        mvden = _mm256_fmadd_ps(mq3, mhq3, mvden);

                        const double mwHq = static_cast<double>(spectral::simd::hsum256_ps(mvnum));
                        const double mqHq = static_cast<double>(spectral::simd::hsum256_ps(mvden));
                        if (mqHq > 1e-12) {
                            const float s_mid = std::clamp(static_cast<float>(mwHq / mqHq), 0.5f, 2.0f);
                            if (std::abs(s_mid - 1.0f) > 5e-3f) {
                                const double e_cur = compute_energy_reg();
                                const __m256 vs   = _mm256_set1_ps(s_mid);
                                const __m256 qs0  = _mm256_mul_ps(vs, mq0);
                                const __m256 qs1  = _mm256_mul_ps(vs, mq1);
                                const __m256 qs2  = _mm256_mul_ps(vs, mq2);
                                const __m256 qs3  = _mm256_mul_ps(vs, mq3);
                                const __m256 rs0  = _mm256_sub_ps(qs0, _mm256_load_ps(w_vec +  0u));
                                const __m256 rs1  = _mm256_sub_ps(qs1, _mm256_load_ps(w_vec +  8u));
                                const __m256 rs2  = _mm256_sub_ps(qs2, _mm256_load_ps(w_vec + 16u));
                                const __m256 rs3  = _mm256_sub_ps(qs3, _mm256_load_ps(w_vec + 24u));
                                const __m256 gs0  = _mm256_fmsub_ps(vs, mhq0, mhw0);
                                const __m256 gs1  = _mm256_fmsub_ps(vs, mhq1, mhw1);
                                const __m256 gs2  = _mm256_fmsub_ps(vs, mhq2, mhw2);
                                const __m256 gs3  = _mm256_fmsub_ps(vs, mhq3, mhw3);
                                __m256 eacc = _mm256_mul_ps(rs0, gs0);
                                eacc = _mm256_fmadd_ps(rs1, gs1, eacc);
                                eacc = _mm256_fmadd_ps(rs2, gs2, eacc);
                                eacc = _mm256_fmadd_ps(rs3, gs3, eacc);
                                const double e_mid = 0.5 * static_cast<double>(spectral::simd::hsum256_ps(eacc));
                                if (e_mid < e_cur) {
                                    cum_scale *= s_mid;
                                    _mm256_store_ps(q_vec +  0u, qs0);
                                    _mm256_store_ps(q_vec +  8u, qs1);
                                    _mm256_store_ps(q_vec + 16u, qs2);
                                    _mm256_store_ps(q_vec + 24u, qs3);
                                    _mm256_store_ps(r_vec +  0u, rs0);
                                    _mm256_store_ps(r_vec +  8u, rs1);
                                    _mm256_store_ps(r_vec + 16u, rs2);
                                    _mm256_store_ps(r_vec + 24u, rs3);
                                    g0 = gs0; g1 = gs1; g2 = gs2; g3 = gs3;
                                    _mm256_store_ps(g_vec +  0u, g0);
                                    _mm256_store_ps(g_vec +  8u, g1);
                                    _mm256_store_ps(g_vec + 16u, g2);
                                    _mm256_store_ps(g_vec + 24u, g3);
                                    for (uint32_t l = 0u; l < n_levels; ++l) scaled_lvls[l] *= s_mid;
                                    mp0 = 0.5f * (scaled_lvls[0] + scaled_lvls[1]);
                                    mp1 = 0.5f * (scaled_lvls[1] + scaled_lvls[2]);
                                    mp2 = (n_levels == 4u) ? (0.5f * (scaled_lvls[2] + scaled_lvls[3])) : kBigE;
                                    rebuild_step_luts();
                                    for (uint32_t i = 0u; i < B; ++i) update_cand(i);
                                    any_flip = true;
                                    any_flip_ever = true;
                                }
                            }
                        }
                    }

                    if (!any_flip) break;
                }

                // 4. Reuse cached hw = H*w from sweep 0 -> hq = g + hw (eliminates redundant matvec)
                const __m256 hw0 = _mm256_load_ps(hw_vec +  0u);
                const __m256 hw1 = _mm256_load_ps(hw_vec +  8u);
                const __m256 hw2 = _mm256_load_ps(hw_vec + 16u);
                const __m256 hw3 = _mm256_load_ps(hw_vec + 24u);
                __m256 hq0 = _mm256_add_ps(g0, hw0);
                __m256 hq1 = _mm256_add_ps(g1, hw1);
                __m256 hq2 = _mm256_add_ps(g2, hw2);
                __m256 hq3 = _mm256_add_ps(g3, hw3);

                double best_e = e0;
                if (any_flip_ever) {
                    const double e_sweeps = compute_energy_reg();
                    if (e_sweeps < e0) {
                        best_e = e_sweeps;
                        _mm256_store_ps(best_q +  0u, _mm256_load_ps(q_vec +  0u));
                        _mm256_store_ps(best_q +  8u, _mm256_load_ps(q_vec +  8u));
                        _mm256_store_ps(best_q + 16u, _mm256_load_ps(q_vec + 16u));
                        _mm256_store_ps(best_q + 24u, _mm256_load_ps(q_vec + 24u));
                    } else {
                        cum_scale = 1.0f;
                        for (uint32_t l = 0u; l < n_levels; ++l) scaled_lvls[l] = init_scaled_lvls[l];
                        for (uint32_t i = 0u; i < B; ++i) {
                            cur_idx[i] = init_idx[i];
                            q_vec[i]   = init_scaled_lvls[init_idx[i]];
                            best_q[i]  = q_vec[i];
                            r_vec[i]   = q_vec[i] - w_vec[i];
                        }
                        hq0 = _mm256_setzero_ps();
                        hq1 = _mm256_setzero_ps();
                        hq2 = _mm256_setzero_ps();
                        hq3 = _mm256_setzero_ps();
                        for (uint32_t j = 0u; j < B; ++j) {
                            const float* hj = blk.H + (static_cast<size_t>(j) << 5);
                            const __m256 vq = _mm256_set1_ps(q_vec[j]);
                            hq0 = _mm256_fmadd_ps(vq, _mm256_load_ps(hj +  0u), hq0);
                            hq1 = _mm256_fmadd_ps(vq, _mm256_load_ps(hj +  8u), hq1);
                            hq2 = _mm256_fmadd_ps(vq, _mm256_load_ps(hj + 16u), hq2);
                            hq3 = _mm256_fmadd_ps(vq, _mm256_load_ps(hj + 24u), hq3);
                        }
                        g0 = _mm256_sub_ps(hq0, hw0);
                        g1 = _mm256_sub_ps(hq1, hw1);
                        g2 = _mm256_sub_ps(hq2, hw2);
                        g3 = _mm256_sub_ps(hq3, hw3);
                    }
                } else {
                    _mm256_store_ps(best_q +  0u, _mm256_load_ps(q_vec +  0u));
                    _mm256_store_ps(best_q +  8u, _mm256_load_ps(q_vec +  8u));
                    _mm256_store_ps(best_q + 16u, _mm256_load_ps(q_vec + 16u));
                    _mm256_store_ps(best_q + 24u, _mm256_load_ps(q_vec + 24u));
                }

                // Exact Hessian-optimal continuous block scale: s_b* = (q^T H w) / (q^T H q)
                {
                    const __m256 q0 = _mm256_load_ps(q_vec +  0u);
                    const __m256 q1 = _mm256_load_ps(q_vec +  8u);
                    const __m256 q2 = _mm256_load_ps(q_vec + 16u);
                    const __m256 q3 = _mm256_load_ps(q_vec + 24u);

                    __m256 vnum = _mm256_mul_ps(q0, hw0);
                    vnum = _mm256_fmadd_ps(q1, hw1, vnum);
                    vnum = _mm256_fmadd_ps(q2, hw2, vnum);
                    vnum = _mm256_fmadd_ps(q3, hw3, vnum);

                    __m256 vden = _mm256_mul_ps(q0, hq0);
                    vden = _mm256_fmadd_ps(q1, hq1, vden);
                    vden = _mm256_fmadd_ps(q2, hq2, vden);
                    vden = _mm256_fmadd_ps(q3, hq3, vden);

                    const double wHq = static_cast<double>(spectral::simd::hsum256_ps(vnum));
                    const double qHq = static_cast<double>(spectral::simd::hsum256_ps(vden));

                    if (qHq > 1e-12) {
                        const float s_opt = std::clamp(static_cast<float>(wHq / qHq), 0.5f / cum_scale, 2.0f / cum_scale);
                        const __m256 vs  = _mm256_set1_ps(s_opt);
                        const __m256 qs0 = _mm256_mul_ps(vs, q0);
                        const __m256 qs1 = _mm256_mul_ps(vs, q1);
                        const __m256 qs2 = _mm256_mul_ps(vs, q2);
                        const __m256 qs3 = _mm256_mul_ps(vs, q3);

                        const __m256 rs0 = _mm256_sub_ps(qs0, _mm256_load_ps(w_vec +  0u));
                        const __m256 rs1 = _mm256_sub_ps(qs1, _mm256_load_ps(w_vec +  8u));
                        const __m256 rs2 = _mm256_sub_ps(qs2, _mm256_load_ps(w_vec + 16u));
                        const __m256 rs3 = _mm256_sub_ps(qs3, _mm256_load_ps(w_vec + 24u));

                        const __m256 hqs0 = _mm256_mul_ps(vs, hq0);
                        const __m256 hqs1 = _mm256_mul_ps(vs, hq1);
                        const __m256 hqs2 = _mm256_mul_ps(vs, hq2);
                        const __m256 hqs3 = _mm256_mul_ps(vs, hq3);

                        const __m256 gs0 = _mm256_sub_ps(hqs0, hw0);
                        const __m256 gs1 = _mm256_sub_ps(hqs1, hw1);
                        const __m256 gs2 = _mm256_sub_ps(hqs2, hw2);
                        const __m256 gs3 = _mm256_sub_ps(hqs3, hw3);

                        __m256 eacc = _mm256_mul_ps(rs0, gs0);
                        eacc = _mm256_fmadd_ps(rs1, gs1, eacc);
                        eacc = _mm256_fmadd_ps(rs2, gs2, eacc);
                        eacc = _mm256_fmadd_ps(rs3, gs3, eacc);
                        const double e_scaled = 0.5 * static_cast<double>(spectral::simd::hsum256_ps(eacc));

                        if (e_scaled < best_e) {
                            best_e = e_scaled;
                            _mm256_store_ps(best_q +  0u, qs0);
                            _mm256_store_ps(best_q +  8u, qs1);
                            _mm256_store_ps(best_q + 16u, qs2);
                            _mm256_store_ps(best_q + 24u, qs3);
                            _mm256_store_ps(q_vec  +  0u, qs0);
                            _mm256_store_ps(q_vec  +  8u, qs1);
                            _mm256_store_ps(q_vec  + 16u, qs2);
                            _mm256_store_ps(q_vec  + 24u, qs3);
                            _mm256_store_ps(r_vec  +  0u, rs0);
                            _mm256_store_ps(r_vec  +  8u, rs1);
                            _mm256_store_ps(r_vec  + 16u, rs2);
                            _mm256_store_ps(r_vec  + 24u, rs3);
                            hq0 = hqs0; hq1 = hqs1; hq2 = hqs2; hq3 = hqs3;
                            g0  = gs0;  g1  = gs1;  g2  = gs2;  g3  = gs3;
                            _mm256_store_ps(g_vec +  0u, g0);
                            _mm256_store_ps(g_vec +  8u, g1);
                            _mm256_store_ps(g_vec + 16u, g2);
                            _mm256_store_ps(g_vec + 24u, g3);

                            // Post-scale quick Hamming-1 coordinate-descent pass (maintains hq & g incrementally)
                            for (uint32_t l = 0u; l < n_levels; ++l) scaled_lvls[l] *= s_opt;
                            const float smp0 = 0.5f * (scaled_lvls[0] + scaled_lvls[1]);
                            const float smp1 = 0.5f * (scaled_lvls[1] + scaled_lvls[2]);
                            const float smp2 = (n_levels == 4u) ? (0.5f * (scaled_lvls[2] + scaled_lvls[3])) : kBigE;

                            bool post_flip = false;
                            for (uint32_t ps = 0u; ps < 2u; ++ps) {
                                bool ps_flip = false;
                                for (uint32_t i = 0u; i < B; ++i) {
                                    const float qi = q_vec[i];
                                    const float gi = g_vec[i];
                                    const float q_star = qi - gi * blk.inv_diag[i];
                                    const uint8_t best_l = static_cast<uint8_t>(
                                        (q_star > smp0) + (q_star > smp1) + (q_star > smp2));
                                    if (best_l != cur_idx[i]) {
                                        const float du = scaled_lvls[best_l] - qi;
                                        const float de = du * (gi + blk.half_diag[i] * du);
                                        if (de < -tol) {
                                            cur_idx[i] = best_l;
                                            q_vec[i]   = scaled_lvls[best_l];
                                            r_vec[i]  += du;
                                            const __m256 vdu = _mm256_set1_ps(du);
                                            const float* hi  = blk.H + (static_cast<size_t>(i) << 5);
                                            const __m256 h0 = _mm256_load_ps(hi +  0u);
                                            const __m256 h1 = _mm256_load_ps(hi +  8u);
                                            const __m256 h2 = _mm256_load_ps(hi + 16u);
                                            const __m256 h3 = _mm256_load_ps(hi + 24u);
                                            hq0 = _mm256_fmadd_ps(vdu, h0, hq0);
                                            hq1 = _mm256_fmadd_ps(vdu, h1, hq1);
                                            hq2 = _mm256_fmadd_ps(vdu, h2, hq2);
                                            hq3 = _mm256_fmadd_ps(vdu, h3, hq3);
                                            g0  = _mm256_fmadd_ps(vdu, h0, g0);
                                            g1  = _mm256_fmadd_ps(vdu, h1, g1);
                                            g2  = _mm256_fmadd_ps(vdu, h2, g2);
                                            g3  = _mm256_fmadd_ps(vdu, h3, g3);
                                            _mm256_store_ps(g_vec +  0u, g0);
                                            _mm256_store_ps(g_vec +  8u, g1);
                                            _mm256_store_ps(g_vec + 16u, g2);
                                            _mm256_store_ps(g_vec + 24u, g3);
                                            ++loc_h1;
                                            ps_flip = true;
                                            post_flip = true;
                                        }
                                    }
                                }
                                if (!ps_flip) break;
                            }

                            if (post_flip) {
                                const double e_post = compute_energy_reg();
                                if (e_post < best_e) {
                                    best_e = e_post;
                                    _mm256_store_ps(best_q +  0u, _mm256_load_ps(q_vec +  0u));
                                    _mm256_store_ps(best_q +  8u, _mm256_load_ps(q_vec +  8u));
                                    _mm256_store_ps(best_q + 16u, _mm256_load_ps(q_vec + 16u));
                                    _mm256_store_ps(best_q + 24u, _mm256_load_ps(q_vec + 24u));
                                }

                                // Re-polish continuous scale after post-H1 flips (total relative scale in [0.5, 2.0])
                                const __m256 pq0 = _mm256_load_ps(q_vec +  0u);
                                const __m256 pq1 = _mm256_load_ps(q_vec +  8u);
                                const __m256 pq2 = _mm256_load_ps(q_vec + 16u);
                                const __m256 pq3 = _mm256_load_ps(q_vec + 24u);

                                __m256 vnum2 = _mm256_mul_ps(pq0, hw0);
                                vnum2 = _mm256_fmadd_ps(pq1, hw1, vnum2);
                                vnum2 = _mm256_fmadd_ps(pq2, hw2, vnum2);
                                vnum2 = _mm256_fmadd_ps(pq3, hw3, vnum2);

                                __m256 vden2 = _mm256_mul_ps(pq0, hq0);
                                vden2 = _mm256_fmadd_ps(pq1, hq1, vden2);
                                vden2 = _mm256_fmadd_ps(pq2, hq2, vden2);
                                vden2 = _mm256_fmadd_ps(pq3, hq3, vden2);

                                const double wHq2 = static_cast<double>(spectral::simd::hsum256_ps(vnum2));
                                const double qHq2 = static_cast<double>(spectral::simd::hsum256_ps(vden2));
                                if (qHq2 > 1e-12) {
                                    const float tot_s = cum_scale * s_opt;
                                    const float s2 = std::clamp(static_cast<float>(wHq2 / qHq2), 0.5f / tot_s, 2.0f / tot_s);
                                    const __m256 vs2  = _mm256_set1_ps(s2);
                                    const __m256 qs20 = _mm256_mul_ps(vs2, pq0);
                                    const __m256 qs21 = _mm256_mul_ps(vs2, pq1);
                                    const __m256 qs22 = _mm256_mul_ps(vs2, pq2);
                                    const __m256 qs23 = _mm256_mul_ps(vs2, pq3);

                                    const __m256 rs20 = _mm256_sub_ps(qs20, _mm256_load_ps(w_vec +  0u));
                                    const __m256 rs21 = _mm256_sub_ps(qs21, _mm256_load_ps(w_vec +  8u));
                                    const __m256 rs22 = _mm256_sub_ps(qs22, _mm256_load_ps(w_vec + 16u));
                                    const __m256 rs23 = _mm256_sub_ps(qs23, _mm256_load_ps(w_vec + 24u));

                                    const __m256 gs20 = _mm256_fmsub_ps(vs2, hq0, hw0);
                                    const __m256 gs21 = _mm256_fmsub_ps(vs2, hq1, hw1);
                                    const __m256 gs22 = _mm256_fmsub_ps(vs2, hq2, hw2);
                                    const __m256 gs23 = _mm256_fmsub_ps(vs2, hq3, hw3);

                                    __m256 eacc2 = _mm256_mul_ps(rs20, gs20);
                                    eacc2 = _mm256_fmadd_ps(rs21, gs21, eacc2);
                                    eacc2 = _mm256_fmadd_ps(rs22, gs22, eacc2);
                                    eacc2 = _mm256_fmadd_ps(rs23, gs23, eacc2);
                                    const double e_scaled2 = 0.5 * static_cast<double>(spectral::simd::hsum256_ps(eacc2));
                                    if (e_scaled2 < best_e) {
                                        best_e = e_scaled2;
                                        _mm256_store_ps(best_q +  0u, qs20);
                                        _mm256_store_ps(best_q +  8u, qs21);
                                        _mm256_store_ps(best_q + 16u, qs22);
                                        _mm256_store_ps(best_q + 24u, qs23);
                                    }
                                }
                            }
                        }
                    }
                }

                if (B == kBlk) {
                    _mm256_storeu_ps(wb +  0u, _mm256_load_ps(best_q +  0u));
                    _mm256_storeu_ps(wb +  8u, _mm256_load_ps(best_q +  8u));
                    _mm256_storeu_ps(wb + 16u, _mm256_load_ps(best_q + 16u));
                    _mm256_storeu_ps(wb + 24u, _mm256_load_ps(best_q + 24u));
                } else {
                    for (uint32_t i = 0u; i < B; ++i) wb[i] = best_q[i];
                }
#else
                // Scalar fallback when AVX2/FMA are unavailable
                alignas(32) float hq_vec[kBlk];
                for (uint32_t i = 0u; i < kBlk; ++i) g_vec[i] = 0.0f;
                for (uint32_t j = 0u; j < B; ++j) {
                    const float rj = r_vec[j];
                    const float* hj = blk.H + (static_cast<size_t>(j) << 5);
                    for (uint32_t i = 0u; i < B; ++i) g_vec[i] += rj * hj[i];
                }
                auto compute_energy_scalar = [&]() noexcept -> double {
                    double acc = 0.0;
                    for (uint32_t i = 0u; i < B; ++i) {
                        acc += static_cast<double>(r_vec[i]) * static_cast<double>(g_vec[i]);
                    }
                    return 0.5 * acc;
                };
                const double e0 = compute_energy_scalar();
                const float tol = std::max(min_tol_cfg, 1e-6f * static_cast<float>(std::max(0.0, e0)));
                bool any_flip_ever = false;

                for (uint32_t sweep = 0u; sweep < total_sweeps; ++sweep) {
                    bool any_flip = false;
                    for (uint32_t i = 0u; i < B; ++i) {
                        const float qi = q_vec[i];
                        const float gi = g_vec[i];
                        const float q_star = qi - gi * blk.inv_diag[i];
                        const uint8_t best_l = static_cast<uint8_t>(
                            (q_star > mp0) + (q_star > mp1) + (q_star > mp2));
                        if (best_l != cur_idx[i]) {
                            const float du = scaled_lvls[best_l] - qi;
                            const float de = du * (gi + blk.half_diag[i] * du);
                            if (de < -tol) {
                                cur_idx[i] = best_l;
                                q_vec[i]   = scaled_lvls[best_l];
                                r_vec[i]  += du;
                                const float* hi = blk.H + (static_cast<size_t>(i) << 5);
                                for (uint32_t k = 0u; k < B; ++k) g_vec[k] += du * hi[k];
                                update_cand(i);
                                ++loc_h1;
                                any_flip = true;
                                any_flip_ever = true;
                            }
                        }
                    }
                    for (uint32_t i = 0u; i + 1u < B; ++i) {
                        const float* hi = blk.H + (static_cast<size_t>(i) << 5);
                        for (int dir_i = 1; dir_i >= -1; dir_i -= 2) {
                            const float di = (dir_i > 0) ? dj_up[i] : dj_dn[i];
                            if (di == 0.0f) continue;
                            const float dei = di * g_vec[i] + ((dir_i > 0) ? c_up[i] : c_dn[i]);
                            uint32_t best_j = i;
                            int best_dir_j = 0;
                            float best_de2 = -tol;
                            for (uint32_t j = i + 1u; j < B; ++j) {
                                const float hij_di = hi[j] * di;
                                if (dj_up[j] != 0.0f) {
                                    const float de_u = dei + (dj_up[j] * g_vec[j] + c_up[j]) + hij_di * dj_up[j];
                                    if (de_u < best_de2) { best_de2 = de_u; best_j = j; best_dir_j = 1; }
                                }
                                if (dj_dn[j] != 0.0f) {
                                    const float de_d = dei + (dj_dn[j] * g_vec[j] + c_dn[j]) + hij_di * dj_dn[j];
                                    if (de_d < best_de2) { best_de2 = de_d; best_j = j; best_dir_j = -1; }
                                }
                            }
                            if (best_dir_j != 0) {
                                const uint8_t new_li = static_cast<uint8_t>(static_cast<int>(cur_idx[i]) + dir_i);
                                const uint8_t new_lj = static_cast<uint8_t>(static_cast<int>(cur_idx[best_j]) + best_dir_j);
                                const float dj = scaled_lvls[new_lj] - q_vec[best_j];
                                cur_idx[i] = new_li; q_vec[i] = scaled_lvls[new_li]; r_vec[i] += di;
                                cur_idx[best_j] = new_lj; q_vec[best_j] = scaled_lvls[new_lj]; r_vec[best_j] += dj;
                                const float* hj = blk.H + (static_cast<size_t>(best_j) << 5);
                                for (uint32_t k = 0u; k < B; ++k) g_vec[k] += di * hi[k] + dj * hj[k];
                                update_cand(i);
                                update_cand(best_j);
                                ++loc_h2;
                                any_flip = true;
                                any_flip_ever = true;
                                break;
                            }
                        }
                    }
                    if (!any_flip) break;
                }

                for (uint32_t i = 0u; i < B; ++i) { hq_vec[i] = 0.0f; hw_vec[i] = 0.0f; }
                for (uint32_t j = 0u; j < B; ++j) {
                    const float qj = q_vec[j];
                    const float wj = w_vec[j];
                    const float* hj = blk.H + (static_cast<size_t>(j) << 5);
                    for (uint32_t i = 0u; i < B; ++i) {
                        hq_vec[i] += qj * hj[i];
                        hw_vec[i] += wj * hj[i];
                    }
                }
                for (uint32_t i = 0u; i < B; ++i) g_vec[i] = hq_vec[i] - hw_vec[i];

                double best_e = e0;
                if (any_flip_ever) {
                    const double e_sweeps = compute_energy_scalar();
                    if (e_sweeps < e0) {
                        best_e = e_sweeps;
                        for (uint32_t i = 0u; i < B; ++i) best_q[i] = q_vec[i];
                    } else {
                        cum_scale = 1.0f;
                        for (uint32_t l = 0u; l < n_levels; ++l) scaled_lvls[l] = init_scaled_lvls[l];
                        for (uint32_t i = 0u; i < B; ++i) {
                            cur_idx[i] = init_idx[i];
                            q_vec[i]   = init_scaled_lvls[init_idx[i]];
                            best_q[i]  = q_vec[i];
                            r_vec[i]   = q_vec[i] - w_vec[i];
                            hq_vec[i]  = 0.0f;
                        }
                        for (uint32_t j = 0u; j < B; ++j) {
                            const float qj = q_vec[j];
                            const float* hj = blk.H + (static_cast<size_t>(j) << 5);
                            for (uint32_t i = 0u; i < B; ++i) hq_vec[i] += qj * hj[i];
                        }
                        for (uint32_t i = 0u; i < B; ++i) g_vec[i] = hq_vec[i] - hw_vec[i];
                    }
                } else {
                    for (uint32_t i = 0u; i < B; ++i) best_q[i] = q_vec[i];
                }

                double wHq = 0.0, qHq = 0.0;
                for (uint32_t i = 0u; i < B; ++i) {
                    wHq += static_cast<double>(q_vec[i]) * static_cast<double>(hw_vec[i]);
                    qHq += static_cast<double>(q_vec[i]) * static_cast<double>(hq_vec[i]);
                }
                if (qHq > 1e-12) {
                    const float s_opt = std::clamp(static_cast<float>(wHq / qHq), 0.5f / cum_scale, 2.0f / cum_scale);
                    double e_scaled = 0.0;
                    for (uint32_t i = 0u; i < B; ++i) {
                        const float rs = s_opt * q_vec[i] - w_vec[i];
                        const float gs = s_opt * hq_vec[i] - hw_vec[i];
                        e_scaled += static_cast<double>(rs) * static_cast<double>(gs);
                    }
                    e_scaled *= 0.5;
                    if (e_scaled < best_e) {
                        best_e = e_scaled;
                        for (uint32_t i = 0u; i < B; ++i) {
                            q_vec[i]  *= s_opt;
                            best_q[i]  = q_vec[i];
                            r_vec[i]   = q_vec[i] - w_vec[i];
                            g_vec[i]   = s_opt * hq_vec[i] - hw_vec[i];
                        }
                        for (uint32_t l = 0u; l < n_levels; ++l) scaled_lvls[l] *= s_opt;
                        const float smp0 = 0.5f * (scaled_lvls[0] + scaled_lvls[1]);
                        const float smp1 = 0.5f * (scaled_lvls[1] + scaled_lvls[2]);
                        const float smp2 = (n_levels == 4u) ? (0.5f * (scaled_lvls[2] + scaled_lvls[3])) : kBigE;

                        bool post_flip = false;
                        for (uint32_t i = 0u; i < B; ++i) {
                            const float qi = q_vec[i];
                            const float gi = g_vec[i];
                            const float q_star = qi - gi * blk.inv_diag[i];
                            const uint8_t best_l = static_cast<uint8_t>(
                                (q_star > smp0) + (q_star > smp1) + (q_star > smp2));
                            if (best_l != cur_idx[i]) {
                                const float du = scaled_lvls[best_l] - qi;
                                const float de = du * (gi + blk.half_diag[i] * du);
                                if (de < -tol) {
                                    cur_idx[i] = best_l;
                                    q_vec[i]   = scaled_lvls[best_l];
                                    r_vec[i]  += du;
                                    const float* hi = blk.H + (static_cast<size_t>(i) << 5);
                                    for (uint32_t k = 0u; k < B; ++k) g_vec[k] += du * hi[k];
                                    ++loc_h1;
                                    post_flip = true;
                                }
                            }
                        }
                        if (post_flip) {
                            for (uint32_t i = 0u; i < B; ++i) hq_vec[i] = 0.0f;
                            for (uint32_t j = 0u; j < B; ++j) {
                                const float qj = q_vec[j];
                                const float* hj = blk.H + (static_cast<size_t>(j) << 5);
                                for (uint32_t i = 0u; i < B; ++i) hq_vec[i] += qj * hj[i];
                            }
                            for (uint32_t i = 0u; i < B; ++i) g_vec[i] = hq_vec[i] - hw_vec[i];
                            const double e_post = compute_energy_scalar();
                            if (e_post < best_e) {
                                best_e = e_post;
                                for (uint32_t i = 0u; i < B; ++i) best_q[i] = q_vec[i];
                            }
                            double wHq2 = 0.0, qHq2 = 0.0;
                            for (uint32_t i = 0u; i < B; ++i) {
                                wHq2 += static_cast<double>(q_vec[i]) * static_cast<double>(hw_vec[i]);
                                qHq2 += static_cast<double>(q_vec[i]) * static_cast<double>(hq_vec[i]);
                            }
                            if (qHq2 > 1e-12) {
                                const float tot_s = cum_scale * s_opt;
                                const float s2 = std::clamp(static_cast<float>(wHq2 / qHq2), 0.5f / tot_s, 2.0f / tot_s);
                                double e_scaled2 = 0.0;
                                for (uint32_t i = 0u; i < B; ++i) {
                                    const float rs = s2 * q_vec[i] - w_vec[i];
                                    const float gs = s2 * hq_vec[i] - hw_vec[i];
                                    e_scaled2 += static_cast<double>(rs) * static_cast<double>(gs);
                                }
                                e_scaled2 *= 0.5;
                                if (e_scaled2 < best_e) {
                                    best_e = e_scaled2;
                                    for (uint32_t i = 0u; i < B; ++i) best_q[i] = s2 * q_vec[i];
                                }
                            }
                        }
                    }
                }
                for (uint32_t i = 0u; i < B; ++i) wb[i] = best_q[i];
#endif

                row_e_before += e0;
                row_e_after  += best_e;
                ++loc_blocks;
            }

            loc_e_before += row_e_before;
            loc_e_after  += row_e_after;
            if (row_e_after < row_e_before) {
                ++loc_rows_refined;
            }
        }

        std::lock_guard<std::mutex> lk(stats_mtx);
        stats.rows_refined     += loc_rows_refined;
        stats.blocks_processed += loc_blocks;
        stats.hamming1_flips   += loc_h1;
        stats.hamming2_tunnels += loc_h2;
        stats.energy_before    += loc_e_before;
        stats.energy_after     += loc_e_after;
    };

    if (M >= 4u && pool.num_threads() > 1u) {
        pool.parallel_for(M, process_rows);
    } else {
        process_rows(0u, M, 0u);
    }

    if (stats.energy_before > 1e-18 && stats.energy_after > 1e-18) {
        stats.snr_gain_db = 10.0 * std::log10(stats.energy_before / stats.energy_after);
    } else if (stats.energy_before > 1e-18 && stats.energy_after <= 1e-18) {
        stats.snr_gain_db = 100.0;
    } else {
        stats.snr_gain_db = 0.0;
    }
    return stats;
}

} // namespace spectral::physics
