#pragma once
// Spectral-Stream-CPP v12.0 — Global Convex Dynamic BPW Allocator
// (Fisher x Zipf x Spectral Decay gamma) with Strict Protection Floors
//
// Solves the global rate-distortion bit-allocation problem across all model
// tensor classes and memory tiers (VRAM_MALL_HOT, VRAM_SLAB, DDR4_PINNED,
// NVME_URING_SLAB):
//   - ExactNorm   : Lossless FP32 (32.0 bpw) in VRAM_MALL_HOT
//   - RouterGate  : 8-bit FP8/INT8 (8.0 bpw) in VRAM_MALL_HOT
//   - EmbedTokens : Host DRAM tier (DDR4_PINNED, 0 B VRAM) at 2.0-4.0 bpw (4:1-8:1)
//   - LmHead      : Protected in VRAM at 2.0-3.0 bpw (5.3:1-8:1), scaled only if
//                   total VRAM budget strictly forces it (never crushed to 102x)
//   - DenseAttn & SharedMlp : Dynamic 0.35-4.0 bpw (4.0:1-45.7:1) via convex
//                   KKT water-filling with 1.5x boundary-layer boost on layers
//                   0..2 and L-3..L-1
//   - RoutedMoE   : Remaining VRAM budget split dynamically across experts via
//                   solve_zipf_expert_budgets:
//                     weight_e = pow(fro_e, 2/3) * pow(freq_e + 0.002, 0.65)
//                   so Tier-1 hot experts receive 10-25x more bytes than cold
//                   tail experts while keeping 0 experts pruned.
//   - Engram      : Placed in NVME_URING_SLAB (0 B VRAM).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#include "../manifest.hpp"
#include "../tesseract/canonical_hash.hpp"

namespace spectral::ops {

// ============================================================================
// 1. Tensor Profile & Spectral Decay Estimator
// ============================================================================
struct DynamicTensorProfile {
    enum class TensorClass : uint8_t {
        ExactNorm   = 0,
        RouterGate  = 1,
        EmbedTokens = 2,
        LmHead      = 3,
        DenseAttn   = 4,
        SharedMlp   = 5,
        RoutedMoE   = 6,
        Engram      = 7
    };

    std::string name;
    uint32_t    layer_idx      = 0u;
    uint32_t    total_layers   = 1u;
    uint32_t    rows           = 0u;
    uint32_t    cols           = 0u;
    size_t      raw_fp16_bytes = 0u;
    TensorClass role           = TensorClass::DenseAttn;
    double      spectral_gamma     = 0.5;
    double      fisher_gain        = 1.0;
    double      routing_freq       = 1.0;
    double      wyner_ziv_mi_ratio = 0.0; // Shared-basis / Floquet side-info MI ratio in [0, 1]

    size_t num_elements() const noexcept {
        const size_t rc = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        const size_t by_fp16 = raw_fp16_bytes / 2u;
        return std::max(rc, by_fp16);
    }

    size_t effective_fp16_bytes() const noexcept {
        if (raw_fp16_bytes > 0u) return raw_fp16_bytes;
        return num_elements() * 2u;
    }
};

using TensorClass = DynamicTensorProfile::TensorClass;

// Estimate spectral flatness/decay metric gamma in [0.05, 1.0] from top
// singular values S via log-log OLS slope:
//   log(S_i) ~ a - alpha * log(i + 1),   gamma = 1 / (1 + max(0, alpha)).
// - Heavy-tailed / fast-decaying spectrum (alpha > 1.5) -> gamma < 0.4 (needs fewer bits)
// - Moderate 1/i decay (alpha = 1.0)                    -> gamma = 0.5 (default)
// - Flat / high-rank spectrum (alpha < 0.67)            -> gamma > 0.6 (needs more bits)
inline double estimate_spectral_gamma_from_svs(const std::vector<double>& S) noexcept {
    if (S.size() < 2u) return 0.5;

    std::vector<double> pos;
    pos.reserve(S.size());
    for (double v : S) {
        if (std::isfinite(v) && v > 0.0) pos.push_back(v);
    }
    if (pos.empty()) return 0.5;

    std::sort(pos.begin(), pos.end(), std::greater<double>());
    const double s0 = pos[0];
    if (s0 <= 0.0) return 0.5;

    const double eps_cut = 1e-12 * s0;
    const size_t max_k = std::min<size_t>(pos.size(), 128u);
    size_t m = 0u;
    while (m < max_k && pos[m] > eps_cut) ++m;

    // Genuine rank-1 spectrum (single dominant SV among >=2 entries) -> extreme heavy tail
    if (m < 2u) return 0.05;

    double sum_x = 0.0;
    double sum_y = 0.0;
    for (size_t i = 0u; i < m; ++i) {
        sum_x += std::log(static_cast<double>(i + 1u));
        sum_y += std::log(pos[i]);
    }
    const double mean_x = sum_x / static_cast<double>(m);
    const double mean_y = sum_y / static_cast<double>(m);

    double sxx = 0.0;
    double sxy = 0.0;
    for (size_t i = 0u; i < m; ++i) {
        const double dx = std::log(static_cast<double>(i + 1u)) - mean_x;
        const double dy = std::log(pos[i]) - mean_y;
        sxx += dx * dx;
        sxy += dx * dy;
    }
    if (sxx <= 1e-18) return 0.5;

    const double slope = sxy / sxx; // <= 0 for decaying spectrum
    const double alpha = std::max(0.0, -slope);
    const double gamma = 1.0 / (1.0 + alpha);
    return std::clamp(gamma, 0.05, 1.0);
}

// Formula 1 Active-Aero Riemannian Curvature Slip + NASA Wyner-Ziv Discount:
// Models each tensor/expert's quantization sensitivity as an active-aero
// downforce/slip balance: high spectral flatness (gamma) * high Fisher
// curvature (fisher_gain) * NASA Wyner-Ziv conditional entropy discount
// (1.0 - 0.65 * clamp(wyner_ziv_mi_ratio, 0.0, 0.92)).
// When wyner_ziv_mi_ratio > 0 (e.g., energy already captured by a shared SLBF
// cluster basis or prior-layer USLA-v2 Floquet state in VRAM), distributed
// source coding legally lowers conditional rate demand and shifts saved bytes
// to orthogonal high-curvature modes. At wyner_ziv_mi_ratio == 0.0, reduces
// identically to gamma_priority_factor(gamma) * fisher_gain.
inline double compute_f1_active_aero_slip(
    double spectral_gamma,
    double fisher_gain,
    double wyner_ziv_mi_ratio = 0.0) noexcept
{
    const double g  = std::clamp(std::isfinite(spectral_gamma) ? spectral_gamma : 0.5, 0.05, 1.0);
    const double gf = std::clamp(0.45 + 1.35 * g, 0.45, 1.80);
    const double fg = std::max(1e-6, std::isfinite(fisher_gain) ? fisher_gain : 1.0);
    const double mi = std::clamp(std::isfinite(wyner_ziv_mi_ratio) ? wyner_ziv_mi_ratio : 0.0, 0.0, 0.92);
    const double wz_discount = 1.0 - 0.65 * mi;
    return fg * gf * wz_discount;
}

// ============================================================================
// 2. Zipf Per-Expert MoE Budget Solver (0 Experts Pruned)
// ============================================================================
// Allocates `total_moe_bytes` across E experts using:
//   weight_e = pow(fro_e, 2.0/3.0) * pow(freq_e + 0.002, 0.65)
// Enforces exact simplex water-filling so every expert receives at least
// `min_expert_bytes` (0 experts pruned) while preserving the natural 10-25x
// hot-to-cold dynamic range across Zipf-distributed experts.
inline std::vector<size_t> solve_zipf_expert_budgets(
    const std::vector<double>& expert_fro_norms,
    const std::vector<double>& expert_routing_freqs,
    size_t total_moe_bytes,
    size_t min_expert_bytes)
{
    const size_t E = expert_fro_norms.size();
    if (E == 0u) return {};

    // Guarantee 0 experts are pruned even under extreme budgets
    if (min_expert_bytes > 0u && total_moe_bytes <= E * min_expert_bytes) {
        return std::vector<size_t>(E, min_expert_bytes);
    }
    if (total_moe_bytes == 0u) {
        return std::vector<size_t>(E, 0u);
    }

    const double uniform_freq = 1.0 / static_cast<double>(E);
    std::vector<double> weights(E, 0.0);
    for (size_t e = 0u; e < E; ++e) {
        const double fro_e = (std::isfinite(expert_fro_norms[e]) && expert_fro_norms[e] > 1e-12)
                           ? expert_fro_norms[e]
                           : 1e-12;
        const double freq_e = (e < expert_routing_freqs.size() &&
                               std::isfinite(expert_routing_freqs[e]) &&
                               expert_routing_freqs[e] >= 0.0)
                            ? expert_routing_freqs[e]
                            : uniform_freq;
        weights[e] = std::pow(fro_e, 2.0 / 3.0) * std::pow(freq_e + 0.002, 0.65);
    }

    // Active-set simplex projection onto {b_e >= min_expert_bytes, sum(b_e) == total_moe_bytes}
    std::vector<uint8_t> clamped(E, 0u);
    std::vector<double> alloc_f(E, static_cast<double>(min_expert_bytes));
    size_t clamped_count = 0u;

    for (size_t iter = 0u; iter <= E; ++iter) {
        double active_w_sum = 0.0;
        for (size_t e = 0u; e < E; ++e) {
            if (!clamped[e]) active_w_sum += weights[e];
        }
        const size_t rem_bytes = total_moe_bytes - clamped_count * min_expert_bytes;
        const size_t active_cnt = E - clamped_count;
        if (active_cnt == 0u) break;

        bool newly_clamped = false;
        for (size_t e = 0u; e < E; ++e) {
            if (clamped[e]) continue;
            const double share = (active_w_sum > 1e-18)
                               ? (weights[e] / active_w_sum)
                               : (1.0 / static_cast<double>(active_cnt));
            const double cand = static_cast<double>(rem_bytes) * share;
            if (cand < static_cast<double>(min_expert_bytes)) {
                clamped[e] = 1u;
                alloc_f[e] = static_cast<double>(min_expert_bytes);
                ++clamped_count;
                newly_clamped = true;
            } else {
                alloc_f[e] = cand;
            }
        }
        if (!newly_clamped) break;
    }

    std::vector<size_t> budgets(E, min_expert_bytes);
    size_t used = 0u;
    for (size_t e = 0u; e < E; ++e) {
        const size_t b = std::max(min_expert_bytes, static_cast<size_t>(std::floor(alloc_f[e])));
        budgets[e] = b;
        used += b;
    }

    // Distribute integer rounding remainder to highest-weight active experts
    if (used < total_moe_bytes) {
        size_t diff = total_moe_bytes - used;
        std::vector<size_t> order(E);
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return weights[a] > weights[b];
        });
        for (size_t idx = 0u; idx < E && diff > 0u; ++idx) {
            budgets[order[idx]] += 1u;
            --diff;
        }
    } else if (used > total_moe_bytes) {
        size_t excess = used - total_moe_bytes;
        std::vector<size_t> order(E);
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return budgets[a] > budgets[b];
        });
        for (size_t idx = 0u; idx < E && excess > 0u; ++idx) {
            const size_t e = order[idx];
            if (budgets[e] > min_expert_bytes) {
                const size_t trim = std::min(excess, budgets[e] - min_expert_bytes);
                budgets[e] -= trim;
                excess -= trim;
            }
        }
    }
    return budgets;
}

// ============================================================================
// 3. Global Convex Dynamic BPW Allocator
// ============================================================================
struct DynamicTensorAllocation {
    std::string   name;
    uint32_t      layer_idx                 = 0u;
    TensorClass   role                      = TensorClass::DenseAttn;
    PlacementTier tier                      = PlacementTier::VRAM_SLAB;
    PlacementTier placement_tier            = PlacementTier::VRAM_SLAB;
    double        target_bpw                = 1.0;
    size_t        allocated_bytes           = 0u;
    size_t        budget_bytes              = 0u;
    double        compression_ratio_vs_fp16 = 16.0;
    double        priority_weight           = 1.0;
    bool          floor_protected           = false;
};

struct DynamicBpwPlan {
    std::vector<DynamicTensorAllocation> allocations;
    size_t vram_budget_bytes        = 0u;
    size_t dram_budget_bytes        = 0u;
    size_t total_vram_used_bytes    = 0u;
    size_t total_vram_planned_bytes = 0u;
    size_t total_dram_used_bytes    = 0u;
    size_t total_nvme_used_bytes    = 0u;
    size_t total_raw_fp16_bytes     = 0u;
    double overall_vram_ratio       = 1.0;
    double overall_total_ratio      = 1.0;
    bool   lm_head_scaled_by_budget = false;
    bool   quality_driven           = false;
};

namespace dynamic_bpw_detail {

inline bool is_boundary_layer(uint32_t layer_idx, uint32_t total_layers) noexcept {
    if (layer_idx <= 2u) return true;
    if (total_layers >= 3u && layer_idx >= total_layers - 3u) return true;
    return false;
}

// Spectral gamma modulation: heavy-tailed (< 0.4) -> smaller multiplier,
// flat (> 0.6) -> larger multiplier.
inline double gamma_priority_factor(double spectral_gamma) noexcept {
    const double g = std::clamp(std::isfinite(spectral_gamma) ? spectral_gamma : 0.5, 0.05, 1.0);
    return std::clamp(0.45 + 1.35 * g, 0.45, 1.80);
}

inline size_t bytes_for_bpw(size_t num_elems, double bpw) noexcept {
    if (num_elems == 0u || bpw <= 0.0) return 0u;
    const double bits = static_cast<double>(num_elems) * bpw;
    return std::max<size_t>(1u, static_cast<size_t>(std::ceil(bits / 8.0)));
}

// Convex KKT reverse water-filling for rate-distortion objective:
//   min sum_i w_i * N_i * 2^(-2 * b_i)   s.t.  sum_i N_i * b_i <= 8 * budget_bytes,
//                                              b_min[i] <= b_i <= b_max[i]
// KKT optimality gives b_i(nu) = clamp(0.5 * log2(w_i / nu), b_min[i], b_max[i]).
inline std::vector<double> solve_convex_rd_bpw(
    const std::vector<size_t>& elems,
    const std::vector<double>& weights,
    const std::vector<double>& b_min,
    const std::vector<double>& b_max,
    size_t budget_bytes)
{
    const size_t n = elems.size();
    std::vector<double> bpw(n, 0.0);
    if (n == 0u) return bpw;

    const double target_bits = static_cast<double>(budget_bytes) * 8.0;
    double min_bits = 0.0;
    double max_bits = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        min_bits += static_cast<double>(elems[i]) * b_min[i];
        max_bits += static_cast<double>(elems[i]) * b_max[i];
    }

    if (target_bits <= min_bits) {
        if (min_bits <= 0.0) return bpw;
        // Scale down proportionally if budget is strictly below floor sum
        const double scale = std::max(0.0, target_bits / min_bits);
        for (size_t i = 0u; i < n; ++i) bpw[i] = b_min[i] * scale;
        return bpw;
    }
    if (target_bits >= max_bits) {
        return b_max;
    }

    // Bisect on log2(nu): b_i(log2_nu) = clamp(0.5 * (log2(w_i) - log2_nu), b_min[i], b_max[i])
    double lo =  1e9;
    double hi = -1e9;
    std::vector<double> log2_w(n, 0.0);
    for (size_t i = 0u; i < n; ++i) {
        const double wi = std::max(1e-18, weights[i]);
        log2_w[i] = std::log2(wi);
        lo = std::min(lo, log2_w[i] - 2.0 * b_max[i] - 1.0);
        hi = std::max(hi, log2_w[i] - 2.0 * b_min[i] + 1.0);
    }

    // Note: larger log2_nu -> smaller b_i -> fewer total bits (monotonically decreasing)
    for (int iter = 0; iter < 64; ++iter) {
        const double mid = 0.5 * (lo + hi);
        double bits_sum = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            const double bi = std::clamp(0.5 * (log2_w[i] - mid), b_min[i], b_max[i]);
            bits_sum += static_cast<double>(elems[i]) * bi;
        }
        if (bits_sum > target_bits) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    const double opt_log2_nu = 0.5 * (lo + hi);
    for (size_t i = 0u; i < n; ++i) {
        bpw[i] = std::clamp(0.5 * (log2_w[i] - opt_log2_nu), b_min[i], b_max[i]);
    }
    return bpw;
}

} // namespace dynamic_bpw_detail

inline DynamicBpwPlan solve_dynamic_bpw_allocation(
    const std::vector<DynamicTensorProfile>& profiles,
    size_t total_vram_budget_bytes,
    size_t dram_tier_budget_bytes = 0u)
{
    DynamicBpwPlan plan;
    plan.vram_budget_bytes = total_vram_budget_bytes;
    plan.dram_budget_bytes = dram_tier_budget_bytes;
    const size_t N = profiles.size();
    plan.allocations.resize(N);

    std::vector<size_t> lm_head_indices;
    std::vector<size_t> embed_indices;
    std::vector<size_t> dense_indices;
    std::vector<size_t> moe_indices;

    size_t vram_reserved_mandatory = 0u;

    // Pass 1: Assign fixed-floor tensors (ExactNorm, RouterGate) and off-VRAM tiers (EmbedTokens, Engram)
    for (size_t i = 0u; i < N; ++i) {
        const auto& p = profiles[i];
        auto& a = plan.allocations[i];
        const size_t elems = p.num_elements();
        const size_t fp16_b = p.effective_fp16_bytes();
        plan.total_raw_fp16_bytes += fp16_b;

        a.name = p.name;
        a.layer_idx = p.layer_idx;
        a.role = p.role;

        switch (p.role) {
            case TensorClass::ExactNorm: {
                a.tier = PlacementTier::VRAM_MALL_HOT;
                a.target_bpw = 32.0;
                a.allocated_bytes = elems * 4u; // Lossless FP32
                a.priority_weight = 1e6;
                a.floor_protected = true;
                vram_reserved_mandatory += a.allocated_bytes;
                break;
            }
            case TensorClass::RouterGate: {
                // RX 6600 MALL/Infinity Cache is strictly <= 32 MiB:
                // small routers (<= 256 KiB/layer) stay in VRAM_MALL_HOT, while large 384E routers
                // (e.g. DeepSeek 40L x [384x5120] FP8 = 75 MiB > 32 MiB!) route to VRAM_SLAB!
                a.tier = (elems <= 262144u) ? PlacementTier::VRAM_MALL_HOT : PlacementTier::VRAM_SLAB;
                a.target_bpw = 8.0;
                a.allocated_bytes = elems; // 8-bit FP8/INT8
                a.priority_weight = 1e5;
                a.floor_protected = true;
                vram_reserved_mandatory += a.allocated_bytes;
                break;
            }
            case TensorClass::EmbedTokens: {
                a.tier = PlacementTier::DDR4_PINNED; // 0 B VRAM!
                a.floor_protected = true;
                embed_indices.push_back(i);
                break;
            }
            case TensorClass::Engram: {
                a.tier = PlacementTier::NVME_URING_SLAB; // 0 B VRAM!
                const double g = std::clamp(std::isfinite(p.spectral_gamma) ? p.spectral_gamma : 0.5, 0.05, 1.0);
                a.target_bpw = std::clamp(0.5 + 1.5 * g, 0.5, 2.0);
                a.allocated_bytes = dynamic_bpw_detail::bytes_for_bpw(elems, a.target_bpw);
                a.priority_weight = compute_f1_active_aero_slip(g, p.fisher_gain, p.wyner_ziv_mi_ratio);
                a.floor_protected = false;
                break;
            }
            case TensorClass::LmHead: {
                a.tier = PlacementTier::VRAM_SLAB;
                a.floor_protected = true;
                lm_head_indices.push_back(i);
                break;
            }
            case TensorClass::DenseAttn:
            case TensorClass::SharedMlp: {
                a.tier = PlacementTier::VRAM_SLAB;
                dense_indices.push_back(i);
                break;
            }
            case TensorClass::RoutedMoE: {
                a.tier = PlacementTier::VRAM_SLAB;
                moe_indices.push_back(i);
                break;
            }
        }
    }

    // Pass 2: Allocate EmbedTokens in Host DRAM tier (0 B VRAM, 2.0-4.0 bpw)
    if (!embed_indices.empty()) {
        size_t embed_total_elems = 0u;
        for (size_t idx : embed_indices) embed_total_elems += profiles[idx].num_elements();

        const double max_dram_bpw = (dram_tier_budget_bytes > 0u && embed_total_elems > 0u)
                                  ? (static_cast<double>(dram_tier_budget_bytes) * 8.0 /
                                     static_cast<double>(embed_total_elems))
                                  : 4.0;
        for (size_t idx : embed_indices) {
            const auto& p = profiles[idx];
            auto& a = plan.allocations[idx];
            const double g = std::clamp(std::isfinite(p.spectral_gamma) ? p.spectral_gamma : 0.5, 0.05, 1.0);
            const double desired = std::clamp(2.0 + 2.0 * g, 2.0, 4.0);
            const double bpw = std::clamp(std::min(desired, max_dram_bpw), 2.0, 4.0);
            a.target_bpw = bpw;
            a.allocated_bytes = dynamic_bpw_detail::bytes_for_bpw(p.num_elements(), bpw);
            a.priority_weight = 1e4 * dynamic_bpw_detail::gamma_priority_factor(g);
        }
    }

    // Pass 3: Allocate LmHead in VRAM (protected 2.0-3.0 bpw unless total VRAM forces scaling)
    size_t vram_rem = (total_vram_budget_bytes > vram_reserved_mandatory)
                    ? (total_vram_budget_bytes - vram_reserved_mandatory)
                    : 0u;

    size_t dense_min_floor_bytes = 0u;
    for (size_t idx : dense_indices) {
        dense_min_floor_bytes += dynamic_bpw_detail::bytes_for_bpw(profiles[idx].num_elements(), 0.35);
    }
    const size_t moe_min_reserve = moe_indices.empty() ? 0u : std::min<size_t>(vram_rem / 10u, moe_indices.size() * 64u);

    if (!lm_head_indices.empty()) {
        size_t lm_desired_bytes = 0u;
        size_t lm_floor_2bpw_bytes = 0u;
        std::vector<double> lm_desired_bpw(lm_head_indices.size(), 2.5);
        for (size_t k = 0u; k < lm_head_indices.size(); ++k) {
            const auto& p = profiles[lm_head_indices[k]];
            const double g = std::clamp(std::isfinite(p.spectral_gamma) ? p.spectral_gamma : 0.5, 0.05, 1.0);
            lm_desired_bpw[k] = std::clamp(2.0 + 1.0 * std::clamp((g - 0.3) / 0.5, 0.0, 1.0), 2.0, 3.0);
            lm_desired_bytes += dynamic_bpw_detail::bytes_for_bpw(p.num_elements(), lm_desired_bpw[k]);
            lm_floor_2bpw_bytes += dynamic_bpw_detail::bytes_for_bpw(p.num_elements(), 2.0);
        }

        const size_t other_floors = dense_min_floor_bytes + moe_min_reserve;
        const size_t avail_for_lm_comfort = (vram_rem > other_floors) ? (vram_rem - other_floors) : 0u;

        size_t lm_used = 0u;
        if (lm_desired_bytes <= avail_for_lm_comfort) {
            // Full 2.0-3.0 bpw protection
            for (size_t k = 0u; k < lm_head_indices.size(); ++k) {
                const size_t idx = lm_head_indices[k];
                auto& a = plan.allocations[idx];
                a.target_bpw = lm_desired_bpw[k];
                a.allocated_bytes = dynamic_bpw_detail::bytes_for_bpw(profiles[idx].num_elements(), a.target_bpw);
                a.priority_weight = 5e4;
                lm_used += a.allocated_bytes;
            }
        } else if (lm_floor_2bpw_bytes <= avail_for_lm_comfort) {
            // Smoothly interpolate within [2.0, 3.0] bpw
            const double t = (lm_desired_bytes > lm_floor_2bpw_bytes)
                           ? static_cast<double>(avail_for_lm_comfort - lm_floor_2bpw_bytes) /
                             static_cast<double>(lm_desired_bytes - lm_floor_2bpw_bytes)
                           : 0.0;
            for (size_t k = 0u; k < lm_head_indices.size(); ++k) {
                const size_t idx = lm_head_indices[k];
                auto& a = plan.allocations[idx];
                a.target_bpw = std::clamp(2.0 + t * (lm_desired_bpw[k] - 2.0), 2.0, 3.0);
                a.allocated_bytes = dynamic_bpw_detail::bytes_for_bpw(profiles[idx].num_elements(), a.target_bpw);
                a.priority_weight = 5e4;
                lm_used += a.allocated_bytes;
            }
        } else {
            // Budget strictly forces scaling below 2.0 bpw; cap at 50% of remaining VRAM
            // when dense/MoE exist (or 100% if LmHead is alone), with hard floor 0.5 bpw (never 102x!).
            plan.lm_head_scaled_by_budget = true;
            const size_t lm_cap = (dense_indices.empty() && moe_indices.empty())
                                ? vram_rem
                                : std::max(avail_for_lm_comfort, vram_rem / 2u);
            const double scale = (lm_floor_2bpw_bytes > 0u)
                               ? std::min(1.0, static_cast<double>(lm_cap) / static_cast<double>(lm_floor_2bpw_bytes))
                               : 1.0;
            for (size_t k = 0u; k < lm_head_indices.size(); ++k) {
                const size_t idx = lm_head_indices[k];
                auto& a = plan.allocations[idx];
                if (lm_cap == 0u) {
                    a.target_bpw = 0.0;
                    a.allocated_bytes = 0u;
                } else {
                    a.target_bpw = std::clamp(2.0 * scale, 0.5, 2.0);
                    a.allocated_bytes = dynamic_bpw_detail::bytes_for_bpw(profiles[idx].num_elements(), a.target_bpw);
                }
                a.priority_weight = 5e4;
                lm_used += a.allocated_bytes;
            }
        }
        vram_rem = (vram_rem > lm_used) ? (vram_rem - lm_used) : 0u;
    }

    // Pass 4: Allocate DenseAttn & SharedMlp (0.35-4.0 bpw with 1.5x boundary-layer boost)
    if (!dense_indices.empty()) {
        const size_t D = dense_indices.size();
        std::vector<size_t> d_elems(D, 0u);
        std::vector<double> d_weights(D, 1.0);
        std::vector<double> d_min(D, 0.35);
        std::vector<double> d_max(D, 4.00);

        size_t dense_max_bytes = 0u;
        size_t dense_min_bytes = 0u;
        for (size_t k = 0u; k < D; ++k) {
            const auto& p = profiles[dense_indices[k]];
            d_elems[k] = p.num_elements();
            const double rf = std::max(0.0, std::isfinite(p.routing_freq) ? p.routing_freq : 1.0);
            const double aero_slip = compute_f1_active_aero_slip(
                p.spectral_gamma, p.fisher_gain, p.wyner_ziv_mi_ratio);
            const bool boundary = dynamic_bpw_detail::is_boundary_layer(p.layer_idx, p.total_layers);
            const double b_boost = boundary ? 1.5 : 1.0;
            // Squared boost in Fisher variance space produces ~1.5x bit boost under 0.5*log2(w/nu)
            d_weights[k] = aero_slip * std::pow(rf + 0.002, 0.65) * (b_boost * b_boost);
            d_min[k] = boundary ? std::min(4.00, 0.35 * 1.5) : 0.35;
            d_max[k] = 4.00;
            dense_min_bytes += dynamic_bpw_detail::bytes_for_bpw(d_elems[k], d_min[k]);
            dense_max_bytes += dynamic_bpw_detail::bytes_for_bpw(d_elems[k], d_max[k]);
        }

        size_t dense_budget = vram_rem;
        if (!moe_indices.empty()) {
            // Compute joint demand share between dense and MoE while guaranteeing dense [0.35, 4.0] bpw
            size_t moe_total_elems = 0u;
            double moe_avg_freq = 0.0;
            for (size_t idx : moe_indices) {
                moe_total_elems += profiles[idx].num_elements();
                moe_avg_freq += std::max(0.0, profiles[idx].routing_freq);
            }
            moe_avg_freq /= static_cast<double>(moe_indices.size());

            // Target dense bytes: scale smoothly within [dense_min_bytes, dense_max_bytes]
            // based on total remaining VRAM vs (dense_max + moe_reference_at_0.25bpw)
            const size_t moe_ref_bytes = std::max<size_t>(
                moe_indices.size() * 64u,
                dynamic_bpw_detail::bytes_for_bpw(moe_total_elems, std::clamp(0.15 + 0.5 * moe_avg_freq, 0.10, 0.50)));
            const double fill_ratio = (dense_max_bytes + moe_ref_bytes > 0u)
                                    ? std::clamp(static_cast<double>(vram_rem) /
                                                 static_cast<double>(dense_max_bytes + moe_ref_bytes),
                                                 0.0, 1.0)
                                    : 1.0;
            const size_t desired_dense = dense_min_bytes +
                static_cast<size_t>(fill_ratio * static_cast<double>(
                    (dense_max_bytes > dense_min_bytes) ? (dense_max_bytes - dense_min_bytes) : 0u));
            // Never starve RoutedMoE to >10,000x: protect an explicit MoE minimum floor (~2000:1 = 0.008 bpw,
            // capped at 60% of vram_rem) before dense tensors can claim remaining layer VRAM!
            const size_t moe_ideal_floor = dynamic_bpw_detail::bytes_for_bpw(moe_total_elems, 0.008);
            const size_t moe_min_floor   = std::min(moe_ideal_floor, (vram_rem * 60u) / 100u);
            const size_t dense_cap       = (vram_rem > moe_min_floor)
                                         ? (vram_rem - moe_min_floor)
                                         : ((vram_rem * 40u) / 100u);
            dense_budget = std::min({desired_dense, dense_cap, dense_max_bytes});
            // If tight layer budget forces dense_budget < dense_min_bytes, scale d_min proportionally
            // (down to 0.25 bpw floor) so solve_convex_rd_bpw never steals MoE's reserved bytes!
            if (dense_budget < dense_min_bytes && dense_min_bytes > 0u) {
                const double scale_dmin = std::clamp(
                    static_cast<double>(dense_budget) / static_cast<double>(dense_min_bytes), 0.25 / 0.525, 1.0);
                for (size_t k = 0u; k < D; ++k) {
                    d_min[k] = std::max(0.25, d_min[k] * scale_dmin);
                }
            }
        } else {
            dense_budget = std::min(vram_rem, dense_max_bytes);
        }

        const auto d_bpw = dynamic_bpw_detail::solve_convex_rd_bpw(
            d_elems, d_weights, d_min, d_max, dense_budget);

        size_t dense_used = 0u;
        for (size_t k = 0u; k < D; ++k) {
            const size_t idx = dense_indices[k];
            auto& a = plan.allocations[idx];
            a.target_bpw = d_bpw[k];
            a.allocated_bytes = dynamic_bpw_detail::bytes_for_bpw(d_elems[k], d_bpw[k]);
            a.priority_weight = d_weights[k];
            a.floor_protected = dynamic_bpw_detail::is_boundary_layer(
                profiles[idx].layer_idx, profiles[idx].total_layers);
            dense_used += a.allocated_bytes;
        }
        vram_rem = (vram_rem > dense_used) ? (vram_rem - dense_used) : 0u;
    }

    // Pass 5: RoutedMoE receives remaining VRAM budget, split dynamically via Zipf solver!
    if (!moe_indices.empty()) {
        const size_t M = moe_indices.size();
        std::vector<double> fro_norms(M, 1.0);
        std::vector<double> freqs(M, 1.0 / static_cast<double>(M));
        size_t min_elems = std::numeric_limits<size_t>::max();
        for (size_t k = 0u; k < M; ++k) {
            const auto& p = profiles[moe_indices[k]];
            const size_t elems = std::max<size_t>(1u, p.num_elements());
            min_elems = std::min(min_elems, elems);
            const double aero_slip = compute_f1_active_aero_slip(
                p.spectral_gamma, p.fisher_gain, p.wyner_ziv_mi_ratio);
            const bool boundary = dynamic_bpw_detail::is_boundary_layer(p.layer_idx, p.total_layers);
            const double b_boost = boundary ? 1.5 : 1.0;
            // Effective Frobenius proxy combines matrix scale, F1 Active-Aero curvature slip
            // (Fisher * gamma * NASA Wyner-Ziv discount), and boundary boost
            fro_norms[k] = std::sqrt(static_cast<double>(elems)) * aero_slip * b_boost;
            freqs[k] = (std::isfinite(p.routing_freq) && p.routing_freq >= 0.0)
                     ? p.routing_freq
                     : (1.0 / static_cast<double>(M));
        }

        // Minimum non-pruned expert floor: >= 64 B (header + minimal QAW1 slice), capped so M * floor <= vram_rem/4;
        // when vram_rem == 0, keep 0 B so a 0 B VRAM budget is never overshot.
        const size_t ideal_min_bytes = std::max<size_t>(64u, dynamic_bpw_detail::bytes_for_bpw(min_elems, 0.01));
        const size_t min_expert_bytes = (vram_rem == 0u)
                                      ? 0u
                                      : ((vram_rem >= M * 64u)
                                            ? std::min(ideal_min_bytes, vram_rem / (M * 4u))
                                            : ((M > 0u) ? std::max<size_t>(1u, vram_rem / M) : 64u));

        const auto moe_budgets = solve_zipf_expert_budgets(
            fro_norms, freqs, vram_rem, (vram_rem == 0u) ? 0u : std::max<size_t>(1u, min_expert_bytes));

        for (size_t k = 0u; k < M; ++k) {
            const size_t idx = moe_indices[k];
            const auto& p = profiles[idx];
            auto& a = plan.allocations[idx];
            const size_t elems = p.num_elements();
            a.allocated_bytes = moe_budgets[k];
            a.target_bpw = (elems > 0u)
                         ? (static_cast<double>(a.allocated_bytes) * 8.0 / static_cast<double>(elems))
                         : 0.0;
            a.priority_weight = std::pow(std::max(1e-12, fro_norms[k]), 2.0 / 3.0) *
                                std::pow(freqs[k] + 0.002, 0.65);
            a.floor_protected = false;
        }
    }

    // Pass 6: Finalize compression ratios and tier totals
    for (size_t i = 0u; i < N; ++i) {
        auto& a = plan.allocations[i];
        a.placement_tier = a.tier;
        a.budget_bytes   = a.allocated_bytes;
        const size_t fp16_b = profiles[i].effective_fp16_bytes();
        a.compression_ratio_vs_fp16 = (a.allocated_bytes > 0u)
                                    ? (static_cast<double>(fp16_b) / static_cast<double>(a.allocated_bytes))
                                    : 0.0;
        if (is_vram_tier(a.tier)) {
            plan.total_vram_used_bytes += a.allocated_bytes;
        } else if (a.tier == PlacementTier::DDR4_PINNED) {
            plan.total_dram_used_bytes += a.allocated_bytes;
        } else {
            plan.total_nvme_used_bytes += a.allocated_bytes;
        }
    }
    plan.total_vram_planned_bytes = plan.total_vram_used_bytes;

    const size_t total_all_bytes = plan.total_vram_used_bytes +
                                   plan.total_dram_used_bytes +
                                   plan.total_nvme_used_bytes;
    plan.overall_vram_ratio = (plan.total_vram_used_bytes > 0u)
                            ? (static_cast<double>(plan.total_raw_fp16_bytes) /
                               static_cast<double>(plan.total_vram_used_bytes))
                            : 0.0;
    plan.overall_total_ratio = (total_all_bytes > 0u)
                             ? (static_cast<double>(plan.total_raw_fp16_bytes) /
                                static_cast<double>(total_all_bytes))
                             : 0.0;
    return plan;
}


// ============================================================================
// 4. Wave 4/5: HT-SR Alpha-Router (Fix-Finger Hill Power-Law Exponent + r_eff)
// ============================================================================
// Automatically classifies each weight tensor (raw or whitened W*L_x) into:
//   - LowRankQaw         : Heavy-tailed (low Hill alpha or low effective rank)
//                          -> routes to Gr-KFAC-QAWM / QAW1-CD
//   - BulkLatticeTrellis : Isotropic Marchenko-Pastur bulk (high Hill alpha &
//                          high effective rank) -> routes to Lattice/Trellis quantizer
enum class HtsrCodecRoute : uint8_t {
    LowRankQaw         = 0,
    BulkLatticeTrellis = 1
};

struct HtsrRouteDecision {
    HtsrCodecRoute route                 = HtsrCodecRoute::LowRankQaw;
    double         hill_alpha            = 2.0;  // alpha = 1 + k / sum_{i=1}^k ln(lam_{n-i+1} / lam_{n-k})
    double         ks_distance           = 0.0;  // Clauset-Shalizi-Newman KS fit distance
    uint32_t       tail_k                = 0u;   // Selected Hill tail size k
    double         eff_rank              = 0.0;  // Roy-Vetterli Shannon effective rank exp(H(p))
    double         eff_rank_ratio        = 0.0;  // eff_rank / full_rank in (0, 1]
    double         spectral_gamma        = 0.5;  // HT-SR derived gamma in [0.05, 1.0]
    double         recommended_bpw_scale = 1.0;  // Adaptive BPW multiplier
};

struct HtsrAlphaRouter {
    double alpha_bulk_threshold = 4.2;   // alpha > 4.2 & high eff_rank_ratio => Marchenko-Pastur bulk
    double eff_rank_bulk_ratio  = 0.55;  // r_eff / min(M,N) > 0.55 => bulk spectrum
    double min_tail_frac        = 0.10;  // Fix-finger minimum tail fraction
    double max_tail_frac        = 0.50;  // Fix-finger maximum tail fraction

    HtsrRouteDecision classify_from_eigenvalues(
        const std::vector<double>& eigenvalues,
        uint32_t full_rank = 0u) const noexcept
    {
        HtsrRouteDecision out{};
        if (eigenvalues.empty()) return out;

        std::vector<double> lam;
        lam.reserve(eigenvalues.size());
        for (double v : eigenvalues) {
            if (std::isfinite(v) && v > 0.0) lam.push_back(v);
        }
        if (lam.empty()) return out;

        std::sort(lam.begin(), lam.end()); // ascending: lam[0] <= ... <= lam[n-1]
        const double lam_max = lam.back();
        if (lam_max <= 0.0) return out;

        const double eps_cut = 1e-18 * lam_max;
        size_t first_pos = 0u;
        while (first_pos < lam.size() && lam[first_pos] <= eps_cut) ++first_pos;
        if (first_pos > 0u) {
            lam.erase(lam.begin(), lam.begin() + static_cast<std::ptrdiff_t>(first_pos));
        }

        const size_t n = lam.size();
        const size_t denom_rank = std::max<size_t>(n, static_cast<size_t>(full_rank));

        // Precompute log(lam[i]) once in O(n) to avoid O(n^2) transcendental calls
        std::vector<double> log_lam(n);
        for (size_t i = 0u; i < n; ++i) {
            log_lam[i] = std::log(lam[i]);
        }

        // 1. Roy-Vetterli Shannon entropy effective rank r_eff = exp(-sum p_i ln p_i)
        double sum_lam = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
        {
            __m256d v_sum0 = _mm256_setzero_pd();
            __m256d v_sum1 = _mm256_setzero_pd();
            size_t i = 0u;
            for (; i + 8u <= n; i += 8u) {
                v_sum0 = _mm256_add_pd(v_sum0, _mm256_loadu_pd(lam.data() + i));
                v_sum1 = _mm256_add_pd(v_sum1, _mm256_loadu_pd(lam.data() + i + 4u));
            }
            v_sum0 = _mm256_add_pd(v_sum0, v_sum1);
            for (; i + 4u <= n; i += 4u) {
                v_sum0 = _mm256_add_pd(v_sum0, _mm256_loadu_pd(lam.data() + i));
            }
            const __m128d lo = _mm256_castpd256_pd128(v_sum0);
            const __m128d hi = _mm256_extractf128_pd(v_sum0, 1);
            const __m128d s2 = _mm_add_pd(lo, hi);
            sum_lam = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
            for (; i < n; ++i) sum_lam += lam[i];
        }
#else
        for (double v : lam) sum_lam += v;
#endif
        double entropy = 0.0;
        if (sum_lam > 0.0) {
            const double inv_sum = 1.0 / sum_lam;
            const double log_sum = std::log(sum_lam);
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d v_inv_sum = _mm256_set1_pd(inv_sum);
            const __m256d v_log_sum = _mm256_set1_pd(log_sum);
            const __m256d v_p_min   = _mm256_set1_pd(1e-30);
            __m256d v_ent = _mm256_setzero_pd();
            size_t i = 0u;
            for (; i + 4u <= n; i += 4u) {
                const __m256d v_l  = _mm256_loadu_pd(lam.data() + i);
                const __m256d v_ll = _mm256_loadu_pd(log_lam.data() + i);
                const __m256d v_p  = _mm256_mul_pd(v_l, v_inv_sum);
                const __m256d v_lp = _mm256_sub_pd(v_ll, v_log_sum);
                const __m256d v_ok = _mm256_cmp_pd(v_p, v_p_min, _CMP_GT_OQ);
                const __m256d v_pm = _mm256_and_pd(v_p, v_ok);
                v_ent = _mm256_fmadd_pd(v_pm, v_lp, v_ent);
            }
            const __m128d lo = _mm256_castpd256_pd128(v_ent);
            const __m128d hi = _mm256_extractf128_pd(v_ent, 1);
            const __m128d s2 = _mm_add_pd(lo, hi);
            entropy = -_mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
            for (; i < n; ++i) {
                const double p = lam[i] * inv_sum;
                if (p > 1e-30) entropy -= p * (log_lam[i] - log_sum);
            }
#else
            for (size_t i = 0u; i < n; ++i) {
                const double p = lam[i] * inv_sum;
                if (p > 1e-30) entropy -= p * (log_lam[i] - log_sum);
            }
#endif
        }
        out.eff_rank = std::exp(entropy);
        out.eff_rank_ratio = (denom_rank > 0u)
            ? std::clamp(out.eff_rank / static_cast<double>(denom_rank), 0.0, 1.0)
            : 1.0;

        if (n < 4u) {
            out.hill_alpha = 1.5;
            out.tail_k = static_cast<uint32_t>(n > 1u ? n - 1u : 1u);
            out.route = HtsrCodecRoute::LowRankQaw;
            out.spectral_gamma = 0.15;
            out.recommended_bpw_scale = 0.75;
            return out;
        }

        // 2. Fix-finger Hill power-law estimator:
        //    alpha(k) = 1 + k / sum_{i=1}^k ln(lam_{n-i+1} / lam_{n-k})
        //    Select k* minimizing Clauset-Shalizi-Newman KS distance across the tail.
        const size_t k_min = std::clamp<size_t>(
            static_cast<size_t>(std::floor(static_cast<double>(n) * min_tail_frac)),
            std::min<size_t>(4u, n - 1u), n - 1u);
        const size_t k_max = std::clamp<size_t>(
            static_cast<size_t>(std::ceil(static_cast<double>(n) * max_tail_frac)),
            k_min, n - 1u);

        // Precompute shifted suffix sums of log_lam for O(1) Hill denominator per k
        const double log_lam_0 = log_lam[0u];
        std::vector<double> suffix_dlog(n + 1u, 0.0);
        for (size_t i = n; i > 0u; --i) {
            suffix_dlog[i - 1u] = suffix_dlog[i] + (log_lam[i - 1u] - log_lam_0);
        }

        double best_ks    = std::numeric_limits<double>::infinity();
        double best_alpha = 2.0;
        size_t best_k     = k_min;

#if defined(__AVX2__) && defined(__FMA__)
        const __m256d v_one       = _mm256_set1_pd(1.0);
        const __m256d v_zero      = _mm256_setzero_pd();
        const __m256d v_four      = _mm256_set1_pd(4.0);
        const __m256d v_sign_mask = _mm256_set1_pd(-0.0);
        const __m256d v_min_exp   = _mm256_set1_pd(-708.0);
        const __m256d v_inv_ln2   = _mm256_set1_pd(1.44269504088896340736);
        const __m256d v_ln2_hi    = _mm256_set1_pd(0.69314718036912381649);
        const __m256d v_ln2_lo    = _mm256_set1_pd(1.90821492927058770002e-10);
        const __m256d v_c2        = _mm256_set1_pd(1.0 / 2.0);
        const __m256d v_c3        = _mm256_set1_pd(1.0 / 6.0);
        const __m256d v_c4        = _mm256_set1_pd(1.0 / 24.0);
        const __m256d v_c5        = _mm256_set1_pd(1.0 / 120.0);
        const __m256d v_c6        = _mm256_set1_pd(1.0 / 720.0);
        const __m256d v_c7        = _mm256_set1_pd(1.0 / 5040.0);
        const __m256d v_c8        = _mm256_set1_pd(1.0 / 40320.0);
        const __m256d v_c9        = _mm256_set1_pd(1.0 / 362880.0);
        const __m256d v_c10       = _mm256_set1_pd(1.0 / 3628800.0);
        const __m256d v_c11       = _mm256_set1_pd(1.0 / 39916800.0);
        const __m256d v_c12       = _mm256_set1_pd(1.0 / 479001600.0);
        const __m128i v_bias_i32  = _mm_set1_epi32(1023);
        const __m256d v_j_init    = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
#endif

        for (size_t k = k_min; k <= k_max; ++k) {
            const double lam_min = lam[n - k - 1u]; // 1-based lam_{n-k}
            if (!(lam_min > 0.0)) continue;
            const double log_lam_min = log_lam[n - k - 1u];

            double log_ratio_sum = 0.0;
            if (lam[n - 1u] > lam_min) {
                log_ratio_sum = suffix_dlog[n - k] - static_cast<double>(k) * (log_lam_min - log_lam_0);
                if (log_ratio_sum < 0.0) log_ratio_sum = 0.0;
            }
            const double alpha_k = (log_ratio_sum > 1e-12)
                ? (1.0 + static_cast<double>(k) / log_ratio_sum)
                : 100.0;
            const double alpha_clamped = std::clamp(alpha_k, 1.05, 50.0);

            // KS distance between empirical tail CDF and Pareto CDF 1 - (x/x_min)^{-(alpha-1)}
            // where (x/x_min)^{-(alpha-1)} = exp(-(alpha-1) * (ln(x) - ln(x_min)))
            double ks_d = 0.0;
            const double inv_k = 1.0 / static_cast<double>(k);
            const double neg_am1 = -(alpha_clamped - 1.0);
            const double* tail_log = log_lam.data() + (n - k);
            size_t j = 0u;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d v_log_min    = _mm256_set1_pd(log_lam_min);
            const __m256d v_neg_am1    = _mm256_set1_pd(neg_am1);
            const __m256d v_inv_k      = _mm256_set1_pd(inv_k);
            const __m256d v_half_inv_k = _mm256_set1_pd(0.5 * inv_k);
            __m256d v_j  = v_j_init;
            __m256d v_ks = v_zero;
            for (; j + 4u <= k; j += 4u) {
                const __m256d v_dl = _mm256_sub_pd(_mm256_loadu_pd(tail_log + j), v_log_min);
                const __m256d v_x  = _mm256_mul_pd(v_neg_am1, v_dl);
                const __m256d v_xc = _mm256_min_pd(_mm256_max_pd(v_x, v_min_exp), v_zero);
                const __m256d v_ok = _mm256_cmp_pd(v_x, v_min_exp, _CMP_GT_OQ);

                const __m256d v_kf = _mm256_round_pd(_mm256_mul_pd(v_xc, v_inv_ln2),
                                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                __m256d v_r = _mm256_fnmadd_pd(v_kf, v_ln2_hi, v_xc);
                v_r = _mm256_fnmadd_pd(v_kf, v_ln2_lo, v_r);

                __m256d v_p = _mm256_fmadd_pd(v_c12, v_r, v_c11);
                v_p = _mm256_fmadd_pd(v_p, v_r, v_c10);
                v_p = _mm256_fmadd_pd(v_p, v_r, v_c9);
                v_p = _mm256_fmadd_pd(v_p, v_r, v_c8);
                v_p = _mm256_fmadd_pd(v_p, v_r, v_c7);
                v_p = _mm256_fmadd_pd(v_p, v_r, v_c6);
                v_p = _mm256_fmadd_pd(v_p, v_r, v_c5);
                v_p = _mm256_fmadd_pd(v_p, v_r, v_c4);
                v_p = _mm256_fmadd_pd(v_p, v_r, v_c3);
                v_p = _mm256_fmadd_pd(v_p, v_r, v_c2);
                v_p = _mm256_fmadd_pd(v_p, v_r, v_one);
                v_p = _mm256_fmadd_pd(v_p, v_r, v_one);

                const __m128i ki32  = _mm_add_epi32(_mm256_cvtpd_epi32(v_kf), v_bias_i32);
                const __m256d pow2k = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_cvtepi32_epi64(ki32), 52));
                const __m256d v_exp = _mm256_and_pd(_mm256_mul_pd(v_p, pow2k), v_ok);

                const __m256d v_mod  = _mm256_sub_pd(v_one, v_exp);
                const __m256d v_emp  = _mm256_fmadd_pd(v_j, v_inv_k, v_half_inv_k);
                const __m256d v_diff = _mm256_andnot_pd(v_sign_mask, _mm256_sub_pd(v_emp, v_mod));
                v_ks = _mm256_max_pd(v_ks, v_diff);
                v_j  = _mm256_add_pd(v_j, v_four);
            }
            const __m128d klo = _mm256_castpd256_pd128(v_ks);
            const __m128d khi = _mm256_extractf128_pd(v_ks, 1);
            const __m128d km2 = _mm_max_pd(klo, khi);
            ks_d = _mm_cvtsd_f64(_mm_max_sd(km2, _mm_unpackhi_pd(km2, km2)));
#endif
            for (; j < k; ++j) {
                const double emp_cdf = (static_cast<double>(j) + 0.5) * inv_k;
                const double mod_cdf = 1.0 - std::exp(neg_am1 * (tail_log[j] - log_lam_min));
                ks_d = std::max(ks_d, std::abs(emp_cdf - mod_cdf));
            }
            if (ks_d < best_ks) {
                best_ks    = ks_d;
                best_alpha = alpha_clamped;
                best_k     = k;
            }
        }

        out.hill_alpha  = best_alpha;
        out.ks_distance = std::isfinite(best_ks) ? best_ks : 1.0;
        out.tail_k      = static_cast<uint32_t>(best_k);

        // 3. Automatic Codec Classification:
        //    Low-alpha heavy-tailed OR low effective rank -> LowRankQaw (Gr-KFAC-QAWM / QAW1)
        //    High-alpha Marchenko-Pastur bulk AND high effective rank -> BulkLatticeTrellis
        const bool is_bulk = (out.hill_alpha > alpha_bulk_threshold) &&
                             (out.eff_rank_ratio > eff_rank_bulk_ratio);
        out.route = is_bulk ? HtsrCodecRoute::BulkLatticeTrellis : HtsrCodecRoute::LowRankQaw;

        // Smooth HT-SR spectral gamma in [0.05, 1.0] combining Hill alpha & eff_rank_ratio
        const double alpha_norm = std::clamp((out.hill_alpha - 1.5) / 5.0, 0.0, 1.0);
        out.spectral_gamma = std::clamp(0.55 * out.eff_rank_ratio + 0.45 * alpha_norm, 0.05, 1.0);
        out.recommended_bpw_scale = is_bulk
            ? std::clamp(1.15 + 0.35 * out.eff_rank_ratio, 1.15, 1.50)
            : std::clamp(0.65 + 0.55 * out.spectral_gamma, 0.65, 1.15);
        return out;
    }

    HtsrRouteDecision classify_from_singular_values(
        const std::vector<double>& S,
        uint32_t M = 0u,
        uint32_t N = 0u) const noexcept
    {
        std::vector<double> evals;
        evals.reserve(S.size());
        for (double s : S) {
            if (std::isfinite(s) && s > 0.0) evals.push_back(s * s);
        }
        const uint32_t full_rank = (M > 0u && N > 0u) ? std::min(M, N) : static_cast<uint32_t>(S.size());
        return classify_from_eigenvalues(evals, full_rank);
    }

    HtsrRouteDecision apply_to_profile(
        DynamicTensorProfile& profile,
        const std::vector<double>& S) const noexcept
    {
        const auto dec = classify_from_singular_values(S, profile.rows, profile.cols);
        profile.spectral_gamma = dec.spectral_gamma;
        return dec;
    }
};


// ============================================================================
// 5. Phase 1.3 / Bug #6: Full-Model Cross-Shard Denominator & Optional KG Prior
// ============================================================================
namespace dynamic_bpw_detail {

inline uint64_t parse_json_u64_key(const std::string& js, const char* key, uint64_t fallback = 0ULL) noexcept {
    if (js.empty() || !key) return fallback;
    const std::string needle = std::string("\"") + key + "\"";
    const size_t pos = js.find(needle);
    if (pos == std::string::npos) return fallback;
    const size_t colon = js.find(':', pos + needle.size());
    if (colon == std::string::npos) return fallback;
    size_t i = colon + 1u;
    while (i < js.size() && (js[i] == ' ' || js[i] == '\t' || js[i] == '\n' || js[i] == '\r')) ++i;
    if (i >= js.size() || js[i] < '0' || js[i] > '9') return fallback;
    uint64_t v = 0ULL;
    while (i < js.size() && js[i] >= '0' && js[i] <= '9') {
        v = v * 10ULL + static_cast<uint64_t>(js[i++] - '0');
    }
    return v;
}

inline bool str_ends_with(std::string_view s, std::string_view sfx) noexcept {
    return s.size() >= sfx.size() && s.compare(s.size() - sfx.size(), sfx.size(), sfx) == 0;
}

inline bool is_index_scale_helper(std::string_view n) noexcept {
    return str_ends_with(n, ".scale") || str_ends_with(n, "_scale") ||
           str_ends_with(n, "_scale_inv") || str_ends_with(n, ".weight_scale_inv") ||
           str_ends_with(n, "_scale_2");
}

inline bool is_index_off_vram_name(std::string_view n) noexcept {
    std::string lo;
    lo.reserve(n.size());
    for (char c : n) lo.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
    if (lo.find("engram") != std::string::npos) return true;
    if (lo.find("vision.") != std::string::npos || lo.find("mtp.") != std::string::npos) return false;
    return lo.find("embed_tokens") != std::string::npos ||
           lo.find("tok_embeddings") != std::string::npos ||
           lo.find("word_embeddings") != std::string::npos ||
           lo == "embed.weight" || lo == "model.embed.weight" ||
           lo == "text_model.embed.weight" || lo == "language_model.embed.weight" ||
           str_ends_with(lo, ".embed.weight") ||
           lo == "wte.weight" || lo == "transformer.wte.weight";
}

inline bool is_index_moe_weight_name(std::string_view n) noexcept {
    if (n.find("experts.") == std::string::npos) return false;
    return n.find(".w1.") != std::string::npos || n.find(".w2.") != std::string::npos ||
           n.find(".w3.") != std::string::npos || n.find("gate_proj") != std::string::npos ||
           n.find("up_proj") != std::string::npos || n.find("down_proj") != std::string::npos;
}

} // namespace dynamic_bpw_detail

struct ModelIndexVramStats {
    size_t   total_shards              = 0u;
    size_t   total_vram_tensors        = 0u;
    size_t   total_moe_tensors         = 0u;
    uint32_t inferred_layers           = 0u;
    uint64_t metadata_total_size       = 0ULL;
    uint64_t estimated_vram_fp16_bytes = 0ULL;
};

// Parse HuggingFace `model.safetensors.index.json` (or custom JSON with `total_vram_fp16_bytes`)
// alongside optional `config.json` to compute the full multi-shard VRAM FP16 denominator
// so DynamicBpwAllocator never misallocates when only 1-3 shards are staged on disk.
inline ModelIndexVramStats estimate_model_vram_fp16_from_index(
    const std::string& model_index_json,
    const std::string& config_json,
    uint64_t staged_vram_fp16_bytes,
    size_t staged_shard_count)
{
    ModelIndexVramStats st{};
    st.estimated_vram_fp16_bytes = staged_vram_fp16_bytes;
    if (model_index_json.empty()) return st;

    // 1. Direct explicit denominator override inside JSON (e.g. unit_schedule.json)
    const uint64_t explicit_vram = dynamic_bpw_detail::parse_json_u64_key(
        model_index_json, "total_vram_fp16_bytes", 0ULL);
    if (explicit_vram > 0ULL) {
        st.estimated_vram_fp16_bytes = std::max(explicit_vram, staged_vram_fp16_bytes);
        return st;
    }

    st.metadata_total_size = dynamic_bpw_detail::parse_json_u64_key(
        model_index_json, "total_size", 0ULL);

    // 2. Scan `"weight_map": { "tensor_name": "shard_file.safetensors", ... }`
    std::unordered_set<std::string> unique_shards;
    const size_t wm_pos = model_index_json.find("\"weight_map\"");
    if (wm_pos != std::string::npos) {
        const size_t brace_open = model_index_json.find('{', wm_pos);
        if (brace_open != std::string::npos) {
            size_t i = brace_open + 1u;
            const size_t len = model_index_json.size();
            auto read_json_str = [&](std::string& out) -> bool {
                out.clear();
                while (i < len && (model_index_json[i] == ' ' || model_index_json[i] == '\t' ||
                                   model_index_json[i] == '\n' || model_index_json[i] == '\r' ||
                                   model_index_json[i] == ',')) {
                    ++i;
                }
                if (i >= len || model_index_json[i] != '"') return false;
                ++i;
                const size_t start = i;
                while (i < len && model_index_json[i] != '"') {
                    if (model_index_json[i] == '\\' && i + 1u < len) i += 2u;
                    else ++i;
                }
                if (i >= len) return false;
                out.assign(model_index_json, start, i - start);
                ++i;
                return true;
            };

            std::string key_str, val_str;
            while (i < len) {
                while (i < len && (model_index_json[i] == ' ' || model_index_json[i] == '\t' ||
                                   model_index_json[i] == '\n' || model_index_json[i] == '\r' ||
                                   model_index_json[i] == ',')) {
                    ++i;
                }
                if (i >= len || model_index_json[i] == '}') break;
                if (!read_json_str(key_str)) break;
                while (i < len && model_index_json[i] != ':' && model_index_json[i] != '}') ++i;
                if (i >= len || model_index_json[i] != ':') break;
                ++i;
                if (!read_json_str(val_str)) break;

                unique_shards.insert(val_str);
                if (!dynamic_bpw_detail::is_index_scale_helper(key_str)) {
                    if (!dynamic_bpw_detail::is_index_off_vram_name(key_str)) {
                        st.total_vram_tensors++;
                        if (dynamic_bpw_detail::is_index_moe_weight_name(key_str)) {
                            st.total_moe_tensors++;
                        }
                    }
                    const size_t lp = key_str.find("layers.");
                    if (lp != std::string::npos) {
                        size_t p = lp + 7u;
                        if (p < key_str.size() && key_str[p] >= '0' && key_str[p] <= '9') {
                            uint32_t lidx = 0u;
                            while (p < key_str.size() && key_str[p] >= '0' && key_str[p] <= '9') {
                                lidx = lidx * 10u + static_cast<uint32_t>(key_str[p++] - '0');
                            }
                            st.inferred_layers = std::max<uint32_t>(st.inferred_layers, lidx + 1u);
                        }
                    }
                }
            }
        }
    }
    st.total_shards = unique_shards.size();

    // 3. Analytical full-model FP16 VRAM denominator when config.json dimensions are available
    uint64_t analytical_vram_fp16 = 0ULL;
    if (!config_json.empty()) {
        const uint64_t D = dynamic_bpw_detail::parse_json_u64_key(config_json, "hidden_size", 0ULL);
        const uint64_t V = dynamic_bpw_detail::parse_json_u64_key(config_json, "vocab_size", 0ULL);
        uint64_t L = dynamic_bpw_detail::parse_json_u64_key(config_json, "num_hidden_layers", 0ULL);
        if (L == 0ULL) L = st.inferred_layers;
        const uint64_t E = dynamic_bpw_detail::parse_json_u64_key(config_json, "n_routed_experts",
                           dynamic_bpw_detail::parse_json_u64_key(config_json, "num_local_experts", 0ULL));
        const uint64_t F_moe = dynamic_bpw_detail::parse_json_u64_key(config_json, "moe_intermediate_size", 0ULL);
        const uint64_t F_dense = dynamic_bpw_detail::parse_json_u64_key(config_json, "intermediate_size", D * 4ULL);

        if (D > 0ULL && L > 0ULL) {
            if (V > 0ULL) analytical_vram_fp16 += V * D * 2ULL; // lm_head
            if (st.total_moe_tensors > 0ULL && F_moe > 0ULL) {
                analytical_vram_fp16 += static_cast<uint64_t>(st.total_moe_tensors) * F_moe * D * 2ULL;
            } else if (E > 0ULL && F_moe > 0ULL) {
                analytical_vram_fp16 += L * E * 3ULL * F_moe * D * 2ULL;
            }
            const uint64_t per_layer_dense_elems = 4ULL * D * D + 3ULL * std::min<uint64_t>(F_dense, D * 4ULL) * D + E * D;
            analytical_vram_fp16 += L * per_layer_dense_elems * 2ULL;
        }
    }

    // 4. Shard-ratio scaling fallback when analytical config is absent
    uint64_t scaled_vram_fp16 = staged_vram_fp16_bytes;
    if (st.total_shards > staged_shard_count && staged_shard_count > 0u && staged_vram_fp16_bytes > 0ULL) {
        const double ratio = static_cast<double>(st.total_shards) / static_cast<double>(staged_shard_count);
        scaled_vram_fp16 = static_cast<uint64_t>(static_cast<double>(staged_vram_fp16_bytes) * ratio);
    }

    st.estimated_vram_fp16_bytes = std::max({staged_vram_fp16_bytes, analytical_vram_fp16, scaled_vram_fp16});
    return st;
}

// Optional --kg-prior loader: parses JSON `"key": multiplier` or `key=multiplier` / `key multiplier` lines
inline std::unordered_map<std::string, double> load_kg_prior_map(const std::string& path) {
    std::unordered_map<std::string, double> out;
    if (path.empty()) return out;
    std::ifstream ifs(path);
    if (!ifs) return out;

    std::string line;
    while (std::getline(ifs, line)) {
        std::string key;
        double val = 0.0;
        const size_t q1 = line.find('"');
        if (q1 != std::string::npos) {
            const size_t q2 = line.find('"', q1 + 1u);
            const size_t col = (q2 != std::string::npos) ? line.find(':', q2 + 1u) : std::string::npos;
            if (q2 != std::string::npos && col != std::string::npos) {
                key = line.substr(q1 + 1u, q2 - q1 - 1u);
                const char* num_s = line.c_str() + col + 1u;
                char* end_p = nullptr;
                val = std::strtod(num_s, &end_p);
                if (end_p != num_s && std::isfinite(val) && val > 0.0 && !key.empty()) {
                    out[key] = std::clamp(val, 0.5, 2.5);
                }
                continue;
            }
        }
        for (char& ch : line) {
            if (ch == '=' || ch == ',') ch = ' ';
        }
        std::istringstream iss(line);
        if (iss >> key >> val) {
            if (!key.empty() && key[0] != '#' && std::isfinite(val) && val > 0.0) {
                out[key] = std::clamp(val, 0.5, 2.5);
            }
        }
    }
    return out;
}

inline const char* canonical_role_key(TensorClass tc) noexcept {
    switch (tc) {
        case TensorClass::ExactNorm:   return "exact_norms";
        case TensorClass::RouterGate:  return "router_gate";
        case TensorClass::EmbedTokens: return "embed_tokens";
        case TensorClass::LmHead:      return "lm_head";
        case TensorClass::DenseAttn:   return "dense_attn";
        case TensorClass::SharedMlp:   return "shared_mlp";
        case TensorClass::RoutedMoE:   return "routed_moe";
        case TensorClass::Engram:      return "engram_slab";
        default:                       return "";
    }
}

// Apply optional KG structural sensitivity priors to DynamicTensorProfile::fisher_gain
inline size_t apply_kg_prior_to_profiles(
    std::vector<DynamicTensorProfile>& profiles,
    const std::unordered_map<std::string, double>& kg_prior) noexcept
{
    if (kg_prior.empty()) return 0u;
    size_t matched = 0u;
    for (auto& p : profiles) {
        auto it = kg_prior.find(p.name);
        if (it != kg_prior.end()) {
            p.fisher_gain *= std::clamp(it->second, 0.5, 2.5);
            ++matched;
            continue;
        }
        // Match canonical role name (e.g. "dense_attn", "shared_mlp", "routed_moe", "lm_head", "embed_tokens")
        const char* rkey = canonical_role_key(p.role);
        if (rkey && rkey[0] != '\0') {
            auto rit = kg_prior.find(rkey);
            if (rit != kg_prior.end()) {
                p.fisher_gain *= std::clamp(rit->second, 0.5, 2.5);
                ++matched;
                continue;
            }
        }
        size_t best_len = 0u;
        double best_mult = 1.0;
        for (const auto& kv : kg_prior) {
            if (kv.first.size() > best_len && p.name.find(kv.first) != std::string::npos) {
                best_len = kv.first.size();
                best_mult = kv.second;
            }
        }
        if (best_len > 0u) {
            p.fisher_gain *= std::clamp(best_mult, 0.5, 2.5);
            ++matched;
        }
    }
    return matched;
}

// ============================================================================
// 5. Rolling Pontryagin Bit-Bank + Live Discrete Lyapunov Drift Controller
//    & Per-Layer Adaptive MoE Topology Selector (KG v15 Closed-Loop Control)
// ============================================================================
struct AdaptiveMoeTopology {
    uint16_t clusters   = 4u;
    uint16_t basis_rank = 96u;
    double   est_basis_share = 0.0;
};

// Fast zero-allocation strided row-Gram singular-value decay probe:
// Estimates top-K singular values of a sampled [R x C] weight fingerprint via
// R x R Gram eigenvalues (power deflation) and feeds them directly into
// `estimate_spectral_gamma_from_svs()`.
inline double estimate_spectral_gamma_from_matrix_sample(
    const float* sample_rows, uint32_t R, uint32_t C, double* out_rms_energy = nullptr) noexcept
{
    if (!sample_rows || R < 2u || C < 2u) {
        if (out_rms_energy) *out_rms_energy = 1.0;
        return 0.5;
    }
    const uint32_t rs = std::min<uint32_t>(R, 24u);
    std::vector<double> G(static_cast<size_t>(rs) * rs, 0.0);
    double total_sq = 0.0;
    for (uint32_t i = 0u; i < rs; ++i) {
        const float* ri = sample_rows + static_cast<size_t>(i) * C;
        for (uint32_t j = i; j < rs; ++j) {
            const float* rj = sample_rows + static_cast<size_t>(j) * C;
            double acc = 0.0;
            for (uint32_t c = 0u; c < C; ++c) acc += static_cast<double>(ri[c]) * static_cast<double>(rj[c]);
            G[static_cast<size_t>(i) * rs + j] = acc;
            G[static_cast<size_t>(j) * rs + i] = acc;
            if (i == j) total_sq += acc;
        }
    }
    if (out_rms_energy) {
        *out_rms_energy = std::sqrt(std::max(1e-12, total_sq / static_cast<double>(static_cast<size_t>(rs) * C)));
    }
    if (total_sq <= 1e-18) return 0.5;

    // Extract top-min(rs, 12) singular values of sample via symmetric Hotelling deflation
    const uint32_t k_sv = std::min<uint32_t>(rs, 12u);
    std::vector<double> svs;
    svs.reserve(k_sv);
    std::vector<double> v(rs, 0.0), w(rs, 0.0);
    for (uint32_t k = 0u; k < k_sv; ++k) {
        for (uint32_t i = 0u; i < rs; ++i) v[i] = std::sin(static_cast<double>((k + 1u) * (i + 1u) * 7u));
        double norm = 0.0;
        for (double x : v) norm += x * x;
        norm = std::sqrt(std::max(1e-18, norm));
        for (double& x : v) x /= norm;

        double eig = 0.0;
        for (int it = 0; it < 14; ++it) {
            for (uint32_t i = 0u; i < rs; ++i) {
                double s = 0.0;
                const double* gi = G.data() + static_cast<size_t>(i) * rs;
                for (uint32_t j = 0u; j < rs; ++j) s += gi[j] * v[j];
                w[i] = s;
            }
            double wn = 0.0;
            eig = 0.0;
            for (uint32_t i = 0u; i < rs; ++i) { eig += v[i] * w[i]; wn += w[i] * w[i]; }
            wn = std::sqrt(std::max(1e-24, wn));
            if (wn <= 1e-18) break;
            for (uint32_t i = 0u; i < rs; ++i) v[i] = w[i] / wn;
        }
        if (eig <= 1e-18) break;
        svs.push_back(std::sqrt(eig));
        for (uint32_t i = 0u; i < rs; ++i) {
            for (uint32_t j = 0u; j < rs; ++j) {
                G[static_cast<size_t>(i) * rs + j] -= eig * v[i] * v[j];
            }
        }
    }
    return estimate_spectral_gamma_from_svs(svs);
}

// Per-layer Pareto-optimal MoE (C*, r_b*) selector driven by real byte budget,
// expert multiplicity E, dimensions (M, N), measured spectral_gamma, and live Lyapunov drift.
inline AdaptiveMoeTopology select_adaptive_moe_topology(
    uint32_t E,
    uint32_t M,
    uint32_t N,
    size_t pool_budget_bytes,
    double spectral_gamma,
    double lyapunov_lambda,
    uint16_t default_C = 4u,
    uint16_t default_rb = 96u) noexcept
{
    AdaptiveMoeTopology out{};
    if (E <= 1u || M == 0u || N == 0u) {
        out.clusters = 1u;
        out.basis_rank = static_cast<uint16_t>(std::min<uint32_t>(default_rb, std::min(M, N)));
        return out;
    }
    // Lock default MoE cluster cap to C = 4 (validated at 0.9745 OOS cosine)
    static constexpr uint32_t max_clusters = 4u;
    const uint16_t eff_default_C = (default_C == 0u)
        ? static_cast<uint16_t>(max_clusters)
        : static_cast<uint16_t>(std::min<uint32_t>(default_C, max_clusters));

    // Never inflate basis_rank above caller's tuned default_rb (prevents 256-rank core starvation & 5x slowdown!)
    const uint32_t max_rb = std::min<uint32_t>({std::min(M, N), std::max<uint32_t>(16u, default_rb), 128u});
    // Keep shared basis overhead strictly in [6%, 14%] of pool_budget_bytes so per-expert cores get rich rank!
    const double target_basis_frac = std::clamp(0.09 + 0.04 * (spectral_gamma - 0.5) + 0.02 * std::max(0.0, lyapunov_lambda * 10.0), 0.06, 0.14);
    const double max_basis_bytes = std::max(4096.0, static_cast<double>(pool_budget_bytes) * target_basis_frac);
    // Each basis vector at 2-bit E8 lattice costs ~N / 4 bytes + 16 B header
    const double bytes_per_basis_vec = std::max(32.0, static_cast<double>(N) * 0.25 + 16.0);
    const double total_basis_vecs_cap = max_basis_bytes / bytes_per_basis_vec;

    // Choose clusters C clamped to [1, min(E, 4)] (C = 4 validated at 0.9745 OOS cosine)
    uint16_t best_c = static_cast<uint16_t>(std::clamp<uint32_t>(eff_default_C, 1u, std::min<uint32_t>(E, 4u)));
    uint16_t best_rb = static_cast<uint16_t>(std::clamp<uint32_t>(default_rb, 16u, max_rb));

    double best_score = -1.0;
    const std::array<uint16_t, 3> cand_c = {1u, 2u, 4u};
    for (uint16_t c : cand_c) {
        if (c > E) continue;
        if (c > 4u) continue;
        if (c > std::max<uint16_t>(1u, default_C)) continue;
        if (E >= 64u && c == 1u && pool_budget_bytes >= 4ULL * 1024ULL * 1024ULL) continue;
        const uint32_t rb_fit = static_cast<uint32_t>(std::floor(total_basis_vecs_cap / static_cast<double>(c)));
        const uint16_t rb = static_cast<uint16_t>(std::clamp<uint32_t>((rb_fit / 8u) * 8u, 16u, max_rb));
        if (static_cast<double>(c) * rb * bytes_per_basis_vec > static_cast<double>(pool_budget_bytes) * 0.35) continue;
        // Effective subspace fidelity score balances cluster locality (log2(C)) and rank coverage (rb^(1 - 0.4*gamma))
        const double score = (1.0 + 0.22 * std::log2(static_cast<double>(c))) *
                             std::pow(static_cast<double>(rb), 0.72 + 0.20 * std::clamp(spectral_gamma, 0.1, 0.9));
        if (score > best_score) {
            best_score = score;
            best_c = c;
            best_rb = rb;
        }
    }
    out.clusters = best_c;
    out.basis_rank = best_rb;
    out.est_basis_share = (pool_budget_bytes > 0u)
        ? ((static_cast<double>(best_c) * best_rb * bytes_per_basis_vec) / static_cast<double>(pool_budget_bytes))
        : 0.0;
    return out;
}

struct PontryaginBitBank {
    int64_t  banked_bytes        = 0LL;    // Signed conservation ledger (>0 surplus, <0 overspend debt)
    uint64_t total_planned_bytes = 0ULL;
    uint64_t total_actual_bytes  = 0ULL;
    uint64_t vram_planned_bytes  = 0ULL;   // Strictly separated VRAM planned ledger
    uint64_t vram_actual_bytes   = 0ULL;   // Strictly separated VRAM actual ledger
    uint64_t ram_actual_bytes    = 0ULL;   // Strictly separated RAM actual ledger
    uint64_t nvme_actual_bytes   = 0ULL;   // Strictly separated NVMe actual ledger
    uint32_t layers_recorded     = 0u;
    double   prev_layer_drift    = 0.05;   // Previous layer relative drift e_{l-1}
    double   last_lyapunov_lambda = 0.0;   // ln(e_l / e_{l-1})
    double   last_oos_cos        = 0.990;
    double   ema_oos_cos         = 0.990;
    uint16_t last_moe_clusters   = 4u;     // Locked default C = 4 (0.9745 OOS cosine)
    uint16_t last_moe_basis_rank = 96u;

    // Pontryagin co-state budget adjustment:
    //   - Negative banked_bytes (VRAM debt): smoothly amortize delta_l = banked_bytes / max(4, N_rem)
    //     across remaining layers, tightening subsequent layer budgets until total VRAM drift <= +/- 2%.
    //   - Positive banked_bytes (VRAM surplus): reinforce hard / boundary / positive-Lyapunov layers.
    size_t request_layer_budget(
        uint32_t layer_idx,
        uint32_t total_layers,
        size_t base_budget_bytes) noexcept
    {
        if (banked_bytes < 0LL) {
            const int64_t N_rem = (total_layers > layer_idx)
                ? static_cast<int64_t>(total_layers - layer_idx)
                : 1LL;
            const int64_t delta_l = banked_bytes / std::max<int64_t>(4LL, N_rem);
            if (delta_l < 0LL) {
                const size_t max_cut = base_budget_bytes / 2u;
                const size_t cut = std::min<size_t>(static_cast<size_t>(-delta_l), max_cut);
                banked_bytes += static_cast<int64_t>(cut);
                return base_budget_bytes - cut;
            }
            return base_budget_bytes;
        }
        if (banked_bytes == 0LL) return base_budget_bytes;

        const bool is_boundary = dynamic_bpw_detail::is_boundary_layer(layer_idx, total_layers);
        const bool drift_spike = (last_lyapunov_lambda > 0.025) || (last_oos_cos < 0.986);
        if (!is_boundary && !drift_spike) return base_budget_bytes;

        const double pull_frac = drift_spike ? 0.30 : 0.18;
        const size_t max_add   = std::min<size_t>(
            static_cast<size_t>(static_cast<double>(banked_bytes) * pull_frac),
            base_budget_bytes / 3u);
        banked_bytes -= static_cast<int64_t>(max_add);
        return base_budget_bytes + max_add;
    }

    // Record layer outcome, update discrete Lyapunov exponent lambda_l, and conserve signed VRAM delta.
    // Clears Engine 8 SF-06: negative overspend debt is preserved in banked_bytes without zero-clamping.
    void record_layer_outcome(
        size_t planned_bytes,
        size_t actual_bytes,
        double mean_oos_cos,
        double rel_drift_e,
        size_t ram_bytes = 0u,
        size_t nvme_bytes = 0u) noexcept
    {
        total_planned_bytes += static_cast<uint64_t>(planned_bytes);
        total_actual_bytes  += static_cast<uint64_t>(actual_bytes);
        vram_planned_bytes  += static_cast<uint64_t>(planned_bytes);
        vram_actual_bytes   += static_cast<uint64_t>(actual_bytes);
        ram_actual_bytes    += static_cast<uint64_t>(ram_bytes);
        nvme_actual_bytes   += static_cast<uint64_t>(nvme_bytes);
        const int64_t delta = static_cast<int64_t>(planned_bytes) - static_cast<int64_t>(actual_bytes);
        banked_bytes += delta;

        const double e_cur  = std::clamp(std::isfinite(rel_drift_e) ? rel_drift_e : 0.05, 1e-5, 10.0);
        const double e_prev = std::clamp(prev_layer_drift, 1e-5, 10.0);
        if (layers_recorded > 0u) {
            last_lyapunov_lambda = std::log(e_cur / e_prev);
        } else {
            last_lyapunov_lambda = 0.0;
        }
        prev_layer_drift = e_cur;
        if (std::isfinite(mean_oos_cos) && mean_oos_cos > 0.0) {
            last_oos_cos = mean_oos_cos;
            ema_oos_cos  = (layers_recorded == 0u) ? mean_oos_cos : (0.7 * ema_oos_cos + 0.3 * mean_oos_cos);
        }
        ++layers_recorded;
    }

    bool load_from_file(const std::string& path) {
        if (path.empty()) return false;
        std::ifstream ifs(path);
        if (!ifs.is_open()) return false;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string s = oss.str();
        auto get_num = [&](const std::string& k, double def) -> double {
            const size_t p = s.find("\"" + k + "\"");
            if (p == std::string::npos) return def;
            const size_t c = s.find(':', p + k.size() + 2u);
            if (c == std::string::npos) return def;
            char* ep = nullptr;
            const double v = std::strtod(s.c_str() + c + 1u, &ep);
            return (ep != s.c_str() + c + 1u && std::isfinite(v)) ? v : def;
        };
        banked_bytes         = static_cast<int64_t>(get_num("banked_bytes", 0.0));
        total_planned_bytes  = static_cast<uint64_t>(std::max(0.0, get_num("total_planned_bytes", 0.0)));
        total_actual_bytes   = static_cast<uint64_t>(std::max(0.0, get_num("total_actual_bytes", 0.0)));
        vram_planned_bytes   = static_cast<uint64_t>(std::max(0.0, get_num("vram_planned_bytes", static_cast<double>(total_planned_bytes))));
        vram_actual_bytes    = static_cast<uint64_t>(std::max(0.0, get_num("vram_actual_bytes", static_cast<double>(total_actual_bytes))));
        ram_actual_bytes     = static_cast<uint64_t>(std::max(0.0, get_num("ram_actual_bytes", 0.0)));
        nvme_actual_bytes    = static_cast<uint64_t>(std::max(0.0, get_num("nvme_actual_bytes", 0.0)));
        layers_recorded      = static_cast<uint32_t>(std::max(0.0, get_num("layers_recorded", 0.0)));
        prev_layer_drift     = get_num("prev_layer_drift", 0.05);
        last_lyapunov_lambda = get_num("last_lyapunov_lambda", 0.0);
        last_oos_cos         = get_num("last_oos_cos", 0.990);
        ema_oos_cos          = get_num("ema_oos_cos", 0.990);
        last_moe_clusters    = static_cast<uint16_t>(std::clamp(get_num("last_moe_clusters", 4.0), 1.0, 4.0));
        last_moe_basis_rank  = static_cast<uint16_t>(std::max(16.0, get_num("last_moe_basis_rank", 96.0)));
        return true;
    }

    bool save_to_file(const std::string& path) const {
        if (path.empty()) return false;
        std::ofstream ofs(path, std::ios::trunc);
        if (!ofs.is_open()) return false;
        ofs << "{\n"
            << "  \"schema\": \"spectral-pontryagin-ledger-v16\",\n"
            << "  \"banked_bytes\": " << banked_bytes << ",\n"
            << "  \"total_planned_bytes\": " << total_planned_bytes << ",\n"
            << "  \"total_actual_bytes\": " << total_actual_bytes << ",\n"
            << "  \"vram_planned_bytes\": " << vram_planned_bytes << ",\n"
            << "  \"vram_actual_bytes\": " << vram_actual_bytes << ",\n"
            << "  \"ram_actual_bytes\": " << ram_actual_bytes << ",\n"
            << "  \"nvme_actual_bytes\": " << nvme_actual_bytes << ",\n"
            << "  \"layers_recorded\": " << layers_recorded << ",\n"
            << "  \"prev_layer_drift\": " << prev_layer_drift << ",\n"
            << "  \"last_lyapunov_lambda\": " << last_lyapunov_lambda << ",\n"
            << "  \"last_oos_cos\": " << last_oos_cos << ",\n"
            << "  \"ema_oos_cos\": " << ema_oos_cos << ",\n"
            << "  \"last_moe_clusters\": " << last_moe_clusters << ",\n"
            << "  \"last_moe_basis_rank\": " << last_moe_basis_rank << "\n"
            << "}\n";
        return true;
    }
};

// ============================================================================
// 6. Wave A2 (v19.0): Quality-Driven (Distortion-First) Lagrangian R-D Allocator
// ============================================================================
struct QualityFloorSpec {
    double dense_attn_min_oos_cos  = 0.968;
    double shared_mlp_min_oos_cos  = 0.968;
    double routed_moe_zipf_oos_cos = 0.880;
    double lm_head_min_oos_cos     = 0.985;
    double lm_head_max_oos_kl      = 0.005;
    double tail_kappa              = 1.35;
    double soft_vram_advisory_mb   = 0.0; // 0 = pure quality-driven, no hard VRAM cap starvation
};

// Distortion-First Lagrangian R-D Allocator (`--quality-driven`):
// Solves independent per-role Lagrange multipliers log2(mu_r) via 48-step bisection
// so each role meets its distortion floor D_max,r = 1 - tau_r^2 without any cross-role
// cannibalization (routed_moe can never starve dense_attn, shared_mlp, or lm_head).
inline DynamicBpwPlan solve_quality_driven_bpw_allocation(
    const std::vector<DynamicTensorProfile>& profiles,
    const QualityFloorSpec& floors = {},
    const std::unordered_map<std::string, double>* opt_empirical_c_corr = nullptr)
{
    DynamicBpwPlan plan;
    plan.quality_driven = true;
    const size_t N = profiles.size();
    plan.allocations.resize(N);

    std::vector<size_t> lm_head_indices;
    std::vector<size_t> dense_attn_indices;
    std::vector<size_t> shared_mlp_indices;
    std::vector<size_t> routed_moe_indices;

    // Pass 1: Fixed-floor & off-VRAM tiers (ExactNorm, RouterGate, EmbedTokens, Engram)
    for (size_t i = 0u; i < N; ++i) {
        const auto& p = profiles[i];
        auto& a = plan.allocations[i];
        const size_t elems = p.num_elements();
        plan.total_raw_fp16_bytes += p.effective_fp16_bytes();

        a.name      = p.name;
        a.layer_idx = p.layer_idx;
        a.role      = p.role;

        switch (p.role) {
            case TensorClass::ExactNorm: {
                a.tier            = PlacementTier::VRAM_MALL_HOT;
                a.placement_tier  = a.tier;
                a.target_bpw      = 32.0;
                a.allocated_bytes = elems * 4u; // Lossless FP32
                a.budget_bytes    = a.allocated_bytes;
                a.priority_weight = 1e6;
                a.floor_protected = true;
                break;
            }
            case TensorClass::RouterGate: {
                a.tier            = (elems <= 262144u) ? PlacementTier::VRAM_MALL_HOT : PlacementTier::VRAM_SLAB;
                a.placement_tier  = a.tier;
                a.target_bpw      = 8.0;
                a.allocated_bytes = elems; // Lossless FP8/INT8 routing
                a.budget_bytes    = a.allocated_bytes;
                a.priority_weight = 1e5;
                a.floor_protected = true;
                break;
            }
            case TensorClass::EmbedTokens: {
                a.tier            = PlacementTier::DDR4_PINNED; // 0 B VRAM
                a.placement_tier  = a.tier;
                const double g    = std::clamp(std::isfinite(p.spectral_gamma) ? p.spectral_gamma : 0.5, 0.05, 1.0);
                a.target_bpw      = std::clamp(2.0 + 2.0 * g, 2.0, 4.0);
                a.allocated_bytes = dynamic_bpw_detail::bytes_for_bpw(elems, a.target_bpw);
                a.budget_bytes    = a.allocated_bytes;
                a.priority_weight = 1e4 * dynamic_bpw_detail::gamma_priority_factor(g);
                a.floor_protected = true;
                break;
            }
            case TensorClass::Engram: {
                a.tier            = PlacementTier::NVME_URING_SLAB; // 0 B VRAM
                a.placement_tier  = a.tier;
                const double g    = std::clamp(std::isfinite(p.spectral_gamma) ? p.spectral_gamma : 0.5, 0.05, 1.0);
                a.target_bpw      = std::clamp(0.5 + 1.5 * g, 0.5, 2.0);
                a.allocated_bytes = dynamic_bpw_detail::bytes_for_bpw(elems, a.target_bpw);
                a.budget_bytes    = a.allocated_bytes;
                a.priority_weight = compute_f1_active_aero_slip(g, p.fisher_gain, p.wyner_ziv_mi_ratio);
                a.floor_protected = false;
                break;
            }
            case TensorClass::LmHead: {
                a.tier            = PlacementTier::VRAM_SLAB;
                a.placement_tier  = a.tier;
                a.floor_protected = true;
                lm_head_indices.push_back(i);
                break;
            }
            case TensorClass::DenseAttn: {
                a.tier           = PlacementTier::VRAM_SLAB;
                a.placement_tier = a.tier;
                dense_attn_indices.push_back(i);
                break;
            }
            case TensorClass::SharedMlp: {
                a.tier           = PlacementTier::VRAM_SLAB;
                a.placement_tier = a.tier;
                shared_mlp_indices.push_back(i);
                break;
            }
            case TensorClass::RoutedMoE: {
                a.tier           = PlacementTier::VRAM_SLAB;
                a.placement_tier = a.tier;
                routed_moe_indices.push_back(i);
                break;
            }
        }
    }

    const double tail_kappa = std::clamp(
        std::isfinite(floors.tail_kappa) ? floors.tail_kappa : 1.35, 1.0, 4.0);
    const double ln2 = 0.693147180559945309417;

    // Helper: Solve independent per-role Lagrange multiplier log2(mu_r) via 48-step bisection
    // Minimizes sum_i N_i * b_i  s.t.  sum_i w_{r,i} * c_i * 2^(-eta_i * b_i) <= D_max,r
    // with per-tensor tail floor b_floor,i = clamp((1/eta_i)*log2(c_i / (tail_kappa * D_max,r)), b_min, b_max).
    auto solve_role_bucket = [&](
        const std::vector<size_t>& indices,
        double tau_oos_cos,
        double b_min_role,
        double b_max_role,
        double base_c_scale,
        bool   is_moe_role,
        bool   mark_protected)
    {
        if (indices.empty()) return;
        const size_t K = indices.size();
        const double tau = std::clamp(std::isfinite(tau_oos_cos) ? tau_oos_cos : 0.968, 0.50, 0.9999);
        const double d_max_role = std::max(1e-6, 1.0 - tau * tau);

        std::vector<double> elems_d(K, 1.0);
        std::vector<double> eta(K, 1.7);
        std::vector<double> c_coeff(K, 1.0);
        std::vector<double> w_role(K, 1.0);
        std::vector<double> b_floor(K, b_min_role);

        double w_sum = 0.0;
        for (size_t k = 0u; k < K; ++k) {
            const auto& p = profiles[indices[k]];
            const size_t el = std::max<size_t>(1u, p.num_elements());
            elems_d[k] = static_cast<double>(el);

            const double g  = std::clamp(std::isfinite(p.spectral_gamma) ? p.spectral_gamma : 0.5, 0.05, 1.0);
            const double mi = std::clamp(std::isfinite(p.wyner_ziv_mi_ratio) ? p.wyner_ziv_mi_ratio : 0.0, 0.0, 0.92);
            const double rf = std::max(0.0, std::isfinite(p.routing_freq) ? p.routing_freq : 1.0);
            const double aero_slip = compute_f1_active_aero_slip(g, p.fisher_gain, mi);
            const bool boundary = dynamic_bpw_detail::is_boundary_layer(p.layer_idx, p.total_layers);
            const double b_boost = boundary ? 1.25 : 1.0;

            if (is_moe_role) {
                eta[k] = std::clamp(1.85 - 0.50 * g + 0.45 * mi, 1.10, 2.40);
                c_coeff[k] = base_c_scale * aero_slip * b_boost * std::pow(rf + 0.002, 0.35);
                w_role[k]  = std::pow(rf + 0.002, 0.65) * aero_slip * std::sqrt(elems_d[k]);
            } else {
                eta[k] = std::clamp(2.00 - 0.55 * g + 0.35 * mi, 1.15, 2.35);
                c_coeff[k] = base_c_scale * aero_slip * b_boost;
                w_role[k]  = aero_slip * elems_d[k];
            }

            if (opt_empirical_c_corr != nullptr && !opt_empirical_c_corr->empty()) {
                auto it = opt_empirical_c_corr->find(p.name);
                if (it != opt_empirical_c_corr->end() && std::isfinite(it->second) && it->second > 0.0) {
                    c_coeff[k] *= std::clamp(it->second, 0.10, 10.0);
                }
            }
            c_coeff[k] = std::max(1e-6, c_coeff[k]);
            w_role[k]  = std::max(1e-12, w_role[k]);
            w_sum += w_role[k];

            const double tail_target = std::max(1e-6, tail_kappa * d_max_role);
            const double raw_floor = (c_coeff[k] > tail_target)
                ? (std::log2(c_coeff[k] / tail_target) / eta[k])
                : b_min_role;
            b_floor[k] = std::clamp(raw_floor, b_min_role, b_max_role);
        }

        const double inv_w_sum = (w_sum > 1e-30) ? (1.0 / w_sum) : (1.0 / static_cast<double>(K));
        for (size_t k = 0u; k < K; ++k) w_role[k] *= inv_w_sum;

        // Precompute log2(w_{r,k} * c_k * eta_k * ln2 / N_k) and bracket log2(mu_r)
        std::vector<double> log2_term(K, 0.0);
        double lo =  1e9;
        double hi = -1e9;
        for (size_t k = 0u; k < K; ++k) {
            const double term = std::max(1e-30, (w_role[k] * c_coeff[k] * eta[k] * ln2) / elems_d[k]);
            log2_term[k] = std::log2(term);
            lo = std::min(lo, eta[k] * b_floor[k] - log2_term[k] - 2.0);
            hi = std::max(hi, eta[k] * b_max_role - log2_term[k] + 2.0);
        }

        // 48-step bisection on log2(mu_r): larger log2_mu -> larger b_k -> strictly lower distortion D_r
        for (int iter = 0; iter < 48; ++iter) {
            const double mid = 0.5 * (lo + hi);
            double dist_sum = 0.0;
            for (size_t k = 0u; k < K; ++k) {
                const double bk = std::clamp((mid + log2_term[k]) / eta[k], b_floor[k], b_max_role);
                dist_sum += w_role[k] * c_coeff[k] * std::exp2(-eta[k] * bk);
            }
            if (dist_sum > d_max_role) {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        const double opt_log2_mu = hi;
        for (size_t k = 0u; k < K; ++k) {
            const size_t idx = indices[k];
            const auto& p = profiles[idx];
            auto& a = plan.allocations[idx];
            const double bk = std::clamp((opt_log2_mu + log2_term[k]) / eta[k], b_floor[k], b_max_role);
            a.target_bpw      = bk;
            a.allocated_bytes = dynamic_bpw_detail::bytes_for_bpw(p.num_elements(), bk);
            a.budget_bytes    = a.allocated_bytes;
            a.priority_weight = w_role[k] * 1e4;
            a.floor_protected = mark_protected || dynamic_bpw_detail::is_boundary_layer(p.layer_idx, p.total_layers);
        }
    };

    // Pass 2: Solve each role independently — zero cross-role cannibalization!
    // KL guard tightens lm_head floor when lm_head_max_oos_kl is very strict (< 0.005)
    const double lm_kl_tau = std::sqrt(std::clamp(1.0 - 2.0 * std::max(1e-5, floors.lm_head_max_oos_kl), 0.5, 0.9999));
    const double lm_eff_tau = std::max(floors.lm_head_min_oos_cos, std::min(0.995, lm_kl_tau));
    solve_role_bucket(lm_head_indices,    lm_eff_tau,                     1.50, 4.25, 1.05, false, true);
    solve_role_bucket(dense_attn_indices, floors.dense_attn_min_oos_cos,  1.50, 4.25, 1.15, false, true);
    solve_role_bucket(shared_mlp_indices, floors.shared_mlp_min_oos_cos,  1.50, 4.25, 1.10, false, true);
    solve_role_bucket(routed_moe_indices, floors.routed_moe_zipf_oos_cos, 0.008, 4.00, 0.72, true,  false);

    // Pass 2.5: Strict, quality-preserving water-filling scale-down when soft_vram_advisory_mb > 0
    // and current VRAM usage exceeds soft_cap_bytes. Preserves ExactNorm and RouterGate lossless.
    // When soft_vram_advisory_mb <= 0.0, this pass is completely skipped (unbounded quality-driven mode).
    const size_t soft_cap_bytes =
        (std::isfinite(floors.soft_vram_advisory_mb) && floors.soft_vram_advisory_mb > 0.0)
        ? static_cast<size_t>(floors.soft_vram_advisory_mb * 1024.0 * 1024.0)
        : 0u;
    if (soft_cap_bytes > 0u) {
        size_t cur_vram_bytes = 0u;
        for (size_t i = 0u; i < N; ++i) {
            if (is_vram_tier(plan.allocations[i].tier)) {
                cur_vram_bytes += plan.allocations[i].allocated_bytes;
            }
        }

        if (cur_vram_bytes > soft_cap_bytes) {
            auto waterfill_scale_down_group = [&](
                const std::vector<size_t>& group,
                double b_floor_min,
                bool is_moe_group,
                bool mark_lm_scaled)
            {
                if (cur_vram_bytes <= soft_cap_bytes || group.empty()) return;
                const size_t excess = cur_vram_bytes - soft_cap_bytes;
                const size_t K = group.size();

                std::vector<size_t> g_elems(K, 0u);
                std::vector<double> g_weights(K, 1.0);
                std::vector<double> g_bmin(K, 0.0);
                std::vector<double> g_bmax(K, 0.0);
                std::vector<size_t> prev_bytes(K, 0u);
                std::vector<size_t> floor_bytes(K, 0u);

                size_t group_cur_bytes   = 0u;
                size_t group_floor_bytes = 0u;

                for (size_t k = 0u; k < K; ++k) {
                    const size_t idx = group[k];
                    const auto& p = profiles[idx];
                    const auto& a = plan.allocations[idx];
                    g_elems[k]    = p.num_elements();
                    prev_bytes[k] = a.allocated_bytes;
                    g_bmax[k]     = a.target_bpw;
                    g_bmin[k]     = std::min(a.target_bpw, b_floor_min);

                    size_t fb = (g_bmin[k] > 0.0)
                        ? dynamic_bpw_detail::bytes_for_bpw(g_elems[k], g_bmin[k])
                        : ((g_elems[k] > 0u) ? 1u : 0u);
                    if (fb > prev_bytes[k]) fb = prev_bytes[k];
                    floor_bytes[k] = fb;

                    const double aero = compute_f1_active_aero_slip(
                        p.spectral_gamma, p.fisher_gain, p.wyner_ziv_mi_ratio);
                    const bool boundary = dynamic_bpw_detail::is_boundary_layer(p.layer_idx, p.total_layers);
                    const double b_boost = boundary ? 2.25 : 1.0;
                    if (is_moe_group) {
                        const double rf = std::max(0.0, std::isfinite(p.routing_freq) ? p.routing_freq : 0.0);
                        g_weights[k] = std::max(1e-12, aero * std::pow(rf + 0.002, 0.65) * b_boost);
                    } else {
                        g_weights[k] = std::max(1e-12, aero * b_boost);
                    }

                    group_cur_bytes   += prev_bytes[k];
                    group_floor_bytes += floor_bytes[k];
                }

                const size_t reclaimable = (group_cur_bytes > group_floor_bytes)
                    ? (group_cur_bytes - group_floor_bytes)
                    : 0u;
                if (reclaimable == 0u) return;

                size_t new_group_bytes = 0u;
                if (reclaimable <= excess) {
                    for (size_t k = 0u; k < K; ++k) {
                        auto& a = plan.allocations[group[k]];
                        a.allocated_bytes = floor_bytes[k];
                        a.budget_bytes    = floor_bytes[k];
                        a.target_bpw      = (g_elems[k] > 0u)
                            ? std::min(g_bmax[k], static_cast<double>(floor_bytes[k]) * 8.0 / static_cast<double>(g_elems[k]))
                            : 0.0;
                        new_group_bytes += floor_bytes[k];
                    }
                } else {
                    const size_t group_target_bytes = group_cur_bytes - excess;
                    const auto new_bpw = dynamic_bpw_detail::solve_convex_rd_bpw(
                        g_elems, g_weights, g_bmin, g_bmax, group_target_bytes);

                    for (size_t k = 0u; k < K; ++k) {
                        auto& a = plan.allocations[group[k]];
                        const size_t raw_b = (new_bpw[k] > 0.0)
                            ? dynamic_bpw_detail::bytes_for_bpw(g_elems[k], new_bpw[k])
                            : floor_bytes[k];
                        const size_t nb = std::clamp(raw_b, floor_bytes[k], prev_bytes[k]);
                        a.allocated_bytes = nb;
                        a.budget_bytes    = nb;
                        a.target_bpw      = (g_elems[k] > 0u)
                            ? std::min(g_bmax[k], static_cast<double>(nb) * 8.0 / static_cast<double>(g_elems[k]))
                            : 0.0;
                        new_group_bytes += nb;
                    }

                    // Exact-byte rounding trim so ceiling quantization never overshoots group_target_bytes
                    if (new_group_bytes > group_target_bytes) {
                        size_t over = new_group_bytes - group_target_bytes;
                        std::vector<size_t> order(K);
                        std::iota(order.begin(), order.end(), 0u);
                        std::sort(order.begin(), order.end(), [&](size_t a_i, size_t b_i) {
                            if (g_weights[a_i] != g_weights[b_i]) return g_weights[a_i] < g_weights[b_i];
                            return a_i < b_i;
                        });
                        for (size_t oi = 0u; oi < K && over > 0u; ++oi) {
                            const size_t k = order[oi];
                            auto& a = plan.allocations[group[k]];
                            if (a.allocated_bytes > floor_bytes[k]) {
                                const size_t trim = std::min(over, a.allocated_bytes - floor_bytes[k]);
                                a.allocated_bytes -= trim;
                                a.budget_bytes     = a.allocated_bytes;
                                a.target_bpw       = (g_elems[k] > 0u)
                                    ? (static_cast<double>(a.allocated_bytes) * 8.0 / static_cast<double>(g_elems[k]))
                                    : 0.0;
                                new_group_bytes -= trim;
                                over            -= trim;
                            }
                        }
                    }
                }

                if (new_group_bytes < group_cur_bytes) {
                    cur_vram_bytes -= (group_cur_bytes - new_group_bytes);
                    if (mark_lm_scaled) {
                        plan.lm_head_scaled_by_budget = true;
                    }
                }
            };

            std::vector<size_t> dense_combined_indices;
            dense_combined_indices.reserve(dense_attn_indices.size() + shared_mlp_indices.size());
            dense_combined_indices.insert(dense_combined_indices.end(), dense_attn_indices.begin(), dense_attn_indices.end());
            dense_combined_indices.insert(dense_combined_indices.end(), shared_mlp_indices.begin(), shared_mlp_indices.end());

            // Stage 1a: RoutedMoE water-filling scale-down to Target-A coherent floor (0.026 bpw ~ 42 MiB/L)
            waterfill_scale_down_group(routed_moe_indices, 0.026, true, false);
            // Stage 1b: DenseAttn / SharedMlp water-filling scale-down to 1.75 bpw floor (~35 MiB/L)
            waterfill_scale_down_group(dense_combined_indices, 1.75, false, false);
            // Stage 2a: RoutedMoE deeper water-filling scale-down to Target-B floor (0.008 bpw ~ 13 MiB/L)
            waterfill_scale_down_group(routed_moe_indices, 0.008, true, false);
            // Stage 2b: DenseAttn / SharedMlp deeper scale-down to 1.25 bpw floor (~25 MiB/L)
            waterfill_scale_down_group(dense_combined_indices, 1.25, false, false);
            // Stage 3: LmHead water-filling scale-down to 2.25 bpw floor
            waterfill_scale_down_group(lm_head_indices, 2.25, false, true);

            // Stage 4 (emergency hard-cap fallback only if soft_cap_bytes < Stage 1-3 floor sum;
            // ExactNorm & RouterGate remain strictly lossless)
            if (cur_vram_bytes > soft_cap_bytes) {
                waterfill_scale_down_group(routed_moe_indices, 0.0, true, false);
            }
            if (cur_vram_bytes > soft_cap_bytes) {
                waterfill_scale_down_group(dense_combined_indices, 0.0, false, false);
            }
            if (cur_vram_bytes > soft_cap_bytes) {
                waterfill_scale_down_group(lm_head_indices, 0.0, false, true);
            }
        }
    }

    // Pass 3: Finalize compression ratios and honest tier totals
    for (size_t i = 0u; i < N; ++i) {
        auto& a = plan.allocations[i];
        a.placement_tier = a.tier;
        a.budget_bytes   = a.allocated_bytes;
        const size_t fp16_b = profiles[i].effective_fp16_bytes();
        a.compression_ratio_vs_fp16 = (a.allocated_bytes > 0u)
            ? (static_cast<double>(fp16_b) / static_cast<double>(a.allocated_bytes))
            : 0.0;
        if (is_vram_tier(a.tier)) {
            plan.total_vram_used_bytes += a.allocated_bytes;
        } else if (a.tier == PlacementTier::DDR4_PINNED) {
            plan.total_dram_used_bytes += a.allocated_bytes;
        } else {
            plan.total_nvme_used_bytes += a.allocated_bytes;
        }
    }

    plan.total_vram_planned_bytes = plan.total_vram_used_bytes;
    plan.vram_budget_bytes = (floors.soft_vram_advisory_mb > 0.0)
        ? static_cast<size_t>(floors.soft_vram_advisory_mb * 1024.0 * 1024.0)
        : plan.total_vram_planned_bytes;

    const size_t total_all_bytes = plan.total_vram_used_bytes +
                                   plan.total_dram_used_bytes +
                                   plan.total_nvme_used_bytes;
    plan.overall_vram_ratio = (plan.total_vram_used_bytes > 0u)
        ? (static_cast<double>(plan.total_raw_fp16_bytes) / static_cast<double>(plan.total_vram_used_bytes))
        : 0.0;
    plan.overall_total_ratio = (total_all_bytes > 0u)
        ? (static_cast<double>(plan.total_raw_fp16_bytes) / static_cast<double>(total_all_bytes))
        : 0.0;
    return plan;
}

// ============================================================================
// 7. Wave A2 (v19.0): Closed-Loop Predictive Pontryagin-CBF Lyapunov Controller
// ============================================================================
enum class LyapunovEscalationRegime : uint8_t {
    Regime0_Contractive    = 0u,
    Regime1_NeutralWatch   = 1u,
    Regime2_BarrierBreach  = 2u,
    Regime3_CriticalEscape = 3u
};

struct CbfControlAction {
    LyapunovEscalationRegime regime                = LyapunovEscalationRegime::Regime0_Contractive;
    double                   next_bpw_boost        = 0.0;
    uint16_t                 moe_rank_boost        = 0u;
    uint32_t                 onq_healer_steps      = 0u;
    bool                     enable_lb2_compete    = false;
    bool                     escalate_mxfp4        = false;
    bool                     enable_usla_cayley    = false;
    double                   e_l                   = 0.05;
    double                   kappa_l               = 0.96;
    double                   lyapunov_lambda       = 0.0;
    double                   gamma_cbf             = 0.04;
    double                   lambda_max_bound      = -0.020410997260127585; // 0.5 * ln(1 - 0.04)
    double                   barrier_h_val         = 0.06;
    double                   e_safe_next_max       = 0.04898979485566356;
    size_t                   adjusted_budget_bytes = 0u;
};

struct PontryaginCbfControllerV19 {
    PontryaginBitBank        bank{};
    double                   gamma_cbf   = 0.04; // Discrete-time CBF rate => lambda_max <= 0.5*ln(1 - 0.04) = -0.02041 < 0
    double                   e_max       = 0.25; // Safe drift boundary h(e_l) = e_max^2 - e_l^2 >= 0
    double                   e_l         = 0.05; // Current normalized drift
    double                   kappa_l     = 0.96; // Current local Jacobian estimate e_l / e_{l-1}
    LyapunovEscalationRegime last_regime = LyapunovEscalationRegime::Regime0_Contractive;

    double lambda_max_bound() const noexcept {
        const double g = std::clamp(std::isfinite(gamma_cbf) ? gamma_cbf : 0.04, 1e-4, 0.95);
        return 0.5 * std::log(1.0 - g);
    }

    // Discrete-Time Lyapunov Control Barrier Function filter integrated with PontryaginBitBank.
    // Preserves exact signed negative-debt conservation (SF-06 / M12): NEVER clamps negative
    // deficits in `target_bank.banked_bytes` to 0LL.
    CbfControlAction apply_lyapunov_cbf_filter(
        PontryaginBitBank& target_bank,
        uint32_t layer_idx,
        uint32_t total_layers,
        size_t base_budget_bytes,
        double observed_drift_e,
        double observed_oos_cos = 0.985) noexcept
    {
        CbfControlAction act{};
        const double g_cbf = std::clamp(std::isfinite(gamma_cbf) ? gamma_cbf : 0.04, 1e-4, 0.95);
        const double contractive_ratio = std::sqrt(1.0 - g_cbf);
        const double e_cur  = std::clamp(std::isfinite(observed_drift_e) ? observed_drift_e : e_l, 1e-5, 10.0);
        const double e_prev = std::clamp(target_bank.prev_layer_drift, 1e-5, 10.0);
        const double k_loc  = e_cur / e_prev;
        const double lam_l  = (target_bank.layers_recorded > 0u) ? std::log(k_loc) : target_bank.last_lyapunov_lambda;
        const double h_val  = e_max * e_max - e_cur * e_cur;

        e_l     = e_cur;
        kappa_l = k_loc;

        act.e_l              = e_cur;
        act.kappa_l          = k_loc;
        act.lyapunov_lambda  = lam_l;
        act.gamma_cbf        = g_cbf;
        act.lambda_max_bound = 0.5 * std::log(1.0 - g_cbf);
        act.barrier_h_val    = h_val;
        act.e_safe_next_max  = contractive_ratio * e_cur;

        // Drift-to-Codec Escalation Ladder (Regimes 0..3)
        if (lam_l > 0.05 || e_cur > 0.22 || h_val < 0.0) {
            act.regime             = LyapunovEscalationRegime::Regime3_CriticalEscape;
            const double excess    = std::max(0.0, e_cur - act.e_safe_next_max);
            act.next_bpw_boost     = std::max(0.75, 0.75 + 4.0 * excess);
            act.moe_rank_boost     = 32u;
            act.onq_healer_steps   = 32u;
            act.enable_lb2_compete = true;
            act.escalate_mxfp4     = true;
            act.enable_usla_cayley = true;
        } else if (lam_l > 0.01 || e_cur > 0.14 || (k_loc >= contractive_ratio && observed_oos_cos < 0.968)) {
            act.regime             = LyapunovEscalationRegime::Regime2_BarrierBreach;
            act.next_bpw_boost     = 0.50;
            act.moe_rank_boost     = 32u;
            act.onq_healer_steps   = 16u;
            act.enable_lb2_compete = true;
            act.escalate_mxfp4     = true;
            act.enable_usla_cayley = (k_loc >= contractive_ratio);
        } else if (lam_l > -0.01 || e_cur > 0.08) {
            act.regime             = LyapunovEscalationRegime::Regime1_NeutralWatch;
            act.next_bpw_boost     = 0.25;
            act.moe_rank_boost     = 16u;
            act.onq_healer_steps   = 0u;
            act.enable_lb2_compete = true;
            act.escalate_mxfp4     = false;
            act.enable_usla_cayley = false;
        } else {
            act.regime             = LyapunovEscalationRegime::Regime0_Contractive;
            act.next_bpw_boost     = 0.0;
            act.moe_rank_boost     = 0u;
            act.onq_healer_steps   = 0u;
            act.enable_lb2_compete = false;
            act.escalate_mxfp4     = false;
            act.enable_usla_cayley = false;
        }
        last_regime = act.regime;

        // Apply PontryaginBitBank signed co-state adjustment first (conserves negative debt!)
        size_t bud = target_bank.request_layer_budget(layer_idx, total_layers, base_budget_bytes);

        // If CBF barrier breach/escape requires extra safety headroom, borrow from banked_bytes
        // using exact signed accounting (banked_bytes may go negative; never clamped to 0LL).
        if (act.regime == LyapunovEscalationRegime::Regime2_BarrierBreach ||
            act.regime == LyapunovEscalationRegime::Regime3_CriticalEscape) {
            const double safety_frac = (act.regime == LyapunovEscalationRegime::Regime3_CriticalEscape) ? 0.25 : 0.12;
            const size_t extra = static_cast<size_t>(static_cast<double>(base_budget_bytes) * safety_frac);
            target_bank.banked_bytes -= static_cast<int64_t>(extra);
            bud += extra;
        }
        act.adjusted_budget_bytes = bud;
        return act;
    }

    CbfControlAction apply_lyapunov_cbf_filter(
        uint32_t layer_idx,
        uint32_t total_layers,
        size_t base_budget_bytes,
        double observed_drift_e,
        double observed_oos_cos = 0.985) noexcept
    {
        return apply_lyapunov_cbf_filter(
            bank, layer_idx, total_layers, base_budget_bytes, observed_drift_e, observed_oos_cos);
    }

    void record_layer_outcome(
        size_t planned_bytes,
        size_t actual_bytes,
        double mean_oos_cos,
        double rel_drift_e,
        size_t ram_bytes = 0u,
        size_t nvme_bytes = 0u) noexcept
    {
        const double e_prev = std::clamp(bank.prev_layer_drift, 1e-5, 10.0);
        const double e_cur  = std::clamp(std::isfinite(rel_drift_e) ? rel_drift_e : 0.05, 1e-5, 10.0);
        e_l     = e_cur;
        kappa_l = e_cur / e_prev;
        bank.record_layer_outcome(planned_bytes, actual_bytes, mean_oos_cos, rel_drift_e, ram_bytes, nvme_bytes);
    }
};

// ============================================================================
// 8. Wave A2 (v19.0): `kg_prior.json` v2 Loader (Fail-Closed Certificate Gate)
// ============================================================================
struct KgPriorV2RolePolicy {
    std::string role;
    std::string recommended_codec;
    double      bpw_prior_multiplier  = 1.0;
    double      target_bpw            = 1.0;
    uint16_t    moe_clusters_cap      = 4u;
    uint16_t    floquet_period        = 4u;
    double      zipf_hot_core_frac    = 0.10;
    double      whitener_min_coverage = 0.20;
    double      oas_shrinkage_floor   = 0.05;
};

using KgPriorV2Policy = KgPriorV2RolePolicy;

struct KgPriorV2Certificate {
    uint32_t                                schema_version     = 0u;
    std::string                             model_type;
    bool                                    certified_feasible = false;
    std::string                             certificate_sha256;
    std::unordered_map<std::string, double> role_multipliers;
    std::vector<KgPriorV2RolePolicy>        gan_policy_v2;
};

namespace kg_prior_v2_detail {

inline void skip_ws(const std::string& s, size_t& i) noexcept {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}

inline bool read_json_string(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        const char ch = s[i++];
        if (ch == '"') return true;
        if (ch == '\\' && i < s.size()) {
            out.push_back(s[i++]);
        } else {
            out.push_back(ch);
        }
    }
    return false;
}

inline bool find_key_value_pos(const std::string& s, const std::string& key, size_t& out_pos) noexcept {
    const std::string needle = "\"" + key + "\"";
    size_t pos = s.find(needle);
    while (pos != std::string::npos) {
        size_t i = pos + needle.size();
        skip_ws(s, i);
        if (i < s.size() && s[i] == ':') {
            ++i;
            skip_ws(s, i);
            out_pos = i;
            return true;
        }
        pos = s.find(needle, pos + needle.size());
    }
    return false;
}

inline bool parse_string_field(const std::string& s, const std::string& key, std::string& out) {
    size_t pos = 0u;
    if (!find_key_value_pos(s, key, pos)) return false;
    return read_json_string(s, pos, out);
}

inline bool parse_double_field(const std::string& s, const std::string& key, double& out) noexcept {
    size_t pos = 0u;
    if (!find_key_value_pos(s, key, pos)) return false;
    char* ep = nullptr;
    const double v = std::strtod(s.c_str() + pos, &ep);
    if (ep == s.c_str() + pos || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline bool parse_bool_field(const std::string& s, const std::string& key, bool& out) noexcept {
    size_t pos = 0u;
    if (!find_key_value_pos(s, key, pos)) return false;
    if (s.compare(pos, 4u, "true") == 0) {
        out = true;
        return true;
    }
    if (s.compare(pos, 5u, "false") == 0) {
        out = false;
        return true;
    }
    return false;
}

inline bool is_valid_sha256_hex(const std::string& hex) noexcept {
    if (hex.size() != 64u) return false;
    for (char ch : hex) {
        if (!std::isxdigit(static_cast<unsigned char>(ch))) return false;
    }
    return true;
}

inline bool extract_delimited_block(
    const std::string& s,
    size_t start_pos,
    char open_ch,
    char close_ch,
    std::string& block_out,
    size_t& end_pos_out)
{
    size_t i = start_pos;
    skip_ws(s, i);
    if (i >= s.size() || s[i] != open_ch) return false;
    int depth = 0;
    bool in_str = false;
    const size_t begin = i;
    while (i < s.size()) {
        const char ch = s[i++];
        if (in_str) {
            if (ch == '\\' && i < s.size()) {
                ++i;
            } else if (ch == '"') {
                in_str = false;
            }
            continue;
        }
        if (ch == '"') {
            in_str = true;
        } else if (ch == open_ch) {
            ++depth;
        } else if (ch == close_ch) {
            --depth;
            if (depth == 0) {
                block_out.assign(s, begin, i - begin);
                end_pos_out = i;
                return true;
            }
        }
    }
    return false;
}

} // namespace kg_prior_v2_detail

// Fail-closed loader for `kg_prior.json` v2 certificates emitted by Engine 9 (SpectralGraphGAN).
// Fails closed if:
//   - File cannot be opened
//   - `certified_feasible != true`
//   - `certificate_sha256` is missing or invalid (< 64 hex chars)
//   - `expected_model_type` is non-empty and does not match `model_type`
inline bool load_kg_prior_v2(
    const std::string& path,
    KgPriorV2Certificate& out,
    const std::string& expected_model_type = "")
{
    out = KgPriorV2Certificate{};
    if (path.empty()) return false;
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string js = oss.str();
    if (js.empty()) return false;

    double sv = 0.0;
    if (kg_prior_v2_detail::parse_double_field(js, "schema_version", sv) && sv >= 0.0) {
        out.schema_version = static_cast<uint32_t>(sv);
    }
    (void)kg_prior_v2_detail::parse_string_field(js, "model_type", out.model_type);
    (void)kg_prior_v2_detail::parse_bool_field(js, "certified_feasible", out.certified_feasible);
    if (!kg_prior_v2_detail::parse_string_field(js, "certificate_sha256", out.certificate_sha256)) {
        (void)kg_prior_v2_detail::parse_string_field(js, "certificate_sha256_hex", out.certificate_sha256);
    }

    // Fail-closed gates
    if (out.schema_version < 2u) return false;
    if (!out.certified_feasible) return false;
    if (!kg_prior_v2_detail::is_valid_sha256_hex(out.certificate_sha256)) return false;
    if (!expected_model_type.empty() && out.model_type != expected_model_type) return false;

    // Parse optional `role_multipliers` object
    {
        size_t val_pos = 0u;
        std::string obj_str;
        size_t end_pos = 0u;
        if (kg_prior_v2_detail::find_key_value_pos(js, "role_multipliers", val_pos) &&
            kg_prior_v2_detail::extract_delimited_block(js, val_pos, '{', '}', obj_str, end_pos))
        {
            size_t i = 1u;
            const size_t lim = (obj_str.size() > 1u) ? (obj_str.size() - 1u) : 1u;
            while (i < lim) {
                kg_prior_v2_detail::skip_ws(obj_str, i);
                if (i < lim && obj_str[i] == ',') { ++i; continue; }
                std::string k;
                if (!kg_prior_v2_detail::read_json_string(obj_str, i, k)) break;
                kg_prior_v2_detail::skip_ws(obj_str, i);
                if (i >= lim || obj_str[i] != ':') break;
                ++i;
                kg_prior_v2_detail::skip_ws(obj_str, i);
                char* ep = nullptr;
                const double v = std::strtod(obj_str.c_str() + i, &ep);
                if (ep != obj_str.c_str() + i && std::isfinite(v) && v > 0.0 && !k.empty()) {
                    out.role_multipliers[k] = std::clamp(v, 0.5, 2.5);
                    i = static_cast<size_t>(ep - obj_str.c_str());
                } else {
                    break;
                }
            }
        }
    }

    // Parse `gan_policy_v2` array of role policy objects
    {
        size_t val_pos = 0u;
        std::string arr_str;
        size_t end_pos = 0u;
        if (kg_prior_v2_detail::find_key_value_pos(js, "gan_policy_v2", val_pos) &&
            kg_prior_v2_detail::extract_delimited_block(js, val_pos, '[', ']', arr_str, end_pos))
        {
            size_t i = 1u;
            const size_t lim = (arr_str.size() > 1u) ? (arr_str.size() - 1u) : 1u;
            while (i < lim) {
                kg_prior_v2_detail::skip_ws(arr_str, i);
                if (i < lim && arr_str[i] == ',') { ++i; continue; }
                if (i >= lim || arr_str[i] != '{') break;
                std::string row_str;
                size_t row_end = 0u;
                if (!kg_prior_v2_detail::extract_delimited_block(arr_str, i, '{', '}', row_str, row_end)) break;
                i = row_end;

                KgPriorV2RolePolicy row{};
                (void)kg_prior_v2_detail::parse_string_field(row_str, "role", row.role);
                (void)kg_prior_v2_detail::parse_string_field(row_str, "recommended_codec", row.recommended_codec);
                (void)kg_prior_v2_detail::parse_double_field(row_str, "bpw_prior_multiplier", row.bpw_prior_multiplier);
                (void)kg_prior_v2_detail::parse_double_field(row_str, "target_bpw", row.target_bpw);
                double tmp = 0.0;
                if (kg_prior_v2_detail::parse_double_field(row_str, "moe_clusters_cap", tmp) && tmp >= 1.0) {
                    row.moe_clusters_cap = static_cast<uint16_t>(tmp);
                }
                if (kg_prior_v2_detail::parse_double_field(row_str, "floquet_period", tmp) && tmp >= 1.0) {
                    row.floquet_period = static_cast<uint16_t>(tmp);
                }
                (void)kg_prior_v2_detail::parse_double_field(row_str, "zipf_hot_core_frac", row.zipf_hot_core_frac);
                (void)kg_prior_v2_detail::parse_double_field(row_str, "whitener_min_coverage", row.whitener_min_coverage);
                (void)kg_prior_v2_detail::parse_double_field(row_str, "oas_shrinkage_floor", row.oas_shrinkage_floor);
                if (!row.role.empty()) {
                    out.gan_policy_v2.push_back(std::move(row));
                }
            }
        }
    }

    // Real cryptographic SHA-256 verification over canonical certificate payload!
    // Fail closed if gan_policy_v2 is empty (prevents SHA-256 bypass via empty array) or if any policy/multiplier field is tampered.
    if (out.gan_policy_v2.empty()) {
        return false;
    }
    {
        std::ostringstream can;
        can << std::fixed << std::setprecision(4)
            << "schema=" << out.schema_version
            << "|model=" << out.model_type
            << "|feasible=" << (out.certified_feasible ? 1 : 0);
        for (const auto& rp : out.gan_policy_v2) {
            can << "|" << rp.role << ":" << rp.recommended_codec
                << ":" << std::setprecision(4) << rp.bpw_prior_multiplier
                << ":" << std::setprecision(5) << rp.target_bpw
                << ":" << rp.moe_clusters_cap << ":" << rp.floquet_period
                << ":" << std::setprecision(4) << rp.zipf_hot_core_frac
                << ":" << rp.whitener_min_coverage
                << ":" << rp.oas_shrinkage_floor;
            // Verify role_multipliers agrees with authenticated gan_policy_v2 row (closes unauthenticated tamper vector)
            auto mit = out.role_multipliers.find(rp.role);
            if (mit != out.role_multipliers.end()) {
                const double clamped_pol = std::clamp(rp.bpw_prior_multiplier, 0.5, 2.5);
                if (std::abs(mit->second - clamped_pol) > 2e-3) {
                    return false;
                }
            }
        }
        // Reject any extra injected role_multipliers key not present in authenticated gan_policy_v2
        for (const auto& kv : out.role_multipliers) {
            bool found = false;
            for (const auto& rp : out.gan_policy_v2) {
                if (rp.role == kv.first) { found = true; break; }
            }
            if (!found) return false;
        }
        const std::string payload = can.str();
        tesseract::Sha256 h;
        h.update(payload);
        const std::string expected_hex = h.finalize().to_hex();
        if (expected_hex != out.certificate_sha256) {
            return false;
        }
    }

    return true;
}

} // namespace spectral::ops
