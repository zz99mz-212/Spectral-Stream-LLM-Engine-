#pragma once
// Spectral-Stream-CPP: REAP (Router-weighted Expert Activation Pruning)
// [DESTRUCTIVE-PRUNE] Reference: REAP (arXiv:2510.13999v3)
// WARNING: Expert deletion MUST NEVER be counted as compression ratio in HonestAuditor!
//   All lossless ratio accounting must use retained experts only or set counts_as_compression() == false.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace spectral::compression {

struct ReapPruningResult {
    static constexpr const char* kCodecTag = "[DESTRUCTIVE-PRUNE]";
    bool   is_destructive_prune = true;
    bool   disallow_lossless_ratio_claim = true;

    size_t orig_experts = 0;
    size_t kept_experts = 0;
    double prune_ratio = 0.0;
    std::vector<uint32_t> kept_indices;
    std::vector<double> saliency_scores;
    std::vector<float> router_renorm_scale; // Per-token or global calibration gain

    static constexpr bool counts_as_compression() noexcept { return false; }
    double honest_retained_fraction() const noexcept {
        return orig_experts > 0 ? static_cast<double>(kept_experts) / static_cast<double>(orig_experts) : 0.0;
    }
};

// Compute REAP saliency: S_e = (1 / |T_e|) * sum_{t in T_e} g_e(x_t) * ||f_e(x_t)||_2
// Inputs:
//   - gate_weights: [num_tokens x num_experts] router probabilities (0 if not selected in top-k)
//   - act_norms:    [num_tokens x num_experts] L2 norm of expert output ||f_e(x_t)||_2
//   - prune_fraction: fraction in [0.0, 0.75] of experts to drop (e.g., 0.50 for Rung 1/2)
inline ReapPruningResult reap_prune_experts(
    const float* gate_weights,
    const float* act_norms,
    size_t num_tokens,
    size_t num_experts,
    double prune_fraction
) {
    ReapPruningResult res;
    res.orig_experts = num_experts;
    res.saliency_scores.assign(num_experts, 0.0);
    std::vector<size_t> active_counts(num_experts, 0);

    for (size_t t = 0; t < num_tokens; ++t) {
        const float* gw = gate_weights + t * num_experts;
        const float* an = act_norms + t * num_experts;
        for (size_t e = 0; e < num_experts; ++e) {
            if (gw[e] > 0.0f) {
                res.saliency_scores[e] += static_cast<double>(gw[e]) * static_cast<double>(an[e]);
                active_counts[e]++;
            }
        }
    }
    for (size_t e = 0; e < num_experts; ++e) {
        if (active_counts[e] > 0) {
            res.saliency_scores[e] /= static_cast<double>(active_counts[e]);
        }
    }

    std::vector<uint32_t> order(num_experts);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return res.saliency_scores[a] > res.saliency_scores[b];
    });

    size_t keep = std::max<size_t>(1, static_cast<size_t>(std::llround(num_experts * (1.0 - prune_fraction))));
    res.kept_experts = keep;
    res.prune_ratio = 1.0 - static_cast<double>(keep) / static_cast<double>(num_experts);
    res.kept_indices.assign(order.begin(), order.begin() + keep);
    std::sort(res.kept_indices.begin(), res.kept_indices.end());

    // Compute surviving router renormalization factor so expected active gate sum stays = 1.0
    std::vector<uint8_t> is_kept(num_experts, 0);
    for (uint32_t idx : res.kept_indices) is_kept[idx] = 1;

    res.router_renorm_scale.resize(num_tokens, 1.0f);
    for (size_t t = 0; t < num_tokens; ++t) {
        const float* gw = gate_weights + t * num_experts;
        double orig_sum = 0.0, kept_sum = 0.0;
        for (size_t e = 0; e < num_experts; ++e) {
            orig_sum += gw[e];
            if (is_kept[e]) kept_sum += gw[e];
        }
        res.router_renorm_scale[t] = (kept_sum > 1e-8) ? static_cast<float>(orig_sum / kept_sum) : 1.0f;
    }

    return res;
}

} // namespace spectral::compression
