#pragma once
// Spectral-Stream-CPP v6.0 (Upgrade 34): GradCodeS Discrete Code-Space Surrogate Optimizer
// Reference: GradCodeS (arXiv:2608.30908)
// Optimizes discrete 2-bit/4-bit codebook indices directly in code space using directional
// codebook-gap surrogate gradients:
//   g_surr(q) = grad_w * (c[q_next] - c[q])  where q_next = q - sign(grad_w)
// Eliminates merge-requantization collapse when healing compressed manifolds!

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace spectral::finetune {

struct GradCodeSOptimizer {
    std::vector<float> codebook; // Sorted discrete centroids (e.g., 4-entry 2-bit or 16-entry IQ4_NL)
    std::vector<float> acc_pressure; // Per-weight accumulated directional pressure
    float flip_threshold = 0.08f;
    float momentum = 0.85f;
    uint64_t total_flips = 0;

    void init(size_t n_weights, const float* centroids, size_t n_centroids, float thresh = 0.08f) {
        codebook.assign(centroids, centroids + n_centroids);
        acc_pressure.assign(n_weights, 0.0f);
        flip_threshold = thresh;
        total_flips = 0;
    }

    // Step discrete code indices `codes[i] in [0, K-1]` using directional codebook-gap surrogate
    size_t step_codes(
        uint8_t* codes,
        const float* grad_w,
        const float* scale_per_weight, // optional (nullptr -> 1.0)
        size_t n,
        float lr = 0.05f
    ) noexcept {
        const int K = static_cast<int>(codebook.size());
        if (K < 2) return 0;
        size_t flips = 0;

        for (size_t i = 0; i < n; ++i) {
            const int q = std::clamp<int>(codes[i], 0, K - 1);
            const float g = grad_w[i];
            const float sc = scale_per_weight ? scale_per_weight[i] : 1.0f;

            // Desired descent direction is -g
            const int dir = (g > 0.0f) ? -1 : ((g < 0.0f) ? +1 : 0);
            if (dir == 0) continue;
            const int q_next = std::clamp(q + dir, 0, K - 1);
            if (q_next == q) continue;

            // Directional codebook gap Delta_c = |c[q_next] - c[q]| * scale
            const float gap = std::max(1e-5f, std::abs(codebook[static_cast<size_t>(q_next)] - codebook[static_cast<size_t>(q)]) * sc);
            // Surrogate pressure normalized by gap
            const float delta_p = (-g * lr) / gap;
            acc_pressure[i] = momentum * acc_pressure[i] + delta_p;

            if (acc_pressure[i] >= flip_threshold && q + 1 < K) {
                codes[i] = static_cast<uint8_t>(q + 1);
                acc_pressure[i] = 0.0f;
                ++flips;
            } else if (acc_pressure[i] <= -flip_threshold && q > 0) {
                codes[i] = static_cast<uint8_t>(q - 1);
                acc_pressure[i] = 0.0f;
                ++flips;
            }
        }
        total_flips += flips;
        return flips;
    }
};

} // namespace spectral::finetune
