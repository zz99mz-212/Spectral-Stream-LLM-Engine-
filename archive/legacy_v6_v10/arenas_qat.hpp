#pragma once
// Spectral-Stream-CPP v6.0 (Upgrades 37 & 38):
//   - Upgrade 37: Zero-Overhead SubLN + BCOS Post-Compression Calibration (0 extra inference bytes)
//   - Upgrade 38: Sherry Arenas Annealing Residual Synapse (arXiv:2601.07892v1):
//                 Y = X * T * alpha + lambda_t * (X * W), annealing lambda_t -> 0 during QAT
//                 so ternary weights escape dead-zone trapping!

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace spectral::finetune {

// Upgrade 37: Closed-form per-row BCOS affine calibration on calibration outputs (0 extra bytes at inference!)
// Fits (alpha_r, beta_r) minimizing sum_s || alpha_r * y_quant[s,r] + beta_r * sum(x_s) - y_ref[s,r] ||^2
struct BcosCalibResult {
    double mse_before = 0.0;
    double mse_after = 0.0;
};

inline BcosCalibResult calibrate_bcos_subln(
    const std::vector<std::vector<float>>& y_ref_samples,   // [S][rows]
    const std::vector<std::vector<float>>& y_quant_samples, // [S][rows]
    const std::vector<float>& sum_x_samples,                // [S]
    float* bcos_alpha,                                      // [rows] in/out
    float* bcos_beta                                        // [rows] in/out
) noexcept {
    BcosCalibResult res;
    const size_t S = y_ref_samples.size();
    if (S == 0 || y_ref_samples[0].empty()) return res;
    const size_t rows = y_ref_samples[0].size();

    double tot_before = 0.0, tot_after = 0.0;
    for (size_t r = 0; r < rows; ++r) {
        double a11 = 1e-8, a12 = 0.0, a22 = 1e-8, b1 = 0.0, b2 = 0.0;
        for (size_t s = 0; s < S; ++s) {
            double yq = y_quant_samples[s][r];
            double yr = y_ref_samples[s][r];
            double sx = sum_x_samples[s];
            double e0 = yq - yr;
            tot_before += e0 * e0;
            a11 += yq * yq;
            a12 += yq * sx;
            a22 += sx * sx;
            b1  += yq * yr;
            b2  += sx * yr;
        }
        double det = a11 * a22 - a12 * a12;
        double alpha = 1.0, beta = 0.0;
        if (std::abs(det) > 1e-12) {
            alpha = std::clamp((a22 * b1 - a12 * b2) / det, 0.25, 4.0);
            beta  = std::clamp((a11 * b2 - a12 * b1) / det, -0.5, 0.5);
        }
        bcos_alpha[r] = static_cast<float>(alpha);
        bcos_beta[r]  = static_cast<float>(beta);

        for (size_t s = 0; s < S; ++s) {
            double pred = alpha * y_quant_samples[s][r] + beta * sum_x_samples[s];
            double e1 = pred - y_ref_samples[s][r];
            tot_after += e1 * e1;
        }
    }
    const double denom = static_cast<double>(S * rows);
    res.mse_before = tot_before / denom;
    res.mse_after  = tot_after / denom;
    return res;
}

// Upgrade 38: Sherry Arenas Annealing Residual Synapse (arXiv:2601.07892v1)
struct ArenasQatSynapse {
    float lambda_init = 0.5f;
    size_t total_steps = 100;

    float lambda_at_step(size_t step) const noexcept {
        if (step >= total_steps) return 0.0f;
        // Cosine annealing schedule from lambda_init -> 0.0
        double t = static_cast<double>(step) / static_cast<double>(std::max<size_t>(1, total_steps));
        return static_cast<float>(0.5 * lambda_init * (1.0 + std::cos(3.141592653589793 * t)));
    }

    // Forward pass combining ternary projection y_tern and decaying FP32 residual y_fp32
    void forward_blend(const float* y_tern, const float* y_fp32, float* y_out, size_t n, size_t step) const noexcept {
        const float lam = lambda_at_step(step);
        const float one_m = 1.0f - lam;
        for (size_t i = 0; i < n; ++i) {
            y_out[i] = one_m * y_tern[i] + lam * y_fp32[i];
        }
    }
};

} // namespace spectral::finetune
