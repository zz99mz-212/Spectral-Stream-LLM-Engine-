#pragma once
// Spectral-Stream-CPP v6.0 (Upgrade 35): Trainable Ternary Multiplicative Adaptation (STE + Exact Closure)
// Reference: Low-Rank Ternary Adaptation for Fine-Tuning Transformers (arXiv:2608.24469v1)
//
// Mathematical property:
//   W_merged = W_tern (x_Hadamard) (A (x_Kron) B)  in {-1, 0, +1}^{M x N}
//   - Upgrade 35 adds continuous latent shadow weights (A_lat, B_lat) with Straight-Through
//     Estimator (STE) gradient training (`train_step_ste`) and exact zero-dequantization merge!

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace spectral::finetune {

struct TernaryKroneckerAdapter {
    size_t p = 0, q = 0; // A shape [p x q]
    size_t r = 0, s = 0; // B shape [r x s]
    std::vector<int8_t> A; // discrete values in {-1, 0, +1}
    std::vector<int8_t> B; // discrete values in {-1, 0, +1}

    // Upgrade 35: Latent continuous weights for Straight-Through Estimator (STE) training
    std::vector<float> A_latent;
    std::vector<float> B_latent;

    void init_identity(size_t p_, size_t q_, size_t r_, size_t s_) {
        p = p_; q = q_; r = r_; s = s_;
        A.assign(p * q, 1);
        B.assign(r * s, 1);
        A_latent.assign(p * q, 1.0f);
        B_latent.assign(r * s, 1.0f);
    }

    size_t param_count() const noexcept { return A.size() + B.size(); }

    static inline int8_t quantize_ternary(float v, float thresh = 0.35f) noexcept {
        if (v > thresh) return 1;
        if (v < -thresh) return -1;
        return 0;
    }

    // Upgrade 35: One STE training step updating latent (A_latent, B_latent) from dL/dW_eff
    // and re-projecting A, B strictly into {-1, 0, +1}
    void train_step_ste(
        const int8_t* W_tern,
        const float* grad_W, // [rows x cols]
        size_t rows,
        size_t cols,
        float lr = 0.05f
    ) {
        if (A_latent.size() != A.size()) A_latent.assign(A.begin(), A.end());
        if (B_latent.size() != B.size()) B_latent.assign(B.begin(), B.end());

        std::vector<float> gA(A.size(), 0.0f);
        std::vector<float> gB(B.size(), 0.0f);

        for (size_t i = 0; i < rows; ++i) {
            const size_t ia = i / r, ib = i % r;
            const int8_t* wr = W_tern + i * cols;
            const float* gr = grad_W + i * cols;
            for (size_t j = 0; j < cols; ++j) {
                const size_t ja = j / s, jb = j % s;
                const float w = static_cast<float>(wr[j]);
                if (w == 0.0f) continue;
                gA[ia * q + ja] += gr[j] * w * static_cast<float>(B[ib * s + jb]);
                gB[ib * s + jb] += gr[j] * w * static_cast<float>(A[ia * q + ja]);
            }
        }

        const float inv_normA = 1.0f / static_cast<float>(std::max<size_t>(1, r * s));
        const float inv_normB = 1.0f / static_cast<float>(std::max<size_t>(1, p * q));
        for (size_t idx = 0; idx < A.size(); ++idx) {
            A_latent[idx] = std::clamp(A_latent[idx] - lr * gA[idx] * inv_normA, -1.5f, 1.5f);
            A[idx] = quantize_ternary(A_latent[idx]);
        }
        for (size_t idx = 0; idx < B.size(); ++idx) {
            B_latent[idx] = std::clamp(B_latent[idx] - lr * gB[idx] * inv_normB, -1.5f, 1.5f);
            B[idx] = quantize_ternary(B_latent[idx]);
        }
    }

    // Exact domain-closed in-place merge: W_tern[i, j] *= A[i/r, j/s] * B[i%r, j%s]
    void merge_into_ternary(int8_t* W_tern, size_t rows, size_t cols) const noexcept {
        for (size_t i = 0; i < rows; ++i) {
            const size_t ia = i / r, ib = i % r;
            int8_t* wr = W_tern + i * cols;
            for (size_t j = 0; j < cols; ++j) {
                const size_t ja = j / s, jb = j % s;
                int8_t mult = static_cast<int8_t>(A[ia * q + ja] * B[ib * s + jb]);
                wr[j] = static_cast<int8_t>(wr[j] * mult);
            }
        }
    }
};

} // namespace spectral::finetune
