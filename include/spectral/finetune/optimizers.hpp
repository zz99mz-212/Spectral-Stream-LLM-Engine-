#pragma once
// Spectral-Stream-CPP v4.0: High-Performance AVX2 Optimizer Suite
// Implements:
//   1. CosineWarmupScheduler + Global L2 Gradient Norm Clipping
//   2. 8-Bit Blockwise Quantized AdamW (`AdamW8Bit`, block=256 dynamic int8 moments -> 4x RAM reduction!)
//   3. Muon Optimizer (`MuonOptimizer`: Momentum Orthogonalized via Newton-Schulz-5 iteration,
//      the 2025-2026 frontier optimizer for matrix parameters & LoRA factors!)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"

namespace spectral::finetune {

// Warmup + Cosine Annealing LR Scheduler
struct CosineWarmupLR {
    float max_lr = 1e-3f;
    float min_lr = 1e-5f;
    int warmup_steps = 10;
    int total_steps = 100;

    float get_lr(int step) const noexcept {
        if (step <= 0) return min_lr;
        if (step < warmup_steps) {
            return min_lr + (max_lr - min_lr) * (static_cast<float>(step) / static_cast<float>(warmup_steps));
        }
        if (step >= total_steps) return min_lr;
        float progress = static_cast<float>(step - warmup_steps)
                       / static_cast<float>(std::max(1, total_steps - warmup_steps));
        return min_lr + 0.5f * (max_lr - min_lr) * (1.0f + std::cos(3.14159265358979323846f * progress));
    }
};

// AVX2 Global L2 Gradient Norm Clipping
inline float clip_grad_norm_avx2(float* grad, size_t n, float max_norm) noexcept {
    __m256 vsum = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(grad + i);
        vsum = _mm256_fmadd_ps(g, g, vsum);
    }
    double sum2 = static_cast<double>(kernels::hsum256_ps(vsum));
    for (; i < n; ++i) sum2 += static_cast<double>(grad[i]) * grad[i];
    float norm = static_cast<float>(std::sqrt(sum2));
    if (norm > max_norm && norm > 1e-12f) {
        float scale = max_norm / norm;
        __m256 vs = _mm256_set1_ps(scale);
        i = 0;
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(grad + i, _mm256_mul_ps(_mm256_loadu_ps(grad + i), vs));
        }
        for (; i < n; ++i) grad[i] *= scale;
    }
    return norm;
}

// ============================================================================
// 8-Bit Blockwise Quantized AdamW (4x lower optimizer state memory than FP32!)
// Stores m in signed int8 [-127..127] and v in unsigned uint8 [0..255] with
// per-256-element absmax scales -> 2.03 bytes/param instead of 8.0 bytes/param!
// ============================================================================
struct AdamW8BitState {
    static constexpr size_t kBlock = 256;
    size_t n_params = 0;
    size_t n_blocks = 0;
    std::vector<int8_t> m_q8;
    std::vector<uint8_t> v_u8;
    std::vector<float> m_scale;
    std::vector<float> v_scale;

    void init(size_t n) {
        n_params = n;
        n_blocks = (n + kBlock - 1) / kBlock;
        m_q8.assign(n, 0);
        v_u8.assign(n, 0);
        m_scale.assign(n_blocks, 1e-8f);
        v_scale.assign(n_blocks, 1e-8f);
    }

    size_t state_bytes() const noexcept {
        return m_q8.size() + v_u8.size() + (m_scale.size() + v_scale.size()) * sizeof(float);
    }

    void step(
        float* param, const float* grad,
        float lr, float beta1, float beta2, float eps, float weight_decay, int t
    ) noexcept {
        const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(t));
        const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(t));
        const float step_size = lr / bc1;
        const float inv_bc2 = 1.0f / bc2;
        const float wd_scale = 1.0f - lr * weight_decay;

        alignas(32) float m_blk[kBlock];
        alignas(32) float v_blk[kBlock];

        for (size_t b = 0; b < n_blocks; ++b) {
            const size_t start = b * kBlock;
            const size_t len = std::min(kBlock, n_params - start);
            const float ms = m_scale[b] / 127.0f;
            const float vmax_prev = v_scale[b];

            float new_m_max = 1e-12f;
            float new_v_max = 1e-12f;

            for (size_t k = 0; k < len; ++k) {
                const size_t idx = start + k;
                const float g = grad[idx];
                // 4th-root dynamic dequantization for v spans >8 orders of magnitude without underflow!
                float u_norm = static_cast<float>(v_u8[idx]) * (1.0f / 255.0f);
                float v_prev = vmax_prev * (u_norm * u_norm * u_norm * u_norm);
                const float mi = beta1 * (static_cast<float>(m_q8[idx]) * ms) + (1.0f - beta1) * g;
                const float vi = beta2 * v_prev + (1.0f - beta2) * g * g;
                m_blk[k] = mi;
                v_blk[k] = vi;
                if (std::abs(mi) > new_m_max) new_m_max = std::abs(mi);
                if (vi > new_v_max) new_v_max = vi;

                const float denom = std::sqrt(vi * inv_bc2) + eps;
                param[idx] = param[idx] * wd_scale - step_size * (mi / denom);
            }

            m_scale[b] = new_m_max;
            v_scale[b] = new_v_max;
            const float inv_m = 127.0f / new_m_max;
            const float inv_vmax = 1.0f / new_v_max;
            for (size_t k = 0; k < len; ++k) {
                const size_t idx = start + k;
                m_q8[idx] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(m_blk[k] * inv_m)), -127, 127));
                float v_q = 255.0f * std::sqrt(std::sqrt(std::max(0.0f, v_blk[k] * inv_vmax)));
                v_u8[idx] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lrintf(v_q)), 0, 255));
            }
        }
    }
};

// ============================================================================
// Muon Optimizer: Momentum Orthogonalized via Newton-Schulz-5 Iteration
// Projects the Nesterov momentum matrix M [rows x cols] onto the nearest
// semi-orthogonal matrix (polar factor U V^T) using quintic Newton-Schulz:
//   X_{k+1} = a*X + b*(X X^T) X + c*(X X^T)^2 X
//   with a = 3.4445, b = -4.7750, c = 2.0315 (Jordan et al., 2024/2025).
// ============================================================================
struct MuonState {
    size_t rows = 0, cols = 0;
    AlignedVec<float> buf; // Momentum buffer [rows x cols]

    void init(size_t r, size_t c) {
        rows = r; cols = c;
        buf.assign(r * c, 0.0f);
    }

    // Small-matrix Newton-Schulz-5 orthogonalization (handles tall or wide matrices cleanly)
    static void newton_schulz_5(std::vector<float>& X, size_t r, size_t c, int steps = 5) {
        // Normalize by Frobenius norm so singular values lie in (0, 1]
        double frob2 = 0.0;
        for (float v : X) frob2 += static_cast<double>(v) * v;
        if (frob2 < 1e-20) return;
        float inv_f = static_cast<float>(1.0 / (std::sqrt(frob2) + 1e-7));
        for (float& v : X) v *= inv_f;

        constexpr float a = 3.4445f, b = -4.7750f, cc = 2.0315f;

        if (r <= c) {
            // Work on Gram matrix A = X * X^T [r x r] (small!)
            std::vector<float> A(r * r), A2(r * r), B(r * r), X_next(r * c);
            for (int it = 0; it < steps; ++it) {
                // A = X * X^T
                for (size_t i = 0; i < r; ++i) {
                    for (size_t j = 0; j < r; ++j) {
                        double s = 0.0;
                        const float* xi = X.data() + i * c;
                        const float* xj = X.data() + j * c;
                        for (size_t k = 0; k < c; ++k) s += static_cast<double>(xi[k]) * xj[k];
                        A[i * r + j] = static_cast<float>(s);
                    }
                }
                // A2 = A * A
                for (size_t i = 0; i < r; ++i) {
                    for (size_t j = 0; j < r; ++j) {
                        double s = 0.0;
                        for (size_t k = 0; k < r; ++k) s += static_cast<double>(A[i * r + k]) * A[k * r + j];
                        A2[i * r + j] = static_cast<float>(s);
                    }
                }
                // B = b*A + c*A2
                for (size_t i = 0; i < r * r; ++i) B[i] = b * A[i] + cc * A2[i];
                // X_next = a*X + B*X
                for (size_t i = 0; i < r; ++i) {
                    for (size_t j = 0; j < c; ++j) {
                        float s = a * X[i * c + j];
                        for (size_t k = 0; k < r; ++k) s += B[i * r + k] * X[k * c + j];
                        X_next[i * c + j] = s;
                    }
                }
                X.swap(X_next);
            }
        } else {
            // Transpose, run on [c x r], transpose back
            std::vector<float> XT(c * r);
            for (size_t i = 0; i < r; ++i) for (size_t j = 0; j < c; ++j) XT[j * r + i] = X[i * c + j];
            newton_schulz_5(XT, c, r, steps);
            for (size_t i = 0; i < r; ++i) for (size_t j = 0; j < c; ++j) X[i * c + j] = XT[j * r + i];
        }
    }

    void step(float* param, const float* grad, float lr, float momentum = 0.95f, float weight_decay = 0.01f) {
        const size_t n = rows * cols;
        std::vector<float> update(n);
        for (size_t i = 0; i < n; ++i) {
            buf[i] = momentum * buf[i] + grad[i];
            update[i] = grad[i] + momentum * buf[i]; // Nesterov lookahead
        }
        newton_schulz_5(update, rows, cols, 5);
        // RMS scale matching for rectangular matrices: sqrt(max(1, rows/cols))
        float rms_scale = std::sqrt(std::max(1.0f, static_cast<float>(rows) / static_cast<float>(cols)));
        float wd = 1.0f - lr * weight_decay;
        for (size_t i = 0; i < n; ++i) {
            param[i] = param[i] * wd - lr * rms_scale * update[i];
        }
    }
};

} // namespace spectral::finetune
