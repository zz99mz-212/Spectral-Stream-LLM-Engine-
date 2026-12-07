#pragma once
// Spectral-Stream-CPP v10.0: Frequency-Domain Pre-Rotation (Haar Wavelet + Kashin-DCT)
// & Zero-A100 Local OnQ Candidate-wise Dynamic KL + OPSD Self-Distillation Loss Kernel
//
// References:
//   - HBLLM (NeurIPS 2025, arXiv:2512.00862): Haar Wavelet O(d) outlier separation
//   - Kashin-DCT (Sep 2026, arXiv:2609.11687): Orthogonal DCT outlier spreading without O(d^2) LDL
//   - OnQ (Oct 2026, arXiv:2610.29378): Candidate-wise Dynamic KL (FKL/RKL adaptive blend)
//   - OPSD (Jan 2026, arXiv:2601.18734): Zero-external-teacher on-policy self-distillation

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../kernels/avx2_primitives.hpp"
#include "../ops/orthogonal_transform.hpp"

namespace spectral::physics {

// O(d) Orthonormal 1D Haar Wavelet Transform (forward and inverse, power-of-2 length).
// Strictly energy-preserving: ||H(x)||_2 == ||x||_2.
inline void haar_wavelet_forward_f32(float* x, size_t n, size_t levels = 2) noexcept {
    static constexpr float kInvSqrt2 = 0.7071067811865475244f;
    std::vector<float> tmp(n);
    size_t len = n;
    for (size_t lv = 0; lv < levels && len >= 2u; ++lv) {
        const size_t half = len >> 1;
        for (size_t i = 0; i < half; ++i) {
            const float a = x[2u * i];
            const float b = x[2u * i + 1u];
            tmp[i]        = (a + b) * kInvSqrt2; // low-frequency approximation
            tmp[half + i] = (a - b) * kInvSqrt2; // high-frequency detail
        }
        std::copy(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(len), x);
        len = half;
    }
}

inline void haar_wavelet_inverse_f32(float* x, size_t n, size_t levels = 2) noexcept {
    static constexpr float kInvSqrt2 = 0.7071067811865475244f;
    std::vector<float> tmp(n);
    size_t start_len = n;
    size_t actual_levels = 0;
    while (actual_levels < levels && start_len >= 2u) {
        start_len >>= 1;
        ++actual_levels;
    }
    size_t len = start_len << 1;
    for (size_t lv = 0; lv < actual_levels; ++lv) {
        const size_t half = len >> 1;
        for (size_t i = 0; i < half; ++i) {
            const float s = x[i];
            const float d = x[half + i];
            tmp[2u * i]      = (s + d) * kInvSqrt2;
            tmp[2u * i + 1u] = (s - d) * kInvSqrt2;
        }
        std::copy(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(len), x);
        len <<= 1;
    }
}

// Orthonormal Block DCT-II (block_size = 16 or 32) with deterministic Kashin sign-flip
// Delegates block_size==32 directly to Tier-0 OrthogonalTransformOp::KashinDCT.
inline void kashin_block_dct2_f32(
    float* x, size_t n, size_t block_size, bool inverse = false,
    uint64_t seed = kernels::SPECTRAL_SPLITMIX_GAMMA) noexcept
{
    if (block_size == 32u) {
        ops::OrthogonalTransformSpec spec{
            ops::OrthogonalBackend::KashinDCT,
            seed ? seed : kernels::SPECTRAL_SPLITMIX_GAMMA,
            static_cast<uint32_t>(n), {}
        };
        std::vector<float> buf(32u);
        if (!inverse) ops::apply_orthogonal_forward(spec, x, buf.data());
        else          ops::apply_orthogonal_transpose(spec, x, buf.data());
        return;
    }

    static constexpr double kPi = 3.14159265358979323846;
    const size_t B = block_size;
    std::vector<float> buf(B);

    auto sign_at = [seed](size_t idx) noexcept -> float {
        uint64_t h = (static_cast<uint64_t>(idx) + 1ULL) * kernels::SPECTRAL_SPLITMIX_GAMMA ^ seed;
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
        return (h & 1ULL) ? 1.0f : -1.0f;
    };

    const double scale0 = std::sqrt(1.0 / static_cast<double>(B));
    const double scalek = std::sqrt(2.0 / static_cast<double>(B));

    for (size_t off = 0; off + B <= n; off += B) {
        if (!inverse) {
            for (size_t i = 0; i < B; ++i) x[off + i] *= sign_at(off + i);
            for (size_t k = 0; k < B; ++k) {
                double sum = 0.0;
                const double sc = (k == 0) ? scale0 : scalek;
                for (size_t i = 0; i < B; ++i) {
                    sum += static_cast<double>(x[off + i]) *
                           std::cos(kPi * (static_cast<double>(i) + 0.5) * static_cast<double>(k) / static_cast<double>(B));
                }
                buf[k] = static_cast<float>(sum * sc);
            }
            std::copy(buf.begin(), buf.end(), x + off);
        } else {
            for (size_t i = 0; i < B; ++i) {
                double sum = 0.0;
                for (size_t k = 0; k < B; ++k) {
                    const double sc = (k == 0) ? scale0 : scalek;
                    sum += static_cast<double>(x[off + k]) * sc *
                           std::cos(kPi * (static_cast<double>(i) + 0.5) * static_cast<double>(k) / static_cast<double>(B));
                }
                buf[i] = static_cast<float>(sum) * sign_at(off + i);
            }
            std::copy(buf.begin(), buf.end(), x + off);
        }
    }
}

// OnQ Candidate-wise Dynamic KL Loss & Logit Gradient (pure C++20, runs on CPU/T4/L4/RX 6600):
// Operates on offline-cached top-K teacher logits (or OPSD privileged self-logits) of size K (e.g. 64-100).
// Blends Forward KL (mode-covering, prevents pruning/quant collapse) and Reverse KL (mode-seeking,
// suppresses 2-bit repetition loops) dynamically per token via teacher entropy H(p_T).
struct DynamicKlResult {
    float loss = 0.0f;
    float fkl = 0.0f;
    float rkl = 0.0f;
    float alpha_fkl = 0.5f; // dynamic weight on Forward KL
};

inline DynamicKlResult compute_onq_dynamic_kl_grad(
    const float* teacher_logits_topk,
    const float* student_logits_topk,
    size_t topk,
    float* grad_student_out,
    float temperature = 1.0f) noexcept
{
    DynamicKlResult res{};
    if (topk == 0) return res;

    const float inv_t = 1.0f / std::max(temperature, 1e-4f);
    float max_t = teacher_logits_topk[0], max_s = student_logits_topk[0];
    for (size_t i = 1; i < topk; ++i) {
        max_t = std::max(max_t, teacher_logits_topk[i]);
        max_s = std::max(max_s, student_logits_topk[i]);
    }

    std::vector<double> pt(topk), ps(topk);
    double sum_t = 0.0, sum_s = 0.0;
    for (size_t i = 0; i < topk; ++i) {
        pt[i] = std::exp(static_cast<double>(teacher_logits_topk[i] - max_t) * inv_t);
        ps[i] = std::exp(static_cast<double>(student_logits_topk[i] - max_s) * inv_t);
        sum_t += pt[i];
        sum_s += ps[i];
    }

    double H_t = 0.0;
    double fkl = 0.0, rkl = 0.0;
    for (size_t i = 0; i < topk; ++i) {
        pt[i] /= std::max(sum_t, 1e-18);
        ps[i] /= std::max(sum_s, 1e-18);
        const double lpt = std::log(std::max(pt[i], 1e-18));
        const double lps = std::log(std::max(ps[i], 1e-18));
        H_t -= pt[i] * lpt;
        fkl += pt[i] * (lpt - lps);
        rkl += ps[i] * (lps - lpt);
    }

    // Dynamic blend: high teacher entropy -> favor FKL (preserve distribution);
    // low teacher entropy (sharp deterministic reasoning token) -> favor RKL (kill hallucinations).
    const double norm_H = std::clamp(H_t / std::max(std::log(static_cast<double>(topk)), 1e-6), 0.0, 1.0);
    const double alpha = 0.25 + 0.50 * norm_H; // [0.25, 0.75]

    // Exact gradient wrt student logits:
    // d(FKL)/dz_s = (ps - pt) / T
    // d(RKL)/dz_s = ps * ((log(ps) - log(pt)) - RKL) / T
    for (size_t i = 0; i < topk; ++i) {
        const double lpt = std::log(std::max(pt[i], 1e-18));
        const double lps = std::log(std::max(ps[i], 1e-18));
        const double g_fkl = (ps[i] - pt[i]) * inv_t;
        const double g_rkl = ps[i] * ((lps - lpt) - rkl) * inv_t;
        grad_student_out[i] = static_cast<float>(alpha * g_fkl + (1.0 - alpha) * g_rkl);
    }

    res.fkl = static_cast<float>(fkl);
    res.rkl = static_cast<float>(rkl);
    res.alpha_fkl = static_cast<float>(alpha);
    res.loss = static_cast<float>(alpha * fkl + (1.0 - alpha) * rkl);
    return res;
}

} // namespace spectral::physics
