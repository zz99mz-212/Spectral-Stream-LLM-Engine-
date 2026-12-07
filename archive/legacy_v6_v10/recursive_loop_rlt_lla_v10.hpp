#pragma once
// Spectral-Stream-CPP v12.0: Stabilized Recursive Depth (RLT + STARS) & Looped Latent Attention (LLA)
// Refactored onto Wave W5.2 (`revdeq_loop_codec.hpp`) and Tier-0 (`avx2_primitives.hpp`),
// preserving full API compatibility with legacy v10.0 suites (Tests 72 & 73).

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../kernels/avx2_primitives.hpp"
#include "revdeq_loop_codec.hpp"

namespace spectral::physics {

struct RecursiveLoopConfig {
    uint32_t total_loops         = 4;
    float    max_spectral_radius = 0.95f;
    float    rms_eps             = 1e-6f;
    bool     enable_rlt_damping  = true;
    bool     enable_stars_guard  = true;
    bool     enable_cayley_filter = false;
    float    cayley_omega        = 0.12f;
    uint64_t cayley_seed         = 0xC471E72026000001ULL;
};

struct RecursiveLoopTelemetry {
    float initial_norm      = 0.0f;
    float final_norm        = 0.0f;
    float max_norm          = 0.0f;
    float estimated_rho     = 0.0f;
    float final_delta_ratio = 0.0f; // ||h_K - h_{K-1}|| / ||h_K||
    bool  stars_clamped     = false;
};

inline float l2_norm_f32(const float* v, size_t n) noexcept {
    if (!v || n == 0) return 0.0f;
    return std::sqrt(std::max(0.0f, spectral::simd::dot_f32_avx2(v, v, n)));
}

// Executes K weight-tied recursive steps h <- F(h) with RLT remaining-time damping,
// STARS spectral-radius clamping, and optional Z2-twisted contractive Cayley spectral filtering
// via `revdeq_loop_codec.hpp` Tier-0 AVX2 primitives.
template <typename BlockFn>
inline RecursiveLoopTelemetry run_stabilized_recursive_loop(
    float* h,
    size_t dim,
    const RecursiveLoopConfig& cfg,
    BlockFn&& block_fn)
{
    RecursiveLoopTelemetry tel{};
    tel.initial_norm = l2_norm_f32(h, dim);
    tel.max_norm = tel.initial_norm;

    std::vector<float> f_out(dim, 0.0f);
    std::vector<float> h_prev(dim, 0.0f);
    const uint32_t K = std::max(cfg.total_loops, 1u);

    for (uint32_t k = 0; k < K; ++k) {
        std::copy(h, h + dim, h_prev.data());
        block_fn(h, f_out.data(), dim);

        // STARS: monitor expansion ratio ||F(h)|| / ||h|| as local spectral proxy
        const float n_in  = std::max(l2_norm_f32(h, dim), cfg.rms_eps);
        const float n_out = l2_norm_f32(f_out.data(), dim);
        const float local_rho = n_out / n_in;
        tel.estimated_rho = std::max(tel.estimated_rho, local_rho);

        float gain = 1.0f;
        if (cfg.enable_stars_guard && local_rho > cfg.max_spectral_radius) {
            gain = cfg.max_spectral_radius / local_rho;
            tel.stars_clamped = true;
        }
        if (gain != 1.0f) {
            const __m256 vg = _mm256_set1_ps(gain);
            size_t i = 0;
            for (; i + 8u <= dim; i += 8u) {
                _mm256_storeu_ps(f_out.data() + i, _mm256_mul_ps(_mm256_loadu_ps(f_out.data() + i), vg));
            }
            for (; i < dim; ++i) f_out[i] *= gain;
        }

        if (cfg.enable_cayley_filter && cfg.cayley_omega > 0.0f) {
            apply_cayley_filter_avx2(f_out.data(), static_cast<uint32_t>(dim),
                                     k, cfg.cayley_seed, cfg.cayley_omega, nullptr);
        }

        // RLT remaining-time step size eta_k = 1 / (K - k)
        const float eta = cfg.enable_rlt_damping
            ? (1.0f / static_cast<float>(K - k))
            : 1.0f;
        rlt_blend_avx2(h, f_out.data(), eta, static_cast<uint32_t>(dim));

        const float n_cur = l2_norm_f32(h, dim);
        tel.max_norm = std::max(tel.max_norm, n_cur);
    }

    tel.final_norm = l2_norm_f32(h, dim);
    double diff2 = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        const double d = static_cast<double>(h[i]) - h_prev[i];
        diff2 += d * d;
    }
    tel.final_delta_ratio = static_cast<float>(std::sqrt(diff2)) / std::max(tel.final_norm, cfg.rms_eps);
    return tel;
}

// Looped Latent Attention (LLA) Cross-Loop KV Compressor
struct LoopedLatentKvBlock {
    uint32_t loops  = 0;
    uint32_t kv_dim = 0;
    uint32_t rank   = 0;
    std::vector<float>  basis;       // rank * kv_dim (orthonormal rows)
    std::vector<int8_t> coeffs_q8;   // loops * rank
    std::vector<float>  loop_scales; // loops

    size_t compressed_bytes() const noexcept {
        return basis.size() * sizeof(uint16_t) + coeffs_q8.size() + loop_scales.size() * sizeof(uint16_t);
    }

    size_t uncompressed_fp16_bytes() const noexcept {
        return static_cast<size_t>(loops) * kv_dim * sizeof(uint16_t);
    }
};

inline LoopedLatentKvBlock compress_looped_kv_lla(
    const float* kv_loops, uint32_t loops, uint32_t kv_dim, uint32_t rank)
{
    LoopedLatentKvBlock out{};
    out.loops  = loops;
    out.kv_dim = kv_dim;
    out.rank   = std::min(rank, std::min(loops, kv_dim));
    out.basis.assign(static_cast<size_t>(out.rank) * kv_dim, 0.0f);
    out.coeffs_q8.assign(static_cast<size_t>(loops) * out.rank, 0);
    out.loop_scales.assign(loops, 1.0f);

    std::vector<float> resid(kv_loops, kv_loops + static_cast<size_t>(loops) * kv_dim);
    for (uint32_t r = 0; r < out.rank; ++r) {
        uint32_t best_l = 0;
        float best_norm = -1.0f;
        for (uint32_t l = 0; l < loops; ++l) {
            const float n = l2_norm_f32(resid.data() + static_cast<size_t>(l) * kv_dim, kv_dim);
            if (n > best_norm) { best_norm = n; best_l = l; }
        }
        float* u = out.basis.data() + static_cast<size_t>(r) * kv_dim;
        const float* src = resid.data() + static_cast<size_t>(best_l) * kv_dim;
        const float inv = (best_norm > 1e-8f) ? (1.0f / best_norm) : 0.0f;
        const __m256 vinv = _mm256_set1_ps(inv);
        uint32_t d = 0;
        for (; d + 8u <= kv_dim; d += 8u) {
            _mm256_storeu_ps(u + d, _mm256_mul_ps(_mm256_loadu_ps(src + d), vinv));
        }
        for (; d < kv_dim; ++d) u[d] = src[d] * inv;

        for (uint32_t l = 0; l < loops; ++l) {
            float* rl = resid.data() + static_cast<size_t>(l) * kv_dim;
            const float dot = spectral::simd::dot_f32_avx2(rl, u, kv_dim);
            const __m256 vneg = _mm256_set1_ps(-dot);
            d = 0;
            for (; d + 8u <= kv_dim; d += 8u) {
                _mm256_storeu_ps(rl + d, _mm256_fmadd_ps(vneg, _mm256_loadu_ps(u + d), _mm256_loadu_ps(rl + d)));
            }
            for (; d < kv_dim; ++d) rl[d] -= dot * u[d];
        }
    }

    for (uint32_t l = 0; l < loops; ++l) {
        const float* v = kv_loops + static_cast<size_t>(l) * kv_dim;
        std::vector<float> c(out.rank, 0.0f);
        float max_abs = 1e-8f;
        for (uint32_t r = 0; r < out.rank; ++r) {
            const float* u = out.basis.data() + static_cast<size_t>(r) * kv_dim;
            c[r] = spectral::simd::dot_f32_avx2(v, u, kv_dim);
            max_abs = std::max(max_abs, std::abs(c[r]));
        }
        out.loop_scales[l] = max_abs;
        for (uint32_t r = 0; r < out.rank; ++r) {
            const float norm = std::clamp(c[r] / max_abs, -1.0f, 1.0f);
            out.coeffs_q8[static_cast<size_t>(l) * out.rank + r] =
                static_cast<int8_t>(std::lrintf(norm * 127.0f));
        }
    }
    return out;
}

inline void reconstruct_looped_kv_lla(
    const LoopedLatentKvBlock& blk, uint32_t loop_idx, float* out_kv) noexcept
{
    std::fill(out_kv, out_kv + blk.kv_dim, 0.0f);
    const float sc = blk.loop_scales[loop_idx] / 127.0f;
    for (uint32_t r = 0; r < blk.rank; ++r) {
        const float coef = static_cast<float>(blk.coeffs_q8[static_cast<size_t>(loop_idx) * blk.rank + r]) * sc;
        const float* u = blk.basis.data() + static_cast<size_t>(r) * blk.kv_dim;
        const __m256 vc = _mm256_set1_ps(coef);
        uint32_t d = 0;
        for (; d + 8u <= blk.kv_dim; d += 8u) {
            _mm256_storeu_ps(out_kv + d, _mm256_fmadd_ps(vc, _mm256_loadu_ps(u + d), _mm256_loadu_ps(out_kv + d)));
        }
        for (; d < blk.kv_dim; ++d) out_kv[d] += coef * u[d];
    }
}

} // namespace spectral::physics
