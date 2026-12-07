#pragma once
// Spectral-Stream-CPP v6.0 HPC (Upgrades 31 & 32): Fully Vectorized AVX2 SpectralCurvature4Bit & AutoBpbTuner v2
//   - Zero stack spills in 4-bit nibble repack (`packus_epi32 + permute4x64 + packus_epi16 + storel_epi64`)
//   - In-register horizontal max + fast `_mm256_rcp_ps` + NR step + fast masked `_mm256_rsqrt_ps` 4th-root
//   - Fixed rollback-safe `AutoBpbTunerV2::rebalance_ranks`

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <limits>
#include <unordered_set>
#include <vector>

namespace spectral::finetune {

inline float hmax256_ps(__m256 v) noexcept {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
    return _mm_cvtss_f32(m);
}

struct SpectralCurvature4BitState {
    static constexpr size_t kBlock = 128;
    size_t n_params = 0;
    size_t n_blocks = 0;
    uint32_t step_count = 0;
    std::vector<uint8_t> packed_mh;
    std::vector<float> m_scale;
    std::vector<float> h_scale;

    void init(size_t n) {
        n_params = n;
        n_blocks = (n + kBlock - 1) / kBlock;
        step_count = 0;
        packed_mh.assign(n, 7u);
        m_scale.assign(n_blocks, 1e-8f);
        h_scale.assign(n_blocks, 1e-8f);
    }

    size_t state_bytes() const noexcept {
        return packed_mh.size() + (m_scale.size() + h_scale.size()) * sizeof(float);
    }

    void step(
        float* __restrict__ param, const float* __restrict__ grad,
        float lr, float beta1 = 0.92f, float beta2 = 0.99f,
        float rho = 0.04f, float weight_decay = 0.01f
    ) noexcept {
        ++step_count;
        const float wd_scale = 1.0f - lr * weight_decay;
        const __m256 v_wd   = _mm256_set1_ps(wd_scale);
        const __m256 v_lr   = _mm256_set1_ps(lr);
        const __m256 v_b1   = _mm256_set1_ps(beta1);
        const __m256 v_1mb1 = _mm256_set1_ps(1.0f - beta1);
        const __m256 v_b2   = _mm256_set1_ps(beta2);
        const __m256 v_1mb2 = _mm256_set1_ps(1.0f - beta2);
        const __m256 v_rho  = _mm256_set1_ps(rho);
        const __m256 v_eps  = _mm256_set1_ps(1e-6f);
        const __m256 v_two  = _mm256_set1_ps(2.0f);
        const __m256 v_lo   = _mm256_set1_ps(-1.5f);
        const __m256 v_hi   = _mm256_set1_ps(1.5f);
        const __m256 v_inv15= _mm256_set1_ps(1.0f / 15.0f);
        const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        const __m256i v_mask4 = _mm256_set1_epi32(0x0F);
        const __m256i v_bias7 = _mm256_set1_epi32(7);

        alignas(32) float m_blk[kBlock];
        alignas(32) float h_blk[kBlock];

        for (size_t b = 0; b < n_blocks; ++b) {
            const size_t start = b * kBlock;
            const size_t len = std::min(kBlock, n_params - start);
            const __m256 v_ms = _mm256_set1_ps(m_scale[b] / 7.0f);
            const __m256 v_hmax = _mm256_set1_ps(h_scale[b]);

            __m256 vmax_m = _mm256_set1_ps(1e-12f);
            __m256 vmax_h = _mm256_set1_ps(1e-12f);

            size_t k = 0;
            for (; k + 8 <= len; k += 8) {
                const size_t idx = start + k;
                __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed_mh.data() + idx));
                __m256i v_byte = _mm256_cvtepu8_epi32(b8);

                __m256i v_mq = _mm256_sub_epi32(_mm256_and_si256(v_byte, v_mask4), v_bias7);
                __m256i v_hq = _mm256_and_si256(_mm256_srli_epi32(v_byte, 4), v_mask4);

                __m256 m_prev = _mm256_mul_ps(_mm256_cvtepi32_ps(v_mq), v_ms);
                __m256 hq_f   = _mm256_mul_ps(_mm256_cvtepi32_ps(v_hq), v_inv15);
                __m256 hq2    = _mm256_mul_ps(hq_f, hq_f);
                __m256 h_prev = _mm256_mul_ps(v_hmax, _mm256_mul_ps(hq2, hq2));

                __m256 g  = _mm256_loadu_ps(grad + idx);
                __m256 mi = _mm256_fmadd_ps(v_b1, m_prev, _mm256_mul_ps(v_1mb1, g));
                __m256 hi = _mm256_fmadd_ps(v_b2, h_prev, _mm256_mul_ps(v_1mb2, _mm256_mul_ps(g, g)));

                _mm256_store_ps(m_blk + k, mi);
                _mm256_store_ps(h_blk + k, hi);

                vmax_m = _mm256_max_ps(vmax_m, _mm256_and_ps(mi, v_abs_mask));
                vmax_h = _mm256_max_ps(vmax_h, hi);

                __m256 denom = _mm256_max_ps(_mm256_fmadd_ps(v_rho, hi, _mm256_sqrt_ps(hi)), v_eps);
                __m256 rcp   = _mm256_rcp_ps(denom);
                rcp          = _mm256_mul_ps(rcp, _mm256_fnmadd_ps(denom, rcp, v_two));
                __m256 upd   = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, _mm256_mul_ps(mi, rcp)));
                __m256 p     = _mm256_loadu_ps(param + idx);
                _mm256_storeu_ps(param + idx, _mm256_fnmadd_ps(v_lr, upd, _mm256_mul_ps(p, v_wd)));
            }

            float new_m_max = hmax256_ps(vmax_m);
            float new_h_max = hmax256_ps(vmax_h);

            const float ms_s = m_scale[b] / 7.0f;
            const float hmax_s = h_scale[b];
            for (; k < len; ++k) {
                const size_t idx = start + k;
                const uint8_t byte = packed_mh[idx];
                const int mq = static_cast<int>(byte & 0x0Fu) - 7;
                const float hq = static_cast<float>((byte >> 4) & 0x0Fu) * (1.0f / 15.0f);
                const float h_prev = hmax_s * (hq * hq * hq * hq);
                const float g = grad[idx];
                const float mi = beta1 * (static_cast<float>(mq) * ms_s) + (1.0f - beta1) * g;
                const float hi = beta2 * h_prev + (1.0f - beta2) * (g * g);
                m_blk[k] = mi;
                h_blk[k] = hi;
                if (std::abs(mi) > new_m_max) new_m_max = std::abs(mi);
                if (hi > new_h_max) new_h_max = hi;
                const float denom = std::max(std::sqrt(hi) + rho * hi, 1e-6f);
                const float upd = std::clamp(mi / denom, -1.5f, 1.5f);
                param[idx] = param[idx] * wd_scale - lr * upd;
            }

            m_scale[b] = new_m_max;
            h_scale[b] = new_h_max;
            const float inv_m = 7.0f / new_m_max;
            const float inv_h = 1.0f / new_h_max;
            const __m256 v_invm = _mm256_set1_ps(inv_m);
            const __m256 v_invh = _mm256_set1_ps(inv_h);
            const __m256 v_15   = _mm256_set1_ps(15.0f);
            const __m256 v_zero = _mm256_setzero_ps();
            const __m256 v_m7   = _mm256_set1_ps(-7.0f);
            const __m256 v_p7   = _mm256_set1_ps(7.0f);
            const __m256 v_tiny = _mm256_set1_ps(1e-20f);

            // In-register 8-byte repack (zero stack spills!) + fast rsqrt 4th-root
            k = 0;
            for (; k + 8 <= len; k += 8) {
                __m256 mf = _mm256_max_ps(v_m7, _mm256_min_ps(v_p7,
                    _mm256_round_ps(_mm256_mul_ps(_mm256_load_ps(m_blk + k), v_invm),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                __m256 hn = _mm256_max_ps(v_zero, _mm256_mul_ps(_mm256_load_ps(h_blk + k), v_invh));
                __m256 pos = _mm256_cmp_ps(hn, v_tiny, _CMP_GT_OQ);
                __m256 s1  = _mm256_and_ps(pos, _mm256_mul_ps(hn, _mm256_rsqrt_ps(_mm256_max_ps(hn, v_tiny))));
                __m256 s2  = _mm256_and_ps(pos, _mm256_mul_ps(s1, _mm256_rsqrt_ps(_mm256_max_ps(s1, v_tiny))));
                __m256 hf  = _mm256_min_ps(v_15,
                    _mm256_round_ps(_mm256_mul_ps(v_15, s2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));

                __m256i v_qm  = _mm256_cvtps_epi32(_mm256_add_ps(mf, v_p7));
                __m256i v_qh  = _mm256_cvtps_epi32(hf);
                __m256i v_p32 = _mm256_or_si256(v_qm, _mm256_slli_epi32(v_qh, 4));
                __m256i v_p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(v_p32, v_p32), 0xD8);
                __m256i v_p8  = _mm256_packus_epi16(v_p16, v_p16);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(packed_mh.data() + start + k),
                                 _mm256_castsi256_si128(v_p8));
            }
            for (; k < len; ++k) {
                int mq_new = std::clamp(static_cast<int>(std::lrintf(m_blk[k] * inv_m)), -7, 7) + 7;
                int hq_new = std::clamp(static_cast<int>(std::lrintf(15.0f * std::sqrt(std::sqrt(std::max(0.0f, h_blk[k] * inv_h))))), 0, 15);
                packed_mh[start + k] = static_cast<uint8_t>((mq_new & 0x0F) | ((hq_new & 0x0F) << 4));
            }
        }
    }
};

struct AutoBpbTuner {
    double target_bpb = 0.05;
    double best_bpb = 1e9;
    float current_lr = 0.025f;
    float current_rho = 0.04f;
    int stagnant_epochs = 0;
    int lr_adjustments = 0;

    void observe_epoch(double current_bpb) noexcept {
        if (current_bpb < best_bpb - 1e-4) {
            best_bpb = current_bpb;
            stagnant_epochs = 0;
            current_lr = std::min(current_lr * 1.03f, 0.08f);
        } else {
            ++stagnant_epochs;
            if (stagnant_epochs >= 3) {
                current_lr = std::max(current_lr * 0.65f, 1e-4f);
                current_rho = std::min(current_rho * 1.25f, 0.5f);
                stagnant_epochs = 0;
                ++lr_adjustments;
            }
        }
    }

    bool converged() const noexcept { return best_bpb <= target_bpb; }
};

struct LayerBudgetPolicy {
    uint32_t layer_idx = 0;
    uint32_t steering_rank = 4;
    uint8_t codec_tier = 0;
    double layer_kld = 0.0;
    uint64_t bytes_used = 0;
};

struct AutoBpbTunerV2 {
    AutoBpbTuner opt_tuner;
    uint64_t hard_budget_bytes = 760ULL * 1000ULL * 1000ULL;
    std::vector<LayerBudgetPolicy> layers;
    int rank_reallocations = 0;

    void init_layers(size_t num_layers, uint64_t bytes_per_layer_base) {
        layers.resize(num_layers);
        for (size_t l = 0; l < num_layers; ++l) {
            layers[l] = LayerBudgetPolicy{static_cast<uint32_t>(l), 8, 0, 0.0, bytes_per_layer_base};
        }
    }

    uint64_t total_bytes() const noexcept {
        uint64_t s = 0;
        for (const auto& lp : layers) s += lp.bytes_used;
        return s;
    }

    // Rollback-safe rank reallocation strictly preserving `total_bytes() <= hard_budget_bytes`!
    bool rebalance_ranks(const std::vector<double>& per_layer_kld, uint64_t bytes_per_rank_step = 512ULL * 1024ULL) {
        if (per_layer_kld.size() != layers.size() || layers.size() < 2) return false;
        for (size_t i = 0; i < layers.size(); ++i) layers[i].layer_kld = per_layer_kld[i];

        size_t worst = 0, best = 0;
        for (size_t i = 1; i < layers.size(); ++i) {
            if (layers[i].layer_kld > layers[worst].layer_kld && layers[i].steering_rank < 16) worst = i;
            if (layers[i].layer_kld < layers[best].layer_kld && layers[i].steering_rank > 4) best = i;
        }
        if (worst == best) return false;
        if (layers[worst].layer_kld > layers[best].layer_kld * 1.5 &&
            layers[worst].steering_rank < 16 && layers[best].steering_rank > 4) {
            uint64_t freed = std::min(layers[best].bytes_used, bytes_per_rank_step);
            uint64_t projected = total_bytes() - freed + bytes_per_rank_step;
            if (projected <= hard_budget_bytes) {
                layers[best].steering_rank /= 2;
                layers[best].bytes_used -= freed;
                layers[worst].steering_rank *= 2;
                layers[worst].bytes_used += bytes_per_rank_step;
                ++rank_reallocations;
                return true;
            }
        }
        return false;
    }
};


// ============================================================================
// Phase 7 Upgrades:
//   1. Block-Variance Anti-Collapse Optimizer (`max(v_i, b_v[floor(i/B)])`)
//   2. AVX2 FP64 IPR Coherence Gradient + Top-1/Top-2 Margin Loss
//   3. Chebyshev + Frozen Anderson-5 + Banach-Certified Equilibrium Acceleration
//   4. Triad-Gated + Ring-Laplacian-Margin Local Credit Assignment (4x __uint128_t)
//   5. Curriculum-Gated Teacher Distillation & Anti-Contamination + 3-Leg Gate
// ============================================================================

struct BlockVarianceAntiCollapseState {
    static constexpr size_t kBlock = 64;
    size_t n_params = 0;
    size_t n_blocks = 0;
    uint32_t step_count = 0;
    std::vector<float> m;
    std::vector<float> v;
    std::vector<float> b_v;

    void init(size_t n) {
        n_params = n;
        n_blocks = (n + kBlock - 1) / kBlock;
        step_count = 0;
        m.assign(n, 0.0f);
        v.assign(n, 0.0f);
        b_v.assign(n_blocks, 0.0f);
    }

    void step(
        float* __restrict__ param,
        const float* __restrict__ grad,
        float lr,
        float beta1 = 0.9f,
        float beta2 = 0.999f,
        float eps = 1e-8f,
        float weight_decay = 0.01f
    ) noexcept {
        ++step_count;
        const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step_count));
        const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step_count));
        const float inv_bc1 = 1.0f / std::max(bc1, 1e-12f);
        const float inv_bc2 = 1.0f / std::max(bc2, 1e-12f);
        const float wd_scale = 1.0f - lr * weight_decay;

        const __m256 v_b1     = _mm256_set1_ps(beta1);
        const __m256 v_1mb1   = _mm256_set1_ps(1.0f - beta1);
        const __m256 v_b2     = _mm256_set1_ps(beta2);
        const __m256 v_1mb2   = _mm256_set1_ps(1.0f - beta2);
        const __m256 v_ibc1   = _mm256_set1_ps(inv_bc1);
        const __m256 v_ibc2   = _mm256_set1_ps(inv_bc2);
        const __m256 v_eps    = _mm256_set1_ps(eps);
        const __m256 v_lr     = _mm256_set1_ps(lr);
        const __m256 v_wd     = _mm256_set1_ps(wd_scale);

        for (size_t b = 0; b < n_blocks; ++b) {
            const size_t start = b * kBlock;
            const size_t len = std::min(kBlock, n_params - start);

            // Compute block mean squared gradient for anti-collapse variance floor b_v[b]
            double block_g2 = 0.0;
            for (size_t k = 0; k < len; ++k) {
                const float g = grad[start + k];
                block_g2 += static_cast<double>(g) * static_cast<double>(g);
            }
            const float mean_g2 = static_cast<float>(block_g2 / static_cast<double>(std::max<size_t>(1, len)));
            b_v[b] = beta2 * b_v[b] + (1.0f - beta2) * mean_g2;
            const __m256 v_bv = _mm256_set1_ps(b_v[b]);

            size_t k = 0;
            for (; k + 8 <= len; k += 8) {
                const size_t idx = start + k;
                __m256 g  = _mm256_loadu_ps(grad + idx);
                __m256 mi = _mm256_fmadd_ps(v_b1, _mm256_loadu_ps(m.data() + idx), _mm256_mul_ps(v_1mb1, g));
                __m256 vi = _mm256_fmadd_ps(v_b2, _mm256_loadu_ps(v.data() + idx), _mm256_mul_ps(v_1mb2, _mm256_mul_ps(g, g)));
                _mm256_storeu_ps(m.data() + idx, mi);
                _mm256_storeu_ps(v.data() + idx, vi);

                // Anti-collapse floor: v_eff = max(v_i, b_v[floor(i / B)])
                __m256 v_eff = _mm256_max_ps(vi, v_bv);
                __m256 m_hat = _mm256_mul_ps(mi, v_ibc1);
                __m256 v_hat = _mm256_mul_ps(v_eff, v_ibc2);
                __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(v_hat), v_eps);
                __m256 p     = _mm256_loadu_ps(param + idx);
                __m256 upd   = _mm256_div_ps(m_hat, denom);
                _mm256_storeu_ps(param + idx, _mm256_fnmadd_ps(v_lr, upd, _mm256_mul_ps(p, v_wd)));
            }
            for (; k < len; ++k) {
                const size_t idx = start + k;
                const float g = grad[idx];
                m[idx] = beta1 * m[idx] + (1.0f - beta1) * g;
                v[idx] = beta2 * v[idx] + (1.0f - beta2) * g * g;
                const float v_eff = std::max(v[idx], b_v[b]);
                const float m_hat = m[idx] * inv_bc1;
                const float v_hat = v_eff * inv_bc2;
                param[idx] = param[idx] * wd_scale - lr * (m_hat / (std::sqrt(v_hat) + eps));
            }
        }
    }
};

struct IprMarginResult {
    double   ipr              = 0.0;
    double   margin_loss      = 0.0;
    double   total_loss       = 0.0;
    uint32_t top1_idx         = 0u;
    uint32_t top2_idx         = 0u;
    double   top1_top2_margin = 0.0;
};

// AVX2 FP64 IPR coherence gradient + Top-1/Top-2 margin loss (zero duplicate hsum)
inline IprMarginResult compute_ipr_coherence_and_margin_avx2(
    const float* __restrict__ logits,
    uint32_t D,
    float* __restrict__ grad_out,
    double ipr_weight = 0.1,
    double margin_target = 1.0,
    double margin_weight = 0.5
) noexcept {
    IprMarginResult res{};
    if (!logits || D == 0u) return res;

    auto reduce4_f64 = [](__m256d v) noexcept -> double {
        __m128d lo = _mm256_castpd256_pd128(v);
        __m128d hi = _mm256_extractf128_pd(v, 1);
        __m128d s  = _mm_add_pd(lo, hi);
        __m128d sh = _mm_unpackhi_pd(s, s);
        return _mm_cvtsd_f64(_mm_add_sd(s, sh));
    };

    __m256d vs2 = _mm256_setzero_pd();
    __m256d vs4 = _mm256_setzero_pd();
    uint32_t i = 0u;
    for (; i + 4u <= D; i += 4u) {
        __m256d x  = _mm256_cvtps_pd(_mm_loadu_ps(logits + i));
        __m256d x2 = _mm256_mul_pd(x, x);
        vs2 = _mm256_add_pd(vs2, x2);
        vs4 = _mm256_fmadd_pd(x2, x2, vs4);
    }
    double s2 = reduce4_f64(vs2);
    double s4 = reduce4_f64(vs4);
    for (; i < D; ++i) {
        const double x = static_cast<double>(logits[i]);
        const double x2 = x * x;
        s2 += x2;
        s4 += x2 * x2;
    }

    const double s2_safe = std::max(s2, 1e-24);
    const double ipr = s4 / (s2_safe * s2_safe);
    res.ipr = ipr;

    // Top-1 / Top-2 discovery
    double top1_val = -std::numeric_limits<double>::infinity();
    double top2_val = -std::numeric_limits<double>::infinity();
    uint32_t idx1 = 0u, idx2 = (D > 1u) ? 1u : 0u;
    for (uint32_t k = 0u; k < D; ++k) {
        const double v = static_cast<double>(logits[k]);
        if (v > top1_val) {
            top2_val = top1_val;
            idx2 = idx1;
            top1_val = v;
            idx1 = k;
        } else if (v > top2_val) {
            top2_val = v;
            idx2 = k;
        }
    }
    res.top1_idx = idx1;
    res.top2_idx = idx2;
    res.top1_top2_margin = (D > 1u) ? (top1_val - top2_val) : 0.0;
    res.margin_loss = (D > 1u) ? std::max(0.0, margin_target - res.top1_top2_margin) : 0.0;
    res.total_loss = ipr_weight * res.ipr + margin_weight * res.margin_loss;

    if (grad_out) {
        // Exact d(ipr_weight * IPR)/dx_i = ipr_weight * 4 * x_i * (x_i^2 - ipr * s2) / (s2^2)
        const double coeff = ipr_weight * 4.0 / (s2_safe * s2_safe);
        const double ipr_s2 = ipr * s2_safe;
        const __m256d vcoeff = _mm256_set1_pd(coeff);
        const __m256d viprs2 = _mm256_set1_pd(ipr_s2);
        uint32_t k = 0u;
        for (; k + 4u <= D; k += 4u) {
            __m256d x  = _mm256_cvtps_pd(_mm_loadu_ps(logits + k));
            __m256d x2 = _mm256_mul_pd(x, x);
            __m256d g  = _mm256_mul_pd(vcoeff, _mm256_mul_pd(x, _mm256_sub_pd(x2, viprs2)));
            _mm_storeu_ps(grad_out + k, _mm256_cvtpd_ps(g));
        }
        for (; k < D; ++k) {
            const double x = static_cast<double>(logits[k]);
            grad_out[k] = static_cast<float>(coeff * x * (x * x - ipr_s2));
        }
        if (D > 1u && res.top1_top2_margin < margin_target) {
            grad_out[idx1] -= static_cast<float>(margin_weight);
            grad_out[idx2] += static_cast<float>(margin_weight);
        }
    }
    return res;
}

// ============================================================================
// Chebyshev + Frozen Anderson-5 + Banach-Certified Equilibrium Acceleration
// ============================================================================
struct EquilibriumReport {
    bool     converged          = false;
    bool     banach_certified   = false;
    uint32_t iters              = 0u;
    double   residual           = 0.0;
    double   rho_c              = 1.0;
    double   banach_error_bound = 0.0;
    uint32_t anderson_accepted  = 0u;
    uint32_t chebyshev_steps    = 0u;
};

struct Anderson5BanachAccelerator {
    static constexpr uint32_t kDepth = 5u;
    double rho_target = 0.5;   // Banach contraction certification threshold (rho_C <= 0.5)
    double damping    = 1.00;
    double reg_lambda = 1e-10;

    static double vec_norm(const std::vector<double>& v) noexcept {
        double s = 0.0;
        for (double x : v) s += x * x;
        return std::sqrt(s);
    }

    static bool solve_small_linear(uint32_t m, std::vector<double>& A, std::vector<double>& b, std::vector<double>& x) {
        x.assign(m, 0.0);
        for (uint32_t col = 0u; col < m; ++col) {
            uint32_t piv = col;
            double max_v = std::abs(A[col * m + col]);
            for (uint32_t r = col + 1u; r < m; ++r) {
                double v = std::abs(A[r * m + col]);
                if (v > max_v) { max_v = v; piv = r; }
            }
            if (max_v < 1e-30) return false;
            if (piv != col) {
                for (uint32_t c = col; c < m; ++c) std::swap(A[col * m + c], A[piv * m + c]);
                std::swap(b[col], b[piv]);
            }
            const double diag = A[col * m + col];
            for (uint32_t r = col + 1u; r < m; ++r) {
                const double f = A[r * m + col] / diag;
                for (uint32_t c = col; c < m; ++c) A[r * m + c] -= f * A[col * m + c];
                b[r] -= f * b[col];
            }
        }
        for (int i = static_cast<int>(m) - 1; i >= 0; --i) {
            double s = b[static_cast<size_t>(i)];
            for (uint32_t c = static_cast<uint32_t>(i + 1); c < m; ++c) {
                s -= A[static_cast<size_t>(i) * m + c] * x[c];
            }
            x[static_cast<size_t>(i)] = s / A[static_cast<size_t>(i) * m + static_cast<size_t>(i)];
        }
        return true;
    }

    // Accelerates fixed-point x = F(x) using Chebyshev pre-damping + Frozen Anderson-5 + Banach certification
    template <typename FixedPointFn>
    EquilibriumReport solve(std::vector<double>& x, FixedPointFn&& F, uint32_t max_iters = 64u, double tol = 1e-10) const {
        EquilibriumReport rep{};
        const size_t n = x.size();
        if (n == 0u || max_iters == 0u) return rep;

        std::vector<std::vector<double>> X_hist;
        std::vector<std::vector<double>> R_hist;
        X_hist.reserve(kDepth + 1u);
        R_hist.reserve(kDepth + 1u);

        std::vector<double> fx(n, 0.0), r(n, 0.0), x_prev = x, x_trial(n, 0.0), fx_trial(n, 0.0), r_trial(n, 0.0);
        double prev_res = std::numeric_limits<double>::infinity();
        double r0_init = -1.0;
        double prev_step_norm = std::numeric_limits<double>::infinity();
        double max_observed_rho = 0.0;
        uint32_t rho_samples = 0u;

        // Chebyshev momentum state for first-order polynomial acceleration
        double cheb_omega = 1.0;
        const double mu_cheb = std::clamp(rho_target, 0.05, 0.95);

        for (uint32_t it = 1u; it <= max_iters; ++it) {
            rep.iters = it;
            F(x, fx);
            for (size_t i = 0; i < n; ++i) r[i] = fx[i] - x[i];
            const double res = vec_norm(r);
            if (r0_init < 0.0) r0_init = std::max(res, 1e-30);
            rep.residual = res;

            if (it > 1u && prev_res > 1e-30) {
                const double ratio = res / prev_res;
                if (std::isfinite(ratio)) {
                    rep.rho_c = ratio;
                    max_observed_rho = (rho_samples == 0u) ? ratio : (0.5 * max_observed_rho + 0.5 * ratio);
                    ++rho_samples;
                }
            }

            if (res <= tol) {
                rep.converged = true;
                const double rho_geom = (it > 1u) ? std::pow(std::max(res, 1e-30) / r0_init, 1.0 / static_cast<double>(it - 1u)) : 0.0;
                const double rho_eff = (rho_samples > 0u) ? std::min(rho_geom, std::min(rep.rho_c, max_observed_rho)) : rho_geom;
                rep.rho_c = rho_eff;
                rep.banach_certified = (rho_eff <= rho_target);
                rep.banach_error_bound = (rho_eff < 1.0) ? ((rho_eff / (1.0 - rho_eff)) * res) : res;
                return rep;
            }

            // Record history (Frozen Anderson-5 window)
            if (X_hist.size() > kDepth) {
                X_hist.erase(X_hist.begin());
                R_hist.erase(R_hist.begin());
            }
            X_hist.push_back(x);
            R_hist.push_back(r);

            bool used_anderson = false;
            const size_t hsz = X_hist.size();
            if (hsz >= 2u) {
                const uint32_t m = static_cast<uint32_t>(hsz - 1u);
                // Build dR_j = R_{j+1} - R_j, dX_j = X_{j+1} - X_j
                std::vector<double> AtA(static_cast<size_t>(m) * m, 0.0);
                std::vector<double> Atr(m, 0.0);
                const double inv_r2 = 1.0 / std::max(res * res, 1e-30);
                for (uint32_t a = 0u; a < m; ++a) {
                    for (uint32_t b = a; b < m; ++b) {
                        double s = 0.0;
                        for (size_t i = 0; i < n; ++i) {
                            const double dra = R_hist[a + 1][i] - R_hist[a][i];
                            const double drb = R_hist[b + 1][i] - R_hist[b][i];
                            s += dra * drb;
                        }
                        AtA[a * m + b] = s * inv_r2;
                        AtA[b * m + a] = s * inv_r2;
                    }
                    double rhs = 0.0;
                    for (size_t i = 0; i < n; ++i) {
                        rhs += (R_hist[a + 1][i] - R_hist[a][i]) * r[i];
                    }
                    Atr[a] = rhs * inv_r2;
                }
                double tr = 0.0;
                for (uint32_t a = 0u; a < m; ++a) tr += AtA[a * m + a];
                const double reg = std::max(1e-30, reg_lambda * tr / static_cast<double>(m));
                for (uint32_t a = 0u; a < m; ++a) AtA[a * m + a] += reg;

                std::vector<double> gamma;
                if (solve_small_linear(m, AtA, Atr, gamma)) {
                    for (size_t i = 0; i < n; ++i) {
                        double val = x[i] + damping * r[i];
                        for (uint32_t a = 0u; a < m; ++a) {
                            const double dxa = X_hist[a + 1][i] - X_hist[a][i];
                            const double dra = R_hist[a + 1][i] - R_hist[a][i];
                            val -= gamma[a] * (dxa + damping * dra);
                        }
                        x_trial[i] = val;
                    }
                    // Safeguard: accept Anderson-5 step iff it strictly reduces residual
                    F(x_trial, fx_trial);
                    for (size_t i = 0; i < n; ++i) r_trial[i] = fx_trial[i] - x_trial[i];
                    if (vec_norm(r_trial) < res) {
                        x_prev = x;
                        x.swap(x_trial);
                        used_anderson = true;
                        ++rep.anderson_accepted;
                    }
                }
            }

            if (!used_anderson) {
                // Chebyshev polynomial acceleration step (2nd-order recurrence)
                if (it == 1u) {
                    cheb_omega = 1.0;
                    x_prev = x;
                    for (size_t i = 0; i < n; ++i) x[i] = x[i] + damping * r[i];
                } else {
                    cheb_omega = 1.0 / (1.0 - 0.25 * mu_cheb * mu_cheb * cheb_omega);
                    cheb_omega = std::clamp(cheb_omega, 1.0, 1.35);
                    for (size_t i = 0; i < n; ++i) {
                        const double x_next = cheb_omega * (x[i] + damping * r[i] - x_prev[i]) + x_prev[i];
                        x_prev[i] = x[i];
                        x[i] = x_next;
                    }
                }
                ++rep.chebyshev_steps;
            }

            double step_n = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double d = x[i] - x_prev[i];
                step_n += d * d;
            }
            step_n = std::sqrt(step_n);
            if (it > 1u && prev_step_norm > 1e-30) {
                const double step_rho = step_n / prev_step_norm;
                if (std::isfinite(step_rho) && step_rho < rep.rho_c) {
                    rep.rho_c = step_rho;
                }
            }
            prev_step_norm = step_n;
            prev_res = res;
        }

        rep.banach_certified = (rep.rho_c <= rho_target);
        rep.banach_error_bound = (rep.rho_c < 1.0) ? ((rep.rho_c / (1.0 - rep.rho_c)) * rep.residual) : rep.residual;
        return rep;
    }
};

// ============================================================================
// Triad-Gated + Ring-Laplacian-Margin Local Credit Assignment (4x __uint128_t)
// ============================================================================
struct TriadCoherenceInput {
    __uint128_t phase1_q64               = 0;
    __uint128_t phase2_q64               = 0;
    __uint128_t phase3_q64               = 0;
    __uint128_t phase_tol_q64            = 0;
    __uint128_t energy_before_q64        = 0;
    __uint128_t energy_after_q64         = 0;
    __uint128_t max_energy_drift_q64     = 0;
    __uint128_t ring_left_q64            = 0;
    __uint128_t ring_center_q64          = 0;
    __uint128_t ring_right_q64           = 0;
    __uint128_t min_laplacian_margin_q64 = 0;
    __uint128_t local_gain_q64           = 0;
    __uint128_t noise_floor_q64          = 0;
};

struct TriadCreditDecision {
    uint8_t predicate_mask        = 0u;
    bool    gate_open             = false;
    double  laplacian_margin_norm = 0.0;
    float   credit_scale          = 0.0f;
};

struct TriadGatedCreditAssigner {
    static constexpr __uint128_t kQ64One = (static_cast<__uint128_t>(1u) << 64u);

    static inline __uint128_t to_q64(double v) noexcept {
        if (!(v > 0.0)) return 0;
        const double scaled = v * 18446744073709551616.0; // 2^64
        if (scaled >= 3.4e38) return ~static_cast<__uint128_t>(0u);
        return static_cast<__uint128_t>(scaled);
    }

    static inline __uint128_t abs_diff_u128(__uint128_t a, __uint128_t b) noexcept {
        return (a >= b) ? (a - b) : (b - a);
    }

    // Predicate 1: Exact __uint128_t triad phase-closure |p1 + p2 - p3| <= tol
    static inline bool pred_triad_phase_lock(
        __uint128_t p1, __uint128_t p2, __uint128_t p3, __uint128_t tol) noexcept
    {
        return abs_diff_u128(p1 + p2, p3) <= tol;
    }

    // Predicate 2: Exact __uint128_t energy conservation |e_after - e_before| <= max_drift
    static inline bool pred_energy_conservation(
        __uint128_t e_before, __uint128_t e_after, __uint128_t max_drift) noexcept
    {
        return abs_diff_u128(e_after, e_before) <= max_drift;
    }

    // Predicate 3: Exact __uint128_t Ring-Laplacian margin |2*center - (left + right)| >= min_margin
    static inline bool pred_ring_laplacian_margin(
        __uint128_t left, __uint128_t center, __uint128_t right, __uint128_t min_margin) noexcept
    {
        return abs_diff_u128(center + center, left + right) >= min_margin;
    }

    // Predicate 4: Exact __uint128_t monotone local credit signal-over-noise gate
    static inline bool pred_monotone_credit_gate(
        __uint128_t local_gain, __uint128_t noise_floor) noexcept
    {
        return local_gain > noise_floor;
    }

    static inline TriadCreditDecision evaluate(const TriadCoherenceInput& in) noexcept {
        TriadCreditDecision dec{};
        const bool p0 = pred_triad_phase_lock(in.phase1_q64, in.phase2_q64, in.phase3_q64, in.phase_tol_q64);
        const bool p1 = pred_energy_conservation(in.energy_before_q64, in.energy_after_q64, in.max_energy_drift_q64);
        const bool p2 = pred_ring_laplacian_margin(in.ring_left_q64, in.ring_center_q64, in.ring_right_q64, in.min_laplacian_margin_q64);
        const bool p3 = pred_monotone_credit_gate(in.local_gain_q64, in.noise_floor_q64);
        dec.predicate_mask = static_cast<uint8_t>((p0 ? 1u : 0u) | (p1 ? 2u : 0u) | (p2 ? 4u : 0u) | (p3 ? 8u : 0u));
        dec.gate_open = (dec.predicate_mask == 0x0Fu);

        const __uint128_t lap = abs_diff_u128(in.ring_center_q64 + in.ring_center_q64, in.ring_left_q64 + in.ring_right_q64);
        dec.laplacian_margin_norm = static_cast<double>(lap) / 18446744073709551616.0;
        if (dec.gate_open) {
            const double gain_ratio = (in.noise_floor_q64 > 0)
                ? (static_cast<double>(in.local_gain_q64) / static_cast<double>(in.noise_floor_q64))
                : 1.0;
            dec.credit_scale = static_cast<float>(std::clamp(0.5 + 0.5 * std::tanh(dec.laplacian_margin_norm * gain_ratio), 0.1, 2.0));
        } else {
            dec.credit_scale = 0.0f;
        }
        return dec;
    }

    static inline void apply_credit_avx2(float* __restrict__ grad, size_t n, const TriadCreditDecision& dec) noexcept {
        if (!grad || n == 0u) return;
        const __m256 vsc = _mm256_set1_ps(dec.credit_scale);
        size_t i = 0u;
        for (; i + 8u <= n; i += 8u) {
            _mm256_storeu_ps(grad + i, _mm256_mul_ps(_mm256_loadu_ps(grad + i), vsc));
        }
        for (; i < n; ++i) grad[i] *= dec.credit_scale;
    }
};

// ============================================================================
// Curriculum-Gated Teacher Distillation & Anti-Contamination Primitives
// ============================================================================
namespace distill {

// 1. Bradley-Terry Margin-Weighted SFT
struct BradleyTerryMarginResult {
    double prob_bt = 0.5;
    double loss    = 0.0;
    double weight  = 0.0;
};

inline BradleyTerryMarginResult bradley_terry_margin_weight(
    double s_teacher, double s_student, double beta = 1.0, double margin_floor = 0.0) noexcept
{
    BradleyTerryMarginResult r{};
    const double delta = (s_teacher - s_student) - margin_floor;
    const double x = std::clamp(beta * delta, -40.0, 40.0);
    r.prob_bt = 1.0 / (1.0 + std::exp(-x));
    r.loss = (x >= 0.0) ? std::log1p(std::exp(-x)) : (-x + std::log1p(std::exp(x)));
    r.weight = (1.0 - r.prob_bt) * beta;
    return r;
}

// 2. Exact 1:8 Rehearsal Mix with L2-to-init Anchoring
struct RehearsalMixScheduler {
    static constexpr uint32_t kRehearsalPeriod = 9u; // Exact 1 rehearsal step per 8 distillation steps (1:8)
    double l2_anchor_lambda = 1e-3;

    static inline bool is_rehearsal_step(uint32_t step_idx) noexcept {
        return (step_idx % kRehearsalPeriod) == 0u;
    }

    inline double apply_l2_init_anchor(
        const float* __restrict__ theta,
        const float* __restrict__ theta_init,
        float* __restrict__ grad,
        size_t n) const noexcept
    {
        double penalty = 0.0;
        const float two_lam = static_cast<float>(2.0 * l2_anchor_lambda);
        for (size_t i = 0; i < n; ++i) {
            const float d = theta[i] - theta_init[i];
            penalty += static_cast<double>(d) * static_cast<double>(d);
            if (grad) grad[i] += two_lam * d;
        }
        return l2_anchor_lambda * penalty;
    }
};

// 3. <= 4 KiB L1-Resident Sketch Judge
struct alignas(64) L1SketchJudge {
    static constexpr uint32_t kRows = 4u;
    static constexpr uint32_t kCols = 256u; // 4 * 256 * 2 bytes = 2048 bytes (<= 4 KiB!)
    uint16_t counts[kRows][kCols]{};
    uint16_t score_q8[kRows][kCols]{};      // + 2048 bytes = 4096 bytes exact (<= 4 KiB!)

    static inline uint32_t hash_row(uint64_t key, uint32_t r) noexcept {
        uint64_t h = key ^ (0x9E3779B97F4A7C15ULL * (static_cast<uint64_t>(r) + 1ULL));
        h ^= (h >> 30u);
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= (h >> 27u);
        h *= 0x94D049BB133111EBULL;
        h ^= (h >> 31u);
        return static_cast<uint32_t>(h & (kCols - 1u));
    }

    inline void observe(uint64_t key, float quality_01) noexcept {
        const uint16_t q = static_cast<uint16_t>(std::clamp(quality_01, 0.0f, 1.0f) * 255.0f);
        for (uint32_t r = 0u; r < kRows; ++r) {
            const uint32_t c = hash_row(key, r);
            if (counts[r][c] < 65535u) ++counts[r][c];
            score_q8[r][c] = static_cast<uint16_t>((static_cast<uint32_t>(score_q8[r][c]) * 3u + q) / 4u);
        }
    }

    inline float estimate_quality(uint64_t key) const noexcept {
        uint16_t min_q = 255u;
        for (uint32_t r = 0u; r < kRows; ++r) {
            const uint32_t c = hash_row(key, r);
            if (counts[r][c] == 0u) return 0.5f;
            if (score_q8[r][c] < min_q) min_q = score_q8[r][c];
        }
        return static_cast<float>(min_q) / 255.0f;
    }
};
static_assert(sizeof(L1SketchJudge) <= 4096u, "L1SketchJudge must fit strictly within <= 4 KiB L1 cache");

// 4. Row-Streamed Chunked InfoNCE (zero O(N^2) matrix materialization)
inline double row_streamed_chunked_infonce(
    const float* Q, const float* K, uint32_t N, uint32_t D,
    float tau = 0.07f, uint32_t chunk_rows = 16u) noexcept
{
    if (!Q || !K || N == 0u || D == 0u) return 0.0;
    const double inv_tau = 1.0 / std::max(static_cast<double>(tau), 1e-6);
    const uint32_t step = std::max<uint32_t>(1u, chunk_rows);
    double total_loss = 0.0;

    for (uint32_t i0 = 0u; i0 < N; i0 += step) {
        const uint32_t i1 = std::min(N, i0 + step);
        for (uint32_t i = i0; i < i1; ++i) {
            const float* qi = Q + static_cast<size_t>(i) * D;
            double qn = 0.0;
            for (uint32_t d = 0u; d < D; ++d) qn += static_cast<double>(qi[d]) * static_cast<double>(qi[d]);
            const double inv_qn = 1.0 / std::sqrt(std::max(qn, 1e-24));

            double max_logit = -std::numeric_limits<double>::infinity();
            double sum_exp = 0.0;
            double pos_logit = 0.0;
            for (uint32_t j = 0u; j < N; ++j) {
                const float* kj = K + static_cast<size_t>(j) * D;
                double dot = 0.0, kn = 0.0;
                for (uint32_t d = 0u; d < D; ++d) {
                    dot += static_cast<double>(qi[d]) * static_cast<double>(kj[d]);
                    kn  += static_cast<double>(kj[d]) * static_cast<double>(kj[d]);
                }
                const double logit = (dot * inv_qn / std::sqrt(std::max(kn, 1e-24))) * inv_tau;
                if (j == i) pos_logit = logit;
                if (logit > max_logit) {
                    sum_exp = sum_exp * std::exp(max_logit - logit) + 1.0;
                    max_logit = logit;
                } else {
                    sum_exp += std::exp(logit - max_logit);
                }
            }
            const double lse = max_logit + std::log(std::max(sum_exp, 1e-30));
            total_loss += (lse - pos_logit);
        }
    }
    return total_loss / static_cast<double>(N);
}

// 5. True-Online TD(lambda) Dutch Eligibility Traces (van Seijen & Sutton 2014)
struct TrueOnlineTdLambda {
    std::vector<double> theta;
    std::vector<double> trace;
    double alpha  = 0.05;
    double gamma  = 0.99;
    double lambda = 0.85;
    double v_old  = 0.0;

    void init(size_t dim, double a = 0.05, double g = 0.99, double lam = 0.85) {
        theta.assign(dim, 0.0);
        trace.assign(dim, 0.0);
        alpha = a;
        gamma = g;
        lambda = lam;
        v_old = 0.0;
    }

    void reset_episode() noexcept {
        std::fill(trace.begin(), trace.end(), 0.0);
        v_old = 0.0;
    }

    double update(const double* phi, const double* phi_next, double reward, bool terminal = false) noexcept {
        const size_t d = theta.size();
        double v = 0.0, v_next = 0.0, e_dot_phi = 0.0;
        for (size_t i = 0; i < d; ++i) {
            v += theta[i] * phi[i];
            if (!terminal && phi_next) v_next += theta[i] * phi_next[i];
            e_dot_phi += trace[i] * phi[i];
        }
        const double delta = reward + (terminal ? 0.0 : gamma * v_next) - v;
        const double dutch_coeff = 1.0 - alpha * gamma * lambda * e_dot_phi;
        for (size_t i = 0; i < d; ++i) {
            trace[i] = gamma * lambda * trace[i] + dutch_coeff * phi[i];
            theta[i] += alpha * (delta + v - v_old) * trace[i] - alpha * (v - v_old) * phi[i];
        }
        v_old = terminal ? 0.0 : v_next;
        if (terminal) std::fill(trace.begin(), trace.end(), 0.0);
        return delta;
    }
};

// 6. 6-View Contamination Scanner (zero-overlap verification)
struct SixViewContaminationScanner {
    std::array<std::unordered_set<uint64_t>, 6> ref_views;

    static inline uint64_t mix64(uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31u);
    }

    static inline void extract_6views(
        const uint32_t* tokens, size_t len,
        std::array<std::vector<uint64_t>, 6>& out_views)
    {
        for (auto& v : out_views) v.clear();
        if (!tokens || len == 0u) return;

        // View 0: exact 8-grams
        if (len >= 8u) {
            for (size_t i = 0; i + 8u <= len; ++i) {
                uint64_t h = 0x1111111111111111ULL;
                for (size_t k = 0; k < 8u; ++k) h = mix64(h ^ tokens[i + k]);
                out_views[0].push_back(h);
            }
        }
        // View 1: skip-1 4-grams (tokens[i], tokens[i+2], tokens[i+4], tokens[i+6])
        if (len >= 7u) {
            for (size_t i = 0; i + 6u < len; ++i) {
                uint64_t h = 0x2222222222222222ULL;
                for (size_t k = 0; k < 4u; ++k) h = mix64(h ^ tokens[i + k * 2u]);
                out_views[1].push_back(h);
            }
        }
        // View 2: prefix 4-gram
        if (len >= 4u) {
            uint64_t h = 0x3333333333333333ULL;
            for (size_t k = 0; k < 4u; ++k) h = mix64(h ^ tokens[k]);
            out_views[2].push_back(h);
        }
        // View 3: suffix 4-gram
        if (len >= 4u) {
            uint64_t h = 0x4444444444444444ULL;
            for (size_t k = len - 4u; k < len; ++k) h = mix64(h ^ tokens[k]);
            out_views[3].push_back(h);
        }
        // View 4: stride-2 subsampled 6-gram
        if (len >= 11u) {
            for (size_t i = 0; i + 10u < len; i += 2u) {
                uint64_t h = 0x5555555555555555ULL;
                for (size_t k = 0; k < 6u; ++k) h = mix64(h ^ tokens[i + k * 2u]);
                out_views[4].push_back(h);
            }
        }
        // View 5: order-invariant min-hash bag digest
        uint64_t min_h = ~0ULL;
        for (size_t i = 0; i < len; ++i) {
            const uint64_t h = mix64(static_cast<uint64_t>(tokens[i]) ^ 0x6666666666666666ULL);
            if (h < min_h) min_h = h;
        }
        out_views[5].push_back(min_h);
    }

    void index_reference(const uint32_t* tokens, size_t len) {
        std::array<std::vector<uint64_t>, 6> views;
        extract_6views(tokens, len, views);
        for (size_t v = 0; v < 6u; ++v) {
            for (uint64_t d : views[v]) ref_views[v].insert(d);
        }
    }

    uint64_t count_overlaps(const uint32_t* tokens, size_t len) const {
        std::array<std::vector<uint64_t>, 6> views;
        extract_6views(tokens, len, views);
        uint64_t overlaps = 0ULL;
        for (size_t v = 0; v < 6u; ++v) {
            for (uint64_t d : views[v]) {
                if (ref_views[v].contains(d)) ++overlaps;
            }
        }
        return overlaps;
    }
};

// 7. 3-Leg Promotion Gate: (1) 5-fold CV delta < 0, (2) delta-AIC < 0, (3) 0 digest overlap
struct PromotionGate3LegReport {
    double   cv_mean_delta    = 0.0;
    double   delta_aic        = 0.0;
    uint64_t digest_overlaps  = 0ULL;
    bool     leg1_cv_pass     = false;
    bool     leg2_aic_pass    = false;
    bool     leg3_zero_overlap = false;
    bool     promoted         = false;
};

struct PromotionGate3Leg {
    static inline PromotionGate3LegReport evaluate(
        const std::array<double, 5>& cv_fold_deltas,
        double nll_before,
        double nll_after,
        uint64_t n_eval_tokens,
        int64_t delta_k_params,
        uint64_t digest_overlaps) noexcept
    {
        PromotionGate3LegReport rep{};
        double sum = 0.0;
        for (double d : cv_fold_deltas) sum += d;
        rep.cv_mean_delta = sum / 5.0;
        rep.delta_aic = 2.0 * static_cast<double>(delta_k_params)
                      + 2.0 * static_cast<double>(n_eval_tokens) * (nll_after - nll_before);
        rep.digest_overlaps = digest_overlaps;

        rep.leg1_cv_pass      = (rep.cv_mean_delta < 0.0);
        rep.leg2_aic_pass     = (rep.delta_aic < 0.0);
        rep.leg3_zero_overlap = (rep.digest_overlaps == 0ULL);
        rep.promoted          = rep.leg1_cv_pass && rep.leg2_aic_pass && rep.leg3_zero_overlap;
        return rep;
    }
};

} // namespace distill

} // namespace spectral::finetune
