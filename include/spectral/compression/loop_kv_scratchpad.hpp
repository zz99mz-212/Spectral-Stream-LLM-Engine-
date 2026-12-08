#pragma once
// Spectral-Stream-CPP v12.0 — TALA Bounded Loop-Phase Latent KV Scratchpad
// Complements write-once Pass-0 context KV (zero long-context KV bloat!) with a compact,
// fixed-capacity, zero-decode-alloc ring buffer of recent multi-pass latent KV deltas
// (W_loop tokens x K_max passes x compressed r_kv FP16 latents, <= 2 MB total footprint).
// Allows Pass k >= 1 to attend to both Pass-0 context AND recent tokens' latent loop states.

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../kernels/avx2_primitives.hpp"

namespace spectral::compression {

class LoopKvScratchpad {
public:
    static constexpr uint32_t kDefaultWindowTokens = 16u;
    static constexpr uint32_t kDefaultLatentRank   = 64u;
    static constexpr uint32_t kMaxScratchPasses    = 8u;

    void init(uint32_t num_window_layers,
              uint32_t hidden_dim,
              uint32_t window_tokens = kDefaultWindowTokens,
              uint32_t max_passes    = 4u,
              uint32_t latent_rank   = kDefaultLatentRank)
    {
        num_layers_    = std::max<uint32_t>(1u, num_window_layers);
        hidden_dim_    = std::max<uint32_t>(1u, hidden_dim);
        window_tokens_ = std::clamp<uint32_t>(window_tokens, 1u, 64u);
        max_passes_    = std::clamp<uint32_t>(max_passes, 1u, kMaxScratchPasses);
        latent_rank_   = std::clamp<uint32_t>(latent_rank, 8u, std::min<uint32_t>(128u, hidden_dim_));
        stride_slots_  = window_tokens_ * max_passes_;

        const size_t total_elems = static_cast<size_t>(num_layers_) * stride_slots_ * latent_rank_;
        keys_fp16_.assign(total_elems, 0u);
        vals_fp16_.assign(total_elems, 0u);
        slot_valid_.assign(static_cast<size_t>(num_layers_) * stride_slots_, 0u);
        slot_pos_.assign(static_cast<size_t>(num_layers_) * stride_slots_, 0u);
        write_cursor_.assign(num_layers_, 0u);

        // Pre-allocate small deterministic orthogonal projection scratch (0 allocs during decode!)
        q_lat_.assign(latent_rank_, 0.0f);
        k_lat_.assign(latent_rank_, 0.0f);
        v_lat_.assign(latent_rank_, 0.0f);
        scores_.assign(stride_slots_, 0.0f);
        agg_lat_.assign(latent_rank_, 0.0f);
    }

    void reset() noexcept {
        std::fill(slot_valid_.begin(), slot_valid_.end(), 0u);
        std::fill(write_cursor_.begin(), write_cursor_.end(), 0u);
    }

    bool ready() const noexcept { return !keys_fp16_.empty() && hidden_dim_ > 0u; }
    uint32_t num_layers() const noexcept { return num_layers_; }
    uint32_t latent_rank() const noexcept { return latent_rank_; }
    uint32_t max_passes() const noexcept { return max_passes_; }
    uint32_t window_tokens() const noexcept { return window_tokens_; }

    size_t memory_bytes() const noexcept {
        return (keys_fp16_.size() + vals_fp16_.size()) * sizeof(uint16_t) +
               slot_valid_.size() + slot_pos_.size() * sizeof(uint32_t) +
               (q_lat_.size() + k_lat_.size() + v_lat_.size() + scores_.size() + agg_lat_.size()) * sizeof(float);
    }

    // Fold hidden_dim -> latent_rank via deterministic strided signed folding (O(D), 0 heap allocs!)
    void project_down_zero_alloc(const float* __restrict src, float* __restrict dst_lat) const noexcept {
        const uint32_t r = latent_rank_;
        const uint32_t D = hidden_dim_;
        std::fill_n(dst_lat, r, 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(std::max<uint32_t>(1u, (D + r - 1u) / r)));
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 v_sgn_even = _mm256_setr_ps(scale, -scale, scale, -scale, scale, -scale, scale, -scale);
        const __m256 v_sgn_odd  = _mm256_setr_ps(-scale, scale, -scale, scale, -scale, scale, -scale, scale);
        for (uint32_t fold = 0u, base = 0u; base < D; ++fold, base += r) {
            const uint32_t len = std::min<uint32_t>(r, D - base);
            const float* src_chunk = src + base;
            const __m256 v_sgn = (fold & 1u) ? v_sgn_odd : v_sgn_even;
            uint32_t b = 0u;
            for (; b + 8u <= len; b += 8u) {
                const __m256 v_src = _mm256_loadu_ps(src_chunk + b);
                const __m256 v_dst = _mm256_loadu_ps(dst_lat + b);
                _mm256_storeu_ps(dst_lat + b, _mm256_fmadd_ps(v_sgn, v_src, v_dst));
            }
            for (; b < len; ++b) {
                const float sgn = ((fold ^ (b & 1u)) & 1u) ? -scale : scale;
                dst_lat[b] += sgn * src_chunk[b];
            }
        }
#else
        for (uint32_t fold = 0u, base = 0u; base < D; ++fold, base += r) {
            const uint32_t len = std::min<uint32_t>(r, D - base);
            const float* src_chunk = src + base;
            for (uint32_t b = 0u; b < len; ++b) {
                const float sgn = ((fold ^ (b & 1u)) & 1u) ? -scale : scale;
                dst_lat[b] += sgn * src_chunk[b];
            }
        }
#endif
    }

    // Unfold latent_rank -> hidden_dim (exact adjoint of project_down_zero_alloc, adds alpha * result)
    void project_up_add_zero_alloc(const float* __restrict src_lat, float alpha, float* __restrict dst_out) const noexcept {
        if (alpha == 0.0f) return;
        const uint32_t r = latent_rank_;
        const uint32_t D = hidden_dim_;
        const float scale = alpha / std::sqrt(static_cast<float>(std::max<uint32_t>(1u, (D + r - 1u) / r)));
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 v_sgn_even = _mm256_setr_ps(scale, -scale, scale, -scale, scale, -scale, scale, -scale);
        const __m256 v_sgn_odd  = _mm256_setr_ps(-scale, scale, -scale, scale, -scale, scale, -scale, scale);
        for (uint32_t fold = 0u, base = 0u; base < D; ++fold, base += r) {
            const uint32_t len = std::min<uint32_t>(r, D - base);
            float* dst_chunk = dst_out + base;
            const __m256 v_sgn = (fold & 1u) ? v_sgn_odd : v_sgn_even;
            uint32_t b = 0u;
            for (; b + 8u <= len; b += 8u) {
                const __m256 v_lat = _mm256_loadu_ps(src_lat + b);
                const __m256 v_dst = _mm256_loadu_ps(dst_chunk + b);
                _mm256_storeu_ps(dst_chunk + b, _mm256_fmadd_ps(v_sgn, v_lat, v_dst));
            }
            for (; b < len; ++b) {
                const float sgn = ((fold ^ (b & 1u)) & 1u) ? -scale : scale;
                dst_chunk[b] += sgn * src_lat[b];
            }
        }
#else
        for (uint32_t fold = 0u, base = 0u; base < D; ++fold, base += r) {
            const uint32_t len = std::min<uint32_t>(r, D - base);
            float* dst_chunk = dst_out + base;
            for (uint32_t b = 0u; b < len; ++b) {
                const float sgn = ((fold ^ (b & 1u)) & 1u) ? -scale : scale;
                dst_chunk[b] += sgn * src_lat[b];
            }
        }
#endif
    }

    // Write compressed loop-phase KV delta for (layer_rel, pass_idx, token_pos) — 0 heap allocs!
    void write_loop_kv_zero_alloc(
        uint32_t layer_rel, uint32_t pass_idx, uint32_t token_pos,
        const float* __restrict k_vec, const float* __restrict v_vec) noexcept
    {
        if (!ready() || !k_vec || !v_vec || layer_rel >= num_layers_) return;
        const uint32_t p = std::min<uint32_t>(pass_idx, max_passes_ - 1u);
        const uint32_t tok_slot = token_pos % window_tokens_;
        const uint32_t slot = tok_slot * max_passes_ + p;
        const size_t meta_idx = static_cast<size_t>(layer_rel) * stride_slots_ + slot;

        project_down_zero_alloc(k_vec, k_lat_.data());
        project_down_zero_alloc(v_vec, v_lat_.data());

        uint16_t* kdst = keys_fp16_.data() + meta_idx * latent_rank_;
        uint16_t* vdst = vals_fp16_.data() + meta_idx * latent_rank_;
        uint32_t j = 0u;
#if defined(__AVX2__) && defined(__F16C__)
        for (; j + 8u <= latent_rank_; j += 8u) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(kdst + j),
                             _mm256_cvtps_ph(_mm256_loadu_ps(k_lat_.data() + j), _MM_FROUND_TO_NEAREST_INT));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(vdst + j),
                             _mm256_cvtps_ph(_mm256_loadu_ps(v_lat_.data() + j), _MM_FROUND_TO_NEAREST_INT));
        }
#endif
        for (; j < latent_rank_; ++j) {
            kdst[j] = spectral::simd::float_to_f16(k_lat_[j]);
            vdst[j] = spectral::simd::float_to_f16(v_lat_[j]);
        }
        slot_pos_[meta_idx]   = token_pos;
        slot_valid_[meta_idx] = 1u;
    }

    // Attend over all valid causal loop-phase KV slots (pos <= cur_pos) and add residual to attn_out — 0 heap allocs!
    bool attend_and_add_zero_alloc(
        uint32_t layer_rel, uint32_t cur_pos,
        const float* __restrict q_vec,
        float blend_alpha,
        float* __restrict attn_out_inout) noexcept
    {
        if (!ready() || !q_vec || !attn_out_inout || layer_rel >= num_layers_ || blend_alpha <= 0.0f) {
            return false;
        }
        project_down_zero_alloc(q_vec, q_lat_.data());

        const size_t base_meta = static_cast<size_t>(layer_rel) * stride_slots_;
        const float inv_sqrt_r = 1.0f / std::sqrt(static_cast<float>(latent_rank_));

        float max_sc = -1e30f;
        uint32_t valid_cnt = 0u;
        for (uint32_t s = 0u; s < stride_slots_; ++s) {
            const size_t mi = base_meta + s;
            if (!slot_valid_[mi] || slot_pos_[mi] > cur_pos) {
                scores_[s] = -1e30f;
                continue;
            }
            const uint16_t* ks = keys_fp16_.data() + mi * latent_rank_;
#if defined(__AVX2__) && defined(__FMA__)
            __m256 v_acc0 = _mm256_setzero_ps();
            __m256 v_acc1 = _mm256_setzero_ps();
            uint32_t j = 0u;
            for (; j + 16u <= latent_rank_; j += 16u) {
                const __m256 k0 = spectral::simd::unpack_f16x8_avx2(ks + j);
                const __m256 k1 = spectral::simd::unpack_f16x8_avx2(ks + j + 8u);
                v_acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_lat_.data() + j),      k0, v_acc0);
                v_acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_lat_.data() + j + 8u), k1, v_acc1);
            }
            v_acc0 = _mm256_add_ps(v_acc0, v_acc1);
            for (; j + 8u <= latent_rank_; j += 8u) {
                const __m256 k0 = spectral::simd::unpack_f16x8_avx2(ks + j);
                v_acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_lat_.data() + j), k0, v_acc0);
            }
            float raw_dot = spectral::simd::hsum256_ps(v_acc0);
            for (; j < latent_rank_; ++j) {
                raw_dot += q_lat_[j] * spectral::simd::f16_to_float(ks[j]);
            }
            const float dot = raw_dot * inv_sqrt_r;
#else
            for (uint32_t j = 0u; j < latent_rank_; ++j) k_lat_[j] = spectral::simd::f16_to_float(ks[j]);
            const float dot = spectral::simd::dot_f32_avx2(q_lat_.data(), k_lat_.data(), latent_rank_) * inv_sqrt_r;
#endif
            scores_[s] = dot;
            if (dot > max_sc) max_sc = dot;
            ++valid_cnt;
        }
        if (valid_cnt == 0u) return false;

        float sum_w = 0.0f;
        for (uint32_t s = 0u; s < stride_slots_; ++s) {
            if (scores_[s] <= -1e29f) {
                scores_[s] = 0.0f;
            } else {
                const float w = std::exp(std::clamp(scores_[s] - max_sc, -30.0f, 0.0f));
                scores_[s] = w;
                sum_w += w;
            }
        }
        if (sum_w <= 1e-12f) return false;
        const float inv_sum = 1.0f / sum_w;

        std::fill(agg_lat_.begin(), agg_lat_.end(), 0.0f);
        for (uint32_t s = 0u; s < stride_slots_; ++s) {
            const float w = scores_[s] * inv_sum;
            if (w <= 1e-7f) continue;
            const size_t mi = base_meta + s;
            const uint16_t* vs = vals_fp16_.data() + mi * latent_rank_;
            uint32_t j = 0u;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256 vw = _mm256_set1_ps(w);
            for (; j + 8u <= latent_rank_; j += 8u) {
                const __m256 vv  = spectral::simd::unpack_f16x8_avx2(vs + j);
                const __m256 agg = _mm256_loadu_ps(agg_lat_.data() + j);
                _mm256_storeu_ps(agg_lat_.data() + j, _mm256_fmadd_ps(vw, vv, agg));
            }
#endif
            for (; j < latent_rank_; ++j) {
                agg_lat_[j] += w * spectral::simd::f16_to_float(vs[j]);
            }
        }

        project_up_add_zero_alloc(agg_lat_.data(), blend_alpha, attn_out_inout);
        return true;
    }

private:
    uint32_t num_layers_    = 0u;
    uint32_t hidden_dim_    = 0u;
    uint32_t window_tokens_ = kDefaultWindowTokens;
    uint32_t max_passes_    = 4u;
    uint32_t latent_rank_   = kDefaultLatentRank;
    uint32_t stride_slots_  = 0u;

    std::vector<uint16_t> keys_fp16_;
    std::vector<uint16_t> vals_fp16_;
    std::vector<uint8_t>  slot_valid_;
    std::vector<uint32_t> slot_pos_;
    std::vector<uint32_t> write_cursor_;

    std::vector<float> q_lat_;
    std::vector<float> k_lat_;
    std::vector<float> v_lat_;
    std::vector<float> scores_;
    std::vector<float> agg_lat_;
};

} // namespace spectral::compression
