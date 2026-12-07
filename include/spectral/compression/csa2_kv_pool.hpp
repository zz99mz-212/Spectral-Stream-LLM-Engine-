#pragma once
// Spectral-Stream-CPP v12.0 (B-11 Fix): Exact `890 B/tok` DeepSeek-V4.1-Flash CSA2 KV Hierarchy
// Preserves backward-compatible `Csa2KvPool` (uses `kernels::SPECTRAL_SPLITMIX_GAMMA`)
// and implements ground-truth `Csa2KvHierarchy`:
//   1. Per-layer SWA-128 Ring Buffer (`43 x 128` slots of FP8 E4M3 + 1x32 UE8M0 = 528 B/slot = 2.91 MB)
//   2. 4-source shared `K=V` latent pool (`kv_source = {2, 8, 14, 20}`):
//      - `FP4 E2M1 (256 B) + 1x16 FP8 E4M3 scales (32 B) = 288 B/latent`
//      - Layers 2, 8, 14 (2:1 pooling) maintain 1-token pending buffer (FI-08: odd tokens buffered, never dropped)
//      - Layer 20 (1:1 pooling): 1 latent/tok -> `(0.5+0.5+0.5+1.0) * 288 = 720 B/tok`
//   3. 8-source `LightningIndexerF4` (`index_source = {2, 8, 14, 20, 24, 28, 32, 36}`):
//      - Compressed keys on `{2, 8, 14, 20}`: `FP4 E2M1 (64 B) + 1x32 UE8M0 (4 B) = 68 B/latent -> 170 B/tok`
//      - L20 `2048 x 8` hierarchical candidate block pre-filter shared with L24/28/32/36 (`index_topk = 512`)
//   4. Exact Global Byte Rate: `720 + 170 = 890 B/tok` (< 0.89 GB at 1M context), ZERO heap allocs in decode!

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

#include "../kernels/avx2_primitives.hpp"
#include "kv_cache_compressor.hpp"
#include "lightning_indexer.hpp"

namespace spectral::compression {

// ============================================================================
// Preserved Backward-Compatible Csa2KvPool (fixing B-16 SplitMix64 constant)
// ============================================================================
struct Csa2KvPoolConfig {
    size_t num_layers = 40;
    size_t head_dim = 128;
    size_t max_tokens = 4096;
    std::vector<uint32_t> kv_source_layer_ids = {2, 8, 14, 20};
    bool encoder_2x_pooling = true;
};

class Csa2KvPool {
public:
    explicit Csa2KvPool(const Csa2KvPoolConfig& cfg)
        : cfg_(cfg), layer_to_pool_(cfg.num_layers, 0) {
        if (cfg_.kv_source_layer_ids.empty()) {
            cfg_.kv_source_layer_ids = {0};
        }
        pools_.reserve(cfg_.kv_source_layer_ids.size());
        for (size_t i = 0; i < cfg_.kv_source_layer_ids.size(); ++i) {
            pools_.emplace_back(
                cfg_.head_dim,
                cfg_.max_tokens,
                0x4B563242ULL ^ (static_cast<uint64_t>(i) * kernels::SPECTRAL_SPLITMIX_GAMMA));
        }
        for (size_t l = 0; l < cfg_.num_layers; ++l) {
            size_t best_idx = 0;
            for (size_t i = 0; i < cfg_.kv_source_layer_ids.size(); ++i) {
                if (cfg_.kv_source_layer_ids[i] <= l) best_idx = i;
            }
            layer_to_pool_[l] = best_idx;
        }
    }

    bool is_kv_source_layer(size_t layer_idx) const noexcept {
        for (uint32_t id : cfg_.kv_source_layer_ids) {
            if (id == layer_idx) return true;
        }
        return false;
    }

    size_t pool_index_for_layer(size_t layer_idx) const noexcept {
        return layer_to_pool_[layer_idx % layer_to_pool_.size()];
    }

    size_t num_allocated_pools() const noexcept { return pools_.size(); }

    void append_for_layer(size_t layer_idx, size_t token_pos, const float* k, const float* v) {
        if (!is_kv_source_layer(layer_idx)) return;
        if (cfg_.encoder_2x_pooling && layer_idx < cfg_.num_layers / 2 && (token_pos & 1u) != 0) {
            return;
        }
        pools_[pool_index_for_layer(layer_idx)].append_token(k, v);
    }

    KvPolar2BitCache& pool_for_layer(size_t layer_idx) noexcept {
        return pools_[pool_index_for_layer(layer_idx)];
    }

    const KvPolar2BitCache& pool_for_layer(size_t layer_idx) const noexcept {
        return pools_[pool_index_for_layer(layer_idx)];
    }

    size_t total_kv_bytes() const noexcept {
        size_t total = 0;
        for (const auto& p : pools_) total += p.serialized_nbytes();
        return total;
    }

private:
    Csa2KvPoolConfig cfg_;
    std::vector<size_t> layer_to_pool_;
    std::vector<KvPolar2BitCache> pools_;
};

// ============================================================================
// v12.0 Ground-Truth Csa2KvHierarchy (`890 B/tok` Global + `2.91 MB` SWA-128)
// ============================================================================
struct Csa2KvHierarchyConfig {
    uint32_t num_backbone_layers   = 40;
    uint32_t num_mtp_layers        = 3;
    uint32_t sliding_window        = 128;
    uint32_t head_dim              = 512;
    uint32_t num_attn_heads        = 64;
    uint32_t index_n_heads         = 32;
    uint32_t index_head_dim        = 128;
    uint32_t index_topk            = 512;
    uint32_t candidate_source_id   = 20;
    uint32_t candidate_topk_blocks = 2048;
    uint32_t candidate_block_size  = 8;
    size_t   max_latents_per_pool  = 4096;

    std::array<uint8_t, 4> kv_source_layer_ids    = {2, 8, 14, 20};
    std::array<uint8_t, 8> index_source_layer_ids = {2, 8, 14, 20, 24, 28, 32, 36};
    std::array<uint8_t, 43> compress_ratios = []() constexpr {
        std::array<uint8_t, 43> r{};
        for (size_t i = 2; i <= 19; ++i) r[i] = 2u;
        for (size_t i = 20; i <= 39; ++i) r[i] = 1u;
        return r;
    }();
    bool enable_weyl_dither = true; // Wave 4/5: Low-Discrepancy Integer Weyl Dithering for FP4 KV
};

// ============================================================================
// Wave 4/5: Low-Discrepancy Integer Weyl Dithering for FP4 E2M1 KV Cache
// ============================================================================
// Uses the 32-bit fixed-point golden-ratio Weyl sequence:
//   u_k = frac(k * phi^{-1}) = (uint32_t(k) * 2654435769u) / 2^32 in [0, 1)
// Discrepancy is O((log N)/N) vs O(1/sqrt(N)) for PRNGs, guaranteeing unbiased
// stochastic rounding across non-uniform FP4 E2M1 intervals and suppressing
// correlated rounding-error drift in long-context attention dot products.
inline constexpr uint32_t kWeylPhiInvU32 = 2654435769u; // floor(2^32 * (sqrt(5)-1)/2)

inline float weyl_phi_inv_unit(uint64_t k) noexcept {
    const uint32_t w = static_cast<uint32_t>(k) * kWeylPhiInvU32;
    return static_cast<float>(w) * (1.0f / 4294967296.0f);
}

inline uint8_t weyl_dither_quant_fp4_nibble(float z, uint64_t weyl_idx) noexcept {
    static constexpr float kMagLevels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint8_t sbit = (z < 0.0f) ? 8u : 0u;
    const float az = std::abs(z);
    if (az >= 6.0f) return static_cast<uint8_t>(sbit | 7u);
    if (az <= 0.0f) return sbit;

    uint8_t lo = 0u;
    if      (az < 0.5f) lo = 0u;
    else if (az < 1.0f) lo = 1u;
    else if (az < 1.5f) lo = 2u;
    else if (az < 2.0f) lo = 3u;
    else if (az < 3.0f) lo = 4u;
    else if (az < 4.0f) lo = 5u;
    else                lo = 6u;

    const float v_lo = kMagLevels[lo];
    const float step = kMagLevels[lo + 1u] - v_lo;
    const float frac = (az - v_lo) / step; // in [0, 1)
    const float u    = weyl_phi_inv_unit(weyl_idx);
    const uint8_t mag = (frac > u) ? static_cast<uint8_t>(lo + 1u) : lo;
    return static_cast<uint8_t>(sbit | mag);
}

// Quantize `dim` floats into wire-compatible FP4 E2M1 (dim/2 B) + 1x16 E4M3 scales (dim/16 B)
// using low-discrepancy golden-ratio Weyl dithering (0 extra bytes, exact 890 B/tok preserved!).
inline void weyl_dither_quant_fp4(
    const float* __restrict src,
    uint32_t dim,
    uint64_t weyl_base_idx,
    uint8_t* __restrict fp4_out,
    uint8_t* __restrict scales_e4m3_out) noexcept
{
    const uint32_t n_grp = dim / 16u;
    for (uint32_t g = 0u; g < n_grp; ++g) {
        const float* x = src + g * 16u;
        const float max_a = kv_detail::max_abs_16_avx2(x);
        const uint8_t sb = kv_detail::encode_pos_e4m3(std::max(max_a / 6.0f, 1e-6f));
        scales_e4m3_out[g] = sb;
        const float inv_s = 1.0f / std::max(kv_detail::kE4M3Lut[sb], 1e-8f);
        uint8_t* dst = fp4_out + g * 8u;
        const uint64_t g_base = weyl_base_idx + static_cast<uint64_t>(g) * 16ULL;
        for (uint32_t b = 0u; b < 8u; ++b) {
            const uint8_t lo = weyl_dither_quant_fp4_nibble(x[2u * b] * inv_s, g_base + 2u * b);
            const uint8_t hi = weyl_dither_quant_fp4_nibble(x[2u * b + 1u] * inv_s, g_base + 2u * b + 1u);
            dst[b] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

class Csa2KvHierarchy {
public:
    explicit Csa2KvHierarchy(const Csa2KvHierarchyConfig& cfg = {})
        : cfg_(cfg),
          total_layers_(cfg.num_backbone_layers + cfg.num_mtp_layers),
          swa_fp8_bytes_(cfg.head_dim),
          swa_scale_bytes_(cfg.head_dim / 32u),
          swa_slot_bytes_(swa_fp8_bytes_ + swa_scale_bytes_),
          latent_fp4_bytes_(cfg.head_dim / 2u),
          latent_scale_bytes_(cfg.head_dim / 16u),
          latent_bytes_(latent_fp4_bytes_ + latent_scale_bytes_),
          swa_fp8_(size_t(total_layers_) * cfg.sliding_window * swa_fp8_bytes_, 0u),
          swa_ue8m0_(size_t(total_layers_) * cfg.sliding_window * swa_scale_bytes_, 0u),
          swa_write_pos_(total_layers_, 0u),
          swa_valid_count_(total_layers_, 0u),
          l20_candidates_(std::min(cfg.max_latents_per_pool,
                          size_t(cfg.candidate_topk_blocks) * cfg.candidate_block_size), 0u),
          topk_scratch_(cfg.index_topk, 0u),
          merged_kv_scratch_(cfg.head_dim, 0.0f),
          merged_idx_scratch_(cfg.index_head_dim, 0.0f),
          deq_slot_scratch_(cfg.head_dim, 0.0f)
    {
        for (size_t p = 0; p < 4; ++p) {
            const uint8_t layer_id = cfg_.kv_source_layer_ids[p];
            pools_[p].source_layer = layer_id;
            pools_[p].compress_ratio = (layer_id < cfg_.compress_ratios.size())
                ? cfg_.compress_ratios[layer_id] : uint8_t(1);
            pools_[p].max_latents = cfg_.max_latents_per_pool;
            pools_[p].kv_fp4.assign(cfg_.max_latents_per_pool * latent_fp4_bytes_, 0u);
            pools_[p].kv_e4m3_scales.assign(cfg_.max_latents_per_pool * latent_scale_bytes_, 0u);
            pools_[p].pending_kv.assign(cfg_.head_dim, 0.0f);
            pools_[p].pending_k_idx.assign(cfg_.index_head_dim, 0.0f);
            pools_[p].indexer = std::make_unique<LightningIndexerF4>(
                cfg_.max_latents_per_pool,
                cfg_.index_head_dim,
                cfg_.index_n_heads,
                cfg_.candidate_block_size,
                cfg_.candidate_topk_blocks,
                cfg_.index_topk);
        }
    }

    void reset() noexcept {
        std::fill(swa_write_pos_.begin(), swa_write_pos_.end(), 0u);
        std::fill(swa_valid_count_.begin(), swa_valid_count_.end(), 0u);
        for (auto& p : pools_) {
            p.num_latents = 0;
            p.pending_valid = false;
            p.pending_gate = 0.0f;
            p.pending_energy = 0.0f;
            if (p.indexer) p.indexer->reset();
        }
        l20_candidate_count_ = 0;
    }

    // Topology queries
    int pool_index_for_kv_source(uint32_t layer_idx) const noexcept {
        for (int p = 0; p < 4; ++p) {
            if (cfg_.kv_source_layer_ids[p] == layer_idx) return p;
        }
        return -1;
    }

    int pool_index_for_layer(uint32_t layer_idx) const noexcept {
        if (layer_idx >= total_layers_) return -1;
        if (layer_idx < cfg_.compress_ratios.size() && cfg_.compress_ratios[layer_idx] == 0u) {
            return -1; // Layers 0, 1, and MTP 40..42 are strictly SWA-only!
        }
        int best = -1;
        for (int p = 0; p < 4; ++p) {
            if (cfg_.kv_source_layer_ids[p] <= layer_idx) best = p;
        }
        return best;
    }

    bool is_kv_source_layer(uint32_t layer_idx) const noexcept {
        return pool_index_for_kv_source(layer_idx) >= 0;
    }

    bool is_index_source_layer(uint32_t layer_idx) const noexcept {
        for (uint8_t id : cfg_.index_source_layer_ids) {
            if (id == layer_idx) return true;
        }
        return false;
    }

    // Exact byte accounting per token & SWA fixed size
    size_t swa_slot_bytes() const noexcept { return swa_slot_bytes_; } // 528 B
    size_t swa_total_bytes() const noexcept {
        return size_t(total_layers_) * cfg_.sliding_window * swa_slot_bytes_; // 43 * 128 * 528 = 2,906,112 B
    }
    size_t kv_bytes_per_latent() const noexcept { return latent_bytes_; } // 288 B
    size_t indexer_bytes_per_latent() const noexcept {
        return pools_[0].indexer ? pools_[0].indexer->bytes_per_latent() : 68u; // 68 B
    }
    size_t exact_global_bytes_per_token() const noexcept {
        // 3 pools @ 2:1 (0.5 each) + 1 pool @ 1:1 (1.0) = 2.5 latents/tok -> 2.5 * (288 + 68) = 890 B/tok
        double latents_per_tok = 0.0;
        for (const auto& p : pools_) {
            latents_per_tok += (p.compress_ratio == 2u) ? 0.5 : 1.0;
        }
        return static_cast<size_t>(std::llround(
            latents_per_tok * static_cast<double>(kv_bytes_per_latent() + indexer_bytes_per_latent())));
    }

    size_t total_global_stored_bytes() const noexcept {
        size_t total = 0;
        for (const auto& p : pools_) {
            total += p.num_latents * latent_bytes_;
            if (p.indexer) total += p.indexer->serialized_nbytes();
        }
        return total;
    }

    size_t pool_num_latents(int pool_idx) const noexcept {
        return (pool_idx >= 0 && pool_idx < 4) ? pools_[pool_idx].num_latents : 0u;
    }

    bool pool_has_pending(int pool_idx) const noexcept {
        return (pool_idx >= 0 && pool_idx < 4) ? pools_[pool_idx].pending_valid : false;
    }

    size_t swa_valid_count(uint32_t layer_idx) const noexcept {
        return (layer_idx < total_layers_) ? swa_valid_count_[layer_idx] : 0u;
    }

    // Append token KV [head_dim] (and optional indexer key [index_head_dim]) for `layer_idx`.
    // Zero heap allocations!
    bool append_token(
        uint32_t layer_idx,
        const float* kv_vec,                  // [head_dim = 512]
        const float* k_idx_or_null = nullptr, // [index_head_dim = 128] on kv_source layers
        float gate_score = 0.0f) noexcept
    {
        if (!kv_vec || layer_idx >= total_layers_) return false;

        // 1. Always write into per-layer SWA-128 ring buffer (constant O(1) memory)
        const size_t slot = swa_write_pos_[layer_idx] % cfg_.sliding_window;
        const size_t base_slot = size_t(layer_idx) * cfg_.sliding_window + slot;
        kv_detail::quantize_fp8_ue8m0_32(
            kv_vec,
            cfg_.head_dim,
            swa_fp8_.data() + base_slot * swa_fp8_bytes_,
            swa_ue8m0_.data() + base_slot * swa_scale_bytes_);
        swa_write_pos_[layer_idx] = (swa_write_pos_[layer_idx] + 1u) % cfg_.sliding_window;
        if (swa_valid_count_[layer_idx] < cfg_.sliding_window) {
            ++swa_valid_count_[layer_idx];
        }

        // 2. If layer_idx is a KV source layer, update compressed pool + pending buffer + indexer cache
        const int p_idx = pool_index_for_kv_source(layer_idx);
        if (p_idx < 0) return true;

        LatentPool& pool = pools_[p_idx];
        if (pool.compress_ratio == 2u) {
            if (!pool.pending_valid) {
                // Odd token: store in 1-token pending buffer (FI-08: never dropped!)
                std::memcpy(pool.pending_kv.data(), kv_vec, cfg_.head_dim * sizeof(float));
                if (k_idx_or_null) {
                    std::memcpy(pool.pending_k_idx.data(), k_idx_or_null, cfg_.index_head_dim * sizeof(float));
                    pool.pending_has_idx = true;
                } else {
                    pool.pending_has_idx = false;
                }
                pool.pending_gate = gate_score;
                pool.pending_energy = spectral::simd::dot_f32_avx2(kv_vec, kv_vec, cfg_.head_dim);
                pool.pending_valid = true;
                return true;
            }
            // Even token completes pair: AVX2 FMA softmax-gated 2-to-1 merge with
            // F1 Active-Aero Anchor-Curvature Protection (L2 energy/curvature ratio weighting)
            const float cur_energy = spectral::simd::dot_f32_avx2(kv_vec, kv_vec, cfg_.head_dim);
            const float n0 = std::sqrt(std::max(pool.pending_energy, 0.0f));
            const float n1 = std::sqrt(std::max(cur_energy, 0.0f));
            const float n_mean = 0.5f * (n0 + n1) + 1e-8f;
            const float aero0 = std::clamp(n0 / n_mean, 0.25f, 1.75f);
            const float aero1 = std::clamp(n1 / n_mean, 0.25f, 1.75f);

            const float mx = std::max(pool.pending_gate, gate_score);
            const float e0 = std::exp(pool.pending_gate - mx) * aero0;
            const float e1 = std::exp(gate_score - mx) * aero1;
            const float inv = 1.0f / (e0 + e1);
            const float w0 = e0 * inv;
            const float w1 = e1 * inv;
            const __m256 vw0 = _mm256_set1_ps(w0);
            const __m256 vw1 = _mm256_set1_ps(w1);
            uint32_t d = 0;
            for (; d + 8u <= cfg_.head_dim; d += 8u) {
                const __m256 p0 = _mm256_mul_ps(vw0, _mm256_loadu_ps(pool.pending_kv.data() + d));
                _mm256_storeu_ps(merged_kv_scratch_.data() + d,
                                 _mm256_fmadd_ps(vw1, _mm256_loadu_ps(kv_vec + d), p0));
            }
            for (; d < cfg_.head_dim; ++d) {
                merged_kv_scratch_[d] = w0 * pool.pending_kv[d] + w1 * kv_vec[d];
            }
            if (pool.pending_has_idx && k_idx_or_null) {
                uint32_t di = 0;
                for (; di + 8u <= cfg_.index_head_dim; di += 8u) {
                    const __m256 p0 = _mm256_mul_ps(vw0, _mm256_loadu_ps(pool.pending_k_idx.data() + di));
                    _mm256_storeu_ps(merged_idx_scratch_.data() + di,
                                     _mm256_fmadd_ps(vw1, _mm256_loadu_ps(k_idx_or_null + di), p0));
                }
                for (; di < cfg_.index_head_dim; ++di) {
                    merged_idx_scratch_[di] = w0 * pool.pending_k_idx[di] + w1 * k_idx_or_null[di];
                }
            }
            const bool idx_ok = pool.pending_has_idx && k_idx_or_null;
            pool.pending_valid = false;
            pool.pending_has_idx = false;
            return append_compressed_latent(
                pool, merged_kv_scratch_.data(), idx_ok ? merged_idx_scratch_.data() : k_idx_or_null);
        }

        // compress_ratio == 1 (Layer 20)
        return append_compressed_latent(pool, kv_vec, k_idx_or_null);
    }

    // L20 2048x8 candidate block pre-filtering (updates internal `l20_candidates_` buffer, 0 heap allocs!)
    size_t compute_l20_candidates(const float* q_idx_heads,
                                  const float* head_weights = nullptr,
                                  bool single_head_q = false) noexcept {
        const int p20 = pool_index_for_kv_source(cfg_.candidate_source_id);
        if (p20 < 0 || !pools_[p20].indexer) {
            l20_candidate_count_ = 0;
            return 0;
        }
        l20_candidate_count_ = pools_[p20].indexer->select_candidate_positions_l20(
            q_idx_heads, head_weights, single_head_q,
            l20_candidates_.data(), l20_candidates_.size());
        return l20_candidate_count_;
    }

    size_t l20_candidate_count() const noexcept { return l20_candidate_count_; }
    const uint32_t* l20_candidates_data() const noexcept { return l20_candidates_.data(); }

    // Select fine top-512 positions for any index_source layer (using L20 candidates when layer >= 24)
    size_t select_indexer_topk(uint32_t layer_idx,
                               const float* q_idx_heads,
                               const float* head_weights,
                               bool single_head_q,
                               uint32_t* topk_out,
                               size_t max_topk_out) noexcept {
        const int p_idx = pool_index_for_layer(layer_idx);
        if (p_idx < 0 || !pools_[p_idx].indexer) return 0;
        const bool use_l20_cand = (layer_idx >= 24u && l20_candidate_count_ > 0u);
        return pools_[p_idx].indexer->select_topk_from_candidates(
            q_idx_heads, head_weights, single_head_q,
            use_l20_cand ? l20_candidates_.data() : nullptr,
            use_l20_cand ? l20_candidate_count_ : 0u,
            topk_out, max_topk_out);
    }

    // Dequantize one stored compressed latent [head_dim]
    bool read_compressed_latent(int pool_idx, size_t latent_idx, float* out_kv) const noexcept {
        if (pool_idx < 0 || pool_idx >= 4 || !out_kv) return false;
        const LatentPool& pool = pools_[pool_idx];
        if (latent_idx >= pool.num_latents) return false;
        kv_detail::dequantize_fp4_e4m3_16(
            pool.kv_fp4.data() + latent_idx * latent_fp4_bytes_,
            pool.kv_e4m3_scales.data() + latent_idx * latent_scale_bytes_,
            cfg_.head_dim,
            out_kv);
        return true;
    }

    // Dequantize one SWA-128 slot (`ring_slot` in 0..swa_valid_count-1)
    bool read_swa_slot(uint32_t layer_idx, size_t ring_slot, float* out_kv) const noexcept {
        if (layer_idx >= total_layers_ || ring_slot >= swa_valid_count_[layer_idx] || !out_kv) return false;
        const size_t base_slot = size_t(layer_idx) * cfg_.sliding_window + ring_slot;
        kv_detail::dequantize_fp8_ue8m0_32(
            swa_fp8_.data() + base_slot * swa_fp8_bytes_,
            swa_ue8m0_.data() + base_slot * swa_scale_bytes_,
            cfg_.head_dim,
            out_kv);
        return true;
    }

    // Zero-alloc attention over layer's SWA-128 + compressed pool + odd pending buffer (`attn_sink[64]`!)
    void attend_layer_online_softmax(
        uint32_t layer_idx,
        const float* q_heads,    // [num_heads * head_dim]
        const float* attn_sink,  // [num_heads] or nullptr
        float* o_heads,          // [num_heads * head_dim]
        uint32_t num_heads,
        float softmax_scale,
        const uint32_t* opt_selected_latents = nullptr,
        size_t num_selected_latents = 0) noexcept
    {
        if (layer_idx >= total_layers_ || !q_heads || !o_heads || num_heads == 0) return;

        const int p_idx = pool_index_for_layer(layer_idx);
        const size_t swa_n = swa_valid_count_[layer_idx];

        for (uint32_t h = 0; h < num_heads; ++h) {
            const float* q = q_heads + size_t(h) * cfg_.head_dim;
            float* o = o_heads + size_t(h) * cfg_.head_dim;
            std::fill_n(o, cfg_.head_dim, 0.0f);

            float m_max = attn_sink ? attn_sink[h] : -1e30f;
            float sum_exp = attn_sink ? 1.0f : 0.0f;

            auto accum_vec = [&](const float* kv) noexcept {
                const float score = spectral::simd::dot_f32_avx2(q, kv, cfg_.head_dim) * softmax_scale;
                const float m_new = std::max(m_max, score);
                const float alpha = std::exp(m_max - m_new);
                const float p = std::exp(score - m_new);
                sum_exp = sum_exp * alpha + p;
                const __m256 valpha = _mm256_set1_ps(alpha);
                const __m256 vp = _mm256_set1_ps(p);
                uint32_t d = 0;
                for (; d + 8u <= cfg_.head_dim; d += 8u) {
                    const __m256 vo = _mm256_mul_ps(_mm256_loadu_ps(o + d), valpha);
                    _mm256_storeu_ps(o + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(kv + d), vo));
                }
                for (; d < cfg_.head_dim; ++d) {
                    o[d] = o[d] * alpha + p * kv[d];
                }
                m_max = m_new;
            };

            // 1. SWA-128 local window (exact post-RoPE FP8 slots)
            for (size_t s = 0; s < swa_n; ++s) {
                read_swa_slot(layer_idx, s, deq_slot_scratch_.data());
                accum_vec(deq_slot_scratch_.data());
            }

            // 2. Compressed shared K=V latent pool (if layer has compressed KV)
            if (p_idx >= 0) {
                const LatentPool& pool = pools_[p_idx];
                if (opt_selected_latents && num_selected_latents > 0) {
                    for (size_t i = 0; i < num_selected_latents; ++i) {
                        const uint32_t lid = opt_selected_latents[i];
                        if (lid < pool.num_latents) {
                            read_compressed_latent(p_idx, lid, deq_slot_scratch_.data());
                            accum_vec(deq_slot_scratch_.data());
                        }
                    }
                } else {
                    for (size_t lid = 0; lid < pool.num_latents; ++lid) {
                        read_compressed_latent(p_idx, lid, deq_slot_scratch_.data());
                        accum_vec(deq_slot_scratch_.data());
                    }
                }
                // 3. Odd-token pending buffer (FI-08: odd token is NEVER dropped!)
                if (pool.pending_valid) {
                    accum_vec(pool.pending_kv.data());
                }
            }

            const float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            const __m256 vinv = _mm256_set1_ps(inv);
            uint32_t d = 0;
            for (; d + 8u <= cfg_.head_dim; d += 8u) {
                _mm256_storeu_ps(o + d, _mm256_mul_ps(_mm256_loadu_ps(o + d), vinv));
            }
            for (; d < cfg_.head_dim; ++d) o[d] *= inv;
        }
    }

private:
    struct LatentPool {
        uint8_t source_layer = 0;
        uint8_t compress_ratio = 1;
        size_t max_latents = 0;
        size_t num_latents = 0;
        AlignedVec<uint8_t> kv_fp4;
        AlignedVec<uint8_t> kv_e4m3_scales;

        bool pending_valid = false;
        bool pending_has_idx = false;
        float pending_gate = 0.0f;
        float pending_energy = 0.0f;
        AlignedVec<float> pending_kv;
        AlignedVec<float> pending_k_idx;

        std::unique_ptr<LightningIndexerF4> indexer;
    };

    bool append_compressed_latent(LatentPool& pool, const float* kv_vec, const float* k_idx) noexcept {
        if (pool.num_latents >= pool.max_latents) return false;
        const size_t idx = pool.num_latents++;
        if (cfg_.enable_weyl_dither) {
            const uint64_t weyl_base =
                static_cast<uint64_t>(idx) * static_cast<uint64_t>(cfg_.head_dim) +
                static_cast<uint64_t>(pool.source_layer) * 131071ULL + 1ULL;
            weyl_dither_quant_fp4(
                kv_vec,
                cfg_.head_dim,
                weyl_base,
                pool.kv_fp4.data() + idx * latent_fp4_bytes_,
                pool.kv_e4m3_scales.data() + idx * latent_scale_bytes_);
        } else {
            kv_detail::quantize_fp4_e4m3_16(
                kv_vec,
                cfg_.head_dim,
                pool.kv_fp4.data() + idx * latent_fp4_bytes_,
                pool.kv_e4m3_scales.data() + idx * latent_scale_bytes_);
        }
        if (pool.indexer && k_idx) {
            pool.indexer->append_latent(k_idx);
        }
        return true;
    }

    Csa2KvHierarchyConfig cfg_;
    uint32_t total_layers_;
    size_t swa_fp8_bytes_;
    size_t swa_scale_bytes_;
    size_t swa_slot_bytes_;
    size_t latent_fp4_bytes_;
    size_t latent_scale_bytes_;
    size_t latent_bytes_;

    AlignedVec<uint8_t> swa_fp8_;
    AlignedVec<uint8_t> swa_ue8m0_;
    std::vector<uint32_t> swa_write_pos_;
    std::vector<uint32_t> swa_valid_count_;

    std::array<LatentPool, 4> pools_{};
    std::vector<uint32_t> l20_candidates_;
    size_t l20_candidate_count_ = 0;
    std::vector<uint32_t> topk_scratch_;

    AlignedVec<float> merged_kv_scratch_;
    AlignedVec<float> merged_idx_scratch_;
    AlignedVec<float> deq_slot_scratch_;
};


// ============================================================================
// Phase 2B: Absorbed MLA Latent KV Contiguous 64B-Aligned Ring Pages
// Stores c_KV (dim 512, FP4 E2M1 + 1x16 E4M3 = 288 B) + k_R (dim 64, FP8 E4M3 + 1x32 UE8M0 = 66 B)
// = 354 B/slot (2.5x pooled hierarchy => ~885-890 B/tok target) in contiguous 64-byte-aligned
// ring pages with ZERO per-token heap allocations.
// ============================================================================
struct MlaAbsorbedRingConfig {
    uint32_t c_kv_dim        = 512u;
    uint32_t k_r_dim         = 64u;
    size_t   tokens_per_page = 64u;
    size_t   num_pages       = 64u; // 64 * 64 = 4096 ring slots default
};

class MlaAbsorbedRingPool {
public:
    static constexpr size_t kPageAlign = 64u;

    explicit MlaAbsorbedRingPool(const MlaAbsorbedRingConfig& cfg = {})
        : cfg_(cfg),
          c_kv_fp4_bytes_(cfg.c_kv_dim / 2u),
          c_kv_scale_bytes_(cfg.c_kv_dim / 16u),
          k_r_fp8_bytes_(cfg.k_r_dim),
          k_r_scale_bytes_(std::max<size_t>(1u, cfg.k_r_dim / 32u)),
          raw_slot_bytes_(c_kv_fp4_bytes_ + c_kv_scale_bytes_ + k_r_fp8_bytes_ + k_r_scale_bytes_),
          page_stride_bytes_(((cfg.tokens_per_page * raw_slot_bytes_) + kPageAlign - 1u) & ~(kPageAlign - 1u)),
          capacity_tokens_(cfg.tokens_per_page * cfg.num_pages),
          ring_pages_(cfg.num_pages * page_stride_bytes_, 0u) {}

    void reset() noexcept {
        write_cursor_ = 0u;
        num_stored_   = 0u;
        total_written_ = 0u;
    }

    size_t capacity_tokens() const noexcept { return capacity_tokens_; }
    size_t num_stored() const noexcept { return num_stored_; }
    uint64_t total_written() const noexcept { return total_written_; }
    size_t num_pages() const noexcept { return cfg_.num_pages; }
    size_t tokens_per_page() const noexcept { return cfg_.tokens_per_page; }
    size_t bytes_per_token() const noexcept { return raw_slot_bytes_; }
    size_t page_stride_bytes() const noexcept { return page_stride_bytes_; }
    size_t total_ring_bytes() const noexcept { return ring_pages_.size(); }

    const uint8_t* page_data(size_t page_idx) const noexcept {
        if (page_idx >= cfg_.num_pages) return nullptr;
        return ring_pages_.data() + page_idx * page_stride_bytes_;
    }

    bool all_pages_64b_aligned() const noexcept {
        for (size_t p = 0; p < cfg_.num_pages; ++p) {
            if ((reinterpret_cast<uintptr_t>(page_data(p)) & (kPageAlign - 1u)) != 0u) return false;
        }
        return true;
    }

    // Zero-alloc append of absorbed MLA latent (c_KV [512], k_R [64]) into 64B-aligned ring page
    bool append_token(const float* c_kv, const float* k_r) noexcept {
        if (!c_kv || !k_r || capacity_tokens_ == 0u) return false;
        const size_t slot = write_cursor_;
        const size_t page_idx = slot / cfg_.tokens_per_page;
        const size_t in_page  = slot % cfg_.tokens_per_page;
        uint8_t* dst = ring_pages_.data() + page_idx * page_stride_bytes_ + in_page * raw_slot_bytes_;

        uint8_t* p_ckv_fp4 = dst;
        uint8_t* p_ckv_sc  = p_ckv_fp4 + c_kv_fp4_bytes_;
        uint8_t* p_kr_fp8  = p_ckv_sc  + c_kv_scale_bytes_;
        uint8_t* p_kr_sc   = p_kr_fp8  + k_r_fp8_bytes_;

        kv_detail::quantize_fp4_e4m3_16(c_kv, cfg_.c_kv_dim, p_ckv_fp4, p_ckv_sc);
        kv_detail::quantize_fp8_ue8m0_32(k_r, cfg_.k_r_dim, p_kr_fp8, p_kr_sc);

        write_cursor_ = (write_cursor_ + 1u) % capacity_tokens_;
        if (num_stored_ < capacity_tokens_) ++num_stored_;
        ++total_written_;
        return true;
    }

    // Read physical ring slot [0..num_stored-1]
    bool read_slot(size_t slot_idx, float* c_kv_out, float* k_r_out) const noexcept {
        if (!c_kv_out || !k_r_out || slot_idx >= num_stored_) return false;
        const size_t page_idx = slot_idx / cfg_.tokens_per_page;
        const size_t in_page  = slot_idx % cfg_.tokens_per_page;
        const uint8_t* src = ring_pages_.data() + page_idx * page_stride_bytes_ + in_page * raw_slot_bytes_;

        const uint8_t* p_ckv_fp4 = src;
        const uint8_t* p_ckv_sc  = p_ckv_fp4 + c_kv_fp4_bytes_;
        const uint8_t* p_kr_fp8  = p_ckv_sc  + c_kv_scale_bytes_;
        const uint8_t* p_kr_sc   = p_kr_fp8  + k_r_fp8_bytes_;

        kv_detail::dequantize_fp4_e4m3_16(p_ckv_fp4, p_ckv_sc, cfg_.c_kv_dim, c_kv_out);
        kv_detail::dequantize_fp8_ue8m0_32(p_kr_fp8, p_kr_sc, cfg_.k_r_dim, k_r_out);
        return true;
    }

private:
    MlaAbsorbedRingConfig cfg_;
    size_t c_kv_fp4_bytes_;
    size_t c_kv_scale_bytes_;
    size_t k_r_fp8_bytes_;
    size_t k_r_scale_bytes_;
    size_t raw_slot_bytes_;
    size_t page_stride_bytes_;
    size_t capacity_tokens_;
    size_t write_cursor_ = 0u;
    size_t num_stored_ = 0u;
    uint64_t total_written_ = 0u;
    AlignedVec<uint8_t> ring_pages_;
};

// ============================================================================
// Phase 2B: Complex INT8 Binding Field Anti-Saturation Recurrent KV Compression
//   - 4-block RMS whitening (`whiten_4block_rms_avx2`) prevents channel-block saturation
//   - `acc_fast_avx2`: complex bind (k * v) into decayed INT8 field with per-block scales
//   - `score_staleness_penalized_avx2`: conjugate inner product with ALiBi-style staleness penalty
// ============================================================================
class ComplexInt8BindingField {
public:
    static constexpr uint32_t kNumBlocks = 4u;

    explicit ComplexInt8BindingField(uint32_t dim = 512u, float rms_eps = 1e-6f)
        : dim_(dim),
          block_dim_(std::max<uint32_t>(1u, dim / kNumBlocks)),
          rms_eps_(rms_eps),
          state_re_i8_(dim, 0),
          state_im_i8_(dim, 0),
          acc_re_f32_(dim, 0.0f),
          acc_im_f32_(dim, 0.0f),
          wk_re_(dim, 0.0f),
          wk_im_(dim, 0.0f),
          wv_re_(dim, 0.0f),
          wv_im_(dim, 0.0f)
    {
        block_scale_.fill(1.0f / 127.0f);
    }

    void reset() noexcept {
        std::fill(state_re_i8_.begin(), state_re_i8_.end(), int8_t(0));
        std::fill(state_im_i8_.begin(), state_im_i8_.end(), int8_t(0));
        std::fill(acc_re_f32_.begin(), acc_re_f32_.end(), 0.0f);
        std::fill(acc_im_f32_.begin(), acc_im_f32_.end(), 0.0f);
        block_scale_.fill(1.0f / 127.0f);
        step_count_ = 0u;
    }

    uint32_t dim() const noexcept { return dim_; }
    uint64_t step_count() const noexcept { return step_count_; }
    const int8_t* state_re_i8() const noexcept { return state_re_i8_.data(); }
    const int8_t* state_im_i8() const noexcept { return state_im_i8_.data(); }
    const std::array<float, kNumBlocks>& block_scales() const noexcept { return block_scale_; }

    // 4-block RMS whitening (zero duplicate hsum; uses canonical spectral::simd::hsum256_ps)
    static inline void whiten_4block_rms_avx2(
        const float* __restrict src,
        float* __restrict dst,
        uint32_t dim,
        float eps = 1e-6f) noexcept
    {
        if (!src || !dst || dim == 0u) return;
        const uint32_t blk = dim / kNumBlocks;
        for (uint32_t b = 0u; b < kNumBlocks; ++b) {
            const uint32_t start = b * blk;
            const uint32_t end = (b + 1u == kNumBlocks) ? dim : (start + blk);
            const uint32_t len = end - start;
            if (len == 0u) continue;

            __m256 vsum = _mm256_setzero_ps();
            uint32_t i = 0u;
            for (; i + 8u <= len; i += 8u) {
                const __m256 vx = _mm256_loadu_ps(src + start + i);
                vsum = _mm256_fmadd_ps(vx, vx, vsum);
            }
            float sq = spectral::simd::hsum256_ps(vsum);
            for (; i < len; ++i) sq += src[start + i] * src[start + i];

            const float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(len) + eps);
            const __m256 vinv = _mm256_set1_ps(inv_rms);
            i = 0u;
            for (; i + 8u <= len; i += 8u) {
                _mm256_storeu_ps(dst + start + i, _mm256_mul_ps(_mm256_loadu_ps(src + start + i), vinv));
            }
            for (; i < len; ++i) dst[start + i] = src[start + i] * inv_rms;
        }
    }

    // Anti-saturation recurrent complex binding update:
    //   1. 4-block RMS whiten (k_re, k_im, v_re, v_im)
    //   2. Decay existing state by `decay` and add complex product (k * v)
    //   3. Quantize each of the 4 blocks symmetrically into INT8 [-127, 127] with per-block scale
    void acc_fast_avx2(
        const float* __restrict k_re,
        const float* __restrict k_im,
        const float* __restrict v_re,
        const float* __restrict v_im,
        float decay = 0.98f) noexcept
    {
        if (!k_re || !k_im || !v_re || !v_im || dim_ == 0u) return;
        whiten_4block_rms_avx2(k_re, wk_re_.data(), dim_, rms_eps_);
        whiten_4block_rms_avx2(k_im, wk_im_.data(), dim_, rms_eps_);
        whiten_4block_rms_avx2(v_re, wv_re_.data(), dim_, rms_eps_);
        whiten_4block_rms_avx2(v_im, wv_im_.data(), dim_, rms_eps_);

        const __m256 vdec = _mm256_set1_ps(decay);
        const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));

        const uint32_t blk = dim_ / kNumBlocks;
        for (uint32_t b = 0u; b < kNumBlocks; ++b) {
            const uint32_t start = b * blk;
            const uint32_t end = (b + 1u == kNumBlocks) ? dim_ : (start + blk);
            __m256 vmax = _mm256_setzero_ps();
            uint32_t i = start;
            for (; i + 8u <= end; i += 8u) {
                const __m256 kr = _mm256_loadu_ps(wk_re_.data() + i);
                const __m256 ki = _mm256_loadu_ps(wk_im_.data() + i);
                const __m256 vr = _mm256_loadu_ps(wv_re_.data() + i);
                const __m256 vi = _mm256_loadu_ps(wv_im_.data() + i);

                // Complex bind: (kr*vr - ki*vi) + i*(kr*vi + ki*vr)
                const __m256 bre = _mm256_fnmadd_ps(ki, vi, _mm256_mul_ps(kr, vr));
                const __m256 bim = _mm256_fmadd_ps(ki, vr, _mm256_mul_ps(kr, vi));

                const __m256 are = _mm256_fmadd_ps(vdec, _mm256_loadu_ps(acc_re_f32_.data() + i), bre);
                const __m256 aim = _mm256_fmadd_ps(vdec, _mm256_loadu_ps(acc_im_f32_.data() + i), bim);
                _mm256_storeu_ps(acc_re_f32_.data() + i, are);
                _mm256_storeu_ps(acc_im_f32_.data() + i, aim);

                vmax = _mm256_max_ps(vmax, _mm256_and_ps(are, vabs));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(aim, vabs));
            }
            // Horizontal max of vmax
            const __m128 lo = _mm256_castps256_ps128(vmax);
            const __m128 hi = _mm256_extractf128_ps(vmax, 1);
            __m128 m = _mm_max_ps(lo, hi);
            m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
            float max_a = _mm_cvtss_f32(m);

            for (; i < end; ++i) {
                const float bre = wk_re_[i] * wv_re_[i] - wk_im_[i] * wv_im_[i];
                const float bim = wk_re_[i] * wv_im_[i] + wk_im_[i] * wv_re_[i];
                acc_re_f32_[i] = acc_re_f32_[i] * decay + bre;
                acc_im_f32_[i] = acc_im_f32_[i] * decay + bim;
                max_a = std::max(max_a, std::max(std::abs(acc_re_f32_[i]), std::abs(acc_im_f32_[i])));
            }

            // Anti-saturation symmetric INT8 quantization for this block
            const float sc = std::max(max_a / 127.0f, 1e-6f);
            block_scale_[b] = sc;
            const float inv_sc = 1.0f / sc;
            for (uint32_t j = start; j < end; ++j) {
                const int qre = std::clamp(static_cast<int>(std::lrint(acc_re_f32_[j] * inv_sc)), -127, 127);
                const int qim = std::clamp(static_cast<int>(std::lrint(acc_im_f32_[j] * inv_sc)), -127, 127);
                state_re_i8_[j] = static_cast<int8_t>(qre);
                state_im_i8_[j] = static_cast<int8_t>(qim);
            }
        }
        ++step_count_;
    }

    // Conjugate unbinding: out = conj(q) * state_i8 (dequantized per block)
    void unbind_avx2(
        const float* __restrict q_re,
        const float* __restrict q_im,
        float* __restrict out_re,
        float* __restrict out_im) const noexcept
    {
        if (!q_re || !q_im || !out_re || !out_im || dim_ == 0u) return;
        const uint32_t blk = dim_ / kNumBlocks;
        for (uint32_t b = 0u; b < kNumBlocks; ++b) {
            const uint32_t start = b * blk;
            const uint32_t end = (b + 1u == kNumBlocks) ? dim_ : (start + blk);
            const float sc = block_scale_[b];
            const __m256 vsc = _mm256_set1_ps(sc);
            uint32_t i = start;
            for (; i + 8u <= end; i += 8u) {
                const __m128i s_re8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(state_re_i8_.data() + i));
                const __m128i s_im8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(state_im_i8_.data() + i));
                const __m256 sr = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s_re8)), vsc);
                const __m256 si = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s_im8)), vsc);
                const __m256 qr = _mm256_loadu_ps(q_re + i);
                const __m256 qi = _mm256_loadu_ps(q_im + i);
                // conj(q) * s = (qr*sr + qi*si) + i*(qr*si - qi*sr)
                _mm256_storeu_ps(out_re + i, _mm256_fmadd_ps(qi, si, _mm256_mul_ps(qr, sr)));
                _mm256_storeu_ps(out_im + i, _mm256_fnmadd_ps(qi, sr, _mm256_mul_ps(qr, si)));
            }
            for (; i < end; ++i) {
                const float sr = static_cast<float>(state_re_i8_[i]) * sc;
                const float si = static_cast<float>(state_im_i8_[i]) * sc;
                out_re[i] = q_re[i] * sr + q_im[i] * si;
                out_im[i] = q_re[i] * si - q_im[i] * sr;
            }
        }
    }

    // Staleness-penalized similarity score:
    //   Re(<q, state>) / dim - staleness_lambda * age
    float score_staleness_penalized_avx2(
        const float* __restrict q_re,
        const float* __restrict q_im,
        uint64_t query_step,
        uint64_t entry_step,
        float staleness_lambda = 0.01f) const noexcept
    {
        if (!q_re || !q_im || dim_ == 0u) return -1e30f;
        const uint32_t blk = dim_ / kNumBlocks;
        float total = 0.0f;
        for (uint32_t b = 0u; b < kNumBlocks; ++b) {
            const uint32_t start = b * blk;
            const uint32_t end = (b + 1u == kNumBlocks) ? dim_ : (start + blk);
            const float sc = block_scale_[b];
            __m256 vacc = _mm256_setzero_ps();
            uint32_t i = start;
            for (; i + 8u <= end; i += 8u) {
                const __m128i s_re8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(state_re_i8_.data() + i));
                const __m128i s_im8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(state_im_i8_.data() + i));
                const __m256 sr = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s_re8));
                const __m256 si = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s_im8));
                vacc = _mm256_fmadd_ps(_mm256_loadu_ps(q_re + i), sr, vacc);
                vacc = _mm256_fmadd_ps(_mm256_loadu_ps(q_im + i), si, vacc);
            }
            float bsum = spectral::simd::hsum256_ps(vacc);
            for (; i < end; ++i) {
                bsum += q_re[i] * static_cast<float>(state_re_i8_[i])
                      + q_im[i] * static_cast<float>(state_im_i8_[i]);
            }
            total += bsum * sc;
        }
        const float raw_score = total / static_cast<float>(dim_);
        const uint64_t age = (query_step > entry_step) ? (query_step - entry_step) : 0u;
        return raw_score - staleness_lambda * static_cast<float>(age);
    }

private:
    uint32_t dim_;
    uint32_t block_dim_;
    float rms_eps_;
    std::array<float, kNumBlocks> block_scale_{};
    uint64_t step_count_ = 0u;

    AlignedVec<int8_t> state_re_i8_;
    AlignedVec<int8_t> state_im_i8_;
    AlignedVec<float>  acc_re_f32_;
    AlignedVec<float>  acc_im_f32_;
    AlignedVec<float>  wk_re_, wk_im_, wv_re_, wv_im_;
};

} // namespace spectral::compression

namespace spectral::memory {
using Csa2KvHierarchyConfig = spectral::compression::Csa2KvHierarchyConfig;
using Csa2KvHierarchy         = spectral::compression::Csa2KvHierarchy;
using MlaAbsorbedRingConfig   = spectral::compression::MlaAbsorbedRingConfig;
using MlaAbsorbedRingPool     = spectral::compression::MlaAbsorbedRingPool;
using ComplexInt8BindingField = spectral::compression::ComplexInt8BindingField;
} // namespace spectral::memory
