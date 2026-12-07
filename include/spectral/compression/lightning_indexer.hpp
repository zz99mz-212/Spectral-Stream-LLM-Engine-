#pragma once
// Spectral-Stream-CPP v12.0 (B-11 Fix): Hierarchical Lightning Indexer
// Preserves legacy `LightningIndexer` and adds `LightningIndexerF4`:
//   - Exact `68 B/latent` compressed indexer keys (`FP4 E2M1 64 B + 1x32 UE8M0 4 B`) for `index_head_dim = 128`
//   - L20 `2048 x 8` hierarchical candidate block pre-filtering (max-pool over `block_size=8`,
//     pins newest partial block to `+inf`, selects top-2048 blocks = `16,384` positions)
//   - Zero heap allocations during `append_key` / `select_candidate_blocks` / `select_topk_from_candidates`

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "kv_cache_compressor.hpp"

namespace spectral::compression {

struct LightningIndexerConfig {
    size_t index_n_heads         = 32;
    size_t index_head_dim        = 128;
    size_t block_size            = 8;    // Ground-truth DeepSeek candidate_block_size = 8
    size_t candidate_topk_blocks = 2048; // Ground-truth DeepSeek candidate_topk_blocks = 2048
    size_t index_topk            = 512;  // Final selected fine-grained KV positions
    size_t sink_tokens           = 4;
    size_t local_window          = 128;
};

// Preserved backward-compatible LightningIndexer (refactored onto Tier-0 dot_f32_avx2)
class LightningIndexer {
public:
    explicit LightningIndexer(const LightningIndexerConfig& cfg = {})
        : cfg_(cfg) {}

    void append_key(const float* k_idx) {
        if (!k_idx || cfg_.index_head_dim == 0) return;
        const size_t d = cfg_.index_head_dim;
        const size_t pos = num_tokens_++;
        token_keys_.insert(token_keys_.end(), k_idx, k_idx + d);

        const size_t blk = pos / std::max<size_t>(1, cfg_.block_size);
        if (blk >= num_blocks_) {
            num_blocks_ = blk + 1;
            block_centroids_.resize(num_blocks_ * d, 0.0f);
            block_counts_.resize(num_blocks_, 0u);
        }
        uint32_t cnt = ++block_counts_[blk];
        float* bc = block_centroids_.data() + blk * d;
        const float inv = 1.0f / static_cast<float>(cnt);
        for (size_t i = 0; i < d; ++i) {
            bc[i] += (k_idx[i] - bc[i]) * inv;
        }
    }

    std::vector<uint32_t> select_active_positions(const float* q_idx) const {
        const size_t d = cfg_.index_head_dim;
        if (num_tokens_ == 0 || !q_idx || d == 0) return {};

        if (num_tokens_ <= cfg_.index_topk + cfg_.sink_tokens + cfg_.local_window) {
            std::vector<uint32_t> all(num_tokens_);
            for (size_t i = 0; i < num_tokens_; ++i) all[i] = static_cast<uint32_t>(i);
            return all;
        }

        std::vector<std::pair<float, size_t>> blk_scores(num_blocks_);
        for (size_t b = 0; b < num_blocks_; ++b) {
            blk_scores[b] = {spectral::simd::dot_f32_avx2(q_idx, block_centroids_.data() + b * d, d), b};
        }
        const size_t keep_blks = std::min(cfg_.candidate_topk_blocks, num_blocks_);
        std::partial_sort(blk_scores.begin(), blk_scores.begin() + keep_blks, blk_scores.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });

        std::vector<std::pair<float, uint32_t>> tok_scores;
        tok_scores.reserve(keep_blks * cfg_.block_size);
        for (size_t i = 0; i < keep_blks; ++i) {
            size_t b = blk_scores[i].second;
            size_t t0 = b * cfg_.block_size;
            size_t t1 = std::min(num_tokens_, t0 + cfg_.block_size);
            for (size_t t = t0; t < t1; ++t) {
                float s = spectral::simd::dot_f32_avx2(q_idx, token_keys_.data() + t * d, d);
                tok_scores.emplace_back(s, static_cast<uint32_t>(t));
            }
        }
        const size_t keep_toks = std::min(cfg_.index_topk, tok_scores.size());
        if (keep_toks > 0) {
            std::partial_sort(tok_scores.begin(), tok_scores.begin() + keep_toks, tok_scores.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
        }

        std::vector<uint32_t> out;
        out.reserve(keep_toks + cfg_.sink_tokens + cfg_.local_window);
        for (size_t t = 0; t < std::min(cfg_.sink_tokens, num_tokens_); ++t) {
            out.push_back(static_cast<uint32_t>(t));
        }
        for (size_t i = 0; i < keep_toks; ++i) out.push_back(tok_scores[i].second);
        const size_t win_start = (num_tokens_ > cfg_.local_window) ? (num_tokens_ - cfg_.local_window) : 0;
        for (size_t t = win_start; t < num_tokens_; ++t) out.push_back(static_cast<uint32_t>(t));

        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    size_t num_tokens() const noexcept { return num_tokens_; }
    size_t num_blocks() const noexcept { return num_blocks_; }

private:
    LightningIndexerConfig cfg_;
    size_t num_tokens_ = 0;
    size_t num_blocks_ = 0;
    AlignedVec<float> token_keys_;
    AlignedVec<float> block_centroids_;
    std::vector<uint32_t> block_counts_;
};

// ============================================================================
// v12.0 Ground-Truth Compressed Lightning Indexer (68 B/latent = FP4 E2M1 + UE8M0)
// Supports L20 2048x8 Hierarchical Candidate Block Pre-Filtering (0 Heap Allocs!)
// ============================================================================
class LightningIndexerF4 {
public:
    static constexpr size_t kDefaultHeadDim  = 128;
    static constexpr size_t kDefaultHeads    = 32;
    static constexpr size_t kDefaultBlockSz  = 8;
    static constexpr size_t kDefaultTopKBlks = 2048;
    static constexpr size_t kDefaultTopK     = 512;
    static constexpr uint32_t kCandidateSourceLayerId = 20u;
    static constexpr std::array<uint8_t, 8> kIndexSourceLayerIds = {2, 8, 14, 20, 24, 28, 32, 36};

    static constexpr bool is_index_source_layer(uint32_t layer_id) noexcept {
        for (uint8_t id : kIndexSourceLayerIds) {
            if (id == layer_id) return true;
        }
        return false;
    }

    static constexpr bool uses_l20_candidate_prefilter(uint32_t layer_id) noexcept {
        return layer_id == 24u || layer_id == 28u || layer_id == 32u || layer_id == 36u;
    }

    explicit LightningIndexerF4(size_t max_latents = 4096,
                                size_t index_head_dim = kDefaultHeadDim,
                                size_t index_n_heads = kDefaultHeads,
                                size_t block_size = kDefaultBlockSz,
                                size_t candidate_topk_blocks = kDefaultTopKBlks,
                                size_t index_topk = kDefaultTopK)
        : max_latents_(max_latents),
          head_dim_(index_head_dim),
          n_heads_(index_n_heads),
          block_size_(std::max<size_t>(1, block_size)),
          candidate_topk_blocks_(candidate_topk_blocks),
          index_topk_(index_topk),
          fp4_bytes_per_latent_(head_dim_ / 2u),
          scale_bytes_per_latent_(head_dim_ / 32u),
          k_fp4_(max_latents * fp4_bytes_per_latent_, 0u),
          k_ue8m0_(max_latents * scale_bytes_per_latent_, 0u),
          blk_scores_scratch_((max_latents + block_size_ - 1u) / block_size_),
          tok_scores_scratch_(max_latents) {}

    void reset() noexcept { num_latents_ = 0; }

    size_t bytes_per_latent() const noexcept {
        return fp4_bytes_per_latent_ + scale_bytes_per_latent_; // 64 + 4 = 68 B for head_dim=128
    }

    size_t serialized_nbytes() const noexcept {
        return num_latents_ * bytes_per_latent();
    }

    size_t capacity_latents() const noexcept { return max_latents_; }
    size_t num_latents() const noexcept { return num_latents_; }

    bool append_latent(const float* k_idx) noexcept {
        if (!k_idx || num_latents_ >= max_latents_ || head_dim_ < 32u || (head_dim_ % 32u) != 0) {
            return false;
        }
        const size_t idx = num_latents_++;
        kv_detail::quantize_fp4_ue8m0_32(
            k_idx, static_cast<uint32_t>(head_dim_),
            k_fp4_.data() + idx * fp4_bytes_per_latent_,
            k_ue8m0_.data() + idx * scale_bytes_per_latent_);
        return true;
    }

    // Score a single latent position using multi-head ReLU(q[h] · k_lat) * w[h]
    float score_latent_multihead(size_t latent_idx,
                                 const float* q_heads, // [n_heads * head_dim]
                                 const float* head_weights = nullptr) const noexcept {
        const uint8_t* fp4 = k_fp4_.data() + latent_idx * fp4_bytes_per_latent_;
        const uint8_t* sc  = k_ue8m0_.data() + latent_idx * scale_bytes_per_latent_;
        float sum = 0.0f;
        for (size_t h = 0; h < n_heads_; ++h) {
            const float d = kv_detail::dot_fp4_ue8m0_32_f32(
                q_heads + h * head_dim_, fp4, sc, static_cast<uint32_t>(head_dim_));
            const float r = (d > 0.0f) ? d : 0.0f;
            sum += head_weights ? (r * head_weights[h]) : r;
        }
        return sum;
    }

    // L20 Hierarchical Candidate Block Pre-Filter (block_size=8, topk_blocks=2048 -> <= 16,384 positions)
    // Pins newest partial block to +inf; writes selected latent indices into `candidates_out` (zero heap allocs!).
    // Returns number of candidate latent positions written to `candidates_out`.
    size_t select_candidate_positions_l20(
        const float* q_heads,             // [n_heads * head_dim] (or [head_dim] if single_head_q=true)
        const float* head_weights,        // [n_heads] or nullptr
        bool single_head_q,
        uint32_t* candidates_out,         // capacity >= min(num_latents_, candidate_topk_blocks_ * block_size_)
        size_t max_candidates_out) noexcept
    {
        if (num_latents_ == 0 || !q_heads || !candidates_out || max_candidates_out == 0) return 0;

        if (num_latents_ <= candidate_topk_blocks_ * block_size_) {
            const size_t n = std::min(num_latents_, max_candidates_out);
            for (size_t i = 0; i < n; ++i) candidates_out[i] = static_cast<uint32_t>(i);
            return n;
        }

        const size_t n_blocks = (num_latents_ + block_size_ - 1u) / block_size_;
        const bool has_partial = (num_latents_ % block_size_) != 0u;

        for (size_t b = 0; b < n_blocks; ++b) {
            const size_t t0 = b * block_size_;
            const size_t t1 = std::min(num_latents_, t0 + block_size_);
            float bmax = -std::numeric_limits<float>::infinity();
            if (b + 1u == n_blocks && has_partial) {
                bmax = std::numeric_limits<float>::infinity(); // Pin newest partial block to +inf
            } else {
                for (size_t t = t0; t < t1; ++t) {
                    const float s = single_head_q
                        ? kv_detail::dot_fp4_ue8m0_32_f32(
                              q_heads,
                              k_fp4_.data() + t * fp4_bytes_per_latent_,
                              k_ue8m0_.data() + t * scale_bytes_per_latent_,
                              static_cast<uint32_t>(head_dim_))
                        : score_latent_multihead(t, q_heads, head_weights);
                    if (s > bmax) bmax = s;
                }
            }
            blk_scores_scratch_[b] = {bmax, static_cast<uint32_t>(b)};
        }

        const size_t keep_blks = std::min(candidate_topk_blocks_, n_blocks);
        std::nth_element(
            blk_scores_scratch_.begin(),
            blk_scores_scratch_.begin() + static_cast<std::ptrdiff_t>(keep_blks),
            blk_scores_scratch_.begin() + static_cast<std::ptrdiff_t>(n_blocks),
            [](const ScoreIdx& a, const ScoreIdx& b) { return a.score > b.score; });

        size_t out_n = 0;
        for (size_t i = 0; i < keep_blks && out_n < max_candidates_out; ++i) {
            const size_t b = blk_scores_scratch_[i].idx;
            const size_t t0 = b * block_size_;
            const size_t t1 = std::min(num_latents_, t0 + block_size_);
            for (size_t t = t0; t < t1 && out_n < max_candidates_out; ++t) {
                candidates_out[out_n++] = static_cast<uint32_t>(t);
            }
        }
        std::sort(candidates_out, candidates_out + out_n);
        return out_n;
    }

    // Fine Top-K selection (`index_topk = 512`) restricted to candidate positions (for L20, L24, L28, L32, L36)
    size_t select_topk_from_candidates(
        const float* q_heads,
        const float* head_weights,
        bool single_head_q,
        const uint32_t* candidates,
        size_t num_candidates,
        uint32_t* topk_out,
        size_t max_topk_out) noexcept
    {
        if (num_latents_ == 0 || !q_heads || !topk_out || max_topk_out == 0) return 0;

        const size_t raw_cand = (candidates && num_candidates > 0) ? num_candidates : num_latents_;
        const size_t n_cand = std::min(raw_cand, tok_scores_scratch_.size());
        const size_t k_target = std::min({index_topk_, n_cand, max_topk_out});

        if (n_cand <= k_target) {
            size_t written = 0;
            for (size_t i = 0; i < n_cand; ++i) {
                const uint32_t t = candidates ? candidates[i] : static_cast<uint32_t>(i);
                if (t < num_latents_) topk_out[written++] = t;
            }
            return written;
        }

        size_t valid_cand = 0;
        for (size_t i = 0; i < n_cand; ++i) {
            const uint32_t t = candidates ? candidates[i] : static_cast<uint32_t>(i);
            if (t >= num_latents_) continue;
            const float s = single_head_q
                ? kv_detail::dot_fp4_ue8m0_32_f32(
                      q_heads,
                      k_fp4_.data() + size_t(t) * fp4_bytes_per_latent_,
                      k_ue8m0_.data() + size_t(t) * scale_bytes_per_latent_,
                      static_cast<uint32_t>(head_dim_))
                : score_latent_multihead(t, q_heads, head_weights);
            tok_scores_scratch_[valid_cand++] = {s, t};
        }
        const size_t eff_k = std::min(k_target, valid_cand);
        if (eff_k == 0) return 0;

        if (valid_cand > eff_k) {
            std::nth_element(
                tok_scores_scratch_.begin(),
                tok_scores_scratch_.begin() + static_cast<std::ptrdiff_t>(eff_k),
                tok_scores_scratch_.begin() + static_cast<std::ptrdiff_t>(valid_cand),
                [](const ScoreIdx& a, const ScoreIdx& b) { return a.score > b.score; });
        }

        for (size_t i = 0; i < eff_k; ++i) {
            topk_out[i] = tok_scores_scratch_[i].idx;
        }
        std::sort(topk_out, topk_out + eff_k);
        return eff_k;
    }

    // Layer-aware dispatcher supporting all 8 index_source_layer_ids = {2,8,14,20,24,28,32,36}
    // Uses L20 2048x8 candidate pre-filter for L24/28/32/36 and outputs up to index_topk (512) positions.
    size_t select_for_layer(
        uint32_t layer_id,
        const float* q_heads,
        const float* head_weights,
        bool single_head_q,
        const uint32_t* l20_candidates,
        size_t num_l20_candidates,
        uint32_t* topk_out,
        size_t max_topk_out) noexcept
    {
        if (!is_index_source_layer(layer_id)) return 0;
        const bool use_cand = uses_l20_candidate_prefilter(layer_id) && l20_candidates && num_l20_candidates > 0;
        return select_topk_from_candidates(
            q_heads, head_weights, single_head_q,
            use_cand ? l20_candidates : nullptr,
            use_cand ? num_l20_candidates : 0u,
            topk_out, max_topk_out);
    }

private:
    struct ScoreIdx {
        float score;
        uint32_t idx;
    };

    size_t max_latents_;
    size_t head_dim_;
    size_t n_heads_;
    size_t block_size_;
    size_t candidate_topk_blocks_;
    size_t index_topk_;
    size_t fp4_bytes_per_latent_;
    size_t scale_bytes_per_latent_;
    size_t num_latents_ = 0;

    AlignedVec<uint8_t> k_fp4_;
    AlignedVec<uint8_t> k_ue8m0_;
    std::vector<ScoreIdx> blk_scores_scratch_;
    std::vector<ScoreIdx> tok_scores_scratch_;
};

} // namespace spectral::compression
