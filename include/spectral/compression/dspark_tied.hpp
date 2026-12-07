#pragma once
// Spectral-Stream-CPP v12.0 (B-09 Fix): Substrate-Tied DSpark + Full `DSparkMtpEngine`
// Fixes B-09:
//   - Null-safe / zero-dim guards in `draft_tokens()` & `DSparkMtpEngine`
//   - Preserves backward-compatible `DSparkTiedDrafter` & `build_dspark_tied_drafter()`
//   - Implements full ground-truth `DSparkMtpEngine`:
//       * `mtp.0..2` (3 `DSparkBlock` layers, SWA-128 ring, 128 routed experts, top_k=3, 1 shared expert)
//       * `main_proj` from `[L37, L38, L39]` attention input `h.mean(dim=2)` (4-stream mean -> concat 3*D -> D + main_norm)
//       * `block_size = 5` bidirectional draft tokens `[tok, 128799, 128799, 128799, 128799]`
//       * `markov_head` rank-256 sequential Markov logit bias
//       * `confidence_head` (`[1, D + 256]` -> sigmoid acceptance confidence)

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../runtime/deepseek_ops.hpp"
#include "cross_layer_manifold.hpp"
#include "hyper_manifold_2000x.hpp"
#include "tied_factorized_embed.hpp"

namespace spectral::compression {

struct DSparkMtpConfig {
    uint32_t num_layers       = 3;
    uint32_t hidden_size      = 5120;
    uint32_t moe_intermediate = 2304;
    uint32_t vocab_size       = 129280;
    uint32_t n_routed_experts = 128;
    uint32_t top_k            = 3;
    uint32_t n_shared_experts = 1;
    uint32_t block_size       = 5;
    uint32_t markov_rank      = 256;
    uint32_t sliding_window   = 128;
    uint32_t noise_token_id   = 128799;
    float    rms_norm_eps     = 1e-20f;
    float    swiglu_limit     = 10.0f;
    float    routed_scale     = 1.5f;
    float    conf_threshold   = 0.5f;
    std::array<uint8_t, 3> feature_layers = {37, 38, 39};
};

// ============================================================================
// Preserved Backward-Compatible DSparkTiedDrafter (B-09 null-safe)
// ============================================================================
struct DSparkTiedDrafter {
    size_t num_mtp_layers = 3;
    size_t hidden_size = 0;
    size_t draft_rank = 256;
    DSparkMtpConfig mtp_cfg{};

    const CrossLayerManifoldWindow* shared_tail_window = nullptr;
    std::vector<BinarySteeringDelta> mtp_steering;
    AlignedVec<float> markov_proj;
    AlignedVec<float> mtp_norm_w;

    bool is_ready() const noexcept {
        return hidden_size > 0 && num_mtp_layers > 0;
    }

    size_t serialized_nbytes() const noexcept {
        size_t total = 32 + markov_proj.size() * sizeof(uint16_t) + mtp_norm_w.size() * sizeof(uint16_t);
        for (const auto& d : mtp_steering) total += d.serialized_nbytes();
        return total;
    }

    std::vector<uint32_t> draft_tokens_with_logits(
        const float* last_hidden,
        const TiedFactorizedEmbed& tied_embed,
        size_t num_draft_tokens,
        AlignedVec<float>* out_step_logits
    ) const {
        if (!last_hidden || hidden_size == 0 || num_draft_tokens == 0 ||
            tied_embed.vocab_size == 0 || tied_embed.hidden_size != hidden_size ||
            tied_embed.proj_fp32_t.empty() || tied_embed.e_low_q2.rows == 0) {
            if (out_step_logits) out_step_logits->clear();
            return {};
        }

        const size_t steps = std::min<size_t>(num_draft_tokens, 4);
        std::vector<uint32_t> drafts;
        drafts.reserve(steps);

        AlignedVec<float> h(last_hidden, last_hidden + hidden_size);
        AlignedVec<float> h_next(hidden_size, 0.0f);
        AlignedVec<float> tok_emb(hidden_size, 0.0f);
        AlignedVec<float> logits(tied_embed.vocab_size, 0.0f);
        if (out_step_logits) out_step_logits->assign(steps * tied_embed.vocab_size, 0.0f);

        for (size_t s = 0; s < steps; ++s) {
            const size_t mtp_idx = mtp_steering.empty() ? 0 : std::min(s, mtp_steering.size() - 1);
            if (mtp_idx < mtp_steering.size() &&
                mtp_steering[mtp_idx].rows == hidden_size &&
                mtp_steering[mtp_idx].cols == hidden_size) {
                add_steering_delta_avx2(mtp_steering[mtp_idx], h.data(), h.data(), h_next.data());
                double ss = 0.0;
                for (size_t i = 0; i < hidden_size; ++i) ss += static_cast<double>(h_next[i]) * h_next[i];
                const float inv_rms = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(hidden_size) + 1e-6));
                const size_t norm_base = mtp_idx * hidden_size;
                for (size_t i = 0; i < hidden_size; ++i) {
                    const float nw = (norm_base + i < mtp_norm_w.size()) ? mtp_norm_w[norm_base + i] : 1.0f;
                    h[i] = h_next[i] * inv_rms * nw;
                }
            }
            tied_lm_head_logits_avx2(tied_embed, h.data(), logits.data());
            if (out_step_logits) {
                std::copy(logits.begin(), logits.end(),
                          out_step_logits->data() + s * tied_embed.vocab_size);
            }
            uint32_t best_tok = 0;
            float best_val = logits[0];
            for (size_t v = 1; v < tied_embed.vocab_size; ++v) {
                if (logits[v] > best_val) {
                    best_val = logits[v];
                    best_tok = static_cast<uint32_t>(v);
                }
            }
            drafts.push_back(best_tok);

            if (s + 1 < steps) {
                tied_embed_lookup_avx2(tied_embed, best_tok, tok_emb.data());
                for (size_t i = 0; i < hidden_size; ++i) h[i] = 0.5f * (h[i] + tok_emb[i]);
            }
        }
        return drafts;
    }

    std::vector<uint32_t> draft_tokens(
        const float* last_hidden,
        const TiedFactorizedEmbed& tied_embed,
        size_t num_draft_tokens = 4
    ) const {
        return draft_tokens_with_logits(last_hidden, tied_embed, num_draft_tokens, nullptr);
    }

    static bool verify_batch_logits_accept(
        const float* logits_m,
        size_t batch_m,
        size_t vocab_size,
        const uint32_t* drafted_tokens,
        size_t num_drafts,
        std::vector<uint32_t>& accepted_out
    ) noexcept {
        accepted_out.clear();
        if (!logits_m || batch_m == 0 || vocab_size == 0 || !drafted_tokens) return false;
        const size_t check_n = std::min(batch_m, num_drafts);
        for (size_t m = 0; m < check_n; ++m) {
            const float* row = logits_m + m * vocab_size;
            uint32_t argmax_tok = 0;
            float best = row[0];
            for (size_t v = 1; v < vocab_size; ++v) {
                if (row[v] > best) { best = row[v]; argmax_tok = static_cast<uint32_t>(v); }
            }
            if (!std::isfinite(best)) return false;
            accepted_out.push_back(argmax_tok);
            if (argmax_tok != drafted_tokens[m]) break;
        }
        return true;
    }
};

inline DSparkTiedDrafter build_dspark_tied_drafter(
    const CrossLayerManifoldWindow* tail_window,
    size_t hidden_size,
    size_t num_mtp_layers = 3,
    size_t draft_rank = 64
) {
    DSparkTiedDrafter d;
    d.num_mtp_layers = num_mtp_layers;
    d.hidden_size = hidden_size;
    d.draft_rank = std::min(draft_rank, hidden_size);
    d.shared_tail_window = tail_window;
    if (hidden_size == 0 || num_mtp_layers == 0) return d;

    d.markov_proj.assign(d.draft_rank * hidden_size, 0.01f);
    d.mtp_norm_w.assign(num_mtp_layers * hidden_size, 1.0f);

    AlignedVec<float> init_r(hidden_size * hidden_size, 0.0f);
    for (size_t i = 0; i < hidden_size; ++i) {
        init_r[i * hidden_size + i] = 0.25f;
        init_r[i * hidden_size + ((i + 1) % hidden_size)] = -0.10f;
    }
    d.mtp_steering.reserve(num_mtp_layers);
    for (size_t l = 0; l < num_mtp_layers; ++l) {
        d.mtp_steering.push_back(fit_binary_steering_delta(init_r.data(), hidden_size, hidden_size, 8, 2));
    }
    return d;
}

inline uint64_t estimate_dspark_tied_bytes(
    uint64_t num_mtp_layers,
    uint64_t hidden_size,
    uint64_t moe_intermediate,
    uint64_t dspark_experts = 128,
    uint64_t steering_rank = 8,
    uint64_t markov_rank = 256
) noexcept {
    if (num_mtp_layers == 0) return 0;
    const uint64_t delta_bytes_per_layer =
        dspark_experts * 3ULL * (((hidden_size + moe_intermediate) * steering_rank) / 8ULL + steering_rank * 2ULL);
    const uint64_t markov_head_bytes = num_mtp_layers * markov_rank * hidden_size * 2ULL;
    const uint64_t norm_bytes = num_mtp_layers * hidden_size * 4ULL;
    return num_mtp_layers * delta_bytes_per_layer + markov_head_bytes + norm_bytes;
}

// ============================================================================
// DraftConfidenceV1: 512-byte 2048-entry 2-bit Saturating GShare Predictor
// Indexed by (global_history ^ position) & 0x7FF, dynamically toggling
// speculative draft depth 4 <-> 1 with hardware guardrail:
//   - Zen+ CPU: K <= 1 (strictly capped at 1)
//   - RX 6600 GPU: K in {1, 4} dynamically toggled by GShare confidence
// ============================================================================
enum class DraftHardwareTarget : uint8_t {
    CPU_ZEN_PLUS = 0,
    GPU_RX6600   = 1,
};

struct alignas(64) DraftConfidenceV1 {
    static constexpr size_t   kTableBytes = 512u;
    static constexpr size_t   kNumEntries = 2048u;
    static constexpr uint32_t kIndexMask  = 0x7FFu;

    std::array<uint8_t, kTableBytes> pht{}; // 2048 x 2-bit saturating counters (4 entries/byte)
    uint32_t global_history = 0u;
    DraftHardwareTarget hw_target = DraftHardwareTarget::CPU_ZEN_PLUS;

    DraftConfidenceV1(DraftHardwareTarget target = DraftHardwareTarget::CPU_ZEN_PLUS, uint8_t init_state = 2u) noexcept
        : hw_target(target)
    {
        reset(init_state);
    }

    void reset(uint8_t init_state = 2u) noexcept {
        const uint8_t s = static_cast<uint8_t>(init_state & 3u);
        const uint8_t packed = static_cast<uint8_t>(s | (s << 2) | (s << 4) | (s << 6));
        pht.fill(packed);
        global_history = 0u;
    }

    static constexpr size_t table_bytes() noexcept { return kTableBytes; }
    static constexpr size_t num_entries() noexcept { return kNumEntries; }

    inline uint32_t index(uint32_t position) const noexcept {
        return (global_history ^ position) & kIndexMask;
    }

    inline uint8_t counter(uint32_t position) const noexcept {
        const uint32_t idx = index(position);
        return static_cast<uint8_t>((pht[idx >> 2] >> ((idx & 3u) * 2u)) & 3u);
    }

    // Returns true when 2-bit saturating counter >= 2 (weakly/strongly taken -> deep K=4)
    inline bool predict_deep(uint32_t position) const noexcept {
        return counter(position) >= 2u;
    }

    // Dynamic speculative draft depth with hardware guardrail:
    //   CPU_ZEN_PLUS -> capped at K <= 1
    //   GPU_RX6600   -> dynamically toggles 4 <-> 1
    inline uint32_t recommended_draft_depth(uint32_t position, DraftHardwareTarget hw) const noexcept {
        if (hw == DraftHardwareTarget::CPU_ZEN_PLUS) {
            return 1u;
        }
        return predict_deep(position) ? 4u : 1u;
    }

    inline uint32_t recommended_draft_depth(uint32_t position) const noexcept {
        return recommended_draft_depth(position, hw_target);
    }

    // Update 2-bit saturating counter at (global_history ^ position) & 0x7FF and shift GHR
    inline void update(uint32_t position, bool accepted) noexcept {
        const uint32_t idx = index(position);
        const size_t byte_i = idx >> 2;
        const uint32_t sh = (idx & 3u) * 2u;
        uint8_t c = static_cast<uint8_t>((pht[byte_i] >> sh) & 3u);
        if (accepted) {
            if (c < 3u) ++c;
        } else {
            if (c > 0u) --c;
        }
        pht[byte_i] = static_cast<uint8_t>((pht[byte_i] & ~(3u << sh)) | (c << sh));
        global_history = ((global_history << 1) | (accepted ? 1u : 0u)) & kIndexMask;
    }
};
static_assert(sizeof(DraftConfidenceV1::pht) == 512, "DraftConfidenceV1 PHT must be exactly 512 bytes");

// ============================================================================
// v12.0 Ground-Truth `DSparkMtpEngine` (mtp.0..2, 128E, top_k=3, block_size=5, Markov-256)
// ============================================================================
struct DSparkBlockLayer {
    // Attention (SWA-128 bidirectional over block_size=5)
    AlignedVec<float> attn_norm;  // [D]
    AlignedVec<float> wq;         // [D x D]
    AlignedVec<float> wk;         // [D x D]
    AlignedVec<float> wv;         // [D x D]
    AlignedVec<float> wo;         // [D x D]

    // MoE (128 routed experts, top_k=3, + 1 shared expert)
    AlignedVec<float> ffn_norm;   // [D]
    AlignedVec<float> gate_w;     // [E x D]
    AlignedVec<float> gate_bias;  // [E]
    AlignedVec<float> routed_w1;  // [E x inter x D]
    AlignedVec<float> routed_w3;  // [E x inter x D]
    AlignedVec<float> routed_w2;  // [E x D x inter]
    AlignedVec<float> shared_w1;  // [inter x D]
    AlignedVec<float> shared_w3;  // [inter x D]
    AlignedVec<float> shared_w2;  // [D x inter]

    // SWA-128 KV ring buffer for this MTP layer
    AlignedVec<float> swa_k_ring; // [sliding_window x D]
    AlignedVec<float> swa_v_ring; // [sliding_window x D]
    size_t swa_write_pos = 0;
    size_t swa_count = 0;
};

struct DSparkDraftResult {
    std::vector<uint32_t> tokens;      // Up to block_size=5 drafted tokens
    std::vector<float>    confidences; // Per-position stop/accept confidence in [0, 1]
    AlignedVec<float>     logits;      // [block_size * vocab_size] when requested
};

class DSparkMtpEngine {
public:
    explicit DSparkMtpEngine(const DSparkMtpConfig& cfg = {})
        : cfg_(cfg)
    {
        reset_capture();
        if (cfg_.hidden_size > 0) {
            for (size_t c = 0; c < 3; ++c) {
                captured_features_[c].assign(cfg_.hidden_size, 0.0f);
            }
            captured_concat_.assign(size_t(3) * cfg_.hidden_size, 0.0f);
            main_hidden_.assign(cfg_.hidden_size, 0.0f);
        }
    }

    const DSparkMtpConfig& config() const noexcept { return cfg_; }
    DraftConfidenceV1& draft_confidence() noexcept { return draft_conf_; }
    const DraftConfidenceV1& draft_confidence() const noexcept { return draft_conf_; }
    void set_hardware_target(DraftHardwareTarget hw) noexcept { draft_conf_.hw_target = hw; }
    uint32_t recommended_draft_depth(uint32_t position) const noexcept {
        return draft_conf_.recommended_draft_depth(position);
    }
    bool is_initialized() const noexcept {
        return weights_ready_ && cfg_.hidden_size > 0 && cfg_.vocab_size > 0 &&
               layers_.size() == cfg_.num_layers;
    }

    void reset_capture() noexcept {
        captured_mask_ = 0u;
        for (auto& c : captured_features_) std::fill(c.begin(), c.end(), 0.0f);
    }

    void reset_kv_rings() noexcept {
        for (auto& l : layers_) {
            l.swa_write_pos = 0;
            l.swa_count = 0;
            std::fill(l.swa_k_ring.begin(), l.swa_k_ring.end(), 0.0f);
            std::fill(l.swa_v_ring.begin(), l.swa_v_ring.end(), 0.0f);
        }
    }

    // Initialize weights synthetically (e.g., for testing & standalone parity checks)
    void init_synthetic(uint64_t seed = 0xD59A4B12ULL) {
        if (cfg_.hidden_size == 0 || cfg_.vocab_size == 0 || cfg_.num_layers == 0) return;
        const size_t D = cfg_.hidden_size;
        const size_t F = cfg_.moe_intermediate;
        const size_t E = cfg_.n_routed_experts;
        const size_t V = cfg_.vocab_size;
        const size_t R = cfg_.markov_rank;

        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.05f);

        auto fill_rand = [&](AlignedVec<float>& buf, size_t n) {
            buf.resize(n);
            for (size_t i = 0; i < n; ++i) buf[i] = nd(rng);
        };

        fill_rand(main_proj_, D * (size_t(3) * D));
        main_norm_.assign(D, 1.0f);
        fill_rand(embed_table_, V * D);
        fill_rand(lm_head_, V * D);
        fill_rand(markov_embed_, V * R);
        fill_rand(markov_head_, V * R);
        fill_rand(confidence_proj_, D + R);

        layers_.resize(cfg_.num_layers);
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            auto& blk = layers_[l];
            blk.attn_norm.assign(D, 1.0f);
            fill_rand(blk.wq, D * D);
            fill_rand(blk.wk, D * D);
            fill_rand(blk.wv, D * D);
            fill_rand(blk.wo, D * D);
            blk.ffn_norm.assign(D, 1.0f);
            fill_rand(blk.gate_w, E * D);
            blk.gate_bias.assign(E, 0.0f);
            fill_rand(blk.routed_w1, E * F * D);
            fill_rand(blk.routed_w3, E * F * D);
            fill_rand(blk.routed_w2, E * D * F);
            fill_rand(blk.shared_w1, F * D);
            fill_rand(blk.shared_w3, F * D);
            fill_rand(blk.shared_w2, D * F);
            blk.swa_k_ring.assign(size_t(cfg_.sliding_window) * D, 0.0f);
            blk.swa_v_ring.assign(size_t(cfg_.sliding_window) * D, 0.0f);
            blk.swa_write_pos = 0;
            blk.swa_count = 0;
        }
        alloc_scratch();
        weights_ready_ = true;
    }

    // Capture `h.mean(dim=2)` from 4-stream attention INPUT of layers {37, 38, 39}
    void capture_feature_from_4stream(uint32_t layer_idx, const float* h_4stream) noexcept {
        if (!h_4stream || cfg_.hidden_size == 0) return;
        int slot = -1;
        for (int s = 0; s < 3; ++s) {
            if (cfg_.feature_layers[s] == layer_idx) { slot = s; break; }
        }
        if (slot < 0) return;

        const uint32_t D = cfg_.hidden_size;
        const float* s0 = h_4stream;
        const float* s1 = h_4stream + D;
        const float* s2 = h_4stream + 2u * D;
        const float* s3 = h_4stream + 3u * D;
        float* dst = captured_features_[slot].data();
        const __m256 vq = _mm256_set1_ps(0.25f);
        uint32_t d = 0;
        for (; d + 8 <= D; d += 8) {
            __m256 sum = _mm256_add_ps(
                _mm256_add_ps(_mm256_loadu_ps(s0 + d), _mm256_loadu_ps(s1 + d)),
                _mm256_add_ps(_mm256_loadu_ps(s2 + d), _mm256_loadu_ps(s3 + d)));
            _mm256_storeu_ps(dst + d, _mm256_mul_ps(sum, vq));
        }
        for (; d < D; ++d) {
            dst[d] = 0.25f * (s0[d] + s1[d] + s2[d] + s3[d]);
        }
        captured_mask_ |= (1u << slot);
    }

    uint8_t captured_mask() const noexcept { return captured_mask_; }

    // Project concatenated [L37, L38, L39] features (`3*D`) -> `main_norm(main_proj(...))` (`D`)
    bool compute_main_hidden(float* out_D) noexcept {
        if (!out_D || cfg_.hidden_size == 0) return false;
        const uint32_t D = cfg_.hidden_size;
        for (int s = 0; s < 3; ++s) {
            std::memcpy(captured_concat_.data() + size_t(s) * D,
                        captured_features_[s].data(), size_t(D) * sizeof(float));
        }
        if (main_proj_.size() == size_t(D) * 3u * D) {
            for (uint32_t r = 0; r < D; ++r) {
                main_hidden_[r] = spectral::simd::dot_f32_avx2(
                    main_proj_.data() + size_t(r) * (3u * D),
                    captured_concat_.data(),
                    size_t(3) * D);
            }
            const float* nw = (main_norm_.size() == D) ? main_norm_.data() : nullptr;
            runtime::rmsnorm_avx2(main_hidden_.data(), nw, out_D, D, cfg_.rms_norm_eps);
            return true;
        }
        // Safe fallback if weights not attached
        for (uint32_t d = 0; d < D; ++d) {
            out_D[d] = (captured_features_[0][d] + captured_features_[1][d] + captured_features_[2][d]) / 3.0f;
        }
        return false;
    }

    // Draft a `block_size = 5` speculative block: `[base_token_id, 128799, 128799, 128799, 128799]`
    // Null/zero-dim safe (returns empty result when uninitialized!)
    DSparkDraftResult draft_block5(uint32_t base_token_id, bool return_logits = false) {
        DSparkDraftResult res;
        if (!is_initialized() || cfg_.block_size == 0) return res;

        const uint32_t B = cfg_.block_size; // 5
        const uint32_t D = cfg_.hidden_size;
        const uint32_t F = cfg_.moe_intermediate;
        const uint32_t E = cfg_.n_routed_experts;
        const uint32_t K = std::min(cfg_.top_k, E);
        const uint32_t V = cfg_.vocab_size;
        const uint32_t R = cfg_.markov_rank;

        compute_main_hidden(main_hidden_.data());

        // Construct block_size=5 hidden states `[tok, noise, noise, noise, noise]` + main_hidden_
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t tid = ((b == 0) ? base_token_id : cfg_.noise_token_id) % V;
            const float* emb = embed_table_.data() + size_t(tid) * D;
            float* hb = block_h_.data() + size_t(b) * D;
            for (uint32_t d = 0; d < D; ++d) {
                hb[d] = emb[d] + ((b == 0) ? main_hidden_[d] : 0.25f * main_hidden_[d]);
            }
        }

        // Run mtp.0..2 bidirectional block_size=5 + SWA-128 + 128E top-3 MoE
        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            auto& blk = layers_[l];
            for (uint32_t b = 0; b < B; ++b) {
                runtime::rmsnorm_avx2(block_h_.data() + size_t(b) * D, blk.attn_norm.data(),
                                      tmp_norm_.data() + size_t(b) * D, D, cfg_.rms_norm_eps);
                const float* xn = tmp_norm_.data() + size_t(b) * D;
                float* qb = block_q_.data() + size_t(b) * D;
                float* kb = block_k_.data() + size_t(b) * D;
                float* vb = block_v_.data() + size_t(b) * D;
                for (uint32_t r = 0; r < D; ++r) {
                    qb[r] = spectral::simd::dot_f32_avx2(blk.wq.data() + size_t(r) * D, xn, D);
                    kb[r] = spectral::simd::dot_f32_avx2(blk.wk.data() + size_t(r) * D, xn, D);
                    vb[r] = spectral::simd::dot_f32_avx2(blk.wv.data() + size_t(r) * D, xn, D);
                }
            }

            // Bidirectional attention over SWA history + all B block tokens
            const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
            for (uint32_t b = 0; b < B; ++b) {
                const float* qb = block_q_.data() + size_t(b) * D;
                float* ob = block_attn_o_.data();
                std::fill_n(ob, D, 0.0f);
                float m_max = -1e30f;
                float sum_exp = 0.0f;
                auto attend_kv = [&](const float* k_vec, const float* v_vec) noexcept {
                    const float sc = spectral::simd::dot_f32_avx2(qb, k_vec, D) * inv_sd;
                    const float m_new = std::max(m_max, sc);
                    const float alpha = std::exp(m_max - m_new);
                    const float p = std::exp(sc - m_new);
                    sum_exp = sum_exp * alpha + p;
                    for (uint32_t d = 0; d < D; ++d) ob[d] = ob[d] * alpha + p * v_vec[d];
                    m_max = m_new;
                };
                for (size_t s = 0; s < blk.swa_count; ++s) {
                    attend_kv(blk.swa_k_ring.data() + s * D, blk.swa_v_ring.data() + s * D);
                }
                for (uint32_t s = 0; s < B; ++s) {
                    attend_kv(block_k_.data() + size_t(s) * D, block_v_.data() + size_t(s) * D);
                }
                const float inv_sum = 1.0f / std::max(sum_exp, 1e-20f);
                for (uint32_t d = 0; d < D; ++d) ob[d] *= inv_sum;

                float* hb = block_h_.data() + size_t(b) * D;
                for (uint32_t r = 0; r < D; ++r) {
                    hb[r] += spectral::simd::dot_f32_avx2(blk.wo.data() + size_t(r) * D, ob, D);
                }
            }

            // Append position-0 K/V into SWA-128 ring (committed base token slot)
            const size_t slot = blk.swa_write_pos % cfg_.sliding_window;
            std::memcpy(blk.swa_k_ring.data() + slot * D, block_k_.data(), size_t(D) * sizeof(float));
            std::memcpy(blk.swa_v_ring.data() + slot * D, block_v_.data(), size_t(D) * sizeof(float));
            blk.swa_write_pos = (blk.swa_write_pos + 1u) % cfg_.sliding_window;
            if (blk.swa_count < cfg_.sliding_window) ++blk.swa_count;

            // MoE FFN (128 routed experts, top_k=3 + 1 shared expert, asymmetric clamped SwiGLU)
            for (uint32_t b = 0; b < B; ++b) {
                float* hb = block_h_.data() + size_t(b) * D;
                runtime::rmsnorm_avx2(hb, blk.ffn_norm.data(), tmp_xn_.data(), D, cfg_.rms_norm_eps);

                runtime::moe_route_sqrt_softplus_avx2(
                    tmp_xn_.data(), blk.gate_w.data(), blk.gate_bias.data(), nullptr, false,
                    D, E, K, cfg_.routed_scale,
                    topk_ids_.data(), topk_w_.data(), router_scores_.data(), router_sel_.data());

                std::fill_n(ffn_acc_.data(), D, 0.0f);
                for (uint32_t k = 0; k < K; ++k) {
                    const uint32_t e = topk_ids_[k];
                    const float rw = topk_w_[k];
                    const float* w1_e = blk.routed_w1.data() + size_t(e) * F * D;
                    const float* w3_e = blk.routed_w3.data() + size_t(e) * F * D;
                    const float* w2_e = blk.routed_w2.data() + size_t(e) * D * F;
                    for (uint32_t f = 0; f < F; ++f) {
                        ffn_g_[f] = spectral::simd::dot_f32_avx2(w1_e + size_t(f) * D, tmp_xn_.data(), D);
                        ffn_u_[f] = spectral::simd::dot_f32_avx2(w3_e + size_t(f) * D, tmp_xn_.data(), D);
                    }
                    runtime::swiglu_asymmetric_clamped_avx2(
                        ffn_g_.data(), ffn_u_.data(), ffn_g_.data(), F, rw, cfg_.swiglu_limit);
                    for (uint32_t r = 0; r < D; ++r) {
                        ffn_acc_[r] += spectral::simd::dot_f32_avx2(w2_e + size_t(r) * F, ffn_g_.data(), F);
                    }
                }

                // Shared expert
                if (cfg_.n_shared_experts > 0) {
                    for (uint32_t f = 0; f < F; ++f) {
                        ffn_g_[f] = spectral::simd::dot_f32_avx2(blk.shared_w1.data() + size_t(f) * D, tmp_xn_.data(), D);
                        ffn_u_[f] = spectral::simd::dot_f32_avx2(blk.shared_w3.data() + size_t(f) * D, tmp_xn_.data(), D);
                    }
                    runtime::swiglu_asymmetric_clamped_avx2(
                        ffn_g_.data(), ffn_u_.data(), ffn_g_.data(), F, 1.0f, cfg_.swiglu_limit);
                    for (uint32_t r = 0; r < D; ++r) {
                        ffn_acc_[r] += spectral::simd::dot_f32_avx2(blk.shared_w2.data() + size_t(r) * F, ffn_g_.data(), F);
                    }
                }
                for (uint32_t d = 0; d < D; ++d) hb[d] += ffn_acc_[d];
            }
        }

        // Sequential Markov head (rank-256) + Confidence head across the 5 positions
        res.tokens.resize(B);
        res.confidences.resize(B);
        if (return_logits) res.logits.assign(size_t(B) * V, 0.0f);

        uint32_t prev_tok = base_token_id % V;
        for (uint32_t b = 0; b < B; ++b) {
            const float* hb = block_h_.data() + size_t(b) * D;
            const float* m_ctx = markov_embed_.data() + size_t(prev_tok) * R;

            uint32_t best_v = 0;
            float best_logit = -1e38f;
            for (uint32_t v = 0; v < V; ++v) {
                const float base_l = spectral::simd::dot_f32_avx2(lm_head_.data() + size_t(v) * D, hb, D);
                const float markov_l = spectral::simd::dot_f32_avx2(markov_head_.data() + size_t(v) * R, m_ctx, R);
                const float tot = base_l + markov_l;
                if (return_logits) res.logits[size_t(b) * V + v] = tot;
                if (tot > best_logit) {
                    best_logit = tot;
                    best_v = v;
                }
            }
            res.tokens[b] = best_v;
            prev_tok = best_v;

            // Confidence head: sigmoid(dot(confidence_proj, concat(hb, m_ctx)))
            std::memcpy(conf_in_.data(), hb, size_t(D) * sizeof(float));
            std::memcpy(conf_in_.data() + D, m_ctx, size_t(R) * sizeof(float));
            const float c_raw = spectral::simd::dot_f32_avx2(confidence_proj_.data(), conf_in_.data(), D + R);
            res.confidences[b] = 1.0f / (1.0f + std::exp(-c_raw));
        }
        return res;
    }

    // Verify drafted tokens against target verifier logits `[M x V]` (null-safe!)
    static size_t verify_and_accept(
        const float* target_logits_m,
        size_t batch_m,
        size_t vocab_size,
        const DSparkDraftResult& draft,
        std::vector<uint32_t>& accepted_out) noexcept
    {
        accepted_out.clear();
        if (!target_logits_m || batch_m == 0 || vocab_size == 0 || draft.tokens.empty()) return 0;
        const size_t n = std::min(batch_m, draft.tokens.size());
        for (size_t m = 0; m < n; ++m) {
            const float* row = target_logits_m + m * vocab_size;
            uint32_t argmax_v = 0;
            float best = row[0];
            for (size_t v = 1; v < vocab_size; ++v) {
                if (row[v] > best) { best = row[v]; argmax_v = static_cast<uint32_t>(v); }
            }
            if (!std::isfinite(best)) break;
            accepted_out.push_back(argmax_v);
            if (argmax_v != draft.tokens[m]) break;
        }
        return accepted_out.size();
    }

private:
    void alloc_scratch() {
        const size_t B = std::max<size_t>(1, cfg_.block_size);
        const size_t D = cfg_.hidden_size;
        const size_t F = cfg_.moe_intermediate;
        const size_t E = cfg_.n_routed_experts;
        const size_t K = std::max<size_t>(1, cfg_.top_k);
        const size_t R = cfg_.markov_rank;

        block_h_.assign(B * D, 0.0f);
        tmp_norm_.assign(B * D, 0.0f);
        block_q_.assign(B * D, 0.0f);
        block_k_.assign(B * D, 0.0f);
        block_v_.assign(B * D, 0.0f);
        block_attn_o_.assign(D, 0.0f);
        tmp_xn_.assign(D, 0.0f);
        ffn_acc_.assign(D, 0.0f);
        ffn_g_.assign(F, 0.0f);
        ffn_u_.assign(F, 0.0f);
        topk_ids_.assign(K, 0u);
        topk_w_.assign(K, 0.0f);
        router_scores_.assign(E, 0.0f);
        router_sel_.assign(E, 0.0f);
        conf_in_.assign(D + R, 0.0f);
    }

    DSparkMtpConfig cfg_;
    DraftConfidenceV1 draft_conf_{};
    bool weights_ready_ = false;
    uint8_t captured_mask_ = 0u;

    std::array<AlignedVec<float>, 3> captured_features_;
    AlignedVec<float> captured_concat_;
    AlignedVec<float> main_hidden_;
    AlignedVec<float> main_proj_;
    AlignedVec<float> main_norm_;

    AlignedVec<float> embed_table_;
    AlignedVec<float> lm_head_;
    AlignedVec<float> markov_embed_;
    AlignedVec<float> markov_head_;
    AlignedVec<float> confidence_proj_;
    std::vector<DSparkBlockLayer> layers_;

    // Reusable zero-alloc scratch
    AlignedVec<float> block_h_, tmp_norm_, block_q_, block_k_, block_v_, block_attn_o_;
    AlignedVec<float> tmp_xn_, ffn_acc_, ffn_g_, ffn_u_;
    std::vector<uint16_t> topk_ids_;
    AlignedVec<float> topk_w_, router_scores_, router_sel_, conf_in_;
};

} // namespace spectral::compression

namespace spectral::memory {
using DSparkMtpConfig = spectral::compression::DSparkMtpConfig;
using DSparkMtpEngine    = spectral::compression::DSparkMtpEngine;
using DraftConfidenceV1  = spectral::compression::DraftConfidenceV1;
using DraftHardwareTarget = spectral::compression::DraftHardwareTarget;
} // namespace spectral::memory
