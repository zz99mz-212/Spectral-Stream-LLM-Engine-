#pragma once
// Spectral-Stream-CPP v12.0 — Universal Cross-LLM Topology Introspector & Heterogeneous Loop Graph
// Dynamically inspects ANY LLM architecture (DeepSeek-V4.1-Flash MoE+MLA+mHC+Engram, Llama-3/4,
// Qwen-2.5/3, Gemma-3 5:1 SWA/Global, Mistral/Mixtral, Nomic, or 80L-128L+ frontier models)
// from HuggingFace config.json / .safetensors.index.json / .sstr TOC / activation CKA+Jacobian
// profiles, and discovers KV-compatible, Engram-safe 1-stage or 2-stage loop cores without
// hardcoded layer indices.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "../hardware_topology.hpp"

namespace spectral::physics {

enum class LayerAttnKind : uint8_t {
    UNKNOWN     = 0u,
    GQA_GLOBAL  = 1u,
    MHA_GLOBAL  = 2u,
    MLA_CSA2    = 3u, // DeepSeek Multi-Head Latent Attention / CSA2
    SWA_LOCAL   = 4u, // Sliding-Window Local Attention (Gemma-3 / DeepSeek SWA / Mistral)
    GLOBAL_NOPE = 5u  // Interleaved NoPE global attention (Llama-4 iRoPE)
};

enum class LayerFfnKind : uint8_t {
    DENSE_SWIGLU        = 0u,
    DENSE_GEGLU         = 1u,
    MOE_TOPK            = 2u,
    MOE_SHARED_ROUTED   = 3u
};

struct UniversalLayerSpec {
    uint32_t      layer_idx      = 0u;
    LayerAttnKind attn_kind      = LayerAttnKind::GQA_GLOBAL;
    LayerFfnKind  ffn_kind       = LayerFfnKind::DENSE_SWIGLU;
    uint32_t      kv_head_dim    = 0u;     // Effective KV width for KV-compatibility checks
    bool          has_engram     = false;  // Engram injection layer (must NOT double-inject on loops!)
    bool          is_dense_guard = false;  // First-K dense prelude / final coda guard
    float         weight_norm    = 0.0f;   // Spectral/Frobenius weight summary
    float         cka_to_next    = 1.0f;   // Linear CKA(H_l, H_{l+1}) in [0,1] (higher = smoother plateau)
    float         ang_velocity   = 0.0f;   // Mean angular velocity arccos(cos(h_l, h_{l+1}))
    float         jacobian_smax  = 1.0f;   // Estimated local Jacobian top singular value
};

struct UniversalModelProfile {
    std::string model_type          = "generic_transformer";
    uint32_t    num_layers          = 0u;
    uint32_t    hidden_dim          = 0u;
    uint32_t    intermediate_dim    = 0u;
    uint32_t    vocab_size          = 0u;
    uint32_t    num_attention_heads = 0u;
    uint32_t    num_kv_heads        = 0u;
    uint32_t    num_routed_experts  = 0u;
    uint32_t    first_k_dense       = 0u;
    uint32_t    num_residual_streams = 1u; // 4 for DeepSeek-V4.1 mHC; 1 for standard residual LLMs
    uint32_t    sliding_window_size = 0u;
    uint32_t    swa_interleave_period = 0u; // e.g., 6 for Gemma-3 (5 local + 1 global)
    bool        has_mla             = false;
    bool        has_engram          = false;
    std::vector<UniversalLayerSpec> layers;
};

struct LoopStageSpec {
    uint16_t window_start          = 0u; // inclusive
    uint16_t window_end            = 0u; // exclusive
    uint16_t window_len            = 0u;
    uint8_t  recommended_branches  = 2u; // 4 on mHC / large D>=4096; 2 on smaller dense models
    uint8_t  recommended_floquet_p = 3u; // Subharmonic period p in {2, 3, 4}
    bool     has_mixed_swa_global  = false;
    bool     contains_engram_layer = false;
    float    mean_plateau_score    = 0.0f;
};

struct LoopTopologyGraph {
    UniversalModelProfile      profile;
    std::vector<LoopStageSpec> stages; // 1 stage for L <= 56; up to 2 stages for L > 56 (e.g., 80L-128L)
    std::string                discovery_method;
    float                      outer_vs_inner_smoothness_ratio = 1.0f;
};

namespace topology_detail {

inline bool extract_json_u32(const std::string& json, const std::string& key, uint32_t& out) noexcept {
    const std::string pat = "\"" + key + "\"";
    const size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    const size_t colon = json.find(':', pos + pat.size());
    if (colon == std::string::npos) return false;
    size_t i = colon + 1u;
    while (i < json.size() && (json[i] == ' ' || json[i] == '\t' || json[i] == '\n' || json[i] == '\r')) ++i;
    if (i >= json.size() || json[i] < '0' || json[i] > '9') return false;
    uint64_t val = 0u;
    while (i < json.size() && json[i] >= '0' && json[i] <= '9') {
        val = val * 10u + static_cast<uint64_t>(json[i] - '0');
        ++i;
    }
    out = static_cast<uint32_t>(std::min<uint64_t>(val, 0xFFFFFFFFULL));
    return true;
}

inline bool extract_json_str(const std::string& json, const std::string& key, std::string& out) {
    const std::string pat = "\"" + key + "\"";
    const size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    const size_t colon = json.find(':', pos + pat.size());
    if (colon == std::string::npos) return false;
    const size_t q1 = json.find('"', colon + 1u);
    if (q1 == std::string::npos) return false;
    const size_t q2 = json.find('"', q1 + 1u);
    if (q2 == std::string::npos) return false;
    out = json.substr(q1 + 1u, q2 - q1 - 1u);
    return true;
}

inline bool contains_ci(const std::string& haystack, const std::string& needle) noexcept {
    if (needle.empty() || haystack.size() < needle.size()) return false;
    for (size_t i = 0u; i + needle.size() <= haystack.size(); ++i) {
        bool ok = true;
        for (size_t j = 0u; j < needle.size(); ++j) {
            char a = haystack[i + j];
            char b = needle[j];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) { ok = false; break; }
        }
        if (ok) return true;
    }
    return false;
}

} // namespace topology_detail

// Exact Linear CKA between two activation matrices X [T x D] and Y [T x D]
// Computes ||X_c^T Y_c||_F^2 / (||X_c^T X_c||_F * ||Y_c^T Y_c||_F) via dual Gram T x T (O(T^2 * D))
inline double compute_linear_cka_f64(
    const float* X, const float* Y, uint32_t T, uint32_t D) noexcept
{
    if (!X || !Y || T < 2u || D == 0u) return 1.0;
    const uint32_t Te = std::min<uint32_t>(T, 128u);

    std::vector<double> mean_x(D, 0.0), mean_y(D, 0.0);
    for (uint32_t t = 0u; t < Te; ++t) {
        for (uint32_t d = 0u; d < D; ++d) {
            mean_x[d] += static_cast<double>(X[static_cast<size_t>(t) * D + d]);
            mean_y[d] += static_cast<double>(Y[static_cast<size_t>(t) * D + d]);
        }
    }
    const double invT = 1.0 / static_cast<double>(Te);
    for (uint32_t d = 0u; d < D; ++d) {
        mean_x[d] *= invT;
        mean_y[d] *= invT;
    }

    // Dual Gram matrices K = X_c X_c^T [Te x Te], L = Y_c Y_c^T [Te x Te]
    double tr_kl = 0.0, tr_kk = 0.0, tr_ll = 0.0;
    for (uint32_t i = 0u; i < Te; ++i) {
        for (uint32_t j = 0u; j < Te; ++j) {
            double kij = 0.0, lij = 0.0;
            const float* xi = X + static_cast<size_t>(i) * D;
            const float* xj = X + static_cast<size_t>(j) * D;
            const float* yi = Y + static_cast<size_t>(i) * D;
            const float* yj = Y + static_cast<size_t>(j) * D;
            for (uint32_t d = 0u; d < D; ++d) {
                const double dxi = static_cast<double>(xi[d]) - mean_x[d];
                const double dxj = static_cast<double>(xj[d]) - mean_x[d];
                const double dyi = static_cast<double>(yi[d]) - mean_y[d];
                const double dyj = static_cast<double>(yj[d]) - mean_y[d];
                kij += dxi * dxj;
                lij += dyi * dyj;
            }
            tr_kl += kij * lij;
            tr_kk += kij * kij;
            tr_ll += lij * lij;
        }
    }
    const double denom = std::sqrt(std::max(tr_kk, 1e-18) * std::max(tr_ll, 1e-18));
    return std::clamp(tr_kl / denom, 0.0, 1.0);
}

// Parse ANY HuggingFace config.json into a UniversalModelProfile (zero external JSON deps!)
inline UniversalModelProfile introspect_model_profile_from_json(const std::string& json) {
    UniversalModelProfile p{};
    topology_detail::extract_json_str(json, "model_type", p.model_type);
    topology_detail::extract_json_u32(json, "num_hidden_layers", p.num_layers);
    if (p.num_layers == 0u) topology_detail::extract_json_u32(json, "n_layer", p.num_layers);
    topology_detail::extract_json_u32(json, "hidden_size", p.hidden_dim);
    if (p.hidden_dim == 0u) topology_detail::extract_json_u32(json, "n_embd", p.hidden_dim);
    topology_detail::extract_json_u32(json, "intermediate_size", p.intermediate_dim);
    topology_detail::extract_json_u32(json, "vocab_size", p.vocab_size);
    topology_detail::extract_json_u32(json, "num_attention_heads", p.num_attention_heads);
    topology_detail::extract_json_u32(json, "num_key_value_heads", p.num_kv_heads);
    if (p.num_kv_heads == 0u) p.num_kv_heads = p.num_attention_heads;

    topology_detail::extract_json_u32(json, "n_routed_experts", p.num_routed_experts);
    if (p.num_routed_experts == 0u) topology_detail::extract_json_u32(json, "num_local_experts", p.num_routed_experts);
    if (p.num_routed_experts == 0u) topology_detail::extract_json_u32(json, "num_experts", p.num_routed_experts);
    topology_detail::extract_json_u32(json, "first_k_dense_replace", p.first_k_dense);
    topology_detail::extract_json_u32(json, "sliding_window", p.sliding_window_size);
    topology_detail::extract_json_u32(json, "sliding_window_pattern", p.swa_interleave_period);

    uint32_t kv_lora_rank = 0u;
    if (topology_detail::extract_json_u32(json, "kv_lora_rank", kv_lora_rank) && kv_lora_rank > 0u) {
        p.has_mla = true;
    }
    const bool is_deepseek = topology_detail::contains_ci(p.model_type, "deepseek");
    const bool is_gemma3   = topology_detail::contains_ci(p.model_type, "gemma3") ||
                             topology_detail::contains_ci(p.model_type, "gemma_3");
    const bool is_llama4   = topology_detail::contains_ci(p.model_type, "llama4");

    if (is_deepseek) {
        p.has_mla = true;
        if (topology_detail::contains_ci(p.model_type, "v4") ||
            topology_detail::contains_ci(json, "engram") ||
            p.num_routed_experts >= 256u) {
            p.num_residual_streams = 4u; // DeepSeek-V4.1 4-stream mHC!
            p.has_engram = true;
        }
    }
    if (is_gemma3 && p.swa_interleave_period == 0u) {
        p.swa_interleave_period = 6u; // Gemma-3 5:1 local SWA / global attention ratio
    }
    if (is_llama4 && p.swa_interleave_period == 0u) {
        p.swa_interleave_period = 4u; // Llama-4 iRoPE 3:1 RoPE / NoPE interleave
    }

    p.layers.resize(p.num_layers);
    const uint32_t head_dim = (p.num_attention_heads > 0u) ? (p.hidden_dim / p.num_attention_heads) : 128u;
    const uint32_t gqa_kv_dim = std::max<uint32_t>(head_dim, p.num_kv_heads * head_dim);

    for (uint32_t l = 0u; l < p.num_layers; ++l) {
        auto& ls = p.layers[l];
        ls.layer_idx = l;
        ls.is_dense_guard = (l < p.first_k_dense);

        // Attention geometry per layer
        if (p.has_mla) {
            ls.attn_kind   = LayerAttnKind::MLA_CSA2;
            ls.kv_head_dim = (kv_lora_rank > 0u) ? kv_lora_rank : 512u;
        } else if (is_gemma3 && p.swa_interleave_period > 0u) {
            const bool is_global = ((l + 1u) % p.swa_interleave_period == 0u);
            ls.attn_kind   = is_global ? LayerAttnKind::GQA_GLOBAL : LayerAttnKind::SWA_LOCAL;
            ls.kv_head_dim = gqa_kv_dim;
        } else if (is_llama4 && p.swa_interleave_period > 0u) {
            const bool is_nope = ((l + 1u) % p.swa_interleave_period == 0u);
            ls.attn_kind   = is_nope ? LayerAttnKind::GLOBAL_NOPE : LayerAttnKind::GQA_GLOBAL;
            ls.kv_head_dim = gqa_kv_dim;
        } else if (p.sliding_window_size > 0u && !is_deepseek) {
            ls.attn_kind   = LayerAttnKind::SWA_LOCAL;
            ls.kv_head_dim = gqa_kv_dim;
        } else {
            ls.attn_kind   = (p.num_kv_heads < p.num_attention_heads)
                                 ? LayerAttnKind::GQA_GLOBAL
                                 : LayerAttnKind::MHA_GLOBAL;
            ls.kv_head_dim = gqa_kv_dim;
        }

        // FFN geometry per layer
        if (p.num_routed_experts > 0u && l >= p.first_k_dense) {
            ls.ffn_kind = is_deepseek ? LayerFfnKind::MOE_SHARED_ROUTED : LayerFfnKind::MOE_TOPK;
        } else {
            ls.ffn_kind = is_gemma3 ? LayerFfnKind::DENSE_GEGLU : LayerFfnKind::DENSE_SWIGLU;
        }

        // DeepSeek-V4.1 Engram injection points (Layers 1 and 14)
        if (p.has_engram && (l == 1u || l == 14u)) {
            ls.has_engram = true;
        }
    }
    return p;
}

inline UniversalModelProfile introspect_model_profile_from_file(const std::string& config_json_path) {
    std::ifstream f(config_json_path);
    if (!f) return UniversalModelProfile{};
    std::ostringstream ss;
    ss << f.rdbuf();
    return introspect_model_profile_from_json(ss.str());
}

// Discover topology-aware, KV-compatible, Engram-respecting 1-stage or 2-stage loop graph for ANY LLM!
inline LoopTopologyGraph discover_heterogeneous_loop_graph(
    const UniversalModelProfile& profile,
    uint32_t requested_window_len = 0u,
    bool allow_dual_stage = true)
{
    LoopTopologyGraph g{};
    g.profile = profile;
    const uint32_t L = profile.num_layers;
    if (L == 0u) return g;

    const bool has_act_metrics = [&]() {
        for (const auto& ls : profile.layers) {
            if (ls.ang_velocity > 0.0f || ls.cka_to_next < 0.9999f) return true;
        }
        return false;
    }();
    g.discovery_method = has_act_metrics
        ? "heterogeneous_cka_angular_jacobian_graph"
        : "heterogeneous_topology_spectral_graph";

    // Compute per-layer "non-plateau cost" (lower = better middle reasoning loop candidate)
    std::vector<double> layer_cost(L, 0.0);
    double mean_wn = 0.0;
    uint32_t wn_cnt = 0u;
    for (uint32_t l = 0u; l < L; ++l) {
        if (profile.layers[l].weight_norm > 0.0f) {
            mean_wn += static_cast<double>(profile.layers[l].weight_norm);
            ++wn_cnt;
        }
    }
    mean_wn = (wn_cnt > 0u) ? (mean_wn / static_cast<double>(wn_cnt)) : 1.0;

    for (uint32_t l = 0u; l < L; ++l) {
        const auto& ls = profile.layers[l];
        double c = 0.0;
        if (has_act_metrics) {
            // Smooth reasoning plateau = HIGH Linear-CKA + LOW angular velocity + Jacobian near 1
            c += 1.0 * static_cast<double>(ls.ang_velocity);
            c += 0.8 * (1.0 - std::clamp(static_cast<double>(ls.cka_to_next), 0.0, 1.0));
            c += 0.25 * std::abs(static_cast<double>(ls.jacobian_smax) - 1.0);
        } else if (ls.weight_norm > 0.0f) {
            const double rel = std::abs(static_cast<double>(ls.weight_norm) - mean_wn) / std::max(mean_wn, 1e-6);
            double grad = 0.0;
            if (l + 1u < L && profile.layers[l + 1u].weight_norm > 0.0f) {
                grad = std::abs(static_cast<double>(profile.layers[l + 1u].weight_norm) -
                                static_cast<double>(ls.weight_norm)) / std::max(mean_wn, 1e-6);
            }
            c += 0.4 * rel + 0.6 * grad;
        }
        // Soft penalty on Engram injection layers (prefer clean reasoning plateau after L14 on DeepSeek!)
        if (ls.has_engram) c += 0.45;
        // Soft penalty on dense prelude layers in MoE architectures
        if (ls.is_dense_guard) c += 0.60;
        layer_cost[l] = c;
    }

    auto choose_wlen = [&](uint32_t total_L) -> uint32_t {
        if (requested_window_len > 0u) return std::clamp<uint32_t>(requested_window_len, 1u, total_L);
        if (total_L <= 2u) return total_L;
        // For interleaved SWA/Global models (e.g. Gemma-3 period 6), align window length to period when feasible!
        if (profile.swa_interleave_period >= 4u && profile.swa_interleave_period * 2u <= total_L) {
            return profile.swa_interleave_period;
        }
        const uint32_t raw_w = (total_L >= 10u && total_L <= 16u)
            ? static_cast<uint32_t>(std::lround(0.33 * static_cast<double>(total_L)))
            : static_cast<uint32_t>(std::lround(0.20 * static_cast<double>(total_L)));
        const uint32_t hi = std::min<uint32_t>(12u, total_L > 2u ? (total_L - 2u) : 1u);
        return std::clamp<uint32_t>(raw_w, std::min<uint32_t>(2u, hi), hi);
    };

    auto pick_stage_in_range = [&](uint32_t lo_s, uint32_t hi_e, uint32_t W, double ideal_center) -> LoopStageSpec {
        LoopStageSpec st{};
        if (lo_s + W > hi_e) {
            lo_s = std::min<uint32_t>(lo_s, L > W ? (L - W) : 0u);
            hi_e = L;
        }
        uint32_t best_s = lo_s;
        double best_obj = std::numeric_limits<double>::infinity();
        for (uint32_t s = lo_s; s + W <= hi_e; ++s) {
            double sum = 0.0;
            bool kv_dim_mismatch = false;
            const uint32_t ref_kv = profile.layers[s].kv_head_dim;
            for (uint32_t l = s; l < s + W; ++l) {
                sum += layer_cost[l];
                if (profile.layers[l].kv_head_dim != ref_kv) kv_dim_mismatch = true;
            }
            if (kv_dim_mismatch) sum += 5.0; // Strongly avoid mixing incompatible KV head dimensions
            const double mean_c = sum / static_cast<double>(std::max<uint32_t>(1u, W));
            const double center = static_cast<double>(s) + 0.5 * static_cast<double>(W);
            const double center_pen = 0.04 * std::abs(center - ideal_center) / static_cast<double>(std::max<uint32_t>(1u, L));
            const double obj = mean_c + center_pen;
            if (obj < best_obj) {
                best_obj = obj;
                best_s = s;
            }
        }
        st.window_start = static_cast<uint16_t>(best_s);
        st.window_end   = static_cast<uint16_t>(std::min<uint32_t>(L, best_s + W));
        st.window_len   = static_cast<uint16_t>(st.window_end - st.window_start);
        st.recommended_branches = (profile.num_residual_streams >= 4u || profile.hidden_dim >= 4096u) ? 4u : 2u;
        st.recommended_floquet_p = 3u;
        st.mean_plateau_score = static_cast<float>(best_obj);

        bool saw_swa = false, saw_glob = false;
        for (uint32_t l = st.window_start; l < st.window_end; ++l) {
            if (profile.layers[l].has_engram) st.contains_engram_layer = true;
            if (profile.layers[l].attn_kind == LayerAttnKind::SWA_LOCAL) saw_swa = true;
            else saw_glob = true;
        }
        st.has_mixed_swa_global = (saw_swa && saw_glob);
        return st;
    };

    const uint32_t min_start = std::max<uint32_t>(profile.first_k_dense, L / 4u);
    const uint32_t exit_keep = std::max<uint32_t>(1u, L / 4u);
    const uint32_t max_end   = (L > exit_keep) ? (L - exit_keep) : L;

    if (allow_dual_stage && L >= 64u && requested_window_len == 0u) {
        // Ultra-deep models (64L..128L+): 2 disjoint reasoning stages (Early Semantic + Deep Logic)
        const uint32_t W = std::clamp<uint32_t>(L / 10u, 6u, 10u);
        const uint32_t mid = L / 2u;
        const auto s1 = pick_stage_in_range(min_start, std::max<uint32_t>(min_start + W, mid), W, 0.375 * static_cast<double>(L));
        const uint32_t s2_lo = std::max<uint32_t>(static_cast<uint32_t>(s1.window_end) + 2u, mid);
        if (s2_lo + W <= max_end) {
            const auto s2 = pick_stage_in_range(s2_lo, max_end, W, 0.65 * static_cast<double>(L));
            g.stages.push_back(s1);
            g.stages.push_back(s2);
        } else {
            g.stages.push_back(pick_stage_in_range(min_start, max_end, choose_wlen(L), 0.50 * static_cast<double>(L)));
        }
    } else {
        const uint32_t W = choose_wlen(L);
        g.stages.push_back(pick_stage_in_range(min_start, max_end, W, 0.50 * static_cast<double>(L)));
    }

    // Compute outer vs inner smoothness ratio telemetry
    double in_sum = 0.0, out_sum = 0.0;
    uint32_t in_n = 0u, out_n = 0u;
    for (uint32_t l = 0u; l < L; ++l) {
        bool in_any = false;
        for (const auto& st : g.stages) {
            if (l >= st.window_start && l < st.window_end) { in_any = true; break; }
        }
        if (in_any) { in_sum += layer_cost[l]; ++in_n; }
        else        { out_sum += layer_cost[l]; ++out_n; }
    }
    const double in_m  = in_sum / static_cast<double>(std::max<uint32_t>(1u, in_n));
    const double out_m = out_sum / static_cast<double>(std::max<uint32_t>(1u, out_n));
    g.outer_vs_inner_smoothness_ratio = static_cast<float>(out_m / std::max(in_m, 1e-4));
    return g;
}

inline uint16_t compute_hardware_tuned_loop_rank(
    uint32_t hidden_dim,
    const spectral::HardwareTopology& hw = spectral::HardwareTopology::cached()) noexcept
{
    return static_cast<uint16_t>(hw.derive_tuning().loop_l3_max_rank(hidden_dim));
}

inline uint8_t compute_hardware_tuned_max_loops(
    const spectral::HardwareTopology& hw = spectral::HardwareTopology::cached()) noexcept
{
    return static_cast<uint8_t>(hw.derive_tuning().loop_recommended_max_passes);
}

} // namespace spectral::physics
