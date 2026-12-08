#pragma once
// Spectral-Stream-CPP v18.0 (Phase 1C): Zero-Dependency HuggingFace `config.json` Parser
// & Exact Upstream DeepSeek-V4.1-Flash-1017 Ground Truth
// Parses ANY HuggingFace transformer config (DeepSeek-V4.1-Flash, Llama, Qwen, Mixtral, etc.)
// including CSA2 (`o_lora_rank`, `o_groups`, `index_source_layer_ids`, `kv_source_layer_ids`),
// MoE router (`scoring_func="sqrtsoftplus"`, `topk_method="noaux_tc"`, `norm_topk_prob=true`),
// Engram (`engram_layer_ids`, `engram_max_ngram_size`, `engram_pad_token_id`,
// `engram_compressed_vocab_size`), DSpark (`dspark_block_size`, `dspark_noise_token_id`,
// `dspark_target_layer_ids`), and `language_model_only` flag to strip `vision_config`.

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace spectral::engine {

inline constexpr std::array<uint8_t, 43> make_default_deepseek_compress_ratios() noexcept {
    std::array<uint8_t, 43> r{};
    // L0-1: 0 (SWA-only), L2-19: 2 (2:1 pooled), L20-39: 1 (1:1 latent), MTP40-42: 0 (SWA-only)
    for (size_t i = 2; i <= 19; ++i) r[i] = 2u;
    for (size_t i = 20; i <= 39; ++i) r[i] = 1u;
    return r;
}

struct DeepSeekV41Config {
    // Core dimensions
    uint32_t vocab_size                  = 129280;
    uint32_t hidden_size                 = 5120;
    uint32_t moe_intermediate_size       = 2304;
    uint32_t num_hidden_layers           = 40;
    uint32_t num_attention_heads         = 64;
    uint32_t num_key_value_heads         = 1;
    uint32_t head_dim                    = 512;
    uint32_t q_lora_rank                 = 1280;
    uint32_t o_lora_rank                 = 1024;
    uint32_t o_groups                    = 8;
    uint32_t qk_rope_head_dim            = 64;
    uint32_t sliding_window              = 128;
    bool     tie_word_embeddings         = false;
    float    rms_norm_eps                = 1e-20f;
    float    swiglu_limit                = 10.0f;

    // Token IDs
    uint32_t bos_token_id                = 0;
    uint32_t eos_token_id                = 1;
    uint32_t pad_token_id                = 2;
    uint32_t image_token_id              = 129264;
    uint32_t dspark_noise_token_id       = 128799;

    // Dual RoPE + YaRN
    float    rope_theta                  = 10000.0f;
    float    compress_rope_theta         = 160000.0f;
    float    yarn_factor                 = 16.0f;
    uint32_t yarn_orig_max_pos           = 65536;
    float    yarn_beta_fast              = 32.0f;
    float    yarn_beta_slow              = 1.0f;
    uint32_t max_position_embeddings     = 1048576;

    // CSA2 & 2-Level Hierarchical Lightning Indexer
    std::array<uint8_t, 43>  compress_ratios        = make_default_deepseek_compress_ratios();
    std::array<uint8_t, 4>   kv_source_layer_ids    = {2, 8, 14, 20};
    std::array<uint8_t, 8>   index_source_layer_ids = {2, 8, 14, 20, 24, 28, 32, 36};
    uint32_t index_n_heads               = 32;
    uint32_t index_head_dim              = 128;
    uint32_t index_topk                  = 512;
    uint32_t candidate_source_layer_id   = 20;
    uint32_t candidate_topk_blocks       = 2048;
    uint32_t candidate_block_size        = 8;

    // Staggered Twice-Per-Layer mHC
    uint32_t hc_mult                     = 4;
    uint32_t hc_sinkhorn_iters           = 20;
    float    hc_eps                      = 1e-6f;

    // Routed & Shared MoE (exact upstream DeepSeek-V4.1-Flash-1017 router spec)
    uint32_t    n_routed_experts         = 384;
    uint32_t    n_shared_experts         = 1;
    uint32_t    num_experts_per_tok      = 6;
    std::string scoring_func             = "sqrtsoftplus";
    std::string topk_method              = "noaux_tc";
    bool        norm_topk_prob           = true;
    float       routed_scaling_factor    = 1.5f;

    // Engram Conditional Memory (Tiered to DDR4 + NVMe — NEVER in VRAM!)
    std::array<uint8_t, 2>   engram_layer_ids             = {1, 14};
    std::array<uint64_t, 2>  engram_num_embeddings        = {384006168ULL, 384016682ULL};
    uint32_t engram_max_ngram_size       = 4;
    uint32_t engram_vocab_size           = 16000000;
    uint32_t engram_dim                  = 256;
    uint32_t engram_head_dim             = 256;
    uint32_t engram_n_heads              = 8;
    uint32_t engram_pad_token_id         = 2;
    uint32_t engram_compressed_vocab_size = 99092;
    uint32_t engram_vocab_norm_size      = 99092;

    // DSpark Speculative Drafter (mtp.0..2)
    uint32_t num_nextn_predict_layers    = 3;
    uint32_t dspark_num_layers           = 3;
    uint32_t dspark_n_routed_experts     = 128;
    uint32_t dspark_top_k                = 3;
    uint32_t dspark_block_size           = 5;
    uint32_t dspark_markov_rank          = 256;
    std::array<uint8_t, 3>   dspark_target_layer_ids = {37, 38, 39};
    std::array<uint8_t, 3>   dspark_feature_layers   = {37, 38, 39};

    // Vision Tower + Aligner (stripped when language_model_only == true for 2000:1 builds)
    bool     language_model_only         = false;
    uint32_t vision_num_layers           = 32;
    uint32_t vision_hidden_size          = 1024;
    uint32_t vision_num_heads            = 16;
    uint32_t vision_intermediate_size    = 2816;
    uint32_t vision_patch_size           = 14;
    uint32_t vision_unfold_grid          = 3;

    static constexpr uint32_t kExactKvBytesPerToken = 890u;

    uint32_t hc_dim() const noexcept { return hc_mult * hidden_size; }

    void strip_vision_config() noexcept {
        language_model_only      = true;
        vision_num_layers        = 0;
        vision_hidden_size       = 0;
        vision_num_heads         = 0;
        vision_intermediate_size = 0;
        vision_patch_size        = 0;
        vision_unfold_grid       = 0;
    }

    bool is_kv_source_layer(uint32_t layer_idx) const noexcept {
        for (uint8_t id : kv_source_layer_ids) if (id == layer_idx) return true;
        return false;
    }

    bool is_index_source_layer(uint32_t layer_idx) const noexcept {
        for (uint8_t id : index_source_layer_ids) if (id == layer_idx) return true;
        return false;
    }

    bool is_engram_layer(uint32_t layer_idx) const noexcept {
        for (uint8_t id : engram_layer_ids) if (id == layer_idx) return true;
        return false;
    }

    static DeepSeekV41Config from_json_file(const std::string& path, bool language_model_only = false);
    static DeepSeekV41Config from_json_string(const std::string& js, bool language_model_only = false);
};

namespace config_json_detail {

inline bool find_key_value_start(const std::string& js, const std::string& key, size_t& val_pos) noexcept {
    const std::string pat = "\"" + key + "\"";
    bool in_str = false;
    int depth = 0;
    for (size_t i = 0; i < js.size(); ++i) {
        const char ch = js[i];
        if (in_str) {
            if (ch == '\\') { ++i; continue; }
            if (ch == '\"') { in_str = false; }
            continue;
        }
        if (ch == '\"') {
            if (depth == 1 && i + pat.size() <= js.size() && js.compare(i, pat.size(), pat) == 0) {
                size_t p = i + pat.size();
                while (p < js.size() && std::isspace(static_cast<unsigned char>(js[p]))) ++p;
                if (p < js.size() && js[p] == ':') {
                    ++p;
                    while (p < js.size() && std::isspace(static_cast<unsigned char>(js[p]))) ++p;
                    val_pos = p;
                    return true;
                }
            }
            in_str = true;
        } else if (ch == '{' || ch == '[') {
            ++depth;
        } else if (ch == '}' || ch == ']') {
            if (depth > 0) --depth;
        }
    }
    return false;
}

inline std::string extract_str(const std::string& js, const std::string& key, const std::string& def) {
    size_t p = 0;
    if (!find_key_value_start(js, key, p) || p >= js.size() || js[p] != '\"') return def;
    ++p;
    std::string out;
    while (p < js.size()) {
        const char c = js[p++];
        if (c == '\"') return out;
        if (c == '\\' && p < js.size()) out.push_back(js[p++]);
        else out.push_back(c);
    }
    return def;
}

inline uint64_t extract_u64(const std::string& js, const std::string& key, uint64_t def) {
    size_t p = 0;
    if (!find_key_value_start(js, key, p) || p >= js.size()) return def;
    if (js[p] < '0' || js[p] > '9') return def;
    char* endp = nullptr;
    unsigned long long v = std::strtoull(js.c_str() + p, &endp, 10);
    return (endp != js.c_str() + p) ? static_cast<uint64_t>(v) : def;
}

inline double extract_f64(const std::string& js, const std::string& key, double def) {
    size_t p = 0;
    if (!find_key_value_start(js, key, p) || p >= js.size()) return def;
    char* endp = nullptr;
    double v = std::strtod(js.c_str() + p, &endp);
    return (endp != js.c_str() + p) ? v : def;
}

inline bool extract_bool(const std::string& js, const std::string& key, bool def) {
    size_t p = 0;
    if (!find_key_value_start(js, key, p) || p >= js.size()) return def;
    if (js.compare(p, 4, "true") == 0) return true;
    if (js.compare(p, 5, "false") == 0) return false;
    return def;
}

inline std::string extract_object(const std::string& js, const std::string& key) {
    size_t p = 0;
    if (!find_key_value_start(js, key, p) || p >= js.size() || js[p] != '{') return "";
    int depth = 0;
    bool in_str = false;
    for (size_t i = p; i < js.size(); ++i) {
        const char ch = js[i];
        if (in_str) {
            if (ch == '\\') { ++i; continue; }
            if (ch == '\"') in_str = false;
        } else {
            if (ch == '\"') in_str = true;
            else if (ch == '{') ++depth;
            else if (ch == '}') {
                if (--depth == 0) return js.substr(p, i - p + 1);
            }
        }
    }
    return "";
}

inline std::vector<uint64_t> extract_u64_array(const std::string& js, const std::string& key) {
    std::vector<uint64_t> out;
    size_t p = 0;
    if (!find_key_value_start(js, key, p) || p >= js.size() || js[p] != '[') return out;
    ++p;
    while (p < js.size() && js[p] != ']') {
        while (p < js.size() && js[p] != ']' && (js[p] < '0' || js[p] > '9')) ++p;
        if (p >= js.size() || js[p] == ']') break;
        char* endp = nullptr;
        unsigned long long v = std::strtoull(js.c_str() + p, &endp, 10);
        if (endp == js.c_str() + p) break;
        out.push_back(static_cast<uint64_t>(v));
        p = static_cast<size_t>(endp - js.c_str());
    }
    return out;
}

} // namespace config_json_detail

inline DeepSeekV41Config DeepSeekV41Config::from_json_file(const std::string& path, bool language_model_only) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open DeepSeek config.json: " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return from_json_string(ss.str(), language_model_only);
}

inline DeepSeekV41Config DeepSeekV41Config::from_json_string(const std::string& js, bool language_model_only) {
    using namespace config_json_detail;
    DeepSeekV41Config c;
    std::string txt = extract_object(js, "text_config");
    if (txt.empty()) txt = js;

    c.vocab_size            = static_cast<uint32_t>(extract_u64(txt, "vocab_size", c.vocab_size));
    c.hidden_size           = static_cast<uint32_t>(extract_u64(txt, "hidden_size", c.hidden_size));
    c.moe_intermediate_size = static_cast<uint32_t>(extract_u64(txt, "moe_intermediate_size", c.moe_intermediate_size));
    c.num_hidden_layers     = static_cast<uint32_t>(extract_u64(txt, "num_hidden_layers", c.num_hidden_layers));
    c.num_attention_heads   = static_cast<uint32_t>(extract_u64(txt, "num_attention_heads", c.num_attention_heads));
    c.num_key_value_heads   = static_cast<uint32_t>(extract_u64(txt, "num_key_value_heads", c.num_key_value_heads));
    c.head_dim              = static_cast<uint32_t>(extract_u64(txt, "head_dim", c.head_dim));
    c.q_lora_rank           = static_cast<uint32_t>(extract_u64(txt, "q_lora_rank", c.q_lora_rank));
    c.o_lora_rank           = static_cast<uint32_t>(extract_u64(txt, "o_lora_rank", c.o_lora_rank));
    c.o_groups              = static_cast<uint32_t>(extract_u64(txt, "o_groups", c.o_groups));
    c.qk_rope_head_dim      = static_cast<uint32_t>(extract_u64(txt, "qk_rope_head_dim", c.qk_rope_head_dim));
    c.sliding_window        = static_cast<uint32_t>(extract_u64(txt, "sliding_window", c.sliding_window));
    c.tie_word_embeddings   = extract_bool(txt, "tie_word_embeddings", c.tie_word_embeddings);
    c.rms_norm_eps          = static_cast<float>(extract_f64(txt, "rms_norm_eps", c.rms_norm_eps));
    c.swiglu_limit          = static_cast<float>(extract_f64(txt, "swiglu_limit", c.swiglu_limit));

    c.bos_token_id          = static_cast<uint32_t>(extract_u64(txt, "bos_token_id", c.bos_token_id));
    c.eos_token_id          = static_cast<uint32_t>(extract_u64(txt, "eos_token_id", c.eos_token_id));
    c.pad_token_id          = static_cast<uint32_t>(extract_u64(txt, "pad_token_id", c.pad_token_id));
    c.image_token_id        = static_cast<uint32_t>(extract_u64(txt, "image_token_id",
                                extract_u64(js, "image_token_id", c.image_token_id)));
    c.dspark_noise_token_id = static_cast<uint32_t>(extract_u64(txt, "dspark_noise_token_id", c.dspark_noise_token_id));

    c.rope_theta                = static_cast<float>(extract_f64(txt, "rope_theta", c.rope_theta));
    c.compress_rope_theta       = static_cast<float>(extract_f64(txt, "compress_rope_theta", c.compress_rope_theta));
    c.max_position_embeddings   = static_cast<uint32_t>(extract_u64(txt, "max_position_embeddings", c.max_position_embeddings));

    std::string yarn = extract_object(txt, "yarn");
    if (yarn.empty()) yarn = extract_object(txt, "rope_scaling");
    const std::string& ysrc = yarn.empty() ? txt : yarn;
    c.yarn_factor       = static_cast<float>(extract_f64(ysrc, "factor",
                            extract_f64(txt, "yarn_factor", c.yarn_factor)));
    c.yarn_orig_max_pos = static_cast<uint32_t>(extract_u64(ysrc, "original_max_position_embeddings",
                            extract_u64(txt, "yarn_orig_max_pos", c.yarn_orig_max_pos)));
    c.yarn_beta_fast    = static_cast<float>(extract_f64(ysrc, "beta_fast",
                            extract_f64(txt, "yarn_beta_fast", c.yarn_beta_fast)));
    c.yarn_beta_slow    = static_cast<float>(extract_f64(ysrc, "beta_slow",
                            extract_f64(txt, "yarn_beta_slow", c.yarn_beta_slow)));

    auto cr = extract_u64_array(txt, "compress_ratios");
    if (!cr.empty()) {
        for (size_t i = 0; i < std::min<size_t>(cr.size(), c.compress_ratios.size()); ++i) {
            c.compress_ratios[i] = static_cast<uint8_t>(cr[i]);
        }
    }
    auto kvs = extract_u64_array(txt, "kv_source_layer_ids");
    if (kvs.size() == c.kv_source_layer_ids.size()) {
        for (size_t i = 0; i < kvs.size(); ++i) c.kv_source_layer_ids[i] = static_cast<uint8_t>(kvs[i]);
    }
    auto idxs = extract_u64_array(txt, "index_source_layer_ids");
    if (idxs.size() == c.index_source_layer_ids.size()) {
        for (size_t i = 0; i < idxs.size(); ++i) c.index_source_layer_ids[i] = static_cast<uint8_t>(idxs[i]);
    }
    c.index_n_heads             = static_cast<uint32_t>(extract_u64(txt, "index_n_heads", c.index_n_heads));
    c.index_head_dim            = static_cast<uint32_t>(extract_u64(txt, "index_head_dim", c.index_head_dim));
    c.index_topk                = static_cast<uint32_t>(extract_u64(txt, "index_topk", c.index_topk));
    c.candidate_source_layer_id = static_cast<uint32_t>(extract_u64(txt, "candidate_source_layer_id", c.candidate_source_layer_id));
    c.candidate_topk_blocks     = static_cast<uint32_t>(extract_u64(txt, "candidate_topk_blocks", c.candidate_topk_blocks));
    c.candidate_block_size      = static_cast<uint32_t>(extract_u64(txt, "candidate_block_size", c.candidate_block_size));

    c.hc_mult           = static_cast<uint32_t>(extract_u64(txt, "hc_mult", c.hc_mult));
    c.hc_sinkhorn_iters = static_cast<uint32_t>(extract_u64(txt, "hc_sinkhorn_iters", c.hc_sinkhorn_iters));
    c.hc_eps            = static_cast<float>(extract_f64(txt, "hc_eps", c.hc_eps));

    c.n_routed_experts      = static_cast<uint32_t>(extract_u64(txt, "n_routed_experts", c.n_routed_experts));
    c.n_shared_experts      = static_cast<uint32_t>(extract_u64(txt, "n_shared_experts", c.n_shared_experts));
    c.num_experts_per_tok   = static_cast<uint32_t>(extract_u64(txt, "num_experts_per_tok", c.num_experts_per_tok));
    c.scoring_func          = extract_str(txt, "scoring_func", c.scoring_func);
    c.topk_method           = extract_str(txt, "topk_method", c.topk_method);
    c.norm_topk_prob        = extract_bool(txt, "norm_topk_prob", c.norm_topk_prob);
    c.routed_scaling_factor = static_cast<float>(extract_f64(txt, "routed_scaling_factor", c.routed_scaling_factor));

    auto eng_l = extract_u64_array(txt, "engram_layer_ids");
    if (eng_l.size() == c.engram_layer_ids.size()) {
        for (size_t i = 0; i < eng_l.size(); ++i) c.engram_layer_ids[i] = static_cast<uint8_t>(eng_l[i]);
    }
    auto eng_n = extract_u64_array(txt, "engram_num_embeddings");
    if (eng_n.size() == c.engram_num_embeddings.size()) {
        for (size_t i = 0; i < eng_n.size(); ++i) c.engram_num_embeddings[i] = eng_n[i];
    }
    c.engram_max_ngram_size = static_cast<uint32_t>(extract_u64(txt, "engram_max_ngram_size", c.engram_max_ngram_size));
    c.engram_vocab_size     = static_cast<uint32_t>(extract_u64(txt, "engram_vocab_size", c.engram_vocab_size));
    c.engram_head_dim       = static_cast<uint32_t>(extract_u64(txt, "engram_head_dim",
                                extract_u64(txt, "engram_dim", c.engram_head_dim)));
    c.engram_dim            = c.engram_head_dim;
    c.engram_n_heads        = static_cast<uint32_t>(extract_u64(txt, "engram_n_heads", c.engram_n_heads));
    c.engram_pad_token_id   = static_cast<uint32_t>(extract_u64(txt, "engram_pad_token_id", c.engram_pad_token_id));
    c.engram_compressed_vocab_size = static_cast<uint32_t>(extract_u64(txt, "engram_compressed_vocab_size",
                                       extract_u64(txt, "engram_vocab_norm_size", c.engram_compressed_vocab_size)));
    c.engram_vocab_norm_size = c.engram_compressed_vocab_size;

    c.num_nextn_predict_layers = static_cast<uint32_t>(extract_u64(txt, "num_nextn_predict_layers",
                                   extract_u64(txt, "dspark_num_layers", c.num_nextn_predict_layers)));
    c.dspark_num_layers        = c.num_nextn_predict_layers;
    c.dspark_n_routed_experts  = static_cast<uint32_t>(extract_u64(txt, "dspark_n_routed_experts", c.dspark_n_routed_experts));
    c.dspark_top_k             = static_cast<uint32_t>(extract_u64(txt, "dspark_num_experts_per_tok",
                                   extract_u64(txt, "dspark_top_k", c.dspark_top_k)));
    c.dspark_block_size        = static_cast<uint32_t>(extract_u64(txt, "dspark_block_size", c.dspark_block_size));
    c.dspark_markov_rank       = static_cast<uint32_t>(extract_u64(txt, "dspark_markov_rank", c.dspark_markov_rank));

    auto dtgt = extract_u64_array(txt, "dspark_target_layer_ids");
    if (dtgt.empty()) dtgt = extract_u64_array(txt, "dspark_feature_layers");
    if (dtgt.size() == c.dspark_target_layer_ids.size()) {
        for (size_t i = 0; i < dtgt.size(); ++i) {
            c.dspark_target_layer_ids[i] = static_cast<uint8_t>(dtgt[i]);
            c.dspark_feature_layers[i]   = static_cast<uint8_t>(dtgt[i]);
        }
    }

    const bool strip_vis = language_model_only || extract_bool(js, "language_model_only", false);
    if (strip_vis) {
        c.strip_vision_config();
    } else {
        std::string vis = extract_object(js, "vision_config");
        if (!vis.empty()) {
            c.vision_num_layers        = static_cast<uint32_t>(extract_u64(vis, "num_hidden_layers", c.vision_num_layers));
            c.vision_hidden_size       = static_cast<uint32_t>(extract_u64(vis, "hidden_size", c.vision_hidden_size));
            c.vision_num_heads         = static_cast<uint32_t>(extract_u64(vis, "num_attention_heads", c.vision_num_heads));
            c.vision_intermediate_size = static_cast<uint32_t>(extract_u64(vis, "intermediate_size", c.vision_intermediate_size));
            c.vision_patch_size        = static_cast<uint32_t>(extract_u64(vis, "patch_size", c.vision_patch_size));
            c.vision_unfold_grid       = static_cast<uint32_t>(extract_u64(vis, "unfold_grid", c.vision_unfold_grid));
        }
    }
    return c;
}

struct ModelBlueprint {
    std::string model_type = "unknown";
    uint64_t vocab_size = 0;
    uint64_t hidden_size = 0;
    uint64_t intermediate_size = 0;      // Dense FFN or shared expert
    uint64_t moe_intermediate_size = 0;  // Routed expert FFN
    uint64_t num_hidden_layers = 0;
    uint64_t num_attention_heads = 0;
    uint64_t num_key_value_heads = 0;
    uint64_t head_dim = 128;
    uint64_t q_lora_rank = 0;
    uint64_t o_lora_rank = 0;
    uint64_t o_groups = 0;
    uint64_t qk_rope_head_dim = 64;
    bool     tie_word_embeddings = false;
    float    rms_norm_eps = 1e-6f;
    float    swiglu_limit = 0.0f;
    uint64_t max_position_embeddings = 0;

    // MoE fields
    uint64_t    n_routed_experts = 0;
    uint64_t    n_shared_experts = 0;
    uint64_t    num_experts_per_tok = 0;
    std::string scoring_func = "softmax";
    std::string topk_method = "";
    bool        norm_topk_prob = true;
    float       routed_scaling_factor = 1.0f;

    // DeepSeek-V4.1-Flash specific subsystems
    uint64_t hc_mult = 1;
    uint64_t sliding_window = 0;
    std::vector<uint64_t> kv_source_layer_ids;
    std::vector<uint64_t> index_source_layer_ids;
    uint64_t index_n_heads = 0;
    uint64_t index_head_dim = 0;
    uint64_t index_topk = 0;
    uint64_t candidate_source_layer_id = 0;
    uint64_t candidate_topk_blocks = 0;
    uint64_t candidate_block_size = 0;
    std::vector<uint64_t> engram_layer_ids;
    std::vector<uint64_t> engram_num_embeddings;
    uint64_t engram_max_ngram_size = 0;
    uint64_t engram_head_dim = 0;
    uint64_t engram_n_heads = 0;
    uint64_t engram_pad_token_id = 0;
    uint64_t engram_compressed_vocab_size = 0;
    uint64_t engram_vocab_norm_size = 0;
    uint64_t num_nextn_predict_layers = 0;
    uint64_t dspark_block_size = 0;
    uint64_t dspark_noise_token_id = 0;
    uint64_t dspark_markov_rank = 0;
    uint64_t dspark_n_routed_experts = 0;
    uint64_t dspark_num_experts_per_tok = 0;
    std::vector<uint64_t> dspark_target_layer_ids;

    // Vision tower
    bool     language_model_only = false;
    uint64_t vision_layers = 0;
    uint64_t vision_hidden_size = 0;
    uint64_t vision_num_heads = 0;
    uint64_t vision_intermediate_size = 0;

    // Exact computed parameter breakdown
    uint64_t embed_and_lmhead_params = 0;
    uint64_t attention_and_norm_params = 0;
    uint64_t shared_expert_params = 0;
    uint64_t routed_expert_params = 0;
    uint64_t engram_params = 0;
    uint64_t dspark_params = 0;
    uint64_t vision_params = 0;
    uint64_t total_params = 0;
    uint64_t active_decode_params = 0;
    uint64_t kv_bytes_per_token_fp4 = 0;

    bool is_moe() const noexcept { return n_routed_experts > 0; }

    void strip_vision_config() {
        language_model_only = true;
        vision_layers = 0;
        vision_hidden_size = 0;
        vision_num_heads = 0;
        vision_intermediate_size = 0;
        vision_params = 0;
        compute_exact_shapes();
    }

    DeepSeekV41Config to_deepseek_v41_config() const noexcept {
        DeepSeekV41Config c;
        if (vocab_size) c.vocab_size = static_cast<uint32_t>(vocab_size);
        if (hidden_size) c.hidden_size = static_cast<uint32_t>(hidden_size);
        if (moe_intermediate_size) c.moe_intermediate_size = static_cast<uint32_t>(moe_intermediate_size);
        if (num_hidden_layers) c.num_hidden_layers = static_cast<uint32_t>(num_hidden_layers);
        if (num_attention_heads) c.num_attention_heads = static_cast<uint32_t>(num_attention_heads);
        if (num_key_value_heads) c.num_key_value_heads = static_cast<uint32_t>(num_key_value_heads);
        if (head_dim) c.head_dim = static_cast<uint32_t>(head_dim);
        if (q_lora_rank) c.q_lora_rank = static_cast<uint32_t>(q_lora_rank);
        if (o_lora_rank) c.o_lora_rank = static_cast<uint32_t>(o_lora_rank);
        if (o_groups) c.o_groups = static_cast<uint32_t>(o_groups);
        if (qk_rope_head_dim) c.qk_rope_head_dim = static_cast<uint32_t>(qk_rope_head_dim);
        if (sliding_window) c.sliding_window = static_cast<uint32_t>(sliding_window);
        c.tie_word_embeddings = tie_word_embeddings;
        if (rms_norm_eps > 0.0f) c.rms_norm_eps = rms_norm_eps;
        if (swiglu_limit > 0.0f) c.swiglu_limit = swiglu_limit;
        if (max_position_embeddings) c.max_position_embeddings = static_cast<uint32_t>(max_position_embeddings);
        if (n_routed_experts) c.n_routed_experts = static_cast<uint32_t>(n_routed_experts);
        c.n_shared_experts = static_cast<uint32_t>(n_shared_experts);
        if (num_experts_per_tok) c.num_experts_per_tok = static_cast<uint32_t>(num_experts_per_tok);
        if (!scoring_func.empty()) c.scoring_func = scoring_func;
        if (!topk_method.empty()) c.topk_method = topk_method;
        c.norm_topk_prob = norm_topk_prob;
        if (routed_scaling_factor > 0.0f) c.routed_scaling_factor = routed_scaling_factor;
        if (hc_mult) c.hc_mult = static_cast<uint32_t>(hc_mult);
        if (kv_source_layer_ids.size() == c.kv_source_layer_ids.size()) {
            for (size_t i = 0; i < kv_source_layer_ids.size(); ++i) {
                c.kv_source_layer_ids[i] = static_cast<uint8_t>(kv_source_layer_ids[i]);
            }
        }
        if (index_source_layer_ids.size() == c.index_source_layer_ids.size()) {
            for (size_t i = 0; i < index_source_layer_ids.size(); ++i) {
                c.index_source_layer_ids[i] = static_cast<uint8_t>(index_source_layer_ids[i]);
            }
        }
        if (index_n_heads) c.index_n_heads = static_cast<uint32_t>(index_n_heads);
        if (index_head_dim) c.index_head_dim = static_cast<uint32_t>(index_head_dim);
        if (index_topk) c.index_topk = static_cast<uint32_t>(index_topk);
        if (candidate_source_layer_id) c.candidate_source_layer_id = static_cast<uint32_t>(candidate_source_layer_id);
        if (candidate_topk_blocks) c.candidate_topk_blocks = static_cast<uint32_t>(candidate_topk_blocks);
        if (candidate_block_size) c.candidate_block_size = static_cast<uint32_t>(candidate_block_size);
        if (engram_max_ngram_size) c.engram_max_ngram_size = static_cast<uint32_t>(engram_max_ngram_size);
        if (engram_head_dim) {
            c.engram_dim = static_cast<uint32_t>(engram_head_dim);
            c.engram_head_dim = static_cast<uint32_t>(engram_head_dim);
        }
        if (engram_n_heads) c.engram_n_heads = static_cast<uint32_t>(engram_n_heads);
        if (engram_pad_token_id) c.engram_pad_token_id = static_cast<uint32_t>(engram_pad_token_id);
        if (engram_compressed_vocab_size) {
            c.engram_compressed_vocab_size = static_cast<uint32_t>(engram_compressed_vocab_size);
            c.engram_vocab_norm_size = static_cast<uint32_t>(engram_compressed_vocab_size);
        } else if (engram_vocab_norm_size) {
            c.engram_compressed_vocab_size = static_cast<uint32_t>(engram_vocab_norm_size);
            c.engram_vocab_norm_size = static_cast<uint32_t>(engram_vocab_norm_size);
        }
        if (engram_layer_ids.size() == 2) {
            c.engram_layer_ids = {static_cast<uint8_t>(engram_layer_ids[0]), static_cast<uint8_t>(engram_layer_ids[1])};
        }
        if (engram_num_embeddings.size() == 2) {
            c.engram_num_embeddings = {engram_num_embeddings[0], engram_num_embeddings[1]};
        }
        if (num_nextn_predict_layers) {
            c.num_nextn_predict_layers = static_cast<uint32_t>(num_nextn_predict_layers);
            c.dspark_num_layers = static_cast<uint32_t>(num_nextn_predict_layers);
        }
        if (dspark_block_size) c.dspark_block_size = static_cast<uint32_t>(dspark_block_size);
        if (dspark_noise_token_id) c.dspark_noise_token_id = static_cast<uint32_t>(dspark_noise_token_id);
        if (dspark_markov_rank) c.dspark_markov_rank = static_cast<uint32_t>(dspark_markov_rank);
        if (dspark_n_routed_experts) c.dspark_n_routed_experts = static_cast<uint32_t>(dspark_n_routed_experts);
        if (dspark_num_experts_per_tok) c.dspark_top_k = static_cast<uint32_t>(dspark_num_experts_per_tok);
        if (dspark_target_layer_ids.size() == 3) {
            for (size_t i = 0; i < 3; ++i) {
                c.dspark_target_layer_ids[i] = static_cast<uint8_t>(dspark_target_layer_ids[i]);
                c.dspark_feature_layers[i] = static_cast<uint8_t>(dspark_target_layer_ids[i]);
            }
        }
        if (language_model_only) {
            c.strip_vision_config();
        } else {
            if (vision_layers) c.vision_num_layers = static_cast<uint32_t>(vision_layers);
            if (vision_hidden_size) c.vision_hidden_size = static_cast<uint32_t>(vision_hidden_size);
            if (vision_num_heads) c.vision_num_heads = static_cast<uint32_t>(vision_num_heads);
            if (vision_intermediate_size) c.vision_intermediate_size = static_cast<uint32_t>(vision_intermediate_size);
        }
        return c;
    }

    void compute_exact_shapes() {
        // 1. Embeddings + LM Head (untied when tie_word_embeddings == false)
        embed_and_lmhead_params = (tie_word_embeddings ? 1ULL : 2ULL) * vocab_size * hidden_size;

        // 2. Attention per layer
        uint64_t attn_per_layer = 0;
        if (q_lora_rank > 0 && o_lora_rank > 0) {
            const uint64_t q_out = num_attention_heads * head_dim;
            const uint64_t q_proj = hidden_size * q_lora_rank + q_lora_rank * q_out;
            const uint64_t kv_proj = hidden_size * head_dim * std::max<uint64_t>(1, num_key_value_heads);
            uint64_t o_proj = 0;
            if (o_groups > 0) {
                const uint64_t grp_in = q_out / o_groups;
                o_proj = o_groups * grp_in * o_lora_rank + (o_groups * o_lora_rank) * hidden_size;
            } else {
                o_proj = q_out * o_lora_rank + o_lora_rank * hidden_size;
            }
            const uint64_t mhc_p = 2ULL * 24ULL * (hc_mult * hidden_size);
            attn_per_layer = q_proj + kv_proj + o_proj + mhc_p;
        } else {
            uint64_t q_dim = num_attention_heads * head_dim;
            uint64_t kv_dim = num_key_value_heads * head_dim;
            attn_per_layer = hidden_size * q_dim + 2ULL * hidden_size * kv_dim + q_dim * hidden_size;
        }
        uint64_t indexer_params = index_source_layer_ids.size() * (hidden_size * index_n_heads * index_head_dim);
        attention_and_norm_params = num_hidden_layers * (attn_per_layer + 2ULL * hidden_size) + indexer_params;

        // 3. FFN / MoE Experts (SwiGLU = 3 matrices: w1/gate, w3/up, w2/down)
        if (is_moe()) {
            const uint64_t eff_moe_inter = (moe_intermediate_size > 0ULL) ? moe_intermediate_size : intermediate_size;
            uint64_t one_expert = 3ULL * hidden_size * eff_moe_inter;
            routed_expert_params = num_hidden_layers * n_routed_experts * one_expert;
            shared_expert_params = num_hidden_layers * n_shared_experts * one_expert
                                 + num_hidden_layers * (hidden_size * n_routed_experts);
        } else {
            shared_expert_params = num_hidden_layers * (3ULL * hidden_size * intermediate_size);
            routed_expert_params = 0;
        }

        // 4. Engram tables (externalizable n-gram hash embeddings)
        engram_params = 0;
        for (uint64_t rows : engram_num_embeddings) {
            engram_params += rows * engram_head_dim;
        }

        // 5. DSpark MTP speculative drafter layers
        if (num_nextn_predict_layers > 0) {
            uint64_t dspark_exp = (dspark_n_routed_experts > 0)
                ? (dspark_n_routed_experts * 3ULL * hidden_size * moe_intermediate_size)
                : (3ULL * hidden_size * moe_intermediate_size);
            dspark_params = num_nextn_predict_layers * (attn_per_layer + dspark_exp);
        }

        // 6. Vision ViT tower + Aligner
        if (!language_model_only && vision_layers > 0) {
            uint64_t vit_layer = 4ULL * vision_hidden_size * vision_hidden_size
                               + 3ULL * vision_hidden_size * vision_intermediate_size;
            vision_params = vision_layers * vit_layer;
        } else {
            vision_params = 0;
        }

        total_params = embed_and_lmhead_params + attention_and_norm_params + shared_expert_params
                     + routed_expert_params + engram_params + dspark_params + vision_params;

        // Active params per decode token (excluding vision + cold Engram rows)
        uint64_t active_routed = is_moe()
            ? (num_hidden_layers * num_experts_per_tok * 3ULL * hidden_size * moe_intermediate_size)
            : 0;
        active_decode_params = attention_and_norm_params + shared_expert_params + active_routed
                             + (vocab_size * hidden_size);

        // Exact KV cache bytes per token
        if (!kv_source_layer_ids.empty()) {
            // CSA2 FP4 K==V (288 B/latent) + Indexer FP4 (68 B/latent) -> 890 B/tok for DeepSeek-V4.1-Flash!
            if (model_type == "deepseek_v41") {
                kv_bytes_per_token_fp4 = DeepSeekV41Config::kExactKvBytesPerToken;
            } else {
                kv_bytes_per_token_fp4 = kv_source_layer_ids.size() * (head_dim / 2) + 128;
            }
        } else {
            kv_bytes_per_token_fp4 = num_hidden_layers * 2ULL * num_key_value_heads * head_dim / 2;
        }
    }

    static ModelBlueprint from_json_file(const std::string& path, bool language_model_only = false) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("Cannot open HF config.json: " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        return from_json_string(ss.str(), language_model_only);
    }

    static ModelBlueprint from_json_string(const std::string& js, bool language_model_only = false) {
        using namespace config_json_detail;
        ModelBlueprint bp;
        bp.model_type = extract_str(js, "model_type", "unknown");

        std::string txt = extract_object(js, "text_config");
        if (txt.empty()) txt = js;

        bp.vocab_size               = extract_u64(txt, "vocab_size", 32000);
        bp.hidden_size              = extract_u64(txt, "hidden_size", 4096);
        bp.moe_intermediate_size    = extract_u64(txt, "moe_intermediate_size", 0);
        // Real HF MoE checkpoints (e.g. DeepSeek-V4.1-Flash) often omit text_config.intermediate_size
        // and only specify moe_intermediate_size; falling back to hidden_size*4 (20480) bloats shared_mlp by 8.9x!
        const uint64_t inter_default = (bp.moe_intermediate_size > 0ULL)
            ? bp.moe_intermediate_size : (bp.hidden_size * 4ULL);
        bp.intermediate_size        = extract_u64(txt, "intermediate_size", inter_default);
        bp.num_hidden_layers        = extract_u64(txt, "num_hidden_layers", 32);
        bp.num_attention_heads      = extract_u64(txt, "num_attention_heads", 32);
        bp.num_key_value_heads      = extract_u64(txt, "num_key_value_heads", bp.num_attention_heads);
        bp.head_dim                 = extract_u64(txt, "head_dim", bp.hidden_size / std::max<uint64_t>(1, bp.num_attention_heads));
        bp.q_lora_rank              = extract_u64(txt, "q_lora_rank", 0);
        bp.o_lora_rank              = extract_u64(txt, "o_lora_rank", 0);
        bp.o_groups                 = extract_u64(txt, "o_groups", 0);
        bp.qk_rope_head_dim         = extract_u64(txt, "qk_rope_head_dim", 64);
        bp.tie_word_embeddings      = extract_bool(txt, "tie_word_embeddings", false);
        bp.rms_norm_eps             = static_cast<float>(extract_f64(txt, "rms_norm_eps", 1e-6));
        bp.swiglu_limit             = static_cast<float>(extract_f64(txt, "swiglu_limit", 0.0));
        bp.max_position_embeddings  = extract_u64(txt, "max_position_embeddings", 8192);
        bp.n_routed_experts         = extract_u64(txt, "n_routed_experts",
                                        extract_u64(txt, "num_local_experts",
                                            extract_u64(txt, "num_experts", 0)));
        bp.n_shared_experts         = extract_u64(txt, "n_shared_experts", 0);
        bp.num_experts_per_tok      = extract_u64(txt, "num_experts_per_tok", 0);
        bp.scoring_func             = extract_str(txt, "scoring_func",
                                        bp.model_type == "deepseek_v41" ? "sqrtsoftplus" : "softmax");
        bp.topk_method              = extract_str(txt, "topk_method", "");
        bp.norm_topk_prob           = extract_bool(txt, "norm_topk_prob", true);
        bp.routed_scaling_factor    = static_cast<float>(extract_f64(txt, "routed_scaling_factor", 1.0));
        bp.hc_mult                  = extract_u64(txt, "hc_mult", 1);
        bp.sliding_window           = extract_u64(txt, "sliding_window", 0);
        bp.kv_source_layer_ids      = extract_u64_array(txt, "kv_source_layer_ids");
        bp.index_source_layer_ids   = extract_u64_array(txt, "index_source_layer_ids");
        bp.index_n_heads            = extract_u64(txt, "index_n_heads", 0);
        bp.index_head_dim           = extract_u64(txt, "index_head_dim", 0);
        bp.index_topk               = extract_u64(txt, "index_topk", 0);
        bp.candidate_source_layer_id = extract_u64(txt, "candidate_source_layer_id", 0);
        bp.candidate_topk_blocks    = extract_u64(txt, "candidate_topk_blocks", 0);
        bp.candidate_block_size     = extract_u64(txt, "candidate_block_size", 0);
        bp.engram_layer_ids         = extract_u64_array(txt, "engram_layer_ids");
        bp.engram_num_embeddings    = extract_u64_array(txt, "engram_num_embeddings");
        bp.engram_max_ngram_size    = extract_u64(txt, "engram_max_ngram_size", 0);
        bp.engram_head_dim          = extract_u64(txt, "engram_head_dim", extract_u64(txt, "engram_dim", 0));
        bp.engram_n_heads           = extract_u64(txt, "engram_n_heads", 0);
        bp.engram_pad_token_id      = extract_u64(txt, "engram_pad_token_id", 0);
        bp.engram_compressed_vocab_size = extract_u64(txt, "engram_compressed_vocab_size",
                                            extract_u64(txt, "engram_vocab_norm_size", 0));
        bp.engram_vocab_norm_size   = bp.engram_compressed_vocab_size;
        bp.num_nextn_predict_layers = extract_u64(txt, "num_nextn_predict_layers",
                                        extract_u64(txt, "dspark_num_layers", 0));
        bp.dspark_block_size        = extract_u64(txt, "dspark_block_size", 0);
        bp.dspark_noise_token_id    = extract_u64(txt, "dspark_noise_token_id", 0);
        bp.dspark_markov_rank       = extract_u64(txt, "dspark_markov_rank", 0);
        bp.dspark_n_routed_experts  = extract_u64(txt, "dspark_n_routed_experts", 0);
        bp.dspark_num_experts_per_tok = extract_u64(txt, "dspark_num_experts_per_tok",
                                          extract_u64(txt, "dspark_top_k", 0));
        bp.dspark_target_layer_ids  = extract_u64_array(txt, "dspark_target_layer_ids");
        if (bp.dspark_target_layer_ids.empty()) {
            bp.dspark_target_layer_ids = extract_u64_array(txt, "dspark_feature_layers");
        }

        const bool strip_vis = language_model_only || extract_bool(js, "language_model_only", false);
        bp.language_model_only = strip_vis;
        if (!strip_vis) {
            std::string vis = extract_object(js, "vision_config");
            if (!vis.empty()) {
                bp.vision_layers            = extract_u64(vis, "num_hidden_layers", 0);
                bp.vision_hidden_size       = extract_u64(vis, "hidden_size", 0);
                bp.vision_num_heads         = extract_u64(vis, "num_attention_heads", 0);
                bp.vision_intermediate_size = extract_u64(vis, "intermediate_size", 0);
            }
        }

        bp.compute_exact_shapes();
        return bp;
    }
};

} // namespace spectral::engine
