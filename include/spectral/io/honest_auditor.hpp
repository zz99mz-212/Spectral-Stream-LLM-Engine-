#pragma once
// Spectral-Stream-CPP v12.0 — 5-Metric Honest Auditor
// Strictly audits .sstr archives by deserializing from mmap'd disk bytes in SstrContainerReader
// (zero encoder shortcuts, zero REAP expert deletion counted as compression):
//   1. Exact wire ratio_vs_fp16 & ratio_vs_native (reported_bytes == wire_bytes)
//   2. Isotropic W_cos & SNR_W (dB) via Q32.32 KulischI128
//   3. Strictly out-of-sample OOS_cos & OOS_SNR (dB) on held-out X_test
//   4. Output-space OOS_KL divergence (nats) on X_test
//   5. KS-3 dominance delta vs exact byte-matched FP16-SVD & Uniform Quant / Sparse Prune,
//      plus KS-1 Gaussian control oracle & Tesseract FiveMetricAuditResult / KsGateReceipt emission.
//   6. Phase 2.2 Zero-Full-Dequant Row-Striped Streaming Audit Path for large matrices
//      (M * N > 16,777,216, e.g., embed_tokens & lm_head): peak RAM < 200 MiB, direct AVX2 GEMV.

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <limits>
#include <numeric>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "../aligned_arena.hpp"
#include "../honest_metrics.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/canonical_tables.hpp"
#include "../kernels/ccx_threadpool.hpp"
#include "../manifest.hpp"
#include "../math/spectral_linalg.hpp"
#include "../ops/spectral_linear_op.hpp"
#include "../ops/zvocab_op.hpp"
#include "../tesseract/canonical_hash.hpp"
#include "../tesseract/receipts_and_authority.hpp"
#include "sstr_container.hpp"

namespace spectral::io {

using WireDecodeFn = std::function<bool(const SstrTocEntryV2&, std::span<const uint8_t>, std::vector<float>&)>;
using RefWeightProviderFn = std::function<bool(const std::string&, const SstrTocEntryV2&, std::vector<float>&)>;
using RowSliceFn = std::function<bool(const std::string& tensor_name, size_t row_lo, size_t row_hi, float* dst)>;
using OosActProviderFn = std::function<bool(const std::string&, const SstrTocEntryV2&, std::vector<float>&, size_t&)>;

inline constexpr size_t kStreamingAuditElemThreshold = 16777216ULL; // 16M elems (64 MiB FP32)
inline constexpr size_t kStreamingAuditChunkRows     = 4096u;       // ~80 MiB strip for N=5120

struct AuditConfig {
    bool         compute_ks3_baselines    = true;
    const float* opt_x_test               = nullptr; // Optional real held-out activations [opt_t_test x cols] (disjoint from calibration)
    uint32_t     opt_t_test               = 0;       // Number of held-out activation vectors in opt_x_test
    uint32_t     opt_x_cols               = 0;       // Optional cols filter (0 => match any tensor cols; >0 => match e.cols == opt_x_cols)
    const float* opt_expert_freq          = nullptr; // Optional per-expert Zipf routing frequency weights f_e [opt_num_experts]
    uint32_t     opt_num_experts          = 0;       // Number of experts in opt_expert_freq
    RowSliceFn   opt_row_slice_provider{};           // Optional streaming [row_lo, row_hi) W_ref provider for large matrices
    size_t       streaming_elem_threshold = kStreamingAuditElemThreshold; // M * N > threshold triggers row-striped streaming audit
    size_t       streaming_chunk_rows     = kStreamingAuditChunkRows;     // Default strip height (4096 rows)
    bool         compute_canonical_hashes = true;    // Incremental streaming SHA-256 for source_digest / output_digest
};

struct LmHeadAuditSummary {
    bool        present     = false;
    std::string tensor_name;
    double      ratio_fp16  = 0.0;
    double      w_cos       = 0.0;
    double      snr_w_db    = 0.0;
    double      oos_cos     = 0.0;
    double      oos_snr_db  = 0.0;
    double      oos_kl      = 0.0;
};

struct AuditTensorOutput {
    FiveMetricAuditResult        metrics;
    tesseract::TensorLossReceipt loss_receipt;
    std::string                  quant_baseline_mode;
    uint32_t                     svd_rank_used = 0;
    bool                         integrity_ok  = false;
    bool                         decode_ok     = false;
    bool                         reap_flagged  = false;
    double                       rel_mse_w     = -1.0; // exact ||W - W_hat||_F^2 / ||W||_F^2 (<0 => derive from snr_w_db)
    double                       rel_mse_oos   = -1.0; // exact ||Y - Y_hat||_F^2 / ||Y||_F^2 (<0 => derive from oos_snr_db)
    bool                         used_real_oos = false;
};

struct RoleAuditBucket {
    size_t   count          = 0;
    uint64_t raw_fp16_bytes = 0;
    uint64_t wire_bytes     = 0;
    double   sum_weight     = 0.0; // == count when unweighted, or sum(f_e) when Zipf-weighted
    bool     zipf_weighted  = false;
    double   sum_w_cos      = 0.0;
    double   sum_rel_mse_w  = 0.0; // power-domain!
    double   sum_oos_cos    = 0.0;
    double   sum_rel_mse_y  = 0.0; // power-domain!
    double   sum_oos_kl     = 0.0;

    static double snr_db_to_rel_mse(double snr_db) noexcept {
        if (!std::isfinite(snr_db) || snr_db >= 99.0) return 0.0;
        const double clamped = std::max(snr_db, -100.0);
        return std::pow(10.0, -clamped / 10.0);
    }

    static double rel_mse_to_snr_db(double mean_rel_mse) noexcept {
        if (!std::isfinite(mean_rel_mse) || mean_rel_mse <= 1e-30) return 99.9;
        const double snr = -10.0 * std::log10(mean_rel_mse);
        return std::min(snr, 99.9) + 0.0;
    }

    void add(double w_cos, double snr_w_db, double oos_cos, double oos_snr_db, double oos_kl,
             uint64_t fp16_b, uint64_t wire_b, double weight = 1.0) noexcept {
        add_exact(w_cos, snr_db_to_rel_mse(snr_w_db),
                  oos_cos, snr_db_to_rel_mse(oos_snr_db),
                  oos_kl, fp16_b, wire_b, weight);
    }

    void add_exact(double w_cos, double rel_mse_w, double oos_cos, double rel_mse_y, double oos_kl,
                   uint64_t fp16_b, uint64_t wire_b, double weight = 1.0) noexcept {
        const double w = (std::isfinite(weight) && weight >= 0.0) ? weight : 1.0;
        ++count;
        sum_weight     += w;
        raw_fp16_bytes += fp16_b;
        wire_bytes     += wire_b;
        sum_w_cos      += w * w_cos;
        sum_rel_mse_w  += w * std::max(0.0, rel_mse_w);
        sum_oos_cos    += w * oos_cos;
        sum_rel_mse_y  += w * std::max(0.0, rel_mse_y);
        sum_oos_kl     += w * oos_kl;
    }

    void add_weighted(double w_cos, double rel_mse_w, double oos_cos, double rel_mse_y, double oos_kl,
                      uint64_t fp16_b, uint64_t wire_b, double routing_freq) noexcept {
        zipf_weighted = true;
        add_exact(w_cos, rel_mse_w, oos_cos, rel_mse_y, oos_kl, fp16_b, wire_b, routing_freq);
    }

    double denom() const noexcept {
        return (sum_weight > 0.0) ? sum_weight : static_cast<double>(count);
    }
    double mean_w_cos() const noexcept {
        const double d = denom();
        return (d > 0.0) ? (sum_w_cos / d) : 0.0;
    }
    double power_snr_w_db() const noexcept {
        const double d = denom();
        return (d > 0.0) ? rel_mse_to_snr_db(sum_rel_mse_w / d) : 0.0;
    }
    double mean_oos_cos() const noexcept {
        const double d = denom();
        return (d > 0.0) ? (sum_oos_cos / d) : 0.0;
    }
    double power_oos_snr_db() const noexcept {
        const double d = denom();
        return (d > 0.0) ? rel_mse_to_snr_db(sum_rel_mse_y / d) : 0.0;
    }
    double mean_oos_kl() const noexcept {
        const double d = denom();
        return (d > 0.0) ? (sum_oos_kl / d) : 0.0;
    }
    double mean_rel_mse_w() const noexcept {
        const double d = denom();
        return (d > 0.0) ? (sum_rel_mse_w / d) : 0.0;
    }
    double mean_rel_mse_y() const noexcept {
        const double d = denom();
        return (d > 0.0) ? (sum_rel_mse_y / d) : 0.0;
    }
    double ratio_fp16() const noexcept {
        return (wire_bytes > 0ULL)
            ? (static_cast<double>(raw_fp16_bytes) / static_cast<double>(wire_bytes))
            : 0.0;
    }
};

using RoleAudit = RoleAuditBucket;

struct ArchiveAuditReport {
    bool                           integrity_ok               = false;
    bool                           zero_pruning_verified      = true;
    tesseract::QuarantineReceipt   quarantine;
    tesseract::KsGateReceipt       ks_receipt;
    uint64_t                       total_archive_bytes        = 0;
    uint64_t                       total_payload_wire_bytes   = 0;
    uint64_t                       total_audited_fp16_bytes   = 0;
    uint64_t                       total_audited_native_bytes = 0;
    uint64_t                       reap_skipped_raw_bytes     = 0;
    size_t                         tensors_audited            = 0;
    size_t                         compressed_tensors_audited = 0;
    size_t                         reap_entries_detected      = 0;
    size_t                         decode_failures            = 0;
    double                         archive_ratio_fp16         = 0.0;
    double                         payload_ratio_fp16         = 0.0;
    double                         archive_ratio_native       = 0.0;
    double                         mean_w_cos                 = 0.0;
    double                         mean_snr_w_db              = 0.0;
    double                         mean_oos_cos               = 0.0;
    double                         mean_oos_snr_db            = 0.0;
    double                         mean_oos_kl                = 0.0;
    double                         min_ks3_vs_svd_db          = 0.0;
    double                         min_ks3_vs_quant_db        = 0.0;
    bool                           used_real_oos_activations  = false;
    bool                           routed_moe_zipf_weighted   = false;
    RoleAuditBucket                bucket_dense_attn;
    RoleAuditBucket                bucket_shared_mlp;
    RoleAuditBucket                bucket_routed_moe;
    RoleAuditBucket                bucket_exact_norms;
    LmHeadAuditSummary             top_lm_head;
    std::vector<AuditTensorOutput> per_tensor;

    static bool is_lm_head_tensor(const std::string& tname) noexcept {
        std::string lower;
        lower.reserve(tname.size());
        for (char c : tname) {
            lower.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
        }
        if (lower.find("markov_head") != std::string::npos ||
            lower.find("confidence_head") != std::string::npos ||
            lower.find("mtp.") != std::string::npos ||
            lower.find("vision.") != std::string::npos ||
            lower.find("engram") != std::string::npos) {
            return false;
        }
        return lower.find("lm_head") != std::string::npos ||
               lower == "head.weight" ||
               lower == "model.head.weight" ||
               lower == "text_model.head.weight" ||
               lower == "language_model.head.weight" ||
               lower == "output.weight" ||
               lower == "model.output.weight";
    }

    static bool is_embed_tensor(const std::string& tname) noexcept {
        std::string lower;
        lower.reserve(tname.size());
        for (char c : tname) {
            lower.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
        }
        if (lower.find("engram") != std::string::npos ||
            lower.find("vision.") != std::string::npos ||
            lower.find("mtp.") != std::string::npos) {
            return false;
        }
        auto ends_with = [&](std::string_view s) noexcept {
            return lower.size() >= s.size() &&
                   lower.compare(lower.size() - s.size(), s.size(), s) == 0;
        };
        return lower.find("embed_tokens") != std::string::npos ||
               lower.find("tok_embeddings") != std::string::npos ||
               lower.find("word_embeddings") != std::string::npos ||
               lower.find("wte.") != std::string::npos ||
               lower == "embed.weight" ||
               ends_with(".embed.weight");
    }

    static bool extract_expert_index(const std::string& tname, uint32_t& expert_idx_out) noexcept {
        const TensorTopologyTag tag = parse_tensor_topology(tname);
        if (tag.expert_idx != 0xFFFFu) {
            expert_idx_out = tag.expert_idx;
            return true;
        }
        static constexpr const char* kPrefixes[] = {"experts.", "expert.", "expert_", "_exps.", "_exp_"};
        for (const char* pfx : kPrefixes) {
            const size_t p = tname.find(pfx);
            if (p == std::string::npos) continue;
            size_t i = p + std::strlen(pfx);
            if (i >= tname.size() || !std::isdigit(static_cast<unsigned char>(tname[i]))) continue;
            uint32_t v = 0;
            while (i < tname.size() && std::isdigit(static_cast<unsigned char>(tname[i]))) {
                v = v * 10u + static_cast<uint32_t>(tname[i++] - '0');
            }
            expert_idx_out = v;
            return true;
        }
        return false;
    }

    static std::string classify_role_bucket(const std::string& tname, CompressionFormat fmt) {
        if (fmt == CompressionFormat::RAW_FP32 || fmt == CompressionFormat::FP16_RAW) {
            return "exact_norms";
        }
        const TensorTopologyTag tag = parse_tensor_topology(tname);
        if (tag.is_bias || tag.role == ProjRole::Norm || tag.role == ProjRole::RouterGate ||
            tag.role == ProjRole::Mhc || tag.role == ProjRole::MarkovOrConf) {
            return "exact_norms";
        }
        if (fmt == CompressionFormat::QAWM_MOE_V12 ||
            fmt == CompressionFormat::BUTTERFLY_V10_EXPERT ||
            fmt == CompressionFormat::BUTTERFLY_V10_SUBSTRATE ||
            fmt == CompressionFormat::UNIFIED_GKP_V11_EXPERT ||
            fmt == CompressionFormat::UNIFIED_GKP_V11_SUBSTRATE ||
            fmt == CompressionFormat::BITSMOE_V12) {
            return "routed_moe";
        }

        std::string lower;
        lower.reserve(tname.size());
        for (char c : tname) {
            lower.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
        }
        auto has = [&](const char* sub) noexcept -> bool {
            return lower.find(sub) != std::string::npos;
        };

        if (has("shared_expert")) {
            return "shared_mlp";
        }
        if (has("experts.") || has(".experts") || has("_exps.") || has("_exps")) {
            return "routed_moe";
        }
        if (has("attn") || has("q_proj") || has("k_proj") || has("v_proj") || has("o_proj") ||
            has("wq_") || has("wkv_") || has("wo_") || has("indexer") ||
            has("embed") || has("lm_head")) {
            return "dense_attn";
        }
        if (has("mlp.") || has("ffn_")) {
            return "shared_mlp";
        }
        return "dense_attn";
    }

    void record_bucket_sample(
        const std::string& tname,
        CompressionFormat fmt,
        const AuditTensorOutput& ao,
        const float* opt_expert_freq = nullptr,
        uint32_t opt_num_experts = 0u
    ) {
        const std::string role = classify_role_bucket(tname, fmt);
        RoleAuditBucket* dst = &bucket_dense_attn;
        if (role == "exact_norms")     dst = &bucket_exact_norms;
        else if (role == "routed_moe") dst = &bucket_routed_moe;
        else if (role == "shared_mlp") dst = &bucket_shared_mlp;
        else                           dst = &bucket_dense_attn;

        const double rel_w = (ao.rel_mse_w >= 0.0)
            ? ao.rel_mse_w
            : RoleAuditBucket::snr_db_to_rel_mse(ao.metrics.snr_w_db);
        const double rel_y = (ao.rel_mse_oos >= 0.0)
            ? ao.rel_mse_oos
            : RoleAuditBucket::snr_db_to_rel_mse(ao.metrics.oos_snr_db);

        if (role == "routed_moe" && opt_expert_freq != nullptr && opt_num_experts > 0u) {
            uint32_t eid = 0u;
            if (extract_expert_index(tname, eid) && eid < opt_num_experts) {
                const double f_e = static_cast<double>(opt_expert_freq[eid]);
                if (std::isfinite(f_e) && f_e >= 0.0) {
                    routed_moe_zipf_weighted = true;
                    dst->add_weighted(
                        ao.metrics.w_cos, rel_w,
                        ao.metrics.oos_cos, rel_y,
                        ao.metrics.oos_kl,
                        ao.metrics.byte_receipt.raw_fp16_bytes,
                        ao.metrics.byte_receipt.wire_bytes,
                        f_e);
                } else {
                    dst->add_exact(
                        ao.metrics.w_cos, rel_w,
                        ao.metrics.oos_cos, rel_y,
                        ao.metrics.oos_kl,
                        ao.metrics.byte_receipt.raw_fp16_bytes,
                        ao.metrics.byte_receipt.wire_bytes);
                }
            } else {
                dst->add_exact(
                    ao.metrics.w_cos, rel_w,
                    ao.metrics.oos_cos, rel_y,
                    ao.metrics.oos_kl,
                    ao.metrics.byte_receipt.raw_fp16_bytes,
                    ao.metrics.byte_receipt.wire_bytes);
            }
        } else {
            dst->add_exact(
                ao.metrics.w_cos, rel_w,
                ao.metrics.oos_cos, rel_y,
                ao.metrics.oos_kl,
                ao.metrics.byte_receipt.raw_fp16_bytes,
                ao.metrics.byte_receipt.wire_bytes);
        }

        if (is_lm_head_tensor(tname)) {
            top_lm_head.present     = true;
            top_lm_head.tensor_name = tname;
            top_lm_head.ratio_fp16  = (ao.metrics.byte_receipt.wire_bytes > 0ULL)
                ? (static_cast<double>(ao.metrics.byte_receipt.raw_fp16_bytes) /
                   static_cast<double>(ao.metrics.byte_receipt.wire_bytes))
                : 0.0;
            top_lm_head.w_cos       = ao.metrics.w_cos;
            top_lm_head.snr_w_db    = ao.metrics.snr_w_db;
            top_lm_head.oos_cos     = ao.metrics.oos_cos;
            top_lm_head.oos_snr_db  = ao.metrics.oos_snr_db;
            top_lm_head.oos_kl      = ao.metrics.oos_kl;
        }
    }

    void finalize_power_domain_summary() noexcept {
        const size_t comp_n = bucket_dense_attn.count + bucket_shared_mlp.count + bucket_routed_moe.count;
        compressed_tensors_audited = comp_n;

        if (comp_n > 0u) {
            const double inv_n = 1.0 / static_cast<double>(comp_n);
            const double c_da = static_cast<double>(bucket_dense_attn.count);
            const double c_sm = static_cast<double>(bucket_shared_mlp.count);
            const double c_rm = static_cast<double>(bucket_routed_moe.count);

            const double sum_w_cos   = bucket_dense_attn.mean_w_cos()     * c_da + bucket_shared_mlp.mean_w_cos()     * c_sm + bucket_routed_moe.mean_w_cos()     * c_rm;
            const double sum_rel_w   = bucket_dense_attn.mean_rel_mse_w() * c_da + bucket_shared_mlp.mean_rel_mse_w() * c_sm + bucket_routed_moe.mean_rel_mse_w() * c_rm;
            const double sum_oos_cos = bucket_dense_attn.mean_oos_cos()   * c_da + bucket_shared_mlp.mean_oos_cos()   * c_sm + bucket_routed_moe.mean_oos_cos()   * c_rm;
            const double sum_rel_y   = bucket_dense_attn.mean_rel_mse_y() * c_da + bucket_shared_mlp.mean_rel_mse_y() * c_sm + bucket_routed_moe.mean_rel_mse_y() * c_rm;
            const double sum_oos_kl  = bucket_dense_attn.mean_oos_kl()    * c_da + bucket_shared_mlp.mean_oos_kl()    * c_sm + bucket_routed_moe.mean_oos_kl()    * c_rm;

            mean_w_cos      = sum_w_cos * inv_n;
            mean_snr_w_db   = RoleAuditBucket::rel_mse_to_snr_db(sum_rel_w * inv_n);
            mean_oos_cos    = sum_oos_cos * inv_n;
            mean_oos_snr_db = RoleAuditBucket::rel_mse_to_snr_db(sum_rel_y * inv_n);
            mean_oos_kl     = sum_oos_kl * inv_n;
        } else if (bucket_exact_norms.count > 0u) {
            mean_w_cos      = bucket_exact_norms.mean_w_cos();
            mean_snr_w_db   = bucket_exact_norms.power_snr_w_db();
            mean_oos_cos    = bucket_exact_norms.mean_oos_cos();
            mean_oos_snr_db = bucket_exact_norms.power_oos_snr_db();
            mean_oos_kl     = bucket_exact_norms.mean_oos_kl();
        } else {
            mean_w_cos      = 0.0;
            mean_snr_w_db   = 0.0;
            mean_oos_cos    = 0.0;
            mean_oos_snr_db = 0.0;
            mean_oos_kl     = 0.0;
        }
    }

    std::string format_role_summary() const {
        std::ostringstream os;
        auto emit = [&](const char* label, const RoleAuditBucket& b) {
            if (b.count == 0u) return;
            os << "    [" << std::left << std::setw(11) << label << std::right << "]"
               << " n=" << std::setw(5) << b.count
               << " | ratio=" << std::fixed << std::setprecision(2) << std::setw(6) << b.ratio_fp16() << "x"
               << " | W_cos=" << std::setprecision(4) << b.mean_w_cos()
               << " | SNR_W=" << std::setprecision(2) << std::setw(5) << b.power_snr_w_db() << " dB"
               << " | OOS_cos=" << std::setprecision(4) << b.mean_oos_cos()
               << " | OOS_SNR=" << std::setprecision(2) << std::setw(5) << b.power_oos_snr_db() << " dB"
               << " | OOS_KL=" << std::setprecision(4) << b.mean_oos_kl() << "\n";
        };
        emit("dense_attn",  bucket_dense_attn);
        emit("shared_mlp",  bucket_shared_mlp);
        emit("routed_moe",  bucket_routed_moe);
        emit("exact_norms", bucket_exact_norms);
        if (top_lm_head.present) {
            os << "    [" << std::left << std::setw(11) << "top_lm_head" << std::right << "]"
               << " n=" << std::setw(5) << 1
               << " | ratio=" << std::fixed << std::setprecision(2) << std::setw(6) << top_lm_head.ratio_fp16 << "x"
               << " | W_cos=" << std::setprecision(4) << top_lm_head.w_cos
               << " | SNR_W=" << std::setprecision(2) << std::setw(5) << top_lm_head.snr_w_db << " dB"
               << " | OOS_cos=" << std::setprecision(4) << top_lm_head.oos_cos
               << " | OOS_SNR=" << std::setprecision(2) << std::setw(5) << top_lm_head.oos_snr_db << " dB"
               << " | OOS_KL=" << std::setprecision(4) << top_lm_head.oos_kl << "\n";
        }
        return os.str();
    }

    std::string to_json() const {
        auto bucket_json = [](const RoleAuditBucket& b) -> std::string {
            std::ostringstream bos;
            bos << std::fixed
                << "{"
                << "\"count\": " << b.count << ", "
                << "\"raw_fp16_bytes\": " << b.raw_fp16_bytes << ", "
                << "\"wire_bytes\": " << b.wire_bytes << ", "
                << "\"ratio_fp16\": " << std::setprecision(3) << b.ratio_fp16() << ", "
                << "\"mean_w_cos\": " << std::setprecision(6) << b.mean_w_cos() << ", "
                << "\"power_snr_w_db\": " << std::setprecision(2) << b.power_snr_w_db() << ", "
                << "\"mean_oos_cos\": " << std::setprecision(6) << b.mean_oos_cos() << ", "
                << "\"power_oos_snr_db\": " << std::setprecision(2) << b.power_oos_snr_db() << ", "
                << "\"mean_oos_kl\": " << std::setprecision(6) << b.mean_oos_kl()
                << "}";
            return bos.str();
        };
        std::ostringstream os;
        os << std::fixed << std::setprecision(6)
           << "{\n"
           << "  \"integrity_ok\": " << (integrity_ok ? "true" : "false") << ",\n"
           << "  \"zero_pruning_verified\": " << (zero_pruning_verified ? "true" : "false") << ",\n"
           << "  \"tensors_audited\": " << tensors_audited << ",\n"
           << "  \"compressed_tensors_audited\": " << compressed_tensors_audited << ",\n"
           << "  \"reap_entries_detected\": " << reap_entries_detected << ",\n"
           << "  \"total_archive_bytes\": " << total_archive_bytes << ",\n"
           << "  \"total_payload_wire_bytes\": " << total_payload_wire_bytes << ",\n"
           << "  \"archive_ratio_fp16\": " << std::setprecision(3) << archive_ratio_fp16 << ",\n"
           << "  \"archive_ratio_native\": " << archive_ratio_native << ",\n"
           << "  \"mean_w_cos\": " << std::setprecision(6) << mean_w_cos << ",\n"
           << "  \"mean_snr_w_db\": " << std::setprecision(2) << mean_snr_w_db << ",\n"
           << "  \"mean_oos_cos\": " << std::setprecision(6) << mean_oos_cos << ",\n"
           << "  \"mean_oos_snr_db\": " << std::setprecision(2) << mean_oos_snr_db << ",\n"
           << "  \"mean_oos_kl\": " << std::setprecision(6) << mean_oos_kl << ",\n"
           << "  \"min_ks3_vs_svd_db\": " << std::setprecision(2) << min_ks3_vs_svd_db << ",\n"
           << "  \"min_ks3_vs_quant_db\": " << min_ks3_vs_quant_db << ",\n"
           << "  \"ks1_passed\": " << (ks_receipt.ks1_passed ? "true" : "false") << ",\n"
           << "  \"ks2_passed\": " << (ks_receipt.ks2_passed ? "true" : "false") << ",\n"
           << "  \"ks3_passed\": " << (ks_receipt.ks3_passed ? "true" : "false") << ",\n"
           << "  \"used_real_oos_activations\": " << (used_real_oos_activations ? "true" : "false") << ",\n"
           << "  \"routed_moe_zipf_weighted\": " << (routed_moe_zipf_weighted ? "true" : "false") << ",\n"
           << "  \"top_lm_head\": {"
           << "\"present\": " << (top_lm_head.present ? "true" : "false") << ", "
           << "\"tensor_name\": \"" << top_lm_head.tensor_name << "\", "
           << "\"ratio_fp16\": " << std::setprecision(3) << top_lm_head.ratio_fp16 << ", "
           << "\"w_cos\": " << std::setprecision(6) << top_lm_head.w_cos << ", "
           << "\"snr_w_db\": " << std::setprecision(2) << top_lm_head.snr_w_db << ", "
           << "\"oos_cos\": " << std::setprecision(6) << top_lm_head.oos_cos << ", "
           << "\"oos_snr_db\": " << std::setprecision(2) << top_lm_head.oos_snr_db << ", "
           << "\"oos_kl\": " << std::setprecision(6) << top_lm_head.oos_kl << "},\n"
           << "  \"role_buckets\": {\n"
           << "    \"dense_attn\": "  << bucket_json(bucket_dense_attn)  << ",\n"
           << "    \"shared_mlp\": "  << bucket_json(bucket_shared_mlp)  << ",\n"
           << "    \"routed_moe\": "  << bucket_json(bucket_routed_moe)  << ",\n"
           << "    \"exact_norms\": " << bucket_json(bucket_exact_norms) << "\n"
           << "  }\n"
           << "}";
        return os.str();
    }
};


namespace detail {

template <typename T>
inline void push_pod(std::vector<uint8_t>& b, T v) {
    const size_t o = b.size(); b.resize(o + sizeof(T)); std::memcpy(b.data() + o, &v, sizeof(T));
}
template <typename T>
inline T read_pod(const uint8_t* p, size_t& o) noexcept {
    T v{}; std::memcpy(&v, p + o, sizeof(T)); o += sizeof(T); return v;
}

// Zero-alloc incremental SHA-256 producing bit-exact parity with
// tesseract::hash_canonical_f32_span(schema, full_span) using only 4 KiB stack buffer.
class StreamingCanonicalF32Hasher {
public:
    void init(std::string_view schema, uint64_t total_elems) noexcept {
        sha_.reset();
        sha_.update(schema);
        const uint8_t sep = 0x00u;
        sha_.update(&sep, 1u);
        uint8_t len_le[8]{};
        for (int i = 0; i < 8; ++i) {
            len_le[i] = static_cast<uint8_t>((total_elems >> (i * 8)) & 0xFFu);
        }
        sha_.update(len_le, 8u);
        active_ = true;
    }

    void update(const float* data, size_t count) noexcept {
        if (!active_ || !data || count == 0u) return;
        alignas(32) std::array<uint8_t, 4096> buf{};
        size_t i = 0u;
        while (i < count) {
            const size_t chunk = std::min<size_t>(count - i, buf.size() / 4u);
            uint8_t* dst = buf.data();
            size_t k = 0u;
#if defined(__AVX2__) && defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
            const __m256i v_abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
            const __m256i v_exp_mask = _mm256_set1_epi32(0x7F800000);
            const __m256i v_zero     = _mm256_setzero_si256();
            for (; k + 8u <= chunk; k += 8u) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + k));
                const __m256i abs_v = _mm256_and_si256(v, v_abs_mask);
                const __m256i is_nf = _mm256_cmpeq_epi32(_mm256_and_si256(v, v_exp_mask), v_exp_mask);
                const __m256i is_z  = _mm256_cmpeq_epi32(abs_v, v_zero);
                const __m256i canon = _mm256_andnot_si256(_mm256_or_si256(is_nf, is_z), v);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * 4u), canon);
            }
            dst += k * 4u;
#endif
            for (; k < chunk; ++k) {
                float v = data[i + k];
                if (!std::isfinite(v) || v == 0.0f) v = 0.0f;
                const uint32_t bits = std::bit_cast<uint32_t>(v);
                dst[0] = static_cast<uint8_t>(bits & 0xFFu);
                dst[1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
                dst[2] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
                dst[3] = static_cast<uint8_t>((bits >> 24) & 0xFFu);
                dst += 4u;
            }
            sha_.update(buf.data(), chunk * 4u);
            i += chunk;
        }
    }

    tesseract::Digest256 finalize() noexcept {
        if (!active_) return tesseract::Digest256{};
        active_ = false;
        return sha_.finalize();
    }

    static tesseract::Digest256 hash_span(std::string_view schema, const float* data, size_t count) noexcept {
        StreamingCanonicalF32Hasher h;
        h.init(schema, static_cast<uint64_t>(count));
        h.update(data, count);
        return h.finalize();
    }

private:
    tesseract::Sha256 sha_;
    bool active_ = false;
};

inline bool is_qaw1_wire(std::span<const uint8_t> wire) noexcept {
    return wire.size() >= sizeof(ops::Qaw1WireHeaderV2) + 4u &&
           std::memcmp(wire.data(), "QAW1", 4u) == 0;
}

template <typename OpT>
inline bool try_decode_qaw_rows(const OpT& op, uint32_t row_lo, uint32_t row_hi, float* out) {
    if constexpr (requires(const OpT& o, uint32_t lo, uint32_t hi, float* p) {
                      o.decode_rows(lo, hi, p);
                  }) {
        op.decode_rows(row_lo, row_hi, out);
        return true;
    } else {
        (void)op;
        (void)row_lo;
        (void)row_hi;
        (void)out;
        return false;
    }
}

struct WeightMetricAccum {
    simd::KulischI128 k_err;
    simd::KulischI128 k_ref;
    simd::KulischI128 k_hat;
    simd::KulischI128 k_dot;
    double            max_abs_err = 0.0;

    void merge(const WeightMetricAccum& o) noexcept {
        k_err.merge(o.k_err);
        k_ref.merge(o.k_ref);
        k_hat.merge(o.k_hat);
        k_dot.merge(o.k_dot);
        if (o.max_abs_err > max_abs_err) max_abs_err = o.max_abs_err;
    }
};

#if defined(__AVX2__) && defined(__FMA__)
static inline double hsum256_pd(__m256d v) noexcept {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s  = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

static inline float hmax256_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}
#endif

static inline void accumulate_w_metrics_range(
    const float* __restrict w_ref, const float* __restrict w_hat,
    size_t i0, size_t i1, WeightMetricAccum& loc) noexcept
{
    double mx = loc.max_abs_err;
#if defined(__AVX2__) && defined(__FMA__)
    constexpr size_t kBlock = 4096u;
    const __m256 vsign = _mm256_set1_ps(-0.0f);
    __m256 vmax_f = _mm256_set1_ps(static_cast<float>(mx));
    size_t blk = i0;
    while (blk < i1) {
        const size_t blk_end = std::min(i1, blk + kBlock);
        __m256d v_err0 = _mm256_setzero_pd(), v_err1 = _mm256_setzero_pd();
        __m256d v_ref0 = _mm256_setzero_pd(), v_ref1 = _mm256_setzero_pd();
        __m256d v_hat0 = _mm256_setzero_pd(), v_hat1 = _mm256_setzero_pd();
        __m256d v_dot0 = _mm256_setzero_pd(), v_dot1 = _mm256_setzero_pd();
        size_t i = blk;
        for (; i + 8u <= blk_end; i += 8u) {
            const __m256 va_f = _mm256_loadu_ps(w_ref + i);
            const __m256 vb_f = _mm256_loadu_ps(w_hat + i);
            const __m256 vd_f = _mm256_sub_ps(va_f, vb_f);
            vmax_f = _mm256_max_ps(vmax_f, _mm256_andnot_ps(vsign, vd_f));

            const __m256d a0 = _mm256_cvtps_pd(_mm256_castps256_ps128(va_f));
            const __m256d b0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vb_f));
            const __m256d d0 = _mm256_sub_pd(a0, b0);
            v_err0 = _mm256_fmadd_pd(d0, d0, v_err0);
            v_ref0 = _mm256_fmadd_pd(a0, a0, v_ref0);
            v_hat0 = _mm256_fmadd_pd(b0, b0, v_hat0);
            v_dot0 = _mm256_fmadd_pd(a0, b0, v_dot0);

            const __m256d a1 = _mm256_cvtps_pd(_mm256_extractf128_ps(va_f, 1));
            const __m256d b1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vb_f, 1));
            const __m256d d1 = _mm256_sub_pd(a1, b1);
            v_err1 = _mm256_fmadd_pd(d1, d1, v_err1);
            v_ref1 = _mm256_fmadd_pd(a1, a1, v_ref1);
            v_hat1 = _mm256_fmadd_pd(b1, b1, v_hat1);
            v_dot1 = _mm256_fmadd_pd(a1, b1, v_dot1);
        }
        double b_err = hsum256_pd(_mm256_add_pd(v_err0, v_err1));
        double b_ref = hsum256_pd(_mm256_add_pd(v_ref0, v_ref1));
        double b_hat = hsum256_pd(_mm256_add_pd(v_hat0, v_hat1));
        double b_dot = hsum256_pd(_mm256_add_pd(v_dot0, v_dot1));
        if (std::isfinite(b_err) && std::isfinite(b_ref) && std::isfinite(b_hat) && std::isfinite(b_dot)) {
            for (; i < blk_end; ++i) {
                const double a = static_cast<double>(w_ref[i]);
                const double b = static_cast<double>(w_hat[i]);
                const double d = a - b;
                b_err += d * d;
                b_ref += a * a;
                b_hat += b * b;
                b_dot += a * b;
                const double ad = std::abs(d);
                if (ad > mx) mx = ad;
            }
            if (std::isfinite(b_err) && std::isfinite(b_ref) && std::isfinite(b_hat) && std::isfinite(b_dot)) {
                loc.k_err.add(b_err);
                loc.k_ref.add(b_ref);
                loc.k_hat.add(b_hat);
                loc.k_dot.add(b_dot);
                blk = blk_end;
                continue;
            }
        }
        // Fallback for blocks containing non-finite values: preserve exact scalar KulischI128 semantics
        for (size_t j = blk; j < blk_end; ++j) {
            const double a = static_cast<double>(w_ref[j]);
            const double b = static_cast<double>(w_hat[j]);
            const double d = a - b;
            loc.k_err.add(d * d);
            loc.k_ref.add(a * a);
            loc.k_hat.add(b * b);
            loc.k_dot.add(a * b);
            const double ad = std::abs(d);
            if (ad > mx) mx = ad;
        }
        blk = blk_end;
    }
    const double vmx = static_cast<double>(hmax256_ps(vmax_f));
    if (vmx > mx) mx = vmx;
#else
    for (size_t i = i0; i < i1; ++i) {
        const double a = static_cast<double>(w_ref[i]);
        const double b = static_cast<double>(w_hat[i]);
        const double d = a - b;
        loc.k_err.add(d * d);
        loc.k_ref.add(a * a);
        loc.k_hat.add(b * b);
        loc.k_dot.add(a * b);
        const double ad = std::abs(d);
        if (ad > mx) mx = ad;
    }
#endif
    loc.max_abs_err = mx;
}

inline void accumulate_w_metrics_strip(
    const float* w_ref, const float* w_hat, size_t count, WeightMetricAccum& accum) noexcept
{
    if (!w_ref || !w_hat || count == 0u) return;
    auto& tp = CCXThreadPool::global();
    const size_t n_thr = tp.num_threads();
    if (n_thr > 1u && count >= 32768u) {
        struct alignas(64) PaddedAccum { WeightMetricAccum a{}; };
        if (n_thr <= 64u) {
            std::array<PaddedAccum, 64> locals{};
            tp.parallel_for(count, [&](size_t i0, size_t i1, size_t tid) {
                accumulate_w_metrics_range(w_ref, w_hat, i0, i1, locals[tid < n_thr ? tid : 0u].a);
            });
            for (size_t t = 0u; t < n_thr; ++t) {
                accum.merge(locals[t].a);
            }
        } else {
            std::vector<PaddedAccum> locals(n_thr);
            tp.parallel_for(count, [&](size_t i0, size_t i1, size_t tid) {
                accumulate_w_metrics_range(w_ref, w_hat, i0, i1, locals[tid < n_thr ? tid : 0u].a);
            });
            for (size_t t = 0u; t < n_thr; ++t) {
                accum.merge(locals[t].a);
            }
        }
    } else {
        accumulate_w_metrics_range(w_ref, w_hat, 0u, count, accum);
    }
}

inline void finalize_w_metrics(
    const WeightMetricAccum& accum,
    double& w_cos_out, double& snr_w_db_out, double& rel_mse_out, double& max_abs_err_out) noexcept
{
    const double err_sq = accum.k_err.to_double();
    const double ref_sq = accum.k_ref.to_double();
    const double hat_sq = accum.k_hat.to_double();
    const double dot    = accum.k_dot.to_double();
    rel_mse_out     = (ref_sq > 1e-30) ? (err_sq / ref_sq) : 0.0;
    snr_w_db_out    = (rel_mse_out > 1e-30) ? std::min(99.9, -10.0 * std::log10(rel_mse_out)) + 0.0 : 99.9;
    const double den = std::sqrt(ref_sq * hat_sq);
    w_cos_out       = (den > 1e-30) ? (dot / den) : 1.0;
    max_abs_err_out = accum.max_abs_err;
}

// Zero-alloc, zero per-element std::log KL divergence matching HonestMetrics::kl_divergence_logits
static inline double kl_divergence_logits_zero_alloc(
    const float* __restrict p_logits, const float* __restrict q_logits, size_t n) noexcept
{
    if (n == 0u) return 0.0;
    float max_pf = p_logits[0], max_qf = q_logits[0];
    size_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    if (n >= 8u) {
        __m256 vmp = _mm256_loadu_ps(p_logits);
        __m256 vmq = _mm256_loadu_ps(q_logits);
        i = 8u;
        for (; i + 8u <= n; i += 8u) {
            vmp = _mm256_max_ps(vmp, _mm256_loadu_ps(p_logits + i));
            vmq = _mm256_max_ps(vmq, _mm256_loadu_ps(q_logits + i));
        }
        max_pf = hmax256_ps(vmp);
        max_qf = hmax256_ps(vmq);
    }
#endif
    for (; i < n; ++i) {
        if (p_logits[i] > max_pf) max_pf = p_logits[i];
        if (q_logits[i] > max_qf) max_qf = q_logits[i];
    }
    const double max_p = static_cast<double>(max_pf);
    const double max_q = static_cast<double>(max_qf);

    double sum_p = 0.0, sum_q = 0.0;
    for (size_t k = 0u; k < n; ++k) {
        sum_p += std::exp(static_cast<double>(p_logits[k]) - max_p);
        sum_q += std::exp(static_cast<double>(q_logits[k]) - max_q);
    }
    if (!(sum_p > 0.0) || !(sum_q > 0.0)) return 0.0;

    constexpr double kEps = 1e-15;
    constexpr double kLogEps = -34.538776394910684; // std::log(1e-15)
    const double inv_zp   = 1.0 / sum_p;
    const double log_zp   = std::log(sum_p);
    const double log_zq   = std::log(sum_q);
    const double thresh_dp = kLogEps + log_zp - 1e-9;

    double kld = 0.0;
    for (size_t k = 0u; k < n; ++k) {
        const double dp = static_cast<double>(p_logits[k]) - max_p;
        if (dp <= thresh_dp) continue;
        const double p = std::exp(dp) * inv_zp;
        if (p > kEps) {
            const double lp = dp - log_zp;
            const double lq = std::max(static_cast<double>(q_logits[k]) - max_q - log_zq, kLogEps);
            kld += p * (lp - lq);
        }
    }
    return kld;
}

// 4-row unrolled AVX2+FMA GEMM microkernel:
// Computes Y[t * y_stride + (y_row_offset + r)] = dot(W[r], X[t]) for r in [r0, r1), t in [0, t_test).
static inline void gemm_4row_range_avx2(
    const float* __restrict W, const float* __restrict X, float* __restrict Y,
    size_t r0, size_t r1, size_t y_row_offset, size_t y_stride, size_t cols, size_t t_test) noexcept
{
    size_t r = r0;
#if defined(__AVX2__) && defined(__FMA__)
    for (; r + 4u <= r1; r += 4u) {
        const float* const w0 = W + (r + 0u) * cols;
        const float* const w1 = W + (r + 1u) * cols;
        const float* const w2 = W + (r + 2u) * cols;
        const float* const w3 = W + (r + 3u) * cols;
        const size_t yr = y_row_offset + r;

        size_t t = 0u;
        for (; t + 3u <= t_test; t += 3u) {
            const float* const x0 = X + (t + 0u) * cols;
            const float* const x1 = X + (t + 1u) * cols;
            const float* const x2 = X + (t + 2u) * cols;
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps();
            size_t k = 0u;
            for (; k + 8u <= cols; k += 8u) {
                const __m256 vx0 = _mm256_loadu_ps(x0 + k);
                const __m256 vx1 = _mm256_loadu_ps(x1 + k);
                const __m256 vx2 = _mm256_loadu_ps(x2 + k);
                __m256 vw = _mm256_loadu_ps(w0 + k);
                c00 = _mm256_fmadd_ps(vw, vx0, c00);
                c01 = _mm256_fmadd_ps(vw, vx1, c01);
                c02 = _mm256_fmadd_ps(vw, vx2, c02);
                vw = _mm256_loadu_ps(w1 + k);
                c10 = _mm256_fmadd_ps(vw, vx0, c10);
                c11 = _mm256_fmadd_ps(vw, vx1, c11);
                c12 = _mm256_fmadd_ps(vw, vx2, c12);
                vw = _mm256_loadu_ps(w2 + k);
                c20 = _mm256_fmadd_ps(vw, vx0, c20);
                c21 = _mm256_fmadd_ps(vw, vx1, c21);
                c22 = _mm256_fmadd_ps(vw, vx2, c22);
                vw = _mm256_loadu_ps(w3 + k);
                c30 = _mm256_fmadd_ps(vw, vx0, c30);
                c31 = _mm256_fmadd_ps(vw, vx1, c31);
                c32 = _mm256_fmadd_ps(vw, vx2, c32);
            }
            float s00 = simd::hsum256_ps(c00), s01 = simd::hsum256_ps(c01), s02 = simd::hsum256_ps(c02);
            float s10 = simd::hsum256_ps(c10), s11 = simd::hsum256_ps(c11), s12 = simd::hsum256_ps(c12);
            float s20 = simd::hsum256_ps(c20), s21 = simd::hsum256_ps(c21), s22 = simd::hsum256_ps(c22);
            float s30 = simd::hsum256_ps(c30), s31 = simd::hsum256_ps(c31), s32 = simd::hsum256_ps(c32);
            for (; k < cols; ++k) {
                const float xv0 = x0[k], xv1 = x1[k], xv2 = x2[k];
                const float wv0 = w0[k], wv1 = w1[k], wv2 = w2[k], wv3 = w3[k];
                s00 += wv0 * xv0; s01 += wv0 * xv1; s02 += wv0 * xv2;
                s10 += wv1 * xv0; s11 += wv1 * xv1; s12 += wv1 * xv2;
                s20 += wv2 * xv0; s21 += wv2 * xv1; s22 += wv2 * xv2;
                s30 += wv3 * xv0; s31 += wv3 * xv1; s32 += wv3 * xv2;
            }
            float* const yt0 = Y + (t + 0u) * y_stride + yr;
            float* const yt1 = Y + (t + 1u) * y_stride + yr;
            float* const yt2 = Y + (t + 2u) * y_stride + yr;
            yt0[0] = s00; yt0[1] = s10; yt0[2] = s20; yt0[3] = s30;
            yt1[0] = s01; yt1[1] = s11; yt1[2] = s21; yt1[3] = s31;
            yt2[0] = s02; yt2[1] = s12; yt2[2] = s22; yt2[3] = s32;
        }
        for (; t + 2u <= t_test; t += 2u) {
            const float* const x0 = X + (t + 0u) * cols;
            const float* const x1 = X + (t + 1u) * cols;
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
            size_t k = 0u;
            for (; k + 8u <= cols; k += 8u) {
                const __m256 vx0 = _mm256_loadu_ps(x0 + k);
                const __m256 vx1 = _mm256_loadu_ps(x1 + k);
                __m256 vw = _mm256_loadu_ps(w0 + k);
                c00 = _mm256_fmadd_ps(vw, vx0, c00); c01 = _mm256_fmadd_ps(vw, vx1, c01);
                vw = _mm256_loadu_ps(w1 + k);
                c10 = _mm256_fmadd_ps(vw, vx0, c10); c11 = _mm256_fmadd_ps(vw, vx1, c11);
                vw = _mm256_loadu_ps(w2 + k);
                c20 = _mm256_fmadd_ps(vw, vx0, c20); c21 = _mm256_fmadd_ps(vw, vx1, c21);
                vw = _mm256_loadu_ps(w3 + k);
                c30 = _mm256_fmadd_ps(vw, vx0, c30); c31 = _mm256_fmadd_ps(vw, vx1, c31);
            }
            float s00 = simd::hsum256_ps(c00), s01 = simd::hsum256_ps(c01);
            float s10 = simd::hsum256_ps(c10), s11 = simd::hsum256_ps(c11);
            float s20 = simd::hsum256_ps(c20), s21 = simd::hsum256_ps(c21);
            float s30 = simd::hsum256_ps(c30), s31 = simd::hsum256_ps(c31);
            for (; k < cols; ++k) {
                const float xv0 = x0[k], xv1 = x1[k];
                const float wv0 = w0[k], wv1 = w1[k], wv2 = w2[k], wv3 = w3[k];
                s00 += wv0 * xv0; s01 += wv0 * xv1;
                s10 += wv1 * xv0; s11 += wv1 * xv1;
                s20 += wv2 * xv0; s21 += wv2 * xv1;
                s30 += wv3 * xv0; s31 += wv3 * xv1;
            }
            float* const yt0 = Y + (t + 0u) * y_stride + yr;
            float* const yt1 = Y + (t + 1u) * y_stride + yr;
            yt0[0] = s00; yt0[1] = s10; yt0[2] = s20; yt0[3] = s30;
            yt1[0] = s01; yt1[1] = s11; yt1[2] = s21; yt1[3] = s31;
        }
        for (; t < t_test; ++t) {
            const float* const x0 = X + t * cols;
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            size_t k = 0u;
            for (; k + 8u <= cols; k += 8u) {
                const __m256 vx = _mm256_loadu_ps(x0 + k);
                c0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), vx, c0);
                c1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), vx, c1);
                c2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), vx, c2);
                c3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), vx, c3);
            }
            float s0 = simd::hsum256_ps(c0), s1 = simd::hsum256_ps(c1);
            float s2 = simd::hsum256_ps(c2), s3 = simd::hsum256_ps(c3);
            for (; k < cols; ++k) {
                const float xv = x0[k];
                s0 += w0[k] * xv; s1 += w1[k] * xv; s2 += w2[k] * xv; s3 += w3[k] * xv;
            }
            float* const yt = Y + t * y_stride + yr;
            yt[0] = s0; yt[1] = s1; yt[2] = s2; yt[3] = s3;
        }
    }
#endif
    for (; r < r1; ++r) {
        const float* const wr = W + r * cols;
        const size_t yr = y_row_offset + r;
        for (size_t t = 0u; t < t_test; ++t) {
            Y[t * y_stride + yr] = simd::dot_f32_avx2(wr, X + t * cols, cols);
        }
    }
}

static inline void compute_y_gemm_avx2(
    const float* W, const float* X, float* Y,
    size_t rows, size_t cols, size_t t_test) noexcept
{
    auto& tp = CCXThreadPool::global();
    const bool use_par = (tp.num_threads() > 1u && rows >= 32u && rows * cols >= 32768u);
    if (use_par) {
        tp.parallel_for(rows, [&](size_t r0, size_t r1, size_t) {
            gemm_4row_range_avx2(W, X, Y, r0, r1, 0u, rows, cols, t_test);
        });
    } else {
        gemm_4row_range_avx2(W, X, Y, 0u, rows, 0u, rows, cols, t_test);
    }
}

inline void eval_oos_y_from_outputs(
    const float* y_ref, const float* y_hat, size_t rows, size_t t_test,
    double& oos_cos_out, double& oos_snr_out, double& oos_kl_out,
    double* rel_mse_out = nullptr, bool compute_kl = true)
{
    oos_cos_out = 0.0; oos_snr_out = 0.0; oos_kl_out = 0.0;
    if (rel_mse_out) *rel_mse_out = 0.0;
    if (!y_ref || !y_hat || rows == 0u || t_test == 0u) return;

    WeightMetricAccum accum{};
    double kl_sum = 0.0;
    auto& tp = CCXThreadPool::global();
    const size_t n_thr = tp.num_threads();

    if (n_thr > 1u && t_test > 1u && t_test * rows >= 16384u) {
        struct alignas(64) PaddedOosAccum {
            WeightMetricAccum w{};
            double kl = 0.0;
        };
        auto run_tokens = [&](auto& locals) {
            tp.parallel_for(t_test, [&](size_t t0, size_t t1, size_t tid) {
                auto& loc = locals[tid < n_thr ? tid : 0u];
                for (size_t t = t0; t < t1; ++t) {
                    const float* yr_t = y_ref + t * rows;
                    const float* yh_t = y_hat + t * rows;
                    accumulate_w_metrics_range(yr_t, yh_t, 0u, rows, loc.w);
                    if (compute_kl) {
                        loc.kl += kl_divergence_logits_zero_alloc(yr_t, yh_t, rows);
                    }
                }
            });
            for (size_t i = 0u; i < n_thr; ++i) {
                accum.merge(locals[i].w);
                kl_sum += locals[i].kl;
            }
        };
        if (n_thr <= 64u) {
            std::array<PaddedOosAccum, 64> locals{};
            run_tokens(locals);
        } else {
            std::vector<PaddedOosAccum> locals(n_thr);
            run_tokens(locals);
        }
    } else {
        for (size_t t = 0u; t < t_test; ++t) {
            const float* yr_t = y_ref + t * rows;
            const float* yh_t = y_hat + t * rows;
            accumulate_w_metrics_range(yr_t, yh_t, 0u, rows, accum);
            if (compute_kl) {
                kl_sum += kl_divergence_logits_zero_alloc(yr_t, yh_t, rows);
            }
        }
    }

    const double err_sq = accum.k_err.to_double(), ref_sq = accum.k_ref.to_double();
    const double hat_sq = accum.k_hat.to_double(), dot = accum.k_dot.to_double();
    const double rel_mse = (ref_sq > 1e-30) ? (err_sq / ref_sq) : 0.0;
    if (rel_mse_out) *rel_mse_out = rel_mse;
    oos_snr_out = (rel_mse > 1e-30) ? std::min(99.9, -10.0 * std::log10(rel_mse)) + 0.0 : 99.9;
    const double den = std::sqrt(ref_sq * hat_sq);
    oos_cos_out = (den > 1e-30) ? (dot / den) : 1.0;
    oos_kl_out  = compute_kl ? (kl_sum / static_cast<double>(t_test)) : 0.0;
}

inline void eval_oos_y_direct_yhat(
    const float* w_ref, const float* y_hat, const float* x_test,
    size_t rows, size_t cols, size_t t_test,
    double& oos_cos_out, double& oos_snr_out, double& oos_kl_out,
    double* rel_mse_out = nullptr, std::vector<float>* y_ref_cache_out = nullptr)
{
    oos_cos_out = 0.0; oos_snr_out = 0.0; oos_kl_out = 0.0;
    if (rel_mse_out) *rel_mse_out = 0.0;
    if (!w_ref || !y_hat || !x_test || rows == 0u || cols == 0u || t_test == 0u) return;

    std::vector<float> y_ref_local;
    std::vector<float>& y_ref = y_ref_cache_out ? *y_ref_cache_out : y_ref_local;
    y_ref.resize(t_test * rows);
    compute_y_gemm_avx2(w_ref, x_test, y_ref.data(), rows, cols, t_test);
    eval_oos_y_from_outputs(y_ref.data(), y_hat, rows, t_test,
                            oos_cos_out, oos_snr_out, oos_kl_out, rel_mse_out);
}

inline void eval_oos_y_given_yref(
    const float* y_ref, const float* w_hat, const float* x_test,
    size_t rows, size_t cols, size_t t_test,
    double& oos_cos_out, double& oos_snr_out, double& oos_kl_out,
    double* rel_mse_out = nullptr, bool compute_kl = true)
{
    oos_cos_out = 0.0; oos_snr_out = 0.0; oos_kl_out = 0.0;
    if (rel_mse_out) *rel_mse_out = 0.0;
    if (!y_ref || !w_hat || !x_test || rows == 0u || cols == 0u || t_test == 0u) return;

    std::vector<float> y_hat(t_test * rows);
    compute_y_gemm_avx2(w_hat, x_test, y_hat.data(), rows, cols, t_test);
    eval_oos_y_from_outputs(y_ref, y_hat.data(), rows, t_test,
                            oos_cos_out, oos_snr_out, oos_kl_out, rel_mse_out, compute_kl);
}

inline void eval_oos_y(
    const float* w_ref, const float* w_hat, const float* x_test,
    size_t rows, size_t cols, size_t t_test,
    double& oos_cos_out, double& oos_snr_out, double& oos_kl_out,
    double* rel_mse_out = nullptr, std::vector<float>* y_ref_cache_out = nullptr)
{
    oos_cos_out = 0.0; oos_snr_out = 0.0; oos_kl_out = 0.0;
    if (rel_mse_out) *rel_mse_out = 0.0;
    if (!w_ref || !w_hat || !x_test || rows == 0 || cols == 0 || t_test == 0) return;

    std::vector<float> y_ref_local;
    std::vector<float>& y_ref = y_ref_cache_out ? *y_ref_cache_out : y_ref_local;
    y_ref.resize(t_test * rows);
    std::vector<float> y_hat(t_test * rows);
    float* const y_ref_p = y_ref.data();
    float* const y_hat_p = y_hat.data();

    auto& tp = CCXThreadPool::global();
    const bool use_par = (tp.num_threads() > 1u && rows >= 32u && rows * cols >= 32768u);
    if (use_par) {
        tp.parallel_for(rows, [&](size_t r0, size_t r1, size_t) {
            gemm_4row_range_avx2(w_ref, x_test, y_ref_p, r0, r1, 0u, rows, cols, t_test);
            gemm_4row_range_avx2(w_hat, x_test, y_hat_p, r0, r1, 0u, rows, cols, t_test);
        });
    } else {
        gemm_4row_range_avx2(w_ref, x_test, y_ref_p, 0u, rows, 0u, rows, cols, t_test);
        gemm_4row_range_avx2(w_hat, x_test, y_hat_p, 0u, rows, 0u, rows, cols, t_test);
    }
    eval_oos_y_from_outputs(y_ref.data(), y_hat.data(), rows, t_test,
                            oos_cos_out, oos_snr_out, oos_kl_out, rel_mse_out);
}

inline std::vector<float> run_fp16_svd_baseline(
    const float* w_ref, uint32_t M, uint32_t N, size_t budget_bytes, uint32_t& rank_used)
{
    constexpr size_t kHdr = 16u;
    const size_t bpr = (static_cast<size_t>(M) + N) * 2u + 4u;
    const uint32_t k_max = std::min(M, N);
    rank_used = (budget_bytes >= kHdr + bpr)
        ? static_cast<uint32_t>(std::min<size_t>(k_max, (budget_bytes - kHdr) / bpr))
        : 0u;
    const size_t mn = static_cast<size_t>(M) * N;
    if (rank_used == 0u || !w_ref || mn == 0u) {
        return std::vector<float>(mn, 0.0f);
    }
    std::vector<double> w_f64(mn);
    auto& tp = CCXThreadPool::global();
    auto cvt_f32_f64 = [&](size_t i0, size_t i1) {
        size_t i = i0;
#if defined(__AVX2__)
        for (; i + 4u <= i1; i += 4u) {
            _mm256_storeu_pd(w_f64.data() + i, _mm256_cvtps_pd(_mm_loadu_ps(w_ref + i)));
        }
#endif
        for (; i < i1; ++i) w_f64[i] = static_cast<double>(w_ref[i]);
    };
    if (tp.num_threads() > 1u && mn >= 65536u) {
        tp.parallel_for(mn, [&](size_t i0, size_t i1, size_t) { cvt_f32_f64(i0, i1); });
    } else {
        cvt_f32_f64(0u, mn);
    }
    const math::ThinSvdF64 svd = ops::detail::fast_thin_svd_f64(w_f64.data(), M, N, rank_used);
    rank_used = std::min<uint32_t>(rank_used, svd.K);
    std::vector<uint8_t> buf;
    buf.reserve(kHdr + static_cast<size_t>(rank_used) * bpr);
    push_pod<uint32_t>(buf, 0x31445653u); push_pod<uint32_t>(buf, M); push_pod<uint32_t>(buf, N); push_pod<uint32_t>(buf, rank_used);
    for (uint32_t k = 0; k < rank_used; ++k) {
        push_pod<float>(buf, static_cast<float>(svd.S[k]));
        const double* uk = svd.U_rows.data() + static_cast<size_t>(k) * M;
        const double* vk = svd.V_rows.data() + static_cast<size_t>(k) * N;
        for (uint32_t i = 0; i < M; ++i) push_pod<uint16_t>(buf, simd::float_to_f16(static_cast<float>(uk[i])));
        for (uint32_t j = 0; j < N; ++j) push_pod<uint16_t>(buf, simd::float_to_f16(static_cast<float>(vk[j])));
    }
    size_t off = 0;
    (void)read_pod<uint32_t>(buf.data(), off);
    const uint32_t dm = read_pod<uint32_t>(buf.data(), off), dn = read_pod<uint32_t>(buf.data(), off), dr = read_pod<uint32_t>(buf.data(), off);
    std::vector<float> w_hat(static_cast<size_t>(dm) * dn, 0.0f);
    std::vector<float> U_all(static_cast<size_t>(dr) * dm);
    std::vector<float> V_all(static_cast<size_t>(dr) * dn);
    for (uint32_t k = 0; k < dr; ++k) {
        const float s = read_pod<float>(buf.data(), off);
        float* uk = U_all.data() + static_cast<size_t>(k) * dm;
        float* vk = V_all.data() + static_cast<size_t>(k) * dn;
        for (uint32_t i = 0; i < dm; ++i) uk[i] = simd::f16_to_float(read_pod<uint16_t>(buf.data(), off)) * s;
        for (uint32_t j = 0; j < dn; ++j) vk[j] = simd::f16_to_float(read_pod<uint16_t>(buf.data(), off));
    }
    auto recon_rows = [&](size_t r0, size_t r1) {
        for (size_t i = r0; i < r1; ++i) {
            float* wr = w_hat.data() + i * dn;
            for (uint32_t k = 0; k < dr; ++k) {
                const float uik = U_all[static_cast<size_t>(k) * dm + i];
                const float* vk = V_all.data() + static_cast<size_t>(k) * dn;
                uint32_t j = 0u;
#if defined(__AVX2__) && defined(__FMA__)
                const __m256 vu = _mm256_set1_ps(uik);
                for (; j + 8u <= dn; j += 8u) {
                    _mm256_storeu_ps(wr + j, _mm256_fmadd_ps(vu, _mm256_loadu_ps(vk + j), _mm256_loadu_ps(wr + j)));
                }
#endif
                for (; j < dn; ++j) wr[j] += uik * vk[j];
            }
        }
    };
    if (tp.num_threads() > 1u && dm >= 64u && static_cast<size_t>(dm) * dn >= 65536u) {
        tp.parallel_for(dm, [&](size_t r0, size_t r1, size_t) { recon_rows(r0, r1); });
    } else {
        recon_rows(0u, dm);
    }
    return w_hat;
}

inline std::vector<float> run_quant_or_prune_baseline(
    const float* w_ref, uint32_t M, uint32_t N, size_t budget_bytes, std::string& mode_out)
{
    const size_t total = static_cast<size_t>(M) * N;
    const size_t b4 = 16u + static_cast<size_t>(M) * 2u + (total * 4u + 7u) / 8u;
    const size_t b2 = 16u + static_cast<size_t>(M) * 2u + (total * 2u + 7u) / 8u;
    const size_t b1 = 16u + static_cast<size_t>(M) * 2u + (total + 7u) / 8u;

    std::vector<uint8_t> buf;
    if (budget_bytes >= b4 || budget_bytes >= b2 || budget_bytes >= b1) {
        const uint32_t bits = (budget_bytes >= b4) ? 4u : ((budget_bytes >= b2) ? 2u : 1u);
        mode_out = (bits == 4u) ? "Unif-4b" : ((bits == 2u) ? "Unif-2b" : "Unif-1b");
        buf.resize((bits == 4u) ? b4 : ((bits == 2u) ? b2 : b1), 0u);
        const uint32_t magic = (bits == 4u) ? 0x34514E55u : ((bits == 2u) ? 0x32514E55u : 0x31514E55u);
        std::memcpy(buf.data() + 0, &magic, 4u); std::memcpy(buf.data() + 4, &M, 4u);
        std::memcpy(buf.data() + 8, &N, 4u);     std::memcpy(buf.data() + 12, &bits, 4u);
        const size_t sc_off = 16u, data_off = 16u + static_cast<size_t>(M) * 2u;
        auto encode_rows = [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) {
                const float* wr = w_ref + r * N;
                float sc = 1e-8f;
                if (bits == 4u) {
                    uint32_t c = 0u;
#if defined(__AVX2__) && defined(__FMA__)
                    const __m256 vsign = _mm256_set1_ps(-0.0f);
                    __m256 vmx = _mm256_set1_ps(sc);
                    for (; c + 8u <= N; c += 8u) {
                        vmx = _mm256_max_ps(vmx, _mm256_andnot_ps(vsign, _mm256_loadu_ps(wr + c)));
                    }
                    sc = hmax256_ps(vmx);
#endif
                    for (; c < N; ++c) sc = std::max(sc, std::abs(wr[c]));
                    sc /= 7.0f;
                } else if (bits == 2u) {
                    const double s2 = static_cast<double>(simd::dot_f32_avx2(wr, wr, N));
                    sc = std::max(static_cast<float>(std::sqrt(s2 / std::max<uint32_t>(1u, N))) * 0.9957f, 1e-8f);
                } else {
                    double a = 0.0;
                    for (uint32_t c = 0; c < N; ++c) a += std::abs(static_cast<double>(wr[c]));
                    sc = static_cast<float>(a / std::max<uint32_t>(1u, N));
                }
                const uint16_t sc16 = simd::float_to_f16(sc);
                std::memcpy(buf.data() + sc_off + r * 2u, &sc16, 2u);
                const float inv = 1.0f / std::max(simd::f16_to_float(sc16), 1e-8f);
                for (uint32_t c = 0; c < N; ++c) {
                    const size_t idx = r * N + c;
                    if (bits == 4u) {
                        const int q = std::clamp(static_cast<int>(std::lrintf(wr[c] * inv)) + 8, 1, 15);
                        buf[data_off + (idx >> 1)] |= static_cast<uint8_t>(static_cast<uint8_t>(q) << ((idx & 1u) << 2));
                    } else if (bits == 2u) {
                        const float vn = wr[c] * inv;
                        const uint8_t q = (vn < -1.0f) ? 0u : ((vn < 0.0f) ? 1u : ((vn < 1.0f) ? 2u : 3u));
                        buf[data_off + (idx >> 2)] |= static_cast<uint8_t>(q << ((idx & 3u) << 1));
                    } else if (wr[c] >= 0.0f) {
                        buf[data_off + (idx >> 3)] |= static_cast<uint8_t>(1u << (idx & 7u));
                    }
                }
            }
        };
        auto& tp = CCXThreadPool::global();
        const bool row_byte_aligned = ((static_cast<size_t>(N) * bits) % 8u == 0u);
        if (row_byte_aligned && tp.num_threads() > 1u && M >= 64u && total >= 65536u) {
            tp.parallel_for(M, [&](size_t r0, size_t r1, size_t) { encode_rows(r0, r1); });
        } else {
            encode_rows(0u, M);
        }
    } else {
        mode_out = "Prune-COO4B";
        constexpr size_t kHdr = 20u;
        const size_t rec_sz = (total <= 0xFFFFFFULL) ? 4u : 5u;
        const size_t k_max = (budget_bytes > kHdr) ? std::min(total, (budget_bytes - kHdr) / rec_sz) : 0u;
        std::vector<uint32_t> idx(total); std::iota(idx.begin(), idx.end(), 0u);
        if (k_max > 0 && k_max < total) {
            std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k_max), idx.end(),
                             [&](uint32_t a, uint32_t b) { return std::abs(w_ref[a]) > std::abs(w_ref[b]); });
        }
        float max_a = 1e-8f; for (size_t i = 0; i < k_max; ++i) max_a = std::max(max_a, std::abs(w_ref[idx[i]]));
        const float sc = max_a / 127.0f, inv = 1.0f / std::max(sc, 1e-12f);
        buf.reserve(kHdr + k_max * rec_sz);
        push_pod<uint32_t>(buf, (rec_sz == 4u) ? 0x344F4F43u : 0x354F4F43u);
        push_pod<uint32_t>(buf, M); push_pod<uint32_t>(buf, N);
        push_pod<uint32_t>(buf, static_cast<uint32_t>(k_max)); push_pod<float>(buf, sc);
        for (size_t i = 0; i < k_max; ++i) {
            const uint32_t p = idx[i];
            const int q = std::clamp(static_cast<int>(std::lrintf(w_ref[p] * inv)), -127, 127);
            if (rec_sz == 4u) push_pod<uint32_t>(buf, (p & 0x00FFFFFFu) | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << 24u));
            else { push_pod<uint32_t>(buf, p); buf.push_back(static_cast<uint8_t>(static_cast<int8_t>(q))); }
        }
    }

    size_t off = 0;
    const uint32_t magic = read_pod<uint32_t>(buf.data(), off);
    const uint32_t dm = read_pod<uint32_t>(buf.data(), off), dn = read_pod<uint32_t>(buf.data(), off);
    const size_t n = static_cast<size_t>(dm) * dn;
    std::vector<float> w_hat(n, 0.0f);
    if (magic == 0x34514E55u || magic == 0x32514E55u || magic == 0x31514E55u) {
        const uint32_t bits = read_pod<uint32_t>(buf.data(), off);
        std::vector<float> sc(dm);
        for (uint32_t r = 0; r < dm; ++r) sc[r] = simd::f16_to_float(read_pod<uint16_t>(buf.data(), off));
        const uint8_t* p = buf.data() + off;
        static constexpr float kL2[4] = {-1.5f, -0.5f, 0.5f, 1.5f};
        auto decode_rows = [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) {
                const float scr = sc[r];
                for (uint32_t c = 0; c < dn; ++c) {
                    const size_t idx = r * dn + c;
                    if (bits == 4u) w_hat[idx] = static_cast<float>(static_cast<int>((p[idx >> 1] >> ((idx & 1u) << 2)) & 0xFu) - 8) * scr;
                    else if (bits == 2u) w_hat[idx] = kL2[(p[idx >> 2] >> ((idx & 3u) << 1)) & 3u] * scr;
                    else w_hat[idx] = (((p[idx >> 3] >> (idx & 7u)) & 1u) != 0u) ? scr : -scr;
                }
            }
        };
        auto& tp = CCXThreadPool::global();
        if (tp.num_threads() > 1u && dm >= 64u && n >= 65536u) {
            tp.parallel_for(dm, [&](size_t r0, size_t r1, size_t) { decode_rows(r0, r1); });
        } else {
            decode_rows(0u, dm);
        }
    } else {
        const uint32_t nnz = read_pod<uint32_t>(buf.data(), off);
        const float sc = read_pod<float>(buf.data(), off);
        for (uint32_t i = 0; i < nnz; ++i) {
            if (magic == 0x344F4F43u) {
                const uint32_t pk = read_pod<uint32_t>(buf.data(), off);
                if ((pk & 0x00FFFFFFu) < n) w_hat[pk & 0x00FFFFFFu] = static_cast<float>(static_cast<int8_t>(pk >> 24u)) * sc;
            } else {
                const uint32_t p = read_pod<uint32_t>(buf.data(), off);
                const int8_t q = static_cast<int8_t>(buf[off++]);
                if (p < n) w_hat[p] = static_cast<float>(q) * sc;
            }
        }
    }
    return w_hat;
}

} // namespace detail

inline bool decode_standard_wire_f32(
    const SstrTocEntryV2& entry, std::span<const uint8_t> wire_bytes, std::vector<float>& w_hat_out)
{
    const auto fmt = static_cast<CompressionFormat>(entry.format);
    if (fmt == CompressionFormat::REAP_DESTRUCTIVE || wire_bytes.empty()) return false;
    const size_t n = static_cast<size_t>(entry.rows) * entry.cols;
    if (fmt == CompressionFormat::RAW_FP32) {
        if (wire_bytes.size() < n * sizeof(float)) return false;
        w_hat_out.resize(n); std::memcpy(w_hat_out.data(), wire_bytes.data(), n * sizeof(float)); return true;
    }
    if (fmt == CompressionFormat::FP16_RAW) {
        if (wire_bytes.size() < n * sizeof(uint16_t)) return false;
        w_hat_out.resize(n);
        const uint8_t* src_b = wire_bytes.data();
        float* dst_f = w_hat_out.data();
        auto decode_f16_range = [&](size_t i0, size_t i1) {
            size_t i = i0;
#if defined(__AVX2__) && defined(__FMA__)
            for (; i + 32u <= i1; i += 32u) {
                _mm256_storeu_ps(dst_f + i + 0u,  simd::unpack_f16x8_avx2(reinterpret_cast<const uint16_t*>(src_b + (i + 0u) * 2u)));
                _mm256_storeu_ps(dst_f + i + 8u,  simd::unpack_f16x8_avx2(reinterpret_cast<const uint16_t*>(src_b + (i + 8u) * 2u)));
                _mm256_storeu_ps(dst_f + i + 16u, simd::unpack_f16x8_avx2(reinterpret_cast<const uint16_t*>(src_b + (i + 16u) * 2u)));
                _mm256_storeu_ps(dst_f + i + 24u, simd::unpack_f16x8_avx2(reinterpret_cast<const uint16_t*>(src_b + (i + 24u) * 2u)));
            }
            for (; i + 8u <= i1; i += 8u) {
                _mm256_storeu_ps(dst_f + i, simd::unpack_f16x8_avx2(reinterpret_cast<const uint16_t*>(src_b + i * 2u)));
            }
#endif
            for (; i < i1; ++i) {
                uint16_t h = 0u;
                std::memcpy(&h, src_b + i * 2u, 2u);
                dst_f[i] = simd::f16_to_float(h);
            }
        };
        auto& tp = CCXThreadPool::global();
        if (n >= 65536u && tp.num_threads() > 1u) {
            tp.parallel_for(n, [&](size_t i0, size_t i1, size_t) { decode_f16_range(i0, i1); });
        } else {
            decode_f16_range(0u, n);
        }
        return true;
    }
    if (fmt == CompressionFormat::MXFP4_E2M1_UE8M0 &&
        wire_bytes.size() >= 16u && std::memcmp(wire_bytes.data(), "MXF4", 4u) == 0) {
        uint32_t wm = 0u, wn = 0u, sn = 0u;
        std::memcpy(&wm, wire_bytes.data() + 4u, 4u);
        std::memcpy(&wn, wire_bytes.data() + 8u, 4u);
        std::memcpy(&sn, wire_bytes.data() + 12u, 4u);
        const size_t packed_row = (static_cast<size_t>(entry.cols) + 1u) / 2u;
        const size_t raw_len = static_cast<size_t>(entry.rows) * packed_row;
        if (wm != entry.rows || wn != entry.cols || 16u + raw_len + sn > wire_bytes.size()) return false;
        const auto& kE2M1 = spectral::kernels::MXFP4_E2M1_TABLE;
        const uint8_t* raw_p = wire_bytes.data() + 16u;
        const uint8_t* sc_p  = raw_p + raw_len;
        const size_t sc_cols = (static_cast<size_t>(entry.cols) + 31u) / 32u;
        w_hat_out.resize(n);
        float* dst_base = w_hat_out.data();
        auto decode_rows = [&](size_t r0, size_t r1) {
            alignas(32) float blk_w[32];
            for (size_t r = r0; r < r1; ++r) {
                const uint8_t* wr = raw_p + r * packed_row;
                float* dst = dst_base + r * entry.cols;
                const size_t sbase = r * sc_cols;
                for (size_t b = 0u; b < sc_cols; ++b) {
                    const size_t c0 = b * 32u;
                    const size_t c1 = std::min<size_t>(entry.cols, c0 + 32u);
                    const size_t si = sbase + b;
                    const float sc_raw = (si < sn) ? ops::RawDenseLinearOp::decode_e8m0(sc_p[si]) : 1.0f;
                    const float sc = std::isfinite(sc_raw) ? sc_raw : 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
                    if (c1 - c0 == 32u) {
                        const uint8_t* wb = wr + (c0 >> 1u);
                        for (size_t i = 0u; i < 16u; ++i) {
                            const uint8_t byte_v = wb[i];
                            blk_w[2u * i + 0u] = kE2M1[byte_v & 0x0Fu];
                            blk_w[2u * i + 1u] = kE2M1[(byte_v >> 4u) & 0x0Fu];
                        }
                        const __m256 vsc = _mm256_set1_ps(sc);
                        _mm256_storeu_ps(dst + c0 + 0u,  _mm256_mul_ps(_mm256_load_ps(blk_w + 0u),  vsc));
                        _mm256_storeu_ps(dst + c0 + 8u,  _mm256_mul_ps(_mm256_load_ps(blk_w + 8u),  vsc));
                        _mm256_storeu_ps(dst + c0 + 16u, _mm256_mul_ps(_mm256_load_ps(blk_w + 16u), vsc));
                        _mm256_storeu_ps(dst + c0 + 24u, _mm256_mul_ps(_mm256_load_ps(blk_w + 24u), vsc));
                        continue;
                    }
#endif
                    (void)blk_w;
                    for (size_t c = c0; c < c1; ++c) {
                        const uint8_t byte_v = wr[c >> 1u];
                        const uint8_t nib = (c & 1u) ? ((byte_v >> 4u) & 0x0Fu) : (byte_v & 0x0Fu);
                        dst[c] = kE2M1[nib] * sc;
                    }
                }
            }
        };
        auto& tp = CCXThreadPool::global();
        if (entry.rows >= 64u && n >= 65536u && tp.num_threads() > 1u) {
            tp.parallel_for(entry.rows, [&](size_t r0, size_t r1, size_t) { decode_rows(r0, r1); });
        } else {
            decode_rows(0u, entry.rows);
        }
        return true;
    }
    if (fmt == CompressionFormat::FP8_E4M3_UE8M0 &&
        wire_bytes.size() >= 16u && std::memcmp(wire_bytes.data(), "FP8M", 4u) == 0) {
        uint32_t wm = 0u, wn = 0u, sn = 0u;
        std::memcpy(&wm, wire_bytes.data() + 4u, 4u);
        std::memcpy(&wn, wire_bytes.data() + 8u, 4u);
        std::memcpy(&sn, wire_bytes.data() + 12u, 4u);
        if (wm != entry.rows || wn != entry.cols || 16u + n + sn > wire_bytes.size()) return false;
        const uint8_t* raw_p = wire_bytes.data() + 16u;
        const uint8_t* sc_p  = raw_p + n;
        const size_t sc_cols = (static_cast<size_t>(entry.cols) + 31u) / 32u;
        w_hat_out.resize(n);
        float* dst_base = w_hat_out.data();
        auto decode_rows = [&](size_t r0, size_t r1) {
            alignas(32) float blk_w[32];
            for (size_t r = r0; r < r1; ++r) {
                const uint8_t* wr = raw_p + r * entry.cols;
                float* dst = dst_base + r * entry.cols;
                const size_t sbase = (r / 32u) * sc_cols;
                for (size_t b = 0u; b < sc_cols; ++b) {
                    const size_t c0 = b * 32u;
                    const size_t c1 = std::min<size_t>(entry.cols, c0 + 32u);
                    const size_t si = sbase + b;
                    const float sc = (si < sn) ? ops::RawDenseLinearOp::decode_e8m0(sc_p[si]) : 1.0f;
#if defined(__AVX2__) && defined(__FMA__)
                    if (c1 - c0 == 32u) {
                        for (size_t i = 0u; i < 32u; ++i) {
                            blk_w[i] = ops::RawDenseLinearOp::decode_e4m3(wr[c0 + i]);
                        }
                        const __m256 vsc = _mm256_set1_ps(sc);
                        _mm256_storeu_ps(dst + c0 + 0u,  _mm256_mul_ps(_mm256_load_ps(blk_w + 0u),  vsc));
                        _mm256_storeu_ps(dst + c0 + 8u,  _mm256_mul_ps(_mm256_load_ps(blk_w + 8u),  vsc));
                        _mm256_storeu_ps(dst + c0 + 16u, _mm256_mul_ps(_mm256_load_ps(blk_w + 16u), vsc));
                        _mm256_storeu_ps(dst + c0 + 24u, _mm256_mul_ps(_mm256_load_ps(blk_w + 24u), vsc));
                        continue;
                    }
#endif
                    (void)blk_w;
                    for (size_t c = c0; c < c1; ++c) {
                        dst[c] = ops::RawDenseLinearOp::decode_e4m3(wr[c]) * sc;
                    }
                }
            }
        };
        auto& tp = CCXThreadPool::global();
        if (entry.rows >= 64u && n >= 65536u && tp.num_threads() > 1u) {
            tp.parallel_for(entry.rows, [&](size_t r0, size_t r1, size_t) { decode_rows(r0, r1); });
        } else {
            decode_rows(0u, entry.rows);
        }
        return true;
    }
    return false;
}

class HonestAuditor {
public:
    // ------------------------------------------------------------------------
    // Zero-Full-Dequant Row-Striped Streaming Audit Path (Phase 2.2)
    // Never allocates full W_ref (2.65 GB) or calls op.dequantize_matrix() (2.65 GB).
    // Computes Y_hat directly via fast compressed AVX2 GEMV and streams W_ref / W_hat
    // in bounded row strips (default 4096 rows, keeping peak audit RAM < 200 MiB).
    // ------------------------------------------------------------------------
    static AuditTensorOutput audit_tensor_streaming(
        const SstrContainerReader& reader, size_t entry_idx,
        const RowSliceFn& row_slice_provider,
        const float* x_test, size_t t_test,
        size_t chunk_rows = kStreamingAuditChunkRows,
        bool compute_canonical_hashes = true,
        bool is_gaussian_control = false,
        bool* ref_missing_out = nullptr)
    {
        AuditTensorOutput out{};
        if (ref_missing_out) *ref_missing_out = false;
        if (entry_idx >= reader.entries().size() || !row_slice_provider) return out;
        const auto& e = reader.entries()[entry_idx];
        const std::string& tname = reader.entry_name(entry_idx);
        const auto fmt = static_cast<CompressionFormat>(e.format);
        out.metrics.codec_name = compression_format_name(fmt);
        out.metrics.byte_receipt.codec_name = out.metrics.codec_name;
        if (fmt == CompressionFormat::REAP_DESTRUCTIVE || e.wire_bytes == 0u) {
            out.reap_flagged = true;
            return out;
        }
        const size_t M = e.rows;
        const size_t N = e.cols;
        const size_t n = M * N;
        if (M == 0u || N == 0u) return out;

        const std::span<const uint8_t> wire = reader.tensor_span(e);
        if (wire.size() != e.wire_bytes || !reader.verify_entry_crc32c_streaming(e)) return out;
        out.integrity_ok = true;

        // Deserialize compressed operator directly without full-matrix dequantization
        bool is_qaw1 = false;
        bool is_raw_fp32 = false;
        bool is_fp16_raw = false;
        bool is_mxf4 = false;
        bool is_fp8m = false;
        bool is_zvc1 = false;
        const uint8_t* raw_wire_ptr = nullptr;
        const uint8_t* scale_wire_ptr = nullptr;
        size_t scale_wire_len = 0u;
        ops::QawLinearOp qaw_op;
        ops::ZVocabOp    zvc_op;

        if (fmt == CompressionFormat::RAW_FP32 && wire.size() >= n * sizeof(float)) {
            is_raw_fp32 = true;
        } else if (fmt == CompressionFormat::FP16_RAW && wire.size() >= n * sizeof(uint16_t)) {
            is_fp16_raw = true;
        } else if ((fmt == CompressionFormat::MXFP4_E2M1_UE8M0 ||
                    (wire.size() >= 16u && std::memcmp(wire.data(), "MXF4", 4u) == 0)) &&
                   wire.size() >= 16u && std::memcmp(wire.data(), "MXF4", 4u) == 0) {
            uint32_t wm = 0u, wn = 0u, sn = 0u;
            std::memcpy(&wm, wire.data() + 4u, 4u);
            std::memcpy(&wn, wire.data() + 8u, 4u);
            std::memcpy(&sn, wire.data() + 12u, 4u);
            const size_t packed_row = (N + 1u) / 2u;
            const size_t raw_len = M * packed_row;
            if (wm == e.rows && wn == e.cols && 16u + raw_len + static_cast<size_t>(sn) <= wire.size()) {
                raw_wire_ptr   = wire.data() + 16u;
                scale_wire_ptr = raw_wire_ptr + raw_len;
                scale_wire_len = static_cast<size_t>(sn);
                is_mxf4        = true;
            }
        } else if ((fmt == CompressionFormat::FP8_E4M3_UE8M0 ||
                    (wire.size() >= 16u && std::memcmp(wire.data(), "FP8M", 4u) == 0)) &&
                   wire.size() >= 16u && std::memcmp(wire.data(), "FP8M", 4u) == 0) {
            uint32_t wm = 0u, wn = 0u, sn = 0u;
            std::memcpy(&wm, wire.data() + 4u, 4u);
            std::memcpy(&wn, wire.data() + 8u, 4u);
            std::memcpy(&sn, wire.data() + 12u, 4u);
            if (wm == e.rows && wn == e.cols && 16u + n + static_cast<size_t>(sn) <= wire.size()) {
                raw_wire_ptr   = wire.data() + 16u;
                scale_wire_ptr = raw_wire_ptr + n;
                scale_wire_len = static_cast<size_t>(sn);
                is_fp8m        = true;
            }
        } else if (fmt == CompressionFormat::ZVOCAB_ZIPF_V15 ||
                   (wire.size() >= 32u && std::memcmp(wire.data(), "ZVC1", 4u) == 0)) {
            if (zvc_op.deserialize(wire.data(), wire.size()) &&
                zvc_op.rows == e.rows && zvc_op.cols == e.cols) {
                is_zvc1 = true;
            }
        } else if (detail::is_qaw1_wire(wire)) {
            if (qaw_op.deserialize(wire.data(), wire.size(), e.native_bytes) &&
                qaw_op.rows() == e.rows && qaw_op.cols() == e.cols) {
                is_qaw1 = true;
            }
        }
        if (!is_qaw1 && !is_raw_fp32 && !is_fp16_raw && !is_mxf4 && !is_fp8m && !is_zvc1) return out;
        out.decode_ok = true;

        out.metrics.byte_receipt.reported_bytes   = wire.size();
        out.metrics.byte_receipt.wire_bytes       = e.wire_bytes;
        out.metrics.byte_receipt.raw_fp16_bytes   = (e.raw_fp16_bytes > 0u) ? e.raw_fp16_bytes : (static_cast<uint64_t>(n) * 2ULL);
        out.metrics.byte_receipt.raw_native_bytes = (e.native_bytes > 0u) ? e.native_bytes : out.metrics.byte_receipt.raw_fp16_bytes;

        const bool eval_oos = (x_test != nullptr && t_test > 0u);
        // For huge vocab tables (M > 32768), cap streaming OOS test batch to 32 tokens
        // so y_ref + y_hat stays <= 32 MiB instead of 128+ MiB!
        const size_t eval_t_test = (eval_oos && M > 32768u) ? std::min<size_t>(t_test, 32u) : t_test;
        std::vector<float> y_ref;
        std::vector<float> y_hat;
        if (eval_oos) {
            y_ref.resize(eval_t_test * M, 0.0f);
            y_hat.resize(eval_t_test * M, 0.0f);
            if (is_qaw1) {
                // Direct compressed AVX2 GEMV: Y_hat = op.forward(X_test)
                const size_t scr_dim = std::max(M, N);
                const size_t arena_floats = N + M + static_cast<size_t>(qaw_op.header.rank) + 2u * scr_dim + 256u;
                AlignedBumpArena arena(std::max<size_t>(131072u, arena_floats * sizeof(float)));
                for (size_t t = 0u; t < eval_t_test; ++t) {
                    arena.reset();
                    qaw_op.gemv_avx2(x_test + t * N, y_hat.data() + t * M, &arena);
                }
            } else if (is_zvc1) {
                for (size_t t = 0u; t < eval_t_test; ++t) {
                    zvc_op.gemv_avx2(x_test + t * N, y_hat.data() + t * M, nullptr);
                }
            }
        }

        // Choose bounded row-strip height so peak working RAM stays <= 96 MiB
        size_t strip_rows = std::clamp<size_t>((chunk_rows > 0u) ? chunk_rows : kStreamingAuditChunkRows, 1u, M);
        const size_t y_bytes = (y_ref.size() + y_hat.size()) * sizeof(float);
        constexpr size_t kTargetWorkBytes = 80ULL * 1024ULL * 1024ULL;
        const size_t avail_strip_bytes = (kTargetWorkBytes > y_bytes) ? (kTargetWorkBytes - y_bytes) : (16ULL * 1024ULL * 1024ULL);
        const size_t bytes_per_row_pair = 2u * N * sizeof(float);
        if (bytes_per_row_pair > 0u && strip_rows * bytes_per_row_pair > avail_strip_bytes) {
            const size_t capped = std::max<size_t>(256u, (avail_strip_bytes / bytes_per_row_pair) & ~size_t(63u));
            strip_rows = std::min(strip_rows, std::min(M, capped));
        }

        std::vector<float> w_ref_chunk(strip_rows * N);
        std::vector<float> w_hat_chunk(strip_rows * N);

        // Skip redundant single-threaded software SHA-256 over >32M-elem dequantized FP32 streams
        // (~60s overhead on 129280x5120 embed/head); archive wire bytes are ALREADY hardware-CRC32C
        // + canonical SHA-256 Merkle verified, and full streaming W_cos/SNR/OOS_cos/OOS_KL remain exact!
        constexpr size_t kStreamingHashMaxElems = 32ULL * 1024ULL * 1024ULL;
        const bool do_stream_hash = compute_canonical_hashes && (n <= kStreamingHashMaxElems);
        detail::StreamingCanonicalF32Hasher ref_hasher;
        detail::StreamingCanonicalF32Hasher hat_hasher;
        if (do_stream_hash) {
            ref_hasher.init("spectral.audit.ref.v12", static_cast<uint64_t>(n));
            hat_hasher.init("spectral.audit.hat.v12", static_cast<uint64_t>(n));
        }

        detail::WeightMetricAccum w_accum{};
        bool all_w_hat_decoded = true;
        auto& tp = CCXThreadPool::global();

        for (size_t row_lo = 0u; row_lo < M; row_lo += strip_rows) {
            const size_t row_hi = std::min(M, row_lo + strip_rows);
            const size_t srows  = row_hi - row_lo;
            const size_t scount = srows * N;

            if (!row_slice_provider(tname, row_lo, row_hi, w_ref_chunk.data())) {
                if (row_lo == 0u && ref_missing_out) *ref_missing_out = true;
                out.decode_ok = false;
                return out;
            }

            bool strip_has_w_hat = false;
            if (is_qaw1) {
                strip_has_w_hat = detail::try_decode_qaw_rows(
                    qaw_op, static_cast<uint32_t>(row_lo), static_cast<uint32_t>(row_hi), w_hat_chunk.data());
            } else if (is_zvc1) {
                float* dst_base = w_hat_chunk.data();
                if (srows >= 64u && tp.num_threads() > 1u) {
                    tp.parallel_for(srows, [&](size_t lr0, size_t lr1, size_t) {
                        for (size_t lr = lr0; lr < lr1; ++lr) {
                            zvc_op.decode_row_avx2(static_cast<uint32_t>(row_lo + lr), dst_base + lr * N);
                        }
                    });
                } else {
                    for (size_t lr = 0u; lr < srows; ++lr) {
                        zvc_op.decode_row_avx2(static_cast<uint32_t>(row_lo + lr), dst_base + lr * N);
                    }
                }
                strip_has_w_hat = true;
            } else if (is_raw_fp32) {
                std::memcpy(w_hat_chunk.data(),
                            wire.data() + row_lo * N * sizeof(float),
                            scount * sizeof(float));
                strip_has_w_hat = true;
            } else if (is_fp16_raw) {
                const uint8_t* src_b = wire.data() + row_lo * N * sizeof(uint16_t);
                float* dst_f = w_hat_chunk.data();
                auto decode_f16_range = [&](size_t i0, size_t i1) {
                    size_t i = i0;
#if defined(__AVX2__) && defined(__FMA__)
                    for (; i + 32u <= i1; i += 32u) {
                        _mm256_storeu_ps(dst_f + i + 0u,  simd::unpack_f16x8_avx2(reinterpret_cast<const uint16_t*>(src_b + (i + 0u) * 2u)));
                        _mm256_storeu_ps(dst_f + i + 8u,  simd::unpack_f16x8_avx2(reinterpret_cast<const uint16_t*>(src_b + (i + 8u) * 2u)));
                        _mm256_storeu_ps(dst_f + i + 16u, simd::unpack_f16x8_avx2(reinterpret_cast<const uint16_t*>(src_b + (i + 16u) * 2u)));
                        _mm256_storeu_ps(dst_f + i + 24u, simd::unpack_f16x8_avx2(reinterpret_cast<const uint16_t*>(src_b + (i + 24u) * 2u)));
                    }
                    for (; i + 8u <= i1; i += 8u) {
                        _mm256_storeu_ps(dst_f + i, simd::unpack_f16x8_avx2(reinterpret_cast<const uint16_t*>(src_b + i * 2u)));
                    }
#endif
                    for (; i < i1; ++i) {
                        uint16_t h16 = 0u;
                        std::memcpy(&h16, src_b + i * 2u, 2u);
                        dst_f[i] = simd::f16_to_float(h16);
                    }
                };
                if (scount >= 65536u && tp.num_threads() > 1u) {
                    tp.parallel_for(scount, [&](size_t i0, size_t i1, size_t) { decode_f16_range(i0, i1); });
                } else {
                    decode_f16_range(0u, scount);
                }
                strip_has_w_hat = true;
            } else if (is_mxf4) {
                const auto& kE2M1 = spectral::kernels::MXFP4_E2M1_TABLE;
                const size_t packed_row = (N + 1u) / 2u;
                const size_t sc_cols = (N + 31u) / 32u;
                float* dst_base = w_hat_chunk.data();
                auto decode_mxf4_rows = [&](size_t lr0, size_t lr1) {
                    alignas(32) float blk_w[32];
                    for (size_t lr = lr0; lr < lr1; ++lr) {
                        const size_t gr = row_lo + lr;
                        const uint8_t* wr = raw_wire_ptr + gr * packed_row;
                        const size_t sbase = gr * sc_cols;
                        float* dst = dst_base + lr * N;
                        for (size_t b = 0u; b < sc_cols; ++b) {
                            const size_t c0 = b * 32u;
                            const size_t c1 = std::min<size_t>(N, c0 + 32u);
                            const size_t si = sbase + b;
                            const float sc_raw = (si < scale_wire_len)
                                ? ops::RawDenseLinearOp::decode_e8m0(scale_wire_ptr[si]) : 1.0f;
                            const float sc = std::isfinite(sc_raw) ? sc_raw : 0.0f;
                            if (c1 - c0 == 32u) {
                                const uint8_t* wb = wr + (c0 >> 1u);
                                for (size_t i = 0u; i < 16u; ++i) {
                                    const uint8_t byte_v = wb[i];
                                    blk_w[2u * i + 0u] = kE2M1[byte_v & 0x0Fu];
                                    blk_w[2u * i + 1u] = kE2M1[(byte_v >> 4u) & 0x0Fu];
                                }
                                const __m256 vsc = _mm256_set1_ps(sc);
                                _mm256_storeu_ps(dst + c0 + 0u,  _mm256_mul_ps(_mm256_load_ps(blk_w + 0u),  vsc));
                                _mm256_storeu_ps(dst + c0 + 8u,  _mm256_mul_ps(_mm256_load_ps(blk_w + 8u),  vsc));
                                _mm256_storeu_ps(dst + c0 + 16u, _mm256_mul_ps(_mm256_load_ps(blk_w + 16u), vsc));
                                _mm256_storeu_ps(dst + c0 + 24u, _mm256_mul_ps(_mm256_load_ps(blk_w + 24u), vsc));
                            } else {
                                for (size_t c = c0; c < c1; ++c) {
                                    const uint8_t byte_v = wr[c >> 1u];
                                    const uint8_t nib = (c & 1u) ? ((byte_v >> 4u) & 0x0Fu) : (byte_v & 0x0Fu);
                                    dst[c] = kE2M1[nib] * sc;
                                }
                            }
                        }
                    }
                };
                if (srows >= 64u && scount >= 65536u && tp.num_threads() > 1u) {
                    tp.parallel_for(srows, [&](size_t lr0, size_t lr1, size_t) { decode_mxf4_rows(lr0, lr1); });
                } else {
                    decode_mxf4_rows(0u, srows);
                }
                strip_has_w_hat = true;
            } else if (is_fp8m) {
                const size_t sc_cols = (N + 31u) / 32u;
                float* dst_base = w_hat_chunk.data();
                auto decode_fp8m_rows = [&](size_t lr0, size_t lr1) {
                    alignas(32) float blk_w[32];
                    for (size_t lr = lr0; lr < lr1; ++lr) {
                        const size_t gr = row_lo + lr;
                        const uint8_t* wr = raw_wire_ptr + gr * N;
                        const size_t sbase = (gr / 32u) * sc_cols;
                        float* dst = dst_base + lr * N;
                        for (size_t b = 0u; b < sc_cols; ++b) {
                            const size_t c0 = b * 32u;
                            const size_t c1 = std::min<size_t>(N, c0 + 32u);
                            const size_t si = sbase + b;
                            const float sc = (si < scale_wire_len)
                                ? ops::RawDenseLinearOp::decode_e8m0(scale_wire_ptr[si]) : 1.0f;
                            if (c1 - c0 == 32u) {
                                for (size_t i = 0u; i < 32u; ++i) {
                                    blk_w[i] = ops::RawDenseLinearOp::decode_e4m3(wr[c0 + i]);
                                }
                                const __m256 vsc = _mm256_set1_ps(sc);
                                _mm256_storeu_ps(dst + c0 + 0u,  _mm256_mul_ps(_mm256_load_ps(blk_w + 0u),  vsc));
                                _mm256_storeu_ps(dst + c0 + 8u,  _mm256_mul_ps(_mm256_load_ps(blk_w + 8u),  vsc));
                                _mm256_storeu_ps(dst + c0 + 16u, _mm256_mul_ps(_mm256_load_ps(blk_w + 16u), vsc));
                                _mm256_storeu_ps(dst + c0 + 24u, _mm256_mul_ps(_mm256_load_ps(blk_w + 24u), vsc));
                            } else {
                                for (size_t c = c0; c < c1; ++c) {
                                    dst[c] = ops::RawDenseLinearOp::decode_e4m3(wr[c]) * sc;
                                }
                            }
                        }
                    }
                };
                if (srows >= 64u && scount >= 65536u && tp.num_threads() > 1u) {
                    tp.parallel_for(srows, [&](size_t lr0, size_t lr1, size_t) { decode_fp8m_rows(lr0, lr1); });
                } else {
                    decode_fp8m_rows(0u, srows);
                }
                strip_has_w_hat = true;
            }

            if (strip_has_w_hat) {
                if (do_stream_hash) {
                    if (tp.num_threads() > 1u && scount >= 65536u) {
                        tp.parallel_for(2u, [&](size_t j0, size_t j1, size_t) {
                            for (size_t j = j0; j < j1; ++j) {
                                if (j == 0u) ref_hasher.update(w_ref_chunk.data(), scount);
                                else         hat_hasher.update(w_hat_chunk.data(), scount);
                            }
                        });
                    } else {
                        ref_hasher.update(w_ref_chunk.data(), scount);
                        hat_hasher.update(w_hat_chunk.data(), scount);
                    }
                }
                detail::accumulate_w_metrics_strip(w_ref_chunk.data(), w_hat_chunk.data(), scount, w_accum);
            } else {
                if (do_stream_hash) {
                    ref_hasher.update(w_ref_chunk.data(), scount);
                }
                all_w_hat_decoded = false;
            }

            if (eval_oos) {
                float* const y_ref_p = y_ref.data();
                float* const y_hat_p = y_hat.data();
                const float* const wr_base = w_ref_chunk.data();
                const float* const wh_base = w_hat_chunk.data();
                const bool need_yhat_strip = (!is_qaw1 && !is_zvc1 && strip_has_w_hat);

                auto run_rows = [&](size_t lr0, size_t lr1) {
                    detail::gemm_4row_range_avx2(wr_base, x_test, y_ref_p, lr0, lr1, row_lo, M, N, eval_t_test);
                    if (need_yhat_strip) {
                        detail::gemm_4row_range_avx2(wh_base, x_test, y_hat_p, lr0, lr1, row_lo, M, N, eval_t_test);
                    }
                };
                if (srows >= 32u && scount >= 32768u && tp.num_threads() > 1u) {
                    tp.parallel_for(srows, [&](size_t lr0, size_t lr1, size_t) { run_rows(lr0, lr1); });
                } else {
                    run_rows(0u, srows);
                }
            }

            // Evict consumed strip pages from the mmap'd .sstr entry so RssFile stays bounded (< 32 MiB)
            if (e.wire_bytes >= 16ULL * 1024ULL * 1024ULL) {
                if (is_mxf4) {
                    const size_t packed_row = (N + 1u) / 2u;
                    reader.evict_file_range(static_cast<size_t>(e.data_offset) + 16u + row_lo * packed_row,
                                            srows * packed_row);
                } else if (is_fp8m) {
                    reader.evict_file_range(static_cast<size_t>(e.data_offset) + 16u + row_lo * N, scount);
                } else if (is_raw_fp32) {
                    reader.evict_file_range(static_cast<size_t>(e.data_offset) + row_lo * N * sizeof(float),
                                            scount * sizeof(float));
                } else if (is_fp16_raw) {
                    reader.evict_file_range(static_cast<size_t>(e.data_offset) + row_lo * N * sizeof(uint16_t),
                                            scount * sizeof(uint16_t));
                }
            }
        }
        if (e.wire_bytes >= 16ULL * 1024ULL * 1024ULL) {
            reader.evict_entry_pages(e);
        }

        double max_abs_err = 0.0;
        if (all_w_hat_decoded) {
            detail::finalize_w_metrics(w_accum, out.metrics.w_cos, out.metrics.snr_w_db, out.rel_mse_w, max_abs_err);
        }
        if (eval_oos) {
            const bool compute_kl = !ArchiveAuditReport::is_embed_tensor(tname);
            detail::eval_oos_y_from_outputs(y_ref.data(), y_hat.data(), M, eval_t_test,
                                            out.metrics.oos_cos, out.metrics.oos_snr_db, out.metrics.oos_kl,
                                            &out.rel_mse_oos, compute_kl);
        }
        out.metrics.evaluate_gates(e.rows, e.cols, is_gaussian_control);

        if (do_stream_hash) {
            out.loss_receipt.source_digest = ref_hasher.finalize();
            out.loss_receipt.output_digest = all_w_hat_decoded
                ? hat_hasher.finalize()
                : tesseract::Sha256::hash_typed("spectral.audit.wire.v12", wire);
        } else if (compute_canonical_hashes) {
            out.loss_receipt.output_digest = tesseract::Sha256::hash_typed("spectral.audit.wire.v12", wire);
        }
        out.loss_receipt.codec_id      = e.format;
        out.loss_receipt.codec_version = 12;
        out.loss_receipt.effective_bpw = static_cast<float>(out.metrics.effective_bpw);
        out.loss_receipt.snr_db        = static_cast<float>(out.metrics.snr_w_db);
        out.loss_receipt.w_cos         = static_cast<float>(out.metrics.w_cos);
        out.loss_receipt.max_abs_err   = static_cast<float>(max_abs_err);
        out.loss_receipt.payload_bytes = e.wire_bytes;
        return out;
    }

    static AuditTensorOutput audit_tensor(
        const SstrContainerReader& reader, size_t entry_idx, const float* w_ref,
        const float* x_test, size_t t_test, const WireDecodeFn& custom_decode = {},
        bool compute_ks3_baselines = true, bool is_gaussian_control = false)
    {
        AuditTensorOutput out{};
        if (entry_idx >= reader.entries().size() || !w_ref) return out;
        const auto& e = reader.entries()[entry_idx];
        const auto fmt = static_cast<CompressionFormat>(e.format);
        out.metrics.codec_name = compression_format_name(fmt);
        out.metrics.byte_receipt.codec_name = out.metrics.codec_name;
        if (fmt == CompressionFormat::REAP_DESTRUCTIVE || e.wire_bytes == 0) { out.reap_flagged = true; return out; }

        const std::span<const uint8_t> wire = reader.tensor_span(e);
        if (wire.size() != e.wire_bytes || !reader.verify_entry_crc32c_streaming(e)) return out;
        out.integrity_ok = true;

        const size_t n = static_cast<size_t>(e.rows) * e.cols;
        std::vector<float> w_hat;
        ops::QawLinearOp qaw_op;
        bool has_qaw_op = false;
        bool decoded = false;

        // Fast QAW1 path: deserialize once, compute Y_hat directly via AVX2 GEMV
        if (detail::is_qaw1_wire(wire) &&
            qaw_op.deserialize(wire.data(), wire.size(), e.native_bytes) &&
            qaw_op.rows() == e.rows && qaw_op.cols() == e.cols) {
            has_qaw_op = true;
            w_hat = qaw_op.dequantize_matrix();
            decoded = (w_hat.size() == n);
        }
        if (!decoded) {
            decoded = custom_decode ? custom_decode(e, wire, w_hat) : false;
        }
        if (!decoded) decoded = decode_standard_wire_f32(e, wire, w_hat);
        if (!decoded || w_hat.size() != n) return out;
        out.decode_ok = true;

        out.metrics.byte_receipt.reported_bytes   = wire.size();
        out.metrics.byte_receipt.wire_bytes       = e.wire_bytes;
        out.metrics.byte_receipt.raw_fp16_bytes   = (e.raw_fp16_bytes > 0) ? e.raw_fp16_bytes : (static_cast<uint64_t>(n) * 2ULL);
        out.metrics.byte_receipt.raw_native_bytes = (e.native_bytes > 0) ? e.native_bytes : out.metrics.byte_receipt.raw_fp16_bytes;

        detail::WeightMetricAccum w_accum{};
        detail::accumulate_w_metrics_strip(w_ref, w_hat.data(), n, w_accum);
        double max_abs_err = 0.0;
        detail::finalize_w_metrics(w_accum, out.metrics.w_cos, out.metrics.snr_w_db, out.rel_mse_w, max_abs_err);

        if (x_test && t_test > 0) {
            std::vector<float> y_ref_cache;
            std::vector<float>* y_ref_cache_ptr = compute_ks3_baselines ? &y_ref_cache : nullptr;
            if (has_qaw_op) {
                std::vector<float> y_hat(t_test * e.rows, 0.0f);
                const size_t scr_dim = std::max<size_t>(e.rows, e.cols);
                const size_t arena_floats = static_cast<size_t>(e.cols) + e.rows + qaw_op.header.rank + 2u * scr_dim + 256u;
                AlignedBumpArena arena(std::max<size_t>(131072u, arena_floats * sizeof(float)));
                for (size_t t = 0u; t < t_test; ++t) {
                    arena.reset();
                    qaw_op.gemv_avx2(x_test + t * e.cols, y_hat.data() + t * e.rows, &arena);
                }
                detail::eval_oos_y_direct_yhat(w_ref, y_hat.data(), x_test, e.rows, e.cols, t_test,
                                               out.metrics.oos_cos, out.metrics.oos_snr_db, out.metrics.oos_kl,
                                               &out.rel_mse_oos, y_ref_cache_ptr);
            } else {
                detail::eval_oos_y(w_ref, w_hat.data(), x_test, e.rows, e.cols, t_test,
                                   out.metrics.oos_cos, out.metrics.oos_snr_db, out.metrics.oos_kl,
                                   &out.rel_mse_oos, y_ref_cache_ptr);
            }
            if (ArchiveAuditReport::is_embed_tensor(reader.entry_name(entry_idx))) {
                out.metrics.oos_kl = 0.0;
            }
            if (compute_ks3_baselines) {
                const auto w_svd = detail::run_fp16_svd_baseline(w_ref, e.rows, e.cols, static_cast<size_t>(e.wire_bytes), out.svd_rank_used);
                double c1 = 0.0, kl1 = 0.0;
                detail::eval_oos_y_given_yref(y_ref_cache.data(), w_svd.data(), x_test, e.rows, e.cols, t_test,
                                              c1, out.metrics.svd_baseline_oos_snr_db, kl1, nullptr, false);
                const auto w_unif = detail::run_quant_or_prune_baseline(w_ref, e.rows, e.cols, static_cast<size_t>(e.wire_bytes), out.quant_baseline_mode);
                double c2 = 0.0, kl2 = 0.0;
                detail::eval_oos_y_given_yref(y_ref_cache.data(), w_unif.data(), x_test, e.rows, e.cols, t_test,
                                              c2, out.metrics.quant_baseline_oos_snr_db, kl2, nullptr, false);
            }
        }
        out.metrics.evaluate_gates(e.rows, e.cols, is_gaussian_control);

        {
            auto& tp = CCXThreadPool::global();
            if (tp.num_threads() > 1u && n >= 65536u) {
                tp.parallel_for(2u, [&](size_t j0, size_t j1, size_t) {
                    for (size_t j = j0; j < j1; ++j) {
                        if (j == 0u) {
                            out.loss_receipt.source_digest = detail::StreamingCanonicalF32Hasher::hash_span("spectral.audit.ref.v12", w_ref, n);
                        } else {
                            out.loss_receipt.output_digest = detail::StreamingCanonicalF32Hasher::hash_span("spectral.audit.hat.v12", w_hat.data(), n);
                        }
                    }
                });
            } else {
                out.loss_receipt.source_digest = detail::StreamingCanonicalF32Hasher::hash_span("spectral.audit.ref.v12", w_ref, n);
                out.loss_receipt.output_digest = detail::StreamingCanonicalF32Hasher::hash_span("spectral.audit.hat.v12", w_hat.data(), n);
            }
        }
        out.loss_receipt.codec_id      = e.format; out.loss_receipt.codec_version = 12;
        out.loss_receipt.effective_bpw = static_cast<float>(out.metrics.effective_bpw);
        out.loss_receipt.snr_db        = static_cast<float>(out.metrics.snr_w_db);
        out.loss_receipt.w_cos         = static_cast<float>(out.metrics.w_cos);
        out.loss_receipt.max_abs_err   = static_cast<float>(max_abs_err);
        out.loss_receipt.payload_bytes = e.wire_bytes;
        return out;
    }

    static AuditTensorOutput audit_tensor(
        const SstrContainerReader& reader, size_t entry_idx, const float* w_ref,
        const AuditConfig& cfg, const WireDecodeFn& custom_decode = {},
        bool is_gaussian_control = false)
    {
        const float* x_ptr = nullptr;
        size_t t_cnt = 0u;
        bool real_oos = false;
        if (entry_idx < reader.entries().size() && cfg.opt_x_test != nullptr && cfg.opt_t_test > 0u) {
            const auto& e = reader.entries()[entry_idx];
            if (cfg.opt_x_cols == 0u || cfg.opt_x_cols == e.cols) {
                x_ptr = cfg.opt_x_test;
                t_cnt = cfg.opt_t_test;
                real_oos = true;
            }
        }
        AuditTensorOutput out = audit_tensor(
            reader, entry_idx, w_ref, x_ptr, t_cnt,
            custom_decode, cfg.compute_ks3_baselines, is_gaussian_control);
        out.used_real_oos = real_oos;
        return out;
    }

    template <typename EncodeFn, typename DecodeBufFn>
    static FiveMetricAuditResult verify_ks1_gaussian_control(
        uint32_t rows, uint32_t cols, uint64_t seed, EncodeFn&& encode_fn, DecodeBufFn&& decode_fn)
    {
        const size_t n = static_cast<size_t>(rows) * cols;
        std::vector<float> w_gauss(n, 0.0f);
        uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
        for (size_t i = 0; i < n; i += 2u) {
            const double u1 = std::max(1e-12, static_cast<double>(simd::splitmix64_next(st) >> 11) * (1.0 / 9007199254740992.0));
            const double u2 = static_cast<double>(simd::splitmix64_next(st) >> 11) * (1.0 / 9007199254740992.0);
            const double r = std::sqrt(-2.0 * std::log(u1)), th = 6.28318530717958647692 * u2;
            w_gauss[i] = static_cast<float>(r * std::cos(th));
            if (i + 1u < n) w_gauss[i + 1u] = static_cast<float>(r * std::sin(th));
        }
        const std::vector<uint8_t> wire = encode_fn(w_gauss.data(), rows, cols);
        std::vector<float> w_hat;
        const bool ok = !wire.empty() && decode_fn(wire, rows, cols, w_hat) && w_hat.size() == n;
        FiveMetricAuditResult res{};
        res.byte_receipt.codec_name = "KS1_GaussianControl";
        res.byte_receipt.reported_bytes = wire.size(); res.byte_receipt.wire_bytes = wire.size();
        res.byte_receipt.raw_fp16_bytes = static_cast<uint64_t>(n) * 2ULL;
        res.byte_receipt.raw_native_bytes = res.byte_receipt.raw_fp16_bytes;
        if (ok) {
            const HonestMetrics hm = HonestMetrics::compute("ks1_gauss", "KS1", w_gauss.data(), w_hat.data(), rows, cols, wire.size());
            res.w_cos = hm.cosine_sim; res.snr_w_db = hm.snr_db;
            res.evaluate_gates(rows, cols, true);
        }
        return res;
    }

    static ArchiveAuditReport audit_archive(
        const SstrContainerReader& reader, const RefWeightProviderFn& ref_provider,
        const OosActProviderFn& oos_provider, const WireDecodeFn& custom_decode,
        const AuditConfig& cfg)
    {
        ArchiveAuditReport rep{};
        rep.total_archive_bytes = reader.file_size();
        if (!reader.integrity_verified() && !reader.verify_integrity(&rep.quarantine)) { rep.integrity_ok = false; return rep; }
        rep.integrity_ok = true;

        bool any_audited = false, all_ks1 = true, all_ks2 = true, all_ks3 = true;
        double min_svd_d = std::numeric_limits<double>::infinity();
        double min_q_d   = std::numeric_limits<double>::infinity();

        std::vector<float> w_ref;
        std::vector<float> x_test;

        // Keep the archive's resident set bounded: every entry's mmap pages are
        // dropped from RSS as soon as that entry has been audited (including all
        // early-continue paths). VmHWM otherwise grows by ~archive size.
        struct EvictOnExit {
            const SstrContainerReader& r;
            const SstrTocEntryV2& e;
            ~EvictOnExit() { r.evict_entry_pages(e); }
        };

        for (size_t i = 0; i < reader.entries().size(); ++i) {
            const auto& e = reader.entries()[i];
            EvictOnExit evict_guard{reader, e};
            if ((e.entry_flags & kEntryFlagMetadata) != 0u) continue;
            const auto fmt = static_cast<CompressionFormat>(e.format);
            if (fmt == CompressionFormat::REAP_DESTRUCTIVE || e.wire_bytes == 0) {
                rep.zero_pruning_verified = false; rep.reap_entries_detected++;
                rep.reap_skipped_raw_bytes += e.raw_fp16_bytes;
                continue;
            }
            rep.total_payload_wire_bytes += e.wire_bytes;
            const std::string& tname = reader.entry_name(i);
            const size_t mn = static_cast<size_t>(e.rows) * static_cast<size_t>(e.cols);
            const bool use_streaming = static_cast<bool>(cfg.opt_row_slice_provider) &&
                                       (mn > cfg.streaming_elem_threshold || !ref_provider);

            x_test.clear();
            size_t t_test = 0u;
            const float* x_ptr = nullptr;
            bool real_oos = false;
            if (cfg.opt_x_test != nullptr && cfg.opt_t_test > 0u &&
                (cfg.opt_x_cols == 0u || cfg.opt_x_cols == e.cols)) {
                x_ptr = cfg.opt_x_test;
                t_test = cfg.opt_t_test;
                real_oos = true;
            } else if (oos_provider) {
                oos_provider(tname, e, x_test, t_test);
                x_ptr = x_test.empty() ? nullptr : x_test.data();
            }

            AuditTensorOutput ao{};
            if (use_streaming) {
                // Release any retained w_ref buffer before streaming a large matrix
                if (!w_ref.empty() || w_ref.capacity() > 0u) {
                    std::vector<float>().swap(w_ref);
                }
                bool ref_missing = false;
                ao = audit_tensor_streaming(
                    reader, i, cfg.opt_row_slice_provider, x_ptr, t_test,
                    cfg.streaming_chunk_rows, cfg.compute_canonical_hashes, false, &ref_missing);
                if (ref_missing) continue;
            } else {
                w_ref.clear();
                if (!ref_provider || !ref_provider(tname, e, w_ref)) continue;
                ao = audit_tensor(reader, i, w_ref.data(), x_ptr,
                                  t_test, custom_decode, cfg.compute_ks3_baselines, false);
            }

            ao.used_real_oos = real_oos;
            if (!ao.decode_ok) { rep.decode_failures++; all_ks1 = all_ks2 = all_ks3 = false; continue; }
            any_audited = true; rep.tensors_audited++;
            if (real_oos) rep.used_real_oos_activations = true;
            rep.total_audited_fp16_bytes   += ao.metrics.byte_receipt.raw_fp16_bytes;
            rep.total_audited_native_bytes += ao.metrics.byte_receipt.raw_native_bytes;
            rep.record_bucket_sample(tname, fmt, ao, cfg.opt_expert_freq, cfg.opt_num_experts);
            all_ks1 = all_ks1 && ao.metrics.ks1_passed;
            all_ks2 = all_ks2 && ao.metrics.ks2_passed;
            all_ks3 = all_ks3 && ao.metrics.ks3_passed;
            if (cfg.compute_ks3_baselines && !use_streaming && t_test > 0) {
                min_svd_d = std::min(min_svd_d, ao.metrics.ks3_delta_vs_svd_db());
                min_q_d   = std::min(min_q_d,   ao.metrics.ks3_delta_vs_quant_db());
            }
            rep.per_tensor.push_back(std::move(ao));
        }

        rep.finalize_power_domain_summary();
        if (rep.total_archive_bytes > 0) {
            rep.archive_ratio_fp16   = static_cast<double>(rep.total_audited_fp16_bytes) / static_cast<double>(rep.total_archive_bytes);
            rep.archive_ratio_native = static_cast<double>(rep.total_audited_native_bytes) / static_cast<double>(rep.total_archive_bytes);
        }
        if (rep.total_payload_wire_bytes > 0) {
            rep.payload_ratio_fp16 = static_cast<double>(rep.total_audited_fp16_bytes) / static_cast<double>(rep.total_payload_wire_bytes);
        }
        rep.min_ks3_vs_svd_db   = std::isfinite(min_svd_d) ? min_svd_d : 0.0;
        rep.min_ks3_vs_quant_db = std::isfinite(min_q_d)   ? min_q_d   : 0.0;
        rep.ks_receipt.ks1_passed = any_audited && all_ks1 && rep.zero_pruning_verified;
        rep.ks_receipt.ks2_passed = any_audited && all_ks2;
        rep.ks_receipt.ks3_passed = any_audited && all_ks3;
        return rep;
    }

    // Streaming-capable overload accepting explicit RowSliceFn alongside RefWeightProviderFn
    static ArchiveAuditReport audit_archive(
        const SstrContainerReader& reader, const RefWeightProviderFn& ref_provider,
        const RowSliceFn& row_slice_provider,
        const OosActProviderFn& oos_provider, const WireDecodeFn& custom_decode,
        const AuditConfig& cfg)
    {
        AuditConfig eff = cfg;
        eff.opt_row_slice_provider = row_slice_provider;
        return audit_archive(reader, ref_provider, oos_provider, custom_decode, eff);
    }

    static ArchiveAuditReport audit_archive(
        const SstrContainerReader& reader, const RefWeightProviderFn& ref_provider,
        const OosActProviderFn& oos_provider, const WireDecodeFn& custom_decode = {},
        bool compute_ks3_baselines = true)
    {
        AuditConfig cfg{};
        cfg.compute_ks3_baselines = compute_ks3_baselines;
        return audit_archive(reader, ref_provider, oos_provider, custom_decode, cfg);
    }
};

// ============================================================================
// Exact __int128 Anti-Forgetting Commit Gate + TOST Equivalence Check
// Refuses parameter commits unless:
//   1. Both base_sha256 and candidate_sha256 are valid non-zero 64-hex SHA-256 pins
//   2. d_new_bps < 0 (strict improvement on target task)
//   3. d_prior_bps <= tost_margin_bps AND TOST upper bound <= tost_margin_bps
// All arithmetic is exact 128-bit integer (zero FP rounding/non-associativity).
// ============================================================================
class CommitGateV1 {
public:
    __extension__ using i128_t = __int128;
    __extension__ using u128_t = unsigned __int128;

    struct Request {
        std::string base_sha256;
        std::string candidate_sha256;
        int64_t     d_new_bps       = 0;     // Candidate - Base on new task (bps; < 0 is better)
        int64_t     d_prior_bps     = 0;     // Candidate - Base on prior task (bps; <= TOST required)
        int64_t     tost_margin_bps = 10;    // TOST equivalence bound in bps (>= 0)
        int64_t     prior_se_bps    = 0;     // Optional standard error of d_prior_bps (>= 0)
        int64_t     z_alpha_x1000   = 1645;  // One-sided alpha=0.05 critical value * 1000
    };

    struct Decision {
        bool        accepted        = false;
        bool        sha_pinned_ok   = false;
        bool        new_improved_ok = false;
        bool        tost_equiv_ok   = false;
        i128_t      d_new_bps       = 0;
        i128_t      d_prior_bps     = 0;
        i128_t      tost_upper_bps  = 0;
        i128_t      tost_margin_bps = 0;
        std::string reason;
    };

    static bool is_valid_sha256_hex(std::string_view hex) noexcept {
        if (hex.size() != 64u) return false;
        bool any_nonzero = false;
        for (char c : hex) {
            const bool is_dig = (c >= '0' && c <= '9');
            const bool is_lo  = (c >= 'a' && c <= 'f');
            const bool is_hi  = (c >= 'A' && c <= 'F');
            if (!is_dig && !is_lo && !is_hi) return false;
            if (c != '0') any_nonzero = true;
        }
        return any_nonzero;
    }

    static u128_t isqrt_u128(u128_t x) noexcept {
        if (x == 0u) return 0u;
        u128_t lo = 1u;
        u128_t hi = (x < (static_cast<u128_t>(1u) << 64u)) ? x : (static_cast<u128_t>(1u) << 64u);
        while (lo <= hi) {
            const u128_t mid = lo + ((hi - lo) >> 1u);
            const u128_t q = x / mid;
            if (mid == q) return mid;
            if (mid < q) {
                lo = mid + 1u;
            } else {
                if (mid == 0u) break;
                hi = mid - 1u;
            }
        }
        return hi;
    }

    static Decision evaluate(const Request& req) {
        Decision dec{};
        dec.d_new_bps       = static_cast<i128_t>(req.d_new_bps);
        dec.d_prior_bps     = static_cast<i128_t>(req.d_prior_bps);
        dec.tost_margin_bps = static_cast<i128_t>(req.tost_margin_bps);

        if (req.tost_margin_bps < 0 || req.prior_se_bps < 0 || req.z_alpha_x1000 < 0) {
            dec.accepted = false;
            dec.reason   = "REJECT_INVALID_MARGIN";
            return dec;
        }

        dec.sha_pinned_ok = is_valid_sha256_hex(req.base_sha256) &&
                            is_valid_sha256_hex(req.candidate_sha256);
        dec.new_improved_ok = (dec.d_new_bps < 0);

        // Exact __int128 TOST upper bound: ceil(z_alpha_x1000 * prior_se_bps / 1000)
        const i128_t se_prod   = static_cast<i128_t>(req.z_alpha_x1000) * static_cast<i128_t>(req.prior_se_bps);
        const i128_t se_margin = (se_prod > 0) ? ((se_prod + 999) / 1000) : 0;
        dec.tost_upper_bps     = dec.d_prior_bps + se_margin;

        dec.tost_equiv_ok = (dec.d_prior_bps <= dec.tost_margin_bps) &&
                            (dec.tost_upper_bps <= dec.tost_margin_bps);

        if (!dec.sha_pinned_ok) {
            dec.accepted = false;
            dec.reason   = "REJECT_SHA_UNPINNED";
        } else if (!dec.new_improved_ok) {
            dec.accepted = false;
            dec.reason   = "REJECT_NEW_NOT_IMPROVED";
        } else if (!dec.tost_equiv_ok) {
            dec.accepted = false;
            dec.reason   = "REJECT_TOST_FORGETTING";
        } else {
            dec.accepted = true;
            dec.reason   = "ACCEPTED";
        }
        return dec;
    }

    // Exact __int128 paired-sample evaluation (zero floating-point accumulation)
    static Decision evaluate_from_samples(
        std::string_view base_sha256,
        std::string_view candidate_sha256,
        std::span<const int64_t> new_before_bps,
        std::span<const int64_t> new_after_bps,
        std::span<const int64_t> prior_before_bps,
        std::span<const int64_t> prior_after_bps,
        int64_t tost_margin_bps,
        int64_t z_alpha_x1000 = 1645)
    {
        Decision dec{};
        dec.tost_margin_bps = static_cast<i128_t>(tost_margin_bps);
        if (tost_margin_bps < 0 || z_alpha_x1000 < 0 ||
            new_before_bps.empty() || new_before_bps.size() != new_after_bps.size() ||
            prior_before_bps.empty() || prior_before_bps.size() != prior_after_bps.size()) {
            dec.accepted = false;
            dec.reason   = "REJECT_INVALID_SAMPLES";
            return dec;
        }

        const i128_t n_new   = static_cast<i128_t>(new_before_bps.size());
        const i128_t n_prior = static_cast<i128_t>(prior_before_bps.size());

        i128_t sum_d_new = 0;
        for (size_t i = 0u; i < new_before_bps.size(); ++i) {
            sum_d_new += static_cast<i128_t>(new_after_bps[i]) - static_cast<i128_t>(new_before_bps[i]);
        }

        i128_t sum_d_prior = 0;
        for (size_t i = 0u; i < prior_before_bps.size(); ++i) {
            sum_d_prior += static_cast<i128_t>(prior_after_bps[i]) - static_cast<i128_t>(prior_before_bps[i]);
        }

        // Exact integer means (for reporting; comparisons below also use exact cross-multiplied __int128)
        dec.d_new_bps   = sum_d_new / n_new;
        dec.d_prior_bps = sum_d_prior / n_prior;

        // Exact __int128 sample SE of prior paired differences:
        // se = sqrt( sum_i (n_prior * d_i - sum_d_prior)^2 / (n_prior^3 * (n_prior - 1)) )
        i128_t prior_se_bps = 0;
        if (n_prior > 1) {
            u128_t ss_scaled = 0u;
            for (size_t i = 0u; i < prior_before_bps.size(); ++i) {
                const i128_t di = static_cast<i128_t>(prior_after_bps[i]) - static_cast<i128_t>(prior_before_bps[i]);
                const i128_t dev = n_prior * di - sum_d_prior;
                const u128_t ad = static_cast<u128_t>(dev < 0 ? -dev : dev);
                ss_scaled += ad * ad;
            }
            const u128_t denom = static_cast<u128_t>(n_prior) * static_cast<u128_t>(n_prior) *
                                 static_cast<u128_t>(n_prior) * static_cast<u128_t>(n_prior - 1);
            // Ceiling integer square root for conservative SE
            const u128_t var_ceil = (ss_scaled + denom - 1u) / denom;
            u128_t r = isqrt_u128(var_ceil);
            if (r * r < var_ceil) ++r;
            prior_se_bps = static_cast<i128_t>(r);
        }

        const i128_t se_prod   = static_cast<i128_t>(z_alpha_x1000) * prior_se_bps;
        const i128_t se_margin = (se_prod > 0) ? ((se_prod + 999) / 1000) : 0;

        // Exact conservative ceiling mean for prior delta
        const i128_t prior_mean_ceil = (sum_d_prior >= 0)
            ? ((sum_d_prior + n_prior - 1) / n_prior)
            : (sum_d_prior / n_prior);
        dec.tost_upper_bps = prior_mean_ceil + se_margin;

        dec.sha_pinned_ok   = is_valid_sha256_hex(base_sha256) && is_valid_sha256_hex(candidate_sha256);
        dec.new_improved_ok = (sum_d_new < 0);
        dec.tost_equiv_ok   = (sum_d_prior <= dec.tost_margin_bps * n_prior) &&
                              (dec.tost_upper_bps <= dec.tost_margin_bps);

        if (!dec.sha_pinned_ok) {
            dec.accepted = false;
            dec.reason   = "REJECT_SHA_UNPINNED";
        } else if (!dec.new_improved_ok) {
            dec.accepted = false;
            dec.reason   = "REJECT_NEW_NOT_IMPROVED";
        } else if (!dec.tost_equiv_ok) {
            dec.accepted = false;
            dec.reason   = "REJECT_TOST_FORGETTING";
        } else {
            dec.accepted = true;
            dec.reason   = "ACCEPTED";
        }
        return dec;
    }
};

} // namespace spectral::io
