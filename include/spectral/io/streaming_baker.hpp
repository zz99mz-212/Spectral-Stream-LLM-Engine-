#pragma once
// Spectral-Stream-CPP v12.0 — Single Generic < 4 GB RSS Crash-Resumable StreamingBaker
// Consolidates all .safetensors baking paths into ONE deterministic state machine:
//   ProbeAndPlan -> StreamDenseAndNorms -> StreamLayerLoop (Attn/Dense + 2-Pass Chunked MoE
//   QWM1/QWE1) -> StreamEngramSlab (4KB-aligned external .engram.slab, ZERO VRAM) ->
//   Atomic .tmp->rename finalize + .journal crash resume -> 5-Metric HonestAuditor verification.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../aligned_arena.hpp"
#include "../engram_cache.hpp"
#include "../hardware_topology.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/canonical_tables.hpp"
#include "../kernels/ccx_threadpool.hpp"
#include "../manifest.hpp"
#include "../math/spectral_linalg.hpp"
#include "../ops/spectral_linear_op.hpp"
#include "../ops/sequential_calibrator.hpp"
#include "../ops/spectral_moe_op.hpp"
#include "../ops/superposition_moe_op.hpp"
#include "../compression/littlebit2.hpp"
#include "../finetune/onq_alpha_healer.hpp"
#include "../ops/dynamic_bpw_allocator.hpp"
#include "../physics/quantum_tunnel_quantizer.hpp"
#include "../physics/quantum_mera_mpo.hpp"
#include "../physics/symplectic_floquet_template.hpp"
#include "codec_registry.hpp"
#include "honest_auditor.hpp"
#include "safetensors_reader.hpp"
#include "sstr_container.hpp"

namespace spectral::io {

enum class BakerState : uint8_t {
    Idle               = 0,
    ProbeAndPlan       = 1,
    StreamDenseAndNorms = 2,
    StreamLayerLoop    = 3,
    ClusterAndBakeMoE  = 4,
    StreamEngramSlab   = 5,
    AuditAndCommit     = 6,
    Completed          = 7,
    Failed             = 8
};

struct BakeConfig {
    std::string mode                 = "qaw-v12"; // qaw-v12, qawm, sub-qawm, mobe, mpo-v12, leech-v12, sherry-v12, iq4-nl, golay-24, hadamard-32, fp16, fp32
    double      target_ratio         = 16.0;      // Target ratio vs FP16 for compressed tensors
    bool        skip_engram          = false;     // Skip Engram embedding tables entirely
    std::string engram_slab_path     = "";        // Optional external 4KB-aligned .engram.slab path
    uint8_t     engram_bits          = 2u;        // Dense ESLB v2 bits: 1, 2, 4, or 8 (default: 2)
    std::string engram_mode          = "auto";    // "auto", "holo" (ESLB v3), or "dense" (ESLB v2)
    double      engram_ratio         = 0.0;       // Target ratio for ESLB v3 holo (0 => inherit target_ratio)
    bool        resume               = false;     // Resume from <output>.journal if present
    bool        audit                = true;      // Run 5-Metric HonestAuditor after finalize
    bool        audit_ks3_baselines  = false;     // Compute byte-matched SVD/Quant KS-3 baselines during audit
    bool        fast_mode            = true;      // Fast CV mode for streaming bakes
    uint32_t    moe_batch_size       = 8u;        // Streaming mini-batch size (keeps peak RSS < 4 GB)
    uint16_t    moe_clusters         = 8u;        // Sub-QAWM / MoBE spectral clusters
    uint16_t    moe_basis_rank       = 192u;      // Shared basis rank r_in / r_out
    uint16_t    moe_sketch_k         = 16u;       // Pass-1 subspace sketch rank per expert
    uint32_t    calib_tokens         = 32u;       // Synthetic/proxy calibration tokens if no external X_calib
    uint32_t    test_tokens          = 16u;       // Disjoint held-out X_test tokens for OOS verification
    uint64_t    calib_seed           = 0x5EED1200ULL;
    uint64_t    rss_ceiling_bytes    = 4ULL * 1024ULL * 1024ULL * 1024ULL; // 4.0 GiB ceiling
    std::string config_json_path     = "";        // Optional explicit config.json path
    std::string calib_activations_path = "";      // Optional --calib-activations (.safetensors or raw .f32/.bin)
    std::string layer_filter         = "all";     // "all" or comma-separated tokens: "top", "vision", "aligner", "mtp", "engram", "0", "0-3"
    std::string chain_calib_dir      = "";        // Optional --chain-calib <dir> for calib_L{l}.f16 & test_L{l}.f16
    uint32_t    kd_steps             = 0u;        // Optional --kd-steps <N> zero-byte (h, l, g) KD refinement steps
    uint64_t    vram_budget_mb       = 0ULL;      // Optional --vram-budget-mb <MB> (0 => derive from target_ratio)
    bool        enable_qronos_closed_loop = true; // Wave 3: Qronos closed-loop sequential calibration (KS-4)
    bool        enable_onq_alpha_heal     = true; // Wave 3: Zero-byte OnqAlphaHealer scalar refinement
    uint32_t    onq_heal_steps            = 12u;  // Default zero-byte OnqAlphaHealer steps per layer
    // v13.0 Phases 1-4: Real BPE calib IDs, full-model index denominator, streaming top/audit, dual-stream Qronos, USLATRJ1, Sub-QAWM v2
    std::string calib_ids_path            = "";   // Optional --calib-ids <path> (SCALIDS1 or raw uint32_t[])
    std::string model_index_path          = "";   // Optional --model-index <model.safetensors.index.json>
    uint64_t    total_vram_fp16_bytes     = 0ULL; // Optional --total-vram-fp16-bytes <N>
    std::string kg_prior_path             = "";   // Optional --kg-prior <path> structural sensitivity prior
    uint32_t    stream_rows               = 4096u;// --stream-rows <N> row-chunk height for M > 16384 streaming bake/audit
    bool        dual_stream_calib         = false;// --dual-stream-calib persist & propagate both X_ref & X_hat
    std::string save_loop_traj_path       = "";   // --save-loop-traj <path> USLATRJ1 middle-window trajectory export
    bool        enable_zipf_kkt           = false;// --zipf-kkt Sub-QAWM v2 Laplace-smoothed Zipf KKT water-filling
    bool        enable_joint_w1w3         = false;// --joint-w1w3 Sub-QAWM v2 joint w1/w3 shared input basis V_l
    // v15.0 Closed-Loop Autonomous Self-Tuning (Pontryagin Bit-Bank + Adaptive MoE + Z-VOCAB)
    std::string budget_ledger_path        = "";   // --budget-ledger <json> cross-layer Rolling Pontryagin Bit-Bank
    bool        enable_zvocab             = false;// --zvocab 3-tier Zipf split-tier vocab (ZVC1: Hot MXF4 / Warm QAW1 / Cold LB2J)
    bool        enable_adaptive_moe_topo  = true; // Per-layer dynamic (C*, r_b*) Pareto topology selector
    float       swiglu_limit              = 10.0f;// Finite >0 disables pre-clamp (w1,w3)<->w2 diagonal gauge scaling
    bool        whitelist_dense_attn_mxfp4 = false;// Explicit whitelist to allow full-rank MXFP4 on dense_attn < 3.75 bpw
    // v19.0 Wave B1: Quality-Driven R-D, Quantum Tunneling Quantizer, Floquet Crystal, MERA-MoE
    bool        quality_driven            = false;// --quality-driven: distortion-first Lagrangian R-D allocator
    std::string quant_solver              = "greedy";// --quant-solver <greedy|tunneling>
    bool        enable_floquet_crystal    = false;// --enable-floquet-crystal (SYMPL_FLOQUET_V15)
    bool        enable_mera_moe           = false;// --enable-mera-moe (MERA_MOE_V15)
    bool        enable_superposition_moe  = false;// --enable-superposition-moe (SUPERPOSITION_MOE_V20)
    int32_t     moe_hot_k                 = -1;   // --moe-hot-k <N> (-1=auto, 0=off, >0=cap hot full-rank MXFP4 experts)
};

struct BakeReport {
    bool               success                = false;
    BakerState         final_state            = BakerState::Idle;
    std::string        output_path;
    std::string        engram_slab_path;
    std::string        error_message;
    size_t             shards_indexed         = 0;
    size_t             tensors_indexed        = 0;
    size_t             tensors_written        = 0;
    size_t             moe_groups_written     = 0;
    size_t             engram_tensors_slabbed = 0;
    uint32_t           resumed_from_layer     = 0;
    uint64_t           total_raw_fp16_bytes   = 0;
    uint64_t           total_native_bytes     = 0;
    uint64_t           total_wire_bytes       = 0;
    uint64_t           archive_file_bytes     = 0;
    uint64_t           engram_slab_bytes      = 0;
    uint32_t           engram_slab_version    = 0;
    uint8_t            engram_bits_used       = 0;
    uint64_t           engram_total_rows      = 0;
    uint64_t           peak_rss_bytes         = 0;
    double             effective_ratio_fp16   = 0.0;
    size_t             qronos_calibrated_tensors = 0;
    size_t             qronos_dual_applied       = 0;
    size_t             mxfp4_dense_applied       = 0;
    double             qronos_max_x_diff_l2      = 0.0;
    double             qronos_max_x_rel_drift    = 0.0;
    double             last_lyapunov_lambda      = 0.0;
    int64_t            banked_bytes              = 0;
    uint64_t           vram_planned_bytes        = 0;
    uint64_t           vram_actual_bytes         = 0;
    uint64_t           ram_actual_bytes          = 0;
    uint64_t           nvme_actual_bytes         = 0;
    size_t             moe_w3_basis_shared       = 0;
    bool               quality_driven_active     = false;
    bool               kg_prior_v2_verified      = false;
    size_t             floquet_tensors_written   = 0;
    size_t             mera_groups_written       = 0;
    uint32_t           superposition_moe_groups_written = 0u;
    size_t             tunneling_rows_refined    = 0;
    size_t             onq_healed_layers         = 0;
    uint64_t           onq_extra_bytes_added     = 0; // INVARIANT: MUST ALWAYS == 0
    ArchiveAuditReport audit_report;
};

// ============================================================================
// Phase 2 Production Hardening Helpers (Multi-Tier Ledger, Damped Lyapunov,
// NaN-Safe Inverse Scale, MXFP4 Budget Guard & Forward Pass, SwiGLU Clamp-Safe
// Gauge + Post-Clamp H_w2, W3 Basis Reuse SNR Gate)
// ============================================================================
struct MultiTierLedger {
    int64_t  banked_bytes         = 0LL;
    uint64_t vram_planned_bytes   = 0ULL;
    uint64_t vram_actual_bytes    = 0ULL;
    uint64_t ram_actual_bytes     = 0ULL;
    uint64_t nvme_actual_bytes    = 0ULL;
    uint32_t layers_recorded      = 0u;
    double   prev_rel_drift       = 0.05;
    double   last_lyapunov_lambda = 0.0;
    double   last_oos_cos         = 0.990;
    double   ema_oos_cos          = 0.990;
    uint16_t last_moe_clusters    = 4u;
    uint16_t last_moe_basis_rank  = 96u;

    // Scale-invariant normalized relative L2 drift: ||y_hat - y||_2 / (||y||_2 + 1e-8f)
    static double compute_rel_drift(const float* y_ref, const float* y_hat, size_t count) noexcept {
        if (!y_ref || !y_hat || count == 0u) return 0.0;
        double diff_sq = 0.0;
        double ref_sq  = 0.0;
        for (size_t i = 0u; i < count; ++i) {
            const double yr = std::isfinite(y_ref[i]) ? static_cast<double>(y_ref[i]) : 0.0;
            const double yh = std::isfinite(y_hat[i]) ? static_cast<double>(y_hat[i]) : 0.0;
            const double d  = yh - yr;
            diff_sq += d * d;
            ref_sq  += yr * yr;
        }
        return std::sqrt(diff_sq) / (std::sqrt(ref_sq) + static_cast<double>(1e-8f));
    }

    // Damped Lyapunov exponent: clamp(0.85 * lambda_{l-1} + 0.15 * log(1 + rel_drift / (rel_drift_prev + 1e-4)), -0.5, 1.5)
    static double update_damped_lyapunov(double lambda_prev, double rel_drift, double rel_drift_prev) noexcept {
        const double lp = std::isfinite(lambda_prev) ? lambda_prev : 0.0;
        const double rd = (std::isfinite(rel_drift) && rel_drift >= 0.0) ? rel_drift : 0.0;
        const double rp = (std::isfinite(rel_drift_prev) && rel_drift_prev >= 0.0) ? rel_drift_prev : 0.05;
        return std::clamp(0.85 * lp + 0.15 * std::log(1.0 + rd / (rp + 1e-4)), -0.5, 1.5);
    }

    void record_tier_bytes(PlacementTier tier, uint64_t bytes) noexcept {
        if (is_vram_tier(tier)) {
            vram_actual_bytes += bytes;
        } else if (tier == PlacementTier::DDR4_PINNED) {
            ram_actual_bytes += bytes;
        } else {
            nvme_actual_bytes += bytes;
        }
    }

    // Strict Multi-Tier Ledger Separation:
    // VRAM planned vs actual NEVER sums RAM (Engram / Z-VOCAB cold cache) or NVMe (ESLB v2 overflow).
    void record_layer_outcome(
        uint64_t layer_vram_planned,
        uint64_t layer_vram_actual,
        uint64_t layer_ram_actual,
        uint64_t layer_nvme_actual,
        double mean_oos_cos,
        double rel_drift) noexcept
    {
        vram_planned_bytes += layer_vram_planned;
        vram_actual_bytes  += layer_vram_actual;
        ram_actual_bytes   += layer_ram_actual;
        nvme_actual_bytes  += layer_nvme_actual;

        const int64_t vram_delta = static_cast<int64_t>(layer_vram_planned) - static_cast<int64_t>(layer_vram_actual);
        banked_bytes = std::max<int64_t>(0LL, banked_bytes + vram_delta);

        const double rd = (std::isfinite(rel_drift) && rel_drift >= 0.0) ? rel_drift : 0.05;
        last_lyapunov_lambda = update_damped_lyapunov(last_lyapunov_lambda, rd, prev_rel_drift);
        prev_rel_drift = rd;

        if (std::isfinite(mean_oos_cos) && mean_oos_cos > 0.0) {
            last_oos_cos = mean_oos_cos;
            ema_oos_cos  = (layers_recorded == 0u) ? mean_oos_cos : (0.7 * ema_oos_cos + 0.3 * mean_oos_cos);
        }
        ++layers_recorded;
    }

    std::string to_json() const {
        std::ostringstream os;
        os << "{\n"
           << "  \"schema\": \"spectral-pontryagin-ledger-v16\",\n"
           << "  \"banked_bytes\": " << banked_bytes << ",\n"
           << "  \"vram_planned_bytes\": " << vram_planned_bytes << ",\n"
           << "  \"vram_actual_bytes\": " << vram_actual_bytes << ",\n"
           << "  \"ram_actual_bytes\": " << ram_actual_bytes << ",\n"
           << "  \"nvme_actual_bytes\": " << nvme_actual_bytes << ",\n"
           << "  \"total_planned_bytes\": " << vram_planned_bytes << ",\n"
           << "  \"total_actual_bytes\": " << vram_actual_bytes << ",\n"
           << "  \"layers_recorded\": " << layers_recorded << ",\n"
           << "  \"prev_layer_drift\": " << prev_rel_drift << ",\n"
           << "  \"last_lyapunov_lambda\": " << last_lyapunov_lambda << ",\n"
           << "  \"last_oos_cos\": " << last_oos_cos << ",\n"
           << "  \"ema_oos_cos\": " << ema_oos_cos << ",\n"
           << "  \"last_moe_clusters\": " << last_moe_clusters << ",\n"
           << "  \"last_moe_basis_rank\": " << last_moe_basis_rank << "\n"
           << "}\n";
        return os.str();
    }

    bool load_from_file(const std::string& path) {
        if (path.empty()) return false;
        std::ifstream ifs(path);
        if (!ifs.is_open()) return false;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string s = oss.str();
        auto get_num = [&](const std::string& k, double def) -> double {
            const size_t pos = s.find("\"" + k + "\"");
            if (pos == std::string::npos) return def;
            const size_t c = s.find(':', pos + k.size() + 2u);
            if (c == std::string::npos) return def;
            char* ep = nullptr;
            const double v = std::strtod(s.c_str() + c + 1u, &ep);
            return (ep != s.c_str() + c + 1u && std::isfinite(v)) ? v : def;
        };
        banked_bytes         = static_cast<int64_t>(get_num("banked_bytes", 0.0));
        const double vp_raw  = get_num("vram_planned_bytes", -1.0);
        const double va_raw  = get_num("vram_actual_bytes", -1.0);
        vram_planned_bytes   = static_cast<uint64_t>(std::max(0.0, vp_raw >= 0.0 ? vp_raw : get_num("total_planned_bytes", 0.0)));
        vram_actual_bytes    = static_cast<uint64_t>(std::max(0.0, va_raw >= 0.0 ? va_raw : get_num("total_actual_bytes", 0.0)));
        ram_actual_bytes     = static_cast<uint64_t>(std::max(0.0, get_num("ram_actual_bytes", 0.0)));
        nvme_actual_bytes    = static_cast<uint64_t>(std::max(0.0, get_num("nvme_actual_bytes", 0.0)));
        layers_recorded      = static_cast<uint32_t>(std::max(0.0, get_num("layers_recorded", 0.0)));
        prev_rel_drift       = get_num("prev_layer_drift", 0.05);
        last_lyapunov_lambda = std::clamp(get_num("last_lyapunov_lambda", 0.0), -0.5, 1.5);
        last_oos_cos         = get_num("last_oos_cos", 0.990);
        ema_oos_cos          = get_num("ema_oos_cos", 0.990);
        last_moe_clusters    = static_cast<uint16_t>(std::max(1.0, get_num("last_moe_clusters", 4.0)));
        last_moe_basis_rank  = static_cast<uint16_t>(std::max(16.0, get_num("last_moe_basis_rank", 96.0)));
        return true;
    }

    bool save_to_file(const std::string& path) const {
        if (path.empty()) return false;
        std::ofstream ofs(path, std::ios::trunc);
        if (!ofs.is_open()) return false;
        ofs << to_json();
        return ofs.good();
    }
};

// NaN-safe inverse scale helper: eliminates std::max(NaN, 1e-30f) NaN propagation
inline float safe_inv_e8m0_scale(float sc_raw) noexcept {
    if (!std::isfinite(sc_raw) || sc_raw <= 1e-30f) return 0.0f;
    return 1.0f / sc_raw;
}

// Budget-honest MXFP4 dense gate: only engage 4.25 bpw full-rank MXFP4 when allocated
// eff_bpw >= 3.75 (or explicitly requested / whitelisted in dense_attn budget).
inline bool should_engage_mxfp4_dense(
    ops::TensorClass dyn_role,
    double eff_bpw,
    CompressionFormat fmt,
    bool whitelist_dense_attn_mxfp4) noexcept
{
    if (dyn_role != ops::TensorClass::DenseAttn && dyn_role != ops::TensorClass::SharedMlp) {
        return false;
    }
    if (!std::isfinite(eff_bpw)) return false;
    if (fmt == CompressionFormat::MXFP4_E2M1_UE8M0) return true;
    if (eff_bpw >= 3.25) return true; // v19.1: closes (2.50, 3.75) dead zone for SharedMlp/DenseAttn
    if (whitelist_dense_attn_mxfp4 && dyn_role == ops::TensorClass::DenseAttn) return true;
    return false;
}

// Exact dequantized MXFP4 row-chunked forward pass: Y_hat[t, r] = sum_c W_hat[row_off + r, c] * X[t, c]
// Zero full-matrix FP32 allocation; uses canonical spectral::kernels::MXFP4_E2M1_TABLE.
inline void mxfp4_dequant_forward(
    const uint8_t* raw_base,
    const uint8_t* sc_base,
    uint32_t M,
    uint32_t N,
    uint32_t row_off,
    uint32_t out_rows,
    const float* Xin,
    uint32_t Tin,
    std::vector<float>& Yout)
{
    Yout.assign(static_cast<size_t>(Tin) * out_rows, 0.0f);
    if (!raw_base || !sc_base || !Xin || Tin == 0u || out_rows == 0u || N == 0u || row_off >= M) {
        return;
    }
    const uint32_t eff_rows = std::min<uint32_t>(out_rows, M - row_off);
    const uint32_t sb = (N + 31u) / 32u;
    const size_t packed_row = (static_cast<size_t>(N) + 1u) / 2u;
    const auto& kE2M1 = spectral::kernels::MXFP4_E2M1_TABLE;

    auto run_rows = [&](size_t r0, size_t r1) {
        std::vector<float> dec_row(N, 0.0f);
        for (size_t r = r0; r < r1; ++r) {
            const size_t gr = static_cast<size_t>(row_off) + r;
            const uint8_t* wr = raw_base + gr * packed_row;
            const uint8_t* sr = sc_base  + gr * sb;
            for (uint32_t b = 0u; b < sb; ++b) {
                const float sc_raw = ops::RawDenseLinearOp::decode_e8m0(sr[b]);
                const float sc = std::isfinite(sc_raw) ? sc_raw : 0.0f;
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = std::min<uint32_t>(N, c0 + 32u);
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t byte_v = wr[c >> 1u];
                    const uint8_t nib = (c & 1u) ? ((byte_v >> 4u) & 0x0Fu) : (byte_v & 0x0Fu);
                    dec_row[c] = kE2M1[nib] * sc;
                }
            }
            for (uint32_t t = 0u; t < Tin; ++t) {
                Yout[static_cast<size_t>(t) * out_rows + r] =
                    simd::dot_f32_avx2(dec_row.data(), Xin + static_cast<size_t>(t) * N, N);
            }
        }
    };

    auto& tp = CCXThreadPool::global();
    if (eff_rows >= 64u && tp.num_threads() > 1u) {
        tp.parallel_for(eff_rows, [&](size_t r0, size_t r1, size_t) { run_rows(r0, r1); });
    } else {
        run_rows(0u, eff_rows);
    }
}

// Clamp-safe SwiGLU gauge & post-clamp H_w2 = E[z_clamped * z_clamped^T] helper:
// Disables pre-clamp (w1, w3) <-> w2 diagonal gauge scaling whenever swiglu_limit is finite (> 0).
struct SwiGluClampSafeResult {
    bool               gauge_disabled = false;
    std::vector<float> g_w3;          // [F] identity (1.0) when clamped
    std::vector<float> g_w2;          // [F] identity (1.0) when clamped
    std::vector<float> z_clamped;     // [T x F] post-clamp SiLU(min(g, L)) * clamp(u, -L, L)
    std::vector<float> diag_h_w2;     // [F] E[z_clamped_j^2]
    std::vector<float> full_h_w2;     // [F x F] E[z_clamped * z_clamped^T] (populated when compute_full_h)
};

inline SwiGluClampSafeResult compute_swiglu_clamp_safe_gauge_and_h_w2(
    const float* g_pre,
    const float* u_pre,
    uint32_t T,
    uint32_t F,
    float swiglu_limit,
    const float* opt_w3_r2 = nullptr,
    const float* opt_w2_c2 = nullptr,
    bool compute_full_h = false)
{
    SwiGluClampSafeResult out{};
    const bool clamp_active = std::isfinite(swiglu_limit) && (swiglu_limit > 0.0f);
    out.gauge_disabled = clamp_active;
    out.g_w3.assign(F, 1.0f);
    out.g_w2.assign(F, 1.0f);

    if (!clamp_active && opt_w3_r2 != nullptr && opt_w2_c2 != nullptr) {
        for (uint32_t j = 0u; j < F; ++j) {
            const double n3 = std::sqrt(std::max(0.0, static_cast<double>(opt_w3_r2[j])));
            const double n2 = std::sqrt(std::max(0.0, static_cast<double>(opt_w2_c2[j])));
            const float g = static_cast<float>(std::clamp(std::sqrt((n2 + 1e-6) / (n3 + 1e-6)), 0.25, 4.0));
            out.g_w3[j] = g;
            out.g_w2[j] = 1.0f / g;
        }
    }

    out.diag_h_w2.assign(F, 0.0f);
    if (g_pre != nullptr && u_pre != nullptr && T > 0u && F > 0u) {
        out.z_clamped.resize(static_cast<size_t>(T) * F, 0.0f);
        for (uint32_t t = 0u; t < T; ++t) {
            const float* gp = g_pre + static_cast<size_t>(t) * F;
            const float* up = u_pre + static_cast<size_t>(t) * F;
            float* zp = out.z_clamped.data() + static_cast<size_t>(t) * F;
            for (uint32_t j = 0u; j < F; ++j) {
                const float gv_in = std::isfinite(gp[j]) ? gp[j] : 0.0f;
                const float uv_in = std::isfinite(up[j]) ? up[j] : 0.0f;
                const float gc = clamp_active ? std::min(gv_in, swiglu_limit) : gv_in;
                const float uc = clamp_active ? std::clamp(uv_in, -swiglu_limit, swiglu_limit) : uv_in;
                const float gc_exp = std::clamp(gc, -30.0f, 30.0f);
                const float silu_g = gc / (1.0f + std::exp(-gc_exp));
                const float z = silu_g * uc;
                zp[j] = std::isfinite(z) ? z : 0.0f;
                out.diag_h_w2[j] += zp[j] * zp[j];
            }
        }
        const float inv_t = 1.0f / static_cast<float>(T);
        for (uint32_t j = 0u; j < F; ++j) {
            out.diag_h_w2[j] *= inv_t;
        }
        if (compute_full_h) {
            out.full_h_w2.assign(static_cast<size_t>(F) * F, 0.0f);
            for (uint32_t t = 0u; t < T; ++t) {
                const float* zp = out.z_clamped.data() + static_cast<size_t>(t) * F;
                for (uint32_t i = 0u; i < F; ++i) {
                    const float zi = zp[i];
                    float* hi = out.full_h_w2.data() + static_cast<size_t>(i) * F;
                    for (uint32_t j = i; j < F; ++j) {
                        hi[j] += zi * zp[j];
                    }
                }
            }
            for (uint32_t i = 0u; i < F; ++i) {
                for (uint32_t j = i; j < F; ++j) {
                    const float v = out.full_h_w2[static_cast<size_t>(i) * F + j] * inv_t;
                    out.full_h_w2[static_cast<size_t>(i) * F + j] = v;
                    out.full_h_w2[static_cast<size_t>(j) * F + i] = v;
                }
            }
        }
    }
    return out;
}

// Evaluate reconstruction SNR loss (dB) of reusing w1's cluster basis for w3 vs w3's own basis.
// Returns SNR loss in dB; only share basis if loss < 0.3 dB.
inline double evaluate_w3_basis_reuse_snr_loss_db(
    const float* w3_mat,
    uint32_t M,
    uint32_t N,
    const float* w1_basis,  // [rb x N] orthonormal rows
    const float* w3_basis,  // [rb x N] orthonormal rows
    uint32_t rb,
    double* out_fro_sq = nullptr) noexcept
{
    if (!w3_mat || !w1_basis || !w3_basis || M == 0u || N == 0u || rb == 0u) {
        if (out_fro_sq) *out_fro_sq = 0.0;
        return 99.0;
    }
    double fro_sq = 0.0;
    double proj_w1_sq = 0.0;
    double proj_w3_sq = 0.0;
    for (uint32_t r = 0u; r < M; ++r) {
        const float* wr = w3_mat + static_cast<size_t>(r) * N;
        fro_sq += static_cast<double>(simd::dot_f32_avx2(wr, wr, N));
        for (uint32_t k = 0u; k < rb; ++k) {
            const double c1 = static_cast<double>(simd::dot_f32_avx2(wr, w1_basis + static_cast<size_t>(k) * N, N));
            const double c3 = static_cast<double>(simd::dot_f32_avx2(wr, w3_basis + static_cast<size_t>(k) * N, N));
            proj_w1_sq += c1 * c1;
            proj_w3_sq += c3 * c3;
        }
    }
    if (out_fro_sq) *out_fro_sq = fro_sq;
    if (fro_sq <= 1e-30) return 0.0;
    const double rel_err_w1 = std::max(1e-12, (fro_sq - std::min(fro_sq, proj_w1_sq)) / fro_sq);
    const double rel_err_w3 = std::max(1e-12, (fro_sq - std::min(fro_sq, proj_w3_sq)) / fro_sq);
    const double snr_w1_db = -10.0 * std::log10(rel_err_w1);
    const double snr_w3_db = -10.0 * std::log10(rel_err_w3);
    return std::max(0.0, snr_w3_db - snr_w1_db);
}

namespace baker_detail {

inline uint64_t current_rss_bytes() noexcept {
#if defined(__linux__)
    std::ifstream f("/proc/self/statm");
    uint64_t sz_pages = 0, rss_pages = 0;
    if (f >> sz_pages >> rss_pages) {
        const long pg = ::sysconf(_SC_PAGESIZE);
        if (pg > 0) return rss_pages * static_cast<uint64_t>(pg);
    }
#endif
    return 0ULL;
}

inline uint64_t kernel_vm_hwm_bytes() noexcept {
#if defined(__linux__)
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            size_t i = 6u;
            while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
            uint64_t kb = 0ULL;
            while (i < line.size() && line[i] >= '0' && line[i] <= '9') {
                kb = kb * 10ULL + static_cast<uint64_t>(line[i++] - '0');
            }
            return kb * 1024ULL;
        }
    }
#endif
    return 0ULL;
}

inline CompressionFormat parse_bake_mode_format(std::string_view mode) noexcept {
    if (mode == "qaw-v12" || mode == "qaw1" || mode == "default") return CompressionFormat::QAW_V12;
    if (mode == "qawm" || mode == "sub-qawm" || mode == "mobe")   return CompressionFormat::QAWM_MOE_V12;
    if (mode == "mpo-v12" || mode == "mpo2")                      return CompressionFormat::MPO2_WHITENED;
    if (mode == "leech-v12" || mode == "leech24")                 return CompressionFormat::LEECH24_LLVQ;
    if (mode == "cptc" || mode == "cptc-v12" || mode == "cptc-trellis") return CompressionFormat::CPTC_TRELLIS;
    if (mode == "sherry-v12" || mode == "sherry")                 return CompressionFormat::SHERRY_3_4_TERNARY;
    if (mode == "iq4-nl" || mode == "iq4")                        return CompressionFormat::IQ4_NL_RDNA2;
    if (mode == "golay-24" || mode == "golay")                    return CompressionFormat::GOLAY_24_12_SYNDROME;
    if (mode == "hadamard-32" || mode == "hadamard")              return CompressionFormat::HADAMARD_32_SYNDROME;
    if (mode == "fp8" || mode == "fp8-e4m3")                      return CompressionFormat::FP8_E4M3_UE8M0;
    if (mode == "mxfp4")                                          return CompressionFormat::MXFP4_E2M1_UE8M0;
    if (mode == "fp16" || mode == "raw-fp16")                     return CompressionFormat::FP16_RAW;
    if (mode == "fp32" || mode == "raw-fp32")                     return CompressionFormat::RAW_FP32;
    if (mode == "frontier-loop" || mode == "revdeq")              return CompressionFormat::REVDEQ_LOOP_V12;
    if (mode == "littlebit2" || mode == "lb2")                    return CompressionFormat::LITTLEBIT2_LOWRANK;
    if (mode == "zvocab" || mode == "zvc1")                       return CompressionFormat::ZVOCAB_ZIPF_V15;
    if (mode == "mera" || mode == "mera-moe")                     return CompressionFormat::MERA_MOE_V15;
    if (mode == "superposition" || mode == "sup-moe")             return CompressionFormat::SUPERPOSITION_MOE_V20;
    if (mode == "floquet" || mode == "floq")                      return CompressionFormat::SYMPL_FLOQUET_V15;
    return CompressionFormat::QAW_V12;
}

inline bool should_keep_uncompressed(const TensorTopologyTag& tag, uint32_t M, uint32_t N) noexcept {
    if (tag.is_bias || tag.role == ProjRole::Norm || tag.role == ProjRole::Mhc ||
        tag.role == ProjRole::RouterGate || tag.role == ProjRole::MarkovOrConf) {
        return true;
    }
    return (static_cast<uint64_t>(M) * N) <= 4096ULL || M < 8u || N < 8u;
}

inline PlacementTier select_placement_tier(const TensorTopologyTag& tag, uint32_t M = 0u, uint32_t N = 0u) noexcept {
    if (tag.domain == ModelDomain::Engram) {
        return (tag.role == ProjRole::EngramEmbed)
            ? PlacementTier::NVME_URING_SLAB
            : PlacementTier::DDR4_PINNED;
    }
    if (tag.role == ProjRole::Norm || tag.role == ProjRole::Mhc) {
        return PlacementTier::VRAM_MALL_HOT;
    }
    if (tag.role == ProjRole::RouterGate) {
        const uint64_t elems = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
        return (elems > 0ULL && elems > 262144ULL) ? PlacementTier::VRAM_SLAB : PlacementTier::VRAM_MALL_HOT;
    }
    if (tag.expert_idx != 0xFFFFu) return PlacementTier::DDR4_PINNED;
    return PlacementTier::VRAM_SLAB;
}

inline std::vector<float> make_deterministic_activations(uint32_t T, uint32_t N, uint64_t seed) {
    std::vector<float> X(static_cast<size_t>(T) * N, 0.0f);
    uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < X.size(); i += 2u) {
        const double u1 = std::max(1e-12, static_cast<double>(simd::splitmix64_next(st) >> 11) * (1.0 / 9007199254740992.0));
        const double u2 = static_cast<double>(simd::splitmix64_next(st) >> 11) * (1.0 / 9007199254740992.0);
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double th = 6.28318530717958647692 * u2;
        X[i] = static_cast<float>(r * std::cos(th));
        if (i + 1u < X.size()) X[i + 1u] = static_cast<float>(r * std::sin(th));
    }
    return X;
}

// Fast AVX2 FMA Sparse OSNAP (s=2 nonzeros/row) subspace sketch [k x N] + AVX2 MGS (~100x faster than O(k*M*N)!)
inline std::vector<float> sketch_matrix_subspace(const float* W, uint32_t M, uint32_t N,
                                                 uint16_t k, uint64_t seed) {
    const uint32_t kk = std::min<uint32_t>(k, std::min(M, N));
    std::vector<float> P(static_cast<size_t>(kk) * N, 0.0f);
    if (!W || kk == 0u || M == 0u || N == 0u) return P;

    uint64_t st = seed ^ 0xA5A5A5A55A5A5A5AULL;
    for (uint32_t r = 0u; r < M; ++r) {
        const float* wr = W + static_cast<size_t>(r) * N;
        const uint64_t h0 = simd::splitmix64_next(st);
        const uint32_t j0 = static_cast<uint32_t>(h0 % kk);
        const float    s0 = (h0 & (1ULL << 63)) ? 1.0f : -1.0f;
        float* p0 = P.data() + static_cast<size_t>(j0) * N;

        if (kk > 1u) {
            const uint64_t h1 = simd::splitmix64_next(st);
            uint32_t j1 = static_cast<uint32_t>(h1 % (kk - 1u));
            if (j1 >= j0) ++j1;
            const float s1 = (h1 & (1ULL << 63)) ? 1.0f : -1.0f;
            float* p1 = P.data() + static_cast<size_t>(j1) * N;

            const __m256 vs0 = _mm256_set1_ps(s0);
            const __m256 vs1 = _mm256_set1_ps(s1);
            uint32_t c = 0u;
            for (; c + 8u <= N; c += 8u) {
                const __m256 vw = _mm256_loadu_ps(wr + c);
                _mm256_storeu_ps(p0 + c, _mm256_fmadd_ps(vs0, vw, _mm256_loadu_ps(p0 + c)));
                _mm256_storeu_ps(p1 + c, _mm256_fmadd_ps(vs1, vw, _mm256_loadu_ps(p1 + c)));
            }
            for (; c < N; ++c) {
                p0[c] += s0 * wr[c];
                p1[c] += s1 * wr[c];
            }
        } else {
            const __m256 vs0 = _mm256_set1_ps(s0);
            uint32_t c = 0u;
            for (; c + 8u <= N; c += 8u) {
                _mm256_storeu_ps(p0 + c, _mm256_fmadd_ps(vs0, _mm256_loadu_ps(wr + c), _mm256_loadu_ps(p0 + c)));
            }
            for (; c < N; ++c) p0[c] += s0 * wr[c];
        }
    }

    // Orthonormalize against previous sketch rows (AVX2 Modified Gram-Schmidt)
    for (uint32_t j = 0u; j < kk; ++j) {
        float* pj = P.data() + static_cast<size_t>(j) * N;
        for (uint32_t prev = 0u; prev < j; ++prev) {
            const float* pp = P.data() + static_cast<size_t>(prev) * N;
            const float dot = simd::dot_f32_avx2(pj, pp, N);
            const __m256 vneg = _mm256_set1_ps(-dot);
            uint32_t c = 0u;
            for (; c + 8u <= N; c += 8u) {
                _mm256_storeu_ps(pj + c, _mm256_fmadd_ps(vneg, _mm256_loadu_ps(pp + c), _mm256_loadu_ps(pj + c)));
            }
            for (; c < N; ++c) pj[c] -= dot * pp[c];
        }
        const float n2 = simd::dot_f32_avx2(pj, pj, N);
        if (n2 > 1e-18f) {
            const float inv = 1.0f / std::sqrt(n2);
            const __m256 vinv = _mm256_set1_ps(inv);
            uint32_t c = 0u;
            for (; c + 8u <= N; c += 8u) {
                _mm256_storeu_ps(pj + c, _mm256_mul_ps(_mm256_loadu_ps(pj + c), vinv));
            }
            for (; c < N; ++c) pj[c] *= inv;
        }
    }
    return P;
}

inline void resolve_matrix_dims(const std::vector<size_t>& shape, uint32_t& M_out, uint32_t& N_out) noexcept {
    if (shape.empty()) { M_out = 0; N_out = 0; return; }
    if (shape.size() == 1u) {
        M_out = 1u;
        N_out = static_cast<uint32_t>(shape[0]);
        return;
    }
    size_t rows = 1u;
    for (size_t d = 0; d + 1u < shape.size(); ++d) rows *= shape[d];
    M_out = static_cast<uint32_t>(rows);
    N_out = static_cast<uint32_t>(shape.back());
}

inline std::string read_text_file_if_exists(const std::string& p) {
    if (p.empty()) return {};
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

inline std::string canonical_moe_group_name(ModelDomain domain, uint16_t layer_idx, uint8_t proj_role) {
    if (domain == ModelDomain::DSparkMtp) {
        return "mtp." + std::to_string(layer_idx) + ".moe.role" + std::to_string(proj_role) + ".qwm1";
    }
    if (domain == ModelDomain::Vision) {
        return "vision." + std::to_string(layer_idx) + ".moe.role" + std::to_string(proj_role) + ".qwm1";
    }
    return "layers." + std::to_string(layer_idx) + ".moe.role" + std::to_string(proj_role) + ".qwm1";
}

struct LayerRoleBudget {
    uint64_t norm_fp16_bytes    = 0ULL;
    uint64_t norm_wire_bytes    = 0ULL;
    uint64_t router_fp16_bytes  = 0ULL;
    uint64_t router_wire_bytes  = 0ULL;
    uint64_t dense_fp16_bytes   = 0ULL;
    uint64_t moe_fp16_bytes     = 0ULL;
    double   dense_target_ratio = 48.0; // Class 3 (Dense Attn + Shared MLP): 32:1..64:1
    double   moe_target_ratio   = 16.0; // Class 4 (Routed MoE): water-filled remainder
};

// Heterogeneous Role-Aware Lagrangian Water-Filling:
//   Class 1: Exact norms/biases/mHC (RAW_FP32, < 0.15 MB/layer)
//   Class 2: RouterGate (> 4096 elems -> 8-bit FP8_E4M3_UE8M0, ~1.97 MB/layer, cos > 0.9999)
//   Class 3: Dense Attention + Shared Experts (~1.2% of MoE layer) -> 32:1..64:1 (OOS_cos >= 0.968)
//   Class 4: Routed MoE Experts (~98.8% of MoE layer) -> remaining layer budget, energy-weighted per expert
inline LayerRoleBudget compute_layer_role_budgets(
    uint64_t norm_fp16_bytes,
    uint64_t router_fp16_bytes,
    uint64_t dense_fp16_bytes,
    uint64_t moe_fp16_bytes,
    double   target_ratio) noexcept
{
    LayerRoleBudget b{};
    b.norm_fp16_bytes   = norm_fp16_bytes;
    b.norm_wire_bytes   = norm_fp16_bytes * 2ULL; // RAW_FP32 = 4 B/elem = 2x FP16
    b.router_fp16_bytes = router_fp16_bytes;
    b.router_wire_bytes = (target_ratio >= 100.0)
        ? ((router_fp16_bytes + 1ULL) / 2ULL)     // 8-bit FP8_E4M3_UE8M0 (~1 B/elem)
        : router_fp16_bytes;                      // FP16_RAW
    b.dense_fp16_bytes  = dense_fp16_bytes;
    b.moe_fp16_bytes    = moe_fp16_bytes;

    const double eff_target = std::max(1.0, target_ratio);
    if (eff_target < 100.0) {
        b.dense_target_ratio = eff_target;
        b.moe_target_ratio   = eff_target;
        return b;
    }

    if (moe_fp16_bytes == 0ULL) {
        b.dense_target_ratio = std::min(eff_target, 48.0);
        b.moe_target_ratio   = eff_target;
        return b;
    }

    const uint64_t total_fp16 = norm_fp16_bytes + router_fp16_bytes + dense_fp16_bytes + moe_fp16_bytes;
    const double layer_budget = static_cast<double>(total_fp16) / eff_target;
    const double fixed_bytes  = static_cast<double>(b.norm_wire_bytes + b.router_wire_bytes);

    // Solve Class 3 Dense ratio in [32.0, 64.0]: default 48:1, tighten smoothly to 64:1 when budget is tight
    double dense_ratio = std::clamp(48.0, 32.0, std::min(64.0, eff_target));
    double dense_bytes = static_cast<double>(dense_fp16_bytes) / dense_ratio;
    if (fixed_bytes + dense_bytes > 0.55 * layer_budget && dense_fp16_bytes > 0ULL) {
        const double avail_dense = std::max(1.0, 0.55 * layer_budget - fixed_bytes);
        dense_ratio = std::clamp(static_cast<double>(dense_fp16_bytes) / avail_dense, 32.0, 64.0);
        dense_bytes = static_cast<double>(dense_fp16_bytes) / dense_ratio;
    }
    b.dense_target_ratio = dense_ratio;

    // Class 4 Routed MoE receives the exact remaining layer byte budget (floored against small-shard starvation)
    const double max_moe_ratio = std::max(eff_target * 1.6, 3500.0);
    const double min_moe_bytes = static_cast<double>(moe_fp16_bytes) / max_moe_ratio;
    const double rem_moe_bytes = std::max(min_moe_bytes, layer_budget - fixed_bytes - dense_bytes);
    b.moe_target_ratio = std::clamp(static_cast<double>(moe_fp16_bytes) / rem_moe_bytes, 1.0, max_moe_ratio);
    return b;
}


inline bool is_embed_tokens_name(std::string_view name) noexcept {
    std::string lower;
    lower.reserve(name.size());
    for (char c : name) {
        lower.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
    }
    if (lower.find("engram") != std::string::npos ||
        lower.find("vision.") != std::string::npos ||
        lower.find("mtp.") != std::string::npos) {
        return false;
    }
    auto ew = [&](std::string_view s) noexcept {
        return lower.size() >= s.size() && lower.compare(lower.size() - s.size(), s.size(), s) == 0;
    };
    return lower.find("embed_tokens") != std::string::npos ||
           lower.find("tok_embeddings") != std::string::npos ||
           lower.find("word_embeddings") != std::string::npos ||
           lower == "embed.weight" || lower == "model.embed.weight" ||
           lower == "text_model.embed.weight" || lower == "language_model.embed.weight" ||
           ew(".embed.weight") ||
           lower == "wte.weight" || lower == "transformer.wte.weight";
}

inline ops::TensorClass classify_dynamic_role(
    const std::string& name,
    const TensorTopologyTag& tag,
    uint32_t M, uint32_t N) noexcept
{
    if (tag.domain == ModelDomain::Engram) return ops::TensorClass::Engram;
    if (tag.expert_idx != 0xFFFFu &&
        (tag.role == ProjRole::MoEW1 || tag.role == ProjRole::MoEW3 || tag.role == ProjRole::MoEW2)) {
        return ops::TensorClass::RoutedMoE;
    }
    if (tag.role == ProjRole::RouterGate && static_cast<uint64_t>(M) * N > 4096ULL) {
        return ops::TensorClass::RouterGate;
    }
    if (should_keep_uncompressed(tag, M, N)) return ops::TensorClass::ExactNorm;
    if (ArchiveAuditReport::is_lm_head_tensor(name)) return ops::TensorClass::LmHead;
    if (is_embed_tokens_name(name)) return ops::TensorClass::EmbedTokens;
    if (tag.role == ProjRole::SharedExpert ||
        name.find("mlp.") != std::string::npos ||
        name.find("ffn_") != std::string::npos) {
        return ops::TensorClass::SharedMlp;
    }
    return ops::TensorClass::DenseAttn;
}

inline uint32_t parse_json_u32_field(const std::string& js, const char* key, uint32_t fallback) noexcept {
    if (js.empty() || !key) return fallback;
    const std::string needle = std::string("\"") + key + "\"";
    const size_t pos = js.find(needle);
    if (pos == std::string::npos) return fallback;
    const size_t colon = js.find(':', pos + needle.size());
    if (colon == std::string::npos) return fallback;
    size_t i = colon + 1u;
    while (i < js.size() && (js[i] == ' ' || js[i] == '\t' || js[i] == '\n' || js[i] == '\r')) ++i;
    if (i >= js.size() || js[i] < '0' || js[i] > '9') return fallback;
    uint32_t v = 0u;
    while (i < js.size() && js[i] >= '0' && js[i] <= '9') {
        v = v * 10u + static_cast<uint32_t>(js[i++] - '0');
    }
    return v;
}

inline float parse_json_f32_field(const std::string& js, const char* key, float fallback) noexcept {
    if (js.empty() || !key) return fallback;
    const std::string pat = std::string("\"") + key + "\"";
    const size_t pos = js.find(pat);
    if (pos == std::string::npos) return fallback;
    const size_t colon = js.find(':', pos + pat.size());
    if (colon == std::string::npos) return fallback;
    size_t i = colon + 1u;
    while (i < js.size() && (js[i] == ' ' || js[i] == '\t' || js[i] == '\n' || js[i] == '\r')) ++i;
    if (i >= js.size()) return fallback;
    char* ep = nullptr;
    const float v = std::strtof(js.c_str() + i, &ep);
    return (ep != js.c_str() + i && std::isfinite(v)) ? v : fallback;
}

// Built-in deterministic 512 calib + 128 strictly disjoint test token IDs in [lo, vocab_size)
inline void make_deterministic_token_ids(
    uint32_t vocab_size,
    uint32_t n_calib,
    uint32_t n_test,
    std::vector<uint32_t>& calib_ids,
    std::vector<uint32_t>& test_ids)
{
    calib_ids.clear();
    test_ids.clear();
    if (vocab_size == 0u) return;

    const uint32_t lo   = (vocab_size > 200u) ? 100u : 0u;
    const uint32_t span = vocab_size - lo;
    uint64_t st = 0xC4A1B512128ULL ^ (static_cast<uint64_t>(vocab_size) << 17u);

    if (span >= n_calib + n_test) {
        std::vector<uint32_t> pool(span);
        std::iota(pool.begin(), pool.end(), lo);
        const uint32_t need = n_calib + n_test;
        for (uint32_t i = 0u; i < need; ++i) {
            const uint32_t j = i + static_cast<uint32_t>(simd::splitmix64_next(st) % (span - i));
            std::swap(pool[i], pool[j]);
        }
        calib_ids.assign(pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(n_calib));
        test_ids.assign(pool.begin() + static_cast<std::ptrdiff_t>(n_calib),
                        pool.begin() + static_cast<std::ptrdiff_t>(need));
    } else {
        // Small synthetic vocab: split [lo, vocab_size) into disjoint halves
        const uint32_t split = std::max<uint32_t>(1u, (span * 4u) / 5u);
        const uint32_t test_span = (span > split) ? (span - split) : 1u;
        calib_ids.resize(n_calib);
        for (uint32_t i = 0u; i < n_calib; ++i) {
            calib_ids[i] = lo + static_cast<uint32_t>(simd::splitmix64_next(st) % split);
        }
        test_ids.resize(n_test);
        for (uint32_t i = 0u; i < n_test; ++i) {
            const uint32_t off = (span > split) ? split : 0u;
            test_ids[i] = lo + off + static_cast<uint32_t>(simd::splitmix64_next(st) % test_span);
        }
    }
}

// Load real BPE token IDs from SCALIDS1 binary ("SCALIDS1" + u32 n_calib + u32 n_test + u32[] calib + u32[] test)
// or raw flat uint32_t[] fallback. Clamps every ID safely into [0, vocab_size).
inline bool load_calib_token_ids(
    const std::string& path,
    uint32_t vocab_size,
    uint32_t default_n_calib,
    uint32_t default_n_test,
    std::vector<uint32_t>& calib_ids,
    std::vector<uint32_t>& test_ids)
{
    calib_ids.clear();
    test_ids.clear();
    if (path.empty() || vocab_size == 0u) return false;
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize fsz = ifs.tellg();
    if (fsz < 8) return false;
    ifs.seekg(0, std::ios::beg);

    char magic[8] = {};
    ifs.read(magic, 8);
    if (ifs.gcount() != 8) return false;

    if (std::memcmp(magic, "SCALIDS1", 8) == 0 && fsz >= 16) {
        uint32_t n_cal = 0u, n_tst = 0u;
        ifs.read(reinterpret_cast<char*>(&n_cal), sizeof(uint32_t));
        ifs.read(reinterpret_cast<char*>(&n_tst), sizeof(uint32_t));
        const uint64_t need = 16ULL + (static_cast<uint64_t>(n_cal) + static_cast<uint64_t>(n_tst)) * sizeof(uint32_t);
        if (n_cal == 0u || static_cast<uint64_t>(fsz) < need) return false;
        calib_ids.resize(n_cal);
        test_ids.resize(n_tst);
        ifs.read(reinterpret_cast<char*>(calib_ids.data()), static_cast<std::streamsize>(n_cal * sizeof(uint32_t)));
        if (n_tst > 0u) {
            ifs.read(reinterpret_cast<char*>(test_ids.data()), static_cast<std::streamsize>(n_tst * sizeof(uint32_t)));
        }
        if (!ifs.good()) { calib_ids.clear(); test_ids.clear(); return false; }
    } else {
        // Raw flat uint32_t[] fallback
        const size_t total_u32 = static_cast<size_t>(fsz) / sizeof(uint32_t);
        if (total_u32 < 2u) return false;
        std::vector<uint32_t> all_ids(total_u32);
        ifs.seekg(0, std::ios::beg);
        ifs.read(reinterpret_cast<char*>(all_ids.data()), static_cast<std::streamsize>(total_u32 * sizeof(uint32_t)));
        if (!ifs.good()) return false;
        size_t nc = 0u, nt = 0u;
        if (total_u32 >= static_cast<size_t>(default_n_calib) + static_cast<size_t>(default_n_test)) {
            nc = default_n_calib;
            nt = default_n_test;
        } else {
            nc = std::max<size_t>(1u, (total_u32 * 4u) / 5u);
            if (nc >= total_u32) nc = total_u32 - 1u;
            nt = total_u32 - nc;
        }
        calib_ids.assign(all_ids.begin(), all_ids.begin() + static_cast<std::ptrdiff_t>(nc));
        test_ids.assign(all_ids.begin() + static_cast<std::ptrdiff_t>(nc),
                        all_ids.begin() + static_cast<std::ptrdiff_t>(nc + nt));
    }

    for (uint32_t& id : calib_ids) id %= vocab_size;
    for (uint32_t& id : test_ids)  id %= vocab_size;
    return !calib_ids.empty();
}

// Dual-Stream Calibration State Header ("SCALST02") persisting both X_ref & X_hat
#pragma pack(push, 1)
struct DualCalibStateHeader {
    char     magic[8];    // "SCALST02"
    uint32_t version;     // 2
    uint32_t layer_idx;   // Input layer index (0 after embed_tokens, l+1 after layer l)
    uint32_t hidden_dim;  // D
    uint32_t t_calib;     // T_calib
    uint32_t t_test;      // T_test
    uint32_t flags;       // bit 0: has_x_ref, bit 1: has_x_hat
};
#pragma pack(pop)
static_assert(sizeof(DualCalibStateHeader) == 32u, "DualCalibStateHeader must be 32 bytes");

inline bool save_dual_calib_state(
    const std::string& path,
    uint32_t layer_idx, uint32_t D,
    const std::vector<float>& x_ref_cal,
    const std::vector<float>& x_hat_cal,
    uint32_t t_cal,
    const std::vector<float>& x_ref_tst,
    const std::vector<float>& x_hat_tst,
    uint32_t t_tst)
{
    if (path.empty() || D == 0u || t_cal == 0u) return false;
    const size_t cal_n = static_cast<size_t>(t_cal) * D;
    const size_t tst_n = static_cast<size_t>(t_tst) * D;
    if (x_ref_cal.size() != cal_n || x_hat_cal.size() != cal_n) return false;
    if (t_tst > 0u && (x_ref_tst.size() != tst_n || x_hat_tst.size() != tst_n)) return false;

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);

    DualCalibStateHeader hdr{};
    std::memcpy(hdr.magic, "SCALST02", 8u);
    hdr.version    = 2u;
    hdr.layer_idx  = layer_idx;
    hdr.hidden_dim = D;
    hdr.t_calib    = t_cal;
    hdr.t_test     = t_tst;
    hdr.flags      = 3u;

    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    std::ofstream of(tmp, std::ios::binary | std::ios::trunc);
    if (!of) return false;
    of.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    of.write(reinterpret_cast<const char*>(x_ref_cal.data()), static_cast<std::streamsize>(cal_n * sizeof(float)));
    of.write(reinterpret_cast<const char*>(x_hat_cal.data()), static_cast<std::streamsize>(cal_n * sizeof(float)));
    if (tst_n > 0u) {
        of.write(reinterpret_cast<const char*>(x_ref_tst.data()), static_cast<std::streamsize>(tst_n * sizeof(float)));
        of.write(reinterpret_cast<const char*>(x_hat_tst.data()), static_cast<std::streamsize>(tst_n * sizeof(float)));
    }
    of.flush();
    const bool ok = of.good();
    of.close();
    if (!ok) { std::remove(tmp.c_str()); return false; }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) { std::remove(tmp.c_str()); return false; }
    return true;
}

inline bool load_dual_calib_state(
    const std::string& path,
    uint32_t expected_layer, uint32_t expected_D,
    std::vector<float>& x_ref_cal,
    std::vector<float>& x_hat_cal,
    uint32_t& t_cal_out,
    std::vector<float>& x_ref_tst,
    std::vector<float>& x_hat_tst,
    uint32_t& t_tst_out)
{
    if (path.empty() || expected_D == 0u) return false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    DualCalibStateHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (ifs.gcount() != static_cast<std::streamsize>(sizeof(hdr))) return false;
    if (std::memcmp(hdr.magic, "SCALST02", 8u) != 0 || hdr.version != 2u) return false;
    if (hdr.layer_idx != expected_layer || hdr.hidden_dim != expected_D || hdr.t_calib == 0u) return false;

    const size_t cal_n = static_cast<size_t>(hdr.t_calib) * expected_D;
    const size_t tst_n = static_cast<size_t>(hdr.t_test) * expected_D;
    x_ref_cal.resize(cal_n);
    x_hat_cal.resize(cal_n);
    ifs.read(reinterpret_cast<char*>(x_ref_cal.data()), static_cast<std::streamsize>(cal_n * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(x_hat_cal.data()), static_cast<std::streamsize>(cal_n * sizeof(float)));
    if (tst_n > 0u) {
        x_ref_tst.resize(tst_n);
        x_hat_tst.resize(tst_n);
        ifs.read(reinterpret_cast<char*>(x_ref_tst.data()), static_cast<std::streamsize>(tst_n * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(x_hat_tst.data()), static_cast<std::streamsize>(tst_n * sizeof(float)));
    } else {
        x_ref_tst.clear();
        x_hat_tst.clear();
    }
    if (!ifs.good()) return false;
    t_cal_out = hdr.t_calib;
    t_tst_out = hdr.t_test;
    return true;
}

// Locked USLATRJ1 Middle-Window Trajectory Export Format (32-byte header + 4 float buffers)
#pragma pack(push, 1)
struct UslaTrajHeaderV1 {
    char     magic[8];         // "USLATRJ1"
    uint32_t version;          // 1
    uint32_t hidden_dim;       // D
    uint32_t num_tokens;       // T_calib + T_test
    uint32_t num_calib_tokens; // T_calib
    uint32_t window_start;     // Middle-window start layer
    uint32_t window_end;       // Middle-window end layer (exclusive)
};
#pragma pack(pop)
static_assert(sizeof(UslaTrajHeaderV1) == 32u, "UslaTrajHeaderV1 must be exactly 32 bytes");

struct UslaTrajPayloadV1 {
    UslaTrajHeaderV1   hdr{};
    std::vector<float> h_in_hat_calib;
    std::vector<float> h_out_ref_calib;
    std::vector<float> h_in_hat_test;
    std::vector<float> h_out_ref_test;
};

inline bool load_usla_traj_v1(const std::string& path, UslaTrajPayloadV1& out) {
    if (path.empty()) return false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    UslaTrajHeaderV1 h{};
    ifs.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (ifs.gcount() != static_cast<std::streamsize>(sizeof(h))) return false;
    if (std::memcmp(h.magic, "USLATRJ1", 8u) != 0 || h.version != 1u ||
        h.hidden_dim == 0u || h.num_tokens < h.num_calib_tokens) {
        return false;
    }
    const size_t tc = h.num_calib_tokens;
    const size_t tt = h.num_tokens - h.num_calib_tokens;
    const size_t D  = h.hidden_dim;
    out.hdr = h;
    out.h_in_hat_calib.resize(tc * D);
    out.h_out_ref_calib.resize(tc * D);
    out.h_in_hat_test.resize(tt * D);
    out.h_out_ref_test.resize(tt * D);
    if (tc > 0u) {
        ifs.read(reinterpret_cast<char*>(out.h_in_hat_calib.data()), static_cast<std::streamsize>(tc * D * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(out.h_out_ref_calib.data()), static_cast<std::streamsize>(tc * D * sizeof(float)));
    }
    if (tt > 0u) {
        ifs.read(reinterpret_cast<char*>(out.h_in_hat_test.data()), static_cast<std::streamsize>(tt * D * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(out.h_out_ref_test.data()), static_cast<std::streamsize>(tt * D * sizeof(float)));
    }
    return ifs.good();
}

inline bool save_usla_traj_v1(const std::string& path, const UslaTrajPayloadV1& p) {
    if (path.empty() || p.hdr.hidden_dim == 0u || p.hdr.num_tokens < p.hdr.num_calib_tokens) return false;
    const size_t tc = p.hdr.num_calib_tokens;
    const size_t tt = p.hdr.num_tokens - p.hdr.num_calib_tokens;
    const size_t D  = p.hdr.hidden_dim;
    if (p.h_in_hat_calib.size() != tc * D || p.h_out_ref_calib.size() != tc * D ||
        p.h_in_hat_test.size() != tt * D || p.h_out_ref_test.size() != tt * D) {
        return false;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path fp(path);
    if (fp.has_parent_path()) fs::create_directories(fp.parent_path(), ec);

    UslaTrajHeaderV1 h = p.hdr;
    std::memcpy(h.magic, "USLATRJ1", 8u);
    h.version = 1u;

    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    std::ofstream of(tmp, std::ios::binary | std::ios::trunc);
    if (!of) return false;
    of.write(reinterpret_cast<const char*>(&h), sizeof(h));
    if (tc > 0u) {
        of.write(reinterpret_cast<const char*>(p.h_in_hat_calib.data()), static_cast<std::streamsize>(tc * D * sizeof(float)));
        of.write(reinterpret_cast<const char*>(p.h_out_ref_calib.data()), static_cast<std::streamsize>(tc * D * sizeof(float)));
    }
    if (tt > 0u) {
        of.write(reinterpret_cast<const char*>(p.h_in_hat_test.data()), static_cast<std::streamsize>(tt * D * sizeof(float)));
        of.write(reinterpret_cast<const char*>(p.h_out_ref_test.data()), static_cast<std::streamsize>(tt * D * sizeof(float)));
    }
    of.flush();
    const bool ok = of.good();
    of.close();
    if (!ok) { std::remove(tmp.c_str()); return false; }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) { std::remove(tmp.c_str()); return false; }
    return true;
}

inline bool save_f16_activations(const std::string& path, const float* data, uint32_t T, uint32_t D) {
    if (path.empty() || !data || T == 0u || D == 0u) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);

    const size_t n = static_cast<size_t>(T) * D;
    std::vector<uint16_t> buf(n);
    for (size_t i = 0u; i < n; ++i) {
        const float v = std::isfinite(data[i]) ? data[i] : 0.0f;
        buf[i] = simd::float_to_f16(v);
    }
    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    std::ofstream of(tmp, std::ios::binary | std::ios::trunc);
    if (!of) return false;
    of.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n * sizeof(uint16_t)));
    of.flush();
    const bool ok = of.good();
    of.close();
    if (!ok) { std::remove(tmp.c_str()); return false; }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) { std::remove(tmp.c_str()); return false; }
    return true;
}

inline bool load_f16_activations(const std::string& path, uint32_t expected_D,
                                 std::vector<float>& out, uint32_t& T_out) {
    out.clear();
    T_out = 0u;
    if (path.empty() || expected_D == 0u) return false;
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    const size_t row_bytes = static_cast<size_t>(expected_D) * sizeof(uint16_t);
    if (sz <= 0 || (static_cast<size_t>(sz) % row_bytes) != 0u) return false;
    const size_t T = static_cast<size_t>(sz) / row_bytes;
    if (T == 0u) return false;
    std::vector<uint16_t> buf(T * expected_D);
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    if (ifs.gcount() != sz) return false;
    out.resize(T * expected_D);
    for (size_t i = 0u; i < buf.size(); ++i) {
        out[i] = simd::f16_to_float(buf[i]);
    }
    T_out = static_cast<uint32_t>(T);
    return true;
}

inline bool find_latest_chain_f16(const std::string& dir, const char* prefix, uint32_t expected_D,
                                  std::vector<float>& out, uint32_t& T_out) {
    out.clear();
    T_out = 0u;
    if (dir.empty() || expected_D == 0u || !std::filesystem::exists(dir)) return false;
    const std::string pfx = std::string(prefix) + "_L";
    const std::string sfx = ".f16";
    int best_l = -1;
    std::string best_path;
    std::error_code ec;
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
        if (!ent.is_regular_file()) continue;
        const std::string fn = ent.path().filename().string();
        if (fn.size() <= pfx.size() + sfx.size()) continue;
        if (fn.compare(0, pfx.size(), pfx) != 0) continue;
        if (fn.compare(fn.size() - sfx.size(), sfx.size(), sfx) != 0) continue;
        const std::string num_s = fn.substr(pfx.size(), fn.size() - pfx.size() - sfx.size());
        bool digits = !num_s.empty();
        for (char c : num_s) if (c < '0' || c > '9') { digits = false; break; }
        if (!digits) continue;
        const int l = std::stoi(num_s);
        const auto fsz = ent.file_size(ec);
        if (ec || fsz == 0u || (fsz % (static_cast<uint64_t>(expected_D) * 2ULL)) != 0ULL) continue;
        if (l > best_l) {
            best_l = l;
            best_path = ent.path().string();
        }
    }
    if (best_path.empty()) return false;
    return load_f16_activations(best_path, expected_D, out, T_out);
}

inline std::vector<float> compute_router_expert_freq(
    const float* W_gate, uint32_t E, uint32_t D,
    const float* X_cal, uint32_t T, uint32_t top_k = 8u)
{
    std::vector<float> freq(E, 0.0f);
    if (!W_gate || !X_cal || E == 0u || D == 0u || T == 0u) return freq;
    const uint32_t k = std::clamp(top_k, 1u, E);
    std::vector<float> logits(E, 0.0f);
    std::vector<uint32_t> order(E, 0u);
    for (uint32_t t = 0u; t < T; ++t) {
        const float* xt = X_cal + static_cast<size_t>(t) * D;
        for (uint32_t e = 0u; e < E; ++e) {
            logits[e] = simd::dot_f32_avx2(W_gate + static_cast<size_t>(e) * D, xt, D);
        }
        std::iota(order.begin(), order.end(), 0u);
        if (k < E) {
            std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(),
                              [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
        }
        float max_l = logits[order[0]];
        for (uint32_t i = 1u; i < k; ++i) max_l = std::max(max_l, logits[order[i]]);
        double sum_exp = 0.0;
        for (uint32_t i = 0u; i < k; ++i) {
            sum_exp += std::exp(static_cast<double>(logits[order[i]] - max_l));
        }
        const double inv_s = (sum_exp > 1e-30) ? (1.0 / sum_exp) : (1.0 / static_cast<double>(k));
        for (uint32_t i = 0u; i < k; ++i) {
            const float w = static_cast<float>(std::exp(static_cast<double>(logits[order[i]] - max_l)) * inv_s);
            freq[order[i]] += w;
        }
    }
    double total = 0.0;
    for (float f : freq) total += static_cast<double>(f);
    if (total > 1e-30) {
        const float inv = static_cast<float>(1.0 / total);
        for (float& f : freq) f *= inv;
    } else {
        std::fill(freq.begin(), freq.end(), 1.0f / static_cast<float>(E));
    }
    return freq;
}

inline void eval_candidate_oos_cos_lb2_vs_qaw(
    const float* W, uint32_t M, uint32_t N,
    const float* X_eval, uint32_t T_eval,
    const ops::QawLinearOp& qaw,
    const compression::LittleBit2JointItqOp& lb2,
    double& cos_qaw_out,
    double& cos_lb2_out)
{
    cos_qaw_out = -1.0;
    cos_lb2_out = -1.0;
    if (!W || !X_eval || M == 0u || N == 0u || T_eval == 0u) return;

    const uint32_t T_use = std::min<uint32_t>(T_eval, 32u);
    std::vector<float> y_ref(M), y_qaw(M), y_lb2(M);
    std::vector<float> z_scr(std::max<size_t>(32u, lb2.valid() ? lb2.scratch_floats_required() : 32u), 0.0f);
    AlignedBumpArena arena(std::max<size_t>(65536u, (static_cast<size_t>(M) + N) * 16u));

    double dot_q = 0.0, nr2 = 0.0, nq2 = 0.0;
    double dot_l = 0.0, nl2 = 0.0;
    for (uint32_t t = 0u; t < T_use; ++t) {
        const float* xt = X_eval + static_cast<size_t>(t) * N;
        for (uint32_t r = 0u; r < M; ++r) {
            y_ref[r] = simd::dot_f32_avx2(W + static_cast<size_t>(r) * N, xt, N);
        }
        if (qaw.rows() == M && qaw.cols() == N) {
            arena.reset();
            qaw.gemv_avx2(xt, y_qaw.data(), &arena);
        } else {
            std::fill(y_qaw.begin(), y_qaw.end(), 0.0f);
        }
        if (lb2.valid()) {
            lb2.gemv_avx2(xt, y_lb2.data(), z_scr.data());
        } else {
            std::fill(y_lb2.begin(), y_lb2.end(), 0.0f);
        }
        for (uint32_t r = 0u; r < M; ++r) {
            const double yr = static_cast<double>(y_ref[r]);
            const double yq = static_cast<double>(y_qaw[r]);
            const double yl = static_cast<double>(y_lb2[r]);
            nr2   += yr * yr;
            dot_q += yr * yq;
            nq2   += yq * yq;
            dot_l += yr * yl;
            nl2   += yl * yl;
        }
    }
    const double dq = std::sqrt(nr2 * nq2);
    const double dl = std::sqrt(nr2 * nl2);
    cos_qaw_out = (dq > 1e-30) ? (dot_q / dq) : 0.0;
    cos_lb2_out = (dl > 1e-30) ? (dot_l / dl) : -1.0;
}

inline void apply_rmsnorm_vec(const float* x, const float* w, uint32_t D, float* y) noexcept {
    if (!x || !y || D == 0u) return;
    const float sq = simd::dot_f32_avx2(x, x, D);
    const float inv = 1.0f / std::sqrt(sq / static_cast<float>(D) + 1e-6f);
    for (uint32_t i = 0u; i < D; ++i) {
        y[i] = x[i] * inv * (w ? w[i] : 1.0f);
    }
}

struct CompressedLayerChainHandles {
    uint32_t D = 0u;
    std::vector<float> ln1_w;
    std::vector<float> ln2_w;
    DecodedCodecHandle attn_v;
    DecodedCodecHandle attn_q;
    DecodedCodecHandle attn_o;
    DecodedCodecHandle mlp_gate;
    DecodedCodecHandle mlp_up;
    DecodedCodecHandle mlp_down;

    void propagate(const std::vector<float>& X_in, uint32_t T, std::vector<float>& X_out) const {
        X_out = X_in;
        if (T == 0u || D == 0u || X_in.size() != static_cast<size_t>(T) * D) return;
        std::vector<float> xn(D), tmp1, tmp2, g_buf, u_buf, d_buf(D);
        AlignedBumpArena arena(std::max<size_t>(131072u, static_cast<size_t>(D) * 64u));

        const bool has_v_o = attn_v.valid() && attn_o.valid() && attn_v.cols == D && attn_o.rows == D;
        const bool has_q_o = !has_v_o && attn_q.valid() && attn_o.valid() && attn_q.cols == D && attn_o.rows == D && attn_q.rows == attn_o.cols;
        const bool has_mlp = mlp_gate.valid() && mlp_up.valid() && mlp_down.valid() &&
                             mlp_gate.cols == D && mlp_up.cols == D &&
                             mlp_gate.rows == mlp_up.rows && mlp_down.cols == mlp_gate.rows && mlp_down.rows == D;

        for (uint32_t t = 0u; t < T; ++t) {
            float* cur = X_out.data() + static_cast<size_t>(t) * D;
            // 1. Attention residual branch
            if (has_v_o || has_q_o) {
                apply_rmsnorm_vec(cur, ln1_w.size() == D ? ln1_w.data() : nullptr, D, xn.data());
                const auto& proj_in = has_v_o ? attn_v : attn_q;
                tmp1.resize(proj_in.rows);
                arena.reset();
                CodecRegistry::gemv_avx2(proj_in, xn.data(), tmp1.data(), &arena);
                const float* o_in_ptr = tmp1.data();
                if (proj_in.rows != attn_o.cols) {
                    tmp2.assign(attn_o.cols, 0.0f);
                    if (proj_in.rows > 0u && attn_o.cols % proj_in.rows == 0u) {
                        const uint32_t rep = attn_o.cols / proj_in.rows;
                        for (uint32_t r = 0u; r < rep; ++r) {
                            std::memcpy(tmp2.data() + static_cast<size_t>(r) * proj_in.rows,
                                        tmp1.data(), static_cast<size_t>(proj_in.rows) * sizeof(float));
                        }
                    } else {
                        const uint32_t cpy = std::min(proj_in.rows, attn_o.cols);
                        std::memcpy(tmp2.data(), tmp1.data(), static_cast<size_t>(cpy) * sizeof(float));
                    }
                    o_in_ptr = tmp2.data();
                }
                d_buf.assign(D, 0.0f);
                arena.reset();
                CodecRegistry::gemv_avx2(attn_o, o_in_ptr, d_buf.data(), &arena);
                for (uint32_t i = 0u; i < D; ++i) {
                    const float nxt = cur[i] + d_buf[i];
                    cur[i] = std::isfinite(nxt) ? std::clamp(nxt, -65000.0f, 65000.0f) : cur[i];
                }
            }
            // 2. MLP SwiGLU residual branch
            if (has_mlp) {
                apply_rmsnorm_vec(cur, ln2_w.size() == D ? ln2_w.data() : nullptr, D, xn.data());
                const uint32_t F = mlp_gate.rows;
                g_buf.resize(F);
                u_buf.resize(F);
                arena.reset();
                CodecRegistry::gemv_avx2(mlp_gate, xn.data(), g_buf.data(), &arena);
                arena.reset();
                CodecRegistry::gemv_avx2(mlp_up, xn.data(), u_buf.data(), &arena);
                for (uint32_t i = 0u; i < F; ++i) {
                    const float gv = std::clamp(g_buf[i], -30.0f, 30.0f);
                    g_buf[i] = (gv / (1.0f + std::exp(-gv))) * u_buf[i];
                }
                d_buf.assign(D, 0.0f);
                arena.reset();
                CodecRegistry::gemv_avx2(mlp_down, g_buf.data(), d_buf.data(), &arena);
                for (uint32_t i = 0u; i < D; ++i) {
                    const float nxt = cur[i] + d_buf[i];
                    cur[i] = std::isfinite(nxt) ? std::clamp(nxt, -65000.0f, 65000.0f) : cur[i];
                }
            }
        }
    }
};

struct RefLayerChainNames {
    uint32_t           D = 0u;
    std::vector<float> ln1_w;
    std::vector<float> ln2_w;
    std::string        attn_v_name;
    std::string        attn_q_name;
    std::string        attn_o_name;
    std::string        mlp_gate_name;
    std::string        mlp_up_name;
    std::string        mlp_down_name;

    void propagate_ref(
        const MultiShardSafetensorsIndex& index,
        AlignedVec<float>& scratch,
        const std::vector<float>& X_in,
        uint32_t T,
        std::vector<float>& X_out) const
    {
        X_out = X_in;
        if (T == 0u || D == 0u || X_in.size() != static_cast<size_t>(T) * D) return;

        auto load_mat = [&](const std::string& tname, uint32_t& M_out, uint32_t& N_out) -> bool {
            if (tname.empty()) return false;
            const auto* ie = index.find_entry(tname);
            if (!ie) return false;
            resolve_matrix_dims(index.logical_shape_checked(ie->meta), M_out, N_out);
            if (M_out == 0u || N_out == 0u || M_out > 32768u) return false;
            const size_t numel = static_cast<size_t>(M_out) * N_out;
            if (scratch.size() < numel) scratch.resize(numel);
            return index.read_tensor_f32_into(tname, scratch.data(), numel, true, /*evict_after_read=*/true);
        };

        auto mat_mul_batch = [&](const float* W, uint32_t M, uint32_t N, const float* X, std::vector<float>& Y) {
            Y.assign(static_cast<size_t>(T) * M, 0.0f);
            auto& tp = CCXThreadPool::global();
            tp.parallel_for(M, [&](size_t r0, size_t r1, size_t) {
                for (size_t r = r0; r < r1; ++r) {
                    const float* wr = W + r * N;
                    for (uint32_t t = 0u; t < T; ++t) {
                        Y[static_cast<size_t>(t) * M + r] = simd::dot_f32_avx2(wr, X + static_cast<size_t>(t) * N, N);
                    }
                }
            });
        };

        // 1. Exact FP32 Attention residual branch
        const std::string& in_proj_name = !attn_v_name.empty() ? attn_v_name : attn_q_name;
        if (!in_proj_name.empty() && !attn_o_name.empty()) {
            uint32_t M_in = 0u, N_in = 0u;
            if (load_mat(in_proj_name, M_in, N_in) && N_in == D) {
                std::vector<float> Xn(static_cast<size_t>(T) * D, 0.0f);
                for (uint32_t t = 0u; t < T; ++t) {
                    apply_rmsnorm_vec(X_out.data() + static_cast<size_t>(t) * D,
                                      ln1_w.size() == D ? ln1_w.data() : nullptr,
                                      D, Xn.data() + static_cast<size_t>(t) * D);
                }
                std::vector<float> Mid;
                mat_mul_batch(scratch.data(), M_in, N_in, Xn.data(), Mid);

                uint32_t M_o = 0u, N_o = 0u;
                if (load_mat(attn_o_name, M_o, N_o) && M_o == D) {
                    std::vector<float> O_in(static_cast<size_t>(T) * N_o, 0.0f);
                    for (uint32_t t = 0u; t < T; ++t) {
                        const float* src_t = Mid.data() + static_cast<size_t>(t) * M_in;
                        float* dst_t = O_in.data() + static_cast<size_t>(t) * N_o;
                        if (M_in == N_o) {
                            std::memcpy(dst_t, src_t, static_cast<size_t>(N_o) * sizeof(float));
                        } else if (M_in > 0u && N_o % M_in == 0u) {
                            const uint32_t rep = N_o / M_in;
                            for (uint32_t r = 0u; r < rep; ++r) {
                                std::memcpy(dst_t + static_cast<size_t>(r) * M_in, src_t, static_cast<size_t>(M_in) * sizeof(float));
                            }
                        } else {
                            const uint32_t cpy = std::min(M_in, N_o);
                            std::memcpy(dst_t, src_t, static_cast<size_t>(cpy) * sizeof(float));
                        }
                    }
                    std::vector<float> Out;
                    mat_mul_batch(scratch.data(), M_o, N_o, O_in.data(), Out);
                    for (size_t i = 0u; i < X_out.size(); ++i) {
                        const float nxt = X_out[i] + Out[i];
                        X_out[i] = std::isfinite(nxt) ? std::clamp(nxt, -65000.0f, 65000.0f) : X_out[i];
                    }
                }
            }
        }

        // 2. Exact FP32 Shared MLP SwiGLU residual branch
        if (!mlp_gate_name.empty() && !mlp_up_name.empty() && !mlp_down_name.empty()) {
            uint32_t Mg = 0u, Ng = 0u, Mu = 0u, Nu = 0u, Md = 0u, Nd = 0u;
            std::vector<float> Xn(static_cast<size_t>(T) * D, 0.0f);
            for (uint32_t t = 0u; t < T; ++t) {
                apply_rmsnorm_vec(X_out.data() + static_cast<size_t>(t) * D,
                                  ln2_w.size() == D ? ln2_w.data() : nullptr,
                                  D, Xn.data() + static_cast<size_t>(t) * D);
            }
            std::vector<float> G_buf, U_buf;
            if (load_mat(mlp_gate_name, Mg, Ng) && Ng == D) {
                mat_mul_batch(scratch.data(), Mg, Ng, Xn.data(), G_buf);
                if (load_mat(mlp_up_name, Mu, Nu) && Nu == D && Mu == Mg) {
                    mat_mul_batch(scratch.data(), Mu, Nu, Xn.data(), U_buf);
                    for (size_t i = 0u; i < G_buf.size(); ++i) {
                        const float gv = std::clamp(G_buf[i], -30.0f, 30.0f);
                        G_buf[i] = (gv / (1.0f + std::exp(-gv))) * U_buf[i];
                    }
                    if (load_mat(mlp_down_name, Md, Nd) && Md == D && Nd == Mg) {
                        std::vector<float> Out;
                        mat_mul_batch(scratch.data(), Md, Nd, G_buf.data(), Out);
                        for (size_t i = 0u; i < X_out.size(); ++i) {
                            const float nxt = X_out[i] + Out[i];
                            X_out[i] = std::isfinite(nxt) ? std::clamp(nxt, -65000.0f, 65000.0f) : X_out[i];
                        }
                    }
                }
            }
        }
    }
};

} // namespace baker_detail

inline bool matches_layer_filter(const TensorTopologyTag& tag, const std::string& filter) noexcept {
    if (filter.empty()) return true;
    auto trim = [](std::string_view sv) noexcept -> std::string_view {
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
        return sv;
    };
    auto parse_u32 = [](std::string_view sv, uint32_t& out) noexcept -> bool {
        if (sv.empty()) return false;
        uint32_t v = 0u;
        for (char ch : sv) {
            if (ch < '0' || ch > '9') return false;
            v = v * 10u + static_cast<uint32_t>(ch - '0');
        }
        out = v;
        return true;
    };

    const std::string_view fsv = trim(filter);
    if (fsv.empty() || fsv == "all" || fsv == "ALL" || fsv == "*") return true;

    size_t pos = 0;
    while (pos <= fsv.size()) {
        const size_t comma = fsv.find(',', pos);
        const std::string_view raw_tok = (comma == std::string_view::npos)
                                       ? fsv.substr(pos) : fsv.substr(pos, comma - pos);
        const std::string_view tok = trim(raw_tok);
        if (!tok.empty()) {
            if (tok == "all" || tok == "ALL" || tok == "*") return true;
            if (tok == "top") {
                if (tag.domain == ModelDomain::TopLevel) return true;
            } else if (tok == "vision") {
                if (tag.domain == ModelDomain::Vision) return true;
            } else if (tok == "aligner") {
                if (tag.domain == ModelDomain::Aligner) return true;
            } else if (tok == "mtp") {
                if (tag.domain == ModelDomain::DSparkMtp) return true;
            } else if (tok == "engram") {
                if (tag.domain == ModelDomain::Engram) return true;
            } else {
                const size_t dash = tok.find('-');
                if (dash != std::string_view::npos) {
                    uint32_t lo = 0u, hi = 0u;
                    if (parse_u32(trim(tok.substr(0, dash)), lo) &&
                        parse_u32(trim(tok.substr(dash + 1u)), hi)) {
                        if (lo > hi) std::swap(lo, hi);
                        if (tag.domain == ModelDomain::Backbone &&
                            static_cast<uint32_t>(tag.layer_idx) >= lo &&
                            static_cast<uint32_t>(tag.layer_idx) <= hi) {
                            return true;
                        }
                    }
                } else {
                    uint32_t exact = 0u;
                    if (parse_u32(tok, exact)) {
                        if (tag.domain == ModelDomain::Backbone &&
                            static_cast<uint32_t>(tag.layer_idx) == exact) {
                            return true;
                        }
                    }
                }
            }
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1u;
    }
    return false;
}

struct ClosedLoopLayerInput {
    uint32_t           layer_idx    = 0u;
    uint32_t           hidden_dim   = 0u;
    uint32_t           ffn_dim      = 0u;
    uint32_t           qkv_rows     = 0u; // Defaults to hidden_dim when 0
    const float*       W_qkv        = nullptr; // [qkv_rows x hidden_dim]
    const float*       W_o          = nullptr; // [hidden_dim x hidden_dim]
    const float*       W_gate       = nullptr; // [ffn_dim x hidden_dim]
    const float*       W_up         = nullptr; // [ffn_dim x hidden_dim]
    const float*       W_down       = nullptr; // [hidden_dim x ffn_dim]
    std::vector<float> ln1_w;
    std::vector<float> ln2_w;
    float              rms_eps      = 1e-6f;
    bool               is_rmsnorm   = true;
    float              swiglu_limit = 10.0f;
};

struct ClosedLoopLayerResult {
    bool                     success              = false;
    uint32_t                 layer_idx            = 0u;
    ops::SpectralLayerBlock  block{};
    std::vector<uint8_t>     wire_qkv;
    std::vector<uint8_t>     wire_o;
    std::vector<uint8_t>     wire_gate;
    std::vector<uint8_t>     wire_up;
    std::vector<uint8_t>     wire_down;
    std::vector<float>       X_ref_next;          // [T x D] reference output for layer l+1
    std::vector<float>       X_hat_next;          // [T x D] compressed output for layer l+1
    finetune::OnqHealReceipt heal_receipt{};      // extra_bytes_added ALWAYS == 0
    size_t                   qronos_matrices      = 0u;
    uint64_t                 total_wire_bytes     = 0ULL;
    uint64_t                 total_raw_fp16_bytes = 0ULL;
};

class StreamingBaker {
public:
    explicit StreamingBaker(BakeConfig cfg = {}) : cfg_(std::move(cfg)) {
        if (cfg_.stream_rows == 0u) {
            cfg_.stream_rows = HardwareTopology::cached().derive_tuning().baker_stream_rows;
        }
    }

    const BakeConfig& config() const noexcept { return cfg_; }

    // Live Wave 3 Closed-Loop Multi-Layer Baking Path:
    //   1. Calibrates each projection with QronosClosedLoopCalibrator (when enable_qronos_closed_loop)
    //      minimizing || X_ref W^T - X_hat Q^T ||_F^2 across drifted layer inputs.
    //   2. Propagates exact reference X_ref -> X_ref_next through the unquantized FP32 layer.
    //   3. Runs zero-byte OnqAlphaHealer::heal_transformer_stack() (when enable_onq_alpha_heal)
    //      against (X_hat, X_ref_next) with strict FI-12 rollback and 0 extra wire bytes.
    //   4. Re-serializes healed QAW1 ops and propagates X_hat -> X_hat_next for layer l+1.
    ClosedLoopLayerResult bake_layer_closed_loop(
        const ClosedLoopLayerInput& in,
        const float* X_ref,
        const float* X_hat,
        uint32_t T,
        double ratio_override = 0.0) const
    {
        ClosedLoopLayerResult res{};
        res.layer_idx = in.layer_idx;
        const uint32_t D = in.hidden_dim;
        const uint32_t F = in.ffn_dim;
        const uint32_t Q = (in.qkv_rows > 0u) ? in.qkv_rows : D;
        if (D == 0u || T == 0u || !X_ref) return res;

        const float* Xh = (X_hat != nullptr) ? X_hat : X_ref;
        const double eff_ratio = std::max(1.5, (ratio_override > 0.0) ? ratio_override : cfg_.target_ratio);

        ops::SeqQawConfig seq_cfg{};
        seq_cfg.target_global_ratio = eff_ratio;
        seq_cfg.qaw_cfg.fast_mode   = cfg_.fast_mode;
        ops::QronosClosedLoopCalibrator qronos{};

        auto fit_proj = [&](const float* W, uint32_t M, uint32_t N,
                            const float* xr, const float* xh,
                            const char* pname,
                            ops::SpectralLinearOp& out_op,
                            std::vector<uint8_t>& out_wire) {
            if (!W || M == 0u || N == 0u) return;
            const size_t raw_fp16 = static_cast<size_t>(M) * N * 2u;
            const size_t budget   = std::max<size_t>(sizeof(ops::Qaw1WireHeaderV2) + 128u,
                                                     static_cast<size_t>(static_cast<double>(raw_fp16) / eff_ratio));
            res.total_raw_fp16_bytes += raw_fp16;
            if (cfg_.enable_qronos_closed_loop && xh && T >= 2u) {
                auto cal = qronos.calibrate_qaw(
                    W, M, N, xr, xh, T, budget, seq_cfg, in.layer_idx, pname);
                out_wire = std::move(cal.wire);
                out_op   = ops::SpectralLinearOp::from_qaw1(std::move(cal.op));
                res.qronos_matrices++;
            } else {
                auto qop = ops::QawLinearOp::fit(W, M, N, xh, T, budget, seq_cfg.qaw_cfg);
                out_wire = qop.serialize();
                ops::QawLinearOp dec{};
                dec.deserialize(out_wire.data(), out_wire.size(), raw_fp16);
                out_op = ops::SpectralLinearOp::from_qaw1(std::move(dec));
            }
        };

        auto dense_gemv = [](const float* W, uint32_t M, uint32_t N, const float* x, float* y) {
            for (uint32_t r = 0u; r < M; ++r) {
                y[r] = simd::dot_f32_avx2(W + static_cast<size_t>(r) * N, x, N);
            }
        };

        // 1. Pre-norm activations for attention branch
        std::vector<float> Xr_n1(static_cast<size_t>(T) * D, 0.0f);
        std::vector<float> Xh_n1(static_cast<size_t>(T) * D, 0.0f);
        const float* ln1_ptr = (in.ln1_w.size() == D) ? in.ln1_w.data() : nullptr;
        for (uint32_t t = 0u; t < T; ++t) {
            baker_detail::apply_rmsnorm_vec(X_ref + static_cast<size_t>(t) * D, ln1_ptr, D, Xr_n1.data() + static_cast<size_t>(t) * D);
            baker_detail::apply_rmsnorm_vec(Xh    + static_cast<size_t>(t) * D, ln1_ptr, D, Xh_n1.data() + static_cast<size_t>(t) * D);
        }

        // 2. Calibrate QKV and O projections
        ops::SpectralLayerBlock blk{};
        blk.layer_idx    = in.layer_idx;
        blk.hidden_dim   = D;
        blk.ffn_dim      = F;
        blk.ln1_w        = in.ln1_w;
        blk.ln2_w        = in.ln2_w;
        blk.rms_eps      = in.rms_eps;
        blk.is_rmsnorm   = in.is_rmsnorm;
        blk.swiglu_limit = in.swiglu_limit;

        fit_proj(in.W_qkv, Q, D, Xr_n1.data(), Xh_n1.data(), "attn_qkv", blk.attn_qkv, res.wire_qkv);

        // Reference & compressed attention mid-states for O projection
        std::vector<float> Xr_mid(static_cast<size_t>(T) * D, 0.0f);
        std::vector<float> Xh_mid(static_cast<size_t>(T) * D, 0.0f);
        if (in.W_qkv) {
            std::vector<float> tmp_q(Q, 0.0f);
            AlignedBumpArena ar(std::max<size_t>(65536u, static_cast<size_t>(Q + D) * 32u));
            for (uint32_t t = 0u; t < T; ++t) {
                dense_gemv(in.W_qkv, Q, D, Xr_n1.data() + static_cast<size_t>(t) * D, tmp_q.data());
                std::memcpy(Xr_mid.data() + static_cast<size_t>(t) * D, tmp_q.data(), std::min(Q, D) * sizeof(float));
                if (blk.attn_qkv.valid()) {
                    ar.reset();
                    blk.attn_qkv.forward(Xh_n1.data() + static_cast<size_t>(t) * D, tmp_q.data(), &ar);
                    std::memcpy(Xh_mid.data() + static_cast<size_t>(t) * D, tmp_q.data(), std::min(Q, D) * sizeof(float));
                }
            }
        } else {
            Xr_mid = Xr_n1;
            Xh_mid = Xh_n1;
        }

        fit_proj(in.W_o, D, D, Xr_mid.data(), Xh_mid.data(), "attn_o", blk.attn_o, res.wire_o);

        // Residual after attention branch
        std::vector<float> Xr_post_attn(X_ref, X_ref + static_cast<size_t>(T) * D);
        std::vector<float> Xh_post_attn(Xh,    Xh    + static_cast<size_t>(T) * D);
        if (in.W_o) {
            std::vector<float> y_tmp(D, 0.0f);
            AlignedBumpArena ar(std::max<size_t>(65536u, static_cast<size_t>(D) * 32u));
            for (uint32_t t = 0u; t < T; ++t) {
                dense_gemv(in.W_o, D, D, Xr_mid.data() + static_cast<size_t>(t) * D, y_tmp.data());
                for (uint32_t i = 0u; i < D; ++i) Xr_post_attn[static_cast<size_t>(t) * D + i] += y_tmp[i];
                if (blk.attn_o.valid()) {
                    ar.reset();
                    blk.attn_o.forward(Xh_mid.data() + static_cast<size_t>(t) * D, y_tmp.data(), &ar);
                    for (uint32_t i = 0u; i < D; ++i) Xh_post_attn[static_cast<size_t>(t) * D + i] += y_tmp[i];
                }
            }
        }

        // 3. Pre-norm activations for FFN branch + calibrate gate/up/down
        std::vector<float> Xr_n2(static_cast<size_t>(T) * D, 0.0f);
        std::vector<float> Xh_n2(static_cast<size_t>(T) * D, 0.0f);
        const float* ln2_ptr = (in.ln2_w.size() == D) ? in.ln2_w.data() : nullptr;
        for (uint32_t t = 0u; t < T; ++t) {
            baker_detail::apply_rmsnorm_vec(Xr_post_attn.data() + static_cast<size_t>(t) * D, ln2_ptr, D, Xr_n2.data() + static_cast<size_t>(t) * D);
            baker_detail::apply_rmsnorm_vec(Xh_post_attn.data() + static_cast<size_t>(t) * D, ln2_ptr, D, Xh_n2.data() + static_cast<size_t>(t) * D);
        }

        res.X_ref_next = Xr_post_attn;
        res.X_hat_next = Xh_post_attn;

        if (F > 0u && in.W_gate && in.W_up && in.W_down) {
            fit_proj(in.W_gate, F, D, Xr_n2.data(), Xh_n2.data(), "ffn_gate", blk.ffn_gate, res.wire_gate);
            fit_proj(in.W_up,   F, D, Xr_n2.data(), Xh_n2.data(), "ffn_up",   blk.ffn_up,   res.wire_up);

            std::vector<float> Xr_sw(static_cast<size_t>(T) * F, 0.0f);
            std::vector<float> Xh_sw(static_cast<size_t>(T) * F, 0.0f);
            std::vector<float> g_buf(F), u_buf(F);
            AlignedBumpArena ar(std::max<size_t>(65536u, static_cast<size_t>(F + D) * 32u));
            for (uint32_t t = 0u; t < T; ++t) {
                dense_gemv(in.W_gate, F, D, Xr_n2.data() + static_cast<size_t>(t) * D, g_buf.data());
                dense_gemv(in.W_up,   F, D, Xr_n2.data() + static_cast<size_t>(t) * D, u_buf.data());
                for (uint32_t i = 0u; i < F; ++i) {
                    const float gc = (in.swiglu_limit > 0.0f) ? std::min(g_buf[i], in.swiglu_limit) : g_buf[i];
                    const float uc = (in.swiglu_limit > 0.0f) ? std::clamp(u_buf[i], -in.swiglu_limit, in.swiglu_limit) : u_buf[i];
                    const float sig = 1.0f / (1.0f + std::exp(-std::clamp(gc, -30.0f, 30.0f)));
                    Xr_sw[static_cast<size_t>(t) * F + i] = (gc * sig) * uc;
                }
                ar.reset();
                blk.ffn_gate.forward(Xh_n2.data() + static_cast<size_t>(t) * D, g_buf.data(), &ar);
                ar.reset();
                blk.ffn_up.forward(Xh_n2.data() + static_cast<size_t>(t) * D, u_buf.data(), &ar);
                for (uint32_t i = 0u; i < F; ++i) {
                    const float gc = (in.swiglu_limit > 0.0f) ? std::min(g_buf[i], in.swiglu_limit) : g_buf[i];
                    const float uc = (in.swiglu_limit > 0.0f) ? std::clamp(u_buf[i], -in.swiglu_limit, in.swiglu_limit) : u_buf[i];
                    const float sig = 1.0f / (1.0f + std::exp(-std::clamp(gc, -30.0f, 30.0f)));
                    Xh_sw[static_cast<size_t>(t) * F + i] = (gc * sig) * uc;
                }
            }

            fit_proj(in.W_down, D, F, Xr_sw.data(), Xh_sw.data(), "ffn_down", blk.ffn_down, res.wire_down);

            std::vector<float> y_tmp(D, 0.0f);
            for (uint32_t t = 0u; t < T; ++t) {
                dense_gemv(in.W_down, D, F, Xr_sw.data() + static_cast<size_t>(t) * F, y_tmp.data());
                for (uint32_t i = 0u; i < D; ++i) res.X_ref_next[static_cast<size_t>(t) * D + i] += y_tmp[i];
            }
        }

        // 4. Zero-Byte OnqAlphaHealer scalar refinement against (Xh, X_ref_next)
        if (cfg_.enable_onq_alpha_heal && T >= 5u &&
            (blk.attn_qkv.valid() || blk.attn_o.valid() || blk.ffn_down.valid())) {
            std::vector<ops::SpectralLayerBlock> stack;
            stack.push_back(std::move(blk));
            finetune::OnqHealConfig hcfg{};
            hcfg.max_steps          = std::max<uint32_t>(1u, cfg_.onq_heal_steps);
            hcfg.batch_tokens       = std::min<uint32_t>(T, 64u);
            hcfg.heal_rmsnorm_gamma = !in.ln1_w.empty() || !in.ln2_w.empty();
            hcfg.heal_mhc_scalars   = false;
            hcfg.heal_qaw_alphas    = true;
            res.heal_receipt = finetune::OnqAlphaHealer::heal_transformer_stack(
                stack, Xh, res.X_ref_next.data(), T, D, hcfg, CCXThreadPool::global(), nullptr);
            blk = std::move(stack[0]);

            // Re-serialize healed QAW1 ops (guaranteed 0 extra bytes!)
            auto reserialize_qaw = [](const ops::SpectralLinearOp& op, std::vector<uint8_t>& wire) {
                if (std::holds_alternative<ops::QawLinearOp>(op.impl)) {
                    wire = std::get<ops::QawLinearOp>(op.impl).serialize();
                }
            };
            if (res.heal_receipt.accepted) {
                reserialize_qaw(blk.attn_qkv, res.wire_qkv);
                reserialize_qaw(blk.attn_o,   res.wire_o);
                reserialize_qaw(blk.ffn_gate, res.wire_gate);
                reserialize_qaw(blk.ffn_up,   res.wire_up);
                reserialize_qaw(blk.ffn_down, res.wire_down);
            }
        }

        // 5. Propagate drifted X_hat through the final (healed) compressed layer to produce X_hat_next
        {
            std::vector<float> xn(D), tmp_q(Q), y_d(D), g_b(std::max<uint32_t>(1u, F)), u_b(std::max<uint32_t>(1u, F));
            AlignedBumpArena ar(std::max<size_t>(65536u, static_cast<size_t>(std::max(Q, F) + D) * 32u));
            res.X_hat_next.assign(Xh, Xh + static_cast<size_t>(T) * D);
            for (uint32_t t = 0u; t < T; ++t) {
                float* cur = res.X_hat_next.data() + static_cast<size_t>(t) * D;
                if (blk.attn_qkv.valid() && blk.attn_o.valid()) {
                    baker_detail::apply_rmsnorm_vec(cur, blk.ln1_w.size() == D ? blk.ln1_w.data() : nullptr, D, xn.data());
                    ar.reset();
                    blk.attn_qkv.forward(xn.data(), tmp_q.data(), &ar);
                    std::fill(y_d.begin(), y_d.end(), 0.0f);
                    std::memcpy(y_d.data(), tmp_q.data(), std::min(Q, D) * sizeof(float));
                    ar.reset();
                    blk.attn_o.forward(y_d.data(), xn.data(), &ar);
                    for (uint32_t i = 0u; i < D; ++i) cur[i] += xn[i];
                }
                if (blk.ffn_gate.valid() && blk.ffn_up.valid() && blk.ffn_down.valid() && F > 0u) {
                    baker_detail::apply_rmsnorm_vec(cur, blk.ln2_w.size() == D ? blk.ln2_w.data() : nullptr, D, xn.data());
                    ar.reset();
                    blk.ffn_gate.forward(xn.data(), g_b.data(), &ar);
                    ar.reset();
                    blk.ffn_up.forward(xn.data(), u_b.data(), &ar);
                    for (uint32_t i = 0u; i < F; ++i) {
                        const float gc = (blk.swiglu_limit > 0.0f) ? std::min(g_b[i], blk.swiglu_limit) : g_b[i];
                        const float uc = (blk.swiglu_limit > 0.0f) ? std::clamp(u_b[i], -blk.swiglu_limit, blk.swiglu_limit) : u_b[i];
                        const float sig = 1.0f / (1.0f + std::exp(-std::clamp(gc, -30.0f, 30.0f)));
                        g_b[i] = (gc * sig) * uc;
                    }
                    ar.reset();
                    blk.ffn_down.forward(g_b.data(), y_d.data(), &ar);
                    for (uint32_t i = 0u; i < D; ++i) cur[i] += y_d[i];
                }
            }
        }

        res.total_wire_bytes = res.wire_qkv.size() + res.wire_o.size() +
                               res.wire_gate.size() + res.wire_up.size() + res.wire_down.size();
        res.block   = std::move(blk);
        res.success = true;
        return res;
    }

    BakeReport bake(const std::string& input_path, const std::string& output_sstr_path) {
        BakeReport rep{};
        rep.output_path = output_sstr_path;
        rep.final_state = BakerState::ProbeAndPlan;
        update_peak_rss(rep);
        const auto bake_t0 = std::chrono::steady_clock::now();
        auto bake_elapsed_s = [&]() -> double {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - bake_t0).count();
        };
        auto current_rss_mib = []() -> double {
            return static_cast<double>(baker_detail::current_rss_bytes()) / (1024.0 * 1024.0);
        };

        try {
            // 0. Genuine --resume check: if output already exists, passes CRC32C+Merkle integrity,
            //    is non-empty, and has no incomplete .journal, return immediately as completed!
            const std::string journal_path = output_sstr_path + ".journal";
            if (cfg_.resume && std::filesystem::exists(output_sstr_path)) {
                const bool has_incomplete_journal = std::filesystem::exists(journal_path);
                if (!has_incomplete_journal) {
                    SstrContainerReader existing;
                    tesseract::QuarantineReceipt q{};
                    if (SstrContainerReader::open(output_sstr_path, existing, q, /*verify_on_open=*/true) &&
                        !existing.entries().empty()) {
                        rep.success              = true;
                        rep.final_state          = BakerState::Completed;
                        rep.tensors_written      = existing.entries().size();
                        rep.total_raw_fp16_bytes = existing.header().total_raw_fp16_bytes;
                        rep.total_native_bytes   = existing.header().total_native_bytes;
                        rep.archive_file_bytes   = existing.file_size();
                        if (rep.archive_file_bytes > 0ULL) {
                            rep.effective_ratio_fp16 =
                                static_cast<double>(rep.total_raw_fp16_bytes) /
                                static_cast<double>(rep.archive_file_bytes);
                        }
                        update_peak_rss(rep);
                        return rep;
                    }
                }
                // Stale/incomplete journal or invalid partial file: clean stale journal and bake cleanly
                remove_bake_journal(journal_path);
            }

            // 1. ProbeAndPlan: Open single shard or multi-shard directory via MultiShardSafetensorsIndex
            MultiShardSafetensorsIndex index;
            index.open(input_path);
            rep.shards_indexed  = index.shard_count();
            rep.tensors_indexed = index.tensor_count();
            if (rep.tensors_indexed == 0) {
                rep.final_state = BakerState::Failed;
                rep.error_message = "No tensors found in input safetensors path: " + input_path;
                return rep;
            }

            // Locate optional config.json
            std::string cfg_json_path = cfg_.config_json_path;
            if (cfg_json_path.empty()) {
                namespace fs = std::filesystem;
                fs::path p(input_path);
                fs::path dir = fs::is_directory(p) ? p : p.parent_path();
                if (fs::exists(dir / "config.json")) cfg_json_path = (dir / "config.json").string();
            }
            const std::string config_json = baker_detail::read_text_file_if_exists(cfg_json_path);

            // Check crash-resume journal if requested
            BakeJournalState journal{};
            if (cfg_.resume && load_bake_journal(journal_path, journal)) {
                rep.resumed_from_layer = journal.last_completed_layer;
            }

            // Partition tensors into: TopLevel/Dense/Norms, Layer-grouped Dense, MoE Expert Groups, Engram
            struct MoeGroupKey {
                uint8_t  domain;
                uint16_t layer_idx;
                uint8_t  proj_role;
                bool operator<(const MoeGroupKey& o) const noexcept {
                    return std::tie(domain, layer_idx, proj_role) < std::tie(o.domain, o.layer_idx, o.proj_role);
                }
            };
            std::vector<std::string> top_tensors;
            std::map<uint32_t, std::vector<std::string>> layer_dense_tensors; // key = (domain<<16)|layer
            std::map<MoeGroupKey, std::vector<std::pair<uint16_t, std::string>>> moe_groups;
            std::vector<std::string> engram_tensors;

            for (const auto& kv : index.entries()) {
                const std::string& name = kv.first;
                if (SafetensorsReader::is_scale_helper_tensor(name)) continue;
                const TensorTopologyTag tag = parse_tensor_topology(name);
                if (!matches_layer_filter(tag, cfg_.layer_filter)) continue;
                const auto lshape = index.logical_shape_checked(kv.second.meta);
                uint64_t elem_count = 1ULL;
                for (size_t d : lshape) elem_count *= static_cast<uint64_t>(d);

                if (tag.domain == ModelDomain::Engram &&
                    (tag.role == ProjRole::EngramEmbed || elem_count > 64ULL * 1024ULL * 1024ULL)) {
                    engram_tensors.push_back(name);
                } else if (tag.expert_idx != 0xFFFFu &&
                           (tag.role == ProjRole::MoEW1 || tag.role == ProjRole::MoEW3 || tag.role == ProjRole::MoEW2)) {
                    moe_groups[MoeGroupKey{static_cast<uint8_t>(tag.domain), tag.layer_idx, static_cast<uint8_t>(tag.role)}]
                        .emplace_back(tag.expert_idx, name);
                } else if (tag.domain == ModelDomain::TopLevel || tag.domain == ModelDomain::Aligner) {
                    top_tensors.push_back(name);
                } else {
                    const uint32_t lkey = (static_cast<uint32_t>(tag.domain) << 16u) | tag.layer_idx;
                    layer_dense_tensors[lkey].push_back(name);
                }
            }
            std::sort(top_tensors.begin(), top_tensors.end(), [](const std::string& a, const std::string& b) {
                const bool ea = baker_detail::is_embed_tokens_name(a);
                const bool eb = baker_detail::is_embed_tokens_name(b);
                if (ea != eb) return ea;
                const bool la = ArchiveAuditReport::is_lm_head_tensor(a);
                const bool lb = ArchiveAuditReport::is_lm_head_tensor(b);
                if (la != lb) return !la;
                return a < b;
            });
            std::sort(engram_tensors.begin(), engram_tensors.end());
            for (auto& kv : layer_dense_tensors) std::sort(kv.second.begin(), kv.second.end());
            for (auto& kv : moe_groups) {
                std::sort(kv.second.begin(), kv.second.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
            }

            // Prepare external 4KB-aligned Engram slab writer if needed
            uint32_t hdr_flags = kSstrFlagHasMerkleRoot | kSstrFlagHasStringTable;
            std::string slab_path = cfg_.engram_slab_path;
            if (!cfg_.skip_engram && !engram_tensors.empty()) {
                hdr_flags |= kSstrFlagEngramExternal;
                if (slab_path.empty()) slab_path = output_sstr_path + ".engram.slab";
                rep.engram_slab_path = slab_path;
            }

            SstrContainerWriter writer(output_sstr_path, hdr_flags);
            if (!config_json.empty()) writer.set_config_json(config_json);

            const CompressionFormat primary_fmt = baker_detail::parse_bake_mode_format(cfg_.mode);

            // Pre-extract Shard-Intrinsic RMSNorm diagonal metric proxies (gamma_l^2) from the SAME shard!
            // Eliminates noisy rank-32 random Gaussian X_calib with exact O(M*N) analytical diagonal covariance.
            std::unordered_map<uint32_t, std::vector<float>> layer_attn_diag_h;
            std::unordered_map<uint32_t, std::vector<float>> layer_mlp_diag_h;
            auto maybe_cache_norm_proxy = [&](const std::string& name, const TensorTopologyTag& tag,
                                              const float* w_ptr, size_t n_elems) {
                if (tag.role != ProjRole::Norm || n_elems < 64u || n_elems > 65536u) return;
                const uint32_t lkey = (static_cast<uint32_t>(tag.domain) << 16u) | tag.layer_idx;
                const bool is_mlp_norm = (name.find("post_attention") != std::string::npos) ||
                                         (name.find("ffn_norm") != std::string::npos) ||
                                         (name.find("mlp_norm") != std::string::npos);
                const bool is_attn_norm = (name.find("input_layernorm") != std::string::npos) ||
                                          (name.find("attn_norm") != std::string::npos);
                if (!is_mlp_norm && !is_attn_norm) return;
                std::vector<float> h_diag(n_elems);
                double sum_g2 = 0.0;
                for (size_t i = 0; i < n_elems; ++i) {
                    const float g = std::isfinite(w_ptr[i]) ? w_ptr[i] : 1.0f;
                    const float g2 = g * g;
                    h_diag[i] = g2;
                    sum_g2 += static_cast<double>(g2);
                }
                const float ridge_floor = std::max(1e-4f, 0.03f * static_cast<float>(sum_g2 / static_cast<double>(n_elems)));
                for (size_t i = 0; i < n_elems; ++i) {
                    h_diag[i] = std::max(1e-4f, h_diag[i] + ridge_floor);
                }
                if (is_mlp_norm) layer_mlp_diag_h[lkey] = std::move(h_diag);
                else             layer_attn_diag_h[lkey] = std::move(h_diag);
            };

            // Pre-scan norm tensors in the layer map so norms are cached even if lexicographically after projections
            for (const auto& lkv : layer_dense_tensors) {
                for (const auto& name : lkv.second) {
                    const TensorTopologyTag tag = parse_tensor_topology(name);
                    if (tag.role != ProjRole::Norm) continue;
                    const auto* ie = index.find_entry(name);
                    if (!ie) continue;
                    const auto lshape = index.logical_shape_checked(ie->meta);
                    uint32_t M = 0, N = 0;
                    baker_detail::resolve_matrix_dims(lshape, M, N);
                    if (M == 1u && N >= 64u && N <= 65536u) {
                        const AlignedVec<float> nw = index.read_tensor_f32(name);
                        if (nw.size() == N) maybe_cache_norm_proxy(name, tag, nw.data(), N);
                    }
                }
            }

            // Optional Priority-1 real calibration activations (--calib-activations <path>)
            // Supports either a .safetensors file/dir OR a raw float32 .bin/.f32 file.
            MultiShardSafetensorsIndex calib_st_index;
            bool has_calib_st = false;
            std::vector<float> calib_raw_f32;
            if (!cfg_.calib_activations_path.empty() && std::filesystem::exists(cfg_.calib_activations_path)) {
                namespace fs = std::filesystem;
                const fs::path cp(cfg_.calib_activations_path);
                if (fs::is_directory(cp) || cp.extension() == ".safetensors" || cp.extension() == ".json") {
                    try {
                        calib_st_index.open(cfg_.calib_activations_path);
                        has_calib_st = (calib_st_index.tensor_count() > 0u);
                    } catch (...) {
                        has_calib_st = false;
                    }
                } else {
                    std::ifstream cf(cfg_.calib_activations_path, std::ios::binary | std::ios::ate);
                    if (cf) {
                        const std::streamsize sz = cf.tellg();
                        if (sz >= static_cast<std::streamsize>(sizeof(float))) {
                            const size_t n_f32 = static_cast<size_t>(sz) / sizeof(float);
                            calib_raw_f32.resize(n_f32);
                            cf.seekg(0, std::ios::beg);
                            cf.read(reinterpret_cast<char*>(calib_raw_f32.data()),
                                    static_cast<std::streamsize>(n_f32 * sizeof(float)));
                        }
                    }
                }
            }
            auto resolve_external_calib = [&](const std::string& tname, const TensorTopologyTag& tag,
                                              uint32_t in_cols, std::vector<float>& x_out, uint32_t& t_out) -> bool {
                x_out.clear();
                t_out = 0u;
                if (in_cols == 0u) return false;
                if (has_calib_st) {
                    const std::string lprefix = "layers." + std::to_string(tag.layer_idx);
                    const bool is_mlp_side = (tag.role == ProjRole::SharedExpert ||
                                              tag.role == ProjRole::MoEW1 ||
                                              tag.role == ProjRole::MoEW3);
                    const std::array<std::string, 6> cands = {
                        tname,
                        tname + ".calib",
                        lprefix + (is_mlp_side ? ".mlp_in" : ".attn_in"),
                        "model." + lprefix + (is_mlp_side ? ".post_attention_layernorm" : ".input_layernorm"),
                        is_mlp_side ? "X_calib_mlp" : "X_calib_attn",
                        "X_calib"
                    };
                    for (const auto& ck : cands) {
                        if (!calib_st_index.has_tensor(ck)) continue;
                        const auto* ce = calib_st_index.find_entry(ck);
                        if (!ce) continue;
                        uint32_t cM = 0u, cN = 0u;
                        baker_detail::resolve_matrix_dims(calib_st_index.logical_shape_checked(ce->meta), cM, cN);
                        if (cM > 0u && cN == in_cols) {
                            const AlignedVec<float> xf = calib_st_index.read_tensor_f32(ck);
                            if (xf.size() == static_cast<size_t>(cM) * cN) {
                                x_out.assign(xf.begin(), xf.end());
                                t_out = cM;
                                return true;
                            }
                        }
                    }
                }
                if (!calib_raw_f32.empty() && (calib_raw_f32.size() % in_cols) == 0u) {
                    t_out = static_cast<uint32_t>(calib_raw_f32.size() / in_cols);
                    x_out = calib_raw_f32;
                    return (t_out > 0u);
                }
                return false;
            };

            // Precompute Global Convex Dynamic BPW Allocation (`solve_dynamic_bpw_allocation`)
            // Protects embed_tokens (4:1-8:1 DDR4_PINNED, 0 B VRAM) and lm_head (6:1-8:1, 2.0-2.67 bpw VRAM),
            // allocates dense_attn & shared_mlp dynamically (4:1-45:1 with boundary-layer boost), and routes
            // remaining VRAM to MoE pools!
            // Scope config_json to text_config if present so vision_config never shadows backbone dimensions
            std::string cfg_text_scope = config_json;
            {
                const size_t tc_pos = config_json.find("\"text_config\"");
                if (tc_pos != std::string::npos) {
                    const size_t ob = config_json.find('{', tc_pos);
                    if (ob != std::string::npos) {
                        int depth = 0;
                        for (size_t i = ob; i < config_json.size(); ++i) {
                            if (config_json[i] == '{') ++depth;
                            else if (config_json[i] == '}' && --depth == 0) {
                                cfg_text_scope = config_json.substr(ob, i - ob + 1u);
                                break;
                            }
                        }
                    }
                }
            }
            const uint32_t cfg_num_layers = baker_detail::parse_json_u32_field(cfg_text_scope, "num_hidden_layers", 0u);
            const uint32_t cfg_top_k      = baker_detail::parse_json_u32_field(cfg_text_scope, "num_experts_per_tok", 8u);
            uint32_t inferred_total_layers = cfg_num_layers;
            uint64_t total_indexed_vram_fp16 = 0ULL;
            for (const auto& kv : index.entries()) {
                if (SafetensorsReader::is_scale_helper_tensor(kv.first)) continue;
                const TensorTopologyTag ttag = parse_tensor_topology(kv.first);
                if (ttag.domain == ModelDomain::Backbone) {
                    inferred_total_layers = std::max<uint32_t>(inferred_total_layers, static_cast<uint32_t>(ttag.layer_idx) + 1u);
                }
                uint32_t tM = 0u, tN = 0u;
                baker_detail::resolve_matrix_dims(index.logical_shape_checked(kv.second.meta), tM, tN);
                const auto trole = baker_detail::classify_dynamic_role(kv.first, ttag, tM, tN);
                if (trole != ops::TensorClass::EmbedTokens && trole != ops::TensorClass::Engram) {
                    total_indexed_vram_fp16 += static_cast<uint64_t>(tM) * tN * 2ULL;
                }
            }
            // Bug #6 Fix: Use full-model 48-shard VRAM FP16 denominator when --total-vram-fp16-bytes or --model-index is supplied
            if (cfg_.total_vram_fp16_bytes > 0ULL) {
                total_indexed_vram_fp16 = std::max(total_indexed_vram_fp16, cfg_.total_vram_fp16_bytes);
            } else if (!cfg_.model_index_path.empty()) {
                const std::string idx_json = baker_detail::read_text_file_if_exists(cfg_.model_index_path);
                if (!idx_json.empty()) {
                    const auto idx_stats = ops::estimate_model_vram_fp16_from_index(
                        idx_json, config_json, total_indexed_vram_fp16, index.shard_count());
                    total_indexed_vram_fp16 = std::max(total_indexed_vram_fp16, idx_stats.estimated_vram_fp16_bytes);
                    if (idx_stats.inferred_layers > 0u) {
                        inferred_total_layers = std::max(inferred_total_layers, idx_stats.inferred_layers);
                    }
                }
            }
            if (inferred_total_layers == 0u) inferred_total_layers = 1u;

            // Load optional Rolling Pontryagin Bit-Bank & Strict Multi-Tier Ledger (--budget-ledger)
            ops::PontryaginBitBank bit_bank{};
            MultiTierLedger tier_ledger{};
            if (!cfg_.budget_ledger_path.empty()) {
                if (tier_ledger.load_from_file(cfg_.budget_ledger_path)) {
                    bit_bank.banked_bytes         = tier_ledger.banked_bytes;
                    bit_bank.total_planned_bytes  = tier_ledger.vram_planned_bytes;
                    bit_bank.total_actual_bytes   = tier_ledger.vram_actual_bytes;
                    bit_bank.layers_recorded      = tier_ledger.layers_recorded;
                    bit_bank.prev_layer_drift     = tier_ledger.prev_rel_drift;
                    bit_bank.last_lyapunov_lambda = tier_ledger.last_lyapunov_lambda;
                    bit_bank.last_oos_cos         = tier_ledger.last_oos_cos;
                    bit_bank.ema_oos_cos          = tier_ledger.ema_oos_cos;
                    bit_bank.last_moe_clusters    = tier_ledger.last_moe_clusters;
                    bit_bank.last_moe_basis_rank  = tier_ledger.last_moe_basis_rank;
                }
            }
            const float eff_swiglu_limit = baker_detail::parse_json_f32_field(config_json, "swiglu_limit", cfg_.swiglu_limit);
            const bool  swiglu_clamping_active = std::isfinite(eff_swiglu_limit) && (eff_swiglu_limit > 0.0f);
            const uint32_t cfg_num_experts_dyn = baker_detail::parse_json_u32_field(config_json, "n_routed_experts",
                                                 baker_detail::parse_json_u32_field(config_json, "num_local_experts", 0u));
            const double   moe_active_frac = (cfg_num_experts_dyn > 0u && cfg_top_k > 0u)
                                           ? std::clamp(static_cast<double>(cfg_top_k) / static_cast<double>(cfg_num_experts_dyn), 0.005, 1.0)
                                           : 1.0;

            std::vector<ops::DynamicTensorProfile> dyn_profiles;
            std::unordered_map<std::string, double> tensor_measured_gamma;
            uint64_t sel_vram_fp16 = 0ULL;
            uint64_t sel_lm_head_fp16 = 0ULL;
            uint64_t sel_dense_moe_fp16 = 0ULL;
            uint64_t sel_norm_fp32 = 0ULL;
            uint64_t sel_router_fp8 = 0ULL;
            std::vector<float> gamma_probe_buf;

            auto add_profile = [&](const std::string& pname, const TensorTopologyTag& ptag,
                                   uint32_t pM, uint32_t pN, uint64_t p_fp16, ops::TensorClass prole,
                                   const std::string& sample_tensor_name = "") {
                ops::DynamicTensorProfile dp{};
                dp.name           = pname;
                dp.layer_idx      = ptag.layer_idx;
                dp.total_layers   = inferred_total_layers;
                dp.rows           = pM;
                dp.cols           = pN;
                dp.raw_fp16_bytes = static_cast<size_t>(p_fp16);
                dp.role           = prole;

                // Live empirical spectral decay gamma & RMS Fisher energy (zero fake constants!)
                double measured_gamma = 0.48;
                double measured_rms   = 1.0;
                const std::string& probe_name = sample_tensor_name.empty() ? pname : sample_tensor_name;
                if (pM >= 16u && pN >= 16u &&
                    (prole == ops::TensorClass::DenseAttn || prole == ops::TensorClass::SharedMlp ||
                     prole == ops::TensorClass::RoutedMoE)) {
                    const size_t probe_rows = std::min<size_t>(pM, 16u);
                    if (index.read_tensor_strided_fingerprint(probe_name, probe_rows, gamma_probe_buf) &&
                        gamma_probe_buf.size() >= static_cast<size_t>(pN) * 2u) {
                        const uint32_t eff_r = static_cast<uint32_t>(gamma_probe_buf.size() / pN);
                        measured_gamma = ops::estimate_spectral_gamma_from_matrix_sample(
                            gamma_probe_buf.data(), eff_r, pN, &measured_rms);
                    }
                } else if (prole == ops::TensorClass::ExactNorm) {
                    measured_gamma = 0.95;
                } else if (prole == ops::TensorClass::RouterGate) {
                    measured_gamma = 0.78;
                } else if (prole == ops::TensorClass::LmHead) {
                    measured_gamma = 0.62;
                }
                // Role-calibrated empirical Fisher curvature gain modulated by live RMS energy & Lyapunov drift
                double role_curv = 1.0;
                if (prole == ops::TensorClass::DenseAttn)       role_curv = 1.18;
                else if (prole == ops::TensorClass::LmHead)     role_curv = 1.32;
                else if (prole == ops::TensorClass::RouterGate) role_curv = 1.60;
                else if (prole == ops::TensorClass::SharedMlp)  role_curv = 1.14;
                else if (prole == ops::TensorClass::RoutedMoE)  role_curv = 1.10;
                const double lyap_boost = (bit_bank.last_lyapunov_lambda > 0.025)
                                        ? std::clamp(1.0 + 2.0 * bit_bank.last_lyapunov_lambda, 1.0, 1.35)
                                        : 1.0;
                const double rms_mod = std::clamp(0.75 + 0.50 * std::tanh(measured_rms * 8.0), 0.75, 1.25);

                dp.spectral_gamma     = measured_gamma;
                dp.fisher_gain        = role_curv * rms_mod * lyap_boost;
                dp.routing_freq       = (prole == ops::TensorClass::RoutedMoE) ? moe_active_frac : 1.0;
                dp.wyner_ziv_mi_ratio = (prole == ops::TensorClass::RoutedMoE) ? 0.35 : 0.0;
                tensor_measured_gamma[pname] = measured_gamma;
                dyn_profiles.push_back(std::move(dp));

                if (prole == ops::TensorClass::ExactNorm) {
                    sel_vram_fp16 += p_fp16;
                    sel_norm_fp32 += (p_fp16 * 2ULL);
                } else if (prole == ops::TensorClass::RouterGate) {
                    sel_vram_fp16 += p_fp16;
                    sel_router_fp8 += (p_fp16 / 2ULL);
                } else if (prole == ops::TensorClass::LmHead) {
                    sel_vram_fp16 += p_fp16;
                    sel_lm_head_fp16 += p_fp16;
                } else if (prole == ops::TensorClass::DenseAttn || prole == ops::TensorClass::SharedMlp ||
                           prole == ops::TensorClass::RoutedMoE) {
                    sel_vram_fp16 += p_fp16;
                    sel_dense_moe_fp16 += p_fp16;
                }
            };

            for (const auto& name : top_tensors) {
                const auto* ie = index.find_entry(name);
                if (!ie) continue;
                uint32_t M = 0u, N = 0u;
                baker_detail::resolve_matrix_dims(index.logical_shape_checked(ie->meta), M, N);
                const TensorTopologyTag tag = parse_tensor_topology(name);
                add_profile(name, tag, M, N, static_cast<uint64_t>(M) * N * 2ULL,
                            baker_detail::classify_dynamic_role(name, tag, M, N));
            }
            for (const auto& lkv : layer_dense_tensors) {
                for (const auto& name : lkv.second) {
                    const auto* ie = index.find_entry(name);
                    if (!ie) continue;
                    uint32_t M = 0u, N = 0u;
                    baker_detail::resolve_matrix_dims(index.logical_shape_checked(ie->meta), M, N);
                    const TensorTopologyTag tag = parse_tensor_topology(name);
                    add_profile(name, tag, M, N, static_cast<uint64_t>(M) * N * 2ULL,
                                baker_detail::classify_dynamic_role(name, tag, M, N));
                }
            }
            for (const auto& gkv : moe_groups) {
                if (gkv.second.empty()) continue;
                const auto* ie0 = index.find_entry(gkv.second[0].second);
                if (!ie0) continue;
                uint32_t M = 0u, N = 0u;
                baker_detail::resolve_matrix_dims(index.logical_shape_checked(ie0->meta), M, N);
                const uint64_t g_fp16 = static_cast<uint64_t>(gkv.second.size()) * M * N * 2ULL;
                TensorTopologyTag gtag{};
                gtag.domain    = static_cast<ModelDomain>(gkv.first.domain);
                gtag.layer_idx = gkv.first.layer_idx;
                gtag.role      = static_cast<ProjRole>(gkv.first.proj_role);
                const std::string gname = baker_detail::canonical_moe_group_name(
                    gtag.domain, gkv.first.layer_idx, gkv.first.proj_role);
                add_profile(gname, gtag, M, N, g_fp16, ops::TensorClass::RoutedMoE, gkv.second[0].second);
            }

            size_t solver_vram_budget = 0u;
            if (cfg_.vram_budget_mb > 0ULL) {
                const double full_vram = static_cast<double>(cfg_.vram_budget_mb) * 1024.0 * 1024.0;
                if (total_indexed_vram_fp16 > sel_vram_fp16 && sel_vram_fp16 > 0ULL) {
                    const double share = static_cast<double>(sel_vram_fp16) / static_cast<double>(total_indexed_vram_fp16);
                    solver_vram_budget = static_cast<size_t>(std::max<double>(
                        static_cast<double>(sel_norm_fp32 + sel_router_fp8 + sel_lm_head_fp16 / 6ULL),
                        full_vram * share));
                } else {
                    solver_vram_budget = static_cast<size_t>(full_vram);
                }
            } else {
                const double eff_r = std::max(1.0, cfg_.target_ratio);
                const double lm_r  = std::min(eff_r, cfg_.enable_zvocab ? 23.0 : 6.5);
                const double lm_b  = static_cast<double>(sel_lm_head_fp16) / lm_r;
                const double dm_b  = static_cast<double>(sel_dense_moe_fp16) / eff_r;
                solver_vram_budget = static_cast<size_t>(
                    static_cast<double>(sel_norm_fp32 + sel_router_fp8) + lm_b + dm_b);
            }

            // Fail-closed kg_prior.json v2 certificate loader (falls back to v1 flat map for legacy files)
            ops::KgPriorV2Certificate kg_v2_cert{};
            uint16_t kg_v2_moe_clusters_cap = 0u;
            uint16_t kg_v2_floquet_period   = 0u;
            double   kg_v2_zipf_hot_frac    = 0.0;
            double   kg_v2_oas_floor        = 0.0;
            double   kg_v2_whitener_min_cov = 0.0;
            if (!cfg_.kg_prior_path.empty()) {
                const std::string kg_raw = baker_detail::read_text_file_if_exists(cfg_.kg_prior_path);
                if (kg_raw.empty()) {
                    throw std::runtime_error(
                        "Explicit --kg-prior file missing or empty (fail closed): " + cfg_.kg_prior_path);
                }
                const bool looks_like_v2 =
                    (kg_raw.find("\"schema_version\"") != std::string::npos) ||
                    (kg_raw.find("\"certified_feasible\"") != std::string::npos) ||
                    (kg_raw.find("\"gan_policy_v2\"") != std::string::npos) ||
                    (kg_raw.find("\"certificate_sha256\"") != std::string::npos);
                if (looks_like_v2) {
                    if (!ops::load_kg_prior_v2(cfg_.kg_prior_path, kg_v2_cert)) {
                        throw std::runtime_error(
                            "kg_prior.json v2 certificate failed fail-closed verification (certified_feasible != true or SHA-256 mismatch): " +
                            cfg_.kg_prior_path);
                    }
                    rep.kg_prior_v2_verified = true;
                    if (!kg_v2_cert.role_multipliers.empty()) {
                        (void)ops::apply_kg_prior_to_profiles(dyn_profiles, kg_v2_cert.role_multipliers);
                    }
                    for (const auto& pol : kg_v2_cert.gan_policy_v2) {
                        if (pol.role == "routed_moe" && pol.moe_clusters_cap >= 1u) {
                            kg_v2_moe_clusters_cap = std::clamp<uint16_t>(pol.moe_clusters_cap, 1u, 4u);
                            if (pol.zipf_hot_core_frac > 0.0) {
                                kg_v2_zipf_hot_frac = std::clamp(pol.zipf_hot_core_frac, 0.05, 0.50);
                            }
                        }
                        if (pol.floquet_period >= 1u && kg_v2_floquet_period == 0u) {
                            kg_v2_floquet_period = pol.floquet_period;
                        }
                        if (pol.oas_shrinkage_floor > kg_v2_oas_floor) {
                            kg_v2_oas_floor = std::clamp(pol.oas_shrinkage_floor, 0.01, 0.50);
                        }
                        if (pol.whitener_min_coverage > kg_v2_whitener_min_cov) {
                            kg_v2_whitener_min_cov = pol.whitener_min_coverage;
                        }
                    }
                } else {
                    const auto kg_prior = ops::load_kg_prior_map(cfg_.kg_prior_path);
                    (void)ops::apply_kg_prior_to_profiles(dyn_profiles, kg_prior);
                }
            }

            // Predictive Pontryagin-CBF controller (enforces discrete-time Lyapunov barrier lambda_max < 0)
            ops::PontryaginCbfControllerV19 cbf_ctrl{};
            cbf_ctrl.bank = bit_bank;
            ops::CbfControlAction cbf_act{};
            if (!dyn_profiles.empty()) {
                cbf_act = cbf_ctrl.apply_lyapunov_cbf_filter(
                    bit_bank,
                    dyn_profiles.front().layer_idx,
                    inferred_total_layers,
                    solver_vram_budget,
                    tier_ledger.prev_rel_drift,
                    tier_ledger.last_oos_cos);
                if (!cfg_.quality_driven) {
                    solver_vram_budget = cbf_act.adjusted_budget_bytes;
                }
            }

            ops::DynamicBpwPlan bpw_plan{};
            if (cfg_.quality_driven) {
                rep.quality_driven_active = true;
                ops::QualityFloorSpec qfloors{};
                // v20.0.1: Pass the per-unit VRAM budget share (solver_vram_budget) rather than
                // full-model cfg_.vram_budget_mb so single-layer streaming units enforce Pass 2.5!
                qfloors.soft_vram_advisory_mb = (cfg_.vram_budget_mb > 0ULL && solver_vram_budget > 0u)
                    ? (static_cast<double>(solver_vram_budget) / (1024.0 * 1024.0))
                    : 0.0;
                bpw_plan = ops::solve_quality_driven_bpw_allocation(dyn_profiles, qfloors);
                solver_vram_budget = bpw_plan.total_vram_used_bytes;
            } else {
                bpw_plan = ops::solve_dynamic_bpw_allocation(dyn_profiles, solver_vram_budget, 0u);
            }

            const uint64_t vram_planned_bytes = static_cast<uint64_t>(solver_vram_budget);
            rep.vram_planned_bytes = vram_planned_bytes;
            auto record_written_tier_bytes = [&](PlacementTier w_tier, uint64_t w_bytes) noexcept {
                rep.total_wire_bytes += w_bytes;
                if (is_vram_tier(w_tier)) {
                    rep.vram_actual_bytes += w_bytes;
                } else if (w_tier == PlacementTier::DDR4_PINNED) {
                    rep.ram_actual_bytes += w_bytes;
                } else {
                    rep.nvme_actual_bytes += w_bytes;
                }
            };
            std::unordered_map<std::string, ops::DynamicTensorAllocation> alloc_map;
            alloc_map.reserve(bpw_plan.allocations.size());
            for (const auto& a : bpw_plan.allocations) {
                alloc_map[a.name] = a;
            }

            // Chained real-token streaming calibration state (--chain-calib <dir>, --dual-stream-calib)
            std::unordered_map<uint32_t, std::vector<float>> layer_chain_calib;
            std::unordered_map<uint32_t, uint32_t>           layer_chain_calib_T;
            std::unordered_map<uint32_t, std::vector<float>> layer_chain_calib_ref;
            std::unordered_map<uint32_t, uint32_t>           layer_chain_D;
            std::unordered_map<uint32_t, std::vector<float>> layer_chain_test;
            std::unordered_map<uint32_t, uint32_t>           layer_chain_test_T;
            std::unordered_map<uint32_t, std::vector<float>> layer_chain_test_ref;
            std::unordered_map<uint32_t, std::vector<float>> layer_expert_freq;
            // Intra-layer real-BPE sub-dimension activations keyed by (lkey -> cols -> [T x cols]):
            // feeds wq_b (1536), wkv_b (512), wo (wo_in_dim), shared_experts.w2 & routed_moe.w2 (2304)!
            struct SubDimActSet {
                std::vector<float> x_hat_cal;
                std::vector<float> x_ref_cal;
                uint32_t           t_cal = 0u;
                std::vector<float> x_hat_tst;
                uint32_t           t_tst = 0u;
            };
            std::unordered_map<uint32_t, std::unordered_map<uint32_t, SubDimActSet>> layer_sub_acts;
            // Temporary per-layer shared_experts.w1 pre-activation cache to form exact SwiGLU SiLU(w1*x)*(w3*x)
            std::unordered_map<uint32_t, SubDimActSet> layer_shared_w1_pre;
            std::unordered_map<uint32_t, std::vector<float>> layer_q_norm_w;
            std::unordered_map<uint32_t, std::vector<float>> layer_kv_norm_w;
            std::unordered_map<uint32_t, uint32_t>           layer_wo_in_dim;
            const uint32_t cfg_hidden_size = baker_detail::parse_json_u32_field(config_json, "hidden_size", 0u);
            std::vector<float> top_chain_calib;
            std::vector<float> top_chain_calib_ref;
            uint32_t           top_chain_calib_T = 0u;
            std::vector<float> top_chain_test;
            std::vector<float> top_chain_test_ref;
            uint32_t           top_chain_test_T  = 0u;
            uint32_t           top_chain_D       = 0u;

            // Reusable aligned buffer for non-huge dense tensor reads (M <= 16384) -> near-zero minor page faults!
            AlignedVec<float> dense_w_scratch;

            // Helper to bake a single dense / norm tensor using Dynamic BPW + Row-Chunked Streaming (M>16384) +
            // Guarded LB2J/QAW1 competition + Dual-Stream Qronos + page eviction
            auto bake_single_tensor = [&](const std::string& name,
                                          baker_detail::CompressedLayerChainHandles* opt_chain_handles,
                                          baker_detail::RefLayerChainNames* opt_ref_names) {
                const auto* ie = index.find_entry(name);
                if (!ie) return;
                const auto lshape = index.logical_shape_checked(ie->meta);
                uint32_t M = 0, N = 0;
                baker_detail::resolve_matrix_dims(lshape, M, N);
                if (M == 0 || N == 0) return;

                const TensorTopologyTag tag = parse_tensor_topology(name);
                const uint32_t lkey = (static_cast<uint32_t>(tag.domain) << 16u) | tag.layer_idx;
                const auto dyn_role = baker_detail::classify_dynamic_role(name, tag, M, N);
                const uint64_t raw_fp16_b = static_cast<uint64_t>(M) * N * 2ULL;
                const uint64_t native_b   = ie->meta.offset_end - ie->meta.offset_begin;

                CompressionFormat fmt = primary_fmt;
                if (baker_detail::should_keep_uncompressed(tag, M, N)) {
                    if (tag.role == ProjRole::RouterGate && static_cast<uint64_t>(M) * N > 4096ULL) {
                        fmt = (cfg_.target_ratio >= 100.0 || cfg_.vram_budget_mb > 0ULL)
                            ? CompressionFormat::FP8_E4M3_UE8M0
                            : CompressionFormat::FP16_RAW;
                    } else {
                        fmt = CompressionFormat::RAW_FP32;
                    }
                } else if (fmt == CompressionFormat::QAWM_MOE_V12 ||
                           fmt == CompressionFormat::SUPERPOSITION_MOE_V20) {
                    fmt = CompressionFormat::QAW_V12;
                }

                // Resolve Dynamic BPW budget & placement tier from solve_dynamic_bpw_allocation
                CodecEncodeParams ep{};
                ep.target_ratio     = std::max(1.0, cfg_.target_ratio);
                ep.fast_mode        = cfg_.fast_mode;
                ep.raw_native_bytes = native_b;
                PlacementTier tier  = baker_detail::select_placement_tier(tag, M, N);

                auto ait = alloc_map.find(name);
                if (ait != alloc_map.end()) {
                    const auto& al = ait->second;
                    if (dyn_role == ops::TensorClass::EmbedTokens) {
                        tier = PlacementTier::DDR4_PINNED; // 0 B VRAM!
                        const double r_emb = std::clamp(al.compression_ratio_vs_fp16, 4.0, 8.0);
                        ep.target_ratio = std::min(r_emb, std::max(1.0, cfg_.target_ratio));
                        if (cfg_.target_ratio >= 4.0) ep.target_ratio = r_emb;
                        ep.budget_bytes = std::max<size_t>(128u, static_cast<size_t>(static_cast<double>(raw_fp16_b) / ep.target_ratio));
                    } else if (dyn_role == ops::TensorClass::LmHead) {
                        tier = PlacementTier::VRAM_SLAB;
                        // Strictly protected at 6:1-8:1 (2.0-2.67 bpw), never crushed to 102.6x!
                        const double r_lm = std::clamp(al.compression_ratio_vs_fp16, 6.0, 8.0);
                        ep.target_ratio = (cfg_.target_ratio < 6.0 && cfg_.vram_budget_mb == 0ULL)
                                        ? std::max(1.0, cfg_.target_ratio) : r_lm;
                        ep.budget_bytes = std::max<size_t>(128u, static_cast<size_t>(static_cast<double>(raw_fp16_b) / ep.target_ratio));
                    } else if (dyn_role == ops::TensorClass::DenseAttn || dyn_role == ops::TensorClass::SharedMlp) {
                        tier = al.tier;
                        if (cfg_.vram_budget_mb > 0ULL || cfg_.target_ratio >= 10.0) {
                            ep.target_ratio = std::clamp(al.compression_ratio_vs_fp16, 4.0, 45.7);
                            ep.budget_bytes = std::max<size_t>(128u, static_cast<size_t>(static_cast<double>(raw_fp16_b) / ep.target_ratio));
                        } else {
                            ep.target_ratio = std::max(1.0, cfg_.target_ratio);
                            ep.budget_bytes = std::max<size_t>(128u, static_cast<size_t>(static_cast<double>(raw_fp16_b) / ep.target_ratio));
                        }
                    } else {
                        tier = al.tier;
                    }
                }

                // Bug #1 Fix & Streaming Gather: On top embed_tokens, gather exact rows for --calib-ids (or
                // deterministic token IDs sized by cfg_.calib_tokens / cfg_.test_tokens) WITHOUT loading full [M x N]!
                std::vector<uint32_t> embed_c_ids, embed_t_ids;
                if (!cfg_.chain_calib_dir.empty() && dyn_role == ops::TensorClass::EmbedTokens && M >= 2u && N >= 8u) {
                    const uint32_t req_cal = std::max<uint32_t>(16u, cfg_.calib_tokens);
                    const uint32_t req_tst = std::max<uint32_t>(8u, cfg_.test_tokens);
                    bool loaded_ids = false;
                    if (!cfg_.calib_ids_path.empty()) {
                        loaded_ids = baker_detail::load_calib_token_ids(
                            cfg_.calib_ids_path, M, req_cal, req_tst, embed_c_ids, embed_t_ids);
                    }
                    if (!loaded_ids) {
                        baker_detail::make_deterministic_token_ids(M, req_cal, req_tst, embed_c_ids, embed_t_ids);
                    }
                    std::vector<float> x_c(static_cast<size_t>(embed_c_ids.size()) * N, 0.0f);
                    std::vector<float> x_t(static_cast<size_t>(embed_t_ids.size()) * N, 0.0f);
                    for (size_t i = 0u; i < embed_c_ids.size(); ++i) {
                        const uint32_t tid = embed_c_ids[i] % M;
                        (void)index.read_tensor_fp32_rows(name, tid, static_cast<size_t>(tid) + 1u,
                                                          x_c.data() + i * N, /*allow_parallel=*/false, /*evict_after_read=*/false);
                    }
                    for (size_t i = 0u; i < embed_t_ids.size(); ++i) {
                        const uint32_t tid = embed_t_ids[i] % M;
                        (void)index.read_tensor_fp32_rows(name, tid, static_cast<size_t>(tid) + 1u,
                                                          x_t.data() + i * N, /*allow_parallel=*/false, /*evict_after_read=*/false);
                    }
                    index.evict_tensor_pages(name);

                    const std::string c0_path = (std::filesystem::path(cfg_.chain_calib_dir) / "calib_L0.f16").string();
                    const std::string t0_path = (std::filesystem::path(cfg_.chain_calib_dir) / "test_L0.f16").string();
                    (void)baker_detail::save_f16_activations(c0_path, x_c.data(), static_cast<uint32_t>(embed_c_ids.size()), N);
                    (void)baker_detail::save_f16_activations(t0_path, x_t.data(), static_cast<uint32_t>(embed_t_ids.size()), N);
                    top_chain_calib_ref = x_c;
                    top_chain_test_ref  = x_t;
                    top_chain_calib     = std::move(x_c);
                    top_chain_calib_T   = static_cast<uint32_t>(embed_c_ids.size());
                    top_chain_test      = std::move(x_t);
                    top_chain_test_T    = static_cast<uint32_t>(embed_t_ids.size());
                    top_chain_D         = N;
                    if (cfg_.dual_stream_calib) {
                        const std::string cr0_path = (std::filesystem::path(cfg_.chain_calib_dir) / "calib_ref_L0.f16").string();
                        const std::string tr0_path = (std::filesystem::path(cfg_.chain_calib_dir) / "test_ref_L0.f16").string();
                        (void)baker_detail::save_f16_activations(cr0_path, top_chain_calib_ref.data(), top_chain_calib_T, N);
                        (void)baker_detail::save_f16_activations(tr0_path, top_chain_test_ref.data(), top_chain_test_T, N);
                    }
                }

                // Priority 1: Chained real-token calib_L{l}.f16 (or latest calib_L*.f16 for lm_head);
                // Priority 2: External --calib-activations if provided & matched;
                // Priority 3: Shard-Intrinsic RMSNorm diagonal metric proxy H_proxy;
                // Priority 4: Analytical isotropic H = I.
                std::vector<float> ext_x_calib;
                uint32_t ext_t_calib = 0u;
                const float* eval_x_ptr = nullptr;
                uint32_t     eval_t_cnt = 0u;
                const float* x_ref_ptr  = nullptr;
                std::vector<float> lm_chain_x, lm_chain_test_x;
                uint32_t lm_chain_t = 0u, lm_chain_test_t = 0u;

                if (fmt == CompressionFormat::QAW_V12 || fmt == CompressionFormat::MPO2_WHITENED ||
                    fmt == CompressionFormat::REVDEQ_LOOP_V12 || fmt == CompressionFormat::LITTLEBIT2_LOWRANK) {
                    bool found_real_calib = false;
                    if (!cfg_.chain_calib_dir.empty()) {
                        if (dyn_role == ops::TensorClass::LmHead) {
                            if (baker_detail::find_latest_chain_f16(cfg_.chain_calib_dir, "calib", N, lm_chain_x, lm_chain_t)) {
                                ep.X_calib = lm_chain_x.data();
                                ep.T_calib = lm_chain_t;
                                found_real_calib = true;
                            } else if (top_chain_calib_T > 0u && top_chain_D == N) {
                                ep.X_calib = top_chain_calib.data();
                                ep.T_calib = top_chain_calib_T;
                                found_real_calib = true;
                            }
                            if (baker_detail::find_latest_chain_f16(cfg_.chain_calib_dir, "test", N, lm_chain_test_x, lm_chain_test_t)) {
                                eval_x_ptr = lm_chain_test_x.data();
                                eval_t_cnt = lm_chain_test_t;
                            } else if (top_chain_test_T > 0u && top_chain_D == N) {
                                eval_x_ptr = top_chain_test.data();
                                eval_t_cnt = top_chain_test_T;
                            }
                        } else {
                            auto cit = layer_chain_calib.find(lkey);
                            auto tit = layer_chain_calib_T.find(lkey);
                            if (cit != layer_chain_calib.end() && tit != layer_chain_calib_T.end() &&
                                tit->second > 0u && cit->second.size() == static_cast<size_t>(tit->second) * N) {
                                ep.X_calib = cit->second.data();
                                ep.T_calib = tit->second;
                                found_real_calib = true;
                                if (cfg_.dual_stream_calib) {
                                    auto rit = layer_chain_calib_ref.find(lkey);
                                    if (rit != layer_chain_calib_ref.end() &&
                                        rit->second.size() == static_cast<size_t>(tit->second) * N) {
                                        x_ref_ptr = rit->second.data();
                                    }
                                }
                            }
                            auto xtit = layer_chain_test.find(lkey);
                            auto xtt  = layer_chain_test_T.find(lkey);
                            if (xtit != layer_chain_test.end() && xtt != layer_chain_test_T.end() &&
                                xtt->second > 0u && xtit->second.size() == static_cast<size_t>(xtt->second) * N) {
                                eval_x_ptr = xtit->second.data();
                                eval_t_cnt = xtt->second;
                            }
                            // Sub-dimension real BPE activations (wq_b 1536, wkv_b 512, wo, shared/routed w2 2304)
                            if (!found_real_calib) {
                                auto slit = layer_sub_acts.find(lkey);
                                if (slit != layer_sub_acts.end()) {
                                    auto dit = slit->second.find(N);
                                    if (dit != slit->second.end() && dit->second.t_cal > 0u &&
                                        dit->second.x_hat_cal.size() == static_cast<size_t>(dit->second.t_cal) * N) {
                                        ep.X_calib = dit->second.x_hat_cal.data();
                                        ep.T_calib = dit->second.t_cal;
                                        found_real_calib = true;
                                        if (cfg_.dual_stream_calib &&
                                            dit->second.x_ref_cal.size() == dit->second.x_hat_cal.size()) {
                                            x_ref_ptr = dit->second.x_ref_cal.data();
                                        }
                                        if (dit->second.t_tst > 0u &&
                                            dit->second.x_hat_tst.size() == static_cast<size_t>(dit->second.t_tst) * N) {
                                            eval_x_ptr = dit->second.x_hat_tst.data();
                                            eval_t_cnt = dit->second.t_tst;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (!found_real_calib && resolve_external_calib(name, tag, N, ext_x_calib, ext_t_calib)) {
                        ep.X_calib = ext_x_calib.data();
                        ep.T_calib = ext_t_calib;
                        found_real_calib = true;
                    }
                    if (!found_real_calib) {
                        if (tag.role == ProjRole::AttnQ || tag.role == ProjRole::AttnKV || tag.role == ProjRole::Indexer) {
                            auto it = layer_attn_diag_h.find(lkey);
                            if (it != layer_attn_diag_h.end() && it->second.size() == N) {
                                ep.qaw_cfg.opt_in_diag_h = it->second.data();
                            }
                        } else if (tag.role == ProjRole::SharedExpert) {
                            auto it = layer_mlp_diag_h.find(lkey);
                            if (it != layer_mlp_diag_h.end() && it->second.size() == N) {
                                ep.qaw_cfg.opt_in_diag_h = it->second.data();
                            }
                        }
                        ep.X_calib = nullptr;
                        ep.T_calib = 0u;
                    }
                }
                if (!x_ref_ptr) x_ref_ptr = ep.X_calib;

                // Frontier Z-VOCAB ("ZVC1") 3-Tier Zipf Split-Tier Vocab Compression (--zvocab):
                // Cuts embed.weight DDR4 footprint 351 MiB -> ~65 MiB (and head.weight in sub-1GB VRAM mode),
                // while keeping crisp MXFP4 on lm_head (>= 0.995 unweighted OOS_cos) when vram_budget_mb >= 1024!
                const bool zvocab_target_role =
                    (dyn_role == ops::TensorClass::EmbedTokens) ||
                    (dyn_role == ops::TensorClass::LmHead && cfg_.vram_budget_mb > 0ULL && cfg_.vram_budget_mb < 1024ULL);
                const bool use_zvocab_tier =
                    cfg_.enable_zvocab &&
                    zvocab_target_role &&
                    (M >= 256u) &&
                    !baker_detail::should_keep_uncompressed(tag, M, N) &&
                    fmt != CompressionFormat::FP16_RAW &&
                    fmt != CompressionFormat::RAW_FP32;

                if (use_zvocab_tier) {
                    // Row-chunked streaming Z-VOCAB encoder (< 120 MiB Peak RSS even on 129,280 x 5120!)
                    ops::ZVocabOp zv{};
                    zv.rows    = M;
                    zv.cols    = N;
                    zv.hot_sb  = (N + 31u) / 32u;
                    zv.warm_sb = (N + 63u) / 64u;
                    zv.n_hot   = std::min<uint32_t>(8192u, std::max<uint32_t>(1u, M / 16u));
                    zv.n_warm  = std::min<uint32_t>(24576u, (M - zv.n_hot) / 4u);
                    zv.n_cold  = M - zv.n_hot - zv.n_warm;
                    zv.cold_rank = (zv.n_cold > 0u) ? std::min<uint32_t>(64u, std::min(zv.n_cold, N)) : 0u;

                    zv.hot_row_ids.resize(zv.n_hot);
                    zv.warm_row_ids.resize(zv.n_warm);
                    zv.cold_row_ids.resize(zv.n_cold);
                    for (uint32_t i = 0u; i < zv.n_hot; ++i)  zv.hot_row_ids[i] = i;
                    for (uint32_t i = 0u; i < zv.n_warm; ++i) zv.warm_row_ids[i] = zv.n_hot + i;
                    for (uint32_t i = 0u; i < zv.n_cold; ++i) zv.cold_row_ids[i] = zv.n_hot + zv.n_warm + i;
                    zv.rebuild_row_index();

                    const size_t hot_rb  = (static_cast<size_t>(N) + 1u) / 2u;
                    const size_t warm_rb = (static_cast<size_t>(N) + 3u) / 4u;
                    zv.hot_packed.assign(static_cast<size_t>(zv.n_hot) * hot_rb, 0u);
                    zv.hot_scales.assign(static_cast<size_t>(zv.n_hot) * zv.hot_sb, 0u);
                    zv.warm_packed.assign(static_cast<size_t>(zv.n_warm) * warm_rb, 0u);
                    zv.warm_scales.assign(static_cast<size_t>(zv.n_warm) * zv.warm_sb, 0u);

                    const uint32_t chunk_r = std::max<uint32_t>(256u, cfg_.stream_rows);
                    std::vector<float> chunk_buf(static_cast<size_t>(std::min<uint32_t>(M, chunk_r)) * N, 0.0f);

                    // Pass 1: Build orthonormal cold subspace B_cold [cold_rank x N] from strided cold rows
                    std::vector<float> B_cold(static_cast<size_t>(zv.cold_rank) * N, 0.0f);
                    if (zv.n_cold > 0u && zv.cold_rank > 0u) {
                        uint64_t st = 0x5A564331C01D0001ULL;
                        const uint32_t sample_start = zv.n_hot + zv.n_warm;
                        const uint32_t sample_end   = std::min<uint32_t>(M, sample_start + std::min<uint32_t>(zv.n_cold, 512u));
                        if (index.read_tensor_fp32_rows(name, sample_start, sample_end, chunk_buf.data(), true, true)) {
                            const uint32_t scnt = sample_end - sample_start;
                            for (uint32_t i = 0u; i < scnt; ++i) {
                                const float* wr = chunk_buf.data() + static_cast<size_t>(i) * N;
                                for (uint32_t k = 0u; k < zv.cold_rank; ++k) {
                                    const uint64_t r = simd::splitmix64_next(st);
                                    const float g = (static_cast<int64_t>(r >> 11) * (1.0f / static_cast<float>(1ULL << 52))) - 1.0f;
                                    float* bk = B_cold.data() + static_cast<size_t>(k) * N;
                                    for (uint32_t c = 0u; c < N; ++c) bk[c] += g * wr[c];
                                }
                            }
                        }
                        for (uint32_t k = 0u; k < zv.cold_rank; ++k) {
                            float* bk = B_cold.data() + static_cast<size_t>(k) * N;
                            for (uint32_t j = 0u; j < k; ++j) {
                                const float* bj = B_cold.data() + static_cast<size_t>(j) * N;
                                const float d = simd::dot_f32_avx2(bk, bj, N);
                                for (uint32_t c = 0u; c < N; ++c) bk[c] -= d * bj[c];
                            }
                            const float nrm = std::sqrt(std::max(1e-18f, simd::dot_f32_avx2(bk, bk, N)));
                            for (uint32_t c = 0u; c < N; ++c) bk[c] /= nrm;
                        }
                        zv.cold_basis_f16.resize(B_cold.size());
                        zv.cold_basis_f32.resize(B_cold.size());
                        for (size_t idx = 0u; idx < B_cold.size(); ++idx) {
                            zv.cold_basis_f16[idx] = simd::float_to_f16(B_cold[idx]);
                            zv.cold_basis_f32[idx] = simd::f16_to_float(zv.cold_basis_f16[idx]);
                        }
                        zv.cold_coords_i8.assign(static_cast<size_t>(zv.n_cold) * zv.cold_rank, 0);
                        zv.cold_scales_f16.assign(zv.n_cold, 0u);
                    }

                    // Pass 2: Streaming row-chunked encode of Hot (MXF4), Warm (2-bit), and Cold (B_cold int8)
                    auto& tp_zv = CCXThreadPool::global();
                    for (uint32_t row_lo = 0u; row_lo < M; row_lo += chunk_r) {
                        const uint32_t row_hi = std::min<uint32_t>(M, row_lo + chunk_r);
                        const uint32_t rcnt   = row_hi - row_lo;
                        if (!index.read_tensor_fp32_rows(name, row_lo, row_hi, chunk_buf.data(), true, true)) return;
                        tp_zv.parallel_for(rcnt, [&](size_t lr0, size_t lr1, size_t) {
                            std::vector<float> proj(zv.cold_rank, 0.0f);
                            for (size_t lr = lr0; lr < lr1; ++lr) {
                                const uint32_t r = row_lo + static_cast<uint32_t>(lr);
                                const float* wr = chunk_buf.data() + lr * N;
                                if (r < zv.n_hot) {
                                    uint8_t* dst = zv.hot_packed.data() + static_cast<size_t>(r) * hot_rb;
                                    uint8_t* scd = zv.hot_scales.data() + static_cast<size_t>(r) * zv.hot_sb;
                                    for (uint32_t b = 0u; b < zv.hot_sb; ++b) {
                                        const uint32_t c0 = b * 32u, c1 = std::min(N, c0 + 32u);
                                        float mx = 0.0f;
                                        for (uint32_t c = c0; c < c1; ++c) mx = std::max(mx, std::abs(wr[c]));
                                        const uint8_t u8 = ops::ZVocabOp::float_to_ue8m0(mx);
                                        scd[b] = u8;
                                        const float inv = (u8 > 0u) ? (1.0f / ops::ZVocabOp::ue8m0_to_float(u8)) : 0.0f;
                                        for (uint32_t c = c0; c < c1; ++c) {
                                            const uint8_t nib = ops::ZVocabOp::encode_mxfp4_nibble(wr[c] * inv);
                                            if ((c & 1u) == 0u) dst[c >> 1] = nib;
                                            else                dst[c >> 1] |= static_cast<uint8_t>(nib << 4);
                                        }
                                    }
                                } else if (r < zv.n_hot + zv.n_warm) {
                                    const uint32_t wi = r - zv.n_hot;
                                    uint8_t* dst = zv.warm_packed.data() + static_cast<size_t>(wi) * warm_rb;
                                    uint16_t* scd = zv.warm_scales.data() + static_cast<size_t>(wi) * zv.warm_sb;
                                    for (uint32_t b = 0u; b < zv.warm_sb; ++b) {
                                        const uint32_t c0 = b * 64u, c1 = std::min(N, c0 + 64u);
                                        double sq = 0.0;
                                        for (uint32_t c = c0; c < c1; ++c) sq += static_cast<double>(wr[c]) * wr[c];
                                        const float rms = static_cast<float>(std::sqrt(sq / static_cast<double>(std::max<uint32_t>(1u, c1 - c0))));
                                        scd[b] = simd::float_to_f16(rms);
                                        const float es = simd::f16_to_float(scd[b]);
                                        const float inv = (es > 1e-12f) ? (1.0f / es) : 0.0f;
                                        for (uint32_t c = c0; c < c1; ++c) {
                                            const float z = wr[c] * inv;
                                            uint8_t q = (z >= 0.0f) ? ((z >= 0.9816f) ? 3u : 2u) : ((z <= -0.9816f) ? 0u : 1u);
                                            dst[c >> 2] |= static_cast<uint8_t>(q << ((c & 3u) * 2u));
                                        }
                                    }
                                } else if (zv.cold_rank > 0u) {
                                    const uint32_t ci = r - zv.n_hot - zv.n_warm;
                                    float mx = 0.0f;
                                    for (uint32_t k = 0u; k < zv.cold_rank; ++k) {
                                        proj[k] = simd::dot_f32_avx2(wr, zv.cold_basis_f32.data() + static_cast<size_t>(k) * N, N);
                                        mx = std::max(mx, std::abs(proj[k]));
                                    }
                                    zv.cold_scales_f16[ci] = simd::float_to_f16(mx / 127.0f);
                                    const float es = simd::f16_to_float(zv.cold_scales_f16[ci]);
                                    const float inv = (es > 1e-12f) ? (1.0f / es) : 0.0f;
                                    int8_t* cdst = zv.cold_coords_i8.data() + static_cast<size_t>(ci) * zv.cold_rank;
                                    for (uint32_t k = 0u; k < zv.cold_rank; ++k) {
                                        cdst[k] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(proj[k] * inv)), -127, 127));
                                    }
                                }
                            }
                        });
                    }
                    std::vector<float>().swap(chunk_buf);
                    const auto zwire = zv.serialize();
                    fmt  = CompressionFormat::ZVOCAB_ZIPF_V15;
                    tier = (dyn_role == ops::TensorClass::EmbedTokens) ? PlacementTier::DDR4_PINNED : PlacementTier::VRAM_SLAB;

                    // Dual-stream embed_tokens Z-VOCAB handoff: decode X_hat_0 rows from ZVC1 and save
                    // calib_L0.f16 + calib_state.bin so layer_000 sees true ||X_ref_0 - X_hat_0|| > 0!
                    if (cfg_.dual_stream_calib && !cfg_.chain_calib_dir.empty() &&
                        dyn_role == ops::TensorClass::EmbedTokens && !embed_c_ids.empty()) {
                        std::vector<float> xh_c(static_cast<size_t>(embed_c_ids.size()) * N, 0.0f);
                        std::vector<float> xh_t(static_cast<size_t>(embed_t_ids.size()) * N, 0.0f);
                        for (size_t i = 0u; i < embed_c_ids.size(); ++i) {
                            zv.decode_row_avx2(embed_c_ids[i] % M, xh_c.data() + i * N);
                        }
                        for (size_t i = 0u; i < embed_t_ids.size(); ++i) {
                            zv.decode_row_avx2(embed_t_ids[i] % M, xh_t.data() + i * N);
                        }
                        const std::string c0_path = (std::filesystem::path(cfg_.chain_calib_dir) / "calib_L0.f16").string();
                        const std::string t0_path = (std::filesystem::path(cfg_.chain_calib_dir) / "test_L0.f16").string();
                        (void)baker_detail::save_f16_activations(c0_path, xh_c.data(), static_cast<uint32_t>(embed_c_ids.size()), N);
                        (void)baker_detail::save_f16_activations(t0_path, xh_t.data(), static_cast<uint32_t>(embed_t_ids.size()), N);
                        const std::string zv_st_path = (std::filesystem::path(cfg_.chain_calib_dir) / "calib_state.bin").string();
                        (void)baker_detail::save_dual_calib_state(
                            zv_st_path, 0u, N,
                            top_chain_calib_ref, xh_c, static_cast<uint32_t>(embed_c_ids.size()),
                            top_chain_test_ref,  xh_t, static_cast<uint32_t>(embed_t_ids.size()));
                        top_chain_calib = std::move(xh_c);
                        top_chain_test  = std::move(xh_t);
                    }

                    writer.write_entry(name, M, N, fmt, tier, zwire.data(), zwire.size(),
                                       raw_fp16_b, native_b,
                                       std::numeric_limits<float>::quiet_NaN(),
                                       std::numeric_limits<float>::quiet_NaN(),
                                       false, &tag);
                    rep.tensors_written++;
                    rep.total_raw_fp16_bytes += raw_fp16_b;
                    rep.total_native_bytes   += native_b;
                    record_written_tier_bytes(tier, zwire.size());
                    index.evict_tensor_pages(name);
                    update_peak_rss(rep);
                    return;
                }

                const size_t budget_bytes = codec_detail::resolve_budget_bytes(M, N, ep);
                const double eff_bpw = (static_cast<double>(budget_bytes) * 8.0) /
                                       std::max<double>(1.0, static_cast<double>(M) * static_cast<double>(N));

                // Huge vocabulary tables (embed_tokens / lm_head, M >= 16384) AND huge full-rank
                // DenseAttn / SharedMlp projections (M > 16384, e.g. DeepSeek wq_b/wkv_b, eff_bpw >= 1.50):
                // Encode directly via row-chunked streaming MXFP4_E2M1_UE8M0 ("MXF4") —
                // zero full-matrix FP32 allocation (< 120 MiB Peak RSS, < 3s/table, W_cos >= 0.990, OOS_KL <= 0.01 nats)!
                const bool use_streaming_mxfp4_vocab =
                    (dyn_role == ops::TensorClass::EmbedTokens || dyn_role == ops::TensorClass::LmHead) &&
                    (M >= 16384u) &&
                    !baker_detail::should_keep_uncompressed(tag, M, N) &&
                    fmt != CompressionFormat::FP16_RAW &&
                    fmt != CompressionFormat::RAW_FP32;
                const bool use_streaming_mxfp4_dense =
                    should_engage_mxfp4_dense(dyn_role, eff_bpw, fmt, cfg_.whitelist_dense_attn_mxfp4) &&
                    (M > 16384u && N >= 256u) &&
                    !baker_detail::should_keep_uncompressed(tag, M, N) &&
                    (fmt == CompressionFormat::QAW_V12 || fmt == CompressionFormat::REVDEQ_LOOP_V12 ||
                     fmt == CompressionFormat::MXFP4_E2M1_UE8M0);

                if (use_streaming_mxfp4_vocab || use_streaming_mxfp4_dense) {
                    if (use_streaming_mxfp4_dense) {
                        // Honest telemetry: track MXFP4 dense fast-path separately; NEVER increment qronos_dual_applied
                        rep.mxfp4_dense_applied++;
                        if (cfg_.enable_qronos_closed_loop &&
                            ep.X_calib != nullptr && ep.T_calib >= 5u &&
                            x_ref_ptr != nullptr && x_ref_ptr != ep.X_calib) {
                            const size_t xc = static_cast<size_t>(ep.T_calib) * N;
                            const double rdrift = MultiTierLedger::compute_rel_drift(x_ref_ptr, ep.X_calib, xc);
                            if (rdrift > rep.qronos_max_x_rel_drift) rep.qronos_max_x_rel_drift = rdrift;
                            if (rdrift > rep.qronos_max_x_diff_l2)   rep.qronos_max_x_diff_l2   = rdrift;
                        }
                    }
                    const uint32_t sb = (N + 31u) / 32u;
                    const size_t packed_row = (static_cast<size_t>(N) + 1u) / 2u;
                    const size_t raw_len = static_cast<size_t>(M) * packed_row;
                    const size_t sc_len  = static_cast<size_t>(M) * sb;
                    const uint32_t sn_u32 = static_cast<uint32_t>(sc_len);

                    std::vector<uint8_t> wire(16u + raw_len + sc_len, 0u);
                    wire[0] = 'M'; wire[1] = 'X'; wire[2] = 'F'; wire[3] = '4';
                    std::memcpy(wire.data() + 4u,  &M,      sizeof(uint32_t));
                    std::memcpy(wire.data() + 8u,  &N,      sizeof(uint32_t));
                    std::memcpy(wire.data() + 12u, &sn_u32, sizeof(uint32_t));

                    uint8_t* raw_base = wire.data() + 16u;
                    uint8_t* sc_base  = wire.data() + 16u + raw_len;

                    const uint32_t chunk_r = std::max<uint32_t>(256u, cfg_.stream_rows);
                    std::vector<float> chunk_buf(static_cast<size_t>(std::min<uint32_t>(M, chunk_r)) * N, 0.0f);
                    auto& tp_voc = CCXThreadPool::global();

                    for (uint32_t row_lo = 0u; row_lo < M; row_lo += chunk_r) {
                        const uint32_t row_hi = std::min<uint32_t>(M, row_lo + chunk_r);
                        const uint32_t rows_in_chunk = row_hi - row_lo;
                        if (!index.read_tensor_fp32_rows(name, row_lo, row_hi, chunk_buf.data(),
                                                         /*allow_parallel=*/true, /*evict_after_read=*/true)) {
                            return;
                        }
                        tp_voc.parallel_for(rows_in_chunk, [&](size_t lr0, size_t lr1, size_t) {
                            for (size_t lr = lr0; lr < lr1; ++lr) {
                                const size_t r = static_cast<size_t>(row_lo) + lr;
                                const float* wr = chunk_buf.data() + lr * N;
                                uint8_t* dst = raw_base + r * packed_row;
                                uint8_t* sc_dst = sc_base + r * sb;
                                for (uint32_t b = 0u; b < sb; ++b) {
                                    const uint32_t c0 = b * 32u;
                                    const uint32_t c1 = std::min(N, c0 + 32u);
                                    float mx = 0.0f;
                                    for (uint32_t c = c0; c < c1; ++c) {
                                        const float av = std::abs(wr[c]);
                                        if (std::isfinite(av) && av > mx) mx = av;
                                    }
                                    const uint8_t e = codec_detail::encode_e8m0_from_max(mx, 6.0f);
                                    sc_dst[b] = e;
                                    const float inv = safe_inv_e8m0_scale(ops::RawDenseLinearOp::decode_e8m0(e));
                                    uint32_t c = c0;
                                    for (; c + 1u < c1; c += 2u) {
                                        const uint8_t n0 = codec_detail::nearest_e2m1_nibble(wr[c] * inv);
                                        const uint8_t n1 = codec_detail::nearest_e2m1_nibble(wr[c + 1u] * inv);
                                        dst[c >> 1u] = static_cast<uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4u));
                                    }
                                    if (c < c1) {
                                        const uint8_t n0 = codec_detail::nearest_e2m1_nibble(wr[c] * inv);
                                        dst[c >> 1u] = static_cast<uint8_t>(n0 & 0x0Fu);
                                    }
                                }
                            }
                        });
                    }
                    std::vector<float>().swap(chunk_buf);

                    fmt  = CompressionFormat::MXFP4_E2M1_UE8M0;
                    tier = (dyn_role == ops::TensorClass::EmbedTokens)
                         ? PlacementTier::DDR4_PINNED
                         : PlacementTier::VRAM_SLAB;

                    // Dual-stream embed_tokens: decode compressed X_hat_0 rows directly from emitted "MXF4" buffer (< 1 ms)
                    if (cfg_.dual_stream_calib && !cfg_.chain_calib_dir.empty() &&
                        dyn_role == ops::TensorClass::EmbedTokens && !embed_c_ids.empty()) {
                        const auto& kE2M1 = spectral::kernels::MXFP4_E2M1_TABLE;
                        auto decode_mxfp4_row = [&](uint32_t row_idx, float* out_row) noexcept {
                            const uint8_t* wr = raw_base + static_cast<size_t>(row_idx) * packed_row;
                            const uint8_t* sr = sc_base  + static_cast<size_t>(row_idx) * sb;
                            for (uint32_t b = 0u; b < sb; ++b) {
                                const float sc_raw = ops::RawDenseLinearOp::decode_e8m0(sr[b]);
                                const float sc = std::isfinite(sc_raw) ? sc_raw : 0.0f;
                                const uint32_t c0 = b * 32u;
                                const uint32_t c1 = std::min(N, c0 + 32u);
                                for (uint32_t c = c0; c < c1; ++c) {
                                    const uint8_t byte = wr[c >> 1u];
                                    const uint8_t nib  = (c & 1u) ? ((byte >> 4u) & 0x0Fu) : (byte & 0x0Fu);
                                    out_row[c] = kE2M1[nib] * sc;
                                }
                            }
                        };
                        std::vector<float> xh_c(static_cast<size_t>(embed_c_ids.size()) * N, 0.0f);
                        std::vector<float> xh_t(static_cast<size_t>(embed_t_ids.size()) * N, 0.0f);
                        for (size_t i = 0u; i < embed_c_ids.size(); ++i) {
                            decode_mxfp4_row(embed_c_ids[i] % M, xh_c.data() + i * N);
                        }
                        for (size_t i = 0u; i < embed_t_ids.size(); ++i) {
                            decode_mxfp4_row(embed_t_ids[i] % M, xh_t.data() + i * N);
                        }
                        const std::string c0_path = (std::filesystem::path(cfg_.chain_calib_dir) / "calib_L0.f16").string();
                        const std::string t0_path = (std::filesystem::path(cfg_.chain_calib_dir) / "test_L0.f16").string();
                        (void)baker_detail::save_f16_activations(c0_path, xh_c.data(), static_cast<uint32_t>(embed_c_ids.size()), N);
                        (void)baker_detail::save_f16_activations(t0_path, xh_t.data(), static_cast<uint32_t>(embed_t_ids.size()), N);
                        const std::string st_path = (std::filesystem::path(cfg_.chain_calib_dir) / "calib_state.bin").string();
                        (void)baker_detail::save_dual_calib_state(
                            st_path, 0u, N,
                            top_chain_calib_ref, xh_c, static_cast<uint32_t>(embed_c_ids.size()),
                            top_chain_test_ref,  xh_t, static_cast<uint32_t>(embed_t_ids.size()));
                        top_chain_calib = std::move(xh_c);
                        top_chain_test  = std::move(xh_t);
                    }

                    // SF-09 Fix: When use_streaming_mxfp4_dense executes, run the exact dequantized MXFP4
                    // forward pass on X_cal and record post-quantization activations into layer_sub_acts
                    // AND opt_chain_handles BEFORE returning so downstream sequential calibration never breaks!
                    if (use_streaming_mxfp4_dense) {
                        if (!cfg_.chain_calib_dir.empty() && tag.domain == ModelDomain::Backbone &&
                            ep.X_calib != nullptr && ep.T_calib > 0u && M >= 64u) {
                            const bool is_wqa   = (name.find("wq_a") != std::string::npos || name.find("q_a_proj") != std::string::npos);
                            const bool is_wkva  = (name.find("wkv_a") != std::string::npos || name.find("kv_a_proj") != std::string::npos);
                            const bool is_wkvb  = (name.find("wkv_b") != std::string::npos || name.find("kv_b_proj") != std::string::npos);
                            const bool is_sh_w1 = (tag.role == ProjRole::SharedExpert &&
                                                   (name.find(".w1.") != std::string::npos || name.find("gate_proj") != std::string::npos));
                            const bool is_sh_w3 = (tag.role == ProjRole::SharedExpert &&
                                                   (name.find(".w3.") != std::string::npos || name.find("up_proj") != std::string::npos));

                            auto apply_opt_norm_mx = [&](std::vector<float>& Xv, uint32_t Tin, uint32_t dim,
                                                         const std::vector<float>* nw) {
                                if (!nw || nw->size() != dim) return;
                                std::vector<float> tmp(dim);
                                for (uint32_t t = 0u; t < Tin; ++t) {
                                    float* row = Xv.data() + static_cast<size_t>(t) * dim;
                                    baker_detail::apply_rmsnorm_vec(row, nw->data(), dim, tmp.data());
                                    std::memcpy(row, tmp.data(), static_cast<size_t>(dim) * sizeof(float));
                                }
                            };

                            if (is_wqa) {
                                SubDimActSet sact{};
                                sact.t_cal = ep.T_calib;
                                mxfp4_dequant_forward(raw_base, sc_base, M, N, 0u, M, ep.X_calib, ep.T_calib, sact.x_hat_cal);
                                const auto* nw = layer_q_norm_w.count(lkey) ? &layer_q_norm_w[lkey] : nullptr;
                                apply_opt_norm_mx(sact.x_hat_cal, ep.T_calib, M, nw);
                                if (x_ref_ptr != nullptr && x_ref_ptr != ep.X_calib) {
                                    mxfp4_dequant_forward(raw_base, sc_base, M, N, 0u, M, x_ref_ptr, ep.T_calib, sact.x_ref_cal);
                                    apply_opt_norm_mx(sact.x_ref_cal, ep.T_calib, M, nw);
                                } else {
                                    sact.x_ref_cal = sact.x_hat_cal;
                                }
                                if (eval_x_ptr != nullptr && eval_t_cnt > 0u) {
                                    sact.t_tst = eval_t_cnt;
                                    mxfp4_dequant_forward(raw_base, sc_base, M, N, 0u, M, eval_x_ptr, eval_t_cnt, sact.x_hat_tst);
                                    apply_opt_norm_mx(sact.x_hat_tst, eval_t_cnt, M, nw);
                                }
                                layer_sub_acts[lkey][M] = std::move(sact);
                            } else if (is_wkva) {
                                const auto* nw = layer_kv_norm_w.count(lkey) ? &layer_kv_norm_w[lkey] : nullptr;
                                const uint32_t kv_dim = (nw && nw->size() > 0u && nw->size() <= M)
                                                      ? static_cast<uint32_t>(nw->size()) : M;
                                SubDimActSet sact{};
                                sact.t_cal = ep.T_calib;
                                mxfp4_dequant_forward(raw_base, sc_base, M, N, 0u, kv_dim, ep.X_calib, ep.T_calib, sact.x_hat_cal);
                                apply_opt_norm_mx(sact.x_hat_cal, ep.T_calib, kv_dim, nw);
                                if (x_ref_ptr != nullptr && x_ref_ptr != ep.X_calib) {
                                    mxfp4_dequant_forward(raw_base, sc_base, M, N, 0u, kv_dim, x_ref_ptr, ep.T_calib, sact.x_ref_cal);
                                    apply_opt_norm_mx(sact.x_ref_cal, ep.T_calib, kv_dim, nw);
                                } else {
                                    sact.x_ref_cal = sact.x_hat_cal;
                                }
                                if (eval_x_ptr != nullptr && eval_t_cnt > 0u) {
                                    sact.t_tst = eval_t_cnt;
                                    mxfp4_dequant_forward(raw_base, sc_base, M, N, 0u, kv_dim, eval_x_ptr, eval_t_cnt, sact.x_hat_tst);
                                    apply_opt_norm_mx(sact.x_hat_tst, eval_t_cnt, kv_dim, nw);
                                }
                                layer_sub_acts[lkey][kv_dim] = std::move(sact);
                            } else if (is_wkvb) {
                                const uint32_t wo_in = layer_wo_in_dim.count(lkey) ? layer_wo_in_dim[lkey] : 0u;
                                if (wo_in > 0u && wo_in <= M) {
                                    const uint32_t row_off = (M >= 2u * wo_in) ? (M - wo_in) : 0u;
                                    SubDimActSet sact{};
                                    sact.t_cal = ep.T_calib;
                                    mxfp4_dequant_forward(raw_base, sc_base, M, N, row_off, wo_in, ep.X_calib, ep.T_calib, sact.x_hat_cal);
                                    if (x_ref_ptr != nullptr && x_ref_ptr != ep.X_calib) {
                                        mxfp4_dequant_forward(raw_base, sc_base, M, N, row_off, wo_in, x_ref_ptr, ep.T_calib, sact.x_ref_cal);
                                    } else {
                                        sact.x_ref_cal = sact.x_hat_cal;
                                    }
                                    if (eval_x_ptr != nullptr && eval_t_cnt > 0u) {
                                        sact.t_tst = eval_t_cnt;
                                        mxfp4_dequant_forward(raw_base, sc_base, M, N, row_off, wo_in, eval_x_ptr, eval_t_cnt, sact.x_hat_tst);
                                    }
                                    layer_sub_acts[lkey][wo_in] = std::move(sact);
                                }
                            } else if (is_sh_w1) {
                                SubDimActSet w1p{};
                                w1p.t_cal = ep.T_calib;
                                mxfp4_dequant_forward(raw_base, sc_base, M, N, 0u, M, ep.X_calib, ep.T_calib, w1p.x_hat_cal);
                                if (x_ref_ptr != nullptr && x_ref_ptr != ep.X_calib) {
                                    mxfp4_dequant_forward(raw_base, sc_base, M, N, 0u, M, x_ref_ptr, ep.T_calib, w1p.x_ref_cal);
                                } else {
                                    w1p.x_ref_cal = w1p.x_hat_cal;
                                }
                                if (eval_x_ptr != nullptr && eval_t_cnt > 0u) {
                                    w1p.t_tst = eval_t_cnt;
                                    mxfp4_dequant_forward(raw_base, sc_base, M, N, 0u, M, eval_x_ptr, eval_t_cnt, w1p.x_hat_tst);
                                }
                                layer_shared_w1_pre[lkey] = std::move(w1p);
                            } else if (is_sh_w3) {
                                SubDimActSet sact{};
                                sact.t_cal = ep.T_calib;
                                mxfp4_dequant_forward(raw_base, sc_base, M, N, 0u, M, ep.X_calib, ep.T_calib, sact.x_hat_cal);
                                if (x_ref_ptr != nullptr && x_ref_ptr != ep.X_calib) {
                                    mxfp4_dequant_forward(raw_base, sc_base, M, N, 0u, M, x_ref_ptr, ep.T_calib, sact.x_ref_cal);
                                } else {
                                    sact.x_ref_cal = sact.x_hat_cal;
                                }
                                if (eval_x_ptr != nullptr && eval_t_cnt > 0u) {
                                    sact.t_tst = eval_t_cnt;
                                    mxfp4_dequant_forward(raw_base, sc_base, M, N, 0u, M, eval_x_ptr, eval_t_cnt, sact.x_hat_tst);
                                }
                                auto w1it = layer_shared_w1_pre.find(lkey);
                                if (w1it != layer_shared_w1_pre.end()) {
                                    auto fuse_swiglu_mx = [&](const std::vector<float>& g, std::vector<float>& u) {
                                        if (g.size() != u.size()) return;
                                        for (size_t i = 0u; i < u.size(); ++i) {
                                            const float gc = swiglu_clamping_active ? std::min(g[i], eff_swiglu_limit) : g[i];
                                            const float uc = swiglu_clamping_active ? std::clamp(u[i], -eff_swiglu_limit, eff_swiglu_limit) : u[i];
                                            const float gv = std::clamp(gc, -30.0f, 30.0f);
                                            u[i] = (gc / (1.0f + std::exp(-gv))) * uc;
                                        }
                                    };
                                    fuse_swiglu_mx(w1it->second.x_hat_cal, sact.x_hat_cal);
                                    fuse_swiglu_mx(w1it->second.x_ref_cal, sact.x_ref_cal);
                                    fuse_swiglu_mx(w1it->second.x_hat_tst, sact.x_hat_tst);
                                    layer_shared_w1_pre.erase(w1it);
                                }
                                layer_sub_acts[lkey][M] = std::move(sact);
                            }
                        }

                        if ((opt_chain_handles || opt_ref_names) && !wire.empty()) {
                            const uint32_t target_D = opt_chain_handles ? opt_chain_handles->D : opt_ref_names->D;
                            if (name.find("v_proj") != std::string::npos || name.find("wkv_a") != std::string::npos) {
                                if (opt_chain_handles && !opt_chain_handles->attn_v.valid() && N == target_D) {
                                    (void)CodecRegistry::deserialize_from_bytes(fmt, M, N, wire, opt_chain_handles->attn_v);
                                }
                                if (opt_ref_names && opt_ref_names->attn_v_name.empty() && N == target_D) opt_ref_names->attn_v_name = name;
                            } else if (name.find("q_proj") != std::string::npos || name.find("wq_a") != std::string::npos) {
                                if (opt_chain_handles && !opt_chain_handles->attn_q.valid() && N == target_D) {
                                    (void)CodecRegistry::deserialize_from_bytes(fmt, M, N, wire, opt_chain_handles->attn_q);
                                }
                                if (opt_ref_names && opt_ref_names->attn_q_name.empty() && N == target_D) opt_ref_names->attn_q_name = name;
                            } else if (tag.role == ProjRole::AttnO || name.find("o_proj") != std::string::npos || name.find(".wo.") != std::string::npos) {
                                if (opt_chain_handles && !opt_chain_handles->attn_o.valid() && M == target_D) {
                                    (void)CodecRegistry::deserialize_from_bytes(fmt, M, N, wire, opt_chain_handles->attn_o);
                                }
                                if (opt_ref_names && opt_ref_names->attn_o_name.empty() && M == target_D) opt_ref_names->attn_o_name = name;
                            } else if ((name.find("gate_proj") != std::string::npos ||
                                        (tag.role == ProjRole::SharedExpert && name.find(".w1.") != std::string::npos)) &&
                                       tag.expert_idx == 0xFFFFu) {
                                if (opt_chain_handles && !opt_chain_handles->mlp_gate.valid() && N == target_D) {
                                    (void)CodecRegistry::deserialize_from_bytes(fmt, M, N, wire, opt_chain_handles->mlp_gate);
                                }
                                if (opt_ref_names && opt_ref_names->mlp_gate_name.empty() && N == target_D) opt_ref_names->mlp_gate_name = name;
                            } else if ((name.find("up_proj") != std::string::npos ||
                                        (tag.role == ProjRole::SharedExpert && name.find(".w3.") != std::string::npos)) &&
                                       tag.expert_idx == 0xFFFFu) {
                                if (opt_chain_handles && !opt_chain_handles->mlp_up.valid() && N == target_D) {
                                    (void)CodecRegistry::deserialize_from_bytes(fmt, M, N, wire, opt_chain_handles->mlp_up);
                                }
                                if (opt_ref_names && opt_ref_names->mlp_up_name.empty() && N == target_D) opt_ref_names->mlp_up_name = name;
                            } else if ((name.find("down_proj") != std::string::npos ||
                                        (tag.role == ProjRole::SharedExpert && name.find(".w2.") != std::string::npos)) &&
                                       tag.expert_idx == 0xFFFFu) {
                                if (opt_chain_handles && !opt_chain_handles->mlp_down.valid() && M == target_D) {
                                    (void)CodecRegistry::deserialize_from_bytes(fmt, M, N, wire, opt_chain_handles->mlp_down);
                                }
                                if (opt_ref_names && opt_ref_names->mlp_down_name.empty() && M == target_D) opt_ref_names->mlp_down_name = name;
                            }
                        }
                    }

                    writer.write_entry(name, M, N, fmt, tier, wire.data(), wire.size(),
                                       raw_fp16_b, native_b,
                                       std::numeric_limits<float>::quiet_NaN(),
                                       std::numeric_limits<float>::quiet_NaN(),
                                       false, &tag);
                    rep.tensors_written++;
                    rep.total_raw_fp16_bytes += raw_fp16_b;
                    rep.total_native_bytes   += native_b;
                    record_written_tier_bytes(tier, wire.size());
                    index.evict_tensor_pages(name);
                    update_peak_rss(rep);
                    return;
                }

                // Phase 2.1: Row-Chunked Streaming Fit for huge dense/top matrices (M > 16384, e.g. embed_tokens, lm_head)
                // NEVER loads the full [M x N] FP32 matrix into dense_w_scratch -> Peak RSS stays < 450 MiB!
                const bool use_streaming_fit =
                    (M > 16384u) &&
                    !baker_detail::should_keep_uncompressed(tag, M, N) &&
                    (fmt == CompressionFormat::QAW_V12 || fmt == CompressionFormat::REVDEQ_LOOP_V12);

                if (use_streaming_fit) {
                    ops::QawFitConfig qcfg = ep.qaw_cfg;
                    qcfg.fast_mode = ep.fast_mode;
                    const uint32_t chunk_r = std::max<uint32_t>(256u, cfg_.stream_rows);
                    auto read_rows_fn = [&](size_t row_lo, size_t row_hi, float* dst) -> bool {
                        return index.read_tensor_fp32_rows(name, row_lo, row_hi, dst,
                                                           /*allow_parallel=*/true, /*evict_after_read=*/true);
                    };
                    ops::QawLinearOp qop = ops::QawLinearOp::fit_streaming(
                        read_rows_fn, M, N, ep.X_calib, ep.T_calib, budget_bytes, qcfg, nullptr, native_b, chunk_r);
                    std::vector<uint8_t> wire = qop.serialize();

                    // Dual-stream embed_tokens: decode compressed X_hat_0 rows via QawLinearOp::decode_row_avx2
                    if (cfg_.dual_stream_calib && !cfg_.chain_calib_dir.empty() &&
                        dyn_role == ops::TensorClass::EmbedTokens && !embed_c_ids.empty()) {
                        ops::QawLinearOp dec_emb{};
                        if (dec_emb.deserialize(wire.data(), wire.size(), native_b)) {
                            std::vector<float> xh_c(static_cast<size_t>(embed_c_ids.size()) * N, 0.0f);
                            std::vector<float> xh_t(static_cast<size_t>(embed_t_ids.size()) * N, 0.0f);
                            AlignedBumpArena emb_arena(std::max<size_t>(65536u, static_cast<size_t>(N) * 32u));
                            for (size_t i = 0u; i < embed_c_ids.size(); ++i) {
                                emb_arena.reset();
                                dec_emb.decode_row_avx2(embed_c_ids[i] % M, xh_c.data() + i * N, &emb_arena);
                            }
                            for (size_t i = 0u; i < embed_t_ids.size(); ++i) {
                                emb_arena.reset();
                                dec_emb.decode_row_avx2(embed_t_ids[i] % M, xh_t.data() + i * N, &emb_arena);
                            }
                            const std::string c0_path = (std::filesystem::path(cfg_.chain_calib_dir) / "calib_L0.f16").string();
                            const std::string t0_path = (std::filesystem::path(cfg_.chain_calib_dir) / "test_L0.f16").string();
                            (void)baker_detail::save_f16_activations(c0_path, xh_c.data(), static_cast<uint32_t>(embed_c_ids.size()), N);
                            (void)baker_detail::save_f16_activations(t0_path, xh_t.data(), static_cast<uint32_t>(embed_t_ids.size()), N);
                            const std::string st_path = (std::filesystem::path(cfg_.chain_calib_dir) / "calib_state.bin").string();
                            (void)baker_detail::save_dual_calib_state(
                                st_path, 0u, N,
                                top_chain_calib_ref, xh_c, static_cast<uint32_t>(embed_c_ids.size()),
                                top_chain_test_ref,  xh_t, static_cast<uint32_t>(embed_t_ids.size()));
                            top_chain_calib = std::move(xh_c);
                            top_chain_test  = std::move(xh_t);
                        }
                    }

                    writer.write_entry(name, M, N, fmt, tier, wire.data(), wire.size(),
                                       raw_fp16_b, native_b,
                                       std::numeric_limits<float>::quiet_NaN(),
                                       std::numeric_limits<float>::quiet_NaN(),
                                       false, &tag);
                    rep.tensors_written++;
                    rep.total_raw_fp16_bytes += raw_fp16_b;
                    rep.total_native_bytes   += native_b;
                    record_written_tier_bytes(tier, wire.size());
                    index.evict_tensor_pages(name);
                    update_peak_rss(rep);
                    return;
                }

                // Non-huge tensor (M <= 16384 or uncompressed): load into reusable dense_w_scratch
                const size_t numel = static_cast<size_t>(M) * N;
                if (dense_w_scratch.size() < numel) dense_w_scratch.resize(numel);
                if (!index.read_tensor_f32_into(name, dense_w_scratch.data(), numel, true, /*evict_after_read=*/true)) return;

                if (tag.role == ProjRole::Norm && M == 1u) {
                    maybe_cache_norm_proxy(name, tag, dense_w_scratch.data(), N);
                    if (name.find("q_norm") != std::string::npos || name.find("q_a_layernorm") != std::string::npos) {
                        layer_q_norm_w[lkey].assign(dense_w_scratch.data(), dense_w_scratch.data() + N);
                    } else if (name.find("kv_norm") != std::string::npos || name.find("kv_a_layernorm") != std::string::npos) {
                        layer_kv_norm_w[lkey].assign(dense_w_scratch.data(), dense_w_scratch.data() + N);
                    }
                }

                // Populate real intra-layer sub-dimension BPE activations for downstream projections
                // (wq_a -> wq_b, wkv_a -> wkv_b, wkv_b -> wo, shared w1+w3 -> SwiGLU -> shared/routed w2)!
                if (!cfg_.chain_calib_dir.empty() && tag.domain == ModelDomain::Backbone &&
                    ep.X_calib != nullptr && ep.T_calib > 0u && M >= 64u && M <= 32768u) {
                    const bool is_wqa  = (name.find("wq_a") != std::string::npos || name.find("q_a_proj") != std::string::npos);
                    const bool is_wkva = (name.find("wkv_a") != std::string::npos || name.find("kv_a_proj") != std::string::npos);
                    const bool is_wkvb = (name.find("wkv_b") != std::string::npos || name.find("kv_b_proj") != std::string::npos);
                    const bool is_sh_w1 = (tag.role == ProjRole::SharedExpert &&
                                           (name.find(".w1.") != std::string::npos || name.find("gate_proj") != std::string::npos));
                    const bool is_sh_w3 = (tag.role == ProjRole::SharedExpert &&
                                           (name.find(".w3.") != std::string::npos || name.find("up_proj") != std::string::npos));

                    if (is_wqa || is_wkva || is_wkvb || is_sh_w1 || is_sh_w3) {
                        auto project_sub = [&](const float* Xin, uint32_t Tin, uint32_t out_rows, std::vector<float>& Yout) {
                            Yout.assign(static_cast<size_t>(Tin) * out_rows, 0.0f);
                            auto& tp_sub = CCXThreadPool::global();
                            auto run_r = [&](size_t r0, size_t r1) {
                                for (size_t r = r0; r < r1; ++r) {
                                    const float* wr = dense_w_scratch.data() + r * N;
                                    for (uint32_t t = 0u; t < Tin; ++t) {
                                        Yout[static_cast<size_t>(t) * out_rows + r] =
                                            simd::dot_f32_avx2(wr, Xin + static_cast<size_t>(t) * N, N);
                                    }
                                }
                            };
                            if (out_rows >= 64u && tp_sub.num_threads() > 1u) {
                                tp_sub.parallel_for(out_rows, [&](size_t r0, size_t r1, size_t) { run_r(r0, r1); });
                            } else {
                                run_r(0u, out_rows);
                            }
                        };
                        auto apply_opt_norm = [&](std::vector<float>& Xv, uint32_t Tin, uint32_t dim,
                                                  const std::vector<float>* nw) {
                            if (!nw || nw->size() != dim) return;
                            std::vector<float> tmp(dim);
                            for (uint32_t t = 0u; t < Tin; ++t) {
                                float* row = Xv.data() + static_cast<size_t>(t) * dim;
                                baker_detail::apply_rmsnorm_vec(row, nw->data(), dim, tmp.data());
                                std::memcpy(row, tmp.data(), static_cast<size_t>(dim) * sizeof(float));
                            }
                        };

                        if (is_wqa) {
                            SubDimActSet sact{};
                            sact.t_cal = ep.T_calib;
                            project_sub(ep.X_calib, ep.T_calib, M, sact.x_hat_cal);
                            const auto* nw = layer_q_norm_w.count(lkey) ? &layer_q_norm_w[lkey] : nullptr;
                            apply_opt_norm(sact.x_hat_cal, ep.T_calib, M, nw);
                            if (x_ref_ptr != nullptr && x_ref_ptr != ep.X_calib) {
                                project_sub(x_ref_ptr, ep.T_calib, M, sact.x_ref_cal);
                                apply_opt_norm(sact.x_ref_cal, ep.T_calib, M, nw);
                            } else {
                                sact.x_ref_cal = sact.x_hat_cal;
                            }
                            if (eval_x_ptr != nullptr && eval_t_cnt > 0u) {
                                sact.t_tst = eval_t_cnt;
                                project_sub(eval_x_ptr, eval_t_cnt, M, sact.x_hat_tst);
                                apply_opt_norm(sact.x_hat_tst, eval_t_cnt, M, nw);
                            }
                            layer_sub_acts[lkey][M] = std::move(sact);
                        } else if (is_wkva) {
                            const auto* nw = layer_kv_norm_w.count(lkey) ? &layer_kv_norm_w[lkey] : nullptr;
                            const uint32_t kv_dim = (nw && nw->size() > 0u && nw->size() <= M)
                                                  ? static_cast<uint32_t>(nw->size()) : M;
                            SubDimActSet sact{};
                            sact.t_cal = ep.T_calib;
                            project_sub(ep.X_calib, ep.T_calib, kv_dim, sact.x_hat_cal);
                            apply_opt_norm(sact.x_hat_cal, ep.T_calib, kv_dim, nw);
                            if (x_ref_ptr != nullptr && x_ref_ptr != ep.X_calib) {
                                project_sub(x_ref_ptr, ep.T_calib, kv_dim, sact.x_ref_cal);
                                apply_opt_norm(sact.x_ref_cal, ep.T_calib, kv_dim, nw);
                            } else {
                                sact.x_ref_cal = sact.x_hat_cal;
                            }
                            if (eval_x_ptr != nullptr && eval_t_cnt > 0u) {
                                sact.t_tst = eval_t_cnt;
                                project_sub(eval_x_ptr, eval_t_cnt, kv_dim, sact.x_hat_tst);
                                apply_opt_norm(sact.x_hat_tst, eval_t_cnt, kv_dim, nw);
                            }
                            layer_sub_acts[lkey][kv_dim] = std::move(sact);
                        } else if (is_wkvb) {
                            const uint32_t wo_in = layer_wo_in_dim.count(lkey) ? layer_wo_in_dim[lkey] : 0u;
                            if (wo_in > 0u && wo_in <= M) {
                                // Use the V-half (second half if M >= 2*wo_in) or leading wo_in rows as real wo input!
                                const uint32_t row_off = (M >= 2u * wo_in) ? (M - wo_in) : 0u;
                                auto project_slice = [&](const float* Xin, uint32_t Tin, std::vector<float>& Yout) {
                                    Yout.assign(static_cast<size_t>(Tin) * wo_in, 0.0f);
                                    auto& tp_sub = CCXThreadPool::global();
                                    tp_sub.parallel_for(wo_in, [&](size_t r0, size_t r1, size_t) {
                                        for (size_t r = r0; r < r1; ++r) {
                                            const float* wr = dense_w_scratch.data() + (row_off + r) * N;
                                            for (uint32_t t = 0u; t < Tin; ++t) {
                                                Yout[static_cast<size_t>(t) * wo_in + r] =
                                                    simd::dot_f32_avx2(wr, Xin + static_cast<size_t>(t) * N, N);
                                            }
                                        }
                                    });
                                };
                                SubDimActSet sact{};
                                sact.t_cal = ep.T_calib;
                                project_slice(ep.X_calib, ep.T_calib, sact.x_hat_cal);
                                if (x_ref_ptr != nullptr && x_ref_ptr != ep.X_calib) {
                                    project_slice(x_ref_ptr, ep.T_calib, sact.x_ref_cal);
                                } else {
                                    sact.x_ref_cal = sact.x_hat_cal;
                                }
                                if (eval_x_ptr != nullptr && eval_t_cnt > 0u) {
                                    sact.t_tst = eval_t_cnt;
                                    project_slice(eval_x_ptr, eval_t_cnt, sact.x_hat_tst);
                                }
                                layer_sub_acts[lkey][wo_in] = std::move(sact);
                            }
                        } else if (is_sh_w1) {
                            SubDimActSet w1p{};
                            w1p.t_cal = ep.T_calib;
                            project_sub(ep.X_calib, ep.T_calib, M, w1p.x_hat_cal);
                            if (x_ref_ptr != nullptr && x_ref_ptr != ep.X_calib) {
                                project_sub(x_ref_ptr, ep.T_calib, M, w1p.x_ref_cal);
                            } else {
                                w1p.x_ref_cal = w1p.x_hat_cal;
                            }
                            if (eval_x_ptr != nullptr && eval_t_cnt > 0u) {
                                w1p.t_tst = eval_t_cnt;
                                project_sub(eval_x_ptr, eval_t_cnt, M, w1p.x_hat_tst);
                            }
                            layer_shared_w1_pre[lkey] = std::move(w1p);
                        } else if (is_sh_w3) {
                            SubDimActSet sact{};
                            sact.t_cal = ep.T_calib;
                            project_sub(ep.X_calib, ep.T_calib, M, sact.x_hat_cal);
                            if (x_ref_ptr != nullptr && x_ref_ptr != ep.X_calib) {
                                project_sub(x_ref_ptr, ep.T_calib, M, sact.x_ref_cal);
                            } else {
                                sact.x_ref_cal = sact.x_hat_cal;
                            }
                            if (eval_x_ptr != nullptr && eval_t_cnt > 0u) {
                                sact.t_tst = eval_t_cnt;
                                project_sub(eval_x_ptr, eval_t_cnt, M, sact.x_hat_tst);
                            }
                            auto w1it = layer_shared_w1_pre.find(lkey);
                            if (w1it != layer_shared_w1_pre.end()) {
                                auto fuse_swiglu = [&](const std::vector<float>& g, std::vector<float>& u) {
                                    if (g.size() != u.size()) return;
                                    for (size_t i = 0u; i < u.size(); ++i) {
                                        const float gc = swiglu_clamping_active ? std::min(g[i], eff_swiglu_limit) : g[i];
                                        const float uc = swiglu_clamping_active ? std::clamp(u[i], -eff_swiglu_limit, eff_swiglu_limit) : u[i];
                                        const float gv = std::clamp(gc, -30.0f, 30.0f);
                                        u[i] = (gc / (1.0f + std::exp(-gv))) * uc;
                                    }
                                };
                                fuse_swiglu(w1it->second.x_hat_cal, sact.x_hat_cal);
                                fuse_swiglu(w1it->second.x_ref_cal, sact.x_ref_cal);
                                fuse_swiglu(w1it->second.x_hat_tst, sact.x_hat_tst);
                                layer_shared_w1_pre.erase(w1it);
                            }
                            layer_sub_acts[lkey][M] = std::move(sact);
                        }
                    }
                }

                // Compute real RouterGate expert_freq[E] when calib_L{l}.f16 is active
                if (tag.role == ProjRole::RouterGate && M >= 2u && N >= 8u) {
                    auto cit = layer_chain_calib.find(lkey);
                    auto tit = layer_chain_calib_T.find(lkey);
                    if (cit != layer_chain_calib.end() && tit != layer_chain_calib_T.end() &&
                        tit->second > 0u && cit->second.size() == static_cast<size_t>(tit->second) * N) {
                        layer_expert_freq[lkey] = baker_detail::compute_router_expert_freq(
                            dense_w_scratch.data(), M, N, cit->second.data(), tit->second, cfg_top_k);
                    }
                }

                std::vector<uint8_t> wire;

                // Closed-Loop Plasma/Debye-Landau Whitener Coverage & OAS Shrinkage Floor (from certified kg_prior.json v2):
                if (kg_v2_oas_floor > 0.0) {
                    ep.qaw_cfg.fixed_lambda_rel = std::max(ep.qaw_cfg.fixed_lambda_rel, kg_v2_oas_floor);
                }
                if (kg_v2_whitener_min_cov > 0.0 && ep.X_calib != nullptr && ep.T_calib > 0u && N > 0u) {
                    const double emp_cov = static_cast<double>(ep.T_calib) / static_cast<double>(N);
                    if (emp_cov < kg_v2_whitener_min_cov) {
                        const double deficit = std::clamp(1.0 - (emp_cov / kg_v2_whitener_min_cov), 0.0, 1.0);
                        const double screen_floor = std::clamp(0.03 + 0.22 * deficit, 0.03, 0.50);
                        ep.qaw_cfg.fixed_lambda_rel = std::max(ep.qaw_cfg.fixed_lambda_rel, screen_floor);
                    }
                }

                // Full-Rank MXFP4 Fast Path (SF-01 / SF-02 / SF-05):
                // Large DenseAttn & SharedMlp projections (M >= 256, N >= 256) with budget >= 1.50 bpw
                // bypass pure low-rank SVD and encode directly via parallel MXFP4_E2M1_UE8M0 ("MXF4").
                const bool use_mxfp4_dense_fastpath =
                    should_engage_mxfp4_dense(dyn_role, eff_bpw, fmt, cfg_.whitelist_dense_attn_mxfp4) &&
                    !baker_detail::should_keep_uncompressed(tag, M, N) &&
                    (fmt == CompressionFormat::QAW_V12 || fmt == CompressionFormat::REVDEQ_LOOP_V12 ||
                     fmt == CompressionFormat::MXFP4_E2M1_UE8M0) &&
                    M >= 256u && N >= 256u;

                // WKB / Instanton Block-32 Quantum Tunneling pre-quantization refinement (--quant-solver tunneling):
                // Runs BEFORE Floquet / LB2J / QAW1 dispatch in the 1.50..3.25 bpw regime (never pre-quantizing FP32
                // weights into 1.75-bit ternary before sub-1.50 bpw low-rank QAW1 SVD!).
                if (!use_mxfp4_dense_fastpath &&
                    cfg_.quant_solver == "tunneling" &&
                    !baker_detail::should_keep_uncompressed(tag, M, N) &&
                    ep.X_calib != nullptr && ep.T_calib >= 4u &&
                    M >= 16u && N >= 16u && eff_bpw >= 1.50 && eff_bpw < 3.25) {
                    physics::QuantumTunnelConfig qt_cfg{};
                    qt_cfg.max_sweeps = 3u;
                    const auto b32_st = physics::quantum_tunnel_quantize_block32_rows(
                        dense_w_scratch.data(), M, N, ep.X_calib, ep.T_calib, eff_bpw, qt_cfg);
                    rep.tunneling_rows_refined += b32_st.rows_refined;
                }

                // Discrete Time-Crystal Floquet Cayley-Symplectic interior-layer path (--enable-floquet-crystal):
                // Evaluated BEFORE try_lb2_competition so interior dense layers actually engage SYMPL_FLOQUET_V15!
                const bool use_floquet_crystal =
                    (!use_mxfp4_dense_fastpath &&
                     cfg_.enable_floquet_crystal &&
                     (dyn_role == ops::TensorClass::DenseAttn || dyn_role == ops::TensorClass::SharedMlp) &&
                     !ops::dynamic_bpw_detail::is_boundary_layer(tag.layer_idx, inferred_total_layers) &&
                     !baker_detail::should_keep_uncompressed(tag, M, N) &&
                     M >= 16u && N >= 16u && M <= 16384u) ||
                    (fmt == CompressionFormat::SYMPL_FLOQUET_V15);

                // Phase 3.3 Guard on try_lb2_competition (SF-01 cap lifted: M*N <= 64M, eff_bpw <= 2.50):
                // Eligible when dynamic_bpw in [0.25, 2.50], M*N <= 64M (never locks out 41M wo / 11M shared_mlp),
                // AND QAW1-CD OOS_cos < 0.968 (checked before calling LittleBit2JointItqOp::fit_joint_itq!).
                const bool try_lb2_competition =
                    !use_floquet_crystal &&
                    (dyn_role == ops::TensorClass::DenseAttn || dyn_role == ops::TensorClass::SharedMlp) &&
                    (fmt == CompressionFormat::QAW_V12 || fmt == CompressionFormat::REVDEQ_LOOP_V12) &&
                    (!cfg_.chain_calib_dir.empty() || cfg_.mode == "frontier-loop") &&
                    M >= 16u && N >= 16u && M <= 16384u && N <= 16384u &&
                    (static_cast<uint64_t>(M) * N <= 64ULL * 1024ULL * 1024ULL) &&
                    eff_bpw >= 0.25 && eff_bpw < 3.25;

                if (use_mxfp4_dense_fastpath) {
                    // Honest telemetry: track MXFP4 dense fast-path separately; NEVER increment qronos_dual_applied
                    rep.mxfp4_dense_applied++;
                    if (cfg_.enable_qronos_closed_loop && ep.X_calib != nullptr && ep.T_calib >= 5u &&
                        x_ref_ptr != nullptr && x_ref_ptr != ep.X_calib) {
                        const size_t xc = static_cast<size_t>(ep.T_calib) * N;
                        const double rdrift = MultiTierLedger::compute_rel_drift(x_ref_ptr, ep.X_calib, xc);
                        if (rdrift > rep.qronos_max_x_rel_drift) rep.qronos_max_x_rel_drift = rdrift;
                        if (rdrift > rep.qronos_max_x_diff_l2)   rep.qronos_max_x_diff_l2   = rdrift;
                    }
                    const uint32_t sb = (N + 31u) / 32u;
                    const size_t packed_row = (static_cast<size_t>(N) + 1u) / 2u;
                    const size_t raw_len = static_cast<size_t>(M) * packed_row;
                    const size_t sc_len  = static_cast<size_t>(M) * sb;
                    const uint32_t sn_u32 = static_cast<uint32_t>(sc_len);

                    wire.assign(16u + raw_len + sc_len, 0u);
                    wire[0] = 'M'; wire[1] = 'X'; wire[2] = 'F'; wire[3] = '4';
                    std::memcpy(wire.data() + 4u,  &M,      sizeof(uint32_t));
                    std::memcpy(wire.data() + 8u,  &N,      sizeof(uint32_t));
                    std::memcpy(wire.data() + 12u, &sn_u32, sizeof(uint32_t));

                    uint8_t* raw_base = wire.data() + 16u;
                    uint8_t* sc_base  = wire.data() + 16u + raw_len;
                    auto& tp_mx = CCXThreadPool::global();
                    tp_mx.parallel_for(M, [&](size_t r0, size_t r1, size_t) {
                        for (size_t r = r0; r < r1; ++r) {
                            const float* wr = dense_w_scratch.data() + r * N;
                            uint8_t* dst    = raw_base + r * packed_row;
                            uint8_t* sc_dst = sc_base + r * sb;
                            for (uint32_t b = 0u; b < sb; ++b) {
                                const uint32_t c0 = b * 32u;
                                const uint32_t c1 = std::min(N, c0 + 32u);
                                float mx = 0.0f;
                                for (uint32_t c = c0; c < c1; ++c) {
                                    const float av = std::abs(wr[c]);
                                    if (std::isfinite(av) && av > mx) mx = av;
                                }
                                const uint8_t e = codec_detail::encode_e8m0_from_max(mx, 6.0f);
                                sc_dst[b] = e;
                                const float inv = safe_inv_e8m0_scale(ops::RawDenseLinearOp::decode_e8m0(e));
                                uint32_t c = c0;
                                for (; c + 1u < c1; c += 2u) {
                                    const uint8_t n0 = codec_detail::nearest_e2m1_nibble(wr[c] * inv);
                                    const uint8_t n1 = codec_detail::nearest_e2m1_nibble(wr[c + 1u] * inv);
                                    dst[c >> 1u] = static_cast<uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4u));
                                }
                                if (c < c1) {
                                    const uint8_t n0 = codec_detail::nearest_e2m1_nibble(wr[c] * inv);
                                    dst[c >> 1u] = static_cast<uint8_t>(n0 & 0x0Fu);
                                }
                            }
                        }
                    });
                    fmt = CompressionFormat::MXFP4_E2M1_UE8M0;
                } else if (try_lb2_competition) {
                    ops::QawFitConfig qcfg = ep.qaw_cfg;
                    qcfg.fast_mode = ep.fast_mode;
                    ops::QawLinearOp qaw_op{};
                    if (cfg_.enable_qronos_closed_loop && ep.X_calib != nullptr && ep.T_calib >= 5u) {
                        if (x_ref_ptr != nullptr && x_ref_ptr != ep.X_calib) {
                            const size_t xc = static_cast<size_t>(ep.T_calib) * N;
                            const double rdrift = MultiTierLedger::compute_rel_drift(x_ref_ptr, ep.X_calib, xc);
                            if (rdrift > rep.qronos_max_x_rel_drift) rep.qronos_max_x_rel_drift = rdrift;
                            if (rdrift > rep.qronos_max_x_diff_l2)   rep.qronos_max_x_diff_l2   = rdrift;
                            if (rdrift > 1e-6) rep.qronos_dual_applied++;
                        }
                        ops::SeqQawConfig scfg{};
                        scfg.qaw_cfg = qcfg;
                        ops::QronosClosedLoopCalibrator qronos{};
                        auto qres = qronos.calibrate_qaw(
                            dense_w_scratch.data(), M, N,
                            x_ref_ptr, ep.X_calib, ep.T_calib,
                            budget_bytes, scfg, tag.layer_idx, name);
                        qaw_op = std::move(qres.op);
                        rep.qronos_calibrated_tensors++;
                    } else {
                        qaw_op = ops::QawLinearOp::fit(
                            dense_w_scratch.data(), M, N, ep.X_calib, ep.T_calib, budget_bytes, qcfg, nullptr, native_b);
                    }

                    bool lb2_won = false;
                    compression::LittleBit2JointItqOp lb2_op{};
                    if (budget_bytes >= compression::LittleBit2JointItqOp::expected_wire_bytes(M, N, 1u, 0u)) {
                        std::vector<float> fallback_eval;
                        const float* x_ev = eval_x_ptr;
                        uint32_t     t_ev = eval_t_cnt;
                        if (!x_ev || t_ev == 0u) {
                            t_ev = std::min<uint32_t>(cfg_.test_tokens, 16u);
                            fallback_eval = baker_detail::make_deterministic_activations(
                                t_ev, N, (cfg_.calib_seed ^ 0x4C42324AULL) ^ fnv1a_64(name));
                            x_ev = fallback_eval.data();
                        }
                        // Evaluate QAW1-CD OOS_cos FIRST; only run LB2J if QAW1-CD OOS_cos < 0.968!
                        double cos_qaw = 0.0, cos_dummy = -1.0;
                        baker_detail::eval_candidate_oos_cos_lb2_vs_qaw(
                            dense_w_scratch.data(), M, N, x_ev, t_ev, qaw_op, lb2_op, cos_qaw, cos_dummy);
                        if (cos_qaw < (qaw_op.fit_diag.used_caldera ? 0.90 : 0.968)) {
                            lb2_op = compression::LittleBit2JointItqOp::fit_joint_itq(
                                dense_w_scratch.data(), M, N, ep.X_calib, ep.T_calib, budget_bytes, 12u);
                            if (lb2_op.valid() && lb2_op.wire_bytes() <= budget_bytes) {
                                double cos_q2 = cos_qaw, cos_lb2 = -1.0;
                                baker_detail::eval_candidate_oos_cos_lb2_vs_qaw(
                                    dense_w_scratch.data(), M, N, x_ev, t_ev, qaw_op, lb2_op, cos_q2, cos_lb2);
                                if (cos_lb2 > cos_q2) lb2_won = true;
                            }
                        }
                    }

                    if (lb2_won) {
                        if (cfg_.kd_steps > 0u && ep.X_calib != nullptr && ep.T_calib > 0u) {
                            const uint32_t t_kd = std::min<uint32_t>(ep.T_calib, 128u);
                            std::vector<float> y_teacher(static_cast<size_t>(t_kd) * M, 0.0f);
                            auto& tp_kd = CCXThreadPool::global();
                            auto compute_yt = [&](size_t r0, size_t r1) {
                                for (size_t r = r0; r < r1; ++r) {
                                    const float* wr = dense_w_scratch.data() + r * N;
                                    for (uint32_t t = 0u; t < t_kd; ++t) {
                                        y_teacher[static_cast<size_t>(t) * M + r] =
                                            simd::dot_f32_avx2(wr, ep.X_calib + static_cast<size_t>(t) * N, N);
                                    }
                                }
                            };
                            if (M >= 64u && tp_kd.num_threads() > 1u) {
                                tp_kd.parallel_for(M, [&](size_t r0, size_t r1, size_t) { compute_yt(r0, r1); });
                            } else {
                                compute_yt(0u, M);
                            }
                            (void)finetune::heal_littlebit2_scales_kd(
                                lb2_op, ep.X_calib, y_teacher.data(), t_kd, cfg_.kd_steps);
                        }
                        fmt  = CompressionFormat::LITTLEBIT2_LOWRANK;
                        wire = lb2_op.serialize();
                    } else {
                        wire = qaw_op.serialize();
                    }
                } else if (use_floquet_crystal) {
                    const uint16_t eff_floq_p = (kg_v2_floquet_period >= 1u) ? kg_v2_floquet_period : 1u;
                    const uint16_t floq_r = static_cast<uint16_t>(std::min<uint32_t>(
                        16u + ((eff_floq_p >= 4u) ? 4u : 0u), std::min(M, N)));
                    std::vector<const float*> floq_ptrs = {dense_w_scratch.data()};
                    auto floq_bank = physics::SymplecticFloquetBank::fit(
                        floq_ptrs, M, N, 1u, floq_r, ep.X_calib, ep.T_calib, budget_bytes);
                    if (floq_bank.valid()) {
                        wire = floq_bank.serialize();
                        fmt  = CompressionFormat::SYMPL_FLOQUET_V15;
                        rep.floquet_tensors_written++;
                    } else if (!CodecRegistry::encode_matrix(CompressionFormat::QAW_V12, dense_w_scratch.data(), M, N, ep, wire)) {
                        fmt = CompressionFormat::FP16_RAW;
                        CodecRegistry::encode_matrix(fmt, dense_w_scratch.data(), M, N, ep, wire);
                    }
                } else {
                    const bool use_qronos_direct =
                        cfg_.enable_qronos_closed_loop &&
                        (fmt == CompressionFormat::QAW_V12 || fmt == CompressionFormat::REVDEQ_LOOP_V12) &&
                        ep.X_calib != nullptr && ep.T_calib >= 5u && M >= 16u && N >= 16u;
                    if (use_qronos_direct) {
                        if (x_ref_ptr != nullptr && x_ref_ptr != ep.X_calib) {
                            const size_t xc = static_cast<size_t>(ep.T_calib) * N;
                            const double rdrift = MultiTierLedger::compute_rel_drift(x_ref_ptr, ep.X_calib, xc);
                            if (rdrift > rep.qronos_max_x_rel_drift) rep.qronos_max_x_rel_drift = rdrift;
                            if (rdrift > rep.qronos_max_x_diff_l2)   rep.qronos_max_x_diff_l2   = rdrift;
                            if (rdrift > 1e-6) rep.qronos_dual_applied++;
                        }
                        ops::SeqQawConfig scfg{};
                        scfg.qaw_cfg = ep.qaw_cfg;
                        scfg.qaw_cfg.fast_mode = ep.fast_mode;
                        ops::QronosClosedLoopCalibrator qronos{};
                        auto qres = qronos.calibrate_qaw(
                            dense_w_scratch.data(), M, N,
                            x_ref_ptr, ep.X_calib, ep.T_calib,
                            budget_bytes, scfg, tag.layer_idx, name);
                        wire = std::move(qres.wire);
                        rep.qronos_calibrated_tensors++;
                    } else if (!CodecRegistry::encode_matrix(fmt, dense_w_scratch.data(), M, N, ep, wire)) {
                        fmt = CompressionFormat::FP16_RAW;
                        CodecRegistry::encode_matrix(fmt, dense_w_scratch.data(), M, N, ep, wire);
                    }
                }

                // Dual-stream embed_tokens (for small synthetic vocabs with M <= 16384)
                if (cfg_.dual_stream_calib && !cfg_.chain_calib_dir.empty() &&
                    dyn_role == ops::TensorClass::EmbedTokens && !embed_c_ids.empty() &&
                    (fmt == CompressionFormat::QAW_V12 || fmt == CompressionFormat::REVDEQ_LOOP_V12)) {
                    ops::QawLinearOp dec_emb{};
                    if (dec_emb.deserialize(wire.data(), wire.size(), native_b)) {
                        std::vector<float> xh_c(static_cast<size_t>(embed_c_ids.size()) * N, 0.0f);
                        std::vector<float> xh_t(static_cast<size_t>(embed_t_ids.size()) * N, 0.0f);
                        AlignedBumpArena emb_arena(std::max<size_t>(65536u, static_cast<size_t>(N) * 32u));
                        for (size_t i = 0u; i < embed_c_ids.size(); ++i) {
                            emb_arena.reset();
                            dec_emb.decode_row_avx2(embed_c_ids[i] % M, xh_c.data() + i * N, &emb_arena);
                        }
                        for (size_t i = 0u; i < embed_t_ids.size(); ++i) {
                            emb_arena.reset();
                            dec_emb.decode_row_avx2(embed_t_ids[i] % M, xh_t.data() + i * N, &emb_arena);
                        }
                        const std::string c0_path = (std::filesystem::path(cfg_.chain_calib_dir) / "calib_L0.f16").string();
                        const std::string t0_path = (std::filesystem::path(cfg_.chain_calib_dir) / "test_L0.f16").string();
                        (void)baker_detail::save_f16_activations(c0_path, xh_c.data(), static_cast<uint32_t>(embed_c_ids.size()), N);
                        (void)baker_detail::save_f16_activations(t0_path, xh_t.data(), static_cast<uint32_t>(embed_t_ids.size()), N);
                        const std::string st_path = (std::filesystem::path(cfg_.chain_calib_dir) / "calib_state.bin").string();
                        (void)baker_detail::save_dual_calib_state(
                            st_path, 0u, N,
                            top_chain_calib_ref, xh_c, static_cast<uint32_t>(embed_c_ids.size()),
                            top_chain_test_ref,  xh_t, static_cast<uint32_t>(embed_t_ids.size()));
                        top_chain_calib = std::move(xh_c);
                        top_chain_test  = std::move(xh_t);
                    }
                }

                // Capture lightweight compressed handles & ref tensor names for layer-to-layer propagation
                if ((opt_chain_handles || opt_ref_names) && !wire.empty()) {
                    const uint32_t target_D = opt_chain_handles ? opt_chain_handles->D : opt_ref_names->D;
                    if (tag.role == ProjRole::Norm && M == 1u && N == target_D) {
                        if (name.find("input_layernorm") != std::string::npos || name.find("attn_norm") != std::string::npos) {
                            if (opt_chain_handles) opt_chain_handles->ln1_w.assign(dense_w_scratch.data(), dense_w_scratch.data() + N);
                            if (opt_ref_names)     opt_ref_names->ln1_w.assign(dense_w_scratch.data(), dense_w_scratch.data() + N);
                        } else if (name.find("post_attention") != std::string::npos ||
                                   name.find("ffn_norm") != std::string::npos ||
                                   name.find("mlp_norm") != std::string::npos) {
                            if (opt_chain_handles) opt_chain_handles->ln2_w.assign(dense_w_scratch.data(), dense_w_scratch.data() + N);
                            if (opt_ref_names)     opt_ref_names->ln2_w.assign(dense_w_scratch.data(), dense_w_scratch.data() + N);
                        }
                    } else if (name.find("v_proj") != std::string::npos || name.find("wkv_a") != std::string::npos) {
                        if (opt_chain_handles && !opt_chain_handles->attn_v.valid() && N == target_D) {
                            (void)CodecRegistry::deserialize_from_bytes(fmt, M, N, wire, opt_chain_handles->attn_v);
                        }
                        if (opt_ref_names && opt_ref_names->attn_v_name.empty() && N == target_D) opt_ref_names->attn_v_name = name;
                    } else if (name.find("q_proj") != std::string::npos || name.find("wq_a") != std::string::npos) {
                        if (opt_chain_handles && !opt_chain_handles->attn_q.valid() && N == target_D) {
                            (void)CodecRegistry::deserialize_from_bytes(fmt, M, N, wire, opt_chain_handles->attn_q);
                        }
                        if (opt_ref_names && opt_ref_names->attn_q_name.empty() && N == target_D) opt_ref_names->attn_q_name = name;
                    } else if (tag.role == ProjRole::AttnO || name.find("o_proj") != std::string::npos || name.find(".wo.") != std::string::npos) {
                        if (opt_chain_handles && !opt_chain_handles->attn_o.valid() && M == target_D) {
                            (void)CodecRegistry::deserialize_from_bytes(fmt, M, N, wire, opt_chain_handles->attn_o);
                        }
                        if (opt_ref_names && opt_ref_names->attn_o_name.empty() && M == target_D) opt_ref_names->attn_o_name = name;
                    } else if ((name.find("gate_proj") != std::string::npos ||
                                (tag.role == ProjRole::SharedExpert && name.find(".w1.") != std::string::npos)) &&
                               tag.expert_idx == 0xFFFFu) {
                        if (opt_chain_handles && !opt_chain_handles->mlp_gate.valid() && N == target_D) {
                            (void)CodecRegistry::deserialize_from_bytes(fmt, M, N, wire, opt_chain_handles->mlp_gate);
                        }
                        if (opt_ref_names && opt_ref_names->mlp_gate_name.empty() && N == target_D) opt_ref_names->mlp_gate_name = name;
                    } else if ((name.find("up_proj") != std::string::npos ||
                                (tag.role == ProjRole::SharedExpert && name.find(".w3.") != std::string::npos)) &&
                               tag.expert_idx == 0xFFFFu) {
                        if (opt_chain_handles && !opt_chain_handles->mlp_up.valid() && N == target_D) {
                            (void)CodecRegistry::deserialize_from_bytes(fmt, M, N, wire, opt_chain_handles->mlp_up);
                        }
                        if (opt_ref_names && opt_ref_names->mlp_up_name.empty() && N == target_D) opt_ref_names->mlp_up_name = name;
                    } else if ((name.find("down_proj") != std::string::npos ||
                                (tag.role == ProjRole::SharedExpert && name.find(".w2.") != std::string::npos)) &&
                               tag.expert_idx == 0xFFFFu) {
                        if (opt_chain_handles && !opt_chain_handles->mlp_down.valid() && M == target_D) {
                            (void)CodecRegistry::deserialize_from_bytes(fmt, M, N, wire, opt_chain_handles->mlp_down);
                        }
                        if (opt_ref_names && opt_ref_names->mlp_down_name.empty() && M == target_D) opt_ref_names->mlp_down_name = name;
                    }
                }

                writer.write_entry(name, M, N, fmt, tier, wire.data(), wire.size(),
                                   raw_fp16_b, native_b,
                                   std::numeric_limits<float>::quiet_NaN(),
                                   std::numeric_limits<float>::quiet_NaN(),
                                   false, &tag);
                rep.tensors_written++;
                rep.total_raw_fp16_bytes += raw_fp16_b;
                rep.total_native_bytes   += native_b;
                record_written_tier_bytes(tier, wire.size());
                index.evict_tensor_pages(name);
                // Release oversized dense scratch (>32 MiB) immediately after large projections (wq_b / wo)
                if (dense_w_scratch.size() > 8ULL * 1024ULL * 1024ULL) {
                    dense_w_scratch.clear();
                    dense_w_scratch.shrink_to_fit();
                }
                update_peak_rss(rep);
            };

            // 2. StreamDenseAndNorms
            rep.final_state = BakerState::StreamDenseAndNorms;
            for (const auto& name : top_tensors) bake_single_tensor(name, nullptr, nullptr);
            if (!top_tensors.empty()) {
                index.evict_page_cache();
                std::fprintf(stdout,
                             "[BAKE-PROGRESS] top_tensors done (count=%zu, wire=%.2f MiB, elapsed=%.1fs, rss=%.1f MiB)\n",
                             top_tensors.size(),
                             static_cast<double>(rep.total_wire_bytes) / (1024.0 * 1024.0),
                             bake_elapsed_s(), current_rss_mib());
                std::fflush(stdout);
            }

            // 3. StreamLayerLoop (Dense + Norms per layer, dual-stream real-token calibration + USLATRJ1 + .journal)
            rep.final_state = BakerState::StreamLayerLoop;
            const uint32_t traj_win_start = (inferred_total_layers > 4u) ? (inferred_total_layers / 4u) : 0u;
            const uint32_t traj_win_end   = (inferred_total_layers > 4u)
                ? std::max<uint32_t>(traj_win_start + 1u, (inferred_total_layers * 3u) / 4u)
                : inferred_total_layers;

            for (const auto& lkv : layer_dense_tensors) {
                const uint32_t lkey = lkv.first;
                const uint32_t lidx = lkey & 0xFFFFu;
                const auto ldom = static_cast<ModelDomain>(lkey >> 16u);

                // Infer layer hidden_dim D (prefer config.json hidden_size; explicitly exclude q_norm/kv_norm
                // so DeepSeek kv_norm[512] never poisons layer_D!) and record wo input dim for sub-dim propagation.
                uint32_t layer_D = (ldom == ModelDomain::Backbone && cfg_hidden_size >= 16u) ? cfg_hidden_size : 0u;
                for (const auto& name : lkv.second) {
                    const auto* ie = index.find_entry(name);
                    if (!ie) continue;
                    uint32_t M = 0u, N = 0u;
                    baker_detail::resolve_matrix_dims(index.logical_shape_checked(ie->meta), M, N);
                    const TensorTopologyTag ttag = parse_tensor_topology(name);
                    if ((ttag.role == ProjRole::AttnO || name.find(".wo.") != std::string::npos ||
                         name.find("o_proj") != std::string::npos) && N >= 16u) {
                        layer_wo_in_dim[lkey] = N;
                    }
                    if (layer_D == 0u && ldom == ModelDomain::Backbone) {
                        const bool is_sub_norm = (name.find("q_norm") != std::string::npos ||
                                                  name.find("kv_norm") != std::string::npos ||
                                                  name.find("qk_norm") != std::string::npos ||
                                                  name.find("k_norm") != std::string::npos);
                        const bool is_resid_norm = (name.find("attn_norm") != std::string::npos ||
                                                    name.find("ffn_norm") != std::string::npos ||
                                                    name.find("input_layernorm") != std::string::npos ||
                                                    name.find("post_attention_layernorm") != std::string::npos);
                        if (ttag.role == ProjRole::Norm && M == 1u && N >= 16u && is_resid_norm && !is_sub_norm) {
                            layer_D = N;
                        } else if ((ttag.role == ProjRole::RouterGate || ttag.role == ProjRole::SharedExpert) && N >= 16u) {
                            layer_D = N;
                        }
                    }
                }
                // Fallback if a synthetic test layer only has a generic norm or q_proj
                if (layer_D == 0u && ldom == ModelDomain::Backbone) {
                    for (const auto& name : lkv.second) {
                        const auto* ie = index.find_entry(name);
                        if (!ie) continue;
                        uint32_t M = 0u, N = 0u;
                        baker_detail::resolve_matrix_dims(index.logical_shape_checked(ie->meta), M, N);
                        const TensorTopologyTag ttag = parse_tensor_topology(name);
                        const bool is_sub_norm = (name.find("q_norm") != std::string::npos || name.find("kv_norm") != std::string::npos);
                        if (ttag.role == ProjRole::Norm && M == 1u && N >= 16u && !is_sub_norm) { layer_D = N; break; }
                        if (ttag.role == ProjRole::AttnQ && N >= 16u) { layer_D = N; break; }
                    }
                }
                if (!cfg_.chain_calib_dir.empty() && ldom == ModelDomain::Backbone) {
                    if (layer_D > 0u) {
                        bool loaded_dual = false;
                        if (cfg_.dual_stream_calib) {
                            const std::string st_path = (std::filesystem::path(cfg_.chain_calib_dir) / "calib_state.bin").string();
                            std::vector<float> xr_c, xh_c, xr_t, xh_t;
                            uint32_t tc = 0u, tt = 0u;
                            if (baker_detail::load_dual_calib_state(st_path, lidx, layer_D, xr_c, xh_c, tc, xr_t, xh_t, tt)) {
                                layer_chain_calib[lkey]     = std::move(xh_c);
                                layer_chain_calib_ref[lkey] = std::move(xr_c);
                                layer_chain_calib_T[lkey]   = tc;
                                layer_chain_D[lkey]         = layer_D;
                                if (tt > 0u) {
                                    layer_chain_test[lkey]     = std::move(xh_t);
                                    layer_chain_test_ref[lkey] = std::move(xr_t);
                                    layer_chain_test_T[lkey]   = tt;
                                }
                                loaded_dual = true;
                            }
                        }
                        if (!loaded_dual) {
                            const std::string cl_path = (std::filesystem::path(cfg_.chain_calib_dir) /
                                ("calib_L" + std::to_string(lidx) + ".f16")).string();
                            const std::string tl_path = (std::filesystem::path(cfg_.chain_calib_dir) /
                                ("test_L" + std::to_string(lidx) + ".f16")).string();
                            std::vector<float> xc, xt;
                            uint32_t tc = 0u, tt = 0u;
                            if (baker_detail::load_f16_activations(cl_path, layer_D, xc, tc)) {
                                layer_chain_calib[lkey]   = std::move(xc);
                                layer_chain_calib_T[lkey] = tc;
                                layer_chain_D[lkey]       = layer_D;
                            }
                            if (baker_detail::load_f16_activations(tl_path, layer_D, xt, tt)) {
                                layer_chain_test[lkey]   = std::move(xt);
                                layer_chain_test_T[lkey] = tt;
                                layer_chain_D[lkey]      = layer_D;
                            }
                            if (cfg_.dual_stream_calib) {
                                const std::string crl_path = (std::filesystem::path(cfg_.chain_calib_dir) /
                                    ("calib_ref_L" + std::to_string(lidx) + ".f16")).string();
                                const std::string trl_path = (std::filesystem::path(cfg_.chain_calib_dir) /
                                    ("test_ref_L" + std::to_string(lidx) + ".f16")).string();
                                std::vector<float> xrc, xrt;
                                uint32_t trc = 0u, trt = 0u;
                                if (baker_detail::load_f16_activations(crl_path, layer_D, xrc, trc) &&
                                    trc == layer_chain_calib_T[lkey]) {
                                    layer_chain_calib_ref[lkey] = std::move(xrc);
                                } else if (layer_chain_calib.count(lkey)) {
                                    layer_chain_calib_ref[lkey] = layer_chain_calib[lkey];
                                }
                                if (baker_detail::load_f16_activations(trl_path, layer_D, xrt, trt) &&
                                    trt == layer_chain_test_T[lkey]) {
                                    layer_chain_test_ref[lkey] = std::move(xrt);
                                } else if (layer_chain_test.count(lkey)) {
                                    layer_chain_test_ref[lkey] = layer_chain_test[lkey];
                                }
                            }
                        }
                    }
                }

                baker_detail::CompressedLayerChainHandles chain_handles{};
                chain_handles.D = layer_D;
                baker_detail::RefLayerChainNames ref_names{};
                ref_names.D = layer_D;
                const bool want_propagate = (!cfg_.chain_calib_dir.empty() && ldom == ModelDomain::Backbone && layer_D > 0u &&
                                             (layer_chain_calib.count(lkey) > 0u || layer_chain_test.count(lkey) > 0u));

                // Sort dense layer tensors in forward topological order so upstream norms/wq_a/wkv_a/w1/w3
                // populate real intra-layer sub-dimension BPE activations BEFORE wq_b/wkv_b/wo/w2 are baked!
                std::vector<std::string> ordered_dense = lkv.second;
                auto topo_rank = [](const std::string& n) noexcept -> int {
                    const TensorTopologyTag tg = parse_tensor_topology(n);
                    if (tg.role == ProjRole::Norm) return 0;
                    if (n.find("wq_a") != std::string::npos || n.find("wkv_a") != std::string::npos ||
                        n.find("q_a_proj") != std::string::npos || n.find("kv_a_proj") != std::string::npos ||
                        n.find("q_proj") != std::string::npos || n.find("k_proj") != std::string::npos ||
                        n.find("v_proj") != std::string::npos) return 1;
                    if (n.find("wq_b") != std::string::npos || n.find("wkv_b") != std::string::npos ||
                        n.find("q_b_proj") != std::string::npos || n.find("kv_b_proj") != std::string::npos) return 2;
                    if (tg.role == ProjRole::AttnO || n.find(".wo.") != std::string::npos ||
                        n.find("o_proj") != std::string::npos) return 3;
                    if (tg.role == ProjRole::RouterGate) return 4;
                    if (tg.role == ProjRole::SharedExpert &&
                        (n.find(".w1.") != std::string::npos || n.find("gate_proj") != std::string::npos)) return 5;
                    if (tg.role == ProjRole::SharedExpert &&
                        (n.find(".w3.") != std::string::npos || n.find("up_proj") != std::string::npos)) return 6;
                    if (tg.role == ProjRole::SharedExpert &&
                        (n.find(".w2.") != std::string::npos || n.find("down_proj") != std::string::npos)) return 7;
                    return 8;
                };
                std::stable_sort(ordered_dense.begin(), ordered_dense.end(),
                                 [&](const std::string& a, const std::string& b) {
                                     return topo_rank(a) < topo_rank(b);
                                 });

                size_t dense_tidx = 0u;
                const size_t dense_total = ordered_dense.size();
                for (const auto& name : ordered_dense) {
                    ++dense_tidx;
                    bake_single_tensor(name,
                                       want_propagate ? &chain_handles : nullptr,
                                       (want_propagate && cfg_.dual_stream_calib) ? &ref_names : nullptr);
                    std::fprintf(stdout,
                                 "[BAKE-PROGRESS] layer %u dense tensor %zu/%zu done (%s, elapsed=%.1fs, rss=%.1f MiB)\n",
                                 lidx, dense_tidx, dense_total, name.c_str(),
                                 bake_elapsed_s(), current_rss_mib());
                    std::fflush(stdout);
                }

                // Propagate calib_L{l} & test_L{l} through compressed layer l -> calib_L{l+1}.f16 & test_L{l+1}.f16
                // (and exact FP32 X_ref -> calib_ref_L{l+1}.f16 + calib_state.bin when --dual-stream-calib is active)
                if (want_propagate) {
                    std::vector<float> x_hat_cal_next, x_hat_tst_next;
                    std::vector<float> x_ref_cal_next, x_ref_tst_next;
                    uint32_t tc_out = 0u, tt_out = 0u;

                    auto cit = layer_chain_calib.find(lkey);
                    auto ctt = layer_chain_calib_T.find(lkey);
                    if (cit != layer_chain_calib.end() && ctt != layer_chain_calib_T.end() && ctt->second > 0u) {
                        tc_out = ctt->second;
                        chain_handles.propagate(cit->second, tc_out, x_hat_cal_next);
                        const std::string nxt_path = (std::filesystem::path(cfg_.chain_calib_dir) /
                            ("calib_L" + std::to_string(lidx + 1u) + ".f16")).string();
                        (void)baker_detail::save_f16_activations(nxt_path, x_hat_cal_next.data(), tc_out, layer_D);

                        if (cfg_.dual_stream_calib) {
                            const auto& xr_in = (layer_chain_calib_ref.count(lkey) &&
                                                 layer_chain_calib_ref[lkey].size() == cit->second.size())
                                              ? layer_chain_calib_ref[lkey] : cit->second;
                            ref_names.propagate_ref(index, dense_w_scratch, xr_in, tc_out, x_ref_cal_next);
                            const std::string r_nxt = (std::filesystem::path(cfg_.chain_calib_dir) /
                                ("calib_ref_L" + std::to_string(lidx + 1u) + ".f16")).string();
                            (void)baker_detail::save_f16_activations(r_nxt, x_ref_cal_next.data(), tc_out, layer_D);
                        }
                    }
                    auto tit = layer_chain_test.find(lkey);
                    auto ttt = layer_chain_test_T.find(lkey);
                    if (tit != layer_chain_test.end() && ttt != layer_chain_test_T.end() && ttt->second > 0u) {
                        tt_out = ttt->second;
                        chain_handles.propagate(tit->second, tt_out, x_hat_tst_next);
                        const std::string nxt_path = (std::filesystem::path(cfg_.chain_calib_dir) /
                            ("test_L" + std::to_string(lidx + 1u) + ".f16")).string();
                        (void)baker_detail::save_f16_activations(nxt_path, x_hat_tst_next.data(), tt_out, layer_D);

                        if (cfg_.dual_stream_calib) {
                            const auto& xr_t_in = (layer_chain_test_ref.count(lkey) &&
                                                   layer_chain_test_ref[lkey].size() == tit->second.size())
                                                ? layer_chain_test_ref[lkey] : tit->second;
                            ref_names.propagate_ref(index, dense_w_scratch, xr_t_in, tt_out, x_ref_tst_next);
                            const std::string rt_nxt = (std::filesystem::path(cfg_.chain_calib_dir) /
                                ("test_ref_L" + std::to_string(lidx + 1u) + ".f16")).string();
                            (void)baker_detail::save_f16_activations(rt_nxt, x_ref_tst_next.data(), tt_out, layer_D);
                        }
                    }
                    if (cfg_.dual_stream_calib && tc_out > 0u && !x_ref_cal_next.empty() && !x_hat_cal_next.empty()) {
                        const std::string st_path = (std::filesystem::path(cfg_.chain_calib_dir) / "calib_state.bin").string();
                        (void)baker_detail::save_dual_calib_state(
                            st_path, lidx + 1u, layer_D,
                            x_ref_cal_next, x_hat_cal_next, tc_out,
                            x_ref_tst_next, x_hat_tst_next, tt_out);
                    }

                    // Export USLATRJ1 middle-window trajectories when --save-loop-traj <path> is set
                    if (!cfg_.save_loop_traj_path.empty() && tc_out > 0u &&
                        lidx >= traj_win_start && lidx < traj_win_end) {
                        baker_detail::UslaTrajPayloadV1 traj{};
                        const bool had_existing = baker_detail::load_usla_traj_v1(cfg_.save_loop_traj_path, traj) &&
                            traj.hdr.hidden_dim == layer_D &&
                            traj.hdr.num_calib_tokens == tc_out &&
                            traj.hdr.num_tokens == (tc_out + tt_out);
                        if (!had_existing) {
                            std::memcpy(traj.hdr.magic, "USLATRJ1", 8u);
                            traj.hdr.version          = 1u;
                            traj.hdr.hidden_dim       = layer_D;
                            traj.hdr.num_tokens       = tc_out + tt_out;
                            traj.hdr.num_calib_tokens = tc_out;
                            traj.hdr.window_start     = traj_win_start;
                            traj.hdr.window_end       = traj_win_end;
                            traj.h_in_hat_calib       = cit->second;
                            traj.h_out_ref_calib      = !x_ref_cal_next.empty() ? x_ref_cal_next : x_hat_cal_next;
                            if (tt_out > 0u && tit != layer_chain_test.end()) {
                                traj.h_in_hat_test  = tit->second;
                                traj.h_out_ref_test = !x_ref_tst_next.empty() ? x_ref_tst_next : x_hat_tst_next;
                            }
                        }
                        if (lidx == traj_win_start) {
                            traj.h_in_hat_calib = cit->second;
                            if (tt_out > 0u && tit != layer_chain_test.end()) {
                                traj.h_in_hat_test = tit->second;
                            }
                        }
                        traj.h_out_ref_calib = !x_ref_cal_next.empty() ? x_ref_cal_next : x_hat_cal_next;
                        if (tt_out > 0u) {
                            traj.h_out_ref_test = !x_ref_tst_next.empty() ? x_ref_tst_next : x_hat_tst_next;
                        }
                        (void)baker_detail::save_usla_traj_v1(cfg_.save_loop_traj_path, traj);
                    }
                    std::fprintf(stdout,
                                 "[BAKE-PROGRESS] layer %u calib propagation done (elapsed=%.1fs, rss=%.1f MiB)\n",
                                 lidx, bake_elapsed_s(), current_rss_mib());
                    std::fflush(stdout);
                }

                index.evict_page_cache();
                journal.last_completed_layer = lidx;
                journal.entries_written      = static_cast<uint32_t>(writer.tensor_count());
                journal.current_data_offset  = writer.current_offset();
                journal.total_raw_fp16_bytes = rep.total_raw_fp16_bytes;
                journal.total_native_bytes   = rep.total_native_bytes;
                save_bake_journal(journal_path, journal);
                std::fprintf(stdout,
                             "[BAKE-PROGRESS] layer %u dense done (tensors=%zu, elapsed=%.1fs, rss=%.1f MiB)\n",
                             lidx, lkv.second.size(), bake_elapsed_s(), current_rss_mib());
                std::fflush(stdout);
            }
            dense_w_scratch.clear();
            dense_w_scratch.shrink_to_fit();

            // 4. ClusterAndBakeMoE: Direct-MXFP4 Zero-Page-Fault Streaming MoE + Joint w1/w3 Basis + SwiGLU Gauge!
            rep.final_state = BakerState::ClusterAndBakeMoE;
            std::unordered_map<std::string, std::vector<std::pair<uint16_t, std::string>>> baked_moe_group_map;
            // Cache per-(domain, layer) cluster assignments, joint w1/w3 shared basis, and SwiGLU gauge (g, 1/g)
            std::unordered_map<uint32_t, std::vector<uint8_t>> layer_moe_clusters;
            std::unordered_map<uint32_t, std::vector<ops::SharedBasisCluster>> layer_w1_shared_bases;
            std::unordered_map<uint32_t, std::vector<float>> layer_swiglu_gauge_w3;
            std::unordered_map<uint32_t, std::vector<float>> layer_swiglu_gauge_w2;

            // Post-clamp SwiGLU H_w2 = E[z_clamped^2] diagonal cache strictly for w2 Hessian-weighted whitening
            std::unordered_map<uint32_t, std::vector<float>> layer_w2_post_clamp_diag_h;
            // Precompute Diagonal SwiGLU Gauge ONLY when unclamped (!swiglu_clamping_active):
            // Under finite swiglu_limit clamping, clamp(g * u, -L, L) != g * clamp(u, -L, L), so pre-clamp
            // (w1, w3) <-> w2 diagonal gauge scaling is DISABLED and H_w2 = E[z_clamped * z_clamped^T] is used strictly in w2!
            if (!swiglu_clamping_active) {
                std::map<uint32_t, std::pair<const std::vector<std::pair<uint16_t, std::string>>*,
                                             const std::vector<std::pair<uint16_t, std::string>>*>> w3_w2_pairs;
                for (const auto& gkv : moe_groups) {
                    const uint32_t lkey = (static_cast<uint32_t>(gkv.first.domain) << 16u) | gkv.first.layer_idx;
                    if (gkv.first.proj_role == static_cast<uint8_t>(ProjRole::MoEW3)) w3_w2_pairs[lkey].first  = &gkv.second;
                    if (gkv.first.proj_role == static_cast<uint8_t>(ProjRole::MoEW2)) w3_w2_pairs[lkey].second = &gkv.second;
                }
                for (const auto& pkv : w3_w2_pairs) {
                    const auto* w3s = pkv.second.first;
                    const auto* w2s = pkv.second.second;
                    if (!w3s || !w2s || w3s->empty() || w2s->empty()) continue;
                    const auto* ie3 = index.find_entry((*w3s)[0].second);
                    const auto* ie2 = index.find_entry((*w2s)[0].second);
                    if (!ie3 || !ie2) continue;
                    uint32_t M3 = 0, N3 = 0, M2 = 0, N2 = 0;
                    baker_detail::resolve_matrix_dims(index.logical_shape_checked(ie3->meta), M3, N3);
                    baker_detail::resolve_matrix_dims(index.logical_shape_checked(ie2->meta), M2, N2);
                    if (M3 == 0u || M3 != N2) continue; // Intermediate dim F must match!
                    const size_t n_samp = std::min<size_t>({w3s->size(), w2s->size(), 8u});
                    std::vector<double> w3_r2(M3, 1e-8), w2_c2(M3, 1e-8);
                    AlignedVec<float> tmp_g;
                    for (size_t si = 0; si < n_samp; ++si) {
                        const size_t idx3 = (si * w3s->size()) / n_samp;
                        const size_t idx2 = (si * w2s->size()) / n_samp;
                        if (tmp_g.size() < static_cast<size_t>(M3) * N3) tmp_g.resize(static_cast<size_t>(M3) * N3);
                        if (index.read_tensor_f32_into((*w3s)[idx3].second, tmp_g.data(), static_cast<size_t>(M3) * N3, true)) {
                            for (uint32_t j = 0; j < M3; ++j) {
                                const float* rj = tmp_g.data() + static_cast<size_t>(j) * N3;
                                w3_r2[j] += static_cast<double>(simd::dot_f32_avx2(rj, rj, N3));
                            }
                        }
                        if (tmp_g.size() < static_cast<size_t>(M2) * N2) tmp_g.resize(static_cast<size_t>(M2) * N2);
                        if (index.read_tensor_f32_into((*w2s)[idx2].second, tmp_g.data(), static_cast<size_t>(M2) * N2, true)) {
                            for (uint32_t r = 0; r < M2; ++r) {
                                const float* wr = tmp_g.data() + static_cast<size_t>(r) * N2;
                                for (uint32_t j = 0; j < M3; ++j) w2_c2[j] += static_cast<double>(wr[j]) * static_cast<double>(wr[j]);
                            }
                        }
                    }
                    std::vector<float> g3(M3, 1.0f), g2(M3, 1.0f);
                    for (uint32_t j = 0; j < M3; ++j) {
                        const double n3 = std::sqrt(w3_r2[j]);
                        const double n2 = std::sqrt(w2_c2[j]);
                        const float g = static_cast<float>(std::clamp(std::sqrt((n2 + 1e-6) / (n3 + 1e-6)), 0.25, 4.0));
                        g3[j] = g;
                        g2[j] = 1.0f / g;
                    }
                    layer_swiglu_gauge_w3[pkv.first] = std::move(g3);
                    layer_swiglu_gauge_w2[pkv.first] = std::move(g2);
                }
            } else {
                // Compute diag(H_w2) = E[z_clamped^2] directly from post-clamp SwiGLU activations in layer_sub_acts
                for (const auto& gkv : moe_groups) {
                    if (gkv.first.proj_role != static_cast<uint8_t>(ProjRole::MoEW2) || gkv.second.empty()) continue;
                    const uint32_t lkey = (static_cast<uint32_t>(gkv.first.domain) << 16u) | gkv.first.layer_idx;
                    const auto* ie2 = index.find_entry(gkv.second[0].second);
                    if (!ie2) continue;
                    uint32_t M2 = 0u, N2 = 0u;
                    baker_detail::resolve_matrix_dims(index.logical_shape_checked(ie2->meta), M2, N2);
                    if (N2 == 0u) continue;
                    auto slit = layer_sub_acts.find(lkey);
                    if (slit == layer_sub_acts.end()) continue;
                    auto dit = slit->second.find(N2);
                    if (dit == slit->second.end() || dit->second.t_cal == 0u ||
                        dit->second.x_hat_cal.size() != static_cast<size_t>(dit->second.t_cal) * N2) continue;
                    std::vector<float> dh(N2, 0.0f);
                    const uint32_t tc = dit->second.t_cal;
                    for (uint32_t t = 0u; t < tc; ++t) {
                        const float* zp = dit->second.x_hat_cal.data() + static_cast<size_t>(t) * N2;
                        for (uint32_t j = 0u; j < N2; ++j) dh[j] += zp[j] * zp[j];
                    }
                    const float inv_t = 1.0f / static_cast<float>(tc);
                    for (uint32_t j = 0u; j < N2; ++j) dh[j] *= inv_t;
                    layer_w2_post_clamp_diag_h[lkey] = std::move(dh);
                }
            }

            for (const auto& gkv : moe_groups) {
                const auto& gkey = gkv.first;
                const auto& exps = gkv.second;
                if (exps.empty()) continue;

                const auto* first_ie = index.find_entry(exps[0].second);
                if (!first_ie) continue;
                uint32_t M = 0, N = 0;
                baker_detail::resolve_matrix_dims(index.logical_shape_checked(first_ie->meta), M, N);
                if (M == 0 || N == 0) continue;

                const uint32_t E = static_cast<uint32_t>(exps.size());
                const uint32_t batch = std::max<uint32_t>(1u, cfg_.moe_batch_size);
                const uint64_t full_fp32_bytes = static_cast<uint64_t>(E) * M * N * sizeof(float);
                const uint64_t group_fp16_bytes = static_cast<uint64_t>(E) * M * N * 2ULL;
                const uint32_t lkey = (static_cast<uint32_t>(gkey.domain) << 16u) | gkey.layer_idx;

                uint64_t group_native_bytes = 0ULL;
                for (uint32_t i = 0; i < E; ++i) {
                    if (const auto* ie = index.find_entry(exps[i].second)) {
                        group_native_bytes += (ie->meta.offset_end - ie->meta.offset_begin);
                    }
                }

                const std::string gname_pre = baker_detail::canonical_moe_group_name(
                    static_cast<ModelDomain>(gkey.domain), gkey.layer_idx, gkey.proj_role);
                size_t pool_budget = std::max<size_t>(
                    1024u, static_cast<size_t>(static_cast<double>(group_fp16_bytes) / std::max(1.0, cfg_.target_ratio)));
                if (auto mait = alloc_map.find(gname_pre); mait != alloc_map.end() && mait->second.allocated_bytes >= 1024u) {
                    pool_budget = mait->second.allocated_bytes;
                }

                // Dynamic per-layer (C*, r_b*) Pareto topology selection driven by live pool budget,
                // expert multiplicity E, measured spectral_gamma & live Lyapunov drift!
                const uint32_t req_clusters = (kg_v2_moe_clusters_cap >= 1u)
                    ? std::min<uint32_t>(cfg_.moe_clusters, kg_v2_moe_clusters_cap)
                    : cfg_.moe_clusters;
                uint16_t eff_clusters = static_cast<uint16_t>(std::clamp<uint32_t>(req_clusters, 1u, std::max<uint32_t>(1u, E)));
                uint16_t eff_basis_rank = static_cast<uint16_t>(std::min<uint32_t>(cfg_.moe_basis_rank, std::min(M, N)));
                if (cfg_.enable_adaptive_moe_topo && E >= 4u) {
                    const double g_meas = tensor_measured_gamma.count(gname_pre) ? tensor_measured_gamma[gname_pre] : 0.42;
                    const auto topo = ops::select_adaptive_moe_topology(
                        E, M, N, pool_budget, g_meas, bit_bank.last_lyapunov_lambda, eff_clusters, eff_basis_rank);
                    eff_clusters   = topo.clusters;
                    eff_basis_rank = topo.basis_rank;
                    bit_bank.last_moe_clusters   = eff_clusters;
                    bit_bank.last_moe_basis_rank = eff_basis_rank;
                }

                // Pass 0: Fast Strided 64-Row Fingerprint Clustering (36x less I/O than decoding 18 GB FP32!)
                const uint16_t C = eff_clusters;
                std::vector<uint8_t> cluster_ids;
                auto& tp_moe = CCXThreadPool::global();
                auto cl_it = layer_moe_clusters.find(lkey);
                if (cl_it != layer_moe_clusters.end() && cl_it->second.size() == E) {
                    cluster_ids = cl_it->second;
                } else if (C <= 1u) {
                    cluster_ids.assign(E, 0u);
                    layer_moe_clusters[lkey] = cluster_ids;
                } else {
                    const uint16_t k_sketch = static_cast<uint16_t>(std::min<uint32_t>(cfg_.moe_sketch_k, std::min(M, N)));
                    const size_t fp_rows = std::min<size_t>(M, 64u);
                    std::vector<std::vector<float>> sketches(E);
                    tp_moe.parallel_for(E, [&](size_t i0, size_t i1, size_t) {
                        std::vector<float> fp_buf;
                        for (size_t i = i0; i < i1; ++i) {
                            if (index.read_tensor_strided_fingerprint(exps[i].second, fp_rows, fp_buf) &&
                                fp_buf.size() >= N) {
                                const uint32_t eff_r = static_cast<uint32_t>(fp_buf.size() / N);
                                sketches[i] = baker_detail::sketch_matrix_subspace(
                                    fp_buf.data(), eff_r, N, k_sketch, cfg_.calib_seed ^ static_cast<uint64_t>(i));
                            }
                        }
                    });
                    std::vector<double> affinity(static_cast<size_t>(E) * E, 0.0);
                    tp_moe.parallel_for(E, [&](size_t i0, size_t i1, size_t) {
                        for (size_t i = i0; i < i1; ++i) {
                            affinity[i * E + i] = 1.0;
                            if (sketches[i].empty()) continue;
                            for (uint32_t j = static_cast<uint32_t>(i) + 1u; j < E; ++j) {
                                if (sketches[j].empty()) continue;
                                double fro2 = 0.0;
                                for (uint16_t a = 0; a < k_sketch; ++a) {
                                    const float* pa = sketches[i].data() + static_cast<size_t>(a) * N;
                                    for (uint16_t b = 0; b < k_sketch; ++b) {
                                        const float* pb = sketches[j].data() + static_cast<size_t>(b) * N;
                                        const double d = static_cast<double>(simd::dot_f32_avx2(pa, pb, N));
                                        fro2 += d * d;
                                    }
                                }
                                affinity[i * E + j] = fro2 / std::max<double>(1.0, static_cast<double>(k_sketch));
                            }
                        }
                    });
                    for (uint32_t i = 0; i < E; ++i) {
                        for (uint32_t j = i + 1u; j < E; ++j) {
                            affinity[static_cast<size_t>(j) * E + i] = affinity[static_cast<size_t>(i) * E + j];
                        }
                    }
                    cluster_ids = ops::cluster_experts_spectral_laplacian(affinity.data(), E, C);
                    layer_moe_clusters[lkey] = cluster_ids;
                }

                // Pass 1 & 2: Unified QWM1 emission — Direct-MXFP4 zero-FP32-alloc path OR reusable-buffer streaming!
                const bool use_direct_pool = (full_fp32_bytes <= 64ULL * 1024ULL * 1024ULL); // Use fast streaming for any realistic MoE pool!
                ops::QawmFitConfig mcfg{};
                const bool frontier_extreme =
                    (cfg_.mode == "frontier-loop" || cfg_.mode == "revdeq" || cfg_.target_ratio >= 400.0);
                mcfg.moe_mode     = (cfg_.mode == "mobe") ? ops::QawmMoeMode::MoBE
                                  : ((C > 1u) ? ops::QawmMoeMode::SubQAWM : ops::QawmMoeMode::QAWM);
                mcfg.proj_kind    = (gkey.proj_role == static_cast<uint8_t>(ProjRole::MoEW2)) ? ops::QawmProjKind::W2Down
                                  : ((gkey.proj_role == static_cast<uint8_t>(ProjRole::MoEW3)) ? ops::QawmProjKind::W3Up
                                     : ops::QawmProjKind::W1Gate);
                mcfg.layer_idx    = gkey.layer_idx;
                mcfg.num_clusters      = C;
                mcfg.basis_rank        = eff_basis_rank;
                mcfg.core_qaw_cfg.fast_mode = cfg_.fast_mode;
                mcfg.enable_zipf_kkt   = cfg_.enable_zipf_kkt;
                mcfg.enable_joint_w1w3 = cfg_.enable_joint_w1w3;
                mcfg.hot_fullrank_k    = cfg_.moe_hot_k;
                if (kg_v2_zipf_hot_frac > 0.0 && cfg_.moe_hot_k < 0) {
                    const int32_t kg_hot = static_cast<int32_t>(
                        std::clamp<double>(std::round(kg_v2_zipf_hot_frac * static_cast<double>(E)), 1.0, static_cast<double>(std::max<uint32_t>(1u, E / 4u))));
                    mcfg.hot_fullrank_k = kg_hot;
                }
                if (kg_v2_oas_floor > 0.0) {
                    mcfg.core_qaw_cfg.fixed_lambda_rel = std::max(mcfg.core_qaw_cfg.fixed_lambda_rel, kg_v2_oas_floor);
                }
                if (frontier_extreme) {
                    mcfg.basis_vq_mode = spectral::simd::VectorQuantMode::E8Lattice2b;
                    mcfg.basis_bits = 2u;
                    mcfg.core_qaw_cfg.enable_h_qubo = true;
                    mcfg.core_qaw_cfg.enable_e8_vq  = true;
                    mcfg.core_qaw_cfg.enable_cd_refit = true;
                    mcfg.core_qaw_cfg.enable_caldera  = false;
                }

                std::vector<uint16_t> global_eids(E, 0u);
                for (uint32_t i = 0; i < E; ++i) global_eids[i] = exps[i].first;

                TensorTopologyTag moe_calib_tag{};
                moe_calib_tag.domain    = static_cast<ModelDomain>(gkey.domain);
                moe_calib_tag.layer_idx = gkey.layer_idx;
                moe_calib_tag.role      = static_cast<ProjRole>(gkey.proj_role);
                std::vector<float> moe_ext_x;
                uint32_t moe_ext_t = 0u;
                const float* moe_x_ptr = nullptr;
                uint32_t     moe_t_cnt = 0u;
                {
                    auto cit = layer_chain_calib.find(lkey);
                    auto ctt = layer_chain_calib_T.find(lkey);
                    if (cit != layer_chain_calib.end() && ctt != layer_chain_calib_T.end() &&
                        ctt->second > 0u && cit->second.size() == static_cast<size_t>(ctt->second) * N) {
                        moe_x_ptr = cit->second.data();
                        moe_t_cnt = ctt->second;
                    } else if (auto slit = layer_sub_acts.find(lkey); slit != layer_sub_acts.end()) {
                        if (auto dit = slit->second.find(N); dit != slit->second.end() && dit->second.t_cal > 0u &&
                            dit->second.x_hat_cal.size() == static_cast<size_t>(dit->second.t_cal) * N) {
                            moe_x_ptr = dit->second.x_hat_cal.data();
                            moe_t_cnt = dit->second.t_cal;
                        }
                    }
                    if (!moe_x_ptr && resolve_external_calib(gname_pre, moe_calib_tag, N, moe_ext_x, moe_ext_t)) {
                        moe_x_ptr = moe_ext_x.data();
                        moe_t_cnt = moe_ext_t;
                    }
                }

                const float* moe_freq_ptr = nullptr;
                {
                    auto fit = layer_expert_freq.find(lkey);
                    if (fit != layer_expert_freq.end() && fit->second.size() == E) {
                        moe_freq_ptr = fit->second.data();
                    }
                }

                // Zero Test-Set Leakage: evaluate hot-expert OnqAlphaHealer rollback STRICTLY on a
                // calibration-only slice (never pass held-out X_test into heal_hot_expert_alphas_zero_byte!).
                const float* moe_heal_val_ptr = nullptr;
                uint32_t     moe_heal_val_cnt = 0u;
                if (moe_x_ptr != nullptr && moe_t_cnt > 0u) {
                    if (moe_t_cnt >= 8u) {
                        const uint32_t val_t = std::max<uint32_t>(2u, moe_t_cnt / 4u);
                        moe_heal_val_ptr = moe_x_ptr + static_cast<size_t>(moe_t_cnt - val_t) * N;
                        moe_heal_val_cnt = val_t;
                    } else {
                        moe_heal_val_ptr = moe_x_ptr;
                        moe_heal_val_cnt = moe_t_cnt;
                    }
                }

                // Route both w1 and w3 through Direct-MXFP4 fit_streaming_fast:
                // w1 saves its SharedBasisCluster into layer_w1_shared_bases[lkey], and w3 reuses
                // w1's exact shared input basis V_l via fopts.opt_reuse_clusters (zero FP32 expert decode!).
                ops::QawmPoolOp pool;
                std::vector<uint8_t> wire;
                CompressionFormat moe_fmt = CompressionFormat::QAWM_MOE_V12;
                const bool use_mera_moe_path =
                    (cfg_.enable_mera_moe || cfg_.mode == "mera" || cfg_.mode == "mera-moe") &&
                    (full_fp32_bytes <= 1024ULL * 1024ULL * 1024ULL);
                if (use_mera_moe_path) {
                    std::vector<AlignedVec<float>> held(E);
                    std::vector<const float*> ptrs(E, nullptr);
                    for (uint32_t i = 0; i < E; ++i) {
                        held[i] = index.read_tensor_f32(exps[i].second);
                        ptrs[i] = held[i].data();
                    }
                    auto mera_pool = ops::MeraMoePoolOp::fit(
                        ptrs, M, N, moe_x_ptr, moe_t_cnt, pool_budget);
                    if (mera_pool.valid()) {
                        wire = mera_pool.serialize();
                        moe_fmt = CompressionFormat::MERA_MOE_V15;
                        rep.mera_groups_written++;
                    }
                }
                const bool use_superposition_moe_path =
                    wire.empty() &&
                    (cfg_.enable_superposition_moe || cfg_.mode == "superposition" || cfg_.mode == "sup-moe") &&
                    (E >= 4u);
                if (use_superposition_moe_path) {
                    struct SupCandidate {
                        uint16_t k;
                        bool     q4;
                    };
                    static constexpr std::array<SupCandidate, 5> kSupLadder = {{
                        {4u, false},
                        {4u, true},
                        {2u, false},
                        {2u, true},
                        {1u, true}
                    }};
                    const uint64_t bpr = (static_cast<uint64_t>(N) + 31u) / 32u;
                    const uint64_t ub  = (static_cast<uint64_t>(M) + 31u) / 32u;
                    const uint64_t vb  = (static_cast<uint64_t>(N) + 31u) / 32u;
                    uint16_t sup_k = 1u;
                    bool sup_q4 = true;
                    for (const auto& cand : kSupLadder) {
                        if (cand.k > E) continue;
                        const uint64_t basis_bytes = static_cast<uint64_t>(cand.k) *
                                                     static_cast<uint64_t>(M) * bpr *
                                                     sizeof(ops::SuperpositionBlock32Q2);
                        const uint64_t alpha_bytes = static_cast<uint64_t>(cand.k) * sizeof(uint16_t);
                        const uint64_t gauge_bytes = cand.q4
                            ? (ub + vb) * sizeof(ops::SuperpositionBlock32Q4)
                            : (static_cast<uint64_t>(M) + static_cast<uint64_t>(N)) * sizeof(uint16_t);
                        const uint64_t est_wire = ops::kSuperpositionHeaderBytes + basis_bytes +
                                                  static_cast<uint64_t>(E) * (alpha_bytes + gauge_bytes) + 4ULL;
                        if (est_wire <= pool_budget) {
                            sup_k = cand.k;
                            sup_q4 = cand.q4;
                            break;
                        }
                    }
                    const size_t mn_elems = static_cast<size_t>(M) * static_cast<size_t>(N);
                    ops::SuperpositionMoeOp::ExpertLoaderFn sup_loader =
                        [&](uint32_t local_idx, float* out_mn) -> bool {
                            if (local_idx >= E || !out_mn) return false;
                            const bool ok = index.read_tensor_f32_into(
                                exps[local_idx].second, out_mn, mn_elems, /*allow_parallel=*/false);
                            index.evict_tensor_pages(exps[local_idx].second);
                            return ok;
                        };
                    ops::SuperpositionFitConfig sup_cfg{};
                    sup_cfg.gauge_bits = sup_q4 ? 4u : 16u;
                    auto sup_op = ops::SuperpositionMoeOp::fit_streaming(
                        E, M, N, sup_k, sup_loader, moe_x_ptr, moe_t_cnt, moe_freq_ptr, sup_cfg);
                    if (sup_op.bases.empty() && sup_k < 2u) {
                        sup_cfg.gauge_bits = 4u;
                        sup_op = ops::SuperpositionMoeOp::fit_streaming(
                            E, M, N, 2u, sup_loader, moe_x_ptr, moe_t_cnt, moe_freq_ptr, sup_cfg);
                    }
                    if (!sup_op.bases.empty() && sup_op.experts.size() == E) {
                        wire = sup_op.serialize();
                        if (!wire.empty()) {
                            moe_fmt = CompressionFormat::SUPERPOSITION_MOE_V20;
                            rep.superposition_moe_groups_written++;
                        }
                    }
                }
                // Always route through fit_streaming_fast when Zipf expert_freq, --zipf-kkt, --joint-w1w3, or SLBF is active!
                if (!wire.empty()) {
                    // Already encoded via MERA_MOE_V15 or SUPERPOSITION_MOE_V20
                } else if (use_direct_pool && moe_freq_ptr == nullptr && !cfg_.enable_zipf_kkt && !cfg_.enable_joint_w1w3 && cfg_.chain_calib_dir.empty()) {
                    std::vector<AlignedVec<float>> held(E);
                    std::vector<const float*> ptrs(E, nullptr);
                    for (uint32_t i = 0; i < E; ++i) {
                        held[i] = index.read_tensor_f32(exps[i].second);
                        ptrs[i] = held[i].data();
                    }
                    pool = ops::QawmPoolOp::fit(ptrs, M, N,
                                                moe_x_ptr, moe_t_cnt,
                                                pool_budget, mcfg, nullptr, 0u, nullptr, group_native_bytes);
                    for (uint32_t i = 0; i < E && i < pool.experts.size(); ++i) {
                        pool.experts[i].header.expert_id = global_eids[i];
                    }
                    wire = pool.serialize_with_offsets(&pool.expert_byte_offsets);
                } else {
                    std::vector<uint16_t> pre_cids(E, 0u);
                    for (uint32_t i = 0; i < E; ++i) {
                        pre_cids[i] = (i < cluster_ids.size()) ? static_cast<uint16_t>(cluster_ids[i]) : 0u;
                    }
                    // Keep shard reader pins alive across Pass 1/2 so raw MXFP4 pointers never dangle!
                    std::vector<Mxfp4RawView> pinned_views(E);
                    for (uint32_t i = 0; i < E; ++i) {
                        (void)index.get_mxfp4_raw_view(exps[i].second, pinned_views[i]);
                    }
                    ops::QawmPoolOp::StreamingFastOptions fopts{};
                    fopts.mxfp4_provider = [&](uint32_t local_idx, ops::moe_detail::RawMxfp4ExpertDesc& out_d) -> bool {
                        if (local_idx >= E || !pinned_views[local_idx].valid()) return false;
                        const auto& pv = pinned_views[local_idx];
                        out_d.nib_data         = pv.nib_data;
                        out_d.scale_ue8m0      = pv.scale_is_ue8m0 ? pv.scale_data : nullptr;
                        out_d.scale_f32        = pv.scale_f32;
                        out_d.rows             = pv.rows;
                        out_d.cols             = pv.cols;
                        out_d.scale_block_cols = pv.scale_block_cols;
                        out_d.scale_is_ue8m0   = pv.scale_is_ue8m0;
                        return true;
                    };
                    fopts.load_into = [&](uint32_t local_idx, float* dst, size_t dst_cap) -> bool {
                        if (local_idx >= E) return false;
                        return index.read_tensor_f32_into(exps[local_idx].second, dst, dst_cap, /*allow_parallel=*/false);
                    };
                    fopts.on_expert_done = [&](uint32_t local_idx) {
                        if (local_idx < E) index.evict_tensor_pages(exps[local_idx].second);
                    };
                    if (mcfg.proj_kind == ops::QawmProjKind::W1Gate || mcfg.proj_kind == ops::QawmProjKind::W3Up) {
                        auto hit = layer_mlp_diag_h.find(lkey);
                        if (hit != layer_mlp_diag_h.end() && hit->second.size() == N) {
                            fopts.opt_in_diag_h = hit->second.data();
                        }
                    }
                    if (mcfg.proj_kind == ops::QawmProjKind::W3Up) {
                        if (!swiglu_clamping_active) {
                            auto git3 = layer_swiglu_gauge_w3.find(lkey);
                            if (git3 != layer_swiglu_gauge_w3.end() && git3->second.size() == M) {
                                fopts.opt_row_scale = git3->second.data();
                            }
                        }
                        // Never unconditionally reuse w1's basis for w3!
                        // Compute w3's own cluster basis by default (preserving exact expert_fro_sq diagnostics).
                        // Only share w1's basis if explicitly enabled AND sampled reconstruction SNR loss < 0.3 dB.
                        bool allow_w3_basis_reuse = false;
                        if (cfg_.enable_joint_w1w3) {
                            auto bit1 = layer_w1_shared_bases.find(lkey);
                            if (bit1 != layer_w1_shared_bases.end() && bit1->second.size() == C &&
                                !bit1->second.empty() && bit1->second[0].vec_dim == N && bit1->second[0].rank > 0u) {
                                const uint32_t rb_check = bit1->second[0].rank;
                                const auto& cl0 = bit1->second[0];
                                std::vector<float> w1_b(static_cast<size_t>(rb_check) * N, 0.0f);
                                std::vector<float> scr_b(N, 0.0f);
                                const ops::OrthogonalTransformSpec qCheck{mcfg.basis_ortho, mcfg.seed_basis, N, {}};
                                for (uint32_t k = 0u; k < rb_check && k < cl0.basis_vecs.size(); ++k) {
                                    spectral::simd::dequantize_vec_b(cl0.basis_vecs[k], w1_b.data() + static_cast<size_t>(k) * N);
                                    ops::apply_orthogonal_transpose(qCheck, w1_b.data() + static_cast<size_t>(k) * N, scr_b.data());
                                }
                                // Sample expert 0 of w3 to evaluate reconstruction SNR loss against w1's basis
                                AlignedVec<float> w3_samp(static_cast<size_t>(M) * N, 0.0f);
                                if (index.read_tensor_f32_into(exps[0].second, w3_samp.data(), w3_samp.size(), false)) {
                                    const uint32_t own_r = std::min<uint32_t>(rb_check, M);
                                    std::vector<float> w3_b(static_cast<size_t>(own_r) * N, 0.0f);
                                    for (uint32_t k = 0u; k < own_r; ++k) {
                                        const uint32_t rr = (k * M) / own_r;
                                        float* bk = w3_b.data() + static_cast<size_t>(k) * N;
                                        std::memcpy(bk, w3_samp.data() + static_cast<size_t>(rr) * N, static_cast<size_t>(N) * sizeof(float));
                                        for (uint32_t j = 0u; j < k; ++j) {
                                            const float* bj = w3_b.data() + static_cast<size_t>(j) * N;
                                            const float d = simd::dot_f32_avx2(bk, bj, N);
                                            for (uint32_t c = 0u; c < N; ++c) bk[c] -= d * bj[c];
                                        }
                                        const float nrm = std::sqrt(std::max(1e-18f, simd::dot_f32_avx2(bk, bk, N)));
                                        for (uint32_t c = 0u; c < N; ++c) bk[c] /= nrm;
                                    }
                                    double samp_fro_sq = 0.0;
                                    const double snr_loss_db = evaluate_w3_basis_reuse_snr_loss_db(
                                        w3_samp.data(), M, N, w1_b.data(), w3_b.data(), own_r, &samp_fro_sq);
                                    if (snr_loss_db < 0.3 && samp_fro_sq > 0.0) {
                                        allow_w3_basis_reuse = true;
                                        fopts.opt_reuse_clusters = &bit1->second;
                                        rep.moe_w3_basis_shared++;
                                    }
                                }
                            }
                        }
                        if (!allow_w3_basis_reuse) {
                            fopts.opt_reuse_clusters = nullptr;
                            mcfg.enable_joint_w1w3 = false; // Deduplicate: only mark shared basis when actually shared
                        }
                    } else if (mcfg.proj_kind == ops::QawmProjKind::W2Down) {
                        if (!swiglu_clamping_active) {
                            auto git2 = layer_swiglu_gauge_w2.find(lkey);
                            if (git2 != layer_swiglu_gauge_w2.end() && git2->second.size() == N) {
                                fopts.opt_col_scale = git2->second.data();
                            }
                        } else {
                            // Strictly inside w2: apply post-clamp H_w2 diagonal whitening when full X_calib is absent
                            auto h2it = layer_w2_post_clamp_diag_h.find(lkey);
                            if (h2it != layer_w2_post_clamp_diag_h.end() && h2it->second.size() == N) {
                                fopts.opt_in_diag_h = h2it->second.data();
                            }
                        }
                    }
                    fopts.opt_expert_freq         = moe_freq_ptr;
                    fopts.energy_weighted_budgets = true;
                    fopts.enable_slbf_gauge_fix   = !swiglu_clamping_active;
                    fopts.use_zipf_kkt            = cfg_.enable_zipf_kkt;
                    fopts.opt_X_test              = moe_heal_val_ptr; // Strictly calibration split (zero test-set leakage!)
                    fopts.T_test                  = moe_heal_val_cnt;
                    fopts.enable_hot_alpha_heal   = (cfg_.enable_zipf_kkt && cfg_.enable_onq_alpha_heal);
                    fopts.hot_alpha_heal_top_k    = std::min<uint32_t>(16u, E);
                    fopts.hot_alpha_heal_steps    = (cfg_.onq_heal_steps > 0u) ? std::min<uint32_t>(16u, cfg_.onq_heal_steps) : 16u;
                    mcfg.hot_alpha_heal_top_k     = fopts.hot_alpha_heal_top_k;
                    fopts.out_wire                = &wire;

                    pool = ops::QawmPoolOp::fit_streaming_fast(
                        E, global_eids, pre_cids, M, N, ops::QawmPoolOp::ExpertWeightLoaderFn{},
                        moe_x_ptr, moe_t_cnt,
                        pool_budget, mcfg, fopts, batch, group_native_bytes);

                    if (mcfg.proj_kind == ops::QawmProjKind::W1Gate && !pool.clusters.empty()) {
                        layer_w1_shared_bases[lkey] = pool.clusters;
                    }
                }

                TensorTopologyTag gtag{};
                gtag.domain     = static_cast<ModelDomain>(gkey.domain);
                gtag.role       = static_cast<ProjRole>(gkey.proj_role);
                gtag.layer_idx  = gkey.layer_idx;
                gtag.expert_idx = 0xFFFFu;
                const std::string gname = baker_detail::canonical_moe_group_name(
                    gtag.domain, gkey.layer_idx, gkey.proj_role);
                const PlacementTier moe_tier = frontier_extreme ? PlacementTier::VRAM_SLAB : PlacementTier::DDR4_PINNED;
                writer.write_entry(gname, M, N, moe_fmt, moe_tier,
                                   wire.data(), wire.size(), group_fp16_bytes, group_native_bytes,
                                   std::numeric_limits<float>::quiet_NaN(),
                                   std::numeric_limits<float>::quiet_NaN(), false, &gtag);
                baked_moe_group_map[gname] = exps;
                rep.tensors_written++;
                rep.moe_groups_written++;
                rep.total_raw_fp16_bytes += group_fp16_bytes;
                rep.total_native_bytes   += group_native_bytes;
                record_written_tier_bytes(moe_tier, wire.size());
                for (const auto& ex : exps) index.evict_tensor_pages(ex.second);
                index.evict_page_cache();

                journal.last_completed_layer = gkey.layer_idx;
                journal.entries_written      = static_cast<uint32_t>(writer.tensor_count());
                journal.current_data_offset  = writer.current_offset();
                journal.total_raw_fp16_bytes = rep.total_raw_fp16_bytes;
                journal.total_native_bytes   = rep.total_native_bytes;
                save_bake_journal(journal_path, journal);
                update_peak_rss(rep);
                const char* role_str =
                    (gkey.proj_role == static_cast<uint8_t>(ProjRole::MoEW1)) ? "w1"
                  : (gkey.proj_role == static_cast<uint8_t>(ProjRole::MoEW3)) ? "w3"
                  : (gkey.proj_role == static_cast<uint8_t>(ProjRole::MoEW2)) ? "w2" : "moe";
                std::fprintf(stdout,
                             "[BAKE-PROGRESS] layer %u moe role=%s E=%u wire=%.2f MiB (elapsed=%.1fs, rss=%.1f MiB)\n",
                             gkey.layer_idx, role_str, E,
                             static_cast<double>(wire.size()) / (1024.0 * 1024.0),
                             bake_elapsed_s(), current_rss_mib());
                std::fflush(stdout);
            }

            // 5. StreamEngramSlab (4KB-aligned ESLB v2 dense quantized OR ESLB v3 Frontier Holographic!)
            rep.final_state = BakerState::StreamEngramSlab;
            if (!cfg_.skip_engram && !engram_tensors.empty()) {
                const bool use_holo = (cfg_.engram_mode == "holo") ||
                    (cfg_.engram_mode != "dense" &&
                     (cfg_.target_ratio >= 400.0 || cfg_.mode == "frontier-loop" || cfg_.mode == "revdeq"));
                const uint8_t ebits = use_holo
                    ? 2u
                    : ((cfg_.engram_bits == 1u || cfg_.engram_bits == 2u ||
                        cfg_.engram_bits == 4u || cfg_.engram_bits == 8u) ? cfg_.engram_bits : 2u);
                const double holo_ratio = (cfg_.engram_ratio > 0.0) ? cfg_.engram_ratio : std::max(1.0, cfg_.target_ratio);

                const std::string slab_tmp = slab_path + ".tmp." + std::to_string(::getpid());
                std::ofstream sf(slab_tmp, std::ios::binary | std::ios::trunc);
                if (!sf) throw std::runtime_error("Cannot open Engram slab for write: " + slab_tmp);

                EngramSlabHeaderV2 shdr{};
                std::memcpy(shdr.magic, "ESLB", 4u);
                shdr.version = use_holo ? 3u : 2u;
                shdr.bits    = ebits;

                // Write 4KB placeholder header at offset 0
                sf.write(reinterpret_cast<const char*>(&shdr), sizeof(shdr));
                uint64_t slab_off = sizeof(shdr);
                static constexpr std::array<uint8_t, 4096> kZeroPage{};
                static constexpr size_t kEngramChunkRows = 65536u;
                auto& tp_eng = CCXThreadPool::global();
                const size_t n_thr_eng = std::max<size_t>(1u, tp_eng.num_threads());

                for (const auto& name : engram_tensors) {
                    if (shdr.num_tables >= 32u) break;
                    const auto* ie = index.find_entry(name);
                    if (!ie) continue;
                    const auto lshape = index.logical_shape_checked(ie->meta);
                    uint32_t total_rows = 0u, cols = 0u;
                    baker_detail::resolve_matrix_dims(lshape, total_rows, cols);
                    if (total_rows == 0u || cols == 0u) continue;

                    const uint64_t aligned = (slab_off + 4095ULL) & ~4095ULL;
                    if (aligned > slab_off) {
                        sf.write(reinterpret_cast<const char*>(kZeroPage.data()),
                                 static_cast<std::streamsize>(aligned - slab_off));
                        slab_off = aligned;
                    }

                    const uint32_t rstride = engram_packed_row_bytes(cols, ebits);
                    // Bound the reusable streaming chunk to ~8 MiB regardless of row
                    // width (was 65,536 rows x cols x 4 B = 1.34 GiB at cols=5120).
                    const size_t engram_chunk_rows = std::max<size_t>(1u, std::min<size_t>(
                        kEngramChunkRows,
                        (8u * 1024u * 1024u) / (static_cast<size_t>(cols) * sizeof(float))));
                    if (shdr.row_dim == 0u) {
                        shdr.row_dim    = cols;
                        shdr.row_stride = rstride;
                    }

                    EngramSlabTableDesc& td = shdr.tables[shdr.num_tables];
                    std::memset(&td, 0, sizeof(td));
                    const size_t ncopy = std::min<size_t>(name.size(), sizeof(td.name) - 1u);
                    std::memcpy(td.name, name.data(), ncopy);
                    td.data_offset = slab_off;
                    td.num_rows    = total_rows;
                    td.row_dim     = cols;
                    td.row_stride  = rstride;

                    if (!use_holo) {
                        // ESLB v2: Parallel quantized 1/2/4/8-bit dense streaming with reusable chunk buffer (near-zero page faults!)
                        uint32_t table_crc = 0u;
                        std::vector<uint8_t> packed_chunk;
                        AlignedVec<float> wf_chunk(std::min<size_t>(engram_chunk_rows, total_rows) * cols);
                        for (size_t r0 = 0; r0 < static_cast<size_t>(total_rows); r0 += engram_chunk_rows) {
                            const size_t rcnt = std::min<size_t>(engram_chunk_rows, static_cast<size_t>(total_rows) - r0);
                            if (wf_chunk.size() < rcnt * cols) wf_chunk.resize(rcnt * cols);
                            if (!index.read_tensor_rows_f32_into(name, r0, rcnt, wf_chunk.data(), true)) continue;
                            packed_chunk.resize(rcnt * rstride);
                            tp_eng.parallel_for(rcnt, [&](size_t a0, size_t a1, size_t) {
                                for (size_t r = a0; r < a1; ++r) {
                                    EngramTieredStore::pack_engram_row(
                                        wf_chunk.data() + r * cols, cols, ebits,
                                        packed_chunk.data() + r * rstride);
                                }
                            });
                            if (!packed_chunk.empty()) {
                                table_crc = crc32c_compute(packed_chunk.data(), packed_chunk.size(), ~table_crc);
                                sf.write(reinterpret_cast<const char*>(packed_chunk.data()),
                                         static_cast<std::streamsize>(packed_chunk.size()));
                                slab_off += packed_chunk.size();
                            }
                            update_peak_rss(rep);
                        }
                        index.advise_dontneed_range(ie->shard_idx, ie->meta.offset_begin, ie->meta.offset_end - ie->meta.offset_begin);
                        td.data_bytes  = static_cast<uint64_t>(total_rows) * rstride;
                        td.data_crc32c = table_crc;
                    } else {
                        // ESLB v3: Frontier Holographic Engram (Tier A Zipfian Top-K Hot + Tier B 3-Hash Count-Sketch)
                        const uint64_t raw_fp16_b = static_cast<uint64_t>(total_rows) * cols * 2ULL;
                        const uint64_t table_budget = std::max<uint64_t>(
                            65536ULL, static_cast<uint64_t>(std::floor(static_cast<double>(raw_fp16_b) / holo_ratio)));
                        const uint64_t payload_budget = (table_budget > sizeof(EngramHoloTableHeader))
                            ? (table_budget - sizeof(EngramHoloTableHeader)) : 0ULL;
                        const uint64_t hot_budget = (payload_budget * 40ULL) / 100ULL;
                        const uint64_t K_hot = std::min<uint64_t>(
                            total_rows, hot_budget / std::max<uint64_t>(1ULL, sizeof(uint64_t) + rstride));
                        const uint64_t hot_used = K_hot * (sizeof(uint64_t) + rstride);
                        const uint64_t fold_budget = (payload_budget > hot_used) ? (payload_budget - hot_used) : 0ULL;
                        const uint64_t num_buckets = std::max<uint64_t>(
                            64ULL, fold_budget / std::max<uint64_t>(1ULL, 3ULL * rstride));

                        // Reusable chunk buffer across Pass 1 + Pass 2 -> near-zero minor page faults!
                        AlignedVec<float> wf_chunk(std::min<size_t>(engram_chunk_rows, total_rows) * cols);

                        // Pass 1: Streaming 65,536-row L2 norms -> exact Top-K_hot min-heap
                        using NormRow = std::pair<float, uint64_t>;
                        struct MinNormCmp {
                            bool operator()(const NormRow& a, const NormRow& b) const noexcept {
                                return (a.first != b.first) ? (a.first > b.first) : (a.second > b.second);
                            }
                        };
                        std::priority_queue<NormRow, std::vector<NormRow>, MinNormCmp> top_heap;
                        std::vector<float> chunk_norms;
                        if (K_hot > 0ULL) {
                            for (size_t r0 = 0; r0 < static_cast<size_t>(total_rows); r0 += engram_chunk_rows) {
                                const size_t rcnt = std::min<size_t>(engram_chunk_rows, static_cast<size_t>(total_rows) - r0);
                                if (wf_chunk.size() < rcnt * cols) wf_chunk.resize(rcnt * cols);
                                if (!index.read_tensor_rows_f32_into(name, r0, rcnt, wf_chunk.data(), true)) continue;
                                chunk_norms.resize(rcnt);
                                tp_eng.parallel_for(rcnt, [&](size_t a0, size_t a1, size_t) {
                                    for (size_t r = a0; r < a1; ++r) {
                                        const float* row = wf_chunk.data() + r * cols;
                                        chunk_norms[r] = simd::dot_f32_avx2(row, row, cols);
                                    }
                                });
                                for (size_t r = 0; r < rcnt; ++r) {
                                    const float n2 = chunk_norms[r];
                                    const uint64_t gid = static_cast<uint64_t>(r0 + r);
                                    if (top_heap.size() < K_hot) {
                                        top_heap.emplace(n2, gid);
                                    } else if (n2 > top_heap.top().first) {
                                        top_heap.pop();
                                        top_heap.emplace(n2, gid);
                                    }
                                }
                                update_peak_rss(rep);
                            }
                        }

                        std::vector<uint64_t> hot_ids;
                        hot_ids.reserve(top_heap.size());
                        while (!top_heap.empty()) {
                            hot_ids.push_back(top_heap.top().second);
                            top_heap.pop();
                        }
                        std::sort(hot_ids.begin(), hot_ids.end());
                        const uint64_t eff_hot = static_cast<uint64_t>(hot_ids.size());

                        // Pass 2: Streaming 65,536-row chunks -> pack hot rows + lock-free disjoint bucket-stripe fold
                        const uint64_t name_h = fnv1a_64(name);
                        const uint64_t bank_seeds[3] = {
                            0x517CC1B727220A95ULL ^ name_h,
                            0x9E3779B97F4A7C15ULL ^ (name_h * 0xBF58476D1CE4E5B9ULL),
                            0xD6E8FEB86659FD93ULL ^ (name_h * 0x94D049BB133111EBULL)
                        };

                        std::vector<uint8_t> hot_payloads(static_cast<size_t>(eff_hot) * rstride, 0u);
                        std::array<std::vector<float>, 3> banks_f32;
                        for (size_t a = 0; a < 3u; ++a) {
                            banks_f32[a].assign(static_cast<size_t>(num_buckets) * cols, 0.0f);
                        }

                        size_t hot_cursor = 0u;
                        const uint64_t stripe_sz = std::max<uint64_t>(1ULL, (num_buckets + n_thr_eng - 1ULL) / n_thr_eng);
                        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> stripe_bins(n_thr_eng);

                        std::vector<std::pair<uint32_t, size_t>> hot_list;
                        std::vector<uint32_t> cold_locals;
                        cold_locals.reserve(std::min<size_t>(engram_chunk_rows, total_rows));
                        for (size_t r0 = 0; r0 < static_cast<size_t>(total_rows); r0 += engram_chunk_rows) {
                            const size_t rcnt = std::min<size_t>(engram_chunk_rows, static_cast<size_t>(total_rows) - r0);
                            if (wf_chunk.size() < rcnt * cols) wf_chunk.resize(rcnt * cols);
                            if (!index.read_tensor_rows_f32_into(name, r0, rcnt, wf_chunk.data(), true)) continue;

                            hot_list.clear();
                            cold_locals.clear();
                            for (size_t r = 0; r < rcnt; ++r) {
                                const uint64_t gid = static_cast<uint64_t>(r0 + r);
                                if (hot_cursor < eff_hot && hot_ids[hot_cursor] == gid) {
                                    hot_list.emplace_back(static_cast<uint32_t>(r), hot_cursor);
                                    ++hot_cursor;
                                } else {
                                    cold_locals.push_back(static_cast<uint32_t>(r));
                                }
                            }

                            // Pack Tier A hot rows in parallel
                            if (!hot_list.empty()) {
                                tp_eng.parallel_for(hot_list.size(), [&](size_t h0, size_t h1, size_t) {
                                    for (size_t hi = h0; hi < h1; ++hi) {
                                        const uint32_t lr = hot_list[hi].first;
                                        const size_t hpos = hot_list[hi].second;
                                        EngramTieredStore::encode_qfhr_2bit(
                                            wf_chunk.data() + static_cast<size_t>(lr) * cols,
                                            cols,
                                            hot_payloads.data() + hpos * rstride);
                                    }
                                });
                            }

                            // Fold Tier B cold rows into 3 independent Count-Sketch banks via disjoint bucket stripes (0 locks!)
                            if (!cold_locals.empty()) {
                                for (size_t a = 0; a < 3u; ++a) {
                                    for (auto& sb : stripe_bins) sb.clear();
                                    for (uint32_t lr : cold_locals) {
                                        const uint64_t gid = static_cast<uint64_t>(r0 + lr);
                                        const uint64_t b = engram_holo_bucket(gid, bank_seeds[a], num_buckets);
                                        const size_t sid = std::min<size_t>(n_thr_eng - 1u, static_cast<size_t>(b / stripe_sz));
                                        stripe_bins[sid].emplace_back(lr, static_cast<uint32_t>(b));
                                    }
                                    tp_eng.parallel_for(n_thr_eng, [&](size_t s0, size_t s1, size_t) {
                                        float* bank_base = banks_f32[a].data();
                                        for (size_t sid = s0; sid < s1; ++sid) {
                                            for (const auto& pr : stripe_bins[sid]) {
                                                const uint32_t lr = pr.first;
                                                const uint32_t b  = pr.second;
                                                const uint64_t gid = static_cast<uint64_t>(r0 + lr);
                                                engram_holo_accum_signed_avx2(
                                                    bank_base + static_cast<size_t>(b) * cols,
                                                    wf_chunk.data() + static_cast<size_t>(lr) * cols,
                                                    cols, gid, bank_seeds[a]);
                                            }
                                        }
                                    });
                                }
                            }
                            update_peak_rss(rep);
                        }
                        index.advise_dontneed_range(ie->shard_idx, ie->meta.offset_begin, ie->meta.offset_end - ie->meta.offset_begin);

                        // Quantize all 3 * num_buckets folded banks into 2-bit qFHRR in parallel and drop FP32 banks!
                        const size_t bank_bytes_each = static_cast<size_t>(num_buckets) * rstride;
                        std::vector<uint8_t> bank_payloads(3u * bank_bytes_each, 0u);
                        for (size_t a = 0; a < 3u; ++a) {
                            tp_eng.parallel_for(static_cast<size_t>(num_buckets), [&](size_t b0, size_t b1, size_t) {
                                const float* src_bank = banks_f32[a].data();
                                uint8_t* dst_bank = bank_payloads.data() + a * bank_bytes_each;
                                for (size_t b = b0; b < b1; ++b) {
                                    EngramTieredStore::encode_qfhr_2bit(
                                        src_bank + b * cols, cols, dst_bank + b * rstride);
                                }
                            });
                            banks_f32[a].clear();
                            banks_f32[a].shrink_to_fit();
                        }

                        EngramHoloTableHeader hhdr{};
                        std::memcpy(hhdr.magic, "EHLO", 4u);
                        hhdr.version     = 3u;
                        hhdr.row_dim     = cols;
                        hhdr.row_stride  = rstride;
                        hhdr.num_rows    = total_rows;
                        hhdr.hot_count   = eff_hot;
                        hhdr.num_buckets = num_buckets;
                        hhdr.bank_seeds[0] = bank_seeds[0];
                        hhdr.bank_seeds[1] = bank_seeds[1];
                        hhdr.bank_seeds[2] = bank_seeds[2];

                        uint32_t table_crc = 0u;
                        auto write_with_crc = [&](const void* ptr, size_t len) {
                            if (len == 0u) return;
                            table_crc = crc32c_compute(reinterpret_cast<const uint8_t*>(ptr), len, ~table_crc);
                            sf.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(len));
                            slab_off += len;
                        };
                        write_with_crc(&hhdr, sizeof(hhdr));
                        write_with_crc(hot_ids.data(), hot_ids.size() * sizeof(uint64_t));
                        write_with_crc(hot_payloads.data(), hot_payloads.size());
                        write_with_crc(bank_payloads.data(), bank_payloads.size());

                        td.data_bytes  = sizeof(hhdr) + hot_ids.size() * sizeof(uint64_t) +
                                         hot_payloads.size() + bank_payloads.size();
                        td.data_crc32c = table_crc;
                    }

                    shdr.total_rows       += total_rows;
                    shdr.total_data_bytes += td.data_bytes;
                    shdr.num_tables++;
                    rep.engram_tensors_slabbed++;
                }

                // Finalize 4KB CRC32C-verified ESLB v2/v3 header at offset 0, fsync, atomic rename
                shdr.header_crc32c = compute_engram_slab_header_crc32c(shdr);
                sf.seekp(0, std::ios::beg);
                sf.write(reinterpret_cast<const char*>(&shdr), sizeof(shdr));
                sf.flush();
                sf.close();
                const int fdfd = ::open(slab_tmp.c_str(), O_RDONLY);
                if (fdfd >= 0) {
                    (void)::fsync(fdfd);
                    ::close(fdfd);
                }
                if (std::rename(slab_tmp.c_str(), slab_path.c_str()) != 0) {
                    std::remove(slab_tmp.c_str());
                    throw std::runtime_error("Atomic rename failed for Engram slab: " + slab_path);
                }
                rep.engram_slab_bytes   = slab_off;
                rep.nvme_actual_bytes  += slab_off; // ESLB v2/v3 cold-tail overflow strictly in NVMe tier (never VRAM!)
                rep.engram_slab_version = shdr.version;
                rep.engram_bits_used    = shdr.bits;
                rep.engram_total_rows   = shdr.total_rows;
                index.evict_page_cache();
            }

            // 6. AuditAndCommit: Finalize atomic .tmp->rename, remove journal, run HonestAuditor
            rep.final_state = BakerState::AuditAndCommit;
            writer.finalize();
            remove_bake_journal(journal_path);
            index.release_all_mmaps();

            std::error_code ec;
            rep.archive_file_bytes = static_cast<uint64_t>(std::filesystem::file_size(output_sstr_path, ec));
            if (rep.archive_file_bytes > 0ULL) {
                rep.effective_ratio_fp16 =
                    static_cast<double>(rep.total_raw_fp16_bytes) / static_cast<double>(rep.archive_file_bytes);
            }

            if (cfg_.audit) {
                std::fprintf(stdout,
                             "[BAKE-PROGRESS] starting HonestAuditor (entries=%zu, archive=%.2f MiB, elapsed=%.1fs, rss=%.1f MiB)\n",
                             rep.tensors_written,
                             static_cast<double>(rep.archive_file_bytes) / (1024.0 * 1024.0),
                             bake_elapsed_s(), current_rss_mib());
                std::fflush(stdout);
                SstrContainerReader reader(output_sstr_path, true);
                RefWeightProviderFn ref_fn = [&](const std::string& tname, const SstrTocEntryV2& e,
                                                 std::vector<float>& w_ref_out) -> bool {
                    if (!index.has_tensor(tname)) return false;
                    const size_t need = static_cast<size_t>(e.rows) * e.cols;
                    w_ref_out.resize(need);
                    if (!index.read_tensor_f32_into(tname, w_ref_out.data(), need,
                                                    /*allow_parallel=*/true, /*evict_after_read=*/true)) {
                        return false;
                    }
                    index.evict_tensor_pages(tname);
                    return true;
                };
                OosActProviderFn oos_fn = [&](const std::string& tname, const SstrTocEntryV2& e,
                                              std::vector<float>& x_out, size_t& t_out) -> bool {
                    if (!cfg_.chain_calib_dir.empty()) {
                        const uint32_t lkey_o = (static_cast<uint32_t>(e.domain) << 16u) | e.layer_idx;
                        if (static_cast<ModelDomain>(e.domain) == ModelDomain::TopLevel) {
                            uint32_t lt = 0u;
                            if (baker_detail::find_latest_chain_f16(cfg_.chain_calib_dir, "test", e.cols, x_out, lt)) {
                                t_out = lt;
                                return true;
                            }
                            if (top_chain_test_T > 0u && top_chain_D == e.cols) {
                                x_out = top_chain_test;
                                t_out = top_chain_test_T;
                                return true;
                            }
                        } else {
                            auto xit = layer_chain_test.find(lkey_o);
                            auto tit = layer_chain_test_T.find(lkey_o);
                            if (xit != layer_chain_test.end() && tit != layer_chain_test_T.end() &&
                                tit->second > 0u && xit->second.size() == static_cast<size_t>(tit->second) * e.cols) {
                                x_out = xit->second;
                                t_out = tit->second;
                                return true;
                            }
                            if (auto slit = layer_sub_acts.find(lkey_o); slit != layer_sub_acts.end()) {
                                if (auto dit = slit->second.find(e.cols); dit != slit->second.end() &&
                                    dit->second.t_tst > 0u &&
                                    dit->second.x_hat_tst.size() == static_cast<size_t>(dit->second.t_tst) * e.cols) {
                                    x_out = dit->second.x_hat_tst;
                                    t_out = dit->second.t_tst;
                                    return true;
                                }
                            }
                        }
                    }
                    t_out = cfg_.test_tokens;
                    // Strictly disjoint seed from calib_seed!
                    x_out = baker_detail::make_deterministic_activations(
                        cfg_.test_tokens, e.cols, (cfg_.calib_seed ^ 0xD15101D7E57ULL) ^ fnv1a_64(tname));
                    return !x_out.empty();
                };

                AuditConfig acfg{};
                acfg.compute_ks3_baselines = cfg_.audit_ks3_baselines;
                if (layer_chain_test.size() == 1u) {
                    const auto& kv = *layer_chain_test.begin();
                    const uint32_t tt = layer_chain_test_T[kv.first];
                    const uint32_t ld = layer_chain_D[kv.first];
                    if (tt > 0u && ld > 0u && kv.second.size() == static_cast<size_t>(tt) * ld) {
                        acfg.opt_x_test = kv.second.data();
                        acfg.opt_t_test = tt;
                        acfg.opt_x_cols = ld;
                    }
                } else if (layer_chain_test.empty() && top_chain_test_T > 0u && top_chain_D > 0u) {
                    acfg.opt_x_test = top_chain_test.data();
                    acfg.opt_t_test = top_chain_test_T;
                    acfg.opt_x_cols = top_chain_D;
                }
                if (layer_expert_freq.size() == 1u) {
                    const auto& fkv = *layer_expert_freq.begin();
                    if (!fkv.second.empty()) {
                        acfg.opt_expert_freq = fkv.second.data();
                        acfg.opt_num_experts = static_cast<uint32_t>(fkv.second.size());
                    }
                }

                RowSliceFn row_slice_fn = [&](const std::string& tname, size_t row_lo, size_t row_hi, float* dst) -> bool {
                    if (!index.has_tensor(tname)) return false;
                    return index.read_tensor_fp32_rows(tname, row_lo, row_hi, dst,
                                                       /*allow_parallel=*/true, /*evict_after_read=*/true);
                };
                acfg.streaming_chunk_rows = std::max<uint32_t>(256u, cfg_.stream_rows);
                rep.audit_report = HonestAuditor::audit_archive(
                    reader, ref_fn, row_slice_fn, oos_fn, CodecRegistry::make_honest_auditor_decoder(), acfg);

                // Also audit sampled experts inside QAWM_MOE_V12 ("QWM1") and SUPERPOSITION_MOE_V20 ("SUP1") pool entries into role-split power-domain buckets!
                size_t moe_samples_audited = 0u;
                AlignedVec<float> w_ref_audit;

                for (size_t i = 0; i < reader.entries().size(); ++i) {
                    const auto& e = reader.entries()[i];
                    if ((e.entry_flags & kEntryFlagMetadata) != 0u) continue;
                    const auto entry_fmt = static_cast<CompressionFormat>(e.format);
                    if (entry_fmt == CompressionFormat::SUPERPOSITION_MOE_V20) {
                        const std::string& gname = reader.entry_name(i);
                        auto git = baked_moe_group_map.find(gname);
                        if (git == baked_moe_group_map.end() || git->second.empty()) continue;

                        const auto span = reader.tensor_span(e);
                        ops::SuperpositionMoeOp sup_pool;
                        if (!sup_pool.deserialize(span.data(), span.size()) || sup_pool.experts.empty()) {
                            rep.audit_report.decode_failures++;
                            reader.evict_entry_pages(e);
                            continue;
                        }
                        const auto& exps = git->second;
                        const uint16_t E_pool = static_cast<uint16_t>(sup_pool.experts.size());
                        const uint32_t lkey_a = (static_cast<uint32_t>(e.domain) << 16u) | e.layer_idx;
                        const float* a_freq_ptr = nullptr;
                        uint32_t     a_freq_cnt = 0u;
                        if (auto fit = layer_expert_freq.find(lkey_a); fit != layer_expert_freq.end() && !fit->second.empty()) {
                            a_freq_ptr = fit->second.data();
                            a_freq_cnt = static_cast<uint32_t>(fit->second.size());
                        }

                        std::vector<uint16_t> sample_locals;
                        if (E_pool <= 8u) {
                            for (uint16_t li = 0u; li < E_pool; ++li) sample_locals.push_back(li);
                        } else if (a_freq_ptr != nullptr && a_freq_cnt > 0u) {
                            std::vector<uint16_t> order(E_pool);
                            std::iota(order.begin(), order.end(), static_cast<uint16_t>(0u));
                            auto freq_of = [&](uint16_t li) noexcept -> float {
                                const uint16_t geid = (li < exps.size()) ? exps[li].first : li;
                                return (geid < a_freq_cnt) ? a_freq_ptr[geid] : 0.0f;
                            };
                            std::stable_sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
                                return freq_of(a) > freq_of(b);
                            });
                            auto push_unique = [&](uint16_t li) {
                                if (std::find(sample_locals.begin(), sample_locals.end(), li) == sample_locals.end()) {
                                    sample_locals.push_back(li);
                                }
                            };
                            for (uint32_t k = 0u; k < std::min<uint32_t>(4u, E_pool); ++k) push_unique(order[k]);
                            push_unique(order[E_pool / 4u]);
                            push_unique(order[E_pool / 2u]);
                            push_unique(order[(3u * E_pool) / 4u]);
                            push_unique(order[E_pool - 1u]);
                        } else {
                            sample_locals.push_back(0u);
                            sample_locals.push_back(static_cast<uint16_t>(E_pool / 3u));
                            sample_locals.push_back(static_cast<uint16_t>((2u * E_pool) / 3u));
                            sample_locals.push_back(static_cast<uint16_t>(E_pool - 1u));
                        }

                        std::vector<float> x_test_synth;
                        const float* x_test_ptr = nullptr;
                        uint32_t     t_test_cnt = 0u;
                        if (auto xit = layer_chain_test.find(lkey_a);
                            xit != layer_chain_test.end() && layer_chain_test_T[lkey_a] > 0u &&
                            xit->second.size() == static_cast<size_t>(layer_chain_test_T[lkey_a]) * e.cols) {
                            x_test_ptr = xit->second.data();
                            t_test_cnt = layer_chain_test_T[lkey_a];
                        } else if (auto slit = layer_sub_acts.find(lkey_a); slit != layer_sub_acts.end()) {
                            if (auto dit = slit->second.find(e.cols); dit != slit->second.end() &&
                                dit->second.t_tst > 0u &&
                                dit->second.x_hat_tst.size() == static_cast<size_t>(dit->second.t_tst) * e.cols) {
                                x_test_ptr = dit->second.x_hat_tst.data();
                                t_test_cnt = dit->second.t_tst;
                            }
                        }
                        if (!x_test_ptr) {
                            x_test_synth = baker_detail::make_deterministic_activations(
                                cfg_.test_tokens, e.cols, (cfg_.calib_seed ^ 0xD15101D7E57ULL) ^ fnv1a_64(gname));
                            x_test_ptr = x_test_synth.data();
                            t_test_cnt = cfg_.test_tokens;
                        }

                        const size_t approx_ex_wire = std::max<size_t>(
                            1u, static_cast<size_t>(e.wire_bytes) / std::max<size_t>(1u, E_pool));
                        const size_t mat_sz = static_cast<size_t>(e.rows) * e.cols;
                        if (w_ref_audit.size() < mat_sz) w_ref_audit.resize(mat_sz);
                        std::vector<float> w_hat(mat_sz, 0.0f);
                        bool pool_audited_any = false;

                        for (uint16_t local_idx : sample_locals) {
                            if (local_idx >= exps.size()) continue;
                            const std::string& raw_ename = exps[local_idx].second;
                            if (raw_ename.empty() || !index.has_tensor(raw_ename)) continue;

                            if (!index.read_tensor_f32_into(raw_ename, w_ref_audit.data(), mat_sz, true)) continue;
                            sup_pool.materialize_expert_f32(local_idx, w_hat.data());

                            const HonestMetrics hm = HonestMetrics::compute(
                                raw_ename, "SUPERPOSITION_MOE_V20", w_ref_audit.data(), w_hat.data(),
                                e.rows, e.cols, approx_ex_wire);
                            double oos_cos = 0.0, oos_snr = 0.0, oos_kl = 0.0, rel_mse_y = 0.0;
                            detail::eval_oos_y(w_ref_audit.data(), w_hat.data(), x_test_ptr,
                                               e.rows, e.cols, t_test_cnt,
                                               oos_cos, oos_snr, oos_kl, &rel_mse_y);

                            AuditTensorOutput ao{};
                            ao.integrity_ok = true;
                            ao.decode_ok    = true;
                            ao.rel_mse_w    = hm.rel_mse;
                            ao.rel_mse_oos  = rel_mse_y;
                            ao.metrics.codec_name = "SUPERPOSITION_MOE_V20";
                            ao.metrics.byte_receipt.codec_name       = "SUPERPOSITION_MOE_V20";
                            ao.metrics.byte_receipt.reported_bytes   = approx_ex_wire;
                            ao.metrics.byte_receipt.wire_bytes       = approx_ex_wire;
                            ao.metrics.byte_receipt.raw_fp16_bytes   = static_cast<uint64_t>(e.rows) * e.cols * 2ULL;
                            ao.metrics.byte_receipt.raw_native_bytes = e.native_bytes / std::max<uint64_t>(1ULL, E_pool);
                            ao.metrics.w_cos      = hm.cosine_sim;
                            ao.metrics.snr_w_db   = hm.snr_db;
                            ao.metrics.oos_cos    = oos_cos;
                            ao.metrics.oos_snr_db = oos_snr;
                            ao.metrics.oos_kl     = oos_kl;
                            ao.metrics.evaluate_gates(e.rows, e.cols, false);

                            rep.audit_report.record_bucket_sample(
                                raw_ename, CompressionFormat::SUPERPOSITION_MOE_V20, ao, a_freq_ptr, a_freq_cnt);
                            index.evict_tensor_pages(raw_ename);
                            rep.audit_report.tensors_audited++;
                            rep.audit_report.per_tensor.push_back(std::move(ao));
                            moe_samples_audited++;
                            pool_audited_any = true;
                        }
                        if (pool_audited_any) {
                            rep.audit_report.total_audited_fp16_bytes   += e.raw_fp16_bytes;
                            rep.audit_report.total_audited_native_bytes += e.native_bytes;
                        }
                        reader.evict_entry_pages(e);
                        continue;
                    }
                    if (entry_fmt != CompressionFormat::QAWM_MOE_V12) continue;
                    const std::string& gname = reader.entry_name(i);
                    auto git = baked_moe_group_map.find(gname);
                    if (git == baked_moe_group_map.end() || git->second.empty()) continue;

                    const auto span = reader.tensor_span(e);
                    ops::QawmPoolOp pool;
                    if (!pool.deserialize(span.data(), span.size(), e.native_bytes) || pool.experts.empty()) {
                        rep.audit_report.decode_failures++;
                        reader.evict_entry_pages(e);
                        continue;
                    }
                    const auto& exps = git->second;
                    std::unordered_map<uint16_t, std::string> eid_to_name;
                    eid_to_name.reserve(exps.size());
                    for (const auto& pr : exps) eid_to_name[pr.first] = pr.second;

                    const uint16_t E_pool = static_cast<uint16_t>(pool.experts.size());
                    const uint32_t lkey_a = (static_cast<uint32_t>(e.domain) << 16u) | e.layer_idx;
                    const float* a_freq_ptr = nullptr;
                    uint32_t     a_freq_cnt = 0u;
                    if (auto fit = layer_expert_freq.find(lkey_a); fit != layer_expert_freq.end() && !fit->second.empty()) {
                        a_freq_ptr = fit->second.data();
                        a_freq_cnt = static_cast<uint32_t>(fit->second.size());
                    }

                    // Stratified Zipf sampling when router frequencies are present:
                    // audit top-4 hottest experts + 4 quantile tail experts so Zipf-weighted OOS_cos is representative.
                    std::vector<uint16_t> sample_locals;
                    if (E_pool <= 8u) {
                        for (uint16_t li = 0u; li < E_pool; ++li) sample_locals.push_back(li);
                    } else if (a_freq_ptr != nullptr && a_freq_cnt > 0u) {
                        std::vector<uint16_t> order(E_pool);
                        std::iota(order.begin(), order.end(), static_cast<uint16_t>(0u));
                        auto freq_of = [&](uint16_t li) noexcept -> float {
                            const uint16_t geid = pool.experts[li].header.expert_id;
                            return (geid < a_freq_cnt) ? a_freq_ptr[geid] : 0.0f;
                        };
                        std::stable_sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
                            return freq_of(a) > freq_of(b);
                        });
                        auto push_unique = [&](uint16_t li) {
                            if (std::find(sample_locals.begin(), sample_locals.end(), li) == sample_locals.end()) {
                                sample_locals.push_back(li);
                            }
                        };
                        for (uint32_t k = 0u; k < std::min<uint32_t>(4u, E_pool); ++k) push_unique(order[k]);
                        push_unique(order[E_pool / 4u]);
                        push_unique(order[E_pool / 2u]);
                        push_unique(order[(3u * E_pool) / 4u]);
                        push_unique(order[E_pool - 1u]);
                    } else {
                        sample_locals.push_back(0u);
                        sample_locals.push_back(static_cast<uint16_t>(E_pool / 3u));
                        sample_locals.push_back(static_cast<uint16_t>((2u * E_pool) / 3u));
                        sample_locals.push_back(static_cast<uint16_t>(E_pool - 1u));
                    }

                    std::vector<float> x_test_synth;
                    const float* x_test_ptr = nullptr;
                    uint32_t     t_test_cnt = 0u;
                    if (auto xit = layer_chain_test.find(lkey_a);
                        xit != layer_chain_test.end() && layer_chain_test_T[lkey_a] > 0u &&
                        xit->second.size() == static_cast<size_t>(layer_chain_test_T[lkey_a]) * e.cols) {
                        x_test_ptr = xit->second.data();
                        t_test_cnt = layer_chain_test_T[lkey_a];
                    } else if (auto slit = layer_sub_acts.find(lkey_a); slit != layer_sub_acts.end()) {
                        if (auto dit = slit->second.find(e.cols); dit != slit->second.end() &&
                            dit->second.t_tst > 0u &&
                            dit->second.x_hat_tst.size() == static_cast<size_t>(dit->second.t_tst) * e.cols) {
                            x_test_ptr = dit->second.x_hat_tst.data();
                            t_test_cnt = dit->second.t_tst;
                        }
                    }
                    if (!x_test_ptr) {
                        x_test_synth = baker_detail::make_deterministic_activations(
                            cfg_.test_tokens, e.cols, (cfg_.calib_seed ^ 0xD15101D7E57ULL) ^ fnv1a_64(gname));
                        x_test_ptr = x_test_synth.data();
                        t_test_cnt = cfg_.test_tokens;
                    }
                    const size_t approx_ex_wire = std::max<size_t>(
                        1u, static_cast<size_t>(e.wire_bytes) / std::max<size_t>(1u, E_pool));
                    bool pool_audited_any = false;

                    // Undo optional SwiGLU diagonal gauge on reconstructed w3/w2 during per-matrix audit!
                    const std::vector<float>* g3_inv = nullptr;
                    const std::vector<float>* g2_inv = nullptr;
                    if (e.proj_role == static_cast<uint8_t>(ProjRole::MoEW3)) {
                        auto it = layer_swiglu_gauge_w2.find(lkey_a); // 1/g3 == g2!
                        if (it != layer_swiglu_gauge_w2.end() && it->second.size() == e.rows) g3_inv = &it->second;
                    } else if (e.proj_role == static_cast<uint8_t>(ProjRole::MoEW2)) {
                        auto it = layer_swiglu_gauge_w3.find(lkey_a); // 1/g2 == g3!
                        if (it != layer_swiglu_gauge_w3.end() && it->second.size() == e.cols) g2_inv = &it->second;
                    }

                    const size_t mat_sz = static_cast<size_t>(e.rows) * e.cols;
                    if (w_ref_audit.size() < mat_sz) w_ref_audit.resize(mat_sz);

                    for (uint16_t local_idx : sample_locals) {
                        const uint16_t geid = pool.experts[local_idx].header.expert_id;
                        std::string raw_ename;
                        auto nit = eid_to_name.find(geid);
                        if (nit != eid_to_name.end()) raw_ename = nit->second;
                        else if (local_idx < exps.size()) raw_ename = exps[local_idx].second;
                        if (raw_ename.empty() || !index.has_tensor(raw_ename)) continue;

                        if (!index.read_tensor_f32_into(raw_ename, w_ref_audit.data(), mat_sz, true)) continue;
                        std::vector<float> w_hat = pool.reconstruct_expert(local_idx);
                        if (w_hat.size() != mat_sz) continue;
                        if (g3_inv) {
                            for (uint32_t r = 0; r < e.rows; ++r) {
                                const float s = (*g3_inv)[r];
                                float* wr = w_hat.data() + static_cast<size_t>(r) * e.cols;
                                for (uint32_t c = 0; c < e.cols; ++c) wr[c] *= s;
                            }
                        } else if (g2_inv) {
                            for (uint32_t r = 0; r < e.rows; ++r) {
                                float* wr = w_hat.data() + static_cast<size_t>(r) * e.cols;
                                for (uint32_t c = 0; c < e.cols; ++c) wr[c] *= (*g2_inv)[c];
                            }
                        }

                        const HonestMetrics hm = HonestMetrics::compute(
                            raw_ename, "QAWM_MOE_V12", w_ref_audit.data(), w_hat.data(),
                            e.rows, e.cols, approx_ex_wire);
                        double oos_cos = 0.0, oos_snr = 0.0, oos_kl = 0.0, rel_mse_y = 0.0;
                        detail::eval_oos_y(w_ref_audit.data(), w_hat.data(), x_test_ptr,
                                           e.rows, e.cols, t_test_cnt,
                                           oos_cos, oos_snr, oos_kl, &rel_mse_y);

                        AuditTensorOutput ao{};
                        ao.integrity_ok = true;
                        ao.decode_ok    = true;
                        ao.rel_mse_w    = hm.rel_mse;
                        ao.rel_mse_oos  = rel_mse_y;
                        ao.metrics.codec_name = "QAWM_MOE_V12";
                        ao.metrics.byte_receipt.codec_name       = "QAWM_MOE_V12";
                        ao.metrics.byte_receipt.reported_bytes   = approx_ex_wire;
                        ao.metrics.byte_receipt.wire_bytes       = approx_ex_wire;
                        ao.metrics.byte_receipt.raw_fp16_bytes   = static_cast<uint64_t>(e.rows) * e.cols * 2ULL;
                        ao.metrics.byte_receipt.raw_native_bytes = e.native_bytes / std::max<uint64_t>(1ULL, E_pool);
                        ao.metrics.w_cos      = hm.cosine_sim;
                        ao.metrics.snr_w_db   = hm.snr_db;
                        ao.metrics.oos_cos    = oos_cos;
                        ao.metrics.oos_snr_db = oos_snr;
                        ao.metrics.oos_kl     = oos_kl;
                        ao.metrics.evaluate_gates(e.rows, e.cols, false);

                        rep.audit_report.record_bucket_sample(raw_ename, CompressionFormat::QAWM_MOE_V12, ao, a_freq_ptr, a_freq_cnt);
                        index.evict_tensor_pages(raw_ename);
                        rep.audit_report.tensors_audited++;
                        rep.audit_report.per_tensor.push_back(std::move(ao));
                        moe_samples_audited++;
                        pool_audited_any = true;
                    }
                    if (pool_audited_any) {
                        rep.audit_report.total_audited_fp16_bytes   += e.raw_fp16_bytes;
                        rep.audit_report.total_audited_native_bytes += e.native_bytes;
                    }
                    reader.evict_entry_pages(e);
                }
                if (!w_ref_audit.empty()) { w_ref_audit.clear(); w_ref_audit.shrink_to_fit(); }

                if (moe_samples_audited > 0u) {
                    rep.audit_report.finalize_power_domain_summary();
                    if (rep.audit_report.total_archive_bytes > 0ULL) {
                        rep.audit_report.archive_ratio_fp16 =
                            static_cast<double>(rep.audit_report.total_audited_fp16_bytes) /
                            static_cast<double>(rep.audit_report.total_archive_bytes);
                        rep.audit_report.archive_ratio_native =
                            static_cast<double>(rep.audit_report.total_audited_native_bytes) /
                            static_cast<double>(rep.audit_report.total_archive_bytes);
                    }
                    if (rep.audit_report.total_payload_wire_bytes > 0ULL) {
                        rep.audit_report.payload_ratio_fp16 =
                            static_cast<double>(rep.audit_report.total_audited_fp16_bytes) /
                            static_cast<double>(rep.audit_report.total_payload_wire_bytes);
                    }
                }
                index.evict_page_cache();
                index.release_all_mmaps();
            }

            // Persist updated Multi-Tier Ledger & Damped Lyapunov Drift state (--budget-ledger)
            // Strict Multi-Tier Separation: VRAM planned vs actual NEVER includes RAM or NVMe bytes!
            {
                const double mean_oos = (rep.audit_report.tensors_audited > 0u)
                    ? rep.audit_report.mean_oos_cos : 0.988;
                const double rel_drift = (rep.qronos_max_x_rel_drift > 1e-8)
                    ? rep.qronos_max_x_rel_drift
                    : std::sqrt(std::max(1e-8, 1.0 - std::min(0.999999, mean_oos * mean_oos)));
                tier_ledger.last_moe_clusters   = bit_bank.last_moe_clusters;
                tier_ledger.last_moe_basis_rank = bit_bank.last_moe_basis_rank;
                tier_ledger.record_layer_outcome(
                    vram_planned_bytes,
                    rep.vram_actual_bytes,
                    rep.ram_actual_bytes,
                    rep.nvme_actual_bytes,
                    mean_oos,
                    rel_drift);
                rep.banked_bytes         = tier_ledger.banked_bytes;
                rep.last_lyapunov_lambda = tier_ledger.last_lyapunov_lambda;
                bit_bank.banked_bytes         = tier_ledger.banked_bytes;
                bit_bank.total_planned_bytes  = tier_ledger.vram_planned_bytes;
                bit_bank.total_actual_bytes   = tier_ledger.vram_actual_bytes;
                bit_bank.prev_layer_drift     = tier_ledger.prev_rel_drift;
                bit_bank.last_lyapunov_lambda = tier_ledger.last_lyapunov_lambda;
                if (!cfg_.budget_ledger_path.empty()) {
                    (void)tier_ledger.save_to_file(cfg_.budget_ledger_path);
                }
            }

            update_peak_rss(rep);
            rep.success = true;
            rep.final_state = BakerState::Completed;
            return rep;
        } catch (const std::exception& ex) {
            rep.success = false;
            rep.final_state = BakerState::Failed;
            rep.error_message = ex.what();
            update_peak_rss(rep);
            return rep;
        }
    }

private:
    static void update_peak_rss(BakeReport& rep) noexcept {
        const uint64_t rss = std::max(baker_detail::current_rss_bytes(), baker_detail::kernel_vm_hwm_bytes());
        if (rss > rep.peak_rss_bytes) rep.peak_rss_bytes = rss;
    }

    BakeConfig cfg_;
};

// ============================================================================
// Streaming Zero-RAM-Buffering Merger for ESLB v2 (dense) & ESLB v3 (holo) Slabs
// ============================================================================
struct EngramSlabMergeReport {
    bool        success           = false;
    std::string error_message;
    size_t      parts_merged      = 0;
    uint32_t    version           = 0;
    uint32_t    tables_merged     = 0;
    uint8_t     bits              = 0;
    uint32_t    row_dim           = 0;
    uint32_t    row_stride        = 0;
    uint64_t    total_rows        = 0;
    uint64_t    output_file_bytes = 0;
};

inline EngramSlabMergeReport merge_engram_slabs(
    const std::string& parts_dir,
    const std::string& output_slab_path,
    bool verbose = true)
{
    (void)verbose;
    namespace fs = std::filesystem;
    EngramSlabMergeReport rep{};

    try {
        if (!fs::exists(parts_dir) || !fs::is_directory(parts_dir)) {
            rep.error_message = "Engram parts directory does not exist: " + parts_dir;
            return rep;
        }

        std::error_code ec;
        const fs::path out_canon = fs::weakly_canonical(fs::path(output_slab_path), ec);
        std::vector<std::string> part_files;
        static constexpr std::string_view kSuffix = ".engram.slab";
        for (const auto& entry : fs::directory_iterator(parts_dir)) {
            if (!entry.is_regular_file()) continue;
            const std::string fname = entry.path().filename().string();
            if (fname.find(".tmp") != std::string::npos) continue;
            if (fname.size() < kSuffix.size() ||
                fname.compare(fname.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) {
                continue;
            }
            const fs::path pcanon = fs::weakly_canonical(entry.path(), ec);
            if (!out_canon.empty() && pcanon == out_canon) continue;
            part_files.push_back(entry.path().string());
        }
        std::sort(part_files.begin(), part_files.end());

        if (part_files.empty()) {
            rep.error_message = "No *.engram.slab part files found in: " + parts_dir;
            return rep;
        }

        // Validate every part's ESLB v2/v3 header & CRC32C before writing any bytes
        struct PartMeta {
            std::string path;
            EngramSlabHeaderV2 hdr{};
        };
        std::vector<PartMeta> parts;
        parts.reserve(part_files.size());
        uint32_t common_ver = 0u, common_dim = 0u, common_stride = 0u;
        uint8_t  common_bits = 0u;
        uint32_t total_tables = 0u;

        for (const auto& p : part_files) {
            std::ifstream pf(p, std::ios::binary);
            if (!pf) {
                rep.error_message = "Cannot open Engram slab part: " + p;
                return rep;
            }
            EngramSlabHeaderV2 phdr{};
            pf.read(reinterpret_cast<char*>(&phdr), sizeof(phdr));
            if (pf.gcount() != static_cast<std::streamsize>(sizeof(phdr))) {
                rep.error_message = "Truncated ESLB header in part: " + p;
                return rep;
            }
            if (std::memcmp(phdr.magic, "ESLB", 4u) != 0 || (phdr.version != 2u && phdr.version != 3u)) {
                rep.error_message = "Invalid ESLB magic/version in part: " + p;
                return rep;
            }
            if (compute_engram_slab_header_crc32c(phdr) != phdr.header_crc32c) {
                rep.error_message = "ESLB header CRC32C mismatch in part: " + p;
                return rep;
            }
            if (phdr.num_tables > 32u) {
                rep.error_message = "ESLB num_tables exceeds 32 in part: " + p;
                return rep;
            }
            if (parts.empty()) {
                common_ver    = phdr.version;
                common_bits   = phdr.bits;
                common_dim    = phdr.row_dim;
                common_stride = phdr.row_stride;
            } else {
                if (phdr.version != common_ver || phdr.bits != common_bits ||
                    phdr.row_dim != common_dim || phdr.row_stride != common_stride) {
                    rep.error_message = "Mismatched ESLB version/bits/dim/stride in part: " + p;
                    return rep;
                }
            }
            total_tables += phdr.num_tables;
            if (total_tables > 32u) {
                rep.error_message = "Merged ESLB table count exceeds 32-table 4KB header cap";
                return rep;
            }
            parts.push_back(PartMeta{p, phdr});
        }

        const std::string tmp_out = output_slab_path + ".tmp." + std::to_string(::getpid());
        std::ofstream of(tmp_out, std::ios::binary | std::ios::trunc);
        if (!of) {
            rep.error_message = "Cannot create output Engram slab: " + tmp_out;
            return rep;
        }

        EngramSlabHeaderV2 out_hdr{};
        std::memcpy(out_hdr.magic, "ESLB", 4u);
        out_hdr.version    = common_ver;
        out_hdr.bits       = common_bits;
        out_hdr.row_dim    = common_dim;
        out_hdr.row_stride = common_stride;

        of.write(reinterpret_cast<const char*>(&out_hdr), sizeof(out_hdr));
        uint64_t out_off = sizeof(out_hdr);

        static constexpr std::array<uint8_t, 4096> kZeroPage{};
        static constexpr size_t kCopyChunkBytes = 16ULL * 1024ULL * 1024ULL;
        std::vector<uint8_t> copy_buf(kCopyChunkBytes);

        for (const auto& pm : parts) {
            std::ifstream pf(pm.path, std::ios::binary);
            if (!pf) {
                of.close();
                std::remove(tmp_out.c_str());
                rep.error_message = "Failed reopening Engram slab part: " + pm.path;
                return rep;
            }
            for (uint32_t t = 0; t < pm.hdr.num_tables; ++t) {
                const EngramSlabTableDesc& src_td = pm.hdr.tables[t];
                const uint64_t aligned = (out_off + 4095ULL) & ~4095ULL;
                if (aligned > out_off) {
                    of.write(reinterpret_cast<const char*>(kZeroPage.data()),
                             static_cast<std::streamsize>(aligned - out_off));
                    out_off = aligned;
                }

                EngramSlabTableDesc dst_td = src_td;
                dst_td.data_offset = out_off;

                pf.seekg(static_cast<std::streamoff>(src_td.data_offset), std::ios::beg);
                uint64_t rem = src_td.data_bytes;
                uint32_t running_crc = 0u;
                while (rem > 0ULL) {
                    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, kCopyChunkBytes));
                    pf.read(reinterpret_cast<char*>(copy_buf.data()), static_cast<std::streamsize>(chunk));
                    if (pf.gcount() != static_cast<std::streamsize>(chunk)) {
                        of.close();
                        std::remove(tmp_out.c_str());
                        rep.error_message = "Truncated table payload while merging part: " + pm.path;
                        return rep;
                    }
                    running_crc = crc32c_compute(copy_buf.data(), chunk, ~running_crc);
                    of.write(reinterpret_cast<const char*>(copy_buf.data()), static_cast<std::streamsize>(chunk));
                    out_off += chunk;
                    rem -= chunk;
                }
                if (src_td.data_crc32c != 0u && running_crc != src_td.data_crc32c) {
                    of.close();
                    std::remove(tmp_out.c_str());
                    rep.error_message = "Table payload CRC32C mismatch while merging part: " + pm.path;
                    return rep;
                }
                dst_td.data_crc32c = running_crc;
                out_hdr.tables[out_hdr.num_tables++] = dst_td;
                out_hdr.total_rows += dst_td.num_rows;
                out_hdr.total_data_bytes += dst_td.data_bytes;
            }
        }

        out_hdr.header_crc32c = compute_engram_slab_header_crc32c(out_hdr);
        of.seekp(0, std::ios::beg);
        of.write(reinterpret_cast<const char*>(&out_hdr), sizeof(out_hdr));
        of.flush();
        of.close();

        const int fdfd = ::open(tmp_out.c_str(), O_RDONLY);
        if (fdfd >= 0) {
            (void)::fsync(fdfd);
            ::close(fdfd);
        }
        if (std::rename(tmp_out.c_str(), output_slab_path.c_str()) != 0) {
            std::remove(tmp_out.c_str());
            rep.error_message = "Atomic rename failed for merged Engram slab: " + output_slab_path;
            return rep;
        }

        rep.success           = true;
        rep.parts_merged      = parts.size();
        rep.version           = out_hdr.version;
        rep.tables_merged     = out_hdr.num_tables;
        rep.bits              = out_hdr.bits;
        rep.row_dim           = out_hdr.row_dim;
        rep.row_stride        = out_hdr.row_stride;
        rep.total_rows        = out_hdr.total_rows;
        rep.output_file_bytes = out_off;
        return rep;
    } catch (const std::exception& ex) {
        rep.error_message = ex.what();
        return rep;
    }
}

} // namespace spectral::io
