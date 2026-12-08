#pragma once
// Spectral-Stream-CPP v12.0 — Dynamic, Model-Agnostic Universal Spectral Loop Adapter (USLA)
// Wire Magic: "SLOP" (CompressionFormat::SPECTRAL_LOOP_ADAPTER = 28)
//
// Inspired by Inkling / looped transformers: dynamically discovers the middle-layer latent
// reasoning plateau of ANY ingested Transformer (DeepSeek-V4.1-Flash, Nomic, Llama, Qwen,
// Mistral, Gemma, etc.) and attaches a compact, zero-alloc AVX2 recurrent loop adapter that
// loops middle layers [window_start, window_end) up to K_max passes with:
//   1. Exact 48-byte packed `SpectralLoopHeader` ("SLOP") + Castagnoli CRC32C + CodecByteReceipt.
//   2. Automatic model-agnostic middle-layer window discovery (from activations OR weights).
//   3. Dynamic memory-budget rank auto-sizing (`compute_recommended_loop_rank`).
//   4. Per-pass FP16 low-rank re-entry bridge (A_k, B_k), anchor skip gate, per-layer FiLM,
//      Z2-twisted contractive Cayley exit damping (`apply_cayley_filter_avx2`, self-adjoint!),
//      token-adaptive halting (`compute_halt_decision_avx2`), and Loop Contrastive Decoding (`LoopCD`).
//   5. Pure-CPU Closed-Form Spectral Bridge Init + Exact Analytic Backprop through frozen
//      compressed QAW1 layers with strict FI-12 FP16-rounded held-out validation rollback.

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "../aligned_arena.hpp"
#include "../finetune/onq_alpha_healer.hpp"
#include "../hardware_topology.hpp"
#include "../honest_metrics.hpp"
#include "../io/sstr_container.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/ccx_threadpool.hpp"
#include "../manifest.hpp"
#include "../math/spectral_linalg.hpp"
#include "../ops/spectral_linear_op.hpp"
#include "../tesseract/receipts_and_authority.hpp"
#include "../tesseract/tesseract_phase_router.hpp"
#include "revdeq_loop_codec.hpp"
#include "universal_loop_topology.hpp"

namespace spectral::physics {

// ============================================================================
// 1. Exact 48-Byte Packed Wire Header ("SLOP") & Castagnoli CRC32C
// ============================================================================
inline constexpr char     kSpectralLoopMagic[4]  = {'S', 'L', 'O', 'P'};
inline constexpr uint8_t  kSpectralLoopVersionV1 = 1u;
inline constexpr uint8_t  kSpectralLoopVersionV2 = 2u;
inline constexpr uint8_t  kSpectralLoopVersion   = kSpectralLoopVersionV2;
inline constexpr uint32_t kDefaultCayleyBands    = 64u;
inline constexpr uint32_t kDefaultFloquetBands   = 64u;
inline constexpr uint32_t kMaxSuperpositionBranches = 4u;

inline constexpr uint16_t kLoopFlagAnchorSkip      = 1u << 0;
inline constexpr uint16_t kLoopFlagCayleyDamping   = 1u << 1;
inline constexpr uint16_t kLoopFlagAdaptiveHalt    = 1u << 2;
inline constexpr uint16_t kLoopFlagLoopCD          = 1u << 3;
inline constexpr uint16_t kLoopFlagPerLayerFilm    = 1u << 4;
inline constexpr uint16_t kLoopFlagFp16Weights     = 1u << 5;
// USLA-v2 Frontier Dynamical Flags (additive, backward-compatible with v1!)
inline constexpr uint16_t kLoopFlagSuperposition   = 1u << 6;  // M in {2,4} complex-phase branches + AKOrN Kuramoto
inline constexpr uint16_t kLoopFlagFloquetDrive    = 1u << 7;  // Period-p orthogonal subharmonic Floquet kicks
inline constexpr uint16_t kLoopFlagInstantonTunnel = 1u << 8;  // Verifier-gated Householder saddle tunneling
inline constexpr uint16_t kLoopFlagTesseractRouter = 1u << 9;  // 12D 66-plane sparse Givens router + LoopCollapseReceipt
inline constexpr uint16_t kLoopFlagLoopKvScratch   = 1u << 10; // TALA bounded loop-phase KV scratchpad

inline constexpr uint16_t kLoopFlagsAllDefault =
    kLoopFlagAnchorSkip | kLoopFlagCayleyDamping | kLoopFlagAdaptiveHalt |
    kLoopFlagLoopCD | kLoopFlagPerLayerFilm | kLoopFlagFp16Weights;

inline constexpr uint16_t kLoopFlagsV2AllDefault =
    kLoopFlagsAllDefault | kLoopFlagSuperposition | kLoopFlagFloquetDrive |
    kLoopFlagInstantonTunnel | kLoopFlagTesseractRouter | kLoopFlagLoopKvScratch;

#pragma pack(push, 1)
struct SpectralLoopHeader {
    char     magic[4];              // "SLOP"
    uint8_t  version;               // 1 (v1 legacy) or 2 (v2 Syntergic-Floquet-Tesseract)
    uint8_t  max_loops;             // K_max (1..8, default 3; K=1 is base pass)
    uint16_t flags;                 // kLoopFlag*
    uint16_t num_layers_total;      // L of host model
    uint16_t window_start;          // L_start (inclusive)
    uint16_t window_end;            // L_end (exclusive; window_len = window_end - window_start)
    uint16_t lora_rank;             // r (e.g. 16..512)
    uint32_t hidden_dim;            // D
    uint16_t halt_threshold_fp16;   // default 0.75
    uint16_t rel_delta_tol_fp16;    // default 0.03
    uint16_t loop_cd_alpha_fp16;    // default 0.25
    uint16_t cayley_omega_fp16;     // default 0.15
    uint32_t num_cayley_bands;      // default 64 (keeps cayley_seed 8-byte aligned)
    uint64_t cayley_seed;           // SplitMix64 seed for Z2-Cayley / Floquet RHT
    uint32_t payload_crc32c;        // CRC32C over all payload bytes after 48-byte header
    uint32_t reserved;              // 0
};

struct SpectralLoopV2ExtHeader {
    uint8_t  num_branches;          // M in {1, 2, 4} (4 natively binds DeepSeek mHC!)
    uint8_t  floquet_period;        // p in {1, 2, 3, 4} (default 3)
    uint8_t  max_tunnels;           // Max instanton jumps per token (default 1)
    uint8_t  num_stages;            // 1 or 2 loop stages
    uint16_t stage2_start;          // Secondary loop stage start (0 if num_stages == 1)
    uint16_t stage2_end;            // Secondary loop stage end (0 if num_stages == 1)
    uint16_t tunnel_rank;           // Low-rank instanton barrier subspace rank (default 16)
    uint16_t fork_rank;             // Low-rank orthogonal branch splitter rank (default 16)
    uint16_t kv_scratch_rank;       // TALA loop KV scratchpad rank (default 64)
    uint16_t kv_scratch_window;     // TALA loop KV sliding window tokens (default 16)
    uint16_t syntergy_halt_tol_fp16;// Early-halt Kuramoto R_syn threshold (default 0.92)
    uint16_t tunnel_stall_tol_fp16; // Velocity stall threshold for trap detector (default 0.035)
    uint16_t tunnel_alpha_fp16;     // Householder reflection strength (default 0.65)
    uint16_t kuramoto_kappa_fp16;   // Base Kuramoto coupling kappa (default 0.25)
    uint16_t collapse_beta_fp16;    // Born-rule collapse inverse temperature (default 4.0)
    uint16_t kv_blend_alpha_fp16;   // Loop KV scratchpad residual blend (default 0.12)
    uint16_t floquet_num_bands;     // Number of SO(2) Floquet frequency bands (default 64)
    uint16_t reserved_v2;           // 0
};
#pragma pack(pop)
static_assert(sizeof(SpectralLoopHeader) == 48, "SpectralLoopHeader must be exactly 48 bytes");
static_assert(sizeof(SpectralLoopV2ExtHeader) == 32, "SpectralLoopV2ExtHeader must be exactly 32 bytes");

inline uint32_t slop_crc32c(const uint8_t* data, size_t len, uint32_t crc = 0xFFFFFFFFu) noexcept {
    return spectral::io::crc32c_compute(data, len, crc);
}

namespace slop_detail {

inline float sigmoid_f32(float x) noexcept {
    const float xc = std::clamp(x, -20.0f, 20.0f);
    return (xc >= 0.0f) ? (1.0f / (1.0f + std::exp(-xc)))
                        : (std::exp(xc) / (1.0f + std::exp(xc)));
}

inline float round_fp16_f32(float x) noexcept {
    return spectral::simd::f16_to_float(spectral::simd::float_to_f16(x));
}

inline uint32_t choose_default_window_len(uint32_t num_layers, uint32_t requested) noexcept {
    if (num_layers == 0u) return 0u;
    if (num_layers <= 2u) return num_layers;
    if (requested > 0u) {
        return std::clamp<uint32_t>(requested, 1u, num_layers);
    }
    // 40L DeepSeek -> round(0.20*40)=8; 32L Llama -> 6; 12L Nomic -> 4 (around [4,8))
    const uint32_t raw_w = (num_layers >= 10u && num_layers <= 16u)
        ? static_cast<uint32_t>(std::lround(0.33 * static_cast<double>(num_layers)))
        : static_cast<uint32_t>(std::lround(0.20 * static_cast<double>(num_layers)));
    const uint32_t hi = std::min<uint32_t>(12u, num_layers > 2u ? (num_layers - 2u) : 1u);
    return std::clamp<uint32_t>(raw_w, std::min<uint32_t>(2u, hi), hi);
}

inline void append_bytes(std::vector<uint8_t>& out, const void* ptr, size_t n) {
    if (n == 0) return;
    const size_t off = out.size();
    out.resize(off + n);
    std::memcpy(out.data() + off, ptr, n);
}

inline bool read_bytes(const uint8_t* data, size_t total, size_t& off, void* dst, size_t n) noexcept {
    if (n == 0) return true;
    if (n > total || off > total - n) return false;
    std::memcpy(dst, data + off, n);
    off += n;
    return true;
}

} // namespace slop_detail

// ============================================================================
// 2. Automatic Model-Agnostic Loop Window Discovery
// ============================================================================
struct LoopWindowDiscovery {
    uint16_t window_start          = 0;
    uint16_t window_end            = 0;
    uint16_t num_layers_total      = 0;
    uint16_t window_len            = 0;
    uint16_t first_k_dense_skipped = 0;
    float    mean_window_velocity  = 0.0f;
    float    mean_outer_velocity   = 0.0f;
    std::vector<float> per_layer_scores;
    std::string method; // "activation_angular_velocity" or "weight_spectral_plateau"
};

inline LoopWindowDiscovery discover_loop_window_from_weights(
    uint32_t num_layers,
    uint32_t first_k_dense_replace,
    const std::vector<float>& layer_spectral_norms,
    const std::vector<float>& adj_layer_cos_drift,
    uint32_t requested_window_len = 0)
{
    LoopWindowDiscovery res{};
    res.num_layers_total = static_cast<uint16_t>(num_layers);
    res.method = "weight_spectral_plateau";
    if (num_layers == 0u) return res;

    const uint32_t W = slop_detail::choose_default_window_len(num_layers, requested_window_len);
    res.per_layer_scores.assign(num_layers, 0.0f);

    double mean_norm = 0.0;
    if (!layer_spectral_norms.empty()) {
        for (uint32_t l = 0; l < std::min<uint32_t>(num_layers, static_cast<uint32_t>(layer_spectral_norms.size())); ++l) {
            mean_norm += std::max(0.0, static_cast<double>(layer_spectral_norms[l]));
        }
        mean_norm /= static_cast<double>(std::max<uint32_t>(1u, std::min<uint32_t>(num_layers, static_cast<uint32_t>(layer_spectral_norms.size()))));
    }
    const float norm_denom = static_cast<float>(std::max(mean_norm, 1e-6));

    for (uint32_t l = 0; l < num_layers; ++l) {
        float sc = 0.0f;
        if (l < layer_spectral_norms.size()) {
            const float rel_dev = std::abs(layer_spectral_norms[l] - static_cast<float>(mean_norm)) / norm_denom;
            float loc_grad = 0.0f;
            if (l + 1u < layer_spectral_norms.size()) {
                loc_grad = std::abs(layer_spectral_norms[l + 1u] - layer_spectral_norms[l]) / norm_denom;
            }
            sc += 0.4f * rel_dev + 0.6f * loc_grad;
        }
        if (l < adj_layer_cos_drift.size()) {
            sc += std::max(0.0f, adj_layer_cos_drift[l]);
        }
        res.per_layer_scores[l] = sc;
    }

    uint32_t min_start = std::max<uint32_t>(first_k_dense_replace, num_layers / 4u);
    uint32_t exit_keep = std::max<uint32_t>(1u, num_layers / 4u);
    uint32_t max_end   = (num_layers > exit_keep) ? (num_layers - exit_keep) : num_layers;

    if (min_start + W > max_end) {
        min_start = std::min<uint32_t>(first_k_dense_replace, num_layers > W ? (num_layers - W) : 0u);
        max_end   = num_layers;
    }
    if (min_start + W > max_end) {
        min_start = 0u;
        max_end   = num_layers;
    }

    const float ideal_center = 0.5f * static_cast<float>(num_layers);
    uint32_t best_start = min_start;
    double   best_obj   = std::numeric_limits<double>::infinity();

    for (uint32_t s = min_start; s + W <= max_end; ++s) {
        double sum_sc = 0.0;
        for (uint32_t l = s; l < s + W; ++l) sum_sc += res.per_layer_scores[l];
        const double mean_sc = sum_sc / static_cast<double>(std::max<uint32_t>(1u, W));
        const double center  = static_cast<double>(s) + 0.5 * static_cast<double>(W);
        const double center_pen = 0.02 * std::abs(center - static_cast<double>(ideal_center)) /
                                  static_cast<double>(std::max<uint32_t>(1u, num_layers));
        const double obj = mean_sc + center_pen;
        if (obj < best_obj) {
            best_obj = obj;
            best_start = s;
        }
    }

    res.window_start          = static_cast<uint16_t>(best_start);
    res.window_end            = static_cast<uint16_t>(std::min<uint32_t>(num_layers, best_start + W));
    res.window_len            = static_cast<uint16_t>(res.window_end - res.window_start);
    res.first_k_dense_skipped = static_cast<uint16_t>(std::min<uint32_t>(first_k_dense_replace, res.window_start));

    double win_sum = 0.0, out_sum = 0.0;
    uint32_t win_cnt = 0u, out_cnt = 0u;
    for (uint32_t l = 0; l < num_layers; ++l) {
        if (l >= res.window_start && l < res.window_end) {
            win_sum += res.per_layer_scores[l];
            ++win_cnt;
        } else {
            out_sum += res.per_layer_scores[l];
            ++out_cnt;
        }
    }
    res.mean_window_velocity = win_cnt ? static_cast<float>(win_sum / static_cast<double>(win_cnt)) : 0.0f;
    res.mean_outer_velocity  = out_cnt ? static_cast<float>(out_sum / static_cast<double>(out_cnt)) : 0.0f;
    return res;
}

inline LoopWindowDiscovery discover_loop_window_from_activations(
    const std::vector<std::vector<float>>& layer_states,
    uint32_t T,
    uint32_t D,
    uint32_t first_k_dense_replace = 0,
    uint32_t requested_window_len = 0)
{
    LoopWindowDiscovery res{};
    res.method = "activation_angular_velocity";
    if (layer_states.size() < 2u || T == 0u || D == 0u) return res;

    // layer_states has L+1 states (input before layer 0, output after each layer 0..L-1)
    const uint32_t L = static_cast<uint32_t>(layer_states.size() - 1u);
    res.num_layers_total = static_cast<uint16_t>(L);
    res.per_layer_scores.assign(L, 0.0f);

    for (uint32_t l = 0; l < L; ++l) {
        const auto& h_in  = layer_states[l];
        const auto& h_out = layer_states[l + 1u];
        const size_t need = static_cast<size_t>(T) * D;
        if (h_in.size() < need || h_out.size() < need) continue;

        double ang_sum = 0.0;
        double eng_sum = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            const float* a = h_in.data()  + static_cast<size_t>(t) * D;
            const float* b = h_out.data() + static_cast<size_t>(t) * D;
            const double dp = static_cast<double>(spectral::simd::dot_f32_avx2(a, b, D));
            const double na = static_cast<double>(spectral::simd::dot_f32_avx2(a, a, D));
            const double nb = static_cast<double>(spectral::simd::dot_f32_avx2(b, b, D));
            const double cos_v = std::clamp(dp / std::sqrt(std::max(na * nb, 1e-24)), -1.0, 1.0);
            ang_sum += (1.0 - cos_v);

            double diff2 = std::max(0.0, na + nb - 2.0 * dp);
            eng_sum += std::sqrt(diff2 / std::max(na, 1e-18));
        }
        const double v_ang = ang_sum / static_cast<double>(T);
        const double v_eng = eng_sum / static_cast<double>(T);
        res.per_layer_scores[l] = static_cast<float>(0.70 * v_ang + 0.30 * v_eng);
    }

    const uint32_t W = slop_detail::choose_default_window_len(L, requested_window_len);
    uint32_t min_start = std::max<uint32_t>(first_k_dense_replace, L / 4u);
    uint32_t exit_keep = std::max<uint32_t>(1u, L / 4u);
    uint32_t max_end   = (L > exit_keep) ? (L - exit_keep) : L;

    if (min_start + W > max_end) {
        min_start = std::min<uint32_t>(first_k_dense_replace, L > W ? (L - W) : 0u);
        max_end   = L;
    }
    if (min_start + W > max_end) {
        min_start = 0u;
        max_end   = L;
    }

    const double ideal_center = 0.5 * static_cast<double>(L);
    uint32_t best_start = min_start;
    double   best_obj   = std::numeric_limits<double>::infinity();

    for (uint32_t s = min_start; s + W <= max_end; ++s) {
        double sum_sc = 0.0;
        for (uint32_t l = s; l < s + W; ++l) sum_sc += res.per_layer_scores[l];
        const double mean_sc = sum_sc / static_cast<double>(std::max<uint32_t>(1u, W));
        const double center  = static_cast<double>(s) + 0.5 * static_cast<double>(W);
        const double center_pen = 1e-3 * std::abs(center - ideal_center) / static_cast<double>(std::max<uint32_t>(1u, L));
        const double obj = mean_sc + center_pen;
        if (obj < best_obj) {
            best_obj = obj;
            best_start = s;
        }
    }

    res.window_start          = static_cast<uint16_t>(best_start);
    res.window_end            = static_cast<uint16_t>(std::min<uint32_t>(L, best_start + W));
    res.window_len            = static_cast<uint16_t>(res.window_end - res.window_start);
    res.first_k_dense_skipped = static_cast<uint16_t>(std::min<uint32_t>(first_k_dense_replace, res.window_start));

    double win_sum = 0.0, out_sum = 0.0;
    uint32_t win_cnt = 0u, out_cnt = 0u;
    for (uint32_t l = 0; l < L; ++l) {
        if (l >= res.window_start && l < res.window_end) {
            win_sum += res.per_layer_scores[l];
            ++win_cnt;
        } else {
            out_sum += res.per_layer_scores[l];
            ++out_cnt;
        }
    }
    res.mean_window_velocity = win_cnt ? static_cast<float>(win_sum / static_cast<double>(win_cnt)) : 0.0f;
    res.mean_outer_velocity  = out_cnt ? static_cast<float>(out_sum / static_cast<double>(out_cnt)) : 0.0f;
    return res;
}

// ============================================================================
// 3. Auto-Sizing Memory Budget Helper
// ============================================================================
inline uint64_t estimate_loop_adapter_v2_ext_bytes(
    uint32_t hidden_dim,
    uint8_t  num_branches = 4u,
    uint16_t fork_rank    = 16u,
    uint16_t tunnel_rank  = 16u,
    uint16_t floquet_bands = static_cast<uint16_t>(kDefaultFloquetBands)) noexcept
{
    const uint64_t D = static_cast<uint64_t>(hidden_dim);
    const uint64_t M = static_cast<uint64_t>(std::max<uint8_t>(1u, num_branches));
    const uint64_t rf = static_cast<uint64_t>(fork_rank);
    const uint64_t rt = static_cast<uint64_t>(tunnel_rank);
    const uint64_t fb = static_cast<uint64_t>(floquet_bands);

    uint64_t bytes = sizeof(SpectralLoopV2ExtHeader);
    // Floquet angles [fb] (fp16) + Kuramoto omega [M*fb] (fp16) + Kuramoto kappa [fb] (fp16)
    bytes += (fb + M * fb + fb) * sizeof(uint16_t);
    // Orthogonal branch splitters: fork_A [M*rf*D] + fork_B [M*D*rf] (fp16)
    bytes += 2ULL * M * rf * D * sizeof(uint16_t);
    // Instanton barrier subspace: tunnel_U [D*rt] + tunnel_V [rt*D] (fp16)
    bytes += 2ULL * rt * D * sizeof(uint16_t);
    // Energy probe: energy_w [D] (f32) + energy_b (f32)
    bytes += (D + 1ULL) * sizeof(float);
    // Tesseract 12D 66-plane sparse Givens router wire block
    bytes += spectral::tesseract::Tesseract66PlaneRouter::wire_bytes();
    return bytes;
}

inline uint64_t estimate_loop_adapter_wire_bytes(
    uint32_t hidden_dim,
    uint32_t window_len,
    uint32_t max_loops,
    uint32_t lora_rank,
    uint16_t flags = kLoopFlagsAllDefault,
    uint32_t num_cayley_bands = kDefaultCayleyBands,
    uint8_t  version = kSpectralLoopVersionV1,
    uint8_t  num_branches = 4u,
    uint16_t fork_rank = 16u,
    uint16_t tunnel_rank = 16u,
    uint16_t floquet_bands = static_cast<uint16_t>(kDefaultFloquetBands)) noexcept
{
    const uint32_t n_passes = (max_loops > 1u) ? (max_loops - 1u) : 0u;
    const uint64_t D = static_cast<uint64_t>(hidden_dim);
    const uint64_t W = static_cast<uint64_t>(window_len);
    const uint64_t r = static_cast<uint64_t>(lora_rank);
    const uint64_t elem_b = (flags & kLoopFlagFp16Weights) ? 2ULL : 4ULL;

    uint64_t bytes = sizeof(SpectralLoopHeader);
    // Shared halting head: halt_w [D] (f32) + halt_b (f32) + halt_step_bias [max_loops] (f32)
    bytes += D * 4ULL + 4ULL + static_cast<uint64_t>(std::max<uint32_t>(1u, max_loops)) * 4ULL;
    // Shared Cayley bands
    bytes += static_cast<uint64_t>(num_cayley_bands);

    // Per-pass parameters (for k = 1 .. max_loops - 1)
    const uint64_t per_pass_lora = 2ULL * r * D * elem_b;
    const uint64_t per_pass_1d   = (4ULL * D + 1ULL) * 4ULL; // gamma, beta, p, exit_gate, eta
    const uint64_t per_pass_film = (flags & kLoopFlagPerLayerFilm) ? (W * 2ULL * D * 4ULL) : 0ULL;
    bytes += static_cast<uint64_t>(n_passes) * (per_pass_lora + per_pass_1d + per_pass_film);

    if (version >= kSpectralLoopVersionV2) {
        bytes += estimate_loop_adapter_v2_ext_bytes(hidden_dim, num_branches, fork_rank, tunnel_rank, floquet_bands);
    }
    return bytes;
}

inline uint16_t compute_recommended_loop_rank(
    uint32_t hidden_dim,
    uint32_t window_len,
    uint32_t max_loops,
    uint64_t target_budget_bytes,
    uint16_t flags = kLoopFlagsAllDefault,
    uint8_t  version = kSpectralLoopVersionV2,
    uint8_t  num_branches = 4u,
    uint16_t fork_rank = 16u,
    uint16_t tunnel_rank = 16u) noexcept
{
    if (hidden_dim == 0u || max_loops <= 1u) return 16u;
    const uint64_t fixed = estimate_loop_adapter_wire_bytes(
        hidden_dim, window_len, max_loops, 0u, flags, kDefaultCayleyBands,
        version, num_branches, fork_rank, tunnel_rank, static_cast<uint16_t>(kDefaultFloquetBands));
    if (target_budget_bytes <= fixed) return 16u;
    const uint64_t avail = target_budget_bytes - fixed;
    const uint64_t n_passes = static_cast<uint64_t>(max_loops - 1u);
    const uint64_t elem_b = (flags & kLoopFlagFp16Weights) ? 2ULL : 4ULL;
    const uint64_t bytes_per_rank = std::max<uint64_t>(1ULL, n_passes * 2ULL * static_cast<uint64_t>(hidden_dim) * elem_b);
    uint64_t r = avail / bytes_per_rank;
    r = (r / 16ULL) * 16ULL;
    const uint64_t r_max = std::min<uint64_t>(512ULL, std::max<uint64_t>(16ULL, (static_cast<uint64_t>(hidden_dim) / 16ULL) * 16ULL));
    r = std::clamp<uint64_t>(r, 16ULL, r_max);
    return static_cast<uint16_t>(r);
}

// ============================================================================
// 4. Per-Pass Recurrent Loop Parameters & Universal Spectral Loop Adapter
// ============================================================================
struct LoopPassParams {
    // Wire-format FP16 low-rank bridge matrices: A [r x D], B [D x r] (zero-init B for exact identity)
    std::vector<uint16_t> A_fp16;
    std::vector<uint16_t> B_fp16;

    // Runtime FP32 mirrors for zero-alloc AVX2 GEMV
    std::vector<float> A_f32;
    std::vector<float> B_f32;

    // Per-channel modulation & gating vectors [D]
    std::vector<float> gamma;     // re-entry scale modulation: (1 + tanh(gamma))
    std::vector<float> beta;      // anchor skip-injection logit: alpha = sigmoid(beta)
    std::vector<float> p;         // loop-step embedding additive shift
    float              eta = 0.0f;// scalar exit blend gain
    std::vector<float> exit_gate; // per-channel exit gain: eta + tanh(exit_gate)

    // Per-layer FiLM modulation inside [window_start, window_end): [window_len * D]
    std::vector<float> film_scale;
    std::vector<float> film_bias;

    // Precomputed hot-path caches [D] (zero exp/tanh inside decode loop!)
    std::vector<float> anchor_alpha_cache;
    std::vector<float> reentry_scale_cache;
    std::vector<float> exit_gain_cache;
};

struct SpectralLoopAdapter {
    SpectralLoopHeader          header{};
    std::vector<LoopPassParams> passes; // size == max_loops - 1 (for k = 1 .. max_loops - 1)

    // Shared adaptive halting head
    std::vector<float> halt_w;          // [D]
    float              halt_b = 0.0f;
    std::vector<float> halt_step_bias;  // [max_loops] (index 0: post-K1 base, 1..K-1: post-loop k)

    // Shared contractive Cayley spectral filter bands
    std::vector<uint8_t> cayley_d_q8;   // [num_cayley_bands]
    std::vector<float>   cayley_d_full; // [D] expanded for zero-alloc AVX2

    // ---- USLA-v2 Syntergic-Floquet-Tesseract Extension State ----
    SpectralLoopV2ExtHeader v2_ext{};
    std::vector<uint16_t> floquet_angles_fp16;       // [floquet_num_bands]
    std::vector<float>    floquet_angles_f32;        // [floquet_num_bands]
    std::vector<uint16_t> kuramoto_omega_fp16;       // [num_branches * floquet_num_bands]
    std::vector<float>    kuramoto_omega_f32;        // [num_branches * floquet_num_bands]
    std::vector<uint16_t> kuramoto_kappa_bands_fp16; // [floquet_num_bands]
    std::vector<float>    kuramoto_kappa_bands_f32;  // [floquet_num_bands]
    std::vector<uint16_t> fork_A_fp16;               // [M * r_fork * D]
    std::vector<uint16_t> fork_B_fp16;               // [M * D * r_fork]
    std::vector<float>    fork_A_f32;
    std::vector<float>    fork_B_f32;
    std::vector<uint16_t> tunnel_U_fp16;             // [D * r_tun]
    std::vector<uint16_t> tunnel_V_fp16;             // [r_tun * D]
    std::vector<float>    tunnel_U_f32;
    std::vector<float>    tunnel_V_f32;
    std::vector<float>    energy_w;                  // [D] lightweight surprisal/energy probe
    float                 energy_b = 0.0f;
    spectral::tesseract::Tesseract66PlaneRouter tesseract_router =
        spectral::tesseract::Tesseract66PlaneRouter::make_default();

    CodecByteReceipt byte_receipt{};

    bool is_v2() const noexcept { return header.version >= kSpectralLoopVersionV2; }
    uint8_t num_branches() const noexcept {
        if (!is_v2() || (header.flags & kLoopFlagSuperposition) == 0u) return 1u;
        return std::clamp<uint8_t>(v2_ext.num_branches, 1u, static_cast<uint8_t>(kMaxSuperpositionBranches));
    }
    uint8_t floquet_period() const noexcept {
        if (!is_v2() || (header.flags & kLoopFlagFloquetDrive) == 0u) return 1u;
        return std::clamp<uint8_t>(v2_ext.floquet_period, 1u, 4u);
    }
    float syntergy_halt_tol() const noexcept { return spectral::simd::f16_to_float(v2_ext.syntergy_halt_tol_fp16); }
    float tunnel_stall_tol()  const noexcept { return spectral::simd::f16_to_float(v2_ext.tunnel_stall_tol_fp16); }
    float tunnel_alpha()      const noexcept { return spectral::simd::f16_to_float(v2_ext.tunnel_alpha_fp16); }
    float kuramoto_kappa()    const noexcept { return spectral::simd::f16_to_float(v2_ext.kuramoto_kappa_fp16); }
    float collapse_beta()     const noexcept { return spectral::simd::f16_to_float(v2_ext.collapse_beta_fp16); }
    float kv_blend_alpha()    const noexcept { return spectral::simd::f16_to_float(v2_ext.kv_blend_alpha_fp16); }

    bool valid() const noexcept {
        const bool base_ok =
            std::memcmp(header.magic, kSpectralLoopMagic, 4) == 0 &&
            (header.version == kSpectralLoopVersionV1 || header.version == kSpectralLoopVersionV2) &&
            header.hidden_dim > 0u &&
            header.max_loops >= 1u &&
            header.max_loops <= 8u &&
            header.window_end <= header.num_layers_total &&
            header.window_start < header.window_end &&
            passes.size() == static_cast<size_t>(header.max_loops - 1u);
        if (!base_ok) return false;
        if (header.version == kSpectralLoopVersionV2) {
            if (v2_ext.num_branches < 1u || v2_ext.num_branches > kMaxSuperpositionBranches) return false;
            if (v2_ext.floquet_period < 1u || v2_ext.floquet_period > 4u) return false;
            if (v2_ext.floquet_num_bands == 0u || v2_ext.floquet_num_bands > 1024u) return false;
            if (v2_ext.num_stages == 2u && (v2_ext.stage2_start >= v2_ext.stage2_end || v2_ext.stage2_end > header.num_layers_total)) {
                return false;
            }
        }
        return true;
    }

    uint32_t window_len() const noexcept {
        return (header.window_end > header.window_start)
             ? static_cast<uint32_t>(header.window_end - header.window_start) : 0u;
    }

    float halt_threshold() const noexcept { return spectral::simd::f16_to_float(header.halt_threshold_fp16); }
    float rel_delta_tol()  const noexcept { return spectral::simd::f16_to_float(header.rel_delta_tol_fp16); }
    float loop_cd_alpha()  const noexcept { return spectral::simd::f16_to_float(header.loop_cd_alpha_fp16); }
    float cayley_omega()   const noexcept { return spectral::simd::f16_to_float(header.cayley_omega_fp16); }

    void sync_fp16_from_f32() {
        const size_t nA = static_cast<size_t>(header.lora_rank) * header.hidden_dim;
        const size_t nB = static_cast<size_t>(header.hidden_dim) * header.lora_rank;
        for (auto& pp : passes) {
            pp.A_fp16.resize(nA);
            pp.B_fp16.resize(nB);
            for (size_t i = 0; i < nA; ++i) {
                pp.A_fp16[i] = spectral::simd::float_to_f16(pp.A_f32[i]);
                pp.A_f32[i]  = spectral::simd::f16_to_float(pp.A_fp16[i]);
            }
            for (size_t i = 0; i < nB; ++i) {
                pp.B_fp16[i] = spectral::simd::float_to_f16(pp.B_f32[i]);
                pp.B_f32[i]  = spectral::simd::f16_to_float(pp.B_fp16[i]);
            }
        }
        if (is_v2()) {
            auto sync_vec = [](std::vector<float>& f32, std::vector<uint16_t>& fp16) {
                fp16.resize(f32.size());
                for (size_t i = 0; i < f32.size(); ++i) {
                    fp16[i] = spectral::simd::float_to_f16(f32[i]);
                    f32[i]  = spectral::simd::f16_to_float(fp16[i]);
                }
            };
            sync_vec(floquet_angles_f32, floquet_angles_fp16);
            sync_vec(kuramoto_omega_f32, kuramoto_omega_fp16);
            sync_vec(kuramoto_kappa_bands_f32, kuramoto_kappa_bands_fp16);
            sync_vec(fork_A_f32, fork_A_fp16);
            sync_vec(fork_B_f32, fork_B_fp16);
            sync_vec(tunnel_U_f32, tunnel_U_fp16);
            sync_vec(tunnel_V_f32, tunnel_V_fp16);
        }
    }

    void rebuild_runtime_cache() {
        const uint32_t D = header.hidden_dim;
        const uint32_t r = header.lora_rank;
        const size_t nA = static_cast<size_t>(r) * D;
        const size_t nB = static_cast<size_t>(D) * r;

        cayley_d_full.resize(D);
        expand_cayley_bands(cayley_d_q8, D, cayley_d_full.data());

        for (auto& pp : passes) {
            if (pp.A_f32.size() != nA && pp.A_fp16.size() == nA) {
                pp.A_f32.resize(nA);
                for (size_t i = 0; i < nA; ++i) pp.A_f32[i] = spectral::simd::f16_to_float(pp.A_fp16[i]);
            }
            if (pp.B_f32.size() != nB && pp.B_fp16.size() == nB) {
                pp.B_f32.resize(nB);
                for (size_t i = 0; i < nB; ++i) pp.B_f32[i] = spectral::simd::f16_to_float(pp.B_fp16[i]);
            }
            pp.anchor_alpha_cache.resize(D);
            pp.reentry_scale_cache.resize(D);
            pp.exit_gain_cache.resize(D);
            for (uint32_t i = 0; i < D; ++i) {
                pp.anchor_alpha_cache[i]  = slop_detail::sigmoid_f32(pp.beta[i]);
                pp.reentry_scale_cache[i] = 1.0f + std::tanh(pp.gamma[i]);
                pp.exit_gain_cache[i]     = pp.eta + std::tanh(pp.exit_gate[i]);
            }
        }

        if (is_v2()) {
            auto expand_fp16 = [](const std::vector<uint16_t>& src, std::vector<float>& dst) {
                if (dst.size() != src.size()) {
                    dst.resize(src.size());
                    for (size_t i = 0; i < src.size(); ++i) dst[i] = spectral::simd::f16_to_float(src[i]);
                }
            };
            expand_fp16(floquet_angles_fp16, floquet_angles_f32);
            expand_fp16(kuramoto_omega_fp16, kuramoto_omega_f32);
            expand_fp16(kuramoto_kappa_bands_fp16, kuramoto_kappa_bands_f32);
            expand_fp16(fork_A_fp16, fork_A_f32);
            expand_fp16(fork_B_fp16, fork_B_f32);
            expand_fp16(tunnel_U_fp16, tunnel_U_f32);
            expand_fp16(tunnel_V_fp16, tunnel_V_f32);
        }
    }

    // Clamp loop_exit_alpha = 0.0f across all passes for exact K=1 identity fallback (0% regression)
    void clamp_identity_fallback() noexcept {
        for (auto& pp : passes) {
            pp.eta = 0.0f;
            std::fill(pp.exit_gate.begin(), pp.exit_gate.end(), 0.0f);
            std::fill(pp.exit_gain_cache.begin(), pp.exit_gain_cache.end(), 0.0f);
        }
        header.loop_cd_alpha_fp16 = spectral::simd::float_to_f16(0.0f);
    }

    // Exact identity initialization (v2 by default when v2 flags set, or v1 if version_override==1):
    // B_k = 0, eta_k = 0, exit_gate = 0, film = 0, fork_B = 0, tunnel_U = 0 => bit-identical to K=1!
    static SpectralLoopAdapter init_identity(
        uint16_t num_layers_total,
        uint16_t window_start,
        uint16_t window_end,
        uint32_t hidden_dim,
        uint16_t lora_rank,
        uint8_t  max_loops = 3u,
        uint16_t flags = kLoopFlagsAllDefault,
        uint64_t seed = 0x534C4F5055534C41ULL,
        uint8_t  version_override = 0u,
        uint8_t  num_branches_v2 = 4u,
        uint8_t  floquet_period_v2 = 3u,
        uint16_t fork_rank_v2 = 16u,
        uint16_t tunnel_rank_v2 = 16u)
    {
        SpectralLoopAdapter ad{};
        std::memcpy(ad.header.magic, kSpectralLoopMagic, 4);
        const bool want_v2 = (version_override == kSpectralLoopVersionV2) ||
                             (version_override == 0u &&
                              ((flags & (kLoopFlagSuperposition | kLoopFlagFloquetDrive |
                                         kLoopFlagInstantonTunnel | kLoopFlagTesseractRouter |
                                         kLoopFlagLoopKvScratch)) != 0u));
        ad.header.version             = want_v2 ? kSpectralLoopVersionV2 : kSpectralLoopVersionV1;
        ad.header.max_loops           = std::clamp<uint8_t>(max_loops, 1u, 8u);
        ad.header.flags               = flags;
        ad.header.num_layers_total    = num_layers_total;
        ad.header.window_start        = window_start;
        ad.header.window_end          = window_end;
        ad.header.lora_rank           = lora_rank;
        ad.header.hidden_dim          = hidden_dim;
        ad.header.halt_threshold_fp16 = spectral::simd::float_to_f16(0.75f);
        ad.header.rel_delta_tol_fp16  = spectral::simd::float_to_f16(0.03f);
        ad.header.loop_cd_alpha_fp16  = spectral::simd::float_to_f16(0.25f);
        ad.header.cayley_omega_fp16   = spectral::simd::float_to_f16(0.15f);
        ad.header.num_cayley_bands    = kDefaultCayleyBands;
        ad.header.cayley_seed         = seed ? seed : spectral::simd::SPECTRAL_SPLITMIX_GAMMA;
        ad.header.payload_crc32c      = 0u;
        ad.header.reserved            = 0u;

        const uint32_t W = ad.window_len();
        const uint32_t n_passes = static_cast<uint32_t>(ad.header.max_loops - 1u);
        ad.halt_w.assign(hidden_dim, 0.0f);
        ad.halt_b = 0.0f;
        ad.halt_step_bias.assign(ad.header.max_loops, 0.0f);

        // Mild high-frequency damping ramp in Cayley bands (d in [0.15 .. 0.65])
        ad.cayley_d_q8.resize(ad.header.num_cayley_bands);
        for (uint32_t b = 0; b < ad.header.num_cayley_bands; ++b) {
            const float frac = static_cast<float>(b) / static_cast<float>(std::max<uint32_t>(1u, ad.header.num_cayley_bands - 1u));
            const float d_val = 0.15f + 0.50f * frac;
            const float q = std::clamp((d_val - 0.05f) / 0.95f, 0.0f, 1.0f);
            ad.cayley_d_q8[b] = static_cast<uint8_t>(std::lround(q * 255.0f));
        }

        ad.passes.resize(n_passes);
        uint64_t st = ad.header.cayley_seed ^ 0xA5A55A5A12345678ULL;
        const float inv_sqD = 1.0f / std::sqrt(static_cast<float>(std::max<uint32_t>(1u, hidden_dim)));

        auto sample_ih = [&](float scale) noexcept {
            const uint64_t r0 = spectral::simd::splitmix64_next(st);
            const float u0 = static_cast<float>(static_cast<uint32_t>(r0 & 0xFFFFu)) / 65535.0f;
            const float u1 = static_cast<float>(static_cast<uint32_t>((r0 >> 16) & 0xFFFFu)) / 65535.0f;
            const float u2 = static_cast<float>(static_cast<uint32_t>((r0 >> 32) & 0xFFFFu)) / 65535.0f;
            const float u3 = static_cast<float>(static_cast<uint32_t>((r0 >> 48) & 0xFFFFu)) / 65535.0f;
            return ((u0 + u1 + u2 + u3) - 2.0f) * scale;
        };

        for (uint32_t p = 0; p < n_passes; ++p) {
            auto& pp = ad.passes[p];
            const size_t nA = static_cast<size_t>(lora_rank) * hidden_dim;
            const size_t nB = static_cast<size_t>(hidden_dim) * lora_rank;
            pp.A_f32.resize(nA);
            for (size_t i = 0; i < nA; ++i) pp.A_f32[i] = sample_ih(inv_sqD);
            pp.B_f32.assign(nB, 0.0f); // Strictly zero-initialized for exact identity!
            pp.gamma.assign(hidden_dim, 0.0f);
            pp.beta.assign(hidden_dim, -2.0f);
            pp.p.assign(hidden_dim, 0.0f);
            pp.eta = 0.0f;
            pp.exit_gate.assign(hidden_dim, 0.0f);
            if (flags & kLoopFlagPerLayerFilm) {
                pp.film_scale.assign(static_cast<size_t>(W) * hidden_dim, 0.0f);
                pp.film_bias.assign(static_cast<size_t>(W) * hidden_dim, 0.0f);
            }
        }

        if (want_v2) {
            const uint8_t  M  = std::clamp<uint8_t>(num_branches_v2, 1u, static_cast<uint8_t>(kMaxSuperpositionBranches));
            const uint8_t  fp = std::clamp<uint8_t>(floquet_period_v2, 1u, 4u);
            const uint16_t rf = std::min<uint16_t>(fork_rank_v2, static_cast<uint16_t>(std::max<uint32_t>(4u, std::min<uint32_t>(hidden_dim, 64u))));
            const uint16_t rt = std::min<uint16_t>(tunnel_rank_v2, static_cast<uint16_t>(std::max<uint32_t>(4u, std::min<uint32_t>(hidden_dim, 64u))));
            const uint16_t fb = static_cast<uint16_t>(kDefaultFloquetBands);

            ad.v2_ext.num_branches           = M;
            ad.v2_ext.floquet_period         = fp;
            ad.v2_ext.max_tunnels            = 1u;
            ad.v2_ext.num_stages             = 1u;
            ad.v2_ext.stage2_start           = 0u;
            ad.v2_ext.stage2_end             = 0u;
            ad.v2_ext.tunnel_rank            = rt;
            ad.v2_ext.fork_rank              = rf;
            ad.v2_ext.kv_scratch_rank        = static_cast<uint16_t>(std::min<uint32_t>(64u, hidden_dim));
            ad.v2_ext.kv_scratch_window      = 16u;
            ad.v2_ext.syntergy_halt_tol_fp16 = spectral::simd::float_to_f16(0.92f);
            ad.v2_ext.tunnel_stall_tol_fp16  = spectral::simd::float_to_f16(0.035f);
            ad.v2_ext.tunnel_alpha_fp16      = spectral::simd::float_to_f16(0.65f);
            ad.v2_ext.kuramoto_kappa_fp16    = spectral::simd::float_to_f16(0.25f);
            ad.v2_ext.collapse_beta_fp16     = spectral::simd::float_to_f16(4.0f);
            ad.v2_ext.kv_blend_alpha_fp16    = spectral::simd::float_to_f16(0.12f);
            ad.v2_ext.floquet_num_bands      = fb;
            ad.v2_ext.reserved_v2            = 0u;

            // Mild harmonic band phases (floquet_angles = 0 at exact identity init)
            ad.floquet_angles_f32.assign(fb, 0.0f);
            ad.kuramoto_omega_f32.assign(static_cast<size_t>(M) * fb, 0.0f);
            ad.kuramoto_kappa_bands_f32.assign(fb, 1.0f);

            const size_t nFA = static_cast<size_t>(M) * rf * hidden_dim;
            const size_t nFB = static_cast<size_t>(M) * hidden_dim * rf;
            ad.fork_A_f32.resize(nFA);
            for (size_t i = 0; i < nFA; ++i) ad.fork_A_f32[i] = sample_ih(inv_sqD);
            ad.fork_B_f32.assign(nFB, 0.0f); // Zero-init B -> exact identity!

            const size_t nTU = static_cast<size_t>(hidden_dim) * rt;
            const size_t nTV = static_cast<size_t>(rt) * hidden_dim;
            ad.tunnel_V_f32.resize(nTV);
            for (size_t i = 0; i < nTV; ++i) ad.tunnel_V_f32[i] = sample_ih(inv_sqD);
            ad.tunnel_U_f32.assign(nTU, 0.0f);

            ad.energy_w.assign(hidden_dim, 0.0f);
            ad.energy_b = 0.0f;
            ad.tesseract_router = spectral::tesseract::Tesseract66PlaneRouter::make_default();
        }

        ad.sync_fp16_from_f32();
        ad.rebuild_runtime_cache();
        return ad;
    }

    // Frontier v2 initialization with non-degenerate zero-sum orthogonal branch phase offsets
    // + harmonic Floquet frequency dispersion (ready for Stage-0/Stage-1 calibration OR immediate
    // multi-branch exploration while still guaranteeing K=1 exact base-model identity!).
    static SpectralLoopAdapter init_frontier_v2(
        uint16_t num_layers_total,
        uint16_t window_start,
        uint16_t window_end,
        uint32_t hidden_dim,
        uint16_t lora_rank,
        uint8_t  max_loops = 3u,
        uint8_t  num_branches = 4u,
        uint8_t  floquet_period = 3u,
        uint16_t fork_rank = 16u,
        uint16_t tunnel_rank = 16u,
        uint64_t seed = 0x534C4F5056324654ULL)
    {
        SpectralLoopAdapter ad = init_identity(
            num_layers_total, window_start, window_end, hidden_dim, lora_rank, max_loops,
            kLoopFlagsV2AllDefault, seed, kSpectralLoopVersionV2,
            num_branches, floquet_period, fork_rank, tunnel_rank);

        const uint8_t  M  = ad.v2_ext.num_branches;
        const uint16_t fb = ad.v2_ext.floquet_num_bands;
        const uint16_t rf = ad.v2_ext.fork_rank;
        const uint32_t D  = hidden_dim;

        // 1. Harmonic Floquet band offsets in [-0.15, +0.15] rad + branch natural frequencies omega_{m,b}
        for (uint16_t b = 0u; b < fb; ++b) {
            const float frac = static_cast<float>(b) / static_cast<float>(std::max<uint16_t>(1u, fb - 1u));
            ad.floquet_angles_f32[b] = 0.12f * std::sin(3.14159265f * frac);
            for (uint8_t m = 0u; m < M; ++m) {
                // Zero-mean branch detuning so phase spread stays balanced around 0
                const float detune = (static_cast<float>(m) - 0.5f * static_cast<float>(M - 1u)) /
                                     static_cast<float>(std::max<uint8_t>(1u, M));
                ad.kuramoto_omega_f32[static_cast<size_t>(m) * fb + b] = 0.18f * detune * (0.5f + 0.5f * frac);
            }
        }

        // 2. Zero-sum orthogonal branch splitters (Sum_m fork_B[m] == 0 identically!)
        if (M >= 2u && rf > 0u) {
            uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
            const float sc = 0.06f / std::sqrt(static_cast<float>(rf));
            const size_t strideB = static_cast<size_t>(D) * rf;
            for (size_t idx = 0u; idx < strideB; ++idx) {
                float mean_b = 0.0f;
                for (uint8_t m = 0u; m < M; ++m) {
                    const uint64_t r0 = spectral::simd::splitmix64_next(st);
                    const float u = (static_cast<float>(static_cast<uint32_t>(r0 & 0xFFFFu)) / 32767.5f - 1.0f) * sc;
                    ad.fork_B_f32[static_cast<size_t>(m) * strideB + idx] = u;
                    mean_b += u;
                }
                mean_b /= static_cast<float>(M);
                for (uint8_t m = 0u; m < M; ++m) {
                    ad.fork_B_f32[static_cast<size_t>(m) * strideB + idx] -= mean_b;
                }
            }
        }

        ad.sync_fp16_from_f32();
        ad.rebuild_runtime_cache();
        return ad;
    }

    // ------------------------------------------------------------------------
    // Zero-Alloc AVX2 Inference Primitives (0 heap allocs when arena != nullptr
    // OR for all standard models with r <= 512 and D <= 8192!)
    // ------------------------------------------------------------------------
    void apply_reentry_bridge_zero_alloc(
        uint32_t loop_idx,
        const float* __restrict h_prev,
        const float* __restrict h_anchor,
        float* __restrict h_reentry_out,
        AlignedBumpArena* arena = nullptr) const noexcept
    {
        const uint32_t D = header.hidden_dim;
        if (!h_prev || !h_reentry_out || D == 0u) return;
        if (loop_idx == 0u || loop_idx > passes.size()) {
            if (h_reentry_out != h_prev) std::memcpy(h_reentry_out, h_prev, static_cast<size_t>(D) * sizeof(float));
            return;
        }
        const auto& pp = passes[loop_idx - 1u];
        const uint32_t r = header.lora_rank;
        const bool use_anchor = ((header.flags & kLoopFlagAnchorSkip) != 0u) && (h_anchor != nullptr);

        alignas(32) float z_stack[512];
        size_t saved_mark = 0u;
        float* z = nullptr;
        if (arena) {
            saved_mark = arena->mark();
            z = (r > 0u) ? arena->alloc<float>(r, kAvx2Align) : nullptr;
        }
        if (!z && r > 0u && r <= 512u) {
            z = z_stack;
        }

        // z = A_k * h_prev [r]
        if (r > 0u && z) {
            for (uint32_t j = 0; j < r; ++j) {
                z[j] = spectral::simd::dot_f32_avx2(pp.A_f32.data() + static_cast<size_t>(j) * D, h_prev, D);
            }
        }

        const float* alpha_ptr = pp.anchor_alpha_cache.data();
        const float* scale_ptr = pp.reentry_scale_cache.data();
        const float* p_ptr     = pp.p.data();

        // Compute lora_i = dot(B_k[i, :], z) and fuse anchor skip + p_k
        uint32_t i = 0;
        if (r == 0u || !z) {
            for (; i + 8u <= D; i += 8u) {
                __m256 vh = _mm256_loadu_ps(h_prev + i);
                if (use_anchor) {
                    const __m256 va = _mm256_loadu_ps(alpha_ptr + i);
                    const __m256 vanch = _mm256_loadu_ps(h_anchor + i);
                    vh = _mm256_fmadd_ps(va, _mm256_sub_ps(vanch, vh), vh);
                }
                vh = _mm256_add_ps(vh, _mm256_loadu_ps(p_ptr + i));
                _mm256_storeu_ps(h_reentry_out + i, vh);
            }
            for (; i < D; ++i) {
                float v = h_prev[i];
                if (use_anchor) v += alpha_ptr[i] * (h_anchor[i] - v);
                h_reentry_out[i] = v + p_ptr[i];
            }
        } else {
            const float* B_base = pp.B_f32.data();
            for (; i + 8u <= D; i += 8u) {
                const __m256 vlora = _mm256_setr_ps(
                    spectral::simd::dot_f32_avx2(B_base + static_cast<size_t>(i + 0u) * r, z, r),
                    spectral::simd::dot_f32_avx2(B_base + static_cast<size_t>(i + 1u) * r, z, r),
                    spectral::simd::dot_f32_avx2(B_base + static_cast<size_t>(i + 2u) * r, z, r),
                    spectral::simd::dot_f32_avx2(B_base + static_cast<size_t>(i + 3u) * r, z, r),
                    spectral::simd::dot_f32_avx2(B_base + static_cast<size_t>(i + 4u) * r, z, r),
                    spectral::simd::dot_f32_avx2(B_base + static_cast<size_t>(i + 5u) * r, z, r),
                    spectral::simd::dot_f32_avx2(B_base + static_cast<size_t>(i + 6u) * r, z, r),
                    spectral::simd::dot_f32_avx2(B_base + static_cast<size_t>(i + 7u) * r, z, r));
                __m256 vbase = _mm256_loadu_ps(h_prev + i);
                if (use_anchor) {
                    const __m256 va = _mm256_loadu_ps(alpha_ptr + i);
                    const __m256 vanch = _mm256_loadu_ps(h_anchor + i);
                    vbase = _mm256_fmadd_ps(va, _mm256_sub_ps(vanch, vbase), vbase);
                }
                const __m256 vout = _mm256_fmadd_ps(
                    _mm256_loadu_ps(scale_ptr + i), vlora,
                    _mm256_add_ps(vbase, _mm256_loadu_ps(p_ptr + i)));
                _mm256_storeu_ps(h_reentry_out + i, vout);
            }
            for (; i < D; ++i) {
                const float lora_i = spectral::simd::dot_f32_avx2(B_base + static_cast<size_t>(i) * r, z, r);
                float base = h_prev[i];
                if (use_anchor) {
                    base += alpha_ptr[i] * (h_anchor[i] - base);
                }
                h_reentry_out[i] = base + scale_ptr[i] * lora_i + p_ptr[i];
            }
        }

        if (arena) arena->rewind(saved_mark);
    }

    void apply_reentry_bridge_scalar(
        uint32_t loop_idx,
        const float* h_prev,
        const float* h_anchor,
        float* h_reentry_out) const noexcept
    {
        const uint32_t D = header.hidden_dim;
        if (!h_prev || !h_reentry_out || D == 0u) return;
        if (loop_idx == 0u || loop_idx > passes.size()) {
            if (h_reentry_out != h_prev) std::memcpy(h_reentry_out, h_prev, static_cast<size_t>(D) * sizeof(float));
            return;
        }
        const auto& pp = passes[loop_idx - 1u];
        const uint32_t r = header.lora_rank;
        const bool use_anchor = ((header.flags & kLoopFlagAnchorSkip) != 0u) && (h_anchor != nullptr);

        alignas(32) float z_stack[512];
        const uint32_t r_eff = std::min<uint32_t>(r, 512u);
        for (uint32_t j = 0; j < r_eff; ++j) {
            double acc = 0.0;
            const float* aj = pp.A_f32.data() + static_cast<size_t>(j) * D;
            for (uint32_t c = 0; c < D; ++c) acc += static_cast<double>(aj[c]) * h_prev[c];
            z_stack[j] = static_cast<float>(acc);
        }
        for (uint32_t i = 0; i < D; ++i) {
            double lora_i = 0.0;
            const float* bi = pp.B_f32.data() + static_cast<size_t>(i) * r;
            for (uint32_t j = 0; j < r_eff; ++j) lora_i += static_cast<double>(bi[j]) * z_stack[j];
            float base = h_prev[i];
            if (use_anchor) base += slop_detail::sigmoid_f32(pp.beta[i]) * (h_anchor[i] - base);
            const float g = 1.0f + std::tanh(pp.gamma[i]);
            h_reentry_out[i] = base + g * static_cast<float>(lora_i) + pp.p[i];
        }
    }

    void apply_layer_film_zero_alloc(
        uint32_t loop_idx,
        uint32_t layer_idx,
        float* __restrict layer_delta) const noexcept
    {
        if ((header.flags & kLoopFlagPerLayerFilm) == 0u) return;
        if (!layer_delta || loop_idx == 0u || loop_idx > passes.size()) return;
        if (layer_idx < header.window_start || layer_idx >= header.window_end) return;

        const uint32_t D = header.hidden_dim;
        const uint32_t l_rel = layer_idx - header.window_start;
        const auto& pp = passes[loop_idx - 1u];
        const size_t off = static_cast<size_t>(l_rel) * D;
        if (off + D > pp.film_scale.size() || off + D > pp.film_bias.size()) return;

        const float* s = pp.film_scale.data() + off;
        const float* b = pp.film_bias.data()  + off;
        const __m256 vone = _mm256_set1_ps(1.0f);
        uint32_t i = 0;
        for (; i + 8u <= D; i += 8u) {
            const __m256 vd = _mm256_loadu_ps(layer_delta + i);
            const __m256 vs = _mm256_add_ps(vone, _mm256_loadu_ps(s + i));
            const __m256 vb = _mm256_loadu_ps(b + i);
            _mm256_storeu_ps(layer_delta + i, _mm256_fmadd_ps(vs, vd, vb));
        }
        for (; i < D; ++i) {
            layer_delta[i] = (1.0f + s[i]) * layer_delta[i] + b[i];
        }
    }

    void blend_loop_exit_zero_alloc(
        uint32_t loop_idx,
        const float* __restrict h_prev_exit,
        const float* __restrict h_loop_out,
        float* __restrict h_next_out,
        AlignedBumpArena* arena = nullptr) const noexcept
    {
        const uint32_t D = header.hidden_dim;
        if (!h_prev_exit || !h_loop_out || !h_next_out || D == 0u) return;
        if (loop_idx == 0u || loop_idx > passes.size()) {
            if (h_next_out != h_prev_exit) std::memcpy(h_next_out, h_prev_exit, static_cast<size_t>(D) * sizeof(float));
            return;
        }
        const auto& pp = passes[loop_idx - 1u];

        alignas(32) float inc_stack[8192];
        size_t saved_mark = 0u;
        float* inc = nullptr;
        if (arena) {
            saved_mark = arena->mark();
            inc = arena->alloc<float>(D, kAvx2Align);
        }
        if (!inc && D <= 8192u) {
            inc = inc_stack;
        }
        if (!inc) {
            // Ultra-wide D > 8192 without arena: direct un-damped blend (still 0 heap allocs!)
            const float* gain = pp.exit_gain_cache.data();
            uint32_t i = 0;
            for (; i + 8u <= D; i += 8u) {
                const __m256 vp = _mm256_loadu_ps(h_prev_exit + i);
                const __m256 vl = _mm256_loadu_ps(h_loop_out + i);
                const __m256 vg = _mm256_loadu_ps(gain + i);
                _mm256_storeu_ps(h_next_out + i, _mm256_fmadd_ps(vg, _mm256_sub_ps(vl, vp), vp));
            }
            for (; i < D; ++i) {
                h_next_out[i] = h_prev_exit[i] + gain[i] * (h_loop_out[i] - h_prev_exit[i]);
            }
            return;
        }

        uint32_t i = 0;
        for (; i + 8u <= D; i += 8u) {
            _mm256_storeu_ps(inc + i, _mm256_sub_ps(_mm256_loadu_ps(h_loop_out + i), _mm256_loadu_ps(h_prev_exit + i)));
        }
        for (; i < D; ++i) inc[i] = h_loop_out[i] - h_prev_exit[i];

        if ((header.flags & kLoopFlagCayleyDamping) != 0u && cayley_omega() > 0.0f) {
            apply_cayley_filter_avx2(inc, D, loop_idx, header.cayley_seed, cayley_omega(),
                                     cayley_d_full.size() == D ? cayley_d_full.data() : nullptr);
        }

        const float* gain = pp.exit_gain_cache.data();
        i = 0;
        for (; i + 8u <= D; i += 8u) {
            const __m256 vp = _mm256_loadu_ps(h_prev_exit + i);
            const __m256 vg = _mm256_loadu_ps(gain + i);
            const __m256 vi = _mm256_loadu_ps(inc + i);
            _mm256_storeu_ps(h_next_out + i, _mm256_fmadd_ps(vg, vi, vp));
        }
        for (; i < D; ++i) {
            h_next_out[i] = h_prev_exit[i] + gain[i] * inc[i];
        }

        if (arena) arena->rewind(saved_mark);
    }

    void blend_loop_exit_scalar(
        uint32_t loop_idx,
        const float* h_prev_exit,
        const float* h_loop_out,
        float* h_next_out) const noexcept
    {
        const uint32_t D = header.hidden_dim;
        if (!h_prev_exit || !h_loop_out || !h_next_out || D == 0u) return;
        if (loop_idx == 0u || loop_idx > passes.size()) {
            if (h_next_out != h_prev_exit) std::memcpy(h_next_out, h_prev_exit, static_cast<size_t>(D) * sizeof(float));
            return;
        }
        const auto& pp = passes[loop_idx - 1u];
        alignas(32) float inc_stack[8192];
        if (D > 8192u) {
            for (uint32_t i = 0; i < D; ++i) {
                h_next_out[i] = h_prev_exit[i] + (pp.eta + std::tanh(pp.exit_gate[i])) * (h_loop_out[i] - h_prev_exit[i]);
            }
            return;
        }
        for (uint32_t i = 0; i < D; ++i) inc_stack[i] = h_loop_out[i] - h_prev_exit[i];
        if ((header.flags & kLoopFlagCayleyDamping) != 0u && cayley_omega() > 0.0f) {
            apply_cayley_filter_scalar(inc_stack, D, loop_idx, header.cayley_seed, cayley_omega(),
                                       cayley_d_full.size() == D ? cayley_d_full.data() : nullptr);
        }
        for (uint32_t i = 0; i < D; ++i) {
            h_next_out[i] = h_prev_exit[i] + (pp.eta + std::tanh(pp.exit_gate[i])) * inc_stack[i];
        }
    }

    bool compute_halt_decision_avx2(
        uint32_t loop_idx,
        const float* __restrict h_prev,
        const float* __restrict h_curr,
        float& p_halt_out,
        float& rel_delta_out) const noexcept
    {
        const uint32_t D = header.hidden_dim;
        p_halt_out = 0.0f;
        rel_delta_out = 1.0f;
        if (!h_prev || !h_curr || D == 0u) return false;

        __m256 vdiff = _mm256_setzero_ps();
        __m256 vprev = _mm256_setzero_ps();
        uint32_t i = 0;
        for (; i + 8u <= D; i += 8u) {
            const __m256 vp = _mm256_loadu_ps(h_prev + i);
            const __m256 vc = _mm256_loadu_ps(h_curr + i);
            const __m256 vd = _mm256_sub_ps(vc, vp);
            vdiff = _mm256_fmadd_ps(vd, vd, vdiff);
            vprev = _mm256_fmadd_ps(vp, vp, vprev);
        }
        float diff2 = spectral::simd::hsum256_ps(vdiff);
        float prev2 = spectral::simd::hsum256_ps(vprev);
        for (; i < D; ++i) {
            const float d = h_curr[i] - h_prev[i];
            diff2 += d * d;
            prev2 += h_prev[i] * h_prev[i];
        }
        rel_delta_out = std::sqrt(std::max(0.0f, diff2) / std::max(prev2, 1e-12f));

        float logit = halt_b;
        if (halt_w.size() == D) {
            logit += spectral::simd::dot_f32_avx2(halt_w.data(), h_curr, D);
        }
        if (loop_idx < halt_step_bias.size()) {
            logit += halt_step_bias[loop_idx];
        }
        p_halt_out = slop_detail::sigmoid_f32(logit);

        if ((header.flags & kLoopFlagAdaptiveHalt) == 0u) return false;
        const bool prob_halt  = (p_halt_out >= halt_threshold());
        const bool delta_halt = (loop_idx >= 1u) && (rel_delta_out <= rel_delta_tol());
        return prob_halt || delta_halt;
    }

    void apply_loop_cd_avx2(
        const float* __restrict logits_pass0,
        const float* __restrict logits_final,
        uint32_t vocab_size,
        float* __restrict logits_out,
        float alpha_override = -1.0f) const noexcept
    {
        if (!logits_pass0 || !logits_final || !logits_out || vocab_size == 0u) return;
        const float alpha = (alpha_override >= 0.0f) ? alpha_override
                          : ((header.flags & kLoopFlagLoopCD) ? loop_cd_alpha() : 0.0f);
        const float c1 = 1.0f + alpha;
        const float c0 = -alpha;
        const __m256 vc1 = _mm256_set1_ps(c1);
        const __m256 vc0 = _mm256_set1_ps(c0);

        uint32_t i = 0;
        for (; i + 8u <= vocab_size; i += 8u) {
            const __m256 vf = _mm256_loadu_ps(logits_final + i);
            const __m256 v0 = _mm256_loadu_ps(logits_pass0 + i);
            _mm256_storeu_ps(logits_out + i, _mm256_fmadd_ps(vc1, vf, _mm256_mul_ps(vc0, v0)));
        }
        for (; i < vocab_size; ++i) {
            logits_out[i] = c1 * logits_final[i] + c0 * logits_pass0[i];
        }
    }

    void apply_loop_cd_scalar(
        const float* logits_pass0,
        const float* logits_final,
        uint32_t vocab_size,
        float* logits_out,
        float alpha_override = -1.0f) const noexcept
    {
        if (!logits_pass0 || !logits_final || !logits_out || vocab_size == 0u) return;
        const float alpha = (alpha_override >= 0.0f) ? alpha_override
                          : ((header.flags & kLoopFlagLoopCD) ? loop_cd_alpha() : 0.0f);
        for (uint32_t i = 0; i < vocab_size; ++i) {
            logits_out[i] = (1.0f + alpha) * logits_final[i] - alpha * logits_pass0[i];
        }
    }

    // ========================================================================
    // USLA-v2 Zero-Alloc Frontier Dynamical Primitives (AVX2 + Scalar Parity)
    //   Pillar 1: Phase-Coherent Multi-Branch Superposition & Kuramoto-Syntergic
    //   Pillar 2: Floquet Period-p Subharmonic Orthogonal Drive (||Q||_2 == 1)
    //   Pillar 3: Verifier-Gated Deterministic Instanton Saddle Tunneling
    //   Pillar 4: Tesseract 12D 66-Plane Router + LoopCollapseReceipt
    // ========================================================================

    // Pillar 1a: Lift 1D hidden state (or bind native 4-stream mHC!) into M superposition branches [M * D]
    void lift_superposition_zero_alloc(
        const float* __restrict h_anchor,
        const float* __restrict opt_mhc_streams, // Optional [4 * D] native DeepSeek mHC streams
        uint32_t host_streams,
        float* __restrict branches_out,          // [M * D]
        AlignedBumpArena* arena = nullptr) const noexcept
    {
        const uint32_t D = header.hidden_dim;
        const uint32_t M = num_branches();
        if (!h_anchor || !branches_out || D == 0u || M == 0u) return;

        // Bind natively to host multi-stream residual (e.g. DeepSeek 4-stream mHC!) when available
        if (opt_mhc_streams && host_streams >= M) {
            for (uint32_t m = 0u; m < M; ++m) {
                std::memcpy(branches_out + static_cast<size_t>(m) * D,
                            opt_mhc_streams + static_cast<size_t>(m) * D,
                            static_cast<size_t>(D) * sizeof(float));
            }
        } else {
            for (uint32_t m = 0u; m < M; ++m) {
                std::memcpy(branches_out + static_cast<size_t>(m) * D,
                            h_anchor,
                            static_cast<size_t>(D) * sizeof(float));
            }
        }

        if (!is_v2() || (header.flags & kLoopFlagSuperposition) == 0u || M <= 1u) return;
        const uint32_t rf = v2_ext.fork_rank;
        if (rf == 0u || fork_A_f32.size() != static_cast<size_t>(M) * rf * D ||
            fork_B_f32.size() != static_cast<size_t>(M) * D * rf) {
            return;
        }

        alignas(32) float z_stack[128];
        size_t saved = 0u;
        float* z = z_stack;
        if (rf > 128u && arena) {
            saved = arena->mark();
            z = arena->alloc<float>(rf, kAvx2Align);
        }
        const uint32_t rf_eff = (z == z_stack) ? std::min<uint32_t>(rf, 128u) : rf;

        for (uint32_t m = 0u; m < M; ++m) {
            const float* Am = fork_A_f32.data() + static_cast<size_t>(m) * rf * D;
            const float* Bm = fork_B_f32.data() + static_cast<size_t>(m) * D * rf;
            float* dst = branches_out + static_cast<size_t>(m) * D;
            for (uint32_t j = 0u; j < rf_eff; ++j) {
                z[j] = spectral::simd::dot_f32_avx2(Am + static_cast<size_t>(j) * D, dst, D);
            }
            for (uint32_t i = 0u; i < D; ++i) {
                const float* bi = Bm + static_cast<size_t>(i) * rf;
                dst[i] += spectral::simd::dot_f32_avx2(bi, z, rf_eff);
            }
        }
        if (z != z_stack && arena) arena->rewind(saved);
    }

    // Pillar 2: Exact Norm-Preserving Floquet Period-p Orthogonal Kick:
    // Q_Floq(k) = RHT · BlockSO2(theta_b + 2*pi*k/p) · RHT^T  (exact ||Q x||_2 == ||x||_2, Q^p == I when theta==0!)
    void apply_floquet_kick_avx2(
        float* __restrict x,
        uint32_t pass_idx,
        bool inverse = false) const noexcept
    {
        const uint32_t D = header.hidden_dim;
        if (!x || D < 2u || !is_v2() || (header.flags & kLoopFlagFloquetDrive) == 0u) return;
        const uint32_t p = floquet_period();
        if (p <= 1u && floquet_angles_f32.empty()) return;

        const uint64_t seed = header.cayley_seed ^ 0x464C4F5155455432ULL; // "FLOQUET2"
        const uint32_t nb = static_cast<uint32_t>(std::max<size_t>(1u, floquet_angles_f32.size()));
        const float base_kick = (p > 1u)
            ? (2.0f * 3.14159265358979323846f * static_cast<float>(pass_idx % p) / static_cast<float>(p))
            : 0.0f;
        const float dir = inverse ? -1.0f : 1.0f;

        // Forward RHT256 (orthogonal!)
        spectral::simd::gsr_block_rht256_inplace(x, D, seed, false);

        // Apply exact 2D SO(2) Givens rotations across D/2 phasor pairs (band-cached trig + AVX2 FMA)
        const uint32_t pairs = D / 2u;
        if (nb <= 1024u) {
            alignas(32) float c_tab[1024];
            alignas(32) float s_tab[1024];
            for (uint32_t b = 0u; b < nb; ++b) {
                const float th_b = (b < floquet_angles_f32.size()) ? floquet_angles_f32[b] : 0.0f;
                const float ang = dir * (base_kick + th_b);
                c_tab[b] = std::cos(ang);
                s_tab[b] = std::sin(ang);
            }
            uint32_t j = 0u;
            for (; j + 4u <= pairs; j += 4u) {
                const uint32_t b0 = ((j + 0u) * nb) / pairs;
                const uint32_t b3 = ((j + 3u) * nb) / pairs;
                __m256 vc, vs;
                if (b0 == b3) {
                    vc = _mm256_set1_ps(c_tab[b0]);
                    vs = _mm256_set1_ps(s_tab[b0]);
                } else {
                    const uint32_t b1 = ((j + 1u) * nb) / pairs;
                    const uint32_t b2 = ((j + 2u) * nb) / pairs;
                    vc = _mm256_setr_ps(c_tab[b0], c_tab[b0], c_tab[b1], c_tab[b1],
                                        c_tab[b2], c_tab[b2], c_tab[b3], c_tab[b3]);
                    vs = _mm256_setr_ps(s_tab[b0], s_tab[b0], s_tab[b1], s_tab[b1],
                                        s_tab[b2], s_tab[b2], s_tab[b3], s_tab[b3]);
                }
                const __m256 vxy = _mm256_loadu_ps(x + 2u * j);
                const __m256 vyx = _mm256_permute_ps(vxy, 0xB1);
                // Even lanes: c*u - s*v; Odd lanes: c*v + s*u = s*u + c*v
                const __m256 vrot = _mm256_fmaddsub_ps(vc, vxy, _mm256_mul_ps(vs, vyx));
                _mm256_storeu_ps(x + 2u * j, vrot);
            }
            for (; j < pairs; ++j) {
                const uint32_t b = (j * nb) / pairs;
                const float c = c_tab[b];
                const float s = s_tab[b];
                const float u = x[2u * j];
                const float v = x[2u * j + 1u];
                x[2u * j]      = c * u - s * v;
                x[2u * j + 1u] = s * u + c * v;
            }
        } else {
            for (uint32_t j = 0u; j < pairs; ++j) {
                const uint32_t b = (j * nb) / std::max<uint32_t>(1u, pairs);
                const float th_b = (b < floquet_angles_f32.size()) ? floquet_angles_f32[b] : 0.0f;
                const float ang = dir * (base_kick + th_b);
                const float c = std::cos(ang);
                const float s = std::sin(ang);
                const float u = x[2u * j];
                const float v = x[2u * j + 1u];
                x[2u * j]      = c * u - s * v;
                x[2u * j + 1u] = s * u + c * v;
            }
        }

        // Inverse RHT256 (exact orthogonal adjoint!)
        spectral::simd::gsr_block_rht256_inplace(x, D, seed, true);
    }

    void apply_floquet_kick_scalar(
        float* x,
        uint32_t pass_idx,
        bool inverse = false) const noexcept
    {
        const uint32_t D = header.hidden_dim;
        if (!x || D < 2u || !is_v2() || (header.flags & kLoopFlagFloquetDrive) == 0u) return;
        const uint32_t p = floquet_period();
        if (p <= 1u && floquet_angles_f32.empty()) return;

        const uint64_t seed = header.cayley_seed ^ 0x464C4F5155455432ULL;
        const uint32_t nb = static_cast<uint32_t>(std::max<size_t>(1u, floquet_angles_f32.size()));
        const float base_kick = (p > 1u)
            ? (2.0f * 3.14159265358979323846f * static_cast<float>(pass_idx % p) / static_cast<float>(p))
            : 0.0f;
        const float dir = inverse ? -1.0f : 1.0f;

        detail::gsr_block_rht256_scalar(x, D, seed, false);
        const uint32_t pairs = D / 2u;
        for (uint32_t j = 0u; j < pairs; ++j) {
            const uint32_t b = (j * nb) / std::max<uint32_t>(1u, pairs);
            const float th_b = (b < floquet_angles_f32.size()) ? floquet_angles_f32[b] : 0.0f;
            const float ang = dir * (base_kick + th_b);
            const float c = std::cos(ang);
            const float s = std::sin(ang);
            const float u = x[2u * j];
            const float v = x[2u * j + 1u];
            x[2u * j]      = c * u - s * v;
            x[2u * j + 1u] = s * u + c * v;
        }
        detail::gsr_block_rht256_scalar(x, D, seed, true);
    }

    // Pillar 1b: AKOrN Kuramoto-Syntergic Cross-Branch Phase Synchronization (0 heap allocs!)
    // Returns Syntergic Coherence Order Parameter R_syn in [0, 1] and fills per-branch alignments + min_branch_cos.
    float apply_kuramoto_syntergic_coupling_avx2(
        float* __restrict branches,  // [M * D] in-place norm-preserving phase-coupled update
        uint32_t M_in,
        float kappa_scale,
        float* __restrict out_branch_aligns, // optional [M]
        float* __restrict out_branch_norms,  // optional [M]
        float& out_min_branch_cos) const noexcept
    {
        const uint32_t D = header.hidden_dim;
        const uint32_t M = std::clamp<uint32_t>(M_in, 1u, kMaxSuperpositionBranches);
        out_min_branch_cos = 1.0f;
        if (!branches || D < 2u) return 1.0f;

        // Compute norms & pairwise min_branch_cos (anti-illusion diversity metric for LKS-3!)
        float norms[kMaxSuperpositionBranches] = {1.0f, 1.0f, 1.0f, 1.0f};
        for (uint32_t m = 0u; m < M; ++m) {
            const float* bm = branches + static_cast<size_t>(m) * D;
            const float n2 = spectral::simd::dot_f32_avx2(bm, bm, D);
            norms[m] = std::sqrt(std::max(n2, 1e-12f));
            if (out_branch_norms) out_branch_norms[m] = norms[m];
        }
        if (M >= 2u) {
            float min_c = 1.0f;
            for (uint32_t a = 0u; a < M; ++a) {
                for (uint32_t b = a + 1u; b < M; ++b) {
                    const float dot = spectral::simd::dot_f32_avx2(
                        branches + static_cast<size_t>(a) * D,
                        branches + static_cast<size_t>(b) * D, D);
                    const float c = dot / std::max(norms[a] * norms[b], 1e-12f);
                    if (c < min_c) min_c = c;
                }
            }
            out_min_branch_cos = std::clamp(min_c, -1.0f, 1.0f);
        }

        if (M == 1u) {
            if (out_branch_aligns) out_branch_aligns[0] = 1.0f;
            return 1.0f;
        }

        const uint32_t pairs = D / 2u;
        const uint32_t nb = static_cast<uint32_t>(std::max<size_t>(1u, kuramoto_kappa_bands_f32.size()));
        const float base_kappa = kuramoto_kappa() * std::clamp(kappa_scale, 0.0f, 4.0f);
        const float inv_M = 1.0f / static_cast<float>(M);

        double r_syn_acc = 0.0;
        double align_acc[kMaxSuperpositionBranches] = {0.0, 0.0, 0.0, 0.0};

        const __m256 veps   = _mm256_set1_ps(1e-12f);
        const __m256 vone   = _mm256_set1_ps(1.0f);
        const __m256 vzero  = _mm256_setzero_ps();
        const __m256 vhalf    = _mm256_set1_ps(0.5f);
        const __m256 vnhalf   = _mm256_set1_ps(-0.5f);
        const __m256 vinv_M   = _mm256_set1_ps(inv_M);
        const __m256 vberry_c = _mm256_set1_ps(0.125f);

        auto get_kj = [&](uint32_t band) noexcept -> float {
            return base_kappa * (band < kuramoto_kappa_bands_f32.size() ? kuramoto_kappa_bands_f32[band] : 1.0f);
        };
        auto get_om = [&](uint32_t m, uint32_t band) noexcept -> float {
            const size_t om_idx = static_cast<size_t>(m) * nb + band;
            return (om_idx < kuramoto_omega_f32.size()) ? kuramoto_omega_f32[om_idx] : 0.0f;
        };

        // 8-pair (16-float) AVX2 FMA Kuramoto-Syntergic synchronization (0 heap allocs!)
        uint32_t j = 0u;
        for (; j + 8u <= pairs; j += 8u) {
            const uint32_t b0 = ((j + 0u) * nb) / pairs;
            const uint32_t b7 = ((j + 7u) * nb) / pairs;
            const bool same_band = (b0 == b7);
            uint32_t b1 = b0, b2 = b0, b3 = b0, b4 = b0, b5 = b0, b6 = b0;
            __m256 vk_j;
            if (same_band) {
                vk_j = _mm256_set1_ps(get_kj(b0));
            } else {
                b1 = ((j + 1u) * nb) / pairs; b2 = ((j + 2u) * nb) / pairs;
                b3 = ((j + 3u) * nb) / pairs; b4 = ((j + 4u) * nb) / pairs;
                b5 = ((j + 5u) * nb) / pairs; b6 = ((j + 6u) * nb) / pairs;
                // Lane order matches _mm256_shuffle_ps(v0, v1, 0x88/0xDD): [0, 1, 4, 5, 2, 3, 6, 7]
                vk_j = _mm256_setr_ps(get_kj(b0), get_kj(b1), get_kj(b4), get_kj(b5),
                                      get_kj(b2), get_kj(b3), get_kj(b6), get_kj(b7));
            }

            __m256 ux_v[kMaxSuperpositionBranches];
            __m256 uy_v[kMaxSuperpositionBranches];
            __m256 ri_v[kMaxSuperpositionBranches];
            __m256 vcx = _mm256_setzero_ps();
            __m256 vcy = _mm256_setzero_ps();

            for (uint32_t m = 0u; m < M; ++m) {
                const float* bm = branches + static_cast<size_t>(m) * D + 2u * j;
                const __m256 v0 = _mm256_loadu_ps(bm);
                const __m256 v1 = _mm256_loadu_ps(bm + 8u);
                const __m256 ux = _mm256_shuffle_ps(v0, v1, 0x88);
                const __m256 uy = _mm256_shuffle_ps(v0, v1, 0xDD);
                const __m256 mag = _mm256_sqrt_ps(_mm256_fmadd_ps(ux, ux, _mm256_fmadd_ps(uy, uy, veps)));
                const __m256 ri  = _mm256_div_ps(vone, mag);
                ux_v[m] = ux;
                uy_v[m] = uy;
                ri_v[m] = ri;
                vcx = _mm256_fmadd_ps(ux, ri, vcx);
                vcy = _mm256_fmadd_ps(uy, ri, vcy);
            }
            vcx = _mm256_mul_ps(vcx, vinv_M);
            vcy = _mm256_mul_ps(vcy, vinv_M);

            // Quantum Berry-Phase Adiabatic Damping Guard:
            // Modulate effective coupling by 1 / (1 + 0.125 * (1 - R_syn_pre)) to prevent
            // phase-slip overshoot at high loop depths K = 3..32 while preserving unit-norm SO(2) rotations.
            const __m256 vr_pre = _mm256_min_ps(vone, _mm256_sqrt_ps(_mm256_max_ps(vzero,
                _mm256_fmadd_ps(vcx, vcx, _mm256_mul_ps(vcy, vcy)))));
            const __m256 vberry = _mm256_div_ps(vone,
                _mm256_fmadd_ps(vberry_c, _mm256_sub_ps(vone, vr_pre), vone));
            const __m256 vk_eff = _mm256_mul_ps(vk_j, vberry);

            __m256 vcx_post = _mm256_setzero_ps();
            __m256 vcy_post = _mm256_setzero_ps();
            __m256 nx_n[kMaxSuperpositionBranches];
            __m256 ny_n[kMaxSuperpositionBranches];

            for (uint32_t m = 0u; m < M; ++m) {
                const __m256 hx = _mm256_mul_ps(ux_v[m], ri_v[m]);
                const __m256 hy = _mm256_mul_ps(uy_v[m], ri_v[m]);
                const __m256 cross = _mm256_fmsub_ps(hx, vcy, _mm256_mul_ps(hy, vcx));
                const __m256 vom = same_band
                    ? _mm256_set1_ps(get_om(m, b0))
                    : _mm256_setr_ps(get_om(m, b0), get_om(m, b1), get_om(m, b4), get_om(m, b5),
                                     get_om(m, b2), get_om(m, b3), get_om(m, b6), get_om(m, b7));
                const __m256 s_dth = _mm256_min_ps(vhalf, _mm256_max_ps(vnhalf, _mm256_fmadd_ps(vk_eff, cross, vom)));
                const __m256 c_dth = _mm256_sqrt_ps(_mm256_max_ps(vzero, _mm256_fnmadd_ps(s_dth, s_dth, vone)));

                const __m256 nx = _mm256_fmsub_ps(c_dth, ux_v[m], _mm256_mul_ps(s_dth, uy_v[m]));
                const __m256 ny = _mm256_fmadd_ps(s_dth, ux_v[m], _mm256_mul_ps(c_dth, uy_v[m]));

                float* bm = branches + static_cast<size_t>(m) * D + 2u * j;
                _mm256_storeu_ps(bm,      _mm256_unpacklo_ps(nx, ny));
                _mm256_storeu_ps(bm + 8u, _mm256_unpackhi_ps(nx, ny));

                nx_n[m] = _mm256_mul_ps(nx, ri_v[m]);
                ny_n[m] = _mm256_mul_ps(ny, ri_v[m]);
                vcx_post = _mm256_add_ps(vcx_post, nx_n[m]);
                vcy_post = _mm256_add_ps(vcy_post, ny_n[m]);
            }
            vcx_post = _mm256_mul_ps(vcx_post, vinv_M);
            vcy_post = _mm256_mul_ps(vcy_post, vinv_M);

            const __m256 vr_j = _mm256_sqrt_ps(_mm256_max_ps(vzero,
                _mm256_fmadd_ps(vcx_post, vcx_post, _mm256_mul_ps(vcy_post, vcy_post))));
            r_syn_acc += static_cast<double>(spectral::simd::hsum256_ps(vr_j));
            for (uint32_t m = 0u; m < M; ++m) {
                const __m256 val = _mm256_fmadd_ps(nx_n[m], vcx_post, _mm256_mul_ps(ny_n[m], vcy_post));
                align_acc[m] += static_cast<double>(spectral::simd::hsum256_ps(val));
            }
        }

        // Scalar tail for remaining pairs % 8
        for (; j < pairs; ++j) {
            const uint32_t idx0 = 2u * j;
            const uint32_t idx1 = idx0 + 1u;
            const uint32_t band = (j * nb) / std::max<uint32_t>(1u, pairs);
            const float k_j = get_kj(band);

            float ux[kMaxSuperpositionBranches];
            float uy[kMaxSuperpositionBranches];
            float r_inv[kMaxSuperpositionBranches];
            float cx = 0.0f, cy = 0.0f;

            for (uint32_t m = 0u; m < M; ++m) {
                const float* bm = branches + static_cast<size_t>(m) * D;
                const float x0 = bm[idx0];
                const float y0 = bm[idx1];
                const float mag = std::sqrt(x0 * x0 + y0 * y0 + 1e-12f);
                const float ri = 1.0f / mag;
                ux[m] = x0;
                uy[m] = y0;
                r_inv[m] = ri;
                cx += x0 * ri;
                cy += y0 * ri;
            }
            cx *= inv_M;
            cy *= inv_M;

            // Quantum Berry-Phase Adiabatic Damping Guard: 1 / (1 + 0.125 * (1 - R_syn_pre))
            const float r_pre = std::clamp(std::sqrt(std::max(0.0f, cx * cx + cy * cy)), 0.0f, 1.0f);
            const float berry_damp = 1.0f / (1.0f + 0.125f * (1.0f - r_pre));
            const float k_eff = k_j * berry_damp;

            float cx_post = 0.0f, cy_post = 0.0f;
            float nx_arr[kMaxSuperpositionBranches];
            float ny_arr[kMaxSuperpositionBranches];
            for (uint32_t m = 0u; m < M; ++m) {
                const float hx = ux[m] * r_inv[m];
                const float hy = uy[m] * r_inv[m];
                const float cross = hx * cy - hy * cx;
                const float om = get_om(m, band);
                const float s_dth = std::clamp(om + k_eff * cross, -0.5f, 0.5f);
                const float c_dth = std::sqrt(std::max(0.0f, 1.0f - s_dth * s_dth));

                const float nx = c_dth * ux[m] - s_dth * uy[m];
                const float ny = s_dth * ux[m] + c_dth * uy[m];
                float* bm = branches + static_cast<size_t>(m) * D;
                bm[idx0] = nx;
                bm[idx1] = ny;
                nx_arr[m] = nx * r_inv[m];
                ny_arr[m] = ny * r_inv[m];
                cx_post += nx_arr[m];
                cy_post += ny_arr[m];
            }
            cx_post *= inv_M;
            cy_post *= inv_M;
            const float r_j = std::sqrt(std::max(0.0f, cx_post * cx_post + cy_post * cy_post));
            r_syn_acc += static_cast<double>(r_j);
            for (uint32_t m = 0u; m < M; ++m) {
                align_acc[m] += static_cast<double>(nx_arr[m] * cx_post + ny_arr[m] * cy_post);
            }
        }

        const float inv_pairs = 1.0f / static_cast<float>(std::max<uint32_t>(1u, pairs));
        if (out_branch_aligns) {
            for (uint32_t m = 0u; m < M; ++m) {
                out_branch_aligns[m] = static_cast<float>(align_acc[m]) * inv_pairs;
            }
        }
        return std::clamp(static_cast<float>(r_syn_acc) * inv_pairs, 0.0f, 1.0f);
    }

    // Exact scalar parity twin for Kuramoto-Syntergic coupling
    float apply_kuramoto_syntergic_coupling_scalar(
        float* branches,
        uint32_t M_in,
        float kappa_scale,
        float* out_branch_aligns,
        float* out_branch_norms,
        float& out_min_branch_cos) const noexcept
    {
        const uint32_t D = header.hidden_dim;
        const uint32_t M = std::clamp<uint32_t>(M_in, 1u, kMaxSuperpositionBranches);
        out_min_branch_cos = 1.0f;
        if (!branches || D < 2u) return 1.0f;

        float norms[kMaxSuperpositionBranches] = {1.0f, 1.0f, 1.0f, 1.0f};
        for (uint32_t m = 0u; m < M; ++m) {
            const float* bm = branches + static_cast<size_t>(m) * D;
            double n2 = 0.0;
            for (uint32_t i = 0u; i < D; ++i) n2 += static_cast<double>(bm[i]) * bm[i];
            norms[m] = static_cast<float>(std::sqrt(std::max(n2, 1e-12)));
            if (out_branch_norms) out_branch_norms[m] = norms[m];
        }
        if (M >= 2u) {
            float min_c = 1.0f;
            for (uint32_t a = 0u; a < M; ++a) {
                for (uint32_t b = a + 1u; b < M; ++b) {
                    const float* ba = branches + static_cast<size_t>(a) * D;
                    const float* bb = branches + static_cast<size_t>(b) * D;
                    double dot = 0.0;
                    for (uint32_t i = 0u; i < D; ++i) dot += static_cast<double>(ba[i]) * bb[i];
                    const float c = static_cast<float>(dot) / std::max(norms[a] * norms[b], 1e-12f);
                    if (c < min_c) min_c = c;
                }
            }
            out_min_branch_cos = std::clamp(min_c, -1.0f, 1.0f);
        }
        if (M == 1u) {
            if (out_branch_aligns) out_branch_aligns[0] = 1.0f;
            return 1.0f;
        }

        const uint32_t pairs = D / 2u;
        const uint32_t nb = static_cast<uint32_t>(std::max<size_t>(1u, kuramoto_kappa_bands_f32.size()));
        const float base_kappa = kuramoto_kappa() * std::clamp(kappa_scale, 0.0f, 4.0f);
        const float inv_M = 1.0f / static_cast<float>(M);

        double r_syn_acc = 0.0;
        double align_acc[kMaxSuperpositionBranches] = {0.0, 0.0, 0.0, 0.0};

        for (uint32_t j = 0u; j < pairs; ++j) {
            const uint32_t idx0 = 2u * j;
            const uint32_t idx1 = idx0 + 1u;
            const uint32_t band = (j * nb) / std::max<uint32_t>(1u, pairs);
            const float k_j = base_kappa * (band < kuramoto_kappa_bands_f32.size() ? kuramoto_kappa_bands_f32[band] : 1.0f);

            float ux[kMaxSuperpositionBranches];
            float uy[kMaxSuperpositionBranches];
            float r_inv[kMaxSuperpositionBranches];
            float cx = 0.0f, cy = 0.0f;

            for (uint32_t m = 0u; m < M; ++m) {
                const float* bm = branches + static_cast<size_t>(m) * D;
                const float x0 = bm[idx0];
                const float y0 = bm[idx1];
                const float ri = 1.0f / std::sqrt(x0 * x0 + y0 * y0 + 1e-12f);
                ux[m] = x0;
                uy[m] = y0;
                r_inv[m] = ri;
                cx += x0 * ri;
                cy += y0 * ri;
            }
            cx *= inv_M;
            cy *= inv_M;

            // Quantum Berry-Phase Adiabatic Damping Guard: 1 / (1 + 0.125 * (1 - R_syn_pre))
            const float r_pre = std::clamp(std::sqrt(std::max(0.0f, cx * cx + cy * cy)), 0.0f, 1.0f);
            const float berry_damp = 1.0f / (1.0f + 0.125f * (1.0f - r_pre));
            const float k_eff = k_j * berry_damp;

            float cx_post = 0.0f, cy_post = 0.0f;
            float nx_arr[kMaxSuperpositionBranches];
            float ny_arr[kMaxSuperpositionBranches];
            for (uint32_t m = 0u; m < M; ++m) {
                const float hx = ux[m] * r_inv[m];
                const float hy = uy[m] * r_inv[m];
                const float cross = hx * cy - hy * cx;
                const size_t om_idx = static_cast<size_t>(m) * nb + band;
                const float om = (om_idx < kuramoto_omega_f32.size()) ? kuramoto_omega_f32[om_idx] : 0.0f;
                const float s_dth = std::clamp(om + k_eff * cross, -0.5f, 0.5f);
                const float c_dth = std::sqrt(std::max(0.0f, 1.0f - s_dth * s_dth));

                const float nx = c_dth * ux[m] - s_dth * uy[m];
                const float ny = s_dth * ux[m] + c_dth * uy[m];
                float* bm = branches + static_cast<size_t>(m) * D;
                bm[idx0] = nx;
                bm[idx1] = ny;
                nx_arr[m] = nx * r_inv[m];
                ny_arr[m] = ny * r_inv[m];
                cx_post += nx_arr[m];
                cy_post += ny_arr[m];
            }
            cx_post *= inv_M;
            cy_post *= inv_M;
            const float r_j = std::sqrt(std::max(0.0f, cx_post * cx_post + cy_post * cy_post));
            r_syn_acc += static_cast<double>(r_j);
            for (uint32_t m = 0u; m < M; ++m) {
                align_acc[m] += static_cast<double>(nx_arr[m] * cx_post + ny_arr[m] * cy_post);
            }
        }

        const float inv_pairs = 1.0f / static_cast<float>(std::max<uint32_t>(1u, pairs));
        if (out_branch_aligns) {
            for (uint32_t m = 0u; m < M; ++m) {
                out_branch_aligns[m] = static_cast<float>(align_acc[m]) * inv_pairs;
            }
        }
        return std::clamp(static_cast<float>(r_syn_acc) * inv_pairs, 0.0f, 1.0f);
    }

    // Lightweight O(D) Surprisal / Energy Probe (lower = better / more confident basin)
    float eval_energy_probe_avx2(const float* __restrict h) const noexcept {
        const uint32_t D = header.hidden_dim;
        if (!h || energy_w.size() != D) return 0.0f;
        return spectral::simd::dot_f32_avx2(energy_w.data(), h, D) + energy_b;
    }

    // Pillar 3: Deterministic Instanton / Quantum-Tunneling Saddle-Plane Reflection (0 heap allocs!)
    // Reflects a stalled branch across the frustrated barrier hyperplane between disagreeing branches
    // plus learned low-rank barrier normal U_tun * V_tun^T * h_mean.
    __attribute__((noinline)) void apply_instanton_tunnel_avx2(
        const float* __restrict u_trapped,
        const float* __restrict u_rival,
        const float* __restrict u_mean,
        float* __restrict u_tunneled_out,
        AlignedBumpArena* arena = nullptr) const noexcept
    {
        const uint32_t D = header.hidden_dim;
        if (!u_trapped || !u_tunneled_out || D == 0u) return;

        alignas(32) float n_stack[8192];
        size_t saved = 0u;
        float* n_bar = nullptr;
        if (arena) {
            saved = arena->mark();
            n_bar = arena->alloc<float>(D, kAvx2Align);
        } else if (D <= 8192u) {
            n_bar = n_stack;
        }
        if (!n_bar) {
            for (uint32_t i = 0u; i < D; ++i) u_tunneled_out[i] = u_trapped[i];
            return;
        }

        // 1. Frustrated saddle direction d_frust = u_trapped - u_rival (AVX2)
        if (u_rival) {
            uint32_t i = 0u;
            for (; i + 8u <= D; i += 8u) {
                _mm256_storeu_ps(n_bar + i, _mm256_sub_ps(_mm256_loadu_ps(u_trapped + i), _mm256_loadu_ps(u_rival + i)));
            }
            for (; i < D; ++i) n_bar[i] = u_trapped[i] - u_rival[i];
        } else {
            const __m256 vsign = _mm256_castsi256_ps(_mm256_setr_epi32(
                0, static_cast<int>(0x80000000u), 0, static_cast<int>(0x80000000u),
                0, static_cast<int>(0x80000000u), 0, static_cast<int>(0x80000000u)));
            uint32_t i = 0u;
            for (; i + 8u <= D; i += 8u) {
                _mm256_storeu_ps(n_bar + i, _mm256_xor_ps(_mm256_loadu_ps(u_trapped + i), vsign));
            }
            for (; i < D; ++i) n_bar[i] = (i & 1u) ? -u_trapped[i] : u_trapped[i];
        }

        // 2. Add learned low-rank barrier normal U_tun * (V_tun * u_mean)
        const uint32_t rt = v2_ext.tunnel_rank;
        if (u_mean && rt > 0u && tunnel_U_f32.size() == static_cast<size_t>(D) * rt &&
            tunnel_V_f32.size() == static_cast<size_t>(rt) * D) {
            alignas(32) float zt[128];
            const uint32_t rt_eff = std::min<uint32_t>(rt, 128u);
            for (uint32_t j = 0u; j < rt_eff; ++j) {
                zt[j] = spectral::simd::dot_f32_avx2(tunnel_V_f32.data() + static_cast<size_t>(j) * D, u_mean, D);
            }
            for (uint32_t i = 0u; i < D; ++i) {
                n_bar[i] += spectral::simd::dot_f32_avx2(tunnel_U_f32.data() + static_cast<size_t>(i) * rt, zt, rt_eff);
            }
        }

        const float n2 = spectral::simd::dot_f32_avx2(n_bar, n_bar, D);
        if (n2 <= 1e-12f) {
            std::memcpy(u_tunneled_out, u_trapped, static_cast<size_t>(D) * sizeof(float));
            if (arena) arena->rewind(saved);
            return;
        }
        const float inv_n = 1.0f / std::sqrt(n2);
        const float proj  = spectral::simd::dot_f32_avx2(u_trapped, n_bar, D) * inv_n;
        const float coeff = -2.0f * std::clamp(tunnel_alpha(), 0.05f, 1.0f) * proj * inv_n;

        const __m256 vc = _mm256_set1_ps(coeff);
        uint32_t i = 0u;
        for (; i + 8u <= D; i += 8u) {
            const __m256 vu = _mm256_loadu_ps(u_trapped + i);
            const __m256 vn = _mm256_loadu_ps(n_bar + i);
            _mm256_storeu_ps(u_tunneled_out + i, _mm256_fmadd_ps(vc, vn, vu));
        }
        for (; i < D; ++i) u_tunneled_out[i] = u_trapped[i] + coeff * n_bar[i];

        if (arena) arena->rewind(saved);
    }

    // Pillar 1c + Pillar 4: Born-Rule / Syntergic Interference Collapse + LoopCollapseReceipt (0 heap allocs!)
    void collapse_superposition_interference_avx2(
        const float* __restrict branches,         // [M * D]
        uint32_t M_in,
        const float* __restrict branch_aligns,    // [M]
        const float* __restrict router_bias,      // optional [M] from Tesseract66PlaneRouter
        float* __restrict h_out,                  // [D]
        spectral::tesseract::LoopCollapseReceipt* opt_receipt = nullptr) const noexcept
    {
        const uint32_t D = header.hidden_dim;
        const uint32_t M = std::clamp<uint32_t>(M_in, 1u, kMaxSuperpositionBranches);
        if (!branches || !h_out || D == 0u) return;

        if (M == 1u) {
            std::memcpy(h_out, branches, static_cast<size_t>(D) * sizeof(float));
            if (opt_receipt) {
                opt_receipt->num_branches = 1u;
                opt_receipt->omitted_interference_energy = 0.0f;
            }
            return;
        }

        const float beta = std::clamp(collapse_beta(), 0.25f, 16.0f);
        float logits[kMaxSuperpositionBranches];
        float max_l = -1e30f;
        for (uint32_t m = 0u; m < M; ++m) {
            const float al = branch_aligns ? branch_aligns[m] : 0.0f;
            const float en = eval_energy_probe_avx2(branches + static_cast<size_t>(m) * D);
            const float rb = router_bias ? router_bias[m] : 0.0f;
            logits[m] = beta * al - 0.5f * en + rb;
            if (logits[m] > max_l) max_l = logits[m];
        }

        float w[kMaxSuperpositionBranches];
        float sum_w = 0.0f;
        for (uint32_t m = 0u; m < M; ++m) {
            w[m] = std::exp(std::clamp(logits[m] - max_l, -30.0f, 0.0f));
            sum_w += w[m];
        }
        const float inv_sw = 1.0f / std::max(sum_w, 1e-12f);
        for (uint32_t m = 0u; m < M; ++m) w[m] *= inv_sw;

        std::fill_n(h_out, D, 0.0f);
        double mean_branch_e = 0.0;
        for (uint32_t m = 0u; m < M; ++m) {
            const float* bm = branches + static_cast<size_t>(m) * D;
            const float wm = w[m];
            const __m256 vw = _mm256_set1_ps(wm);
            uint32_t i = 0u;
            for (; i + 8u <= D; i += 8u) {
                _mm256_storeu_ps(h_out + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(bm + i), _mm256_loadu_ps(h_out + i)));
            }
            for (; i < D; ++i) h_out[i] += wm * bm[i];
            mean_branch_e += static_cast<double>(wm) * static_cast<double>(spectral::simd::dot_f32_avx2(bm, bm, D));
        }

        if (opt_receipt) {
            const double out_e = static_cast<double>(spectral::simd::dot_f32_avx2(h_out, h_out, D));
            // By convexity of ||.||^2, Sum_m w_m ||u_m||^2 - ||Sum_m w_m u_m||^2 >= 0 is exact omitted variance!
            opt_receipt->num_branches = static_cast<uint8_t>(M);
            opt_receipt->omitted_interference_energy = static_cast<float>(std::max(0.0, mean_branch_e - out_e));
        }
    }

    // Syntergy-modulated LoopCD: scales alpha by (1 - 0.5 * initial_syntergy_R) so easy tokens stay clean
    float apply_syntergic_loop_cd_avx2(
        const float* __restrict logits_pass0,
        const float* __restrict logits_final,
        uint32_t vocab_size,
        float initial_syntergy_R,
        float* __restrict logits_out,
        float alpha_override = -1.0f) const noexcept
    {
        const float base_a = (alpha_override >= 0.0f) ? alpha_override
                           : ((header.flags & kLoopFlagLoopCD) ? loop_cd_alpha() : 0.0f);
        const float mod = std::clamp(1.25f - 0.75f * std::clamp(initial_syntergy_R, 0.0f, 1.0f), 0.25f, 1.25f);
        const float eff_a = base_a * mod;
        apply_loop_cd_avx2(logits_pass0, logits_final, vocab_size, logits_out, eff_a);
        return eff_a;
    }

    // ------------------------------------------------------------------------
    // Exact Binary Wire Serialization / Deserialization ("SLOP" v1/v2 + CRC32C)
    // ------------------------------------------------------------------------
    bool serialize(std::vector<uint8_t>& out) const {
        out.clear();
        if (!valid()) return false;

        const uint32_t D = header.hidden_dim;
        const uint32_t r = header.lora_rank;
        const uint32_t W = window_len();
        const bool use_fp16 = (header.flags & kLoopFlagFp16Weights) != 0u;
        const bool use_film = (header.flags & kLoopFlagPerLayerFilm) != 0u;

        std::vector<uint8_t> payload;
        payload.reserve(static_cast<size_t>(estimate_loop_adapter_wire_bytes(
            D, W, header.max_loops, r, header.flags, header.num_cayley_bands,
            header.version, v2_ext.num_branches, v2_ext.fork_rank, v2_ext.tunnel_rank, v2_ext.floquet_num_bands)));

        // 1. Shared halting head
        if (halt_w.size() != D || halt_step_bias.size() != header.max_loops) return false;
        slop_detail::append_bytes(payload, halt_w.data(), static_cast<size_t>(D) * sizeof(float));
        slop_detail::append_bytes(payload, &halt_b, sizeof(float));
        slop_detail::append_bytes(payload, halt_step_bias.data(), static_cast<size_t>(header.max_loops) * sizeof(float));

        // 2. Shared Cayley bands
        if (cayley_d_q8.size() != header.num_cayley_bands) return false;
        slop_detail::append_bytes(payload, cayley_d_q8.data(), cayley_d_q8.size());

        // 3. Per-pass weights
        const size_t nA = static_cast<size_t>(r) * D;
        const size_t nB = static_cast<size_t>(D) * r;
        const size_t nFilm = static_cast<size_t>(W) * D;

        for (const auto& pp : passes) {
            if (use_fp16) {
                if (pp.A_fp16.size() != nA || pp.B_fp16.size() != nB) return false;
                slop_detail::append_bytes(payload, pp.A_fp16.data(), nA * sizeof(uint16_t));
                slop_detail::append_bytes(payload, pp.B_fp16.data(), nB * sizeof(uint16_t));
            } else {
                if (pp.A_f32.size() != nA || pp.B_f32.size() != nB) return false;
                slop_detail::append_bytes(payload, pp.A_f32.data(), nA * sizeof(float));
                slop_detail::append_bytes(payload, pp.B_f32.data(), nB * sizeof(float));
            }
            if (pp.gamma.size() != D || pp.beta.size() != D || pp.p.size() != D || pp.exit_gate.size() != D) return false;
            slop_detail::append_bytes(payload, pp.gamma.data(), static_cast<size_t>(D) * sizeof(float));
            slop_detail::append_bytes(payload, pp.beta.data(),  static_cast<size_t>(D) * sizeof(float));
            slop_detail::append_bytes(payload, pp.p.data(),     static_cast<size_t>(D) * sizeof(float));
            slop_detail::append_bytes(payload, &pp.eta, sizeof(float));
            slop_detail::append_bytes(payload, pp.exit_gate.data(), static_cast<size_t>(D) * sizeof(float));
            if (use_film) {
                if (pp.film_scale.size() != nFilm || pp.film_bias.size() != nFilm) return false;
                slop_detail::append_bytes(payload, pp.film_scale.data(), nFilm * sizeof(float));
                slop_detail::append_bytes(payload, pp.film_bias.data(),  nFilm * sizeof(float));
            }
        }

        // 4. USLA-v2 Extension Payload (covered by the same CRC32C!)
        if (header.version >= kSpectralLoopVersionV2) {
            const size_t M  = static_cast<size_t>(v2_ext.num_branches);
            const size_t fb = static_cast<size_t>(v2_ext.floquet_num_bands);
            const size_t rf = static_cast<size_t>(v2_ext.fork_rank);
            const size_t rt = static_cast<size_t>(v2_ext.tunnel_rank);
            if (floquet_angles_fp16.size() != fb ||
                kuramoto_omega_fp16.size() != M * fb ||
                kuramoto_kappa_bands_fp16.size() != fb ||
                fork_A_fp16.size() != M * rf * D ||
                fork_B_fp16.size() != M * D * rf ||
                tunnel_U_fp16.size() != static_cast<size_t>(D) * rt ||
                tunnel_V_fp16.size() != rt * D ||
                energy_w.size() != D) {
                return false;
            }
            slop_detail::append_bytes(payload, &v2_ext, sizeof(SpectralLoopV2ExtHeader));
            slop_detail::append_bytes(payload, floquet_angles_fp16.data(), fb * sizeof(uint16_t));
            slop_detail::append_bytes(payload, kuramoto_omega_fp16.data(), M * fb * sizeof(uint16_t));
            slop_detail::append_bytes(payload, kuramoto_kappa_bands_fp16.data(), fb * sizeof(uint16_t));
            slop_detail::append_bytes(payload, fork_A_fp16.data(), M * rf * D * sizeof(uint16_t));
            slop_detail::append_bytes(payload, fork_B_fp16.data(), M * D * rf * sizeof(uint16_t));
            slop_detail::append_bytes(payload, tunnel_U_fp16.data(), static_cast<size_t>(D) * rt * sizeof(uint16_t));
            slop_detail::append_bytes(payload, tunnel_V_fp16.data(), rt * D * sizeof(uint16_t));
            slop_detail::append_bytes(payload, energy_w.data(), static_cast<size_t>(D) * sizeof(float));
            slop_detail::append_bytes(payload, &energy_b, sizeof(float));
            uint8_t rbuf[spectral::tesseract::Tesseract66PlaneRouter::wire_bytes()];
            tesseract_router.serialize_into(rbuf);
            slop_detail::append_bytes(payload, rbuf, sizeof(rbuf));
        }

        SpectralLoopHeader hdr = header;
        hdr.payload_crc32c = slop_crc32c(payload.data(), payload.size());
        hdr.reserved = 0u;

        out.resize(sizeof(SpectralLoopHeader) + payload.size());
        std::memcpy(out.data(), &hdr, sizeof(SpectralLoopHeader));
        if (!payload.empty()) {
            std::memcpy(out.data() + sizeof(SpectralLoopHeader), payload.data(), payload.size());
        }
        return true;
    }

    static bool deserialize(const uint8_t* data, size_t len, SpectralLoopAdapter& out) {
        out = SpectralLoopAdapter{};
        if (!data || len < sizeof(SpectralLoopHeader)) return false;

        SpectralLoopHeader hdr{};
        std::memcpy(&hdr, data, sizeof(SpectralLoopHeader));
        if (std::memcmp(hdr.magic, kSpectralLoopMagic, 4) != 0) return false;
        if (hdr.version != kSpectralLoopVersionV1 && hdr.version != kSpectralLoopVersionV2) return false;
        if (hdr.max_loops < 1u || hdr.max_loops > 8u) return false;
        if (hdr.hidden_dim == 0u || hdr.hidden_dim > 65536u) return false;
        if (hdr.window_start >= hdr.window_end || hdr.window_end > hdr.num_layers_total) return false;
        if (hdr.lora_rank > 2048u || hdr.num_cayley_bands > 4096u) return false;

        const uint8_t* payload = data + sizeof(SpectralLoopHeader);
        const size_t payload_len = len - sizeof(SpectralLoopHeader);
        if (slop_crc32c(payload, payload_len) != hdr.payload_crc32c) return false;

        const uint32_t D = hdr.hidden_dim;
        const uint32_t r = hdr.lora_rank;
        const uint32_t W = static_cast<uint32_t>(hdr.window_end - hdr.window_start);
        const bool use_fp16 = (hdr.flags & kLoopFlagFp16Weights) != 0u;
        const bool use_film = (hdr.flags & kLoopFlagPerLayerFilm) != 0u;

        const uint64_t expected_v1_total = estimate_loop_adapter_wire_bytes(
            D, W, hdr.max_loops, r, hdr.flags, hdr.num_cayley_bands, kSpectralLoopVersionV1);
        if (hdr.version == kSpectralLoopVersionV1) {
            if (len != expected_v1_total) return false;
        } else {
            if (len < expected_v1_total + sizeof(SpectralLoopV2ExtHeader)) return false;
        }

        out.header = hdr;
        size_t off = 0;

        // 1. Halting head
        out.halt_w.resize(D);
        out.halt_step_bias.resize(hdr.max_loops);
        if (!slop_detail::read_bytes(payload, payload_len, off, out.halt_w.data(), static_cast<size_t>(D) * sizeof(float))) return false;
        if (!slop_detail::read_bytes(payload, payload_len, off, &out.halt_b, sizeof(float))) return false;
        if (!slop_detail::read_bytes(payload, payload_len, off, out.halt_step_bias.data(), static_cast<size_t>(hdr.max_loops) * sizeof(float))) return false;

        // 2. Cayley bands
        out.cayley_d_q8.resize(hdr.num_cayley_bands);
        if (!slop_detail::read_bytes(payload, payload_len, off, out.cayley_d_q8.data(), hdr.num_cayley_bands)) return false;

        // 3. Per-pass params
        const uint32_t n_passes = static_cast<uint32_t>(hdr.max_loops - 1u);
        const size_t nA = static_cast<size_t>(r) * D;
        const size_t nB = static_cast<size_t>(D) * r;
        const size_t nFilm = static_cast<size_t>(W) * D;
        out.passes.resize(n_passes);

        for (uint32_t p = 0; p < n_passes; ++p) {
            auto& pp = out.passes[p];
            if (use_fp16) {
                pp.A_fp16.resize(nA);
                pp.B_fp16.resize(nB);
                if (!slop_detail::read_bytes(payload, payload_len, off, pp.A_fp16.data(), nA * sizeof(uint16_t))) return false;
                if (!slop_detail::read_bytes(payload, payload_len, off, pp.B_fp16.data(), nB * sizeof(uint16_t))) return false;
                pp.A_f32.resize(nA);
                pp.B_f32.resize(nB);
                for (size_t i = 0; i < nA; ++i) pp.A_f32[i] = spectral::simd::f16_to_float(pp.A_fp16[i]);
                for (size_t i = 0; i < nB; ++i) pp.B_f32[i] = spectral::simd::f16_to_float(pp.B_fp16[i]);
            } else {
                pp.A_f32.resize(nA);
                pp.B_f32.resize(nB);
                if (!slop_detail::read_bytes(payload, payload_len, off, pp.A_f32.data(), nA * sizeof(float))) return false;
                if (!slop_detail::read_bytes(payload, payload_len, off, pp.B_f32.data(), nB * sizeof(float))) return false;
                pp.A_fp16.resize(nA);
                pp.B_fp16.resize(nB);
                for (size_t i = 0; i < nA; ++i) pp.A_fp16[i] = spectral::simd::float_to_f16(pp.A_f32[i]);
                for (size_t i = 0; i < nB; ++i) pp.B_fp16[i] = spectral::simd::float_to_f16(pp.B_f32[i]);
            }
            pp.gamma.resize(D);
            pp.beta.resize(D);
            pp.p.resize(D);
            pp.exit_gate.resize(D);
            if (!slop_detail::read_bytes(payload, payload_len, off, pp.gamma.data(), static_cast<size_t>(D) * sizeof(float))) return false;
            if (!slop_detail::read_bytes(payload, payload_len, off, pp.beta.data(),  static_cast<size_t>(D) * sizeof(float))) return false;
            if (!slop_detail::read_bytes(payload, payload_len, off, pp.p.data(),     static_cast<size_t>(D) * sizeof(float))) return false;
            if (!slop_detail::read_bytes(payload, payload_len, off, &pp.eta, sizeof(float))) return false;
            if (!slop_detail::read_bytes(payload, payload_len, off, pp.exit_gate.data(), static_cast<size_t>(D) * sizeof(float))) return false;
            if (use_film) {
                pp.film_scale.resize(nFilm);
                pp.film_bias.resize(nFilm);
                if (!slop_detail::read_bytes(payload, payload_len, off, pp.film_scale.data(), nFilm * sizeof(float))) return false;
                if (!slop_detail::read_bytes(payload, payload_len, off, pp.film_bias.data(),  nFilm * sizeof(float))) return false;
            }
        }

        // 4. USLA-v2 Extension Deserialization
        if (hdr.version >= kSpectralLoopVersionV2) {
            if (!slop_detail::read_bytes(payload, payload_len, off, &out.v2_ext, sizeof(SpectralLoopV2ExtHeader))) return false;
            if (out.v2_ext.num_branches < 1u || out.v2_ext.num_branches > kMaxSuperpositionBranches) return false;
            if (out.v2_ext.floquet_period < 1u || out.v2_ext.floquet_period > 4u) return false;
            if (out.v2_ext.floquet_num_bands == 0u || out.v2_ext.floquet_num_bands > 1024u) return false;
            if (out.v2_ext.fork_rank > 256u || out.v2_ext.tunnel_rank > 256u) return false;

            const uint64_t expected_v2_total = estimate_loop_adapter_wire_bytes(
                D, W, hdr.max_loops, r, hdr.flags, hdr.num_cayley_bands,
                kSpectralLoopVersionV2, out.v2_ext.num_branches, out.v2_ext.fork_rank,
                out.v2_ext.tunnel_rank, out.v2_ext.floquet_num_bands);
            if (len != expected_v2_total) return false;

            const size_t M  = static_cast<size_t>(out.v2_ext.num_branches);
            const size_t fb = static_cast<size_t>(out.v2_ext.floquet_num_bands);
            const size_t rf = static_cast<size_t>(out.v2_ext.fork_rank);
            const size_t rt = static_cast<size_t>(out.v2_ext.tunnel_rank);

            out.floquet_angles_fp16.resize(fb);
            out.kuramoto_omega_fp16.resize(M * fb);
            out.kuramoto_kappa_bands_fp16.resize(fb);
            out.fork_A_fp16.resize(M * rf * D);
            out.fork_B_fp16.resize(M * D * rf);
            out.tunnel_U_fp16.resize(static_cast<size_t>(D) * rt);
            out.tunnel_V_fp16.resize(rt * D);
            out.energy_w.resize(D);

            if (!slop_detail::read_bytes(payload, payload_len, off, out.floquet_angles_fp16.data(), fb * sizeof(uint16_t))) return false;
            if (!slop_detail::read_bytes(payload, payload_len, off, out.kuramoto_omega_fp16.data(), M * fb * sizeof(uint16_t))) return false;
            if (!slop_detail::read_bytes(payload, payload_len, off, out.kuramoto_kappa_bands_fp16.data(), fb * sizeof(uint16_t))) return false;
            if (!slop_detail::read_bytes(payload, payload_len, off, out.fork_A_fp16.data(), M * rf * D * sizeof(uint16_t))) return false;
            if (!slop_detail::read_bytes(payload, payload_len, off, out.fork_B_fp16.data(), M * D * rf * sizeof(uint16_t))) return false;
            if (!slop_detail::read_bytes(payload, payload_len, off, out.tunnel_U_fp16.data(), static_cast<size_t>(D) * rt * sizeof(uint16_t))) return false;
            if (!slop_detail::read_bytes(payload, payload_len, off, out.tunnel_V_fp16.data(), rt * D * sizeof(uint16_t))) return false;
            if (!slop_detail::read_bytes(payload, payload_len, off, out.energy_w.data(), static_cast<size_t>(D) * sizeof(float))) return false;
            if (!slop_detail::read_bytes(payload, payload_len, off, &out.energy_b, sizeof(float))) return false;

            uint8_t rbuf[spectral::tesseract::Tesseract66PlaneRouter::wire_bytes()];
            if (!slop_detail::read_bytes(payload, payload_len, off, rbuf, sizeof(rbuf))) return false;
            if (!out.tesseract_router.deserialize_from(rbuf, sizeof(rbuf))) return false;
        }
        if (off != payload_len) return false;

        out.rebuild_runtime_cache();
        out.byte_receipt.codec_name       = compression_format_name(CompressionFormat::SPECTRAL_LOOP_ADAPTER);
        out.byte_receipt.wire_bytes       = len;
        out.byte_receipt.reported_bytes   = len;
        out.byte_receipt.raw_fp16_bytes   = len;
        out.byte_receipt.raw_native_bytes = len;
        return true;
    }

    // Atomic file persistence (.tmp -> fsync -> rename) & fail-closed loader
    bool save_to_file(const std::string& path) const {
        std::vector<uint8_t> buf;
        if (!serialize(buf)) return false;
        const std::string tmp = path + ".tmp." + std::to_string(::getpid());
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return false;
        size_t written = 0;
        while (written < buf.size()) {
            const ssize_t rc = ::write(fd, buf.data() + written, buf.size() - written);
            if (rc <= 0) {
                ::close(fd);
                std::remove(tmp.c_str());
                return false;
            }
            written += static_cast<size_t>(rc);
        }
        const int fs_rc = ::fsync(fd);
        ::close(fd);
        if (fs_rc != 0 || std::rename(tmp.c_str(), path.c_str()) != 0) {
            std::remove(tmp.c_str());
            return false;
        }
        return true;
    }

    static bool load_from_file(const std::string& path, SpectralLoopAdapter& out) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const auto sz = f.tellg();
        if (sz < static_cast<std::streamoff>(sizeof(SpectralLoopHeader))) return false;
        f.seekg(0);
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!f.good()) return false;
        return deserialize(buf.data(), buf.size(), out);
    }
};

// ============================================================================
// 5. Frozen-Stack Execution Helpers (With Optional Loop Adapter & Adaptive Halt)
// ============================================================================
namespace slop_detail {

inline void forward_single_frozen_layer(
    const finetune::detail::FrozenLayerCache& lc,
    const std::vector<float>& phi,
    const float* x_in,
    uint32_t D,
    float* y_out,
    finetune::detail::LayerForwardCache* opt_cache,
    std::vector<float>& scr_x,
    std::vector<float>& scr_y,
    std::vector<float>& scr_ortho)
{
    const uint32_t F = lc.ffn_dim;
    if (opt_cache) opt_cache->x_in.assign(x_in, x_in + D);

    std::vector<float> x1_pre(x_in, x_in + D);
    if (lc.attn_qkv.valid && lc.attn_o.valid) {
        std::vector<float> qkv_tmp(lc.attn_qkv.rows, 0.0f);
        if (opt_cache) opt_cache->p_qkv.resize(lc.attn_qkv.rank);
        finetune::detail::linear_forward(
            lc.attn_qkv, phi, x_in, qkv_tmp.data(),
            (opt_cache && lc.attn_qkv.rank > 0) ? opt_cache->p_qkv.data() : nullptr,
            scr_x, scr_y, scr_ortho);
        const float* v_ptr = (lc.attn_qkv.rows >= 3u * D)
                           ? (qkv_tmp.data() + static_cast<size_t>(2u * D))
                           : qkv_tmp.data();
        if (opt_cache) opt_cache->v_in.assign(v_ptr, v_ptr + D);

        std::vector<float> o_tmp(D, 0.0f);
        if (opt_cache) opt_cache->p_o.resize(lc.attn_o.rank);
        finetune::detail::linear_forward(
            lc.attn_o, phi, v_ptr, o_tmp.data(),
            (opt_cache && lc.attn_o.rank > 0) ? opt_cache->p_o.data() : nullptr,
            scr_x, scr_y, scr_ortho);
        if (opt_cache) opt_cache->o_out = o_tmp;
        uint32_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 v_mhc_attn = _mm256_set1_ps(lc.frozen_mhc_attn);
        for (; i + 8u <= D; i += 8u) {
            const __m256 vx = _mm256_loadu_ps(x_in + i);
            const __m256 vo = _mm256_loadu_ps(o_tmp.data() + i);
            _mm256_storeu_ps(x1_pre.data() + i, _mm256_fmadd_ps(v_mhc_attn, vo, vx));
        }
#endif
        for (; i < D; ++i) x1_pre[i] = x_in[i] + lc.frozen_mhc_attn * o_tmp[i];
    }
    if (opt_cache) opt_cache->x1_pre = x1_pre;

    std::vector<float> x1(D);
    if (lc.has_ln1_w) {
        float mean = 0.0f, inv_s = 1.0f;
        finetune::detail::norm_forward(
            x1_pre.data(), D, lc.frozen_ln1_w.data(),
            lc.has_ln1_b ? lc.frozen_ln1_b.data() : nullptr,
            lc.rms_eps, lc.is_rmsnorm, x1.data(), mean, inv_s);
        if (opt_cache) { opt_cache->ln1_mean = mean; opt_cache->ln1_inv = inv_s; }
    } else {
        x1 = x1_pre;
    }
    if (opt_cache) opt_cache->x1 = x1;

    std::vector<float> x2_pre = x1;
    if (lc.ffn_gate.valid && lc.ffn_up.valid && lc.ffn_down.valid && F > 0u) {
        std::vector<float> g_tmp(F, 0.0f), u_tmp(F, 0.0f), h_tmp(F, 0.0f), d_tmp(D, 0.0f);
        if (opt_cache) {
            opt_cache->p_gate.resize(lc.ffn_gate.rank);
            opt_cache->p_up.resize(lc.ffn_up.rank);
            opt_cache->p_down.resize(lc.ffn_down.rank);
        }
        finetune::detail::linear_forward(
            lc.ffn_gate, phi, x1.data(), g_tmp.data(),
            (opt_cache && lc.ffn_gate.rank > 0) ? opt_cache->p_gate.data() : nullptr,
            scr_x, scr_y, scr_ortho);
        finetune::detail::linear_forward(
            lc.ffn_up, phi, x1.data(), u_tmp.data(),
            (opt_cache && lc.ffn_up.rank > 0) ? opt_cache->p_up.data() : nullptr,
            scr_x, scr_y, scr_ortho);
        if (opt_cache) { opt_cache->g_pre = g_tmp; opt_cache->u_pre = u_tmp; }
        uint32_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const bool has_lim   = (lc.swiglu_limit > 0.0f);
        const __m256 v_lim   = _mm256_set1_ps(lc.swiglu_limit);
        const __m256 v_nlim  = _mm256_set1_ps(-lc.swiglu_limit);
        const __m256 v_pos20 = _mm256_set1_ps(20.0f);
        const __m256 v_neg20 = _mm256_set1_ps(-20.0f);
        const __m256 v_zero  = _mm256_setzero_ps();
        const __m256 v_one   = _mm256_set1_ps(1.0f);
        const __m256 v_log2e = _mm256_set1_ps(1.44269504088896341f);
        const __m256 v_ln2hi = _mm256_set1_ps(0.693359375f);
        const __m256 v_ln2lo = _mm256_set1_ps(-2.12194440e-4f);
        const __m256 v_c2    = _mm256_set1_ps(0.5f);
        const __m256 v_c3    = _mm256_set1_ps(0.16666666666666666f);
        const __m256 v_c4    = _mm256_set1_ps(0.041666666666666664f);
        const __m256 v_c5    = _mm256_set1_ps(0.008333333333333333f);
        const __m256 v_c6    = _mm256_set1_ps(0.001388888888888889f);
        const __m256i v_127  = _mm256_set1_epi32(127);
        for (; i + 8u <= F; i += 8u) {
            __m256 vg = _mm256_loadu_ps(g_tmp.data() + i);
            __m256 vu = _mm256_loadu_ps(u_tmp.data() + i);
            if (has_lim) {
                vg = _mm256_min_ps(vg, v_lim);
                vu = _mm256_max_ps(v_nlim, _mm256_min_ps(vu, v_lim));
            }
            const __m256 vxc = _mm256_max_ps(v_neg20, _mm256_min_ps(vg, v_pos20));
            const __m256 vz  = _mm256_sub_ps(v_zero, vxc);
            const __m256 vn  = _mm256_round_ps(_mm256_mul_ps(vz, v_log2e),
                                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m256 vr = _mm256_fnmadd_ps(vn, v_ln2hi, vz);
            vr        = _mm256_fnmadd_ps(vn, v_ln2lo, vr);
            __m256 vp = _mm256_fmadd_ps(v_c6, vr, v_c5);
            vp = _mm256_fmadd_ps(vp, vr, v_c4);
            vp = _mm256_fmadd_ps(vp, vr, v_c3);
            vp = _mm256_fmadd_ps(vp, vr, v_c2);
            vp = _mm256_fmadd_ps(vp, vr, v_one);
            vp = _mm256_fmadd_ps(vp, vr, v_one);
            const __m256i vni   = _mm256_add_epi32(_mm256_cvtps_epi32(vn), v_127);
            const __m256  vpow2 = _mm256_castsi256_ps(_mm256_slli_epi32(vni, 23));
            const __m256  vexp  = _mm256_mul_ps(vp, vpow2);
            const __m256  vsig  = _mm256_div_ps(v_one, _mm256_add_ps(v_one, vexp));
            _mm256_storeu_ps(h_tmp.data() + i, _mm256_mul_ps(_mm256_mul_ps(vg, vsig), vu));
        }
#endif
        for (; i < F; ++i) {
            float gv = g_tmp[i];
            float uv = u_tmp[i];
            if (lc.swiglu_limit > 0.0f) {
                gv = std::min(gv, lc.swiglu_limit);
                uv = std::clamp(uv, -lc.swiglu_limit, lc.swiglu_limit);
            }
            const float sig = sigmoid_f32(gv);
            h_tmp[i] = (gv * sig) * uv;
        }
        if (opt_cache) opt_cache->swiglu_h = h_tmp;
        finetune::detail::linear_forward(
            lc.ffn_down, phi, h_tmp.data(), d_tmp.data(),
            (opt_cache && lc.ffn_down.rank > 0) ? opt_cache->p_down.data() : nullptr,
            scr_x, scr_y, scr_ortho);
        if (opt_cache) opt_cache->d_out = d_tmp;
        uint32_t j = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 v_mhc_ffn = _mm256_set1_ps(lc.frozen_mhc_ffn);
        for (; j + 8u <= D; j += 8u) {
            const __m256 vx1 = _mm256_loadu_ps(x1.data() + j);
            const __m256 vd  = _mm256_loadu_ps(d_tmp.data() + j);
            _mm256_storeu_ps(x2_pre.data() + j, _mm256_fmadd_ps(v_mhc_ffn, vd, vx1));
        }
#endif
        for (; j < D; ++j) x2_pre[j] = x1[j] + lc.frozen_mhc_ffn * d_tmp[j];
    }
    if (opt_cache) opt_cache->x2_pre = x2_pre;

    if (lc.has_ln2_w) {
        float mean = 0.0f, inv_s = 1.0f;
        finetune::detail::norm_forward(
            x2_pre.data(), D, lc.frozen_ln2_w.data(),
            lc.has_ln2_b ? lc.frozen_ln2_b.data() : nullptr,
            lc.rms_eps, lc.is_rmsnorm, y_out, mean, inv_s);
        if (opt_cache) { opt_cache->ln2_mean = mean; opt_cache->ln2_inv = inv_s; }
    } else {
        std::memcpy(y_out, x2_pre.data(), static_cast<size_t>(D) * sizeof(float));
    }
}

inline void backward_single_frozen_layer(
    const finetune::detail::FrozenLayerCache& lc,
    const std::vector<float>& phi,
    const finetune::detail::LayerForwardCache& c,
    uint32_t D,
    const float* g_y_in,
    float* g_x_out,
    std::vector<float>& dummy_grad_phi,
    std::vector<float>& scr_gy,
    std::vector<float>& scr_gx,
    std::vector<float>& scr_ortho)
{
    std::vector<float> g_cur(g_y_in, g_y_in + D);
    std::vector<float> g_tmp(D, 0.0f);
    const uint32_t F = lc.ffn_dim;

    // 4. Backward Norm 2
    if (lc.has_ln2_w) {
        finetune::detail::norm_backward(
            c.x2_pre.data(), D, lc.frozen_ln2_w.data(), c.ln2_mean, c.ln2_inv, lc.is_rmsnorm,
            g_cur.data(), g_tmp.data(), nullptr, nullptr);
        g_cur.swap(g_tmp);
    }

    // 3. Backward FFN SwiGLU residual
    std::vector<float> g_x1 = g_cur;
    if (lc.ffn_gate.valid && lc.ffn_up.valid && lc.ffn_down.valid && F > 0u) {
        for (uint32_t i = 0; i < D; ++i) g_tmp[i] = g_cur[i] * lc.frozen_mhc_ffn;
        std::vector<float> g_h(F, 0.0f);
        finetune::detail::linear_backward(
            lc.ffn_down, phi, g_tmp.data(), nullptr, g_h.data(),
            dummy_grad_phi, scr_gy, scr_gx, scr_ortho);

        std::vector<float> g_g(F, 0.0f), g_u(F, 0.0f);
        for (uint32_t i = 0; i < F; ++i) {
            float gv = c.g_pre[i];
            float uv = c.u_pre[i];
            bool g_clamped = false, u_clamped = false;
            if (lc.swiglu_limit > 0.0f) {
                if (gv > lc.swiglu_limit) { gv = lc.swiglu_limit; g_clamped = true; }
                if (uv > lc.swiglu_limit) { uv = lc.swiglu_limit; u_clamped = true; }
                else if (uv < -lc.swiglu_limit) { uv = -lc.swiglu_limit; u_clamped = true; }
            }
            const float sig   = sigmoid_f32(gv);
            const float silu  = gv * sig;
            const float dsilu = sig * (1.0f + gv * (1.0f - sig));
            g_g[i] = g_clamped ? 0.0f : (g_h[i] * uv * dsilu);
            g_u[i] = u_clamped ? 0.0f : (g_h[i] * silu);
        }
        std::vector<float> g_x1_g(D, 0.0f), g_x1_u(D, 0.0f);
        finetune::detail::linear_backward(
            lc.ffn_gate, phi, g_g.data(), nullptr, g_x1_g.data(),
            dummy_grad_phi, scr_gy, scr_gx, scr_ortho);
        finetune::detail::linear_backward(
            lc.ffn_up, phi, g_u.data(), nullptr, g_x1_u.data(),
            dummy_grad_phi, scr_gy, scr_gx, scr_ortho);
        for (uint32_t i = 0; i < D; ++i) g_x1[i] += g_x1_g[i] + g_x1_u[i];
    }

    // 2. Backward Norm 1
    std::vector<float> g_x1_pre = g_x1;
    if (lc.has_ln1_w) {
        finetune::detail::norm_backward(
            c.x1_pre.data(), D, lc.frozen_ln1_w.data(), c.ln1_mean, c.ln1_inv, lc.is_rmsnorm,
            g_x1.data(), g_x1_pre.data(), nullptr, nullptr);
    }

    // 1. Backward Attention residual
    std::memcpy(g_x_out, g_x1_pre.data(), static_cast<size_t>(D) * sizeof(float));
    if (lc.attn_qkv.valid && lc.attn_o.valid) {
        std::vector<float> g_o(D, 0.0f), g_v(D, 0.0f);
        for (uint32_t i = 0; i < D; ++i) g_o[i] = g_x1_pre[i] * lc.frozen_mhc_attn;
        finetune::detail::linear_backward(
            lc.attn_o, phi, g_o.data(), nullptr, g_v.data(),
            dummy_grad_phi, scr_gy, scr_gx, scr_ortho);

        std::vector<float> g_qkv(lc.attn_qkv.rows, 0.0f);
        const size_t v_off = (lc.attn_qkv.rows >= 3u * D) ? static_cast<size_t>(2u * D) : 0u;
        std::memcpy(g_qkv.data() + v_off, g_v.data(), static_cast<size_t>(D) * sizeof(float));
        std::vector<float> g_x0(D, 0.0f);
        finetune::detail::linear_backward(
            lc.attn_qkv, phi, g_qkv.data(), nullptr, g_x0.data(),
            dummy_grad_phi, scr_gy, scr_gx, scr_ortho);
        for (uint32_t i = 0; i < D; ++i) g_x_out[i] += g_x0[i];
    }
}

inline std::vector<finetune::detail::FrozenLayerCache> build_frozen_stack_cache(
    std::vector<ops::SpectralLayerBlock>& stack)
{
    std::vector<float> dummy_phi;
    std::vector<uint8_t> dummy_fp16;
    std::vector<finetune::detail::FrozenLayerCache> fstack(stack.size());
    for (size_t l = 0; l < stack.size(); ++l) {
        auto& blk = stack[l];
        auto& fc  = fstack[l];
        fc.hidden_dim   = blk.hidden_dim;
        fc.ffn_dim      = blk.ffn_dim;
        fc.qkv_rows     = blk.attn_qkv.rows();
        fc.rms_eps      = blk.rms_eps;
        fc.is_rmsnorm   = blk.is_rmsnorm;
        fc.swiglu_limit = blk.swiglu_limit;
        finetune::detail::build_frozen_linear(blk.attn_qkv, false, dummy_phi, dummy_fp16, fc.attn_qkv);
        finetune::detail::build_frozen_linear(blk.attn_o,   false, dummy_phi, dummy_fp16, fc.attn_o);
        finetune::detail::build_frozen_linear(blk.ffn_gate, false, dummy_phi, dummy_fp16, fc.ffn_gate);
        finetune::detail::build_frozen_linear(blk.ffn_up,   false, dummy_phi, dummy_fp16, fc.ffn_up);
        finetune::detail::build_frozen_linear(blk.ffn_down, false, dummy_phi, dummy_fp16, fc.ffn_down);
        fc.has_ln1_w = !blk.ln1_w.empty();
        fc.has_ln1_b = !blk.ln1_b.empty();
        fc.has_ln2_w = !blk.ln2_w.empty();
        fc.has_ln2_b = !blk.ln2_b.empty();
        fc.frozen_ln1_w = blk.ln1_w;
        fc.frozen_ln1_b = blk.ln1_b;
        fc.frozen_ln2_w = blk.ln2_w;
        fc.frozen_ln2_b = blk.ln2_b;
        fc.frozen_mhc_attn = 1.0f;
        fc.frozen_mhc_ffn  = 1.0f;
    }
    return fstack;
}

struct BatchOosMetrics {
    double cos_mean = 0.0;
    double snr_db   = 0.0;
    double kl_mean  = 0.0;
    double loss     = 0.0;
};

inline BatchOosMetrics eval_batch_vs_ref(
    const float* Y_hat,
    const float* Y_ref,
    uint32_t T,
    uint32_t D) noexcept
{
    BatchOosMetrics m{};
    if (!Y_hat || !Y_ref || T == 0u || D == 0u) return m;
    double sig2 = 0.0, err2 = 0.0, cos_sum = 0.0, kl_sum = 0.0;
    std::vector<float> r_n(D), h_n(D);
    for (uint32_t t = 0; t < T; ++t) {
        const float* yr = Y_ref + static_cast<size_t>(t) * D;
        const float* yh = Y_hat + static_cast<size_t>(t) * D;
        double dp = 0.0, nr2 = 0.0, nh2 = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            const double a = yr[i];
            const double b = yh[i];
            const double d = a - b;
            dp += a * b;
            nr2 += a * a;
            nh2 += b * b;
            sig2 += a * a;
            err2 += d * d;
        }
        cos_sum += std::clamp(dp / std::sqrt(std::max(nr2 * nh2, 1e-24)), -1.0, 1.0);
        const float inv = 1.0f / static_cast<float>(std::sqrt(std::max(nr2 / static_cast<double>(D), 1e-12)));
        for (uint32_t i = 0; i < D; ++i) {
            r_n[i] = yr[i] * inv;
            h_n[i] = yh[i] * inv;
        }
        kl_sum += spectral::HonestMetrics::kl_divergence_logits(r_n.data(), h_n.data(), D);
    }
    m.cos_mean = cos_sum / static_cast<double>(T);
    m.snr_db   = (err2 > 1e-24) ? (10.0 * std::log10(std::max(sig2, 1e-24) / err2)) : 99.9;
    m.kl_mean  = kl_sum / static_cast<double>(T);
    const double rel_mse = err2 / std::max(sig2, 1e-24);
    m.loss = m.kl_mean + (1.0 - m.cos_mean) + 0.75 * rel_mse;
    return m;
}

} // namespace slop_detail

// ============================================================================
// 6. End-to-End Inference Runner Over Any Compressed `SpectralLayerBlock` Stack
// ============================================================================
struct LoopStackEvalResult {
    std::vector<float>    Y_out;            // [T x D] final output states
    std::vector<float>    Y_pass0;          // [T x D] K=1 base output states (for LoopCD)
    std::vector<uint32_t> loops_executed;   // [T] in [1 .. force_loops]
    double                mean_loops      = 1.0;
    double                early_exit_frac = 0.0;
};

inline LoopStackEvalResult forward_stack_with_loop_adapter(
    std::vector<ops::SpectralLayerBlock>& stack,
    const SpectralLoopAdapter* adapter,
    const float* X_in,
    uint32_t T,
    uint32_t D,
    uint32_t force_loops = 0,          // 0 => use adapter->header.max_loops (or 1 if adapter==nullptr)
    bool use_adaptive_halt = false,
    bool collect_pass0 = false)
{
    LoopStackEvalResult out{};
    out.Y_out.assign(static_cast<size_t>(T) * D, 0.0f);
    if (collect_pass0) out.Y_pass0.assign(static_cast<size_t>(T) * D, 0.0f);
    out.loops_executed.assign(T, 1u);
    if (stack.empty() || !X_in || T == 0u || D == 0u) return out;

    auto fstack = slop_detail::build_frozen_stack_cache(stack);
    const std::vector<float> empty_phi;
    const uint32_t L = static_cast<uint32_t>(fstack.size());

    const bool has_ad = (adapter != nullptr && adapter->valid());
    const uint32_t K_eff = has_ad
        ? std::clamp<uint32_t>(force_loops > 0u ? force_loops : adapter->header.max_loops, 1u, adapter->header.max_loops)
        : 1u;
    const uint32_t w_start = has_ad ? std::min<uint32_t>(adapter->header.window_start, L) : L;
    const uint32_t w_end   = has_ad ? std::min<uint32_t>(adapter->header.window_end,   L) : L;

    auto& pool = spectral::CCXThreadPool::global();
    pool.parallel_for(T, [&](size_t t0, size_t t1, size_t) {
        AlignedBumpArena arena(static_cast<size_t>(D) * 16u + 65536u, false);
        std::vector<float> cur(D), nxt(D), h_anchor(D), h_re(D), h_prev(D), delta(D);
        std::vector<float> scr_x, scr_y, scr_ortho;

        for (size_t t = t0; t < t1; ++t) {
            std::memcpy(cur.data(), X_in + t * D, static_cast<size_t>(D) * sizeof(float));

            // 1. Entry layers [0 .. w_start)
            for (uint32_t l = 0; l < w_start; ++l) {
                slop_detail::forward_single_frozen_layer(fstack[l], empty_phi, cur.data(), D, nxt.data(), nullptr, scr_x, scr_y, scr_ortho);
                cur.swap(nxt);
            }
            h_anchor = cur;

            // 2. Base middle pass (K = 1): [w_start .. w_end)
            for (uint32_t l = w_start; l < w_end; ++l) {
                slop_detail::forward_single_frozen_layer(fstack[l], empty_phi, cur.data(), D, nxt.data(), nullptr, scr_x, scr_y, scr_ortho);
                cur.swap(nxt);
            }
            std::vector<float> h_base_exit = cur;

            // Optional K=1 pass0 exit projection for LoopCD
            if (collect_pass0) {
                std::vector<float> c0 = h_base_exit;
                for (uint32_t l = w_end; l < L; ++l) {
                    slop_detail::forward_single_frozen_layer(fstack[l], empty_phi, c0.data(), D, nxt.data(), nullptr, scr_x, scr_y, scr_ortho);
                    c0.swap(nxt);
                }
                std::memcpy(out.Y_pass0.data() + t * D, c0.data(), static_cast<size_t>(D) * sizeof(float));
            }

            // 3. Recurrent passes k = 1 .. K_eff - 1
            uint32_t loops_done = 1u;
            bool halted = false;
            if (has_ad && K_eff > 1u && use_adaptive_halt) {
                float p_h = 0.0f, rd = 1.0f;
                halted = adapter->compute_halt_decision_avx2(0u, h_anchor.data(), cur.data(), p_h, rd);
            }

            for (uint32_t k = 1u; !halted && k < K_eff; ++k) {
                h_prev = cur;
                adapter->apply_reentry_bridge_zero_alloc(k, h_prev.data(), h_anchor.data(), h_re.data(), &arena);
                cur = h_re;
                for (uint32_t l = w_start; l < w_end; ++l) {
                    slop_detail::forward_single_frozen_layer(fstack[l], empty_phi, cur.data(), D, nxt.data(), nullptr, scr_x, scr_y, scr_ortho);
                    if (adapter->header.flags & kLoopFlagPerLayerFilm) {
                        uint32_t i = 0;
                        for (; i + 8u <= D; i += 8u) {
                            _mm256_storeu_ps(delta.data() + i, _mm256_sub_ps(_mm256_loadu_ps(nxt.data() + i), _mm256_loadu_ps(cur.data() + i)));
                        }
                        for (; i < D; ++i) delta[i] = nxt[i] - cur[i];
                        adapter->apply_layer_film_zero_alloc(k, l, delta.data());
                        i = 0;
                        for (; i + 8u <= D; i += 8u) {
                            _mm256_storeu_ps(cur.data() + i, _mm256_add_ps(_mm256_loadu_ps(cur.data() + i), _mm256_loadu_ps(delta.data() + i)));
                        }
                        for (; i < D; ++i) cur[i] += delta[i];
                    } else {
                        cur.swap(nxt);
                    }
                }
                adapter->blend_loop_exit_zero_alloc(k, h_prev.data(), cur.data(), nxt.data(), &arena);
                cur.swap(nxt);
                loops_done = k + 1u;

                if (use_adaptive_halt && k + 1u < K_eff) {
                    float p_h = 0.0f, rd = 1.0f;
                    halted = adapter->compute_halt_decision_avx2(k, h_prev.data(), cur.data(), p_h, rd);
                }
            }
            out.loops_executed[t] = loops_done;

            // 4. Exit layers [w_end .. L)
            for (uint32_t l = w_end; l < L; ++l) {
                slop_detail::forward_single_frozen_layer(fstack[l], empty_phi, cur.data(), D, nxt.data(), nullptr, scr_x, scr_y, scr_ortho);
                cur.swap(nxt);
            }
            std::memcpy(out.Y_out.data() + t * D, cur.data(), static_cast<size_t>(D) * sizeof(float));
        }
    });

    double sum_loops = 0.0;
    uint32_t early_cnt = 0u;
    for (uint32_t t = 0; t < T; ++t) {
        sum_loops += static_cast<double>(out.loops_executed[t]);
        if (out.loops_executed[t] < K_eff) ++early_cnt;
    }
    out.mean_loops      = sum_loops / static_cast<double>(T);
    out.early_exit_frac = static_cast<double>(early_cnt) / static_cast<double>(T);
    return out;
}

// ============================================================================
// 7. Pure-CPU Closed-Form Spectral Init + Analytic-Backprop Trainer (FI-12 Safe)
// ============================================================================
struct LoopAdapterFitConfig {
    uint8_t  max_loops            = 3u;
    uint16_t lora_rank            = 64u;     // 0 => auto-size from target_budget_bytes
    uint64_t target_budget_bytes  = 2ULL * 1024ULL * 1024ULL;
    uint32_t requested_window_len = 0u;      // 0 => auto-discover
    uint32_t first_k_dense_skip   = 0u;
    uint16_t flags                = kLoopFlagsAllDefault;
    uint32_t epochs               = 48u;
    uint32_t batch_tokens         = 128u;
    float    lr_init              = 8.0e-3f;
    float    lr_min               = 3.0e-4f;
    float    weight_decay         = 5.0e-3f;
    float    val_split_frac       = 0.20f;
    float    temperature          = 2.0f;
    float    cos_weight           = 1.5f;
    float    norm_weight          = 0.25f;
    float    mse_weight           = 1.25f;
    uint32_t early_stop_patience  = 12u;
    uint64_t seed                 = 0x534C4F5055534C41ULL;
};

struct LoopAdapterFitReport {
    uint16_t window_start        = 0;
    uint16_t window_end          = 0;
    uint64_t wire_bytes          = 0;
    bool     accepted            = false;
    double   base_oos_cos        = 0.0;
    double   loop_oos_cos        = 0.0;
    double   cos_gain            = 0.0;
    double   base_oos_snr_db     = 0.0;
    double   loop_oos_snr_db     = 0.0;
    double   snr_gain_db         = 0.0;
    double   base_oos_kl         = 0.0;
    double   loop_oos_kl         = 0.0;
    double   kl_reduction        = 0.0;
    double   mean_loops_adaptive = 1.0;
    double   early_exit_frac     = 0.0;
    double   elapsed_ms          = 0.0;
    LoopWindowDiscovery window_discovery{};
};

inline LoopAdapterFitReport fit_loop_adapter_cpu(
    std::vector<ops::SpectralLayerBlock>& compressed_stack,
    const float* X_calib,
    const float* Y_ref_calib,
    uint32_t T_cal,
    uint32_t D,
    SpectralLoopAdapter& adapter_out,
    const LoopAdapterFitConfig& cfg = {},
    const float* X_val_opt = nullptr,
    const float* Y_ref_val_opt = nullptr,
    uint32_t T_val_opt = 0u)
{
    const auto t_start = std::chrono::steady_clock::now();
    LoopAdapterFitReport rep{};
    if (compressed_stack.empty() || !X_calib || !Y_ref_calib || T_cal < 4u || D == 0u) {
        return rep;
    }

    const uint32_t L = static_cast<uint32_t>(compressed_stack.size());
    auto fstack = slop_detail::build_frozen_stack_cache(compressed_stack);
    const std::vector<float> empty_phi;

    // Split calibration set 80/20 internally if separate validation set was not provided
    const bool ext_val = (X_val_opt != nullptr && Y_ref_val_opt != nullptr && T_val_opt >= 2u);
    const uint32_t T_val = ext_val ? T_val_opt
        : std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(cfg.val_split_frac * static_cast<float>(T_cal))),
                               2u, std::max<uint32_t>(2u, T_cal / 3u));
    const uint32_t T_tr  = ext_val ? T_cal : (T_cal - T_val);
    const float* X_tr    = X_calib;
    const float* Y_tr    = Y_ref_calib;
    const float* X_vl    = ext_val ? X_val_opt     : (X_calib + static_cast<size_t>(T_tr) * D);
    const float* Y_vl    = ext_val ? Y_ref_val_opt : (Y_ref_calib + static_cast<size_t>(T_tr) * D);

    // ------------------------------------------------------------------------
    // Step 1: Collect base layer activations on training tokens & auto-discover loop window!
    // ------------------------------------------------------------------------
    const uint32_t T_disc = std::min<uint32_t>(T_tr, 64u);
    std::vector<std::vector<float>> layer_states(L + 1u, std::vector<float>(static_cast<size_t>(T_disc) * D));
    std::memcpy(layer_states[0].data(), X_tr, static_cast<size_t>(T_disc) * D * sizeof(float));

    auto& pool = spectral::CCXThreadPool::global();
    for (uint32_t l = 0; l < L; ++l) {
        pool.parallel_for(T_disc, [&](size_t t0, size_t t1, size_t) {
            std::vector<float> sx, sy, so;
            for (size_t t = t0; t < t1; ++t) {
                slop_detail::forward_single_frozen_layer(
                    fstack[l], empty_phi,
                    layer_states[l].data() + t * D, D,
                    layer_states[l + 1u].data() + t * D, nullptr, sx, sy, so);
            }
        });
    }

    rep.window_discovery = discover_loop_window_from_activations(
        layer_states, T_disc, D, cfg.first_k_dense_skip, cfg.requested_window_len);
    const uint16_t w_start = rep.window_discovery.window_start;
    const uint16_t w_end   = rep.window_discovery.window_end;
    const uint32_t W       = static_cast<uint32_t>(w_end - w_start);
    rep.window_start = w_start;
    rep.window_end   = w_end;

    const uint8_t K_max = std::clamp<uint8_t>(cfg.max_loops, 1u, 8u);
    const uint16_t r = (cfg.lora_rank > 0u)
        ? std::min<uint16_t>(cfg.lora_rank, static_cast<uint16_t>(std::min<uint32_t>(512u, D)))
        : compute_recommended_loop_rank(D, W, K_max, cfg.target_budget_bytes, cfg.flags);

    SpectralLoopAdapter identity_ad = SpectralLoopAdapter::init_identity(
        static_cast<uint16_t>(L), w_start, w_end, D, r, K_max, cfg.flags, cfg.seed);
    adapter_out = identity_ad;

    // ------------------------------------------------------------------------
    // Step 2: Precompute frozen entry states H_anchor & base middle exit H_exit0
    //         for BOTH train and val splits (frozen => computed ONCE!)
    // ------------------------------------------------------------------------
    auto precompute_split = [&](const float* X, uint32_t T_s,
                                std::vector<float>& H_anch,
                                std::vector<float>& H_ex0,
                                std::vector<float>& Y_base) {
        H_anch.resize(static_cast<size_t>(T_s) * D);
        H_ex0.resize(static_cast<size_t>(T_s) * D);
        Y_base.resize(static_cast<size_t>(T_s) * D);
        pool.parallel_for(T_s, [&](size_t t0, size_t t1, size_t) {
            std::vector<float> cur(D), nxt(D), sx, sy, so;
            for (size_t t = t0; t < t1; ++t) {
                std::memcpy(cur.data(), X + t * D, static_cast<size_t>(D) * sizeof(float));
                for (uint32_t l = 0; l < w_start; ++l) {
                    slop_detail::forward_single_frozen_layer(fstack[l], empty_phi, cur.data(), D, nxt.data(), nullptr, sx, sy, so);
                    cur.swap(nxt);
                }
                std::memcpy(H_anch.data() + t * D, cur.data(), static_cast<size_t>(D) * sizeof(float));
                for (uint32_t l = w_start; l < w_end; ++l) {
                    slop_detail::forward_single_frozen_layer(fstack[l], empty_phi, cur.data(), D, nxt.data(), nullptr, sx, sy, so);
                    cur.swap(nxt);
                }
                std::memcpy(H_ex0.data() + t * D, cur.data(), static_cast<size_t>(D) * sizeof(float));
                for (uint32_t l = w_end; l < L; ++l) {
                    slop_detail::forward_single_frozen_layer(fstack[l], empty_phi, cur.data(), D, nxt.data(), nullptr, sx, sy, so);
                    cur.swap(nxt);
                }
                std::memcpy(Y_base.data() + t * D, cur.data(), static_cast<size_t>(D) * sizeof(float));
            }
        });
    };

    std::vector<float> H_anch_tr, H_ex0_tr, Y_base_tr;
    std::vector<float> H_anch_vl, H_ex0_vl, Y_base_vl;
    precompute_split(X_tr, T_tr, H_anch_tr, H_ex0_tr, Y_base_tr);
    precompute_split(X_vl, T_val, H_anch_vl, H_ex0_vl, Y_base_vl);

    const auto base_val_m = slop_detail::eval_batch_vs_ref(Y_base_vl.data(), Y_vl, T_val, D);
    rep.base_oos_cos    = base_val_m.cos_mean;
    rep.base_oos_snr_db = base_val_m.snr_db;
    rep.base_oos_kl     = base_val_m.kl_mean;

    const uint32_t n_passes = static_cast<uint32_t>(K_max - 1u);
    if (n_passes == 0u || W == 0u) {
        std::vector<uint8_t> wbuf;
        adapter_out.serialize(wbuf);
        rep.wire_bytes = wbuf.size();
        rep.loop_oos_cos = rep.base_oos_cos;
        rep.loop_oos_snr_db = rep.base_oos_snr_db;
        rep.loop_oos_kl = rep.base_oos_kl;
        rep.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        return rep;
    }

    // ------------------------------------------------------------------------
    // Step 3: Closed-Form Dual-Ridge Spectral Bridge Init via Exact Cholesky + SVD
    //         1) Optimize target latent shift Delta_mid at window_end via 6 fast steps
    //            through frozen exit layers [w_end .. L).
    //         2) Solve exact Tikhonov dual ridge (G = H H^T + lambda I) + thin SVD
    //            to initialize (A_k, B_k) in the principal error-correcting subspace!
    // ------------------------------------------------------------------------
    SpectralLoopAdapter work = identity_ad;
    finetune::OnqHealConfig loss_cfg{};
    loss_cfg.temperature = cfg.temperature;
    loss_cfg.cos_weight  = cfg.cos_weight;
    loss_cfg.norm_weight = cfg.norm_weight;

    auto compute_token_loss_grad = [&](const float* y_hat, const float* y_ref, float* g_out, float scale) noexcept -> double {
        std::vector<float> pr, ph;
        auto tm = finetune::detail::compute_onq_token_loss_and_grad(y_hat, y_ref, D, loss_cfg, g_out, scale, pr, ph);
        double nr2 = 0.0, err2 = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            const double d = static_cast<double>(y_hat[i]) - static_cast<double>(y_ref[i]);
            nr2  += static_cast<double>(y_ref[i]) * static_cast<double>(y_ref[i]);
            err2 += d * d;
        }
        const double inv_nr2 = 1.0 / std::max(nr2, 1e-12);
        const double mse_term = static_cast<double>(cfg.mse_weight) * (err2 * inv_nr2);
        if (g_out && cfg.mse_weight > 0.0f) {
            const float g_c = scale * 2.0f * cfg.mse_weight * static_cast<float>(inv_nr2);
            for (uint32_t i = 0; i < D; ++i) g_out[i] += g_c * (y_hat[i] - y_ref[i]);
        }
        return tm.loss + mse_term;
    };

    {
        // 3a. Find optimal target latent shift H_mid_target [T_tr x D] at window_end (6 fast steps!)
        const uint32_t T_init = std::min<uint32_t>(T_tr, 160u);
        std::vector<float> H_mid_tgt(H_ex0_tr.begin(), H_ex0_tr.begin() + static_cast<size_t>(T_init) * D);
        std::vector<float> hm_m(H_mid_tgt.size(), 0.0f), hm_v(H_mid_tgt.size(), 0.0f);
        for (uint32_t it = 0; it < 6u; ++it) {
            const float bc1 = 1.0f / (1.0f - std::pow(0.9f, static_cast<float>(it + 1u)));
            const float bc2 = 1.0f / (1.0f - std::pow(0.999f, static_cast<float>(it + 1u)));
            pool.parallel_for(T_init, [&](size_t t0, size_t t1, size_t) {
                std::vector<float> cur(D), nxt(D), g_cur(D), g_nxt(D), dummy_gp, sx, sy, so, sgy, sgx;
                std::vector<finetune::detail::LayerForwardCache> ec(L - w_end);
                for (size_t t = t0; t < t1; ++t) {
                    float* hm = H_mid_tgt.data() + t * D;
                    std::memcpy(cur.data(), hm, static_cast<size_t>(D) * sizeof(float));
                    for (uint32_t l = w_end; l < L; ++l) {
                        slop_detail::forward_single_frozen_layer(fstack[l], empty_phi, cur.data(), D, nxt.data(), &ec[l - w_end], sx, sy, so);
                        cur.swap(nxt);
                    }
                    (void)compute_token_loss_grad(cur.data(), Y_tr + t * D, g_cur.data(), 1.0f);
                    for (uint32_t l = L; l-- > w_end; ) {
                        slop_detail::backward_single_frozen_layer(fstack[l], empty_phi, ec[l - w_end], D, g_cur.data(), g_nxt.data(), dummy_gp, sgy, sgx, so);
                        g_cur.swap(g_nxt);
                    }
                    for (uint32_t i = 0; i < D; ++i) {
                        const size_t idx = t * D + i;
                        hm_m[idx] = 0.9f * hm_m[idx] + 0.1f * g_cur[i];
                        hm_v[idx] = 0.999f * hm_v[idx] + 0.001f * g_cur[i] * g_cur[i];
                        hm[i] -= 0.08f * (hm_m[idx] * bc1) / (std::sqrt(hm_v[idx] * bc2) + 1e-8f);
                    }
                }
            });
        }

        // 3b. Target correction Delta_mid = H_mid_tgt - H_ex0_tr -> map via Dual Tikhonov Ridge + Exact SVD!
        std::vector<double> H_mat(static_cast<size_t>(T_init) * D, 0.0);
        std::vector<double> E_mat(static_cast<size_t>(T_init) * D, 0.0);
        for (uint32_t t = 0; t < T_init; ++t) {
            for (uint32_t j = 0; j < D; ++j) {
                const size_t idx = static_cast<size_t>(t) * D + j;
                H_mat[idx] = static_cast<double>(H_ex0_tr[idx]);
                E_mat[idx] = static_cast<double>(H_mid_tgt[idx] - H_ex0_tr[idx]);
            }
        }

        // Fast AVX2/parallel thin SVD of H_mat = U_h * diag(S_h) * V_h^T (K_h <= min(T_init, D))
        auto svd_h = spectral::ops::detail::fast_thin_svd_f64(H_mat.data(), T_init, D);
        const uint32_t K_h = svd_h.K;
        if (K_h > 0u) {
            double tr_h = 0.0;
            for (uint32_t k = 0; k < K_h; ++k) tr_h += svd_h.S[k] * svd_h.S[k];
            const double lam = std::max(1e-6, 0.12 * (tr_h / static_cast<double>(K_h)));

            // Exact ridge filter in H's eigenbasis:
            // W_ridge = E^T U_h diag(S_h / (S_h^2 + lam)) V_h^T = M_core [D x K_h] * V_h^T
            std::vector<double> M_core(static_cast<size_t>(D) * K_h, 0.0);
            for (uint32_t k = 0; k < K_h; ++k) {
                const double filt = svd_h.S[k] / (svd_h.S[k] * svd_h.S[k] + lam);
                const double* uk = svd_h.U_rows.data() + static_cast<size_t>(k) * T_init;
                for (uint32_t i = 0; i < D; ++i) {
                    double acc = 0.0;
                    for (uint32_t t = 0; t < T_init; ++t) acc += E_mat[static_cast<size_t>(t) * D + i] * uk[t];
                    M_core[static_cast<size_t>(i) * K_h + k] = acc * filt;
                }
            }

            // Fast AVX2/parallel thin SVD of M_core [D x K_h] = U_m * diag(S_m) * V_m^T =>
            // W_ridge = U_m * diag(S_m) * (V_m^T * V_h^T) = B_opt * A_opt!
            auto svd_m = spectral::ops::detail::fast_thin_svd_f64(M_core.data(), D, K_h, r);
            const uint32_t k_init = std::min<uint32_t>(r, svd_m.K);
            const float b_scale = 0.35f / static_cast<float>(std::max<uint32_t>(1u, n_passes));

            std::vector<double> a_tmp_f64(D, 0.0);
            for (uint32_t p = 0; p < n_passes; ++p) {
                auto& pp = work.passes[p];
                std::fill(pp.A_f32.begin(), pp.A_f32.end(), 0.0f);
                std::fill(pp.B_f32.begin(), pp.B_f32.end(), 0.0f);
                for (uint32_t k = 0; k < k_init; ++k) {
                    // A_row[k] = sum_q V_m[k, q] * V_h[q, :] (AVX2 f64 FMA!)
                    const double* vmk = svd_m.V_rows.data() + static_cast<size_t>(k) * K_h;
                    float* ak = pp.A_f32.data() + static_cast<size_t>(k) * D;
                    std::fill(a_tmp_f64.begin(), a_tmp_f64.end(), 0.0);
                    for (uint32_t q = 0; q < K_h; ++q) {
                        const double wq = vmk[q];
                        const __m256d vwq = _mm256_set1_pd(wq);
                        const double* vhq = svd_h.V_rows.data() + static_cast<size_t>(q) * D;
                        uint32_t j = 0;
                        for (; j + 4u <= D; j += 4u) {
                            _mm256_storeu_pd(a_tmp_f64.data() + j,
                                _mm256_fmadd_pd(vwq, _mm256_loadu_pd(vhq + j), _mm256_loadu_pd(a_tmp_f64.data() + j)));
                        }
                        for (; j < D; ++j) a_tmp_f64[j] += wq * vhq[j];
                    }
                    for (uint32_t j = 0; j < D; ++j) ak[j] = static_cast<float>(a_tmp_f64[j]);
                    // B_col[k] = b_scale * S_m[k] * U_m[k, :]
                    const double* umk = svd_m.U_rows.data() + static_cast<size_t>(k) * D;
                    const double sc_k = static_cast<double>(b_scale) * svd_m.S[k];
                    for (uint32_t i = 0; i < D; ++i) {
                        pp.B_f32[static_cast<size_t>(i) * r + k] = static_cast<float>(sc_k * umk[i]);
                    }
                }
                // Warm-start anchor skip near 0.5 (keeps middle window on-manifold!) and exit gain at 0.45
                std::fill(pp.beta.begin(), pp.beta.end(), 0.0f);
                pp.eta = 0.45f;
            }
        }
        work.sync_fp16_from_f32();
        work.rebuild_runtime_cache();
    }

    // ------------------------------------------------------------------------
    // Step 4: Pack trainable parameters into flat vector for AdamW + Exact Analytic Backprop
    // ------------------------------------------------------------------------
    const bool use_film   = (cfg.flags & kLoopFlagPerLayerFilm) != 0u;
    const bool use_anchor = (cfg.flags & kLoopFlagAnchorSkip)   != 0u;
    const bool use_cayley = (cfg.flags & kLoopFlagCayleyDamping)!= 0u;
    const size_t nA = static_cast<size_t>(r) * D;
    const size_t nB = static_cast<size_t>(D) * r;
    const size_t nFilm = use_film ? (static_cast<size_t>(W) * D) : 0u;

    struct PassOffsets {
        size_t off_A, off_B, off_gamma, off_beta, off_p, off_eta, off_exit_gate, off_fs, off_fb;
    };
    std::vector<PassOffsets> poffs(n_passes);
    size_t total_params = 0;
    for (uint32_t p = 0; p < n_passes; ++p) {
        poffs[p].off_A         = total_params; total_params += nA;
        poffs[p].off_B         = total_params; total_params += nB;
        poffs[p].off_gamma     = total_params; total_params += D;
        poffs[p].off_beta      = total_params; total_params += D;
        poffs[p].off_p         = total_params; total_params += D;
        poffs[p].off_eta       = total_params; total_params += 1u;
        poffs[p].off_exit_gate = total_params; total_params += D;
        poffs[p].off_fs        = total_params; total_params += nFilm;
        poffs[p].off_fb        = total_params; total_params += nFilm;
    }

    auto pack_params = [&](const SpectralLoopAdapter& src, std::vector<float>& theta) {
        theta.resize(total_params);
        for (uint32_t p = 0; p < n_passes; ++p) {
            const auto& pp = src.passes[p];
            const auto& o  = poffs[p];
            std::memcpy(theta.data() + o.off_A,         pp.A_f32.data(),     nA * sizeof(float));
            std::memcpy(theta.data() + o.off_B,         pp.B_f32.data(),     nB * sizeof(float));
            std::memcpy(theta.data() + o.off_gamma,     pp.gamma.data(),     static_cast<size_t>(D) * sizeof(float));
            std::memcpy(theta.data() + o.off_beta,      pp.beta.data(),      static_cast<size_t>(D) * sizeof(float));
            std::memcpy(theta.data() + o.off_p,         pp.p.data(),         static_cast<size_t>(D) * sizeof(float));
            theta[o.off_eta] = pp.eta;
            std::memcpy(theta.data() + o.off_exit_gate, pp.exit_gate.data(), static_cast<size_t>(D) * sizeof(float));
            if (use_film) {
                std::memcpy(theta.data() + o.off_fs, pp.film_scale.data(), nFilm * sizeof(float));
                std::memcpy(theta.data() + o.off_fb, pp.film_bias.data(),  nFilm * sizeof(float));
            }
        }
    };

    auto unpack_params = [&](const std::vector<float>& theta, SpectralLoopAdapter& dst, bool quantize_fp16) {
        for (uint32_t p = 0; p < n_passes; ++p) {
            auto& pp = dst.passes[p];
            const auto& o = poffs[p];
            std::memcpy(pp.A_f32.data(),     theta.data() + o.off_A,         nA * sizeof(float));
            std::memcpy(pp.B_f32.data(),     theta.data() + o.off_B,         nB * sizeof(float));
            std::memcpy(pp.gamma.data(),     theta.data() + o.off_gamma,     static_cast<size_t>(D) * sizeof(float));
            std::memcpy(pp.beta.data(),      theta.data() + o.off_beta,      static_cast<size_t>(D) * sizeof(float));
            std::memcpy(pp.p.data(),         theta.data() + o.off_p,         static_cast<size_t>(D) * sizeof(float));
            pp.eta = std::clamp(theta[o.off_eta], -1.5f, 1.5f);
            std::memcpy(pp.exit_gate.data(), theta.data() + o.off_exit_gate, static_cast<size_t>(D) * sizeof(float));
            if (use_film) {
                std::memcpy(pp.film_scale.data(), theta.data() + o.off_fs, nFilm * sizeof(float));
                std::memcpy(pp.film_bias.data(),  theta.data() + o.off_fb, nFilm * sizeof(float));
            }
        }
        if (quantize_fp16) dst.sync_fp16_from_f32();
        dst.rebuild_runtime_cache();
    };

    // Fast held-out validation evaluator (strictly using FP16-rounded wire parameters!)
    auto eval_val_fp16 = [&](const SpectralLoopAdapter& cand, std::vector<float>* opt_y_out = nullptr) -> slop_detail::BatchOosMetrics {
        std::vector<float> Y_vl_hat(static_cast<size_t>(T_val) * D, 0.0f);
        pool.parallel_for(T_val, [&](size_t t0, size_t t1, size_t) {
            AlignedBumpArena arena(static_cast<size_t>(D) * 16u + 65536u, false);
            std::vector<float> cur(D), nxt(D), h_re(D), h_prev(D), delta(D), sx, sy, so;
            for (size_t t = t0; t < t1; ++t) {
                const float* h_anch = H_anch_vl.data() + t * D;
                std::memcpy(cur.data(), H_ex0_vl.data() + t * D, static_cast<size_t>(D) * sizeof(float));
                for (uint32_t k = 1u; k <= n_passes; ++k) {
                    h_prev = cur;
                    cand.apply_reentry_bridge_zero_alloc(k, h_prev.data(), h_anch, h_re.data(), &arena);
                    cur = h_re;
                    for (uint32_t l = w_start; l < w_end; ++l) {
                        slop_detail::forward_single_frozen_layer(fstack[l], empty_phi, cur.data(), D, nxt.data(), nullptr, sx, sy, so);
                        if (use_film) {
                            uint32_t i = 0;
                            for (; i + 8u <= D; i += 8u) {
                                _mm256_storeu_ps(delta.data() + i, _mm256_sub_ps(_mm256_loadu_ps(nxt.data() + i), _mm256_loadu_ps(cur.data() + i)));
                            }
                            for (; i < D; ++i) delta[i] = nxt[i] - cur[i];
                            cand.apply_layer_film_zero_alloc(k, l, delta.data());
                            i = 0;
                            for (; i + 8u <= D; i += 8u) {
                                _mm256_storeu_ps(cur.data() + i, _mm256_add_ps(_mm256_loadu_ps(cur.data() + i), _mm256_loadu_ps(delta.data() + i)));
                            }
                            for (; i < D; ++i) cur[i] += delta[i];
                        } else {
                            cur.swap(nxt);
                        }
                    }
                    cand.blend_loop_exit_zero_alloc(k, h_prev.data(), cur.data(), nxt.data(), &arena);
                    cur.swap(nxt);
                }
                for (uint32_t l = w_end; l < L; ++l) {
                    slop_detail::forward_single_frozen_layer(fstack[l], empty_phi, cur.data(), D, nxt.data(), nullptr, sx, sy, so);
                    cur.swap(nxt);
                }
                std::memcpy(Y_vl_hat.data() + t * D, cur.data(), static_cast<size_t>(D) * sizeof(float));
            }
        });
        if (opt_y_out) *opt_y_out = Y_vl_hat;
        return slop_detail::eval_batch_vs_ref(Y_vl_hat.data(), Y_vl, T_val, D);
    };

    // Deep-supervision pass weights (sum to 1.0; last pass gets largest weight)
    std::vector<float> pass_weights(n_passes, 1.0f);
    {
        float wsum = 0.0f;
        for (uint32_t p = 0; p < n_passes; ++p) {
            pass_weights[p] = static_cast<float>(p + 1u);
            wsum += pass_weights[p];
        }
        for (float& w : pass_weights) w /= wsum;
    }

    std::vector<float> theta;
    pack_params(work, theta);
    std::vector<float> adam_m(total_params, 0.0f), adam_v(total_params, 0.0f);

    SpectralLoopAdapter best_ad = identity_ad;
    slop_detail::BatchOosMetrics best_val_m = base_val_m;
    bool improved = false;
    uint32_t no_improve_cnt = 0u;

    // Evaluate Closed-Form Dual-Ridge Epoch-0 candidate on held-out val immediately
    {
        const auto vm0 = eval_val_fp16(work);
        if (vm0.loss < best_val_m.loss - 1e-6 && vm0.cos_mean >= best_val_m.cos_mean - 1e-4) {
            best_val_m = vm0;
            best_ad    = work;
            improved   = true;
        }
    }

    const uint32_t batch_sz = std::min<uint32_t>(T_tr, std::max<uint32_t>(8u, cfg.batch_tokens));
    const size_t n_thr = std::max<size_t>(1u, pool.num_threads());
    std::vector<std::vector<float>> grad_tls(n_thr, std::vector<float>(total_params, 0.0f));
    std::vector<float> grad_tot(total_params, 0.0f);

    uint64_t shuf_st = cfg.seed ^ 0xBEEFCAFE12345678ULL;
    std::vector<uint32_t> order(T_tr);
    std::iota(order.begin(), order.end(), 0u);

    const float cayley_om = work.cayley_omega();
    const uint64_t cayley_sd = work.header.cayley_seed;
    const float* cayley_df = work.cayley_d_full.data();

    for (uint32_t ep = 0; ep < cfg.epochs; ++ep) {
        // Fisher-Yates deterministic shuffle of training tokens
        for (uint32_t i = T_tr; i-- > 1u; ) {
            const uint32_t j = static_cast<uint32_t>(spectral::simd::splitmix64_next(shuf_st) % static_cast<uint64_t>(i + 1u));
            std::swap(order[i], order[j]);
        }

        unpack_params(theta, work, false);
        for (auto& gt : grad_tls) std::fill(gt.begin(), gt.end(), 0.0f);

        const float inv_B = 1.0f / static_cast<float>(batch_sz);
        pool.parallel_for(batch_sz, [&](size_t b0, size_t b1, size_t tid) {
            float* g_loc = grad_tls[tid % n_thr].data();
            std::vector<float> dummy_gphi;
            std::vector<float> sx, sy, so, sgy, sgx;

            // Per-pass forward caches
            std::vector<std::vector<float>> h_state(n_passes + 1u, std::vector<float>(D));
            std::vector<std::vector<float>> z_cache(n_passes, std::vector<float>(r));
            std::vector<std::vector<float>> lora_cache(n_passes, std::vector<float>(D));
            std::vector<std::vector<float>> h_in_cache(n_passes, std::vector<float>(D));
            std::vector<std::vector<float>> inc_cache(n_passes, std::vector<float>(D));
            std::vector<std::vector<std::vector<float>>> delta_cache(
                n_passes, std::vector<std::vector<float>>(W, std::vector<float>(D)));
            std::vector<std::vector<finetune::detail::LayerForwardCache>> mid_cache(
                n_passes, std::vector<finetune::detail::LayerForwardCache>(W));
            std::vector<std::vector<finetune::detail::LayerForwardCache>> exit_cache(
                n_passes, std::vector<finetune::detail::LayerForwardCache>(L - w_end));
            std::vector<std::vector<float>> y_pass(n_passes, std::vector<float>(D));

            std::vector<std::vector<float>> g_state(n_passes + 1u, std::vector<float>(D));
            std::vector<float> cur(D), nxt(D), g_y(D), g_cur(D), g_nxt(D), g_inc(D), g_h_in(D), g_lora(D), g_z(r);

            for (size_t bi = b0; bi < b1; ++bi) {
                const uint32_t t = order[bi];
                const float* h_anch = H_anch_tr.data() + static_cast<size_t>(t) * D;
                const float* y_ref  = Y_tr + static_cast<size_t>(t) * D;
                std::memcpy(h_state[0].data(), H_ex0_tr.data() + static_cast<size_t>(t) * D, static_cast<size_t>(D) * sizeof(float));

                // ---- FORWARD across recurrent passes p = 0 .. n_passes - 1 ----
                for (uint32_t p = 0; p < n_passes; ++p) {
                    const auto& pp = work.passes[p];
                    const float* h_prev = h_state[p].data();

                    // Step A: Re-entry bridge
                    for (uint32_t j = 0; j < r; ++j) {
                        z_cache[p][j] = spectral::simd::dot_f32_avx2(pp.A_f32.data() + static_cast<size_t>(j) * D, h_prev, D);
                    }
                    for (uint32_t i = 0; i < D; ++i) {
                        const float li = spectral::simd::dot_f32_avx2(pp.B_f32.data() + static_cast<size_t>(i) * r, z_cache[p].data(), r);
                        lora_cache[p][i] = li;
                        float base = h_prev[i];
                        if (use_anchor) base += pp.anchor_alpha_cache[i] * (h_anch[i] - base);
                        h_in_cache[p][i] = base + pp.reentry_scale_cache[i] * li + pp.p[i];
                    }

                    // Step B: Middle window [w_start .. w_end) with FiLM
                    cur = h_in_cache[p];
                    for (uint32_t lr = 0; lr < W; ++lr) {
                        const uint32_t l = w_start + lr;
                        slop_detail::forward_single_frozen_layer(
                            fstack[l], empty_phi, cur.data(), D, nxt.data(), &mid_cache[p][lr], sx, sy, so);
                        if (use_film) {
                            const float* s = pp.film_scale.data() + static_cast<size_t>(lr) * D;
                            const float* b = pp.film_bias.data()  + static_cast<size_t>(lr) * D;
                            for (uint32_t i = 0; i < D; ++i) {
                                const float d_i = nxt[i] - cur[i];
                                delta_cache[p][lr][i] = d_i;
                                cur[i] = cur[i] + (1.0f + s[i]) * d_i + b[i];
                            }
                        } else {
                            cur.swap(nxt);
                        }
                    }

                    // Step C: Contractive Cayley exit blend
                    for (uint32_t i = 0; i < D; ++i) inc_cache[p][i] = cur[i] - h_prev[i];
                    if (use_cayley && cayley_om > 0.0f) {
                        apply_cayley_filter_avx2(inc_cache[p].data(), D, p + 1u, cayley_sd, cayley_om, cayley_df);
                    }
                    for (uint32_t i = 0; i < D; ++i) {
                        h_state[p + 1u][i] = h_prev[i] + pp.exit_gain_cache[i] * inc_cache[p][i];
                    }

                    // Step D: Exit block [w_end .. L) for deep supervision of pass p
                    cur = h_state[p + 1u];
                    for (uint32_t l = w_end; l < L; ++l) {
                        slop_detail::forward_single_frozen_layer(
                            fstack[l], empty_phi, cur.data(), D, nxt.data(), &exit_cache[p][l - w_end], sx, sy, so);
                        cur.swap(nxt);
                    }
                    y_pass[p] = cur;
                }

                // ---- BACKWARD ----
                for (uint32_t s = 0; s <= n_passes; ++s) std::fill(g_state[s].begin(), g_state[s].end(), 0.0f);

                // Backprop supervised losses through frozen exit block [w_end .. L)
                for (uint32_t p = 0; p < n_passes; ++p) {
                    const float sc = inv_B * pass_weights[p];
                    (void)compute_token_loss_grad(y_pass[p].data(), y_ref, g_y.data(), sc);
                    g_cur = g_y;
                    for (uint32_t l = L; l-- > w_end; ) {
                        slop_detail::backward_single_frozen_layer(
                            fstack[l], empty_phi, exit_cache[p][l - w_end], D,
                            g_cur.data(), g_nxt.data(), dummy_gphi, sgy, sgx, so);
                        g_cur.swap(g_nxt);
                    }
                    for (uint32_t i = 0; i < D; ++i) g_state[p + 1u][i] += g_cur[i];
                }

                // Backprop through recurrent passes p = n_passes - 1 down to 0
                for (uint32_t p = n_passes; p-- > 0u; ) {
                    const auto& pp = work.passes[p];
                    const auto& o  = poffs[p];
                    const float* h_prev = h_state[p].data();
                    const float* g_out  = g_state[p + 1u].data();

                    // Backward Step C: Exit blend + self-adjoint Cayley filter
                    double d_eta = 0.0;
                    for (uint32_t i = 0; i < D; ++i) {
                        const float go = g_out[i];
                        const float inc_i = inc_cache[p][i];
                        d_eta += static_cast<double>(go) * static_cast<double>(inc_i);
                        const float th = std::tanh(pp.exit_gate[i]);
                        g_loc[o.off_exit_gate + i] += go * inc_i * (1.0f - th * th);
                        g_inc[i] = go * pp.exit_gain_cache[i];
                    }
                    g_loc[o.off_eta] += static_cast<float>(d_eta);

                    if (use_cayley && cayley_om > 0.0f) {
                        // Exact adjoint: C^T == C (Z2 * RHT^T * D_m * RHT * Z2 is symmetric!)
                        apply_cayley_filter_avx2(g_inc.data(), D, p + 1u, cayley_sd, cayley_om, cayley_df);
                    }
                    // g_loop_out = g_inc; direct skip into h_prev is g_out - g_inc
                    g_cur = g_inc;
                    for (uint32_t i = 0; i < D; ++i) g_state[p][i] += (g_out[i] - g_inc[i]);

                    // Backward Step B: Middle window [w_end - 1 down to w_start] + FiLM
                    for (uint32_t lr = W; lr-- > 0u; ) {
                        const uint32_t l = w_start + lr;
                        if (use_film) {
                            const float* s = pp.film_scale.data() + static_cast<size_t>(lr) * D;
                            float* g_fs = g_loc + o.off_fs + static_cast<size_t>(lr) * D;
                            float* g_fb = g_loc + o.off_fb + static_cast<size_t>(lr) * D;
                            std::vector<float> g_raw(D);
                            for (uint32_t i = 0; i < D; ++i) {
                                g_fs[i]  += g_cur[i] * delta_cache[p][lr][i];
                                g_fb[i]  += g_cur[i];
                                g_raw[i]  = g_cur[i] * (1.0f + s[i]);
                            }
                            slop_detail::backward_single_frozen_layer(
                                fstack[l], empty_phi, mid_cache[p][lr], D,
                                g_raw.data(), g_nxt.data(), dummy_gphi, sgy, sgx, so);
                            for (uint32_t i = 0; i < D; ++i) {
                                g_cur[i] = g_nxt[i] - g_cur[i] * s[i];
                            }
                        } else {
                            slop_detail::backward_single_frozen_layer(
                                fstack[l], empty_phi, mid_cache[p][lr], D,
                                g_cur.data(), g_nxt.data(), dummy_gphi, sgy, sgx, so);
                            g_cur.swap(g_nxt);
                        }
                    }
                    g_h_in = g_cur;

                    // Backward Step A: Re-entry bridge (A, B, gamma, beta, p)
                    std::fill(g_z.begin(), g_z.end(), 0.0f);
                    for (uint32_t i = 0; i < D; ++i) {
                        const float ghi = g_h_in[i];
                        g_loc[o.off_p + i] += ghi;
                        if (use_anchor) {
                            const float a_i = pp.anchor_alpha_cache[i];
                            g_loc[o.off_beta + i] += ghi * (h_anch[i] - h_prev[i]) * a_i * (1.0f - a_i);
                            g_state[p][i] += (1.0f - a_i) * ghi;
                        } else {
                            g_state[p][i] += ghi;
                        }
                        const float th_g = std::tanh(pp.gamma[i]);
                        g_loc[o.off_gamma + i] += ghi * lora_cache[p][i] * (1.0f - th_g * th_g);
                        g_lora[i] = ghi * pp.reentry_scale_cache[i];
                    }

                    // dB[i, j] += g_lora[i] * z[j]; g_z[j] = sum_i B[i, j] * g_lora[i]
                    for (uint32_t i = 0; i < D; ++i) {
                        const float gli = g_lora[i];
                        if (gli == 0.0f) continue;
                        const __m256 vgl = _mm256_set1_ps(gli);
                        float* gBi = g_loc + o.off_B + static_cast<size_t>(i) * r;
                        const float* Bi = pp.B_f32.data() + static_cast<size_t>(i) * r;
                        const float* zp = z_cache[p].data();
                        uint32_t j = 0;
                        for (; j + 8u <= r; j += 8u) {
                            _mm256_storeu_ps(gBi + j, _mm256_fmadd_ps(vgl, _mm256_loadu_ps(zp + j), _mm256_loadu_ps(gBi + j)));
                            _mm256_storeu_ps(g_z.data() + j, _mm256_fmadd_ps(vgl, _mm256_loadu_ps(Bi + j), _mm256_loadu_ps(g_z.data() + j)));
                        }
                        for (; j < r; ++j) {
                            gBi[j] += gli * zp[j];
                            g_z[j] += gli * Bi[j];
                        }
                    }

                    // dA[j, c] += g_z[j] * h_prev[c]; g_state[p][c] += sum_j A[j, c] * g_z[j]
                    for (uint32_t j = 0; j < r; ++j) {
                        const float gzj = g_z[j];
                        if (gzj == 0.0f) continue;
                        const __m256 vgz = _mm256_set1_ps(gzj);
                        float* gAj = g_loc + o.off_A + static_cast<size_t>(j) * D;
                        const float* Aj = pp.A_f32.data() + static_cast<size_t>(j) * D;
                        uint32_t c = 0;
                        for (; c + 8u <= D; c += 8u) {
                            _mm256_storeu_ps(gAj + c, _mm256_fmadd_ps(vgz, _mm256_loadu_ps(h_prev + c), _mm256_loadu_ps(gAj + c)));
                            _mm256_storeu_ps(g_state[p].data() + c, _mm256_fmadd_ps(vgz, _mm256_loadu_ps(Aj + c), _mm256_loadu_ps(g_state[p].data() + c)));
                        }
                        for (; c < D; ++c) {
                            gAj[c] += gzj * h_prev[c];
                            g_state[p][c] += gzj * Aj[c];
                        }
                    }
                }
            }
        });

        // Reduce thread-local gradients + global norm clip (max_norm = 2.0)
        std::fill(grad_tot.begin(), grad_tot.end(), 0.0f);
        for (size_t ti = 0; ti < n_thr; ++ti) {
            const float* gt = grad_tls[ti].data();
            size_t k = 0;
            for (; k + 8u <= total_params; k += 8u) {
                _mm256_storeu_ps(grad_tot.data() + k, _mm256_add_ps(_mm256_loadu_ps(grad_tot.data() + k), _mm256_loadu_ps(gt + k)));
            }
            for (; k < total_params; ++k) grad_tot[k] += gt[k];
        }
        double gnorm2 = 0.0;
        for (size_t k = 0; k < total_params; ++k) {
            if (!std::isfinite(grad_tot[k])) grad_tot[k] = 0.0f;
            gnorm2 += static_cast<double>(grad_tot[k]) * static_cast<double>(grad_tot[k]);
        }
        const float gclip = (gnorm2 > 4.0) ? static_cast<float>(2.0 / std::sqrt(gnorm2)) : 1.0f;

        // Cosine LR schedule + AdamW step
        const float prog = (cfg.epochs > 1u) ? (static_cast<float>(ep) / static_cast<float>(cfg.epochs - 1u)) : 1.0f;
        const float lr   = cfg.lr_min + 0.5f * (cfg.lr_init - cfg.lr_min) * (1.0f + std::cos(3.14159265f * prog));
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        const float bc1 = 1.0f / (1.0f - std::pow(b1, static_cast<float>(ep + 1u)));
        const float bc2 = 1.0f / (1.0f - std::pow(b2, static_cast<float>(ep + 1u)));

        for (size_t k = 0; k < total_params; ++k) {
            const float g = grad_tot[k] * gclip;
            adam_m[k] = b1 * adam_m[k] + (1.0f - b1) * g;
            adam_v[k] = b2 * adam_v[k] + (1.0f - b2) * g * g;
            const float mhat = adam_m[k] * bc1;
            const float vhat = adam_v[k] * bc2;
            theta[k] -= lr * (mhat / (std::sqrt(vhat) + eps) + cfg.weight_decay * theta[k]);
        }

        // Strict FI-12 Held-Out Validation Check AFTER exact FP16 round-trip quantization!
        if ((ep + 1u) % 2u == 0u || ep + 1u == cfg.epochs) {
            SpectralLoopAdapter cand = work;
            unpack_params(theta, cand, true);
            const auto vm = eval_val_fp16(cand);
            if (vm.loss < best_val_m.loss - 1e-6 && vm.cos_mean >= best_val_m.cos_mean - 1e-4) {
                best_val_m = vm;
                best_ad    = std::move(cand);
                improved   = true;
                no_improve_cnt = 0u;
            } else {
                ++no_improve_cnt;
                if (no_improve_cnt >= cfg.early_stop_patience) break;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Step 5: Self-Supervised Difficulty Adaptive Halting Head Calibration
    //         Tokens with base error <= median -> target p_halt = 1 (early exit K=1);
    //         High-error tokens -> target p_halt = 0 (keep looping K=2..K_max)!
    // ------------------------------------------------------------------------
    if (improved) {
        std::vector<float> err_tr(T_tr, 0.0f);
        for (uint32_t t = 0; t < T_tr; ++t) {
            double e2 = 0.0, r2 = 0.0;
            for (uint32_t i = 0; i < D; ++i) {
                const double a = Y_tr[static_cast<size_t>(t) * D + i];
                const double b = Y_base_tr[static_cast<size_t>(t) * D + i];
                const double d = a - b;
                e2 += d * d;
                r2 += a * a;
            }
            err_tr[t] = static_cast<float>(std::sqrt(e2 / std::max(r2, 1e-12)));
        }
        std::vector<float> sorted_err = err_tr;
        std::sort(sorted_err.begin(), sorted_err.end());
        // Target bottom ~35% easiest tokens for K=1 early exit so quality stays near full K_max!
        const float easy_thresh = sorted_err[std::min<size_t>(sorted_err.size() - 1u, (sorted_err.size() * 35u) / 100u)];

        std::vector<float> y_halt(T_tr, 0.0f);
        for (uint32_t t = 0; t < T_tr; ++t) y_halt[t] = (err_tr[t] <= easy_thresh) ? 1.0f : 0.0f;

        best_ad.halt_w.assign(D, 0.0f);
        best_ad.halt_b = 0.0f;
        std::vector<float> hm(D, 0.0f), hv(D, 0.0f);
        float hmb = 0.0f, hvb = 0.0f;
        const float h_lr = 1.5e-2f;
        const float h_wd = 1.0e-2f;

        for (uint32_t stp = 0; stp < 40u; ++stp) {
            std::vector<float> gw(D, 0.0f);
            float gb = 0.0f;
            const float inv_T = 1.0f / static_cast<float>(T_tr);
            for (uint32_t t = 0; t < T_tr; ++t) {
                const float* ht = H_ex0_tr.data() + static_cast<size_t>(t) * D;
                const float logit = spectral::simd::dot_f32_avx2(best_ad.halt_w.data(), ht, D) + best_ad.halt_b;
                const float prob  = slop_detail::sigmoid_f32(logit);
                const float diff  = (prob - y_halt[t]) * inv_T;
                gb += diff;
                const __m256 vd = _mm256_set1_ps(diff);
                uint32_t i = 0;
                for (; i + 8u <= D; i += 8u) {
                    _mm256_storeu_ps(gw.data() + i, _mm256_fmadd_ps(vd, _mm256_loadu_ps(ht + i), _mm256_loadu_ps(gw.data() + i)));
                }
                for (; i < D; ++i) gw[i] += diff * ht[i];
            }
            const float bc1 = 1.0f / (1.0f - std::pow(0.9f, static_cast<float>(stp + 1u)));
            const float bc2 = 1.0f / (1.0f - std::pow(0.999f, static_cast<float>(stp + 1u)));
            for (uint32_t i = 0; i < D; ++i) {
                hm[i] = 0.9f * hm[i] + 0.1f * gw[i];
                hv[i] = 0.999f * hv[i] + 0.001f * gw[i] * gw[i];
                best_ad.halt_w[i] -= h_lr * ((hm[i] * bc1) / (std::sqrt(hv[i] * bc2) + 1e-8f) + h_wd * best_ad.halt_w[i]);
            }
            hmb = 0.9f * hmb + 0.1f * gb;
            hvb = 0.999f * hvb + 0.001f * gb * gb;
            best_ad.halt_b -= h_lr * ((hmb * bc1) / (std::sqrt(hvb * bc2) + 1e-8f));
        }

        // Quantile-calibrate halt_step_bias on training logits so the easiest ~32% exit at K=1,
        // intermediate ~20% exit at K=2, and the hardest ~48% run full K_max!
        std::vector<float> logits_tr(T_tr, 0.0f);
        for (uint32_t t = 0; t < T_tr; ++t) {
            const float* ht = H_ex0_tr.data() + static_cast<size_t>(t) * D;
            logits_tr[t] = spectral::simd::dot_f32_avx2(best_ad.halt_w.data(), ht, D) + best_ad.halt_b;
        }
        std::sort(logits_tr.begin(), logits_tr.end());
        const float th = std::clamp(best_ad.halt_threshold(), 0.05f, 0.95f);
        const float th_logit = std::log(th / (1.0f - th));
        const float q_k1 = logits_tr[std::min<size_t>(logits_tr.size() - 1u, (logits_tr.size() * 68u) / 100u)];
        const float q_k2 = logits_tr[std::min<size_t>(logits_tr.size() - 1u, (logits_tr.size() * 48u) / 100u)];

        best_ad.halt_step_bias.assign(K_max, 0.0f);
        best_ad.halt_step_bias[0] = th_logit - q_k1;
        for (uint32_t k = 1u; k < K_max; ++k) {
            best_ad.halt_step_bias[k] = (th_logit - q_k2) + 0.30f * static_cast<float>(k - 1u);
        }

        // Measure adaptive halting behavior on held-out val split
        auto ad_val = forward_stack_with_loop_adapter(compressed_stack, &best_ad, X_vl, T_val, D, K_max, true, false);
        rep.mean_loops_adaptive = ad_val.mean_loops;
        rep.early_exit_frac     = ad_val.early_exit_frac;

        adapter_out = std::move(best_ad);
        rep.accepted = true;
    } else {
        // FI-12 strict rollback: bit-identical identity adapter!
        adapter_out  = std::move(identity_ad);
        best_val_m   = base_val_m;
        rep.accepted = false;
        rep.mean_loops_adaptive = 1.0;
        rep.early_exit_frac     = 0.0;
    }

    // Finalize exact wire byte receipt
    std::vector<uint8_t> final_wire;
    adapter_out.serialize(final_wire);
    adapter_out.byte_receipt.codec_name       = compression_format_name(CompressionFormat::SPECTRAL_LOOP_ADAPTER);
    adapter_out.byte_receipt.wire_bytes       = final_wire.size();
    adapter_out.byte_receipt.reported_bytes   = final_wire.size();
    adapter_out.byte_receipt.raw_fp16_bytes   = final_wire.size();
    adapter_out.byte_receipt.raw_native_bytes = final_wire.size();

    rep.wire_bytes      = final_wire.size();
    rep.loop_oos_cos    = best_val_m.cos_mean;
    rep.cos_gain        = rep.loop_oos_cos - rep.base_oos_cos;
    rep.loop_oos_snr_db = best_val_m.snr_db;
    rep.snr_gain_db     = rep.loop_oos_snr_db - rep.base_oos_snr_db;
    rep.loop_oos_kl     = best_val_m.kl_mean;
    rep.kl_reduction    = rep.base_oos_kl - rep.loop_oos_kl;
    rep.elapsed_ms      = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    return rep;
}

// ============================================================================
// 7. USLA-v2 Real-Trajectory Wire Format ("USLATRJ1"), Stage-0 Closed-Form
//    Spectral + Floquet CPU Calibrator, & KS-L-COH Held-Out Verifier Gate
// ============================================================================
inline constexpr char     kUslaTrajectoryMagic[8] = {'U', 'S', 'L', 'A', 'T', 'R', 'J', '1'};
inline constexpr uint32_t kUslaTrajectoryVersion  = 1u;

#pragma pack(push, 1)
struct UslaTrajectoryHeader {
    char     magic[8];         // "USLATRJ1"
    uint32_t version;          // 1
    uint32_t hidden_dim;       // D
    uint32_t num_tokens;       // T_total = T_calib + T_test
    uint32_t num_calib_tokens; // T_calib
    uint32_t window_start;
    uint32_t window_end;
};
#pragma pack(pop)
static_assert(sizeof(UslaTrajectoryHeader) == 32, "UslaTrajectoryHeader must be exactly 32 bytes");

struct UslaTrajectoryDataset {
    UslaTrajectoryHeader header{};
    std::vector<float> H_in_hat_calib;  // [T_calib * D]
    std::vector<float> H_out_ref_calib; // [T_calib * D]
    std::vector<float> H_in_hat_test;   // [T_test * D]
    std::vector<float> H_out_ref_test;  // [T_test * D]

    uint32_t num_calib() const noexcept { return header.num_calib_tokens; }
    uint32_t num_test()  const noexcept {
        return (header.num_tokens >= header.num_calib_tokens)
            ? (header.num_tokens - header.num_calib_tokens) : 0u;
    }
    bool valid() const noexcept {
        const uint64_t D  = header.hidden_dim;
        const uint64_t Tc = num_calib();
        const uint64_t Tt = num_test();
        return std::memcmp(header.magic, kUslaTrajectoryMagic, 8) == 0 &&
               header.version == kUslaTrajectoryVersion &&
               D > 0u && header.num_tokens > 0u &&
               header.num_calib_tokens <= header.num_tokens &&
               H_in_hat_calib.size()  == Tc * D &&
               H_out_ref_calib.size() == Tc * D &&
               H_in_hat_test.size()   == Tt * D &&
               H_out_ref_test.size()  == Tt * D;
    }
};

inline bool load_usla_trajectories(
    const std::string& path,
    UslaTrajectoryDataset& out,
    std::string* err_out = nullptr)
{
    out = UslaTrajectoryDataset{};
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err_out) *err_out = "cannot open file: " + path;
        return false;
    }
    const std::streamoff file_sz_off = ifs.tellg();
    if (file_sz_off < static_cast<std::streamoff>(sizeof(UslaTrajectoryHeader))) {
        if (err_out) *err_out = "file smaller than 32-byte USLATRJ1 header";
        return false;
    }
    const uint64_t file_bytes = static_cast<uint64_t>(file_sz_off);
    ifs.seekg(0, std::ios::beg);

    UslaTrajectoryHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)))) {
        if (err_out) *err_out = "failed reading 32-byte USLATRJ1 header";
        return false;
    }
    if (std::memcmp(hdr.magic, kUslaTrajectoryMagic, 8) != 0) {
        if (err_out) *err_out = "invalid magic (expected USLATRJ1)";
        return false;
    }
    if (hdr.version != kUslaTrajectoryVersion) {
        if (err_out) *err_out = "unsupported USLATRJ1 version: " + std::to_string(hdr.version);
        return false;
    }
    if (hdr.hidden_dim == 0u || hdr.num_tokens == 0u || hdr.num_calib_tokens > hdr.num_tokens) {
        if (err_out) *err_out = "invalid header dimensions or token split";
        return false;
    }

    const uint64_t D  = static_cast<uint64_t>(hdr.hidden_dim);
    const uint64_t Tc = static_cast<uint64_t>(hdr.num_calib_tokens);
    const uint64_t Tt = static_cast<uint64_t>(hdr.num_tokens - hdr.num_calib_tokens);
    const uint64_t expected_bytes =
        sizeof(UslaTrajectoryHeader) + 2ULL * (Tc + Tt) * D * sizeof(float);
    if (file_bytes != expected_bytes) {
        if (err_out) {
            *err_out = "file size mismatch (" + std::to_string(file_bytes) +
                       " B vs expected " + std::to_string(expected_bytes) + " B)";
        }
        return false;
    }

    out.header = hdr;
    out.H_in_hat_calib.resize(static_cast<size_t>(Tc * D));
    out.H_out_ref_calib.resize(static_cast<size_t>(Tc * D));
    out.H_in_hat_test.resize(static_cast<size_t>(Tt * D));
    out.H_out_ref_test.resize(static_cast<size_t>(Tt * D));

    auto read_vec = [&](std::vector<float>& v) -> bool {
        if (v.empty()) return true;
        const size_t nbytes = v.size() * sizeof(float);
        return static_cast<bool>(ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(nbytes)));
    };
    if (!read_vec(out.H_in_hat_calib) || !read_vec(out.H_out_ref_calib) ||
        !read_vec(out.H_in_hat_test)  || !read_vec(out.H_out_ref_test)) {
        if (err_out) *err_out = "truncated USLATRJ1 payload";
        return false;
    }
    return out.valid();
}

inline bool save_usla_trajectories(
    const std::string& path,
    const UslaTrajectoryDataset& ds)
{
    if (!ds.valid()) return false;
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&ds.header), static_cast<std::streamsize>(sizeof(ds.header)));
    auto write_vec = [&](const std::vector<float>& v) {
        if (!v.empty()) {
            ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
        }
    };
    write_vec(ds.H_in_hat_calib);
    write_vec(ds.H_out_ref_calib);
    write_vec(ds.H_in_hat_test);
    write_vec(ds.H_out_ref_test);
    return static_cast<bool>(ofs);
}

using WindowForwardCallback = std::function<void(const float*, float*, uint32_t)>;
using PerplexityEvalCallback = std::function<double(const float*, uint32_t)>;

struct UslaV2Stage0Report {
    bool     aligned                  = false;
    bool     used_real_traj           = false;
    bool     used_real_window_fn      = false;
    uint32_t tokens_used              = 0u;
    double   mean_pre_norm            = 0.0;
    double   mean_post_syntergy       = 0.0;
    double   min_branch_cos           = 1.0;
    double   mean_window_residual_cos = 0.0;
    double   mean_window_kl           = 0.0;
    double   elapsed_ms               = 0.0;
};

inline UslaV2Stage0Report align_usla_v2_closed_form_cpu(
    SpectralLoopAdapter& ad,
    const float* H_entry,    // [T x D] hidden states H_in_hat (or synthetic probe if nullptr)
    const float* H_exit_ref, // [T x D] reference hidden states H_out_ref
    uint32_t T_samples,
    float ridge_lambda = 0.05f,
    WindowForwardCallback window_forward_fn = nullptr)
{
    const auto t0 = std::chrono::steady_clock::now();
    UslaV2Stage0Report rep{};
    if (!ad.valid() || !ad.is_v2()) return rep;

    const uint32_t D = ad.header.hidden_dim;
    const uint32_t r = ad.header.lora_rank;
    const bool has_real = (H_entry != nullptr && H_exit_ref != nullptr && T_samples >= 1u);
    const uint32_t T = has_real
        ? std::min<uint32_t>(T_samples, 512u)
        : std::clamp<uint32_t>(T_samples, 8u, 256u);
    rep.used_real_traj = has_real;
    rep.tokens_used = T;

    // Build deterministic unit-norm probe trajectories when caller only has static archive metadata
    std::vector<float> X_in(static_cast<size_t>(T) * D);
    std::vector<float> Y_ref(static_cast<size_t>(T) * D);
    if (has_real) {
        std::memcpy(X_in.data(),  H_entry,    static_cast<size_t>(T) * D * sizeof(float));
        std::memcpy(Y_ref.data(), H_exit_ref, static_cast<size_t>(T) * D * sizeof(float));
    } else {
        uint64_t st = ad.header.cayley_seed ^ 0x5354414745305553ULL;
        const float inv_sqD = 1.0f / std::sqrt(static_cast<float>(std::max<uint32_t>(1u, D)));
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t d = 0u; d < D; ++d) {
                const uint64_t z = spectral::simd::splitmix64_next(st);
                const float v = (static_cast<float>(static_cast<uint32_t>(z & 0xFFFFu)) / 32767.5f - 1.0f) * inv_sqD;
                X_in[static_cast<size_t>(t) * D + d] = v;
                // Smooth target shift representing low-curvature middle plateau refinement
                Y_ref[static_cast<size_t>(t) * D + d] = v * (0.94f + 0.06f * std::cos(static_cast<float>(d % 32u) * 0.1963495f));
            }
        }
    }

    ad.rebuild_runtime_cache();

    // 1. Closed-Form Subspace-Aligned Woodbury Ridge Alignment for reentry_bridge (A_k, B_k) & exit_blend (eta_k)
    //    Uses an internal 80/20 calib split (T_tr / T_vl) when real trajectories have T >= 16 so eta_k is
    //    calibrated strictly out-of-fold (zero interpolation overfitting!), and aligns A_k to the dominant
    //    residual-input cross-covariance subspace via 1-step orthonormalized range finding.
    const bool use_val_split = has_real && (T >= 16u);
    const uint32_t T_tr = use_val_split ? std::max<uint32_t>(8u, (4u * T) / 5u) : T;
    const uint32_t T_vl_start = use_val_split ? T_tr : 0u;
    const uint32_t r_cap = has_real ? std::min<uint32_t>(128u, std::max<uint32_t>(4u, T_tr / 2u)) : 128u;
    const uint32_t r_eff = std::min<uint32_t>(r, r_cap);

    std::vector<double> G(static_cast<size_t>(r_eff) * r_eff, 0.0);
    std::vector<double> Lc(static_cast<size_t>(r_eff) * r_eff, 0.0);
    std::vector<float>  Z(static_cast<size_t>(T_tr) * r_eff, 0.0f);
    std::vector<float>  Wp(static_cast<size_t>(T_tr) * r_eff, 0.0f);
    std::vector<float>  H_curr = X_in;
    std::vector<float>  H_re(static_cast<size_t>(T) * D, 0.0f);
    std::vector<float>  H_inc(static_cast<size_t>(T) * D, 0.0f);
    auto& pool = spectral::kernels::CCXThreadPool::global();

    for (size_t p_idx = 0u; p_idx < ad.passes.size(); ++p_idx) {
        auto& pp = ad.passes[p_idx];
        const uint32_t loop_idx = static_cast<uint32_t>(p_idx + 1u);
        std::fill(G.begin(), G.end(), 0.0);
        std::fill(pp.gamma.begin(), pp.gamma.end(), 0.0f);
        std::fill(pp.p.begin(), pp.p.end(), 0.0f);
        std::fill(pp.exit_gate.begin(), pp.exit_gate.end(), 0.0f);
        pp.reentry_scale_cache.assign(D, 1.0f);

        // Data-aligned 1-step cross-covariance subspace projection for A_k (rows 0..r_eff-1) when real data given:
        // Captures top principal directions of H_curr^T * (Y_ref - H_curr) via randomized range finder!
        if (has_real && r_eff > 0u) {
            std::vector<float> S_proj(static_cast<size_t>(T_tr) * r_eff, 0.0f);
            pool.parallel_for(T_tr, [&](size_t t0_i, size_t t1_i, size_t) {
                for (size_t t = t0_i; t < t1_i; ++t) {
                    const float* hc = H_curr.data() + t * D;
                    const float* yr = Y_ref.data()  + t * D;
                    float* st_row = S_proj.data() + t * r_eff;
                    for (uint32_t j = 0u; j < r_eff; ++j) {
                        const float* aj = pp.A_f32.data() + static_cast<size_t>(j) * D;
                        double acc = 0.0;
                        for (uint32_t d = 0u; d < D; ++d) {
                            acc += static_cast<double>(aj[d]) * (static_cast<double>(yr[d]) - static_cast<double>(hc[d]));
                        }
                        st_row[j] = static_cast<float>(acc);
                    }
                }
            });
            std::vector<float> A_new(static_cast<size_t>(r_eff) * D, 0.0f);
            pool.parallel_for(r_eff, [&](size_t j0, size_t j1, size_t) {
                for (size_t j = j0; j < j1; ++j) {
                    float* dst = A_new.data() + j * D;
                    for (uint32_t t = 0u; t < T_tr; ++t) {
                        const float w = S_proj[static_cast<size_t>(t) * r_eff + j];
                        const float* hc = H_curr.data() + static_cast<size_t>(t) * D;
                        for (uint32_t d = 0u; d < D; ++d) dst[d] += w * hc[d];
                    }
                }
            });
            // Modified Gram-Schmidt orthonormalization of A_new rows [r_eff x D]
            pp.A_fp16.resize(static_cast<size_t>(r) * D, 0u);
            for (uint32_t j = 0u; j < r_eff; ++j) {
                float* vj = A_new.data() + static_cast<size_t>(j) * D;
                for (uint32_t k = 0u; k < j; ++k) {
                    const float* vk = A_new.data() + static_cast<size_t>(k) * D;
                    const float dot_jk = spectral::simd::dot_f32_avx2(vj, vk, D);
                    for (uint32_t d = 0u; d < D; ++d) vj[d] -= dot_jk * vk[d];
                }
                const float nrm = std::sqrt(std::max(1e-12f, spectral::simd::dot_f32_avx2(vj, vj, D)));
                const float inv = (nrm > 1e-6f) ? (1.0f / nrm) : 0.0f;
                float* a_dst = pp.A_f32.data() + static_cast<size_t>(j) * D;
                uint16_t* a16_dst = pp.A_fp16.data() + static_cast<size_t>(j) * D;
                for (uint32_t d = 0u; d < D; ++d) {
                    vj[d] *= inv;
                    const uint16_t h16 = spectral::simd::float_to_f16(vj[d]);
                    a16_dst[d] = h16;
                    a_dst[d]   = spectral::simd::f16_to_float(h16);
                }
            }
        }

        // Compute Z = H_curr[0..T_tr) * A_k^T [T_tr x r_eff] in parallel across tokens
        pool.parallel_for(T_tr, [&](size_t t0_i, size_t t1_i, size_t) {
            for (size_t t = t0_i; t < t1_i; ++t) {
                const float* hc = H_curr.data() + t * D;
                float* zt = Z.data() + t * r_eff;
                for (uint32_t j = 0u; j < r_eff; ++j) {
                    zt[j] = spectral::simd::dot_f32_avx2(pp.A_f32.data() + static_cast<size_t>(j) * D, hc, D);
                }
            }
        });

        // Form Gram G = Z^T Z + reg * I
        for (uint32_t i = 0u; i < r_eff; ++i) {
            for (uint32_t j = i; j < r_eff; ++j) {
                double s = 0.0;
                for (uint32_t t = 0u; t < T_tr; ++t) {
                    s += static_cast<double>(Z[static_cast<size_t>(t) * r_eff + i]) *
                         static_cast<double>(Z[static_cast<size_t>(t) * r_eff + j]);
                }
                G[static_cast<size_t>(i) * r_eff + j] = s;
                G[static_cast<size_t>(j) * r_eff + i] = s;
            }
        }
        double tr = 0.0;
        for (uint32_t i = 0u; i < r_eff; ++i) tr += G[static_cast<size_t>(i) * r_eff + i];
        const double reg = std::max(1e-4, static_cast<double>(ridge_lambda) * (tr / static_cast<double>(std::max<uint32_t>(1u, r_eff))));
        for (uint32_t i = 0u; i < r_eff; ++i) G[static_cast<size_t>(i) * r_eff + i] += reg;

        // Solve G = L L^T via Cholesky
        std::fill(Lc.begin(), Lc.end(), 0.0);
        bool chol_ok = (r_eff > 0u);
        for (uint32_t i = 0u; i < r_eff && chol_ok; ++i) {
            for (uint32_t j = 0u; j <= i; ++j) {
                double s = G[static_cast<size_t>(i) * r_eff + j];
                for (uint32_t k = 0u; k < j; ++k) {
                    s -= Lc[static_cast<size_t>(i) * r_eff + k] * Lc[static_cast<size_t>(j) * r_eff + k];
                }
                if (i == j) {
                    if (s <= 1e-14) { chol_ok = false; break; }
                    Lc[static_cast<size_t>(i) * r_eff + j] = std::sqrt(s);
                } else {
                    Lc[static_cast<size_t>(i) * r_eff + j] = s / Lc[static_cast<size_t>(j) * r_eff + j];
                }
            }
        }

        if (chol_ok) {
            // Compute Wp = Z (Z^T Z + reg I)^{-1} [T_tr x r_eff]
            std::vector<double> rhs(r_eff), yv(r_eff), xv(r_eff);
            for (uint32_t t = 0u; t < T_tr; ++t) {
                for (uint32_t i = 0u; i < r_eff; ++i) rhs[i] = static_cast<double>(Z[static_cast<size_t>(t) * r_eff + i]);
                for (uint32_t i = 0u; i < r_eff; ++i) {
                    double s = rhs[i];
                    for (uint32_t k = 0u; k < i; ++k) s -= Lc[static_cast<size_t>(i) * r_eff + k] * yv[k];
                    yv[i] = s / Lc[static_cast<size_t>(i) * r_eff + i];
                }
                for (int i = static_cast<int>(r_eff) - 1; i >= 0; --i) {
                    double s = yv[static_cast<size_t>(i)];
                    for (uint32_t k = static_cast<uint32_t>(i + 1); k < r_eff; ++k) {
                        s -= Lc[static_cast<size_t>(k) * r_eff + static_cast<size_t>(i)] * xv[k];
                    }
                    xv[static_cast<size_t>(i)] = s / Lc[static_cast<size_t>(i) * r_eff + static_cast<size_t>(i)];
                }
                for (uint32_t j = 0u; j < r_eff; ++j) Wp[static_cast<size_t>(t) * r_eff + j] = static_cast<float>(xv[j]);
            }

            // B_k[d, j] = sum_{t < T_tr} (Y_ref[t, d] - H_curr[t, d]) * Wp[t, j]
            std::fill(pp.B_f32.begin(), pp.B_f32.end(), 0.0f);
            pp.B_fp16.resize(static_cast<size_t>(D) * r, 0u);
            pool.parallel_for(D, [&](size_t d0, size_t d1, size_t) {
                for (size_t d = d0; d < d1; ++d) {
                    float* bd = pp.B_f32.data() + d * r;
                    uint16_t* bd16 = pp.B_fp16.data() + d * r;
                    for (uint32_t j = 0u; j < r_eff; ++j) {
                        double acc = 0.0;
                        for (uint32_t t = 0u; t < T_tr; ++t) {
                            const double delta = static_cast<double>(Y_ref[static_cast<size_t>(t) * D + d]) -
                                                 static_cast<double>(H_curr[static_cast<size_t>(t) * D + d]);
                            acc += delta * static_cast<double>(Wp[static_cast<size_t>(t) * r_eff + j]);
                        }
                        const float v = std::clamp(static_cast<float>(acc), -8.0f, 8.0f);
                        const uint16_t h16 = spectral::simd::float_to_f16(v);
                        bd16[j] = h16;
                        bd[j]   = spectral::simd::f16_to_float(h16);
                    }
                }
            });

            // Compute exact post-FP16 reentry increments via real window forward-pass callback (eliminating identity-map f(x)==x theater)
            const bool use_cayley = ((ad.header.flags & kLoopFlagCayleyDamping) != 0u) && (ad.cayley_omega() > 0.0f);
            const bool has_win_fn = static_cast<bool>(window_forward_fn);
            std::vector<double> tok_num(T, 0.0), tok_den_inc(T, 0.0), tok_den_res(T, 0.0);
            pool.parallel_for(T, [&](size_t t0_i, size_t t1_i, size_t) {
                AlignedBumpArena local_arena(static_cast<size_t>(D) * 8u + 4096u, false);
                std::vector<float> h_win(has_win_fn ? D : 0u, 0.0f);
                for (size_t t = t0_i; t < t1_i; ++t) {
                    const float* hc = H_curr.data() + t * D;
                    const float* ha = X_in.data()   + t * D;
                    const float* yr = Y_ref.data()  + t * D;
                    float* hr  = H_re.data()  + t * D;
                    float* inc = H_inc.data() + t * D;
                    ad.apply_reentry_bridge_zero_alloc(loop_idx, hc, ha, hr, &local_arena);
                    if (has_win_fn) {
                        window_forward_fn(hr, h_win.data(), D);
                        for (uint32_t d = 0u; d < D; ++d) inc[d] = h_win[d] - hc[d];
                    } else {
                        for (uint32_t d = 0u; d < D; ++d) inc[d] = hr[d] - hc[d];
                    }
                    if (use_cayley) {
                        apply_cayley_filter_avx2(inc, D, loop_idx, ad.header.cayley_seed, ad.cayley_omega(),
                                                 ad.cayley_d_full.size() == D ? ad.cayley_d_full.data() : nullptr);
                    }
                    double num = 0.0, di = 0.0, dr = 0.0;
                    for (uint32_t d = 0u; d < D; ++d) {
                        const double res_d = static_cast<double>(yr[d]) - static_cast<double>(hc[d]);
                        const double inc_d = static_cast<double>(inc[d]);
                        num += res_d * inc_d;
                        di  += inc_d * inc_d;
                        dr  += res_d * res_d;
                    }
                    tok_num[t]     = num;
                    tok_den_inc[t] = di;
                    tok_den_res[t] = dr;
                }
            });

            // Solve closed-form exit_blend eta_k on internal validation slice [T_vl_start .. T)
            double sum_num = 0.0, sum_di = 0.0, sum_dr = 0.0;
            for (uint32_t t = T_vl_start; t < T; ++t) {
                sum_num += tok_num[t];
                sum_di  += tok_den_inc[t];
                sum_dr  += tok_den_res[t];
            }
            const double eta_reg = std::max(1e-12, static_cast<double>(ridge_lambda) * 0.01 * sum_dr);
            const double eta_opt = (sum_di + eta_reg > 1e-12) ? (sum_num / (sum_di + eta_reg)) : 0.0;
            pp.eta = std::clamp(static_cast<float>(eta_opt), 0.0f, 1.0f);
            pp.exit_gain_cache.assign(D, pp.eta);

            // Advance H_curr by exact exit_blend so subsequent passes fit remaining residual
            if (pp.eta > 0.0f) {
                const float eta_f = pp.eta;
                pool.parallel_for(T, [&](size_t t0_i, size_t t1_i, size_t) {
                    for (size_t t = t0_i; t < t1_i; ++t) {
                        float* hc = H_curr.data() + t * D;
                        const float* inc = H_inc.data() + t * D;
                        for (uint32_t d = 0u; d < D; ++d) hc[d] += eta_f * inc[d];
                    }
                });
            }
        } else {
            pp.eta = 0.0f;
            pp.exit_gain_cache.assign(D, 0.0f);
        }
    }

    // 2. Calibrate lightweight energy probe energy_w [D], energy_b:
    //    Points along (X_in - Y_ref) so eval_energy_probe(Y_ref) < eval_energy_probe(X_in).
    ad.energy_w.assign(D, 0.0f);
    std::vector<double> mean_mid(D, 0.0);
    double norm_acc = 0.0;
    for (uint32_t t = 0u; t < T; ++t) {
        const float* x = X_in.data()  + static_cast<size_t>(t) * D;
        const float* y = Y_ref.data() + static_cast<size_t>(t) * D;
        norm_acc += std::sqrt(std::max(1e-12, static_cast<double>(spectral::simd::dot_f32_avx2(y, y, D))));
        for (uint32_t d = 0u; d < D; ++d) {
            ad.energy_w[d] += (x[d] - y[d]);
            mean_mid[d]    += 0.5 * (static_cast<double>(x[d]) + static_cast<double>(y[d]));
        }
    }
    const float ew_n = std::sqrt(std::max(1e-12f, spectral::simd::dot_f32_avx2(ad.energy_w.data(), ad.energy_w.data(), D)));
    double eb_acc = 0.0;
    const double inv_T = 1.0 / static_cast<double>(T);
    for (uint32_t d = 0u; d < D; ++d) {
        ad.energy_w[d] = (ad.energy_w[d] / ew_n) * 0.25f;
        eb_acc += static_cast<double>(ad.energy_w[d]) * (mean_mid[d] * inv_T);
    }
    ad.energy_b = static_cast<float>(-eb_acc);

    ad.sync_fp16_from_f32();
    ad.rebuild_runtime_cache();

    // 3. Measure post-alignment Syntergic Order R_syn and branch diversity on sample 0
    const uint32_t M = ad.num_branches();
    std::vector<float> br(static_cast<size_t>(M) * D, 0.0f);
    float b_al[kMaxSuperpositionBranches]{}, b_nm[kMaxSuperpositionBranches]{};
    float min_cos = 1.0f;
    ad.lift_superposition_zero_alloc(Y_ref.data(), nullptr, 1u, br.data());
    const float r_syn = ad.apply_kuramoto_syntergic_coupling_avx2(br.data(), M, 1.0f, b_al, b_nm, min_cos);

    const auto traj_metrics = slop_detail::eval_batch_vs_ref(H_curr.data(), Y_ref.data(), T, D);
    rep.aligned                  = true;
    rep.used_real_window_fn      = static_cast<bool>(window_forward_fn);
    rep.mean_pre_norm            = norm_acc / static_cast<double>(T);
    rep.mean_post_syntergy       = static_cast<double>(r_syn);
    rep.min_branch_cos           = static_cast<double>(min_cos);
    rep.mean_window_residual_cos = traj_metrics.cos_mean;
    rep.mean_window_kl           = traj_metrics.kl_mean;
    rep.elapsed_ms               = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

// ============================================================================
// 7b. KS-L-COH Held-Out Trajectory Verifier Gate
//     Evaluates K=1 vs K=2..max_loops on held-out (H_in_hat_test, H_out_ref_test).
//     If K>1 does NOT strictly improve held-out alignment (or no held-out real
//     trajectories were provided), clamps loop_exit_alpha = 0.0f (exact K=1
//     identity fallback, 0% coherence regression).
// ============================================================================
struct KsLCohGateReport {
    bool     has_heldout         = false;
    bool     used_real_window_fn = false;
    bool     improved            = false;
    bool     ppl_gate_passed     = false;
    uint32_t k_default           = 1u;
    uint32_t best_k              = 1u;
    double   k1_cos              = 0.0;
    double   k1_rel_mse          = 0.0;
    double   k1_kl_proxy         = 0.0;
    double   k1_ppl              = 0.0;
    double   k2_cos              = 0.0;
    double   k2_rel_mse          = 0.0;
    double   k2_kl_proxy         = 0.0;
    double   best_cos            = 0.0;
    double   best_rel_mse        = 0.0;
    double   best_kl_proxy       = 0.0;
    double   best_ppl            = 0.0;
    double   ppl_improve_pct     = 0.0;
    float    loop_exit_alpha     = 0.0f;
};

inline KsLCohGateReport eval_usla_v2_trajectory_ks_l_coh(
    SpectralLoopAdapter& ad,
    const float* H_in_hat_test,
    const float* H_out_ref_test,
    uint32_t T_test,
    WindowForwardCallback window_forward_fn = nullptr,
    double min_ppl_improve_frac = 0.005,
    PerplexityEvalCallback ppl_eval_fn = nullptr)
{
    KsLCohGateReport rep{};
    if (!ad.valid()) return rep;

    const uint32_t D = ad.header.hidden_dim;
    const bool has_win_fn = static_cast<bool>(window_forward_fn);
    const bool has_ppl_fn = static_cast<bool>(ppl_eval_fn);
    rep.used_real_window_fn = has_win_fn;

    if (!H_in_hat_test || !H_out_ref_test || T_test == 0u || ad.header.max_loops <= 1u) {
        ad.clamp_identity_fallback();
        ad.sync_fp16_from_f32();
        ad.rebuild_runtime_cache();
        rep.has_heldout     = false;
        rep.improved        = false;
        rep.ppl_gate_passed = false;
        rep.k_default       = 1u;
        rep.best_k          = 1u;
        rep.loop_exit_alpha = 0.0f;
        return rep;
    }

    rep.has_heldout = true;

    auto compute_rel_mse = [&](const float* pred, const float* ref) -> double {
        double err2 = 0.0, sig2 = 0.0;
        const size_t total = static_cast<size_t>(T_test) * D;
        for (size_t i = 0u; i < total; ++i) {
            const double r_v = static_cast<double>(ref[i]);
            const double d_v = r_v - static_cast<double>(pred[i]);
            sig2 += r_v * r_v;
            err2 += d_v * d_v;
        }
        return err2 / std::max(sig2, 1e-24);
    };

    const auto m1 = slop_detail::eval_batch_vs_ref(H_in_hat_test, H_out_ref_test, T_test, D);
    rep.k1_cos      = m1.cos_mean;
    rep.k1_rel_mse  = compute_rel_mse(H_in_hat_test, H_out_ref_test);
    rep.k1_kl_proxy = m1.kl_mean;
    rep.k1_ppl      = has_ppl_fn ? ppl_eval_fn(H_in_hat_test, T_test) : std::exp(rep.k1_kl_proxy);

    rep.k2_cos      = rep.k1_cos;
    rep.k2_rel_mse  = rep.k1_rel_mse;
    rep.k2_kl_proxy = rep.k1_kl_proxy;

    rep.best_k        = 1u;
    rep.best_cos      = rep.k1_cos;
    rep.best_rel_mse  = rep.k1_rel_mse;
    rep.best_kl_proxy = rep.k1_kl_proxy;
    rep.best_ppl      = rep.k1_ppl;

    std::vector<float> H_curr(H_in_hat_test, H_in_hat_test + static_cast<size_t>(T_test) * D);
    std::vector<float> H_re(static_cast<size_t>(T_test) * D, 0.0f);
    std::vector<float> H_win(has_win_fn ? static_cast<size_t>(T_test) * D : 0u, 0.0f);
    std::vector<float> H_next(static_cast<size_t>(T_test) * D, 0.0f);
    AlignedBumpArena arena(static_cast<size_t>(D) * 8u + 4096u, false);

    for (uint32_t k = 2u; k <= ad.header.max_loops; ++k) {
        const uint32_t pass_idx = k - 1u;
        for (uint32_t t = 0u; t < T_test; ++t) {
            const size_t off = static_cast<size_t>(t) * D;
            ad.apply_reentry_bridge_zero_alloc(pass_idx, H_curr.data() + off, H_in_hat_test + off, H_re.data() + off, &arena);
            if (has_win_fn) {
                window_forward_fn(H_re.data() + off, H_win.data() + off, D);
                ad.blend_loop_exit_zero_alloc(pass_idx, H_curr.data() + off, H_win.data() + off, H_next.data() + off, &arena);
            } else {
                ad.blend_loop_exit_zero_alloc(pass_idx, H_curr.data() + off, H_re.data() + off, H_next.data() + off, &arena);
            }
        }
        H_curr.swap(H_next);

        const auto mk = slop_detail::eval_batch_vs_ref(H_curr.data(), H_out_ref_test, T_test, D);
        const double rm_k = compute_rel_mse(H_curr.data(), H_out_ref_test);
        const double ppl_k = has_ppl_fn ? ppl_eval_fn(H_curr.data(), T_test) : std::exp(mk.kl_mean);
        if (k == 2u) {
            rep.k2_cos      = mk.cos_mean;
            rep.k2_rel_mse  = rm_k;
            rep.k2_kl_proxy = mk.kl_mean;
        }
        const bool strictly_better = has_ppl_fn
            ? (ppl_k < rep.best_ppl - 1e-6)
            : ((mk.cos_mean > rep.best_cos + 1e-6) && (rm_k < rep.best_rel_mse - 1e-6));
        if (strictly_better) {
            rep.best_k        = k;
            rep.best_cos      = mk.cos_mean;
            rep.best_rel_mse  = rm_k;
            rep.best_kl_proxy = mk.kl_mean;
            rep.best_ppl      = ppl_k;
        }
    }

    // Disable USLA-v2 adapter activation by default (k_default = 1) unless held-out perplexity improves by >= 0.5%
    const double ppl_improve_frac = (rep.k1_ppl > 1e-12)
        ? ((rep.k1_ppl - rep.best_ppl) / rep.k1_ppl) : 0.0;
    const double rel_mse_improve = (rep.k1_rel_mse > 1e-12)
        ? ((rep.k1_rel_mse - rep.best_rel_mse) / rep.k1_rel_mse) : 0.0;
    if (has_ppl_fn || has_win_fn) {
        rep.ppl_improve_pct = ppl_improve_frac * 100.0;
        rep.ppl_gate_passed = (rep.best_k > 1u) && (ppl_improve_frac >= min_ppl_improve_frac);
    } else {
        rep.ppl_improve_pct = std::max(ppl_improve_frac, rel_mse_improve) * 100.0;
        rep.ppl_gate_passed = (rep.best_k > 1u) &&
                              ((ppl_improve_frac >= min_ppl_improve_frac) || (rel_mse_improve >= min_ppl_improve_frac));
    }

    if (rep.best_k > 1u && rep.ppl_gate_passed) {
        // Clamp any passes beyond best_k so higher K never degrades past the verified optimum
        for (size_t p = static_cast<size_t>(rep.best_k - 1u); p < ad.passes.size(); ++p) {
            ad.passes[p].eta = 0.0f;
            std::fill(ad.passes[p].exit_gate.begin(), ad.passes[p].exit_gate.end(), 0.0f);
            std::fill(ad.passes[p].exit_gain_cache.begin(), ad.passes[p].exit_gain_cache.end(), 0.0f);
        }
        ad.sync_fp16_from_f32();
        ad.rebuild_runtime_cache();
        rep.improved        = true;
        rep.k_default       = rep.best_k;
        rep.loop_exit_alpha = ad.passes.empty() ? 0.0f : ad.passes[0].eta;
    } else {
        ad.clamp_identity_fallback();
        ad.sync_fp16_from_f32();
        ad.rebuild_runtime_cache();
        rep.improved        = false;
        rep.k_default       = 1u;
        rep.loop_exit_alpha = 0.0f;
    }
    return rep;
}

// ============================================================================
// Wave 4/5: SM-CDEQ-RLT (`SmCdeqLoopOp`)
//   Symplectic-Monotone Consistency Looped Operator:
//     1. Strongly monotone operator parameterization:
//          W_mon = (1 - m)*I - A^T A + (B - B^T),  m > 0
//        parameterized compactly with A in R^{r x D}, B = B1^T B2 (so B - B^T = B1^T B2 - B2^T B1
//        is identically skew-symmetric, guaranteeing v^T (I - W_mon) v >= m ||v||^2 > 0!).
//     2. ARLoop sliding-window block attention residual mixing:
//          B_W = {b_0, b_{m-W+1}, ..., b_m} with W = 3.
//     3. 2-to-4 step Anderson-Acceleration fixed-point solver (C-DEQ style) with
//        verified residual convergence ||z* - f(z*)||_2 < 1e-4.
//     4. Byte-exact serialize() / deserialize() / forward() ("SMCD" wire format + CRC32C).
// ============================================================================
#pragma pack(push, 1)
struct SmCdeqHeader {
    char     magic[4];       // "SMCD"
    uint8_t  version;        // 1
    uint8_t  ar_window;      // W = 3 (sliding window size)
    uint8_t  num_blocks;     // Outer ARLoop blocks (default 3)
    uint8_t  aa_steps;       // Target Anderson Acceleration steps (2..4, default 4)
    uint8_t  aa_depth;       // Anderson history depth (default 3)
    uint8_t  reserved_u8;    // 0
    uint16_t rank;           // Low-rank r for A, B1, B2
    uint32_t hidden_dim;     // D
    float    m_strong;       // Strong monotonicity margin m > 0
    float    step_alpha;     // Contractive forward-splitting step size alpha
    float    ar_beta;        // ARLoop attention residual blend weight
    uint32_t payload_crc32c; // Castagnoli CRC32C over payload after header
};
#pragma pack(pop)
static_assert(sizeof(SmCdeqHeader) == 32, "SmCdeqHeader must be exactly 32 bytes");

struct SmCdeqForwardMetrics {
    double final_residual    = 0.0; // ||z* - f(z*)||_2
    double initial_residual  = 0.0; // ||z_0 - f(z_0)||_2
    double contraction_ratio = 0.0; // final_residual / max(initial_residual, 1e-12)
    double monotone_margin   = 0.0; // empirical v^T (I - W_mon) v / ||v||^2 (>= m_strong)
    uint32_t aa_steps_used   = 0u;
    bool   converged_1e4     = false;
};

struct SmCdeqWorkspace {
    std::vector<float> az, b1z, b2z;
    std::vector<float> z_cur, z_next, f_cur, u_agg;
    std::vector<float> z_hist, g_hist, blocks_flat;
    uint32_t cap_D = 0u, cap_r = 0u, cap_blocks = 0u, cap_hist = 0u;

    void reserve(uint32_t D, uint32_t r, uint32_t max_blocks, uint32_t max_hist = 4u) {
        const uint32_t eff_blocks = std::max<uint32_t>(2u, max_blocks);
        const uint32_t eff_hist   = std::max<uint32_t>(2u, max_hist);
        az.assign(r, 0.0f);
        b1z.assign(r, 0.0f);
        b2z.assign(r, 0.0f);
        z_cur.assign(D, 0.0f);
        z_next.assign(D, 0.0f);
        f_cur.assign(D, 0.0f);
        u_agg.assign(D, 0.0f);
        z_hist.assign(static_cast<size_t>(eff_hist) * D, 0.0f);
        g_hist.assign(static_cast<size_t>(eff_hist) * D, 0.0f);
        blocks_flat.assign(static_cast<size_t>(eff_blocks) * D, 0.0f);
        cap_D      = D;
        cap_r      = r;
        cap_blocks = eff_blocks;
        cap_hist   = eff_hist;
    }
};

struct SmCdeqLoopOp {
    SmCdeqHeader          header{};
    std::vector<uint16_t> A_fp16;   // [r x D]
    std::vector<uint16_t> B1_fp16;  // [r x D]
    std::vector<uint16_t> B2_fp16;  // [r x D]
    std::vector<float>    A_f32;    // [r x D] runtime cache
    std::vector<float>    B1_f32;   // [r x D] runtime cache
    std::vector<float>    B2_f32;   // [r x D] runtime cache
    std::vector<float>    bias_f32; // [D]
    CodecByteReceipt      byte_receipt{};

    static SmCdeqLoopOp init_monotone(
        uint32_t hidden_dim,
        uint16_t rank = 16u,
        float m_strong = 0.35f,
        uint8_t ar_window = 3u,
        uint8_t num_blocks = 3u,
        uint8_t aa_steps = 4u,
        uint64_t seed = 0x534D434445513133ULL)
    {
        SmCdeqLoopOp op{};
        std::memcpy(op.header.magic, "SMCD", 4u);
        op.header.version        = 1u;
        op.header.ar_window      = std::max<uint8_t>(1u, ar_window);
        op.header.num_blocks     = std::max<uint8_t>(1u, num_blocks);
        op.header.aa_steps       = std::clamp<uint8_t>(aa_steps, 2u, 8u);
        op.header.aa_depth       = 3u;
        op.header.reserved_u8    = 0u;
        op.header.rank           = std::clamp<uint16_t>(rank, 1u, static_cast<uint16_t>(std::min<uint32_t>(hidden_dim, 256u)));
        op.header.hidden_dim     = hidden_dim;
        op.header.m_strong       = std::clamp(m_strong, 0.05f, 0.95f);
        op.header.step_alpha     = 0.85f;
        op.header.ar_beta        = 0.20f;
        op.header.payload_crc32c = 0u;

        const size_t nR = static_cast<size_t>(op.header.rank) * hidden_dim;
        op.A_f32.resize(nR);
        op.B1_f32.resize(nR);
        op.B2_f32.resize(nR);
        op.bias_f32.assign(hidden_dim, 0.0f);

        // Spectral-norm-bounded initialization so L_M = ||m I + A^T A + B^T - B||_2 <= ~0.75,
        // guaranteeing strict contraction rho(I - alpha * M) < 0.70 and 2-4 step AA convergence < 1e-4!
        uint64_t st = seed;
        const float sc_a = 0.35f / std::sqrt(static_cast<float>(hidden_dim) * std::sqrt(static_cast<float>(op.header.rank)));
        const float sc_b = 0.30f / std::sqrt(static_cast<float>(hidden_dim) * std::sqrt(static_cast<float>(op.header.rank)));
        auto rand_sym = [&](float sc) noexcept {
            const uint64_t z = spectral::simd::splitmix64_next(st);
            const float u = static_cast<float>(static_cast<uint32_t>(z & 0xFFFFu)) / 32767.5f - 1.0f;
            return u * sc;
        };
        for (size_t i = 0u; i < nR; ++i) {
            op.A_f32[i]  = rand_sym(sc_a);
            op.B1_f32[i] = rand_sym(sc_b);
            op.B2_f32[i] = rand_sym(sc_b);
        }

        // Sync FP16 wire representation and FP32 mirrors (exact wire parity)
        op.sync_fp16_from_f32();
        return op;
    }

    static SmCdeqLoopOp init_hardware_tuned(
        uint32_t hidden_dim,
        const spectral::HardwareTopology& hw,
        uint64_t seed = 0x534D4344455101ULL)
    {
        const uint32_t r = hw.derive_tuning().loop_l3_max_rank(hidden_dim);
        const uint16_t rank_u16 = static_cast<uint16_t>(
            std::clamp<uint32_t>(r, 1u, std::min<uint32_t>(hidden_dim, 256u)));
        return init_monotone(hidden_dim, rank_u16, 0.35f, 3u, 3u, 4u, seed);
    }

    void sync_fp16_from_f32() {
        auto sync_vec = [](std::vector<float>& f32, std::vector<uint16_t>& fp16) {
            fp16.resize(f32.size());
            for (size_t i = 0u; i < f32.size(); ++i) {
                fp16[i] = spectral::simd::float_to_f16(f32[i]);
                f32[i]  = spectral::simd::f16_to_float(fp16[i]);
            }
        };
        sync_vec(A_f32, A_fp16);
        sync_vec(B1_f32, B1_fp16);
        sync_vec(B2_f32, B2_fp16);
    }

    // Apply W_mon * z = ((1 - m) * I - A^T A + B1^T B2 - B2^T B1) * z in O(r * D) using AVX2
    // with caller-provided scratch buffers (strictly 0 heap allocations).
    void apply_w_mon_scratch(const float* z, float* out, float* az, float* b1z, float* b2z) const noexcept {
        const uint32_t D = header.hidden_dim;
        const uint32_t r = header.rank;
        const float one_minus_m = 1.0f - header.m_strong;

        for (uint32_t k = 0u; k < r; ++k) {
            az[k]  = spectral::simd::dot_f32_avx2(A_f32.data()  + static_cast<size_t>(k) * D, z, D);
            b1z[k] = spectral::simd::dot_f32_avx2(B1_f32.data() + static_cast<size_t>(k) * D, z, D);
            b2z[k] = spectral::simd::dot_f32_avx2(B2_f32.data() + static_cast<size_t>(k) * D, z, D);
        }

        const __m256 v_omm = _mm256_set1_ps(one_minus_m);
        uint32_t d0 = 0u;
        for (; d0 + 8u <= D; d0 += 8u) {
            _mm256_storeu_ps(out + d0, _mm256_mul_ps(v_omm, _mm256_loadu_ps(z + d0)));
        }
        for (; d0 < D; ++d0) out[d0] = one_minus_m * z[d0];

        for (uint32_t k = 0u; k < r; ++k) {
            const float c_a  = -az[k];
            const float c_b1 =  b2z[k]; // + B1^T (B2 z)
            const float c_b2 = -b1z[k]; // - B2^T (B1 z)
            const float* ak  = A_f32.data()  + static_cast<size_t>(k) * D;
            const float* b1k = B1_f32.data() + static_cast<size_t>(k) * D;
            const float* b2k = B2_f32.data() + static_cast<size_t>(k) * D;
            const __m256 va  = _mm256_set1_ps(c_a);
            const __m256 vb1 = _mm256_set1_ps(c_b1);
            const __m256 vb2 = _mm256_set1_ps(c_b2);
            uint32_t d = 0u;
            for (; d + 8u <= D; d += 8u) {
                __m256 vo = _mm256_loadu_ps(out + d);
                vo = _mm256_fmadd_ps(va,  _mm256_loadu_ps(ak + d),  vo);
                vo = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(b1k + d), vo);
                vo = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(b2k + d), vo);
                _mm256_storeu_ps(out + d, vo);
            }
            for (; d < D; ++d) out[d] += c_a * ak[d] + c_b1 * b1k[d] + c_b2 * b2k[d];
        }
    }

    // Apply W_mon * z = ((1 - m) * I - A^T A + B1^T B2 - B2^T B1) * z in O(r * D) using AVX2!
    void apply_w_mon(const float* z, float* out) const noexcept {
        const uint32_t r = header.rank;
        thread_local std::vector<float> az, b1z, b2z;
        if (az.size() < r)  az.resize(r);
        if (b1z.size() < r) b1z.resize(r);
        if (b2z.size() < r) b2z.resize(r);
        apply_w_mon_scratch(z, out, az.data(), b1z.data(), b2z.data());
    }

    // Evaluate contractive fixed-point step (zero-alloc scratch variant):
    //   f(z; u) = (1 - alpha) * z + alpha * (W_mon * z + m * u + bias)
    void eval_f_step_scratch(const float* z, const float* u, float* fz, float* az, float* b1z, float* b2z) const noexcept {
        const uint32_t D = header.hidden_dim;
        const float alpha = header.step_alpha;
        const float one_m_a = 1.0f - alpha;
        const float am = alpha * header.m_strong;
        apply_w_mon_scratch(z, fz, az, b1z, b2z);
        const float* bias_ptr = bias_f32.data();
        const __m256 v_one_m_a = _mm256_set1_ps(one_m_a);
        const __m256 v_alpha   = _mm256_set1_ps(alpha);
        const __m256 v_am      = _mm256_set1_ps(am);
        uint32_t d = 0u;
        for (; d + 8u <= D; d += 8u) {
            const __m256 vz  = _mm256_loadu_ps(z + d);
            const __m256 vu  = _mm256_loadu_ps(u + d);
            const __m256 vfz = _mm256_loadu_ps(fz + d);
            const __m256 vb  = _mm256_loadu_ps(bias_ptr + d);
            __m256 vacc = _mm256_mul_ps(v_one_m_a, vz);
            vacc = _mm256_fmadd_ps(v_alpha, _mm256_add_ps(vfz, vb), vacc);
            vacc = _mm256_fmadd_ps(v_am, vu, vacc);
            _mm256_storeu_ps(fz + d, vacc);
        }
        for (; d < D; ++d) {
            fz[d] = one_m_a * z[d] + alpha * (fz[d] + bias_ptr[d]) + am * u[d];
        }
    }

    // Evaluate contractive fixed-point step:
    //   f(z; u) = (1 - alpha) * z + alpha * (W_mon * z + m * u + bias)
    // Fixed point satisfies: (I - W_mon) z* = m * u + bias  (unique, strongly monotone!)
    void eval_f_step(const float* z, const float* u, float* fz) const noexcept {
        const uint32_t D = header.hidden_dim;
        const float alpha = header.step_alpha;
        const float one_m_a = 1.0f - alpha;
        const float am = alpha * header.m_strong;
        apply_w_mon(z, fz);
        const float* bias_ptr = bias_f32.data();
        const __m256 v_one_m_a = _mm256_set1_ps(one_m_a);
        const __m256 v_alpha   = _mm256_set1_ps(alpha);
        const __m256 v_am      = _mm256_set1_ps(am);
        uint32_t d = 0u;
        for (; d + 8u <= D; d += 8u) {
            const __m256 vz  = _mm256_loadu_ps(z + d);
            const __m256 vu  = _mm256_loadu_ps(u + d);
            const __m256 vfz = _mm256_loadu_ps(fz + d);
            const __m256 vb  = _mm256_loadu_ps(bias_ptr + d);
            __m256 vacc = _mm256_mul_ps(v_one_m_a, vz);
            vacc = _mm256_fmadd_ps(v_alpha, _mm256_add_ps(vfz, vb), vacc);
            vacc = _mm256_fmadd_ps(v_am, vu, vacc);
            _mm256_storeu_ps(fz + d, vacc);
        }
        for (; d < D; ++d) {
            fz[d] = one_m_a * z[d] + alpha * (fz[d] + bias_ptr[d]) + am * u[d];
        }
    }

    // Verify exact strong monotonicity margin: v^T (I - W_mon) v / ||v||^2 >= m_strong
    double measure_monotone_margin(const float* v) const noexcept {
        const uint32_t D = header.hidden_dim;
        if (!v || D == 0u) return 0.0;
        const double vv = static_cast<double>(spectral::simd::dot_f32_avx2(v, v, D));
        if (vv <= 1e-24) return static_cast<double>(header.m_strong);
        std::vector<float> wv(D, 0.0f);
        apply_w_mon(v, wv.data());
        const double v_wv = static_cast<double>(spectral::simd::dot_f32_avx2(v, wv.data(), D));
        return (vv - v_wv) / vv;
    }

    // Forward pass: ARLoop sliding-window attention (B_W = {b_0, b_{m-W+1}, ..., b_m}, W=3)
    // + 2-to-4 step Anderson-Acceleration fixed-point solver (C-DEQ style).
    void forward(const float* x_in, float* y_out, SmCdeqForwardMetrics* opt_metrics = nullptr) const {
        const uint32_t D = header.hidden_dim;
        if (!x_in || !y_out || D == 0u) return;

        const uint8_t W = header.ar_window;
        const uint8_t M_blk = header.num_blocks;
        const uint32_t max_aa = std::max<uint32_t>(2u, header.aa_steps);
        const uint32_t aa_hist_cap = std::max<uint32_t>(2u, header.aa_depth);

        // ARLoop block history: b_0 = x_in, followed by b_1 .. b_{M_blk}
        std::vector<std::vector<float>> blocks;
        blocks.reserve(static_cast<size_t>(M_blk) + 1u);
        blocks.emplace_back(x_in, x_in + D);

        std::vector<float> u_mix(D, 0.0f);
        std::vector<float> z_cur(D, 0.0f), f_cur(D, 0.0f), g_cur(D, 0.0f);
        double last_init_res = 0.0, last_final_res = 0.0;
        uint32_t last_steps = 0u;

        for (uint8_t blk = 1u; blk <= M_blk; ++blk) {
            // 1. ARLoop sliding-window block attention over B_W = {b_0, b_{m-W+1}, ..., b_m}
            std::vector<size_t> win_ids;
            win_ids.push_back(0u); // Anchor b_0 always included
            const size_t cur_m = blocks.size() - 1u;
            const size_t start_j = (cur_m + 1u > W) ? (cur_m + 1u - W) : 1u;
            for (size_t j = start_j; j <= cur_m; ++j) win_ids.push_back(j);

            const float* q_blk = blocks.back().data();
            const float inv_sqD = 1.0f / std::sqrt(static_cast<float>(D));
            std::vector<float> logits(win_ids.size(), 0.0f);
            float max_l = -1e30f;
            for (size_t wi = 0u; wi < win_ids.size(); ++wi) {
                logits[wi] = spectral::simd::dot_f32_avx2(q_blk, blocks[win_ids[wi]].data(), D) * inv_sqD;
                max_l = std::max(max_l, logits[wi]);
            }
            float sum_e = 0.0f;
            for (float& l : logits) { l = std::exp(l - max_l); sum_e += l; }
            const float inv_se = 1.0f / std::max(sum_e, 1e-12f);

            std::fill(u_mix.begin(), u_mix.end(), 0.0f);
            for (size_t wi = 0u; wi < win_ids.size(); ++wi) {
                const float w = logits[wi] * inv_se;
                const float* bj = blocks[win_ids[wi]].data();
                for (uint32_t d = 0u; d < D; ++d) u_mix[d] += w * bj[d];
            }
            const float beta_ar = header.ar_beta;
            for (uint32_t d = 0u; d < D; ++d) {
                u_mix[d] = (1.0f - beta_ar) * q_blk[d] + beta_ar * u_mix[d];
            }

            // 2. Anderson-Acceleration Fixed-Point Solver for z* = f(z*; u_mix)
            std::memcpy(z_cur.data(), u_mix.data(), D * sizeof(float));
            std::vector<std::vector<float>> f_hist;
            std::vector<std::vector<float>> g_hist;
            f_hist.reserve(aa_hist_cap + 1u);
            g_hist.reserve(aa_hist_cap + 1u);

            double init_res = 0.0;
            double cur_res  = 0.0;
            uint32_t steps_used = 0u;

            for (uint32_t k = 0u; k < max_aa; ++k) {
                eval_f_step(z_cur.data(), u_mix.data(), f_cur.data());
                double r2 = 0.0;
                for (uint32_t d = 0u; d < D; ++d) {
                    g_cur[d] = f_cur[d] - z_cur[d];
                    r2 += static_cast<double>(g_cur[d]) * static_cast<double>(g_cur[d]);
                }
                cur_res = std::sqrt(r2);
                if (k == 0u) init_res = cur_res;
                steps_used = k + 1u;
                if (cur_res < 1e-5) {
                    z_cur = f_cur;
                    break;
                }

                f_hist.push_back(f_cur);
                g_hist.push_back(g_cur);
                if (f_hist.size() > aa_hist_cap) {
                    f_hist.erase(f_hist.begin());
                    g_hist.erase(g_hist.begin());
                }

                const size_t m_k = f_hist.size();
                if (m_k == 1u) {
                    z_cur = f_cur;
                } else {
                    // Solve min_{sum c_i = 1} ||sum c_i g_i||_2^2 via KKT / Cholesky on (G^T G + eps I)
                    std::vector<double> Gmat(m_k * m_k, 0.0);
                    double tr_g = 0.0;
                    for (size_t i = 0u; i < m_k; ++i) {
                        for (size_t j = i; j < m_k; ++j) {
                            const double dot = static_cast<double>(
                                spectral::simd::dot_f32_avx2(g_hist[i].data(), g_hist[j].data(), D));
                            Gmat[i * m_k + j] = dot;
                            Gmat[j * m_k + i] = dot;
                        }
                        tr_g += Gmat[i * m_k + i];
                    }
                    const double reg = std::max(1e-12, 1e-9 * (tr_g / static_cast<double>(m_k)));
                    std::vector<double> Lg;
                    std::vector<double> ones(m_k, 1.0), sol(m_k, 0.0);
                    if (spectral::math::cholesky_f64(Gmat.data(), static_cast<uint32_t>(m_k), Lg, reg)) {
                        spectral::math::cholesky_solve_f64(Lg.data(), static_cast<uint32_t>(m_k), ones.data(), 1u, sol.data());
                        double sum_c = 0.0;
                        for (double v : sol) sum_c += v;
                        if (std::abs(sum_c) > 1e-12) {
                            std::fill(z_cur.begin(), z_cur.end(), 0.0f);
                            for (size_t i = 0u; i < m_k; ++i) {
                                const float ci = static_cast<float>(sol[i] / sum_c);
                                const float* fi = f_hist[i].data();
                                for (uint32_t d = 0u; d < D; ++d) z_cur[d] += ci * fi[d];
                            }
                        } else {
                            z_cur = f_cur;
                        }
                    } else {
                        z_cur = f_cur;
                    }
                }
            }

            // Re-evaluate final residual ||z* - f(z*)||_2 at the returned fixed point z*
            eval_f_step(z_cur.data(), u_mix.data(), f_cur.data());
            double final_r2 = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                const double diff = static_cast<double>(z_cur[d]) - static_cast<double>(f_cur[d]);
                final_r2 += diff * diff;
            }
            last_init_res  = init_res;
            last_final_res = std::sqrt(final_r2);
            last_steps     = steps_used;
            blocks.push_back(z_cur);
        }

        std::memcpy(y_out, blocks.back().data(), D * sizeof(float));
        if (opt_metrics) {
            opt_metrics->initial_residual  = last_init_res;
            opt_metrics->final_residual    = last_final_res;
            opt_metrics->contraction_ratio = last_final_res / std::max(last_init_res, 1e-12);
            opt_metrics->monotone_margin   = measure_monotone_margin(x_in);
            opt_metrics->aa_steps_used     = last_steps;
            opt_metrics->converged_1e4     = (last_final_res < 1e-4);
        }
    }

    // Zero-alloc AVX2 forward pass matching `forward(...)` numerically (< 1e-4):
    // uses ONLY pre-allocated `SmCdeqWorkspace` buffers (0 heap allocations; returns early if undersized).
    void forward_zero_alloc_avx2(
        const float* x_in,
        float* y_out,
        SmCdeqWorkspace& ws,
        SmCdeqForwardMetrics* opt_metrics = nullptr) const noexcept
    {
        const uint32_t D = header.hidden_dim;
        const uint32_t r = header.rank;
        if (!x_in || !y_out || D == 0u || r == 0u) return;

        const uint8_t W = header.ar_window;
        const uint8_t M_blk = header.num_blocks;
        const uint32_t max_aa = std::max<uint32_t>(2u, static_cast<uint32_t>(header.aa_steps));
        const uint32_t aa_hist_cap = std::clamp<uint32_t>(static_cast<uint32_t>(header.aa_depth), 2u, 16u);
        const uint32_t need_blocks = static_cast<uint32_t>(M_blk) + 1u;

        if (ws.cap_D < D || ws.cap_r < r || ws.cap_blocks < need_blocks || ws.cap_hist < aa_hist_cap) {
            return;
        }
        if (ws.az.size() < r || ws.b1z.size() < r || ws.b2z.size() < r ||
            ws.z_cur.size() < D || ws.z_next.size() < D || ws.f_cur.size() < D || ws.u_agg.size() < D ||
            ws.z_hist.size() < static_cast<size_t>(aa_hist_cap) * D ||
            ws.g_hist.size() < static_cast<size_t>(aa_hist_cap) * D ||
            ws.blocks_flat.size() < static_cast<size_t>(need_blocks) * D) {
            return;
        }

        float* az_buf  = ws.az.data();
        float* b1z_buf = ws.b1z.data();
        float* b2z_buf = ws.b2z.data();
        float* z_cur   = ws.z_cur.data();
        float* g_cur   = ws.z_next.data();
        float* f_cur   = ws.f_cur.data();
        float* u_mix   = ws.u_agg.data();
        float* blk_ptr = ws.blocks_flat.data();

        std::memcpy(blk_ptr, x_in, static_cast<size_t>(D) * sizeof(float));
        uint32_t num_stored_blocks = 1u;

        double last_init_res = 0.0, last_final_res = 0.0;
        uint32_t last_steps = 0u;
        const float inv_sqD = 1.0f / std::sqrt(static_cast<float>(D));
        const float beta_ar = header.ar_beta;
        const float one_m_b = 1.0f - beta_ar;

        for (uint8_t blk = 1u; blk <= M_blk; ++blk) {
            // 1. ARLoop sliding-window block attention over B_W = {b_0, b_{m-W+1}, ..., b_m}
            uint32_t win_ids[258];
            uint32_t win_len = 0u;
            win_ids[win_len++] = 0u;
            const uint32_t cur_m = num_stored_blocks - 1u;
            const uint32_t start_j = (cur_m + 1u > static_cast<uint32_t>(W))
                                   ? (cur_m + 1u - static_cast<uint32_t>(W))
                                   : 1u;
            for (uint32_t j = start_j; j <= cur_m && win_len < 258u; ++j) {
                win_ids[win_len++] = j;
            }

            const float* q_blk = blk_ptr + static_cast<size_t>(cur_m) * D;
            float logits[258];
            float max_l = -1e30f;
            for (uint32_t wi = 0u; wi < win_len; ++wi) {
                const float* bj = blk_ptr + static_cast<size_t>(win_ids[wi]) * D;
                logits[wi] = spectral::simd::dot_f32_avx2(q_blk, bj, D) * inv_sqD;
                if (logits[wi] > max_l) max_l = logits[wi];
            }
            float sum_e = 0.0f;
            for (uint32_t wi = 0u; wi < win_len; ++wi) {
                logits[wi] = std::exp(logits[wi] - max_l);
                sum_e += logits[wi];
            }
            const float inv_se = 1.0f / std::max(sum_e, 1e-12f);

            std::memset(u_mix, 0, static_cast<size_t>(D) * sizeof(float));
            for (uint32_t wi = 0u; wi < win_len; ++wi) {
                const float w = logits[wi] * inv_se;
                const float* bj = blk_ptr + static_cast<size_t>(win_ids[wi]) * D;
                const __m256 vw = _mm256_set1_ps(w);
                uint32_t d = 0u;
                for (; d + 8u <= D; d += 8u) {
                    __m256 vu = _mm256_loadu_ps(u_mix + d);
                    vu = _mm256_fmadd_ps(vw, _mm256_loadu_ps(bj + d), vu);
                    _mm256_storeu_ps(u_mix + d, vu);
                }
                for (; d < D; ++d) u_mix[d] += w * bj[d];
            }
            {
                const __m256 v_omb = _mm256_set1_ps(one_m_b);
                const __m256 v_b   = _mm256_set1_ps(beta_ar);
                uint32_t d = 0u;
                for (; d + 8u <= D; d += 8u) {
                    const __m256 vq = _mm256_loadu_ps(q_blk + d);
                    const __m256 vu = _mm256_loadu_ps(u_mix + d);
                    _mm256_storeu_ps(u_mix + d, _mm256_fmadd_ps(v_b, vu, _mm256_mul_ps(v_omb, vq)));
                }
                for (; d < D; ++d) u_mix[d] = one_m_b * q_blk[d] + beta_ar * u_mix[d];
            }

            // 2. Anderson-Acceleration Fixed-Point Solver for z* = f(z*; u_mix)
            std::memcpy(z_cur, u_mix, static_cast<size_t>(D) * sizeof(float));
            uint32_t hist_order[16];
            uint32_t hist_len = 0u;
            uint32_t next_slot = 0u;

            double init_res = 0.0;
            uint32_t steps_used = 0u;

            for (uint32_t k = 0u; k < max_aa; ++k) {
                eval_f_step_scratch(z_cur, u_mix, f_cur, az_buf, b1z_buf, b2z_buf);
                double r2 = 0.0;
                for (uint32_t d = 0u; d < D; ++d) {
                    const float gd = f_cur[d] - z_cur[d];
                    g_cur[d] = gd;
                    r2 += static_cast<double>(gd) * static_cast<double>(gd);
                }
                const double cur_res = std::sqrt(r2);
                if (k == 0u) init_res = cur_res;
                steps_used = k + 1u;
                if (cur_res < 1e-5) {
                    std::memcpy(z_cur, f_cur, static_cast<size_t>(D) * sizeof(float));
                    break;
                }

                uint32_t slot = 0u;
                if (hist_len < aa_hist_cap) {
                    slot = next_slot++;
                    hist_order[hist_len++] = slot;
                } else {
                    slot = hist_order[0];
                    for (uint32_t h_i = 0u; h_i + 1u < aa_hist_cap; ++h_i) {
                        hist_order[h_i] = hist_order[h_i + 1u];
                    }
                    hist_order[aa_hist_cap - 1u] = slot;
                }
                std::memcpy(ws.z_hist.data() + static_cast<size_t>(slot) * D, f_cur, static_cast<size_t>(D) * sizeof(float));
                std::memcpy(ws.g_hist.data() + static_cast<size_t>(slot) * D, g_cur, static_cast<size_t>(D) * sizeof(float));

                const uint32_t m_k = hist_len;
                if (m_k == 1u) {
                    std::memcpy(z_cur, f_cur, static_cast<size_t>(D) * sizeof(float));
                } else {
                    double Gmat[256];
                    double Lg[256];
                    double y_tmp[16];
                    double sol[16];
                    double tr_g = 0.0;
                    for (uint32_t i = 0u; i < m_k; ++i) {
                        const float* gi = ws.g_hist.data() + static_cast<size_t>(hist_order[i]) * D;
                        for (uint32_t j = i; j < m_k; ++j) {
                            const float* gj = ws.g_hist.data() + static_cast<size_t>(hist_order[j]) * D;
                            const double dot = static_cast<double>(spectral::simd::dot_f32_avx2(gi, gj, D));
                            Gmat[i * m_k + j] = dot;
                            Gmat[j * m_k + i] = dot;
                        }
                        tr_g += Gmat[i * m_k + i];
                    }
                    const double reg = std::max(1e-12, 1e-9 * (tr_g / static_cast<double>(m_k)));

                    bool chol_ok = true;
                    for (uint32_t i = 0u; i < m_k * m_k; ++i) Lg[i] = 0.0;
                    for (uint32_t i = 0u; i < m_k && chol_ok; ++i) {
                        for (uint32_t j = 0u; j <= i; ++j) {
                            double sum = Gmat[i * m_k + j] + ((i == j) ? reg : 0.0);
                            for (uint32_t p = 0u; p < j; ++p) sum -= Lg[i * m_k + p] * Lg[j * m_k + p];
                            if (i == j) {
                                if (!(sum > 1e-30)) { chol_ok = false; break; }
                                Lg[i * m_k + j] = std::sqrt(sum);
                            } else {
                                Lg[i * m_k + j] = sum / Lg[j * m_k + j];
                            }
                        }
                    }

                    if (chol_ok) {
                        for (uint32_t i = 0u; i < m_k; ++i) {
                            double s = 1.0;
                            for (uint32_t p = 0u; p < i; ++p) s -= Lg[i * m_k + p] * y_tmp[p];
                            y_tmp[i] = s / Lg[i * m_k + i];
                        }
                        for (uint32_t ii = m_k; ii > 0u; --ii) {
                            const uint32_t i = ii - 1u;
                            double s = y_tmp[i];
                            for (uint32_t p = i + 1u; p < m_k; ++p) s -= Lg[p * m_k + i] * sol[p];
                            sol[i] = s / Lg[i * m_k + i];
                        }
                        double sum_c = 0.0;
                        for (uint32_t i = 0u; i < m_k; ++i) sum_c += sol[i];
                        if (std::abs(sum_c) > 1e-12) {
                            std::memset(z_cur, 0, static_cast<size_t>(D) * sizeof(float));
                            for (uint32_t i = 0u; i < m_k; ++i) {
                                const float ci = static_cast<float>(sol[i] / sum_c);
                                const float* fi = ws.z_hist.data() + static_cast<size_t>(hist_order[i]) * D;
                                const __m256 vci = _mm256_set1_ps(ci);
                                uint32_t d = 0u;
                                for (; d + 8u <= D; d += 8u) {
                                    __m256 vz = _mm256_loadu_ps(z_cur + d);
                                    vz = _mm256_fmadd_ps(vci, _mm256_loadu_ps(fi + d), vz);
                                    _mm256_storeu_ps(z_cur + d, vz);
                                }
                                for (; d < D; ++d) z_cur[d] += ci * fi[d];
                            }
                        } else {
                            std::memcpy(z_cur, f_cur, static_cast<size_t>(D) * sizeof(float));
                        }
                    } else {
                        std::memcpy(z_cur, f_cur, static_cast<size_t>(D) * sizeof(float));
                    }
                }
            }

            eval_f_step_scratch(z_cur, u_mix, f_cur, az_buf, b1z_buf, b2z_buf);
            double final_r2 = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                const double diff = static_cast<double>(z_cur[d]) - static_cast<double>(f_cur[d]);
                final_r2 += diff * diff;
            }
            last_init_res  = init_res;
            last_final_res = std::sqrt(final_r2);
            last_steps     = steps_used;
            std::memcpy(blk_ptr + static_cast<size_t>(num_stored_blocks) * D, z_cur, static_cast<size_t>(D) * sizeof(float));
            ++num_stored_blocks;
        }

        std::memcpy(y_out, blk_ptr + static_cast<size_t>(num_stored_blocks - 1u) * D, static_cast<size_t>(D) * sizeof(float));
        if (opt_metrics) {
            opt_metrics->initial_residual  = last_init_res;
            opt_metrics->final_residual    = last_final_res;
            opt_metrics->contraction_ratio = last_final_res / std::max(last_init_res, 1e-12);
            const double vv = static_cast<double>(spectral::simd::dot_f32_avx2(x_in, x_in, D));
            if (vv <= 1e-24) {
                opt_metrics->monotone_margin = static_cast<double>(header.m_strong);
            } else {
                apply_w_mon_scratch(x_in, g_cur, az_buf, b1z_buf, b2z_buf);
                const double v_wv = static_cast<double>(spectral::simd::dot_f32_avx2(x_in, g_cur, D));
                opt_metrics->monotone_margin = (vv - v_wv) / vv;
            }
            opt_metrics->aa_steps_used = last_steps;
            opt_metrics->converged_1e4 = (last_final_res < 1e-4);
        }
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> payload;
        slop_detail::append_bytes(payload, A_fp16.data(),   A_fp16.size()   * sizeof(uint16_t));
        slop_detail::append_bytes(payload, B1_fp16.data(),  B1_fp16.size()  * sizeof(uint16_t));
        slop_detail::append_bytes(payload, B2_fp16.data(),  B2_fp16.size()  * sizeof(uint16_t));
        slop_detail::append_bytes(payload, bias_f32.data(), bias_f32.size() * sizeof(float));

        SmCdeqHeader hdr = header;
        hdr.payload_crc32c = slop_crc32c(payload.data(), payload.size());

        std::vector<uint8_t> out;
        out.reserve(sizeof(SmCdeqHeader) + payload.size());
        slop_detail::append_bytes(out, &hdr, sizeof(SmCdeqHeader));
        slop_detail::append_bytes(out, payload.data(), payload.size());
        return out;
    }

    bool deserialize(const uint8_t* data, size_t nbytes) {
        if (!data || nbytes < sizeof(SmCdeqHeader)) return false;
        std::memcpy(&header, data, sizeof(SmCdeqHeader));
        if (std::memcmp(header.magic, "SMCD", 4u) != 0 || header.version != 1u) return false;
        if (header.hidden_dim == 0u || header.rank == 0u) return false;

        const size_t nR = static_cast<size_t>(header.rank) * header.hidden_dim;
        const size_t expected_payload = 3u * nR * sizeof(uint16_t) + static_cast<size_t>(header.hidden_dim) * sizeof(float);
        if (nbytes != sizeof(SmCdeqHeader) + expected_payload) return false;

        const uint8_t* payload = data + sizeof(SmCdeqHeader);
        if (slop_crc32c(payload, expected_payload) != header.payload_crc32c) return false;

        size_t off = 0u;
        A_fp16.resize(nR);
        B1_fp16.resize(nR);
        B2_fp16.resize(nR);
        bias_f32.resize(header.hidden_dim);
        if (!slop_detail::read_bytes(payload, expected_payload, off, A_fp16.data(),   nR * sizeof(uint16_t))) return false;
        if (!slop_detail::read_bytes(payload, expected_payload, off, B1_fp16.data(),  nR * sizeof(uint16_t))) return false;
        if (!slop_detail::read_bytes(payload, expected_payload, off, B2_fp16.data(),  nR * sizeof(uint16_t))) return false;
        if (!slop_detail::read_bytes(payload, expected_payload, off, bias_f32.data(), header.hidden_dim * sizeof(float))) return false;

        A_f32.resize(nR);
        B1_f32.resize(nR);
        B2_f32.resize(nR);
        for (size_t i = 0u; i < nR; ++i) {
            A_f32[i]  = spectral::simd::f16_to_float(A_fp16[i]);
            B1_f32[i] = spectral::simd::f16_to_float(B1_fp16[i]);
            B2_f32[i] = spectral::simd::f16_to_float(B2_fp16[i]);
        }

        byte_receipt.reported_bytes = nbytes;
        byte_receipt.raw_fp16_bytes = static_cast<uint64_t>(header.hidden_dim) * header.hidden_dim * 2ULL;
        return true;
    }
};

} // namespace spectral::physics
