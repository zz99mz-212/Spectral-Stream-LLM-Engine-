#pragma once
// Spectral-Stream-CPP v12.0 — Wave W5.2: Reversible Deep Equilibrium (`RevDEQ`) +
// Z2-Twisted Contractive Cayley Spectral Filter + RLT/STARS Looped Depth Codec ("RDEQ")
//
// Breaks Axiom 2 (1-weight-stack-per-layer) by amortizing L Transformer layers into G macro-groups:
//   1. Exact 24 B `RevDeqWireHeader` ("RDEQ") + Castagnoli CRC32C + `CodecByteReceipt`.
//   2. Shared `SpectralLayerBlock` F_Theta initialized via channel-aligned H-Frechet /
//      Orthogonal Procrustes barycenter across the group's K layers.
//   3. Reversible dual-buffer fixed-point equilibrium iteration (y_k, z_k):
//        y_{k+1} = (1 - beta_k) * y_k + beta_k * C_{omega_k}(F_Theta(z_k; delta_k) + x_in)
//        z_{k+1} = (1 - beta_k) * z_k + beta_k * C_{omega_k}(F_Theta(y_{k+1}; delta_k) + x_in)
//      with exact algebraic reversibility |z0 - z0_rec| < 1e-5 and O(1)-activation-memory
//      CPU reverse-mode AdamW distillation (`fit_distill_cpu`).
//   4. Z2-twisted contractive Cayley spectral filter C_{omega_k} in GSR-BlockRHT-256 basis:
//        m_j = (1 - omega_k * d_j) / (1 + omega_k * d_j), d_j in [0.05, 1.0], |m_j| < 1 strictly.
//   5. Per-step STARS rank-r_s modulation (QAW1 / Golay-24 / Hadamard-32) + FiLM (a_k, b_k).
//   6. Operating points: F-100 (0.16 bpw), F-500 (0.032 bpw), F-1000 (0.016 bpw), F-2000 (0.008 bpw).

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "../aligned_arena.hpp"
#include "../honest_metrics.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/ccx_threadpool.hpp"
#include "../kernels/syndrome_coset_codec.hpp"
#include "../manifest.hpp"
#include "../math/spectral_linalg.hpp"
#include "../ops/orthogonal_transform.hpp"
#include "../ops/spectral_linear_op.hpp"

namespace spectral::physics {

// ============================================================================
// 1. Exact 24-Byte "RDEQ" Wire Header & Operating Point Presets
// ============================================================================
#pragma pack(push, 1)
struct RevDeqWireHeader {
    char     magic[4];         // "RDEQ"
    uint8_t  version;          // 1
    uint8_t  num_groups;       // G (1..8)
    uint8_t  steps_per_group;  // K (4..20 NFEs)
    uint8_t  cayley_enabled;   // 1 => Z2-twisted contractive Cayley filter active
    uint16_t hidden_dim;       // D (768 on Nomic, 5120 on DeepSeek)
    uint16_t ffn_dim;          // F (3072 on Nomic, 2304 on DeepSeek)
    uint16_t stars_rank;       // r_s (0..32)
    uint16_t reserved;         // bit0: post_ln_mode (1), bit1: syndrome_stars (2)
    uint64_t cayley_seed;      // Deterministic GSR-RHT seed for Cayley spectral basis
};
#pragma pack(pop)
static_assert(sizeof(RevDeqWireHeader) == 24, "RevDeqWireHeader must be 24 bytes");

enum class RevDeqOperatingPoint : uint8_t {
    F100  = 0, // ~100:1  (0.1600 bpw)
    F500  = 1, // ~500:1  (0.0320 bpw)
    F1000 = 2, // ~1000:1 (0.0160 bpw)
    F2000 = 3  // ~2000:1 (0.0080 bpw)
};

struct RevDeqLayerWeights {
    const float* attn_qkv = nullptr; // [qkv_rows x D] (either 3*D*D or D*D for V-only)
    uint32_t     qkv_rows = 0;       // 3*D or D
    const float* attn_o   = nullptr; // [D x D]
    const float* ffn_gate = nullptr; // [F x D]
    const float* ffn_up   = nullptr; // [F x D]
    const float* ffn_down = nullptr; // [D x F]
    const float* ln1_w    = nullptr; // [D]
    const float* ln1_b    = nullptr; // [D] (optional when is_rmsnorm=true)
    const float* ln2_w    = nullptr; // [D]
    const float* ln2_b    = nullptr; // [D]
    float        rms_eps      = 1e-12f;
    bool         is_rmsnorm   = false;
    float        swiglu_limit = 0.0f;
};

struct RevDeqFitConfig {
    uint32_t num_groups       = 1;     // 2 for F-100 on 12L Nomic, 1 for F-500..2000, 4 for DeepSeek
    double   target_ratio     = 500.0; // 100, 500, 1000, 2000
    uint16_t stars_rank       = 8u;
    bool     cayley_enabled   = true;
    uint64_t cayley_seed      = 0xC471E72026000001ULL;
    uint32_t distill_epochs   = 20u;
    uint32_t batch_tokens     = 64u;
    float    lr_init          = 2.5e-2f;
    float    lr_min           = 1.0e-3f;
    float    cos_weight       = 1.0f;
    bool     post_ln_mode     = true;  // Nomic post-LN Transformer block
    bool     fast_mode        = true;
};

// ============================================================================
// 2. Z2-Twisted Contractive Cayley Spectral Filter & RLT/STARS AVX2 Primitives
// ============================================================================
namespace detail {

// Scalar reference GSR-BlockRHT-256 matching avx2_primitives.hpp bit-for-bit
inline void fwht_pow2_scalar(float* x, size_t n, bool normalize) noexcept {
    if (n <= 1u) return;
    for (size_t len = 1u; len < n; len <<= 1u) {
        for (size_t i = 0u; i < n; i += (len << 1u)) {
            for (size_t j = 0u; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    if (normalize) {
        const float inv = 1.0f / std::sqrt(static_cast<float>(n));
        for (size_t i = 0u; i < n; ++i) x[i] *= inv;
    }
}

inline void apply_rademacher_scalar(float* x, size_t n, uint64_t seed) noexcept {
    uint64_t st = (seed != 0 ? seed : spectral::simd::SPECTRAL_SPLITMIX_GAMMA) ^ 0xA5A5A5A55A5A5A5AULL;
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        const uint64_t z = spectral::simd::splitmix64_next(st);
        const uint32_t lo = static_cast<uint32_t>(z);
        for (size_t b = 0; b < 8u; ++b) {
            if ((lo >> b) & 1ULL) x[i + b] = -x[i + b];
        }
    }
    if (i < n) {
        const uint64_t z = spectral::simd::splitmix64_next(st);
        for (size_t b = 0; i < n; ++i, ++b) {
            if ((z >> b) & 1ULL) x[i] = -x[i];
        }
    }
}

inline void gsr_block_rht256_scalar(float* x, size_t n, uint64_t seed, bool inverse) noexcept {
    if (n == 0 || !x) return;
    float buf[256];
    uint64_t st = (seed != 0 ? seed : spectral::simd::SPECTRAL_SPLITMIX_GAMMA) ^ 0xA5A5A5A55A5A5A5AULL;
    size_t off = 0;
    for (; off + 256u <= n; off += 256u) {
        float sgn[256];
        for (size_t w = 0; w < 4u; ++w) {
            const uint64_t r = spectral::simd::splitmix64_next(st);
            for (size_t b = 0; b < 64u; ++b) sgn[w * 64u + b] = ((r >> b) & 1ULL) ? -1.0f : 1.0f;
        }
        if (!inverse) {
            for (size_t k = 0; k < 256u; ++k) buf[k] = x[off + k] * sgn[k];
            fwht_pow2_scalar(buf, 256u, true);
            for (size_t k = 0; k < 256u; ++k) x[off + k] = buf[spectral::simd::GSR_PERM_256[k]];
        } else {
            for (size_t k = 0; k < 256u; ++k) buf[spectral::simd::GSR_PERM_256[k]] = x[off + k];
            fwht_pow2_scalar(buf, 256u, true);
            for (size_t k = 0; k < 256u; ++k) x[off + k] = buf[k] * sgn[k];
        }
    }
    size_t rem = n - off;
    while (rem > 0) {
        const size_t blk = size_t(1) << (63 - __builtin_clzll(rem));
        const uint64_t blk_seed = spectral::simd::splitmix64_next(st) | 1ULL;
        if (!inverse) {
            apply_rademacher_scalar(x + off, blk, blk_seed);
            fwht_pow2_scalar(x + off, blk, true);
        } else {
            fwht_pow2_scalar(x + off, blk, true);
            apply_rademacher_scalar(x + off, blk, blk_seed);
        }
        off += blk;
        rem -= blk;
    }
}

inline void layernorm_f32_avx2(float* __restrict x, uint32_t D,
                               const float* __restrict w, const float* __restrict b,
                               float eps, bool is_rmsnorm) noexcept
{
    if (!x || D == 0) return;
    if (is_rmsnorm) {
        const float sq = spectral::simd::dot_f32_avx2(x, x, D);
        const float inv = 1.0f / std::sqrt(sq / static_cast<float>(D) + eps);
        const __m256 vinv = _mm256_set1_ps(inv);
        uint32_t i = 0;
        for (; i + 8u <= D; i += 8u) {
            const __m256 vx = _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv);
            const __m256 vw = w ? _mm256_loadu_ps(w + i) : _mm256_set1_ps(1.0f);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(vx, vw));
        }
        for (; i < D; ++i) x[i] = (x[i] * inv) * (w ? w[i] : 1.0f);
        return;
    }
    __m256 vsum = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8u <= D; i += 8u) vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(x + i));
    float mean = spectral::simd::hsum256_ps(vsum);
    for (; i < D; ++i) mean += x[i];
    mean /= static_cast<float>(D);

    const __m256 vmean = _mm256_set1_ps(mean);
    __m256 vvar = _mm256_setzero_ps();
    i = 0;
    for (; i + 8u <= D; i += 8u) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
        vvar = _mm256_fmadd_ps(d, d, vvar);
    }
    float var = spectral::simd::hsum256_ps(vvar);
    for (; i < D; ++i) { const float d = x[i] - mean; var += d * d; }
    const float inv = 1.0f / std::sqrt(var / static_cast<float>(D) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8u <= D; i += 8u) {
        const __m256 norm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmean), vinv);
        const __m256 vw = w ? _mm256_loadu_ps(w + i) : _mm256_set1_ps(1.0f);
        const __m256 vb = b ? _mm256_loadu_ps(b + i) : _mm256_setzero_ps();
        _mm256_storeu_ps(x + i, _mm256_fmadd_ps(norm, vw, vb));
    }
    for (; i < D; ++i) {
        const float norm = (x[i] - mean) * inv;
        x[i] = norm * (w ? w[i] : 1.0f) + (b ? b[i] : 0.0f);
    }
}

inline void layernorm_f32_scalar(float* x, uint32_t D, const float* w, const float* b,
                                 float eps, bool is_rmsnorm) noexcept
{
    if (!x || D == 0) return;
    if (is_rmsnorm) {
        double sq = 0.0;
        for (uint32_t i = 0; i < D; ++i) sq += static_cast<double>(x[i]) * x[i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(D)) + eps);
        for (uint32_t i = 0; i < D; ++i) x[i] = (x[i] * inv) * (w ? w[i] : 1.0f);
        return;
    }
    double mean = 0.0;
    for (uint32_t i = 0; i < D; ++i) mean += x[i];
    mean /= static_cast<double>(D);
    double var = 0.0;
    for (uint32_t i = 0; i < D; ++i) { const double d = x[i] - mean; var += d * d; }
    const float inv = 1.0f / static_cast<float>(std::sqrt(var / static_cast<double>(D) + eps));
    for (uint32_t i = 0; i < D; ++i) {
        x[i] = ((x[i] - static_cast<float>(mean)) * inv) * (w ? w[i] : 1.0f) + (b ? b[i] : 0.0f);
    }
}

} // namespace detail

// Exact contractive Cayley spectral multiplier: m_j = (1 - omega * d_j) / (1 + omega * d_j)
inline float cayley_multiplier(float omega, float d_val) noexcept {
    const float w = std::max(omega, 1e-4f);
    const float d = std::clamp(d_val, 0.05f, 1.0f);
    return (1.0f - w * d) / (1.0f + w * d);
}

inline constexpr float kLyapunovMaxSpectralRadius = 0.995f;
inline constexpr float kLyapunovClampGamma        = 0.985f;

inline float cayley_spectral_radius(float omega, const float* d_bands, uint32_t n_bands) noexcept {
    if (!d_bands || n_bands == 0) return std::abs(cayley_multiplier(omega, 0.05f));
    float rho = 0.0f;
    for (uint32_t i = 0; i < n_bands; ++i) {
        rho = std::max(rho, std::abs(cayley_multiplier(omega, d_bands[i])));
    }
    return rho;
}

// Zero-alloc spectral radius over banded q8 Cayley damping table
inline float cayley_step_spectral_radius(float omega, const std::vector<uint8_t>& d_q8) noexcept {
    if (!std::isfinite(omega) || omega <= 0.0f) return 1.0f;
    if (d_q8.empty()) {
        return std::abs(cayley_multiplier(omega, 0.25f));
    }
    float rho = 0.0f;
    for (uint8_t q : d_q8) {
        const float d = 0.05f + 0.95f * (static_cast<float>(q) / 255.0f);
        rho = std::max(rho, std::abs(cayley_multiplier(omega, d)));
    }
    return rho;
}

// NASA SWE-219 Lyapunov Contraction Certificate (zero-alloc)
struct LyapunovContractionCertificate {
    bool     passed              = false;
    float    max_spectral_radius = 1.0f;
    float    margin_to_limit     = 0.0f;
    float    max_allowed_radius  = kLyapunovMaxSpectralRadius;
    uint32_t steps_checked       = 0u;
    uint32_t steps_clamped       = 0u;
};

inline void expand_cayley_bands(const std::vector<uint8_t>& d_q8, uint32_t D, float* d_out) noexcept {
    if (D == 0 || !d_out) return;
    if (d_q8.empty()) {
        std::fill_n(d_out, D, 0.25f);
        return;
    }
    const size_t nb = d_q8.size();
    for (uint32_t j = 0; j < D; ++j) {
        const size_t bi = (static_cast<size_t>(j) * nb) / D;
        const float t = static_cast<float>(d_q8[bi]) / 255.0f;
        d_out[j] = 0.05f + 0.95f * t;
    }
}

inline void apply_cayley_filter_avx2(
    float* __restrict u, uint32_t D, uint32_t step_idx,
    uint64_t seed, float omega, const float* __restrict d_full) noexcept
{
    if (!u || D == 0 || omega <= 0.0f) return;
    const uint64_t eff_seed = seed ? seed : spectral::simd::SPECTRAL_SPLITMIX_GAMMA;
    // Z2 anti-periodic sign twist: (-1)^{(j ^ step_idx) & 1}
    const __m256 z2_even = _mm256_castsi256_ps(_mm256_setr_epi32(
        0, static_cast<int>(0x80000000u), 0, static_cast<int>(0x80000000u),
        0, static_cast<int>(0x80000000u), 0, static_cast<int>(0x80000000u)));
    const __m256 z2_odd = _mm256_castsi256_ps(_mm256_setr_epi32(
        static_cast<int>(0x80000000u), 0, static_cast<int>(0x80000000u), 0,
        static_cast<int>(0x80000000u), 0, static_cast<int>(0x80000000u), 0));
    const __m256 vz2 = (step_idx & 1u) ? z2_odd : z2_even;

    uint32_t j = 0;
    for (; j + 8u <= D; j += 8u) {
        _mm256_storeu_ps(u + j, _mm256_xor_ps(_mm256_loadu_ps(u + j), vz2));
    }
    for (; j < D; ++j) {
        if ((j ^ step_idx) & 1u) u[j] = -u[j];
    }

    spectral::simd::gsr_block_rht256_inplace(u, D, eff_seed, false);

    const __m256 vone  = _mm256_set1_ps(1.0f);
    const __m256 v_om  = _mm256_set1_ps(std::max(omega, 1e-4f));
    const __m256 vdmin = _mm256_set1_ps(0.05f);
    const __m256 vdmax = _mm256_set1_ps(1.0f);
    j = 0;
    for (; j + 8u <= D; j += 8u) {
        const __m256 vd_raw = d_full ? _mm256_loadu_ps(d_full + j) : _mm256_set1_ps(0.25f);
        const __m256 vd     = _mm256_min_ps(vdmax, _mm256_max_ps(vdmin, vd_raw));
        const __m256 wod    = _mm256_mul_ps(v_om, vd);
        const __m256 mult   = _mm256_div_ps(_mm256_sub_ps(vone, wod), _mm256_add_ps(vone, wod));
        _mm256_storeu_ps(u + j, _mm256_mul_ps(_mm256_loadu_ps(u + j), mult));
    }
    for (; j < D; ++j) {
        u[j] *= cayley_multiplier(omega, d_full ? d_full[j] : 0.25f);
    }

    spectral::simd::gsr_block_rht256_inplace(u, D, eff_seed, true);

    j = 0;
    for (; j + 8u <= D; j += 8u) {
        _mm256_storeu_ps(u + j, _mm256_xor_ps(_mm256_loadu_ps(u + j), vz2));
    }
    for (; j < D; ++j) {
        if ((j ^ step_idx) & 1u) u[j] = -u[j];
    }
}

inline void apply_cayley_filter_scalar(
    float* u, uint32_t D, uint32_t step_idx,
    uint64_t seed, float omega, const float* d_full) noexcept
{
    if (!u || D == 0 || omega <= 0.0f) return;
    const uint64_t eff_seed = seed ? seed : spectral::simd::SPECTRAL_SPLITMIX_GAMMA;
    for (uint32_t j = 0; j < D; ++j) {
        if ((j ^ step_idx) & 1u) u[j] = -u[j];
    }
    detail::gsr_block_rht256_scalar(u, D, eff_seed, false);
    for (uint32_t j = 0; j < D; ++j) {
        u[j] *= cayley_multiplier(omega, d_full ? d_full[j] : 0.25f);
    }
    detail::gsr_block_rht256_scalar(u, D, eff_seed, true);
    for (uint32_t j = 0; j < D; ++j) {
        if ((j ^ step_idx) & 1u) u[j] = -u[j];
    }
}

// Dual-buffer blend AVX2 / Scalar helpers (used by both RevDEQ and refactored RLT)
inline void rlt_blend_avx2(float* __restrict dst, const float* __restrict target,
                           float eta, uint32_t n) noexcept
{
    const float one_m = 1.0f - eta;
    const __m256 v_om = _mm256_set1_ps(one_m);
    const __m256 v_et = _mm256_set1_ps(eta);
    uint32_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        const __m256 vd = _mm256_loadu_ps(dst + i);
        const __m256 vt = _mm256_loadu_ps(target + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(v_om, vd, _mm256_mul_ps(v_et, vt)));
    }
    for (; i < n; ++i) dst[i] = one_m * dst[i] + eta * target[i];
}

inline void rlt_unblend_avx2(float* prev_out, const float* next_val,
                             const float* __restrict g_val, float beta, uint32_t n) noexcept
{
    const float inv_om = 1.0f / std::max(1.0f - beta, 1e-4f);
    const __m256 v_b   = _mm256_set1_ps(-beta);
    const __m256 v_inv = _mm256_set1_ps(inv_om);
    uint32_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        const __m256 vn = _mm256_loadu_ps(next_val + i);
        const __m256 vg = _mm256_loadu_ps(g_val + i);
        _mm256_storeu_ps(prev_out + i, _mm256_mul_ps(_mm256_fmadd_ps(v_b, vg, vn), v_inv));
    }
    for (; i < n; ++i) prev_out[i] = (next_val[i] - beta * g_val[i]) * inv_om;
}

// ============================================================================
// 3. Compact Per-Step STARS Adapter ("STRS" Syndrome/1b Factor + QAW1 fallback)
// ============================================================================
struct StarsSyndromeAdapter {
    uint32_t dim = 0;
    uint16_t rank = 0;
    uint8_t  mode = 0; // 0 = Golay24 (0.50 bpw), 1 = Hadamard32 (0.25 bpw)
    std::vector<uint16_t> alpha_fp16;
    std::vector<uint16_t> u_scales_fp16;
    std::vector<uint16_t> v_scales_fp16;
    std::vector<uint8_t>  u_codes; // rank * stride
    std::vector<uint8_t>  v_codes; // rank * stride
    size_t stride = 0;

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        if (dim == 0 || rank == 0) return out;
        const char mag[4] = {'S', 'T', 'R', 'S'};
        ops::detail::append_bytes(out, mag, 4u);
        ops::detail::append_u8(out, mode);
        ops::detail::append_u8(out, 0u);
        ops::detail::append_u16(out, rank);
        ops::detail::append_u32(out, dim);
        for (uint16_t k = 0; k < rank; ++k) ops::detail::append_u16(out, alpha_fp16[k]);
        for (uint16_t k = 0; k < rank; ++k) ops::detail::append_u16(out, u_scales_fp16[k]);
        for (uint16_t k = 0; k < rank; ++k) ops::detail::append_u16(out, v_scales_fp16[k]);
        ops::detail::append_bytes(out, u_codes.data(), u_codes.size());
        ops::detail::append_bytes(out, v_codes.data(), v_codes.size());
        return out;
    }

    bool deserialize(const uint8_t* data, size_t nbytes) {
        *this = StarsSyndromeAdapter{};
        if (!data || nbytes < 12u || std::memcmp(data, "STRS", 4u) != 0) return false;
        mode = data[4];
        if (mode > 1u) return false;
        std::memcpy(&rank, data + 6u, 2u);
        std::memcpy(&dim, data + 8u, 4u);
        if (dim == 0 || rank == 0) return false;
        stride = (mode == 1u) ? kernels::hadamard32_packed_bytes(dim) : kernels::golay24_packed_bytes(dim);
        const size_t need = 12u + static_cast<size_t>(rank) * (6u + 2u * stride);
        if (nbytes != need) return false;
        size_t off = 12u;
        alpha_fp16.resize(rank);
        u_scales_fp16.resize(rank);
        v_scales_fp16.resize(rank);
        std::memcpy(alpha_fp16.data(), data + off, rank * 2u); off += rank * 2u;
        std::memcpy(u_scales_fp16.data(), data + off, rank * 2u); off += rank * 2u;
        std::memcpy(v_scales_fp16.data(), data + off, rank * 2u); off += rank * 2u;
        u_codes.assign(data + off, data + off + rank * stride); off += rank * stride;
        v_codes.assign(data + off, data + off + rank * stride);
        return true;
    }

    static StarsSyndromeAdapter fit_residual(
        const float* R_mat, uint32_t D, uint16_t target_rank, uint8_t syn_mode)
    {
        StarsSyndromeAdapter ad;
        ad.dim = D;
        ad.mode = (syn_mode > 0u) ? 1u : 0u;
        if (!R_mat || D == 0 || target_rank == 0) return ad;
        ad.stride = (ad.mode == 1u) ? kernels::hadamard32_packed_bytes(D) : kernels::golay24_packed_bytes(D);

        std::vector<double> R64(static_cast<size_t>(D) * D);
        for (size_t i = 0; i < R64.size(); ++i) R64[i] = static_cast<double>(R_mat[i]);
        auto svd = spectral::ops::detail::fast_thin_svd_f64(R64.data(), D, D, target_rank);
        const uint16_t r_use = static_cast<uint16_t>(std::min<uint32_t>(target_rank, svd.K));
        ad.rank = r_use;
        ad.alpha_fp16.resize(r_use);
        ad.u_scales_fp16.resize(r_use);
        ad.v_scales_fp16.resize(r_use);
        ad.u_codes.resize(static_cast<size_t>(r_use) * ad.stride);
        ad.v_codes.resize(static_cast<size_t>(r_use) * ad.stride);

        std::vector<float> uf(D), vf(D);
        std::vector<uint8_t> ub, vb;
        for (uint16_t k = 0; k < r_use; ++k) {
            for (uint32_t i = 0; i < D; ++i) {
                uf[i] = static_cast<float>(svd.U_rows[static_cast<size_t>(k) * D + i]);
                vf[i] = static_cast<float>(svd.V_rows[static_cast<size_t>(k) * D + i]);
            }
            if (ad.mode == 1u) {
                kernels::encode_hadamard32_vec(uf.data(), D, ad.u_scales_fp16[k], ub);
                kernels::encode_hadamard32_vec(vf.data(), D, ad.v_scales_fp16[k], vb);
                kernels::decode_hadamard32_vec_avx2(ub.data(), D, spectral::simd::f16_to_float(ad.u_scales_fp16[k]), uf.data());
                kernels::decode_hadamard32_vec_avx2(vb.data(), D, spectral::simd::f16_to_float(ad.v_scales_fp16[k]), vf.data());
            } else {
                kernels::encode_golay24_vec(uf.data(), D, ad.u_scales_fp16[k], ub);
                kernels::encode_golay24_vec(vf.data(), D, ad.v_scales_fp16[k], vb);
                kernels::decode_golay24_vec_avx2(ub.data(), D, spectral::simd::f16_to_float(ad.u_scales_fp16[k]), uf.data());
                kernels::decode_golay24_vec_avx2(vb.data(), D, spectral::simd::f16_to_float(ad.v_scales_fp16[k]), vf.data());
            }
            std::memcpy(ad.u_codes.data() + static_cast<size_t>(k) * ad.stride, ub.data(), ad.stride);
            std::memcpy(ad.v_codes.data() + static_cast<size_t>(k) * ad.stride, vb.data(), ad.stride);

            const double nu2 = spectral::simd::dot_f32_avx2(uf.data(), uf.data(), D);
            const double nv2 = spectral::simd::dot_f32_avx2(vf.data(), vf.data(), D);
            auto reduce_pd4 = [](__m256d v) noexcept -> double {
                const __m128d lo = _mm256_castpd256_pd128(v);
                const __m128d hi = _mm256_extractf128_pd(v, 1);
                const __m128d s  = _mm_add_pd(lo, hi);
                return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
            };
            double num = 0.0;
            for (uint32_t i = 0; i < D; ++i) {
                const double* Rr = R64.data() + static_cast<size_t>(i) * D;
                __m256d vacc = _mm256_setzero_pd();
                uint32_t j = 0;
                for (; j + 4u <= D; j += 4u) {
                    const __m256d vvf = _mm256_cvtps_pd(_mm_loadu_ps(vf.data() + j));
                    vacc = _mm256_fmadd_pd(_mm256_loadu_pd(Rr + j), vvf, vacc);
                }
                double row_d = reduce_pd4(vacc);
                for (; j < D; ++j) row_d += Rr[j] * static_cast<double>(vf[j]);
                num += static_cast<double>(uf[i]) * row_d;
            }
            const float a = (nu2 * nv2 > 1e-24) ? static_cast<float>(num / (nu2 * nv2)) : 0.0f;
            ad.alpha_fp16[k] = spectral::simd::float_to_f16(a);
            const float aq = spectral::simd::f16_to_float(ad.alpha_fp16[k]);
            for (uint32_t i = 0; i < D; ++i) {
                const double au = static_cast<double>(aq) * uf[i];
                const __m256d vau = _mm256_set1_pd(au);
                double* Rr = R64.data() + static_cast<size_t>(i) * D;
                uint32_t j = 0;
                for (; j + 4u <= D; j += 4u) {
                    const __m256d vvf = _mm256_cvtps_pd(_mm_loadu_ps(vf.data() + j));
                    _mm256_storeu_pd(Rr + j, _mm256_fnmadd_pd(vau, vvf, _mm256_loadu_pd(Rr + j)));
                }
                for (; j < D; ++j) Rr[j] -= au * vf[j];
            }
        }
        return ad;
    }

    void add_forward(const float* x, float* y_inout, bool use_avx2, float* dq_buf) const noexcept {
        if (dim == 0 || rank == 0 || !x || !y_inout) return;
        for (uint16_t k = 0; k < rank; ++k) {
            const float ak = spectral::simd::f16_to_float(alpha_fp16[k]);
            if (ak == 0.0f) continue;
            const float vs = spectral::simd::f16_to_float(v_scales_fp16[k]);
            const float us = spectral::simd::f16_to_float(u_scales_fp16[k]);
            const uint8_t* vp = v_codes.data() + static_cast<size_t>(k) * stride;
            const uint8_t* up = u_codes.data() + static_cast<size_t>(k) * stride;
            float dotv = 0.0f;
            if (mode == 1u) {
                dotv = use_avx2 ? kernels::dot_hadamard32_vec_avx2(vp, dim, vs, x)
                                : kernels::dot_hadamard32_vec_scalar(vp, dim, vs, x);
                if (use_avx2) kernels::decode_hadamard32_vec_avx2(up, dim, us, dq_buf);
                else          kernels::decode_hadamard32_vec_scalar(up, dim, us, dq_buf);
            } else {
                dotv = use_avx2 ? kernels::dot_golay24_vec_avx2(vp, dim, vs, x)
                                : kernels::dot_golay24_vec_scalar(vp, dim, vs, x);
                if (use_avx2) kernels::decode_golay24_vec_avx2(up, dim, us, dq_buf);
                else          kernels::decode_golay24_vec_scalar(up, dim, us, dq_buf);
            }
            const float ck = ak * dotv;
            if (use_avx2) {
                const __m256 vck = _mm256_set1_ps(ck);
                uint32_t i = 0;
                for (; i + 8u <= dim; i += 8u) {
                    _mm256_storeu_ps(y_inout + i, _mm256_fmadd_ps(vck, _mm256_loadu_ps(dq_buf + i), _mm256_loadu_ps(y_inout + i)));
                }
                for (; i < dim; ++i) y_inout[i] += ck * dq_buf[i];
            } else {
                for (uint32_t i = 0; i < dim; ++i) y_inout[i] += ck * dq_buf[i];
            }
        }
    }
};

// ============================================================================
// 4. RevDeqStepMod & RevDeqGroup (Reversible O(1)-Memory Equilibrium Group)
// ============================================================================
struct RevDeqStepMod {
    uint16_t beta_fp16  = 0; // Relaxation parameter in [0.05, 0.90]
    uint16_t omega_fp16 = 0; // Contractive Cayley strength > 0
    std::vector<uint8_t>  cayley_d_q8;  // Banded d_j in [0.05, 1.0] (16..32 B)
    std::vector<uint16_t> film_a_fp16;  // Optional full-D FP16 FiLM scale
    std::vector<uint16_t> film_b_fp16;  // Optional full-D FP16 FiLM shift
    spectral::simd::QuantVecB film_a_q; // Compact quantized FiLM scale
    spectral::simd::QuantVecB film_b_q; // Compact quantized FiLM shift
    std::vector<uint8_t>  stars_qaw1;   // Optional rank-r_s QAW1 or STRS modulation payload

    // Decoded runtime cache (populated on build / deserialize, 0 decode-loop allocs)
    mutable ops::QawLinearOp     stars_qaw_cached;
    mutable StarsSyndromeAdapter stars_syn_cached;
    mutable uint8_t              stars_kind = 0; // 0=none, 1=QAW1, 2=STRS

    void rebuild_stars_cache() const {
        stars_kind = 0;
        stars_qaw_cached = ops::QawLinearOp{};
        stars_syn_cached = StarsSyndromeAdapter{};
        if (stars_qaw1.size() >= 4u) {
            if (std::memcmp(stars_qaw1.data(), "QAW1", 4u) == 0) {
                if (stars_qaw_cached.deserialize(stars_qaw1.data(), stars_qaw1.size())) {
                    stars_kind = 1u;
                }
            } else if (std::memcmp(stars_qaw1.data(), "STRS", 4u) == 0) {
                if (stars_syn_cached.deserialize(stars_qaw1.data(), stars_qaw1.size())) {
                    stars_kind = 2u;
                }
            }
        }
    }

    void decode_film(uint32_t D, float* a_out, float* b_out) const noexcept {
        if (!film_a_fp16.empty() && film_a_fp16.size() == D) {
            for (uint32_t i = 0; i < D; ++i) a_out[i] = spectral::simd::f16_to_float(film_a_fp16[i]);
        } else if (film_a_q.dim == D && !film_a_q.payload.empty()) {
            spectral::simd::dequantize_vec_b(film_a_q, a_out);
        } else {
            std::fill_n(a_out, D, 1.0f);
        }

        if (!film_b_fp16.empty() && film_b_fp16.size() == D) {
            for (uint32_t i = 0; i < D; ++i) b_out[i] = spectral::simd::f16_to_float(film_b_fp16[i]);
        } else if (film_b_q.dim == D && !film_b_q.payload.empty()) {
            spectral::simd::dequantize_vec_b(film_b_q, b_out);
        } else {
            std::fill_n(b_out, D, 0.0f);
        }
    }

    void encode_film(const float* a_in, const float* b_in, uint32_t D, bool use_fp16, uint8_t qbits) {
        film_a_fp16.clear(); film_b_fp16.clear();
        film_a_q = spectral::simd::QuantVecB{};
        film_b_q = spectral::simd::QuantVecB{};
        if (use_fp16) {
            film_a_fp16.resize(D);
            film_b_fp16.resize(D);
            for (uint32_t i = 0; i < D; ++i) {
                film_a_fp16[i] = spectral::simd::float_to_f16(a_in[i]);
                film_b_fp16[i] = spectral::simd::float_to_f16(b_in[i]);
            }
        } else if (qbits >= 1u) {
            film_a_q = spectral::simd::quantize_vec_b(a_in, D, qbits, spectral::simd::VectorQuantMode::LloydMaxScalar);
            film_b_q = spectral::simd::quantize_vec_b(b_in, D, qbits, spectral::simd::VectorQuantMode::LloydMaxScalar);
        }
    }
};

struct RevDeqGroup {
    ops::SpectralLayerBlock shared_core;
    std::vector<RevDeqStepMod> step_mods; // Length K = steps_per_group
    bool     cayley_enabled = true;
    uint64_t cayley_seed    = 0xC471E72026000001ULL;
    bool     post_ln_mode   = true;

    // NASA SWE-219 fail-closed Lyapunov contraction clamp (gamma <= 0.985f, zero heap allocs)
    uint32_t enforce_lyapunov_contraction_clamp(float max_gamma = kLyapunovClampGamma) noexcept {
        const float gamma = std::clamp(max_gamma, 0.05f, kLyapunovClampGamma);
        const float ratio_lo = (1.0f - gamma) / (1.0f + gamma);
        const float ratio_hi = (1.0f + gamma) / (1.0f - gamma);
        uint32_t clamped_count = 0u;
        for (auto& m : step_mods) {
            float d_min = 1.0f;
            float d_max = 0.05f;
            if (m.cayley_d_q8.empty()) {
                d_min = 0.25f;
                d_max = 0.25f;
            } else {
                for (uint8_t q : m.cayley_d_q8) {
                    const float d = std::clamp(0.05f + 0.95f * (static_cast<float>(q) / 255.0f), 0.05f, 1.0f);
                    if (d < d_min) d_min = d;
                    if (d > d_max) d_max = d;
                }
            }
            const float omega_min = ratio_lo / d_min;
            const float omega_max = ratio_hi / d_max;
            const float om_cur = spectral::simd::f16_to_float(m.omega_fp16);
            const float rho_cur = cayley_step_spectral_radius(om_cur, m.cayley_d_q8);
            if (!std::isfinite(om_cur) || om_cur <= 0.0f || rho_cur > gamma) {
                float om_safe = om_cur;
                if (!std::isfinite(om_safe) || om_safe < omega_min) {
                    om_safe = omega_min * 1.005f;
                } else if (om_safe > omega_max) {
                    om_safe = omega_max * 0.995f;
                }
                m.omega_fp16 = spectral::simd::float_to_f16(om_safe);
                const float om_q = spectral::simd::f16_to_float(m.omega_fp16);
                if (!std::isfinite(om_q) || cayley_step_spectral_radius(om_q, m.cayley_d_q8) > gamma) {
                    const float om_mid = std::min(omega_max * 0.99f, std::max(omega_min * 1.02f, 0.12f));
                    m.omega_fp16 = spectral::simd::float_to_f16(om_mid);
                }
                ++clamped_count;
            }
        }
        return clamped_count;
    }

    // NASA SWE-219 Lyapunov Contraction Certificate: verifies spectral_radius < 0.995 on every step (0 allocs)
    bool verify_lyapunov_contraction_margin(
        float* out_max_spectral_radius = nullptr,
        float max_allowed_radius = kLyapunovMaxSpectralRadius) const noexcept
    {
        if (!cayley_enabled || step_mods.empty()) {
            if (out_max_spectral_radius) *out_max_spectral_radius = 1.0f;
            return false;
        }
        float max_rho = 0.0f;
        for (const auto& m : step_mods) {
            const float om = spectral::simd::f16_to_float(m.omega_fp16);
            const float rho = cayley_step_spectral_radius(om, m.cayley_d_q8);
            if (!std::isfinite(rho)) {
                if (out_max_spectral_radius) *out_max_spectral_radius = 1.0f;
                return false;
            }
            if (rho > max_rho) max_rho = rho;
        }
        if (out_max_spectral_radius) *out_max_spectral_radius = max_rho;
        return max_rho < max_allowed_radius;
    }

    // Evaluate shared_core Transformer block F_core(u) -> out [D] (0 heap allocs when arena has room)
    void eval_shared_core_single(
        const float* __restrict u, float* __restrict out,
        bool use_avx2, AlignedBumpArena* arena = nullptr) const
    {
        const uint32_t D = shared_core.hidden_dim;
        const uint32_t F = shared_core.ffn_dim;
        const uint32_t qkv_r = shared_core.attn_qkv.rows();
        const uint32_t qkv_sz = std::max(qkv_r, D);

        size_t saved_mark = 0u;
        float* qkv_buf = nullptr;
        float* o_buf   = nullptr;
        float* g_buf   = nullptr;
        float* u_buf   = nullptr;
        float* d_buf   = nullptr;
        float* x1      = nullptr;
        std::vector<float> fallback_buf;
        if (arena) {
            saved_mark = arena->mark();
            qkv_buf = arena->alloc<float>(qkv_sz, kAvx2Align);
            o_buf   = arena->alloc<float>(D, kAvx2Align);
            g_buf   = arena->alloc<float>(F, kAvx2Align);
            u_buf   = arena->alloc<float>(F, kAvx2Align);
            d_buf   = arena->alloc<float>(D, kAvx2Align);
            x1      = arena->alloc<float>(D, kAvx2Align);
            if (!qkv_buf || !o_buf || !g_buf || !u_buf || !d_buf || !x1) {
                arena->rewind(saved_mark);
                qkv_buf = nullptr;
            }
        }
        if (!qkv_buf) {
            fallback_buf.assign(static_cast<size_t>(qkv_sz) + 3u * D + 2u * F, 0.0f);
            float* p = fallback_buf.data();
            qkv_buf = p; p += qkv_sz;
            o_buf   = p; p += D;
            g_buf   = p; p += F;
            u_buf   = p; p += F;
            d_buf   = p; p += D;
            x1      = p;
        } else {
            std::memset(qkv_buf, 0, static_cast<size_t>(qkv_sz) * sizeof(float));
            std::memset(o_buf,   0, static_cast<size_t>(D) * sizeof(float));
            std::memset(g_buf,   0, static_cast<size_t>(F) * sizeof(float));
            std::memset(u_buf,   0, static_cast<size_t>(F) * sizeof(float));
            std::memset(d_buf,   0, static_cast<size_t>(D) * sizeof(float));
        }

        if (use_avx2) {
            if (qkv_r > 0u) shared_core.attn_qkv.forward(u, qkv_buf, arena);
            const float* v_ptr = (qkv_r >= 3u * D) ? (qkv_buf + 2u * D) : qkv_buf;
            shared_core.attn_o.forward(v_ptr, o_buf, arena);
            uint32_t i = 0;
            for (; i + 8u <= D; i += 8u) {
                _mm256_storeu_ps(x1 + i, _mm256_add_ps(_mm256_loadu_ps(u + i), _mm256_loadu_ps(o_buf + i)));
            }
            for (; i < D; ++i) x1[i] = u[i] + o_buf[i];
        } else {
            if (qkv_r > 0u) shared_core.attn_qkv.forward_scalar(u, qkv_buf);
            const float* v_ptr = (qkv_r >= 3u * D) ? (qkv_buf + 2u * D) : qkv_buf;
            shared_core.attn_o.forward_scalar(v_ptr, o_buf);
            for (uint32_t i = 0; i < D; ++i) x1[i] = u[i] + o_buf[i];
        }

        if (!shared_core.ln1_w.empty()) {
            if (use_avx2) {
                detail::layernorm_f32_avx2(x1, D, shared_core.ln1_w.data(),
                                           shared_core.ln1_b.empty() ? nullptr : shared_core.ln1_b.data(),
                                           shared_core.rms_eps, shared_core.is_rmsnorm);
            } else {
                detail::layernorm_f32_scalar(x1, D, shared_core.ln1_w.data(),
                                             shared_core.ln1_b.empty() ? nullptr : shared_core.ln1_b.data(),
                                             shared_core.rms_eps, shared_core.is_rmsnorm);
            }
        }

        if (use_avx2) {
            shared_core.ffn_gate.forward(x1, g_buf, arena);
            shared_core.ffn_up.forward(x1, u_buf, arena);
        } else {
            shared_core.ffn_gate.forward_scalar(x1, g_buf);
            shared_core.ffn_up.forward_scalar(x1, u_buf);
        }
        for (uint32_t i = 0; i < F; ++i) {
            float g = g_buf[i];
            float up = u_buf[i];
            if (shared_core.swiglu_limit > 0.0f) {
                g = std::min(g, shared_core.swiglu_limit);
                up = std::clamp(up, -shared_core.swiglu_limit, shared_core.swiglu_limit);
            }
            g_buf[i] = (g / (1.0f + std::exp(-g))) * up;
        }
        if (use_avx2) {
            shared_core.ffn_down.forward(g_buf, d_buf, arena);
            uint32_t i = 0;
            for (; i + 8u <= D; i += 8u) {
                _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(x1 + i), _mm256_loadu_ps(d_buf + i)));
            }
            for (; i < D; ++i) out[i] = x1[i] + d_buf[i];
        } else {
            shared_core.ffn_down.forward_scalar(g_buf, d_buf);
            for (uint32_t i = 0; i < D; ++i) out[i] = x1[i] + d_buf[i];
        }

        if (!shared_core.ln2_w.empty()) {
            if (use_avx2) {
                detail::layernorm_f32_avx2(out, D, shared_core.ln2_w.data(),
                                           shared_core.ln2_b.empty() ? nullptr : shared_core.ln2_b.data(),
                                           shared_core.rms_eps, shared_core.is_rmsnorm);
            } else {
                detail::layernorm_f32_scalar(out, D, shared_core.ln2_w.data(),
                                             shared_core.ln2_b.empty() ? nullptr : shared_core.ln2_b.data(),
                                             shared_core.rms_eps, shared_core.is_rmsnorm);
            }
        }
        if (arena && fallback_buf.empty()) arena->rewind(saved_mark);
    }

    // Evaluate G_k(u; x_in) = C_{omega_k}( film_a * (F_core(u) - u) + film_b + stars_k(u) + x_in )
    void eval_step_map_single(
        uint32_t step_idx, const float* __restrict u, const float* __restrict x_in, float* __restrict g_out,
        bool use_avx2, AlignedBumpArena* arena = nullptr) const
    {
        const uint32_t D = shared_core.hidden_dim;
        const auto& mod = step_mods[step_idx];

        size_t saved_mark = 0u;
        float* f_core = nullptr;
        float* fa     = nullptr;
        float* fb     = nullptr;
        float* st_buf = nullptr;
        float* d_full = nullptr;
        std::vector<float> fallback_buf;
        if (arena) {
            saved_mark = arena->mark();
            f_core = arena->alloc<float>(D, kAvx2Align);
            fa     = arena->alloc<float>(D, kAvx2Align);
            fb     = arena->alloc<float>(D, kAvx2Align);
            st_buf = arena->alloc<float>(D, kAvx2Align);
            d_full = arena->alloc<float>(D, kAvx2Align);
            if (!f_core || !fa || !fb || !st_buf || !d_full) {
                arena->rewind(saved_mark);
                f_core = nullptr;
            }
        }
        if (!f_core) {
            fallback_buf.resize(static_cast<size_t>(5u) * D);
            f_core = fallback_buf.data();
            fa     = f_core + D;
            fb     = fa + D;
            st_buf = fb + D;
            d_full = st_buf + D;
        }

        eval_shared_core_single(u, f_core, use_avx2, arena);
        mod.decode_film(D, fa, fb);

        if (use_avx2) {
            uint32_t i = 0;
            for (; i + 8u <= D; i += 8u) {
                const __m256 vdelta = _mm256_sub_ps(_mm256_loadu_ps(f_core + i), _mm256_loadu_ps(u + i));
                const __m256 vbx    = _mm256_add_ps(_mm256_loadu_ps(fb + i), _mm256_loadu_ps(x_in + i));
                _mm256_storeu_ps(g_out + i, _mm256_fmadd_ps(_mm256_loadu_ps(fa + i), vdelta, vbx));
            }
            for (; i < D; ++i) g_out[i] = fa[i] * (f_core[i] - u[i]) + fb[i] + x_in[i];
        } else {
            for (uint32_t i = 0; i < D; ++i) {
                const float delta = f_core[i] - u[i];
                g_out[i] = fa[i] * delta + fb[i] + x_in[i];
            }
        }
        if (mod.stars_kind == 1u) {
            if (use_avx2) {
                mod.stars_qaw_cached.gemv_avx2(u, st_buf, arena);
                uint32_t i = 0;
                for (; i + 8u <= D; i += 8u) {
                    _mm256_storeu_ps(g_out + i, _mm256_add_ps(_mm256_loadu_ps(g_out + i), _mm256_loadu_ps(st_buf + i)));
                }
                for (; i < D; ++i) g_out[i] += st_buf[i];
            } else {
                mod.stars_qaw_cached.gemv_scalar(u, st_buf);
                for (uint32_t i = 0; i < D; ++i) g_out[i] += st_buf[i];
            }
        } else if (mod.stars_kind == 2u) {
            mod.stars_syn_cached.add_forward(u, g_out, use_avx2, st_buf);
        }

        if (cayley_enabled) {
            const float omega = spectral::simd::f16_to_float(mod.omega_fp16);
            if (omega > 0.0f) {
                expand_cayley_bands(mod.cayley_d_q8, D, d_full);
                if (use_avx2) apply_cayley_filter_avx2(g_out, D, step_idx, cayley_seed, omega, d_full);
                else          apply_cayley_filter_scalar(g_out, D, step_idx, cayley_seed, omega, d_full);
            }
        }
        if (arena && fallback_buf.empty()) arena->rewind(saved_mark);
    }

    // Forward group returning y_out = 0.5 * (y_K + z_K), optionally saving (y_K, z_K) for exact inversion
    void forward_group(
        const float* x_in, float* y_out, uint32_t num_tokens, AlignedBumpArena& arena,
        bool use_avx2 = true,
        std::vector<float>* opt_yK_out = nullptr,
        std::vector<float>* opt_zK_out = nullptr) const
    {
        const uint32_t D = shared_core.hidden_dim;
        const uint32_t K = static_cast<uint32_t>(step_mods.size());
        if (D == 0 || num_tokens == 0 || !x_in || !y_out) return;
        if (K == 0u) {
            std::memcpy(y_out, x_in, static_cast<size_t>(num_tokens) * D * sizeof(float));
            return;
        }
        if (opt_yK_out) opt_yK_out->resize(static_cast<size_t>(num_tokens) * D);
        if (opt_zK_out) opt_zK_out->resize(static_cast<size_t>(num_tokens) * D);

        const size_t saved_mark = arena.mark();
        float* y     = arena.alloc<float>(D, kAvx2Align);
        float* z     = arena.alloc<float>(D, kAvx2Align);
        float* g_buf = arena.alloc<float>(D, kAvx2Align);
        std::vector<float> fallback_buf;
        if (!y || !z || !g_buf) {
            arena.rewind(saved_mark);
            fallback_buf.resize(static_cast<size_t>(3u) * D);
            y     = fallback_buf.data();
            z     = y + D;
            g_buf = z + D;
        }

        const __m256 vhalf = _mm256_set1_ps(0.5f);
        for (uint32_t t = 0; t < num_tokens; ++t) {
            const float* xt = x_in + static_cast<size_t>(t) * D;
            std::memcpy(y, xt, D * sizeof(float));
            std::memcpy(z, xt, D * sizeof(float));

            for (uint32_t k = 0; k < K; ++k) {
                const float beta = std::clamp(spectral::simd::f16_to_float(step_mods[k].beta_fp16), 0.05f, 0.25f);
                eval_step_map_single(k, z, xt, g_buf, use_avx2, &arena);
                if (use_avx2) rlt_blend_avx2(y, g_buf, beta, D);
                else {
                    for (uint32_t i = 0; i < D; ++i) y[i] = (1.0f - beta) * y[i] + beta * g_buf[i];
                }

                eval_step_map_single(k, y, xt, g_buf, use_avx2, &arena);
                if (use_avx2) rlt_blend_avx2(z, g_buf, beta, D);
                else {
                    for (uint32_t i = 0; i < D; ++i) z[i] = (1.0f - beta) * z[i] + beta * g_buf[i];
                }
            }

            if (opt_yK_out) std::memcpy(opt_yK_out->data() + static_cast<size_t>(t) * D, y, D * sizeof(float));
            if (opt_zK_out) std::memcpy(opt_zK_out->data() + static_cast<size_t>(t) * D, z, D * sizeof(float));

            float* yt = y_out + static_cast<size_t>(t) * D;
            if (use_avx2) {
                uint32_t i = 0;
                for (; i + 8u <= D; i += 8u) {
                    _mm256_storeu_ps(yt + i, _mm256_mul_ps(vhalf, _mm256_add_ps(_mm256_loadu_ps(y + i), _mm256_loadu_ps(z + i))));
                }
                for (; i < D; ++i) yt[i] = 0.5f * (y[i] + z[i]);
            } else {
                for (uint32_t i = 0; i < D; ++i) yt[i] = 0.5f * (y[i] + z[i]);
            }
        }
        if (fallback_buf.empty()) arena.rewind(saved_mark);
    }

    // Exact algebraic inverse: recovers (y_0, z_0) from (y_K, z_K, x_in) with O(1) memory!
    void invert_group(
        const float* x_in, const float* y_K, const float* z_K,
        float* y0_out, float* z0_out, uint32_t num_tokens, AlignedBumpArena& arena,
        bool use_avx2 = true) const
    {
        const uint32_t D = shared_core.hidden_dim;
        const uint32_t K = static_cast<uint32_t>(step_mods.size());
        if (D == 0 || num_tokens == 0) return;

        const size_t saved_mark = arena.mark();
        float* y     = arena.alloc<float>(D, kAvx2Align);
        float* z     = arena.alloc<float>(D, kAvx2Align);
        float* g_buf = arena.alloc<float>(D, kAvx2Align);
        std::vector<float> fallback_buf;
        if (!y || !z || !g_buf) {
            arena.rewind(saved_mark);
            fallback_buf.resize(static_cast<size_t>(3u) * D);
            y     = fallback_buf.data();
            z     = y + D;
            g_buf = z + D;
        }

        for (uint32_t t = 0; t < num_tokens; ++t) {
            const float* xt = x_in + static_cast<size_t>(t) * D;
            std::memcpy(y, y_K + static_cast<size_t>(t) * D, D * sizeof(float));
            std::memcpy(z, z_K + static_cast<size_t>(t) * D, D * sizeof(float));

            for (uint32_t k = K; k-- > 0u; ) {
                const float beta = std::clamp(spectral::simd::f16_to_float(step_mods[k].beta_fp16), 0.05f, 0.25f);
                // Invert z_{k+1} = (1-beta)*z_k + beta*G_k(y_{k+1}, x)
                eval_step_map_single(k, y, xt, g_buf, use_avx2, &arena);
                if (use_avx2) rlt_unblend_avx2(z, z, g_buf, beta, D);
                else {
                    const float inv = 1.0f / (1.0f - beta);
                    for (uint32_t i = 0; i < D; ++i) z[i] = (z[i] - beta * g_buf[i]) * inv;
                }

                // Invert y_{k+1} = (1-beta)*y_k + beta*G_k(z_k, x)
                eval_step_map_single(k, z, xt, g_buf, use_avx2, &arena);
                if (use_avx2) rlt_unblend_avx2(y, y, g_buf, beta, D);
                else {
                    const float inv = 1.0f / (1.0f - beta);
                    for (uint32_t i = 0; i < D; ++i) y[i] = (y[i] - beta * g_buf[i]) * inv;
                }
            }
            if (y0_out) std::memcpy(y0_out + static_cast<size_t>(t) * D, y, D * sizeof(float));
            if (z0_out) std::memcpy(z0_out + static_cast<size_t>(t) * D, z, D * sizeof(float));
        }
        if (fallback_buf.empty()) arena.rewind(saved_mark);
    }

    // O(1)-activation-memory reversible CPU AdamW distillation optimizing step params & core alphas
    void fit_distill_cpu(
        const float* x_in_calib,
        const float* y_ref_out,
        uint32_t num_tokens,
        uint32_t max_epochs,
        kernels::CCXThreadPool& pool,
        float lr_init = 2.5e-2f,
        float lr_min = 1.0e-3f)
    {
        const uint32_t D = shared_core.hidden_dim;
        const uint32_t F = shared_core.ffn_dim;
        const uint32_t K = static_cast<uint32_t>(step_mods.size());
        if (!x_in_calib || !y_ref_out || num_tokens < 2u || D == 0 || K == 0 || max_epochs == 0) return;

        // 80/20 fit/val split inside calibration tokens (never touches held-out X_test!)
        const uint32_t T_fit = (num_tokens >= 5u) ? ((num_tokens * 4u) / 5u) : (num_tokens - 1u);
        const uint32_t T_val = num_tokens - T_fit;
        const float* X_fit = x_in_calib;
        const float* Y_fit = y_ref_out;
        const float* X_val = x_in_calib + static_cast<size_t>(T_fit) * D;
        const float* Y_val = y_ref_out  + static_cast<size_t>(T_fit) * D;

        // Materialize shared_core matrices once in FP32 for rapid reversible CPU backprop
        const auto W_qkv = shared_core.attn_qkv.dequantize_matrix();
        const uint32_t qkv_r = shared_core.attn_qkv.rows();
        const float* W_v = (qkv_r >= 3u * D) ? (W_qkv.data() + static_cast<size_t>(2u * D) * D) : W_qkv.data();
        const auto W_o   = shared_core.attn_o.dequantize_matrix();
        const auto W_g   = shared_core.ffn_gate.dequantize_matrix();
        const auto W_u   = shared_core.ffn_up.dequantize_matrix();
        const auto W_d   = shared_core.ffn_down.dequantize_matrix();

        // Continuous parameter state (beta_logit, omega_log, film_a, film_b, step_stars_alpha)
        std::vector<float> u_beta(K, 0.0f), u_omega(K, 0.0f);
        std::vector<std::vector<float>> fa(K, std::vector<float>(D, 1.0f));
        std::vector<std::vector<float>> fb(K, std::vector<float>(D, 0.0f));
        std::vector<std::vector<float>> stars_a(K);
        std::vector<std::vector<float>> stars_U(K), stars_V(K);
        std::vector<std::vector<float>> d_full(K, std::vector<float>(D, 0.25f));

        const bool film_fp16_mode = !step_mods[0].film_a_fp16.empty();
        const uint8_t film_qbits = step_mods[0].film_a_q.dim ? step_mods[0].film_a_q.bits : 0u;

        for (uint32_t k = 0; k < K; ++k) {
            const float b0 = std::clamp(spectral::simd::f16_to_float(step_mods[k].beta_fp16), 0.07f, 0.24f);
            const float pb = std::clamp((b0 - 0.05f) / 0.20f, 0.02f, 0.98f);
            u_beta[k] = std::log(pb / (1.0f - pb));
            const float om0 = std::max(0.01f, spectral::simd::f16_to_float(step_mods[k].omega_fp16));
            u_omega[k] = std::log(om0);
            step_mods[k].decode_film(D, fa[k].data(), fb[k].data());
            expand_cayley_bands(step_mods[k].cayley_d_q8, D, d_full[k].data());

            if (step_mods[k].stars_kind == 1u) {
                const auto& q = step_mods[k].stars_qaw_cached;
                const uint16_t rk = q.rank();
                stars_a[k].resize(rk);
                stars_U[k].resize(static_cast<size_t>(rk) * D);
                stars_V[k].resize(static_cast<size_t>(rk) * D);
                const ops::OrthogonalTransformSpec qL{static_cast<ops::OrthogonalBackend>(q.header.ortho_left), q.header.seed_left, D, {}};
                const ops::OrthogonalTransformSpec qR{static_cast<ops::OrthogonalBackend>(q.header.ortho_right), q.header.seed_right, D, {}};
                std::vector<float> scr(D);
                for (uint16_t j = 0; j < rk; ++j) {
                    stars_a[k][j] = spectral::simd::f16_to_float(q.alpha_fp16[j]);
                    float* uj = stars_U[k].data() + static_cast<size_t>(j) * D;
                    float* vj = stars_V[k].data() + static_cast<size_t>(j) * D;
                    spectral::simd::dequantize_vec_b(q.U_vecs[j], uj);
                    spectral::simd::dequantize_vec_b(q.V_vecs[j], vj);
                    ops::apply_orthogonal_transpose(qL, uj, scr.data());
                    ops::apply_orthogonal_transpose(qR, vj, scr.data());
                }
            } else if (step_mods[k].stars_kind == 2u) {
                const auto& s = step_mods[k].stars_syn_cached;
                const uint16_t rk = s.rank;
                stars_a[k].resize(rk);
                stars_U[k].resize(static_cast<size_t>(rk) * D);
                stars_V[k].resize(static_cast<size_t>(rk) * D);
                for (uint16_t j = 0; j < rk; ++j) {
                    stars_a[k][j] = spectral::simd::f16_to_float(s.alpha_fp16[j]);
                    const float us = spectral::simd::f16_to_float(s.u_scales_fp16[j]);
                    const float vs = spectral::simd::f16_to_float(s.v_scales_fp16[j]);
                    float* uj = stars_U[k].data() + static_cast<size_t>(j) * D;
                    float* vj = stars_V[k].data() + static_cast<size_t>(j) * D;
                    if (s.mode == 1u) {
                        kernels::decode_hadamard32_vec_avx2(s.u_codes.data() + j * s.stride, D, us, uj);
                        kernels::decode_hadamard32_vec_avx2(s.v_codes.data() + j * s.stride, D, vs, vj);
                    } else {
                        kernels::decode_golay24_vec_avx2(s.u_codes.data() + j * s.stride, D, us, uj);
                        kernels::decode_golay24_vec_avx2(s.v_codes.data() + j * s.stride, D, vs, vj);
                    }
                }
            }
        }

        // Helper: 4-row blocked AVX2 matvec y = W * x (4x fewer loads of x)
        auto matvec_4row_avx2 = [](const float* __restrict W, uint32_t M, uint32_t N,
                                   const float* __restrict x, float* __restrict y) noexcept {
            uint32_t r = 0;
            for (; r + 4u <= M; r += 4u) {
                const float* w0 = W + static_cast<size_t>(r + 0u) * N;
                const float* w1 = W + static_cast<size_t>(r + 1u) * N;
                const float* w2 = W + static_cast<size_t>(r + 2u) * N;
                const float* w3 = W + static_cast<size_t>(r + 3u) * N;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                uint32_t c = 0;
                for (; c + 8u <= N; c += 8u) {
                    const __m256 vx = _mm256_loadu_ps(x + c);
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), vx, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), vx, a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), vx, a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), vx, a3);
                }
                float s0 = spectral::simd::hsum256_ps(a0);
                float s1 = spectral::simd::hsum256_ps(a1);
                float s2 = spectral::simd::hsum256_ps(a2);
                float s3 = spectral::simd::hsum256_ps(a3);
                for (; c < N; ++c) {
                    const float xv = x[c];
                    s0 += w0[c] * xv; s1 += w1[c] * xv; s2 += w2[c] * xv; s3 += w3[c] * xv;
                }
                y[r + 0u] = s0; y[r + 1u] = s1; y[r + 2u] = s2; y[r + 3u] = s3;
            }
            for (; r < M; ++r) {
                y[r] = spectral::simd::dot_f32_avx2(W + static_cast<size_t>(r) * N, x, N);
            }
        };

        // Helper: fast block eval on materialized core + step params (zero inner heap allocs)
        struct EvalScratch {
            std::vector<float> v, o, x1, g, up, d_out, f_core;
            void ensure(uint32_t D_dim, uint32_t F_dim) {
                if (v.size() < D_dim) {
                    v.resize(D_dim); o.resize(D_dim); x1.resize(D_dim);
                    d_out.resize(D_dim); f_core.resize(D_dim);
                }
                if (g.size() < F_dim) { g.resize(F_dim); up.resize(F_dim); }
            }
        };
        auto eval_G = [&](uint32_t k, const float* u, const float* x_in, float* g_out,
                          EvalScratch& scr,
                          std::vector<float>* opt_delta_out = nullptr,
                          std::vector<float>* opt_pre_cayley_out = nullptr,
                          std::vector<float>* opt_stars_p_out = nullptr)
        {
            scr.ensure(D, F);
            float* v = scr.v.data(); float* o = scr.o.data(); float* x1 = scr.x1.data();
            float* g = scr.g.data(); float* up = scr.up.data();
            float* d_out = scr.d_out.data(); float* f_core = scr.f_core.data();
            matvec_4row_avx2(W_v, D, D, u, v);
            matvec_4row_avx2(W_o.data(), D, D, v, o);
            {
                uint32_t i = 0;
                for (; i + 8u <= D; i += 8u) {
                    _mm256_storeu_ps(x1 + i, _mm256_add_ps(_mm256_loadu_ps(u + i), _mm256_loadu_ps(o + i)));
                }
                for (; i < D; ++i) x1[i] = u[i] + o[i];
            }
            if (!shared_core.ln1_w.empty()) {
                detail::layernorm_f32_avx2(x1, D, shared_core.ln1_w.data(),
                                           shared_core.ln1_b.empty() ? nullptr : shared_core.ln1_b.data(),
                                           shared_core.rms_eps, shared_core.is_rmsnorm);
            }
            matvec_4row_avx2(W_g.data(), F, D, x1, g);
            matvec_4row_avx2(W_u.data(), F, D, x1, up);
            for (uint32_t i = 0; i < F; ++i) {
                float gv = g[i], uv = up[i];
                if (shared_core.swiglu_limit > 0.0f) {
                    gv = std::min(gv, shared_core.swiglu_limit);
                    uv = std::clamp(uv, -shared_core.swiglu_limit, shared_core.swiglu_limit);
                }
                g[i] = (gv / (1.0f + std::exp(-gv))) * uv;
            }
            matvec_4row_avx2(W_d.data(), D, F, g, d_out);
            {
                uint32_t i = 0;
                for (; i + 8u <= D; i += 8u) {
                    _mm256_storeu_ps(f_core + i, _mm256_add_ps(_mm256_loadu_ps(x1 + i), _mm256_loadu_ps(d_out + i)));
                }
                for (; i < D; ++i) f_core[i] = x1[i] + d_out[i];
            }
            if (!shared_core.ln2_w.empty()) {
                detail::layernorm_f32_avx2(f_core, D, shared_core.ln2_w.data(),
                                           shared_core.ln2_b.empty() ? nullptr : shared_core.ln2_b.data(),
                                           shared_core.rms_eps, shared_core.is_rmsnorm);
            }

            if (opt_delta_out) opt_delta_out->resize(D);
            {
                const float* fak = fa[k].data();
                const float* fbk = fb[k].data();
                float* dl_ptr = opt_delta_out ? opt_delta_out->data() : nullptr;
                uint32_t i = 0;
                for (; i + 8u <= D; i += 8u) {
                    const __m256 vdl = _mm256_sub_ps(_mm256_loadu_ps(f_core + i), _mm256_loadu_ps(u + i));
                    if (dl_ptr) _mm256_storeu_ps(dl_ptr + i, vdl);
                    const __m256 vbx = _mm256_add_ps(_mm256_loadu_ps(fbk + i), _mm256_loadu_ps(x_in + i));
                    _mm256_storeu_ps(g_out + i, _mm256_fmadd_ps(_mm256_loadu_ps(fak + i), vdl, vbx));
                }
                for (; i < D; ++i) {
                    const float dl = f_core[i] - u[i];
                    if (dl_ptr) dl_ptr[i] = dl;
                    g_out[i] = fak[i] * dl + fbk[i] + x_in[i];
                }
            }
            const size_t rk = stars_a[k].size();
            if (opt_stars_p_out) opt_stars_p_out->resize(rk);
            for (size_t j = 0; j < rk; ++j) {
                const float p = spectral::simd::dot_f32_avx2(stars_V[k].data() + j * D, u, D);
                if (opt_stars_p_out) (*opt_stars_p_out)[j] = p;
                const float ck = stars_a[k][j] * p;
                const float* uj = stars_U[k].data() + j * D;
                const __m256 vck = _mm256_set1_ps(ck);
                uint32_t i = 0;
                for (; i + 8u <= D; i += 8u) {
                    _mm256_storeu_ps(g_out + i, _mm256_fmadd_ps(vck, _mm256_loadu_ps(uj + i), _mm256_loadu_ps(g_out + i)));
                }
                for (; i < D; ++i) g_out[i] += ck * uj[i];
            }
            if (opt_pre_cayley_out) {
                opt_pre_cayley_out->assign(g_out, g_out + D);
            }
            if (cayley_enabled) {
                const float omega = std::exp(u_omega[k]);
                apply_cayley_filter_avx2(g_out, D, k, cayley_seed, omega, d_full[k].data());
            }
        };

        auto eval_val_cos = [&]() -> double {
            const uint32_t val_n = std::min<uint32_t>(T_val, 16u);
            if (val_n == 0u) return 0.0;
            std::vector<double> csums(val_n, 0.0);
            pool.parallel_for(val_n, [&](size_t lo, size_t hi, size_t) {
                std::vector<float> y(D), z(D), g(D);
                EvalScratch scr;
                for (size_t t = lo; t < hi; ++t) {
                    const float* xt = X_val + t * D;
                    const float* yt = Y_val + t * D;
                    std::memcpy(y.data(), xt, D * sizeof(float));
                    std::memcpy(z.data(), xt, D * sizeof(float));
                    for (uint32_t k = 0; k < K; ++k) {
                        const float sig = 1.0f / (1.0f + std::exp(-u_beta[k]));
                        const float beta = 0.05f + 0.20f * sig;
                        eval_G(k, z.data(), xt, g.data(), scr);
                        rlt_blend_avx2(y.data(), g.data(), beta, D);
                        eval_G(k, y.data(), xt, g.data(), scr);
                        rlt_blend_avx2(z.data(), g.data(), beta, D);
                    }
                    for (uint32_t i = 0; i < D; ++i) y[i] = 0.5f * (y[i] + z[i]);
                    const double dp = spectral::simd::dot_f32_avx2(y.data(), yt, D);
                    const double n1 = spectral::simd::dot_f32_avx2(y.data(), y.data(), D);
                    const double n2 = spectral::simd::dot_f32_avx2(yt, yt, D);
                    csums[t] = dp / std::sqrt(std::max(n1 * n2, 1e-24));
                }
            });
            double csum = 0.0;
            for (double v : csums) csum += v;
            return csum / static_cast<double>(val_n);
        };

        // AdamW moments
        std::vector<float> m_ub(K, 0), v_ub(K, 0), m_uo(K, 0), v_uo(K, 0);
        std::vector<std::vector<float>> m_fa(K, std::vector<float>(D, 0)), v_fa(K, std::vector<float>(D, 0));
        std::vector<std::vector<float>> m_fb(K, std::vector<float>(D, 0)), v_fb(K, std::vector<float>(D, 0));
        std::vector<std::vector<float>> m_sa(K), v_sa(K);
        for (uint32_t k = 0; k < K; ++k) {
            m_sa[k].assign(stars_a[k].size(), 0.0f);
            v_sa[k].assign(stars_a[k].size(), 0.0f);
        }

        double best_val_cos = eval_val_cos();
        auto best_u_beta = u_beta;
        auto best_u_omega = u_omega;
        auto best_fa = fa;
        auto best_fb = fb;
        auto best_stars_a = stars_a;

        const uint32_t batch_n = std::min(T_fit, 16u);
        for (uint32_t ep = 0; ep < max_epochs; ++ep) {
            const float t_frac = static_cast<float>(ep) / static_cast<float>(std::max(1u, max_epochs - 1u));
            const float lr = lr_min + 0.5f * (lr_init - lr_min) * (1.0f + std::cos(3.1415926535f * t_frac));

            std::vector<float> g_ub(K, 0), g_uo(K, 0);
            std::vector<std::vector<float>> g_fa(K, std::vector<float>(D, 0));
            std::vector<std::vector<float>> g_fb(K, std::vector<float>(D, 0));
            std::vector<std::vector<float>> g_sa(K);
            for (uint32_t k = 0; k < K; ++k) g_sa[k].assign(stars_a[k].size(), 0.0f);

            // Parallelize token gradient accumulation across CCXThreadPool
            const size_t nthr = std::min<size_t>(pool.num_threads(), batch_n);
            std::vector<std::vector<float>> thr_ub(nthr, std::vector<float>(K, 0));
            std::vector<std::vector<float>> thr_uo(nthr, std::vector<float>(K, 0));
            std::vector<std::vector<std::vector<float>>> thr_fa(nthr, std::vector<std::vector<float>>(K, std::vector<float>(D, 0)));
            std::vector<std::vector<std::vector<float>>> thr_fb(nthr, std::vector<std::vector<float>>(K, std::vector<float>(D, 0)));
            std::vector<std::vector<std::vector<float>>> thr_sa(nthr);
            for (size_t th = 0; th < nthr; ++th) {
                thr_sa[th].resize(K);
                for (uint32_t k = 0; k < K; ++k) thr_sa[th][k].assign(stars_a[k].size(), 0.0f);
            }

            const uint32_t t_off = (ep * batch_n) % T_fit;
            pool.parallel_for(batch_n, [&](size_t lo, size_t hi, size_t tid) {
                const size_t th = tid % nthr;
                std::vector<float> y(D), z(D), gz(D), gy(D), dlt(D), pre_c(D), sp;
                std::vector<float> grad_y(D), grad_z(D), grad_g(D), y_out(D);
                EvalScratch scr;

                for (size_t bi = lo; bi < hi; ++bi) {
                    const uint32_t tok = (t_off + static_cast<uint32_t>(bi)) % T_fit;
                    const float* xt = X_fit + static_cast<size_t>(tok) * D;
                    const float* yt = Y_fit + static_cast<size_t>(tok) * D;

                    // Forward storing ONLY (y_K, z_K) — O(1) activation memory!
                    std::memcpy(y.data(), xt, D * sizeof(float));
                    std::memcpy(z.data(), xt, D * sizeof(float));
                    for (uint32_t k = 0; k < K; ++k) {
                        const float beta = 0.05f + 0.20f / (1.0f + std::exp(-u_beta[k]));
                        eval_G(k, z.data(), xt, gz.data(), scr);
                        rlt_blend_avx2(y.data(), gz.data(), beta, D);
                        eval_G(k, y.data(), xt, gy.data(), scr);
                        rlt_blend_avx2(z.data(), gy.data(), beta, D);
                    }

                    // Loss gradient on y_out = 0.5*(y_K + z_K): MSE + Cosine
                    for (uint32_t i = 0; i < D; ++i) y_out[i] = 0.5f * (y[i] + z[i]);
                    const double n1 = std::max(1e-12, static_cast<double>(spectral::simd::dot_f32_avx2(y_out.data(), y_out.data(), D)));
                    const double n2 = std::max(1e-12, static_cast<double>(spectral::simd::dot_f32_avx2(yt, yt, D)));
                    const double dp = spectral::simd::dot_f32_avx2(y_out.data(), yt, D);
                    const double inv_n12 = 1.0 / std::sqrt(n1 * n2);
                    for (uint32_t i = 0; i < D; ++i) {
                        const double g_mse = (y_out[i] - yt[i]) / static_cast<double>(D);
                        const double g_cos = -(yt[i] * inv_n12 - y_out[i] * (dp * inv_n12 / n1));
                        const float g_tot = static_cast<float>(0.5 * (g_mse + g_cos));
                        grad_y[i] = g_tot;
                        grad_z[i] = g_tot;
                    }

                    // Reversible O(1)-memory backward sweep k = K-1 .. 0
                    for (uint32_t k = K; k-- > 0u; ) {
                        const float sig = 1.0f / (1.0f + std::exp(-u_beta[k]));
                        const float beta = 0.05f + 0.20f * sig;
                        const float dbeta_du = 0.20f * sig * (1.0f - sig);

                        // 1. Invert z_{k+1} using y_{k+1} (= current y)
                        eval_G(k, y.data(), xt, gy.data(), scr, &dlt, &pre_c, &sp);
                        rlt_unblend_avx2(z.data(), z.data(), gy.data(), beta, D);

                        // Gradient w.r.t. beta from z_{k+1} = (1-beta)*z_k + beta*gy
                        double db = 0.0;
                        for (uint32_t i = 0; i < D; ++i) db += static_cast<double>(grad_z[i]) * (gy[i] - z[i]);
                        thr_ub[th][k] += static_cast<float>(db) * dbeta_du;

                        // Backprop grad_z through Cayley filter C_{omega_k} onto pre-Cayley g
                        for (uint32_t i = 0; i < D; ++i) grad_g[i] = beta * grad_z[i];
                        if (cayley_enabled) {
                            const float omega = std::exp(u_omega[k]);
                            apply_cayley_filter_avx2(grad_g.data(), D, k, cayley_seed, omega, d_full[k].data());
                            double dom = 0.0;
                            for (uint32_t i = 0; i < D; ++i) dom += static_cast<double>(grad_z[i]) * beta * (gy[i] - pre_c[i]);
                            thr_uo[th][k] += static_cast<float>(dom) * 0.25f;
                        }
                        for (uint32_t i = 0; i < D; ++i) {
                            thr_fa[th][k][i] += grad_g[i] * dlt[i];
                            thr_fb[th][k][i] += grad_g[i];
                            grad_y[i] += -fa[k][i] * grad_g[i];
                        }
                        for (size_t j = 0; j < stars_a[k].size(); ++j) {
                            const float ug = spectral::simd::dot_f32_avx2(stars_U[k].data() + j * D, grad_g.data(), D);
                            thr_sa[th][k][j] += ug * sp[j];
                            const float c_vj = stars_a[k][j] * ug;
                            const float* vj = stars_V[k].data() + j * D;
                            for (uint32_t i = 0; i < D; ++i) grad_y[i] += c_vj * vj[i];
                        }
                        for (uint32_t i = 0; i < D; ++i) grad_z[i] *= (1.0f - beta);

                        // 2. Invert y_{k+1} using recovered z_k (= current z)
                        eval_G(k, z.data(), xt, gz.data(), scr, &dlt, &pre_c, &sp);
                        rlt_unblend_avx2(y.data(), y.data(), gz.data(), beta, D);

                        double db2 = 0.0;
                        for (uint32_t i = 0; i < D; ++i) db2 += static_cast<double>(grad_y[i]) * (gz[i] - y[i]);
                        thr_ub[th][k] += static_cast<float>(db2) * dbeta_du;

                        for (uint32_t i = 0; i < D; ++i) grad_g[i] = beta * grad_y[i];
                        if (cayley_enabled) {
                            const float omega = std::exp(u_omega[k]);
                            apply_cayley_filter_avx2(grad_g.data(), D, k, cayley_seed, omega, d_full[k].data());
                        }
                        for (uint32_t i = 0; i < D; ++i) {
                            thr_fa[th][k][i] += grad_g[i] * dlt[i];
                            thr_fb[th][k][i] += grad_g[i];
                            grad_z[i] += -fa[k][i] * grad_g[i];
                        }
                        for (size_t j = 0; j < stars_a[k].size(); ++j) {
                            const float ug = spectral::simd::dot_f32_avx2(stars_U[k].data() + j * D, grad_g.data(), D);
                            thr_sa[th][k][j] += ug * sp[j];
                            const float c_vj = stars_a[k][j] * ug;
                            const float* vj = stars_V[k].data() + j * D;
                            for (uint32_t i = 0; i < D; ++i) grad_z[i] += c_vj * vj[i];
                        }
                        for (uint32_t i = 0; i < D; ++i) grad_y[i] *= (1.0f - beta);
                    }
                }
            });

            const float inv_b = 1.0f / static_cast<float>(batch_n);
            for (size_t th = 0; th < nthr; ++th) {
                for (uint32_t k = 0; k < K; ++k) {
                    g_ub[k] += thr_ub[th][k] * inv_b;
                    g_uo[k] += thr_uo[th][k] * inv_b;
                    for (uint32_t i = 0; i < D; ++i) {
                        g_fa[k][i] += thr_fa[th][k][i] * inv_b;
                        g_fb[k][i] += thr_fb[th][k][i] * inv_b;
                    }
                    for (size_t j = 0; j < stars_a[k].size(); ++j) {
                        g_sa[k][j] += thr_sa[th][k][j] * inv_b;
                    }
                }
            }

            // AdamW update
            const float b1 = 0.9f, b2 = 0.999f, eps_a = 1e-8f;
            const float bc1 = 1.0f - std::pow(b1, static_cast<float>(ep + 1u));
            const float bc2 = 1.0f - std::pow(b2, static_cast<float>(ep + 1u));
            auto adam_step = [&](float& p, float& m, float& v, float g, float wd) {
                g = std::clamp(g, -2.0f, 2.0f);
                m = b1 * m + (1.0f - b1) * g;
                v = b2 * v + (1.0f - b2) * g * g;
                const float mh = m / bc1, vh = v / bc2;
                p -= lr * (mh / (std::sqrt(vh) + eps_a) + wd * p);
            };
            for (uint32_t k = 0; k < K; ++k) {
                adam_step(u_beta[k],  m_ub[k], v_ub[k], g_ub[k], 1e-3f);
                adam_step(u_omega[k], m_uo[k], v_uo[k], g_uo[k], 1e-3f);
                u_beta[k]  = std::clamp(u_beta[k], -3.0f, 3.0f);
                u_omega[k] = std::clamp(u_omega[k], -4.5f, 0.5f);
                for (uint32_t i = 0; i < D; ++i) {
                    adam_step(fa[k][i], m_fa[k][i], v_fa[k][i], g_fa[k][i], 1e-4f);
                    adam_step(fb[k][i], m_fb[k][i], v_fb[k][i], g_fb[k][i], 1e-4f);
                    fa[k][i] = std::clamp(fa[k][i], -4.0f, 4.0f);
                    fb[k][i] = std::clamp(fb[k][i], -4.0f, 4.0f);
                }
                for (size_t j = 0; j < stars_a[k].size(); ++j) {
                    adam_step(stars_a[k][j], m_sa[k][j], v_sa[k][j], g_sa[k][j], 1e-4f);
                }
            }

            const double vc = eval_val_cos();
            if (vc > best_val_cos) {
                best_val_cos = vc;
                best_u_beta = u_beta;
                best_u_omega = u_omega;
                best_fa = fa;
                best_fb = fb;
                best_stars_a = stars_a;
            }
        }

        // Commit best held-out validation parameters back to quantized wire representation
        for (uint32_t k = 0; k < K; ++k) {
            const float beta = 0.05f + 0.20f / (1.0f + std::exp(-best_u_beta[k]));
            step_mods[k].beta_fp16  = spectral::simd::float_to_f16(beta);
            step_mods[k].omega_fp16 = spectral::simd::float_to_f16(std::exp(best_u_omega[k]));
            step_mods[k].encode_film(best_fa[k].data(), best_fb[k].data(), D, film_fp16_mode, film_qbits);
            if (step_mods[k].stars_kind == 1u) {
                auto& q = step_mods[k].stars_qaw_cached;
                for (size_t j = 0; j < best_stars_a[k].size() && j < q.alpha_fp16.size(); ++j) {
                    q.alpha_fp16[j] = spectral::simd::float_to_f16(best_stars_a[k][j]);
                }
                step_mods[k].stars_qaw1 = q.serialize();
            } else if (step_mods[k].stars_kind == 2u) {
                auto& s = step_mods[k].stars_syn_cached;
                for (size_t j = 0; j < best_stars_a[k].size() && j < s.alpha_fp16.size(); ++j) {
                    s.alpha_fp16[j] = spectral::simd::float_to_f16(best_stars_a[k][j]);
                }
                step_mods[k].stars_qaw1 = s.serialize();
            }
        }
        if (cayley_enabled) {
            (void)enforce_lyapunov_contraction_clamp(kLyapunovClampGamma);
        }
    }
};

// ============================================================================
// 5. RevDeqModel: Full Multi-Group Wire Container, Compressor & Inference
// ============================================================================
struct RevDeqModel {
    RevDeqWireHeader header{};
    std::vector<RevDeqGroup> groups;
    CodecByteReceipt byte_receipt{};

    static constexpr uint32_t kFlagsPostLn = 1u << 0;

    // NASA SWE-219 Lyapunov Contraction Certificate across all RevDeqGroup Cayley cores (0 allocs)
    LyapunovContractionCertificate verify_lyapunov_contraction_margin(
        float max_allowed_radius = kLyapunovMaxSpectralRadius) const noexcept
    {
        LyapunovContractionCertificate cert{};
        cert.max_allowed_radius = max_allowed_radius;
        if (groups.empty()) {
            cert.passed = false;
            cert.max_spectral_radius = 1.0f;
            cert.margin_to_limit = max_allowed_radius - 1.0f;
            return cert;
        }
        bool all_pass = true;
        float global_max_rho = 0.0f;
        for (const auto& g : groups) {
            float g_rho = 1.0f;
            const bool ok = g.verify_lyapunov_contraction_margin(&g_rho, max_allowed_radius);
            all_pass = all_pass && ok;
            if (g_rho > global_max_rho) global_max_rho = g_rho;
            cert.steps_checked += static_cast<uint32_t>(g.step_mods.size());
        }
        cert.max_spectral_radius = global_max_rho;
        cert.margin_to_limit     = max_allowed_radius - global_max_rho;
        cert.passed              = all_pass && (global_max_rho < max_allowed_radius);
        return cert;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        RevDeqWireHeader hdr = header;
        std::memcpy(hdr.magic, "RDEQ", 4u);
        hdr.version = 1u;
        hdr.num_groups = static_cast<uint8_t>(groups.size());

        ops::detail::append_bytes(out, &hdr, sizeof(hdr));

        auto emit_blob = [&](const std::vector<uint8_t>& blob) {
            ops::detail::append_u32(out, static_cast<uint32_t>(blob.size()));
            ops::detail::append_bytes(out, blob.data(), blob.size());
        };
        auto emit_op = [&](const ops::SpectralLinearOp& op) {
            if (std::holds_alternative<ops::QawLinearOp>(op.impl)) {
                emit_blob(std::get<ops::QawLinearOp>(op.impl).serialize());
            } else if (std::holds_alternative<ops::CodecDispatchDescriptorOp>(op.impl)) {
                emit_blob(std::get<ops::CodecDispatchDescriptorOp>(op.impl).wire_bytes);
            } else {
                emit_blob({});
            }
        };
        auto emit_f16_vec = [&](const std::vector<float>& v) {
            ops::detail::append_u32(out, static_cast<uint32_t>(v.size()));
            for (float x : v) ops::detail::append_u16(out, spectral::simd::float_to_f16(x));
        };
        auto emit_qv = [&](const spectral::simd::QuantVecB& qv) {
            ops::detail::append_u32(out, qv.dim);
            if (qv.dim == 0 || qv.payload.empty()) return;
            ops::detail::append_u16(out, qv.scale_fp16);
            const uint8_t bcode = static_cast<uint8_t>((std::clamp<uint8_t>(qv.bits, 1u, 4u) - 1u) & 0x03u);
            const uint8_t mcode = static_cast<uint8_t>(static_cast<uint8_t>(qv.mode) & 0x03u);
            const uint8_t meta = static_cast<uint8_t>(bcode | (mcode << 2u) | ((qv.rans_compressed ? 1u : 0u) << 4u));
            ops::detail::append_u8(out, meta);
            ops::detail::append_u32(out, static_cast<uint32_t>(qv.payload.size()));
            ops::detail::append_bytes(out, qv.payload.data(), qv.payload.size());
        };

        for (const auto& g : groups) {
            const uint8_t k_steps = static_cast<uint8_t>(g.step_mods.size());
            ops::detail::append_u8(out, k_steps);
            ops::detail::append_u8(out, g.shared_core.is_rmsnorm ? 1u : 0u);
            ops::detail::append_u16(out, spectral::simd::float_to_f16(g.shared_core.swiglu_limit));
            ops::detail::append_u32(out, static_cast<uint32_t>(g.shared_core.attn_qkv.rows()));

            emit_op(g.shared_core.attn_qkv);
            emit_op(g.shared_core.attn_o);
            emit_op(g.shared_core.ffn_gate);
            emit_op(g.shared_core.ffn_up);
            emit_op(g.shared_core.ffn_down);

            emit_f16_vec(g.shared_core.ln1_w);
            emit_f16_vec(g.shared_core.ln1_b);
            emit_f16_vec(g.shared_core.ln2_w);
            emit_f16_vec(g.shared_core.ln2_b);

            for (const auto& m : g.step_mods) {
                ops::detail::append_u16(out, m.beta_fp16);
                ops::detail::append_u16(out, m.omega_fp16);
                ops::detail::append_u8(out, static_cast<uint8_t>(m.cayley_d_q8.size()));
                ops::detail::append_bytes(out, m.cayley_d_q8.data(), m.cayley_d_q8.size());

                const uint8_t film_flags =
                    (!m.film_a_fp16.empty() ? 1u : 0u) |
                    (!m.film_b_fp16.empty() ? 2u : 0u) |
                    (m.film_a_q.dim > 0 ? 4u : 0u) |
                    (m.film_b_q.dim > 0 ? 8u : 0u);
                ops::detail::append_u8(out, film_flags);
                if (film_flags & 1u) {
                    ops::detail::append_u32(out, static_cast<uint32_t>(m.film_a_fp16.size()));
                    for (uint16_t x : m.film_a_fp16) ops::detail::append_u16(out, x);
                }
                if (film_flags & 2u) {
                    ops::detail::append_u32(out, static_cast<uint32_t>(m.film_b_fp16.size()));
                    for (uint16_t x : m.film_b_fp16) ops::detail::append_u16(out, x);
                }
                if (film_flags & 4u) emit_qv(m.film_a_q);
                if (film_flags & 8u) emit_qv(m.film_b_q);
                emit_blob(m.stars_qaw1);
            }
        }

        const uint32_t crc = ops::qaw_crc32c(out.data(), out.size());
        ops::detail::append_u32(out, crc);
        return out;
    }

    bool deserialize(const uint8_t* data, size_t nbytes, uint64_t raw_fp16_bytes = 0) {
        *this = RevDeqModel{};
        if (!data || nbytes < sizeof(RevDeqWireHeader) + 4u) return false;

        uint32_t stored_crc = 0;
        std::memcpy(&stored_crc, data + nbytes - 4u, 4u);
        if (ops::qaw_crc32c(data, nbytes - 4u) != stored_crc) return false;

        std::memcpy(&header, data, sizeof(RevDeqWireHeader));
        if (std::memcmp(header.magic, "RDEQ", 4u) != 0 || header.version != 1u) return false;
        if (header.num_groups == 0 || header.hidden_dim == 0 || header.ffn_dim == 0) return false;

        const size_t body_end = nbytes - 4u;
        size_t off = sizeof(RevDeqWireHeader);
        const uint32_t D = header.hidden_dim;
        const uint32_t F = header.ffn_dim;

        auto read_blob = [&](std::vector<uint8_t>& blob) -> bool {
            uint32_t len = 0;
            if (!ops::detail::read_u32_checked(data, body_end, off, len)) return false;
            if (off + len > body_end) return false;
            blob.assign(data + off, data + off + len);
            off += len;
            return true;
        };
        auto read_op = [&](uint32_t rows, uint32_t cols, ops::SpectralLinearOp& op_out) -> bool {
            std::vector<uint8_t> blob;
            if (!read_blob(blob)) return false;
            if (blob.empty()) {
                op_out = ops::SpectralLinearOp{};
                return true;
            }
            if (blob.size() >= 4u && std::memcmp(blob.data(), "QAW1", 4u) == 0) {
                ops::QawLinearOp q;
                if (!q.deserialize(blob.data(), blob.size())) return false;
                op_out = ops::SpectralLinearOp::from_qaw1(std::move(q));
                return true;
            }
            if (blob.size() >= 4u && std::memcmp(blob.data(), "SYND", 4u) == 0) {
                auto sp = std::make_shared<kernels::SyndromeMatrixCodec>();
                if (!sp->deserialize(blob.data(), blob.size())) return false;
                // Note: use stateless dequant hook on wire_bytes to avoid dangling ctx
                auto gemv_avx2_fn = +[](const uint8_t* w, size_t wlen, uint32_t, uint32_t,
                                        const float* x, float* y, AlignedBumpArena*, void*) {
                    kernels::SyndromeMatrixCodec s;
                    if (s.deserialize(w, wlen)) s.gemv_avx2(x, y);
                };
                auto gemv_scal_fn = +[](const uint8_t* w, size_t wlen, uint32_t, uint32_t,
                                        const float* x, float* y, AlignedBumpArena*, void*) {
                    kernels::SyndromeMatrixCodec s;
                    if (s.deserialize(w, wlen)) s.gemv_scalar(x, y);
                };
                auto deq_fn = +[](const uint8_t* w, size_t wlen, uint32_t, uint32_t,
                                  float* W_out, void*) {
                    kernels::SyndromeMatrixCodec s;
                    if (s.deserialize(w, wlen)) {
                        auto wm = s.dequantize_matrix(true);
                        std::memcpy(W_out, wm.data(), wm.size() * sizeof(float));
                    }
                };
                op_out = ops::SpectralLinearOp::make_descriptor_for_format(
                    sp->compression_format(), rows, cols, std::move(blob), gemv_avx2_fn, gemv_scal_fn, deq_fn, nullptr);
                return true;
            }
            return false;
        };
        auto read_f16_vec = [&](std::vector<float>& v) -> bool {
            uint32_t len = 0;
            if (!ops::detail::read_u32_checked(data, body_end, off, len)) return false;
            if (off + static_cast<size_t>(len) * 2u > body_end) return false;
            v.resize(len);
            for (uint32_t i = 0; i < len; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, data + off + i * 2u, 2u);
                v[i] = spectral::simd::f16_to_float(h);
            }
            off += static_cast<size_t>(len) * 2u;
            return true;
        };
        auto read_qv = [&](spectral::simd::QuantVecB& qv) -> bool {
            qv = spectral::simd::QuantVecB{};
            if (!ops::detail::read_u32_checked(data, body_end, off, qv.dim)) return false;
            if (qv.dim == 0) return true;
            if (!ops::detail::read_u16_checked(data, body_end, off, qv.scale_fp16)) return false;
            uint8_t meta = 0;
            if (!ops::detail::read_u8_checked(data, body_end, off, meta)) return false;
            qv.bits = static_cast<uint8_t>((meta & 0x03u) + 1u);
            qv.mode = static_cast<spectral::simd::VectorQuantMode>((meta >> 2u) & 0x03u);
            qv.rans_compressed = static_cast<uint8_t>((meta >> 4u) & 0x01u);
            uint32_t plen = 0;
            if (!ops::detail::read_u32_checked(data, body_end, off, plen)) return false;
            if (off + plen > body_end) return false;
            qv.payload.assign(data + off, data + off + plen);
            off += plen;
            return true;
        };

        groups.resize(header.num_groups);
        for (uint8_t gi = 0; gi < header.num_groups; ++gi) {
            auto& g = groups[gi];
            g.cayley_enabled = (header.cayley_enabled != 0u);
            g.cayley_seed    = header.cayley_seed;
            g.post_ln_mode   = ((header.reserved & kFlagsPostLn) != 0u);
            g.shared_core.hidden_dim = D;
            g.shared_core.ffn_dim    = F;

            uint8_t k_steps = 0, rms_flag = 0;
            uint16_t swiglu16 = 0;
            uint32_t qkv_r = 0;
            if (!ops::detail::read_u8_checked(data, body_end, off, k_steps)) return false;
            if (!ops::detail::read_u8_checked(data, body_end, off, rms_flag)) return false;
            if (!ops::detail::read_u16_checked(data, body_end, off, swiglu16)) return false;
            if (!ops::detail::read_u32_checked(data, body_end, off, qkv_r)) return false;

            g.shared_core.is_rmsnorm   = (rms_flag != 0u);
            g.shared_core.swiglu_limit = spectral::simd::f16_to_float(swiglu16);

            if (!read_op(qkv_r, D, g.shared_core.attn_qkv)) return false;
            if (!read_op(D,     D, g.shared_core.attn_o))   return false;
            if (!read_op(F,     D, g.shared_core.ffn_gate)) return false;
            if (!read_op(F,     D, g.shared_core.ffn_up))   return false;
            if (!read_op(D,     F, g.shared_core.ffn_down)) return false;

            if (!read_f16_vec(g.shared_core.ln1_w)) return false;
            if (!read_f16_vec(g.shared_core.ln1_b)) return false;
            if (!read_f16_vec(g.shared_core.ln2_w)) return false;
            if (!read_f16_vec(g.shared_core.ln2_b)) return false;

            g.step_mods.resize(k_steps);
            for (uint8_t k = 0; k < k_steps; ++k) {
                auto& m = g.step_mods[k];
                if (!ops::detail::read_u16_checked(data, body_end, off, m.beta_fp16)) return false;
                if (!ops::detail::read_u16_checked(data, body_end, off, m.omega_fp16)) return false;
                uint8_t nb = 0;
                if (!ops::detail::read_u8_checked(data, body_end, off, nb)) return false;
                if (off + nb > body_end) return false;
                m.cayley_d_q8.assign(data + off, data + off + nb);
                off += nb;

                uint8_t fflags = 0;
                if (!ops::detail::read_u8_checked(data, body_end, off, fflags)) return false;
                if (fflags & 1u) {
                    uint32_t len = 0;
                    if (!ops::detail::read_u32_checked(data, body_end, off, len)) return false;
                    if (off + static_cast<size_t>(len) * 2u > body_end) return false;
                    m.film_a_fp16.resize(len);
                    std::memcpy(m.film_a_fp16.data(), data + off, static_cast<size_t>(len) * 2u);
                    off += static_cast<size_t>(len) * 2u;
                }
                if (fflags & 2u) {
                    uint32_t len = 0;
                    if (!ops::detail::read_u32_checked(data, body_end, off, len)) return false;
                    if (off + static_cast<size_t>(len) * 2u > body_end) return false;
                    m.film_b_fp16.resize(len);
                    std::memcpy(m.film_b_fp16.data(), data + off, static_cast<size_t>(len) * 2u);
                    off += static_cast<size_t>(len) * 2u;
                }
                if (fflags & 4u) { if (!read_qv(m.film_a_q)) return false; }
                if (fflags & 8u) { if (!read_qv(m.film_b_q)) return false; }
                if (!read_blob(m.stars_qaw1)) return false;
                m.rebuild_stars_cache();
            }
            // Fail-closed NASA SWE-219 Lyapunov contraction enforcement on deserialize
            if (g.cayley_enabled && !g.step_mods.empty()) {
                (void)g.enforce_lyapunov_contraction_clamp(kLyapunovClampGamma);
                if (!g.verify_lyapunov_contraction_margin()) return false;
            }
        }

        if (off != body_end) return false;

        byte_receipt.codec_name       = "RDEQ-v1";
        byte_receipt.reported_bytes   = nbytes;
        byte_receipt.wire_bytes       = nbytes;
        byte_receipt.raw_fp16_bytes   = raw_fp16_bytes;
        byte_receipt.raw_native_bytes = raw_fp16_bytes;
        return true;
    }

    void forward(const float* x_in, float* y_out, uint32_t num_tokens,
                 AlignedBumpArena& arena, bool use_avx2 = true) const
    {
        if (groups.empty() || !x_in || !y_out || num_tokens == 0) return;
        if (groups.size() == 1u) {
            groups[0].forward_group(x_in, y_out, num_tokens, arena, use_avx2);
            return;
        }
        const size_t n = static_cast<size_t>(num_tokens) * header.hidden_dim;
        const size_t saved_mark = arena.mark();
        float* cur = arena.alloc<float>(n, kAvx2Align);
        float* nxt = arena.alloc<float>(n, kAvx2Align);
        std::vector<float> fallback_buf;
        if (!cur || !nxt) {
            arena.rewind(saved_mark);
            fallback_buf.resize(2u * n);
            cur = fallback_buf.data();
            nxt = cur + n;
        }
        std::memcpy(cur, x_in, n * sizeof(float));
        for (size_t g = 0; g < groups.size(); ++g) {
            groups[g].forward_group(cur, nxt, num_tokens, arena, use_avx2);
            std::swap(cur, nxt);
        }
        std::memcpy(y_out, cur, n * sizeof(float));
        if (fallback_buf.empty()) arena.rewind(saved_mark);
    }

    // Build H-Frechet / Procrustes barycenter shared_core + RevDEQ distillation on real layers
    static RevDeqModel fit_from_layers(
        const std::vector<RevDeqLayerWeights>& layers,
        uint32_t D, uint32_t F,
        const float* x_calib, uint32_t T_calib,
        const RevDeqFitConfig& cfg,
        kernels::CCXThreadPool& pool)
    {
        RevDeqModel model;
        const uint32_t L = static_cast<uint32_t>(layers.size());
        if (L == 0 || D == 0 || F == 0) return model;

        const uint32_t G = std::clamp<uint32_t>(cfg.num_groups, 1u, std::min<uint32_t>(L, 8u));
        const uint32_t K_base = L / G;

        std::memcpy(model.header.magic, "RDEQ", 4u);
        model.header.version         = 1u;
        model.header.num_groups      = static_cast<uint8_t>(G);
        model.header.steps_per_group = static_cast<uint8_t>(K_base);
        model.header.cayley_enabled  = cfg.cayley_enabled ? 1u : 0u;
        model.header.hidden_dim      = static_cast<uint16_t>(D);
        model.header.ffn_dim         = static_cast<uint16_t>(F);
        model.header.stars_rank      = cfg.stars_rank;
        model.header.reserved        = cfg.post_ln_mode ? kFlagsPostLn : 0u;
        model.header.cayley_seed     = cfg.cayley_seed ? cfg.cayley_seed : 0xC471E72026000001ULL;

        // Compute raw FP16 bytes across all L layers
        uint64_t total_raw_fp16 = 0;
        for (const auto& lw : layers) {
            const uint32_t qr = lw.qkv_rows ? lw.qkv_rows : D;
            total_raw_fp16 += (static_cast<uint64_t>(qr) * D + static_cast<uint64_t>(D) * D +
                               3ULL * static_cast<uint64_t>(F) * D) * 2ULL;
        }
        const double target_ratio = std::max(1.0, cfg.target_ratio);
        const size_t total_budget = static_cast<size_t>(std::floor(static_cast<double>(total_raw_fp16) / target_ratio));

        // 1. Run exact reference layer trajectory on x_calib to collect per-layer activations H_l and targets
        std::vector<std::vector<float>> ref_in(L + 1u);
        std::vector<std::vector<float>> ref_o_in(L);
        std::vector<std::vector<float>> ref_ffn_in(L);
        std::vector<std::vector<float>> ref_down_in(L);
        ref_in[0].assign(x_calib, x_calib + static_cast<size_t>(T_calib) * D);

        for (uint32_t l = 0; l < L; ++l) {
            const auto& lw = layers[l];
            ref_in[l + 1u].resize(static_cast<size_t>(T_calib) * D);
            ref_o_in[l].resize(static_cast<size_t>(T_calib) * D);
            ref_ffn_in[l].resize(static_cast<size_t>(T_calib) * D);
            ref_down_in[l].resize(static_cast<size_t>(T_calib) * F);
            const uint32_t qr = lw.qkv_rows ? lw.qkv_rows : D;
            const float* W_v = (qr >= 3u * D) ? (lw.attn_qkv + static_cast<size_t>(2u * D) * D) : lw.attn_qkv;
            std::vector<float> ob(D), gb(F), ub(F), db(D);
            for (uint32_t t = 0; t < T_calib; ++t) {
                const float* xin = ref_in[l].data() + static_cast<size_t>(t) * D;
                float* xout = ref_in[l + 1u].data() + static_cast<size_t>(t) * D;
                float* vo = ref_o_in[l].data() + static_cast<size_t>(t) * D;
                for (uint32_t r = 0; r < D; ++r) vo[r] = spectral::simd::dot_f32_avx2(W_v + static_cast<size_t>(r) * D, xin, D);
                for (uint32_t r = 0; r < D; ++r) ob[r] = spectral::simd::dot_f32_avx2(lw.attn_o + static_cast<size_t>(r) * D, vo, D);
                for (uint32_t i = 0; i < D; ++i) xout[i] = xin[i] + ob[i];
                if (lw.ln1_w) detail::layernorm_f32_avx2(xout, D, lw.ln1_w, lw.ln1_b, lw.rms_eps, lw.is_rmsnorm);
                std::memcpy(ref_ffn_in[l].data() + static_cast<size_t>(t) * D, xout, D * sizeof(float));

                for (uint32_t r = 0; r < F; ++r) gb[r] = spectral::simd::dot_f32_avx2(lw.ffn_gate + static_cast<size_t>(r) * D, xout, D);
                for (uint32_t r = 0; r < F; ++r) ub[r] = spectral::simd::dot_f32_avx2(lw.ffn_up   + static_cast<size_t>(r) * D, xout, D);
                for (uint32_t i = 0; i < F; ++i) {
                    float gv = gb[i], uv = ub[i];
                    if (lw.swiglu_limit > 0.0f) {
                        gv = std::min(gv, lw.swiglu_limit);
                        uv = std::clamp(uv, -lw.swiglu_limit, lw.swiglu_limit);
                    }
                    gb[i] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
                std::memcpy(ref_down_in[l].data() + static_cast<size_t>(t) * F, gb.data(), F * sizeof(float));
                for (uint32_t r = 0; r < D; ++r) db[r] = spectral::simd::dot_f32_avx2(lw.ffn_down + static_cast<size_t>(r) * F, gb.data(), F);
                for (uint32_t i = 0; i < D; ++i) xout[i] += db[i];
                if (lw.ln2_w) detail::layernorm_f32_avx2(xout, D, lw.ln2_w, lw.ln2_b, lw.rms_eps, lw.is_rmsnorm);
            }
        }

        // Helper: H-weighted Frechet barycenter across layers [l0, l1) for [M x N] matrix
        auto frechet_barycenter = [&](const std::vector<const float*>& mats,
                                      const std::vector<const float*>& acts,
                                      uint32_t T, uint32_t M, uint32_t N,
                                      std::vector<float>& H_agg_acts_out) -> std::vector<float>
        {
            const uint32_t K = static_cast<uint32_t>(mats.size());
            H_agg_acts_out.assign(static_cast<size_t>(K) * T * N, 0.0f);
            for (uint32_t l = 0; l < K; ++l) {
                std::memcpy(H_agg_acts_out.data() + static_cast<size_t>(l) * T * N, acts[l], static_cast<size_t>(T) * N * sizeof(float));
            }
            if (N <= 1024u) {
                std::vector<double> H_sum(static_cast<size_t>(N) * N, 0.0);
                std::vector<double> WH_sum(static_cast<size_t>(M) * N, 0.0);
                const double inv_t = 1.0 / static_cast<double>(std::max(1u, T));
                for (uint32_t l = 0; l < K; ++l) {
                    std::vector<double> Hl(static_cast<size_t>(N) * N, 0.0);
                    const float* X = acts[l];
                    for (uint32_t t = 0; t < T; ++t) {
                        const float* xt = X + static_cast<size_t>(t) * N;
                        for (uint32_t i = 0; i < N; ++i) {
                            const double xi = static_cast<double>(xt[i]) * inv_t;
                            double* Hi = Hl.data() + static_cast<size_t>(i) * N;
                            for (uint32_t j = i; j < N; ++j) Hi[j] += xi * static_cast<double>(xt[j]);
                        }
                    }
                    double tr = 0.0;
                    for (uint32_t i = 0; i < N; ++i) {
                        tr += Hl[static_cast<size_t>(i) * N + i];
                        for (uint32_t j = 0; j < i; ++j) Hl[static_cast<size_t>(i) * N + j] = Hl[static_cast<size_t>(j) * N + i];
                    }
                    const double lam = 0.03 * std::max(1e-12, tr / static_cast<double>(N));
                    for (uint32_t i = 0; i < N; ++i) Hl[static_cast<size_t>(i) * N + i] += lam;
                    for (size_t idx = 0; idx < H_sum.size(); ++idx) H_sum[idx] += Hl[idx];

                    const float* Wl = mats[l];
                    pool.parallel_for(M, [&](size_t r0, size_t r1, size_t) {
                        for (size_t r = r0; r < r1; ++r) {
                            const float* wr = Wl + r * N;
                            double* whr = WH_sum.data() + r * N;
                            for (uint32_t c = 0; c < N; ++c) {
                                const __m256d vw = _mm256_set1_pd(static_cast<double>(wr[c]));
                                const double* Hc = Hl.data() + static_cast<size_t>(c) * N;
                                uint32_t j = 0;
                                for (; j + 4u <= N; j += 4u) {
                                    _mm256_storeu_pd(whr + j,
                                        _mm256_fmadd_pd(vw, _mm256_loadu_pd(Hc + j), _mm256_loadu_pd(whr + j)));
                                }
                                for (; j < N; ++j) whr[j] += static_cast<double>(wr[c]) * Hc[j];
                            }
                        }
                    });
                }
                std::vector<double> L_chol;
                if (spectral::math::cholesky_f64(H_sum.data(), N, L_chol, 1e-10)) {
                    std::vector<double> B_t(static_cast<size_t>(N) * M);
                    for (uint32_t r = 0; r < M; ++r)
                        for (uint32_t c = 0; c < N; ++c) B_t[static_cast<size_t>(c) * M + r] = WH_sum[static_cast<size_t>(r) * N + c];
                    spectral::math::cholesky_solve_f64(L_chol.data(), N, B_t.data(), M, B_t.data());
                    std::vector<float> W_bar(static_cast<size_t>(M) * N);
                    for (uint32_t r = 0; r < M; ++r)
                        for (uint32_t c = 0; c < N; ++c) W_bar[static_cast<size_t>(r) * N + c] = static_cast<float>(B_t[static_cast<size_t>(c) * M + r]);
                    return W_bar;
                }
            }
            // Diagonal H-Frechet barycenter for wide matrices (F = 3072)
            std::vector<double> hdiag_sum(N, 0.0), wh_diag(static_cast<size_t>(M) * N, 0.0);
            const double inv_t = 1.0 / static_cast<double>(std::max(1u, T));
            for (uint32_t l = 0; l < K; ++l) {
                std::vector<double> hd(N, 0.0);
                const float* X = acts[l];
                for (uint32_t t = 0; t < T; ++t) {
                    const float* xt = X + static_cast<size_t>(t) * N;
                    for (uint32_t c = 0; c < N; ++c) hd[c] += static_cast<double>(xt[c]) * xt[c] * inv_t;
                }
                double tr = 0.0;
                for (double v : hd) tr += v;
                const double lam = 0.03 * std::max(1e-12, tr / static_cast<double>(N));
                for (uint32_t c = 0; c < N; ++c) { hd[c] += lam; hdiag_sum[c] += hd[c]; }
                const float* Wl = mats[l];
                for (uint32_t r = 0; r < M; ++r) {
                    const float* wr = Wl + static_cast<size_t>(r) * N;
                    double* whr = wh_diag.data() + static_cast<size_t>(r) * N;
                    for (uint32_t c = 0; c < N; ++c) whr[c] += static_cast<double>(wr[c]) * hd[c];
                }
            }
            std::vector<float> W_bar(static_cast<size_t>(M) * N);
            for (uint32_t r = 0; r < M; ++r)
                for (uint32_t c = 0; c < N; ++c)
                    W_bar[static_cast<size_t>(r) * N + c] = static_cast<float>(wh_diag[static_cast<size_t>(r) * N + c] / std::max(1e-12, hdiag_sum[c]));
            return W_bar;
        };

        // 2. Partition layers into G groups and fit each group inside its byte budget
        model.groups.resize(G);
        const size_t hdr_and_crc = sizeof(RevDeqWireHeader) + 4u;
        const size_t group_budget_base = (total_budget > hdr_and_crc + 64u * G)
                                       ? ((total_budget - hdr_and_crc) / G)
                                       : 1024u;

        ops::QawFitConfig qcfg;
        qcfg.fast_mode = cfg.fast_mode;
        qcfg.enable_smoothquant = false; // Zero extra smooth diag wire overhead at extreme 100x-2000x ratios
        qcfg.enable_tikhonov_cv = false; // Fixed 0.03 ridge for fast barycenter fit
        qcfg.enable_caldera = false;
        if (cfg.fast_mode) {
            qcfg.enable_e8_vq = false;
            qcfg.enable_h_qubo = false;
            qcfg.enable_rans16 = false;
            qcfg.bcd_polish_sweeps = 0u;
            qcfg.max_rank = 144u;
        }

        for (uint32_t gi = 0; gi < G; ++gi) {
            const uint32_t l0 = (gi * L) / G;
            const uint32_t l1 = ((gi + 1u) * L) / G;
            const uint32_t Kg = l1 - l0;
            auto& g = model.groups[gi];
            g.cayley_enabled = cfg.cayley_enabled;
            g.cayley_seed    = model.header.cayley_seed;
            g.post_ln_mode   = cfg.post_ln_mode;
            g.shared_core.hidden_dim = D;
            g.shared_core.ffn_dim    = F;
            g.shared_core.rms_eps    = layers[l0].rms_eps;
            g.shared_core.is_rmsnorm = layers[l0].is_rmsnorm;
            g.shared_core.swiglu_limit = layers[l0].swiglu_limit;

            // Collect V-projection (compact [D x D] for extreme compression) & O, Gate, Up, Down
            std::vector<const float*> v_mats(Kg), o_mats(Kg), g_mats(Kg), u_mats(Kg), d_mats(Kg);
            std::vector<const float*> a_acts(Kg), o_acts(Kg), f_acts(Kg), d_acts(Kg);
            for (uint32_t k = 0; k < Kg; ++k) {
                const auto& lw = layers[l0 + k];
                const uint32_t qr = lw.qkv_rows ? lw.qkv_rows : D;
                v_mats[k] = (qr >= 3u * D) ? (lw.attn_qkv + static_cast<size_t>(2u * D) * D) : lw.attn_qkv;
                o_mats[k] = lw.attn_o;
                g_mats[k] = lw.ffn_gate;
                u_mats[k] = lw.ffn_up;
                d_mats[k] = lw.ffn_down;
                a_acts[k] = ref_in[l0 + k].data();
                o_acts[k] = ref_o_in[l0 + k].data();
                f_acts[k] = ref_ffn_in[l0 + k].data();
                d_acts[k] = ref_down_in[l0 + k].data();
            }

            std::vector<float> X_v_agg, X_o_agg, X_f_agg, X_d_agg;
            auto Wv_bar = frechet_barycenter(v_mats, a_acts, T_calib, D, D, X_v_agg);
            auto Wo_bar = frechet_barycenter(o_mats, o_acts, T_calib, D, D, X_o_agg);
            auto Wg_bar = frechet_barycenter(g_mats, f_acts, T_calib, F, D, X_f_agg);
            auto Wu_bar = frechet_barycenter(u_mats, f_acts, T_calib, F, D, X_f_agg);
            auto Wd_bar = frechet_barycenter(d_mats, d_acts, T_calib, D, F, X_d_agg);

            // Average LayerNorm weights across the group
            g.shared_core.ln1_w.assign(D, 0.0f);
            g.shared_core.ln2_w.assign(D, 0.0f);
            if (layers[l0].ln1_b) g.shared_core.ln1_b.assign(D, 0.0f);
            if (layers[l0].ln2_b) g.shared_core.ln2_b.assign(D, 0.0f);
            for (uint32_t k = 0; k < Kg; ++k) {
                const auto& lw = layers[l0 + k];
                for (uint32_t i = 0; i < D; ++i) {
                    if (lw.ln1_w) g.shared_core.ln1_w[i] += lw.ln1_w[i] / float(Kg);
                    if (lw.ln2_w) g.shared_core.ln2_w[i] += lw.ln2_w[i] / float(Kg);
                    if (lw.ln1_b && !g.shared_core.ln1_b.empty()) g.shared_core.ln1_b[i] += lw.ln1_b[i] / float(Kg);
                    if (lw.ln2_b && !g.shared_core.ln2_b.empty()) g.shared_core.ln2_b[i] += lw.ln2_b[i] / float(Kg);
                }
            }

            const size_t ln_bytes = (g.shared_core.ln1_w.size() + g.shared_core.ln1_b.size() +
                                     g.shared_core.ln2_w.size() + g.shared_core.ln2_b.size()) * 2u + 32u;
            const size_t g_avail = (group_budget_base > ln_bytes + 512u) ? (group_budget_base - ln_bytes) : 512u;
            // Allocate ~86% of g_avail to shared_core, ~14% to step_mods (matches F-100..F-2000 ratios!)
            const size_t core_bud = (g_avail * 86u) / 100u;
            const size_t mod_bud_tot = g_avail - core_bud;
            const size_t per_step_bud = std::max<size_t>(128u, mod_bud_tot / std::max(1u, Kg));

            // Distribute core_bud proportionally across V(1), O(1), Gate(3), Up(3), Down(3)
            const size_t unit = std::max<size_t>(64u, core_bud / 11u);
            const size_t b_v = unit, b_o = unit, b_g = 3u * unit, b_u = 3u * unit, b_d = core_bud - (b_v + b_o + b_g + b_u);

            const uint32_t T_agg = Kg * T_calib;
            auto subsample_acts = [&](const std::vector<float>& X_in, uint32_t dim_N,
                                      uint32_t max_rows, std::vector<float>& X_sub) -> uint32_t {
                if (T_agg <= max_rows) {
                    X_sub = X_in;
                    return T_agg;
                }
                X_sub.resize(static_cast<size_t>(max_rows) * dim_N);
                for (uint32_t i = 0; i < max_rows; ++i) {
                    const uint32_t src = static_cast<uint32_t>((static_cast<uint64_t>(i) * T_agg) / max_rows);
                    std::memcpy(X_sub.data() + static_cast<size_t>(i) * dim_N,
                                X_in.data() + static_cast<size_t>(src) * dim_N,
                                static_cast<size_t>(dim_N) * sizeof(float));
                }
                return max_rows;
            };
            std::vector<float> X_v_sub, X_o_sub, X_f_sub, X_d_sub;
            const uint32_t Tv_sub = subsample_acts(X_v_agg, D, 192u, X_v_sub);
            const uint32_t To_sub = subsample_acts(X_o_agg, D, 192u, X_o_sub);
            const uint32_t Tf_sub = subsample_acts(X_f_agg, D, 192u, X_f_sub);
            const uint32_t Td_sub = subsample_acts(X_d_agg, F, 160u, X_d_sub);

            g.shared_core.attn_qkv = ops::SpectralLinearOp::from_qaw1(
                ops::QawLinearOp::fit(Wv_bar.data(), D, D, X_v_sub.data(), Tv_sub, b_v, qcfg));
            g.shared_core.attn_o   = ops::SpectralLinearOp::from_qaw1(
                ops::QawLinearOp::fit(Wo_bar.data(), D, D, X_o_sub.data(), To_sub, b_o, qcfg));
            g.shared_core.ffn_gate = ops::SpectralLinearOp::from_qaw1(
                ops::QawLinearOp::fit(Wg_bar.data(), F, D, X_f_sub.data(), Tf_sub, b_g, qcfg));
            g.shared_core.ffn_up   = ops::SpectralLinearOp::from_qaw1(
                ops::QawLinearOp::fit(Wu_bar.data(), F, D, X_f_sub.data(), Tf_sub, b_u, qcfg));
            g.shared_core.ffn_down = ops::SpectralLinearOp::from_qaw1(
                ops::QawLinearOp::fit(Wd_bar.data(), D, F, X_d_sub.data(), Td_sub, b_d, qcfg));

            // Initialize per-step FiLM, contractive Cayley bands, and STARS adapters
            g.step_mods.resize(Kg);
            const bool use_fp16_film = (per_step_bud >= static_cast<size_t>(D) * 4u + 2048u);
            const uint8_t film_qbits = (per_step_bud >= 1500u) ? 2u : 1u;
            const size_t film_cost = use_fp16_film ? (static_cast<size_t>(D) * 4u + 16u)
                                                   : (2u * (12u + spectral::simd::quantvec_raw_packed_bytes(D, film_qbits, spectral::simd::VectorQuantMode::LloydMaxScalar)));
            const size_t stars_bud = (per_step_bud > film_cost + 48u) ? (per_step_bud - film_cost - 48u) : 0u;
            const uint8_t syn_mode = (stars_bud < 1200u) ? 1u : 0u;
            const size_t syn_per_rank = 6u + 2u * ((syn_mode == 1u) ? kernels::hadamard32_packed_bytes(D) : kernels::golay24_packed_bytes(D));
            const uint16_t rk_use = (cfg.stars_rank > 0u && stars_bud >= syn_per_rank + 16u)
                                  ? static_cast<uint16_t>(std::min<size_t>(cfg.stars_rank, (stars_bud - 16u) / syn_per_rank))
                                  : 0u;

            std::vector<float> ones(D, 1.0f), zeros(D, 0.0f);
            for (uint32_t k = 0; k < Kg; ++k) {
                auto& m = g.step_mods[k];
                const float rlt_eta = 1.0f / static_cast<float>(Kg - k);
                const float beta_init = std::clamp(0.14f + 0.08f * rlt_eta, 0.14f, 0.22f);
                m.beta_fp16  = spectral::simd::float_to_f16(beta_init);
                m.omega_fp16 = spectral::simd::float_to_f16(0.12f);
                m.cayley_d_q8.assign(16u, 52u); // ~0.244 in [0.05, 1.0]
                m.encode_film(ones.data(), zeros.data(), D, use_fp16_film, film_qbits);
                if (rk_use > 0u) {
                    // Fit STARS rank-rk adapter onto (Wo_bar - W_o[k]) difference as warm start
                    std::vector<float> diff_o(static_cast<size_t>(D) * D);
                    for (size_t idx = 0; idx < diff_o.size(); ++idx) {
                        diff_o[idx] = o_mats[k][idx] - Wo_bar[idx];
                    }
                    auto ad = StarsSyndromeAdapter::fit_residual(diff_o.data(), D, rk_use, syn_mode);
                    m.stars_qaw1 = ad.serialize();
                    m.rebuild_stars_cache();
                }
            }

            // 3. Reversible O(1)-memory CPU AdamW distillation of group gi onto ref_in[l1]
            if (cfg.distill_epochs > 0u && T_calib >= 4u) {
                g.fit_distill_cpu(ref_in[l0].data(), ref_in[l1].data(), T_calib,
                                  cfg.distill_epochs, pool, cfg.lr_init, cfg.lr_min);
            }
            // 4. Fail-closed NASA SWE-219 Lyapunov contraction clamp (gamma <= 0.985f)
            if (g.cayley_enabled) {
                (void)g.enforce_lyapunov_contraction_clamp(kLyapunovClampGamma);
            }
        }

        // Enforce strict wire-byte budget (<= total_budget) by trimming STARS/core rank if needed
        std::vector<uint8_t> wire = model.serialize();
        if (wire.size() > total_budget && total_budget > 0u) {
            // Trim stars_qaw1 first if slightly over due to fixed headers
            for (auto& g : model.groups) {
                for (auto& m : g.step_mods) {
                    if (wire.size() <= total_budget) break;
                    if (!m.stars_qaw1.empty()) {
                        m.stars_qaw1.clear();
                        m.rebuild_stars_cache();
                        wire = model.serialize();
                    }
                }
            }
            // If still over budget (e.g. tight F-2000), drop last ranks from shared_core QAW1 ops
            auto trim_qaw_one = [](ops::SpectralLinearOp& op) -> bool {
                if (!std::holds_alternative<ops::QawLinearOp>(op.impl)) return false;
                auto& q = std::get<ops::QawLinearOp>(op.impl);
                if (q.header.rank <= 1u) return false;
                const uint16_t nr = static_cast<uint16_t>(std::max<uint16_t>(1u, (q.header.rank * 3u) / 4u));
                if (nr >= q.header.rank) return false;
                q.header.rank = nr;
                q.alpha_fp16.resize(nr);
                q.U_vecs.resize(nr);
                q.V_vecs.resize(nr);
                q.mode_descriptors.resize((nr + 1u) / 2u);
                return true;
            };
            for (int pass = 0; pass < 16 && wire.size() > total_budget; ++pass) {
                bool changed = false;
                for (auto& g : model.groups) {
                    changed |= trim_qaw_one(g.shared_core.ffn_gate);
                    changed |= trim_qaw_one(g.shared_core.ffn_up);
                    changed |= trim_qaw_one(g.shared_core.ffn_down);
                    changed |= trim_qaw_one(g.shared_core.attn_qkv);
                    changed |= trim_qaw_one(g.shared_core.attn_o);
                }
                if (!changed) break;
                wire = model.serialize();
            }
        }

        model.byte_receipt.codec_name       = "RDEQ-v1";
        model.byte_receipt.reported_bytes   = wire.size();
        model.byte_receipt.wire_bytes       = wire.size();
        model.byte_receipt.raw_fp16_bytes   = total_raw_fp16;
        model.byte_receipt.raw_native_bytes = total_raw_fp16;
        return model;
    }
};

} // namespace spectral::physics
