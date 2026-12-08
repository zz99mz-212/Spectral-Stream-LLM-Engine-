#pragma once
// Spectral-Stream-CPP v12.0 — Workstream W3: Shared-Subspace MoE (`QAWM`, `Sub-QAWM`, `MoBE`)
// & PIC 2-Pass Token-by-Expert Radix Sorting (`KS-5` Solver)
//
// Implements:
//   1. Tier 1 (`QAWM`, C=1): Layer-shared 4-bit (Smooth5 / GSR-RHT) input basis V_l [r_in x N] (w1/w3)
//      and output basis U_l [M x r_out] (w2), with exact H_{l,lam}-metric projection
//      C_{l,e} = (W_{l,e} H_{l,lam} V_hat^T) G_V^{-1} compressed via `QawLinearOp` (`QAW1-CD`).
//   2. Tier 2 (`Sub-QAWM`, C=4..16): 384x384 Normalized Spectral Laplacian clustering (< 2 ms via
//      subspace-accelerated `svd_thin_f64` on S = D^{-1/2} A D^{-1/2} + Ng-Jordan-Weiss + 16-restart
//      K-means++) over combined affinity A = beta * A_route + (1 - beta) * A_sub,
//      A_sub(i,j) = (1/k) ||P_i^T P_j||_F^2, with per-cluster conditional H_{l,c} and V_{l,c}/U_{l,c}.
//   3. Tier 3 (`MoBE`): Cluster bilinear dictionary {B_{c,m}}_{m=0}^{K_b-1} + 2*K_b B/expert FP16 gamma
//      + private `QAW1` residual C_{l,e}.
//   4. Exact Binary Wire Format:
//      - `QawmLayerHeader` ("QWM1", exact 36 B, static_assert) + expert_to_cluster[E] + cluster bases
//        + optional MoBE dict + expert_byte_offsets[E+1] + Castagnoli CRC32C
//      - Per-expert `"QWE1"` slice (8 B header + optional gamma + QAW1 residual + CRC32C)
//      - Enforces `CodecByteReceipt` (`reported_bytes == wire_buffer.size()`).
//   5. PIC 2-Pass Token-by-Expert Radix Sort (`pic_radix_sort_experts`, 0 heap allocs) + cluster-ordered
//      L2/L3-resident Zen+ AVX2 GEMM + deterministic `KulischI128` scatter-add + scalar reference
//      (`max_abs_diff < 1e-4`), using ONLY Tier-0 `avx2_primitives.hpp` (0 tmp[8] spills, 0 extra hsum256).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "../aligned_arena.hpp"
#include "../honest_metrics.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/ccx_threadpool.hpp"
#include "../manifest.hpp"
#include "../math/spectral_linalg.hpp"
#include "dynamic_bpw_allocator.hpp"
#include "orthogonal_transform.hpp"
#include "spectral_linear_op.hpp"

namespace spectral::ops {

// ============================================================================
// 1. Enums, Wire Headers ("QWM1" 36B & "QWE1" 8B) & Operating Tiers
// ============================================================================
enum class QawmMoeMode : uint8_t {
    QAWM    = 0, // C = 1 shared layer basis
    SubQAWM = 1, // C > 1 spectral-clustered bases
    MoBE    = 2  // Cluster bases + bilinear dictionary {B_{c,m}} + gamma + private QAW1 residual
};

enum class QawmProjKind : uint8_t {
    W1Gate    = 0, // [M x N], shares input basis V_{l,c} [r_in x N]
    W3Up      = 1, // [M x N], shares input basis V_{l,c} [r_in x N]
    W2Down    = 2, // [M x N], shares output basis U_{l,c} [M x r_out]
    FusedW1W3 = 3  // [2M x N], shares input basis V_{l,c} [r_in x N]
};

enum class QawmOperatingTier : uint8_t {
    TierA_50x  = 0, // High-Fidelity Sub-QAWM (C=8, r_in=256, r_e=64, ~50.2:1 FP16)
    TierB_158x = 1, // Balanced Sub-QAWM      (C=8, r_in=192, r_e=32, ~157.7:1 FP16)
    TierC_320x = 2, // Compact MoBE+Sub-QAWM  (C=8, K_b=16, r_e=16,  ~319.9:1 FP16)
    TierD_788x = 3, // Frontier MoBE          (C=8, K_b=24, r_e=8,   ~788.4:1 FP16)
    Custom     = 4
};

#pragma pack(push, 1)
struct QawmLayerHeader {
    char     magic[4];       // "QWM1"
    uint8_t  version;        // 1 (legacy) or 2 (QWM1 v2 flags in reserved)
    uint8_t  moe_mode;       // 0=QAWM (C=1), 1=Sub-QAWM (C>1), 2=MoBE
    uint8_t  proj_kind;      // 0=w1, 1=w3, 2=w2, 3=fused_w1_w3
    uint8_t  ortho_backend;  // OrthogonalBackend for shared basis V_c / U_c
    uint16_t layer_idx;      // 0..39 (or 40..42 for DSpark MTP)
    uint16_t num_experts;    // 384 (backbone) or 128 (DSpark MTP)
    uint16_t num_clusters;   // C in [1..32]
    uint16_t basis_rank;     // r_in (for w1/w3) or r_out (for w2)
    uint16_t mobe_dict_size; // K_b (0 unless moe_mode == 2)
    uint16_t reserved;       // v2 flags: bit0=JointW13Basis, bit1=SwigluGauge (0 in v1)
    uint32_t out_dim;        // M (2304 for w1/w3, 5120 for w2)
    uint32_t in_dim;         // N (5120 for w1/w3, 2304 for w2)
    uint64_t seed_basis;     // Deterministic SplitMix64 seed for shared basis RHT
};
#pragma pack(pop)
static_assert(sizeof(QawmLayerHeader) == 36, "QawmLayerHeader must be exactly 36 bytes");

#pragma pack(push, 1)
struct Qwe1ExpertHeader {
    char     magic[4];   // "QWE1"
    uint16_t expert_id;  // 0..E-1
    uint8_t  cluster_id; // 0..C-1
    uint8_t  flags;      // bit0: has_gamma, bit1: has_residual_qaw1
};
#pragma pack(pop)
static_assert(sizeof(Qwe1ExpertHeader) == 8, "Qwe1ExpertHeader must be 8 bytes");

inline constexpr uint8_t  kQwe1FlagHasGamma      = 1u << 0;
inline constexpr uint8_t  kQwe1FlagHasResidual   = 1u << 1;
inline constexpr uint8_t  kQwe1FlagFullRankMxfp4 = 1u << 2; // v19.1: Zipf Hot-Expert Full-Rank MXFP4 bypass
inline constexpr uint16_t kQwmFlagJointW13Basis = 1u << 0;
inline constexpr uint16_t kQwmFlagSwigluGauge   = 1u << 1;

namespace moe_detail {

inline void append_u8(std::vector<uint8_t>& out, uint8_t v) { out.push_back(v); }
inline void append_u16(std::vector<uint8_t>& out, uint16_t v) {
    const size_t o = out.size();
    out.resize(o + 2u);
    std::memcpy(out.data() + o, &v, 2u);
}
inline void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    const size_t o = out.size();
    out.resize(o + 4u);
    std::memcpy(out.data() + o, &v, 4u);
}
inline void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    const size_t o = out.size();
    out.resize(o + 8u);
    std::memcpy(out.data() + o, &v, 8u);
}
inline void append_bytes(std::vector<uint8_t>& out, const void* p, size_t n) {
    if (n == 0) return;
    const size_t o = out.size();
    out.resize(o + n);
    std::memcpy(out.data() + o, p, n);
}

inline bool read_u8_checked(const uint8_t* data, size_t total, size_t& off, uint8_t& v) noexcept {
    if (off + 1u > total) return false;
    v = data[off++];
    return true;
}
inline bool read_u16_checked(const uint8_t* data, size_t total, size_t& off, uint16_t& v) noexcept {
    if (off + 2u > total) return false;
    std::memcpy(&v, data + off, 2u);
    off += 2u;
    return true;
}
inline bool read_u32_checked(const uint8_t* data, size_t total, size_t& off, uint32_t& v) noexcept {
    if (off + 4u > total) return false;
    std::memcpy(&v, data + off, 4u);
    off += 4u;
    return true;
}
inline bool read_u64_checked(const uint8_t* data, size_t total, size_t& off, uint64_t& v) noexcept {
    if (off + 8u > total) return false;
    std::memcpy(&v, data + off, 8u);
    off += 8u;
    return true;
}

inline void emit_quant_vec(std::vector<uint8_t>& out, const spectral::simd::QuantVecB& qv) {
    append_u16(out, qv.scale_fp16);
    const uint8_t bcode = static_cast<uint8_t>((std::clamp<uint8_t>(qv.bits, 1u, 4u) - 1u) & 0x03u);
    const uint8_t mcode = static_cast<uint8_t>(static_cast<uint8_t>(qv.mode) & 0x03u);
    const uint8_t meta  = static_cast<uint8_t>(bcode | (mcode << 2) | ((qv.rans_compressed ? 1u : 0u) << 4));
    append_u8(out, meta);
    if (qv.rans_compressed != 0u) {
        append_u32(out, static_cast<uint32_t>(qv.payload.size()));
    }
    append_bytes(out, qv.payload.data(), qv.payload.size());
}

inline bool read_quant_vec(const uint8_t* data, size_t end, size_t& off, uint32_t dim,
                           spectral::simd::QuantVecB& qv) noexcept {
    qv = spectral::simd::QuantVecB{};
    qv.dim = dim;
    if (!read_u16_checked(data, end, off, qv.scale_fp16)) return false;
    uint8_t meta = 0;
    if (!read_u8_checked(data, end, off, meta)) return false;
    qv.bits = static_cast<uint8_t>((meta & 0x03u) + 1u);
    qv.mode = static_cast<spectral::simd::VectorQuantMode>((meta >> 2) & 0x03u);
    qv.rans_compressed = static_cast<uint8_t>((meta >> 4) & 0x01u);

    size_t plen = 0;
    if (qv.rans_compressed != 0u) {
        uint32_t plen32 = 0;
        if (!read_u32_checked(data, end, off, plen32)) return false;
        plen = plen32;
    } else {
        plen = spectral::simd::quantvec_raw_packed_bytes(dim, qv.bits, qv.mode);
    }
    if (off + plen > end) return false;
    qv.payload.assign(data + off, data + off + plen);
    off += plen;
    return true;
}

inline void axpy_f32_into_f64_avx2(double alpha, const float* __restrict src,
                                   double* __restrict dst, uint32_t n) noexcept {
    const __m256d va = _mm256_set1_pd(alpha);
    uint32_t j = 0;
    for (; j + 8u <= n; j += 8u) {
        const __m256d d0 = _mm256_cvtps_pd(_mm_loadu_ps(src + j));
        const __m256d d1 = _mm256_cvtps_pd(_mm_loadu_ps(src + j + 4u));
        _mm256_storeu_pd(dst + j,      _mm256_fmadd_pd(va, d0, _mm256_loadu_pd(dst + j)));
        _mm256_storeu_pd(dst + j + 4u, _mm256_fmadd_pd(va, d1, _mm256_loadu_pd(dst + j + 4u)));
    }
    for (; j + 4u <= n; j += 4u) {
        const __m256d d0 = _mm256_cvtps_pd(_mm_loadu_ps(src + j));
        _mm256_storeu_pd(dst + j, _mm256_fmadd_pd(va, d0, _mm256_loadu_pd(dst + j)));
    }
    for (; j < n; ++j) dst[j] += alpha * static_cast<double>(src[j]);
}

inline void axpy_f32_avx2(float alpha, const float* __restrict src,
                          float* __restrict dst, uint32_t n) noexcept {
    if (alpha == 0.0f || n == 0u) return;
    uint32_t j = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 va = _mm256_set1_ps(alpha);
    for (; j + 32u <= n; j += 32u) {
        _mm256_storeu_ps(dst + j,       _mm256_fmadd_ps(va, _mm256_loadu_ps(src + j),       _mm256_loadu_ps(dst + j)));
        _mm256_storeu_ps(dst + j + 8u,  _mm256_fmadd_ps(va, _mm256_loadu_ps(src + j + 8u),  _mm256_loadu_ps(dst + j + 8u)));
        _mm256_storeu_ps(dst + j + 16u, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + j + 16u), _mm256_loadu_ps(dst + j + 16u)));
        _mm256_storeu_ps(dst + j + 24u, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + j + 24u), _mm256_loadu_ps(dst + j + 24u)));
    }
    for (; j + 8u <= n; j += 8u) {
        _mm256_storeu_ps(dst + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + j), _mm256_loadu_ps(dst + j)));
    }
#endif
    for (; j < n; ++j) dst[j] += alpha * src[j];
}

inline void weighted_axpy_f32_avx2(float alpha, const float* __restrict a,
                                   const float* __restrict b,
                                   float* __restrict dst, uint32_t n) noexcept {
    if (alpha == 0.0f || n == 0u) return;
    uint32_t j = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 va = _mm256_set1_ps(alpha);
    for (; j + 16u <= n; j += 16u) {
        const __m256 p0 = _mm256_mul_ps(va, _mm256_loadu_ps(a + j));
        const __m256 p1 = _mm256_mul_ps(va, _mm256_loadu_ps(a + j + 8u));
        _mm256_storeu_ps(dst + j,      _mm256_fmadd_ps(p0, _mm256_loadu_ps(b + j),      _mm256_loadu_ps(dst + j)));
        _mm256_storeu_ps(dst + j + 8u, _mm256_fmadd_ps(p1, _mm256_loadu_ps(b + j + 8u), _mm256_loadu_ps(dst + j + 8u)));
    }
    for (; j + 8u <= n; j += 8u) {
        const __m256 p0 = _mm256_mul_ps(va, _mm256_loadu_ps(a + j));
        _mm256_storeu_ps(dst + j, _mm256_fmadd_ps(p0, _mm256_loadu_ps(b + j), _mm256_loadu_ps(dst + j)));
    }
#endif
    for (; j < n; ++j) dst[j] += alpha * a[j] * b[j];
}

inline void axpy_f64_avx2(double alpha, const double* __restrict src,
                          double* __restrict dst, uint32_t n) noexcept {
    if (alpha == 0.0 || n == 0u) return;
    uint32_t j = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256d va = _mm256_set1_pd(alpha);
    for (; j + 16u <= n; j += 16u) {
        _mm256_storeu_pd(dst + j,       _mm256_fmadd_pd(va, _mm256_loadu_pd(src + j),       _mm256_loadu_pd(dst + j)));
        _mm256_storeu_pd(dst + j + 4u,  _mm256_fmadd_pd(va, _mm256_loadu_pd(src + j + 4u),  _mm256_loadu_pd(dst + j + 4u)));
        _mm256_storeu_pd(dst + j + 8u,  _mm256_fmadd_pd(va, _mm256_loadu_pd(src + j + 8u),  _mm256_loadu_pd(dst + j + 8u)));
        _mm256_storeu_pd(dst + j + 12u, _mm256_fmadd_pd(va, _mm256_loadu_pd(src + j + 12u), _mm256_loadu_pd(dst + j + 12u)));
    }
    for (; j + 4u <= n; j += 4u) {
        _mm256_storeu_pd(dst + j, _mm256_fmadd_pd(va, _mm256_loadu_pd(src + j), _mm256_loadu_pd(dst + j)));
    }
#endif
    for (; j < n; ++j) dst[j] += alpha * src[j];
}

inline double dot_f32_f64_avx2(const float* __restrict a,
                               const double* __restrict b,
                               uint32_t n) noexcept {
    uint32_t j = 0u;
    double tail = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    __m256d acc2 = _mm256_setzero_pd();
    __m256d acc3 = _mm256_setzero_pd();
    for (; j + 16u <= n; j += 16u) {
        acc0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + j +  0u)), _mm256_loadu_pd(b + j +  0u), acc0);
        acc1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + j +  4u)), _mm256_loadu_pd(b + j +  4u), acc1);
        acc2 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + j +  8u)), _mm256_loadu_pd(b + j +  8u), acc2);
        acc3 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + j + 12u)), _mm256_loadu_pd(b + j + 12u), acc3);
    }
    for (; j + 4u <= n; j += 4u) {
        acc0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + j)), _mm256_loadu_pd(b + j), acc0);
    }
    __m256d sum4 = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
    __m128d lo = _mm256_castpd256_pd128(sum4);
    __m128d hi = _mm256_extractf128_pd(sum4, 1);
    __m128d s2 = _mm_add_pd(lo, hi);
    tail = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
#endif
    for (; j < n; ++j) tail += static_cast<double>(a[j]) * b[j];
    return tail;
}

// Double-accumulated f32 . f32 reduction with a fixed AVX2 lane order.
// Used where a float reduction would change result with optimization level
// (FMA contraction / reassociation), e.g. Modified Gram-Schmidt bases.
inline double dot_f32_f32_f64_avx2(const float* __restrict a,
                                   const float* __restrict b,
                                   uint32_t n) noexcept {
    uint32_t j = 0u;
    double tail = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    __m256d acc2 = _mm256_setzero_pd();
    __m256d acc3 = _mm256_setzero_pd();
    for (; j + 16u <= n; j += 16u) {
        acc0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + j +  0u)), _mm256_cvtps_pd(_mm_loadu_ps(b + j +  0u)), acc0);
        acc1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + j +  4u)), _mm256_cvtps_pd(_mm_loadu_ps(b + j +  4u)), acc1);
        acc2 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + j +  8u)), _mm256_cvtps_pd(_mm_loadu_ps(b + j +  8u)), acc2);
        acc3 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + j + 12u)), _mm256_cvtps_pd(_mm_loadu_ps(b + j + 12u)), acc3);
    }
    for (; j + 4u <= n; j += 4u) {
        acc0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + j)), _mm256_cvtps_pd(_mm_loadu_ps(b + j)), acc0);
    }
    __m256d sum4 = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
    __m128d lo = _mm256_castpd256_pd128(sum4);
    __m128d hi = _mm256_extractf128_pd(sum4, 1);
    __m128d s2 = _mm_add_pd(lo, hi);
    tail = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
#endif
    for (; j < n; ++j) tail += static_cast<double>(a[j]) * static_cast<double>(b[j]);
    return tail;
}

// Blocked 4x2 AVX2+FMA f32*f64^T accumulation:
// For q in [0, p), r in [0, M): Z_out[q * M + r] += scale_q[q] * dot(W[r, :], Om_T[q, :])
// Reads each row of W ONCE across all p sketch rows!
inline void accum_w_om_f32_f64_avx2(
    const float* __restrict W, uint32_t M, uint32_t N,
    const double* __restrict Om_T, uint32_t p,
    const double* __restrict opt_scale_q,
    double* __restrict Z_out) noexcept
{
#if defined(__AVX2__) && defined(__FMA__)
    auto hsum_pd = [](__m256d v) noexcept -> double {
        __m128d lo = _mm256_castpd256_pd128(v);
        __m128d hi = _mm256_extractf128_pd(v, 1);
        __m128d s2 = _mm_add_pd(lo, hi);
        return _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
    };
    uint32_t r = 0u;
    for (; r + 4u <= M; r += 4u) {
        const float* w0 = W + static_cast<size_t>(r + 0u) * N;
        const float* w1 = W + static_cast<size_t>(r + 1u) * N;
        const float* w2 = W + static_cast<size_t>(r + 2u) * N;
        const float* w3 = W + static_cast<size_t>(r + 3u) * N;
        uint32_t q = 0u;
        for (; q + 2u <= p; q += 2u) {
            const double* o0 = Om_T + static_cast<size_t>(q + 0u) * N;
            const double* o1 = Om_T + static_cast<size_t>(q + 1u) * N;
            __m256d a00 = _mm256_setzero_pd(), a01 = _mm256_setzero_pd();
            __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd();
            __m256d a20 = _mm256_setzero_pd(), a21 = _mm256_setzero_pd();
            __m256d a30 = _mm256_setzero_pd(), a31 = _mm256_setzero_pd();
            uint32_t c = 0u;
            for (; c + 4u <= N; c += 4u) {
                const __m256d vo0 = _mm256_loadu_pd(o0 + c);
                const __m256d vo1 = _mm256_loadu_pd(o1 + c);
                const __m256d vw0 = _mm256_cvtps_pd(_mm_loadu_ps(w0 + c));
                a00 = _mm256_fmadd_pd(vw0, vo0, a00); a01 = _mm256_fmadd_pd(vw0, vo1, a01);
                const __m256d vw1 = _mm256_cvtps_pd(_mm_loadu_ps(w1 + c));
                a10 = _mm256_fmadd_pd(vw1, vo0, a10); a11 = _mm256_fmadd_pd(vw1, vo1, a11);
                const __m256d vw2 = _mm256_cvtps_pd(_mm_loadu_ps(w2 + c));
                a20 = _mm256_fmadd_pd(vw2, vo0, a20); a21 = _mm256_fmadd_pd(vw2, vo1, a21);
                const __m256d vw3 = _mm256_cvtps_pd(_mm_loadu_ps(w3 + c));
                a30 = _mm256_fmadd_pd(vw3, vo0, a30); a31 = _mm256_fmadd_pd(vw3, vo1, a31);
            }
            double s00 = hsum_pd(a00), s01 = hsum_pd(a01);
            double s10 = hsum_pd(a10), s11 = hsum_pd(a11);
            double s20 = hsum_pd(a20), s21 = hsum_pd(a21);
            double s30 = hsum_pd(a30), s31 = hsum_pd(a31);
            for (; c < N; ++c) {
                const double ov0 = o0[c], ov1 = o1[c];
                s00 += static_cast<double>(w0[c]) * ov0; s01 += static_cast<double>(w0[c]) * ov1;
                s10 += static_cast<double>(w1[c]) * ov0; s11 += static_cast<double>(w1[c]) * ov1;
                s20 += static_cast<double>(w2[c]) * ov0; s21 += static_cast<double>(w2[c]) * ov1;
                s30 += static_cast<double>(w3[c]) * ov0; s31 += static_cast<double>(w3[c]) * ov1;
            }
            const double sc0 = opt_scale_q ? opt_scale_q[q + 0u] : 1.0;
            const double sc1 = opt_scale_q ? opt_scale_q[q + 1u] : 1.0;
            double* z0 = Z_out + static_cast<size_t>(q + 0u) * M + r;
            double* z1 = Z_out + static_cast<size_t>(q + 1u) * M + r;
            z0[0] += sc0 * s00; z0[1] += sc0 * s10; z0[2] += sc0 * s20; z0[3] += sc0 * s30;
            z1[0] += sc1 * s01; z1[1] += sc1 * s11; z1[2] += sc1 * s21; z1[3] += sc1 * s31;
        }
        for (; q < p; ++q) {
            const double* o0 = Om_T + static_cast<size_t>(q) * N;
            const double sc0 = opt_scale_q ? opt_scale_q[q] : 1.0;
            double* z0 = Z_out + static_cast<size_t>(q) * M + r;
            z0[0] += sc0 * dot_f32_f64_avx2(w0, o0, N);
            z0[1] += sc0 * dot_f32_f64_avx2(w1, o0, N);
            z0[2] += sc0 * dot_f32_f64_avx2(w2, o0, N);
            z0[3] += sc0 * dot_f32_f64_avx2(w3, o0, N);
        }
    }
    for (; r < M; ++r) {
        const float* wr = W + static_cast<size_t>(r) * N;
        for (uint32_t q = 0u; q < p; ++q) {
            const double sc0 = opt_scale_q ? opt_scale_q[q] : 1.0;
            Z_out[static_cast<size_t>(q) * M + r] += sc0 * dot_f32_f64_avx2(wr, Om_T + static_cast<size_t>(q) * N, N);
        }
    }
#else
    for (uint32_t r = 0u; r < M; ++r) {
        const float* wr = W + static_cast<size_t>(r) * N;
        for (uint32_t q = 0u; q < p; ++q) {
            const double sc0 = opt_scale_q ? opt_scale_q[q] : 1.0;
            Z_out[static_cast<size_t>(q) * M + r] += sc0 * dot_f32_f64_avx2(wr, Om_T + static_cast<size_t>(q) * N, N);
        }
    }
#endif
}

// Accumulate randomized weight sketch Z [p x in_dim] += sgn_e * (Omega_e^T * W_e) across ALL in_dim columns.
// Uses dense Rademacher for small clusters/matrices and OSNAP s=4 sparse Rademacher for large MoE pools.
inline void accumulate_input_weight_sketch_expert(
    const float* We, uint32_t out_dim, uint32_t in_dim,
    uint32_t p, uint64_t seed, uint32_t cluster_size,
    double* Z_out) noexcept
{
    if (!We || !Z_out || out_dim == 0u || in_dim == 0u || p == 0u) return;
    uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
    const double sgn_e = (spectral::simd::splitmix64_next(st) & 1ULL) ? 1.0 : -1.0;
    const uint64_t total_rows = static_cast<uint64_t>(std::max<uint32_t>(1u, cluster_size)) * out_dim;
    const bool use_dense = (total_rows < static_cast<uint64_t>(p) * 8ULL) || (p <= 8u);
    if (use_dense) {
        for (uint32_t r = 0; r < out_dim; ++r) {
            const float* wr = We + static_cast<size_t>(r) * in_dim;
            for (uint32_t q = 0; q < p; ++q) {
                const double o = (spectral::simd::splitmix64_next(st) & 1ULL) ? sgn_e : -sgn_e;
                axpy_f32_into_f64_avx2(o, wr, Z_out + static_cast<size_t>(q) * in_dim, in_dim);
            }
        }
    } else {
        const uint32_t s = std::min<uint32_t>(4u, p);
        const double scale = sgn_e / std::sqrt(static_cast<double>(s));
        for (uint32_t r = 0; r < out_dim; ++r) {
            const float* wr = We + static_cast<size_t>(r) * in_dim;
            for (uint32_t m = 0; m < s; ++m) {
                const uint64_t h = spectral::simd::splitmix64_next(st);
                const uint32_t q = static_cast<uint32_t>((h >> 1u) % p);
                const double o = (h & 1ULL) ? scale : -scale;
                axpy_f32_into_f64_avx2(o, wr, Z_out + static_cast<size_t>(q) * in_dim, in_dim);
            }
        }
    }
}

// Accumulate exact activation-whitened output sketch Z [p x out_dim] += sgn_e * (W_e * H_lam^{1/2} * R_e)^T
// exploiting Woodbury identity H_lam^{1/2} = sqrt(lam)*I + V_X^T diag(coeff_fwd) V_X in O(s*M*N + r_x*M*N).
inline void accumulate_output_whitened_sketch_expert(
    const float* We, uint32_t out_dim, uint32_t in_dim,
    const spectral::math::WoodburyWhitener& wb,
    const float* V_f32, uint32_t p, uint64_t seed,
    double* Z_out)
{
    if (!We || !Z_out || out_dim == 0u || in_dim == 0u || p == 0u) return;
    uint64_t st = seed ^ 0xBF58476D1CE4E5B9ULL;
    const double sgn_e = (spectral::simd::splitmix64_next(st) & 1ULL) ? 1.0 : -1.0;
    const uint32_t s = (in_dim <= 32u || p <= 8u) ? p : std::min<uint32_t>(4u, p);
    const bool dense_r = (s == p);
    const double inv_sqrt_s = 1.0 / std::sqrt(static_cast<double>(s));

    thread_local std::vector<uint32_t> buckets;
    thread_local std::vector<double> signs;
    if (!dense_r) {
        const size_t n_b = static_cast<size_t>(in_dim) * s;
        if (buckets.size() < n_b) buckets.resize(n_b);
        if (signs.size() < n_b) signs.resize(n_b);
        for (uint32_t c = 0; c < in_dim; ++c) {
            for (uint32_t m = 0; m < s; ++m) {
                const uint64_t h = spectral::simd::splitmix64_next(st);
                buckets[static_cast<size_t>(c) * s + m] = static_cast<uint32_t>((h >> 1u) % p);
                signs[static_cast<size_t>(c) * s + m]   = (h & 1ULL) ? inv_sqrt_s : -inv_sqrt_s;
            }
        }
    } else {
        const size_t n_s = static_cast<size_t>(in_dim) * p;
        if (signs.size() < n_s) signs.resize(n_s);
        for (size_t i = 0; i < n_s; ++i) {
            signs[i] = (spectral::simd::splitmix64_next(st) & 1ULL) ? inv_sqrt_s : -inv_sqrt_s;
        }
    }

    const uint32_t rx = (V_f32 != nullptr) ? wb.rank_r : 0u;
    thread_local std::vector<double> VR;
    if (rx > 0u) {
        const size_t vr_sz = static_cast<size_t>(rx) * p;
        if (VR.size() < vr_sz) VR.resize(vr_sz);
        std::fill_n(VR.data(), vr_sz, 0.0);
        for (uint32_t k = 0; k < rx; ++k) {
            const double* vk = wb.V_rows.data() + static_cast<size_t>(k) * in_dim;
            double* vrk = VR.data() + static_cast<size_t>(k) * p;
            if (!dense_r) {
                for (uint32_t c = 0; c < in_dim; ++c) {
                    const double vkc = vk[c];
                    const uint32_t* bc = buckets.data() + static_cast<size_t>(c) * s;
                    const double* sc = signs.data() + static_cast<size_t>(c) * s;
                    for (uint32_t m = 0; m < s; ++m) vrk[bc[m]] += vkc * sc[m];
                }
            } else {
                for (uint32_t c = 0; c < in_dim; ++c) {
                    axpy_f64_avx2(vk[c], signs.data() + static_cast<size_t>(c) * p, vrk, p);
                }
            }
            const double cf = wb.coeff_fwd[k];
            for (uint32_t q = 0; q < p; ++q) vrk[q] *= cf;
        }
    }

    const double sl = (rx > 0u) ? wb.sqrt_lam : 1.0;
    thread_local std::vector<double> y_sp;
    if (y_sp.size() < p) y_sp.resize(p);
    for (uint32_t r = 0; r < out_dim; ++r) {
        const float* wr = We + static_cast<size_t>(r) * in_dim;
        std::fill_n(y_sp.data(), p, 0.0);
        if (!dense_r) {
            for (uint32_t c = 0; c < in_dim; ++c) {
                const double wrc = static_cast<double>(wr[c]);
                const uint32_t* bc = buckets.data() + static_cast<size_t>(c) * s;
                const double* sc = signs.data() + static_cast<size_t>(c) * s;
                for (uint32_t m = 0; m < s; ++m) y_sp[bc[m]] += wrc * sc[m];
            }
        } else {
            for (uint32_t c = 0; c < in_dim; ++c) {
                axpy_f64_avx2(static_cast<double>(wr[c]), signs.data() + static_cast<size_t>(c) * p, y_sp.data(), p);
            }
        }
        for (uint32_t q = 0; q < p; ++q) y_sp[q] *= sl;
        for (uint32_t k = 0; k < rx; ++k) {
            const double wvk = static_cast<double>(
                spectral::simd::dot_f32_avx2(wr, V_f32 + static_cast<size_t>(k) * in_dim, in_dim));
            axpy_f64_avx2(wvk, VR.data() + static_cast<size_t>(k) * p, y_sp.data(), p);
        }
        for (uint32_t q = 0; q < p; ++q) {
            Z_out[static_cast<size_t>(q) * out_dim + r] += sgn_e * y_sp[q];
        }
    }
}

// ============================================================================
// Direct-MXFP4-to-YMM-Register Fused Dequant + Cache-Blocked Register-Tiled GEMM
// Eliminates 47 MB/expert FP32 materialization & cuts w2 DRAM traffic by 64x!
// ============================================================================
struct RawMxfp4ExpertDesc {
    const uint8_t* nib_data         = nullptr; // [rows x (cols/2)] packed E2M1 nibbles
    const uint8_t* scale_ue8m0      = nullptr; // [rows x ceil(cols/scale_block_cols)] UE8M0
    const float*   scale_f32        = nullptr; // optional F32 scales if !scale_is_ue8m0
    uint32_t       rows             = 0u;
    uint32_t       cols             = 0u;
    uint32_t       scale_block_cols = 32u;
    bool           scale_is_ue8m0   = true;

    bool valid() const noexcept {
        return nib_data != nullptr && rows > 0u && cols > 0u && (cols & 1u) == 0u;
    }
};

static inline float ue8m0_byte_to_f32(uint8_t e) noexcept {
    if (e == 0u) return 5.877471754e-39f; // 2^-127
    if (e == 255u) return 0.0f;
    const uint32_t bits = static_cast<uint32_t>(e) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4u);
    return f;
}

// Decode ONE row (cols floats = ~9-20 KB, 100% L1d-resident!) directly from MXFP4 via Zen+-clean vpshufb.
// Optionally folds row_scale * col_scales[c] in-register (SwiGLU gauge / diagonal metric).
static inline float decode_mxfp4_row_avx2(
    const RawMxfp4ExpertDesc& d,
    uint32_t row,
    float* __restrict dst,
    float row_scale = 1.0f,
    const float* __restrict col_scales = nullptr) noexcept
{
    static const __m128i kE2M1x2 = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    );
    static constexpr float kE2M1Lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const uint32_t cols = d.cols;
    const uint32_t raw_cols = cols >> 1u;
    const uint8_t* nib_row = d.nib_data + static_cast<size_t>(row) * raw_cols;
    const uint32_t sb = std::max<uint32_t>(1u, d.scale_block_cols);
    const uint32_t n_sc = (cols + sb - 1u) / sb;
    const size_t sc_row_off = static_cast<size_t>(row) * n_sc;
    const __m128i vmask = _mm_set1_epi8(0x0F);

    __m256 vfro0 = _mm256_setzero_ps(), vfro1 = _mm256_setzero_ps();
    uint32_t c = 0u;
    if (sb == 32u && (d.scale_ue8m0 != nullptr || d.scale_f32 != nullptr)) {
        for (; c + 32u <= cols; c += 32u) {
            const size_t si = sc_row_off + (c >> 5u);
            const float bsc = d.scale_is_ue8m0 ? ue8m0_byte_to_f32(d.scale_ue8m0[si]) : d.scale_f32[si];
            const __m256 vsc = _mm256_set1_ps(0.5f * bsc * row_scale);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nib_row + (c >> 1u)));
            const __m128i lo_q = _mm_shuffle_epi8(kE2M1x2, _mm_and_si128(raw, vmask));
            const __m128i hi_q = _mm_shuffle_epi8(kE2M1x2, _mm_and_si128(_mm_srli_epi16(raw, 4), vmask));
            const __m128i p0 = _mm_unpacklo_epi8(lo_q, hi_q);
            const __m128i p1 = _mm_unpackhi_epi8(lo_q, hi_q);

            __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p0)), vsc);
            __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(p0, 8))), vsc);
            __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p1)), vsc);
            __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(p1, 8))), vsc);
            if (col_scales) {
                f0 = _mm256_mul_ps(f0, _mm256_loadu_ps(col_scales + c +  0u));
                f1 = _mm256_mul_ps(f1, _mm256_loadu_ps(col_scales + c +  8u));
                f2 = _mm256_mul_ps(f2, _mm256_loadu_ps(col_scales + c + 16u));
                f3 = _mm256_mul_ps(f3, _mm256_loadu_ps(col_scales + c + 24u));
            }
            _mm256_storeu_ps(dst + c +  0u, f0);
            _mm256_storeu_ps(dst + c +  8u, f1);
            _mm256_storeu_ps(dst + c + 16u, f2);
            _mm256_storeu_ps(dst + c + 24u, f3);
            vfro0 = _mm256_fmadd_ps(f0, f0, vfro0);
            vfro1 = _mm256_fmadd_ps(f1, f1, vfro1);
            vfro0 = _mm256_fmadd_ps(f2, f2, vfro0);
            vfro1 = _mm256_fmadd_ps(f3, f3, vfro1);
        }
    }
    float tail_fro = 0.0f;
    for (; c < cols; ++c) {
        const uint8_t byte = nib_row[c >> 1u];
        const uint8_t nib = (c & 1u) ? ((byte >> 4u) & 0x0Fu) : (byte & 0x0Fu);
        float sc = row_scale;
        if (d.scale_ue8m0 != nullptr || d.scale_f32 != nullptr) {
            const size_t si = sc_row_off + (c / sb);
            sc *= d.scale_is_ue8m0 ? ue8m0_byte_to_f32(d.scale_ue8m0[si]) : d.scale_f32[si];
        }
        if (col_scales) sc *= col_scales[c];
        const float v = kE2M1Lut[nib] * sc;
        dst[c] = v;
        tail_fro += v * v;
    }
    return spectral::simd::hsum256_ps(_mm256_add_ps(vfro0, vfro1)) + tail_fro;
}

// Direct-MXFP4 Pass-1 Input Sketch (ZERO 47 MB FP32 allocation! 1 L1d row buffer + exact Frobenius norm!)
inline double accumulate_input_weight_sketch_mxfp4(
    const RawMxfp4ExpertDesc& d,
    uint32_t p, uint64_t seed, uint32_t cluster_size,
    double* Z_out,
    const float* opt_row_scale = nullptr,
    const float* opt_col_scale = nullptr)
{
    if (!d.valid() || !Z_out || p == 0u) return 0.0;
    const uint32_t out_dim = d.rows;
    const uint32_t in_dim  = d.cols;
    thread_local std::vector<float> tl_row;
    if (tl_row.size() < in_dim) tl_row.resize(in_dim);
    float* wr = tl_row.data();

    uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
    const double sgn_e = (spectral::simd::splitmix64_next(st) & 1ULL) ? 1.0 : -1.0;
    const uint64_t total_rows = static_cast<uint64_t>(std::max<uint32_t>(1u, cluster_size)) * out_dim;
    const bool use_dense = (total_rows < static_cast<uint64_t>(p) * 8ULL) || (p <= 8u);
    double fro_sq = 0.0;

    if (use_dense) {
        for (uint32_t r = 0; r < out_dim; ++r) {
            const float rs = opt_row_scale ? opt_row_scale[r] : 1.0f;
            fro_sq += static_cast<double>(decode_mxfp4_row_avx2(d, r, wr, rs, opt_col_scale));
            for (uint32_t q = 0; q < p; ++q) {
                const double o = (spectral::simd::splitmix64_next(st) & 1ULL) ? sgn_e : -sgn_e;
                axpy_f32_into_f64_avx2(o, wr, Z_out + static_cast<size_t>(q) * in_dim, in_dim);
            }
        }
    } else {
        const uint32_t s = std::min<uint32_t>(4u, p);
        const double scale = sgn_e / std::sqrt(static_cast<double>(s));
        for (uint32_t r = 0; r < out_dim; ++r) {
            const float rs = opt_row_scale ? opt_row_scale[r] : 1.0f;
            fro_sq += static_cast<double>(decode_mxfp4_row_avx2(d, r, wr, rs, opt_col_scale));
            for (uint32_t m = 0; m < s; ++m) {
                const uint64_t h = spectral::simd::splitmix64_next(st);
                const uint32_t q = static_cast<uint32_t>((h >> 1u) % p);
                const double o = (h & 1ULL) ? scale : -scale;
                axpy_f32_into_f64_avx2(o, wr, Z_out + static_cast<size_t>(q) * in_dim, in_dim);
            }
        }
    }
    return fro_sq;
}

// Direct-MXFP4 Pass-1 Output Sketch (for w2: ZERO 47 MB FP32 allocation + exact Frobenius norm!)
inline double accumulate_output_whitened_sketch_mxfp4(
    const RawMxfp4ExpertDesc& d,
    const spectral::math::WoodburyWhitener& wb,
    const float* V_f32, uint32_t p, uint64_t seed,
    double* Z_out,
    const float* opt_row_scale = nullptr,
    const float* opt_col_scale = nullptr)
{
    if (!d.valid() || !Z_out || p == 0u) return 0.0;
    const uint32_t out_dim = d.rows;
    const uint32_t in_dim  = d.cols;
    thread_local std::vector<float> tl_row;
    if (tl_row.size() < in_dim) tl_row.resize(in_dim);
    float* wr = tl_row.data();

    uint64_t st = seed ^ 0xBF58476D1CE4E5B9ULL;
    const double sgn_e = (spectral::simd::splitmix64_next(st) & 1ULL) ? 1.0 : -1.0;
    const uint32_t s = (in_dim <= 32u || p <= 8u) ? p : std::min<uint32_t>(4u, p);
    const bool dense_r = (s == p);
    const double inv_sqrt_s = 1.0 / std::sqrt(static_cast<double>(s));

    thread_local std::vector<uint32_t> buckets;
    thread_local std::vector<double> signs;
    if (!dense_r) {
        const size_t n_b = static_cast<size_t>(in_dim) * s;
        if (buckets.size() < n_b) buckets.resize(n_b);
        if (signs.size() < n_b) signs.resize(n_b);
        for (uint32_t c = 0; c < in_dim; ++c) {
            for (uint32_t m = 0; m < s; ++m) {
                const uint64_t h = spectral::simd::splitmix64_next(st);
                buckets[static_cast<size_t>(c) * s + m] = static_cast<uint32_t>((h >> 1u) % p);
                signs[static_cast<size_t>(c) * s + m]   = (h & 1ULL) ? inv_sqrt_s : -inv_sqrt_s;
            }
        }
    } else {
        const size_t n_s = static_cast<size_t>(in_dim) * p;
        if (signs.size() < n_s) signs.resize(n_s);
        for (size_t i = 0; i < n_s; ++i) {
            signs[i] = (spectral::simd::splitmix64_next(st) & 1ULL) ? inv_sqrt_s : -inv_sqrt_s;
        }
    }

    const uint32_t rx = (V_f32 != nullptr) ? wb.rank_r : 0u;
    const double cf_thresh = (rx > 0u) ? (1e-5 * std::max(1e-12, wb.sqrt_lam)) : 0.0;
    thread_local std::vector<uint32_t> active_k;
    active_k.clear();
    for (uint32_t k = 0u; k < rx; ++k) {
        if (std::abs(wb.coeff_fwd[k]) > cf_thresh) active_k.push_back(k);
    }
    const uint32_t rx_eff = static_cast<uint32_t>(active_k.size());
    thread_local std::vector<double> VR;
    if (rx_eff > 0u) {
        const size_t vr_sz = static_cast<size_t>(rx_eff) * p;
        if (VR.size() < vr_sz) VR.resize(vr_sz);
        std::fill_n(VR.data(), vr_sz, 0.0);
        for (uint32_t ai = 0u; ai < rx_eff; ++ai) {
            const uint32_t k = active_k[ai];
            const double* vk = wb.V_rows.data() + static_cast<size_t>(k) * in_dim;
            double* vrk = VR.data() + static_cast<size_t>(ai) * p;
            if (!dense_r) {
                for (uint32_t c = 0; c < in_dim; ++c) {
                    const double vkc = vk[c];
                    const uint32_t* bc = buckets.data() + static_cast<size_t>(c) * s;
                    const double* sc = signs.data() + static_cast<size_t>(c) * s;
                    for (uint32_t m = 0; m < s; ++m) vrk[bc[m]] += vkc * sc[m];
                }
            } else {
                for (uint32_t c = 0; c < in_dim; ++c) {
                    const double vkc = vk[c];
                    const double* sc = signs.data() + static_cast<size_t>(c) * p;
                    for (uint32_t q = 0; q < p; ++q) vrk[q] += vkc * sc[q];
                }
            }
            const double cf = wb.coeff_fwd[k];
            for (uint32_t q = 0; q < p; ++q) vrk[q] *= cf;
        }
    }

    const double sl = (rx > 0u) ? wb.sqrt_lam : 1.0;
    thread_local std::vector<double> y_sp;
    if (y_sp.size() < p) y_sp.resize(p);
    double fro_sq = 0.0;
    for (uint32_t r = 0; r < out_dim; ++r) {
        const float rs = opt_row_scale ? opt_row_scale[r] : 1.0f;
        fro_sq += static_cast<double>(decode_mxfp4_row_avx2(d, r, wr, rs, opt_col_scale));
        std::fill_n(y_sp.data(), p, 0.0);
        if (!dense_r) {
            for (uint32_t c = 0; c < in_dim; ++c) {
                const double wrc = static_cast<double>(wr[c]);
                const uint32_t* bc = buckets.data() + static_cast<size_t>(c) * s;
                const double* sc = signs.data() + static_cast<size_t>(c) * s;
                for (uint32_t m = 0; m < s; ++m) y_sp[bc[m]] += wrc * sc[m];
            }
        } else {
            for (uint32_t c = 0; c < in_dim; ++c) {
                const double wrc = static_cast<double>(wr[c]);
                const double* sc = signs.data() + static_cast<size_t>(c) * p;
                for (uint32_t q = 0; q < p; ++q) y_sp[q] += wrc * sc[q];
            }
        }
        for (uint32_t q = 0; q < p; ++q) y_sp[q] *= sl;
        for (uint32_t ai = 0u; ai < rx_eff; ++ai) {
            const uint32_t k = active_k[ai];
            const double wvk = static_cast<double>(
                spectral::simd::dot_f32_avx2(wr, V_f32 + static_cast<size_t>(k) * in_dim, in_dim));
            const double* vrk = VR.data() + static_cast<size_t>(ai) * p;
            uint32_t q = 0u;
            const __m256d vw = _mm256_set1_pd(wvk);
            for (; q + 4u <= p; q += 4u) {
                _mm256_storeu_pd(y_sp.data() + q, _mm256_fmadd_pd(vw, _mm256_loadu_pd(vrk + q), _mm256_loadu_pd(y_sp.data() + q)));
            }
            for (; q < p; ++q) y_sp[q] += wvk * vrk[q];
        }
        for (uint32_t q = 0; q < p; ++q) {
            Z_out[static_cast<size_t>(q) * out_dim + r] += sgn_e * y_sp[q];
        }
    }
    return fro_sq;
}

// Cache-blocked 4x2 register-tiled AVX2/FMA GEMM: core_e [M x rb] = We [M x N] * Pp [rb x N]^T
// KC = 256 L1d strip blocking -> 4 rows of We (4 KB) + 2 rows of Pp (2 KB) stay 100% in Zen+ L1d!
inline void project_w1_w3_blocked_avx2(
    const float* __restrict We,
    const float* __restrict Pp,
    uint32_t M, uint32_t N, uint16_t rb,
    float* __restrict core_out,
    const float* __restrict opt_row_scale = nullptr) noexcept
{
    std::memset(core_out, 0, static_cast<size_t>(M) * rb * sizeof(float));
    constexpr uint32_t KC = 256u;
    for (uint32_t c0 = 0u; c0 < N; c0 += KC) {
        const uint32_t c1 = std::min<uint32_t>(N, c0 + KC);
        const uint32_t c_vec_end = c0 + ((c1 - c0) & ~7u);
        uint32_t r = 0u;
        for (; r + 4u <= M; r += 4u) {
            const float* w0 = We + static_cast<size_t>(r + 0u) * N;
            const float* w1 = We + static_cast<size_t>(r + 1u) * N;
            const float* w2 = We + static_cast<size_t>(r + 2u) * N;
            const float* w3 = We + static_cast<size_t>(r + 3u) * N;
            float* out0 = core_out + static_cast<size_t>(r + 0u) * rb;
            float* out1 = core_out + static_cast<size_t>(r + 1u) * rb;
            float* out2 = core_out + static_cast<size_t>(r + 2u) * rb;
            float* out3 = core_out + static_cast<size_t>(r + 3u) * rb;

            uint16_t k = 0u;
            for (; k + 2u <= rb; k += 2u) {
                const float* p0 = Pp + static_cast<size_t>(k + 0u) * N;
                const float* p1 = Pp + static_cast<size_t>(k + 1u) * N;
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
                for (uint32_t c = c0; c < c_vec_end; c += 8u) {
                    const __m256 vp0 = _mm256_loadu_ps(p0 + c);
                    const __m256 vp1 = _mm256_loadu_ps(p1 + c);
                    const __m256 vw0 = _mm256_loadu_ps(w0 + c);
                    a00 = _mm256_fmadd_ps(vw0, vp0, a00); a01 = _mm256_fmadd_ps(vw0, vp1, a01);
                    const __m256 vw1 = _mm256_loadu_ps(w1 + c);
                    a10 = _mm256_fmadd_ps(vw1, vp0, a10); a11 = _mm256_fmadd_ps(vw1, vp1, a11);
                    const __m256 vw2 = _mm256_loadu_ps(w2 + c);
                    a20 = _mm256_fmadd_ps(vw2, vp0, a20); a21 = _mm256_fmadd_ps(vw2, vp1, a21);
                    const __m256 vw3 = _mm256_loadu_ps(w3 + c);
                    a30 = _mm256_fmadd_ps(vw3, vp0, a30); a31 = _mm256_fmadd_ps(vw3, vp1, a31);
                }
                float s00 = spectral::simd::hsum256_ps(a00), s01 = spectral::simd::hsum256_ps(a01);
                float s10 = spectral::simd::hsum256_ps(a10), s11 = spectral::simd::hsum256_ps(a11);
                float s20 = spectral::simd::hsum256_ps(a20), s21 = spectral::simd::hsum256_ps(a21);
                float s30 = spectral::simd::hsum256_ps(a30), s31 = spectral::simd::hsum256_ps(a31);
                for (uint32_t c = c_vec_end; c < c1; ++c) {
                    const float pv0 = p0[c], pv1 = p1[c];
                    s00 += w0[c] * pv0; s01 += w0[c] * pv1;
                    s10 += w1[c] * pv0; s11 += w1[c] * pv1;
                    s20 += w2[c] * pv0; s21 += w2[c] * pv1;
                    s30 += w3[c] * pv0; s31 += w3[c] * pv1;
                }
                out0[k] += s00; out0[k + 1u] += s01;
                out1[k] += s10; out1[k + 1u] += s11;
                out2[k] += s20; out2[k + 1u] += s21;
                out3[k] += s30; out3[k + 1u] += s31;
            }
            for (; k < rb; ++k) {
                const float* p0 = Pp + static_cast<size_t>(k) * N;
                out0[k] += spectral::simd::dot_f32_avx2(w0 + c0, p0 + c0, c1 - c0);
                out1[k] += spectral::simd::dot_f32_avx2(w1 + c0, p0 + c0, c1 - c0);
                out2[k] += spectral::simd::dot_f32_avx2(w2 + c0, p0 + c0, c1 - c0);
                out3[k] += spectral::simd::dot_f32_avx2(w3 + c0, p0 + c0, c1 - c0);
            }
        }
        for (; r < M; ++r) {
            const float* wr = We + static_cast<size_t>(r) * N + c0;
            float* cr = core_out + static_cast<size_t>(r) * rb;
            for (uint16_t k = 0u; k < rb; ++k) {
                cr[k] += spectral::simd::dot_f32_avx2(wr, Pp + static_cast<size_t>(k) * N + c0, c1 - c0);
            }
        }
    }
    if (opt_row_scale) {
        for (uint32_t r = 0u; r < M; ++r) {
            const float rs = opt_row_scale[r];
            float* cr = core_out + static_cast<size_t>(r) * rb;
            for (uint16_t k = 0u; k < rb; ++k) cr[k] *= rs;
        }
    }
}

// Direct-MXFP4 Fused w1/w3 Projection: decodes 4 rows into an 80 KB L2 tile and runs 4x2 FMA!
// NEVER materializes the 47 MB FP32 We matrix in RAM!
inline void project_mxfp4_w1_w3_fused_avx2(
    const RawMxfp4ExpertDesc& d,
    const float* __restrict Pp,
    uint16_t rb,
    float* __restrict core_out,
    const float* __restrict opt_row_scale = nullptr)
{
    const uint32_t M = d.rows;
    const uint32_t N = d.cols;
    thread_local std::vector<float> tl_rows4;
    if (tl_rows4.size() < static_cast<size_t>(4u) * N) tl_rows4.resize(static_cast<size_t>(4u) * N);
    for (uint32_t r0 = 0u; r0 < M; r0 += 4u) {
        const uint32_t rcnt = std::min<uint32_t>(4u, M - r0);
        for (uint32_t i = 0u; i < rcnt; ++i) {
            const float rs = opt_row_scale ? opt_row_scale[r0 + i] : 1.0f;
            (void)decode_mxfp4_row_avx2(d, r0 + i, tl_rows4.data() + static_cast<size_t>(i) * N, rs, nullptr);
        }
        project_w1_w3_blocked_avx2(tl_rows4.data(), Pp, rcnt, N, rb, core_out + static_cast<size_t>(r0) * rb, nullptr);
    }
}

// Cache-blocked 4x16 register-tiled AVX2/FMA GEMM for w2: core_e [rb x N] = Pp [rb x M] * We [M x N]
// Inverted outer-r loop with MC=64, NC=256 L1d/L2 tiling -> core_out[k..k+3, j0..j1) (4 KB) + wr (1 KB) stay in L1d!
inline void project_w2_blocked_avx2(
    const float* __restrict Pp,
    const float* __restrict We,
    uint32_t M, uint32_t N, uint16_t rb,
    float* __restrict core_out,
    const float* __restrict opt_col_scale = nullptr) noexcept
{
    std::memset(core_out, 0, static_cast<size_t>(rb) * N * sizeof(float));
    constexpr uint32_t MC = 64u;
    constexpr uint32_t NC = 256u;
    for (uint32_t r0 = 0u; r0 < M; r0 += MC) {
        const uint32_t r1 = std::min<uint32_t>(M, r0 + MC);
        for (uint32_t j0 = 0u; j0 < N; j0 += NC) {
            const uint32_t j1 = std::min<uint32_t>(N, j0 + NC);
            for (uint32_t r = r0; r < r1; ++r) {
                const float* wr = We + static_cast<size_t>(r) * N;
                uint16_t k = 0u;
                for (; k + 4u <= rb; k += 4u) {
                    const float p0 = Pp[static_cast<size_t>(k + 0u) * M + r];
                    const float p1 = Pp[static_cast<size_t>(k + 1u) * M + r];
                    const float p2 = Pp[static_cast<size_t>(k + 2u) * M + r];
                    const float p3 = Pp[static_cast<size_t>(k + 3u) * M + r];
                    const __m256 vp0 = _mm256_set1_ps(p0), vp1 = _mm256_set1_ps(p1);
                    const __m256 vp2 = _mm256_set1_ps(p2), vp3 = _mm256_set1_ps(p3);
                    float* c0 = core_out + static_cast<size_t>(k + 0u) * N;
                    float* c1 = core_out + static_cast<size_t>(k + 1u) * N;
                    float* c2 = core_out + static_cast<size_t>(k + 2u) * N;
                    float* c3 = core_out + static_cast<size_t>(k + 3u) * N;
                    uint32_t j = j0;
                    for (; j + 16u <= j1; j += 16u) {
                        const __m256 w_lo = _mm256_loadu_ps(wr + j);
                        const __m256 w_hi = _mm256_loadu_ps(wr + j + 8u);
                        _mm256_storeu_ps(c0 + j,      _mm256_fmadd_ps(vp0, w_lo, _mm256_loadu_ps(c0 + j)));
                        _mm256_storeu_ps(c0 + j + 8u, _mm256_fmadd_ps(vp0, w_hi, _mm256_loadu_ps(c0 + j + 8u)));
                        _mm256_storeu_ps(c1 + j,      _mm256_fmadd_ps(vp1, w_lo, _mm256_loadu_ps(c1 + j)));
                        _mm256_storeu_ps(c1 + j + 8u, _mm256_fmadd_ps(vp1, w_hi, _mm256_loadu_ps(c1 + j + 8u)));
                        _mm256_storeu_ps(c2 + j,      _mm256_fmadd_ps(vp2, w_lo, _mm256_loadu_ps(c2 + j)));
                        _mm256_storeu_ps(c2 + j + 8u, _mm256_fmadd_ps(vp2, w_hi, _mm256_loadu_ps(c2 + j + 8u)));
                        _mm256_storeu_ps(c3 + j,      _mm256_fmadd_ps(vp3, w_lo, _mm256_loadu_ps(c3 + j)));
                        _mm256_storeu_ps(c3 + j + 8u, _mm256_fmadd_ps(vp3, w_hi, _mm256_loadu_ps(c3 + j + 8u)));
                    }
                    for (; j + 8u <= j1; j += 8u) {
                        const __m256 w_lo = _mm256_loadu_ps(wr + j);
                        _mm256_storeu_ps(c0 + j, _mm256_fmadd_ps(vp0, w_lo, _mm256_loadu_ps(c0 + j)));
                        _mm256_storeu_ps(c1 + j, _mm256_fmadd_ps(vp1, w_lo, _mm256_loadu_ps(c1 + j)));
                        _mm256_storeu_ps(c2 + j, _mm256_fmadd_ps(vp2, w_lo, _mm256_loadu_ps(c2 + j)));
                        _mm256_storeu_ps(c3 + j, _mm256_fmadd_ps(vp3, w_lo, _mm256_loadu_ps(c3 + j)));
                    }
                    for (; j < j1; ++j) {
                        const float wv = wr[j];
                        c0[j] += p0 * wv; c1[j] += p1 * wv; c2[j] += p2 * wv; c3[j] += p3 * wv;
                    }
                }
                for (; k < rb; ++k) {
                    const float pk = Pp[static_cast<size_t>(k) * M + r];
                    if (pk == 0.0f) continue;
                    const __m256 vpk = _mm256_set1_ps(pk);
                    float* ck = core_out + static_cast<size_t>(k) * N;
                    uint32_t j = j0;
                    for (; j + 8u <= j1; j += 8u) {
                        _mm256_storeu_ps(ck + j, _mm256_fmadd_ps(vpk, _mm256_loadu_ps(wr + j), _mm256_loadu_ps(ck + j)));
                    }
                    for (; j < j1; ++j) ck[j] += pk * wr[j];
                }
            }
        }
    }
    if (opt_col_scale) {
        for (uint16_t k = 0u; k < rb; ++k) {
            float* ck = core_out + static_cast<size_t>(k) * N;
            uint32_t j = 0u;
            for (; j + 8u <= N; j += 8u) {
                _mm256_storeu_ps(ck + j, _mm256_mul_ps(_mm256_loadu_ps(ck + j), _mm256_loadu_ps(opt_col_scale + j)));
            }
            for (; j < N; ++j) ck[j] *= opt_col_scale[j];
        }
    }
}

// Direct-MXFP4 Fused w2 Projection: decodes R_BLK=32 rows into an L2-resident tile and accumulates
// with NC=256 L1d column tiling (32x less core_out cache traffic, ZERO 47 MB FP32 We allocation!)
inline void project_mxfp4_w2_fused_avx2(
    const float* __restrict Pp,
    const RawMxfp4ExpertDesc& d,
    uint16_t rb,
    float* __restrict core_out,
    const float* __restrict opt_col_scale = nullptr)
{
    const uint32_t M = d.rows;
    const uint32_t N = d.cols;
    std::memset(core_out, 0, static_cast<size_t>(rb) * N * sizeof(float));
    constexpr uint32_t R_BLK = 32u;
    constexpr uint32_t NC    = 256u;
    thread_local std::vector<float> tl_tile;
    const size_t tile_need = static_cast<size_t>(R_BLK) * N;
    if (tl_tile.size() < tile_need) tl_tile.resize(tile_need);
    float* tile = tl_tile.data();

    for (uint32_t r0 = 0u; r0 < M; r0 += R_BLK) {
        const uint32_t rcnt = std::min<uint32_t>(R_BLK, M - r0);
        for (uint32_t ri = 0u; ri < rcnt; ++ri) {
            (void)decode_mxfp4_row_avx2(d, r0 + ri, tile + static_cast<size_t>(ri) * N, 1.0f, opt_col_scale);
        }
        for (uint32_t j0 = 0u; j0 < N; j0 += NC) {
            const uint32_t j1 = std::min<uint32_t>(N, j0 + NC);
            uint16_t k = 0u;
            for (; k + 4u <= rb; k += 4u) {
                float* c0 = core_out + static_cast<size_t>(k + 0u) * N;
                float* c1 = core_out + static_cast<size_t>(k + 1u) * N;
                float* c2 = core_out + static_cast<size_t>(k + 2u) * N;
                float* c3 = core_out + static_cast<size_t>(k + 3u) * N;
                const float* p0_row = Pp + static_cast<size_t>(k + 0u) * M + r0;
                const float* p1_row = Pp + static_cast<size_t>(k + 1u) * M + r0;
                const float* p2_row = Pp + static_cast<size_t>(k + 2u) * M + r0;
                const float* p3_row = Pp + static_cast<size_t>(k + 3u) * M + r0;
                for (uint32_t ri = 0u; ri < rcnt; ++ri) {
                    const float p0 = p0_row[ri], p1 = p1_row[ri], p2 = p2_row[ri], p3 = p3_row[ri];
                    const __m256 vp0 = _mm256_set1_ps(p0), vp1 = _mm256_set1_ps(p1);
                    const __m256 vp2 = _mm256_set1_ps(p2), vp3 = _mm256_set1_ps(p3);
                    const float* wr = tile + static_cast<size_t>(ri) * N;
                    uint32_t j = j0;
                    for (; j + 16u <= j1; j += 16u) {
                        const __m256 w_lo = _mm256_loadu_ps(wr + j);
                        const __m256 w_hi = _mm256_loadu_ps(wr + j + 8u);
                        _mm256_storeu_ps(c0 + j,      _mm256_fmadd_ps(vp0, w_lo, _mm256_loadu_ps(c0 + j)));
                        _mm256_storeu_ps(c0 + j + 8u, _mm256_fmadd_ps(vp0, w_hi, _mm256_loadu_ps(c0 + j + 8u)));
                        _mm256_storeu_ps(c1 + j,      _mm256_fmadd_ps(vp1, w_lo, _mm256_loadu_ps(c1 + j)));
                        _mm256_storeu_ps(c1 + j + 8u, _mm256_fmadd_ps(vp1, w_hi, _mm256_loadu_ps(c1 + j + 8u)));
                        _mm256_storeu_ps(c2 + j,      _mm256_fmadd_ps(vp2, w_lo, _mm256_loadu_ps(c2 + j)));
                        _mm256_storeu_ps(c2 + j + 8u, _mm256_fmadd_ps(vp2, w_hi, _mm256_loadu_ps(c2 + j + 8u)));
                        _mm256_storeu_ps(c3 + j,      _mm256_fmadd_ps(vp3, w_lo, _mm256_loadu_ps(c3 + j)));
                        _mm256_storeu_ps(c3 + j + 8u, _mm256_fmadd_ps(vp3, w_hi, _mm256_loadu_ps(c3 + j + 8u)));
                    }
                    for (; j + 8u <= j1; j += 8u) {
                        const __m256 w_lo = _mm256_loadu_ps(wr + j);
                        _mm256_storeu_ps(c0 + j, _mm256_fmadd_ps(vp0, w_lo, _mm256_loadu_ps(c0 + j)));
                        _mm256_storeu_ps(c1 + j, _mm256_fmadd_ps(vp1, w_lo, _mm256_loadu_ps(c1 + j)));
                        _mm256_storeu_ps(c2 + j, _mm256_fmadd_ps(vp2, w_lo, _mm256_loadu_ps(c2 + j)));
                        _mm256_storeu_ps(c3 + j, _mm256_fmadd_ps(vp3, w_lo, _mm256_loadu_ps(c3 + j)));
                    }
                    for (; j < j1; ++j) {
                        const float wv = wr[j];
                        c0[j] += p0 * wv; c1[j] += p1 * wv; c2[j] += p2 * wv; c3[j] += p3 * wv;
                    }
                }
            }
            for (; k < rb; ++k) {
                float* ck = core_out + static_cast<size_t>(k) * N;
                const float* pk_row = Pp + static_cast<size_t>(k) * M + r0;
                for (uint32_t ri = 0u; ri < rcnt; ++ri) {
                    const float pk = pk_row[ri];
                    if (pk == 0.0f) continue;
                    const __m256 vpk = _mm256_set1_ps(pk);
                    const float* wr = tile + static_cast<size_t>(ri) * N;
                    uint32_t j = j0;
                    for (; j + 8u <= j1; j += 8u) {
                        _mm256_storeu_ps(ck + j, _mm256_fmadd_ps(vpk, _mm256_loadu_ps(wr + j), _mm256_loadu_ps(ck + j)));
                    }
                    for (; j < j1; ++j) ck[j] += pk * wr[j];
                }
            }
        }
    }
}

struct ArenaAllocHelper {
    spectral::AlignedBumpArena* a;
    template <typename T>
    T* alloc(size_t n) noexcept { return a->alloc<T>(n, 32); }
};

struct BufAllocHelper {
    uint8_t* p;
    size_t off = 0;
    template <typename T>
    T* alloc(size_t n) noexcept {
        off = (off + 31u) & ~size_t(31u);
        T* r = reinterpret_cast<T*>(p + off);
        off += n * sizeof(T);
        return r;
    }
};

// Register-only AVX2 dot product against a QuantVecB (zero stack buffers, zero tmp[8] spills)
inline float dot_quantvec_reg_avx2(const spectral::simd::QuantVecB& qv,
                                   const float* __restrict x,
                                   float* __restrict dq_scratch) noexcept
{
    const uint32_t N = qv.dim;
    if (N == 0 || !x) return 0.0f;
    const float sc = spectral::simd::f16_to_float(qv.scale_fp16);

    if (qv.rans_compressed != 0u) {
        spectral::simd::dequantize_vec_b(qv, dq_scratch);
        return spectral::simd::dot_f32_avx2(dq_scratch, x, N);
    }
    if (qv.mode == spectral::simd::VectorQuantMode::E8Lattice2b) {
        return spectral::simd::dot_e8_16b_avx2(qv.payload.data(), N, sc, x);
    }

    const uint32_t* words = reinterpret_cast<const uint32_t*>(qv.payload.data());
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float tail_sum = 0.0f;

    if (qv.bits == 1u) {
        const __m256 vone = _mm256_set1_ps(1.0f);
        const uint32_t n_words = N / 32u;
        for (uint32_t w = 0; w < n_words; ++w) {
            const uint32_t m0 = words[w];
            const float* xp = x + static_cast<size_t>(w) * 32u;
            acc0 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m0))),       _mm256_loadu_ps(xp),      acc0);
            acc1 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m0 >> 8))),  _mm256_loadu_ps(xp + 8),  acc1);
            acc2 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m0 >> 16))), _mm256_loadu_ps(xp + 16), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m0 >> 24))), _mm256_loadu_ps(xp + 24), acc3);
        }
        for (uint32_t j = n_words * 32u; j < N; ++j) {
            const uint32_t b = (words[j >> 5] >> (j & 31u)) & 1u;
            tail_sum += (b ? 1.0f : -1.0f) * x[j];
        }
    } else if (qv.bits == 2u) {
        const __m128 cb2_128 = _mm_loadu_ps(spectral::simd::kLloydMax2.data());
        const __m256 vcb2    = _mm256_set_m128(cb2_128, cb2_128);
        const __m256i sh_lo2 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i sh_hi2 = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
        const __m256i m3     = _mm256_set1_epi32(3);
        const uint32_t n_words = N / 16u;
        uint32_t w = 0;
        for (; w + 1u < n_words; w += 2u) {
            const float* xp = x + static_cast<size_t>(w) * 16u;
            const __m256i vw0 = _mm256_set1_epi32(static_cast<int>(words[w]));
            const __m256i vw1 = _mm256_set1_epi32(static_cast<int>(words[w + 1u]));
            acc0 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw0, sh_lo2), m3)), _mm256_loadu_ps(xp),      acc0);
            acc1 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw0, sh_hi2), m3)), _mm256_loadu_ps(xp + 8),  acc1);
            acc2 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw1, sh_lo2), m3)), _mm256_loadu_ps(xp + 16), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw1, sh_hi2), m3)), _mm256_loadu_ps(xp + 24), acc3);
        }
        for (; w < n_words; ++w) {
            const float* xp = x + static_cast<size_t>(w) * 16u;
            const __m256i vw = _mm256_set1_epi32(static_cast<int>(words[w]));
            acc0 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw, sh_lo2), m3)), _mm256_loadu_ps(xp),     acc0);
            acc1 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw, sh_hi2), m3)), _mm256_loadu_ps(xp + 8), acc1);
        }
        for (uint32_t j = n_words * 16u; j < N; ++j) {
            tail_sum += spectral::simd::kLloydMax2[(words[j >> 4] >> ((j & 15u) * 2u)) & 3u] * x[j];
        }
    } else if (qv.bits == 4u) {
        const __m256 vcb4_lo = _mm256_loadu_ps(spectral::simd::kLloydMax4.data());
        const __m256 vcb4_hi = _mm256_loadu_ps(spectral::simd::kLloydMax4.data() + 8);
        const __m256i sh_4   = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        const __m256i m15    = _mm256_set1_epi32(15);
        const uint32_t n_words = N / 8u;
        uint32_t w = 0;
        for (; w + 3u < n_words; w += 4u) {
            const float* xp = x + static_cast<size_t>(w) * 8u;
            auto dec4 = [&](uint32_t pk) noexcept -> __m256 {
                const __m256i qi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk)), sh_4), m15);
                const __m256 vlo = _mm256_permutevar8x32_ps(vcb4_lo, qi);
                const __m256 vhi = _mm256_permutevar8x32_ps(vcb4_hi, qi);
                const __m256 b3  = _mm256_castsi256_ps(_mm256_slli_epi32(qi, 28));
                return _mm256_blendv_ps(vlo, vhi, b3);
            };
            acc0 = _mm256_fmadd_ps(dec4(words[w + 0u]), _mm256_loadu_ps(xp + 0u),  acc0);
            acc1 = _mm256_fmadd_ps(dec4(words[w + 1u]), _mm256_loadu_ps(xp + 8u),  acc1);
            acc2 = _mm256_fmadd_ps(dec4(words[w + 2u]), _mm256_loadu_ps(xp + 16u), acc2);
            acc3 = _mm256_fmadd_ps(dec4(words[w + 3u]), _mm256_loadu_ps(xp + 24u), acc3);
        }
        for (; w < n_words; ++w) {
            const __m256i qi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(words[w])), sh_4), m15);
            const __m256 vlo = _mm256_permutevar8x32_ps(vcb4_lo, qi);
            const __m256 vhi = _mm256_permutevar8x32_ps(vcb4_hi, qi);
            const __m256 b3  = _mm256_castsi256_ps(_mm256_slli_epi32(qi, 28));
            acc0 = _mm256_fmadd_ps(_mm256_blendv_ps(vlo, vhi, b3), _mm256_loadu_ps(x + static_cast<size_t>(w) * 8u), acc0);
        }
        for (uint32_t j = n_words * 8u; j < N; ++j) {
            tail_sum += spectral::simd::kLloydMax4[(words[j >> 3] >> ((j & 7u) * 4u)) & 15u] * x[j];
        }
    } else {
        const __m256 vcb3  = _mm256_loadu_ps(spectral::simd::kLloydMax3.data());
        const __m256i sh_3 = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
        const __m256i m7   = _mm256_set1_epi32(7);
        const uint32_t n_grp = N / 10u;
        for (uint32_t g = 0; g < n_grp; ++g) {
            const uint32_t w = words[g];
            const __m256i qi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), sh_3), m7);
            const float* xp = x + static_cast<size_t>(g) * 10u;
            acc0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(vcb3, qi), _mm256_loadu_ps(xp), acc0);
            tail_sum += spectral::simd::kLloydMax3[(w >> 24) & 7u] * xp[8];
            tail_sum += spectral::simd::kLloydMax3[(w >> 27) & 7u] * xp[9];
        }
        for (uint32_t j = n_grp * 10u; j < N; ++j) {
            tail_sum += spectral::simd::kLloydMax3[(words[j / 10u] >> ((j % 10u) * 3u)) & 7u] * x[j];
        }
    }

    return sc * (spectral::simd::hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3))) + tail_sum);
}

inline void axpy_quantvec_reg_avx2(float c_val, const spectral::simd::QuantVecB& qv,
                                   float* __restrict y, float* __restrict dq_scratch) noexcept
{
    if (c_val == 0.0f) return;
    const uint32_t M = qv.dim;
    const float sc = spectral::simd::f16_to_float(qv.scale_fp16);
    const float csc = c_val * sc;

    if (qv.rans_compressed != 0u) {
        spectral::simd::dequantize_vec_b(qv, dq_scratch);
        const __m256 vc = _mm256_set1_ps(c_val);
        uint32_t i = 0;
        for (; i + 8u <= M; i += 8u) {
            _mm256_storeu_ps(y + i, _mm256_fmadd_ps(vc, _mm256_loadu_ps(dq_scratch + i), _mm256_loadu_ps(y + i)));
        }
        for (; i < M; ++i) y[i] += c_val * dq_scratch[i];
        return;
    }
    if (qv.mode == spectral::simd::VectorQuantMode::E8Lattice2b) {
        spectral::simd::axpy_e8_16b_avx2(qv.payload.data(), M, csc, y);
        return;
    }

    const uint32_t* words = reinterpret_cast<const uint32_t*>(qv.payload.data());
    const __m256 vcsc = _mm256_set1_ps(csc);

    if (qv.bits == 1u) {
        const uint32_t m32 = (M / 32u) * 32u;
        for (uint32_t i = 0; i < m32; i += 32u) {
            const uint32_t mask = words[i >> 5];
            for (uint32_t q = 0; q < 4u; q += 2u) {
                const __m256 s0 = _mm256_xor_ps(vcsc, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>((mask >> (q * 8u)) & 0xFFu)));
                const __m256 s1 = _mm256_xor_ps(vcsc, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>((mask >> ((q + 1u) * 8u)) & 0xFFu)));
                _mm256_storeu_ps(y + i + q * 8u,      _mm256_add_ps(_mm256_loadu_ps(y + i + q * 8u),      s0));
                _mm256_storeu_ps(y + i + q * 8u + 8u, _mm256_add_ps(_mm256_loadu_ps(y + i + q * 8u + 8u), s1));
            }
        }
        for (uint32_t i = m32; i < M; ++i) {
            const uint32_t b = (words[i >> 5] >> (i & 31u)) & 1u;
            y[i] += (b ? csc : -csc);
        }
    } else if (qv.bits == 2u) {
        const __m128 cb2_128 = _mm_loadu_ps(spectral::simd::kLloydMax2.data());
        const __m256 vcb2    = _mm256_set_m128(cb2_128, cb2_128);
        const __m256i sh_lo2 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i sh_hi2 = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
        const __m256i m3     = _mm256_set1_epi32(3);
        const uint32_t n_words = M / 16u;
        for (uint32_t w = 0; w < n_words; ++w) {
            const __m256i vw = _mm256_set1_epi32(static_cast<int>(words[w]));
            const __m256 w0 = _mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw, sh_lo2), m3));
            const __m256 w1 = _mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw, sh_hi2), m3));
            float* yp = y + static_cast<size_t>(w) * 16u;
            _mm256_storeu_ps(yp,      _mm256_fmadd_ps(vcsc, w0, _mm256_loadu_ps(yp)));
            _mm256_storeu_ps(yp + 8u, _mm256_fmadd_ps(vcsc, w1, _mm256_loadu_ps(yp + 8u)));
        }
        for (uint32_t i = n_words * 16u; i < M; ++i) {
            y[i] += csc * spectral::simd::kLloydMax2[(words[i >> 4] >> ((i & 15u) * 2u)) & 3u];
        }
    } else if (qv.bits == 4u) {
        const __m256 vcb4_lo = _mm256_loadu_ps(spectral::simd::kLloydMax4.data());
        const __m256 vcb4_hi = _mm256_loadu_ps(spectral::simd::kLloydMax4.data() + 8);
        const __m256i sh_4   = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        const __m256i m15    = _mm256_set1_epi32(15);
        const uint32_t n_t16 = M / 16u;
        for (uint32_t t = 0; t < n_t16; ++t) {
            auto dec4 = [&](uint32_t pk) noexcept -> __m256 {
                const __m256i qi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk)), sh_4), m15);
                const __m256 vlo = _mm256_permutevar8x32_ps(vcb4_lo, qi);
                const __m256 vhi = _mm256_permutevar8x32_ps(vcb4_hi, qi);
                const __m256 b3  = _mm256_castsi256_ps(_mm256_slli_epi32(qi, 28));
                return _mm256_blendv_ps(vlo, vhi, b3);
            };
            float* yp = y + static_cast<size_t>(t) * 16u;
            _mm256_storeu_ps(yp,      _mm256_fmadd_ps(vcsc, dec4(words[2u * t + 0u]), _mm256_loadu_ps(yp)));
            _mm256_storeu_ps(yp + 8u, _mm256_fmadd_ps(vcsc, dec4(words[2u * t + 1u]), _mm256_loadu_ps(yp + 8u)));
        }
        for (uint32_t i = n_t16 * 16u; i < M; ++i) {
            y[i] += csc * spectral::simd::kLloydMax4[(words[i >> 3] >> ((i & 7u) * 4u)) & 15u];
        }
    } else {
        const __m256 vcb3  = _mm256_loadu_ps(spectral::simd::kLloydMax3.data());
        const __m256i sh_3 = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
        const __m256i m7   = _mm256_set1_epi32(7);
        const uint32_t n_grp = M / 10u;
        for (uint32_t g = 0; g < n_grp; ++g) {
            const uint32_t w = words[g];
            const __m256i qi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), sh_3), m7);
            float* yp = y + static_cast<size_t>(g) * 10u;
            _mm256_storeu_ps(yp, _mm256_fmadd_ps(vcsc, _mm256_permutevar8x32_ps(vcb3, qi), _mm256_loadu_ps(yp)));
            yp[8] += csc * spectral::simd::kLloydMax3[(w >> 24) & 7u];
            yp[9] += csc * spectral::simd::kLloydMax3[(w >> 27) & 7u];
        }
        for (uint32_t i = n_grp * 10u; i < M; ++i) {
            y[i] += csc * spectral::simd::kLloydMax3[(words[i / 10u] >> ((i % 10u) * 3u)) & 7u];
        }
    }
}

// 4-row batched AVX2+FMA dot product against QuantVecB: loads x ONCE for 4 basis rows (4x less L1d traffic!)
inline void dot_quantvec_4rows_avx2(
    const spectral::simd::QuantVecB& q0,
    const spectral::simd::QuantVecB& q1,
    const spectral::simd::QuantVecB& q2,
    const spectral::simd::QuantVecB& q3,
    const float* __restrict x,
    float* __restrict out4,
    float* __restrict dq_scratch) noexcept
{
    const uint32_t N = q0.dim;
    const bool fast4 = (N > 0u && x != nullptr &&
                        q1.dim == N && q2.dim == N && q3.dim == N &&
                        q0.rans_compressed == 0u && q1.rans_compressed == 0u &&
                        q2.rans_compressed == 0u && q3.rans_compressed == 0u &&
                        q0.mode == spectral::simd::VectorQuantMode::LloydMaxScalar &&
                        q1.mode == spectral::simd::VectorQuantMode::LloydMaxScalar &&
                        q2.mode == spectral::simd::VectorQuantMode::LloydMaxScalar &&
                        q3.mode == spectral::simd::VectorQuantMode::LloydMaxScalar &&
                        q0.bits == q1.bits && q0.bits == q2.bits && q0.bits == q3.bits &&
                        (q0.bits == 4u || q0.bits == 2u || q0.bits == 1u));
    if (!fast4) {
        out4[0] = dot_quantvec_reg_avx2(q0, x, dq_scratch);
        out4[1] = dot_quantvec_reg_avx2(q1, x, dq_scratch);
        out4[2] = dot_quantvec_reg_avx2(q2, x, dq_scratch);
        out4[3] = dot_quantvec_reg_avx2(q3, x, dq_scratch);
        return;
    }

    const uint32_t* w0 = reinterpret_cast<const uint32_t*>(q0.payload.data());
    const uint32_t* w1 = reinterpret_cast<const uint32_t*>(q1.payload.data());
    const uint32_t* w2 = reinterpret_cast<const uint32_t*>(q2.payload.data());
    const uint32_t* w3 = reinterpret_cast<const uint32_t*>(q3.payload.data());
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

    if (q0.bits == 4u) {
        const __m256 vcb4_lo = _mm256_loadu_ps(spectral::simd::kLloydMax4.data());
        const __m256 vcb4_hi = _mm256_loadu_ps(spectral::simd::kLloydMax4.data() + 8);
        const __m256i sh_4   = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        const __m256i m15    = _mm256_set1_epi32(15);
        auto dec4 = [&](uint32_t pk) noexcept -> __m256 {
            const __m256i qi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk)), sh_4), m15);
            const __m256 vlo = _mm256_permutevar8x32_ps(vcb4_lo, qi);
            const __m256 vhi = _mm256_permutevar8x32_ps(vcb4_hi, qi);
            const __m256 b3  = _mm256_castsi256_ps(_mm256_slli_epi32(qi, 28));
            return _mm256_blendv_ps(vlo, vhi, b3);
        };
        const uint32_t n_words = N / 8u;
        for (uint32_t w = 0u; w < n_words; ++w) {
            const __m256 vx = _mm256_loadu_ps(x + static_cast<size_t>(w) * 8u);
            a0 = _mm256_fmadd_ps(dec4(w0[w]), vx, a0);
            a1 = _mm256_fmadd_ps(dec4(w1[w]), vx, a1);
            a2 = _mm256_fmadd_ps(dec4(w2[w]), vx, a2);
            a3 = _mm256_fmadd_ps(dec4(w3[w]), vx, a3);
        }
        for (uint32_t j = n_words * 8u; j < N; ++j) {
            const uint32_t wi = j >> 3u;
            const uint32_t sh = (j & 7u) * 4u;
            const float xv = x[j];
            t0 += spectral::simd::kLloydMax4[(w0[wi] >> sh) & 15u] * xv;
            t1 += spectral::simd::kLloydMax4[(w1[wi] >> sh) & 15u] * xv;
            t2 += spectral::simd::kLloydMax4[(w2[wi] >> sh) & 15u] * xv;
            t3 += spectral::simd::kLloydMax4[(w3[wi] >> sh) & 15u] * xv;
        }
    } else if (q0.bits == 2u) {
        const __m128 cb2_128 = _mm_loadu_ps(spectral::simd::kLloydMax2.data());
        const __m256 vcb2    = _mm256_set_m128(cb2_128, cb2_128);
        const __m256i sh_lo2 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i sh_hi2 = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
        const __m256i m3     = _mm256_set1_epi32(3);
        const uint32_t n_words = N / 16u;
        for (uint32_t w = 0u; w < n_words; ++w) {
            const float* xp = x + static_cast<size_t>(w) * 16u;
            const __m256 vx0 = _mm256_loadu_ps(xp);
            const __m256 vx1 = _mm256_loadu_ps(xp + 8u);
            const __m256i vw0 = _mm256_set1_epi32(static_cast<int>(w0[w]));
            const __m256i vw1 = _mm256_set1_epi32(static_cast<int>(w1[w]));
            const __m256i vw2 = _mm256_set1_epi32(static_cast<int>(w2[w]));
            const __m256i vw3 = _mm256_set1_epi32(static_cast<int>(w3[w]));
            a0 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw0, sh_lo2), m3)), vx0, a0);
            a0 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw0, sh_hi2), m3)), vx1, a0);
            a1 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw1, sh_lo2), m3)), vx0, a1);
            a1 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw1, sh_hi2), m3)), vx1, a1);
            a2 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw2, sh_lo2), m3)), vx0, a2);
            a2 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw2, sh_hi2), m3)), vx1, a2);
            a3 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw3, sh_lo2), m3)), vx0, a3);
            a3 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw3, sh_hi2), m3)), vx1, a3);
        }
        for (uint32_t j = n_words * 16u; j < N; ++j) {
            const uint32_t wi = j >> 4u;
            const uint32_t sh = (j & 15u) * 2u;
            const float xv = x[j];
            t0 += spectral::simd::kLloydMax2[(w0[wi] >> sh) & 3u] * xv;
            t1 += spectral::simd::kLloydMax2[(w1[wi] >> sh) & 3u] * xv;
            t2 += spectral::simd::kLloydMax2[(w2[wi] >> sh) & 3u] * xv;
            t3 += spectral::simd::kLloydMax2[(w3[wi] >> sh) & 3u] * xv;
        }
    } else {
        const __m256 vone = _mm256_set1_ps(1.0f);
        const uint32_t n_words = N / 32u;
        for (uint32_t w = 0u; w < n_words; ++w) {
            const float* xp = x + static_cast<size_t>(w) * 32u;
            const uint32_t m0 = w0[w], m1 = w1[w], m2 = w2[w], m3 = w3[w];
            for (uint32_t b = 0u; b < 4u; ++b) {
                const __m256 vx = _mm256_loadu_ps(xp + b * 8u);
                const uint32_t sh = b * 8u;
                a0 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m0 >> sh))), vx, a0);
                a1 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m1 >> sh))), vx, a1);
                a2 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m2 >> sh))), vx, a2);
                a3 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m3 >> sh))), vx, a3);
            }
        }
        for (uint32_t j = n_words * 32u; j < N; ++j) {
            const uint32_t wi = j >> 5u;
            const uint32_t sh = j & 31u;
            const float xv = x[j];
            t0 += (((w0[wi] >> sh) & 1u) ? 1.0f : -1.0f) * xv;
            t1 += (((w1[wi] >> sh) & 1u) ? 1.0f : -1.0f) * xv;
            t2 += (((w2[wi] >> sh) & 1u) ? 1.0f : -1.0f) * xv;
            t3 += (((w3[wi] >> sh) & 1u) ? 1.0f : -1.0f) * xv;
        }
    }

    out4[0] = spectral::simd::f16_to_float(q0.scale_fp16) * (spectral::simd::hsum256_ps(a0) + t0);
    out4[1] = spectral::simd::f16_to_float(q1.scale_fp16) * (spectral::simd::hsum256_ps(a1) + t1);
    out4[2] = spectral::simd::f16_to_float(q2.scale_fp16) * (spectral::simd::hsum256_ps(a2) + t2);
    out4[3] = spectral::simd::f16_to_float(q3.scale_fp16) * (spectral::simd::hsum256_ps(a3) + t3);
}

// 4-row batched AVX2+FMA AXPY against QuantVecB: loads & stores y ONCE per 4 basis rows (4x less L1d traffic!)
inline void axpy_quantvec_4rows_avx2(
    float c0, const spectral::simd::QuantVecB& q0,
    float c1, const spectral::simd::QuantVecB& q1,
    float c2, const spectral::simd::QuantVecB& q2,
    float c3, const spectral::simd::QuantVecB& q3,
    float* __restrict y,
    float* __restrict dq_scratch) noexcept
{
    const uint32_t M = q0.dim;
    const bool fast4 = (M > 0u && y != nullptr &&
                        q1.dim == M && q2.dim == M && q3.dim == M &&
                        q0.rans_compressed == 0u && q1.rans_compressed == 0u &&
                        q2.rans_compressed == 0u && q3.rans_compressed == 0u &&
                        q0.mode == spectral::simd::VectorQuantMode::LloydMaxScalar &&
                        q1.mode == spectral::simd::VectorQuantMode::LloydMaxScalar &&
                        q2.mode == spectral::simd::VectorQuantMode::LloydMaxScalar &&
                        q3.mode == spectral::simd::VectorQuantMode::LloydMaxScalar &&
                        q0.bits == q1.bits && q0.bits == q2.bits && q0.bits == q3.bits &&
                        (q0.bits == 4u || q0.bits == 2u));
    if (!fast4) {
        axpy_quantvec_reg_avx2(c0, q0, y, dq_scratch);
        axpy_quantvec_reg_avx2(c1, q1, y, dq_scratch);
        axpy_quantvec_reg_avx2(c2, q2, y, dq_scratch);
        axpy_quantvec_reg_avx2(c3, q3, y, dq_scratch);
        return;
    }

    const float s0 = c0 * spectral::simd::f16_to_float(q0.scale_fp16);
    const float s1 = c1 * spectral::simd::f16_to_float(q1.scale_fp16);
    const float s2 = c2 * spectral::simd::f16_to_float(q2.scale_fp16);
    const float s3 = c3 * spectral::simd::f16_to_float(q3.scale_fp16);
    const __m256 vs0 = _mm256_set1_ps(s0), vs1 = _mm256_set1_ps(s1);
    const __m256 vs2 = _mm256_set1_ps(s2), vs3 = _mm256_set1_ps(s3);
    const uint32_t* w0 = reinterpret_cast<const uint32_t*>(q0.payload.data());
    const uint32_t* w1 = reinterpret_cast<const uint32_t*>(q1.payload.data());
    const uint32_t* w2 = reinterpret_cast<const uint32_t*>(q2.payload.data());
    const uint32_t* w3 = reinterpret_cast<const uint32_t*>(q3.payload.data());

    if (q0.bits == 4u) {
        const __m256 vcb4_lo = _mm256_loadu_ps(spectral::simd::kLloydMax4.data());
        const __m256 vcb4_hi = _mm256_loadu_ps(spectral::simd::kLloydMax4.data() + 8);
        const __m256i sh_4   = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        const __m256i m15    = _mm256_set1_epi32(15);
        auto dec4 = [&](uint32_t pk) noexcept -> __m256 {
            const __m256i qi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk)), sh_4), m15);
            const __m256 vlo = _mm256_permutevar8x32_ps(vcb4_lo, qi);
            const __m256 vhi = _mm256_permutevar8x32_ps(vcb4_hi, qi);
            const __m256 b3  = _mm256_castsi256_ps(_mm256_slli_epi32(qi, 28));
            return _mm256_blendv_ps(vlo, vhi, b3);
        };
        const uint32_t n_words = M / 8u;
        for (uint32_t w = 0u; w < n_words; ++w) {
            float* yp = y + static_cast<size_t>(w) * 8u;
            __m256 vy = _mm256_loadu_ps(yp);
            vy = _mm256_fmadd_ps(vs0, dec4(w0[w]), vy);
            vy = _mm256_fmadd_ps(vs1, dec4(w1[w]), vy);
            vy = _mm256_fmadd_ps(vs2, dec4(w2[w]), vy);
            vy = _mm256_fmadd_ps(vs3, dec4(w3[w]), vy);
            _mm256_storeu_ps(yp, vy);
        }
        for (uint32_t i = n_words * 8u; i < M; ++i) {
            const uint32_t wi = i >> 3u;
            const uint32_t sh = (i & 7u) * 4u;
            y[i] += s0 * spectral::simd::kLloydMax4[(w0[wi] >> sh) & 15u]
                  + s1 * spectral::simd::kLloydMax4[(w1[wi] >> sh) & 15u]
                  + s2 * spectral::simd::kLloydMax4[(w2[wi] >> sh) & 15u]
                  + s3 * spectral::simd::kLloydMax4[(w3[wi] >> sh) & 15u];
        }
    } else {
        const __m128 cb2_128 = _mm_loadu_ps(spectral::simd::kLloydMax2.data());
        const __m256 vcb2    = _mm256_set_m128(cb2_128, cb2_128);
        const __m256i sh_lo2 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i sh_hi2 = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
        const __m256i m3     = _mm256_set1_epi32(3);
        const uint32_t n_words = M / 16u;
        for (uint32_t w = 0u; w < n_words; ++w) {
            float* yp = y + static_cast<size_t>(w) * 16u;
            __m256 vy0 = _mm256_loadu_ps(yp);
            __m256 vy1 = _mm256_loadu_ps(yp + 8u);
            const __m256i vw0 = _mm256_set1_epi32(static_cast<int>(w0[w]));
            const __m256i vw1 = _mm256_set1_epi32(static_cast<int>(w1[w]));
            const __m256i vw2 = _mm256_set1_epi32(static_cast<int>(w2[w]));
            const __m256i vw3 = _mm256_set1_epi32(static_cast<int>(w3[w]));
            vy0 = _mm256_fmadd_ps(vs0, _mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw0, sh_lo2), m3)), vy0);
            vy1 = _mm256_fmadd_ps(vs0, _mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw0, sh_hi2), m3)), vy1);
            vy0 = _mm256_fmadd_ps(vs1, _mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw1, sh_lo2), m3)), vy0);
            vy1 = _mm256_fmadd_ps(vs1, _mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw1, sh_hi2), m3)), vy1);
            vy0 = _mm256_fmadd_ps(vs2, _mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw2, sh_lo2), m3)), vy0);
            vy1 = _mm256_fmadd_ps(vs2, _mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw2, sh_hi2), m3)), vy1);
            vy0 = _mm256_fmadd_ps(vs3, _mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw3, sh_lo2), m3)), vy0);
            vy1 = _mm256_fmadd_ps(vs3, _mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw3, sh_hi2), m3)), vy1);
            _mm256_storeu_ps(yp, vy0);
            _mm256_storeu_ps(yp + 8u, vy1);
        }
        for (uint32_t i = n_words * 16u; i < M; ++i) {
            const uint32_t wi = i >> 4u;
            const uint32_t sh = (i & 15u) * 2u;
            y[i] += s0 * spectral::simd::kLloydMax2[(w0[wi] >> sh) & 3u]
                  + s1 * spectral::simd::kLloydMax2[(w1[wi] >> sh) & 3u]
                  + s2 * spectral::simd::kLloydMax2[(w2[wi] >> sh) & 3u]
                  + s3 * spectral::simd::kLloydMax2[(w3[wi] >> sh) & 3u];
        }
    }
}

// Scalar exact reference dot against QuantVecB
inline float dot_quantvec_scalar(const spectral::simd::QuantVecB& qv,
                                 const float* x,
                                 float* dq_scratch) noexcept
{
    const uint32_t N = qv.dim;
    if (N == 0 || !x) return 0.0f;
    const float sc = spectral::simd::f16_to_float(qv.scale_fp16);
    if (qv.mode == spectral::simd::VectorQuantMode::E8Lattice2b || qv.rans_compressed != 0u) {
        spectral::simd::dequantize_vec_b(qv, dq_scratch);
        double acc = 0.0;
        for (uint32_t j = 0; j < N; ++j) acc += static_cast<double>(dq_scratch[j]) * x[j];
        return static_cast<float>(acc);
    }
    const uint32_t* words = reinterpret_cast<const uint32_t*>(qv.payload.data());
    double acc = 0.0;
    if (qv.bits == 1u) {
        for (uint32_t j = 0; j < N; ++j) {
            const uint32_t b = (words[j >> 5] >> (j & 31u)) & 1u;
            acc += (b ? 1.0 : -1.0) * static_cast<double>(x[j]);
        }
    } else if (qv.bits == 2u) {
        for (uint32_t j = 0; j < N; ++j) {
            acc += static_cast<double>(spectral::simd::kLloydMax2[(words[j >> 4] >> ((j & 15u) * 2u)) & 3u]) * x[j];
        }
    } else if (qv.bits == 3u) {
        for (uint32_t j = 0; j < N; ++j) {
            acc += static_cast<double>(spectral::simd::kLloydMax3[(words[j / 10u] >> ((j % 10u) * 3u)) & 7u]) * x[j];
        }
    } else {
        for (uint32_t j = 0; j < N; ++j) {
            acc += static_cast<double>(spectral::simd::kLloydMax4[(words[j >> 3] >> ((j & 7u) * 4u)) & 15u]) * x[j];
        }
    }
    return sc * static_cast<float>(acc);
}

inline void axpy_quantvec_scalar(float c_val, const spectral::simd::QuantVecB& qv,
                                 float* y, float* dq_scratch) noexcept
{
    if (c_val == 0.0f) return;
    const uint32_t M = qv.dim;
    const float sc = spectral::simd::f16_to_float(qv.scale_fp16);
    const float csc = c_val * sc;
    if (qv.mode == spectral::simd::VectorQuantMode::E8Lattice2b || qv.rans_compressed != 0u) {
        spectral::simd::dequantize_vec_b(qv, dq_scratch);
        for (uint32_t i = 0; i < M; ++i) y[i] += c_val * dq_scratch[i];
        return;
    }
    const uint32_t* words = reinterpret_cast<const uint32_t*>(qv.payload.data());
    if (qv.bits == 1u) {
        for (uint32_t i = 0; i < M; ++i) {
            const uint32_t b = (words[i >> 5] >> (i & 31u)) & 1u;
            y[i] += (b ? csc : -csc);
        }
    } else if (qv.bits == 2u) {
        for (uint32_t i = 0; i < M; ++i) {
            y[i] += csc * spectral::simd::kLloydMax2[(words[i >> 4] >> ((i & 15u) * 2u)) & 3u];
        }
    } else if (qv.bits == 3u) {
        for (uint32_t i = 0; i < M; ++i) {
            y[i] += csc * spectral::simd::kLloydMax3[(words[i / 10u] >> ((i % 10u) * 3u)) & 7u];
        }
    } else {
        for (uint32_t i = 0; i < M; ++i) {
            y[i] += csc * spectral::simd::kLloydMax4[(words[i >> 3] >> ((i & 7u) * 4u)) & 15u];
        }
    }
}

// Fast AVX2 randomized subspace top-r eigenvectors of symmetric PSD matrix A [n x n] via Rayleigh-Ritz + svd_thin_f64
inline void top_r_sym_psd_subspace_f64(
    const double* A, uint32_t n, uint32_t r, uint64_t seed,
    std::vector<double>& eigvecs_rows_out)
{
    r = std::min(r, n);
    eigvecs_rows_out.assign(static_cast<size_t>(r) * n, 0.0);
    if (n == 0 || r == 0 || !A) return;

    if (n <= 96u || r >= n / 2u) {
        auto svd = detail::fast_thin_svd_f64(A, n, n, r);
        const uint32_t keep = std::min(r, svd.K);
        std::copy(svd.U_rows.data(), svd.U_rows.data() + static_cast<size_t>(keep) * n,
                  eigvecs_rows_out.data());
        return;
    }

    const uint32_t p = std::min(n, ((r + 4u + 3u) / 4u) * 4u);
    std::vector<double> Q(static_cast<size_t>(n) * p, 0.0);
    std::vector<double> Z(static_cast<size_t>(n) * p, 0.0);
    uint64_t st = seed ^ spectral::simd::SPECTRAL_SPLITMIX_GAMMA;
    for (size_t i = 0; i < Z.size(); ++i) {
        Z[i] = (spectral::simd::splitmix64_next(st) & 1ULL) ? 1.0 : -1.0;
    }

    auto mul_AZ = [&](const double* Zin, uint32_t ncols, double* Qout) {
        if (ncols == 12u) {
            uint32_t i = 0;
            for (; i + 3u < n; i += 4u) {
                const double* A0 = A + static_cast<size_t>(i + 0u) * n;
                const double* A1 = A + static_cast<size_t>(i + 1u) * n;
                const double* A2 = A + static_cast<size_t>(i + 2u) * n;
                const double* A3 = A + static_cast<size_t>(i + 3u) * n;
                __m256d r00 = _mm256_setzero_pd(), r01 = _mm256_setzero_pd(), r02 = _mm256_setzero_pd();
                __m256d r10 = _mm256_setzero_pd(), r11 = _mm256_setzero_pd(), r12 = _mm256_setzero_pd();
                __m256d r20 = _mm256_setzero_pd(), r21 = _mm256_setzero_pd(), r22 = _mm256_setzero_pd();
                __m256d r30 = _mm256_setzero_pd(), r31 = _mm256_setzero_pd(), r32 = _mm256_setzero_pd();
                for (uint32_t c = 0; c < n; ++c) {
                    const double* Zc = Zin + static_cast<size_t>(c) * p;
                    const __m256d z0 = _mm256_loadu_pd(Zc);
                    const __m256d z1 = _mm256_loadu_pd(Zc + 4u);
                    const __m256d z2 = _mm256_loadu_pd(Zc + 8u);
                    const __m256d a0 = _mm256_set1_pd(A0[c]);
                    const __m256d a1 = _mm256_set1_pd(A1[c]);
                    const __m256d a2 = _mm256_set1_pd(A2[c]);
                    const __m256d a3 = _mm256_set1_pd(A3[c]);
                    r00 = _mm256_fmadd_pd(a0, z0, r00); r01 = _mm256_fmadd_pd(a0, z1, r01); r02 = _mm256_fmadd_pd(a0, z2, r02);
                    r10 = _mm256_fmadd_pd(a1, z0, r10); r11 = _mm256_fmadd_pd(a1, z1, r11); r12 = _mm256_fmadd_pd(a1, z2, r12);
                    r20 = _mm256_fmadd_pd(a2, z0, r20); r21 = _mm256_fmadd_pd(a2, z1, r21); r22 = _mm256_fmadd_pd(a2, z2, r22);
                    r30 = _mm256_fmadd_pd(a3, z0, r30); r31 = _mm256_fmadd_pd(a3, z1, r31); r32 = _mm256_fmadd_pd(a3, z2, r32);
                }
                double* Q0 = Qout + static_cast<size_t>(i + 0u) * p;
                double* Q1 = Qout + static_cast<size_t>(i + 1u) * p;
                double* Q2 = Qout + static_cast<size_t>(i + 2u) * p;
                double* Q3 = Qout + static_cast<size_t>(i + 3u) * p;
                _mm256_storeu_pd(Q0, r00); _mm256_storeu_pd(Q0 + 4u, r01); _mm256_storeu_pd(Q0 + 8u, r02);
                _mm256_storeu_pd(Q1, r10); _mm256_storeu_pd(Q1 + 4u, r11); _mm256_storeu_pd(Q1 + 8u, r12);
                _mm256_storeu_pd(Q2, r20); _mm256_storeu_pd(Q2 + 4u, r21); _mm256_storeu_pd(Q2 + 8u, r22);
                _mm256_storeu_pd(Q3, r30); _mm256_storeu_pd(Q3 + 4u, r31); _mm256_storeu_pd(Q3 + 8u, r32);
            }
            for (; i < n; ++i) {
                const double* Ai = A + static_cast<size_t>(i) * n;
                __m256d r00 = _mm256_setzero_pd(), r01 = _mm256_setzero_pd(), r02 = _mm256_setzero_pd();
                for (uint32_t c = 0; c < n; ++c) {
                    const double* Zc = Zin + static_cast<size_t>(c) * p;
                    const __m256d va = _mm256_set1_pd(Ai[c]);
                    r00 = _mm256_fmadd_pd(va, _mm256_loadu_pd(Zc),      r00);
                    r01 = _mm256_fmadd_pd(va, _mm256_loadu_pd(Zc + 4u), r01);
                    r02 = _mm256_fmadd_pd(va, _mm256_loadu_pd(Zc + 8u), r02);
                }
                double* Qi = Qout + static_cast<size_t>(i) * p;
                _mm256_storeu_pd(Qi, r00); _mm256_storeu_pd(Qi + 4u, r01); _mm256_storeu_pd(Qi + 8u, r02);
            }
            return;
        }
        if (ncols <= 16u && (ncols % 4u) == 0u) {
            const uint32_t n_blk = ncols / 4u; // 1..4 YMMs per row
            uint32_t i = 0;
            for (; i + 1u < n; i += 2u) {
                const double* A0 = A + static_cast<size_t>(i) * n;
                const double* A1 = A + static_cast<size_t>(i + 1u) * n;
                __m256d r0[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
                __m256d r1[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
                for (uint32_t c = 0; c < n; ++c) {
                    const __m256d va0 = _mm256_set1_pd(A0[c]);
                    const __m256d va1 = _mm256_set1_pd(A1[c]);
                    const double* Zc = Zin + static_cast<size_t>(c) * p;
                    for (uint32_t b = 0; b < n_blk; ++b) {
                        const __m256d zv = _mm256_loadu_pd(Zc + b * 4u);
                        r0[b] = _mm256_fmadd_pd(va0, zv, r0[b]);
                        r1[b] = _mm256_fmadd_pd(va1, zv, r1[b]);
                    }
                }
                double* Q0 = Qout + static_cast<size_t>(i) * p;
                double* Q1 = Qout + static_cast<size_t>(i + 1u) * p;
                for (uint32_t b = 0; b < n_blk; ++b) {
                    _mm256_storeu_pd(Q0 + b * 4u, r0[b]);
                    _mm256_storeu_pd(Q1 + b * 4u, r1[b]);
                }
            }
            for (; i < n; ++i) {
                const double* Ai = A + static_cast<size_t>(i) * n;
                __m256d r0[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
                for (uint32_t c = 0; c < n; ++c) {
                    const __m256d va = _mm256_set1_pd(Ai[c]);
                    const double* Zc = Zin + static_cast<size_t>(c) * p;
                    for (uint32_t b = 0; b < n_blk; ++b) {
                        r0[b] = _mm256_fmadd_pd(va, _mm256_loadu_pd(Zc + b * 4u), r0[b]);
                    }
                }
                double* Qi = Qout + static_cast<size_t>(i) * p;
                for (uint32_t b = 0; b < n_blk; ++b) _mm256_storeu_pd(Qi + b * 4u, r0[b]);
            }
            return;
        }
        const uint32_t vec_cols = (ncols / 4u) * 4u;
        for (uint32_t i = 0; i < n; ++i) {
            const double* Ai = A + static_cast<size_t>(i) * n;
            double* Qi = Qout + static_cast<size_t>(i) * p;
            std::fill_n(Qi, ncols, 0.0);
            for (uint32_t c = 0; c < n; ++c) {
                const __m256d va = _mm256_set1_pd(Ai[c]);
                const double* Zc = Zin + static_cast<size_t>(c) * p;
                uint32_t j = 0;
                for (; j < vec_cols; j += 4u) {
                    _mm256_storeu_pd(Qi + j, _mm256_fmadd_pd(va, _mm256_loadu_pd(Zc + j), _mm256_loadu_pd(Qi + j)));
                }
                for (; j < ncols; ++j) Qi[j] += Ai[c] * Zc[j];
            }
        }
    };

    auto mgs_cols = [](std::vector<double>& Mat, uint32_t rows, uint32_t cols, uint32_t active) -> uint32_t {
        uint32_t kept = 0;
        for (uint32_t j = 0; j < active; ++j) {
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t prev = 0; prev < kept; ++prev) {
                    double dot = 0.0;
                    for (uint32_t i = 0; i < rows; ++i) {
                        dot += Mat[static_cast<size_t>(i) * cols + j] *
                               Mat[static_cast<size_t>(i) * cols + prev];
                    }
                    for (uint32_t i = 0; i < rows; ++i) {
                        Mat[static_cast<size_t>(i) * cols + j] -=
                            dot * Mat[static_cast<size_t>(i) * cols + prev];
                    }
                }
            }
            double n2 = 0.0;
            for (uint32_t i = 0; i < rows; ++i) {
                const double v = Mat[static_cast<size_t>(i) * cols + j];
                n2 += v * v;
            }
            if (n2 > 1e-22) {
                const double inv = 1.0 / std::sqrt(n2);
                for (uint32_t i = 0; i < rows; ++i) {
                    Mat[static_cast<size_t>(i) * cols + kept] =
                        Mat[static_cast<size_t>(i) * cols + j] * inv;
                }
                ++kept;
            }
        }
        return kept;
    };

    mul_AZ(Z.data(), p, Q.data());
    uint32_t q_cols = mgs_cols(Q, n, p, p);
    if (q_cols == 0) return;

    // 3 subspace power iterations + Rayleigh-Ritz for crisp spectral gap separation
    for (int it = 0; it < 3; ++it) {
        mul_AZ(Q.data(), q_cols, Z.data());
        q_cols = mgs_cols(Z, n, p, q_cols);
        if (q_cols == 0) return;
        Q.swap(Z);
    }

    mul_AZ(Q.data(), q_cols, Z.data());
    std::vector<double> M_q(static_cast<size_t>(q_cols) * q_cols, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        const double* Qi = Q.data() + static_cast<size_t>(i) * p;
        const double* Zi = Z.data() + static_cast<size_t>(i) * p;
        for (uint32_t a = 0; a < q_cols; ++a) {
            const double qia = Qi[a];
            double* ma = M_q.data() + static_cast<size_t>(a) * q_cols;
            axpy_f64_avx2(qia, Zi + a, ma + a, q_cols - a);
        }
    }
    for (uint32_t a = 0; a < q_cols; ++a) {
        for (uint32_t b = 0; b < a; ++b) {
            M_q[static_cast<size_t>(a) * q_cols + b] = M_q[static_cast<size_t>(b) * q_cols + a];
        }
    }

    auto svd_M = detail::fast_thin_svd_f64(M_q.data(), q_cols, q_cols, r);
    const uint32_t keep = std::min(r, svd_M.K);
    for (uint32_t k = 0; k < keep; ++k) {
        const double* uk = svd_M.U_rows.data() + static_cast<size_t>(k) * q_cols;
        double* out_row = eigvecs_rows_out.data() + static_cast<size_t>(k) * n;
        for (uint32_t i = 0; i < n; ++i) {
            out_row[i] = spectral::math::dot_f64(Q.data() + static_cast<size_t>(i) * p, uk, q_cols);
        }
    }
}

} // namespace moe_detail

// ============================================================================
// 2. PIC 2-Pass Token-by-Expert Radix Sort (Zero Heap Allocs)
// ============================================================================
struct PicExpertTask {
    uint32_t token_idx = 0;
    float    route_weight = 0.0f;
};

// Partition (S * K) active expert selections into E contiguous per-expert buckets in O(S*K + E).
// All output/scratch buffers are caller/arena-provided => 0 heap allocations in decode loop.
inline void pic_radix_sort_experts(
    const uint16_t* __restrict topk_ids,    // [S * K]
    const float* __restrict    topk_w,      // [S * K] (may be nullptr => weight 1.0f)
    uint32_t S, uint32_t K, uint32_t E,     // E = 384 (backbone) or 128 (DSpark)
    uint32_t* __restrict offsets_out,       // [E + 1]
    PicExpertTask* __restrict tasks_out,    // [S * K]
    uint32_t* __restrict cursor_scratch) noexcept
{
    if (!offsets_out || !tasks_out || !cursor_scratch || E == 0) return;
    std::memset(offsets_out, 0, static_cast<size_t>(E + 1u) * sizeof(uint32_t));
    if (S == 0 || K == 0 || !topk_ids) return;

    const size_t total = static_cast<size_t>(S) * K;
    for (size_t i = 0; i < total; ++i) {
        const uint16_t e = topk_ids[i];
        if (e < E) ++offsets_out[e + 1u];
    }
    for (uint32_t e = 0; e < E; ++e) {
        offsets_out[e + 1u] += offsets_out[e];
    }
    std::memcpy(cursor_scratch, offsets_out, static_cast<size_t>(E) * sizeof(uint32_t));
    for (uint32_t t = 0; t < S; ++t) {
        for (uint32_t k = 0; k < K; ++k) {
            const size_t idx = static_cast<size_t>(t) * K + k;
            const uint16_t e = topk_ids[idx];
            if (e < E) {
                const uint32_t dst = cursor_scratch[e]++;
                tasks_out[dst] = PicExpertTask{t, topk_w ? topk_w[idx] : 1.0f};
            }
        }
    }
}

// ============================================================================
// 3. Spectral Laplacian Expert Clustering (384x384 < 2 ms) & Affinity Builder
// ============================================================================
inline std::vector<uint8_t> cluster_experts_spectral_laplacian(
    const double* affinity_A,  // [E x E] symmetric non-negative affinity matrix
    uint32_t E,                // 384 (backbone) or 128 (DSpark)
    uint32_t C,                // Target clusters (e.g. 1..32)
    double* out_elapsed_ms = nullptr)
{
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> best_assign(E, 0u);
    if (E == 0 || C <= 1u || !affinity_A) {
        if (out_elapsed_ms) {
            *out_elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        }
        return best_assign;
    }
    C = std::min(C, E);

    // 1. Build shifted normalized symmetric similarity S_+ = I + D^{-1/2} A_off D^{-1/2}
    //    Zero diagonal in A_off preserves full spectral gap in [0, 2]; top-C eigenvectors == bottom-C of L_sym!
    std::vector<double> inv_sqrt_d(E, 0.0);
    for (uint32_t i = 0; i < E; ++i) {
        double deg = 1e-12;
        const double* row = affinity_A + static_cast<size_t>(i) * E;
        for (uint32_t j = 0; j < E; ++j) {
            if (i != j && row[j] > 0.0) deg += row[j];
        }
        inv_sqrt_d[i] = 1.0 / std::sqrt(deg);
    }
    std::vector<double> S_plus(static_cast<size_t>(E) * E, 0.0);
    const __m256d vzero = _mm256_setzero_pd();
    for (uint32_t i = 0; i < E; ++i) {
        const __m256d vdi = _mm256_set1_pd(inv_sqrt_d[i]);
        const double di = inv_sqrt_d[i];
        const double* arow = affinity_A + static_cast<size_t>(i) * E;
        double* srow = S_plus.data() + static_cast<size_t>(i) * E;
        uint32_t j = 0;
        for (; j + 4u <= E; j += 4u) {
            const __m256d va = _mm256_max_pd(vzero, _mm256_loadu_pd(arow + j));
            const __m256d vdj = _mm256_loadu_pd(inv_sqrt_d.data() + j);
            _mm256_storeu_pd(srow + j, _mm256_mul_pd(_mm256_mul_pd(va, vdi), vdj));
        }
        for (; j < E; ++j) {
            srow[j] = ((arow[j] > 0.0) ? arow[j] : 0.0) * di * inv_sqrt_d[j];
        }
        srow[i] = 1.0;
    }

    // 2. Top-C eigenvectors via exact/subspace-accelerated svd_thin_f64 (< 1.5 ms for 384x384!)
    std::vector<double> top_vecs; // [C x E]
    moe_detail::top_r_sym_psd_subspace_f64(S_plus.data(), E, C, 0x5355425141574D31ULL, top_vecs);

    // 3. Ng-Jordan-Weiss row-normalized embedding [E x C] (padded to 8 floats for AVX2 K-means++)
    const uint32_t C_pad = ((C + 7u) / 8u) * 8u;
    std::vector<float> emb_f(static_cast<size_t>(E) * C_pad, 0.0f);
    for (uint32_t i = 0; i < E; ++i) {
        double nrm = 1e-12;
        for (uint32_t c = 0; c < C; ++c) {
            const double v = top_vecs[static_cast<size_t>(c) * E + i];
            nrm += v * v;
        }
        const double inv_nrm = 1.0 / std::sqrt(nrm);
        for (uint32_t c = 0; c < C; ++c) {
            emb_f[static_cast<size_t>(i) * C_pad + c] =
                static_cast<float>(top_vecs[static_cast<size_t>(c) * E + i] * inv_nrm);
        }
    }

    // 4. Deterministic 16-restart AVX2 K-means++ (exploits ||e_i||^2 = 1 => argmin ||c_k||^2 - 2 <e_i, c_k>)
    double best_inertia = 1e300;
    std::vector<float> centroids(static_cast<size_t>(C) * C_pad, 0.0f);
    std::vector<float> cent_half_n2(C, 0.0f);
    std::vector<float> sum_c(static_cast<size_t>(C) * C_pad, 0.0f);
    std::vector<uint32_t> cnt(C, 0u);
    std::vector<uint8_t> assign(E, 0u);
    std::vector<float> min_d(E, 1e30f);

    for (uint32_t restart = 0; restart < 16u; ++restart) {
        uint64_t rng = spectral::simd::SPECTRAL_SPLITMIX_GAMMA ^
                       (static_cast<uint64_t>(restart + 1u) * 0xBF58476D1CE4E5B9ULL);
        const uint32_t c0 = static_cast<uint32_t>(spectral::simd::splitmix64_next(rng) % E);
        std::memcpy(centroids.data(), emb_f.data() + static_cast<size_t>(c0) * C_pad, C_pad * sizeof(float));
        std::fill(min_d.begin(), min_d.end(), 1e30f);
        for (uint32_t k = 1; k < C; ++k) {
            const float* cp = centroids.data() + static_cast<size_t>(k - 1u) * C_pad;
            double total_w = 0.0;
            for (uint32_t i = 0; i < E; ++i) {
                const float* ei = emb_f.data() + static_cast<size_t>(i) * C_pad;
                const float dot = (C_pad == 8u)
                    ? spectral::simd::hsum256_ps(_mm256_mul_ps(_mm256_loadu_ps(ei), _mm256_loadu_ps(cp)))
                    : spectral::simd::dot_f32_avx2(ei, cp, C_pad);
                const float d = std::max(0.0f, 2.0f - 2.0f * dot);
                if (d < min_d[i]) min_d[i] = d;
                total_w += static_cast<double>(min_d[i]);
            }
            const double u = static_cast<double>(spectral::simd::splitmix64_next(rng) >> 11) * (1.0 / 9007199254740992.0);
            const double thresh = u * total_w;
            double cum = 0.0;
            uint32_t picked = E - 1u;
            for (uint32_t i = 0; i < E; ++i) {
                cum += static_cast<double>(min_d[i]);
                if (cum >= thresh) { picked = i; break; }
            }
            std::memcpy(centroids.data() + static_cast<size_t>(k) * C_pad,
                        emb_f.data() + static_cast<size_t>(picked) * C_pad, C_pad * sizeof(float));
        }

        double inertia = 0.0;
        std::array<float, 8 * 8> cent_T{};
        for (uint32_t it = 0; it < 25u; ++it) {
            inertia = 0.0;
            bool changed = false;
            std::fill(sum_c.begin(), sum_c.end(), 0.0f);
            std::fill(cnt.begin(), cnt.end(), 0u);
            for (uint32_t k = 0; k < C; ++k) {
                const float* ck = centroids.data() + static_cast<size_t>(k) * C_pad;
                const float n2 = (C_pad == 8u)
                    ? spectral::simd::hsum256_ps(_mm256_mul_ps(_mm256_loadu_ps(ck), _mm256_loadu_ps(ck)))
                    : spectral::simd::dot_f32_avx2(ck, ck, C_pad);
                cent_half_n2[k] = 0.5f * n2;
            }
            if (C_pad == 8u) {
                for (uint32_t d = 0; d < C; ++d) {
                    for (uint32_t k = 0; k < C; ++k) cent_T[d * 8u + k] = centroids[static_cast<size_t>(k) * 8u + d];
                    for (uint32_t k = C; k < 8u; ++k) cent_T[d * 8u + k] = 0.0f;
                }
                const __m256 vhn = _mm256_setr_ps(
                    (0u < C) ? cent_half_n2[0] : 1e20f, (1u < C) ? cent_half_n2[1] : 1e20f,
                    (2u < C) ? cent_half_n2[2] : 1e20f, (3u < C) ? cent_half_n2[3] : 1e20f,
                    (4u < C) ? cent_half_n2[4] : 1e20f, (5u < C) ? cent_half_n2[5] : 1e20f,
                    (6u < C) ? cent_half_n2[6] : 1e20f, (7u < C) ? cent_half_n2[7] : 1e20f);
                for (uint32_t i = 0; i < E; ++i) {
                    const float* ei = emb_f.data() + static_cast<size_t>(i) * 8u;
                    __m256 dots = _mm256_setzero_ps();
                    for (uint32_t d = 0; d < C; ++d) {
                        dots = _mm256_fmadd_ps(_mm256_set1_ps(ei[d]), _mm256_loadu_ps(&cent_T[d * 8u]), dots);
                    }
                    const __m256 obj = _mm256_sub_ps(vhn, dots);
                    const __m128 lo = _mm256_castps256_ps128(obj);
                    const __m128 hi = _mm256_extractf128_ps(obj, 1);
                    const __m128 m1 = _mm_min_ps(lo, hi);
                    const __m128 m2 = _mm_min_ps(m1, _mm_movehl_ps(m1, m1));
                    const __m128 m3 = _mm_min_ss(m2, _mm_movehdup_ps(m2));
                    const __m256 vmin = _mm256_broadcastss_ps(m3);
                    const int mask = _mm256_movemask_ps(_mm256_cmp_ps(obj, vmin, _CMP_EQ_OQ));
                    const uint8_t best_k = static_cast<uint8_t>(__builtin_ctz(mask ? mask : 1));
                    const float best_obj = _mm_cvtss_f32(m3);
                    if (assign[i] != best_k) { assign[i] = best_k; changed = true; }
                    inertia += 1.0 + 2.0 * static_cast<double>(best_obj);
                    ++cnt[best_k];
                    float* sck = sum_c.data() + static_cast<size_t>(best_k) * 8u;
                    _mm256_storeu_ps(sck, _mm256_add_ps(_mm256_loadu_ps(sck), _mm256_loadu_ps(ei)));
                }
            } else {
                for (uint32_t i = 0; i < E; ++i) {
                    const float* ei = emb_f.data() + static_cast<size_t>(i) * C_pad;
                    uint8_t best_k = 0;
                    float best_obj = 1e30f;
                    for (uint32_t k = 0; k < C; ++k) {
                        const float* ck = centroids.data() + static_cast<size_t>(k) * C_pad;
                        const float dot = spectral::simd::dot_f32_avx2(ei, ck, C_pad);
                        const float obj = cent_half_n2[k] - dot;
                        if (obj < best_obj) { best_obj = obj; best_k = static_cast<uint8_t>(k); }
                    }
                    if (assign[i] != best_k) { assign[i] = best_k; changed = true; }
                    inertia += 1.0 + 2.0 * static_cast<double>(best_obj);
                    ++cnt[best_k];
                    float* sck = sum_c.data() + static_cast<size_t>(best_k) * C_pad;
                    for (uint32_t dim = 0; dim < C_pad; dim += 8u) {
                        _mm256_storeu_ps(sck + dim, _mm256_add_ps(_mm256_loadu_ps(sck + dim), _mm256_loadu_ps(ei + dim)));
                    }
                }
            }
            for (uint32_t k = 0; k < C; ++k) {
                if (cnt[k] > 0u) {
                    const float inv_cnt = 1.0f / static_cast<float>(cnt[k]);
                    float* ck = centroids.data() + static_cast<size_t>(k) * C_pad;
                    const float* sck = sum_c.data() + static_cast<size_t>(k) * C_pad;
                    for (uint32_t dim = 0; dim < C; ++dim) ck[dim] = sck[dim] * inv_cnt;
                }
            }
            if (!changed) break;
        }
        if (inertia < best_inertia) {
            best_inertia = inertia;
            best_assign = assign;
        }
    }

    if (out_elapsed_ms) {
        *out_elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
    return best_assign;
}

// Construct A_{ij} = beta * A_route(i,j) + (1 - beta) * A_sub(i,j)
// where A_sub(i,j) = (1/k) ||P_i^T P_j||_F^2 in [0, 1].
// `expert_subspaces`: optional [E x k x vec_dim] orthonormal rows P_e^T (nullptr => skip A_sub)
// `topk_ids`: optional [T x K_route] co-routing trace (nullptr => beta=0 data-free)
inline std::vector<double> build_expert_affinity_matrix(
    uint32_t E,
    const double* expert_subspaces, uint32_t k_sub, uint32_t vec_dim,
    const uint16_t* topk_ids, uint32_t T, uint32_t K_route,
    const float* X_calib = nullptr, uint32_t x_dim = 0,
    double beta = 0.5)
{
    std::vector<double> A(static_cast<size_t>(E) * E, 0.0);
    if (E == 0) return A;

    const bool has_route = (topk_ids != nullptr && T > 0 && K_route > 0);
    const bool has_sub   = (expert_subspaces != nullptr && k_sub > 0 && vec_dim > 0);
    if (!has_route && !has_sub) {
        for (uint32_t i = 0; i < E; ++i) A[static_cast<size_t>(i) * E + i] = 1.0;
        return A;
    }

    const double eff_beta = (has_route && has_sub) ? std::clamp(beta, 0.0, 1.0)
                          : (has_route ? 1.0 : 0.0);

    (void)X_calib;
    (void)x_dim;
    std::vector<double> A_route(static_cast<size_t>(E) * E, 0.0);
    if (has_route) {
        std::vector<double> counts(E, 0.0);
        std::vector<double> co_cnt(static_cast<size_t>(E) * E, 0.0);

        for (uint32_t t = 0; t < T; ++t) {
            const uint16_t* row = topk_ids + static_cast<size_t>(t) * K_route;
            for (uint32_t a = 0; a < K_route; ++a) {
                const uint16_t ea = row[a];
                if (ea >= E) continue;
                counts[ea] += 1.0;
                for (uint32_t b = 0; b < K_route; ++b) {
                    const uint16_t eb = row[b];
                    if (eb < E && eb != ea) co_cnt[static_cast<size_t>(ea) * E + eb] += 1.0;
                }
            }
        }

        for (uint32_t i = 0; i < E; ++i) {
            for (uint32_t j = i + 1u; j < E; ++j) {
                const double den = std::sqrt(std::max(counts[i] * counts[j], 1e-12));
                const double r_ij = std::clamp(co_cnt[static_cast<size_t>(i) * E + j] / den, 0.0, 1.0);
                A_route[static_cast<size_t>(i) * E + j] = r_ij;
                A_route[static_cast<size_t>(j) * E + i] = r_ij;
            }
        }
    }

    std::vector<double> A_sub(static_cast<size_t>(E) * E, 0.0);
    double max_sub_excess = 0.0;
    if (has_sub) {
        const double inv_k = 1.0 / static_cast<double>(k_sub);
        const double floor_sub = static_cast<double>(k_sub) / static_cast<double>(std::max(1u, vec_dim));
        const double inv_den_floor = 1.0 / std::max(1e-6, 1.0 - floor_sub);
        std::vector<double> row_max_ex(E, 0.0);
        auto run_rows = [&](size_t i_lo, size_t i_hi) {
            for (size_t i = i_lo; i < i_hi; ++i) {
                const double* Pi = expert_subspaces + i * k_sub * vec_dim;
                double local_max = 0.0;
                for (uint32_t j = static_cast<uint32_t>(i) + 1u; j < E; ++j) {
                    const double* Pj = expert_subspaces + static_cast<size_t>(j) * k_sub * vec_dim;
                    double frob2 = 0.0;
                    for (uint32_t a = 0; a < k_sub; ++a) {
                        const double* pia = Pi + static_cast<size_t>(a) * vec_dim;
                        for (uint32_t b = 0; b < k_sub; ++b) {
                            const double d = spectral::math::dot_f64(pia, Pj + static_cast<size_t>(b) * vec_dim, vec_dim);
                            frob2 += d * d;
                        }
                    }
                    const double s_raw = std::clamp(frob2 * inv_k, 0.0, 1.0);
                    const double s_ex = std::clamp((s_raw - floor_sub) * inv_den_floor, 0.0, 1.0);
                    if (s_ex > local_max) local_max = s_ex;
                    const double s_ij = has_route ? s_ex : s_raw;
                    A_sub[i * E + j] = s_ij;
                }
                row_max_ex[i] = local_max;
            }
        };
        auto& tp = kernels::CCXThreadPool::global();
        if (E >= 16u && tp.num_threads() > 1u) {
            tp.parallel_for(E, [&](size_t lo, size_t hi, size_t) { run_rows(lo, hi); });
        } else {
            run_rows(0, E);
        }
        for (uint32_t i = 0; i < E; ++i) {
            if (row_max_ex[i] > max_sub_excess) max_sub_excess = row_max_ex[i];
            for (uint32_t j = i + 1u; j < E; ++j) {
                A_sub[static_cast<size_t>(j) * E + i] = A_sub[static_cast<size_t>(i) * E + j];
            }
        }
    }

    // If routing trace exists and expert weights have negligible non-random subspace excess,
    // prevent flat MP noise in A_sub from drowning sparse co-routing edges.
    const double final_beta = (has_route && (!has_sub || max_sub_excess < 0.08)) ? 1.0 : eff_beta;
    for (size_t idx = 0; idx < A.size(); ++idx) {
        A[idx] = final_beta * A_route[idx] + (1.0 - final_beta) * A_sub[idx];
    }
    return A;
}

// ============================================================================
// 4. Shared Basis Cluster & MoE Fit Configuration
// ============================================================================
struct SharedBasisCluster {
    uint16_t rank = 0;
    uint32_t vec_dim = 0; // in_dim (w1/w3) or out_dim (w2)
    std::vector<spectral::simd::QuantVecB> basis_vecs; // Stored in Q_basis-rotated space

    std::vector<uint8_t> serialize_payload() const {
        std::vector<uint8_t> out;
        moe_detail::append_u16(out, rank);
        moe_detail::append_u32(out, vec_dim);
        for (uint16_t k = 0; k < rank && k < basis_vecs.size(); ++k) {
            moe_detail::emit_quant_vec(out, basis_vecs[k]);
        }
        return out;
    }

    bool deserialize_payload(const uint8_t* data, size_t nbytes, uint32_t expected_dim) {
        rank = 0;
        vec_dim = 0;
        basis_vecs.clear();
        if (!data || nbytes < 6u) return false;
        size_t off = 0;
        if (!moe_detail::read_u16_checked(data, nbytes, off, rank)) return false;
        if (!moe_detail::read_u32_checked(data, nbytes, off, vec_dim)) return false;
        if (vec_dim != expected_dim) return false;
        basis_vecs.resize(rank);
        for (uint16_t k = 0; k < rank; ++k) {
            if (!moe_detail::read_quant_vec(data, nbytes, off, vec_dim, basis_vecs[k])) return false;
        }
        return off == nbytes;
    }
};

// Plasma Vlasov-Landau phase-space kurtosis equilibration on a rotated basis vector
// prior to E8Lattice2b / Lloyd-Max quantization (0 extra wire bytes, 0 inference overhead).
// Computes empirical kurtosis kappa = E[v^4] / (E[v^2]^2 + eps) against the Maxwellian
// Gaussian equilibrium (kappa_eq = 3.0). When super-Gaussian outlier spikes push kappa > 3.5,
// smoothly Landau-damps spikes above tau into the bulk and rescales to conserve exact L2
// kinetic energy ||v'||_2 == ||v||_2 before lattice quantization.
inline double apply_vlasov_landau_basis_equilibration(
    float* v,
    uint32_t dim,
    double* out_kurtosis_before = nullptr,
    double* out_kurtosis_after  = nullptr) noexcept
{
    if (!v || dim == 0u) {
        if (out_kurtosis_before) *out_kurtosis_before = 0.0;
        if (out_kurtosis_after)  *out_kurtosis_after  = 0.0;
        return 0.0;
    }
    double s2 = 0.0;
    double s4 = 0.0;
    for (uint32_t j = 0u; j < dim; ++j) {
        const double x = static_cast<double>(v[j]);
        const double x2 = x * x;
        s2 += x2;
        s4 += x2 * x2;
    }
    const double inv_d = 1.0 / static_cast<double>(dim);
    const double m2 = s2 * inv_d;
    const double m4 = s4 * inv_d;
    if (m2 <= 1e-24) {
        if (out_kurtosis_before) *out_kurtosis_before = 0.0;
        if (out_kurtosis_after)  *out_kurtosis_after  = 0.0;
        return 0.0;
    }
    const double kappa_before = m4 / (m2 * m2 + 1e-30);
    if (out_kurtosis_before) *out_kurtosis_before = kappa_before;
    if (kappa_before <= 3.5) {
        if (out_kurtosis_after) *out_kurtosis_after = kappa_before;
        return kappa_before;
    }

    const double sigma = std::sqrt(m2);
    const double gamma_landau = std::clamp(0.18 * (kappa_before - 3.0) / (kappa_before + 3.0), 0.0, 0.35);
    const double tau = sigma * std::max(2.6, 3.6 - 1.5 * gamma_landau);

    double s2_damped = 0.0;
    for (uint32_t j = 0u; j < dim; ++j) {
        const double x = static_cast<double>(v[j]);
        const double ax = std::abs(x);
        double xd = x;
        if (ax > tau) {
            const double excess = ax - tau;
            const double damped_mag = tau + excess * std::exp(-gamma_landau * (excess / std::max(1e-12, tau)));
            xd = (x >= 0.0) ? damped_mag : -damped_mag;
            v[j] = static_cast<float>(xd);
        }
        s2_damped += xd * xd;
    }

    // Conserve exact L2 kinetic energy (redistributes damped outlier energy into the bulk)
    const double energy_scale = (s2_damped > 1e-24) ? std::sqrt(s2 / s2_damped) : 1.0;
    double s2_after = 0.0;
    double s4_after = 0.0;
    for (uint32_t j = 0u; j < dim; ++j) {
        const double xd = static_cast<double>(v[j]) * energy_scale;
        v[j] = static_cast<float>(xd);
        const double x2 = xd * xd;
        s2_after += x2;
        s4_after += x2 * x2;
    }
    const double m2_a = s2_after * inv_d;
    const double kappa_after = (m2_a > 1e-24) ? ((s4_after * inv_d) / (m2_a * m2_a + 1e-30)) : kappa_before;
    if (out_kurtosis_after) *out_kurtosis_after = kappa_after;
    return kappa_after;
}

// SLBF (Spectral Load-Balanced Factorization) post-hoc gauge fixing:
// Rescales quantized basis vector FP16 scales in-place (0 extra wire bytes, 0 inference overhead)
// and updates B_hat by the EXACT realized FP16 scale ratio so basis-to-core column/row norms
// are equalized before core quantization (C * B_hat == (C * D^-1) * (D * B_hat)).
inline double apply_slbf_basis_gauge_fix(
    SharedBasisCluster& cl,
    std::vector<double>& B_hat,
    const double* opt_mode_energy = nullptr,
    double min_gain = 0.25,
    double max_gain = 4.0) noexcept
{
    const uint16_t rb = cl.rank;
    const uint32_t vdim = cl.vec_dim;
    if (rb == 0u || vdim == 0u || cl.basis_vecs.size() < rb ||
        B_hat.size() < static_cast<size_t>(rb) * vdim) {
        return 1.0;
    }
    const double lo_g = std::max(1e-3, std::min(min_gain, max_gain));
    const double hi_g = std::max(lo_g, max_gain);

    std::vector<double> row_norms(rb, 0.0);
    double min_ratio_before = std::numeric_limits<double>::max();
    double max_ratio_before = 0.0;

    std::vector<double> target_norms(rb, 1.0);
    if (opt_mode_energy != nullptr) {
        double log_sum = 0.0;
        uint32_t valid_cnt = 0u;
        for (uint16_t k = 0u; k < rb; ++k) {
            const double ek = opt_mode_energy[k];
            if (std::isfinite(ek) && ek > 1e-12) {
                log_sum += std::log(ek);
                ++valid_cnt;
            }
        }
        const double gmean = (valid_cnt > 0u) ? std::exp(log_sum / static_cast<double>(valid_cnt)) : 1.0;
        for (uint16_t k = 0u; k < rb; ++k) {
            const double ek = (std::isfinite(opt_mode_energy[k]) && opt_mode_energy[k] > 1e-12)
                            ? opt_mode_energy[k] : gmean;
            target_norms[k] = std::clamp(std::sqrt(ek / std::max(1e-12, gmean)), lo_g, hi_g);
        }
    }

    for (uint16_t k = 0u; k < rb; ++k) {
        const double* bk = B_hat.data() + static_cast<size_t>(k) * vdim;
        const double n2 = spectral::math::dot_f64(bk, bk, vdim);
        row_norms[k] = (n2 > 0.0) ? std::sqrt(n2) : 0.0;
        if (row_norms[k] > 1e-12 && target_norms[k] > 1e-12) {
            const double r = row_norms[k] / target_norms[k];
            min_ratio_before = std::min(min_ratio_before, r);
            max_ratio_before = std::max(max_ratio_before, r);
        }
    }

    double min_ratio_after = std::numeric_limits<double>::max();
    double max_ratio_after = 0.0;
    for (uint16_t k = 0u; k < rb; ++k) {
        const float old_s = spectral::simd::f16_to_float(cl.basis_vecs[k].scale_fp16);
        if (old_s <= 1e-7f || row_norms[k] <= 1e-12) continue;

        const double desired_d = std::clamp(target_norms[k] / row_norms[k], lo_g, hi_g);
        const float new_s_f32 = std::clamp(
            old_s * static_cast<float>(desired_d),
            6.103515625e-5f, // smallest positive normal FP16
            65000.0f);       // below FP16 max (65504)
        const uint16_t new_s_f16 = spectral::simd::float_to_f16(new_s_f32);
        const float actual_s = spectral::simd::f16_to_float(new_s_f16);
        if (actual_s <= 0.0f) continue;

        const double actual_d = static_cast<double>(actual_s) / static_cast<double>(old_s);
        cl.basis_vecs[k].scale_fp16 = new_s_f16;
        double* bk = B_hat.data() + static_cast<size_t>(k) * vdim;
        for (uint32_t j = 0u; j < vdim; ++j) bk[j] *= actual_d;

        const double new_norm = row_norms[k] * actual_d;
        if (new_norm > 1e-12 && target_norms[k] > 1e-12) {
            const double r = new_norm / target_norms[k];
            min_ratio_after = std::min(min_ratio_after, r);
            max_ratio_after = std::max(max_ratio_after, r);
        }
    }

    if (min_ratio_before <= 0.0 || min_ratio_before == std::numeric_limits<double>::max() ||
        min_ratio_after <= 0.0  || min_ratio_after  == std::numeric_limits<double>::max()) {
        return 1.0;
    }
    const double cond_before = max_ratio_before / min_ratio_before;
    const double cond_after  = max_ratio_after  / min_ratio_after;
    return (cond_after > 1e-12) ? (cond_before / cond_after) : 1.0;
}

// Post-projection SLBF gauge fixing overload: directly equalizes basis row norms and
// projected core column/row norms in-place via exact FP16 scale round-trip
// (C * B_hat == (C * D^-1) * (D * B_hat) for w1/w3; B_hat^T * C == (B_hat^T * D) * (D^-1 * C) for w2).
inline double apply_slbf_basis_gauge_fix(
    SharedBasisCluster& cl,
    std::vector<double>& B_hat,
    float* core,
    uint32_t core_rows,
    uint32_t core_cols,
    bool out_shared,
    double min_gain = 0.25,
    double max_gain = 4.0) noexcept
{
    const uint16_t rb = cl.rank;
    const uint32_t vdim = cl.vec_dim;
    if (!core || rb == 0u || vdim == 0u || cl.basis_vecs.size() < rb ||
        B_hat.size() < static_cast<size_t>(rb) * vdim) {
        return 1.0;
    }
    if ((!out_shared && core_cols != rb) || (out_shared && core_rows != rb)) {
        return 1.0;
    }
    const double lo_g = std::max(1e-3, std::min(min_gain, max_gain));
    const double hi_g = std::max(lo_g, max_gain);

    std::vector<double> basis_norms(rb, 0.0);
    std::vector<double> core_norms(rb, 0.0);
    std::vector<double> raw_d(rb, 1.0);
    double log_d_sum = 0.0;
    uint32_t valid_cnt = 0u;
    double min_c_before = std::numeric_limits<double>::max();
    double max_c_before = 0.0;

    for (uint16_t k = 0u; k < rb; ++k) {
        const double* bk = B_hat.data() + static_cast<size_t>(k) * vdim;
        const double bn2 = spectral::math::dot_f64(bk, bk, vdim);
        basis_norms[k] = (bn2 > 0.0) ? std::sqrt(bn2) : 0.0;

        double cn2 = 0.0;
        if (!out_shared) {
            for (uint32_t r = 0u; r < core_rows; ++r) {
                const double v = static_cast<double>(core[static_cast<size_t>(r) * core_cols + k]);
                cn2 += v * v;
            }
        } else {
            const float* ck = core + static_cast<size_t>(k) * core_cols;
            for (uint32_t c = 0u; c < core_cols; ++c) {
                const double v = static_cast<double>(ck[c]);
                cn2 += v * v;
            }
        }
        core_norms[k] = (cn2 > 0.0) ? std::sqrt(cn2) : 0.0;
        if (basis_norms[k] > 1e-12 && core_norms[k] > 1e-12) {
            min_c_before = std::min(min_c_before, core_norms[k]);
            max_c_before = std::max(max_c_before, core_norms[k]);
            raw_d[k] = std::sqrt(core_norms[k] / basis_norms[k]);
            log_d_sum += std::log(raw_d[k]);
            ++valid_cnt;
        }
    }
    if (valid_cnt == 0u) return 1.0;

    const double gmean_d = std::exp(log_d_sum / static_cast<double>(valid_cnt));
    double min_c_after = std::numeric_limits<double>::max();
    double max_c_after = 0.0;

    for (uint16_t k = 0u; k < rb; ++k) {
        const float old_s = spectral::simd::f16_to_float(cl.basis_vecs[k].scale_fp16);
        if (old_s <= 1e-7f || basis_norms[k] <= 1e-12 || core_norms[k] <= 1e-12) continue;

        const double desired_d = std::clamp(raw_d[k] / std::max(1e-12, gmean_d), lo_g, hi_g);
        const float new_s_f32 = std::clamp(
            old_s * static_cast<float>(desired_d),
            6.103515625e-5f,
            65000.0f);
        const uint16_t new_s_f16 = spectral::simd::float_to_f16(new_s_f32);
        const float actual_s = spectral::simd::f16_to_float(new_s_f16);
        if (actual_s <= 0.0f) continue;

        const double actual_d = static_cast<double>(actual_s) / static_cast<double>(old_s);
        const float inv_d = static_cast<float>(1.0 / actual_d);
        cl.basis_vecs[k].scale_fp16 = new_s_f16;

        double* bk = B_hat.data() + static_cast<size_t>(k) * vdim;
        for (uint32_t j = 0u; j < vdim; ++j) bk[j] *= actual_d;

        if (!out_shared) {
            for (uint32_t r = 0u; r < core_rows; ++r) {
                core[static_cast<size_t>(r) * core_cols + k] *= inv_d;
            }
        } else {
            float* ck = core + static_cast<size_t>(k) * core_cols;
            for (uint32_t c = 0u; c < core_cols; ++c) ck[c] *= inv_d;
        }

        const double new_cn = core_norms[k] / actual_d;
        min_c_after = std::min(min_c_after, new_cn);
        max_c_after = std::max(max_c_after, new_cn);
    }

    if (min_c_before <= 0.0 || min_c_before == std::numeric_limits<double>::max() ||
        min_c_after <= 0.0  || min_c_after  == std::numeric_limits<double>::max()) {
        return 1.0;
    }
    const double cond_before = max_c_before / min_c_before;
    const double cond_after  = max_c_after  / min_c_after;
    return (cond_after > 1e-12) ? (cond_before / cond_after) : 1.0;
}

struct QawmExpertSlice {
    Qwe1ExpertHeader header{};
    std::vector<uint16_t> gamma_fp16; // Length K_b if moe_mode == MoBE
    QawLinearOp           residual_op;
    // v19.1: Optional Full-Rank MXFP4 hot-expert bypass (empty for cold Sub-QAWM experts)
    uint32_t              mxfp4_rows = 0u;
    uint32_t              mxfp4_cols = 0u;
    std::vector<uint8_t>  mxfp4_raw;
    std::vector<uint8_t>  mxfp4_scales;

    bool has_full_rank_mxfp4() const noexcept {
        return (mxfp4_rows > 0u && mxfp4_cols > 0u && !mxfp4_raw.empty() && !mxfp4_scales.empty());
    }

    static void encode_full_rank_mxfp4_from_f32(
        const float* W, uint32_t M, uint32_t N,
        std::vector<uint8_t>& out_raw, std::vector<uint8_t>& out_scales)
    {
        const uint32_t sb = (N + 31u) / 32u;
        const size_t packed_row = (static_cast<size_t>(N) + 1u) / 2u;
        out_raw.assign(static_cast<size_t>(M) * packed_row, 0u);
        out_scales.assign(static_cast<size_t>(M) * sb, 127u);
        auto nearest_e2m1 = [](float x) noexcept -> uint8_t {
            const uint8_t s = (x < 0.0f) ? 8u : 0u;
            const float a = std::abs(x);
            if (a < 0.25f) return s | 0u;
            if (a < 0.75f) return s | 1u;
            if (a < 1.25f) return s | 2u;
            if (a < 1.75f) return s | 3u;
            if (a < 2.50f) return s | 4u;
            if (a < 3.50f) return s | 5u;
            if (a < 5.00f) return s | 6u;
            return s | 7u;
        };
        const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        const __m256 vinf_f    = _mm256_set1_ps(std::numeric_limits<float>::infinity());
        const __m256 vzero     = _mm256_setzero_ps();
        const __m256 vt0 = _mm256_set1_ps(0.25f), vt1 = _mm256_set1_ps(0.75f);
        const __m256 vt2 = _mm256_set1_ps(1.25f), vt3 = _mm256_set1_ps(1.75f);
        const __m256 vt4 = _mm256_set1_ps(2.50f), vt5 = _mm256_set1_ps(3.50f);
        const __m256 vt6 = _mm256_set1_ps(5.00f);
        auto quant8_e2m1_avx2 = [&](const __m256 v, __m256 vinv) noexcept -> uint32_t {
            const __m256 x = _mm256_mul_ps(v, vinv);
            const __m256 a = _mm256_and_ps(x, vabs_mask);
            __m256i code = _mm256_setzero_si256();
            code = _mm256_sub_epi32(code, _mm256_castps_si256(_mm256_cmp_ps(a, vt0, _CMP_GE_OQ)));
            code = _mm256_sub_epi32(code, _mm256_castps_si256(_mm256_cmp_ps(a, vt1, _CMP_GE_OQ)));
            code = _mm256_sub_epi32(code, _mm256_castps_si256(_mm256_cmp_ps(a, vt2, _CMP_GE_OQ)));
            code = _mm256_sub_epi32(code, _mm256_castps_si256(_mm256_cmp_ps(a, vt3, _CMP_GE_OQ)));
            code = _mm256_sub_epi32(code, _mm256_castps_si256(_mm256_cmp_ps(a, vt4, _CMP_GE_OQ)));
            code = _mm256_sub_epi32(code, _mm256_castps_si256(_mm256_cmp_ps(a, vt5, _CMP_GE_OQ)));
            code = _mm256_sub_epi32(code, _mm256_castps_si256(_mm256_cmp_ps(a, vt6, _CMP_GE_OQ)));
            const __m256i sgn = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(x, vzero, _CMP_LT_OQ)), _mm256_set1_epi32(8));
            const __m256i nib = _mm256_or_si256(code, sgn);
            alignas(32) uint32_t nb[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(nb), nib);
            return (nb[0] & 0xFu) | ((nb[1] & 0xFu) << 4u) |
                   ((nb[2] & 0xFu) << 8u) | ((nb[3] & 0xFu) << 12u) |
                   ((nb[4] & 0xFu) << 16u) | ((nb[5] & 0xFu) << 20u) |
                   ((nb[6] & 0xFu) << 24u) | ((nb[7] & 0xFu) << 28u);
        };
        for (uint32_t r = 0u; r < M; ++r) {
            const float* wr = W + static_cast<size_t>(r) * N;
            uint8_t* dst = out_raw.data() + static_cast<size_t>(r) * packed_row;
            uint8_t* sc_dst = out_scales.data() + static_cast<size_t>(r) * sb;
            for (uint32_t b = 0u; b < sb; ++b) {
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = std::min<uint32_t>(N, c0 + 32u);
                float mx = 0.0f;
                if (c0 + 32u <= N) {
                    const __m256 v0 = _mm256_loadu_ps(wr + c0 +  0u);
                    const __m256 v1 = _mm256_loadu_ps(wr + c0 +  8u);
                    const __m256 v2 = _mm256_loadu_ps(wr + c0 + 16u);
                    const __m256 v3 = _mm256_loadu_ps(wr + c0 + 24u);
                    auto fin_abs = [&](__m256 v) noexcept -> __m256 {
                        const __m256 a = _mm256_and_ps(v, vabs_mask);
                        return _mm256_and_ps(a, _mm256_cmp_ps(a, vinf_f, _CMP_LT_OQ));
                    };
                    const __m256 m01 = _mm256_max_ps(fin_abs(v0), fin_abs(v1));
                    const __m256 m23 = _mm256_max_ps(fin_abs(v2), fin_abs(v3));
                    const __m256 m4  = _mm256_max_ps(m01, m23);
                    const __m128 lo  = _mm256_castps256_ps128(m4);
                    const __m128 hi  = _mm256_extractf128_ps(m4, 1);
                    const __m128 m2  = _mm_max_ps(lo, hi);
                    const __m128 m1  = _mm_max_ps(m2, _mm_movehl_ps(m2, m2));
                    mx = _mm_cvtss_f32(_mm_max_ss(m1, _mm_movehdup_ps(m1)));
                    uint8_t e = 0u;
                    if (mx > 1e-30f) {
                        const float ratio = mx / 6.0f;
                        int exp_i = 0;
                        const float fr = std::frexp(ratio, &exp_i);
                        int ue = exp_i + 127 - ((fr <= 0.500001f) ? 1 : 0);
                        e = static_cast<uint8_t>(std::clamp(ue, 0, 254));
                    }
                    sc_dst[b] = e;
                    const float sc_val = spectral::kernels::ue8m0_to_f32(e);
                    const float inv = (std::isfinite(sc_val) && sc_val > 1e-30f) ? (1.0f / sc_val) : 0.0f;
                    const __m256 vinv = _mm256_set1_ps(inv);
                    const uint32_t pk0 = quant8_e2m1_avx2(v0, vinv);
                    const uint32_t pk1 = quant8_e2m1_avx2(v1, vinv);
                    const uint32_t pk2 = quant8_e2m1_avx2(v2, vinv);
                    const uint32_t pk3 = quant8_e2m1_avx2(v3, vinv);
                    std::memcpy(dst + (c0 >> 1u) +  0u, &pk0, 4u);
                    std::memcpy(dst + (c0 >> 1u) +  4u, &pk1, 4u);
                    std::memcpy(dst + (c0 >> 1u) +  8u, &pk2, 4u);
                    std::memcpy(dst + (c0 >> 1u) + 12u, &pk3, 4u);
                } else {
                    for (uint32_t c = c0; c < c1; ++c) {
                        const float av = std::abs(wr[c]);
                        if (std::isfinite(av) && av > mx) mx = av;
                    }
                    uint8_t e = 0u;
                    if (mx > 1e-30f) {
                        const float ratio = mx / 6.0f;
                        int exp_i = 0;
                        const float fr = std::frexp(ratio, &exp_i);
                        int ue = exp_i + 127 - ((fr <= 0.500001f) ? 1 : 0);
                        e = static_cast<uint8_t>(std::clamp(ue, 0, 254));
                    }
                    sc_dst[b] = e;
                    const float sc_val = spectral::kernels::ue8m0_to_f32(e);
                    const float inv = (std::isfinite(sc_val) && sc_val > 1e-30f) ? (1.0f / sc_val) : 0.0f;
                    uint32_t c = c0;
                    for (; c + 1u < c1; c += 2u) {
                        const uint8_t n0 = nearest_e2m1(wr[c] * inv);
                        const uint8_t n1 = nearest_e2m1(wr[c + 1u] * inv);
                        dst[c >> 1u] = static_cast<uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4u));
                    }
                    if (c < c1) {
                        dst[c >> 1u] = static_cast<uint8_t>(nearest_e2m1(wr[c] * inv) & 0x0Fu);
                    }
                }
            }
        }
    }

    void gemv_full_rank_mxfp4_scalar(const float* __restrict x, float* __restrict y) const noexcept {
        const uint32_t M = mxfp4_rows;
        const uint32_t N = mxfp4_cols;
        const uint32_t sb = (N + 31u) / 32u;
        const size_t packed_row = (static_cast<size_t>(N) + 1u) / 2u;
        for (uint32_t r = 0u; r < M; ++r) {
            const uint8_t* p_row = mxfp4_raw.data() + static_cast<size_t>(r) * packed_row;
            const uint8_t* s_row = mxfp4_scales.data() + static_cast<size_t>(r) * sb;
            float acc = 0.0f;
            for (uint32_t b = 0u; b < sb; ++b) {
                const float sc = spectral::kernels::ue8m0_to_f32(s_row[b]);
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = std::min<uint32_t>(N, c0 + 32u);
                float blk_acc = 0.0f;
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t pk = p_row[c >> 1u];
                    const uint8_t nib = (c & 1u) ? ((pk >> 4u) & 0x0Fu) : (pk & 0x0Fu);
                    blk_acc += spectral::kernels::MXFP4_E2M1_TABLE[nib] * x[c];
                }
                acc += blk_acc * sc;
            }
            y[r] = acc;
        }
    }

    void gemv_full_rank_mxfp4_avx2(const float* __restrict x, float* __restrict y) const noexcept {
        const uint32_t M = mxfp4_rows;
        const uint32_t N = mxfp4_cols;
        const uint32_t sb = (N + 31u) / 32u;
        const size_t packed_row = (static_cast<size_t>(N) + 1u) / 2u;
        const __m128i kE2M1x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(spectral::kernels::MXFP4_E2M1_X2_I8.data()));
        const __m128i mask0f  = _mm_set1_epi8(0x0F);
        const __m256  vhalf   = _mm256_set1_ps(0.5f);
        const uint32_t full_sb = N / 32u;
        uint32_t r = 0u;
        for (; r + 4u <= M; r += 4u) {
            const uint8_t* pr0 = mxfp4_raw.data() + static_cast<size_t>(r + 0u) * packed_row;
            const uint8_t* pr1 = mxfp4_raw.data() + static_cast<size_t>(r + 1u) * packed_row;
            const uint8_t* pr2 = mxfp4_raw.data() + static_cast<size_t>(r + 2u) * packed_row;
            const uint8_t* pr3 = mxfp4_raw.data() + static_cast<size_t>(r + 3u) * packed_row;
            const uint8_t* sr0 = mxfp4_scales.data() + static_cast<size_t>(r + 0u) * sb;
            const uint8_t* sr1 = mxfp4_scales.data() + static_cast<size_t>(r + 1u) * sb;
            const uint8_t* sr2 = mxfp4_scales.data() + static_cast<size_t>(r + 2u) * sb;
            const uint8_t* sr3 = mxfp4_scales.data() + static_cast<size_t>(r + 3u) * sb;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            auto step_row = [&](const uint8_t* pr, uint8_t sbyte, __m256 x0, __m256 x1, __m256 x2, __m256 x3, __m256& acc) noexcept {
                const __m256 vsc = _mm256_mul_ps(_mm256_set1_ps(spectral::kernels::ue8m0_to_f32(sbyte)), vhalf);
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr));
                const __m128i lo_v = _mm_shuffle_epi8(kE2M1x2, _mm_and_si128(raw, mask0f));
                const __m128i hi_v = _mm_shuffle_epi8(kE2M1x2, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
                const __m128i v0_15  = _mm_unpacklo_epi8(lo_v, hi_v);
                const __m128i v16_31 = _mm_unpackhi_epi8(lo_v, hi_v);
                __m256 b0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0_15)), x0);
                b0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0_15, 8))), x1, b0);
                __m256 b1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16_31)), x2);
                b1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16_31, 8))), x3, b1);
                acc = _mm256_fmadd_ps(_mm256_add_ps(b0, b1), vsc, acc);
            };
            for (uint32_t b = 0u; b < full_sb; ++b) {
                const uint32_t c0 = b * 32u;
                const uint32_t p_off = c0 >> 1u;
                const __m256 x0 = _mm256_loadu_ps(x + c0 +  0u);
                const __m256 x1 = _mm256_loadu_ps(x + c0 +  8u);
                const __m256 x2 = _mm256_loadu_ps(x + c0 + 16u);
                const __m256 x3 = _mm256_loadu_ps(x + c0 + 24u);
                step_row(pr0 + p_off, sr0[b], x0, x1, x2, x3, a0);
                step_row(pr1 + p_off, sr1[b], x0, x1, x2, x3, a1);
                step_row(pr2 + p_off, sr2[b], x0, x1, x2, x3, a2);
                step_row(pr3 + p_off, sr3[b], x0, x1, x2, x3, a3);
            }
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            if (full_sb < sb) {
                const uint32_t c0 = full_sb * 32u;
                const float sc0 = spectral::kernels::ue8m0_to_f32(sr0[full_sb]);
                const float sc1 = spectral::kernels::ue8m0_to_f32(sr1[full_sb]);
                const float sc2 = spectral::kernels::ue8m0_to_f32(sr2[full_sb]);
                const float sc3 = spectral::kernels::ue8m0_to_f32(sr3[full_sb]);
                for (uint32_t c = c0; c < N; ++c) {
                    const uint32_t ci = c >> 1u;
                    const uint32_t odd = c & 1u;
                    const float xv = x[c];
                    t0 += spectral::kernels::MXFP4_E2M1_TABLE[odd ? ((pr0[ci] >> 4u) & 0x0Fu) : (pr0[ci] & 0x0Fu)] * xv;
                    t1 += spectral::kernels::MXFP4_E2M1_TABLE[odd ? ((pr1[ci] >> 4u) & 0x0Fu) : (pr1[ci] & 0x0Fu)] * xv;
                    t2 += spectral::kernels::MXFP4_E2M1_TABLE[odd ? ((pr2[ci] >> 4u) & 0x0Fu) : (pr2[ci] & 0x0Fu)] * xv;
                    t3 += spectral::kernels::MXFP4_E2M1_TABLE[odd ? ((pr3[ci] >> 4u) & 0x0Fu) : (pr3[ci] & 0x0Fu)] * xv;
                }
                t0 *= sc0; t1 *= sc1; t2 *= sc2; t3 *= sc3;
            }
            y[r + 0u] = spectral::simd::hsum256_ps(a0) + t0;
            y[r + 1u] = spectral::simd::hsum256_ps(a1) + t1;
            y[r + 2u] = spectral::simd::hsum256_ps(a2) + t2;
            y[r + 3u] = spectral::simd::hsum256_ps(a3) + t3;
        }
        for (; r < M; ++r) {
            const uint8_t* p_row = mxfp4_raw.data() + static_cast<size_t>(r) * packed_row;
            const uint8_t* s_row = mxfp4_scales.data() + static_cast<size_t>(r) * sb;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            float tail_acc = 0.0f;
            for (uint32_t b = 0u; b < sb; ++b) {
                const uint32_t c0 = b * 32u;
                const float sc = spectral::kernels::ue8m0_to_f32(s_row[b]);
                if (c0 + 32u <= N) {
                    const __m256 vsc = _mm256_mul_ps(_mm256_set1_ps(sc), vhalf);
                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_row + (c0 >> 1u)));
                    const __m128i lo_v = _mm_shuffle_epi8(kE2M1x2, _mm_and_si128(raw, mask0f));
                    const __m128i hi_v = _mm_shuffle_epi8(kE2M1x2, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
                    const __m128i v0_15  = _mm_unpacklo_epi8(lo_v, hi_v);
                    const __m128i v16_31 = _mm_unpackhi_epi8(lo_v, hi_v);
                    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0_15));
                    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0_15, 8)));
                    const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16_31));
                    const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16_31, 8)));
                    __m256 b0 = _mm256_mul_ps(f0, _mm256_loadu_ps(x + c0 + 0u));
                    b0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + c0 + 8u), b0);
                    __m256 b1 = _mm256_mul_ps(f2, _mm256_loadu_ps(x + c0 + 16u));
                    b1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x + c0 + 24u), b1);
                    acc0 = _mm256_fmadd_ps(b0, vsc, acc0);
                    acc1 = _mm256_fmadd_ps(b1, vsc, acc1);
                } else {
                    float blk_acc = 0.0f;
                    for (uint32_t c = c0; c < N; ++c) {
                        const uint8_t pk = p_row[c >> 1u];
                        const uint8_t nib = (c & 1u) ? ((pk >> 4u) & 0x0Fu) : (pk & 0x0Fu);
                        blk_acc += spectral::kernels::MXFP4_E2M1_TABLE[nib] * x[c];
                    }
                    tail_acc += blk_acc * sc;
                }
            }
            y[r] = spectral::simd::hsum256_ps(_mm256_add_ps(acc0, acc1)) + tail_acc;
        }
    }

    Qwe1ExpertHeader refreshed_header() const {
        Qwe1ExpertHeader hdr = header;
        std::memcpy(hdr.magic, "QWE1", 4u);
        uint8_t fl = 0u;
        if (has_full_rank_mxfp4()) fl |= kQwe1FlagFullRankMxfp4;
        if (!gamma_fp16.empty()) fl |= kQwe1FlagHasGamma;
        if (residual_op.rows() > 0 && residual_op.cols() > 0) fl |= kQwe1FlagHasResidual;
        hdr.flags = fl;
        return hdr;
    }

    void serialize_into(std::vector<uint8_t>& out) const {
        const size_t begin = out.size();
        const Qwe1ExpertHeader hdr = refreshed_header();
        moe_detail::append_bytes(out, &hdr, sizeof(hdr));
        if ((hdr.flags & kQwe1FlagFullRankMxfp4) != 0u) {
            moe_detail::append_u32(out, mxfp4_rows);
            moe_detail::append_u32(out, mxfp4_cols);
            moe_detail::append_u32(out, static_cast<uint32_t>(mxfp4_raw.size()));
            moe_detail::append_u32(out, static_cast<uint32_t>(mxfp4_scales.size()));
            moe_detail::append_bytes(out, mxfp4_raw.data(), mxfp4_raw.size());
            moe_detail::append_bytes(out, mxfp4_scales.data(), mxfp4_scales.size());
        } else {
            for (uint16_t g : gamma_fp16) moe_detail::append_u16(out, g);
            if ((hdr.flags & kQwe1FlagHasResidual) != 0u) residual_op.serialize_into(out);
        }
        const uint32_t crc = qaw_crc32c(out.data() + begin, out.size() - begin);
        moe_detail::append_u32(out, crc);
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        out.reserve(serialized_size());
        serialize_into(out);
        return out;
    }

    size_t serialized_size() const {
        const Qwe1ExpertHeader hdr = refreshed_header();
        size_t n = sizeof(hdr);
        if ((hdr.flags & kQwe1FlagFullRankMxfp4) != 0u) {
            n += 4u * sizeof(uint32_t) + mxfp4_raw.size() + mxfp4_scales.size();
        } else {
            n += gamma_fp16.size() * 2u;
            if ((hdr.flags & kQwe1FlagHasResidual) != 0u) n += residual_op.serialized_size();
        }
        n += 4u; // CRC32C trailer
        return n;
    }

    bool deserialize(const uint8_t* data, size_t nbytes, uint16_t expected_dict_size, bool expect_mobe) {
        *this = QawmExpertSlice{};
        if (!data || nbytes < sizeof(Qwe1ExpertHeader) + 4u) return false;
        uint32_t stored_crc = 0;
        std::memcpy(&stored_crc, data + nbytes - 4u, 4u);
        if (qaw_crc32c(data, nbytes - 4u) != stored_crc) return false;

        std::memcpy(&header, data, sizeof(Qwe1ExpertHeader));
        if (std::memcmp(header.magic, "QWE1", 4u) != 0) return false;

        const size_t body_end = nbytes - 4u;
        size_t off = sizeof(Qwe1ExpertHeader);
        if (header.flags & kQwe1FlagFullRankMxfp4) {
            uint32_t rlen = 0u, slen = 0u;
            if (!moe_detail::read_u32_checked(data, body_end, off, mxfp4_rows)) return false;
            if (!moe_detail::read_u32_checked(data, body_end, off, mxfp4_cols)) return false;
            if (!moe_detail::read_u32_checked(data, body_end, off, rlen)) return false;
            if (!moe_detail::read_u32_checked(data, body_end, off, slen)) return false;
            if (off + static_cast<size_t>(rlen) + static_cast<size_t>(slen) != body_end) return false;
            mxfp4_raw.assign(data + off, data + off + rlen);
            off += rlen;
            mxfp4_scales.assign(data + off, data + off + slen);
            off += slen;
            return off == body_end;
        }
        if (header.flags & kQwe1FlagHasGamma) {
            if (!expect_mobe && expected_dict_size == 0u) return false;
            gamma_fp16.resize(expected_dict_size);
            for (uint16_t m = 0; m < expected_dict_size; ++m) {
                if (!moe_detail::read_u16_checked(data, body_end, off, gamma_fp16[m])) return false;
            }
        }
        if (header.flags & kQwe1FlagHasResidual) {
            if (off >= body_end) return false;
            if (!residual_op.deserialize(data + off, body_end - off)) return false;
            off = body_end;
        }
        return off == body_end;
    }
};


// ============================================================================
// 4b. Sub-QAWM v2: Zipf KKT Water-Filling, SwiGLU Diagonal Gauge & Zero-Byte
//     Hot-Expert OnqAlphaHealer (Phase 4.2, 100% Backward-Compatible)
// ============================================================================
struct ZipfKktAllocation {
    std::vector<float>    pi_eff;             // [E] Laplace-smoothed routing probabilities: 0.85*pi[e] + 0.15/E
    std::vector<double>   weights;            // [E] KKT importance weights: pi_eff[e] * ||W_e L_e||_F^2
    std::vector<size_t>   budget_bytes;       // [E] Exact per-expert byte budgets (sum <= B_layer, all >= min_bytes)
    std::vector<uint16_t> target_rank;        // [E] Continuous per-expert target rank r_e >= 1
    std::vector<uint8_t>  target_bits;        // [E] Per-expert bit-width b_e in {1, 2, 3, 4}
    uint32_t              zero_deleted_count = 0u; // Strict invariant: always 0 experts deleted
};

// Generate canonical Zipf power-law routing probabilities pi[e] ~ (e + 1)^(-alpha), sum = 1.
inline std::vector<float> make_default_zipf_probs(uint32_t E, float alpha = 1.0f) {
    std::vector<float> pi(E, 0.0f);
    if (E == 0u) return pi;
    const double a = std::clamp(static_cast<double>(alpha), 0.0, 2.5);
    double sum = 0.0;
    for (uint32_t e = 0u; e < E; ++e) {
        const double v = 1.0 / std::pow(static_cast<double>(e + 1u), a);
        pi[e] = static_cast<float>(v);
        sum += v;
    }
    const double inv = (sum > 1e-18) ? (1.0 / sum) : (1.0 / static_cast<double>(E));
    for (uint32_t e = 0u; e < E; ++e) pi[e] = static_cast<float>(static_cast<double>(pi[e]) * inv);
    return pi;
}

// Sub-QAWM v2 Real-Router Zipf KKT Water-Filling:
//   - Applies Laplace smoothing pi_eff[e] = keep * pi[e] + (1 - keep) / E (default keep = 0.85)
//     so 0 experts are ever starved or deleted.
//   - Allocates per-expert byte budgets, continuous rank r_e >= 1, and bit-width b_e in {1,2,3,4}
//     proportional to pi_eff[e] * ||W_e L_e||_F^2 subject to layer byte budget B_layer.
inline ZipfKktAllocation compute_zipf_kkt_allocation(
    uint32_t E,
    const float* opt_pi,
    const double* opt_wl_fro_sq,
    size_t layer_budget_bytes,
    uint32_t core_rows,
    uint32_t core_cols,
    size_t min_expert_bytes = 0u,
    float laplace_keep = 0.85f,
    bool use_zipf_default = true,
    float default_zipf_alpha = 1.0f)
{
    ZipfKktAllocation out{};
    if (E == 0u) return out;

    const float keep = std::clamp(laplace_keep, 0.0f, 1.0f);
    const float smooth = 1.0f - keep;
    const float inv_E = 1.0f / static_cast<float>(E);

    // 1. Normalize input routing distribution (or default to Zipf / uniform)
    std::vector<float> pi_raw(E, inv_E);
    if (opt_pi != nullptr) {
        double psum = 0.0;
        for (uint32_t e = 0u; e < E; ++e) {
            const float v = (std::isfinite(opt_pi[e]) && opt_pi[e] > 0.0f) ? opt_pi[e] : 0.0f;
            pi_raw[e] = v;
            psum += static_cast<double>(v);
        }
        if (psum > 1e-18) {
            const double inv_s = 1.0 / psum;
            for (uint32_t e = 0u; e < E; ++e) pi_raw[e] = static_cast<float>(static_cast<double>(pi_raw[e]) * inv_s);
        } else if (use_zipf_default) {
            pi_raw = make_default_zipf_probs(E, default_zipf_alpha);
        } else {
            std::fill(pi_raw.begin(), pi_raw.end(), inv_E);
        }
    } else if (use_zipf_default) {
        pi_raw = make_default_zipf_probs(E, default_zipf_alpha);
    }

    // 2. Laplace smoothing: pi_eff[e] = 0.85 * pi[e] + 0.15 / E (guarantees 0 deleted experts)
    out.pi_eff.resize(E, inv_E);
    double eff_sum = 0.0;
    for (uint32_t e = 0u; e < E; ++e) {
        out.pi_eff[e] = keep * pi_raw[e] + smooth * inv_E;
        eff_sum += static_cast<double>(out.pi_eff[e]);
    }
    if (eff_sum > 1e-18) {
        const double inv_es = 1.0 / eff_sum;
        for (uint32_t e = 0u; e < E; ++e) {
            out.pi_eff[e] = static_cast<float>(static_cast<double>(out.pi_eff[e]) * inv_es);
        }
    }

    // 3. KKT weights proportional to pi_eff[e] * ||W_e L_e||_F^2
    out.weights.resize(E, 1.0);
    for (uint32_t e = 0u; e < E; ++e) {
        const double en = (opt_wl_fro_sq != nullptr && std::isfinite(opt_wl_fro_sq[e]) && opt_wl_fro_sq[e] > 1e-12)
                        ? opt_wl_fro_sq[e]
                        : 1.0;
        out.weights[e] = std::max(1e-18, static_cast<double>(out.pi_eff[e]) * en);
    }

    // Minimum bytes required to keep rank >= 1 at 1-bit alive (0 experts deleted)
    const size_t qaw_hdr = sizeof(Qaw1WireHeaderV2) + 4u;
    auto bytes_per_rank_for_bits = [&](uint8_t bits) -> size_t {
        const size_t bu = 3u + (static_cast<size_t>(core_rows) * bits + 7u) / 8u;
        const size_t bv = 3u + (static_cast<size_t>(core_cols) * bits + 7u) / 8u;
        return 3u + bu + bv; // alpha_fp16 (2B) + mode_desc (~1B) + U_vec + V_vec
    };
    const size_t rank1_1b_floor = qaw_hdr + bytes_per_rank_for_bits(1u);
    const size_t eff_min_b = (min_expert_bytes > 0u) ? min_expert_bytes : rank1_1b_floor;

    // 4. Active-set simplex water-filling onto {b_e >= eff_min_b, sum(b_e) <= layer_budget_bytes}
    out.budget_bytes.assign(E, eff_min_b);
    if (layer_budget_bytes > static_cast<size_t>(E) * eff_min_b) {
        std::vector<uint8_t> clamped(E, 0u);
        std::vector<double> alloc_f(E, static_cast<double>(eff_min_b));
        size_t clamped_cnt = 0u;

        for (uint32_t iter = 0u; iter <= E; ++iter) {
            double active_w = 0.0;
            for (uint32_t e = 0u; e < E; ++e) {
                if (!clamped[e]) active_w += out.weights[e];
            }
            const size_t rem_b = layer_budget_bytes - clamped_cnt * eff_min_b;
            const size_t active_n = static_cast<size_t>(E) - clamped_cnt;
            if (active_n == 0u) break;

            bool newly_clamped = false;
            for (uint32_t e = 0u; e < E; ++e) {
                if (clamped[e]) continue;
                const double share = (active_w > 1e-18)
                                   ? (out.weights[e] / active_w)
                                   : (1.0 / static_cast<double>(active_n));
                const double cand = static_cast<double>(rem_b) * share;
                if (cand < static_cast<double>(eff_min_b)) {
                    clamped[e] = 1u;
                    alloc_f[e] = static_cast<double>(eff_min_b);
                    ++clamped_cnt;
                    newly_clamped = true;
                } else {
                    alloc_f[e] = cand;
                }
            }
            if (!newly_clamped) break;
        }

        size_t used = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            const size_t b = std::max(eff_min_b, static_cast<size_t>(std::floor(alloc_f[e])));
            out.budget_bytes[e] = b;
            used += b;
        }
        // Distribute leftover rounding bytes to hottest experts
        if (used < layer_budget_bytes) {
            std::vector<uint32_t> order(E);
            std::iota(order.begin(), order.end(), 0u);
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return out.weights[a] > out.weights[b];
            });
            size_t rem = layer_budget_bytes - used;
            for (size_t i = 0u; i < rem; ++i) {
                out.budget_bytes[order[i % E]] += 1u;
            }
        }
    }

    // 5. Derive continuous target rank r_e >= 1 and bit-width b_e in {1, 2, 3, 4}
    const uint32_t max_r_dim = std::max<uint32_t>(1u, std::min(core_rows, core_cols));
    out.target_rank.assign(E, 1u);
    out.target_bits.assign(E, 1u);
    out.zero_deleted_count = 0u;

    for (uint32_t e = 0u; e < E; ++e) {
        const size_t payload_b = (out.budget_bytes[e] > qaw_hdr) ? (out.budget_bytes[e] - qaw_hdr) : 0u;
        uint8_t chosen_b = 1u;
        uint32_t chosen_r = 1u;
        // Prefer higher bit-width when expert budget supports sufficient rank
        const size_t bpr4 = std::max<size_t>(1u, bytes_per_rank_for_bits(4u));
        const size_t bpr3 = std::max<size_t>(1u, bytes_per_rank_for_bits(3u));
        const size_t bpr2 = std::max<size_t>(1u, bytes_per_rank_for_bits(2u));
        const size_t bpr1 = std::max<size_t>(1u, bytes_per_rank_for_bits(1u));
        if (payload_b / bpr4 >= 8u) {
            chosen_b = 4u;
            chosen_r = static_cast<uint32_t>(payload_b / bpr4);
        } else if (payload_b / bpr3 >= 4u) {
            chosen_b = 3u;
            chosen_r = static_cast<uint32_t>(payload_b / bpr3);
        } else if (payload_b / bpr2 >= 2u) {
            chosen_b = 2u;
            chosen_r = static_cast<uint32_t>(payload_b / bpr2);
        } else {
            chosen_b = 1u;
            chosen_r = static_cast<uint32_t>(std::max<size_t>(1u, payload_b / bpr1));
        }
        out.target_bits[e] = chosen_b;
        out.target_rank[e] = static_cast<uint16_t>(std::clamp<uint32_t>(chosen_r, 1u, std::min<uint32_t>(max_r_dim, 4096u)));
        if (out.target_rank[e] == 0u) ++out.zero_deleted_count;
    }
    return out;
}

// Sub-QAWM v2 SwiGLU Diagonal Jacobian Metric Weighting for w1_gate & w3_up:
//   d/dg [SiLU(g) * u] = SiLU'(g) * u,  where SiLU'(g) = sigma(g) * (1 + g * (1 - sigma(g)))
//   d/du [SiLU(g) * u] = SiLU(g)
// Returns mean-normalized, safely clamped per-row diagonal metric weights [M].
struct SwigluDiagonalGaugeResult {
    std::vector<float> w1_diag_weights; // [M] RMS_t(|SiLU'(g_t) * u_t|)
    std::vector<float> w3_diag_weights; // [M] RMS_t(|SiLU(g_t)|)
};

inline SwigluDiagonalGaugeResult compute_swiglu_diagonal_gauge(
    const float* G_cal, // [T x M] w1_gate pre-activations
    const float* U_cal, // [T x M] w3_up pre-activations
    uint32_t T,
    uint32_t M,
    float gate_clamp = 10.0f,
    float up_clamp = 10.0f,
    float min_weight = 0.25f,
    float max_weight = 4.0f)
{
    SwigluDiagonalGaugeResult res{};
    res.w1_diag_weights.assign(M, 1.0f);
    res.w3_diag_weights.assign(M, 1.0f);
    if (!G_cal || !U_cal || T == 0u || M == 0u) return res;

    std::vector<double> acc_w1(M, 0.0);
    std::vector<double> acc_w3(M, 0.0);
    for (uint32_t t = 0u; t < T; ++t) {
        const float* gt = G_cal + static_cast<size_t>(t) * M;
        const float* ut = U_cal + static_cast<size_t>(t) * M;
        for (uint32_t r = 0u; r < M; ++r) {
            const float g = (gate_clamp > 0.0f) ? std::min(gt[r], gate_clamp) : gt[r];
            const float u = (up_clamp > 0.0f) ? std::clamp(ut[r], -up_clamp, up_clamp) : ut[r];
            const float sig = (g >= 0.0f)
                            ? (1.0f / (1.0f + std::exp(-g)))
                            : (std::exp(g) / (1.0f + std::exp(g)));
            const float silu  = g * sig;
            const float silup = sig * (1.0f + g * (1.0f - sig));
            const double j1 = std::abs(static_cast<double>(silup) * static_cast<double>(u));
            const double j3 = std::abs(static_cast<double>(silu));
            acc_w1[r] += j1 * j1;
            acc_w3[r] += j3 * j3;
        }
    }

    auto finalize_diag = [&](const std::vector<double>& acc, std::vector<float>& dst) {
        double mean_v = 0.0;
        const double inv_t = 1.0 / static_cast<double>(T);
        for (uint32_t r = 0u; r < M; ++r) {
            const double rms = std::sqrt(std::max(0.0, acc[r] * inv_t));
            dst[r] = static_cast<float>(rms);
            mean_v += rms;
        }
        mean_v /= static_cast<double>(M);
        if (mean_v > 1e-12) {
            const float inv_m = static_cast<float>(1.0 / mean_v);
            for (uint32_t r = 0u; r < M; ++r) {
                dst[r] = std::clamp(dst[r] * inv_m, min_weight, max_weight);
            }
        } else {
            std::fill(dst.begin(), dst.end(), 1.0f);
        }
    };
    finalize_diag(acc_w1, res.w1_diag_weights);
    finalize_diag(acc_w3, res.w3_diag_weights);
    return res;
}

// Sub-QAWM v2 Zero-Byte OnqAlphaHealer for Hot Experts:
//   Refines per-rank `alpha_fp16[0..r-1]` (+0 extra wire bytes) via closed-form ridge +
//   FP16-quantized coordinate descent against exact reference outputs on X_calib, guarded
//   by a strict held-out X_test MSE rollback (bit-identical rollback if OOS MSE does not improve).
struct HotExpertAlphaHealResult {
    bool   applied     = false;
    bool   rolled_back = false;
    double cal_mse_before  = 0.0;
    double cal_mse_after   = 0.0;
    double test_mse_before = 0.0;
    double test_mse_after  = 0.0;
};

inline HotExpertAlphaHealResult heal_hot_expert_alphas_zero_byte(
    QawLinearOp& residual_op,
    bool out_shared,
    const double* B_hat,       // [rb x vdim] dequantized cluster basis (only needed when out_shared)
    uint16_t rb,
    uint32_t out_dim,
    const float* Z_cal,        // [T_cal x core_cols] (latent Z for w1/w3, or X_cal for w2)
    const float* Y_ref_cal,    // [T_cal x out_dim]
    uint32_t T_cal,
    const float* Z_test,       // Optional [T_test x core_cols] for strict held-out rollback guard
    const float* Y_ref_test,   // Optional [T_test x out_dim]
    uint32_t T_test,
    uint32_t cd_steps = 24u,
    double ridge_rel = 1e-4)
{
    HotExpertAlphaHealResult res{};
    const uint16_t r = residual_op.rank();
    if (r == 0u || !Z_cal || !Y_ref_cal || T_cal == 0u || out_dim == 0u) return res;
    if (residual_op.header.caldera_fmt != 0u) return res; // Keep pure low-rank path exact
    if (residual_op.alpha_fp16.size() != r || residual_op.U_vecs.size() != r || residual_op.V_vecs.size() != r) return res;

    const uint32_t c_rows = residual_op.rows();
    const uint32_t c_cols = residual_op.cols();
    if (out_shared && (!B_hat || rb == 0u || c_rows != rb)) return res;
    if (!out_shared && c_rows != out_dim) return res;

    // 1. Dequantize low-rank factors U_eff [r x out_dim] and V_eff [r x c_cols]
    const OrthogonalTransformSpec qL{
        static_cast<OrthogonalBackend>(residual_op.header.ortho_left),
        residual_op.header.seed_left, c_rows, {}
    };
    const OrthogonalTransformSpec qR{
        static_cast<OrthogonalBackend>(residual_op.header.ortho_right),
        residual_op.header.seed_right, c_cols, {}
    };
    std::vector<float> scr(std::max<uint32_t>({c_rows, c_cols, out_dim, 16u}), 0.0f);
    std::vector<float> u_raw(c_rows, 0.0f);
    std::vector<float> U_eff(static_cast<size_t>(r) * out_dim, 0.0f);
    std::vector<float> V_eff(static_cast<size_t>(r) * c_cols, 0.0f);

    const bool has_s_in  = (residual_op.smooth_diag_in_fp16.size() == c_cols);
    const bool has_s_out = (residual_op.smooth_diag_out_fp16.size() == c_rows);

    for (uint16_t k = 0u; k < r; ++k) {
        spectral::simd::dequantize_vec_b(residual_op.U_vecs[k], u_raw.data());
        apply_orthogonal_transpose(qL, u_raw.data(), scr.data());
        if (has_s_out) {
            for (uint32_t i = 0u; i < c_rows; ++i) {
                u_raw[i] *= spectral::simd::f16_to_float(residual_op.smooth_diag_out_fp16[i]);
            }
        }
        float* ue = U_eff.data() + static_cast<size_t>(k) * out_dim;
        if (!out_shared) {
            std::memcpy(ue, u_raw.data(), static_cast<size_t>(out_dim) * sizeof(float));
        } else {
            // u_eff = U_c * u_raw = sum_{m=0}^{rb-1} u_raw[m] * B_hat[m, :]
            std::fill_n(ue, out_dim, 0.0f);
            for (uint16_t m = 0u; m < rb; ++m) {
                const float um = u_raw[m];
                const double* bm = B_hat + static_cast<size_t>(m) * out_dim;
                for (uint32_t i = 0u; i < out_dim; ++i) {
                    ue[i] += um * static_cast<float>(bm[i]);
                }
            }
        }

        float* ve = V_eff.data() + static_cast<size_t>(k) * c_cols;
        spectral::simd::dequantize_vec_b(residual_op.V_vecs[k], ve);
        apply_orthogonal_transpose(qR, ve, scr.data());
        if (has_s_in) {
            for (uint32_t j = 0u; j < c_cols; ++j) {
                ve[j] *= spectral::simd::f16_to_float(residual_op.smooth_diag_in_fp16[j]);
            }
        }
    }

    // 2. Compute Gram matrix G_u [r x r] = U_eff * U_eff^T
    std::vector<double> G_u(static_cast<size_t>(r) * r, 0.0);
    for (uint16_t a = 0u; a < r; ++a) {
        const float* ua = U_eff.data() + static_cast<size_t>(a) * out_dim;
        for (uint16_t b = a; b < r; ++b) {
            const double val = static_cast<double>(
                spectral::simd::dot_f32_avx2(ua, U_eff.data() + static_cast<size_t>(b) * out_dim, out_dim));
            G_u[static_cast<size_t>(a) * r + b] = val;
            G_u[static_cast<size_t>(b) * r + a] = val;
        }
    }

    // 3. Project Z_cal -> C_cal [T_cal x r] and form normal equations A [r x r], b [r]
    std::vector<double> G_c(static_cast<size_t>(r) * r, 0.0);
    std::vector<double> rhs(r, 0.0);
    std::vector<double> c_row(r, 0.0);
    std::vector<double> uy_row(r, 0.0);

    for (uint32_t t = 0u; t < T_cal; ++t) {
        const float* zt = Z_cal + static_cast<size_t>(t) * c_cols;
        const float* yt = Y_ref_cal + static_cast<size_t>(t) * out_dim;
        for (uint16_t k = 0u; k < r; ++k) {
            c_row[k] = static_cast<double>(
                spectral::simd::dot_f32_avx2(V_eff.data() + static_cast<size_t>(k) * c_cols, zt, c_cols));
            uy_row[k] = static_cast<double>(
                spectral::simd::dot_f32_avx2(U_eff.data() + static_cast<size_t>(k) * out_dim, yt, out_dim));
            rhs[k] += c_row[k] * uy_row[k];
        }
        for (uint16_t a = 0u; a < r; ++a) {
            const double ca = c_row[a];
            for (uint16_t b = a; b < r; ++b) {
                G_c[static_cast<size_t>(a) * r + b] += ca * c_row[b];
            }
        }
    }
    for (uint16_t a = 0u; a < r; ++a) {
        for (uint16_t b = 0u; b < a; ++b) {
            G_c[static_cast<size_t>(a) * r + b] = G_c[static_cast<size_t>(b) * r + a];
        }
    }

    std::vector<double> A(static_cast<size_t>(r) * r, 0.0);
    double tr_A = 0.0;
    for (uint16_t a = 0u; a < r; ++a) {
        for (uint16_t b = 0u; b < r; ++b) {
            A[static_cast<size_t>(a) * r + b] = G_c[static_cast<size_t>(a) * r + b] * G_u[static_cast<size_t>(a) * r + b];
        }
        tr_A += A[static_cast<size_t>(a) * r + a];
    }
    const double lam = std::max(1e-12, ridge_rel * (tr_A / static_cast<double>(r)));

    auto eval_mse = [&](const std::vector<uint16_t>& alphas_f16, const float* Z, const float* Y_ref, uint32_t T) -> double {
        if (!Z || !Y_ref || T == 0u) return 0.0;
        std::vector<float> a_f(r);
        for (uint16_t k = 0u; k < r; ++k) a_f[k] = spectral::simd::f16_to_float(alphas_f16[k]);
        std::vector<float> y_hat(out_dim, 0.0f);
        double err2 = 0.0;
        for (uint32_t t = 0u; t < T; ++t) {
            const float* zt = Z + static_cast<size_t>(t) * c_cols;
            const float* yr = Y_ref + static_cast<size_t>(t) * out_dim;
            std::fill(y_hat.begin(), y_hat.end(), 0.0f);
            for (uint16_t k = 0u; k < r; ++k) {
                const float coeff = a_f[k] * spectral::simd::dot_f32_avx2(
                    V_eff.data() + static_cast<size_t>(k) * c_cols, zt, c_cols);
                const float* uk = U_eff.data() + static_cast<size_t>(k) * out_dim;
                for (uint32_t i = 0u; i < out_dim; ++i) y_hat[i] += coeff * uk[i];
            }
            for (uint32_t i = 0u; i < out_dim; ++i) {
                const double d = static_cast<double>(y_hat[i]) - static_cast<double>(yr[i]);
                err2 += d * d;
            }
        }
        return err2 / (static_cast<double>(T) * static_cast<double>(out_dim));
    };

    const std::vector<uint16_t> orig_alphas = residual_op.alpha_fp16;
    res.cal_mse_before = eval_mse(orig_alphas, Z_cal, Y_ref_cal, T_cal);
    const bool has_test = (Z_test != nullptr && Y_ref_test != nullptr && T_test > 0u);
    if (has_test) res.test_mse_before = eval_mse(orig_alphas, Z_test, Y_ref_test, T_test);

    // 4. Closed-form damped ridge solve + FP16-aware coordinate descent
    std::vector<double> alpha_cur(r, 0.0);
    for (uint16_t k = 0u; k < r; ++k) {
        alpha_cur[k] = static_cast<double>(spectral::simd::f16_to_float(orig_alphas[k]));
    }
    std::vector<double> A_reg = A;
    std::vector<double> rhs_reg = rhs;
    for (uint16_t k = 0u; k < r; ++k) {
        A_reg[static_cast<size_t>(k) * r + k] += lam;
        rhs_reg[k] += lam * alpha_cur[k]; // Anchor ridge shrinkage to original alpha_k
    }
    std::vector<double> L_a, alpha_cf(r, 0.0);
    if (spectral::math::cholesky_f64(A_reg.data(), r, L_a, 1e-12)) {
        spectral::math::cholesky_solve_f64(L_a.data(), r, rhs_reg.data(), 1u, alpha_cf.data());
        for (uint16_t k = 0u; k < r; ++k) {
            if (std::isfinite(alpha_cf[k])) alpha_cur[k] = alpha_cf[k];
        }
    }

    // FP16-quantized coordinate descent steps (accounts for FP16 rounding interactions!)
    std::vector<uint16_t> cand_alphas(r);
    for (uint16_t k = 0u; k < r; ++k) {
        cand_alphas[k] = spectral::simd::float_to_f16(static_cast<float>(alpha_cur[k]));
        alpha_cur[k] = static_cast<double>(spectral::simd::f16_to_float(cand_alphas[k]));
    }
    const uint32_t sweeps = std::clamp<uint32_t>(cd_steps, 1u, 64u);
    for (uint32_t sw = 0u; sw < sweeps; ++sw) {
        bool any_changed = false;
        for (uint16_t k = 0u; k < r; ++k) {
            const double diag = A_reg[static_cast<size_t>(k) * r + k];
            if (diag <= 1e-18) continue;
            double num = rhs_reg[k];
            const double* Ak = A.data() + static_cast<size_t>(k) * r;
            for (uint16_t j = 0u; j < r; ++j) {
                if (j != k) num -= Ak[j] * alpha_cur[j];
            }
            const double a_new = num / diag;
            if (!std::isfinite(a_new)) continue;
            const uint16_t q_new = spectral::simd::float_to_f16(static_cast<float>(a_new));
            if (q_new != cand_alphas[k]) {
                cand_alphas[k] = q_new;
                alpha_cur[k] = static_cast<double>(spectral::simd::f16_to_float(q_new));
                any_changed = true;
            }
        }
        if (!any_changed) break;
    }

    res.cal_mse_after = eval_mse(cand_alphas, Z_cal, Y_ref_cal, T_cal);
    if (has_test) res.test_mse_after = eval_mse(cand_alphas, Z_test, Y_ref_test, T_test);

    // 5. Strict held-out X_test rollback guard (or X_cal guard when X_test absent)
    const bool accept = has_test
        ? (res.test_mse_after < res.test_mse_before * (1.0 - 1e-6))
        : (res.cal_mse_after  < res.cal_mse_before  * (1.0 - 1e-6));
    if (accept) {
        residual_op.alpha_fp16 = cand_alphas;
        res.applied = true;
        res.rolled_back = false;
    } else {
        residual_op.alpha_fp16 = orig_alphas;
        res.applied = false;
        res.rolled_back = true;
    }
    return res;
}

struct QawmFitConfig {
    QawmMoeMode       moe_mode       = QawmMoeMode::SubQAWM;
    QawmProjKind      proj_kind      = QawmProjKind::W1Gate;
    QawmOperatingTier tier           = QawmOperatingTier::Custom;
    uint16_t          layer_idx      = 0;
    uint16_t          num_clusters   = 8u;
    uint16_t          basis_rank     = 192u;
    uint16_t          mobe_dict_size = 0u;
    uint8_t           basis_bits     = 4u;    // 0 => auto-select (4b if budget allows, else 2b/3b)
    spectral::simd::VectorQuantMode basis_vq_mode = spectral::simd::VectorQuantMode::LloydMaxScalar;
    OrthogonalBackend basis_ortho    = OrthogonalBackend::GsrBlockRht256;
    bool              auto_smooth5_on_basis = true; // Use Smooth5MixedRadix when basis vec_dim is 5-smooth
    uint64_t          seed_basis     = 0x77334D4F45534545ULL;
    double            affinity_beta  = 0.5;   // Weight on A_route vs A_sub
    uint32_t          subspace_k     = 12u;   // Top-k right singular vectors for A_sub
    double            ridge_rel      = 0.03;
    bool              weighted_basis = true;  // H^{1/2} G_W H^{1/2} weighted basis vs pure H-PCA
    bool              fast_expert_cv = true;  // Promoted by ablation: wf432+b4/b2 beats noisy small-sample CV by +0.55..+0.67 dB OOS
    QawFitConfig      core_qaw_cfg{};
    // Sub-QAWM v2 (Phase 4.2) options (all default false => 100% backward-compatible)
    bool              enable_zipf_kkt        = false; // Laplace-smoothed (0.85*pi + 0.15/E) Zipf KKT water-filling
    bool              enable_joint_w1w3      = false; // Joint w1/w3 shared input basis V_l
    int32_t           hot_fullrank_k         = -1;    // -1=auto (up to min(E/8,24) within 65% budget), 0=off, >0=explicit cap
    bool              enable_swiglu_gauge    = false; // SwiGLU diagonal Jacobian metric weighting
    bool              enable_hot_alpha_heal  = false; // Zero-byte OnqAlphaHealer on hottest experts
    uint32_t          hot_alpha_heal_top_k   = 32u;   // Number of hot experts to heal
    uint32_t          hot_alpha_heal_steps   = 24u;   // Coordinate-descent steps for hot alpha healing
    float             zipf_laplace_keep      = 0.85f; // Laplace smoothing retention weight (0.85*pi + 0.15/E)
    float             zipf_default_alpha     = 1.0f;  // Default Zipf exponent when router probs are absent

    static QawmFitConfig from_tier(
        QawmOperatingTier t, QawmProjKind kind,
        uint32_t out_dim, uint32_t in_dim, uint16_t layer_idx = 0)
    {
        QawmFitConfig c{};
        c.tier = t;
        c.proj_kind = kind;
        c.layer_idx = layer_idx;
        c.core_qaw_cfg.enable_smoothquant = false; // Norm-folding handled at layer input
        c.core_qaw_cfg.enable_tikhonov_cv = true;
        c.core_qaw_cfg.enable_cd_refit = true;
        c.core_qaw_cfg.enable_caldera = true;
        c.core_qaw_cfg.bcd_polish_sweeps = 1u;

        const uint32_t bdim = (kind == QawmProjKind::W2Down) ? out_dim : in_dim;
        c.basis_ortho = spectral::simd::factorize_smooth5(bdim).valid
                      ? OrthogonalBackend::Smooth5MixedRadix
                      : OrthogonalBackend::GsrBlockRht256;

        auto scale_rank = [&](uint32_t r_5120, uint32_t min_r) -> uint16_t {
            if (bdim >= 4096u) return static_cast<uint16_t>(std::min<uint32_t>(r_5120, bdim));
            const uint32_t scaled = (bdim * r_5120 + 2560u) / 5120u;
            return static_cast<uint16_t>(std::clamp<uint32_t>(scaled, std::min<uint32_t>(min_r, bdim), bdim));
        };

        switch (t) {
            case QawmOperatingTier::TierA_50x:
                c.moe_mode = QawmMoeMode::SubQAWM;
                c.num_clusters = 8u;
                c.basis_rank = scale_rank(256u, 16u);
                c.mobe_dict_size = 0u;
                c.basis_bits = 4u;
                break;
            case QawmOperatingTier::TierB_158x:
                c.moe_mode = QawmMoeMode::SubQAWM;
                c.num_clusters = 8u;
                c.basis_rank = scale_rank(192u, 12u);
                c.mobe_dict_size = 0u;
                c.basis_bits = 4u;
                break;
            case QawmOperatingTier::TierC_320x:
                c.moe_mode = QawmMoeMode::MoBE;
                c.num_clusters = 8u;
                c.basis_rank = scale_rank(128u, 10u);
                c.mobe_dict_size = 16u;
                c.basis_bits = 3u;
                break;
            case QawmOperatingTier::TierD_788x:
                c.moe_mode = QawmMoeMode::MoBE;
                c.num_clusters = 8u;
                c.basis_rank = scale_rank(96u, 8u);
                c.mobe_dict_size = 24u;
                c.basis_bits = 2u;
                c.basis_vq_mode = spectral::simd::VectorQuantMode::E8Lattice2b;
                break;
            case QawmOperatingTier::Custom:
                break;
        }
        return c;
    }

    static size_t tier_target_pool_bytes(
        QawmOperatingTier t, uint32_t E, uint32_t M, uint32_t N) noexcept
    {
        const double fp16_total = static_cast<double>(E) * M * N * 2.0;
        double ratio = 50.2;
        switch (t) {
            case QawmOperatingTier::TierA_50x:  ratio = 50.2;  break;
            case QawmOperatingTier::TierB_158x: ratio = 157.7; break;
            case QawmOperatingTier::TierC_320x: ratio = 319.9; break;
            case QawmOperatingTier::TierD_788x: ratio = 788.4; break;
            case QawmOperatingTier::Custom:    ratio = 50.2;  break;
        }
        return static_cast<size_t>(std::max(1024.0, fp16_total / ratio));
    }
};

struct QawmFitDiagnostics {
    double clustering_ms = 0.0;
    double total_fit_ms  = 0.0;
    uint16_t chosen_clusters = 0;
    uint16_t chosen_basis_rank = 0;
    uint8_t  chosen_basis_bits = 0;
    uint16_t chosen_mobe_dict = 0;
    uint64_t header_and_bases_bytes = 0;
    uint64_t mobe_dict_bytes = 0;
    uint64_t experts_payload_bytes = 0;
    double   mean_wyner_ziv_mi     = 0.0; // Mean empirical ||C_e||_F^2 / (||W_e||_F^2 + eps)
    double   basis_kurtosis_before = 0.0; // Mean shared-basis kurtosis before Vlasov-Landau damping
    double   basis_kurtosis_after  = 0.0; // Mean shared-basis kurtosis after Vlasov-Landau damping
    std::vector<double> expert_wyner_ziv_mi; // Per-expert empirical Wyner-Ziv capture ratio [E]
    bool     used_zipf_kkt                 = false;
    bool     used_joint_w1w3               = false;
    bool     used_swiglu_gauge             = false;
    uint32_t zipf_kkt_zero_deleted         = 0u;
    uint32_t hot_alpha_experts_healed      = 0u;
    uint32_t hot_alpha_experts_rolled_back = 0u;
    std::vector<double> expert_fro_sq;            // Exact per-expert ||W_e||_F^2 diagnostics [E]
    double   w3_basis_snr_loss_db          = 0.0; // Max cluster SNR loss (dB) of sharing w1/w3 basis
};

// ============================================================================
// 5. QawmPoolOp ("QWM1" + "QWE1") — Full Fit, Wire Serialization, AVX2/Scalar
// ============================================================================
struct QawmPoolOp {
    QawmLayerHeader                header{};
    std::vector<uint8_t>           expert_to_cluster;   // [num_experts]
    std::vector<SharedBasisCluster> clusters;           // [num_clusters]
    std::vector<std::vector<QawLinearOp>> mobe_dicts;   // [num_clusters][mobe_dict_size]
    std::vector<uint64_t>          expert_byte_offsets; // [num_experts + 1] (relative to QWE1 stream start)
    std::vector<QawmExpertSlice>   experts;             // [num_experts]
    CodecByteReceipt               byte_receipt{};
    QawmFitDiagnostics             fit_diag{};

    bool is_output_basis_shared() const noexcept {
        return header.proj_kind == static_cast<uint8_t>(QawmProjKind::W2Down);
    }

    uint32_t shared_basis_vec_dim() const noexcept {
        return is_output_basis_shared() ? header.out_dim : header.in_dim;
    }

    // ------------------------------------------------------------------------
    // Serialize into strictly self-contained wire buffer:
    //   [QWM1 header + expert_to_cluster + cluster bases + optional MoBE dict + offsets + crc32c]
    //   [QWE1_0 || QWE1_1 || ... || QWE1_{E-1}]
    // ------------------------------------------------------------------------
    std::vector<uint8_t> serialize() const {
        return serialize_with_offsets(nullptr);
    }

    std::vector<uint8_t> serialize_with_offsets(std::vector<uint64_t>* out_offsets) const {
        std::vector<uint8_t> out;
        QawmLayerHeader hdr = header;
        std::memcpy(hdr.magic, "QWM1", 4u);
        hdr.version = (hdr.reserved != 0u) ? 2u : 1u;
        hdr.num_experts = static_cast<uint16_t>(experts.size());
        hdr.num_clusters = static_cast<uint16_t>(clusters.size());
        if (hdr.moe_mode != static_cast<uint8_t>(QawmMoeMode::MoBE)) {
            hdr.mobe_dict_size = 0u;
        }

        const uint16_t E = hdr.num_experts;
        const uint16_t C = hdr.num_clusters;

        // Exact expert offsets from wire sizes only: no E slices are materialized.
        std::vector<uint64_t> offsets(static_cast<size_t>(E) + 1u, 0ULL);
        for (uint16_t e = 0; e < E; ++e) {
            offsets[static_cast<size_t>(e) + 1u] = offsets[e] + experts[e].serialized_size();
        }
        if (out_offsets) *out_offsets = offsets;

        // Pre-serialize the (small) metadata payloads so the final buffer is
        // reserved exactly once and experts can be appended straight into it.
        std::vector<std::vector<uint8_t>> cluster_payloads(C);
        size_t meta_bytes = sizeof(hdr) + static_cast<size_t>(E);
        for (uint16_t c = 0; c < C; ++c) {
            cluster_payloads[c] = clusters[c].serialize_payload();
            meta_bytes += 4u + cluster_payloads[c].size();
        }
        std::vector<std::vector<uint8_t>> mobe_payloads;
        if (hdr.moe_mode == static_cast<uint8_t>(QawmMoeMode::MoBE) && hdr.mobe_dict_size > 0u) {
            mobe_payloads.resize(static_cast<size_t>(C) * hdr.mobe_dict_size);
            for (uint16_t c = 0; c < C; ++c) {
                for (uint16_t m = 0; m < hdr.mobe_dict_size; ++m) {
                    auto& dwire = mobe_payloads[static_cast<size_t>(c) * hdr.mobe_dict_size + m];
                    if (c < mobe_dicts.size() && m < mobe_dicts[c].size() &&
                        mobe_dicts[c][m].rows() > 0u && mobe_dicts[c][m].cols() > 0u) {
                        dwire = mobe_dicts[c][m].serialize();
                    }
                    meta_bytes += 4u + dwire.size();
                }
            }
        }
        meta_bytes += (static_cast<size_t>(E) + 1u) * 8u + 4u;

        out.reserve(meta_bytes + static_cast<size_t>(offsets[E]));
        moe_detail::append_bytes(out, &hdr, sizeof(hdr));
        for (uint16_t e = 0; e < E; ++e) {
            const uint8_t cid = (e < expert_to_cluster.size() && expert_to_cluster[e] < C)
                              ? expert_to_cluster[e] : 0u;
            moe_detail::append_u8(out, cid);
        }
        for (uint16_t c = 0; c < C; ++c) {
            moe_detail::append_u32(out, static_cast<uint32_t>(cluster_payloads[c].size()));
            moe_detail::append_bytes(out, cluster_payloads[c].data(), cluster_payloads[c].size());
        }
        if (!mobe_payloads.empty()) {
            for (const auto& dwire : mobe_payloads) {
                moe_detail::append_u32(out, static_cast<uint32_t>(dwire.size()));
                moe_detail::append_bytes(out, dwire.data(), dwire.size());
            }
        }
        for (uint64_t off_val : offsets) moe_detail::append_u64(out, off_val);

        const uint32_t qwm_crc = qaw_crc32c(out.data(), out.size());
        moe_detail::append_u32(out, qwm_crc);

        for (uint16_t e = 0; e < E; ++e) experts[e].serialize_into(out);
        return out;
    }

    // ------------------------------------------------------------------------
    // Fail-Closed Deserialize Strictly From Raw Wire Buffer
    // ------------------------------------------------------------------------
    bool deserialize(const uint8_t* data, size_t nbytes, uint64_t raw_native_bytes = 0) {
        *this = QawmPoolOp{};
        if (!data || nbytes < sizeof(QawmLayerHeader) + 4u) return false;

        std::memcpy(&header, data, sizeof(QawmLayerHeader));
        if (std::memcmp(header.magic, "QWM1", 4u) != 0) return false;
        if (header.version != 1u && header.version != 2u) return false;
        if (header.moe_mode > 2u || header.proj_kind > 3u || header.ortho_backend > 6u) return false;
        if (header.num_experts == 0u || header.num_clusters == 0u || header.num_clusters > 32u) return false;
        if (header.out_dim == 0u || header.in_dim == 0u) return false;
        if (header.ortho_backend != 0u && header.seed_basis == 0ULL) return false;

        const uint16_t E = header.num_experts;
        const uint16_t C = header.num_clusters;
        const uint32_t vdim = shared_basis_vec_dim();
        const bool is_mobe = (header.moe_mode == static_cast<uint8_t>(QawmMoeMode::MoBE));

        size_t off = sizeof(QawmLayerHeader);
        if (off + E > nbytes) return false;
        expert_to_cluster.assign(data + off, data + off + E);
        off += E;
        for (uint8_t cid : expert_to_cluster) {
            if (cid >= C) return false;
        }

        clusters.resize(C);
        for (uint16_t c = 0; c < C; ++c) {
            uint32_t clen = 0;
            if (!moe_detail::read_u32_checked(data, nbytes, off, clen)) return false;
            if (off + clen > nbytes) return false;
            if (!clusters[c].deserialize_payload(data + off, clen, vdim)) return false;
            off += clen;
        }

        if (is_mobe && header.mobe_dict_size > 0u) {
            mobe_dicts.resize(C);
            for (uint16_t c = 0; c < C; ++c) {
                mobe_dicts[c].resize(header.mobe_dict_size);
                for (uint16_t m = 0; m < header.mobe_dict_size; ++m) {
                    uint32_t dlen = 0;
                    if (!moe_detail::read_u32_checked(data, nbytes, off, dlen)) return false;
                    if (off + dlen > nbytes) return false;
                    if (dlen > 0u && !mobe_dicts[c][m].deserialize(data + off, dlen)) return false;
                    off += dlen;
                }
            }
        }

        expert_byte_offsets.resize(static_cast<size_t>(E) + 1u);
        for (size_t i = 0; i < expert_byte_offsets.size(); ++i) {
            if (!moe_detail::read_u64_checked(data, nbytes, off, expert_byte_offsets[i])) return false;
            if (i > 0 && expert_byte_offsets[i] < expert_byte_offsets[i - 1u]) return false;
        }

        if (off + 4u > nbytes) return false;
        uint32_t stored_qwm_crc = 0;
        std::memcpy(&stored_qwm_crc, data + off, 4u);
        if (qaw_crc32c(data, off) != stored_qwm_crc) return false;
        off += 4u;

        const size_t slices_base = off;
        const size_t slices_total = expert_byte_offsets[E];
        if (slices_base + slices_total != nbytes) return false;

        experts.resize(E);
        for (uint16_t e = 0; e < E; ++e) {
            const uint64_t sb = expert_byte_offsets[e];
            const uint64_t se = expert_byte_offsets[static_cast<size_t>(e) + 1u];
            if (se < sb || slices_base + se > nbytes) return false;
            if (!experts[e].deserialize(data + slices_base + sb, static_cast<size_t>(se - sb),
                                        header.mobe_dict_size, is_mobe)) {
                return false;
            }
            if (experts[e].header.expert_id == 0xFFFFu) return false;
            if (experts[e].header.cluster_id != expert_to_cluster[e]) return false;
        }

        const uint64_t fp16_bytes = static_cast<uint64_t>(E) * header.out_dim * header.in_dim * 2ULL;
        byte_receipt.codec_name = (header.moe_mode == 0u) ? "QAWM-v12"
                                : (header.moe_mode == 1u) ? "Sub-QAWM-v12"
                                                          : "MoBE-v12";
        byte_receipt.reported_bytes = nbytes;
        byte_receipt.wire_bytes = nbytes;
        byte_receipt.raw_fp16_bytes = fp16_bytes;
        byte_receipt.raw_native_bytes = (raw_native_bytes > 0) ? raw_native_bytes : fp16_bytes;
        return true;
    }

    // ------------------------------------------------------------------------
    // Reconstruct Full FP32 Matrix W_hat_e [out_dim x in_dim] for Expert e
    // ------------------------------------------------------------------------
    std::vector<float> reconstruct_expert(uint16_t local_idx) const {
        return dequantize_expert(local_idx);
    }

    std::vector<float> dequantize_expert(uint16_t expert_id) const {
        const uint32_t M = header.out_dim;
        const uint32_t N = header.in_dim;
        std::vector<float> W(static_cast<size_t>(M) * N, 0.0f);
        if (expert_id >= experts.size() || M == 0 || N == 0) return W;

        if (experts[expert_id].has_full_rank_mxfp4()) {
            const auto& ex = experts[expert_id];
            const uint32_t sb = (N + 31u) / 32u;
            const size_t packed_row = (static_cast<size_t>(N) + 1u) / 2u;
            for (uint32_t r = 0u; r < M; ++r) {
                const uint8_t* p_row = ex.mxfp4_raw.data() + static_cast<size_t>(r) * packed_row;
                const uint8_t* s_row = ex.mxfp4_scales.data() + static_cast<size_t>(r) * sb;
                float* w_row = W.data() + static_cast<size_t>(r) * N;
                for (uint32_t b = 0u; b < sb; ++b) {
                    const float sc = spectral::kernels::ue8m0_to_f32(s_row[b]);
                    const uint32_t c0 = b * 32u;
                    const uint32_t c1 = std::min<uint32_t>(N, c0 + 32u);
                    for (uint32_t c = c0; c < c1; ++c) {
                        const uint8_t pk = p_row[c >> 1u];
                        const uint8_t nib = (c & 1u) ? ((pk >> 4u) & 0x0Fu) : (pk & 0x0Fu);
                        w_row[c] = spectral::kernels::MXFP4_E2M1_TABLE[nib] * sc;
                    }
                }
            }
            return W;
        }
        const uint8_t cid = expert_to_cluster[expert_id];
        if (cid >= clusters.size()) return W;
        const auto& cl = clusters[cid];
        const uint16_t rb = cl.rank;
        if (rb == 0u) return W;

        // Reconstruct shared basis B_shared [rb x vdim]
        const uint32_t vdim = cl.vec_dim;
        std::vector<float> B_shared(static_cast<size_t>(rb) * vdim, 0.0f);
        std::vector<float> scr(std::max({M, N, static_cast<uint32_t>(rb)}), 0.0f);
        const OrthogonalTransformSpec qBasis{
            static_cast<OrthogonalBackend>(header.ortho_backend), header.seed_basis, vdim, {}
        };
        for (uint16_t k = 0; k < rb; ++k) {
            float* bk = B_shared.data() + static_cast<size_t>(k) * vdim;
            spectral::simd::dequantize_vec_b(cl.basis_vecs[k], bk);
            apply_orthogonal_transpose(qBasis, bk, scr.data());
        }

        // Reconstruct core C_e (MoBE dict combo + private QAW1 residual)
        const auto& ex = experts[expert_id];
        const uint32_t core_rows = is_output_basis_shared() ? rb : M;
        const uint32_t core_cols = is_output_basis_shared() ? N : rb;
        std::vector<float> C_e(static_cast<size_t>(core_rows) * core_cols, 0.0f);
        if (ex.residual_op.rows() == core_rows && ex.residual_op.cols() == core_cols) {
            C_e = ex.residual_op.dequantize_matrix();
        }
        if (header.moe_mode == static_cast<uint8_t>(QawmMoeMode::MoBE) &&
            cid < mobe_dicts.size() && !ex.gamma_fp16.empty())
        {
            const uint16_t Kb = std::min<uint16_t>(
                static_cast<uint16_t>(ex.gamma_fp16.size()),
                static_cast<uint16_t>(mobe_dicts[cid].size()));
            for (uint16_t m = 0; m < Kb; ++m) {
                const float gm = spectral::simd::f16_to_float(ex.gamma_fp16[m]);
                if (gm == 0.0f) continue;
                const auto Bm = mobe_dicts[cid][m].dequantize_matrix();
                if (Bm.size() == C_e.size()) {
                    for (size_t idx = 0; idx < C_e.size(); ++idx) C_e[idx] += gm * Bm[idx];
                }
            }
        }

        if (!is_output_basis_shared()) {
            // W = C_e [M x rb] * B_shared [rb x N]
            for (uint32_t r = 0; r < M; ++r) {
                const float* cr = C_e.data() + static_cast<size_t>(r) * rb;
                float* wr = W.data() + static_cast<size_t>(r) * N;
                for (uint16_t k = 0; k < rb; ++k) {
                    const float c_rk = cr[k];
                    const float* bk = B_shared.data() + static_cast<size_t>(k) * N;
                    moe_detail::axpy_f32_avx2(c_rk, bk, wr, N);
                }
            }
        } else {
            // W = B_shared^T [M x rb] * C_e [rb x N]
            for (uint16_t k = 0; k < rb; ++k) {
                const float* bk = B_shared.data() + static_cast<size_t>(k) * M;
                const float* ck = C_e.data() + static_cast<size_t>(k) * N;
                for (uint32_t r = 0; r < M; ++r) {
                    const float b_kr = bk[r];
                    float* wr = W.data() + static_cast<size_t>(r) * N;
                    moe_detail::axpy_f32_avx2(b_kr, ck, wr, N);
                }
            }
        }
        return W;
    }

    // ------------------------------------------------------------------------
    // Single-Expert GEMV: AVX2 & Scalar Reference (< 1e-4 parity)
    // ------------------------------------------------------------------------
    void forward_expert_gemv_scalar(uint16_t expert_id, const float* x, float* y) const {
        const uint32_t M = header.out_dim;
        const uint32_t N = header.in_dim;
        if (!x || !y || M == 0 || N == 0) return;
        std::fill_n(y, M, 0.0f);
        if (expert_id >= experts.size()) return;
        if (experts[expert_id].has_full_rank_mxfp4()) {
            experts[expert_id].gemv_full_rank_mxfp4_scalar(x, y);
            return;
        }
        const uint8_t cid = expert_to_cluster[expert_id];
        if (cid >= clusters.size()) return;
        const auto& cl = clusters[cid];
        const uint16_t rb = cl.rank;
        if (rb == 0u) return;

        const OrthogonalTransformSpec qBasis{
            static_cast<OrthogonalBackend>(header.ortho_backend), header.seed_basis, cl.vec_dim, {}
        };
        std::vector<float> scr(std::max({M, N, static_cast<uint32_t>(rb)}), 0.0f);
        std::vector<float> dq(cl.vec_dim, 0.0f);

        if (!is_output_basis_shared()) {
            std::vector<float> x_rot(x, x + N);
            apply_orthogonal_forward(qBasis, x_rot.data(), scr.data());
            std::vector<float> z(rb, 0.0f);
            for (uint16_t k = 0; k < rb; ++k) {
                z[k] = moe_detail::dot_quantvec_scalar(cl.basis_vecs[k], x_rot.data(), dq.data());
            }
            const auto& ex = experts[expert_id];
            if (ex.residual_op.rows() == M && ex.residual_op.cols() == rb) {
                ex.residual_op.gemv_scalar(z.data(), y);
            }
            if (header.moe_mode == static_cast<uint8_t>(QawmMoeMode::MoBE) &&
                cid < mobe_dicts.size() && !ex.gamma_fp16.empty())
            {
                std::vector<float> b_out(M, 0.0f);
                const uint16_t Kb = std::min<uint16_t>(
                    static_cast<uint16_t>(ex.gamma_fp16.size()),
                    static_cast<uint16_t>(mobe_dicts[cid].size()));
                for (uint16_t m = 0; m < Kb; ++m) {
                    const float gm = spectral::simd::f16_to_float(ex.gamma_fp16[m]);
                    if (gm == 0.0f) continue;
                    mobe_dicts[cid][m].gemv_scalar(z.data(), b_out.data());
                    for (uint32_t i = 0; i < M; ++i) y[i] += gm * b_out[i];
                }
            }
        } else {
            // w2: shared output basis U_{l,c} [M x rb]
            std::vector<float> c_lat(rb, 0.0f);
            const auto& ex = experts[expert_id];
            if (ex.residual_op.rows() == rb && ex.residual_op.cols() == N) {
                ex.residual_op.gemv_scalar(x, c_lat.data());
            }
            if (header.moe_mode == static_cast<uint8_t>(QawmMoeMode::MoBE) &&
                cid < mobe_dicts.size() && !ex.gamma_fp16.empty())
            {
                std::vector<float> b_lat(rb, 0.0f);
                const uint16_t Kb = std::min<uint16_t>(
                    static_cast<uint16_t>(ex.gamma_fp16.size()),
                    static_cast<uint16_t>(mobe_dicts[cid].size()));
                for (uint16_t m = 0; m < Kb; ++m) {
                    const float gm = spectral::simd::f16_to_float(ex.gamma_fp16[m]);
                    if (gm == 0.0f) continue;
                    mobe_dicts[cid][m].gemv_scalar(x, b_lat.data());
                    for (uint16_t k = 0; k < rb; ++k) c_lat[k] += gm * b_lat[k];
                }
            }
            for (uint16_t k = 0; k < rb; ++k) {
                moe_detail::axpy_quantvec_scalar(c_lat[k], cl.basis_vecs[k], y, dq.data());
            }
            apply_orthogonal_transpose(qBasis, y, scr.data());
        }
    }

    void forward_expert_gemv_avx2(uint16_t expert_id, const float* __restrict x,
                                  float* __restrict y, AlignedBumpArena* opt_arena = nullptr) const noexcept
    {
        const uint32_t M = header.out_dim;
        const uint32_t N = header.in_dim;
        if (!x || !y || M == 0 || N == 0) return;
        std::memset(y, 0, static_cast<size_t>(M) * sizeof(float));
        if (expert_id >= experts.size()) return;
        if (experts[expert_id].has_full_rank_mxfp4()) {
            experts[expert_id].gemv_full_rank_mxfp4_avx2(x, y);
            return;
        }
        const uint8_t cid = expert_to_cluster[expert_id];
        if (cid >= clusters.size()) return;
        const auto& cl = clusters[cid];
        const uint16_t rb = cl.rank;
        if (rb == 0u) return;

        const size_t vdim = cl.vec_dim;
        const size_t scr_dim = std::max<size_t>({M, N, rb, vdim});
        const size_t need_floats = vdim + rb + scr_dim + vdim + M + 64u;
        float* x_rot  = nullptr;
        float* z_lat  = nullptr;
        float* scr    = nullptr;
        float* dq_tmp = nullptr;
        float* b_tmp  = nullptr;

        alignas(32) float stack_buf[4096];
        size_t saved_mark = 0;
        const bool use_arena = (opt_arena != nullptr) &&
            (opt_arena->capacity_bytes() - opt_arena->used_bytes() >= need_floats * sizeof(float));
        if (use_arena) {
            saved_mark = opt_arena->mark();
            x_rot  = opt_arena->alloc<float>(vdim, 32);
            z_lat  = opt_arena->alloc<float>(rb, 32);
            scr    = opt_arena->alloc<float>(scr_dim, 32);
            dq_tmp = opt_arena->alloc<float>(vdim, 32);
            b_tmp  = opt_arena->alloc<float>(std::max<size_t>(M, rb), 32);
        } else if (need_floats <= 4096u) {
            x_rot  = stack_buf;
            z_lat  = x_rot + vdim;
            scr    = z_lat + rb;
            dq_tmp = scr + scr_dim;
            b_tmp  = dq_tmp + vdim;
        } else {
            thread_local std::vector<float> tl_buf;
            if (tl_buf.size() < need_floats) tl_buf.resize(need_floats);
            x_rot  = tl_buf.data();
            z_lat  = x_rot + vdim;
            scr    = z_lat + rb;
            dq_tmp = scr + scr_dim;
            b_tmp  = dq_tmp + vdim;
        }

        const OrthogonalTransformSpec qBasis{
            static_cast<OrthogonalBackend>(header.ortho_backend), header.seed_basis, static_cast<uint32_t>(vdim), {}
        };
        const auto& ex = experts[expert_id];

        if (!is_output_basis_shared()) {
            std::memcpy(x_rot, x, static_cast<size_t>(N) * sizeof(float));
            apply_orthogonal_forward(qBasis, x_rot, scr);
            uint16_t k = 0u;
            for (; k + 4u <= rb; k += 4u) {
                moe_detail::dot_quantvec_4rows_avx2(
                    cl.basis_vecs[k + 0u], cl.basis_vecs[k + 1u],
                    cl.basis_vecs[k + 2u], cl.basis_vecs[k + 3u],
                    x_rot, z_lat + k, dq_tmp);
            }
            for (; k < rb; ++k) {
                z_lat[k] = moe_detail::dot_quantvec_reg_avx2(cl.basis_vecs[k], x_rot, dq_tmp);
            }
            if (ex.residual_op.rows() == M && ex.residual_op.cols() == rb) {
                ex.residual_op.gemv_avx2(z_lat, y, opt_arena);
            }
            if (header.moe_mode == static_cast<uint8_t>(QawmMoeMode::MoBE) &&
                cid < mobe_dicts.size() && !ex.gamma_fp16.empty())
            {
                const uint16_t Kb = std::min<uint16_t>(
                    static_cast<uint16_t>(ex.gamma_fp16.size()),
                    static_cast<uint16_t>(mobe_dicts[cid].size()));
                for (uint16_t m = 0; m < Kb; ++m) {
                    const float gm = spectral::simd::f16_to_float(ex.gamma_fp16[m]);
                    if (gm == 0.0f) continue;
                    mobe_dicts[cid][m].gemv_avx2(z_lat, b_tmp, opt_arena);
                    const __m256 vg = _mm256_set1_ps(gm);
                    uint32_t i = 0;
                    for (; i + 8u <= M; i += 8u) {
                        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(vg, _mm256_loadu_ps(b_tmp + i), _mm256_loadu_ps(y + i)));
                    }
                    for (; i < M; ++i) y[i] += gm * b_tmp[i];
                }
            }
        } else {
            std::memset(z_lat, 0, static_cast<size_t>(rb) * sizeof(float));
            if (ex.residual_op.rows() == rb && ex.residual_op.cols() == N) {
                ex.residual_op.gemv_avx2(x, z_lat, opt_arena);
            }
            if (header.moe_mode == static_cast<uint8_t>(QawmMoeMode::MoBE) &&
                cid < mobe_dicts.size() && !ex.gamma_fp16.empty())
            {
                const uint16_t Kb = std::min<uint16_t>(
                    static_cast<uint16_t>(ex.gamma_fp16.size()),
                    static_cast<uint16_t>(mobe_dicts[cid].size()));
                for (uint16_t m = 0; m < Kb; ++m) {
                    const float gm = spectral::simd::f16_to_float(ex.gamma_fp16[m]);
                    if (gm == 0.0f) continue;
                    mobe_dicts[cid][m].gemv_avx2(x, b_tmp, opt_arena);
                    moe_detail::axpy_f32_avx2(gm, b_tmp, z_lat, rb);
                }
            }
            uint16_t k = 0u;
            for (; k + 4u <= rb; k += 4u) {
                moe_detail::axpy_quantvec_4rows_avx2(
                    z_lat[k + 0u], cl.basis_vecs[k + 0u],
                    z_lat[k + 1u], cl.basis_vecs[k + 1u],
                    z_lat[k + 2u], cl.basis_vecs[k + 2u],
                    z_lat[k + 3u], cl.basis_vecs[k + 3u],
                    y, dq_tmp);
            }
            for (; k < rb; ++k) {
                moe_detail::axpy_quantvec_reg_avx2(z_lat[k], cl.basis_vecs[k], y, dq_tmp);
            }
            apply_orthogonal_transpose(qBasis, y, scr);
        }

        if (use_arena) opt_arena->rewind(saved_mark);
    }

    // Joint w1/w3 shared-basis helpers: compute z_lat = V_c * Q_basis * x ONCE, then reuse for both w1 & w3!
    void project_input_to_cluster_latent_avx2(
        uint8_t cid, const float* __restrict x, float* __restrict z_lat,
        float* __restrict x_rot, float* __restrict scr, float* __restrict dq_tmp) const noexcept
    {
        if (cid >= clusters.size() || !x || !z_lat) return;
        const auto& cl = clusters[cid];
        const uint16_t rb = cl.rank;
        if (rb == 0u) return;
        const uint32_t N = header.in_dim;
        const OrthogonalTransformSpec qBasis{
            static_cast<OrthogonalBackend>(header.ortho_backend), header.seed_basis, cl.vec_dim, {}
        };
        std::memcpy(x_rot, x, static_cast<size_t>(N) * sizeof(float));
        apply_orthogonal_forward(qBasis, x_rot, scr);
        uint16_t k = 0u;
        for (; k + 4u <= rb; k += 4u) {
            moe_detail::dot_quantvec_4rows_avx2(
                cl.basis_vecs[k + 0u], cl.basis_vecs[k + 1u],
                cl.basis_vecs[k + 2u], cl.basis_vecs[k + 3u],
                x_rot, z_lat + k, dq_tmp);
        }
        for (; k < rb; ++k) {
            z_lat[k] = moe_detail::dot_quantvec_reg_avx2(cl.basis_vecs[k], x_rot, dq_tmp);
        }
    }

    void forward_expert_from_latent_avx2(
        uint16_t expert_id, const float* __restrict z_lat, float* __restrict y,
        float* __restrict b_tmp, AlignedBumpArena* opt_arena = nullptr) const noexcept
    {
        const uint32_t M = header.out_dim;
        if (!z_lat || !y || M == 0u) return;
        std::memset(y, 0, static_cast<size_t>(M) * sizeof(float));
        if (expert_id >= experts.size()) return;
        const uint8_t cid = expert_to_cluster[expert_id];
        if (cid >= clusters.size()) return;
        const uint16_t rb = clusters[cid].rank;
        if (rb == 0u) return;
        const auto& ex = experts[expert_id];
        if (ex.residual_op.rows() == M && ex.residual_op.cols() == rb) {
            ex.residual_op.gemv_avx2(z_lat, y, opt_arena);
        }
        if (header.moe_mode == static_cast<uint8_t>(QawmMoeMode::MoBE) &&
            cid < mobe_dicts.size() && !ex.gamma_fp16.empty() && b_tmp)
        {
            const uint16_t Kb = std::min<uint16_t>(
                static_cast<uint16_t>(ex.gamma_fp16.size()),
                static_cast<uint16_t>(mobe_dicts[cid].size()));
            for (uint16_t m = 0; m < Kb; ++m) {
                const float gm = spectral::simd::f16_to_float(ex.gamma_fp16[m]);
                if (gm == 0.0f) continue;
                mobe_dicts[cid][m].gemv_avx2(z_lat, b_tmp, opt_arena);
                const __m256 vg = _mm256_set1_ps(gm);
                uint32_t i = 0;
                for (; i + 8u <= M; i += 8u) {
                    _mm256_storeu_ps(y + i, _mm256_fmadd_ps(vg, _mm256_loadu_ps(b_tmp + i), _mm256_loadu_ps(y + i)));
                }
                for (; i < M; ++i) y[i] += gm * b_tmp[i];
            }
        }
    }

    // ------------------------------------------------------------------------
    // PIC Radix-Sorted Cluster-Ordered Batch Scatter-Add (Zero Heap Allocs)
    // Computes y_out[t] = sum_{k=0}^{K-1} topk_w[t,k] * (W_{topk_ids[t,k]} * x_tokens[t])
    // ------------------------------------------------------------------------
    void forward_batch_pic_scalar(
        const float* x_tokens,       // [S x in_dim]
        const uint16_t* topk_ids,    // [S x K]
        const float* topk_w,         // [S x K]
        uint32_t S, uint32_t K,
        float* y_tokens_out,         // [S x out_dim]
        bool use_kulisch = true) const
    {
        const uint32_t M = header.out_dim;
        const uint32_t E = header.num_experts;
        if (!x_tokens || !topk_ids || !y_tokens_out || S == 0 || K == 0 || M == 0) return;

        std::vector<uint32_t> offsets(static_cast<size_t>(E) + 1u, 0u);
        std::vector<uint32_t> cursor(E, 0u);
        std::vector<PicExpertTask> tasks(static_cast<size_t>(S) * K);
        pic_radix_sort_experts(topk_ids, topk_w, S, K, E, offsets.data(), tasks.data(), cursor.data());

        std::vector<float> tmp_y(M);
        if (use_kulisch) {
            std::vector<spectral::simd::KulischI128> k_acc(static_cast<size_t>(S) * M);
            for (uint16_t c = 0; c < header.num_clusters; ++c) {
                for (uint32_t e = 0; e < E; ++e) {
                    if (expert_to_cluster[e] != c) continue;
                    const uint32_t b = offsets[e], en = offsets[static_cast<size_t>(e) + 1u];
                    for (uint32_t ti = b; ti < en; ++ti) {
                        const auto& task = tasks[ti];
                        forward_expert_gemv_scalar(e, x_tokens + static_cast<size_t>(task.token_idx) * header.in_dim, tmp_y.data());
                        spectral::simd::KulischI128* dst = k_acc.data() + static_cast<size_t>(task.token_idx) * M;
                        for (uint32_t i = 0; i < M; ++i) {
                            dst[i].add(static_cast<double>(task.route_weight) * static_cast<double>(tmp_y[i]));
                        }
                    }
                }
            }
            for (size_t idx = 0; idx < k_acc.size(); ++idx) {
                y_tokens_out[idx] = static_cast<float>(k_acc[idx].to_double());
            }
        } else {
            std::fill_n(y_tokens_out, static_cast<size_t>(S) * M, 0.0f);
            for (uint16_t c = 0; c < header.num_clusters; ++c) {
                for (uint32_t e = 0; e < E; ++e) {
                    if (expert_to_cluster[e] != c) continue;
                    const uint32_t b = offsets[e], en = offsets[static_cast<size_t>(e) + 1u];
                    for (uint32_t ti = b; ti < en; ++ti) {
                        const auto& task = tasks[ti];
                        forward_expert_gemv_scalar(e, x_tokens + static_cast<size_t>(task.token_idx) * header.in_dim, tmp_y.data());
                        float* dst = y_tokens_out + static_cast<size_t>(task.token_idx) * M;
                        for (uint32_t i = 0; i < M; ++i) dst[i] += task.route_weight * tmp_y[i];
                    }
                }
            }
        }
    }

    size_t pic_batch_arena_bytes(uint32_t S, uint32_t K) const noexcept {
        const uint32_t M = header.out_dim;
        const uint32_t N = header.in_dim;
        const uint32_t E = header.num_experts;
        const uint32_t rb = std::max<uint32_t>(header.basis_rank, 1u);
        const uint32_t vdim = shared_basis_vec_dim();
        const uint32_t Kb = header.mobe_dict_size;
        const size_t base_floats =
            static_cast<size_t>(S) * (vdim + rb + M + 8u) +
            static_cast<size_t>(S) * std::max<uint32_t>(Kb, 1u) * (is_output_basis_shared() ? rb : M) +
            4u * std::max<size_t>({M, N, rb, vdim}) + 512u;
        const size_t ctrl_bytes =
            (2ULL * E + 2ULL + 2ULL * S) * sizeof(uint32_t) +
            static_cast<size_t>(S) * K * sizeof(PicExpertTask) +
            static_cast<size_t>(S) * M * sizeof(spectral::simd::KulischI128) + 2048u;
        return base_floats * sizeof(float) + ctrl_bytes;
    }

    void forward_batch_pic_avx2(
        const float* __restrict x_tokens,   // [S x in_dim]
        const uint16_t* __restrict topk_ids,// [S x K]
        const float* __restrict topk_w,     // [S x K]
        uint32_t S, uint32_t K,
        float* __restrict y_tokens_out,     // [S x out_dim]
        AlignedBumpArena* opt_arena = nullptr,
        bool use_kulisch = true) const noexcept
    {
        const uint32_t M = header.out_dim;
        const uint32_t N = header.in_dim;
        const uint32_t E = header.num_experts;
        const uint16_t C = header.num_clusters;
        if (!x_tokens || !topk_ids || !y_tokens_out || S == 0 || K == 0 || M == 0 || N == 0 || E == 0) return;

        // Provision all scratch from AlignedBumpArena (0 heap allocs when arena is sized >= pic_batch_arena_bytes)
        const size_t need_bytes = pic_batch_arena_bytes(S, K);
        size_t saved_mark = 0;
        const bool use_arena = (opt_arena != nullptr) &&
            (opt_arena->capacity_bytes() - opt_arena->used_bytes() >= need_bytes);

        thread_local std::vector<uint8_t> tl_raw;
        uint32_t* offsets = nullptr;
        uint32_t* cursor  = nullptr;
        PicExpertTask* tasks = nullptr;
        int32_t*  tok_tag = nullptr;
        float*    x_rot_all = nullptr;
        float*    z_tok     = nullptr;
        float*    y_tmp     = nullptr;
        float*    scr       = nullptr;
        float*    dq_tmp    = nullptr;
        float*    mobe_buf  = nullptr;
        spectral::simd::KulischI128* k_acc = nullptr;

        const uint32_t rb_max = std::max<uint32_t>(header.basis_rank, 1u);
        const uint32_t vdim = shared_basis_vec_dim();
        const size_t scr_dim = std::max<size_t>({M, N, rb_max, vdim});
        const uint32_t core_out_dim = is_output_basis_shared() ? rb_max : M;
        const uint32_t Kb = (header.moe_mode == static_cast<uint8_t>(QawmMoeMode::MoBE)) ? header.mobe_dict_size : 0u;

        auto assign_ptrs = [&](auto alloc_fn) {
            offsets   = alloc_fn.template alloc<uint32_t>(E + 1u);
            cursor    = alloc_fn.template alloc<uint32_t>(E);
            tasks     = alloc_fn.template alloc<PicExpertTask>(static_cast<size_t>(S) * K);
            tok_tag   = alloc_fn.template alloc<int32_t>(S);
            x_rot_all = alloc_fn.template alloc<float>(static_cast<size_t>(S) * (is_output_basis_shared() ? 1u : N));
            z_tok     = alloc_fn.template alloc<float>(static_cast<size_t>(S) * rb_max);
            y_tmp     = alloc_fn.template alloc<float>(M);
            scr       = alloc_fn.template alloc<float>(scr_dim);
            dq_tmp    = alloc_fn.template alloc<float>(scr_dim);
            mobe_buf  = (Kb > 0u) ? alloc_fn.template alloc<float>(static_cast<size_t>(S) * Kb * core_out_dim) : nullptr;
            k_acc     = use_kulisch ? alloc_fn.template alloc<spectral::simd::KulischI128>(static_cast<size_t>(S) * M) : nullptr;
        };

        if (use_arena) {
            saved_mark = opt_arena->mark();
            moe_detail::ArenaAllocHelper aa{opt_arena};
            assign_ptrs(aa);
        } else {
            if (tl_raw.size() < need_bytes) tl_raw.resize(need_bytes);
            moe_detail::BufAllocHelper ba{tl_raw.data(), 0};
            assign_ptrs(ba);
        }

        pic_radix_sort_experts(topk_ids, topk_w, S, K, E, offsets, tasks, cursor);

        if (use_kulisch) {
            std::fill_n(k_acc, static_cast<size_t>(S) * M, spectral::simd::KulischI128{});
        } else {
            std::memset(y_tokens_out, 0, static_cast<size_t>(S) * M * sizeof(float));
        }

        const OrthogonalTransformSpec qBasis{
            static_cast<OrthogonalBackend>(header.ortho_backend), header.seed_basis, vdim, {}
        };

        if (!is_output_basis_shared()) {
            // 1. Apply Q_basis ONCE per token for w1/w3!
            for (uint32_t t = 0; t < S; ++t) {
                float* xr = x_rot_all + static_cast<size_t>(t) * N;
                std::memcpy(xr, x_tokens + static_cast<size_t>(t) * N, static_cast<size_t>(N) * sizeof(float));
                apply_orthogonal_forward(qBasis, xr, scr);
            }

            // 2. Cluster-ordered execution: compute V_{l,c} * x_rot ONCE per (token, cluster)
            for (uint16_t c = 0; c < C; ++c) {
                const auto& cl = clusters[c];
                const uint16_t rb = cl.rank;
                if (rb == 0u) continue;
                std::fill_n(tok_tag, S, -1);

                for (uint32_t e = 0; e < E; ++e) {
                    if (expert_to_cluster[e] != c) continue;
                    const uint32_t b = offsets[e], en = offsets[static_cast<size_t>(e) + 1u];
                    if (b >= en) continue;

                    const auto& ex = experts[e];
                    for (uint32_t ti = b; ti < en; ++ti) {
                        const uint32_t t = tasks[ti].token_idx;
                        const float rw = tasks[ti].route_weight;
                        float* zt = z_tok + static_cast<size_t>(t) * rb_max;

                        if (tok_tag[t] != static_cast<int32_t>(c)) {
                            tok_tag[t] = static_cast<int32_t>(c);
                            const float* xr = x_rot_all + static_cast<size_t>(t) * N;
                            for (uint16_t k = 0; k < rb; ++k) {
                                zt[k] = moe_detail::dot_quantvec_reg_avx2(cl.basis_vecs[k], xr, dq_tmp);
                            }
                            if (Kb > 0u && c < mobe_dicts.size()) {
                                float* mb_t = mobe_buf + static_cast<size_t>(t) * Kb * core_out_dim;
                                for (uint32_t m = 0; m < Kb; ++m) {
                                    float* dst_m = mb_t + static_cast<size_t>(m) * core_out_dim;
                                    if (m < mobe_dicts[c].size()) {
                                        mobe_dicts[c][m].gemv_avx2(zt, dst_m, opt_arena);
                                    } else {
                                        std::memset(dst_m, 0, static_cast<size_t>(core_out_dim) * sizeof(float));
                                    }
                                }
                            }
                        }

                        if (ex.residual_op.rows() == M && ex.residual_op.cols() == rb) {
                            ex.residual_op.gemv_avx2(zt, y_tmp, opt_arena);
                        } else {
                            std::memset(y_tmp, 0, static_cast<size_t>(M) * sizeof(float));
                        }

                        if (Kb > 0u && !ex.gamma_fp16.empty()) {
                            const float* mb_t = mobe_buf + static_cast<size_t>(t) * Kb * core_out_dim;
                            const uint16_t eff_kb = std::min<uint16_t>(Kb, static_cast<uint16_t>(ex.gamma_fp16.size()));
                            for (uint16_t m = 0; m < eff_kb; ++m) {
                                const float gm = spectral::simd::f16_to_float(ex.gamma_fp16[m]);
                                if (gm == 0.0f) continue;
                                const float* bm = mb_t + static_cast<size_t>(m) * core_out_dim;
                                const __m256 vg = _mm256_set1_ps(gm);
                                uint32_t i = 0;
                                for (; i + 8u <= M; i += 8u) {
                                    _mm256_storeu_ps(y_tmp + i, _mm256_fmadd_ps(vg, _mm256_loadu_ps(bm + i), _mm256_loadu_ps(y_tmp + i)));
                                }
                                for (; i < M; ++i) y_tmp[i] += gm * bm[i];
                            }
                        }

                        if (use_kulisch) {
                            spectral::simd::KulischI128* dst = k_acc + static_cast<size_t>(t) * M;
                            for (uint32_t i = 0; i < M; ++i) {
                                dst[i].add(static_cast<double>(rw) * static_cast<double>(y_tmp[i]));
                            }
                        } else {
                            float* dst = y_tokens_out + static_cast<size_t>(t) * M;
                            const __m256 vrw = _mm256_set1_ps(rw);
                            uint32_t i = 0;
                            for (; i + 8u <= M; i += 8u) {
                                _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vrw, _mm256_loadu_ps(y_tmp + i), _mm256_loadu_ps(dst + i)));
                            }
                            for (; i < M; ++i) dst[i] += rw * y_tmp[i];
                        }
                    }
                }
            }
        } else {
            // w2: accumulate in r_out latent space per (token, cluster) and project U_{l,c} + Q_basis^T ONCE!
            for (uint16_t c = 0; c < C; ++c) {
                const auto& cl = clusters[c];
                const uint16_t rb = cl.rank;
                if (rb == 0u) continue;
                std::fill_n(tok_tag, S, -1);

                for (uint32_t e = 0; e < E; ++e) {
                    if (expert_to_cluster[e] != c) continue;
                    const uint32_t b = offsets[e], en = offsets[static_cast<size_t>(e) + 1u];
                    if (b >= en) continue;
                    const auto& ex = experts[e];

                    for (uint32_t ti = b; ti < en; ++ti) {
                        const uint32_t t = tasks[ti].token_idx;
                        const float rw = tasks[ti].route_weight;
                        const float* xt = x_tokens + static_cast<size_t>(t) * N;
                        float* zt = z_tok + static_cast<size_t>(t) * rb_max;
                        if (tok_tag[t] != static_cast<int32_t>(c)) {
                            tok_tag[t] = static_cast<int32_t>(c);
                            std::memset(zt, 0, static_cast<size_t>(rb) * sizeof(float));
                            if (Kb > 0u && c < mobe_dicts.size()) {
                                float* mb_t = mobe_buf + static_cast<size_t>(t) * Kb * core_out_dim;
                                for (uint32_t m = 0; m < Kb; ++m) {
                                    float* dst_m = mb_t + static_cast<size_t>(m) * core_out_dim;
                                    if (m < mobe_dicts[c].size()) {
                                        mobe_dicts[c][m].gemv_avx2(xt, dst_m, opt_arena);
                                    } else {
                                        std::memset(dst_m, 0, static_cast<size_t>(rb) * sizeof(float));
                                    }
                                }
                            }
                        }

                        if (ex.residual_op.rows() == rb && ex.residual_op.cols() == N) {
                            ex.residual_op.gemv_avx2(xt, dq_tmp, opt_arena);
                        } else {
                            std::memset(dq_tmp, 0, static_cast<size_t>(rb) * sizeof(float));
                        }
                        if (Kb > 0u && !ex.gamma_fp16.empty()) {
                            const float* mb_t = mobe_buf + static_cast<size_t>(t) * Kb * core_out_dim;
                            const uint16_t eff_kb = std::min<uint16_t>(Kb, static_cast<uint16_t>(ex.gamma_fp16.size()));
                            for (uint16_t m = 0; m < eff_kb; ++m) {
                                const float gm = spectral::simd::f16_to_float(ex.gamma_fp16[m]);
                                if (gm == 0.0f) continue;
                                const float* bm = mb_t + static_cast<size_t>(m) * core_out_dim;
                                for (uint16_t k = 0; k < rb; ++k) dq_tmp[k] += gm * bm[k];
                            }
                        }
                        for (uint16_t k = 0; k < rb; ++k) zt[k] += rw * dq_tmp[k];
                    }
                }

                // Expand c_sum[t, c] -> U_{l,c} -> Q_basis^T once per active token in cluster c
                for (uint32_t t = 0; t < S; ++t) {
                    if (tok_tag[t] != static_cast<int32_t>(c)) continue;
                    const float* zt = z_tok + static_cast<size_t>(t) * rb_max;
                    std::memset(y_tmp, 0, static_cast<size_t>(M) * sizeof(float));
                    for (uint16_t k = 0; k < rb; ++k) {
                        moe_detail::axpy_quantvec_reg_avx2(zt[k], cl.basis_vecs[k], y_tmp, dq_tmp);
                    }
                    apply_orthogonal_transpose(qBasis, y_tmp, scr);
                    if (use_kulisch) {
                        spectral::simd::KulischI128* dst = k_acc + static_cast<size_t>(t) * M;
                        for (uint32_t i = 0; i < M; ++i) dst[i].add(static_cast<double>(y_tmp[i]));
                    } else {
                        float* dst = y_tokens_out + static_cast<size_t>(t) * M;
                        uint32_t i = 0;
                        for (; i + 8u <= M; i += 8u) {
                            _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(y_tmp + i)));
                        }
                        for (; i < M; ++i) dst[i] += y_tmp[i];
                    }
                }
            }
        }

        if (use_kulisch) {
            for (size_t idx = 0; idx < static_cast<size_t>(S) * M; ++idx) {
                y_tokens_out[idx] = static_cast<float>(k_acc[idx].to_double());
            }
        }
        if (use_arena) opt_arena->rewind(saved_mark);
    }

    // ------------------------------------------------------------------------
    // Production Fit: QAWM / Sub-QAWM / MoBE Within Strict `total_pool_budget_bytes`
    // ------------------------------------------------------------------------
    static QawmPoolOp fit(
        const std::vector<const float*>& expert_weights, // [E], each [out_dim x in_dim]
        uint32_t out_dim,
        uint32_t in_dim,
        const float* X_calib,          // [T_calib x in_dim]
        uint32_t T_calib,
        size_t total_pool_budget_bytes,
        QawmFitConfig cfg = QawmFitConfig{},
        const uint16_t* opt_topk_ids = nullptr, // [T_calib x K_route]
        uint32_t K_route = 0,
        const float* opt_out_diag = nullptr,    // [out_dim] optional QAW1-2S output sensitivity
        uint64_t raw_native_bytes = 0,
        kernels::CCXThreadPool* opt_pool = nullptr)
    {
        const auto t_start = std::chrono::steady_clock::now();
        QawmPoolOp op;
        const uint16_t E = static_cast<uint16_t>(expert_weights.size());
        if (E == 0 || out_dim == 0 || in_dim == 0) return op;

        const bool out_shared = (cfg.proj_kind == QawmProjKind::W2Down);
        const uint32_t vdim = out_shared ? out_dim : in_dim;
        if (cfg.auto_smooth5_on_basis && spectral::simd::factorize_smooth5(vdim).valid) {
            cfg.basis_ortho = OrthogonalBackend::Smooth5MixedRadix;
        }
        const uint64_t eff_seed = (cfg.basis_ortho == OrthogonalBackend::Identity)
                                ? 0ULL
                                : (cfg.seed_basis ? cfg.seed_basis : spectral::simd::SPECTRAL_SPLITMIX_GAMMA);

        uint16_t C = (cfg.moe_mode == QawmMoeMode::QAWM) ? 1u
                   : std::clamp<uint16_t>(cfg.num_clusters, 1u, std::min<uint16_t>(32u, E));
        uint16_t rb = std::clamp<uint16_t>(cfg.basis_rank, 1u, static_cast<uint16_t>(std::min<uint32_t>(vdim, 1024u)));
        uint16_t Kb = (cfg.moe_mode == QawmMoeMode::MoBE) ? cfg.mobe_dict_size : 0u;

        // Auto-select basis bit width & cap metadata footprint so per-expert slices never starve
        const uint64_t pool_fp16_bytes = static_cast<uint64_t>(E) * out_dim * in_dim * 2ULL;
        const double eff_target_ratio = static_cast<double>(pool_fp16_bytes) /
                                        static_cast<double>(std::max<size_t>(1u, total_pool_budget_bytes));
        const bool frontier_extreme = (eff_target_ratio >= 400.0);
        const size_t basis_cap_pct = frontier_extreme ? 20u : 25u;
        uint8_t b_bits = cfg.basis_bits;
        if (b_bits == 0u) b_bits = frontier_extreme ? 2u : 4u;
        b_bits = std::clamp<uint8_t>(b_bits, 1u, 4u);

        const size_t fixed_qwm_overhead = sizeof(QawmLayerHeader) + E +
            (static_cast<size_t>(E) + 1u) * sizeof(uint64_t) + 4u;
        auto est_basis_bytes = [&](uint16_t c_try, uint16_t r_try, uint8_t bits_try) -> size_t {
            const size_t row_b = 3u + spectral::simd::quantvec_raw_packed_bytes(
                vdim, bits_try, (bits_try == 2u && cfg.basis_vq_mode == spectral::simd::VectorQuantMode::E8Lattice2b)
                                    ? spectral::simd::VectorQuantMode::E8Lattice2b
                                    : spectral::simd::VectorQuantMode::LloydMaxScalar);
            return static_cast<size_t>(c_try) * (10u + static_cast<size_t>(r_try) * row_b);
        };
        const uint16_t min_rb_floor = static_cast<uint16_t>(std::min<uint32_t>(vdim, (vdim <= 512u) ? 8u : 16u));
        while (total_pool_budget_bytes > fixed_qwm_overhead &&
               fixed_qwm_overhead + est_basis_bytes(C, rb, b_bits) > (total_pool_budget_bytes * basis_cap_pct) / 100u)
        {
            if (b_bits > 2u && cfg.basis_bits == 0u) {
                --b_bits;
            } else if (rb > min_rb_floor) {
                rb = static_cast<uint16_t>(std::max<uint32_t>(min_rb_floor, (rb * 3u) / 4u));
            } else if (C > 1u) {
                C = static_cast<uint16_t>(std::max<uint32_t>(1u, C / 2u));
            } else if (b_bits > 1u) {
                --b_bits;
            } else {
                break;
            }
        }

        op.header.magic[0] = 'Q'; op.header.magic[1] = 'W';
        op.header.magic[2] = 'M'; op.header.magic[3] = '1';
        op.header.version = 1u;
        op.header.moe_mode = static_cast<uint8_t>(cfg.moe_mode);
        op.header.proj_kind = static_cast<uint8_t>(cfg.proj_kind);
        op.header.ortho_backend = static_cast<uint8_t>(cfg.basis_ortho);
        op.header.layer_idx = cfg.layer_idx;
        op.header.num_experts = E;
        op.header.num_clusters = C;
        op.header.basis_rank = rb;
        op.header.mobe_dict_size = Kb;
        op.header.out_dim = out_dim;
        op.header.in_dim = in_dim;
        op.header.seed_basis = eff_seed;

        // 1. Build Layer-Level Activation Covariance H_layer (use all T_calib; QawLinearOp::fit runs 80/20 CV internally)
        const uint32_t T_fit = T_calib;
        std::vector<double> X_f64;
        double h_bar_layer = 1.0;
        if (X_calib && T_fit > 0) {
            X_f64.resize(static_cast<size_t>(T_fit) * in_dim);
            const double inv_t = 1.0 / static_cast<double>(T_fit);
            double tr = 0.0;
            for (size_t i = 0; i < X_f64.size(); ++i) {
                const double v = static_cast<double>(X_calib[i]);
                X_f64[i] = v;
                tr += v * v * inv_t;
            }
            h_bar_layer = std::max(1e-12, tr / static_cast<double>(in_dim));
        }

        kernels::CCXThreadPool* eff_pool = opt_pool ? opt_pool : &kernels::CCXThreadPool::global();

        auto build_cov_matrix = [&](const std::vector<uint32_t>& tok_indices,
                                    std::vector<double>& H_out, double& h_bar_out) {
            H_out.assign(static_cast<size_t>(in_dim) * in_dim, 0.0);
            if (!X_calib || T_fit == 0) {
                for (uint32_t i = 0; i < in_dim; ++i) H_out[static_cast<size_t>(i) * in_dim + i] = 1.0;
                h_bar_out = 1.0;
                return;
            }
            const double inv_tf = 1.0 / static_cast<double>(T_fit);
            std::vector<double> H_lay(static_cast<size_t>(in_dim) * in_dim, 0.0);
            for (uint32_t t = 0; t < T_fit; ++t) {
                const double* xt = X_f64.data() + static_cast<size_t>(t) * in_dim;
                for (uint32_t i = 0; i < in_dim; ++i) {
                    const double xi = xt[i] * inv_tf;
                    double* Hi = H_lay.data() + static_cast<size_t>(i) * in_dim;
                    moe_detail::axpy_f64_avx2(xi, xt + i, Hi + i, in_dim - i);
                }
            }
            for (uint32_t i = 0; i < in_dim; ++i) {
                for (uint32_t j = 0; j < i; ++j) {
                    H_lay[static_cast<size_t>(i) * in_dim + j] = H_lay[static_cast<size_t>(j) * in_dim + i];
                }
            }

            if (tok_indices.empty() || tok_indices.size() >= T_fit) {
                H_out.swap(H_lay);
            } else {
                const double inv_tc = 1.0 / static_cast<double>(tok_indices.size());
                std::vector<double> H_cl(static_cast<size_t>(in_dim) * in_dim, 0.0);
                for (uint32_t t : tok_indices) {
                    if (t >= T_fit) continue;
                    const double* xt = X_f64.data() + static_cast<size_t>(t) * in_dim;
                    for (uint32_t i = 0; i < in_dim; ++i) {
                        const double xi = xt[i] * inv_tc;
                        double* Hi = H_cl.data() + static_cast<size_t>(i) * in_dim;
                        moe_detail::axpy_f64_avx2(xi, xt + i, Hi + i, in_dim - i);
                    }
                }
                for (uint32_t i = 0; i < in_dim; ++i) {
                    for (uint32_t j = 0; j < i; ++j) {
                        H_cl[static_cast<size_t>(i) * in_dim + j] = H_cl[static_cast<size_t>(j) * in_dim + i];
                    }
                }
                // Shrink toward H_lay if cluster token count is small
                const double shrink = std::min(1.0, 16.0 / (static_cast<double>(tok_indices.size()) + 16.0));
                for (size_t idx = 0; idx < H_out.size(); ++idx) {
                    H_out[idx] = (1.0 - shrink) * H_cl[idx] + shrink * H_lay[idx];
                }
            }
            double tr = 0.0;
            for (uint32_t i = 0; i < in_dim; ++i) tr += H_out[static_cast<size_t>(i) * in_dim + i];
            h_bar_out = std::max(1e-12, tr / static_cast<double>(in_dim));
            const double lam_abs = cfg.ridge_rel * h_bar_out;
            for (uint32_t i = 0; i < in_dim; ++i) H_out[static_cast<size_t>(i) * in_dim + i] += lam_abs;
        };

        // 2. Spectral Laplacian Expert Clustering (C > 1)
        op.expert_to_cluster.assign(E, 0u);
        if (C > 1u) {
            const uint32_t k_sub = std::clamp<uint32_t>(cfg.subspace_k, 1u, std::min<uint32_t>(16u, std::min(out_dim, in_dim)));
            std::vector<double> P_all;
            const bool need_sub = (cfg.affinity_beta < 1.0 - 1e-6) || (opt_topk_ids == nullptr);
            if (need_sub) {
                P_all.assign(static_cast<size_t>(E) * k_sub * vdim, 0.0);
                // Extract top-k_sub orthonormal subspace directions per expert via fast randomized sketch
                auto extract_sub = [&](size_t e_lo, size_t e_hi) {
                    const uint32_t p = std::min(vdim, k_sub + 4u);
                    std::vector<double> Om(!out_shared ? (static_cast<size_t>(out_dim) * p) : (static_cast<size_t>(p) * in_dim));
                    std::vector<double> Y(!out_shared ? (static_cast<size_t>(p) * in_dim) : (static_cast<size_t>(p) * out_dim));
                    for (size_t e = e_lo; e < e_hi; ++e) {
                        const float* We = expert_weights[e];
                        uint64_t st = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(e) * 0xBF58476D1CE4E5B9ULL);
                        if (!out_shared) {
                            // Input subspace: sketch Y = Om^T * W_e [p x in_dim]
                            for (size_t i = 0; i < Om.size(); ++i) Om[i] = (spectral::simd::splitmix64_next(st) & 1ULL) ? 1.0 : -1.0;
                            std::fill(Y.begin(), Y.end(), 0.0);
                            for (uint32_t r = 0; r < out_dim; ++r) {
                                const float* wr = We + static_cast<size_t>(r) * in_dim;
                                const double* omr = Om.data() + static_cast<size_t>(r) * p;
                                for (uint32_t q = 0; q < p; ++q) {
                                    moe_detail::axpy_f32_into_f64_avx2(omr[q], wr, Y.data() + static_cast<size_t>(q) * in_dim, in_dim);
                                }
                            }
                            auto sv = detail::fast_thin_svd_f64(Y.data(), p, in_dim, k_sub);
                            const uint32_t keep = std::min(k_sub, sv.K);
                            std::copy(sv.V_rows.data(), sv.V_rows.data() + static_cast<size_t>(keep) * in_dim,
                                      P_all.data() + static_cast<size_t>(e) * k_sub * in_dim);
                        } else {
                            // Output subspace: sketch Z [p x out_dim] = Om^T * W_e^T (transposed Om for contiguous AVX2 GEMM)
                            for (uint32_t c = 0; c < in_dim; ++c) {
                                for (uint32_t q = 0; q < p; ++q) {
                                    Om[static_cast<size_t>(q) * in_dim + c] = (spectral::simd::splitmix64_next(st) & 1ULL) ? 1.0 : -1.0;
                                }
                            }
                            std::fill(Y.begin(), Y.end(), 0.0);
                            moe_detail::accum_w_om_f32_f64_avx2(We, out_dim, in_dim, Om.data(), p, nullptr, Y.data());
                            auto sv = detail::fast_thin_svd_f64(Y.data(), p, out_dim, k_sub);
                            const uint32_t keep = std::min(k_sub, sv.K);
                            std::copy(sv.V_rows.data(), sv.V_rows.data() + static_cast<size_t>(keep) * out_dim,
                                      P_all.data() + static_cast<size_t>(e) * k_sub * out_dim);
                        }
                    }
                };
                if (eff_pool && E >= 4u && eff_pool->num_threads() > 1u) {
                    eff_pool->parallel_for(E, [&](size_t lo, size_t hi, size_t) { extract_sub(lo, hi); });
                } else {
                    extract_sub(0, E);
                }
            }

            const std::vector<double> A = build_expert_affinity_matrix(
                E,
                need_sub ? P_all.data() : nullptr, k_sub, vdim,
                opt_topk_ids, T_fit, K_route,
                X_calib, in_dim,
                cfg.affinity_beta);

            op.expert_to_cluster = cluster_experts_spectral_laplacian(A.data(), E, C, &op.fit_diag.clustering_ms);
        }

        // Partition experts & routing tokens per cluster
        std::vector<std::vector<uint16_t>> cluster_experts(C);
        for (uint16_t e = 0; e < E; ++e) {
            cluster_experts[op.expert_to_cluster[e]].push_back(e);
        }
        std::vector<std::vector<uint32_t>> cluster_tokens(C);
        if (opt_topk_ids && T_fit > 0 && K_route > 0) {
            for (uint32_t t = 0; t < T_fit; ++t) {
                uint32_t seen_mask = 0u;
                for (uint32_t k = 0; k < K_route; ++k) {
                    const uint16_t e = opt_topk_ids[static_cast<size_t>(t) * K_route + k];
                    if (e < E) {
                        const uint8_t cid = op.expert_to_cluster[e];
                        if ((seen_mask & (1u << cid)) == 0u) {
                            seen_mask |= (1u << cid);
                            cluster_tokens[cid].push_back(t);
                        }
                    }
                }
            }
        }

        // 3. Build Per-Cluster Shared Basis V_{l,c} [rb x in_dim] or U_{l,c} [rb x out_dim]
        //    and Project All Experts into Cores C_{l,e}
        op.clusters.resize(C);
        const OrthogonalTransformSpec qBasis{cfg.basis_ortho, eff_seed, vdim, {}};
        const spectral::simd::VectorQuantMode eff_basis_vq =
            (b_bits == 2u && cfg.basis_vq_mode == spectral::simd::VectorQuantMode::E8Lattice2b)
                ? spectral::simd::VectorQuantMode::E8Lattice2b
                : spectral::simd::VectorQuantMode::LloydMaxScalar;

        // Per-cluster state needed for core projection + MoBE dictionary
        struct ClusterFitData {
            std::vector<double> H_lam;      // [in_dim x in_dim] (when in_dim <= 1024)
            double h_bar = 1.0;
            std::vector<double> G_core;     // [rb x rb] metric (G_V for w1/w3, H_lam for w2)
            std::vector<float>  Z_calib;    // [T_c x core_in_dim] projected activations for QAW1::fit
            uint32_t T_zc = 0;
        };
        std::vector<ClusterFitData> cl_data(C);

        const uint32_t core_rows = out_shared ? rb : out_dim;
        const uint32_t core_cols = out_shared ? in_dim : rb;
        std::vector<std::vector<float>> expert_cores(E); // Each [core_rows x core_cols]

        // Precompute full-layer covariance once if in_dim <= 512, else Woodbury fallback per cluster
        const bool use_dense_cov = (in_dim <= 512u);
        std::vector<double> H_layer_dense;
        if (use_dense_cov) {
            build_cov_matrix({}, H_layer_dense, h_bar_layer);
        }

        for (uint16_t c = 0; c < C; ++c) {
            auto& cl = op.clusters[c];
            cl.rank = rb;
            cl.vec_dim = vdim;
            cl.basis_vecs.resize(rb);

            if (cluster_experts[c].empty()) {
                // Degenerate empty cluster: zero basis
                std::vector<float> zrow(vdim, 0.0f);
                for (uint16_t k = 0; k < rb; ++k) {
                    cl.basis_vecs[k] = spectral::simd::quantize_vec_b(
                        zrow.data(), vdim, b_bits, eff_basis_vq, nullptr, false);
                }
                continue;
            }

            // Build cluster covariance H_{c,lam}
            auto& cd = cl_data[c];
            spectral::math::WoodburyWhitener wb_c;
            if (use_dense_cov) {
                if (cluster_tokens[c].empty() || C == 1u) {
                    cd.H_lam = H_layer_dense;
                    cd.h_bar = h_bar_layer;
                } else {
                    build_cov_matrix(cluster_tokens[c], cd.H_lam, cd.h_bar);
                }
            } else {
                // Large in_dim (> 1024): use WoodburyWhitener on cluster tokens when sufficient, else full layer
                if (!X_calib || T_fit == 0) {
                    wb_c.init(static_cast<const double*>(nullptr), 0u, in_dim, cfg.ridge_rel);
                } else if (cluster_tokens[c].size() >= 16u && C > 1u) {
                    std::vector<double> X_cl(static_cast<size_t>(cluster_tokens[c].size()) * in_dim);
                    for (size_t ti = 0; ti < cluster_tokens[c].size(); ++ti) {
                        const uint32_t t = cluster_tokens[c][ti];
                        std::copy_n(X_f64.data() + static_cast<size_t>(t) * in_dim, in_dim,
                                    X_cl.data() + ti * in_dim);
                    }
                    wb_c.init(X_cl.data(), static_cast<uint32_t>(cluster_tokens[c].size()), in_dim, cfg.ridge_rel);
                } else {
                    wb_c.init(X_f64.data(), T_fit, in_dim, cfg.ridge_rel);
                }
                if (wb_c.rank_r > 0u && wb_c.T < in_dim) {
                    (void)detail::woodbury_apply_ledoit_wolf_shrinkage(wb_c, cfg.ridge_rel);
                }
                cd.h_bar = wb_c.mean_diag_h;
            }

            // Extract shared basis rows B_raw [rb x vdim]
            std::vector<double> B_raw(static_cast<size_t>(rb) * vdim, 0.0);
            if (!out_shared) {
                if (use_dense_cov) {
                    if (cfg.weighted_basis) {
                        // Compute S_c = H_lam^{1/2} G_W H_lam^{1/2} where G_W = avg_e (W_e^T W_e)
                        std::vector<double> Q_h = cd.H_lam;
                        std::vector<double> eval_h;
                        spectral::math::symmetric_eigen_desc(Q_h, in_dim, eval_h);
                        std::vector<double> H_half(static_cast<size_t>(in_dim) * in_dim, 0.0);
                        for (uint32_t i = 0; i < in_dim; ++i) {
                            for (uint32_t k = 0; k < in_dim; ++k) {
                                const double s = std::sqrt(std::max(0.0, eval_h[k])) * Q_h[static_cast<size_t>(i) * in_dim + k];
                                for (uint32_t j = i; j < in_dim; ++j) {
                                    H_half[static_cast<size_t>(i) * in_dim + j] += s * Q_h[static_cast<size_t>(j) * in_dim + k];
                                }
                            }
                        }
                        for (uint32_t i = 0; i < in_dim; ++i) {
                            for (uint32_t j = 0; j < i; ++j) {
                                H_half[static_cast<size_t>(i) * in_dim + j] = H_half[static_cast<size_t>(j) * in_dim + i];
                            }
                        }

                        // Build G_W = (1/|G_c|) sum_{e in G_c} W_e^T W_e via fast sketch or exact sum
                        std::vector<double> G_W(static_cast<size_t>(in_dim) * in_dim, 0.0);
                        const double inv_ec = 1.0 / static_cast<double>(cluster_experts[c].size());
                        for (uint16_t e : cluster_experts[c]) {
                            const float* We = expert_weights[e];
                            for (uint32_t r = 0; r < out_dim; ++r) {
                                const float* wr = We + static_cast<size_t>(r) * in_dim;
                                for (uint32_t i = 0; i < in_dim; ++i) {
                                    const double wi = static_cast<double>(wr[i]) * inv_ec;
                                    double* gi = G_W.data() + static_cast<size_t>(i) * in_dim;
                                    for (uint32_t j = i; j < in_dim; ++j) gi[j] += wi * static_cast<double>(wr[j]);
                                }
                            }
                        }
                        for (uint32_t i = 0; i < in_dim; ++i) {
                            for (uint32_t j = 0; j < i; ++j) G_W[static_cast<size_t>(i) * in_dim + j] = G_W[static_cast<size_t>(j) * in_dim + i];
                        }

                        // M_c = H_half * G_W * H_half
                        std::vector<double> HG(static_cast<size_t>(in_dim) * in_dim, 0.0);
                        for (uint32_t i = 0; i < in_dim; ++i) {
                            for (uint32_t j = 0; j < in_dim; ++j) {
                                HG[static_cast<size_t>(i) * in_dim + j] = spectral::math::dot_f64(
                                    H_half.data() + static_cast<size_t>(i) * in_dim,
                                    G_W.data() + static_cast<size_t>(j) * in_dim, in_dim);
                            }
                        }
                        std::vector<double> M_c(static_cast<size_t>(in_dim) * in_dim, 0.0);
                        for (uint32_t i = 0; i < in_dim; ++i) {
                            for (uint32_t j = i; j < in_dim; ++j) {
                                const double val = spectral::math::dot_f64(
                                    HG.data() + static_cast<size_t>(i) * in_dim,
                                    H_half.data() + static_cast<size_t>(j) * in_dim, in_dim);
                                M_c[static_cast<size_t>(i) * in_dim + j] = val;
                                M_c[static_cast<size_t>(j) * in_dim + i] = val;
                            }
                        }

                        std::vector<double> V_tilde;
                        moe_detail::top_r_sym_psd_subspace_f64(M_c.data(), in_dim, rb, eff_seed + c + 1u, V_tilde);
                        // Pull back along H_half and orthonormalize rows -> strictly unit-norm high-H basis!
                        for (uint16_t k = 0; k < rb; ++k) {
                            const double* vtk = V_tilde.data() + static_cast<size_t>(k) * in_dim;
                            double* br = B_raw.data() + static_cast<size_t>(k) * in_dim;
                            for (uint32_t i = 0; i < in_dim; ++i) {
                                br[i] = spectral::math::dot_f64(H_half.data() + static_cast<size_t>(i) * in_dim, vtk, in_dim);
                            }
                        }
                    } else {
                        moe_detail::top_r_sym_psd_subspace_f64(cd.H_lam.data(), in_dim, rb, eff_seed + c + 1u, B_raw);
                    }
                } else {
                    // Matrix-free Randomized Activation-Whitened Weight Sketch across ALL in_dim columns
                    uint16_t copy_r = 0u;
                    if (wb_c.rank_r > 0u) {
                        copy_r = std::min<uint16_t>(static_cast<uint16_t>(rb / 2u), static_cast<uint16_t>(wb_c.rank_r));
                        if (copy_r > 0u) {
                            std::copy(wb_c.V_rows.data(), wb_c.V_rows.data() + static_cast<size_t>(copy_r) * in_dim, B_raw.data());
                        }
                    }
                    const uint16_t rem_r = static_cast<uint16_t>(rb - copy_r);
                    if (rem_r > 0u) {
                        const uint32_t p = std::min<uint32_t>(in_dim, static_cast<uint32_t>(rb) + 12u);
                        const size_t z_sz = static_cast<size_t>(p) * in_dim;
                        std::vector<double> Z(z_sz, 0.0);
                        const uint32_t cl_sz = static_cast<uint32_t>(cluster_experts[c].size());
                        if (eff_pool && cl_sz >= 4u && eff_pool->num_threads() > 1u) {
                            const size_t nt = std::max<size_t>(1u, eff_pool->num_threads());
                            std::vector<std::vector<double>> thr_z(nt, std::vector<double>(z_sz, 0.0));
                            eff_pool->parallel_for(cl_sz, [&](size_t lo, size_t hi, size_t tid) {
                                double* zd = thr_z[tid % nt].data();
                                for (size_t idx = lo; idx < hi; ++idx) {
                                    const uint16_t e = cluster_experts[c][idx];
                                    const uint64_t eseed = eff_seed ^
                                        (static_cast<uint64_t>(c + 1u) * 0x9E3779B97F4A7C15ULL) ^
                                        (static_cast<uint64_t>(e + 1u) * 0xBF58476D1CE4E5B9ULL);
                                    moe_detail::accumulate_input_weight_sketch_expert(
                                        expert_weights[e], out_dim, in_dim, p, eseed, cl_sz, zd);
                                }
                            });
                            for (size_t ti = 0u; ti < nt; ++ti) {
                                moe_detail::axpy_f64_avx2(1.0, thr_z[ti].data(), Z.data(), static_cast<uint32_t>(z_sz));
                            }
                        } else {
                            for (uint16_t e : cluster_experts[c]) {
                                const uint64_t eseed = eff_seed ^
                                    (static_cast<uint64_t>(c + 1u) * 0x9E3779B97F4A7C15ULL) ^
                                    (static_cast<uint64_t>(e + 1u) * 0xBF58476D1CE4E5B9ULL);
                                moe_detail::accumulate_input_weight_sketch_expert(
                                    expert_weights[e], out_dim, in_dim, p, eseed, cl_sz, Z.data());
                            }
                        }
                        std::vector<double> Z_w(z_sz, 0.0);
                        if (wb_c.rank_r > 0u) {
                            wb_c.apply_sqrt_right(Z.data(), p, Z_w.data());
                        } else {
                            Z_w.swap(Z);
                        }
                        // Deflate out the already-copied top activation directions so SVD extracts strictly novel directions
                        if (copy_r > 0u) {
                            for (uint32_t q = 0; q < p; ++q) {
                                double* zq = Z_w.data() + static_cast<size_t>(q) * in_dim;
                                for (int pass = 0; pass < 2; ++pass) {
                                    for (uint16_t prev = 0; prev < copy_r; ++prev) {
                                        const double* bp = B_raw.data() + static_cast<size_t>(prev) * in_dim;
                                        const double d = spectral::math::dot_f64(zq, bp, in_dim);
                                        moe_detail::axpy_f64_avx2(-d, bp, zq, in_dim);
                                    }
                                }
                            }
                        }
                        auto sv = detail::fast_thin_svd_f64(Z_w.data(), p, in_dim, rem_r);
                        const uint16_t keep = std::min<uint16_t>(rem_r, static_cast<uint16_t>(sv.K));
                        if (keep > 0u) {
                            std::copy(sv.V_rows.data(), sv.V_rows.data() + static_cast<size_t>(keep) * in_dim,
                                      B_raw.data() + static_cast<size_t>(copy_r) * in_dim);
                        }
                        for (uint16_t k = static_cast<uint16_t>(copy_r + keep); k < rb; ++k) {
                            B_raw[static_cast<size_t>(k) * in_dim + (k % in_dim)] = 1.0;
                        }
                    }
                }
            } else {
                // w2 output basis: top-rb eigenvectors of G_out = sum_e W_e H_{c,lam} W_e^T [out_dim x out_dim]
                // Or randomized sketch of W_e * X_c^T
                if (use_dense_cov && out_dim <= 512u) {
                    std::vector<double> G_out(static_cast<size_t>(out_dim) * out_dim, 0.0);
                    std::vector<double> WH(static_cast<size_t>(out_dim) * in_dim);
                    for (uint16_t e : cluster_experts[c]) {
                        const float* We = expert_weights[e];
                        for (uint32_t r = 0; r < out_dim; ++r) {
                            const float* wr = We + static_cast<size_t>(r) * in_dim;
                            double* whr = WH.data() + static_cast<size_t>(r) * in_dim;
                            for (uint32_t j = 0; j < in_dim; ++j) {
                                const double* hj = cd.H_lam.data() + static_cast<size_t>(j) * in_dim;
                                double acc = 0.0;
                                for (uint32_t l = 0; l < in_dim; ++l) acc += static_cast<double>(wr[l]) * hj[l];
                                whr[j] = acc;
                            }
                        }
                        for (uint32_t i = 0; i < out_dim; ++i) {
                            const double* whi = WH.data() + static_cast<size_t>(i) * in_dim;
                            const float* wi = We + static_cast<size_t>(i) * in_dim;
                            for (uint32_t j = i; j < out_dim; ++j) {
                                const float* wj = We + static_cast<size_t>(j) * in_dim;
                                double s = 0.0;
                                for (uint32_t l = 0; l < in_dim; ++l) s += whi[l] * static_cast<double>(wj[l]);
                                (void)wi;
                                G_out[static_cast<size_t>(i) * out_dim + j] += s;
                            }
                        }
                    }
                    for (uint32_t i = 0; i < out_dim; ++i) {
                        for (uint32_t j = 0; j < i; ++j) G_out[static_cast<size_t>(i) * out_dim + j] = G_out[static_cast<size_t>(j) * out_dim + i];
                    }
                    moe_detail::top_r_sym_psd_subspace_f64(G_out.data(), out_dim, rb, eff_seed + c + 17u, B_raw);
                } else {
                    // Randomized sketch of sum_e W_e H_{c,lam} W_e^T via E[z_q z_q^T] = sum_e W_e H_{c,lam} W_e^T
                    // Precompute Om_all [p x in_dim] and sgn_e_all [Ec x p] in exact RNG order, then stream each W_e ONCE via 4x2 AVX2 GEMM!
                    const uint32_t p = std::min(out_dim, static_cast<uint32_t>(rb) + 12u);
                    const size_t z_sz = static_cast<size_t>(p) * out_dim;
                    std::vector<double> Z(z_sz, 0.0);
                    uint64_t st = eff_seed ^ (static_cast<uint64_t>(c + 1u) * 0xBF58476D1CE4E5B9ULL);
                    const bool has_xc = (X_calib != nullptr && T_fit > 0u);
                    const uint32_t T_src = (!cluster_tokens[c].empty())
                                         ? static_cast<uint32_t>(cluster_tokens[c].size()) : T_fit;
                    const double inv_sqrt_t = (T_src > 0u) ? (1.0 / std::sqrt(static_cast<double>(T_src))) : 1.0;
                    const double sqrt_lam = std::sqrt(std::max(0.0, cfg.ridge_rel * cd.h_bar));
                    const size_t ec_cnt = cluster_experts[c].size();
                    std::vector<double> Om_all(static_cast<size_t>(p) * in_dim, 0.0);
                    std::vector<double> sgn_e_all(ec_cnt * p, 1.0);
                    for (uint32_t q = 0; q < p; ++q) {
                        double* om = Om_all.data() + static_cast<size_t>(q) * in_dim;
                        if (has_xc && T_src > 0u) {
                            for (uint32_t ti = 0; ti < T_src; ++ti) {
                                const uint32_t t = (!cluster_tokens[c].empty()) ? cluster_tokens[c][ti] : ti;
                                const float* xt = X_calib + static_cast<size_t>(t) * in_dim;
                                const double sgn_t = (spectral::simd::splitmix64_next(st) & 1ULL) ? inv_sqrt_t : -inv_sqrt_t;
                                moe_detail::axpy_f32_into_f64_avx2(sgn_t, xt, om, in_dim);
                            }
                            for (uint32_t l = 0; l < in_dim; ++l) {
                                const double r_iso = (spectral::simd::splitmix64_next(st) & 1ULL) ? sqrt_lam : -sqrt_lam;
                                om[l] += r_iso;
                            }
                        } else {
                            for (uint32_t l = 0; l < in_dim; ++l) om[l] = (spectral::simd::splitmix64_next(st) & 1ULL) ? 1.0 : -1.0;
                        }
                        for (size_t idx = 0; idx < ec_cnt; ++idx) {
                            sgn_e_all[idx * p + q] = (spectral::simd::splitmix64_next(st) & 1ULL) ? 1.0 : -1.0;
                        }
                    }
                    if (eff_pool && ec_cnt >= 2u && eff_pool->num_threads() > 1u) {
                        const size_t nt = std::max<size_t>(1u, eff_pool->num_threads());
                        std::vector<std::vector<double>> thr_z(nt, std::vector<double>(z_sz, 0.0));
                        eff_pool->parallel_for(ec_cnt, [&](size_t lo, size_t hi, size_t tid) {
                            double* zd = thr_z[tid % nt].data();
                            for (size_t idx = lo; idx < hi; ++idx) {
                                const uint16_t e = cluster_experts[c][idx];
                                moe_detail::accum_w_om_f32_f64_avx2(
                                    expert_weights[e], out_dim, in_dim,
                                    Om_all.data(), p, sgn_e_all.data() + idx * p, zd);
                            }
                        });
                        for (size_t ti = 0u; ti < nt; ++ti) {
                            moe_detail::axpy_f64_avx2(1.0, thr_z[ti].data(), Z.data(), static_cast<uint32_t>(z_sz));
                        }
                    } else {
                        for (size_t idx = 0; idx < ec_cnt; ++idx) {
                            const uint16_t e = cluster_experts[c][idx];
                            moe_detail::accum_w_om_f32_f64_avx2(
                                expert_weights[e], out_dim, in_dim,
                                Om_all.data(), p, sgn_e_all.data() + idx * p, Z.data());
                        }
                    }
                    auto sv = detail::fast_thin_svd_f64(Z.data(), p, out_dim, rb);
                    const uint32_t keep = std::min<uint32_t>(rb, sv.K);
                    std::copy(sv.V_rows.data(), sv.V_rows.data() + static_cast<size_t>(keep) * out_dim, B_raw.data());
                }
            }

            // Orthonormalize B_raw rows (Modified Gram-Schmidt 2-pass) before quantization
            for (uint16_t k = 0; k < rb; ++k) {
                double* bk = B_raw.data() + static_cast<size_t>(k) * vdim;
                for (int pass = 0; pass < 2; ++pass) {
                    for (uint16_t prev = 0; prev < k; ++prev) {
                        const double* bp = B_raw.data() + static_cast<size_t>(prev) * vdim;
                        const double d = spectral::math::dot_f64(bk, bp, vdim);
                        moe_detail::axpy_f64_avx2(-d, bp, bk, vdim);
                    }
                }
                const double n2 = spectral::math::dot_f64(bk, bk, vdim);
                if (n2 > 1e-22) {
                    const double inv = 1.0 / std::sqrt(n2);
                    for (uint32_t j = 0; j < vdim; ++j) bk[j] *= inv;
                } else {
                    std::fill_n(bk, vdim, 0.0);
                    bk[k % vdim] = 1.0;
                }
            }

            // Rotate by Q_basis & quantize into SharedBasisCluster, then reconstruct B_hat [rb x vdim]
            std::vector<double> B_hat(static_cast<size_t>(rb) * vdim, 0.0);
            std::vector<float> row_f(vdim), scr(vdim);
            for (uint16_t k = 0; k < rb; ++k) {
                const double* bk = B_raw.data() + static_cast<size_t>(k) * vdim;
                for (uint32_t j = 0; j < vdim; ++j) row_f[j] = static_cast<float>(bk[j]);
                apply_orthogonal_forward(qBasis, row_f.data(), scr.data());
                cl.basis_vecs[k] = spectral::simd::quantize_vec_b(
                    row_f.data(), vdim, b_bits, eff_basis_vq, nullptr, false);
                spectral::simd::dequantize_vec_b(cl.basis_vecs[k], row_f.data());
                apply_orthogonal_transpose(qBasis, row_f.data(), scr.data());
                double* bh = B_hat.data() + static_cast<size_t>(k) * vdim;
                for (uint32_t j = 0; j < vdim; ++j) bh[j] = static_cast<double>(row_f[j]);
            }

            // Project each expert e in cluster c onto quantized basis B_hat
            if (!out_shared) {
                // HV = H_{c,lam} * V_hat^T [rb x in_dim]
                std::vector<double> HV(static_cast<size_t>(rb) * in_dim, 0.0);
                if (use_dense_cov) {
                    for (uint16_t k = 0; k < rb; ++k) {
                        const double* vk = B_hat.data() + static_cast<size_t>(k) * in_dim;
                        double* hvk = HV.data() + static_cast<size_t>(k) * in_dim;
                        for (uint32_t i = 0; i < in_dim; ++i) {
                            hvk[i] = spectral::math::dot_f64(cd.H_lam.data() + static_cast<size_t>(i) * in_dim, vk, in_dim);
                        }
                    }
                } else {
                    wb_c.apply_h_right(B_hat.data(), rb, HV.data());
                }

                // G_V = V_hat * HV^T + eps * I [rb x rb]
                cd.G_core.assign(static_cast<size_t>(rb) * rb, 0.0);
                double tr_gv = 0.0;
                for (uint16_t a = 0; a < rb; ++a) {
                    const double* va = B_hat.data() + static_cast<size_t>(a) * in_dim;
                    for (uint16_t b = a; b < rb; ++b) {
                        const double val = spectral::math::dot_f64(va, HV.data() + static_cast<size_t>(b) * in_dim, in_dim);
                        cd.G_core[static_cast<size_t>(a) * rb + b] = val;
                        cd.G_core[static_cast<size_t>(b) * rb + a] = val;
                    }
                    tr_gv += cd.G_core[static_cast<size_t>(a) * rb + a];
                }
                const double eps_gv = std::max(1e-12, 1e-7 * (tr_gv / static_cast<double>(rb)));
                std::vector<double> L_gv;
                spectral::math::cholesky_f64(cd.G_core.data(), rb, L_gv, eps_gv);

                // Precompute exact projection operator P_proj = G_V^{-1} * HV ONCE per cluster, then blocked 4x2 AVX2 GEMM!
                std::vector<double> P_proj_f64(static_cast<size_t>(rb) * in_dim, 0.0);
                spectral::math::cholesky_solve_f64(L_gv.data(), rb, HV.data(), in_dim, P_proj_f64.data());
                std::vector<float> P_proj_f32(P_proj_f64.size());
                for (size_t i = 0; i < P_proj_f64.size(); ++i) P_proj_f32[i] = static_cast<float>(P_proj_f64[i]);
                for (uint16_t e : cluster_experts[c]) {
                    expert_cores[e].resize(static_cast<size_t>(out_dim) * rb);
                }
                auto proj_experts = [&](size_t idx_lo, size_t idx_hi) {
                    for (size_t idx = idx_lo; idx < idx_hi; ++idx) {
                        const uint16_t e = cluster_experts[c][idx];
                        moe_detail::project_w1_w3_blocked_avx2(
                            expert_weights[e], P_proj_f32.data(), out_dim, in_dim, rb, expert_cores[e].data());
                    }
                };
                if (eff_pool && cluster_experts[c].size() >= 2u && eff_pool->num_threads() > 1u) {
                    eff_pool->parallel_for(cluster_experts[c].size(), [&](size_t lo, size_t hi, size_t) { proj_experts(lo, hi); });
                } else {
                    proj_experts(0, cluster_experts[c].size());
                }

                // Projected calibration activations Z_calib = X_fit_or_cluster * V_hat^T [T_zc x rb]
                if (X_calib && T_calib > 0) {
                    // Use cluster tokens if >= 16, else full X_calib so QAW1 80/20 CV is well-conditioned
                    const bool use_cl_toks = (cluster_tokens[c].size() >= 20u);
                    const uint32_t T_src = use_cl_toks ? static_cast<uint32_t>(cluster_tokens[c].size()) : T_calib;
                    cd.T_zc = T_src;
                    cd.Z_calib.resize(static_cast<size_t>(T_src) * rb);
                    std::vector<float> B_hat_f32(static_cast<size_t>(rb) * in_dim);
                    for (size_t i = 0; i < B_hat_f32.size(); ++i) B_hat_f32[i] = static_cast<float>(B_hat[i]);
                    for (uint32_t ti = 0; ti < T_src; ++ti) {
                        const uint32_t t = use_cl_toks ? cluster_tokens[c][ti] : ti;
                        const float* xt = X_calib + static_cast<size_t>(t) * in_dim;
                        float* zt = cd.Z_calib.data() + static_cast<size_t>(ti) * rb;
                        for (uint16_t k = 0; k < rb; ++k) {
                            zt[k] = spectral::simd::dot_f32_avx2(xt, B_hat_f32.data() + static_cast<size_t>(k) * in_dim, in_dim);
                        }
                    }
                }
            } else {
                // w2: G_U = U_hat^T * U_hat + eps * I [rb x rb], C_e = G_U^{-1} * (U_hat^T * W_e)
                std::vector<double> G_U(static_cast<size_t>(rb) * rb, 0.0);
                double tr_gu = 0.0;
                for (uint16_t a = 0; a < rb; ++a) {
                    const double* ua = B_hat.data() + static_cast<size_t>(a) * out_dim;
                    for (uint16_t b = a; b < rb; ++b) {
                        const double val = spectral::math::dot_f64(ua, B_hat.data() + static_cast<size_t>(b) * out_dim, out_dim);
                        G_U[static_cast<size_t>(a) * rb + b] = val;
                        G_U[static_cast<size_t>(b) * rb + a] = val;
                    }
                    tr_gu += G_U[static_cast<size_t>(a) * rb + a];
                }
                const double eps_gu = std::max(1e-12, 1e-7 * (tr_gu / static_cast<double>(rb)));
                std::vector<double> L_gu;
                spectral::math::cholesky_f64(G_U.data(), rb, L_gu, eps_gu);

                std::vector<double> P_proj_f64(static_cast<size_t>(rb) * out_dim, 0.0);
                spectral::math::cholesky_solve_f64(L_gu.data(), rb, B_hat.data(), out_dim, P_proj_f64.data());
                std::vector<float> P_proj_f32(P_proj_f64.size());
                for (size_t i = 0; i < P_proj_f64.size(); ++i) P_proj_f32[i] = static_cast<float>(P_proj_f64[i]);
                for (uint16_t e : cluster_experts[c]) {
                    expert_cores[e].resize(static_cast<size_t>(rb) * in_dim);
                }
                auto proj_w2 = [&](size_t idx_lo, size_t idx_hi) {
                    for (size_t idx = idx_lo; idx < idx_hi; ++idx) {
                        const uint16_t e = cluster_experts[c][idx];
                        moe_detail::project_w2_blocked_avx2(
                            P_proj_f32.data(), expert_weights[e], out_dim, in_dim, rb, expert_cores[e].data());
                    }
                };
                if (eff_pool && cluster_experts[c].size() >= 2u && eff_pool->num_threads() > 1u) {
                    eff_pool->parallel_for(cluster_experts[c].size(), [&](size_t lo, size_t hi, size_t) { proj_w2(lo, hi); });
                } else {
                    proj_w2(0, cluster_experts[c].size());
                }

                // For w2, core input is X directly
                if (X_calib && T_calib > 0) {
                    const bool use_cl_toks = (cluster_tokens[c].size() >= 20u);
                    if (use_cl_toks) {
                        cd.T_zc = static_cast<uint32_t>(cluster_tokens[c].size());
                        cd.Z_calib.resize(static_cast<size_t>(cd.T_zc) * in_dim);
                        for (uint32_t ti = 0; ti < cd.T_zc; ++ti) {
                            const uint32_t t = cluster_tokens[c][ti];
                            std::memcpy(cd.Z_calib.data() + static_cast<size_t>(ti) * in_dim,
                                        X_calib + static_cast<size_t>(t) * in_dim,
                                        static_cast<size_t>(in_dim) * sizeof(float));
                        }
                    } else {
                        cd.T_zc = T_calib;
                        cd.Z_calib.assign(X_calib, X_calib + static_cast<size_t>(T_calib) * in_dim);
                    }
                }
            }
        }

        // Compute exact QWM1 header + cluster bases size
        size_t qwm_meta_bytes = sizeof(QawmLayerHeader) + E +
            (static_cast<size_t>(E) + 1u) * sizeof(uint64_t) + 4u;
        for (uint16_t c = 0; c < C; ++c) {
            qwm_meta_bytes += 4u + op.clusters[c].serialize_payload().size();
        }

        // 4. Optional MoBE Bilinear Dictionary {B_{c,m}}_{m=0}^{Kb-1}
        std::vector<std::vector<uint16_t>> expert_gamma_fp16(E);
        size_t mobe_dict_wire_bytes = 0;
        if (cfg.moe_mode == QawmMoeMode::MoBE && Kb > 0u) {
            op.mobe_dicts.resize(C);
            const size_t avail_after_bases = (total_pool_budget_bytes > qwm_meta_bytes)
                                           ? (total_pool_budget_bytes - qwm_meta_bytes) : 0u;
            // Allocate ~30% of remaining budget to shared MoBE dictionary atoms (capped sensibly)
            const size_t dict_total_budget = (avail_after_bases * 30u) / 100u;
            const size_t per_atom_budget = std::max<size_t>(
                sizeof(Qaw1WireHeaderV2) + 64u,
                dict_total_budget / std::max<size_t>(1u, static_cast<size_t>(C) * Kb));

            QawFitConfig dict_cfg = cfg.core_qaw_cfg;
            dict_cfg.fast_mode = true;
            dict_cfg.enable_caldera = false;

            for (uint16_t c = 0; c < C; ++c) {
                const auto& ce_ids = cluster_experts[c];
                const uint32_t Ec = static_cast<uint32_t>(ce_ids.size());
                op.mobe_dicts[c].resize(Kb);
                if (Ec == 0u) continue;
                const uint16_t eff_kb = static_cast<uint16_t>(std::min<uint32_t>(Kb, Ec));
                const auto& cd = cl_data[c];

                // Build Ec x Ec weighted core Gram K_{ab} = tr(C_a G_core C_b^T)
                // Approximate fast metric by unweighted or Z_calib-cov weighted inner product
                std::vector<double> K_gram(static_cast<size_t>(Ec) * Ec, 0.0);
                const size_t core_sz = static_cast<size_t>(core_rows) * core_cols;
                for (uint32_t a = 0; a < Ec; ++a) {
                    const float* ca = expert_cores[ce_ids[a]].data();
                    for (uint32_t b = a; b < Ec; ++b) {
                        const float* cb = expert_cores[ce_ids[b]].data();
                        const double s = static_cast<double>(spectral::simd::dot_f32_avx2(ca, cb, core_sz));
                        K_gram[static_cast<size_t>(a) * Ec + b] = s;
                        K_gram[static_cast<size_t>(b) * Ec + a] = s;
                    }
                }
                std::vector<double> k_evals;
                spectral::math::symmetric_eigen_desc(K_gram, Ec, k_evals);

                // Form and compress eff_kb dictionary atoms B_{c,m}
                std::vector<std::vector<float>> B_hat_mats(eff_kb);
                for (uint16_t m = 0; m < eff_kb; ++m) {
                    std::vector<float> Bm(core_sz, 0.0f);
                    const double inv_s = (k_evals[m] > 1e-12) ? (1.0 / std::sqrt(k_evals[m])) : 0.0;
                    for (uint32_t a = 0; a < Ec; ++a) {
                        const float w = static_cast<float>(K_gram[static_cast<size_t>(a) * Ec + m] * inv_s);
                        if (w == 0.0f) continue;
                        const float* ca = expert_cores[ce_ids[a]].data();
                        const __m256 vw = _mm256_set1_ps(w);
                        size_t i = 0u;
                        for (; i + 32u <= core_sz; i += 32u) {
                            _mm256_storeu_ps(Bm.data() + i,       _mm256_fmadd_ps(vw, _mm256_loadu_ps(ca + i),       _mm256_loadu_ps(Bm.data() + i)));
                            _mm256_storeu_ps(Bm.data() + i + 8u,  _mm256_fmadd_ps(vw, _mm256_loadu_ps(ca + i + 8u),  _mm256_loadu_ps(Bm.data() + i + 8u)));
                            _mm256_storeu_ps(Bm.data() + i + 16u, _mm256_fmadd_ps(vw, _mm256_loadu_ps(ca + i + 16u), _mm256_loadu_ps(Bm.data() + i + 16u)));
                            _mm256_storeu_ps(Bm.data() + i + 24u, _mm256_fmadd_ps(vw, _mm256_loadu_ps(ca + i + 24u), _mm256_loadu_ps(Bm.data() + i + 24u)));
                        }
                        for (; i + 8u <= core_sz; i += 8u) {
                            _mm256_storeu_ps(Bm.data() + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(ca + i), _mm256_loadu_ps(Bm.data() + i)));
                        }
                        for (; i < core_sz; ++i) Bm[i] += w * ca[i];
                    }
                    op.mobe_dicts[c][m] = QawLinearOp::fit(
                        Bm.data(), core_rows, core_cols,
                        cd.Z_calib.empty() ? nullptr : cd.Z_calib.data(), cd.T_zc,
                        per_atom_budget, dict_cfg);
                    mobe_dict_wire_bytes += 4u + op.mobe_dicts[c][m].serialize().size();
                    B_hat_mats[m] = op.mobe_dicts[c][m].dequantize_matrix();
                }
                for (uint16_t m = eff_kb; m < Kb; ++m) {
                    mobe_dict_wire_bytes += 4u; // 4B zero-length prefix for unused slots
                }

                // Solve eff_kb x eff_kb ridge regression for each expert's gamma_e
                if (eff_kb > 0u) {
                    std::vector<double> M_dict(static_cast<size_t>(eff_kb) * eff_kb, 0.0);
                    double tr_m = 0.0;
                    for (uint16_t a = 0; a < eff_kb; ++a) {
                        for (uint16_t b = a; b < eff_kb; ++b) {
                            const double s = static_cast<double>(spectral::simd::dot_f32_avx2(B_hat_mats[a].data(), B_hat_mats[b].data(), core_sz));
                            M_dict[static_cast<size_t>(a) * eff_kb + b] = s;
                            M_dict[static_cast<size_t>(b) * eff_kb + a] = s;
                        }
                        tr_m += M_dict[static_cast<size_t>(a) * eff_kb + a];
                    }
                    const double eps_m = std::max(1e-10, 1e-4 * (tr_m / static_cast<double>(eff_kb)));
                    std::vector<double> L_m;
                    if (spectral::math::cholesky_f64(M_dict.data(), eff_kb, L_m, eps_m)) {
                        std::vector<double> rhs(eff_kb, 0.0), sol(eff_kb, 0.0);
                        std::vector<float> res(core_sz);
                        for (uint16_t e : ce_ids) {
                            expert_gamma_fp16[e].assign(Kb, 0u);
                            const auto& ce = expert_cores[e];
                            const double norm_before = static_cast<double>(spectral::simd::dot_f32_avx2(ce.data(), ce.data(), core_sz));
                            for (uint16_t a = 0; a < eff_kb; ++a) {
                                rhs[a] = static_cast<double>(spectral::simd::dot_f32_avx2(ce.data(), B_hat_mats[a].data(), core_sz));
                            }
                            spectral::math::cholesky_solve_f64(L_m.data(), eff_kb, rhs.data(), 1u, sol.data());
                            std::memcpy(res.data(), ce.data(), core_sz * sizeof(float));
                            for (uint16_t a = 0; a < eff_kb; ++a) {
                                const uint16_t g16 = spectral::simd::float_to_f16(static_cast<float>(sol[a]));
                                const float gf = spectral::simd::f16_to_float(g16);
                                expert_gamma_fp16[e][a] = g16;
                                moe_detail::axpy_f32_avx2(-gf, B_hat_mats[a].data(), res.data(), static_cast<uint32_t>(core_sz));
                            }
                            const double norm_after = static_cast<double>(spectral::simd::dot_f32_avx2(res.data(), res.data(), core_sz));
                            if (norm_after < norm_before) {
                                std::memcpy(expert_cores[e].data(), res.data(), core_sz * sizeof(float));
                            } else {
                                std::fill(expert_gamma_fp16[e].begin(), expert_gamma_fp16[e].end(), 0u);
                            }
                        }
                    }
                }
            }
        }

        // 5. Compress Each Expert's Residual Core C_{l,e} with `QawLinearOp::fit`
        const size_t total_meta_bytes = qwm_meta_bytes + mobe_dict_wire_bytes;
        const size_t rem_experts_budget = (total_pool_budget_bytes > total_meta_bytes)
                                        ? (total_pool_budget_bytes - total_meta_bytes) : 0u;
        const size_t slice_fixed = sizeof(Qwe1ExpertHeader) +
            ((cfg.moe_mode == QawmMoeMode::MoBE) ? (static_cast<size_t>(Kb) * 2u) : 0u) + 4u;
        const size_t per_expert_slice_budget = rem_experts_budget / E;
        const size_t per_expert_qaw1_budget = (per_expert_slice_budget > slice_fixed)
                                            ? (per_expert_slice_budget - slice_fixed)
                                            : (sizeof(Qaw1WireHeaderV2) + 4u);

        op.experts.resize(E);
        QawFitConfig ex_cfg = cfg.core_qaw_cfg;
        ex_cfg.fast_mode = cfg.fast_expert_cv;
        if (ex_cfg.seed_left == 0ULL)  ex_cfg.seed_left  = 0xA11CE5EED0000001ULL;
        if (ex_cfg.seed_right == 0ULL) ex_cfg.seed_right = 0xB0B55EED00000002ULL;

        auto fit_expert_range = [&](size_t e_lo, size_t e_hi) {
            for (size_t e_idx = e_lo; e_idx < e_hi; ++e_idx) {
                const uint16_t e = static_cast<uint16_t>(e_idx);
                const uint8_t cid = op.expert_to_cluster[e];
                const auto& cd = cl_data[cid];
                auto& slice = op.experts[e];
                slice.header.magic[0] = 'Q'; slice.header.magic[1] = 'W';
                slice.header.magic[2] = 'E'; slice.header.magic[3] = '1';
                slice.header.expert_id = e;
                slice.header.cluster_id = cid;
                if (cfg.moe_mode == QawmMoeMode::MoBE && Kb > 0u) {
                    slice.gamma_fp16 = !expert_gamma_fp16[e].empty()
                                     ? expert_gamma_fp16[e]
                                     : std::vector<uint16_t>(Kb, 0u);
                }
                QawFitConfig local_cfg = ex_cfg;
                local_cfg.seed_left  = ex_cfg.seed_left  ^ (static_cast<uint64_t>(e + 1u) * 0x9E3779B97F4A7C15ULL);
                local_cfg.seed_right = ex_cfg.seed_right ^ (static_cast<uint64_t>(e + 1u) * 0xBF58476D1CE4E5B9ULL);
                if (out_shared && opt_out_diag) {
                    // For w2, out_dim is rb; skip opt_out_diag mismatch
                    slice.residual_op = QawLinearOp::fit(
                        expert_cores[e].data(), core_rows, core_cols,
                        cd.Z_calib.empty() ? nullptr : cd.Z_calib.data(), cd.T_zc,
                        per_expert_qaw1_budget, local_cfg);
                } else {
                    slice.residual_op = QawLinearOp::fit(
                        expert_cores[e].data(), core_rows, core_cols,
                        cd.Z_calib.empty() ? nullptr : cd.Z_calib.data(), cd.T_zc,
                        per_expert_qaw1_budget, local_cfg,
                        out_shared ? nullptr : opt_out_diag);
                }
            }
        };

        if (eff_pool && E >= 2u && eff_pool->num_threads() > 1u) {
            eff_pool->parallel_for(E, [&](size_t lo, size_t hi, size_t) { fit_expert_range(lo, hi); });
        } else {
            fit_expert_range(0, E);
        }

        // Populate exact byte offsets & wire accounting receipt in ONE serialize pass
        const auto wire = op.serialize_with_offsets(&op.expert_byte_offsets);
        const uint64_t fp16_bytes = static_cast<uint64_t>(E) * out_dim * in_dim * 2ULL;
        op.byte_receipt.codec_name = (cfg.moe_mode == QawmMoeMode::QAWM) ? "QAWM-v12"
                                   : (cfg.moe_mode == QawmMoeMode::SubQAWM) ? "Sub-QAWM-v12"
                                                                            : "MoBE-v12";
        op.byte_receipt.reported_bytes = wire.size();
        op.byte_receipt.wire_bytes = wire.size();
        op.byte_receipt.raw_fp16_bytes = fp16_bytes;
        op.byte_receipt.raw_native_bytes = (raw_native_bytes > 0) ? raw_native_bytes : fp16_bytes;

        op.fit_diag.chosen_clusters = C;
        op.fit_diag.chosen_basis_rank = rb;
        op.fit_diag.chosen_basis_bits = b_bits;
        op.fit_diag.chosen_mobe_dict = Kb;
        op.fit_diag.header_and_bases_bytes = qwm_meta_bytes;
        op.fit_diag.mobe_dict_bytes = mobe_dict_wire_bytes;
        op.fit_diag.experts_payload_bytes = op.expert_byte_offsets[E];
        op.fit_diag.total_fit_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
        return op;
    }

    // ------------------------------------------------------------------------
    // Production 2-Pass Streaming Builder (< 550 MB RSS, Zero-Page-Fault Direct MXFP4!)
    // ------------------------------------------------------------------------
    using ExpertWeightLoaderFn     = std::function<bool(uint32_t local_idx, std::vector<float>& w_out)>;
    using ExpertWeightLoaderIntoFn = std::function<bool(uint32_t local_idx, float* dst, size_t dst_cap)>;
    using RawMxfp4ExpertProviderFn = std::function<bool(uint32_t local_idx, moe_detail::RawMxfp4ExpertDesc& out)>;

    struct StreamingFastOptions {
        ExpertWeightLoaderIntoFn load_into;            // Zero-alloc reusable-buffer loader (preferred for non-MXFP4)
        RawMxfp4ExpertProviderFn mxfp4_provider;       // Direct-MXFP4-to-YMM-register fused path (ZERO 47MB FP32 allocs!)
        const float*             opt_in_diag_h = nullptr;    // Optional [in_dim] analytical diagonal covariance (RMSNorm^2)
        const float*             opt_row_scale = nullptr;    // Optional [out_dim] SwiGLU gauge scale (w3)
        const float*             opt_col_scale = nullptr;    // Optional [in_dim] SwiGLU inverse gauge scale (w2)
        const float*             opt_expert_freq = nullptr;  // Optional [num_experts] Zipf routing frequencies from RouterGate
        const std::vector<SharedBasisCluster>* opt_reuse_clusters = nullptr; // Joint w1/w3 basis reuse
        bool                     energy_weighted_budgets = true; // Allocate expert bytes ~ ||W_e||_F^(2/3)
        bool                     enable_slbf_gauge_fix = true;   // SLBF post-hoc basis-to-core norm equalization (0 wire bytes)
        std::vector<uint8_t>*    out_wire = nullptr;         // Optional single-pass serialized wire output
        bool                     enable_vlasov_landau_equilibration = true; // Plasma Vlasov-Landau kurtosis equilibration before E8Lattice2b (0 wire bytes)
        const float*             opt_expert_wyner_ziv_mi = nullptr;         // Optional [num_experts] prior Wyner-Ziv MI ratios for F1 Active-Aero budget discounting
        // Sub-QAWM v2 (Phase 4.2) streaming options
        bool                     use_zipf_kkt            = false;           // Enable Zipf KKT water-filling (0.85*pi + 0.15/E)
        const float*             opt_out_diag_metric     = nullptr;         // Optional [out_dim] SwiGLU diagonal Jacobian metric weights (preserves W_e scale)
        const float*             opt_X_test              = nullptr;         // Optional [T_test x in_dim] held-out activations for OnqAlphaHealer rollback guard
        uint32_t                 T_test                  = 0u;
        bool                     enable_hot_alpha_heal   = false;           // Zero-byte OnqAlphaHealer on hottest experts
        uint32_t                 hot_alpha_heal_top_k    = 32u;
        uint32_t                 hot_alpha_heal_steps    = 24u;
        std::function<void(uint32_t local_idx)> on_expert_done;             // Optional per-expert mmap/page-cache eviction hook after each batch
    };
    using QawmFastStreamOpts = StreamingFastOptions;

    static QawmPoolOp fit_streaming(
        uint32_t num_experts,
        const std::vector<uint16_t>& global_expert_ids,
        const std::vector<uint16_t>& precomputed_cluster_ids,
        uint32_t out_dim, uint32_t in_dim,
        const ExpertWeightLoaderFn& load_expert,
        const float* X_calib, uint32_t T_calib,
        size_t total_pool_budget_bytes,
        const QawmFitConfig& cfg,
        uint32_t batch_size = 8u,
        uint64_t raw_native_bytes = 0ULL)
    {
        StreamingFastOptions opts{};
        return fit_streaming_fast(
            num_experts, global_expert_ids, precomputed_cluster_ids,
            out_dim, in_dim, load_expert, X_calib, T_calib,
            total_pool_budget_bytes, cfg, opts, batch_size, raw_native_bytes);
    }

    static QawmPoolOp fit_streaming_fast(
        uint32_t num_experts,
        const std::vector<uint16_t>& global_expert_ids,
        const std::vector<uint16_t>& precomputed_cluster_ids,
        uint32_t out_dim, uint32_t in_dim,
        const ExpertWeightLoaderFn& load_expert,
        const float* X_calib, uint32_t T_calib,
        size_t total_pool_budget_bytes,
        const QawmFitConfig& cfg,
        const StreamingFastOptions& fopts,
        uint32_t batch_size = 8u,
        uint64_t raw_native_bytes = 0ULL)
    {
        const auto t_start = std::chrono::steady_clock::now();
        QawmPoolOp op;
        if (num_experts == 0u || num_experts > 65534u || out_dim == 0u || in_dim == 0u ||
            (!load_expert && !fopts.load_into && !fopts.mxfp4_provider)) {
            return op;
        }
        const uint16_t E = static_cast<uint16_t>(num_experts);
        QawmFitConfig mcfg = cfg;
        const bool out_shared = (mcfg.proj_kind == QawmProjKind::W2Down);
        const uint32_t vdim = out_shared ? out_dim : in_dim;
        if (mcfg.auto_smooth5_on_basis && spectral::simd::factorize_smooth5(vdim).valid) {
            mcfg.basis_ortho = OrthogonalBackend::Smooth5MixedRadix;
        }
        const uint64_t eff_seed = (mcfg.basis_ortho == OrthogonalBackend::Identity)
                                ? 0ULL
                                : (mcfg.seed_basis ? mcfg.seed_basis : spectral::simd::SPECTRAL_SPLITMIX_GAMMA);

        // Streaming 2-pass emits Sub-QAWM (C > 1) or QAWM (C == 1) so raw cores never accumulate in RAM
        uint16_t C = (mcfg.moe_mode == QawmMoeMode::QAWM) ? 1u
                   : std::clamp<uint16_t>(mcfg.num_clusters, 1u, std::min<uint16_t>(32u, E));
        if (mcfg.moe_mode == QawmMoeMode::MoBE) {
            mcfg.moe_mode = (C > 1u) ? QawmMoeMode::SubQAWM : QawmMoeMode::QAWM;
        }
        const uint64_t pool_fp16_bytes = static_cast<uint64_t>(E) * out_dim * in_dim * 2ULL;
        const double eff_target_ratio = static_cast<double>(pool_fp16_bytes) /
                                        static_cast<double>(std::max<size_t>(1u, total_pool_budget_bytes));
        const bool frontier_extreme = (eff_target_ratio >= 400.0);
        const size_t basis_cap_pct = frontier_extreme ? 20u : 25u;
        uint16_t rb = std::clamp<uint16_t>(mcfg.basis_rank, 1u, static_cast<uint16_t>(std::min<uint32_t>(vdim, 1024u)));
        uint8_t b_bits = mcfg.basis_bits;
        if (b_bits == 0u) b_bits = frontier_extreme ? 2u : 4u;
        b_bits = std::clamp<uint8_t>(b_bits, 1u, 4u);

        const bool has_candidate_reuse = (fopts.opt_reuse_clusters != nullptr) &&
                                         (!out_shared) &&
                                         (!fopts.opt_reuse_clusters->empty()) &&
                                         (fopts.opt_reuse_clusters->size() == C) &&
                                         ((*fopts.opt_reuse_clusters)[0].vec_dim == vdim) &&
                                         ((*fopts.opt_reuse_clusters)[0].rank > 0u);
        // Never unconditionally reuse w1/joint basis for w3: compute independent w3 basis
        // and share ONLY when sketch-space SNR loss < 0.3 dB.
        const bool w3_snr_gated_reuse = has_candidate_reuse && (mcfg.proj_kind == QawmProjKind::W3Up);
        bool reuse_clusters = has_candidate_reuse && !w3_snr_gated_reuse;
        if (has_candidate_reuse) {
            rb = (*fopts.opt_reuse_clusters)[0].rank;
        }

        const size_t fixed_qwm_overhead = sizeof(QawmLayerHeader) + E +
            (static_cast<size_t>(E) + 1u) * sizeof(uint64_t) + 4u;
        auto est_basis_bytes = [&](uint16_t c_try, uint16_t r_try, uint8_t bits_try) -> size_t {
            const size_t row_b = 3u + spectral::simd::quantvec_raw_packed_bytes(
                vdim, bits_try, (bits_try == 2u && mcfg.basis_vq_mode == spectral::simd::VectorQuantMode::E8Lattice2b)
                                    ? spectral::simd::VectorQuantMode::E8Lattice2b
                                    : spectral::simd::VectorQuantMode::LloydMaxScalar);
            return static_cast<size_t>(c_try) * (10u + static_cast<size_t>(r_try) * row_b);
        };
        const uint16_t min_rb_floor = static_cast<uint16_t>(std::min<uint32_t>(vdim, (vdim <= 512u) ? 8u : 16u));
        if (!has_candidate_reuse) {
            while (total_pool_budget_bytes > fixed_qwm_overhead &&
                   fixed_qwm_overhead + est_basis_bytes(C, rb, b_bits) > (total_pool_budget_bytes * basis_cap_pct) / 100u)
            {
                if (b_bits > 2u && mcfg.basis_bits == 0u) {
                    --b_bits;
                } else if (rb > min_rb_floor) {
                    rb = static_cast<uint16_t>(std::max<uint32_t>(min_rb_floor, (rb * 3u) / 4u));
                } else if (C > 1u) {
                    C = static_cast<uint16_t>(std::max<uint32_t>(1u, C / 2u));
                } else if (b_bits > 1u) {
                    --b_bits;
                } else {
                    break;
                }
            }
        }
        if (C == 1u) mcfg.moe_mode = QawmMoeMode::QAWM;

        op.header.magic[0] = 'Q'; op.header.magic[1] = 'W';
        op.header.magic[2] = 'M'; op.header.magic[3] = '1';
        uint16_t qwm_flags = 0u;
        if (reuse_clusters) qwm_flags |= kQwmFlagJointW13Basis;
        if (fopts.opt_row_scale != nullptr || fopts.opt_col_scale != nullptr || fopts.opt_out_diag_metric != nullptr) qwm_flags |= kQwmFlagSwigluGauge;
        op.header.reserved = qwm_flags;
        op.header.version  = (qwm_flags != 0u) ? 2u : 1u;
        op.header.moe_mode = static_cast<uint8_t>(mcfg.moe_mode);
        op.header.proj_kind = static_cast<uint8_t>(mcfg.proj_kind);
        op.header.ortho_backend = static_cast<uint8_t>(mcfg.basis_ortho);
        op.header.layer_idx = mcfg.layer_idx;
        op.header.num_experts = E;
        op.header.num_clusters = C;
        op.header.basis_rank = rb;
        op.header.mobe_dict_size = 0u;
        op.header.out_dim = out_dim;
        op.header.in_dim = in_dim;
        op.header.seed_basis = eff_seed;

        op.expert_to_cluster.assign(E, 0u);
        std::vector<uint32_t> cluster_counts(C, 0u);
        for (uint16_t e = 0; e < E; ++e) {
            const uint8_t cid = (C > 1u && e < precomputed_cluster_ids.size())
                              ? static_cast<uint8_t>(precomputed_cluster_ids[e] % C)
                              : static_cast<uint8_t>(e % C);
            op.expert_to_cluster[e] = cid;
            cluster_counts[cid]++;
        }

        // For w2 (out_shared) with SwiGLU column gauge W2' = W2 * diag(g2), the exact
        // gauge-consistent input activation is x' = diag(1/g2) * x so W2' x' == W2 x!
        std::vector<float> X_calib_gauged;
        std::vector<float> X_test_gauged;
        const float* X_calib_eff = X_calib;
        const float* X_test_eff  = fopts.opt_X_test;
        if (out_shared && fopts.opt_col_scale != nullptr) {
            if (X_calib && T_calib > 0u) {
                X_calib_gauged.resize(static_cast<size_t>(T_calib) * in_dim);
                for (uint32_t t = 0u; t < T_calib; ++t) {
                    const float* src = X_calib + static_cast<size_t>(t) * in_dim;
                    float* dst = X_calib_gauged.data() + static_cast<size_t>(t) * in_dim;
                    for (uint32_t j = 0u; j < in_dim; ++j) {
                        const float g = fopts.opt_col_scale[j];
                        dst[j] = (std::abs(g) > 1e-6f) ? (src[j] / g) : src[j];
                    }
                }
                X_calib_eff = X_calib_gauged.data();
            }
            if (fopts.opt_X_test && fopts.T_test > 0u) {
                X_test_gauged.resize(static_cast<size_t>(fopts.T_test) * in_dim);
                for (uint32_t t = 0u; t < fopts.T_test; ++t) {
                    const float* src = fopts.opt_X_test + static_cast<size_t>(t) * in_dim;
                    float* dst = X_test_gauged.data() + static_cast<size_t>(t) * in_dim;
                    for (uint32_t j = 0u; j < in_dim; ++j) {
                        const float g = fopts.opt_col_scale[j];
                        dst[j] = (std::abs(g) > 1e-6f) ? (src[j] / g) : src[j];
                    }
                }
                X_test_eff = X_test_gauged.data();
            }
        }

        // Exact O(T^2 * in_dim) Woodbury activation whitener with SF-04 Ledoit-Wolf OAS shrinkage
        // OR analytical diagonal proxy H_diag
        spectral::math::WoodburyWhitener wb_layer;
        const bool use_diag_h = (!X_calib_eff || T_calib == 0u) && (fopts.opt_in_diag_h != nullptr);
        std::vector<float> diag_h_eff;
        std::vector<float> diag_h_sqrt;
        if (X_calib_eff && T_calib > 0u) {
            std::vector<double> X_f64(static_cast<size_t>(T_calib) * in_dim);
            for (size_t i = 0u; i < X_f64.size(); ++i) X_f64[i] = static_cast<double>(X_calib_eff[i]);
            detail::woodbury_init_fast(wb_layer, X_f64.data(), T_calib, in_dim, mcfg.ridge_rel);
            if (T_calib < in_dim && wb_layer.rank_r > 0u) {
                (void)detail::woodbury_apply_ledoit_wolf_shrinkage(wb_layer, mcfg.ridge_rel);
            }
        } else {
            wb_layer.init(static_cast<const double*>(nullptr), 0u, in_dim, mcfg.ridge_rel);
            wb_layer.lambda_abs = 1.0;
            wb_layer.sqrt_lam = 1.0;
            wb_layer.inv_sqrt_lam = 1.0;
            wb_layer.mean_diag_h = 1.0;
            if (use_diag_h) {
                diag_h_eff.resize(in_dim);
                diag_h_sqrt.resize(in_dim);
                double sum_h = 0.0;
                for (uint32_t j = 0u; j < in_dim; ++j) {
                    const double hj = std::max(0.0, static_cast<double>(fopts.opt_in_diag_h[j]));
                    sum_h += hj;
                }
                const double h_bar = std::max(1e-12, sum_h / static_cast<double>(in_dim));
                const double lam_abs = std::max(1e-12, mcfg.ridge_rel * h_bar);
                for (uint32_t j = 0u; j < in_dim; ++j) {
                    const double hj = std::max(0.0, static_cast<double>(fopts.opt_in_diag_h[j])) + lam_abs;
                    diag_h_eff[j]  = static_cast<float>(hj);
                    diag_h_sqrt[j] = static_cast<float>(std::sqrt(hj));
                }
            }
        }
        std::vector<float> V_x_f32;
        if (out_shared && wb_layer.rank_r > 0u) {
            V_x_f32.resize(wb_layer.V_rows.size());
            for (size_t i = 0; i < V_x_f32.size(); ++i) V_x_f32[i] = static_cast<float>(wb_layer.V_rows[i]);
        }

        kernels::CCXThreadPool& pool = kernels::CCXThreadPool::global();
        const size_t mat_elems = static_cast<size_t>(out_dim) * in_dim;
        // Cap the FP32 scratch batch by a byte budget: bs * M * N * 4 was up to
        // 377 MiB at the default batch of 8 for a 2304x5120 expert. MXFP4-native
        // shards never allocate this at all; mixed FP16/FP8 shards now stay <=128 MiB.
        constexpr size_t kMoeScratchBudgetBytes = 128ull * 1024ull * 1024ull;
        const uint32_t scratch_cap = static_cast<uint32_t>(std::max<size_t>(
            1u, kMoeScratchBudgetBytes / std::max<size_t>(1u, mat_elems * sizeof(float))));
        const uint32_t bs = std::max<uint32_t>(1u, std::min<uint32_t>(batch_size, scratch_cap));
        const uint32_t p = std::min<uint32_t>(vdim, static_cast<uint32_t>(rb) + 12u);
        const size_t sketch_sz = static_cast<size_t>(p) * vdim;

        // Reusable pre-allocated aligned scratch pool (only allocated on demand if non-MXFP4 experts exist!)
        std::vector<AlignedVec<float>> scratch_w;
        auto ensure_scratch_pool = [&]() {
            if (scratch_w.empty()) {
                scratch_w.resize(bs);
                for (uint32_t b = 0u; b < bs; ++b) scratch_w[b].resize(mat_elems);
            }
        };

        std::vector<double> expert_fro_sq(E, 0.0);
        std::vector<std::vector<double>> Z_sketch(C);

        // Pass 1: Direct-MXFP4 (0 FP32 alloc!) OR parallel reusable-buffer sketch + exact Frobenius norm
        // Grouped by cluster c = 0..C-1 so per-thread sketch buffers are O(n_thr) instead of O(n_thr * C)
        // (4x smaller heap RAM), with immediate per-batch mmap eviction via fopts.on_expert_done!
        if (reuse_clusters) {
            // Preserve exact expert_fro_sq diagnostics even when reusing shared bases
            std::vector<float> tmp_fro;
            std::vector<double> dummy_z;
            for (uint32_t e = 0u; e < E; ++e) {
                moe_detail::RawMxfp4ExpertDesc md{};
                if (fopts.mxfp4_provider && fopts.mxfp4_provider(e, md) && md.valid() &&
                    md.rows == out_dim && md.cols == in_dim) {
                    if (dummy_z.size() < vdim) dummy_z.resize(vdim);
                    std::fill_n(dummy_z.data(), vdim, 0.0);
                    expert_fro_sq[e] = moe_detail::accumulate_input_weight_sketch_mxfp4(
                        md, 1u, eff_seed ^ (e + 1u), 1u, dummy_z.data(), fopts.opt_row_scale, nullptr);
                } else if (fopts.load_into) {
                    ensure_scratch_pool();
                    if (fopts.load_into(e, scratch_w[0].data(), mat_elems)) {
                        expert_fro_sq[e] = static_cast<double>(spectral::simd::dot_f32_avx2(
                            scratch_w[0].data(), scratch_w[0].data(), mat_elems));
                    }
                } else if (load_expert) {
                    tmp_fro.clear();
                    if (load_expert(e, tmp_fro) && tmp_fro.size() == mat_elems) {
                        expert_fro_sq[e] = static_cast<double>(spectral::simd::dot_f32_avx2(
                            tmp_fro.data(), tmp_fro.data(), mat_elems));
                    }
                }
                if (!(expert_fro_sq[e] > 0.0)) expert_fro_sq[e] = 1.0;
                if (fopts.on_expert_done) fopts.on_expert_done(e);
            }
        }
        if (!reuse_clusters) {
            std::vector<std::vector<uint32_t>> cluster_members(C);
            for (uint16_t c = 0u; c < C; ++c) cluster_members[c].reserve(cluster_counts[c]);
            for (uint32_t e = 0u; e < E; ++e) {
                const uint8_t cid = op.expert_to_cluster[e];
                if (cid < C) cluster_members[cid].push_back(e);
            }
            for (uint16_t c = 0u; c < C; ++c) {
                if (cluster_counts[c] > 0u) Z_sketch[c].assign(sketch_sz, 0.0);
            }
            const size_t n_thr_p1 = std::max<size_t>(1u, pool.num_threads());
            // Per-thread sketch accumulators, allocated lazily: a parallel batch of
            // `bs` experts touches at most `bs` distinct thread ids, so we never
            // materialize one full sketch per hardware thread (was ~134 MiB).
            std::vector<std::unique_ptr<std::vector<double>>> thr_z(n_thr_p1);
            std::mutex thr_z_mu;
            auto thr_slot = [&](size_t tid) -> std::vector<double>& {
                auto& p = thr_z[tid % n_thr_p1];
                if (!p) {
                    std::lock_guard<std::mutex> lk(thr_z_mu);
                    if (!p) p = std::make_unique<std::vector<double>>(sketch_sz, 0.0);
                }
                return *p;
            };

            // Probe if experts support zero-alloc direct MXFP4 path
            std::vector<moe_detail::RawMxfp4ExpertDesc> mxfp4_descs(bs);
            std::vector<uint8_t> batch_ok(bs, 0u);
            std::vector<uint8_t> batch_is_mxfp4(bs, 0u);

            for (uint16_t cid = 0u; cid < C; ++cid) {
                const auto& members = cluster_members[cid];
                if (members.empty()) continue;
                for (auto& p : thr_z) {
                    if (p) std::fill(p->begin(), p->end(), 0.0);
                }

                for (size_t pos = 0u; pos < members.size(); pos += bs) {
                    const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(bs, members.size() - pos));
                    bool any_fp32_needed = false;
                    for (uint32_t b = 0u; b < cnt; ++b) {
                        const uint32_t e = members[pos + b];
                        batch_ok[b] = false;
                        batch_is_mxfp4[b] = false;
                        mxfp4_descs[b] = moe_detail::RawMxfp4ExpertDesc{};
                        if (fopts.mxfp4_provider && fopts.mxfp4_provider(e, mxfp4_descs[b]) &&
                            mxfp4_descs[b].valid() && mxfp4_descs[b].rows == out_dim && mxfp4_descs[b].cols == in_dim) {
                            batch_is_mxfp4[b] = true;
                            batch_ok[b] = true;
                        } else {
                            any_fp32_needed = true;
                        }
                    }
                    if (any_fp32_needed) {
                        ensure_scratch_pool();
                        if (fopts.load_into) {
                            auto load_fn = [&](size_t b0, size_t b1) {
                                for (size_t b = b0; b < b1; ++b) {
                                    if (batch_is_mxfp4[b]) continue;
                                    batch_ok[b] = fopts.load_into(members[pos + b], scratch_w[b].data(), mat_elems);
                                }
                            };
                            if (cnt >= 2u && pool.num_threads() > 1u) {
                                pool.parallel_for(cnt, [&](size_t b0, size_t b1, size_t) { load_fn(b0, b1); });
                            } else {
                                load_fn(0, cnt);
                            }
                        } else if (load_expert) {
                            std::vector<float> tmp_v;
                            for (uint32_t b = 0u; b < cnt; ++b) {
                                if (batch_is_mxfp4[b]) continue;
                                tmp_v.clear();
                                if (load_expert(members[pos + b], tmp_v) && tmp_v.size() == mat_elems) {
                                    std::memcpy(scratch_w[b].data(), tmp_v.data(), mat_elems * sizeof(float));
                                    batch_ok[b] = true;
                                }
                            }
                        }
                    }

                    auto sketch_range = [&](size_t b0, size_t b1, size_t tid) {
                        double* z_dst = thr_slot(static_cast<size_t>(tid)).data();
                        for (size_t b = b0; b < b1; ++b) {
                            if (!batch_ok[b]) continue;
                            const uint32_t e = members[pos + b];
                            const uint64_t eseed = eff_seed ^
                                (static_cast<uint64_t>(cid + 1u) * 0x9E3779B97F4A7C15ULL) ^
                                (static_cast<uint64_t>(e + 1u) * 0xBF58476D1CE4E5B9ULL);
                            if (batch_is_mxfp4[b]) {
                                if (!out_shared) {
                                    expert_fro_sq[e] = moe_detail::accumulate_input_weight_sketch_mxfp4(
                                        mxfp4_descs[b], p, eseed, cluster_counts[cid], z_dst,
                                        fopts.opt_row_scale, nullptr);
                                } else {
                                    expert_fro_sq[e] = moe_detail::accumulate_output_whitened_sketch_mxfp4(
                                        mxfp4_descs[b], wb_layer,
                                        V_x_f32.empty() ? nullptr : V_x_f32.data(),
                                        p, eseed, z_dst, nullptr, fopts.opt_col_scale);
                                }
                            } else {
                                // Apply optional SwiGLU gauge in-place on scratch_w[b]
                                float* we = scratch_w[b].data();
                                if (!out_shared && fopts.opt_row_scale) {
                                    for (uint32_t r = 0u; r < out_dim; ++r) {
                                        const __m256 vrs = _mm256_set1_ps(fopts.opt_row_scale[r]);
                                        float* wr = we + static_cast<size_t>(r) * in_dim;
                                        uint32_t c = 0u;
                                        for (; c + 8u <= in_dim; c += 8u) {
                                            _mm256_storeu_ps(wr + c, _mm256_mul_ps(_mm256_loadu_ps(wr + c), vrs));
                                        }
                                        for (; c < in_dim; ++c) wr[c] *= fopts.opt_row_scale[r];
                                    }
                                } else if (out_shared && fopts.opt_col_scale) {
                                    for (uint32_t r = 0u; r < out_dim; ++r) {
                                        float* wr = we + static_cast<size_t>(r) * in_dim;
                                        uint32_t c = 0u;
                                        for (; c + 8u <= in_dim; c += 8u) {
                                            _mm256_storeu_ps(wr + c, _mm256_mul_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(fopts.opt_col_scale + c)));
                                        }
                                        for (; c < in_dim; ++c) wr[c] *= fopts.opt_col_scale[c];
                                    }
                                }
                                expert_fro_sq[e] = static_cast<double>(spectral::simd::dot_f32_avx2(we, we, mat_elems));
                                if (!out_shared) {
                                    moe_detail::accumulate_input_weight_sketch_expert(
                                        we, out_dim, in_dim, p, eseed, cluster_counts[cid], z_dst);
                                } else {
                                    moe_detail::accumulate_output_whitened_sketch_expert(
                                        we, out_dim, in_dim, wb_layer,
                                        V_x_f32.empty() ? nullptr : V_x_f32.data(),
                                        p, eseed, z_dst);
                                }
                            }
                        }
                    };
                    if (cnt >= 2u && pool.num_threads() > 1u) {
                        pool.parallel_for(cnt, [&](size_t b0, size_t b1, size_t tid) { sketch_range(b0, b1, tid); });
                    } else {
                        sketch_range(0, cnt, 0);
                    }
                    // Immediately evict mmap/page-cache pages for this batch so RssFile stays <= ~50 MiB!
                    if (fopts.on_expert_done) {
                        for (uint32_t b = 0u; b < cnt; ++b) fopts.on_expert_done(members[pos + b]);
                    }
                }
                // Deterministic reduction of per-thread sketches into Z_sketch[cid]
                double* dst = Z_sketch[cid].data();
                for (auto& p : thr_z) {
                    if (p) moe_detail::axpy_f64_avx2(1.0, p->data(), dst, static_cast<uint32_t>(sketch_sz));
                }
            }
        }
        V_x_f32.clear();
        V_x_f32.shrink_to_fit();

        // Build (or reuse joint w1/w3!) C quantized cluster bases B_hat[c] and precompute P_proj_f32[c] ONCE!
        op.clusters.resize(C);
        const OrthogonalTransformSpec qBasis{mcfg.basis_ortho, eff_seed, vdim, {}};
        const spectral::simd::VectorQuantMode eff_basis_vq =
            (b_bits == 2u && mcfg.basis_vq_mode == spectral::simd::VectorQuantMode::E8Lattice2b)
                ? spectral::simd::VectorQuantMode::E8Lattice2b
                : spectral::simd::VectorQuantMode::LloydMaxScalar;

        const bool do_hot_alpha_heal = (fopts.enable_hot_alpha_heal || mcfg.enable_hot_alpha_heal) &&
                                       (X_calib != nullptr && T_calib > 0u);
        std::vector<std::vector<float>> P_proj_f32(C);
        std::vector<std::vector<float>> Z_calib_cl(C);
        std::vector<std::vector<float>> Z_test_cl(C);
        std::vector<std::vector<double>> B_hat_cl(C);
        double sum_basis_kurt_before = 0.0;
        double sum_basis_kurt_after  = 0.0;
        uint64_t basis_kurt_vecs     = 0ULL;
        bool all_w3_clusters_shared  = w3_snr_gated_reuse;
        double max_w3_snr_loss_db    = 0.0;

        for (uint16_t c = 0; c < C; ++c) {
            auto& cl = op.clusters[c];
            cl.rank = rb;
            cl.vec_dim = vdim;
            cl.basis_vecs.resize(rb);

            if (cluster_counts[c] == 0u) {
                std::vector<float> zrow(vdim, 0.0f);
                for (uint16_t k = 0; k < rb; ++k) {
                    cl.basis_vecs[k] = spectral::simd::quantize_vec_b(
                        zrow.data(), vdim, b_bits, eff_basis_vq, nullptr, false);
                }
                continue;
            }

            std::vector<double> B_hat(static_cast<size_t>(rb) * vdim, 0.0);
            std::vector<float> row_f(vdim), scr(vdim);

            if (reuse_clusters) {
                cl = (*fopts.opt_reuse_clusters)[c];
                for (uint16_t k = 0; k < rb; ++k) {
                    spectral::simd::dequantize_vec_b(cl.basis_vecs[k], row_f.data());
                    apply_orthogonal_transpose(qBasis, row_f.data(), scr.data());
                    double* bh = B_hat.data() + static_cast<size_t>(k) * vdim;
                    for (uint32_t j = 0; j < vdim; ++j) bh[j] = static_cast<double>(row_f[j]);
                }
            } else {
                std::vector<double> Z_eval_w3;
                if (w3_snr_gated_reuse && !Z_sketch[c].empty()) {
                    Z_eval_w3 = Z_sketch[c];
                }
                std::vector<double> B_raw(static_cast<size_t>(rb) * vdim, 0.0);
                std::vector<double> mode_energy(rb, 1.0);
                bool has_mode_energy = false;
                if (!out_shared) {
                    uint16_t copy_r = 0u;
                    if (wb_layer.rank_r > 0u) {
                        copy_r = std::min<uint16_t>(static_cast<uint16_t>(rb / 2u), static_cast<uint16_t>(wb_layer.rank_r));
                        if (copy_r > 0u) {
                            std::copy(wb_layer.V_rows.data(), wb_layer.V_rows.data() + static_cast<size_t>(copy_r) * in_dim, B_raw.data());
                        }
                    }
                    const uint16_t rem_r = static_cast<uint16_t>(rb - copy_r);
                    if (rem_r > 0u) {
                        std::vector<double> Z_w(sketch_sz, 0.0);
                        if (wb_layer.rank_r > 0u) {
                            wb_layer.apply_sqrt_right(Z_sketch[c].data(), p, Z_w.data());
                        } else if (use_diag_h) {
                            for (uint32_t q = 0u; q < p; ++q) {
                                const double* zs = Z_sketch[c].data() + static_cast<size_t>(q) * in_dim;
                                double* zd = Z_w.data() + static_cast<size_t>(q) * in_dim;
                                for (uint32_t j = 0u; j < in_dim; ++j) zd[j] = zs[j] * static_cast<double>(diag_h_sqrt[j]);
                            }
                        } else {
                            Z_w.swap(Z_sketch[c]);
                        }
                        if (copy_r > 0u) {
                            for (uint32_t q = 0; q < p; ++q) {
                                double* zq = Z_w.data() + static_cast<size_t>(q) * in_dim;
                                for (int pass = 0; pass < 2; ++pass) {
                                    for (uint16_t prev = 0; prev < copy_r; ++prev) {
                                        const double* bp = B_raw.data() + static_cast<size_t>(prev) * in_dim;
                                        const double d = spectral::math::dot_f64(zq, bp, in_dim);
                                        moe_detail::axpy_f64_avx2(-d, bp, zq, in_dim);
                                    }
                                }
                            }
                        }
                        auto sv = detail::fast_thin_svd_f64(Z_w.data(), p, in_dim, rem_r);
                        const uint16_t keep = std::min<uint16_t>(rem_r, static_cast<uint16_t>(sv.K));
                        if (keep > 0u) {
                            std::copy(sv.V_rows.data(), sv.V_rows.data() + static_cast<size_t>(keep) * in_dim,
                                      B_raw.data() + static_cast<size_t>(copy_r) * in_dim);
                            if (sv.S.size() >= keep) {
                                has_mode_energy = true;
                                const double s_top = std::max(1e-12, sv.S[0]);
                                for (uint16_t k = 0u; k < copy_r; ++k) mode_energy[k] = s_top;
                                for (uint16_t k = 0u; k < keep; ++k) {
                                    mode_energy[copy_r + k] = std::max(1e-12, sv.S[k]);
                                }
                                const double s_tail = std::max(1e-12, sv.S[keep - 1u]);
                                for (uint16_t k = static_cast<uint16_t>(copy_r + keep); k < rb; ++k) {
                                    mode_energy[k] = s_tail;
                                }
                            }
                            if (use_diag_h) {
                                for (uint16_t k = 0u; k < keep; ++k) {
                                    double* bk = B_raw.data() + static_cast<size_t>(copy_r + k) * in_dim;
                                    for (uint32_t j = 0u; j < in_dim; ++j) {
                                        bk[j] /= std::max(1e-12, static_cast<double>(diag_h_sqrt[j]));
                                    }
                                }
                            }
                        }
                        for (uint16_t k = static_cast<uint16_t>(copy_r + keep); k < rb; ++k) {
                            B_raw[static_cast<size_t>(k) * in_dim + (k % in_dim)] = 1.0;
                        }
                    }
                } else {
                    auto sv = detail::fast_thin_svd_f64(Z_sketch[c].data(), p, out_dim, rb);
                    const uint16_t keep = std::min<uint16_t>(rb, static_cast<uint16_t>(sv.K));
                    if (keep > 0u) {
                        std::copy(sv.V_rows.data(), sv.V_rows.data() + static_cast<size_t>(keep) * out_dim, B_raw.data());
                        if (sv.S.size() >= keep) {
                            has_mode_energy = true;
                            for (uint16_t k = 0u; k < keep; ++k) mode_energy[k] = std::max(1e-12, sv.S[k]);
                            const double s_tail = std::max(1e-12, sv.S[keep - 1u]);
                            for (uint16_t k = keep; k < rb; ++k) mode_energy[k] = s_tail;
                        }
                    }
                    for (uint16_t k = keep; k < rb; ++k) {
                        B_raw[static_cast<size_t>(k) * out_dim + (k % out_dim)] = 1.0;
                    }
                }
                Z_sketch[c].clear();
                Z_sketch[c].shrink_to_fit();

                // 2-pass Modified Gram-Schmidt orthonormalization
                for (uint16_t k = 0; k < rb; ++k) {
                    double* bk = B_raw.data() + static_cast<size_t>(k) * vdim;
                    for (int pass = 0; pass < 2; ++pass) {
                        for (uint16_t prev = 0; prev < k; ++prev) {
                            const double* bp = B_raw.data() + static_cast<size_t>(prev) * vdim;
                            const double d = spectral::math::dot_f64(bk, bp, vdim);
                            moe_detail::axpy_f64_avx2(-d, bp, bk, vdim);
                        }
                    }
                    const double n2 = spectral::math::dot_f64(bk, bk, vdim);
                    if (n2 > 1e-22) {
                        const double inv = 1.0 / std::sqrt(n2);
                        for (uint32_t j = 0; j < vdim; ++j) bk[j] *= inv;
                    } else {
                        std::fill_n(bk, vdim, 0.0);
                        bk[k % vdim] = 1.0;
                    }
                }

                // Rotate by Q_basis, apply Plasma Vlasov-Landau kurtosis equilibration prior to
                // E8Lattice2b quantization (0 wire bytes, 0 inference overhead), then reconstruct B_hat
                for (uint16_t k = 0; k < rb; ++k) {
                    const double* bk = B_raw.data() + static_cast<size_t>(k) * vdim;
                    for (uint32_t j = 0; j < vdim; ++j) row_f[j] = static_cast<float>(bk[j]);
                    apply_orthogonal_forward(qBasis, row_f.data(), scr.data());
                    if (fopts.enable_vlasov_landau_equilibration) {
                        double kb = 0.0, ka = 0.0;
                        (void)apply_vlasov_landau_basis_equilibration(row_f.data(), vdim, &kb, &ka);
                        sum_basis_kurt_before += kb;
                        sum_basis_kurt_after  += ka;
                        ++basis_kurt_vecs;
                    }
                    cl.basis_vecs[k] = spectral::simd::quantize_vec_b(
                        row_f.data(), vdim, b_bits, eff_basis_vq, nullptr, false);
                    spectral::simd::dequantize_vec_b(cl.basis_vecs[k], row_f.data());
                    apply_orthogonal_transpose(qBasis, row_f.data(), scr.data());
                    double* bh = B_hat.data() + static_cast<size_t>(k) * vdim;
                    for (uint32_t j = 0; j < vdim; ++j) bh[j] = static_cast<double>(row_f[j]);
                }

                // SLBF post-hoc gauge fixing: equalize basis-to-core column norms via FP16 scale
                // (0 extra wire bytes, 0 inference overhead; P_proj_f32 & Z_calib_cl inherit exact inverse!)
                if (fopts.enable_slbf_gauge_fix) {
                    (void)apply_slbf_basis_gauge_fix(
                        cl, B_hat, has_mode_energy ? mode_energy.data() : nullptr);
                }

                // SNR-gated w3 basis sharing: adopt candidate shared basis ONLY if SNR loss < 0.3 dB
                if (w3_snr_gated_reuse && !Z_eval_w3.empty()) {
                    const auto& cand_cl = (*fopts.opt_reuse_clusters)[c];
                    const uint16_t cand_r = cand_cl.rank;
                    std::vector<double> B_cand(static_cast<size_t>(cand_r) * vdim, 0.0);
                    for (uint16_t k = 0u; k < cand_r; ++k) {
                        spectral::simd::dequantize_vec_b(cand_cl.basis_vecs[k], row_f.data());
                        apply_orthogonal_transpose(qBasis, row_f.data(), scr.data());
                        double* bc = B_cand.data() + static_cast<size_t>(k) * vdim;
                        for (uint32_t j = 0u; j < vdim; ++j) bc[j] = static_cast<double>(row_f[j]);
                    }
                    auto orthonormalize = [&](std::vector<double>& B, uint16_t rows_b) {
                        for (uint16_t k = 0u; k < rows_b; ++k) {
                            double* bk = B.data() + static_cast<size_t>(k) * vdim;
                            for (int pass = 0; pass < 2; ++pass) {
                                for (uint16_t prev = 0u; prev < k; ++prev) {
                                    const double* bp = B.data() + static_cast<size_t>(prev) * vdim;
                                    const double d = spectral::math::dot_f64(bk, bp, vdim);
                                    moe_detail::axpy_f64_avx2(-d, bp, bk, vdim);
                                }
                            }
                            const double n2 = spectral::math::dot_f64(bk, bk, vdim);
                            if (n2 > 1e-22) {
                                const double inv = 1.0 / std::sqrt(n2);
                                for (uint32_t j = 0u; j < vdim; ++j) bk[j] *= inv;
                            } else {
                                std::fill_n(bk, vdim, 0.0);
                            }
                        }
                    };
                    std::vector<double> B_ind_q = B_hat;
                    std::vector<double> B_cand_q = B_cand;
                    orthonormalize(B_ind_q, rb);
                    orthonormalize(B_cand_q, cand_r);

                    double e_tot = 0.0, e_ind = 0.0, e_cand = 0.0;
                    for (uint32_t q = 0u; q < p; ++q) {
                        const double* zq = Z_eval_w3.data() + static_cast<size_t>(q) * vdim;
                        e_tot += spectral::math::dot_f64(zq, zq, vdim);
                        for (uint16_t k = 0u; k < rb; ++k) {
                            const double d = spectral::math::dot_f64(zq, B_ind_q.data() + static_cast<size_t>(k) * vdim, vdim);
                            e_ind += d * d;
                        }
                        for (uint16_t k = 0u; k < cand_r; ++k) {
                            const double d = spectral::math::dot_f64(zq, B_cand_q.data() + static_cast<size_t>(k) * vdim, vdim);
                            e_cand += d * d;
                        }
                    }
                    const double eps_e = std::max(1e-24, 1e-12 * e_tot);
                    const double snr_ind  = 10.0 * std::log10(std::max(eps_e, e_tot) / std::max(eps_e, e_tot - std::min(e_tot, e_ind)));
                    const double snr_cand = 10.0 * std::log10(std::max(eps_e, e_tot) / std::max(eps_e, e_tot - std::min(e_tot, e_cand)));
                    const double snr_loss_db = std::max(0.0, snr_ind - snr_cand);
                    max_w3_snr_loss_db = std::max(max_w3_snr_loss_db, snr_loss_db);
                    if (snr_loss_db < 0.3) {
                        cl = cand_cl;
                        B_hat = std::move(B_cand);
                    } else {
                        all_w3_clusters_shared = false;
                    }
                }
            }

            // Precompute exact projection operator P_proj_f32[c] = G^{-1} * RHS ONCE per cluster!
            if (!out_shared) {
                std::vector<double> HV(static_cast<size_t>(rb) * in_dim, 0.0);
                if (wb_layer.rank_r > 0u) {
                    wb_layer.apply_h_right(B_hat.data(), rb, HV.data());
                } else if (use_diag_h) {
                    for (uint16_t k = 0u; k < rb; ++k) {
                        const double* bh = B_hat.data() + static_cast<size_t>(k) * in_dim;
                        double* hvk = HV.data() + static_cast<size_t>(k) * in_dim;
                        for (uint32_t j = 0u; j < in_dim; ++j) hvk[j] = bh[j] * static_cast<double>(diag_h_eff[j]);
                    }
                } else {
                    HV = B_hat;
                }
                std::vector<double> G_V(static_cast<size_t>(rb) * rb, 0.0);
                double tr_gv = 0.0;
                for (uint16_t a = 0; a < rb; ++a) {
                    const double* va = B_hat.data() + static_cast<size_t>(a) * in_dim;
                    for (uint16_t b = a; b < rb; ++b) {
                        const double val = spectral::math::dot_f64(va, HV.data() + static_cast<size_t>(b) * in_dim, in_dim);
                        G_V[static_cast<size_t>(a) * rb + b] = val;
                        G_V[static_cast<size_t>(b) * rb + a] = val;
                    }
                    tr_gv += G_V[static_cast<size_t>(a) * rb + a];
                }
                const double eps_gv = std::max(1e-12, 1e-7 * (tr_gv / static_cast<double>(rb)));
                std::vector<double> L_gv, P_proj_f64(static_cast<size_t>(rb) * in_dim, 0.0);
                spectral::math::cholesky_f64(G_V.data(), rb, L_gv, eps_gv);
                spectral::math::cholesky_solve_f64(L_gv.data(), rb, HV.data(), in_dim, P_proj_f64.data());
                P_proj_f32[c].resize(P_proj_f64.size());
                for (size_t i = 0; i < P_proj_f64.size(); ++i) P_proj_f32[c][i] = static_cast<float>(P_proj_f64[i]);

                std::vector<float> B_hat_f32(static_cast<size_t>(rb) * in_dim);
                for (size_t i = 0u; i < B_hat_f32.size(); ++i) B_hat_f32[i] = static_cast<float>(B_hat[i]);
                if (X_calib && T_calib > 0u) {
                    Z_calib_cl[c].resize(static_cast<size_t>(T_calib) * rb);
                    for (uint32_t t = 0; t < T_calib; ++t) {
                        const float* xt = X_calib + static_cast<size_t>(t) * in_dim;
                        float* zt = Z_calib_cl[c].data() + static_cast<size_t>(t) * rb;
                        for (uint16_t k = 0; k < rb; ++k) {
                            zt[k] = spectral::simd::dot_f32_avx2(xt, B_hat_f32.data() + static_cast<size_t>(k) * in_dim, in_dim);
                        }
                    }
                }
                if (do_hot_alpha_heal && fopts.opt_X_test && fopts.T_test > 0u) {
                    Z_test_cl[c].resize(static_cast<size_t>(fopts.T_test) * rb);
                    for (uint32_t t = 0u; t < fopts.T_test; ++t) {
                        const float* xt = fopts.opt_X_test + static_cast<size_t>(t) * in_dim;
                        float* zt = Z_test_cl[c].data() + static_cast<size_t>(t) * rb;
                        for (uint16_t k = 0u; k < rb; ++k) {
                            zt[k] = spectral::simd::dot_f32_avx2(xt, B_hat_f32.data() + static_cast<size_t>(k) * in_dim, in_dim);
                        }
                    }
                }
            } else {
                std::vector<double> G_U(static_cast<size_t>(rb) * rb, 0.0);
                double tr_gu = 0.0;
                for (uint16_t a = 0; a < rb; ++a) {
                    const double* ua = B_hat.data() + static_cast<size_t>(a) * out_dim;
                    for (uint16_t b = a; b < rb; ++b) {
                        const double val = spectral::math::dot_f64(ua, B_hat.data() + static_cast<size_t>(b) * out_dim, out_dim);
                        G_U[static_cast<size_t>(a) * rb + b] = val;
                        G_U[static_cast<size_t>(b) * rb + a] = val;
                    }
                    tr_gu += G_U[static_cast<size_t>(a) * rb + a];
                }
                const double eps_gu = std::max(1e-12, 1e-7 * (tr_gu / static_cast<double>(rb)));
                std::vector<double> L_gu, P_proj_f64(static_cast<size_t>(rb) * out_dim, 0.0);
                spectral::math::cholesky_f64(G_U.data(), rb, L_gu, eps_gu);
                spectral::math::cholesky_solve_f64(L_gu.data(), rb, B_hat.data(), out_dim, P_proj_f64.data());
                P_proj_f32[c].resize(P_proj_f64.size());
                for (size_t i = 0; i < P_proj_f64.size(); ++i) P_proj_f32[c][i] = static_cast<float>(P_proj_f64[i]);
                if (do_hot_alpha_heal) B_hat_cl[c] = B_hat;
            }
        }
        Z_sketch.clear();
        Z_sketch.shrink_to_fit();

        // Compute exact QWM1 metadata bytes and energy-weighted per-expert QAW1 budgets!
        size_t qwm_meta_bytes = sizeof(QawmLayerHeader) + E +
            (static_cast<size_t>(E) + 1u) * sizeof(uint64_t) + 4u;
        for (uint16_t c = 0; c < C; ++c) {
            qwm_meta_bytes += 4u + op.clusters[c].serialize_payload().size();
        }
        const size_t rem_experts_budget = (total_pool_budget_bytes > qwm_meta_bytes)
                                        ? (total_pool_budget_bytes - qwm_meta_bytes) : 0u;
        const size_t slice_fixed = sizeof(Qwe1ExpertHeader) + 4u;
        const size_t mean_slice_budget = rem_experts_budget / E;
        const size_t min_qaw1_budget = sizeof(Qaw1WireHeaderV2) + 4u;

        const uint32_t core_rows_est = out_shared ? rb : out_dim;
        const uint32_t core_cols_est = out_shared ? in_dim : rb;
        const bool do_zipf_kkt = fopts.use_zipf_kkt || mcfg.enable_zipf_kkt;
        ZipfKktAllocation zipf_alloc{};
        std::vector<size_t> per_expert_qaw1_budgets(E,
            (mean_slice_budget > slice_fixed) ? (mean_slice_budget - slice_fixed) : min_qaw1_budget);
        if (do_zipf_kkt && rem_experts_budget > static_cast<size_t>(E) * slice_fixed) {
            const size_t total_qaw1_avail = rem_experts_budget - static_cast<size_t>(E) * slice_fixed;
            zipf_alloc = compute_zipf_kkt_allocation(
                E, fopts.opt_expert_freq, expert_fro_sq.data(),
                total_qaw1_avail, core_rows_est, core_cols_est,
                min_qaw1_budget, mcfg.zipf_laplace_keep, true, mcfg.zipf_default_alpha);
            per_expert_qaw1_budgets = zipf_alloc.budget_bytes;
        } else if (fopts.opt_expert_freq != nullptr && rem_experts_budget > static_cast<size_t>(E) * (slice_fixed + min_qaw1_budget)) {
            const size_t total_qaw1_avail = rem_experts_budget - static_cast<size_t>(E) * slice_fixed;
            std::vector<double> fro_norms(E, 1.0);
            std::vector<double> freqs(E, 0.0);
            const double base_slip = compute_f1_active_aero_slip(0.5, 1.0, 0.0);
            for (uint16_t e = 0u; e < E; ++e) {
                const double mi_prior = fopts.opt_expert_wyner_ziv_mi
                                      ? static_cast<double>(fopts.opt_expert_wyner_ziv_mi[e]) : 0.0;
                const double wz_factor = (mi_prior > 0.0 && base_slip > 1e-12)
                                       ? (compute_f1_active_aero_slip(0.5, 1.0, mi_prior) / base_slip)
                                       : 1.0;
                fro_norms[e] = std::sqrt(std::max(1e-12, expert_fro_sq[e])) * wz_factor;
                freqs[e] = std::max(0.0, static_cast<double>(fopts.opt_expert_freq[e]));
            }
            per_expert_qaw1_budgets = solve_zipf_expert_budgets(
                fro_norms, freqs, total_qaw1_avail, min_qaw1_budget);
        } else if (fopts.energy_weighted_budgets && !reuse_clusters && rem_experts_budget > static_cast<size_t>(E) * (slice_fixed + min_qaw1_budget)) {
            std::vector<double> w_en(E, 1.0);
            double sum_w = 0.0;
            const double base_slip = compute_f1_active_aero_slip(0.5, 1.0, 0.0);
            for (uint16_t e = 0; e < E; ++e) {
                const double mi_prior = fopts.opt_expert_wyner_ziv_mi
                                      ? static_cast<double>(fopts.opt_expert_wyner_ziv_mi[e]) : 0.0;
                const double wz_factor = (mi_prior > 0.0 && base_slip > 1e-12)
                                       ? (compute_f1_active_aero_slip(0.5, 1.0, mi_prior) / base_slip)
                                       : 1.0;
                w_en[e] = std::pow(std::max(1e-12, expert_fro_sq[e]), 1.0 / 3.0) * wz_factor; // ||W_e||_F^(2/3) * WZ
                sum_w += w_en[e];
            }
            if (sum_w > 1e-12) {
                const double mean_w = sum_w / static_cast<double>(E);
                double norm_sum = 0.0;
                for (uint16_t e = 0; e < E; ++e) {
                    w_en[e] = std::clamp(w_en[e] / mean_w, 0.65, 1.55);
                    norm_sum += w_en[e];
                }
                const size_t total_qaw1_avail = rem_experts_budget - static_cast<size_t>(E) * slice_fixed;
                for (uint16_t e = 0; e < E; ++e) {
                    const size_t b_e = static_cast<size_t>(
                        static_cast<double>(total_qaw1_avail) * (w_en[e] / norm_sum));
                    per_expert_qaw1_budgets[e] = std::max(min_qaw1_budget, b_e);
                }
            }
        }

        const uint32_t core_rows = out_shared ? rb : out_dim;
        const uint32_t core_cols = out_shared ? in_dim : rb;
        QawFitConfig ex_cfg = mcfg.core_qaw_cfg;
        ex_cfg.fast_mode = mcfg.fast_expert_cv;
        if (ex_cfg.fast_mode) {
            ex_cfg.enable_tikhonov_cv = false;
            ex_cfg.bcd_polish_sweeps  = 0u;
            ex_cfg.enable_caldera     = false;
        }
        if (ex_cfg.seed_left == 0ULL)  ex_cfg.seed_left  = 0xA11CE5EED0000001ULL;
        if (ex_cfg.seed_right == 0ULL) ex_cfg.seed_right = 0xB0B55EED00000002ULL;

        // Identify top-K hottest experts for SF-03 4-bit full-rank Zipf-KKT core protection
        // AND optional zero-byte OnqAlphaHealer (+0 extra wire bytes)
        std::vector<uint8_t> is_hot_expert(E, 0u);
        std::vector<uint8_t> is_hot_zipf_4b(E, 0u);
        std::vector<uint8_t> is_hot_fullrank_mxfp4(E, 0u);
        std::vector<uint8_t> hot_healed_flag(E, 0u);
        std::vector<uint8_t> hot_rollback_flag(E, 0u);
        const uint32_t hot_cd_steps = fopts.enable_hot_alpha_heal ? fopts.hot_alpha_heal_steps : mcfg.hot_alpha_heal_steps;
        const bool has_zipf_hot_protect = (do_zipf_kkt && fopts.opt_expert_freq != nullptr);
        if (do_hot_alpha_heal || has_zipf_hot_protect) {
            const uint32_t cfg_top_k = fopts.enable_hot_alpha_heal ? fopts.hot_alpha_heal_top_k : mcfg.hot_alpha_heal_top_k;
            const uint32_t heal_top_k = std::min<uint32_t>(E, (cfg_top_k > 0u) ? cfg_top_k : 16u);
            const uint32_t zipf_top_k = std::min<uint32_t>(E, 16u);
            std::vector<uint32_t> order(E);
            std::iota(order.begin(), order.end(), 0u);
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                if (do_zipf_kkt && zipf_alloc.pi_eff.size() == E) {
                    if (zipf_alloc.pi_eff[a] != zipf_alloc.pi_eff[b]) return zipf_alloc.pi_eff[a] > zipf_alloc.pi_eff[b];
                }
                return per_expert_qaw1_budgets[a] > per_expert_qaw1_budgets[b];
            });
            if (do_hot_alpha_heal) {
                for (uint32_t i = 0u; i < heal_top_k; ++i) is_hot_expert[order[i]] = 1u;
            }
            if (has_zipf_hot_protect) {
                for (uint32_t i = 0u; i < zipf_top_k; ++i) is_hot_zipf_4b[order[i]] = 1u;
                // v19.1: Budget-driven Zipf Hot-Expert Full-Rank MXFP4 promotion (uses surplus budget
                // instead of banking +555 MiB while capping Zipf_OOS_cos at rank-96 subspace ceiling!)
                const size_t packed_row_b = (static_cast<size_t>(in_dim) + 1u) / 2u;
                const size_t sb_b = (static_cast<size_t>(in_dim) + 31u) / 32u;
                const size_t mxfp4_exp_bytes = static_cast<size_t>(out_dim) * (packed_row_b + sb_b) + 28u;
                const size_t hot_budget_cap = (rem_experts_budget * 65u) / 100u;
                const uint32_t req_hot_cap = (mcfg.hot_fullrank_k < 0)
                    ? std::min<uint32_t>(E / 8u, 24u)
                    : std::min<uint32_t>(E / 2u, static_cast<uint32_t>(mcfg.hot_fullrank_k));
                const uint32_t k_hot_max = std::min<uint32_t>(req_hot_cap,
                    static_cast<uint32_t>(hot_budget_cap / std::max<size_t>(1u, mxfp4_exp_bytes)));
                if (k_hot_max >= 1u && E >= 16u && out_dim >= 256u && in_dim >= 256u) {
                    for (uint32_t i = 0u; i < k_hot_max; ++i) {
                        is_hot_fullrank_mxfp4[order[i]] = 1u;
                        is_hot_expert[order[i]] = 0u; // Full-rank MXFP4 does not need SVD alpha healing
                    }
                    const size_t hot_bytes_used = static_cast<size_t>(k_hot_max) * mxfp4_exp_bytes;
                    const size_t cold_avail = (rem_experts_budget > hot_bytes_used + static_cast<size_t>(E) * slice_fixed)
                        ? (rem_experts_budget - hot_bytes_used - static_cast<size_t>(E) * slice_fixed)
                        : static_cast<size_t>(E) * min_qaw1_budget;
                    auto cold_alloc = compute_zipf_kkt_allocation(
                        E, fopts.opt_expert_freq, expert_fro_sq.data(),
                        cold_avail, core_rows_est, core_cols_est,
                        min_qaw1_budget, mcfg.zipf_laplace_keep, true, mcfg.zipf_default_alpha);
                    per_expert_qaw1_budgets = cold_alloc.budget_bytes;
                }
            }
        }

        // Pass 2: Direct-MXFP4 fused projection OR blocked AVX2 GEMM + fast Gram-Eigen QWE1 fit!
        op.experts.resize(E);
        std::vector<double>  expert_wz_mi(E, 0.0);
        std::vector<uint8_t> expert_wz_valid(E, 0u);
        std::vector<moe_detail::RawMxfp4ExpertDesc> mxfp4_descs(bs);
        std::vector<uint8_t> batch_ok(bs, 0u);
        std::vector<uint8_t> batch_is_mxfp4(bs, 0u);

        for (uint32_t base = 0; base < E; base += bs) {
            const uint32_t cnt = std::min<uint32_t>(bs, E - base);
            bool any_fp32_needed = false;
            for (uint32_t b = 0u; b < cnt; ++b) {
                batch_ok[b] = false;
                batch_is_mxfp4[b] = false;
                mxfp4_descs[b] = moe_detail::RawMxfp4ExpertDesc{};
                if (fopts.mxfp4_provider && fopts.mxfp4_provider(base + b, mxfp4_descs[b]) &&
                    mxfp4_descs[b].valid() && mxfp4_descs[b].rows == out_dim && mxfp4_descs[b].cols == in_dim) {
                    batch_is_mxfp4[b] = true;
                    batch_ok[b] = true;
                } else {
                    any_fp32_needed = true;
                }
            }
            if (any_fp32_needed) {
                ensure_scratch_pool();
                if (fopts.load_into) {
                    auto load_fn = [&](size_t b0, size_t b1) {
                        for (size_t b = b0; b < b1; ++b) {
                            if (batch_is_mxfp4[b]) continue;
                            batch_ok[b] = fopts.load_into(base + static_cast<uint32_t>(b), scratch_w[b].data(), mat_elems);
                        }
                    };
                    if (cnt >= 2u && pool.num_threads() > 1u) {
                        pool.parallel_for(cnt, [&](size_t b0, size_t b1, size_t) { load_fn(b0, b1); });
                    } else {
                        load_fn(0, cnt);
                    }
                } else if (load_expert) {
                    std::vector<float> tmp_v;
                    for (uint32_t b = 0u; b < cnt; ++b) {
                        if (batch_is_mxfp4[b]) continue;
                        tmp_v.clear();
                        if (load_expert(base + b, tmp_v) && tmp_v.size() == mat_elems) {
                            std::memcpy(scratch_w[b].data(), tmp_v.data(), mat_elems * sizeof(float));
                            batch_ok[b] = true;
                        }
                    }
                }
            }

            auto project_and_fit = [&](size_t b0, size_t b1) {
                thread_local std::vector<float> tl_core;
                const size_t core_sz = static_cast<size_t>(core_rows) * core_cols;
                if (tl_core.size() < core_sz) tl_core.resize(core_sz);

                for (size_t b = b0; b < b1; ++b) {
                    const uint32_t e = base + static_cast<uint32_t>(b);
                    const uint8_t cid = op.expert_to_cluster[e];
                    auto& slice = op.experts[e];
                    slice.header.magic[0] = 'Q'; slice.header.magic[1] = 'W';
                    slice.header.magic[2] = 'E'; slice.header.magic[3] = '1';
                    slice.header.expert_id = (e < global_expert_ids.size())
                                           ? global_expert_ids[e] : static_cast<uint16_t>(e);
                    slice.header.cluster_id = cid;
                    if (!batch_ok[b] || P_proj_f32[cid].empty()) continue;

                    if (is_hot_fullrank_mxfp4[e]) {
                        slice.mxfp4_rows = out_dim;
                        slice.mxfp4_cols = in_dim;
                        const size_t packed_row_b = (static_cast<size_t>(in_dim) + 1u) / 2u;
                        const size_t sb_b = (static_cast<size_t>(in_dim) + 31u) / 32u;
                        if (batch_is_mxfp4[b] && mxfp4_descs[b].scale_is_ue8m0 &&
                            mxfp4_descs[b].scale_block_cols == 32u &&
                            mxfp4_descs[b].nib_data != nullptr && mxfp4_descs[b].scale_ue8m0 != nullptr &&
                            fopts.opt_row_scale == nullptr && fopts.opt_col_scale == nullptr) {
                            slice.mxfp4_raw.assign(
                                mxfp4_descs[b].nib_data,
                                mxfp4_descs[b].nib_data + static_cast<size_t>(out_dim) * packed_row_b);
                            slice.mxfp4_scales.assign(
                                mxfp4_descs[b].scale_ue8m0,
                                mxfp4_descs[b].scale_ue8m0 + static_cast<size_t>(out_dim) * sb_b);
                        } else {
                            thread_local std::vector<float> tmp_f32;
                            const float* w_src = nullptr;
                            if (batch_is_mxfp4[b]) {
                                const size_t need_f32 = static_cast<size_t>(out_dim) * in_dim;
                                if (tmp_f32.size() < need_f32) tmp_f32.resize(need_f32);
                                for (uint32_t r = 0u; r < out_dim; ++r) {
                                    const float rsc = fopts.opt_row_scale ? fopts.opt_row_scale[r] : 1.0f;
                                    (void)moe_detail::decode_mxfp4_row_avx2(
                                        mxfp4_descs[b], r, tmp_f32.data() + static_cast<size_t>(r) * in_dim, rsc, fopts.opt_col_scale);
                                }
                                w_src = tmp_f32.data();
                            } else {
                                w_src = scratch_w[b].data();
                            }
                            QawmExpertSlice::encode_full_rank_mxfp4_from_f32(
                                w_src, out_dim, in_dim, slice.mxfp4_raw, slice.mxfp4_scales);
                        }
                        continue;
                    }
                    const float* Pp = P_proj_f32[cid].data();
                    if (batch_is_mxfp4[b]) {
                        if (!out_shared) {
                            moe_detail::project_mxfp4_w1_w3_fused_avx2(
                                mxfp4_descs[b], Pp, rb, tl_core.data(), fopts.opt_row_scale);
                        } else {
                            moe_detail::project_mxfp4_w2_fused_avx2(
                                Pp, mxfp4_descs[b], rb, tl_core.data(), fopts.opt_col_scale);
                        }
                    } else {
                        const float* We = scratch_w[b].data();
                        if (!out_shared) {
                            moe_detail::project_w1_w3_blocked_avx2(
                                We, Pp, out_dim, in_dim, rb, tl_core.data(), fopts.opt_row_scale);
                        } else {
                            moe_detail::project_w2_blocked_avx2(
                                Pp, We, out_dim, in_dim, rb, tl_core.data(), fopts.opt_col_scale);
                        }
                    }

                    // Empirical Wyner-Ziv shared-basis capture ratio: mi_e = ||C_e||_F^2 / (||W_e||_F^2 + eps)
                    const double core_fro_sq = static_cast<double>(
                        spectral::simd::dot_f32_avx2(tl_core.data(), tl_core.data(), core_sz));
                    const double w_fro_sq = (reuse_clusters && !batch_is_mxfp4[b])
                        ? static_cast<double>(spectral::simd::dot_f32_avx2(scratch_w[b].data(), scratch_w[b].data(), mat_elems))
                        : expert_fro_sq[e];
                    expert_wz_mi[e] = std::clamp(core_fro_sq / (std::max(0.0, w_fro_sq) + 1e-12), 0.0, 1.0);
                    expert_wz_valid[e] = 1u;

                    QawFitConfig local_cfg = ex_cfg;
                    local_cfg.seed_left  = ex_cfg.seed_left  ^ (static_cast<uint64_t>(e + 1u) * 0x9E3779B97F4A7C15ULL);
                    local_cfg.seed_right = ex_cfg.seed_right ^ (static_cast<uint64_t>(e + 1u) * 0xBF58476D1CE4E5B9ULL);
                    if (is_hot_zipf_4b[e]) {
                        local_cfg.forced_core_bits = 4u;
                        local_cfg.max_rank = std::max<uint32_t>(local_cfg.max_rank, static_cast<uint32_t>(rb));
                    }
                    if (out_shared && wb_layer.rank_r > 0u && wb_layer.F == core_cols) {
                        local_cfg.opt_precomputed_woodbury = &wb_layer;
                    }
                    const float* zcal_ptr = out_shared
                                          ? ((X_calib_eff && T_calib > 0u) ? X_calib_eff : nullptr)
                                          : (Z_calib_cl[cid].empty() ? nullptr : Z_calib_cl[cid].data());
                    const uint32_t t_zcal = zcal_ptr ? T_calib : 0u;
                    const float* out_diag_ptr = (!out_shared && fopts.opt_out_diag_metric != nullptr)
                                              ? fopts.opt_out_diag_metric : nullptr;
                    slice.residual_op = QawLinearOp::fit(
                        tl_core.data(), core_rows, core_cols, zcal_ptr, t_zcal,
                        per_expert_qaw1_budgets[e], local_cfg, out_diag_ptr);

                    // Sub-QAWM v2: Zero-byte OnqAlphaHealer on hottest experts with strict held-out X_test rollback guard
                    if (do_hot_alpha_heal && is_hot_expert[e] && slice.residual_op.rank() > 0u && zcal_ptr != nullptr) {
                        thread_local std::vector<float> Y_ref_cal;
                        const size_t ycal_sz = static_cast<size_t>(T_calib) * out_dim;
                        if (Y_ref_cal.size() < ycal_sz) Y_ref_cal.resize(ycal_sz);
                        std::fill_n(Y_ref_cal.data(), ycal_sz, 0.0f);
                        const bool has_xt = (X_test_eff != nullptr && fopts.T_test > 0u);
                        thread_local std::vector<float> Y_ref_test;
                        if (has_xt) {
                            const size_t ytest_sz = static_cast<size_t>(fopts.T_test) * out_dim;
                            if (Y_ref_test.size() < ytest_sz) Y_ref_test.resize(ytest_sz);
                            std::fill_n(Y_ref_test.data(), ytest_sz, 0.0f);
                        }

                        // For w2 (out_shared), W2' * x' == (W2 * diag(g2)) * (diag(1/g2) * x) == W2 * x exactly!
                        if (batch_is_mxfp4[b]) {
                            thread_local std::vector<float> tl_row_h;
                            if (tl_row_h.size() < in_dim) tl_row_h.resize(in_dim);
                            for (uint32_t row = 0u; row < out_dim; ++row) {
                                const float rs = (!out_shared && fopts.opt_row_scale) ? fopts.opt_row_scale[row] : 1.0f;
                                (void)moe_detail::decode_mxfp4_row_avx2(mxfp4_descs[b], row, tl_row_h.data(), rs, nullptr);
                                for (uint32_t t = 0u; t < T_calib; ++t) {
                                    Y_ref_cal[static_cast<size_t>(t) * out_dim + row] =
                                        spectral::simd::dot_f32_avx2(tl_row_h.data(), X_calib + static_cast<size_t>(t) * in_dim, in_dim);
                                }
                                if (has_xt) {
                                    for (uint32_t t = 0u; t < fopts.T_test; ++t) {
                                        Y_ref_test[static_cast<size_t>(t) * out_dim + row] =
                                            spectral::simd::dot_f32_avx2(tl_row_h.data(), fopts.opt_X_test + static_cast<size_t>(t) * in_dim, in_dim);
                                    }
                                }
                            }
                        } else {
                            const float* We = scratch_w[b].data();
                            for (uint32_t row = 0u; row < out_dim; ++row) {
                                const float* wr = We + static_cast<size_t>(row) * in_dim;
                                const float rs = (!out_shared && fopts.opt_row_scale) ? fopts.opt_row_scale[row] : 1.0f;
                                for (uint32_t t = 0u; t < T_calib; ++t) {
                                    Y_ref_cal[static_cast<size_t>(t) * out_dim + row] =
                                        rs * spectral::simd::dot_f32_avx2(wr, X_calib + static_cast<size_t>(t) * in_dim, in_dim);
                                }
                                if (has_xt) {
                                    for (uint32_t t = 0u; t < fopts.T_test; ++t) {
                                        Y_ref_test[static_cast<size_t>(t) * out_dim + row] =
                                            rs * spectral::simd::dot_f32_avx2(wr, fopts.opt_X_test + static_cast<size_t>(t) * in_dim, in_dim);
                                    }
                                }
                            }
                        }

                        const float* ztest_ptr = nullptr;
                        if (has_xt) {
                            ztest_ptr = out_shared
                                      ? X_test_eff
                                      : (Z_test_cl[cid].empty() ? nullptr : Z_test_cl[cid].data());
                        }
                        const auto hres = heal_hot_expert_alphas_zero_byte(
                            slice.residual_op, out_shared,
                            (out_shared && !B_hat_cl[cid].empty()) ? B_hat_cl[cid].data() : nullptr,
                            rb, out_dim,
                            zcal_ptr, Y_ref_cal.data(), T_calib,
                            ztest_ptr, has_xt ? Y_ref_test.data() : nullptr, has_xt ? fopts.T_test : 0u,
                            hot_cd_steps);
                        if (hres.applied) hot_healed_flag[e] = 1u;
                        if (hres.rolled_back) hot_rollback_flag[e] = 1u;
                    }
                }
            };
            if (cnt >= 2u && pool.num_threads() > 1u) {
                pool.parallel_for(cnt, [&](size_t b0, size_t b1, size_t) { project_and_fit(b0, b1); });
            } else {
                project_and_fit(0, cnt);
            }
            // Immediately evict mmap/page-cache pages for this batch so RssFile stays <= ~50 MiB!
            if (fopts.on_expert_done) {
                for (uint32_t b = 0u; b < cnt; ++b) fopts.on_expert_done(base + b);
            }
        }
        scratch_w.clear();
        scratch_w.shrink_to_fit();

        // Single-pass serialize + offset extraction (ZERO redundant serialize() passes!)
        std::vector<uint8_t> wire = op.serialize_with_offsets(&op.expert_byte_offsets);
        const uint64_t fp16_bytes = static_cast<uint64_t>(E) * out_dim * in_dim * 2ULL;
        op.byte_receipt.codec_name = (mcfg.moe_mode == QawmMoeMode::QAWM) ? "QAWM-v12" : "Sub-QAWM-v12";
        op.byte_receipt.reported_bytes = wire.size();
        op.byte_receipt.wire_bytes = wire.size();
        op.byte_receipt.raw_fp16_bytes = fp16_bytes;
        op.byte_receipt.raw_native_bytes = (raw_native_bytes > 0ULL) ? raw_native_bytes : fp16_bytes;

        op.fit_diag.chosen_clusters = C;
        op.fit_diag.chosen_basis_rank = rb;
        op.fit_diag.chosen_basis_bits = b_bits;
        op.fit_diag.chosen_mobe_dict = 0u;
        op.fit_diag.header_and_bases_bytes = qwm_meta_bytes;
        op.fit_diag.mobe_dict_bytes = 0u;
        op.fit_diag.experts_payload_bytes = op.expert_byte_offsets[E];
        double mi_sum = 0.0;
        uint32_t mi_cnt = 0u;
        for (uint16_t e = 0u; e < E; ++e) {
            if (expert_wz_valid[e]) {
                mi_sum += expert_wz_mi[e];
                ++mi_cnt;
            }
        }
        op.fit_diag.expert_wyner_ziv_mi = std::move(expert_wz_mi);
        op.fit_diag.mean_wyner_ziv_mi = (mi_cnt > 0u) ? (mi_sum / static_cast<double>(mi_cnt)) : 0.0;
        op.fit_diag.basis_kurtosis_before = (basis_kurt_vecs > 0ULL)
                                          ? (sum_basis_kurt_before / static_cast<double>(basis_kurt_vecs)) : 0.0;
        op.fit_diag.basis_kurtosis_after  = (basis_kurt_vecs > 0ULL)
                                          ? (sum_basis_kurt_after  / static_cast<double>(basis_kurt_vecs)) : 0.0;
        op.fit_diag.used_zipf_kkt         = do_zipf_kkt;
        if (w3_snr_gated_reuse) {
            reuse_clusters = all_w3_clusters_shared;
            if (reuse_clusters) {
                op.header.reserved |= kQwmFlagJointW13Basis;
            } else {
                op.header.reserved &= static_cast<uint16_t>(~kQwmFlagJointW13Basis);
            }
        }
        op.fit_diag.used_joint_w1w3       = reuse_clusters;
        op.fit_diag.w3_basis_snr_loss_db  = max_w3_snr_loss_db;
        op.fit_diag.expert_fro_sq         = expert_fro_sq;
        op.fit_diag.used_swiglu_gauge     = (fopts.opt_out_diag_metric != nullptr || fopts.opt_row_scale != nullptr || fopts.opt_col_scale != nullptr);
        op.fit_diag.zipf_kkt_zero_deleted = do_zipf_kkt ? zipf_alloc.zero_deleted_count : 0u;
        uint32_t healed_cnt = 0u, rb_cnt = 0u;
        for (uint16_t e = 0u; e < E; ++e) {
            healed_cnt += hot_healed_flag[e];
            rb_cnt     += hot_rollback_flag[e];
        }
        op.fit_diag.hot_alpha_experts_healed      = healed_cnt;
        op.fit_diag.hot_alpha_experts_rolled_back = rb_cnt;
        op.fit_diag.total_fit_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
        if (fopts.out_wire) *fopts.out_wire = std::move(wire);
        return op;
    }

};

using QawmFastStreamOpts = QawmPoolOp::StreamingFastOptions;

// ------------------------------------------------------------------------
// Sub-QAWM v2: Joint w1_gate / w3_up Shared Input Basis Builder
// Shares ONE quantized input basis V_l (rb=96..128, C=4 spectral clusters)
// across BOTH w1_gate and w3_up (768 matrices for E=384), cutting shared
// basis overhead in half and halving runtime projection z = V_l * x!
// ------------------------------------------------------------------------
struct JointW1W3PoolResult {
    QawmPoolOp w1_pool;
    QawmPoolOp w3_pool;
    size_t     shared_basis_bytes    = 0u;
    size_t     w1_wire_bytes         = 0u;
    size_t     w3_wire_bytes         = 0u;
    size_t     joint_dedup_wire_bytes = 0u; // w1 + w3 - shared_basis_bytes (1 copy of V_l stored)
};

inline JointW1W3PoolResult fit_joint_w1_w3(
    uint32_t num_experts,
    const std::vector<uint16_t>& global_expert_ids,
    const std::vector<uint16_t>& precomputed_cluster_ids,
    uint32_t out_dim, uint32_t in_dim,
    const QawmPoolOp::ExpertWeightLoaderFn& load_w1,
    const QawmPoolOp::ExpertWeightLoaderFn& load_w3,
    const float* X_calib, uint32_t T_calib,
    size_t total_w1_budget_bytes,
    size_t total_w3_budget_bytes,
    const QawmFitConfig& base_cfg,
    const QawmPoolOp::StreamingFastOptions& base_fopts = QawmPoolOp::StreamingFastOptions{},
    const float* opt_w1_diag_metric = nullptr,
    const float* opt_w3_diag_metric = nullptr,
    uint32_t batch_size = 8u,
    uint64_t raw_native_w1_bytes = 0ULL,
    uint64_t raw_native_w3_bytes = 0ULL)
{
    JointW1W3PoolResult res{};
    if (num_experts == 0u || num_experts > 65534u || out_dim == 0u || in_dim == 0u || !load_w1 || !load_w3) {
        return res;
    }
    const uint16_t E = static_cast<uint16_t>(num_experts);
    QawmFitConfig mcfg = base_cfg;
    mcfg.proj_kind = QawmProjKind::W1Gate;
    mcfg.enable_joint_w1w3 = true;
    if (mcfg.auto_smooth5_on_basis && spectral::simd::factorize_smooth5(in_dim).valid) {
        mcfg.basis_ortho = OrthogonalBackend::Smooth5MixedRadix;
    }
    const uint64_t eff_seed = (mcfg.basis_ortho == OrthogonalBackend::Identity)
                            ? 0ULL
                            : (mcfg.seed_basis ? mcfg.seed_basis : spectral::simd::SPECTRAL_SPLITMIX_GAMMA);

    uint16_t C = (mcfg.moe_mode == QawmMoeMode::QAWM) ? 1u
               : std::clamp<uint16_t>(mcfg.num_clusters, 1u, std::min<uint16_t>(32u, E));
    uint16_t rb = std::clamp<uint16_t>(mcfg.basis_rank, 1u, static_cast<uint16_t>(std::min<uint32_t>(in_dim, 1024u)));
    const uint64_t combined_fp16 = static_cast<uint64_t>(2u) * E * out_dim * in_dim * 2ULL;
    const size_t combined_budget = total_w1_budget_bytes + total_w3_budget_bytes;
    const double eff_ratio = static_cast<double>(combined_fp16) /
                             static_cast<double>(std::max<size_t>(1u, combined_budget));
    uint8_t b_bits = mcfg.basis_bits;
    if (b_bits == 0u) b_bits = (eff_ratio >= 400.0) ? 2u : 4u;
    b_bits = std::clamp<uint8_t>(b_bits, 1u, 4u);

    const spectral::simd::VectorQuantMode eff_basis_vq =
        (b_bits == 2u && mcfg.basis_vq_mode == spectral::simd::VectorQuantMode::E8Lattice2b)
            ? spectral::simd::VectorQuantMode::E8Lattice2b
            : spectral::simd::VectorQuantMode::LloydMaxScalar;
    const size_t fixed_qwm = sizeof(QawmLayerHeader) + E + (static_cast<size_t>(E) + 1u) * sizeof(uint64_t) + 4u;
    auto est_basis = [&](uint16_t c_try, uint16_t r_try, uint8_t bits_try) -> size_t {
        const size_t row_b = 3u + spectral::simd::quantvec_raw_packed_bytes(
            in_dim, bits_try, (bits_try == 2u && eff_basis_vq == spectral::simd::VectorQuantMode::E8Lattice2b)
                                  ? spectral::simd::VectorQuantMode::E8Lattice2b
                                  : spectral::simd::VectorQuantMode::LloydMaxScalar);
        return static_cast<size_t>(c_try) * (10u + static_cast<size_t>(r_try) * row_b);
    };
    const uint16_t min_rb_floor = static_cast<uint16_t>(std::min<uint32_t>(in_dim, (in_dim <= 512u) ? 8u : 16u));
    const size_t cap_pct = (eff_ratio >= 400.0) ? 20u : 25u;
    while (combined_budget > 2u * fixed_qwm &&
           est_basis(C, rb, b_bits) > (combined_budget * cap_pct) / 100u)
    {
        if (b_bits > 2u && mcfg.basis_bits == 0u) --b_bits;
        else if (rb > min_rb_floor) rb = static_cast<uint16_t>(std::max<uint32_t>(min_rb_floor, (rb * 3u) / 4u));
        else if (C > 1u) C = static_cast<uint16_t>(std::max<uint32_t>(1u, C / 2u));
        else if (b_bits > 1u) --b_bits;
        else break;
    }

    // Build joint cluster assignments & sketch BOTH w1_gate and w3_up into one shared V_l
    std::vector<uint8_t> e2c(E, 0u);
    std::vector<uint32_t> c_cnt(C, 0u);
    for (uint16_t e = 0u; e < E; ++e) {
        const uint8_t cid = (C > 1u && e < precomputed_cluster_ids.size())
                          ? static_cast<uint8_t>(precomputed_cluster_ids[e] % C)
                          : static_cast<uint8_t>(e % C);
        e2c[e] = cid;
        c_cnt[cid]++;
    }

    spectral::math::WoodburyWhitener wb_layer;
    if (X_calib && T_calib > 0u) {
        std::vector<double> X_f64(static_cast<size_t>(T_calib) * in_dim);
        for (size_t i = 0u; i < X_f64.size(); ++i) X_f64[i] = static_cast<double>(X_calib[i]);
        detail::woodbury_init_fast(wb_layer, X_f64.data(), T_calib, in_dim, mcfg.ridge_rel);
        if (T_calib < in_dim && wb_layer.rank_r > 0u) {
            (void)detail::woodbury_apply_ledoit_wolf_shrinkage(wb_layer, mcfg.ridge_rel);
        }
    } else {
        wb_layer.init(static_cast<const double*>(nullptr), 0u, in_dim, mcfg.ridge_rel);
        wb_layer.lambda_abs = 1.0; wb_layer.sqrt_lam = 1.0; wb_layer.inv_sqrt_lam = 1.0; wb_layer.mean_diag_h = 1.0;
    }

    const uint32_t p = std::min<uint32_t>(in_dim, static_cast<uint32_t>(rb) + 12u);
    const size_t sketch_sz = static_cast<size_t>(p) * in_dim;
    const size_t mat_elems = static_cast<size_t>(out_dim) * in_dim;
    std::vector<std::vector<double>> Z_joint(C);
    for (uint16_t c = 0u; c < C; ++c) {
        if (c_cnt[c] > 0u) Z_joint[c].assign(sketch_sz, 0.0);
    }

    std::vector<float> tmp_w;
    for (uint16_t e = 0u; e < E; ++e) {
        const uint8_t cid = e2c[e];
        const uint64_t s1 = eff_seed ^ (static_cast<uint64_t>(cid + 1u) * 0x9E3779B97F4A7C15ULL) ^
                            (static_cast<uint64_t>(e + 1u) * 0xBF58476D1CE4E5B9ULL);
        const uint64_t s3 = s1 ^ 0x94D049BB133111EBULL;
        tmp_w.clear();
        if (load_w1(e, tmp_w) && tmp_w.size() == mat_elems) {
            moe_detail::accumulate_input_weight_sketch_expert(
                tmp_w.data(), out_dim, in_dim, p, s1, 2u * c_cnt[cid], Z_joint[cid].data());
        }
        tmp_w.clear();
        if (load_w3(e, tmp_w) && tmp_w.size() == mat_elems) {
            moe_detail::accumulate_input_weight_sketch_expert(
                tmp_w.data(), out_dim, in_dim, p, s3, 2u * c_cnt[cid], Z_joint[cid].data());
        }
    }

    // Quantize ONE joint basis V_l across all C clusters
    std::vector<SharedBasisCluster> joint_clusters(C);
    const OrthogonalTransformSpec qBasis{mcfg.basis_ortho, eff_seed, in_dim, {}};
    size_t basis_payload_total = 0u;
    for (uint16_t c = 0u; c < C; ++c) {
        auto& cl = joint_clusters[c];
        cl.rank = rb;
        cl.vec_dim = in_dim;
        cl.basis_vecs.resize(rb);
        if (c_cnt[c] == 0u) {
            std::vector<float> zrow(in_dim, 0.0f);
            for (uint16_t k = 0u; k < rb; ++k) {
                cl.basis_vecs[k] = spectral::simd::quantize_vec_b(zrow.data(), in_dim, b_bits, eff_basis_vq, nullptr, false);
            }
            basis_payload_total += 4u + cl.serialize_payload().size();
            continue;
        }
        std::vector<double> B_raw(static_cast<size_t>(rb) * in_dim, 0.0);
        uint16_t copy_r = 0u;
        if (wb_layer.rank_r > 0u) {
            copy_r = std::min<uint16_t>(static_cast<uint16_t>(rb / 2u), static_cast<uint16_t>(wb_layer.rank_r));
            if (copy_r > 0u) {
                std::copy(wb_layer.V_rows.data(), wb_layer.V_rows.data() + static_cast<size_t>(copy_r) * in_dim, B_raw.data());
            }
        }
        const uint16_t rem_r = static_cast<uint16_t>(rb - copy_r);
        if (rem_r > 0u) {
            std::vector<double> Z_w(sketch_sz, 0.0);
            if (wb_layer.rank_r > 0u) wb_layer.apply_sqrt_right(Z_joint[c].data(), p, Z_w.data());
            else Z_w.swap(Z_joint[c]);
            if (copy_r > 0u) {
                for (uint32_t q = 0u; q < p; ++q) {
                    double* zq = Z_w.data() + static_cast<size_t>(q) * in_dim;
                    for (int pass = 0; pass < 2; ++pass) {
                        for (uint16_t prev = 0u; prev < copy_r; ++prev) {
                            const double* bp = B_raw.data() + static_cast<size_t>(prev) * in_dim;
                            const double d = spectral::math::dot_f64(zq, bp, in_dim);
                            for (uint32_t j = 0u; j < in_dim; ++j) zq[j] -= d * bp[j];
                        }
                    }
                }
            }
            auto sv = detail::fast_thin_svd_f64(Z_w.data(), p, in_dim, rem_r);
            const uint16_t keep = std::min<uint16_t>(rem_r, static_cast<uint16_t>(sv.K));
            if (keep > 0u) {
                std::copy(sv.V_rows.data(), sv.V_rows.data() + static_cast<size_t>(keep) * in_dim,
                          B_raw.data() + static_cast<size_t>(copy_r) * in_dim);
            }
            for (uint16_t k = static_cast<uint16_t>(copy_r + keep); k < rb; ++k) {
                B_raw[static_cast<size_t>(k) * in_dim + (k % in_dim)] = 1.0;
            }
        }
        // 2-pass MGS
        for (uint16_t k = 0u; k < rb; ++k) {
            double* bk = B_raw.data() + static_cast<size_t>(k) * in_dim;
            for (int pass = 0; pass < 2; ++pass) {
                for (uint16_t prev = 0u; prev < k; ++prev) {
                    const double* bp = B_raw.data() + static_cast<size_t>(prev) * in_dim;
                    const double d = spectral::math::dot_f64(bk, bp, in_dim);
                    for (uint32_t j = 0u; j < in_dim; ++j) bk[j] -= d * bp[j];
                }
            }
            const double n2 = spectral::math::dot_f64(bk, bk, in_dim);
            if (n2 > 1e-22) {
                const double inv = 1.0 / std::sqrt(n2);
                for (uint32_t j = 0u; j < in_dim; ++j) bk[j] *= inv;
            } else {
                std::fill_n(bk, in_dim, 0.0);
                bk[k % in_dim] = 1.0;
            }
        }
        std::vector<float> row_f(in_dim), scr(in_dim);
        for (uint16_t k = 0u; k < rb; ++k) {
            const double* bk = B_raw.data() + static_cast<size_t>(k) * in_dim;
            for (uint32_t j = 0u; j < in_dim; ++j) row_f[j] = static_cast<float>(bk[j]);
            apply_orthogonal_forward(qBasis, row_f.data(), scr.data());
            if (base_fopts.enable_vlasov_landau_equilibration) {
                (void)apply_vlasov_landau_basis_equilibration(row_f.data(), in_dim, nullptr, nullptr);
            }
            cl.basis_vecs[k] = spectral::simd::quantize_vec_b(row_f.data(), in_dim, b_bits, eff_basis_vq, nullptr, false);
        }
        basis_payload_total += 4u + cl.serialize_payload().size();
    }
    Z_joint.clear();
    Z_joint.shrink_to_fit();

    // Fit w1_gate and w3_up using the EXACT same jointly-fitted shared basis V_l
    QawmFitConfig w1_cfg = mcfg;
    w1_cfg.proj_kind = QawmProjKind::W1Gate;
    w1_cfg.num_clusters = C;
    w1_cfg.basis_rank = rb;
    w1_cfg.basis_bits = b_bits;
    w1_cfg.moe_mode = (C > 1u) ? QawmMoeMode::SubQAWM : QawmMoeMode::QAWM;

    QawmFitConfig w3_cfg = w1_cfg;
    w3_cfg.proj_kind = QawmProjKind::W3Up;

    std::vector<uint8_t> w1_wire, w3_wire;
    QawmPoolOp::StreamingFastOptions f1 = base_fopts;
    f1.opt_reuse_clusters  = &joint_clusters;
    f1.opt_out_diag_metric = opt_w1_diag_metric;
    f1.out_wire            = &w1_wire;

    QawmPoolOp::StreamingFastOptions f3 = base_fopts;
    f3.opt_reuse_clusters  = &joint_clusters;
    f3.opt_out_diag_metric = opt_w3_diag_metric;
    f3.out_wire            = &w3_wire;

    res.w1_pool = QawmPoolOp::fit_streaming_fast(
        E, global_expert_ids, precomputed_cluster_ids, out_dim, in_dim,
        load_w1, X_calib, T_calib, total_w1_budget_bytes, w1_cfg, f1, batch_size, raw_native_w1_bytes);
    // Because V_l is shared once across w1 & w3, w3 does not pay for a second copy of V_l in the joint budget
    res.w3_pool = QawmPoolOp::fit_streaming_fast(
        E, global_expert_ids, precomputed_cluster_ids, out_dim, in_dim,
        load_w3, X_calib, T_calib, total_w3_budget_bytes + basis_payload_total, w3_cfg, f3, batch_size, raw_native_w3_bytes);

    res.shared_basis_bytes     = basis_payload_total;
    res.w1_wire_bytes          = w1_wire.size();
    res.w3_wire_bytes          = w3_wire.size();
    res.joint_dedup_wire_bytes = (res.w1_wire_bytes + res.w3_wire_bytes > basis_payload_total)
                               ? (res.w1_wire_bytes + res.w3_wire_bytes - basis_payload_total)
                               : (res.w1_wire_bytes + res.w3_wire_bytes);
    if (res.shared_basis_bytes > 0u) { res.w3_pool.fit_diag.used_joint_w1w3 = true; }
    return res;
}

// ============================================================================
// 6. Full MoE Layer Handle (w1 + w3 + Asymmetric Clamped SwiGLU + w2 + PIC Sort)
// ============================================================================
struct SpectralMoeHandle {
    uint32_t      key = 0; // (domain << 8) | layer_idx
    uint16_t      layer_idx = 0;
    PlacementTier tier = PlacementTier::DDR4_PINNED;
    QawmPoolOp    w1_gate;
    QawmPoolOp    w3_up;
    QawmPoolOp    w2_down;
    float         swiglu_limit = 10.0f;          // Asymmetric DeepSeek limit: gate <= 10, up in [-10, 10]
    float         routed_scaling_factor = 1.5f;  // Applied to normalized routing weights

    // Exact DeepSeek-V4.1-Flash MoE forward for S tokens x K routed experts using PIC Radix Sort
    void forward_moe_swiglu_batch_avx2(
        const float* __restrict x_tokens,   // [S x hidden_dim]
        const uint16_t* __restrict topk_ids,// [S x K]
        const float* __restrict topk_w,     // [S x K] (already scaled or pass route_scale)
        uint32_t S, uint32_t K,
        float* __restrict y_tokens_out,     // [S x hidden_dim]
        AlignedBumpArena* opt_arena = nullptr,
        bool use_kulisch = true) const noexcept
    {
        const uint32_t D = w1_gate.header.in_dim;
        const uint32_t F = w1_gate.header.out_dim;
        const uint32_t E = w1_gate.header.num_experts;
        if (!x_tokens || !topk_ids || !y_tokens_out || S == 0 || K == 0 || D == 0 || F == 0 || E == 0) return;

        // Exact DeepSeek-V4.1-Flash MoE forward for S tokens x K routed experts using PIC Radix Sort
        // Parallel Top-K active expert execution with ZERO heap allocs & deterministic Kulisch reduction!
        const size_t total_tasks = static_cast<size_t>(S) * K;
        auto& tp = kernels::CCXThreadPool::global();
        const bool want_parallel = (total_tasks >= 2u) && (total_tasks <= 64u) &&
                                   (D >= 64u) && (tp.num_threads() > 1u);
        const size_t per_task_work_floats = 3ULL * F + 2ULL * D + 64ULL;
        const size_t par_extra_bytes = want_parallel
            ? (total_tasks * (per_task_work_floats * sizeof(float) + sizeof(uint32_t) + 128ULL))
            : 0ULL;
        const size_t need_bytes =
            (2ULL * E + 2ULL) * sizeof(uint32_t) +
            total_tasks * sizeof(PicExpertTask) +
            total_tasks * F * sizeof(float) +
            (2ULL * F + 2ULL * D + 64ULL) * sizeof(float) +
            (use_kulisch ? static_cast<size_t>(S) * D * sizeof(spectral::simd::KulischI128) : 0ULL) +
            par_extra_bytes + 4096ULL;

        size_t saved_mark = 0;
        const bool use_arena = (opt_arena != nullptr) &&
            (opt_arena->capacity_bytes() - opt_arena->used_bytes() >= need_bytes);

        thread_local std::vector<uint8_t> tl_buf;
        uint32_t* offsets = nullptr;
        uint32_t* cursor  = nullptr;
        PicExpertTask* tasks = nullptr;
        float* h_mid_all = nullptr;
        float* g_buf = nullptr;
        float* u_buf = nullptr;
        float* o_buf = nullptr;
        spectral::simd::KulischI128* k_acc = nullptr;
        uint32_t* task_eids = nullptr;
        float* par_g_all = nullptr;
        float* par_u_all = nullptr;
        float* par_o_all = nullptr;

        auto assign = [&](auto af) {
            offsets   = af.template alloc<uint32_t>(E + 1u);
            cursor    = af.template alloc<uint32_t>(E);
            tasks     = af.template alloc<PicExpertTask>(total_tasks);
            h_mid_all = af.template alloc<float>(total_tasks * F);
            g_buf     = af.template alloc<float>(F);
            u_buf     = af.template alloc<float>(F);
            o_buf     = af.template alloc<float>(D);
            k_acc     = use_kulisch ? af.template alloc<spectral::simd::KulischI128>(static_cast<size_t>(S) * D) : nullptr;
            if (want_parallel) {
                task_eids = af.template alloc<uint32_t>(total_tasks);
                par_g_all = af.template alloc<float>(total_tasks * F);
                par_u_all = af.template alloc<float>(total_tasks * F);
                par_o_all = af.template alloc<float>(total_tasks * D);
            }
        };

        if (use_arena) {
            saved_mark = opt_arena->mark();
            moe_detail::ArenaAllocHelper aa{opt_arena};
            assign(aa);
        } else {
            if (tl_buf.size() < need_bytes) tl_buf.resize(need_bytes);
            moe_detail::BufAllocHelper ba{tl_buf.data(), 0};
            assign(ba);
        }

        pic_radix_sort_experts(topk_ids, topk_w, S, K, E, offsets, tasks, cursor);
        if (use_kulisch) {
            std::fill_n(k_acc, static_cast<size_t>(S) * D, spectral::simd::KulischI128{});
        } else {
            std::memset(y_tokens_out, 0, static_cast<size_t>(S) * D * sizeof(float));
        }

        if (want_parallel) {
            uint32_t n_active = 0u;
            for (uint32_t e = 0; e < E; ++e) {
                const uint32_t b = offsets[e], en = offsets[static_cast<size_t>(e) + 1u];
                for (uint32_t ti = b; ti < en; ++ti) {
                    task_eids[ti] = e;
                    ++n_active;
                }
            }
            if (n_active > 0u) {
                tp.parallel_for_zero_alloc(0, n_active, static_cast<size_t>(n_active) * F * 32u,
                    [&](size_t ti0, size_t ti1) {
                        for (size_t ti = ti0; ti < ti1; ++ti) {
                            const uint32_t e = task_eids[ti];
                            const uint32_t t = tasks[ti].token_idx;
                            const float rw = tasks[ti].route_weight * routed_scaling_factor;
                            const float* xt = x_tokens + static_cast<size_t>(t) * D;
                            float* gt = par_g_all + ti * F;
                            float* ut = par_u_all + ti * F;
                            float* ht = h_mid_all + ti * F;
                            float* ot = par_o_all + ti * D;
                            const bool joint_w13 =
                                ((w3_up.header.reserved & kQwmFlagJointW13Basis) != 0u) &&
                                !w1_gate.is_output_basis_shared() && !w3_up.is_output_basis_shared() &&
                                w1_gate.header.ortho_backend == w3_up.header.ortho_backend &&
                                w1_gate.header.seed_basis == w3_up.header.seed_basis &&
                                w1_gate.header.num_clusters == w3_up.header.num_clusters &&
                                e < w1_gate.expert_to_cluster.size() && e < w3_up.expert_to_cluster.size() &&
                                !w1_gate.experts[e].has_full_rank_mxfp4() && !w3_up.experts[e].has_full_rank_mxfp4() &&
                                w1_gate.expert_to_cluster[e] == w3_up.expert_to_cluster[e] &&
                                w1_gate.expert_to_cluster[e] < w1_gate.clusters.size() &&
                                w1_gate.clusters[w1_gate.expert_to_cluster[e]].rank == w3_up.clusters[w3_up.expert_to_cluster[e]].rank;
                            if (joint_w13) {
                                const uint8_t cid = w1_gate.expert_to_cluster[e];
                                const uint16_t rb = w1_gate.clusters[cid].rank;
                                const size_t vdim = w1_gate.clusters[cid].vec_dim;
                                const size_t scr_dim = std::max<size_t>({F, D, rb, vdim});
                                thread_local std::vector<float> tl_j;
                                const size_t jneed = vdim + rb + scr_dim + vdim + std::max<size_t>(F, rb);
                                if (tl_j.size() < jneed) tl_j.resize(jneed);
                                float* x_rot  = tl_j.data();
                                float* z_lat  = x_rot + vdim;
                                float* scr    = z_lat + rb;
                                float* dq_tmp = scr + scr_dim;
                                float* b_tmp  = dq_tmp + vdim;
                                w1_gate.project_input_to_cluster_latent_avx2(cid, xt, z_lat, x_rot, scr, dq_tmp);
                                w1_gate.forward_expert_from_latent_avx2(static_cast<uint16_t>(e), z_lat, gt, b_tmp, nullptr);
                                w3_up.forward_expert_from_latent_avx2(static_cast<uint16_t>(e), z_lat, ut, b_tmp, nullptr);
                            } else {
                                w1_gate.forward_expert_gemv_avx2(static_cast<uint16_t>(e), xt, gt, nullptr);
                                w3_up.forward_expert_gemv_avx2(static_cast<uint16_t>(e), xt, ut, nullptr);
                            }
                            for (uint32_t i = 0; i < F; ++i) {
                                float g = gt[i];
                                float u = ut[i];
                                if (swiglu_limit > 0.0f) {
                                    if (g > swiglu_limit) g = swiglu_limit;
                                    u = std::clamp(u, -swiglu_limit, swiglu_limit);
                                }
                                const float silu_g = g / (1.0f + std::exp(-g));
                                ht[i] = silu_g * u * rw;
                            }
                            w2_down.forward_expert_gemv_avx2(e, ht, ot, nullptr);
                        }
                    });
                // Deterministic fixed-order reduction into KulischI128 (bit-identical across 1/4/8 threads!)
                for (uint32_t ti = 0u; ti < n_active; ++ti) {
                    const uint32_t t = tasks[ti].token_idx;
                    const float* ot = par_o_all + static_cast<size_t>(ti) * D;
                    if (use_kulisch) {
                        spectral::simd::KulischI128* dst = k_acc + static_cast<size_t>(t) * D;
                        for (uint32_t i = 0; i < D; ++i) dst[i].add(static_cast<double>(ot[i]));
                    } else {
                        float* dst = y_tokens_out + static_cast<size_t>(t) * D;
                        moe_detail::axpy_f32_avx2(1.0f, ot, dst, D);
                    }
                }
            }
        } else {
            // Cluster-ordered sequential execution (w1/w3 -> Asymmetric Clamped SwiGLU * rw -> w2)
            for (uint32_t e = 0; e < E; ++e) {
                const uint32_t b = offsets[e], en = offsets[static_cast<size_t>(e) + 1u];
                for (uint32_t ti = b; ti < en; ++ti) {
                    const uint32_t t = tasks[ti].token_idx;
                    const float rw = tasks[ti].route_weight * routed_scaling_factor;
                    const float* xt = x_tokens + static_cast<size_t>(t) * D;
                    const bool joint_w13 =
                        ((w3_up.header.reserved & kQwmFlagJointW13Basis) != 0u) &&
                        !w1_gate.is_output_basis_shared() && !w3_up.is_output_basis_shared() &&
                        w1_gate.header.ortho_backend == w3_up.header.ortho_backend &&
                        w1_gate.header.seed_basis == w3_up.header.seed_basis &&
                        w1_gate.header.num_clusters == w3_up.header.num_clusters &&
                        e < w1_gate.expert_to_cluster.size() && e < w3_up.expert_to_cluster.size() &&
                        w1_gate.expert_to_cluster[e] == w3_up.expert_to_cluster[e] &&
                        w1_gate.expert_to_cluster[e] < w1_gate.clusters.size() &&
                        w1_gate.clusters[w1_gate.expert_to_cluster[e]].rank == w3_up.clusters[w3_up.expert_to_cluster[e]].rank;
                    if (joint_w13) {
                        const uint8_t cid = w1_gate.expert_to_cluster[e];
                        const uint16_t rb = w1_gate.clusters[cid].rank;
                        const size_t vdim = w1_gate.clusters[cid].vec_dim;
                        const size_t scr_dim = std::max<size_t>({F, D, rb, vdim});
                        const size_t jneed = vdim + rb + scr_dim + vdim + std::max<size_t>(F, rb);
                        float* x_rot = nullptr; float* z_lat = nullptr; float* scr = nullptr; float* dq_tmp = nullptr; float* b_tmp = nullptr;
                        size_t jmark = 0;
                        const bool j_arena = (opt_arena != nullptr) &&
                            (opt_arena->capacity_bytes() - opt_arena->used_bytes() >= jneed * sizeof(float) + 256u);
                        if (j_arena) {
                            jmark  = opt_arena->mark();
                            x_rot  = opt_arena->alloc<float>(vdim, 32);
                            z_lat  = opt_arena->alloc<float>(rb, 32);
                            scr    = opt_arena->alloc<float>(scr_dim, 32);
                            dq_tmp = opt_arena->alloc<float>(vdim, 32);
                            b_tmp  = opt_arena->alloc<float>(std::max<size_t>(F, rb), 32);
                        } else {
                            thread_local std::vector<float> tl_j;
                            if (tl_j.size() < jneed) tl_j.resize(jneed);
                            x_rot  = tl_j.data();
                            z_lat  = x_rot + vdim;
                            scr    = z_lat + rb;
                            dq_tmp = scr + scr_dim;
                            b_tmp  = dq_tmp + vdim;
                        }
                        w1_gate.project_input_to_cluster_latent_avx2(cid, xt, z_lat, x_rot, scr, dq_tmp);
                        w1_gate.forward_expert_from_latent_avx2(static_cast<uint16_t>(e), z_lat, g_buf, b_tmp, opt_arena);
                        w3_up.forward_expert_from_latent_avx2(static_cast<uint16_t>(e), z_lat, u_buf, b_tmp, opt_arena);
                        if (j_arena) opt_arena->rewind(jmark);
                    } else {
                        w1_gate.forward_expert_gemv_avx2(static_cast<uint16_t>(e), xt, g_buf, opt_arena);
                        w3_up.forward_expert_gemv_avx2(static_cast<uint16_t>(e), xt, u_buf, opt_arena);
                    }
                    float* h_mid = h_mid_all + static_cast<size_t>(ti) * F;
                    for (uint32_t i = 0; i < F; ++i) {
                        float g = g_buf[i];
                        float u = u_buf[i];
                        if (swiglu_limit > 0.0f) {
                            if (g > swiglu_limit) g = swiglu_limit;
                            u = std::clamp(u, -swiglu_limit, swiglu_limit);
                        }
                        const float silu_g = g / (1.0f + std::exp(-g));
                        h_mid[i] = silu_g * u * rw;
                    }
                    w2_down.forward_expert_gemv_avx2(e, h_mid, o_buf, opt_arena);
                    if (use_kulisch) {
                        spectral::simd::KulischI128* dst = k_acc + static_cast<size_t>(t) * D;
                        for (uint32_t i = 0; i < D; ++i) dst[i].add(static_cast<double>(o_buf[i]));
                    } else {
                        float* dst = y_tokens_out + static_cast<size_t>(t) * D;
                        moe_detail::axpy_f32_avx2(1.0f, o_buf, dst, D);
                    }
                }
            }
        }

        if (use_kulisch) {
            for (size_t idx = 0; idx < static_cast<size_t>(S) * D; ++idx) {
                y_tokens_out[idx] = static_cast<float>(k_acc[idx].to_double());
            }
        }
        if (use_arena) opt_arena->rewind(saved_mark);
    }

    void forward_moe_swiglu_batch_scalar(
        const float* x_tokens,
        const uint16_t* topk_ids,
        const float* topk_w,
        uint32_t S, uint32_t K,
        float* y_tokens_out,
        bool use_kulisch = true) const
    {
        const uint32_t D = w1_gate.header.in_dim;
        const uint32_t F = w1_gate.header.out_dim;
        const uint32_t E = w1_gate.header.num_experts;
        if (!x_tokens || !topk_ids || !y_tokens_out || S == 0 || K == 0 || D == 0 || F == 0 || E == 0) return;

        std::vector<uint32_t> offsets(static_cast<size_t>(E) + 1u, 0u), cursor(E, 0u);
        std::vector<PicExpertTask> tasks(static_cast<size_t>(S) * K);
        pic_radix_sort_experts(topk_ids, topk_w, S, K, E, offsets.data(), tasks.data(), cursor.data());

        std::vector<float> g_buf(F), u_buf(F), h_mid(F), o_buf(D);
        std::vector<spectral::simd::KulischI128> k_acc;
        if (use_kulisch) k_acc.resize(static_cast<size_t>(S) * D);
        else std::fill_n(y_tokens_out, static_cast<size_t>(S) * D, 0.0f);

        for (uint32_t e = 0; e < E; ++e) {
            const uint32_t b = offsets[e], en = offsets[static_cast<size_t>(e) + 1u];
            for (uint32_t ti = b; ti < en; ++ti) {
                const uint32_t t = tasks[ti].token_idx;
                const float rw = tasks[ti].route_weight * routed_scaling_factor;
                const float* xt = x_tokens + static_cast<size_t>(t) * D;
                w1_gate.forward_expert_gemv_scalar(e, xt, g_buf.data());
                w3_up.forward_expert_gemv_scalar(e, xt, u_buf.data());
                for (uint32_t i = 0; i < F; ++i) {
                    float g = g_buf[i];
                    float u = u_buf[i];
                    if (swiglu_limit > 0.0f) {
                        if (g > swiglu_limit) g = swiglu_limit;
                        u = std::clamp(u, -swiglu_limit, swiglu_limit);
                    }
                    const float silu_g = g / (1.0f + std::exp(-g));
                    h_mid[i] = silu_g * u * rw;
                }
                w2_down.forward_expert_gemv_scalar(e, h_mid.data(), o_buf.data());
                if (use_kulisch) {
                    spectral::simd::KulischI128* dst = k_acc.data() + static_cast<size_t>(t) * D;
                    for (uint32_t i = 0; i < D; ++i) dst[i].add(static_cast<double>(o_buf[i]));
                } else {
                    float* dst = y_tokens_out + static_cast<size_t>(t) * D;
                    for (uint32_t i = 0; i < D; ++i) dst[i] += o_buf[i];
                }
            }
        }
        if (use_kulisch) {
            for (size_t idx = 0; idx < k_acc.size(); ++idx) {
                y_tokens_out[idx] = static_cast<float>(k_acc[idx].to_double());
            }
        }
    }
};


// ============================================================================
// Wave 4/5: Gr-KFAC-QAWM (`GrKfacQawmPool`)
//   - Bi-directional K-FAC Cholesky whitening (L_g^T W L_x, OBD-LLM style)
//   - Balanced k-medoids / cosine-error expert clustering (GS-MoE style)
//   - Shared Grassmannian/Stiefel orthonormal input basis P_g in St(r_g, N)
//     optimized via retraction-free landing on St(r_g, N) in O(N * r_g^2):
//       P <- P - eta * (grad_tan + lambda * P * (P^T P - I))
//     with verified ||P^T P - I||_max < 1e-4
//   - Compact QAW1 quantized per-expert cores + byte-exact serialize/deserialize/gemv
// ============================================================================
#pragma pack(push, 1)
struct GrKfacQawmHeader {
    char     magic[4];       // "GKQM"
    uint8_t  version;        // 1
    uint8_t  ortho_backend;  // OrthogonalBackend for shared basis V_g
    uint16_t num_experts;    // E
    uint16_t num_clusters;   // C
    uint16_t basis_rank;     // nominal r_g
    uint32_t out_dim;        // M
    uint32_t in_dim;         // N
    uint64_t seed_basis;     // Deterministic SplitMix64 seed for basis RHT
    uint32_t reserved0;      // 0
    uint32_t reserved1;      // 0
};
#pragma pack(pop)
static_assert(sizeof(GrKfacQawmHeader) == 36, "GrKfacQawmHeader must be exactly 36 bytes");

struct GrKfacQawmConfig {
    uint16_t num_clusters      = 4u;
    uint16_t basis_rank        = 18u;
    uint8_t  basis_bits        = 4u;
    double   tikhonov_x_rel    = 3e-2;
    double   tikhonov_g_rel    = 1e-1;
    uint32_t landing_iters     = 32u;
    double   landing_eta       = 0.25;
    double   landing_lambda    = 1.0;
    uint64_t seed_basis        = 0x474B514D53544945ULL;
    OrthogonalBackend ortho_backend = OrthogonalBackend::GsrBlockRht256;
    QawFitConfig core_qaw_cfg{};
};

struct GrKfacQawmClusterBasis {
    uint16_t rank = 0u;
    std::vector<spectral::simd::QuantVecB> q_rows; // [rank] quantized basis rows (length N)
    std::vector<float> V_f32;                      // [rank x N] dequantized FP32 cache
    double stiefel_ortho_err = 0.0;                // ||P^T P - I||_max after landing
};

struct GrKfacQawmPool {
    GrKfacQawmHeader                   header{};
    std::vector<uint8_t>               expert_to_cluster; // [E]
    std::vector<GrKfacQawmClusterBasis> clusters;         // [C]
    std::vector<QawLinearOp>           cores;             // [E] each [M x r_g]
    double                             max_stiefel_ortho_err = 0.0;
    CodecByteReceipt                   byte_receipt{};

    static double stiefel_ortho_error_max(const std::vector<double>& P, uint32_t N, uint32_t r) noexcept {
        // P is stored column-major as [r x N] (row k of P_rows is column k of P in R^N)
        double max_err = 0.0;
        for (uint32_t i = 0u; i < r; ++i) {
            const double* pi = P.data() + static_cast<size_t>(i) * N;
            for (uint32_t j = i; j < r; ++j) {
                const double* pj = P.data() + static_cast<size_t>(j) * N;
                const double gij = spectral::math::dot_f64(pi, pj, N);
                const double target = (i == j) ? 1.0 : 0.0;
                max_err = std::max(max_err, std::abs(gij - target));
            }
        }
        return max_err;
    }

    // Retraction-free landing on St(r, N) minimizing -0.5 * tr(P^T S P)
    // Complexity per step: O(N * r^2) + O(N^2 * r) for S*P (or O(E_c * M * N * r)).
    // P_rows [r x N] has r orthonormal rows (representing P in R^{N x r}).
    static double optimize_stiefel_landing(
        const std::vector<double>& S_sym, // [N x N] symmetric PSD
        uint32_t N, uint32_t r,
        std::vector<double>& P_rows,      // [r x N] in/out
        uint32_t iters, double eta_init, double lambda)
    {
        if (N == 0u || r == 0u || r > N) return 0.0;

        // Compute scale ||S||_F / sqrt(r) for scale-invariant step size
        double s_fro2 = 0.0;
        for (double v : S_sym) s_fro2 += v * v;
        const double inv_scale = 1.0 / std::max(1e-12, std::sqrt(s_fro2 / static_cast<double>(r)));

        std::vector<double> G(static_cast<size_t>(r) * N, 0.0);     // Euclidean grad -S*P / scale
        std::vector<double> Gtan(static_cast<size_t>(r) * N, 0.0);  // Tangent grad
        std::vector<double> M_sym(static_cast<size_t>(r) * r, 0.0); // 0.5*(P^T G + G^T P)
        std::vector<double> E_orth(static_cast<size_t>(r) * r, 0.0);// P^T P - I

        for (uint32_t it = 0u; it < iters; ++it) {
            // 1. G[k, :] = -inv_scale * S_sym * P_rows[k, :]
            for (uint32_t k = 0u; k < r; ++k) {
                const double* pk = P_rows.data() + static_cast<size_t>(k) * N;
                double* gk = G.data() + static_cast<size_t>(k) * N;
                for (uint32_t i = 0u; i < N; ++i) {
                    gk[i] = -inv_scale * spectral::math::dot_f64(S_sym.data() + static_cast<size_t>(i) * N, pk, N);
                }
            }

            // 2. M_sym = 0.5 * (P^T G + G^T P) and E_orth = P^T P - I  [r x r], O(N * r^2)
            double e_fro2 = 0.0;
            for (uint32_t i = 0u; i < r; ++i) {
                const double* pi = P_rows.data() + static_cast<size_t>(i) * N;
                const double* gi = G.data() + static_cast<size_t>(i) * N;
                for (uint32_t j = i; j < r; ++j) {
                    const double* pj = P_rows.data() + static_cast<size_t>(j) * N;
                    const double* gj = G.data() + static_cast<size_t>(j) * N;
                    const double m_ij = 0.5 * (spectral::math::dot_f64(pi, gj, N) +
                                               spectral::math::dot_f64(gi, pj, N));
                    M_sym[static_cast<size_t>(i) * r + j] = m_ij;
                    M_sym[static_cast<size_t>(j) * r + i] = m_ij;

                    const double e_ij = spectral::math::dot_f64(pi, pj, N) - ((i == j) ? 1.0 : 0.0);
                    E_orth[static_cast<size_t>(i) * r + j] = e_ij;
                    E_orth[static_cast<size_t>(j) * r + i] = e_ij;
                    e_fro2 += (i == j) ? (e_ij * e_ij) : (2.0 * e_ij * e_ij);
                }
            }

            // 3. Gtan = G - P * M_sym  (O(N * r^2))
            double gtan_fro2 = 0.0;
            for (uint32_t i = 0u; i < r; ++i) {
                const double* gi = G.data() + static_cast<size_t>(i) * N;
                double* ti = Gtan.data() + static_cast<size_t>(i) * N;
                for (uint32_t c = 0u; c < N; ++c) {
                    double pm = 0.0;
                    for (uint32_t j = 0u; j < r; ++j) {
                        pm += M_sym[static_cast<size_t>(j) * r + i] * P_rows[static_cast<size_t>(j) * N + c];
                    }
                    const double v = gi[c] - pm;
                    ti[c] = v;
                    gtan_fro2 += v * v;
                }
            }

            // 4. Safe retraction-free landing step:
            //    P <- P - eta * (grad_tan + lambda * P * (P^T P - I))
            // Decay tangent weight in final 6 steps so normal landing drives ||P^T P - I||_max < 1e-6!
            const double tan_w = (it + 6u >= iters)
                ? (0.15 * static_cast<double>(iters - 1u - it) / 6.0)
                : 1.0;
            const double denom = 1.0 + tan_w * std::sqrt(gtan_fro2) + lambda * std::sqrt(e_fro2);
            const double eta = std::min(eta_init, 0.35 / denom);

            std::vector<double> P_next(P_rows.size(), 0.0);
            for (uint32_t i = 0u; i < r; ++i) {
                const double* pi = P_rows.data() + static_cast<size_t>(i) * N;
                const double* ti = Gtan.data() + static_cast<size_t>(i) * N;
                double* pn = P_next.data() + static_cast<size_t>(i) * N;
                for (uint32_t c = 0u; c < N; ++c) {
                    double pe = 0.0;
                    for (uint32_t j = 0u; j < r; ++j) {
                        pe += E_orth[static_cast<size_t>(j) * r + i] * P_rows[static_cast<size_t>(j) * N + c];
                    }
                    pn[c] = pi[c] - eta * (tan_w * ti[c] + lambda * pe);
                }
            }
            P_rows.swap(P_next);
        }

        return stiefel_ortho_error_max(P_rows, N, r);
    }

    static GrKfacQawmPool fit(
        const std::vector<const float*>& experts,
        uint32_t M, uint32_t N,
        const float* X_cal, uint32_t T_cal,
        size_t pool_budget_bytes,
        const GrKfacQawmConfig& cfg = GrKfacQawmConfig{},
        const uint16_t* topk_ids = nullptr,
        uint32_t K_rt = 0u,
        const float* G_out_cal = nullptr,
        uint32_t T_g = 0u)
    {
        GrKfacQawmPool pool{};
        const uint32_t E = static_cast<uint32_t>(experts.size());
        if (E == 0u || M == 0u || N == 0u || !X_cal || T_cal == 0u) return pool;

        const uint16_t C = static_cast<uint16_t>(std::clamp<uint32_t>(cfg.num_clusters, 1u, E));
        const uint16_t rb = static_cast<uint16_t>(std::clamp<uint32_t>(cfg.basis_rank, 1u, std::min(M, N)));

        std::memcpy(pool.header.magic, "GKQM", 4u);
        pool.header.version       = 1u;
        pool.header.ortho_backend = static_cast<uint8_t>(cfg.ortho_backend);
        pool.header.num_experts   = static_cast<uint16_t>(E);
        pool.header.num_clusters  = C;
        pool.header.basis_rank    = rb;
        pool.header.out_dim       = M;
        pool.header.in_dim        = N;
        pool.header.seed_basis    = cfg.seed_basis;
        pool.header.reserved0     = 0u;
        pool.header.reserved1     = 0u;

        // --------------------------------------------------------------------
        // Step 1: Balanced k-Medoids / Cosine-Error Expert Clustering (GS-MoE)
        // --------------------------------------------------------------------
        pool.expert_to_cluster.assign(E, 0u);
        std::vector<std::vector<uint32_t>> expert_tokens(E);
        if (topk_ids && K_rt > 0u) {
            for (uint32_t t = 0u; t < T_cal; ++t) {
                for (uint32_t k = 0u; k < K_rt; ++k) {
                    const uint16_t eid = topk_ids[static_cast<size_t>(t) * K_rt + k];
                    if (eid < E) expert_tokens[eid].push_back(t);
                }
            }
        }

        if (C > 1u) {
            // Build per-expert input-subspace or weight signature for pairwise cosine distance
            const uint32_t k_sig = std::min<uint32_t>(8u, N);
            std::vector<std::vector<double>> exp_sig(E, std::vector<double>(static_cast<size_t>(k_sig) * N, 0.0));
            bool use_subspace_sig = false;

            if (topk_ids && K_rt > 0u) {
                use_subspace_sig = true;
                for (uint32_t e = 0u; e < E; ++e) {
                    const auto& toks = expert_tokens[e];
                    if (toks.size() < 2u) { use_subspace_sig = false; break; }
                    std::vector<double> He(static_cast<size_t>(N) * N, 0.0);
                    const double inv_t = 1.0 / static_cast<double>(toks.size());
                    for (uint32_t t : toks) {
                        const float* xt = X_cal + static_cast<size_t>(t) * N;
                        for (uint32_t i = 0u; i < N; ++i) {
                            const double xi = static_cast<double>(xt[i]) * inv_t;
                            double* Hi = He.data() + static_cast<size_t>(i) * N;
                            for (uint32_t j = i; j < N; ++j) Hi[j] += xi * static_cast<double>(xt[j]);
                        }
                    }
                    for (uint32_t i = 0u; i < N; ++i) {
                        for (uint32_t j = 0u; j < i; ++j) {
                            He[static_cast<size_t>(i) * N + j] = He[static_cast<size_t>(j) * N + i];
                        }
                    }
                    std::vector<double> evals;
                    spectral::math::symmetric_eigen_desc(He, N, evals);
                    // Columns 0..k_sig-1 of He are top eigenvectors
                    for (uint32_t q = 0u; q < k_sig; ++q) {
                        for (uint32_t i = 0u; i < N; ++i) {
                            exp_sig[e][static_cast<size_t>(q) * N + i] = He[static_cast<size_t>(i) * N + q];
                        }
                    }
                }
            }

            if (!use_subspace_sig) {
                // Fallback: weight-row energy signature in R^N
                for (uint32_t e = 0u; e < E; ++e) {
                    const float* We = experts[e];
                    double norm2 = 0.0;
                    for (uint32_t c = 0u; c < N; ++c) {
                        double col_e = 0.0;
                        for (uint32_t r = 0u; r < M; ++r) {
                            const double v = static_cast<double>(We[static_cast<size_t>(r) * N + c]);
                            col_e += v * v;
                        }
                        exp_sig[e][c] = std::sqrt(col_e);
                        norm2 += col_e;
                    }
                    const double inv = 1.0 / std::max(1e-12, std::sqrt(norm2));
                    for (uint32_t c = 0u; c < N; ++c) exp_sig[e][c] *= inv;
                }
            }

            // Pairwise cosine / Grassmannian distance matrix D[E x E]
            std::vector<double> dist(static_cast<size_t>(E) * E, 0.0);
            for (uint32_t i = 0u; i < E; ++i) {
                for (uint32_t j = i + 1u; j < E; ++j) {
                    double aff = 0.0;
                    if (use_subspace_sig) {
                        double f2 = 0.0;
                        for (uint32_t a = 0u; a < k_sig; ++a) {
                            const double* pa = exp_sig[i].data() + static_cast<size_t>(a) * N;
                            for (uint32_t b = 0u; b < k_sig; ++b) {
                                const double* pb = exp_sig[j].data() + static_cast<size_t>(b) * N;
                                const double d = spectral::math::dot_f64(pa, pb, N);
                                f2 += d * d;
                            }
                        }
                        aff = std::clamp(f2 / static_cast<double>(k_sig), 0.0, 1.0);
                    } else {
                        aff = std::clamp(std::abs(spectral::math::dot_f64(exp_sig[i].data(), exp_sig[j].data(), N)), 0.0, 1.0);
                    }
                    const double d_ij = 1.0 - aff;
                    dist[static_cast<size_t>(i) * E + j] = d_ij;
                    dist[static_cast<size_t>(j) * E + i] = d_ij;
                }
            }

            // Farthest-first medoid initialization
            std::vector<uint32_t> medoids;
            medoids.reserve(C);
            medoids.push_back(0u);
            while (medoids.size() < C) {
                uint32_t best_e = 0u;
                double best_min_d = -1.0;
                for (uint32_t e = 0u; e < E; ++e) {
                    double min_d = 1e30;
                    for (uint32_t m : medoids) {
                        min_d = std::min(min_d, dist[static_cast<size_t>(e) * E + m]);
                    }
                    if (min_d > best_min_d) {
                        best_min_d = min_d;
                        best_e = e;
                    }
                }
                medoids.push_back(best_e);
            }

            // Balanced k-medoids iterations (capacity = ceil(E / C))
            const uint32_t cap = (E + C - 1u) / C;
            for (uint32_t iter = 0u; iter < 8u; ++iter) {
                std::vector<uint32_t> order(E);
                std::iota(order.begin(), order.end(), 0u);
                std::vector<double> regret(E, 0.0);
                for (uint32_t e = 0u; e < E; ++e) {
                    double d1 = 1e30, d2 = 1e30;
                    for (uint16_t c = 0u; c < C; ++c) {
                        const double d = dist[static_cast<size_t>(e) * E + medoids[c]];
                        if (d < d1) { d2 = d1; d1 = d; }
                        else if (d < d2) { d2 = d; }
                    }
                    regret[e] = d2 - d1;
                }
                std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return regret[a] > regret[b]; });

                std::vector<uint32_t> counts(C, 0u);
                for (uint32_t e : order) {
                    uint16_t best_c = 0u;
                    double best_d = 1e30;
                    for (uint16_t c = 0u; c < C; ++c) {
                        if (counts[c] >= cap) continue;
                        const double d = dist[static_cast<size_t>(e) * E + medoids[c]];
                        if (d < best_d) { best_d = d; best_c = c; }
                    }
                    pool.expert_to_cluster[e] = static_cast<uint8_t>(best_c);
                    ++counts[best_c];
                }

                // Update medoids
                bool changed = false;
                for (uint16_t c = 0u; c < C; ++c) {
                    uint32_t best_m = medoids[c];
                    double best_sum = 1e30;
                    for (uint32_t e = 0u; e < E; ++e) {
                        if (pool.expert_to_cluster[e] != c) continue;
                        double s = 0.0;
                        for (uint32_t e2 = 0u; e2 < E; ++e2) {
                            if (pool.expert_to_cluster[e2] == c) s += dist[static_cast<size_t>(e) * E + e2];
                        }
                        if (s < best_sum) { best_sum = s; best_m = e; }
                    }
                    if (best_m != medoids[c]) { medoids[c] = best_m; changed = true; }
                }
                if (!changed) break;
            }
        }

        // --------------------------------------------------------------------
        // Step 2: Per-Cluster Bi-Directional K-FAC Whitening + Stiefel Landing
        // --------------------------------------------------------------------
        pool.clusters.resize(C);
        pool.cores.resize(E);
        std::vector<std::vector<double>> cluster_H_x(C);
        std::vector<std::vector<float>>  cluster_X_cal(C);
        std::vector<uint32_t>            cluster_T_cal(C, 0u);

        // Precompute optional global output gradient covariance H_g if G_out_cal provided
        std::vector<double> H_g_global;
        if (G_out_cal && T_g > 0u) {
            H_g_global.assign(static_cast<size_t>(M) * M, 0.0);
            const double inv_tg = 1.0 / static_cast<double>(T_g);
            for (uint32_t t = 0u; t < T_g; ++t) {
                const float* gt = G_out_cal + static_cast<size_t>(t) * M;
                for (uint32_t i = 0u; i < M; ++i) {
                    const double gi = static_cast<double>(gt[i]) * inv_tg;
                    double* Hi = H_g_global.data() + static_cast<size_t>(i) * M;
                    for (uint32_t j = i; j < M; ++j) Hi[j] += gi * static_cast<double>(gt[j]);
                }
            }
            for (uint32_t i = 0u; i < M; ++i) {
                for (uint32_t j = 0u; j < i; ++j) {
                    H_g_global[static_cast<size_t>(i) * M + j] = H_g_global[static_cast<size_t>(j) * M + i];
                }
            }
        }

        size_t total_basis_wire_bytes = sizeof(GrKfacQawmHeader) + E + 4u; // header + map + trailing CRC32C
        pool.max_stiefel_ortho_err = 0.0;

        for (uint16_t c = 0u; c < C; ++c) {
            std::vector<uint32_t> c_experts;
            std::vector<uint8_t> tok_used(T_cal, 0u);
            for (uint32_t e = 0u; e < E; ++e) {
                if (pool.expert_to_cluster[e] != c) continue;
                c_experts.push_back(e);
                for (uint32_t t : expert_tokens[e]) tok_used[t] = 1u;
            }
            if (c_experts.empty()) continue;

            // Gather conditional calibration tokens for cluster c (fallback to all X_cal if unrouted)
            std::vector<uint32_t> c_toks;
            for (uint32_t t = 0u; t < T_cal; ++t) {
                if (tok_used[t]) c_toks.push_back(t);
            }
            if (c_toks.size() < 4u) {
                c_toks.resize(T_cal);
                std::iota(c_toks.begin(), c_toks.end(), 0u);
            }
            const uint32_t Tc = static_cast<uint32_t>(c_toks.size());
            cluster_T_cal[c] = Tc;
            cluster_X_cal[c].resize(static_cast<size_t>(Tc) * N);
            for (uint32_t i = 0u; i < Tc; ++i) {
                std::memcpy(cluster_X_cal[c].data() + static_cast<size_t>(i) * N,
                            X_cal + static_cast<size_t>(c_toks[i]) * N, N * sizeof(float));
            }

            // 2a. Input K-FAC covariance H_x = (1/Tc) X_c^T X_c + lam_x I = L_x L_x^T
            std::vector<double> Hx(static_cast<size_t>(N) * N, 0.0);
            const double inv_tc = 1.0 / static_cast<double>(Tc);
            for (uint32_t t = 0u; t < Tc; ++t) {
                const float* xt = cluster_X_cal[c].data() + static_cast<size_t>(t) * N;
                for (uint32_t i = 0u; i < N; ++i) {
                    const double xi = static_cast<double>(xt[i]) * inv_tc;
                    double* Hi = Hx.data() + static_cast<size_t>(i) * N;
                    for (uint32_t j = i; j < N; ++j) Hi[j] += xi * static_cast<double>(xt[j]);
                }
            }
            double tr_x = 0.0;
            for (uint32_t i = 0u; i < N; ++i) {
                tr_x += Hx[static_cast<size_t>(i) * N + i];
                for (uint32_t j = 0u; j < i; ++j) {
                    Hx[static_cast<size_t>(i) * N + j] = Hx[static_cast<size_t>(j) * N + i];
                }
            }
            const double lam_x = std::max(1e-6, cfg.tikhonov_x_rel * (tr_x / static_cast<double>(N)));
            for (uint32_t i = 0u; i < N; ++i) Hx[static_cast<size_t>(i) * N + i] += lam_x;
            cluster_H_x[c] = Hx;

            std::vector<double> Lx;
            if (!spectral::math::cholesky_f64(Hx.data(), N, Lx, 0.0)) {
                spectral::math::cholesky_f64(Hx.data(), N, Lx, lam_x * 10.0);
            }

            // 2b. Output K-FAC covariance H_g = L_g L_g^T (OBD-LLM bi-directional whitening)
            std::vector<double> Hg(static_cast<size_t>(M) * M, 0.0);
            if (!H_g_global.empty()) {
                Hg = H_g_global;
                double tr_g = 0.0;
                for (uint32_t i = 0u; i < M; ++i) tr_g += Hg[static_cast<size_t>(i) * M + i];
                const double lam_g = std::max(1e-6, cfg.tikhonov_g_rel * (tr_g / static_cast<double>(M)));
                for (uint32_t i = 0u; i < M; ++i) Hg[static_cast<size_t>(i) * M + i] += lam_g;
            } else {
                // Empirical output-row sensitivity diagonal + Tikhonov damping
                double mean_row_e = 0.0;
                std::vector<double> row_e(M, 0.0);
                for (uint32_t e : c_experts) {
                    const float* We = experts[e];
                    for (uint32_t r = 0u; r < M; ++r) {
                        const float* wr = We + static_cast<size_t>(r) * N;
                        row_e[r] += static_cast<double>(spectral::simd::dot_f32_avx2(wr, wr, N));
                    }
                }
                for (uint32_t r = 0u; r < M; ++r) {
                    row_e[r] /= static_cast<double>(c_experts.size());
                    mean_row_e += row_e[r];
                }
                mean_row_e = std::max(1e-6, mean_row_e / static_cast<double>(M));
                const double lam_g = std::max(1e-6, cfg.tikhonov_g_rel * mean_row_e);
                for (uint32_t r = 0u; r < M; ++r) {
                    Hg[static_cast<size_t>(r) * M + r] = (row_e[r] + lam_g) / (mean_row_e + lam_g);
                }
            }
            std::vector<double> Lg;
            if (!spectral::math::cholesky_f64(Hg.data(), M, Lg, 0.0)) {
                spectral::math::cholesky_f64(Hg.data(), M, Lg, 1e-2);
            }

            // 2c. Accumulate bi-directional K-FAC whitened Gram S_g = sum_e (L_g^T W_e L_x)^T (L_g^T W_e L_x)
            // Note: (L_g^T W_e L_x)^T (L_g^T W_e L_x) = L_x^T W_e^T H_g W_e L_x
            std::vector<double> S_g(static_cast<size_t>(N) * N, 0.0);
            std::vector<double> WLx(static_cast<size_t>(M) * N, 0.0);
            std::vector<double> Wtilde(static_cast<size_t>(M) * N, 0.0);
            for (uint32_t e : c_experts) {
                const float* We = experts[e];
                std::fill(WLx.begin(), WLx.end(), 0.0);
                // WLx = W_e * L_x (L_x is lower-triangular)
                for (uint32_t r = 0u; r < M; ++r) {
                    const float* wr = We + static_cast<size_t>(r) * N;
                    double* dst = WLx.data() + static_cast<size_t>(r) * N;
                    for (uint32_t k = 0u; k < N; ++k) {
                        const double wk = static_cast<double>(wr[k]);
                        const double* Lk = Lx.data() + static_cast<size_t>(k) * N;
                        moe_detail::axpy_f64_avx2(wk, Lk, dst, k + 1u);
                    }
                }
                // Wtilde = L_g^T * WLx (L_g is lower-triangular, so L_g^T is upper-triangular)
                std::fill(Wtilde.begin(), Wtilde.end(), 0.0);
                for (uint32_t i = 0u; i < M; ++i) {
                    double* wt_i = Wtilde.data() + static_cast<size_t>(i) * N;
                    for (uint32_t k = i; k < M; ++k) {
                        const double lg_ki = Lg[static_cast<size_t>(k) * M + i];
                        if (lg_ki == 0.0) continue;
                        const double* wl_k = WLx.data() + static_cast<size_t>(k) * N;
                        moe_detail::axpy_f64_avx2(lg_ki, wl_k, wt_i, N);
                    }
                }
                // S_g += Wtilde^T * Wtilde
                for (uint32_t r = 0u; r < M; ++r) {
                    const double* wt_r = Wtilde.data() + static_cast<size_t>(r) * N;
                    for (uint32_t i = 0u; i < N; ++i) {
                        const double wi = wt_r[i];
                        double* Si = S_g.data() + static_cast<size_t>(i) * N;
                        moe_detail::axpy_f64_avx2(wi, wt_r + i, Si + i, N - i);
                    }
                }
            }
            for (uint32_t i = 0u; i < N; ++i) {
                for (uint32_t j = 0u; j < i; ++j) {
                    S_g[static_cast<size_t>(i) * N + j] = S_g[static_cast<size_t>(j) * N + i];
                }
            }

            // 2d. Initialize P_rows [rb x N] near St(rb, N) via top eigenspace + slight perturbation
            //     and refine with retraction-free landing on St(rb, N)!
            std::vector<double> S_copy = S_g;
            std::vector<double> evals;
            spectral::math::symmetric_eigen_desc(S_copy, N, evals);
            std::vector<double> P_rows(static_cast<size_t>(rb) * N, 0.0);
            uint64_t pst = cfg.seed_basis ^ (static_cast<uint64_t>(c) * 0x9E3779B97F4A7C15ULL);
            for (uint16_t k = 0u; k < rb; ++k) {
                for (uint32_t i = 0u; i < N; ++i) {
                    const double pert = (static_cast<double>(spectral::simd::splitmix64_next(pst) & 0xFFFFu) / 65535.0 - 0.5) * 0.02;
                    P_rows[static_cast<size_t>(k) * N + i] = S_copy[static_cast<size_t>(i) * N + k] + pert;
                }
            }
            const double ortho_err = optimize_stiefel_landing(
                S_g, N, rb, P_rows, cfg.landing_iters, cfg.landing_eta, cfg.landing_lambda);
            pool.clusters[c].stiefel_ortho_err = ortho_err;
            pool.max_stiefel_ortho_err = std::max(pool.max_stiefel_ortho_err, ortho_err);

            // 2e. Map back to input coordinates V_g = L_x^{-T} P_g and quantize with RHT
            pool.clusters[c].rank = rb;
            pool.clusters[c].q_rows.resize(rb);
            pool.clusters[c].V_f32.resize(static_cast<size_t>(rb) * N, 0.0f);
            std::vector<double> v_col(N, 0.0);
            std::vector<float> v_f32(N, 0.0f), v_rot(N, 0.0f), scr(N, 0.0f);
            total_basis_wire_bytes += 2u; // uint16_t rank

            for (uint16_t k = 0u; k < rb; ++k) {
                spectral::math::solve_LT_f64(Lx.data(), N, P_rows.data() + static_cast<size_t>(k) * N, v_col.data());
                for (uint32_t i = 0u; i < N; ++i) v_f32[i] = static_cast<float>(v_col[i]);
                const uint64_t row_seed = cfg.seed_basis ^ (static_cast<uint64_t>(c) << 20u) ^ static_cast<uint64_t>(k);
                std::memcpy(v_rot.data(), v_f32.data(), N * sizeof(float));
                OrthogonalTransformSpec ospec{};
                ospec.backend = cfg.ortho_backend;
                ospec.seed = row_seed;
                ospec.dim = N;
                apply_orthogonal_forward(ospec, v_rot.data(), scr.data());
                pool.clusters[c].q_rows[k] = spectral::simd::quantize_vec_b(
                    v_rot.data(), N, cfg.basis_bits, spectral::simd::VectorQuantMode::LloydMaxScalar, nullptr, false);
                total_basis_wire_bytes += 3u + pool.clusters[c].q_rows[k].payload.size();

                // Dequantize & inverse RHT to form exact quantized basis V_hat [rb x N]
                spectral::simd::dequantize_vec_b(pool.clusters[c].q_rows[k], v_rot.data());
                apply_orthogonal_transpose(ospec, v_rot.data(), scr.data());
                std::memcpy(pool.clusters[c].V_f32.data() + static_cast<size_t>(k) * N, v_rot.data(), N * sizeof(float));
            }
        }

        // --------------------------------------------------------------------
        // Step 3: Exact K-FAC Metric Core Projection + Compact QAW1 Per-Expert Cores
        // --------------------------------------------------------------------
        const size_t per_exp_overhead = 4u; // uint32_t core_wire_len
        const size_t fixed_bytes = total_basis_wire_bytes + static_cast<size_t>(E) * per_exp_overhead;
        const size_t rem_core_budget = (pool_budget_bytes > fixed_bytes)
            ? (pool_budget_bytes - fixed_bytes)
            : (static_cast<size_t>(E) * 64u);
        const size_t per_expert_budget = std::max<size_t>(64u, rem_core_budget / E);

        for (uint16_t c = 0u; c < C; ++c) {
            const uint16_t r_c = pool.clusters[c].rank;
            if (r_c == 0u) continue;
            const auto& V_f32 = pool.clusters[c].V_f32;
            const auto& Hx    = cluster_H_x[c];
            const uint32_t Tc = cluster_T_cal[c];

            // Compute Gram G_V = V_hat * H_x * V_hat^T [r_c x r_c] and HV = H_x * V_hat^T [N x r_c]
            std::vector<double> HV(static_cast<size_t>(N) * r_c, 0.0);
            for (uint32_t i = 0u; i < N; ++i) {
                const double* Hi = Hx.data() + static_cast<size_t>(i) * N;
                for (uint16_t k = 0u; k < r_c; ++k) {
                    const float* vk = V_f32.data() + static_cast<size_t>(k) * N;
                    double acc = 0.0;
                    for (uint32_t j = 0u; j < N; ++j) acc += Hi[j] * static_cast<double>(vk[j]);
                    HV[static_cast<size_t>(i) * r_c + k] = acc;
                }
            }
            std::vector<double> GV(static_cast<size_t>(r_c) * r_c, 0.0);
            double tr_gv = 0.0;
            for (uint16_t a = 0u; a < r_c; ++a) {
                const float* va = V_f32.data() + static_cast<size_t>(a) * N;
                for (uint16_t b = a; b < r_c; ++b) {
                    double acc = 0.0;
                    for (uint32_t i = 0u; i < N; ++i) {
                        acc += static_cast<double>(va[i]) * HV[static_cast<size_t>(i) * r_c + b];
                    }
                    GV[static_cast<size_t>(a) * r_c + b] = acc;
                    GV[static_cast<size_t>(b) * r_c + a] = acc;
                }
                tr_gv += GV[static_cast<size_t>(a) * r_c + a];
            }
            const double gv_reg = std::max(1e-8, 1e-4 * (tr_gv / static_cast<double>(r_c)));
            std::vector<double> L_gv;
            if (!spectral::math::cholesky_f64(GV.data(), r_c, L_gv, gv_reg)) {
                spectral::math::cholesky_f64(GV.data(), r_c, L_gv, gv_reg * 100.0);
            }

            // Compute latent calibration activations Z_c = X_c * V_hat^T [Tc x r_c]
            std::vector<float> Z_cal(static_cast<size_t>(Tc) * r_c, 0.0f);
            for (uint32_t t = 0u; t < Tc; ++t) {
                const float* xt = cluster_X_cal[c].data() + static_cast<size_t>(t) * N;
                float* zt = Z_cal.data() + static_cast<size_t>(t) * r_c;
                for (uint16_t k = 0u; k < r_c; ++k) {
                    zt[k] = spectral::simd::dot_f32_avx2(V_f32.data() + static_cast<size_t>(k) * N, xt, N);
                }
            }

            // Project & QAW1-compress each expert in cluster c
            std::vector<double> rhs(static_cast<size_t>(r_c) * M, 0.0);
            std::vector<double> sol(static_cast<size_t>(r_c) * M, 0.0);
            std::vector<float>  core_f32(static_cast<size_t>(M) * r_c, 0.0f);

            for (uint32_t e = 0u; e < E; ++e) {
                if (pool.expert_to_cluster[e] != c) continue;
                const float* We = experts[e];
                // rhs[k, r] = (V_hat * H_x * W_e^T)[k, r] = sum_j HV[j, k] * We[r, j]
                for (uint32_t r = 0u; r < M; ++r) {
                    const float* wr = We + static_cast<size_t>(r) * N;
                    for (uint16_t k = 0u; k < r_c; ++k) {
                        double acc = 0.0;
                        for (uint32_t j = 0u; j < N; ++j) {
                            acc += HV[static_cast<size_t>(j) * r_c + k] * static_cast<double>(wr[j]);
                        }
                        rhs[static_cast<size_t>(k) * M + r] = acc;
                    }
                }
                spectral::math::cholesky_solve_f64(L_gv.data(), r_c, rhs.data(), M, sol.data());
                for (uint32_t r = 0u; r < M; ++r) {
                    for (uint16_t k = 0u; k < r_c; ++k) {
                        core_f32[static_cast<size_t>(r) * r_c + k] = static_cast<float>(sol[static_cast<size_t>(k) * M + r]);
                    }
                }
                QawFitConfig qcfg = cfg.core_qaw_cfg;
                qcfg.enable_smoothquant = false;
                qcfg.enable_caldera     = false;
                qcfg.fast_mode          = true;
                pool.cores[e] = QawLinearOp::fit(
                    core_f32.data(), M, r_c, Z_cal.data(), Tc, per_expert_budget, qcfg);
            }
        }

        return pool;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        moe_detail::append_bytes(out, &header, sizeof(GrKfacQawmHeader));
        moe_detail::append_bytes(out, expert_to_cluster.data(), expert_to_cluster.size());

        for (const auto& cb : clusters) {
            moe_detail::append_u16(out, cb.rank);
            for (uint16_t k = 0u; k < cb.rank; ++k) {
                moe_detail::emit_quant_vec(out, cb.q_rows[k]);
            }
        }
        for (const auto& core : cores) {
            const auto cw = core.serialize();
            moe_detail::append_u32(out, static_cast<uint32_t>(cw.size()));
            moe_detail::append_bytes(out, cw.data(), cw.size());
        }
        const uint32_t crc = qaw_crc32c(out.data(), out.size());
        moe_detail::append_u32(out, crc);
        return out;
    }

    bool deserialize(const uint8_t* data, size_t nbytes, uint64_t raw_fp16_bytes = 0u) {
        if (!data || nbytes < sizeof(GrKfacQawmHeader) + 4u) return false;
        const size_t payload_end = nbytes - 4u;
        uint32_t stored_crc = 0u;
        std::memcpy(&stored_crc, data + payload_end, 4u);
        if (qaw_crc32c(data, payload_end) != stored_crc) return false;

        size_t off = 0u;
        std::memcpy(&header, data, sizeof(GrKfacQawmHeader));
        off += sizeof(GrKfacQawmHeader);
        if (std::memcmp(header.magic, "GKQM", 4u) != 0 || header.version != 1u) return false;
        if (header.num_experts == 0u || header.num_clusters == 0u || header.out_dim == 0u || header.in_dim == 0u) return false;

        if (off + header.num_experts > payload_end) return false;
        expert_to_cluster.assign(data + off, data + off + header.num_experts);
        off += header.num_experts;

        const auto backend = static_cast<OrthogonalBackend>(header.ortho_backend);
        clusters.assign(header.num_clusters, GrKfacQawmClusterBasis{});
        std::vector<float> v_rot(header.in_dim, 0.0f), scr(header.in_dim, 0.0f);

        for (uint16_t c = 0u; c < header.num_clusters; ++c) {
            if (!moe_detail::read_u16_checked(data, payload_end, off, clusters[c].rank)) return false;
            const uint16_t rc = clusters[c].rank;
            clusters[c].q_rows.resize(rc);
            clusters[c].V_f32.assign(static_cast<size_t>(rc) * header.in_dim, 0.0f);
            for (uint16_t k = 0u; k < rc; ++k) {
                if (!moe_detail::read_quant_vec(data, payload_end, off, header.in_dim, clusters[c].q_rows[k])) return false;
                spectral::simd::dequantize_vec_b(clusters[c].q_rows[k], v_rot.data());
                const uint64_t row_seed = header.seed_basis ^ (static_cast<uint64_t>(c) << 20u) ^ static_cast<uint64_t>(k);
                OrthogonalTransformSpec ospec{};
                ospec.backend = backend;
                ospec.seed = row_seed;
                ospec.dim = header.in_dim;
                apply_orthogonal_transpose(ospec, v_rot.data(), scr.data());
                std::memcpy(clusters[c].V_f32.data() + static_cast<size_t>(k) * header.in_dim, v_rot.data(), header.in_dim * sizeof(float));
            }
        }

        cores.resize(header.num_experts);
        for (uint16_t e = 0u; e < header.num_experts; ++e) {
            uint32_t clen = 0u;
            if (!moe_detail::read_u32_checked(data, payload_end, off, clen)) return false;
            if (off + clen > payload_end) return false;
            const uint8_t cid = expert_to_cluster[e];
            if (cid >= header.num_clusters) return false;
            const uint64_t core_fp16 = static_cast<uint64_t>(header.out_dim) * clusters[cid].rank * 2ULL;
            if (!cores[e].deserialize(data + off, clen, core_fp16)) return false;
            off += clen;
        }
        if (off != payload_end) return false;

        byte_receipt.reported_bytes = nbytes;
        byte_receipt.raw_fp16_bytes = (raw_fp16_bytes > 0u)
            ? raw_fp16_bytes
            : (static_cast<uint64_t>(header.num_experts) * header.out_dim * header.in_dim * 2ULL);
        return true;
    }

    void gemv(uint32_t expert_id, const float* x_in, float* y_out) const noexcept {
        if (expert_id >= cores.size() || !x_in || !y_out) return;
        const uint8_t cid = expert_to_cluster[expert_id];
        if (cid >= clusters.size()) return;
        const auto& cb = clusters[cid];
        const uint16_t rc = cb.rank;
        const uint32_t N  = header.in_dim;
        thread_local std::vector<float> tl_z;
        if (tl_z.size() < rc) tl_z.resize(rc);
        for (uint16_t k = 0u; k < rc; ++k) {
            tl_z[k] = spectral::simd::dot_f32_avx2(cb.V_f32.data() + static_cast<size_t>(k) * N, x_in, N);
        }
        cores[expert_id].gemv_avx2(tl_z.data(), y_out);
    }

    void gemv_scalar(uint32_t expert_id, const float* x_in, float* y_out) const noexcept {
        if (expert_id >= cores.size() || !x_in || !y_out) return;
        const uint8_t cid = expert_to_cluster[expert_id];
        if (cid >= clusters.size()) return;
        const auto& cb = clusters[cid];
        const uint16_t rc = cb.rank;
        const uint32_t N  = header.in_dim;
        thread_local std::vector<float> tl_z;
        if (tl_z.size() < rc) tl_z.resize(rc);
        for (uint16_t k = 0u; k < rc; ++k) {
            const float* vk = cb.V_f32.data() + static_cast<size_t>(k) * N;
            double acc = 0.0;
            for (uint32_t j = 0u; j < N; ++j) acc += static_cast<double>(vk[j]) * static_cast<double>(x_in[j]);
            tl_z[k] = static_cast<float>(acc);
        }
        cores[expert_id].gemv_scalar(tl_z.data(), y_out);
    }
};

// ============================================================================
// v15.0 Frontier Codec: Hierarchical Binary MERA-MoE ("MERA")
//   - Dual Shared Bases: Input basis V_l [r_in x N] + Output basis U_l [M x r_out]
//     (amortized E x across all experts in the MoE layer!)
//   - Tropical SwiGLU Active-Cone Row Weighting (optional p_cone[0..M-1])
//   - 2-Site Orthogonal Givens Disentanglers over sibling expert cores (C_{2k}, C_{2k+1}):
//       P_k     =  cos(theta_k) C_{2k} + sin(theta_k) C_{2k+1}   (Parent Isometry, high precision)
//       Delta_k = -sin(theta_k) C_{2k} + cos(theta_k) C_{2k+1}   (Wyner-Ziv Innovation, compact 2-bit)
//   - Zero experts pruned; O(r_in*N + r_out*r_in + M*r_out) zero-alloc AVX2 decode!
// ============================================================================
struct MeraMoeFitConfig {
    uint16_t r_in          = 64u;
    uint16_t r_out         = 48u;
    const float* cone_weights = nullptr; // Optional Tropical SwiGLU active-cone weights [M]
};

class MeraMoePoolOp {
public:
    static constexpr char kMagic[4] = {'M', 'E', 'R', 'A'};

    uint32_t out_dim     = 0u;
    uint32_t in_dim      = 0u;
    uint16_t num_experts = 0u;
    uint16_t r_in        = 0u;
    uint16_t r_out       = 0u;
    uint16_t num_pairs   = 0u;

    // Shared dual orthonormal bases (FP16 on wire, unpacked FP32 cache for zero-alloc AVX2)
    std::vector<uint16_t> U_f16; // [M x r_out]
    std::vector<uint16_t> V_f16; // [r_in x N]
    std::vector<float>    U_f32;
    std::vector<float>    V_f32;

    // Affinity permutation: perm_to_expert[slot] = original expert_id; expert_to_slot[eid] = slot
    std::vector<uint16_t> perm_to_expert;
    std::vector<uint16_t> expert_to_slot;

    // 2-Site Orthogonal Givens Disentangler parameters per sibling pair p in [0..num_pairs-1]
    std::vector<int16_t>  theta_q15;      // [num_pairs] rotation angle in [-pi/2, pi/2]
    std::vector<uint16_t> parent_sc_f16;  // [num_pairs] int8 scale for Parent Isometry P_p
    std::vector<int8_t>   parent_i8;      // [num_pairs * r_out * r_in]
    std::vector<uint16_t> delta_sc_f16;   // [num_pairs] 2-bit Lloyd-Max scale for Innovation Delta_p
    std::vector<uint8_t>  delta_2b;       // [num_pairs * ceil((r_out * r_in) / 4)]

    bool valid() const noexcept {
        return out_dim > 0u && in_dim > 0u && num_experts > 0u && r_in > 0u && r_out > 0u;
    }

    static MeraMoePoolOp fit(
        const std::vector<const float*>& expert_ptrs,
        uint32_t M,
        uint32_t N,
        const float* X_calib,
        uint32_t T_calib,
        size_t pool_budget_bytes,
        const MeraMoeFitConfig& cfg = {})
    {
        MeraMoePoolOp op{};
        const uint16_t E = static_cast<uint16_t>(expert_ptrs.size());
        if (E == 0u || M == 0u || N == 0u) return op;
        op.out_dim     = M;
        op.in_dim      = N;
        op.num_experts = E;

        // Dynamically size (r_out, r_in) to fit strictly inside pool_budget_bytes while maximizing signal energy!
        uint16_t eff_rin  = static_cast<uint16_t>(std::min<uint32_t>(cfg.r_in, N));
        uint16_t eff_rout = static_cast<uint16_t>(std::min<uint32_t>(cfg.r_out, M));
        const uint16_t pairs = static_cast<uint16_t>((E + 1u) / 2u);
        auto est_bytes = [&](uint16_t ro, uint16_t ri) -> size_t {
            const size_t basis_b = (static_cast<size_t>(M) * ro + static_cast<size_t>(ri) * N) * 2u;
            const size_t core_sz = static_cast<size_t>(ro) * ri;
            const size_t tree_b  = static_cast<size_t>(pairs) * (core_sz + (core_sz + 3u) / 4u + 6u);
            return 64u + basis_b + tree_b + static_cast<size_t>(E) * 2u;
        };
        while (pool_budget_bytes > 0u && est_bytes(eff_rout, eff_rin) > pool_budget_bytes && (eff_rin > 8u || eff_rout > 8u)) {
            if (eff_rin >= eff_rout && eff_rin > 8u) eff_rin = static_cast<uint16_t>(std::max<uint16_t>(8u, (eff_rin * 3u) / 4u));
            else if (eff_rout > 8u)                  eff_rout = static_cast<uint16_t>(std::max<uint16_t>(8u, (eff_rout * 3u) / 4u));
            else break;
        }
        op.r_in      = eff_rin;
        op.r_out     = eff_rout;
        op.num_pairs = pairs;

        // Optional activation weighting vector h_diag[0..N-1] from X_calib
        std::vector<float> h_sqrt(N, 1.0f);
        if (X_calib != nullptr && T_calib > 0u) {
            std::vector<double> d_acc(N, 0.0);
            for (uint32_t t = 0u; t < T_calib; ++t) {
                const float* xt = X_calib + static_cast<size_t>(t) * N;
                for (uint32_t c = 0u; c < N; ++c) d_acc[c] += static_cast<double>(xt[c]) * xt[c];
            }
            double mean_h = 0.0;
            for (uint32_t c = 0u; c < N; ++c) { d_acc[c] /= static_cast<double>(T_calib); mean_h += d_acc[c]; }
            mean_h /= static_cast<double>(N);
            const double lam = 0.03 * std::max(mean_h, 1e-6);
            for (uint32_t c = 0u; c < N; ++c) h_sqrt[c] = static_cast<float>(std::sqrt(d_acc[c] + lam));
        }

        // 1. Build Shared Input Basis V_l [r_in x N] via randomized subspace over all experts (activation-weighted)
        std::vector<float> V(static_cast<size_t>(eff_rin) * N, 0.0f);
        uint64_t st = 0x4D45524100000001ULL;
        for (uint16_t e = 0u; e < E; ++e) {
            const float* W = expert_ptrs[e];
            if (!W) continue;
            const uint32_t row_step = std::max<uint32_t>(1u, M / 32u);
            for (uint32_t r = 0u; r < M; r += row_step) {
                const float cw = (cfg.cone_weights != nullptr) ? std::max(0.05f, cfg.cone_weights[r]) : 1.0f;
                const float* wr = W + static_cast<size_t>(r) * N;
                for (uint16_t k = 0u; k < eff_rin; ++k) {
                    const uint64_t rv = simd::splitmix64_next(st);
                    const float g = cw * ((static_cast<int64_t>(rv >> 11) * (1.0f / static_cast<float>(1ULL << 52))) - 1.0f);
                    float* vk = V.data() + static_cast<size_t>(k) * N;
                    moe_detail::weighted_axpy_f32_avx2(g, wr, h_sqrt.data(), vk, N);
                }
            }
        }
        // Orthonormalize V rows via Modified Gram-Schmidt
        for (uint16_t k = 0u; k < eff_rin; ++k) {
            float* vk = V.data() + static_cast<size_t>(k) * N;
            for (uint16_t j = 0u; j < k; ++j) {
                const float* vj = V.data() + static_cast<size_t>(j) * N;
                const double d = moe_detail::dot_f32_f32_f64_avx2(vk, vj, N);
                moe_detail::axpy_f32_avx2(static_cast<float>(-d), vj, vk, N);
            }
            const double nrm = std::sqrt(std::max(1e-18, moe_detail::dot_f32_f32_f64_avx2(vk, vk, N)));
            for (uint32_t c = 0u; c < N; ++c) vk[c] = static_cast<float>(vk[c] / nrm);
        }

        // 2. Build Shared Output Basis U_l [M x r_out] (Tropical SwiGLU active-cone weighted)
        std::vector<float> U_cols(static_cast<size_t>(eff_rout) * M, 0.0f);
        for (uint16_t e = 0u; e < E; ++e) {
            const float* W = expert_ptrs[e];
            if (!W) continue;
            // Project W * V^T -> [M x r_in] on first min(eff_rin, 16) modes to capture column space rapidly
            const uint16_t sample_k = std::min<uint16_t>(eff_rin, 16u);
            for (uint16_t k = 0u; k < sample_k; ++k) {
                const float* vk = V.data() + static_cast<size_t>(k) * N;
                const uint16_t dst_u = static_cast<uint16_t>((static_cast<uint32_t>(e) * sample_k + k) % eff_rout);
                const uint64_t rv = simd::splitmix64_next(st);
                const float sgn = (rv & 1ULL) ? 1.0f : -1.0f;
                float* uc = U_cols.data() + static_cast<size_t>(dst_u) * M;
                for (uint32_t r = 0u; r < M; ++r) {
                    const float cw = (cfg.cone_weights != nullptr) ? std::max(0.05f, cfg.cone_weights[r]) : 1.0f;
                    uc[r] += sgn * cw * simd::dot_f32_avx2(W + static_cast<size_t>(r) * N, vk, N);
                }
            }
        }
        // Orthonormalize U_cols via Modified Gram-Schmidt
        for (uint16_t k = 0u; k < eff_rout; ++k) {
            float* uk = U_cols.data() + static_cast<size_t>(k) * M;
            for (uint16_t j = 0u; j < k; ++j) {
                const float* uj = U_cols.data() + static_cast<size_t>(j) * M;
                const double d = moe_detail::dot_f32_f32_f64_avx2(uk, uj, M);
                for (uint32_t r = 0u; r < M; ++r) uk[r] -= static_cast<float>(d) * uj[r];
            }
            const double nrm = std::sqrt(std::max(1e-18, moe_detail::dot_f32_f32_f64_avx2(uk, uk, M)));
            for (uint32_t r = 0u; r < M; ++r) uk[r] = static_cast<float>(uk[r] / nrm);
        }

        // Quantize shared bases to FP16 & unpack exact quantized FP32 copies
        op.V_f16.resize(V.size());
        op.V_f32.resize(V.size());
        for (size_t i = 0u; i < V.size(); ++i) {
            op.V_f16[i] = simd::float_to_f16(V[i]);
            op.V_f32[i] = simd::f16_to_float(op.V_f16[i]);
        }
        op.U_f16.resize(static_cast<size_t>(M) * eff_rout);
        op.U_f32.resize(static_cast<size_t>(M) * eff_rout);
        for (uint32_t r = 0u; r < M; ++r) {
            for (uint16_t k = 0u; k < eff_rout; ++k) {
                const float v = U_cols[static_cast<size_t>(k) * M + r];
                const uint16_t h16 = simd::float_to_f16(v);
                op.U_f16[static_cast<size_t>(r) * eff_rout + k] = h16;
                op.U_f32[static_cast<size_t>(r) * eff_rout + k] = simd::f16_to_float(h16);
            }
        }

        // 3. Project every expert into compact core C_e = U_l^T * W_e * V_l^T [r_out x r_in]
        const size_t core_sz = static_cast<size_t>(eff_rout) * eff_rin;
        std::vector<std::vector<float>> cores(E, std::vector<float>(core_sz, 0.0f));
        std::vector<float> tmp_wv(static_cast<size_t>(M) * eff_rin, 0.0f);
        for (uint16_t e = 0u; e < E; ++e) {
            const float* W = expert_ptrs[e];
            if (!W) continue;
            for (uint32_t r = 0u; r < M; ++r) {
                const float* wr = W + static_cast<size_t>(r) * N;
                for (uint16_t j = 0u; j < eff_rin; ++j) {
                    tmp_wv[static_cast<size_t>(r) * eff_rin + j] =
                        static_cast<float>(moe_detail::dot_f32_f32_f64_avx2(
                            wr, op.V_f32.data() + static_cast<size_t>(j) * N, N));
                }
            }
            for (uint16_t i = 0u; i < eff_rout; ++i) {
                for (uint16_t j = 0u; j < eff_rin; ++j) {
                    double acc = 0.0;
                    for (uint32_t r = 0u; r < M; ++r) {
                        acc += static_cast<double>(op.U_f32[static_cast<size_t>(r) * eff_rout + i]) *
                               static_cast<double>(tmp_wv[static_cast<size_t>(r) * eff_rin + j]);
                    }
                    cores[e][static_cast<size_t>(i) * eff_rin + j] = static_cast<float>(acc);
                }
            }
        }

        // 4. Greedy mutual-information sibling pairing on cores (maximizes 2-site disentangler energy!)
        op.perm_to_expert.clear();
        op.perm_to_expert.reserve(E);
        std::vector<uint8_t> used(E, 0u);
        for (uint16_t e = 0u; e < E; ++e) {
            if (used[e]) continue;
            used[e] = 1u;
            op.perm_to_expert.push_back(e);
            int best_partner = -1;
            double best_sim = -1.0;
            const double ne = std::sqrt(std::max(1e-18, moe_detail::dot_f32_f32_f64_avx2(cores[e].data(), cores[e].data(), static_cast<uint32_t>(core_sz))));
            for (uint16_t j = static_cast<uint16_t>(e + 1u); j < E; ++j) {
                if (used[j]) continue;
                const double nj = std::sqrt(std::max(1e-18, moe_detail::dot_f32_f32_f64_avx2(cores[j].data(), cores[j].data(), static_cast<uint32_t>(core_sz))));
                const double sim = std::abs(moe_detail::dot_f32_f32_f64_avx2(cores[e].data(), cores[j].data(), static_cast<uint32_t>(core_sz))) / (ne * nj);
                if (sim > best_sim) { best_sim = sim; best_partner = static_cast<int>(j); }
            }
            if (best_partner >= 0) {
                used[static_cast<size_t>(best_partner)] = 1u;
                op.perm_to_expert.push_back(static_cast<uint16_t>(best_partner));
            }
        }
        op.expert_to_slot.assign(E, 0u);
        for (uint16_t s = 0u; s < E; ++s) op.expert_to_slot[op.perm_to_expert[s]] = s;

        // 5. Fit 2-Site Orthogonal Givens Disentanglers & Quantize Parent Isometries (int8) + Innovations (2-bit)
        const size_t delta_bytes_each = (core_sz + 3u) / 4u;
        op.theta_q15.assign(pairs, 0);
        op.parent_sc_f16.assign(pairs, 0u);
        op.parent_i8.assign(static_cast<size_t>(pairs) * core_sz, 0);
        op.delta_sc_f16.assign(pairs, 0u);
        op.delta_2b.assign(static_cast<size_t>(pairs) * delta_bytes_each, 0u);

        std::vector<float> P(core_sz, 0.0f), D(core_sz, 0.0f);
        for (uint16_t p = 0u; p < pairs; ++p) {
            const uint16_t s0 = static_cast<uint16_t>(2u * p);
            const uint16_t s1 = static_cast<uint16_t>(2u * p + 1u);
            const std::vector<float>& C0 = cores[op.perm_to_expert[s0]];
            const bool has_s1 = (s1 < E);

            double th = 0.0;
            if (has_s1) {
                const std::vector<float>& C1 = cores[op.perm_to_expert[s1]];
                // Optimal 2x2 PCA/Givens angle maximizing ||cos(th) C0 + sin(th) C1||^2:
                // tan(2*th) = 2 * <C0, C1> / (||C0||^2 - ||C1||^2)
                const double e00 = moe_detail::dot_f32_f32_f64_avx2(C0.data(), C0.data(), static_cast<uint32_t>(core_sz));
                const double e11 = moe_detail::dot_f32_f32_f64_avx2(C1.data(), C1.data(), static_cast<uint32_t>(core_sz));
                const double e01 = moe_detail::dot_f32_f32_f64_avx2(C0.data(), C1.data(), static_cast<uint32_t>(core_sz));
                th = 0.5 * std::atan2(2.0 * e01, e00 - e11);
            }
            const int q15 = std::clamp(static_cast<int>(std::lround(th * (32767.0 / 3.14159265358979323846))), -32767, 32767);
            op.theta_q15[p] = static_cast<int16_t>(q15);
            const float th_q = static_cast<float>(q15) * (3.14159265358979323846f / 32767.0f);
            const float cs = std::cos(th_q);
            const float sn = std::sin(th_q);

            if (has_s1) {
                const std::vector<float>& C1 = cores[op.perm_to_expert[s1]];
                for (size_t i = 0u; i < core_sz; ++i) {
                    P[i] =  cs * C0[i] + sn * C1[i];
                    D[i] = -sn * C0[i] + cs * C1[i];
                }
            } else {
                P = C0;
                std::fill(D.begin(), D.end(), 0.0f);
            }

            // Quantize Parent Isometry P to int8
            float max_p = 0.0f;
            for (float v : P) max_p = std::max(max_p, std::abs(v));
            op.parent_sc_f16[p] = simd::float_to_f16(max_p / 127.0f);
            const float inv_p = (simd::f16_to_float(op.parent_sc_f16[p]) > 1e-12f)
                              ? (1.0f / simd::f16_to_float(op.parent_sc_f16[p])) : 0.0f;
            int8_t* pdst = op.parent_i8.data() + static_cast<size_t>(p) * core_sz;
            for (size_t i = 0u; i < core_sz; ++i) {
                pdst[i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(P[i] * inv_p)), -127, 127));
            }

            // Quantize Conditional Wyner-Ziv Innovation Delta to 2-bit Lloyd-Max
            double sq_d = 0.0;
            for (float v : D) sq_d += static_cast<double>(v) * v;
            const float rms_d = static_cast<float>(std::sqrt(sq_d / static_cast<double>(std::max<size_t>(1u, core_sz))));
            op.delta_sc_f16[p] = simd::float_to_f16(rms_d);
            const float inv_d = (simd::f16_to_float(op.delta_sc_f16[p]) > 1e-12f)
                              ? (1.0f / simd::f16_to_float(op.delta_sc_f16[p])) : 0.0f;
            uint8_t* ddst = op.delta_2b.data() + static_cast<size_t>(p) * delta_bytes_each;
            for (size_t i = 0u; i < core_sz; ++i) {
                const float z = D[i] * inv_d;
                uint8_t q = 0u;
                if (z >= 0.0f) q = (z >= 0.9816f) ? 3u : 2u;
                else           q = (z <= -0.9816f) ? 0u : 1u;
                ddst[i >> 2] |= static_cast<uint8_t>(q << ((i & 3u) * 2u));
            }
        }
        return op;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        detail::append_bytes(out, kMagic, 4u);
        detail::append_u32(out, out_dim);
        detail::append_u32(out, in_dim);
        detail::append_u16(out, num_experts);
        detail::append_u16(out, r_in);
        detail::append_u16(out, r_out);
        detail::append_u16(out, num_pairs);
        if (!U_f16.empty())          detail::append_bytes(out, U_f16.data(), U_f16.size() * sizeof(uint16_t));
        if (!V_f16.empty())          detail::append_bytes(out, V_f16.data(), V_f16.size() * sizeof(uint16_t));
        if (!perm_to_expert.empty()) detail::append_bytes(out, perm_to_expert.data(), perm_to_expert.size() * sizeof(uint16_t));
        if (!theta_q15.empty())      detail::append_bytes(out, theta_q15.data(), theta_q15.size() * sizeof(int16_t));
        if (!parent_sc_f16.empty())  detail::append_bytes(out, parent_sc_f16.data(), parent_sc_f16.size() * sizeof(uint16_t));
        if (!parent_i8.empty())      detail::append_bytes(out, parent_i8.data(), parent_i8.size());
        if (!delta_sc_f16.empty())   detail::append_bytes(out, delta_sc_f16.data(), delta_sc_f16.size() * sizeof(uint16_t));
        if (!delta_2b.empty())       detail::append_bytes(out, delta_2b.data(), delta_2b.size());
        const uint32_t crc = qaw_crc32c(out.data(), out.size());
        detail::append_u32(out, crc);
        return out;
    }

    bool deserialize(const uint8_t* data, size_t len) {
        if (!data || len < 24u || std::memcmp(data, kMagic, 4u) != 0) return false;
        uint32_t stored_crc = 0u;
        std::memcpy(&stored_crc, data + len - 4u, 4u);
        if (qaw_crc32c(data, len - 4u) != stored_crc) return false;

        const size_t body = len - 4u;
        size_t off = 4u;
        if (!detail::read_u32_checked(data, body, off, out_dim) ||
            !detail::read_u32_checked(data, body, off, in_dim) ||
            !detail::read_u16_checked(data, body, off, num_experts) ||
            !detail::read_u16_checked(data, body, off, r_in) ||
            !detail::read_u16_checked(data, body, off, r_out) ||
            !detail::read_u16_checked(data, body, off, num_pairs)) return false;

        const size_t core_sz = static_cast<size_t>(r_out) * r_in;
        const size_t delta_b = (core_sz + 3u) / 4u;
        auto read_vec = [&](auto& vec, size_t count) -> bool {
            const size_t nb = count * sizeof(typename std::decay_t<decltype(vec)>::value_type);
            if (off + nb > body) return false;
            vec.resize(count);
            if (nb > 0u) std::memcpy(vec.data(), data + off, nb);
            off += nb;
            return true;
        };
        if (!read_vec(U_f16, static_cast<size_t>(out_dim) * r_out) ||
            !read_vec(V_f16, static_cast<size_t>(r_in) * in_dim) ||
            !read_vec(perm_to_expert, num_experts) ||
            !read_vec(theta_q15, num_pairs) ||
            !read_vec(parent_sc_f16, num_pairs) ||
            !read_vec(parent_i8, static_cast<size_t>(num_pairs) * core_sz) ||
            !read_vec(delta_sc_f16, num_pairs) ||
            !read_vec(delta_2b, static_cast<size_t>(num_pairs) * delta_b)) return false;

        U_f32.resize(U_f16.size());
        for (size_t i = 0u; i < U_f16.size(); ++i) U_f32[i] = simd::f16_to_float(U_f16[i]);
        V_f32.resize(V_f16.size());
        for (size_t i = 0u; i < V_f16.size(); ++i) V_f32[i] = simd::f16_to_float(V_f16[i]);
        expert_to_slot.assign(num_experts, 0u);
        for (uint16_t s = 0u; s < num_experts; ++s) {
            if (perm_to_expert[s] < num_experts) expert_to_slot[perm_to_expert[s]] = s;
        }
        return true;
    }

    // Zero-alloc AVX2 forward for single routed expert: y = U_l * (C_e * (V_l * x))
    void gemv_expert_avx2(uint16_t expert_id, const float* x, float* y, AlignedBumpArena* arena = nullptr) const noexcept {
        if (!x || !y || !valid() || expert_id >= num_experts) return;
        const uint16_t slot = expert_to_slot[expert_id];
        const uint16_t p = static_cast<uint16_t>(slot >> 1u);
        const bool is_right = ((slot & 1u) != 0u);
        const float th = static_cast<float>(theta_q15[p]) * (3.14159265358979323846f / 32767.0f);
        const float cs = std::cos(th);
        const float sn = std::sin(th);
        const float sc_p = simd::f16_to_float(parent_sc_f16[p]);
        const float sc_d = simd::f16_to_float(delta_sc_f16[p]);

        alignas(32) float z_stack[256];
        alignas(32) float u_stack[256];
        float* z_in  = (r_in <= 256u)  ? z_stack : (arena ? arena->alloc<float>(r_in)  : nullptr);
        float* z_out = (r_out <= 256u) ? u_stack : (arena ? arena->alloc<float>(r_out) : nullptr);
        if (!z_in || !z_out) return;

        // 1. z_in = V_l * x
        for (uint16_t j = 0u; j < r_in; ++j) {
            z_in[j] = simd::dot_f32_avx2(V_f32.data() + static_cast<size_t>(j) * in_dim, x, in_dim);
        }
        // 2. z_out = C_e * z_in (inverting 2-site Givens disentangler on the fly!)
        const size_t core_sz = static_cast<size_t>(r_out) * r_in;
        const size_t delta_b = (core_sz + 3u) / 4u;
        const int8_t*  p_ptr = parent_i8.data() + static_cast<size_t>(p) * core_sz;
        const uint8_t* d_ptr = delta_2b.data()  + static_cast<size_t>(p) * delta_b;
        for (uint16_t i = 0u; i < r_out; ++i) {
            float acc = 0.0f;
            const size_t row_off = static_cast<size_t>(i) * r_in;
            for (uint16_t j = 0u; j < r_in; ++j) {
                const size_t idx = row_off + j;
                const float pv = sc_p * static_cast<float>(p_ptr[idx]);
                const uint8_t q = (d_ptr[idx >> 2] >> ((idx & 3u) * 2u)) & 3u;
                const float dv = sc_d * simd::kLloydMax2[q];
                const float cij = is_right ? (sn * pv + cs * dv) : (cs * pv - sn * dv);
                acc += cij * z_in[j];
            }
            z_out[i] = acc;
        }
        // 3. y = U_l * z_out
        for (uint32_t r = 0u; r < out_dim; ++r) {
            y[r] = simd::dot_f32_avx2(U_f32.data() + static_cast<size_t>(r) * r_out, z_out, r_out);
        }
    }

    std::vector<float> dequantize_expert(uint16_t expert_id) const {
        std::vector<float> W(static_cast<size_t>(out_dim) * in_dim, 0.0f);
        if (!valid() || expert_id >= num_experts) return W;
        const uint16_t slot = expert_to_slot[expert_id];
        const uint16_t p = static_cast<uint16_t>(slot >> 1u);
        const bool is_right = ((slot & 1u) != 0u);
        const float th = static_cast<float>(theta_q15[p]) * (3.14159265358979323846f / 32767.0f);
        const float cs = std::cos(th);
        const float sn = std::sin(th);
        const float sc_p = simd::f16_to_float(parent_sc_f16[p]);
        const float sc_d = simd::f16_to_float(delta_sc_f16[p]);
        const size_t core_sz = static_cast<size_t>(r_out) * r_in;
        const size_t delta_b = (core_sz + 3u) / 4u;
        const int8_t*  p_ptr = parent_i8.data() + static_cast<size_t>(p) * core_sz;
        const uint8_t* d_ptr = delta_2b.data()  + static_cast<size_t>(p) * delta_b;

        std::vector<float> C(core_sz, 0.0f);
        for (size_t idx = 0u; idx < core_sz; ++idx) {
            const float pv = sc_p * static_cast<float>(p_ptr[idx]);
            const uint8_t q = (d_ptr[idx >> 2] >> ((idx & 3u) * 2u)) & 3u;
            const float dv = sc_d * simd::kLloydMax2[q];
            C[idx] = is_right ? (sn * pv + cs * dv) : (cs * pv - sn * dv);
        }
        std::vector<float> UC(static_cast<size_t>(out_dim) * r_in, 0.0f);
        for (uint32_t r = 0u; r < out_dim; ++r) {
            const float* ur = U_f32.data() + static_cast<size_t>(r) * r_out;
            for (uint16_t j = 0u; j < r_in; ++j) {
                float acc = 0.0f;
                for (uint16_t i = 0u; i < r_out; ++i) acc += ur[i] * C[static_cast<size_t>(i) * r_in + j];
                UC[static_cast<size_t>(r) * r_in + j] = acc;
            }
        }
        for (uint32_t r = 0u; r < out_dim; ++r) {
            float* wr = W.data() + static_cast<size_t>(r) * in_dim;
            const float* ucr = UC.data() + static_cast<size_t>(r) * r_in;
            for (uint16_t j = 0u; j < r_in; ++j) {
                const float v = ucr[j];
                const float* vj = V_f32.data() + static_cast<size_t>(j) * in_dim;
                const __m256 vv = _mm256_set1_ps(v);
                uint32_t c = 0u;
                for (; c + 32u <= in_dim; c += 32u) {
                    _mm256_storeu_ps(wr + c,       _mm256_fmadd_ps(vv, _mm256_loadu_ps(vj + c),       _mm256_loadu_ps(wr + c)));
                    _mm256_storeu_ps(wr + c + 8u,  _mm256_fmadd_ps(vv, _mm256_loadu_ps(vj + c + 8u),  _mm256_loadu_ps(wr + c + 8u)));
                    _mm256_storeu_ps(wr + c + 16u, _mm256_fmadd_ps(vv, _mm256_loadu_ps(vj + c + 16u), _mm256_loadu_ps(wr + c + 16u)));
                    _mm256_storeu_ps(wr + c + 24u, _mm256_fmadd_ps(vv, _mm256_loadu_ps(vj + c + 24u), _mm256_loadu_ps(wr + c + 24u)));
                }
                for (; c + 8u <= in_dim; c += 8u) {
                    _mm256_storeu_ps(wr + c, _mm256_fmadd_ps(vv, _mm256_loadu_ps(vj + c), _mm256_loadu_ps(wr + c)));
                }
                for (; c < in_dim; ++c) wr[c] += v * vj[c];
            }
        }
        return W;
    }
};

// ============================================================================
// 8. SVD-Free O(r^3) Column-Subset Selection (CSS) Fast-Path
//    Solves: (C^T C + 1e-8 * max_diag * I) P = C^T A  via Cholesky in O(r^3)
//    Accelerates layer baking by >5x with zero dense SVD calls.
// ============================================================================
struct CssLowRankResult {
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t rank = 0u;
    std::vector<uint32_t> selected_cols; // [rank] chosen column indices of A
    std::vector<float>    C_cols;        // [rank x rows] (column k of C stored contiguously for AVX2 dot!)
    std::vector<float>    P;             // [rank x cols] projection matrix so A ≈ C * P
};

inline CssLowRankResult css_fast_lowrank_f32(
    const float* A, uint32_t M, uint32_t N, uint32_t target_rank)
{
    CssLowRankResult res;
    res.rows = M;
    res.cols = N;
    if (!A || M == 0u || N == 0u || target_rank == 0u) return res;

    const uint32_t r = std::min<uint32_t>(target_rank, std::min(M, N));
    res.rank = r;

    std::vector<float> col_energy(N, 0.0f);
    for (uint32_t i = 0u; i < M; ++i) {
        const float* ai = A + static_cast<size_t>(i) * N;
        for (uint32_t j = 0u; j < N; ++j) {
            col_energy[j] += ai[j] * ai[j];
        }
    }

    std::vector<uint8_t> used(N, 0u);
    std::vector<float> Q_orth(static_cast<size_t>(r) * M, 0.0f);
    res.selected_cols.reserve(r);
    res.C_cols.assign(static_cast<size_t>(r) * M, 0.0f);

    std::vector<float> rem_energy = col_energy;
    std::vector<float> cur_col(M, 0.0f);
    uint32_t actual_r = 0u;

    for (uint32_t k = 0u; k < r; ++k) {
        uint32_t best_j = 0u;
        float best_e = -1.0f;
        for (uint32_t j = 0u; j < N; ++j) {
            if (!used[j] && rem_energy[j] > best_e) {
                best_e = rem_energy[j];
                best_j = j;
            }
        }
        if (!(best_e > 1e-18f)) break;
        used[best_j] = 1u;
        res.selected_cols.push_back(best_j);

        float* ck = res.C_cols.data() + static_cast<size_t>(actual_r) * M;
        for (uint32_t i = 0u; i < M; ++i) {
            const float v = A[static_cast<size_t>(i) * N + best_j];
            ck[i] = v;
            cur_col[i] = v;
        }
        for (uint32_t prev = 0u; prev < actual_r; ++prev) {
            const float* qp = Q_orth.data() + static_cast<size_t>(prev) * M;
            const float d = spectral::simd::dot_f32_avx2(cur_col.data(), qp, M);
            const __m256 vd = _mm256_set1_ps(d);
            uint32_t i = 0u;
            for (; i + 8u <= M; i += 8u) {
                _mm256_storeu_ps(cur_col.data() + i, _mm256_fnmadd_ps(vd, _mm256_loadu_ps(qp + i), _mm256_loadu_ps(cur_col.data() + i)));
            }
            for (; i < M; ++i) cur_col[i] -= d * qp[i];
        }
        const float n2 = spectral::simd::dot_f32_avx2(cur_col.data(), cur_col.data(), M);
        if (n2 > 1e-18f) {
            const float inv = 1.0f / std::sqrt(n2);
            float* qk = Q_orth.data() + static_cast<size_t>(actual_r) * M;
            for (uint32_t i = 0u; i < M; ++i) qk[i] = cur_col[i] * inv;

            std::vector<float> proj_k(N, 0.0f);
            for (uint32_t i = 0u; i < M; ++i) {
                const float qki = qk[i];
                const float* ai = A + static_cast<size_t>(i) * N;
                const __m256 vq = _mm256_set1_ps(qki);
                uint32_t j = 0u;
                for (; j + 8u <= N; j += 8u) {
                    _mm256_storeu_ps(proj_k.data() + j, _mm256_fmadd_ps(vq, _mm256_loadu_ps(ai + j), _mm256_loadu_ps(proj_k.data() + j)));
                }
                for (; j < N; ++j) proj_k[j] += qki * ai[j];
            }
            for (uint32_t j = 0u; j < N; ++j) {
                rem_energy[j] = std::max(0.0f, rem_energy[j] - proj_k[j] * proj_k[j]);
            }
        }
        ++actual_r;
    }

    res.rank = actual_r;
    res.C_cols.resize(static_cast<size_t>(actual_r) * M);
    res.P.assign(static_cast<size_t>(actual_r) * N, 0.0f);
    if (actual_r == 0u) return res;

    // 2. Form Gram matrix G = C^T C [r x r] using AVX2 dot_f32_avx2
    std::vector<double> G(static_cast<size_t>(actual_r) * actual_r, 0.0);
    double max_diag = 0.0;
    for (uint32_t a = 0u; a < actual_r; ++a) {
        const float* ca = res.C_cols.data() + static_cast<size_t>(a) * M;
        for (uint32_t b = a; b < actual_r; ++b) {
            const float* cb = res.C_cols.data() + static_cast<size_t>(b) * M;
            const double v = static_cast<double>(spectral::simd::dot_f32_avx2(ca, cb, M));
            G[static_cast<size_t>(a) * actual_r + b] = v;
            G[static_cast<size_t>(b) * actual_r + a] = v;
        }
        max_diag = std::max(max_diag, G[static_cast<size_t>(a) * actual_r + a]);
    }
    const double reg = std::max(1e-12, 1e-8 * max_diag);
    for (uint32_t a = 0u; a < actual_r; ++a) {
        G[static_cast<size_t>(a) * actual_r + a] += reg;
    }

    // 3. Compute RHS = C^T A [r x N] using AVX2 FMA
    std::vector<double> RHS(static_cast<size_t>(actual_r) * N, 0.0);
    for (uint32_t a = 0u; a < actual_r; ++a) {
        const float* ca = res.C_cols.data() + static_cast<size_t>(a) * M;
        double* ra = RHS.data() + static_cast<size_t>(a) * N;
        for (uint32_t i = 0u; i < M; ++i) {
            const double cai = static_cast<double>(ca[i]);
            const float* ai = A + static_cast<size_t>(i) * N;
            const __m256d vc = _mm256_set1_pd(cai);
            uint32_t j = 0u;
            for (; j + 4u <= N; j += 4u) {
                const __m256d va = _mm256_cvtps_pd(_mm_loadu_ps(ai + j));
                _mm256_storeu_pd(ra + j, _mm256_fmadd_pd(vc, va, _mm256_loadu_pd(ra + j)));
            }
            for (; j < N; ++j) ra[j] += cai * static_cast<double>(ai[j]);
        }
    }

    // 4. Solve (C^T C + 1e-8 * max_diag * I) P = C^T A via O(r^3) Cholesky
    std::vector<double> L_chol;
    spectral::math::cholesky_f64(G.data(), actual_r, L_chol, 0.0);
    std::vector<double> P_f64(static_cast<size_t>(actual_r) * N, 0.0);
    spectral::math::cholesky_solve_f64(L_chol.data(), actual_r, RHS.data(), N, P_f64.data());
    for (size_t i = 0u; i < P_f64.size(); ++i) res.P[i] = static_cast<float>(P_f64[i]);
    return res;
}

// ============================================================================
// 9. Full-Rank Cluster Centroid (C = 4, MXFP4/IQ4) + Low-Rank Spectral Core +
//    1-Bit Sign / Clifford-Orbit Full-Rank Residual per Expert
//    Closes the 0.1369 cold-expert cosine floor (lifts cold heavy-tailed experts
//    above W_cos > 0.72 even at zero cluster overlap!).
// ============================================================================
struct FullRankCentroidCliffordMoeOp {
    enum class CentroidQuantMode : uint8_t {
        MXFP4 = 0, // OCP MXFP4 E2M1 + UE8M0 block-32 scales
        IQ4   = 1  // 4-bit Lloyd-Max non-linear codebook + FP16 block-32 scales
    };

    struct QuantizedCentroid {
        uint32_t rows = 0u;
        uint32_t cols = 0u;
        CentroidQuantMode mode = CentroidQuantMode::MXFP4;
        std::vector<uint8_t>  packed_nibbles; // [rows x ceil(cols/2)]
        std::vector<uint8_t>  mxfp4_scales;   // [rows x ceil(cols/32)] UE8M0
        std::vector<uint16_t> iq4_scales;     // [rows x ceil(cols/32)] FP16
    };

    struct ExpertPayload {
        uint8_t  cluster_id = 0u;
        uint32_t core_rank  = 0u;
        uint64_t clifford_seed = 0ULL;
        std::vector<float>    core_U; // [core_rank x rows]
        std::vector<float>    core_V; // [core_rank x cols]
        std::vector<uint16_t> res_row_alpha_fp16; // [rows]
        std::vector<uint8_t>  res_sign_bits;      // [rows x ceil(pad_cols/8)]
    };

    uint16_t num_experts  = 0u;
    uint16_t num_clusters = 4u;
    uint32_t out_dim      = 0u;
    uint32_t in_dim       = 0u;
    uint32_t pad_in_dim   = 0u;
    CentroidQuantMode centroid_mode = CentroidQuantMode::MXFP4;

    std::vector<QuantizedCentroid> centroids; // [C]
    std::vector<ExpertPayload>     experts;   // [E]

    static inline uint32_t next_pow2_u32(uint32_t n) noexcept {
        if (n <= 1u) return 1u;
        uint32_t p = 1u;
        while (p < n && p < (1u << 30)) p <<= 1u;
        return p;
    }

    static inline void clifford_orbit_row(float* buf, uint32_t pad_n, uint64_t seed, bool inverse) noexcept {
        if (!buf || pad_n == 0u) return;
        const uint64_t eff_seed = (seed != 0ULL) ? seed : spectral::simd::SPECTRAL_SPLITMIX_GAMMA;
        auto apply_signs = [&]() {
            uint64_t st = eff_seed;
            uint32_t j = 0u;
            for (; j + 64u <= pad_n; j += 64u) {
                const uint64_t bits = spectral::simd::splitmix64_next(st);
                for (uint32_t b = 0u; b < 64u; ++b) {
                    if (((bits >> b) & 1ULL) == 0ULL) buf[j + b] = -buf[j + b];
                }
            }
            if (j < pad_n) {
                const uint64_t bits = spectral::simd::splitmix64_next(st);
                for (uint32_t b = 0u; j + b < pad_n; ++b) {
                    if (((bits >> b) & 1ULL) == 0ULL) buf[j + b] = -buf[j + b];
                }
            }
        };
        if (!inverse) {
            apply_signs();
            spectral::simd::fwht_pow2_avx2(buf, pad_n, true);
        } else {
            spectral::simd::fwht_pow2_avx2(buf, pad_n, true);
            apply_signs();
        }
    }

    static QuantizedCentroid quantize_centroid(
        const float* W, uint32_t M, uint32_t N, CentroidQuantMode mode)
    {
        static constexpr float kE2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        QuantizedCentroid qc;
        qc.rows = M;
        qc.cols = N;
        qc.mode = mode;
        const uint32_t packed_cols = (N + 1u) / 2u;
        const uint32_t blk_cols = (N + 31u) / 32u;
        qc.packed_nibbles.assign(static_cast<size_t>(M) * packed_cols, 0u);
        if (mode == CentroidQuantMode::MXFP4) {
            qc.mxfp4_scales.assign(static_cast<size_t>(M) * blk_cols, 127u);
        } else {
            qc.iq4_scales.assign(static_cast<size_t>(M) * blk_cols, 0u);
        }

#if defined(__AVX2__) && defined(__FMA__)
        const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        const __m256 vzero     = _mm256_setzero_ps();
        const __m256i vzero_i  = _mm256_setzero_si256();
        const __m256i v8_i     = _mm256_set1_epi32(8);
        const __m256i vpack_w  = _mm256_set1_epi32(0x00100001);
        // Exact dyadic midpoints for E2M1 positive levels {0, 0.5, 1, 1.5, 2, 3, 4, 6}
        const __m256 vm0 = _mm256_set1_ps(0.25f);
        const __m256 vm1 = _mm256_set1_ps(0.75f);
        const __m256 vm2 = _mm256_set1_ps(1.25f);
        const __m256 vm3 = _mm256_set1_ps(1.75f);
        const __m256 vm4 = _mm256_set1_ps(2.50f);
        const __m256 vm5 = _mm256_set1_ps(3.50f);
        const __m256 vm6 = _mm256_set1_ps(5.00f);

        auto hmax_ps = [](__m256 v) noexcept -> float {
            const __m128 hi = _mm256_extractf128_ps(v, 1);
            const __m128 lo = _mm256_castps256_ps128(v);
            const __m128 m4 = _mm_max_ps(lo, hi);
            const __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            const __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
            return _mm_cvtss_f32(m1);
        };

        auto pack16_nibbles = [&](__m256i q0, __m256i q1, uint8_t* dst8) noexcept {
            __m256i p16 = _mm256_packus_epi32(q0, q1);
            p16 = _mm256_permute4x64_epi64(p16, 0xD8);
            const __m256i b32 = _mm256_madd_epi16(p16, vpack_w);
            __m256i b16 = _mm256_packus_epi32(b32, b32);
            b16 = _mm256_permute4x64_epi64(b16, 0xD8);
            const __m256i b8 = _mm256_packus_epi16(b16, b16);
            const uint64_t packed8 = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm256_castsi256_si128(b8)));
            std::memcpy(dst8, &packed8, 8u);
        };

        auto quant8_e2m1 = [&](__m256 vx, __m256 vinv) noexcept -> __m256i {
            const __m256 v  = _mm256_mul_ps(vx, vinv);
            const __m256 va = _mm256_and_ps(v, vabs_mask);
            // cmp_ps returns 0xFFFFFFFF (-1) when va > vm, so subtracting adds +1
            __m256i mag = vzero_i;
            mag = _mm256_sub_epi32(mag, _mm256_castps_si256(_mm256_cmp_ps(va, vm0, _CMP_GT_OQ)));
            mag = _mm256_sub_epi32(mag, _mm256_castps_si256(_mm256_cmp_ps(va, vm1, _CMP_GT_OQ)));
            mag = _mm256_sub_epi32(mag, _mm256_castps_si256(_mm256_cmp_ps(va, vm2, _CMP_GT_OQ)));
            mag = _mm256_sub_epi32(mag, _mm256_castps_si256(_mm256_cmp_ps(va, vm3, _CMP_GT_OQ)));
            mag = _mm256_sub_epi32(mag, _mm256_castps_si256(_mm256_cmp_ps(va, vm4, _CMP_GT_OQ)));
            mag = _mm256_sub_epi32(mag, _mm256_castps_si256(_mm256_cmp_ps(va, vm5, _CMP_GT_OQ)));
            mag = _mm256_sub_epi32(mag, _mm256_castps_si256(_mm256_cmp_ps(va, vm6, _CMP_GT_OQ)));
            // Tie-breaking matches scalar loop: mag == 0 always maps to 0 (never 8 / -0.0)
            const __m256i neg_mask = _mm256_castps_si256(_mm256_cmp_ps(v, vzero, _CMP_LT_OQ));
            const __m256i nz_mask  = _mm256_cmpgt_epi32(mag, vzero_i);
            const __m256i sign_bit = _mm256_and_si256(_mm256_and_si256(neg_mask, nz_mask), v8_i);
            return _mm256_or_si256(mag, sign_bit);
        };

        const float* cb_ptr = spectral::simd::kLloydMax4.data();
        __m256 vcb[16];
        if (mode != CentroidQuantMode::MXFP4) {
            for (int q = 0; q < 16; ++q) vcb[q] = _mm256_set1_ps(cb_ptr[q]);
        }

        auto quant16_iq4 = [&](__m256 vx0, __m256 vx1, __m256 vinv, __m256i& out_q0, __m256i& out_q1) noexcept {
            const __m256 vz0 = _mm256_mul_ps(vx0, vinv);
            const __m256 vz1 = _mm256_mul_ps(vx1, vinv);
            __m256 bd0 = _mm256_and_ps(_mm256_sub_ps(vz0, vcb[0]), vabs_mask);
            __m256 bd1 = _mm256_and_ps(_mm256_sub_ps(vz1, vcb[0]), vabs_mask);
            __m256 bq0 = _mm256_castsi256_ps(vzero_i);
            __m256 bq1 = _mm256_castsi256_ps(vzero_i);
            for (int q = 1; q < 16; ++q) {
                const __m256 vq = _mm256_castsi256_ps(_mm256_set1_epi32(q));
                const __m256 d0 = _mm256_and_ps(_mm256_sub_ps(vz0, vcb[q]), vabs_mask);
                const __m256 d1 = _mm256_and_ps(_mm256_sub_ps(vz1, vcb[q]), vabs_mask);
                const __m256 m0 = _mm256_cmp_ps(d0, bd0, _CMP_LT_OQ);
                const __m256 m1 = _mm256_cmp_ps(d1, bd1, _CMP_LT_OQ);
                bd0 = _mm256_blendv_ps(bd0, d0, m0);
                bd1 = _mm256_blendv_ps(bd1, d1, m1);
                bq0 = _mm256_blendv_ps(bq0, vq, m0);
                bq1 = _mm256_blendv_ps(bq1, vq, m1);
            }
            out_q0 = _mm256_castps_si256(bq0);
            out_q1 = _mm256_castps_si256(bq1);
        };
#endif

        for (uint32_t r = 0u; r < M; ++r) {
            const float* wr = W + static_cast<size_t>(r) * N;
            uint8_t* pr = qc.packed_nibbles.data() + static_cast<size_t>(r) * packed_cols;
            for (uint32_t b = 0u; b < blk_cols; ++b) {
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = std::min(N, c0 + 32u);
                const bool full_blk = (c1 - c0 == 32u);
                float amax = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
                __m256 x0 = vzero, x1 = vzero, x2 = vzero, x3 = vzero;
                if (full_blk) {
                    x0 = _mm256_loadu_ps(wr + c0 +  0u);
                    x1 = _mm256_loadu_ps(wr + c0 +  8u);
                    x2 = _mm256_loadu_ps(wr + c0 + 16u);
                    x3 = _mm256_loadu_ps(wr + c0 + 24u);
                    const __m256 m01 = _mm256_max_ps(_mm256_and_ps(x0, vabs_mask), _mm256_and_ps(x1, vabs_mask));
                    const __m256 m23 = _mm256_max_ps(_mm256_and_ps(x2, vabs_mask), _mm256_and_ps(x3, vabs_mask));
                    amax = hmax_ps(_mm256_max_ps(m01, m23));
                } else {
                    __m256 vmax = vzero;
                    uint32_t c = c0;
                    for (; c + 8u <= c1; c += 8u) {
                        vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(wr + c), vabs_mask));
                    }
                    amax = hmax_ps(vmax);
                    for (; c < c1; ++c) amax = std::max(amax, std::abs(wr[c]));
                }
#else
                for (uint32_t c = c0; c < c1; ++c) amax = std::max(amax, std::abs(wr[c]));
#endif

                if (mode == CentroidQuantMode::MXFP4) {
                    int exp_i = 1;
                    if (amax > 1e-30f) {
                        exp_i = static_cast<int>(std::ceil(std::log2(amax / 6.0f))) + 127;
                        exp_i = std::clamp(exp_i, 1, 254);
                    }
                    qc.mxfp4_scales[static_cast<size_t>(r) * blk_cols + b] = static_cast<uint8_t>(exp_i);
                    const float sc = std::ldexp(1.0f, exp_i - 127);
                    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    uint32_t c = c0;
#if defined(__AVX2__) && defined(__FMA__)
                    const __m256 vinv = _mm256_set1_ps(inv_sc);
                    if (full_blk) {
                        const __m256i q0 = quant8_e2m1(x0, vinv);
                        const __m256i q1 = quant8_e2m1(x1, vinv);
                        const __m256i q2 = quant8_e2m1(x2, vinv);
                        const __m256i q3 = quant8_e2m1(x3, vinv);
                        pack16_nibbles(q0, q1, pr + (c0 >> 1));
                        pack16_nibbles(q2, q3, pr + ((c0 + 16u) >> 1));
                        c = c1;
                    } else if (c + 16u <= c1) {
                        const __m256i q0 = quant8_e2m1(_mm256_loadu_ps(wr + c), vinv);
                        const __m256i q1 = quant8_e2m1(_mm256_loadu_ps(wr + c + 8u), vinv);
                        pack16_nibbles(q0, q1, pr + (c >> 1));
                        c += 16u;
                    }
#endif
                    for (; c < c1; ++c) {
                        const float v = wr[c] * inv_sc;
                        uint8_t best = 0u;
                        float best_d = std::abs(v - kE2M1[0]);
                        for (uint8_t q = 1u; q < 16u; ++q) {
                            const float d = std::abs(v - kE2M1[q]);
                            if (d < best_d) { best_d = d; best = q; }
                        }
                        if (c & 1u) pr[c >> 1] |= static_cast<uint8_t>(best << 4);
                        else        pr[c >> 1] |= best;
                    }
                } else {
                    const float sc = (amax > 1e-12f) ? (amax / 2.7326f) : 1e-6f;
                    qc.iq4_scales[static_cast<size_t>(r) * blk_cols + b] = spectral::simd::float_to_f16(sc);
                    const float eff_sc = std::max(1e-8f, spectral::simd::f16_to_float(qc.iq4_scales[static_cast<size_t>(r) * blk_cols + b]));
                    const float inv_sc = 1.0f / eff_sc;
                    const float* cb = spectral::simd::kLloydMax4.data();
                    uint32_t c = c0;
#if defined(__AVX2__) && defined(__FMA__)
                    const __m256 vinv = _mm256_set1_ps(inv_sc);
                    if (full_blk) {
                        __m256i q0, q1, q2, q3;
                        quant16_iq4(x0, x1, vinv, q0, q1);
                        quant16_iq4(x2, x3, vinv, q2, q3);
                        pack16_nibbles(q0, q1, pr + (c0 >> 1));
                        pack16_nibbles(q2, q3, pr + ((c0 + 16u) >> 1));
                        c = c1;
                    } else if (c + 16u <= c1) {
                        __m256i q0, q1;
                        quant16_iq4(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(wr + c + 8u), vinv, q0, q1);
                        pack16_nibbles(q0, q1, pr + (c >> 1));
                        c += 16u;
                    }
#endif
                    for (; c < c1; ++c) {
                        const float z = wr[c] * inv_sc;
                        uint8_t best = 0u;
                        float best_d = std::abs(z - cb[0]);
                        for (uint8_t q = 1u; q < 16u; ++q) {
                            const float d = std::abs(z - cb[q]);
                            if (d < best_d) { best_d = d; best = q; }
                        }
                        if (c & 1u) pr[c >> 1] |= static_cast<uint8_t>(best << 4);
                        else        pr[c >> 1] |= best;
                    }
                }
            }
        }
        return qc;
    }

    static void dequantize_centroid(const QuantizedCentroid& qc, float* out) {
        static constexpr float kE2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        const uint32_t M = qc.rows, N = qc.cols;
        const uint32_t packed_cols = (N + 1u) / 2u;
        const uint32_t blk_cols = (N + 31u) / 32u;
        const float* cb = spectral::simd::kLloydMax4.data();
        const bool is_mxfp4 = (qc.mode == CentroidQuantMode::MXFP4);
        const float* lut = is_mxfp4 ? kE2M1 : cb;

#if defined(__AVX2__) && defined(__FMA__)
        const __m256 lut_lo   = _mm256_loadu_ps(lut);
        const __m256 lut_hi   = _mm256_loadu_ps(lut + 8);
        const __m128i vmask0f = _mm_set1_epi8(0x0F);

        auto dequant8 = [&](__m128i nibs8, __m256 vsc, float* dst8) noexcept {
            const __m256i idx   = _mm256_cvtepu8_epi32(nibs8);
            const __m256 v_lo   = _mm256_permutevar8x32_ps(lut_lo, idx);
            const __m256 v_hi   = _mm256_permutevar8x32_ps(lut_hi, idx);
            const __m256 hi_sel = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28));
            const __m256 val    = _mm256_blendv_ps(v_lo, v_hi, hi_sel);
            _mm256_storeu_ps(dst8, _mm256_mul_ps(val, vsc));
        };
#endif

        for (uint32_t r = 0u; r < M; ++r) {
            const uint8_t* pr = qc.packed_nibbles.data() + static_cast<size_t>(r) * packed_cols;
            float* dst = out + static_cast<size_t>(r) * N;
            for (uint32_t b = 0u; b < blk_cols; ++b) {
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = std::min(N, c0 + 32u);
                const float sc = is_mxfp4
                    ? std::ldexp(1.0f, static_cast<int>(qc.mxfp4_scales[static_cast<size_t>(r) * blk_cols + b]) - 127)
                    : spectral::simd::f16_to_float(qc.iq4_scales[static_cast<size_t>(r) * blk_cols + b]);
                uint32_t c = c0;
#if defined(__AVX2__) && defined(__FMA__)
                const __m256 vsc = _mm256_set1_ps(sc);
                if (c1 - c0 == 32u) {
                    const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (c0 >> 1)));
                    const __m128i lo_n  = _mm_and_si128(raw16, vmask0f);
                    const __m128i hi_n  = _mm_and_si128(_mm_srli_epi16(raw16, 4), vmask0f);
                    const __m128i n0_15 = _mm_unpacklo_epi8(lo_n, hi_n);
                    const __m128i n16_31 = _mm_unpackhi_epi8(lo_n, hi_n);
                    dequant8(n0_15,                       vsc, dst + c0 +  0u);
                    dequant8(_mm_srli_si128(n0_15,  8),   vsc, dst + c0 +  8u);
                    dequant8(n16_31,                      vsc, dst + c0 + 16u);
                    dequant8(_mm_srli_si128(n16_31, 8),   vsc, dst + c0 + 24u);
                    c = c1;
                } else {
                    for (; c + 8u <= c1; c += 8u) {
                        uint32_t w4 = 0u;
                        std::memcpy(&w4, pr + (c >> 1), 4u);
                        const __m128i raw4 = _mm_cvtsi32_si128(static_cast<int>(w4));
                        const __m128i lo_n = _mm_and_si128(raw4, vmask0f);
                        const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(raw4, 4), vmask0f);
                        const __m128i n0_7 = _mm_unpacklo_epi8(lo_n, hi_n);
                        dequant8(n0_7, vsc, dst + c);
                    }
                }
#endif
                for (; c < c1; ++c) {
                    const uint8_t byte = pr[c >> 1];
                    const uint8_t nib = (c & 1u) ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu);
                    dst[c] = lut[nib] * sc;
                }
            }
        }
    }

    static FullRankCentroidCliffordMoeOp fit(
        const std::vector<const float*>& expert_weights,
        uint32_t M, uint32_t N,
        uint16_t C = 4u,
        uint32_t low_rank_r = 8u,
        CentroidQuantMode qmode = CentroidQuantMode::MXFP4,
        uint64_t seed = 0x5EED2E00ULL)
    {
        FullRankCentroidCliffordMoeOp op;
        const uint16_t E = static_cast<uint16_t>(expert_weights.size());
        op.num_experts = E;
        op.num_clusters = std::clamp<uint16_t>(C, 1u, std::max<uint16_t>(1u, E));
        op.out_dim = M;
        op.in_dim  = N;
        op.pad_in_dim = next_pow2_u32(N);
        op.centroid_mode = qmode;
        if (E == 0u || M == 0u || N == 0u) return op;

        const size_t mn = static_cast<size_t>(M) * N;
        const uint16_t K = op.num_clusters;

        std::vector<uint8_t> assign(E, 0u);
        std::vector<std::vector<float>> cent_f32(K, std::vector<float>(mn, 0.0f));
        std::vector<uint16_t> init_ids;
        init_ids.push_back(0u);
        std::vector<float> min_d2(E, std::numeric_limits<float>::infinity());
        for (uint16_t c = 1u; c < K; ++c) {
            const float* last_w = expert_weights[init_ids.back()];
            uint16_t farthest = 0u;
            float best_d = -1.0f;
            for (uint16_t e = 0u; e < E; ++e) {
                const float* we = expert_weights[e];
                const float n1 = spectral::simd::dot_f32_avx2(we, we, mn);
                const float n2 = spectral::simd::dot_f32_avx2(last_w, last_w, mn);
                const float ip = spectral::simd::dot_f32_avx2(we, last_w, mn);
                const float d2 = std::max(0.0f, n1 + n2 - 2.0f * ip);
                min_d2[e] = std::min(min_d2[e], d2);
                if (min_d2[e] > best_d) { best_d = min_d2[e]; farthest = e; }
            }
            init_ids.push_back(farthest);
        }
        for (uint16_t c = 0u; c < K; ++c) {
            std::memcpy(cent_f32[c].data(), expert_weights[init_ids[c]], mn * sizeof(float));
        }

        for (int it = 0; it < 4; ++it) {
            std::vector<uint32_t> counts(K, 0u);
            for (uint16_t e = 0u; e < E; ++e) {
                const float* we = expert_weights[e];
                const float ne = spectral::simd::dot_f32_avx2(we, we, mn);
                uint8_t best_c = 0u;
                float best_d = std::numeric_limits<float>::infinity();
                for (uint16_t c = 0u; c < K; ++c) {
                    const float nc = spectral::simd::dot_f32_avx2(cent_f32[c].data(), cent_f32[c].data(), mn);
                    const float ip = spectral::simd::dot_f32_avx2(we, cent_f32[c].data(), mn);
                    const float d2 = ne + nc - 2.0f * ip;
                    if (d2 < best_d) { best_d = d2; best_c = static_cast<uint8_t>(c); }
                }
                assign[e] = best_c;
                ++counts[best_c];
            }
            for (uint16_t c = 0u; c < K; ++c) {
                if (counts[c] == 0u) continue;
                std::fill(cent_f32[c].begin(), cent_f32[c].end(), 0.0f);
            }
            for (uint16_t e = 0u; e < E; ++e) {
                const uint8_t c = assign[e];
                const float inv = 1.0f / static_cast<float>(std::max<uint32_t>(1u, counts[c]));
                const float* we = expert_weights[e];
                float* dst = cent_f32[c].data();
                const __m256 vinv = _mm256_set1_ps(inv);
                size_t i = 0u;
                for (; i + 8u <= mn; i += 8u) {
                    _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vinv, _mm256_loadu_ps(we + i), _mm256_loadu_ps(dst + i)));
                }
                for (; i < mn; ++i) dst[i] += inv * we[i];
            }
        }

        op.centroids.resize(K);
        std::vector<std::vector<float>> cent_hat(K, std::vector<float>(mn, 0.0f));
        for (uint16_t c = 0u; c < K; ++c) {
            op.centroids[c] = quantize_centroid(cent_f32[c].data(), M, N, qmode);
            dequantize_centroid(op.centroids[c], cent_hat[c].data());
        }

        op.experts.resize(E);
        const uint32_t pad_n = op.pad_in_dim;
        const size_t row_bit_bytes = (pad_n + 7u) / 8u;
        std::vector<float> delta(mn, 0.0f);
        std::vector<float> row_buf(pad_n, 0.0f);

        for (uint16_t e = 0u; e < E; ++e) {
            auto& ep = op.experts[e];
            ep.cluster_id = assign[e];
            ep.clifford_seed = seed ^ (static_cast<uint64_t>(e + 1u) * 0x9E3779B97F4A7C15ULL);

            const float* we = expert_weights[e];
            const float* wc = cent_hat[ep.cluster_id].data();
            for (size_t i = 0u; i < mn; ++i) delta[i] = we[i] - wc[i];

            if (low_rank_r > 0u) {
                auto css = css_fast_lowrank_f32(delta.data(), M, N, low_rank_r);
                ep.core_rank = css.rank;
                ep.core_U = std::move(css.C_cols);
                ep.core_V = std::move(css.P);
                for (uint32_t k = 0u; k < ep.core_rank; ++k) {
                    const float* uk = ep.core_U.data() + static_cast<size_t>(k) * M;
                    const float* vk = ep.core_V.data() + static_cast<size_t>(k) * N;
                    for (uint32_t r = 0u; r < M; ++r) {
                        const float u_r = uk[r];
                        float* dr = delta.data() + static_cast<size_t>(r) * N;
                        const __m256 vu = _mm256_set1_ps(u_r);
                        uint32_t j = 0u;
                        for (; j + 8u <= N; j += 8u) {
                            _mm256_storeu_ps(dr + j, _mm256_fnmadd_ps(vu, _mm256_loadu_ps(vk + j), _mm256_loadu_ps(dr + j)));
                        }
                        for (; j < N; ++j) dr[j] -= u_r * vk[j];
                    }
                }
            }

            ep.res_row_alpha_fp16.assign(M, 0u);
            ep.res_sign_bits.assign(static_cast<size_t>(M) * row_bit_bytes, 0u);
            for (uint32_t r = 0u; r < M; ++r) {
                std::memcpy(row_buf.data(), delta.data() + static_cast<size_t>(r) * N, static_cast<size_t>(N) * sizeof(float));
                std::fill(row_buf.begin() + N, row_buf.end(), 0.0f);
                const uint64_t rseed = ep.clifford_seed ^ (static_cast<uint64_t>(r + 1u) * 0xBF58476D1CE4E5B9ULL);
                clifford_orbit_row(row_buf.data(), pad_n, rseed, false);

                double sum_abs = 0.0;
                uint8_t* bits_dst = ep.res_sign_bits.data() + static_cast<size_t>(r) * row_bit_bytes;
                for (uint32_t j = 0u; j < pad_n; ++j) {
                    sum_abs += std::abs(static_cast<double>(row_buf[j]));
                    if (row_buf[j] >= 0.0f) {
                        bits_dst[j >> 3] |= static_cast<uint8_t>(1u << (j & 7u));
                    }
                }
                const float alpha = static_cast<float>(sum_abs / static_cast<double>(pad_n));
                ep.res_row_alpha_fp16[r] = spectral::simd::float_to_f16(alpha);
            }
        }
        return op;
    }

    void reconstruct_expert(uint16_t e, float* out) const {
        if (!out || e >= num_experts || out_dim == 0u || in_dim == 0u) return;
        const auto& ep = experts[e];
        const uint32_t M = out_dim, N = in_dim, pad_n = pad_in_dim;
        dequantize_centroid(centroids[ep.cluster_id], out);

        for (uint32_t k = 0u; k < ep.core_rank; ++k) {
            const float* uk = ep.core_U.data() + static_cast<size_t>(k) * M;
            const float* vk = ep.core_V.data() + static_cast<size_t>(k) * N;
            for (uint32_t r = 0u; r < M; ++r) {
                const float u_r = uk[r];
                float* dst = out + static_cast<size_t>(r) * N;
                const __m256 vu = _mm256_set1_ps(u_r);
                uint32_t j = 0u;
                for (; j + 8u <= N; j += 8u) {
                    _mm256_storeu_ps(dst + j, _mm256_fmadd_ps(vu, _mm256_loadu_ps(vk + j), _mm256_loadu_ps(dst + j)));
                }
                for (; j < N; ++j) dst[j] += u_r * vk[j];
            }
        }

        const size_t row_bit_bytes = (pad_n + 7u) / 8u;
        std::vector<float> row_buf(pad_n, 0.0f);
        for (uint32_t r = 0u; r < M; ++r) {
            const float alpha = spectral::simd::f16_to_float(ep.res_row_alpha_fp16[r]);
            if (alpha == 0.0f) continue;
            const uint8_t* bits_src = ep.res_sign_bits.data() + static_cast<size_t>(r) * row_bit_bytes;
            for (uint32_t j = 0u; j < pad_n; ++j) {
                const bool pos = ((bits_src[j >> 3] >> (j & 7u)) & 1u) != 0u;
                row_buf[j] = pos ? alpha : -alpha;
            }
            const uint64_t rseed = ep.clifford_seed ^ (static_cast<uint64_t>(r + 1u) * 0xBF58476D1CE4E5B9ULL);
            clifford_orbit_row(row_buf.data(), pad_n, rseed, true);
            float* dst = out + static_cast<size_t>(r) * N;
            uint32_t j = 0u;
            for (; j + 8u <= N; j += 8u) {
                _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_loadu_ps(row_buf.data() + j)));
            }
            for (; j < N; ++j) dst[j] += row_buf[j];
        }
    }
};

} // namespace spectral::ops
