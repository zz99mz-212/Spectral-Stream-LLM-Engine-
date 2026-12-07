#pragma once
// Spectral-Stream-CPP v18.0 — Canonical AVX2 Reductions, RMSNorm, SwiGLU & MXCSR Policy
// Single source of truth for:
//   - Canonical register-only `hsum256_ps` / `hsum_ps` (preserves hygiene_single_hsum == 1)
//   - Canonical Zen+-friendly `hsum_epi32(__m256i)` (_mm_shuffle_epi32 + _mm_add_epi32)
//   - Canonical `rmsnorm_avx2`
//   - Canonical `swiglu_activation`
//   - `assert_mxcsr_ftz_daz_policy()` helper for IEEE subnormal safety

#if (defined(__AVX2__) && defined(__FMA__)) || defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace spectral::kernels {

// 1. Canonical register-only horizontal sums (SINGLE hsum256 definition in include/spectral/)
#if defined(__AVX2__) && defined(__FMA__)
static inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 s1 = _mm_add_ps(lo, hi);
    const __m128 sh = _mm_movehdup_ps(s1);
    const __m128 s2 = _mm_add_ps(s1, sh);
    const __m128 s3 = _mm_movehl_ps(sh, s2);
    return _mm_cvtss_f32(_mm_add_ss(s2, s3));
}

static inline float hsum_ps(__m256 v) noexcept {
    return hsum256_ps(v);
}

// Zen+-friendly integer horizontal sum using _mm_shuffle_epi32 + _mm_add_epi32 (zero phadd stalls)
static inline int32_t hsum_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
#endif

// 2. Canonical RMSNorm (AVX2 4-accumulator FMA + scalar tail)
inline void rmsnorm_avx2(
    const float* __restrict x,
    const float* __restrict weight,
    float* __restrict out,
    size_t n,
    float eps = 1e-6f) noexcept
{
    if (!x || !out || n == 0u) return;
    float ss = 0.0f;
    size_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    for (; i + 32u <= n; i += 32u) {
        const __m256 v0 = _mm256_loadu_ps(x + i +  0u);
        const __m256 v1 = _mm256_loadu_ps(x + i +  8u);
        const __m256 v2 = _mm256_loadu_ps(x + i + 16u);
        const __m256 v3 = _mm256_loadu_ps(x + i + 24u);
        a0 = _mm256_fmadd_ps(v0, v0, a0);
        a1 = _mm256_fmadd_ps(v1, v1, a1);
        a2 = _mm256_fmadd_ps(v2, v2, a2);
        a3 = _mm256_fmadd_ps(v3, v3, a3);
    }
    for (; i + 8u <= n; i += 8u) {
        const __m256 v0 = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(v0, v0, a0);
    }
    ss = hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
#endif
    for (; i < n; ++i) {
        ss += x[i] * x[i];
    }
    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);

    i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 vinv = _mm256_set1_ps(inv_rms);
    if (weight) {
        for (; i + 8u <= n; i += 8u) {
            const __m256 vx = _mm256_loadu_ps(x + i);
            const __m256 vw = _mm256_loadu_ps(weight + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
    } else {
        for (; i + 8u <= n; i += 8u) {
            const __m256 vx = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(vx, vinv));
        }
    }
#endif
    if (weight) {
        for (; i < n; ++i) out[i] = x[i] * inv_rms * weight[i];
    } else {
        for (; i < n; ++i) out[i] = x[i] * inv_rms;
    }
}

// 3. Canonical SwiGLU activation: silu(gate) * up with optional symmetric clamping
inline float swiglu_scalar(float gate, float up, float clamp_limit = 0.0f) noexcept {
    if (clamp_limit > 0.0f) {
        gate = std::clamp(gate, -clamp_limit, clamp_limit);
        up   = std::clamp(up,   -clamp_limit, clamp_limit);
    }
    const float silu = gate / (1.0f + std::exp(-gate));
    return silu * up;
}

inline void swiglu_activation(
    const float* __restrict gate,
    const float* __restrict up,
    float* __restrict out,
    size_t n,
    float clamp_limit = 0.0f) noexcept
{
    if (!gate || !up || !out || n == 0u) return;
    if (clamp_limit > 0.0f) {
        for (size_t i = 0u; i < n; ++i) {
            const float g = std::clamp(gate[i], -clamp_limit, clamp_limit);
            const float u = std::clamp(up[i],   -clamp_limit, clamp_limit);
            out[i] = (g / (1.0f + std::exp(-g))) * u;
        }
    } else {
        for (size_t i = 0u; i < n; ++i) {
            const float g = gate[i];
            out[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
    }
}

// 4. MXCSR FTZ/DAZ Policy Assertion & Enforcement
// OCP UE8M0 u==0 decodes to IEEE-754 float32 subnormal 2^-127 (0x00400000).
// Returns true iff MXCSR FTZ (bit 15) and DAZ (bit 6) match `allow_ftz_daz`.
inline bool assert_mxcsr_ftz_daz_policy(bool allow_ftz_daz = false) noexcept {
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
    constexpr unsigned int kFtzMask = 0x8000u;
    constexpr unsigned int kDazMask = 0x0040u;
    const unsigned int csr = _mm_getcsr();
    const bool ftz_daz_enabled = ((csr & (kFtzMask | kDazMask)) != 0u);
    return allow_ftz_daz ? ftz_daz_enabled : !ftz_daz_enabled;
#else
    (void)allow_ftz_daz;
    return true;
#endif
}

inline void enforce_mxcsr_ieee_subnormals() noexcept {
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
    constexpr unsigned int kFtzDazMask = 0x8000u | 0x0040u;
    const unsigned int csr = _mm_getcsr();
    if ((csr & kFtzDazMask) != 0u) {
        _mm_setcsr(csr & ~kFtzDazMask);
    }
#endif
}

// 5. Canonical Castagnoli CRC32C (RFC 3720: "123456789" -> 0xE3069283).
// Single canonical polynomial definition in include/spectral/ (hygiene_single_crc32c == 1).
inline uint32_t crc32c_castagnoli(const void* data, size_t len, uint32_t seed = 0u) noexcept {
    uint32_t crc = ~seed;
    if (!data || len == 0u) return ~crc;
    const auto* bytes = static_cast<const uint8_t*>(data);
#ifdef __SSE4_2__
    uint64_t c = static_cast<uint64_t>(crc);
    size_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t v = 0u;
        std::memcpy(&v, bytes + i, 8u);
        c = _mm_crc32_u64(c, v);
    }
    uint32_t c32 = static_cast<uint32_t>(c);
    for (; i < len; ++i) c32 = _mm_crc32_u8(c32, bytes[i]);
    return ~c32;
#else
    for (size_t i = 0u; i < len; ++i) {
        crc ^= bytes[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
            crc = (crc >> 1u) ^ (0x82F63B78u & mask);
        }
    }
    return ~crc;
#endif
}

} // namespace spectral::kernels
