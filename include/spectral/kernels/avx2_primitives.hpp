#pragma once
// Spectral-Stream-CPP v12.0 — Canonical Tier-0 AVX2/FMA/BMI2/F16C SIMD Primitives
// Single source of truth for:
//   1. Register-only `hsum256_ps` (ZERO stack spills / ZERO STLF stalls on Zen+)
//   2. 4-accumulator FMA `dot_f32_avx2` & IEEE-754 F16C helpers
//   3. Exact Ring-Homomorphic Q32.32 `KulischI128` bit-identical reduction
//   4. Sequency-ordered `GSR-BlockRHT-256` with exact dyadic tail cascade (never skips seed=0)
//   5. 5-Smooth Mixed-Radix full-row transform `Smooth5` (2^a * 3^b * 5^c: 768, 1280, 2304, 3072, 5120)
//   6. Plimpton-322 exact rational Givens LUT[16] (c^2 + s^2 == 1)
//   7. Branchless AVX2 Conway-Sloane E8 lattice VQ + 16-bit Gosset shell packing (2.0 bpw, 0 codebook bytes)
//   8. Unified `QuantVecB` (1/2/3/4b Lloyd-Max, E8Lattice2b, HQuboBipolar1b, HQuboTernary2b) + H-QUBO solver
//   9. Zen+ `vpshufb` 4x16 T-MAC LUT builder & dot-product kernel (<= 24 KB L1d tile)
//  10. Compact 48-byte `Rans16Compact` codec with automatic raw-bypass

#if (defined(__AVX2__) && defined(__FMA__)) || defined(__F16C__)
#include <immintrin.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "canonical_tables.hpp"
#include "canonical_ops.hpp"

namespace spectral::simd {

inline constexpr uint64_t SPECTRAL_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15ULL;

static inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += SPECTRAL_SPLITMIX_GAMMA);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// 1. Canonical register-only horizontal sum imported from canonical_ops.hpp (hygiene_single_hsum == 1)
#if defined(__AVX2__) && defined(__FMA__)
using spectral::kernels::hsum256_ps;
using spectral::kernels::hsum_ps;
using spectral::kernels::hsum_epi32;
#endif
using spectral::kernels::rmsnorm_avx2;
using spectral::kernels::swiglu_activation;
using spectral::kernels::assert_mxcsr_ftz_daz_policy;
using spectral::kernels::read_le;
using spectral::kernels::write_le;

// IEEE-754 FP16 <-> FP32 helpers (single canonical definition)
static inline uint16_t float_to_f16(float f) noexcept {
#if defined(__F16C__)
    return static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0));
#else
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
#endif
}

static inline float f16_to_float(uint16_t h) noexcept {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t m = mant;
            int32_t e = 127 - 14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = sign | (static_cast<uint32_t>(e) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
#endif
}

#if defined(__AVX2__) && defined(__FMA__)
static inline __m256 unpack_f16x8_avx2(const uint16_t* src) noexcept {
#if defined(__F16C__)
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
#else
    alignas(32) float buf[8];
    for (int i = 0; i < 8; ++i) buf[i] = f16_to_float(src[i]);
    return _mm256_load_ps(buf);
#endif
}

// Branchless 8-bit sign-mask helper: bit == 1 -> 0x00000000 (+1.0f), bit == 0 -> 0x80000000 (-1.0f)
static inline __m256 bitmask8_to_sign_xor(uint8_t byte) noexcept {
    const __m256i v_byte   = _mm256_set1_epi32(static_cast<int>(byte));
    const __m256i v_bits   = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i is_zero  = _mm256_cmpeq_epi32(_mm256_and_si256(v_byte, v_bits), _mm256_setzero_si256());
    const __m256i sign_bit = _mm256_and_si256(is_zero, _mm256_set1_epi32(static_cast<int>(0x80000000u)));
    return _mm256_castsi256_ps(sign_bit);
}
#endif

// 2. 4-accumulator FMA dot product (32 floats/iter) with portable scalar C++20 fallback
static inline float dot_f32_avx2(const float* __restrict a,
                                 const float* __restrict b,
                                 size_t n) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = hsum256_ps(acc0);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc0 += a[i + 0] * b[i + 0];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

// 3. Exact Ring-Homomorphic Q32.32 __int128 Kulisch Accumulator (bit-identical across thread orderings)
struct KulischI128 {
    __extension__ using i128_t = __int128;
    i128_t acc = 0;
    static constexpr double SCALE     = 4294967296.0;         // 2^32
    static constexpr double INV_SCALE = 1.0 / 4294967296.0;

    inline void add(double x) noexcept {
        if (std::isfinite(x)) {
            const double scaled = x * SCALE;
            // Clamp inside int64 range before llround to avoid UB on extreme values
            if (scaled >= -9.0e18 && scaled <= 9.0e18) {
                acc += static_cast<i128_t>(std::llround(scaled));
            } else {
                // High-range dyadic split for |x| > ~2e9
                const double hi = std::trunc(x);
                const double lo = x - hi;
                acc += static_cast<i128_t>(std::llround(hi)) * (i128_t(1) << 32);
                acc += static_cast<i128_t>(std::llround(lo * SCALE));
            }
        }
    }

    inline void merge(const KulischI128& other) noexcept { acc += other.acc; }

    inline double to_double() const noexcept {
        return static_cast<double>(acc) * INV_SCALE;
    }

    static inline double dot_f32(const float* a, const float* b, size_t n) noexcept {
        KulischI128 k;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256d v_scale     = _mm256_set1_pd(SCALE);
        const __m256d v_zero      = _mm256_setzero_pd();
        const __m256d v_sign_mask = _mm256_set1_pd(-0.0);
        // 0.5 - 2^-54: adding copysign(v_half_m1, s) then truncating matches std::llround bit-exactly for |s| < 2^52
        const __m256d v_half_m1   = _mm256_set1_pd(0.499999999999999944488848768742172978818416595458984375);
        // Per-term cap 2^44 (|a[i]*b[i]| <= 4096.0); 128 sums * 2 <= 2^52 < 2^53 (exact integer arithmetic in double)
        const __m256d v_max_term  = _mm256_set1_pd(17592186044416.0);

        constexpr size_t kFlushChunks = 128u;
        const size_t vec_n = n & ~size_t(7u);
        size_t i = 0u;
        while (i < vec_n) {
            const size_t block_end = std::min(vec_n, i + kFlushChunks * 8u);
            __m256d sum0 = _mm256_setzero_pd();
            __m256d sum1 = _mm256_setzero_pd();
            for (; i < block_end; i += 8u) {
                const __m256 va = _mm256_loadu_ps(a + i);
                const __m256 vb = _mm256_loadu_ps(b + i);
                const __m256d da0 = _mm256_cvtps_pd(_mm256_castps256_ps128(va));
                const __m256d db0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vb));
                const __m256d da1 = _mm256_cvtps_pd(_mm256_extractf128_ps(va, 1));
                const __m256d db1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vb, 1));
                const __m256d p0 = _mm256_mul_pd(da0, db0);
                const __m256d p1 = _mm256_mul_pd(da1, db1);
                const __m256d s0 = _mm256_fmadd_pd(p0, v_scale, v_zero);
                const __m256d s1 = _mm256_fmadd_pd(p1, v_scale, v_zero);
                const __m256d ok0 = _mm256_cmp_pd(_mm256_andnot_pd(v_sign_mask, s0), v_max_term, _CMP_LE_OQ);
                const __m256d ok1 = _mm256_cmp_pd(_mm256_andnot_pd(v_sign_mask, s1), v_max_term, _CMP_LE_OQ);
                if ((_mm256_movemask_pd(ok0) & _mm256_movemask_pd(ok1)) == 0xF) {
                    const __m256d adj0 = _mm256_add_pd(s0, _mm256_or_pd(v_half_m1, _mm256_and_pd(s0, v_sign_mask)));
                    const __m256d adj1 = _mm256_add_pd(s1, _mm256_or_pd(v_half_m1, _mm256_and_pd(s1, v_sign_mask)));
                    sum0 = _mm256_add_pd(sum0, _mm256_round_pd(adj0, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
                    sum1 = _mm256_add_pd(sum1, _mm256_round_pd(adj1, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
                } else {
                    for (size_t j = 0u; j < 8u; ++j) {
                        k.add(static_cast<double>(a[i + j]) * static_cast<double>(b[i + j]));
                    }
                }
            }
            alignas(32) double lanes[4];
            _mm256_store_pd(lanes, _mm256_add_pd(sum0, sum1));
            k.acc += static_cast<i128_t>(static_cast<int64_t>(lanes[0]))
                   + static_cast<i128_t>(static_cast<int64_t>(lanes[1]))
                   + static_cast<i128_t>(static_cast<int64_t>(lanes[2]))
                   + static_cast<i128_t>(static_cast<int64_t>(lanes[3]));
        }
        for (; i < n; ++i) {
            k.add(static_cast<double>(a[i]) * static_cast<double>(b[i]));
        }
#else
        for (size_t i = 0; i < n; ++i) {
            k.add(static_cast<double>(a[i]) * static_cast<double>(b[i]));
        }
#endif
        return k.to_double();
    }
};

// 4. Sequency-Ordered Walsh-Hadamard Block-256 (GSR, arXiv:2505.03810) + exact dyadic tail
static constexpr std::array<uint8_t, 256> make_gsr_perm256() noexcept {
    std::array<uint8_t, 256> p{};
    for (uint32_t i = 0; i < 256; ++i) {
        const uint32_t g = i ^ (i >> 1);
        uint32_t r = 0;
        for (int b = 0; b < 8; ++b) r = (r << 1) | ((g >> b) & 1u);
        p[i] = static_cast<uint8_t>(r);
    }
    return p;
}
inline constexpr auto GSR_PERM_256 = make_gsr_perm256();

static inline void fwht_pow2_avx2(float* __restrict x, size_t n, bool normalize = true) noexcept {
    if (n <= 1) return;
#if defined(__AVX2__) && defined(__FMA__)
    if (n >= 8) {
        const __m256 sign1 = _mm256_setr_ps(1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f);
        const __m256 sign2 = _mm256_setr_ps(1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, -1.f);
        const __m256 sign4 = _mm256_setr_ps(1.f, 1.f, 1.f, 1.f, -1.f, -1.f, -1.f, -1.f);
        for (size_t k = 0; k < n; k += 8) {
            __m256 v = _mm256_loadu_ps(x + k);
            // Stage 1 (stride 1): x[even]=a+b, x[odd]=a-b -> v*sign1 + permute(v, 0xB1)
            v = _mm256_add_ps(_mm256_mul_ps(v, sign1), _mm256_permute_ps(v, 0xB1));
            // Stage 2 (stride 2)
            v = _mm256_add_ps(_mm256_mul_ps(v, sign2), _mm256_permute_ps(v, 0x4E));
            // Stage 3 (stride 4)
            v = _mm256_add_ps(_mm256_mul_ps(v, sign4), _mm256_permute2f128_ps(v, v, 0x01));
            _mm256_storeu_ps(x + k, v);
        }
        for (size_t step = 8; step < n; step <<= 1) {
            for (size_t base = 0; base < n; base += (step << 1)) {
                for (size_t j = 0; j < step; j += 8) {
                    const __m256 a = _mm256_loadu_ps(x + base + j);
                    const __m256 b = _mm256_loadu_ps(x + base + j + step);
                    _mm256_storeu_ps(x + base + j,        _mm256_add_ps(a, b));
                    _mm256_storeu_ps(x + base + j + step, _mm256_sub_ps(a, b));
                }
            }
        }
        if (normalize) {
            const __m256 vinv = _mm256_set1_ps(1.0f / std::sqrt(static_cast<float>(n)));
            for (size_t k = 0; k < n; k += 8) {
                _mm256_storeu_ps(x + k, _mm256_mul_ps(_mm256_loadu_ps(x + k), vinv));
            }
        }
        return;
    }
#endif
    for (size_t len = 1; len < n; len <<= 1) {
        for (size_t i = 0; i < n; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    if (normalize) {
        const float inv = 1.0f / std::sqrt(static_cast<float>(n));
        for (size_t i = 0; i < n; ++i) x[i] *= inv;
    }
}

static inline void apply_rademacher_signs_gamma(float* x, size_t n, uint64_t seed) noexcept {
    uint64_t st = (seed != 0 ? seed : SPECTRAL_SPLITMIX_GAMMA) ^ 0xA5A5A5A55A5A5A5AULL;
    size_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256i vshift = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const __m256i vsign  = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    for (; i + 8 <= n; i += 8) {
        const uint64_t z = splitmix64_next(st);
        const __m256i vz = _mm256_set1_epi32(static_cast<int>(static_cast<uint32_t>(z)));
        const __m256  m  = _mm256_castsi256_ps(_mm256_and_si256(_mm256_sllv_epi32(vz, vshift), vsign));
        _mm256_storeu_ps(x + i, _mm256_xor_ps(_mm256_loadu_ps(x + i), m));
    }
#else
    for (; i + 8 <= n; i += 8) {
        const uint64_t z = splitmix64_next(st);
        for (size_t b = 0; b < 8; ++b) {
            if ((z >> b) & 1ULL) x[i + b] = -x[i + b];
        }
    }
#endif
    if (i < n) {
        uint64_t z = splitmix64_next(st);
        for (size_t b = 0; i < n; ++i, ++b) {
            if ((z >> b) & 1ULL) x[i] = -x[i];
        }
    }
}

static inline void gsr_block_rht256_inplace(float* x, size_t n, uint64_t seed, bool inverse = false) noexcept {
    if (n == 0 || !x) return;
    alignas(32) float tmp[256];
    uint64_t st = (seed != 0 ? seed : SPECTRAL_SPLITMIX_GAMMA) ^ 0xA5A5A5A55A5A5A5AULL;
    size_t off = 0;
    for (; off + 256 <= n; off += 256) {
        alignas(32) uint32_t sgn_bits[256];
        for (size_t w = 0; w < 4; ++w) {
            const uint64_t r = splitmix64_next(st);
            for (size_t b = 0; b < 64; ++b) {
                sgn_bits[w * 64 + b] = ((r >> b) & 1ULL) ? 0x80000000u : 0x00000000u;
            }
        }
        if (!inverse) {
#if defined(__AVX2__) && defined(__FMA__)
            for (size_t k = 0; k < 256; k += 8) {
                const __m256 v = _mm256_loadu_ps(x + off + k);
                const __m256 s = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_bits + k)));
                _mm256_store_ps(tmp + k, _mm256_xor_ps(v, s));
            }
#else
            for (size_t k = 0; k < 256; ++k) {
                uint32_t bits = 0u;
                std::memcpy(&bits, x + off + k, sizeof(bits));
                bits ^= sgn_bits[k];
                std::memcpy(tmp + k, &bits, sizeof(bits));
            }
#endif
            fwht_pow2_avx2(tmp, 256, true);
            for (size_t k = 0; k < 256; ++k) x[off + k] = tmp[GSR_PERM_256[k]];
        } else {
            for (size_t k = 0; k < 256; ++k) tmp[GSR_PERM_256[k]] = x[off + k];
            fwht_pow2_avx2(tmp, 256, true);
#if defined(__AVX2__) && defined(__FMA__)
            for (size_t k = 0; k < 256; k += 8) {
                const __m256 v = _mm256_load_ps(tmp + k);
                const __m256 s = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_bits + k)));
                _mm256_storeu_ps(x + off + k, _mm256_xor_ps(v, s));
            }
#else
            for (size_t k = 0; k < 256; ++k) {
                uint32_t bits = 0u;
                std::memcpy(&bits, tmp + k, sizeof(bits));
                bits ^= sgn_bits[k];
                std::memcpy(x + off + k, &bits, sizeof(bits));
            }
#endif
        }
    }
    // Exact dyadic tail cascade for n % 256 != 0 (never skips!)
    size_t rem = n - off;
    while (rem > 0) {
        const size_t blk = size_t(1) << (63 - __builtin_clzll(rem));
        const uint64_t blk_seed = splitmix64_next(st) | 1ULL;
        if (!inverse) {
            apply_rademacher_signs_gamma(x + off, blk, blk_seed);
            fwht_pow2_avx2(x + off, blk, true);
        } else {
            fwht_pow2_avx2(x + off, blk, true);
            apply_rademacher_signs_gamma(x + off, blk, blk_seed);
        }
        off += blk;
        rem -= blk;
    }
}

// 5. 5-Smooth Mixed-Radix Full-Row Orthogonal Transform (N = 2^a * 3^b * 5^c)
struct Smooth5Factorization {
    uint8_t pow2 = 0;
    uint8_t pow3 = 0;
    uint8_t pow5 = 0;
    bool    valid = false;
};

static inline Smooth5Factorization factorize_smooth5(size_t n) noexcept {
    Smooth5Factorization f{};
    if (n == 0) return f;
    size_t m = n;
    while ((m % 2u) == 0u) { m /= 2u; ++f.pow2; }
    while ((m % 3u) == 0u) { m /= 3u; ++f.pow3; }
    while ((m % 5u) == 0u) { m /= 5u; ++f.pow5; }
    f.valid = (m == 1u);
    return f;
}

static inline void apply_radix3_householder_stage(float* __restrict x, size_t n, size_t stride) noexcept {
    constexpr float kTwoThirds = 2.0f / 3.0f;
    const size_t block = stride * 3u;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 vt = _mm256_set1_ps(kTwoThirds);
#endif
    for (size_t base = 0; base < n; base += block) {
        size_t j = 0;
#if defined(__AVX2__) && defined(__FMA__)
        for (; j + 8 <= stride; j += 8) {
            const __m256 a = _mm256_loadu_ps(x + base + j);
            const __m256 b = _mm256_loadu_ps(x + base + stride + j);
            const __m256 c = _mm256_loadu_ps(x + base + 2u * stride + j);
            const __m256 t = _mm256_mul_ps(vt, _mm256_add_ps(_mm256_add_ps(a, b), c));
            _mm256_storeu_ps(x + base + j,              _mm256_sub_ps(t, a));
            _mm256_storeu_ps(x + base + stride + j,     _mm256_sub_ps(t, b));
            _mm256_storeu_ps(x + base + 2u * stride + j, _mm256_sub_ps(t, c));
        }
#endif
        for (; j < stride; ++j) {
            const float a = x[base + j];
            const float b = x[base + stride + j];
            const float c = x[base + 2u * stride + j];
            const float t = kTwoThirds * (a + b + c);
            x[base + j]               = t - a;
            x[base + stride + j]      = t - b;
            x[base + 2u * stride + j] = t - c;
        }
    }
}

static inline void apply_radix5_householder_stage(float* __restrict x, size_t n, size_t stride) noexcept {
    constexpr float kTwoFifths = 0.4f;
    const size_t block = stride * 5u;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 vt = _mm256_set1_ps(kTwoFifths);
#endif
    for (size_t base = 0; base < n; base += block) {
        size_t j = 0;
#if defined(__AVX2__) && defined(__FMA__)
        for (; j + 8 <= stride; j += 8) {
            const __m256 v0 = _mm256_loadu_ps(x + base + j);
            const __m256 v1 = _mm256_loadu_ps(x + base + stride + j);
            const __m256 v2 = _mm256_loadu_ps(x + base + 2u * stride + j);
            const __m256 v3 = _mm256_loadu_ps(x + base + 3u * stride + j);
            const __m256 v4 = _mm256_loadu_ps(x + base + 4u * stride + j);
            const __m256 s01 = _mm256_add_ps(v0, v1);
            const __m256 s23 = _mm256_add_ps(v2, v3);
            const __m256 t   = _mm256_mul_ps(vt, _mm256_add_ps(_mm256_add_ps(s01, s23), v4));
            _mm256_storeu_ps(x + base + j,              _mm256_sub_ps(t, v0));
            _mm256_storeu_ps(x + base + stride + j,     _mm256_sub_ps(t, v1));
            _mm256_storeu_ps(x + base + 2u * stride + j, _mm256_sub_ps(t, v2));
            _mm256_storeu_ps(x + base + 3u * stride + j, _mm256_sub_ps(t, v3));
            _mm256_storeu_ps(x + base + 4u * stride + j, _mm256_sub_ps(t, v4));
        }
#endif
        for (; j < stride; ++j) {
            const float v0 = x[base + j], v1 = x[base + stride + j], v2 = x[base + 2u * stride + j];
            const float v3 = x[base + 3u * stride + j], v4 = x[base + 4u * stride + j];
            const float t  = kTwoFifths * (v0 + v1 + v2 + v3 + v4);
            x[base + j]               = t - v0;
            x[base + stride + j]      = t - v1;
            x[base + 2u * stride + j] = t - v2;
            x[base + 3u * stride + j] = t - v3;
            x[base + 4u * stride + j] = t - v4;
        }
    }
}

static inline void smooth5_rht_inplace(float* x, size_t n, uint64_t seed, bool inverse = false) noexcept {
    if (n == 0 || !x) return;
    const Smooth5Factorization f = factorize_smooth5(n);
    if (!f.valid) {
        gsr_block_rht256_inplace(x, n, seed, inverse);
        return;
    }
    const uint64_t s1 = (seed != 0 ? seed : SPECTRAL_SPLITMIX_GAMMA);
    const uint64_t s2 = s1 ^ 0xD6E8FEB86659FD93ULL;

    const size_t n2 = size_t(1) << f.pow2;
    auto apply_kn = [&]() noexcept {
        if (n2 > 1) {
            for (size_t base = 0; base < n; base += n2) {
                fwht_pow2_avx2(x + base, n2, true);
            }
        }
        size_t stride = n2;
        for (uint8_t b = 0; b < f.pow3; ++b) {
            apply_radix3_householder_stage(x, n, stride);
            stride *= 3u;
        }
        for (uint8_t c = 0; c < f.pow5; ++c) {
            apply_radix5_householder_stage(x, n, stride);
            stride *= 5u;
        }
    };

    if (!inverse) {
        apply_rademacher_signs_gamma(x, n, s1);
        apply_kn();
        apply_rademacher_signs_gamma(x, n, s2);
    } else {
        apply_rademacher_signs_gamma(x, n, s2);
        apply_kn();
        apply_rademacher_signs_gamma(x, n, s1);
    }
}

// 6. Plimpton-322 Exact Rational Givens LUT[16] (c^2 + s^2 == 1)
struct RationalGivens { float c; float s; };

static constexpr RationalGivens make_plimpton(double p, double q) noexcept {
    const double p2 = p * p;
    const double q2 = q * q;
    const double den = p2 + q2;
    return {static_cast<float>((p2 - q2) / den), static_cast<float>((2.0 * p * q) / den)};
}

inline constexpr std::array<RationalGivens, 16> PLIMPTON322_GIVENS_LUT = {{
    make_plimpton( 2.0,  1.0), make_plimpton( 3.0,  2.0),
    make_plimpton( 4.0,  1.0), make_plimpton( 4.0,  3.0),
    make_plimpton( 5.0,  2.0), make_plimpton( 5.0,  4.0),
    make_plimpton( 6.0,  1.0), make_plimpton( 6.0,  5.0),
    make_plimpton( 8.0,  3.0), make_plimpton( 8.0,  5.0),
    make_plimpton( 9.0,  2.0), make_plimpton( 9.0,  4.0),
    make_plimpton(10.0,  3.0), make_plimpton(12.0,  5.0),
    make_plimpton(15.0,  4.0), make_plimpton(16.0,  5.0)
}};

// 7. Branchless AVX2 Conway-Sloane E8 Lattice VQ (E8 = D8 \cup (D8 + 0.5*1))
struct E8Block8 {
    int8_t  coords[8]{};   // Doubled lattice coords (2*c_i) so D8 is even, D8+0.5 is odd
    uint8_t is_shifted = 0; // 0 => D8, 1 => D8 + 0.5
};

#if defined(__AVX2__) && defined(__FMA__)
static inline void nearest_d8_avx2(__m256 x, __m256& out_pt, float& out_err_sq) noexcept {
    const __m256 r     = _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 diff  = _mm256_sub_ps(x, r);
    const __m256 adiff = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), diff);

    const __m256i ri = _mm256_cvtps_epi32(r);
    const __m128i lo = _mm256_castsi256_si128(ri);
    const __m128i hi = _mm256_extracti128_si256(ri, 1);
    const __m128i s1 = _mm_add_epi32(lo, hi);
    const __m128i s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0x4E));
    const __m128i s3 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xB1));
    const int parity = _mm_cvtsi128_si32(s3) & 1;

    const __m128 alo  = _mm256_castps256_ps128(adiff);
    const __m128 ahi  = _mm256_extractf128_ps(adiff, 1);
    const __m128 m1   = _mm_max_ps(alo, ahi);
    const __m128 m2   = _mm_max_ps(m1, _mm_movehl_ps(m1, m1));
    const __m128 m3   = _mm_max_ss(m2, _mm_movehdup_ps(m2));
    const __m256 vmax = _mm256_broadcastss_ps(m3);
    const int eq_mask = _mm256_movemask_ps(_mm256_cmp_ps(adiff, vmax, _CMP_EQ_OQ));
    const int k_star  = __builtin_ctz(eq_mask ? eq_mask : 1);

    const __m256i lane_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256  is_kstar = _mm256_castsi256_ps(_mm256_cmpeq_epi32(lane_idx, _mm256_set1_epi32(parity ? k_star : -1)));
    const __m256  step_dir = _mm256_or_ps(_mm256_and_ps(diff, _mm256_set1_ps(-0.0f)), _mm256_set1_ps(1.0f));
    out_pt = _mm256_add_ps(r, _mm256_and_ps(is_kstar, step_dir));

    const __m256 err = _mm256_sub_ps(x, out_pt);
    out_err_sq = hsum256_ps(_mm256_mul_ps(err, err));
}

static inline E8Block8 quantize_e8_8f_avx2(__m256 x_scaled, float& err_sq_out) noexcept {
    __m256 p0, p1;
    float e0 = 0.0f, e1 = 0.0f;
    const __m256 half = _mm256_set1_ps(0.5f);
    nearest_d8_avx2(x_scaled, p0, e0);
    nearest_d8_avx2(_mm256_sub_ps(x_scaled, half), p1, e1);
    p1 = _mm256_add_ps(p1, half);

    const bool choose_shifted = (e1 < e0);
    err_sq_out = choose_shifted ? e1 : e0;
    const __m256 best = choose_shifted ? p1 : p0;

    // Convert 2 * best -> int8_t doubled integer coordinates
    const __m256i d32 = _mm256_cvtps_epi32(_mm256_mul_ps(best, _mm256_set1_ps(2.0f)));
    alignas(32) int32_t tmp32[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp32), d32);

    E8Block8 blk{};
    blk.is_shifted = choose_shifted ? 1u : 0u;
    for (int i = 0; i < 8; ++i) {
        blk.coords[i] = static_cast<int8_t>(std::clamp(tmp32[i], -127, 127));
    }
    return blk;
}

static inline __m256 dequantize_e8_8f_avx2(const E8Block8& blk, float scale) noexcept {
    const __m128i b8   = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.coords));
    const __m256i i32  = _mm256_cvtepi8_epi32(b8);
    const __m256  f32  = _mm256_cvtepi32_ps(i32);
    return _mm256_mul_ps(f32, _mm256_set1_ps(0.5f * scale));
}
#else
static inline void nearest_d8_scalar(const float x[8], float out_pt[8], float& out_err_sq) noexcept {
    float r[8];
    float diff[8];
    int parity = 0;
    int k_star = 0;
    float max_adiff = -1.0f;
    for (int i = 0; i < 8; ++i) {
        r[i] = std::nearbyint(x[i]);
        diff[i] = x[i] - r[i];
        parity ^= (static_cast<int>(r[i]) & 1);
        const float ad = std::abs(diff[i]);
        if (ad > max_adiff) {
            max_adiff = ad;
            k_star = i;
        }
        out_pt[i] = r[i];
    }
    if (parity != 0) {
        out_pt[k_star] += (diff[k_star] < 0.0f) ? -1.0f : 1.0f;
    }
    float err_sq = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const float e = x[i] - out_pt[i];
        err_sq += e * e;
    }
    out_err_sq = err_sq;
}

static inline E8Block8 quantize_e8_8f_scalar(const float x_scaled[8], float& err_sq_out) noexcept {
    float p0[8], p1[8], x_shift[8];
    float e0 = 0.0f, e1 = 0.0f;
    nearest_d8_scalar(x_scaled, p0, e0);
    for (int i = 0; i < 8; ++i) x_shift[i] = x_scaled[i] - 0.5f;
    nearest_d8_scalar(x_shift, p1, e1);
    for (int i = 0; i < 8; ++i) p1[i] += 0.5f;

    const bool choose_shifted = (e1 < e0);
    err_sq_out = choose_shifted ? e1 : e0;
    const float* best = choose_shifted ? p1 : p0;

    E8Block8 blk{};
    blk.is_shifted = choose_shifted ? 1u : 0u;
    for (int i = 0; i < 8; ++i) {
        const int v = static_cast<int>(std::lrintf(best[i] * 2.0f));
        blk.coords[i] = static_cast<int8_t>(std::clamp(v, -127, 127));
    }
    return blk;
}

static inline void dequantize_e8_8f_scalar(const E8Block8& blk, float scale, float out[8]) noexcept {
    const float hs = 0.5f * scale;
    for (int i = 0; i < 8; ++i) {
        out[i] = static_cast<float>(blk.coords[i]) * hs;
    }
}
#endif

// 16-bit Shell-Indexed E8 Codebook (all 56,881 Gosset orbit vectors with ||c||^2 <= 10 -> 2.0 bpw, 0 codebook bytes!)
struct E8ShellCodec {
    static constexpr uint32_t kNumCodes = 56881u;
    static constexpr uint32_t kHashSize = 131072u; // power of 2, load factor ~43%
    static constexpr uint64_t kEmptyKey = 0x7F7F7F7F7F7F7F7FULL;

    std::array<uint64_t, kNumCodes> decode_tbl{};
    std::array<uint64_t, kHashSize> hash_keys{};
    std::array<uint16_t, kHashSize> hash_vals{};

    static inline uint64_t pack_key(const E8Block8& blk) noexcept {
        uint64_t k = 0;
        std::memcpy(&k, blk.coords, 8);
        return k;
    }

    static inline uint32_t hash_key(uint64_t k) noexcept {
        return static_cast<uint32_t>((k * SPECTRAL_SPLITMIX_GAMMA) >> (64u - 17u));
    }

    static const E8ShellCodec& instance() noexcept {
        static const E8ShellCodec inst = build();
        return inst;
    }

    inline uint16_t encode_exact(const E8Block8& blk, bool& found) const noexcept {
        const uint64_t k = pack_key(blk);
        uint32_t slot = hash_key(k);
        while (true) {
            const uint64_t hk = hash_keys[slot];
            if (hk == k) { found = true; return hash_vals[slot]; }
            if (hk == kEmptyKey) { found = false; return 0u; }
            slot = (slot + 1u) & (kHashSize - 1u);
        }
    }

    inline E8Block8 decode(uint16_t code) const noexcept {
        E8Block8 blk{};
        const uint64_t k = (code < kNumCodes) ? decode_tbl[code] : 0ULL;
        std::memcpy(blk.coords, &k, 8);
        blk.is_shifted = static_cast<uint8_t>(std::abs(static_cast<int>(blk.coords[0])) & 1);
        return blk;
    }

private:
    static E8ShellCodec build() noexcept {
        E8ShellCodec t{};
        t.hash_keys.fill(kEmptyKey);
        uint32_t idx = 0;

        auto insert_vec = [&](const int8_t c[8]) noexcept {
            uint64_t k = 0;
            std::memcpy(&k, c, 8);
            t.decode_tbl[idx] = k;
            uint32_t slot = hash_key(k);
            while (t.hash_keys[slot] != kEmptyKey) {
                slot = (slot + 1u) & (kHashSize - 1u);
            }
            t.hash_keys[slot] = k;
            t.hash_vals[slot] = static_cast<uint16_t>(idx);
            ++idx;
        };

        // Enumerate all D8 vectors with sum((d/2)^2) <= 10 (d_i even in [-6..6], sum d_i % 4 == 0)
        // Enumerate all D8+0.5 vectors with sum((d/2)^2) <= 10 (d_i odd in [-5..5], sum d_i % 4 == 0)
        // Using recursive pruning on remaining sum-of-squares <= 40:
        int8_t cur[8]{};
        auto dfs_even = [&](auto& self, int pos, int sum_sq, int sum_d) noexcept -> void {
            if (pos == 8) {
                if ((sum_d & 3) == 0) insert_vec(cur);
                return;
            }
            for (int d = -6; d <= 6; d += 2) {
                const int nsq = sum_sq + d * d;
                if (nsq <= 40) {
                    cur[pos] = static_cast<int8_t>(d);
                    self(self, pos + 1, nsq, sum_d + d);
                }
            }
        };
        dfs_even(dfs_even, 0, 0, 0);

        auto dfs_odd = [&](auto& self, int pos, int sum_sq, int sum_d) noexcept -> void {
            if (pos == 8) {
                if ((sum_d & 3) == 0) insert_vec(cur);
                return;
            }
            for (int d = -5; d <= 5; d += 2) {
                const int rem_min = (7 - pos); // remaining odd dims each contribute >= 1
                const int nsq = sum_sq + d * d;
                if (nsq + rem_min <= 40) {
                    cur[pos] = static_cast<int8_t>(d);
                    self(self, pos + 1, nsq, sum_d + d);
                }
            }
        };
        dfs_odd(dfs_odd, 0, 0, 0);
        return t;
    }
};

#if defined(__AVX2__) && defined(__FMA__)
static inline uint16_t pack_e8_16b(__m256 x_scaled) noexcept {
    const auto& codec = E8ShellCodec::instance();
    float err = 0.0f;
    E8Block8 blk = quantize_e8_8f_avx2(x_scaled, err);
    bool found = false;
    uint16_t code = codec.encode_exact(blk, found);
    if (found) return code;

    // Rare norm > sqrt(10) fallback: radially damp x_scaled until inside Gosset shell <= 10
    float nrm2 = hsum256_ps(_mm256_mul_ps(x_scaled, x_scaled));
    float damp = std::sqrt(38.0f / std::max(4.0f * nrm2, 40.0f));
    for (int it = 0; it < 4; ++it) {
        blk = quantize_e8_8f_avx2(_mm256_mul_ps(x_scaled, _mm256_set1_ps(damp)), err);
        code = codec.encode_exact(blk, found);
        if (found) return code;
        damp *= 0.85f;
    }
    return 0u;
}

static inline __m256 unpack_e8_16b_avx2(uint16_t code, float scale) noexcept {
    const E8Block8 blk = E8ShellCodec::instance().decode(code);
    return dequantize_e8_8f_avx2(blk, scale);
}
#else
static inline uint16_t pack_e8_16b_scalar(const float x_scaled[8]) noexcept {
    const auto& codec = E8ShellCodec::instance();
    float err = 0.0f;
    E8Block8 blk = quantize_e8_8f_scalar(x_scaled, err);
    bool found = false;
    uint16_t code = codec.encode_exact(blk, found);
    if (found) return code;

    float nrm2 = 0.0f;
    for (int i = 0; i < 8; ++i) nrm2 += x_scaled[i] * x_scaled[i];
    float damp = std::sqrt(38.0f / std::max(4.0f * nrm2, 40.0f));
    float xd[8];
    for (int it = 0; it < 4; ++it) {
        for (int i = 0; i < 8; ++i) xd[i] = x_scaled[i] * damp;
        blk = quantize_e8_8f_scalar(xd, err);
        code = codec.encode_exact(blk, found);
        if (found) return code;
        damp *= 0.85f;
    }
    return 0u;
}

static inline void unpack_e8_16b_scalar(uint16_t code, float scale, float out[8]) noexcept {
    const E8Block8 blk = E8ShellCodec::instance().decode(code);
    dequantize_e8_8f_scalar(blk, scale, out);
}
#endif

// 10. Compact 48-byte rANS-16 Codec (Alphabet <= 16 -> 16B header + 16*u16 freq = 48B, or raw bypass!)
#pragma pack(push, 1)
struct Rans16Header48 {
    uint32_t magic;        // 0x36315253u ("SR16")
    uint32_t orig_count;
    uint8_t  alphabet_sz;  // 1..16
    uint8_t  bits_per_sym; // 1..4
    uint8_t  raw_bypass;   // 0 = rANS-16 stream after 48B header; 1 = raw packed after 12B bypass header
    uint8_t  reserved;
    uint32_t final_state;
    uint16_t freq[16];
};
struct Rans16BypassHeader12 {
    uint32_t magic;        // 0x36315253u ("SR16")
    uint32_t orig_count;
    uint8_t  alphabet_sz;
    uint8_t  bits_per_sym;
    uint8_t  raw_bypass;   // 1
    uint8_t  reserved;
};
#pragma pack(pop)
static_assert(sizeof(Rans16Header48) == 48, "Rans16Header48 must be exactly 48 bytes");
static_assert(sizeof(Rans16BypassHeader12) == 12, "Rans16BypassHeader12 must be exactly 12 bytes");

static inline bool rans16_is_raw_bypass(const std::vector<uint8_t>& buf) noexcept {
    if (buf.size() < sizeof(Rans16BypassHeader12)) return true;
    Rans16BypassHeader12 bh{};
    std::memcpy(&bh, buf.data(), sizeof(bh));
    return bh.magic != 0x36315253u || bh.raw_bypass != 0u;
}

static inline bool rans16_encode_48b(const uint8_t* syms, size_t count, uint8_t alphabet_sz, std::vector<uint8_t>& out) {
    out.clear();
    if (alphabet_sz == 0 || alphabet_sz > 16) return false;
    if (count > 0 && !syms) return false;

    const uint8_t bits_per_sym = (alphabet_sz <= 2) ? 1 : (alphabet_sz <= 4) ? 2 : (alphabet_sz <= 8) ? 3 : 4;
    const size_t raw_packed_bytes = (count * bits_per_sym + 7u) / 8u;

    auto emit_raw_bypass = [&]() {
        out.assign(sizeof(Rans16BypassHeader12) + raw_packed_bytes, 0u);
        Rans16BypassHeader12 bh{};
        bh.magic        = 0x36315253u;
        bh.orig_count   = static_cast<uint32_t>(count);
        bh.alphabet_sz  = alphabet_sz;
        bh.bits_per_sym = bits_per_sym;
        bh.raw_bypass   = 1u;
        std::memcpy(out.data(), &bh, sizeof(bh));
        uint8_t* dst = out.data() + sizeof(bh);
        for (size_t i = 0; i < count; ++i) {
            const uint8_t s = static_cast<uint8_t>(syms[i] & ((1u << bits_per_sym) - 1u));
            const size_t bit_pos = i * bits_per_sym;
            const size_t byte_i  = bit_pos >> 3;
            const size_t bit_o   = bit_pos & 7u;
            dst[byte_i] |= static_cast<uint8_t>(s << bit_o);
            if (bit_o + bits_per_sym > 8u) {
                dst[byte_i + 1u] |= static_cast<uint8_t>(s >> (8u - bit_o));
            }
        }
    };

    if (count == 0) {
        emit_raw_bypass();
        return true;
    }

    constexpr uint32_t kProbBits  = 12u;
    constexpr uint32_t kProbScale = 1u << kProbBits; // 4096
    constexpr uint32_t kRansL     = 1u << 16u;       // 65536

    std::array<uint64_t, 16> counts{};
    for (size_t i = 0; i < count; ++i) {
        if (syms[i] >= alphabet_sz) return false;
        ++counts[syms[i]];
    }

    Rans16Header48 hdr{};
    hdr.magic        = 0x36315253u;
    hdr.orig_count   = static_cast<uint32_t>(count);
    hdr.alphabet_sz  = alphabet_sz;
    hdr.bits_per_sym = bits_per_sym;
    hdr.raw_bypass   = 0u;

    uint32_t sum_f = 0;
    uint8_t  max_s = 0;
    uint64_t max_c = 0;
    for (uint8_t s = 0; s < alphabet_sz; ++s) {
        if (counts[s] > 0) {
            uint32_t f = static_cast<uint32_t>((counts[s] * kProbScale) / count);
            if (f == 0) f = 1;
            hdr.freq[s] = static_cast<uint16_t>(f);
            sum_f += f;
            if (counts[s] > max_c) { max_c = counts[s]; max_s = s; }
        }
    }
    if (sum_f < kProbScale) {
        hdr.freq[max_s] = static_cast<uint16_t>(hdr.freq[max_s] + (kProbScale - sum_f));
    } else if (sum_f > kProbScale) {
        uint32_t ex = sum_f - kProbScale;
        for (uint8_t s = 0; s < alphabet_sz && ex > 0; ++s) {
            if (hdr.freq[s] > 1) {
                uint32_t d = std::min<uint32_t>(ex, hdr.freq[s] - 1u);
                hdr.freq[s] = static_cast<uint16_t>(hdr.freq[s] - d);
                ex -= d;
            }
        }
    }

    std::array<uint16_t, 16> cdf{};
    uint32_t c = 0;
    for (uint8_t s = 0; s < alphabet_sz; ++s) {
        cdf[s] = static_cast<uint16_t>(c);
        c += hdr.freq[s];
    }

    std::vector<uint16_t> rev_words;
    rev_words.reserve(count / 2 + 8);
    uint32_t x = kRansL;
    for (size_t i = count; i-- > 0;) {
        const uint8_t  s  = syms[i];
        const uint32_t f  = hdr.freq[s];
        const uint32_t x_max = ((kRansL >> kProbBits) << 16u) * f;
        if (x >= x_max) {
            rev_words.push_back(static_cast<uint16_t>(x & 0xFFFFu));
            x >>= 16u;
        }
        x = ((x / f) << kProbBits) + (x % f) + cdf[s];
    }
    hdr.final_state = x;

    const size_t rans_total_bytes = sizeof(Rans16Header48) + rev_words.size() * sizeof(uint16_t);
    if (rans_total_bytes >= raw_packed_bytes) {
        emit_raw_bypass();
        return true;
    }

    out.resize(rans_total_bytes);
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    for (size_t i = 0; i < rev_words.size(); ++i) {
        write_le<uint16_t>(out.data() + sizeof(hdr) + i * sizeof(uint16_t),
                           rev_words[rev_words.size() - 1u - i]);
    }
    return true;
}

static inline bool rans16_decode_48b(const uint8_t* in, size_t in_bytes, uint8_t* syms_out, size_t expected_count) {
    if (!in || in_bytes < sizeof(Rans16BypassHeader12)) return false;
    Rans16BypassHeader12 bh{};
    std::memcpy(&bh, in, sizeof(bh));
    if (bh.magic != 0x36315253u || bh.orig_count != expected_count) return false;
    if (expected_count == 0) return true;
    if (!syms_out) return false;

    if (bh.raw_bypass != 0u) {
        const size_t need = sizeof(Rans16BypassHeader12) + (expected_count * bh.bits_per_sym + 7u) / 8u;
        if (in_bytes < need || bh.bits_per_sym == 0 || bh.bits_per_sym > 4) return false;
        const uint8_t* src = in + sizeof(Rans16BypassHeader12);
        const uint8_t  mask = static_cast<uint8_t>((1u << bh.bits_per_sym) - 1u);
        for (size_t i = 0; i < expected_count; ++i) {
            const size_t bit_pos = i * bh.bits_per_sym;
            const size_t byte_i  = bit_pos >> 3;
            const size_t bit_o   = bit_pos & 7u;
            uint32_t val = static_cast<uint32_t>(src[byte_i]) >> bit_o;
            if (bit_o + bh.bits_per_sym > 8u) {
                val |= static_cast<uint32_t>(src[byte_i + 1u]) << (8u - bit_o);
            }
            syms_out[i] = static_cast<uint8_t>(val & mask);
        }
        return true;
    }

    if (in_bytes < sizeof(Rans16Header48)) return false;
    Rans16Header48 hdr{};
    std::memcpy(&hdr, in, sizeof(hdr));
    if (hdr.alphabet_sz == 0 || hdr.alphabet_sz > 16) return false;

    constexpr uint32_t kProbBits  = 12u;
    constexpr uint32_t kProbScale = 1u << kProbBits;
    constexpr uint32_t kMask      = kProbScale - 1u;
    constexpr uint32_t kRansL     = 1u << 16u;

    std::array<uint32_t, kProbScale> slot_tbl{};
    uint32_t c = 0;
    for (uint8_t s = 0; s < hdr.alphabet_sz; ++s) {
        const uint32_t f = hdr.freq[s];
        if (c + f > kProbScale) return false;
        const uint32_t sf = (static_cast<uint32_t>(s) << 24) | (f << 12);
        for (uint32_t k = 0; k < f; ++k) slot_tbl[c + k] = sf | k;
        c += f;
    }
    if (c != kProbScale) return false;

    const uint8_t* wbytes = in + sizeof(Rans16Header48);
    const size_t n_words  = (in_bytes - sizeof(Rans16Header48)) / sizeof(uint16_t);
    size_t widx = 0;
    uint32_t x = hdr.final_state;

    for (size_t i = 0; i < expected_count; ++i) {
        const uint32_t info = slot_tbl[x & kMask];
        const uint8_t  s    = static_cast<uint8_t>(info >> 24);
        const uint32_t f    = (info >> 12) & 0xFFFu;
        const uint32_t bias = info & 0xFFFu;
        syms_out[i] = s;
        x = f * (x >> kProbBits) + bias;
        if (x < kRansL) {
            if (widx >= n_words) return false;
            uint16_t w = 0;
            std::memcpy(&w, wbytes + widx * sizeof(uint16_t), sizeof(uint16_t));
            ++widx;
            x = (x << 16u) | static_cast<uint32_t>(w);
        }
    }
    return true;
}

// 8. Unified QuantVecB (1/2/3/4b Lloyd-Max + E8 + H-QUBO)
inline constexpr std::array<float, 2>  kLloydMax1 = {-1.0f, 1.0f};
inline constexpr std::array<float, 4>  kLloydMax2 = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
inline constexpr std::array<float, 8>  kLloydMax3 = {
    -2.1519f, -1.3439f, -0.7560f, -0.2451f, 0.2451f, 0.7560f, 1.3439f, 2.1519f
};
inline constexpr std::array<float, 16> kLloydMax4 = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};

// 4-accumulator fused in-register AVX2 E8 dot product (32 floats/iter, 0 temp buffer bounce, 0 stack spills)
static inline float dot_e8_16b_avx2(
    const uint8_t* __restrict payload,
    uint32_t dim,
    float scale,
    const float* __restrict x) noexcept
{
    if (!payload || !x || dim == 0u) return 0.0f;
    const uint32_t n_blk = dim / 8u;
    const uint32_t tail  = dim % 8u;
    const uint64_t* const tbl = E8ShellCodec::instance().decode_tbl.data();

#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    uint32_t b = 0u;
    for (; b + 4u <= n_blk; b += 4u) {
        uint16_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
        std::memcpy(&c0, payload + (b + 0u) * 2u, 2u);
        std::memcpy(&c1, payload + (b + 1u) * 2u, 2u);
        std::memcpy(&c2, payload + (b + 2u) * 2u, 2u);
        std::memcpy(&c3, payload + (b + 3u) * 2u, 2u);
        const uint64_t k0 = (c0 < E8ShellCodec::kNumCodes) ? tbl[c0] : 0ULL;
        const uint64_t k1 = (c1 < E8ShellCodec::kNumCodes) ? tbl[c1] : 0ULL;
        const uint64_t k2 = (c2 < E8ShellCodec::kNumCodes) ? tbl[c2] : 0ULL;
        const uint64_t k3 = (c3 < E8ShellCodec::kNumCodes) ? tbl[c3] : 0ULL;
        const float* xp = x + static_cast<size_t>(b) * 8u;
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<long long>(k0)))), _mm256_loadu_ps(xp +  0u), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<long long>(k1)))), _mm256_loadu_ps(xp +  8u), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<long long>(k2)))), _mm256_loadu_ps(xp + 16u), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<long long>(k3)))), _mm256_loadu_ps(xp + 24u), acc3);
    }
    for (; b < n_blk; ++b) {
        uint16_t code = 0u;
        std::memcpy(&code, payload + b * 2u, 2u);
        const uint64_t k = (code < E8ShellCodec::kNumCodes) ? tbl[code] : 0ULL;
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<long long>(k)))), _mm256_loadu_ps(x + static_cast<size_t>(b) * 8u), acc0);
    }
    float sum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3))) * (0.5f * scale);
#else
    float acc = 0.0f;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        uint16_t code = 0u;
        std::memcpy(&code, payload + b * 2u, 2u);
        const uint64_t k = (code < E8ShellCodec::kNumCodes) ? tbl[code] : 0ULL;
        int8_t coords[8];
        std::memcpy(coords, &k, 8u);
        const float* xp = x + static_cast<size_t>(b) * 8u;
        for (int i = 0; i < 8; ++i) {
            acc += static_cast<float>(coords[i]) * xp[i];
        }
    }
    float sum = acc * (0.5f * scale);
#endif
    if (tail > 0u) {
        const uint8_t* tsrc = payload + n_blk * 2u;
        for (uint32_t t = 0u; t < tail; ++t) {
            const uint8_t q = (tsrc[t >> 2] >> ((t & 3u) * 2u)) & 3u;
            sum += scale * kLloydMax2[q] * x[n_blk * 8u + t];
        }
    }
    return sum;
}

// 4-block unrolled fused in-register AVX2 E8 AXPY: y[i] += coeff_scale * e8_unscaled[i] (32 floats/iter, 0 spills)
static inline void axpy_e8_16b_avx2(
    const uint8_t* __restrict payload,
    uint32_t dim,
    float coeff_scale,
    float* __restrict y) noexcept
{
    if (!payload || !y || dim == 0u) return;
    const uint32_t n_blk = dim / 8u;
    const uint32_t tail  = dim % 8u;
    const uint64_t* const tbl = E8ShellCodec::instance().decode_tbl.data();
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 vhs = _mm256_set1_ps(0.5f * coeff_scale);

    uint32_t b = 0u;
    for (; b + 4u <= n_blk; b += 4u) {
        uint16_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
        std::memcpy(&c0, payload + (b + 0u) * 2u, 2u);
        std::memcpy(&c1, payload + (b + 1u) * 2u, 2u);
        std::memcpy(&c2, payload + (b + 2u) * 2u, 2u);
        std::memcpy(&c3, payload + (b + 3u) * 2u, 2u);
        const uint64_t k0 = (c0 < E8ShellCodec::kNumCodes) ? tbl[c0] : 0ULL;
        const uint64_t k1 = (c1 < E8ShellCodec::kNumCodes) ? tbl[c1] : 0ULL;
        const uint64_t k2 = (c2 < E8ShellCodec::kNumCodes) ? tbl[c2] : 0ULL;
        const uint64_t k3 = (c3 < E8ShellCodec::kNumCodes) ? tbl[c3] : 0ULL;
        float* yp = y + static_cast<size_t>(b) * 8u;
        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<long long>(k0))));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<long long>(k1))));
        const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<long long>(k2))));
        const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<long long>(k3))));
        _mm256_storeu_ps(yp +  0u, _mm256_fmadd_ps(vhs, w0, _mm256_loadu_ps(yp +  0u)));
        _mm256_storeu_ps(yp +  8u, _mm256_fmadd_ps(vhs, w1, _mm256_loadu_ps(yp +  8u)));
        _mm256_storeu_ps(yp + 16u, _mm256_fmadd_ps(vhs, w2, _mm256_loadu_ps(yp + 16u)));
        _mm256_storeu_ps(yp + 24u, _mm256_fmadd_ps(vhs, w3, _mm256_loadu_ps(yp + 24u)));
    }
    for (; b < n_blk; ++b) {
        uint16_t code = 0u;
        std::memcpy(&code, payload + b * 2u, 2u);
        const uint64_t k = (code < E8ShellCodec::kNumCodes) ? tbl[code] : 0ULL;
        float* yp = y + static_cast<size_t>(b) * 8u;
        const __m256 w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<long long>(k))));
        _mm256_storeu_ps(yp, _mm256_fmadd_ps(vhs, w, _mm256_loadu_ps(yp)));
    }
#else
    const float hs = 0.5f * coeff_scale;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        uint16_t code = 0u;
        std::memcpy(&code, payload + b * 2u, 2u);
        const uint64_t k = (code < E8ShellCodec::kNumCodes) ? tbl[code] : 0ULL;
        int8_t coords[8];
        std::memcpy(coords, &k, 8u);
        float* yp = y + static_cast<size_t>(b) * 8u;
        for (int i = 0; i < 8; ++i) {
            yp[i] += hs * static_cast<float>(coords[i]);
        }
    }
#endif
    if (tail > 0u) {
        const uint8_t* tsrc = payload + n_blk * 2u;
        for (uint32_t t = 0u; t < tail; ++t) {
            const uint8_t q = (tsrc[t >> 2] >> ((t & 3u) * 2u)) & 3u;
            y[n_blk * 8u + t] += coeff_scale * kLloydMax2[q];
        }
    }
}

enum class VectorQuantMode : uint8_t {
    LloydMaxScalar = 0,
    E8Lattice2b    = 1,
    HQuboBipolar1b = 2,
    HQuboTernary2b = 3
};

struct QuantVecB {
    uint32_t        dim = 0;
    uint8_t         bits = 2;              // 1, 2, 3, or 4
    VectorQuantMode mode = VectorQuantMode::LloydMaxScalar;
    uint16_t        scale_fp16 = 0;
    uint8_t         rans_compressed = 0;   // 1 iff 48B rANS-16 strictly beats raw packed bytes
    std::vector<uint8_t> payload;

    size_t wire_nbytes() const noexcept {
        return 3u + payload.size(); // 2B scale_fp16 + 1B flags/bits/mode + payload
    }
};

// H-Metric Bipolar QUBO / Hopfield Coordinate Descent (1-bit)
static inline float solve_h_qubo_bipolar1b_avx2(
    const float* __restrict v_rot,
    const float* __restrict H_rot,
    uint32_t N,
    int8_t* __restrict s_out,
    float* __restrict g_scratch,
    uint32_t sweeps = 3) noexcept
{
    if (N == 0) return 0.0f;
    for (uint32_t i = 0; i < N; ++i) s_out[i] = (v_rot[i] >= 0.0f) ? int8_t(1) : int8_t(-1);

    auto compute_optimal_alpha = [&]() noexcept -> float {
        double num = 0.0, den = 1e-12;
        for (uint32_t i = 0; i < N; ++i) {
            const float* row = H_rot + size_t(i) * N;
            const float hv = dot_f32_avx2(row, v_rot, N);
            double hs = 0.0;
            for (uint32_t j = 0; j < N; ++j) hs += static_cast<double>(row[j]) * static_cast<double>(s_out[j]);
            num += static_cast<double>(s_out[i]) * static_cast<double>(hv);
            den += static_cast<double>(s_out[i]) * hs;
        }
        return static_cast<float>(std::max(num / den, 1e-7));
    };

    float alpha = compute_optimal_alpha();
    std::vector<float> diff(N);
    for (uint32_t i = 0; i < N; ++i) diff[i] = v_rot[i] - alpha * static_cast<float>(s_out[i]);
    for (uint32_t i = 0; i < N; ++i) g_scratch[i] = dot_f32_avx2(H_rot + size_t(i) * N, diff.data(), N);

    for (uint32_t sw = 0; sw < sweeps; ++sw) {
        uint32_t flips = 0;
        for (uint32_t i = 0; i < N; ++i) {
            const float si  = static_cast<float>(s_out[i]);
            const float hii = H_rot[size_t(i) * N + i];
            const float delta_e = 4.0f * alpha * (si * g_scratch[i] + alpha * hii);
            if (delta_e < -1e-9f) {
                s_out[i] = static_cast<int8_t>(-s_out[i]);
                const float step = 2.0f * alpha * si;
                const float* hrow  = H_rot + size_t(i) * N;
                uint32_t j = 0;
#if defined(__AVX2__) && defined(__FMA__)
                const __m256 vstep = _mm256_set1_ps(step);
                for (; j + 8 <= N; j += 8) {
                    const __m256 g = _mm256_loadu_ps(g_scratch + j);
                    const __m256 h = _mm256_loadu_ps(hrow + j);
                    _mm256_storeu_ps(g_scratch + j, _mm256_fmadd_ps(vstep, h, g));
                }
#endif
                for (; j < N; ++j) g_scratch[j] += step * hrow[j];
                ++flips;
            }
        }
        if (flips == 0) break;
        alpha = compute_optimal_alpha();
        for (uint32_t i = 0; i < N; ++i) diff[i] = v_rot[i] - alpha * static_cast<float>(s_out[i]);
        for (uint32_t i = 0; i < N; ++i) g_scratch[i] = dot_f32_avx2(H_rot + size_t(i) * N, diff.data(), N);
    }
    return alpha;
}

static inline float solve_h_qubo_2bit_avx2(
    const float* __restrict v_rot,
    const float* __restrict H_rot,
    uint32_t N,
    uint8_t* __restrict codes_out,
    float* __restrict g_scratch,
    uint32_t sweeps = 2) noexcept
{
    if (N == 0) return 0.0f;
    double sq = 0.0;
    for (uint32_t i = 0; i < N; ++i) sq += static_cast<double>(v_rot[i]) * v_rot[i];
    float scale = std::max(1e-8f, static_cast<float>(std::sqrt(sq / static_cast<double>(N))));

    for (uint32_t i = 0; i < N; ++i) {
        const float z = v_rot[i] / scale;
        uint8_t best = 0;
        float best_d = std::abs(z - kLloydMax2[0]);
        for (uint8_t l = 1; l < 4; ++l) {
            const float d = std::abs(z - kLloydMax2[l]);
            if (d < best_d) { best_d = d; best = l; }
        }
        codes_out[i] = best;
    }

    auto recompute_scale = [&]() noexcept -> float {
        double num = 0.0, den = 1e-12;
        for (uint32_t i = 0; i < N; ++i) {
            const float* row = H_rot + size_t(i) * N;
            const float hv = dot_f32_avx2(row, v_rot, N);
            double hq = 0.0;
            for (uint32_t j = 0; j < N; ++j) hq += static_cast<double>(row[j]) * kLloydMax2[codes_out[j]];
            num += static_cast<double>(kLloydMax2[codes_out[i]]) * hv;
            den += static_cast<double>(kLloydMax2[codes_out[i]]) * hq;
        }
        return static_cast<float>(std::max(num / den, 1e-8));
    };

    scale = recompute_scale();
    std::vector<float> diff(N);
    for (uint32_t i = 0; i < N; ++i) diff[i] = v_rot[i] - scale * kLloydMax2[codes_out[i]];
    for (uint32_t i = 0; i < N; ++i) g_scratch[i] = dot_f32_avx2(H_rot + size_t(i) * N, diff.data(), N);

    for (uint32_t sw = 0; sw < sweeps; ++sw) {
        uint32_t changes = 0;
        for (uint32_t i = 0; i < N; ++i) {
            const uint8_t old_c = codes_out[i];
            const float old_q = scale * kLloydMax2[old_c];
            const float hii = H_rot[size_t(i) * N + i];
            uint8_t best_c = old_c;
            float best_de = 0.0f;
            for (uint8_t c = 0; c < 4; ++c) {
                if (c == old_c) continue;
                const float dq = scale * kLloydMax2[c] - old_q; // q_new - q_old => diff_new = diff_old - dq*e_i
                const float de = dq * dq * hii - 2.0f * dq * g_scratch[i];
                if (de < best_de - 1e-9f) {
                    best_de = de;
                    best_c = c;
                }
            }
            if (best_c != old_c) {
                const float step = -(scale * kLloydMax2[best_c] - old_q);
                codes_out[i] = best_c;
                const float* hrow = H_rot + size_t(i) * N;
                uint32_t j = 0;
#if defined(__AVX2__) && defined(__FMA__)
                const __m256 vstep = _mm256_set1_ps(step);
                for (; j + 8 <= N; j += 8) {
                    _mm256_storeu_ps(g_scratch + j, _mm256_fmadd_ps(vstep, _mm256_loadu_ps(hrow + j), _mm256_loadu_ps(g_scratch + j)));
                }
#endif
                for (; j < N; ++j) g_scratch[j] += step * hrow[j];
                ++changes;
            }
        }
        if (changes == 0) break;
        scale = recompute_scale();
        for (uint32_t i = 0; i < N; ++i) diff[i] = v_rot[i] - scale * kLloydMax2[codes_out[i]];
        for (uint32_t i = 0; i < N; ++i) g_scratch[i] = dot_f32_avx2(H_rot + size_t(i) * N, diff.data(), N);
    }
    return scale;
}

static inline size_t quantvec_raw_packed_bytes(uint32_t dim, uint8_t bits, VectorQuantMode mode) noexcept {
    if (mode == VectorQuantMode::E8Lattice2b) {
        const size_t full_blocks = dim / 8u;
        const size_t tail = dim % 8u;
        return full_blocks * 2u + ((tail * 2u + 7u) / 8u);
    }
    if (bits == 1u) return ((dim + 31u) >> 5) * 4u;
    if (bits == 2u) return ((dim + 15u) >> 4) * 4u;
    if (bits == 3u) return ((dim + 9u) / 10u) * 4u;
    return ((dim + 7u) >> 3) * 4u;
}

static inline QuantVecB quantize_vec_b(
    const float* v, uint32_t dim, uint8_t bits,
    VectorQuantMode mode = VectorQuantMode::LloydMaxScalar,
    const float* opt_H_rot = nullptr,
    bool try_rans16 = false)
{
    QuantVecB qv{};
    qv.dim  = dim;
    qv.bits = (mode == VectorQuantMode::E8Lattice2b) ? uint8_t(2) : std::clamp<uint8_t>(bits, 1, 4);
    qv.mode = mode;
    if (dim == 0 || !v) return qv;

    if (mode == VectorQuantMode::E8Lattice2b) {
        // Compute RMS and perform 4-scale search minimizing reconstruction MSE
        double sq = 0.0;
        for (uint32_t i = 0; i < dim; ++i) sq += static_cast<double>(v[i]) * v[i];
        const float rms = std::max(1e-8f, static_cast<float>(std::sqrt(sq / static_cast<double>(dim))));
        const uint32_t n_blk = dim / 8u;
        const uint32_t tail  = dim % 8u;
        const size_t raw_bytes = quantvec_raw_packed_bytes(dim, 2, VectorQuantMode::E8Lattice2b);

        static constexpr float kE8Scales[4] = {0.72f, 0.88f, 1.06f, 1.28f};
        double best_mse = 1e300;
        uint16_t best_sc16 = float_to_f16(rms);
        std::vector<uint8_t> best_pay(raw_bytes, 0u);

        auto eval_and_pack_e8 = [&](uint16_t sc16, std::vector<uint8_t>& pay_out) -> double {
            const float sc = std::max(1e-8f, f16_to_float(sc16));
            const float inv_sc = 1.0f / sc;

            pay_out.assign(raw_bytes, 0u);
            double mse = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256 vinv = _mm256_set1_ps(inv_sc);
            for (uint32_t b = 0; b < n_blk; ++b) {
                const __m256 vx = _mm256_loadu_ps(v + b * 8u);
                const uint16_t code = pack_e8_16b(_mm256_mul_ps(vx, vinv));
                std::memcpy(pay_out.data() + b * 2u, &code, 2);
                const __m256 rec = unpack_e8_16b_avx2(code, sc);
                const __m256 err = _mm256_sub_ps(vx, rec);
                mse += static_cast<double>(hsum256_ps(_mm256_mul_ps(err, err)));
            }
#else
            for (uint32_t b = 0; b < n_blk; ++b) {
                float xs[8], rec[8];
                const float* vp = v + b * 8u;
                for (int i = 0; i < 8; ++i) xs[i] = vp[i] * inv_sc;
                const uint16_t code = pack_e8_16b_scalar(xs);
                std::memcpy(pay_out.data() + b * 2u, &code, 2);
                unpack_e8_16b_scalar(code, sc, rec);
                for (int i = 0; i < 8; ++i) {
                    const float e = vp[i] - rec[i];
                    mse += static_cast<double>(e) * e;
                }
            }
#endif
            if (tail > 0) {
                uint8_t* tdst = pay_out.data() + n_blk * 2u;
                for (uint32_t t = 0; t < tail; ++t) {
                    const float z = v[n_blk * 8u + t] * inv_sc;
                    uint8_t q = 0;
                    if (z >= 0.0f) q = (z >= 0.9815988f) ? 3u : 2u;
                    else           q = (z >= -0.9815988f) ? 1u : 0u;
                    tdst[t >> 2] |= static_cast<uint8_t>(q << ((t & 3u) * 2u));
                    const float d = v[n_blk * 8u + t] - sc * kLloydMax2[q];
                    mse += static_cast<double>(d) * d;
                }
            }
            return mse;
        };

        std::vector<uint8_t> cand_pay;
        for (float cand : kE8Scales) {
            const uint16_t sc16 = float_to_f16(cand * rms);
            const double mse = eval_and_pack_e8(sc16, cand_pay);
            if (mse < best_mse) {
                best_mse  = mse;
                best_sc16 = sc16;
                best_pay  = cand_pay;
            }
        }

        // 1 analytical closed-form least-squares scale refinement step:
        // s* = sum(v_i * c_i) / sum(c_i^2) where c_i = 0.5f * coords[i] (and kLloydMax2[q] on tail)
        {
            const uint64_t* const tbl = E8ShellCodec::instance().decode_tbl.data();
            double num = 0.0, den = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256 vhalf = _mm256_set1_ps(0.5f);
            for (uint32_t b = 0; b < n_blk; ++b) {
                uint16_t code = 0u;
                std::memcpy(&code, best_pay.data() + b * 2u, 2u);
                const uint64_t k = (code < E8ShellCodec::kNumCodes) ? tbl[code] : 0ULL;
                const __m256 vc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<long long>(k)))), vhalf);
                const __m256 vx = _mm256_loadu_ps(v + b * 8u);
                num += static_cast<double>(hsum256_ps(_mm256_mul_ps(vx, vc)));
                den += static_cast<double>(hsum256_ps(_mm256_mul_ps(vc, vc)));
            }
#else
            for (uint32_t b = 0; b < n_blk; ++b) {
                uint16_t code = 0u;
                std::memcpy(&code, best_pay.data() + b * 2u, 2u);
                const uint64_t k = (code < E8ShellCodec::kNumCodes) ? tbl[code] : 0ULL;
                int8_t coords[8];
                std::memcpy(coords, &k, 8u);
                const float* vp = v + b * 8u;
                for (int i = 0; i < 8; ++i) {
                    const double c = 0.5 * static_cast<double>(coords[i]);
                    num += static_cast<double>(vp[i]) * c;
                    den += c * c;
                }
            }
#endif
            if (tail > 0) {
                const uint8_t* tsrc = best_pay.data() + n_blk * 2u;
                for (uint32_t t = 0; t < tail; ++t) {
                    const uint8_t q = (tsrc[t >> 2] >> ((t & 3u) * 2u)) & 3u;
                    const double c = static_cast<double>(kLloydMax2[q]);
                    num += static_cast<double>(v[n_blk * 8u + t]) * c;
                    den += c * c;
                }
            }
            if (den > 1e-12 && num > 0.0) {
                const uint16_t ref_sc16 = float_to_f16(std::max(1e-8f, static_cast<float>(num / den)));
                if (ref_sc16 != best_sc16) {
                    const float ref_sc = std::max(1e-8f, f16_to_float(ref_sc16));
                    // Check MSE of keeping best_pay at refined scale ref_sc
                    double same_mse = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
                    const __m256 vref = _mm256_set1_ps(0.5f * ref_sc);
                    for (uint32_t b = 0; b < n_blk; ++b) {
                        uint16_t code = 0u;
                        std::memcpy(&code, best_pay.data() + b * 2u, 2u);
                        const uint64_t k = (code < E8ShellCodec::kNumCodes) ? tbl[code] : 0ULL;
                        const __m256 rec = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<long long>(k)))), vref);
                        const __m256 err = _mm256_sub_ps(_mm256_loadu_ps(v + b * 8u), rec);
                        same_mse += static_cast<double>(hsum256_ps(_mm256_mul_ps(err, err)));
                    }
#else
                    const float href = 0.5f * ref_sc;
                    for (uint32_t b = 0; b < n_blk; ++b) {
                        uint16_t code = 0u;
                        std::memcpy(&code, best_pay.data() + b * 2u, 2u);
                        const uint64_t k = (code < E8ShellCodec::kNumCodes) ? tbl[code] : 0ULL;
                        int8_t coords[8];
                        std::memcpy(coords, &k, 8u);
                        const float* vp = v + b * 8u;
                        for (int i = 0; i < 8; ++i) {
                            const float e = vp[i] - static_cast<float>(coords[i]) * href;
                            same_mse += static_cast<double>(e) * e;
                        }
                    }
#endif
                    if (tail > 0) {
                        const uint8_t* tsrc = best_pay.data() + n_blk * 2u;
                        for (uint32_t t = 0; t < tail; ++t) {
                            const uint8_t q = (tsrc[t >> 2] >> ((t & 3u) * 2u)) & 3u;
                            const float d = v[n_blk * 8u + t] - ref_sc * kLloydMax2[q];
                            same_mse += static_cast<double>(d) * d;
                        }
                    }
                    if (same_mse < best_mse) {
                        best_mse  = same_mse;
                        best_sc16 = ref_sc16;
                    }
                    // Re-pack once with refined scale s* and accept if strictly lower MSE
                    const double repack_mse = eval_and_pack_e8(ref_sc16, cand_pay);
                    if (repack_mse < best_mse) {
                        best_mse  = repack_mse;
                        best_sc16 = ref_sc16;
                        best_pay  = std::move(cand_pay);
                    }
                }
            }
        }
        qv.scale_fp16 = best_sc16;
        qv.payload    = std::move(best_pay);
        return qv;
    }

    // 1/2/3/4-bit Lloyd-Max or H-QUBO
    std::vector<uint8_t> codes(dim, 0u);
    float scale = 1e-8f;

    if (mode == VectorQuantMode::HQuboBipolar1b && opt_H_rot != nullptr) {
        qv.bits = 1u;
        std::vector<int8_t> s_out(dim);
        std::vector<float>  g_scr(dim);
        scale = solve_h_qubo_bipolar1b_avx2(v, opt_H_rot, dim, s_out.data(), g_scr.data(), 3);
        for (uint32_t i = 0; i < dim; ++i) codes[i] = (s_out[i] > 0) ? 1u : 0u;
    } else if (mode == VectorQuantMode::HQuboTernary2b && opt_H_rot != nullptr) {
        qv.bits = 2u;
        std::vector<float> g_scr(dim);
        scale = solve_h_qubo_2bit_avx2(v, opt_H_rot, dim, codes.data(), g_scr.data(), 2);
    } else {
        double sq = 0.0;
        for (uint32_t i = 0; i < dim; ++i) sq += static_cast<double>(v[i]) * v[i];
        scale = std::max(1e-8f, static_cast<float>(std::sqrt(sq / static_cast<double>(dim))));

        const float* cb = nullptr;
        uint8_t n_lev = 0;
        if (qv.bits == 1u)      { cb = kLloydMax1.data(); n_lev = 2u; }
        else if (qv.bits == 2u) { cb = kLloydMax2.data(); n_lev = 4u; }
        else if (qv.bits == 3u) { cb = kLloydMax3.data(); n_lev = 8u; }
        else                    { cb = kLloydMax4.data(); n_lev = 16u; }

        if (qv.bits == 1u) {
            double abs_sum = 0.0;
            for (uint32_t i = 0; i < dim; ++i) {
                codes[i] = (v[i] >= 0.0f) ? 1u : 0u;
                abs_sum += std::abs(v[i]);
            }
            scale = std::max(1e-8f, static_cast<float>(abs_sum / static_cast<double>(dim)));
        } else {
            for (int it = 0; it < 2; ++it) {
                const float inv_s = 1.0f / std::max(scale, 1e-8f);
                double num = 0.0, den = 0.0;
                for (uint32_t i = 0; i < dim; ++i) {
                    const float z = v[i] * inv_s;
                    uint8_t best = 0;
                    float best_d = std::abs(z - cb[0]);
                    for (uint8_t l = 1; l < n_lev; ++l) {
                        const float d = std::abs(z - cb[l]);
                        if (d < best_d) { best_d = d; best = l; }
                    }
                    codes[i] = best;
                    num += static_cast<double>(v[i]) * cb[best];
                    den += static_cast<double>(cb[best]) * cb[best];
                }
                if (den > 1e-12) scale = std::max(1e-8f, static_cast<float>(num / den));
            }
        }
    }

    qv.scale_fp16 = float_to_f16(scale);

    // Try 48B rANS-16 ONLY if requested and strictly smaller than raw packed
    const size_t raw_bytes = quantvec_raw_packed_bytes(dim, qv.bits, qv.mode);
    if (try_rans16) {
        std::vector<uint8_t> rbuf;
        if (rans16_encode_48b(codes.data(), dim, static_cast<uint8_t>(1u << qv.bits), rbuf) &&
            !rans16_is_raw_bypass(rbuf) && rbuf.size() < raw_bytes) {
            qv.rans_compressed = 1u;
            qv.payload = std::move(rbuf);
            return qv;
        }
    }

    qv.rans_compressed = 0u;
    qv.payload.assign(raw_bytes, 0u);
    std::vector<uint32_t> words((raw_bytes + 3u) / 4u, 0u);

    if (qv.bits == 1u) {
        for (uint32_t i = 0; i < dim; ++i) {
            if (codes[i]) words[i >> 5] |= (1u << (i & 31u));
        }
    } else if (qv.bits == 2u) {
        for (uint32_t i = 0; i < dim; ++i) {
            words[i >> 4] |= (static_cast<uint32_t>(codes[i] & 3u) << ((i & 15u) * 2u));
        }
    } else if (qv.bits == 3u) {
        for (uint32_t i = 0; i < dim; ++i) {
            words[i / 10u] |= (static_cast<uint32_t>(codes[i] & 7u) << ((i % 10u) * 3u));
        }
    } else {
        for (uint32_t i = 0; i < dim; ++i) {
            words[i >> 3] |= (static_cast<uint32_t>(codes[i] & 15u) << ((i & 7u) * 4u));
        }
    }
    if (raw_bytes > 0u) {
        std::memcpy(qv.payload.data(), words.data(), raw_bytes);
    }
    return qv;
}

static inline void dequantize_vec_b(const QuantVecB& qv, float* out) noexcept {
    if (qv.dim == 0 || !out) return;
    const float sc = f16_to_float(qv.scale_fp16);

    if (qv.mode == VectorQuantMode::E8Lattice2b) {
        const uint32_t n_blk = qv.dim / 8u;
        const uint32_t tail  = qv.dim % 8u;
        for (uint32_t b = 0; b < n_blk; ++b) {
            uint16_t code = 0;
            std::memcpy(&code, qv.payload.data() + b * 2u, 2);
#if defined(__AVX2__) && defined(__FMA__)
            _mm256_storeu_ps(out + b * 8u, unpack_e8_16b_avx2(code, sc));
#else
            unpack_e8_16b_scalar(code, sc, out + b * 8u);
#endif
        }
        if (tail > 0) {
            const uint8_t* tsrc = qv.payload.data() + n_blk * 2u;
            for (uint32_t t = 0; t < tail; ++t) {
                const uint8_t q = (tsrc[t >> 2] >> ((t & 3u) * 2u)) & 3u;
                out[n_blk * 8u + t] = sc * kLloydMax2[q];
            }
        }
        return;
    }

    if (qv.rans_compressed != 0u) {
        std::vector<uint8_t> codes(qv.dim, 0u);
        if (!rans16_decode_48b(qv.payload.data(), qv.payload.size(), codes.data(), qv.dim)) {
            std::fill_n(out, qv.dim, 0.0f);
            return;
        }
        const float* cb = (qv.bits == 1u) ? kLloydMax1.data()
                        : (qv.bits == 2u) ? kLloydMax2.data()
                        : (qv.bits == 3u) ? kLloydMax3.data()
                                          : kLloydMax4.data();
        for (uint32_t i = 0; i < qv.dim; ++i) out[i] = sc * cb[codes[i]];
        return;
    }

    auto load_word = [&](uint32_t widx) noexcept -> uint32_t {
        return read_le<uint32_t>(qv.payload.data() + static_cast<size_t>(widx) * 4u);
    };
    if (qv.bits == 1u) {
        for (uint32_t i = 0; i < qv.dim; ++i) {
            const uint32_t b = (load_word(i >> 5) >> (i & 31u)) & 1u;
            out[i] = b ? sc : -sc;
        }
    } else if (qv.bits == 2u) {
        for (uint32_t i = 0; i < qv.dim; ++i) {
            out[i] = sc * kLloydMax2[(load_word(i >> 4) >> ((i & 15u) * 2u)) & 3u];
        }
    } else if (qv.bits == 3u) {
        for (uint32_t i = 0; i < qv.dim; ++i) {
            out[i] = sc * kLloydMax3[(load_word(i / 10u) >> ((i % 10u) * 3u)) & 7u];
        }
    } else {
        for (uint32_t i = 0; i < qv.dim; ++i) {
            out[i] = sc * kLloydMax4[(load_word(i >> 3) >> ((i & 7u) * 4u)) & 15u];
        }
    }
}

// 9. Zero-Multiply Zen+ vpshufb 4x16 T-MAC LUT Builder & Dot Kernel (<= 24 KB L1d tile!)
static inline void build_tmac_lut_4x16(const float* x, size_t n, int8_t* lut_q8_out, float* block_scales_out) noexcept {
    if (!x || !lut_q8_out || !block_scales_out || n == 0) return;
    // Each group of 64 weights = 16 quartets = 16 * 16 = 256 B LUT; for n=5120 -> 20 KB <= 24 KB L1d!
    const size_t n_blocks = (n + 63u) / 64u;
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const size_t base = blk * 64u;
        const size_t len  = std::min<size_t>(64u, n - base);
        float max_q = 1e-8f;
        for (size_t q = 0; q < (len + 3u) / 4u; ++q) {
            float s = 0.0f;
            for (size_t j = 0; j < 4u; ++j) {
                const size_t idx = base + q * 4u + j;
                if (idx < n) s += std::abs(x[idx]);
            }
            if (s > max_q) max_q = s;
        }
        const float inv_sc = 127.0f / max_q;
        block_scales_out[blk] = max_q / 127.0f;
        for (size_t q = 0; q < 16u; ++q) {
            float v[4]{0.0f, 0.0f, 0.0f, 0.0f};
            for (size_t j = 0; j < 4u; ++j) {
                const size_t idx = base + q * 4u + j;
                if (idx < n) v[j] = x[idx] * inv_sc;
            }
            int8_t* dst = lut_q8_out + (blk * 16u + q) * 16u;
            for (uint32_t m = 0; m < 16u; ++m) {
                const float sum = ((m & 1u) ? v[0] : -v[0])
                                + ((m & 2u) ? v[1] : -v[1])
                                + ((m & 4u) ? v[2] : -v[2])
                                + ((m & 8u) ? v[3] : -v[3]);
                dst[m] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(sum)), -127, 127));
            }
        }
    }
}

static inline float dot_quantvec_avx2(
    const QuantVecB& qv,
    const float* x,
    const int8_t* opt_tmac_lut = nullptr,
    const float* opt_block_scales = nullptr) noexcept
{
    if (qv.dim == 0 || !x) return 0.0f;
    const float sc = f16_to_float(qv.scale_fp16);

    if (qv.mode == VectorQuantMode::E8Lattice2b) {
        return dot_e8_16b_avx2(qv.payload.data(), qv.dim, sc, x);
    }

    if (qv.rans_compressed != 0u) {
        std::vector<float> dq(qv.dim);
        dequantize_vec_b(qv, dq.data());
        return dot_f32_avx2(dq.data(), x, qv.dim);
    }

    // Fast vpshufb T-MAC 1-bit path when caller provides precomputed 4x16 LUT + scales
    if (qv.bits == 1u && opt_tmac_lut != nullptr && opt_block_scales != nullptr && (qv.dim % 64u) == 0u) {
        const uint8_t* bytes = qv.payload.data();
        const size_t n_blocks = qv.dim / 64u;
        float total = 0.0f;
        for (size_t blk = 0; blk < n_blocks; ++blk) {
            const uint8_t* b8 = bytes + blk * 8u;
            const int8_t* lut = opt_tmac_lut + blk * 256u;
            int32_t bsum = 0;
            for (size_t i = 0; i < 8u; ++i) {
                const uint8_t byte = b8[i];
                bsum += lut[(2u * i) * 16u + (byte & 0x0Fu)];
                bsum += lut[(2u * i + 1u) * 16u + (byte >> 4u)];
            }
            total += static_cast<float>(bsum) * opt_block_scales[blk];
        }
        return total * sc;
    }

    auto load_word = [&](uint32_t widx) noexcept -> uint32_t {
        return read_le<uint32_t>(qv.payload.data() + static_cast<size_t>(widx) * 4u);
    };
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float tail_sum = 0.0f;

    if (qv.bits == 1u) {
        const uint32_t n_words = qv.dim / 32u;
        const __m256 vone = _mm256_set1_ps(1.0f);
        for (uint32_t w = 0; w < n_words; ++w) {
            const uint32_t mask = load_word(w);
            const float* xp = x + size_t(w) * 32u;
            acc0 = _mm256_fmadd_ps(_mm256_xor_ps(vone, bitmask8_to_sign_xor(static_cast<uint8_t>(mask & 0xFFu))),         _mm256_loadu_ps(xp +  0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_xor_ps(vone, bitmask8_to_sign_xor(static_cast<uint8_t>((mask >> 8) & 0xFFu))),  _mm256_loadu_ps(xp +  8), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_xor_ps(vone, bitmask8_to_sign_xor(static_cast<uint8_t>((mask >> 16) & 0xFFu))), _mm256_loadu_ps(xp + 16), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_xor_ps(vone, bitmask8_to_sign_xor(static_cast<uint8_t>((mask >> 24) & 0xFFu))), _mm256_loadu_ps(xp + 24), acc3);
        }
        for (uint32_t i = n_words * 32u; i < qv.dim; ++i) {
            const uint32_t b = (load_word(i >> 5) >> (i & 31u)) & 1u;
            tail_sum += (b ? 1.0f : -1.0f) * x[i];
        }
    } else if (qv.bits == 2u) {
        const uint32_t n_words = qv.dim / 16u;
        const __m128 cb = _mm_loadu_ps(kLloydMax2.data());
        const __m256 vcb = _mm256_set_m128(cb, cb);
        const __m256i sh_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i sh_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
        const __m256i m3 = _mm256_set1_epi32(3);
        for (uint32_t w = 0; w < n_words; ++w) {
            const __m256i vw = _mm256_set1_epi32(static_cast<int>(load_word(w)));
            const __m256i q0 = _mm256_and_si256(_mm256_srlv_epi32(vw, sh_lo), m3);
            const __m256i q1 = _mm256_and_si256(_mm256_srlv_epi32(vw, sh_hi), m3);
            const float* xp = x + size_t(w) * 16u;
            acc0 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb, q0), _mm256_loadu_ps(xp),     acc0);
            acc1 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb, q1), _mm256_loadu_ps(xp + 8), acc1);
        }
        for (uint32_t i = n_words * 16u; i < qv.dim; ++i) {
            tail_sum += kLloydMax2[(load_word(i >> 4) >> ((i & 15u) * 2u)) & 3u] * x[i];
        }
    } else if (qv.bits == 4u) {
        // Register-only 4-bit unpack (ZERO stack spills)
        const __m256  vcb4_lo = _mm256_loadu_ps(kLloydMax4.data());
        const __m256  vcb4_hi = _mm256_loadu_ps(kLloydMax4.data() + 8);
        const __m256i sh_4    = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        const __m256i m15     = _mm256_set1_epi32(15);
        auto dec4 = [&](uint32_t pk) noexcept -> __m256 {
            const __m256i qi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk)), sh_4), m15);
            const __m256 vlo = _mm256_permutevar8x32_ps(vcb4_lo, qi);
            const __m256 vhi = _mm256_permutevar8x32_ps(vcb4_hi, qi);
            const __m256 b3  = _mm256_castsi256_ps(_mm256_slli_epi32(qi, 28));
            return _mm256_blendv_ps(vlo, vhi, b3);
        };
        const uint32_t n_words = qv.dim / 8u;
        uint32_t w = 0u;
        for (; w + 4u <= n_words; w += 4u) {
            const float* xp = x + size_t(w) * 8u;
            acc0 = _mm256_fmadd_ps(dec4(load_word(w + 0u)), _mm256_loadu_ps(xp +  0u), acc0);
            acc1 = _mm256_fmadd_ps(dec4(load_word(w + 1u)), _mm256_loadu_ps(xp +  8u), acc1);
            acc2 = _mm256_fmadd_ps(dec4(load_word(w + 2u)), _mm256_loadu_ps(xp + 16u), acc2);
            acc3 = _mm256_fmadd_ps(dec4(load_word(w + 3u)), _mm256_loadu_ps(xp + 24u), acc3);
        }
        for (; w < n_words; ++w) {
            acc0 = _mm256_fmadd_ps(dec4(load_word(w)), _mm256_loadu_ps(x + size_t(w) * 8u), acc0);
        }
        for (uint32_t i = n_words * 8u; i < qv.dim; ++i) {
            tail_sum += kLloydMax4[(load_word(i >> 3) >> ((i & 7u) * 4u)) & 15u] * x[i];
        }
    } else {
        // Vectorized 3-bit (10 codes per uint32_t word -> 8 via vpermps + 2 scalar tail)
        const __m256  vcb3 = _mm256_loadu_ps(kLloydMax3.data());
        const __m256i sh_3 = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
        const __m256i m7   = _mm256_set1_epi32(7);
        const uint32_t n_grp = qv.dim / 10u;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t pk = load_word(g);
            const __m256i qi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk)), sh_3), m7);
            const float* xp = x + size_t(g) * 10u;
            acc0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(vcb3, qi), _mm256_loadu_ps(xp), acc0);
            tail_sum += kLloydMax3[(pk >> 24) & 7u] * xp[8];
            tail_sum += kLloydMax3[(pk >> 27) & 7u] * xp[9];
        }
        for (uint32_t i = n_grp * 10u; i < qv.dim; ++i) {
            tail_sum += kLloydMax3[(load_word(i / 10u) >> ((i % 10u) * 3u)) & 7u] * x[i];
        }
    }

    return sc * (hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3))) + tail_sum);
#else
    float sum = 0.0f;
    if (qv.bits == 1u) {
        for (uint32_t i = 0; i < qv.dim; ++i) {
            const uint32_t b = (load_word(i >> 5) >> (i & 31u)) & 1u;
            sum += (b ? 1.0f : -1.0f) * x[i];
        }
    } else if (qv.bits == 2u) {
        for (uint32_t i = 0; i < qv.dim; ++i) {
            sum += kLloydMax2[(load_word(i >> 4) >> ((i & 15u) * 2u)) & 3u] * x[i];
        }
    } else if (qv.bits == 4u) {
        for (uint32_t i = 0; i < qv.dim; ++i) {
            sum += kLloydMax4[(load_word(i >> 3) >> ((i & 7u) * 4u)) & 15u] * x[i];
        }
    } else {
        for (uint32_t i = 0; i < qv.dim; ++i) {
            sum += kLloydMax3[(load_word(i / 10u) >> ((i % 10u) * 3u)) & 7u] * x[i];
        }
    }
    return sc * sum;
#endif
}

} // namespace spectral::simd

// Expose canonical SIMD primitives into spectral::kernels without duplicating hsum256 definition
namespace spectral::kernels {
using spectral::simd::SPECTRAL_SPLITMIX_GAMMA;
using spectral::simd::splitmix64_next;
#if defined(__AVX2__) && defined(__FMA__)
using spectral::simd::unpack_f16x8_avx2;
using spectral::simd::bitmask8_to_sign_xor;
#endif
using spectral::simd::float_to_f16;
using spectral::simd::f16_to_float;
using spectral::simd::dot_f32_avx2;
using spectral::simd::KulischI128;
using spectral::simd::GSR_PERM_256;
using spectral::simd::fwht_pow2_avx2;
using spectral::simd::gsr_block_rht256_inplace;
using spectral::simd::Smooth5Factorization;
using spectral::simd::factorize_smooth5;
using spectral::simd::smooth5_rht_inplace;
using spectral::simd::RationalGivens;
using spectral::simd::PLIMPTON322_GIVENS_LUT;
using spectral::simd::E8Block8;
#if defined(__AVX2__) && defined(__FMA__)
using spectral::simd::quantize_e8_8f_avx2;
using spectral::simd::dequantize_e8_8f_avx2;
using spectral::simd::pack_e8_16b;
using spectral::simd::unpack_e8_16b_avx2;
#endif
using spectral::simd::dot_e8_16b_avx2;
using spectral::simd::axpy_e8_16b_avx2;
using spectral::simd::VectorQuantMode;
using spectral::simd::QuantVecB;
using spectral::simd::quantize_vec_b;
using spectral::simd::dequantize_vec_b;
using spectral::simd::build_tmac_lut_4x16;
using spectral::simd::dot_quantvec_avx2;
using spectral::simd::Rans16Header48;
using spectral::simd::rans16_is_raw_bypass;
using spectral::simd::rans16_encode_48b;
using spectral::simd::rans16_decode_48b;
using spectral::simd::solve_h_qubo_bipolar1b_avx2;
} // namespace spectral::kernels
