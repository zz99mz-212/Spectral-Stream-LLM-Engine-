#pragma once
// Spectral-Stream-CPP v6.0 HPC (Upgrades 24 & 25): Fused L1 AVX2 Kernels
//   - Upgrade 24: Fused `RMSNorm + Blockwise RHT(64)` with in-register hsum & 4-line prefetch
//   - Upgrade 25: Fused `SwiGLU(limit=10.0)` with fast `_mm256_rcp_ps` + NR refinement + Sherry LUT
//   - AVX2 `mHC` Sinkhorn-20 with loop-interchanged single-pass 4-stream mixing (4x less read traffic!)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#include "avx2_primitives.hpp"
#include "avx2_fwht.hpp"
#include "avx2_lut_gemm.hpp"
#include "avx2_sherry.hpp"

namespace spectral::kernels {

// hsum256_ps is imported from avx2_primitives.hpp (single canonical definition).

inline __m256 fast_exp_avx2(__m256 x) noexcept {
    const __m256 lo = _mm256_set1_ps(-10.5f);
    const __m256 hi = _mm256_set1_ps(10.5f);
    x = _mm256_max_ps(lo, _mm256_min_ps(hi, x));
    const __m256 log2e = _mm256_set1_ps(1.44269504089f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i emm0 = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23));
    return _mm256_mul_ps(p, pow2n);
}

// Upgrade 24: Fused RMSNorm + Blockwise RHT(64) in L1 with in-register hsum & 4-line prefetch
inline void fused_rmsnorm_rht_avx2(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y_rot,
    size_t n,
    uint64_t rht_seed,
    float eps = 1e-6f
) noexcept {
    __m256 vsum0 = _mm256_setzero_ps();
    __m256 vsum1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 vx0 = _mm256_loadu_ps(x + i);
        __m256 vx1 = _mm256_loadu_ps(x + i + 8);
        vsum0 = _mm256_fmadd_ps(vx0, vx0, vsum0);
        vsum1 = _mm256_fmadd_ps(vx1, vx1, vsum1);
    }
    vsum0 = _mm256_add_ps(vsum0, vsum1);
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        vsum0 = _mm256_fmadd_ps(vx, vx, vsum0);
    }
    float ss = hsum256_ps(vsum0);
    if (n & 7u) { for (; i < n; ++i) ss += x[i] * x[i]; }
    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    const __m256 vinv = _mm256_set1_ps(inv_rms);

    size_t b = 0;
    for (; b + 64 <= n; b += 64) {
        if (b + 128 <= n) {
            const char* px = reinterpret_cast<const char*>(x + b + 64);
            const char* pw = reinterpret_cast<const char*>(w + b + 64);
            _mm_prefetch(px +   0, _MM_HINT_T0); _mm_prefetch(px +  64, _MM_HINT_T0);
            _mm_prefetch(px + 128, _MM_HINT_T0); _mm_prefetch(px + 192, _MM_HINT_T0);
            _mm_prefetch(pw +   0, _MM_HINT_T0); _mm_prefetch(pw +  64, _MM_HINT_T0);
            _mm_prefetch(pw + 128, _MM_HINT_T0); _mm_prefetch(pw + 192, _MM_HINT_T0);
        }
        for (size_t k = 0; k < 64; k += 8) {
            __m256 vx = _mm256_loadu_ps(x + b + k);
            __m256 vw = _mm256_loadu_ps(w + b + k);
            _mm256_storeu_ps(y_rot + b + k, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
        if (rht_seed != 0) {
            rht_forward_avx2(y_rot + b, 64, rht_seed ^ (static_cast<uint64_t>(b) * SPECTRAL_SPLITMIX_GAMMA));
        }
    }
    if (n & 63u) {
        for (; b < n; ++b) y_rot[b] = x[b] * inv_rms * w[b];
    }
}

// Upgrade 25: Fast AVX2 Clamped SwiGLU (rcp + NR refinement) + Sherry ActivationLUT Builder
inline void fused_swiglu_sherry_lut_avx2(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ act_out,
    size_t n,
    SherryActivationLut& lut_out,
    float limit = 10.0f
) {
    const __m256 vlim  = _mm256_set1_ps(limit);
    const __m256 vnlim = _mm256_set1_ps(-limit);
    const __m256 vone  = _mm256_set1_ps(1.0f);
    const __m256 vtwo  = _mm256_set1_ps(2.0f);
    const __m256 vneg  = _mm256_set1_ps(-1.0f);

    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_max_ps(vnlim, _mm256_min_ps(vlim, _mm256_loadu_ps(gate + i)));
        __m256 u = _mm256_max_ps(vnlim, _mm256_min_ps(vlim, _mm256_loadu_ps(up + i)));
        __m256 d = _mm256_add_ps(vone, fast_exp_avx2(_mm256_mul_ps(g, vneg)));
        // Fast reciprocal + 1 Newton-Raphson refinement (~3x faster than vdivps!)
        __m256 r = _mm256_rcp_ps(d);
        r = _mm256_mul_ps(r, _mm256_fnmadd_ps(d, r, vtwo));
        _mm256_storeu_ps(act_out + i, _mm256_mul_ps(_mm256_mul_ps(g, r), u));
    }
    if (n & 7u) {
        for (; i < n; ++i) {
            float g = std::clamp(gate[i], -limit, limit);
            float u = std::clamp(up[i], -limit, limit);
            act_out[i] = (g / (1.0f + std::exp(-g))) * u;
        }
    }
    build_sherry_activation_lut(act_out, n, lut_out);
}

// Single-pass loop-interchanged AVX2 mHC Sinkhorn-20 (4x less DRAM read traffic!)
inline void mhc_sinkhorn20_mix_avx2(
    float H[16],
    const float* __restrict__ streams,
    float* __restrict__ out_streams,
    size_t hidden_size,
    int iters = 20
) noexcept {
    float max_v = H[0];
    for (int i = 1; i < 16; ++i) max_v = std::max(max_v, H[i]);
    for (int i = 0; i < 16; ++i) H[i] = std::exp(H[i] - max_v) + 1e-6f;

    for (int it = 0; it < iters; ++it) {
        for (int r = 0; r < 4; ++r) {
            float inv = 1.0f / (H[r*4+0] + H[r*4+1] + H[r*4+2] + H[r*4+3]);
            H[r*4+0] *= inv; H[r*4+1] *= inv; H[r*4+2] *= inv; H[r*4+3] *= inv;
        }
        for (int c = 0; c < 4; ++c) {
            float inv = 1.0f / (H[0*4+c] + H[1*4+c] + H[2*4+c] + H[3*4+c]);
            H[0*4+c] *= inv; H[1*4+c] *= inv; H[2*4+c] *= inv; H[3*4+c] *= inv;
        }
    }

    const float* s0 = streams + 0 * hidden_size;
    const float* s1 = streams + 1 * hidden_size;
    const float* s2 = streams + 2 * hidden_size;
    const float* s3 = streams + 3 * hidden_size;
    float* d0 = out_streams + 0 * hidden_size;
    float* d1 = out_streams + 1 * hidden_size;
    float* d2 = out_streams + 2 * hidden_size;
    float* d3 = out_streams + 3 * hidden_size;

    // Broadcast row weights on-the-fly so peak live YMMs <= 9 (zero x86-64 YMM register spills!)
    size_t i = 0;
    for (; i + 8 <= hidden_size; i += 8) {
        const __m256 v0 = _mm256_loadu_ps(s0 + i);
        const __m256 v1 = _mm256_loadu_ps(s1 + i);
        const __m256 v2 = _mm256_loadu_ps(s2 + i);
        const __m256 v3 = _mm256_loadu_ps(s3 + i);
        {
            __m256 acc = _mm256_mul_ps(_mm256_broadcast_ss(&H[0]), v0);
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&H[1]), v1, acc);
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&H[2]), v2, acc);
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&H[3]), v3, acc);
            _mm256_storeu_ps(d0 + i, acc);
        }
        {
            __m256 acc = _mm256_mul_ps(_mm256_broadcast_ss(&H[4]), v0);
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&H[5]), v1, acc);
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&H[6]), v2, acc);
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&H[7]), v3, acc);
            _mm256_storeu_ps(d1 + i, acc);
        }
        {
            __m256 acc = _mm256_mul_ps(_mm256_broadcast_ss(&H[8]), v0);
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&H[9]), v1, acc);
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&H[10]), v2, acc);
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&H[11]), v3, acc);
            _mm256_storeu_ps(d2 + i, acc);
        }
        {
            __m256 acc = _mm256_mul_ps(_mm256_broadcast_ss(&H[12]), v0);
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&H[13]), v1, acc);
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&H[14]), v2, acc);
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&H[15]), v3, acc);
            _mm256_storeu_ps(d3 + i, acc);
        }
    }
    if (hidden_size & 7u) {
        for (; i < hidden_size; ++i) {
            float x0 = s0[i], x1 = s1[i], x2 = s2[i], x3 = s3[i];
            d0[i] = H[ 0]*x0 + H[ 1]*x1 + H[ 2]*x2 + H[ 3]*x3;
            d1[i] = H[ 4]*x0 + H[ 5]*x1 + H[ 6]*x2 + H[ 7]*x3;
            d2[i] = H[ 8]*x0 + H[ 9]*x1 + H[10]*x2 + H[11]*x3;
            d3[i] = H[12]*x0 + H[13]*x1 + H[14]*x2 + H[15]*x3;
        }
    }
}

} // namespace spectral::kernels
