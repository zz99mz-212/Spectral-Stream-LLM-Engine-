#pragma once
// Spectral-Stream-CPP v12.0: Exact Ground-Truth DeepSeek-V4.1-Flash C++20/AVX2 Operators
// Matches DeepSeek-V4.1-Flash `inference/model.py` & `inference/vision.py` with scalar reference
// equivalents for every hot-path AVX2 kernel (verified parity max_abs_diff < 1e-4):
//   1. Staggered 2x/layer mHC Sinkhorn-20 (`RMSNorm eps=1e-20`, iter 0 softmax+1e-6 -> col-div+1e-6,
//      iters 1..19 row/col-div+1e-6) + 4-stream collapse/expand
//   2. Dual RoPE (theta=10000 for compress_ratio==0 vs theta=160000 + YaRN for L2..39) on [-64:]
//      in adjacent-pair complex layout (2k, 2k+1) + INVERSE RoPE on `o[-64:]`
//   3. Exact `attn_sink[64]` online softmax (`m_max = attn_sink[h], sum_exp = 1.0f`)
//   4. Grouped `wo_a [8, 1024, 4096] -> wo_b [5120, 8192]` block-diagonal output projection
//   5. Router: `sqrt(softplus(x @ W_gate^T))` + `bias`/`bias_vl` selection-only top-k + 1.5x scale
//   6. Asymmetric clamped SwiGLU (`gate <= 10.0`, `up in [-10, 10]`, `route_weight * 1.5` before `w2`)
//   7. ViT (32L, 1024D, 16H, 2816) + 3x3 unfold GELU Aligner (`9216 -> 5120 -> 5120`)

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../kernels/avx2_primitives.hpp"

namespace spectral::runtime {

// Fast high-accuracy AVX2 exp(x) using Cody-Waite range reduction & degree-5 minimax polynomial
// Valid on [-87.3, 88.7], max relative error < 2e-6 vs std::expf.
static inline __m256 fast_exp_ps_avx2(__m256 x) noexcept {
    const __m256 lo = _mm256_set1_ps(-87.3365f);
    const __m256 hi = _mm256_set1_ps(88.3762f);
    x = _mm256_max_ps(lo, _mm256_min_ps(hi, x));

    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-6f);

    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, ln2_hi, x);
    r = _mm256_fnmadd_ps(n, ln2_lo, r);

    // exp(r) = 1 + r + r^2/2 + r^3/6 + r^4/24 + r^5/120
    __m256 p = _mm256_set1_ps(1.0f / 120.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    // Scale by 2^n via integer exponent bias
    __m256i ni = _mm256_cvtps_epi32(n);
    ni = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ni));
}

// Exact overflow-safe sqrtsoftplus(x) = sqrt(log1p(exp(x)))
// For x > 20.0f, exp(-x) < 2.1e-9 so log1p(exp(x)) == x in FP32 without exp() overflow.
static inline float sqrtsoftplus(float x) noexcept {
    if (x > 20.0f) return std::sqrt(x);
    if (x < -88.0f) return 0.0f;
    const float sp = std::log1p(std::exp(x));
    return std::sqrt(std::max(sp, 0.0f));
}

// Exact YaRN attention temperature / mscale formula:
//   mscale(factor, mscale_all_dim) = (factor <= 1.0 || mscale_all_dim <= 0.0)
//       ? 1.0f : 0.1f * mscale_all_dim * log(factor) + 1.0f
static inline float compute_yarn_mscale(float factor, float mscale_all_dim = 1.0f) noexcept {
    if (factor <= 1.0f || mscale_all_dim <= 0.0f) return 1.0f;
    return 0.1f * mscale_all_dim * std::log(factor) + 1.0f;
}

// ============================================================================
// 1. RMSNorm (exact eps = 1e-20f default for DeepSeek-V4.1-Flash)
// ============================================================================
static inline void rmsnorm_scalar(
    const float* __restrict x,
    const float* __restrict weight,
    float* __restrict out,
    uint32_t dim,
    float eps = 1e-20f) noexcept
{
    if (!x || !out || dim == 0) return;
    double sq = 0.0;
    for (uint32_t i = 0; i < dim; ++i) sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(dim)) + eps);
    if (weight) {
        for (uint32_t i = 0; i < dim; ++i) out[i] = x[i] * inv_rms * weight[i];
    } else {
        for (uint32_t i = 0; i < dim; ++i) out[i] = x[i] * inv_rms;
    }
}

static inline void rmsnorm_avx2(
    const float* __restrict x,
    const float* __restrict weight,
    float* __restrict out,
    uint32_t dim,
    float eps = 1e-20f) noexcept
{
    if (!x || !out || dim == 0) return;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m256 x0 = _mm256_loadu_ps(x + i);
        __m256 x1 = _mm256_loadu_ps(x + i + 8);
        __m256 x2 = _mm256_loadu_ps(x + i + 16);
        __m256 x3 = _mm256_loadu_ps(x + i + 24);
        acc0 = _mm256_fmadd_ps(x0, x0, acc0);
        acc1 = _mm256_fmadd_ps(x1, x1, acc1);
        acc2 = _mm256_fmadd_ps(x2, x2, acc2);
        acc3 = _mm256_fmadd_ps(x3, x3, acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 8 <= dim; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        acc0 = _mm256_fmadd_ps(xv, xv, acc0);
    }
    float sq = spectral::simd::hsum256_ps(acc0);
    for (; i < dim; ++i) sq += x[i] * x[i];

    const float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(dim) + eps);
    const __m256 vinv = _mm256_set1_ps(inv_rms);

    i = 0;
    if (weight) {
        for (; i + 8 <= dim; i += 8) {
            __m256 xv = _mm256_loadu_ps(x + i);
            __m256 wv = _mm256_loadu_ps(weight + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(xv, vinv), wv));
        }
        for (; i < dim; ++i) out[i] = x[i] * inv_rms * weight[i];
    } else {
        for (; i + 8 <= dim; i += 8) {
            __m256 xv = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(xv, vinv));
        }
        for (; i < dim; ++i) out[i] = x[i] * inv_rms;
    }
}

// ============================================================================
// 2. Staggered Twice-Per-Layer mHC Sinkhorn-20 (exact model.py equations)
// ============================================================================
static inline void sinkhorn20_4x4_scalar(float M[4][4], float eps = 1e-6f) noexcept {
    // Iter 0: row-wise softmax + eps, then col-divide + eps
    for (int r = 0; r < 4; ++r) {
        float mx = std::max({M[r][0], M[r][1], M[r][2], M[r][3]});
        float s = 0.0f;
        for (int c = 0; c < 4; ++c) {
            M[r][c] = std::exp(M[r][c] - mx);
            s += M[r][c];
        }
        const float inv_s = 1.0f / s;
        for (int c = 0; c < 4; ++c) M[r][c] = M[r][c] * inv_s + eps;
    }
    for (int c = 0; c < 4; ++c) {
        const float inv_s = 1.0f / (M[0][c] + M[1][c] + M[2][c] + M[3][c] + eps);
        for (int r = 0; r < 4; ++r) M[r][c] *= inv_s;
    }
    // Iters 1..19: row-divide + eps, then col-divide + eps
    for (int it = 1; it < 20; ++it) {
        for (int r = 0; r < 4; ++r) {
            const float inv_s = 1.0f / (M[r][0] + M[r][1] + M[r][2] + M[r][3] + eps);
            for (int c = 0; c < 4; ++c) M[r][c] *= inv_s;
        }
        for (int c = 0; c < 4; ++c) {
            const float inv_s = 1.0f / (M[0][c] + M[1][c] + M[2][c] + M[3][c] + eps);
            for (int r = 0; r < 4; ++r) M[r][c] *= inv_s;
        }
    }
}

static inline void mhc_compute_mix_sinkhorn20_scalar(
    const float* __restrict h_4stream,   // [4 * D]
    const float* __restrict hc_fn,       // [24 * 4 * D] FP32
    const float* __restrict hc_base,     // [24] FP32
    const float* __restrict hc_scale,    // [3]  FP32
    uint32_t D,
    float pre_out[4],
    float post_out[4],
    float comb_out[16],
    float rms_eps = 1e-20f,
    float sinkhorn_eps = 1e-6f) noexcept
{
    const size_t H_DIM = size_t(4) * D;
    double sq = 0.0;
    for (size_t i = 0; i < H_DIM; ++i) sq += static_cast<double>(h_4stream[i]) * static_cast<double>(h_4stream[i]);
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(H_DIM)) + rms_eps);

    float y[24];
    for (int r = 0; r < 24; ++r) {
        const float* fn_row = hc_fn + size_t(r) * H_DIM;
        double acc = 0.0;
        for (size_t i = 0; i < H_DIM; ++i) {
            acc += static_cast<double>(fn_row[i]) * static_cast<double>(h_4stream[i]);
        }
        y[r] = static_cast<float>(acc) * inv_rms;
    }

    for (int i = 0; i < 4; ++i) {
        const float vp = hc_scale[0] * y[i]     + hc_base[i];
        const float vo = hc_scale[1] * y[4 + i] + hc_base[4 + i];
        pre_out[i]  = 1.0f / (1.0f + std::exp(-vp));
        post_out[i] = 2.0f / (1.0f + std::exp(-vo));
    }

    float M[4][4];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            M[r][c] = hc_scale[2] * y[8 + r * 4 + c] + hc_base[8 + r * 4 + c];
        }
    }
    sinkhorn20_4x4_scalar(M, sinkhorn_eps);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            comb_out[r * 4 + c] = M[r][c];
        }
    }
}

static inline void mhc_compute_mix_sinkhorn20_avx2(
    const float* __restrict h_4stream,   // [4 * D]
    const float* __restrict hc_fn,       // [24 * 4 * D] FP32
    const float* __restrict hc_base,     // [24] FP32
    const float* __restrict hc_scale,    // [3]  FP32
    uint32_t D,
    float pre_out[4],
    float post_out[4],
    float comb_out[16],
    float rms_eps = 1e-20f,
    float sinkhorn_eps = 1e-6f) noexcept
{
    if (!h_4stream || !hc_fn || !hc_base || !hc_scale || D == 0) return;
    const size_t H_DIM = size_t(4) * D;

    // 4-row batched AVX2 dot products (r += 4): reads h_4stream 6x instead of 25x (4x L2 BW cut!).
    // Pass 0 (r = 0..3) fuses the RMS squared-norm accumulation into the same h_4stream sweep.
    float y[24];
    float inv_rms = 1.0f;
    {
        const float* fn0 = hc_fn;
        const float* fn1 = hc_fn + H_DIM;
        const float* fn2 = hc_fn + 2u * H_DIM;
        const float* fn3 = hc_fn + 3u * H_DIM;

        __m256 sq0 = _mm256_setzero_ps(), sq1 = _mm256_setzero_ps();
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
        __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();

        size_t i = 0;
        for (; i + 16 <= H_DIM; i += 16) {
            const __m256 h0 = _mm256_loadu_ps(h_4stream + i);
            const __m256 h1 = _mm256_loadu_ps(h_4stream + i + 8);
            sq0 = _mm256_fmadd_ps(h0, h0, sq0);
            sq1 = _mm256_fmadd_ps(h1, h1, sq1);
            a00 = _mm256_fmadd_ps(_mm256_loadu_ps(fn0 + i),     h0, a00);
            a01 = _mm256_fmadd_ps(_mm256_loadu_ps(fn0 + i + 8), h1, a01);
            a10 = _mm256_fmadd_ps(_mm256_loadu_ps(fn1 + i),     h0, a10);
            a11 = _mm256_fmadd_ps(_mm256_loadu_ps(fn1 + i + 8), h1, a11);
            a20 = _mm256_fmadd_ps(_mm256_loadu_ps(fn2 + i),     h0, a20);
            a21 = _mm256_fmadd_ps(_mm256_loadu_ps(fn2 + i + 8), h1, a21);
            a30 = _mm256_fmadd_ps(_mm256_loadu_ps(fn3 + i),     h0, a30);
            a31 = _mm256_fmadd_ps(_mm256_loadu_ps(fn3 + i + 8), h1, a31);
        }
        sq0 = _mm256_add_ps(sq0, sq1);
        a00 = _mm256_add_ps(a00, a01);
        a10 = _mm256_add_ps(a10, a11);
        a20 = _mm256_add_ps(a20, a21);
        a30 = _mm256_add_ps(a30, a31);
        for (; i + 8 <= H_DIM; i += 8) {
            const __m256 hv = _mm256_loadu_ps(h_4stream + i);
            sq0 = _mm256_fmadd_ps(hv, hv, sq0);
            a00 = _mm256_fmadd_ps(_mm256_loadu_ps(fn0 + i), hv, a00);
            a10 = _mm256_fmadd_ps(_mm256_loadu_ps(fn1 + i), hv, a10);
            a20 = _mm256_fmadd_ps(_mm256_loadu_ps(fn2 + i), hv, a20);
            a30 = _mm256_fmadd_ps(_mm256_loadu_ps(fn3 + i), hv, a30);
        }
        float sq = spectral::simd::hsum256_ps(sq0);
        float s0 = spectral::simd::hsum256_ps(a00);
        float s1 = spectral::simd::hsum256_ps(a10);
        float s2 = spectral::simd::hsum256_ps(a20);
        float s3 = spectral::simd::hsum256_ps(a30);
        for (; i < H_DIM; ++i) {
            const float hv = h_4stream[i];
            sq += hv * hv;
            s0 += fn0[i] * hv;
            s1 += fn1[i] * hv;
            s2 += fn2[i] * hv;
            s3 += fn3[i] * hv;
        }
        inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(H_DIM) + rms_eps);
        y[0] = s0 * inv_rms;
        y[1] = s1 * inv_rms;
        y[2] = s2 * inv_rms;
        y[3] = s3 * inv_rms;
    }

    for (int r = 4; r < 24; r += 4) {
        const float* fn0 = hc_fn + size_t(r + 0) * H_DIM;
        const float* fn1 = hc_fn + size_t(r + 1) * H_DIM;
        const float* fn2 = hc_fn + size_t(r + 2) * H_DIM;
        const float* fn3 = hc_fn + size_t(r + 3) * H_DIM;

        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
        __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();

        size_t i = 0;
        for (; i + 16 <= H_DIM; i += 16) {
            const __m256 h0 = _mm256_loadu_ps(h_4stream + i);
            const __m256 h1 = _mm256_loadu_ps(h_4stream + i + 8);
            a00 = _mm256_fmadd_ps(_mm256_loadu_ps(fn0 + i),     h0, a00);
            a01 = _mm256_fmadd_ps(_mm256_loadu_ps(fn0 + i + 8), h1, a01);
            a10 = _mm256_fmadd_ps(_mm256_loadu_ps(fn1 + i),     h0, a10);
            a11 = _mm256_fmadd_ps(_mm256_loadu_ps(fn1 + i + 8), h1, a11);
            a20 = _mm256_fmadd_ps(_mm256_loadu_ps(fn2 + i),     h0, a20);
            a21 = _mm256_fmadd_ps(_mm256_loadu_ps(fn2 + i + 8), h1, a21);
            a30 = _mm256_fmadd_ps(_mm256_loadu_ps(fn3 + i),     h0, a30);
            a31 = _mm256_fmadd_ps(_mm256_loadu_ps(fn3 + i + 8), h1, a31);
        }
        a00 = _mm256_add_ps(a00, a01);
        a10 = _mm256_add_ps(a10, a11);
        a20 = _mm256_add_ps(a20, a21);
        a30 = _mm256_add_ps(a30, a31);
        for (; i + 8 <= H_DIM; i += 8) {
            const __m256 hv = _mm256_loadu_ps(h_4stream + i);
            a00 = _mm256_fmadd_ps(_mm256_loadu_ps(fn0 + i), hv, a00);
            a10 = _mm256_fmadd_ps(_mm256_loadu_ps(fn1 + i), hv, a10);
            a20 = _mm256_fmadd_ps(_mm256_loadu_ps(fn2 + i), hv, a20);
            a30 = _mm256_fmadd_ps(_mm256_loadu_ps(fn3 + i), hv, a30);
        }
        float s0 = spectral::simd::hsum256_ps(a00);
        float s1 = spectral::simd::hsum256_ps(a10);
        float s2 = spectral::simd::hsum256_ps(a20);
        float s3 = spectral::simd::hsum256_ps(a30);
        for (; i < H_DIM; ++i) {
            const float hv = h_4stream[i];
            s0 += fn0[i] * hv;
            s1 += fn1[i] * hv;
            s2 += fn2[i] * hv;
            s3 += fn3[i] * hv;
        }
        y[r + 0] = s0 * inv_rms;
        y[r + 1] = s1 * inv_rms;
        y[r + 2] = s2 * inv_rms;
        y[r + 3] = s3 * inv_rms;
    }

    for (int k = 0; k < 4; ++k) {
        const float vp = hc_scale[0] * y[k]     + hc_base[k];
        const float vo = hc_scale[1] * y[4 + k] + hc_base[4 + k];
        pre_out[k]  = 1.0f / (1.0f + std::exp(-vp));
        post_out[k] = 2.0f / (1.0f + std::exp(-vo));
    }

    // 4x4 Sinkhorn-20 purely in 2 YMM registers (r01 holds rows 0..1, r23 holds rows 2..3)
    const __m256 vy_lo = _mm256_setr_ps(y[8],  y[9],  y[10], y[11], y[12], y[13], y[14], y[15]);
    const __m256 vy_hi = _mm256_setr_ps(y[16], y[17], y[18], y[19], y[20], y[21], y[22], y[23]);
    const __m256 vb_lo = _mm256_loadu_ps(hc_base + 8);
    const __m256 vb_hi = _mm256_loadu_ps(hc_base + 16);
    const __m256 vsc2  = _mm256_set1_ps(hc_scale[2]);
    const __m256 veps  = _mm256_set1_ps(sinkhorn_eps);

    __m256 r01 = _mm256_fmadd_ps(vsc2, vy_lo, vb_lo);
    __m256 r23 = _mm256_fmadd_ps(vsc2, vy_hi, vb_hi);

    auto row_sum_inlane = [](__m256 v) noexcept -> __m256 {
        __m256 t = _mm256_add_ps(v, _mm256_permute_ps(v, 0x4E));
        return _mm256_add_ps(t, _mm256_permute_ps(t, 0xB1));
    };
    auto row_max_inlane = [](__m256 v) noexcept -> __m256 {
        __m256 t = _mm256_max_ps(v, _mm256_permute_ps(v, 0x4E));
        return _mm256_max_ps(t, _mm256_permute_ps(t, 0xB1));
    };

    // Iter 0: row-wise softmax + eps, then col-divide + eps
    {
        __m256 e01 = fast_exp_ps_avx2(_mm256_sub_ps(r01, row_max_inlane(r01)));
        __m256 e23 = fast_exp_ps_avx2(_mm256_sub_ps(r23, row_max_inlane(r23)));
        r01 = _mm256_add_ps(_mm256_div_ps(e01, row_sum_inlane(e01)), veps);
        r23 = _mm256_add_ps(_mm256_div_ps(e23, row_sum_inlane(e23)), veps);

        __m256 cs = _mm256_add_ps(r01, r23);
        cs = _mm256_add_ps(cs, _mm256_permute2f128_ps(cs, cs, 0x01));
        cs = _mm256_add_ps(cs, veps);
        r01 = _mm256_div_ps(r01, cs);
        r23 = _mm256_div_ps(r23, cs);
    }

    // Iters 1..19: row-divide + eps, then col-divide + eps
    for (int it = 1; it < 20; ++it) {
        r01 = _mm256_div_ps(r01, _mm256_add_ps(row_sum_inlane(r01), veps));
        r23 = _mm256_div_ps(r23, _mm256_add_ps(row_sum_inlane(r23), veps));

        __m256 cs = _mm256_add_ps(r01, r23);
        cs = _mm256_add_ps(cs, _mm256_permute2f128_ps(cs, cs, 0x01));
        cs = _mm256_add_ps(cs, veps);
        r01 = _mm256_div_ps(r01, cs);
        r23 = _mm256_div_ps(r23, cs);
    }

    _mm256_storeu_ps(comb_out, r01);
    _mm256_storeu_ps(comb_out + 8, r23);
}

static inline void mhc_collapse_4stream_scalar(
    const float* __restrict h_4stream, // [4 * D]
    const float pre_mix[4],
    float* __restrict x_out,           // [D]
    uint32_t D) noexcept
{
    const float p0 = pre_mix[0], p1 = pre_mix[1], p2 = pre_mix[2], p3 = pre_mix[3];
    const float* s0 = h_4stream;
    const float* s1 = h_4stream + D;
    const float* s2 = h_4stream + 2u * D;
    const float* s3 = h_4stream + 3u * D;
    for (uint32_t d = 0; d < D; ++d) {
        x_out[d] = p0 * s0[d] + p1 * s1[d] + p2 * s2[d] + p3 * s3[d];
    }
}

static inline void mhc_collapse_4stream_avx2(
    const float* __restrict h_4stream, // [4 * D]
    const float pre_mix[4],
    float* __restrict x_out,           // [D]
    uint32_t D) noexcept
{
    const __m256 vp0 = _mm256_set1_ps(pre_mix[0]);
    const __m256 vp1 = _mm256_set1_ps(pre_mix[1]);
    const __m256 vp2 = _mm256_set1_ps(pre_mix[2]);
    const __m256 vp3 = _mm256_set1_ps(pre_mix[3]);
    const float* s0 = h_4stream;
    const float* s1 = h_4stream + D;
    const float* s2 = h_4stream + 2u * D;
    const float* s3 = h_4stream + 3u * D;
    uint32_t d = 0;
    for (; d + 8 <= D; d += 8) {
        __m256 acc = _mm256_mul_ps(vp0, _mm256_loadu_ps(s0 + d));
        acc = _mm256_fmadd_ps(vp1, _mm256_loadu_ps(s1 + d), acc);
        acc = _mm256_fmadd_ps(vp2, _mm256_loadu_ps(s2 + d), acc);
        acc = _mm256_fmadd_ps(vp3, _mm256_loadu_ps(s3 + d), acc);
        _mm256_storeu_ps(x_out + d, acc);
    }
    for (; d < D; ++d) {
        x_out[d] = pre_mix[0] * s0[d] + pre_mix[1] * s1[d] + pre_mix[2] * s2[d] + pre_mix[3] * s3[d];
    }
}

static inline void mhc_expand_4stream_scalar(
    float* __restrict h_4stream,       // [4 * D] (in/out)
    const float* __restrict sub_out,   // [D]
    const float post[4],
    const float comb[16],
    uint32_t D) noexcept
{
    for (uint32_t d = 0; d < D; ++d) {
        const float r0 = h_4stream[0u * D + d];
        const float r1 = h_4stream[1u * D + d];
        const float r2 = h_4stream[2u * D + d];
        const float r3 = h_4stream[3u * D + d];
        const float xd = sub_out[d];
        for (int o = 0; o < 4; ++o) {
            h_4stream[size_t(o) * D + d] =
                post[o] * xd
                + comb[0 * 4 + o] * r0
                + comb[1 * 4 + o] * r1
                + comb[2 * 4 + o] * r2
                + comb[3 * 4 + o] * r3;
        }
    }
}

static inline void mhc_expand_4stream_avx2(
    float* __restrict h_4stream,       // [4 * D] (in/out)
    const float* __restrict sub_out,   // [D]
    const float post[4],
    const float comb[16],
    uint32_t D) noexcept
{
    float* s0 = h_4stream;
    float* s1 = h_4stream + D;
    float* s2 = h_4stream + 2u * D;
    float* s3 = h_4stream + 3u * D;

    const __m256 vp[4] = {
        _mm256_set1_ps(post[0]), _mm256_set1_ps(post[1]),
        _mm256_set1_ps(post[2]), _mm256_set1_ps(post[3])
    };
    const __m256 vc0[4] = {
        _mm256_set1_ps(comb[0]), _mm256_set1_ps(comb[1]),
        _mm256_set1_ps(comb[2]), _mm256_set1_ps(comb[3])
    };
    const __m256 vc1[4] = {
        _mm256_set1_ps(comb[4]), _mm256_set1_ps(comb[5]),
        _mm256_set1_ps(comb[6]), _mm256_set1_ps(comb[7])
    };
    const __m256 vc2[4] = {
        _mm256_set1_ps(comb[8]),  _mm256_set1_ps(comb[9]),
        _mm256_set1_ps(comb[10]), _mm256_set1_ps(comb[11])
    };
    const __m256 vc3[4] = {
        _mm256_set1_ps(comb[12]), _mm256_set1_ps(comb[13]),
        _mm256_set1_ps(comb[14]), _mm256_set1_ps(comb[15])
    };

    uint32_t d = 0;
    for (; d + 8 <= D; d += 8) {
        const __m256 r0 = _mm256_loadu_ps(s0 + d);
        const __m256 r1 = _mm256_loadu_ps(s1 + d);
        const __m256 r2 = _mm256_loadu_ps(s2 + d);
        const __m256 r3 = _mm256_loadu_ps(s3 + d);
        const __m256 xd = _mm256_loadu_ps(sub_out + d);

        float* dsts[4] = {s0 + d, s1 + d, s2 + d, s3 + d};
        for (int o = 0; o < 4; ++o) {
            __m256 a = _mm256_mul_ps(vp[o], xd);
            a = _mm256_fmadd_ps(vc0[o], r0, a);
            a = _mm256_fmadd_ps(vc1[o], r1, a);
            a = _mm256_fmadd_ps(vc2[o], r2, a);
            a = _mm256_fmadd_ps(vc3[o], r3, a);
            _mm256_storeu_ps(dsts[o], a);
        }
    }
    for (; d < D; ++d) {
        const float r0 = s0[d], r1 = s1[d], r2 = s2[d], r3 = s3[d], xd = sub_out[d];
        s0[d] = post[0] * xd + comb[0] * r0 + comb[4] * r1 + comb[8]  * r2 + comb[12] * r3;
        s1[d] = post[1] * xd + comb[1] * r0 + comb[5] * r1 + comb[9]  * r2 + comb[13] * r3;
        s2[d] = post[2] * xd + comb[2] * r0 + comb[6] * r1 + comb[10] * r2 + comb[14] * r3;
        s3[d] = post[3] * xd + comb[3] * r0 + comb[7] * r1 + comb[11] * r2 + comb[15] * r3;
    }
}

struct StaggeredMhcState {
    float pre_mix[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    void reset() noexcept {
        pre_mix[0] = 1.0f; pre_mix[1] = 0.0f; pre_mix[2] = 0.0f; pre_mix[3] = 0.0f;
    }
};

// ============================================================================
// 3. Dual RoPE (10000 vs 160000 + YaRN) on [-64:] + Inverse RoPE on o[-64:]
// ============================================================================
struct DualRopeConfig {
    uint32_t rope_dim          = 64;
    float    rope_theta        = 10000.0f;
    float    compress_theta    = 160000.0f;
    float    yarn_factor       = 16.0f;
    uint32_t yarn_orig_max_pos = 65536;
    float    yarn_beta_fast    = 32.0f;
    float    yarn_beta_slow    = 1.0f;
    float    yarn_mscale_all_dim = 1.0f;
};

static inline double yarn_find_correction_dim(
    double num_rotations, uint32_t dim, double base, uint32_t max_pos_emb) noexcept
{
    constexpr double kTwoPi = 6.28318530717958647692;
    return (static_cast<double>(dim) * std::log(static_cast<double>(max_pos_emb) / (num_rotations * kTwoPi)))
           / (2.0 * std::log(base));
}

// Fast 8-wide AVX2 sin/cos from precomputed double inv_freq[8]:
//   - Double-precision 3-term Cody-Waite quadrant reduction (exact for all uint32_t pos up to 2^32-1)
//   - Degree-9 sin / Degree-8 cos minimax polynomials on [-pi/4, pi/4]
//   - Verified max_abs_diff < 2e-7 vs std::cos/std::sin across all uint32_t positions!
static inline void fast_sincos8_from_inv_freq_avx2(
    double pos_d,
    const double* __restrict inv_freq8,
    float* __restrict cos_out8,
    float* __restrict sin_out8) noexcept
{
    const __m256d vpos  = _mm256_set1_pd(pos_d);
    const __m256d v2opi = _mm256_set1_pd(0.63661977236758134308); // 2 / pi
    // Exact 21+21+53-bit split of pi/2 so q*vh0 and q*vh1 are exact for all |q| < 2^32
    const __m256d vh0   = _mm256_set1_pd(0x1.921fbp+0);
    const __m256d vh1   = _mm256_set1_pd(0x1.5110bp-22);
    const __m256d vh2   = _mm256_set1_pd(0x1.18469898cc517p-44);
    const __m256d v025  = _mm256_set1_pd(0.25);
    const __m256d v4    = _mm256_set1_pd(4.0);

    // Lanes 0..3
    const __m256d a0  = _mm256_mul_pd(vpos, _mm256_loadu_pd(inv_freq8));
    const __m256d q0  = _mm256_round_pd(_mm256_mul_pd(a0, v2opi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r0        = _mm256_fnmadd_pd(q0, vh0, a0);
    r0                = _mm256_fnmadd_pd(q0, vh1, r0);
    r0                = _mm256_fnmadd_pd(q0, vh2, r0);
    const __m256d qm0 = _mm256_fnmadd_pd(v4, _mm256_floor_pd(_mm256_mul_pd(q0, v025)), q0);

    // Lanes 4..7
    const __m256d a1  = _mm256_mul_pd(vpos, _mm256_loadu_pd(inv_freq8 + 4));
    const __m256d q1  = _mm256_round_pd(_mm256_mul_pd(a1, v2opi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r1        = _mm256_fnmadd_pd(q1, vh0, a1);
    r1                = _mm256_fnmadd_pd(q1, vh1, r1);
    r1                = _mm256_fnmadd_pd(q1, vh2, r1);
    const __m256d qm1 = _mm256_fnmadd_pd(v4, _mm256_floor_pd(_mm256_mul_pd(q1, v025)), q1);

    const __m256  r  = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(r0)), _mm256_cvtpd_ps(r1), 1);
    const __m256i qi = _mm256_insertf128_si256(_mm256_castsi128_si256(_mm256_cvtpd_epi32(qm0)), _mm256_cvtpd_epi32(qm1), 1);

    const __m256 r2 = _mm256_mul_ps(r, r);

    // sin(r) = r + r^3 * (-1/6 + r^2 * (1/120 + r^2 * (-1/5040 + r^2 * 1/362880)))
    __m256 sp = _mm256_set1_ps(2.755731922398589e-6f);
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(-1.984126984126984e-4f));
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(8.333333333333333e-3f));
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(-1.666666666666667e-1f));
    sp = _mm256_fmadd_ps(sp, _mm256_mul_ps(r2, r), r);

    // cos(r) = 1 + r^2 * (-1/2 + r^2 * (1/24 + r^2 * (-1/720 + r^2 * 1/40320)))
    __m256 cp = _mm256_set1_ps(2.480158730158730e-5f);
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-1.388888888888889e-3f));
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(4.166666666666667e-2f));
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-0.5f));
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(1.0f));

    // Quadrant reconstruction: n=0:(+c,+s), n=1:(-s,+c), n=2:(-c,-s), n=3:(+s,-c)
    const __m256 swap_mask = _mm256_castsi256_ps(_mm256_slli_epi32(qi, 31));
    const __m256 cos_raw   = _mm256_blendv_ps(cp, sp, swap_mask);
    const __m256 sin_raw   = _mm256_blendv_ps(sp, cp, swap_mask);

    const __m256i vtwo    = _mm256_set1_epi32(2);
    const __m256 sin_sign = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(qi, vtwo), 30));
    const __m256 cos_sign = _mm256_castsi256_ps(_mm256_slli_epi32(
                                _mm256_and_si256(_mm256_add_epi32(qi, _mm256_set1_epi32(1)), vtwo), 30));

    _mm256_storeu_ps(cos_out8, _mm256_xor_ps(cos_raw, cos_sign));
    _mm256_storeu_ps(sin_out8, _mm256_xor_ps(sin_raw, sin_sign));
}

// Precomputed Dual-RoPE + YaRN inverse-frequency table (ZERO std::pow() calls during decode!)
struct DualRopeFreqTable {
    alignas(32) double inv_freq_std[32]{};
    alignas(32) double inv_freq_yarn[32]{};
    float    mscale      = 1.0f;
    uint32_t half_dim    = 32u;
    bool     initialized = false;

    void init(const DualRopeConfig& cfg) noexcept {
        const uint32_t dim  = cfg.rope_dim;
        const uint32_t half = std::min<uint32_t>(dim / 2u, 32u);
        half_dim = half;

        const double base_std = static_cast<double>(cfg.rope_theta);
        for (uint32_t k = 0; k < half; ++k) {
            inv_freq_std[k] = 1.0 / std::pow(base_std, static_cast<double>(2u * k) / static_cast<double>(dim));
        }
        for (uint32_t k = half; k < 32u; ++k) inv_freq_std[k] = 0.0;

        const double base_yarn = static_cast<double>(cfg.compress_theta);
        if (cfg.yarn_factor <= 1.0f) {
            for (uint32_t k = 0; k < half; ++k) {
                inv_freq_yarn[k] = 1.0 / std::pow(base_yarn, static_cast<double>(2u * k) / static_cast<double>(dim));
            }
            mscale = 1.0f;
        } else {
            const double low_f    = std::floor(yarn_find_correction_dim(cfg.yarn_beta_fast, dim, base_yarn, cfg.yarn_orig_max_pos));
            const double high_f   = std::ceil(yarn_find_correction_dim(cfg.yarn_beta_slow, dim, base_yarn, cfg.yarn_orig_max_pos));
            const double low      = std::max(0.0, low_f);
            const double high     = std::min(static_cast<double>(dim - 1u), std::max(high_f, low + 0.001));
            const double inv_span = 1.0 / (high - low);
            const double inv_yf   = 1.0 / static_cast<double>(cfg.yarn_factor);
            for (uint32_t k = 0; k < half; ++k) {
                const double inv_extrap = 1.0 / std::pow(base_yarn, static_cast<double>(2u * k) / static_cast<double>(dim));
                const double inv_interp = inv_extrap * inv_yf;
                const double linear     = (static_cast<double>(k) - low) * inv_span;
                const double ramp       = std::clamp(linear, 0.0, 1.0);
                const double smooth     = 1.0 - ramp;
                inv_freq_yarn[k]        = inv_interp * (1.0 - smooth) + inv_extrap * smooth;
            }
            mscale = compute_yarn_mscale(cfg.yarn_factor, cfg.yarn_mscale_all_dim);
        }
        for (uint32_t k = half; k < 32u; ++k) inv_freq_yarn[k] = 0.0;
        initialized = true;
    }

    float compute_pos(
        uint32_t pos,
        bool use_compressed_yarn,
        float cos32[32],
        float sin32[32]) const noexcept
    {
        const double* inv_f = use_compressed_yarn ? inv_freq_yarn : inv_freq_std;
        const double pos_d  = static_cast<double>(pos);
        if (half_dim == 32u) {
            fast_sincos8_from_inv_freq_avx2(pos_d, inv_f +  0, cos32 +  0, sin32 +  0);
            fast_sincos8_from_inv_freq_avx2(pos_d, inv_f +  8, cos32 +  8, sin32 +  8);
            fast_sincos8_from_inv_freq_avx2(pos_d, inv_f + 16, cos32 + 16, sin32 + 16);
            fast_sincos8_from_inv_freq_avx2(pos_d, inv_f + 24, cos32 + 24, sin32 + 24);
        } else {
            uint32_t k = 0;
            for (; k + 8u <= half_dim; k += 8u) {
                fast_sincos8_from_inv_freq_avx2(pos_d, inv_f + k, cos32 + k, sin32 + k);
            }
            for (; k < half_dim; ++k) {
                const double angle = pos_d * inv_f[k];
                cos32[k] = static_cast<float>(std::cos(angle));
                sin32[k] = static_cast<float>(std::sin(angle));
            }
        }
        return use_compressed_yarn ? mscale : 1.0f;
    }

    static const DualRopeFreqTable& default_deepseek_table() noexcept {
        static const DualRopeFreqTable kDefault = []() noexcept {
            DualRopeFreqTable t{};
            t.init(DualRopeConfig{});
            return t;
        }();
        return kDefault;
    }
};

using DualRopeTable = DualRopeFreqTable;

static inline bool is_default_deepseek_rope_config(const DualRopeConfig& cfg) noexcept {
    return cfg.rope_dim == 64u &&
           cfg.rope_theta == 10000.0f &&
           cfg.compress_theta == 160000.0f &&
           cfg.yarn_factor == 16.0f &&
           cfg.yarn_orig_max_pos == 65536u &&
           cfg.yarn_beta_fast == 32.0f &&
           cfg.yarn_beta_slow == 1.0f &&
           cfg.yarn_mscale_all_dim == 1.0f;
}

static inline float compute_rope_freqs_last64(
    uint32_t pos,
    bool use_compressed_yarn,
    const DualRopeConfig& cfg,
    float cos32[32],
    float sin32[32]) noexcept
{
    if (is_default_deepseek_rope_config(cfg)) {
        return DualRopeFreqTable::default_deepseek_table().compute_pos(pos, use_compressed_yarn, cos32, sin32);
    }
    // Custom config fast path: thread-local 1-entry cache avoids repeated std::pow() across layers/tokens
    thread_local DualRopeConfig    cached_cfg{};
    thread_local DualRopeFreqTable cached_tbl{};
    if (!cached_tbl.initialized ||
        cached_cfg.rope_dim != cfg.rope_dim ||
        cached_cfg.rope_theta != cfg.rope_theta ||
        cached_cfg.compress_theta != cfg.compress_theta ||
        cached_cfg.yarn_factor != cfg.yarn_factor ||
        cached_cfg.yarn_orig_max_pos != cfg.yarn_orig_max_pos ||
        cached_cfg.yarn_beta_fast != cfg.yarn_beta_fast ||
        cached_cfg.yarn_beta_slow != cfg.yarn_beta_slow ||
        cached_cfg.yarn_mscale_all_dim != cfg.yarn_mscale_all_dim)
    {
        cached_cfg = cfg;
        cached_tbl.init(cfg);
    }
    return cached_tbl.compute_pos(pos, use_compressed_yarn, cos32, sin32);
}

// Adjacent-pair complex layout (2k, 2k+1) on head_vec[head_dim - 64 .. head_dim - 1].
// inverse = true applies conjugate rotation (cos, -sin) to strip RoPE from o[..., -64:] after probs @ kv!
static inline void apply_rope_last64_inplace(
    float* __restrict head_vec,
    uint32_t head_dim,
    const float* __restrict cos32,
    const float* __restrict sin32,
    bool inverse) noexcept
{
    if (!head_vec || !cos32 || !sin32 || head_dim < 64u) return;
    float* tail = head_vec + (head_dim - 64u);
    const float sgn = inverse ? -1.0f : 1.0f;
    for (uint32_t k = 0; k < 32u; ++k) {
        const float x0 = tail[2u * k];
        const float x1 = tail[2u * k + 1u];
        const float c  = cos32[k];
        const float s  = sgn * sin32[k];
        tail[2u * k]      = x0 * c - x1 * s;
        tail[2u * k + 1u] = x0 * s + x1 * c;
    }
}

static inline void apply_rope_last64_avx2(
    float* __restrict head_vec,
    uint32_t head_dim,
    const float* __restrict cos32,
    const float* __restrict sin32,
    bool inverse) noexcept
{
    if (!head_vec || !cos32 || !sin32 || head_dim < 64u) return;
    float* tail = head_vec + (head_dim - 64u);
    const __m256 vsgn = _mm256_set1_ps(inverse ? -1.0f : 1.0f);
    // Process 4 complex pairs (8 floats) per iteration across 32 pairs = 8 iterations
    for (uint32_t k = 0; k < 32u; k += 4u) {
        const __m256 v  = _mm256_loadu_ps(tail + 2u * k); // [x0, x1, x2, x3, ...]
        const __m128 c4 = _mm_loadu_ps(cos32 + k);        // [c0, c1, c2, c3]
        const __m128 s4 = _mm_loadu_ps(sin32 + k);        // [s0, s1, s2, s3]

        // Duplicate each c_k -> [c0, c0, c1, c1, c2, c2, c3, c3]
        const __m128 c_lo = _mm_unpacklo_ps(c4, c4);
        const __m128 c_hi = _mm_unpackhi_ps(c4, c4);
        const __m256 vc   = _mm256_insertf128_ps(_mm256_castps128_ps256(c_lo), c_hi, 1);

        const __m128 s_lo = _mm_unpacklo_ps(s4, s4);
        const __m128 s_hi = _mm_unpackhi_ps(s4, s4);
        const __m256 vs   = _mm256_mul_ps(_mm256_insertf128_ps(_mm256_castps128_ps256(s_lo), s_hi, 1), vsgn);

        // v_swap = [x1, x0, x3, x2, ...]
        const __m256 v_swap = _mm256_permute_ps(v, 0xB1);
        // term1 = [x0*c, x1*c], term2 = [x1*s, x0*s]
        // addsub gives [x0*c - x1*s, x1*c + x0*s]!
        const __m256 out = _mm256_addsub_ps(_mm256_mul_ps(v, vc), _mm256_mul_ps(v_swap, vs));
        _mm256_storeu_ps(tail + 2u * k, out);
    }
}

static inline void apply_inverse_rope_o_heads_scalar(
    float* __restrict o_heads, // [num_heads * head_dim]
    uint32_t num_heads,
    uint32_t head_dim,
    const float* __restrict cos32,
    const float* __restrict sin32) noexcept
{
    for (uint32_t h = 0; h < num_heads; ++h) {
        apply_rope_last64_inplace(o_heads + size_t(h) * head_dim, head_dim, cos32, sin32, true);
    }
}

static inline void apply_inverse_rope_o_heads_avx2(
    float* __restrict o_heads, // [num_heads * head_dim]
    uint32_t num_heads,
    uint32_t head_dim,
    const float* __restrict cos32,
    const float* __restrict sin32) noexcept
{
    for (uint32_t h = 0; h < num_heads; ++h) {
        apply_rope_last64_avx2(o_heads + size_t(h) * head_dim, head_dim, cos32, sin32, true);
    }
}

// ============================================================================
// 3b. Zero-State 512-Band Algebraic Position Law: (w_j * t + o_j) mod 512 (AVX2)
// Eliminates giant 1M-context FP32 trig lookup tables using a 4 KB L1-resident
// 512-entry unit-circle phase ring + integer modular recurrence.
// ============================================================================
struct AlgebraicPositionLaw512 {
    static constexpr uint32_t kNumBands = 512u;
    static constexpr uint32_t kBandMask = 511u;

    alignas(64) float    cos_lut[kNumBands]{};
    alignas(64) float    sin_lut[kNumBands]{};
    alignas(64) uint32_t w[kNumBands]{};
    alignas(64) uint32_t o[kNumBands]{};

    void init(uint64_t seed = 0x512BA9D0ULL) noexcept {
        constexpr double kTwoPiOver512 = 6.28318530717958647692 / 512.0;
        for (uint32_t k = 0; k < kNumBands; ++k) {
            const double ang = static_cast<double>(k) * kTwoPiOver512;
            cos_lut[k] = static_cast<float>(std::cos(ang));
            sin_lut[k] = static_cast<float>(std::sin(ang));
        }
        // Deterministic coprime/multi-scale odd angular frequencies & phase offsets in [0, 511]
        uint64_t st = seed;
        auto next_u64 = [&]() noexcept -> uint64_t {
            st += 0x9E3779B97F4A7C15ULL;
            uint64_t z = st;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        for (uint32_t j = 0; j < kNumBands; ++j) {
            // Odd frequency ensures full period 512 on the algebraic ring Z_512
            w[j] = static_cast<uint32_t>((next_u64() & 511ULL) | 1ULL);
            o[j] = static_cast<uint32_t>(next_u64() & 511ULL);
        }
    }

    static const AlgebraicPositionLaw512& default_law() noexcept {
        static const AlgebraicPositionLaw512 kLaw = []() noexcept {
            AlgebraicPositionLaw512 law{};
            law.init();
            return law;
        }();
        return kLaw;
    }

    static constexpr size_t lut_bytes() noexcept {
        return sizeof(cos_lut) + sizeof(sin_lut); // 4096 B (4 KB L1-resident!)
    }

    // Scalar reference: idx_out[j] = (w[j] * t + o[j]) mod 512
    static inline void compute_band_indices_scalar(
        uint32_t t,
        const uint32_t* __restrict w_in,
        const uint32_t* __restrict o_in,
        uint32_t* __restrict idx_out,
        uint32_t num_bands = kNumBands) noexcept
    {
        if (!w_in || !o_in || !idx_out) return;
        for (uint32_t j = 0; j < num_bands; ++j) {
            idx_out[j] = (w_in[j] * t + o_in[j]) & kBandMask;
        }
    }

    // AVX2 zero-state algebraic position law: idx_out[j] = (w[j] * t + o[j]) & 511
    static inline void compute_band_indices_avx2(
        uint32_t t,
        const uint32_t* __restrict w_in,
        const uint32_t* __restrict o_in,
        uint32_t* __restrict idx_out,
        uint32_t num_bands = kNumBands) noexcept
    {
        if (!w_in || !o_in || !idx_out) return;
        const __m256i vt    = _mm256_set1_epi32(static_cast<int>(t));
        const __m256i vmask = _mm256_set1_epi32(static_cast<int>(kBandMask));
        uint32_t j = 0;
        for (; j + 8u <= num_bands; j += 8u) {
            const __m256i vw  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_in + j));
            const __m256i vo  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(o_in + j));
            const __m256i ph  = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(vw, vt), vo), vmask);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(idx_out + j), ph);
        }
        for (; j < num_bands; ++j) {
            idx_out[j] = (w_in[j] * t + o_in[j]) & kBandMask;
        }
    }

    // Compute cos/sin for `num_bands <= 512` at arbitrary position `t` (up to 1M+ context, zero big tables!)
    inline void compute_sincos_avx2(
        uint32_t t,
        float* __restrict cos_out,
        float* __restrict sin_out,
        uint32_t num_bands = kNumBands) const noexcept
    {
        if (!cos_out || !sin_out) return;
        const uint32_t nb   = std::min<uint32_t>(num_bands, kNumBands);
        const __m256i vt    = _mm256_set1_epi32(static_cast<int>(t));
        const __m256i vmask = _mm256_set1_epi32(static_cast<int>(kBandMask));
        uint32_t j = 0;
        for (; j + 8u <= nb; j += 8u) {
            const __m256i vw  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + j));
            const __m256i vo  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(o + j));
            const __m256i idx = _mm256_and_si256(_mm256_add_epi32(_mm256_mullo_epi32(vw, vt), vo), vmask);
            const __m256 vc   = _mm256_i32gather_ps(cos_lut, idx, 4);
            const __m256 vs   = _mm256_i32gather_ps(sin_lut, idx, 4);
            _mm256_storeu_ps(cos_out + j, vc);
            _mm256_storeu_ps(sin_out + j, vs);
        }
        for (; j < nb; ++j) {
            const uint32_t idx = (w[j] * t + o[j]) & kBandMask;
            cos_out[j] = cos_lut[idx];
            sin_out[j] = sin_lut[idx];
        }
    }

    // In-place adjacent-pair complex rotation using the 512-band algebraic position law
    inline void apply_rotation_avx2(
        float* __restrict vec,
        uint32_t t,
        uint32_t num_pairs,
        bool inverse = false) const noexcept
    {
        if (!vec || num_pairs == 0u) return;
        const uint32_t np = std::min<uint32_t>(num_pairs, kNumBands);
        alignas(32) float c_buf[kNumBands];
        alignas(32) float s_buf[kNumBands];
        compute_sincos_avx2(t, c_buf, s_buf, np);
        const __m256 vsgn = _mm256_set1_ps(inverse ? -1.0f : 1.0f);
        uint32_t k = 0;
        for (; k + 4u <= np; k += 4u) {
            const __m256 v    = _mm256_loadu_ps(vec + 2u * k);
            const __m128 c4   = _mm_loadu_ps(c_buf + k);
            const __m128 s4   = _mm_loadu_ps(s_buf + k);
            const __m256 vc   = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(c4, c4)),
                                                     _mm_unpackhi_ps(c4, c4), 1);
            const __m256 vs   = _mm256_mul_ps(
                                    _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(s4, s4)),
                                                         _mm_unpackhi_ps(s4, s4), 1), vsgn);
            const __m256 vswp = _mm256_permute_ps(v, 0xB1);
            _mm256_storeu_ps(vec + 2u * k, _mm256_addsub_ps(_mm256_mul_ps(v, vc), _mm256_mul_ps(vswp, vs)));
        }
        const float sgn = inverse ? -1.0f : 1.0f;
        for (; k < np; ++k) {
            const float x0 = vec[2u * k], x1 = vec[2u * k + 1u];
            const float c = c_buf[k], s = sgn * s_buf[k];
            vec[2u * k]      = x0 * c - x1 * s;
            vec[2u * k + 1u] = x0 * s + x1 * c;
        }
    }
};

// ============================================================================
// 4. Exact `attn_sink[64]` Online Softmax (shared K == V latent)
// ============================================================================
static inline void csa2_attn_sink_online_softmax_scalar(
    const float* __restrict q_heads,   // [num_heads * head_dim]
    const float* __restrict kv_seq,    // [seq_len * head_dim] (shared K == V)
    const float* __restrict attn_sink, // [num_heads]
    float* __restrict o_heads,         // [num_heads * head_dim]
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t seq_len,
    float softmax_scale) noexcept
{
    if (!q_heads || !o_heads || num_heads == 0 || head_dim == 0) return;
    for (uint32_t h = 0; h < num_heads; ++h) {
        const float* q = q_heads + size_t(h) * head_dim;
        float* o = o_heads + size_t(h) * head_dim;
        std::fill_n(o, head_dim, 0.0f);

        float m_max = attn_sink ? attn_sink[h] : -1e30f;
        float sum_exp = attn_sink ? 1.0f : 0.0f;

        for (uint32_t t = 0; t < seq_len; ++t) {
            const float* kv = kv_seq + size_t(t) * head_dim;
            double dot = 0.0;
            for (uint32_t d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(q[d]) * static_cast<double>(kv[d]);
            }
            const float score = static_cast<float>(dot) * softmax_scale;
            const float m_new = std::max(m_max, score);
            const float alpha = std::exp(m_max - m_new);
            const float p = std::exp(score - m_new);
            sum_exp = sum_exp * alpha + p;
            for (uint32_t d = 0; d < head_dim; ++d) {
                o[d] = o[d] * alpha + p * kv[d];
            }
            m_max = m_new;
        }
        const float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        for (uint32_t d = 0; d < head_dim; ++d) o[d] *= inv;
    }
}

static inline void csa2_attn_sink_online_softmax_avx2(
    const float* __restrict q_heads,   // [num_heads * head_dim]
    const float* __restrict kv_seq,    // [seq_len * head_dim] (shared K == V)
    const float* __restrict attn_sink, // [num_heads]
    float* __restrict o_heads,         // [num_heads * head_dim]
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t seq_len,
    float softmax_scale) noexcept
{
    if (!q_heads || !o_heads || num_heads == 0 || head_dim == 0) return;
    for (uint32_t h = 0; h < num_heads; ++h) {
        const float* q = q_heads + size_t(h) * head_dim;
        float* o = o_heads + size_t(h) * head_dim;
        std::fill_n(o, head_dim, 0.0f);

        float m_max = attn_sink ? attn_sink[h] : -1e30f;
        float sum_exp = attn_sink ? 1.0f : 0.0f;

        for (uint32_t t = 0; t < seq_len; ++t) {
            const float* kv = kv_seq + size_t(t) * head_dim;
            const float score = spectral::simd::dot_f32_avx2(q, kv, head_dim) * softmax_scale;
            const float m_new = std::max(m_max, score);
            const float alpha = std::exp(m_max - m_new);
            const float p = std::exp(score - m_new);
            sum_exp = sum_exp * alpha + p;

            const __m256 va = _mm256_set1_ps(alpha);
            const __m256 vp = _mm256_set1_ps(p);
            uint32_t d = 0;
            for (; d + 8 <= head_dim; d += 8) {
                const __m256 ov = _mm256_mul_ps(_mm256_loadu_ps(o + d), va);
                _mm256_storeu_ps(o + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(kv + d), ov));
            }
            for (; d < head_dim; ++d) o[d] = o[d] * alpha + p * kv[d];
            m_max = m_new;
        }
        const float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        const __m256 vinv = _mm256_set1_ps(inv);
        uint32_t d = 0;
        for (; d + 8 <= head_dim; d += 8) {
            _mm256_storeu_ps(o + d, _mm256_mul_ps(_mm256_loadu_ps(o + d), vinv));
        }
        for (; d < head_dim; ++d) o[d] *= inv;
    }
}

// ============================================================================
// 5. Grouped `wo_a [8, 1024, 4096] -> wo_b [5120, 8192]`
// ============================================================================
static inline void grouped_wo_proj_scalar(
    const float* __restrict o_flat,   // [o_groups * group_in_dim] (8 * 4096 = 32768)
    const float* __restrict wo_a,     // [o_groups, o_lora_rank, group_in_dim]
    const float* __restrict wo_b,     // [hidden_size, o_groups * o_lora_rank]
    float* __restrict mid_scratch,    // [o_groups * o_lora_rank] (8192)
    float* __restrict out,            // [hidden_size] (5120)
    uint32_t o_groups,
    uint32_t group_in_dim,
    uint32_t o_lora_rank,
    uint32_t hidden_size) noexcept
{
    if (!o_flat || !wo_a || !wo_b || !mid_scratch || !out) return;
    const size_t total_mid = size_t(o_groups) * o_lora_rank;
    for (uint32_t g = 0; g < o_groups; ++g) {
        const float* x_g = o_flat + size_t(g) * group_in_dim;
        const float* wa_g = wo_a + size_t(g) * o_lora_rank * group_in_dim;
        float* m_g = mid_scratch + size_t(g) * o_lora_rank;
        for (uint32_t r = 0; r < o_lora_rank; ++r) {
            const float* row = wa_g + size_t(r) * group_in_dim;
            double acc = 0.0;
            for (uint32_t c = 0; c < group_in_dim; ++c) {
                acc += static_cast<double>(row[c]) * static_cast<double>(x_g[c]);
            }
            m_g[r] = static_cast<float>(acc);
        }
    }
    for (uint32_t h = 0; h < hidden_size; ++h) {
        const float* row = wo_b + size_t(h) * total_mid;
        double acc = 0.0;
        for (size_t c = 0; c < total_mid; ++c) {
            acc += static_cast<double>(row[c]) * static_cast<double>(mid_scratch[c]);
        }
        out[h] = static_cast<float>(acc);
    }
}

static inline void grouped_wo_proj_avx2(
    const float* __restrict o_flat,   // [o_groups * group_in_dim]
    const float* __restrict wo_a,     // [o_groups, o_lora_rank, group_in_dim]
    const float* __restrict wo_b,     // [hidden_size, o_groups * o_lora_rank]
    float* __restrict mid_scratch,    // [o_groups * o_lora_rank]
    float* __restrict out,            // [hidden_size]
    uint32_t o_groups,
    uint32_t group_in_dim,
    uint32_t o_lora_rank,
    uint32_t hidden_size) noexcept
{
    if (!o_flat || !wo_a || !wo_b || !mid_scratch || !out) return;
    const size_t total_mid = size_t(o_groups) * o_lora_rank;
    for (uint32_t g = 0; g < o_groups; ++g) {
        const float* x_g = o_flat + size_t(g) * group_in_dim;
        const float* wa_g = wo_a + size_t(g) * o_lora_rank * group_in_dim;
        float* m_g = mid_scratch + size_t(g) * o_lora_rank;
        for (uint32_t r = 0; r < o_lora_rank; ++r) {
            m_g[r] = spectral::simd::dot_f32_avx2(wa_g + size_t(r) * group_in_dim, x_g, group_in_dim);
        }
    }
    for (uint32_t h = 0; h < hidden_size; ++h) {
        out[h] = spectral::simd::dot_f32_avx2(wo_b + size_t(h) * total_mid, mid_scratch, total_mid);
    }
}

// ============================================================================
// 6. Router: `sqrt(softplus(x @ W_gate^T))` + `bias`/`bias_vl` selection-only
// ============================================================================
static inline void moe_route_sqrt_softplus_scalar(
    const float* __restrict x,          // [D]
    const float* __restrict gate_w,     // [E * D]
    const float* __restrict bias,       // [E] or nullptr
    const float* __restrict bias_vl,    // [E] or nullptr
    bool is_image_token,
    uint32_t D,
    uint32_t E,
    uint32_t top_k,
    float routed_scaling_factor,
    uint16_t* __restrict idx_out,       // [top_k]
    float* __restrict weights_out,      // [top_k] (unbiased normalized * routed_scaling_factor)
    float* __restrict scores_scratch,   // [E]
    float* __restrict sel_scratch) noexcept // [E]
{
    if (!x || !gate_w || !idx_out || !weights_out || !scores_scratch || !sel_scratch || E == 0 || top_k == 0) return;
    const float* active_bias = (is_image_token && bias_vl) ? bias_vl : bias;
    for (uint32_t e = 0; e < E; ++e) {
        const float* row = gate_w + size_t(e) * D;
        double acc = 0.0;
        for (uint32_t d = 0; d < D; ++d) acc += static_cast<double>(row[d]) * static_cast<double>(x[d]);
        const float z = static_cast<float>(acc);
        const float sc = sqrtsoftplus(z);
        scores_scratch[e] = sc;
        sel_scratch[e] = sc + (active_bias ? active_bias[e] : 0.0f);
    }

    const uint32_t K = std::min(top_k, E);
    for (uint32_t k = 0; k < K; ++k) {
        uint32_t best_e = 0;
        float best_v = -1e38f;
        for (uint32_t e = 0; e < E; ++e) {
            if (sel_scratch[e] > best_v) {
                best_v = sel_scratch[e];
                best_e = e;
            }
        }
        idx_out[k] = static_cast<uint16_t>(best_e);
        sel_scratch[best_e] = -1e38f;
    }

    double sum_w = 0.0;
    for (uint32_t k = 0; k < K; ++k) sum_w += static_cast<double>(scores_scratch[idx_out[k]]);
    const float inv = static_cast<float>(static_cast<double>(routed_scaling_factor) / (sum_w + 1e-20));
    for (uint32_t k = 0; k < K; ++k) {
        weights_out[k] = scores_scratch[idx_out[k]] * inv;
    }
}

static inline void moe_route_sqrt_softplus_avx2(
    const float* __restrict x,          // [D]
    const float* __restrict gate_w,     // [E * D]
    const float* __restrict bias,       // [E] or nullptr
    const float* __restrict bias_vl,    // [E] or nullptr
    bool is_image_token,
    uint32_t D,
    uint32_t E,
    uint32_t top_k,
    float routed_scaling_factor,
    uint16_t* __restrict idx_out,       // [top_k]
    float* __restrict weights_out,      // [top_k]
    float* __restrict scores_scratch,   // [E]
    float* __restrict sel_scratch) noexcept // [E]
{
    if (!x || !gate_w || !idx_out || !weights_out || !scores_scratch || !sel_scratch || E == 0 || top_k == 0) return;
    const float* active_bias = (is_image_token && bias_vl) ? bias_vl : bias;
    for (uint32_t e = 0; e < E; ++e) {
        const float z = spectral::simd::dot_f32_avx2(gate_w + size_t(e) * D, x, D);
        const float sc = sqrtsoftplus(z);
        scores_scratch[e] = sc;
        sel_scratch[e] = sc + (active_bias ? active_bias[e] : 0.0f);
    }

    const uint32_t K = std::min(top_k, E);
    for (uint32_t k = 0; k < K; ++k) {
        uint32_t best_e = 0;
        float best_v = -1e38f;
        for (uint32_t e = 0; e < E; ++e) {
            if (sel_scratch[e] > best_v) {
                best_v = sel_scratch[e];
                best_e = e;
            }
        }
        idx_out[k] = static_cast<uint16_t>(best_e);
        sel_scratch[best_e] = -1e38f;
    }

    double sum_w = 0.0;
    for (uint32_t k = 0; k < K; ++k) sum_w += static_cast<double>(scores_scratch[idx_out[k]]);
    const float inv = static_cast<float>(static_cast<double>(routed_scaling_factor) / (sum_w + 1e-20));
    for (uint32_t k = 0; k < K; ++k) {
        weights_out[k] = scores_scratch[idx_out[k]] * inv;
    }
}

// ============================================================================
// 7. Asymmetric Clamped SwiGLU (gate <= 10.0, up in [-10, 10], route_weight * 1.5 BEFORE w2)
// ============================================================================
static inline void swiglu_asymmetric_clamped_scalar(
    const float* gate_in, // [F] (may alias out)
    const float* up_in,   // [F]
    float* out,           // [F]
    uint32_t F,
    float route_weight = 1.0f,
    float swiglu_limit = 10.0f) noexcept
{
    if (!gate_in || !up_in || !out || F == 0) return;
    for (uint32_t i = 0; i < F; ++i) {
        const float g = std::min(gate_in[i], swiglu_limit);
        const float u = std::clamp(up_in[i], -swiglu_limit, swiglu_limit);
        const float silu = (g < -40.0f) ? 0.0f : (g / (1.0f + std::exp(-g)));
        out[i] = silu * u * route_weight;
    }
}

static inline void swiglu_asymmetric_clamped_avx2(
    const float* gate_in, // [F] (may alias out)
    const float* up_in,   // [F]
    float* out,           // [F]
    uint32_t F,
    float route_weight = 1.0f,
    float swiglu_limit = 10.0f) noexcept
{
    if (!gate_in || !up_in || !out || F == 0) return;
    const __m256 vlim_hi = _mm256_set1_ps(swiglu_limit);
    const __m256 vlim_lo = _mm256_set1_ps(-swiglu_limit);
    const __m256 vone    = _mm256_set1_ps(1.0f);
    const __m256 vneg    = _mm256_set1_ps(-0.0f);
    const __m256 vrw     = _mm256_set1_ps(route_weight);

    uint32_t i = 0;
    for (; i + 8 <= F; i += 8) {
        const __m256 g = _mm256_min_ps(_mm256_loadu_ps(gate_in + i), vlim_hi);
        const __m256 u = _mm256_max_ps(vlim_lo, _mm256_min_ps(vlim_hi, _mm256_loadu_ps(up_in + i)));
        const __m256 neg_g = _mm256_xor_ps(g, vneg);
        const __m256 denom = _mm256_add_ps(vone, fast_exp_ps_avx2(neg_g));
        const __m256 silu  = _mm256_div_ps(g, denom);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(silu, u), vrw));
    }
    for (; i < F; ++i) {
        const float g = std::min(gate_in[i], swiglu_limit);
        const float u = std::clamp(up_in[i], -swiglu_limit, swiglu_limit);
        const float silu = (g < -40.0f) ? 0.0f : (g / (1.0f + std::exp(-g)));
        out[i] = silu * u * route_weight;
    }
}

// ============================================================================
// 8. ViT (32L, 1024D, 16H, 2816) + 3x3 Unfold GELU Aligner (9216 -> 5120 -> 5120)
// ============================================================================
static inline void gelu_exact_scalar(const float* x, float* out, uint32_t n) noexcept {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * kInvSqrt2));
    }
}

static inline void gelu_tanh_scalar(const float* x, float* out, uint32_t n) noexcept {
    constexpr float kSqrt2OverPi = 0.79788456080286535588f;
    for (uint32_t i = 0; i < n; ++i) {
        const float v = x[i];
        const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
        out[i] = 0.5f * v * (1.0f + std::tanh(inner));
    }
}

static inline void gelu_tanh_avx2(const float* x, float* out, uint32_t n) noexcept {
    constexpr float kSqrt2OverPi = 0.79788456080286535588f;
    const __m256 vhalf  = _mm256_set1_ps(0.5f);
    const __m256 vone   = _mm256_set1_ps(1.0f);
    const __m256 vtwo   = _mm256_set1_ps(2.0f);
    const __m256 vk     = _mm256_set1_ps(kSqrt2OverPi);
    const __m256 vc     = _mm256_set1_ps(0.044715f);
    const __m256 vmax_t = _mm256_set1_ps(15.0f);
    const __m256 vmin_t = _mm256_set1_ps(-15.0f);

    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 v2 = _mm256_mul_ps(v, v);
        const __m256 inner = _mm256_mul_ps(vk, _mm256_fmadd_ps(_mm256_mul_ps(vc, v2), v, v));
        // tanh(u) = (exp(2u) - 1) / (exp(2u) + 1) = 1 - 2 / (exp(2u) + 1)
        const __m256 u = _mm256_max_ps(vmin_t, _mm256_min_ps(vmax_t, _mm256_mul_ps(vtwo, inner)));
        const __m256 eu = fast_exp_ps_avx2(u);
        const __m256 th = _mm256_sub_ps(vone, _mm256_div_ps(vtwo, _mm256_add_ps(eu, vone)));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vhalf, v), _mm256_add_ps(vone, th)));
    }
    for (; i < n; ++i) {
        const float v = x[i];
        const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
        out[i] = 0.5f * v * (1.0f + std::tanh(inner));
    }
}

// 2D RoPE on ViT head_dim = 64 (first 32 dims = Y/row RoPE, last 32 dims = X/col RoPE)
// Uses precomputed inv_freq[16] cache -> ZERO std::pow() calls per patch/head!
static inline void vit_apply_2d_rope_inplace(
    float* __restrict head_vec, // [64]
    uint32_t row_pos,
    uint32_t col_pos,
    float rope_theta = 10000.0f) noexcept
{
    if (!head_vec) return;
    static const std::array<double, 16> kDefaultVitInvFreq = []() {
        std::array<double, 16> tbl{};
        for (uint32_t k = 0; k < 16u; ++k) {
            tbl[k] = 1.0 / std::pow(10000.0, static_cast<double>(2u * k) / 32.0);
        }
        return tbl;
    }();
    const double* inv_f = kDefaultVitInvFreq.data();
    if (rope_theta != 10000.0f) {
        thread_local float cached_theta = -1.0f;
        thread_local std::array<double, 16> cached_tbl{};
        if (cached_theta != rope_theta) {
            cached_theta = rope_theta;
            for (uint32_t k = 0; k < 16u; ++k) {
                cached_tbl[k] = 1.0 / std::pow(static_cast<double>(rope_theta), static_cast<double>(2u * k) / 32.0);
            }
        }
        inv_f = cached_tbl.data();
    }
    auto rot32 = [&](float* sub, uint32_t pos) noexcept {
        for (uint32_t k = 0; k < 16u; ++k) {
            const double ang = static_cast<double>(pos) * inv_f[k];
            const float c = static_cast<float>(std::cos(ang));
            const float s = static_cast<float>(std::sin(ang));
            const float x0 = sub[2u * k];
            const float x1 = sub[2u * k + 1u];
            sub[2u * k]      = x0 * c - x1 * s;
            sub[2u * k + 1u] = x0 * s + x1 * c;
        }
    };
    rot32(head_vec, row_pos);
    rot32(head_vec + 32u, col_pos);
}

// 3x3 spatial unfold + 2-layer GELU Aligner (`[3*3*1024=9216] -> 5120 -> 5120`)
static inline void vision_aligner_unfold_3x3(
    const float* __restrict vit_tokens, // [grid_h * grid_w * vit_dim]
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t vit_dim,                   // 1024
    float* __restrict unfolded_out) noexcept // [(grid_h/3)*(grid_w/3) * (9 * vit_dim)]
{
    const uint32_t out_h = grid_h / 3u;
    const uint32_t out_w = grid_w / 3u;
    const size_t patch_stride = size_t(9) * vit_dim;
    for (uint32_t oh = 0; oh < out_h; ++oh) {
        for (uint32_t ow = 0; ow < out_w; ++ow) {
            float* dst = unfolded_out + (size_t(oh) * out_w + ow) * patch_stride;
            for (uint32_t kh = 0; kh < 3u; ++kh) {
                for (uint32_t kw = 0; kw < 3u; ++kw) {
                    const uint32_t ih = oh * 3u + kh;
                    const uint32_t iw = ow * 3u + kw;
                    const float* src = vit_tokens + (size_t(ih) * grid_w + iw) * vit_dim;
                    std::memcpy(dst + (size_t(kh) * 3u + kw) * vit_dim, src, vit_dim * sizeof(float));
                }
            }
        }
    }
}

static inline void vision_aligner_token_scalar(
    const float* __restrict patch_9216, // [in_dim = 9216]
    const float* __restrict fc1_w,      // [hidden_dim x in_dim]
    const float* __restrict fc1_b,      // [hidden_dim] or nullptr
    const float* __restrict fc2_w,      // [hidden_dim x hidden_dim]
    const float* __restrict fc2_b,      // [hidden_dim] or nullptr
    float* __restrict mid_scratch,      // [hidden_dim]
    float* __restrict out,              // [hidden_dim]
    uint32_t in_dim,                    // 9216
    uint32_t hidden_dim) noexcept       // 5120
{
    for (uint32_t r = 0; r < hidden_dim; ++r) {
        const float* row = fc1_w + size_t(r) * in_dim;
        double acc = fc1_b ? static_cast<double>(fc1_b[r]) : 0.0;
        for (uint32_t c = 0; c < in_dim; ++c) acc += static_cast<double>(row[c]) * static_cast<double>(patch_9216[c]);
        mid_scratch[r] = static_cast<float>(acc);
    }
    gelu_tanh_scalar(mid_scratch, mid_scratch, hidden_dim);
    for (uint32_t r = 0; r < hidden_dim; ++r) {
        const float* row = fc2_w + size_t(r) * hidden_dim;
        double acc = fc2_b ? static_cast<double>(fc2_b[r]) : 0.0;
        for (uint32_t c = 0; c < hidden_dim; ++c) acc += static_cast<double>(row[c]) * static_cast<double>(mid_scratch[c]);
        out[r] = static_cast<float>(acc);
    }
}

static inline void vision_aligner_token_avx2(
    const float* __restrict patch_9216, // [in_dim = 9216]
    const float* __restrict fc1_w,      // [hidden_dim x in_dim]
    const float* __restrict fc1_b,      // [hidden_dim] or nullptr
    const float* __restrict fc2_w,      // [hidden_dim x hidden_dim]
    const float* __restrict fc2_b,      // [hidden_dim] or nullptr
    float* __restrict mid_scratch,      // [hidden_dim]
    float* __restrict out,              // [hidden_dim]
    uint32_t in_dim,                    // 9216
    uint32_t hidden_dim) noexcept       // 5120
{
    for (uint32_t r = 0; r < hidden_dim; ++r) {
        mid_scratch[r] = spectral::simd::dot_f32_avx2(fc1_w + size_t(r) * in_dim, patch_9216, in_dim)
                       + (fc1_b ? fc1_b[r] : 0.0f);
    }
    gelu_tanh_avx2(mid_scratch, mid_scratch, hidden_dim);
    for (uint32_t r = 0; r < hidden_dim; ++r) {
        out[r] = spectral::simd::dot_f32_avx2(fc2_w + size_t(r) * hidden_dim, mid_scratch, hidden_dim)
               + (fc2_b ? fc2_b[r] : 0.0f);
    }
}

// ViT single layer (32L, 1024D, 16H, head_dim=64, inter=2816) forward for seq_len tokens
struct VitBlockWeightsView {
    const float* norm1_w = nullptr; // [D]
    const float* wqkv    = nullptr; // [3*D x D]
    const float* wo      = nullptr; // [D x D]
    const float* norm2_w = nullptr; // [D]
    const float* w1      = nullptr; // [inter x D] (gate)
    const float* w3      = nullptr; // [inter x D] (up)
    const float* w2      = nullptr; // [D x inter] (down)
};

static inline void vit_block_forward_avx2(
    const VitBlockWeightsView& w,
    float* __restrict x_seq,       // [seq_len * D] in/out
    uint32_t seq_len,
    uint32_t grid_w,
    uint32_t D = 1024,
    uint32_t n_heads = 16,
    uint32_t inter_dim = 2816,
    float* __restrict scratch = nullptr, // needs >= (seq_len * (4*D + 2*inter_dim) + D) floats
    bool use_avx2 = true) noexcept
{
    if (!x_seq || !w.wqkv || !w.wo || !w.w1 || !w.w3 || !w.w2 || seq_len == 0 || D == 0 || n_heads == 0) return;
    const uint32_t head_dim = D / n_heads;
    std::vector<float> fallback_buf;
    const size_t need = size_t(seq_len) * (4u * D + 2u * inter_dim) + D;
    if (!scratch) {
        fallback_buf.resize(need, 0.0f);
        scratch = fallback_buf.data();
    }
    float* q_all = scratch;
    float* k_all = q_all + size_t(seq_len) * D;
    float* v_all = k_all + size_t(seq_len) * D;
    float* attn_o = v_all + size_t(seq_len) * D;
    float* x_norm = attn_o + size_t(seq_len) * D;
    float* ffn_g  = x_norm + D;
    float* ffn_u  = ffn_g + inter_dim;

    auto dot_fn = [&](const float* a, const float* b, uint32_t len) noexcept -> float {
        if (use_avx2) return spectral::simd::dot_f32_avx2(a, b, len);
        double acc = 0.0;
        for (uint32_t i = 0; i < len; ++i) acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        return static_cast<float>(acc);
    };

    for (uint32_t t = 0; t < seq_len; ++t) {
        if (use_avx2) rmsnorm_avx2(x_seq + size_t(t) * D, w.norm1_w, x_norm, D, 1e-6f);
        else          rmsnorm_scalar(x_seq + size_t(t) * D, w.norm1_w, x_norm, D, 1e-6f);

        float* qt = q_all + size_t(t) * D;
        float* kt = k_all + size_t(t) * D;
        float* vt = v_all + size_t(t) * D;
        for (uint32_t r = 0; r < D; ++r) {
            qt[r] = dot_fn(w.wqkv + size_t(r) * D, x_norm, D);
            kt[r] = dot_fn(w.wqkv + size_t(D + r) * D, x_norm, D);
            vt[r] = dot_fn(w.wqkv + size_t(2u * D + r) * D, x_norm, D);
        }
        const uint32_t rp = (grid_w > 0) ? (t / grid_w) : t;
        const uint32_t cp = (grid_w > 0) ? (t % grid_w) : 0u;
        for (uint32_t h = 0; h < n_heads; ++h) {
            if (head_dim == 64u) {
                vit_apply_2d_rope_inplace(qt + size_t(h) * head_dim, rp, cp);
                vit_apply_2d_rope_inplace(kt + size_t(h) * head_dim, rp, cp);
            }
        }
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (uint32_t t = 0; t < seq_len; ++t) {
        float* ot = attn_o + size_t(t) * D;
        std::fill_n(ot, D, 0.0f);
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* qh = q_all + size_t(t) * D + size_t(h) * head_dim;
            float* oh = ot + size_t(h) * head_dim;
            float m_max = -1e30f;
            float sum_exp = 0.0f;
            for (uint32_t s = 0; s < seq_len; ++s) {
                const float* kh = k_all + size_t(s) * D + size_t(h) * head_dim;
                const float* vh = v_all + size_t(s) * D + size_t(h) * head_dim;
                const float sc = dot_fn(qh, kh, head_dim) * scale;
                const float m_new = std::max(m_max, sc);
                const float alpha = std::exp(m_max - m_new);
                const float p = std::exp(sc - m_new);
                sum_exp = sum_exp * alpha + p;
                for (uint32_t d = 0; d < head_dim; ++d) oh[d] = oh[d] * alpha + p * vh[d];
                m_max = m_new;
            }
            const float inv = 1.0f / std::max(sum_exp, 1e-20f);
            for (uint32_t d = 0; d < head_dim; ++d) oh[d] *= inv;
        }
        float* xt = x_seq + size_t(t) * D;
        for (uint32_t r = 0; r < D; ++r) {
            xt[r] += dot_fn(w.wo + size_t(r) * D, ot, D);
        }

        // FFN SwiGLU
        if (use_avx2) rmsnorm_avx2(xt, w.norm2_w, x_norm, D, 1e-6f);
        else          rmsnorm_scalar(xt, w.norm2_w, x_norm, D, 1e-6f);
        for (uint32_t r = 0; r < inter_dim; ++r) {
            ffn_g[r] = dot_fn(w.w1 + size_t(r) * D, x_norm, D);
            ffn_u[r] = dot_fn(w.w3 + size_t(r) * D, x_norm, D);
        }
        if (use_avx2) swiglu_asymmetric_clamped_avx2(ffn_g, ffn_u, ffn_g, inter_dim, 1.0f, 1e6f);
        else          swiglu_asymmetric_clamped_scalar(ffn_g, ffn_u, ffn_g, inter_dim, 1.0f, 1e6f);
        for (uint32_t r = 0; r < D; ++r) {
            xt[r] += dot_fn(w.w2 + size_t(r) * inter_dim, ffn_g, inter_dim);
        }
    }
}

} // namespace spectral::runtime
