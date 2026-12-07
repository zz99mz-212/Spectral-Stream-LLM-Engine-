#pragma once
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
// Spectral-Stream-CPP v18.0 — Phase 5 Zero-VRAM / L2 Readout Stack (Roadmap Sections 23.2, 23.3)
// Implements:
//   1. QileDeltaReadout: signed 4-bit nibbles [-8, 7] with exact power-of-two per-row scale
//      2^ceil(log2(max/7)) + online AVX2 FP64 delta rule (qile_delta_avx2_d)
//   2. IsotonicCalibMap: 64-knot monotone calib::Map (ECE <= 0.05) + 32-dim shortlist bottleneck
//      top-k reranker + Q20 fixed-point logit bias
//   3. FactorizedHeadV1: B = 32 coarse buckets (P(tok) = P(b) * P(tok|b)) + ascending-address
//      64B-aligned expert bank dispatch
//   4. MetricFormV1: low-rank bilinear Mahalanobis metric G = 2^(2s) I + L^T L (L int8, r <= 16)
//      with exact 128-bit integer Newton sqrt cosine (mf_score_ppm)
//   5. MixBindCache: 8-lag FHRR recency reranker + locked <= 106,920 B 4096-slot 4-hop
//      entity-relation binding cache
//   6. CorpusEvidenceKnnLm + PromptCopyPrior4KB + deterministic field_band_partition &
//      gen_stop (TailShape / TailWhole)

#include "spectral/kernels/canonical_ops.hpp"

#if defined(__AVX2__) || defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace spectral::runtime {

// ============================================================================
// 1. Online 4-Bit Power-of-Two Delta Readout (QileDeltaReadout)
// ============================================================================

// Online AVX2 FP64 delta rule: w[j] += lr_err * x[j]
inline void qile_delta_avx2_d(
    double* __restrict w,
    const double* __restrict x,
    size_t dim,
    double lr_err) noexcept
{
    if (!w || !x || dim == 0u || lr_err == 0.0) return;
    size_t j = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256d vlr = _mm256_set1_pd(lr_err);
    for (; j + 16u <= dim; j += 16u) {
        __m256d w0 = _mm256_loadu_pd(w + j +  0u);
        __m256d w1 = _mm256_loadu_pd(w + j +  4u);
        __m256d w2 = _mm256_loadu_pd(w + j +  8u);
        __m256d w3 = _mm256_loadu_pd(w + j + 12u);
        __m256d x0 = _mm256_loadu_pd(x + j +  0u);
        __m256d x1 = _mm256_loadu_pd(x + j +  4u);
        __m256d x2 = _mm256_loadu_pd(x + j +  8u);
        __m256d x3 = _mm256_loadu_pd(x + j + 12u);
        _mm256_storeu_pd(w + j +  0u, _mm256_fmadd_pd(vlr, x0, w0));
        _mm256_storeu_pd(w + j +  4u, _mm256_fmadd_pd(vlr, x1, w1));
        _mm256_storeu_pd(w + j +  8u, _mm256_fmadd_pd(vlr, x2, w2));
        _mm256_storeu_pd(w + j + 12u, _mm256_fmadd_pd(vlr, x3, w3));
    }
    for (; j + 4u <= dim; j += 4u) {
        __m256d w0 = _mm256_loadu_pd(w + j);
        __m256d x0 = _mm256_loadu_pd(x + j);
        _mm256_storeu_pd(w + j, _mm256_fmadd_pd(vlr, x0, w0));
    }
#endif
    for (; j < dim; ++j) {
        w[j] += lr_err * x[j];
    }
}

class QileDeltaReadout {
public:
    QileDeltaReadout() = default;

    QileDeltaReadout(size_t num_rows, size_t dim) {
        init(num_rows, dim);
    }

    void init(size_t num_rows, size_t dim) {
        rows_ = num_rows;
        dim_ = dim;
        row_bytes_ = (dim_ + 1u) / 2u;
        nibbles_.assign(rows_ * row_bytes_, 0u);
        row_exp_.assign(rows_, -126);
        row_scale_.assign(rows_, 0.0);
        // High-precision FP64 shadow rows for exact online delta updates
        shadow_fp64_.assign(rows_ * dim_, 0.0);
    }

    // Exact power-of-two exponent: ceil(log2(max_abs / 7.0))
    static int compute_pow2_exp(double max_abs) noexcept {
        if (max_abs <= 0.0) return -126;
        const double ratio = max_abs / 7.0;
        int exp_val = 0;
        const double mant = std::frexp(ratio, &exp_val); // ratio = mant * 2^exp_val, mant in [0.5, 1)
        // ceil(log2(mant * 2^exp_val)) = exp_val if mant > 0.5 else exp_val - 1
        return (mant > 0.5) ? exp_val : (exp_val - 1);
    }

    static inline int8_t unpack_nibble(const uint8_t* packed, size_t idx) noexcept {
        const uint8_t byte = packed[idx >> 1u];
        const uint8_t raw = (idx & 1u) ? static_cast<uint8_t>(byte >> 4u)
                                       : static_cast<uint8_t>(byte & 0x0Fu);
        // Two's complement sign extension from 4 bits [-8, 7]
        return static_cast<int8_t>(static_cast<int8_t>(raw << 4u) >> 4);
    }

    static inline void pack_nibble(uint8_t* packed, size_t idx, int8_t val) noexcept {
        const uint8_t clamped = static_cast<uint8_t>(std::clamp<int>(val, -8, 7) & 0x0F);
        uint8_t& byte = packed[idx >> 1u];
        if (idx & 1u) {
            byte = static_cast<uint8_t>((byte & 0x0Fu) | (clamped << 4u));
        } else {
            byte = static_cast<uint8_t>((byte & 0xF0u) | clamped);
        }
    }

    void quantize_row(size_t row, const double* w_fp64) noexcept {
        if (row >= rows_ || !w_fp64) return;
        double* shadow = shadow_fp64_.data() + row * dim_;
        if (w_fp64 != shadow) {
            std::memcpy(shadow, w_fp64, dim_ * sizeof(double));
        }
        double max_abs = 0.0;
        size_t j = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256d v_abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
        __m256d vmax0 = _mm256_setzero_pd();
        __m256d vmax1 = _mm256_setzero_pd();
        for (; j + 8u <= dim_; j += 8u) {
            const __m256d a0 = _mm256_and_pd(_mm256_loadu_pd(shadow + j), v_abs_mask);
            const __m256d a1 = _mm256_and_pd(_mm256_loadu_pd(shadow + j + 4u), v_abs_mask);
            vmax0 = _mm256_max_pd(vmax0, a0);
            vmax1 = _mm256_max_pd(vmax1, a1);
        }
        vmax0 = _mm256_max_pd(vmax0, vmax1);
        for (; j + 4u <= dim_; j += 4u) {
            const __m256d a0 = _mm256_and_pd(_mm256_loadu_pd(shadow + j), v_abs_mask);
            vmax0 = _mm256_max_pd(vmax0, a0);
        }
        const __m128d vlo = _mm256_castpd256_pd128(vmax0);
        const __m128d vhi = _mm256_extractf128_pd(vmax0, 1);
        const __m128d vm2 = _mm_max_pd(vlo, vhi);
        max_abs = _mm_cvtsd_f64(_mm_max_sd(vm2, _mm_unpackhi_pd(vm2, vm2)));
#endif
        for (; j < dim_; ++j) {
            const double a = std::abs(shadow[j]);
            if (a > max_abs) max_abs = a;
        }
        uint8_t* packed = nibbles_.data() + row * row_bytes_;
        if (max_abs == 0.0) {
            std::memset(packed, 0, row_bytes_);
            row_exp_[row] = -126;
            row_scale_[row] = 0.0;
            return;
        }
        const int e = compute_pow2_exp(max_abs);
        const double scale = std::ldexp(1.0, e); // exact power of two
        const double inv_scale = std::ldexp(1.0, -e);
        row_exp_[row] = e;
        row_scale_[row] = scale;
        j = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256d v_sign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(static_cast<long long>(0x8000000000000000ULL)));
        const __m256d v_half      = _mm256_set1_pd(0.49999999999999994); // nextafter(0.5, 0.0) for exact llround tie-away-from-zero
        const __m256d v_inv       = _mm256_set1_pd(inv_scale);
        const __m256d v_lo        = _mm256_set1_pd(-8.0);
        const __m256d v_hi        = _mm256_set1_pd(7.0);
        const __m128i v_nmask     = _mm_set1_epi8(0x0F);
        const __m128i v_shuf_lo   = _mm_setr_epi8(0, 2, 4, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i v_shuf_hi   = _mm_setr_epi8(1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        for (; j + 8u <= dim_; j += 8u) {
            const __m256d x0 = _mm256_loadu_pd(shadow + j);
            const __m256d x1 = _mm256_loadu_pd(shadow + j + 4u);
            const __m256d h0 = _mm256_or_pd(_mm256_and_pd(x0, v_sign_mask), v_half);
            const __m256d h1 = _mm256_or_pd(_mm256_and_pd(x1, v_sign_mask), v_half);
            const __m256d s0 = _mm256_fmadd_pd(x0, v_inv, h0);
            const __m256d s1 = _mm256_fmadd_pd(x1, v_inv, h1);
            const __m256d r0 = _mm256_max_pd(v_lo, _mm256_min_pd(v_hi, _mm256_round_pd(s0, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)));
            const __m256d r1 = _mm256_max_pd(v_lo, _mm256_min_pd(v_hi, _mm256_round_pd(s1, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)));
            const __m128i q0 = _mm256_cvttpd_epi32(r0);
            const __m128i q1 = _mm256_cvttpd_epi32(r1);
            const __m128i q8 = _mm_packs_epi16(_mm_packs_epi32(q0, q1), _mm_setzero_si128());
            const __m128i nib = _mm_and_si128(q8, v_nmask);
            const __m128i lo_n = _mm_shuffle_epi8(nib, v_shuf_lo);
            const __m128i hi_n = _mm_slli_epi16(_mm_shuffle_epi8(nib, v_shuf_hi), 4);
            const uint32_t bytes4 = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_or_si128(lo_n, hi_n)));
            std::memcpy(packed + (j >> 1u), &bytes4, 4u);
        }
#endif
        if (j < dim_) {
            const size_t byte_off = j >> 1u;
            std::memset(packed + byte_off, 0, row_bytes_ - byte_off);
            for (; j < dim_; ++j) {
                const long long q = std::llround(shadow[j] * inv_scale);
                pack_nibble(packed, j, static_cast<int8_t>(std::clamp<long long>(q, -8, 7)));
            }
        }
    }

    double dot_row_quantized(size_t row, const double* x) const noexcept {
        if (row >= rows_ || !x || row_scale_[row] == 0.0) return 0.0;
        const uint8_t* packed = nibbles_.data() + row * row_bytes_;
        double acc = 0.0;
        size_t j = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        __m256d vacc = _mm256_setzero_pd();
        for (; j + 4u <= dim_; j += 4u) {
            const double q0 = static_cast<double>(unpack_nibble(packed, j + 0u));
            const double q1 = static_cast<double>(unpack_nibble(packed, j + 1u));
            const double q2 = static_cast<double>(unpack_nibble(packed, j + 2u));
            const double q3 = static_cast<double>(unpack_nibble(packed, j + 3u));
            const __m256d vq = _mm256_set_pd(q3, q2, q1, q0);
            const __m256d vx = _mm256_loadu_pd(x + j);
            vacc = _mm256_fmadd_pd(vq, vx, vacc);
        }
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, vacc);
        acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#endif
        for (; j < dim_; ++j) {
            acc += static_cast<double>(unpack_nibble(packed, j)) * x[j];
        }
        return acc * row_scale_[row];
    }

    void predict(const double* x, double* out) const noexcept {
        if (!x || !out) return;
        for (size_t r = 0u; r < rows_; ++r) {
            out[r] = dot_row_quantized(r, x);
        }
    }

    // Online FP64 delta rule update + immediate 4-bit power-of-two re-quantization
    double online_update(size_t row, const double* x, double target, double lr) noexcept {
        if (row >= rows_ || !x) return 0.0;
        const double pred = dot_row_quantized(row, x);
        const double err = target - pred;
        double* shadow = shadow_fp64_.data() + row * dim_;
        qile_delta_avx2_d(shadow, x, dim_, lr * err);
        quantize_row(row, shadow);
        return err;
    }

    size_t num_rows() const noexcept { return rows_; }
    size_t dim() const noexcept { return dim_; }
    int row_exponent(size_t row) const noexcept { return (row < rows_) ? row_exp_[row] : -126; }
    double row_scale(size_t row) const noexcept { return (row < rows_) ? row_scale_[row] : 0.0; }
    int8_t weight_nibble(size_t row, size_t col) const noexcept {
        if (row >= rows_ || col >= dim_) return 0;
        return unpack_nibble(nibbles_.data() + row * row_bytes_, col);
    }

private:
    size_t rows_ = 0u;
    size_t dim_ = 0u;
    size_t row_bytes_ = 0u;
    std::vector<uint8_t> nibbles_;
    std::vector<int> row_exp_;
    std::vector<double> row_scale_;
    std::vector<double> shadow_fp64_;
};

// ============================================================================
// 2. Monotone Isotonic Calibrator (calib::Map + IsotonicCalibMap) &
//    32-Dim Shortlist Bottleneck Reranker + Q20 Fixed-Point Logit Bias
// ============================================================================

namespace calib {

struct Map {
    static constexpr size_t kNumKnots = 64u;
    std::array<float, kNumKnots> x_knots{};
    std::array<float, kNumKnots> y_knots{};
    bool fitted = false;

    // Fit 64-knot monotone isotonic map using Pool Adjacent Violators Algorithm (PAVA)
    void fit(const std::vector<float>& raw_scores, const std::vector<uint8_t>& labels) {
        const size_t n = std::min(raw_scores.size(), labels.size());
        if (n == 0u) return;

        auto float_to_order_key = [](float x) noexcept -> uint32_t {
            uint32_t u = 0u;
            std::memcpy(&u, &x, sizeof(u));
            const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
            return u ^ mask;
        };
        auto order_key_to_float = [](uint32_t k) noexcept -> float {
            const uint32_t mask = (k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
            const uint32_t u = k ^ mask;
            float x = 0.0f;
            std::memcpy(&x, &u, sizeof(x));
            return x;
        };

        std::vector<uint64_t> entries(n);
        size_t i_pack = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256i vsign_bit = _mm256_set1_epi32(static_cast<int>(0x80000000u));
        const __m256i vzero_i   = _mm256_setzero_si256();
        const __m256i vone_i    = _mm256_set1_epi32(1);
        const __m256i vall1     = _mm256_set1_epi32(-1);
        for (; i_pack + 8u <= n; i_pack += 8u) {
            const __m256 vx   = _mm256_loadu_ps(raw_scores.data() + i_pack);
            const __m256i u   = _mm256_castps_si256(vx);
            const __m256i msk = _mm256_or_si256(_mm256_srai_epi32(u, 31), vsign_bit);
            const __m256i key = _mm256_xor_si256(u, msk);
            const __m128i l8  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(labels.data() + i_pack));
            const __m256i lbl = _mm256_and_si256(_mm256_cmpgt_epi32(_mm256_cvtepu8_epi32(l8), vzero_i), vone_i);
            const __m256i lo  = _mm256_unpacklo_epi32(lbl, key);
            const __m256i hi  = _mm256_unpackhi_epi32(lbl, key);
            const __m256i e0  = _mm256_permute2x128_si256(lo, hi, 0x20);
            const __m256i e1  = _mm256_permute2x128_si256(lo, hi, 0x31);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(entries.data() + i_pack), e0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(entries.data() + i_pack + 4u), e1);
        }
#endif
        for (; i_pack < n; ++i_pack) {
            const uint64_t k = static_cast<uint64_t>(float_to_order_key(raw_scores[i_pack]));
            const uint64_t l = labels[i_pack] ? 1ULL : 0ULL;
            entries[i_pack] = (k << 32u) | l;
        }

        const uint64_t* sorted_ptr = entries.data();
        std::vector<uint64_t> tmp;
        if (n < 256u) {
            std::sort(entries.begin(), entries.end());
        } else {
            // 3-pass LSD radix sort (11 + 11 + 10 = 32 bits) on order-preserving float key
            std::array<uint32_t, 2048u> h0{};
            std::array<uint32_t, 2048u> h1{};
            std::array<uint32_t, 1024u> h2{};
            for (size_t i = 0u; i < n; ++i) {
                const uint32_t k = static_cast<uint32_t>(entries[i] >> 32u);
                ++h0[k & 0x7FFu];
                ++h1[(k >> 11u) & 0x7FFu];
                ++h2[k >> 22u];
            }
            uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
            for (size_t b = 0u; b < 2048u; ++b) {
                const uint32_t c0 = h0[b]; h0[b] = s0; s0 += c0;
                const uint32_t c1 = h1[b]; h1[b] = s1; s1 += c1;
            }
            for (size_t b = 0u; b < 1024u; ++b) {
                const uint32_t c2 = h2[b]; h2[b] = s2; s2 += c2;
            }
            tmp.resize(n);
            for (size_t i = 0u; i < n; ++i) {
                const uint64_t e = entries[i];
                tmp[h0[static_cast<uint32_t>(e >> 32u) & 0x7FFu]++] = e;
            }
            for (size_t i = 0u; i < n; ++i) {
                const uint64_t e = tmp[i];
                entries[h1[(static_cast<uint32_t>(e >> 32u) >> 11u) & 0x7FFu]++] = e;
            }
            for (size_t i = 0u; i < n; ++i) {
                const uint64_t e = entries[i];
                tmp[h2[static_cast<uint32_t>(e >> 32u) >> 22u]++] = e;
            }
            sorted_ptr = tmp.data();
        }

        // Bin sorted samples into kNumKnots quantile bins
        std::array<double, kNumKnots> bin_x{};
        std::array<double, kNumKnots> bin_y{};
        std::array<double, kNumKnots> bin_w{};

#if defined(__AVX2__) && defined(__FMA__)
        const __m256d vone_d = _mm256_set1_pd(1.0);
#endif
        for (size_t k = 0u; k < kNumKnots; ++k) {
            const size_t lo = (k * n) / kNumKnots;
            const size_t hi = std::max(lo + 1u, ((k + 1u) * n) / kNumKnots);
            const size_t end = std::min(hi, n);
            double sx = 0.0, sy = 0.0;
            const double sw = static_cast<double>(end - lo);
            size_t i = lo;
#if defined(__AVX2__) && defined(__FMA__)
            __m256d vsx0 = _mm256_setzero_pd();
            __m256d vsx1 = _mm256_setzero_pd();
            __m256i vsy_i = vzero_i;
            for (; i + 8u <= end; i += 8u) {
                const __m256i e0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sorted_ptr + i));
                const __m256i e1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sorted_ptr + i + 4u));
                const __m256 f0  = _mm256_castsi256_ps(e0);
                const __m256 f1  = _mm256_castsi256_ps(e1);
                const __m256i keys = _mm256_castps_si256(_mm256_shuffle_ps(f0, f1, _MM_SHUFFLE(3, 1, 3, 1)));
                const __m256i lbls = _mm256_castps_si256(_mm256_shuffle_ps(f0, f1, _MM_SHUFFLE(2, 0, 2, 0)));
                const __m256i pos_m = _mm256_srai_epi32(keys, 31);
                const __m256i inv_f = _mm256_or_si256(_mm256_andnot_si256(pos_m, vall1), vsign_bit);
                const __m256 vx = _mm256_castsi256_ps(_mm256_xor_si256(keys, inv_f));
                vsx0 = _mm256_fmadd_pd(vone_d, _mm256_cvtps_pd(_mm256_castps256_ps128(vx)), vsx0);
                vsx1 = _mm256_fmadd_pd(vone_d, _mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1)), vsx1);
                vsy_i = _mm256_add_epi32(vsy_i, lbls);
            }
            const __m256d vsx = _mm256_add_pd(vsx0, vsx1);
            const __m128d s_lo = _mm256_castpd256_pd128(vsx);
            const __m128d s_hi = _mm256_extractf128_pd(vsx, 1);
            const __m128d s2   = _mm_add_pd(s_lo, s_hi);
            sx = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));

            const __m128i y4 = _mm_add_epi32(_mm256_castsi256_si128(vsy_i), _mm256_extracti128_si256(vsy_i, 1));
            const __m128i y2 = _mm_add_epi32(y4, _mm_srli_si128(y4, 8));
            const __m128i y1 = _mm_add_epi32(y2, _mm_srli_si128(y2, 4));
            sy = static_cast<double>(_mm_cvtsi128_si32(y1));
#endif
            for (; i < end; ++i) {
                const uint64_t e = sorted_ptr[i];
                sx += static_cast<double>(order_key_to_float(static_cast<uint32_t>(e >> 32u)));
                sy += static_cast<double>(e & 1ULL);
            }
            bin_x[k] = (sw > 0.0)
                ? (sx / sw)
                : static_cast<double>(order_key_to_float(static_cast<uint32_t>(sorted_ptr[std::min(lo, n - 1u)] >> 32u)));
            bin_y[k] = sy;
            bin_w[k] = sw;
        }

        // PAVA over the 64 bins
        struct PavaRun {
            size_t start;
            size_t end;
            double sum_y;
            double weight;
            double avg() const noexcept { return weight > 0.0 ? sum_y / weight : 0.0; }
        };
        std::vector<PavaRun> stack;
        stack.reserve(kNumKnots);
        for (size_t k = 0u; k < kNumKnots; ++k) {
            stack.push_back(PavaRun{k, k + 1u, bin_y[k], bin_w[k]});
            while (stack.size() >= 2u) {
                auto& prev = stack[stack.size() - 2u];
                auto& curr = stack[stack.size() - 1u];
                if (prev.avg() > curr.avg()) {
                    prev.end = curr.end;
                    prev.sum_y += curr.sum_y;
                    prev.weight += curr.weight;
                    stack.pop_back();
                } else {
                    break;
                }
            }
        }

        for (const auto& run : stack) {
            const float val = std::clamp(static_cast<float>(run.avg()), 0.0f, 1.0f);
            for (size_t k = run.start; k < run.end; ++k) {
                x_knots[k] = static_cast<float>(bin_x[k]);
                y_knots[k] = val;
            }
        }
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 vzero_f = _mm256_setzero_ps();
        const __m256 vone_f  = _mm256_set1_ps(1.0f);
        for (size_t k = 0u; k < kNumKnots; k += 8u) {
            const __m256 vy = _mm256_loadu_ps(y_knots.data() + k);
            _mm256_storeu_ps(y_knots.data() + k, _mm256_min_ps(vone_f, _mm256_max_ps(vzero_f, vy)));
        }
#endif
        // Enforce strict non-decreasing x and y invariants
        for (size_t k = 1u; k < kNumKnots; ++k) {
            if (x_knots[k] < x_knots[k - 1u]) x_knots[k] = x_knots[k - 1u];
            if (y_knots[k] < y_knots[k - 1u]) y_knots[k] = y_knots[k - 1u];
        }
        fitted = true;
    }

    float evaluate(float raw_score) const noexcept {
        if (!fitted) return 1.0f / (1.0f + std::exp(-raw_score));
        if (raw_score <= x_knots[0]) return y_knots[0];
        if (raw_score >= x_knots[kNumKnots - 1u]) return y_knots[kNumKnots - 1u];
        // Binary search in 64 knots
        auto it = std::upper_bound(x_knots.begin(), x_knots.end(), raw_score);
        size_t hi = static_cast<size_t>(it - x_knots.begin());
        if (hi == 0u) return y_knots[0];
        const size_t lo = hi - 1u;
        const float dx = x_knots[hi] - x_knots[lo];
        if (dx <= 1e-12f) return y_knots[hi];
        const float t = (raw_score - x_knots[lo]) / dx;
        return std::clamp(y_knots[lo] + t * (y_knots[hi] - y_knots[lo]), 0.0f, 1.0f);
    }
};

} // namespace calib

struct RerankCandidate {
    uint32_t token_id = 0u;
    float base_logit = 0.0f;
    float reranked_logit = 0.0f;
    float calibrated_prob = 0.0f;
};

class IsotonicCalibMap {
public:
    static constexpr size_t kShortlistDim = 32u;
    static constexpr int32_t kQ20Scale = 1 << 20; // 1,048,576
    static constexpr float kInvQ20Scale = 1.0f / static_cast<float>(kQ20Scale);

    calib::Map map;

    void fit(const std::vector<float>& raw_scores, const std::vector<uint8_t>& labels) {
        map.fit(raw_scores, labels);
    }

    float calibrate(float raw_score) const noexcept {
        return map.evaluate(raw_score);
    }

    static double compute_ece(
        const std::vector<float>& probs,
        const std::vector<uint8_t>& labels,
        size_t num_bins = 15u) noexcept
    {
        const size_t n = std::min(probs.size(), labels.size());
        if (n == 0u || num_bins == 0u) return 0.0;
        std::vector<double> bin_conf(num_bins, 0.0);
        std::vector<double> bin_acc(num_bins, 0.0);
        std::vector<size_t> bin_cnt(num_bins, 0u);
        for (size_t i = 0u; i < n; ++i) {
            const float p = std::clamp(probs[i], 0.0f, 1.0f);
            size_t b = static_cast<size_t>(p * static_cast<float>(num_bins));
            if (b >= num_bins) b = num_bins - 1u;
            bin_conf[b] += static_cast<double>(p);
            bin_acc[b] += static_cast<double>(labels[i] ? 1.0 : 0.0);
            bin_cnt[b] += 1u;
        }
        double ece = 0.0;
        for (size_t b = 0u; b < num_bins; ++b) {
            if (bin_cnt[b] > 0u) {
                const double w = static_cast<double>(bin_cnt[b]) / static_cast<double>(n);
                const double avg_c = bin_conf[b] / static_cast<double>(bin_cnt[b]);
                const double avg_a = bin_acc[b] / static_cast<double>(bin_cnt[b]);
                ece += w * std::abs(avg_a - avg_c);
            }
        }
        return ece;
    }

    // 32-dim bottleneck dot product (AVX2 4-register FMA + canonical hsum256_ps)
    static float dot32_avx2(const float* __restrict a, const float* __restrict b) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 a0 = _mm256_loadu_ps(a +  0u);
        const __m256 a1 = _mm256_loadu_ps(a +  8u);
        const __m256 a2 = _mm256_loadu_ps(a + 16u);
        const __m256 a3 = _mm256_loadu_ps(a + 24u);
        const __m256 b0 = _mm256_loadu_ps(b +  0u);
        const __m256 b1 = _mm256_loadu_ps(b +  8u);
        const __m256 b2 = _mm256_loadu_ps(b + 16u);
        const __m256 b3 = _mm256_loadu_ps(b + 24u);
        __m256 s0 = _mm256_mul_ps(a0, b0);
        __m256 s1 = _mm256_mul_ps(a1, b1);
        s0 = _mm256_fmadd_ps(a2, b2, s0);
        s1 = _mm256_fmadd_ps(a3, b3, s1);
        return spectral::kernels::hsum256_ps(_mm256_add_ps(s0, s1));
#else
        float sum = 0.0f;
        for (size_t i = 0u; i < kShortlistDim; ++i) sum += a[i] * b[i];
        return sum;
#endif
    }

    // 32-dim shortlist bottleneck top-k reranker with Q20 fixed-point logit bias
    std::vector<RerankCandidate> rerank_shortlist_topk(
        const float query_32[kShortlistDim],
        const std::vector<uint32_t>& candidate_ids,
        const std::vector<float>& base_logits,
        const std::vector<std::array<float, kShortlistDim>>& candidate_vecs,
        const std::vector<int32_t>& bias_q20,
        size_t top_k) const
    {
        const size_t n = std::min({candidate_ids.size(), base_logits.size(), candidate_vecs.size()});
        std::vector<RerankCandidate> out;
        out.reserve(n);
        for (size_t i = 0u; i < n; ++i) {
            const float bottleneck_score = dot32_avx2(query_32, candidate_vecs[i].data());
            const float q20_bias = (i < bias_q20.size())
                ? (static_cast<float>(bias_q20[i]) * kInvQ20Scale)
                : 0.0f;
            const float combined = base_logits[i] + bottleneck_score + q20_bias;
            out.push_back(RerankCandidate{
                candidate_ids[i],
                base_logits[i],
                combined,
                calibrate(combined)
            });
        }
        const size_t k = std::min(top_k, out.size());
        std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(k), out.end(),
            [](const RerankCandidate& a, const RerankCandidate& b) {
                if (a.reranked_logit != b.reranked_logit) return a.reranked_logit > b.reranked_logit;
                return a.token_id < b.token_id; // deterministic tie-break
            });
        out.resize(k);
        return out;
    }
};

// ============================================================================
// 3. Two-Level Factorized Head (FactorizedHeadV1)
//    B = 32 coarse buckets: P(tok) = P(b) * P(tok | b)
//    Ascending-address 64B-aligned expert bank dispatch
// ============================================================================

struct alignas(64) AlignedBucketBank {
    uint32_t bucket_id = 0u;
    uint32_t dim = 0u;
    std::vector<uint32_t> token_ids;
    // 64B-aligned flattened row-major weights [num_tokens x stride_floats]
    std::vector<float> weights;
    std::vector<float> biases;
    uint32_t stride = 0u; // padded to multiple of 16 floats (64 bytes)

    void init(uint32_t id, uint32_t d, const std::vector<uint32_t>& toks) {
        bucket_id = id;
        dim = d;
        stride = (d + 15u) & ~15u;
        token_ids = toks;
        weights.assign(static_cast<size_t>(toks.size()) * stride, 0.0f);
        biases.assign(toks.size(), 0.0f);
    }

    void set_token_weights(size_t local_idx, const float* w, float bias) noexcept {
        if (local_idx >= token_ids.size() || !w) return;
        std::memcpy(weights.data() + local_idx * stride, w, dim * sizeof(float));
        biases[local_idx] = bias;
    }
};

struct FactorizedTokenProb {
    uint32_t token_id = 0u;
    uint32_t bucket_id = 0u;
    float bucket_prob = 0.0f;
    float cond_prob = 0.0f;
    float joint_prob = 0.0f; // P(b) * P(tok | b)
};

class FactorizedHeadV1 {
public:
    static constexpr size_t kNumBuckets = 32u;

    void init(uint32_t dim, const std::array<std::vector<uint32_t>, kNumBuckets>& bucket_tokens) {
        dim_ = dim;
        stride_ = (dim + 15u) & ~15u;
        coarse_weights_.assign(kNumBuckets * stride_, 0.0f);
        coarse_biases_.fill(0.0f);
        for (size_t b = 0u; b < kNumBuckets; ++b) {
            banks_[b].init(static_cast<uint32_t>(b), dim, bucket_tokens[b]);
        }
    }

    void set_coarse_bucket(size_t b, const float* w, float bias) noexcept {
        if (b >= kNumBuckets || !w) return;
        std::memcpy(coarse_weights_.data() + b * stride_, w, dim_ * sizeof(float));
        coarse_biases_[b] = bias;
    }

    AlignedBucketBank& bank(size_t b) noexcept { return banks_[b]; }
    const AlignedBucketBank& bank(size_t b) const noexcept { return banks_[b]; }

    // Evaluate top-k_buckets coarse buckets in strictly ascending bank address order
    std::vector<FactorizedTokenProb> forward(
        const float* __restrict h,
        size_t top_k_buckets = 4u,
        std::vector<uint32_t>* out_dispatch_order = nullptr) const
    {
        if (!h || dim_ == 0u) return {};

        // Step 1: Coarse bucket logits & softmax P(b)
        std::array<float, kNumBuckets> b_logits{};
        float max_bl = -std::numeric_limits<float>::infinity();
        for (size_t b = 0u; b < kNumBuckets; ++b) {
            const float s = dot_avx2(h, coarse_weights_.data() + b * stride_, dim_) + coarse_biases_[b];
            b_logits[b] = s;
            if (s > max_bl) max_bl = s;
        }
        std::array<float, kNumBuckets> b_probs{};
        float sum_exp = 0.0f;
        for (size_t b = 0u; b < kNumBuckets; ++b) {
            b_probs[b] = std::exp(b_logits[b] - max_bl);
            sum_exp += b_probs[b];
        }
        const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        for (size_t b = 0u; b < kNumBuckets; ++b) b_probs[b] *= inv_sum;

        // Step 2: Select top_k_buckets by P(b), then sort in ASCENDING bank address order
        std::array<uint32_t, kNumBuckets> idx{};
        std::iota(idx.begin(), idx.end(), 0u);
        const size_t kb = std::min(top_k_buckets, kNumBuckets);
        std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(kb), idx.end(),
            [&](uint32_t a, uint32_t c) { return b_probs[a] > b_probs[c]; });

        std::vector<uint32_t> active(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(kb));
        // Ascending memory address order for sequential hardware prefetching
        std::sort(active.begin(), active.end(), [&](uint32_t a, uint32_t c) {
            return reinterpret_cast<uintptr_t>(&banks_[a]) < reinterpret_cast<uintptr_t>(&banks_[c]);
        });
        if (out_dispatch_order) *out_dispatch_order = active;

        // Step 3: Evaluate fine token probabilities P(tok | b) and P(tok) = P(b) * P(tok | b)
        std::vector<FactorizedTokenProb> results;
        for (uint32_t b : active) {
            const auto& bk = banks_[b];
            const size_t nt = bk.token_ids.size();
            if (nt == 0u) continue;
            std::vector<float> t_logits(nt);
            float max_tl = -std::numeric_limits<float>::infinity();
            for (size_t i = 0u; i < nt; ++i) {
                const float s = dot_avx2(h, bk.weights.data() + i * bk.stride, dim_) + bk.biases[i];
                t_logits[i] = s;
                if (s > max_tl) max_tl = s;
            }
            float t_sum = 0.0f;
            for (size_t i = 0u; i < nt; ++i) {
                t_logits[i] = std::exp(t_logits[i] - max_tl);
                t_sum += t_logits[i];
            }
            const float inv_ts = (t_sum > 0.0f) ? (1.0f / t_sum) : 0.0f;
            const float pb = b_probs[b];
            for (size_t i = 0u; i < nt; ++i) {
                const float pt_given_b = t_logits[i] * inv_ts;
                results.push_back(FactorizedTokenProb{
                    bk.token_ids[i], b, pb, pt_given_b, pb * pt_given_b
                });
            }
        }
        std::sort(results.begin(), results.end(), [](const auto& a, const auto& b) {
            if (a.joint_prob != b.joint_prob) return a.joint_prob > b.joint_prob;
            return a.token_id < b.token_id;
        });
        return results;
    }

private:
    static float dot_avx2(const float* __restrict a, const float* __restrict b, uint32_t n) noexcept {
        float acc = 0.0f;
        uint32_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 v0 = _mm256_setzero_ps();
        __m256 v1 = _mm256_setzero_ps();
        for (; i + 16u <= n; i += 16u) {
            v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), v0);
            v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), v1);
        }
        for (; i + 8u <= n; i += 8u) {
            v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), v0);
        }
        acc = spectral::kernels::hsum256_ps(_mm256_add_ps(v0, v1));
#endif
        for (; i < n; ++i) acc += a[i] * b[i];
        return acc;
    }

    uint32_t dim_ = 0u;
    uint32_t stride_ = 0u;
    std::vector<float> coarse_weights_;
    std::array<float, kNumBuckets> coarse_biases_{};
    alignas(64) std::array<AlignedBucketBank, kNumBuckets> banks_{};
};

// ============================================================================
// 4. Low-Rank Bilinear Mahalanobis Metric (MetricFormV1)
//    G = 2^(2s) I + L^T L  (L int8, r <= 16)
//    Exact 128-bit integer Newton sqrt cosine (mf_score_ppm)
// ============================================================================

inline uint64_t isqrt128(__uint128_t n) noexcept {
    if (n == 0u) return 0u;
    // Initial bit-length estimate
    unsigned bits = 0u;
    __uint128_t tmp = n;
    while (tmp > 0u) { tmp >>= 1u; ++bits; }
    __uint128_t x = static_cast<__uint128_t>(1u) << ((bits + 1u) >> 1u);
    while (true) {
        __uint128_t y = (x + n / x) >> 1u;
        if (y >= x) break;
        x = y;
    }
    while ((x + 1u) * (x + 1u) <= n) ++x;
    while (x * x > n) --x;
    return static_cast<uint64_t>(x);
}

class MetricFormV1 {
public:
    static constexpr size_t kMaxRank = 16u;

    void init(size_t dim, size_t rank, uint8_t shift_s) {
        dim_ = dim;
        rank_ = std::min(rank, kMaxRank);
        shift_s_ = std::min<uint8_t>(shift_s, 15u);
        L_.assign(rank_ * dim_, 0);
    }

    void set_factor_row(size_t r, const int8_t* row_data) noexcept {
        if (r >= rank_ || !row_data) return;
        std::memcpy(L_.data() + r * dim_, row_data, dim_);
    }

    // Exact __int128 bilinear form: x^T G y = 2^(2s) (x^T y) + (L x)^T (L y)
    __int128 bilinear_exact(const int16_t* x, const int16_t* y) const noexcept {
        if (!x || !y || dim_ == 0u) return 0;
        __int128 dot_xy = 0;
        for (size_t j = 0u; j < dim_; ++j) {
            dot_xy += static_cast<__int128>(x[j]) * static_cast<__int128>(y[j]);
        }
        __int128 res = dot_xy << (2u * shift_s_);
        for (size_t r = 0u; r < rank_; ++r) {
            const int8_t* Lr = L_.data() + r * dim_;
            __int128 lx = 0;
            __int128 ly = 0;
            for (size_t j = 0u; j < dim_; ++j) {
                const __int128 w = static_cast<__int128>(Lr[j]);
                lx += w * static_cast<__int128>(x[j]);
                ly += w * static_cast<__int128>(y[j]);
            }
            res += lx * ly;
        }
        return res;
    }

    // Exact 128-bit integer Newton sqrt cosine similarity in parts-per-million [-1000000, 1000000]
    int32_t mf_score_ppm(const int16_t* x, const int16_t* y) const noexcept {
        const __int128 num = bilinear_exact(x, y);
        const __int128 nx = bilinear_exact(x, x);
        const __int128 ny = bilinear_exact(y, y);
        if (nx <= 0 || ny <= 0) return 0;
        const __uint128_t prod = static_cast<__uint128_t>(nx) * static_cast<__uint128_t>(ny);
        const uint64_t denom = isqrt128(prod);
        if (denom == 0u) return 0;
        const bool neg = (num < 0);
        const __uint128_t abs_num = static_cast<__uint128_t>(neg ? -num : num);
        const __uint128_t scaled = (abs_num * static_cast<__uint128_t>(1000000u)) / static_cast<__uint128_t>(denom);
        const int32_t clamped = static_cast<int32_t>(std::min<__uint128_t>(scaled, 1000000u));
        return neg ? -clamped : clamped;
    }

    size_t dim() const noexcept { return dim_; }
    size_t rank() const noexcept { return rank_; }
    uint8_t shift_s() const noexcept { return shift_s_; }

private:
    size_t dim_ = 0u;
    size_t rank_ = 0u;
    uint8_t shift_s_ = 0u;
    std::vector<int8_t> L_;
};

// ============================================================================
// 5. Holographic FHRR Lag-Binding + Locked <= 106,920 B 4096-Slot 4-Hop
//    L2 Relational Cache (MixBindCache)
// ============================================================================

struct RelationalSlot {
    uint64_t key_hash;      // 8B: FNV/splitmix binding of (entity, relation)
    uint32_t target_entity; // 4B
    uint32_t relation_id;   // 4B
    int32_t  weight_q16;    // 4B: Q16.16 confidence/weight
    uint16_t hop_mask;      // 2B: bitmask of observed hop depths
    uint16_t age_epoch;     // 2B: recency epoch
};
static_assert(sizeof(RelationalSlot) == 24u, "RelationalSlot must be 24 bytes");

struct alignas(64) MixBindCache {
    static constexpr size_t kNumSlots = 4096u;
    static constexpr size_t kSlotMask = kNumSlots - 1u;
    static constexpr size_t kNumLags = 8u;
    static constexpr size_t kFhrrDim = 32u;
    static constexpr size_t kMaxBudgetBytes = 106920u;

    // 4096 * 24 B = 98,304 B
    std::array<RelationalSlot, kNumSlots> slots{};
    // 8-lag FHRR holographic phase traces: 8 * 32 * 4 B = 1,024 B
    std::array<std::array<float, kFhrrDim>, kNumLags> lag_traces{};
    // 8 deterministic lag-binding phase keys: 8 * 32 * 4 B = 1,024 B
    std::array<std::array<float, kFhrrDim>, kNumLags> lag_keys{};
    // Lag recency weights: 32 B
    std::array<float, kNumLags> lag_weights{1.0f, 0.75f, 0.56f, 0.42f, 0.31f, 0.23f, 0.17f, 0.12f};
    uint32_t write_cursor = 0u;
    uint16_t current_epoch = 1u;
    uint16_t reserved_pad = 0u;

    void reset() noexcept {
        slots.fill(RelationalSlot{0u, 0u, 0u, 0, 0u, 0u});
        for (size_t l = 0u; l < kNumLags; ++l) {
            lag_traces[l].fill(0.0f);
            for (size_t d = 0u; d < kFhrrDim; ++d) {
                // Deterministic golden-ratio phase key per (lag, dim)
                const uint64_t h = splitmix64((static_cast<uint64_t>(l + 1u) << 32u) ^ static_cast<uint64_t>(d + 1u));
                const float u = static_cast<float>(h & 0xFFFFFFu) / static_cast<float>(0x1000000u);
                lag_keys[l][d] = u * 6.283185307179586f;
            }
        }
        write_cursor = 0u;
        current_epoch = 1u;
    }

    static inline uint64_t splitmix64(uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31u);
    }

    static inline uint64_t bind_key(uint32_t entity, uint32_t relation) noexcept {
        uint64_t k = splitmix64((static_cast<uint64_t>(entity) << 32u) | static_cast<uint64_t>(relation));
        return (k == 0u) ? 1u : k;
    }

    // Generate deterministic FHRR phase vector for an entity/token ID
    static void entity_phase(uint32_t id, std::array<float, kFhrrDim>& out) noexcept {
        for (size_t d = 0u; d < kFhrrDim; ++d) {
            const uint64_t h = splitmix64((static_cast<uint64_t>(id) * 0x9E3779B1ULL) ^ static_cast<uint64_t>(d));
            const float u = static_cast<float>(h & 0xFFFFFFu) / static_cast<float>(0x1000000u);
            out[d] = u * 6.283185307179586f;
        }
    }

    // Push a newly observed entity/token into the 8-lag FHRR ring
    void observe_lag_entity(uint32_t entity_id) noexcept {
        // Shift lags 7 <- 6 <- ... <- 0
        for (size_t l = kNumLags - 1u; l > 0u; --l) {
            lag_traces[l] = lag_traces[l - 1u];
        }
        std::array<float, kFhrrDim> ph{};
        entity_phase(entity_id, ph);
        // Bind with lag-0 phase key (circular phase addition)
        for (size_t d = 0u; d < kFhrrDim; ++d) {
            lag_traces[0][d] = ph[d] + lag_keys[0][d];
        }
        ++write_cursor;
    }

    // Score a candidate entity against the 8-lag FHRR recency buffer
    float fhrr_recency_score(uint32_t candidate_id) const noexcept {
        std::array<float, kFhrrDim> ph{};
        entity_phase(candidate_id, ph);
        float total = 0.0f;
        for (size_t l = 0u; l < kNumLags; ++l) {
            float cos_sum = 0.0f;
            for (size_t d = 0u; d < kFhrrDim; ++d) {
                const float unbound = lag_traces[l][d] - lag_keys[0][d];
                cos_sum += std::cos(unbound - ph[d]);
            }
            total += lag_weights[l] * (cos_sum / static_cast<float>(kFhrrDim));
        }
        return total;
    }

    // Insert (entity, relation) -> target into 4096-slot open-addressed L2 cache
    bool insert_relation(uint32_t entity, uint32_t relation, uint32_t target, int32_t weight_q16, uint16_t hop_depth = 1u) noexcept {
        const uint64_t kh = bind_key(entity, relation);
        size_t idx = static_cast<size_t>(kh & kSlotMask);
        for (size_t probe = 0u; probe < 16u; ++probe) {
            auto& s = slots[(idx + probe) & kSlotMask];
            if (s.key_hash == 0u || s.key_hash == kh) {
                s.key_hash = kh;
                s.target_entity = target;
                s.relation_id = relation;
                s.weight_q16 = weight_q16;
                s.hop_mask |= static_cast<uint16_t>(1u << std::min<uint16_t>(hop_depth, 15u));
                s.age_epoch = current_epoch;
                return true;
            }
        }
        // Evict oldest slot in 16-slot probe window
        size_t victim = idx;
        uint16_t min_age = slots[idx].age_epoch;
        for (size_t probe = 1u; probe < 16u; ++probe) {
            const size_t pos = (idx + probe) & kSlotMask;
            if (slots[pos].age_epoch < min_age) {
                min_age = slots[pos].age_epoch;
                victim = pos;
            }
        }
        slots[victim] = RelationalSlot{kh, target, relation, weight_q16, static_cast<uint16_t>(1u << std::min<uint16_t>(hop_depth, 15u)), current_epoch};
        return true;
    }

    const RelationalSlot* lookup_relation(uint32_t entity, uint32_t relation) const noexcept {
        const uint64_t kh = bind_key(entity, relation);
        size_t idx = static_cast<size_t>(kh & kSlotMask);
        for (size_t probe = 0u; probe < 16u; ++probe) {
            const auto& s = slots[(idx + probe) & kSlotMask];
            if (s.key_hash == 0u) return nullptr;
            if (s.key_hash == kh && s.relation_id == relation) return &s;
        }
        return nullptr;
    }

    // 4-hop entity-relation traversal in L2 cache
    struct HopResult {
        bool found = false;
        uint32_t final_entity = 0u;
        uint32_t hops_completed = 0u;
        int64_t path_weight_q16 = 0;
    };

    HopResult query_4hop(uint32_t start_entity, const uint32_t* rel_chain, size_t num_hops) const noexcept {
        HopResult res{};
        if (!rel_chain || num_hops == 0u || num_hops > 4u) return res;
        uint32_t cur = start_entity;
        int64_t acc_w = 1 << 16; // 1.0 in Q16.16
        for (size_t h = 0u; h < num_hops; ++h) {
            const auto* slot = lookup_relation(cur, rel_chain[h]);
            if (!slot) return res;
            cur = slot->target_entity;
            acc_w = (acc_w * static_cast<int64_t>(slot->weight_q16)) >> 16;
            res.hops_completed = static_cast<uint32_t>(h + 1u);
        }
        res.found = true;
        res.final_entity = cur;
        res.path_weight_q16 = acc_w;
        return res;
    }
};

static_assert(sizeof(MixBindCache) <= MixBindCache::kMaxBudgetBytes,
              "MixBindCache must fit strictly within locked 104 KB L2 budget (<= 106,920 B)");

// ============================================================================
// 6. Corpus Evidence + knn_lm + 4 KB Prompt Copy-Prior +
//    Deterministic field_band_partition & gen_stop (TailShape / TailWhole)
// ============================================================================

struct KnnEntry {
    uint32_t token_id = 0u;
    uint32_t corpus_support = 1u;
    std::vector<float> key;
};

class CorpusEvidenceKnnLm {
public:
    void add_entry(uint32_t token_id, std::vector<float> key, uint32_t corpus_support = 1u) {
        entries_.push_back(KnnEntry{token_id, corpus_support, std::move(key)});
    }

    // Compute kNN-LM probability for target_token and interpolate: (1-lambda)*p_lm + lambda*p_knn
    float interpolate_prob(
        const float* query,
        size_t dim,
        uint32_t target_token,
        float p_lm,
        size_t k = 8u,
        float temperature = 1.0f,
        float lambda = 0.25f) const
    {
        if (!query || dim == 0u || entries_.empty()) return p_lm;
        struct DistTok {
            float dist2;
            uint32_t token_id;
            uint32_t support;
        };
        std::vector<DistTok> ds;
        ds.reserve(entries_.size());
        for (const auto& e : entries_) {
            if (e.key.size() != dim) continue;
            float d2 = 0.0f;
            for (size_t j = 0u; j < dim; ++j) {
                const float diff = query[j] - e.key[j];
                d2 += diff * diff;
            }
            ds.push_back(DistTok{d2, e.token_id, e.corpus_support});
        }
        if (ds.empty()) return p_lm;
        const size_t kk = std::min(k, ds.size());
        std::partial_sort(ds.begin(), ds.begin() + static_cast<std::ptrdiff_t>(kk), ds.end(),
            [](const DistTok& a, const DistTok& b) { return a.dist2 < b.dist2; });

        const float inv_t = (temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;
        float min_d2 = ds[0].dist2;
        float sum_w = 0.0f;
        float target_w = 0.0f;
        for (size_t i = 0u; i < kk; ++i) {
            const float w = std::exp(-(ds[i].dist2 - min_d2) * inv_t)
                          * (1.0f + std::log1p(static_cast<float>(ds[i].support)));
            sum_w += w;
            if (ds[i].token_id == target_token) target_w += w;
        }
        const float p_knn = (sum_w > 0.0f) ? (target_w / sum_w) : 0.0f;
        return (1.0f - lambda) * p_lm + lambda * p_knn;
    }

private:
    std::vector<KnnEntry> entries_;
};

// Strictly <= 4096 B Prompt Copy-Prior
struct PromptCopyPrior4KB {
    static constexpr size_t kTableSize = 512u; // 512 * 8 B = 4096 B
    static constexpr size_t kMask = kTableSize - 1u;

    struct Entry {
        uint32_t token_id;
        uint16_t count;
        uint16_t last_pos;
    };
    std::array<Entry, kTableSize> table{};

    void clear() noexcept {
        table.fill(Entry{0xFFFFFFFFu, 0u, 0u});
    }

    void ingest_prompt(const uint32_t* tokens, size_t len) noexcept {
        clear();
        if (!tokens) return;
        for (size_t pos = 0u; pos < len; ++pos) {
            const uint32_t tok = tokens[pos];
            size_t idx = (static_cast<size_t>(tok) * 2654435761u) & kMask;
            for (size_t p = 0u; p < 8u; ++p) {
                auto& e = table[(idx + p) & kMask];
                if (e.token_id == 0xFFFFFFFFu || e.token_id == tok) {
                    e.token_id = tok;
                    if (e.count < 65535u) ++e.count;
                    e.last_pos = static_cast<uint16_t>(pos & 0xFFFFu);
                    break;
                }
            }
        }
    }

    float copy_logit_bias(uint32_t token_id, uint16_t current_pos, float alpha = 0.5f) const noexcept {
        size_t idx = (static_cast<size_t>(token_id) * 2654435761u) & kMask;
        for (size_t p = 0u; p < 8u; ++p) {
            const auto& e = table[(idx + p) & kMask];
            if (e.token_id == 0xFFFFFFFFu) return 0.0f;
            if (e.token_id == token_id && e.count > 0u) {
                const uint16_t dist = static_cast<uint16_t>(current_pos - e.last_pos);
                const float recency = 1.0f / (1.0f + 0.05f * static_cast<float>(dist));
                return alpha * (1.0f + std::log1p(static_cast<float>(e.count))) * recency;
            }
        }
        return 0.0f;
    }
};
static_assert(sizeof(PromptCopyPrior4KB) <= 4096u, "PromptCopyPrior4KB must fit in <= 4096 bytes");

// Deterministic field_band_partition
struct FieldBandPartition {
    std::vector<uint32_t> core_indices;  // cumulative mass <= 50%
    std::vector<uint32_t> mid_indices;   // cumulative mass in (50%, 90%]
    std::vector<uint32_t> tail_indices;  // cumulative mass in (90%, 99%]
    std::vector<uint32_t> noise_indices; // cumulative mass > 99%
};

inline FieldBandPartition field_band_partition(const float* probs, size_t n) {
    FieldBandPartition out;
    if (!probs || n == 0u) return out;
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (probs[a] != probs[b]) return probs[a] > probs[b];
        return a < b; // strictly deterministic tie-break
    });
    double cum = 0.0;
    for (uint32_t idx : order) {
        const double p = std::max(0.0, static_cast<double>(probs[idx]));
        if (cum < 0.50 || out.core_indices.empty()) {
            out.core_indices.push_back(idx);
        } else if (cum < 0.90) {
            out.mid_indices.push_back(idx);
        } else if (cum < 0.99) {
            out.tail_indices.push_back(idx);
        } else {
            out.noise_indices.push_back(idx);
        }
        cum += p;
    }
    return out;
}

// Deterministic gen_stop (TailShape / TailWhole)
enum class TailShape : uint8_t {
    Sharp = 0,
    Flat = 1,
    HeavyTail = 2,
    Degenerate = 3,
    Repetitive = 4
};

struct TailWhole {
    float top1_prob = 0.0f;
    float top1_top2_margin = 0.0f;
    float tail_mass = 0.0f; // mass outside top-8
    float entropy_nats = 0.0f;
    uint32_t repeat_streak = 0u;
    TailShape shape = TailShape::Sharp;
};

struct GenStopDecision {
    bool should_stop = false;
    TailWhole tail{};
    const char* reason = "continue";
};

inline GenStopDecision gen_stop(
    const float* probs,
    size_t vocab_size,
    uint32_t eos_token_id,
    const std::vector<uint32_t>& recent_tokens,
    float eos_stop_threshold = 0.85f,
    uint32_t max_repeat_streak = 4u) noexcept
{
    GenStopDecision dec{};
    if (!probs || vocab_size == 0u) {
        dec.should_stop = true;
        dec.tail.shape = TailShape::Degenerate;
        dec.reason = "empty_distribution";
        return dec;
    }

    float top1 = 0.0f, top2 = 0.0f;
    std::array<float, 8> top8{};
    top8.fill(0.0f);
    double ent = 0.0;
    double sum_p = 0.0;

    for (size_t i = 0u; i < vocab_size; ++i) {
        const float p = probs[i];
        if (!std::isfinite(p) || p < 0.0f) {
            dec.should_stop = true;
            dec.tail.shape = TailShape::Degenerate;
            dec.reason = "non_finite_prob";
            return dec;
        }
        sum_p += static_cast<double>(p);
        if (p > 1e-12f) ent -= static_cast<double>(p) * std::log(static_cast<double>(p));
        if (p > top1) {
            top2 = top1;
            top1 = p;
        } else if (p > top2) {
            top2 = p;
        }
        // Maintain top-8
        if (p > top8[7]) {
            top8[7] = p;
            for (size_t k = 7u; k > 0u && top8[k] > top8[k - 1u]; --k) {
                std::swap(top8[k], top8[k - 1u]);
            }
        }
    }

    float top8_sum = 0.0f;
    for (float v : top8) top8_sum += v;

    uint32_t streak = 0u;
    if (recent_tokens.size() >= 2u) {
        const uint32_t last = recent_tokens.back();
        for (size_t i = recent_tokens.size(); i > 0u; --i) {
            if (recent_tokens[i - 1u] == last) ++streak;
            else break;
        }
    }

    dec.tail.top1_prob = top1;
    dec.tail.top1_top2_margin = top1 - top2;
    dec.tail.tail_mass = std::max(0.0f, static_cast<float>(sum_p) - top8_sum);
    dec.tail.entropy_nats = static_cast<float>(ent);
    dec.tail.repeat_streak = streak;

    if (streak >= max_repeat_streak) {
        dec.tail.shape = TailShape::Repetitive;
        dec.should_stop = true;
        dec.reason = "repetition_loop";
        return dec;
    }
    if (eos_token_id < vocab_size && probs[eos_token_id] >= eos_stop_threshold) {
        dec.tail.shape = TailShape::Sharp;
        dec.should_stop = true;
        dec.reason = "eos_threshold";
        return dec;
    }
    if (top1 >= 0.70f) {
        dec.tail.shape = TailShape::Sharp;
    } else if (dec.tail.tail_mass >= 0.35f) {
        dec.tail.shape = TailShape::HeavyTail;
    } else {
        dec.tail.shape = TailShape::Flat;
    }
    return dec;
}

} // namespace spectral::runtime

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
