#pragma once
// Spectral-Stream-CPP v4.0 / v12.0: LittleBit-2 / NanoQuant Sub-1-Bit Low-Rank Binary Factorization
// Upgraded with:
//   1. Legacy v1 LittleBit2Matrix API (backward-compatible)
//   2. Frontier Physics & Distributed Info-Theory LittleBit-2 (`LittleBit2JointItqOp`, wire magic "LB2J" v2/v3):
//      - WoodburyWhitener with Marchenko-Pastur shrinkage (lambda >= 0.05) when X_cal is supplied
//      - Thin SVD via `spectral::ops::detail::fast_thin_svd_f64`
//      - Joint Orthogonal Procrustes (`Joint-ITQ`, 10-12 iters) on Z = [A; B] (zero inference overhead)
//      - Multi-Scale `Dual-SVID` (FP16 row scales h[M], col scales l[N], latent scales g[r], 1-bit uint32_t U_b/V_b)
//      - 2-Stage Residual Compensation Path (r2 = max(2, r/4) when budget allows and r >= 8)
//      - Zero-Alloc 4-accumulator AVX2 Bit-Packed GEMV (< 1e-5 parity vs scalar) + CRC32C wire receipt

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <random>
#include <vector>

#include "../aligned_arena.hpp"
#include "../io/sstr_container.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/avx2_lut_gemm.hpp"
#include "../kernels/ccx_threadpool.hpp"
#include "../ops/spectral_linear_op.hpp"

namespace spectral::compression {

struct LittleBit2Matrix {
    size_t rows = 0;
    size_t cols = 0;
    size_t rank = 0;
    size_t words_per_row = 0;

    AlignedVec<uint64_t> U_bits;
    AlignedVec<uint64_t> V_bits;

    AlignedVec<float> row_scale;
    AlignedVec<float> col_scale;
    AlignedVec<float> sigma;

    size_t serialized_nbytes() const noexcept {
        return 32
             + U_bits.size() * sizeof(uint64_t)
             + V_bits.size() * sizeof(uint64_t)
             + (row_scale.size() + col_scale.size() + sigma.size()) * sizeof(uint16_t);
    }
};

// Branchless 3-instruction AVX2 helper: delegates to Tier-0 bitmask8_to_sign_xor
inline __m256 byte_to_signmask_avx2(uint8_t byte) noexcept {
    return kernels::bitmask8_to_sign_xor(byte);
}

inline LittleBit2Matrix factorize_littlebit2(
    const float* W, size_t rows, size_t cols, size_t rank, int alt_iters = 4
) {
    rank = ((rank + 63) / 64) * 64;
    LittleBit2Matrix out;
    out.rows = rows; out.cols = cols; out.rank = rank; out.words_per_row = rank / 64;
    out.U_bits.assign(rows * out.words_per_row, 0ULL);
    out.V_bits.assign(cols * out.words_per_row, 0ULL);
    out.row_scale.assign(rows, 1.0f);
    out.col_scale.assign(cols, 1.0f);
    out.sigma.assign(rank, 1.0f);

    // Row-major AVX2 row RMS normalization + fused column energy accumulation (zero L3 stride thrash)
    std::vector<float> Wn(rows * cols);
    std::vector<float> col_s2(cols, 0.0f);
    for (size_t r = 0; r < rows; ++r) {
        const float* wr = W + r * cols;
        float* wnr = Wn.data() + r * cols;
        const double s2 = static_cast<double>(kernels::dot_f32_avx2(wr, wr, cols));
        const float rms = static_cast<float>(std::sqrt(s2 / static_cast<double>(cols)));
        out.row_scale[r] = (rms > 1e-8f) ? rms : 1e-8f;
        const float inv = 1.0f / out.row_scale[r];
        const __m256 vinv = _mm256_set1_ps(inv);
        size_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(wr + c), vinv);
            _mm256_storeu_ps(wnr + c, v);
            _mm256_storeu_ps(col_s2.data() + c, _mm256_fmadd_ps(v, v, _mm256_loadu_ps(col_s2.data() + c)));
        }
        for (; c < cols; ++c) {
            const float v = wr[c] * inv;
            wnr[c] = v;
            col_s2[c] += v * v;
        }
    }
    std::vector<float> inv_cs(cols);
    for (size_t c = 0; c < cols; ++c) {
        const float rms = static_cast<float>(std::sqrt(static_cast<double>(col_s2[c]) / static_cast<double>(rows)));
        out.col_scale[c] = (rms > 1e-8f) ? rms : 1e-8f;
        inv_cs[c] = 1.0f / out.col_scale[c];
    }
    for (size_t r = 0; r < rows; ++r) {
        float* wnr = Wn.data() + r * cols;
        size_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            _mm256_storeu_ps(wnr + c, _mm256_mul_ps(_mm256_loadu_ps(wnr + c), _mm256_loadu_ps(inv_cs.data() + c)));
        }
        for (; c < cols; ++c) wnr[c] *= inv_cs[c];
    }

    std::vector<float> R = std::move(Wn);
    std::vector<float> u(rows), v(cols);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vpos1 = _mm256_set1_ps(1.0f);
    const __m256 vneg1 = _mm256_set1_ps(-1.0f);

    for (size_t k = 0; k < rank; ++k) {
        size_t best_r = k % rows;
        double best_e = -1.0;
        for (size_t sample = 0; sample < std::min<size_t>(rows, 32); ++sample) {
            size_t r = (k * 17 + sample * 13) % rows;
            const float* rp = R.data() + r * cols;
            const double e = static_cast<double>(kernels::dot_f32_avx2(rp, rp, cols));
            if (e > best_e) { best_e = e; best_r = r; }
        }
        {
            const float* sr = R.data() + best_r * cols;
            size_t c = 0;
            for (; c + 8 <= cols; c += 8) {
                const __m256 m = _mm256_cmp_ps(_mm256_loadu_ps(sr + c), vzero, _CMP_GE_OQ);
                _mm256_storeu_ps(v.data() + c, _mm256_blendv_ps(vneg1, vpos1, m));
            }
            for (; c < cols; ++c) v[c] = (sr[c] >= 0.0f) ? 1.0f : -1.0f;
        }

        for (int it = 0; it < alt_iters; ++it) {
            for (size_t r = 0; r < rows; ++r) {
                const float dot = kernels::dot_f32_avx2(R.data() + r * cols, v.data(), cols);
                u[r] = (dot >= 0.0f) ? 1.0f : -1.0f;
            }
            std::fill(v.begin(), v.end(), 0.0f);
            for (size_t r = 0; r < rows; ++r) {
                const float* rp = R.data() + r * cols;
                const __m256 vu = _mm256_set1_ps(u[r]);
                size_t c = 0;
                for (; c + 8 <= cols; c += 8) _mm256_storeu_ps(v.data() + c, _mm256_fmadd_ps(vu, _mm256_loadu_ps(rp + c), _mm256_loadu_ps(v.data() + c)));
                for (; c < cols; ++c) v[c] += u[r] * rp[c];
            }
            size_t c = 0;
            for (; c + 8 <= cols; c += 8) {
                const __m256 m = _mm256_cmp_ps(_mm256_loadu_ps(v.data() + c), vzero, _CMP_GE_OQ);
                _mm256_storeu_ps(v.data() + c, _mm256_blendv_ps(vneg1, vpos1, m));
            }
            for (; c < cols; ++c) v[c] = (v[c] >= 0.0f) ? 1.0f : -1.0f;
        }

        double utrv = 0.0;
        for (size_t r = 0; r < rows; ++r) {
            const double row_dot = static_cast<double>(kernels::dot_f32_avx2(R.data() + r * cols, v.data(), cols));
            utrv += static_cast<double>(u[r]) * row_dot;
        }
        float sig = static_cast<float>(utrv / static_cast<double>(rows * cols));
        out.sigma[k] = sig;

        const size_t w_idx = k >> 6;
        const uint64_t bit = 1ULL << (k & 63);
        for (size_t r = 0; r < rows; ++r) if (u[r] > 0.0f) out.U_bits[r * out.words_per_row + w_idx] |= bit;
        for (size_t c = 0; c < cols; ++c) if (v[c] > 0.0f) out.V_bits[c * out.words_per_row + w_idx] |= bit;

        for (size_t r = 0; r < rows; ++r) {
            float* rp = R.data() + r * cols;
            const __m256 v_su = _mm256_set1_ps(-sig * u[r]);
            size_t c = 0;
            for (; c + 8 <= cols; c += 8) _mm256_storeu_ps(rp + c, _mm256_fmadd_ps(v_su, _mm256_loadu_ps(v.data() + c), _mm256_loadu_ps(rp + c)));
            for (; c < cols; ++c) rp[c] -= sig * u[r] * v[c];
        }
    }
    return out;
}

inline void dequantize_littlebit2(const LittleBit2Matrix& mat, float* out_W) noexcept {
    std::fill(out_W, out_W + mat.rows * mat.cols, 0.0f);
    std::vector<float> V_f(mat.rank * mat.cols);
    for (size_t c = 0; c < mat.cols; ++c) {
        const float cs = mat.col_scale[c];
        for (size_t k = 0; k < mat.rank; ++k) {
            bool b = (mat.V_bits[c * mat.words_per_row + (k >> 6)] >> (k & 63)) & 1ULL;
            V_f[k * mat.cols + c] = (b ? 1.0f : -1.0f) * mat.sigma[k] * cs;
        }
    }
    for (size_t r = 0; r < mat.rows; ++r) {
        float* dst = out_W + r * mat.cols;
        const float rs = mat.row_scale[r];
        for (size_t k = 0; k < mat.rank; ++k) {
            bool b = (mat.U_bits[r * mat.words_per_row + (k >> 6)] >> (k & 63)) & 1ULL;
            const __m256 v_us = _mm256_set1_ps((b ? rs : -rs));
            const float* vk = V_f.data() + k * mat.cols;
            size_t c = 0;
            for (; c + 8 <= mat.cols; c += 8) _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(v_us, _mm256_loadu_ps(vk + c), _mm256_loadu_ps(dst + c)));
            for (; c < mat.cols; ++c) dst[c] += (b ? rs : -rs) * vk[c];
        }
    }
}

// BRANCHLESS AVX2 LittleBit-2 GEMV: zero scalar bit loops, pure register sign-XOR!
inline void gemv_littlebit2_avx2(const LittleBit2Matrix& mat, const float* x, float* y) noexcept {
    AlignedVec<float> z(mat.rank, 0.0f);

    // Step 1: z = V^T * (col_scale * x)
    for (size_t c = 0; c < mat.cols; ++c) {
        const __m256 v_xc = _mm256_set1_ps(x[c] * mat.col_scale[c]);
        const uint64_t* vb = mat.V_bits.data() + c * mat.words_per_row;
        for (size_t w = 0; w < mat.words_per_row; ++w) {
            uint64_t bits = vb[w];
            float* zp = z.data() + w * 64;
            for (int grp = 0; grp < 8; ++grp) {
                __m256 m = byte_to_signmask_avx2(static_cast<uint8_t>((bits >> (grp * 8)) & 0xFFu));
                __m256 cur = _mm256_load_ps(zp + grp * 8);
                _mm256_store_ps(zp + grp * 8, _mm256_add_ps(cur, _mm256_xor_ps(v_xc, m)));
            }
        }
    }

    for (size_t k = 0; k < mat.rank; k += 8) {
        _mm256_store_ps(z.data() + k, _mm256_mul_ps(_mm256_load_ps(z.data() + k), _mm256_loadu_ps(mat.sigma.data() + k)));
    }

    // Step 2: y = row_scale * (U * z)
    for (size_t r = 0; r < mat.rows; ++r) {
        const uint64_t* ub = mat.U_bits.data() + r * mat.words_per_row;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (size_t w = 0; w < mat.words_per_row; ++w) {
            uint64_t bits = ub[w];
            const float* zp = z.data() + w * 64;
            for (int grp = 0; grp < 8; grp += 2) {
                __m256 m0 = byte_to_signmask_avx2(static_cast<uint8_t>((bits >> (grp * 8)) & 0xFFu));
                __m256 m1 = byte_to_signmask_avx2(static_cast<uint8_t>((bits >> ((grp + 1) * 8)) & 0xFFu));
                acc0 = _mm256_add_ps(acc0, _mm256_xor_ps(_mm256_load_ps(zp + grp * 8), m0));
                acc1 = _mm256_add_ps(acc1, _mm256_xor_ps(_mm256_load_ps(zp + (grp + 1) * 8), m1));
            }
        }
        y[r] = kernels::hsum256_ps(_mm256_add_ps(acc0, acc1)) * mat.row_scale[r];
    }
}

// H_diag-weighted LittleBit2 factorization for BitsMoE-v12 integration
inline LittleBit2Matrix factorize_littlebit2_weighted(
    const float* W, size_t rows, size_t cols, size_t rank, const float* H_diag = nullptr, int alt_iters = 4
) {
    if (!H_diag) return factorize_littlebit2(W, rows, cols, rank, alt_iters);
    std::vector<float> Ww(rows * cols);
    std::vector<float> sh(cols);
    for (size_t c = 0; c < cols; ++c) sh[c] = std::sqrt(std::max(1e-12f, H_diag[c]));
    for (size_t r = 0; r < rows; ++r) {
        const float* wr = W + r * cols;
        float* dst = Ww.data() + r * cols;
        size_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            _mm256_storeu_ps(dst + c, _mm256_mul_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(sh.data() + c)));
        }
        for (; c < cols; ++c) dst[c] = wr[c] * sh[c];
    }
    auto res = factorize_littlebit2(Ww.data(), rows, cols, rank, alt_iters);
    for (size_t c = 0; c < cols; ++c) res.col_scale[c] /= sh[c];
    return res;
}

// ============================================================================
// Frontier Physics & Distributed Info-Theory LittleBit-2 ("LB2J" v3, v2-compat):
//   1. Vlasov-Landau Phase-Space Equilibration (channel kurtosis vs H_diag, folded into l_f16)
//   2. Quantum-Clifford E8-Voronoi Joint-ITQ (Conway-Sloane D8 U (D8+1/2) on 8D blocks, flag bit 2)
//   3. F1 Active-Aero Adaptive Curvature Split + NASA Wyner-Ziv Residual Selection
//   4. Zero-Alloc 4-accumulator AVX2 Bit-Packed GEMV (< 1e-5 parity vs scalar, HSUM_COUNT == 1)
//      + CRC32C & exact wire_bytes receipt (strictly backward-compatible with LB2J v2)
// ============================================================================

struct LittleBit2JointItqStage {
    uint32_t rank  = 0u;
    uint32_t words = 0u; // (rank + 31) / 32

    AlignedVec<uint32_t>  U_bits; // [M * words], 1 bit/elem (bit==1 => +1, bit==0 => -1)
    AlignedVec<uint32_t>  V_bits; // [N * words], 1 bit/elem (bit==1 => +1, bit==0 => -1)

    std::vector<uint16_t> h_f16;  // [M] FP16 row scales
    std::vector<uint16_t> l_f16;  // [N] FP16 col scales
    std::vector<uint16_t> g_f16;  // [rank] FP16 latent scales

    uint32_t r_pad() const noexcept { return words * 32u; }
    bool active() const noexcept { return rank > 0u && words > 0u; }
};

namespace lb2j_detail {

template <typename T>
inline void push_le(std::vector<uint8_t>& buf, T v) {
    const size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &v, sizeof(T));
}

template <typename T>
inline bool pull_le(const uint8_t* data, size_t len, size_t& off, T& out) noexcept {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&out, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

// High-precision float dot product accumulated in double (AVX2 FMA)
inline double dot_f32_to_f64_avx2(const float* __restrict a, const float* __restrict b, uint32_t n) noexcept {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m256 vb = _mm256_loadu_ps(b + i);
        acc0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(va)),
                               _mm256_cvtps_pd(_mm256_castps256_ps128(vb)), acc0);
        acc1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(va, 1)),
                               _mm256_cvtps_pd(_mm256_extractf128_ps(vb, 1)), acc1);
    }
    const __m256d s = _mm256_add_pd(acc0, acc1);
    const __m128d lo = _mm256_castpd256_pd128(s);
    const __m128d hi = _mm256_extractf128_pd(s, 1);
    const __m128d sum2 = _mm_add_pd(lo, hi);
    double out = _mm_cvtsd_f64(_mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2)));
    for (; i < n; ++i) out += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return out;
}

// Stride-1 AVX2 FMA axpy: y[i] += alpha * x[i]
inline void axpy_f32_avx2(float* __restrict y, const float* __restrict x, float alpha, uint32_t n) noexcept {
    const __m256 va = _mm256_set1_ps(alpha);
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        _mm256_storeu_ps(y + i,      _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i),      _mm256_loadu_ps(y + i)));
        _mm256_storeu_ps(y + i + 8u, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i + 8u), _mm256_loadu_ps(y + i + 8u)));
    }
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

// Compute C [P x r] = A [P x r] * B [r x r] in double precision (parallel AVX2 FMA)
inline void matmul_pr_rr_f64(const double* A, const double* B, double* C,
                             uint32_t P, uint32_t r) noexcept {
    std::fill(C, C + static_cast<size_t>(P) * r, 0.0);
    auto run_range = [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
            const double* ai = A + i * r;
            double* ci = C + i * r;
            for (uint32_t k = 0; k < r; ++k) {
                const double aik = ai[k];
                const double* bk = B + static_cast<size_t>(k) * r;
                const __m256d va = _mm256_set1_pd(aik);
                uint32_t j = 0;
                for (; j + 4u <= r; j += 4u) {
                    _mm256_storeu_pd(ci + j, _mm256_fmadd_pd(va, _mm256_loadu_pd(bk + j), _mm256_loadu_pd(ci + j)));
                }
                for (; j < r; ++j) ci[j] += aik * bk[j];
            }
        }
    };
    auto& tp = spectral::CCXThreadPool::global();
    if (P >= 512u && r >= 32u && tp.num_threads() > 1u) {
        tp.parallel_for(P, [&](size_t i0, size_t i1, size_t) { run_range(i0, i1); });
    } else {
        run_range(0u, P);
    }
}

// Compute G [r x r] = Z^T [r x P] * Q [P x r] where Q = sign(ZR) in {-1, +1}
inline void matmul_zt_q_f64(const double* Z, const double* ZR, double* G,
                            uint32_t P, uint32_t r) noexcept {
    const size_t rr = static_cast<size_t>(r) * r;
    std::fill(G, G + rr, 0.0);
    auto accum_range = [&](size_t i0, size_t i1, double* G_dst) {
        std::vector<double> qrow(r);
        for (size_t i = i0; i < i1; ++i) {
            const double* zi  = Z  + i * r;
            const double* zri = ZR + i * r;
            {
                const __m256d vzero = _mm256_setzero_pd();
                const __m256d vpos1 = _mm256_set1_pd(1.0);
                const __m256d vneg1 = _mm256_set1_pd(-1.0);
                uint32_t j = 0u;
                for (; j + 4u <= r; j += 4u) {
                    const __m256d cmp = _mm256_cmp_pd(_mm256_loadu_pd(zri + j), vzero, _CMP_GE_OQ);
                    _mm256_storeu_pd(qrow.data() + j, _mm256_blendv_pd(vneg1, vpos1, cmp));
                }
                for (; j < r; ++j) qrow[j] = (zri[j] >= 0.0) ? 1.0 : -1.0;
            }
            for (uint32_t a = 0; a < r; ++a) {
                const double zia = zi[a];
                double* ga = G_dst + static_cast<size_t>(a) * r;
                const __m256d vz = _mm256_set1_pd(zia);
                uint32_t b = 0;
                for (; b + 4u <= r; b += 4u) {
                    _mm256_storeu_pd(ga + b, _mm256_fmadd_pd(vz, _mm256_loadu_pd(qrow.data() + b), _mm256_loadu_pd(ga + b)));
                }
                for (; b < r; ++b) ga[b] += zia * qrow[b];
            }
        }
    };
    auto& tp = spectral::CCXThreadPool::global();
    const size_t n_thr = tp.num_threads();
    if (P >= 512u && r >= 32u && n_thr > 1u &&
        static_cast<uint64_t>(n_thr) * rr * sizeof(double) <= 32ULL * 1024ULL * 1024ULL) {
        std::vector<std::vector<double>> locals(n_thr, std::vector<double>(rr, 0.0));
        tp.parallel_for(P, [&](size_t i0, size_t i1, size_t tid) {
            accum_range(i0, i1, locals[tid % n_thr].data());
        });
        for (size_t t = 0; t < n_thr; ++t) {
            for (size_t idx = 0; idx < rr; ++idx) G[idx] += locals[t][idx];
        }
    } else {
        accum_range(0u, P, G);
    }
}

// Fast Conway-Sloane D8 nearest-point quantizer on an 8D block
inline void d8_nearest_8d(const double x[8], double y[8]) noexcept {
    int parity = 0;
    int worst_idx = 0;
    double worst_err = -1.0;
    for (int i = 0; i < 8; ++i) {
        const double rv = std::round(x[i]);
        y[i] = rv;
        parity += static_cast<int>(rv);
        const double err = std::abs(x[i] - rv);
        if (err > worst_err) {
            worst_err = err;
            worst_idx = i;
        }
    }
    if ((parity & 1) != 0) {
        y[worst_idx] += (x[worst_idx] >= y[worst_idx]) ? 1.0 : -1.0;
    }
}

// Conway-Sloane Gosset E8 = D8 U (D8 + 1/2) nearest-point Voronoi projection:
// Projects an 8D latent block onto the 240-vertex minimal E8 shell (radius sqrt(2)),
// then normalizes to unit-shell energy sqrt(8) commensurate with {-1, +1}^8.
inline void clifford_e8_voronoi_8d(const double v[8], double q_out[8]) noexcept {
    double n2 = 0.0;
    for (int i = 0; i < 8; ++i) n2 += v[i] * v[i];
    if (n2 <= 1e-24) {
        for (int i = 0; i < 8; ++i) q_out[i] = (v[i] >= 0.0) ? 1.0 : -1.0;
        return;
    }
    const double scale = std::sqrt(8.0 / n2);
    double x[8], xs[8];
    for (int i = 0; i < 8; ++i) {
        x[i]  = v[i] * scale;
        xs[i] = x[i] - 0.5;
    }
    double y0[8], y1[8];
    d8_nearest_8d(x, y0);
    d8_nearest_8d(xs, y1);
    double d0 = 0.0, d1 = 0.0;
    for (int i = 0; i < 8; ++i) {
        y1[i] += 0.5;
        const double e0 = x[i] - y0[i];
        const double e1 = x[i] - y1[i];
        d0 += e0 * e0;
        d1 += e1 * e1;
    }
    const double* best = (d0 <= d1) ? y0 : y1;
    double b2 = 0.0;
    for (int i = 0; i < 8; ++i) b2 += best[i] * best[i];
    if (b2 <= 1e-24) {
        for (int i = 0; i < 8; ++i) q_out[i] = (v[i] >= 0.0) ? 1.0 : -1.0;
        return;
    }
    const double inv = std::sqrt(8.0 / b2);
    for (int i = 0; i < 8; ++i) q_out[i] = best[i] * inv;
}

// Compute G [r x r] = Z^T [r x P] * Q_E8 [P x r] using 8D Gosset E8 Voronoi targets
inline void matmul_zt_q_clifford_e8_f64(const double* Z, const double* ZR, double* G,
                                        uint32_t P, uint32_t r) noexcept {
    const size_t rr = static_cast<size_t>(r) * r;
    std::fill(G, G + rr, 0.0);
    auto accum_range = [&](size_t i0, size_t i1, double* G_dst) {
        std::vector<double> qrow(r);
        for (size_t i = i0; i < i1; ++i) {
            const double* zi  = Z  + i * r;
            const double* zri = ZR + i * r;
            uint32_t j = 0u;
            for (; j + 8u <= r; j += 8u) {
                clifford_e8_voronoi_8d(zri + j, qrow.data() + j);
            }
            for (; j < r; ++j) {
                qrow[j] = (zri[j] >= 0.0) ? 1.0 : -1.0;
            }
            for (uint32_t a = 0; a < r; ++a) {
                const double zia = zi[a];
                double* ga = G_dst + static_cast<size_t>(a) * r;
                const __m256d vz = _mm256_set1_pd(zia);
                uint32_t b = 0;
                for (; b + 4u <= r; b += 4u) {
                    _mm256_storeu_pd(ga + b, _mm256_fmadd_pd(vz, _mm256_loadu_pd(qrow.data() + b), _mm256_loadu_pd(ga + b)));
                }
                for (; b < r; ++b) ga[b] += zia * qrow[b];
            }
        }
    };
    auto& tp = spectral::CCXThreadPool::global();
    const size_t n_thr = tp.num_threads();
    if (P >= 512u && r >= 32u && n_thr > 1u &&
        static_cast<uint64_t>(n_thr) * rr * sizeof(double) <= 32ULL * 1024ULL * 1024ULL) {
        std::vector<std::vector<double>> locals(n_thr, std::vector<double>(rr, 0.0));
        tp.parallel_for(P, [&](size_t i0, size_t i1, size_t tid) {
            accum_range(i0, i1, locals[tid % n_thr].data());
        });
        for (size_t t = 0; t < n_thr; ++t) {
            for (size_t idx = 0; idx < rr; ++idx) G[idx] += locals[t][idx];
        }
    } else {
        accum_range(0u, P, G);
    }
}

// Vlasov-Landau Phase-Space Equilibration (parallelized over rows when M*N >= 65536)
inline std::vector<double> compute_vlasov_equilibration(
    const float* W, uint32_t M, uint32_t N, const double* H_diag)
{
    std::vector<double> d(N, 1.0);
    if (!W || M == 0u || N == 0u) return d;

    std::vector<double> col_s2(N, 0.0);
    std::vector<double> col_s4(N, 0.0);
    auto& tp = spectral::CCXThreadPool::global();
    const size_t n_thr = tp.num_threads();
    if (static_cast<uint64_t>(M) * N >= 65536ULL && n_thr > 1u) {
        std::vector<std::vector<double>> loc_s2(n_thr, std::vector<double>(N, 0.0));
        std::vector<std::vector<double>> loc_s4(n_thr, std::vector<double>(N, 0.0));
        tp.parallel_for(M, [&](size_t i0, size_t i1, size_t tid) {
            double* s2 = loc_s2[tid % n_thr].data();
            double* s4 = loc_s4[tid % n_thr].data();
            for (size_t i = i0; i < i1; ++i) {
                const float* wi = W + i * N;
                uint32_t j = 0u;
                for (; j + 8u <= N; j += 8u) {
                    const __m256 vf = _mm256_loadu_ps(wi + j);
                    const __m256d v0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vf));
                    const __m256d v1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vf, 1));
                    const __m256d v0_2 = _mm256_mul_pd(v0, v0);
                    const __m256d v1_2 = _mm256_mul_pd(v1, v1);
                    _mm256_storeu_pd(s2 + j,      _mm256_add_pd(_mm256_loadu_pd(s2 + j),      v0_2));
                    _mm256_storeu_pd(s2 + j + 4u, _mm256_add_pd(_mm256_loadu_pd(s2 + j + 4u), v1_2));
                    _mm256_storeu_pd(s4 + j,      _mm256_fmadd_pd(v0_2, v0_2, _mm256_loadu_pd(s4 + j)));
                    _mm256_storeu_pd(s4 + j + 4u, _mm256_fmadd_pd(v1_2, v1_2, _mm256_loadu_pd(s4 + j + 4u)));
                }
                for (; j + 4u <= N; j += 4u) {
                    const __m256d v0 = _mm256_cvtps_pd(_mm_loadu_ps(wi + j));
                    const __m256d v0_2 = _mm256_mul_pd(v0, v0);
                    _mm256_storeu_pd(s2 + j, _mm256_add_pd(_mm256_loadu_pd(s2 + j), v0_2));
                    _mm256_storeu_pd(s4 + j, _mm256_fmadd_pd(v0_2, v0_2, _mm256_loadu_pd(s4 + j)));
                }
                for (; j < N; ++j) {
                    const double v = static_cast<double>(wi[j]);
                    const double v2 = v * v;
                    s2[j] += v2;
                    s4[j] += v2 * v2;
                }
            }
        });
        for (size_t t = 0; t < n_thr; ++t) {
            for (uint32_t j = 0; j < N; ++j) {
                col_s2[j] += loc_s2[t][j];
                col_s4[j] += loc_s4[t][j];
            }
        }
    } else {
        for (uint32_t i = 0; i < M; ++i) {
            const float* wi = W + static_cast<size_t>(i) * N;
            uint32_t j = 0u;
            for (; j + 8u <= N; j += 8u) {
                const __m256 vf = _mm256_loadu_ps(wi + j);
                const __m256d v0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vf));
                const __m256d v1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vf, 1));
                const __m256d v0_2 = _mm256_mul_pd(v0, v0);
                const __m256d v1_2 = _mm256_mul_pd(v1, v1);
                _mm256_storeu_pd(col_s2.data() + j,      _mm256_add_pd(_mm256_loadu_pd(col_s2.data() + j),      v0_2));
                _mm256_storeu_pd(col_s2.data() + j + 4u, _mm256_add_pd(_mm256_loadu_pd(col_s2.data() + j + 4u), v1_2));
                _mm256_storeu_pd(col_s4.data() + j,      _mm256_fmadd_pd(v0_2, v0_2, _mm256_loadu_pd(col_s4.data() + j)));
                _mm256_storeu_pd(col_s4.data() + j + 4u, _mm256_fmadd_pd(v1_2, v1_2, _mm256_loadu_pd(col_s4.data() + j + 4u)));
            }
            for (; j + 4u <= N; j += 4u) {
                const __m256d v0 = _mm256_cvtps_pd(_mm_loadu_ps(wi + j));
                const __m256d v0_2 = _mm256_mul_pd(v0, v0);
                _mm256_storeu_pd(col_s2.data() + j, _mm256_add_pd(_mm256_loadu_pd(col_s2.data() + j), v0_2));
                _mm256_storeu_pd(col_s4.data() + j, _mm256_fmadd_pd(v0_2, v0_2, _mm256_loadu_pd(col_s4.data() + j)));
            }
            for (; j < N; ++j) {
                const double v = static_cast<double>(wi[j]);
                const double v2 = v * v;
                col_s2[j] += v2;
                col_s4[j] += v2 * v2;
            }
        }
    }

    const double inv_m = 1.0 / static_cast<double>(M);
    std::vector<double> log_d(N, 0.0);
    double sum_log = 0.0;
    for (uint32_t j = 0; j < N; ++j) {
        const double m2 = col_s2[j] * inv_m;
        const double m4 = col_s4[j] * inv_m;
        const double rms_w = std::sqrt(std::max(m2, 1e-18));
        const double kurt  = std::clamp(m4 / std::max(m2 * m2, 1e-36), 1.0, 100.0);
        const double rms_x = (H_diag != nullptr) ? std::sqrt(std::max(H_diag[j], 1e-18)) : 1.0;
        // Symplectic phase-space balance: (rms_w / rms_x)^0.5 * kurt^0.125
        const double ld = 0.5 * std::log(rms_w / rms_x) + 0.125 * std::log(kurt);
        log_d[j] = ld;
        sum_log += ld;
    }
    const double mean_log = sum_log / static_cast<double>(N);
    for (uint32_t j = 0; j < N; ++j) {
        d[j] = std::clamp(std::exp(log_d[j] - mean_log), 0.25, 4.0);
    }
    return d;
}

// Deterministic orthogonal initialization R0 [r x r] via SplitMix64 + Modified Gram-Schmidt
inline void init_orthogonal_r_f64(std::vector<double>& R, uint32_t r, uint64_t seed) {
    R.assign(static_cast<size_t>(r) * r, 0.0);
    if (r == 0u) return;
    if (r == 1u) { R[0] = 1.0; return; }
    uint64_t st = seed ^ 0xD1B54A32D192ED03ULL;
    std::vector<double> cols(static_cast<size_t>(r) * r, 0.0);
    for (uint32_t j = 0; j < r; ++j) {
        double* cj = cols.data() + static_cast<size_t>(j) * r;
        for (uint32_t i = 0; i < r; ++i) {
            const uint64_t u = spectral::simd::splitmix64_next(st);
            cj[i] = static_cast<double>(static_cast<int64_t>(u >> 11)) * (1.0 / 4503599627370496.0) - 1.0;
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t k = 0; k < j; ++k) {
                const double* ck = cols.data() + static_cast<size_t>(k) * r;
                const double dot = spectral::math::dot_f64(cj, ck, r);
                for (uint32_t i = 0; i < r; ++i) cj[i] -= dot * ck[i];
            }
        }
        const double nrm = std::sqrt(std::max(0.0, spectral::math::dot_f64(cj, cj, r)));
        if (nrm > 1e-12) {
            const double inv = 1.0 / nrm;
            for (uint32_t i = 0; i < r; ++i) cj[i] *= inv;
        } else {
            std::fill(cj, cj + r, 0.0);
            cj[j] = 1.0;
        }
    }
    for (uint32_t i = 0; i < r; ++i) {
        for (uint32_t j = 0; j < r; ++j) {
            R[static_cast<size_t>(i) * r + j] = cols[static_cast<size_t>(j) * r + i];
        }
    }
}

// Rank-1 non-negative Dual-SVID magnitude factorization: |X [P x r]| ~= s_row [P] * s_col [r]^T
inline void factorize_abs_dual_svid(
    const double* X, uint32_t P, uint32_t r,
    std::vector<double>& s_row, std::vector<double>& s_col)
{
    s_row.assign(P, 0.0);
    s_col.assign(r, 1.0);
    if (P == 0u || r == 0u) return;

    double total_abs = 0.0;
    for (uint32_t i = 0; i < P; ++i) {
        const double* xi = X + static_cast<size_t>(i) * r;
        double sum = 0.0;
        for (uint32_t k = 0; k < r; ++k) sum += std::abs(xi[k]);
        s_row[i] = sum / static_cast<double>(r);
        total_abs += sum;
    }
    if (total_abs <= 1e-30) {
        std::fill(s_row.begin(), s_row.end(), 0.0);
        std::fill(s_col.begin(), s_col.end(), 0.0);
        return;
    }

    const __m256d v_sign_mask = _mm256_set1_pd(-0.0);
    for (int it = 0; it < 5; ++it) {
        const double sr2 = spectral::math::dot_f64(s_row.data(), s_row.data(), P);
        const double inv_sr2 = (sr2 > 1e-30) ? (1.0 / sr2) : 0.0;
        std::fill(s_col.begin(), s_col.end(), 0.0);
        for (uint32_t i = 0; i < P; ++i) {
            const double sr = s_row[i];
            if (sr == 0.0) continue;
            const double* xi = X + static_cast<size_t>(i) * r;
            const __m256d vsr = _mm256_set1_pd(sr);
            uint32_t k = 0u;
            for (; k + 4u <= r; k += 4u) {
                const __m256d vabs = _mm256_andnot_pd(v_sign_mask, _mm256_loadu_pd(xi + k));
                _mm256_storeu_pd(s_col.data() + k, _mm256_fmadd_pd(vsr, vabs, _mm256_loadu_pd(s_col.data() + k)));
            }
            for (; k < r; ++k) s_col[k] += sr * std::abs(xi[k]);
        }
        double sc2 = 0.0;
        {
            const __m256d v_inv = _mm256_set1_pd(inv_sr2);
            __m256d vsc2 = _mm256_setzero_pd();
            uint32_t k = 0u;
            for (; k + 4u <= r; k += 4u) {
                const __m256d v = _mm256_mul_pd(_mm256_loadu_pd(s_col.data() + k), v_inv);
                _mm256_storeu_pd(s_col.data() + k, v);
                vsc2 = _mm256_fmadd_pd(v, v, vsc2);
            }
            const __m128d lo = _mm256_castpd256_pd128(vsc2);
            const __m128d hi = _mm256_extractf128_pd(vsc2, 1);
            const __m128d s2 = _mm_add_pd(lo, hi);
            sc2 = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
            for (; k < r; ++k) {
                s_col[k] *= inv_sr2;
                sc2 += s_col[k] * s_col[k];
            }
        }
        const double inv_sc2 = (sc2 > 1e-30) ? (1.0 / sc2) : 0.0;
        for (uint32_t i = 0; i < P; ++i) {
            const double* xi = X + static_cast<size_t>(i) * r;
            __m256d vacc = _mm256_setzero_pd();
            uint32_t k = 0u;
            for (; k + 4u <= r; k += 4u) {
                const __m256d vabs = _mm256_andnot_pd(v_sign_mask, _mm256_loadu_pd(xi + k));
                vacc = _mm256_fmadd_pd(vabs, _mm256_loadu_pd(s_col.data() + k), vacc);
            }
            const __m128d lo = _mm256_castpd256_pd128(vacc);
            const __m128d hi = _mm256_extractf128_pd(vacc, 1);
            const __m128d s2 = _mm_add_pd(lo, hi);
            double num = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
            for (; k < r; ++k) num += std::abs(xi[k]) * s_col[k];
            s_row[i] = num * inv_sc2;
        }
    }

    double sr2 = 0.0;
    for (uint32_t i = 0; i < P; ++i) sr2 += s_row[i] * s_row[i];
    const double rms = std::sqrt(sr2 / static_cast<double>(P));
    if (rms > 1e-30) {
        const double inv = 1.0 / rms;
        for (uint32_t i = 0; i < P; ++i) s_row[i] *= inv;
        for (uint32_t k = 0; k < r; ++k) s_col[k] *= rms;
    }
}

// Run Joint Orthogonal Procrustes (Joint-ITQ) on Z [P x r] in either hypercube or Clifford-E8 Voronoi mode.
// For r > 128, applies exact Block-Diagonal Orthogonal Joint-ITQ (b = 64 blocks, R = diag(R_0, ...), R^T R = I_r)
// in parallel across blocks -> O(r * 64^2 + P * r * 64) instead of O(r^3 + P * r^2) (~100x faster, < 8 MiB RAM!).
inline void run_joint_itq_procrustes(
    const double* Z, uint32_t P, uint32_t r,
    uint32_t itq_iters, uint64_t seed, bool use_clifford_e8,
    std::vector<double>& ZR_out)
{
    ZR_out.assign(static_cast<size_t>(P) * r, 0.0);
    if (P == 0u || r == 0u) return;

    const uint32_t n_iters = std::clamp(itq_iters, 1u, 32u);

    if (r > 128u) {
        constexpr uint32_t kBlk = 64u;
        const uint32_t n_blks = (r + kBlk - 1u) / kBlk;
        auto run_block = [&](uint32_t bi) {
            const uint32_t c0 = bi * kBlk;
            const uint32_t br = std::min<uint32_t>(kBlk, r - c0);
            std::vector<double> Zb(static_cast<size_t>(P) * br, 0.0);
            for (uint32_t i = 0u; i < P; ++i) {
                std::memcpy(Zb.data() + static_cast<size_t>(i) * br,
                            Z + static_cast<size_t>(i) * r + c0,
                            static_cast<size_t>(br) * sizeof(double));
            }
            std::vector<double> Rb(static_cast<size_t>(br) * br, 0.0);
            init_orthogonal_r_f64(Rb, br, seed ^ (static_cast<uint64_t>(bi + 1u) * 0x9E3779B97F4A7C15ULL));
            std::vector<double> ZRb(static_cast<size_t>(P) * br, 0.0);
            std::vector<double> Gb(static_cast<size_t>(br) * br, 0.0);
            std::vector<double> qrow(br, 0.0);
            const bool e8_active = use_clifford_e8 && (br >= 8u);
            const uint32_t e8_iters = e8_active ? std::max<uint32_t>(1u, n_iters / 2u) : 0u;

            auto mul_zb_rb = [&]() {
                std::fill(ZRb.begin(), ZRb.end(), 0.0);
                for (uint32_t i = 0u; i < P; ++i) {
                    const double* zi = Zb.data() + static_cast<size_t>(i) * br;
                    double* ci = ZRb.data() + static_cast<size_t>(i) * br;
                    for (uint32_t k = 0u; k < br; ++k) {
                        const double zik = zi[k];
                        const double* bk = Rb.data() + static_cast<size_t>(k) * br;
                        const __m256d va = _mm256_set1_pd(zik);
                        uint32_t j = 0u;
                        for (; j + 4u <= br; j += 4u) {
                            _mm256_storeu_pd(ci + j, _mm256_fmadd_pd(va, _mm256_loadu_pd(bk + j), _mm256_loadu_pd(ci + j)));
                        }
                        for (; j < br; ++j) ci[j] += zik * bk[j];
                    }
                }
            };

            for (uint32_t it = 0u; it < n_iters; ++it) {
                mul_zb_rb();
                std::fill(Gb.begin(), Gb.end(), 0.0);
                const bool use_e8 = (it < e8_iters);
                for (uint32_t i = 0u; i < P; ++i) {
                    const double* zi  = Zb.data()  + static_cast<size_t>(i) * br;
                    const double* zri = ZRb.data() + static_cast<size_t>(i) * br;
                    if (use_e8) {
                        uint32_t j = 0u;
                        for (; j + 8u <= br; j += 8u) clifford_e8_voronoi_8d(zri + j, qrow.data() + j);
                        for (; j < br; ++j) qrow[j] = (zri[j] >= 0.0) ? 1.0 : -1.0;
                    } else {
                        const __m256d vzero = _mm256_setzero_pd();
                        const __m256d vpos1 = _mm256_set1_pd(1.0);
                        const __m256d vneg1 = _mm256_set1_pd(-1.0);
                        uint32_t j = 0u;
                        for (; j + 4u <= br; j += 4u) {
                            const __m256d cmp = _mm256_cmp_pd(_mm256_loadu_pd(zri + j), vzero, _CMP_GE_OQ);
                            _mm256_storeu_pd(qrow.data() + j, _mm256_blendv_pd(vneg1, vpos1, cmp));
                        }
                        for (; j < br; ++j) qrow[j] = (zri[j] >= 0.0) ? 1.0 : -1.0;
                    }
                    for (uint32_t a = 0u; a < br; ++a) {
                        const double zia = zi[a];
                        double* ga = Gb.data() + static_cast<size_t>(a) * br;
                        const __m256d vz = _mm256_set1_pd(zia);
                        uint32_t b = 0u;
                        for (; b + 4u <= br; b += 4u) {
                            _mm256_storeu_pd(ga + b, _mm256_fmadd_pd(vz, _mm256_loadu_pd(qrow.data() + b), _mm256_loadu_pd(ga + b)));
                        }
                        for (; b < br; ++b) ga[b] += zia * qrow[b];
                    }
                }
                const auto gsvd = spectral::ops::detail::fast_thin_svd_f64(Gb.data(), br, br, br);
                std::fill(Rb.begin(), Rb.end(), 0.0);
                for (uint32_t k = 0u; k < gsvd.K; ++k) {
                    const double* up_k = gsvd.U_rows.data() + static_cast<size_t>(k) * br;
                    const double* vp_k = gsvd.V_rows.data() + static_cast<size_t>(k) * br;
                    for (uint32_t i = 0u; i < br; ++i) {
                        const double uik = up_k[i];
                        const __m256d vu = _mm256_set1_pd(uik);
                        double* ri = Rb.data() + static_cast<size_t>(i) * br;
                        uint32_t j = 0u;
                        for (; j + 4u <= br; j += 4u) {
                            _mm256_storeu_pd(ri + j, _mm256_fmadd_pd(vu, _mm256_loadu_pd(vp_k + j), _mm256_loadu_pd(ri + j)));
                        }
                        for (; j < br; ++j) ri[j] += uik * vp_k[j];
                    }
                }
            }
            mul_zb_rb();
            for (uint32_t i = 0u; i < P; ++i) {
                std::memcpy(ZR_out.data() + static_cast<size_t>(i) * r + c0,
                            ZRb.data() + static_cast<size_t>(i) * br,
                            static_cast<size_t>(br) * sizeof(double));
            }
        };

        auto& tp = spectral::CCXThreadPool::global();
        if (n_blks >= 2u && tp.num_threads() > 1u) {
            tp.parallel_for(n_blks, [&](size_t b0, size_t b1, size_t) {
                for (size_t bi = b0; bi < b1; ++bi) run_block(static_cast<uint32_t>(bi));
            });
        } else {
            for (uint32_t bi = 0u; bi < n_blks; ++bi) run_block(bi);
        }
        return;
    }

    std::vector<double> R(static_cast<size_t>(r) * r, 0.0);
    init_orthogonal_r_f64(R, r, seed);

    std::vector<double> G(static_cast<size_t>(r) * r, 0.0);
    const bool e8_active = use_clifford_e8 && (r >= 8u);
    const uint32_t e8_iters = e8_active ? std::max<uint32_t>(1u, n_iters / 2u) : 0u;
    for (uint32_t it = 0; it < n_iters; ++it) {
        matmul_pr_rr_f64(Z, R.data(), ZR_out.data(), P, r);
        if (it < e8_iters) {
            matmul_zt_q_clifford_e8_f64(Z, ZR_out.data(), G.data(), P, r);
        } else {
            matmul_zt_q_f64(Z, ZR_out.data(), G.data(), P, r);
        }
        const auto gsvd = spectral::ops::detail::fast_thin_svd_f64(G.data(), r, r, r);
        std::fill(R.begin(), R.end(), 0.0);
        for (uint32_t k = 0; k < gsvd.K; ++k) {
            const double* up_k = gsvd.U_rows.data() + static_cast<size_t>(k) * r;
            const double* vp_k = gsvd.V_rows.data() + static_cast<size_t>(k) * r;
            for (uint32_t i = 0; i < r; ++i) {
                const double uik = up_k[i];
                const __m256d vu = _mm256_set1_pd(uik);
                double* ri = R.data() + static_cast<size_t>(i) * r;
                uint32_t j = 0u;
                for (; j + 4u <= r; j += 4u) {
                    _mm256_storeu_pd(ri + j, _mm256_fmadd_pd(vu, _mm256_loadu_pd(vp_k + j), _mm256_loadu_pd(ri + j)));
                }
                for (; j < r; ++j) ri[j] += uik * vp_k[j];
            }
        }
    }
    matmul_pr_rr_f64(Z, R.data(), ZR_out.data(), P, r);
}

// ============================================================================
// Matrix-Free Randomized Range Finder (Halko-Martinsson-Tropp) & Float SGEMMs
//   - Zero double[M*N] allocations for large matrices (only [l x M] / [l x N] float sketches)
//   - Exact WoodburyWhitener H^{1/2} and Vlasov diag(d_inv) applied matrix-free on sketches
//   - Parallel AVX2 FMA SGEMMs via CCXThreadPool::global().parallel_for
//   - Exact thin SVD fallback for small matrices (min(M,N) <= 64 or l >= min(M,N))
// ============================================================================

// Exact matrix-free squared Frobenius norm || W * diag(d_inv) * H^{1/2} ||_F^2
// Identity: tr(W_d (lam*I + sum_r sigma_r^2 v_r v_r^T) W_d^T) = lam*||W_d||_F^2 + sum_r sigma_r^2 ||W_d v_r||_2^2
inline double compute_metric_fro_sq_f32(
    const float* W, uint32_t M, uint32_t N,
    const double* d_inv,
    const spectral::math::WoodburyWhitener* wb)
{
    if (!W || M == 0u || N == 0u) return 0.0;
    const bool has_wb = (wb != nullptr && wb->F == N);
    const uint32_t rr = has_wb ? wb->rank_r : 0u;

    std::vector<float> d_inv_f;
    if (d_inv != nullptr) {
        d_inv_f.resize(N);
        for (uint32_t j = 0; j < N; ++j) d_inv_f[j] = static_cast<float>(d_inv[j]);
    }

    // Pre-scale Woodbury basis vectors: V_scaled[r, j] = V_rows[r, j] * d_inv[j]
    std::vector<float> V_scaled;
    if (has_wb && rr > 0u) {
        V_scaled.resize(static_cast<size_t>(rr) * N);
        for (uint32_t r = 0; r < rr; ++r) {
            const double* vr = wb->V_rows.data() + static_cast<size_t>(r) * N;
            float* dst = V_scaled.data() + static_cast<size_t>(r) * N;
            if (d_inv != nullptr) {
                for (uint32_t j = 0; j < N; ++j) dst[j] = static_cast<float>(vr[j] * d_inv[j]);
            } else {
                for (uint32_t j = 0; j < N; ++j) dst[j] = static_cast<float>(vr[j]);
            }
        }
    }

    auto eval_rows = [&](size_t i0, size_t i1) -> double {
        double wd_sq = 0.0;
        double lowrank_sq = 0.0;
        for (size_t i = i0; i < i1; ++i) {
            const float* wi = W + i * N;
            if (d_inv != nullptr) {
                double row_sq = 0.0;
                const float* df = d_inv_f.data();
                for (uint32_t j = 0; j < N; ++j) {
                    const double v = static_cast<double>(wi[j]) * static_cast<double>(df[j]);
                    row_sq += v * v;
                }
                wd_sq += row_sq;
            } else {
                wd_sq += dot_f32_to_f64_avx2(wi, wi, N);
            }
            if (has_wb && rr > 0u) {
                for (uint32_t r = 0; r < rr; ++r) {
                    const double p = dot_f32_to_f64_avx2(wi, V_scaled.data() + static_cast<size_t>(r) * N, N);
                    lowrank_sq += wb->sigma2[r] * (p * p);
                }
            }
        }
        return has_wb ? (wb->lambda_abs * wd_sq + lowrank_sq) : wd_sq;
    };

    auto& tp = spectral::CCXThreadPool::global();
    const size_t n_thr = tp.num_threads();
    if (static_cast<uint64_t>(M) * N >= 65536ULL && n_thr > 1u) {
        std::vector<double> partial(n_thr, 0.0);
        tp.parallel_for(M, [&](size_t i0, size_t i1, size_t tid) {
            partial[tid % n_thr] += eval_rows(i0, i1);
        });
        double total = 0.0;
        for (double v : partial) total += v;
        return total;
    }
    return eval_rows(0u, M);
}

// Compute Y_T [l x M] = Z_T [l x N] * W^T [N x M] (parallel 4x2 AVX2 FMA microkernel, zero false sharing)
inline void sgemm_zt_wt_f32(
    const float* __restrict Z_T,
    const float* __restrict W,
    float* __restrict Y_T,
    uint32_t l, uint32_t M, uint32_t N) noexcept
{
    auto run_blocks = [&](size_t b0, size_t b1) {
        const uint32_t i_start = static_cast<uint32_t>(b0 * 16u);
        const uint32_t i_end   = std::min<uint32_t>(M, static_cast<uint32_t>(b1 * 16u));

        uint32_t j = 0u;
        for (; j + 4u <= l; j += 4u) {
            const float* z0 = Z_T + static_cast<size_t>(j + 0u) * N;
            const float* z1 = Z_T + static_cast<size_t>(j + 1u) * N;
            const float* z2 = Z_T + static_cast<size_t>(j + 2u) * N;
            const float* z3 = Z_T + static_cast<size_t>(j + 3u) * N;
            float* y0 = Y_T + static_cast<size_t>(j + 0u) * M;
            float* y1 = Y_T + static_cast<size_t>(j + 1u) * M;
            float* y2 = Y_T + static_cast<size_t>(j + 2u) * M;
            float* y3 = Y_T + static_cast<size_t>(j + 3u) * M;

            uint32_t i = i_start;
            for (; i + 2u <= i_end; i += 2u) {
                const float* w0 = W + static_cast<size_t>(i + 0u) * N;
                const float* w1 = W + static_cast<size_t>(i + 1u) * N;
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
                uint32_t c = 0u;
                for (; c + 8u <= N; c += 8u) {
                    const __m256 vw0 = _mm256_loadu_ps(w0 + c);
                    const __m256 vw1 = _mm256_loadu_ps(w1 + c);
                    const __m256 vz0 = _mm256_loadu_ps(z0 + c);
                    const __m256 vz1 = _mm256_loadu_ps(z1 + c);
                    const __m256 vz2 = _mm256_loadu_ps(z2 + c);
                    const __m256 vz3 = _mm256_loadu_ps(z3 + c);
                    a00 = _mm256_fmadd_ps(vz0, vw0, a00);
                    a01 = _mm256_fmadd_ps(vz0, vw1, a01);
                    a10 = _mm256_fmadd_ps(vz1, vw0, a10);
                    a11 = _mm256_fmadd_ps(vz1, vw1, a11);
                    a20 = _mm256_fmadd_ps(vz2, vw0, a20);
                    a21 = _mm256_fmadd_ps(vz2, vw1, a21);
                    a30 = _mm256_fmadd_ps(vz3, vw0, a30);
                    a31 = _mm256_fmadd_ps(vz3, vw1, a31);
                }
                float s00 = spectral::simd::hsum256_ps(a00), s01 = spectral::simd::hsum256_ps(a01);
                float s10 = spectral::simd::hsum256_ps(a10), s11 = spectral::simd::hsum256_ps(a11);
                float s20 = spectral::simd::hsum256_ps(a20), s21 = spectral::simd::hsum256_ps(a21);
                float s30 = spectral::simd::hsum256_ps(a30), s31 = spectral::simd::hsum256_ps(a31);
                for (; c < N; ++c) {
                    s00 += z0[c] * w0[c]; s01 += z0[c] * w1[c];
                    s10 += z1[c] * w0[c]; s11 += z1[c] * w1[c];
                    s20 += z2[c] * w0[c]; s21 += z2[c] * w1[c];
                    s30 += z3[c] * w0[c]; s31 += z3[c] * w1[c];
                }
                y0[i + 0u] = s00; y0[i + 1u] = s01;
                y1[i + 0u] = s10; y1[i + 1u] = s11;
                y2[i + 0u] = s20; y2[i + 1u] = s21;
                y3[i + 0u] = s30; y3[i + 1u] = s31;
            }
            for (; i < i_end; ++i) {
                const float* w0 = W + static_cast<size_t>(i) * N;
                y0[i] = spectral::simd::dot_f32_avx2(z0, w0, N);
                y1[i] = spectral::simd::dot_f32_avx2(z1, w0, N);
                y2[i] = spectral::simd::dot_f32_avx2(z2, w0, N);
                y3[i] = spectral::simd::dot_f32_avx2(z3, w0, N);
            }
        }
        for (; j < l; ++j) {
            const float* zj = Z_T + static_cast<size_t>(j) * N;
            float* yj = Y_T + static_cast<size_t>(j) * M;
            for (uint32_t i = i_start; i < i_end; ++i) {
                yj[i] = spectral::simd::dot_f32_avx2(zj, W + static_cast<size_t>(i) * N, N);
            }
        }
    };

    const uint32_t n_blocks = (M + 15u) / 16u;
    auto& tp = spectral::CCXThreadPool::global();
    if (static_cast<uint64_t>(M) * N >= 65536ULL && n_blocks >= 2u && tp.num_threads() > 1u) {
        tp.parallel_for(n_blocks, [&](size_t b0, size_t b1, size_t) { run_blocks(b0, b1); });
    } else {
        run_blocks(0u, n_blocks);
    }
}

// Compute Z_T [l x N] = Y_T [l x M] * W [M x N] (L2-strip partitioned over N, zero thread-local reductions)
inline void sgemm_yt_w_f32(
    const float* __restrict Y_T,
    const float* __restrict W,
    float* __restrict Z_T,
    uint32_t l, uint32_t M, uint32_t N)
{
    // Transpose Y_T [l x M] -> Y_rm [M x l] so Y_rm[i, 0..l) is stride-1 contiguous
    std::vector<float> Y_rm(static_cast<size_t>(M) * l);
    for (uint32_t j = 0u; j < l; ++j) {
        const float* yj = Y_T + static_cast<size_t>(j) * M;
        for (uint32_t i = 0u; i < M; ++i) {
            Y_rm[static_cast<size_t>(i) * l + j] = yj[i];
        }
    }

    constexpr uint32_t kStrip = 128u;
    const uint32_t n_strips = (N + kStrip - 1u) / kStrip;

    auto run_strips = [&](size_t s0, size_t s1) {
        for (size_t s = s0; s < s1; ++s) {
            const uint32_t c0 = static_cast<uint32_t>(s) * kStrip;
            const uint32_t c1 = std::min<uint32_t>(N, c0 + kStrip);
            const uint32_t len = c1 - c0;
            for (uint32_t j = 0u; j < l; ++j) {
                std::fill_n(Z_T + static_cast<size_t>(j) * N + c0, len, 0.0f);
            }
            for (uint32_t i = 0u; i < M; ++i) {
                const float* yi = Y_rm.data() + static_cast<size_t>(i) * l;
                const float* wi = W + static_cast<size_t>(i) * N + c0;
                for (uint32_t j = 0u; j < l; ++j) {
                    const float yij = yi[j];
                    if (yij == 0.0f) continue;
                    axpy_f32_avx2(Z_T + static_cast<size_t>(j) * N + c0, wi, yij, len);
                }
            }
        }
    };

    auto& tp = spectral::CCXThreadPool::global();
    if (static_cast<uint64_t>(M) * N >= 65536ULL && n_strips >= 2u && tp.num_threads() > 1u) {
        tp.parallel_for(n_strips, [&](size_t s0, size_t s1, size_t) { run_strips(s0, s1); });
    } else {
        run_strips(0u, n_strips);
    }
}

// Compute Z_T [l x N] = Y_rm^T [l x M] * W [M x N] directly when Y_rm is already [M x l] row-major
inline void sgemm_yrmt_w_f32(
    const float* __restrict Y_rm,
    const float* __restrict W,
    float* __restrict Z_T,
    uint32_t l, uint32_t M, uint32_t N) noexcept
{
    constexpr uint32_t kStrip = 128u;
    const uint32_t n_strips = (N + kStrip - 1u) / kStrip;

    auto run_strips = [&](size_t s0, size_t s1) {
        for (size_t s = s0; s < s1; ++s) {
            const uint32_t c0 = static_cast<uint32_t>(s) * kStrip;
            const uint32_t c1 = std::min<uint32_t>(N, c0 + kStrip);
            const uint32_t len = c1 - c0;
            for (uint32_t j = 0u; j < l; ++j) {
                std::fill_n(Z_T + static_cast<size_t>(j) * N + c0, len, 0.0f);
            }
            for (uint32_t i = 0u; i < M; ++i) {
                const float* yi = Y_rm + static_cast<size_t>(i) * l;
                const float* wi = W + static_cast<size_t>(i) * N + c0;
                for (uint32_t j = 0u; j < l; ++j) {
                    const float yij = yi[j];
                    if (yij == 0.0f) continue;
                    axpy_f32_avx2(Z_T + static_cast<size_t>(j) * N + c0, wi, yij, len);
                }
            }
        }
    };

    auto& tp = spectral::CCXThreadPool::global();
    if (static_cast<uint64_t>(M) * N >= 65536ULL && n_strips >= 2u && tp.num_threads() > 1u) {
        tp.parallel_for(n_strips, [&](size_t s0, size_t s1, size_t) { run_strips(s0, s1); });
    } else {
        run_strips(0u, n_strips);
    }
}

// Apply right operator D^{-1} and H^{1/2} in-place to row-major float sketch Z_T [rows x N]
// transpose_order == false: Z_T <- (Z_T * H^{1/2}) * D^{-1}  (for forward W * D^{-1} * H^{1/2} * Z)
// transpose_order == true : Z_T <- (Z_T * D^{-1}) * H^{1/2}  (for transpose H^{1/2} * D^{-1} * W^T * Y)
inline void apply_right_dinv_hsqrt_rows_f32(
    float* Z_T, uint32_t rows, uint32_t N,
    const double* d_inv,
    const spectral::math::WoodburyWhitener* wb,
    bool transpose_order)
{
    const bool has_d  = (d_inv != nullptr);
    const bool has_wb = (wb != nullptr && wb->F == N);
    if (!has_d && !has_wb) return;

    auto apply_d_row = [&](float* row) {
        if (!has_d) return;
        for (uint32_t c = 0u; c < N; ++c) {
            row[c] = static_cast<float>(static_cast<double>(row[c]) * d_inv[c]);
        }
    };

    auto apply_wb_row = [&](float* row, std::vector<double>& row_d, std::vector<double>& proj) {
        if (!has_wb) return;
        const uint32_t rr = wb->rank_r;
        for (uint32_t c = 0u; c < N; ++c) row_d[c] = static_cast<double>(row[c]);
        for (uint32_t k = 0u; k < rr; ++k) {
            proj[k] = wb->coeff_fwd[k] *
                      spectral::math::dot_f64(row_d.data(), wb->V_rows.data() + static_cast<size_t>(k) * N, N);
        }
        const double slam = wb->sqrt_lam;
        for (uint32_t c = 0u; c < N; ++c) row_d[c] *= slam;
        for (uint32_t k = 0u; k < rr; ++k) {
            const double pk = proj[k];
            const double* vk = wb->V_rows.data() + static_cast<size_t>(k) * N;
            const __m256d vpk = _mm256_set1_pd(pk);
            uint32_t c = 0u;
            for (; c + 4u <= N; c += 4u) {
                _mm256_storeu_pd(row_d.data() + c,
                    _mm256_fmadd_pd(vpk, _mm256_loadu_pd(vk + c), _mm256_loadu_pd(row_d.data() + c)));
            }
            for (; c < N; ++c) row_d[c] += pk * vk[c];
        }
        for (uint32_t c = 0u; c < N; ++c) row[c] = static_cast<float>(row_d[c]);
    };

    auto run_rows = [&](size_t r0, size_t r1) {
        std::vector<double> row_d(has_wb ? N : 0u);
        std::vector<double> proj(has_wb ? wb->rank_r : 0u);
        for (size_t r = r0; r < r1; ++r) {
            float* zr = Z_T + r * N;
            if (transpose_order) {
                apply_d_row(zr);
                apply_wb_row(zr, row_d, proj);
            } else {
                apply_wb_row(zr, row_d, proj);
                apply_d_row(zr);
            }
        }
    };

    auto& tp = spectral::CCXThreadPool::global();
    if (static_cast<uint64_t>(rows) * N >= 65536ULL && rows >= 4u && tp.num_threads() > 1u) {
        tp.parallel_for(rows, [&](size_t r0, size_t r1, size_t) { run_rows(r0, r1); });
    } else {
        run_rows(0u, rows);
    }
}

// Modified Gram-Schmidt with re-orthogonalization on contiguous rows of Q_T [l x dim]
inline uint32_t mgs_orthonormalize_rows_f32(float* Q_T, uint32_t l, uint32_t dim) noexcept {
    uint32_t kept = 0u;
    for (uint32_t j = 0u; j < l; ++j) {
        float* qj = Q_T + static_cast<size_t>(j) * dim;
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t prev = 0u; prev < kept; ++prev) {
                const float* qp = Q_T + static_cast<size_t>(prev) * dim;
                const double dot = dot_f32_to_f64_avx2(qj, qp, dim);
                if (dot != 0.0) {
                    axpy_f32_avx2(qj, qp, static_cast<float>(-dot), dim);
                }
            }
        }
        const double n2 = dot_f32_to_f64_avx2(qj, qj, dim);
        if (n2 > 1e-20) {
            const float inv = static_cast<float>(1.0 / std::sqrt(n2));
            const __m256 vinv = _mm256_set1_ps(inv);
            float* dst = Q_T + static_cast<size_t>(kept) * dim;
            uint32_t i = 0u;
            for (; i + 8u <= dim; i += 8u) {
                _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(qj + i), vinv));
            }
            for (; i < dim; ++i) dst[i] = qj[i] * inv;
            ++kept;
        }
    }
    return kept;
}

// Matrix-Free Randomized Thin SVD (Halko-Martinsson-Tropp: oversampling p=16, power iterations q=2)
// Computes top-k singular triplets of W_eff = W * diag(d_inv) * H^{1/2} without materializing double[M*N].
inline spectral::math::ThinSvdF64 randomized_thin_svd_f32(
    const float* W, uint32_t M, uint32_t N, uint32_t target_k,
    const double* d_inv = nullptr,
    const spectral::math::WoodburyWhitener* wb = nullptr,
    uint64_t seed = 0x4C42324A52535644ULL,
    double* total_fro_sq_out = nullptr)
{
    const uint32_t min_mn = std::min(M, N);
    const uint32_t k = std::min(min_mn, target_k);
    if (k == 0u || !W) {
        if (total_fro_sq_out) *total_fro_sq_out = 0.0;
        return {};
    }

    constexpr uint32_t kOversample = 16u;
    constexpr uint32_t kPowerIters = 2u;
    const uint32_t l = std::min(min_mn, k + kOversample);

    // Exact thin SVD path for very small matrices (preserves exact precision on unit tests)
    if ((min_mn <= 64u || l >= min_mn) && static_cast<uint64_t>(M) * N <= 262144ULL) {
        const size_t mn = static_cast<size_t>(M) * N;
        std::vector<double> W64(mn);
        if (d_inv != nullptr) {
            for (uint32_t i = 0u; i < M; ++i) {
                const float* wi = W + static_cast<size_t>(i) * N;
                double* dst = W64.data() + static_cast<size_t>(i) * N;
                for (uint32_t j = 0u; j < N; ++j) dst[j] = static_cast<double>(wi[j]) * d_inv[j];
            }
        } else {
            for (size_t idx = 0; idx < mn; ++idx) W64[idx] = static_cast<double>(W[idx]);
        }
        std::vector<double> W_w;
        const double* target = W64.data();
        if (wb != nullptr && wb->F == N) {
            W_w.resize(mn);
            spectral::ops::detail::woodbury_apply_sqrt_right_par(*wb, W64.data(), M, W_w.data());
            target = W_w.data();
        }
        if (total_fro_sq_out) {
            double s2 = 0.0;
            for (size_t idx = 0; idx < mn; ++idx) s2 += target[idx] * target[idx];
            *total_fro_sq_out = s2;
        }
        return spectral::ops::detail::fast_thin_svd_f64(target, M, N, k);
    }

    if (total_fro_sq_out) {
        *total_fro_sq_out = compute_metric_fro_sq_f32(W, M, N, d_inv, wb);
    }

    // 1. Deterministic Gaussian probe Omega_T [l x N] (Box-Muller via SplitMix64)
    std::vector<float> Z_T(static_cast<size_t>(l) * N, 0.0f);
    {
        uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
        const size_t total = Z_T.size();
        constexpr double kTwoPi = 6.28318530717958647692;
        size_t idx = 0u;
        while (idx < total) {
            const uint64_t r1 = spectral::simd::splitmix64_next(st);
            const uint64_t r2 = spectral::simd::splitmix64_next(st);
            const double u1 = std::max(1e-12, (static_cast<double>(r1 >> 11) + 0.5) * (1.0 / 9007199254740992.0));
            const double u2 = (static_cast<double>(r2 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            const double rad = std::sqrt(-2.0 * std::log(u1));
            const double ang = kTwoPi * u2;
            Z_T[idx++] = static_cast<float>(rad * std::cos(ang));
            if (idx < total) Z_T[idx++] = static_cast<float>(rad * std::sin(ang));
        }
    }

    // 2. Initial range sketch Y_T = (W * D^{-1} * H^{1/2} * Omega)^T -> [l x M]
    std::vector<float> Y_T(static_cast<size_t>(l) * M, 0.0f);
    apply_right_dinv_hsqrt_rows_f32(Z_T.data(), l, N, d_inv, wb, false);
    sgemm_zt_wt_f32(Z_T.data(), W, Y_T.data(), l, M, N);
    uint32_t q_cols = mgs_orthonormalize_rows_f32(Y_T.data(), l, M);
    if (q_cols == 0u) return {};

    // 3. q = 2 subspace power iterations with QR orthonormalization after every half-step
    for (uint32_t it = 0u; it < kPowerIters; ++it) {
        // Z_T [q_cols x N] = (W_eff^T * Q)^T = (Q^T * W) * D^{-1} * H^{1/2}
        sgemm_yt_w_f32(Y_T.data(), W, Z_T.data(), q_cols, M, N);
        apply_right_dinv_hsqrt_rows_f32(Z_T.data(), q_cols, N, d_inv, wb, true);
        q_cols = mgs_orthonormalize_rows_f32(Z_T.data(), q_cols, N);
        if (q_cols == 0u) return {};

        // Y_T [q_cols x M] = (W_eff * Z)^T = ((Z * H^{1/2} * D^{-1}) * W^T)
        apply_right_dinv_hsqrt_rows_f32(Z_T.data(), q_cols, N, d_inv, wb, false);
        sgemm_zt_wt_f32(Z_T.data(), W, Y_T.data(), q_cols, M, N);
        q_cols = mgs_orthonormalize_rows_f32(Y_T.data(), q_cols, M);
        if (q_cols == 0u) return {};
    }

    // 4. Form small projection B [q_cols x N] = Q^T * W_eff = ((Q^T * W) * D^{-1}) * H^{1/2}
    sgemm_yt_w_f32(Y_T.data(), W, Z_T.data(), q_cols, M, N);
    std::vector<double> B_d(static_cast<size_t>(q_cols) * N, 0.0);
    if (d_inv != nullptr) {
        for (uint32_t r = 0u; r < q_cols; ++r) {
            const float* src = Z_T.data() + static_cast<size_t>(r) * N;
            double* dst = B_d.data() + static_cast<size_t>(r) * N;
            for (uint32_t c = 0u; c < N; ++c) dst[c] = static_cast<double>(src[c]) * d_inv[c];
        }
    } else {
        const size_t bn = static_cast<size_t>(q_cols) * N;
        for (size_t idx = 0; idx < bn; ++idx) B_d[idx] = static_cast<double>(Z_T[idx]);
    }
    if (wb != nullptr && wb->F == N) {
        std::vector<double> B_w(static_cast<size_t>(q_cols) * N, 0.0);
        wb->apply_sqrt_right(B_d.data(), q_cols, B_w.data());
        B_d.swap(B_w);
    }

    // 5. Tiny [q_cols x q_cols] Gram G = B * B^T -> exact Householder + QL eigendecomposition (< 2 ms)
    std::vector<double> G(static_cast<size_t>(q_cols) * q_cols, 0.0);
    {
        auto fill_gram = [&](size_t a0, size_t a1) {
            for (size_t a = a0; a < a1; ++a) {
                const double* ba = B_d.data() + a * N;
                for (uint32_t b = static_cast<uint32_t>(a); b < q_cols; ++b) {
                    const double v = spectral::math::dot_f64(ba, B_d.data() + static_cast<size_t>(b) * N, N);
                    G[a * q_cols + b] = v;
                    G[static_cast<size_t>(b) * q_cols + a] = v;
                }
            }
        };
        auto& tp = spectral::CCXThreadPool::global();
        if (q_cols >= 32u && N >= 256u && tp.num_threads() > 1u) {
            tp.parallel_for(q_cols, [&](size_t a0, size_t a1, size_t) { fill_gram(a0, a1); });
        } else {
            fill_gram(0u, q_cols);
        }
    }

    std::vector<double> evals;
    std::vector<double> Qt;
    spectral::ops::detail::symmetric_eigen_desc_rows_f64(G, q_cols, evals, Qt);

    // 6. Recover top-k singular values S, left singular vectors U = Q * U_B, right V = S^{-1} * U_B^T * B
    const uint32_t out_k = std::min(k, q_cols);
    spectral::math::ThinSvdF64 out{};
    out.M = M;
    out.N = N;
    out.K = out_k;
    out.S.assign(out_k, 0.0);
    out.U_rows.assign(static_cast<size_t>(out_k) * M, 0.0);
    out.V_rows.assign(static_cast<size_t>(out_k) * N, 0.0);

    for (uint32_t r = 0u; r < out_k; ++r) {
        out.S[r] = std::sqrt(std::max(0.0, evals[r]));
    }

    auto recover_range = [&](size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r) {
            const double* qtr = Qt.data() + r * q_cols;
            double* ur = out.U_rows.data() + r * M;
            double* vr = out.V_rows.data() + r * N;
            for (uint32_t j = 0u; j < q_cols; ++j) {
                const double w = qtr[j];
                if (w == 0.0) continue;
                const float* qj = Y_T.data() + static_cast<size_t>(j) * M;
                const __m256d vw = _mm256_set1_pd(w);
                uint32_t i = 0u;
                for (; i + 8u <= M; i += 8u) {
                    const __m256 vq = _mm256_loadu_ps(qj + i);
                    const __m256d v0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vq));
                    const __m256d v1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vq, 1));
                    _mm256_storeu_pd(ur + i,      _mm256_fmadd_pd(vw, v0, _mm256_loadu_pd(ur + i)));
                    _mm256_storeu_pd(ur + i + 4u, _mm256_fmadd_pd(vw, v1, _mm256_loadu_pd(ur + i + 4u)));
                }
                for (; i + 4u <= M; i += 4u) {
                    const __m256d v0 = _mm256_cvtps_pd(_mm_loadu_ps(qj + i));
                    _mm256_storeu_pd(ur + i, _mm256_fmadd_pd(vw, v0, _mm256_loadu_pd(ur + i)));
                }
                for (; i < M; ++i) ur[i] += w * static_cast<double>(qj[i]);
            }
            const double sr = out.S[r];
            if (sr > 1e-12) {
                const double inv_s = 1.0 / sr;
                for (uint32_t j = 0u; j < q_cols; ++j) {
                    const double w = qtr[j] * inv_s;
                    if (w == 0.0) continue;
                    const double* bj = B_d.data() + static_cast<size_t>(j) * N;
                    const __m256d vw = _mm256_set1_pd(w);
                    uint32_t c = 0u;
                    for (; c + 4u <= N; c += 4u) {
                        _mm256_storeu_pd(vr + c, _mm256_fmadd_pd(vw, _mm256_loadu_pd(bj + c), _mm256_loadu_pd(vr + c)));
                    }
                    for (; c < N; ++c) vr[c] += w * bj[c];
                }
            }
        }
    };

    auto& tp = spectral::CCXThreadPool::global();
    if (out_k >= 8u && static_cast<uint64_t>(M + N) * out_k >= 65536ULL && tp.num_threads() > 1u) {
        tp.parallel_for(out_k, [&](size_t r0, size_t r1, size_t) { recover_range(r0, r1); });
    } else {
        recover_range(0u, out_k);
    }

    return out;
}

// Quantize rotated factors (A_rot, B_rot) via Dual-SVID + fold optional d_vlasov into l_f16
// + matrix-free Schur-Product Hadamard-Gram optimal latent scale solve + O(r^2) scalar gain calibration.
// Eliminates double[M*N] completely: reads W_cur [M x N] in float via a single parallel AVX2 SGEMM.
// Returns exact post-quantization squared metric error || (W_cur - W_hat) * H^{1/2} ||_F^2.
inline double finalize_stage_from_rotated(
    const double* A_rot, const double* B_rot,
    uint32_t M, uint32_t N, uint32_t r,
    const double* d_vlasov, // nullable [N]
    const float* W_cur,     // [M x N] row-major float
    double W_metric_norm2,
    const spectral::math::WoodburyWhitener* wb_orig,
    bool do_gain_calib,
    LittleBit2JointItqStage& st)
{
    const uint32_t words = (r + 31u) / 32u;
    st = LittleBit2JointItqStage{};
    st.rank  = r;
    st.words = words;
    st.U_bits.assign(static_cast<size_t>(M) * words, 0u);
    st.V_bits.assign(static_cast<size_t>(N) * words, 0u);
    st.h_f16.assign(M, 0u);
    st.l_f16.assign(N, 0u);
    st.g_f16.assign(r, 0u);

    // Multi-Scale Dual-SVID on A_rot and B_rot
    std::vector<double> h_d, gu_d, l_d, gv_d;
    factorize_abs_dual_svid(A_rot, M, r, h_d, gu_d);
    factorize_abs_dual_svid(B_rot, N, r, l_d, gv_d);

    // Fold Vlasov-Landau symplectic equilibration d_vlasov[N] directly into l_d[N] (zero extra wire bytes!)
    if (d_vlasov != nullptr) {
        __m256d vl2 = _mm256_setzero_pd();
        uint32_t j = 0u;
        for (; j + 4u <= N; j += 4u) {
            const __m256d vl = _mm256_mul_pd(_mm256_loadu_pd(l_d.data() + j), _mm256_loadu_pd(d_vlasov + j));
            _mm256_storeu_pd(l_d.data() + j, vl);
            vl2 = _mm256_fmadd_pd(vl, vl, vl2);
        }
        const __m128d lo = _mm256_castpd256_pd128(vl2);
        const __m128d hi = _mm256_extractf128_pd(vl2, 1);
        const __m128d s2 = _mm_add_pd(lo, hi);
        double l2 = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
        for (; j < N; ++j) {
            l_d[j] *= d_vlasov[j];
            l2 += l_d[j] * l_d[j];
        }
        const double l_rms = std::sqrt(l2 / static_cast<double>(N));
        if (l_rms > 1e-30) {
            const double inv = 1.0 / l_rms;
            const __m256d v_inv = _mm256_set1_pd(inv);
            j = 0u;
            for (; j + 4u <= N; j += 4u) {
                _mm256_storeu_pd(l_d.data() + j, _mm256_mul_pd(_mm256_loadu_pd(l_d.data() + j), v_inv));
            }
            for (; j < N; ++j) l_d[j] *= inv;
            const __m256d v_rms = _mm256_set1_pd(l_rms);
            uint32_t k = 0u;
            for (; k + 4u <= r; k += 4u) {
                _mm256_storeu_pd(gv_d.data() + k, _mm256_mul_pd(_mm256_loadu_pd(gv_d.data() + k), v_rms));
            }
            for (; k < r; ++k) gv_d[k] *= l_rms;
        }
    }

    std::vector<double> g_d(r, 0.0);
    double max_g = 0.0;
    for (uint32_t k = 0; k < r; ++k) {
        g_d[k] = gu_d[k] * gv_d[k];
        max_g = std::max(max_g, std::abs(g_d[k]));
    }

    // Balance dynamic range across (h, l, g) to prevent FP16 underflow/overflow
    if (max_g > 0.0 && (max_g < 1e-2 || max_g > 1e3)) {
        const double s = std::sqrt(max_g);
        const double inv_s2 = 1.0 / max_g;
        for (uint32_t i = 0; i < M; ++i) h_d[i] *= s;
        for (uint32_t j = 0; j < N; ++j) l_d[j] *= s;
        for (uint32_t k = 0; k < r; ++k) g_d[k] *= inv_s2;
    }

    // Quantize h, l to FP16 and bit-pack U_b, V_b into uint32_t words
    std::vector<double> h_q(M), l_q(N);
    for (uint32_t i = 0; i < M; ++i) {
        st.h_f16[i] = spectral::simd::float_to_f16(static_cast<float>(h_d[i]));
        h_q[i] = static_cast<double>(spectral::simd::f16_to_float(st.h_f16[i]));
        const double* ai = A_rot + static_cast<size_t>(i) * r;
        uint32_t* u_row = st.U_bits.data() + static_cast<size_t>(i) * words;
        for (uint32_t k = 0; k < r; ++k) {
            if (ai[k] >= 0.0) u_row[k >> 5u] |= (1u << (k & 31u));
        }
    }
    for (uint32_t j = 0; j < N; ++j) {
        st.l_f16[j] = spectral::simd::float_to_f16(static_cast<float>(l_d[j]));
        l_q[j] = static_cast<double>(spectral::simd::f16_to_float(st.l_f16[j]));
        const double* bj = B_rot + static_cast<size_t>(j) * r;
        uint32_t* v_row = st.V_bits.data() + static_cast<size_t>(j) * words;
        for (uint32_t k = 0; k < r; ++k) {
            if (bj[k] >= 0.0) v_row[k >> 5u] |= (1u << (k & 31u));
        }
    }

    // Matrix-free Schur-Product Hadamard-Gram optimal latent scale solve for g[0..r-1]:
    // Minimizes || (W_cur - diag(h_q) U_b diag(g) V_b^T diag(l_q)) H^{1/2} ||_F^2
    // via (G_U (*) G_V + ridge * I) * g = rhs, where rhs[a] = <U_eff[a]^T * W_cur, V_eff[a] * H>
    double err_sq = W_metric_norm2;
    {
        std::vector<double> U_eff(static_cast<size_t>(r) * M, 0.0); // [r x M]
        std::vector<float>  U_rm(static_cast<size_t>(M) * r, 0.0f); // [M x r] float for fast U^T * W
        std::vector<double> V_eff(static_cast<size_t>(r) * N, 0.0); // [r x N]
        for (uint32_t i = 0; i < M; ++i) {
            const uint32_t* ub = st.U_bits.data() + static_cast<size_t>(i) * words;
            const double hi = h_q[i];
            const float hif = static_cast<float>(hi);
            float* urm = U_rm.data() + static_cast<size_t>(i) * r;
            for (uint32_t k = 0; k < r; ++k) {
                const bool bit = ((ub[k >> 5u] >> (k & 31u)) & 1u) != 0u;
                U_eff[static_cast<size_t>(k) * M + i] = bit ? hi : -hi;
                urm[k] = bit ? hif : -hif;
            }
        }
        for (uint32_t j = 0; j < N; ++j) {
            const uint32_t* vb = st.V_bits.data() + static_cast<size_t>(j) * words;
            const double lj = l_q[j];
            for (uint32_t k = 0; k < r; ++k) {
                const bool bit = ((vb[k >> 5u] >> (k & 31u)) & 1u) != 0u;
                V_eff[static_cast<size_t>(k) * N + j] = bit ? lj : -lj;
            }
        }

        std::vector<double> V_w, V_h_buf;
        const double* V_metric = V_eff.data();
        const double* V_h = V_eff.data();
        if (wb_orig && wb_orig->F == N) {
            V_w.resize(static_cast<size_t>(r) * N);
            wb_orig->apply_sqrt_right(V_eff.data(), r, V_w.data());
            V_metric = V_w.data();
            V_h_buf.resize(static_cast<size_t>(r) * N);
            wb_orig->apply_sqrt_right(V_metric, r, V_h_buf.data());
            V_h = V_h_buf.data();
        }

        // Single parallel AVX2 SGEMM: UW [r x N] = U_eff [r x M] * W_cur [M x N]
        std::vector<float> UW(static_cast<size_t>(r) * N, 0.0f);
        sgemm_yrmt_w_f32(U_rm.data(), W_cur, UW.data(), r, M, N);

        std::vector<double> Gram(static_cast<size_t>(r) * r, 0.0);
        std::vector<double> rhs(r, 0.0);
        auto compute_gram_rhs = [&](size_t a0, size_t a1) {
            for (size_t a = a0; a < a1; ++a) {
                const double* ua = U_eff.data() + a * M;
                const double* va = V_metric + a * N;
                for (uint32_t b = static_cast<uint32_t>(a); b < r; ++b) {
                    const double gu = spectral::math::dot_f64(ua, U_eff.data() + static_cast<size_t>(b) * M, M);
                    const double gv = spectral::math::dot_f64(va, V_metric + static_cast<size_t>(b) * N, N);
                    const double val = gu * gv;
                    Gram[a * r + b] = val;
                    Gram[static_cast<size_t>(b) * r + a] = val;
                }
                const float* uwa = UW.data() + a * N;
                const double* vha = V_h + a * N;
                __m256d vacc0 = _mm256_setzero_pd();
                __m256d vacc1 = _mm256_setzero_pd();
                uint32_t c = 0u;
                for (; c + 8u <= N; c += 8u) {
                    const __m256 vu = _mm256_loadu_ps(uwa + c);
                    vacc0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(vu)), _mm256_loadu_pd(vha + c),      vacc0);
                    vacc1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(vu, 1)), _mm256_loadu_pd(vha + c + 4u), vacc1);
                }
                const __m256d vs = _mm256_add_pd(vacc0, vacc1);
                const __m128d lo = _mm256_castpd256_pd128(vs);
                const __m128d hi = _mm256_extractf128_pd(vs, 1);
                const __m128d s2 = _mm_add_pd(lo, hi);
                double acc = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
                for (; c < N; ++c) acc += static_cast<double>(uwa[c]) * vha[c];
                rhs[a] = acc;
            }
        };
        auto& tp = spectral::CCXThreadPool::global();
        if (r >= 32u && (M + N) >= 512u && tp.num_threads() > 1u) {
            tp.parallel_for(r, [&](size_t a0, size_t a1, size_t) { compute_gram_rhs(a0, a1); });
        } else {
            compute_gram_rhs(0u, r);
        }

        double diag_sum = 0.0;
        for (uint32_t a = 0; a < r; ++a) diag_sum += Gram[static_cast<size_t>(a) * r + a];
        const double mean_diag = diag_sum / static_cast<double>(std::max<uint32_t>(1u, r));
        if (mean_diag > 1e-24) {
            const double ridge = 1e-5 * mean_diag;
            std::vector<double> L_gram;
            if (spectral::math::cholesky_f64(Gram.data(), r, L_gram, ridge)) {
                std::vector<double> g_opt(r, 0.0);
                spectral::math::cholesky_solve_f64(L_gram.data(), r, rhs.data(), 1u, g_opt.data());
                bool finite_ok = true;
                for (uint32_t k = 0; k < r; ++k) {
                    if (!std::isfinite(g_opt[k])) { finite_ok = false; break; }
                }
                if (finite_ok) g_d = std::move(g_opt);
            }
        }

        // Quantize g_d to FP16 and compute exact post-quantization quadratic form
        std::vector<double> g_q(r, 0.0);
        auto eval_lin_quad = [&]() -> std::pair<double, double> {
            double lin = 0.0, quad = 0.0;
            for (uint32_t a = 0; a < r; ++a) {
                lin += g_q[a] * rhs[a];
                const double* ga = Gram.data() + static_cast<size_t>(a) * r;
                double g_row = 0.0;
                for (uint32_t b = 0; b < r; ++b) g_row += ga[b] * g_q[b];
                quad += g_q[a] * g_row;
            }
            return {lin, quad};
        };

        for (uint32_t k = 0; k < r; ++k) {
            st.g_f16[k] = spectral::simd::float_to_f16(static_cast<float>(g_d[k]));
            g_q[k] = static_cast<double>(spectral::simd::f16_to_float(st.g_f16[k]));
        }
        auto [lin, quad] = eval_lin_quad();

        // Exact O(r^2) optimal global scalar gain calibration (zero [M x N] allocations!)
        if (do_gain_calib && quad > 1e-24) {
            const double alpha = lin / quad;
            if (std::isfinite(alpha) && alpha > 0.2 && alpha < 5.0 && std::abs(alpha - 1.0) > 1e-3) {
                for (uint32_t k = 0; k < r; ++k) {
                    const float gk = spectral::simd::f16_to_float(st.g_f16[k]);
                    st.g_f16[k] = spectral::simd::float_to_f16(static_cast<float>(static_cast<double>(gk) * alpha));
                    g_q[k] = static_cast<double>(spectral::simd::f16_to_float(st.g_f16[k]));
                }
                auto [lin2, quad2] = eval_lin_quad();
                lin = lin2;
                quad = quad2;
            }
        }
        err_sq = std::max(0.0, W_metric_norm2 - 2.0 * lin + quad);
    }
    return err_sq;
}

// Build Joint-ITQ + Dual-SVID stage from a precomputed thin SVD (eliminates redundant SVD calls)
inline LittleBit2JointItqStage fit_stage_from_svd(
    const spectral::math::ThinSvdF64& svd,
    const float* W_cur, uint32_t M, uint32_t N, uint32_t req_rank,
    const double* d_vlasov, // nullable [N]
    const spectral::math::WoodburyWhitener* wb_svd,
    const spectral::math::WoodburyWhitener* wb_orig,
    double W_metric_norm2,
    uint32_t itq_iters, uint64_t seed,
    bool enable_clifford_e8,
    bool do_gain_calib,
    bool* used_clifford_e8_out = nullptr,
    double* err_sq_out = nullptr)
{
    if (used_clifford_e8_out) *used_clifford_e8_out = false;
    if (err_sq_out) *err_sq_out = W_metric_norm2;
    LittleBit2JointItqStage st{};
    const uint32_t r = std::min(req_rank, svd.K);
    if (r == 0u || !W_cur) return st;

    // Build balanced factors A = U_r * sqrt(S_r) [M x r] and B = V_unw * sqrt(S_r) [N x r]
    std::vector<double> V_rows_eff;
    const double* V_rows_ptr = svd.V_rows.data();
    if (wb_svd && wb_svd->F == N) {
        V_rows_eff.resize(static_cast<size_t>(r) * N);
        wb_svd->apply_inv_sqrt_right(svd.V_rows.data(), r, V_rows_eff.data());
        V_rows_ptr = V_rows_eff.data();
    }

    const uint32_t P = M + N;
    std::vector<double> Z(static_cast<size_t>(P) * r, 0.0);
    for (uint32_t k = 0; k < r; ++k) {
        const double sk = std::max(0.0, svd.S[k]);
        const double* uk = svd.U_rows.data() + static_cast<size_t>(k) * M;
        const double* vk = V_rows_ptr + static_cast<size_t>(k) * N;
        double v_norm = 1.0;
        if (wb_svd && wb_svd->F == N) {
            v_norm = std::sqrt(std::max(0.0, spectral::math::dot_f64(vk, vk, N)));
        }
        const double s_eff = sk * v_norm;
        const double root_s = std::sqrt(s_eff);
        const double inv_vn = (v_norm > 1e-30) ? (1.0 / v_norm) : 0.0;
        for (uint32_t i = 0; i < M; ++i) {
            Z[static_cast<size_t>(i) * r + k] = uk[i] * root_s;
        }
        for (uint32_t j = 0; j < N; ++j) {
            Z[static_cast<size_t>(M + j) * r + k] = (vk[j] * inv_vn) * root_s;
        }
    }

    std::vector<double> ZR;
    const bool use_e8 = enable_clifford_e8 && (r >= 8u);
    run_joint_itq_procrustes(Z.data(), P, r, itq_iters, seed, use_e8, ZR);
    const double err_sq = finalize_stage_from_rotated(
        ZR.data(), ZR.data() + static_cast<size_t>(M) * r,
        M, N, r, d_vlasov, W_cur, W_metric_norm2, wb_orig, do_gain_calib, st);
    if (use_e8 && used_clifford_e8_out) *used_clifford_e8_out = true;
    if (err_sq_out) *err_sq_out = err_sq;
    return st;
}

// Reconstruct / accumulate / subtract one stage into out_W [M x N] (parallel AVX2 FMA)
inline void dequantize_stage(const LittleBit2JointItqStage& st, uint32_t M, uint32_t N,
                             float* out_W, bool accumulate, bool subtract = false) noexcept {
    if (!accumulate) std::fill(out_W, out_W + static_cast<size_t>(M) * N, 0.0f);
    if (!st.active() || M == 0u || N == 0u) return;

    const uint32_t r = st.rank;
    const uint32_t words = st.words;
    std::vector<float> V_eff(static_cast<size_t>(r) * N);
    std::vector<float> g_f(r);
    for (uint32_t k = 0; k < r; ++k) g_f[k] = spectral::simd::f16_to_float(st.g_f16[k]);

    for (uint32_t c = 0; c < N; ++c) {
        const float lc = spectral::simd::f16_to_float(st.l_f16[c]);
        const uint32_t* vb = st.V_bits.data() + static_cast<size_t>(c) * words;
        for (uint32_t k = 0; k < r; ++k) {
            const bool bit = ((vb[k >> 5u] >> (k & 31u)) & 1u) != 0u;
            V_eff[static_cast<size_t>(k) * N + c] = (bit ? lc : -lc) * g_f[k];
        }
    }

    const float sign_mul = subtract ? -1.0f : 1.0f;
    auto run_rows = [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
            float* dst = out_W + i * N;
            const float hi = spectral::simd::f16_to_float(st.h_f16[i]) * sign_mul;
            const uint32_t* ub = st.U_bits.data() + i * words;
            for (uint32_t k = 0; k < r; ++k) {
                const bool bit = ((ub[k >> 5u] >> (k & 31u)) & 1u) != 0u;
                const float s = bit ? hi : -hi;
                const __m256 vs = _mm256_set1_ps(s);
                const float* vk = V_eff.data() + static_cast<size_t>(k) * N;
                uint32_t c = 0u;
                for (; c + 8u <= N; c += 8u) {
                    _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(vs, _mm256_loadu_ps(vk + c), _mm256_loadu_ps(dst + c)));
                }
                for (; c < N; ++c) dst[c] += s * vk[c];
            }
        }
    };

    auto& tp = spectral::CCXThreadPool::global();
    if (static_cast<uint64_t>(M) * N >= 65536ULL && tp.num_threads() > 1u) {
        tp.parallel_for(M, [&](size_t i0, size_t i1, size_t) { run_rows(i0, i1); });
    } else {
        run_rows(0u, M);
    }
}

// Zero-alloc 4-accumulator AVX2 bit-packed GEMV for one stage
inline void gemv_stage_avx2(const LittleBit2JointItqStage& st, uint32_t M, uint32_t N,
                            const float* __restrict x, float* __restrict y,
                            float* __restrict z_buf, bool accumulate) noexcept {
    if (!st.active() || M == 0u || N == 0u) {
        if (!accumulate) std::fill(y, y + M, 0.0f);
        return;
    }

    const uint32_t r     = st.rank;
    const uint32_t words = st.words;
    const uint32_t r_pad = words * 32u;

    const __m256i v_zero  = _mm256_setzero_si256();
    const __m256i v_sign  = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256i v_bits0 = _mm256_setr_epi32(1 << 0,  1 << 1,  1 << 2,  1 << 3,
                                              1 << 4,  1 << 5,  1 << 6,  1 << 7);
    const __m256i v_bits1 = _mm256_setr_epi32(1 << 8,  1 << 9,  1 << 10, 1 << 11,
                                              1 << 12, 1 << 13, 1 << 14, 1 << 15);
    const __m256i v_bits2 = _mm256_setr_epi32(1 << 16, 1 << 17, 1 << 18, 1 << 19,
                                              1 << 20, 1 << 21, 1 << 22, 1 << 23);
    const __m256i v_bits3 = _mm256_setr_epi32(1 << 24, 1 << 25, 1 << 26, 1 << 27,
                                              1 << 28, 1 << 29, 1 << 30, static_cast<int>(1u << 31));
    const __m256  v_one   = _mm256_set1_ps(1.0f);

    // Stage 1: z[r_pad] = V_b^T * (l * x) using 4 register accumulators per 32-bit word
    for (uint32_t w = 0u; w < words; ++w) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (uint32_t c = 0u; c < N; ++c) {
            const float xl = x[c] * spectral::simd::f16_to_float(st.l_f16[c]);
            const __m256 v_xl = _mm256_set1_ps(xl);
            const uint32_t bits = st.V_bits[static_cast<size_t>(c) * words + w];
            const __m256i vw = _mm256_set1_epi32(static_cast<int>(bits));

            const __m256 m0 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits0), v_zero), v_sign));
            const __m256 m1 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits1), v_zero), v_sign));
            const __m256 m2 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits2), v_zero), v_sign));
            const __m256 m3 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits3), v_zero), v_sign));

            acc0 = _mm256_add_ps(acc0, _mm256_xor_ps(v_xl, m0));
            acc1 = _mm256_add_ps(acc1, _mm256_xor_ps(v_xl, m1));
            acc2 = _mm256_add_ps(acc2, _mm256_xor_ps(v_xl, m2));
            acc3 = _mm256_add_ps(acc3, _mm256_xor_ps(v_xl, m3));
        }
        float* zp = z_buf + static_cast<size_t>(w) * 32u;
        _mm256_storeu_ps(zp + 0u,  acc0);
        _mm256_storeu_ps(zp + 8u,  acc1);
        _mm256_storeu_ps(zp + 16u, acc2);
        _mm256_storeu_ps(zp + 24u, acc3);
    }

    // Scale z[0..r) by g_f16[0..r) and zero padding [r..r_pad)
    uint32_t k = 0u;
    for (; k + 8u <= r; k += 8u) {
        const __m256 vg = spectral::simd::unpack_f16x8_avx2(st.g_f16.data() + k);
        _mm256_storeu_ps(z_buf + k, _mm256_mul_ps(_mm256_loadu_ps(z_buf + k), vg));
    }
    for (; k < r; ++k) {
        z_buf[k] *= spectral::simd::f16_to_float(st.g_f16[k]);
    }
    for (; k < r_pad; ++k) {
        z_buf[k] = 0.0f;
    }

    // Stage 2: y[M] (+)= h[M] * (U_b * z) with 4-accumulator AVX2 FMA
    for (uint32_t i = 0u; i < M; ++i) {
        const uint32_t* ub = st.U_bits.data() + static_cast<size_t>(i) * words;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (uint32_t w = 0u; w < words; ++w) {
            const __m256i vw = _mm256_set1_epi32(static_cast<int>(ub[w]));
            const float* zp = z_buf + static_cast<size_t>(w) * 32u;

            const __m256 s0 = _mm256_xor_ps(v_one, _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits0), v_zero), v_sign)));
            const __m256 s1 = _mm256_xor_ps(v_one, _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits1), v_zero), v_sign)));
            const __m256 s2 = _mm256_xor_ps(v_one, _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits2), v_zero), v_sign)));
            const __m256 s3 = _mm256_xor_ps(v_one, _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits3), v_zero), v_sign)));

            acc0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(zp + 0u),  acc0);
            acc1 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(zp + 8u),  acc1);
            acc2 = _mm256_fmadd_ps(s2, _mm256_loadu_ps(zp + 16u), acc2);
            acc3 = _mm256_fmadd_ps(s3, _mm256_loadu_ps(zp + 24u), acc3);
        }
        const __m256 sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        const float val = spectral::simd::hsum256_ps(sum) * spectral::simd::f16_to_float(st.h_f16[i]);
        if (accumulate) y[i] += val;
        else            y[i]  = val;
    }
}

inline void gemv_stage_scalar(const LittleBit2JointItqStage& st, uint32_t M, uint32_t N,
                              const float* x, float* y, bool accumulate) noexcept {
    if (!st.active() || M == 0u || N == 0u) {
        if (!accumulate) std::fill(y, y + M, 0.0f);
        return;
    }
    const uint32_t r = st.rank;
    const uint32_t words = st.words;
    std::vector<float> z(r, 0.0f);

    for (uint32_t c = 0u; c < N; ++c) {
        const float xl = x[c] * spectral::simd::f16_to_float(st.l_f16[c]);
        const uint32_t* vb = st.V_bits.data() + static_cast<size_t>(c) * words;
        for (uint32_t k = 0u; k < r; ++k) {
            const bool bit = ((vb[k >> 5u] >> (k & 31u)) & 1u) != 0u;
            z[k] += bit ? xl : -xl;
        }
    }
    for (uint32_t k = 0u; k < r; ++k) {
        z[k] *= spectral::simd::f16_to_float(st.g_f16[k]);
    }
    for (uint32_t i = 0u; i < M; ++i) {
        const uint32_t* ub = st.U_bits.data() + static_cast<size_t>(i) * words;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < r; ++k) {
            const bool bit = ((ub[k >> 5u] >> (k & 31u)) & 1u) != 0u;
            acc += bit ? z[k] : -z[k];
        }
        const float val = acc * spectral::simd::f16_to_float(st.h_f16[i]);
        if (accumulate) y[i] += val;
        else            y[i]  = val;
    }
}

} // namespace lb2j_detail

struct LittleBit2JointItqOp {
    static constexpr char     kMagic[4]          = {'L', 'B', '2', 'J'};
    static constexpr uint16_t kVersionV2         = 2u;
    static constexpr uint16_t kVersion           = 3u;
    static constexpr uint16_t kFlagStage2        = 1u << 0;
    static constexpr uint16_t kFlagWhitened      = 1u << 1;
    static constexpr uint16_t kFlagCliffordE8Itq = 1u << 2;
    static constexpr uint16_t kFlagVlasovEquil   = 1u << 3;
    static constexpr uint16_t kFlagAdaptiveSplit = 1u << 4;
    static constexpr size_t   kHeaderBytes       = 32u;
    static constexpr size_t   kFooterBytes       = 8u; // uint32_t wire_bytes + uint32_t crc32c

    uint32_t rows      = 0u;
    uint32_t cols      = 0u;
    uint16_t version   = kVersion;
    uint16_t flags     = 0u;
    uint32_t itq_iters = 12u;

    LittleBit2JointItqStage stage1{};
    LittleBit2JointItqStage stage2{};

    static constexpr size_t stage_wire_bytes(uint32_t M, uint32_t N, uint32_t r) noexcept {
        if (r == 0u) return 0u;
        const size_t words = (static_cast<size_t>(r) + 31u) / 32u;
        return static_cast<size_t>(M + N + r) * sizeof(uint16_t)
             + static_cast<size_t>(M + N) * words * sizeof(uint32_t);
    }

    static constexpr size_t expected_wire_bytes(uint32_t M, uint32_t N, uint32_t r1, uint32_t r2) noexcept {
        return kHeaderBytes + stage_wire_bytes(M, N, r1) + stage_wire_bytes(M, N, r2) + kFooterBytes;
    }

    size_t wire_bytes() const noexcept {
        return expected_wire_bytes(rows, cols, stage1.rank, stage2.rank);
    }

    size_t scratch_floats_required() const noexcept {
        return static_cast<size_t>(std::max(stage1.r_pad(), stage2.r_pad()));
    }

    bool valid() const noexcept {
        return rows > 0u && cols > 0u && stage1.active();
    }

    // F1 Active-Aero Adaptive Curvature Split:
    // Allocates (r1, r2) strictly <= budget based on empirical spectral tail fraction f_tail,
    // packing 32-bit bit-words densely to avoid wasting bit-plane capacity.
    static void select_adaptive_curvature_split(
        uint32_t M, uint32_t N, size_t budget, double f_tail,
        uint32_t& r1_out, uint32_t& r2_out) noexcept
    {
        const uint32_t max_r = (static_cast<uint64_t>(M) * N > 4ULL * 1024ULL * 1024ULL) ? std::min<uint32_t>(std::min(M, N), 256u) : std::min(M, N);
        r1_out = 1u;
        r2_out = 0u;

        // Target Stage-2 share of total rank rises smoothly with spectral tail energy:
        // steep power-law spectrum (low f_tail) -> ~0.20; flat heavy-tailed spectrum -> ~0.38
        const double target_rho2 = std::clamp(0.18 + 0.22 * f_tail, 0.18, 0.38);

        const uint32_t max_w = (max_r + 31u) / 32u;
        uint32_t best_r1 = 0u;
        uint32_t best_r2 = 0u;
        double   best_score = -1e30;

        for (uint32_t w1 = 1u; w1 <= max_w; ++w1) {
            const uint32_t r1_min = (w1 == 1u) ? 8u : ((w1 - 1u) * 32u + 1u);
            const uint32_t r1_cap = std::min(max_r, w1 * 32u);
            if (r1_min > r1_cap) continue;
            for (uint32_t w2 = 1u; w2 <= max_w; ++w2) {
                const uint32_t r2_min = (w2 == 1u) ? 2u : ((w2 - 1u) * 32u + 1u);
                const uint32_t r2_cap = std::min(max_r, w2 * 32u);
                if (r2_min > r2_cap) continue;
                if (expected_wire_bytes(M, N, r1_min, r2_min) > budget) continue;

                // Remaining bytes go to FP16 latent scales g_f16 (2 bytes per rank) inside the already-paid words!
                const size_t rem_bytes = budget - expected_wire_bytes(M, N, r1_min, r2_min);
                const uint32_t extra_ranks = static_cast<uint32_t>(rem_bytes / sizeof(uint16_t));

                // Fill Stage 1 and Stage 2 up to their 32-bit word capacities honoring target_rho2
                const uint32_t cap1_extra = r1_cap - r1_min;
                const uint32_t cap2_extra = r2_cap - r2_min;
                uint32_t c_r1 = r1_min;
                uint32_t c_r2 = r2_min;
                if (extra_ranks >= cap1_extra + cap2_extra) {
                    c_r1 = r1_cap;
                    c_r2 = r2_cap;
                } else {
                    const uint32_t total_r = r1_min + r2_min + extra_ranks;
                    const uint32_t desired_r2 = static_cast<uint32_t>(std::lround(target_rho2 * static_cast<double>(total_r)));
                    c_r2 = std::clamp(desired_r2, r2_min, std::min(r2_cap, r2_min + extra_ranks));
                    const uint32_t used2 = c_r2 - r2_min;
                    c_r1 = std::min(r1_cap, r1_min + (extra_ranks - used2));
                    // Give any leftover back to c_r2
                    const uint32_t used1 = c_r1 - r1_min;
                    if (used1 + used2 < extra_ranks) {
                        c_r2 = std::min(r2_cap, c_r2 + (extra_ranks - used1 - used2));
                    }
                }
                if (c_r1 < 8u || c_r2 < 2u || c_r2 > c_r1) continue;
                if (expected_wire_bytes(M, N, c_r1, c_r2) > budget) continue;

                const double total_r = static_cast<double>(c_r1 + c_r2);
                const double rho2 = static_cast<double>(c_r2) / total_r;
                // Prioritize higher total effective rank, with smooth F1 aero penalty for deviation from target_rho2
                const double score = total_r - 12.0 * std::abs(rho2 - target_rho2);
                if (score > best_score) {
                    best_score = score;
                    best_r1 = c_r1;
                    best_r2 = c_r2;
                }
            }
        }

        if (best_r1 >= 8u) {
            r1_out = best_r1;
            r2_out = best_r2;
            return;
        }
        // Fallback: single-stage path maximizing r1 strictly <= budget
        for (uint32_t cand = max_r; cand >= 1u; --cand) {
            if (expected_wire_bytes(M, N, cand, 0u) <= budget) {
                r1_out = cand;
                r2_out = 0u;
                return;
            }
        }
    }

    // Fit LittleBit-2 Joint-ITQ + Dual-SVID + 2-Stage Residual:
    //   - Matrix-Free Randomized Range Finder (HMT, p=16, q=2) with zero double[M*N] allocations
    //   - Reuses Stage-1 randomized singular values S directly for adaptive curvature/rank decision
    //   - Single-copy float residual update (in-place subtraction) for Stage 2
    //   enable_v3_frontier == true  (default): LB2J v3 (Vlasov-Landau + Clifford-E8 Voronoi ITQ + F1 Adaptive Curvature Split + Wyner-Ziv Residual)
    //   enable_v3_frontier == false (legacy) : LB2J v2 (standard hypercube Joint-ITQ + fixed r/4 split)
    static LittleBit2JointItqOp fit_joint_itq(
        const float* W, uint32_t M, uint32_t N,
        const float* X_cal = nullptr, uint32_t T = 0u,
        size_t target_budget_bytes = 0u,
        uint32_t itq_iterations = 12u,
        bool enable_v3_frontier = true)
    {
        LittleBit2JointItqOp op{};
        if (!W || M == 0u || N == 0u) return op;
        op.rows      = M;
        op.cols      = N;
        op.version   = enable_v3_frontier ? kVersion : kVersionV2;
        op.itq_iters = std::clamp(itq_iterations, 10u, 12u);

        // Resolve budget: default to ~12x compression vs FP16 if target_budget_bytes == 0
        const size_t min_valid_bytes = expected_wire_bytes(M, N, 1u, 0u);
        size_t budget = target_budget_bytes;
        if (budget == 0u) {
            const size_t fp16_bytes = static_cast<size_t>(M) * N * 2u;
            budget = std::max(min_valid_bytes, fp16_bytes / 12u);
        }

        // Optional WoodburyWhitener with Marchenko-Pastur shrinkage lambda >= 0.05
        spectral::math::WoodburyWhitener wb{};
        const spectral::math::WoodburyWhitener* wb_ptr = nullptr;
        std::vector<double> X64;
        std::vector<double> H_diag;
        double mp_lambda = 0.05;
        if (X_cal != nullptr && T > 0u) {
            const double aspect = static_cast<double>(N) / static_cast<double>(T);
            mp_lambda = std::clamp(0.05 + 0.02 * std::min(aspect, 5.0), 0.05, 0.25);
            X64.resize(static_cast<size_t>(T) * N);
            H_diag.assign(N, 0.0);
            for (uint32_t t = 0u; t < T; ++t) {
                const float* xt = X_cal + static_cast<size_t>(t) * N;
                double* dst = X64.data() + static_cast<size_t>(t) * N;
                uint32_t j = 0u;
                for (; j + 8u <= N; j += 8u) {
                    const __m256 vf = _mm256_loadu_ps(xt + j);
                    const __m256d vd0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vf));
                    const __m256d vd1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vf, 1));
                    _mm256_storeu_pd(dst + j,      vd0);
                    _mm256_storeu_pd(dst + j + 4u, vd1);
                    _mm256_storeu_pd(H_diag.data() + j,      _mm256_fmadd_pd(vd0, vd0, _mm256_loadu_pd(H_diag.data() + j)));
                    _mm256_storeu_pd(H_diag.data() + j + 4u, _mm256_fmadd_pd(vd1, vd1, _mm256_loadu_pd(H_diag.data() + j + 4u)));
                }
                for (; j + 4u <= N; j += 4u) {
                    const __m256d vd = _mm256_cvtps_pd(_mm_loadu_ps(xt + j));
                    _mm256_storeu_pd(dst + j, vd);
                    _mm256_storeu_pd(H_diag.data() + j, _mm256_fmadd_pd(vd, vd, _mm256_loadu_pd(H_diag.data() + j)));
                }
                for (; j < N; ++j) {
                    const double v = static_cast<double>(xt[j]);
                    dst[j] = v;
                    H_diag[j] += v * v;
                }
            }
            const double inv_t = 1.0 / static_cast<double>(T);
            {
                const __m256d v_inv_t = _mm256_set1_pd(inv_t);
                const __m256d v_lam   = _mm256_set1_pd(mp_lambda);
                uint32_t j = 0u;
                for (; j + 4u <= N; j += 4u) {
                    const __m256d vh = _mm256_loadu_pd(H_diag.data() + j);
                    _mm256_storeu_pd(H_diag.data() + j, _mm256_fmadd_pd(vh, v_inv_t, v_lam));
                }
                for (; j < N; ++j) H_diag[j] = H_diag[j] * inv_t + mp_lambda;
            }
            spectral::ops::detail::woodbury_init_fast(wb, X64.data(), T, N, mp_lambda);
            wb_ptr = &wb;
            op.flags |= kFlagWhitened;
        }

        const uint32_t max_r = (static_cast<uint64_t>(M) * N > 4ULL * 1024ULL * 1024ULL) ? std::min<uint32_t>(std::min(M, N), 256u) : std::min(M, N);
        const double* hdiag_ptr = H_diag.empty() ? nullptr : H_diag.data();
        const uint64_t seed1 = (static_cast<uint64_t>(M) << 32u) ^ static_cast<uint64_t>(N) ^ 0x4C42324AULL;

        // Prepare Stage-1 Vlasov-Landau equilibration & whitener once (matrix-free, zero double[M*N]!)
        std::vector<double> d_vlasov1, d_inv1;
        spectral::math::WoodburyWhitener wb_eq1{};
        const spectral::math::WoodburyWhitener* wb_svd1 = wb_ptr;
        if (enable_v3_frontier) {
            d_vlasov1 = lb2j_detail::compute_vlasov_equilibration(W, M, N, hdiag_ptr);
            d_inv1.resize(N);
            {
                const __m256d vone = _mm256_set1_pd(1.0);
                uint32_t j = 0u;
                for (; j + 4u <= N; j += 4u) {
                    _mm256_storeu_pd(d_inv1.data() + j, _mm256_div_pd(vone, _mm256_loadu_pd(d_vlasov1.data() + j)));
                }
                for (; j < N; ++j) d_inv1[j] = 1.0 / d_vlasov1[j];
            }
            if (wb_ptr && !X64.empty() && T > 0u) {
                std::vector<double> X_eq(static_cast<size_t>(T) * N);
                for (uint32_t t = 0u; t < T; ++t) {
                    const double* xt = X64.data() + static_cast<size_t>(t) * N;
                    double* dst = X_eq.data() + static_cast<size_t>(t) * N;
                    uint32_t j = 0u;
                    for (; j + 4u <= N; j += 4u) {
                        _mm256_storeu_pd(dst + j, _mm256_mul_pd(_mm256_loadu_pd(xt + j), _mm256_loadu_pd(d_vlasov1.data() + j)));
                    }
                    for (; j < N; ++j) dst[j] = xt[j] * d_vlasov1[j];
                }
                spectral::ops::detail::woodbury_init_fast(wb_eq1, X_eq.data(), T, N, mp_lambda);
                wb_svd1 = &wb_eq1;
            } else {
                wb_svd1 = nullptr;
            }
        }

        uint32_t r1 = 1u;
        uint32_t r2 = 0u;
        spectral::math::ThinSvdF64 svd1{};
        double e_total_svd1 = 0.0;

        if (enable_v3_frontier) {
            // Determine upper-bound Stage-1 rank across curvature range [0, 1] so ONE SVD suffices
            uint32_t r1_probe = std::clamp(max_r / 16u, 4u, std::min<uint32_t>(16u, max_r));
            for (double f_cand : {0.0, 0.25, 0.5, 0.75, 1.0}) {
                uint32_t cr1 = 1u, cr2 = 0u;
                select_adaptive_curvature_split(M, N, budget, f_cand, cr1, cr2);
                r1_probe = std::max(r1_probe, cr1);
            }
            r1_probe = std::min(r1_probe, max_r);

            // Single Stage-1 matrix-free randomized SVD: reuse S directly for curvature/rank decision!
            svd1 = lb2j_detail::randomized_thin_svd_f32(
                W, M, N, r1_probe, d_inv1.data(), wb_svd1, seed1, &e_total_svd1);

            const uint32_t k_lead = std::clamp(max_r / 16u, 4u, std::min<uint32_t>(16u, max_r));
            double e_lead = 0.0;
            for (uint32_t k = 0u; k < std::min(k_lead, svd1.K); ++k) {
                e_lead += svd1.S[k] * svd1.S[k];
            }
            const double f_tail = (e_total_svd1 > 1e-30)
                ? std::clamp((e_total_svd1 - e_lead) / e_total_svd1, 0.0, 1.0)
                : 0.5;
            select_adaptive_curvature_split(M, N, budget, f_tail, r1, r2);
            r1 = std::min(r1, svd1.K);
            op.flags |= kFlagAdaptiveSplit;
            op.flags |= kFlagVlasovEquil;
        } else {
            // Legacy v2 fixed r2 = max(2, r1 / 4) split strictly <= budget
            uint32_t best_r1_two = 0u;
            uint32_t best_r2_two = 0u;
            for (uint32_t cand = max_r; cand >= 8u; --cand) {
                const uint32_t cand_r2 = std::min(max_r, std::max<uint32_t>(2u, cand / 4u));
                if (expected_wire_bytes(M, N, cand, cand_r2) <= budget) {
                    best_r1_two = cand;
                    best_r2_two = cand_r2;
                    break;
                }
            }
            if (best_r1_two >= 8u) {
                r1 = best_r1_two;
                r2 = best_r2_two;
            } else {
                for (uint32_t cand = max_r; cand >= 1u; --cand) {
                    if (expected_wire_bytes(M, N, cand, 0u) <= budget) {
                        r1 = cand;
                        break;
                    }
                }
            }
            svd1 = lb2j_detail::randomized_thin_svd_f32(
                W, M, N, r1, nullptr, wb_ptr, seed1, &e_total_svd1);
            r1 = std::min(r1, svd1.K);
        }

        // Exact metric norm of W in original metric (reuse e_total_svd1 when un-equilibrated)
        const double W_metric_norm2 = enable_v3_frontier
            ? lb2j_detail::compute_metric_fro_sq_f32(W, M, N, nullptr, wb_ptr)
            : e_total_svd1;

        // Stage 1: Primary Joint-ITQ + Dual-SVID + O(r^2) gain calibration (reuses svd1 directly!)
        bool used_e8_s1 = false;
        op.stage1 = lb2j_detail::fit_stage_from_svd(
            svd1, W, M, N, r1,
            enable_v3_frontier ? d_vlasov1.data() : nullptr,
            wb_svd1, wb_ptr, W_metric_norm2,
            op.itq_iters, seed1, enable_v3_frontier, true, &used_e8_s1, nullptr);
        if (used_e8_s1) op.flags |= kFlagCliffordE8Itq;

        // Stage 2: Wyner-Ziv Correlated Residual Compensation Path on E = W - W_hat1
        // Single-copy float working buffer: E starts as copy of W and subtracts Stage 1 in place!
        if (r2 > 0u && op.stage1.active()) {
            const size_t mn = static_cast<size_t>(M) * N;
            std::vector<float> E(W, W + mn);
            lb2j_detail::dequantize_stage(op.stage1, M, N, E.data(), true, true);

            const uint64_t seed2 = seed1 ^ 0x9E3779B97F4A7C15ULL;
            std::vector<double> d_vlasov2, d_inv2;
            spectral::math::WoodburyWhitener wb_eq2{};
            const spectral::math::WoodburyWhitener* wb_svd2 = wb_ptr;
            if (enable_v3_frontier) {
                d_vlasov2 = lb2j_detail::compute_vlasov_equilibration(E.data(), M, N, hdiag_ptr);
                d_inv2.resize(N);
                {
                    const __m256d vone = _mm256_set1_pd(1.0);
                    uint32_t j = 0u;
                    for (; j + 4u <= N; j += 4u) {
                        _mm256_storeu_pd(d_inv2.data() + j, _mm256_div_pd(vone, _mm256_loadu_pd(d_vlasov2.data() + j)));
                    }
                    for (; j < N; ++j) d_inv2[j] = 1.0 / d_vlasov2[j];
                }
                if (wb_ptr && !X64.empty() && T > 0u) {
                    std::vector<double> X_eq(static_cast<size_t>(T) * N);
                    for (uint32_t t = 0u; t < T; ++t) {
                        const double* xt = X64.data() + static_cast<size_t>(t) * N;
                        double* dst = X_eq.data() + static_cast<size_t>(t) * N;
                        uint32_t j = 0u;
                        for (; j + 4u <= N; j += 4u) {
                            _mm256_storeu_pd(dst + j, _mm256_mul_pd(_mm256_loadu_pd(xt + j), _mm256_loadu_pd(d_vlasov2.data() + j)));
                        }
                        for (; j < N; ++j) dst[j] = xt[j] * d_vlasov2[j];
                    }
                    spectral::ops::detail::woodbury_init_fast(wb_eq2, X_eq.data(), T, N, mp_lambda);
                    wb_svd2 = &wb_eq2;
                } else {
                    wb_svd2 = nullptr;
                }
            }

            double e_svd2_norm2 = 0.0;
            const auto svd2 = lb2j_detail::randomized_thin_svd_f32(
                E.data(), M, N, r2,
                enable_v3_frontier ? d_inv2.data() : nullptr,
                wb_svd2, seed2, &e_svd2_norm2);
            const double e1_sq = enable_v3_frontier
                ? lb2j_detail::compute_metric_fro_sq_f32(E.data(), M, N, nullptr, wb_ptr)
                : e_svd2_norm2;

            bool used_e8_s2 = false;
            double e2_sq = e1_sq;
            auto st2 = lb2j_detail::fit_stage_from_svd(
                svd2, E.data(), M, N, r2,
                enable_v3_frontier ? d_vlasov2.data() : nullptr,
                wb_svd2, wb_ptr, e1_sq,
                op.itq_iters, seed2, enable_v3_frontier, true, &used_e8_s2, &e2_sq);

            // Verify Stage 2 strictly reduces residual error in the active metric (never degrades)
            if (st2.active() && e2_sq < e1_sq) {
                op.stage2 = std::move(st2);
                op.flags |= kFlagStage2;
                if (used_e8_s2) op.flags |= kFlagCliffordE8Itq;
            }
        }
        return op;
    }
    // Zero-alloc AVX2 bit-packed GEMV (uses stack buffer for r_pad <= 1024 or caller scratch)
    void gemv_avx2(const float* __restrict x, float* __restrict y,
                   float* __restrict scratch = nullptr) const noexcept {
        if (!valid() || !x || !y) return;
        const uint32_t need = static_cast<uint32_t>(scratch_floats_required());
        alignas(32) float stack_z[1024];
        std::vector<float> heap_fallback;
        float* z_ptr = scratch;
        if (!z_ptr) {
            if (need <= 1024u) {
                z_ptr = stack_z;
            } else {
                heap_fallback.resize(need);
                z_ptr = heap_fallback.data();
            }
        }
        lb2j_detail::gemv_stage_avx2(stage1, rows, cols, x, y, z_ptr, false);
        if (stage2.active()) {
            lb2j_detail::gemv_stage_avx2(stage2, rows, cols, x, y, z_ptr, true);
        }
    }

    void gemv_avx2(const float* __restrict x, float* __restrict y,
                   AlignedBumpArena* arena) const noexcept {
        if (!valid() || !x || !y) return;
        const size_t need = scratch_floats_required();
        if (need <= 1024u) {
            gemv_avx2(x, y, static_cast<float*>(nullptr));
            return;
        }
        if (arena) {
            float* z_ptr = arena->alloc<float>(need);
            if (z_ptr) {
                gemv_avx2(x, y, z_ptr);
                return;
            }
        }
        gemv_avx2(x, y, static_cast<float*>(nullptr));
    }

    void gemv_scalar(const float* x, float* y) const noexcept {
        if (!valid() || !x || !y) return;
        lb2j_detail::gemv_stage_scalar(stage1, rows, cols, x, y, false);
        if (stage2.active()) {
            lb2j_detail::gemv_stage_scalar(stage2, rows, cols, x, y, true);
        }
    }

    void dequantize(float* out_W) const noexcept {
        if (!valid() || !out_W) return;
        lb2j_detail::dequantize_stage(stage1, rows, cols, out_W, false);
        if (stage2.active()) {
            lb2j_detail::dequantize_stage(stage2, rows, cols, out_W, true);
        }
    }

    std::vector<float> dequantize_matrix() const {
        std::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
        dequantize(out.data());
        return out;
    }

    std::vector<uint8_t> serialize() const {
        if (!valid()) return {};
        const size_t total = wire_bytes();
        std::vector<uint8_t> out;
        out.reserve(total);

        // 32-byte header (strictly backward-compatible between LB2J v2 and v3)
        out.insert(out.end(), {'L', 'B', '2', 'J'});
        const uint16_t ver = (version == kVersionV2) ? kVersionV2 : kVersion;
        lb2j_detail::push_le<uint16_t>(out, ver);
        const uint16_t flg = static_cast<uint16_t>(
            (flags & ~kFlagStage2) | (stage2.active() ? kFlagStage2 : 0u));
        lb2j_detail::push_le<uint16_t>(out, flg);
        lb2j_detail::push_le<uint32_t>(out, rows);
        lb2j_detail::push_le<uint32_t>(out, cols);
        lb2j_detail::push_le<uint32_t>(out, stage1.rank);
        lb2j_detail::push_le<uint32_t>(out, stage2.rank);
        lb2j_detail::push_le<uint32_t>(out, stage1.words);
        lb2j_detail::push_le<uint32_t>(out, stage2.words);

        auto write_stage = [&](const LittleBit2JointItqStage& st) {
            if (!st.active()) return;
            const auto append_raw = [&](const void* ptr, size_t nbytes) {
                const auto* b = static_cast<const uint8_t*>(ptr);
                out.insert(out.end(), b, b + nbytes);
            };
            append_raw(st.h_f16.data(),  st.h_f16.size()  * sizeof(uint16_t));
            append_raw(st.l_f16.data(),  st.l_f16.size()  * sizeof(uint16_t));
            append_raw(st.g_f16.data(),  st.g_f16.size()  * sizeof(uint16_t));
            append_raw(st.U_bits.data(), st.U_bits.size() * sizeof(uint32_t));
            append_raw(st.V_bits.data(), st.V_bits.size() * sizeof(uint32_t));
        };

        write_stage(stage1);
        write_stage(stage2);

        // 8-byte byte-exact receipt footer: exact wire_bytes + CRC32C
        lb2j_detail::push_le<uint32_t>(out, static_cast<uint32_t>(total));
        const uint32_t crc = spectral::io::crc32c_compute(out.data(), out.size());
        lb2j_detail::push_le<uint32_t>(out, crc);
        return out;
    }

    bool deserialize(const uint8_t* data, size_t len) {
        if (!data || len < kHeaderBytes + kFooterBytes) return false;
        if (std::memcmp(data, kMagic, 4u) != 0) return false;

        // Verify CRC32C first (fail-closed on any bit flip)
        uint32_t stored_crc = 0u;
        std::memcpy(&stored_crc, data + len - 4u, 4u);
        if (spectral::io::crc32c_compute(data, len - 4u) != stored_crc) return false;

        // Verify exact wire_bytes receipt
        uint32_t stored_wire_bytes = 0u;
        std::memcpy(&stored_wire_bytes, data + len - 8u, 4u);
        if (static_cast<size_t>(stored_wire_bytes) != len) return false;

        size_t off = 4u;
        uint16_t ver = 0u, flg = 0u;
        uint32_t wm = 0u, wn = 0u, r1 = 0u, r2 = 0u, w1 = 0u, w2 = 0u;
        if (!lb2j_detail::pull_le(data, len, off, ver) ||
            !lb2j_detail::pull_le(data, len, off, flg) ||
            !lb2j_detail::pull_le(data, len, off, wm)  ||
            !lb2j_detail::pull_le(data, len, off, wn)  ||
            !lb2j_detail::pull_le(data, len, off, r1)  ||
            !lb2j_detail::pull_le(data, len, off, r2)  ||
            !lb2j_detail::pull_le(data, len, off, w1)  ||
            !lb2j_detail::pull_le(data, len, off, w2)) return false;

        if ((ver != kVersionV2 && ver != kVersion) || wm == 0u || wn == 0u || r1 == 0u) return false;
        if (w1 != (r1 + 31u) / 32u) return false;
        if (r2 == 0u && w2 != 0u) return false;
        if (r2 > 0u && w2 != (r2 + 31u) / 32u) return false;
        if (expected_wire_bytes(wm, wn, r1, r2) != len) return false;

        auto read_stage = [&](uint32_t r, uint32_t w, LittleBit2JointItqStage& st) -> bool {
            st = LittleBit2JointItqStage{};
            if (r == 0u) return true;
            st.rank  = r;
            st.words = w;
            st.h_f16.resize(wm);
            st.l_f16.resize(wn);
            st.g_f16.resize(r);
            st.U_bits.resize(static_cast<size_t>(wm) * w);
            st.V_bits.resize(static_cast<size_t>(wn) * w);

            const auto read_raw = [&](void* dst, size_t nbytes) -> bool {
                if (off + nbytes > len - kFooterBytes) return false;
                std::memcpy(dst, data + off, nbytes);
                off += nbytes;
                return true;
            };
            return read_raw(st.h_f16.data(),  st.h_f16.size()  * sizeof(uint16_t))
                && read_raw(st.l_f16.data(),  st.l_f16.size()  * sizeof(uint16_t))
                && read_raw(st.g_f16.data(),  st.g_f16.size()  * sizeof(uint16_t))
                && read_raw(st.U_bits.data(), st.U_bits.size() * sizeof(uint32_t))
                && read_raw(st.V_bits.data(), st.V_bits.size() * sizeof(uint32_t));
        };

        LittleBit2JointItqStage s1{}, s2{};
        if (!read_stage(r1, w1, s1)) return false;
        if (!read_stage(r2, w2, s2)) return false;
        if (off + kFooterBytes != len) return false;

        rows    = wm;
        cols    = wn;
        version = ver;
        flags   = flg;
        stage1  = std::move(s1);
        stage2  = std::move(s2);
        return true;
    }

    static bool deserialize(const uint8_t* data, size_t len, LittleBit2JointItqOp& out) {
        return out.deserialize(data, len);
    }
};

// ============================================================================
// Phase 6 Frontier Extensions (Sections 21 & 27.1):
//   1. Closed-Form 2x2 Cayley Orthogonal Rotation: cos=(1-t)/(1+t), sin=2a/(1+t)
//   2. PQT2 Power-Warped 8-Curve Codebook (0 extra metadata bytes: 3-bit warp
//      selector packed inside unused low byte of f32 group-32 scale) + branchless AVX2 search
//   3. SoA Group-64 Asymmetric Ladder (QuantGroupV1 { scale_f16, zp_f16 }) +
//      Debiased Row Quant + Inline Rank-rho (r <= 4) INT8 MGS Residual
//   4. <= 32 KiB L1D Transactional TinyDefectStore (begin / commit / rollback)
// ============================================================================

struct CayleyRotation2x2 {
    float a = 0.0f;
    float c = 1.0f;
    float s = 0.0f;

    static inline CayleyRotation2x2 from_param(float a_param) noexcept {
        const float t   = a_param * a_param;
        const float inv = 1.0f / (1.0f + t);
        CayleyRotation2x2 r;
        r.a = a_param;
        r.c = (1.0f - t) * inv;
        r.s = (2.0f * a_param) * inv;
        return r;
    }

    inline void apply_forward(float& x0, float& x1) const noexcept {
        const float y0 = c * x0 - s * x1;
        const float y1 = s * x0 + c * x1;
        x0 = y0;
        x1 = y1;
    }

    inline void apply_inverse(float& x0, float& x1) const noexcept {
        const float y0 =  c * x0 + s * x1;
        const float y1 = -s * x0 + c * x1;
        x0 = y0;
        x1 = y1;
    }
};

// Vectorized 2x2 Cayley orthogonal rotation over pairs (2k, 2k+1) using AVX2 FMA
inline void apply_cayley_2x2_forward_avx2(float* __restrict vec, size_t n,
                                          const float* __restrict a_params) noexcept {
    const size_t pairs = n / 2u;
    size_t k = 0u;
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vtwo = _mm256_set1_ps(2.0f);
    for (; k + 4u <= pairs; k += 4u) {
        // Load 4 pairs = 8 floats: [x0, y0, x1, y1, x2, y2, x3, y3]
        alignas(32) float a4[4] = {a_params[k], a_params[k + 1], a_params[k + 2], a_params[k + 3]};
        alignas(32) float c8[8], s8[8], ns8[8];
        for (int i = 0; i < 4; ++i) {
            const float t = a4[i] * a4[i];
            const float inv = 1.0f / (1.0f + t);
            const float cv = (1.0f - t) * inv;
            const float sv = (2.0f * a4[i]) * inv;
            c8[2 * i]      = cv;  c8[2 * i + 1]  = cv;
            ns8[2 * i]     = -sv; ns8[2 * i + 1] = sv;
            s8[2 * i]      = sv;  s8[2 * i + 1]  = sv;
        }
        (void)vone; (void)vtwo; (void)s8;
        const __m256 vx     = _mm256_loadu_ps(vec + 2u * k);
        const __m256 vx_swp = _mm256_permute_ps(vx, 0xB1); // [y0, x0, y1, x1, ...]
        const __m256 vc     = _mm256_load_ps(c8);
        const __m256 vns    = _mm256_load_ps(ns8);
        // [c*x0 - s*y0, c*y0 + s*x0, ...]
        const __m256 vy = _mm256_fmadd_ps(vc, vx, _mm256_mul_ps(vns, vx_swp));
        _mm256_storeu_ps(vec + 2u * k, vy);
    }
    for (; k < pairs; ++k) {
        const auto rot = CayleyRotation2x2::from_param(a_params[k]);
        rot.apply_forward(vec[2u * k], vec[2u * k + 1u]);
    }
}

inline void apply_cayley_2x2_inverse_avx2(float* __restrict vec, size_t n,
                                          const float* __restrict a_params) noexcept {
    const size_t pairs = n / 2u;
    size_t k = 0u;
    for (; k + 4u <= pairs; k += 4u) {
        alignas(32) float c8[8], ps8[8];
        for (int i = 0; i < 4; ++i) {
            const float a = a_params[k + i];
            const float t = a * a;
            const float inv = 1.0f / (1.0f + t);
            const float cv = (1.0f - t) * inv;
            const float sv = (2.0f * a) * inv;
            c8[2 * i]      = cv;  c8[2 * i + 1]  = cv;
            ps8[2 * i]     = sv;  ps8[2 * i + 1] = -sv;
        }
        const __m256 vx     = _mm256_loadu_ps(vec + 2u * k);
        const __m256 vx_swp = _mm256_permute_ps(vx, 0xB1);
        const __m256 vc     = _mm256_load_ps(c8);
        const __m256 vps    = _mm256_load_ps(ps8);
        const __m256 vy     = _mm256_fmadd_ps(vc, vx, _mm256_mul_ps(vps, vx_swp));
        _mm256_storeu_ps(vec + 2u * k, vy);
    }
    for (; k < pairs; ++k) {
        const auto rot = CayleyRotation2x2::from_param(a_params[k]);
        rot.apply_inverse(vec[2u * k], vec[2u * k + 1u]);
    }
}

// ----------------------------------------------------------------------------
// PQT2 Power-Warped 8-Curve Codebook (0 Extra Metadata Bytes)
// ----------------------------------------------------------------------------
inline constexpr std::array<float, 8> kPqt2Gammas = {
    1.00f, 1.20f, 1.45f, 1.80f, 2.20f, 2.70f, 3.30f, 4.00f
};

// Pack 3-bit warp selector [0..7] inside the unused low byte (bits [2:0]) of f32 scale
// => 0 extra metadata bytes! Preserves 20-bit mantissa (~1e-6 relative scale accuracy).
inline uint32_t pack_pqt2_scale_with_warp(float scale, uint8_t warp_idx) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &scale, sizeof(uint32_t));
    bits = (bits & ~0x7u) | (static_cast<uint32_t>(warp_idx) & 0x7u);
    return bits;
}

inline float unpack_pqt2_scale(uint32_t packed_scale) noexcept {
    const uint32_t clean = packed_scale & ~0x7u;
    float out = 0.0f;
    std::memcpy(&out, &clean, sizeof(float));
    return out;
}

inline uint8_t unpack_pqt2_warp(uint32_t packed_scale) noexcept {
    return static_cast<uint8_t>(packed_scale & 0x7u);
}

struct Pqt2Group32 {
    uint32_t scale_packed = 0u; // f32 scale with 3-bit warp index in low byte => 0 extra bytes
    uint64_t codes_2bit   = 0ULL; // 32 x 2-bit codes
};
static_assert(sizeof(Pqt2Group32) == 16u, "Pqt2Group32 layout check");

struct Pqt2Codebook {
    // 4 power-warped levels per curve: {-1, -m_g, +m_g, +1} where m_g = (1/3)^gamma
    std::array<std::array<float, 4>, 8> levels{};
    // 3 decision thresholds per curve: {-t_outer, 0.0, +t_outer} where t_outer = 0.5 * (1 + m_g)
    std::array<float, 8> inner_level{};
    std::array<float, 8> outer_thresh{};

    Pqt2Codebook() noexcept {
        for (size_t g = 0u; g < 8u; ++g) {
            const float m = std::pow(1.0f / 3.0f, kPqt2Gammas[g]);
            inner_level[g]  = m;
            outer_thresh[g] = 0.5f * (1.0f + m);
            levels[g]       = {-1.0f, -m, m, 1.0f};
        }
    }

    static const Pqt2Codebook& instance() noexcept {
        static const Pqt2Codebook cb;
        return cb;
    }

    // Branchless AVX2 8-curve search + quantization for a 32-weight group
    Pqt2Group32 quantize_group32_avx2(const float* __restrict w32) const noexcept {
        // Compute max-abs scale via AVX2
        const __m256 sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 vmax = _mm256_setzero_ps();
        for (int b = 0; b < 4; ++b) {
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(w32 + b * 8), sign_clear));
        }
        alignas(32) float max8[8];
        _mm256_store_ps(max8, vmax);
        float scale = 0.0f;
        for (int i = 0; i < 8; ++i) scale = std::max(scale, max8[i]);

        Pqt2Group32 out{};
        if (scale <= 1e-12f) {
            out.scale_packed = pack_pqt2_scale_with_warp(0.0f, 0u);
            out.codes_2bit   = 0ULL;
            return out;
        }

        // Normalize into [-1, 1] once
        alignas(32) float wn[32];
        const __m256 vinv = _mm256_set1_ps(1.0f / scale);
        for (int b = 0; b < 4; ++b) {
            _mm256_store_ps(wn + b * 8, _mm256_mul_ps(_mm256_loadu_ps(w32 + b * 8), vinv));
        }

        // Branchless AVX2 MSE search across all 8 power-warped curves
        const __m256 vzero = _mm256_setzero_ps();
        const __m256 vone  = _mm256_set1_ps(1.0f);
        const __m256 sign_bit = _mm256_set1_ps(-0.0f);

        float best_mse = 1e30f;
        uint8_t best_g = 0u;
        for (uint8_t g = 0u; g < 8u; ++g) {
            const __m256 vm  = _mm256_set1_ps(inner_level[g]);
            const __m256 vth = _mm256_set1_ps(outer_thresh[g]);
            __m256 err_acc   = _mm256_setzero_ps();
            for (int b = 0; b < 4; ++b) {
                const __m256 vx   = _mm256_load_ps(wn + b * 8);
                const __m256 vabs = _mm256_and_ps(vx, sign_clear);
                const __m256 vsgn = _mm256_and_ps(vx, sign_bit);
                const __m256 gt   = _mm256_cmp_ps(vabs, vth, _CMP_GE_OQ);
                const __m256 qmag = _mm256_blendv_ps(vm, vone, gt);
                const __m256 qval = _mm256_or_ps(qmag, vsgn);
                const __m256 diff = _mm256_sub_ps(vx, qval);
                err_acc = _mm256_fmadd_ps(diff, diff, err_acc);
            }
            const float mse = kernels::hsum256_ps(err_acc);
            if (mse < best_mse) {
                best_mse = mse;
                best_g   = g;
            }
        }
        (void)vzero;

        // Pack 32 x 2-bit codes for best_g (0=-1, 1=-m, 2=+m, 3=+1)
        const float th = outer_thresh[best_g];
        uint64_t codes = 0ULL;
        for (int i = 0; i < 32; ++i) {
            const float x = wn[i];
            const uint64_t is_pos = (x >= 0.0f) ? 1ULL : 0ULL;
            const uint64_t is_out = (std::abs(x) >= th) ? 1ULL : 0ULL;
            // neg+out -> 0, neg+in -> 1, pos+in -> 2, pos+out -> 3
            const uint64_t code = is_pos ? (2ULL + is_out) : (1ULL - is_out);
            codes |= (code << (2 * i));
        }

        out.scale_packed = pack_pqt2_scale_with_warp(scale, best_g);
        out.codes_2bit   = codes;
        return out;
    }

    void dequantize_group32(const Pqt2Group32& grp, float* __restrict out32) const noexcept {
        const float   scale = unpack_pqt2_scale(grp.scale_packed);
        const uint8_t warp  = unpack_pqt2_warp(grp.scale_packed);
        const auto&   lvl   = levels[warp];
        uint64_t codes = grp.codes_2bit;
#if defined(__AVX2__) && defined(__FMA__)
        const __m128  vlvl128 = _mm_loadu_ps(lvl.data());
        const __m256  vlvl    = _mm256_set_m128(vlvl128, vlvl128);
        const __m256  vscaled = _mm256_fmadd_ps(vlvl, _mm256_set1_ps(scale), _mm256_setzero_ps());
        const __m256i vshifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i vmask3  = _mm256_set1_epi32(3);
        for (int b = 0; b < 4; ++b) {
            const __m256i vc16 = _mm256_set1_epi32(static_cast<int>(codes & 0xFFFFULL));
            const __m256i vidx = _mm256_and_si256(_mm256_srlv_epi32(vc16, vshifts), vmask3);
            _mm256_storeu_ps(out32 + b * 8, _mm256_permutevar_ps(vscaled, vidx));
            codes >>= 16;
        }
#else
        for (int i = 0; i < 32; ++i) {
            out32[i] = scale * lvl[codes & 3ULL];
            codes >>= 2;
        }
#endif
    }
};

// ----------------------------------------------------------------------------
// SoA Group-64 Asymmetric Ladder (QuantGroupV1) + Debiased Row Quant +
// Inline Rank-rho (r <= 4) INT8 MGS Residual
// ----------------------------------------------------------------------------
struct QuantGroupV1 {
    uint16_t scale_f16 = 0u;
    uint16_t zp_f16    = 0u;
};
static_assert(sizeof(QuantGroupV1) == 4u, "QuantGroupV1 must be 4 bytes");

struct Group64AsymmetricLadder {
    static constexpr size_t   kGroupSize = 64u;
    static constexpr uint32_t kMaxResRank = 4u;

    size_t rows     = 0u;
    size_t cols     = 0u;
    size_t n_groups = 0u; // (cols + 63) / 64

    // SoA Group-64 asymmetric quantization metadata + 4-bit nibbles
    AlignedVec<QuantGroupV1> groups;         // [rows * n_groups]
    AlignedVec<uint8_t>      q4_nibbles;     // [rows * ((cols + 1) / 2)]
    AlignedVec<float>        row_bias_corr;  // [rows] debiased row mean correction

    // Inline Rank-rho (r <= 4) INT8 Modified Gram-Schmidt Residual
    uint32_t                 res_rank = 0u;
    AlignedVec<int8_t>       res_U_i8;       // [rows * res_rank]
    AlignedVec<int8_t>       res_V_i8;       // [res_rank * cols]
    std::array<float, 4>     res_scale{};    // per-rank dequant scale (sigma / (127 * 127))

    static Group64AsymmetricLadder quantize(const float* W, size_t rows, size_t cols,
                                            uint32_t res_rank = 4u) {
        Group64AsymmetricLadder out;
        out.rows     = rows;
        out.cols     = cols;
        out.n_groups = (cols + kGroupSize - 1u) / kGroupSize;
        out.res_rank = std::min<uint32_t>({res_rank, kMaxResRank,
                                           static_cast<uint32_t>(rows),
                                           static_cast<uint32_t>(cols)});

        const size_t row_bytes = (cols + 1u) / 2u;
        out.groups.resize(rows * out.n_groups);
        out.q4_nibbles.assign(rows * row_bytes, 0u);
        out.row_bias_corr.assign(rows, 0.0f);

        std::vector<float> resid(rows * cols, 0.0f);

        for (size_t r = 0u; r < rows; ++r) {
            const float* wr = W + r * cols;
            uint8_t* dst_nib = out.q4_nibbles.data() + r * row_bytes;
            double sum_w = 0.0, sum_q = 0.0;

            for (size_t g = 0u; g < out.n_groups; ++g) {
                const size_t c0 = g * kGroupSize;
                const size_t c1 = std::min(cols, c0 + kGroupSize);
                float mn = wr[c0], mx = wr[c0];
                for (size_t c = c0 + 1u; c < c1; ++c) {
                    mn = std::min(mn, wr[c]);
                    mx = std::max(mx, wr[c]);
                }
                const float raw_scale = (mx > mn) ? ((mx - mn) / 15.0f) : 0.0f;
                const uint16_t sc_h = kernels::float_to_f16(raw_scale);
                const uint16_t zp_h = kernels::float_to_f16(mn);
                out.groups[r * out.n_groups + g] = QuantGroupV1{sc_h, zp_h};

                const float sc = kernels::f16_to_float(sc_h);
                const float zp = kernels::f16_to_float(zp_h);
                const float inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;

                for (size_t c = c0; c < c1; ++c) {
                    const int q = std::clamp(static_cast<int>(std::lround((wr[c] - zp) * inv_sc)), 0, 15);
                    if ((c & 1u) == 0u) {
                        dst_nib[c >> 1] = static_cast<uint8_t>(q & 0x0F);
                    } else {
                        dst_nib[c >> 1] |= static_cast<uint8_t>((q & 0x0F) << 4);
                    }
                    const float w_hat = zp + sc * static_cast<float>(q);
                    sum_w += static_cast<double>(wr[c]);
                    sum_q += static_cast<double>(w_hat);
                    resid[r * cols + c] = wr[c] - w_hat;
                }
            }
            // Debiased row quantization: remove residual row mean bias
            const float bias = (cols > 0u) ? static_cast<float>((sum_w - sum_q) / static_cast<double>(cols)) : 0.0f;
            out.row_bias_corr[r] = bias;
            for (size_t c = 0u; c < cols; ++c) {
                resid[r * cols + c] -= bias;
            }
        }

        // Inline Rank-rho (r <= 4) INT8 Modified Gram-Schmidt Residual
        if (out.res_rank > 0u) {
            out.res_U_i8.assign(rows * out.res_rank, 0);
            out.res_V_i8.assign(out.res_rank * cols, 0);
            std::vector<std::vector<float>> U_ortho(out.res_rank, std::vector<float>(rows, 0.0f));
            std::vector<float> u(rows), v(cols);

            for (uint32_t k = 0u; k < out.res_rank; ++k) {
                // Seed v from highest-energy row of residual
                size_t best_r = k % rows;
                double best_e = -1.0;
                for (size_t r = 0u; r < rows; ++r) {
                    const double e = static_cast<double>(kernels::dot_f32_avx2(resid.data() + r * cols,
                                                                               resid.data() + r * cols, cols));
                    if (e > best_e) { best_e = e; best_r = r; }
                }
                std::copy(resid.data() + best_r * cols, resid.data() + (best_r + 1u) * cols, v.data());
                float nv = std::sqrt(std::max(1e-18f, kernels::dot_f32_avx2(v.data(), v.data(), cols)));
                for (float& x : v) x /= nv;

                float sigma = 0.0f;
                for (int it = 0; it < 4; ++it) {
                    for (size_t r = 0u; r < rows; ++r) {
                        u[r] = kernels::dot_f32_avx2(resid.data() + r * cols, v.data(), cols);
                    }
                    // Modified Gram-Schmidt orthogonalization against previous U_ortho[0..k-1]
                    for (uint32_t prev = 0u; prev < k; ++prev) {
                        const float proj = kernels::dot_f32_avx2(u.data(), U_ortho[prev].data(), rows);
                        for (size_t r = 0u; r < rows; ++r) u[r] -= proj * U_ortho[prev][r];
                    }
                    const float nu = std::sqrt(std::max(1e-18f, kernels::dot_f32_avx2(u.data(), u.data(), rows)));
                    if (nu <= 1e-12f) { sigma = 0.0f; break; }
                    for (float& x : u) x /= nu;

                    std::fill(v.begin(), v.end(), 0.0f);
                    for (size_t r = 0u; r < rows; ++r) {
                        const float ur = u[r];
                        const float* rr = resid.data() + r * cols;
                        for (size_t c = 0u; c < cols; ++c) v[c] += ur * rr[c];
                    }
                    sigma = std::sqrt(std::max(0.0f, kernels::dot_f32_avx2(v.data(), v.data(), cols)));
                    if (sigma <= 1e-12f) break;
                    const float inv_s = 1.0f / sigma;
                    for (float& x : v) x *= inv_s;
                }
                U_ortho[k] = u;

                float max_u = 1e-12f, max_v = 1e-12f;
                for (float x : u) max_u = std::max(max_u, std::abs(x));
                for (float x : v) max_v = std::max(max_v, std::abs(x));

                const float su = max_u / 127.0f;
                const float sv = max_v / 127.0f;
                const float eff_scale = sigma * su * sv;
                out.res_scale[k] = eff_scale;

                for (size_t r = 0u; r < rows; ++r) {
                    out.res_U_i8[r * out.res_rank + k] = static_cast<int8_t>(
                        std::clamp<int>(static_cast<int>(std::lround(u[r] / su)), -127, 127));
                }
                for (size_t c = 0u; c < cols; ++c) {
                    out.res_V_i8[k * cols + c] = static_cast<int8_t>(
                        std::clamp<int>(static_cast<int>(std::lround(v[c] / sv)), -127, 127));
                }

                // Deflate quantized rank-1 residual
                for (size_t r = 0u; r < rows; ++r) {
                    const float us = eff_scale * static_cast<float>(out.res_U_i8[r * out.res_rank + k]);
                    float* rr = resid.data() + r * cols;
                    for (size_t c = 0u; c < cols; ++c) {
                        rr[c] -= us * static_cast<float>(out.res_V_i8[k * cols + c]);
                    }
                }
            }
        }
        return out;
    }

    void dequantize(float* out_W) const noexcept {
        if (!out_W || rows == 0u || cols == 0u) return;
        const size_t row_bytes = (cols + 1u) / 2u;
        auto run_rows = [&](size_t r0, size_t r1) noexcept {
            const __m128i mask0f = _mm_set1_epi8(0x0F);
            for (size_t r = r0; r < r1; ++r) {
                float* dst = out_W + r * cols;
                const uint8_t* nib = q4_nibbles.data() + r * row_bytes;
                const float bias = row_bias_corr[r];
                for (size_t g = 0u; g < n_groups; ++g) {
                    const auto& qg = groups[r * n_groups + g];
                    const float sc = kernels::f16_to_float(qg.scale_f16);
                    const float zp = kernels::f16_to_float(qg.zp_f16);
                    const float zp_bias = zp + bias;
                    const __m256 v_sc = _mm256_set1_ps(sc);
                    const __m256 v_zp = _mm256_set1_ps(zp_bias);
                    const size_t c0 = g * kGroupSize;
                    const size_t c1 = std::min(cols, c0 + kGroupSize);
                    size_t c = c0;
                    for (; c + 16u <= c1; c += 16u) {
                        uint64_t raw8 = 0ULL;
                        std::memcpy(&raw8, nib + (c >> 1), sizeof(raw8));
                        const __m128i b8  = _mm_cvtsi64_si128(static_cast<int64_t>(raw8));
                        const __m128i lo  = _mm_and_si128(b8, mask0f);
                        const __m128i hi  = _mm_and_si128(_mm_srli_epi16(b8, 4), mask0f);
                        const __m128i q16 = _mm_unpacklo_epi8(lo, hi);
                        const __m256 qf0  = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q16));
                        const __m256 qf1  = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q16, 8)));
                        _mm256_storeu_ps(dst + c,      _mm256_fmadd_ps(v_sc, qf0, v_zp));
                        _mm256_storeu_ps(dst + c + 8u, _mm256_fmadd_ps(v_sc, qf1, v_zp));
                    }
                    for (; c < c1; ++c) {
                        const uint8_t b = nib[c >> 1];
                        const int q = ((c & 1u) == 0u) ? (b & 0x0F) : ((b >> 4) & 0x0F);
                        dst[c] = zp + sc * static_cast<float>(q) + bias;
                    }
                }
                for (uint32_t k = 0u; k < res_rank; ++k) {
                    const float us = res_scale[k] * static_cast<float>(res_U_i8[r * res_rank + k]);
                    const __m256 v_us = _mm256_set1_ps(us);
                    const int8_t* vk = res_V_i8.data() + k * cols;
                    size_t c = 0u;
                    for (; c + 8u <= cols; c += 8u) {
                        const __m128i vi8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(vk + c));
                        const __m256 vf   = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi8));
                        _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(v_us, vf, _mm256_loadu_ps(dst + c)));
                    }
                    for (; c < cols; ++c) {
                        dst[c] += us * static_cast<float>(vk[c]);
                    }
                }
            }
        };
        auto& tp = spectral::CCXThreadPool::global();
        if (rows >= 64u && tp.num_threads() > 1u) {
            tp.parallel_for(rows, [&](size_t r0, size_t r1, size_t) noexcept { run_rows(r0, r1); });
        } else {
            run_rows(0u, rows);
        }
    }

    void gemv_avx2(const float* __restrict x, float* __restrict y) const noexcept {
        const size_t row_bytes = (cols + 1u) / 2u;
        // Precompute sum(x) for debiased row bias term and z_k = V_i8[k] * x
        float x_sum = 0.0f;
        {
            __m256 vacc = _mm256_setzero_ps();
            size_t c = 0u;
            for (; c + 8u <= cols; c += 8u) vacc = _mm256_add_ps(vacc, _mm256_loadu_ps(x + c));
            x_sum = kernels::hsum256_ps(vacc);
            for (; c < cols; ++c) x_sum += x[c];
        }
        float z[4] = {};
        for (uint32_t k = 0u; k < res_rank; ++k) {
            const int8_t* vk = res_V_i8.data() + k * cols;
            float acc = 0.0f;
            for (size_t c = 0u; c < cols; ++c) acc += static_cast<float>(vk[c]) * x[c];
            z[k] = acc * res_scale[k];
        }
        for (size_t r = 0u; r < rows; ++r) {
            const uint8_t* nib = q4_nibbles.data() + r * row_bytes;
            float sum = row_bias_corr[r] * x_sum;
            for (size_t g = 0u; g < n_groups; ++g) {
                const auto& qg = groups[r * n_groups + g];
                const float sc = kernels::f16_to_float(qg.scale_f16);
                const float zp = kernels::f16_to_float(qg.zp_f16);
                const size_t c0 = g * kGroupSize;
                const size_t c1 = std::min(cols, c0 + kGroupSize);
                float g_qx = 0.0f, g_x = 0.0f;
                for (size_t c = c0; c < c1; ++c) {
                    const uint8_t b = nib[c >> 1];
                    const int q = ((c & 1u) == 0u) ? (b & 0x0F) : ((b >> 4) & 0x0F);
                    g_qx += static_cast<float>(q) * x[c];
                    g_x  += x[c];
                }
                sum += zp * g_x + sc * g_qx;
            }
            for (uint32_t k = 0u; k < res_rank; ++k) {
                sum += static_cast<float>(res_U_i8[r * res_rank + k]) * z[k];
            }
            y[r] = sum;
        }
    }
};

// ----------------------------------------------------------------------------
// <= 32 KiB L1D Transactional TinyDefectStore (begin / commit / rollback)
// ----------------------------------------------------------------------------
struct DefectPatchEntry {
    uint32_t linear_idx = 0u;
    uint16_t delta_f16  = 0u;
    uint16_t tag        = 0u;
};
static_assert(sizeof(DefectPatchEntry) == 8u, "DefectPatchEntry must be 8 bytes");

class alignas(64) TinyDefectStore {
public:
    static constexpr size_t kMaxCommitted = 2048u; // 16 KiB
    static constexpr size_t kMaxStaging   = 1024u; //  8 KiB

    bool begin() noexcept {
        if (in_txn_) return false;
        in_txn_         = true;
        snapshot_count_ = committed_count_;
        staged_count_   = 0u;
        return true;
    }

    bool stage(uint32_t linear_idx, float delta, uint16_t tag = 0u) noexcept {
        if (!in_txn_) return false;
        if (staged_count_ >= kMaxStaging) return false;
        if (committed_count_ + staged_count_ >= kMaxCommitted) return false;
        staging_[staged_count_++] = DefectPatchEntry{
            linear_idx, kernels::float_to_f16(delta), tag
        };
        return true;
    }

    bool commit() noexcept {
        if (!in_txn_) return false;
        for (size_t i = 0u; i < staged_count_; ++i) {
            committed_[committed_count_++] = staging_[i];
        }
        staged_count_ = 0u;
        in_txn_       = false;
        ++epoch_;
        return true;
    }

    void rollback() noexcept {
        if (!in_txn_) return;
        committed_count_ = snapshot_count_;
        staged_count_    = 0u;
        in_txn_          = false;
    }

    void clear() noexcept {
        committed_count_ = 0u;
        snapshot_count_  = 0u;
        staged_count_    = 0u;
        in_txn_          = false;
    }

    void apply_to_gemv(const float* __restrict x, size_t cols, float* __restrict y) const noexcept {
        if (!x || !y || cols == 0u) return;
        size_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        if (cols >= 2u && cols <= 0x7FFFFFFFu) {
            const uint32_t d32 = static_cast<uint32_t>(cols);
            const uint32_t m32 = static_cast<uint32_t>((1ULL << 32) / static_cast<uint64_t>(d32));
            const __m256i vm    = _mm256_set1_epi32(static_cast<int>(m32));
            const __m256i vd32  = _mm256_set1_epi32(static_cast<int>(d32));
            const __m256i vmask16 = _mm256_set1_epi32(0xFFFF);
            const __m256  vzero = _mm256_setzero_ps();
            const size_t vec_n  = committed_count_ & ~size_t(7u);
            for (; i < vec_n; i += 8u) {
                const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&committed_[i]));
                const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&committed_[i + 4u]));

                // Lane-paired deinterleave: both vlin and vdt32 share lane order [0,1,4,5 | 2,3,6,7]
                const __m256i vlin = _mm256_castps_si256(_mm256_shuffle_ps(
                    _mm256_castsi256_ps(raw0), _mm256_castsi256_ps(raw1), 0x88));
                const __m256i vdt32 = _mm256_and_si256(_mm256_castps_si256(_mm256_shuffle_ps(
                    _mm256_castsi256_ps(raw0), _mm256_castsi256_ps(raw1), 0xDD)), vmask16);
                const __m128i vdt_pack = _mm_packus_epi32(
                    _mm256_castsi256_si128(vdt32), _mm256_extracti128_si256(vdt32, 1));
#if defined(__F16C__)
                const __m256 vdelta = _mm256_cvtph_ps(vdt_pack);
#else
                alignas(16) uint16_t d16[8];
                _mm_store_si128(reinterpret_cast<__m128i*>(d16), vdt_pack);
                alignas(32) float df32[8];
                for (int k = 0; k < 8; ++k) df32[k] = kernels::f16_to_float(d16[k]);
                const __m256 vdelta = _mm256_load_ps(df32);
#endif
                const __m256i q_even = _mm256_srli_epi64(_mm256_mul_epu32(vlin, vm), 32);
                const __m256i q_odd  = _mm256_mul_epu32(_mm256_srli_epi64(vlin, 32), vm);
                __m256i vr = _mm256_blend_epi32(q_even, q_odd, 0xAA);
                __m256i vc = _mm256_sub_epi32(vlin, _mm256_mullo_epi32(vr, vd32));
                const __m256i ge_mask = _mm256_cmpeq_epi32(_mm256_min_epu32(vc, vd32), vd32);
                vr = _mm256_sub_epi32(vr, ge_mask);
                vc = _mm256_sub_epi32(vc, _mm256_and_si256(ge_mask, vd32));

                const __m256 vx    = _mm256_i32gather_ps(x, vc, 4);
                const __m256 vprod = _mm256_fmadd_ps(vdelta, vx, vzero);

                alignas(32) uint32_t r_arr[8];
                alignas(32) float    p_arr[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(r_arr), vr);
                _mm256_store_ps(p_arr, vprod);
                for (int k = 0; k < 8; ++k) {
                    y[r_arr[k]] += p_arr[k];
                }
            }
        }
#endif
        for (; i < committed_count_; ++i) {
            const uint32_t lin = committed_[i].linear_idx;
            const size_t r = lin / cols;
            const size_t c = lin - r * cols;
            y[r] += kernels::f16_to_float(committed_[i].delta_f16) * x[c];
        }
    }

    size_t committed_size() const noexcept { return committed_count_; }
    size_t staged_size()    const noexcept { return staged_count_; }
    bool   in_transaction() const noexcept { return in_txn_; }
    uint32_t epoch()        const noexcept { return epoch_; }
    const DefectPatchEntry& committed_at(size_t i) const noexcept { return committed_[i]; }

private:
    std::array<DefectPatchEntry, kMaxCommitted> committed_{};
    std::array<DefectPatchEntry, kMaxStaging>   staging_{};
    size_t   committed_count_ = 0u;
    size_t   snapshot_count_  = 0u;
    size_t   staged_count_    = 0u;
    uint32_t epoch_           = 0u;
    bool     in_txn_          = false;
};
static_assert(sizeof(TinyDefectStore) <= 32768u, "TinyDefectStore must fit inside 32 KiB L1D cache");

} // namespace spectral::compression
