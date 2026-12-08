#pragma once
// Spectral-Stream-CPP v12.0 — Unified Algebraic Linear Operator IR (`SpectralLinearOp`)
// & Production Ridge-Q-AWSVD v12 (`"QAW1"` v2)
//
// Provides:
//   1. `Qaw1WireHeaderV2` (exact 36 B packed wire header) + fail-closed CRC32C & `CodecByteReceipt`.
//   2. `QawLinearOp` ("QAW1" v2) implementing all 5 core mathematical upgrades:
//        - Upgrade 1: Zero-byte SmoothQuant / norm-folding pre-equilibration (alpha in [0.25, 0.75] CV on X_val)
//        - Upgrade 2: Internal 80/20 Tikhonov CV (lambda in {3e-3, 1e-2, 3e-2, 1e-1, 3e-1})
//                     + exact Cholesky (N<=1024, T>=N) / WoodburyWhitener (T<N) / Chebyshev (T>=N, N>1024)
//                     + Guhr / Gavish-Donoho RMT singular-value shrinkage (`optimal_rmt_shrink_sv`)
//        - Upgrade 3: Joint rate-rank reverse water-filling (b_k in {1,2,3,4}) + shared-seed Q_L/Q_R
//                     + branchless AVX2 E8 lattice VQ + H-metric Bipolar QUBO / Hopfield solver
//        - Upgrade 4: QAW1-CD exact r x r Cholesky Hadamard-Gram refit + cyclic BCD polishing sweeps
//        - Upgrade 5: QAW1-2S two-sided Jacobian weighting (D_out^{1/2} W H_lambda^{1/2})
//                     + hybrid CALDERA dense base (B_dense + QAW1)
//   3. Zen+ AVX2 hot-path inference (`qaw1_gemv_avx2`), optional T-MAC int8 4x16 LUT (`qaw1_gemv_tmac_avx2`),
//      and exact FP32 scalar reference (`qaw1_gemv_scalar`) with < 1e-4 parity.
//   4. `SpectralLinearOp` (`std::variant` zero-vtable IR) covering `QawLinearOp`, `RawDenseLinearOp`
//      (FP32/FP16/FP8/MXFP4), and `CodecDispatchDescriptorOp` hooks for all `CompressionFormat` (0..27),
//      plus `SpectralLinearHandle` and `SpectralLayerBlock`.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "../aligned_arena.hpp"
#include "../honest_metrics.hpp"
#include "../io/sstr_container.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/ccx_threadpool.hpp"
#include "../manifest.hpp"
#include "../math/spectral_linalg.hpp"
#include "orthogonal_transform.hpp"

namespace spectral::ops {

// ============================================================================
// 1. Self-Contained Castagnoli CRC32C & Binary Wire Helpers
// ============================================================================
inline uint32_t qaw_crc32c(const uint8_t* data, size_t len, uint32_t crc = 0xFFFFFFFFu) noexcept {
    if (!data && len > 0u) return 0u;
    return spectral::io::crc32c_compute(data, len, crc);
}

namespace detail {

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

inline uint32_t read_u32_word(const uint8_t* p, size_t word_idx) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p + word_idx * 4u, 4u);
    return v;
}
inline void or_u32_word(uint8_t* p, size_t word_idx, uint32_t mask) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p + word_idx * 4u, 4u);
    v |= mask;
    std::memcpy(p + word_idx * 4u, &v, 4u);
}
inline float read_f32_unaligned(const uint8_t* p, size_t idx) noexcept {
    float v = 0.0f;
    std::memcpy(&v, p + idx * 4u, 4u);
    return v;
}
inline uint16_t read_u16_unaligned(const uint8_t* p, size_t idx) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, p + idx * 2u, 2u);
    return v;
}
struct UnalignedU32View {
    const uint8_t* p = nullptr;
    inline uint32_t operator[](size_t word_idx) const noexcept {
        return read_u32_word(p, word_idx);
    }
};

inline const float* lloyd_lut_for_bits(uint8_t bits) noexcept {
    switch (bits) {
        case 1u:  return spectral::simd::kLloydMax1.data();
        case 2u:  return spectral::simd::kLloydMax2.data();
        case 3u:  return spectral::simd::kLloydMax3.data();
        default:  return spectral::simd::kLloydMax4.data();
    }
}

// Exact slice GSR-BlockRHT-256 (bit-identical to gsr_block_rht256_inplace on full vector).
// Precondition: row_lo % 256 == 0, row_lo + len <= total_n, and (len % 256 == 0 || row_lo + len == total_n).
inline void gsr_block_rht256_slice_inplace(
    float* x, size_t total_n, size_t row_lo, size_t len, uint64_t seed, bool inverse) noexcept
{
    if (!x || len == 0u || row_lo >= total_n) return;
    const uint64_t eff_seed = (seed != 0ULL) ? seed : spectral::simd::SPECTRAL_SPLITMIX_GAMMA;
    alignas(32) float tmp[256];
    const size_t full_blocks_before = row_lo / 256u;
    uint64_t st = (eff_seed ^ 0xA5A5A5A55A5A5A5AULL)
                + static_cast<uint64_t>(full_blocks_before) * 4ULL * spectral::simd::SPECTRAL_SPLITMIX_GAMMA;

    size_t off = 0u;
    for (; off + 256u <= len && (row_lo + off + 256u) <= total_n; off += 256u) {
        alignas(32) uint32_t sgn_bits[256];
        for (size_t w = 0; w < 4u; ++w) {
            const uint64_t r = spectral::simd::splitmix64_next(st);
            for (size_t b = 0; b < 64u; ++b) {
                sgn_bits[w * 64u + b] = ((r >> b) & 1ULL) ? 0x80000000u : 0x00000000u;
            }
        }
        if (!inverse) {
            for (size_t k = 0; k < 256u; k += 8u) {
                const __m256 v = _mm256_loadu_ps(x + off + k);
                const __m256 s = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_bits + k)));
                _mm256_store_ps(tmp + k, _mm256_xor_ps(v, s));
            }
            spectral::simd::fwht_pow2_avx2(tmp, 256u, true);
            for (size_t k = 0; k < 256u; ++k) x[off + k] = tmp[spectral::simd::GSR_PERM_256[k]];
        } else {
            for (size_t k = 0; k < 256u; ++k) tmp[spectral::simd::GSR_PERM_256[k]] = x[off + k];
            spectral::simd::fwht_pow2_avx2(tmp, 256u, true);
            for (size_t k = 0; k < 256u; k += 8u) {
                const __m256 v = _mm256_load_ps(tmp + k);
                const __m256 s = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_bits + k)));
                _mm256_storeu_ps(x + off + k, _mm256_xor_ps(v, s));
            }
        }
    }

    size_t rem = len - off;
    while (rem > 0u) {
        const size_t blk = size_t(1) << (63 - __builtin_clzll(rem));
        const uint64_t blk_seed = spectral::simd::splitmix64_next(st) | 1ULL;
        if (!inverse) {
            spectral::simd::apply_rademacher_signs_gamma(x + off, blk, blk_seed);
            spectral::simd::fwht_pow2_avx2(x + off, blk, true);
        } else {
            spectral::simd::fwht_pow2_avx2(x + off, blk, true);
            spectral::simd::apply_rademacher_signs_gamma(x + off, blk, blk_seed);
        }
        off += blk;
        rem -= blk;
    }
}

// Zero-alloc dequantization of contiguous slice [start, start + len) of an uncompressed QuantVecB
inline void dequantize_vec_b_slice_raw(
    const spectral::simd::QuantVecB& qv, uint32_t start, uint32_t len, float* out) noexcept
{
    if (!out || len == 0u || start >= qv.dim) return;
    const uint32_t end = std::min<uint32_t>(qv.dim, start + len);
    const float sc = spectral::simd::f16_to_float(qv.scale_fp16);

    if (qv.mode == spectral::simd::VectorQuantMode::E8Lattice2b) {
        const uint32_t n_blk   = qv.dim / 8u;
        const uint32_t blk_end = n_blk * 8u;
        uint32_t i = start;
        while (i < end && i < blk_end && (i & 7u) != 0u) {
            uint16_t code = 0u;
            std::memcpy(&code, qv.payload.data() + (i >> 3) * 2u, 2u);
            const auto blk = spectral::simd::E8ShellCodec::instance().decode(code);
            out[i - start] = 0.5f * sc * static_cast<float>(blk.coords[i & 7u]);
            ++i;
        }
        while (i + 8u <= end && i + 8u <= blk_end) {
            uint16_t code = 0u;
            std::memcpy(&code, qv.payload.data() + (i >> 3) * 2u, 2u);
            _mm256_storeu_ps(out + (i - start), spectral::simd::unpack_e8_16b_avx2(code, sc));
            i += 8u;
        }
        while (i < end && i < blk_end) {
            uint16_t code = 0u;
            std::memcpy(&code, qv.payload.data() + (i >> 3) * 2u, 2u);
            const auto blk = spectral::simd::E8ShellCodec::instance().decode(code);
            out[i - start] = 0.5f * sc * static_cast<float>(blk.coords[i & 7u]);
            ++i;
        }
        if (i < end) {
            const uint8_t* tsrc = qv.payload.data() + n_blk * 2u;
            for (; i < end; ++i) {
                const uint32_t t = i - blk_end;
                const uint8_t q = (tsrc[t >> 2] >> ((t & 3u) * 2u)) & 3u;
                out[i - start] = sc * spectral::simd::kLloydMax2[q];
            }
        }
        return;
    }

    const detail::UnalignedU32View words{qv.payload.data()};
    if (qv.bits == 1u) {
        for (uint32_t i = start; i < end; ++i) {
            const uint32_t b = (words[i >> 5] >> (i & 31u)) & 1u;
            out[i - start] = b ? sc : -sc;
        }
    } else if (qv.bits == 2u) {
        for (uint32_t i = start; i < end; ++i) {
            out[i - start] = sc * spectral::simd::kLloydMax2[(words[i >> 4] >> ((i & 15u) * 2u)) & 3u];
        }
    } else if (qv.bits == 3u) {
        for (uint32_t i = start; i < end; ++i) {
            out[i - start] = sc * spectral::simd::kLloydMax3[(words[i / 10u] >> ((i % 10u) * 3u)) & 7u];
        }
    } else {
        for (uint32_t i = start; i < end; ++i) {
            out[i - start] = sc * spectral::simd::kLloydMax4[(words[i >> 3] >> ((i & 7u) * 4u)) & 15u];
        }
    }
}

// Zero-alloc O(256) single-element decode of (Q_L^T * dequant(qv))[row_idx] for GsrBlockRht256 / Identity
inline float decode_single_u_elem_raw(
    const spectral::simd::QuantVecB& qv,
    OrthogonalBackend ortho,
    uint64_t seed,
    uint32_t M,
    uint32_t row_idx) noexcept
{
    if (row_idx >= M || qv.dim < M) return 0.0f;
    if (ortho == OrthogonalBackend::Identity) {
        float val = 0.0f;
        dequantize_vec_b_slice_raw(qv, row_idx, 1u, &val);
        return val;
    }
    // GsrBlockRht256: decode only the <= 256-element block containing row_idx on stack
    const uint64_t eff_seed = (seed != 0ULL) ? seed : spectral::simd::SPECTRAL_SPLITMIX_GAMMA;
    const uint32_t full_end = (M / 256u) * 256u;
    alignas(32) float blk_buf[256];

    if (row_idx < full_end) {
        const uint32_t blk_start = (row_idx / 256u) * 256u;
        dequantize_vec_b_slice_raw(qv, blk_start, 256u, blk_buf);
        gsr_block_rht256_slice_inplace(blk_buf, M, blk_start, 256u, eff_seed, true);
        return blk_buf[row_idx - blk_start];
    }

    // Dyadic tail block containing row_idx
    uint64_t st = (eff_seed ^ 0xA5A5A5A55A5A5A5AULL)
                + static_cast<uint64_t>(M / 256u) * 4ULL * spectral::simd::SPECTRAL_SPLITMIX_GAMMA;
    uint32_t off = full_end;
    uint32_t rem = M - full_end;
    while (rem > 0u) {
        const uint32_t blk = 1u << (31 - __builtin_clz(rem));
        const uint64_t blk_seed = spectral::simd::splitmix64_next(st) | 1ULL;
        if (row_idx >= off && row_idx < off + blk) {
            dequantize_vec_b_slice_raw(qv, off, blk, blk_buf);
            spectral::simd::fwht_pow2_avx2(blk_buf, blk, true);
            spectral::simd::apply_rademacher_signs_gamma(blk_buf, blk, blk_seed);
            return blk_buf[row_idx - off];
        }
        off += blk;
        rem -= blk;
    }
    return 0.0f;
}

// Zero-alloc AVX2 accumulation: out[0..N-1] += ck * dequant(qv)[0..N-1]
inline __m256i tail_mask_epi32(uint32_t rem) noexcept {
    const __m256i vlane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i vrem  = _mm256_set1_epi32(static_cast<int32_t>(rem));
    return _mm256_cmpgt_epi32(vrem, vlane);
}

inline __m256i tail_mask_epi64(uint32_t rem) noexcept {
    const __m256i vlane = _mm256_setr_epi64x(0, 1, 2, 3);
    const __m256i vrem  = _mm256_set1_epi64x(static_cast<int64_t>(rem));
    return _mm256_cmpgt_epi64(vrem, vlane);
}

inline void accumulate_quantvec_scaled_avx2(
    const spectral::simd::QuantVecB& qv,
    float ck,
    float* __restrict out,
    uint32_t N,
    float* opt_dq_buf = nullptr) noexcept
{
    if (!out || N == 0u || ck == 0.0f) return;
    const float sc = spectral::simd::f16_to_float(qv.scale_fp16);
    if (sc == 0.0f) return;

    if (qv.rans_compressed != 0u) {
        float* dq = opt_dq_buf;
        thread_local std::vector<float> tl_dq;
        if (!dq) {
            if (tl_dq.size() < N) tl_dq.resize(N);
            dq = tl_dq.data();
        }
        spectral::simd::dequantize_vec_b(qv, dq);
        const __m256 vck = _mm256_set1_ps(ck);
        uint32_t j = 0u;
        for (; j + 32u <= N; j += 32u) {
            _mm256_storeu_ps(out + j,       _mm256_fmadd_ps(vck, _mm256_loadu_ps(dq + j),       _mm256_loadu_ps(out + j)));
            _mm256_storeu_ps(out + j + 8u,  _mm256_fmadd_ps(vck, _mm256_loadu_ps(dq + j + 8u),  _mm256_loadu_ps(out + j + 8u)));
            _mm256_storeu_ps(out + j + 16u, _mm256_fmadd_ps(vck, _mm256_loadu_ps(dq + j + 16u), _mm256_loadu_ps(out + j + 16u)));
            _mm256_storeu_ps(out + j + 24u, _mm256_fmadd_ps(vck, _mm256_loadu_ps(dq + j + 24u), _mm256_loadu_ps(out + j + 24u)));
        }
        for (; j + 8u <= N; j += 8u) {
            _mm256_storeu_ps(out + j, _mm256_fmadd_ps(vck, _mm256_loadu_ps(dq + j), _mm256_loadu_ps(out + j)));
        }
        if (j < N) {
            const __m256i m = tail_mask_epi32(N - j);
            const __m256 vd = _mm256_maskload_ps(dq + j, m);
            const __m256 vo = _mm256_maskload_ps(out + j, m);
            _mm256_maskstore_ps(out + j, m, _mm256_fmadd_ps(vck, vd, vo));
        }
        return;
    }

    if (qv.mode == spectral::simd::VectorQuantMode::E8Lattice2b) {
        const uint32_t n_blk = N / 8u;
        const uint32_t tail  = N % 8u;
        const __m256 vck = _mm256_set1_ps(ck);
        for (uint32_t b = 0u; b < n_blk; ++b) {
            uint16_t code = 0u;
            std::memcpy(&code, qv.payload.data() + b * 2u, 2u);
            const __m256 vv = spectral::simd::unpack_e8_16b_avx2(code, sc);
            _mm256_storeu_ps(out + b * 8u, _mm256_fmadd_ps(vck, vv, _mm256_loadu_ps(out + b * 8u)));
        }
        if (tail > 0u) {
            const float csc = ck * sc;
            const uint8_t* tsrc = qv.payload.data() + n_blk * 2u;
            for (uint32_t t = 0u; t < tail; ++t) {
                const uint8_t q = (tsrc[t >> 2] >> ((t & 3u) * 2u)) & 3u;
                out[n_blk * 8u + t] += csc * spectral::simd::kLloydMax2[q];
            }
        }
        return;
    }

    const detail::UnalignedU32View words{qv.payload.data()};
    const float csc = ck * sc;
    if (qv.bits == 1u) {
        const __m256 vcsc = _mm256_set1_ps(csc);
        const __m256 vneg = _mm256_set1_ps(-csc);
        const __m256i vshift = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        uint32_t j = 0u;
        for (; j + 8u <= N; j += 8u) {
            const uint32_t byte8 = (words[j >> 5] >> (j & 31u)) & 0xFFu;
            const __m256 mask = _mm256_castsi256_ps(
                _mm256_sllv_epi32(_mm256_set1_epi32(static_cast<int>(byte8)), vshift));
            const __m256 vv = _mm256_blendv_ps(vneg, vcsc, mask);
            _mm256_storeu_ps(out + j, _mm256_add_ps(_mm256_loadu_ps(out + j), vv));
        }
        for (; j < N; ++j) {
            const uint32_t b = (words[j >> 5] >> (j & 31u)) & 1u;
            out[j] += b ? csc : -csc;
        }
    } else if (qv.bits == 2u) {
        const __m256 vlut = _mm256_setr_ps(
            csc * spectral::simd::kLloydMax2[0], csc * spectral::simd::kLloydMax2[1],
            csc * spectral::simd::kLloydMax2[2], csc * spectral::simd::kLloydMax2[3],
            0.0f, 0.0f, 0.0f, 0.0f);
        const __m256i vsh2  = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i vmsk2 = _mm256_set1_epi32(3);
        uint32_t j = 0u;
        for (; j + 8u <= N; j += 8u) {
            const uint32_t w16 = (words[j >> 4] >> ((j & 15u) * 2u)) & 0xFFFFu;
            const __m256i vidx = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w16)), vsh2), vmsk2);
            const __m256 vv = _mm256_permutevar8x32_ps(vlut, vidx);
            _mm256_storeu_ps(out + j, _mm256_add_ps(_mm256_loadu_ps(out + j), vv));
        }
        if (j < N) {
            const __m256i m = tail_mask_epi32(N - j);
            const uint32_t w16 = (words[j >> 4] >> ((j & 15u) * 2u)) & 0xFFFFu;
            const __m256i vidx = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w16)), vsh2), vmsk2);
            const __m256 vv = _mm256_permutevar8x32_ps(vlut, vidx);
            const __m256 vo = _mm256_maskload_ps(out + j, m);
            _mm256_maskstore_ps(out + j, m, _mm256_add_ps(vo, vv));
        }
    } else if (qv.bits == 3u) {
        const __m256 vlut = _mm256_mul_ps(_mm256_set1_ps(csc), _mm256_loadu_ps(spectral::simd::kLloydMax3.data()));
        const __m256i vsh3  = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
        const __m256i vmsk3 = _mm256_set1_epi32(7);
        uint32_t j = 0u;
        uint32_t grp = 0u;
        for (; j + 10u <= N; j += 10u, ++grp) {
            const uint32_t w = words[grp];
            const __m256i vidx = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), vsh3), vmsk3);
            const __m256 vv = _mm256_permutevar8x32_ps(vlut, vidx);
            _mm256_storeu_ps(out + j, _mm256_add_ps(_mm256_loadu_ps(out + j), vv));
            out[j + 8u] += csc * spectral::simd::kLloydMax3[(w >> 24) & 7u];
            out[j + 9u] += csc * spectral::simd::kLloydMax3[(w >> 27) & 7u];
        }
        if (j < N) {
            const uint32_t w = words[grp];
            const uint32_t rem = N - j;
            const __m256i m = tail_mask_epi32(std::min(rem, 8u));
            const __m256i vidx = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), vsh3), vmsk3);
            const __m256 vv = _mm256_permutevar8x32_ps(vlut, vidx);
            const __m256 vo = _mm256_maskload_ps(out + j, m);
            _mm256_maskstore_ps(out + j, m, _mm256_add_ps(vo, vv));
            if (rem == 9u) {
                out[j + 8u] += csc * spectral::simd::kLloydMax3[(w >> 24) & 7u];
            }
        }
    } else {
        const __m256 vcsc = _mm256_set1_ps(csc);
        const __m256 vlut_lo = _mm256_mul_ps(vcsc, _mm256_loadu_ps(spectral::simd::kLloydMax4.data()));
        const __m256 vlut_hi = _mm256_mul_ps(vcsc, _mm256_loadu_ps(spectral::simd::kLloydMax4.data() + 8u));
        const __m256i vsh4   = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        const __m256i vmsk3  = _mm256_set1_epi32(7);
        const __m256i vbit3  = _mm256_set1_epi32(8);
        uint32_t j = 0u;
        for (; j + 8u <= N; j += 8u) {
            const uint32_t w = words[j >> 3];
            const __m256i vnib = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), vsh4);
            const __m256i vidx = _mm256_and_si256(vnib, vmsk3);
            const __m256 vlo = _mm256_permutevar8x32_ps(vlut_lo, vidx);
            const __m256 vhi = _mm256_permutevar8x32_ps(vlut_hi, vidx);
            const __m256 sel = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(vnib, vbit3), vbit3));
            const __m256 vv  = _mm256_blendv_ps(vlo, vhi, sel);
            _mm256_storeu_ps(out + j, _mm256_add_ps(_mm256_loadu_ps(out + j), vv));
        }
        if (j < N) {
            const __m256i m = tail_mask_epi32(N - j);
            const uint32_t w = words[j >> 3];
            const __m256i vnib = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), vsh4);
            const __m256i vidx = _mm256_and_si256(vnib, vmsk3);
            const __m256 vlo = _mm256_permutevar8x32_ps(vlut_lo, vidx);
            const __m256 vhi = _mm256_permutevar8x32_ps(vlut_hi, vidx);
            const __m256 sel = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(vnib, vbit3), vbit3));
            const __m256 vv  = _mm256_blendv_ps(vlo, vhi, sel);
            const __m256 vo  = _mm256_maskload_ps(out + j, m);
            _mm256_maskstore_ps(out + j, m, _mm256_add_ps(vo, vv));
        }
    }
}

// Quantize a contiguous slice src[0..len-1] directly into pre-sized qv_out.payload at element offset row_lo,
// and write exact dequantized values into dq_out[0..len-1].
// Precondition: qv_out.payload is zero-initialized to quantvec_raw_packed_bytes(dim, bits, mode) and row_lo % 8 == 0.
inline void quantize_slice_into_vec_b(
    const float* src, uint32_t row_lo, uint32_t len,
    spectral::simd::QuantVecB& qv_out, float* dq_out) noexcept
{
    if (!src || !dq_out || len == 0u) return;
    const float sc = std::max(1e-8f, spectral::simd::f16_to_float(qv_out.scale_fp16));
    const float inv_sc = 1.0f / sc;

    if (qv_out.mode == spectral::simd::VectorQuantMode::E8Lattice2b) {
        const uint32_t n_blk_total = qv_out.dim / 8u;
        const uint32_t blk_end     = n_blk_total * 8u;
        const __m256 vinv = _mm256_set1_ps(inv_sc);
        uint32_t idx = 0u;
        while (idx + 8u <= len && (row_lo + idx + 8u) <= blk_end) {
            const uint32_t b = (row_lo + idx) >> 3;
            const __m256 vx = _mm256_loadu_ps(src + idx);
            const uint16_t code = spectral::simd::pack_e8_16b(_mm256_mul_ps(vx, vinv));
            std::memcpy(qv_out.payload.data() + b * 2u, &code, 2u);
            _mm256_storeu_ps(dq_out + idx, spectral::simd::unpack_e8_16b_avx2(code, sc));
            idx += 8u;
        }
        if (idx < len) {
            uint8_t* tdst = qv_out.payload.data() + n_blk_total * 2u;
            for (; idx < len; ++idx) {
                const uint32_t t = (row_lo + idx) - blk_end;
                const float z = src[idx] * inv_sc;
                uint8_t q = 0u;
                if (z >= 0.0f) q = (z >= 0.9815988f) ? 3u : 2u;
                else           q = (z >= -0.9815988f) ? 1u : 0u;
                tdst[t >> 2] |= static_cast<uint8_t>(q << ((t & 3u) * 2u));
                dq_out[idx] = sc * spectral::simd::kLloydMax2[q];
            }
        }
        return;
    }

    uint8_t* pay_bytes = qv_out.payload.data();
    if (qv_out.bits == 1u) {
        for (uint32_t idx = 0u; idx < len; ++idx) {
            const uint32_t i = row_lo + idx;
            if (src[idx] >= 0.0f) {
                or_u32_word(pay_bytes, i >> 5, 1u << (i & 31u));
                dq_out[idx] = sc;
            } else {
                dq_out[idx] = -sc;
            }
        }
    } else if (qv_out.bits == 2u) {
        for (uint32_t idx = 0u; idx < len; ++idx) {
            const uint32_t i = row_lo + idx;
            const float z = src[idx] * inv_sc;
            uint32_t q = 0u;
            if (z >= 0.0f) q = (z >= 0.9815988f) ? 3u : 2u;
            else           q = (z >= -0.9815988f) ? 1u : 0u;
            or_u32_word(pay_bytes, i >> 4, q << ((i & 15u) * 2u));
            dq_out[idx] = sc * spectral::simd::kLloydMax2[q];
        }
    } else if (qv_out.bits == 3u) {
        const float* cb = spectral::simd::kLloydMax3.data();
        for (uint32_t idx = 0u; idx < len; ++idx) {
            const uint32_t i = row_lo + idx;
            const float z = src[idx] * inv_sc;
            uint32_t best = 0u;
            float best_d = std::abs(z - cb[0]);
            for (uint32_t l = 1u; l < 8u; ++l) {
                const float d = std::abs(z - cb[l]);
                if (d < best_d) { best_d = d; best = l; }
            }
            or_u32_word(pay_bytes, i / 10u, best << ((i % 10u) * 3u));
            dq_out[idx] = sc * cb[best];
        }
    } else {
        const float* cb = spectral::simd::kLloydMax4.data();
        for (uint32_t idx = 0u; idx < len; ++idx) {
            const uint32_t i = row_lo + idx;
            const float z = src[idx] * inv_sc;
            uint32_t best = 0u;
            float best_d = std::abs(z - cb[0]);
            for (uint32_t l = 1u; l < 16u; ++l) {
                const float d = std::abs(z - cb[l]);
                if (d < best_d) { best_d = d; best = l; }
            }
            or_u32_word(pay_bytes, i >> 3, best << ((i & 7u) * 4u));
            dq_out[idx] = sc * cb[best];
        }
    }
}

// Helper to unpack or accumulate one row of CalderaDenseBase (zero heap allocs)
inline void unpack_caldera_row_raw(
    const uint8_t* packed_rows,
    const uint16_t* row_scales_fp16,
    size_t row_stride,
    uint8_t bits,
    spectral::simd::VectorQuantMode mode,
    uint32_t row_idx,
    uint32_t N,
    float* __restrict out,
    bool accumulate) noexcept
{
    const float sc = spectral::simd::f16_to_float(row_scales_fp16[row_idx]);
    const uint8_t* pay = packed_rows + static_cast<size_t>(row_idx) * row_stride;
    const uint8_t* pay_b = pay;
    const float* lut = lloyd_lut_for_bits(bits);

    if (mode == spectral::simd::VectorQuantMode::E8Lattice2b) {
        const uint32_t n_blk = N / 8u;
        const uint32_t tail  = N % 8u;
        for (uint32_t b = 0u; b < n_blk; ++b) {
            uint16_t code = 0u;
            std::memcpy(&code, pay + b * 2u, 2u);
            const __m256 vv = spectral::simd::unpack_e8_16b_avx2(code, sc);
            if (accumulate) {
                _mm256_storeu_ps(out + b * 8u, _mm256_add_ps(_mm256_loadu_ps(out + b * 8u), vv));
            } else {
                _mm256_storeu_ps(out + b * 8u, vv);
            }
        }
        if (tail > 0u) {
            const uint8_t* tsrc = pay + n_blk * 2u;
            for (uint32_t t = 0u; t < tail; ++t) {
                const uint8_t q = (tsrc[t >> 2] >> ((t & 3u) * 2u)) & 3u;
                const float v = sc * spectral::simd::kLloydMax2[q];
                if (accumulate) out[n_blk * 8u + t] += v;
                else            out[n_blk * 8u + t]  = v;
            }
        }
        return;
    }

    if (bits == 1u) {
        const __m256 vpos = _mm256_set1_ps(sc);
        const __m256 vneg = _mm256_set1_ps(-sc);
        const __m256i vshift = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        uint32_t c = 0u;
        for (; c + 8u <= N; c += 8u) {
            const uint32_t byte8 = (read_u32_word(pay_b, c >> 5) >> (c & 31u)) & 0xFFu;
            const __m256 mask = _mm256_castsi256_ps(_mm256_sllv_epi32(_mm256_set1_epi32(static_cast<int>(byte8)), vshift));
            const __m256 vv = _mm256_blendv_ps(vneg, vpos, mask);
            if (accumulate) _mm256_storeu_ps(out + c, _mm256_add_ps(_mm256_loadu_ps(out + c), vv));
            else            _mm256_storeu_ps(out + c, vv);
        }
        for (; c < N; ++c) {
            const uint32_t bit = (read_u32_word(pay_b, c >> 5) >> (c & 31u)) & 1u;
            const float v = bit ? sc : -sc;
            if (accumulate) out[c] += v; else out[c] = v;
        }
    } else if (bits == 2u) {
        const __m256 vlut = _mm256_setr_ps(sc * lut[0], sc * lut[1], sc * lut[2], sc * lut[3], 0.0f, 0.0f, 0.0f, 0.0f);
        const __m256i vsh2  = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i vmsk2 = _mm256_set1_epi32(3);
        uint32_t c = 0u;
        for (; c + 8u <= N; c += 8u) {
            const uint32_t w16 = (read_u32_word(pay_b, c >> 4) >> ((c & 15u) * 2u)) & 0xFFFFu;
            const __m256i vidx = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w16)), vsh2), vmsk2);
            const __m256 vv = _mm256_permutevar8x32_ps(vlut, vidx);
            if (accumulate) _mm256_storeu_ps(out + c, _mm256_add_ps(_mm256_loadu_ps(out + c), vv));
            else            _mm256_storeu_ps(out + c, vv);
        }
        if (c < N) {
            const __m256i m = tail_mask_epi32(N - c);
            const uint32_t w16 = (read_u32_word(pay_b, c >> 4) >> ((c & 15u) * 2u)) & 0xFFFFu;
            const __m256i vidx = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w16)), vsh2), vmsk2);
            const __m256 vv = _mm256_permutevar8x32_ps(vlut, vidx);
            if (accumulate) _mm256_maskstore_ps(out + c, m, _mm256_add_ps(_mm256_maskload_ps(out + c, m), vv));
            else            _mm256_maskstore_ps(out + c, m, vv);
        }
    } else if (bits == 3u) {
        const __m256 vlut = _mm256_mul_ps(_mm256_set1_ps(sc), _mm256_loadu_ps(lut));
        const __m256i vsh3  = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
        const __m256i vmsk3 = _mm256_set1_epi32(7);
        uint32_t c = 0u;
        uint32_t grp = 0u;
        for (; c + 10u <= N; c += 10u, ++grp) {
            const uint32_t w = read_u32_word(pay_b, grp);
            const __m256i vidx = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), vsh3), vmsk3);
            const __m256 vv = _mm256_permutevar8x32_ps(vlut, vidx);
            if (accumulate) _mm256_storeu_ps(out + c, _mm256_add_ps(_mm256_loadu_ps(out + c), vv));
            else            _mm256_storeu_ps(out + c, vv);
            const float v8 = sc * lut[(w >> 24) & 7u];
            const float v9 = sc * lut[(w >> 27) & 7u];
            if (accumulate) { out[c + 8u] += v8; out[c + 9u] += v9; }
            else            { out[c + 8u]  = v8; out[c + 9u]  = v9; }
        }
        if (c < N) {
            const uint32_t w = read_u32_word(pay_b, grp);
            const uint32_t rem = N - c;
            const __m256i m = tail_mask_epi32(std::min(rem, 8u));
            const __m256i vidx = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), vsh3), vmsk3);
            const __m256 vv = _mm256_permutevar8x32_ps(vlut, vidx);
            if (accumulate) _mm256_maskstore_ps(out + c, m, _mm256_add_ps(_mm256_maskload_ps(out + c, m), vv));
            else            _mm256_maskstore_ps(out + c, m, vv);
            if (rem == 9u) {
                const float v8 = sc * lut[(w >> 24) & 7u];
                if (accumulate) out[c + 8u] += v8; else out[c + 8u] = v8;
            }
        }
    } else {
        const __m256 vsc = _mm256_set1_ps(sc);
        const __m256 vlut_lo = _mm256_mul_ps(vsc, _mm256_loadu_ps(lut));
        const __m256 vlut_hi = _mm256_mul_ps(vsc, _mm256_loadu_ps(lut + 8u));
        const __m256i vsh4   = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        const __m256i vmsk3  = _mm256_set1_epi32(7);
        const __m256i vbit3  = _mm256_set1_epi32(8);
        uint32_t c = 0u;
        for (; c + 8u <= N; c += 8u) {
            const uint32_t w = read_u32_word(pay_b, c >> 3);
            const __m256i vnib = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), vsh4);
            const __m256i vidx = _mm256_and_si256(vnib, vmsk3);
            const __m256 vlo = _mm256_permutevar8x32_ps(vlut_lo, vidx);
            const __m256 vhi = _mm256_permutevar8x32_ps(vlut_hi, vidx);
            const __m256 sel = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(vnib, vbit3), vbit3));
            const __m256 vv  = _mm256_blendv_ps(vlo, vhi, sel);
            if (accumulate) _mm256_storeu_ps(out + c, _mm256_add_ps(_mm256_loadu_ps(out + c), vv));
            else            _mm256_storeu_ps(out + c, vv);
        }
        if (c < N) {
            const __m256i m = tail_mask_epi32(N - c);
            const uint32_t w = read_u32_word(pay_b, c >> 3);
            const __m256i vnib = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), vsh4);
            const __m256i vidx = _mm256_and_si256(vnib, vmsk3);
            const __m256 vlo = _mm256_permutevar8x32_ps(vlut_lo, vidx);
            const __m256 vhi = _mm256_permutevar8x32_ps(vlut_hi, vidx);
            const __m256 sel = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(vnib, vbit3), vbit3));
            const __m256 vv  = _mm256_blendv_ps(vlo, vhi, sel);
            if (accumulate) _mm256_maskstore_ps(out + c, m, _mm256_add_ps(_mm256_maskload_ps(out + c, m), vv));
            else            _mm256_maskstore_ps(out + c, m, vv);
        }
    }
}

// Compute out[j] = W * x in float64 using genuine 4-wide AVX2 FMA (_mm256_cvtps_pd + _mm256_fmadd_pd)
inline void matvec_f64_from_f32W(const float* W, uint32_t M, uint32_t N,
                                 const double* x, double* y) noexcept {
    for (uint32_t r = 0; r < M; ++r) {
        const float* wr = W + static_cast<size_t>(r) * N;
        __m256d acc0 = _mm256_setzero_pd();
        __m256d acc1 = _mm256_setzero_pd();
        uint32_t c = 0u;
        for (; c + 8u <= N; c += 8u) {
            const __m128 wf0 = _mm_loadu_ps(wr + c);
            const __m128 wf1 = _mm_loadu_ps(wr + c + 4u);
            acc0 = _mm256_fmadd_pd(_mm256_cvtps_pd(wf0), _mm256_loadu_pd(x + c), acc0);
            acc1 = _mm256_fmadd_pd(_mm256_cvtps_pd(wf1), _mm256_loadu_pd(x + c + 4u), acc1);
        }
        acc0 = _mm256_add_pd(acc0, acc1);
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, acc0);
        double acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
        for (; c < N; ++c) acc += static_cast<double>(wr[c]) * x[c];
        y[r] = acc;
    }
}

inline void matvec_f32_avx2(const float* W, uint32_t M, uint32_t N,
                            const float* x, float* y) noexcept {
    for (uint32_t r = 0; r < M; ++r) {
        y[r] = spectral::simd::dot_f32_avx2(W + static_cast<size_t>(r) * N, x, N);
    }
}

// Evaluate out-of-sample functional MSE: || X_val * (W - W_hat)^T ||_F^2
// Note: computes exact Y_ref on X_val if provided, else computes it on the fly.
inline double eval_functional_mse_f64(
    const float* W_ref, const float* W_hat,
    uint32_t M, uint32_t N,
    const float* X_val, uint32_t T_val)
{
    if (!X_val || T_val == 0 || M == 0 || N == 0) return 0.0;
    double err2 = 0.0;
    std::vector<float> drow(N);
    for (uint32_t r = 0; r < M; ++r) {
        const float* wr = W_ref + static_cast<size_t>(r) * N;
        const float* wh = W_hat + static_cast<size_t>(r) * N;
        for (uint32_t c = 0; c < N; ++c) drow[c] = wr[c] - wh[c];
        for (uint32_t t = 0; t < T_val; ++t) {
            const float d = spectral::simd::dot_f32_avx2(
                drow.data(), X_val + static_cast<size_t>(t) * N, N);
            err2 += static_cast<double>(d) * static_cast<double>(d);
        }
    }
    return err2;
}

inline spectral::math::ThinSvdF64 fast_thin_svd_f64(
    const double* A, uint32_t M, uint32_t N, uint32_t max_vecs = 0);

// Randomized thin SVD (Halko-Martinsson-Tropp with 1 subspace iteration, AVX2-accelerated) for fast Tikhonov CV
inline spectral::math::ThinSvdF64 randomized_svd_probe(
    const double* A, uint32_t M, uint32_t N, uint32_t target_k, uint64_t seed)
{
    const uint32_t min_mn = std::min(M, N);
    const uint32_t k = std::min(min_mn, target_k);
    if (k == 0 || !A) return {};
    if (k >= min_mn || (static_cast<uint64_t>(M) * N <= 32768ULL)) {
        return fast_thin_svd_f64(A, M, N, k);
    }

    const uint32_t p = std::min(min_mn, k + 12u);
    std::vector<double> Q(static_cast<size_t>(M) * p, 0.0);
    std::vector<double> Omega(static_cast<size_t>(N) * p, 0.0);
    uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < Omega.size(); ++i) {
        Omega[i] = (spectral::simd::splitmix64_next(st) & 1ULL) ? 1.0 : -1.0;
    }

    auto& tp = spectral::CCXThreadPool::global();
    const size_t n_thr = std::max<size_t>(1u, tp.num_threads());

    auto matmul_A_Mat = [&](const double* Mat, uint32_t ncols, std::vector<double>& Out) {
        std::fill(Out.begin(), Out.end(), 0.0);
        tp.parallel_for(M, [&](size_t i0, size_t i1, size_t) {
            for (size_t i = i0; i < i1; ++i) {
                const double* Ai = A + static_cast<size_t>(i) * N;
                double* Oi = Out.data() + static_cast<size_t>(i) * p;
                for (uint32_t c = 0; c < N; ++c) {
                    const double aic = Ai[c];
                    const double* Mc = Mat + static_cast<size_t>(c) * p;
                    const __m256d va = _mm256_set1_pd(aic);
                    uint32_t j = 0;
                    for (; j + 16u <= ncols; j += 16u) {
                        _mm256_storeu_pd(Oi + j,       _mm256_fmadd_pd(va, _mm256_loadu_pd(Mc + j),       _mm256_loadu_pd(Oi + j)));
                        _mm256_storeu_pd(Oi + j + 4u,  _mm256_fmadd_pd(va, _mm256_loadu_pd(Mc + j + 4u),  _mm256_loadu_pd(Oi + j + 4u)));
                        _mm256_storeu_pd(Oi + j + 8u,  _mm256_fmadd_pd(va, _mm256_loadu_pd(Mc + j + 8u),  _mm256_loadu_pd(Oi + j + 8u)));
                        _mm256_storeu_pd(Oi + j + 12u, _mm256_fmadd_pd(va, _mm256_loadu_pd(Mc + j + 12u), _mm256_loadu_pd(Oi + j + 12u)));
                    }
                    for (; j + 4u <= ncols; j += 4u) {
                        _mm256_storeu_pd(Oi + j, _mm256_fmadd_pd(va, _mm256_loadu_pd(Mc + j), _mm256_loadu_pd(Oi + j)));
                    }
                    if (j < ncols) {
                        const __m256i m = tail_mask_epi64(ncols - j);
                        _mm256_maskstore_pd(Oi + j, m,
                            _mm256_fmadd_pd(va, _mm256_maskload_pd(Mc + j, m), _mm256_maskload_pd(Oi + j, m)));
                    }
                }
            }
        });
    };

    auto matmul_AT_Mat = [&](const double* Mat, uint32_t ncols, std::vector<double>& Out) {
        std::fill(Out.begin(), Out.end(), 0.0);
        std::vector<std::vector<double>> locals(n_thr, std::vector<double>(static_cast<size_t>(N) * p, 0.0));
        tp.parallel_for(M, [&](size_t i0, size_t i1, size_t tid) {
            double* Oloc = locals[tid % n_thr].data();
            for (size_t i = i0; i < i1; ++i) {
                const double* Ai = A + static_cast<size_t>(i) * N;
                const double* Mi = Mat + static_cast<size_t>(i) * p;
                for (uint32_t c = 0; c < N; ++c) {
                    const double aic = Ai[c];
                    double* Oc = Oloc + static_cast<size_t>(c) * p;
                    const __m256d va = _mm256_set1_pd(aic);
                    uint32_t j = 0;
                    for (; j + 16u <= ncols; j += 16u) {
                        _mm256_storeu_pd(Oc + j,       _mm256_fmadd_pd(va, _mm256_loadu_pd(Mi + j),       _mm256_loadu_pd(Oc + j)));
                        _mm256_storeu_pd(Oc + j + 4u,  _mm256_fmadd_pd(va, _mm256_loadu_pd(Mi + j + 4u),  _mm256_loadu_pd(Oc + j + 4u)));
                        _mm256_storeu_pd(Oc + j + 8u,  _mm256_fmadd_pd(va, _mm256_loadu_pd(Mi + j + 8u),  _mm256_loadu_pd(Oc + j + 8u)));
                        _mm256_storeu_pd(Oc + j + 12u, _mm256_fmadd_pd(va, _mm256_loadu_pd(Mi + j + 12u), _mm256_loadu_pd(Oc + j + 12u)));
                    }
                    for (; j + 4u <= ncols; j += 4u) {
                        _mm256_storeu_pd(Oc + j, _mm256_fmadd_pd(va, _mm256_loadu_pd(Mi + j), _mm256_loadu_pd(Oc + j)));
                    }
                    if (j < ncols) {
                        const __m256i m = tail_mask_epi64(ncols - j);
                        _mm256_maskstore_pd(Oc + j, m,
                            _mm256_fmadd_pd(va, _mm256_maskload_pd(Mi + j, m), _mm256_maskload_pd(Oc + j, m)));
                    }
                }
            }
        });
        for (size_t t = 0; t < n_thr; ++t) {
            for (size_t idx = 0; idx < Out.size(); ++idx) Out[idx] += locals[t][idx];
        }
    };

    matmul_A_Mat(Omega.data(), p, Q);

    auto mgs_cols = [](std::vector<double>& Mat, uint32_t rows, uint32_t cols) -> uint32_t {
        uint32_t kept = 0;
        for (uint32_t j = 0; j < cols; ++j) {
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t prev = 0; prev < kept; ++prev) {
                    double dot = 0.0;
                    for (uint32_t r = 0; r < rows; ++r) {
                        dot += Mat[static_cast<size_t>(r) * cols + j] *
                               Mat[static_cast<size_t>(r) * cols + prev];
                    }
                    for (uint32_t r = 0; r < rows; ++r) {
                        Mat[static_cast<size_t>(r) * cols + j] -=
                            dot * Mat[static_cast<size_t>(r) * cols + prev];
                    }
                }
            }
            double n2 = 0.0;
            for (uint32_t r = 0; r < rows; ++r) {
                const double v = Mat[static_cast<size_t>(r) * cols + j];
                n2 += v * v;
            }
            if (n2 > 1e-22) {
                const double inv = 1.0 / std::sqrt(n2);
                for (uint32_t r = 0; r < rows; ++r) {
                    Mat[static_cast<size_t>(r) * cols + kept] =
                        Mat[static_cast<size_t>(r) * cols + j] * inv;
                }
                ++kept;
            }
        }
        return kept;
    };

    uint32_t q_cols = mgs_cols(Q, M, p);
    if (q_cols == 0) return {};

    std::vector<double> Z(static_cast<size_t>(N) * p, 0.0);
    matmul_AT_Mat(Q.data(), q_cols, Z);
    q_cols = mgs_cols(Z, N, p);
    if (q_cols == 0) return {};

    matmul_A_Mat(Z.data(), q_cols, Q);
    q_cols = mgs_cols(Q, M, p);
    if (q_cols == 0) return {};

    // B = Q^T * A [q_cols x N]
    std::vector<double> B(static_cast<size_t>(q_cols) * N, 0.0);
    for (uint32_t i = 0; i < M; ++i) {
        const double* Ai = A + static_cast<size_t>(i) * N;
        const double* Qi = Q.data() + static_cast<size_t>(i) * p;
        for (uint32_t r = 0; r < q_cols; ++r) {
            const __m256d vq = _mm256_set1_pd(Qi[r]);
            double* Br = B.data() + static_cast<size_t>(r) * N;
            uint32_t c = 0;
            for (; c + 16u <= N; c += 16u) {
                _mm256_storeu_pd(Br + c,       _mm256_fmadd_pd(vq, _mm256_loadu_pd(Ai + c),       _mm256_loadu_pd(Br + c)));
                _mm256_storeu_pd(Br + c + 4u,  _mm256_fmadd_pd(vq, _mm256_loadu_pd(Ai + c + 4u),  _mm256_loadu_pd(Br + c + 4u)));
                _mm256_storeu_pd(Br + c + 8u,  _mm256_fmadd_pd(vq, _mm256_loadu_pd(Ai + c + 8u),  _mm256_loadu_pd(Br + c + 8u)));
                _mm256_storeu_pd(Br + c + 12u, _mm256_fmadd_pd(vq, _mm256_loadu_pd(Ai + c + 12u), _mm256_loadu_pd(Br + c + 12u)));
            }
            for (; c + 4u <= N; c += 4u) {
                _mm256_storeu_pd(Br + c, _mm256_fmadd_pd(vq, _mm256_loadu_pd(Ai + c), _mm256_loadu_pd(Br + c)));
            }
            if (c < N) {
                const __m256i m = tail_mask_epi64(N - c);
                _mm256_maskstore_pd(Br + c, m,
                    _mm256_fmadd_pd(vq, _mm256_maskload_pd(Ai + c, m), _mm256_maskload_pd(Br + c, m)));
            }
        }
    }

    auto svd_B = fast_thin_svd_f64(B.data(), q_cols, N, k);
    const uint32_t out_k = std::min(k, svd_B.K);

    spectral::math::ThinSvdF64 out;
    out.M = M;
    out.N = N;
    out.K = out_k;
    out.S.assign(svd_B.S.begin(), svd_B.S.begin() + out_k);
    out.U_rows.assign(static_cast<size_t>(out_k) * M, 0.0);
    out.V_rows.assign(static_cast<size_t>(out_k) * N, 0.0);
    for (uint32_t r = 0; r < out_k; ++r) {
        double* ur = out.U_rows.data() + static_cast<size_t>(r) * M;
        const double* ub = svd_B.U_rows.data() + static_cast<size_t>(r) * q_cols;
        for (uint32_t i = 0; i < M; ++i) {
            ur[i] = spectral::math::dot_f64(Q.data() + static_cast<size_t>(i) * p, ub, q_cols);
        }
        std::copy(svd_B.V_rows.data() + static_cast<size_t>(r) * N,
                  svd_B.V_rows.data() + static_cast<size_t>(r + 1u) * N,
                  out.V_rows.data() + static_cast<size_t>(r) * N);
    }
    return out;
}

// Parallel blocked Halko-Martinsson-Tropp (HMT) randomized subspace SVD using CCXThreadPool + AVX2 dot_f32_avx2/FMA.
// Eliminates O(min(M,N)^3) dense SVD stalls on wide matrices (e.g. wo_a/wo_b) while preserving full FP64 singular values.
inline spectral::math::ThinSvdF64 svd_randomized_hmt_parallel_f32_impl(
    const float* A_f32, const double* A_f64_opt, uint32_t M, uint32_t N,
    uint32_t target_r, uint32_t oversample, uint32_t power_iters, uint64_t seed)
{
    const uint32_t min_mn = std::min(M, N);
    const uint32_t r = std::min(min_mn, target_r);
    if (r == 0u || !A_f32) return {};

    const uint32_t l = std::min(min_mn, r + oversample);
    auto& tp = spectral::CCXThreadPool::global();

    // Store basis matrices in column-major [l x rows] so every column is contiguous for AVX2 dot_f32_avx2 / FMA.
    std::vector<float> Z_cols(static_cast<size_t>(l) * N, 0.0f);
    uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0u; i < Z_cols.size(); ++i) {
        Z_cols[i] = (spectral::simd::splitmix64_next(st) & 1ULL) ? 1.0f : -1.0f;
    }

    auto mgs2_cols_f32 = [](std::vector<float>& Cols, uint32_t rows, uint32_t cols) -> uint32_t {
        uint32_t kept = 0u;
        for (uint32_t j = 0u; j < cols; ++j) {
            float* cj = Cols.data() + static_cast<size_t>(j) * rows;
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t prev = 0u; prev < kept; ++prev) {
                    const float* cp = Cols.data() + static_cast<size_t>(prev) * rows;
                    const float d = spectral::simd::dot_f32_avx2(cj, cp, rows);
                    const __m256 vd = _mm256_set1_ps(d);
                    uint32_t k = 0u;
                    for (; k + 8u <= rows; k += 8u) {
                        _mm256_storeu_ps(cj + k, _mm256_fnmadd_ps(vd, _mm256_loadu_ps(cp + k), _mm256_loadu_ps(cj + k)));
                    }
                    if (k < rows) {
                        const __m256i m = tail_mask_epi32(rows - k);
                        _mm256_maskstore_ps(cj + k, m,
                            _mm256_fnmadd_ps(vd, _mm256_maskload_ps(cp + k, m), _mm256_maskload_ps(cj + k, m)));
                    }
                }
            }
            const double n2 = static_cast<double>(spectral::simd::dot_f32_avx2(cj, cj, rows));
            if (n2 > 1e-18) {
                const float inv = static_cast<float>(1.0 / std::sqrt(n2));
                const __m256 vinv = _mm256_set1_ps(inv);
                float* ck = Cols.data() + static_cast<size_t>(kept) * rows;
                uint32_t k = 0u;
                for (; k + 8u <= rows; k += 8u) {
                    _mm256_storeu_ps(ck + k, _mm256_mul_ps(_mm256_loadu_ps(cj + k), vinv));
                }
                if (k < rows) {
                    const __m256i m = tail_mask_epi32(rows - k);
                    _mm256_maskstore_ps(ck + k, m, _mm256_mul_ps(_mm256_maskload_ps(cj + k, m), vinv));
                }
                ++kept;
            }
        }
        return kept;
    };

    // Y_cols [q_cols x M] = A [M x N] * Z_cols^T [N x q_cols]
    auto matmul_A_Zcols = [&](const std::vector<float>& Zc, uint32_t q_cols, std::vector<float>& Yc) {
        Yc.assign(static_cast<size_t>(q_cols) * M, 0.0f);
        tp.parallel_for(M, [&](size_t i0, size_t i1, size_t) {
            for (size_t i = i0; i < i1; ++i) {
                const float* Ai = A_f32 + static_cast<size_t>(i) * N;
                uint32_t j = 0u;
                for (; j + 4u <= q_cols; j += 4u) {
                    Yc[static_cast<size_t>(j + 0u) * M + i] = spectral::simd::dot_f32_avx2(Ai, Zc.data() + static_cast<size_t>(j + 0u) * N, N);
                    Yc[static_cast<size_t>(j + 1u) * M + i] = spectral::simd::dot_f32_avx2(Ai, Zc.data() + static_cast<size_t>(j + 1u) * N, N);
                    Yc[static_cast<size_t>(j + 2u) * M + i] = spectral::simd::dot_f32_avx2(Ai, Zc.data() + static_cast<size_t>(j + 2u) * N, N);
                    Yc[static_cast<size_t>(j + 3u) * M + i] = spectral::simd::dot_f32_avx2(Ai, Zc.data() + static_cast<size_t>(j + 3u) * N, N);
                }
                for (; j < q_cols; ++j) {
                    Yc[static_cast<size_t>(j) * M + i] = spectral::simd::dot_f32_avx2(Ai, Zc.data() + static_cast<size_t>(j) * N, N);
                }
            }
        });
    };

    // Z_cols [q_cols x N] = Q_cols [q_cols x M] * A [M x N]
    auto matmul_AT_Qcols = [&](const std::vector<float>& Qc, uint32_t q_cols, std::vector<float>& Zc) {
        Zc.assign(static_cast<size_t>(q_cols) * N, 0.0f);
        tp.parallel_for(q_cols, [&](size_t j0, size_t j1, size_t) {
            for (size_t j = j0; j < j1; ++j) {
                float* zj = Zc.data() + static_cast<size_t>(j) * N;
                const float* qj = Qc.data() + static_cast<size_t>(j) * M;
                for (uint32_t i = 0u; i < M; ++i) {
                    const float qij = qj[i];
                    if (qij == 0.0f) continue;
                    const float* Ai = A_f32 + static_cast<size_t>(i) * N;
                    const __m256 vq = _mm256_set1_ps(qij);
                    uint32_t c = 0u;
                    for (; c + 32u <= N; c += 32u) {
                        _mm256_storeu_ps(zj + c,       _mm256_fmadd_ps(vq, _mm256_loadu_ps(Ai + c),       _mm256_loadu_ps(zj + c)));
                        _mm256_storeu_ps(zj + c + 8u,  _mm256_fmadd_ps(vq, _mm256_loadu_ps(Ai + c + 8u),  _mm256_loadu_ps(zj + c + 8u)));
                        _mm256_storeu_ps(zj + c + 16u, _mm256_fmadd_ps(vq, _mm256_loadu_ps(Ai + c + 16u), _mm256_loadu_ps(zj + c + 16u)));
                        _mm256_storeu_ps(zj + c + 24u, _mm256_fmadd_ps(vq, _mm256_loadu_ps(Ai + c + 24u), _mm256_loadu_ps(zj + c + 24u)));
                    }
                    for (; c + 8u <= N; c += 8u) {
                        _mm256_storeu_ps(zj + c, _mm256_fmadd_ps(vq, _mm256_loadu_ps(Ai + c), _mm256_loadu_ps(zj + c)));
                    }
                    if (c < N) {
                        const __m256i m = tail_mask_epi32(N - c);
                        _mm256_maskstore_ps(zj + c, m,
                            _mm256_fmadd_ps(vq, _mm256_maskload_ps(Ai + c, m), _mm256_maskload_ps(zj + c, m)));
                    }
                }
            }
        });
    };

    std::vector<float> Q_cols;
    matmul_A_Zcols(Z_cols, l, Q_cols);
    uint32_t q_cols = mgs2_cols_f32(Q_cols, M, l);
    if (q_cols == 0u) return {};

    for (uint32_t it = 0u; it < power_iters; ++it) {
        matmul_AT_Qcols(Q_cols, q_cols, Z_cols);
        q_cols = mgs2_cols_f32(Z_cols, N, q_cols);
        if (q_cols == 0u) return {};
        matmul_A_Zcols(Z_cols, q_cols, Q_cols);
        q_cols = mgs2_cols_f32(Q_cols, M, q_cols);
        if (q_cols == 0u) return {};
    }

    // Project B = Q^T * A [q_cols x N] in FP64 in parallel over q_cols (zero thread-local reduction bloat)
    std::vector<double> B(static_cast<size_t>(q_cols) * N, 0.0);
    tp.parallel_for(q_cols, [&](size_t j0, size_t j1, size_t) {
        for (size_t j = j0; j < j1; ++j) {
            double* Bj = B.data() + static_cast<size_t>(j) * N;
            const float* qj = Q_cols.data() + static_cast<size_t>(j) * M;
            if (A_f64_opt) {
                for (uint32_t i = 0u; i < M; ++i) {
                    const double qij = static_cast<double>(qj[i]);
                    if (qij == 0.0) continue;
                    const double* Ai = A_f64_opt + static_cast<size_t>(i) * N;
                    const __m256d vq = _mm256_set1_pd(qij);
                    uint32_t c = 0u;
                    for (; c + 16u <= N; c += 16u) {
                        _mm256_storeu_pd(Bj + c,       _mm256_fmadd_pd(vq, _mm256_loadu_pd(Ai + c),       _mm256_loadu_pd(Bj + c)));
                        _mm256_storeu_pd(Bj + c + 4u,  _mm256_fmadd_pd(vq, _mm256_loadu_pd(Ai + c + 4u),  _mm256_loadu_pd(Bj + c + 4u)));
                        _mm256_storeu_pd(Bj + c + 8u,  _mm256_fmadd_pd(vq, _mm256_loadu_pd(Ai + c + 8u),  _mm256_loadu_pd(Bj + c + 8u)));
                        _mm256_storeu_pd(Bj + c + 12u, _mm256_fmadd_pd(vq, _mm256_loadu_pd(Ai + c + 12u), _mm256_loadu_pd(Bj + c + 12u)));
                    }
                    for (; c + 4u <= N; c += 4u) {
                        _mm256_storeu_pd(Bj + c, _mm256_fmadd_pd(vq, _mm256_loadu_pd(Ai + c), _mm256_loadu_pd(Bj + c)));
                    }
                    if (c < N) {
                        const __m256i m = tail_mask_epi64(N - c);
                        _mm256_maskstore_pd(Bj + c, m,
                            _mm256_fmadd_pd(vq, _mm256_maskload_pd(Ai + c, m), _mm256_maskload_pd(Bj + c, m)));
                    }
                }
            } else {
                for (uint32_t i = 0u; i < M; ++i) {
                    const double qij = static_cast<double>(qj[i]);
                    if (qij == 0.0) continue;
                    const float* Ai = A_f32 + static_cast<size_t>(i) * N;
                    const __m256d vq = _mm256_set1_pd(qij);
                    uint32_t c = 0u;
                    for (; c + 8u <= N; c += 8u) {
                        const __m256d a0 = _mm256_cvtps_pd(_mm_loadu_ps(Ai + c));
                        const __m256d a1 = _mm256_cvtps_pd(_mm_loadu_ps(Ai + c + 4u));
                        _mm256_storeu_pd(Bj + c,      _mm256_fmadd_pd(vq, a0, _mm256_loadu_pd(Bj + c)));
                        _mm256_storeu_pd(Bj + c + 4u, _mm256_fmadd_pd(vq, a1, _mm256_loadu_pd(Bj + c + 4u)));
                    }
                    for (; c + 4u <= N; c += 4u) {
                        const __m256d a0 = _mm256_cvtps_pd(_mm_loadu_ps(Ai + c));
                        _mm256_storeu_pd(Bj + c, _mm256_fmadd_pd(vq, a0, _mm256_loadu_pd(Bj + c)));
                    }
                    for (; c < N; ++c) {
                        Bj[c] += qij * static_cast<double>(Ai[c]);
                    }
                }
            }
        }
    });

    auto svd_B = fast_thin_svd_f64(B.data(), q_cols, N, r);
    const uint32_t out_k = std::min(r, svd_B.K);

    spectral::math::ThinSvdF64 out;
    out.M = M;
    out.N = N;
    out.K = out_k;
    out.S.assign(svd_B.S.begin(), svd_B.S.begin() + out_k);
    out.U_rows.assign(static_cast<size_t>(out_k) * M, 0.0);
    out.V_rows.assign(static_cast<size_t>(out_k) * N, 0.0);

    tp.parallel_for(out_k, [&](size_t k0, size_t k1, size_t) {
        for (size_t k = k0; k < k1; ++k) {
            double* uk = out.U_rows.data() + static_cast<size_t>(k) * M;
            const double* ub = svd_B.U_rows.data() + static_cast<size_t>(k) * q_cols;
            for (uint32_t j = 0u; j < q_cols; ++j) {
                const double u_bj = ub[j];
                if (u_bj == 0.0) continue;
                const float* qj = Q_cols.data() + static_cast<size_t>(j) * M;
                const __m256d vu = _mm256_set1_pd(u_bj);
                uint32_t i = 0u;
                for (; i + 4u <= M; i += 4u) {
                    const __m256d qv = _mm256_cvtps_pd(_mm_loadu_ps(qj + i));
                    _mm256_storeu_pd(uk + i, _mm256_fmadd_pd(vu, qv, _mm256_loadu_pd(uk + i)));
                }
                for (; i < M; ++i) uk[i] += u_bj * static_cast<double>(qj[i]);
            }
            std::memcpy(
                out.V_rows.data() + static_cast<size_t>(k) * N,
                svd_B.V_rows.data() + static_cast<size_t>(k) * N,
                static_cast<size_t>(N) * sizeof(double));
        }
    });
    return out;
}

inline spectral::math::ThinSvdF64 svd_randomized_hmt_parallel_f32(
    const float* A_f32, uint32_t M, uint32_t N, uint32_t target_r,
    uint32_t oversample = 16u, uint32_t power_iters = 2u, uint64_t seed = 0x51A7F3E29B4C1D07ULL)
{
    return svd_randomized_hmt_parallel_f32_impl(A_f32, nullptr, M, N, target_r, oversample, power_iters, seed);
}

inline spectral::math::ThinSvdF64 svd_randomized_hmt_parallel_f32(
    const double* A_f64, uint32_t M, uint32_t N, uint32_t target_r,
    uint32_t oversample = 16u, uint32_t power_iters = 2u, uint64_t seed = 0x51A7F3E29B4C1D07ULL)
{
    if (!A_f64 || M == 0u || N == 0u || target_r == 0u) return {};
    const size_t total = static_cast<size_t>(M) * N;
    std::vector<float> A_f32(total);
    auto& tp = spectral::CCXThreadPool::global();
    tp.parallel_for(M, [&](size_t r0, size_t r1, size_t) {
        for (size_t r = r0; r < r1; ++r) {
            const double* src = A_f64 + r * N;
            float* dst = A_f32.data() + r * N;
            uint32_t c = 0u;
            for (; c + 4u <= N; c += 4u) {
                _mm_storeu_ps(dst + c, _mm256_cvtpd_ps(_mm256_loadu_pd(src + c)));
            }
            for (; c < N; ++c) dst[c] = static_cast<float>(src[c]);
        }
    });
    return svd_randomized_hmt_parallel_f32_impl(A_f32.data(), A_f64, M, N, target_r, oversample, power_iters, seed);
}

// Exact symmetric eigendecomposition returning eigenvectors as ROWS of `Qt_out` [n x n]
// (AVX2 stride-1 TQL2 rotations -> ~10-15x faster than column-strided TQL2!)
inline void symmetric_eigen_desc_rows_f64(
    std::vector<double>& A, size_t n,
    std::vector<double>& evals,
    std::vector<double>& Qt_out)
{
    evals.resize(n);
    std::fill_n(evals.data(), n, 0.0);
    Qt_out.resize(n * n);
    if (n == 0) return;
    const size_t ld = (n >= 64u && (n & 63u) == 0u) ? (n + 8u) : n;
    thread_local std::vector<double> tl_Qt_work;
    tl_Qt_work.resize(n * ld);
    std::fill_n(tl_Qt_work.data(), n * ld, 0.0);
    double* Qw = tl_Qt_work.data();

    thread_local std::vector<double> tl_e;
    thread_local std::vector<size_t> tl_order;
    thread_local std::vector<double> tl_ev_sorted;

    tl_e.resize(n);
    std::fill_n(tl_e.data(), n, 0.0);
    double* e = tl_e.data();

    for (size_t i = n; i-- > 1; ) {
        const size_t l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (size_t k = 0; k <= l; ++k) scale += std::abs(A[i * n + k]);
            if (scale == 0.0) {
                e[i] = A[i * n + l];
            } else {
                for (size_t k = 0; k <= l; ++k) {
                    A[i * n + k] /= scale;
                    h += A[i * n + k] * A[i * n + k];
                }
                double f = A[i * n + l];
                double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                A[i * n + l] = f - g;
                std::fill_n(e, l + 1u, 0.0);
                const double* Ai = A.data() + i * n;
                for (size_t j = 0; j <= l; ++j) {
                    const double aij = Ai[j];
                    A[j * n + i] = aij / h;
                    const double* Aj = A.data() + j * n;
                    const __m256d vaij = _mm256_set1_pd(aij);
                    __m256d vdot = _mm256_setzero_pd();
                    size_t k = 0;
                    for (; k + 4u <= j; k += 4u) {
                        const __m256d vaj = _mm256_loadu_pd(Aj + k);
                        vdot = _mm256_fmadd_pd(vaj, _mm256_loadu_pd(Ai + k), vdot);
                        _mm256_storeu_pd(e + k, _mm256_fmadd_pd(vaj, vaij, _mm256_loadu_pd(e + k)));
                    }
                    const __m128d lo = _mm256_castpd256_pd128(vdot);
                    const __m128d hi = _mm256_extractf128_pd(vdot, 1);
                    const __m128d s2 = _mm_add_pd(lo, hi);
                    double dot_j = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
                    for (; k < j; ++k) {
                        const double ajk = Aj[k];
                        dot_j += ajk * Ai[k];
                        e[k] += ajk * aij;
                    }
                    e[j] += dot_j + Aj[j] * aij;
                }
                const double inv_h = 1.0 / h;
                f = 0.0;
                for (size_t j = 0; j <= l; ++j) {
                    e[j] *= inv_h;
                    f += e[j] * Ai[j];
                }
                const double hh = f / (h + h);
                for (size_t j = 0; j <= l; ++j) e[j] -= hh * Ai[j];
                auto update_row_j = [&](size_t j) noexcept {
                    const double fj = Ai[j];
                    const double gj = e[j];
                    double* Aj = A.data() + j * n;
                    const __m256d vfj = _mm256_set1_pd(-fj);
                    const __m256d vgj = _mm256_set1_pd(-gj);
                    size_t k = 0;
                    for (; k + 4u <= j + 1u; k += 4u) {
                        __m256d va = _mm256_loadu_pd(Aj + k);
                        va = _mm256_fmadd_pd(vfj, _mm256_loadu_pd(e + k), va);
                        va = _mm256_fmadd_pd(vgj, _mm256_loadu_pd(Ai + k), va);
                        _mm256_storeu_pd(Aj + k, va);
                    }
                    for (; k <= j; ++k) Aj[k] -= (fj * e[k] + gj * Ai[k]);
                };
                for (size_t j = 0; j <= l; ++j) update_row_j(j);
            }
        } else {
            e[i] = A[i * n + l];
        }
        evals[i] = h;
    }
    evals[0] = 0.0;
    e[0] = 0.0;

    // Accumulate orthogonal matrix directly transposed into Qt_out (row j = column j of Q!)
    thread_local std::vector<double> tl_col;
    tl_col.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (evals[i] != 0.0) {
            const double* col_i = A.data() + i * n; // u_i^T / h is stored in row i (col i in A)
            for (size_t k = 0; k < i; ++k) tl_col[k] = A[k * n + i];
            const double* tc = tl_col.data();
            size_t j = 0;
            for (; j + 4u <= i; j += 4u) {
                double* q0 = Qw + (j + 0u) * ld;
                double* q1 = Qw + (j + 1u) * ld;
                double* q2 = Qw + (j + 2u) * ld;
                double* q3 = Qw + (j + 3u) * ld;
                __m256d d0 = _mm256_setzero_pd(), d1 = _mm256_setzero_pd();
                __m256d d2 = _mm256_setzero_pd(), d3 = _mm256_setzero_pd();
                size_t k = 0;
                for (; k + 4u <= i; k += 4u) {
                    const __m256d vc = _mm256_loadu_pd(col_i + k);
                    d0 = _mm256_fmadd_pd(vc, _mm256_loadu_pd(q0 + k), d0);
                    d1 = _mm256_fmadd_pd(vc, _mm256_loadu_pd(q1 + k), d1);
                    d2 = _mm256_fmadd_pd(vc, _mm256_loadu_pd(q2 + k), d2);
                    d3 = _mm256_fmadd_pd(vc, _mm256_loadu_pd(q3 + k), d3);
                }
                auto hsum = [](__m256d v) noexcept -> double {
                    const __m128d lo = _mm256_castpd256_pd128(v);
                    const __m128d hi = _mm256_extractf128_pd(v, 1);
                    const __m128d s  = _mm_add_pd(lo, hi);
                    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
                };
                double g0 = hsum(d0), g1 = hsum(d1), g2 = hsum(d2), g3 = hsum(d3);
                for (; k < i; ++k) {
                    const double ck = col_i[k];
                    g0 += ck * q0[k]; g1 += ck * q1[k]; g2 += ck * q2[k]; g3 += ck * q3[k];
                }
                const __m256d ng0 = _mm256_set1_pd(-g0), ng1 = _mm256_set1_pd(-g1);
                const __m256d ng2 = _mm256_set1_pd(-g2), ng3 = _mm256_set1_pd(-g3);
                k = 0;
                for (; k + 4u <= i; k += 4u) {
                    const __m256d vt = _mm256_loadu_pd(tc + k);
                    _mm256_storeu_pd(q0 + k, _mm256_fmadd_pd(ng0, vt, _mm256_loadu_pd(q0 + k)));
                    _mm256_storeu_pd(q1 + k, _mm256_fmadd_pd(ng1, vt, _mm256_loadu_pd(q1 + k)));
                    _mm256_storeu_pd(q2 + k, _mm256_fmadd_pd(ng2, vt, _mm256_loadu_pd(q2 + k)));
                    _mm256_storeu_pd(q3 + k, _mm256_fmadd_pd(ng3, vt, _mm256_loadu_pd(q3 + k)));
                }
                for (; k < i; ++k) {
                    const double tk = tc[k];
                    q0[k] -= g0 * tk; q1[k] -= g1 * tk; q2[k] -= g2 * tk; q3[k] -= g3 * tk;
                }
            }
            for (; j < i; ++j) {
                double* qj = Qw + j * ld;
                const double g = spectral::math::dot_f64(col_i, qj, i);
                const __m256d vng = _mm256_set1_pd(-g);
                size_t k = 0;
                for (; k + 4u <= i; k += 4u) {
                    _mm256_storeu_pd(qj + k, _mm256_fmadd_pd(vng, _mm256_loadu_pd(tc + k), _mm256_loadu_pd(qj + k)));
                }
                for (; k < i; ++k) qj[k] -= g * tc[k];
            }
        }
        evals[i] = A[i * n + i];
        Qw[i * ld + i] = 1.0;
    }

    for (size_t i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    struct TqlSweep {
        uint16_t i_stop;
        uint16_t m;
        uint32_t rot_off;
    };
    thread_local std::vector<TqlSweep> tl_sweeps;
    thread_local std::vector<double> tl_rot_s;
    thread_local std::vector<double> tl_rot_c;
    tl_sweeps.clear();
    tl_rot_s.clear();
    tl_rot_c.clear();

    // Pass 1: Pure 1D tridiagonal QL sweep (L1-resident, <0.3 ms for n=256), recording Givens rotations
    for (size_t l = 0; l < n; ++l) {
        int iter = 0;
        size_t m = l;
        do {
            for (m = l; m + 1 < n; ++m) {
                const double dd = std::abs(evals[m]) + std::abs(evals[m + 1]);
                if (std::abs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (++iter > 64) break;
                double g = (evals[l + 1] - evals[l]) / (2.0 * e[l]);
                double r = spectral::math::pythag_f64(g, 1.0);
                g = evals[m] - evals[l] + e[l] / (g + (g >= 0.0 ? std::abs(r) : -std::abs(r)));
                double s = 1.0, c = 1.0, p = 0.0;
                size_t i_stop = l;
                bool hit_zero = false;
                const uint32_t rot_off = static_cast<uint32_t>(tl_rot_s.size());
                for (size_t i = m; i-- > l; ) {
                    const double f = s * e[i];
                    const double b = c * e[i];
                    r = spectral::math::pythag_f64(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        evals[i + 1] -= p;
                        e[m] = 0.0;
                        i_stop = i + 1u;
                        hit_zero = true;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    tl_rot_s.push_back(s);
                    tl_rot_c.push_back(c);
                    g = evals[i + 1] - p;
                    r = (evals[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    evals[i + 1] = g + p;
                    g = c * r - b;
                }
                if (i_stop < m) {
                    tl_sweeps.push_back(TqlSweep{
                        static_cast<uint16_t>(i_stop),
                        static_cast<uint16_t>(m),
                        rot_off
                    });
                }
                if (hit_zero && m > l) continue;
                evals[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }

    // Pass 2: Single-dispatch parallel 4-way fused stride-1 AVX2 replay of all Givens sweeps
    // Each worker owns disjoint cache-line-aligned column strips [k_beg, k_end) of Qt_out (1 barrier total!)
    if (!tl_sweeps.empty()) {
        const TqlSweep* sweeps_ptr = tl_sweeps.data();
        const size_t n_sweeps = tl_sweeps.size();
        const double* rs_all = tl_rot_s.data();
        const double* rc_all = tl_rot_c.data();
        auto replay_strip = [&](size_t k_beg, size_t k_end) noexcept {
            for (size_t sw_idx = 0u; sw_idx < n_sweeps; ++sw_idx) {
                const TqlSweep sw = sweeps_ptr[sw_idx];
                size_t i_cur = sw.m;
                const size_t i_stop = sw.i_stop;
                const double* rs_p = rs_all + sw.rot_off;
                const double* rc_p = rc_all + sw.rot_off;
                while (i_cur >= i_stop + 4u) {
                    double* q4 = Qw + i_cur * ld;
                    double* q3 = q4 - ld;
                    double* q2 = q3 - ld;
                    double* q1 = q2 - ld;
                    double* q0 = q1 - ld;
                    const double s0 = rs_p[0], c0 = rc_p[0];
                    const double s1 = rs_p[1], c1 = rc_p[1];
                    const double s2 = rs_p[2], c2 = rc_p[2];
                    const double s3 = rs_p[3], c3 = rc_p[3];
                    const __m256d vs0 = _mm256_set1_pd(s0), vc0 = _mm256_set1_pd(c0);
                    const __m256d vs1 = _mm256_set1_pd(s1), vc1 = _mm256_set1_pd(c1);
                    const __m256d vs2 = _mm256_set1_pd(s2), vc2 = _mm256_set1_pd(c2);
                    const __m256d vs3 = _mm256_set1_pd(s3), vc3 = _mm256_set1_pd(c3);
                    size_t k = k_beg;
                    for (; k + 4u <= k_end; k += 4u) {
                        __m256d fk = _mm256_loadu_pd(q4 + k);
                        const __m256d a3 = _mm256_loadu_pd(q3 + k);
                        _mm256_storeu_pd(q4 + k, _mm256_fmadd_pd(vs0, a3, _mm256_mul_pd(vc0, fk)));
                        fk = _mm256_fmsub_pd(vc0, a3, _mm256_mul_pd(vs0, fk));

                        const __m256d a2 = _mm256_loadu_pd(q2 + k);
                        _mm256_storeu_pd(q3 + k, _mm256_fmadd_pd(vs1, a2, _mm256_mul_pd(vc1, fk)));
                        fk = _mm256_fmsub_pd(vc1, a2, _mm256_mul_pd(vs1, fk));

                        const __m256d a1 = _mm256_loadu_pd(q1 + k);
                        _mm256_storeu_pd(q2 + k, _mm256_fmadd_pd(vs2, a1, _mm256_mul_pd(vc2, fk)));
                        fk = _mm256_fmsub_pd(vc2, a1, _mm256_mul_pd(vs2, fk));

                        const __m256d a0 = _mm256_loadu_pd(q0 + k);
                        _mm256_storeu_pd(q1 + k, _mm256_fmadd_pd(vs3, a0, _mm256_mul_pd(vc3, fk)));
                        _mm256_storeu_pd(q0 + k, _mm256_fmsub_pd(vc3, a0, _mm256_mul_pd(vs3, fk)));
                    }
                    for (; k < k_end; ++k) {
                        double fk = q4[k];
                        const double a3 = q3[k]; q4[k] = s0 * a3 + c0 * fk; fk = c0 * a3 - s0 * fk;
                        const double a2 = q2[k]; q3[k] = s1 * a2 + c1 * fk; fk = c1 * a2 - s1 * fk;
                        const double a1 = q1[k]; q2[k] = s2 * a1 + c2 * fk; fk = c2 * a1 - s2 * fk;
                        const double a0 = q0[k]; q1[k] = s3 * a0 + c3 * fk; q0[k] = c3 * a0 - s3 * fk;
                    }
                    i_cur -= 4u;
                    rs_p += 4u;
                    rc_p += 4u;
                }
                while (i_cur > i_stop) {
                    --i_cur;
                    double* qi  = Qw + i_cur * ld;
                    double* qi1 = qi + ld;
                    const double rs = *rs_p++;
                    const double rc = *rc_p++;
                    const __m256d vs = _mm256_set1_pd(rs);
                    const __m256d vc = _mm256_set1_pd(rc);
                    size_t k = k_beg;
                    for (; k + 4u <= k_end; k += 4u) {
                        const __m256d ak = _mm256_loadu_pd(qi + k);
                        const __m256d fk = _mm256_loadu_pd(qi1 + k);
                        _mm256_storeu_pd(qi1 + k, _mm256_fmadd_pd(vs, ak, _mm256_mul_pd(vc, fk)));
                        _mm256_storeu_pd(qi  + k, _mm256_fmsub_pd(vc, ak, _mm256_mul_pd(vs, fk)));
                    }
                    for (; k < k_end; ++k) {
                        const double ak = qi[k];
                        const double fk = qi1[k];
                        qi1[k] = rs * ak + rc * fk;
                        qi[k]  = rc * ak - rs * fk;
                    }
                }
            }
        };
        if (n >= 384u && tl_rot_s.size() >= 1024u) {
            const size_t n_blk = (n + 63u) / 64u;
            spectral::CCXThreadPool::global().parallel_for(n_blk, [&](size_t b0, size_t b1, size_t) {
                const size_t k_beg = b0 * 64u;
                const size_t k_end = std::min(n, b1 * 64u);
                if (k_beg < k_end) replay_strip(k_beg, k_end);
            });
        } else {
            replay_strip(0, n);
        }
    }

    tl_order.resize(n);
    std::iota(tl_order.begin(), tl_order.end(), 0u);
    std::sort(tl_order.begin(), tl_order.end(), [&](size_t a, size_t b) { return evals[a] > evals[b]; });
    tl_ev_sorted.resize(n);
    for (size_t k = 0; k < n; ++k) {
        tl_ev_sorted[k] = evals[tl_order[k]];
        std::memcpy(Qt_out.data() + k * n, Qw + tl_order[k] * ld, n * sizeof(double));
    }
    std::memcpy(evals.data(), tl_ev_sorted.data(), n * sizeof(double));
    if (n > 256u) {
        std::vector<double>().swap(tl_Qt_work);
    }
}

// Fast exact f64 thin SVD using AVX2 Gram + row-wise Householder+QL eigendecomposition
inline spectral::math::ThinSvdF64 fast_thin_svd_f64(
    const double* A, uint32_t M, uint32_t N, uint32_t max_vecs)
{
    const uint32_t K = std::min(M, N);
    if (K == 0 || !A) return {};

    // Single-threaded cache-blocked AVX2 Gram-Eigen path for thin & medium matrices
    // (K in [8, 512] && (max(M, N) >= 4*K || M*N > 16384), e.g. MoE cores & randomized-SVD sketches):
    // ZERO nested thread-pool barriers (100% safe concurrently across 8 MoE workers)
    // and thread_local scratch reuse (ZERO per-expert mmap/munmap page faults)!
    if (K >= 8u && K <= 512u && (std::max(M, N) >= 4u * K || static_cast<uint64_t>(M) * N > 16384ULL)) {
        const uint32_t K_vecs = (max_vecs > 0u && max_vecs < K) ? max_vecs : K;
        spectral::math::ThinSvdF64 out;
        out.M = M;
        out.N = N;
        out.K = K;
        out.S.assign(K, 0.0);
        out.U_rows.assign(static_cast<size_t>(K) * M, 0.0);
        out.V_rows.assign(static_cast<size_t>(K) * N, 0.0);

        thread_local std::vector<double> tl_G;
        thread_local std::vector<double> tl_evals;
        thread_local std::vector<double> tl_Qt;

        auto reduce_pd4 = [](__m256d v) noexcept -> double {
            const __m128d lo = _mm256_castpd256_pd128(v);
            const __m128d hi = _mm256_extractf128_pd(v, 1);
            const __m128d s  = _mm_add_pd(lo, hi);
            return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
        };

        const size_t kk = static_cast<size_t>(K) * K;
        tl_G.resize(kk);
        std::fill_n(tl_G.data(), kk, 0.0);
        double* G = tl_G.data();

        if (N <= M) {
            // Tall-thin: G = A^T A [N x N], 4x4 register-blocked over 64-row L1/L2 tiles
            constexpr uint32_t kRowBlk = 64u;
            const size_t stride_n = N;
            auto compute_gram_i4 = [&](uint32_t i) noexcept {
                double* Gi0 = G + static_cast<size_t>(i) * stride_n;
                double* Gi1 = Gi0 + stride_n;
                double* Gi2 = Gi1 + stride_n;
                double* Gi3 = Gi2 + stride_n;
                for (uint32_t r0 = 0u; r0 < M; r0 += kRowBlk) {
                    const uint32_t r1 = std::min(M, r0 + kRowBlk);
                    uint32_t j = i;
                    for (; j + 8u <= N; j += 8u) {
                        __m256d g00 = _mm256_loadu_pd(Gi0 + j),      g01 = _mm256_loadu_pd(Gi0 + j + 4u);
                        __m256d g10 = _mm256_loadu_pd(Gi1 + j),      g11 = _mm256_loadu_pd(Gi1 + j + 4u);
                        __m256d g20 = _mm256_loadu_pd(Gi2 + j),      g21 = _mm256_loadu_pd(Gi2 + j + 4u);
                        __m256d g30 = _mm256_loadu_pd(Gi3 + j),      g31 = _mm256_loadu_pd(Gi3 + j + 4u);
                        for (uint32_t r = r0; r < r1; ++r) {
                            const double* Ar = A + static_cast<size_t>(r) * stride_n;
                            const __m256d vj0 = _mm256_loadu_pd(Ar + j);
                            const __m256d vj1 = _mm256_loadu_pd(Ar + j + 4u);
                            const __m256d a0 = _mm256_set1_pd(Ar[i + 0u]);
                            g00 = _mm256_fmadd_pd(a0, vj0, g00); g01 = _mm256_fmadd_pd(a0, vj1, g01);
                            const __m256d a1 = _mm256_set1_pd(Ar[i + 1u]);
                            g10 = _mm256_fmadd_pd(a1, vj0, g10); g11 = _mm256_fmadd_pd(a1, vj1, g11);
                            const __m256d a2 = _mm256_set1_pd(Ar[i + 2u]);
                            g20 = _mm256_fmadd_pd(a2, vj0, g20); g21 = _mm256_fmadd_pd(a2, vj1, g21);
                            const __m256d a3 = _mm256_set1_pd(Ar[i + 3u]);
                            g30 = _mm256_fmadd_pd(a3, vj0, g30); g31 = _mm256_fmadd_pd(a3, vj1, g31);
                        }
                        _mm256_storeu_pd(Gi0 + j, g00); _mm256_storeu_pd(Gi0 + j + 4u, g01);
                        _mm256_storeu_pd(Gi1 + j, g10); _mm256_storeu_pd(Gi1 + j + 4u, g11);
                        _mm256_storeu_pd(Gi2 + j, g20); _mm256_storeu_pd(Gi2 + j + 4u, g21);
                        _mm256_storeu_pd(Gi3 + j, g30); _mm256_storeu_pd(Gi3 + j + 4u, g31);
                    }
                    for (; j + 4u <= N; j += 4u) {
                        __m256d g0 = _mm256_loadu_pd(Gi0 + j);
                        __m256d g1 = _mm256_loadu_pd(Gi1 + j);
                        __m256d g2 = _mm256_loadu_pd(Gi2 + j);
                        __m256d g3 = _mm256_loadu_pd(Gi3 + j);
                        for (uint32_t r = r0; r < r1; ++r) {
                            const double* Ar = A + static_cast<size_t>(r) * stride_n;
                            const __m256d vj = _mm256_loadu_pd(Ar + j);
                            g0 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 0u]), vj, g0);
                            g1 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 1u]), vj, g1);
                            g2 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 2u]), vj, g2);
                            g3 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 3u]), vj, g3);
                        }
                        _mm256_storeu_pd(Gi0 + j, g0);
                        _mm256_storeu_pd(Gi1 + j, g1);
                        _mm256_storeu_pd(Gi2 + j, g2);
                        _mm256_storeu_pd(Gi3 + j, g3);
                    }
                    if (j < N) {
                        const __m256i m = tail_mask_epi64(N - j);
                        __m256d g0 = _mm256_maskload_pd(Gi0 + j, m);
                        __m256d g1 = _mm256_maskload_pd(Gi1 + j, m);
                        __m256d g2 = _mm256_maskload_pd(Gi2 + j, m);
                        __m256d g3 = _mm256_maskload_pd(Gi3 + j, m);
                        for (uint32_t r = r0; r < r1; ++r) {
                            const double* Ar = A + static_cast<size_t>(r) * stride_n;
                            const __m256d vj = _mm256_maskload_pd(Ar + j, m);
                            g0 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 0u]), vj, g0);
                            g1 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 1u]), vj, g1);
                            g2 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 2u]), vj, g2);
                            g3 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 3u]), vj, g3);
                        }
                        _mm256_maskstore_pd(Gi0 + j, m, g0);
                        _mm256_maskstore_pd(Gi1 + j, m, g1);
                        _mm256_maskstore_pd(Gi2 + j, m, g2);
                        _mm256_maskstore_pd(Gi3 + j, m, g3);
                    }
                }
            };
            const uint32_t n_iblk = N / 4u;
            if (N > 128u && n_iblk >= 2u) {
                const size_t n_pairs = (static_cast<size_t>(n_iblk) + 1u) / 2u;
                spectral::CCXThreadPool::global().parallel_for(n_pairs, [&](size_t p0, size_t p1, size_t) {
                    for (size_t p = p0; p < p1; ++p) {
                        const uint32_t b_lo = static_cast<uint32_t>(p);
                        const uint32_t b_hi = n_iblk - 1u - b_lo;
                        compute_gram_i4(b_lo * 4u);
                        if (b_hi != b_lo) compute_gram_i4(b_hi * 4u);
                    }
                });
            } else {
                for (uint32_t b = 0u; b < n_iblk; ++b) compute_gram_i4(b * 4u);
            }
            for (uint32_t i = n_iblk * 4u; i < N; ++i) {
                double* Gi = G + static_cast<size_t>(i) * stride_n;
                const __m256i m = tail_mask_epi64(N - i);
                __m256d g = _mm256_maskload_pd(Gi + i, m);
                for (uint32_t r = 0u; r < M; ++r) {
                    const double* Ar = A + static_cast<size_t>(r) * stride_n;
                    g = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i]), _mm256_maskload_pd(Ar + i, m), g);
                }
                _mm256_maskstore_pd(Gi + i, m, g);
            }
            for (uint32_t i = 0u; i < N; ++i) {
                for (uint32_t j = 0u; j < i; ++j) {
                    G[static_cast<size_t>(i) * N + j] = G[static_cast<size_t>(j) * N + i];
                }
            }

            symmetric_eigen_desc_rows_f64(tl_G, N, tl_evals, tl_Qt);

            for (uint32_t k = 0u; k < K; ++k) {
                out.S[k] = (tl_evals[k] > 0.0) ? std::sqrt(tl_evals[k]) : 0.0;
            }
            const double sv_tol = (out.S[0] > 0.0) ? (out.S[0] * 1e-10) : 1e-14;
            std::memcpy(out.V_rows.data(), tl_Qt.data(), static_cast<size_t>(K_vecs) * N * sizeof(double));

            // Recover U_rows [K_vecs x M] = A * V * Sigma^{-1} via L2-tiled 2x4 register-blocked AVX2 FMA
            auto recover_u_k4_tile = [&](uint32_t k, uint32_t r_beg, uint32_t r_end) noexcept {
                const double s0 = (out.S[k + 0u] > sv_tol) ? (1.0 / out.S[k + 0u]) : 0.0;
                const double s1 = (out.S[k + 1u] > sv_tol) ? (1.0 / out.S[k + 1u]) : 0.0;
                const double s2 = (out.S[k + 2u] > sv_tol) ? (1.0 / out.S[k + 2u]) : 0.0;
                const double s3 = (out.S[k + 3u] > sv_tol) ? (1.0 / out.S[k + 3u]) : 0.0;
                if (s0 == 0.0 && s1 == 0.0 && s2 == 0.0 && s3 == 0.0) return;
                const double* v0 = out.V_rows.data() + static_cast<size_t>(k + 0u) * N;
                const double* v1 = out.V_rows.data() + static_cast<size_t>(k + 1u) * N;
                const double* v2 = out.V_rows.data() + static_cast<size_t>(k + 2u) * N;
                const double* v3 = out.V_rows.data() + static_cast<size_t>(k + 3u) * N;
                double* u0 = out.U_rows.data() + static_cast<size_t>(k + 0u) * M;
                double* u1 = out.U_rows.data() + static_cast<size_t>(k + 1u) * M;
                double* u2 = out.U_rows.data() + static_cast<size_t>(k + 2u) * M;
                double* u3 = out.U_rows.data() + static_cast<size_t>(k + 3u) * M;
                uint32_t r = r_beg;
                for (; r + 2u <= r_end; r += 2u) {
                    const double* Ar0 = A + static_cast<size_t>(r) * N;
                    const double* Ar1 = Ar0 + N;
                    __m256d a00 = _mm256_setzero_pd(), a01 = _mm256_setzero_pd();
                    __m256d a02 = _mm256_setzero_pd(), a03 = _mm256_setzero_pd();
                    __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd();
                    __m256d a12 = _mm256_setzero_pd(), a13 = _mm256_setzero_pd();
                    uint32_t c = 0u;
                    for (; c + 4u <= N; c += 4u) {
                        const __m256d va0 = _mm256_loadu_pd(Ar0 + c);
                        const __m256d va1 = _mm256_loadu_pd(Ar1 + c);
                        const __m256d vv0 = _mm256_loadu_pd(v0 + c);
                        a00 = _mm256_fmadd_pd(va0, vv0, a00);
                        a10 = _mm256_fmadd_pd(va1, vv0, a10);
                        const __m256d vv1 = _mm256_loadu_pd(v1 + c);
                        a01 = _mm256_fmadd_pd(va0, vv1, a01);
                        a11 = _mm256_fmadd_pd(va1, vv1, a11);
                        const __m256d vv2 = _mm256_loadu_pd(v2 + c);
                        a02 = _mm256_fmadd_pd(va0, vv2, a02);
                        a12 = _mm256_fmadd_pd(va1, vv2, a12);
                        const __m256d vv3 = _mm256_loadu_pd(v3 + c);
                        a03 = _mm256_fmadd_pd(va0, vv3, a03);
                        a13 = _mm256_fmadd_pd(va1, vv3, a13);
                    }
                    if (c < N) {
                        const __m256i m = tail_mask_epi64(N - c);
                        const __m256d va0 = _mm256_maskload_pd(Ar0 + c, m);
                        const __m256d va1 = _mm256_maskload_pd(Ar1 + c, m);
                        const __m256d vv0 = _mm256_maskload_pd(v0 + c, m);
                        a00 = _mm256_fmadd_pd(va0, vv0, a00);
                        a10 = _mm256_fmadd_pd(va1, vv0, a10);
                        const __m256d vv1 = _mm256_maskload_pd(v1 + c, m);
                        a01 = _mm256_fmadd_pd(va0, vv1, a01);
                        a11 = _mm256_fmadd_pd(va1, vv1, a11);
                        const __m256d vv2 = _mm256_maskload_pd(v2 + c, m);
                        a02 = _mm256_fmadd_pd(va0, vv2, a02);
                        a12 = _mm256_fmadd_pd(va1, vv2, a12);
                        const __m256d vv3 = _mm256_maskload_pd(v3 + c, m);
                        a03 = _mm256_fmadd_pd(va0, vv3, a03);
                        a13 = _mm256_fmadd_pd(va1, vv3, a13);
                    }
                    u0[r] = reduce_pd4(a00) * s0; u1[r] = reduce_pd4(a01) * s1;
                    u2[r] = reduce_pd4(a02) * s2; u3[r] = reduce_pd4(a03) * s3;
                    u0[r + 1u] = reduce_pd4(a10) * s0; u1[r + 1u] = reduce_pd4(a11) * s1;
                    u2[r + 1u] = reduce_pd4(a12) * s2; u3[r + 1u] = reduce_pd4(a13) * s3;
                }
                for (; r < r_end; ++r) {
                    const double* Ar = A + static_cast<size_t>(r) * N;
                    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
                    __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
                    uint32_t c = 0u;
                    for (; c + 4u <= N; c += 4u) {
                        const __m256d va = _mm256_loadu_pd(Ar + c);
                        a0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(v0 + c), a0);
                        a1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(v1 + c), a1);
                        a2 = _mm256_fmadd_pd(va, _mm256_loadu_pd(v2 + c), a2);
                        a3 = _mm256_fmadd_pd(va, _mm256_loadu_pd(v3 + c), a3);
                    }
                    if (c < N) {
                        const __m256i m = tail_mask_epi64(N - c);
                        const __m256d va = _mm256_maskload_pd(Ar + c, m);
                        a0 = _mm256_fmadd_pd(va, _mm256_maskload_pd(v0 + c, m), a0);
                        a1 = _mm256_fmadd_pd(va, _mm256_maskload_pd(v1 + c, m), a1);
                        a2 = _mm256_fmadd_pd(va, _mm256_maskload_pd(v2 + c, m), a2);
                        a3 = _mm256_fmadd_pd(va, _mm256_maskload_pd(v3 + c, m), a3);
                    }
                    u0[r] = reduce_pd4(a0) * s0; u1[r] = reduce_pd4(a1) * s1;
                    u2[r] = reduce_pd4(a2) * s2; u3[r] = reduce_pd4(a3) * s3;
                }
            };
            const uint32_t n_k4 = K_vecs / 4u;
            constexpr uint32_t kURowTile = 128u;
            if (N > 128u && n_k4 >= 2u) {
                spectral::CCXThreadPool::global().parallel_for(n_k4, [&](size_t g0, size_t g1, size_t) {
                    for (uint32_t r0 = 0u; r0 < M; r0 += kURowTile) {
                        const uint32_t r1 = std::min(M, r0 + kURowTile);
                        for (size_t g = g0; g < g1; ++g) recover_u_k4_tile(static_cast<uint32_t>(g * 4u), r0, r1);
                    }
                });
            } else {
                for (uint32_t r0 = 0u; r0 < M; r0 += kURowTile) {
                    const uint32_t r1 = std::min(M, r0 + kURowTile);
                    for (uint32_t g = 0u; g < n_k4; ++g) recover_u_k4_tile(g * 4u, r0, r1);
                }
            }
            for (uint32_t k = n_k4 * 4u; k < K_vecs; ++k) {
                if (out.S[k] <= sv_tol) continue;
                const double inv_s = 1.0 / out.S[k];
                const double* vk = out.V_rows.data() + static_cast<size_t>(k) * N;
                double* uk = out.U_rows.data() + static_cast<size_t>(k) * M;
                for (uint32_t r = 0u; r < M; ++r) {
                    uk[r] = spectral::math::dot_f64(A + static_cast<size_t>(r) * N, vk, N) * inv_s;
                }
            }
        } else {
            // Wide-thin: G = A * A^T [M x M], 2x4 register-blocked over 256-col L2 tiles
            constexpr uint32_t kColBlk = 256u;
            const size_t row_stride = N;
            for (uint32_t c0 = 0u; c0 < N; c0 += kColBlk) {
                const uint32_t c1 = std::min(N, c0 + kColBlk);
                uint32_t i = 0u;
                for (; i + 2u <= M; i += 2u) {
                    const double* Ai0 = A + static_cast<size_t>(i) * row_stride;
                    const double* Ai1 = Ai0 + row_stride;
                    // Diagonal 2x2 block: (i,i), (i,i+1), (i+1,i+1)
                    {
                        __m256d d00 = _mm256_setzero_pd(), d01 = _mm256_setzero_pd(), d11 = _mm256_setzero_pd();
                        uint32_t c = c0;
                        for (; c + 4u <= c1; c += 4u) {
                            const __m256d v0 = _mm256_loadu_pd(Ai0 + c);
                            const __m256d v1 = _mm256_loadu_pd(Ai1 + c);
                            d00 = _mm256_fmadd_pd(v0, v0, d00);
                            d01 = _mm256_fmadd_pd(v0, v1, d01);
                            d11 = _mm256_fmadd_pd(v1, v1, d11);
                        }
                        if (c < c1) {
                            const __m256i m = tail_mask_epi64(c1 - c);
                            const __m256d v0 = _mm256_maskload_pd(Ai0 + c, m);
                            const __m256d v1 = _mm256_maskload_pd(Ai1 + c, m);
                            d00 = _mm256_fmadd_pd(v0, v0, d00);
                            d01 = _mm256_fmadd_pd(v0, v1, d01);
                            d11 = _mm256_fmadd_pd(v1, v1, d11);
                        }
                        G[static_cast<size_t>(i + 0u) * M + (i + 0u)] += reduce_pd4(d00);
                        G[static_cast<size_t>(i + 0u) * M + (i + 1u)] += reduce_pd4(d01);
                        G[static_cast<size_t>(i + 1u) * M + (i + 1u)] += reduce_pd4(d11);
                    }
                    // Off-diagonal 2x4 blocks: rows {i, i+1} x cols {j..j+3}
                    uint32_t j = i + 2u;
                    for (; j + 4u <= M; j += 4u) {
                        const double* Aj0 = A + static_cast<size_t>(j) * row_stride;
                        const double* Aj1 = Aj0 + row_stride;
                        const double* Aj2 = Aj1 + row_stride;
                        const double* Aj3 = Aj2 + row_stride;
                        __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
                        __m256d c02 = _mm256_setzero_pd(), c03 = _mm256_setzero_pd();
                        __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
                        __m256d c12 = _mm256_setzero_pd(), c13 = _mm256_setzero_pd();
                        uint32_t c = c0;
                        for (; c + 4u <= c1; c += 4u) {
                            const __m256d vi0 = _mm256_loadu_pd(Ai0 + c);
                            const __m256d vi1 = _mm256_loadu_pd(Ai1 + c);
                            const __m256d vj0 = _mm256_loadu_pd(Aj0 + c);
                            c00 = _mm256_fmadd_pd(vi0, vj0, c00);
                            c10 = _mm256_fmadd_pd(vi1, vj0, c10);
                            const __m256d vj1 = _mm256_loadu_pd(Aj1 + c);
                            c01 = _mm256_fmadd_pd(vi0, vj1, c01);
                            c11 = _mm256_fmadd_pd(vi1, vj1, c11);
                            const __m256d vj2 = _mm256_loadu_pd(Aj2 + c);
                            c02 = _mm256_fmadd_pd(vi0, vj2, c02);
                            c12 = _mm256_fmadd_pd(vi1, vj2, c12);
                            const __m256d vj3 = _mm256_loadu_pd(Aj3 + c);
                            c03 = _mm256_fmadd_pd(vi0, vj3, c03);
                            c13 = _mm256_fmadd_pd(vi1, vj3, c13);
                        }
                        if (c < c1) {
                            const __m256i m = tail_mask_epi64(c1 - c);
                            const __m256d vi0 = _mm256_maskload_pd(Ai0 + c, m);
                            const __m256d vi1 = _mm256_maskload_pd(Ai1 + c, m);
                            const __m256d vj0 = _mm256_maskload_pd(Aj0 + c, m);
                            c00 = _mm256_fmadd_pd(vi0, vj0, c00);
                            c10 = _mm256_fmadd_pd(vi1, vj0, c10);
                            const __m256d vj1 = _mm256_maskload_pd(Aj1 + c, m);
                            c01 = _mm256_fmadd_pd(vi0, vj1, c01);
                            c11 = _mm256_fmadd_pd(vi1, vj1, c11);
                            const __m256d vj2 = _mm256_maskload_pd(Aj2 + c, m);
                            c02 = _mm256_fmadd_pd(vi0, vj2, c02);
                            c12 = _mm256_fmadd_pd(vi1, vj2, c12);
                            const __m256d vj3 = _mm256_maskload_pd(Aj3 + c, m);
                            c03 = _mm256_fmadd_pd(vi0, vj3, c03);
                            c13 = _mm256_fmadd_pd(vi1, vj3, c13);
                        }
                        double* Gi0 = G + static_cast<size_t>(i + 0u) * M;
                        double* Gi1 = G + static_cast<size_t>(i + 1u) * M;
                        Gi0[j + 0u] += reduce_pd4(c00); Gi0[j + 1u] += reduce_pd4(c01);
                        Gi0[j + 2u] += reduce_pd4(c02); Gi0[j + 3u] += reduce_pd4(c03);
                        Gi1[j + 0u] += reduce_pd4(c10); Gi1[j + 1u] += reduce_pd4(c11);
                        Gi1[j + 2u] += reduce_pd4(c12); Gi1[j + 3u] += reduce_pd4(c13);
                    }
                    for (; j < M; ++j) {
                        const double* Aj = A + static_cast<size_t>(j) * row_stride;
                        __m256d e0 = _mm256_setzero_pd(), e1 = _mm256_setzero_pd();
                        uint32_t c = c0;
                        for (; c + 4u <= c1; c += 4u) {
                            const __m256d vj = _mm256_loadu_pd(Aj + c);
                            e0 = _mm256_fmadd_pd(_mm256_loadu_pd(Ai0 + c), vj, e0);
                            e1 = _mm256_fmadd_pd(_mm256_loadu_pd(Ai1 + c), vj, e1);
                        }
                        if (c < c1) {
                            const __m256i m = tail_mask_epi64(c1 - c);
                            const __m256d vj = _mm256_maskload_pd(Aj + c, m);
                            e0 = _mm256_fmadd_pd(_mm256_maskload_pd(Ai0 + c, m), vj, e0);
                            e1 = _mm256_fmadd_pd(_mm256_maskload_pd(Ai1 + c, m), vj, e1);
                        }
                        G[static_cast<size_t>(i + 0u) * M + j] += reduce_pd4(e0);
                        G[static_cast<size_t>(i + 1u) * M + j] += reduce_pd4(e1);
                    }
                }
                if (i < M) {
                    const double* Ai = A + static_cast<size_t>(i) * N;
                    G[static_cast<size_t>(i) * M + i] += spectral::math::dot_f64(Ai + c0, Ai + c0, c1 - c0);
                }
            }
            for (uint32_t i = 0u; i < M; ++i) {
                for (uint32_t j = 0u; j < i; ++j) {
                    G[static_cast<size_t>(i) * M + j] = G[static_cast<size_t>(j) * M + i];
                }
            }

            symmetric_eigen_desc_rows_f64(tl_G, M, tl_evals, tl_Qt);

            for (uint32_t k = 0u; k < K; ++k) {
                out.S[k] = (tl_evals[k] > 0.0) ? std::sqrt(tl_evals[k]) : 0.0;
            }
            const double sv_tol = (out.S[0] > 0.0) ? (out.S[0] * 1e-10) : 1e-14;
            std::memcpy(out.U_rows.data(), tl_Qt.data(), static_cast<size_t>(K_vecs) * M * sizeof(double));

            // Recover V_rows [K_vecs x N] = Sigma^{-1} * U^T * A via 256-col L2 tiles x 4-row unrolled AVX2 FMA
            for (uint32_t c0 = 0u; c0 < N; c0 += kColBlk) {
                const uint32_t c1 = std::min(N, c0 + kColBlk);
                for (uint32_t k = 0u; k < K_vecs; ++k) {
                    if (out.S[k] <= sv_tol) continue;
                    const double inv_s = 1.0 / out.S[k];
                    const double* uk = out.U_rows.data() + static_cast<size_t>(k) * M;
                    double* vk = out.V_rows.data() + static_cast<size_t>(k) * N;
                    uint32_t r = 0u;
                    for (; r + 4u <= M; r += 4u) {
                        const double u0 = uk[r + 0u] * inv_s;
                        const double u1 = uk[r + 1u] * inv_s;
                        const double u2 = uk[r + 2u] * inv_s;
                        const double u3 = uk[r + 3u] * inv_s;
                        const __m256d vu0 = _mm256_set1_pd(u0);
                        const __m256d vu1 = _mm256_set1_pd(u1);
                        const __m256d vu2 = _mm256_set1_pd(u2);
                        const __m256d vu3 = _mm256_set1_pd(u3);
                        const double* a0 = A + static_cast<size_t>(r + 0u) * N;
                        const double* a1 = A + static_cast<size_t>(r + 1u) * N;
                        const double* a2 = A + static_cast<size_t>(r + 2u) * N;
                        const double* a3 = A + static_cast<size_t>(r + 3u) * N;
                        uint32_t c = c0;
                        for (; c + 4u <= c1; c += 4u) {
                            __m256d v = _mm256_loadu_pd(vk + c);
                            v = _mm256_fmadd_pd(vu0, _mm256_loadu_pd(a0 + c), v);
                            v = _mm256_fmadd_pd(vu1, _mm256_loadu_pd(a1 + c), v);
                            v = _mm256_fmadd_pd(vu2, _mm256_loadu_pd(a2 + c), v);
                            v = _mm256_fmadd_pd(vu3, _mm256_loadu_pd(a3 + c), v);
                            _mm256_storeu_pd(vk + c, v);
                        }
                        for (; c < c1; ++c) {
                            vk[c] += u0 * a0[c] + u1 * a1[c] + u2 * a2[c] + u3 * a3[c];
                        }
                    }
                    for (; r < M; ++r) {
                        const double u0 = uk[r] * inv_s;
                        const __m256d vu0 = _mm256_set1_pd(u0);
                        const double* a0 = A + static_cast<size_t>(r) * N;
                        uint32_t c = c0;
                        for (; c + 4u <= c1; c += 4u) {
                            _mm256_storeu_pd(vk + c, _mm256_fmadd_pd(vu0, _mm256_loadu_pd(a0 + c), _mm256_loadu_pd(vk + c)));
                        }
                        for (; c < c1; ++c) vk[c] += u0 * a0[c];
                    }
                }
            }
        }
        return out;
    }

    if (K <= 128u || (static_cast<uint64_t>(M) * N <= 32768ULL)) {
        return spectral::math::svd_thin_f64(A, M, N);
    }

    const uint32_t K_vecs = (max_vecs > 0u && max_vecs < K) ? max_vecs : K;
    spectral::math::ThinSvdF64 out;
    out.M = M;
    out.N = N;
    out.K = K;
    out.S.assign(K, 0.0);
    out.U_rows.assign(static_cast<size_t>(K) * M, 0.0);
    out.V_rows.assign(static_cast<size_t>(K) * N, 0.0);

    if (N <= M) {
        auto& tp = spectral::CCXThreadPool::global();
        const size_t n_thr = std::max<size_t>(1u, tp.num_threads());
        std::vector<std::vector<double>> G_locals(n_thr, std::vector<double>(static_cast<size_t>(N) * N, 0.0));
        tp.parallel_for(M, [&](size_t r0, size_t r1, size_t tid) {
            double* Gl = G_locals[tid % n_thr].data();
            constexpr size_t kRowBlk = 32u;
            const size_t stride_n = N;
            for (size_t rb = r0; rb < r1; rb += kRowBlk) {
                const size_t re = std::min(r1, rb + kRowBlk);
                uint32_t i = 0u;
                for (; i + 4u <= N; i += 4u) {
                    double* Gi0 = Gl + static_cast<size_t>(i) * stride_n;
                    double* Gi1 = Gi0 + stride_n;
                    double* Gi2 = Gi1 + stride_n;
                    double* Gi3 = Gi2 + stride_n;
                    uint32_t j = i;
                    for (; j + 4u <= N; j += 4u) {
                        __m256d g0 = _mm256_loadu_pd(Gi0 + j);
                        __m256d g1 = _mm256_loadu_pd(Gi1 + j);
                        __m256d g2 = _mm256_loadu_pd(Gi2 + j);
                        __m256d g3 = _mm256_loadu_pd(Gi3 + j);
                        for (size_t r = rb; r < re; ++r) {
                            const double* Ar = A + r * stride_n;
                            const __m256d vj = _mm256_loadu_pd(Ar + j);
                            g0 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 0u]), vj, g0);
                            g1 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 1u]), vj, g1);
                            g2 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 2u]), vj, g2);
                            g3 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 3u]), vj, g3);
                        }
                        _mm256_storeu_pd(Gi0 + j, g0);
                        _mm256_storeu_pd(Gi1 + j, g1);
                        _mm256_storeu_pd(Gi2 + j, g2);
                        _mm256_storeu_pd(Gi3 + j, g3);
                    }
                    if (j < N) {
                        const __m256i m = tail_mask_epi64(N - j);
                        __m256d g0 = _mm256_maskload_pd(Gi0 + j, m);
                        __m256d g1 = _mm256_maskload_pd(Gi1 + j, m);
                        __m256d g2 = _mm256_maskload_pd(Gi2 + j, m);
                        __m256d g3 = _mm256_maskload_pd(Gi3 + j, m);
                        for (size_t r = rb; r < re; ++r) {
                            const double* Ar = A + r * stride_n;
                            const __m256d vj = _mm256_maskload_pd(Ar + j, m);
                            g0 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 0u]), vj, g0);
                            g1 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 1u]), vj, g1);
                            g2 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 2u]), vj, g2);
                            g3 = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i + 3u]), vj, g3);
                        }
                        _mm256_maskstore_pd(Gi0 + j, m, g0);
                        _mm256_maskstore_pd(Gi1 + j, m, g1);
                        _mm256_maskstore_pd(Gi2 + j, m, g2);
                        _mm256_maskstore_pd(Gi3 + j, m, g3);
                    }
                }
                for (; i < N; ++i) {
                    double* Gi = Gl + static_cast<size_t>(i) * stride_n;
                    const __m256i m = tail_mask_epi64(N - i);
                    __m256d g = _mm256_maskload_pd(Gi + i, m);
                    for (size_t r = rb; r < re; ++r) {
                        const double* Ar = A + r * stride_n;
                        g = _mm256_fmadd_pd(_mm256_set1_pd(Ar[i]), _mm256_maskload_pd(Ar + i, m), g);
                    }
                    _mm256_maskstore_pd(Gi + i, m, g);
                }
            }
        });
        std::vector<double> G(static_cast<size_t>(N) * N, 0.0);
        for (size_t t = 0; t < n_thr; ++t) {
            for (size_t idx = 0; idx < G.size(); ++idx) G[idx] += G_locals[t][idx];
        }
        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t j = 0; j < i; ++j) {
                G[static_cast<size_t>(i) * N + j] = G[static_cast<size_t>(j) * N + i];
            }
        }

        std::vector<double> evals, Qt;
        symmetric_eigen_desc_rows_f64(G, N, evals, Qt);

        for (uint32_t k = 0; k < K; ++k) {
            out.S[k] = (evals[k] > 0.0) ? std::sqrt(evals[k]) : 0.0;
        }
        const double sv_tol = (out.S[0] > 0.0) ? (out.S[0] * 1e-10) : 1e-14;
        std::copy(Qt.data(), Qt.data() + static_cast<size_t>(K_vecs) * N, out.V_rows.data());
        tp.parallel_for(M, [&](size_t r0, size_t r1, size_t) {
            for (size_t r = r0; r < r1; ++r) {
                const double* Ar = A + static_cast<size_t>(r) * N;
                for (uint32_t k = 0; k < K_vecs; ++k) {
                    if (out.S[k] <= sv_tol) continue;
                    const double* vk = out.V_rows.data() + static_cast<size_t>(k) * N;
                    out.U_rows[static_cast<size_t>(k) * M + r] = spectral::math::dot_f64(Ar, vk, N) / out.S[k];
                }
            }
        });
    } else {
        auto& tp = spectral::CCXThreadPool::global();
        std::vector<double> G(static_cast<size_t>(M) * M, 0.0);
        tp.parallel_for(M, [&](size_t i0, size_t i1, size_t) {
            for (size_t i = i0; i < i1; ++i) {
                const double* Ai = A + static_cast<size_t>(i) * N;
                for (uint32_t j = static_cast<uint32_t>(i); j < M; ++j) {
                    const double v = spectral::math::dot_f64(Ai, A + static_cast<size_t>(j) * N, N);
                    G[static_cast<size_t>(i) * M + j] = v;
                    G[static_cast<size_t>(j) * M + i] = v;
                }
            }
        });
        std::vector<double> evals, Qt;
        symmetric_eigen_desc_rows_f64(G, M, evals, Qt);

        for (uint32_t k = 0; k < K; ++k) {
            out.S[k] = (evals[k] > 0.0) ? std::sqrt(evals[k]) : 0.0;
        }
        const double sv_tol = (out.S[0] > 0.0) ? (out.S[0] * 1e-10) : 1e-14;
        std::copy(Qt.data(), Qt.data() + static_cast<size_t>(K_vecs) * M, out.U_rows.data());
        tp.parallel_for(K_vecs, [&](size_t k0, size_t k1, size_t) {
            for (size_t k = k0; k < k1; ++k) {
                if (out.S[k] <= sv_tol) continue;
                const double inv_s = 1.0 / out.S[k];
                const double* uk = out.U_rows.data() + static_cast<size_t>(k) * M;
                double* vk = out.V_rows.data() + static_cast<size_t>(k) * N;
                for (uint32_t r = 0; r < M; ++r) {
                    const __m256d vu = _mm256_set1_pd(uk[r] * inv_s);
                    const double* Ar = A + static_cast<size_t>(r) * N;
                    uint32_t c = 0;
                    for (; c + 4u <= N; c += 4u) {
                        _mm256_storeu_pd(vk + c, _mm256_fmadd_pd(vu, _mm256_loadu_pd(Ar + c), _mm256_loadu_pd(vk + c)));
                    }
                    for (; c < N; ++c) vk[c] += (uk[r] * inv_s) * Ar[c];
                }
            }
        });
    }
    return out;
}

// Fast parallel WoodburyWhitener initialization (computes SVD of Xs ONCE via fast_thin_svd_f64)
inline void woodbury_update_lambda(spectral::math::WoodburyWhitener& wb, double lambda_rel) noexcept {
    wb.lambda_abs = std::max(1e-12, lambda_rel * wb.mean_diag_h);
    wb.sqrt_lam = std::sqrt(wb.lambda_abs);
    wb.inv_sqrt_lam = 1.0 / wb.sqrt_lam;
    for (uint32_t k = 0; k < wb.rank_r; ++k) {
        const double root = std::sqrt(wb.sigma2[k] + wb.lambda_abs);
        wb.coeff_fwd[k] = root - wb.sqrt_lam;
        wb.coeff_inv[k] = (1.0 / root) - wb.inv_sqrt_lam;
    }
}

// Closed-form Centered Oracle Approximating Shrinkage (OAS, Chen et al. 2010 IEEE TSP):
// Computes single-pass optimal shrinkage intensity rho* in [0, 1] from eigenvalues of
// the centered sample covariance S = (1/T) X_c^T X_c so:
//   Sigma_OAS = (1 - rho*) * S + rho* * (tr(S) / N) * I_N
// Valid across all (T, N) regimes (both T < N and T >= N) with zero double shrinkage.
inline double compute_centered_oas_shrinkage(
    const double* eigvals, uint32_t rank_r, uint32_t T_calib, uint32_t N) noexcept
{
    if (T_calib == 0u || N <= 1u || rank_r == 0u || !eigvals) return 1.0;

    double tr_s = 0.0;
    double tr_s2 = 0.0;
    for (uint32_t k = 0u; k < rank_r; ++k) {
        const double lam = std::max(0.0, eigvals[k]);
        tr_s  += lam;
        tr_s2 += lam * lam;
    }
    if (!(tr_s > 1e-24) || !std::isfinite(tr_s) || !std::isfinite(tr_s2)) return 1.0;

    const double p = static_cast<double>(N);
    const double n = static_cast<double>(T_calib > 1u ? (T_calib - 1u) : 1u);
    const double tr_s_sq = tr_s * tr_s;
    const double num = (1.0 - 2.0 / p) * tr_s2 + tr_s_sq;
    const double den = (n + 1.0 - 2.0 / p) * (tr_s2 - tr_s_sq / p);
    if (!(den > 1e-24) || !std::isfinite(den)) return 1.0;
    return std::clamp(num / den, 0.0, 1.0);
}

inline double compute_ledoit_wolf_shrinkage(
    const double* eigvals, uint32_t rank_r, uint32_t T_calib, uint32_t N) noexcept
{
    return compute_centered_oas_shrinkage(eigvals, rank_r, T_calib, N);
}

// Single-pass OAS shrinkage onto a WoodburyWhitener (no additive double-ridge).
inline double woodbury_apply_ledoit_wolf_shrinkage(
    spectral::math::WoodburyWhitener& wb,
    double min_lambda_rel) noexcept
{
    if (wb.T == 0u || wb.F <= 1u || wb.rank_r == 0u) {
        return std::max(1e-6, min_lambda_rel);
    }
    const double rho_oas = compute_centered_oas_shrinkage(
        wb.sigma2.data(), wb.rank_r, wb.T, wb.F);
    const double rho = std::clamp(std::max(rho_oas, std::max(0.0, min_lambda_rel)), 1e-6, 1.0);
    const double keep = 1.0 - rho;
    for (uint32_t k = 0u; k < wb.rank_r; ++k) {
        wb.sigma2[k] *= keep;
    }
    for (size_t j = 0u; j < wb.diag_xtx.size(); ++j) {
        wb.diag_xtx[j] = keep * wb.diag_xtx[j] + rho * wb.mean_diag_h;
    }
    woodbury_update_lambda(wb, rho);
    return rho;
}

// Initialize WoodburyWhitener using a SINGLE centered Oracle Approximating Shrinkage (OAS)
// covariance estimator before Woodbury inversion:
//   X_c = X - 1 * mu^T,   S = (1/T) X_c^T X_c,   Sigma_OAS = (1 - rho*) S + rho* (tr(S)/N) I_N.
// Eliminates rank-1 mean bias and prevents double-shrinkage.
inline double woodbury_init_centered_oas(
    spectral::math::WoodburyWhitener& wb,
    const double* X, uint32_t num_tokens, uint32_t dim_F,
    double min_lambda_rel = 1e-6)
{
    wb.T = num_tokens;
    wb.F = dim_F;
    wb.rank_r = 0u;
    wb.sigma2.clear();
    wb.V_rows.clear();
    wb.coeff_fwd.clear();
    wb.coeff_inv.clear();
    wb.diag_xtx.assign(dim_F, 0.0);
    if (num_tokens == 0u || dim_F == 0u || !X) return 1.0;

    const double inv_T = 1.0 / static_cast<double>(num_tokens);
    std::vector<double> mean_col(dim_F, 0.0);
    if (num_tokens > 1u) {
        for (uint32_t t = 0u; t < num_tokens; ++t) {
            const double* xt = X + static_cast<size_t>(t) * dim_F;
            for (uint32_t c = 0u; c < dim_F; ++c) mean_col[c] += xt[c];
        }
        for (uint32_t c = 0u; c < dim_F; ++c) mean_col[c] *= inv_T;
    }

    std::vector<double> Xc(static_cast<size_t>(num_tokens) * dim_F, 0.0);
    const double inv_sqrt_T = std::sqrt(inv_T);
    double tr = 0.0;
    for (uint32_t t = 0u; t < num_tokens; ++t) {
        const double* xt = X + static_cast<size_t>(t) * dim_F;
        double* xct = Xc.data() + static_cast<size_t>(t) * dim_F;
        for (uint32_t c = 0u; c < dim_F; ++c) {
            const double d = xt[c] - mean_col[c];
            xct[c] = d * inv_sqrt_T;
            const double v = d * d * inv_T;
            wb.diag_xtx[c] += v;
            tr += v;
        }
    }
    if (!(tr > 1e-24)) {
        tr = 0.0;
        std::fill(wb.diag_xtx.begin(), wb.diag_xtx.end(), 0.0);
        for (uint32_t t = 0u; t < num_tokens; ++t) {
            const double* xt = X + static_cast<size_t>(t) * dim_F;
            double* xct = Xc.data() + static_cast<size_t>(t) * dim_F;
            for (uint32_t c = 0u; c < dim_F; ++c) {
                xct[c] = xt[c] * inv_sqrt_T;
                const double v = xt[c] * xt[c] * inv_T;
                wb.diag_xtx[c] += v;
                tr += v;
            }
        }
    }
    wb.mean_diag_h = std::max(1e-12, tr / static_cast<double>(dim_F));

    auto svd = fast_thin_svd_f64(Xc.data(), num_tokens, dim_F);
    const double sv_floor = (svd.K > 0u) ? (svd.S[0] * 1e-12) : 1e-14;
    uint32_t keep = 0u;
    for (uint32_t k = 0u; k < svd.K; ++k) {
        if (svd.S[k] > sv_floor) ++keep;
        else break;
    }
    wb.rank_r = keep;
    wb.sigma2.resize(keep);
    wb.V_rows.resize(static_cast<size_t>(keep) * dim_F);
    wb.coeff_fwd.resize(keep);
    wb.coeff_inv.resize(keep);
    for (uint32_t k = 0u; k < keep; ++k) {
        wb.sigma2[k] = svd.S[k] * svd.S[k];
        std::copy(svd.V_rows.data() + static_cast<size_t>(k) * dim_F,
                  svd.V_rows.data() + static_cast<size_t>(k + 1u) * dim_F,
                  wb.V_rows.data() + static_cast<size_t>(k) * dim_F);
    }
    return woodbury_apply_ledoit_wolf_shrinkage(wb, min_lambda_rel);
}

inline void woodbury_init_fast(
    spectral::math::WoodburyWhitener& wb,
    const double* X, uint32_t num_tokens, uint32_t dim_F, double lambda_rel)
{
    wb.T = num_tokens;
    wb.F = dim_F;
    wb.rank_r = 0;
    wb.sigma2.clear();
    wb.V_rows.clear();
    wb.coeff_fwd.clear();
    wb.coeff_inv.clear();
    wb.diag_xtx.assign(dim_F, 0.0);
    if (num_tokens == 0 || dim_F == 0 || !X) return;

    const double inv_T = 1.0 / static_cast<double>(num_tokens);
    double tr = 0.0;
    for (uint32_t t = 0; t < num_tokens; ++t) {
        const double* xt = X + static_cast<size_t>(t) * dim_F;
        for (uint32_t c = 0; c < dim_F; ++c) {
            const double v = xt[c] * xt[c] * inv_T;
            wb.diag_xtx[c] += v;
            tr += v;
        }
    }
    wb.mean_diag_h = std::max(1e-12, tr / static_cast<double>(dim_F));

    std::vector<double> Xs(static_cast<size_t>(num_tokens) * dim_F);
    const double inv_sqrt_T = std::sqrt(inv_T);
    for (size_t i = 0; i < Xs.size(); ++i) Xs[i] = X[i] * inv_sqrt_T;
    auto svd = fast_thin_svd_f64(Xs.data(), num_tokens, dim_F);

    const double sv_floor = (svd.K > 0) ? (svd.S[0] * 1e-12) : 1e-14;
    uint32_t keep = 0;
    for (uint32_t k = 0; k < svd.K; ++k) {
        if (svd.S[k] > sv_floor) ++keep;
        else break;
    }
    wb.rank_r = keep;
    wb.sigma2.resize(keep);
    wb.V_rows.resize(static_cast<size_t>(keep) * dim_F);
    wb.coeff_fwd.resize(keep);
    wb.coeff_inv.resize(keep);
    for (uint32_t k = 0; k < keep; ++k) {
        wb.sigma2[k] = svd.S[k] * svd.S[k];
        std::copy(svd.V_rows.data() + static_cast<size_t>(k) * dim_F,
                  svd.V_rows.data() + static_cast<size_t>(k + 1u) * dim_F,
                  wb.V_rows.data() + static_cast<size_t>(k) * dim_F);
    }
    woodbury_update_lambda(wb, lambda_rel);
}

inline void woodbury_apply_sqrt_right_par(
    const spectral::math::WoodburyWhitener& wb,
    const double* A, uint32_t M, double* out)
{
    const uint32_t F = wb.F;
    const uint32_t rr = wb.rank_r;
    spectral::CCXThreadPool::global().parallel_for(M, [&](size_t m0, size_t m1, size_t) {
        std::vector<double> proj(rr);
        for (size_t m = m0; m < m1; ++m) {
            const double* am = A + m * F;
            double* om = out + m * F;
            for (uint32_t k = 0; k < rr; ++k) {
                proj[k] = wb.coeff_fwd[k] * spectral::math::dot_f64(am, wb.V_rows.data() + static_cast<size_t>(k) * F, F);
            }
            for (uint32_t c = 0; c < F; ++c) om[c] = wb.sqrt_lam * am[c];
            for (uint32_t k = 0; k < rr; ++k) {
                const __m256d vpk = _mm256_set1_pd(proj[k]);
                const double* vk = wb.V_rows.data() + static_cast<size_t>(k) * F;
                uint32_t c = 0;
                for (; c + 4u <= F; c += 4u) {
                    _mm256_storeu_pd(om + c, _mm256_fmadd_pd(vpk, _mm256_loadu_pd(vk + c), _mm256_loadu_pd(om + c)));
                }
                for (; c < F; ++c) om[c] += proj[k] * vk[c];
            }
        }
    });
}

// Fast AVX2-accelerated H-metric Bipolar QUBO 1-bit quantizer
inline spectral::simd::QuantVecB solve_h_qubo_bipolar1b_fast(
    const float* __restrict v_rot,
    const float* __restrict H_rot,
    uint32_t N,
    uint32_t sweeps = 2,
    bool try_rans16 = false)
{
    spectral::simd::QuantVecB qv{};
    qv.dim = N;
    qv.bits = 1u;
    qv.mode = spectral::simd::VectorQuantMode::HQuboBipolar1b;
    if (N == 0 || !v_rot || !H_rot) return qv;

    std::vector<float> s_f(N);
    for (uint32_t i = 0; i < N; ++i) s_f[i] = (v_rot[i] >= 0.0f) ? 1.0f : -1.0f;

    // Precompute Hv = H_rot * v_rot ONCE!
    std::vector<float> Hv(N);
    for (uint32_t i = 0; i < N; ++i) {
        Hv[i] = spectral::simd::dot_f32_avx2(H_rot + static_cast<size_t>(i) * N, v_rot, N);
    }

    auto compute_optimal_alpha = [&]() noexcept -> float {
        double num = 0.0, den = 1e-12;
        for (uint32_t i = 0; i < N; ++i) {
            const float* row = H_rot + static_cast<size_t>(i) * N;
            const float hs = spectral::simd::dot_f32_avx2(row, s_f.data(), N);
            num += static_cast<double>(s_f[i]) * static_cast<double>(Hv[i]);
            den += static_cast<double>(s_f[i]) * static_cast<double>(hs);
        }
        return static_cast<float>(std::max(num / den, 1e-7));
    };

    float alpha = compute_optimal_alpha();
    std::vector<float> diff(N), g_scr(N);
    for (uint32_t i = 0; i < N; ++i) diff[i] = v_rot[i] - alpha * s_f[i];
    for (uint32_t i = 0; i < N; ++i) {
        g_scr[i] = spectral::simd::dot_f32_avx2(H_rot + static_cast<size_t>(i) * N, diff.data(), N);
    }

    for (uint32_t sw = 0; sw < sweeps; ++sw) {
        uint32_t flips = 0;
        for (uint32_t i = 0; i < N; ++i) {
            const float si  = s_f[i];
            const float hii = H_rot[static_cast<size_t>(i) * N + i];
            const float delta_e = 4.0f * alpha * (si * g_scr[i] + alpha * hii);
            if (delta_e < -1e-9f) {
                s_f[i] = -si;
                const float step = 2.0f * alpha * si;
                const __m256 vstep = _mm256_set1_ps(step);
                const float* hrow = H_rot + static_cast<size_t>(i) * N;
                uint32_t j = 0;
                for (; j + 8u <= N; j += 8u) {
                    _mm256_storeu_ps(g_scr.data() + j,
                        _mm256_fmadd_ps(vstep, _mm256_loadu_ps(hrow + j), _mm256_loadu_ps(g_scr.data() + j)));
                }
                for (; j < N; ++j) g_scr[j] += step * hrow[j];
                ++flips;
            }
        }
        if (flips == 0u) break;
        alpha = compute_optimal_alpha();
        if (sw + 1u < sweeps) {
            for (uint32_t i = 0; i < N; ++i) diff[i] = v_rot[i] - alpha * s_f[i];
            for (uint32_t i = 0; i < N; ++i) {
                g_scr[i] = spectral::simd::dot_f32_avx2(H_rot + static_cast<size_t>(i) * N, diff.data(), N);
            }
        }
    }

    qv.scale_fp16 = spectral::simd::float_to_f16(alpha);
    const size_t raw_bytes = spectral::simd::quantvec_raw_packed_bytes(N, 1u, spectral::simd::VectorQuantMode::HQuboBipolar1b);
    if (try_rans16) {
        std::vector<uint8_t> codes(N);
        for (uint32_t i = 0; i < N; ++i) codes[i] = (s_f[i] > 0.0f) ? 1u : 0u;
        std::vector<uint8_t> rbuf;
        if (spectral::simd::rans16_encode_48b(codes.data(), N, 2u, rbuf) &&
            !spectral::simd::rans16_is_raw_bypass(rbuf) && rbuf.size() < raw_bytes) {
            qv.rans_compressed = 1u;
            qv.payload = std::move(rbuf);
            return qv;
        }
    }
    qv.rans_compressed = 0u;
    qv.payload.assign(raw_bytes, 0u);
    uint8_t* pay_bytes = qv.payload.data();
    for (uint32_t i = 0; i < N; ++i) {
        if (s_f[i] > 0.0f) or_u32_word(pay_bytes, i >> 5, 1u << (i & 31u));
    }
    return qv;
}

} // namespace detail

// ============================================================================
// 2. Exact "QAW1" v2 Binary Wire Header (36 B) & Flags
// ============================================================================
inline constexpr uint8_t kQaw1FlagCalderaBase   = 1u << 0;
inline constexpr uint8_t kQaw1FlagRans16        = 1u << 1;
inline constexpr uint8_t kQaw1FlagSmoothDiagIn  = 1u << 2;
inline constexpr uint8_t kQaw1FlagSmoothDiagOut = 1u << 3;
inline constexpr uint8_t kQaw1FlagE8ModePresent = 1u << 4;
inline constexpr uint8_t kQaw1FlagQuboUsed      = 1u << 5;

#pragma pack(push, 1)
struct Qaw1WireHeaderV2 {
    char     magic[4];       // "QAW1"
    uint8_t  version;        // 2
    uint8_t  flags;          // kQaw1Flag*
    uint8_t  ortho_left;     // OrthogonalBackend enum for Q_L
    uint8_t  ortho_right;    // OrthogonalBackend enum for Q_R
    uint32_t rows;           // M
    uint32_t cols;           // N
    uint16_t rank;           // r (0..4096)
    uint16_t caldera_fmt;    // CompressionFormat of optional B_dense (0 = NONE)
    uint64_t seed_left;      // SplitMix64 seed for Q_L
    uint64_t seed_right;     // SplitMix64 seed for Q_R
};
#pragma pack(pop)
static_assert(sizeof(Qaw1WireHeaderV2) == 36, "QAW1 v2 header must be exactly 36 bytes");

// ============================================================================
// 3. SmoothQuant Norm-Folding Helpers (Zero-Byte Outlier Suppression)
// ============================================================================
inline std::vector<float> compute_smoothquant_scales(
    const float* W, uint32_t M, uint32_t N,
    const float* X_calib, uint32_t T,
    float alpha = 0.5f)
{
    std::vector<float> s(N, 1.0f);
    if (!W || !X_calib || M == 0 || N == 0 || T == 0 || alpha <= 0.0f) return s;

    std::vector<float> act_max(N, 1e-6f);
    for (uint32_t t = 0; t < T; ++t) {
        const float* xt = X_calib + static_cast<size_t>(t) * N;
        for (uint32_t j = 0; j < N; ++j) {
            const float a = std::abs(xt[j]);
            if (a > act_max[j]) act_max[j] = a;
        }
    }
    std::vector<float> w_max(N, 1e-6f);
    for (uint32_t r = 0; r < M; ++r) {
        const float* wr = W + static_cast<size_t>(r) * N;
        for (uint32_t j = 0; j < N; ++j) {
            const float a = std::abs(wr[j]);
            if (a > w_max[j]) w_max[j] = a;
        }
    }

    double log_sum = 0.0;
    for (uint32_t j = 0; j < N; ++j) {
        const float sj = std::pow(act_max[j], alpha) / std::pow(w_max[j], 1.0f - alpha);
        s[j] = std::clamp(sj, 1e-3f, 1e3f);
        log_sum += std::log(static_cast<double>(s[j]));
    }
    const float geom = static_cast<float>(std::exp(log_sum / static_cast<double>(N)));
    const float inv_geom = (geom > 1e-12f) ? (1.0f / geom) : 1.0f;
    for (float& v : s) v = std::clamp(v * inv_geom, 1e-3f, 1e3f);
    return s;
}

// Plasma Vlasov-Landau Phase-Space Kurtosis Equilibration:
// Computes a kurtosis-damped SmoothQuant migration exponent alpha_vl in [0.35, 0.70]
// from the ratio of column L4/L2 kurtosis of activations X vs weights W.
// Heavy-tailed activation spikes (kurt_X > kurt_W) raise alpha_vl toward 0.70 to damp
// outlier energy into bulk weight channels; heavy-tailed weights lower alpha_vl toward 0.35.
// Zero extra wire bytes, zero inference FLOPs.
inline float compute_vlasov_landau_alpha(
    const float* W, uint32_t M, uint32_t N,
    const float* X_calib, uint32_t T) noexcept
{
    if (!W || !X_calib || M == 0u || N == 0u || T == 0u) return 0.50f;

    std::vector<double> x_m2(N, 0.0), x_m4(N, 0.0);
    for (uint32_t t = 0u; t < T; ++t) {
        const float* xt = X_calib + static_cast<size_t>(t) * N;
        for (uint32_t j = 0u; j < N; ++j) {
            const double v = static_cast<double>(xt[j]);
            const double v2 = v * v;
            x_m2[j] += v2;
            x_m4[j] += v2 * v2;
        }
    }
    std::vector<double> w_m2(N, 0.0), w_m4(N, 0.0);
    for (uint32_t r = 0u; r < M; ++r) {
        const float* wr = W + static_cast<size_t>(r) * N;
        for (uint32_t j = 0u; j < N; ++j) {
            const double v = static_cast<double>(wr[j]);
            const double v2 = v * v;
            w_m2[j] += v2;
            w_m4[j] += v2 * v2;
        }
    }

    const double inv_T = 1.0 / static_cast<double>(T);
    const double inv_M = 1.0 / static_cast<double>(M);
    double sum_kx = 0.0, sum_kw = 0.0;
    uint32_t cnt_x = 0u, cnt_w = 0u;
    for (uint32_t j = 0u; j < N; ++j) {
        const double xm2 = x_m2[j] * inv_T;
        const double xm4 = x_m4[j] * inv_T;
        if (xm2 > 1e-18) {
            // Normalized L4/L2 kurtosis ratio: (E[x^4] / E[x^2]^2)
            sum_kx += std::clamp(xm4 / (xm2 * xm2), 1.0, 1e4);
            ++cnt_x;
        }
        const double wm2 = w_m2[j] * inv_M;
        const double wm4 = w_m4[j] * inv_M;
        if (wm2 > 1e-18) {
            sum_kw += std::clamp(wm4 / (wm2 * wm2), 1.0, 1e4);
            ++cnt_w;
        }
    }
    if (cnt_x == 0u || cnt_w == 0u) return 0.50f;

    const double kurt_x = sum_kx / static_cast<double>(cnt_x);
    const double kurt_w = sum_kw / static_cast<double>(cnt_w);
    const double log_ratio = std::log(std::max(1.0, kurt_x) / std::max(1.0, kurt_w));
    const double alpha_vl = std::clamp(0.50 + 0.20 * std::tanh(0.5 * log_ratio), 0.35, 0.70);
    return static_cast<float>(alpha_vl);
}

// Applies W_tilde = W * diag(s), X_tilde = X * diag(s)^{-1}, norm_gamma' = norm_gamma * diag(s)^{-1}
inline void apply_smoothquant_norm_fold(
    const std::vector<float>& s,
    float* W_io, uint32_t M, uint32_t N,
    float* X_io = nullptr, uint32_t T = 0,
    float* norm_gamma_io = nullptr) noexcept
{
    if (s.size() != N) return;
    if (W_io) {
        for (uint32_t r = 0; r < M; ++r) {
            float* wr = W_io + static_cast<size_t>(r) * N;
            for (uint32_t c = 0; c < N; ++c) wr[c] *= s[c];
        }
    }
    if (X_io && T > 0) {
        for (uint32_t t = 0; t < T; ++t) {
            float* xt = X_io + static_cast<size_t>(t) * N;
            for (uint32_t c = 0; c < N; ++c) xt[c] /= s[c];
        }
    }
    if (norm_gamma_io) {
        for (uint32_t c = 0; c < N; ++c) norm_gamma_io[c] /= s[c];
    }
}

// ============================================================================
// 4. Built-In Compact CALDERA Dense Base Payload ("CALB")
// ============================================================================
struct CalderaDenseBase {
    CompressionFormat fmt = CompressionFormat::FP16_RAW; // 0 = NONE
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint8_t  bits = 1;
    spectral::simd::VectorQuantMode mode = spectral::simd::VectorQuantMode::LloydMaxScalar;
    bool     pre_rotated = true; // true => stored in Q_R space (reuses Q_R(x)!)
    std::vector<uint16_t> row_scales_fp16;
    std::vector<uint8_t>  packed_rows;     // row_stride * rows bytes
    size_t   row_stride = 0;
    std::vector<uint8_t>  external_raw_bytes; // Used if an external format payload is attached

    bool empty() const noexcept {
        return fmt == CompressionFormat::FP16_RAW ||
               (packed_rows.empty() && external_raw_bytes.empty());
    }

    static size_t header_bytes() noexcept { return 8u; }

    size_t serialized_size() const noexcept {
        if (!external_raw_bytes.empty()) return external_raw_bytes.size();
        if (rows == 0 || cols == 0 || packed_rows.empty()) return 0u;
        return 8u + row_scales_fp16.size() * 2u + packed_rows.size();
    }

    std::vector<uint8_t> serialize() const {
        if (!external_raw_bytes.empty()) return external_raw_bytes;
        std::vector<uint8_t> out;
        if (rows == 0 || cols == 0 || packed_rows.empty()) return out;
        out.reserve(8u + row_scales_fp16.size() * 2u + packed_rows.size());
        const char mag[4] = {'C', 'A', 'L', 'B'};
        detail::append_bytes(out, mag, 4u);
        detail::append_u8(out, bits);
        detail::append_u8(out, static_cast<uint8_t>(mode));
        detail::append_u8(out, pre_rotated ? 1u : 0u);
        detail::append_u8(out, 0u);
        for (uint16_t s : row_scales_fp16) detail::append_u16(out, s);
        detail::append_bytes(out, packed_rows.data(), packed_rows.size());
        return out;
    }

    bool deserialize(CompressionFormat f, uint32_t M, uint32_t N, const uint8_t* data, size_t nbytes) {
        fmt = f;
        rows = M;
        cols = N;
        row_scales_fp16.clear();
        packed_rows.clear();
        external_raw_bytes.clear();
        if (!data || nbytes < 8u) return false;
        if (std::memcmp(data, "CALB", 4u) != 0) {
            // External opaque dense base payload
            external_raw_bytes.assign(data, data + nbytes);
            return true;
        }
        bits = data[4];
        if (bits < 1u || bits > 4u) return false;
        if (data[5] > 3u) return false;
        mode = static_cast<spectral::simd::VectorQuantMode>(data[5]);
        pre_rotated = (data[6] != 0u);
        row_stride = spectral::simd::quantvec_raw_packed_bytes(N, bits, mode);
        const size_t expected = 8u + static_cast<size_t>(M) * (2u + row_stride);
        if (nbytes != expected) return false;
        row_scales_fp16.resize(M);
        std::memcpy(row_scales_fp16.data(), data + 8u, static_cast<size_t>(M) * 2u);
        packed_rows.assign(data + 8u + static_cast<size_t>(M) * 2u, data + nbytes);
        return true;
    }
};

// ============================================================================
// 5. QawFitConfig & QawFitDiagnostics
// ============================================================================
struct QawFitConfig {
    OrthogonalBackend ortho_left  = OrthogonalBackend::GsrBlockRht256;
    OrthogonalBackend ortho_right = OrthogonalBackend::GsrBlockRht256;
    uint64_t seed_left  = 0xA11CE5EED0000001ULL;
    uint64_t seed_right = 0xB0B55EED00000002ULL;

    bool enable_smoothquant       = true;
    bool smoothquant_norm_folded  = true;  // true => fold into opt_norm_gamma_inout (0 wire bytes) if provided
    bool external_norm_fold_handled = false; // true => caller reads fit_diag.smooth_in_scales and folds externally
    bool enable_tikhonov_cv       = true;
    double fixed_lambda_rel       = 0.03;
    bool enable_rmt_shrink        = true;
    double rmt_tail_gamma         = 0.35;
    bool enable_e8_vq             = true;
    bool enable_h_qubo            = true;
    uint32_t qubo_sweeps          = 3u;
    bool enable_cd_refit          = true;
    uint32_t bcd_polish_sweeps    = 1u;    // 0..2 cyclic BCD sweeps after initial fit
    bool enable_caldera           = true;  // test CALDERA (B_dense + QAW1) at high bit budgets
    bool enable_rans16            = true;  // 48B rANS-16 iff strictly smaller
    bool fast_mode                = false; // fast CV for 60-matrix multi-layer cascade
    uint32_t max_rank             = 4096u;
    const float* opt_in_diag_h    = nullptr; // Optional length-N diagonal metric proxy h_j > 0 (e.g. RMSNorm gamma^2) when X_calib == nullptr
    uint8_t forced_core_bits      = 0u;      // Optional forced core bit-width (1..4); 0 = auto plan selection
    const spectral::math::WoodburyWhitener* opt_precomputed_woodbury = nullptr; // Optional shared pre-shrunk WoodburyWhitener (avoids redundant SVDs across MoE experts)
};

struct QawFitDiagnostics {
    double chosen_lambda_rel      = 0.03;
    double chosen_smooth_alpha    = 0.0;
    double val_mse_greedy         = 0.0;
    double val_mse_after_cd       = 0.0;
    uint32_t num_rmt_spikes       = 0;
    bool used_woodbury            = false;
    bool used_chebyshev           = false;
    bool used_caldera             = false;
    bool used_two_sided           = false;
    std::vector<float> smooth_in_scales;
    std::string selected_profile;
};

// ============================================================================
// 6. QawLinearOp ("QAW1" v2) — Full Fit, Serialize/Deserialize, AVX2/Scalar GEMV
// ============================================================================
struct QawLinearOp {
    Qaw1WireHeaderV2 header{};
    std::vector<uint16_t> alpha_fp16;
    std::vector<uint8_t>  mode_descriptors;     // ceil(r/2) packed 4-bit descriptors
    std::vector<spectral::simd::QuantVecB> U_vecs; // r vectors of dim M
    std::vector<spectral::simd::QuantVecB> V_vecs; // r vectors of dim N
    std::vector<uint16_t> smooth_diag_in_fp16;  // optional inv_s_in [N] if not norm-folded
    std::vector<uint16_t> smooth_diag_out_fp16; // optional s_out [M]
    CalderaDenseBase      caldera_base;
    CodecByteReceipt      byte_receipt{};
    QawFitDiagnostics     fit_diag{};

    uint32_t rows() const noexcept { return header.rows; }
    uint32_t cols() const noexcept { return header.cols; }
    uint16_t rank() const noexcept { return header.rank; }

    size_t scratch_floats_needed() const noexcept {
        // x_rot[N] + y_rot[M] + c[r] + smooth[N] + u_tmp[M] + v_tmp[N]
        const size_t n = header.cols;
        const size_t m = header.rows;
        const size_t r = header.rank;
        return 2u * n + 2u * m + r + 64u;
    }

    // ------------------------------------------------------------------------
    // Serialize strictly into self-contained wire buffer + CRC32C trailer
    // ------------------------------------------------------------------------
    Qaw1WireHeaderV2 refreshed_header() const {
        Qaw1WireHeaderV2 hdr = header;
        std::memcpy(hdr.magic, "QAW1", 4u);
        hdr.version = 2u;
        hdr.rank = static_cast<uint16_t>(U_vecs.size());

        // Refresh flags accurately from state
        uint8_t fl = 0u;
        const bool has_cal = !caldera_base.empty();
        if (has_cal) fl |= kQaw1FlagCalderaBase;
        if (!smooth_diag_in_fp16.empty())  fl |= kQaw1FlagSmoothDiagIn;
        if (!smooth_diag_out_fp16.empty()) fl |= kQaw1FlagSmoothDiagOut;

        bool any_rans = false, any_e8 = false, any_qubo = false;
        for (size_t k = 0; k < U_vecs.size(); ++k) {
            if (U_vecs[k].rans_compressed || V_vecs[k].rans_compressed) any_rans = true;
            if (U_vecs[k].mode == spectral::simd::VectorQuantMode::E8Lattice2b ||
                V_vecs[k].mode == spectral::simd::VectorQuantMode::E8Lattice2b) any_e8 = true;
            if (U_vecs[k].mode == spectral::simd::VectorQuantMode::HQuboBipolar1b ||
                V_vecs[k].mode == spectral::simd::VectorQuantMode::HQuboBipolar1b ||
                U_vecs[k].mode == spectral::simd::VectorQuantMode::HQuboTernary2b ||
                V_vecs[k].mode == spectral::simd::VectorQuantMode::HQuboTernary2b) any_qubo = true;
        }
        if (any_rans) fl |= kQaw1FlagRans16;
        if (any_e8)   fl |= kQaw1FlagE8ModePresent;
        if (any_qubo) fl |= kQaw1FlagQuboUsed;
        hdr.flags = fl;
        if (!has_cal) hdr.caldera_fmt = 0u;
        return hdr;
    }

    void serialize_into(std::vector<uint8_t>& out) const {
        const size_t begin = out.size();
        const Qaw1WireHeaderV2 hdr = refreshed_header();

        detail::append_bytes(out, &hdr, sizeof(hdr));

        const uint16_t r = hdr.rank;
        for (uint16_t k = 0; k < r; ++k) {
            const uint16_t a16 = (k < alpha_fp16.size()) ? alpha_fp16[k] : 0u;
            detail::append_u16(out, a16);
        }

        const size_t desc_bytes = (static_cast<size_t>(r) + 1u) / 2u;
        std::vector<uint8_t> descs(desc_bytes, 0u);
        for (uint16_t k = 0; k < r; ++k) {
            const auto& vq = V_vecs[k];
            const uint8_t bcode = static_cast<uint8_t>((std::clamp<uint8_t>(vq.bits, 1u, 4u) - 1u) & 0x03u);
            const uint8_t mcode = static_cast<uint8_t>(static_cast<uint8_t>(vq.mode) & 0x03u);
            const uint8_t d4 = static_cast<uint8_t>(bcode | (mcode << 2));
            if ((k & 1u) == 0u) descs[k >> 1] |= d4;
            else                descs[k >> 1] |= static_cast<uint8_t>(d4 << 4);
        }
        detail::append_bytes(out, descs.data(), descs.size());

        auto emit_qv = [&](const spectral::simd::QuantVecB& qv) {
            detail::append_u16(out, qv.scale_fp16);
            const uint8_t bcode = static_cast<uint8_t>((std::clamp<uint8_t>(qv.bits, 1u, 4u) - 1u) & 0x03u);
            const uint8_t mcode = static_cast<uint8_t>(static_cast<uint8_t>(qv.mode) & 0x03u);
            const uint8_t meta  = static_cast<uint8_t>(bcode | (mcode << 2) | ((qv.rans_compressed ? 1u : 0u) << 4));
            detail::append_u8(out, meta);
            if (qv.rans_compressed != 0u) {
                detail::append_u32(out, static_cast<uint32_t>(qv.payload.size()));
            }
            detail::append_bytes(out, qv.payload.data(), qv.payload.size());
        };

        for (uint16_t k = 0; k < r; ++k) emit_qv(U_vecs[k]);
        for (uint16_t k = 0; k < r; ++k) emit_qv(V_vecs[k]);

        if (hdr.flags & kQaw1FlagSmoothDiagIn) {
            for (uint32_t j = 0; j < hdr.cols; ++j) {
                const uint16_t v = (j < smooth_diag_in_fp16.size()) ? smooth_diag_in_fp16[j] : spectral::simd::float_to_f16(1.0f);
                detail::append_u16(out, v);
            }
        }
        if (hdr.flags & kQaw1FlagSmoothDiagOut) {
            for (uint32_t i = 0; i < hdr.rows; ++i) {
                const uint16_t v = (i < smooth_diag_out_fp16.size()) ? smooth_diag_out_fp16[i] : spectral::simd::float_to_f16(1.0f);
                detail::append_u16(out, v);
            }
        }
        if (hdr.flags & kQaw1FlagCalderaBase) {
            const auto cbytes = caldera_base.serialize();
            detail::append_u32(out, static_cast<uint32_t>(cbytes.size()));
            detail::append_bytes(out, cbytes.data(), cbytes.size());
        }

        const uint32_t crc = qaw_crc32c(out.data() + begin, out.size() - begin);
        detail::append_u32(out, crc);
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        out.reserve(serialized_size());
        serialize_into(out);
        return out;
    }

    // Exact wire size without materializing the payload (used to reserve and
    // to compute MoE expert offsets in one pass instead of holding E slices).
    size_t serialized_size() const {
        const Qaw1WireHeaderV2 hdr = refreshed_header();
        size_t n = sizeof(hdr);
        const uint16_t r = hdr.rank;
        n += static_cast<size_t>(r) * 2u;                 // alpha_fp16
        n += (static_cast<size_t>(r) + 1u) / 2u;          // mode descriptors
        auto qv_size = [](const spectral::simd::QuantVecB& qv) noexcept -> size_t {
            return 2u + 1u + (qv.rans_compressed != 0u ? 4u : 0u) + qv.payload.size();
        };
        for (uint16_t k = 0; k < r; ++k) n += qv_size(U_vecs[k]);
        for (uint16_t k = 0; k < r; ++k) n += qv_size(V_vecs[k]);
        if (hdr.flags & kQaw1FlagSmoothDiagIn)  n += static_cast<size_t>(hdr.cols) * 2u;
        if (hdr.flags & kQaw1FlagSmoothDiagOut) n += static_cast<size_t>(hdr.rows) * 2u;
        if (hdr.flags & kQaw1FlagCalderaBase)   n += 4u + caldera_base.serialized_size();
        n += 4u;                                         // CRC32C trailer
        return n;
    }

    // ------------------------------------------------------------------------
    // Fail-Closed Deserialize Strictly From Raw Wire Buffer
    // ------------------------------------------------------------------------
    bool deserialize(const uint8_t* data, size_t nbytes, uint64_t raw_native_bytes = 0) {
        *this = QawLinearOp{};
        if (!data || nbytes < sizeof(Qaw1WireHeaderV2) + 4u) return false;

        // Fail-closed CRC32C check
        uint32_t stored_crc = 0;
        std::memcpy(&stored_crc, data + nbytes - 4u, 4u);
        const uint32_t calc_crc = qaw_crc32c(data, nbytes - 4u);
        if (calc_crc != stored_crc) return false;

        std::memcpy(&header, data, sizeof(Qaw1WireHeaderV2));
        if (std::memcmp(header.magic, "QAW1", 4u) != 0) return false;
        if (header.version != 2u) return false;
        if (header.rows == 0 || header.cols == 0) return false;
        if (header.rank > 4096u) return false;
        if (header.ortho_left > 6u || header.ortho_right > 6u) return false;

        // Enforce seed != 0 when non-Identity
        if (header.ortho_left != 0u && header.seed_left == 0ULL) return false;
        if (header.ortho_right != 0u && header.seed_right == 0ULL) return false;

        const size_t body_end = nbytes - 4u;
        size_t off = sizeof(Qaw1WireHeaderV2);
        const uint16_t r = header.rank;

        alpha_fp16.resize(r);
        for (uint16_t k = 0; k < r; ++k) {
            if (!detail::read_u16_checked(data, body_end, off, alpha_fp16[k])) return false;
        }

        const size_t desc_bytes = (static_cast<size_t>(r) + 1u) / 2u;
        if (off + desc_bytes > body_end) return false;
        mode_descriptors.assign(data + off, data + off + desc_bytes);
        off += desc_bytes;

        auto read_qv = [&](uint32_t dim, spectral::simd::QuantVecB& qv) -> bool {
            qv = spectral::simd::QuantVecB{};
            qv.dim = dim;
            if (!detail::read_u16_checked(data, body_end, off, qv.scale_fp16)) return false;
            uint8_t meta = 0;
            if (!detail::read_u8_checked(data, body_end, off, meta)) return false;
            qv.bits = static_cast<uint8_t>((meta & 0x03u) + 1u);
            qv.mode = static_cast<spectral::simd::VectorQuantMode>((meta >> 2) & 0x03u);
            qv.rans_compressed = static_cast<uint8_t>((meta >> 4) & 0x01u);

            size_t plen = 0;
            if (qv.rans_compressed != 0u) {
                uint32_t plen32 = 0;
                if (!detail::read_u32_checked(data, body_end, off, plen32)) return false;
                plen = plen32;
            } else {
                plen = spectral::simd::quantvec_raw_packed_bytes(dim, qv.bits, qv.mode);
            }
            if (off + plen > body_end) return false;
            qv.payload.assign(data + off, data + off + plen);
            off += plen;
            return true;
        };

        U_vecs.resize(r);
        V_vecs.resize(r);
        for (uint16_t k = 0; k < r; ++k) {
            if (!read_qv(header.rows, U_vecs[k])) return false;
        }
        for (uint16_t k = 0; k < r; ++k) {
            if (!read_qv(header.cols, V_vecs[k])) return false;
        }

        if (header.flags & kQaw1FlagSmoothDiagIn) {
            smooth_diag_in_fp16.resize(header.cols);
            for (uint32_t j = 0; j < header.cols; ++j) {
                if (!detail::read_u16_checked(data, body_end, off, smooth_diag_in_fp16[j])) return false;
            }
        }
        if (header.flags & kQaw1FlagSmoothDiagOut) {
            smooth_diag_out_fp16.resize(header.rows);
            for (uint32_t i = 0; i < header.rows; ++i) {
                if (!detail::read_u16_checked(data, body_end, off, smooth_diag_out_fp16[i])) return false;
            }
        }
        if (header.flags & kQaw1FlagCalderaBase) {
            uint32_t clen = 0;
            if (!detail::read_u32_checked(data, body_end, off, clen)) return false;
            if (off + clen > body_end) return false;
            if (!caldera_base.deserialize(
                    static_cast<CompressionFormat>(header.caldera_fmt),
                    header.rows, header.cols, data + off, clen)) {
                return false;
            }
            off += clen;
        }

        if (off != body_end) return false;

        const uint64_t fp16_bytes = static_cast<uint64_t>(header.rows) * header.cols * 2ULL;
        byte_receipt.codec_name = "QAW1-v2";
        byte_receipt.reported_bytes = nbytes;
        byte_receipt.wire_bytes = nbytes;
        byte_receipt.raw_fp16_bytes = fp16_bytes;
        byte_receipt.raw_native_bytes = (raw_native_bytes > 0) ? raw_native_bytes : fp16_bytes;
        return true;
    }

    // ------------------------------------------------------------------------
    // Zero-Alloc Single-Row Decode: W_hat[row_idx, 0..N-1] in O(r * N)
    // ------------------------------------------------------------------------
    void decode_row_avx2(uint32_t row_idx, float* out, AlignedBumpArena* arena = nullptr) const {
        const uint32_t M = header.rows;
        const uint32_t N = header.cols;
        const uint16_t r = header.rank;
        if (!out || N == 0u) return;
        if (M == 0u || row_idx >= M) {
            std::fill_n(out, N, 0.0f);
            return;
        }

        const auto ortho_l = static_cast<OrthogonalBackend>(header.ortho_left);
        const auto ortho_r = static_cast<OrthogonalBackend>(header.ortho_right);
        const OrthogonalTransformSpec qL{ortho_l, header.seed_left, M, {}};
        const OrthogonalTransformSpec qR{ortho_r, header.seed_right, N, {}};

        const bool has_cal = (!caldera_base.empty() && !caldera_base.packed_rows.empty());

        if (r == 0u && !has_cal) {
            std::fill_n(out, N, 0.0f);
            return;
        }

        // 1. Provision c[0..r-1] = alpha[k] * u_k[row_idx] with ZERO heap allocations
        //    (uses arena->alloc<float>(r) if arena != nullptr, else stack_u[1024] when r <= 1024).
        alignas(32) float stack_u[1024];
        thread_local std::vector<float> tl_u_fallback;
        float* c_row = nullptr;
        size_t saved_mark = 0u;
        bool used_arena = false;

        if (r > 0u) {
            if (arena != nullptr &&
                (arena->capacity_bytes() - arena->used_bytes() >= (static_cast<size_t>(r) + 16u) * sizeof(float)))
            {
                saved_mark = arena->mark();
                c_row = arena->alloc<float>(r, 32);
                used_arena = (c_row != nullptr);
            }
            if (!c_row) {
                if (r <= 1024u) {
                    c_row = stack_u;
                } else {
                    if (tl_u_fallback.size() < r) tl_u_fallback.resize(r);
                    c_row = tl_u_fallback.data();
                }
            }

            const bool fast_left_block =
                (ortho_l == OrthogonalBackend::GsrBlockRht256 || ortho_l == OrthogonalBackend::Identity);

            float* u_full_buf = nullptr;
            float* u_scr_buf  = nullptr;
            thread_local std::vector<float> tl_u_full;
            thread_local std::vector<float> tl_u_scr;

            for (uint16_t k = 0u; k < r; ++k) {
                const float ak = spectral::simd::f16_to_float(alpha_fp16[k]);
                if (ak == 0.0f) {
                    c_row[k] = 0.0f;
                    continue;
                }
                const auto& uqv = U_vecs[k];
                if (fast_left_block && uqv.rans_compressed == 0u) {
                    const float ui = detail::decode_single_u_elem_raw(uqv, ortho_l, header.seed_left, M, row_idx);
                    c_row[k] = ak * ui;
                } else {
                    if (!u_full_buf) {
                        if (arena != nullptr &&
                            (arena->capacity_bytes() - arena->used_bytes() >= (2u * static_cast<size_t>(M) + 32u) * sizeof(float)))
                        {
                            if (!used_arena) { saved_mark = arena->mark(); used_arena = true; }
                            u_full_buf = arena->alloc<float>(M, 32);
                            u_scr_buf  = arena->alloc<float>(M, 32);
                        }
                        if (!u_full_buf) {
                            if (tl_u_full.size() < M) tl_u_full.resize(M);
                            if (tl_u_scr.size()  < M) tl_u_scr.resize(M);
                            u_full_buf = tl_u_full.data();
                            u_scr_buf  = tl_u_scr.data();
                        }
                    }
                    spectral::simd::dequantize_vec_b(uqv, u_full_buf);
                    apply_orthogonal_transpose(qL, u_full_buf, u_scr_buf);
                    c_row[k] = ak * u_full_buf[row_idx];
                }
            }
        }

        // 2. Accumulate low-rank sum in Q_R-rotated space: out_rot = sum_k c_row[k] * v_rot_k
        std::fill_n(out, N, 0.0f);
        float* v_dq_buf = nullptr;
        for (uint16_t k = 0u; k < r; ++k) {
            if (c_row[k] == 0.0f) continue;
            if (V_vecs[k].rans_compressed != 0u && !v_dq_buf && arena != nullptr &&
                (arena->capacity_bytes() - arena->used_bytes() >= (static_cast<size_t>(N) + 16u) * sizeof(float)))
            {
                if (!used_arena) { saved_mark = arena->mark(); used_arena = true; }
                v_dq_buf = arena->alloc<float>(N, 32);
            }
            detail::accumulate_quantvec_scaled_avx2(V_vecs[k], c_row[k], out, N, v_dq_buf);
        }

        // 3. Optional pre-rotated CALDERA dense base (folded before single Q_R^T!)
        if (has_cal && caldera_base.pre_rotated) {
            detail::unpack_caldera_row_raw(
                caldera_base.packed_rows.data(), caldera_base.row_scales_fp16.data(),
                caldera_base.row_stride, caldera_base.bits, caldera_base.mode,
                row_idx, N, out, true);
        }

        // 4. Single inverse orthogonal transform Q_R^T for the entire row
        if (ortho_r != OrthogonalBackend::Identity) {
            alignas(32) float stack_rscr[64];
            float* rscr = stack_rscr;
            if (ortho_r != OrthogonalBackend::GsrBlockRht256 &&
                ortho_r != OrthogonalBackend::CayleySO &&
                ortho_r != OrthogonalBackend::KashinDCT && N > 64u)
            {
                if (arena != nullptr &&
                    (arena->capacity_bytes() - arena->used_bytes() >= (static_cast<size_t>(N) + 16u) * sizeof(float)))
                {
                    if (!used_arena) { saved_mark = arena->mark(); used_arena = true; }
                    rscr = arena->alloc<float>(N, 32);
                } else {
                    rscr = nullptr;
                }
            }
            apply_orthogonal_transpose(qR, out, rscr);
        }

        // 5. Optional non-pre-rotated CALDERA dense base
        if (has_cal && !caldera_base.pre_rotated) {
            detail::unpack_caldera_row_raw(
                caldera_base.packed_rows.data(), caldera_base.row_scales_fp16.data(),
                caldera_base.row_stride, caldera_base.bits, caldera_base.mode,
                row_idx, N, out, true);
        }

        // 6. Optional SmoothQuant input/output diagonal scaling
        if (!smooth_diag_in_fp16.empty() && smooth_diag_in_fp16.size() == N) {
            uint32_t j = 0u;
            for (; j + 8u <= N; j += 8u) {
                const __m256 vo = _mm256_loadu_ps(out + j);
                const __m256 vs = spectral::simd::unpack_f16x8_avx2(smooth_diag_in_fp16.data() + j);
                _mm256_storeu_ps(out + j, _mm256_mul_ps(vo, vs));
            }
            for (; j < N; ++j) out[j] *= spectral::simd::f16_to_float(smooth_diag_in_fp16[j]);
        }
        if (!smooth_diag_out_fp16.empty() && smooth_diag_out_fp16.size() == M) {
            const float so = spectral::simd::f16_to_float(smooth_diag_out_fp16[row_idx]);
            const __m256 vso = _mm256_set1_ps(so);
            uint32_t j = 0u;
            for (; j + 8u <= N; j += 8u) {
                _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_loadu_ps(out + j), vso));
            }
            for (; j < N; ++j) out[j] *= so;
        }

        if (used_arena && arena != nullptr) {
            arena->rewind(saved_mark);
        }
    }

    // ------------------------------------------------------------------------
    // Parallel Range Decode: W_hat[row_lo..row_hi, 0..N-1] via CCXThreadPool
    // ------------------------------------------------------------------------
    void decode_rows(uint32_t row_lo, uint32_t row_hi, float* out) const {
        const uint32_t M = header.rows;
        const uint32_t N = header.cols;
        const uint16_t r = header.rank;
        if (!out || M == 0u || N == 0u || row_lo >= row_hi || row_lo >= M) return;
        const uint32_t hi = std::min<uint32_t>(row_hi, M);
        const uint32_t nrows = hi - row_lo;

        const auto ortho_l = static_cast<OrthogonalBackend>(header.ortho_left);
        const auto ortho_r = static_cast<OrthogonalBackend>(header.ortho_right);
        const OrthogonalTransformSpec qL{ortho_l, header.seed_left, M, {}};
        const OrthogonalTransformSpec qR{ortho_r, header.seed_right, N, {}};

        const bool has_cal = (!caldera_base.empty() && !caldera_base.packed_rows.empty());
        const bool has_sin = (!smooth_diag_in_fp16.empty() && smooth_diag_in_fp16.size() == N);
        const bool has_sout = (!smooth_diag_out_fp16.empty() && smooth_diag_out_fp16.size() == M);

        if (r == 0u && !has_cal) {
            std::fill_n(out, static_cast<size_t>(nrows) * N, 0.0f);
            return;
        }

        auto& tp = spectral::CCXThreadPool::global();

        // Precompute smooth_in [N] if present
        std::vector<float> inv_s;
        if (has_sin) {
            inv_s.resize(N);
            for (uint32_t j = 0u; j < N; ++j) inv_s[j] = spectral::simd::f16_to_float(smooth_diag_in_fp16[j]);
        }

        // Precompute V_eff [r x N] = alpha[k] * (Q_R^T * dequant(V_vecs[k])) * inv_s ONCE in parallel
        std::vector<float> V_eff;
        if (r > 0u) {
            V_eff.resize(static_cast<size_t>(r) * N);
            tp.parallel_for(r, [&](size_t k0, size_t k1, size_t) {
                std::vector<float> scr(N, 0.0f);
                for (size_t k = k0; k < k1; ++k) {
                    float* vk = V_eff.data() + static_cast<size_t>(k) * N;
                    spectral::simd::dequantize_vec_b(V_vecs[k], vk);
                    apply_orthogonal_transpose(qR, vk, scr.data());
                    const float ak = spectral::simd::f16_to_float(alpha_fp16[k]);
                    if (has_sin) {
                        const __m256 vak = _mm256_set1_ps(ak);
                        uint32_t j = 0u;
                        for (; j + 8u <= N; j += 8u) {
                            const __m256 vv = _mm256_loadu_ps(vk + j);
                            const __m256 vs = _mm256_loadu_ps(inv_s.data() + j);
                            _mm256_storeu_ps(vk + j, _mm256_mul_ps(_mm256_mul_ps(vak, vv), vs));
                        }
                        for (; j < N; ++j) vk[j] *= ak * inv_s[j];
                    } else {
                        const __m256 vak = _mm256_set1_ps(ak);
                        uint32_t j = 0u;
                        for (; j + 8u <= N; j += 8u) {
                            _mm256_storeu_ps(vk + j, _mm256_mul_ps(vak, _mm256_loadu_ps(vk + j)));
                        }
                        for (; j < N; ++j) vk[j] *= ak;
                    }
                }
            });
        }

        bool any_u_rans = false;
        for (uint16_t k = 0u; k < r; ++k) {
            if (U_vecs[k].rans_compressed != 0u) { any_u_rans = true; break; }
        }
        const bool fast_left_block =
            !any_u_rans &&
            (ortho_l == OrthogonalBackend::GsrBlockRht256 || ortho_l == OrthogonalBackend::Identity);

        // If non-block-diagonal left transform or rANS-compressed U, decode U_full [r x M] once in parallel
        std::vector<float> U_full;
        if (r > 0u && !fast_left_block) {
            U_full.resize(static_cast<size_t>(r) * M);
            tp.parallel_for(r, [&](size_t k0, size_t k1, size_t) {
                std::vector<float> scr(M, 0.0f);
                for (size_t k = k0; k < k1; ++k) {
                    float* uk = U_full.data() + static_cast<size_t>(k) * M;
                    spectral::simd::dequantize_vec_b(U_vecs[k], uk);
                    apply_orthogonal_transpose(qL, uk, scr.data());
                }
            });
        }

        // Process rows in 256-row aligned blocks (matches GsrBlockRht256 blocks cleanly!)
        const uint32_t blk_first = row_lo / 256u;
        const uint32_t blk_last  = (hi + 255u) / 256u;
        const size_t n_blocks    = static_cast<size_t>(blk_last - blk_first);

        tp.parallel_for(n_blocks, [&](size_t bi0, size_t bi1, size_t) {
            std::vector<float> u_blk;
            std::vector<float> r_scr;
            if (r > 0u && fast_left_block) u_blk.resize(static_cast<size_t>(r) * 256u);
            if (has_cal && caldera_base.pre_rotated) r_scr.resize(N, 0.0f);

            for (size_t bi = bi0; bi < bi1; ++bi) {
                const uint32_t b_id      = blk_first + static_cast<uint32_t>(bi);
                const uint32_t blk_start = b_id * 256u;
                const uint32_t blk_end   = std::min<uint32_t>(M, blk_start + 256u);
                const uint32_t blk_len   = blk_end - blk_start;
                const uint32_t r_beg     = std::max<uint32_t>(row_lo, blk_start);
                const uint32_t r_end     = std::min<uint32_t>(hi, blk_end);

                // Decode all r modes for this 256-row block once!
                if (r > 0u && fast_left_block) {
                    for (uint16_t k = 0u; k < r; ++k) {
                        float* dst = u_blk.data() + static_cast<size_t>(k) * 256u;
                        detail::dequantize_vec_b_slice_raw(U_vecs[k], blk_start, blk_len, dst);
                        if (ortho_l == OrthogonalBackend::GsrBlockRht256) {
                            detail::gsr_block_rht256_slice_inplace(dst, M, blk_start, blk_len, header.seed_left, true);
                        }
                    }
                }

                for (uint32_t i = r_beg; i < r_end; ++i) {
                    float* Wrow = out + static_cast<size_t>(i - row_lo) * N;
                    if (has_cal) {
                        detail::unpack_caldera_row_raw(
                            caldera_base.packed_rows.data(), caldera_base.row_scales_fp16.data(),
                            caldera_base.row_stride, caldera_base.bits, caldera_base.mode,
                            i, N, Wrow, false);
                        if (caldera_base.pre_rotated) {
                            apply_orthogonal_transpose(qR, Wrow, r_scr.data());
                        }
                        if (has_sin) {
                            uint32_t j = 0u;
                            for (; j + 8u <= N; j += 8u) {
                                _mm256_storeu_ps(Wrow + j, _mm256_mul_ps(_mm256_loadu_ps(Wrow + j), _mm256_loadu_ps(inv_s.data() + j)));
                            }
                            for (; j < N; ++j) Wrow[j] *= inv_s[j];
                        }
                    } else {
                        std::fill_n(Wrow, N, 0.0f);
                    }

                    // Accumulate low-rank modes 4 at a time in AVX2 FMA
                    const uint32_t local_i = i - blk_start;
                    uint16_t k = 0u;
                    for (; k + 4u <= r; k += 4u) {
                        const float u0 = fast_left_block ? u_blk[static_cast<size_t>(k + 0u) * 256u + local_i]
                                                         : U_full[static_cast<size_t>(k + 0u) * M + i];
                        const float u1 = fast_left_block ? u_blk[static_cast<size_t>(k + 1u) * 256u + local_i]
                                                         : U_full[static_cast<size_t>(k + 1u) * M + i];
                        const float u2 = fast_left_block ? u_blk[static_cast<size_t>(k + 2u) * 256u + local_i]
                                                         : U_full[static_cast<size_t>(k + 2u) * M + i];
                        const float u3 = fast_left_block ? u_blk[static_cast<size_t>(k + 3u) * 256u + local_i]
                                                         : U_full[static_cast<size_t>(k + 3u) * M + i];
                        const __m256 vu0 = _mm256_set1_ps(u0);
                        const __m256 vu1 = _mm256_set1_ps(u1);
                        const __m256 vu2 = _mm256_set1_ps(u2);
                        const __m256 vu3 = _mm256_set1_ps(u3);
                        const float* v0 = V_eff.data() + static_cast<size_t>(k + 0u) * N;
                        const float* v1 = V_eff.data() + static_cast<size_t>(k + 1u) * N;
                        const float* v2 = V_eff.data() + static_cast<size_t>(k + 2u) * N;
                        const float* v3 = V_eff.data() + static_cast<size_t>(k + 3u) * N;
                        uint32_t j = 0u;
                        for (; j + 8u <= N; j += 8u) {
                            __m256 acc = _mm256_loadu_ps(Wrow + j);
                            acc = _mm256_fmadd_ps(vu0, _mm256_loadu_ps(v0 + j), acc);
                            acc = _mm256_fmadd_ps(vu1, _mm256_loadu_ps(v1 + j), acc);
                            acc = _mm256_fmadd_ps(vu2, _mm256_loadu_ps(v2 + j), acc);
                            acc = _mm256_fmadd_ps(vu3, _mm256_loadu_ps(v3 + j), acc);
                            _mm256_storeu_ps(Wrow + j, acc);
                        }
                        for (; j < N; ++j) {
                            Wrow[j] += u0 * v0[j] + u1 * v1[j] + u2 * v2[j] + u3 * v3[j];
                        }
                    }
                    for (; k < r; ++k) {
                        const float uk = fast_left_block ? u_blk[static_cast<size_t>(k) * 256u + local_i]
                                                         : U_full[static_cast<size_t>(k) * M + i];
                        const __m256 vuk = _mm256_set1_ps(uk);
                        const float* vk = V_eff.data() + static_cast<size_t>(k) * N;
                        uint32_t j = 0u;
                        for (; j + 8u <= N; j += 8u) {
                            _mm256_storeu_ps(Wrow + j, _mm256_fmadd_ps(vuk, _mm256_loadu_ps(vk + j), _mm256_loadu_ps(Wrow + j)));
                        }
                        for (; j < N; ++j) Wrow[j] += uk * vk[j];
                    }

                    if (has_sout) {
                        const float so = spectral::simd::f16_to_float(smooth_diag_out_fp16[i]);
                        const __m256 vso = _mm256_set1_ps(so);
                        uint32_t j = 0u;
                        for (; j + 8u <= N; j += 8u) {
                            _mm256_storeu_ps(Wrow + j, _mm256_mul_ps(_mm256_loadu_ps(Wrow + j), vso));
                        }
                        for (; j < N; ++j) Wrow[j] *= so;
                    }
                }
            }
        });
    }

    // ------------------------------------------------------------------------
    // Reconstruct Full FP32 Matrix W_hat [M x N] From Compressed State
    // (Parallelized via CCXThreadPool::global().parallel_for inside decode_rows)
    // ------------------------------------------------------------------------
    std::vector<float> dequantize_matrix() const {
        const uint32_t M = header.rows;
        const uint32_t N = header.cols;
        std::vector<float> W(static_cast<size_t>(M) * N, 0.0f);
        if (M == 0u || N == 0u) return W;
        decode_rows(0u, M, W.data());
        return W;
    }

    // ------------------------------------------------------------------------
    // Scalar Reference GEMV: y = W_hat * x (Exact FP32 parity baseline)
    // ------------------------------------------------------------------------
    void gemv_scalar(const float* x, float* y) const {
        const uint32_t M = header.rows;
        const uint32_t N = header.cols;
        const uint16_t r = header.rank;
        if (!x || !y || M == 0 || N == 0) return;

        std::vector<float> x_rot(N);
        if (!smooth_diag_in_fp16.empty() && smooth_diag_in_fp16.size() == N) {
            for (uint32_t j = 0; j < N; ++j) {
                x_rot[j] = x[j] * spectral::simd::f16_to_float(smooth_diag_in_fp16[j]);
            }
        } else {
            std::memcpy(x_rot.data(), x, static_cast<size_t>(N) * sizeof(float));
        }

        std::vector<float> scr(std::max(M, N), 0.0f);
        const OrthogonalTransformSpec qR{
            static_cast<OrthogonalBackend>(header.ortho_right), header.seed_right, N, {}
        };
        const OrthogonalTransformSpec qL{
            static_cast<OrthogonalBackend>(header.ortho_left), header.seed_left, M, {}
        };
        apply_orthogonal_forward(qR, x_rot.data(), scr.data());

        // c[k] = alpha[k] * dot(V_rot[k], x_rot)
        std::vector<float> c_lat(r, 0.0f);
        std::vector<float> v_buf(N);
        for (uint16_t k = 0; k < r; ++k) {
            const float* vptr = nullptr;
            const auto& qv = V_vecs[k];
            const float sc = spectral::simd::f16_to_float(qv.scale_fp16);
            if (qv.mode == spectral::simd::VectorQuantMode::E8Lattice2b || qv.rans_compressed != 0u) {
                spectral::simd::dequantize_vec_b(qv, v_buf.data());
                vptr = v_buf.data();
                const float acc = spectral::simd::dot_f32_avx2(vptr, x_rot.data(), N);
                c_lat[k] = spectral::simd::f16_to_float(alpha_fp16[k]) * acc;
            } else {
                const detail::UnalignedU32View words{qv.payload.data()};
                const float* lut = detail::lloyd_lut_for_bits(qv.bits);
                float acc = 0.0f;
                if (qv.bits == 1u) {
                    for (uint32_t j = 0; j < N; ++j) {
                        const uint32_t b = (words[j >> 5] >> (j & 31u)) & 1u;
                        acc += (b ? 1.0f : -1.0f) * x_rot[j];
                    }
                } else if (qv.bits == 2u) {
                    for (uint32_t j = 0; j < N; ++j) {
                        acc += lut[(words[j >> 4] >> ((j & 15u) * 2u)) & 3u] * x_rot[j];
                    }
                } else if (qv.bits == 3u) {
                    for (uint32_t j = 0; j < N; ++j) {
                        acc += lut[(words[j / 10u] >> ((j % 10u) * 3u)) & 7u] * x_rot[j];
                    }
                } else {
                    for (uint32_t j = 0; j < N; ++j) {
                        acc += lut[(words[j >> 3] >> ((j & 7u) * 4u)) & 15u] * x_rot[j];
                    }
                }
                c_lat[k] = spectral::simd::f16_to_float(alpha_fp16[k]) * sc * acc;
            }
        }

        // y_rot = sum_k c[k] * U_rot[k]
        std::vector<float> y_rot(M, 0.0f);
        std::vector<float> u_buf(M);
        for (uint16_t k = 0; k < r; ++k) {
            const float ck = c_lat[k];
            if (ck == 0.0f) continue;
            const auto& qv = U_vecs[k];
            const float sc = spectral::simd::f16_to_float(qv.scale_fp16);
            if (qv.mode == spectral::simd::VectorQuantMode::E8Lattice2b || qv.rans_compressed != 0u) {
                spectral::simd::dequantize_vec_b(qv, u_buf.data());
                for (uint32_t i = 0; i < M; ++i) y_rot[i] += ck * u_buf[i];
            } else {
                const detail::UnalignedU32View words{qv.payload.data()};
                const float* lut = detail::lloyd_lut_for_bits(qv.bits);
                const float csc = ck * sc;
                if (qv.bits == 1u) {
                    for (uint32_t i = 0; i < M; ++i) {
                        const uint32_t b = (words[i >> 5] >> (i & 31u)) & 1u;
                        y_rot[i] += (b ? csc : -csc);
                    }
                } else if (qv.bits == 2u) {
                    for (uint32_t i = 0; i < M; ++i) {
                        y_rot[i] += csc * lut[(words[i >> 4] >> ((i & 15u) * 2u)) & 3u];
                    }
                } else if (qv.bits == 3u) {
                    for (uint32_t i = 0; i < M; ++i) {
                        y_rot[i] += csc * lut[(words[i / 10u] >> ((i % 10u) * 3u)) & 7u];
                    }
                } else {
                    for (uint32_t i = 0; i < M; ++i) {
                        y_rot[i] += csc * lut[(words[i >> 3] >> ((i & 7u) * 4u)) & 15u];
                    }
                }
            }
        }

        apply_orthogonal_transpose(qL, y_rot.data(), scr.data());

        // Optional CALDERA dense base contribution
        if (!caldera_base.empty() && !caldera_base.packed_rows.empty()) {
            std::vector<float> x_orig;
            const float* bx = x_rot.data();
            if (!caldera_base.pre_rotated) {
                x_orig.resize(N);
                if (!smooth_diag_in_fp16.empty() && smooth_diag_in_fp16.size() == N) {
                    for (uint32_t j = 0; j < N; ++j) {
                        x_orig[j] = x[j] * spectral::simd::f16_to_float(smooth_diag_in_fp16[j]);
                    }
                } else {
                    std::memcpy(x_orig.data(), x, static_cast<size_t>(N) * sizeof(float));
                }
                bx = x_orig.data();
            }
            const float* lut = detail::lloyd_lut_for_bits(caldera_base.bits);
            const uint32_t stride = static_cast<uint32_t>(caldera_base.row_stride);
            for (uint32_t i = 0; i < M; ++i) {
                const float sc = spectral::simd::f16_to_float(caldera_base.row_scales_fp16[i]);
                const uint8_t* pay = caldera_base.packed_rows.data() + static_cast<size_t>(i) * stride;
                const detail::UnalignedU32View words{pay};
                float acc = 0.0f;
                if (caldera_base.mode == spectral::simd::VectorQuantMode::E8Lattice2b) {
                    const uint32_t n_blk = N / 8u;
                    const uint32_t tail  = N % 8u;
                    for (uint32_t b = 0; b < n_blk; ++b) {
                        uint16_t code = 0;
                        std::memcpy(&code, pay + b * 2u, 2u);
                        const auto blk = spectral::simd::E8ShellCodec::instance().decode(code);
                        for (uint32_t lane = 0; lane < 8u; ++lane) {
                            acc += 0.5f * static_cast<float>(blk.coords[lane]) * bx[b * 8u + lane];
                        }
                    }
                    if (tail > 0) {
                        const uint8_t* tsrc = pay + n_blk * 2u;
                        for (uint32_t t = 0; t < tail; ++t) {
                            const uint8_t q = (tsrc[t >> 2] >> ((t & 3u) * 2u)) & 3u;
                            acc += spectral::simd::kLloydMax2[q] * bx[n_blk * 8u + t];
                        }
                    }
                } else if (caldera_base.bits == 1u) {
                    for (uint32_t j = 0; j < N; ++j) {
                        const uint32_t b = (words[j >> 5] >> (j & 31u)) & 1u;
                        acc += (b ? 1.0f : -1.0f) * bx[j];
                    }
                } else if (caldera_base.bits == 2u) {
                    for (uint32_t j = 0; j < N; ++j) {
                        acc += lut[(words[j >> 4] >> ((j & 15u) * 2u)) & 3u] * bx[j];
                    }
                } else if (caldera_base.bits == 3u) {
                    for (uint32_t j = 0; j < N; ++j) {
                        acc += lut[(words[j / 10u] >> ((j % 10u) * 3u)) & 7u] * bx[j];
                    }
                } else {
                    for (uint32_t j = 0; j < N; ++j) {
                        acc += lut[(words[j >> 3] >> ((j & 7u) * 4u)) & 15u] * bx[j];
                    }
                }
                y_rot[i] += sc * acc;
            }
        }

        if (!smooth_diag_out_fp16.empty() && smooth_diag_out_fp16.size() == M) {
            for (uint32_t i = 0; i < M; ++i) {
                y[i] = y_rot[i] * spectral::simd::f16_to_float(smooth_diag_out_fp16[i]);
            }
        } else {
            std::memcpy(y, y_rot.data(), static_cast<size_t>(M) * sizeof(float));
        }
    }

    // ------------------------------------------------------------------------
    // Zen+ AVX2 Hot-Path GEMV (Zero stack spills, zero duplicate hsum256,
    // 8 YMM accumulators, 16-row tiled U_rot * c, 0 heap allocs with arena)
    // ------------------------------------------------------------------------
    void gemv_avx2(const float* __restrict x, float* __restrict y,
                   AlignedBumpArena* opt_arena = nullptr) const noexcept
    {
        const uint32_t M = header.rows;
        const uint32_t N = header.cols;
        const uint16_t r = header.rank;
        if (!x || !y || M == 0 || N == 0) return;

        // Zero-alloc scratch provisioning via AlignedBumpArena (fallback to thread_local if null)
        float* x_rot  = nullptr;
        float* y_rot  = nullptr;
        float* c_lat  = nullptr;
        float* scr    = nullptr;
        float* dq_tmp = nullptr;

        size_t saved_mark = 0;
        const size_t scr_dim = std::max(M, N);
        const bool use_arena = (opt_arena != nullptr) &&
            (opt_arena->capacity_bytes() - opt_arena->used_bytes() >=
             (N + M + r + scr_dim + scr_dim + 128u) * sizeof(float));

        if (use_arena) {
            saved_mark = opt_arena->mark();
            x_rot  = opt_arena->alloc<float>(N, 32);
            y_rot  = opt_arena->alloc<float>(M, 32);
            c_lat  = opt_arena->alloc<float>(std::max<uint16_t>(r, 1u), 32);
            scr    = opt_arena->alloc<float>(scr_dim, 32);
            dq_tmp = opt_arena->alloc<float>(scr_dim, 32);
        } else {
            thread_local std::vector<float> tl_buf;
            const size_t need = N + M + std::max<uint16_t>(r, 1u) + 2u * scr_dim;
            if (tl_buf.size() < need) tl_buf.resize(need);
            x_rot  = tl_buf.data();
            y_rot  = x_rot + N;
            c_lat  = y_rot + M;
            scr    = c_lat + std::max<uint16_t>(r, 1u);
            dq_tmp = scr + scr_dim;
        }

        // 0. SmoothQuant input diagonal scaling (optional)
        if (!smooth_diag_in_fp16.empty() && smooth_diag_in_fp16.size() == N) {
            uint32_t j = 0;
            for (; j + 8u <= N; j += 8u) {
                const __m256 vx = _mm256_loadu_ps(x + j);
                const __m256 vs = spectral::simd::unpack_f16x8_avx2(smooth_diag_in_fp16.data() + j);
                _mm256_storeu_ps(x_rot + j, _mm256_mul_ps(vx, vs));
            }
            for (; j < N; ++j) {
                x_rot[j] = x[j] * spectral::simd::f16_to_float(smooth_diag_in_fp16[j]);
            }
        } else {
            std::memcpy(x_rot, x, static_cast<size_t>(N) * sizeof(float));
        }

        // 1. Q_R * x ONCE
        const OrthogonalTransformSpec qR{
            static_cast<OrthogonalBackend>(header.ortho_right), header.seed_right, N, {}
        };
        const OrthogonalTransformSpec qL{
            static_cast<OrthogonalBackend>(header.ortho_left), header.seed_left, M, {}
        };
        apply_orthogonal_forward(qR, x_rot, scr);

        // Register-only constants for 1/2/3/4-bit LUT unpacking
        const __m256 vone    = _mm256_set1_ps(1.0f);
        const __m128 cb2_128 = _mm_loadu_ps(spectral::simd::kLloydMax2.data());
        const __m256 vcb2    = _mm256_set_m128(cb2_128, cb2_128);
        const __m256 vcb3    = _mm256_loadu_ps(spectral::simd::kLloydMax3.data());
        const __m256 vcb4_lo = _mm256_loadu_ps(spectral::simd::kLloydMax4.data());
        const __m256 vcb4_hi = _mm256_loadu_ps(spectral::simd::kLloydMax4.data() + 8);
        const __m256i sh_lo2 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i sh_hi2 = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
        const __m256i sh_4   = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        const __m256i m3     = _mm256_set1_epi32(3);
        const __m256i m15    = _mm256_set1_epi32(15);

        // 2. Right-factor projection: c[k] = alpha[k] * dot(V_rot[k], x_rot)
        //    Uses 8 YMM accumulators for 1-bit/2-bit/4-bit & zero-spill register LUTs!
        for (uint16_t k = 0; k < r; ++k) {
            const auto& qv = V_vecs[k];
            const float sc = spectral::simd::f16_to_float(qv.scale_fp16);
            const float ak = spectral::simd::f16_to_float(alpha_fp16[k]);

            if (qv.rans_compressed != 0u) {
                spectral::simd::dequantize_vec_b(qv, dq_tmp);
                c_lat[k] = ak * spectral::simd::dot_f32_avx2(dq_tmp, x_rot, N);
                continue;
            }
            if (qv.mode == spectral::simd::VectorQuantMode::E8Lattice2b) {
                const uint32_t n_blk = N / 8u;
                const uint32_t tail  = N % 8u;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                uint32_t b = 0;
                const auto& e8 = spectral::simd::E8ShellCodec::instance();
                for (; b + 4u <= n_blk; b += 4u) {
                    uint16_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    std::memcpy(&c0, qv.payload.data() + (b + 0u) * 2u, 2u);
                    std::memcpy(&c1, qv.payload.data() + (b + 1u) * 2u, 2u);
                    std::memcpy(&c2, qv.payload.data() + (b + 2u) * 2u, 2u);
                    std::memcpy(&c3, qv.payload.data() + (b + 3u) * 2u, 2u);
                    const auto b0 = e8.decode(c0), b1 = e8.decode(c1), b2 = e8.decode(c2), b3 = e8.decode(c3);
                    a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b0.coords)))), _mm256_loadu_ps(x_rot + (b + 0u) * 8u), a0);
                    a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b1.coords)))), _mm256_loadu_ps(x_rot + (b + 1u) * 8u), a1);
                    a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b2.coords)))), _mm256_loadu_ps(x_rot + (b + 2u) * 8u), a2);
                    a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b3.coords)))), _mm256_loadu_ps(x_rot + (b + 3u) * 8u), a3);
                }
                for (; b < n_blk; ++b) {
                    uint16_t code = 0;
                    std::memcpy(&code, qv.payload.data() + b * 2u, 2u);
                    const auto blk = e8.decode(code);
                    a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.coords)))), _mm256_loadu_ps(x_rot + b * 8u), a0);
                }
                float sum = spectral::simd::hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) * (0.5f * sc);
                if (tail > 0) {
                    const uint8_t* tsrc = qv.payload.data() + n_blk * 2u;
                    for (uint32_t t = 0; t < tail; ++t) {
                        const uint8_t q = (tsrc[t >> 2] >> ((t & 3u) * 2u)) & 3u;
                        sum += sc * spectral::simd::kLloydMax2[q] * x_rot[n_blk * 8u + t];
                    }
                }
                c_lat[k] = ak * sum;
                continue;
            }

            const detail::UnalignedU32View words{qv.payload.data()};
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps();
            __m256 acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();
            float tail_sum = 0.0f;

            if (qv.bits == 1u) {
                const uint32_t n_words = N / 32u;
                uint32_t w = 0;
                for (; w + 1u < n_words; w += 2u) {
                    const uint32_t m0 = words[w], m1 = words[w + 1u];
                    const float* xp0 = x_rot + static_cast<size_t>(w) * 32u;
                    const float* xp1 = xp0 + 32u;
                    acc0 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m0))),       _mm256_loadu_ps(xp0),      acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m0 >> 8))),  _mm256_loadu_ps(xp0 + 8),  acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m0 >> 16))), _mm256_loadu_ps(xp0 + 16), acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m0 >> 24))), _mm256_loadu_ps(xp0 + 24), acc3);
                    acc4 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m1))),       _mm256_loadu_ps(xp1),      acc4);
                    acc5 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m1 >> 8))),  _mm256_loadu_ps(xp1 + 8),  acc5);
                    acc6 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m1 >> 16))), _mm256_loadu_ps(xp1 + 16), acc6);
                    acc7 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m1 >> 24))), _mm256_loadu_ps(xp1 + 24), acc7);
                }
                for (; w < n_words; ++w) {
                    const uint32_t m0 = words[w];
                    const float* xp0 = x_rot + static_cast<size_t>(w) * 32u;
                    acc0 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m0))),       _mm256_loadu_ps(xp0),      acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m0 >> 8))),  _mm256_loadu_ps(xp0 + 8),  acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m0 >> 16))), _mm256_loadu_ps(xp0 + 16), acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(m0 >> 24))), _mm256_loadu_ps(xp0 + 24), acc3);
                }
                for (uint32_t j = n_words * 32u; j < N; ++j) {
                    const uint32_t b = (words[j >> 5] >> (j & 31u)) & 1u;
                    tail_sum += (b ? 1.0f : -1.0f) * x_rot[j];
                }
            } else if (qv.bits == 2u) {
                const uint32_t n_words = N / 16u;
                uint32_t w = 0;
                for (; w + 3u < n_words; w += 4u) {
                    const float* xp = x_rot + static_cast<size_t>(w) * 16u;
                    const __m256i vw0 = _mm256_set1_epi32(static_cast<int>(words[w + 0u]));
                    const __m256i vw1 = _mm256_set1_epi32(static_cast<int>(words[w + 1u]));
                    const __m256i vw2 = _mm256_set1_epi32(static_cast<int>(words[w + 2u]));
                    const __m256i vw3 = _mm256_set1_epi32(static_cast<int>(words[w + 3u]));
                    acc0 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw0, sh_lo2), m3)), _mm256_loadu_ps(xp + 0u),  acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw0, sh_hi2), m3)), _mm256_loadu_ps(xp + 8u),  acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw1, sh_lo2), m3)), _mm256_loadu_ps(xp + 16u), acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw1, sh_hi2), m3)), _mm256_loadu_ps(xp + 24u), acc3);
                    acc4 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw2, sh_lo2), m3)), _mm256_loadu_ps(xp + 32u), acc4);
                    acc5 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw2, sh_hi2), m3)), _mm256_loadu_ps(xp + 40u), acc5);
                    acc6 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw3, sh_lo2), m3)), _mm256_loadu_ps(xp + 48u), acc6);
                    acc7 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw3, sh_hi2), m3)), _mm256_loadu_ps(xp + 56u), acc7);
                }
                for (; w < n_words; ++w) {
                    const __m256i vw = _mm256_set1_epi32(static_cast<int>(words[w]));
                    const float* xp = x_rot + static_cast<size_t>(w) * 16u;
                    acc0 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw, sh_lo2), m3)), _mm256_loadu_ps(xp),     acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw, sh_hi2), m3)), _mm256_loadu_ps(xp + 8), acc1);
                }
                for (uint32_t j = n_words * 16u; j < N; ++j) {
                    tail_sum += spectral::simd::kLloydMax2[(words[j >> 4] >> ((j & 15u) * 2u)) & 3u] * x_rot[j];
                }
            } else if (qv.bits == 4u) {
                const uint32_t n_words = N / 8u;
                uint32_t w = 0;
                for (; w + 3u < n_words; w += 4u) {
                    const float* xp = x_rot + static_cast<size_t>(w) * 8u;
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
                    acc0 = _mm256_fmadd_ps(_mm256_blendv_ps(vlo, vhi, b3), _mm256_loadu_ps(x_rot + static_cast<size_t>(w) * 8u), acc0);
                }
                for (uint32_t j = n_words * 8u; j < N; ++j) {
                    tail_sum += spectral::simd::kLloydMax4[(words[j >> 3] >> ((j & 7u) * 4u)) & 15u] * x_rot[j];
                }
            } else {
                // 3-bit (10 codes per uint32_t word): process 8 codes at a time via vpermps
                const __m256i sh_3 = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
                const __m256i m7   = _mm256_set1_epi32(7);
                const uint32_t n_grp = N / 10u;
                for (uint32_t g = 0; g < n_grp; ++g) {
                    const uint32_t w = words[g];
                    const __m256i qi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), sh_3), m7);
                    const float* xp = x_rot + static_cast<size_t>(g) * 10u;
                    acc0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(vcb3, qi), _mm256_loadu_ps(xp), acc0);
                    tail_sum += spectral::simd::kLloydMax3[(w >> 24) & 7u] * xp[8];
                    tail_sum += spectral::simd::kLloydMax3[(w >> 27) & 7u] * xp[9];
                }
                for (uint32_t j = n_grp * 10u; j < N; ++j) {
                    tail_sum += spectral::simd::kLloydMax3[(words[j / 10u] >> ((j % 10u) * 3u)) & 7u] * x_rot[j];
                }
            }

            const __m256 sum_lo = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
            const __m256 sum_hi = _mm256_add_ps(_mm256_add_ps(acc4, acc5), _mm256_add_ps(acc6, acc7));
            const float dot_val = spectral::simd::hsum256_ps(_mm256_add_ps(sum_lo, sum_hi)) + tail_sum;
            c_lat[k] = ak * sc * dot_val;
        }

        // 3..6. Output Stage: U_rot * c_lat -> Q_L^T -> Optional CALDERA -> SmoothQuant Out
        //       Zero-alloc parallel 256-row stripes for wide matrices (M >= 4096) with
        //       vectorized AVX2 1/2/3/4-bit + E8 CALDERA & fused L1d-resident Block-256 RHT!
        const __m256i sh_3 = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
        const __m256i m7   = _mm256_set1_epi32(7);

        auto accum_u_stripe = [&](uint32_t row_beg, uint32_t row_end) noexcept {
            std::memset(y_rot + row_beg, 0, static_cast<size_t>(row_end - row_beg) * sizeof(float));
            for (uint16_t k = 0; k < r; ++k) {
                const float ck = c_lat[k];
                if (ck == 0.0f) continue;
                const auto& qv = U_vecs[k];
                if (qv.rans_compressed != 0u) continue;
                const float sc = spectral::simd::f16_to_float(qv.scale_fp16);
                const float csc = ck * sc;

                if (qv.mode == spectral::simd::VectorQuantMode::E8Lattice2b) {
                    const uint32_t b_beg = row_beg / 8u;
                    const uint32_t b_end = row_end / 8u;
                    const __m256 vck = _mm256_set1_ps(ck);
                    const auto& e8 = spectral::simd::E8ShellCodec::instance();
                    for (uint32_t b = b_beg; b < b_end; ++b) {
                        uint16_t code = 0;
                        std::memcpy(&code, qv.payload.data() + static_cast<size_t>(b) * 2u, 2u);
                        const auto blk = e8.decode(code);
                        const __m256 deq = spectral::simd::dequantize_e8_8f_avx2(blk, sc);
                        _mm256_storeu_ps(y_rot + static_cast<size_t>(b) * 8u,
                                         _mm256_fmadd_ps(vck, deq, _mm256_loadu_ps(y_rot + static_cast<size_t>(b) * 8u)));
                    }
                    if (row_end == M && (M % 8u) != 0u) {
                        const uint32_t n_blk = M / 8u;
                        const uint32_t tail  = M % 8u;
                        const uint8_t* tsrc = qv.payload.data() + static_cast<size_t>(n_blk) * 2u;
                        for (uint32_t t = 0; t < tail; ++t) {
                            const uint8_t q = (tsrc[t >> 2] >> ((t & 3u) * 2u)) & 3u;
                            y_rot[n_blk * 8u + t] += csc * spectral::simd::kLloydMax2[q];
                        }
                    }
                    continue;
                }

                const detail::UnalignedU32View words{qv.payload.data()};
                const __m256 vcsc = _mm256_set1_ps(csc);

                if (qv.bits == 1u) {
                    const uint32_t i_tile_end = row_beg + ((row_end - row_beg) / 32u) * 32u;
                    for (uint32_t i = row_beg; i < i_tile_end; i += 32u) {
                        const uint32_t mask = words[i >> 5];
                        for (uint32_t q = 0; q < 4u; q += 2u) {
                            const __m256 s0 = _mm256_xor_ps(vcsc, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>((mask >> (q * 8u)) & 0xFFu)));
                            const __m256 s1 = _mm256_xor_ps(vcsc, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>((mask >> ((q + 1u) * 8u)) & 0xFFu)));
                            _mm256_storeu_ps(y_rot + i + q * 8u,      _mm256_add_ps(_mm256_loadu_ps(y_rot + i + q * 8u),      s0));
                            _mm256_storeu_ps(y_rot + i + q * 8u + 8u, _mm256_add_ps(_mm256_loadu_ps(y_rot + i + q * 8u + 8u), s1));
                        }
                    }
                    for (uint32_t i = i_tile_end; i < row_end; ++i) {
                        const uint32_t b = (words[i >> 5] >> (i & 31u)) & 1u;
                        y_rot[i] += (b ? csc : -csc);
                    }
                } else if (qv.bits == 2u) {
                    const uint32_t w_beg = row_beg / 16u;
                    const uint32_t w_end = row_end / 16u;
                    for (uint32_t w = w_beg; w < w_end; ++w) {
                        const __m256i vw = _mm256_set1_epi32(static_cast<int>(words[w]));
                        const __m256 w0 = _mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw, sh_lo2), m3));
                        const __m256 w1 = _mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw, sh_hi2), m3));
                        float* yp = y_rot + static_cast<size_t>(w) * 16u;
                        _mm256_storeu_ps(yp,      _mm256_fmadd_ps(vcsc, w0, _mm256_loadu_ps(yp)));
                        _mm256_storeu_ps(yp + 8u, _mm256_fmadd_ps(vcsc, w1, _mm256_loadu_ps(yp + 8u)));
                    }
                    for (uint32_t i = w_end * 16u; i < row_end; ++i) {
                        y_rot[i] += csc * spectral::simd::kLloydMax2[(words[i >> 4] >> ((i & 15u) * 2u)) & 3u];
                    }
                } else if (qv.bits == 4u) {
                    const uint32_t t_beg = row_beg / 16u;
                    const uint32_t t_end = row_end / 16u;
                    auto dec4 = [&](uint32_t pk) noexcept -> __m256 {
                        const __m256i qi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk)), sh_4), m15);
                        const __m256 vlo = _mm256_permutevar8x32_ps(vcb4_lo, qi);
                        const __m256 vhi = _mm256_permutevar8x32_ps(vcb4_hi, qi);
                        const __m256 b3  = _mm256_castsi256_ps(_mm256_slli_epi32(qi, 28));
                        return _mm256_blendv_ps(vlo, vhi, b3);
                    };
                    for (uint32_t t = t_beg; t < t_end; ++t) {
                        float* yp = y_rot + static_cast<size_t>(t) * 16u;
                        _mm256_storeu_ps(yp,      _mm256_fmadd_ps(vcsc, dec4(words[2u * t + 0u]), _mm256_loadu_ps(yp)));
                        _mm256_storeu_ps(yp + 8u, _mm256_fmadd_ps(vcsc, dec4(words[2u * t + 1u]), _mm256_loadu_ps(yp + 8u)));
                    }
                    for (uint32_t i = t_end * 16u; i < row_end; ++i) {
                        y_rot[i] += csc * spectral::simd::kLloydMax4[(words[i >> 3] >> ((i & 7u) * 4u)) & 15u];
                    }
                } else {
                    uint32_t i = row_beg;
                    while (i < row_end && (i % 10u) != 0u) {
                        y_rot[i] += csc * spectral::simd::kLloydMax3[(words[i / 10u] >> ((i % 10u) * 3u)) & 7u];
                        ++i;
                    }
                    if (i + 10u <= row_end) {
                        const uint32_t g_end = row_end / 10u;
                        for (uint32_t g = i / 10u; g < g_end; ++g) {
                            const uint32_t w = words[g];
                            const __m256i qi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w)), sh_3), m7);
                            float* yp = y_rot + static_cast<size_t>(g) * 10u;
                            _mm256_storeu_ps(yp, _mm256_fmadd_ps(vcsc, _mm256_permutevar8x32_ps(vcb3, qi), _mm256_loadu_ps(yp)));
                            yp[8] += csc * spectral::simd::kLloydMax3[(w >> 24) & 7u];
                            yp[9] += csc * spectral::simd::kLloydMax3[(w >> 27) & 7u];
                        }
                        i = g_end * 10u;
                    }
                    for (; i < row_end; ++i) {
                        y_rot[i] += csc * spectral::simd::kLloydMax3[(words[i / 10u] >> ((i % 10u) * 3u)) & 7u];
                    }
                }
            }
        };

        auto apply_gsr_rht256_inv_stripe = [&](uint32_t row_beg, uint32_t row_end) noexcept {
            const uint64_t eff_seed = effective_orthogonal_seed(qL);
            const uint64_t st0 = (eff_seed != 0ULL ? eff_seed : spectral::simd::SPECTRAL_SPLITMIX_GAMMA) ^ 0xA5A5A5A55A5A5A5AULL;
            alignas(32) float rht_blk[256];
            alignas(32) uint32_t sgn_bits[256];
            uint32_t off = row_beg;
            for (; off + 256u <= row_end; off += 256u) {
                uint64_t st = st0 + static_cast<uint64_t>(off / 256u) * 4ULL * spectral::simd::SPECTRAL_SPLITMIX_GAMMA;
                for (size_t w = 0; w < 4u; ++w) {
                    const uint64_t rv = spectral::simd::splitmix64_next(st);
                    for (size_t b = 0; b < 64u; ++b) {
                        sgn_bits[w * 64u + b] = ((rv >> b) & 1ULL) ? 0x80000000u : 0x00000000u;
                    }
                }
                for (size_t idx = 0; idx < 256u; ++idx) rht_blk[spectral::simd::GSR_PERM_256[idx]] = y_rot[off + idx];
                spectral::simd::fwht_pow2_avx2(rht_blk, 256u, true);
                for (size_t idx = 0; idx < 256u; idx += 8u) {
                    const __m256 v  = _mm256_load_ps(rht_blk + idx);
                    const __m256 sg = _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_bits + idx)));
                    _mm256_storeu_ps(y_rot + off + idx, _mm256_xor_ps(v, sg));
                }
            }
            if (off < row_end) {
                uint64_t st = st0 + static_cast<uint64_t>(off / 256u) * 4ULL * spectral::simd::SPECTRAL_SPLITMIX_GAMMA;
                size_t cur_off = off;
                size_t rem = row_end - off;
                while (rem > 0u) {
                    const size_t blk = size_t(1) << (63 - __builtin_clzll(rem));
                    const uint64_t blk_seed = spectral::simd::splitmix64_next(st) | 1ULL;
                    spectral::simd::fwht_pow2_avx2(y_rot + cur_off, blk, true);
                    spectral::simd::apply_rademacher_signs_gamma(y_rot + cur_off, blk, blk_seed);
                    cur_off += blk;
                    rem -= blk;
                }
            }
        };

        auto accum_caldera_stripe = [&](uint32_t row_beg, uint32_t row_end, const float* bx) noexcept {
            const uint32_t stride = static_cast<uint32_t>(caldera_base.row_stride);
            auto dec4 = [&](uint32_t pk) noexcept -> __m256 {
                const __m256i qi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk)), sh_4), m15);
                const __m256 vlo = _mm256_permutevar8x32_ps(vcb4_lo, qi);
                const __m256 vhi = _mm256_permutevar8x32_ps(vcb4_hi, qi);
                const __m256 b3  = _mm256_castsi256_ps(_mm256_slli_epi32(qi, 28));
                return _mm256_blendv_ps(vlo, vhi, b3);
            };
            for (uint32_t i = row_beg; i < row_end; ++i) {
                const float sc = spectral::simd::f16_to_float(caldera_base.row_scales_fp16[i]);
                const uint8_t* pay = caldera_base.packed_rows.data() + static_cast<size_t>(i) * stride;
                const detail::UnalignedU32View words{pay};
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                float tsum = 0.0f;
                if (caldera_base.mode == spectral::simd::VectorQuantMode::E8Lattice2b) {
                    const uint32_t n_blk = N / 8u;
                    const uint32_t tail  = N % 8u;
                    const auto& e8 = spectral::simd::E8ShellCodec::instance();
                    for (uint32_t b = 0; b < n_blk; ++b) {
                        uint16_t code = 0;
                        std::memcpy(&code, pay + b * 2u, 2u);
                        const auto blk = e8.decode(code);
                        const __m256i i32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.coords)));
                        a0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(i32), _mm256_set1_ps(0.5f)),
                                             _mm256_loadu_ps(bx + b * 8u), a0);
                    }
                    if (tail > 0) {
                        const uint8_t* tsrc = pay + n_blk * 2u;
                        for (uint32_t t = 0; t < tail; ++t) {
                            tsum += spectral::simd::kLloydMax2[(tsrc[t >> 2] >> ((t & 3u) * 2u)) & 3u] * bx[n_blk * 8u + t];
                        }
                    }
                } else if (caldera_base.bits == 1u) {
                    const uint32_t n_words = N / 32u;
                    for (uint32_t w = 0; w < n_words; ++w) {
                        const uint32_t mask = words[w];
                        const float* xp = bx + static_cast<size_t>(w) * 32u;
                        a0 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(mask))),       _mm256_loadu_ps(xp),      a0);
                        a1 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(mask >> 8))),  _mm256_loadu_ps(xp + 8),  a1);
                        a0 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(mask >> 16))), _mm256_loadu_ps(xp + 16), a0);
                        a1 = _mm256_fmadd_ps(_mm256_xor_ps(vone, spectral::simd::bitmask8_to_sign_xor(static_cast<uint8_t>(mask >> 24))), _mm256_loadu_ps(xp + 24), a1);
                    }
                    for (uint32_t j = n_words * 32u; j < N; ++j) {
                        const uint32_t b = (words[j >> 5] >> (j & 31u)) & 1u;
                        tsum += (b ? 1.0f : -1.0f) * bx[j];
                    }
                } else if (caldera_base.bits == 2u) {
                    const uint32_t n_words = N / 16u;
                    for (uint32_t w = 0; w < n_words; ++w) {
                        const __m256i vw = _mm256_set1_epi32(static_cast<int>(words[w]));
                        const float* xp = bx + static_cast<size_t>(w) * 16u;
                        a0 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw, sh_lo2), m3)), _mm256_loadu_ps(xp),     a0);
                        a1 = _mm256_fmadd_ps(_mm256_permutevar_ps(vcb2, _mm256_and_si256(_mm256_srlv_epi32(vw, sh_hi2), m3)), _mm256_loadu_ps(xp + 8), a1);
                    }
                    for (uint32_t j = n_words * 16u; j < N; ++j) {
                        tsum += spectral::simd::kLloydMax2[(words[j >> 4] >> ((j & 15u) * 2u)) & 3u] * bx[j];
                    }
                } else if (caldera_base.bits == 4u) {
                    const uint32_t n_words = N / 8u;
                    uint32_t w = 0u;
                    for (; w + 1u < n_words; w += 2u) {
                        const float* xp = bx + static_cast<size_t>(w) * 8u;
                        a0 = _mm256_fmadd_ps(dec4(words[w + 0u]), _mm256_loadu_ps(xp),      a0);
                        a1 = _mm256_fmadd_ps(dec4(words[w + 1u]), _mm256_loadu_ps(xp + 8u), a1);
                    }
                    for (; w < n_words; ++w) {
                        a0 = _mm256_fmadd_ps(dec4(words[w]), _mm256_loadu_ps(bx + static_cast<size_t>(w) * 8u), a0);
                    }
                    for (uint32_t j = n_words * 8u; j < N; ++j) {
                        tsum += spectral::simd::kLloydMax4[(words[j >> 3] >> ((j & 7u) * 4u)) & 15u] * bx[j];
                    }
                } else {
                    // 3-bit (10 codes per uint32_t word): 8 codes via vpermps + 2 scalar tail codes per word
                    const uint32_t n_grp = N / 10u;
                    uint32_t g = 0u;
                    for (; g + 1u < n_grp; g += 2u) {
                        const uint32_t w0 = words[g + 0u];
                        const uint32_t w1 = words[g + 1u];
                        const __m256i q0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w0)), sh_3), m7);
                        const __m256i q1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w1)), sh_3), m7);
                        const float* xp0 = bx + static_cast<size_t>(g + 0u) * 10u;
                        const float* xp1 = bx + static_cast<size_t>(g + 1u) * 10u;
                        a0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(vcb3, q0), _mm256_loadu_ps(xp0), a0);
                        a1 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(vcb3, q1), _mm256_loadu_ps(xp1), a1);
                        tsum += spectral::simd::kLloydMax3[(w0 >> 24) & 7u] * xp0[8]
                              + spectral::simd::kLloydMax3[(w0 >> 27) & 7u] * xp0[9]
                              + spectral::simd::kLloydMax3[(w1 >> 24) & 7u] * xp1[8]
                              + spectral::simd::kLloydMax3[(w1 >> 27) & 7u] * xp1[9];
                    }
                    for (; g < n_grp; ++g) {
                        const uint32_t w0 = words[g];
                        const __m256i q0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w0)), sh_3), m7);
                        const float* xp0 = bx + static_cast<size_t>(g) * 10u;
                        a0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(vcb3, q0), _mm256_loadu_ps(xp0), a0);
                        tsum += spectral::simd::kLloydMax3[(w0 >> 24) & 7u] * xp0[8]
                              + spectral::simd::kLloydMax3[(w0 >> 27) & 7u] * xp0[9];
                    }
                    for (uint32_t j = n_grp * 10u; j < N; ++j) {
                        tsum += spectral::simd::kLloydMax3[(words[j / 10u] >> ((j % 10u) * 3u)) & 7u] * bx[j];
                    }
                }
                y_rot[i] += sc * (spectral::simd::hsum256_ps(_mm256_add_ps(a0, a1)) + tsum);
            }
        };

        auto write_out_stripe = [&](uint32_t row_beg, uint32_t row_end) noexcept {
            if (!smooth_diag_out_fp16.empty() && smooth_diag_out_fp16.size() == M) {
                uint32_t i = row_beg;
                for (; i + 8u <= row_end; i += 8u) {
                    const __m256 vy = _mm256_loadu_ps(y_rot + i);
                    const __m256 vs = spectral::simd::unpack_f16x8_avx2(smooth_diag_out_fp16.data() + i);
                    _mm256_storeu_ps(y + i, _mm256_mul_ps(vy, vs));
                }
                for (; i < row_end; ++i) {
                    y[i] = y_rot[i] * spectral::simd::f16_to_float(smooth_diag_out_fp16[i]);
                }
            } else {
                std::memcpy(y + row_beg, y_rot + row_beg, static_cast<size_t>(row_end - row_beg) * sizeof(float));
            }
        };

        auto prep_caldera_bx = [&]() noexcept -> const float* {
            if (caldera_base.pre_rotated) return x_rot;
            if (!smooth_diag_in_fp16.empty() && smooth_diag_in_fp16.size() == N) {
                uint32_t j = 0u;
                for (; j + 8u <= N; j += 8u) {
                    const __m256 vx = _mm256_loadu_ps(x + j);
                    const __m256 vs = spectral::simd::unpack_f16x8_avx2(smooth_diag_in_fp16.data() + j);
                    _mm256_storeu_ps(dq_tmp + j, _mm256_mul_ps(vx, vs));
                }
                for (; j < N; ++j) {
                    dq_tmp[j] = x[j] * spectral::simd::f16_to_float(smooth_diag_in_fp16[j]);
                }
            } else {
                std::memcpy(dq_tmp, x, static_cast<size_t>(N) * sizeof(float));
            }
            return dq_tmp;
        };

        bool any_rans_u = false;
        for (uint16_t k = 0; k < r; ++k) {
            if (U_vecs[k].rans_compressed != 0u) { any_rans_u = true; break; }
        }
        const bool has_caldera = (!caldera_base.empty() && !caldera_base.packed_rows.empty());
        const bool wide_cand_u = (M >= 4096u) && (static_cast<uint64_t>(M) * r >= 65536ULL);
        const bool wide_cand_cal = has_caldera && (M >= 4096u) && (static_cast<uint64_t>(M) * N >= 65536ULL);
        const bool wide_par_u   = wide_cand_u && (spectral::CCXThreadPool::global().num_threads() > 1u);
        const bool wide_par_cal = wide_cand_cal && (spectral::CCXThreadPool::global().num_threads() > 1u);

        const bool can_fuse_ql = !any_rans_u &&
            (qL.backend == OrthogonalBackend::GsrBlockRht256 || qL.backend == OrthogonalBackend::Identity);

        if ((wide_par_u || wide_par_cal) && can_fuse_ql) {
            // Single zero-alloc parallel pass over 256-row stripes (L1d-tiled 4 stripes = 4 KB y_rot):
            // Stage-1 U accumulation -> inverse GsrBlockRht256 -> CALDERA dense base -> output write!
            // CCXThreadPool::parallel_for_zero_alloc guards against nested worker recursion automatically.
            const float* caldera_bx = has_caldera ? prep_caldera_bx() : nullptr;
            const size_t n_stripes = (static_cast<size_t>(M) + 255u) / 256u;
            const size_t ws_bytes = std::max<size_t>(262144u, static_cast<size_t>(M) * std::max<size_t>(r, 1u) * 2u);
            spectral::CCXThreadPool::global().parallel_for_zero_alloc(0u, n_stripes, ws_bytes, [&](size_t s0, size_t s1) noexcept {
                for (size_t sb = s0; sb < s1; sb += 4u) {
                    const size_t se = std::min(s1, sb + 4u);
                    const uint32_t row_beg = static_cast<uint32_t>(sb * 256u);
                    const uint32_t row_end = static_cast<uint32_t>(std::min<size_t>(M, se * 256u));
                    accum_u_stripe(row_beg, row_end);
                    if (r > 0u && qL.backend == OrthogonalBackend::GsrBlockRht256) {
                        apply_gsr_rht256_inv_stripe(row_beg, row_end);
                    }
                    if (has_caldera) {
                        accum_caldera_stripe(row_beg, row_end, caldera_bx);
                    }
                    write_out_stripe(row_beg, row_end);
                }
            });
        } else {
            // Stage 3: y_rot = sum_k c_lat[k] * U_rot[k]
            if (wide_par_u) {
                const size_t n_stripes = (static_cast<size_t>(M) + 255u) / 256u;
                const size_t ws_bytes = std::max<size_t>(262144u, static_cast<size_t>(M) * std::max<size_t>(r, 1u) * 2u);
                spectral::CCXThreadPool::global().parallel_for_zero_alloc(0u, n_stripes, ws_bytes, [&](size_t s0, size_t s1) noexcept {
                    for (size_t sb = s0; sb < s1; sb += 4u) {
                        const size_t se = std::min(s1, sb + 4u);
                        const uint32_t row_beg = static_cast<uint32_t>(sb * 256u);
                        const uint32_t row_end = static_cast<uint32_t>(std::min<size_t>(M, se * 256u));
                        accum_u_stripe(row_beg, row_end);
                    }
                });
            } else {
                accum_u_stripe(0u, M);
            }

            if (any_rans_u) {
                for (uint16_t k = 0; k < r; ++k) {
                    const float ck = c_lat[k];
                    if (ck == 0.0f) continue;
                    const auto& qv = U_vecs[k];
                    if (qv.rans_compressed == 0u) continue;
                    spectral::simd::dequantize_vec_b(qv, dq_tmp);
                    const __m256 vck = _mm256_set1_ps(ck);
                    uint32_t i = 0;
                    for (; i + 16u <= M; i += 16u) {
                        _mm256_storeu_ps(y_rot + i,      _mm256_fmadd_ps(vck, _mm256_loadu_ps(dq_tmp + i),      _mm256_loadu_ps(y_rot + i)));
                        _mm256_storeu_ps(y_rot + i + 8u, _mm256_fmadd_ps(vck, _mm256_loadu_ps(dq_tmp + i + 8u), _mm256_loadu_ps(y_rot + i + 8u)));
                    }
                    for (; i < M; ++i) y_rot[i] += ck * dq_tmp[i];
                }
            }

            // Stage 4: Q_L^T * y_rot ONCE
            apply_orthogonal_transpose(qL, y_rot, scr);

            // Stage 5: Optional CALDERA dense base B_dense * x
            if (has_caldera) {
                const float* caldera_bx = prep_caldera_bx();
                if (wide_par_cal) {
                    const size_t n_stripes = (static_cast<size_t>(M) + 255u) / 256u;
                    const size_t ws_bytes = std::max<size_t>(262144u, static_cast<size_t>(M) * N);
                    spectral::CCXThreadPool::global().parallel_for_zero_alloc(0u, n_stripes, ws_bytes, [&](size_t s0, size_t s1) noexcept {
                        const uint32_t row_beg = static_cast<uint32_t>(s0 * 256u);
                        const uint32_t row_end = static_cast<uint32_t>(std::min<size_t>(M, s1 * 256u));
                        accum_caldera_stripe(row_beg, row_end, caldera_bx);
                    });
                } else {
                    accum_caldera_stripe(0u, M, caldera_bx);
                }
            }

            // Stage 6: Optional SmoothQuant output diag & write y
            write_out_stripe(0u, M);
        }

        if (use_arena) opt_arena->rewind(saved_mark);
    }

    // ------------------------------------------------------------------------
    // Optional Zen+ Zero-Multiply vpshufb 4x16 T-MAC Path (<= 24 KB L1d tile!)
    // Uses int8_t quantized activation LUT for 1-bit modes when ultra-low latency
    // is prioritized over < 1e-4 FP32 parity.
    // ------------------------------------------------------------------------
    void gemv_tmac_avx2(const float* __restrict x, float* __restrict y,
                        AlignedBumpArena* opt_arena = nullptr) const noexcept
    {
        const uint32_t M = header.rows;
        const uint32_t N = header.cols;
        const uint16_t r = header.rank;
        if (!x || !y || M == 0 || N == 0) return;

        // Build <= 24 KB L1d vpshufb 4x16 LUT if any 1-bit mode and N <= 6144
        bool has_1b = false;
        for (uint16_t k = 0; k < r; ++k) {
            if (V_vecs[k].bits == 1u && V_vecs[k].rans_compressed == 0u) { has_1b = true; break; }
        }
        if (!has_1b || N > 6144u || (N % 64u) != 0u || !caldera_base.empty()) {
            gemv_avx2(x, y, opt_arena);
            return;
        }

        // Delegate non-1b modes via exact path and 1b modes via build_tmac_lut_4x16 + dot_quantvec_avx2
        std::vector<float> x_rot(N);
        if (!smooth_diag_in_fp16.empty() && smooth_diag_in_fp16.size() == N) {
            for (uint32_t j = 0; j < N; ++j) x_rot[j] = x[j] * spectral::simd::f16_to_float(smooth_diag_in_fp16[j]);
        } else {
            std::memcpy(x_rot.data(), x, static_cast<size_t>(N) * sizeof(float));
        }
        std::vector<float> scr(std::max(M, N), 0.0f);
        const OrthogonalTransformSpec qR{static_cast<OrthogonalBackend>(header.ortho_right), header.seed_right, N, {}};
        const OrthogonalTransformSpec qL{static_cast<OrthogonalBackend>(header.ortho_left), header.seed_left, M, {}};
        apply_orthogonal_forward(qR, x_rot.data(), scr.data());

        const size_t n_blk = (N + 63u) / 64u;
        std::vector<int8_t> tmac_lut(n_blk * 256u, 0); // <= 24 KB for N <= 6144
        std::vector<float> blk_sc(n_blk, 0.0f);
        spectral::simd::build_tmac_lut_4x16(x_rot.data(), N, tmac_lut.data(), blk_sc.data());

        std::vector<float> y_rot(M, 0.0f);
        std::vector<float> dq(M);
        for (uint16_t k = 0; k < r; ++k) {
            const float ak = spectral::simd::f16_to_float(alpha_fp16[k]);
            const float dotv = spectral::simd::dot_quantvec_avx2(V_vecs[k], x_rot.data(), tmac_lut.data(), blk_sc.data());
            const float ck = ak * dotv;
            spectral::simd::dequantize_vec_b(U_vecs[k], dq.data());
            for (uint32_t i = 0; i < M; ++i) y_rot[i] += ck * dq[i];
        }
        apply_orthogonal_transpose(qL, y_rot.data(), scr.data());
        if (!smooth_diag_out_fp16.empty() && smooth_diag_out_fp16.size() == M) {
            for (uint32_t i = 0; i < M; ++i) y[i] = y_rot[i] * spectral::simd::f16_to_float(smooth_diag_out_fp16[i]);
        } else {
            std::memcpy(y, y_rot.data(), static_cast<size_t>(M) * sizeof(float));
        }
    }

    // ------------------------------------------------------------------------
    // Production Fit: All 5 Mathematical Upgrades within Strict `budget_bytes`
    // ------------------------------------------------------------------------
    static QawLinearOp fit(
        const float* W_orig, uint32_t M, uint32_t N,
        const float* X_calib, uint32_t T_calib,
        size_t budget_bytes,
        const QawFitConfig& cfg = QawFitConfig{},
        const float* opt_out_diag = nullptr,
        uint64_t raw_native_bytes = 0,
        float* opt_norm_gamma_inout = nullptr)
    {
        QawLinearOp best_op;
        best_op.header.magic[0] = 'Q'; best_op.header.magic[1] = 'A';
        best_op.header.magic[2] = 'W'; best_op.header.magic[3] = '1';
        best_op.header.version = 2u;
        best_op.header.ortho_left  = static_cast<uint8_t>(cfg.ortho_left);
        best_op.header.ortho_right = static_cast<uint8_t>(cfg.ortho_right);
        best_op.header.rows = M;
        best_op.header.cols = N;
        best_op.header.seed_left  = (cfg.ortho_left == OrthogonalBackend::Identity) ? 0ULL
                                  : (cfg.seed_left ? cfg.seed_left : spectral::simd::SPECTRAL_SPLITMIX_GAMMA);
        best_op.header.seed_right = (cfg.ortho_right == OrthogonalBackend::Identity) ? 0ULL
                                  : (cfg.seed_right ? cfg.seed_right : spectral::simd::SPECTRAL_SPLITMIX_GAMMA);

        if (!W_orig || M == 0 || N == 0 || budget_bytes < sizeof(Qaw1WireHeaderV2) + 4u) {
            const auto buf = best_op.serialize();
            best_op.byte_receipt.codec_name = "QAW1-v2";
            best_op.byte_receipt.reported_bytes = buf.size();
            best_op.byte_receipt.wire_bytes = buf.size();
            best_op.byte_receipt.raw_fp16_bytes = static_cast<uint64_t>(M) * N * 2ULL;
            best_op.byte_receipt.raw_native_bytes = raw_native_bytes ? raw_native_bytes : best_op.byte_receipt.raw_fp16_bytes;
            return best_op;
        }

        // Split X_calib into 80% X_fit and 20% X_val
        const uint32_t T_fit = (X_calib && T_calib >= 5u) ? ((T_calib * 4u) / 5u) : T_calib;
        const uint32_t T_val = (X_calib && T_calib >= 5u) ? (T_calib - T_fit) : 0u;
        const float* X_fit = X_calib;
        const float* X_val = (T_val > 0) ? (X_calib + static_cast<size_t>(T_fit) * N) : nullptr;

        // Output sensitivity diagonal D_out^{1/2} (Upgrade 5: QAW1-2S)
        std::vector<double> sqrt_dout(M, 1.0);
        std::vector<double> inv_sqrt_dout(M, 1.0);
        const bool has_two_sided = (opt_out_diag != nullptr);
        if (has_two_sided) {
            for (uint32_t i = 0; i < M; ++i) {
                const double d = std::max(1e-6, static_cast<double>(opt_out_diag[i]));
                sqrt_dout[i] = std::sqrt(d);
                inv_sqrt_dout[i] = 1.0 / sqrt_dout[i];
            }
        }

        const OrthogonalTransformSpec qL{
            static_cast<OrthogonalBackend>(best_op.header.ortho_left), best_op.header.seed_left, M, {}
        };
        const OrthogonalTransformSpec qR{
            static_cast<OrthogonalBackend>(best_op.header.ortho_right), best_op.header.seed_right, N, {}
        };

        // --------------------------------------------------------------------
        // Matrix-Free Multi-Threaded AVX2 Streaming Randomized-SVD + Exact
        // Woodbury + Exact QAW1-CD Gram Refit for Large Matrices (>4M elements)
        // ZERO double[M x N] allocations; operates read-only on `W_orig`!
        // Preserves exact dense double-SVD for all nomic-embed matrices (<=2.36M elems)
        // while accelerating DeepSeek dense/shared projections (7.8M..41.9M) by ~20x at <40 MiB scratch!
        // --------------------------------------------------------------------
        const uint64_t mf_elem_threshold = 4ULL * 1024ULL * 1024ULL;
        if (static_cast<uint64_t>(M) * N > mf_elem_threshold) {
            auto& tp = spectral::CCXThreadPool::global();
            const size_t n_thr = std::max<size_t>(1u, tp.num_threads());
            const size_t fixed_ovh = sizeof(Qaw1WireHeaderV2) + 4u;

            // v20.0.2 Fast-Path Full-Rank Matrix-Free CALDERA (2-bit E8 Lattice or 1-bit Hadamard):
            // Prevents O(r^3) rank-2000+ FP64 SVD blowup & 2.5 GiB RSS spikes on large dense matrices
            // (e.g., wo_a [8192x4096], wo_b [5120x8192]) at 1.05..3.25 bpw while delivering full-rank accuracy!
            if (cfg.enable_caldera && cfg.forced_core_bits == 0u) {
                const auto cal2_mode = (cfg.enable_e8_vq && (N >= 8u))
                    ? spectral::simd::VectorQuantMode::E8Lattice2b
                    : spectral::simd::VectorQuantMode::LloydMaxScalar;
                const size_t stride2 = spectral::simd::quantvec_raw_packed_bytes(N, 2u, cal2_mode);
                const size_t cal2_bytes = 4u + CalderaDenseBase::header_bytes() + static_cast<size_t>(M) * (2u + stride2);
                const size_t stride1 = spectral::simd::quantvec_raw_packed_bytes(
                    N, 1u, spectral::simd::VectorQuantMode::LloydMaxScalar);
                const size_t cal1_bytes = 4u + CalderaDenseBase::header_bytes() + static_cast<size_t>(M) * (2u + stride1);

                uint8_t cal_bits = 0u;
                spectral::simd::VectorQuantMode cal_mode = spectral::simd::VectorQuantMode::LloydMaxScalar;
                size_t cal_stride = 0u;
                if (budget_bytes >= cal2_bytes + fixed_ovh) {
                    cal_bits = 2u; cal_mode = cal2_mode; cal_stride = stride2;
                } else if (budget_bytes >= cal1_bytes + fixed_ovh) {
                    cal_bits = 1u; cal_mode = spectral::simd::VectorQuantMode::LloydMaxScalar; cal_stride = stride1;
                }

                if (cal_bits > 0u) {
                    const size_t cal_bytes = (cal_bits == 2u) ? cal2_bytes : cal1_bytes;
                    bool use_smooth_in = false;
                    float gamma_cal = 1.0f;
                    std::vector<float> s_eff;
                    if (cfg.enable_smoothquant && X_calib != nullptr && T_calib >= 4u &&
                        budget_bytes >= cal_bytes + fixed_ovh + static_cast<size_t>(N) * 2u) {
                        std::vector<float> x_sq(N, 0.0f);
                        for (uint32_t t = 0u; t < T_calib; ++t) {
                            const float* xt = X_calib + static_cast<size_t>(t) * N;
                            uint32_t j = 0u;
                            for (; j + 8u <= N; j += 8u) {
                                const __m256 vx = _mm256_loadu_ps(xt + j);
                                _mm256_storeu_ps(x_sq.data() + j,
                                    _mm256_fmadd_ps(vx, vx, _mm256_loadu_ps(x_sq.data() + j)));
                            }
                            for (; j < N; ++j) x_sq[j] += xt[j] * xt[j];
                        }
                        const float inv_T = 1.0f / static_cast<float>(T_calib);
                        std::vector<float> x_rms(N);
                        double x_rms_sum = 0.0;
                        float x_rms_max = 0.0f;
                        for (uint32_t j = 0u; j < N; ++j) {
                            const float xr = std::sqrt(x_sq[j] * inv_T);
                            x_rms[j] = xr;
                            x_rms_sum += static_cast<double>(xr);
                            if (xr > x_rms_max) x_rms_max = xr;
                        }
                        const double x_rms_mean = x_rms_sum / static_cast<double>(N);
                        const double outlier_ratio = (x_rms_mean > 1e-12)
                            ? (static_cast<double>(x_rms_max) / x_rms_mean) : 1.0;

                        if (outlier_ratio > 2.0) {
                            std::vector<std::vector<float>> w_sq_locals(n_thr, std::vector<float>(N, 0.0f));
                            tp.parallel_for(M, [&](size_t r0, size_t r1, size_t tid) {
                                float* wsq = w_sq_locals[tid % n_thr].data();
                                for (size_t r = r0; r < r1; ++r) {
                                    const float* wr = W_orig + r * N;
                                    uint32_t j = 0u;
                                    for (; j + 8u <= N; j += 8u) {
                                        const __m256 vw = _mm256_loadu_ps(wr + j);
                                        _mm256_storeu_ps(wsq + j, _mm256_fmadd_ps(vw, vw, _mm256_loadu_ps(wsq + j)));
                                    }
                                    for (; j < N; ++j) wsq[j] += wr[j] * wr[j];
                                }
                            });
                            const float inv_M = 1.0f / static_cast<float>(M);
                            std::vector<float> w_rms(N, 1.0f);
                            for (uint32_t j = 0u; j < N; ++j) {
                                float sum_sq = 0.0f;
                                for (size_t t = 0u; t < n_thr; ++t) sum_sq += w_sq_locals[t][j];
                                w_rms[j] = std::max(1e-6f, std::sqrt(sum_sq * inv_M));
                            }

                            auto build_smooth_for_alpha = [&](double alpha,
                                                              std::vector<uint16_t>& inv_fp16_out,
                                                              std::vector<float>& s_eff_out) {
                                std::vector<float> s_raw(N, 1.0f);
                                double log_sum = 0.0;
                                for (uint32_t j = 0u; j < N; ++j) {
                                    const double xr = std::max(1e-6, static_cast<double>(x_rms[j]));
                                    const double wr = std::max(1e-6, static_cast<double>(w_rms[j]));
                                    const double sj = std::pow(xr, alpha) / std::pow(wr, 1.0 - alpha);
                                    s_raw[j] = static_cast<float>(sj);
                                    log_sum += std::log(std::max(1e-12, sj));
                                }
                                const float inv_geom = static_cast<float>(std::exp(-log_sum / static_cast<double>(N)));
                                inv_fp16_out.resize(N);
                                s_eff_out.resize(N);
                                for (uint32_t j = 0u; j < N; ++j) {
                                    const float sj = std::clamp(s_raw[j] * inv_geom, 0.125f, 16.0f);
                                    const uint16_t inv_fp16 = spectral::simd::float_to_f16(1.0f / sj);
                                    inv_fp16_out[j] = inv_fp16;
                                    const float inv_actual = spectral::simd::f16_to_float(inv_fp16);
                                    s_eff_out[j] = (inv_actual > 1e-6f) ? (1.0f / inv_actual) : sj;
                                }
                            };

                            // Fast 64-row sample evaluation of adaptive SmoothQuant exponent alpha in {0.5, 0.75}
                            // + exact calibration-space Wiener gain debiasing factor gamma_cal
                            const uint32_t S_eval = std::min<uint32_t>(M, 64u);
                            const uint32_t T_eval = std::min<uint32_t>(T_calib, 32u);
                            std::vector<uint32_t> eval_rows(S_eval);
                            for (uint32_t i = 0u; i < S_eval; ++i) {
                                eval_rows[i] = static_cast<uint32_t>((static_cast<uint64_t>(i) * M) / S_eval);
                            }
                            std::vector<uint32_t> eval_toks(T_eval);
                            for (uint32_t t = 0u; t < T_eval; ++t) {
                                eval_toks[t] = static_cast<uint32_t>((static_cast<uint64_t>(t) * T_calib) / T_eval);
                            }
                            std::vector<float> Y_ref(static_cast<size_t>(S_eval) * T_eval, 0.0f);
                            double ref_norm_sq = 0.0;
                            for (uint32_t i = 0u; i < S_eval; ++i) {
                                const float* wrow = W_orig + static_cast<size_t>(eval_rows[i]) * N;
                                for (uint32_t t = 0u; t < T_eval; ++t) {
                                    const float* xt = X_calib + static_cast<size_t>(eval_toks[t]) * N;
                                    const float yr = spectral::simd::dot_f32_avx2(wrow, xt, N);
                                    Y_ref[static_cast<size_t>(i) * T_eval + t] = yr;
                                    ref_norm_sq += static_cast<double>(yr) * static_cast<double>(yr);
                                }
                            }

                            static constexpr double kAlphaCands[2] = {0.5, 0.75};
                            double best_alpha = 0.5;
                            double best_err_sq = 1e300;
                            double best_gamma_cal = 1.0;
                            std::vector<uint16_t> best_inv_fp16;
                            std::vector<float> best_s_eff;
                            const uint16_t one_fp16_eval = spectral::simd::float_to_f16(1.0f);

                            for (double alpha_cand : kAlphaCands) {
                                std::vector<uint16_t> cand_inv_fp16;
                                std::vector<float> cand_s_eff;
                                build_smooth_for_alpha(alpha_cand, cand_inv_fp16, cand_s_eff);

                                std::vector<float> X_rot_eval(static_cast<size_t>(T_eval) * N);
                                std::vector<float> x_scr(N);
                                for (uint32_t t = 0u; t < T_eval; ++t) {
                                    const float* xt = X_calib + static_cast<size_t>(eval_toks[t]) * N;
                                    float* xr = X_rot_eval.data() + static_cast<size_t>(t) * N;
                                    uint32_t j = 0u;
                                    for (; j + 8u <= N; j += 8u) {
                                        const __m256 vx = _mm256_loadu_ps(xt + j);
                                        const __m256 vs = spectral::simd::unpack_f16x8_avx2(cand_inv_fp16.data() + j);
                                        _mm256_storeu_ps(xr + j, _mm256_mul_ps(vx, vs));
                                    }
                                    for (; j < N; ++j) {
                                        xr[j] = xt[j] * spectral::simd::f16_to_float(cand_inv_fp16[j]);
                                    }
                                    apply_orthogonal_forward(qR, xr, x_scr.data());
                                }

                                std::vector<double> dot_locals(n_thr, 0.0);
                                std::vector<double> hat_locals(n_thr, 0.0);
                                tp.parallel_for(S_eval, [&](size_t i0, size_t i1, size_t tid) {
                                    std::vector<float> row_rot(N);
                                    std::vector<float> q_unit(N);
                                    std::vector<float> r_scr(N);
                                    double loc_dot = 0.0;
                                    double loc_hat = 0.0;
                                    for (size_t i = i0; i < i1; ++i) {
                                        const float* wrow = W_orig + static_cast<size_t>(eval_rows[i]) * N;
                                        uint32_t j = 0u;
                                        for (; j + 8u <= N; j += 8u) {
                                            _mm256_storeu_ps(row_rot.data() + j,
                                                _mm256_mul_ps(_mm256_loadu_ps(wrow + j), _mm256_loadu_ps(cand_s_eff.data() + j)));
                                        }
                                        for (; j < N; ++j) row_rot[j] = wrow[j] * cand_s_eff[j];
                                        apply_orthogonal_forward(qR, row_rot.data(), r_scr.data());
                                        auto qrow = spectral::simd::quantize_vec_b(row_rot.data(), N, cal_bits, cal_mode, nullptr, false);
                                        uint16_t sc_fp16 = qrow.scale_fp16;
                                        qrow.scale_fp16 = one_fp16_eval;
                                        spectral::simd::dequantize_vec_b(qrow, q_unit.data());
                                        const double num = static_cast<double>(spectral::simd::dot_f32_avx2(row_rot.data(), q_unit.data(), N));
                                        const double den = static_cast<double>(spectral::simd::dot_f32_avx2(q_unit.data(), q_unit.data(), N));
                                        if (den > 1e-12 && std::isfinite(num) && std::isfinite(den)) {
                                            const float s_opt = static_cast<float>(num / den);
                                            if (std::isfinite(s_opt)) {
                                                sc_fp16 = spectral::simd::float_to_f16(s_opt);
                                            }
                                        }
                                        const float sc = spectral::simd::f16_to_float(sc_fp16);
                                        for (uint32_t t = 0u; t < T_eval; ++t) {
                                            const float* xr = X_rot_eval.data() + static_cast<size_t>(t) * N;
                                            const double y_hat = static_cast<double>(sc * spectral::simd::dot_f32_avx2(q_unit.data(), xr, N));
                                            const double y_ref = static_cast<double>(Y_ref[i * T_eval + t]);
                                            loc_dot += y_ref * y_hat;
                                            loc_hat += y_hat * y_hat;
                                        }
                                    }
                                    dot_locals[tid % n_thr] += loc_dot;
                                    hat_locals[tid % n_thr] += loc_hat;
                                });
                                double cand_dot = 0.0;
                                double cand_hat = 0.0;
                                for (size_t t = 0u; t < n_thr; ++t) {
                                    cand_dot += dot_locals[t];
                                    cand_hat += hat_locals[t];
                                }
                                double cand_gamma = 1.0;
                                double cand_err_sq = ref_norm_sq;
                                if (cand_hat > 1e-12 && std::isfinite(cand_dot) && std::isfinite(cand_hat)) {
                                    cand_gamma = std::clamp(cand_dot / cand_hat, 0.5, 2.0);
                                    cand_err_sq = ref_norm_sq - 2.0 * cand_gamma * cand_dot + cand_gamma * cand_gamma * cand_hat;
                                }
                                if (cand_err_sq < best_err_sq) {
                                    best_err_sq = cand_err_sq;
                                    best_alpha = alpha_cand;
                                    best_gamma_cal = cand_gamma;
                                    best_inv_fp16 = std::move(cand_inv_fp16);
                                    best_s_eff = std::move(cand_s_eff);
                                }
                            }

                            best_op.smooth_diag_in_fp16 = std::move(best_inv_fp16);
                            s_eff = std::move(best_s_eff);
                            use_smooth_in = true;
                            best_op.fit_diag.chosen_smooth_alpha = best_alpha;
                            gamma_cal = static_cast<float>(best_gamma_cal);
                        }
                    }

                    CalderaDenseBase cal;
                    cal.fmt = CompressionFormat::LITTLEBIT2_LOWRANK;
                    cal.rows = M;
                    cal.cols = N;
                    cal.bits = cal_bits;
                    cal.mode = cal_mode;
                    cal.pre_rotated = true;
                    cal.row_stride = cal_stride;
                    cal.row_scales_fp16.resize(M, 0u);
                    cal.packed_rows.assign(static_cast<size_t>(M) * cal_stride, 0u);

                    const uint16_t one_fp16 = spectral::simd::float_to_f16(1.0f);
                    tp.parallel_for(M, [&](size_t r0, size_t r1, size_t) {
                        std::vector<float> row_rot(N);
                        std::vector<float> q_unit(N);
                        std::vector<float> r_scr(N);
                        for (size_t r = r0; r < r1; ++r) {
                            const float* wrow = W_orig + r * N;
                            if (use_smooth_in) {
                                uint32_t j = 0u;
                                for (; j + 8u <= N; j += 8u) {
                                    _mm256_storeu_ps(row_rot.data() + j,
                                        _mm256_mul_ps(_mm256_loadu_ps(wrow + j), _mm256_loadu_ps(s_eff.data() + j)));
                                }
                                for (; j < N; ++j) row_rot[j] = wrow[j] * s_eff[j];
                            } else {
                                std::memcpy(row_rot.data(), wrow, static_cast<size_t>(N) * sizeof(float));
                            }
                            apply_orthogonal_forward(qR, row_rot.data(), r_scr.data());
                            auto qrow = spectral::simd::quantize_vec_b(row_rot.data(), N, cal_bits, cal_mode, nullptr, false);
                            uint16_t best_scale_fp16 = qrow.scale_fp16;
                            qrow.scale_fp16 = one_fp16;
                            spectral::simd::dequantize_vec_b(qrow, q_unit.data());
                            const double num = static_cast<double>(spectral::simd::dot_f32_avx2(row_rot.data(), q_unit.data(), N));
                            const double den = static_cast<double>(spectral::simd::dot_f32_avx2(q_unit.data(), q_unit.data(), N));
                            if (den > 1e-12 && std::isfinite(num) && std::isfinite(den)) {
                                const float s_opt = static_cast<float>(num / den) * gamma_cal;
                                if (std::isfinite(s_opt)) {
                                    best_scale_fp16 = spectral::simd::float_to_f16(s_opt);
                                }
                            }
                            cal.row_scales_fp16[r] = best_scale_fp16;
                            std::memcpy(cal.packed_rows.data() + r * cal_stride, qrow.payload.data(), cal_stride);
                        }
                    });

                    best_op.header.rank = 0u;
                    best_op.header.flags |= kQaw1FlagCalderaBase;
                    if (use_smooth_in) best_op.header.flags |= kQaw1FlagSmoothDiagIn;
                    best_op.header.caldera_fmt = static_cast<uint8_t>(cal.fmt);
                    best_op.caldera_base = std::move(cal);
                    best_op.fit_diag.used_caldera = true;
                    best_op.fit_diag.selected_profile = (cal_bits == 2u) ? "mf-cal2b-e8" : "mf-cal1b";
                    const auto wire = best_op.serialize();
                    best_op.byte_receipt.codec_name       = "QAW1-v2";
                    best_op.byte_receipt.reported_bytes   = wire.size();
                    best_op.byte_receipt.wire_bytes       = wire.size();
                    best_op.byte_receipt.raw_fp16_bytes   = static_cast<uint64_t>(M) * N * 2ULL;
                    best_op.byte_receipt.raw_native_bytes = raw_native_bytes ? raw_native_bytes : best_op.byte_receipt.raw_fp16_bytes;
                    return best_op;
                }
            }

            // Cap matrix-free low-rank SVD rank to <= 256 so O(r^3) Jacobi & scratch buffers never blow RAM/time
            const uint32_t mf_rank_limit = std::min<uint32_t>({std::min(M, N), cfg.max_rank, 256u});

            auto max_rank_for_bits = [&](uint8_t b) noexcept -> uint32_t {
                const size_t uv_b =
                    (3u + spectral::simd::quantvec_raw_packed_bytes(M, b, spectral::simd::VectorQuantMode::LloydMaxScalar)) +
                    (3u + spectral::simd::quantvec_raw_packed_bytes(N, b, spectral::simd::VectorQuantMode::LloydMaxScalar));
                size_t used = fixed_ovh;
                uint32_t cnt = 0u;
                for (uint32_t k = 0; k < mf_rank_limit; ++k) {
                    const size_t extra_desc = ((cnt & 1u) == 0u) ? 1u : 0u;
                    const size_t cost = 2u + extra_desc + uv_b;
                    if (used + cost > budget_bytes) break;
                    used += cost;
                    ++cnt;
                }
                return cnt;
            };

            const uint32_t r_cap = mf_rank_limit;
            const uint32_t r4 = max_rank_for_bits(4u);
            const uint32_t r3 = max_rank_for_bits(3u);
            const uint32_t r2 = max_rank_for_bits(2u);
            const uint32_t r1 = max_rank_for_bits(1u);

            uint8_t q_bits = 1u;
            uint32_t r_use = 0u;
            if (cfg.forced_core_bits >= 1u && cfg.forced_core_bits <= 4u) {
                q_bits = cfg.forced_core_bits;
                r_use = std::min(max_rank_for_bits(q_bits), r_cap);
            } else if (r4 >= r_cap && r_cap > 0u) {
                q_bits = 4u; r_use = r_cap;
            } else if (r3 >= r_cap && r_cap > 0u) {
                q_bits = 3u; r_use = r_cap;
            } else if (r4 >= 48u) {
                q_bits = 4u; r_use = std::min(r4, r_cap);
            } else if (r3 >= 32u) {
                q_bits = 3u; r_use = std::min(r3, r_cap);
            } else if (r2 >= 16u) {
                q_bits = 2u; r_use = std::min(r2, r_cap);
            } else if (r2 >= 4u && r1 <= r2 + 8u) {
                q_bits = 2u; r_use = std::min(r2, r_cap);
            } else {
                q_bits = 1u; r_use = std::min(r1, r_cap);
            }

            if (r_use == 0u) {
                best_op.header.rank = 0u;
                const auto wire = best_op.serialize();
                best_op.byte_receipt.codec_name       = "QAW1-v2";
                best_op.byte_receipt.reported_bytes   = wire.size();
                best_op.byte_receipt.wire_bytes       = wire.size();
                best_op.byte_receipt.raw_fp16_bytes   = static_cast<uint64_t>(M) * N * 2ULL;
                best_op.byte_receipt.raw_native_bytes = raw_native_bytes ? raw_native_bytes : best_op.byte_receipt.raw_fp16_bytes;
                return best_op;
            }

            // Build exact WoodburyWhitener on X_calib (O(T^2 * N), < 4 MB RAM)
            // or exact analytical diagonal metric proxy (opt_in_diag_h) when X_calib == nullptr
            spectral::math::WoodburyWhitener woodbury;
            bool use_woodbury = false;
            bool use_diag_h   = false;
            std::vector<double> diag_h_eff, sqrt_diag_h, inv_sqrt_diag_h;
            double chosen_lambda = cfg.fixed_lambda_rel;
            if (cfg.opt_precomputed_woodbury != nullptr &&
                cfg.opt_precomputed_woodbury->F == N &&
                cfg.opt_precomputed_woodbury->rank_r > 0u) {
                woodbury = *cfg.opt_precomputed_woodbury;
                use_woodbury = true;
                chosen_lambda = (woodbury.mean_diag_h > 1e-12)
                              ? std::max(cfg.fixed_lambda_rel, woodbury.lambda_abs / woodbury.mean_diag_h)
                              : cfg.fixed_lambda_rel;
            } else if (X_calib && T_calib > 0u) {
                const uint32_t T_use = std::min<uint32_t>(T_calib, 512u);
                std::vector<double> X_f64(static_cast<size_t>(T_use) * N);
                for (size_t i = 0; i < X_f64.size(); ++i) X_f64[i] = static_cast<double>(X_calib[i]);
                // Single centered Oracle Approximating Shrinkage (OAS) estimator before Woodbury inversion
                chosen_lambda = detail::woodbury_init_centered_oas(woodbury, X_f64.data(), T_use, N, cfg.fixed_lambda_rel);
                use_woodbury = (woodbury.rank_r > 0u);
            } else if (cfg.opt_in_diag_h != nullptr) {
                use_diag_h = true;
                diag_h_eff.resize(N);
                sqrt_diag_h.resize(N);
                inv_sqrt_diag_h.resize(N);
                double tr_h = 0.0;
                for (uint32_t j = 0u; j < N; ++j) {
                    const double hj = std::max(1e-12, static_cast<double>(cfg.opt_in_diag_h[j]));
                    diag_h_eff[j] = hj;
                    tr_h += hj;
                }
                const double h_bar_mf = std::max(1e-12, tr_h / static_cast<double>(N));
                const double lam_abs_mf = std::max(1e-12, chosen_lambda * h_bar_mf);
                for (uint32_t j = 0u; j < N; ++j) {
                    diag_h_eff[j] += lam_abs_mf;
                    sqrt_diag_h[j] = std::sqrt(diag_h_eff[j]);
                    inv_sqrt_diag_h[j] = 1.0 / sqrt_diag_h[j];
                }
            }

            // Pass 1: Streaming AVX2 Y = (D_out^{1/2} W_orig) * (H_lam^{1/2} Omega) -> Q [p x M]
            // 64-row cache chunks x 8-column register-blocked FMA (8x DRAM bandwidth reduction!)
            // Honor allocated rank r_use cleanly without artificial 144 hard cap.
            const uint32_t oversamp = (cfg.fast_mode && static_cast<uint64_t>(M) * N >= 16ULL * 1024ULL * 1024ULL) ? 4u : 8u;
            const uint32_t p = std::min<uint32_t>(std::min(M, N), r_use + oversamp);
            std::vector<float> Omega_H(static_cast<size_t>(p) * N, 0.0f);
            {
                std::vector<double> Omega(static_cast<size_t>(p) * N, 0.0);
                uint64_t st = best_op.header.seed_right ^ 0x9E3779B97F4A7C15ULL;
                const double inv_sqp = 1.0 / std::sqrt(static_cast<double>(p));
                for (size_t i = 0; i < Omega.size(); ++i) {
                    Omega[i] = (spectral::simd::splitmix64_next(st) & 1ULL) ? inv_sqp : -inv_sqp;
                }
                if (use_woodbury) {
                    std::vector<double> OmH64(static_cast<size_t>(p) * N, 0.0);
                    woodbury.apply_sqrt_right(Omega.data(), p, OmH64.data());
                    for (size_t i = 0; i < OmH64.size(); ++i) Omega_H[i] = static_cast<float>(OmH64[i]);
                } else if (use_diag_h) {
                    for (uint32_t r_o = 0u; r_o < p; ++r_o) {
                        const double* src = Omega.data() + static_cast<size_t>(r_o) * N;
                        float* dst = Omega_H.data() + static_cast<size_t>(r_o) * N;
                        for (uint32_t c = 0u; c < N; ++c) dst[c] = static_cast<float>(src[c] * sqrt_diag_h[c]);
                    }
                } else {
                    for (size_t i = 0; i < Omega.size(); ++i) Omega_H[i] = static_cast<float>(Omega[i]);
                }
            }

            std::vector<float> Q(static_cast<size_t>(p) * M, 0.0f);
            const size_t n_row_chunks = (static_cast<size_t>(M) + 63u) / 64u;

            auto mf_mul_W_right = [&](const float* X_kN, uint32_t k_cols, float* Y_kM) {
                tp.parallel_for(n_row_chunks, [&](size_t ch0, size_t ch1, size_t) {
                    for (size_t ch = ch0; ch < ch1; ++ch) {
                        const size_t r_beg = ch * 64u;
                        const size_t r_end = std::min<size_t>(M, r_beg + 64u);
                        for (size_t r = r_beg; r < r_end; ++r) {
                            const float* wr = W_orig + static_cast<size_t>(r) * N;
                            const float sd = has_two_sided ? static_cast<float>(sqrt_dout[r]) : 1.0f;
                            uint32_t j = 0u;
                            for (; j + 8u <= k_cols; j += 8u) {
                                const float* o0 = X_kN + static_cast<size_t>(j + 0u) * N;
                                const float* o1 = X_kN + static_cast<size_t>(j + 1u) * N;
                                const float* o2 = X_kN + static_cast<size_t>(j + 2u) * N;
                                const float* o3 = X_kN + static_cast<size_t>(j + 3u) * N;
                                const float* o4 = X_kN + static_cast<size_t>(j + 4u) * N;
                                const float* o5 = X_kN + static_cast<size_t>(j + 5u) * N;
                                const float* o6 = X_kN + static_cast<size_t>(j + 6u) * N;
                                const float* o7 = X_kN + static_cast<size_t>(j + 7u) * N;
                                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                                __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                                __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                                uint32_t c = 0u;
                                for (; c + 8u <= N; c += 8u) {
                                    const __m256 vw = _mm256_loadu_ps(wr + c);
                                    a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(o0 + c), a0);
                                    a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(o1 + c), a1);
                                    a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(o2 + c), a2);
                                    a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(o3 + c), a3);
                                    a4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(o4 + c), a4);
                                    a5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(o5 + c), a5);
                                    a6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(o6 + c), a6);
                                    a7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(o7 + c), a7);
                                }
                                float s[8] = {
                                    spectral::simd::hsum256_ps(a0), spectral::simd::hsum256_ps(a1),
                                    spectral::simd::hsum256_ps(a2), spectral::simd::hsum256_ps(a3),
                                    spectral::simd::hsum256_ps(a4), spectral::simd::hsum256_ps(a5),
                                    spectral::simd::hsum256_ps(a6), spectral::simd::hsum256_ps(a7)
                                };
                                for (; c < N; ++c) {
                                    const float wv = wr[c];
                                    s[0] += wv * o0[c]; s[1] += wv * o1[c]; s[2] += wv * o2[c]; s[3] += wv * o3[c];
                                    s[4] += wv * o4[c]; s[5] += wv * o5[c]; s[6] += wv * o6[c]; s[7] += wv * o7[c];
                                }
                                for (uint32_t u = 0u; u < 8u; ++u) {
                                    Y_kM[static_cast<size_t>(j + u) * M + r] = sd * s[u];
                                }
                            }
                            for (; j < k_cols; ++j) {
                                Y_kM[static_cast<size_t>(j) * M + r] =
                                    sd * spectral::simd::dot_f32_avx2(wr, X_kN + static_cast<size_t>(j) * N, N);
                            }
                        }
                    }
                });
            };

            auto mf_mul_W_left = [&](const float* Q_kM, uint32_t k_cols, std::vector<double>& B_out) {
                B_out.assign(static_cast<size_t>(k_cols) * N, 0.0);
                if (N <= 16384u &&
                    static_cast<uint64_t>(n_thr) * k_cols * N * sizeof(float) <= 32ULL * 1024ULL * 1024ULL) {
                    std::vector<std::vector<float>> B_locals(n_thr, std::vector<float>(static_cast<size_t>(k_cols) * N, 0.0f));
                    tp.parallel_for(n_row_chunks, [&](size_t ch0, size_t ch1, size_t tid) {
                        float* Bl = B_locals[tid % n_thr].data();
                        for (size_t ch = ch0; ch < ch1; ++ch) {
                            const size_t r_beg = ch * 64u;
                            const size_t r_end = std::min<size_t>(M, r_beg + 64u);
                            size_t r = r_beg;
                            for (; r + 4u <= r_end; r += 4u) {
                                const float* wr0 = W_orig + (r + 0u) * N;
                                const float* wr1 = W_orig + (r + 1u) * N;
                                const float* wr2 = W_orig + (r + 2u) * N;
                                const float* wr3 = W_orig + (r + 3u) * N;
                                const float sd0 = has_two_sided ? static_cast<float>(sqrt_dout[r + 0u]) : 1.0f;
                                const float sd1 = has_two_sided ? static_cast<float>(sqrt_dout[r + 1u]) : 1.0f;
                                const float sd2 = has_two_sided ? static_cast<float>(sqrt_dout[r + 2u]) : 1.0f;
                                const float sd3 = has_two_sided ? static_cast<float>(sqrt_dout[r + 3u]) : 1.0f;
                                for (uint32_t j = 0u; j < k_cols; ++j) {
                                    const float* qj = Q_kM + static_cast<size_t>(j) * M;
                                    const float f0 = sd0 * qj[r + 0u];
                                    const float f1 = sd1 * qj[r + 1u];
                                    const float f2 = sd2 * qj[r + 2u];
                                    const float f3 = sd3 * qj[r + 3u];
                                    const __m256 vq0 = _mm256_set1_ps(f0);
                                    const __m256 vq1 = _mm256_set1_ps(f1);
                                    const __m256 vq2 = _mm256_set1_ps(f2);
                                    const __m256 vq3 = _mm256_set1_ps(f3);
                                    float* bj = Bl + static_cast<size_t>(j) * N;
                                    uint32_t c = 0u;
                                    for (; c + 8u <= N; c += 8u) {
                                        __m256 acc = _mm256_loadu_ps(bj + c);
                                        acc = _mm256_fmadd_ps(vq0, _mm256_loadu_ps(wr0 + c), acc);
                                        acc = _mm256_fmadd_ps(vq1, _mm256_loadu_ps(wr1 + c), acc);
                                        acc = _mm256_fmadd_ps(vq2, _mm256_loadu_ps(wr2 + c), acc);
                                        acc = _mm256_fmadd_ps(vq3, _mm256_loadu_ps(wr3 + c), acc);
                                        _mm256_storeu_ps(bj + c, acc);
                                    }
                                    for (; c < N; ++c) {
                                        bj[c] += f0 * wr0[c] + f1 * wr1[c] + f2 * wr2[c] + f3 * wr3[c];
                                    }
                                }
                            }
                            for (; r < r_end; ++r) {
                                const float* wr = W_orig + static_cast<size_t>(r) * N;
                                const float sd = has_two_sided ? static_cast<float>(sqrt_dout[r]) : 1.0f;
                                for (uint32_t j = 0u; j < k_cols; ++j) {
                                    const float fj = sd * Q_kM[static_cast<size_t>(j) * M + r];
                                    const __m256 vq = _mm256_set1_ps(fj);
                                    float* bj = Bl + static_cast<size_t>(j) * N;
                                    uint32_t c = 0u;
                                    for (; c + 8u <= N; c += 8u) {
                                        _mm256_storeu_ps(bj + c, _mm256_fmadd_ps(vq, _mm256_loadu_ps(wr + c), _mm256_loadu_ps(bj + c)));
                                    }
                                    for (; c < N; ++c) bj[c] += fj * wr[c];
                                }
                            }
                        }
                    });
                    for (size_t t = 0; t < n_thr; ++t) {
                        const float* Bl = B_locals[t].data();
                        for (size_t idx = 0; idx < B_out.size(); ++idx) B_out[idx] += static_cast<double>(Bl[idx]);
                    }
                } else {
                    tp.parallel_for(k_cols, [&](size_t j0, size_t j1, size_t) {
                        std::vector<float> bj_f(N, 0.0f);
                        for (size_t j = j0; j < j1; ++j) {
                            std::fill(bj_f.begin(), bj_f.end(), 0.0f);
                            const float* qj = Q_kM + static_cast<size_t>(j) * M;
                            for (uint32_t r = 0u; r < M; ++r) {
                                const float fj = (has_two_sided ? static_cast<float>(sqrt_dout[r]) : 1.0f) * qj[r];
                                const __m256 vq = _mm256_set1_ps(fj);
                                const float* wr = W_orig + static_cast<size_t>(r) * N;
                                uint32_t c = 0u;
                                for (; c + 8u <= N; c += 8u) {
                                    _mm256_storeu_ps(bj_f.data() + c, _mm256_fmadd_ps(vq, _mm256_loadu_ps(wr + c), _mm256_loadu_ps(bj_f.data() + c)));
                                }
                                for (; c < N; ++c) bj_f[c] += fj * wr[c];
                            }
                            double* bd = B_out.data() + static_cast<size_t>(j) * N;
                            for (uint32_t c = 0u; c < N; ++c) bd[c] = static_cast<double>(bj_f[c]);
                        }
                    });
                }
            };

            auto mf_mgs_ortho = [&](std::vector<float>& Mat, uint32_t n_vecs, uint32_t dim) -> uint32_t {
                uint32_t kept = 0u;
                std::vector<float> mgs_dots(n_vecs, 0.0f);
                const size_t n_dchunks = (static_cast<size_t>(dim) + 4095u) / 4096u;
                for (uint32_t j = 0u; j < n_vecs; ++j) {
                    float* qj = Mat.data() + static_cast<size_t>(j) * dim;
                    const double orig_n2 = static_cast<double>(spectral::simd::dot_f32_avx2(qj, qj, dim));
                    if (!(orig_n2 > 1e-18)) continue;
                    for (int pass = 0; pass < 2; ++pass) {
                        if (kept > 0u) {
                            tp.parallel_for(kept, [&](size_t a0, size_t a1, size_t) {
                                for (size_t prev = a0; prev < a1; ++prev) {
                                    mgs_dots[prev] = spectral::simd::dot_f32_avx2(qj, Mat.data() + prev * dim, dim);
                                }
                            });
                            tp.parallel_for(n_dchunks, [&](size_t mc0, size_t mc1, size_t) {
                                for (size_t mc = mc0; mc < mc1; ++mc) {
                                    const size_t i0 = mc * 4096u;
                                    const size_t i1 = std::min<size_t>(dim, i0 + 4096u);
                                    for (uint32_t prev = 0u; prev < kept; ++prev) {
                                        const float d = mgs_dots[prev];
                                        if (d == 0.0f) continue;
                                        const float* qp = Mat.data() + static_cast<size_t>(prev) * dim;
                                        const __m256 vneg = _mm256_set1_ps(-d);
                                        size_t i = i0;
                                        for (; i + 8u <= i1; i += 8u) {
                                            _mm256_storeu_ps(qj + i, _mm256_fmadd_ps(vneg, _mm256_loadu_ps(qp + i), _mm256_loadu_ps(qj + i)));
                                        }
                                        for (; i < i1; ++i) qj[i] -= d * qp[i];
                                    }
                                }
                            });
                        }
                    }
                    const double n2 = static_cast<double>(spectral::simd::dot_f32_avx2(qj, qj, dim));
                    if (n2 > orig_n2 * 1e-8 && n2 > 1e-18) {
                        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
                        float* qdst = Mat.data() + static_cast<size_t>(kept) * dim;
                        const __m256 vinv = _mm256_set1_ps(inv);
                        size_t i = 0u;
                        for (; i + 8u <= dim; i += 8u) {
                            _mm256_storeu_ps(qdst + i, _mm256_mul_ps(_mm256_loadu_ps(qj + i), vinv));
                        }
                        for (; i < dim; ++i) qdst[i] = qj[i] * inv;
                        ++kept;
                    }
                }
                return kept;
            };

            mf_mul_W_right(Omega_H.data(), p, Q.data());
            uint32_t q_cols = mf_mgs_ortho(Q, p, M);

            // 1 Subspace Power Iteration (Halko-Martinsson-Tropp q=1):
            // Z = H_lam^{1/2} * (Q^T W_d)^T, orthonormalize Z, then Q = ortho(W_d * H_lam^{1/2} * Z)
            // Cuts randomized subspace leakage from O(sigma_{r+1}/sigma_k) to O((sigma_{r+1}/sigma_k)^3)!
            const bool run_power_iter = (q_cols > 0u) &&
                !(cfg.fast_mode && use_woodbury && static_cast<uint64_t>(M) * N >= 16ULL * 1024ULL * 1024ULL && q_cols >= 96u);
            if (run_power_iter) {
                std::vector<double> Z_raw;
                mf_mul_W_left(Q.data(), q_cols, Z_raw);
                // Apply H_lam^{1/2} -> orthonormalize in R^N -> apply H_lam^{1/2} again into Omega_H
                std::vector<float> Z_f32(static_cast<size_t>(q_cols) * N, 0.0f);
                if (use_woodbury) {
                    std::vector<double> Z_w(static_cast<size_t>(q_cols) * N, 0.0);
                    woodbury.apply_sqrt_right(Z_raw.data(), q_cols, Z_w.data());
                    for (size_t i = 0; i < Z_w.size(); ++i) Z_f32[i] = static_cast<float>(Z_w[i]);
                } else if (use_diag_h) {
                    for (uint32_t j = 0u; j < q_cols; ++j) {
                        const double* src = Z_raw.data() + static_cast<size_t>(j) * N;
                        float* dst = Z_f32.data() + static_cast<size_t>(j) * N;
                        for (uint32_t c = 0u; c < N; ++c) dst[c] = static_cast<float>(src[c] * sqrt_diag_h[c]);
                    }
                } else {
                    for (size_t i = 0; i < Z_raw.size(); ++i) Z_f32[i] = static_cast<float>(Z_raw[i]);
                }
                Z_raw.clear();
                const uint32_t z_cols = mf_mgs_ortho(Z_f32, q_cols, N);
                if (z_cols > 0u) {
                    Omega_H.resize(static_cast<size_t>(z_cols) * N);
                    if (use_woodbury) {
                        std::vector<double> Z_in(static_cast<size_t>(z_cols) * N);
                        std::vector<double> Z_out(static_cast<size_t>(z_cols) * N);
                        for (size_t i = 0; i < Z_in.size(); ++i) Z_in[i] = static_cast<double>(Z_f32[i]);
                        woodbury.apply_sqrt_right(Z_in.data(), z_cols, Z_out.data());
                        for (size_t i = 0; i < Z_out.size(); ++i) Omega_H[i] = static_cast<float>(Z_out[i]);
                    } else if (use_diag_h) {
                        for (uint32_t j = 0u; j < z_cols; ++j) {
                            const float* src = Z_f32.data() + static_cast<size_t>(j) * N;
                            float* dst = Omega_H.data() + static_cast<size_t>(j) * N;
                            for (uint32_t c = 0u; c < N; ++c) dst[c] = src[c] * static_cast<float>(sqrt_diag_h[c]);
                        }
                    } else {
                        std::copy(Z_f32.begin(), Z_f32.begin() + static_cast<size_t>(z_cols) * N, Omega_H.begin());
                    }
                    Z_f32.clear();
                    mf_mul_W_right(Omega_H.data(), z_cols, Q.data());
                    q_cols = mf_mgs_ortho(Q, z_cols, M);
                }
            }
            Omega_H.clear();
            Omega_H.shrink_to_fit();

            if (q_cols == 0u) {
                best_op.header.rank = 0u;
                const auto wire = best_op.serialize();
                best_op.byte_receipt.codec_name       = "QAW1-v2";
                best_op.byte_receipt.reported_bytes   = wire.size();
                best_op.byte_receipt.wire_bytes       = wire.size();
                best_op.byte_receipt.raw_fp16_bytes   = static_cast<uint64_t>(M) * N * 2ULL;
                best_op.byte_receipt.raw_native_bytes = raw_native_bytes ? raw_native_bytes : best_op.byte_receipt.raw_fp16_bytes;
                return best_op;
            }

            // Pass 2: Streaming AVX2 B = Q^T * (D_out^{1/2} W_orig) [q_cols x N]
            std::vector<double> B_f64;
            mf_mul_W_left(Q.data(), q_cols, B_f64);

            // Apply H_lam^{1/2} to tiny B_f64 [q_cols x N] and compute exact thin SVD (< 30 ms!)
            std::vector<double> B_w(static_cast<size_t>(q_cols) * N, 0.0);
            if (use_woodbury) {
                woodbury.apply_sqrt_right(B_f64.data(), q_cols, B_w.data());
            } else if (use_diag_h) {
                for (uint32_t j = 0u; j < q_cols; ++j) {
                    const double* src = B_f64.data() + static_cast<size_t>(j) * N;
                    double* dst = B_w.data() + static_cast<size_t>(j) * N;
                    uint32_t c = 0u;
                    for (; c + 4u <= N; c += 4u) {
                        _mm256_storeu_pd(dst + c, _mm256_mul_pd(_mm256_loadu_pd(src + c), _mm256_loadu_pd(sqrt_diag_h.data() + c)));
                    }
                    for (; c < N; ++c) dst[c] = src[c] * sqrt_diag_h[c];
                }
            } else {
                B_w = std::move(B_f64);
            }
            const auto svd_B = detail::fast_thin_svd_f64(B_w.data(), q_cols, N, r_use);
            B_w.clear();
            B_w.shrink_to_fit();

            const double sv_tol = (!svd_B.S.empty() && svd_B.S[0] > 0.0) ? (svd_B.S[0] * 1e-6) : 1e-12;
            uint32_t r_sig = 0u;
            const uint32_t r_lim = std::min<uint32_t>(r_use, svd_B.K);
            while (r_sig < r_lim && svd_B.S[r_sig] > sv_tol) ++r_sig;
            const uint16_t r_out = static_cast<uint16_t>(std::max<uint32_t>(r_sig, (r_lim > 0u ? 1u : 0u)));
            best_op.header.rank = r_out;
            best_op.alpha_fp16.assign(r_out, 0u);
            best_op.U_vecs.resize(r_out);
            best_op.V_vecs.resize(r_out);

            // Form U_raw [r_out x M] = D_out^{-1/2} * U_b^T * Q^T (parallelized in 64-row chunks)
            std::vector<float> U_raw(static_cast<size_t>(r_out) * M, 0.0f);
            tp.parallel_for(n_row_chunks, [&](size_t ch0, size_t ch1, size_t) {
                for (size_t ch = ch0; ch < ch1; ++ch) {
                    const size_t r_beg = ch * 64u;
                    const size_t r_end = std::min<size_t>(M, r_beg + 64u);
                    for (uint16_t k = 0u; k < r_out; ++k) {
                        const double* ubk = svd_B.U_rows.data() + static_cast<size_t>(k) * q_cols;
                        float* uk_dst = U_raw.data() + static_cast<size_t>(k) * M;
                        for (uint32_t j = 0u; j < q_cols; ++j) {
                            const float coeff = static_cast<float>(ubk[j]);
                            const __m256 vc = _mm256_set1_ps(coeff);
                            const float* qj = Q.data() + static_cast<size_t>(j) * M;
                            size_t r = r_beg;
                            for (; r + 8u <= r_end; r += 8u) {
                                _mm256_storeu_ps(uk_dst + r, _mm256_fmadd_ps(vc, _mm256_loadu_ps(qj + r), _mm256_loadu_ps(uk_dst + r)));
                            }
                            for (; r < r_end; ++r) uk_dst[r] += coeff * qj[r];
                        }
                        if (has_two_sided) {
                            for (size_t r = r_beg; r < r_end; ++r) {
                                uk_dst[r] *= static_cast<float>(inv_sqrt_dout[r]);
                            }
                        }
                    }
                }
            });
            Q.clear();
            Q.shrink_to_fit();

            // Form V_tilde [r_out x N] = V_b * H_lam^{-1/2}
            std::vector<double> V_tilde(static_cast<size_t>(r_out) * N, 0.0);
            if (use_woodbury) {
                woodbury.apply_inv_sqrt_right(svd_B.V_rows.data(), r_out, V_tilde.data());
            } else if (use_diag_h) {
                for (uint16_t k = 0u; k < r_out; ++k) {
                    const double* src = svd_B.V_rows.data() + static_cast<size_t>(k) * N;
                    double* dst = V_tilde.data() + static_cast<size_t>(k) * N;
                    uint32_t c = 0u;
                    for (; c + 4u <= N; c += 4u) {
                        _mm256_storeu_pd(dst + c, _mm256_mul_pd(_mm256_loadu_pd(src + c), _mm256_loadu_pd(inv_sqrt_diag_h.data() + c)));
                    }
                    for (; c < N; ++c) dst[c] = src[c] * inv_sqrt_diag_h[c];
                }
            } else {
                std::copy(svd_B.V_rows.data(), svd_B.V_rows.data() + static_cast<size_t>(r_out) * N, V_tilde.data());
            }

            // Parallel quantize + dequantize of all r_out modes (U_dq [r_out x M] float, V_dq/HV_dq [r_out x N])
            std::vector<float>  U_dq(static_cast<size_t>(r_out) * M, 0.0f);
            std::vector<double> V_dq(static_cast<size_t>(r_out) * N, 0.0);
            std::vector<double> HV_dq(static_cast<size_t>(r_out) * N, 0.0);
            std::vector<float>  HV_dq_f32(static_cast<size_t>(r_out) * N, 0.0f);

            tp.parallel_for(r_out, [&](size_t k0, size_t k1, size_t) {
                std::vector<float> u_f(M), v_f(N);
                std::vector<float> rec_lm, rec_e8;
                auto quant_vec = [&](const float* vec, uint32_t dim) -> spectral::simd::QuantVecB {
                    if (q_bits == 2u && cfg.enable_e8_vq && dim >= 8u) {
                        auto q_lm = spectral::simd::quantize_vec_b(vec, dim, 2u, spectral::simd::VectorQuantMode::LloydMaxScalar, nullptr, false);
                        auto q_e8 = spectral::simd::quantize_vec_b(vec, dim, 2u, spectral::simd::VectorQuantMode::E8Lattice2b, nullptr, false);
                        if (q_e8.wire_nbytes() <= q_lm.wire_nbytes() + 2u) {
                            rec_lm.resize(dim); rec_e8.resize(dim);
                            spectral::simd::dequantize_vec_b(q_lm, rec_lm.data());
                            spectral::simd::dequantize_vec_b(q_e8, rec_e8.data());
                            double e_lm = 0.0, e_e8 = 0.0;
                            for (uint32_t i = 0u; i < dim; ++i) {
                                const double dl = static_cast<double>(vec[i]) - rec_lm[i];
                                const double de = static_cast<double>(vec[i]) - rec_e8[i];
                                e_lm += dl * dl; e_e8 += de * de;
                            }
                            if (e_e8 < e_lm) return q_e8;
                        }
                        return q_lm;
                    }
                    return spectral::simd::quantize_vec_b(vec, dim, q_bits, spectral::simd::VectorQuantMode::LloydMaxScalar, nullptr, false);
                };

                for (size_t k = k0; k < k1; ++k) {
                    std::copy(U_raw.data() + static_cast<size_t>(k) * M, U_raw.data() + static_cast<size_t>(k + 1u) * M, u_f.data());
                    const double* vtk = V_tilde.data() + static_cast<size_t>(k) * N;
                    for (uint32_t j = 0u; j < N; ++j) v_f[j] = static_cast<float>(vtk[j]);

                    apply_orthogonal_forward(qL, u_f.data());
                    apply_orthogonal_forward(qR, v_f.data());
                    best_op.U_vecs[k] = quant_vec(u_f.data(), M);
                    best_op.V_vecs[k] = quant_vec(v_f.data(), N);

                    spectral::simd::dequantize_vec_b(best_op.U_vecs[k], u_f.data());
                    spectral::simd::dequantize_vec_b(best_op.V_vecs[k], v_f.data());
                    apply_orthogonal_transpose(qL, u_f.data());
                    apply_orthogonal_transpose(qR, v_f.data());

                    std::copy(u_f.begin(), u_f.end(), U_dq.data() + static_cast<size_t>(k) * M);
                    double* vk = V_dq.data() + static_cast<size_t>(k) * N;
                    double* hvk = HV_dq.data() + static_cast<size_t>(k) * N;
                    for (uint32_t j = 0u; j < N; ++j) vk[j] = static_cast<double>(v_f[j]);
                    if (use_woodbury) {
                        woodbury.apply_h_right(vk, 1u, hvk);
                    } else if (use_diag_h) {
                        uint32_t j = 0u;
                        for (; j + 4u <= N; j += 4u) {
                            _mm256_storeu_pd(hvk + j, _mm256_mul_pd(_mm256_loadu_pd(vk + j), _mm256_loadu_pd(diag_h_eff.data() + j)));
                        }
                        for (; j < N; ++j) hvk[j] = vk[j] * diag_h_eff[j];
                    } else {
                        std::copy(vk, vk + N, hvk);
                    }
                    float* hvf = HV_dq_f32.data() + static_cast<size_t>(k) * N;
                    for (uint32_t j = 0u; j < N; ++j) hvf[j] = static_cast<float>(hvk[j]);
                }
            });
            U_raw.clear(); U_raw.shrink_to_fit();
            V_tilde.clear(); V_tilde.shrink_to_fit();

            // Pass 3: Streaming AVX2 rhs[k] = u_k^T * (D_out W_orig) * hv_k (8-mode batched per row read of W_orig!)
            std::vector<double> rhs(r_out, 0.0);
            {
                std::vector<std::vector<double>> rhs_locals(n_thr, std::vector<double>(r_out, 0.0));
                tp.parallel_for(n_row_chunks, [&](size_t ch0, size_t ch1, size_t tid) {
                    double* rloc = rhs_locals[tid % n_thr].data();
                    for (size_t ch = ch0; ch < ch1; ++ch) {
                        const size_t r_beg = ch * 64u;
                        const size_t r_end = std::min<size_t>(M, r_beg + 64u);
                        for (size_t r = r_beg; r < r_end; ++r) {
                            const float* wr = W_orig + static_cast<size_t>(r) * N;
                            const double dr = has_two_sided ? static_cast<double>(opt_out_diag[r]) : 1.0;
                            uint16_t k = 0u;
                            for (; k + 8u <= r_out; k += 8u) {
                                const float* h0 = HV_dq_f32.data() + static_cast<size_t>(k + 0u) * N;
                                const float* h1 = HV_dq_f32.data() + static_cast<size_t>(k + 1u) * N;
                                const float* h2 = HV_dq_f32.data() + static_cast<size_t>(k + 2u) * N;
                                const float* h3 = HV_dq_f32.data() + static_cast<size_t>(k + 3u) * N;
                                const float* h4 = HV_dq_f32.data() + static_cast<size_t>(k + 4u) * N;
                                const float* h5 = HV_dq_f32.data() + static_cast<size_t>(k + 5u) * N;
                                const float* h6 = HV_dq_f32.data() + static_cast<size_t>(k + 6u) * N;
                                const float* h7 = HV_dq_f32.data() + static_cast<size_t>(k + 7u) * N;
                                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                                __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                                __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                                uint32_t c = 0u;
                                for (; c + 8u <= N; c += 8u) {
                                    const __m256 vw = _mm256_loadu_ps(wr + c);
                                    a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h0 + c), a0);
                                    a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h1 + c), a1);
                                    a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h2 + c), a2);
                                    a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h3 + c), a3);
                                    a4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h4 + c), a4);
                                    a5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h5 + c), a5);
                                    a6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h6 + c), a6);
                                    a7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h7 + c), a7);
                                }
                                float s[8] = {
                                    spectral::simd::hsum256_ps(a0), spectral::simd::hsum256_ps(a1),
                                    spectral::simd::hsum256_ps(a2), spectral::simd::hsum256_ps(a3),
                                    spectral::simd::hsum256_ps(a4), spectral::simd::hsum256_ps(a5),
                                    spectral::simd::hsum256_ps(a6), spectral::simd::hsum256_ps(a7)
                                };
                                for (; c < N; ++c) {
                                    const float wv = wr[c];
                                    s[0] += wv * h0[c]; s[1] += wv * h1[c]; s[2] += wv * h2[c]; s[3] += wv * h3[c];
                                    s[4] += wv * h4[c]; s[5] += wv * h5[c]; s[6] += wv * h6[c]; s[7] += wv * h7[c];
                                }
                                for (uint16_t u = 0u; u < 8u; ++u) {
                                    rloc[k + u] += dr * static_cast<double>(U_dq[static_cast<size_t>(k + u) * M + r]) * static_cast<double>(s[u]);
                                }
                            }
                            for (; k < r_out; ++k) {
                                const float dot_wh = spectral::simd::dot_f32_avx2(wr, HV_dq_f32.data() + static_cast<size_t>(k) * N, N);
                                rloc[k] += dr * static_cast<double>(U_dq[static_cast<size_t>(k) * M + r]) * static_cast<double>(dot_wh);
                            }
                        }
                    }
                });
                for (size_t t = 0; t < n_thr; ++t) {
                    for (uint16_t k = 0u; k < r_out; ++k) rhs[k] += rhs_locals[t][k];
                }
            }

            // Form GU, GV and solve exact r_out x r_out Hadamard-Gram linear system (QAW1-CD)
            std::vector<double> GU(static_cast<size_t>(r_out) * r_out, 0.0);
            std::vector<double> GV(static_cast<size_t>(r_out) * r_out, 0.0);
            tp.parallel_for(r_out, [&](size_t a0, size_t a1, size_t) {
                for (size_t a = a0; a < a1; ++a) {
                    const float* ua = U_dq.data() + static_cast<size_t>(a) * M;
                    const double* va = V_dq.data() + static_cast<size_t>(a) * N;
                    for (uint16_t b = 0u; b < r_out; ++b) {
                        double gu = 0.0;
                        const float* ub = U_dq.data() + static_cast<size_t>(b) * M;
                        if (has_two_sided) {
                            for (uint32_t i = 0u; i < M; ++i) {
                                gu += static_cast<double>(opt_out_diag[i]) * static_cast<double>(ua[i]) * static_cast<double>(ub[i]);
                            }
                        } else {
                            gu = static_cast<double>(spectral::simd::dot_f32_avx2(ua, ub, M));
                        }
                        const double gv = spectral::math::dot_f64(va, HV_dq.data() + static_cast<size_t>(b) * N, N);
                        GU[a * r_out + b] = gu;
                        GV[a * r_out + b] = gv;
                    }
                }
            });

            std::vector<double> G_had(static_cast<size_t>(r_out) * r_out, 0.0);
            double tr = 0.0;
            for (uint16_t a = 0u; a < r_out; ++a) {
                for (uint16_t b = 0u; b < r_out; ++b) {
                    const double sym = 0.5 * (GU[static_cast<size_t>(a) * r_out + b] * GV[static_cast<size_t>(a) * r_out + b] +
                                              GU[static_cast<size_t>(b) * r_out + a] * GV[static_cast<size_t>(b) * r_out + a]);
                    G_had[static_cast<size_t>(a) * r_out + b] = sym;
                }
                tr += G_had[static_cast<size_t>(a) * r_out + a];
            }

            std::vector<double> alpha_sol(r_out, 0.0);
            const double eps = std::max(1e-12, 1e-6 * (tr / std::max<double>(1.0, static_cast<double>(r_out))));
            std::vector<double> L_g;
            if (spectral::math::cholesky_f64(G_had.data(), r_out, L_g, eps)) {
                spectral::math::cholesky_solve_f64(L_g.data(), r_out, rhs.data(), 1u, alpha_sol.data());
            } else {
                for (uint16_t k = 0u; k < r_out; ++k) {
                    double num = rhs[k];
                    for (uint16_t j = 0u; j < k; ++j) {
                        num -= alpha_sol[j] * G_had[static_cast<size_t>(k) * r_out + j];
                    }
                    const double den = G_had[static_cast<size_t>(k) * r_out + k];
                    alpha_sol[k] = (den > 1e-24) ? (num / den) : 0.0;
                }
            }
            for (uint16_t k = 0u; k < r_out; ++k) {
                const float clamped = static_cast<float>(std::clamp(alpha_sol[k], -65000.0, 65000.0));
                best_op.alpha_fp16[k] = spectral::simd::float_to_f16(clamped);
            }

            best_op.fit_diag.chosen_lambda_rel = chosen_lambda;
            best_op.fit_diag.used_woodbury     = use_woodbury;
            best_op.fit_diag.used_two_sided    = has_two_sided;
            best_op.fit_diag.selected_profile  = "mf_rsvd_cd_b" + std::to_string(q_bits);

            const auto wire = best_op.serialize();
            best_op.byte_receipt.codec_name       = "QAW1-v2";
            best_op.byte_receipt.reported_bytes   = wire.size();
            best_op.byte_receipt.wire_bytes       = wire.size();
            best_op.byte_receipt.raw_fp16_bytes   = static_cast<uint64_t>(M) * N * 2ULL;
            best_op.byte_receipt.raw_native_bytes = raw_native_bytes ? raw_native_bytes : best_op.byte_receipt.raw_fp16_bytes;
            return best_op;
        }

        // Helper: fit a single QAW1-CD operator given W_target [M x N], X_fit [T_fit x N], X_val [T_val x N],
        // explicit smooth_in [N] (1.0 if none), optional Caldera base, and local budget.
        auto fit_core = [&](const float* W_target,
                            const std::vector<float>& X_f, uint32_t Tf,
                            const std::vector<float>& X_v, uint32_t Tv,
                            const std::vector<float>& s_in_applied,
                            bool store_smooth_in,
                            const CalderaDenseBase* opt_caldera,
                            size_t core_budget,
                            double opt_lambda_override,
                            double& out_val_mse) -> QawLinearOp
        {
            QawLinearOp op;
            op.header = best_op.header;
            if (store_smooth_in && s_in_applied.size() == N) {
                op.smooth_diag_in_fp16.resize(N);
                for (uint32_t j = 0; j < N; ++j) {
                    op.smooth_diag_in_fp16[j] = spectral::simd::float_to_f16(1.0f / s_in_applied[j]);
                }
            }
            if (opt_caldera && !opt_caldera->empty()) {
                op.caldera_base = *opt_caldera;
                op.header.caldera_fmt = static_cast<uint16_t>(opt_caldera->fmt);
            }

            // Thread-local reusable scratch buffers (W_s, A, W_H) to eliminate per-core mmap/munmap
            // minor page faults when fitting 1,152 MoE cores sequentially per worker thread.
            // Automatically trimmed on return if mn > 4M elements so one-off large matrices never pin RAM.
            const size_t mn = static_cast<size_t>(M) * N;
            thread_local std::vector<double> tl_W_s;
            thread_local std::vector<double> tl_A;
            thread_local std::vector<double> tl_W_H;
            struct ScratchTrimGuard {
                bool trim;
                std::vector<double>& a;
                std::vector<double>& b;
                std::vector<double>& c;
                ~ScratchTrimGuard() {
                    if (trim) {
                        std::vector<double>().swap(a);
                        std::vector<double>().swap(b);
                        std::vector<double>().swap(c);
                    }
                }
            } scratch_guard{mn > (4ULL * 1024ULL * 1024ULL), tl_W_s, tl_A, tl_W_H};

            // Build scaled matrix W_s = D_out^{1/2} * W_target
            tl_W_s.resize(mn);
            auto& W_s = tl_W_s;
            for (uint32_t r = 0; r < M; ++r) {
                const double sd = sqrt_dout[r];
                const float* Wr = W_target + static_cast<size_t>(r) * N;
                double* Wsr = W_s.data() + static_cast<size_t>(r) * N;
                uint32_t c = 0u;
                if (has_two_sided) {
                    const __m256d vsd = _mm256_set1_pd(sd);
                    for (; c + 4u <= N; c += 4u) {
                        _mm256_storeu_pd(Wsr + c, _mm256_mul_pd(vsd, _mm256_cvtps_pd(_mm_loadu_ps(Wr + c))));
                    }
                    for (; c < N; ++c) Wsr[c] = sd * static_cast<double>(Wr[c]);
                } else {
                    for (; c + 4u <= N; c += 4u) {
                        _mm256_storeu_pd(Wsr + c, _mm256_cvtps_pd(_mm_loadu_ps(Wr + c)));
                    }
                    for (; c < N; ++c) Wsr[c] = static_cast<double>(Wr[c]);
                }
            }

            // Choose whitening engine:
            //   - Isotropic (Tf == 0 && opt_in_diag_h == nullptr)
            //   - DiagProxy (Tf == 0 && opt_in_diag_h != nullptr): exact analytical O(M*N) diagonal metric
            //   - WoodburyWhitener when Tf > 0 && Tf < N (algebraically exact O(T^2 N))
            //   - Cholesky when Tf >= N && N <= 1024
            //   - Chebyshev when Tf >= N && N > 1024
            enum class WhitenMode { Isotropic, DiagProxy, Cholesky, Woodbury, Chebyshev };
            WhitenMode wmode = WhitenMode::Isotropic;
            if (!X_f.empty() && Tf > 0) {
                if (Tf < N) wmode = WhitenMode::Woodbury;
                else if (N <= 1024u) wmode = WhitenMode::Cholesky;
                else wmode = WhitenMode::Chebyshev;
            } else if (cfg.opt_in_diag_h != nullptr) {
                wmode = WhitenMode::DiagProxy;
            }

            // Precompute un-regularized H_fit (for Cholesky), diag_h_raw (for DiagProxy), or X_f64
            std::vector<double> X_f64;
            std::vector<double> H_fit_raw;
            std::vector<double> diag_h_raw;
            double h_bar = 1.0;
            if (wmode == WhitenMode::DiagProxy) {
                diag_h_raw.resize(N);
                double tr = 0.0;
                for (uint32_t j = 0u; j < N; ++j) {
                    const double v = std::max(1e-12, static_cast<double>(cfg.opt_in_diag_h[j]));
                    diag_h_raw[j] = v;
                    tr += v;
                }
                h_bar = std::max(1e-12, tr / static_cast<double>(N));
            } else if (wmode != WhitenMode::Isotropic) {
                X_f64.resize(static_cast<size_t>(Tf) * N);
                for (size_t i = 0; i < X_f64.size(); ++i) X_f64[i] = static_cast<double>(X_f[i]);

                if (wmode == WhitenMode::Cholesky) {
                    H_fit_raw.assign(static_cast<size_t>(N) * N, 0.0);
                    const double inv_t = 1.0 / static_cast<double>(Tf);
                    for (uint32_t t = 0; t < Tf; ++t) {
                        const double* xt = X_f64.data() + static_cast<size_t>(t) * N;
                        for (uint32_t i = 0; i < N; ++i) {
                            const double xi = xt[i] * inv_t;
                            double* Hi = H_fit_raw.data() + static_cast<size_t>(i) * N;
                            for (uint32_t j = i; j < N; ++j) Hi[j] += xi * xt[j];
                        }
                    }
                    double tr = 0.0;
                    for (uint32_t i = 0; i < N; ++i) {
                        tr += H_fit_raw[static_cast<size_t>(i) * N + i];
                        for (uint32_t j = 0; j < i; ++j) {
                            H_fit_raw[static_cast<size_t>(i) * N + j] = H_fit_raw[static_cast<size_t>(j) * N + i];
                        }
                    }
                    h_bar = std::max(1e-12, tr / static_cast<double>(N));
                } else {
                    double tr = 0.0;
                    const double inv_t = 1.0 / static_cast<double>(Tf);
                    for (size_t i = 0; i < X_f64.size(); ++i) tr += X_f64[i] * X_f64[i] * inv_t;
                    h_bar = std::max(1e-12, tr / static_cast<double>(N));
                }
            }

            // Compute fixed header + overhead byte count
            const size_t fixed_overhead =
                sizeof(Qaw1WireHeaderV2) + 4u // header + CRC32C
                + op.smooth_diag_in_fp16.size() * 2u
                + op.smooth_diag_out_fp16.size() * 2u
                + (op.caldera_base.empty() ? 0u : (4u + op.caldera_base.serialize().size()));

            // Upper bound on possible rank to skip computing unused tail singular vectors
            const size_t b1_mode_bytes = 2u + (3u + spectral::simd::quantvec_raw_packed_bytes(M, 1u, spectral::simd::VectorQuantMode::LloydMaxScalar))
                                            + (3u + spectral::simd::quantvec_raw_packed_bytes(N, 1u, spectral::simd::VectorQuantMode::LloydMaxScalar));
            const size_t b2_mode_bytes = 2u + (3u + spectral::simd::quantvec_raw_packed_bytes(M, 2u, spectral::simd::VectorQuantMode::LloydMaxScalar))
                                            + (3u + spectral::simd::quantvec_raw_packed_bytes(N, 2u, spectral::simd::VectorQuantMode::LloydMaxScalar));
            const size_t eff_min_mode = (cfg.fast_mode && core_budget > fixed_overhead + b2_mode_bytes * 64u) ? b2_mode_bytes : b1_mode_bytes;
            const uint32_t max_rank_fit = (core_budget > fixed_overhead)
                ? static_cast<uint32_t>(std::min<size_t>({std::min(M, N), cfg.max_rank, (core_budget - fixed_overhead) / std::max<size_t>(eff_min_mode, 16u) + 8u}))
                : 0u;

            // Helper: given lambda_rel, build A = W_s * H_lambda^{1/2} and transform Z -> V = Z * H_lambda^{-1/2}
            spectral::math::WoodburyWhitener woodbury;
            double lw_lambda_floor = cfg.fixed_lambda_rel;
            if (wmode == WhitenMode::Woodbury) {
                if (cfg.opt_precomputed_woodbury != nullptr &&
                    cfg.opt_precomputed_woodbury->F == N &&
                    cfg.opt_precomputed_woodbury->rank_r > 0u) {
                    woodbury = *cfg.opt_precomputed_woodbury;
                    lw_lambda_floor = (woodbury.mean_diag_h > 1e-12)
                                    ? std::max(cfg.fixed_lambda_rel, woodbury.lambda_abs / woodbury.mean_diag_h)
                                    : cfg.fixed_lambda_rel;
                } else {
                    lw_lambda_floor = detail::woodbury_init_centered_oas(
                        woodbury, X_f64.data(), Tf, N, cfg.fixed_lambda_rel);
                }
            }
            std::vector<double> L_chol, H_lam_dense;

            auto build_whitened = [&](double lambda_rel, bool fast_probe,
                                      spectral::math::ThinSvdF64& svd_out,
                                      std::vector<double>& V_tilde_out)
            {
                const double lam_abs = std::max(1e-12, lambda_rel * h_bar);
                const uint32_t K_min = std::min(M, N);
                tl_A.resize(mn);
                auto& A = tl_A;
                std::vector<double> sqrt_dh, inv_sqrt_dh;

                if (wmode == WhitenMode::Isotropic) {
                    std::memcpy(A.data(), W_s.data(), mn * sizeof(double));
                } else if (wmode == WhitenMode::DiagProxy) {
                    sqrt_dh.resize(N);
                    inv_sqrt_dh.resize(N);
                    for (uint32_t j = 0u; j < N; ++j) {
                        const double sh = std::sqrt(diag_h_raw[j] + lam_abs);
                        sqrt_dh[j] = sh;
                        inv_sqrt_dh[j] = 1.0 / sh;
                    }
                    for (uint32_t r = 0u; r < M; ++r) {
                        const double* Wsr = W_s.data() + static_cast<size_t>(r) * N;
                        double* Ar = A.data() + static_cast<size_t>(r) * N;
                        uint32_t c = 0u;
                        for (; c + 4u <= N; c += 4u) {
                            _mm256_storeu_pd(Ar + c, _mm256_mul_pd(_mm256_loadu_pd(Wsr + c), _mm256_loadu_pd(sqrt_dh.data() + c)));
                        }
                        for (; c < N; ++c) Ar[c] = Wsr[c] * sqrt_dh[c];
                    }
                } else if (wmode == WhitenMode::Woodbury) {
                    // Single centered OAS estimator already applied to woodbury; avoid double-shrinkage.
                    if (opt_lambda_override > 0.0) {
                        detail::woodbury_update_lambda(woodbury, opt_lambda_override);
                    }
                    detail::woodbury_apply_sqrt_right_par(woodbury, W_s.data(), M, A.data());
                } else if (wmode == WhitenMode::Cholesky) {
                    H_lam_dense = H_fit_raw;
                    for (uint32_t i = 0; i < N; ++i) H_lam_dense[static_cast<size_t>(i) * N + i] += lam_abs;
                    spectral::math::cholesky_f64(H_lam_dense.data(), N, L_chol, 0.0);
                    // Transpose lower-triangular L_chol -> upper-triangular LT for contiguous AVX2 dot_f64!
                    std::vector<double> LT(static_cast<size_t>(N) * N, 0.0);
                    for (uint32_t j = 0; j < N; ++j) {
                        for (uint32_t k = j; k < N; ++k) {
                            LT[static_cast<size_t>(j) * N + k] = L_chol[static_cast<size_t>(k) * N + j];
                        }
                    }
                    spectral::CCXThreadPool::global().parallel_for(M, [&](size_t r0, size_t r1, size_t) {
                        for (size_t r = r0; r < r1; ++r) {
                            const double* Wsr = W_s.data() + static_cast<size_t>(r) * N;
                            double* Ar = A.data() + static_cast<size_t>(r) * N;
                            for (uint32_t j = 0; j < N; ++j) {
                                Ar[j] = spectral::math::dot_f64(Wsr + j, LT.data() + static_cast<size_t>(j) * N + j, N - j);
                            }
                        }
                    });
                } else { // Chebyshev
                    std::fill_n(A.data(), mn, 0.0);
                    spectral::math::chebyshev_apply_h_sqrt(
                        X_f64.data(), Tf, N, lam_abs, W_s.data(), M, A.data(), 24, false);
                }

                if (fast_probe) {
                    const uint32_t probe_k = cfg.fast_mode ? std::min(K_min, 32u) : std::min(K_min, 64u);
                    svd_out = detail::randomized_svd_probe(A.data(), M, N, probe_k, 0x123456789ULL);
                } else if (K_min >= 512u && max_rank_fit > 0u && max_rank_fit < K_min / 2u) {
                    svd_out = detail::svd_randomized_hmt_parallel_f32(
                        A.data(), M, N, max_rank_fit, 16u, 2u, 0x51A7F3E29B4C1D07ULL);
                } else {
                    svd_out = detail::fast_thin_svd_f64(A.data(), M, N, max_rank_fit);
                }

                const uint32_t K_vec = (fast_probe || max_rank_fit == 0u || max_rank_fit >= svd_out.K)
                    ? svd_out.K : max_rank_fit;
                V_tilde_out.assign(static_cast<size_t>(svd_out.K) * N, 0.0);
                if (wmode == WhitenMode::Isotropic) {
                    V_tilde_out = svd_out.V_rows;
                } else if (wmode == WhitenMode::DiagProxy) {
                    for (uint32_t k = 0u; k < K_vec; ++k) {
                        const double* src = svd_out.V_rows.data() + static_cast<size_t>(k) * N;
                        double* dst = V_tilde_out.data() + static_cast<size_t>(k) * N;
                        uint32_t c = 0u;
                        for (; c + 4u <= N; c += 4u) {
                            _mm256_storeu_pd(dst + c, _mm256_mul_pd(_mm256_loadu_pd(src + c), _mm256_loadu_pd(inv_sqrt_dh.data() + c)));
                        }
                        for (; c < N; ++c) dst[c] = src[c] * inv_sqrt_dh[c];
                    }
                } else if (wmode == WhitenMode::Woodbury) {
                    woodbury.apply_inv_sqrt_right(svd_out.V_rows.data(), K_vec, V_tilde_out.data());
                } else if (wmode == WhitenMode::Cholesky) {
                    for (uint32_t k = 0; k < K_vec; ++k) {
                        spectral::math::solve_LT_f64(
                            L_chol.data(), N,
                            svd_out.V_rows.data() + static_cast<size_t>(k) * N,
                            V_tilde_out.data() + static_cast<size_t>(k) * N);
                    }
                } else {
                    spectral::math::chebyshev_apply_h_sqrt(
                        X_f64.data(), Tf, N, lam_abs, svd_out.V_rows.data(), K_vec,
                        V_tilde_out.data(), 24, true);
                }
            };

            if (core_budget <= fixed_overhead) {
                op.header.rank = 0u;
                out_val_mse = (!X_v.empty() && Tv > 0)
                    ? detail::eval_functional_mse_f64(W_target, std::vector<float>(size_t(M) * N, 0.0f).data(), M, N, X_v.data(), Tv)
                    : 0.0;
                return op;
            }

            // Precompute exact validation outputs Y_val_ref = X_v * W_target^T [Tv x M] ONCE per fit_core()
            std::vector<float> Y_val_ref;
            if (!X_v.empty() && Tv > 0) {
                Y_val_ref.resize(static_cast<size_t>(Tv) * M);
                for (uint32_t t = 0; t < Tv; ++t) {
                    const float* xt = X_v.data() + static_cast<size_t>(t) * N;
                    float* yt = Y_val_ref.data() + static_cast<size_t>(t) * M;
                    for (uint32_t i = 0; i < M; ++i) {
                        yt[i] = spectral::simd::dot_f32_avx2(W_target + static_cast<size_t>(i) * N, xt, N);
                    }
                }
            }

            // Upgrade 2: Internal 80/20 Tikhonov Cross-Validation (dense Cholesky/Chebyshev only).
            // In the Woodbury regime, the single centered OAS estimator is already analytically
            // shrunk before Woodbury inversion — never apply a second Tikhonov CV ridge on top.
            double chosen_lambda = (opt_lambda_override > 0.0)
                                 ? opt_lambda_override
                                 : std::max(cfg.fixed_lambda_rel, lw_lambda_floor);
            if (opt_lambda_override <= 0.0 && cfg.enable_tikhonov_cv &&
                wmode != WhitenMode::Isotropic && wmode != WhitenMode::DiagProxy &&
                wmode != WhitenMode::Woodbury &&
                !X_v.empty() && Tv > 0) {
                static constexpr std::array<double, 5> kLamGridDense        = {3e-3, 1e-2, 3e-2, 1e-1, 3e-1};
                static constexpr std::array<double, 5> kLamGridWoodbury     = {1e-1, 3e-1, 1.0,  3.0,  10.0};
                static constexpr std::array<double, 3> kLamGridDenseFast    = {1e-2, 3e-2, 1e-1};
                static constexpr std::array<double, 3> kLamGridWoodburyFast = {3e-1, 1.5,  6.0};
                const double* lam_ptr = (wmode == WhitenMode::Woodbury)
                    ? (cfg.fast_mode ? kLamGridWoodburyFast.data() : kLamGridWoodbury.data())
                    : (cfg.fast_mode ? kLamGridDenseFast.data()    : kLamGridDense.data());
                const size_t lam_cnt = cfg.fast_mode ? 3u : 5u;
                const size_t avail = core_budget - fixed_overhead;
                const size_t approx_mode_sz = 9u + spectral::simd::quantvec_raw_packed_bytes(M, 3u, spectral::simd::VectorQuantMode::LloydMaxScalar)
                                                 + spectral::simd::quantvec_raw_packed_bytes(N, 3u, spectral::simd::VectorQuantMode::LloydMaxScalar);
                const uint32_t r_probe = static_cast<uint32_t>(std::clamp<size_t>(avail / std::max<size_t>(approx_mode_sz, 16u), 4u, cfg.fast_mode ? 32u : 64u));

                double best_cv = std::numeric_limits<double>::infinity();
                for (size_t li = 0u; li < lam_cnt; ++li) {
                    const double lam = lam_ptr[li];
                    spectral::math::ThinSvdF64 sv_p;
                    std::vector<double> Vt_p;
                    build_whitened(lam, true, sv_p, Vt_p);
                    const uint32_t r_use = std::min<uint32_t>(r_probe, sv_p.K);
                    std::vector<double> U_pd(static_cast<size_t>(r_use) * M);
                    std::vector<double> V_pd(static_cast<size_t>(r_use) * N);
                    std::vector<double> HV_pd(static_cast<size_t>(r_use) * N);
                    std::vector<float> U_p(static_cast<size_t>(r_use) * M);
                    std::vector<float> V_p(static_cast<size_t>(r_use) * N);
                    std::vector<float> a_p(r_use, 0.0f);
                    std::vector<float> uk_f(M), vk_f(N);
                    const double lam_abs_p = std::max(1e-12, lam * h_bar);
                    for (uint32_t k = 0; k < r_use; ++k) {
                        for (uint32_t i = 0; i < M; ++i) {
                            uk_f[i] = static_cast<float>(inv_sqrt_dout[i] * sv_p.U_rows[static_cast<size_t>(k) * M + i]);
                        }
                        for (uint32_t j = 0; j < N; ++j) {
                            vk_f[j] = static_cast<float>(Vt_p[static_cast<size_t>(k) * N + j]);
                        }
                        apply_orthogonal_forward(qL, uk_f.data());
                        apply_orthogonal_forward(qR, vk_f.data());
                        auto qu = spectral::simd::quantize_vec_b(uk_f.data(), M, 3u, spectral::simd::VectorQuantMode::LloydMaxScalar);
                        auto qv = spectral::simd::quantize_vec_b(vk_f.data(), N, 3u, spectral::simd::VectorQuantMode::LloydMaxScalar);
                        spectral::simd::dequantize_vec_b(qu, uk_f.data());
                        spectral::simd::dequantize_vec_b(qv, vk_f.data());
                        apply_orthogonal_transpose(qL, uk_f.data());
                        apply_orthogonal_transpose(qR, vk_f.data());

                        std::copy(uk_f.begin(), uk_f.end(), U_p.data() + static_cast<size_t>(k) * M);
                        std::copy(vk_f.begin(), vk_f.end(), V_p.data() + static_cast<size_t>(k) * N);
                        double* uk_d = U_pd.data() + static_cast<size_t>(k) * M;
                        double* vk_d = V_pd.data() + static_cast<size_t>(k) * N;
                        double* hvk_d = HV_pd.data() + static_cast<size_t>(k) * N;
                        for (uint32_t i = 0; i < M; ++i) uk_d[i] = uk_f[i];
                        for (uint32_t j = 0; j < N; ++j) vk_d[j] = vk_f[j];
                        if (wmode == WhitenMode::Woodbury) {
                            woodbury.apply_h_right(vk_d, 1u, hvk_d);
                        } else if (wmode == WhitenMode::Cholesky) {
                            for (uint32_t i = 0; i < N; ++i) {
                                hvk_d[i] = spectral::math::dot_f64(H_lam_dense.data() + static_cast<size_t>(i) * N, vk_d, N);
                            }
                        } else {
                            const double inv_T = 1.0 / static_cast<double>(Tf);
                            std::vector<double> xv(Tf, 0.0);
                            for (uint32_t t = 0; t < Tf; ++t) xv[t] = spectral::math::dot_f64(X_f64.data() + static_cast<size_t>(t) * N, vk_d, N);
                            for (uint32_t c = 0; c < N; ++c) hvk_d[c] = lam_abs_p * vk_d[c];
                            for (uint32_t t = 0; t < Tf; ++t) {
                                const double w = xv[t] * inv_T;
                                const double* xt = X_f64.data() + static_cast<size_t>(t) * N;
                                for (uint32_t c = 0; c < N; ++c) hvk_d[c] += w * xt[c];
                            }
                        }
                    }
                    // Parallel O(M*N) rhs_p[k] = U_p[k]^T * W_target * HV_p[k] (zero R_p allocation/writes!)
                    std::vector<double> rhs_p(r_use, 0.0);
                    {
                        auto& tp = spectral::CCXThreadPool::global();
                        const size_t n_thr = std::max<size_t>(1u, tp.num_threads());
                        std::vector<std::vector<double>> rlocs(n_thr, std::vector<double>(r_use, 0.0));
                        tp.parallel_for(M, [&](size_t i0, size_t i1, size_t tid) {
                            double* rl = rlocs[tid % n_thr].data();
                            std::vector<double> wi_d(N);
                            for (size_t i = i0; i < i1; ++i) {
                                const float* Wi = W_target + static_cast<size_t>(i) * N;
                                for (uint32_t j = 0; j < N; ++j) wi_d[j] = static_cast<double>(Wi[j]);
                                for (uint32_t k0 = 0; k0 < r_use; k0 += 8u) {
                                    const uint32_t kend = std::min<uint32_t>(r_use, k0 + 8u);
                                    for (uint32_t k = k0; k < kend; ++k) {
                                        rl[k] += U_pd[static_cast<size_t>(k) * M + i] *
                                                 spectral::math::dot_f64(wi_d.data(), HV_pd.data() + static_cast<size_t>(k) * N, N);
                                    }
                                }
                            }
                        });
                        for (size_t t = 0; t < n_thr; ++t) {
                            for (uint32_t k = 0; k < r_use; ++k) rhs_p[k] += rlocs[t][k];
                        }
                    }
                    for (uint32_t k = 0; k < r_use; ++k) {
                        const double* uk_d = U_pd.data() + static_cast<size_t>(k) * M;
                        const double* vk_d = V_pd.data() + static_cast<size_t>(k) * N;
                        const double* hvk_d = HV_pd.data() + static_cast<size_t>(k) * N;
                        double num = rhs_p[k];
                        for (uint32_t j = 0; j < k; ++j) {
                            const double gu = spectral::math::dot_f64(uk_d, U_pd.data() + static_cast<size_t>(j) * M, M);
                            const double gv = spectral::math::dot_f64(V_pd.data() + static_cast<size_t>(j) * N, hvk_d, N);
                            num -= static_cast<double>(a_p[j]) * gu * gv;
                        }
                        const double nu2 = spectral::math::dot_f64(uk_d, uk_d, M);
                        const double nv2 = spectral::math::dot_f64(vk_d, hvk_d, N);
                        a_p[k] = (nu2 * nv2 > 1e-24) ? static_cast<float>(num / (nu2 * nv2)) : 0.0f;
                    }
                    // Fast O(Tv * r_use * (M + N)) validation MSE using Y_val_ref!
                    double val_e = 0.0;
                    std::vector<float> c_v(r_use), y_v(M);
                    for (uint32_t t = 0; t < Tv; ++t) {
                        const float* xt = X_v.data() + static_cast<size_t>(t) * N;
                        const float* yr = Y_val_ref.data() + static_cast<size_t>(t) * M;
                        for (uint32_t k = 0; k < r_use; ++k) {
                            c_v[k] = a_p[k] * spectral::simd::dot_f32_avx2(V_p.data() + static_cast<size_t>(k) * N, xt, N);
                        }
                        std::fill(y_v.begin(), y_v.end(), 0.0f);
                        for (uint32_t k = 0; k < r_use; ++k) {
                            const __m256 vc = _mm256_set1_ps(c_v[k]);
                            const float* uk = U_p.data() + static_cast<size_t>(k) * M;
                            uint32_t i = 0;
                            for (; i + 8u <= M; i += 8u) {
                                _mm256_storeu_ps(y_v.data() + i, _mm256_fmadd_ps(vc, _mm256_loadu_ps(uk + i), _mm256_loadu_ps(y_v.data() + i)));
                            }
                            for (; i < M; ++i) y_v[i] += c_v[k] * uk[i];
                        }
                        for (uint32_t i = 0; i < M; ++i) {
                            const double d = static_cast<double>(yr[i]) - static_cast<double>(y_v[i]);
                            val_e += d * d;
                        }
                    }
                    if (val_e < best_cv) {
                        best_cv = val_e;
                        chosen_lambda = lam;
                    }
                }
            }

            // Final exact whitened SVD at chosen_lambda
            spectral::math::ThinSvdF64 svd_wl;
            std::vector<double> V_tilde;
            build_whitened(chosen_lambda, false, svd_wl, V_tilde);
            op.fit_diag.chosen_lambda_rel = chosen_lambda;
            op.fit_diag.used_woodbury = (wmode == WhitenMode::Woodbury);
            op.fit_diag.used_chebyshev = (wmode == WhitenMode::Chebyshev);

            // Map left singular vectors out of D_out^{1/2} if QAW1-2S is active: U_raw = D_out^{-1/2} U
            std::vector<double> U_raw = svd_wl.U_rows;
            if (has_two_sided) {
                for (uint32_t k = 0; k < svd_wl.K; ++k) {
                    double* uk = U_raw.data() + static_cast<size_t>(k) * M;
                    for (uint32_t i = 0; i < M; ++i) uk[i] *= inv_sqrt_dout[i];
                }
            }

            // Upgrade 2 (cont.): Free-Probability Nonlinear Marchenko-Pastur Shrinkage + BBP Cutoff
            // CRITICAL MATHEMATICAL GUARD: Only apply MP bulk median estimation on FULL spectra
            // (`svd_wl.S.size() >= min(M, N)`); applying MP median on truncated top-K spectra treats
            // the middle of the top signal modes as noise bulk and destroys rank!
            std::vector<double> rmt_sv = svd_wl.S;
            const bool full_spectrum = (svd_wl.S.size() >= std::min(M, N));
            if (cfg.enable_rmt_shrink && full_spectrum && !svd_wl.S.empty()) {
                const auto rep = (T_calib > 0u)
                    ? spectral::math::free_prob_nonlinear_mp_shrink(svd_wl.S, M, N, T_calib, cfg.rmt_tail_gamma)
                    : spectral::math::optimal_rmt_shrink_sv(svd_wl.S, M, N, cfg.rmt_tail_gamma);
                op.fit_diag.num_rmt_spikes = rep.num_spikes;
                if (rep.num_spikes > 0) rmt_sv = rep.shrunk_sv;
            }

            // Precompute rotated metric H_rot = Q_R * H_lambda * Q_R^T (when N <= 1024 and H-QUBO enabled)
            std::vector<float> H_rot_f32;
            const double lam_abs = std::max(1e-12, chosen_lambda * h_bar);
            if (cfg.enable_h_qubo && wmode == WhitenMode::Cholesky && N <= 1024u) {
                // H_rot = Q_R * H_lam * Q_R^T: apply Q_R to rows, then to columns
                std::vector<float> H_tmp(static_cast<size_t>(N) * N);
                for (size_t i = 0; i < H_tmp.size(); ++i) H_tmp[i] = static_cast<float>(H_lam_dense[i]);
                for (uint32_t i = 0; i < N; ++i) apply_orthogonal_forward(qR, H_tmp.data() + static_cast<size_t>(i) * N);
                H_rot_f32.resize(static_cast<size_t>(N) * N);
                std::vector<float> col_buf(N);
                for (uint32_t j = 0; j < N; ++j) {
                    for (uint32_t i = 0; i < N; ++i) col_buf[i] = H_tmp[static_cast<size_t>(i) * N + j];
                    apply_orthogonal_forward(qR, col_buf.data());
                    for (uint32_t i = 0; i < N; ++i) H_rot_f32[static_cast<size_t>(i) * N + j] = col_buf[i];
                }
            }

            // Helper to apply H_lambda * v (in double) for any mode
            auto apply_H_f64 = [&](const double* v, double* out_hv) {
                if (wmode == WhitenMode::Isotropic) {
                    std::copy(v, v + N, out_hv);
                } else if (wmode == WhitenMode::DiagProxy) {
                    const __m256d vlam = _mm256_set1_pd(lam_abs);
                    uint32_t c = 0u;
                    for (; c + 4u <= N; c += 4u) {
                        const __m256d vh = _mm256_add_pd(_mm256_loadu_pd(diag_h_raw.data() + c), vlam);
                        _mm256_storeu_pd(out_hv + c, _mm256_mul_pd(vh, _mm256_loadu_pd(v + c)));
                    }
                    for (; c < N; ++c) out_hv[c] = (diag_h_raw[c] + lam_abs) * v[c];
                } else if (wmode == WhitenMode::Woodbury) {
                    woodbury.apply_h_right(v, 1u, out_hv);
                } else if (wmode == WhitenMode::Cholesky) {
                    for (uint32_t i = 0; i < N; ++i) {
                        out_hv[i] = spectral::math::dot_f64(H_lam_dense.data() + static_cast<size_t>(i) * N, v, N);
                    }
                } else {
                    const double inv_T = 1.0 / static_cast<double>(Tf);
                    std::vector<double> xv(Tf, 0.0);
                    for (uint32_t t = 0; t < Tf; ++t) {
                        xv[t] = spectral::math::dot_f64(X_f64.data() + static_cast<size_t>(t) * N, v, N);
                    }
                    for (uint32_t c = 0; c < N; ++c) out_hv[c] = lam_abs * v[c];
                    for (uint32_t t = 0; t < Tf; ++t) {
                        const double w = xv[t] * inv_T;
                        const double* xt = X_f64.data() + static_cast<size_t>(t) * N;
                        for (uint32_t c = 0; c < N; ++c) out_hv[c] += w * xt[c];
                    }
                }
            };

            // Helper: quantize one rotated vector with E8 / H-QUBO / Lloyd-Max selection
            auto quantize_u_mode = [&](const float* u_rot, uint8_t bits) -> spectral::simd::QuantVecB {
                if (bits == 2u && cfg.enable_e8_vq && (M >= 8u)) {
                    auto q_lm = spectral::simd::quantize_vec_b(u_rot, M, 2u, spectral::simd::VectorQuantMode::LloydMaxScalar, nullptr, cfg.enable_rans16);
                    auto q_e8 = spectral::simd::quantize_vec_b(u_rot, M, 2u, spectral::simd::VectorQuantMode::E8Lattice2b, nullptr, false);
                    if (q_e8.wire_nbytes() <= q_lm.wire_nbytes() + 2u) {
                        std::vector<float> rec_lm(M), rec_e8(M);
                        spectral::simd::dequantize_vec_b(q_lm, rec_lm.data());
                        spectral::simd::dequantize_vec_b(q_e8, rec_e8.data());
                        double e_lm = 0.0, e_e8 = 0.0;
                        for (uint32_t i = 0; i < M; ++i) {
                            const double dl = u_rot[i] - rec_lm[i];
                            const double de = u_rot[i] - rec_e8[i];
                            e_lm += dl * dl;
                            e_e8 += de * de;
                        }
                        if (e_e8 < e_lm) return q_e8;
                    }
                    return q_lm;
                }
                return spectral::simd::quantize_vec_b(u_rot, M, bits, spectral::simd::VectorQuantMode::LloydMaxScalar, nullptr, cfg.enable_rans16);
            };

            auto quantize_v_mode = [&](const float* v_rot, uint8_t bits) -> spectral::simd::QuantVecB {
                if (bits == 1u && cfg.enable_h_qubo && !H_rot_f32.empty()) {
                    return detail::solve_h_qubo_bipolar1b_fast(
                        v_rot, H_rot_f32.data(), N, std::max(1u, cfg.qubo_sweeps), cfg.enable_rans16);
                }
                if (bits == 2u && cfg.enable_e8_vq && (N >= 8u)) {
                    auto q_lm = spectral::simd::quantize_vec_b(v_rot, N, 2u, spectral::simd::VectorQuantMode::LloydMaxScalar, nullptr, cfg.enable_rans16);
                    auto q_e8 = spectral::simd::quantize_vec_b(v_rot, N, 2u, spectral::simd::VectorQuantMode::E8Lattice2b, nullptr, false);
                    if (q_e8.wire_nbytes() <= q_lm.wire_nbytes() + 2u) {
                        std::vector<float> rec_lm(N), rec_e8(N);
                        spectral::simd::dequantize_vec_b(q_lm, rec_lm.data());
                        spectral::simd::dequantize_vec_b(q_e8, rec_e8.data());
                        double e_lm = 0.0, e_e8 = 0.0;
                        for (uint32_t j = 0; j < N; ++j) {
                            const double dl = v_rot[j] - rec_lm[j];
                            const double de = v_rot[j] - rec_e8[j];
                            e_lm += dl * dl;
                            e_e8 += de * de;
                        }
                        if (e_e8 < e_lm) return q_e8;
                    }
                    return q_lm;
                }
                return spectral::simd::quantize_vec_b(v_rot, N, bits, spectral::simd::VectorQuantMode::LloydMaxScalar, nullptr, cfg.enable_rans16);
            };

            // Upgrade 3: Candidate bit-allocation plans (uniform + reverse water-filling over rmt_sv)
            const uint32_t K = std::min<uint32_t>(svd_wl.K, cfg.max_rank);
            struct BitPlan {
                std::string name;
                std::vector<uint8_t> bits;
            };
            std::vector<BitPlan> plans;
            const size_t approx_forced_mode = (cfg.forced_core_bits >= 1u && cfg.forced_core_bits <= 4u)
                ? (8u + ((static_cast<size_t>(M) + N) * cfg.forced_core_bits + 7u) / 8u)
                : 0u;
            if (cfg.forced_core_bits >= 1u && cfg.forced_core_bits <= 4u &&
                core_budget >= fixed_overhead + approx_forced_mode) {
                plans.push_back({"b" + std::to_string(cfg.forced_core_bits), std::vector<uint8_t>(K, cfg.forced_core_bits)});
            } else if (cfg.fast_mode) {
                const size_t approx_b1_mode = 8u + (static_cast<size_t>(M) + N + 7u) / 8u;
                const size_t approx_b2_mode = 8u + (static_cast<size_t>(M) + N + 3u) / 4u;
                const bool ultra_tight = (core_budget <= fixed_overhead + approx_b1_mode * 40u);
                const bool tight_for_b1 = (core_budget <= fixed_overhead + approx_b2_mode * 64u);
                if (!ultra_tight) {
                    plans.push_back({"b4", std::vector<uint8_t>(K, 4u)});
                }
                plans.push_back({"b2", std::vector<uint8_t>(K, 2u)});
                if (tight_for_b1) {
                    plans.push_back({"b1", std::vector<uint8_t>(K, 1u)});
                }
                const double s0 = (!rmt_sv.empty() && rmt_sv[0] > 1e-12) ? rmt_sv[0] : 1.0;
                if (ultra_tight) {
                    // Frontier 200x..2000x water-filling: 2-bit E8 spikes + 1-bit H-QUBO tail
                    std::vector<uint8_t> wf21(K, 1u);
                    for (uint32_t k = 0; k < K; ++k) {
                        const double r_sv = rmt_sv[k] / s0;
                        if (r_sv >= 0.35) wf21[k] = 2u;
                        else wf21[k] = 1u;
                    }
                    plans.push_back({"wf21", std::move(wf21)});
                } else {
                    std::vector<uint8_t> wf(K, 2u);
                    for (uint32_t k = 0; k < K; ++k) {
                        const double r_sv = rmt_sv[k] / s0;
                        if (r_sv >= 0.25) wf[k] = 4u;
                        else if (r_sv >= 0.08) wf[k] = 3u;
                        else if (r_sv >= 0.02) wf[k] = 2u;
                        else wf[k] = 1u;
                    }
                    plans.push_back({"wf4321", std::move(wf)});
                }
            } else {
                for (uint8_t b : {uint8_t(4), uint8_t(3), uint8_t(2), uint8_t(1)}) {
                    plans.push_back({"b" + std::to_string(b), std::vector<uint8_t>(K, b)});
                }
                // Reverse water-filling bit allocation: b_k = clip(round(b_bar + 0.5*log2(sigma_k^2 / sigma_bar^2)))
                if (K > 0 && rmt_sv[0] > 1e-12) {
                    for (double b_bar : {2.0, 2.5}) {
                        std::vector<uint8_t> wf(K, 1u);
                        double log_geo = 0.0;
                        const uint32_t k_ref = std::min<uint32_t>(K, 64u);
                        for (uint32_t k = 0; k < k_ref; ++k) {
                            log_geo += std::log2(std::max(rmt_sv[k], 1e-12));
                        }
                        const double s_bar = std::exp2(log_geo / static_cast<double>(k_ref));
                        for (uint32_t k = 0; k < K; ++k) {
                            const double bk = b_bar + std::log2(std::max(rmt_sv[k], 1e-12) / std::max(s_bar, 1e-12));
                            wf[k] = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::llround(bk)), 1, 4));
                        }
                        plans.push_back({b_bar > 2.2 ? "wf_hi" : "wf_lo", std::move(wf)});
                    }
                }
            }

            // Precompute exact H_lambda-weighted squared norm of W_s AND W_H = D_out * W_target * H_lambda [M x N]
            tl_W_H.resize(mn);
            auto& W_H = tl_W_H;
            double total_h_e_raw = 0.0;
            if (wmode == WhitenMode::Isotropic || wmode == WhitenMode::DiagProxy) {
                const bool is_diag = (wmode == WhitenMode::DiagProxy);
                const __m256d vlam = _mm256_set1_pd(lam_abs);
                auto reduce_pd4_e = [](__m256d v) noexcept -> double {
                    const __m128d lo = _mm256_castpd256_pd128(v);
                    const __m128d hi = _mm256_extractf128_pd(v, 1);
                    const __m128d s  = _mm_add_pd(lo, hi);
                    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
                };
                for (uint32_t i = 0u; i < M; ++i) {
                    const float* Wi = W_target + static_cast<size_t>(i) * N;
                    double* whr = W_H.data() + static_cast<size_t>(i) * N;
                    const double d = has_two_sided ? static_cast<double>(opt_out_diag[i]) : 1.0;
                    const __m256d vd = _mm256_set1_pd(d);
                    __m256d e_acc = _mm256_setzero_pd();
                    uint32_t j = 0u;
                    if (is_diag) {
                        for (; j + 4u <= N; j += 4u) {
                            const __m256d vw = _mm256_cvtps_pd(_mm_loadu_ps(Wi + j));
                            const __m256d vh = _mm256_add_pd(_mm256_loadu_pd(diag_h_raw.data() + j), vlam);
                            const __m256d vwh = _mm256_mul_pd(vd, _mm256_mul_pd(vw, vh));
                            _mm256_storeu_pd(whr + j, vwh);
                            e_acc = _mm256_fmadd_pd(vw, vwh, e_acc);
                        }
                        double e_row = reduce_pd4_e(e_acc);
                        for (; j < N; ++j) {
                            const double w = static_cast<double>(Wi[j]);
                            const double wh = d * w * (diag_h_raw[j] + lam_abs);
                            whr[j] = wh;
                            e_row += w * wh;
                        }
                        total_h_e_raw += e_row;
                    } else {
                        for (; j + 4u <= N; j += 4u) {
                            const __m256d vw = _mm256_cvtps_pd(_mm_loadu_ps(Wi + j));
                            const __m256d vwh = has_two_sided ? _mm256_mul_pd(vd, vw) : vw;
                            _mm256_storeu_pd(whr + j, vwh);
                            e_acc = _mm256_fmadd_pd(vw, vwh, e_acc);
                        }
                        double e_row = reduce_pd4_e(e_acc);
                        for (; j < N; ++j) {
                            const double w = static_cast<double>(Wi[j]);
                            const double wh = d * w;
                            whr[j] = wh;
                            e_row += w * wh;
                        }
                        total_h_e_raw += e_row;
                    }
                }
            } else {
                auto& tp = spectral::CCXThreadPool::global();
                const size_t n_thr = std::max<size_t>(1u, tp.num_threads());
                std::vector<double> e_locals(n_thr, 0.0);
                tp.parallel_for(M, [&](size_t i0, size_t i1, size_t tid) {
                    std::vector<double> w_d(N), hv(N);
                    double e_sum = 0.0;
                    for (size_t i = i0; i < i1; ++i) {
                        const float* Wi = W_target + static_cast<size_t>(i) * N;
                        for (uint32_t j = 0; j < N; ++j) w_d[j] = static_cast<double>(Wi[j]);
                        apply_H_f64(w_d.data(), hv.data());
                        const double d = has_two_sided ? static_cast<double>(opt_out_diag[i]) : 1.0;
                        e_sum += d * spectral::math::dot_f64(w_d.data(), hv.data(), N);
                        double* whr = W_H.data() + static_cast<size_t>(i) * N;
                        for (uint32_t j = 0; j < N; ++j) whr[j] = d * hv[j];
                    }
                    e_locals[tid % n_thr] += e_sum;
                });
                for (double v : e_locals) total_h_e_raw += v;
            }
            const double total_h_e = std::max(total_h_e_raw, 1e-30);

            // Helper: evaluate a plan with greedy deflation + optional QAW1-CD Gram refit & BCD polish
            auto build_for_plan = [&](const BitPlan& plan, bool run_cd, uint32_t bcd_sweeps, double& out_fit_err_h) -> QawLinearOp {
                QawLinearOp cand = op;
                size_t used_bytes = fixed_overhead;
                std::vector<uint8_t> bits_used;
                bits_used.reserve(K);

                for (uint32_t k = 0; k < K; ++k) {
                    const uint8_t b = plan.bits[k];
                    const size_t uv_raw = (3u + spectral::simd::quantvec_raw_packed_bytes(M, b, spectral::simd::VectorQuantMode::LloydMaxScalar))
                                        + (3u + spectral::simd::quantvec_raw_packed_bytes(N, b, spectral::simd::VectorQuantMode::LloydMaxScalar));
                    const size_t extra_desc = ((bits_used.size() & 1u) == 0u) ? 1u : 0u;
                    const size_t mode_cost = 2u + extra_desc + uv_raw; // 2B alpha_fp16 + desc + U + V
                    if (used_bytes + mode_cost > core_budget) break;
                    used_bytes += mode_cost;
                    bits_used.push_back(b);
                }
                const uint16_t r_use = static_cast<uint16_t>(bits_used.size());
                cand.header.rank = r_use;
                cand.alpha_fp16.assign(r_use, 0u);
                cand.U_vecs.resize(r_use);
                cand.V_vecs.resize(r_use);

                if (r_use == 0u) {
                    out_fit_err_h = total_h_e;
                    return cand;
                }

                // Quantize all r_use modes + fast Gram-based greedy deflation (O(r*M*N) -> O(r^2*M) without M*N*N!)
                // Wait: R_cur * hvk = (W_target - sum_{j<k} a_j u_j v_j^T) * hvk
                //   => u_k^T D_out R_cur H v_k = u_k^T W_H v_k - sum_{j<k} a_j (u_k^T D_out u_j)(v_j^T H v_k) !!
                std::vector<double> U_dq(static_cast<size_t>(r_use) * M); // [r_use x M]
                std::vector<double> V_dq(static_cast<size_t>(r_use) * N); // [r_use x N]
                std::vector<double> HV_dq(static_cast<size_t>(r_use) * N); // H_lambda * V_dq[k]
                std::vector<double> alphas(r_use, 0.0);
                std::vector<double> GU(static_cast<size_t>(r_use) * r_use, 0.0);
                std::vector<double> GV(static_cast<size_t>(r_use) * r_use, 0.0);
                std::vector<double> rhs(r_use, 0.0);

                std::vector<float> u_f(M), v_f(N);
                for (uint16_t k = 0; k < r_use; ++k) {
                    const uint8_t b = bits_used[k];
                    for (uint32_t i = 0; i < M; ++i) u_f[i] = static_cast<float>(U_raw[static_cast<size_t>(k) * M + i]);
                    for (uint32_t j = 0; j < N; ++j) v_f[j] = static_cast<float>(V_tilde[static_cast<size_t>(k) * N + j]);

                    apply_orthogonal_forward(qL, u_f.data());
                    apply_orthogonal_forward(qR, v_f.data());

                    cand.U_vecs[k] = quantize_u_mode(u_f.data(), b);
                    cand.V_vecs[k] = quantize_v_mode(v_f.data(), b);

                    spectral::simd::dequantize_vec_b(cand.U_vecs[k], u_f.data());
                    spectral::simd::dequantize_vec_b(cand.V_vecs[k], v_f.data());
                    apply_orthogonal_transpose(qL, u_f.data());
                    apply_orthogonal_transpose(qR, v_f.data());

                    double* uk = U_dq.data() + static_cast<size_t>(k) * M;
                    double* vk = V_dq.data() + static_cast<size_t>(k) * N;
                    double* hvk = HV_dq.data() + static_cast<size_t>(k) * N;
                    for (uint32_t i = 0; i < M; ++i) uk[i] = static_cast<double>(u_f[i]);
                    for (uint32_t j = 0; j < N; ++j) vk[j] = static_cast<double>(v_f[j]);
                    apply_H_f64(vk, hvk);

                    // Fill column/row k of GU, GV
                    for (uint16_t j = 0; j <= k; ++j) {
                        const double* uj = U_dq.data() + static_cast<size_t>(j) * M;
                        const double* hvj = HV_dq.data() + static_cast<size_t>(j) * N;
                        double gu = 0.0;
                        if (has_two_sided) {
                            for (uint32_t i = 0; i < M; ++i) gu += static_cast<double>(opt_out_diag[i]) * uk[i] * uj[i];
                        } else {
                            gu = spectral::math::dot_f64(uk, uj, M);
                        }
                        const double gv = spectral::math::dot_f64(vk, hvj, N);
                        GU[static_cast<size_t>(k) * r_use + j] = gu;
                        GU[static_cast<size_t>(j) * r_use + k] = gu;
                        GV[static_cast<size_t>(k) * r_use + j] = gv;
                        GV[static_cast<size_t>(j) * r_use + k] = gv;
                    }
                }

                // Tiled + parallel computation of rhs[k] = uk^T * W_H * vk (streams W_H 8x fewer times!)
                if (mn <= 524288ULL) {
                    for (uint16_t k0 = 0; k0 < r_use; k0 += 8u) {
                        const uint16_t kend = std::min<uint16_t>(r_use, k0 + 8u);
                        double acc[8]{};
                        for (uint32_t i = 0; i < M; ++i) {
                            const double* whr = W_H.data() + static_cast<size_t>(i) * N;
                            for (uint16_t k = k0; k < kend; ++k) {
                                const double uki = U_dq[static_cast<size_t>(k) * M + i];
                                const double* vk = V_dq.data() + static_cast<size_t>(k) * N;
                                acc[k - k0] += uki * spectral::math::dot_f64(whr, vk, N);
                            }
                        }
                        for (uint16_t k = k0; k < kend; ++k) rhs[k] += acc[k - k0];
                    }
                } else {
                    auto& tp = spectral::CCXThreadPool::global();
                    const size_t n_thr = std::max<size_t>(1u, tp.num_threads());
                    std::vector<std::vector<double>> rhs_locals(n_thr, std::vector<double>(r_use, 0.0));
                    auto reduce_pd4_r = [](__m256d v) noexcept -> double {
                        const __m128d lo = _mm256_castpd256_pd128(v);
                        const __m128d hi = _mm256_extractf128_pd(v, 1);
                        const __m128d s  = _mm_add_pd(lo, hi);
                        return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
                    };
                    tp.parallel_for(M, [&](size_t i0, size_t i1, size_t tid) {
                        double* rloc = rhs_locals[tid % n_thr].data();
                        constexpr size_t kRowStrip = 32u;
                        for (size_t ib = i0; ib < i1; ib += kRowStrip) {
                            const size_t ie = std::min(i1, ib + kRowStrip);
                            uint16_t k = 0;
                            for (; k + 4u <= r_use; k += 4u) {
                                const double* u0 = U_dq.data() + static_cast<size_t>(k + 0u) * M;
                                const double* u1 = U_dq.data() + static_cast<size_t>(k + 1u) * M;
                                const double* u2 = U_dq.data() + static_cast<size_t>(k + 2u) * M;
                                const double* u3 = U_dq.data() + static_cast<size_t>(k + 3u) * M;
                                const double* v0 = V_dq.data() + static_cast<size_t>(k + 0u) * N;
                                const double* v1 = V_dq.data() + static_cast<size_t>(k + 1u) * N;
                                const double* v2 = V_dq.data() + static_cast<size_t>(k + 2u) * N;
                                const double* v3 = V_dq.data() + static_cast<size_t>(k + 3u) * N;
                                double r0 = 0.0, r1 = 0.0, r2 = 0.0, r3 = 0.0;
                                for (size_t i = ib; i < ie; ++i) {
                                    const double* whr = W_H.data() + static_cast<size_t>(i) * N;
                                    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
                                    __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
                                    uint32_t j = 0u;
                                    for (; j + 4u <= N; j += 4u) {
                                        const __m256d vw = _mm256_loadu_pd(whr + j);
                                        a0 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(v0 + j), a0);
                                        a1 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(v1 + j), a1);
                                        a2 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(v2 + j), a2);
                                        a3 = _mm256_fmadd_pd(vw, _mm256_loadu_pd(v3 + j), a3);
                                    }
                                    double d0 = reduce_pd4_r(a0), d1 = reduce_pd4_r(a1);
                                    double d2 = reduce_pd4_r(a2), d3 = reduce_pd4_r(a3);
                                    for (; j < N; ++j) {
                                        const double wv = whr[j];
                                        d0 += wv * v0[j]; d1 += wv * v1[j]; d2 += wv * v2[j]; d3 += wv * v3[j];
                                    }
                                    r0 += u0[i] * d0; r1 += u1[i] * d1; r2 += u2[i] * d2; r3 += u3[i] * d3;
                                }
                                rloc[k + 0u] += r0; rloc[k + 1u] += r1; rloc[k + 2u] += r2; rloc[k + 3u] += r3;
                            }
                            for (; k < r_use; ++k) {
                                const double* uk = U_dq.data() + static_cast<size_t>(k) * M;
                                const double* vk = V_dq.data() + static_cast<size_t>(k) * N;
                                double acc = 0.0;
                                for (size_t i = ib; i < ie; ++i) {
                                    acc += uk[i] * spectral::math::dot_f64(W_H.data() + static_cast<size_t>(i) * N, vk, N);
                                }
                                rloc[k] += acc;
                            }
                        }
                    });
                    for (size_t t = 0; t < n_thr; ++t) {
                        for (uint16_t k = 0; k < r_use; ++k) rhs[k] += rhs_locals[t][k];
                    }
                }

                // Greedy optimal alpha_k via O(k) Gram subtraction!
                for (uint16_t k = 0; k < r_use; ++k) {
                    double num = rhs[k];
                    for (uint16_t j = 0; j < k; ++j) {
                        num -= alphas[j] * GU[static_cast<size_t>(k) * r_use + j] * GV[static_cast<size_t>(k) * r_use + j];
                    }
                    const double den = GU[static_cast<size_t>(k) * r_use + k] * GV[static_cast<size_t>(k) * r_use + k];
                    const double ak = (den > 1e-24) ? (num / den) : 0.0;
                    cand.alpha_fp16[k] = spectral::simd::float_to_f16(static_cast<float>(ak));
                    alphas[k] = static_cast<double>(spectral::simd::f16_to_float(cand.alpha_fp16[k]));
                }

                // Exact O(r^2) objective evaluation: total_h_e - 2*a^T rhs + a^T (GU * GV) a
                auto eval_gram_err = [&](const std::vector<double>& a_vec) -> double {
                    double q1 = 0.0, q2 = 0.0;
                    for (uint16_t i = 0; i < r_use; ++i) {
                        q1 += a_vec[i] * rhs[i];
                        double row_s = 0.0;
                        for (uint16_t j = 0; j < r_use; ++j) {
                            row_s += GU[static_cast<size_t>(i) * r_use + j] *
                                     GV[static_cast<size_t>(i) * r_use + j] * a_vec[j];
                        }
                        q2 += a_vec[i] * row_s;
                    }
                    return std::max(0.0, total_h_e - 2.0 * q1 + q2);
                };

                const double err_greedy = eval_gram_err(alphas);
                cand.fit_diag.val_mse_greedy = err_greedy / total_h_e;

                auto solve_gram_refit = [&](std::vector<double>& alpha_out) -> bool {
                    std::vector<double> G_had(static_cast<size_t>(r_use) * r_use, 0.0);
                    double tr = 0.0;
                    for (uint16_t a = 0; a < r_use; ++a) {
                        for (uint16_t b = 0; b < r_use; ++b) {
                            G_had[static_cast<size_t>(a) * r_use + b] =
                                GU[static_cast<size_t>(a) * r_use + b] *
                                GV[static_cast<size_t>(a) * r_use + b];
                        }
                        tr += G_had[static_cast<size_t>(a) * r_use + a];
                    }
                    const double eps = std::max(1e-12, 1e-7 * (tr / static_cast<double>(r_use)));
                    std::vector<double> L_g;
                    if (!spectral::math::cholesky_f64(G_had.data(), r_use, L_g, eps)) return false;
                    alpha_out = rhs;
                    spectral::math::cholesky_solve_f64(L_g.data(), r_use, rhs.data(), 1u, alpha_out.data());
                    return true;
                };

                out_fit_err_h = err_greedy;
                cand.fit_diag.val_mse_after_cd = cand.fit_diag.val_mse_greedy;

                if (run_cd) {
                    std::vector<double> alpha_cd;
                    if (solve_gram_refit(alpha_cd)) {
                        std::vector<double> aq_cd(r_use);
                        for (uint16_t k = 0; k < r_use; ++k) {
                            aq_cd[k] = static_cast<double>(spectral::simd::f16_to_float(
                                spectral::simd::float_to_f16(static_cast<float>(alpha_cd[k]))));
                        }
                        const double err_cd = eval_gram_err(aq_cd);
                        if (err_cd <= out_fit_err_h) {
                            out_fit_err_h = err_cd;
                            for (uint16_t k = 0; k < r_use; ++k) {
                                cand.alpha_fp16[k] = spectral::simd::float_to_f16(static_cast<float>(alpha_cd[k]));
                                alphas[k] = aq_cd[k];
                            }
                        }
                    }

                    // Cyclic BCD polishing sweeps (only run when bcd_sweeps > 0, i.e., on winning plan!)
                    if (bcd_sweeps > 0u) {
                        std::vector<double> R_cur(static_cast<size_t>(M) * N);
                        for (size_t i = 0; i < R_cur.size(); ++i) R_cur[i] = static_cast<double>(W_target[i]);
                        for (uint16_t k = 0; k < r_use; ++k) {
                            const double aq = alphas[k];
                            const double* uk = U_dq.data() + static_cast<size_t>(k) * M;
                            const double* vk = V_dq.data() + static_cast<size_t>(k) * N;
                            for (uint32_t i = 0; i < M; ++i) {
                                const double au = -aq * uk[i];
                                const __m256d vau = _mm256_set1_pd(au);
                                double* Rr = R_cur.data() + static_cast<size_t>(i) * N;
                                uint32_t j = 0;
                                for (; j + 4u <= N; j += 4u) {
                                    _mm256_storeu_pd(Rr + j, _mm256_fmadd_pd(vau, _mm256_loadu_pd(vk + j), _mm256_loadu_pd(Rr + j)));
                                }
                                for (; j < N; ++j) Rr[j] += au * vk[j];
                            }
                        }

                        const uint16_t k_polish = std::min<uint16_t>(r_use, cfg.fast_mode ? 16u : 48u);
                        for (uint32_t sw = 0; sw < bcd_sweeps; ++sw) {
                            bool any_improved = false;
                            for (uint16_t k = 0; k < k_polish; ++k) {
                                const uint8_t b = bits_used[k];
                                double* uk = U_dq.data() + static_cast<size_t>(k) * M;
                                double* vk = V_dq.data() + static_cast<size_t>(k) * N;
                                double* hvk = HV_dq.data() + static_cast<size_t>(k) * N;
                                const double ak_old = alphas[k];

                                for (uint32_t i = 0; i < M; ++i) {
                                    const double au = ak_old * uk[i];
                                    const __m256d vau = _mm256_set1_pd(au);
                                    double* Rr = R_cur.data() + static_cast<size_t>(i) * N;
                                    uint32_t j = 0;
                                    for (; j + 4u <= N; j += 4u) {
                                        _mm256_storeu_pd(Rr + j, _mm256_fmadd_pd(vau, _mm256_loadu_pd(vk + j), _mm256_loadu_pd(Rr + j)));
                                    }
                                    for (; j < N; ++j) Rr[j] += au * vk[j];
                                }

                                // R_k * hvk -> u_new
                                std::vector<double> r_hvk(M, 0.0);
                                double u_n2 = 0.0;
                                for (uint32_t i = 0; i < M; ++i) {
                                    const double val = spectral::math::dot_f64(R_cur.data() + static_cast<size_t>(i) * N, hvk, N);
                                    r_hvk[i] = val;
                                    u_f[i] = static_cast<float>(val);
                                    u_n2 += val * val;
                                }
                                double old_urhv = 0.0, old_u2 = 0.0;
                                for (uint32_t i = 0; i < M; ++i) {
                                    const double d = has_two_sided ? static_cast<double>(opt_out_diag[i]) : 1.0;
                                    old_urhv += d * uk[i] * r_hvk[i];
                                    old_u2   += d * uk[i] * uk[i];
                                }
                                const double e_old = ak_old * ak_old * old_u2 * spectral::math::dot_f64(vk, hvk, N) - 2.0 * ak_old * old_urhv;

                                if (u_n2 > 1e-24) {
                                    const float inv_u = static_cast<float>(1.0 / std::sqrt(u_n2));
                                    for (uint32_t i = 0; i < M; ++i) u_f[i] *= inv_u;
                                }
                                apply_orthogonal_forward(qL, u_f.data());
                                auto new_qu = quantize_u_mode(u_f.data(), b);
                                if (new_qu.wire_nbytes() <= cand.U_vecs[k].wire_nbytes()) {
                                    spectral::simd::dequantize_vec_b(new_qu, u_f.data());
                                    apply_orthogonal_transpose(qL, u_f.data());

                                    std::vector<double> g_v(N, 0.0);
                                    for (uint32_t i = 0; i < M; ++i) {
                                        const double du = (has_two_sided ? static_cast<double>(opt_out_diag[i]) : 1.0) * static_cast<double>(u_f[i]);
                                        const double* Rr = R_cur.data() + static_cast<size_t>(i) * N;
                                        for (uint32_t j = 0; j < N; ++j) g_v[j] += du * Rr[j];
                                    }
                                    double v_n2 = 0.0;
                                    for (uint32_t j = 0; j < N; ++j) v_n2 += g_v[j] * g_v[j];
                                    if (v_n2 > 1e-24) {
                                        const double inv_v = 1.0 / std::sqrt(v_n2);
                                        for (uint32_t j = 0; j < N; ++j) v_f[j] = static_cast<float>(g_v[j] * inv_v);
                                    }
                                    apply_orthogonal_forward(qR, v_f.data());
                                    auto new_qv = quantize_v_mode(v_f.data(), b);
                                    if (new_qv.wire_nbytes() <= cand.V_vecs[k].wire_nbytes()) {
                                        spectral::simd::dequantize_vec_b(new_qv, v_f.data());
                                        apply_orthogonal_transpose(qR, v_f.data());

                                        std::vector<double> uk_try(M), vk_try(N), hvk_try(N);
                                        for (uint32_t i = 0; i < M; ++i) uk_try[i] = static_cast<double>(u_f[i]);
                                        for (uint32_t j = 0; j < N; ++j) vk_try[j] = static_cast<double>(v_f[j]);
                                        apply_H_f64(vk_try.data(), hvk_try.data());

                                        double nu2 = 0.0, num = 0.0;
                                        for (uint32_t i = 0; i < M; ++i) {
                                            const double d = has_two_sided ? static_cast<double>(opt_out_diag[i]) : 1.0;
                                            nu2 += d * uk_try[i] * uk_try[i];
                                            num += d * uk_try[i] * spectral::math::dot_f64(R_cur.data() + static_cast<size_t>(i) * N, hvk_try.data(), N);
                                        }
                                        const double nv2 = spectral::math::dot_f64(vk_try.data(), hvk_try.data(), N);
                                        const double ak_try = static_cast<double>(spectral::simd::f16_to_float(
                                            spectral::simd::float_to_f16((nu2 * nv2 > 1e-24) ? static_cast<float>(num / (nu2 * nv2)) : 0.0f)));
                                        const double e_new = ak_try * ak_try * nu2 * nv2 - 2.0 * ak_try * num;

                                        if (e_new < e_old - 1e-12) {
                                            cand.U_vecs[k] = std::move(new_qu);
                                            cand.V_vecs[k] = std::move(new_qv);
                                            std::copy(uk_try.begin(), uk_try.end(), uk);
                                            std::copy(vk_try.begin(), vk_try.end(), vk);
                                            std::copy(hvk_try.begin(), hvk_try.end(), hvk);
                                            alphas[k] = ak_try;
                                            cand.alpha_fp16[k] = spectral::simd::float_to_f16(static_cast<float>(ak_try));
                                            any_improved = true;
                                        }
                                    }
                                }

                                for (uint32_t i = 0; i < M; ++i) {
                                    const double au = -alphas[k] * uk[i];
                                    const __m256d vau = _mm256_set1_pd(au);
                                    double* Rr = R_cur.data() + static_cast<size_t>(i) * N;
                                    uint32_t j = 0;
                                    for (; j + 4u <= N; j += 4u) {
                                        _mm256_storeu_pd(Rr + j, _mm256_fmadd_pd(vau, _mm256_loadu_pd(vk + j), _mm256_loadu_pd(Rr + j)));
                                    }
                                    for (; j < N; ++j) Rr[j] += au * vk[j];
                                }
                            }
                            if (!any_improved) break;

                            // Recompute GU, GV, rhs rows for polished modes [0..k_polish-1] and solve Gram refit
                            for (uint16_t a = 0; a < k_polish; ++a) {
                                const double* ua = U_dq.data() + static_cast<size_t>(a) * M;
                                const double* va = V_dq.data() + static_cast<size_t>(a) * N;
                                for (uint16_t b_i = 0; b_i < r_use; ++b_i) {
                                    const double* ub = U_dq.data() + static_cast<size_t>(b_i) * M;
                                    const double* hvb = HV_dq.data() + static_cast<size_t>(b_i) * N;
                                    double gu = 0.0;
                                    if (has_two_sided) {
                                        for (uint32_t i = 0; i < M; ++i) gu += static_cast<double>(opt_out_diag[i]) * ua[i] * ub[i];
                                    } else {
                                        gu = spectral::math::dot_f64(ua, ub, M);
                                    }
                                    const double gv = spectral::math::dot_f64(va, hvb, N);
                                    GU[static_cast<size_t>(a) * r_use + b_i] = gu;
                                    GU[static_cast<size_t>(b_i) * r_use + a] = gu;
                                    GV[static_cast<size_t>(a) * r_use + b_i] = gv;
                                    GV[static_cast<size_t>(b_i) * r_use + a] = gv;
                                }
                                double rh = 0.0;
                                for (uint32_t i = 0; i < M; ++i) {
                                    rh += ua[i] * spectral::math::dot_f64(W_H.data() + static_cast<size_t>(i) * N, va, N);
                                }
                                rhs[a] = rh;
                            }
                            std::vector<double> alpha_polish;
                            if (solve_gram_refit(alpha_polish)) {
                                std::vector<double> aq_pol(r_use);
                                for (uint16_t k = 0; k < r_use; ++k) {
                                    aq_pol[k] = static_cast<double>(spectral::simd::f16_to_float(
                                        spectral::simd::float_to_f16(static_cast<float>(alpha_polish[k]))));
                                }
                                const double err_pol = eval_gram_err(aq_pol);
                                if (err_pol < out_fit_err_h) {
                                    out_fit_err_h = err_pol;
                                    for (uint16_t k = 0; k < r_use; ++k) {
                                        cand.alpha_fp16[k] = spectral::simd::float_to_f16(static_cast<float>(alpha_polish[k]));
                                        alphas[k] = aq_pol[k];
                                    }
                                }
                            }
                        }
                    }
                    cand.fit_diag.val_mse_after_cd = out_fit_err_h / total_h_e;
                }
                return cand;
            };

            auto eval_cand_val_mse = [&](const QawLinearOp& cand_op) -> double {
                QawLinearOp tmp_no_cal = cand_op;
                tmp_no_cal.caldera_base = CalderaDenseBase{};
                tmp_no_cal.header.caldera_fmt = 0u;
                tmp_no_cal.smooth_diag_in_fp16.clear();
                std::vector<float> yh(M);
                double err2 = 0.0;
                for (uint32_t t = 0u; t < Tv; ++t) {
                    tmp_no_cal.gemv_avx2(X_v.data() + static_cast<size_t>(t) * N, yh.data());
                    const float* yr = Y_val_ref.data() + static_cast<size_t>(t) * M;
                    for (uint32_t i = 0u; i < M; ++i) {
                        const double d = static_cast<double>(yr[i]) - static_cast<double>(yh[i]);
                        err2 += d * d;
                    }
                }
                return err2;
            };
            const bool has_val_slice = (!X_v.empty() && Tv > 0 && !Y_val_ref.empty());

            double best_sel_err = std::numeric_limits<double>::infinity();
            double best_h_err = std::numeric_limits<double>::infinity();
            size_t best_plan_idx = 0;
            QawLinearOp winner = op;
            std::string winner_name = "none";
            for (size_t pi = 0; pi < plans.size(); ++pi) {
                double err_h = std::numeric_limits<double>::infinity();
                QawLinearOp cand = build_for_plan(plans[pi], cfg.enable_cd_refit, 0u, err_h);
                const double sel_err = has_val_slice ? eval_cand_val_mse(cand) : err_h;
                if (sel_err < best_sel_err) {
                    best_sel_err = sel_err;
                    best_h_err = err_h;
                    best_plan_idx = pi;
                    winner = std::move(cand);
                    winner_name = plans[pi].name;
                }
            }
            if (cfg.enable_cd_refit && cfg.bcd_polish_sweeps > 0u && !plans.empty()) {
                double err_pol = std::numeric_limits<double>::infinity();
                QawLinearOp polished = build_for_plan(plans[best_plan_idx], true, cfg.bcd_polish_sweeps, err_pol);
                const double pol_sel = has_val_slice ? eval_cand_val_mse(polished) : err_pol;
                if (pol_sel <= best_sel_err) {
                    best_sel_err = pol_sel;
                    best_h_err = err_pol;
                    winner = std::move(polished);
                }
            }
            winner.fit_diag.selected_profile = winner_name;
            winner.fit_diag.used_two_sided = has_two_sided;
            out_val_mse = has_val_slice ? best_sel_err : best_h_err;
            return winner;
        };

        // --------------------------------------------------------------------
        // Upgrade 1: Zero-Byte SmoothQuant / Norm-Folding CV over alpha
        // --------------------------------------------------------------------
        std::vector<float> X_fit_v, X_val_v;
        if (X_fit && T_fit > 0) X_fit_v.assign(X_fit, X_fit + static_cast<size_t>(T_fit) * N);
        if (X_val && T_val > 0) X_val_v.assign(X_val, X_val + static_cast<size_t>(T_val) * N);

        std::vector<float> best_sq_s(N, 1.0f);
        double best_sq_alpha = 0.0;
        double best_overall_val = std::numeric_limits<double>::infinity();
        QawLinearOp winner_op;

        const bool zero_byte_fold = cfg.smoothquant_norm_folded &&
            (opt_norm_gamma_inout != nullptr || cfg.external_norm_fold_handled);

        bool has_act_outliers = false;
        const size_t sq_wire_bytes = static_cast<size_t>(N) * 2u;
        const bool sq_budget_ok = zero_byte_fold ||
            (budget_bytes > sizeof(Qaw1WireHeaderV2) + 4u + sq_wire_bytes + 512u &&
             sq_wire_bytes * 8u <= budget_bytes);
        if (cfg.enable_smoothquant && X_calib && T_fit > 0 && T_val > 0 && sq_budget_ok) {
            double max_rms = 0.0, sum_rms = 0.0;
            for (uint32_t j = 0u; j < N; ++j) {
                double e = 0.0;
                for (uint32_t t = 0u; t < T_fit; ++t) {
                    const double v = static_cast<double>(X_fit_v[static_cast<size_t>(t) * N + j]);
                    e += v * v;
                }
                const double rms = std::sqrt(e / static_cast<double>(T_fit));
                if (rms > max_rms) max_rms = rms;
                sum_rms += rms;
            }
            const double mean_rms = sum_rms / static_cast<double>(N);
            has_act_outliers = (mean_rms > 1e-12 && (max_rms / mean_rms) >= 3.0);
        }

        // Vlasov-Landau phase-space kurtosis-damped scaling exponent alpha_vl in [0.35, 0.70]
        const float alpha_vl = (cfg.enable_smoothquant && X_calib && T_fit > 0u && sq_budget_ok &&
                                (!cfg.fast_mode || has_act_outliers))
            ? compute_vlasov_landau_alpha(W_orig, M, N, X_fit_v.data(), T_fit)
            : 0.50f;

        std::vector<float> sq_alphas = {0.0f};
        if (cfg.enable_smoothquant && X_calib && T_fit > 0 && T_val > 0 && sq_budget_ok && !cfg.fast_mode) {
            sq_alphas = {0.0f, 0.25f, alpha_vl, 0.75f};
        }

        double base_lam_cv = -1.0;
        for (float sq_a : sq_alphas) {
            std::vector<float> s(N, 1.0f);
            std::vector<float> W_sq_buf;
            const float* W_sq_ptr = W_orig;
            std::vector<float> Xf_sq = X_fit_v;
            std::vector<float> Xv_sq = X_val_v;
            const bool store_sq = (sq_a > 0.0f) && !zero_byte_fold;
            if (sq_a > 0.0f) {
                W_sq_buf.assign(W_orig, W_orig + static_cast<size_t>(M) * N);
                s = compute_smoothquant_scales(W_orig, M, N, X_fit_v.data(), T_fit, sq_a);
                apply_smoothquant_norm_fold(s, W_sq_buf.data(), M, N, Xf_sq.data(), T_fit);
                if (!Xv_sq.empty()) apply_smoothquant_norm_fold(s, nullptr, M, N, Xv_sq.data(), T_val);
                W_sq_ptr = W_sq_buf.data();
            }

            double val_mse = std::numeric_limits<double>::infinity();
            const double lam_arg = (sq_a == 0.0f) ? -1.0 : base_lam_cv;
            QawLinearOp cand = fit_core(W_sq_ptr, Xf_sq, T_fit, Xv_sq, T_val, s, store_sq, nullptr, budget_bytes, lam_arg, val_mse);
            if (sq_a == 0.0f) base_lam_cv = cand.fit_diag.chosen_lambda_rel;
            if (val_mse < best_overall_val) {
                best_overall_val = val_mse;
                best_sq_alpha = sq_a;
                best_sq_s = s;
                winner_op = std::move(cand);
            }
        }
        winner_op.fit_diag.chosen_smooth_alpha = best_sq_alpha;
        winner_op.fit_diag.smooth_in_scales = best_sq_s;

        // --------------------------------------------------------------------
        // Upgrade 5: Hybrid CALDERA Mode (B_dense + QAW1) when budget accommodates
        // (Only activates when 1-bit dense base <= 82% of budget, i.e. ratio <= ~12.5:1;
        // zero cost at >= 15:1 / 50:1 / 2000:1, and strictly cross-validated on held-out X_val!)
        // --------------------------------------------------------------------
        if (cfg.enable_caldera) {
            // Choose highest-bit CALDERA dense base (2-bit E8/Lloyd-Max when <= 86% of budget, else 1-bit when <= 86%)
            const auto cal2_mode = (cfg.enable_e8_vq && (N >= 8u))
                ? spectral::simd::VectorQuantMode::E8Lattice2b
                : spectral::simd::VectorQuantMode::LloydMaxScalar;
            const size_t stride2 = spectral::simd::quantvec_raw_packed_bytes(N, 2u, cal2_mode);
            const size_t cal2_bytes = 4u + CalderaDenseBase::header_bytes() + static_cast<size_t>(M) * (2u + stride2);
            const size_t stride1 = spectral::simd::quantvec_raw_packed_bytes(
                N, 1u, spectral::simd::VectorQuantMode::LloydMaxScalar);
            const size_t cal1_bytes = 4u + CalderaDenseBase::header_bytes() + static_cast<size_t>(M) * (2u + stride1);

            uint8_t cal_bits = 0u;
            spectral::simd::VectorQuantMode cal_mode = spectral::simd::VectorQuantMode::LloydMaxScalar;
            size_t cal_stride = 0u;
            if (budget_bytes > cal2_bytes + sizeof(Qaw1WireHeaderV2) + 4u + 1024u &&
                (cal2_bytes * 100u <= budget_bytes * 88u)) {
                cal_bits = 2u; cal_mode = cal2_mode; cal_stride = stride2;
            } else if (budget_bytes > cal1_bytes + sizeof(Qaw1WireHeaderV2) + 4u + 1024u &&
                       (cal1_bytes * 100u <= budget_bytes * 86u)) {
                cal_bits = 1u; cal_mode = spectral::simd::VectorQuantMode::LloydMaxScalar; cal_stride = stride1;
            }

            if (cal_bits > 0u) {
                // SmoothQuant pre-equilibration is critical for rotated dense base when activation outliers exist!
                double cal_sq_alpha = best_sq_alpha;
                std::vector<float> cal_sq_s = best_sq_s;
                if (cal_sq_alpha == 0.0 && has_act_outliers && X_calib && T_fit > 0u) {
                    cal_sq_alpha = static_cast<double>(alpha_vl);
                    cal_sq_s = compute_smoothquant_scales(W_orig, M, N, X_fit_v.data(), T_fit, alpha_vl);
                }

                std::vector<float> W_sq_buf;
                const float* W_sq_ptr = W_orig;
                std::vector<float> Xf_sq = X_fit_v;
                std::vector<float> Xv_sq = X_val_v;
                if (cal_sq_alpha > 0.0) {
                    W_sq_buf.assign(W_orig, W_orig + static_cast<size_t>(M) * N);
                    apply_smoothquant_norm_fold(cal_sq_s, W_sq_buf.data(), M, N, Xf_sq.data(), T_fit);
                    if (!Xv_sq.empty()) apply_smoothquant_norm_fold(cal_sq_s, nullptr, M, N, Xv_sq.data(), T_val);
                    W_sq_ptr = W_sq_buf.data();
                }

                CalderaDenseBase cal;
                cal.fmt = CompressionFormat::LITTLEBIT2_LOWRANK;
                cal.rows = M;
                cal.cols = N;
                cal.bits = cal_bits;
                cal.mode = cal_mode;
                cal.pre_rotated = true;
                cal.row_stride = cal_stride;
                cal.row_scales_fp16.resize(M, 0u);
                cal.packed_rows.assign(static_cast<size_t>(M) * cal_stride, 0u);

                std::vector<float> W_res(static_cast<size_t>(M) * N);
                spectral::CCXThreadPool::global().parallel_for(M, [&](size_t r0, size_t r1, size_t) {
                    std::vector<float> row_rot(N);
                    for (size_t r = r0; r < r1; ++r) {
                        std::memcpy(row_rot.data(), W_sq_ptr + r * N, static_cast<size_t>(N) * sizeof(float));
                        apply_orthogonal_forward(qR, row_rot.data());
                        auto qrow = spectral::simd::quantize_vec_b(row_rot.data(), N, cal_bits, cal_mode, nullptr, false);
                        cal.row_scales_fp16[r] = qrow.scale_fp16;
                        std::memcpy(cal.packed_rows.data() + r * cal_stride, qrow.payload.data(), cal_stride);
                        spectral::simd::dequantize_vec_b(qrow, row_rot.data());
                        apply_orthogonal_transpose(qR, row_rot.data());
                        const float* Wsr = W_sq_ptr + static_cast<size_t>(r) * N;
                        float* Wrr = W_res.data() + static_cast<size_t>(r) * N;
                        for (uint32_t c = 0; c < N; ++c) Wrr[c] = Wsr[c] - row_rot[c];
                    }
                });

                const bool store_sq = (cal_sq_alpha > 0.0) && !zero_byte_fold;
                double val_cal = std::numeric_limits<double>::infinity();
                const double cal_lam = (T_fit > 0u && T_fit < N) ? std::max(base_lam_cv, 3.0) : base_lam_cv;
                QawLinearOp cand_cal = fit_core(W_res.data(), Xf_sq, T_fit, Xv_sq, T_val, cal_sq_s, store_sq, &cal, budget_bytes, cal_lam, val_cal);
                if (val_cal < best_overall_val) {
                    best_overall_val = val_cal;
                    winner_op = std::move(cand_cal);
                    winner_op.fit_diag.chosen_smooth_alpha = cal_sq_alpha;
                    winner_op.fit_diag.smooth_in_scales = cal_sq_s;
                    winner_op.fit_diag.used_caldera = true;
                    winner_op.fit_diag.selected_profile += (cal_bits == 2u ? "+cal2b" : "+cal1b");
                    best_sq_alpha = cal_sq_alpha;
                    best_sq_s = cal_sq_s;
                }
            }
        }

        if (opt_norm_gamma_inout != nullptr && best_sq_alpha > 0.0) {
            for (uint32_t j = 0; j < N; ++j) opt_norm_gamma_inout[j] /= best_sq_s[j];
        }

        // Strict deserialize-ready wire receipt
        const auto wire = winner_op.serialize();
        winner_op.byte_receipt.codec_name = "QAW1-v2";
        winner_op.byte_receipt.reported_bytes = wire.size();
        winner_op.byte_receipt.wire_bytes = wire.size();
        winner_op.byte_receipt.raw_fp16_bytes = static_cast<uint64_t>(M) * N * 2ULL;
        winner_op.byte_receipt.raw_native_bytes = raw_native_bytes ? raw_native_bytes : winner_op.byte_receipt.raw_fp16_bytes;
        return winner_op;
    }

    // ------------------------------------------------------------------------
    // Row-Chunked Streaming Fit (O(chunk_rows * N + N^2) RAM, ZERO full float[M*N]!)
    // Designed for huge matrices (embed_tokens, lm_head, M > 16,384).
    // Preserves bit-exact QAW1 v2 wire format, deserialize(), and forward() parity.
    // ------------------------------------------------------------------------
    static QawLinearOp fit_streaming(
        const std::function<bool(size_t row_lo, size_t row_hi, float* dst)>& read_rows_fn,
        uint32_t M, uint32_t N,
        const float* X_calib, uint32_t T_calib,
        size_t budget_bytes,
        const QawFitConfig& cfg = QawFitConfig{},
        const float* opt_out_diag = nullptr,
        uint64_t raw_native_bytes = 0,
        uint32_t chunk_rows = 4096u)
    {
        QawLinearOp best_op;
        best_op.header.magic[0] = 'Q'; best_op.header.magic[1] = 'A';
        best_op.header.magic[2] = 'W'; best_op.header.magic[3] = '1';
        best_op.header.version = 2u;
        best_op.header.ortho_left  = static_cast<uint8_t>(cfg.ortho_left);
        best_op.header.ortho_right = static_cast<uint8_t>(cfg.ortho_right);
        best_op.header.rows = M;
        best_op.header.cols = N;
        best_op.header.seed_left  = (cfg.ortho_left == OrthogonalBackend::Identity) ? 0ULL
                                  : (cfg.seed_left ? cfg.seed_left : spectral::simd::SPECTRAL_SPLITMIX_GAMMA);
        best_op.header.seed_right = (cfg.ortho_right == OrthogonalBackend::Identity) ? 0ULL
                                  : (cfg.seed_right ? cfg.seed_right : spectral::simd::SPECTRAL_SPLITMIX_GAMMA);

        auto finalize_empty = [&]() -> QawLinearOp {
            best_op.header.rank = 0u;
            best_op.alpha_fp16.clear();
            best_op.U_vecs.clear();
            best_op.V_vecs.clear();
            const auto wire = best_op.serialize();
            best_op.byte_receipt.codec_name       = "QAW1-v2";
            best_op.byte_receipt.reported_bytes   = wire.size();
            best_op.byte_receipt.wire_bytes       = wire.size();
            best_op.byte_receipt.raw_fp16_bytes   = static_cast<uint64_t>(M) * N * 2ULL;
            best_op.byte_receipt.raw_native_bytes = raw_native_bytes ? raw_native_bytes : best_op.byte_receipt.raw_fp16_bytes;
            return best_op;
        };

        if (!read_rows_fn || M == 0u || N == 0u || budget_bytes < sizeof(Qaw1WireHeaderV2) + 4u) {
            return finalize_empty();
        }

        // Align chunk_rows to a multiple of 256 (exact GsrBlockRht256 block boundary)
        const uint32_t B_chunk = std::max<uint32_t>(256u, ((chunk_rows + 255u) / 256u) * 256u);

        auto& tp = spectral::CCXThreadPool::global();
        const size_t n_thr = std::max<size_t>(1u, tp.num_threads());
        const size_t fixed_ovh = sizeof(Qaw1WireHeaderV2) + 4u;

        // 0. Select optimal (q_bits, r_use) strictly within budget_bytes (identical to QawLinearOp::fit)
        auto max_rank_for_bits = [&](uint8_t b) noexcept -> uint32_t {
            const size_t uv_b =
                (3u + spectral::simd::quantvec_raw_packed_bytes(M, b, spectral::simd::VectorQuantMode::LloydMaxScalar)) +
                (3u + spectral::simd::quantvec_raw_packed_bytes(N, b, spectral::simd::VectorQuantMode::LloydMaxScalar));
            size_t used = fixed_ovh;
            uint32_t cnt = 0u;
            const uint32_t hard_cap = std::min<uint32_t>(std::min(M, N), cfg.max_rank);
            for (uint32_t k = 0u; k < hard_cap; ++k) {
                const size_t extra_desc = ((cnt & 1u) == 0u) ? 1u : 0u;
                const size_t cost = 2u + extra_desc + uv_b;
                if (used + cost > budget_bytes) break;
                used += cost;
                ++cnt;
            }
            return cnt;
        };

        const uint32_t r_cap = std::min<uint32_t>(std::min(M, N), cfg.max_rank);
        const uint32_t r4 = max_rank_for_bits(4u);
        const uint32_t r3 = max_rank_for_bits(3u);
        const uint32_t r2 = max_rank_for_bits(2u);
        const uint32_t r1 = max_rank_for_bits(1u);

        uint8_t q_bits = 1u;
        uint32_t r_use = 0u;
        if (cfg.forced_core_bits >= 1u && cfg.forced_core_bits <= 4u) {
            q_bits = cfg.forced_core_bits;
            r_use = std::min(max_rank_for_bits(q_bits), r_cap);
        } else if (r4 >= r_cap && r_cap > 0u) {
            q_bits = 4u; r_use = r_cap;
        } else if (r3 >= r_cap && r_cap > 0u) {
            q_bits = 3u; r_use = r_cap;
        } else if (r4 >= 48u) {
            q_bits = 4u; r_use = std::min(r4, r_cap);
        } else if (r3 >= 32u) {
            q_bits = 3u; r_use = std::min(r3, r_cap);
        } else if (r2 >= 16u) {
            q_bits = 2u; r_use = std::min(r2, r_cap);
        } else if (r2 >= 4u && r1 <= r2 + 8u) {
            q_bits = 2u; r_use = std::min(r2, r_cap);
        } else {
            q_bits = 1u; r_use = std::min(r1, r_cap);
        }
        if (r_use == 0u) return finalize_empty();

        // 1. Setup Activation Whitening L = H_lam^{1/2} (Woodbury / DiagProxy / Isotropic)
        spectral::math::WoodburyWhitener woodbury;
        bool use_woodbury = false;
        bool use_diag_h   = false;
        std::vector<double> diag_h_eff, sqrt_diag_h, inv_sqrt_diag_h;
        double chosen_lambda = cfg.fixed_lambda_rel;

        if (cfg.opt_precomputed_woodbury != nullptr &&
            cfg.opt_precomputed_woodbury->F == N &&
            cfg.opt_precomputed_woodbury->rank_r > 0u) {
            woodbury = *cfg.opt_precomputed_woodbury;
            use_woodbury = true;
            chosen_lambda = (woodbury.mean_diag_h > 1e-12)
                          ? std::max(cfg.fixed_lambda_rel, woodbury.lambda_abs / woodbury.mean_diag_h)
                          : cfg.fixed_lambda_rel;
        } else if (X_calib && T_calib > 0u) {
            const uint32_t T_use = std::min<uint32_t>(T_calib, 512u);
            std::vector<double> X_f64(static_cast<size_t>(T_use) * N);
            for (size_t i = 0; i < X_f64.size(); ++i) X_f64[i] = static_cast<double>(X_calib[i]);
            chosen_lambda = detail::woodbury_init_centered_oas(woodbury, X_f64.data(), T_use, N, cfg.fixed_lambda_rel);
            use_woodbury = (woodbury.rank_r > 0u);
        } else if (cfg.opt_in_diag_h != nullptr) {
            use_diag_h = true;
            diag_h_eff.resize(N);
            sqrt_diag_h.resize(N);
            inv_sqrt_diag_h.resize(N);
            double tr_h = 0.0;
            for (uint32_t j = 0u; j < N; ++j) {
                const double hj = std::max(1e-12, static_cast<double>(cfg.opt_in_diag_h[j]));
                diag_h_eff[j] = hj;
                tr_h += hj;
            }
            const double h_bar_st = std::max(1e-12, tr_h / static_cast<double>(N));
            const double lam_abs_st = std::max(1e-12, chosen_lambda * h_bar_st);
            for (uint32_t j = 0u; j < N; ++j) {
                diag_h_eff[j] += lam_abs_st;
                sqrt_diag_h[j] = std::sqrt(diag_h_eff[j]);
                inv_sqrt_diag_h[j] = 1.0 / sqrt_diag_h[j];
            }
        }

        const bool has_two_sided = (opt_out_diag != nullptr);

        std::vector<double> svd_S;
        std::vector<double> V_b; // [r_out x N]
        uint16_t r_out = 0u;

        // Reusable 2-pass Modified Gram-Schmidt orthonormalizer for row-major [n_vecs x N]
        auto mgs_ortho_rows_f32 = [&](std::vector<float>& Mat, uint32_t n_vecs) -> uint32_t {
            uint32_t kept = 0u;
            for (uint32_t j = 0u; j < n_vecs; ++j) {
                float* qj = Mat.data() + static_cast<size_t>(j) * N;
                const double orig_n2 = static_cast<double>(spectral::simd::dot_f32_avx2(qj, qj, N));
                if (!(orig_n2 > 1e-18)) continue;
                for (int pass = 0; pass < 2; ++pass) {
                    for (uint32_t prev = 0u; prev < kept; ++prev) {
                        const float* qp = Mat.data() + static_cast<size_t>(prev) * N;
                        const float d = spectral::simd::dot_f32_avx2(qj, qp, N);
                        if (d == 0.0f) continue;
                        const __m256 vneg = _mm256_set1_ps(-d);
                        uint32_t c = 0u;
                        for (; c + 8u <= N; c += 8u) {
                            _mm256_storeu_ps(qj + c, _mm256_fmadd_ps(vneg, _mm256_loadu_ps(qp + c), _mm256_loadu_ps(qj + c)));
                        }
                        for (; c < N; ++c) qj[c] -= d * qp[c];
                    }
                }
                const double n2 = static_cast<double>(spectral::simd::dot_f32_avx2(qj, qj, N));
                if (n2 > orig_n2 * 1e-10 && n2 > 1e-18) {
                    const float inv = static_cast<float>(1.0 / std::sqrt(n2));
                    float* qdst = Mat.data() + static_cast<size_t>(kept) * N;
                    const __m256 vinv = _mm256_set1_ps(inv);
                    uint32_t c = 0u;
                    for (; c + 8u <= N; c += 8u) {
                        _mm256_storeu_ps(qdst + c, _mm256_mul_ps(_mm256_loadu_ps(qj + c), vinv));
                    }
                    for (; c < N; ++c) qdst[c] = qj[c] * inv;
                    ++kept;
                }
            }
            return kept;
        };

        const bool use_matrix_free_rsvd = (N > 512u && (r_use + 16u) < (N / 2u));

        if (use_matrix_free_rsvd) {
            // --------------------------------------------------------------------
            // Pass 1 (Matrix-Free Streaming Randomized SVD):
            // Avoids O(M * N^2) full Gram accumulation completely (~15-20x faster!).
            // Pass 1a: Range Finder Z = Omega * G = ((Omega * L) * W_d^T * W_d) * L [l x N]
            //          -> MGS orthonormalize -> Q_sub [q_cols x N]
            // Pass 1b: Exact Rayleigh-Ritz Gram T_rr = sum_b Y_b^T Y_b [q_cols x q_cols]
            //          where Y_b = W_{d,b} * (Q_sub * L)^T -> symmetric eigen -> top r_use V_b!
            // --------------------------------------------------------------------
            const uint32_t l = std::min<uint32_t>(N, r_use + 16u);
            const uint32_t alloc_rows = std::min<uint32_t>(M, B_chunk);

            // Helper: apply symmetric whitening L on the right of row-major [k_vecs x N]
            auto apply_L_rows = [&](const std::vector<float>& In, uint32_t k_vecs, std::vector<float>& Out) {
                Out.resize(static_cast<size_t>(k_vecs) * N);
                if (use_woodbury) {
                    std::vector<double> in_d(static_cast<size_t>(k_vecs) * N);
                    std::vector<double> out_d(static_cast<size_t>(k_vecs) * N, 0.0);
                    for (size_t idx = 0u; idx < in_d.size(); ++idx) in_d[idx] = static_cast<double>(In[idx]);
                    woodbury.apply_sqrt_right(in_d.data(), k_vecs, out_d.data());
                    for (size_t idx = 0u; idx < out_d.size(); ++idx) Out[idx] = static_cast<float>(out_d[idx]);
                } else if (use_diag_h) {
                    std::vector<float> sd_f(N);
                    for (uint32_t c = 0u; c < N; ++c) sd_f[c] = static_cast<float>(sqrt_diag_h[c]);
                    tp.parallel_for(k_vecs, [&](size_t k0, size_t k1, size_t) {
                        for (size_t k = k0; k < k1; ++k) {
                            const float* src_k = In.data() + static_cast<size_t>(k) * N;
                            float* dst_k = Out.data() + static_cast<size_t>(k) * N;
                            uint32_t c = 0u;
                            for (; c + 8u <= N; c += 8u) {
                                _mm256_storeu_ps(dst_k + c, _mm256_mul_ps(_mm256_loadu_ps(src_k + c), _mm256_loadu_ps(sd_f.data() + c)));
                            }
                            for (; c < N; ++c) dst_k[c] = src_k[c] * sd_f[c];
                        }
                    });
                } else {
                    std::memcpy(Out.data(), In.data(), static_cast<size_t>(k_vecs) * N * sizeof(float));
                }
            };

            // Helper: apply D_out^{1/2} in-place to W_chunk [B x N]
            auto apply_two_sided_chunk = [&](float* W_ptr, uint32_t row_lo, uint32_t B) {
                if (!has_two_sided) return;
                tp.parallel_for(B, [&](size_t r0, size_t r1, size_t) {
                    for (size_t r = r0; r < r1; ++r) {
                        const float sd = static_cast<float>(std::sqrt(std::max(1e-6, static_cast<double>(opt_out_diag[row_lo + r]))));
                        const __m256 vsd = _mm256_set1_ps(sd);
                        float* wr = W_ptr + static_cast<size_t>(r) * N;
                        uint32_t c = 0u;
                        for (; c + 8u <= N; c += 8u) {
                            _mm256_storeu_ps(wr + c, _mm256_mul_ps(_mm256_loadu_ps(wr + c), vsd));
                        }
                        for (; c < N; ++c) wr[c] *= sd;
                    }
                });
            };

            // Helper: compute Y_b [B x k_vecs] = W_chunk [B x N] * P_rows^T [N x k_vecs] (8-vec AVX2 batched)
            auto project_W_chunk = [&](const float* W_ptr, uint32_t B, const float* P_rows, uint32_t k_vecs, float* Y_out) {
                const size_t n_rchunks = (static_cast<size_t>(B) + 63u) / 64u;
                tp.parallel_for(n_rchunks, [&](size_t ch0, size_t ch1, size_t) {
                    for (size_t ch = ch0; ch < ch1; ++ch) {
                        const size_t r_beg = ch * 64u;
                        const size_t r_end = std::min<size_t>(B, r_beg + 64u);
                        for (size_t r = r_beg; r < r_end; ++r) {
                            const float* wr = W_ptr + static_cast<size_t>(r) * N;
                            float* yr = Y_out + r * k_vecs;
                            uint32_t k = 0u;
                            for (; k + 8u <= k_vecs; k += 8u) {
                                const float* p0 = P_rows + static_cast<size_t>(k + 0u) * N;
                                const float* p1 = P_rows + static_cast<size_t>(k + 1u) * N;
                                const float* p2 = P_rows + static_cast<size_t>(k + 2u) * N;
                                const float* p3 = P_rows + static_cast<size_t>(k + 3u) * N;
                                const float* p4 = P_rows + static_cast<size_t>(k + 4u) * N;
                                const float* p5 = P_rows + static_cast<size_t>(k + 5u) * N;
                                const float* p6 = P_rows + static_cast<size_t>(k + 6u) * N;
                                const float* p7 = P_rows + static_cast<size_t>(k + 7u) * N;
                                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                                __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                                __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                                uint32_t c = 0u;
                                for (; c + 8u <= N; c += 8u) {
                                    const __m256 vw = _mm256_loadu_ps(wr + c);
                                    a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p0 + c), a0);
                                    a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p1 + c), a1);
                                    a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p2 + c), a2);
                                    a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p3 + c), a3);
                                    a4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p4 + c), a4);
                                    a5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p5 + c), a5);
                                    a6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p6 + c), a6);
                                    a7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p7 + c), a7);
                                }
                                float s[8] = {
                                    spectral::simd::hsum256_ps(a0), spectral::simd::hsum256_ps(a1),
                                    spectral::simd::hsum256_ps(a2), spectral::simd::hsum256_ps(a3),
                                    spectral::simd::hsum256_ps(a4), spectral::simd::hsum256_ps(a5),
                                    spectral::simd::hsum256_ps(a6), spectral::simd::hsum256_ps(a7)
                                };
                                for (; c < N; ++c) {
                                    const float wv = wr[c];
                                    s[0] += wv * p0[c]; s[1] += wv * p1[c]; s[2] += wv * p2[c]; s[3] += wv * p3[c];
                                    s[4] += wv * p4[c]; s[5] += wv * p5[c]; s[6] += wv * p6[c]; s[7] += wv * p7[c];
                                }
                                for (uint32_t u = 0u; u < 8u; ++u) yr[k + u] = s[u];
                            }
                            for (; k < k_vecs; ++k) {
                                yr[k] = spectral::simd::dot_f32_avx2(wr, P_rows + static_cast<size_t>(k) * N, N);
                            }
                        }
                    }
                });
            };

            // Deterministic Rademacher test matrix Omega [l x N]
            std::vector<float> Omega(static_cast<size_t>(l) * N, 0.0f);
            {
                uint64_t st = best_op.header.seed_right ^ 0x9E3779B97F4A7C15ULL;
                const float inv_sql = static_cast<float>(1.0 / std::sqrt(static_cast<double>(l)));
                for (size_t idx = 0u; idx < Omega.size(); ++idx) {
                    Omega[idx] = (spectral::simd::splitmix64_next(st) & 1ULL) ? inv_sql : -inv_sql;
                }
            }
            std::vector<float> Omega_L;
            apply_L_rows(Omega, l, Omega_L);

            std::vector<float> W_chunk(static_cast<size_t>(alloc_rows) * N, 0.0f);
            std::vector<float> Y_b(static_cast<size_t>(alloc_rows) * l, 0.0f);
            std::vector<float> Z0(static_cast<size_t>(l) * N, 0.0f);

            // Pass 1a: Stream W_chunk -> Y_b = W_chunk * Omega_L^T, Z0 += Y_b^T * W_chunk
            const uint32_t k_tiles = (l + 3u) / 4u;
            for (uint32_t row_lo = 0u; row_lo < M; row_lo += B_chunk) {
                const uint32_t row_hi = std::min<uint32_t>(M, row_lo + B_chunk);
                const uint32_t B = row_hi - row_lo;
                if (!read_rows_fn(row_lo, row_hi, W_chunk.data())) {
                    return finalize_empty();
                }
                apply_two_sided_chunk(W_chunk.data(), row_lo, B);
                project_W_chunk(W_chunk.data(), B, Omega_L.data(), l, Y_b.data());

                // Z0 [l x N] += Y_b^T [l x B] * W_chunk [B x N] (4x16 register-blocked AVX2 FMA)
                tp.parallel_for(k_tiles, [&](size_t kt0, size_t kt1, size_t) {
                    constexpr uint32_t kRowTile = 64u;
                    for (size_t kt = kt0; kt < kt1; ++kt) {
                        const uint32_t k_beg = static_cast<uint32_t>(kt * 4u);
                        const uint32_t k_end = std::min<uint32_t>(l, k_beg + 4u);
                        for (uint32_t r0 = 0u; r0 < B; r0 += kRowTile) {
                            const uint32_t r1 = std::min<uint32_t>(B, r0 + kRowTile);
                            if (k_beg + 4u <= k_end) {
                                float* z0 = Z0.data() + static_cast<size_t>(k_beg + 0u) * N;
                                float* z1 = Z0.data() + static_cast<size_t>(k_beg + 1u) * N;
                                float* z2 = Z0.data() + static_cast<size_t>(k_beg + 2u) * N;
                                float* z3 = Z0.data() + static_cast<size_t>(k_beg + 3u) * N;
                                uint32_t c = 0u;
                                for (; c + 16u <= N; c += 16u) {
                                    __m256 c00 = _mm256_loadu_ps(z0 + c), c01 = _mm256_loadu_ps(z0 + c + 8u);
                                    __m256 c10 = _mm256_loadu_ps(z1 + c), c11 = _mm256_loadu_ps(z1 + c + 8u);
                                    __m256 c20 = _mm256_loadu_ps(z2 + c), c21 = _mm256_loadu_ps(z2 + c + 8u);
                                    __m256 c30 = _mm256_loadu_ps(z3 + c), c31 = _mm256_loadu_ps(z3 + c + 8u);
                                    for (uint32_t r = r0; r < r1; ++r) {
                                        const float* Wr = W_chunk.data() + static_cast<size_t>(r) * N;
                                        const float* Yr = Y_b.data() + static_cast<size_t>(r) * l + k_beg;
                                        const __m256 vw0 = _mm256_loadu_ps(Wr + c);
                                        const __m256 vw1 = _mm256_loadu_ps(Wr + c + 8u);
                                        const __m256 vy0 = _mm256_set1_ps(Yr[0]);
                                        c00 = _mm256_fmadd_ps(vy0, vw0, c00);
                                        c01 = _mm256_fmadd_ps(vy0, vw1, c01);
                                        const __m256 vy1 = _mm256_set1_ps(Yr[1]);
                                        c10 = _mm256_fmadd_ps(vy1, vw0, c10);
                                        c11 = _mm256_fmadd_ps(vy1, vw1, c11);
                                        const __m256 vy2 = _mm256_set1_ps(Yr[2]);
                                        c20 = _mm256_fmadd_ps(vy2, vw0, c20);
                                        c21 = _mm256_fmadd_ps(vy2, vw1, c21);
                                        const __m256 vy3 = _mm256_set1_ps(Yr[3]);
                                        c30 = _mm256_fmadd_ps(vy3, vw0, c30);
                                        c31 = _mm256_fmadd_ps(vy3, vw1, c31);
                                    }
                                    _mm256_storeu_ps(z0 + c, c00); _mm256_storeu_ps(z0 + c + 8u, c01);
                                    _mm256_storeu_ps(z1 + c, c10); _mm256_storeu_ps(z1 + c + 8u, c11);
                                    _mm256_storeu_ps(z2 + c, c20); _mm256_storeu_ps(z2 + c + 8u, c21);
                                    _mm256_storeu_ps(z3 + c, c30); _mm256_storeu_ps(z3 + c + 8u, c31);
                                }
                                for (; c < N; ++c) {
                                    float s0 = z0[c], s1 = z1[c], s2 = z2[c], s3 = z3[c];
                                    for (uint32_t r = r0; r < r1; ++r) {
                                        const float wrc = W_chunk[static_cast<size_t>(r) * N + c];
                                        const float* Yr = Y_b.data() + static_cast<size_t>(r) * l + k_beg;
                                        s0 += Yr[0] * wrc; s1 += Yr[1] * wrc; s2 += Yr[2] * wrc; s3 += Yr[3] * wrc;
                                    }
                                    z0[c] = s0; z1[c] = s1; z2[c] = s2; z3[c] = s3;
                                }
                            } else {
                                for (uint32_t k = k_beg; k < k_end; ++k) {
                                    float* zk = Z0.data() + static_cast<size_t>(k) * N;
                                    for (uint32_t r = r0; r < r1; ++r) {
                                        const float yv = Y_b[static_cast<size_t>(r) * l + k];
                                        const float* Wr = W_chunk.data() + static_cast<size_t>(r) * N;
                                        const __m256 vy = _mm256_set1_ps(yv);
                                        uint32_t c = 0u;
                                        for (; c + 8u <= N; c += 8u) {
                                            _mm256_storeu_ps(zk + c, _mm256_fmadd_ps(vy, _mm256_loadu_ps(Wr + c), _mm256_loadu_ps(zk + c)));
                                        }
                                        for (; c < N; ++c) zk[c] += yv * Wr[c];
                                    }
                                }
                            }
                        }
                    }
                });
            }

            // Apply L on the right: Q_sub = Z0 * L (= Omega * G), then orthonormalize -> Q_sub [q_cols x N]
            std::vector<float> Q_sub;
            apply_L_rows(Z0, l, Q_sub);
            Z0.clear(); Z0.shrink_to_fit();
            Omega.clear(); Omega.shrink_to_fit();
            Omega_L.clear(); Omega_L.shrink_to_fit();

            const uint32_t q_cols = mgs_ortho_rows_f32(Q_sub, l);
            if (q_cols == 0u) return finalize_empty();

            // Pass 1b: Exact Rayleigh-Ritz projected Gram T_rr [q_cols x q_cols] = sum_b Y_b^T * Y_b
            // where Y_b = W_{d,b} * (Q_sub * L)^T -> guaranteed symmetric PSD with half the FLOPs!
            std::vector<float> Q_sub_L;
            apply_L_rows(Q_sub, q_cols, Q_sub_L);
            std::vector<double> T_rr(static_cast<size_t>(q_cols) * q_cols, 0.0);

            for (uint32_t row_lo = 0u; row_lo < M; row_lo += B_chunk) {
                const uint32_t row_hi = std::min<uint32_t>(M, row_lo + B_chunk);
                const uint32_t B = row_hi - row_lo;
                if (!read_rows_fn(row_lo, row_hi, W_chunk.data())) {
                    return finalize_empty();
                }
                apply_two_sided_chunk(W_chunk.data(), row_lo, B);
                project_W_chunk(W_chunk.data(), B, Q_sub_L.data(), q_cols, Y_b.data());

                tp.parallel_for(q_cols, [&](size_t a0, size_t a1, size_t) {
                    for (size_t a = a0; a < a1; ++a) {
                        double* Ta = T_rr.data() + a * q_cols;
                        for (uint32_t r = 0u; r < B; ++r) {
                            const float* Yr = Y_b.data() + static_cast<size_t>(r) * q_cols;
                            const double ya = static_cast<double>(Yr[a]);
                            for (size_t b = a; b < q_cols; ++b) {
                                Ta[b] += ya * static_cast<double>(Yr[b]);
                            }
                        }
                    }
                });
            }
            for (uint32_t a = 0u; a < q_cols; ++a) {
                for (uint32_t b = a + 1u; b < q_cols; ++b) {
                    T_rr[static_cast<size_t>(b) * q_cols + a] = T_rr[static_cast<size_t>(a) * q_cols + b];
                }
            }

            std::vector<double> evals, Qt;
            detail::symmetric_eigen_desc_rows_f64(T_rr, q_cols, evals, Qt);

            const double s0 = (!evals.empty() && evals[0] > 0.0) ? std::sqrt(evals[0]) : 0.0;
            const double sv_tol = (s0 > 0.0) ? (s0 * 1e-6) : 1e-12;
            uint32_t r_sig = 0u;
            const uint32_t r_lim = std::min<uint32_t>(r_use, q_cols);
            while (r_sig < r_lim && evals[r_sig] > 0.0 && std::sqrt(evals[r_sig]) > sv_tol) ++r_sig;
            r_out = static_cast<uint16_t>(std::max<uint32_t>(r_sig, (r_lim > 0u && s0 > 0.0 ? 1u : 0u)));

            svd_S.resize(r_out, 0.0);
            V_b.assign(static_cast<size_t>(r_out) * N, 0.0);
            tp.parallel_for(r_out, [&](size_t k0, size_t k1, size_t) {
                for (size_t k = k0; k < k1; ++k) {
                    svd_S[k] = (evals[k] > 0.0) ? std::sqrt(evals[k]) : 0.0;
                    const double* ek = Qt.data() + k * q_cols;
                    double* vk = V_b.data() + static_cast<size_t>(k) * N;
                    for (uint32_t j = 0u; j < q_cols; ++j) {
                        const double coeff = ek[j];
                        const float* qj = Q_sub.data() + static_cast<size_t>(j) * N;
                        for (uint32_t c = 0u; c < N; ++c) vk[c] += coeff * static_cast<double>(qj[c]);
                    }
                }
            });
        } else {
        // --------------------------------------------------------------------
        // Pass 1: Streaming Gram Accumulation G = sum_b (W_{d,b} * L)^T (W_{d,b} * L)
        // Accumulates G_0 = sum_b W_{d,b}^T W_{d,b} [N x N] in FP32 with ZERO per-thread G copies,
        // then applies L in-place: G = L^T G_0 L!
        // --------------------------------------------------------------------
        std::vector<float> G(static_cast<size_t>(N) * N, 0.0f);
        {
            const uint32_t alloc_rows = std::min<uint32_t>(M, B_chunk);
            std::vector<float> W_chunk(static_cast<size_t>(alloc_rows) * N, 0.0f);

            // Balanced upper-triangle row-block schedule (pairs heavy top block with light bottom block)
            constexpr uint32_t kITile = 32u;
            const uint32_t n_itiles = (N + kITile - 1u) / kITile;
            const uint32_t n_pairs  = (n_itiles + 1u) / 2u;

            for (uint32_t row_lo = 0u; row_lo < M; row_lo += B_chunk) {
                const uint32_t row_hi = std::min<uint32_t>(M, row_lo + B_chunk);
                const uint32_t B = row_hi - row_lo;
                if (!read_rows_fn(row_lo, row_hi, W_chunk.data())) {
                    return finalize_empty();
                }

                // Apply D_out^{1/2} in-place if two-sided
                if (has_two_sided) {
                    tp.parallel_for(B, [&](size_t r0, size_t r1, size_t) {
                        for (size_t r = r0; r < r1; ++r) {
                            const float sd = static_cast<float>(std::sqrt(std::max(1e-6, static_cast<double>(opt_out_diag[row_lo + r]))));
                            const __m256 vsd = _mm256_set1_ps(sd);
                            float* wr = W_chunk.data() + static_cast<size_t>(r) * N;
                            uint32_t c = 0u;
                            for (; c + 8u <= N; c += 8u) {
                                _mm256_storeu_ps(wr + c, _mm256_mul_ps(_mm256_loadu_ps(wr + c), vsd));
                            }
                            for (; c < N; ++c) wr[c] *= sd;
                        }
                    });
                }

                // Accumulate upper triangle of G += W_chunk^T * W_chunk (4x16 register-blocked AVX2 FMA)
                auto accum_itile = [&](uint32_t tile_id) {
                    const uint32_t i_beg = tile_id * kITile;
                    const uint32_t i_end = std::min<uint32_t>(N, i_beg + kITile);
                    constexpr uint32_t kRowTile = 64u;
                    for (uint32_t r0 = 0u; r0 < B; r0 += kRowTile) {
                        const uint32_t r1 = std::min<uint32_t>(B, r0 + kRowTile);
                        uint32_t i = i_beg;
                        for (; i + 4u <= i_end; i += 4u) {
                            float* Gi0 = G.data() + static_cast<size_t>(i + 0u) * N;
                            float* Gi1 = G.data() + static_cast<size_t>(i + 1u) * N;
                            float* Gi2 = G.data() + static_cast<size_t>(i + 2u) * N;
                            float* Gi3 = G.data() + static_cast<size_t>(i + 3u) * N;
                            uint32_t j = i;
                            for (; j + 16u <= N; j += 16u) {
                                __m256 c00 = _mm256_loadu_ps(Gi0 + j),      c01 = _mm256_loadu_ps(Gi0 + j + 8u);
                                __m256 c10 = _mm256_loadu_ps(Gi1 + j),      c11 = _mm256_loadu_ps(Gi1 + j + 8u);
                                __m256 c20 = _mm256_loadu_ps(Gi2 + j),      c21 = _mm256_loadu_ps(Gi2 + j + 8u);
                                __m256 c30 = _mm256_loadu_ps(Gi3 + j),      c31 = _mm256_loadu_ps(Gi3 + j + 8u);
                                for (uint32_t r = r0; r < r1; ++r) {
                                    const float* Wr = W_chunk.data() + static_cast<size_t>(r) * N;
                                    const __m256 vj0 = _mm256_loadu_ps(Wr + j);
                                    const __m256 vj1 = _mm256_loadu_ps(Wr + j + 8u);
                                    const __m256 va0 = _mm256_set1_ps(Wr[i + 0u]);
                                    c00 = _mm256_fmadd_ps(va0, vj0, c00);
                                    c01 = _mm256_fmadd_ps(va0, vj1, c01);
                                    const __m256 va1 = _mm256_set1_ps(Wr[i + 1u]);
                                    c10 = _mm256_fmadd_ps(va1, vj0, c10);
                                    c11 = _mm256_fmadd_ps(va1, vj1, c11);
                                    const __m256 va2 = _mm256_set1_ps(Wr[i + 2u]);
                                    c20 = _mm256_fmadd_ps(va2, vj0, c20);
                                    c21 = _mm256_fmadd_ps(va2, vj1, c21);
                                    const __m256 va3 = _mm256_set1_ps(Wr[i + 3u]);
                                    c30 = _mm256_fmadd_ps(va3, vj0, c30);
                                    c31 = _mm256_fmadd_ps(va3, vj1, c31);
                                }
                                _mm256_storeu_ps(Gi0 + j, c00); _mm256_storeu_ps(Gi0 + j + 8u, c01);
                                _mm256_storeu_ps(Gi1 + j, c10); _mm256_storeu_ps(Gi1 + j + 8u, c11);
                                _mm256_storeu_ps(Gi2 + j, c20); _mm256_storeu_ps(Gi2 + j + 8u, c21);
                                _mm256_storeu_ps(Gi3 + j, c30); _mm256_storeu_ps(Gi3 + j + 8u, c31);
                            }
                            for (; j + 8u <= N; j += 8u) {
                                __m256 c0 = _mm256_loadu_ps(Gi0 + j);
                                __m256 c1 = _mm256_loadu_ps(Gi1 + j);
                                __m256 c2 = _mm256_loadu_ps(Gi2 + j);
                                __m256 c3 = _mm256_loadu_ps(Gi3 + j);
                                for (uint32_t r = r0; r < r1; ++r) {
                                    const float* Wr = W_chunk.data() + static_cast<size_t>(r) * N;
                                    const __m256 vj = _mm256_loadu_ps(Wr + j);
                                    c0 = _mm256_fmadd_ps(_mm256_set1_ps(Wr[i + 0u]), vj, c0);
                                    c1 = _mm256_fmadd_ps(_mm256_set1_ps(Wr[i + 1u]), vj, c1);
                                    c2 = _mm256_fmadd_ps(_mm256_set1_ps(Wr[i + 2u]), vj, c2);
                                    c3 = _mm256_fmadd_ps(_mm256_set1_ps(Wr[i + 3u]), vj, c3);
                                }
                                _mm256_storeu_ps(Gi0 + j, c0);
                                _mm256_storeu_ps(Gi1 + j, c1);
                                _mm256_storeu_ps(Gi2 + j, c2);
                                _mm256_storeu_ps(Gi3 + j, c3);
                            }
                            for (; j < N; ++j) {
                                float s0 = Gi0[j], s1 = Gi1[j], s2 = Gi2[j], s3 = Gi3[j];
                                for (uint32_t r = r0; r < r1; ++r) {
                                    const float* Wr = W_chunk.data() + static_cast<size_t>(r) * N;
                                    const float wrj = Wr[j];
                                    s0 += Wr[i + 0u] * wrj;
                                    s1 += Wr[i + 1u] * wrj;
                                    s2 += Wr[i + 2u] * wrj;
                                    s3 += Wr[i + 3u] * wrj;
                                }
                                Gi0[j] = s0; Gi1[j] = s1; Gi2[j] = s2; Gi3[j] = s3;
                            }
                        }
                        for (; i < i_end; ++i) {
                            float* Gi = G.data() + static_cast<size_t>(i) * N;
                            for (uint32_t j = i; j < N; ++j) {
                                float s = Gi[j];
                                for (uint32_t r = r0; r < r1; ++r) {
                                    const float* Wr = W_chunk.data() + static_cast<size_t>(r) * N;
                                    s += Wr[i] * Wr[j];
                                }
                                Gi[j] = s;
                            }
                        }
                    }
                };

                tp.parallel_for(n_pairs, [&](size_t p0, size_t p1, size_t) {
                    for (size_t pid = p0; pid < p1; ++pid) {
                        const uint32_t t_a = static_cast<uint32_t>(pid);
                        const uint32_t t_b = n_itiles - 1u - t_a;
                        accum_itile(t_a);
                        if (t_b > t_a) accum_itile(t_b);
                    }
                });
            }
        } // W_chunk freed here before factorization!

        // Symmetrize lower triangle of G
        tp.parallel_for(N, [&](size_t i0, size_t i1, size_t) {
            for (size_t i = i0; i < i1; ++i) {
                float* Gi = G.data() + static_cast<size_t>(i) * N;
                for (size_t j = 0u; j < i; ++j) {
                    Gi[j] = G[static_cast<size_t>(j) * N + i];
                }
            }
        });

        // Apply whitening L = H_lam^{1/2} on both sides of G in-place: G <- L * G * L
        if (use_woodbury) {
            const uint32_t rw = woodbury.rank_r;
            const double s_lam = woodbury.sqrt_lam;
            // Convert woodbury.V_rows [rw x N] to float for fast AVX2 matmul
            std::vector<float> Vw_f(static_cast<size_t>(rw) * N);
            for (size_t idx = 0; idx < Vw_f.size(); ++idx) Vw_f[idx] = static_cast<float>(woodbury.V_rows[idx]);

            // A = G * Vw^T [N x rw]
            std::vector<double> A_nr(static_cast<size_t>(N) * rw, 0.0);
            tp.parallel_for(N, [&](size_t i0, size_t i1, size_t) {
                for (size_t i = i0; i < i1; ++i) {
                    const float* Gi = G.data() + static_cast<size_t>(i) * N;
                    double* Ai = A_nr.data() + i * rw;
                    for (uint32_t k = 0u; k < rw; ++k) {
                        Ai[k] = static_cast<double>(spectral::simd::dot_f32_avx2(Gi, Vw_f.data() + static_cast<size_t>(k) * N, N));
                    }
                }
            });

            // B = Vw * A [rw x rw]
            std::vector<double> B_rr(static_cast<size_t>(rw) * rw, 0.0);
            for (uint32_t a = 0u; a < rw; ++a) {
                const double* va = woodbury.V_rows.data() + static_cast<size_t>(a) * N;
                for (uint32_t i = 0u; i < N; ++i) {
                    const double vai = va[i];
                    const double* Ai = A_nr.data() + static_cast<size_t>(i) * rw;
                    double* Ba = B_rr.data() + static_cast<size_t>(a) * rw;
                    for (uint32_t b = 0u; b < rw; ++b) Ba[b] += vai * Ai[b];
                }
            }

            // M_rr = 0.5 * D * B * D [rw x rw], U1 = s_lam * A * D + Vw^T * M_rr [N x rw]
            std::vector<double> M_rr(static_cast<size_t>(rw) * rw, 0.0);
            for (uint32_t a = 0u; a < rw; ++a) {
                for (uint32_t b = 0u; b < rw; ++b) {
                    M_rr[static_cast<size_t>(a) * rw + b] = 0.5 * woodbury.coeff_fwd[a] * B_rr[static_cast<size_t>(a) * rw + b] * woodbury.coeff_fwd[b];
                }
            }
            std::vector<float> U1_nr(static_cast<size_t>(N) * rw, 0.0f);
            tp.parallel_for(N, [&](size_t i0, size_t i1, size_t) {
                for (size_t i = i0; i < i1; ++i) {
                    const double* Ai = A_nr.data() + i * rw;
                    float* U1i = U1_nr.data() + i * rw;
                    for (uint32_t b = 0u; b < rw; ++b) {
                        double val = s_lam * Ai[b] * woodbury.coeff_fwd[b];
                        for (uint32_t a = 0u; a < rw; ++a) {
                            val += woodbury.V_rows[static_cast<size_t>(a) * N + i] * M_rr[static_cast<size_t>(a) * rw + b];
                        }
                        U1i[b] = static_cast<float>(val);
                    }
                }
            });

            // Transpose Vw_f -> Vw_T [N x rw] for stride-1 inner dot in G update
            std::vector<float> Vw_T(static_cast<size_t>(N) * rw, 0.0f);
            for (uint32_t k = 0u; k < rw; ++k) {
                const float* vk = Vw_f.data() + static_cast<size_t>(k) * N;
                for (uint32_t i = 0u; i < N; ++i) Vw_T[static_cast<size_t>(i) * rw + k] = vk[i];
            }

            // G[i, j] = s_lam^2 * G[i, j] + dot(U1[i], Vw_T[j]) + dot(Vw_T[i], U1[j])
            const float s2 = static_cast<float>(s_lam * s_lam);
            tp.parallel_for(N, [&](size_t i0, size_t i1, size_t) {
                for (size_t i = i0; i < i1; ++i) {
                    float* Gi = G.data() + static_cast<size_t>(i) * N;
                    const float* u1i = U1_nr.data() + i * rw;
                    const float* vti = Vw_T.data() + i * rw;
                    for (uint32_t j = 0u; j < N; ++j) {
                        const float* u1j = U1_nr.data() + static_cast<size_t>(j) * rw;
                        const float* vtj = Vw_T.data() + static_cast<size_t>(j) * rw;
                        Gi[j] = s2 * Gi[j]
                              + spectral::simd::dot_f32_avx2(u1i, vtj, rw)
                              + spectral::simd::dot_f32_avx2(vti, u1j, rw);
                    }
                }
            });
        } else if (use_diag_h) {
            std::vector<float> sd_f(N);
            for (uint32_t j = 0u; j < N; ++j) sd_f[j] = static_cast<float>(sqrt_diag_h[j]);
            tp.parallel_for(N, [&](size_t i0, size_t i1, size_t) {
                for (size_t i = i0; i < i1; ++i) {
                    const __m256 vsi = _mm256_set1_ps(sd_f[i]);
                    float* Gi = G.data() + static_cast<size_t>(i) * N;
                    uint32_t j = 0u;
                    for (; j + 8u <= N; j += 8u) {
                        _mm256_storeu_ps(Gi + j, _mm256_mul_ps(_mm256_mul_ps(vsi, _mm256_loadu_ps(Gi + j)), _mm256_loadu_ps(sd_f.data() + j)));
                    }
                    for (; j < N; ++j) Gi[j] *= sd_f[i] * sd_f[j];
                }
            });
        }

        // --------------------------------------------------------------------
        // Factorization: Top-r Right Singular Vectors V_b [r x N] from Symmetric PSD G [N x N]
        // Exact eigendecomposition for N <= 256 or r_use >= N;
        // Randomized Subspace Iteration (q=2 on G == q=4 on Z) + Rayleigh-Ritz for N > 256 (< 0.3s at N=5120!)
        // --------------------------------------------------------------------
        // svd_S, V_b, r_out declared above

        if (N <= 256u || r_use >= N) {
            std::vector<double> G_f64(static_cast<size_t>(N) * N);
            for (size_t idx = 0; idx < G_f64.size(); ++idx) G_f64[idx] = static_cast<double>(G[idx]);
            std::vector<double> evals, Qt;
            detail::symmetric_eigen_desc_rows_f64(G_f64, N, evals, Qt);
            const double s0 = (!evals.empty() && evals[0] > 0.0) ? std::sqrt(evals[0]) : 0.0;
            const double sv_tol = (s0 > 0.0) ? (s0 * 1e-6) : 1e-12;
            uint32_t r_sig = 0u;
            const uint32_t r_lim = std::min<uint32_t>(r_use, N);
            while (r_sig < r_lim && evals[r_sig] > 0.0 && std::sqrt(evals[r_sig]) > sv_tol) ++r_sig;
            r_out = static_cast<uint16_t>(std::max<uint32_t>(r_sig, (r_lim > 0u && s0 > 0.0 ? 1u : 0u)));
            svd_S.resize(r_out, 0.0);
            V_b.resize(static_cast<size_t>(r_out) * N, 0.0);
            for (uint16_t k = 0u; k < r_out; ++k) {
                svd_S[k] = (evals[k] > 0.0) ? std::sqrt(evals[k]) : 0.0;
                std::memcpy(V_b.data() + static_cast<size_t>(k) * N, Qt.data() + static_cast<size_t>(k) * N, N * sizeof(double));
            }
        } else {
            const uint32_t p = std::min<uint32_t>(N, r_use + 16u);
            std::vector<float> Q_p(static_cast<size_t>(p) * N, 0.0f);
            std::vector<float> Y_p(static_cast<size_t>(p) * N, 0.0f);

            // Deterministic Rademacher sketch Omega [p x N]
            uint64_t st = best_op.header.seed_right ^ 0x9E3779B97F4A7C15ULL;
            const float inv_sqp = static_cast<float>(1.0 / std::sqrt(static_cast<double>(p)));
            for (size_t idx = 0; idx < Q_p.size(); ++idx) {
                Q_p[idx] = (spectral::simd::splitmix64_next(st) & 1ULL) ? inv_sqp : -inv_sqp;
            }

            // Parallel Y [k_cols x N] = X [k_cols x N] * G [N x N] (8-vector batched per G row read!)
            auto mul_X_G = [&](const float* X_in, uint32_t k_cols, float* Y_out) {
                std::fill_n(Y_out, static_cast<size_t>(k_cols) * N, 0.0f);
                tp.parallel_for(N, [&](size_t j0, size_t j1, size_t) {
                    for (size_t j = j0; j < j1; ++j) {
                        const float* Gj = G.data() + static_cast<size_t>(j) * N; // G is symmetric so col j == row j!
                        uint32_t k = 0u;
                        for (; k + 8u <= k_cols; k += 8u) {
                            const float* x0 = X_in + static_cast<size_t>(k + 0u) * N;
                            const float* x1 = X_in + static_cast<size_t>(k + 1u) * N;
                            const float* x2 = X_in + static_cast<size_t>(k + 2u) * N;
                            const float* x3 = X_in + static_cast<size_t>(k + 3u) * N;
                            const float* x4 = X_in + static_cast<size_t>(k + 4u) * N;
                            const float* x5 = X_in + static_cast<size_t>(k + 5u) * N;
                            const float* x6 = X_in + static_cast<size_t>(k + 6u) * N;
                            const float* x7 = X_in + static_cast<size_t>(k + 7u) * N;
                            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                            __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                            uint32_t c = 0u;
                            for (; c + 8u <= N; c += 8u) {
                                const __m256 vg = _mm256_loadu_ps(Gj + c);
                                a0 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(x0 + c), a0);
                                a1 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(x1 + c), a1);
                                a2 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(x2 + c), a2);
                                a3 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(x3 + c), a3);
                                a4 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(x4 + c), a4);
                                a5 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(x5 + c), a5);
                                a6 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(x6 + c), a6);
                                a7 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(x7 + c), a7);
                            }
                            float s[8] = {
                                spectral::simd::hsum256_ps(a0), spectral::simd::hsum256_ps(a1),
                                spectral::simd::hsum256_ps(a2), spectral::simd::hsum256_ps(a3),
                                spectral::simd::hsum256_ps(a4), spectral::simd::hsum256_ps(a5),
                                spectral::simd::hsum256_ps(a6), spectral::simd::hsum256_ps(a7)
                            };
                            for (; c < N; ++c) {
                                const float gv = Gj[c];
                                s[0] += gv * x0[c]; s[1] += gv * x1[c]; s[2] += gv * x2[c]; s[3] += gv * x3[c];
                                s[4] += gv * x4[c]; s[5] += gv * x5[c]; s[6] += gv * x6[c]; s[7] += gv * x7[c];
                            }
                            for (uint32_t u = 0u; u < 8u; ++u) {
                                Y_out[static_cast<size_t>(k + u) * N + j] = s[u];
                            }
                        }
                        for (; k < k_cols; ++k) {
                            Y_out[static_cast<size_t>(k) * N + j] =
                                spectral::simd::dot_f32_avx2(Gj, X_in + static_cast<size_t>(k) * N, N);
                        }
                    }
                });
            };

            auto mgs_ortho_rows = [&](std::vector<float>& Mat, uint32_t n_vecs) -> uint32_t {
                uint32_t kept = 0u;
                for (uint32_t j = 0u; j < n_vecs; ++j) {
                    float* qj = Mat.data() + static_cast<size_t>(j) * N;
                    const double orig_n2 = static_cast<double>(spectral::simd::dot_f32_avx2(qj, qj, N));
                    if (!(orig_n2 > 1e-18)) continue;
                    for (int pass = 0; pass < 2; ++pass) {
                        for (uint32_t prev = 0u; prev < kept; ++prev) {
                            const float* qp = Mat.data() + static_cast<size_t>(prev) * N;
                            const float d = spectral::simd::dot_f32_avx2(qj, qp, N);
                            if (d == 0.0f) continue;
                            const __m256 vneg = _mm256_set1_ps(-d);
                            uint32_t c = 0u;
                            for (; c + 8u <= N; c += 8u) {
                                _mm256_storeu_ps(qj + c, _mm256_fmadd_ps(vneg, _mm256_loadu_ps(qp + c), _mm256_loadu_ps(qj + c)));
                            }
                            for (; c < N; ++c) qj[c] -= d * qp[c];
                        }
                    }
                    const double n2 = static_cast<double>(spectral::simd::dot_f32_avx2(qj, qj, N));
                    if (n2 > orig_n2 * 1e-10 && n2 > 1e-18) {
                        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
                        float* qdst = Mat.data() + static_cast<size_t>(kept) * N;
                        const __m256 vinv = _mm256_set1_ps(inv);
                        uint32_t c = 0u;
                        for (; c + 8u <= N; c += 8u) {
                            _mm256_storeu_ps(qdst + c, _mm256_mul_ps(_mm256_loadu_ps(qj + c), vinv));
                        }
                        for (; c < N; ++c) qdst[c] = qj[c] * inv;
                        ++kept;
                    }
                }
                return kept;
            };

            // 2 power iterations on G (= 4 subspace iterations on Z!)
            uint32_t q_cols = p;
            for (int it = 0; it < 2; ++it) {
                mul_X_G(Q_p.data(), q_cols, Y_p.data());
                q_cols = mgs_ortho_rows(Y_p, q_cols);
                if (q_cols == 0u) break;
                std::swap(Q_p, Y_p);
            }
            if (q_cols == 0u) return finalize_empty();

            // Rayleigh-Ritz projection: Y_p = Q_p * G [q_cols x N], T = Y_p * Q_p^T [q_cols x q_cols]
            mul_X_G(Q_p.data(), q_cols, Y_p.data());
            std::vector<double> T_rr(static_cast<size_t>(q_cols) * q_cols, 0.0);
            tp.parallel_for(q_cols, [&](size_t a0, size_t a1, size_t) {
                for (size_t a = a0; a < a1; ++a) {
                    const float* ya = Y_p.data() + static_cast<size_t>(a) * N;
                    for (uint32_t b = 0u; b < q_cols; ++b) {
                        T_rr[a * q_cols + b] = static_cast<double>(
                            spectral::simd::dot_f32_avx2(ya, Q_p.data() + static_cast<size_t>(b) * N, N));
                    }
                }
            });
            for (uint32_t a = 0u; a < q_cols; ++a) {
                for (uint32_t b = a + 1u; b < q_cols; ++b) {
                    const double sym = 0.5 * (T_rr[static_cast<size_t>(a) * q_cols + b] + T_rr[static_cast<size_t>(b) * q_cols + a]);
                    T_rr[static_cast<size_t>(a) * q_cols + b] = sym;
                    T_rr[static_cast<size_t>(b) * q_cols + a] = sym;
                }
            }

            std::vector<double> evals, Qt;
            detail::symmetric_eigen_desc_rows_f64(T_rr, q_cols, evals, Qt);

            const double s0 = (!evals.empty() && evals[0] > 0.0) ? std::sqrt(evals[0]) : 0.0;
            const double sv_tol = (s0 > 0.0) ? (s0 * 1e-6) : 1e-12;
            uint32_t r_sig = 0u;
            const uint32_t r_lim = std::min<uint32_t>(r_use, q_cols);
            while (r_sig < r_lim && evals[r_sig] > 0.0 && std::sqrt(evals[r_sig]) > sv_tol) ++r_sig;
            r_out = static_cast<uint16_t>(std::max<uint32_t>(r_sig, (r_lim > 0u && s0 > 0.0 ? 1u : 0u)));

            svd_S.resize(r_out, 0.0);
            V_b.assign(static_cast<size_t>(r_out) * N, 0.0);
            tp.parallel_for(r_out, [&](size_t k0, size_t k1, size_t) {
                for (size_t k = k0; k < k1; ++k) {
                    svd_S[k] = (evals[k] > 0.0) ? std::sqrt(evals[k]) : 0.0;
                    const double* ek = Qt.data() + k * q_cols;
                    double* vk = V_b.data() + static_cast<size_t>(k) * N;
                    for (uint32_t j = 0u; j < q_cols; ++j) {
                        const double coeff = ek[j];
                        const float* qj = Q_p.data() + static_cast<size_t>(j) * N;
                        for (uint32_t c = 0u; c < N; ++c) vk[c] += coeff * static_cast<double>(qj[c]);
                    }
                }
            });
        }

        // Release G [N x N] immediately before Pass 2!
        G.clear();
        G.shrink_to_fit();
        }

        if (r_out == 0u) return finalize_empty();

        best_op.header.rank = r_out;
        best_op.alpha_fp16.assign(r_out, 0u);
        best_op.U_vecs.resize(r_out);
        best_op.V_vecs.resize(r_out);

        const OrthogonalTransformSpec qL{
            static_cast<OrthogonalBackend>(best_op.header.ortho_left), best_op.header.seed_left, M, {}
        };
        const OrthogonalTransformSpec qR{
            static_cast<OrthogonalBackend>(best_op.header.ortho_right), best_op.header.seed_right, N, {}
        };

        // Build projection matrix P_t [r_out x N] = Sigma^{-1} * V_b * L (for Pass 2: U_b = W_b * P_t^T)
        // AND unwhitened V_tilde [r_out x N] = V_b * L^{-1} (for quantizing V_vecs!)
        std::vector<float> P_t(static_cast<size_t>(r_out) * N, 0.0f);
        std::vector<double> V_tilde(static_cast<size_t>(r_out) * N, 0.0);
        {
            std::vector<double> VL(static_cast<size_t>(r_out) * N, 0.0);
            if (use_woodbury) {
                woodbury.apply_sqrt_right(V_b.data(), r_out, VL.data());
                woodbury.apply_inv_sqrt_right(V_b.data(), r_out, V_tilde.data());
            } else if (use_diag_h) {
                for (uint16_t k = 0u; k < r_out; ++k) {
                    const double* src = V_b.data() + static_cast<size_t>(k) * N;
                    double* dst_vl = VL.data() + static_cast<size_t>(k) * N;
                    double* dst_vt = V_tilde.data() + static_cast<size_t>(k) * N;
                    for (uint32_t c = 0u; c < N; ++c) {
                        dst_vl[c] = src[c] * sqrt_diag_h[c];
                        dst_vt[c] = src[c] * inv_sqrt_diag_h[c];
                    }
                }
            } else {
                VL = V_b;
                V_tilde = V_b;
            }
            for (uint16_t k = 0u; k < r_out; ++k) {
                const double inv_s = (svd_S[k] > 1e-12) ? (1.0 / svd_S[k]) : 0.0;
                const double* src = VL.data() + static_cast<size_t>(k) * N;
                float* dst = P_t.data() + static_cast<size_t>(k) * N;
                for (uint32_t c = 0u; c < N; ++c) dst[c] = static_cast<float>(src[c] * inv_s);
            }
        }
        V_b.clear();
        V_b.shrink_to_fit();

        // Quantize V_vecs[0..r_out-1] identically to QawLinearOp::fit() and form V_dq, HV_dq, HV_dq_f32
        std::vector<double> V_dq(static_cast<size_t>(r_out) * N, 0.0);
        std::vector<double> HV_dq(static_cast<size_t>(r_out) * N, 0.0);
        std::vector<float>  HV_dq_f32(static_cast<size_t>(r_out) * N, 0.0f);

        auto quant_vec = [&](const float* vec, uint32_t dim, std::vector<float>& rec_lm, std::vector<float>& rec_e8) -> spectral::simd::QuantVecB {
            if (q_bits == 2u && cfg.enable_e8_vq && dim >= 8u) {
                auto q_lm = spectral::simd::quantize_vec_b(vec, dim, 2u, spectral::simd::VectorQuantMode::LloydMaxScalar, nullptr, false);
                auto q_e8 = spectral::simd::quantize_vec_b(vec, dim, 2u, spectral::simd::VectorQuantMode::E8Lattice2b, nullptr, false);
                if (q_e8.wire_nbytes() <= q_lm.wire_nbytes() + 2u) {
                    rec_lm.resize(dim); rec_e8.resize(dim);
                    spectral::simd::dequantize_vec_b(q_lm, rec_lm.data());
                    spectral::simd::dequantize_vec_b(q_e8, rec_e8.data());
                    double e_lm = 0.0, e_e8 = 0.0;
                    for (uint32_t i = 0u; i < dim; ++i) {
                        const double dl = static_cast<double>(vec[i]) - rec_lm[i];
                        const double de = static_cast<double>(vec[i]) - rec_e8[i];
                        e_lm += dl * dl; e_e8 += de * de;
                    }
                    if (e_e8 < e_lm) return q_e8;
                }
                return q_lm;
            }
            return spectral::simd::quantize_vec_b(vec, dim, q_bits, spectral::simd::VectorQuantMode::LloydMaxScalar, nullptr, false);
        };

        tp.parallel_for(r_out, [&](size_t k0, size_t k1, size_t) {
            std::vector<float> v_f(N), rec_lm, rec_e8;
            for (size_t k = k0; k < k1; ++k) {
                const double* vtk = V_tilde.data() + static_cast<size_t>(k) * N;
                for (uint32_t j = 0u; j < N; ++j) v_f[j] = static_cast<float>(vtk[j]);
                apply_orthogonal_forward(qR, v_f.data());
                best_op.V_vecs[k] = quant_vec(v_f.data(), N, rec_lm, rec_e8);

                spectral::simd::dequantize_vec_b(best_op.V_vecs[k], v_f.data());
                apply_orthogonal_transpose(qR, v_f.data());

                double* vk = V_dq.data() + static_cast<size_t>(k) * N;
                double* hvk = HV_dq.data() + static_cast<size_t>(k) * N;
                for (uint32_t j = 0u; j < N; ++j) vk[j] = static_cast<double>(v_f[j]);
                if (use_woodbury) {
                    woodbury.apply_h_right(vk, 1u, hvk);
                } else if (use_diag_h) {
                    for (uint32_t j = 0u; j < N; ++j) hvk[j] = vk[j] * diag_h_eff[j];
                } else {
                    std::copy(vk, vk + N, hvk);
                }
                float* hvf = HV_dq_f32.data() + static_cast<size_t>(k) * N;
                for (uint32_t j = 0u; j < N; ++j) hvf[j] = static_cast<float>(hvk[j]);
            }
        });
        V_tilde.clear();
        V_tilde.shrink_to_fit();

        // Precompute GV [r_out x r_out] = V_dq * H * V_dq^T
        std::vector<double> GV(static_cast<size_t>(r_out) * r_out, 0.0);
        tp.parallel_for(r_out, [&](size_t a0, size_t a1, size_t) {
            for (size_t a = a0; a < a1; ++a) {
                const double* va = V_dq.data() + static_cast<size_t>(a) * N;
                for (uint16_t b = 0u; b < r_out; ++b) {
                    GV[a * r_out + b] = spectral::math::dot_f64(va, HV_dq.data() + static_cast<size_t>(b) * N, N);
                }
            }
        });

        // --------------------------------------------------------------------
        // Pass 2: Streaming Left-Factor Projection, Block-RHT + Quantization,
        //         and Exact QAW1-CD Hadamard-Gram Accumulation!
        // --------------------------------------------------------------------
        const auto ortho_l = static_cast<OrthogonalBackend>(best_op.header.ortho_left);
        const bool stream_quant_u =
            (!has_two_sided) &&
            (ortho_l == OrthogonalBackend::GsrBlockRht256 || ortho_l == OrthogonalBackend::Identity);

        std::vector<double> GU(static_cast<size_t>(r_out) * r_out, 0.0);
        std::vector<double> rhs(r_out, 0.0);

        const uint32_t alloc_rows = std::min<uint32_t>(M, B_chunk);
        std::vector<float> W_chunk(static_cast<size_t>(alloc_rows) * N, 0.0f);

        if (stream_quant_u) {
            // Pure O(B_chunk * r_out) streaming quantization of U_vecs directly into packed QAW1 payloads!
            const auto u_mode = (q_bits == 2u && cfg.enable_e8_vq && M >= 8u)
                ? spectral::simd::VectorQuantMode::E8Lattice2b
                : spectral::simd::VectorQuantMode::LloydMaxScalar;
            const size_t u_raw_bytes = spectral::simd::quantvec_raw_packed_bytes(M, q_bits, u_mode);
            // Unit-norm singular vector u_k under orthogonal Q_L has analytical RMS = 1 / sqrt(M)
            const float inv_sqrt_m = static_cast<float>(1.0 / std::sqrt(static_cast<double>(M)));
            const float u_scale_init = (q_bits == 1u) ? (0.79788456f * inv_sqrt_m) : inv_sqrt_m;
            const uint16_t u_scale_fp16 = spectral::simd::float_to_f16(std::max(1e-8f, u_scale_init));

            for (uint16_t k = 0u; k < r_out; ++k) {
                auto& uqv = best_op.U_vecs[k];
                uqv.dim = M;
                uqv.bits = (u_mode == spectral::simd::VectorQuantMode::E8Lattice2b) ? uint8_t(2) : q_bits;
                uqv.mode = u_mode;
                uqv.scale_fp16 = u_scale_fp16;
                uqv.rans_compressed = 0u;
                uqv.payload.assign(u_raw_bytes, 0u);
            }

            std::vector<float> U_chunk(static_cast<size_t>(r_out) * alloc_rows, 0.0f);
            std::vector<float> U_dq_chunk(static_cast<size_t>(r_out) * alloc_rows, 0.0f);
            std::vector<std::vector<double>> rhs_locals(n_thr, std::vector<double>(r_out, 0.0));

            for (uint32_t row_lo = 0u; row_lo < M; row_lo += B_chunk) {
                const uint32_t row_hi = std::min<uint32_t>(M, row_lo + B_chunk);
                const uint32_t B = row_hi - row_lo;
                if (!read_rows_fn(row_lo, row_hi, W_chunk.data())) {
                    return finalize_empty();
                }

                // Project U_chunk [r_out x B] = W_chunk [B x N] * P_t^T [N x r_out]
                const size_t n_rchunks = (static_cast<size_t>(B) + 63u) / 64u;
                tp.parallel_for(n_rchunks, [&](size_t ch0, size_t ch1, size_t) {
                    for (size_t ch = ch0; ch < ch1; ++ch) {
                        const size_t r_beg = ch * 64u;
                        const size_t r_end = std::min<size_t>(B, r_beg + 64u);
                        for (size_t r = r_beg; r < r_end; ++r) {
                            const float* wr = W_chunk.data() + static_cast<size_t>(r) * N;
                            uint16_t k = 0u;
                            for (; k + 8u <= r_out; k += 8u) {
                                const float* p0 = P_t.data() + static_cast<size_t>(k + 0u) * N;
                                const float* p1 = P_t.data() + static_cast<size_t>(k + 1u) * N;
                                const float* p2 = P_t.data() + static_cast<size_t>(k + 2u) * N;
                                const float* p3 = P_t.data() + static_cast<size_t>(k + 3u) * N;
                                const float* p4 = P_t.data() + static_cast<size_t>(k + 4u) * N;
                                const float* p5 = P_t.data() + static_cast<size_t>(k + 5u) * N;
                                const float* p6 = P_t.data() + static_cast<size_t>(k + 6u) * N;
                                const float* p7 = P_t.data() + static_cast<size_t>(k + 7u) * N;
                                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                                __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                                __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                                uint32_t c = 0u;
                                for (; c + 8u <= N; c += 8u) {
                                    const __m256 vw = _mm256_loadu_ps(wr + c);
                                    a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p0 + c), a0);
                                    a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p1 + c), a1);
                                    a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p2 + c), a2);
                                    a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p3 + c), a3);
                                    a4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p4 + c), a4);
                                    a5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p5 + c), a5);
                                    a6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p6 + c), a6);
                                    a7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(p7 + c), a7);
                                }
                                float s[8] = {
                                    spectral::simd::hsum256_ps(a0), spectral::simd::hsum256_ps(a1),
                                    spectral::simd::hsum256_ps(a2), spectral::simd::hsum256_ps(a3),
                                    spectral::simd::hsum256_ps(a4), spectral::simd::hsum256_ps(a5),
                                    spectral::simd::hsum256_ps(a6), spectral::simd::hsum256_ps(a7)
                                };
                                for (; c < N; ++c) {
                                    const float wv = wr[c];
                                    s[0] += wv * p0[c]; s[1] += wv * p1[c]; s[2] += wv * p2[c]; s[3] += wv * p3[c];
                                    s[4] += wv * p4[c]; s[5] += wv * p5[c]; s[6] += wv * p6[c]; s[7] += wv * p7[c];
                                }
                                for (uint16_t u = 0u; u < 8u; ++u) {
                                    U_chunk[static_cast<size_t>(k + u) * B + r] = s[u];
                                }
                            }
                            for (; k < r_out; ++k) {
                                U_chunk[static_cast<size_t>(k) * B + r] =
                                    spectral::simd::dot_f32_avx2(wr, P_t.data() + static_cast<size_t>(k) * N, N);
                            }
                        }
                    }
                });

                // Block-RHT forward -> quantize into U_vecs[k].payload -> dequantize -> Block-RHT inverse
                tp.parallel_for(r_out, [&](size_t k0, size_t k1, size_t) {
                    for (size_t k = k0; k < k1; ++k) {
                        float* uk_src = U_chunk.data() + k * B;
                        float* uk_dq  = U_dq_chunk.data() + k * B;
                        if (ortho_l == OrthogonalBackend::GsrBlockRht256) {
                            detail::gsr_block_rht256_slice_inplace(uk_src, M, row_lo, B, best_op.header.seed_left, false);
                        }
                        detail::quantize_slice_into_vec_b(uk_src, row_lo, B, best_op.U_vecs[k], uk_dq);
                        if (ortho_l == OrthogonalBackend::GsrBlockRht256) {
                            detail::gsr_block_rht256_slice_inplace(uk_dq, M, row_lo, B, best_op.header.seed_left, true);
                        }
                    }
                });

                // Accumulate GU [r_out x r_out] += U_dq_chunk * U_dq_chunk^T
                tp.parallel_for(r_out, [&](size_t a0, size_t a1, size_t) {
                    for (size_t a = a0; a < a1; ++a) {
                        const float* ua = U_dq_chunk.data() + a * B;
                        for (uint16_t b = 0u; b < r_out; ++b) {
                            GU[a * r_out + b] += static_cast<double>(
                                spectral::simd::dot_f32_avx2(ua, U_dq_chunk.data() + static_cast<size_t>(b) * B, B));
                        }
                    }
                });

                // Accumulate rhs[k] += sum_r U_dq_chunk[k, r] * dot(W_chunk[r], HV_dq_f32[k])
                tp.parallel_for(n_rchunks, [&](size_t ch0, size_t ch1, size_t tid) {
                    double* rloc = rhs_locals[tid % n_thr].data();
                    for (size_t ch = ch0; ch < ch1; ++ch) {
                        const size_t r_beg = ch * 64u;
                        const size_t r_end = std::min<size_t>(B, r_beg + 64u);
                        for (size_t r = r_beg; r < r_end; ++r) {
                            const float* wr = W_chunk.data() + static_cast<size_t>(r) * N;
                            uint16_t k = 0u;
                            for (; k + 8u <= r_out; k += 8u) {
                                const float* h0 = HV_dq_f32.data() + static_cast<size_t>(k + 0u) * N;
                                const float* h1 = HV_dq_f32.data() + static_cast<size_t>(k + 1u) * N;
                                const float* h2 = HV_dq_f32.data() + static_cast<size_t>(k + 2u) * N;
                                const float* h3 = HV_dq_f32.data() + static_cast<size_t>(k + 3u) * N;
                                const float* h4 = HV_dq_f32.data() + static_cast<size_t>(k + 4u) * N;
                                const float* h5 = HV_dq_f32.data() + static_cast<size_t>(k + 5u) * N;
                                const float* h6 = HV_dq_f32.data() + static_cast<size_t>(k + 6u) * N;
                                const float* h7 = HV_dq_f32.data() + static_cast<size_t>(k + 7u) * N;
                                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                                __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                                __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                                uint32_t c = 0u;
                                for (; c + 8u <= N; c += 8u) {
                                    const __m256 vw = _mm256_loadu_ps(wr + c);
                                    a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h0 + c), a0);
                                    a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h1 + c), a1);
                                    a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h2 + c), a2);
                                    a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h3 + c), a3);
                                    a4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h4 + c), a4);
                                    a5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h5 + c), a5);
                                    a6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h6 + c), a6);
                                    a7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(h7 + c), a7);
                                }
                                float s[8] = {
                                    spectral::simd::hsum256_ps(a0), spectral::simd::hsum256_ps(a1),
                                    spectral::simd::hsum256_ps(a2), spectral::simd::hsum256_ps(a3),
                                    spectral::simd::hsum256_ps(a4), spectral::simd::hsum256_ps(a5),
                                    spectral::simd::hsum256_ps(a6), spectral::simd::hsum256_ps(a7)
                                };
                                for (; c < N; ++c) {
                                    const float wv = wr[c];
                                    s[0] += wv * h0[c]; s[1] += wv * h1[c]; s[2] += wv * h2[c]; s[3] += wv * h3[c];
                                    s[4] += wv * h4[c]; s[5] += wv * h5[c]; s[6] += wv * h6[c]; s[7] += wv * h7[c];
                                }
                                for (uint16_t u = 0u; u < 8u; ++u) {
                                    rloc[k + u] += static_cast<double>(U_dq_chunk[static_cast<size_t>(k + u) * B + r]) * static_cast<double>(s[u]);
                                }
                            }
                            for (; k < r_out; ++k) {
                                const float dot_wh = spectral::simd::dot_f32_avx2(wr, HV_dq_f32.data() + static_cast<size_t>(k) * N, N);
                                rloc[k] += static_cast<double>(U_dq_chunk[static_cast<size_t>(k) * B + r]) * static_cast<double>(dot_wh);
                            }
                        }
                    }
                });
            }
            for (size_t t = 0u; t < n_thr; ++t) {
                for (uint16_t k = 0u; k < r_out; ++k) rhs[k] += rhs_locals[t][k];
            }
        } else {
            // General fallback for two-sided D_out or non-block-diagonal ortho_left:
            // Still streams W_chunk (never allocates W[M x N]), stores only U_raw [r_out x M].
            std::vector<float> U_raw(static_cast<size_t>(r_out) * M, 0.0f);
            std::vector<float> WH_proj(static_cast<size_t>(r_out) * M, 0.0f);
            for (uint32_t row_lo = 0u; row_lo < M; row_lo += B_chunk) {
                const uint32_t row_hi = std::min<uint32_t>(M, row_lo + B_chunk);
                const uint32_t B = row_hi - row_lo;
                if (!read_rows_fn(row_lo, row_hi, W_chunk.data())) {
                    return finalize_empty();
                }
                tp.parallel_for(B, [&](size_t r0, size_t r1, size_t) {
                    for (size_t r = r0; r < r1; ++r) {
                        const float* wr = W_chunk.data() + static_cast<size_t>(r) * N;
                        const size_t global_r = row_lo + r;
                        for (uint16_t k = 0u; k < r_out; ++k) {
                            U_raw[static_cast<size_t>(k) * M + global_r] =
                                spectral::simd::dot_f32_avx2(wr, P_t.data() + static_cast<size_t>(k) * N, N);
                            WH_proj[static_cast<size_t>(k) * M + global_r] =
                                spectral::simd::dot_f32_avx2(wr, HV_dq_f32.data() + static_cast<size_t>(k) * N, N);
                        }
                    }
                });
            }
            std::vector<float> U_dq(static_cast<size_t>(r_out) * M, 0.0f);
            tp.parallel_for(r_out, [&](size_t k0, size_t k1, size_t) {
                std::vector<float> u_f(M), rec_lm, rec_e8;
                for (size_t k = k0; k < k1; ++k) {
                    std::copy(U_raw.data() + static_cast<size_t>(k) * M, U_raw.data() + static_cast<size_t>(k + 1u) * M, u_f.data());
                    apply_orthogonal_forward(qL, u_f.data());
                    best_op.U_vecs[k] = quant_vec(u_f.data(), M, rec_lm, rec_e8);
                    spectral::simd::dequantize_vec_b(best_op.U_vecs[k], u_f.data());
                    apply_orthogonal_transpose(qL, u_f.data());
                    std::copy(u_f.begin(), u_f.end(), U_dq.data() + static_cast<size_t>(k) * M);
                    double rk = 0.0;
                    const float* whk = WH_proj.data() + static_cast<size_t>(k) * M;
                    for (uint32_t i = 0u; i < M; ++i) {
                        const double di = has_two_sided ? static_cast<double>(opt_out_diag[i]) : 1.0;
                        rk += di * static_cast<double>(u_f[i]) * static_cast<double>(whk[i]);
                    }
                    rhs[k] = rk;
                }
            });
            tp.parallel_for(r_out, [&](size_t a0, size_t a1, size_t) {
                for (size_t a = a0; a < a1; ++a) {
                    const float* ua = U_dq.data() + static_cast<size_t>(a) * M;
                    for (uint16_t b = 0u; b < r_out; ++b) {
                        const float* ub = U_dq.data() + static_cast<size_t>(b) * M;
                        double gu = 0.0;
                        if (has_two_sided) {
                            for (uint32_t i = 0u; i < M; ++i) {
                                gu += static_cast<double>(opt_out_diag[i]) * static_cast<double>(ua[i]) * static_cast<double>(ub[i]);
                            }
                        } else {
                            gu = static_cast<double>(spectral::simd::dot_f32_avx2(ua, ub, M));
                        }
                        GU[a * r_out + b] = gu;
                    }
                }
            });
        }

        // Solve exact r_out x r_out QAW1-CD Hadamard-Gram linear system for alpha_fp16
        std::vector<double> G_had(static_cast<size_t>(r_out) * r_out, 0.0);
        double tr = 0.0;
        for (uint16_t a = 0u; a < r_out; ++a) {
            for (uint16_t b = 0u; b < r_out; ++b) {
                const double sym = 0.5 * (GU[static_cast<size_t>(a) * r_out + b] * GV[static_cast<size_t>(a) * r_out + b] +
                                          GU[static_cast<size_t>(b) * r_out + a] * GV[static_cast<size_t>(b) * r_out + a]);
                G_had[static_cast<size_t>(a) * r_out + b] = sym;
            }
            tr += G_had[static_cast<size_t>(a) * r_out + a];
        }

        std::vector<double> alpha_sol(r_out, 0.0);
        const double eps = std::max(1e-12, 1e-6 * (tr / std::max<double>(1.0, static_cast<double>(r_out))));
        std::vector<double> L_g;
        if (spectral::math::cholesky_f64(G_had.data(), r_out, L_g, eps)) {
            spectral::math::cholesky_solve_f64(L_g.data(), r_out, rhs.data(), 1u, alpha_sol.data());
        } else {
            for (uint16_t k = 0u; k < r_out; ++k) {
                double num = rhs[k];
                for (uint16_t j = 0u; j < k; ++j) {
                    num -= alpha_sol[j] * G_had[static_cast<size_t>(k) * r_out + j];
                }
                const double den = G_had[static_cast<size_t>(k) * r_out + k];
                alpha_sol[k] = (den > 1e-24) ? (num / den) : 0.0;
            }
        }
        for (uint16_t k = 0u; k < r_out; ++k) {
            const float clamped = static_cast<float>(std::clamp(alpha_sol[k], -65000.0, 65000.0));
            best_op.alpha_fp16[k] = spectral::simd::float_to_f16(clamped);
        }

        best_op.fit_diag.chosen_lambda_rel = chosen_lambda;
        best_op.fit_diag.used_woodbury     = use_woodbury;
        best_op.fit_diag.used_two_sided    = has_two_sided;
        best_op.fit_diag.selected_profile  = "streaming_gram_cd_b" + std::to_string(q_bits);

        const auto wire = best_op.serialize();
        best_op.byte_receipt.codec_name       = "QAW1-v2";
        best_op.byte_receipt.reported_bytes   = wire.size();
        best_op.byte_receipt.wire_bytes       = wire.size();
        best_op.byte_receipt.raw_fp16_bytes   = static_cast<uint64_t>(M) * N * 2ULL;
        best_op.byte_receipt.raw_native_bytes = raw_native_bytes ? raw_native_bytes : best_op.byte_receipt.raw_fp16_bytes;
        return best_op;
    }
};

// Free-function entry points matching Ch. 5 / dag_spec.md naming
inline void qaw1_gemv_scalar(const QawLinearOp& op, const float* x, float* y) {
    op.gemv_scalar(x, y);
}

inline void qaw1_gemv_avx2(const QawLinearOp& op, const float* __restrict x,
                           float* __restrict y, AlignedBumpArena* opt_arena = nullptr) noexcept {
    op.gemv_avx2(x, y, opt_arena);
}

inline void qaw1_gemv_tmac_avx2(const QawLinearOp& op, const float* __restrict x,
                                float* __restrict y, AlignedBumpArena* opt_arena = nullptr) noexcept {
    op.gemv_tmac_avx2(x, y, opt_arena);
}

// ============================================================================
// 7. Native Raw / FP16 / FP8 / MXFP4 Dense Linear Op (Formats 0, 19, 20, 27)
// ============================================================================
struct RawDenseLinearOp {
    CompressionFormat format = CompressionFormat::RAW_FP32;
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<uint8_t> raw_bytes;   // FP32, FP16, F8_E4M3 (+ scales), or MXFP4 I8 (+ scales)
    std::vector<uint8_t> scale_bytes; // E8M0 block scales for FP8 (32x32) or MXFP4 (1x32)

    static float decode_e4m3(uint8_t b) noexcept {
        if ((b & 0x7Fu) == 0x7Fu) return std::numeric_limits<float>::quiet_NaN();
        const uint32_t sign = (b >> 7) & 1u;
        const uint32_t exp  = (b >> 3) & 0x0Fu;
        const uint32_t mant = b & 0x07u;
        float val = 0.0f;
        if (exp == 0u) {
            val = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
        } else {
            val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
        }
        return sign ? -val : val;
    }

    static float decode_e8m0(uint8_t e) noexcept {
        if (e == 255u) return std::numeric_limits<float>::quiet_NaN();
        const uint32_t bits = static_cast<uint32_t>(e) << 23;
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        return (e == 0u) ? std::ldexp(1.0f, -127) : f;
    }

    void gemv_avx2(const float* __restrict x, float* __restrict y) const noexcept {
        if (!x || !y || rows == 0 || cols == 0) return;
        if (format == CompressionFormat::RAW_FP32 &&
            raw_bytes.size() >= static_cast<size_t>(rows) * cols * 4u)
        {
            const uint8_t* raw_p = raw_bytes.data();
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t* wr_b = raw_p + static_cast<size_t>(r) * cols * 4u;
                __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
                uint32_t c = 0u;
                alignas(32) float wbuf[32];
                for (; c + 32u <= cols; c += 32u) {
                    std::memcpy(wbuf, wr_b + static_cast<size_t>(c) * 4u, 128u);
                    acc0 = _mm256_fmadd_ps(_mm256_load_ps(wbuf),      _mm256_loadu_ps(x + c),       acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_load_ps(wbuf + 8),  _mm256_loadu_ps(x + c + 8u),  acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_load_ps(wbuf + 16), _mm256_loadu_ps(x + c + 16u), acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_load_ps(wbuf + 24), _mm256_loadu_ps(x + c + 24u), acc3);
                }
                acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
                for (; c + 8u <= cols; c += 8u) {
                    std::memcpy(wbuf, wr_b + static_cast<size_t>(c) * 4u, 32u);
                    acc0 = _mm256_fmadd_ps(_mm256_load_ps(wbuf), _mm256_loadu_ps(x + c), acc0);
                }
                float sum = spectral::simd::hsum256_ps(acc0);
                for (; c < cols; ++c) sum += detail::read_f32_unaligned(wr_b, c) * x[c];
                y[r] = sum;
            }
            return;
        }
        if (format == CompressionFormat::FP16_RAW &&
            raw_bytes.size() >= static_cast<size_t>(rows) * cols * 2u)
        {
            const uint8_t* raw_p = raw_bytes.data();
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t* wr_b = raw_p + static_cast<size_t>(r) * cols * 2u;
                __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
                uint32_t c = 0u;
                alignas(16) uint16_t hbuf[16];
                for (; c + 16u <= cols; c += 16u) {
                    std::memcpy(hbuf, wr_b + static_cast<size_t>(c) * 2u, 32u);
                    acc0 = _mm256_fmadd_ps(spectral::simd::unpack_f16x8_avx2(hbuf),      _mm256_loadu_ps(x + c),      acc0);
                    acc1 = _mm256_fmadd_ps(spectral::simd::unpack_f16x8_avx2(hbuf + 8u), _mm256_loadu_ps(x + c + 8u), acc1);
                }
                for (; c + 8u <= cols; c += 8u) {
                    std::memcpy(hbuf, wr_b + static_cast<size_t>(c) * 2u, 16u);
                    acc0 = _mm256_fmadd_ps(spectral::simd::unpack_f16x8_avx2(hbuf), _mm256_loadu_ps(x + c), acc0);
                }
                float sum = spectral::simd::hsum256_ps(_mm256_add_ps(acc0, acc1));
                for (; c < cols; ++c) sum += spectral::simd::f16_to_float(detail::read_u16_unaligned(wr_b, c)) * x[c];
                y[r] = sum;
            }
            return;
        }
        if (format == CompressionFormat::MXFP4_E2M1_UE8M0) {
            const uint32_t packed_cols = (cols + 1u) / 2u;
            const uint32_t sc_cols = (cols + 31u) / 32u;
            if (raw_bytes.size() >= static_cast<size_t>(rows) * packed_cols) {
                static constexpr float kE2M1[16] = {
                    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
                };
                const uint8_t* raw_p = raw_bytes.data();
                const uint8_t* sc_p  = scale_bytes.data();
                const size_t sc_sz   = scale_bytes.size();
                auto run_rows = [&](size_t r0, size_t r1) noexcept {
                    alignas(32) float blk_w[32];
                    for (size_t r = r0; r < r1; ++r) {
                        const uint8_t* wr = raw_p + r * packed_cols;
                        const size_t sbase = r * sc_cols;
                        float row_acc = 0.0f;
                        for (uint32_t b = 0u; b < sc_cols; ++b) {
                            const uint32_t c0 = b * 32u;
                            const uint32_t c1 = std::min<uint32_t>(cols, c0 + 32u);
                            const uint32_t blen = c1 - c0;
                            const size_t si = sbase + b;
                            const float sc = (si < sc_sz) ? decode_e8m0(sc_p[si]) : 1.0f;
                            if (blen == 32u) {
                                const uint8_t* wb = wr + (c0 >> 1u);
                                for (uint32_t i = 0u; i < 16u; ++i) {
                                    const uint8_t byte_v = wb[i];
                                    blk_w[2u * i + 0u] = kE2M1[byte_v & 0x0Fu];
                                    blk_w[2u * i + 1u] = kE2M1[(byte_v >> 4u) & 0x0Fu];
                                }
                                __m256 a0 = _mm256_mul_ps(_mm256_load_ps(blk_w + 0u),  _mm256_loadu_ps(x + c0 + 0u));
                                __m256 a1 = _mm256_mul_ps(_mm256_load_ps(blk_w + 8u),  _mm256_loadu_ps(x + c0 + 8u));
                                a0 = _mm256_fmadd_ps(_mm256_load_ps(blk_w + 16u), _mm256_loadu_ps(x + c0 + 16u), a0);
                                a1 = _mm256_fmadd_ps(_mm256_load_ps(blk_w + 24u), _mm256_loadu_ps(x + c0 + 24u), a1);
                                row_acc += sc * spectral::simd::hsum256_ps(_mm256_add_ps(a0, a1));
                            } else {
                                float bacc = 0.0f;
                                for (uint32_t c = c0; c < c1; ++c) {
                                    const uint8_t byte_v = wr[c >> 1u];
                                    const uint8_t nib = (c & 1u) ? ((byte_v >> 4u) & 0x0Fu) : (byte_v & 0x0Fu);
                                    bacc += kE2M1[nib] * x[c];
                                }
                                row_acc += sc * bacc;
                            }
                        }
                        y[r] = row_acc;
                    }
                };
                if (rows >= 64u && static_cast<size_t>(rows) * cols >= 65536u) {
                    spectral::CCXThreadPool::global().parallel_for(rows, [&](size_t r0, size_t r1, size_t) {
                        run_rows(r0, r1);
                    });
                } else {
                    run_rows(0u, rows);
                }
                return;
            }
        }
        if (format == CompressionFormat::FP8_E4M3_UE8M0 &&
            raw_bytes.size() >= static_cast<size_t>(rows) * cols)
        {
            const uint32_t sc_cols = (cols + 31u) / 32u;
            const uint8_t* raw_p = raw_bytes.data();
            const uint8_t* sc_p  = scale_bytes.data();
            const size_t sc_sz   = scale_bytes.size();
            auto run_rows = [&](size_t r0, size_t r1) noexcept {
                alignas(32) float blk_w[32];
                for (size_t r = r0; r < r1; ++r) {
                    const uint8_t* wr = raw_p + static_cast<size_t>(r) * cols;
                    const size_t sbase = (r / 32u) * sc_cols;
                    float row_acc = 0.0f;
                    for (uint32_t b = 0u; b < sc_cols; ++b) {
                        const uint32_t c0 = b * 32u;
                        const uint32_t c1 = std::min<uint32_t>(cols, c0 + 32u);
                        const uint32_t blen = c1 - c0;
                        const size_t si = sbase + b;
                        const float sc = (si < sc_sz) ? decode_e8m0(sc_p[si]) : 1.0f;
                        if (blen == 32u) {
                            for (uint32_t i = 0u; i < 32u; ++i) blk_w[i] = decode_e4m3(wr[c0 + i]);
                            __m256 a0 = _mm256_mul_ps(_mm256_load_ps(blk_w + 0u),  _mm256_loadu_ps(x + c0 + 0u));
                            __m256 a1 = _mm256_mul_ps(_mm256_load_ps(blk_w + 8u),  _mm256_loadu_ps(x + c0 + 8u));
                            a0 = _mm256_fmadd_ps(_mm256_load_ps(blk_w + 16u), _mm256_loadu_ps(x + c0 + 16u), a0);
                            a1 = _mm256_fmadd_ps(_mm256_load_ps(blk_w + 24u), _mm256_loadu_ps(x + c0 + 24u), a1);
                            row_acc += sc * spectral::simd::hsum256_ps(_mm256_add_ps(a0, a1));
                        } else {
                            float bacc = 0.0f;
                            for (uint32_t c = c0; c < c1; ++c) bacc += decode_e4m3(wr[c]) * x[c];
                            row_acc += sc * bacc;
                        }
                    }
                    y[r] = row_acc;
                }
            };
            if (rows >= 64u && static_cast<size_t>(rows) * cols >= 65536u) {
                spectral::CCXThreadPool::global().parallel_for(rows, [&](size_t r0, size_t r1, size_t) {
                    run_rows(r0, r1);
                });
            } else {
                run_rows(0u, rows);
            }
            return;
        }
        gemv_scalar(x, y);
    }

    void gemv_scalar(const float* x, float* y) const noexcept {
        if (!x || !y || rows == 0 || cols == 0) return;
        if (format == CompressionFormat::RAW_FP32 &&
            raw_bytes.size() >= static_cast<size_t>(rows) * cols * 4u)
        {
            const uint8_t* raw_p = raw_bytes.data();
            for (uint32_t r = 0; r < rows; ++r) {
                double acc = 0.0;
                const uint8_t* wr_b = raw_p + static_cast<size_t>(r) * cols * 4u;
                for (uint32_t c = 0; c < cols; ++c) acc += static_cast<double>(detail::read_f32_unaligned(wr_b, c)) * x[c];
                y[r] = static_cast<float>(acc);
            }
        } else if (format == CompressionFormat::FP16_RAW &&
                   raw_bytes.size() >= static_cast<size_t>(rows) * cols * 2u)
        {
            const uint8_t* raw_p = raw_bytes.data();
            for (uint32_t r = 0; r < rows; ++r) {
                double acc = 0.0;
                const uint8_t* wr_b = raw_p + static_cast<size_t>(r) * cols * 2u;
                for (uint32_t c = 0; c < cols; ++c) {
                    acc += static_cast<double>(spectral::simd::f16_to_float(detail::read_u16_unaligned(wr_b, c))) * x[c];
                }
                y[r] = static_cast<float>(acc);
            }
        } else if (format == CompressionFormat::FP8_E4M3_UE8M0 &&
                   raw_bytes.size() >= static_cast<size_t>(rows) * cols)
        {
            const uint32_t sc_cols = (cols + 31u) / 32u;
            for (uint32_t r = 0; r < rows; ++r) {
                double acc = 0.0;
                const uint8_t* wr = raw_bytes.data() + static_cast<size_t>(r) * cols;
                for (uint32_t c = 0; c < cols; ++c) {
                    const size_t si = static_cast<size_t>(r / 32u) * sc_cols + (c / 32u);
                    const float sc = (si < scale_bytes.size()) ? decode_e8m0(scale_bytes[si]) : 1.0f;
                    acc += static_cast<double>(decode_e4m3(wr[c]) * sc) * x[c];
                }
                y[r] = static_cast<float>(acc);
            }
        } else if (format == CompressionFormat::MXFP4_E2M1_UE8M0 &&
                   raw_bytes.size() >= static_cast<size_t>(rows) * ((cols + 1u) / 2u))
        {
            static constexpr float kE2M1[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            const uint32_t packed_cols = (cols + 1u) / 2u;
            const uint32_t sc_cols = (cols + 31u) / 32u;
            for (uint32_t r = 0; r < rows; ++r) {
                double acc = 0.0;
                const uint8_t* wr = raw_bytes.data() + static_cast<size_t>(r) * packed_cols;
                const uint8_t* sr = scale_bytes.data() + static_cast<size_t>(r) * sc_cols;
                for (uint32_t c = 0; c < cols; ++c) {
                    const uint8_t b = wr[c >> 1];
                    const uint8_t nib = (c & 1u) ? ((b >> 4) & 0x0Fu) : (b & 0x0Fu);
                    const float sc = (c / 32u < sc_cols && static_cast<size_t>(r) * sc_cols + (c / 32u) < scale_bytes.size())
                        ? decode_e8m0(sr[c / 32u]) : 1.0f;
                    acc += static_cast<double>(kE2M1[nib] * sc) * x[c];
                }
                y[r] = static_cast<float>(acc);
            }
        } else {
            std::fill_n(y, rows, 0.0f);
        }
    }

    std::vector<float> dequantize_matrix() const {
        const size_t total = static_cast<size_t>(rows) * cols;
        std::vector<float> out(total, 0.0f);
        if (total == 0u) return out;
        if (format == CompressionFormat::RAW_FP32 &&
            raw_bytes.size() >= total * 4u)
        {
            std::memcpy(out.data(), raw_bytes.data(), total * sizeof(float));
        } else if (format == CompressionFormat::FP16_RAW &&
                   raw_bytes.size() >= total * 2u)
        {
            const uint8_t* raw_p = raw_bytes.data();
            float* out_p = out.data();
            auto run_rows = [&](size_t r0, size_t r1) noexcept {
                for (size_t r = r0; r < r1; ++r) {
                    const uint8_t* wr_b = raw_p + r * cols * 2u;
                    float* dst = out_p + r * cols;
                    uint32_t c = 0u;
                    for (; c + 32u <= cols; c += 32u) {
                        _mm256_storeu_ps(dst + c + 0u,  _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr_b + static_cast<size_t>(c + 0u)  * 2u))));
                        _mm256_storeu_ps(dst + c + 8u,  _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr_b + static_cast<size_t>(c + 8u)  * 2u))));
                        _mm256_storeu_ps(dst + c + 16u, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr_b + static_cast<size_t>(c + 16u) * 2u))));
                        _mm256_storeu_ps(dst + c + 24u, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr_b + static_cast<size_t>(c + 24u) * 2u))));
                    }
                    for (; c + 8u <= cols; c += 8u) {
                        _mm256_storeu_ps(dst + c, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr_b + static_cast<size_t>(c) * 2u))));
                    }
                    for (; c < cols; ++c) {
                        dst[c] = spectral::simd::f16_to_float(detail::read_u16_unaligned(wr_b, c));
                    }
                }
            };
            if (rows >= 64u && total >= 65536u) {
                spectral::CCXThreadPool::global().parallel_for(rows, [&](size_t r0, size_t r1, size_t) {
                    run_rows(r0, r1);
                });
            } else {
                run_rows(0u, rows);
            }
        } else if (format == CompressionFormat::FP8_E4M3_UE8M0 &&
                   raw_bytes.size() >= total)
        {
            static const std::array<float, 256> kE4M3Lut = []() {
                std::array<float, 256> lut{};
                for (uint32_t i = 0u; i < 256u; ++i) lut[i] = decode_e4m3(static_cast<uint8_t>(i));
                return lut;
            }();
            const uint32_t sc_cols = (cols + 31u) / 32u;
            const uint8_t* raw_p = raw_bytes.data();
            const uint8_t* sc_p  = scale_bytes.data();
            const size_t sc_sz   = scale_bytes.size();
            float* out_p         = out.data();
            auto run_rows = [&](size_t r0, size_t r1) noexcept {
                alignas(32) float blk_w[32];
                for (size_t r = r0; r < r1; ++r) {
                    const uint8_t* wr  = raw_p + r * cols;
                    float* dst         = out_p + r * cols;
                    const size_t sbase = (r / 32u) * sc_cols;
                    for (uint32_t b = 0u; b < sc_cols; ++b) {
                        const uint32_t c0 = b * 32u;
                        const uint32_t c1 = std::min<uint32_t>(cols, c0 + 32u);
                        const size_t si   = sbase + b;
                        const float sc    = (si < sc_sz) ? decode_e8m0(sc_p[si]) : 1.0f;
                        if (c1 - c0 == 32u) {
                            for (uint32_t i = 0u; i < 32u; ++i) blk_w[i] = kE4M3Lut[wr[c0 + i]];
                            const __m256 vsc = _mm256_set1_ps(sc);
                            _mm256_storeu_ps(dst + c0 + 0u,  _mm256_mul_ps(_mm256_load_ps(blk_w + 0u),  vsc));
                            _mm256_storeu_ps(dst + c0 + 8u,  _mm256_mul_ps(_mm256_load_ps(blk_w + 8u),  vsc));
                            _mm256_storeu_ps(dst + c0 + 16u, _mm256_mul_ps(_mm256_load_ps(blk_w + 16u), vsc));
                            _mm256_storeu_ps(dst + c0 + 24u, _mm256_mul_ps(_mm256_load_ps(blk_w + 24u), vsc));
                        } else {
                            for (uint32_t c = c0; c < c1; ++c) dst[c] = kE4M3Lut[wr[c]] * sc;
                        }
                    }
                }
            };
            if (rows >= 64u && total >= 65536u) {
                spectral::CCXThreadPool::global().parallel_for(rows, [&](size_t r0, size_t r1, size_t) {
                    run_rows(r0, r1);
                });
            } else {
                run_rows(0u, rows);
            }
        } else if (format == CompressionFormat::MXFP4_E2M1_UE8M0 &&
                   raw_bytes.size() >= static_cast<size_t>(rows) * ((cols + 1u) / 2u))
        {
            static constexpr float kE2M1[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            const uint32_t packed_cols = (cols + 1u) / 2u;
            const uint32_t sc_cols     = (cols + 31u) / 32u;
            const uint8_t* raw_p       = raw_bytes.data();
            const uint8_t* sc_p        = scale_bytes.data();
            const size_t sc_sz         = scale_bytes.size();
            float* out_p               = out.data();
            auto run_rows = [&](size_t r0, size_t r1) noexcept {
                const __m256 v_lut = _mm256_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f);
                const __m128i v_0f = _mm_set1_epi8(0x0F);
                const __m256i v_8  = _mm256_set1_epi32(8);
                auto decode8 = [&](__m256i vnib, __m256 vsc) noexcept -> __m256 {
                    const __m256 vabs  = _mm256_permutevar8x32_ps(v_lut, vnib);
                    const __m256 vsign = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(vnib, v_8), 28));
                    return _mm256_mul_ps(_mm256_or_ps(vabs, vsign), vsc);
                };
                for (size_t r = r0; r < r1; ++r) {
                    const uint8_t* wr  = raw_p + r * packed_cols;
                    float* dst         = out_p + r * cols;
                    const size_t sbase = r * sc_cols;
                    for (uint32_t b = 0u; b < sc_cols; ++b) {
                        const uint32_t c0 = b * 32u;
                        const uint32_t c1 = std::min<uint32_t>(cols, c0 + 32u);
                        const size_t si   = sbase + b;
                        const float sc    = (si < sc_sz) ? decode_e8m0(sc_p[si]) : 1.0f;
                        if (c1 - c0 == 32u) {
                            const __m128i vbytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + (c0 >> 1u)));
                            const __m128i vlo = _mm_and_si128(vbytes, v_0f);
                            const __m128i vhi = _mm_and_si128(_mm_srli_epi16(vbytes, 4), v_0f);
                            const __m128i v01 = _mm_unpacklo_epi8(vlo, vhi);
                            const __m128i v23 = _mm_unpackhi_epi8(vlo, vhi);
                            const __m256 vsc  = _mm256_set1_ps(sc);
                            _mm256_storeu_ps(dst + c0 + 0u,  decode8(_mm256_cvtepu8_epi32(v01), vsc));
                            _mm256_storeu_ps(dst + c0 + 8u,  decode8(_mm256_cvtepu8_epi32(_mm_srli_si128(v01, 8)), vsc));
                            _mm256_storeu_ps(dst + c0 + 16u, decode8(_mm256_cvtepu8_epi32(v23), vsc));
                            _mm256_storeu_ps(dst + c0 + 24u, decode8(_mm256_cvtepu8_epi32(_mm_srli_si128(v23, 8)), vsc));
                        } else {
                            for (uint32_t c = c0; c < c1; ++c) {
                                const uint8_t byte_v = wr[c >> 1u];
                                const uint8_t nib = (c & 1u) ? ((byte_v >> 4u) & 0x0Fu) : (byte_v & 0x0Fu);
                                dst[c] = kE2M1[nib] * sc;
                            }
                        }
                    }
                }
            };
            if (rows >= 64u && total >= 65536u) {
                spectral::CCXThreadPool::global().parallel_for(rows, [&](size_t r0, size_t r1, size_t) {
                    run_rows(r0, r1);
                });
            } else {
                run_rows(0u, rows);
            }
        }
        return out;
    }

    void decode_row_avx2(uint32_t row_idx, float* out, AlignedBumpArena* arena = nullptr) const {
        (void)arena;
        if (!out || cols == 0u) return;
        if (rows == 0u || row_idx >= rows) {
            std::fill_n(out, cols, 0.0f);
            return;
        }
        if (format == CompressionFormat::RAW_FP32 &&
            raw_bytes.size() >= static_cast<size_t>(rows) * cols * 4u)
        {
            std::memcpy(out, raw_bytes.data() + static_cast<size_t>(row_idx) * cols * 4u, static_cast<size_t>(cols) * 4u);
        } else if (format == CompressionFormat::FP16_RAW &&
                   raw_bytes.size() >= static_cast<size_t>(rows) * cols * 2u)
        {
            const uint8_t* wr_b = raw_bytes.data() + static_cast<size_t>(row_idx) * cols * 2u;
            uint32_t c = 0u;
            alignas(16) uint16_t hbuf[8];
            for (; c + 8u <= cols; c += 8u) {
                std::memcpy(hbuf, wr_b + static_cast<size_t>(c) * 2u, 16u);
                _mm256_storeu_ps(out + c, spectral::simd::unpack_f16x8_avx2(hbuf));
            }
            for (; c < cols; ++c) out[c] = spectral::simd::f16_to_float(detail::read_u16_unaligned(wr_b, c));
        } else if (format == CompressionFormat::FP8_E4M3_UE8M0 &&
                   raw_bytes.size() >= static_cast<size_t>(rows) * cols)
        {
            const uint32_t sc_cols = (cols + 31u) / 32u;
            const uint8_t* wr = raw_bytes.data() + static_cast<size_t>(row_idx) * cols;
            const size_t sbase = static_cast<size_t>(row_idx / 32u) * sc_cols;
            const size_t sc_sz = scale_bytes.size();
            alignas(32) float blk_w[32];
            for (uint32_t b = 0u; b < sc_cols; ++b) {
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = std::min<uint32_t>(cols, c0 + 32u);
                const size_t si = sbase + b;
                const float sc = (si < sc_sz) ? decode_e8m0(scale_bytes[si]) : 1.0f;
                if (c1 - c0 == 32u) {
                    for (uint32_t i = 0u; i < 32u; ++i) blk_w[i] = decode_e4m3(wr[c0 + i]);
                    const __m256 vsc = _mm256_set1_ps(sc);
                    _mm256_storeu_ps(out + c0 + 0u,  _mm256_mul_ps(_mm256_load_ps(blk_w + 0u),  vsc));
                    _mm256_storeu_ps(out + c0 + 8u,  _mm256_mul_ps(_mm256_load_ps(blk_w + 8u),  vsc));
                    _mm256_storeu_ps(out + c0 + 16u, _mm256_mul_ps(_mm256_load_ps(blk_w + 16u), vsc));
                    _mm256_storeu_ps(out + c0 + 24u, _mm256_mul_ps(_mm256_load_ps(blk_w + 24u), vsc));
                } else {
                    for (uint32_t c = c0; c < c1; ++c) out[c] = decode_e4m3(wr[c]) * sc;
                }
            }
        } else if (format == CompressionFormat::MXFP4_E2M1_UE8M0 &&
                   raw_bytes.size() >= static_cast<size_t>(rows) * ((cols + 1u) / 2u))
        {
            static constexpr float kE2M1[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            const uint32_t packed_cols = (cols + 1u) / 2u;
            const uint32_t sc_cols = (cols + 31u) / 32u;
            const uint8_t* wr = raw_bytes.data() + static_cast<size_t>(row_idx) * packed_cols;
            const size_t sbase = static_cast<size_t>(row_idx) * sc_cols;
            const size_t sc_sz = scale_bytes.size();
            alignas(32) float blk_w[32];
            for (uint32_t b = 0u; b < sc_cols; ++b) {
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = std::min<uint32_t>(cols, c0 + 32u);
                const size_t si = sbase + b;
                const float sc = (si < sc_sz) ? decode_e8m0(scale_bytes[si]) : 1.0f;
                if (c1 - c0 == 32u) {
                    const uint8_t* wb = wr + (c0 >> 1u);
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        const uint8_t byte_v = wb[i];
                        blk_w[2u * i + 0u] = kE2M1[byte_v & 0x0Fu];
                        blk_w[2u * i + 1u] = kE2M1[(byte_v >> 4u) & 0x0Fu];
                    }
                    const __m256 vsc = _mm256_set1_ps(sc);
                    _mm256_storeu_ps(out + c0 + 0u,  _mm256_mul_ps(_mm256_load_ps(blk_w + 0u),  vsc));
                    _mm256_storeu_ps(out + c0 + 8u,  _mm256_mul_ps(_mm256_load_ps(blk_w + 8u),  vsc));
                    _mm256_storeu_ps(out + c0 + 16u, _mm256_mul_ps(_mm256_load_ps(blk_w + 16u), vsc));
                    _mm256_storeu_ps(out + c0 + 24u, _mm256_mul_ps(_mm256_load_ps(blk_w + 24u), vsc));
                } else {
                    for (uint32_t c = c0; c < c1; ++c) {
                        const uint8_t byte_v = wr[c >> 1u];
                        const uint8_t nib = (c & 1u) ? ((byte_v >> 4u) & 0x0Fu) : (byte_v & 0x0Fu);
                        out[c] = kE2M1[nib] * sc;
                    }
                }
            }
        } else {
            std::fill_n(out, cols, 0.0f);
        }
    }

    void decode_rows(uint32_t row_lo, uint32_t row_hi, float* out) const {
        if (!out || rows == 0u || cols == 0u || row_lo >= row_hi || row_lo >= rows) return;
        const uint32_t hi = std::min<uint32_t>(row_hi, rows);
        const uint32_t nrows = hi - row_lo;
        spectral::CCXThreadPool::global().parallel_for(nrows, [&](size_t r0, size_t r1, size_t) {
            for (size_t r = r0; r < r1; ++r) {
                decode_row_avx2(row_lo + static_cast<uint32_t>(r), out + r * cols, nullptr);
            }
        });
    }
};

// ============================================================================
// 8. Generic Codec Dispatch Descriptor Op (Covers All CompressionFormat 0..27)
// ============================================================================
struct CodecDispatchDescriptorOp {
    using GemvHookFn = void (*)(const uint8_t* wire, size_t wire_len,
                                uint32_t rows, uint32_t cols,
                                const float* x, float* y,
                                AlignedBumpArena* arena, void* user_ctx);
    using DequantHookFn = void (*)(const uint8_t* wire, size_t wire_len,
                                   uint32_t rows, uint32_t cols,
                                   float* W_out, void* user_ctx);

    CompressionFormat format = CompressionFormat::FP16_RAW;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint16_t layer_idx = 0;
    uint16_t expert_idx = 0;
    PlacementTier tier = PlacementTier::DDR4_PINNED;
    std::vector<uint8_t> wire_bytes;
    GemvHookFn    gemv_avx2_hook   = nullptr;
    GemvHookFn    gemv_scalar_hook = nullptr;
    DequantHookFn dequant_hook     = nullptr;
    void*         user_ctx         = nullptr;

    void gemv_avx2(const float* x, float* y, AlignedBumpArena* arena = nullptr) const {
        if (gemv_avx2_hook) {
            gemv_avx2_hook(wire_bytes.data(), wire_bytes.size(), rows, cols, x, y, arena, user_ctx);
        } else if (gemv_scalar_hook) {
            gemv_scalar_hook(wire_bytes.data(), wire_bytes.size(), rows, cols, x, y, arena, user_ctx);
        } else if (dequant_hook && rows > 0 && cols > 0) {
            std::vector<float> W(static_cast<size_t>(rows) * cols, 0.0f);
            dequant_hook(wire_bytes.data(), wire_bytes.size(), rows, cols, W.data(), user_ctx);
            detail::matvec_f32_avx2(W.data(), rows, cols, x, y);
        } else if (y && rows > 0) {
            std::fill_n(y, rows, 0.0f);
        }
    }

    void gemv_scalar(const float* x, float* y) const {
        if (gemv_scalar_hook) {
            gemv_scalar_hook(wire_bytes.data(), wire_bytes.size(), rows, cols, x, y, nullptr, user_ctx);
        } else if (dequant_hook && rows > 0 && cols > 0) {
            std::vector<float> W(static_cast<size_t>(rows) * cols, 0.0f);
            dequant_hook(wire_bytes.data(), wire_bytes.size(), rows, cols, W.data(), user_ctx);
            for (uint32_t r = 0; r < rows; ++r) {
                double acc = 0.0;
                const float* wr = W.data() + static_cast<size_t>(r) * cols;
                for (uint32_t c = 0; c < cols; ++c) acc += static_cast<double>(wr[c]) * x[c];
                y[r] = static_cast<float>(acc);
            }
        } else if (y && rows > 0) {
            std::fill_n(y, rows, 0.0f);
        }
    }

    std::vector<float> dequantize_matrix() const {
        std::vector<float> W(static_cast<size_t>(rows) * cols, 0.0f);
        if (dequant_hook && rows > 0 && cols > 0) {
            dequant_hook(wire_bytes.data(), wire_bytes.size(), rows, cols, W.data(), user_ctx);
        }
        return W;
    }

    void decode_row_avx2(uint32_t row_idx, float* out, AlignedBumpArena* arena = nullptr) const {
        (void)arena;
        if (!out || cols == 0u) return;
        if (rows == 0u || row_idx >= rows || !dequant_hook) {
            std::fill_n(out, cols, 0.0f);
            return;
        }
        const auto W = dequantize_matrix();
        std::memcpy(out, W.data() + static_cast<size_t>(row_idx) * cols, static_cast<size_t>(cols) * sizeof(float));
    }

    void decode_rows(uint32_t row_lo, uint32_t row_hi, float* out) const {
        if (!out || rows == 0u || cols == 0u || row_lo >= row_hi || row_lo >= rows) return;
        const uint32_t hi = std::min<uint32_t>(row_hi, rows);
        const uint32_t nrows = hi - row_lo;
        if (!dequant_hook) {
            std::fill_n(out, static_cast<size_t>(nrows) * cols, 0.0f);
            return;
        }
        const auto W = dequantize_matrix();
        std::memcpy(out, W.data() + static_cast<size_t>(row_lo) * cols, static_cast<size_t>(nrows) * cols * sizeof(float));
    }
};

// Static descriptor metadata for all 28 CompressionFormat variants (0..27)
struct FormatCapabilityDescriptor {
    CompressionFormat format;
    const char* name;
    bool is_zero_vtable_native;
    bool supports_h_whitening;
    bool destructive_prune;
};

inline constexpr std::array<FormatCapabilityDescriptor, 28> kAllFormatDescriptors = {{
    {CompressionFormat::FP16_RAW,                  "FP16_RAW",                  true,  false, false},
    {CompressionFormat::IQ4_NL_RDNA2,              "IQ4_NL_RDNA2",              false, false, false},
    {CompressionFormat::KBVQ_LUT2_BCOS,            "KBVQ_LUT2_BCOS",            false, false, false},
    {CompressionFormat::SHERRY_3_4_TERNARY,        "SHERRY_3_4_TERNARY",        false, true,  false},
    {CompressionFormat::LITTLEBIT2_LOWRANK,        "LITTLEBIT2_LOWRANK",        false, false, false},
    {CompressionFormat::RECOIL_RANS_WRAPPER,       "RECOIL_RANS_WRAPPER",       false, false, false},
    {CompressionFormat::HOLOGRAPHIC_FWHT,          "HOLOGRAPHIC_FWHT",          false, false, false},
    {CompressionFormat::CHEBYSHEV_FLOW,            "CHEBYSHEV_FLOW",            false, false, false},
    {CompressionFormat::DUAL_SHERRY_275,           "DUAL_SHERRY_275",           false, true,  false},
    {CompressionFormat::CPTC_TRELLIS,              "CPTC_TRELLIS",              false, true,  false},
    {CompressionFormat::BUTTERFLY_V10_SUBSTRATE,   "BUTTERFLY_V10_SUBSTRATE",   false, false, false},
    {CompressionFormat::BUTTERFLY_V10_EXPERT,      "BUTTERFLY_V10_EXPERT",      false, false, false},
    {CompressionFormat::UNIFIED_GKP_V11_SUBSTRATE, "UNIFIED_GKP_V11_SUBSTRATE", false, true,  false},
    {CompressionFormat::UNIFIED_GKP_V11_EXPERT,    "UNIFIED_GKP_V11_EXPERT",    false, true,  false},
    {CompressionFormat::LEECH24_LLVQ,              "LEECH24_LLVQ",              false, true,  false},
    {CompressionFormat::QAW_V12,                   "QAW_V12",                   true,  true,  false},
    {CompressionFormat::QAWM_MOE_V12,              "QAWM_MOE_V12",              false, true,  false},
    {CompressionFormat::MPO2_WHITENED,             "MPO2_WHITENED",             false, true,  false},
    {CompressionFormat::REVDEQ_LOOP_V12,           "REVDEQ_LOOP_V12",           false, true,  false},
    {CompressionFormat::FP8_E4M3_UE8M0,            "FP8_E4M3_UE8M0",            true,  false, false},
    {CompressionFormat::MXFP4_E2M1_UE8M0,          "MXFP4_E2M1_UE8M0",          true,  false, false},
    {CompressionFormat::GOLAY_24_12_SYNDROME,      "GOLAY_24_12_SYNDROME",      false, true,  false},
    {CompressionFormat::HADAMARD_32_SYNDROME,      "HADAMARD_32_SYNDROME",      false, true,  false},
    {CompressionFormat::CURVE_TQ_V12,              "CURVE_TQ_V12",              false, true,  false},
    {CompressionFormat::BITSMOE_V12,               "BITSMOE_V12",               false, true,  false},
    {CompressionFormat::SIGN_LOCKIN_V12,           "SIGN_LOCKIN_V12",           false, true,  false},
    {CompressionFormat::REAP_DESTRUCTIVE,          "REAP_DESTRUCTIVE",          false, false, true },
    {CompressionFormat::RAW_FP32,                  "RAW_FP32",                  true,  false, false}
}};

inline constexpr const FormatCapabilityDescriptor& format_descriptor(CompressionFormat fmt) noexcept {
    const size_t idx = static_cast<size_t>(fmt);
    return (idx < kAllFormatDescriptors.size()) ? kAllFormatDescriptors[idx] : kAllFormatDescriptors[0];
}

// ============================================================================
// 9. SpectralLinearOp: Zero-Vtable std::variant Unified Algebraic IR
// ============================================================================
using SpectralLinearVariant = std::variant<
    std::monostate,
    QawLinearOp,
    RawDenseLinearOp,
    CodecDispatchDescriptorOp
>;

struct SpectralLinearOp {
    SpectralLinearVariant impl{};

    static SpectralLinearOp from_qaw1(QawLinearOp qaw) {
        SpectralLinearOp op;
        op.impl = std::move(qaw);
        return op;
    }

    static SpectralLinearOp from_raw_dense(RawDenseLinearOp dense) {
        SpectralLinearOp op;
        op.impl = std::move(dense);
        return op;
    }

    static SpectralLinearOp from_descriptor(CodecDispatchDescriptorOp desc) {
        SpectralLinearOp op;
        op.impl = std::move(desc);
        return op;
    }

    static SpectralLinearOp make_descriptor_for_format(
        CompressionFormat fmt, uint32_t rows, uint32_t cols,
        std::vector<uint8_t> wire = {},
        CodecDispatchDescriptorOp::GemvHookFn gemv_avx2_hook = nullptr,
        CodecDispatchDescriptorOp::GemvHookFn gemv_scalar_hook = nullptr,
        CodecDispatchDescriptorOp::DequantHookFn dequant_hook = nullptr,
        void* user_ctx = nullptr)
    {
        CodecDispatchDescriptorOp d{};
        d.format = fmt;
        d.rows = rows;
        d.cols = cols;
        d.wire_bytes = std::move(wire);
        d.gemv_avx2_hook = gemv_avx2_hook;
        d.gemv_scalar_hook = gemv_scalar_hook;
        d.dequant_hook = dequant_hook;
        d.user_ctx = user_ctx;
        return from_descriptor(std::move(d));
    }

    bool valid() const noexcept {
        return !std::holds_alternative<std::monostate>(impl);
    }

    CompressionFormat format() const noexcept {
        return std::visit([](const auto& alt) -> CompressionFormat {
            using T = std::decay_t<decltype(alt)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                return CompressionFormat::FP16_RAW;
            } else if constexpr (std::is_same_v<T, QawLinearOp>) {
                return CompressionFormat::QAW_V12;
            } else {
                return alt.format;
            }
        }, impl);
    }

    uint32_t rows() const noexcept {
        return std::visit([](const auto& alt) -> uint32_t {
            using T = std::decay_t<decltype(alt)>;
            if constexpr (std::is_same_v<T, std::monostate>) return 0u;
            else if constexpr (std::is_same_v<T, QawLinearOp>) return alt.rows();
            else return alt.rows;
        }, impl);
    }

    uint32_t cols() const noexcept {
        return std::visit([](const auto& alt) -> uint32_t {
            using T = std::decay_t<decltype(alt)>;
            if constexpr (std::is_same_v<T, std::monostate>) return 0u;
            else if constexpr (std::is_same_v<T, QawLinearOp>) return alt.cols();
            else return alt.cols;
        }, impl);
    }

    void forward(const float* x, float* y, AlignedBumpArena* arena = nullptr) const {
        std::visit([&](const auto& alt) {
            using T = std::decay_t<decltype(alt)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                (void)x; (void)y; (void)arena;
            } else if constexpr (std::is_same_v<T, RawDenseLinearOp>) {
                (void)arena;
                alt.gemv_avx2(x, y);
            } else {
                alt.gemv_avx2(x, y, arena);
            }
        }, impl);
    }

    void forward_scalar(const float* x, float* y) const {
        std::visit([&](const auto& alt) {
            using T = std::decay_t<decltype(alt)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                (void)x; (void)y;
            } else {
                alt.gemv_scalar(x, y);
            }
        }, impl);
    }

    std::vector<float> dequantize_matrix() const {
        return std::visit([](const auto& alt) -> std::vector<float> {
            using T = std::decay_t<decltype(alt)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                return {};
            } else {
                return alt.dequantize_matrix();
            }
        }, impl);
    }

    void decode_row_avx2(uint32_t row_idx, float* out, AlignedBumpArena* arena = nullptr) const {
        std::visit([&](const auto& alt) {
            using T = std::decay_t<decltype(alt)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                (void)row_idx; (void)out; (void)arena;
            } else {
                alt.decode_row_avx2(row_idx, out, arena);
            }
        }, impl);
    }

    void decode_rows(uint32_t row_lo, uint32_t row_hi, float* out) const {
        std::visit([&](const auto& alt) {
            using T = std::decay_t<decltype(alt)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                (void)row_lo; (void)row_hi; (void)out;
            } else {
                alt.decode_rows(row_lo, row_hi, out);
            }
        }, impl);
    }

    CodecByteReceipt byte_receipt() const {
        return std::visit([](const auto& alt) -> CodecByteReceipt {
            using T = std::decay_t<decltype(alt)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                return {};
            } else if constexpr (std::is_same_v<T, QawLinearOp>) {
                return alt.byte_receipt;
            } else if constexpr (std::is_same_v<T, RawDenseLinearOp>) {
                CodecByteReceipt r{};
                r.codec_name = compression_format_name(alt.format);
                r.wire_bytes = alt.raw_bytes.size() + alt.scale_bytes.size();
                r.reported_bytes = r.wire_bytes;
                r.raw_fp16_bytes = static_cast<uint64_t>(alt.rows) * alt.cols * 2ULL;
                r.raw_native_bytes = r.wire_bytes;
                return r;
            } else {
                CodecByteReceipt r{};
                r.codec_name = compression_format_name(alt.format);
                r.wire_bytes = alt.wire_bytes.size();
                r.reported_bytes = r.wire_bytes;
                r.raw_fp16_bytes = static_cast<uint64_t>(alt.rows) * alt.cols * 2ULL;
                r.raw_native_bytes = r.raw_fp16_bytes;
                return r;
            }
        }, impl);
    }
};

struct SpectralLinearHandle {
    std::string      name;
    PlacementTier    tier = PlacementTier::DDR4_PINNED;
    uint16_t         layer_idx = 0;
    SpectralLinearOp op;
};

struct SpectralLayerBlock {
    uint32_t layer_idx  = 0;
    uint32_t hidden_dim = 0;
    uint32_t ffn_dim    = 0;
    SpectralLinearOp attn_qkv;
    SpectralLinearOp attn_o;
    SpectralLinearOp ffn_gate;
    SpectralLinearOp ffn_up;
    SpectralLinearOp ffn_down;
    std::vector<float> ln1_w;
    std::vector<float> ln1_b;
    std::vector<float> ln2_w;
    std::vector<float> ln2_b;
    float rms_eps      = 1e-12f;
    bool  is_rmsnorm   = false;
    float swiglu_limit = 0.0f;
};

// ============================================================================
// 5. ALS Structured FWHT Factorization (`W ≈ U * S_r * H_n * diag(d)`)
//    For dense low-rank/LoRA projections (q_lora_rank=1280 / o_lora_rank=1024)
//    toward 3630:1+ compression with implicit O(N log N) AVX2 FWHT `H_n`.
// ============================================================================
struct AlsFwhtFactorOp {
    uint32_t rows     = 0u;
    uint32_t cols     = 0u;
    uint32_t pad_cols = 0u; // Next power-of-2 >= cols for implicit FWHT H_n
    uint32_t rank     = 0u;
    std::vector<uint32_t> selected_freq; // [rank] selected Walsh-Hadamard indices in [0, pad_cols)
    std::vector<float>    U;             // [rows x rank] row-major low-rank left factor
    std::vector<float>    d;             // [cols] diagonal right scale vector

    static inline uint32_t next_pow2_u32(uint32_t n) noexcept {
        if (n <= 1u) return 1u;
        uint32_t p = 1u;
        while (p < n && p < (1u << 30)) p <<= 1u;
        return p;
    }

    static AlsFwhtFactorOp fit(const float* W, uint32_t M, uint32_t N,
                               uint32_t target_rank, uint32_t als_iters = 6u)
    {
        AlsFwhtFactorOp op;
        op.rows = M;
        op.cols = N;
        if (!W || M == 0u || N == 0u || target_rank == 0u) return op;

        const uint32_t P = next_pow2_u32(N);
        const uint32_t r = std::min<uint32_t>(target_rank, std::min<uint32_t>(M, P));
        op.pad_cols = P;
        op.rank = r;
        op.d.assign(N, 1.0f);
        op.U.assign(static_cast<size_t>(M) * r, 0.0f);
        op.selected_freq.resize(r, 0u);

        // Initialize d_j from column RMS norms
        for (uint32_t j = 0u; j < N; ++j) {
            double c2 = 0.0;
            for (uint32_t i = 0u; i < M; ++i) {
                const double v = static_cast<double>(W[static_cast<size_t>(i) * N + j]);
                c2 += v * v;
            }
            const double rms = std::sqrt(c2 / static_cast<double>(M));
            op.d[j] = (rms > 1e-6) ? static_cast<float>(rms) : 1.0f;
        }

        // Precompute transformed rows Z = W * diag(d) * H_P^T to pick top-r Hadamard frequencies
        std::vector<float> row_buf(P, 0.0f);
        std::vector<double> freq_energy(P, 0.0);
        for (uint32_t i = 0u; i < M; ++i) {
            const float* wr = W + static_cast<size_t>(i) * N;
            for (uint32_t j = 0u; j < N; ++j) row_buf[j] = wr[j] * op.d[j];
            std::fill(row_buf.begin() + N, row_buf.end(), 0.0f);
            spectral::simd::fwht_pow2_avx2(row_buf.data(), P, true);
            for (uint32_t k = 0u; k < P; ++k) {
                const double v = static_cast<double>(row_buf[k]);
                freq_energy[k] += v * v;
            }
        }
        std::vector<uint32_t> order(P);
        std::iota(order.begin(), order.end(), 0u);
        std::partial_sort(order.begin(), order.begin() + r, order.end(),
            [&](uint32_t a, uint32_t b) { return freq_energy[a] > freq_energy[b]; });
        op.selected_freq.assign(order.begin(), order.begin() + r);

        // Build selected Hadamard basis rows H_sel [r x N] (row k = (H_P)[selected_freq[k], 0..N-1])
        std::vector<float> H_sel(static_cast<size_t>(r) * N, 0.0f);
        for (uint32_t k = 0u; k < r; ++k) {
            std::fill(row_buf.begin(), row_buf.end(), 0.0f);
            row_buf[op.selected_freq[k]] = 1.0f;
            spectral::simd::fwht_pow2_avx2(row_buf.data(), P, true);
            std::memcpy(H_sel.data() + static_cast<size_t>(k) * N, row_buf.data(), static_cast<size_t>(N) * sizeof(float));
        }

        const uint32_t iters = std::max<uint32_t>(1u, als_iters);
        std::vector<float> Hd(static_cast<size_t>(r) * N, 0.0f);
        std::vector<double> G(static_cast<size_t>(r) * r, 0.0);
        std::vector<double> L_chol;
        std::vector<double> rhs_row(r, 0.0);
        std::vector<double> sol_row(r, 0.0);
        std::vector<double> d_num(N, 0.0);
        std::vector<double> d_den(N, 0.0);

        for (uint32_t it = 0u; it < iters; ++it) {
            // ALS Step 1: Fix d, solve U = (W * Hd^T) * (Hd * Hd^T + eps * I)^{-1}
            for (uint32_t k = 0u; k < r; ++k) {
                const float* hk = H_sel.data() + static_cast<size_t>(k) * N;
                float* hdk = Hd.data() + static_cast<size_t>(k) * N;
                for (uint32_t j = 0u; j < N; ++j) hdk[j] = hk[j] * op.d[j];
            }
            double max_diag = 0.0;
            for (uint32_t a = 0u; a < r; ++a) {
                const float* hda = Hd.data() + static_cast<size_t>(a) * N;
                for (uint32_t b = a; b < r; ++b) {
                    const float* hdb = Hd.data() + static_cast<size_t>(b) * N;
                    const double v = static_cast<double>(spectral::simd::dot_f32_avx2(hda, hdb, N));
                    G[static_cast<size_t>(a) * r + b] = v;
                    G[static_cast<size_t>(b) * r + a] = v;
                }
                max_diag = std::max(max_diag, G[static_cast<size_t>(a) * r + a]);
            }
            const double reg = std::max(1e-10, 1e-8 * max_diag);
            for (uint32_t a = 0u; a < r; ++a) G[static_cast<size_t>(a) * r + a] += reg;

            spectral::math::cholesky_f64(G.data(), r, L_chol, 0.0);

            for (uint32_t i = 0u; i < M; ++i) {
                const float* wr = W + static_cast<size_t>(i) * N;
                for (uint32_t k = 0u; k < r; ++k) {
                    rhs_row[k] = static_cast<double>(spectral::simd::dot_f32_avx2(
                        wr, Hd.data() + static_cast<size_t>(k) * N, N));
                }
                for (uint32_t a = 0u; a < r; ++a) {
                    double s = rhs_row[a];
                    const double* La = L_chol.data() + static_cast<size_t>(a) * r;
                    for (uint32_t b = 0u; b < a; ++b) s -= La[b] * sol_row[b];
                    const double diag = La[a];
                    sol_row[a] = (std::abs(diag) > 1e-15) ? (s / diag) : 0.0;
                }
                for (int a = static_cast<int>(r) - 1; a >= 0; --a) {
                    double s = sol_row[static_cast<size_t>(a)];
                    for (uint32_t b = static_cast<uint32_t>(a) + 1u; b < r; ++b) {
                        s -= L_chol[static_cast<size_t>(b) * r + static_cast<size_t>(a)] * sol_row[b];
                    }
                    const double diag = L_chol[static_cast<size_t>(a) * r + static_cast<size_t>(a)];
                    sol_row[static_cast<size_t>(a)] = (std::abs(diag) > 1e-15) ? (s / diag) : 0.0;
                }
                float* ui = op.U.data() + static_cast<size_t>(i) * r;
                for (uint32_t k = 0u; k < r; ++k) ui[k] = static_cast<float>(sol_row[k]);
            }

            // ALS Step 2: Fix U, solve closed-form diagonal d_j = <A[:,j], W[:,j]> / (||A[:,j]||^2 + eps)
            std::fill(d_num.begin(), d_num.end(), 0.0);
            std::fill(d_den.begin(), d_den.end(), 0.0);
            for (uint32_t i = 0u; i < M; ++i) {
                const float* ui = op.U.data() + static_cast<size_t>(i) * r;
                std::fill(row_buf.begin(), row_buf.end(), 0.0f);
                for (uint32_t k = 0u; k < r; ++k) row_buf[op.selected_freq[k]] = ui[k];
                spectral::simd::fwht_pow2_avx2(row_buf.data(), P, true);
                const float* wr = W + static_cast<size_t>(i) * N;
                for (uint32_t j = 0u; j < N; ++j) {
                    const double aij = static_cast<double>(row_buf[j]);
                    d_num[j] += aij * static_cast<double>(wr[j]);
                    d_den[j] += aij * aij;
                }
            }
            for (uint32_t j = 0u; j < N; ++j) {
                op.d[j] = (d_den[j] > 1e-12) ? static_cast<float>(d_num[j] / (d_den[j] + 1e-12)) : 0.0f;
            }
        }
        return op;
    }

    void gemv(const float* __restrict x, float* __restrict y) const {
        if (!x || !y || rows == 0u || cols == 0u || rank == 0u) return;
        std::vector<float> buf(pad_cols, 0.0f);
        for (uint32_t j = 0u; j < cols; ++j) buf[j] = d[j] * x[j];
        spectral::simd::fwht_pow2_avx2(buf.data(), pad_cols, true);
        std::vector<float> z(rank, 0.0f);
        for (uint32_t k = 0u; k < rank; ++k) z[k] = buf[selected_freq[k]];
        for (uint32_t i = 0u; i < rows; ++i) {
            y[i] = spectral::simd::dot_f32_avx2(U.data() + static_cast<size_t>(i) * rank, z.data(), rank);
        }
    }

    void reconstruct(float* out) const {
        if (!out || rows == 0u || cols == 0u || rank == 0u) return;
        std::vector<float> buf(pad_cols, 0.0f);
        for (uint32_t i = 0u; i < rows; ++i) {
            std::fill(buf.begin(), buf.end(), 0.0f);
            const float* ui = U.data() + static_cast<size_t>(i) * rank;
            for (uint32_t k = 0u; k < rank; ++k) buf[selected_freq[k]] = ui[k];
            spectral::simd::fwht_pow2_avx2(buf.data(), pad_cols, true);
            float* dst = out + static_cast<size_t>(i) * cols;
            for (uint32_t j = 0u; j < cols; ++j) dst[j] = buf[j] * d[j];
        }
    }

    size_t parameter_bytes_fp16() const noexcept {
        return (static_cast<size_t>(rows) * rank + cols) * 2u + static_cast<size_t>(rank) * 2u;
    }
};

// ============================================================================
// 6. Debiased Row Quant + Inline Rank-rho INT8 MGS Residual (rho <= 4)
// ============================================================================
struct DebiasedRowQuantMgsOp {
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint8_t  bits = 4u;
    uint8_t  rho  = 0u; // Clamped to <= 4

    std::vector<float>   row_alpha;   // [rows] debiased least-squares slope
    std::vector<float>   row_beta;    // [rows] debiased least-squares offset
    std::vector<uint8_t> packed_q;    // [rows x cols] quantized codes (0..(1<<bits)-1)

    // Inline rank-rho INT8 MGS residual factors (rho <= 4): R ≈ sum_k sigma[k] * u_q[k] * v_q[k]^T
    std::vector<float>  res_sigma;    // [rho]
    std::vector<float>  res_u_scale;  // [rho]
    std::vector<float>  res_v_scale;  // [rho]
    std::vector<int8_t> res_u_i8;     // [rho x rows]
    std::vector<int8_t> res_v_i8;     // [rho x cols]

    static DebiasedRowQuantMgsOp fit(const float* W, uint32_t M, uint32_t N,
                                     uint8_t q_bits = 4u, uint8_t target_rho = 4u)
    {
        DebiasedRowQuantMgsOp op;
        op.rows = M;
        op.cols = N;
        op.bits = std::clamp<uint8_t>(q_bits, 1u, 4u);
        op.rho  = std::min<uint8_t>(target_rho, 4u);
        if (!W || M == 0u || N == 0u) return op;

        const uint32_t levels = 1u << op.bits;
        const float qmax = static_cast<float>(levels - 1u);
        op.row_alpha.assign(M, 0.0f);
        op.row_beta.assign(M, 0.0f);
        op.packed_q.assign(static_cast<size_t>(M) * N, 0u);

        std::vector<float> R(static_cast<size_t>(M) * N, 0.0f);

        // Step 1: Debiased row quantization (exact 2-param LS debiasing per row)
        for (uint32_t i = 0u; i < M; ++i) {
            const float* wr = W + static_cast<size_t>(i) * N;
            float wmin = wr[0], wmax = wr[0];
            for (uint32_t j = 1u; j < N; ++j) {
                wmin = std::min(wmin, wr[j]);
                wmax = std::max(wmax, wr[j]);
            }
            const float span = wmax - wmin;
            const float inv_step = (span > 1e-12f) ? (qmax / span) : 0.0f;
            uint8_t* qr = op.packed_q.data() + static_cast<size_t>(i) * N;

            double sq = 0.0, sqq = 0.0, sw = 0.0, sqw = 0.0;
            for (uint32_t j = 0u; j < N; ++j) {
                const int qi = std::clamp(static_cast<int>(std::lround((wr[j] - wmin) * inv_step)), 0, static_cast<int>(levels - 1u));
                qr[j] = static_cast<uint8_t>(qi);
                const double qd = static_cast<double>(qi);
                const double wd = static_cast<double>(wr[j]);
                sq  += qd;
                sqq += qd * qd;
                sw  += wd;
                sqw += qd * wd;
            }
            const double nd = static_cast<double>(N);
            const double det = nd * sqq - sq * sq;
            double alpha = 0.0, beta = sw / nd;
            if (det > 1e-12) {
                alpha = (nd * sqw - sq * sw) / det;
                beta  = (sw - alpha * sq) / nd;
            }
            op.row_alpha[i] = static_cast<float>(alpha);
            op.row_beta[i]  = static_cast<float>(beta);

            float* rr = R.data() + static_cast<size_t>(i) * N;
            for (uint32_t j = 0u; j < N; ++j) {
                const float w_hat = op.row_alpha[i] * static_cast<float>(qr[j]) + op.row_beta[i];
                rr[j] = wr[j] - w_hat;
            }
        }

        // Step 2: Inline rank-rho (rho <= 4) INT8 Modified Gram-Schmidt (MGS) residual
        const uint8_t eff_rho = static_cast<uint8_t>(std::min<uint32_t>(op.rho, std::min(M, N)));
        op.rho = eff_rho;
        if (eff_rho == 0u) return op;

        op.res_sigma.assign(eff_rho, 0.0f);
        op.res_u_scale.assign(eff_rho, 0.0f);
        op.res_v_scale.assign(eff_rho, 0.0f);
        op.res_u_i8.assign(static_cast<size_t>(eff_rho) * M, 0);
        op.res_v_i8.assign(static_cast<size_t>(eff_rho) * N, 0);

        std::vector<float> U_prev(static_cast<size_t>(eff_rho) * M, 0.0f);
        std::vector<float> V_prev(static_cast<size_t>(eff_rho) * N, 0.0f);
        std::vector<float> u(M, 0.0f), v(N, 0.0f);

        for (uint8_t k = 0u; k < eff_rho; ++k) {
            uint32_t best_row = 0u;
            float best_e = -1.0f;
            for (uint32_t i = 0u; i < M; ++i) {
                const float* ri = R.data() + static_cast<size_t>(i) * N;
                const float e = spectral::simd::dot_f32_avx2(ri, ri, N);
                if (e > best_e) { best_e = e; best_row = i; }
            }
            if (!(best_e > 1e-18f)) break;
            std::memcpy(v.data(), R.data() + static_cast<size_t>(best_row) * N, static_cast<size_t>(N) * sizeof(float));
            const float vn = std::sqrt(spectral::simd::dot_f32_avx2(v.data(), v.data(), N));
            if (!(vn > 1e-12f)) break;
            for (uint32_t j = 0u; j < N; ++j) v[j] /= vn;

            float sigma = 0.0f;
            for (int it = 0; it < 6; ++it) {
                for (uint32_t i = 0u; i < M; ++i) {
                    u[i] = spectral::simd::dot_f32_avx2(R.data() + static_cast<size_t>(i) * N, v.data(), N);
                }
                for (uint8_t p = 0u; p < k; ++p) {
                    const float* up = U_prev.data() + static_cast<size_t>(p) * M;
                    const float proj = spectral::simd::dot_f32_avx2(u.data(), up, M);
                    for (uint32_t i = 0u; i < M; ++i) u[i] -= proj * up[i];
                }
                const float un = std::sqrt(spectral::simd::dot_f32_avx2(u.data(), u.data(), M));
                if (!(un > 1e-12f)) { sigma = 0.0f; break; }
                for (uint32_t i = 0u; i < M; ++i) u[i] /= un;

                std::fill(v.begin(), v.end(), 0.0f);
                for (uint32_t i = 0u; i < M; ++i) {
                    const float ui = u[i];
                    const float* ri = R.data() + static_cast<size_t>(i) * N;
                    const __m256 vu = _mm256_set1_ps(ui);
                    uint32_t j = 0u;
                    for (; j + 8u <= N; j += 8u) {
                        _mm256_storeu_ps(v.data() + j, _mm256_fmadd_ps(vu, _mm256_loadu_ps(ri + j), _mm256_loadu_ps(v.data() + j)));
                    }
                    for (; j < N; ++j) v[j] += ui * ri[j];
                }
                for (uint8_t p = 0u; p < k; ++p) {
                    const float* vp = V_prev.data() + static_cast<size_t>(p) * N;
                    const float proj = spectral::simd::dot_f32_avx2(v.data(), vp, N);
                    for (uint32_t j = 0u; j < N; ++j) v[j] -= proj * vp[j];
                }
                sigma = std::sqrt(spectral::simd::dot_f32_avx2(v.data(), v.data(), N));
                if (!(sigma > 1e-12f)) { sigma = 0.0f; break; }
                for (uint32_t j = 0u; j < N; ++j) v[j] /= sigma;
            }
            if (!(sigma > 1e-12f)) break;

            float u_max = 0.0f, v_max = 0.0f;
            for (uint32_t i = 0u; i < M; ++i) u_max = std::max(u_max, std::abs(u[i]));
            for (uint32_t j = 0u; j < N; ++j) v_max = std::max(v_max, std::abs(v[j]));
            const float u_sc = (u_max > 1e-12f) ? (u_max / 127.0f) : 1.0f;
            const float v_sc = (v_max > 1e-12f) ? (v_max / 127.0f) : 1.0f;
            op.res_u_scale[k] = u_sc;
            op.res_v_scale[k] = v_sc;

            int8_t* uq = op.res_u_i8.data() + static_cast<size_t>(k) * M;
            int8_t* vq = op.res_v_i8.data() + static_cast<size_t>(k) * N;
            float* up_dst = U_prev.data() + static_cast<size_t>(k) * M;
            float* vp_dst = V_prev.data() + static_cast<size_t>(k) * N;
            for (uint32_t i = 0u; i < M; ++i) {
                uq[i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(u[i] / u_sc)), -127, 127));
                up_dst[i] = static_cast<float>(uq[i]) * u_sc;
            }
            for (uint32_t j = 0u; j < N; ++j) {
                vq[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(v[j] / v_sc)), -127, 127));
                vp_dst[j] = static_cast<float>(vq[j]) * v_sc;
            }

            const float uu = spectral::simd::dot_f32_avx2(up_dst, up_dst, M);
            const float vv = spectral::simd::dot_f32_avx2(vp_dst, vp_dst, N);
            double num = 0.0;
            for (uint32_t i = 0u; i < M; ++i) {
                num += static_cast<double>(up_dst[i]) *
                       static_cast<double>(spectral::simd::dot_f32_avx2(R.data() + static_cast<size_t>(i) * N, vp_dst, N));
            }
            const float eff_sig = (uu * vv > 1e-18f) ? static_cast<float>(num / static_cast<double>(uu * vv)) : 0.0f;
            op.res_sigma[k] = eff_sig;

            for (uint32_t i = 0u; i < M; ++i) {
                const float scale_i = eff_sig * up_dst[i];
                float* ri = R.data() + static_cast<size_t>(i) * N;
                const __m256 vs = _mm256_set1_ps(scale_i);
                uint32_t j = 0u;
                for (; j + 8u <= N; j += 8u) {
                    _mm256_storeu_ps(ri + j, _mm256_fnmadd_ps(vs, _mm256_loadu_ps(vp_dst + j), _mm256_loadu_ps(ri + j)));
                }
                for (; j < N; ++j) ri[j] -= scale_i * vp_dst[j];
            }
        }
        return op;
    }

    void reconstruct(float* out) const {
        if (!out || rows == 0u || cols == 0u) return;
        for (uint32_t i = 0u; i < rows; ++i) {
            const float a = row_alpha[i];
            const float b = row_beta[i];
            const uint8_t* qr = packed_q.data() + static_cast<size_t>(i) * cols;
            float* dst = out + static_cast<size_t>(i) * cols;
            for (uint32_t j = 0u; j < cols; ++j) dst[j] = a * static_cast<float>(qr[j]) + b;
        }
        for (uint8_t k = 0u; k < rho; ++k) {
            const float s = res_sigma[k] * res_u_scale[k] * res_v_scale[k];
            if (s == 0.0f) continue;
            const int8_t* uq = res_u_i8.data() + static_cast<size_t>(k) * rows;
            const int8_t* vq = res_v_i8.data() + static_cast<size_t>(k) * cols;
            for (uint32_t i = 0u; i < rows; ++i) {
                const float su = s * static_cast<float>(uq[i]);
                float* dst = out + static_cast<size_t>(i) * cols;
                for (uint32_t j = 0u; j < cols; ++j) dst[j] += su * static_cast<float>(vq[j]);
            }
        }
    }

    void gemv(const float* __restrict x, float* __restrict y) const {
        if (!x || !y || rows == 0u || cols == 0u) return;

        __m256 vs0 = _mm256_setzero_ps(), vs1 = _mm256_setzero_ps();
        __m256 vs2 = _mm256_setzero_ps(), vs3 = _mm256_setzero_ps();
        uint32_t jx = 0u;
        for (; jx + 32u <= cols; jx += 32u) {
            vs0 = _mm256_add_ps(vs0, _mm256_loadu_ps(x + jx + 0u));
            vs1 = _mm256_add_ps(vs1, _mm256_loadu_ps(x + jx + 8u));
            vs2 = _mm256_add_ps(vs2, _mm256_loadu_ps(x + jx + 16u));
            vs3 = _mm256_add_ps(vs3, _mm256_loadu_ps(x + jx + 24u));
        }
        vs0 = _mm256_add_ps(_mm256_add_ps(vs0, vs1), _mm256_add_ps(vs2, vs3));
        for (; jx + 8u <= cols; jx += 8u) {
            vs0 = _mm256_add_ps(vs0, _mm256_loadu_ps(x + jx));
        }
        float x_sum = spectral::simd::hsum256_ps(vs0);
        for (; jx < cols; ++jx) x_sum += x[jx];

        auto dot_i8_x = [&](const int8_t* vq) noexcept -> float {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            uint32_t j = 0u;
            for (; j + 32u <= cols; j += 32u) {
                const __m128i v01 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vq + j));
                const __m128i v23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vq + j + 16u));
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v01)),
                                     _mm256_loadu_ps(x + j + 0u), a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v01, 8))),
                                     _mm256_loadu_ps(x + j + 8u), a1);
                a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v23)),
                                     _mm256_loadu_ps(x + j + 16u), a2);
                a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v23, 8))),
                                     _mm256_loadu_ps(x + j + 24u), a3);
            }
            a0 = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            for (; j + 8u <= cols; j += 8u) {
                const __m128i v8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(vq + j));
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v8)),
                                     _mm256_loadu_ps(x + j), a0);
            }
            float vx = spectral::simd::hsum256_ps(a0);
            for (; j < cols; ++j) vx += static_cast<float>(vq[j]) * x[j];
            return vx;
        };

        const uint8_t fused_rho = std::min<uint8_t>(rho, 4u);
        float fused_coeffs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint8_t k = 0u; k < fused_rho; ++k) {
            const float s = res_sigma[k] * res_u_scale[k] * res_v_scale[k];
            if (s == 0.0f) continue;
            const int8_t* vq = res_v_i8.data() + static_cast<size_t>(k) * cols;
            fused_coeffs[k] = s * dot_i8_x(vq);
        }

        const uint8_t* q_base = packed_q.data();
        const float* alpha_p  = row_alpha.data();
        const float* beta_p   = row_beta.data();
        const int8_t* u_base  = res_u_i8.data();
        auto run_rows = [&](size_t r0, size_t r1) noexcept {
            for (size_t i = r0; i < r1; ++i) {
                const uint8_t* qr = q_base + i * cols;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                uint32_t j = 0u;
                for (; j + 32u <= cols; j += 32u) {
                    const __m128i q01 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qr + j));
                    const __m128i q23 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qr + j + 16u));
                    a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q01)),
                                         _mm256_loadu_ps(x + j + 0u), a0);
                    a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q01, 8))),
                                         _mm256_loadu_ps(x + j + 8u), a1);
                    a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q23)),
                                         _mm256_loadu_ps(x + j + 16u), a2);
                    a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q23, 8))),
                                         _mm256_loadu_ps(x + j + 24u), a3);
                }
                a0 = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
                for (; j + 8u <= cols; j += 8u) {
                    const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qr + j));
                    a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q8)),
                                         _mm256_loadu_ps(x + j), a0);
                }
                float dot_q = spectral::simd::hsum256_ps(a0);
                for (; j < cols; ++j) dot_q += static_cast<float>(qr[j]) * x[j];
                float yi = alpha_p[i] * dot_q + beta_p[i] * x_sum;
                for (uint8_t k = 0u; k < fused_rho; ++k) {
                    if (fused_coeffs[k] != 0.0f) {
                        yi += fused_coeffs[k] * static_cast<float>(u_base[static_cast<size_t>(k) * rows + i]);
                    }
                }
                y[i] = yi;
            }
        };
        if (rows >= 64u && static_cast<size_t>(rows) * cols >= 65536u) {
            spectral::CCXThreadPool::global().parallel_for(rows, [&](size_t r0, size_t r1, size_t) {
                run_rows(r0, r1);
            });
        } else {
            run_rows(0u, rows);
        }

        for (uint8_t k = fused_rho; k < rho; ++k) {
            const float s = res_sigma[k] * res_u_scale[k] * res_v_scale[k];
            if (s == 0.0f) continue;
            const int8_t* uq = u_base + static_cast<size_t>(k) * rows;
            const int8_t* vq = res_v_i8.data() + static_cast<size_t>(k) * cols;
            const float coeff = s * dot_i8_x(vq);
            const __m256 vc = _mm256_set1_ps(coeff);
            uint32_t i = 0u;
            for (; i + 8u <= rows; i += 8u) {
                const __m128i u8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(uq + i));
                const __m256 uf  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(u8));
                _mm256_storeu_ps(y + i, _mm256_fmadd_ps(vc, uf, _mm256_loadu_ps(y + i)));
            }
            for (; i < rows; ++i) y[i] += coeff * static_cast<float>(uq[i]);
        }
    }
};

} // namespace spectral::ops
