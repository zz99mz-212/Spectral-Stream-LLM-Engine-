#pragma once
// Spectral-Stream-CPP v18.0 HPC (Upgrades 21, 22, 26 + Phase 3 Harvested AVX2 Microkernels):
//   - Upgrade 26: Branchless 8-wide F16C/AVX2 `unpack_f16x8_avx2`
//   - Upgrade 22: Full 4-cache-line Zen+ L1/L2 software prefetching 2 groups ahead
//   - Upgrade 21: Zero-spill M=4 DSpark Speculative Batched `TiledSherry` GEMM
//   - Phase 3 Harvested Zen+ Non-VNNI AVX2 Microkernels:
//       * Non-VNNI Zen+ 32 MACs/cycle Prefill GEMM (`tile_i8_6x16`, `gemm_i8_bpack`, `gemm_i8_prefill_avx2`, `gemm_i8_parity_selfcheck`)
//       * Zero-Horizontal-Reduce 8-YMM ILP GEMV (`q8_gemv_ilp8` + balanced binary-tree reduction)
//       * L2-tiled 256-row ternary GEMV (`ternary_gemv_l2` with int64_t widen-dot & 64B output sharding)
//       * 32B->64-nibble single-pass AVX2 unpack (`nibble_soa_unpack`)
//       * 24-instruction in-register 8x8 AVX2 transpose (`transpose8x8_avx2`)
//       * Exp-free exact-integer softmax (`kSqrtLadder` 256-entry Q24 radix-2 roots)
//       * 4 KiB L1-resident `SigmoidLut2048` (< 1 LSB tanh accuracy)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

#include "../aligned_arena.hpp"
#include "canonical_ops.hpp"
#include "canonical_tables.hpp"
#include "avx2_primitives.hpp"
#include "avx2_lut_gemm.hpp"
#include "avx2_sherry.hpp"

namespace spectral::kernels {

namespace detail {

alignas(32) inline constexpr int8_t kSherryMask0F[32] = {
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15
};
alignas(32) inline constexpr int8_t kSherryOne[32] = {
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
};
alignas(32) inline constexpr int8_t kSherryTwo[32] = {
    2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
    2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2
};

static inline __m256i sherry_load_const_nohoist(const int8_t* p) noexcept {
    __asm__ __volatile__("" : "+r"(p));
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(p));
}

inline constexpr double constexpr_sqrt(double x) noexcept {
    if (x <= 0.0) return 0.0;
    double g = x;
    for (int i = 0; i < 64; ++i) {
        g = 0.5 * (g + x / g);
    }
    return g;
}

inline constexpr std::array<uint32_t, 256> make_sqrt_ladder_q24() noexcept {
    double roots[8] = {};
    roots[0] = constexpr_sqrt(0.5);
    for (int b = 1; b < 8; ++b) {
        roots[b] = constexpr_sqrt(roots[b - 1]);
    }
    std::array<uint32_t, 256> lut{};
    for (uint32_t i = 0; i < 256u; ++i) {
        double v = 1.0;
        for (int b = 0; b < 8; ++b) {
            if ((i >> (7 - b)) & 1u) v *= roots[b];
        }
        lut[i] = static_cast<uint32_t>(v * 16777216.0 + 0.5);
    }
    return lut;
}

} // namespace detail

// Zen+ Register-Pinned Unrolled M=4 DSpark Speculative Batched TiledSherry AVX2 GEMM
inline void gemm_sherry_tiled_m4_avx2(
    const TiledSherryMatrix& mat,
    const SherryActivationLut luts[4],
    float* __restrict__ Y_out, // [4 * mat.rows]
    size_t tile_start = 0,
    size_t tile_end = 0
) noexcept {
    if (tile_end == 0) tile_end = mat.row_tiles;
    const size_t n_groups = mat.groups_per_row;
    if (tile_start >= tile_end || n_groups == 0) return;

    const size_t lut_need = n_groups * 256;
    const bool use_u8 = (luts[0].lut_u8.size() >= lut_need &&
                         luts[1].lut_u8.size() >= lut_need &&
                         luts[2].lut_u8.size() >= lut_need &&
                         luts[3].lut_u8.size() >= lut_need);

    const uint8_t* __restrict u0 = use_u8 ? luts[0].lut_u8.data() : nullptr;
    const uint8_t* __restrict u1 = use_u8 ? luts[1].lut_u8.data() : nullptr;
    const uint8_t* __restrict u2 = use_u8 ? luts[2].lut_u8.data() : nullptr;
    const uint8_t* __restrict u3 = use_u8 ? luts[3].lut_u8.data() : nullptr;

    const int8_t* __restrict i0 = luts[0].lut_i8.data();
    const int8_t* __restrict i1 = luts[1].lut_i8.data();
    const int8_t* __restrict i2 = luts[2].lut_i8.data();
    const int8_t* __restrict i3 = luts[3].lut_i8.data();

    const size_t nib_tile_stride = n_groups * 256;
    const size_t sgn_tile_stride = n_groups * 64;
    const size_t scl_tile_stride = n_groups * 32;

    const size_t g_step = (n_groups <= 128u) ? n_groups : 64u;

    for (size_t g_blk = 0; g_blk < n_groups; g_blk += g_step) {
        const size_t g_end    = std::min(g_blk + g_step, n_groups);
        const bool   is_first = (g_blk == 0);
        const bool   is_last  = (g_end == n_groups);

        for (size_t rt = tile_start; rt < tile_end; ++rt) {
            const size_t r0    = rt * TiledSherryMatrix::kRowTile;
            const size_t r_cnt = std::min<size_t>(TiledSherryMatrix::kRowTile, mat.rows - r0);

            alignas(32) float acc_buf[4][32];
            if (!is_first) {
                for (int m = 0; m < 4; ++m) {
                    const float* ym = Y_out + m * mat.rows + r0;
                    if (r_cnt == 32) {
                        _mm256_store_ps(acc_buf[m] +  0, _mm256_loadu_ps(ym +  0));
                        _mm256_store_ps(acc_buf[m] +  8, _mm256_loadu_ps(ym +  8));
                        _mm256_store_ps(acc_buf[m] + 16, _mm256_loadu_ps(ym + 16));
                        _mm256_store_ps(acc_buf[m] + 24, _mm256_loadu_ps(ym + 24));
                    } else {
                        std::memset(acc_buf[m], 0, 32 * sizeof(float));
                        std::memcpy(acc_buf[m], ym, r_cnt * sizeof(float));
                    }
                }
            }

            const uint8_t*  nib_base = mat.tiled_nibbles.data()    + rt * nib_tile_stride;
            const uint8_t*  sgn_base = mat.tiled_signs.data()      + rt * sgn_tile_stride;
            const uint16_t* scl_base = mat.tiled_scales_f16.data() + rt * scl_tile_stride;

            for (size_t g = g_blk; g < g_end; ++g) {
                if (g + 2 < g_end) {
                    const char* np = reinterpret_cast<const char*>(nib_base + (g + 2) * 256);
                    _mm_prefetch(np +   0, _MM_HINT_T0);
                    _mm_prefetch(np +  64, _MM_HINT_T0);
                    _mm_prefetch(np + 128, _MM_HINT_T0);
                    _mm_prefetch(np + 192, _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(sgn_base + (g + 2) * 64), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(scl_base + (g + 2) * 32), _MM_HINT_T0);
                }

                const uint8_t*  nib_g = nib_base + g * 256;
                const uint8_t*  sgn_g = sgn_base + g * 64;
                const uint16_t* scl_g = scl_base + g * 32;
                const size_t lgo = g * 256;

                __m256i slo0{}, shi0{}, slo1{}, shi1{}, slo2{}, shi2{}, slo3{}, shi3{};

                if (use_u8) {
                    auto step_u8 = [&]<int B>() __attribute__((always_inline)) {
                        const __m256i pk   = _mm256_load_si256(reinterpret_cast<const __m256i*>(nib_g + B * 32));
                        const __m256i m0f  = detail::sherry_load_const_nohoist(detail::kSherryMask0F);
                        const __m256i ia   = _mm256_and_si256(pk, m0f);
                        const __m256i ib   = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m0f);
                        const __m256i ssrc = _mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_g + (B < 4 ? 0 : 32)));
                        const __m256i v1   = detail::sherry_load_const_nohoist(detail::kSherryOne);
                        const __m256i v2   = detail::sherry_load_const_nohoist(detail::kSherryTwo);
                        const __m256i sa   = sherry_extract_sgn_pm1<(2 * B) & 7>(ssrc, v1, v2);
                        const __m256i sb   = sherry_extract_sgn_pm1<(2 * B + 1) & 7>(ssrc, v1, v2);
                        const __m256i flo  = _mm256_unpacklo_epi8(sa, sb);
                        const __m256i fhi  = _mm256_unpackhi_epi8(sa, sb);
                        const size_t qo    = lgo + B * 32;

                        auto tk = [&](const uint8_t* lp, __m256i& sl, __m256i& sh) __attribute__((always_inline)) {
                            const __m256i pa = _mm256_shuffle_epi8(
                                _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lp + qo))), ia);
                            const __m256i pb = _mm256_shuffle_epi8(
                                _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lp + qo + 16))), ib);
                            if constexpr (B == 0) {
                                sl = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(pa, pb), flo);
                                sh = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(pa, pb), fhi);
                            } else {
                                sl = _mm256_add_epi16(sl, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(pa, pb), flo));
                                sh = _mm256_add_epi16(sh, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(pa, pb), fhi));
                            }
                        };
                        tk(u0, slo0, shi0);
                        tk(u1, slo1, shi1);
                        tk(u2, slo2, shi2);
                        tk(u3, slo3, shi3);
                        __asm__ __volatile__("" : "+x"(slo0), "+x"(shi0), "+x"(slo1), "+x"(shi1),
                                                  "+x"(slo2), "+x"(shi2), "+x"(slo3), "+x"(shi3));
                    };
                    step_u8.template operator()<0>(); step_u8.template operator()<1>();
                    step_u8.template operator()<2>(); step_u8.template operator()<3>();
                    step_u8.template operator()<4>(); step_u8.template operator()<5>();
                    step_u8.template operator()<6>(); step_u8.template operator()<7>();

                    __m256i bias_lo, bias_hi;
                    sherry_compute_sign_bias128(sgn_g, bias_lo, bias_hi);
                    slo0 = _mm256_sub_epi16(slo0, bias_lo); shi0 = _mm256_sub_epi16(shi0, bias_hi);
                    slo1 = _mm256_sub_epi16(slo1, bias_lo); shi1 = _mm256_sub_epi16(shi1, bias_hi);
                    slo2 = _mm256_sub_epi16(slo2, bias_lo); shi2 = _mm256_sub_epi16(shi2, bias_hi);
                    slo3 = _mm256_sub_epi16(slo3, bias_lo); shi3 = _mm256_sub_epi16(shi3, bias_hi);
                } else {
                    auto step_i8 = [&]<int B>() __attribute__((always_inline)) {
                        const __m256i pk   = _mm256_load_si256(reinterpret_cast<const __m256i*>(nib_g + B * 32));
                        const __m256i m0f  = detail::sherry_load_const_nohoist(detail::kSherryMask0F);
                        const __m256i v1   = detail::sherry_load_const_nohoist(detail::kSherryOne);
                        const __m256i ia   = _mm256_and_si256(pk, m0f);
                        const __m256i ib   = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m0f);
                        const __m256i ssrc = _mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_g + (B < 4 ? 0 : 32)));
                        constexpr int SHA  = 7 - ((2 * B) & 7);
                        constexpr int SHB  = 7 - ((2 * B + 1) & 7);
                        const __m256i fa   = (SHA == 0) ? _mm256_or_si256(ssrc, v1) : _mm256_or_si256(_mm256_slli_epi16(ssrc, SHA), v1);
                        const __m256i fb   = (SHB == 0) ? _mm256_or_si256(ssrc, v1) : _mm256_or_si256(_mm256_slli_epi16(ssrc, SHB), v1);
                        const size_t qo    = lgo + B * 32;

                        auto tk = [&](const int8_t* lp, __m256i& sl, __m256i& sh) __attribute__((always_inline)) {
                            const __m256i pa = _mm256_sign_epi8(_mm256_shuffle_epi8(
                                _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lp + qo))), ia), fa);
                            const __m256i pb = _mm256_sign_epi8(_mm256_shuffle_epi8(
                                _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lp + qo + 16))), ib), fb);
                            if constexpr (B == 0) {
                                sl = _mm256_maddubs_epi16(v1, _mm256_unpacklo_epi8(pa, pb));
                                sh = _mm256_maddubs_epi16(v1, _mm256_unpackhi_epi8(pa, pb));
                            } else {
                                sl = _mm256_add_epi16(sl, _mm256_maddubs_epi16(v1, _mm256_unpacklo_epi8(pa, pb)));
                                sh = _mm256_add_epi16(sh, _mm256_maddubs_epi16(v1, _mm256_unpackhi_epi8(pa, pb)));
                            }
                        };
                        tk(i0, slo0, shi0);
                        tk(i1, slo1, shi1);
                        tk(i2, slo2, shi2);
                        tk(i3, slo3, shi3);
                        __asm__ __volatile__("" : "+x"(slo0), "+x"(shi0), "+x"(slo1), "+x"(shi1),
                                                  "+x"(slo2), "+x"(shi2), "+x"(slo3), "+x"(shi3));
                    };
                    step_i8.template operator()<0>(); step_i8.template operator()<1>();
                    step_i8.template operator()<2>(); step_i8.template operator()<3>();
                    step_i8.template operator()<4>(); step_i8.template operator()<5>();
                    step_i8.template operator()<6>(); step_i8.template operator()<7>();
                }

                const __m256 wsc0 = unpack_f16x8_avx2(scl_g +  0);
                const __m256 wsc1 = unpack_f16x8_avx2(scl_g +  8);
                const __m256 wsc2 = unpack_f16x8_avx2(scl_g + 16);
                const __m256 wsc3 = unpack_f16x8_avx2(scl_g + 24);
                const bool init_acc = (is_first && g == g_blk);

                auto flush_tok = [&](int m, __m256i slo, __m256i shi) __attribute__((always_inline)) {
                    const __m256 asc = _mm256_set1_ps(luts[m].group_act_scales[g]);
                    const __m256 f0  = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(slo)));
                    const __m256 f1  = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(shi)));
                    const __m256 f2  = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(slo, 1)));
                    const __m256 f3  = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(shi, 1)));
                    if (init_acc) {
                        _mm256_store_ps(acc_buf[m] +  0, _mm256_mul_ps(f0, _mm256_mul_ps(wsc0, asc)));
                        _mm256_store_ps(acc_buf[m] +  8, _mm256_mul_ps(f1, _mm256_mul_ps(wsc1, asc)));
                        _mm256_store_ps(acc_buf[m] + 16, _mm256_mul_ps(f2, _mm256_mul_ps(wsc2, asc)));
                        _mm256_store_ps(acc_buf[m] + 24, _mm256_mul_ps(f3, _mm256_mul_ps(wsc3, asc)));
                    } else {
                        _mm256_store_ps(acc_buf[m] +  0, _mm256_fmadd_ps(f0, _mm256_mul_ps(wsc0, asc), _mm256_load_ps(acc_buf[m] +  0)));
                        _mm256_store_ps(acc_buf[m] +  8, _mm256_fmadd_ps(f1, _mm256_mul_ps(wsc1, asc), _mm256_load_ps(acc_buf[m] +  8)));
                        _mm256_store_ps(acc_buf[m] + 16, _mm256_fmadd_ps(f2, _mm256_mul_ps(wsc2, asc), _mm256_load_ps(acc_buf[m] + 16)));
                        _mm256_store_ps(acc_buf[m] + 24, _mm256_fmadd_ps(f3, _mm256_mul_ps(wsc3, asc), _mm256_load_ps(acc_buf[m] + 24)));
                    }
                };
                flush_tok(0, slo0, shi0);
                flush_tok(1, slo1, shi1);
                flush_tok(2, slo2, shi2);
                flush_tok(3, slo3, shi3);
            }

            for (int m = 0; m < 4; ++m) {
                float* ym = Y_out + m * mat.rows + r0;
                if (is_last && mat.use_bcos) {
                    if (r_cnt == 32) {
                        const __m256 vsx = _mm256_set1_ps(luts[m].sum_x);
                        for (size_t off = 0; off < 32; off += 8) {
                            __m256 va = _mm256_loadu_ps(mat.bcos_alpha.data() + r0 + off);
                            __m256 vb = _mm256_loadu_ps(mat.bcos_beta.data() + r0 + off);
                            __m256 vy = _mm256_load_ps(acc_buf[m] + off);
                            _mm256_storeu_ps(ym + off, _mm256_fmadd_ps(va, vy, _mm256_mul_ps(vb, vsx)));
                        }
                    } else {
                        const float sx = luts[m].sum_x;
                        for (size_t r = 0; r < r_cnt; ++r) {
                            ym[r] = mat.bcos_alpha[r0 + r] * acc_buf[m][r] + mat.bcos_beta[r0 + r] * sx;
                        }
                    }
                } else {
                    if (r_cnt == 32) {
                        _mm256_storeu_ps(ym +  0, _mm256_load_ps(acc_buf[m] +  0));
                        _mm256_storeu_ps(ym +  8, _mm256_load_ps(acc_buf[m] +  8));
                        _mm256_storeu_ps(ym + 16, _mm256_load_ps(acc_buf[m] + 16));
                        _mm256_storeu_ps(ym + 24, _mm256_load_ps(acc_buf[m] + 24));
                    } else {
                        std::memcpy(ym, acc_buf[m], r_cnt * sizeof(float));
                    }
                }
            }
        }
    }
}

// General M-batch TiledSherry AVX2 GEMM dispatcher (M = 4k + 2j + r)
inline void gemm_sherry_tiled_batch_avx2(
    const TiledSherryMatrix& mat,
    const SherryActivationLut* luts,
    size_t M,
    float* __restrict__ Y_out,
    size_t tile_start = 0,
    size_t tile_end = 0
) noexcept {
    size_t m = 0;
    for (; m + 4 <= M; m += 4) {
        gemm_sherry_tiled_m4_avx2(mat, luts + m, Y_out + m * mat.rows, tile_start, tile_end);
    }
    if (m + 2 <= M) {
        gemm_sherry_tiled_m2_avx2(mat, luts + m, Y_out + m * mat.rows, tile_start, tile_end);
        m += 2;
    }
    if (m < M) {
        gemv_sherry_tiled_avx2(mat, luts[m], Y_out + m * mat.rows, tile_start, tile_end);
    }
}

// ============================================================================
// Phase 3.1: Non-VNNI Zen+ 32 MACs/cycle Prefill GEMM (`tile_i8_6x16` + `gemm_i8_bpack`)
//   - Asymmetric `u7` activations in [0, 127] x symmetric `s8` weights in [-128, 127]:
//       2 * 127 * (-128) = -32512 >= -32768 and 2 * 127 * 127 = 32258 <= 32767
//     -> GUARANTEES zero signed-16 saturation in `_mm256_maddubs_epi16` (vpmaddubsw)!
//   - Precomputes `wsum[c] = sum_k B[k, c]` for O(1) zero-point correction:
//       sum_k (a_u7[r, k] - a_zp[r]) * B[k, c] = dot(a_u7[r], B[:, c]) - a_zp[r] * wsum[c]
// ============================================================================
struct PackedI8BMatrix {
    static constexpr size_t kNr = 16;
    static constexpr size_t kKr = 4;

    size_t K = 0;
    size_t N = 0;
    size_t K_pad = 0;
    size_t N_pad = 0;
    // Packed layout: [n_panel = N_pad/16][k_blk = K_pad/4][2 halves (cols 0..7, 8..15)][8 cols x 4 k]
    AlignedVec<int8_t> b_packed;
    // Precomputed column sums for asymmetric u7 zero-point correction: wsum[c] = sum_k B[k, c]
    AlignedVec<int32_t> wsum;
};

// Pack row-major B[K x N] (int8_t) into 16-col x 4-k Zen+ microkernel panels + precomputed wsum[N]
inline PackedI8BMatrix gemm_i8_bpack(const int8_t* B_kn, size_t K, size_t N) {
    PackedI8BMatrix out;
    out.K = K;
    out.N = N;
    out.K_pad = (K + 3u) & ~size_t(3u);
    out.N_pad = (N + 15u) & ~size_t(15u);
    out.b_packed.assign(out.K_pad * out.N_pad, int8_t(0));
    out.wsum.assign(out.N_pad, int32_t(0));

    for (size_t k = 0; k < K; ++k) {
        const int8_t* row = B_kn + k * N;
        for (size_t c = 0; c < N; ++c) {
            out.wsum[c] += static_cast<int32_t>(row[c]);
        }
    }

    const size_t n_panels = out.N_pad / 16u;
    const size_t k_blocks = out.K_pad / 4u;
    for (size_t np = 0; np < n_panels; ++np) {
        const size_t c_base = np * 16u;
        int8_t* panel_dst = out.b_packed.data() + np * (k_blocks * 64u);
        for (size_t kb = 0; kb < k_blocks; ++kb) {
            const size_t k_base = kb * 4u;
            int8_t* dst = panel_dst + kb * 64u;
            // First 32B: cols c_base + 0..7 (each 4 consecutive K bytes)
            for (size_t c = 0; c < 8u; ++c) {
                const size_t gc = c_base + c;
                for (size_t kk = 0; kk < 4u; ++kk) {
                    const size_t gk = k_base + kk;
                    dst[c * 4u + kk] = (gk < K && gc < N) ? B_kn[gk * N + gc] : int8_t(0);
                }
            }
            // Second 32B: cols c_base + 8..15
            for (size_t c = 0; c < 8u; ++c) {
                const size_t gc = c_base + 8u + c;
                for (size_t kk = 0; kk < 4u; ++kk) {
                    const size_t gk = k_base + kk;
                    dst[32u + c * 4u + kk] = (gk < K && gc < N) ? B_kn[gk * N + gc] : int8_t(0);
                }
            }
        }
    }
    return out;
}

// 6x16 Non-VNNI Zen+ Register-Pinned Microkernel (12 YMM accumulators + 4 scratch = 16 YMM, 0 spills!)
// A_u7: 6 rows of packed u7 activations [0..127] with stride lda (K_pad bytes, multiple of 4).
// B_panel: packed 16-col panel of s8 weights (K_pad / 4 blocks of 64 bytes).
// C_out: 6x16 int32_t output tile with stride ldc.
inline void tile_i8_6x16(
    const uint8_t* __restrict A_u7,
    size_t lda,
    const int8_t* __restrict B_panel,
    size_t K_pad,
    int32_t* __restrict C_out,
    size_t ldc,
    const int32_t* a_zp = nullptr,
    const int32_t* wsum16 = nullptr
) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
    __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
    __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
    __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();
    __m256i c40 = _mm256_setzero_si256(), c41 = _mm256_setzero_si256();
    __m256i c50 = _mm256_setzero_si256(), c51 = _mm256_setzero_si256();

    const uint8_t* a0 = A_u7 + 0 * lda;
    const uint8_t* a1 = A_u7 + 1 * lda;
    const uint8_t* a2 = A_u7 + 2 * lda;
    const uint8_t* a3 = A_u7 + 3 * lda;
    const uint8_t* a4 = A_u7 + 4 * lda;
    const uint8_t* a5 = A_u7 + 5 * lda;

    const size_t k_blocks = K_pad / 4u;
    for (size_t kb = 0; kb < k_blocks; ++kb) {
        const int8_t* bp = B_panel + kb * 64u;
        _mm_prefetch(reinterpret_cast<const char*>(bp) + 256, _MM_HINT_T0);
        const __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bp +  0));
        const __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bp + 32));
        const size_t ko = kb * 4u;

        auto mac_row = [&](const uint8_t* ap, __m256i& acc_lo, __m256i& acc_hi) __attribute__((always_inline)) {
            int32_t a4_val = 0;
            std::memcpy(&a4_val, ap + ko, 4);
            const __m256i va = _mm256_set1_epi32(a4_val);
            acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(va, b0), ones16));
            acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_maddubs_epi16(va, b1), ones16));
        };

        mac_row(a0, c00, c01);
        mac_row(a1, c10, c11);
        mac_row(a2, c20, c21);
        mac_row(a3, c30, c31);
        mac_row(a4, c40, c41);
        mac_row(a5, c50, c51);
    }

    if (a_zp && wsum16) {
        const __m256i ws0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wsum16 + 0));
        const __m256i ws1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wsum16 + 8));
        auto sub_zp = [&](int r, __m256i& lo, __m256i& hi) __attribute__((always_inline)) {
            const __m256i vz = _mm256_set1_epi32(a_zp[r]);
            lo = _mm256_sub_epi32(lo, _mm256_mullo_epi32(vz, ws0));
            hi = _mm256_sub_epi32(hi, _mm256_mullo_epi32(vz, ws1));
        };
        sub_zp(0, c00, c01); sub_zp(1, c10, c11); sub_zp(2, c20, c21);
        sub_zp(3, c30, c31); sub_zp(4, c40, c41); sub_zp(5, c50, c51);
    }

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(C_out + 0 * ldc + 0), c00);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(C_out + 0 * ldc + 8), c01);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(C_out + 1 * ldc + 0), c10);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(C_out + 1 * ldc + 8), c11);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(C_out + 2 * ldc + 0), c20);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(C_out + 2 * ldc + 8), c21);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(C_out + 3 * ldc + 0), c30);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(C_out + 3 * ldc + 8), c31);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(C_out + 4 * ldc + 0), c40);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(C_out + 4 * ldc + 8), c41);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(C_out + 5 * ldc + 0), c50);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(C_out + 5 * ldc + 8), c51);
}

// Full Prefill GEMM dispatcher using `tile_i8_6x16` (handles arbitrary M, N, K with zero-padded K_pad)
inline void gemm_i8_prefill_avx2(
    const uint8_t* A_u7, // [M x K], values in [0, 127]
    size_t M,
    size_t K,
    const PackedI8BMatrix& B,
    int32_t* C_out,      // [M x B.N]
    const int32_t* a_zp = nullptr // optional [M] zero points
) {
    if (M == 0 || K == 0 || B.N == 0) return;
    const size_t K_pad = B.K_pad;
    const size_t N = B.N;
    const size_t n_panels = B.N_pad / 16u;
    const size_t panel_bytes = (K_pad / 4u) * 64u;

    // Pad A to [M_pad x K_pad] where M_pad is multiple of 6
    const size_t M_pad = ((M + 5u) / 6u) * 6u;
    std::vector<uint8_t> A_pad(M_pad * K_pad, 0u);
    for (size_t r = 0; r < M; ++r) {
        std::memcpy(A_pad.data() + r * K_pad, A_u7 + r * K, K);
    }
    std::vector<int32_t> zp_pad;
    const int32_t* zp_ptr = nullptr;
    if (a_zp) {
        zp_pad.assign(M_pad, 0);
        std::memcpy(zp_pad.data(), a_zp, M * sizeof(int32_t));
        zp_ptr = zp_pad.data();
    }

    alignas(32) int32_t tile_c[6 * 16];
    for (size_t r0 = 0; r0 < M; r0 += 6u) {
        const size_t r_cnt = std::min<size_t>(6u, M - r0);
        for (size_t np = 0; np < n_panels; ++np) {
            const size_t c0 = np * 16u;
            const size_t c_cnt = std::min<size_t>(16u, N - c0);
            const int8_t* bp = B.b_packed.data() + np * panel_bytes;
            const int32_t* ws = B.wsum.data() + c0;
            const int32_t* rzp = zp_ptr ? (zp_ptr + r0) : nullptr;
            if (r_cnt == 6u && c_cnt == 16u) {
                tile_i8_6x16(A_pad.data() + r0 * K_pad, K_pad, bp, K_pad,
                             C_out + r0 * N + c0, N, rzp, ws);
            } else {
                tile_i8_6x16(A_pad.data() + r0 * K_pad, K_pad, bp, K_pad,
                             tile_c, 16u, rzp, ws);
                for (size_t rr = 0; rr < r_cnt; ++rr) {
                    std::memcpy(C_out + (r0 + rr) * N + c0, tile_c + rr * 16u, c_cnt * sizeof(int32_t));
                }
            }
        }
    }
}

// Built-in bit-exact parity self-check for Non-VNNI Zen+ Prefill GEMM (including worst-case u7=127 x s8=-128!)
inline bool gemm_i8_parity_selfcheck() noexcept {
    constexpr size_t M = 13, K = 71, N = 37;
    std::vector<uint8_t> A(M * K);
    std::vector<int8_t>  B(K * N);
    std::vector<int32_t> zp(M);

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u32 = [&]() noexcept -> uint32_t {
        rng = splitmix64_next(rng);
        return static_cast<uint32_t>(rng);
    };
    for (size_t i = 0; i < M * K; ++i) {
        A[i] = (i % 19u == 0u) ? uint8_t(127) : static_cast<uint8_t>(next_u32() & 127u);
    }
    for (size_t i = 0; i < K * N; ++i) {
        if (i % 17u == 0u)      B[i] = int8_t(-128);
        else if (i % 23u == 0u) B[i] = int8_t(127);
        else                    B[i] = static_cast<int8_t>(static_cast<int>(next_u32() & 255u) - 128);
    }
    for (size_t r = 0; r < M; ++r) {
        zp[r] = static_cast<int32_t>(next_u32() & 127u);
    }

    const PackedI8BMatrix Bp = gemm_i8_bpack(B.data(), K, N);
    std::vector<int32_t> C_avx2(M * N, 0);
    gemm_i8_prefill_avx2(A.data(), M, K, Bp, C_avx2.data(), zp.data());

    for (size_t r = 0; r < M; ++r) {
        for (size_t c = 0; c < N; ++c) {
            int32_t ref = 0;
            for (size_t k = 0; k < K; ++k) {
                ref += (static_cast<int32_t>(A[r * K + k]) - zp[r]) * static_cast<int32_t>(B[k * N + c]);
            }
            if (C_avx2[r * N + c] != ref) return false;
        }
    }
    return true;
}

// ============================================================================
// Phase 3.2: Zero-Horizontal-Reduce 8-YMM ILP GEMV (`q8_gemv_ilp8`)
//   - 8 independent YMM int32 accumulators (128 MACs per K-iteration, zero hsum in inner loop)
//   - Balanced binary-tree reduction -> 100% BIT-EXACT AVX2 / scalar parity!
// ============================================================================
inline void q8_gemv_scalar(
    const int8_t* __restrict W_q8,
    const float* __restrict row_scales,
    const int8_t* __restrict x_q8,
    float x_scale,
    float* __restrict y_out,
    size_t rows,
    size_t cols,
    size_t row_start = 0,
    size_t row_end = 0
) noexcept {
    if (row_end == 0 || row_end > rows) row_end = rows;
    for (size_t r = row_start; r < row_end; ++r) {
        const int8_t* wr = W_q8 + r * cols;
        int32_t acc = 0;
        for (size_t c = 0; c < cols; ++c) {
            acc += static_cast<int32_t>(wr[c]) * static_cast<int32_t>(x_q8[c]);
        }
        const float sc = (row_scales ? row_scales[r] : 1.0f) * x_scale;
        y_out[r] = static_cast<float>(acc) * sc;
    }
}

inline void q8_gemv_ilp8(
    const int8_t* __restrict W_q8,
    const float* __restrict row_scales,
    const int8_t* __restrict x_q8,
    float x_scale,
    float* __restrict y_out,
    size_t rows,
    size_t cols,
    size_t row_start = 0,
    size_t row_end = 0
) noexcept {
    if (row_end == 0 || row_end > rows) row_end = rows;
    for (size_t r = row_start; r < row_end; ++r) {
        const int8_t* wr = W_q8 + r * cols;
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256();
        __m256i a5 = _mm256_setzero_si256();
        __m256i a6 = _mm256_setzero_si256();
        __m256i a7 = _mm256_setzero_si256();

        size_t c = 0;
        for (; c + 128u <= cols; c += 128u) {
            _mm_prefetch(reinterpret_cast<const char*>(wr + c) + 256, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(x_q8 + c) + 256, _MM_HINT_T0);

            auto mac16 = [&](size_t off, __m256i& acc) __attribute__((always_inline)) {
                const __m256i vw = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c + off)));
                const __m256i vx = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x_q8 + c + off)));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(vw, vx));
            };
            mac16(  0, a0); mac16( 16, a1); mac16( 32, a2); mac16( 48, a3);
            mac16( 64, a4); mac16( 80, a5); mac16( 96, a6); mac16(112, a7);
        }
        for (; c + 16u <= cols; c += 16u) {
            const __m256i vw = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c)));
            const __m256i vx = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x_q8 + c)));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vw, vx));
        }

        // Balanced binary-tree reduction across the 8 independent YMM accumulators
        const __m256i s01 = _mm256_add_epi32(a0, a1);
        const __m256i s23 = _mm256_add_epi32(a2, a3);
        const __m256i s45 = _mm256_add_epi32(a4, a5);
        const __m256i s67 = _mm256_add_epi32(a6, a7);
        const __m256i s03 = _mm256_add_epi32(s01, s23);
        const __m256i s47 = _mm256_add_epi32(s45, s67);
        int32_t dot = hsum_epi32(_mm256_add_epi32(s03, s47));

        for (; c < cols; ++c) {
            dot += static_cast<int32_t>(wr[c]) * static_cast<int32_t>(x_q8[c]);
        }
        const float sc = (row_scales ? row_scales[r] : 1.0f) * x_scale;
        y_out[r] = static_cast<float>(dot) * sc;
    }
}

// ============================================================================
// Phase 3.3: L2-Tiled 256-Row Ternary GEMV (`ternary_gemv_l2`)
//   - 256-row x 512-col L2-resident tiling (128 KiB << Zen+ 512 KiB L2)
//   - `int64_t` widen-dot accumulation (zero overflow for any K and int16 activations)
//   - `alignas(64)` 64B output sharding eliminates cache-line false sharing
// ============================================================================
inline void ternary_gemv_scalar(
    const int8_t* __restrict W_ternary, // [rows x cols], values in {-1, 0, +1}
    const int16_t* __restrict x_q16,    // [cols]
    int64_t* __restrict y_out,          // [rows]
    size_t rows,
    size_t cols,
    size_t row_start = 0,
    size_t row_end = 0
) noexcept {
    if (row_end == 0 || row_end > rows) row_end = rows;
    for (size_t r = row_start; r < row_end; ++r) {
        const int8_t* wr = W_ternary + r * cols;
        int64_t acc = 0;
        for (size_t c = 0; c < cols; ++c) {
            acc += static_cast<int64_t>(wr[c]) * static_cast<int64_t>(x_q16[c]);
        }
        y_out[r] = acc;
    }
}

inline void ternary_gemv_l2(
    const int8_t* __restrict W_ternary, // [rows x cols], values in {-1, 0, +1}
    const int16_t* __restrict x_q16,    // [cols]
    int64_t* __restrict y_out,          // [rows]
    size_t rows,
    size_t cols,
    size_t row_start = 0,
    size_t row_end = 0
) noexcept {
    if (row_end == 0 || row_end > rows) row_end = rows;
    constexpr size_t kRowTile = 256u;
    constexpr size_t kColTile = 512u;

    for (size_t r0 = row_start; r0 < row_end; r0 += kRowTile) {
        const size_t r_cnt = std::min(kRowTile, row_end - r0);
        // 64B cache-line aligned sharded accumulator tile (32 cache lines = 2 KiB L1d)
        alignas(64) int64_t shard_acc[kRowTile];
        std::memset(shard_acc, 0, r_cnt * sizeof(int64_t));

        for (size_t c0 = 0; c0 < cols; c0 += kColTile) {
            const size_t c_end = std::min(cols, c0 + kColTile);
            for (size_t rr = 0; rr < r_cnt; ++rr) {
                const int8_t* wr = W_ternary + (r0 + rr) * cols;
                __m256i v0 = _mm256_setzero_si256();
                __m256i v1 = _mm256_setzero_si256();
                size_t c = c0;
                for (; c + 32u <= c_end; c += 32u) {
                    _mm_prefetch(reinterpret_cast<const char*>(wr + c) + 256, _MM_HINT_T0);
                    const __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c)));
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q16 + c));
                    const __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c + 16)));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q16 + c + 16));
                    v0 = _mm256_add_epi32(v0, _mm256_madd_epi16(w0, x0));
                    v1 = _mm256_add_epi32(v1, _mm256_madd_epi16(w1, x1));
                }
                int64_t partial = static_cast<int64_t>(hsum_epi32(_mm256_add_epi32(v0, v1)));
                for (; c < c_end; ++c) {
                    partial += static_cast<int64_t>(wr[c]) * static_cast<int64_t>(x_q16[c]);
                }
                shard_acc[rr] += partial;
            }
        }
        std::memcpy(y_out + r0, shard_acc, r_cnt * sizeof(int64_t));
    }
}

// ============================================================================
// Phase 3.4: 32B -> 64-Nibble Single-Pass AVX2 Unpack (`nibble_soa_unpack`)
// ============================================================================
inline void nibble_soa_unpack(
    const uint8_t* __restrict src32,
    uint8_t* __restrict lo_out32,
    uint8_t* __restrict hi_out32
) noexcept {
    const __m256i mask = _mm256_set1_epi8(0x0F);
    const __m256i v    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src32));
    const __m256i lo   = _mm256_and_si256(v, mask);
    const __m256i hi   = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo_out32), lo);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi_out32), hi);
}

inline void nibble_soa_unpack_n(
    const uint8_t* __restrict src,
    uint8_t* __restrict lo_out,
    uint8_t* __restrict hi_out,
    size_t n_bytes
) noexcept {
    size_t i = 0;
    for (; i + 32u <= n_bytes; i += 32u) {
        nibble_soa_unpack(src + i, lo_out + i, hi_out + i);
    }
    for (; i < n_bytes; ++i) {
        lo_out[i] = static_cast<uint8_t>(src[i] & 0x0Fu);
        hi_out[i] = static_cast<uint8_t>(src[i] >> 4u);
    }
}

// ============================================================================
// Phase 3.5: 24-Instruction In-Register 8x8 AVX2 Transpose (`transpose8x8_avx2`)
//   8x unpacklo/hi + 8x shuffle_ps + 8x permute2f128 = 24 instructions, 0 spills!
// ============================================================================
inline void transpose8x8_avx2(
    __m256& r0, __m256& r1, __m256& r2, __m256& r3,
    __m256& r4, __m256& r5, __m256& r6, __m256& r7
) noexcept {
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    const __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
    r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
    r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
    r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
    r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
    r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
    r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
    r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

inline void transpose8x8_avx2(
    const float* __restrict src, size_t src_stride,
    float* __restrict dst, size_t dst_stride
) noexcept {
    __m256 r0 = _mm256_loadu_ps(src + 0 * src_stride);
    __m256 r1 = _mm256_loadu_ps(src + 1 * src_stride);
    __m256 r2 = _mm256_loadu_ps(src + 2 * src_stride);
    __m256 r3 = _mm256_loadu_ps(src + 3 * src_stride);
    __m256 r4 = _mm256_loadu_ps(src + 4 * src_stride);
    __m256 r5 = _mm256_loadu_ps(src + 5 * src_stride);
    __m256 r6 = _mm256_loadu_ps(src + 6 * src_stride);
    __m256 r7 = _mm256_loadu_ps(src + 7 * src_stride);
    transpose8x8_avx2(r0, r1, r2, r3, r4, r5, r6, r7);
    _mm256_storeu_ps(dst + 0 * dst_stride, r0);
    _mm256_storeu_ps(dst + 1 * dst_stride, r1);
    _mm256_storeu_ps(dst + 2 * dst_stride, r2);
    _mm256_storeu_ps(dst + 3 * dst_stride, r3);
    _mm256_storeu_ps(dst + 4 * dst_stride, r4);
    _mm256_storeu_ps(dst + 5 * dst_stride, r5);
    _mm256_storeu_ps(dst + 6 * dst_stride, r6);
    _mm256_storeu_ps(dst + 7 * dst_stride, r7);
}

// ============================================================================
// Phase 3.6: Exp-Free Exact-Integer Softmax (`kSqrtLadder` 256-entry Q24 radix-2 roots)
// ============================================================================
alignas(64) inline constexpr std::array<uint32_t, 256> kSqrtLadder = detail::make_sqrt_ladder_q24();

// Computes exp-free Q24 unnormalized weights using `kSqrtLadder` and returns exact 64-bit sum
inline uint64_t softmax_expfree_q24_weights(
    const float* __restrict logits,
    uint32_t* __restrict weights_q24,
    size_t n
) noexcept {
    if (!logits || !weights_q24 || n == 0) return 0;
    float max_x = logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (logits[i] > max_x) max_x = logits[i];
    }
    constexpr float kLog2E = 1.4426950408889634074f;
    uint64_t total = 0;
    for (size_t i = 0; i < n; ++i) {
        const float neg_u = (max_x - logits[i]) * kLog2E;
        if (neg_u >= 24.0f) {
            weights_q24[i] = 0u;
            continue;
        }
        const float scaled = std::max(0.0f, neg_u) * 256.0f;
        const uint32_t scaled_i = static_cast<uint32_t>(scaled);
        const uint32_t frac_q8  = static_cast<uint32_t>((scaled - static_cast<float>(scaled_i)) * 256.0f + 0.5f);
        const uint32_t k_int    = scaled_i >> 8u;
        const uint32_t idx      = scaled_i & 255u;
        const uint32_t v0       = kSqrtLadder[idx];
        const uint32_t v1       = (idx == 255u) ? (1u << 23u) : kSqrtLadder[idx + 1u];
        const uint32_t interp   = v0 - (((v0 - v1) * frac_q8 + 128u) >> 8u);
        const uint32_t w        = (k_int >= 24u) ? 0u : (interp >> k_int);
        weights_q24[i] = w;
        total += static_cast<uint64_t>(w);
    }
    return total;
}

inline void softmax_expfree_q24(
    const float* __restrict logits,
    float* __restrict probs_out,
    size_t n
) {
    if (!logits || !probs_out || n == 0) return;
    std::vector<uint32_t> w(n);
    const uint64_t sum = softmax_expfree_q24_weights(logits, w.data(), n);
    if (sum == 0) {
        const float inv_n = 1.0f / static_cast<float>(n);
        for (size_t i = 0; i < n; ++i) probs_out[i] = inv_n;
        return;
    }
    const float inv_sum = 1.0f / static_cast<float>(sum);
    for (size_t i = 0; i < n; ++i) {
        probs_out[i] = static_cast<float>(w[i]) * inv_sum;
    }
}

// ============================================================================
// Phase 3.7: 4 KiB L1-Resident `SigmoidLut2048` (< 1 LSB tanh accuracy)
//   - Stores 2048 x uint16_t = EXACTLY 4,096 bytes (4 KiB = 1/8 of Zen+ 32 KiB L1d!)
//   - Stores `round(tanh(u / 2) * 65535)` on u in [0, 12.0] to utilize full 16-bit dynamic range:
//       * `tanh(x)    = sign(x) * lut_interp(2 * |x|) / 65535`  (max error < 1.5e-5 < 1 LSB Q15/Q16)
//       * `sigmoid(x) = 0.5 + 0.5 * sign(x) * lut_interp(|x|) / 65535`
// ============================================================================
struct alignas(64) SigmoidLut2048 {
    static constexpr size_t kSize = 2048u;
    static constexpr float  kXMax = 12.0f;
    static constexpr float  kScale = static_cast<float>(kSize - 1u) / kXMax;
    static constexpr float  kInv65535 = 1.0f / 65535.0f;

    std::array<uint16_t, kSize> table{};

    static const SigmoidLut2048& instance() noexcept {
        static const SigmoidLut2048 kInst = build();
        return kInst;
    }

    static SigmoidLut2048 build() noexcept {
        SigmoidLut2048 out{};
        for (size_t i = 0; i < kSize; ++i) {
            const double u = (static_cast<double>(i) * static_cast<double>(kXMax)) / static_cast<double>(kSize - 1u);
            const double th = std::tanh(0.5 * u); // == 2 * sigmoid(u) - 1 in [0, 1]
            const int q = static_cast<int>(std::llround(th * 65535.0));
            out.table[i] = static_cast<uint16_t>(std::clamp(q, 0, 65535));
        }
        return out;
    }

    inline float eval_tanh_half_nonneg(float u) const noexcept {
        if (u >= kXMax) return 1.0f;
        if (u <= 0.0f)  return 0.0f;
        const float pos = u * kScale;
        const size_t idx = static_cast<size_t>(pos);
        const float frac = pos - static_cast<float>(idx);
        const float v0 = static_cast<float>(table[idx]);
        const float v1 = static_cast<float>(table[idx + 1u]);
        return (v0 + frac * (v1 - v0)) * kInv65535;
    }

    inline float sigmoid(float x) const noexcept {
        const float th = eval_tanh_half_nonneg(std::abs(x));
        return (x >= 0.0f) ? (0.5f + 0.5f * th) : (0.5f - 0.5f * th);
    }

    inline float tanh(float x) const noexcept {
        const float th = eval_tanh_half_nonneg(2.0f * std::abs(x));
        return (x >= 0.0f) ? th : -th;
    }
};

static_assert(sizeof(SigmoidLut2048) == 4096u, "SigmoidLut2048 must be exactly 4 KiB L1-resident");

} // namespace spectral::kernels
