#pragma once
// Spectral-Stream-CPP: Sherry 3:4 Sparse Ternary (1.25 bpw) 5-Bit SIMD Packer & AVX2 Kernel
// Reference: Sherry (arXiv:2602.21233v1) — 3:4 structured sparse ternary quantization.
//
// Mathematical design:
//   - Every group of 4 weights has 1 zero (4 positions) and 3 ternary non-zeros in {-1, +1} (8 sign patterns).
//   - Total valid patterns = 4 * 8 = 32 patterns = EXACTLY 5 bits per 4 weights = 1.25 bits/weight!
//   - Symmetry trick for AVX2 vpshufb + vpsignb:
//       Bit 4 (sign_flip) negates all 3 non-zero weights!
//       Bits 0..3 (4 bits = 16 entries) index a 16-byte activation LUT via `_mm256_shuffle_epi8`,
//       then bit 4 negates the result via `_mm256_sign_epi8` — 100% pure in-lane AVX2!
//   - Includes BOTH compact 5-bit packed storage (10 bytes / 64 weights = 1.25 bpw exact)
//     AND a 32-row column-interleaved `TiledSherryMatrix` for maximum AVX2 vpshufb GEMV speed!

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#include "../aligned_arena.hpp"
#include "avx2_primitives.hpp"
#include "avx2_lut_gemm.hpp"
#include "ccx_threadpool.hpp"
#include <vector>

namespace spectral::kernels {

inline constexpr size_t kSherryMaxTmacTileBytes = 24576u; // <= 24 KB Zen+ L1d tile ceiling

// Decode a 5-bit Sherry code [0..31] into 4 ternary weights in {-1, 0, +1}.
// Bits 2..3: zero_pos in {0,1,2,3}
// Bit 4:     global sign flip (0 -> first non-zero is +1; 1 -> first non-zero is -1)
// Bits 0..1: relative signs of the other 2 non-zeros (0 -> +1, 1 -> -1)
inline constexpr std::array<int8_t, 4> sherry_decode_code(uint8_t code) noexcept {
    const int zpos = (code >> 2) & 0x3;
    const int8_t s0 = (code & 0x10) ? -1 : 1;
    const int8_t s1 = ((code & 0x01) ? -s0 : s0);
    const int8_t s2 = ((code & 0x02) ? -s0 : s0);
    std::array<int8_t, 4> w{0, 0, 0, 0};
    int idx = 0;
    const int8_t signs[3] = {s0, s1, s2};
    for (int i = 0; i < 4; ++i) {
        if (i != zpos) w[i] = signs[idx++];
    }
    return w;
}

inline uint8_t sherry_encode_4(const float w[4]) noexcept {
    int zpos = 0;
    float min_abs = std::abs(w[0]);
    for (int i = 1; i < 4; ++i) {
        float a = std::abs(w[i]);
        if (a < min_abs) {
            min_abs = a;
            zpos = i;
        }
    }
    int8_t s[3];
    int idx = 0;
    for (int i = 0; i < 4; ++i) {
        if (i != zpos) s[idx++] = (w[i] >= 0.0f) ? 1 : -1;
    }
    uint8_t flip = (s[0] < 0) ? 1u : 0u;
    uint8_t r1 = (s[1] != s[0]) ? 1u : 0u;
    uint8_t r2 = (s[2] != s[0]) ? 1u : 0u;
    return static_cast<uint8_t>((flip << 4) | (static_cast<uint8_t>(zpos) << 2) | (r2 << 1) | r1);
}

// Precomputed 64-entry encode LUT [(zpos << 4) | neg4] -> 5-bit Sherry code,
// 32x4 float32 decode LUT (512B, 64B-aligned), and 32-entry quad sum LUT.
inline constexpr std::array<uint8_t, 64> sherry_build_encode_lut() noexcept {
    std::array<uint8_t, 64> lut{};
    for (int zpos = 0; zpos < 4; ++zpos) {
        for (int neg4 = 0; neg4 < 16; ++neg4) {
            int8_t s[3] = {1, 1, 1};
            int idx = 0;
            for (int i = 0; i < 4; ++i) {
                if (i != zpos) s[idx++] = ((neg4 >> i) & 1) ? -1 : 1;
            }
            const uint8_t flip = (s[0] < 0) ? 1u : 0u;
            const uint8_t r1 = (s[1] != s[0]) ? 1u : 0u;
            const uint8_t r2 = (s[2] != s[0]) ? 1u : 0u;
            lut[static_cast<size_t>((zpos << 4) | neg4)] =
                static_cast<uint8_t>((flip << 4) | (static_cast<uint8_t>(zpos) << 2) | (r2 << 1) | r1);
        }
    }
    return lut;
}

inline constexpr std::array<std::array<float, 4>, 32> sherry_build_decode_f32_lut() noexcept {
    std::array<std::array<float, 4>, 32> lut{};
    for (uint8_t c = 0; c < 32; ++c) {
        const auto t = sherry_decode_code(c);
        lut[c] = {static_cast<float>(t[0]), static_cast<float>(t[1]),
                  static_cast<float>(t[2]), static_cast<float>(t[3])};
    }
    return lut;
}

inline constexpr std::array<int8_t, 32> sherry_build_sum_t_lut() noexcept {
    std::array<int8_t, 32> lut{};
    for (uint8_t c = 0; c < 32; ++c) {
        const auto t = sherry_decode_code(c);
        lut[c] = static_cast<int8_t>(t[0] + t[1] + t[2] + t[3]);
    }
    return lut;
}

inline constexpr std::array<uint8_t, 64> kSherryEncodeLut = sherry_build_encode_lut();
alignas(64) inline constexpr std::array<std::array<float, 4>, 32> kSherryDecodeF32 = sherry_build_decode_f32_lut();
inline constexpr std::array<int8_t, 32> kSherrySumT = sherry_build_sum_t_lut();

struct PackedSherryMatrix {
    static constexpr size_t kGroupSize = 64; // 64 weights = 16 quads = 16 * 5 bits = 10 bytes!
    size_t rows = 0;
    size_t cols = 0;
    size_t groups_per_row = 0;
    bool use_bcos = true;

    AlignedVec<uint8_t> packed_5bit;
    AlignedVec<uint16_t> group_scales_f16;
    AlignedVec<float> bcos_alpha;
    AlignedVec<float> bcos_beta;

    size_t serialized_nbytes() const noexcept {
        size_t hdr = 32;
        size_t bcos_bytes = use_bcos ? (bcos_alpha.size() + bcos_beta.size()) * sizeof(float) : 0;
        return hdr + packed_5bit.size() + group_scales_f16.size() * sizeof(uint16_t) + bcos_bytes;
    }
};

inline void pack_8x5bit(const uint8_t codes[8], uint8_t out[5]) noexcept {
    uint64_t bits = 0;
    for (int i = 0; i < 8; ++i) {
        bits |= (static_cast<uint64_t>(codes[i] & 0x1Fu) << (i * 5));
    }
    for (int b = 0; b < 5; ++b) {
        out[b] = static_cast<uint8_t>((bits >> (b * 8)) & 0xFFu);
    }
}

inline void unpack_8x5bit(const uint8_t in[5], uint8_t codes[8]) noexcept {
    uint64_t bits = 0;
    for (int b = 0; b < 5; ++b) {
        bits |= (static_cast<uint64_t>(in[b]) << (b * 8));
    }
    for (int i = 0; i < 8; ++i) {
        codes[i] = static_cast<uint8_t>((bits >> (i * 5)) & 0x1Fu);
    }
}

inline PackedSherryMatrix quantize_sherry_matrix(const float* W, size_t rows, size_t cols, bool use_bcos = true) {
    PackedSherryMatrix out;
    out.rows = rows;
    out.cols = cols;
    out.groups_per_row = cols / PackedSherryMatrix::kGroupSize;
    out.use_bcos = use_bcos;
    out.packed_5bit.resize(rows * out.groups_per_row * 10, 0);
    out.group_scales_f16.resize(rows * out.groups_per_row, 0);
    if (use_bcos) {
        out.bcos_alpha.resize(rows, 1.0f);
        out.bcos_beta.resize(rows, 0.0f);
    }

    auto quantize_rows = [&](size_t r_beg, size_t r_end) {
        const __m256 v_sign_mask   = _mm256_set1_ps(-0.0f);
        const __m256 v_zero        = _mm256_setzero_ps();
        const __m256 v_lane04_mask = _mm256_castsi256_ps(_mm256_setr_epi32(-1, 0, 0, 0, -1, 0, 0, 0));

        for (size_t r = r_beg; r < r_end; ++r) {
            const float* row = W + r * cols;
            double sum_w = 0.0, sum_q = 0.0, sum_wq = 0.0, sum_qq = 0.0;

            for (size_t g = 0; g < out.groups_per_row; ++g) {
                const float* grp = row + g * PackedSherryMatrix::kGroupSize;
                uint8_t codes[16];
                __m256 v_num = _mm256_setzero_ps();
                __m256 v_sw  = _mm256_setzero_ps();
                int32_t g_sum_t = 0;

                for (size_t p = 0; p < 8; ++p) {
                    const __m256 v = _mm256_loadu_ps(grp + 8 * p);
                    const __m256 v_abs = _mm256_andnot_ps(v_sign_mask, v);
                    const __m256 m1 = _mm256_min_ps(v_abs, _mm256_shuffle_ps(v_abs, v_abs, _MM_SHUFFLE(2, 3, 0, 1)));
                    const __m256 m2 = _mm256_min_ps(m1,    _mm256_shuffle_ps(m1,    m1,    _MM_SHUFFLE(1, 0, 3, 2)));
                    const int eq_mask  = _mm256_movemask_ps(_mm256_cmp_ps(v_abs, m2, _CMP_EQ_OQ));
                    const int neg_mask = _mm256_movemask_ps(_mm256_cmp_ps(v, v_zero, _CMP_LT_OQ));

                    const int lo_eq = eq_mask & 0x0F;
                    const int hi_eq = (eq_mask >> 4) & 0x0F;
                    const int z0 = lo_eq ? __builtin_ctz(static_cast<unsigned>(lo_eq)) : 0;
                    const int z1 = hi_eq ? __builtin_ctz(static_cast<unsigned>(hi_eq)) : 0;

                    const uint8_t c0 = kSherryEncodeLut[static_cast<size_t>((z0 << 4) | (neg_mask & 0x0F))];
                    const uint8_t c1 = kSherryEncodeLut[static_cast<size_t>((z1 << 4) | ((neg_mask >> 4) & 0x0F))];
                    codes[2 * p + 0] = c0;
                    codes[2 * p + 1] = c1;

                    const __m256 v_min04 = _mm256_and_ps(m2, v_lane04_mask);
                    v_num = _mm256_add_ps(v_num, _mm256_sub_ps(v_abs, v_min04));
                    if (use_bcos) {
                        v_sw = _mm256_add_ps(v_sw, v);
                        g_sum_t += static_cast<int32_t>(kSherrySumT[c0]) + static_cast<int32_t>(kSherrySumT[c1]);
                    }
                }

                const double num = static_cast<double>(hsum256_ps(v_num));
                constexpr double kDen = 48.0; // 16 quads * 3 non-zero ternary weights
                const float scale = static_cast<float>(std::max(1e-8, num / kDen));
                const uint16_t s16 = float_to_f16(scale);
                out.group_scales_f16[r * out.groups_per_row + g] = s16;

                uint8_t* dst = out.packed_5bit.data() + (r * out.groups_per_row + g) * 10;
                pack_8x5bit(codes + 0, dst + 0);
                pack_8x5bit(codes + 8, dst + 5);

                if (use_bcos) {
                    const double s_eff = static_cast<double>(f16_to_float(s16));
                    sum_w  += static_cast<double>(hsum256_ps(v_sw));
                    sum_q  += s_eff * static_cast<double>(g_sum_t);
                    sum_wq += s_eff * num;
                    sum_qq += s_eff * s_eff * kDen;
                }
            }

            if (use_bcos) {
                const double inv_n = 1.0 / static_cast<double>(cols);
                const double mw = sum_w * inv_n, mq = sum_q * inv_n;
                const double vq = sum_qq * inv_n - mq * mq;
                const double cwq = sum_wq * inv_n - mw * mq;
                const float alpha = (vq > 1e-12) ? static_cast<float>(cwq / vq) : 1.0f;
                out.bcos_alpha[r] = alpha;
                out.bcos_beta[r] = static_cast<float>(mw - alpha * mq);
            }
        }
    };

    auto& pool = CCXThreadPool::global();
    if (pool.num_threads() > 1 && rows >= 32 && rows * cols >= 32768) {
        pool.parallel_for(rows, [&](size_t rb, size_t re, size_t) {
            quantize_rows(rb, re);
        });
    } else {
        quantize_rows(0, rows);
    }
    return out;
}

inline void dequantize_sherry_matrix(const PackedSherryMatrix& mat, float* out_W) noexcept {
    auto dequant_rows = [&](size_t r_beg, size_t r_end) noexcept {
        for (size_t r = r_beg; r < r_end; ++r) {
            const float alpha = mat.use_bcos ? mat.bcos_alpha[r] : 1.0f;
            const float beta  = mat.use_bcos ? mat.bcos_beta[r]  : 0.0f;
            const __m256 v_beta = _mm256_set1_ps(beta);
            float* dst_row = out_W + r * mat.cols;

            for (size_t g = 0; g < mat.groups_per_row; ++g) {
                const float s = f16_to_float(mat.group_scales_f16[r * mat.groups_per_row + g]);
                const __m256 v_as = _mm256_set1_ps(alpha * s);
                const uint8_t* src = mat.packed_5bit.data() + (r * mat.groups_per_row + g) * 10;
                uint8_t codes[16];
                unpack_8x5bit(src + 0, codes + 0);
                unpack_8x5bit(src + 5, codes + 8);
                float* dst_grp = dst_row + g * PackedSherryMatrix::kGroupSize;
                for (size_t p = 0; p < 8; ++p) {
                    const __m128 t0 = _mm_load_ps(kSherryDecodeF32[codes[2 * p + 0]].data());
                    const __m128 t1 = _mm_load_ps(kSherryDecodeF32[codes[2 * p + 1]].data());
                    const __m256 vt = _mm256_set_m128(t1, t0);
                    _mm256_storeu_ps(dst_grp + 8 * p, _mm256_fmadd_ps(v_as, vt, v_beta));
                }
            }
        }
    };

    auto& pool = CCXThreadPool::global();
    if (pool.num_threads() > 1 && mat.rows >= 64 && mat.rows * mat.cols >= 65536) {
        pool.parallel_for(mat.rows, [&](size_t rb, size_t re, size_t) {
            dequant_rows(rb, re);
        });
    } else {
        dequant_rows(0, mat.rows);
    }
}

// Sherry Activation LUT: 16-entry signed int8 LUT (+ unsigned +128 biased lut_u8 for zero-vpsignb M-batch)
struct SherryActivationLut {
    size_t cols = 0;
    AlignedVec<int8_t>  lut_i8; // (cols / 4) * 16 bytes, values in [-127, 127]
    AlignedVec<uint8_t> lut_u8; // (cols / 4) * 16 bytes, lut_u8[i] = uint8_t(lut_i8[i]) ^ 0x80u = lut_i8[i] + 128 in [1, 255]
    AlignedVec<float> group_act_scales;
    float sum_x = 0.0f;
};

inline void build_sherry_activation_lut(const float* x, size_t cols, SherryActivationLut& out) {
    out.cols = cols;
    const size_t num_groups = cols / PackedSherryMatrix::kGroupSize;
    const size_t lut_bytes  = (cols / 4) * 16;
    out.lut_i8.resize(lut_bytes);
    out.lut_u8.resize(lut_bytes);
    out.group_act_scales.resize(num_groups);
    double sx = 0.0;
    for (size_t i = 0; i < cols; ++i) sx += x[i];
    out.sum_x = static_cast<float>(sx);

    for (size_t g = 0; g < num_groups; ++g) {
        const float* xg = x + g * PackedSherryMatrix::kGroupSize;
        float max_q = 1e-8f;
        for (size_t q = 0; q < 16; ++q) {
            float m = std::abs(xg[4 * q]) + std::abs(xg[4 * q + 1]) + std::abs(xg[4 * q + 2]) + std::abs(xg[4 * q + 3]);
            if (m > max_q) max_q = m;
        }
        const float inv_s = 127.0f / max_q;
        out.group_act_scales[g] = max_q / 127.0f;

        for (size_t q = 0; q < 16; ++q) {
            const size_t q_off = (g * 16 + q) * 16;
            int8_t*  dst_i8 = out.lut_i8.data() + q_off;
            uint8_t* dst_u8 = out.lut_u8.data() + q_off;
            for (uint8_t c = 0; c < 16; ++c) {
                auto t = sherry_decode_code(c); // flip=0
                float val = (t[0] * xg[4 * q + 0] + t[1] * xg[4 * q + 1]
                           + t[2] * xg[4 * q + 2] + t[3] * xg[4 * q + 3]) * inv_s;
                const int8_t iv = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(val)), -127, 127));
                dst_i8[c] = iv;
                dst_u8[c] = static_cast<uint8_t>(iv) ^ 0x80u;
            }
        }
    }
}

// Shared helpers for zero-vpsignb uint8+128 vpmaddubsw Sherry M-batch kernels:
//   (l_q + 128) * s_q = l_q * s_q + 128 * s_q, with bias = 128 * (16 - 2 * popcnt16(sgn))
//   cancelled ONCE per 64-weight group across all batched tokens (bit-exact vs M=1!).
template <int BIT>
static inline __m256i sherry_extract_sgn_pm1(__m256i ssrc, __m256i v_one, __m256i v_two) noexcept {
    if constexpr (BIT == 0) {
        return _mm256_sub_epi8(v_one, _mm256_and_si256(_mm256_add_epi8(ssrc, ssrc), v_two));
    } else if constexpr (BIT == 1) {
        return _mm256_sub_epi8(v_one, _mm256_and_si256(ssrc, v_two));
    } else {
        return _mm256_sub_epi8(v_one, _mm256_and_si256(_mm256_srli_epi16(ssrc, BIT - 1), v_two));
    }
}

static inline void sherry_compute_sign_bias128(
    const uint8_t* __restrict sgn_g,
    __m256i& bias_lo,
    __m256i& bias_hi) noexcept
{
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i pop_lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i sgn0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_g));
    const __m256i sgn1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_g + 32));
    __m256i pc = _mm256_shuffle_epi8(pop_lut, _mm256_and_si256(sgn0, mask_lo));
    pc = _mm256_add_epi8(pc, _mm256_shuffle_epi8(pop_lut, _mm256_and_si256(_mm256_srli_epi16(sgn0, 4), mask_lo)));
    pc = _mm256_add_epi8(pc, _mm256_shuffle_epi8(pop_lut, _mm256_and_si256(sgn1, mask_lo)));
    pc = _mm256_add_epi8(pc, _mm256_shuffle_epi8(pop_lut, _mm256_and_si256(_mm256_srli_epi16(sgn1, 4), mask_lo)));
    const __m256i sum_s = _mm256_sub_epi8(_mm256_set1_epi8(16), _mm256_add_epi8(pc, pc));
    const __m256i z     = _mm256_setzero_si256();
    bias_lo = _mm256_srai_epi16(_mm256_unpacklo_epi8(z, sum_s), 1);
    bias_hi = _mm256_srai_epi16(_mm256_unpackhi_epi8(z, sum_s), 1);
}

// ============================================================================
// 32-ROW COLUMN-INTERLEAVED AVX2 VPSHUFB + VPSIGNB SHERRY ENGINE (1.25 BPW!)
// ============================================================================
// Stores each group of 16 quads across 32 rows as:
//   - `idx_nibbles`: 8 bytes per row (two 4-bit LUT indices packed per byte!) -> 8 * 32 = 256 bytes
//   - `sign_bits`:   2 bytes per row (16 sign-flip bits for the 16 quads!)    -> 2 * 32 = 64 bytes
// Total = 320 bytes per (32 rows x 64 cols = 2048 weights) = EXACTLY 1.25 bits/weight!!
// Zero bit-unaligned shifts! 100% 32-byte aligned AVX2 loads + vpshufb + vpsignb!
struct TiledSherryMatrix {
    static constexpr size_t kRowTile = 32;
    static constexpr size_t kGroupSize = 64;
    size_t rows = 0;
    size_t cols = 0;
    size_t row_tiles = 0;
    size_t groups_per_row = 0;
    bool use_bcos = true;

    // [row_tile][group][8 nibble-pairs][32 rows] -> 32B aligned
    AlignedVec<uint8_t> tiled_nibbles;
    // [row_tile][group][2 sign-bytes][32 rows]   -> 32B aligned (bit k = flip sign of quad k)
    AlignedVec<uint8_t> tiled_signs;
    AlignedVec<uint16_t> tiled_scales_f16;
    AlignedVec<float> bcos_alpha;
    AlignedVec<float> bcos_beta;

    size_t serialized_nbytes() const noexcept {
        size_t hdr = 32;
        size_t bcos_bytes = use_bcos ? (bcos_alpha.size() + bcos_beta.size()) * sizeof(float) : 0;
        return hdr + tiled_nibbles.size() + tiled_signs.size()
             + tiled_scales_f16.size() * sizeof(uint16_t) + bcos_bytes;
    }

    static TiledSherryMatrix from_packed(const PackedSherryMatrix& src) {
        TiledSherryMatrix dst;
        dst.rows = src.rows;
        dst.cols = src.cols;
        dst.row_tiles = (src.rows + kRowTile - 1) / kRowTile;
        dst.groups_per_row = src.groups_per_row;
        dst.use_bcos = src.use_bcos;
        dst.tiled_nibbles.assign(dst.row_tiles * dst.groups_per_row * 8 * kRowTile, 0);
        dst.tiled_signs.assign(dst.row_tiles * dst.groups_per_row * 2 * kRowTile, 0);
        dst.tiled_scales_f16.assign(dst.row_tiles * dst.groups_per_row * kRowTile, 0);
        dst.bcos_alpha = src.bcos_alpha;
        dst.bcos_beta = src.bcos_beta;

        for (size_t rt = 0; rt < dst.row_tiles; ++rt) {
            for (size_t g = 0; g < dst.groups_per_row; ++g) {
                uint8_t* nib_ptr = dst.tiled_nibbles.data() + ((rt * dst.groups_per_row + g) * 8) * kRowTile;
                uint8_t* sgn_ptr = dst.tiled_signs.data()   + ((rt * dst.groups_per_row + g) * 2) * kRowTile;
                uint16_t* sc_ptr = dst.tiled_scales_f16.data() + (rt * dst.groups_per_row + g) * kRowTile;

                for (size_t rr = 0; rr < kRowTile; ++rr) {
                    const size_t r = rt * kRowTile + rr;
                    if (r >= src.rows) break;
                    sc_ptr[rr] = src.group_scales_f16[r * dst.groups_per_row + g];
                    const uint8_t* p5 = src.packed_5bit.data() + (r * dst.groups_per_row + g) * 10;
                    uint8_t codes[16];
                    unpack_8x5bit(p5 + 0, codes + 0);
                    unpack_8x5bit(p5 + 5, codes + 8);

                    uint8_t s_lo = 0, s_hi = 0;
                    for (int p = 0; p < 8; ++p) {
                        uint8_t c0 = codes[2 * p + 0];
                        uint8_t c1 = codes[2 * p + 1];
                        nib_ptr[p * kRowTile + rr] = static_cast<uint8_t>((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4));
                        if (c0 & 0x10u) {
                            if (2 * p < 8) s_lo |= static_cast<uint8_t>(1u << (2 * p));
                            else           s_hi |= static_cast<uint8_t>(1u << (2 * p - 8));
                        }
                        if (c1 & 0x10u) {
                            if (2 * p + 1 < 8) s_lo |= static_cast<uint8_t>(1u << (2 * p + 1));
                            else               s_hi |= static_cast<uint8_t>(1u << (2 * p + 1 - 8));
                        }
                    }
                    sgn_ptr[0 * kRowTile + rr] = s_lo;
                    sgn_ptr[1 * kRowTile + rr] = s_hi;
                }
            }
        }
        return dst;
    }
};

// Pure in-lane AVX2 vpshufb + vpsignb Sherry 1.25-bpw GEMV (32 rows simultaneously!)
inline void gemv_sherry_tiled_avx2(
    const TiledSherryMatrix& mat,
    const SherryActivationLut& act_lut,
    float* y,
    size_t tile_start = 0,
    size_t tile_end = 0
) noexcept {
    if (tile_end == 0) tile_end = mat.row_tiles;
    const size_t n_groups = mat.groups_per_row;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i v_one   = _mm256_set1_epi8(1);

    for (size_t rt = tile_start; rt < tile_end; ++rt) {
        __m256 f_acc0 = _mm256_setzero_ps();
        __m256 f_acc1 = _mm256_setzero_ps();
        __m256 f_acc2 = _mm256_setzero_ps();
        __m256 f_acc3 = _mm256_setzero_ps();

        for (size_t g = 0; g < n_groups; ++g) {
            const uint8_t* nib_base = mat.tiled_nibbles.data() + ((rt * n_groups + g) * 8) * 32;
            const uint8_t* sgn_base = mat.tiled_signs.data()   + ((rt * n_groups + g) * 2) * 32;
            const int8_t* lut_base  = act_lut.lut_i8.data() + g * 16 * 16;

            if (g + 2 < n_groups) {
                const char* np = reinterpret_cast<const char*>(nib_base + 512);
                _mm_prefetch(np +   0, _MM_HINT_T0); _mm_prefetch(np +  64, _MM_HINT_T0);
                _mm_prefetch(np + 128, _MM_HINT_T0); _mm_prefetch(np + 192, _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nib_base) + 256, _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sgn_base + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(mat.tiled_scales_f16.data() + (rt * n_groups + g + 2) * 32), _MM_HINT_T0);
            }

            __m256i sbytes_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_base + 0));
            __m256i sbytes_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_base + 32));

            __m256i acc16_lo = _mm256_setzero_si256();
            __m256i acc16_hi = _mm256_setzero_si256();

            for (size_t p = 0; p < 8; ++p) {
                __m256i w_bytes = _mm256_load_si256(reinterpret_cast<const __m256i*>(nib_base + p * 32));
                __m256i idx0 = _mm256_and_si256(w_bytes, mask_lo);
                __m256i idx1 = _mm256_and_si256(_mm256_srli_epi16(w_bytes, 4), mask_lo);

                __m256i lut0 = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_base + (2 * p + 0) * 16)));
                __m256i lut1 = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_base + (2 * p + 1) * 16)));

                __m256i ssrc = (p < 4) ? sbytes_lo : sbytes_hi;
                const int sh0 = 7 - static_cast<int>((2 * p) & 7);
                const int sh1 = 7 - static_cast<int>((2 * p + 1) & 7);
                __m256i sg0 = _mm256_or_si256(_mm256_slli_epi16(ssrc, sh0), v_one);
                __m256i sg1 = _mm256_or_si256(_mm256_slli_epi16(ssrc, sh1), v_one);

                __m256i r0 = _mm256_sign_epi8(_mm256_shuffle_epi8(lut0, idx0), sg0);
                __m256i r1 = _mm256_sign_epi8(_mm256_shuffle_epi8(lut1, idx1), sg1);

                acc16_lo = _mm256_add_epi16(acc16_lo, _mm256_maddubs_epi16(v_one, _mm256_unpacklo_epi8(r0, r1)));
                acc16_hi = _mm256_add_epi16(acc16_hi, _mm256_maddubs_epi16(v_one, _mm256_unpackhi_epi8(r0, r1)));
            }

            __m256 s_act = _mm256_set1_ps(act_lut.group_act_scales[g]);
            const uint16_t* s16_ptr = mat.tiled_scales_f16.data() + (rt * n_groups + g) * 32;
            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_lo)));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_hi)));
            __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_lo, 1)));
            __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_hi, 1)));

            f_acc0 = _mm256_fmadd_ps(f0, _mm256_mul_ps(s_act, unpack_f16x8_avx2(s16_ptr +  0)), f_acc0);
            f_acc1 = _mm256_fmadd_ps(f1, _mm256_mul_ps(s_act, unpack_f16x8_avx2(s16_ptr +  8)), f_acc1);
            f_acc2 = _mm256_fmadd_ps(f2, _mm256_mul_ps(s_act, unpack_f16x8_avx2(s16_ptr + 16)), f_acc2);
            f_acc3 = _mm256_fmadd_ps(f3, _mm256_mul_ps(s_act, unpack_f16x8_avx2(s16_ptr + 24)), f_acc3);
        }

        alignas(32) float out_buf[32];
        _mm256_store_ps(out_buf + 0,  f_acc0);
        _mm256_store_ps(out_buf + 8,  f_acc1);
        _mm256_store_ps(out_buf + 16, f_acc2);
        _mm256_store_ps(out_buf + 24, f_acc3);

        const size_t base_r = rt * 32;
        const size_t lim = std::min<size_t>(32, mat.rows - base_r);
        for (size_t rr = 0; rr < lim; ++rr) {
            float val = out_buf[rr];
            if (mat.use_bcos) {
                val = mat.bcos_alpha[base_r + rr] * val + mat.bcos_beta[base_r + rr] * act_lut.sum_x;
            }
            y[base_r + rr] = val;
        }
    }
}

// Register-clean M=2 Tiled Sherry Micro-Kernel (unrolled b=0..7, 0 stack spills in inner loop, 0 vmovq stalls)
inline void gemm_sherry_tiled_m2_avx2(
    const TiledSherryMatrix& mat,
    const SherryActivationLut* act_luts_2,
    float* Y2, // [2 x rows]
    size_t tile_start = 0,
    size_t tile_end = 0
) noexcept {
    if (tile_end == 0) tile_end = mat.row_tiles;
    const size_t n_groups = mat.groups_per_row;
    if (tile_start >= tile_end || n_groups == 0) return;

    const size_t lut_need = n_groups * 256;
    const bool use_u8 = (act_luts_2[0].lut_u8.size() >= lut_need &&
                         act_luts_2[1].lut_u8.size() >= lut_need);

    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i v_one   = _mm256_set1_epi8(1);
    const __m256i v_two   = _mm256_set1_epi8(2);

    const uint8_t* __restrict u0_base = use_u8 ? act_luts_2[0].lut_u8.data() : nullptr;
    const uint8_t* __restrict u1_base = use_u8 ? act_luts_2[1].lut_u8.data() : nullptr;
    const int8_t*  __restrict i0_base = act_luts_2[0].lut_i8.data();
    const int8_t*  __restrict i1_base = act_luts_2[1].lut_i8.data();

    for (size_t rt = tile_start; rt < tile_end; ++rt) {
        const size_t base_r = rt * 32;
        const size_t lim    = std::min<size_t>(32, mat.rows - base_r);
        alignas(32) float acc0[32];
        alignas(32) float acc1[32];

        const uint8_t*  nib_tile = mat.tiled_nibbles.data()    + rt * n_groups * 256;
        const uint8_t*  sgn_tile = mat.tiled_signs.data()      + rt * n_groups * 64;
        const uint16_t* scl_tile = mat.tiled_scales_f16.data() + rt * n_groups * 32;

        for (size_t g = 0; g < n_groups; ++g) {
            if (g + 2 < n_groups) {
                const char* np = reinterpret_cast<const char*>(nib_tile + (g + 2) * 256);
                _mm_prefetch(np +   0, _MM_HINT_T0); _mm_prefetch(np +  64, _MM_HINT_T0);
                _mm_prefetch(np + 128, _MM_HINT_T0); _mm_prefetch(np + 192, _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(sgn_tile + (g + 2) * 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(scl_tile + (g + 2) * 32), _MM_HINT_T0);
            }

            const uint8_t*  nib_g = nib_tile + g * 256;
            const uint8_t*  sgn_g = sgn_tile + g * 64;
            const uint16_t* scl_g = scl_tile + g * 32;
            const size_t lgo = g * 256;

            __m256i a0_lo{}, a0_hi{}, a1_lo{}, a1_hi{};

            if (use_u8) {
                auto step_u8 = [&]<int B>(const __m256i ssrc) __attribute__((always_inline)) {
                    const __m256i pk  = _mm256_load_si256(reinterpret_cast<const __m256i*>(nib_g + B * 32));
                    const __m256i ia  = _mm256_and_si256(pk, mask_lo);
                    const __m256i ib  = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask_lo);
                    const __m256i sa  = sherry_extract_sgn_pm1<(2 * B) & 7>(ssrc, v_one, v_two);
                    const __m256i sb  = sherry_extract_sgn_pm1<(2 * B + 1) & 7>(ssrc, v_one, v_two);
                    const __m256i flo = _mm256_unpacklo_epi8(sa, sb);
                    const __m256i fhi = _mm256_unpackhi_epi8(sa, sb);
                    const size_t qo = lgo + B * 32;

                    const __m256i p0a = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u0_base + qo))), ia);
                    const __m256i p0b = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u0_base + qo + 16))), ib);
                    const __m256i p1a = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u1_base + qo))), ia);
                    const __m256i p1b = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u1_base + qo + 16))), ib);
                    if constexpr (B == 0) {
                        a0_lo = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(p0a, p0b), flo);
                        a0_hi = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(p0a, p0b), fhi);
                        a1_lo = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(p1a, p1b), flo);
                        a1_hi = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(p1a, p1b), fhi);
                    } else {
                        a0_lo = _mm256_add_epi16(a0_lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(p0a, p0b), flo));
                        a0_hi = _mm256_add_epi16(a0_hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(p0a, p0b), fhi));
                        a1_lo = _mm256_add_epi16(a1_lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(p1a, p1b), flo));
                        a1_hi = _mm256_add_epi16(a1_hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(p1a, p1b), fhi));
                    }
                };
                const __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_g));
                step_u8.template operator()<0>(s0); step_u8.template operator()<1>(s0);
                step_u8.template operator()<2>(s0); step_u8.template operator()<3>(s0);
                const __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_g + 32));
                step_u8.template operator()<4>(s1); step_u8.template operator()<5>(s1);
                step_u8.template operator()<6>(s1); step_u8.template operator()<7>(s1);

                __m256i bias_lo, bias_hi;
                sherry_compute_sign_bias128(sgn_g, bias_lo, bias_hi);
                a0_lo = _mm256_sub_epi16(a0_lo, bias_lo); a0_hi = _mm256_sub_epi16(a0_hi, bias_hi);
                a1_lo = _mm256_sub_epi16(a1_lo, bias_lo); a1_hi = _mm256_sub_epi16(a1_hi, bias_hi);
            } else {
                auto step_i8 = [&]<int B>(const __m256i ssrc) __attribute__((always_inline)) {
                    const __m256i pk = _mm256_load_si256(reinterpret_cast<const __m256i*>(nib_g + B * 32));
                    const __m256i ia = _mm256_and_si256(pk, mask_lo);
                    const __m256i ib = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask_lo);
                    constexpr int SHA = 7 - ((2 * B) & 7);
                    constexpr int SHB = 7 - ((2 * B + 1) & 7);
                    const __m256i fa = (SHA == 0) ? _mm256_or_si256(ssrc, v_one) : _mm256_or_si256(_mm256_slli_epi16(ssrc, SHA), v_one);
                    const __m256i fb = (SHB == 0) ? _mm256_or_si256(ssrc, v_one) : _mm256_or_si256(_mm256_slli_epi16(ssrc, SHB), v_one);
                    const size_t qo = lgo + B * 32;

                    const __m256i p0a = _mm256_sign_epi8(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(i0_base + qo))), ia), fa);
                    const __m256i p0b = _mm256_sign_epi8(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(i0_base + qo + 16))), ib), fb);
                    const __m256i p1a = _mm256_sign_epi8(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(i1_base + qo))), ia), fa);
                    const __m256i p1b = _mm256_sign_epi8(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(i1_base + qo + 16))), ib), fb);
                    if constexpr (B == 0) {
                        a0_lo = _mm256_maddubs_epi16(v_one, _mm256_unpacklo_epi8(p0a, p0b));
                        a0_hi = _mm256_maddubs_epi16(v_one, _mm256_unpackhi_epi8(p0a, p0b));
                        a1_lo = _mm256_maddubs_epi16(v_one, _mm256_unpacklo_epi8(p1a, p1b));
                        a1_hi = _mm256_maddubs_epi16(v_one, _mm256_unpackhi_epi8(p1a, p1b));
                    } else {
                        a0_lo = _mm256_add_epi16(a0_lo, _mm256_maddubs_epi16(v_one, _mm256_unpacklo_epi8(p0a, p0b)));
                        a0_hi = _mm256_add_epi16(a0_hi, _mm256_maddubs_epi16(v_one, _mm256_unpackhi_epi8(p0a, p0b)));
                        a1_lo = _mm256_add_epi16(a1_lo, _mm256_maddubs_epi16(v_one, _mm256_unpacklo_epi8(p1a, p1b)));
                        a1_hi = _mm256_add_epi16(a1_hi, _mm256_maddubs_epi16(v_one, _mm256_unpackhi_epi8(p1a, p1b)));
                    }
                };
                const __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_g));
                step_i8.template operator()<0>(s0); step_i8.template operator()<1>(s0);
                step_i8.template operator()<2>(s0); step_i8.template operator()<3>(s0);
                const __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(sgn_g + 32));
                step_i8.template operator()<4>(s1); step_i8.template operator()<5>(s1);
                step_i8.template operator()<6>(s1); step_i8.template operator()<7>(s1);
            }

            const __m256 wsc0 = unpack_f16x8_avx2(scl_g +  0);
            const __m256 wsc1 = unpack_f16x8_avx2(scl_g +  8);
            const __m256 wsc2 = unpack_f16x8_avx2(scl_g + 16);
            const __m256 wsc3 = unpack_f16x8_avx2(scl_g + 24);

            auto flush2 = [&](float* dst, float sc_val, __m256i slo, __m256i shi) __attribute__((always_inline)) {
                const __m256 sa = _mm256_set1_ps(sc_val);
                const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(slo)));
                const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(shi)));
                const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(slo, 1)));
                const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(shi, 1)));
                if (g == 0) {
                    _mm256_store_ps(dst +  0, _mm256_mul_ps(f0, _mm256_mul_ps(sa, wsc0)));
                    _mm256_store_ps(dst +  8, _mm256_mul_ps(f1, _mm256_mul_ps(sa, wsc1)));
                    _mm256_store_ps(dst + 16, _mm256_mul_ps(f2, _mm256_mul_ps(sa, wsc2)));
                    _mm256_store_ps(dst + 24, _mm256_mul_ps(f3, _mm256_mul_ps(sa, wsc3)));
                } else {
                    _mm256_store_ps(dst +  0, _mm256_fmadd_ps(f0, _mm256_mul_ps(sa, wsc0), _mm256_load_ps(dst +  0)));
                    _mm256_store_ps(dst +  8, _mm256_fmadd_ps(f1, _mm256_mul_ps(sa, wsc1), _mm256_load_ps(dst +  8)));
                    _mm256_store_ps(dst + 16, _mm256_fmadd_ps(f2, _mm256_mul_ps(sa, wsc2), _mm256_load_ps(dst + 16)));
                    _mm256_store_ps(dst + 24, _mm256_fmadd_ps(f3, _mm256_mul_ps(sa, wsc3), _mm256_load_ps(dst + 24)));
                }
            };
            flush2(acc0, act_luts_2[0].group_act_scales[g], a0_lo, a0_hi);
            flush2(acc1, act_luts_2[1].group_act_scales[g], a1_lo, a1_hi);
        }

        for (int m = 0; m < 2; ++m) {
            const float* src = (m == 0) ? acc0 : acc1;
            float* ym = Y2 + m * mat.rows + base_r;
            if (mat.use_bcos && lim == 32) {
                const __m256 vsx = _mm256_set1_ps(act_luts_2[m].sum_x);
                for (size_t off = 0; off < 32; off += 8) {
                    _mm256_storeu_ps(ym + off, _mm256_fmadd_ps(
                        _mm256_loadu_ps(mat.bcos_alpha.data() + base_r + off),
                        _mm256_load_ps(src + off),
                        _mm256_mul_ps(_mm256_loadu_ps(mat.bcos_beta.data() + base_r + off), vsx)));
                }
            } else if (mat.use_bcos) {
                for (size_t rr = 0; rr < lim; ++rr) {
                    ym[rr] = mat.bcos_alpha[base_r + rr] * src[rr] + mat.bcos_beta[base_r + rr] * act_luts_2[m].sum_x;
                }
            } else {
                std::memcpy(ym, src, lim * sizeof(float));
            }
        }
    }
}

// Vectorized `_mm256_shuffle_epi8` + `_mm256_sign_epi8` kernel for PackedSherryMatrix
inline void gemv_sherry_avx2(
    const PackedSherryMatrix& mat,
    const SherryActivationLut& act_lut,
    float* y,
    size_t row_start = 0,
    size_t row_end = 0
) noexcept {
    if (row_end == 0) row_end = mat.rows;
    const size_t n_groups = mat.groups_per_row;
    for (size_t r = row_start; r < row_end; ++r) {
        float acc = 0.0f;
        for (size_t g = 0; g < n_groups; ++g) {
            const uint8_t* src = mat.packed_5bit.data() + (r * n_groups + g) * 10;
            const int8_t* lut_g = act_lut.lut_i8.data() + g * 16 * 16;
            _mm_prefetch(reinterpret_cast<const char*>(src) + 256, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(lut_g) + 256, _MM_HINT_T0);

            uint8_t codes[16];
            unpack_8x5bit(src + 0, codes + 0);
            unpack_8x5bit(src + 5, codes + 8);

            // Evaluate 2 quads per `_mm256_shuffle_epi8` + `_mm256_sign_epi8` (zero scalar LUT lookups!)
            int32_t gsum = 0;
            for (size_t p = 0; p < 8; ++p) {
                const uint8_t c0 = codes[2 * p + 0];
                const uint8_t c1 = codes[2 * p + 1];
                const __m256i idx = _mm256_set_m128i(
                    _mm_cvtsi32_si128(static_cast<int>(c1 & 0x0Fu)),
                    _mm_cvtsi32_si128(static_cast<int>(c0 & 0x0Fu)));
                const __m256i sgn = _mm256_set_m128i(
                    _mm_cvtsi32_si128((c1 & 0x10u) ? 0xFF : 1),
                    _mm_cvtsi32_si128((c0 & 0x10u) ? 0xFF : 1));
                const __m256i lut_pair = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(lut_g + (2 * p) * 16));
                const __m256i res = _mm256_sign_epi8(_mm256_shuffle_epi8(lut_pair, idx), sgn);
                const int8_t v0 = static_cast<int8_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(res)) & 0xFF);
                const int8_t v1 = static_cast<int8_t>(_mm_cvtsi128_si32(_mm256_extracti128_si256(res, 1)) & 0xFF);
                gsum += static_cast<int32_t>(v0) + static_cast<int32_t>(v1);
            }
            acc += static_cast<float>(gsum) * act_lut.group_act_scales[g]
                 * f16_to_float(mat.group_scales_f16[r * n_groups + g]);
        }
        if (mat.use_bcos) acc = mat.bcos_alpha[r] * acc + mat.bcos_beta[r] * act_lut.sum_x;
        y[r] = acc;
    }
}

// H-weighted Sherry 3:4 quantizer (weights group scale & BCOS least-squares by H_diag[c])
inline PackedSherryMatrix quantize_sherry_matrix_weighted(
    const float* W, size_t rows, size_t cols, const float* H_diag = nullptr, bool use_bcos = true
) {
    if (!H_diag) return quantize_sherry_matrix(W, rows, cols, use_bcos);
    PackedSherryMatrix out;
    out.rows = rows;
    out.cols = cols;
    out.groups_per_row = cols / PackedSherryMatrix::kGroupSize;
    out.use_bcos = use_bcos;
    out.packed_5bit.resize(rows * out.groups_per_row * 10, 0);
    out.group_scales_f16.resize(rows * out.groups_per_row, 0);
    if (use_bcos) {
        out.bcos_alpha.resize(rows, 1.0f);
        out.bcos_beta.resize(rows, 0.0f);
    }

    const size_t n_eff = out.groups_per_row * PackedSherryMatrix::kGroupSize;
    AlignedVec<float> h_clamped(n_eff, 1e-12f);
    AlignedVec<float> sqrt_h(n_eff, 1e-6f);
    double total_w_sum = 0.0;
    {
        const __m256 v_eps = _mm256_set1_ps(1e-12f);
        __m256 v_wsum = _mm256_setzero_ps();
        for (size_t c = 0; c < n_eff; c += 8) {
            const __m256 vh = _mm256_max_ps(v_eps, _mm256_loadu_ps(H_diag + c));
            _mm256_store_ps(h_clamped.data() + c, vh);
            _mm256_store_ps(sqrt_h.data() + c, _mm256_sqrt_ps(vh));
            v_wsum = _mm256_add_ps(v_wsum, vh);
        }
        total_w_sum = static_cast<double>(hsum256_ps(v_wsum));
    }
    const double inv_w = 1.0 / std::max(1e-12, total_w_sum);

    auto quantize_rows = [&](size_t r_beg, size_t r_end) {
        const __m256 v_sign_mask = _mm256_set1_ps(-0.0f);
        const __m256 v_zero      = _mm256_setzero_ps();

        for (size_t r = r_beg; r < r_end; ++r) {
            const float* row = W + r * cols;
            double sum_w = 0.0, sum_q = 0.0, sum_wq = 0.0, sum_qq = 0.0;

            for (size_t g = 0; g < out.groups_per_row; ++g) {
                const size_t c0 = g * PackedSherryMatrix::kGroupSize;
                const float* grp = row + c0;
                const float* hc  = h_clamped.data() + c0;
                const float* sh  = sqrt_h.data() + c0;
                uint8_t codes[16];

                __m256 v_num = _mm256_setzero_ps();
                __m256 v_den = _mm256_setzero_ps();
                __m256 v_sw  = _mm256_setzero_ps();
                __m256 v_sht = _mm256_setzero_ps();

                for (size_t p = 0; p < 8; ++p) {
                    const __m256 vw  = _mm256_loadu_ps(grp + 8 * p);
                    const __m256 vh  = _mm256_load_ps(hc + 8 * p);
                    const __m256 vsh = _mm256_load_ps(sh + 8 * p);
                    const __m256 vwq = _mm256_mul_ps(vw, vsh);

                    const __m256 v_abs = _mm256_andnot_ps(v_sign_mask, vwq);
                    const __m256 m1 = _mm256_min_ps(v_abs, _mm256_shuffle_ps(v_abs, v_abs, _MM_SHUFFLE(2, 3, 0, 1)));
                    const __m256 m2 = _mm256_min_ps(m1,    _mm256_shuffle_ps(m1,    m1,    _MM_SHUFFLE(1, 0, 3, 2)));
                    const int eq_mask  = _mm256_movemask_ps(_mm256_cmp_ps(v_abs, m2, _CMP_EQ_OQ));
                    const int neg_mask = _mm256_movemask_ps(_mm256_cmp_ps(vwq, v_zero, _CMP_LT_OQ));

                    const int lo_eq = eq_mask & 0x0F;
                    const int hi_eq = (eq_mask >> 4) & 0x0F;
                    const int z0 = lo_eq ? __builtin_ctz(static_cast<unsigned>(lo_eq)) : 0;
                    const int z1 = hi_eq ? __builtin_ctz(static_cast<unsigned>(hi_eq)) : 0;

                    const uint8_t cd0 = kSherryEncodeLut[static_cast<size_t>((z0 << 4) | (neg_mask & 0x0F))];
                    const uint8_t cd1 = kSherryEncodeLut[static_cast<size_t>((z1 << 4) | ((neg_mask >> 4) & 0x0F))];
                    codes[2 * p + 0] = cd0;
                    codes[2 * p + 1] = cd1;

                    const __m128 t0 = _mm_load_ps(kSherryDecodeF32[cd0].data());
                    const __m128 t1 = _mm_load_ps(kSherryDecodeF32[cd1].data());
                    const __m256 vt = _mm256_set_m128(t1, t0);

                    const __m256 vhw = _mm256_mul_ps(vh, vw);
                    v_num = _mm256_fmadd_ps(vhw, vt, v_num);
                    v_den = _mm256_fmadd_ps(vh, _mm256_mul_ps(vt, vt), v_den);
                    if (use_bcos) {
                        v_sw  = _mm256_add_ps(v_sw, vhw);
                        v_sht = _mm256_fmadd_ps(vh, vt, v_sht);
                    }
                }

                const double num = static_cast<double>(hsum256_ps(v_num));
                const double den = static_cast<double>(hsum256_ps(v_den));
                const float scale = static_cast<float>(den > 0.0 ? std::max(1e-8, num / den) : 1e-8);
                const uint16_t s16 = float_to_f16(scale);
                out.group_scales_f16[r * out.groups_per_row + g] = s16;

                uint8_t* dst = out.packed_5bit.data() + (r * out.groups_per_row + g) * 10;
                pack_8x5bit(codes + 0, dst + 0);
                pack_8x5bit(codes + 8, dst + 5);

                if (use_bcos) {
                    const double s_eff = static_cast<double>(f16_to_float(s16));
                    sum_w  += static_cast<double>(hsum256_ps(v_sw));
                    sum_q  += s_eff * static_cast<double>(hsum256_ps(v_sht));
                    sum_wq += s_eff * num;
                    sum_qq += s_eff * s_eff * den;
                }
            }

            if (use_bcos) {
                const double mw = sum_w * inv_w, mq = sum_q * inv_w;
                const double vq = sum_qq * inv_w - mq * mq;
                const double cwq = sum_wq * inv_w - mw * mq;
                const float alpha = (vq > 1e-12) ? static_cast<float>(cwq / vq) : 1.0f;
                out.bcos_alpha[r] = alpha;
                out.bcos_beta[r] = static_cast<float>(mw - alpha * mq);
            }
        }
    };

    auto& pool = CCXThreadPool::global();
    if (pool.num_threads() > 1 && rows >= 32 && rows * cols >= 32768) {
        pool.parallel_for(rows, [&](size_t rb, size_t re, size_t) { quantize_rows(rb, re); });
    } else {
        quantize_rows(0, rows);
    }
    return out;
}

} // namespace spectral::kernels
