#pragma once
// Spectral-Stream-CPP v15.0 — Z-VOCAB ("ZVC1"): 3-Tier Zipf Split-Tier Vocabulary Codec
//
// Breaks the 702 MB uniform-MXFP4 vocab wall on 129,280 x 5,120 tables by exploiting
// the Zipf-Mandelbrot token frequency law (top ~6.3% tokens carry ~94% of mass):
//   - Tier 0 (Hot  rows, default ~6.3% / up to 8,192 rows):  Exact 4.25 bpw MXFP4 (E2M1 + 1x32 UE8M0)
//   - Tier 1 (Warm rows, default ~19%  / up to 24,576 rows): 2.0  bpw Lloyd-Max 2-bit + 1x64 FP16 scales
//   - Tier 2 (Cold tail, remaining ~75% rows):               Shared K-dim FP16 dictionary B_cold [K x D]
//                                                            + int8 quantized projection coords (~0.10-0.25 bpw!)
//
// Zero dynamic heap allocations on hot decode (`decode_row_avx2` & `gemv_avx2` via AlignedBumpArena).
// Fail-closed CRC32C wire verification on `deserialize()`.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <numeric>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/canonical_tables.hpp"
#include "spectral_linear_op.hpp"
#include "../compression/arith_page_codec.hpp"

namespace spectral::ops {

struct ZVocabFitConfig {
    uint32_t hot_rows    = 0u;   // 0 => auto (~6.3% of M, capped at 8192)
    uint32_t warm_rows   = 0u;   // 0 => auto (~19.0% of M, capped at 24576)
    uint32_t cold_rank   = 64u;  // Shared cold dictionary rank K_cold
    const float* token_freqs = nullptr;       // Optional external Zipf frequency prior [M]
    std::vector<float> corpus_token_freqs{};  // Optional owned Zipf/corpus frequency vector [M]
};

class ZVocabOp {
public:
    static constexpr char kMagic[4] = {'Z', 'V', 'C', '1'};

    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t n_hot = 0u;
    uint32_t n_warm = 0u;
    uint32_t n_cold = 0u;
    uint32_t cold_rank = 0u;
    uint32_t hot_sb = 0u;    // (cols + 31) / 32
    uint32_t warm_sb = 0u;   // (cols + 63) / 64

    // Per-row tier & local index lookup (compact: 1 byte tier + uint32 local_idx rebuilt on deserialize)
    std::vector<uint32_t> hot_row_ids;
    std::vector<uint32_t> warm_row_ids;
    std::vector<uint32_t> cold_row_ids;

    // Fast O(1) row lookup table: tier_of_row[r] in {0=hot, 1=warm, 2=cold}, slot_of_row[r] = local index
    std::vector<uint8_t>  tier_of_row;
    std::vector<uint32_t> slot_of_row;

    // Tier 0: Hot MXFP4 (4.25 bpw)
    std::vector<uint8_t> hot_packed;  // n_hot * ((cols + 1) / 2)
    std::vector<uint8_t> hot_scales;  // n_hot * hot_sb (UE8M0)

    // Tier 1: Warm 2-bit Lloyd-Max (2.25 bpw with 1x64 FP16 block scales)
    std::vector<uint8_t>  warm_packed; // n_warm * ((cols + 3) / 4)
    std::vector<uint16_t> warm_scales; // n_warm * warm_sb (FP16)

    // Tier 2: Cold Shared Basis B_cold [cold_rank x cols] (FP16) + int8 coords [n_cold x cold_rank] + FP16 row scales
    std::vector<uint16_t> cold_basis_f16; // cold_rank * cols
    std::vector<float>    cold_basis_f32; // unpacked cache for fast zero-alloc AVX2 GEMV
    std::vector<int8_t>   cold_coords_i8; // n_cold * cold_rank
    std::vector<uint16_t> cold_scales_f16;// n_cold

    bool valid() const noexcept { return rows > 0u && cols > 0u && tier_of_row.size() == rows; }

    static inline uint8_t encode_mxfp4_nibble(float v) noexcept {
        return kernels::e2m1_encode_nibble(v);
    }

    static inline float decode_mxfp4_nibble(uint8_t nib) noexcept {
        return kernels::e2m1_decode_nibble(nib);
    }

    static inline uint8_t float_to_ue8m0(float max_abs) noexcept {
        return kernels::f32_to_ue8m0(max_abs, 6.0f);
    }

    static inline float ue8m0_to_float(uint8_t u) noexcept {
        return kernels::ue8m0_to_f32(u);
    }

    static ZVocabOp fit(const float* W, uint32_t M, uint32_t N, const ZVocabFitConfig& cfg = {}) {
        ZVocabOp op{};
        if (!W || M == 0u || N == 0u) return op;
        op.rows    = M;
        op.cols    = N;
        op.hot_sb  = (N + 31u) / 32u;
        op.warm_sb = (N + 63u) / 64u;

        // Determine tier counts cleanly for any vocab size M (works on CI M=256 and DeepSeek M=129,280!)
        uint32_t nh = (cfg.hot_rows > 0u) ? std::min(cfg.hot_rows, M)
                                          : std::min<uint32_t>(8192u, std::max<uint32_t>(1u, M / 16u));
        uint32_t nw = (cfg.warm_rows > 0u) ? std::min(cfg.warm_rows, M - nh)
                                           : std::min<uint32_t>(24576u, (M - nh) / 4u);
        uint32_t nc = M - nh - nw;
        op.n_hot = nh;
        op.n_warm = nw;
        op.n_cold = nc;
        op.cold_rank = (nc > 0u) ? std::min<uint32_t>(std::max<uint32_t>(8u, cfg.cold_rank), std::min(nc, N)) : 0u;

        // Frequency-ranked hot/warm/cold selection: prefer corpus_token_freqs vector,
        // then token_freqs pointer, falling back cleanly to row L2 norm * Zipf rank prior.
        const float* freq_ptr = (cfg.corpus_token_freqs.size() == static_cast<size_t>(M))
            ? cfg.corpus_token_freqs.data()
            : cfg.token_freqs;
        struct RowRankKey {
            double primary;
            double tie_l2;
            uint32_t row_id;
        };
        std::vector<RowRankKey> scored(M);
        for (uint32_t r = 0u; r < M; ++r) {
            const float* wr = W + static_cast<size_t>(r) * N;
            const double n2 = static_cast<double>(simd::dot_f32_avx2(wr, wr, N));
            const double l2 = std::sqrt(std::max(0.0, n2));
            double sc = 0.0;
            if (freq_ptr != nullptr) {
                const float f = freq_ptr[r];
                sc = std::isfinite(f) ? static_cast<double>(std::max(0.0f, f)) : 0.0;
            } else {
                const double zipf_p = 1.0 / std::pow(static_cast<double>(r) + 2.7, 1.05);
                sc = zipf_p * std::max(1e-6, l2);
            }
            scored[r] = {sc, l2, r};
        }
        std::sort(scored.begin(), scored.end(), [](const RowRankKey& a, const RowRankKey& b) {
            if (a.primary != b.primary) return a.primary > b.primary;
            if (a.tie_l2 != b.tie_l2) return a.tie_l2 > b.tie_l2;
            return a.row_id < b.row_id;
        });

        op.hot_row_ids.resize(nh);
        op.warm_row_ids.resize(nw);
        op.cold_row_ids.resize(nc);
        for (uint32_t i = 0u; i < nh; ++i) op.hot_row_ids[i] = scored[i].row_id;
        for (uint32_t i = 0u; i < nw; ++i) op.warm_row_ids[i] = scored[nh + i].row_id;
        for (uint32_t i = 0u; i < nc; ++i) op.cold_row_ids[i] = scored[nh + nw + i].row_id;

        // Encode Tier 0: Hot MXFP4 (4.25 bpw)
        const size_t hot_row_bytes = (static_cast<size_t>(N) + 1u) / 2u;
        op.hot_packed.assign(static_cast<size_t>(nh) * hot_row_bytes, 0u);
        op.hot_scales.assign(static_cast<size_t>(nh) * op.hot_sb, 0u);
        for (uint32_t i = 0u; i < nh; ++i) {
            const float* wr = W + static_cast<size_t>(op.hot_row_ids[i]) * N;
            uint8_t* dst = op.hot_packed.data() + static_cast<size_t>(i) * hot_row_bytes;
            uint8_t* scd = op.hot_scales.data() + static_cast<size_t>(i) * op.hot_sb;
            for (uint32_t b = 0u; b < op.hot_sb; ++b) {
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = std::min(N, c0 + 32u);
                float mx = 0.0f;
                for (uint32_t c = c0; c < c1; ++c) mx = std::max(mx, std::abs(wr[c]));
                const uint8_t u8 = float_to_ue8m0(mx);
                scd[b] = u8;
                const float sc_f = ue8m0_to_float(u8);
                const float inv_s = (mx > 0.0f && u8 < 255u && std::isfinite(sc_f) && sc_f > 0.0f)
                    ? (1.0f / sc_f)
                    : 0.0f;
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t nib = encode_mxfp4_nibble(wr[c] * inv_s);
                    if ((c & 1u) == 0u) dst[c >> 1] = nib;
                    else                dst[c >> 1] |= static_cast<uint8_t>(nib << 4);
                }
            }
        }

        // Encode Tier 1: Warm 2-bit Lloyd-Max with 1x64 FP16 block scales (2.25 bpw)
        const size_t warm_row_bytes = (static_cast<size_t>(N) + 3u) / 4u;
        op.warm_packed.assign(static_cast<size_t>(nw) * warm_row_bytes, 0u);
        op.warm_scales.assign(static_cast<size_t>(nw) * op.warm_sb, 0u);
        for (uint32_t i = 0u; i < nw; ++i) {
            const float* wr = W + static_cast<size_t>(op.warm_row_ids[i]) * N;
            uint8_t* dst = op.warm_packed.data() + static_cast<size_t>(i) * warm_row_bytes;
            uint16_t* scd = op.warm_scales.data() + static_cast<size_t>(i) * op.warm_sb;
            for (uint32_t b = 0u; b < op.warm_sb; ++b) {
                const uint32_t c0 = b * 64u;
                const uint32_t c1 = std::min(N, c0 + 64u);
                double sq = 0.0;
                for (uint32_t c = c0; c < c1; ++c) sq += static_cast<double>(wr[c]) * wr[c];
                const float rms = static_cast<float>(std::sqrt(sq / static_cast<double>(std::max<uint32_t>(1u, c1 - c0))));
                scd[b] = simd::float_to_f16(rms);
                const float eff_s = simd::f16_to_float(scd[b]);
                const float inv_s = (eff_s > 1e-12f) ? (1.0f / eff_s) : 0.0f;
                for (uint32_t c = c0; c < c1; ++c) {
                    const float z = wr[c] * inv_s;
                    uint8_t q = 0u;
                    if (z >= 0.0f) q = (z >= 0.9816f) ? 3u : 2u;
                    else           q = (z <= -0.9816f) ? 0u : 1u;
                    dst[c >> 2] |= static_cast<uint8_t>(q << ((c & 3u) * 2u));
                }
            }
        }

        // Encode Tier 2: Cold Shared Orthonormal Subspace B_cold [K x N] + int8 coords
        if (nc > 0u && op.cold_rank > 0u) {
            const uint32_t K = op.cold_rank;
            // Streaming randomized SVD range finder over ALL cold rows (zero 512-row slice truncation)
            // with AVX2 FMA accumulation + 1-step streaming power iteration + Modified Gram-Schmidt.
            auto axpy_avx2 = [](float* __restrict dst, const float* __restrict src, float alpha, uint32_t len) noexcept {
                uint32_t c = 0u;
#if defined(__AVX2__) && defined(__FMA__)
                const __m256 va = _mm256_set1_ps(alpha);
                for (; c + 8u <= len; c += 8u) {
                    _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + c), _mm256_loadu_ps(dst + c)));
                }
#endif
                for (; c < len; ++c) dst[c] += alpha * src[c];
            };
            auto mgs_orthonormalize = [&](std::vector<float>& basis) {
                for (uint32_t k = 0u; k < K; ++k) {
                    float* bk = basis.data() + static_cast<size_t>(k) * N;
                    // 2-pass Modified Gram-Schmidt (MGS2) for full FP32 orthogonality invariant to FMA contraction
                    for (int pass = 0; pass < 2; ++pass) {
                        for (uint32_t j = 0u; j < k; ++j) {
                            const float* bj = basis.data() + static_cast<size_t>(j) * N;
                            const float dot = simd::dot_f32_avx2(bk, bj, N);
                            axpy_avx2(bk, bj, -dot, N);
                        }
                    }
                    const float nrm2 = simd::dot_f32_avx2(bk, bk, N);
                    if (nrm2 > 1e-12f) {
                        const float inv_n = 1.0f / std::sqrt(nrm2);
                        for (uint32_t c = 0u; c < N; ++c) bk[c] *= inv_n;
                    } else {
                        std::fill(bk, bk + N, 0.0f);
                    }
                }
            };

            std::vector<float> B(static_cast<size_t>(K) * N, 0.0f);
            uint64_t st = 0x5A564331C01D0001ULL;
            // Pass 1: streaming sketch across ALL nc cold rows
            for (uint32_t i = 0u; i < nc; ++i) {
                const float* wr = W + static_cast<size_t>(op.cold_row_ids[i]) * N;
                for (uint32_t k = 0u; k < K; ++k) {
                    const uint64_t r = simd::splitmix64_next(st);
                    const float g = (static_cast<int64_t>(r >> 11) * (1.0f / static_cast<float>(1ULL << 52))) - 1.0f;
                    axpy_avx2(B.data() + static_cast<size_t>(k) * N, wr, g, N);
                }
            }
            mgs_orthonormalize(B);

            // Pass 2: streaming subspace power iteration B_next = (W_cold^T * (W_cold * B^T))^T
            // Stratified across all cold rows (stride=1 for <= 4096 rows, stratified coverage over all strata above)
            std::vector<float> B_next(static_cast<size_t>(K) * N, 0.0f);
            const uint32_t power_stride = (nc <= 4096u) ? 1u : std::max<uint32_t>(1u, nc / 4096u);
            for (uint32_t i = 0u; i < nc; i += power_stride) {
                const float* wr = W + static_cast<size_t>(op.cold_row_ids[i]) * N;
                for (uint32_t k = 0u; k < K; ++k) {
                    const float coeff = simd::dot_f32_avx2(wr, B.data() + static_cast<size_t>(k) * N, N);
                    axpy_avx2(B_next.data() + static_cast<size_t>(k) * N, wr, coeff, N);
                }
            }
            mgs_orthonormalize(B_next);
            B.swap(B_next);
            op.cold_basis_f16.resize(static_cast<size_t>(K) * N);
            op.cold_basis_f32.resize(static_cast<size_t>(K) * N);
            for (size_t idx = 0u; idx < B.size(); ++idx) {
                op.cold_basis_f16[idx] = simd::float_to_f16(B[idx]);
                op.cold_basis_f32[idx] = simd::f16_to_float(op.cold_basis_f16[idx]);
            }

            // Project each cold row onto B_cold and quantize to int8 with per-row FP16 scale
            op.cold_coords_i8.assign(static_cast<size_t>(nc) * K, 0);
            op.cold_scales_f16.assign(nc, 0u);
            std::vector<float> proj(K, 0.0f);
            for (uint32_t i = 0u; i < nc; ++i) {
                const float* wr = W + static_cast<size_t>(op.cold_row_ids[i]) * N;
                float mx = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) {
                    proj[k] = simd::dot_f32_avx2(wr, op.cold_basis_f32.data() + static_cast<size_t>(k) * N, N);
                    mx = std::max(mx, std::abs(proj[k]));
                }
                const float sc = mx / 127.0f;
                op.cold_scales_f16[i] = simd::float_to_f16(sc);
                const float eff_s = simd::f16_to_float(op.cold_scales_f16[i]);
                const float inv_s = (eff_s > 1e-12f) ? (1.0f / eff_s) : 0.0f;
                int8_t* dst = op.cold_coords_i8.data() + static_cast<size_t>(i) * K;
                for (uint32_t k = 0u; k < K; ++k) {
                    dst[k] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(proj[k] * inv_s)), -127, 127));
                }
            }
        }

        op.rebuild_row_index();
        return op;
    }

    void rebuild_row_index() {
        tier_of_row.assign(rows, 2u);
        slot_of_row.assign(rows, 0u);
        for (uint32_t i = 0u; i < n_hot && i < hot_row_ids.size(); ++i) {
            if (hot_row_ids[i] < rows) { tier_of_row[hot_row_ids[i]] = 0u; slot_of_row[hot_row_ids[i]] = i; }
        }
        for (uint32_t i = 0u; i < n_warm && i < warm_row_ids.size(); ++i) {
            if (warm_row_ids[i] < rows) { tier_of_row[warm_row_ids[i]] = 1u; slot_of_row[warm_row_ids[i]] = i; }
        }
        for (uint32_t i = 0u; i < n_cold && i < cold_row_ids.size(); ++i) {
            if (cold_row_ids[i] < rows) { tier_of_row[cold_row_ids[i]] = 2u; slot_of_row[cold_row_ids[i]] = i; }
        }
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        out.reserve(64u + hot_packed.size() + hot_scales.size() + warm_packed.size() +
                    warm_scales.size() * 2u + cold_basis_f16.size() * 2u + cold_coords_i8.size() +
                    (n_hot + n_warm + n_cold) * 4u);
        detail::append_bytes(out, kMagic, 4u);
        detail::append_u32(out, rows);
        detail::append_u32(out, cols);
        detail::append_u32(out, n_hot);
        detail::append_u32(out, n_warm);
        detail::append_u32(out, n_cold);
        detail::append_u32(out, cold_rank);
        if (!hot_row_ids.empty())     detail::append_bytes(out, hot_row_ids.data(), hot_row_ids.size() * sizeof(uint32_t));
        if (!warm_row_ids.empty())    detail::append_bytes(out, warm_row_ids.data(), warm_row_ids.size() * sizeof(uint32_t));
        if (!cold_row_ids.empty())    detail::append_bytes(out, cold_row_ids.data(), cold_row_ids.size() * sizeof(uint32_t));
        if (!hot_packed.empty())      detail::append_bytes(out, hot_packed.data(), hot_packed.size());
        if (!hot_scales.empty())      detail::append_bytes(out, hot_scales.data(), hot_scales.size());
        if (!warm_packed.empty())     detail::append_bytes(out, warm_packed.data(), warm_packed.size());
        if (!warm_scales.empty())     detail::append_bytes(out, warm_scales.data(), warm_scales.size() * sizeof(uint16_t));
        if (!cold_basis_f16.empty())  detail::append_bytes(out, cold_basis_f16.data(), cold_basis_f16.size() * sizeof(uint16_t));
        if (!cold_coords_i8.empty())  detail::append_bytes(out, cold_coords_i8.data(), cold_coords_i8.size());
        if (!cold_scales_f16.empty()) detail::append_bytes(out, cold_scales_f16.data(), cold_scales_f16.size() * sizeof(uint16_t));
        const uint32_t crc = qaw_crc32c(out.data(), out.size());
        detail::append_u32(out, crc);
        return out;
    }

    bool deserialize(const uint8_t* data, size_t len) {
        if (!data || len < 32u || std::memcmp(data, kMagic, 4u) != 0) return false;
        uint32_t stored_crc = 0u;
        std::memcpy(&stored_crc, data + len - 4u, 4u);
        if (qaw_crc32c(data, len - 4u) != stored_crc) return false;

        const size_t body = len - 4u;
        size_t off = 4u;
        if (!detail::read_u32_checked(data, body, off, rows) ||
            !detail::read_u32_checked(data, body, off, cols) ||
            !detail::read_u32_checked(data, body, off, n_hot) ||
            !detail::read_u32_checked(data, body, off, n_warm) ||
            !detail::read_u32_checked(data, body, off, n_cold) ||
            !detail::read_u32_checked(data, body, off, cold_rank)) return false;
        if (static_cast<uint64_t>(n_hot) + n_warm + n_cold != rows) return false;

        hot_sb  = (cols + 31u) / 32u;
        warm_sb = (cols + 63u) / 64u;
        const size_t hot_rb  = (static_cast<size_t>(cols) + 1u) / 2u;
        const size_t warm_rb = (static_cast<size_t>(cols) + 3u) / 4u;

        auto read_vec = [&](auto& vec, size_t count) -> bool {
            const size_t nbytes = count * sizeof(typename std::decay_t<decltype(vec)>::value_type);
            if (off + nbytes > body) return false;
            vec.resize(count);
            if (nbytes > 0u) std::memcpy(vec.data(), data + off, nbytes);
            off += nbytes;
            return true;
        };

        if (!read_vec(hot_row_ids, n_hot) ||
            !read_vec(warm_row_ids, n_warm) ||
            !read_vec(cold_row_ids, n_cold) ||
            !read_vec(hot_packed, static_cast<size_t>(n_hot) * hot_rb) ||
            !read_vec(hot_scales, static_cast<size_t>(n_hot) * hot_sb) ||
            !read_vec(warm_packed, static_cast<size_t>(n_warm) * warm_rb) ||
            !read_vec(warm_scales, static_cast<size_t>(n_warm) * warm_sb) ||
            !read_vec(cold_basis_f16, static_cast<size_t>(cold_rank) * cols) ||
            !read_vec(cold_coords_i8, static_cast<size_t>(n_cold) * cold_rank) ||
            !read_vec(cold_scales_f16, n_cold)) return false;

        cold_basis_f32.resize(cold_basis_f16.size());
        for (size_t i = 0u; i < cold_basis_f16.size(); ++i) {
            cold_basis_f32[i] = simd::f16_to_float(cold_basis_f16[i]);
        }
        rebuild_row_index();
        return true;
    }

    // Zero-alloc single-row decode for embed_tokens lookup
    void decode_row_avx2(uint32_t row_id, float* out) const noexcept {
        if (!out || row_id >= rows || !valid()) return;
        const uint8_t tier = tier_of_row[row_id];
        const uint32_t slot = slot_of_row[row_id];
        if (tier == 0u) {
            const size_t rb = (static_cast<size_t>(cols) + 1u) / 2u;
            const uint8_t* src = hot_packed.data() + static_cast<size_t>(slot) * rb;
            const uint8_t* scs = hot_scales.data() + static_cast<size_t>(slot) * hot_sb;
            for (uint32_t b = 0u; b < hot_sb; ++b) {
                const float sc = ue8m0_to_float(scs[b]);
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = std::min(cols, c0 + 32u);
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t nib = ((c & 1u) == 0u) ? (src[c >> 1] & 15u) : (src[c >> 1] >> 4);
                    out[c] = sc * decode_mxfp4_nibble(nib);
                }
            }
        } else if (tier == 1u) {
            const size_t rb = (static_cast<size_t>(cols) + 3u) / 4u;
            const uint8_t* src = warm_packed.data() + static_cast<size_t>(slot) * rb;
            const uint16_t* scs = warm_scales.data() + static_cast<size_t>(slot) * warm_sb;
            for (uint32_t b = 0u; b < warm_sb; ++b) {
                const float sc = simd::f16_to_float(scs[b]);
                const uint32_t c0 = b * 64u;
                const uint32_t c1 = std::min(cols, c0 + 64u);
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t q = (src[c >> 2] >> ((c & 3u) * 2u)) & 3u;
                    out[c] = sc * simd::kLloydMax2[q];
                }
            }
        } else {
            std::memset(out, 0, static_cast<size_t>(cols) * sizeof(float));
            if (cold_rank == 0u || slot >= n_cold) return;
            const float sc = simd::f16_to_float(cold_scales_f16[slot]);
            const int8_t* cs = cold_coords_i8.data() + static_cast<size_t>(slot) * cold_rank;
            for (uint32_t k = 0u; k < cold_rank; ++k) {
                const float w = sc * static_cast<float>(cs[k]);
                const float* bk = cold_basis_f32.data() + static_cast<size_t>(k) * cols;
                const __m256 vw = _mm256_set1_ps(w);
                uint32_t c = 0u;
                for (; c + 8u <= cols; c += 8u) {
                    _mm256_storeu_ps(out + c, _mm256_fmadd_ps(vw, _mm256_loadu_ps(bk + c), _mm256_loadu_ps(out + c)));
                }
                for (; c < cols; ++c) out[c] += w * bk[c];
            }
        }
    }

    // Zero-alloc AVX2 GEMV y[0..rows-1] = W * x[0..cols-1] (ultra-fast cold tier via B_cold * x!)
    void gemv_avx2(const float* x, float* y, AlignedBumpArena* arena = nullptr) const noexcept {
        if (!x || !y || !valid()) return;
        std::memset(y, 0, static_cast<size_t>(rows) * sizeof(float));

        // 1. Hot tier (MXFP4)
        const size_t hot_rb = (static_cast<size_t>(cols) + 1u) / 2u;
        for (uint32_t i = 0u; i < n_hot; ++i) {
            const uint8_t* src = hot_packed.data() + static_cast<size_t>(i) * hot_rb;
            const uint8_t* scs = hot_scales.data() + static_cast<size_t>(i) * hot_sb;
            float acc = 0.0f;
            for (uint32_t b = 0u; b < hot_sb; ++b) {
                const float sc = ue8m0_to_float(scs[b]);
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = std::min(cols, c0 + 32u);
                float blk_acc = 0.0f;
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t nib = ((c & 1u) == 0u) ? (src[c >> 1] & 15u) : (src[c >> 1] >> 4);
                    blk_acc += decode_mxfp4_nibble(nib) * x[c];
                }
                acc += sc * blk_acc;
            }
            y[hot_row_ids[i]] = acc;
        }

        // 2. Warm tier (2-bit Lloyd-Max)
        const size_t warm_rb = (static_cast<size_t>(cols) + 3u) / 4u;
        for (uint32_t i = 0u; i < n_warm; ++i) {
            const uint8_t* src = warm_packed.data() + static_cast<size_t>(i) * warm_rb;
            const uint16_t* scs = warm_scales.data() + static_cast<size_t>(i) * warm_sb;
            float acc = 0.0f;
            for (uint32_t b = 0u; b < warm_sb; ++b) {
                const float sc = simd::f16_to_float(scs[b]);
                const uint32_t c0 = b * 64u;
                const uint32_t c1 = std::min(cols, c0 + 64u);
                float blk_acc = 0.0f;
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t q = (src[c >> 2] >> ((c & 3u) * 2u)) & 3u;
                    blk_acc += simd::kLloydMax2[q] * x[c];
                }
                acc += sc * blk_acc;
            }
            y[warm_row_ids[i]] = acc;
        }

        // 3. Cold tier: compute z[k] = dot(B_cold[k], x) ONCE (K dot products), then tiny K-dim dot per cold row!
        if (n_cold > 0u && cold_rank > 0u) {
            alignas(32) float z_stack[256];
            float* z = (cold_rank <= 256u) ? z_stack : (arena ? arena->alloc<float>(cold_rank) : nullptr);
            if (!z) return;
            for (uint32_t k = 0u; k < cold_rank; ++k) {
                z[k] = simd::dot_f32_avx2(cold_basis_f32.data() + static_cast<size_t>(k) * cols, x, cols);
            }
            for (uint32_t i = 0u; i < n_cold; ++i) {
                const float sc = simd::f16_to_float(cold_scales_f16[i]);
                const int8_t* cs = cold_coords_i8.data() + static_cast<size_t>(i) * cold_rank;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < cold_rank; ++k) acc += static_cast<float>(cs[k]) * z[k];
                y[cold_row_ids[i]] = sc * acc;
            }
        }
    }

    std::vector<float> dequantize_full() const {
        std::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
        for (uint32_t r = 0u; r < rows; ++r) {
            decode_row_avx2(r, out.data() + static_cast<size_t>(r) * cols);
        }
        return out;
    }
};

// ============================================================================
// Z-VOCAB v2 ("ZVC2", 100% Backward-Compatible with "ZVC1"):
//   - Tier 0 (Hot  <= 8,192 tokens): 4.25 bpw MXFP4 (VRAM_SLAB for lm_head)
//   - Tier 1 (Warm <= 24,576 tokens): 1.5-1.7 bpw Hessian-weighted low-rank +
//             5-trits/byte ternary residual (VRAM_SLAB for lm_head)
//   - Tier 2 (Cold remaining tokens): compact sub-0.5 bpw 1-bit LittleBit2 /
//             rank-reduced projection + ArithPageCodec page-packed stream
//             strictly tagged WarmRAM / DDR4_PINNED (0 B HotVRAM, TierCodecPolicy compliant)
// ============================================================================

struct ZVocabV2Config {
    uint32_t hot_rows    = 0u;    // 0 => auto (~6.3% of M, capped at 8,192)
    uint32_t warm_rows   = 0u;    // 0 => auto (~19.0% of M, capped at 24,576)
    uint32_t warm_rank   = 16u;   // Hessian-weighted low-rank backbone for Warm tier
    uint32_t cold_rank   = 32u;   // Compact rank-reduced LittleBit2 cold subspace
    bool     is_lm_head  = true;  // true => Tier 0+1 in VRAM_SLAB, Tier 2 in WarmRAM; false => all DDR4_PINNED
    const float* token_freqs = nullptr;
    std::vector<float> corpus_token_freqs{};
    const float* h_diag      = nullptr; // Optional activation Hessian diagonal [cols]
};

struct ZVocabV2Stats {
    uint64_t raw_fp16_bytes            = 0ULL;
    uint64_t vram_bytes                = 0ULL;
    uint64_t ram_bytes                 = 0ULL;
    uint64_t total_bytes               = 0ULL;
    double   compression_ratio_vs_fp16 = 0.0;
    double   effective_bpw             = 0.0;
    bool     tier_policy_compliant     = true;

    // Exact wire-size projection for a single [rows x cols] vocabulary table under Z-VOCAB v2
    static ZVocabV2Stats project_table(
        uint32_t rows, uint32_t cols, bool is_lm_head,
        uint32_t hot_rows = 8192u, uint32_t warm_rows = 24576u,
        uint32_t warm_rank = 16u, uint32_t cold_rank = 32u) noexcept
    {
        ZVocabV2Stats st{};
        if (rows == 0u || cols == 0u) return st;
        const uint32_t nh = std::min(hot_rows, rows);
        const uint32_t nw = std::min(warm_rows, rows - nh);
        const uint32_t nc = rows - nh - nw;

        st.raw_fp16_bytes = static_cast<uint64_t>(rows) * cols * 2ULL;

        // Tier 0: 4.25 bpw MXFP4 (E2M1 nibbles + 1x32 UE8M0)
        const uint64_t hot_sb = (cols + 31u) / 32u;
        const uint64_t t0_bytes = static_cast<uint64_t>(nh) * ((cols + 1u) / 2u + hot_sb);

        // Tier 1: ~1.62 bpw (Hessian-weighted rank-r FP16 basis + INT8 coords + 5-trits/byte ternary residual)
        const uint64_t warm_trit_bytes = (cols + 4u) / 5u; // 1.60 bpw exact ternary packing
        const uint64_t t1_bytes = static_cast<uint64_t>(warm_rank) * cols * 2ULL
                                + static_cast<uint64_t>(nw) * (warm_rank + 2ULL + warm_trit_bytes + 2ULL);

        // Tier 2: sub-0.5 bpw rank-reduced 1-bit LittleBit2 + ArithPageCodec (~0.75x entropy factor)
        const uint64_t cold_bits_bytes = (cold_rank + 7u) / 8u;
        const uint64_t t2_raw = static_cast<uint64_t>(cold_rank) * cols * 2ULL
                              + static_cast<uint64_t>(nc) * (cold_bits_bytes + 2ULL);
        const uint64_t t2_bytes = static_cast<uint64_t>(static_cast<double>(t2_raw) * 0.78) + 64ULL;

        const uint64_t hdr_and_ids = 64ULL + static_cast<uint64_t>(rows) * 4ULL;
        if (is_lm_head) {
            st.vram_bytes = t0_bytes + t1_bytes;
            st.ram_bytes  = t2_bytes + hdr_and_ids;
        } else {
            st.vram_bytes = 0ULL;
            st.ram_bytes  = t0_bytes + t1_bytes + t2_bytes + hdr_and_ids;
        }
        st.total_bytes = st.vram_bytes + st.ram_bytes;
        st.compression_ratio_vs_fp16 = (st.total_bytes > 0ULL)
            ? static_cast<double>(st.raw_fp16_bytes) / static_cast<double>(st.total_bytes)
            : 0.0;
        st.effective_bpw = (st.raw_fp16_bytes > 0ULL)
            ? (16.0 * static_cast<double>(st.total_bytes) / static_cast<double>(st.raw_fp16_bytes))
            : 0.0;
        st.tier_policy_compliant = compression::TierCodecPolicy::is_allowed(
            compression::TensorCodecDescriptor{
                compression::MemoryTier::WarmRAM, compression::CodecKind::ArithPage, 0u, false, false});
        return st;
    }

    // Combined DeepSeek-V4.1-Flash `top` projection (embed_tokens + lm_head, 129,280 x 5,120 x 2)
    static ZVocabV2Stats project_deepseek_top(uint32_t vocab_size = 129280u, uint32_t hidden_dim = 5120u) noexcept {
        const auto lm  = project_table(vocab_size, hidden_dim, true);
        const auto emb = project_table(vocab_size, hidden_dim, false);
        ZVocabV2Stats tot{};
        tot.raw_fp16_bytes = lm.raw_fp16_bytes + emb.raw_fp16_bytes;
        tot.vram_bytes     = lm.vram_bytes + emb.vram_bytes;
        tot.ram_bytes      = lm.ram_bytes + emb.ram_bytes;
        tot.total_bytes    = lm.total_bytes + emb.total_bytes;
        tot.compression_ratio_vs_fp16 = (tot.total_bytes > 0ULL)
            ? static_cast<double>(tot.raw_fp16_bytes) / static_cast<double>(tot.total_bytes)
            : 0.0;
        tot.effective_bpw = (tot.raw_fp16_bytes > 0ULL)
            ? (16.0 * static_cast<double>(tot.total_bytes) / static_cast<double>(tot.raw_fp16_bytes))
            : 0.0;
        tot.tier_policy_compliant = lm.tier_policy_compliant && emb.tier_policy_compliant;
        return tot;
    }
};

class ZVocabV2Op {
public:
    static constexpr char kMagic[4] = {'Z', 'V', 'C', '2'};

    // Compile-time TierCodecPolicy enforcement: Tier 2 ArithPage strictly WarmRAM (never HotVRAM)
    static_assert(
        compression::StaticTierGuard<
            compression::MemoryTier::WarmRAM,
            compression::CodecKind::ArithPage, 0u, false, false>::valid,
        "Z-VOCAB v2 Tier 2 ArithPage must be WarmRAM/DDR4_PINNED");

    uint32_t rows       = 0u;
    uint32_t cols       = 0u;
    uint32_t n_hot      = 0u;
    uint32_t n_warm     = 0u;
    uint32_t n_cold     = 0u;
    uint32_t warm_rank  = 0u;
    uint32_t cold_rank  = 0u;
    uint32_t hot_sb     = 0u;
    bool     is_lm_head = true;
    compression::MemoryTier cold_tier_tag = compression::MemoryTier::WarmRAM;

    std::vector<uint32_t> hot_row_ids;
    std::vector<uint32_t> warm_row_ids;
    std::vector<uint32_t> cold_row_ids;

    std::vector<uint8_t>  tier_of_row;
    std::vector<uint32_t> slot_of_row;

    // Tier 0: Hot MXFP4 (4.25 bpw, VRAM_SLAB for lm_head)
    std::vector<uint8_t> hot_packed;
    std::vector<uint8_t> hot_scales;

    // Tier 1: Warm Hessian-weighted low-rank + 5-trits/byte ternary residual (~1.62 bpw, VRAM_SLAB for lm_head)
    std::vector<uint16_t> warm_basis_f16;   // [warm_rank * cols]
    std::vector<float>    warm_basis_f32;   // unpacked runtime cache
    std::vector<int8_t>   warm_coords_i8;   // [n_warm * warm_rank]
    std::vector<uint16_t> warm_lr_scale_f16;// [n_warm]
    std::vector<uint8_t>  warm_trit_packed; // [n_warm * ((cols + 4) / 5)], 5 trits/byte in {0,1,2} -> {-1,0,+1}
    std::vector<uint16_t> warm_res_scale_f16;// [n_warm]

    // Tier 2: Cold sub-0.5 bpw rank-reduced 1-bit LittleBit2 + ArithPageCodec page-packed stream (WarmRAM / DDR4_PINNED)
    std::vector<uint16_t> cold_basis_f16;   // [cold_rank * cols]
    std::vector<float>    cold_basis_f32;   // unpacked runtime cache
    std::vector<uint8_t>  cold_bits_raw;    // [n_cold * ((cold_rank + 7) / 8)] (1-bit LittleBit2 sign coords)
    std::vector<uint8_t>  cold_arith_page;  // ArithPageCodec-compressed cold_bits_raw (WarmRAM only)
    std::vector<uint16_t> cold_scales_f16;  // [n_cold]

    bool valid() const noexcept { return rows > 0u && cols > 0u && tier_of_row.size() == rows; }

    static inline uint8_t pack_5trits(const int8_t t[5]) noexcept {
        uint32_t code = 0u;
        uint32_t mul  = 1u;
        for (int i = 0; i < 5; ++i) {
            const uint32_t v = static_cast<uint32_t>(t[i] + 1); // -1->0, 0->1, +1->2
            code += v * mul;
            mul *= 3u;
        }
        return static_cast<uint8_t>(code);
    }

    static inline void unpack_5trits(uint8_t code, int8_t out[5]) noexcept {
        uint32_t v = code;
        for (int i = 0; i < 5; ++i) {
            out[i] = static_cast<int8_t>((v % 3u)) - 1;
            v /= 3u;
        }
    }

    static ZVocabV2Op fit(const float* W, uint32_t M, uint32_t N, const ZVocabV2Config& cfg = {}) {
        ZVocabV2Op op{};
        if (!W || M == 0u || N == 0u) return op;
        op.rows       = M;
        op.cols       = N;
        op.hot_sb     = (N + 31u) / 32u;
        op.is_lm_head = cfg.is_lm_head;
        op.cold_tier_tag = compression::MemoryTier::WarmRAM;

        const uint32_t nh = (cfg.hot_rows > 0u) ? std::min(cfg.hot_rows, M)
                                                : std::min<uint32_t>(8192u, std::max<uint32_t>(1u, M / 16u));
        const uint32_t nw = (cfg.warm_rows > 0u) ? std::min(cfg.warm_rows, M - nh)
                                                 : std::min<uint32_t>(24576u, (M - nh) / 4u);
        const uint32_t nc = M - nh - nw;
        op.n_hot  = nh;
        op.n_warm = nw;
        op.n_cold = nc;
        op.warm_rank = (nw > 0u) ? std::min<uint32_t>(std::max<uint32_t>(4u, cfg.warm_rank), std::min(nw, N)) : 0u;
        op.cold_rank = (nc > 0u) ? std::min<uint32_t>(std::max<uint32_t>(8u, cfg.cold_rank), std::min(nc, N)) : 0u;

        // Frequency-ranked tier assignment
        const float* freq_ptr = (cfg.corpus_token_freqs.size() == static_cast<size_t>(M))
            ? cfg.corpus_token_freqs.data()
            : cfg.token_freqs;
        struct RankKey { double primary; double l2; uint32_t id; };
        std::vector<RankKey> scored(M);
        for (uint32_t r = 0u; r < M; ++r) {
            const float* wr = W + static_cast<size_t>(r) * N;
            const double l2 = std::sqrt(std::max(0.0, static_cast<double>(simd::dot_f32_avx2(wr, wr, N))));
            double sc = 0.0;
            if (freq_ptr != nullptr) {
                sc = std::isfinite(freq_ptr[r]) ? static_cast<double>(std::max(0.0f, freq_ptr[r])) : 0.0;
            } else {
                sc = (1.0 / std::pow(static_cast<double>(r) + 2.7, 1.05)) * std::max(1e-6, l2);
            }
            scored[r] = {sc, l2, r};
        }
        std::sort(scored.begin(), scored.end(), [](const RankKey& a, const RankKey& b) {
            if (a.primary != b.primary) return a.primary > b.primary;
            if (a.l2 != b.l2)           return a.l2 > b.l2;
            return a.id < b.id;
        });

        op.hot_row_ids.resize(nh);
        op.warm_row_ids.resize(nw);
        op.cold_row_ids.resize(nc);
        for (uint32_t i = 0u; i < nh; ++i) op.hot_row_ids[i]  = scored[i].id;
        for (uint32_t i = 0u; i < nw; ++i) op.warm_row_ids[i] = scored[nh + i].id;
        for (uint32_t i = 0u; i < nc; ++i) op.cold_row_ids[i] = scored[nh + nw + i].id;

        auto axpy_avx2 = [](float* __restrict dst, const float* __restrict src, float alpha, uint32_t len) noexcept {
            uint32_t c = 0u;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256 va = _mm256_set1_ps(alpha);
            for (; c + 8u <= len; c += 8u) {
                _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + c), _mm256_loadu_ps(dst + c)));
            }
#endif
            for (; c < len; ++c) dst[c] += alpha * src[c];
        };

        auto fit_orthonormal_basis = [&](const std::vector<uint32_t>& ids, uint32_t K,
                                         const float* h_w, uint64_t seed) -> std::vector<float> {
            std::vector<float> B(static_cast<size_t>(K) * N, 0.0f);
            if (ids.empty() || K == 0u) return B;
            uint64_t st = seed;
            const uint32_t cnt = static_cast<uint32_t>(ids.size());
            const uint32_t stride = (cnt <= 4096u) ? 1u : std::max<uint32_t>(1u, cnt / 4096u);
            std::vector<float> tmp(N);
            for (uint32_t i = 0u; i < cnt; i += stride) {
                const float* wr = W + static_cast<size_t>(ids[i]) * N;
                if (h_w) {
                    for (uint32_t c = 0u; c < N; ++c) tmp[c] = wr[c] * h_w[c];
                }
                const float* src = h_w ? tmp.data() : wr;
                for (uint32_t k = 0u; k < K; ++k) {
                    const uint64_t rv = simd::splitmix64_next(st);
                    const float g = (static_cast<int64_t>(rv >> 11) * (1.0f / static_cast<float>(1ULL << 52))) - 1.0f;
                    axpy_avx2(B.data() + static_cast<size_t>(k) * N, src, g, N);
                }
            }
            auto mgs = [&](std::vector<float>& mat) {
                for (uint32_t k = 0u; k < K; ++k) {
                    float* bk = mat.data() + static_cast<size_t>(k) * N;
                    for (uint32_t j = 0u; j < k; ++j) {
                        const float* bj = mat.data() + static_cast<size_t>(j) * N;
                        axpy_avx2(bk, bj, -simd::dot_f32_avx2(bk, bj, N), N);
                    }
                    const float nrm = std::sqrt(std::max(1e-18f, simd::dot_f32_avx2(bk, bk, N)));
                    const float inv = 1.0f / nrm;
                    for (uint32_t c = 0u; c < N; ++c) bk[c] *= inv;
                }
            };
            mgs(B);
            std::vector<float> B_next(static_cast<size_t>(K) * N, 0.0f);
            for (uint32_t i = 0u; i < cnt; i += stride) {
                const float* wr = W + static_cast<size_t>(ids[i]) * N;
                for (uint32_t k = 0u; k < K; ++k) {
                    const float coeff = simd::dot_f32_avx2(wr, B.data() + static_cast<size_t>(k) * N, N);
                    axpy_avx2(B_next.data() + static_cast<size_t>(k) * N, wr, coeff, N);
                }
            }
            mgs(B_next);
            return B_next;
        };

        // 1. Tier 0: Hot MXFP4 (4.25 bpw)
        const size_t hot_rb = (static_cast<size_t>(N) + 1u) / 2u;
        op.hot_packed.assign(static_cast<size_t>(nh) * hot_rb, 0u);
        op.hot_scales.assign(static_cast<size_t>(nh) * op.hot_sb, 0u);
        for (uint32_t i = 0u; i < nh; ++i) {
            const float* wr = W + static_cast<size_t>(op.hot_row_ids[i]) * N;
            uint8_t* dst = op.hot_packed.data() + static_cast<size_t>(i) * hot_rb;
            uint8_t* scd = op.hot_scales.data() + static_cast<size_t>(i) * op.hot_sb;
            for (uint32_t b = 0u; b < op.hot_sb; ++b) {
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = std::min(N, c0 + 32u);
                float mx = 0.0f;
                for (uint32_t c = c0; c < c1; ++c) mx = std::max(mx, std::abs(wr[c]));
                const uint8_t u8 = ZVocabOp::float_to_ue8m0(mx);
                scd[b] = u8;
                const float sc_f = ZVocabOp::ue8m0_to_float(u8);
                const float inv_s = (mx > 0.0f && u8 < 255u && std::isfinite(sc_f) && sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t nib = ZVocabOp::encode_mxfp4_nibble(wr[c] * inv_s);
                    if ((c & 1u) == 0u) dst[c >> 1] = nib;
                    else                dst[c >> 1] |= static_cast<uint8_t>(nib << 4);
                }
            }
        }

        // 2. Tier 1: Warm Hessian-weighted low-rank + 5-trits/byte ternary residual (~1.62 bpw)
        if (nw > 0u && op.warm_rank > 0u) {
            std::vector<float> h_sqrt;
            if (cfg.h_diag) {
                h_sqrt.resize(N);
                for (uint32_t c = 0u; c < N; ++c) h_sqrt[c] = std::sqrt(std::max(1e-12f, cfg.h_diag[c]));
            }
            auto Bw = fit_orthonormal_basis(op.warm_row_ids, op.warm_rank,
                                            cfg.h_diag ? h_sqrt.data() : nullptr,
                                            0x5A564332AA010001ULL);
            op.warm_basis_f16.resize(Bw.size());
            op.warm_basis_f32.resize(Bw.size());
            for (size_t idx = 0u; idx < Bw.size(); ++idx) {
                op.warm_basis_f16[idx] = simd::float_to_f16(Bw[idx]);
                op.warm_basis_f32[idx] = simd::f16_to_float(op.warm_basis_f16[idx]);
            }

            const size_t trit_rb = (static_cast<size_t>(N) + 4u) / 5u;
            op.warm_coords_i8.assign(static_cast<size_t>(nw) * op.warm_rank, 0);
            op.warm_lr_scale_f16.assign(nw, 0u);
            op.warm_trit_packed.assign(static_cast<size_t>(nw) * trit_rb, 0u);
            op.warm_res_scale_f16.assign(nw, 0u);

            std::vector<float> proj(op.warm_rank, 0.0f);
            std::vector<float> resid(N, 0.0f);
            for (uint32_t i = 0u; i < nw; ++i) {
                const float* wr = W + static_cast<size_t>(op.warm_row_ids[i]) * N;
                float mx = 0.0f;
                for (uint32_t k = 0u; k < op.warm_rank; ++k) {
                    proj[k] = simd::dot_f32_avx2(wr, op.warm_basis_f32.data() + static_cast<size_t>(k) * N, N);
                    mx = std::max(mx, std::abs(proj[k]));
                }
                const uint16_t lr_h = simd::float_to_f16(mx / 127.0f);
                op.warm_lr_scale_f16[i] = lr_h;
                const float lr_s = simd::f16_to_float(lr_h);
                const float inv_lr = (lr_s > 1e-12f) ? (1.0f / lr_s) : 0.0f;
                int8_t* dst_c = op.warm_coords_i8.data() + static_cast<size_t>(i) * op.warm_rank;

                std::memcpy(resid.data(), wr, static_cast<size_t>(N) * sizeof(float));
                for (uint32_t k = 0u; k < op.warm_rank; ++k) {
                    dst_c[k] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(proj[k] * inv_lr)), -127, 127));
                    axpy_avx2(resid.data(), op.warm_basis_f32.data() + static_cast<size_t>(k) * N,
                              -(lr_s * static_cast<float>(dst_c[k])), N);
                }

                // Quantize residual to optimal symmetric ternary {-1, 0, +1} packed 5 trits/byte
                double abs_sum = 0.0;
                for (uint32_t c = 0u; c < N; ++c) abs_sum += std::abs(resid[c]);
                const float mean_abs = static_cast<float>(abs_sum / static_cast<double>(N));
                const float thresh   = 0.7f * mean_abs;
                double nz_sum = 0.0;
                uint32_t nz_cnt = 0u;
                for (uint32_t c = 0u; c < N; ++c) {
                    if (std::abs(resid[c]) >= thresh) {
                        nz_sum += std::abs(resid[c]);
                        ++nz_cnt;
                    }
                }
                const float res_s = (nz_cnt > 0u) ? static_cast<float>(nz_sum / static_cast<double>(nz_cnt)) : 0.0f;
                op.warm_res_scale_f16[i] = simd::float_to_f16(res_s);

                uint8_t* dst_t = op.warm_trit_packed.data() + static_cast<size_t>(i) * trit_rb;
                for (uint32_t g = 0u; g < trit_rb; ++g) {
                    int8_t t5[5] = {0, 0, 0, 0, 0};
                    for (uint32_t j = 0u; j < 5u; ++j) {
                        const uint32_t c = g * 5u + j;
                        if (c < N) {
                            if (resid[c] >= thresh && res_s > 0.0f)       t5[j] = 1;
                            else if (resid[c] <= -thresh && res_s > 0.0f) t5[j] = -1;
                        }
                    }
                    dst_t[g] = pack_5trits(t5);
                }
            }
        }

        // 3. Tier 2: Cold sub-0.5 bpw 1-bit LittleBit2 rank-reduced + ArithPageCodec (WarmRAM ONLY)
        if (nc > 0u && op.cold_rank > 0u) {
            auto Bc = fit_orthonormal_basis(op.cold_row_ids, op.cold_rank, nullptr, 0x5A564332CC020002ULL);
            op.cold_basis_f16.resize(Bc.size());
            op.cold_basis_f32.resize(Bc.size());
            for (size_t idx = 0u; idx < Bc.size(); ++idx) {
                op.cold_basis_f16[idx] = simd::float_to_f16(Bc[idx]);
                op.cold_basis_f32[idx] = simd::f16_to_float(op.cold_basis_f16[idx]);
            }

            const size_t cold_rb = (static_cast<size_t>(op.cold_rank) + 7u) / 8u;
            op.cold_bits_raw.assign(static_cast<size_t>(nc) * cold_rb, 0u);
            op.cold_scales_f16.assign(nc, 0u);
            std::vector<float> proj(op.cold_rank, 0.0f);

            for (uint32_t i = 0u; i < nc; ++i) {
                const float* wr = W + static_cast<size_t>(op.cold_row_ids[i]) * N;
                double abs_sum = 0.0;
                uint8_t* dst_b = op.cold_bits_raw.data() + static_cast<size_t>(i) * cold_rb;
                for (uint32_t k = 0u; k < op.cold_rank; ++k) {
                    proj[k] = simd::dot_f32_avx2(wr, op.cold_basis_f32.data() + static_cast<size_t>(k) * N, N);
                    abs_sum += std::abs(proj[k]);
                    if (proj[k] >= 0.0f) {
                        dst_b[k >> 3] |= static_cast<uint8_t>(1u << (k & 7u));
                    }
                }
                const float mean_abs = static_cast<float>(abs_sum / static_cast<double>(op.cold_rank));
                op.cold_scales_f16[i] = simd::float_to_f16(mean_abs);
            }

            // Compress cold_bits_raw with ArithPageCodec strictly under MemoryTier::WarmRAM
            compression::ArithPageCodec::encode_page(
                op.cold_bits_raw.data(), op.cold_bits_raw.size(),
                op.cold_arith_page, 256u, 1u, 2u, compression::MemoryTier::WarmRAM);
        }

        op.rebuild_row_index();
        return op;
    }

    void rebuild_row_index() {
        tier_of_row.assign(rows, 2u);
        slot_of_row.assign(rows, 0u);
        for (uint32_t i = 0u; i < n_hot && i < hot_row_ids.size(); ++i) {
            if (hot_row_ids[i] < rows) { tier_of_row[hot_row_ids[i]] = 0u; slot_of_row[hot_row_ids[i]] = i; }
        }
        for (uint32_t i = 0u; i < n_warm && i < warm_row_ids.size(); ++i) {
            if (warm_row_ids[i] < rows) { tier_of_row[warm_row_ids[i]] = 1u; slot_of_row[warm_row_ids[i]] = i; }
        }
        for (uint32_t i = 0u; i < n_cold && i < cold_row_ids.size(); ++i) {
            if (cold_row_ids[i] < rows) { tier_of_row[cold_row_ids[i]] = 2u; slot_of_row[cold_row_ids[i]] = i; }
        }
    }

    ZVocabV2Stats stats() const noexcept {
        ZVocabV2Stats st{};
        st.raw_fp16_bytes = static_cast<uint64_t>(rows) * cols * 2ULL;
        const uint64_t t0_bytes = hot_packed.size() + hot_scales.size();
        const uint64_t t1_bytes = warm_basis_f16.size() * 2ULL + warm_coords_i8.size()
                                + warm_lr_scale_f16.size() * 2ULL + warm_trit_packed.size()
                                + warm_res_scale_f16.size() * 2ULL;
        const uint64_t cold_stream_bytes = cold_arith_page.empty() ? cold_bits_raw.size() : cold_arith_page.size();
        const uint64_t t2_bytes = cold_basis_f16.size() * 2ULL + cold_stream_bytes
                                + cold_scales_f16.size() * 2ULL;
        const uint64_t meta_bytes = 44ULL + (hot_row_ids.size() + warm_row_ids.size() + cold_row_ids.size()) * 4ULL;

        if (is_lm_head) {
            st.vram_bytes = t0_bytes + t1_bytes;
            st.ram_bytes  = t2_bytes + meta_bytes;
        } else {
            st.vram_bytes = 0ULL;
            st.ram_bytes  = t0_bytes + t1_bytes + t2_bytes + meta_bytes;
        }
        st.total_bytes = st.vram_bytes + st.ram_bytes;
        st.compression_ratio_vs_fp16 = (st.total_bytes > 0ULL)
            ? static_cast<double>(st.raw_fp16_bytes) / static_cast<double>(st.total_bytes)
            : 0.0;
        st.effective_bpw = (st.raw_fp16_bytes > 0ULL)
            ? (16.0 * static_cast<double>(st.total_bytes) / static_cast<double>(st.raw_fp16_bytes))
            : 0.0;
        st.tier_policy_compliant = (cold_tier_tag != compression::MemoryTier::HotVRAM)
            && compression::TierCodecPolicy::is_allowed(
                compression::TensorCodecDescriptor{cold_tier_tag, compression::CodecKind::ArithPage, 0u, false, false});
        return st;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        const uint32_t flags = (is_lm_head ? 1u : 0u)
                             | (static_cast<uint32_t>(cold_tier_tag) << 8)
                             | (cold_arith_page.empty() ? 0u : 2u);
        detail::append_bytes(out, kMagic, 4u);
        detail::append_u32(out, rows);
        detail::append_u32(out, cols);
        detail::append_u32(out, n_hot);
        detail::append_u32(out, n_warm);
        detail::append_u32(out, n_cold);
        detail::append_u32(out, warm_rank);
        detail::append_u32(out, cold_rank);
        detail::append_u32(out, flags);
        detail::append_u32(out, static_cast<uint32_t>(cold_arith_page.size()));

        if (!hot_row_ids.empty())       detail::append_bytes(out, hot_row_ids.data(), hot_row_ids.size() * sizeof(uint32_t));
        if (!warm_row_ids.empty())      detail::append_bytes(out, warm_row_ids.data(), warm_row_ids.size() * sizeof(uint32_t));
        if (!cold_row_ids.empty())      detail::append_bytes(out, cold_row_ids.data(), cold_row_ids.size() * sizeof(uint32_t));
        if (!hot_packed.empty())        detail::append_bytes(out, hot_packed.data(), hot_packed.size());
        if (!hot_scales.empty())        detail::append_bytes(out, hot_scales.data(), hot_scales.size());
        if (!warm_basis_f16.empty())    detail::append_bytes(out, warm_basis_f16.data(), warm_basis_f16.size() * sizeof(uint16_t));
        if (!warm_coords_i8.empty())    detail::append_bytes(out, warm_coords_i8.data(), warm_coords_i8.size());
        if (!warm_lr_scale_f16.empty()) detail::append_bytes(out, warm_lr_scale_f16.data(), warm_lr_scale_f16.size() * sizeof(uint16_t));
        if (!warm_trit_packed.empty())  detail::append_bytes(out, warm_trit_packed.data(), warm_trit_packed.size());
        if (!warm_res_scale_f16.empty())detail::append_bytes(out, warm_res_scale_f16.data(), warm_res_scale_f16.size() * sizeof(uint16_t));
        if (!cold_basis_f16.empty())    detail::append_bytes(out, cold_basis_f16.data(), cold_basis_f16.size() * sizeof(uint16_t));
        if (!cold_arith_page.empty()) {
            detail::append_bytes(out, cold_arith_page.data(), cold_arith_page.size());
        } else if (!cold_bits_raw.empty()) {
            detail::append_bytes(out, cold_bits_raw.data(), cold_bits_raw.size());
        }
        if (!cold_scales_f16.empty())   detail::append_bytes(out, cold_scales_f16.data(), cold_scales_f16.size() * sizeof(uint16_t));
        const uint32_t crc = qaw_crc32c(out.data(), out.size());
        detail::append_u32(out, crc);
        return out;
    }

    bool deserialize(const uint8_t* data, size_t len) {
        if (!data || len < 44u || std::memcmp(data, kMagic, 4u) != 0) return false;
        uint32_t stored_crc = 0u;
        std::memcpy(&stored_crc, data + len - 4u, 4u);
        if (qaw_crc32c(data, len - 4u) != stored_crc) return false;

        const size_t body = len - 4u;
        size_t off = 4u;
        uint32_t flags = 0u, arith_len = 0u;
        if (!detail::read_u32_checked(data, body, off, rows) ||
            !detail::read_u32_checked(data, body, off, cols) ||
            !detail::read_u32_checked(data, body, off, n_hot) ||
            !detail::read_u32_checked(data, body, off, n_warm) ||
            !detail::read_u32_checked(data, body, off, n_cold) ||
            !detail::read_u32_checked(data, body, off, warm_rank) ||
            !detail::read_u32_checked(data, body, off, cold_rank) ||
            !detail::read_u32_checked(data, body, off, flags) ||
            !detail::read_u32_checked(data, body, off, arith_len)) return false;

        if (static_cast<uint64_t>(n_hot) + n_warm + n_cold != rows) return false;
        is_lm_head = (flags & 1u) != 0u;
        cold_tier_tag = static_cast<compression::MemoryTier>((flags >> 8) & 0xFFu);
        if (!compression::TierCodecPolicy::is_allowed(
                compression::TensorCodecDescriptor{cold_tier_tag, compression::CodecKind::ArithPage, 0u, false, false})) {
            return false;
        }

        hot_sb = (cols + 31u) / 32u;
        const size_t hot_rb  = (static_cast<size_t>(cols) + 1u) / 2u;
        const size_t trit_rb = (static_cast<size_t>(cols) + 4u) / 5u;
        const size_t cold_rb = (static_cast<size_t>(cold_rank) + 7u) / 8u;

        auto read_vec = [&](auto& vec, size_t count) -> bool {
            const size_t nbytes = count * sizeof(typename std::decay_t<decltype(vec)>::value_type);
            if (off + nbytes > body) return false;
            vec.resize(count);
            if (nbytes > 0u) std::memcpy(vec.data(), data + off, nbytes);
            off += nbytes;
            return true;
        };

        if (!read_vec(hot_row_ids, n_hot) ||
            !read_vec(warm_row_ids, n_warm) ||
            !read_vec(cold_row_ids, n_cold) ||
            !read_vec(hot_packed, static_cast<size_t>(n_hot) * hot_rb) ||
            !read_vec(hot_scales, static_cast<size_t>(n_hot) * hot_sb) ||
            !read_vec(warm_basis_f16, static_cast<size_t>(warm_rank) * cols) ||
            !read_vec(warm_coords_i8, static_cast<size_t>(n_warm) * warm_rank) ||
            !read_vec(warm_lr_scale_f16, n_warm) ||
            !read_vec(warm_trit_packed, static_cast<size_t>(n_warm) * trit_rb) ||
            !read_vec(warm_res_scale_f16, n_warm) ||
            !read_vec(cold_basis_f16, static_cast<size_t>(cold_rank) * cols)) return false;

        if ((flags & 2u) != 0u && arith_len > 0u) {
            if (!read_vec(cold_arith_page, arith_len)) return false;
            if (!compression::ArithPageCodec::decode_page(
                    cold_arith_page.data(), cold_arith_page.size(), cold_bits_raw, cold_tier_tag)) {
                return false;
            }
            if (cold_bits_raw.size() != static_cast<size_t>(n_cold) * cold_rb) return false;
        } else {
            cold_arith_page.clear();
            if (!read_vec(cold_bits_raw, static_cast<size_t>(n_cold) * cold_rb)) return false;
        }
        if (!read_vec(cold_scales_f16, n_cold)) return false;

        warm_basis_f32.resize(warm_basis_f16.size());
        for (size_t i = 0u; i < warm_basis_f16.size(); ++i) warm_basis_f32[i] = simd::f16_to_float(warm_basis_f16[i]);
        cold_basis_f32.resize(cold_basis_f16.size());
        for (size_t i = 0u; i < cold_basis_f16.size(); ++i) cold_basis_f32[i] = simd::f16_to_float(cold_basis_f16[i]);
        rebuild_row_index();
        return true;
    }

    void decode_row_avx2(uint32_t row_id, float* out) const noexcept {
        if (!out || row_id >= rows || !valid()) return;
        const uint8_t tier  = tier_of_row[row_id];
        const uint32_t slot = slot_of_row[row_id];
        if (tier == 0u) {
            const size_t rb = (static_cast<size_t>(cols) + 1u) / 2u;
            const uint8_t* src = hot_packed.data() + static_cast<size_t>(slot) * rb;
            const uint8_t* scs = hot_scales.data() + static_cast<size_t>(slot) * hot_sb;
            for (uint32_t b = 0u; b < hot_sb; ++b) {
                const float sc = ZVocabOp::ue8m0_to_float(scs[b]);
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = std::min(cols, c0 + 32u);
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t nib = ((c & 1u) == 0u) ? (src[c >> 1] & 15u) : (src[c >> 1] >> 4);
                    out[c] = sc * ZVocabOp::decode_mxfp4_nibble(nib);
                }
            }
        } else if (tier == 1u) {
            std::memset(out, 0, static_cast<size_t>(cols) * sizeof(float));
            const float lr_s = simd::f16_to_float(warm_lr_scale_f16[slot]);
            const int8_t* cs = warm_coords_i8.data() + static_cast<size_t>(slot) * warm_rank;
            for (uint32_t k = 0u; k < warm_rank; ++k) {
                const float w = lr_s * static_cast<float>(cs[k]);
                const float* bk = warm_basis_f32.data() + static_cast<size_t>(k) * cols;
                const __m256 vw = _mm256_set1_ps(w);
                uint32_t c = 0u;
                for (; c + 8u <= cols; c += 8u) {
                    _mm256_storeu_ps(out + c, _mm256_fmadd_ps(vw, _mm256_loadu_ps(bk + c), _mm256_loadu_ps(out + c)));
                }
                for (; c < cols; ++c) out[c] += w * bk[c];
            }
            const float res_s = simd::f16_to_float(warm_res_scale_f16[slot]);
            if (res_s > 0.0f) {
                const size_t trit_rb = (static_cast<size_t>(cols) + 4u) / 5u;
                const uint8_t* tp = warm_trit_packed.data() + static_cast<size_t>(slot) * trit_rb;
                for (uint32_t g = 0u; g < trit_rb; ++g) {
                    int8_t t5[5];
                    unpack_5trits(tp[g], t5);
                    for (uint32_t j = 0u; j < 5u; ++j) {
                        const uint32_t c = g * 5u + j;
                        if (c < cols && t5[j] != 0) out[c] += res_s * static_cast<float>(t5[j]);
                    }
                }
            }
        } else {
            std::memset(out, 0, static_cast<size_t>(cols) * sizeof(float));
            if (cold_rank == 0u || slot >= n_cold) return;
            const float sc = simd::f16_to_float(cold_scales_f16[slot]);
            const size_t cold_rb = (static_cast<size_t>(cold_rank) + 7u) / 8u;
            const uint8_t* bits = cold_bits_raw.data() + static_cast<size_t>(slot) * cold_rb;
            for (uint32_t k = 0u; k < cold_rank; ++k) {
                const bool pos = ((bits[k >> 3] >> (k & 7u)) & 1u) != 0u;
                const float w = pos ? sc : -sc;
                const float* bk = cold_basis_f32.data() + static_cast<size_t>(k) * cols;
                const __m256 vw = _mm256_set1_ps(w);
                uint32_t c = 0u;
                for (; c + 8u <= cols; c += 8u) {
                    _mm256_storeu_ps(out + c, _mm256_fmadd_ps(vw, _mm256_loadu_ps(bk + c), _mm256_loadu_ps(out + c)));
                }
                for (; c < cols; ++c) out[c] += w * bk[c];
            }
        }
    }

    void gemv_avx2(const float* x, float* y, AlignedBumpArena* arena = nullptr) const noexcept {
        if (!x || !y || !valid()) return;
        std::memset(y, 0, static_cast<size_t>(rows) * sizeof(float));

        // 1. Tier 0: Hot MXFP4
        const size_t hot_rb = (static_cast<size_t>(cols) + 1u) / 2u;
        for (uint32_t i = 0u; i < n_hot; ++i) {
            const uint8_t* src = hot_packed.data() + static_cast<size_t>(i) * hot_rb;
            const uint8_t* scs = hot_scales.data() + static_cast<size_t>(i) * hot_sb;
            float acc = 0.0f;
            for (uint32_t b = 0u; b < hot_sb; ++b) {
                const float sc = ZVocabOp::ue8m0_to_float(scs[b]);
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = std::min(cols, c0 + 32u);
                float blk_acc = 0.0f;
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t nib = ((c & 1u) == 0u) ? (src[c >> 1] & 15u) : (src[c >> 1] >> 4);
                    blk_acc += ZVocabOp::decode_mxfp4_nibble(nib) * x[c];
                }
                acc += sc * blk_acc;
            }
            y[hot_row_ids[i]] = acc;
        }

        // 2. Tier 1: Warm low-rank + ternary residual
        if (n_warm > 0u && warm_rank > 0u) {
            alignas(32) float zw_stack[256];
            float* zw = (warm_rank <= 256u) ? zw_stack : (arena ? arena->alloc<float>(warm_rank) : nullptr);
            if (zw) {
                for (uint32_t k = 0u; k < warm_rank; ++k) {
                    zw[k] = simd::dot_f32_avx2(warm_basis_f32.data() + static_cast<size_t>(k) * cols, x, cols);
                }
                const size_t trit_rb = (static_cast<size_t>(cols) + 4u) / 5u;
                for (uint32_t i = 0u; i < n_warm; ++i) {
                    const float lr_s = simd::f16_to_float(warm_lr_scale_f16[i]);
                    const int8_t* cs = warm_coords_i8.data() + static_cast<size_t>(i) * warm_rank;
                    float lr_acc = 0.0f;
                    for (uint32_t k = 0u; k < warm_rank; ++k) lr_acc += static_cast<float>(cs[k]) * zw[k];
                    float total = lr_s * lr_acc;

                    const float res_s = simd::f16_to_float(warm_res_scale_f16[i]);
                    if (res_s > 0.0f) {
                        const uint8_t* tp = warm_trit_packed.data() + static_cast<size_t>(i) * trit_rb;
                        float res_acc = 0.0f;
                        for (uint32_t g = 0u; g < trit_rb; ++g) {
                            int8_t t5[5];
                            unpack_5trits(tp[g], t5);
                            for (uint32_t j = 0u; j < 5u; ++j) {
                                const uint32_t c = g * 5u + j;
                                if (c < cols && t5[j] != 0) res_acc += static_cast<float>(t5[j]) * x[c];
                            }
                        }
                        total += res_s * res_acc;
                    }
                    y[warm_row_ids[i]] = total;
                }
            }
        }

        // 3. Tier 2: Cold 1-bit LittleBit2 rank-reduced
        if (n_cold > 0u && cold_rank > 0u) {
            alignas(32) float zc_stack[256];
            float* zc = (cold_rank <= 256u) ? zc_stack : (arena ? arena->alloc<float>(cold_rank) : nullptr);
            if (zc) {
                for (uint32_t k = 0u; k < cold_rank; ++k) {
                    zc[k] = simd::dot_f32_avx2(cold_basis_f32.data() + static_cast<size_t>(k) * cols, x, cols);
                }
                const size_t cold_rb = (static_cast<size_t>(cold_rank) + 7u) / 8u;
                for (uint32_t i = 0u; i < n_cold; ++i) {
                    const float sc = simd::f16_to_float(cold_scales_f16[i]);
                    const uint8_t* bits = cold_bits_raw.data() + static_cast<size_t>(i) * cold_rb;
                    float acc = 0.0f;
                    for (uint32_t k = 0u; k < cold_rank; ++k) {
                        const bool pos = ((bits[k >> 3] >> (k & 7u)) & 1u) != 0u;
                        acc += pos ? zc[k] : -zc[k];
                    }
                    y[cold_row_ids[i]] = sc * acc;
                }
            }
        }
    }

    std::vector<float> dequantize_full() const {
        std::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
        for (uint32_t r = 0u; r < rows; ++r) {
            decode_row_avx2(r, out.data() + static_cast<size_t>(r) * cols);
        }
        return out;
    }
};

} // namespace spectral::ops
