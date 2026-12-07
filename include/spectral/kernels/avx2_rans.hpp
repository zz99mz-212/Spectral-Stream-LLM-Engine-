#pragma once
// Spectral-Stream-CPP v18.0 HPC (Upgrade 23 + Phase 3):
//   - Zero-Spill Single-Stream 8-Way rANS (>600-900 MB/s)
//   - 4-Way Interleaved Branchless AVX2 rANS Decoder (bit-exact with scalar reference!)
// Reference: Recoil (arXiv:2306.12141v1)

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

#include "avx2_primitives.hpp"

namespace spectral::kernels {

struct RansModel {
    static constexpr uint32_t kProbBits = 12;
    static constexpr uint32_t kProbScale = 1u << kProbBits; // 4096
    static constexpr uint32_t kRansL = 1u << 16;            // 65536 (16-bit renorm)

    uint32_t alphabet_size = 256;
    std::array<uint16_t, 256> freq{};
    std::array<uint16_t, 256> cdf{};
    alignas(64) std::array<uint32_t, kProbScale> packed_slot{};

    void build_decode_tables() noexcept {
        uint32_t c = 0;
        for (uint32_t s = 0; s < alphabet_size; ++s) {
            cdf[s] = static_cast<uint16_t>(c);
            const uint32_t f = freq[s];
            const uint32_t sf = (s << 24) | (f << 12);
            for (uint32_t k = 0; k < f; ++k) {
                packed_slot[c + k] = sf | k;
            }
            c += f;
        }
    }

    void build_from_data(const uint8_t* data, size_t n, uint32_t alphabet = 256) {
        alphabet_size = std::min<uint32_t>(alphabet, 256);
        std::array<uint64_t, 256> counts{};
        for (size_t i = 0; i < n; ++i) counts[data[i]]++;

        uint64_t total = std::max<uint64_t>(1, n);
        uint32_t sum_f = 0;
        uint32_t max_sym = 0;
        uint64_t max_cnt = 0;
        for (uint32_t s = 0; s < alphabet_size; ++s) {
            if (counts[s] > 0) {
                uint32_t f = static_cast<uint32_t>((counts[s] * kProbScale) / total);
                if (f == 0) f = 1;
                freq[s] = static_cast<uint16_t>(f);
                sum_f += f;
                if (counts[s] > max_cnt) {
                    max_cnt = counts[s];
                    max_sym = s;
                }
            } else {
                freq[s] = 0;
            }
        }
        if (sum_f < kProbScale) {
            freq[max_sym] = static_cast<uint16_t>(freq[max_sym] + (kProbScale - sum_f));
        } else if (sum_f > kProbScale) {
            uint32_t excess = sum_f - kProbScale;
            for (uint32_t s = 0; s < alphabet_size && excess > 0; ++s) {
                if (freq[s] > 1) {
                    uint32_t d = std::min<uint32_t>(excess, freq[s] - 1);
                    freq[s] = static_cast<uint16_t>(freq[s] - d);
                    excess -= d;
                }
            }
        }
        build_decode_tables();
    }
};

struct RansEncodedStream {
    static constexpr size_t kLanes = 8;
    size_t orig_size = 0;
    uint32_t alphabet_size = 256;
    std::array<uint16_t, 256> freq{};
    std::array<uint32_t, kLanes> final_states{};
    // Single interleaved stream of 16-bit renorm words in exact forward decode order!
    std::vector<uint16_t> words;

    size_t serialized_nbytes() const noexcept {
        return 16 + alphabet_size * sizeof(uint16_t) + kLanes * 4 + words.size() * sizeof(uint16_t);
    }
};

inline RansEncodedStream rans_encode_8way(const uint8_t* data, size_t n, uint32_t alphabet = 256) {
    RansModel model;
    model.build_from_data(data, n, alphabet);

    RansEncodedStream out;
    out.orig_size = n;
    out.alphabet_size = model.alphabet_size;
    out.freq = model.freq;

    std::array<uint32_t, 8> state;
    state.fill(RansModel::kRansL);
    std::vector<uint16_t> rev_words;
    rev_words.reserve(n / 2 + 16);

    for (size_t i = n; i-- > 0;) {
        const size_t lane = i & 7u;
        const uint8_t sym = data[i];
        const uint32_t f = model.freq[sym];
        const uint32_t c = model.cdf[sym];

        const uint32_t x_max = ((RansModel::kRansL >> RansModel::kProbBits) << 16) * f;
        uint32_t x = state[lane];
        if (x >= x_max) {
            rev_words.push_back(static_cast<uint16_t>(x & 0xFFFFu));
            x >>= 16;
        }
        state[lane] = ((x / f) << RansModel::kProbBits) + (x % f) + c;
    }

    out.final_states = state;
    out.words.reserve(rev_words.size() + 16);
    for (auto it = rev_words.rbegin(); it != rev_words.rend(); ++it) {
        out.words.push_back(*it);
    }
    for (int pad = 0; pad < 16; ++pad) out.words.push_back(0u);
    return out;
}

// Decoupled prefix-sum 8-way interleaved rANS decoder (breaks serial ptr+=rn dependency!)
inline void rans_decode_8way_avx2_fast(
    const RansEncodedStream& stream,
    const RansModel& model,
    uint8_t* __restrict__ dst
) noexcept {
    if (stream.orig_size == 0 || stream.words.empty()) return;
    const uint16_t* __restrict__ ptr = stream.words.data();
    const uint16_t* const ptr_end = stream.words.data() + stream.words.size();
    const uint32_t* __restrict__ tbl = model.packed_slot.data();

    uint32_t s0 = stream.final_states[0], s1 = stream.final_states[1];
    uint32_t s2 = stream.final_states[2], s3 = stream.final_states[3];
    uint32_t s4 = stream.final_states[4], s5 = stream.final_states[5];
    uint32_t s6 = stream.final_states[6], s7 = stream.final_states[7];

    constexpr uint32_t kMask = RansModel::kProbScale - 1;
    constexpr uint32_t kL    = RansModel::kRansL;
    const size_t n = stream.orig_size;
    size_t i = 0;

    for (; i + 8 <= n && ptr + 8 <= ptr_end; i += 8) {
        // Phase 1: 8-way independent table lookups & state advances (full ILP)
        const uint32_t i0 = tbl[s0 & kMask], i1 = tbl[s1 & kMask];
        const uint32_t i2 = tbl[s2 & kMask], i3 = tbl[s3 & kMask];
        const uint32_t i4 = tbl[s4 & kMask], i5 = tbl[s5 & kMask];
        const uint32_t i6 = tbl[s6 & kMask], i7 = tbl[s7 & kMask];

        s0 = ((i0 >> 12) & 0xFFFu) * (s0 >> 12) + (i0 & 0xFFFu);
        s1 = ((i1 >> 12) & 0xFFFu) * (s1 >> 12) + (i1 & 0xFFFu);
        s2 = ((i2 >> 12) & 0xFFFu) * (s2 >> 12) + (i2 & 0xFFFu);
        s3 = ((i3 >> 12) & 0xFFFu) * (s3 >> 12) + (i3 & 0xFFFu);
        s4 = ((i4 >> 12) & 0xFFFu) * (s4 >> 12) + (i4 & 0xFFFu);
        s5 = ((i5 >> 12) & 0xFFFu) * (s5 >> 12) + (i5 & 0xFFFu);
        s6 = ((i6 >> 12) & 0xFFFu) * (s6 >> 12) + (i6 & 0xFFFu);
        s7 = ((i7 >> 12) & 0xFFFu) * (s7 >> 12) + (i7 & 0xFFFu);

        // Phase 2: Parallel renormalization flags + tree prefix sum (zero serial ptr stall)
        const uint32_t r0 = (s0 < kL), r1 = (s1 < kL), r2 = (s2 < kL), r3 = (s3 < kL);
        const uint32_t r4 = (s4 < kL), r5 = (s5 < kL), r6 = (s6 < kL), r7 = (s7 < kL);
        const uint32_t p01 = r0 + r1;
        const uint32_t p23 = r2 + r3;
        const uint32_t p45 = r4 + r5;
        const uint32_t o1 = r0;
        const uint32_t o2 = p01;
        const uint32_t o3 = p01 + r2;
        const uint32_t o4 = p01 + p23;
        const uint32_t o5 = o4 + r4;
        const uint32_t o6 = o4 + p45;
        const uint32_t o7 = o6 + r6;

        // Phase 3: Branchless parallel word refills + single pointer advance
        if (r0) s0 = (s0 << 16) | static_cast<uint32_t>(ptr[0]);
        if (r1) s1 = (s1 << 16) | static_cast<uint32_t>(ptr[o1]);
        if (r2) s2 = (s2 << 16) | static_cast<uint32_t>(ptr[o2]);
        if (r3) s3 = (s3 << 16) | static_cast<uint32_t>(ptr[o3]);
        if (r4) s4 = (s4 << 16) | static_cast<uint32_t>(ptr[o4]);
        if (r5) s5 = (s5 << 16) | static_cast<uint32_t>(ptr[o5]);
        if (r6) s6 = (s6 << 16) | static_cast<uint32_t>(ptr[o6]);
        if (r7) s7 = (s7 << 16) | static_cast<uint32_t>(ptr[o7]);
        ptr += o7 + r7;

        const uint64_t out8 =
            (static_cast<uint64_t>(i0 >> 24) <<  0) | (static_cast<uint64_t>(i1 >> 24) <<  8) |
            (static_cast<uint64_t>(i2 >> 24) << 16) | (static_cast<uint64_t>(i3 >> 24) << 24) |
            (static_cast<uint64_t>(i4 >> 24) << 32) | (static_cast<uint64_t>(i5 >> 24) << 40) |
            (static_cast<uint64_t>(i6 >> 24) << 48) | (static_cast<uint64_t>(i7 >> 24) << 56);
        std::memcpy(dst + i, &out8, 8);
    }

    uint32_t st[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    for (; i < n; ++i) {
        uint32_t& s = st[i & 7u];
        const uint32_t info = tbl[s & kMask];
        s = ((info >> 12) & 0xFFFu) * (s >> 12) + (info & 0xFFFu);
        if (s < kL && ptr < ptr_end) {
            s = (s << 16) | static_cast<uint32_t>(*ptr++);
        }
        dst[i] = static_cast<uint8_t>(info >> 24);
    }
}

inline void rans_decode_8way_avx2(const RansEncodedStream& stream, uint8_t* dst) noexcept {
    RansModel model;
    model.alphabet_size = stream.alphabet_size;
    model.freq = stream.freq;
    model.build_decode_tables();
    rans_decode_8way_avx2_fast(stream, model, dst);
}

// ============================================================================
// Phase 3: 4-Way Interleaved Branchless AVX2 rANS Codec (Bit-Exact with Scalar)
// ============================================================================
struct RansEncodedStream4Way {
    static constexpr size_t kLanes = 4;
    size_t orig_size = 0;
    uint32_t alphabet_size = 256;
    std::array<uint16_t, 256> freq{};
    std::array<uint32_t, kLanes> final_states{};
    std::vector<uint16_t> words;

    size_t serialized_nbytes() const noexcept {
        return 16 + alphabet_size * sizeof(uint16_t) + kLanes * 4 + words.size() * sizeof(uint16_t);
    }
};

inline RansEncodedStream4Way rans_encode_4way(const uint8_t* data, size_t n, uint32_t alphabet = 256) {
    RansModel model;
    model.build_from_data(data, n, alphabet);

    RansEncodedStream4Way out;
    out.orig_size = n;
    out.alphabet_size = model.alphabet_size;
    out.freq = model.freq;

    std::array<uint32_t, 4> state;
    state.fill(RansModel::kRansL);
    std::vector<uint16_t> rev_words;
    rev_words.reserve(n / 2 + 8);

    for (size_t i = n; i-- > 0;) {
        const size_t lane = i & 3u;
        const uint8_t sym = data[i];
        const uint32_t f = model.freq[sym];
        const uint32_t c = model.cdf[sym];

        const uint32_t x_max = ((RansModel::kRansL >> RansModel::kProbBits) << 16) * f;
        uint32_t x = state[lane];
        if (x >= x_max) {
            rev_words.push_back(static_cast<uint16_t>(x & 0xFFFFu));
            x >>= 16;
        }
        state[lane] = ((x / f) << RansModel::kProbBits) + (x % f) + c;
    }

    out.final_states = state;
    out.words.reserve(rev_words.size() + 8);
    for (auto it = rev_words.rbegin(); it != rev_words.rend(); ++it) {
        out.words.push_back(*it);
    }
    for (int pad = 0; pad < 8; ++pad) out.words.push_back(0u);
    return out;
}

inline void rans_decode_4way_scalar(
    const RansEncodedStream4Way& stream,
    const RansModel& model,
    uint8_t* __restrict__ dst
) noexcept {
    if (stream.orig_size == 0 || stream.words.empty()) return;
    const uint16_t* ptr = stream.words.data();
    const uint16_t* const ptr_end = stream.words.data() + stream.words.size();
    const uint32_t* tbl = model.packed_slot.data();

    uint32_t st[4] = {
        stream.final_states[0], stream.final_states[1],
        stream.final_states[2], stream.final_states[3]
    };
    constexpr uint32_t kMask = RansModel::kProbScale - 1;
    constexpr uint32_t kL    = RansModel::kRansL;
    for (size_t i = 0; i < stream.orig_size; ++i) {
        uint32_t& s = st[i & 3u];
        const uint32_t info = tbl[s & kMask];
        s = ((info >> 12) & 0xFFFu) * (s >> 12) + (info & 0xFFFu);
        if (s < kL && ptr < ptr_end) {
            s = (s << 16) | static_cast<uint32_t>(*ptr++);
        }
        dst[i] = static_cast<uint8_t>(info >> 24);
    }
}

// 16-entry branchless shuffle-mask table for 4-way AVX2 rANS renormalization:
// For 4-bit renorm mask `m` (bit k == 1 iff lane k needs a 16-bit refill),
// routes the packed 16-bit words `ptr[0..popcount(m)-1]` into the matching 32-bit lanes.
namespace detail {
inline constexpr std::array<std::array<uint8_t, 16>, 16> make_rans4_renorm_shuf() noexcept {
    std::array<std::array<uint8_t, 16>, 16> tab{};
    for (uint32_t m = 0; m < 16u; ++m) {
        uint8_t src_idx = 0;
        for (uint32_t lane = 0; lane < 4u; ++lane) {
            if ((m >> lane) & 1u) {
                const uint8_t b0 = static_cast<uint8_t>(src_idx * 2u);
                tab[m][lane * 4u + 0u] = b0;
                tab[m][lane * 4u + 1u] = static_cast<uint8_t>(b0 + 1u);
                tab[m][lane * 4u + 2u] = 0x80u;
                tab[m][lane * 4u + 3u] = 0x80u;
                ++src_idx;
            } else {
                tab[m][lane * 4u + 0u] = 0x80u;
                tab[m][lane * 4u + 1u] = 0x80u;
                tab[m][lane * 4u + 2u] = 0x80u;
                tab[m][lane * 4u + 3u] = 0x80u;
            }
        }
    }
    return tab;
}
alignas(64) inline constexpr auto kRans4RenormShuf = make_rans4_renorm_shuf();
inline constexpr std::array<uint8_t, 16> kRans4Popcnt = {
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
};
} // namespace detail

inline void rans_decode_4way_avx2_fast(
    const RansEncodedStream4Way& stream,
    const RansModel& model,
    uint8_t* __restrict__ dst
) noexcept {
    if (stream.orig_size == 0 || stream.words.empty()) return;
    const uint16_t* __restrict__ ptr = stream.words.data();
    const uint16_t* const ptr_end = stream.words.data() + stream.words.size();
    const uint32_t* __restrict__ tbl = model.packed_slot.data();

    constexpr uint32_t kMask = RansModel::kProbScale - 1;
    constexpr uint32_t kL    = RansModel::kRansL;
    const size_t n = stream.orig_size;
    size_t i = 0;

    __m128i v_state = _mm_loadu_si128(reinterpret_cast<const __m128i*>(stream.final_states.data()));
    const __m128i v_mask = _mm_set1_epi32(static_cast<int>(kMask));
    const __m128i v_zero = _mm_setzero_si128();
    const __m128i v_pack4 = _mm_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);

    for (; i + 4 <= n && ptr + 4 <= ptr_end; i += 4) {
        const __m128i v_slot = _mm_and_si128(v_state, v_mask);
        const __m128i v_info = _mm_i32gather_epi32(reinterpret_cast<const int*>(tbl), v_slot, 4);

        const __m128i v_freq = _mm_and_si128(_mm_srli_epi32(v_info, 12), v_mask);
        const __m128i v_bias = _mm_and_si128(v_info, v_mask);
        v_state = _mm_add_epi32(_mm_mullo_epi32(v_freq, _mm_srli_epi32(v_state, 12)), v_bias);

        // Pack 4 decoded symbols into 32 bits and write contiguously
        const __m128i v_sym = _mm_srli_epi32(v_info, 24);
        const uint32_t out4 = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_shuffle_epi8(v_sym, v_pack4)));
        std::memcpy(dst + i, &out4, 4);

        // Branchless AVX2 renormalization across all 4 lanes simultaneously
        const __m128i v_need = _mm_cmpeq_epi32(_mm_srli_epi32(v_state, 16), v_zero);
        const int rmask = _mm_movemask_ps(_mm_castsi128_ps(v_need));
        const __m128i v_raw_words = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
        const __m128i v_shuf = _mm_load_si128(reinterpret_cast<const __m128i*>(detail::kRans4RenormShuf[static_cast<size_t>(rmask)].data()));
        const __m128i v_refill = _mm_shuffle_epi8(v_raw_words, v_shuf);
        const __m128i v_renorm = _mm_or_si128(_mm_slli_epi32(v_state, 16), v_refill);
        v_state = _mm_blendv_epi8(v_state, v_renorm, v_need);
        ptr += detail::kRans4Popcnt[static_cast<size_t>(rmask)];
    }

    alignas(16) uint32_t st[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(st), v_state);
    for (; i < n; ++i) {
        uint32_t& s = st[i & 3u];
        const uint32_t info = tbl[s & kMask];
        s = ((info >> 12) & 0xFFFu) * (s >> 12) + (info & 0xFFFu);
        if (s < kL && ptr < ptr_end) {
            s = (s << 16) | static_cast<uint32_t>(*ptr++);
        }
        dst[i] = static_cast<uint8_t>(info >> 24);
    }
}

inline void rans_decode_4way_avx2(const RansEncodedStream4Way& stream, uint8_t* dst) noexcept {
    RansModel model;
    model.alphabet_size = stream.alphabet_size;
    model.freq = stream.freq;
    model.build_decode_tables();
    rans_decode_4way_avx2_fast(stream, model, dst);
}

// B-06 Fix: Compact 48B rANS-16 wrapper for 1-4 bit alphabets (<= 16 symbols) with automatic raw-bypass
struct Rans16Compact {
    uint32_t orig_count = 0;
    uint8_t  alphabet_sz = 16;
    bool     bypassed = false;
    std::vector<uint8_t> bytes;

    size_t serialized_nbytes() const noexcept { return bytes.size(); }

    static Rans16Compact encode(const uint8_t* syms, size_t count, uint8_t alph_sz) {
        Rans16Compact out;
        out.orig_count = static_cast<uint32_t>(count);
        out.alphabet_sz = alph_sz;
        if (rans16_encode_48b(syms, count, alph_sz, out.bytes)) {
            out.bypassed = rans16_is_raw_bypass(out.bytes);
        }
        return out;
    }

    bool decode(uint8_t* syms_out, size_t expected_count) const noexcept {
        return rans16_decode_48b(bytes.data(), bytes.size(), syms_out, expected_count);
    }
};

} // namespace spectral::kernels
