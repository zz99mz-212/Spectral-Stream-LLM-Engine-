#pragma once
// Spectral-Stream-CPP v12.0: Pure C++20 Multi-Shard `mmap` HuggingFace `.safetensors` Reader
// Fixes B-07:
//   - `MultiShardSafetensorsIndex` backed by `model.safetensors.index.json` (<= 2 open shard mmaps)
//   - Cross-shard sibling `.scale` / `weight_scale_inv` / `_scale_2` resolution (fail-closed on missing shard)
//   - Strict `I8` MXFP4 vs plain `I8` disambiguation (requires paired `.scale` matching [M, N_packed/16])
//   - RFC-8259 string-state JSON lexer (handles escaped `\"`, `\\`, and `{}` inside `__metadata__`)
//   - Static 256-entry `E4M3_LUT` (`0x7F`/`0xFF` -> NaN) & `E8M0_LUT` (`2^(e-127)`, `255` -> NaN)
//   - `madvise(MADV_SEQUENTIAL)` on open and page-aligned `MADV_DONTNEED` on evict/close

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include <immintrin.h>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_lut_gemm.hpp"
#include "../kernels/canonical_tables.hpp"
#include "../kernels/ccx_threadpool.hpp"

namespace spectral::io {

struct SafetensorMeta {
    std::string name;
    std::string dtype; // "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2", "F8_E8M0", "U8", "I8", "F4_E2M1"
    std::vector<size_t> shape;
    uint64_t offset_begin = 0;
    uint64_t offset_end = 0;

    size_t numel() const noexcept {
        if (shape.empty()) return 0;
        size_t n = 1;
        for (size_t d : shape) n *= d;
        return n;
    }
};

// Static 256-entry IEEE/OCP FP8 E4M3FN LUT (`0x7F` and `0xFF` -> IEEE NaN, NEVER +/-480!)
inline constexpr std::array<float, 256> make_e4m3_lut() noexcept {
    std::array<float, 256> lut{};
    for (uint32_t x = 0; x < 256; ++x) {
        const uint32_t sign = (x >> 7) & 1u;
        const uint32_t exp  = (x >> 3) & 0xFu;
        const uint32_t mant = x & 0x7u;
        if (exp == 15u && mant == 7u) {
            lut[x] = std::numeric_limits<float>::quiet_NaN();
        } else if (exp == 0u && mant == 0u) {
            lut[x] = sign ? -0.0f : 0.0f;
        } else if (exp == 0u) {
            const float val = (static_cast<float>(mant) * 0.125f) * (1.0f / 64.0f); // 2^-6
            lut[x] = sign ? -val : val;
        } else {
            // 2^(exp - 7): exp in 1..15 -> -6..+8
            const int shift = static_cast<int>(exp) - 7;
            const float p2 = (shift >= 0) ? static_cast<float>(1u << shift)
                                          : (1.0f / static_cast<float>(1u << (-shift)));
            const float val = (1.0f + static_cast<float>(mant) * 0.125f) * p2;
            lut[x] = sign ? -val : val;
        }
    }
    return lut;
}
inline constexpr std::array<float, 256> E4M3_LUT = make_e4m3_lut();

// Canonical OCP UE8M0 & MXFP4 E2M1 LUTs imported from canonical_tables.hpp
inline constexpr std::array<float, 256> E8M0_LUT = kernels::UE8M0_TABLE;
inline constexpr std::array<float, 16>  E2M1_LUT = kernels::MXFP4_E2M1_TABLE;

// Fast BF16 -> FP32 bit shift
inline float bf16_to_float(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float fp8_e4m3_to_float(uint8_t x) noexcept {
    return E4M3_LUT[x];
}

// IEEE FP8 E5M2 -> FP32 decoder
inline float fp8_e5m2_to_float(uint8_t x) noexcept {
    const uint32_t sign = (x >> 7) & 1u;
    const uint32_t exp  = (x >> 2) & 0x1Fu;
    const uint32_t mant = x & 0x3u;
    if (exp == 31u) {
        return (mant != 0u) ? std::numeric_limits<float>::quiet_NaN()
                            : (sign ? -std::numeric_limits<float>::infinity()
                                    : std::numeric_limits<float>::infinity());
    }
    if (exp == 0u && mant == 0u) return sign ? -0.0f : 0.0f;
    float val = (exp == 0u)
        ? std::ldexp(static_cast<float>(mant) * 0.25f, -14)
        : std::ldexp(1.0f + static_cast<float>(mant) * 0.25f, static_cast<int>(exp) - 15);
    return sign ? -val : val;
}

inline float fp4_e2m1_to_float(uint8_t nibble) noexcept {
    return kernels::e2m1_decode_nibble(nibble);
}

inline float e8m0_to_float(uint8_t e) noexcept {
    return kernels::ue8m0_to_f32(e);
}

// Fast UE8M0 -> FP32 scale delegating to canonical kernels::ue8m0_to_f32
inline float ue8m0_fast_scale(uint8_t ue8m0) noexcept {
    return kernels::ue8m0_to_f32(ue8m0);
}

// Zen+-friendly 128-bit lane-clean AVX2 vpshufb 32-weight MXFP4 + scale block dequantizer.
// Input: 16 packed bytes (32 E2M1 nibbles: low nibble = even index, high nibble = odd index).
// Output: 32 FP32 values in dst32[0..31], exact parity with MXFP4_E2M1_TABLE[nib] * scale.
// Folds 0.5f into the decoded E2M1 mantissa BEFORE multiplying by `scale` so small normal
// scales (e.g. 2^-126) or subnormal scales (2^-127) never suffer a `0.5f * scale` underflow trap.
inline void decode_mxfp4_block32_scale_avx2(
    const uint8_t* __restrict src16,
    float scale,
    float* __restrict dst32
) noexcept {
    const __m128i kE2M1x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kernels::MXFP4_E2M1_X2_I8.data()));
    const __m128i mask0f  = _mm_set1_epi8(0x0F);
    const __m128i raw     = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src16));
    const __m128i lo_nib  = _mm_and_si128(raw, mask0f);
    const __m128i hi_nib  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);

    // 16-byte in-lane vpshufb lookups (1-cycle latency on Zen+, zero cross-lane traffic)
    const __m128i lo_val  = _mm_shuffle_epi8(kE2M1x2, lo_nib); // even elements w0, w2, ..., w30 (x2)
    const __m128i hi_val  = _mm_shuffle_epi8(kE2M1x2, hi_nib); // odd  elements w1, w3, ..., w31 (x2)

    const __m128i v0_15   = _mm_unpacklo_epi8(lo_val, hi_val); // w0..w15
    const __m128i v16_31  = _mm_unpackhi_epi8(lo_val, hi_val); // w16..w31

    const __m256 vhalf  = _mm256_set1_ps(0.5f);
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0_15)), vhalf);
    const __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0_15, 8))), vhalf);
    const __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16_31)), vhalf);
    const __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16_31, 8))), vhalf);
    _mm256_storeu_ps(dst32 +  0, _mm256_mul_ps(f0, vscale));
    _mm256_storeu_ps(dst32 +  8, _mm256_mul_ps(f1, vscale));
    _mm256_storeu_ps(dst32 + 16, _mm256_mul_ps(f2, vscale));
    _mm256_storeu_ps(dst32 + 24, _mm256_mul_ps(f3, vscale));
}

inline void decode_mxfp4_block32_avx2(
    const uint8_t* __restrict src16,
    uint8_t ue8m0,
    float* __restrict dst32
) noexcept {
    // For ue8m0 in [2, 254], biasing the exponent by -1 yields an exact normal 2^(ue8m0 - 128)
    // so 1x multiply on MXFP4_E2M1_X2_I8 has zero subnormal trap and saves 4 muls/block.
    if (ue8m0 >= 2u && ue8m0 <= 254u) {
        const __m128i kE2M1x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kernels::MXFP4_E2M1_X2_I8.data()));
        const __m128i mask0f  = _mm_set1_epi8(0x0F);
        const __m128i raw     = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src16));
        const __m128i lo_nib  = _mm_and_si128(raw, mask0f);
        const __m128i hi_nib  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i lo_val  = _mm_shuffle_epi8(kE2M1x2, lo_nib);
        const __m128i hi_val  = _mm_shuffle_epi8(kE2M1x2, hi_nib);
        const __m128i v0_15   = _mm_unpacklo_epi8(lo_val, hi_val);
        const __m128i v16_31  = _mm_unpackhi_epi8(lo_val, hi_val);
        const __m256 vscale_half = _mm256_set1_ps(kernels::ue8m0_to_f32(static_cast<uint8_t>(ue8m0 - 1u)));
        _mm256_storeu_ps(dst32 +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0_15)), vscale_half));
        _mm256_storeu_ps(dst32 +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0_15, 8))), vscale_half));
        _mm256_storeu_ps(dst32 + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16_31)), vscale_half));
        _mm256_storeu_ps(dst32 + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16_31, 8))), vscale_half));
        return;
    }
    decode_mxfp4_block32_scale_avx2(src16, kernels::ue8m0_to_f32(ue8m0), dst32);
}

// Branchless bit-exact AVX2 OCP FP8 E4M3FN -> FP32 decoder (8 elements, exact match with E4M3_LUT for all 0x00..0xFF)
inline __m256 decode_fp8_e4m3_8_avx2(__m128i bytes8) noexcept {
    const __m256i x      = _mm256_cvtepu8_epi32(bytes8);
    const __m256i sign   = _mm256_slli_epi32(_mm256_and_si256(x, _mm256_set1_epi32(0x80)), 24);
    const __m256i abs_x  = _mm256_and_si256(x, _mm256_set1_epi32(0x7F));
    const __m256i norm_i = _mm256_add_epi32(_mm256_slli_epi32(abs_x, 20), _mm256_set1_epi32(120 << 23));
    const __m256  sub_f  = _mm256_mul_ps(_mm256_cvtepi32_ps(abs_x), _mm256_set1_ps(1.0f / 512.0f));
    const __m256i is_sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(8), abs_x);
    const __m256i is_nan = _mm256_cmpeq_epi32(abs_x, _mm256_set1_epi32(0x7F));

    const __m256i mag    = _mm256_blendv_epi8(norm_i, _mm256_castps_si256(sub_f), is_sub);
    const __m256i signed_v = _mm256_or_si256(mag, sign);
    const __m256i res    = _mm256_blendv_epi8(signed_v, _mm256_set1_epi32(0x7FC00000), is_nan);
    return _mm256_castsi256_ps(res);
}

inline void decode_fp8_e4m3_block32_scale_avx2(
    const uint8_t* __restrict src32,
    float scale,
    float* __restrict dst32
) noexcept {
    const __m256  vscale = _mm256_set1_ps(scale);
    const __m128i lo16   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src32));
    const __m128i hi16   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src32 + 16));
    _mm256_storeu_ps(dst32 +  0, _mm256_mul_ps(decode_fp8_e4m3_8_avx2(lo16), vscale));
    _mm256_storeu_ps(dst32 +  8, _mm256_mul_ps(decode_fp8_e4m3_8_avx2(_mm_srli_si128(lo16, 8)), vscale));
    _mm256_storeu_ps(dst32 + 16, _mm256_mul_ps(decode_fp8_e4m3_8_avx2(hi16), vscale));
    _mm256_storeu_ps(dst32 + 24, _mm256_mul_ps(decode_fp8_e4m3_8_avx2(_mm_srli_si128(hi16, 8)), vscale));
}

inline void decode_fp8_e4m3_block32_avx2(
    const uint8_t* __restrict src32,
    uint8_t ue8m0,
    float* __restrict dst32
) noexcept {
    decode_fp8_e4m3_block32_scale_avx2(src32, ue8m0_fast_scale(ue8m0), dst32);
}

class SafetensorsReader;

// Zero-copy raw view into mmap-backed MXFP4 packed nibbles + sibling scale tensor
struct Mxfp4RawView {
    const uint8_t* nib_data = nullptr;
    const uint8_t* scale_data = nullptr;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t scale_block_cols = 32;
    bool scale_is_ue8m0 = true;
    const float* scale_f32 = nullptr;
    std::shared_ptr<SafetensorsReader> weight_shard_pin;
    std::shared_ptr<SafetensorsReader> scale_shard_pin;

    bool valid() const noexcept { return nib_data != nullptr && rows > 0 && cols > 0; }
};

// RFC-8259 string-state JSON helpers (handles escaped `\"`, `\\`, and `{}` / `[]` inside strings)
namespace json_detail {

inline void skip_ws(const std::string& js, size_t& pos) noexcept {
    while (pos < js.size()) {
        const char c = js[pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos;
        else break;
    }
}

inline bool parse_string(const std::string& js, size_t& pos, std::string& out) {
    skip_ws(js, pos);
    if (pos >= js.size() || js[pos] != '\"') return false;
    ++pos;
    out.clear();
    while (pos < js.size()) {
        const char c = js[pos++];
        if (c == '\"') return true;
        if (c == '\\') {
            if (pos >= js.size()) return false;
            const char esc = js[pos++];
            switch (esc) {
                case '\"': out.push_back('\"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (pos + 4 > js.size()) return false;
                    uint32_t cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = js[pos++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80u) out.push_back(static_cast<char>(cp));
                    else out.push_back('?');
                    break;
                }
                default: out.push_back(esc); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

inline bool skip_value(const std::string& js, size_t& pos) noexcept {
    skip_ws(js, pos);
    if (pos >= js.size()) return false;
    const char c = js[pos];
    if (c == '\"') {
        ++pos;
        while (pos < js.size()) {
            const char sc = js[pos++];
            if (sc == '\\') {
                if (pos >= js.size()) return false;
                ++pos;
            } else if (sc == '\"') {
                return true;
            }
        }
        return false;
    }
    if (c == '{' || c == '[') {
        int depth = 0;
        bool in_str = false;
        while (pos < js.size()) {
            const char ch = js[pos++];
            if (in_str) {
                if (ch == '\\') {
                    if (pos >= js.size()) return false;
                    ++pos;
                } else if (ch == '\"') {
                    in_str = false;
                }
            } else {
                if (ch == '\"') in_str = true;
                else if (ch == '{' || ch == '[') ++depth;
                else if (ch == '}' || ch == ']') {
                    if (--depth == 0) return true;
                }
            }
        }
        return false;
    }
    // Number, boolean, or null
    while (pos < js.size()) {
        const char ch = js[pos];
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') break;
        ++pos;
    }
    return true;
}

inline bool parse_u64(const std::string& js, size_t& pos, uint64_t& val_out) noexcept {
    skip_ws(js, pos);
    if (pos >= js.size() || js[pos] < '0' || js[pos] > '9') return false;
    uint64_t v = 0;
    while (pos < js.size() && js[pos] >= '0' && js[pos] <= '9') {
        v = v * 10ULL + static_cast<uint64_t>(js[pos++] - '0');
    }
    val_out = v;
    return true;
}

inline bool parse_u64_array(const std::string& js, size_t& pos, std::vector<uint64_t>& out) {
    skip_ws(js, pos);
    if (pos >= js.size() || js[pos] != '[') return false;
    ++pos;
    out.clear();
    skip_ws(js, pos);
    if (pos < js.size() && js[pos] == ']') { ++pos; return true; }
    while (pos < js.size()) {
        uint64_t v = 0;
        if (!parse_u64(js, pos, v)) return false;
        out.push_back(v);
        skip_ws(js, pos);
        if (pos >= js.size()) return false;
        if (js[pos] == ',') { ++pos; continue; }
        if (js[pos] == ']') { ++pos; return true; }
        return false;
    }
    return false;
}

inline bool parse_safetensors_header(
    const std::string& js,
    std::unordered_map<std::string, SafetensorMeta>& metas_out
) {
    metas_out.clear();
    size_t pos = 0;
    skip_ws(js, pos);
    if (pos >= js.size() || js[pos] != '{') return false;
    ++pos;
    skip_ws(js, pos);
    if (pos < js.size() && js[pos] == '}') { ++pos; return true; }

    std::string key, field;
    while (pos < js.size()) {
        if (!parse_string(js, pos, key)) return false;
        skip_ws(js, pos);
        if (pos >= js.size() || js[pos] != ':') return false;
        ++pos;
        skip_ws(js, pos);
        if (key == "__metadata__") {
            if (!skip_value(js, pos)) return false;
        } else {
            if (pos >= js.size() || js[pos] != '{') return false;
            ++pos;
            skip_ws(js, pos);
            SafetensorMeta m;
            m.name = key;
            if (pos < js.size() && js[pos] == '}') {
                ++pos;
            } else {
                while (pos < js.size()) {
                    if (!parse_string(js, pos, field)) return false;
                    skip_ws(js, pos);
                    if (pos >= js.size() || js[pos] != ':') return false;
                    ++pos;
                    if (field == "dtype") {
                        if (!parse_string(js, pos, m.dtype)) return false;
                    } else if (field == "shape") {
                        std::vector<uint64_t> sh;
                        if (!parse_u64_array(js, pos, sh)) return false;
                        m.shape.assign(sh.begin(), sh.end());
                    } else if (field == "data_offsets") {
                        std::vector<uint64_t> offs;
                        if (!parse_u64_array(js, pos, offs)) return false;
                        if (offs.size() >= 2) {
                            m.offset_begin = offs[0];
                            m.offset_end   = offs[1];
                        }
                    } else {
                        if (!skip_value(js, pos)) return false;
                    }
                    skip_ws(js, pos);
                    if (pos >= js.size()) return false;
                    if (js[pos] == ',') { ++pos; continue; }
                    if (js[pos] == '}') { ++pos; break; }
                    return false;
                }
            }
            if (!m.dtype.empty()) metas_out[m.name] = std::move(m);
        }
        skip_ws(js, pos);
        if (pos >= js.size()) return false;
        if (js[pos] == ',') { ++pos; continue; }
        if (js[pos] == '}') { ++pos; return true; }
        return false;
    }
    return false;
}

inline bool parse_index_json(
    const std::string& js,
    std::unordered_map<std::string, std::string>& weight_map_out,
    uint64_t& total_size_out
) {
    weight_map_out.clear();
    total_size_out = 0;
    size_t pos = 0;
    skip_ws(js, pos);
    if (pos >= js.size() || js[pos] != '{') return false;
    ++pos;
    skip_ws(js, pos);
    if (pos < js.size() && js[pos] == '}') { ++pos; return true; }

    std::string key;
    while (pos < js.size()) {
        if (!parse_string(js, pos, key)) return false;
        skip_ws(js, pos);
        if (pos >= js.size() || js[pos] != ':') return false;
        ++pos;
        skip_ws(js, pos);

        if (key == "weight_map") {
            if (pos >= js.size() || js[pos] != '{') return false;
            ++pos;
            skip_ws(js, pos);
            if (pos < js.size() && js[pos] == '}') {
                ++pos;
            } else {
                std::string tname, sfile;
                while (pos < js.size()) {
                    if (!parse_string(js, pos, tname)) return false;
                    skip_ws(js, pos);
                    if (pos >= js.size() || js[pos] != ':') return false;
                    ++pos;
                    if (!parse_string(js, pos, sfile)) return false;
                    weight_map_out[std::move(tname)] = std::move(sfile);
                    skip_ws(js, pos);
                    if (pos >= js.size()) return false;
                    if (js[pos] == ',') { ++pos; continue; }
                    if (js[pos] == '}') { ++pos; break; }
                    return false;
                }
            }
        } else if (key == "metadata") {
            if (pos < js.size() && js[pos] == '{') {
                ++pos;
                skip_ws(js, pos);
                if (pos < js.size() && js[pos] == '}') {
                    ++pos;
                } else {
                    std::string mkey;
                    while (pos < js.size()) {
                        if (!parse_string(js, pos, mkey)) return false;
                        skip_ws(js, pos);
                        if (pos >= js.size() || js[pos] != ':') return false;
                        ++pos;
                        if (mkey == "total_size") {
                            uint64_t ts = 0;
                            if (parse_u64(js, pos, ts)) total_size_out = ts;
                            else if (!skip_value(js, pos)) return false;
                        } else {
                            if (!skip_value(js, pos)) return false;
                        }
                        skip_ws(js, pos);
                        if (pos >= js.size()) return false;
                        if (js[pos] == ',') { ++pos; continue; }
                        if (js[pos] == '}') { ++pos; break; }
                        return false;
                    }
                }
            } else if (!skip_value(js, pos)) {
                return false;
            }
        } else {
            if (!skip_value(js, pos)) return false;
        }

        skip_ws(js, pos);
        if (pos >= js.size()) return false;
        if (js[pos] == ',') { ++pos; continue; }
        if (js[pos] == '}') { ++pos; return true; }
        return false;
    }
    return false;
}

} // namespace json_detail

// Strict MXFP4 shape disambiguation:
// `I8`/`U8` is packed MXFP4 ONLY when paired with a sibling scale whose shape matches [M, N_packed / 16]
// (or 1D [M] when N_packed < 16). Plain INT8 / UINT8 tensors are never misclassified as MXFP4!
inline bool is_mxfp4_scale_shape_match(
    const SafetensorMeta& weight_meta,
    const SafetensorMeta& scale_meta
) noexcept {
    if (weight_meta.shape.empty()) return false;
    size_t M = 1;
    for (size_t d = 0; d + 1 < weight_meta.shape.size(); ++d) M *= weight_meta.shape[d];
    const size_t n_packed = weight_meta.shape.back();
    if (n_packed == 0) return false;

    if (scale_meta.shape.size() >= 2) {
        size_t sr = 1;
        for (size_t d = 0; d + 1 < scale_meta.shape.size(); ++d) sr *= scale_meta.shape[d];
        const size_t sc = scale_meta.shape.back();
        if (sr != M) return false;
        if (n_packed >= 16) return (n_packed % 16 == 0) && (sc == n_packed / 16);
        return sc == 1;
    }
    if (scale_meta.shape.size() == 1 && n_packed < 16) {
        return scale_meta.shape[0] == M;
    }
    return false;
}

class SafetensorsReader {
public:
    explicit SafetensorsReader(const std::string& path) : path_(path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Cannot open safetensors: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 8) {
            ::close(fd_); fd_ = -1;
            throw std::runtime_error("Invalid safetensors file size: " + path);
        }
        file_size_ = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            ::close(fd_); fd_ = -1;
            throw std::runtime_error("mmap failed on safetensors: " + path);
        }
        base_ = static_cast<const uint8_t*>(p);
#ifdef __linux__
        ::madvise(const_cast<uint8_t*>(base_), file_size_, MADV_SEQUENTIAL);
        ::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base_, 8);
        if (hdr_len > file_size_ - 8) {
            close_all();
            throw std::runtime_error("Corrupt safetensors header length in " + path);
        }
        data_base_ = base_ + 8 + hdr_len;
        data_bytes_ = file_size_ - (8 + static_cast<size_t>(hdr_len));
        std::string hdr_json(reinterpret_cast<const char*>(base_ + 8), static_cast<size_t>(hdr_len));
        if (!json_detail::parse_safetensors_header(hdr_json, metas_)) {
            close_all();
            throw std::runtime_error("Corrupt safetensors JSON header in " + path);
        }
    }

    ~SafetensorsReader() { close_all(); }
    SafetensorsReader(const SafetensorsReader&) = delete;
    SafetensorsReader& operator=(const SafetensorsReader&) = delete;

    // Header-only metadata scan (0 persistent mmap!) for 48-shard indexing
    static std::unordered_map<std::string, SafetensorMeta> read_header_only(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open safetensors shard: " + path);
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 8) {
            ::close(fd);
            throw std::runtime_error("Invalid safetensors shard size: " + path);
        }
        const size_t fsz = static_cast<size_t>(st.st_size);
        uint64_t hdr_len = 0;
        if (::read(fd, &hdr_len, 8) != 8 || hdr_len > fsz - 8) {
            ::close(fd);
            throw std::runtime_error("Corrupt safetensors header length in shard: " + path);
        }
        std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
        size_t got = 0;
        while (got < hdr_len) {
            ssize_t r = ::read(fd, hdr_json.data() + got, static_cast<size_t>(hdr_len) - got);
            if (r <= 0) {
                ::close(fd);
                throw std::runtime_error("Short read on safetensors header: " + path);
            }
            got += static_cast<size_t>(r);
        }
#ifdef __linux__
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ::close(fd);
        std::unordered_map<std::string, SafetensorMeta> metas;
        if (!json_detail::parse_safetensors_header(hdr_json, metas)) {
            throw std::runtime_error("Corrupt safetensors JSON header in shard: " + path);
        }
        return metas;
    }

    const std::string& path() const noexcept { return path_; }
    size_t data_bytes() const noexcept { return data_bytes_; }
    const std::unordered_map<std::string, SafetensorMeta>& tensors() const noexcept { return metas_; }

    void advise_dontneed(size_t data_offset, size_t len) const noexcept {
        if (!base_ || len == 0) return;
        const size_t pg = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        const size_t hdr_bytes = static_cast<size_t>(data_base_ - base_);
        const size_t abs_start = hdr_bytes + data_offset;
        const size_t abs_end   = std::min(file_size_, abs_start + len);
        if (abs_end <= abs_start) return;
        const size_t pg_start = (abs_start / pg) * pg;
        const size_t pg_len   = abs_end - pg_start;
        ::madvise(const_cast<uint8_t*>(base_ + pg_start), pg_len, MADV_DONTNEED);
    }

    void advise_dontneed_file_range(uint64_t file_off, uint64_t len) const noexcept {
        if (!base_ || len == 0u || file_off >= file_size_) return;
        const size_t pg = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        if (pg == 0u) return;
        const size_t abs_start = static_cast<size_t>(file_off);
        const size_t abs_end   = (len > static_cast<uint64_t>(file_size_ - abs_start))
                               ? file_size_
                               : (abs_start + static_cast<size_t>(len));
        // Strict inner page-aligned range so boundary pages shared with adjacent tensors stay resident
        const size_t pg_start  = ((abs_start + pg - 1u) / pg) * pg;
        const size_t pg_end    = (abs_end / pg) * pg;
        if (pg_end > pg_start) {
            ::madvise(const_cast<uint8_t*>(base_ + pg_start), pg_end - pg_start, MADV_DONTNEED);
        }
    }

    void evict_pages(size_t byte_offset, size_t byte_len) const noexcept {
        if (!base_ || byte_len == 0u || byte_offset >= file_size_) return;
#ifdef __linux__
        constexpr size_t kPage = 4096u;
        const size_t clamped_end = (byte_len > file_size_ - byte_offset)
            ? file_size_
            : (byte_offset + byte_len);
        const size_t aligned_off = byte_offset & ~(kPage - 1u);
        const size_t aligned_end = std::min(file_size_, (clamped_end + kPage - 1u) & ~(kPage - 1u));
        if (aligned_end <= aligned_off) return;
        const size_t aligned_len = aligned_end - aligned_off;
        void* aligned_ptr = const_cast<uint8_t*>(base_ + aligned_off);
        ::madvise(aligned_ptr, aligned_len, MADV_DONTNEED);
        if (fd_ >= 0) {
            ::posix_fadvise(fd_, static_cast<off_t>(aligned_off),
                            static_cast<off_t>(aligned_len), POSIX_FADV_DONTNEED);
        }
#else
        (void)byte_offset;
        (void)byte_len;
#endif
    }

    void evict_tensor_meta_pages(const SafetensorMeta& m) const noexcept {
        if (!base_ || m.offset_end <= m.offset_begin) return;
        const size_t hdr_bytes = static_cast<size_t>(data_base_ - base_);
        evict_pages(hdr_bytes + static_cast<size_t>(m.offset_begin),
                    static_cast<size_t>(m.offset_end - m.offset_begin));
    }

    void evict_tensor_row_slice_pages(
        const SafetensorMeta& m,
        size_t total_rows,
        size_t row_start,
        size_t rcnt
    ) const noexcept {
        if (!base_ || m.offset_end <= m.offset_begin || total_rows == 0u || rcnt == 0u) return;
        const size_t hdr_bytes = static_cast<size_t>(data_base_ - base_);
        const size_t total_bytes = static_cast<size_t>(m.offset_end - m.offset_begin);
        if (row_start == 0u && rcnt >= total_rows) {
            evict_pages(hdr_bytes + static_cast<size_t>(m.offset_begin), total_bytes);
            return;
        }
        const size_t row_bytes = total_bytes / total_rows;
        if (row_bytes == 0u) return;
        const size_t rel_off = row_start * row_bytes;
        if (rel_off >= total_bytes) return;
        const size_t rel_len = std::min(total_bytes - rel_off, rcnt * row_bytes);
        evict_pages(hdr_bytes + static_cast<size_t>(m.offset_begin) + rel_off, rel_len);
    }

    void evict_tensor_pages(const std::string& name) const noexcept {
        if (!base_) return;
        try {
            auto it = metas_.find(name);
            if (it == metas_.end()) return;
            evict_tensor_meta_pages(it->second);
            const std::string sname = find_sibling_scale_name(name);
            if (!sname.empty()) {
                auto sit = metas_.find(sname);
                if (sit != metas_.end()) {
                    evict_tensor_meta_pages(sit->second);
                }
            }
        } catch (...) {
        }
    }

    void advise_dontneed_all() const noexcept {
        if (base_ && file_size_ > 0) {
            evict_pages(0u, file_size_);
        }
    }

    // Explicitly drop Linux page cache for this mapped shard (both mmap PTEs and fd page cache)
    void evict_page_cache() const noexcept {
#ifdef __linux__
        if (base_ && file_size_ > 0) {
            (void)::madvise(const_cast<uint8_t*>(base_), file_size_, MADV_DONTNEED);
        }
        if (fd_ >= 0) {
            (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        }
#endif
    }

    // Explicitly drop Linux page cache for an arbitrary shard file path on disk
    static void evict_file_page_cache(const std::string& path) noexcept {
#ifdef __linux__
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);
        }
#else
        (void)path;
#endif
    }

    // Identify DeepSeek FP8/MXFP4/NVFP4/Engram auxiliary scale tensors
    static bool is_scale_helper_tensor(const std::string& name) noexcept {
        auto ends_with = [](const std::string& s, const char* suf) {
            size_t sl = std::strlen(suf);
            return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
        };
        if (name.find("hc_attn_scale") != std::string::npos ||
            name.find("hc_ffn_scale") != std::string::npos) return false;
        return ends_with(name, "_scale_inv") || ends_with(name, ".weight_scale") ||
               ends_with(name, "_scale_2")   || ends_with(name, ".weight_scale_2") ||
               ends_with(name, ".input_scale") || ends_with(name, ".scale") ||
               ends_with(name, ".scales")    || ends_with(name, "_scale") ||
               ends_with(name, "_scales");
    }

    static bool is_packed_fp4_dtype(const std::string& dtype) noexcept {
        return dtype == "U8" || dtype == "I8" || dtype == "F4_E2M1";
    }

    static std::vector<std::string> candidate_scale_names(const std::string& name) {
        std::vector<std::string> candidates = {
            name + "_scale_inv",
            name + "_scale",
            name + "_scales"
        };
        if (name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) {
            std::string stem = name.substr(0, name.size() - 7);
            candidates.push_back(stem + ".weight_scale_inv");
            candidates.push_back(stem + ".weight_scale");
            candidates.push_back(stem + ".scale");
            candidates.push_back(stem + ".scales");
        }
        return candidates;
    }

    static std::vector<std::string> candidate_secondary_scale_names(const std::string& name) {
        std::vector<std::string> candidates = { name + "_scale_2" };
        if (name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) {
            candidates.push_back(name.substr(0, name.size() - 7) + ".weight_scale_2");
        }
        return candidates;
    }

    // Instance-aware packed FP4 check:
    // F4_E2M1 is always packed; U8/I8 is packed MXFP4 ONLY if a sibling scale exists AND matches [M, N_packed/16]!
    bool is_packed_fp4_tensor(const SafetensorMeta& m) const noexcept {
        if (m.dtype == "F4_E2M1") return true;
        if ((m.dtype == "U8" || m.dtype == "I8") && !is_scale_helper_tensor(m.name)) {
            const std::string sname = find_sibling_scale_name(m.name);
            if (sname.empty()) return false;
            auto it = metas_.find(sname);
            if (it == metas_.end()) return false;
            return is_mxfp4_scale_shape_match(m, it->second);
        }
        return false;
    }

    // Legacy static shape helper (note: prefer logical_shape_checked() for I8 disambiguation)
    static std::vector<size_t> logical_shape(const SafetensorMeta& m) {
        std::vector<size_t> sh = m.shape;
        if (is_packed_fp4_dtype(m.dtype) && !is_scale_helper_tensor(m.name) && !sh.empty()) {
            sh.back() *= 2;
        }
        return sh;
    }

    std::vector<size_t> logical_shape_checked(const SafetensorMeta& m) const {
        std::vector<size_t> sh = m.shape;
        if (is_packed_fp4_tensor(m) && !sh.empty()) {
            sh.back() *= 2;
        }
        return sh;
    }

    std::string find_sibling_scale_name(const std::string& name) const {
        for (const auto& c : candidate_scale_names(name)) {
            if (metas_.find(c) != metas_.end()) return c;
        }
        return "";
    }

    std::string find_secondary_scale_name(const std::string& name) const {
        for (const auto& c : candidate_secondary_scale_names(name)) {
            if (metas_.find(c) != metas_.end()) return c;
        }
        return "";
    }

    const uint8_t* raw_tensor_ptr(const SafetensorMeta& m) const {
        if (m.offset_begin > m.offset_end || m.offset_end > data_bytes_) {
            throw std::runtime_error("Tensor offsets out of bounds in " + path_ + ": " + m.name);
        }
        return data_base_ + m.offset_begin;
    }

    static float read_scale_elem_from_buf(const SafetensorMeta& sm, const uint8_t* ssrc, size_t idx) noexcept {
        if (sm.dtype == "F32") {
            float v; std::memcpy(&v, ssrc + idx * 4, 4); return v;
        }
        if (sm.dtype == "BF16") {
            uint16_t v; std::memcpy(&v, ssrc + idx * 2, 2); return bf16_to_float(v);
        }
        if (sm.dtype == "F16") {
            uint16_t v; std::memcpy(&v, ssrc + idx * 2, 2); return kernels::f16_to_float(v);
        }
        if (sm.dtype == "F8_E8M0" || sm.dtype == "U8" || sm.dtype == "I8") return E8M0_LUT[ssrc[idx]];
        if (sm.dtype == "F8_E4M3") return E4M3_LUT[ssrc[idx]];
        return 1.0f;
    }

    // Raw element-wise read without sibling scale fusion (fixes B-07: plain I8/U8 never treated as MXFP4!)
    AlignedVec<float> read_raw_f32(const std::string& name) const {
        auto it = metas_.find(name);
        if (it == metas_.end()) throw std::runtime_error("Tensor not found in safetensors: " + name);
        const auto& m = it->second;
        const size_t n = m.numel();
        const uint8_t* src = raw_tensor_ptr(m);

        if (is_scale_helper_tensor(name) && (m.dtype == "U8" || m.dtype == "I8" || m.dtype == "F8_E8M0")) {
            AlignedVec<float> out(n);
            for (size_t i = 0; i < n; ++i) out[i] = E8M0_LUT[src[i]];
            return out;
        }
        if (is_packed_fp4_tensor(m)) {
            AlignedVec<float> out(n * 2);
            for (size_t i = 0; i < n; ++i) {
                out[2 * i]     = E2M1_LUT[src[i] & 0x0Fu];
                out[2 * i + 1] = E2M1_LUT[(src[i] >> 4) & 0x0Fu];
            }
            return out;
        }

        AlignedVec<float> out(n);
        if (m.dtype == "F32") {
            std::memcpy(out.data(), src, n * sizeof(float));
        } else if (m.dtype == "F16") {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n; ++i) out[i] = kernels::f16_to_float(p16[i]);
        } else if (m.dtype == "BF16") {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_float(p16[i]);
        } else if (m.dtype == "F8_E4M3") {
            for (size_t i = 0; i < n; ++i) out[i] = E4M3_LUT[src[i]];
        } else if (m.dtype == "F8_E5M2") {
            for (size_t i = 0; i < n; ++i) out[i] = fp8_e5m2_to_float(src[i]);
        } else if (m.dtype == "F8_E8M0") {
            for (size_t i = 0; i < n; ++i) out[i] = E8M0_LUT[src[i]];
        } else if (m.dtype == "I8") {
            const int8_t* p8 = reinterpret_cast<const int8_t*>(src);
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p8[i]);
        } else if (m.dtype == "U8") {
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(src[i]);
        } else {
            throw std::runtime_error("Unsupported safetensors dtype: " + m.dtype);
        }
        return out;
    }

    static bool is_supported_dtype(const std::string& dtype, bool is_fp4) noexcept {
        return is_fp4 || dtype == "F32" || dtype == "F16" || dtype == "BF16" ||
               dtype == "F8_E4M3" || dtype == "F8_E5M2" || dtype == "F8_E8M0" ||
               dtype == "I8" || dtype == "U8";
    }

    static void decode_rows_raw_ptr(
        const SafetensorMeta& m,
        const uint8_t* src,
        bool is_fp4,
        size_t row_start,
        size_t rcnt,
        size_t cols,
        size_t raw_cols,
        float* dst
    ) noexcept {
        const size_t n = rcnt * cols;
        if (m.dtype == "F32") {
            const float* pf = reinterpret_cast<const float*>(src) + row_start * raw_cols;
            std::memcpy(dst, pf, n * sizeof(float));
        } else if (m.dtype == "F16") {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(src) + row_start * raw_cols;
            size_t i = 0;
            for (; i + 8u <= n; i += 8u) {
                _mm256_storeu_ps(dst + i, kernels::unpack_f16x8_avx2(p16 + i));
            }
            for (; i < n; ++i) dst[i] = kernels::f16_to_float(p16[i]);
        } else if (m.dtype == "BF16") {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(src) + row_start * raw_cols;
            size_t i = 0;
            for (; i + 8u <= n; i += 8u) {
                const __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p16 + i));
                const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
                _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u32));
            }
            for (; i < n; ++i) dst[i] = bf16_to_float(p16[i]);
        } else if (m.dtype == "F8_E4M3") {
            const uint8_t* p8 = src + row_start * raw_cols;
            size_t i = 0;
            for (; i + 8u <= n; i += 8u) {
                const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8 + i));
                _mm256_storeu_ps(dst + i, decode_fp8_e4m3_8_avx2(b8));
            }
            for (; i < n; ++i) dst[i] = E4M3_LUT[p8[i]];
        } else if (m.dtype == "F8_E5M2") {
            const uint8_t* p8 = src + row_start * raw_cols;
            for (size_t i = 0; i < n; ++i) dst[i] = fp8_e5m2_to_float(p8[i]);
        } else if (m.dtype == "F8_E8M0") {
            const uint8_t* p8 = src + row_start * raw_cols;
            for (size_t i = 0; i < n; ++i) dst[i] = E8M0_LUT[p8[i]];
        } else if (is_fp4) {
            const uint8_t* p8 = src + row_start * raw_cols;
            const size_t n_raw = rcnt * raw_cols;
            size_t i = 0;
            for (; i + 16u <= n_raw; i += 16u) {
                decode_mxfp4_block32_scale_avx2(p8 + i, 1.0f, dst + 2u * i);
            }
            for (; i < n_raw; ++i) {
                dst[2u * i]      = E2M1_LUT[p8[i] & 0x0Fu];
                dst[2u * i + 1u] = E2M1_LUT[(p8[i] >> 4) & 0x0Fu];
            }
        } else if (m.dtype == "I8") {
            const int8_t* p8 = reinterpret_cast<const int8_t*>(src) + row_start * raw_cols;
            size_t i = 0;
            for (; i + 8u <= n; i += 8u) {
                const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8 + i));
                _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8)));
            }
            for (; i < n; ++i) dst[i] = static_cast<float>(p8[i]);
        } else if (m.dtype == "U8") {
            const uint8_t* p8 = src + row_start * raw_cols;
            size_t i = 0;
            for (; i + 8u <= n; i += 8u) {
                const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8 + i));
                _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b8)));
            }
            for (; i < n; ++i) dst[i] = static_cast<float>(p8[i]);
        }
    }

    static void decode_rows_raw(
        const SafetensorMeta& m,
        const uint8_t* src,
        bool is_fp4,
        size_t row_start,
        size_t rcnt,
        size_t cols,
        size_t raw_cols,
        AlignedVec<float>& out
    ) {
        if (!is_supported_dtype(m.dtype, is_fp4)) {
            throw std::runtime_error("Unsupported safetensors dtype: " + m.dtype);
        }
        decode_rows_raw_ptr(m, src, is_fp4, row_start, rcnt, cols, raw_cols, out.data());
    }

    static size_t infer_scale_blk(size_t dim, size_t sdim) noexcept {
        if (sdim == dim) return 1;
        if ((dim + 127) / 128 == sdim) return 128;
        if ((dim + 31) / 32 == sdim) return 32;
        if ((dim + 63) / 64 == sdim) return 64;
        return std::max<size_t>(1, (dim + sdim - 1) / sdim);
    }

    static void fuse_scale_rows_ptr(
        const SafetensorMeta& sm,
        const uint8_t* ssrc,
        const std::vector<size_t>& lshape,
        size_t total_rows,
        size_t row_start,
        size_t rcnt,
        size_t cols,
        float* dst
    ) noexcept {
        const size_t sn = sm.numel();
        const size_t n  = rcnt * cols;
        if (sn == 0 || n == 0) return;
        if (sn == 1) {
            const float sc = read_scale_elem_from_buf(sm, ssrc, 0);
            const __m256 vsc = _mm256_set1_ps(sc);
            size_t i = 0;
            for (; i + 8u <= n; i += 8u) {
                _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), vsc));
            }
            for (; i < n; ++i) dst[i] *= sc;
            return;
        }
        if (sm.shape.size() >= 2 && lshape.size() >= 2) {
            size_t sr = 1;
            for (size_t d = 0; d + 1 < sm.shape.size(); ++d) sr *= sm.shape[d];
            const size_t sc = std::max<size_t>(1, sm.shape.back());
            const size_t br = infer_scale_blk(total_rows, sr);
            const size_t bc = infer_scale_blk(cols, sc);
            for (size_t r = 0; r < rcnt; ++r) {
                const size_t rb = std::min(sr - 1, (row_start + r) / br);
                float* d_row = dst + r * cols;
                for (size_t c = 0; c < cols; ) {
                    const size_t cb = std::min(sc - 1, c / bc);
                    const float sv = read_scale_elem_from_buf(sm, ssrc, rb * sc + cb);
                    const size_t c_end = std::min(cols, (cb + 1u) * bc);
                    const __m256 vsv = _mm256_set1_ps(sv);
                    while (c + 8u <= c_end) {
                        _mm256_storeu_ps(d_row + c, _mm256_mul_ps(_mm256_loadu_ps(d_row + c), vsv));
                        c += 8u;
                    }
                    while (c < c_end) {
                        d_row[c] *= sv;
                        ++c;
                    }
                }
            }
            return;
        }
        const size_t total_elems = total_rows * cols;
        const size_t blk = std::max<size_t>(1, (total_elems + sn - 1) / sn);
        const size_t base_elem = row_start * cols;
        for (size_t i = 0; i < n; ++i) {
            dst[i] *= read_scale_elem_from_buf(sm, ssrc, std::min(sn - 1, (base_elem + i) / blk));
        }
    }

    static void fuse_scale_rows(
        const SafetensorMeta& sm,
        const uint8_t* ssrc,
        const std::vector<size_t>& lshape,
        size_t total_rows,
        size_t row_start,
        size_t rcnt,
        size_t cols,
        AlignedVec<float>& out
    ) {
        fuse_scale_rows_ptr(sm, ssrc, lshape, total_rows, row_start, rcnt, cols, out.data());
    }

    // Single-pass fused AVX2 + CCXThreadPool row-parallel dequantizer for MXFP4/FP8/BF16/F16/F32
    static void decode_and_fuse_rows_ptr(
        const SafetensorMeta& m,
        const uint8_t* src,
        bool is_fp4,
        const SafetensorMeta* sm,
        const uint8_t* ssrc,
        float g2_scale,
        bool has_g2,
        const std::vector<size_t>& lshape,
        size_t total_rows,
        size_t row_start,
        size_t rcnt,
        size_t cols,
        size_t raw_cols,
        float* dst,
        bool allow_parallel = true
    ) {
        if (!is_supported_dtype(m.dtype, is_fp4)) {
            throw std::runtime_error("Unsupported safetensors dtype: " + m.dtype);
        }
        if (rcnt == 0 || cols == 0) return;

        const bool has_scale = (sm != nullptr && ssrc != nullptr && sm->numel() > 0);
        const bool scale_2d  = (has_scale && sm->shape.size() >= 2 && lshape.size() >= 2);
        size_t sr = 1, sc = 1, br = 1, bc = 1;
        if (scale_2d) {
            for (size_t d = 0; d + 1 < sm->shape.size(); ++d) sr *= sm->shape[d];
            sc = std::max<size_t>(1, sm->shape.back());
            br = infer_scale_blk(total_rows, sr);
            bc = infer_scale_blk(cols, sc);
        }

        const bool scale_is_ue8m0   = scale_2d && (sm->dtype == "F8_E8M0" || sm->dtype == "U8" || sm->dtype == "I8");
        const bool scale_is_f32     = scale_2d && (sm->dtype == "F32");
        const bool fast_mxfp4_ue8m0 = is_fp4 && scale_is_ue8m0 && (br == 1u) && (sr == total_rows) &&
                                      (bc == 32u) && ((cols % 32u) == 0u) && (raw_cols * 2u == cols);
        const bool fast_mxfp4_f32   = is_fp4 && scale_is_f32 && (br == 1u) && (sr == total_rows) &&
                                      (bc == 32u) && ((cols % 32u) == 0u) && (raw_cols * 2u == cols);
        const bool fast_fp8_2d      = (m.dtype == "F8_E4M3") && scale_2d && (bc >= 32u) &&
                                      ((bc % 32u) == 0u) && ((cols % 32u) == 0u) && (raw_cols == cols);

        auto process_range = [&](size_t r_lo, size_t r_hi) noexcept {
            if (fast_mxfp4_ue8m0) {
                const size_t n_blk = cols / 32u;
                for (size_t r = r_lo; r < r_hi; ++r) {
                    const size_t abs_r   = row_start + r;
                    const uint8_t* p_row = src + abs_r * raw_cols;
                    const uint8_t* s_row = ssrc + abs_r * sc;
                    float* d_row         = dst + r * cols;
                    if (!has_g2) {
                        for (size_t cb = 0; cb < n_blk; ++cb) {
                            decode_mxfp4_block32_avx2(p_row + cb * 16u, s_row[std::min(sc - 1u, cb)], d_row + cb * 32u);
                        }
                    } else {
                        for (size_t cb = 0; cb < n_blk; ++cb) {
                            const float sv = ue8m0_fast_scale(s_row[std::min(sc - 1u, cb)]) * g2_scale;
                            decode_mxfp4_block32_scale_avx2(p_row + cb * 16u, sv, d_row + cb * 32u);
                        }
                    }
                }
            } else if (fast_mxfp4_f32) {
                const size_t n_blk = cols / 32u;
                for (size_t r = r_lo; r < r_hi; ++r) {
                    const size_t abs_r   = row_start + r;
                    const uint8_t* p_row = src + abs_r * raw_cols;
                    const uint8_t* s_row = ssrc + abs_r * sc * sizeof(float);
                    float* d_row         = dst + r * cols;
                    for (size_t cb = 0; cb < n_blk; ++cb) {
                        float sv = 1.0f;
                        std::memcpy(&sv, s_row + std::min(sc - 1u, cb) * sizeof(float), sizeof(float));
                        if (has_g2) sv *= g2_scale;
                        decode_mxfp4_block32_scale_avx2(p_row + cb * 16u, sv, d_row + cb * 32u);
                    }
                }
            } else if (fast_fp8_2d) {
                const size_t n_blk = cols / 32u;
                for (size_t r = r_lo; r < r_hi; ++r) {
                    const size_t abs_r   = row_start + r;
                    const size_t rb      = std::min(sr - 1u, abs_r / br);
                    const uint8_t* p_row = src + abs_r * raw_cols;
                    float* d_row         = dst + r * cols;
                    for (size_t cb32 = 0; cb32 < n_blk; ++cb32) {
                        const size_t cb = std::min(sc - 1u, (cb32 * 32u) / bc);
                        float sv = read_scale_elem_from_buf(*sm, ssrc, rb * sc + cb);
                        if (has_g2) sv *= g2_scale;
                        decode_fp8_e4m3_block32_scale_avx2(p_row + cb32 * 32u, sv, d_row + cb32 * 32u);
                    }
                }
            } else {
                const size_t sub_rcnt = r_hi - r_lo;
                float* sub_dst = dst + r_lo * cols;
                decode_rows_raw_ptr(m, src, is_fp4, row_start + r_lo, sub_rcnt, cols, raw_cols, sub_dst);
                if (has_scale) {
                    fuse_scale_rows_ptr(*sm, ssrc, lshape, total_rows, row_start + r_lo, sub_rcnt, cols, sub_dst);
                }
                if (has_g2) {
                    const size_t sub_n = sub_rcnt * cols;
                    const __m256 vg2 = _mm256_set1_ps(g2_scale);
                    size_t i = 0;
                    for (; i + 8u <= sub_n; i += 8u) {
                        _mm256_storeu_ps(sub_dst + i, _mm256_mul_ps(_mm256_loadu_ps(sub_dst + i), vg2));
                    }
                    for (; i < sub_n; ++i) sub_dst[i] *= g2_scale;
                }
            }
        };

        const size_t numel = rcnt * cols;
        if (allow_parallel && numel >= 262144u && rcnt >= 8u) {
            spectral::kernels::CCXThreadPool::global().parallel_for_zero_alloc(
                0u, rcnt, numel * sizeof(float),
                [&](size_t r_lo, size_t r_hi) noexcept {
                    process_range(r_lo, r_hi);
                }
            );
        } else {
            process_range(0u, rcnt);
        }
    }

    bool read_tensor_rows_f32_into(
        const std::string& name,
        size_t row_start,
        size_t row_count,
        float* dst,
        bool allow_parallel = true,
        bool evict_after_read = true
    ) const {
        if (!dst || row_count == 0) return false;
        auto it = metas_.find(name);
        if (it == metas_.end()) return false;
        try {
            const auto& m = it->second;
            const bool is_fp4 = is_packed_fp4_tensor(m);
            auto lshape = logical_shape_checked(m);
            size_t total_rows = 1, cols = 1, raw_cols = 1;
            if (lshape.size() >= 2) {
                cols = lshape.back();
                raw_cols = m.shape.back();
                for (size_t d = 0; d + 1 < lshape.size(); ++d) total_rows *= lshape[d];
            } else if (!lshape.empty()) {
                cols = lshape[0];
                raw_cols = m.shape[0];
            }
            if (row_start >= total_rows) return false;
            const size_t rcnt = std::min(row_count, total_rows - row_start);
            if (rcnt == 0) return false;
            const uint8_t* src = raw_tensor_ptr(m);
            const SafetensorMeta* sm_ptr = nullptr;
            const uint8_t* ssrc = nullptr;
            float g2 = 1.0f;
            bool has_g2 = false;
            if (m.dtype == "F8_E4M3" || m.dtype == "F8_E5M2" || is_fp4 || m.dtype == "I8") {
                std::string sname = find_sibling_scale_name(name);
                if (!sname.empty()) {
                    const auto& sm = metas_.at(sname);
                    sm_ptr = &sm;
                    ssrc = raw_tensor_ptr(sm);
                }
                std::string s2name = find_secondary_scale_name(name);
                if (!s2name.empty()) {
                    auto s2v = read_raw_f32(s2name);
                    if (!s2v.empty() && std::isfinite(s2v[0])) {
                        g2 = s2v[0];
                        has_g2 = true;
                    }
                }
            }
            decode_and_fuse_rows_ptr(m, src, is_fp4, sm_ptr, ssrc, g2, has_g2,
                                     lshape, total_rows, row_start, rcnt, cols, raw_cols, dst, allow_parallel);
            if (evict_after_read) {
                evict_tensor_row_slice_pages(m, total_rows, row_start, rcnt);
                if (sm_ptr && (row_start + rcnt >= total_rows)) {
                    evict_tensor_meta_pages(*sm_ptr);
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }

    // Streaming row-slice API [row_lo, row_hi) with zero full-tensor allocation
    bool read_tensor_fp32_rows(
        const std::string& name,
        size_t row_lo,
        size_t row_hi,
        float* dst,
        bool allow_parallel = true,
        bool evict_after_read = true
    ) const {
        if (!dst || row_hi < row_lo) return false;
        if (row_hi == row_lo) return metas_.find(name) != metas_.end();
        return read_tensor_rows_f32_into(name, row_lo, row_hi - row_lo, dst, allow_parallel, evict_after_read);
    }

    bool read_tensor_f32_into(
        const std::string& name,
        float* dst,
        size_t dst_cap,
        bool allow_parallel = true,
        bool evict_after_read = true
    ) const {
        if (!dst) return false;
        auto it = metas_.find(name);
        if (it == metas_.end()) return false;
        auto lshape = logical_shape_checked(it->second);
        size_t total_rows = 1, cols = 1;
        if (lshape.size() >= 2) {
            cols = lshape.back();
            for (size_t d = 0; d + 1 < lshape.size(); ++d) total_rows *= lshape[d];
        } else if (!lshape.empty()) {
            cols = lshape[0];
        }
        const size_t need = total_rows * cols;
        if (dst_cap < need) return false;
        if (need == 0) return true;
        return read_tensor_rows_f32_into(name, 0, total_rows, dst, allow_parallel, evict_after_read);
    }

    AlignedVec<float> read_tensor_rows_f32(const std::string& name, size_t row_start, size_t row_count) const {
        auto it = metas_.find(name);
        if (it == metas_.end()) throw std::runtime_error("Tensor not found in safetensors: " + name);
        const auto& m = it->second;
        const bool is_fp4 = is_packed_fp4_tensor(m);
        auto lshape = logical_shape_checked(m);
        size_t total_rows = 1, cols = 1, raw_cols = 1;
        if (lshape.size() >= 2) {
            cols = lshape.back();
            raw_cols = m.shape.back();
            total_rows = 1;
            for (size_t d = 0; d + 1 < lshape.size(); ++d) total_rows *= lshape[d];
        } else if (!lshape.empty()) {
            cols = lshape[0];
            raw_cols = m.shape[0];
        }
        if (row_start >= total_rows) return {};
        const size_t rcnt = std::min(row_count, total_rows - row_start);

        AlignedVec<float> out(rcnt * cols);
        const uint8_t* src = raw_tensor_ptr(m);

        const SafetensorMeta* sm_ptr = nullptr;
        const uint8_t* ssrc = nullptr;
        float g2 = 1.0f;
        bool has_g2 = false;
        if (m.dtype == "F8_E4M3" || m.dtype == "F8_E5M2" || is_fp4 || m.dtype == "I8") {
            std::string sname = find_sibling_scale_name(name);
            if (!sname.empty()) {
                const auto& sm = metas_.at(sname);
                sm_ptr = &sm;
                ssrc = raw_tensor_ptr(sm);
            }
            std::string s2name = find_secondary_scale_name(name);
            if (!s2name.empty()) {
                auto s2v = read_raw_f32(s2name);
                if (!s2v.empty() && std::isfinite(s2v[0])) {
                    g2 = s2v[0];
                    has_g2 = true;
                }
            }
        }
        decode_and_fuse_rows_ptr(m, src, is_fp4, sm_ptr, ssrc, g2, has_g2,
                                 lshape, total_rows, row_start, rcnt, cols, raw_cols, out.data(), true);
        return out;
    }

    AlignedVec<float> read_tensor_3d_slice_f32(const std::string& name, size_t slice_idx) const {
        auto it = metas_.find(name);
        if (it == metas_.end()) throw std::runtime_error("Tensor not found in safetensors: " + name);
        auto lshape = logical_shape_checked(it->second);
        if (lshape.size() < 3) return read_tensor_f32(name);
        const size_t M = lshape[1];
        return read_tensor_rows_f32(name, slice_idx * M, M);
    }

    AlignedVec<float> read_tensor_f32(const std::string& name) const {
        auto it = metas_.find(name);
        if (it == metas_.end()) throw std::runtime_error("Tensor not found in safetensors: " + name);
        auto lshape = logical_shape_checked(it->second);
        size_t rows = 1;
        if (lshape.size() >= 2) {
            for (size_t d = 0; d + 1 < lshape.size(); ++d) rows *= lshape[d];
        }
        return read_tensor_rows_f32(name, 0, rows);
    }

    static void write_f32_file(
        const std::string& path,
        const std::string& tensor_name,
        const std::vector<size_t>& shape,
        const float* data
    ) {
        size_t n = 1;
        for (size_t d : shape) n *= d;
        uint64_t byte_len = n * sizeof(float);

        std::string shape_str = "[";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i > 0) shape_str += ",";
            shape_str += std::to_string(shape[i]);
        }
        shape_str += "]";

        std::string hdr = "{\"" + tensor_name + "\":{\"dtype\":\"F32\",\"shape\":" + shape_str
                        + ",\"data_offsets\":[0," + std::to_string(byte_len) + "]}}";
        uint64_t hdr_len = hdr.size();

        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot write safetensors: " + path);
        f.write(reinterpret_cast<const char*>(&hdr_len), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(byte_len));
    }

private:
    void close_all() noexcept {
        if (base_) {
#ifdef __linux__
            if (file_size_ > 0) {
                (void)::madvise(const_cast<uint8_t*>(base_), file_size_, MADV_DONTNEED);
            }
#endif
            ::munmap(const_cast<uint8_t*>(base_), file_size_);
            base_ = nullptr;
        }
        if (fd_ >= 0) {
#ifdef __linux__
            (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
            ::close(fd_);
            fd_ = -1;
        }
    }

    std::string path_;
    int fd_ = -1;
    size_t file_size_ = 0;
    const uint8_t* base_ = nullptr;
    const uint8_t* data_base_ = nullptr;
    size_t data_bytes_ = 0;
    std::unordered_map<std::string, SafetensorMeta> metas_;
};

// Multi-Shard Safetensors Index (`model.safetensors.index.json`)
// Guarantees <= 2 open shard `mmap`s at any time, cross-shard `.scale` resolution,
// strict `I8` MXFP4 disambiguation, and fail-closed missing-shard diagnostics.
class MultiShardSafetensorsIndex {
public:
    static constexpr size_t kMaxOpenMmaps = 2;

    struct IndexedEntry {
        size_t shard_idx = 0;
        SafetensorMeta meta;
    };

    MultiShardSafetensorsIndex() = default;
    explicit MultiShardSafetensorsIndex(const std::string& path) { open(path); }

    void open(const std::string& path) {
        namespace fs = std::filesystem;
        clear();
        const fs::path p(path);
        fs::path base_dir;
        fs::path index_file;

        if (fs::is_directory(p)) {
            base_dir = p;
            if (fs::exists(p / "model.safetensors.index.json")) {
                index_file = p / "model.safetensors.index.json";
            }
        } else if (p.filename() == "model.safetensors.index.json" || p.extension() == ".json") {
            index_file = p;
            base_dir = p.parent_path();
        } else if (fs::exists(p)) {
            // Single safetensors file
            shard_paths_.push_back(p.string());
            shard_filename_to_idx_[p.filename().string()] = 0;
            auto metas = SafetensorsReader::read_header_only(p.string());
            for (auto& kv : metas) {
                weight_map_[kv.first] = p.filename().string();
                entries_[kv.first] = IndexedEntry{0, std::move(kv.second)};
            }
            return;
        } else {
            throw std::runtime_error("Safetensors path does not exist: " + path);
        }

        if (!index_file.empty()) {
            std::ifstream ifs(index_file);
            if (!ifs) throw std::runtime_error("Cannot open safetensors index: " + index_file.string());
            std::string js((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            if (!json_detail::parse_index_json(js, weight_map_, metadata_total_size_)) {
                throw std::runtime_error("Corrupt safetensors index JSON: " + index_file.string());
            }
            std::vector<std::string> unique_files;
            for (const auto& kv : weight_map_) {
                if (shard_filename_to_idx_.find(kv.second) == shard_filename_to_idx_.end()) {
                    const size_t idx = unique_files.size();
                    shard_filename_to_idx_[kv.second] = idx;
                    unique_files.push_back(kv.second);
                }
            }
            std::sort(unique_files.begin(), unique_files.end());
            shard_filename_to_idx_.clear();
            shard_paths_.reserve(unique_files.size());
            for (size_t i = 0; i < unique_files.size(); ++i) {
                shard_filename_to_idx_[unique_files[i]] = i;
                shard_paths_.push_back((base_dir / unique_files[i]).string());
            }
            // Read only JSON headers from existing shards (never fails open before missing shard is accessed,
            // OR records missing shards fail-closed on access / validation)
            for (size_t si = 0; si < shard_paths_.size(); ++si) {
                if (!fs::exists(shard_paths_[si])) {
                    missing_shards_.push_back(shard_paths_[si]);
                    continue;
                }
                auto metas = SafetensorsReader::read_header_only(shard_paths_[si]);
                for (auto& kv : metas) {
                    entries_[kv.first] = IndexedEntry{si, std::move(kv.second)};
                }
            }
        } else {
            // Directory scan for *.safetensors
            std::vector<fs::path> files;
            for (const auto& de : fs::directory_iterator(base_dir)) {
                if (de.is_regular_file() && de.path().extension() == ".safetensors") {
                    files.push_back(de.path());
                }
            }
            std::sort(files.begin(), files.end());
            if (files.empty()) throw std::runtime_error("No .safetensors files in: " + base_dir.string());
            for (size_t i = 0; i < files.size(); ++i) {
                shard_paths_.push_back(files[i].string());
                shard_filename_to_idx_[files[i].filename().string()] = i;
                auto metas = SafetensorsReader::read_header_only(files[i].string());
                for (auto& kv : metas) {
                    weight_map_[kv.first] = files[i].filename().string();
                    entries_[kv.first] = IndexedEntry{i, std::move(kv.second)};
                }
            }
        }
    }

    void clear() {
        release_all_mmaps();
        shard_paths_.clear();
        missing_shards_.clear();
        shard_filename_to_idx_.clear();
        weight_map_.clear();
        entries_.clear();
        metadata_total_size_ = 0;
    }

    size_t shard_count() const noexcept { return shard_paths_.size(); }
    size_t tensor_count() const noexcept { return entries_.size(); }
    size_t weight_map_count() const noexcept { return weight_map_.size(); }
    uint64_t metadata_total_size() const noexcept { return metadata_total_size_; }
    const std::vector<std::string>& shard_paths() const noexcept { return shard_paths_; }
    const std::vector<std::string>& missing_shards() const noexcept { return missing_shards_; }
    const std::unordered_map<std::string, IndexedEntry>& entries() const noexcept { return entries_; }

    size_t open_mmap_count() const noexcept {
        std::lock_guard<std::mutex> lk(cache_mtx_);
        return lru_readers_.size();
    }

    void release_all_mmaps() noexcept {
        std::lock_guard<std::mutex> lk(cache_mtx_);
        lru_readers_.clear();
    }

    bool has_tensor(const std::string& name) const noexcept {
        return entries_.find(name) != entries_.end();
    }

    const IndexedEntry* find_entry(const std::string& name) const noexcept {
        auto it = entries_.find(name);
        return (it != entries_.end()) ? &it->second : nullptr;
    }

    std::string find_sibling_scale_name(const std::string& name) const {
        for (const auto& c : SafetensorsReader::candidate_scale_names(name)) {
            if (entries_.find(c) != entries_.end() || weight_map_.find(c) != weight_map_.end()) return c;
        }
        return "";
    }

    std::string find_secondary_scale_name(const std::string& name) const {
        for (const auto& c : SafetensorsReader::candidate_secondary_scale_names(name)) {
            if (entries_.find(c) != entries_.end() || weight_map_.find(c) != weight_map_.end()) return c;
        }
        return "";
    }

    bool is_packed_fp4_tensor(const SafetensorMeta& m) const noexcept {
        if (m.dtype == "F4_E2M1") return true;
        if ((m.dtype == "U8" || m.dtype == "I8") && !SafetensorsReader::is_scale_helper_tensor(m.name)) {
            const std::string sname = find_sibling_scale_name(m.name);
            if (sname.empty()) return false;
            auto it = entries_.find(sname);
            if (it == entries_.end()) return false;
            return is_mxfp4_scale_shape_match(m, it->second.meta);
        }
        return false;
    }

    std::vector<size_t> logical_shape_checked(const SafetensorMeta& m) const {
        std::vector<size_t> sh = m.shape;
        if (is_packed_fp4_tensor(m) && !sh.empty()) {
            sh.back() *= 2;
        }
        return sh;
    }

    // Zero-allocation reusable-buffer row-slice reader (parallelized over rows via CCXThreadPool when numel >= 262144)
    bool read_tensor_rows_f32_into(
        const std::string& name,
        size_t r0,
        size_t rcnt,
        float* dst,
        bool allow_parallel = true,
        bool evict_after_read = true
    ) const {
        if (!dst || rcnt == 0) return false;
        try {
            TensorDecodeCtx ctx{};
            if (!resolve_tensor_decode_ctx(name, ctx, /*throw_on_missing=*/false)) return false;
            if (r0 >= ctx.total_rows) return false;
            const size_t actual_rcnt = std::min(rcnt, ctx.total_rows - r0);
            if (actual_rcnt == 0) return false;
            SafetensorsReader::decode_and_fuse_rows_ptr(
                *ctx.m, ctx.src, ctx.is_fp4, ctx.sm, ctx.ssrc, ctx.g2, ctx.has_g2,
                ctx.lshape, ctx.total_rows, r0, actual_rcnt, ctx.cols, ctx.raw_cols, dst, allow_parallel);
            if (evict_after_read) {
                if (ctx.primary_rdr) {
                    ctx.primary_rdr->evict_tensor_row_slice_pages(*ctx.m, ctx.total_rows, r0, actual_rcnt);
                }
                if (ctx.scale_rdr && ctx.sm && (r0 + actual_rcnt >= ctx.total_rows)) {
                    ctx.scale_rdr->evict_tensor_meta_pages(*ctx.sm);
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }

    // Streaming row-slice API [row_lo, row_hi) with zero full-tensor allocation
    bool read_tensor_fp32_rows(
        const std::string& name,
        size_t row_lo,
        size_t row_hi,
        float* dst,
        bool allow_parallel = true,
        bool evict_after_read = true
    ) const {
        if (!dst || row_hi < row_lo) return false;
        if (row_hi == row_lo) return has_tensor(name);
        return read_tensor_rows_f32_into(name, row_lo, row_hi - row_lo, dst, allow_parallel, evict_after_read);
    }

    // Zero-allocation reusable-buffer full-tensor reader (parallelized over rows via CCXThreadPool when numel >= 262144)
    bool read_tensor_f32_into(
        const std::string& name,
        float* dst,
        size_t dst_cap,
        bool allow_parallel = true,
        bool evict_after_read = true
    ) const {
        if (!dst) return false;
        try {
            TensorDecodeCtx ctx{};
            if (!resolve_tensor_decode_ctx(name, ctx, /*throw_on_missing=*/false)) return false;
            const size_t need = ctx.total_rows * ctx.cols;
            if (dst_cap < need) return false;
            if (need == 0) return true;
            SafetensorsReader::decode_and_fuse_rows_ptr(
                *ctx.m, ctx.src, ctx.is_fp4, ctx.sm, ctx.ssrc, ctx.g2, ctx.has_g2,
                ctx.lshape, ctx.total_rows, 0, ctx.total_rows, ctx.cols, ctx.raw_cols, dst, allow_parallel);
            if (evict_after_read) {
                if (ctx.primary_rdr) ctx.primary_rdr->evict_tensor_meta_pages(*ctx.m);
                if (ctx.scale_rdr && ctx.sm) ctx.scale_rdr->evict_tensor_meta_pages(*ctx.sm);
            }
            return true;
        } catch (...) {
            return false;
        }
    }

    // Reads ONLY `num_samples` evenly-strided rows from the mmap shard (Pass-0 MoE clustering without decoding all rows)
    bool read_tensor_strided_fingerprint(
        const std::string& name,
        size_t num_samples,
        std::vector<float>& out_fp,
        bool evict_after_read = true
    ) const {
        out_fp.clear();
        if (num_samples == 0) return false;
        try {
            TensorDecodeCtx ctx{};
            if (!resolve_tensor_decode_ctx(name, ctx, /*throw_on_missing=*/false)) return false;
            if (ctx.total_rows == 0 || ctx.cols == 0) return false;
            const size_t actual_samples = std::min(num_samples, ctx.total_rows);
            out_fp.resize(actual_samples * ctx.cols);
            for (size_t s = 0; s < actual_samples; ++s) {
                const size_t row_idx = (actual_samples == ctx.total_rows)
                    ? s
                    : (s * ctx.total_rows) / actual_samples;
                SafetensorsReader::decode_and_fuse_rows_ptr(
                    *ctx.m, ctx.src, ctx.is_fp4, ctx.sm, ctx.ssrc, ctx.g2, ctx.has_g2,
                    ctx.lshape, ctx.total_rows, row_idx, 1u, ctx.cols, ctx.raw_cols,
                    out_fp.data() + s * ctx.cols, /*allow_parallel=*/false);
            }
            if (evict_after_read) {
                if (ctx.primary_rdr) ctx.primary_rdr->evict_tensor_meta_pages(*ctx.m);
                if (ctx.scale_rdr && ctx.sm) ctx.scale_rdr->evict_tensor_meta_pages(*ctx.sm);
            }
            return true;
        } catch (...) {
            out_fp.clear();
            return false;
        }
    }

    // Zero-copy raw view into mmap-backed MXFP4 packed nibbles + sibling scale tensor
    bool get_mxfp4_raw_view(const std::string& name, Mxfp4RawView& out) const {
        out = Mxfp4RawView{};
        auto it = entries_.find(name);
        if (it == entries_.end()) return false;
        const IndexedEntry& entry = it->second;
        const SafetensorMeta& m = entry.meta;
        if (!is_packed_fp4_tensor(m)) return false;
        // Fall back if secondary tensor-wide scale is present (e.g. NVFP4)
        if (!find_secondary_scale_name(name).empty()) return false;

        auto lshape = logical_shape_checked(m);
        if (lshape.empty()) return false;
        size_t total_rows = 1, cols = 1;
        if (lshape.size() >= 2) {
            cols = lshape.back();
            for (size_t d = 0; d + 1 < lshape.size(); ++d) total_rows *= lshape[d];
        } else {
            cols = lshape[0];
        }
        if (total_rows == 0 || cols == 0 || m.shape.back() * 2u != cols) return false;
        if (total_rows > UINT32_MAX || cols > UINT32_MAX) return false;

        try {
            auto primary_rdr = get_shard_reader(entry.shard_idx);
            out.nib_data         = primary_rdr->raw_tensor_ptr(m);
            out.weight_shard_pin = primary_rdr;
            out.rows             = static_cast<uint32_t>(total_rows);
            out.cols             = static_cast<uint32_t>(cols);

            const std::string sname = find_sibling_scale_name(name);
            if (!sname.empty()) {
                auto sit = entries_.find(sname);
                if (sit == entries_.end()) {
                    out = Mxfp4RawView{};
                    return false;
                }
                const SafetensorMeta& sm = sit->second.meta;
                auto scale_rdr = (sit->second.shard_idx == entry.shard_idx)
                    ? primary_rdr
                    : get_shard_reader(sit->second.shard_idx);

                size_t sr = 1, sc = 1, bc = cols;
                if (sm.shape.size() >= 2) {
                    for (size_t d = 0; d + 1 < sm.shape.size(); ++d) sr *= sm.shape[d];
                    sc = std::max<size_t>(1, sm.shape.back());
                    if (sr != total_rows) {
                        out = Mxfp4RawView{};
                        return false;
                    }
                    bc = SafetensorsReader::infer_scale_blk(cols, sc);
                } else if (sm.shape.size() == 1 && sm.shape[0] == total_rows) {
                    bc = cols;
                } else {
                    out = Mxfp4RawView{};
                    return false;
                }

                if (sm.dtype == "F8_E8M0" || sm.dtype == "U8" || sm.dtype == "I8") {
                    out.scale_is_ue8m0 = true;
                    out.scale_data     = scale_rdr->raw_tensor_ptr(sm);
                    out.scale_f32      = nullptr;
                } else if (sm.dtype == "F32") {
                    out.scale_is_ue8m0 = false;
                    out.scale_data     = scale_rdr->raw_tensor_ptr(sm);
                    out.scale_f32      = reinterpret_cast<const float*>(out.scale_data);
                } else {
                    out = Mxfp4RawView{};
                    return false;
                }
                out.scale_block_cols = static_cast<uint32_t>(bc);
                out.scale_shard_pin  = scale_rdr;
            } else {
                out.scale_is_ue8m0   = false;
                out.scale_data       = nullptr;
                out.scale_f32        = nullptr;
                out.scale_block_cols = static_cast<uint32_t>(cols);
            }
        } catch (...) {
            out = Mxfp4RawView{};
            return false;
        }
        return out.valid();
    }

    AlignedVec<float> read_tensor_rows_f32(const std::string& name, size_t row_start, size_t row_count) const {
        TensorDecodeCtx ctx{};
        resolve_tensor_decode_ctx(name, ctx, /*throw_on_missing=*/true);
        if (row_start >= ctx.total_rows) return {};
        const size_t rcnt = std::min(row_count, ctx.total_rows - row_start);
        AlignedVec<float> out(rcnt * ctx.cols);
        SafetensorsReader::decode_and_fuse_rows_ptr(
            *ctx.m, ctx.src, ctx.is_fp4, ctx.sm, ctx.ssrc, ctx.g2, ctx.has_g2,
            ctx.lshape, ctx.total_rows, row_start, rcnt, ctx.cols, ctx.raw_cols, out.data(), true);
        return out;
    }

    AlignedVec<float> read_tensor_f32(const std::string& name) const {
        TensorDecodeCtx ctx{};
        resolve_tensor_decode_ctx(name, ctx, /*throw_on_missing=*/true);
        AlignedVec<float> out(ctx.total_rows * ctx.cols);
        SafetensorsReader::decode_and_fuse_rows_ptr(
            *ctx.m, ctx.src, ctx.is_fp4, ctx.sm, ctx.ssrc, ctx.g2, ctx.has_g2,
            ctx.lshape, ctx.total_rows, 0, ctx.total_rows, ctx.cols, ctx.raw_cols, out.data(), true);
        return out;
    }

    void read_tensor_dequantized_f32(
        const std::string& name,
        AlignedVec<float>& out_f32,
        std::vector<size_t>& out_shape
    ) const {
        auto it = entries_.find(name);
        if (it == entries_.end()) {
            auto wmit = weight_map_.find(name);
            if (wmit != weight_map_.end()) {
                throw std::runtime_error("Missing or unreadable shard '" + wmit->second + "' for tensor '" + name + "'");
            }
            throw std::runtime_error("Tensor not found in MultiShardSafetensorsIndex: " + name);
        }
        out_shape = logical_shape_checked(it->second.meta);
        out_f32 = read_tensor_f32(name);
    }

    bool try_read_tensor_dequantized_f32(
        const std::string& name,
        AlignedVec<float>& out_f32,
        std::vector<size_t>& out_shape,
        std::string& err_out
    ) const noexcept {
        try {
            read_tensor_dequantized_f32(name, out_f32, out_shape);
            return true;
        } catch (const std::exception& ex) {
            err_out = ex.what();
            return false;
        }
    }

    void advise_dontneed_range(size_t shard_idx, uint64_t file_off, uint64_t len) const noexcept {
        std::lock_guard<std::mutex> lk(cache_mtx_);
        for (const auto& item : lru_readers_) {
            if (item.shard_idx == shard_idx && item.reader) {
                item.reader->advise_dontneed_file_range(file_off, len);
                return;
            }
        }
    }

    void evict_tensor_pages(const std::string& name) const noexcept {
        try {
            auto it = entries_.find(name);
            if (it == entries_.end()) return;
            const IndexedEntry& entry = it->second;
            std::shared_ptr<SafetensorsReader> rdr;
            {
                std::lock_guard<std::mutex> lk(cache_mtx_);
                for (const auto& item : lru_readers_) {
                    if (item.shard_idx == entry.shard_idx && item.reader) {
                        rdr = item.reader;
                        break;
                    }
                }
            }
            if (rdr) {
                rdr->evict_tensor_meta_pages(entry.meta);
            }
            const std::string sname = find_sibling_scale_name(name);
            if (!sname.empty()) {
                auto sit = entries_.find(sname);
                if (sit != entries_.end()) {
                    std::shared_ptr<SafetensorsReader> srdr;
                    {
                        std::lock_guard<std::mutex> lk(cache_mtx_);
                        for (const auto& item : lru_readers_) {
                            if (item.shard_idx == sit->second.shard_idx && item.reader) {
                                srdr = item.reader;
                                break;
                            }
                        }
                    }
                    if (srdr) {
                        srdr->evict_tensor_meta_pages(sit->second.meta);
                    }
                }
            }
        } catch (...) {
        }
    }

    void advise_dontneed_shard(size_t shard_idx) const noexcept {
        std::lock_guard<std::mutex> lk(cache_mtx_);
        for (const auto& item : lru_readers_) {
            if (item.shard_idx == shard_idx && item.reader) {
                item.reader->advise_dontneed_all();
            }
        }
    }

    // Drop Linux page cache across all currently open shard mmaps
    void evict_page_cache() const noexcept {
        std::lock_guard<std::mutex> lk(cache_mtx_);
        for (const auto& item : lru_readers_) {
            if (item.reader) {
                item.reader->evict_page_cache();
            }
        }
    }

    // Drop Linux page cache for a specific shard index
    void evict_page_cache(size_t shard_idx) const noexcept {
        std::lock_guard<std::mutex> lk(cache_mtx_);
        for (const auto& item : lru_readers_) {
            if (item.shard_idx == shard_idx && item.reader) {
                item.reader->evict_page_cache();
                return;
            }
        }
        if (shard_idx < shard_paths_.size()) {
            SafetensorsReader::evict_file_page_cache(shard_paths_[shard_idx]);
        }
    }

    // Drop Linux page cache for a specific tensor (and sibling scale tensor, if any)
    void evict_page_cache(const std::string& tensor_name) const noexcept {
        evict_tensor_pages(tensor_name);
    }

private:
    struct TensorDecodeCtx {
        const SafetensorMeta* m = nullptr;
        const uint8_t* src = nullptr;
        const SafetensorMeta* sm = nullptr;
        const uint8_t* ssrc = nullptr;
        float g2 = 1.0f;
        bool has_g2 = false;
        bool is_fp4 = false;
        std::vector<size_t> lshape;
        size_t total_rows = 1;
        size_t cols = 1;
        size_t raw_cols = 1;
        std::shared_ptr<SafetensorsReader> primary_rdr;
        std::shared_ptr<SafetensorsReader> scale_rdr;
    };

    bool resolve_tensor_decode_ctx(
        const std::string& name,
        TensorDecodeCtx& ctx,
        bool throw_on_missing
    ) const {
        auto it = entries_.find(name);
        if (it == entries_.end()) {
            if (!throw_on_missing) return false;
            auto wmit = weight_map_.find(name);
            if (wmit != weight_map_.end()) {
                throw std::runtime_error("Missing or unreadable shard '" + wmit->second + "' for tensor '" + name + "'");
            }
            throw std::runtime_error("Tensor not found in MultiShardSafetensorsIndex: " + name);
        }
        const IndexedEntry& entry = it->second;
        ctx.m      = &entry.meta;
        ctx.is_fp4 = is_packed_fp4_tensor(*ctx.m);
        ctx.lshape = logical_shape_checked(*ctx.m);

        ctx.total_rows = 1;
        ctx.cols       = 1;
        ctx.raw_cols   = 1;
        if (ctx.lshape.size() >= 2) {
            ctx.cols     = ctx.lshape.back();
            ctx.raw_cols = ctx.m->shape.back();
            for (size_t d = 0; d + 1 < ctx.lshape.size(); ++d) ctx.total_rows *= ctx.lshape[d];
        } else if (!ctx.lshape.empty()) {
            ctx.cols     = ctx.lshape[0];
            ctx.raw_cols = ctx.m->shape[0];
        }

        ctx.primary_rdr = get_shard_reader(entry.shard_idx);
        ctx.src         = ctx.primary_rdr->raw_tensor_ptr(*ctx.m);

        if (ctx.m->dtype == "F8_E4M3" || ctx.m->dtype == "F8_E5M2" || ctx.is_fp4 || ctx.m->dtype == "I8") {
            const std::string sname = find_sibling_scale_name(name);
            if (!sname.empty()) {
                auto sit = entries_.find(sname);
                if (sit == entries_.end()) {
                    if (!throw_on_missing) return false;
                    auto wmit = weight_map_.find(sname);
                    const std::string shard_hint = (wmit != weight_map_.end()) ? wmit->second : "<unknown>";
                    throw std::runtime_error("Missing cross-shard scale tensor '" + sname +
                                             "' in shard '" + shard_hint + "' for '" + name + "'");
                }
                ctx.scale_rdr = (sit->second.shard_idx == entry.shard_idx)
                    ? ctx.primary_rdr
                    : get_shard_reader(sit->second.shard_idx);
                ctx.sm   = &sit->second.meta;
                ctx.ssrc = ctx.scale_rdr->raw_tensor_ptr(*ctx.sm);
            }
            const std::string s2name = find_secondary_scale_name(name);
            if (!s2name.empty()) {
                auto s2it = entries_.find(s2name);
                if (s2it == entries_.end()) {
                    if (!throw_on_missing) return false;
                    auto wmit = weight_map_.find(s2name);
                    const std::string shard_hint = (wmit != weight_map_.end()) ? wmit->second : "<unknown>";
                    throw std::runtime_error("Missing cross-shard secondary scale '" + s2name +
                                             "' in shard '" + shard_hint + "' for '" + name + "'");
                }
                auto s2_rdr = (s2it->second.shard_idx == entry.shard_idx)
                    ? ctx.primary_rdr
                    : get_shard_reader(s2it->second.shard_idx);
                auto s2v = s2_rdr->read_raw_f32(s2name);
                if (!s2v.empty() && std::isfinite(s2v[0])) {
                    ctx.g2     = s2v[0];
                    ctx.has_g2 = true;
                }
            }
        }
        return true;
    }

    struct CachedShard {
        size_t shard_idx = 0;
        std::shared_ptr<SafetensorsReader> reader;
    };

    std::shared_ptr<SafetensorsReader> get_shard_reader(size_t shard_idx) const {
        if (shard_idx >= shard_paths_.size()) {
            throw std::runtime_error("Invalid shard index in MultiShardSafetensorsIndex");
        }
        std::lock_guard<std::mutex> lk(cache_mtx_);
        for (size_t i = 0; i < lru_readers_.size(); ++i) {
            if (lru_readers_[i].shard_idx == shard_idx) {
                auto hit = lru_readers_[i];
                if (i != 0) {
                    lru_readers_.erase(lru_readers_.begin() + static_cast<std::ptrdiff_t>(i));
                    lru_readers_.insert(lru_readers_.begin(), hit);
                }
                return hit.reader;
            }
        }
        while (lru_readers_.size() >= kMaxOpenMmaps) {
            lru_readers_.pop_back();
        }
        auto rdr = std::make_shared<SafetensorsReader>(shard_paths_[shard_idx]);
        lru_readers_.insert(lru_readers_.begin(), CachedShard{shard_idx, rdr});
        return rdr;
    }

    std::vector<std::string> shard_paths_;
    std::vector<std::string> missing_shards_;
    std::unordered_map<std::string, size_t> shard_filename_to_idx_;
    std::unordered_map<std::string, std::string> weight_map_;
    std::unordered_map<std::string, IndexedEntry> entries_;
    uint64_t metadata_total_size_ = 0;
    mutable std::mutex cache_mtx_;
    mutable std::vector<CachedShard> lru_readers_;
};

using SafetensorsShardedIndex = MultiShardSafetensorsIndex;

} // namespace spectral::io
