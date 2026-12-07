#pragma once
// Spectral-Stream-CPP v18.0 — Canonical Quantization Tables, UE8M0/E2M1 Codecs & Endian-Safe Helpers
// Single source of truth for:
//   - MXFP4_E2M1_TABLE[16] and MXFP4_E2M1_X2_I8[16]
//   - e2m1_decode_nibble / e2m1_encode_nibble (NaN/Inf safe)
//   - UE8M0_TABLE[256], ue8m0_to_f32 (u==255 -> qNaN, u==0 -> 2^-127), f32_to_ue8m0 (!isfinite -> 255)
//   - Strict-aliasing-safe read_le<T> / write_le<T> (std::memcpy) and host endianness check

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace spectral::kernels {

// Canonical 16-entry OCP MXFP4 E2M1 LUT: +/-{0, 0.5, 1, 1.5, 2, 3, 4, 6}
inline constexpr std::array<float, 16> MXFP4_E2M1_TABLE = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// 2x integer representation for AVX2 vpshufb lane-clean nibble decode
inline constexpr std::array<int8_t, 16> MXFP4_E2M1_X2_I8 = {
     0,  1,  2,  3,  4,  6,  8,  12,
     0, -1, -2, -3, -4, -6, -8, -12
};

inline constexpr float e2m1_decode_nibble(uint8_t nibble) noexcept {
    return MXFP4_E2M1_TABLE[nibble & 0x0Fu];
}

// NaN/Inf-guarded OCP MXFP4 E2M1 nearest-level nibble encoder
inline uint8_t e2m1_encode_nibble(float v) noexcept {
    if (!std::isfinite(v)) {
        if (std::isnan(v)) return 0u;
        return (v < 0.0f) ? 15u : 7u; // Saturate +/-Inf to +/-6.0f
    }
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float av = std::abs(v);
    uint8_t best = 0u;
    float best_err = std::abs(av - MXFP4_E2M1_TABLE[0]);
    for (uint8_t i = 1u; i < 8u; ++i) {
        const float err = std::abs(av - MXFP4_E2M1_TABLE[i]);
        if (err < best_err) {
            best_err = err;
            best = i;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

// Static 256-entry OCP UE8M0 LUT:
//   - u == 255 -> quiet NaN
//   - u == 0   -> 2^-127 (IEEE-754 float32 subnormal 0x00400000)
//   - u in 1..254 -> 2^(u - 127)
inline constexpr std::array<float, 256> make_ue8m0_table() noexcept {
    std::array<float, 256> lut{};
    for (uint32_t e = 0u; e < 256u; ++e) {
        if (e == 255u) {
            lut[e] = std::numeric_limits<float>::quiet_NaN();
        } else if (e == 0u) {
            float f = 1.0f;
            for (int k = 0; k < 127; ++k) f *= 0.5f;
            lut[e] = f;
        } else {
            float f = 1.0f;
            if (e >= 127u) {
                for (uint32_t k = 127u; k < e; ++k) f *= 2.0f;
            } else {
                for (uint32_t k = e; k < 127u; ++k) f *= 0.5f;
            }
            lut[e] = f;
        }
    }
    return lut;
}

inline constexpr std::array<float, 256> UE8M0_TABLE = make_ue8m0_table();

// OCP UE8M0 -> FP32 scale decoder (u == 255 -> qNaN, u == 0 -> 2^-127, 1..254 -> 2^(u-127))
inline float ue8m0_to_f32(uint8_t u) noexcept {
    if (u == 255u) return std::numeric_limits<float>::quiet_NaN();
    if (u == 0u)   return std::ldexp(1.0f, -127);
    const uint32_t bits = static_cast<uint32_t>(u) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

// OCP FP32 block max_abs -> UE8M0 encoder (traps !std::isfinite(max_abs) -> 255u)
inline uint8_t f32_to_ue8m0(float max_abs, float target_max = 6.0f) noexcept {
    if (!std::isfinite(max_abs) || !std::isfinite(target_max) || target_max <= 0.0f) {
        return 255u;
    }
    if (max_abs <= 0.0f) {
        return 0u;
    }
    const float sc = max_abs / target_max;
    if (!std::isfinite(sc)) {
        return 255u;
    }
    int exp2 = 0;
    const float m = std::frexp(sc, &exp2);
    // frexp returns m in [0.5, 1.0) with sc = m * 2^exp2, so 2^exp2 >= sc;
    // when m == 0.5 exactly, sc == 2^(exp2 - 1), so decrement exp2 to avoid 2x over-scaling.
    if (m == 0.5f) {
        --exp2;
    }
    const int biased = std::clamp(exp2 + 127, 0, 254);
    return static_cast<uint8_t>(biased);
}

// Compile-time host endianness query
inline constexpr bool is_little_endian_host() noexcept {
    return std::endian::native == std::endian::little;
}

// Strict-aliasing-safe little-endian typed load/store via std::memcpy
template <typename T>
inline T read_le(const uint8_t* ptr) noexcept {
    static_assert(std::is_trivially_copyable_v<T>, "read_le requires trivially copyable T");
    T val{};
    std::memcpy(&val, ptr, sizeof(T));
    return val;
}

template <typename T>
inline void write_le(uint8_t* ptr, const T& val) noexcept {
    static_assert(std::is_trivially_copyable_v<T>, "write_le requires trivially copyable T");
    std::memcpy(ptr, &val, sizeof(T));
}

} // namespace spectral::kernels
