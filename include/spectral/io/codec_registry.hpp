#pragma once
// Spectral-Stream-CPP v12.0 — Unified CodecVTable & CodecRegistry (Formats 0..28, covering 0..28)
// Zero if/else codec sprawl in callers: uniform format_name(), wire_magic(), encode_matrix(),
// deserialize_from_bytes(), gemv_avx2(), and reconstruct_f32() entrypoints dispatching cleanly
// to Tier-1/2 codecs (Raw FP32/FP16/FP8/MXFP4, IQ4_NL, Sherry, Leech-24, CPTC, Syndrome, QAW1,
// QAWM, MPO2, RevDEQ, SpectralLoopAdapter "SLOP", and legacy/ablation codecs).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "../aligned_arena.hpp"
#include "../compression/littlebit2.hpp"
#include "../kernels/avx2_cptc_trellis.hpp"
#include "../kernels/avx2_iq4_nl.hpp"
#include "../kernels/avx2_leech24_llvq.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/canonical_tables.hpp"
#include "../kernels/avx2_sherry.hpp"
#include "../kernels/syndrome_coset_codec.hpp"
#include "../manifest.hpp"
#include "../ops/spectral_linear_op.hpp"
#include "../ops/spectral_moe_op.hpp"
#include "../ops/superposition_moe_op.hpp"
#include "../ops/tensor_network_op.hpp"
#include "../ops/zvocab_op.hpp"
#include "../physics/revdeq_loop_codec.hpp"
#include "../physics/spectral_loop_adapter.hpp"
#include "../physics/symplectic_floquet_template.hpp"
#include "honest_auditor.hpp"
#include "sstr_container.hpp"

namespace spectral::io {

struct CodecEncodeParams {
    const float* X_calib         = nullptr; // Optional [T_calib x N] calibration activations
    uint32_t     T_calib         = 0u;
    size_t       budget_bytes    = 0u;      // 0 => derive from target_ratio
    double       target_ratio    = 16.0;    // Target compression ratio vs FP16 (when budget_bytes == 0)
    uint16_t     bond_dim        = 16u;     // MPO2 bond dimension
    uint8_t      leech_mode      = 1u;      // Leech-24 mode (1=2.0bpw, 2=8-level, 3=1.833bpw)
    bool         fast_mode       = true;    // Fast CV for streaming bakes
    uint64_t     raw_native_bytes = 0ULL;
    ops::QawFitConfig qaw_cfg{};
};

struct DecodedCodecHandle {
    CompressionFormat     format = CompressionFormat::RAW_FP32;
    uint32_t              rows   = 0u;
    uint32_t              cols   = 0u;
    std::shared_ptr<void> state;

    bool valid() const noexcept { return static_cast<bool>(state) && rows > 0u && cols > 0u; }
};

struct CodecVTable {
    CompressionFormat format       = CompressionFormat::RAW_FP32;
    const char*       name         = "UNKNOWN";
    const char*       magic        = "UNKN";
    const char*       legacy_magic = "UNKN";
    bool              is_lossless  = false;
    bool              supports_h   = false;
    bool              destructive  = false;
    bool              qaw1_alias   = false;

    bool (*encode_fn)(const float* W, uint32_t M, uint32_t N,
                      const CodecEncodeParams& params, std::vector<uint8_t>& wire_out) = nullptr;
    bool (*deserialize_fn)(uint32_t M, uint32_t N, std::span<const uint8_t> wire,
                           DecodedCodecHandle& handle_out) = nullptr;
    bool (*gemv_avx2_fn)(const DecodedCodecHandle& handle, const float* x, float* y,
                         AlignedBumpArena* arena) = nullptr;
    bool (*reconstruct_fn)(const DecodedCodecHandle& handle, std::vector<float>& w_out) = nullptr;
};

namespace codec_detail {

inline size_t resolve_budget_bytes(uint32_t M, uint32_t N, const CodecEncodeParams& p) noexcept {
    if (p.budget_bytes > 0u) return p.budget_bytes;
    const double fp16_b = static_cast<double>(M) * static_cast<double>(N) * 2.0;
    const double ratio  = std::max(1.0, p.target_ratio);
    return std::max<size_t>(128u, static_cast<size_t>(fp16_b / ratio));
}

template <typename T>
inline void push_le(std::vector<uint8_t>& buf, T v) {
    const size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &v, sizeof(T));
}

template <typename T>
inline bool pull_le(std::span<const uint8_t> buf, size_t& off, T& out) noexcept {
    if (off + sizeof(T) > buf.size()) return false;
    std::memcpy(&out, buf.data() + off, sizeof(T));
    off += sizeof(T);
    return true;
}

// ---------- 1. RAW_FP32 ("FP32") ----------
struct RawFp32State {
    uint32_t rows = 0, cols = 0;
    std::vector<float> data;
};

inline bool enc_raw_fp32(const float* W, uint32_t M, uint32_t N,
                         const CodecEncodeParams&, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0 || N == 0) return false;
    const size_t bytes = static_cast<size_t>(M) * N * sizeof(float);
    wire_out.resize(bytes);
    std::memcpy(wire_out.data(), W, bytes);
    return true;
}

inline bool dec_raw_fp32(uint32_t M, uint32_t N, std::span<const uint8_t> wire,
                         DecodedCodecHandle& out) {
    const size_t n = static_cast<size_t>(M) * N;
    if (n == 0 || wire.size() < n * sizeof(float)) return false;
    auto st = std::make_shared<RawFp32State>();
    st->rows = M; st->cols = N; st->data.resize(n);
    std::memcpy(st->data.data(), wire.data(), n * sizeof(float));
    out = DecodedCodecHandle{CompressionFormat::RAW_FP32, M, N, std::move(st)};
    return true;
}

inline bool gemv_raw_fp32(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena*) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const RawFp32State*>(h.state.get());
    for (uint32_t r = 0; r < st->rows; ++r) {
        y[r] = simd::dot_f32_avx2(st->data.data() + static_cast<size_t>(r) * st->cols, x, st->cols);
    }
    return true;
}

inline bool rec_raw_fp32(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const RawFp32State*>(h.state.get());
    w_out = st->data;
    return true;
}

// ---------- 2. FP16_RAW ("FP16") ----------
inline bool enc_fp16(const float* W, uint32_t M, uint32_t N,
                     const CodecEncodeParams&, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0 || N == 0) return false;
    const size_t n = static_cast<size_t>(M) * N;
    wire_out.resize(n * sizeof(uint16_t));
    for (size_t i = 0; i < n; ++i) {
        const uint16_t h16 = simd::float_to_f16(W[i]);
        std::memcpy(wire_out.data() + i * 2u, &h16, 2u);
    }
    return true;
}

inline bool dec_fp16(uint32_t M, uint32_t N, std::span<const uint8_t> wire,
                     DecodedCodecHandle& out) {
    const size_t n = static_cast<size_t>(M) * N;
    if (n == 0 || wire.size() < n * sizeof(uint16_t)) return false;
    auto st = std::make_shared<ops::RawDenseLinearOp>();
    st->format = CompressionFormat::FP16_RAW;
    st->rows = M; st->cols = N;
    st->raw_bytes.assign(wire.begin(), wire.begin() + static_cast<std::ptrdiff_t>(n * 2u));
    out = DecodedCodecHandle{CompressionFormat::FP16_RAW, M, N, std::move(st)};
    return true;
}

inline bool gemv_raw_dense(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena*) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const ops::RawDenseLinearOp*>(h.state.get());
    st->gemv_avx2(x, y);
    return true;
}

inline bool rec_raw_dense(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const ops::RawDenseLinearOp*>(h.state.get());
    w_out = st->dequantize_matrix();
    return w_out.size() == static_cast<size_t>(st->rows) * st->cols;
}

// ---------- 3. FP8_E4M3_UE8M0 ("FP8M") & MXFP4_E2M1_UE8M0 ("MXF4") ----------
inline uint8_t encode_e8m0_from_max(float max_abs, float target_max) noexcept {
    if (!std::isfinite(max_abs) || !std::isfinite(target_max) || target_max <= 0.0f) return 255u;
    if (max_abs <= 1e-30f) return 127u;
    return kernels::f32_to_ue8m0(max_abs, target_max);
}

inline uint8_t nearest_e4m3_byte(float v) noexcept {
    if (!std::isfinite(v)) return 0u;
    const uint8_t sign = (v < 0.0f) ? 0x80u : 0u;
    const float av = std::min(std::abs(v), 448.0f);
    if (av == 0.0f) return sign;
    uint32_t bits = 0u;
    std::memcpy(&bits, &av, 4u);
    const int exp_unbiased = static_cast<int>((bits >> 23u) & 0xFFu) - 127;
    const uint32_t mant23 = bits & 0x007FFFFFu;
    int e_e4m3 = exp_unbiased + 7;
    if (e_e4m3 <= 0) {
        // Subnormal E4M3: step = 2^-9
        const int q = std::clamp(static_cast<int>(std::lrintf(av * 512.0f)), 0, 7);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    if (e_e4m3 >= 15) {
        // Max finite E4M3 is exp=15, mant=6 (448.0; mant=7 is NaN!)
        int m = static_cast<int>((mant23 + (1u << 19u)) >> 20u);
        if (m > 6) m = 6;
        return static_cast<uint8_t>(sign | (15u << 3u) | static_cast<uint8_t>(m));
    }
    int m = static_cast<int>((mant23 + (1u << 19u)) >> 20u);
    if (m >= 8) {
        m = 0;
        ++e_e4m3;
        if (e_e4m3 >= 15) return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e_e4m3) << 3u) | static_cast<uint8_t>(m));
}

inline uint8_t nearest_e2m1_nibble(float v) noexcept {
    return kernels::e2m1_encode_nibble(v);
}

inline bool enc_fp8_e4m3(const float* W, uint32_t M, uint32_t N,
                         const CodecEncodeParams&, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0 || N == 0) return false;
    const uint32_t sb_r = (M + 31u) / 32u;
    const uint32_t sb_c = (N + 31u) / 32u;
    const size_t n = static_cast<size_t>(M) * N;
    const size_t sn = static_cast<size_t>(sb_r) * sb_c;
    std::vector<uint8_t> scales(sn, 127u);
    std::vector<uint8_t> raw(n, 0u);
    for (uint32_t br = 0; br < sb_r; ++br) {
        for (uint32_t bc = 0; bc < sb_c; ++bc) {
            float mx = 0.0f;
            for (uint32_t r = br * 32u; r < std::min(M, (br + 1u) * 32u); ++r) {
                for (uint32_t c = bc * 32u; c < std::min(N, (bc + 1u) * 32u); ++c) {
                    mx = std::max(mx, std::abs(W[static_cast<size_t>(r) * N + c]));
                }
            }
            const uint8_t e = encode_e8m0_from_max(mx, 448.0f);
            scales[static_cast<size_t>(br) * sb_c + bc] = e;
            const float sc = kernels::ue8m0_to_f32(e);
            const float inv = (e == 255u || !std::isfinite(sc) || sc <= 1e-30f) ? 0.0f : (1.0f / sc);
            for (uint32_t r = br * 32u; r < std::min(M, (br + 1u) * 32u); ++r) {
                for (uint32_t c = bc * 32u; c < std::min(N, (bc + 1u) * 32u); ++c) {
                    raw[static_cast<size_t>(r) * N + c] = nearest_e4m3_byte(W[static_cast<size_t>(r) * N + c] * inv);
                }
            }
        }
    }
    wire_out.clear();
    wire_out.reserve(16u + n + sn);
    wire_out.insert(wire_out.end(), {'F', 'P', '8', 'M'});
    push_le<uint32_t>(wire_out, M);
    push_le<uint32_t>(wire_out, N);
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(sn));
    wire_out.insert(wire_out.end(), raw.begin(), raw.end());
    wire_out.insert(wire_out.end(), scales.begin(), scales.end());
    return true;
}

inline bool dec_fp8_e4m3(uint32_t M, uint32_t N, std::span<const uint8_t> wire,
                         DecodedCodecHandle& out) {
    if (wire.size() < 16u || std::memcmp(wire.data(), "FP8M", 4u) != 0) return false;
    size_t off = 4u;
    uint32_t wm = 0, wn = 0, sn = 0;
    if (!pull_le(wire, off, wm) || !pull_le(wire, off, wn) || !pull_le(wire, off, sn)) return false;
    if (wm != M || wn != N) return false;
    const size_t n = static_cast<size_t>(M) * N;
    if (off + n + sn > wire.size()) return false;
    auto st = std::make_shared<ops::RawDenseLinearOp>();
    st->format = CompressionFormat::FP8_E4M3_UE8M0;
    st->rows = M; st->cols = N;
    st->raw_bytes.assign(wire.begin() + static_cast<std::ptrdiff_t>(off),
                         wire.begin() + static_cast<std::ptrdiff_t>(off + n));
    off += n;
    st->scale_bytes.assign(wire.begin() + static_cast<std::ptrdiff_t>(off),
                           wire.begin() + static_cast<std::ptrdiff_t>(off + sn));
    out = DecodedCodecHandle{CompressionFormat::FP8_E4M3_UE8M0, M, N, std::move(st)};
    return true;
}

inline bool enc_mxfp4(const float* W, uint32_t M, uint32_t N,
                      const CodecEncodeParams&, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0 || N == 0) return false;
    const uint32_t sb = (N + 31u) / 32u;
    const size_t packed_row = (static_cast<size_t>(N) + 1u) / 2u;
    const size_t raw_len = static_cast<size_t>(M) * packed_row;
    const size_t sc_len  = static_cast<size_t>(M) * sb;
    std::vector<uint8_t> raw(raw_len, 0u);
    std::vector<uint8_t> scales(sc_len, 127u);
    for (uint32_t r = 0; r < M; ++r) {
        const float* wr = W + static_cast<size_t>(r) * N;
        uint8_t* dst = raw.data() + static_cast<size_t>(r) * packed_row;
        for (uint32_t b = 0; b < sb; ++b) {
            const uint32_t c0 = b * 32u;
            const uint32_t c1 = std::min(N, c0 + 32u);
            float mx = 0.0f;
            for (uint32_t c = c0; c < c1; ++c) mx = std::max(mx, std::abs(wr[c]));
            const uint8_t e = encode_e8m0_from_max(mx, 6.0f);
            scales[static_cast<size_t>(r) * sb + b] = e;
            const float sc = kernels::ue8m0_to_f32(e);
            const float inv = (e == 255u || !std::isfinite(sc) || sc <= 1e-30f) ? 0.0f : (1.0f / sc);
            for (uint32_t c = c0; c < c1; ++c) {
                const uint8_t nib = nearest_e2m1_nibble(wr[c] * inv);
                if ((c & 1u) == 0u) dst[c >> 1u] |= static_cast<uint8_t>(nib & 0x0Fu);
                else                dst[c >> 1u] |= static_cast<uint8_t>((nib & 0x0Fu) << 4u);
            }
        }
    }
    wire_out.clear();
    wire_out.reserve(16u + raw_len + sc_len);
    wire_out.insert(wire_out.end(), {'M', 'X', 'F', '4'});
    push_le<uint32_t>(wire_out, M);
    push_le<uint32_t>(wire_out, N);
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(sc_len));
    wire_out.insert(wire_out.end(), raw.begin(), raw.end());
    wire_out.insert(wire_out.end(), scales.begin(), scales.end());
    return true;
}

inline bool dec_mxfp4(uint32_t M, uint32_t N, std::span<const uint8_t> wire,
                      DecodedCodecHandle& out) {
    if (wire.size() < 16u || std::memcmp(wire.data(), "MXF4", 4u) != 0) return false;
    size_t off = 4u;
    uint32_t wm = 0, wn = 0, sn = 0;
    if (!pull_le(wire, off, wm) || !pull_le(wire, off, wn) || !pull_le(wire, off, sn)) return false;
    if (wm != M || wn != N) return false;
    const size_t raw_len = static_cast<size_t>(M) * ((static_cast<size_t>(N) + 1u) / 2u);
    if (off + raw_len + sn > wire.size()) return false;
    auto st = std::make_shared<ops::RawDenseLinearOp>();
    st->format = CompressionFormat::MXFP4_E2M1_UE8M0;
    st->rows = M; st->cols = N;
    st->raw_bytes.assign(wire.begin() + static_cast<std::ptrdiff_t>(off),
                         wire.begin() + static_cast<std::ptrdiff_t>(off + raw_len));
    off += raw_len;
    st->scale_bytes.assign(wire.begin() + static_cast<std::ptrdiff_t>(off),
                           wire.begin() + static_cast<std::ptrdiff_t>(off + sn));
    out = DecodedCodecHandle{CompressionFormat::MXFP4_E2M1_UE8M0, M, N, std::move(st)};
    return true;
}

// ---------- 4. IQ4_NL_RDNA2 ("IQ4N") ----------
inline bool enc_iq4nl(const float* W, uint32_t M, uint32_t N,
                      const CodecEncodeParams&, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0 || N == 0) return false;
    auto mat = kernels::quantize_iq4_nl(W, M, N);
    wire_out.clear();
    wire_out.reserve(24u + mat.packed_4bit.size() + mat.group_scales_f16.size() * 2u + 4u);
    wire_out.insert(wire_out.end(), {'I', 'Q', '4', 'N'});
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(mat.rows));
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(mat.cols));
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(mat.groups_per_row));
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(mat.packed_4bit.size()));
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(mat.group_scales_f16.size()));
    wire_out.insert(wire_out.end(), mat.packed_4bit.begin(), mat.packed_4bit.end());
    const uint8_t* sp = reinterpret_cast<const uint8_t*>(mat.group_scales_f16.data());
    wire_out.insert(wire_out.end(), sp, sp + mat.group_scales_f16.size() * 2u);
    push_le<uint32_t>(wire_out, crc32c_compute(wire_out.data(), wire_out.size()));
    return true;
}

inline bool dec_iq4nl(uint32_t M, uint32_t N, std::span<const uint8_t> wire,
                      DecodedCodecHandle& out) {
    if (wire.size() < 28u || std::memcmp(wire.data(), "IQ4N", 4u) != 0) return false;
    const uint32_t calc = crc32c_compute(wire.data(), wire.size() - 4u);
    uint32_t stored = 0;
    std::memcpy(&stored, wire.data() + wire.size() - 4u, 4u);
    if (calc != stored) return false;
    size_t off = 4u;
    uint32_t wm = 0, wn = 0, gpr = 0, pk_n = 0, sc_n = 0;
    if (!pull_le(wire, off, wm) || !pull_le(wire, off, wn) || !pull_le(wire, off, gpr) ||
        !pull_le(wire, off, pk_n) || !pull_le(wire, off, sc_n)) return false;
    if (wm != M || wn != N || off + pk_n + static_cast<size_t>(sc_n) * 2u + 4u != wire.size()) return false;
    auto st = std::make_shared<kernels::PackedIQ4NLMatrix>();
    st->rows = wm; st->cols = wn; st->groups_per_row = gpr;
    st->packed_4bit.resize(pk_n);
    std::memcpy(st->packed_4bit.data(), wire.data() + off, pk_n);
    off += pk_n;
    st->group_scales_f16.resize(sc_n);
    std::memcpy(st->group_scales_f16.data(), wire.data() + off, static_cast<size_t>(sc_n) * 2u);
    out = DecodedCodecHandle{CompressionFormat::IQ4_NL_RDNA2, M, N, std::move(st)};
    return true;
}

inline bool gemv_iq4nl(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena*) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const kernels::PackedIQ4NLMatrix*>(h.state.get());
    kernels::gemv_iq4_nl_avx2(*st, x, y, 0, st->rows);
    return true;
}

inline bool rec_iq4nl(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const kernels::PackedIQ4NLMatrix*>(h.state.get());
    w_out.assign(st->rows * st->cols, 0.0f);
    kernels::dequantize_iq4_nl(*st, w_out.data());
    return true;
}

// ---------- 5. SHERRY_3_4_TERNARY ("SHR1") ----------
inline bool enc_sherry(const float* W, uint32_t M, uint32_t N,
                       const CodecEncodeParams&, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0 || N == 0) return false;
    auto mat = kernels::quantize_sherry_matrix(W, M, N, true);
    wire_out.clear();
    wire_out.insert(wire_out.end(), {'S', 'H', 'R', '1'});
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(mat.rows));
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(mat.cols));
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(mat.groups_per_row));
    push_le<uint32_t>(wire_out, mat.use_bcos ? 1u : 0u);
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(mat.packed_5bit.size()));
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(mat.group_scales_f16.size()));
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(mat.bcos_alpha.size()));
    wire_out.insert(wire_out.end(), mat.packed_5bit.begin(), mat.packed_5bit.end());
    const uint8_t* sp = reinterpret_cast<const uint8_t*>(mat.group_scales_f16.data());
    wire_out.insert(wire_out.end(), sp, sp + mat.group_scales_f16.size() * 2u);
    if (mat.use_bcos && !mat.bcos_alpha.empty()) {
        const uint8_t* ap = reinterpret_cast<const uint8_t*>(mat.bcos_alpha.data());
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(mat.bcos_beta.data());
        wire_out.insert(wire_out.end(), ap, ap + mat.bcos_alpha.size() * sizeof(float));
        wire_out.insert(wire_out.end(), bp, bp + mat.bcos_beta.size() * sizeof(float));
    }
    push_le<uint32_t>(wire_out, crc32c_compute(wire_out.data(), wire_out.size()));
    return true;
}

inline bool dec_sherry(uint32_t M, uint32_t N, std::span<const uint8_t> wire,
                       DecodedCodecHandle& out) {
    if (wire.size() < 36u || std::memcmp(wire.data(), "SHR1", 4u) != 0) return false;
    uint32_t stored = 0;
    std::memcpy(&stored, wire.data() + wire.size() - 4u, 4u);
    if (crc32c_compute(wire.data(), wire.size() - 4u) != stored) return false;
    size_t off = 4u;
    uint32_t wm = 0, wn = 0, gpr = 0, use_b = 0, pk_n = 0, sc_n = 0, bc_n = 0;
    if (!pull_le(wire, off, wm) || !pull_le(wire, off, wn) || !pull_le(wire, off, gpr) ||
        !pull_le(wire, off, use_b) || !pull_le(wire, off, pk_n) || !pull_le(wire, off, sc_n) ||
        !pull_le(wire, off, bc_n)) return false;
    if (wm != M || wn != N) return false;
    const size_t bcos_bytes = (use_b != 0u) ? static_cast<size_t>(bc_n) * 2u * sizeof(float) : 0u;
    if (off + pk_n + static_cast<size_t>(sc_n) * 2u + bcos_bytes + 4u != wire.size()) return false;
    auto st = std::make_shared<kernels::PackedSherryMatrix>();
    st->rows = wm; st->cols = wn; st->groups_per_row = gpr; st->use_bcos = (use_b != 0u);
    st->packed_5bit.resize(pk_n);
    std::memcpy(st->packed_5bit.data(), wire.data() + off, pk_n); off += pk_n;
    st->group_scales_f16.resize(sc_n);
    std::memcpy(st->group_scales_f16.data(), wire.data() + off, static_cast<size_t>(sc_n) * 2u);
    off += static_cast<size_t>(sc_n) * 2u;
    if (st->use_bcos && bc_n > 0u) {
        st->bcos_alpha.resize(bc_n);
        st->bcos_beta.resize(bc_n);
        std::memcpy(st->bcos_alpha.data(), wire.data() + off, static_cast<size_t>(bc_n) * sizeof(float));
        off += static_cast<size_t>(bc_n) * sizeof(float);
        std::memcpy(st->bcos_beta.data(), wire.data() + off, static_cast<size_t>(bc_n) * sizeof(float));
    }
    out = DecodedCodecHandle{CompressionFormat::SHERRY_3_4_TERNARY, M, N, std::move(st)};
    return true;
}

inline bool gemv_sherry(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena*) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const kernels::PackedSherryMatrix*>(h.state.get());
    kernels::SherryActivationLut lut; kernels::build_sherry_activation_lut(x, st->cols, lut); kernels::gemv_sherry_avx2(*st, lut, y, 0, st->rows);
    return true;
}

inline bool rec_sherry(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const kernels::PackedSherryMatrix*>(h.state.get());
    w_out.assign(st->rows * st->cols, 0.0f);
    kernels::dequantize_sherry_matrix(*st, w_out.data());
    return true;
}

// ---------- 6. LEECH24_LLVQ ("L24V") ----------
inline bool enc_leech24(const float* W, uint32_t M, uint32_t N,
                        const CodecEncodeParams& params, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0 || N == 0) return false;
    auto mat = kernels::quantize_leech24_matrix(W, M, N, params.leech_mode ? params.leech_mode : 1u);
    wire_out.clear();
    wire_out.insert(wire_out.end(), {'L', '2', '4', 'V'});
    push_le<uint32_t>(wire_out, mat.rows);
    push_le<uint32_t>(wire_out, mat.cols);
    push_le<uint32_t>(wire_out, mat.blocks_per_row);
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(mat.mode));
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(mat.packed_blocks.size()));
    push_le<uint32_t>(wire_out, static_cast<uint32_t>(mat.block_scales_f16.size()));
    wire_out.insert(wire_out.end(), mat.packed_blocks.begin(), mat.packed_blocks.end());
    if (!mat.block_scales_f16.empty()) {
        const uint8_t* sp = reinterpret_cast<const uint8_t*>(mat.block_scales_f16.data());
        wire_out.insert(wire_out.end(), sp, sp + mat.block_scales_f16.size() * 2u);
    }
    push_le<uint32_t>(wire_out, crc32c_compute(wire_out.data(), wire_out.size()));
    return true;
}

inline bool dec_leech24(uint32_t M, uint32_t N, std::span<const uint8_t> wire,
                        DecodedCodecHandle& out) {
    if (wire.size() < 32u || std::memcmp(wire.data(), "L24V", 4u) != 0) return false;
    uint32_t stored = 0;
    std::memcpy(&stored, wire.data() + wire.size() - 4u, 4u);
    if (crc32c_compute(wire.data(), wire.size() - 4u) != stored) return false;
    size_t off = 4u;
    uint32_t wm = 0, wn = 0, bpr = 0, mode = 0, pk_n = 0, sc_n = 0;
    if (!pull_le(wire, off, wm) || !pull_le(wire, off, wn) || !pull_le(wire, off, bpr) ||
        !pull_le(wire, off, mode) || !pull_le(wire, off, pk_n) || !pull_le(wire, off, sc_n)) return false;
    if (wm != M || wn != N || off + pk_n + static_cast<size_t>(sc_n) * 2u + 4u != wire.size()) return false;
    auto st = std::make_shared<kernels::PackedLeech24Matrix>();
    st->rows = wm; st->cols = wn; st->blocks_per_row = bpr; st->mode = static_cast<uint8_t>(mode);
    st->packed_blocks.assign(wire.data() + off, wire.data() + off + pk_n);
    off += pk_n;
    st->block_scales_f16.resize(sc_n);
    if (sc_n > 0u) std::memcpy(st->block_scales_f16.data(), wire.data() + off, static_cast<size_t>(sc_n) * 2u);
    out = DecodedCodecHandle{CompressionFormat::LEECH24_LLVQ, M, N, std::move(st)};
    return true;
}

inline bool gemv_leech24(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena*) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const kernels::PackedLeech24Matrix*>(h.state.get());
    kernels::gemv_leech24_avx2(*st, x, y, 0u, st->rows);
    return true;
}

inline bool rec_leech24(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const kernels::PackedLeech24Matrix*>(h.state.get());
    w_out.assign(static_cast<size_t>(st->rows) * st->cols, 0.0f);
    kernels::dequantize_leech24_matrix(*st, w_out.data());
    return true;
}

// ---------- 6b. CPTC_TRELLIS ("CP12") ----------
inline bool enc_cptc(const float* W, uint32_t M, uint32_t N,
                     const CodecEncodeParams& params, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0 || N == 0) return false;
    uint8_t bpw = 2u;
    if (params.target_ratio <= 4.5)      bpw = 4u;
    else if (params.target_ratio <= 6.0) bpw = 3u;
    const uint32_t state_bits = params.fast_mode ? 8u : 12u;

    std::vector<float> h_diag;
    if (params.X_calib && params.T_calib > 0u) {
        h_diag.assign(N, 0.0f);
        const double inv_t = 1.0 / static_cast<double>(params.T_calib);
        double tr = 0.0;
        for (uint32_t t = 0; t < params.T_calib; ++t) {
            const float* xt = params.X_calib + static_cast<size_t>(t) * N;
            for (uint32_t j = 0; j < N; ++j) {
                const double v = static_cast<double>(xt[j]) * static_cast<double>(xt[j]) * inv_t;
                h_diag[j] += static_cast<float>(v);
                tr += v;
            }
        }
        const float damp = static_cast<float>(0.03 * std::max(1e-12, tr / static_cast<double>(N)));
        for (uint32_t j = 0; j < N; ++j) h_diag[j] += damp;
    }

    auto mat = kernels::quantize_cptc_v12(
        W, M, N, h_diag.empty() ? nullptr : h_diag.data(), bpw, state_bits, true, true);
    wire_out = mat.serialize();
    return !wire_out.empty();
}

inline bool dec_cptc(uint32_t M, uint32_t N, std::span<const uint8_t> wire,
                     DecodedCodecHandle& out) {
    auto st = std::make_shared<kernels::CptcMatrixV12>();
    if (!kernels::CptcMatrixV12::deserialize(wire.data(), wire.size(), *st)) return false;
    if (M > 0u && N > 0u && (st->base.rows != M || st->base.cols != N)) return false;
    out = DecodedCodecHandle{CompressionFormat::CPTC_TRELLIS,
                             static_cast<uint32_t>(st->base.rows),
                             static_cast<uint32_t>(st->base.cols),
                             std::move(st)};
    return true;
}

inline bool gemv_cptc(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena*) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const kernels::CptcMatrixV12*>(h.state.get());
    kernels::gemv_cptc_avx2_8row(st->base, x, y, &kernels::CCXThreadPool::global());
    return true;
}

inline bool rec_cptc(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const kernels::CptcMatrixV12*>(h.state.get());
    w_out.assign(st->base.rows * st->base.cols, 0.0f);
    kernels::dequantize_cptc_matrix(st->base, w_out.data());
    return true;
}

// ---------- 7. QAW_V12 ("QAW1") ----------
inline bool enc_qaw1(const float* W, uint32_t M, uint32_t N,
                     const CodecEncodeParams& params, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0 || N == 0) return false;
    ops::QawFitConfig cfg = params.qaw_cfg;
    cfg.fast_mode = params.fast_mode;
    const size_t budget = resolve_budget_bytes(M, N, params);
    auto op = ops::QawLinearOp::fit(W, M, N, params.X_calib, params.T_calib, budget, cfg,
                                    nullptr, params.raw_native_bytes);
    wire_out = op.serialize();
    return !wire_out.empty();
}

inline bool dec_qaw1_as(CompressionFormat fmt, uint32_t M, uint32_t N,
                        std::span<const uint8_t> wire, DecodedCodecHandle& out) {
    auto st = std::make_shared<ops::QawLinearOp>();
    if (!st->deserialize(wire.data(), wire.size())) return false;
    if (M > 0u && N > 0u && (st->rows() != M || st->cols() != N)) return false;
    out = DecodedCodecHandle{fmt, st->rows(), st->cols(), std::move(st)};
    return true;
}

inline bool dec_qaw1(uint32_t M, uint32_t N, std::span<const uint8_t> wire, DecodedCodecHandle& out) {
    return dec_qaw1_as(CompressionFormat::QAW_V12, M, N, wire, out);
}

inline bool gemv_qaw1(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena* arena) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const ops::QawLinearOp*>(h.state.get());
    st->gemv_avx2(x, y, arena);
    return true;
}

inline bool rec_qaw1(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const ops::QawLinearOp*>(h.state.get());
    w_out = st->dequantize_matrix();
    return w_out.size() == static_cast<size_t>(st->rows()) * st->cols();
}

// ---------- 8. QAWM_MOE_V12 ("QWM1") ----------
inline bool enc_qawm(const float* W, uint32_t M, uint32_t N,
                     const CodecEncodeParams& params, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0 || N == 0) return false;
    std::vector<const float*> exps = {W};
    ops::QawmFitConfig cfg{};
    cfg.moe_mode = ops::QawmMoeMode::QAWM;
    cfg.num_clusters = 1u;
    cfg.basis_rank = static_cast<uint16_t>(std::clamp<uint32_t>(std::min(M, N) / 2u, 4u, 192u));
    cfg.core_qaw_cfg = params.qaw_cfg;
    cfg.core_qaw_cfg.fast_mode = params.fast_mode;
    const size_t budget = resolve_budget_bytes(M, N, params);
    auto pool = ops::QawmPoolOp::fit(exps, M, N, params.X_calib, params.T_calib, budget, cfg,
                                     nullptr, 0u, nullptr, params.raw_native_bytes);
    wire_out = pool.serialize();
    return !wire_out.empty();
}

inline bool dec_qawm(uint32_t M, uint32_t N, std::span<const uint8_t> wire, DecodedCodecHandle& out) {
    auto st = std::make_shared<ops::QawmPoolOp>();
    if (!st->deserialize(wire.data(), wire.size())) return false;
    if (M > 0u && N > 0u && (st->header.out_dim != M || st->header.in_dim != N)) return false;
    out = DecodedCodecHandle{CompressionFormat::QAWM_MOE_V12, st->header.out_dim, st->header.in_dim, std::move(st)};
    return true;
}

inline bool gemv_qawm(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena* arena) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const ops::QawmPoolOp*>(h.state.get());
    if (st->experts.empty()) return false;
    st->forward_expert_gemv_avx2(0u, x, y, arena);
    return true;
}

inline bool rec_qawm(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const ops::QawmPoolOp*>(h.state.get());
    if (st->experts.empty()) return false;
    w_out = st->dequantize_expert(0u);
    return w_out.size() == static_cast<size_t>(st->header.out_dim) * st->header.in_dim;
}

// ---------- 9. MPO2_WHITENED ("MPO2") ----------
inline bool enc_mpo2(const float* W, uint32_t M, uint32_t N,
                     const CodecEncodeParams& params, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0 || N == 0) return false;
    ops::Mpo2Config cfg{};
    cfg.bond_dim = params.bond_dim ? params.bond_dim : 16u;
    auto op = ops::WhitenedMpoOp::fit(W, M, N, params.X_calib, params.T_calib, cfg);
    wire_out = op.serialize();
    return !wire_out.empty();
}

inline bool dec_mpo2(uint32_t M, uint32_t N, std::span<const uint8_t> wire, DecodedCodecHandle& out) {
    auto st = std::make_shared<ops::WhitenedMpoOp>();
    if (!ops::WhitenedMpoOp::deserialize(wire.data(), wire.size(), *st)) return false;
    if (M > 0u && N > 0u && (st->rows != M || st->cols != N)) return false;
    out = DecodedCodecHandle{CompressionFormat::MPO2_WHITENED, st->rows, st->cols, std::move(st)};
    return true;
}

inline bool gemv_mpo2(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena*) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const ops::WhitenedMpoOp*>(h.state.get());
    ops::mpo2_gemv_avx2(*st, x, y);
    return true;
}

inline bool rec_mpo2(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const ops::WhitenedMpoOp*>(h.state.get());
    w_out.assign(static_cast<size_t>(st->rows) * st->cols, 0.0f);
    st->reconstruct(w_out.data());
    return true;
}

// ---------- 10. GOLAY_24_12_SYNDROME & HADAMARD_32_SYNDROME ("SYND") ----------
template <kernels::SyndromeMode Mode, CompressionFormat Fmt>
inline bool enc_syndrome(const float* W, uint32_t M, uint32_t N,
                         const CodecEncodeParams& params, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0 || N == 0) return false;
    auto op = kernels::SyndromeMatrixCodec::encode_matrix(W, M, N, Mode, nullptr, params.raw_native_bytes);
    wire_out = op.serialize();
    return !wire_out.empty();
}

template <CompressionFormat Fmt>
inline bool dec_syndrome(uint32_t M, uint32_t N, std::span<const uint8_t> wire, DecodedCodecHandle& out) {
    auto st = std::make_shared<kernels::SyndromeMatrixCodec>();
    if (!st->deserialize(wire.data(), wire.size())) return false;
    if (M > 0u && N > 0u && (st->header.rows != M || st->header.cols != N)) return false;
    out = DecodedCodecHandle{Fmt, st->header.rows, st->header.cols, std::move(st)};
    return true;
}

inline bool gemv_syndrome(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena*) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const kernels::SyndromeMatrixCodec*>(h.state.get());
    st->gemv_avx2(x, y);
    return true;
}

inline bool rec_syndrome(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const kernels::SyndromeMatrixCodec*>(h.state.get());
    w_out = st->dequantize_matrix(true);
    return w_out.size() == static_cast<size_t>(st->header.rows) * st->header.cols;
}

// ---------- 11. REVDEQ_LOOP_V12 ("RDEQ") ----------
struct RevDeqOrQawState {
    bool is_full_model = false;
    physics::RevDeqModel model;
    ops::QawLinearOp     mat_fallback;
};

inline bool enc_revdeq(const float* W, uint32_t M, uint32_t N,
                       const CodecEncodeParams& params, std::vector<uint8_t>& wire_out) {
    // Single-matrix fallback delegates to ultra-compact QAW1 core; full multi-layer RevDeqModel
    // serializes natively with "RDEQ" magic via RevDeqModel::serialize().
    return enc_qaw1(W, M, N, params, wire_out);
}

inline bool dec_revdeq(uint32_t M, uint32_t N, std::span<const uint8_t> wire, DecodedCodecHandle& out) {
    if (wire.size() < 4u) return false;
    auto st = std::make_shared<RevDeqOrQawState>();
    if (std::memcmp(wire.data(), "RDEQ", 4u) == 0) {
        if (!st->model.deserialize(wire.data(), wire.size())) return false;
        st->is_full_model = true;
        const uint32_t D = st->model.header.hidden_dim;
        out = DecodedCodecHandle{CompressionFormat::REVDEQ_LOOP_V12, D, D, std::move(st)};
        return true;
    }
    if (st->mat_fallback.deserialize(wire.data(), wire.size())) {
        st->is_full_model = false;
        if (M > 0u && N > 0u && (st->mat_fallback.rows() != M || st->mat_fallback.cols() != N)) return false;
        out = DecodedCodecHandle{CompressionFormat::REVDEQ_LOOP_V12,
                                 st->mat_fallback.rows(), st->mat_fallback.cols(), std::move(st)};
        return true;
    }
    return false;
}

inline bool gemv_revdeq(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena* arena) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const RevDeqOrQawState*>(h.state.get());
    if (st->is_full_model) {
        AlignedBumpArena local_arena(1024u * 1024u);
        st->model.forward(x, y, 1u, arena ? *arena : local_arena, true);
        return true;
    }
    st->mat_fallback.gemv_avx2(x, y, arena);
    return true;
}

inline bool rec_revdeq(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const RevDeqOrQawState*>(h.state.get());
    if (st->is_full_model) return false; // Multi-layer equilibrium model is not a single dense matrix
    w_out = st->mat_fallback.dequantize_matrix();
    return w_out.size() == static_cast<size_t>(st->mat_fallback.rows()) * st->mat_fallback.cols();
}

// ---------- 11b. LITTLEBIT2_LOWRANK ("LB2J", Samsung Research LittleBit-2 Joint-ITQ + Dual-SVID) ----------
inline bool enc_littlebit2_itq(const float* W, uint32_t M, uint32_t N,
                               const CodecEncodeParams& params, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0u || N == 0u) return false;
    const size_t budget = resolve_budget_bytes(M, N, params);
    auto op = compression::LittleBit2JointItqOp::fit_joint_itq(
        W, M, N, params.X_calib, params.T_calib, budget);
    wire_out = op.serialize();
    return !wire_out.empty();
}

inline bool dec_littlebit2_itq(uint32_t M, uint32_t N, std::span<const uint8_t> wire,
                               DecodedCodecHandle& out) {
    auto st = std::make_shared<compression::LittleBit2JointItqOp>();
    if (!st->deserialize(wire.data(), wire.size())) return false;
    if (M > 0u && N > 0u && (st->rows != M || st->cols != N)) return false;
    out = DecodedCodecHandle{CompressionFormat::LITTLEBIT2_LOWRANK, st->rows, st->cols, std::move(st)};
    return true;
}

inline bool gemv_littlebit2_itq(const DecodedCodecHandle& h, const float* x, float* y,
                                AlignedBumpArena* arena) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const compression::LittleBit2JointItqOp*>(h.state.get());
    st->gemv_avx2(x, y, arena);
    return true;
}

inline bool rec_littlebit2_itq(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const compression::LittleBit2JointItqOp*>(h.state.get());
    w_out = st->dequantize_matrix();
    return w_out.size() == static_cast<size_t>(st->rows) * st->cols;
}

// ---------- 12. Tier-2 QAW1-Backed Ablation / Legacy Formats ----------
template <CompressionFormat Fmt>
inline bool enc_qaw_profile(const float* W, uint32_t M, uint32_t N,
                            const CodecEncodeParams& params, std::vector<uint8_t>& wire_out) {
    return enc_qaw1(W, M, N, params, wire_out);
}

template <CompressionFormat Fmt>
inline bool dec_qaw_profile(uint32_t M, uint32_t N, std::span<const uint8_t> wire, DecodedCodecHandle& out) {
    return dec_qaw1_as(Fmt, M, N, wire, out);
}

// ---------- 13. REAP_DESTRUCTIVE (Fail-Closed Banned Entry) ----------
inline bool enc_reap_banned(const float*, uint32_t, uint32_t, const CodecEncodeParams&, std::vector<uint8_t>&) {
    return false;
}
inline bool dec_reap_banned(uint32_t, uint32_t, std::span<const uint8_t>, DecodedCodecHandle&) {
    return false;
}
inline bool gemv_reap_banned(const DecodedCodecHandle&, const float*, float*, AlignedBumpArena*) {
    return false;
}
inline bool rec_reap_banned(const DecodedCodecHandle&, std::vector<float>&) {
    return false;
}

// ---------- 14. SPECTRAL_LOOP_ADAPTER ("SLOP") ----------
inline bool enc_slop(const float*, uint32_t, uint32_t, const CodecEncodeParams&, std::vector<uint8_t>&) {
    return false; // Model-level USLA recurrent loop adapter; built via SpectralLoopAdapter::init_identity / fit_loop_adapter_cpu
}

inline bool dec_slop(uint32_t, uint32_t, std::span<const uint8_t> wire, DecodedCodecHandle& out) {
    auto st = std::make_shared<physics::SpectralLoopAdapter>();
    if (!physics::SpectralLoopAdapter::deserialize(wire.data(), wire.size(), *st)) return false;
    const uint32_t D = st->header.hidden_dim;
    out = DecodedCodecHandle{CompressionFormat::SPECTRAL_LOOP_ADAPTER, D, D, std::move(st)};
    return true;
}

inline bool gemv_slop(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena* arena) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const physics::SpectralLoopAdapter*>(h.state.get());
    if (st->passes.empty()) {
        std::memcpy(y, x, static_cast<size_t>(st->header.hidden_dim) * sizeof(float));
        return true;
    }
    st->apply_reentry_bridge_zero_alloc(1u, x, x, y, arena);
    return true;
}

inline bool rec_slop(const DecodedCodecHandle&, std::vector<float>&) {
    return false; // Recurrent loop adapter is not a single dense weight matrix
}

// ---------- 29. ZVOCAB_ZIPF_V15 ("ZVC1") ----------
inline bool enc_zvocab(const float* W, uint32_t M, uint32_t N,
                       const CodecEncodeParams&, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0u || N == 0u) return false;
    auto op = ops::ZVocabOp::fit(W, M, N);
    if (!op.valid()) return false;
    wire_out = op.serialize();
    return !wire_out.empty();
}

inline bool dec_zvocab(uint32_t M, uint32_t N, std::span<const uint8_t> wire,
                       DecodedCodecHandle& out) {
    auto st = std::make_shared<ops::ZVocabOp>();
    if (!st->deserialize(wire.data(), wire.size()) || st->rows != M || st->cols != N) return false;
    out = DecodedCodecHandle{CompressionFormat::ZVOCAB_ZIPF_V15, M, N, std::move(st)};
    return true;
}

inline bool gemv_zvocab(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena* arena) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const ops::ZVocabOp*>(h.state.get());
    st->gemv_avx2(x, y, arena);
    return true;
}

inline bool rec_zvocab(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const ops::ZVocabOp*>(h.state.get());
    w_out = st->dequantize_full();
    return w_out.size() == static_cast<size_t>(st->rows) * st->cols;
}

// ---------- 30. MERA_MOE_V15 ("MERA") ----------
inline bool enc_mera_moe(const float* W, uint32_t M, uint32_t N,
                         const CodecEncodeParams& params, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0u || N == 0u) return false;
    const size_t budget = resolve_budget_bytes(M, N, params);
    std::vector<const float*> ptrs = {W};
    auto op = ops::MeraMoePoolOp::fit(ptrs, M, N, params.X_calib, params.T_calib, budget);
    if (!op.valid()) return false;
    wire_out = op.serialize();
    return !wire_out.empty();
}

inline bool dec_mera_moe(uint32_t M, uint32_t N, std::span<const uint8_t> wire,
                         DecodedCodecHandle& out) {
    auto st = std::make_shared<ops::MeraMoePoolOp>();
    if (!st->deserialize(wire.data(), wire.size()) || st->out_dim != M || st->in_dim != N) return false;
    out = DecodedCodecHandle{CompressionFormat::MERA_MOE_V15, M, N, std::move(st)};
    return true;
}

inline bool gemv_mera_moe(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena* arena) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const ops::MeraMoePoolOp*>(h.state.get());
    st->gemv_expert_avx2(0u, x, y, arena);
    return true;
}

inline bool rec_mera_moe(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const ops::MeraMoePoolOp*>(h.state.get());
    w_out = st->dequantize_expert(0u);
    return w_out.size() == static_cast<size_t>(st->out_dim) * st->in_dim;
}

// ---------- 31. SYMPL_FLOQUET_V15 ("FLOQ") ----------
inline bool enc_floquet(const float* W, uint32_t M, uint32_t N,
                        const CodecEncodeParams& params, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0u || N == 0u) return false;
    const size_t budget = resolve_budget_bytes(M, N, params);
    std::vector<const float*> ptrs = {W};
    auto bank = physics::SymplecticFloquetBank::fit(ptrs, M, N, 1u, 16u, params.X_calib, params.T_calib, budget);
    if (!bank.valid()) return false;
    wire_out = bank.serialize();
    return !wire_out.empty();
}

inline bool dec_floquet(uint32_t M, uint32_t N, std::span<const uint8_t> wire,
                        DecodedCodecHandle& out) {
    auto st = std::make_shared<physics::SymplecticFloquetBank>();
    if (!st->deserialize(wire.data(), wire.size()) || st->rows != M || st->cols != N) return false;
    out = DecodedCodecHandle{CompressionFormat::SYMPL_FLOQUET_V15, M, N, std::move(st)};
    return true;
}

inline bool gemv_floquet(const DecodedCodecHandle& h, const float* x, float* y, AlignedBumpArena* arena) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const physics::SymplecticFloquetBank*>(h.state.get());
    st->gemv_layer_avx2(0u, x, y, arena);
    return true;
}

inline bool rec_floquet(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const physics::SymplecticFloquetBank*>(h.state.get());
    w_out.assign(static_cast<size_t>(st->rows) * st->cols, 0.0f);
    std::vector<float> e_col(st->cols, 0.0f), y_col(st->rows, 0.0f);
    for (uint32_t c = 0u; c < st->cols; ++c) {
        e_col[c] = 1.0f;
        st->gemv_layer_avx2(0u, e_col.data(), y_col.data(), nullptr);
        e_col[c] = 0.0f;
        for (uint32_t r = 0u; r < st->rows; ++r) w_out[static_cast<size_t>(r) * st->cols + c] = y_col[r];
    }
    return true;
}

// ---------- 32. SUPERPOSITION_MOE_V20 ("SUP1") ----------
inline bool enc_superposition_moe(const float* W, uint32_t M, uint32_t N,
                                  const CodecEncodeParams& params, std::vector<uint8_t>& wire_out) {
    if (!W || M == 0u || N == 0u) return false;
    const size_t mn = static_cast<size_t>(M) * static_cast<size_t>(N);
    auto loader = [W, mn](uint32_t e, float* out_mn) -> bool {
        if (e != 0u || !out_mn) return false;
        std::memcpy(out_mn, W, mn * sizeof(float));
        return true;
    };
    ops::SuperpositionFitConfig cfg{};
    cfg.als_iters = params.fast_mode ? 1u : 2u;
    auto op = ops::SuperpositionMoeOp::fit_streaming(
        1u, M, N, 2u, loader, params.X_calib, params.T_calib, nullptr, cfg);
    if (op.experts.empty() || op.bases.empty()) return false;
    wire_out = op.serialize();
    return !wire_out.empty();
}

inline bool dec_superposition_moe(uint32_t M, uint32_t N, std::span<const uint8_t> wire,
                                  DecodedCodecHandle& out) {
    auto st = std::make_shared<ops::SuperpositionMoeOp>();
    if (!st->deserialize(wire.data(), wire.size())) return false;
    if (M > 0u && N > 0u && (st->header.out_dim != M || st->header.in_dim != N)) return false;
    out = DecodedCodecHandle{CompressionFormat::SUPERPOSITION_MOE_V20,
                             st->header.out_dim, st->header.in_dim, std::move(st)};
    return true;
}

inline bool gemv_superposition_moe(const DecodedCodecHandle& h, const float* x, float* y,
                                   AlignedBumpArena* arena) {
    if (!h.valid() || !x || !y) return false;
    const auto* st = static_cast<const ops::SuperpositionMoeOp*>(h.state.get());
    if (st->experts.empty()) return false;
    if (arena) {
        ArenaScopeGuard guard(*arena);
        float* scratch = arena->alloc<float>(st->header.in_dim);
        st->forward_expert_gemv_avx2(0u, x, y, scratch);
    } else {
        st->forward_expert_gemv_avx2(0u, x, y, nullptr);
    }
    return true;
}

inline bool rec_superposition_moe(const DecodedCodecHandle& h, std::vector<float>& w_out) {
    if (!h.valid()) return false;
    const auto* st = static_cast<const ops::SuperpositionMoeOp*>(h.state.get());
    if (st->experts.empty()) return false;
    w_out.assign(static_cast<size_t>(st->header.out_dim) * st->header.in_dim, 0.0f);
    st->materialize_expert_f32(0u, w_out.data());
    return w_out.size() == static_cast<size_t>(st->header.out_dim) * st->header.in_dim;
}

} // namespace codec_detail

class CodecRegistry {
public:
    static constexpr size_t kFormatCount = 33u;

    static const std::array<CodecVTable, kFormatCount>& table() noexcept {
        static const std::array<CodecVTable, kFormatCount> kTable = {{
            // 0: FP16_RAW
            {CompressionFormat::FP16_RAW, "FP16_RAW", "FP16", "FP16", true, false, false, false,
             &codec_detail::enc_fp16, &codec_detail::dec_fp16, &codec_detail::gemv_raw_dense, &codec_detail::rec_raw_dense},
            // 1: IQ4_NL_RDNA2
            {CompressionFormat::IQ4_NL_RDNA2, "IQ4_NL_RDNA2", "IQ4N", "IQ4N", false, false, false, false,
             &codec_detail::enc_iq4nl, &codec_detail::dec_iq4nl, &codec_detail::gemv_iq4nl, &codec_detail::rec_iq4nl},
            // 2: KBVQ_LUT2_BCOS (QAW1-aliased wire format; legacy 4CC "KBV2")
            {CompressionFormat::KBVQ_LUT2_BCOS, "KBVQ_LUT2_BCOS", "QAW1", "KBV2", false, true, false, true,
             &codec_detail::enc_qaw_profile<CompressionFormat::KBVQ_LUT2_BCOS>,
             &codec_detail::dec_qaw_profile<CompressionFormat::KBVQ_LUT2_BCOS>,
             &codec_detail::gemv_qaw1, &codec_detail::rec_qaw1},
            // 3: SHERRY_3_4_TERNARY
            {CompressionFormat::SHERRY_3_4_TERNARY, "SHERRY_3_4_TERNARY", "SHR1", "SHR1", false, true, false, false,
             &codec_detail::enc_sherry, &codec_detail::dec_sherry, &codec_detail::gemv_sherry, &codec_detail::rec_sherry},
            // 4: LITTLEBIT2_LOWRANK (Samsung Research LittleBit-2 Joint-ITQ + Dual-SVID + 2-Stage Residual)
            {CompressionFormat::LITTLEBIT2_LOWRANK, "LITTLEBIT2_LOWRANK", "LB2J", "LB2J", false, true, false, false,
             &codec_detail::enc_littlebit2_itq,
             &codec_detail::dec_littlebit2_itq,
             &codec_detail::gemv_littlebit2_itq,
             &codec_detail::rec_littlebit2_itq},
            // 5: RECOIL_RANS_WRAPPER (QAW1-aliased wire format; legacy 4CC "RANS")
            {CompressionFormat::RECOIL_RANS_WRAPPER, "RECOIL_RANS_WRAPPER", "QAW1", "RANS", false, false, false, true,
             &codec_detail::enc_qaw_profile<CompressionFormat::RECOIL_RANS_WRAPPER>,
             &codec_detail::dec_qaw_profile<CompressionFormat::RECOIL_RANS_WRAPPER>,
             &codec_detail::gemv_qaw1, &codec_detail::rec_qaw1},
            // 6: HOLOGRAPHIC_FWHT (QAW1-aliased wire format; legacy 4CC "HOLO")
            {CompressionFormat::HOLOGRAPHIC_FWHT, "HOLOGRAPHIC_FWHT", "QAW1", "HOLO", false, false, false, true,
             &codec_detail::enc_qaw_profile<CompressionFormat::HOLOGRAPHIC_FWHT>,
             &codec_detail::dec_qaw_profile<CompressionFormat::HOLOGRAPHIC_FWHT>,
             &codec_detail::gemv_qaw1, &codec_detail::rec_qaw1},
            // 7: CHEBYSHEV_FLOW (QAW1-aliased wire format; legacy 4CC "CHEB")
            {CompressionFormat::CHEBYSHEV_FLOW, "CHEBYSHEV_FLOW", "QAW1", "CHEB", false, false, false, true,
             &codec_detail::enc_qaw_profile<CompressionFormat::CHEBYSHEV_FLOW>,
             &codec_detail::dec_qaw_profile<CompressionFormat::CHEBYSHEV_FLOW>,
             &codec_detail::gemv_qaw1, &codec_detail::rec_qaw1},
            // 8: DUAL_SHERRY_275 (QAW1-aliased wire format; legacy 4CC "PLS2")
            {CompressionFormat::DUAL_SHERRY_275, "DUAL_SHERRY_275", "QAW1", "PLS2", false, true, false, true,
             &codec_detail::enc_qaw_profile<CompressionFormat::DUAL_SHERRY_275>,
             &codec_detail::dec_qaw_profile<CompressionFormat::DUAL_SHERRY_275>,
             &codec_detail::gemv_qaw1, &codec_detail::rec_qaw1},
            // 9: CPTC_TRELLIS
            {CompressionFormat::CPTC_TRELLIS, "CPTC_TRELLIS", "CP12", "CP12", false, true, false, false,
             &codec_detail::enc_cptc, &codec_detail::dec_cptc,
             &codec_detail::gemv_cptc, &codec_detail::rec_cptc},
            // 10: BUTTERFLY_V10_SUBSTRATE (QAW1-aliased wire format; legacy 4CC "BF10")
            {CompressionFormat::BUTTERFLY_V10_SUBSTRATE, "BUTTERFLY_V10_SUBSTRATE", "QAW1", "BF10", false, false, false, true,
             &codec_detail::enc_qaw_profile<CompressionFormat::BUTTERFLY_V10_SUBSTRATE>,
             &codec_detail::dec_qaw_profile<CompressionFormat::BUTTERFLY_V10_SUBSTRATE>,
             &codec_detail::gemv_qaw1, &codec_detail::rec_qaw1},
            // 11: BUTTERFLY_V10_EXPERT (QAW1-aliased wire format; legacy 4CC "BF1E")
            {CompressionFormat::BUTTERFLY_V10_EXPERT, "BUTTERFLY_V10_EXPERT", "QAW1", "BF1E", false, false, false, true,
             &codec_detail::enc_qaw_profile<CompressionFormat::BUTTERFLY_V10_EXPERT>,
             &codec_detail::dec_qaw_profile<CompressionFormat::BUTTERFLY_V10_EXPERT>,
             &codec_detail::gemv_qaw1, &codec_detail::rec_qaw1},
            // 12: UNIFIED_GKP_V11_SUBSTRATE (QAW1-aliased wire format; legacy 4CC "GKP2")
            {CompressionFormat::UNIFIED_GKP_V11_SUBSTRATE, "UNIFIED_GKP_V11_SUBSTRATE", "QAW1", "GKP2", false, true, false, true,
             &codec_detail::enc_qaw_profile<CompressionFormat::UNIFIED_GKP_V11_SUBSTRATE>,
             &codec_detail::dec_qaw_profile<CompressionFormat::UNIFIED_GKP_V11_SUBSTRATE>,
             &codec_detail::gemv_qaw1, &codec_detail::rec_qaw1},
            // 13: UNIFIED_GKP_V11_EXPERT (QAW1-aliased wire format; legacy 4CC "GKPE")
            {CompressionFormat::UNIFIED_GKP_V11_EXPERT, "UNIFIED_GKP_V11_EXPERT", "QAW1", "GKPE", false, true, false, true,
             &codec_detail::enc_qaw_profile<CompressionFormat::UNIFIED_GKP_V11_EXPERT>,
             &codec_detail::dec_qaw_profile<CompressionFormat::UNIFIED_GKP_V11_EXPERT>,
             &codec_detail::gemv_qaw1, &codec_detail::rec_qaw1},
            // 14: LEECH24_LLVQ
            {CompressionFormat::LEECH24_LLVQ, "LEECH24_LLVQ", "L24V", "L24V", false, true, false, false,
             &codec_detail::enc_leech24, &codec_detail::dec_leech24, &codec_detail::gemv_leech24, &codec_detail::rec_leech24},
            // 15: QAW_V12 (DEFAULT DENSE)
            {CompressionFormat::QAW_V12, "QAW_V12", "QAW1", "QAW1", false, true, false, false,
             &codec_detail::enc_qaw1, &codec_detail::dec_qaw1, &codec_detail::gemv_qaw1, &codec_detail::rec_qaw1},
            // 16: QAWM_MOE_V12 (DEFAULT MoE)
            {CompressionFormat::QAWM_MOE_V12, "QAWM_MOE_V12", "QWM1", "QWM1", false, true, false, false,
             &codec_detail::enc_qawm, &codec_detail::dec_qawm, &codec_detail::gemv_qawm, &codec_detail::rec_qawm},
            // 17: MPO2_WHITENED
            {CompressionFormat::MPO2_WHITENED, "MPO2_WHITENED", "MPO2", "MPO2", false, true, false, false,
             &codec_detail::enc_mpo2, &codec_detail::dec_mpo2, &codec_detail::gemv_mpo2, &codec_detail::rec_mpo2},
            // 18: REVDEQ_LOOP_V12
            {CompressionFormat::REVDEQ_LOOP_V12, "REVDEQ_LOOP_V12", "RDEQ", "RDEQ", false, true, false, false,
             &codec_detail::enc_revdeq, &codec_detail::dec_revdeq, &codec_detail::gemv_revdeq, &codec_detail::rec_revdeq},
            // 19: FP8_E4M3_UE8M0
            {CompressionFormat::FP8_E4M3_UE8M0, "FP8_E4M3_UE8M0", "FP8M", "FP8M", false, false, false, false,
             &codec_detail::enc_fp8_e4m3, &codec_detail::dec_fp8_e4m3, &codec_detail::gemv_raw_dense, &codec_detail::rec_raw_dense},
            // 20: MXFP4_E2M1_UE8M0
            {CompressionFormat::MXFP4_E2M1_UE8M0, "MXFP4_E2M1_UE8M0", "MXF4", "MXF4", false, false, false, false,
             &codec_detail::enc_mxfp4, &codec_detail::dec_mxfp4, &codec_detail::gemv_raw_dense, &codec_detail::rec_raw_dense},
            // 21: GOLAY_24_12_SYNDROME
            {CompressionFormat::GOLAY_24_12_SYNDROME, "GOLAY_24_12_SYNDROME", "SYND", "SYND", false, true, false, false,
             &codec_detail::enc_syndrome<kernels::SyndromeMode::Golay24_12, CompressionFormat::GOLAY_24_12_SYNDROME>,
             &codec_detail::dec_syndrome<CompressionFormat::GOLAY_24_12_SYNDROME>,
             &codec_detail::gemv_syndrome, &codec_detail::rec_syndrome},
            // 22: HADAMARD_32_SYNDROME
            {CompressionFormat::HADAMARD_32_SYNDROME, "HADAMARD_32_SYNDROME", "SYND", "SYND", false, true, false, false,
             &codec_detail::enc_syndrome<kernels::SyndromeMode::Hadamard32, CompressionFormat::HADAMARD_32_SYNDROME>,
             &codec_detail::dec_syndrome<CompressionFormat::HADAMARD_32_SYNDROME>,
             &codec_detail::gemv_syndrome, &codec_detail::rec_syndrome},
            // 23: CURVE_TQ_V12 (QAW1-aliased wire format; legacy 4CC "CTQ2")
            {CompressionFormat::CURVE_TQ_V12, "CURVE_TQ_V12", "QAW1", "CTQ2", false, true, false, true,
             &codec_detail::enc_qaw_profile<CompressionFormat::CURVE_TQ_V12>,
             &codec_detail::dec_qaw_profile<CompressionFormat::CURVE_TQ_V12>,
             &codec_detail::gemv_qaw1, &codec_detail::rec_qaw1},
            // 24: BITSMOE_V12 (QAW1-aliased wire format; legacy 4CC "BMO2")
            {CompressionFormat::BITSMOE_V12, "BITSMOE_V12", "QAW1", "BMO2", false, true, false, true,
             &codec_detail::enc_qaw_profile<CompressionFormat::BITSMOE_V12>,
             &codec_detail::dec_qaw_profile<CompressionFormat::BITSMOE_V12>,
             &codec_detail::gemv_qaw1, &codec_detail::rec_qaw1},
            // 25: SIGN_LOCKIN_V12 (QAW1-aliased wire format; legacy 4CC "SLK2")
            {CompressionFormat::SIGN_LOCKIN_V12, "SIGN_LOCKIN_V12", "QAW1", "SLK2", false, true, false, true,
             &codec_detail::enc_qaw_profile<CompressionFormat::SIGN_LOCKIN_V12>,
             &codec_detail::dec_qaw_profile<CompressionFormat::SIGN_LOCKIN_V12>,
             &codec_detail::gemv_qaw1, &codec_detail::rec_qaw1},
            // 26: REAP_DESTRUCTIVE (Banned fail-closed)
            {CompressionFormat::REAP_DESTRUCTIVE, "REAP_DESTRUCTIVE", "REAP", "REAP", false, false, true, false,
             &codec_detail::enc_reap_banned, &codec_detail::dec_reap_banned,
             &codec_detail::gemv_reap_banned, &codec_detail::rec_reap_banned},
            // 27: RAW_FP32
            {CompressionFormat::RAW_FP32, "RAW_FP32", "FP32", "FP32", true, false, false, false,
             &codec_detail::enc_raw_fp32, &codec_detail::dec_raw_fp32, &codec_detail::gemv_raw_fp32, &codec_detail::rec_raw_fp32},
            // 28: SPECTRAL_LOOP_ADAPTER ("SLOP")
            {CompressionFormat::SPECTRAL_LOOP_ADAPTER, "SPECTRAL_LOOP_ADAPTER", "SLOP", "SLOP", false, true, false, false,
             &codec_detail::enc_slop, &codec_detail::dec_slop, &codec_detail::gemv_slop, &codec_detail::rec_slop},
            // 29: ZVOCAB_ZIPF_V15 ("ZVC1")
            {CompressionFormat::ZVOCAB_ZIPF_V15, "ZVOCAB_ZIPF_V15", "ZVC1", "ZVC1", false, false, false, false,
             &codec_detail::enc_zvocab, &codec_detail::dec_zvocab, &codec_detail::gemv_zvocab, &codec_detail::rec_zvocab},
            // 30: MERA_MOE_V15 ("MERA")
            {CompressionFormat::MERA_MOE_V15, "MERA_MOE_V15", "MERA", "MERA", false, true, false, false,
             &codec_detail::enc_mera_moe, &codec_detail::dec_mera_moe, &codec_detail::gemv_mera_moe, &codec_detail::rec_mera_moe},
            // 31: SYMPL_FLOQUET_V15 ("FLOQ")
            {CompressionFormat::SYMPL_FLOQUET_V15, "SYMPL_FLOQUET_V15", "FLOQ", "FLOQ", false, true, false, false,
             &codec_detail::enc_floquet, &codec_detail::dec_floquet, &codec_detail::gemv_floquet, &codec_detail::rec_floquet},
            // 32: SUPERPOSITION_MOE_V20 ("SUP1")
            {CompressionFormat::SUPERPOSITION_MOE_V20, "SUPERPOSITION_MOE_V20", "SUP1", "SUP1", false, true, false, false,
             &codec_detail::enc_superposition_moe, &codec_detail::dec_superposition_moe,
             &codec_detail::gemv_superposition_moe, &codec_detail::rec_superposition_moe}
        }};
        return kTable;
    }

    static const CodecVTable* vtable(CompressionFormat fmt) noexcept {
        const size_t idx = static_cast<size_t>(fmt);
        return (idx < kFormatCount) ? &table()[idx] : nullptr;
    }

    static const CodecVTable* lookup(CompressionFormat fmt) noexcept {
        return vtable(fmt);
    }

    static std::string_view format_name(CompressionFormat fmt) noexcept {
        const auto* vt = vtable(fmt);
        return vt ? std::string_view(vt->name) : std::string_view("UNKNOWN");
    }

    static bool is_qaw1_alias(CompressionFormat fmt) noexcept {
        const auto* vt = vtable(fmt);
        return vt ? vt->qaw1_alias : false;
    }

    static std::string_view wire_magic(CompressionFormat fmt) noexcept {
        const auto* vt = vtable(fmt);
        return vt ? std::string_view(vt->magic) : std::string_view("UNKN");
    }

    static std::string_view legacy_magic(CompressionFormat fmt) noexcept {
        const auto* vt = vtable(fmt);
        return vt ? std::string_view(vt->legacy_magic) : std::string_view("UNKN");
    }

    static bool encode_matrix(CompressionFormat fmt, const float* W, uint32_t M, uint32_t N,
                              const CodecEncodeParams& params, std::vector<uint8_t>& wire_out) {
        const auto* vt = vtable(fmt);
        if (!vt || !vt->encode_fn || vt->destructive) return false;
        return vt->encode_fn(W, M, N, params, wire_out);
    }

    static bool deserialize_from_bytes(CompressionFormat fmt, uint32_t M, uint32_t N,
                                       std::span<const uint8_t> wire, DecodedCodecHandle& handle_out) {
        handle_out = DecodedCodecHandle{};
        const auto* vt = vtable(fmt);
        if (!vt || !vt->deserialize_fn || vt->destructive || wire.empty()) return false;
        return vt->deserialize_fn(M, N, wire, handle_out);
    }

    static bool gemv_avx2(const DecodedCodecHandle& handle, const float* x, float* y,
                          AlignedBumpArena* arena = nullptr) {
        const auto* vt = vtable(handle.format);
        if (!vt || !vt->gemv_avx2_fn || !handle.valid()) return false;
        return vt->gemv_avx2_fn(handle, x, y, arena);
    }

    static bool reconstruct_f32(const DecodedCodecHandle& handle, std::vector<float>& w_out) {
        const auto* vt = vtable(handle.format);
        if (!vt || !vt->reconstruct_fn || !handle.valid()) return false;
        return vt->reconstruct_fn(handle, w_out);
    }

    static bool reconstruct_f32(CompressionFormat fmt, uint32_t M, uint32_t N,
                                std::span<const uint8_t> wire, std::vector<float>& w_out) {
        DecodedCodecHandle h;
        return deserialize_from_bytes(fmt, M, N, wire, h) && reconstruct_f32(h, w_out);
    }

    static WireDecodeFn make_honest_auditor_decoder() {
        return [](const SstrTocEntryV2& entry, std::span<const uint8_t> wire, std::vector<float>& w_out) -> bool {
            return reconstruct_f32(static_cast<CompressionFormat>(entry.format),
                                   entry.rows, entry.cols, wire, w_out);
        };
    }
};

inline bool is_qaw1_alias(CompressionFormat fmt) noexcept {
    return CodecRegistry::is_qaw1_alias(fmt);
}

} // namespace spectral::io
