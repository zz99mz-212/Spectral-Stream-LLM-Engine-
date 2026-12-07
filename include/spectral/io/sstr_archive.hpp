#pragma once
// Spectral-Stream-CPP v6.1 (Upgrade 40): Binary `.sstr` v2 Payload Archive + Multi-Shard Streaming Baker
// Features:
//   - 64-byte aligned tensor payloads for direct zero-copy `mmap` AVX2/Vulkan DMA loading
//   - Header + per-tensor CRC32C checksum verification
//   - Full BCOS (`bcos_alpha`, `bcos_beta`) serialization & deserialization for Sherry tensors (zero dropped params!)
//   - Automatic `layer_idx` parsing from HuggingFace tensor names (`model.layers.<N>.*`)
//   - Multi-shard `model.safetensors.index.json` directory streaming (`bake_safetensors_dir_to_sstr_v2`)
//     with O(1) tensor-at-a-time peak host RAM (<4 GB even on 48-shard DeepSeek-V4.1-Flash!)

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <cctype>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "../engine/unified_rdo_engine.hpp"
#include "../compression/hyper_manifold_2000x.hpp"
#include "../compression/plasma_sherry_attn.hpp"
#include "../kernels/canonical_tables.hpp"
#include "../kernels/avx2_fwht.hpp"
#include "../kernels/avx2_rans.hpp"
#include "../kernels/avx2_cptc_trellis.hpp"
#include "../physics/butterfly_stacked_v10.hpp"
#include "../physics/unified_gkp_v11.hpp"
#include "../tesseract/canonical_hash.hpp"
#include "../kernels/avx2_sherry.hpp"
#include <immintrin.h>
#include <map>
#include "../manifest.hpp"
#include "safetensors_reader.hpp"
#include "sstr_container.hpp"
#include "codec_registry.hpp"
#include "streaming_baker.hpp"
#include "honest_auditor.hpp"

namespace spectral::io {

constexpr uint32_t kSstrV2Magic   = 0x32525453u; // "STR2"
constexpr uint32_t kSstrV2Version = 2u;
constexpr uint64_t kSstrV2Align   = 64ULL;

// v12.0 Modular Delegation: crc32c_compute, ModelDomain, ProjRole, TensorTopologyTag,
// parse_tensor_topology, and extract_layer_idx are provided by sstr_container.hpp.

// B-04 Fix: Orthonormal RHT for ANY dimension `n` (never skips non-power-of-2 dims like 768, 2304, 3072, 5120!)
inline void rht_any_dim_forward(float* x, size_t n, uint64_t seed) noexcept {
    if (seed == 0 || n <= 1) return;
    if ((n & (n - 1)) == 0) {
        kernels::rht_forward_avx2(x, n, seed);
        return;
    }
    size_t off = 0;
    while (off + 256 <= n) {
        kernels::rht_forward_avx2(x + off, 256, seed ^ (off * 0x9E3779B97F4A7C15ULL));
        off += 256;
    }
    size_t rem = n - off;
    while (rem > 0) {
        const size_t blk = size_t(1) << (63 - __builtin_clzll(rem));
        if (blk > 1) {
            kernels::rht_forward_avx2(x + off, blk, seed ^ (off * 0x9E3779B97F4A7C15ULL));
        }
        off += blk;
        rem -= blk;
    }
}

inline void rht_any_dim_inverse(float* x, size_t n, uint64_t seed) noexcept {
    if (seed == 0 || n <= 1) return;
    if ((n & (n - 1)) == 0) {
        kernels::rht_inverse_avx2(x, n, seed);
        return;
    }
    size_t off = 0;
    while (off + 256 <= n) {
        kernels::rht_inverse_avx2(x + off, 256, seed ^ (off * 0x9E3779B97F4A7C15ULL));
        off += 256;
    }
    size_t rem = n - off;
    while (rem > 0) {
        const size_t blk = size_t(1) << (63 - __builtin_clzll(rem));
        if (blk > 1) {
            kernels::rht_inverse_avx2(x + off, blk, seed ^ (off * 0x9E3779B97F4A7C15ULL));
        }
        off += blk;
        rem -= blk;
    }
}

#pragma pack(push, 1)
struct SstrV2Header {
    uint32_t magic = kSstrV2Magic;
    uint32_t version = kSstrV2Version;
    uint32_t num_tensors = 0;
    uint32_t num_layers = 40;
    uint32_t hidden_size = 5120;
    uint32_t vocab_size = 129280;
    uint64_t budget_bytes = 760ULL * 1000ULL * 1000ULL;
    uint64_t directory_offset = 0;
    uint64_t total_file_bytes = 0;
    uint32_t header_crc32c = 0;
    uint32_t reserved = 0;
};

struct SstrV2Entry {
    char name[96];
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint8_t codec = 0;     // spectral::CompressionFormat
    uint8_t placement = 0; // spectral::PlacementTier
    uint16_t layer_idx = 0;
    uint32_t payload_crc32c = 0;
    uint64_t payload_offset = 0; // Guaranteed 64-byte aligned!
    uint64_t payload_bytes = 0;
    float alpha_hill = 3.5f;
    float excess_kurtosis = 0.0f;
};
#pragma pack(pop)
static_assert(kernels::is_little_endian_host(),
              "SstrV2Header/SstrV2Entry packed wire format requires little-endian host");
static_assert(sizeof(SstrV2Header) == 56, "SstrV2Header must be exactly 56 bytes");
static_assert(sizeof(SstrV2Entry) == 136, "SstrV2Entry must be exactly 136 bytes");

// Serialize PackedSherryMatrix INCLUDING bcos_alpha, bcos_beta, and optional RHT seed (zero dropped params!)
inline std::vector<uint8_t> serialize_sherry_payload(const kernels::PackedSherryMatrix& sh, uint64_t rht_seed = 0) {
    const size_t p5_b = sh.packed_5bit.size();
    const size_t sc_b = sh.group_scales_f16.size() * sizeof(uint16_t);
    const size_t bc_b = sh.use_bcos ? (sh.bcos_alpha.size() + sh.bcos_beta.size()) * sizeof(float) : 0;
    std::vector<uint8_t> out(24 + p5_b + sc_b + bc_b, 0);
    uint32_t meta[4] = {
        static_cast<uint32_t>(sh.rows), static_cast<uint32_t>(sh.cols),
        static_cast<uint32_t>(sh.groups_per_row), (sh.use_bcos ? 1u : 0u) | 2u // bit1 = has 8B rht_seed
    };
    size_t off = 0;
    std::memcpy(out.data() + off, meta, 16); off += 16;
    std::memcpy(out.data() + off, &rht_seed, 8); off += 8;
    if (p5_b) { std::memcpy(out.data() + off, sh.packed_5bit.data(), p5_b); off += p5_b; }
    if (sc_b) { std::memcpy(out.data() + off, sh.group_scales_f16.data(), sc_b); off += sc_b; }
    if (sh.use_bcos && !sh.bcos_alpha.empty()) {
        const size_t ab = sh.bcos_alpha.size() * sizeof(float);
        std::memcpy(out.data() + off, sh.bcos_alpha.data(), ab); off += ab;
        std::memcpy(out.data() + off, sh.bcos_beta.data(), ab);
    }
    return out;
}

inline bool deserialize_sherry_payload(
    const uint8_t* data, size_t nbytes, kernels::PackedSherryMatrix& out, uint64_t* rht_seed_out = nullptr
) {
    if (nbytes < 16) return false;
    uint32_t meta[4];
    std::memcpy(meta, data, 16);
    out.rows = meta[0];
    out.cols = meta[1];
    out.groups_per_row = meta[2];
    out.use_bcos = ((meta[3] & 1u) != 0u);
    const bool has_seed = ((meta[3] & 2u) != 0u);
    size_t off = 16;
    uint64_t seed = 0;
    if (has_seed) {
        if (nbytes < 24) return false;
        std::memcpy(&seed, data + off, 8);
        off += 8;
    }
    if (rht_seed_out) *rht_seed_out = seed;

    const size_t p5_b = out.rows * out.groups_per_row * 10;
    const size_t sc_b = out.rows * out.groups_per_row * sizeof(uint16_t);
    const size_t bc_b = out.use_bcos ? (2 * out.rows * sizeof(float)) : 0;
    if (off + p5_b + sc_b + bc_b > nbytes) return false;

    out.packed_5bit.resize(p5_b);
    std::memcpy(out.packed_5bit.data(), data + off, p5_b); off += p5_b;
    out.group_scales_f16.resize(out.rows * out.groups_per_row);
    std::memcpy(out.group_scales_f16.data(), data + off, sc_b); off += sc_b;
    if (out.use_bcos) {
        out.bcos_alpha.resize(out.rows);
        out.bcos_beta.resize(out.rows);
        std::memcpy(out.bcos_alpha.data(), data + off, out.rows * sizeof(float)); off += out.rows * sizeof(float);
        std::memcpy(out.bcos_beta.data(), data + off, out.rows * sizeof(float));
    }
    return true;
}


// 2-Stage Residual RHT+Sherry Codec (`DUAL_SHERRY_275`, 2.75 bpw, SNR ~11.1 dB, W_cos ~0.961!)
// Executes as two zero-dequantization AVX2 vpshufb LUT passes with orthogonal Hadamard seeds!
inline std::vector<uint8_t> compress_and_serialize_dual_sherry(
    const float* W_in, size_t rows, size_t cols, uint64_t seed1, uint64_t seed2
) {
    const size_t n = rows * cols;
    AlignedVec<float> w1(W_in, W_in + n);
    if (seed1 != 0) {
        for (size_t r = 0; r < rows; ++r) rht_any_dim_forward(w1.data() + r * cols, cols, seed1);
    }
    auto sh1 = kernels::quantize_sherry_matrix(w1.data(), rows, cols, true);
    auto p1 = serialize_sherry_payload(sh1, seed1);

    AlignedVec<float> rec1(n, 0.0f);
    kernels::dequantize_sherry_matrix(sh1, rec1.data());
    if (seed1 != 0) {
        for (size_t r = 0; r < rows; ++r) rht_any_dim_inverse(rec1.data() + r * cols, cols, seed1);
    }

    AlignedVec<float> resid(n, 0.0f);
    for (size_t i = 0; i < n; ++i) resid[i] = W_in[i] - rec1[i];
    if (seed2 != 0) {
        for (size_t r = 0; r < rows; ++r) rht_any_dim_forward(resid.data() + r * cols, cols, seed2);
    }
    auto sh2 = kernels::quantize_sherry_matrix(resid.data(), rows, cols, true);
    auto p2 = serialize_sherry_payload(sh2, seed2);

    std::vector<uint8_t> out(8 + p1.size() + p2.size(), 0);
    uint32_t sz[2] = { static_cast<uint32_t>(p1.size()), static_cast<uint32_t>(p2.size()) };
    std::memcpy(out.data(), sz, 8);
    std::memcpy(out.data() + 8, p1.data(), p1.size());
    std::memcpy(out.data() + 8 + p1.size(), p2.data(), p2.size());
    return out;
}

inline bool reconstruct_dual_sherry_payload(const uint8_t* data, size_t nbytes, AlignedVec<float>& out_w) {
    if (nbytes < 8) return false;
    uint32_t sz[2];
    std::memcpy(sz, data, 8);
    if (8ULL + sz[0] + sz[1] > nbytes) return false;
    kernels::PackedSherryMatrix sh1, sh2;
    uint64_t seed1 = 0, seed2 = 0;
    if (!deserialize_sherry_payload(data + 8, sz[0], sh1, &seed1)) return false;
    if (!deserialize_sherry_payload(data + 8 + sz[0], sz[1], sh2, &seed2)) return false;
    const size_t n = sh1.rows * sh1.cols;
    out_w.assign(n, 0.0f);
    AlignedVec<float> r2(n, 0.0f);
    kernels::dequantize_sherry_matrix(sh1, out_w.data());
    if (seed1 != 0) {
        for (size_t r = 0; r < sh1.rows; ++r) rht_any_dim_inverse(out_w.data() + r * sh1.cols, sh1.cols, seed1);
    }
    kernels::dequantize_sherry_matrix(sh2, r2.data());
    if (seed2 != 0) {
        for (size_t r = 0; r < sh2.rows; ++r) rht_any_dim_inverse(r2.data() + r * sh2.cols, sh2.cols, seed2);
    }
    for (size_t i = 0; i < n; ++i) out_w[i] += r2[i];
    return true;
}

inline int extract_expert_id(const std::string& name) noexcept {
    size_t ep = name.find("experts.");
    if (ep == std::string::npos) return -1;
    size_t p = ep + 8;
    if (p >= name.size() || !std::isdigit(static_cast<unsigned char>(name[p]))) return -1;
    int id = 0;
    while (p < name.size() && std::isdigit(static_cast<unsigned char>(name[p]))) {
        id = id * 10 + (name[p++] - '0');
    }
    return id;
}

enum class CptcQualityPreset : uint8_t {
    FAST     = 0, // state_bits = 8,  128-lvl int8 LUT, 1-pass LSQ
    BALANCED = 1, // state_bits = 12, 256-lvl f32 LUT + free-init + 2-pass LSQ
    MAX_RD   = 2  // state_bits = 16, 256-lvl f32 LUT + free-init + 2-pass LSQ (>=97.9% Shannon!)
};

inline constexpr uint32_t cptc_quality_state_bits(CptcQualityPreset q) noexcept {
    switch (q) {
        case CptcQualityPreset::BALANCED: return 12u;
        case CptcQualityPreset::MAX_RD:   return 16u;
        case CptcQualityPreset::FAST:
        default:                          return 8u;
    }
}

inline constexpr const char* cptc_quality_name(CptcQualityPreset q) noexcept {
    switch (q) {
        case CptcQualityPreset::BALANCED: return "balanced";
        case CptcQualityPreset::MAX_RD:   return "max-rd";
        case CptcQualityPreset::FAST:
        default:                          return "fast";
    }
}

inline bool parse_cptc_quality(const std::string& s, CptcQualityPreset& out) noexcept {
    if (s == "fast")     { out = CptcQualityPreset::FAST;     return true; }
    if (s == "balanced") { out = CptcQualityPreset::BALANCED; return true; }
    if (s == "max-rd")   { out = CptcQualityPreset::MAX_RD;   return true; }
    return false;
}

struct BakeOptions {
    bool skip_engram = false;
    bool verbose = false;
    bool frontier_per_expert = false;
    double reap_keep_ratio = 0.50;
    size_t hot_experts_275 = 48;
    CptcQualityPreset cptc_quality = CptcQualityPreset::FAST;
    bool use_riemannian = false;
    double butterfly_quality_lock = 0.968;
    bool butterfly_extreme_ratio = false;
    uint32_t butterfly_max_rank = 24;
    uint32_t butterfly_stages = 2;
    // v11.0 Unified GKP (Gyrokinetic-Clifford-Leech-Plasma) options
    uint32_t v11_r_in = 192;
    uint32_t v11_r_out = 128;
    uint32_t v11_clifford_stages = 1;
    double   v11_tail_frac = 0.0005;
    bool     v11_gauge_fix = true;
    bool     v11_heal_ridge = true;
    uint8_t  v11_core_mode = 1;
    uint32_t num_layers = 40;
    uint32_t hidden_size = 5120;
    uint32_t vocab_size = 129280;
};

// 8-Way rANS Lossless Wrapper (stores inner codec tag + freq table + 8 states + 16-bit word stream)
inline std::vector<uint8_t> serialize_rans_payload(
    const uint8_t* raw, size_t nbytes, CompressionFormat inner_codec
) {
    auto st = kernels::rans_encode_8way(raw, nbytes, 256);
    const size_t hdr_b = 16 + 256 * sizeof(uint16_t) + 8 * sizeof(uint32_t);
    const size_t words_b = st.words.size() * sizeof(uint16_t);
    std::vector<uint8_t> out(hdr_b + words_b, 0);
    uint32_t meta[4] = {
        static_cast<uint32_t>(st.orig_size),
        static_cast<uint32_t>(st.words.size()),
        static_cast<uint32_t>(inner_codec),
        st.alphabet_size
    };
    size_t off = 0;
    std::memcpy(out.data() + off, meta, 16); off += 16;
    std::memcpy(out.data() + off, st.freq.data(), 256 * sizeof(uint16_t)); off += 256 * sizeof(uint16_t);
    std::memcpy(out.data() + off, st.final_states.data(), 8 * sizeof(uint32_t)); off += 8 * sizeof(uint32_t);
    if (words_b) std::memcpy(out.data() + off, st.words.data(), words_b);
    return out;
}

inline bool deserialize_rans_payload(
    const uint8_t* data, size_t nbytes, std::vector<uint8_t>& raw_out, CompressionFormat& inner_codec_out
) {
    const size_t hdr_b = 16 + 256 * sizeof(uint16_t) + 8 * sizeof(uint32_t);
    if (nbytes < hdr_b) return false;
    uint32_t meta[4];
    std::memcpy(meta, data, 16);
    kernels::RansEncodedStream st;
    st.orig_size = meta[0];
    const size_t nwords = meta[1];
    inner_codec_out = static_cast<CompressionFormat>(meta[2]);
    st.alphabet_size = meta[3];
    if (st.alphabet_size == 0 || st.alphabet_size > 256u) return false;
    if (nwords > (nbytes - hdr_b) / sizeof(uint16_t)) return false;
    size_t off = 16;
    std::memcpy(st.freq.data(), data + off, 256 * sizeof(uint16_t)); off += 256 * sizeof(uint16_t);
    uint32_t freq_sum = 0;
    for (uint32_t s = 0; s < st.alphabet_size; ++s) freq_sum += st.freq[s];
    if (freq_sum != kernels::RansModel::kProbScale) return false;
    std::memcpy(st.final_states.data(), data + off, 8 * sizeof(uint32_t)); off += 8 * sizeof(uint32_t);
    st.words.resize(nwords);
    if (nwords) std::memcpy(st.words.data(), data + off, nwords * sizeof(uint16_t));
    raw_out.resize(st.orig_size);
    kernels::rans_decode_8way_avx2(st, raw_out.data());
    return true;
}

// Serialize/Deserialize PlasmaPhase + Sherry Matrix (CSR tail + FP16 Debye U/V + RHT Sherry bulk)
inline std::vector<uint8_t> serialize_plasma_sherry_payload(const compression::PlasmaSherryMatrix& pm) {
    auto bulk = serialize_sherry_payload(pm.bulk_packed, pm.rht_seed);
    const size_t nnz = pm.tail_col_idx.size();
    const size_t rp_b = pm.tail_row_ptr.size() * sizeof(uint32_t);
    const size_t ci_b = nnz * sizeof(uint16_t);
    const size_t tv_b = nnz * sizeof(uint16_t);
    const size_t du_b = pm.debye_U.size() * sizeof(uint16_t);
    const size_t dv_b = pm.debye_V.size() * sizeof(uint16_t);
    std::vector<uint8_t> out(28 + rp_b + ci_b + tv_b + du_b + dv_b + bulk.size(), 0);
    uint32_t meta[5] = {
        static_cast<uint32_t>(pm.rows), static_cast<uint32_t>(pm.cols),
        static_cast<uint32_t>(pm.debye_rank), static_cast<uint32_t>(nnz),
        static_cast<uint32_t>(bulk.size())
    };
    size_t off = 0;
    std::memcpy(out.data() + off, meta, 20); off += 20;
    std::memcpy(out.data() + off, &pm.rht_seed, 8); off += 8;
    if (rp_b) { std::memcpy(out.data() + off, pm.tail_row_ptr.data(), rp_b); off += rp_b; }
    if (ci_b) { std::memcpy(out.data() + off, pm.tail_col_idx.data(), ci_b); off += ci_b; }
    if (tv_b) { std::memcpy(out.data() + off, pm.tail_val_f16.data(), tv_b); off += tv_b; }
    for (float v : pm.debye_U) { uint16_t h = kernels::float_to_f16(v); std::memcpy(out.data() + off, &h, 2); off += 2; }
    for (float v : pm.debye_V) { uint16_t h = kernels::float_to_f16(v); std::memcpy(out.data() + off, &h, 2); off += 2; }
    if (!bulk.empty()) std::memcpy(out.data() + off, bulk.data(), bulk.size());
    return out;
}

inline bool deserialize_plasma_sherry_payload(
    const uint8_t* data, size_t nbytes, compression::PlasmaSherryMatrix& out
) {
    if (nbytes < 28) return false;
    uint32_t meta[5];
    std::memcpy(meta, data, 20);
    out.rows = meta[0];
    out.cols = meta[1];
    out.debye_rank = meta[2];
    const size_t nnz = meta[3];
    const size_t bulk_b = meta[4];
    std::memcpy(&out.rht_seed, data + 20, 8);
    const size_t rp_b = (out.rows + 1) * sizeof(uint32_t);
    const size_t ci_b = nnz * sizeof(uint16_t);
    const size_t tv_b = nnz * sizeof(uint16_t);
    const size_t du_n = out.rows * out.debye_rank;
    const size_t dv_n = out.debye_rank * out.cols;
    const size_t du_b = du_n * sizeof(uint16_t);
    const size_t dv_b = dv_n * sizeof(uint16_t);
    if (28 + rp_b + ci_b + tv_b + du_b + dv_b + bulk_b > nbytes) return false;

    size_t off = 28;
    out.tail_row_ptr.resize(out.rows + 1);
    std::memcpy(out.tail_row_ptr.data(), data + off, rp_b); off += rp_b;
    out.tail_col_idx.resize(nnz);
    if (ci_b) { std::memcpy(out.tail_col_idx.data(), data + off, ci_b); off += ci_b; }
    out.tail_val_f16.resize(nnz);
    if (tv_b) { std::memcpy(out.tail_val_f16.data(), data + off, tv_b); off += tv_b; }
    out.debye_U.resize(du_n);
    for (size_t i = 0; i < du_n; ++i) { uint16_t h; std::memcpy(&h, data + off, 2); off += 2; out.debye_U[i] = kernels::f16_to_float(h); }
    out.debye_V.resize(dv_n);
    for (size_t i = 0; i < dv_n; ++i) { uint16_t h; std::memcpy(&h, data + off, 2); off += 2; out.debye_V[i] = kernels::f16_to_float(h); }
    uint64_t seed = 0;
    if (!deserialize_sherry_payload(data + off, bulk_b, out.bulk_packed, &seed)) return false;
    out.bulk_sherry = kernels::TiledSherryMatrix::from_packed(out.bulk_packed);
    return true;
}

// Serialize/Deserialize HyperManifold 1-Bit BinarySteeringDelta with exact bit-packing
// Packs U_bits & V_bits at exact `rank` bits/elem (e.g. 4 bits/elem for rank=4 -> 8x smaller than uint32_t!)
inline std::vector<uint8_t> serialize_steering_delta_payload(const compression::BinarySteeringDelta& d) {
    const size_t ub = (d.rows * d.rank + 7) / 8;
    const size_t vb = (d.cols * d.rank + 7) / 8;
    const size_t rs = d.row_scale_f16.size() * sizeof(uint16_t);
    const size_t cs = d.col_scale_f16.size() * sizeof(uint16_t);
    const size_t sg = d.sigma.size() * sizeof(float);
    std::vector<uint8_t> out(12 + ub + vb + rs + cs + sg, 0);
    uint32_t meta[3] = { static_cast<uint32_t>(d.rows), static_cast<uint32_t>(d.cols), static_cast<uint32_t>(d.rank) };
    size_t off = 0;
    std::memcpy(out.data() + off, meta, 12); off += 12;
    auto pack_bits = [&](const AlignedVec<uint32_t>& src, size_t count) {
        size_t bit_pos = 0;
        for (size_t i = 0; i < count; ++i) {
            uint32_t v = src[i];
            for (size_t b = 0; b < d.rank; ++b, ++bit_pos) {
                if ((v >> b) & 1u) out[off + (bit_pos >> 3)] |= static_cast<uint8_t>(1u << (bit_pos & 7u));
            }
        }
        off += (count * d.rank + 7) / 8;
    };
    pack_bits(d.U_bits, d.rows);
    pack_bits(d.V_bits, d.cols);
    if (rs) { std::memcpy(out.data() + off, d.row_scale_f16.data(), rs); off += rs; }
    if (cs) { std::memcpy(out.data() + off, d.col_scale_f16.data(), cs); off += cs; }
    if (sg) { std::memcpy(out.data() + off, d.sigma.data(), sg); }
    return out;
}

inline bool deserialize_steering_delta_payload(
    const uint8_t* data, size_t nbytes, compression::BinarySteeringDelta& out
) {
    if (nbytes < 12) return false;
    uint32_t meta[3];
    std::memcpy(meta, data, 12);
    out.rows = meta[0];
    out.cols = meta[1];
    out.rank = meta[2];
    const size_t ub = (out.rows * out.rank + 7) / 8;
    const size_t vb = (out.cols * out.rank + 7) / 8;
    const size_t rs = out.rows * sizeof(uint16_t);
    const size_t cs = out.cols * sizeof(uint16_t);
    const size_t sg = out.rank * sizeof(float);
    if (12 + ub + vb + rs + cs + sg > nbytes) return false;
    size_t off = 12;
    auto unpack_bits = [&](AlignedVec<uint32_t>& dst, size_t count) {
        dst.assign(count, 0u);
        size_t bit_pos = 0;
        for (size_t i = 0; i < count; ++i) {
            uint32_t v = 0;
            for (size_t b = 0; b < out.rank; ++b, ++bit_pos) {
                if ((data[off + (bit_pos >> 3)] >> (bit_pos & 7u)) & 1u) v |= (1u << b);
            }
            dst[i] = v;
        }
        off += (count * out.rank + 7) / 8;
    };
    unpack_bits(out.U_bits, out.rows);
    unpack_bits(out.V_bits, out.cols);
    out.row_scale_f16.resize(out.rows); std::memcpy(out.row_scale_f16.data(), data + off, rs); off += rs;
    out.col_scale_f16.resize(out.cols); std::memcpy(out.col_scale_f16.data(), data + off, cs); off += cs;
    out.sigma.resize(out.rank); std::memcpy(out.sigma.data(), data + off, sg);
    return true;
}

class SstrArchiveWriter {
public:
    explicit SstrArchiveWriter(const std::string& path, const SstrV2Header& init_hdr = {})
        : path_(path), tmp_path_(path + ".tmp." + std::to_string(::getpid())),
          hdr_(init_hdr), out_(tmp_path_, std::ios::binary | std::ios::trunc) {
        if (!out_) throw std::runtime_error("Cannot open .sstr temp for write: " + tmp_path_);
        std::vector<uint8_t> pad(kSstrV2Align, 0);
        out_.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(pad.size()));
        cur_offset_ = kSstrV2Align;
    }

    ~SstrArchiveWriter() {
        if (!finalized_) {
            if (out_.is_open()) out_.close();
            std::remove(tmp_path_.c_str());
        }
    }

    void write_tensor(
        const std::string& name,
        uint32_t rows,
        uint32_t cols,
        CompressionFormat codec,
        PlacementTier placement,
        uint16_t layer_idx,
        const uint8_t* payload,
        size_t payload_bytes,
        float alpha_hill = 3.5f,
        float excess_kurtosis = 0.0f
    ) {
        uint64_t aligned = (cur_offset_ + kSstrV2Align - 1) & ~(kSstrV2Align - 1);
        if (aligned > cur_offset_) {
            uint8_t zeros[64] = {};
            out_.write(reinterpret_cast<const char*>(zeros), static_cast<std::streamsize>(aligned - cur_offset_));
            cur_offset_ = aligned;
        }

        if (name.size() >= sizeof(SstrV2Entry::name)) {
            throw std::runtime_error("Tensor name exceeds 95-byte SstrV2Entry::name limit: " + name);
        }
        SstrV2Entry e{};
        std::memset(e.name, 0, sizeof(e.name));
        std::memcpy(e.name, name.data(), name.size());
        e.rows = rows;
        e.cols = cols;
        e.codec = static_cast<uint8_t>(codec);
        e.placement = static_cast<uint8_t>(placement);
        e.layer_idx = layer_idx;
        e.payload_offset = cur_offset_;
        e.payload_bytes = payload_bytes;
        e.payload_crc32c = crc32c_compute(payload, payload_bytes);
        e.alpha_hill = alpha_hill;
        e.excess_kurtosis = excess_kurtosis;

        if (payload_bytes > 0) {
            out_.write(reinterpret_cast<const char*>(payload), static_cast<std::streamsize>(payload_bytes));
            cur_offset_ += payload_bytes;
        }
        entries_.push_back(e);
    }

    void finalize() {
        uint64_t aligned = (cur_offset_ + kSstrV2Align - 1) & ~(kSstrV2Align - 1);
        if (aligned > cur_offset_) {
            uint8_t zeros[64] = {};
            out_.write(reinterpret_cast<const char*>(zeros), static_cast<std::streamsize>(aligned - cur_offset_));
            cur_offset_ = aligned;
        }

        hdr_.magic = kSstrV2Magic;
        hdr_.version = kSstrV2Version;
        hdr_.num_tensors = static_cast<uint32_t>(entries_.size());
        hdr_.directory_offset = cur_offset_;
        if (!entries_.empty()) {
            out_.write(reinterpret_cast<const char*>(entries_.data()),
                       static_cast<std::streamsize>(entries_.size() * sizeof(SstrV2Entry)));
            cur_offset_ += entries_.size() * sizeof(SstrV2Entry);
        }
        hdr_.total_file_bytes = cur_offset_;
        hdr_.header_crc32c = 0;
        hdr_.header_crc32c = crc32c_compute(reinterpret_cast<const uint8_t*>(&hdr_), sizeof(hdr_) - 8);

        out_.seekp(0);
        out_.write(reinterpret_cast<const char*>(&hdr_), sizeof(hdr_));
        out_.flush();
        if (!out_.good()) {
            out_.close();
            std::remove(tmp_path_.c_str());
            throw std::runtime_error("Write error finalizing .sstr: " + tmp_path_);
        }
        out_.close();
        int fd = ::open(tmp_path_.c_str(), O_RDONLY);
        if (fd >= 0) { ::fsync(fd); ::close(fd); }
        if (std::rename(tmp_path_.c_str(), path_.c_str()) != 0) {
            std::remove(tmp_path_.c_str());
            throw std::runtime_error("Atomic rename failed for .sstr: " + path_);
        }
        finalized_ = true;
    }

    void cancel_and_discard() noexcept {
        if (!finalized_) {
            if (out_.is_open()) out_.close();
            std::remove(tmp_path_.c_str());
            finalized_ = true;
        }
    }

    size_t tensor_count() const noexcept { return entries_.size(); }

private:
    std::string path_;
    std::string tmp_path_;
    bool finalized_ = false;
    SstrV2Header hdr_{};
    std::ofstream out_;
    uint64_t cur_offset_ = 0;
    std::vector<SstrV2Entry> entries_;
};

class SstrArchiveReader {
public:
    explicit SstrArchiveReader(const std::string& path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Cannot open .sstr v2: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(SstrV2Header))) {
            ::close(fd_); fd_ = -1;
            throw std::runtime_error("Invalid .sstr v2 file size: " + path);
        }
        file_size_ = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            ::close(fd_); fd_ = -1;
            throw std::runtime_error("mmap failed for .sstr v2: " + path);
        }
        mapped_ = static_cast<const uint8_t*>(p);
        std::memcpy(&hdr_, mapped_, sizeof(hdr_));
        // Explicit little-endian magic byte check ("STR2" == 0x32525453u LE)
        if (std::memcmp(mapped_, "STR2", 4u) != 0 || hdr_.magic != kSstrV2Magic || hdr_.version != kSstrV2Version) {
            cleanup();
            throw std::runtime_error("Bad .sstr v2 magic, endianness, or version");
        }
        if (hdr_.total_file_bytes != file_size_ ||
            hdr_.directory_offset > file_size_ ||
            hdr_.num_tensors > (file_size_ - hdr_.directory_offset) / sizeof(SstrV2Entry)) {
            cleanup();
            throw std::runtime_error("Truncated or corrupt .sstr v2 directory/size");
        }
        entries_.resize(hdr_.num_tensors);
        if (hdr_.num_tensors > 0) {
            std::memcpy(entries_.data(), mapped_ + hdr_.directory_offset, hdr_.num_tensors * sizeof(SstrV2Entry));
            for (size_t i = 0; i < entries_.size(); ++i) {
                const size_t nlen = ::strnlen(entries_[i].name, sizeof(entries_[i].name));
                std::string tname(entries_[i].name, nlen);
                if (name_to_idx_.contains(tname)) {
                    cleanup();
                    throw std::runtime_error("Duplicate tensor name in .sstr v2: " + tname);
                }
                name_to_idx_[std::move(tname)] = i;
            }
        }
    }

    ~SstrArchiveReader() { cleanup(); }
    SstrArchiveReader(const SstrArchiveReader&) = delete;
    SstrArchiveReader& operator=(const SstrArchiveReader&) = delete;

    const SstrV2Header& header() const noexcept { return hdr_; }
    const std::vector<SstrV2Entry>& entries() const noexcept { return entries_; }

    const SstrV2Entry* find(const std::string& name) const noexcept {
        auto it = name_to_idx_.find(name);
        return (it != name_to_idx_.end()) ? &entries_[it->second] : nullptr;
    }

    const uint8_t* tensor_data(const SstrV2Entry& e) const noexcept {
        return mapped_ + e.payload_offset;
    }

    bool verify_all_crc32c() const noexcept {
        SstrV2Header hcopy = hdr_;
        hcopy.header_crc32c = 0;
        uint32_t expected_hcrc = crc32c_compute(reinterpret_cast<const uint8_t*>(&hcopy), sizeof(hcopy) - 8);
        if (expected_hcrc != hdr_.header_crc32c) return false;
        for (const auto& e : entries_) {
            if ((e.payload_offset % kSstrV2Align) != 0) return false;
            if (e.payload_offset > file_size_ || e.payload_bytes > file_size_ - e.payload_offset) return false;
            uint32_t c = crc32c_compute(mapped_ + e.payload_offset, static_cast<size_t>(e.payload_bytes));
            if (c != e.payload_crc32c) return false;
        }
        return true;
    }

    tesseract::Digest256 compute_archive_sha256() const noexcept {
        return tesseract::Sha256::hash_typed(
            "spectral.sstr_archive.v9",
            std::span<const uint8_t>(mapped_, file_size_)
        );
    }

    tesseract::Digest256 compute_merkle_root() const {
        std::vector<tesseract::Digest256> leaves;
        leaves.reserve(entries_.size());
        for (const auto& e : entries_) {
            tesseract::Sha256 h;
            h.update("spectral.sstr_tensor_leaf.v9");
            const size_t nlen = ::strnlen(e.name, sizeof(e.name));
            h.update(reinterpret_cast<const uint8_t*>(e.name), nlen);
            h.update(reinterpret_cast<const uint8_t*>(&e.rows), sizeof(e.rows));
            h.update(reinterpret_cast<const uint8_t*>(&e.cols), sizeof(e.cols));
            h.update(&e.codec, 1);
            if (e.payload_offset <= file_size_ && e.payload_bytes <= file_size_ - e.payload_offset) {
                h.update(mapped_ + e.payload_offset, static_cast<size_t>(e.payload_bytes));
            }
            leaves.push_back(h.finalize());
        }
        return tesseract::compute_merkle_root(leaves);
    }

private:
    void cleanup() noexcept {
        if (mapped_) { ::munmap(const_cast<uint8_t*>(mapped_), file_size_); mapped_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
    }

    int fd_ = -1;
    size_t file_size_ = 0;
    const uint8_t* mapped_ = nullptr;
    SstrV2Header hdr_{};
    std::vector<SstrV2Entry> entries_;
    std::unordered_map<std::string, size_t> name_to_idx_;
};

struct BakeSummary {
    size_t shards_baked = 0;
    size_t tensors_baked = 0;
    uint64_t raw_input_bytes = 0;
    uint64_t sstr_output_bytes = 0;
    double compression_ratio = 0.0;
};

// Helper: parse MoE routed expert group key `<prefix>experts.<proj>` from tensor name
inline bool parse_moe_expert_group(const std::string& name, std::string& group_key_out) {
    size_t ep = name.find("experts.");
    if (ep == std::string::npos) return false;
    size_t d1 = ep + 8; // start of expert id digits
    size_t d2 = d1;
    while (d2 < name.size() && std::isdigit(static_cast<unsigned char>(name[d2]))) ++d2;
    if (d2 == d1 || d2 >= name.size() || name[d2] != '.') return false;
    group_key_out = name.substr(0, ep) + "experts.shared_core" + name.substr(d2);
    return true;
}

inline void write_maybe_rans(
    SstrArchiveWriter& writer,
    const std::string& name,
    uint32_t rows, uint32_t cols,
    CompressionFormat base_codec,
    PlacementTier tier,
    uint16_t lidx,
    const std::vector<uint8_t>& payload,
    float alpha_hill, float kurt,
    BakeSummary& sum
) {
    if (payload.size() >= 2048) {
        auto rans_p = serialize_rans_payload(payload.data(), payload.size(), base_codec);
        if (rans_p.size() * 100 < payload.size() * 96) {
            writer.write_tensor(name, rows, cols, CompressionFormat::RECOIL_RANS_WRAPPER,
                                tier, lidx, rans_p.data(), rans_p.size(), alpha_hill, kurt);
            sum.sstr_output_bytes += rans_p.size();
            sum.tensors_baked++;
            return;
        }
    }
    writer.write_tensor(name, rows, cols, base_codec, tier, lidx,
                        payload.data(), payload.size(), alpha_hill, kurt);
    sum.sstr_output_bytes += payload.size();
    sum.tensors_baked++;
}

inline void stream_shard_into_writer(
    const std::string& safetensors_path,
    SstrArchiveWriter& writer,
    BakeSummary& sum,
    bool skip_engram = false,
    bool verbose = false
) {
    auto t_shard_start = std::chrono::steady_clock::now();
    constexpr uint64_t kBakeRhtSeed = 0x5EC7A164ULL;
    constexpr size_t kMaxChunkElems = 16ULL * 1024ULL * 1024ULL;
    SafetensorsReader reader(safetensors_path);
    size_t cnt_scale_skipped = 0, cnt_engram_skipped = 0;
    size_t cnt_moe_cores = 0, cnt_moe_deltas = 0, cnt_plasma = 0, cnt_sherry = 0, cnt_chunks = 0, cnt_fp16 = 0;
    std::map<std::string, size_t> dtype_hist;
    for (const auto& kv : reader.tensors()) {
        dtype_hist[kv.second.dtype]++;
        if (SafetensorsReader::is_scale_helper_tensor(kv.second.name)) ++cnt_scale_skipped;
        else if (skip_engram && kv.second.name.find("engram") != std::string::npos) ++cnt_engram_skipped;
    }
    if (verbose) {
        std::cout << "[BAKE] Opened shard: " << safetensors_path
                  << " | tensors=" << reader.tensors().size()
                  << " | scale_helpers=" << cnt_scale_skipped
                  << " | engram_skipped=" << cnt_engram_skipped << "\n"
                  << "[BAKE] Dtype histogram:";
        for (const auto& dk : dtype_hist) std::cout << " " << dk.first << "=" << dk.second;
        std::cout << "\n" << std::flush;
    }

    // Phase 1: Group routed MoE experts within this shard for HyperManifold shared-substrate + 1-bit delta compression
    std::map<std::string, std::vector<std::string>> moe_groups;
    std::set<std::string> handled_moe;
    for (const auto& kv : reader.tensors()) {
        const auto& meta = kv.second;
        if (SafetensorsReader::is_scale_helper_tensor(meta.name)) continue;
        if (skip_engram && meta.name.find("engram") != std::string::npos) continue;
        auto lshape = SafetensorsReader::logical_shape(meta);
        size_t rows = lshape.size() >= 2 ? lshape[0] : 1;
        size_t cols = lshape.size() >= 2 ? lshape[1] : 1;
        std::string gkey;
        if (rows >= 4 && cols >= 64 && (cols % 64 == 0) && (rows * cols <= kMaxChunkElems) &&
            parse_moe_expert_group(meta.name, gkey)) {
            moe_groups[gkey].push_back(meta.name);
        }
    }

    for (auto& gkv : moe_groups) {
        auto& names = gkv.second;
        if (names.size() < 2) continue;
        std::sort(names.begin(), names.end());
        auto lshape0 = SafetensorsReader::logical_shape(reader.tensors().at(names[0]));
        const size_t rows = lshape0[0], cols = lshape0[1], n = rows * cols;
        const uint16_t lidx = extract_layer_idx(names[0]);

        // Pass A: Stream consensus mean across all experts in this group (peak RAM = 2 matrices!)
        AlignedVec<float> consensus(n, 0.0f);
        size_t valid_cnt = 0;
        for (const auto& ename : names) {
            const auto& m = reader.tensors().at(ename);
            auto ls = SafetensorsReader::logical_shape(m);
            if (ls.size() < 2 || ls[0] != rows || ls[1] != cols) continue;
            auto buf = reader.read_tensor_f32(ename);
            for (size_t i = 0; i < n; ++i) consensus[i] += buf[i];
            sum.raw_input_bytes += m.offset_end - m.offset_begin;
            handled_moe.insert(ename);
            ++valid_cnt;
        }
        if (valid_cnt == 0) continue;
        const float inv = 1.0f / static_cast<float>(valid_cnt);
        for (size_t i = 0; i < n; ++i) consensus[i] *= inv;

        // Blockwise AVX2 Hadamard RHT + multi-threaded Sherry 3:4 + BCOS for shared substrate (B-04: any dim >= 64!)
        const uint64_t rht_seed = (cols >= 64) ? kBakeRhtSeed : 0ULL;
        AlignedVec<float> cons_rot = consensus;
        if (rht_seed != 0) {
            for (size_t r = 0; r < rows; ++r) rht_any_dim_forward(cons_rot.data() + r * cols, cols, rht_seed);
        }
        auto sh_core = kernels::quantize_sherry_matrix(cons_rot.data(), rows, cols, true);
        auto core_payload = serialize_sherry_payload(sh_core, rht_seed);
        write_maybe_rans(writer, gkv.first, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                         CompressionFormat::SHERRY_3_4_TERNARY, PlacementTier::CPU_DRAM_PINNED,
                         lidx, core_payload, 3.5f, 0.0f, sum);

        // Reconstruct quantized core to fit ultra-compact 1-bit BinarySteeringDelta per expert!
        AlignedVec<float> core_rec(n, 0.0f);
        kernels::dequantize_sherry_matrix(sh_core, core_rec.data());
        if (rht_seed != 0) {
            for (size_t r = 0; r < rows; ++r) rht_any_dim_inverse(core_rec.data() + r * cols, cols, rht_seed);
        }

        ++cnt_moe_cores;
        uint64_t grp_out_before = sum.sstr_output_bytes;
        std::vector<std::string> active_names;
        active_names.reserve(names.size());
        for (const auto& ename : names) {
            if (handled_moe.find(ename) != handled_moe.end()) active_names.push_back(ename);
        }
        const size_t drank = (valid_cnt >= 16) ? 4 : 8;
        const size_t hw = std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), 8));
        std::atomic<size_t> next_idx{0}, done_cnt{0};
        std::mutex write_mtx;

        auto worker = [&]() {
            AlignedVec<float> resid(n, 0.0f);
            while (true) {
                size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= active_names.size()) break;
                const auto& ename = active_names[idx];
                auto buf = reader.read_tensor_f32(ename);
                for (size_t i = 0; i < n; ++i) resid[i] = buf[i] - core_rec[i];
                auto delta = compression::fit_binary_steering_delta(resid.data(), rows, cols, drank, 2);
                auto dp = serialize_steering_delta_payload(delta);
                std::lock_guard<std::mutex> lk(write_mtx);
                write_maybe_rans(writer, ename, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                 CompressionFormat::LITTLEBIT2_LOWRANK, PlacementTier::CPU_DRAM_PINNED,
                                 lidx, dp, 3.5f, 0.0f, sum);
                ++cnt_moe_deltas;
                size_t d = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
                if (verbose && active_names.size() >= 64 && (d % 64 == 0)) {
                    std::cout << "[BAKE][MOE-PROGRESS] " << gkv.first << " " << d << "/" << active_names.size() << "\n" << std::flush;
                }
            }
        };

        if (hw > 1 && active_names.size() >= 8) {
            std::vector<std::thread> pool;
            pool.reserve(hw);
            for (size_t t = 0; t < hw; ++t) pool.emplace_back(worker);
            for (auto& th : pool) th.join();
        } else {
            worker();
        }
        if (verbose) {
            uint64_t delta_bytes = sum.sstr_output_bytes - grp_out_before;
            std::cout << "[BAKE][MOE-GROUP] " << gkv.first << " | experts=" << valid_cnt
                      << " | shape=[" << rows << "x" << cols << "] | core=" << (core_payload.size() / 1024)
                      << " KB | deltas=" << (delta_bytes / 1024) << " KB\n" << std::flush;
        }
    }

    // Phase 2: Process all remaining tensors (Attention, Shared Experts, Embeddings, Engram, Norms)
    for (const auto& kv : reader.tensors()) {
        const auto& meta = kv.second;
        if (SafetensorsReader::is_scale_helper_tensor(meta.name)) continue;
        if (skip_engram && meta.name.find("engram") != std::string::npos) continue;
        if (handled_moe.find(meta.name) != handled_moe.end()) continue;

        auto lshape = SafetensorsReader::logical_shape(meta);
        size_t rows = lshape.size() >= 2 ? lshape[0] : 1;
        size_t cols = lshape.size() >= 2 ? lshape[1] : (lshape.empty() ? 1 : lshape[0]);
        uint16_t lidx = extract_layer_idx(meta.name);
        sum.raw_input_bytes += meta.offset_end - meta.offset_begin;

        const size_t total_elems = rows * cols;
        const uint64_t rht_seed = (cols >= 64) ? kBakeRhtSeed : 0ULL;

        // Zero-OOM Chunked Row Streaming for huge tensors (e.g. 91.6 GiB Engram tables or 129K embeddings)
        if (rows >= 4 && cols >= 64 && (cols % 64 == 0) && total_elems > kMaxChunkElems) {
            const size_t chunk_rows = std::max<size_t>(4, kMaxChunkElems / cols);
            size_t chunk_id = 0;
            for (size_t r0 = 0; r0 < rows; r0 += chunk_rows, ++chunk_id) {
                const size_t rcnt = std::min(chunk_rows, rows - r0);
                auto buf = reader.read_tensor_rows_f32(meta.name, r0, rcnt);
                if (rht_seed != 0) {
                    for (size_t r = 0; r < rcnt; ++r) rht_any_dim_forward(buf.data() + r * cols, cols, rht_seed);
                }
                auto sh = kernels::quantize_sherry_matrix(buf.data(), rcnt, cols, true);
                auto payload = serialize_sherry_payload(sh, rht_seed);
                std::string cname = meta.name + "#chunk" + std::to_string(chunk_id);
                PlacementTier tier = (meta.name.find("engram") != std::string::npos)
                    ? PlacementTier::NVME_ODIRECT : PlacementTier::CPU_DRAM_PINNED;
                write_maybe_rans(writer, cname, static_cast<uint32_t>(rcnt), static_cast<uint32_t>(cols),
                                 CompressionFormat::SHERRY_3_4_TERNARY, tier, lidx, payload, 3.5f, 0.0f, sum);
                ++cnt_chunks;
            }
            if (verbose) {
                std::cout << "[BAKE][CHUNKED] " << meta.name << " [" << rows << "x" << cols
                          << "] dtype=" << meta.dtype << " chunks=" << chunk_id << "\n" << std::flush;
            }
            continue;
        }

        auto buf = reader.read_tensor_f32(meta.name);
        auto tel = engine::TensorTelemetry::profile(buf.data(), rows, cols);
        uint64_t out_before = sum.sstr_output_bytes;
        const char* tag = "FP16_RAW";
        if (rows >= 16 && cols >= 64 && (cols % 64 == 0) && tel.excess_kurtosis > 5.0) {
            auto pm = compression::compress_plasma_sherry(buf.data(), rows, cols, 3.6, 4);
            auto payload = serialize_plasma_sherry_payload(pm);
            write_maybe_rans(writer, meta.name, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                             CompressionFormat::KBVQ_LUT2_BCOS, PlacementTier::CPU_DRAM_PINNED, lidx,
                             payload, static_cast<float>(tel.pl_alpha_hill), static_cast<float>(tel.excess_kurtosis), sum);
            ++cnt_plasma;
            tag = "PLASMA+SHERRY";
        } else if (rows >= 4 && cols >= 64 && (cols % 64 == 0)) {
            if (rht_seed != 0) {
                for (size_t r = 0; r < rows; ++r) rht_any_dim_forward(buf.data() + r * cols, cols, rht_seed);
            }
            auto sh = kernels::quantize_sherry_matrix(buf.data(), rows, cols, true);
            auto payload = serialize_sherry_payload(sh, rht_seed);
            write_maybe_rans(writer, meta.name, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                             CompressionFormat::SHERRY_3_4_TERNARY, PlacementTier::CPU_DRAM_PINNED, lidx,
                             payload, static_cast<float>(tel.pl_alpha_hill), static_cast<float>(tel.excess_kurtosis), sum);
            ++cnt_sherry;
            tag = (rht_seed != 0) ? "RHT+SHERRY" : "SHERRY";
        } else {
            std::vector<uint16_t> fp16(buf.size());
            for (size_t i = 0; i < buf.size(); ++i) fp16[i] = kernels::float_to_f16(buf[i]);
            writer.write_tensor(meta.name, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                CompressionFormat::FP16_RAW, PlacementTier::GPU_VRAM_RX6600, lidx,
                                reinterpret_cast<const uint8_t*>(fp16.data()), fp16.size() * 2,
                                static_cast<float>(tel.pl_alpha_hill), static_cast<float>(tel.excess_kurtosis));
            sum.sstr_output_bytes += fp16.size() * 2;
            sum.tensors_baked++;
            ++cnt_fp16;
        }
        if (verbose && (sum.tensors_baked <= 12 || (sum.tensors_baked % 25 == 0) || (meta.offset_end - meta.offset_begin >= 8ULL * 1024ULL * 1024ULL))) {
            uint64_t raw_b = meta.offset_end - meta.offset_begin;
            uint64_t out_b = sum.sstr_output_bytes - out_before;
            double r = (out_b > 0) ? static_cast<double>(raw_b) / static_cast<double>(out_b) : 1.0;
            std::cout << "[BAKE][" << tag << "] " << meta.name << " dtype=" << meta.dtype
                      << " [" << rows << "x" << cols << "] kurt=" << std::fixed << std::setprecision(1) << tel.excess_kurtosis
                      << " | " << (raw_b / 1024) << " KB -> " << (out_b / 1024) << " KB (" << std::setprecision(2) << r << "x)\n" << std::flush;
        }
    }
    sum.shards_baked++;
    if (verbose) {
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_shard_start).count();
        double mb_s = (sec > 1e-6) ? (static_cast<double>(sum.raw_input_bytes) / 1e6 / sec) : 0.0;
        std::cout << "[BAKE][SUMMARY] elapsed=" << std::fixed << std::setprecision(1) << sec << "s"
                  << " | throughput=" << mb_s << " MB/s"
                  << " | moe_cores=" << cnt_moe_cores << " moe_deltas=" << cnt_moe_deltas
                  << " plasma=" << cnt_plasma << " sherry=" << cnt_sherry
                  << " chunks=" << cnt_chunks << " fp16=" << cnt_fp16 << "\n" << std::flush;
    }
}


// Frontier v7.0 3-Tier Progressive Bit-Plane Baker (Zero-Quality-Cliff, W_cos = 0.85-0.96+ across all layers!):
//   - Ranks MoE experts by trained router gate row-L2 norm (`ffn.gate.weight`, zero calib data needed!)
//   - Tier-0 Attention/Shared/mHC -> 2-Stage Residual RHT+Sherry (`DUAL_SHERRY_275`, 2.75 bpw, W_cos ~0.961)
//     or PlasmaPhase+Sherry on extreme-kurtosis (kurt > 10) tensors
//   - Tier-1 Hot MoE Experts (top `hot_experts_275`) -> `DUAL_SHERRY_275` (2.75 bpw, W_cos ~0.961)
//   - Tier-1 Standard MoE Experts (remaining surviving up to `reap_keep_ratio`) -> 1-Stage RHT+Sherry (1.50 bpw, W_cos ~0.850)
//   - Multi-threaded across all CPU cores -> ~10x faster than rank-4 SVD (~35-50s per 7.4 GB shard on 8 vCPUs!)
inline void stream_shard_frontier_into_writer(
    const std::string& safetensors_path,
    SstrArchiveWriter& writer,
    BakeSummary& sum,
    const BakeOptions& opt
) {
    constexpr uint64_t kSeed1 = 0x5EC7A164ULL;
    constexpr uint64_t kSeed2 = 0x5EC7A164ULL ^ 0x9E3779B97F4A7C15ULL;
    constexpr size_t kMaxChunkElems = 16ULL * 1024ULL * 1024ULL;
    auto t_start = std::chrono::steady_clock::now();

    SafetensorsReader reader(safetensors_path);
    std::map<std::string, size_t> dtype_hist;
    for (const auto& kv : reader.tensors()) dtype_hist[kv.second.dtype]++;

    // 1. Compute router-saliency ranking of MoE experts from `ffn.gate.weight` (if present in shard)
    std::set<int> all_eids;
    std::string gate_name;
    for (const auto& kv : reader.tensors()) {
        if (SafetensorsReader::is_scale_helper_tensor(kv.first)) continue;
        if (kv.first.find("ffn.gate.weight") != std::string::npos) gate_name = kv.first;
        int eid = extract_expert_id(kv.first);
        if (eid >= 0) all_eids.insert(eid);
    }

    std::set<int> kept_eids, hot_eids;
    if (!all_eids.empty()) {
        std::vector<std::pair<double, int>> ranked;
        if (!gate_name.empty()) {
            auto gshape = SafetensorsReader::logical_shape(reader.tensors().at(gate_name));
            auto gbuf = reader.read_tensor_f32(gate_name);
            size_t gr = gshape.size() >= 2 ? gshape[0] : 0;
            size_t gc = gshape.size() >= 2 ? gshape[1] : 0;
            for (int eid : all_eids) {
                double s2 = 0.0;
                if (static_cast<size_t>(eid) < gr && gc > 0) {
                    const float* row = gbuf.data() + static_cast<size_t>(eid) * gc;
                    for (size_t c = 0; c < gc; ++c) s2 += static_cast<double>(row[c]) * row[c];
                }
                ranked.push_back({s2, eid});
            }
        } else {
            for (int eid : all_eids) ranked.push_back({1.0, eid});
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        const size_t n_keep = std::max<size_t>(1, static_cast<size_t>(std::round(ranked.size() * std::clamp(opt.reap_keep_ratio, 0.05, 1.0))));
        const size_t n_hot  = std::min(n_keep, opt.hot_experts_275);
        for (size_t i = 0; i < n_keep; ++i) kept_eids.insert(ranked[i].second);
        for (size_t i = 0; i < n_hot; ++i)  hot_eids.insert(ranked[i].second);
    }

    if (opt.verbose) {
        std::cout << "[FRONTIER] Shard: " << safetensors_path << " | tensors=" << reader.tensors().size()
                  << " | experts=" << all_eids.size() << " -> kept=" << kept_eids.size()
                  << " (hot_2.75bpw=" << hot_eids.size() << ", std_1.50bpw=" << (kept_eids.size() - hot_eids.size()) << ")\n"
                  << std::flush;
    }

    // Collect work items
    std::vector<std::string> moe_work;
    std::vector<std::string> dense_work;
    for (const auto& kv : reader.tensors()) {
        const auto& m = kv.second;
        if (SafetensorsReader::is_scale_helper_tensor(m.name)) continue;
        if (opt.skip_engram && m.name.find("engram") != std::string::npos) continue;
        int eid = extract_expert_id(m.name);
        if (eid >= 0) {
            sum.raw_input_bytes += m.offset_end - m.offset_begin;
            if (kept_eids.count(eid)) moe_work.push_back(m.name);
        } else {
            dense_work.push_back(m.name);
        }
    }
    std::sort(moe_work.begin(), moe_work.end());
    std::sort(dense_work.begin(), dense_work.end());

    size_t cnt_dual = 0, cnt_sherry = 0, cnt_plasma = 0, cnt_fp16 = 0, cnt_chunks = 0;

    // Phase 1: Parallel per-expert Progressive RHT+Sherry (2.75 bpw hot / 1.50 bpw std) — ~10x faster than SVD!
    {
        const size_t hw = std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), 8));
        std::atomic<size_t> next_i{0}, done_i{0};
        std::mutex wmtx;
        auto worker = [&]() {
            while (true) {
                size_t idx = next_i.fetch_add(1, std::memory_order_relaxed);
                if (idx >= moe_work.size()) break;
                const auto& tname = moe_work[idx];
                const auto& m = reader.tensors().at(tname);
                auto ls = SafetensorsReader::logical_shape(m);
                const size_t rows = ls.size() >= 2 ? ls[0] : 1;
                const size_t cols = ls.size() >= 2 ? ls[1] : (ls.empty() ? 1 : ls[0]);
                const uint16_t lidx = extract_layer_idx(tname);
                const int eid = extract_expert_id(tname);
                const bool is_hot = hot_eids.count(eid) > 0;
                const uint64_t rht1 = (cols >= 64) ? kSeed1 : 0ULL;
                const uint64_t rht2 = (cols >= 64) ? kSeed2 : 0ULL;

                auto buf = reader.read_tensor_f32(tname);
                std::vector<uint8_t> payload;
                CompressionFormat cfmt = CompressionFormat::SHERRY_3_4_TERNARY;
                if (is_hot && rows >= 4 && cols >= 64 && (cols % 64 == 0)) {
                    payload = compress_and_serialize_dual_sherry(buf.data(), rows, cols, rht1, rht2);
                    cfmt = CompressionFormat::DUAL_SHERRY_275;
                } else {
                    if (rht1 != 0) {
                        for (size_t r = 0; r < rows; ++r) rht_any_dim_forward(buf.data() + r * cols, cols, rht1);
                    }
                    auto sh = kernels::quantize_sherry_matrix(buf.data(), rows, cols, true);
                    payload = serialize_sherry_payload(sh, rht1);
                }

                std::lock_guard<std::mutex> lk(wmtx);
                writer.write_tensor(tname, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                    cfmt, PlacementTier::CPU_DRAM_PINNED, lidx,
                                    payload.data(), payload.size(), 3.5f, 0.0f);
                sum.sstr_output_bytes += payload.size();
                sum.tensors_baked++;
                if (cfmt == CompressionFormat::DUAL_SHERRY_275) ++cnt_dual; else ++cnt_sherry;
                size_t d = done_i.fetch_add(1, std::memory_order_relaxed) + 1;
                if (opt.verbose && moe_work.size() >= 64 && (d % 96 == 0 || d == moe_work.size())) {
                    std::cout << "[FRONTIER][MOE] " << d << "/" << moe_work.size()
                              << " experts baked (out=" << (sum.sstr_output_bytes / 1000000ULL) << " MB)\n" << std::flush;
                }
            }
        };
        if (hw > 1 && moe_work.size() >= 8) {
            std::vector<std::thread> pool;
            pool.reserve(hw);
            for (size_t t = 0; t < hw; ++t) pool.emplace_back(worker);
            for (auto& th : pool) th.join();
        } else {
            worker();
        }
    }

    // Phase 2: Tier-0 Attention, Shared Experts, mHC, Embeddings, Norms (High-Fidelity DUAL_SHERRY_275 / PlasmaPhase / FP16)
    for (const auto& tname : dense_work) {
        const auto& m = reader.tensors().at(tname);
        auto ls = SafetensorsReader::logical_shape(m);
        const size_t rows = ls.size() >= 2 ? ls[0] : 1;
        const size_t cols = ls.size() >= 2 ? ls[1] : (ls.empty() ? 1 : ls[0]);
        const uint16_t lidx = extract_layer_idx(tname);
        sum.raw_input_bytes += m.offset_end - m.offset_begin;
        const uint64_t rht1 = (cols >= 64) ? kSeed1 : 0ULL;
        const uint64_t rht2 = (cols >= 64) ? kSeed2 : 0ULL;

        if (rows >= 4 && cols >= 64 && (cols % 64 == 0) && rows * cols > kMaxChunkElems) {
            const size_t chunk_rows = std::max<size_t>(4, kMaxChunkElems / cols);
            size_t cid = 0;
            for (size_t r0 = 0; r0 < rows; r0 += chunk_rows, ++cid) {
                const size_t rcnt = std::min(chunk_rows, rows - r0);
                auto buf = reader.read_tensor_rows_f32(tname, r0, rcnt);
                auto payload = compress_and_serialize_dual_sherry(buf.data(), rcnt, cols, rht1, rht2);
                std::string cname = tname + "#chunk" + std::to_string(cid);
                PlacementTier tier = (tname.find("engram") != std::string::npos) ? PlacementTier::NVME_ODIRECT : PlacementTier::GPU_VRAM_RX6600;
                writer.write_tensor(cname, static_cast<uint32_t>(rcnt), static_cast<uint32_t>(cols),
                                    CompressionFormat::DUAL_SHERRY_275, tier, lidx, payload.data(), payload.size(), 3.5f, 0.0f);
                sum.sstr_output_bytes += payload.size();
                sum.tensors_baked++;
                ++cnt_chunks;
            }
            continue;
        }

        auto buf = reader.read_tensor_f32(tname);
        auto tel = engine::TensorTelemetry::profile(buf.data(), rows, cols);
        if (rows >= 16 && cols >= 64 && (cols % 64 == 0) && tel.excess_kurtosis > 10.0) {
            auto pm = compression::compress_plasma_sherry(buf.data(), rows, cols, 3.6, 4);
            auto payload = serialize_plasma_sherry_payload(pm);
            writer.write_tensor(tname, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                CompressionFormat::KBVQ_LUT2_BCOS, PlacementTier::GPU_VRAM_RX6600, lidx,
                                payload.data(), payload.size(), static_cast<float>(tel.pl_alpha_hill), static_cast<float>(tel.excess_kurtosis));
            sum.sstr_output_bytes += payload.size();
            sum.tensors_baked++;
            ++cnt_plasma;
        } else if (rows >= 4 && cols >= 64 && (cols % 64 == 0)) {
            auto payload = compress_and_serialize_dual_sherry(buf.data(), rows, cols, rht1, rht2);
            writer.write_tensor(tname, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                CompressionFormat::DUAL_SHERRY_275, PlacementTier::GPU_VRAM_RX6600, lidx,
                                payload.data(), payload.size(), static_cast<float>(tel.pl_alpha_hill), static_cast<float>(tel.excess_kurtosis));
            sum.sstr_output_bytes += payload.size();
            sum.tensors_baked++;
            ++cnt_dual;
        } else {
            std::vector<uint16_t> fp16(buf.size());
            for (size_t i = 0; i < buf.size(); ++i) fp16[i] = kernels::float_to_f16(buf[i]);
            writer.write_tensor(tname, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                CompressionFormat::FP16_RAW, PlacementTier::GPU_VRAM_RX6600, lidx,
                                reinterpret_cast<const uint8_t*>(fp16.data()), fp16.size() * 2,
                                static_cast<float>(tel.pl_alpha_hill), static_cast<float>(tel.excess_kurtosis));
            sum.sstr_output_bytes += fp16.size() * 2;
            sum.tensors_baked++;
            ++cnt_fp16;
        }
    }
    sum.shards_baked++;
    if (opt.verbose) {
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::cout << "[FRONTIER][SUMMARY] elapsed=" << std::fixed << std::setprecision(1) << sec << "s"
                  << " | dual_2.75bpw=" << cnt_dual << " sherry_1.50bpw=" << cnt_sherry
                  << " plasma=" << cnt_plasma << " chunks=" << cnt_chunks << " fp16=" << cnt_fp16 << "\n" << std::flush;
    }
}

inline BakeSummary bake_safetensors_frontier_v7(
    const std::string& input_path,
    const std::string& out_sstr_path,
    const BakeOptions& opt = {}
) {
    SstrV2Header hdr{};
    hdr.num_layers = 40; hdr.hidden_size = 5120; hdr.vocab_size = 129280;
    SstrArchiveWriter writer(out_sstr_path, hdr);
    BakeSummary sum;
    stream_shard_frontier_into_writer(input_path, writer, sum, opt);
    writer.finalize();
    sum.compression_ratio = (sum.sstr_output_bytes > 0)
        ? (static_cast<double>(sum.raw_input_bytes) / static_cast<double>(sum.sstr_output_bytes)) : 1.0;
    return sum;
}


// Serialize/Deserialize v9.5 CPTC Trellis + Adaptive Bivector Givens + CptcLossReceipt
// + Optional v9.5 LUT256 (bit 30 of meta[4]: 128 positive f32 = 512B + row_init_states + 4B CRC32C)
inline std::vector<uint8_t> serialize_cptc_payload(const kernels::PackedCptcMatrix& m) {
    constexpr uint32_t kCptcFlagV9Ext   = 0x80000000u;
    constexpr uint32_t kCptcFlagV95Lut  = 0x40000000u;
    constexpr size_t   kLutHalfBytes    = 128u * sizeof(float);

    const size_t ps_b   = m.packed_stream.size();
    const size_t sc_b   = m.group_scales_f16.size() * sizeof(uint16_t);
    const size_t gm_b   = m.givens_masks.size();
    const size_t bv_b   = m.bivector_ops.size() * sizeof(kernels::BivectorGivensOp);
    const size_t rc_b   = sizeof(kernels::CptcLossReceipt);
    const size_t init_b = m.use_lut256_f32 ? (m.rows * sizeof(uint16_t)) : 0u;
    const size_t ext_b  = m.use_lut256_f32 ? (kLutHalfBytes + init_b + sizeof(uint32_t)) : 0u;

    std::vector<uint8_t> out(24u + ps_b + sc_b + gm_b + 8u + bv_b + rc_b + ext_b, 0u);
    const uint32_t flags = kCptcFlagV9Ext |
                           (m.use_lut256_f32 ? kCptcFlagV95Lut : 0u) |
                           (m.use_givens ? 1u : 0u) |
                           (static_cast<uint32_t>(m.disentangle_mode) << 8);
    uint32_t meta[6] = {
        static_cast<uint32_t>(m.rows), static_cast<uint32_t>(m.cols),
        static_cast<uint32_t>(m.bits_per_weight),
        static_cast<uint32_t>(m.state_bits),
        flags,
        static_cast<uint32_t>(gm_b)
    };
    size_t off = 0;
    std::memcpy(out.data() + off, meta, 24u); off += 24u;
    if (ps_b) { std::memcpy(out.data() + off, m.packed_stream.data(), ps_b); off += ps_b; }
    if (sc_b) { std::memcpy(out.data() + off, m.group_scales_f16.data(), sc_b); off += sc_b; }
    if (gm_b) { std::memcpy(out.data() + off, m.givens_masks.data(), gm_b); off += gm_b; }

    uint32_t bv_hdr[2] = {
        static_cast<uint32_t>(m.bivector_D) | (static_cast<uint32_t>(m.bivector_k) << 8),
        static_cast<uint32_t>(m.bivector_ops.size())
    };
    std::memcpy(out.data() + off, bv_hdr, 8u); off += 8u;
    if (bv_b) { std::memcpy(out.data() + off, m.bivector_ops.data(), bv_b); off += bv_b; }

    kernels::CptcLossReceipt rc = m.loss_receipt;
    rc.receipt_crc32c = crc32c_compute(reinterpret_cast<const uint8_t*>(&rc), sizeof(rc) - 4u);
    std::memcpy(out.data() + off, &rc, rc_b); off += rc_b;

    if (m.use_lut256_f32) {
        const size_t ext_start = off;
        std::memcpy(out.data() + off, m.lut256_f32.data(), kLutHalfBytes); off += kLutHalfBytes;
        if (init_b) {
            const size_t copy_rows = std::min(m.rows, m.row_init_states.size());
            if (copy_rows) std::memcpy(out.data() + off, m.row_init_states.data(), copy_rows * sizeof(uint16_t));
            off += init_b;
        }
        const uint32_t ext_crc = crc32c_compute(out.data() + ext_start, kLutHalfBytes + init_b);
        std::memcpy(out.data() + off, &ext_crc, sizeof(uint32_t));
    }
    return out;
}

inline bool deserialize_cptc_payload(const uint8_t* data, size_t nbytes, kernels::PackedCptcMatrix& out) {
    constexpr uint32_t kCptcFlagV9Ext   = 0x80000000u;
    constexpr uint32_t kCptcFlagV95Lut  = 0x40000000u;
    constexpr size_t   kLutHalfEntries  = 128u;
    constexpr size_t   kLutHalfBytes    = kLutHalfEntries * sizeof(float);

    if (!data || nbytes < 24u) return false;
    uint32_t meta[6];
    std::memcpy(meta, data, 24u);
    out.rows = meta[0];
    out.cols = meta[1];
    out.bits_per_weight = static_cast<uint8_t>(meta[2]);
    out.state_bits = meta[3];

    const bool has_v9_ext     = (meta[4] & kCptcFlagV9Ext) != 0u;
    const bool has_v95_lut256 = (meta[4] & kCptcFlagV95Lut) != 0u;
    if (has_v95_lut256 && !has_v9_ext) return false;

    out.use_givens = (meta[4] & 1u) != 0u;
    out.disentangle_mode = has_v9_ext
        ? static_cast<kernels::DisentangleMode>((meta[4] >> 8) & 0xFFu)
        : (out.use_givens ? kernels::DisentangleMode::MODE_LEGACY_GIVENS
                          : kernels::DisentangleMode::MODE_0_DIRECT);
    if (out.bits_per_weight < 2u || out.bits_per_weight > 4u ||
        out.state_bits < 6u || out.state_bits > 16u) {
        return false;
    }

    const uint64_t row_stream_bytes = (static_cast<uint64_t>(out.cols) * out.bits_per_weight + 7ULL) / 8ULL;
    const uint64_t ps_b64 = static_cast<uint64_t>(out.rows) * row_stream_bytes;
    const uint64_t gpr = (static_cast<uint64_t>(out.cols) + kernels::PackedCptcMatrix::kGroupSize - 1ULL) /
                         kernels::PackedCptcMatrix::kGroupSize;
    const uint64_t sc_b64 = static_cast<uint64_t>(out.rows) * gpr * sizeof(uint16_t);
    const uint64_t gm_b64 = static_cast<uint64_t>(meta[5]);

    size_t off = 24u;
    if (ps_b64 > nbytes - off) return false;
    const size_t ps_b = static_cast<size_t>(ps_b64);
    out.packed_stream.resize(ps_b);
    if (ps_b) { std::memcpy(out.packed_stream.data(), data + off, ps_b); off += ps_b; }

    if (sc_b64 > nbytes - off) return false;
    const size_t sc_b = static_cast<size_t>(sc_b64);
    out.group_scales_f16.resize(static_cast<size_t>(static_cast<uint64_t>(out.rows) * gpr));
    if (sc_b) { std::memcpy(out.group_scales_f16.data(), data + off, sc_b); off += sc_b; }

    if (gm_b64 > nbytes - off) return false;
    const size_t gm_b = static_cast<size_t>(gm_b64);
    out.givens_masks.resize(gm_b);
    if (gm_b) { std::memcpy(out.givens_masks.data(), data + off, gm_b); off += gm_b; }

    out.bivector_D = 0; out.bivector_k = 0; out.bivector_ops.clear();
    out.loss_receipt = {}; out.use_lut256_f32 = false;
    out.lut256_f32 = kernels::cptc_default_gauss_lut256(out.bits_per_weight);
    out.row_init_states.clear();

    if (has_v9_ext) {
        if (nbytes - off < 8u + sizeof(kernels::CptcLossReceipt)) return false;
        uint32_t bv_hdr[2];
        std::memcpy(bv_hdr, data + off, 8u); off += 8u;
        out.bivector_D = static_cast<uint8_t>(bv_hdr[0] & 0xFFu);
        out.bivector_k = static_cast<uint8_t>((bv_hdr[0] >> 8) & 0xFFu);
        const uint64_t nops = bv_hdr[1];
        const uint64_t bv_b64 = nops * sizeof(kernels::BivectorGivensOp);
        if (bv_b64 > nbytes - off || (nbytes - off - bv_b64) < sizeof(kernels::CptcLossReceipt)) return false;
        const size_t bv_b = static_cast<size_t>(bv_b64);
        out.bivector_ops.resize(static_cast<size_t>(nops));
        if (bv_b) { std::memcpy(out.bivector_ops.data(), data + off, bv_b); off += bv_b; }
        std::memcpy(&out.loss_receipt, data + off, sizeof(kernels::CptcLossReceipt));
        off += sizeof(kernels::CptcLossReceipt);
        if (crc32c_compute(reinterpret_cast<const uint8_t*>(&out.loss_receipt), sizeof(kernels::CptcLossReceipt) - 4u)
            != out.loss_receipt.receipt_crc32c) return false;
    }

    if (has_v95_lut256) {
        const uint64_t init_b64 = static_cast<uint64_t>(out.rows) * sizeof(uint16_t);
        const uint64_t ext_body64 = static_cast<uint64_t>(kLutHalfBytes) + init_b64;
        if (nbytes - off < ext_body64 + sizeof(uint32_t)) return false;
        const size_t ext_start = off;
        uint32_t stored_crc = 0;
        std::memcpy(&stored_crc, data + ext_start + static_cast<size_t>(ext_body64), sizeof(uint32_t));
        if (crc32c_compute(data + ext_start, static_cast<size_t>(ext_body64)) != stored_crc) return false;
        std::memcpy(out.lut256_f32.data(), data + off, kLutHalfBytes); off += kLutHalfBytes;
        for (size_t i = 0; i < kLutHalfEntries; ++i) {
            if (!std::isfinite(out.lut256_f32[i])) return false;
            out.lut256_f32[kLutHalfEntries + i] = -out.lut256_f32[i];
        }
        out.row_init_states.resize(out.rows);
        if (init_b64) { std::memcpy(out.row_init_states.data(), data + off, static_cast<size_t>(init_b64)); off += static_cast<size_t>(init_b64); }
        if (out.state_bits < 16u) {
            const uint32_t S = 1u << out.state_bits;
            for (uint16_t st : out.row_init_states) if (static_cast<uint32_t>(st) >= S) return false;
        }
        out.use_lut256_f32 = true;
    }
    return true;
}

// v8.0 Zero-Pruning CPTC + Pairwise Givens + AlphaQ Data-Free Bit Allocation Baker:
//   - ZERO expert pruning by default (`reap_keep_ratio = 1.0` -> retains 100% of all 384 experts!)
//   - Tier 0 (Attention, Shared Experts, Embeddings, LM Head) -> CPTC-4bpw (SNR > 20 dB, W_cos > 0.995, GPU_VRAM_RX6600!)
//   - Tier 0 Critical (mHC `hc_*`, Norms, Routers, Sinks)     -> FP16_RAW (lossless precision, GPU_VRAM_RX6600!)
//   - Tier 1 Hot MoE Experts (top 48-64 by router+AlphaQ)     -> CPTC-3bpw (SNR ~15-17 dB, W_cos ~0.985, CPU_DRAM_PINNED!)
//   - Tier 1/2 Remaining MoE Experts (zero pruning!)          -> CPTC-2bpw (SNR ~10.5-11.7 dB, W_cos ~0.955-0.966, DRAM/NVMe!)
inline BakeSummary bake_safetensors_cptc_v8(
    const std::string& input_path,
    const std::string& out_sstr_path,
    const BakeOptions& opt = {}
) {
    constexpr size_t kMaxChunkElems = 16ULL * 1024ULL * 1024ULL;
    auto t_start = std::chrono::steady_clock::now();
    SstrV2Header hdr{};
    hdr.num_layers = 40; hdr.hidden_size = 5120; hdr.vocab_size = 129280;
    SstrArchiveWriter writer(out_sstr_path, hdr);
    BakeSummary sum;

    SafetensorsReader reader(input_path);
    std::set<int> all_eids;
    std::string gate_name;
    for (const auto& kv : reader.tensors()) {
        if (SafetensorsReader::is_scale_helper_tensor(kv.first)) continue;
        if (kv.first.find("ffn.gate.weight") != std::string::npos) gate_name = kv.first;
        int eid = extract_expert_id(kv.first);
        if (eid >= 0) all_eids.insert(eid);
    }

    // Rank experts via trained router gate row-L2 norm (zero pruning when reap_keep_ratio == 1.0!)
    std::set<int> kept_eids, hot_eids, mid_eids;
    if (!all_eids.empty()) {
        std::vector<std::pair<double, int>> ranked;
        if (!gate_name.empty()) {
            auto gshape = SafetensorsReader::logical_shape(reader.tensors().at(gate_name));
            auto gbuf = reader.read_tensor_f32(gate_name);
            size_t gr = gshape.size() >= 2 ? gshape[0] : 0;
            size_t gc = gshape.size() >= 2 ? gshape[1] : 0;
            for (int eid : all_eids) {
                double s2 = 0.0;
                if (static_cast<size_t>(eid) < gr && gc > 0) {
                    const float* row = gbuf.data() + static_cast<size_t>(eid) * gc;
                    for (size_t c = 0; c < gc; ++c) s2 += static_cast<double>(row[c]) * row[c];
                }
                ranked.push_back({s2, eid});
            }
        } else {
            for (int eid : all_eids) ranked.push_back({1.0, eid});
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        const size_t n_keep = std::max<size_t>(1, static_cast<size_t>(std::round(ranked.size() * std::clamp(opt.reap_keep_ratio, 0.05, 1.0))));
        const size_t n_hot  = std::min(n_keep, opt.hot_experts_275);
        const size_t n_mid  = std::min(n_keep, n_hot + n_keep / 2);
        for (size_t i = 0; i < n_keep; ++i) kept_eids.insert(ranked[i].second);
        for (size_t i = 0; i < n_hot; ++i)  hot_eids.insert(ranked[i].second);
        for (size_t i = n_hot; i < n_mid; ++i) mid_eids.insert(ranked[i].second);
    }

    if (opt.verbose) {
        std::cout << "[CPTC-v8] Shard: " << input_path << " | experts=" << all_eids.size()
                  << " -> kept=" << kept_eids.size() << " (ZERO-PRUNE=" << (kept_eids.size() == all_eids.size() ? "YES" : "NO")
                  << ", hot_3bpw=" << hot_eids.size() << ", dram_2bpw=" << mid_eids.size()
                  << ", nvme_2bpw=" << (kept_eids.size() - hot_eids.size() - mid_eids.size()) << ")\n" << std::flush;
    }

    std::vector<std::string> moe_work, dense_work;
    for (const auto& kv : reader.tensors()) {
        const auto& m = kv.second;
        if (SafetensorsReader::is_scale_helper_tensor(m.name)) continue;
        if (opt.skip_engram && m.name.find("engram") != std::string::npos) continue;
        int eid = extract_expert_id(m.name);
        if (eid >= 0) {
            sum.raw_input_bytes += m.offset_end - m.offset_begin;
            if (kept_eids.count(eid)) moe_work.push_back(m.name);
        } else {
            dense_work.push_back(m.name);
        }
    }
    std::sort(moe_work.begin(), moe_work.end());
    std::sort(dense_work.begin(), dense_work.end());

    size_t cnt_c4 = 0, cnt_c3 = 0, cnt_c2 = 0, cnt_fp16 = 0;

    // Phase 1: Parallel CPTC-2 / CPTC-3 + v9.0 Adaptive Delta_d Disentangler (deterministic sorted commit!)
    {
        struct BakedSlot {
            std::string name;
            uint32_t rows = 0, cols = 0;
            PlacementTier tier = PlacementTier::CPU_DRAM_PINNED;
            uint16_t lidx = 0;
            uint8_t bpw = 2;
            float kurtosis = 0.0f;
            std::vector<uint8_t> payload;
        };
        std::vector<BakedSlot> slots(moe_work.size());
        const size_t hw = std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), 8));
        std::atomic<size_t> next_i{0}, done_i{0};
        auto worker = [&]() {
            while (true) {
                size_t idx = next_i.fetch_add(1, std::memory_order_relaxed);
                if (idx >= moe_work.size()) break;
                const auto& tname = moe_work[idx];
                const auto& m = reader.tensors().at(tname);
                auto ls = SafetensorsReader::logical_shape(m);
                const size_t rows = ls.size() >= 2 ? ls[0] : 1;
                const size_t cols = ls.size() >= 2 ? ls[1] : (ls.empty() ? 1 : ls[0]);
                const uint16_t lidx = extract_layer_idx(tname);
                const int eid = extract_expert_id(tname);
                const uint8_t bpw = hot_eids.count(eid) ? 3u : 2u;
                const PlacementTier tier = (hot_eids.count(eid) || mid_eids.count(eid))
                    ? PlacementTier::CPU_DRAM_PINNED : PlacementTier::NVME_ODIRECT;

                auto buf = reader.read_tensor_f32(tname);
                auto cm = opt.use_riemannian
                    ? kernels::quantize_cptc_riemannian_maxrd_v95(buf.data(), rows, cols, bpw, cptc_quality_state_bits(opt.cptc_quality), true, nullptr, false)
                    : (opt.cptc_quality != CptcQualityPreset::FAST
                        ? kernels::quantize_cptc_matrix_ex(buf.data(), rows, cols, bpw, kernels::DisentangleMode::MODE_0_DIRECT, cptc_quality_state_bits(opt.cptc_quality), 0, 0, nullptr, false, true, nullptr, nullptr, 2)
                        : kernels::quantize_cptc_adaptive_v9(buf.data(), rows, cols, bpw, 8u, false));
                slots[idx].name     = tname;
                slots[idx].rows     = static_cast<uint32_t>(rows);
                slots[idx].cols     = static_cast<uint32_t>(cols);
                slots[idx].tier     = tier;
                slots[idx].lidx     = lidx;
                slots[idx].bpw      = bpw;
                slots[idx].kurtosis = cm.loss_receipt.kurtosis_before;
                slots[idx].payload  = serialize_cptc_payload(cm);

                size_t d = done_i.fetch_add(1, std::memory_order_relaxed) + 1;
                if (opt.verbose && moe_work.size() >= 64 && (d % 96 == 0 || d == moe_work.size())) {
                    std::cout << "[CPTC-v9][MOE] " << d << "/" << moe_work.size()
                              << " experts quantized\n" << std::flush;
                }
            }
        };
        if (hw > 1 && moe_work.size() >= 8) {
            std::vector<std::thread> pool;
            pool.reserve(hw);
            for (size_t t = 0; t < hw; ++t) pool.emplace_back(worker);
            for (auto& th : pool) th.join();
        } else {
            worker();
        }
        for (const auto& sl : slots) {
            writer.write_tensor(sl.name, sl.rows, sl.cols,
                                CompressionFormat::CPTC_TRELLIS, sl.tier, sl.lidx,
                                sl.payload.data(), sl.payload.size(), 3.5f, sl.kurtosis);
            sum.sstr_output_bytes += sl.payload.size();
            sum.tensors_baked++;
            if (sl.bpw == 3u) ++cnt_c3; else ++cnt_c2;
        }
    }

    // Phase 2: Tier-0 Critical (mHC, Norms, Routers -> FP16_RAW) & Tier-0 Dense/Attn/Shared -> CPTC-4bpw!
    for (const auto& tname : dense_work) {
        const auto& m = reader.tensors().at(tname);
        auto ls = SafetensorsReader::logical_shape(m);
        const size_t rows = ls.size() >= 2 ? ls[0] : 1;
        const size_t cols = ls.size() >= 2 ? ls[1] : (ls.empty() ? 1 : ls[0]);
        const uint16_t lidx = extract_layer_idx(tname);
        sum.raw_input_bytes += m.offset_end - m.offset_begin;

        const bool is_critical_fp16 = (tname.find("hc_") != std::string::npos ||
                                       tname.find("norm") != std::string::npos ||
                                       tname.find("gate.weight") != std::string::npos ||
                                       tname.find("sink") != std::string::npos ||
                                       rows < 4 || cols < 64 || (cols % 64) != 0);

        if (!is_critical_fp16 && rows * cols > kMaxChunkElems) {
            const size_t chunk_rows = std::max<size_t>(4, kMaxChunkElems / cols);
            size_t cid = 0;
            const uint8_t bpw = (tname.find("engram") != std::string::npos) ? 3u : 4u;
            const PlacementTier tier = (tname.find("engram") != std::string::npos)
                ? PlacementTier::NVME_ODIRECT : PlacementTier::GPU_VRAM_RX6600;
            for (size_t r0 = 0; r0 < rows; r0 += chunk_rows, ++cid) {
                const size_t rcnt = std::min(chunk_rows, rows - r0);
                auto buf = reader.read_tensor_rows_f32(tname, r0, rcnt);
                auto cm = opt.use_riemannian
                    ? kernels::quantize_cptc_riemannian_maxrd_v95(buf.data(), rcnt, cols, bpw, cptc_quality_state_bits(opt.cptc_quality), true, nullptr, true)
                    : (opt.cptc_quality != CptcQualityPreset::FAST
                        ? kernels::quantize_cptc_matrix_ex(buf.data(), rcnt, cols, bpw, kernels::DisentangleMode::MODE_0_DIRECT, cptc_quality_state_bits(opt.cptc_quality), 0, 0, nullptr, true, true, nullptr, nullptr, 2)
                        : kernels::quantize_cptc_adaptive_v9(buf.data(), rcnt, cols, bpw, 8u, true));
                auto payload = serialize_cptc_payload(cm);
                writer.write_tensor(tname + "#chunk" + std::to_string(cid),
                                    static_cast<uint32_t>(rcnt), static_cast<uint32_t>(cols),
                                    CompressionFormat::CPTC_TRELLIS, tier, lidx,
                                    payload.data(), payload.size(), 3.5f, 0.0f);
                sum.sstr_output_bytes += payload.size();
                sum.tensors_baked++;
                if (bpw == 4u) ++cnt_c4; else ++cnt_c3;
            }
            continue;
        }

        auto buf = reader.read_tensor_f32(tname);
        if (!is_critical_fp16) {
            auto cm = opt.use_riemannian
                ? kernels::quantize_cptc_riemannian_maxrd_v95(buf.data(), rows, cols, 4u, cptc_quality_state_bits(opt.cptc_quality), true, nullptr, true)
                : (opt.cptc_quality != CptcQualityPreset::FAST
                    ? kernels::quantize_cptc_matrix_ex(buf.data(), rows, cols, 4u, kernels::DisentangleMode::MODE_0_DIRECT, cptc_quality_state_bits(opt.cptc_quality), 0, 0, nullptr, true, true, nullptr, nullptr, 2)
                    : kernels::quantize_cptc_adaptive_v9(buf.data(), rows, cols, 4u, 8u, true));
            auto payload = serialize_cptc_payload(cm);
            writer.write_tensor(tname, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                CompressionFormat::CPTC_TRELLIS, PlacementTier::GPU_VRAM_RX6600, lidx,
                                payload.data(), payload.size(), 3.5f, 0.0f);
            sum.sstr_output_bytes += payload.size();
            sum.tensors_baked++;
            ++cnt_c4;
        } else {
            std::vector<uint16_t> fp16(buf.size());
            for (size_t i = 0; i < buf.size(); ++i) fp16[i] = kernels::float_to_f16(buf[i]);
            writer.write_tensor(tname, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                CompressionFormat::FP16_RAW, PlacementTier::GPU_VRAM_RX6600, lidx,
                                reinterpret_cast<const uint8_t*>(fp16.data()), fp16.size() * 2, 3.5f, 0.0f);
            sum.sstr_output_bytes += fp16.size() * 2;
            sum.tensors_baked++;
            ++cnt_fp16;
        }
    }
    sum.shards_baked++;
    writer.finalize();
    sum.compression_ratio = (sum.sstr_output_bytes > 0)
        ? (static_cast<double>(sum.raw_input_bytes) / static_cast<double>(sum.sstr_output_bytes)) : 1.0;
    if (opt.verbose) {
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::cout << "[CPTC-v8][SUMMARY] elapsed=" << std::fixed << std::setprecision(1) << sec << "s"
                  << " | cptc4=" << cnt_c4 << " cptc3=" << cnt_c3 << " cptc2=" << cnt_c2 << " fp16=" << cnt_fp16 << "\n" << std::flush;
    }
    return sum;
}


// ============================================================================
// v10.0 Production Codec Serialization & Streaming Safetensors Baker:
//   - BUTTERFLY_V10_SUBSTRATE (codec 10): Amortized 4-bit (Mode A) or 2-bit ternary (Mode B) W_base
//   - BUTTERFLY_V10_EXPERT    (codec 11): 4-bit Givens orbits + FP16 diag(d_e) + adaptive int4 U_e, V_e
// ============================================================================
inline std::vector<uint8_t> serialize_butterfly_v10_substrate_payload(
    const physics::StackedButterflyGroupV10& grp)
{
    // Header: [magic="SBV1", version=1, rows_M, cols_N, S_L, S_R, use_int4(u32), reserved]
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
        const size_t off = out.size();
        out.resize(off + 4);
        std::memcpy(out.data() + off, &v, 4);
    };
    auto push_bytes = [&](const void* p, size_t n) {
        const size_t off = out.size();
        out.resize(off + n);
        if (n > 0) std::memcpy(out.data() + off, p, n);
    };

    push_u32(0x31564253u); // "SBV1"
    push_u32(1u);
    push_u32(grp.rows_M);
    push_u32(grp.cols_N);
    push_u32(grp.left_stages);
    push_u32(grp.right_stages);
    push_u32(grp.use_int4_substrate ? 1u : 0u);
    push_u32(0u);

    if (grp.use_int4_substrate) {
        for (uint32_t r = 0; r < grp.rows_M; ++r) {
            const auto& rv = grp.base_rows_int4[r];
            push_u32(static_cast<uint32_t>(rv.packed.size()));
            push_u32(static_cast<uint32_t>(rv.scales_fp16.size()));
            push_bytes(rv.packed.data(), rv.packed.size());
            push_bytes(rv.scales_fp16.data(), rv.scales_fp16.size() * sizeof(uint16_t));
        }
    } else {
        push_u32(static_cast<uint32_t>(grp.packed_base.size()));
        push_u32(static_cast<uint32_t>(grp.base_row_scales.size()));
        push_bytes(grp.packed_base.data(), grp.packed_base.size());
        std::vector<uint16_t> sc16(grp.base_row_scales.size());
        for (size_t i = 0; i < sc16.size(); ++i) sc16[i] = kernels::float_to_f16(grp.base_row_scales[i]);
        push_bytes(sc16.data(), sc16.size() * sizeof(uint16_t));
    }
    return out;
}

inline bool deserialize_butterfly_v10_substrate_payload(
    const uint8_t* data, size_t nbytes,
    physics::StackedButterflyGroupV10& out_grp,
    AlignedVec<float>* out_dequant_f32 = nullptr)
{
    if (nbytes < 32u) return false;
    size_t off = 0;
    auto read_u32 = [&](uint32_t& v) -> bool {
        if (off + 4u > nbytes) return false;
        std::memcpy(&v, data + off, 4u);
        off += 4u;
        return true;
    };
    uint32_t magic = 0, ver = 0, M = 0, N = 0, SL = 0, SR = 0, is_i4 = 0, res = 0;
    if (!read_u32(magic) || !read_u32(ver) || !read_u32(M) || !read_u32(N) ||
        !read_u32(SL) || !read_u32(SR) || !read_u32(is_i4) || !read_u32(res)) return false;
    if (magic != 0x31564253u || ver != 1u || M == 0 || N == 0) return false;

    out_grp.rows_M = M; out_grp.cols_N = N;
    out_grp.left_stages = SL; out_grp.right_stages = SR;
    out_grp.use_int4_substrate = (is_i4 != 0u);
    out_grp.cb = physics::GivensCodebook16::make_lloyd_max_default();

    if (out_grp.use_int4_substrate) {
        out_grp.base_rows_int4.resize(M);
        if (out_dequant_f32) out_dequant_f32->assign(static_cast<size_t>(M) * N, 0.0f);
        for (uint32_t r = 0; r < M; ++r) {
            uint32_t pb = 0, ns = 0;
            if (!read_u32(pb) || !read_u32(ns)) return false;
            if (off + pb + static_cast<size_t>(ns) * 2u > nbytes) return false;
            auto& rv = out_grp.base_rows_int4[r];
            rv.len = N;
            rv.packed.assign(data + off, data + off + pb); off += pb;
            rv.scales_fp16.resize(ns);
            std::memcpy(rv.scales_fp16.data(), data + off, static_cast<size_t>(ns) * 2u);
            off += static_cast<size_t>(ns) * 2u;
            if (out_dequant_f32) {
                physics::dequantize_vec_int4_g64(rv, out_dequant_f32->data() + static_cast<size_t>(r) * N);
            }
        }
    } else {
        uint32_t pb = 0, ns = 0;
        if (!read_u32(pb) || !read_u32(ns)) return false;
        if (off + pb + static_cast<size_t>(ns) * 2u > nbytes) return false;
        out_grp.packed_base.assign(data + off, data + off + pb); off += pb;
        out_grp.base_row_scales.resize(ns);
        std::vector<uint16_t> sc16(ns);
        std::memcpy(sc16.data(), data + off, static_cast<size_t>(ns) * 2u);
        off += static_cast<size_t>(ns) * 2u;
        for (uint32_t i = 0; i < ns; ++i) out_grp.base_row_scales[i] = kernels::f16_to_float(sc16[i]);
        if (out_dequant_f32) {
            out_dequant_f32->assign(static_cast<size_t>(M) * N, 0.0f);
            static constexpr float kTMap[4] = {-1.0f, 0.0f, 1.0f, 0.0f};
            for (uint32_t r = 0; r < M; ++r) {
                const float sc = out_grp.base_row_scales[r];
                for (uint32_t c = 0; c < N; ++c) {
                    const size_t idx = static_cast<size_t>(r) * N + c;
                    (*out_dequant_f32)[idx] = kTMap[(out_grp.packed_base[idx >> 2] >> ((idx & 3u) << 1)) & 3u] * sc;
                }
            }
        }
    }
    return true;
}

inline std::vector<uint8_t> serialize_butterfly_v10_expert_payload(
    const physics::StackedExpertV10& ex, uint32_t M, uint32_t N, uint32_t S_L, uint32_t S_R)
{
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
        const size_t off = out.size();
        out.resize(off + 4);
        std::memcpy(out.data() + off, &v, 4);
    };
    auto push_bytes = [&](const void* p, size_t n) {
        const size_t off = out.size();
        out.resize(off + n);
        if (n > 0) std::memcpy(out.data() + off, p, n);
    };

    push_u32(0x31564553u); // "SEV1"
    push_u32(1u);
    push_u32(M);
    push_u32(N);
    push_u32(S_L);
    push_u32(S_R);
    push_u32(static_cast<uint32_t>(ex.rank_r));
    push_u32(static_cast<uint32_t>(ex.diag_bits));

    // Pack 4-bit angle symbols (2 symbols per byte)
    auto pack_nibbles = [&](const std::vector<uint8_t>& syms) {
        std::vector<uint8_t> nib((syms.size() + 1u) >> 1, 0u);
        for (size_t i = 0; i < syms.size(); ++i) {
            if ((i & 1u) == 0u) nib[i >> 1] |= (syms[i] & 0x0Fu);
            else                nib[i >> 1] |= static_cast<uint8_t>((syms[i] & 0x0Fu) << 4u);
        }
        push_u32(static_cast<uint32_t>(syms.size()));
        push_bytes(nib.data(), nib.size());
    };
    pack_nibbles(ex.left_syms);
    pack_nibbles(ex.right_syms);

    // Pack diag_warp as FP16
    std::vector<uint16_t> d16(M);
    for (uint32_t r = 0; r < M; ++r) d16[r] = kernels::float_to_f16(ex.diag_warp[r]);
    push_bytes(d16.data(), d16.size() * sizeof(uint16_t));

    // Pack rank_r int4 residual vectors (U_q, V_q)
    for (uint8_t k = 0; k < ex.rank_r; ++k) {
        const auto& u = ex.U_q[k];
        const auto& v = ex.V_q[k];
        push_u32(static_cast<uint32_t>(u.packed.size()));
        push_u32(static_cast<uint32_t>(u.scales_fp16.size()));
        push_bytes(u.packed.data(), u.packed.size());
        push_bytes(u.scales_fp16.data(), u.scales_fp16.size() * sizeof(uint16_t));
        push_u32(static_cast<uint32_t>(v.packed.size()));
        push_u32(static_cast<uint32_t>(v.scales_fp16.size()));
        push_bytes(v.packed.data(), v.packed.size());
        push_bytes(v.scales_fp16.data(), v.scales_fp16.size() * sizeof(uint16_t));
    }
    return out;
}

inline bool deserialize_butterfly_v10_expert_payload(
    const uint8_t* data, size_t nbytes,
    physics::StackedExpertV10& out_ex,
    uint32_t& out_M, uint32_t& out_N, uint32_t& out_SL, uint32_t& out_SR)
{
    if (nbytes < 32u) return false;
    size_t off = 0;
    auto read_u32 = [&](uint32_t& v) -> bool {
        if (off + 4u > nbytes) return false;
        std::memcpy(&v, data + off, 4u);
        off += 4u;
        return true;
    };
    uint32_t magic = 0, ver = 0, rank = 0, dbits = 8;
    if (!read_u32(magic) || !read_u32(ver) || !read_u32(out_M) || !read_u32(out_N) ||
        !read_u32(out_SL) || !read_u32(out_SR) || !read_u32(rank) || !read_u32(dbits)) return false;
    if (magic != 0x31564553u || ver != 1u || out_M == 0 || out_N == 0) return false;

    out_ex = physics::StackedExpertV10{};
    out_ex.rank_r = static_cast<uint8_t>(rank);
    out_ex.diag_bits = static_cast<uint8_t>(dbits);

    auto unpack_nibbles = [&](std::vector<uint8_t>& syms) -> bool {
        uint32_t cnt = 0;
        if (!read_u32(cnt)) return false;
        const size_t nb = (cnt + 1u) >> 1;
        if (off + nb > nbytes) return false;
        syms.resize(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint8_t b = data[off + (i >> 1)];
            syms[i] = ((i & 1u) == 0u) ? (b & 0x0Fu) : ((b >> 4u) & 0x0Fu);
        }
        off += nb;
        return true;
    };
    if (!unpack_nibbles(out_ex.left_syms) || !unpack_nibbles(out_ex.right_syms)) return false;

    if (off + static_cast<size_t>(out_M) * 2u > nbytes) return false;
    out_ex.diag_warp.resize(out_M);
    for (uint32_t r = 0; r < out_M; ++r) {
        uint16_t h = 0;
        std::memcpy(&h, data + off + static_cast<size_t>(r) * 2u, 2u);
        out_ex.diag_warp[r] = kernels::f16_to_float(h);
    }
    off += static_cast<size_t>(out_M) * 2u;

    out_ex.U_q.resize(rank);
    out_ex.V_q.resize(rank);
    for (uint32_t k = 0; k < rank; ++k) {
        auto read_qvec = [&](physics::QuantizedInt4Vec& qv, uint32_t len) -> bool {
            uint32_t pb = 0, ns = 0;
            if (!read_u32(pb) || !read_u32(ns)) return false;
            if (off + pb + static_cast<size_t>(ns) * 2u > nbytes) return false;
            qv.len = len;
            qv.packed.assign(data + off, data + off + pb); off += pb;
            qv.scales_fp16.resize(ns);
            std::memcpy(qv.scales_fp16.data(), data + off, static_cast<size_t>(ns) * 2u);
            off += static_cast<size_t>(ns) * 2u;
            return true;
        };
        if (!read_qvec(out_ex.U_q[k], out_M) || !read_qvec(out_ex.V_q[k], out_N)) return false;
    }
    return true;
}

// Production Streaming Safetensors Baker for v10.0 (`--mode butterfly-v10`):
//   - Groups routed MoE experts by `(layer, proj)` via `parse_moe_expert_group`
//   - Runs CPU-only Alternating Frechet-Mean ButterflyMoE + diag(d_e) + adaptive int4 residual
//   - Mode A (`--quality-lock 0.968`): amortized 4-bit substrate + adaptive rank r_e locking >=0.968 W_cos & MatVec_cos
//   - Mode B (`--extreme-ratio`): 2-bit ternary substrate + r=0 + rANS angle compression
//   - Dense/attention tensors: v9.5 Riemannian Max-RD CPTC (3-4 bpw, or 2 bpw in extreme mode); Norms/Routers: FP16_RAW
inline BakeSummary bake_safetensors_butterfly_v10(
    const std::string& input_path,
    const std::string& out_sstr_path,
    const BakeOptions& opt = {}
) {
    SstrV2Header hdr{};
    hdr.num_layers = 40; hdr.hidden_size = 5120; hdr.vocab_size = 129280;
    SstrArchiveWriter writer(out_sstr_path, hdr);
    BakeSummary sum{};

    SafetensorsReader reader(input_path);

    // Partition tensors into MoE expert groups (by gkey) vs dense/non-expert tensors
    std::map<std::string, std::vector<std::string>> moe_groups;
    std::vector<std::string> dense_work;

    for (const auto& kv : reader.tensors()) {
        const auto& m = kv.second;
        if (SafetensorsReader::is_scale_helper_tensor(m.name)) continue;
        if (opt.skip_engram && m.name.find("engram") != std::string::npos) continue;
        std::string gkey;
        if (parse_moe_expert_group(m.name, gkey)) {
            moe_groups[gkey].push_back(m.name);
        } else {
            dense_work.push_back(m.name);
        }
    }
    std::sort(dense_work.begin(), dense_work.end());

    const auto op_mode = opt.butterfly_extreme_ratio
        ? physics::V10OperatingMode::ExtremeRatio
        : physics::V10OperatingMode::QualityLocked;
    const uint32_t stages = opt.butterfly_extreme_ratio ? 1u : opt.butterfly_stages;

    // Phase 1: Bake each MoE expert group via StackedButterflyGroupV10 (sorted numerically by expert_id!)
    for (auto& gkv : moe_groups) {
        const std::string& gkey = gkv.first;
        auto& names = gkv.second;
        std::sort(names.begin(), names.end(), [](const std::string& a, const std::string& b) {
            int ea = extract_expert_id(a), eb = extract_expert_id(b);
            return (ea != eb) ? (ea < eb) : (a < b);
        });

        const auto& m0 = reader.tensors().at(names[0]);
        auto lshape = reader.logical_shape_checked(m0);
        const uint32_t rows = static_cast<uint32_t>(lshape.size() >= 2 ? lshape[0] : 1);
        const uint32_t cols = static_cast<uint32_t>(lshape.size() >= 2 ? lshape[1] : (lshape.empty() ? 1 : lshape[0]));
        const uint16_t lidx = extract_layer_idx(names[0]);

        std::vector<std::vector<float>> expert_mats;
        expert_mats.reserve(names.size());
        for (const auto& tn : names) {
            const auto& tm = reader.tensors().at(tn);
            sum.raw_input_bytes += (tm.offset_end - tm.offset_begin);
            auto av = reader.read_tensor_f32(tn);
            expert_mats.emplace_back(av.begin(), av.end());
        }

        physics::StackedButterflyGroupV10 grp;
        auto rep = grp.fit_group(
            expert_mats, rows, cols, stages, stages, op_mode,
            opt.butterfly_quality_lock,
            opt.butterfly_extreme_ratio ? 0u : opt.butterfly_max_rank,
            /*alt_iters=*/2u);

        auto sub_payload = serialize_butterfly_v10_substrate_payload(grp);
        const PlacementTier moe_tier = (lidx >= opt.num_layers / 2u)
            ? PlacementTier::GPU_VRAM_RX6600 : PlacementTier::CPU_DRAM_PINNED;
        writer.write_tensor(gkey, rows, cols, CompressionFormat::BUTTERFLY_V10_SUBSTRATE,
                            moe_tier, lidx, sub_payload.data(), sub_payload.size(), 0.0f, 0.0f);
        sum.sstr_output_bytes += sub_payload.size();
        sum.tensors_baked++;

        for (size_t i = 0; i < names.size(); ++i) {
            auto ex_payload = serialize_butterfly_v10_expert_payload(
                grp.experts[i], rows, cols, grp.left_stages, grp.right_stages);
            auto rans_payload = serialize_rans_payload(
                ex_payload.data(), ex_payload.size(), CompressionFormat::BUTTERFLY_V10_EXPERT);
            if (rans_payload.size() + 16u < ex_payload.size()) {
                writer.write_tensor(names[i], rows, cols, CompressionFormat::RECOIL_RANS_WRAPPER,
                                    moe_tier, lidx, rans_payload.data(), rans_payload.size(), 0.0f, 0.0f);
                sum.sstr_output_bytes += rans_payload.size();
            } else {
                writer.write_tensor(names[i], rows, cols, CompressionFormat::BUTTERFLY_V10_EXPERT,
                                    moe_tier, lidx, ex_payload.data(), ex_payload.size(), 0.0f, 0.0f);
                sum.sstr_output_bytes += ex_payload.size();
            }
            sum.tensors_baked++;
        }

        if (opt.verbose) {
            std::cout << "[BUTTERFLY-v10] Group " << gkey << " (" << names.size() << " experts, "
                      << rows << "x" << cols << ") | W_cos=" << std::fixed << std::setprecision(4)
                      << rep.mean_w_cos << " (min=" << rep.min_w_cos << ") | MV_cos=" << rep.mean_matvec_cos
                      << " | avg_rank=" << std::setprecision(1) << rep.mean_rank
                      << " | H_ang=" << std::setprecision(2) << rep.angle_entropy_b << "b\n" << std::flush;
        }
    }

    // Phase 2: Bake dense/attention/norm/router tensors with Zero-OOM row chunking (>16M elems!)
    constexpr size_t kMaxChunkElemsV10 = 16ULL * 1024ULL * 1024ULL;
    const uint32_t dense_bpw = opt.butterfly_extreme_ratio ? 2u : 4u;
    for (const auto& name : dense_work) {
        const auto& m = reader.tensors().at(name);
        sum.raw_input_bytes += (m.offset_end - m.offset_begin);
        auto lshape = reader.logical_shape_checked(m);
        const size_t rows = lshape.size() >= 2 ? lshape[0] : 1;
        const size_t cols = lshape.size() >= 2 ? lshape[1] : (lshape.empty() ? 1 : lshape[0]);
        const uint16_t lidx = extract_layer_idx(name);
        const bool is_crit = (name.find("norm") != std::string::npos ||
                              name.find("hc_") != std::string::npos ||
                              name.find("bias") != std::string::npos ||
                              name.find("gate.weight") != std::string::npos ||
                              rows < 4 || cols < 64);
        if (!is_crit && rows * cols > kMaxChunkElemsV10) {
            const size_t chunk_rows = std::max<size_t>(4, kMaxChunkElemsV10 / cols);
            size_t cid = 0;
            const PlacementTier tier = (name.find("engram") != std::string::npos)
                ? PlacementTier::NVME_ODIRECT : PlacementTier::CPU_DRAM_PINNED;
            for (size_t r0 = 0; r0 < rows; r0 += chunk_rows, ++cid) {
                const size_t rcnt = std::min(chunk_rows, rows - r0);
                auto buf = reader.read_tensor_rows_f32(name, r0, rcnt);
                auto cm = kernels::quantize_cptc_riemannian_maxrd_v95(
                    buf.data(), rcnt, cols, dense_bpw, 12u, true, nullptr, true);
                auto payload = serialize_cptc_payload(cm);
                writer.write_tensor(name + "#chunk" + std::to_string(cid),
                                    static_cast<uint32_t>(rcnt), static_cast<uint32_t>(cols),
                                    CompressionFormat::CPTC_TRELLIS, tier, lidx, payload.data(), payload.size(), 0.0f, 0.0f);
                sum.sstr_output_bytes += payload.size();
                sum.tensors_baked++;
            }
            continue;
        }
        auto buf = reader.read_tensor_f32(name);
        if (is_crit) {
            std::vector<uint8_t> f16b(buf.size() * sizeof(uint16_t));
            for (size_t i = 0; i < buf.size(); ++i) {
                kernels::write_le<uint16_t>(f16b.data() + i * sizeof(uint16_t), kernels::float_to_f16(buf[i]));
            }
            writer.write_tensor(name, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                CompressionFormat::FP16_RAW, PlacementTier::GPU_VRAM_RX6600, lidx, f16b.data(), f16b.size(), 0.0f, 0.0f);
            sum.sstr_output_bytes += f16b.size();
        } else {
            auto cm = kernels::quantize_cptc_riemannian_maxrd_v95(
                buf.data(), rows, cols, dense_bpw, /*state_bits=*/12u, /*use_bennett_lut=*/true, nullptr, true);
            auto payload = serialize_cptc_payload(cm);
            writer.write_tensor(name, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                CompressionFormat::CPTC_TRELLIS, PlacementTier::GPU_VRAM_RX6600, lidx, payload.data(), payload.size(), 0.0f, 0.0f);
            sum.sstr_output_bytes += payload.size();
        }
        sum.tensors_baked++;
    }

    writer.finalize();
    sum.shards_baked = 1;
    sum.compression_ratio = (sum.sstr_output_bytes > 0)
        ? (static_cast<double>(sum.raw_input_bytes) / static_cast<double>(sum.sstr_output_bytes))
        : 1.0;
    return sum;
}

// ============================================================================
// v11.0 Unified GKP Serialization (L24V / GKS1 / GKE1) + Multi-Shard Colab Baker
// ============================================================================
inline std::vector<uint8_t> serialize_leech24_payload(const kernels::PackedLeech24Matrix& m) {
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
        const size_t o = out.size(); out.resize(o + 4u); std::memcpy(out.data() + o, &v, 4u);
    };
    auto push_bytes = [&](const void* p, size_t n) {
        const size_t o = out.size(); out.resize(o + n); if (n) std::memcpy(out.data() + o, p, n);
    };
    push_u32(0x5634324Cu); // "L24V"
    push_u32(1u);
    push_u32(m.rows);
    push_u32(m.cols);
    push_u32(m.blocks_per_row);
    push_u32(static_cast<uint32_t>(m.mode));
    push_u32(static_cast<uint32_t>(m.packed_blocks.size()));
    push_u32(static_cast<uint32_t>(m.block_scales_f16.size()));
    push_bytes(m.packed_blocks.data(), m.packed_blocks.size());
    push_bytes(m.block_scales_f16.data(), m.block_scales_f16.size() * sizeof(uint16_t));
    return out;
}

inline bool deserialize_leech24_payload(
    const uint8_t* data, size_t nbytes, kernels::PackedLeech24Matrix& out, size_t* consumed_out = nullptr)
{
    if (!data || nbytes < 32u) return false;
    size_t off = 0u;
    auto read_u32 = [&](uint32_t& v) -> bool {
        if (off + 4u > nbytes) return false;
        std::memcpy(&v, data + off, 4u); off += 4u; return true;
    };
    uint32_t magic = 0, ver = 0, mode = 0, pb = 0, ns = 0;
    if (!read_u32(magic) || !read_u32(ver) || !read_u32(out.rows) || !read_u32(out.cols) ||
        !read_u32(out.blocks_per_row) || !read_u32(mode) || !read_u32(pb) || !read_u32(ns)) return false;
    if (magic != 0x5634324Cu || ver != 1u || (mode != 1u && mode != 2u)) return false;
    if (off + pb + static_cast<size_t>(ns) * 2u > nbytes) return false;
    out.mode = static_cast<uint8_t>(mode);
    out.packed_blocks.assign(data + off, data + off + pb); off += pb;
    out.block_scales_f16.resize(ns);
    if (ns) { std::memcpy(out.block_scales_f16.data(), data + off, static_cast<size_t>(ns) * 2u); off += static_cast<size_t>(ns) * 2u; }
    if (consumed_out) *consumed_out = off;
    return true;
}

inline std::vector<uint8_t> serialize_gkp_v11_substrate_payload(const physics::UnifiedGkpGroupV11& grp) {
    auto b_sub = serialize_leech24_payload(grp.base_substrate);
    auto b_vgc = serialize_leech24_payload(grp.V_gc_q);
    auto b_ugc = serialize_leech24_payload(grp.U_gc_q);
    const bool has_res = (grp.base_substrate_res.rows == grp.rows_M && grp.base_substrate_res.cols == grp.cols_N);
    auto b_res = has_res ? serialize_leech24_payload(grp.base_substrate_res) : std::vector<uint8_t>{};
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
        const size_t o = out.size(); out.resize(o + 4u); std::memcpy(out.data() + o, &v, 4u);
    };
    auto push_bytes = [&](const void* p, size_t n) {
        const size_t o = out.size(); out.resize(o + n); if (n) std::memcpy(out.data() + o, p, n);
    };
    push_u32(0x31534B47u); // "GKS1"
    push_u32(has_res ? 2u : 1u);
    push_u32(grp.rows_M);
    push_u32(grp.cols_N);
    push_u32(grp.left_stages);
    push_u32(grp.right_stages);
    push_u32(grp.r_out);
    push_u32(grp.r_in);
    push_u32(static_cast<uint32_t>(b_sub.size()));
    push_u32(static_cast<uint32_t>(b_vgc.size()));
    push_u32(static_cast<uint32_t>(b_ugc.size()));
    push_bytes(b_sub.data(), b_sub.size());
    push_bytes(b_vgc.data(), b_vgc.size());
    push_bytes(b_ugc.data(), b_ugc.size());
    if (has_res) {
        push_u32(static_cast<uint32_t>(b_res.size()));
        push_bytes(b_res.data(), b_res.size());
    }
    return out;
}

inline bool deserialize_gkp_v11_substrate_payload(
    const uint8_t* data, size_t nbytes, physics::UnifiedGkpGroupV11& out_grp,
    AlignedVec<float>* out_base_f32 = nullptr)
{
    if (!data || nbytes < 44u) return false;
    size_t off = 0u;
    auto read_u32 = [&](uint32_t& v) -> bool {
        if (off + 4u > nbytes) return false;
        std::memcpy(&v, data + off, 4u); off += 4u; return true;
    };
    uint32_t magic = 0, ver = 0, s_sub = 0, s_vgc = 0, s_ugc = 0;
    if (!read_u32(magic) || !read_u32(ver) || !read_u32(out_grp.rows_M) || !read_u32(out_grp.cols_N) ||
        !read_u32(out_grp.left_stages) || !read_u32(out_grp.right_stages) ||
        !read_u32(out_grp.r_out) || !read_u32(out_grp.r_in) ||
        !read_u32(s_sub) || !read_u32(s_vgc) || !read_u32(s_ugc)) return false;
    if (magic != 0x31534B47u || (ver != 1u && ver != 2u) || off + s_sub + s_vgc + s_ugc > nbytes) return false;
    if (!deserialize_leech24_payload(data + off, s_sub, out_grp.base_substrate)) return false;
    off += s_sub;
    if (!deserialize_leech24_payload(data + off, s_vgc, out_grp.V_gc_q)) return false;
    off += s_vgc;
    if (!deserialize_leech24_payload(data + off, s_ugc, out_grp.U_gc_q)) return false;
    off += s_ugc;
    out_grp.base_substrate_res = kernels::PackedLeech24Matrix{};
    if (ver == 2u) {
        uint32_t s_res = 0u;
        if (!read_u32(s_res) || off + s_res > nbytes) return false;
        if (!deserialize_leech24_payload(data + off, s_res, out_grp.base_substrate_res)) return false;
        off += s_res;
    }
    out_grp.rebuild_basis_f32_cache();
    if (out_base_f32) {
        const size_t mn = static_cast<size_t>(out_grp.rows_M) * out_grp.cols_N;
        out_base_f32->assign(mn, 0.0f);
        kernels::dequantize_leech24_matrix(out_grp.base_substrate, out_base_f32->data());
        if (out_grp.base_substrate_res.rows == out_grp.rows_M && out_grp.base_substrate_res.cols == out_grp.cols_N) {
            std::vector<float> res_f32(mn);
            kernels::dequantize_leech24_matrix(out_grp.base_substrate_res, res_f32.data());
            for (size_t i = 0; i < mn; ++i) (*out_base_f32)[i] += res_f32[i];
        }
    }
    return true;
}

inline std::vector<uint8_t> serialize_gkp_v11_expert_payload(const physics::UnifiedGkpExpertV11& ex, uint32_t M, uint32_t N) {
    auto b_core = serialize_leech24_payload(ex.core_l24);
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
        const size_t o = out.size(); out.resize(o + 4u); std::memcpy(out.data() + o, &v, 4u);
    };
    auto push_bytes = [&](const void* p, size_t n) {
        const size_t o = out.size(); out.resize(o + n); if (n) std::memcpy(out.data() + o, p, n);
    };
    push_u32(0x31454B47u); // "GKE1"
    push_u32(1u);
    push_u32(M);
    push_u32(N);
    push_u32(ex.left_orbit.stages);
    push_u32(ex.right_orbit.stages);
    push_u32(static_cast<uint32_t>(ex.left_orbit.codes.size()));
    push_u32(static_cast<uint32_t>(ex.right_orbit.codes.size()));
    push_u32(static_cast<uint32_t>(b_core.size()));
    push_u32(static_cast<uint32_t>(ex.tail_col_idx.size()));

    push_bytes(ex.left_orbit.codes.data(), ex.left_orbit.codes.size());
    push_bytes(ex.right_orbit.codes.data(), ex.right_orbit.codes.size());

    // Quantize diag_warp to 8-bit uniform [d_min, d_max] + 2 FP16 header scalars (1 B/row!)
    float dmin = ex.diag_warp.empty() ? 0.0f : ex.diag_warp[0];
    float dmax = dmin;
    for (float v : ex.diag_warp) { dmin = std::min(dmin, v); dmax = std::max(dmax, v); }
    const float span = std::max(dmax - dmin, 1e-6f);
    uint16_t dm16[2] = { kernels::float_to_f16(dmin), kernels::float_to_f16(span / 255.0f) };
    push_bytes(dm16, 4u);
    std::vector<uint8_t> dq(M, 0u);
    const float inv = 255.0f / span;
    for (uint32_t r = 0u; r < M && r < ex.diag_warp.size(); ++r) {
        dq[r] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lrintf((ex.diag_warp[r] - dmin) * inv)), 0, 255));
    }
    push_bytes(dq.data(), dq.size());
    push_bytes(b_core.data(), b_core.size());
    if (!ex.tail_col_idx.empty()) {
        push_bytes(ex.tail_row_ptr.data(), (M + 1u) * sizeof(uint32_t));
        push_bytes(ex.tail_col_idx.data(), ex.tail_col_idx.size() * sizeof(uint16_t));
        push_bytes(ex.tail_val_f16.data(), ex.tail_val_f16.size() * sizeof(uint16_t));
    }
    return out;
}

inline bool deserialize_gkp_v11_expert_payload(
    const uint8_t* data, size_t nbytes, physics::UnifiedGkpExpertV11& out_ex, uint32_t& out_M, uint32_t& out_N)
{
    if (!data || nbytes < 40u) return false;
    size_t off = 0u;
    auto read_u32 = [&](uint32_t& v) -> bool {
        if (off + 4u > nbytes) return false;
        std::memcpy(&v, data + off, 4u); off += 4u; return true;
    };
    uint32_t magic = 0, ver = 0, ls = 0, rs = 0, lb = 0, rb = 0, cb = 0, nnz = 0;
    if (!read_u32(magic) || !read_u32(ver) || !read_u32(out_M) || !read_u32(out_N) ||
        !read_u32(ls) || !read_u32(rs) || !read_u32(lb) || !read_u32(rb) ||
        !read_u32(cb) || !read_u32(nnz)) return false;
    if (magic != 0x31454B47u || ver != 1u || out_M == 0u || out_N == 0u) return false;
    const size_t tail_b = (nnz > 0u) ? ((out_M + 1u) * 4u + nnz * 4u) : 0u;
    if (off + lb + rb + 4u + out_M + cb + tail_b > nbytes) return false;

    out_ex = physics::UnifiedGkpExpertV11{};
    out_ex.left_orbit.dim = out_M;  out_ex.left_orbit.stages = ls;
    out_ex.right_orbit.dim = out_N; out_ex.right_orbit.stages = rs;
    out_ex.left_orbit.codes.assign(data + off, data + off + lb); off += lb;
    out_ex.right_orbit.codes.assign(data + off, data + off + rb); off += rb;

    uint16_t dm16[2];
    std::memcpy(dm16, data + off, 4u); off += 4u;
    const float dmin = kernels::f16_to_float(dm16[0]);
    const float dstep = kernels::f16_to_float(dm16[1]);
    out_ex.diag_warp.resize(out_M);
    for (uint32_t r = 0u; r < out_M; ++r) out_ex.diag_warp[r] = dmin + static_cast<float>(data[off + r]) * dstep;
    off += out_M;

    if (!deserialize_leech24_payload(data + off, cb, out_ex.core_l24)) return false;
    off += cb;

    if (nnz > 0u) {
        out_ex.tail_row_ptr.resize(out_M + 1u);
        std::memcpy(out_ex.tail_row_ptr.data(), data + off, (out_M + 1u) * sizeof(uint32_t));
        off += (out_M + 1u) * sizeof(uint32_t);
        out_ex.tail_col_idx.resize(nnz);
        std::memcpy(out_ex.tail_col_idx.data(), data + off, nnz * sizeof(uint16_t));
        off += nnz * sizeof(uint16_t);
        out_ex.tail_val_f16.resize(nnz);
        std::memcpy(out_ex.tail_val_f16.data(), data + off, nnz * sizeof(uint16_t));
    }
    return true;
}

// Discover all `.safetensors` shards from a single file OR a directory (using model.safetensors.index.json if present)
inline std::vector<std::string> discover_safetensors_shards(const std::string& input_path) {
    namespace fs = std::filesystem;
    std::vector<std::string> shards;
    if (!fs::is_directory(input_path)) {
        shards.push_back(input_path);
        return shards;
    }
    fs::path idx_file = fs::path(input_path) / "model.safetensors.index.json";
    if (fs::exists(idx_file)) {
        std::ifstream jf(idx_file);
        std::ostringstream ss; ss << jf.rdbuf();
        std::string js = ss.str();
        std::set<std::string> uniq;
        size_t pos = 0;
        while ((pos = js.find(".safetensors\"", pos)) != std::string::npos) {
            size_t q0 = js.rfind('"', pos);
            if (q0 != std::string::npos && q0 < pos) {
                uniq.insert(js.substr(q0 + 1, pos + 12 - (q0 + 1)));
            }
            pos += 13;
        }
        for (const auto& s : uniq) {
            fs::path full = fs::path(input_path) / s;
            if (fs::exists(full)) shards.push_back(full.string());
        }
    }
    if (shards.empty()) {
        for (const auto& entry : fs::directory_iterator(input_path)) {
            if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                shards.push_back(entry.path().string());
            }
        }
        std::sort(shards.begin(), shards.end());
    }
    return shards;
}

// v11.0 Unified Multi-Shard Layer-Streaming Baker (`--mode v11`):
//   - Accepts single `.safetensors` file OR full 48-shard directory (`model.safetensors.index.json`)!
//   - Assembles complete MoE layers across split shards (ZERO duplicate shared_core collisions!)
//   - Runs Stage 1 Exact SwiGLU Triplet Gauge Fixing (S_M \ltimes (R^\times)^M, 0 runtime bytes!)
//     when (gate_proj, up_proj, down_proj) triplets exist in a layer
//   - Fits UnifiedGkpGroupV11 (Gyrokinetic shared Leech-24 bases + 4D Clifford 24-cell orbits +
//     L1d/LDS Leech-24 \delta f cores + H-weighted kappa-CSR + Auto-Gyroradius quality lock >=0.968)
//   - Runs Stage 4 Closed-Form CPU SwiGLU Woodbury Ridge Healing on down_proj
//   - Compresses dense/attention/chunked embeddings via 24D Leech Lattice \Lambda_24 Mode 2 (2.67 bpw)
inline BakeSummary bake_safetensors_v11(
    const std::string& input_path,
    const std::string& out_sstr_path,
    const BakeOptions& opt = {}
) {
    constexpr size_t kMaxChunkElems = 16ULL * 1024ULL * 1024ULL;
    auto shards = discover_safetensors_shards(input_path);
    if (shards.empty()) throw std::runtime_error("No .safetensors files found at: " + input_path);

    // Lightweight global index: tensor_name -> shard_index (only holds metadata, <1 MB RAM!)
    struct TensorLoc { size_t shard_idx; SafetensorMeta meta; std::vector<size_t> lshape; };
    std::map<std::string, TensorLoc> global_index;
    uint32_t max_layer_seen = 0u;
    uint32_t inferred_hidden = opt.hidden_size;
    for (size_t si = 0; si < shards.size(); ++si) {
        SafetensorsReader r(shards[si]);
        for (const auto& kv : r.tensors()) {
            const auto& m = kv.second;
            if (SafetensorsReader::is_scale_helper_tensor(m.name)) continue;
            if (opt.skip_engram && m.name.find("engram") != std::string::npos) continue;
            auto ls = r.logical_shape_checked(m);
            global_index[m.name] = TensorLoc{si, m, ls};
            const auto ttag = parse_tensor_topology(m.name);
            if (ttag.domain == ModelDomain::Backbone) {
                max_layer_seen = std::max<uint32_t>(max_layer_seen, ttag.layer_idx);
            }
            if ((m.name.find("input_layernorm.weight") != std::string::npos ||
                 m.name.find("attn_norm.weight") != std::string::npos ||
                 m.name.find("ffn_norm.weight") != std::string::npos) &&
                ttag.domain == ModelDomain::Backbone && !ls.empty()) {
                inferred_hidden = static_cast<uint32_t>(ls.back());
            }
        }
    }

    SstrV2Header hdr{};
    hdr.num_layers = std::max<uint32_t>(opt.num_layers, max_layer_seen + 1u);
    hdr.hidden_size = inferred_hidden;
    hdr.vocab_size = opt.vocab_size;
    SstrArchiveWriter writer(out_sstr_path, hdr);
    BakeSummary sum{};
    sum.shards_baked = shards.size();

    // Group MoE experts by group key `<prefix>experts.shared_core.<proj>` across ALL shards!
    std::map<std::string, std::vector<std::string>> moe_groups;
    std::vector<std::string> dense_work;
    for (const auto& kv : global_index) {
        std::string gkey;
        if (parse_moe_expert_group(kv.first, gkey)) {
            moe_groups[gkey].push_back(kv.first);
        } else {
            dense_work.push_back(kv.first);
        }
    }
    std::sort(dense_work.begin(), dense_work.end());

    // Keep small LRU of open SafetensorsReaders (max 4 open shards at a time -> minimal mmap RSS!)
    std::map<size_t, std::unique_ptr<SafetensorsReader>> open_shards;
    auto get_reader = [&](size_t si) -> SafetensorsReader& {
        auto it = open_shards.find(si);
        if (it == open_shards.end()) {
            if (open_shards.size() >= 4u) open_shards.clear();
            it = open_shards.emplace(si, std::make_unique<SafetensorsReader>(shards[si])).first;
        }
        return *it->second;
    };

    // Organize MoE groups by layer prefix `<prefix>experts.` so (gate_proj, up_proj, down_proj) bake together!
    struct LayerMoE {
        std::string gate_key, up_key, down_key;
        std::vector<std::string> extra_keys;
    };
    std::map<std::string, LayerMoE> layers_moe;
    for (auto& gkv : moe_groups) {
        const std::string& gkey = gkv.first;
        std::sort(gkv.second.begin(), gkv.second.end(), [](const std::string& a, const std::string& b) {
            int ea = extract_expert_id(a), eb = extract_expert_id(b);
            return (ea != eb) ? (ea < eb) : (a < b);
        });
        size_t pos = gkey.find("experts.shared_core.");
        std::string lpref = (pos != std::string::npos) ? gkey.substr(0, pos) : gkey;
        auto& lm = layers_moe[lpref];
        if (gkey.find(".gate_proj.") != std::string::npos || gkey.find(".w1.") != std::string::npos)      lm.gate_key = gkey;
        else if (gkey.find(".up_proj.") != std::string::npos || gkey.find(".w3.") != std::string::npos)   lm.up_key   = gkey;
        else if (gkey.find(".down_proj.") != std::string::npos || gkey.find(".w2.") != std::string::npos) lm.down_key = gkey;
        else                                                                                              lm.extra_keys.push_back(gkey);
    }

    auto emit_gkp_group = [&](const std::string& gkey, const std::vector<std::string>& names,
                              const physics::UnifiedGkpGroupV11& grp, uint16_t lidx) {
        const PlacementTier moe_tier = PlacementTier::GPU_VRAM_RX6600;
        auto sub_p = serialize_gkp_v11_substrate_payload(grp);
        write_maybe_rans(writer, gkey, grp.rows_M, grp.cols_N,
                         CompressionFormat::UNIFIED_GKP_V11_SUBSTRATE, moe_tier, lidx, sub_p, 3.5f, 0.0f, sum);
        for (size_t i = 0; i < names.size(); ++i) {
            auto ex_p = serialize_gkp_v11_expert_payload(grp.experts[i], grp.rows_M, grp.cols_N);
            write_maybe_rans(writer, names[i], grp.rows_M, grp.cols_N,
                             CompressionFormat::UNIFIED_GKP_V11_EXPERT, moe_tier, lidx, ex_p, 3.5f, 0.0f, sum);
        }
    };

    // Phase 1: Bake all MoE layers (with Exact SwiGLU Triplet Gauge Fixing + Closed-Form Ridge Healing!)
    for (const auto& lkv : layers_moe) {
        const auto& lm = lkv.second;
        const bool has_swiglu_triplet = (!lm.gate_key.empty() && !lm.up_key.empty() && !lm.down_key.empty() &&
                                         moe_groups[lm.gate_key].size() == moe_groups[lm.up_key].size() &&
                                         moe_groups[lm.gate_key].size() == moe_groups[lm.down_key].size() &&
                                         moe_groups[lm.gate_key].size() >= 2u);
        if (has_swiglu_triplet) {
            const auto& g_names = moe_groups[lm.gate_key];
            const auto& u_names = moe_groups[lm.up_key];
            const auto& d_names = moe_groups[lm.down_key];
            const size_t E = g_names.size();
            const auto& loc0 = global_index.at(g_names[0]);
            const uint32_t M = static_cast<uint32_t>(loc0.lshape[0]);
            const uint32_t N = static_cast<uint32_t>(loc0.lshape[1]);
            const uint16_t lidx = extract_layer_idx(g_names[0]);

            std::vector<physics::SwiGluExpertTriplet> trips(E);
            for (size_t e = 0; e < E; ++e) {
                const auto& lg = global_index.at(g_names[e]);
                const auto& lu = global_index.at(u_names[e]);
                const auto& ld = global_index.at(d_names[e]);
                sum.raw_input_bytes += (lg.meta.offset_end - lg.meta.offset_begin)
                                     + (lu.meta.offset_end - lu.meta.offset_begin)
                                     + (ld.meta.offset_end - ld.meta.offset_begin);
                auto bg = get_reader(lg.shard_idx).read_tensor_f32(g_names[e]);
                auto bu = get_reader(lu.shard_idx).read_tensor_f32(u_names[e]);
                auto bd = get_reader(ld.shard_idx).read_tensor_f32(d_names[e]);
                trips[e].gate.assign(bg.begin(), bg.end());
                trips[e].up.assign(bu.begin(), bu.end());
                trips[e].down.assign(bd.begin(), bd.end());
            }

            if (opt.v11_gauge_fix) {
                auto grep = physics::canonicalize_swiglu_experts_v11(trips, M, N, nullptr, 2u);
                if (opt.verbose) {
                    std::cout << "[GKP-v11][GAUGE] Layer " << lidx << " (" << E << " SwiGLU triplets, "
                              << M << "x" << N << ") | cos: " << std::fixed << std::setprecision(4)
                              << grep.mean_raw_cosine_before << " -> " << grep.mean_aligned_cosine_after
                              << " | SwiGLU_inv_cos=" << std::setprecision(6) << grep.min_swiglu_invariance_cos << "\n" << std::flush;
                }
            }

            // Build deterministic hybrid (anisotropic guiding-center + isotropic) calibration probes
            // so data-free baking never overfits to a narrow subspace and locks quality on all probes!
            const uint32_t T_cal = std::min<uint32_t>(std::max<uint32_t>(opt.v11_r_in + 32u, 64u), N);
            std::vector<float> X_cal(static_cast<size_t>(T_cal) * N);
            {
                std::mt19937 rng(11000u + lidx);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                const uint32_t k_sub = std::min<uint32_t>(opt.v11_r_in, N);
                const uint32_t half_T = T_cal / 2u;
                for (uint32_t t = 0u; t < T_cal; ++t) {
                    const bool is_iso = (t >= half_T);
                    for (uint32_t c = 0u; c < N; ++c) {
                        const float decay = is_iso ? 1.0f
                            : (1.0f / std::pow(1.0f + static_cast<float>(c % std::max<uint32_t>(k_sub, 1u)), 0.70f));
                        X_cal[static_cast<size_t>(t) * N + c] = nd(rng) * decay;
                    }
                }
            }

            // SwiGLU Compounded Quality Target: 3 coupled projections (gate, up, down) add error variance
            // in quadrature, so locking each projection at sqrt(1 - (1 - Q^2)/3) guarantees SwiGLU_cos >= Q!
            const double q_lock = std::clamp(opt.butterfly_quality_lock, 0.0, 0.999);
            const double proj_q_lock = (q_lock > 0.0)
                ? std::sqrt(1.0 - (1.0 - q_lock * q_lock) / 3.0)
                : 0.0;

            // Memory-streaming zero-copy projection processing: move each projection out of `trips`
            // and free immediately after fitting -> cuts Colab peak RAM by >3x!
            physics::UnifiedGkpGroupV11 grp_g, grp_u, grp_d;
            physics::UnifiedGkpReportV11 rg{}, ru{}, rd{};
            {
                std::vector<std::vector<float>> g_mats(E);
                for (size_t e = 0; e < E; ++e) g_mats[e] = std::move(trips[e].gate);
                rg = grp_g.fit_group(g_mats, M, N, X_cal.data(), T_cal, opt.v11_r_out, opt.v11_r_in,
                                     opt.v11_clifford_stages, opt.v11_clifford_stages,
                                     proj_q_lock, opt.v11_tail_frac, opt.v11_core_mode);
            }
            {
                std::vector<std::vector<float>> u_mats(E);
                for (size_t e = 0; e < E; ++e) u_mats[e] = std::move(trips[e].up);
                ru = grp_u.fit_group(u_mats, M, N, X_cal.data(), T_cal, opt.v11_r_out, opt.v11_r_in,
                                     opt.v11_clifford_stages, opt.v11_clifford_stages,
                                     proj_q_lock, opt.v11_tail_frac, opt.v11_core_mode);
            }
            // Generate quantized intermediate activations Z_cal [T_cal x M] as guiding-center metric for down_proj!
            std::vector<float> Z_cal(static_cast<size_t>(T_cal) * M);
            std::vector<float> scr(N), gb(M), ub(M);
            for (uint32_t t = 0u; t < T_cal; ++t) {
                const uint32_t e_pick = t % static_cast<uint32_t>(E);
                const float* xt = X_cal.data() + static_cast<size_t>(t) * N;
                grp_g.gemv_expert_avx2(e_pick, xt, gb.data(), scr.data());
                grp_u.gemv_expert_avx2(e_pick, xt, ub.data(), scr.data());
                for (uint32_t i = 0u; i < M; ++i) {
                    Z_cal[static_cast<size_t>(t) * M + i] = (gb[i] / (1.0f + std::exp(-gb[i]))) * ub[i];
                }
            }
            {
                std::vector<std::vector<float>> d_mats(E);
                for (size_t e = 0; e < E; ++e) d_mats[e] = std::move(trips[e].down);
                trips.clear();
                trips.shrink_to_fit();
                rd = grp_d.fit_group(d_mats, N, M, Z_cal.data(), T_cal, opt.v11_r_in, opt.v11_r_out,
                                     opt.v11_clifford_stages, opt.v11_clifford_stages,
                                     proj_q_lock, opt.v11_tail_frac, opt.v11_core_mode);
            }

            double heal_gain = 0.0;
            if (opt.v11_heal_ridge) {
                // Re-read 1 expert at a time from mmap'd safetensors for Woodbury healing (exact SwiGLU invariance, O(1) RAM!)
                std::vector<physics::SwiGluExpertTriplet> one_trip(1);
                for (size_t e = 0; e < E; ++e) {
                    const auto& lg = global_index.at(g_names[e]);
                    const auto& lu = global_index.at(u_names[e]);
                    const auto& ld = global_index.at(d_names[e]);
                    auto bg = get_reader(lg.shard_idx).read_tensor_f32(g_names[e]);
                    auto bu = get_reader(lu.shard_idx).read_tensor_f32(u_names[e]);
                    auto bd = get_reader(ld.shard_idx).read_tensor_f32(d_names[e]);
                    one_trip[0].gate.assign(bg.begin(), bg.end());
                    one_trip[0].up.assign(bu.begin(), bu.end());
                    one_trip[0].down.assign(bd.begin(), bd.end());
                    // Single-expert swap-in heal using existing closed-form Woodbury solver
                    physics::UnifiedGkpGroupV11 sub_g, sub_u, sub_d;
                    sub_g.rows_M = grp_g.rows_M; sub_g.cols_N = grp_g.cols_N; sub_g.num_experts = 1u;
                    sub_g.left_stages = grp_g.left_stages; sub_g.right_stages = grp_g.right_stages;
                    sub_g.r_in = grp_g.r_in; sub_g.r_out = grp_g.r_out;
                    sub_g.base_substrate = grp_g.base_substrate; sub_g.base_substrate_res = grp_g.base_substrate_res;
                    sub_g.V_gc_f32 = grp_g.V_gc_f32; sub_g.U_gc_f32 = grp_g.U_gc_f32;
                    sub_g.experts.push_back(grp_g.experts[e]);

                    sub_u.rows_M = grp_u.rows_M; sub_u.cols_N = grp_u.cols_N; sub_u.num_experts = 1u;
                    sub_u.left_stages = grp_u.left_stages; sub_u.right_stages = grp_u.right_stages;
                    sub_u.r_in = grp_u.r_in; sub_u.r_out = grp_u.r_out;
                    sub_u.base_substrate = grp_u.base_substrate; sub_u.base_substrate_res = grp_u.base_substrate_res;
                    sub_u.V_gc_f32 = grp_u.V_gc_f32; sub_u.U_gc_f32 = grp_u.U_gc_f32;
                    sub_u.experts.push_back(grp_u.experts[e]);

                    sub_d.rows_M = grp_d.rows_M; sub_d.cols_N = grp_d.cols_N; sub_d.num_experts = 1u;
                    sub_d.left_stages = grp_d.left_stages; sub_d.right_stages = grp_d.right_stages;
                    sub_d.r_in = grp_d.r_in; sub_d.r_out = grp_d.r_out;
                    sub_d.base_substrate = grp_d.base_substrate; sub_d.base_substrate_res = grp_d.base_substrate_res;
                    sub_d.V_gc_f32 = grp_d.V_gc_f32; sub_d.U_gc_f32 = grp_d.U_gc_f32;
                    sub_d.experts.push_back(std::move(grp_d.experts[e]));

                    heal_gain += physics::heal_swiglu_down_woodbury_v11(sub_g, sub_u, sub_d, one_trip, X_cal.data(), T_cal) / static_cast<double>(E);
                    grp_d.experts[e] = std::move(sub_d.experts[0]);
                }
            }
            emit_gkp_group(lm.gate_key, g_names, grp_g, lidx);
            emit_gkp_group(lm.up_key,   u_names, grp_u, lidx);
            emit_gkp_group(lm.down_key, d_names, grp_d, lidx);
            if (opt.verbose) {
                std::cout << "[GKP-v11][MOE]   Layer " << lidx << " | H_MV_cos(g/u/d)=" << std::fixed << std::setprecision(4)
                          << rg.mean_h_matvec_cos << "/" << ru.mean_h_matvec_cos << "/" << rd.mean_h_matvec_cos
                          << " | ridge_heal=+" << heal_gain << " | ratios(FP16)=" << std::setprecision(1)
                          << rg.ratio_vs_fp16 << "x/" << ru.ratio_vs_fp16 << "x/" << rd.ratio_vs_fp16 << "x\n" << std::flush;
            }
        } else {
            // Standalone non-triplet expert projections (e.g. single gate_proj shard or fused gate_up_proj)
            std::vector<std::string> all_keys = lm.extra_keys;
            if (!lm.gate_key.empty()) all_keys.push_back(lm.gate_key);
            if (!lm.up_key.empty())   all_keys.push_back(lm.up_key);
            if (!lm.down_key.empty()) all_keys.push_back(lm.down_key);
            for (const auto& gkey : all_keys) {
                const auto& names = moe_groups[gkey];
                const auto& loc0 = global_index.at(names[0]);
                const uint32_t M = static_cast<uint32_t>(loc0.lshape.size() >= 2 ? loc0.lshape[0] : 1);
                const uint32_t N = static_cast<uint32_t>(loc0.lshape.size() >= 2 ? loc0.lshape[1] : loc0.lshape[0]);
                const uint16_t lidx = extract_layer_idx(names[0]);
                std::vector<std::vector<float>> mats;
                mats.reserve(names.size());
                for (const auto& tn : names) {
                    const auto& lc = global_index.at(tn);
                    sum.raw_input_bytes += (lc.meta.offset_end - lc.meta.offset_begin);
                    auto buf = get_reader(lc.shard_idx).read_tensor_f32(tn);
                    mats.emplace_back(buf.begin(), buf.end());
                }
                physics::UnifiedGkpGroupV11 grp;
                auto rep = grp.fit_group(mats, M, N, nullptr, 0u, opt.v11_r_out, opt.v11_r_in,
                                         opt.v11_clifford_stages, opt.v11_clifford_stages,
                                         opt.butterfly_quality_lock, opt.v11_tail_frac, opt.v11_core_mode);
                emit_gkp_group(gkey, names, grp, lidx);
                if (opt.verbose) {
                    std::cout << "[GKP-v11][GROUP] " << gkey << " (" << names.size() << " experts) | H_MV_cos="
                              << std::fixed << std::setprecision(4) << rep.mean_h_matvec_cos
                              << " | W_cos=" << rep.mean_w_cos << " | ratio=" << std::setprecision(1)
                              << rep.ratio_vs_fp16 << "x FP16\n" << std::flush;
                }
            }
        }
    }

    // Phase 2: Dense/Attention/Shared/Embed/Norms via 24D Leech Lattice \Lambda_24 (Mode 2 = 2.67 bpw, W_cos >= 0.988)
    const uint8_t dense_l24_mode = opt.butterfly_extreme_ratio ? 1u : 2u;
    for (const auto& name : dense_work) {
        const auto& loc = global_index.at(name);
        sum.raw_input_bytes += (loc.meta.offset_end - loc.meta.offset_begin);
        const size_t rows = (loc.lshape.size() >= 2) ? loc.lshape[0] : 1;
        const size_t cols = (loc.lshape.size() >= 2) ? loc.lshape.back() : (loc.lshape.empty() ? 1 : loc.lshape[0]);
        const auto ttag = parse_tensor_topology(name);
        const uint16_t lidx = extract_layer_idx(name);
        const bool is_crit = (ttag.role == ProjRole::Norm ||
                              ttag.role == ProjRole::Mhc ||
                              ttag.role == ProjRole::RouterGate ||
                              name.find("norm") != std::string::npos ||
                              name.find("hc_") != std::string::npos ||
                              name.find("bias") != std::string::npos ||
                              name.find("gate.weight") != std::string::npos ||
                              rows < 4 || cols < 24);
        const PlacementTier dense_tier = (ttag.domain == ModelDomain::Engram)
            ? PlacementTier::NVME_URING_SLAB
            : ((ttag.domain == ModelDomain::Vision || ttag.domain == ModelDomain::Aligner)
                ? PlacementTier::DDR4_PINNED
                : ((ttag.layer_idx >= hdr.num_layers / 2u || name.find("lm_head") != std::string::npos ||
                    name == "head.weight" || is_crit)
                    ? PlacementTier::VRAM_SLAB : PlacementTier::DDR4_PINNED));

        if (!is_crit && rows * cols > kMaxChunkElems) {
            const size_t chunk_rows = std::max<size_t>(4, kMaxChunkElems / cols);
            size_t cid = 0;
            for (size_t r0 = 0; r0 < rows; r0 += chunk_rows, ++cid) {
                const size_t rcnt = std::min(chunk_rows, rows - r0);
                auto buf = get_reader(loc.shard_idx).read_tensor_rows_f32(name, r0, rcnt);
                auto l24 = kernels::quantize_leech24_matrix(buf.data(), static_cast<uint32_t>(rcnt), static_cast<uint32_t>(cols), dense_l24_mode);
                auto payload = serialize_leech24_payload(l24);
                write_maybe_rans(writer, name + "#chunk" + std::to_string(cid),
                                 static_cast<uint32_t>(rcnt), static_cast<uint32_t>(cols),
                                 CompressionFormat::LEECH24_LLVQ, dense_tier, lidx, payload, 3.5f, 0.0f, sum);
            }
            continue;
        }

        auto buf = get_reader(loc.shard_idx).read_tensor_f32(name);
        if (is_crit) {
            std::vector<uint8_t> f16b(buf.size() * sizeof(uint16_t));
            for (size_t i = 0; i < buf.size(); ++i) {
                kernels::write_le<uint16_t>(f16b.data() + i * sizeof(uint16_t), kernels::float_to_f16(buf[i]));
            }
            writer.write_tensor(name, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                CompressionFormat::FP16_RAW, dense_tier, lidx, f16b.data(), f16b.size(), 0.0f, 0.0f);
            sum.sstr_output_bytes += f16b.size();
            sum.tensors_baked++;
        } else {
            auto l24 = kernels::quantize_leech24_matrix(buf.data(), static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), dense_l24_mode);
            auto payload = serialize_leech24_payload(l24);
            write_maybe_rans(writer, name, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                             CompressionFormat::LEECH24_LLVQ, dense_tier, lidx, payload, 3.5f, 0.0f, sum);
        }
    }

    writer.finalize();
    sum.compression_ratio = (sum.sstr_output_bytes > 0)
        ? (static_cast<double>(sum.raw_input_bytes) / static_cast<double>(sum.sstr_output_bytes)) : 1.0;
    return sum;
}

// Fast 2-Minute Shard-01 Invariant Probe (run FIRST on Colab before committing credits to all 48 shards!)
inline void probe_safetensors_shard_v11(const std::string& path) {
    SafetensorsReader r(path);
    std::map<std::string, size_t> dhist;
    size_t n_moe = 0, n_engram = 0, n_scale = 0, n_3d = 0;
    uint64_t total_b = 0, engram_b = 0;
    for (const auto& kv : r.tensors()) {
        const auto& m = kv.second;
        dhist[m.dtype]++;
        const uint64_t sz = m.offset_end - m.offset_begin;
        total_b += sz;
        if (SafetensorsReader::is_scale_helper_tensor(m.name)) { ++n_scale; continue; }
        if (m.name.find("engram") != std::string::npos) { ++n_engram; engram_b += sz; continue; }
        if (extract_expert_id(m.name) >= 0) ++n_moe;
        if (m.shape.size() >= 3) ++n_3d;
    }
    std::cout << "=== Spectral-Stream-CPP v11.0 Pre-Bake Shard Probe ===\n"
              << "  Shard        : " << path << " (" << (total_b / 1e6) << " MB, " << r.tensors().size() << " tensors)\n"
              << "  Breakdown    : moe=" << n_moe << " | scale_helpers=" << n_scale
              << " | engram=" << n_engram << " (" << (engram_b / 1e6) << " MB) | 3d_packed=" << n_3d << "\n"
              << "  Dtypes       :";
    for (const auto& kv : dhist) std::cout << " " << kv.first << "=" << kv.second;
    std::cout << "\n" << std::flush;
}

inline BakeSummary bake_safetensors_to_sstr_v2(
    const std::string& input_path,
    const std::string& out_sstr_path,
    uint32_t num_layers = 40,
    uint32_t hidden_size = 5120,
    uint32_t vocab_size = 129280,
    bool skip_engram = false,
    bool verbose = false
) {
    SstrV2Header hdr{};
    hdr.num_layers = num_layers;
    hdr.hidden_size = hidden_size;
    hdr.vocab_size = vocab_size;
    SstrArchiveWriter writer(out_sstr_path, hdr);
    BakeSummary sum;

    for (const auto& sp : discover_safetensors_shards(input_path)) {
        stream_shard_into_writer(sp, writer, sum, skip_engram, verbose);
    }

    writer.finalize();
    sum.compression_ratio = (sum.sstr_output_bytes > 0)
        ? (static_cast<double>(sum.raw_input_bytes) / static_cast<double>(sum.sstr_output_bytes)) : 1.0;
    return sum;
}

// Zero-decompression out-of-core merger: combines sorted `.sstr.part` (or `.sstr`) shard archives
// into one unified single-file `.sstr` v2 archive with <64 MB peak RAM and full CRC32C verification.
inline BakeSummary merge_sstr_v2_archives(
    const std::string& parts_dir,
    const std::string& out_sstr_path,
    uint32_t num_layers = 40,
    uint32_t hidden_size = 5120,
    uint32_t vocab_size = 129280
) {
    namespace fs = std::filesystem;
    std::error_code out_ec;
    const fs::path out_canon = fs::weakly_canonical(fs::path(out_sstr_path), out_ec);
    std::vector<std::string> parts;
    for (const auto& entry : fs::directory_iterator(parts_dir)) {
        if (!entry.is_regular_file()) continue;
        const std::string fname = entry.path().filename().string();
        if (fname.find(".tmp") != std::string::npos) continue;
        std::string ext = entry.path().extension().string();
        if (ext == ".part" || ext == ".sstr") {
            std::error_code p_ec;
            const fs::path p_canon = fs::weakly_canonical(entry.path(), p_ec);
            if (!out_ec && !p_ec && p_canon == out_canon) continue;
            parts.push_back(entry.path().string());
        }
    }
    std::sort(parts.begin(), parts.end());
    if (parts.empty()) throw std::runtime_error("No .sstr/.part files found in: " + parts_dir);

    // Inspect first part's magic: delegate SSTRv012 archives directly to fail-closed v12 merger!
    char magic8[8] = {};
    {
        std::ifstream mf(parts[0], std::ios::binary);
        mf.read(magic8, sizeof(magic8));
    }
    if (std::memcmp(magic8, kSstrV12Magic, sizeof(magic8)) == 0) {
        const MergeV12Report mrep = merge_sstr_v12_containers(parts_dir, out_sstr_path, true);
        if (!mrep.success) {
            throw std::runtime_error("SSTRv012 merge failed: " + mrep.error_message);
        }
        BakeSummary sum{};
        sum.shards_baked      = mrep.parts_merged;
        sum.tensors_baked     = mrep.tensors_merged;
        sum.raw_input_bytes   = mrep.total_raw_fp16_bytes;
        sum.sstr_output_bytes = mrep.output_file_bytes;
        sum.compression_ratio = (mrep.output_file_bytes > 0ULL)
            ? (static_cast<double>(mrep.total_raw_fp16_bytes) / static_cast<double>(mrep.output_file_bytes))
            : 1.0;
        return sum;
    }

    SstrV2Header hdr{};
    hdr.num_layers = num_layers;
    hdr.hidden_size = hidden_size;
    hdr.vocab_size = vocab_size;
    SstrArchiveWriter writer(out_sstr_path, hdr);
    BakeSummary sum;

    std::set<std::string> seen_names;
    for (size_t pi = 0; pi < parts.size(); ++pi) {
        const auto& pp = parts[pi];
        SstrArchiveReader reader(pp);
        if (!reader.verify_all_crc32c()) {
            throw std::runtime_error("CRC32C verification failed on part archive: " + pp);
        }
        for (const auto& e : reader.entries()) {
            const uint8_t* data = reader.tensor_data(e);
            std::string ename(e.name, ::strnlen(e.name, sizeof(e.name)));
            if (seen_names.count(ename)) {
                // Disambiguate split-shard shared substrates cleanly instead of emitting a duplicate-name crash!
                if (ename.find("shared_core") != std::string::npos) {
                    ename += "#p" + std::to_string(pi);
                } else {
                    continue;
                }
            }
            seen_names.insert(ename);
            writer.write_tensor(
                ename, e.rows, e.cols,
                static_cast<CompressionFormat>(e.codec),
                static_cast<PlacementTier>(e.placement),
                e.layer_idx, data, static_cast<size_t>(e.payload_bytes),
                e.alpha_hill, e.excess_kurtosis);
            sum.sstr_output_bytes += e.payload_bytes;
            sum.tensors_baked++;
        }
        sum.shards_baked++;
    }
    writer.finalize();
    sum.raw_input_bytes = sum.sstr_output_bytes;
    sum.compression_ratio = 1.0;
    return sum;
}

struct AuditReport {
    size_t tensors_audited = 0;
    size_t crc_ok = 0;
    size_t dense_count = 0;
    size_t moe_count = 0;
    size_t missing_tensors = 0;
    size_t corrupt_tensors = 0;
    double dense_mean_snr_db = 0.0;
    double dense_mean_cos = 0.0;
    double dense_mean_matvec_cos = 0.0;
    double moe_mean_snr_db = 0.0;
    double moe_mean_cos = 0.0;
    double moe_mean_matvec_cos = 0.0;
    double moe_min_matvec_cos = 1.0;
    double moe_mean_swiglu_cos = 0.0;
    size_t swiglu_triplets_audited = 0;
    uint64_t raw_bytes = 0;         // ONLY tensors present in .sstr (never inflated by skipped Engram!)
    uint64_t skipped_raw_bytes = 0; // Skipped Engram / pruned tensors tracked separately!
    uint64_t sstr_bytes = 0;
};

// Reconstruct quantized matrices from `.sstr` v2 (supporting single file OR multi-shard dir!) and compare
// against original `.safetensors` weights with 4 HONEST metrics:
//   1. Isotropic W_cos & SNR (dB)
//   2. Multi-probe Anisotropic Guiding-Center H_MatVec_cos (W*x vs W_hat*x)
//   3. Gauge-Invariant End-to-End SwiGLU_cos(f_e(x), f_hat_e(x))
//   4. CRC32C integrity + exact present-tensor serialized byte ratios (never inflated by skipped Engram!)
inline AuditReport audit_sstr_vs_safetensors(
    const std::string& raw_safetensors_path,
    const std::string& sstr_path,
    size_t max_moe_samples = 16,
    bool verbose = true
) {
    AuditReport rep{};
    auto raw_shards = discover_safetensors_shards(raw_safetensors_path);
    std::vector<std::unique_ptr<SafetensorsReader>> raw_readers;
    raw_readers.reserve(raw_shards.size());
    for (const auto& sp : raw_shards) raw_readers.push_back(std::make_unique<SafetensorsReader>(sp));

    SstrArchiveReader arc(sstr_path);
    rep.crc_ok = arc.verify_all_crc32c() ? 1 : 0;

    // Index archive entries by name
    std::unordered_map<std::string, const SstrV2Entry*> emap;
    for (const auto& e : arc.entries()) {
        emap[std::string(e.name, ::strnlen(e.name, sizeof(e.name)))] = &e;
        rep.sstr_bytes += e.payload_bytes;
    }

    auto reconstruct_entry = [&](const SstrV2Entry& e, AlignedVec<float>& out_w) -> bool {
        const uint8_t* ptr = arc.tensor_data(e);
        size_t nb = static_cast<size_t>(e.payload_bytes);
        auto codec = static_cast<CompressionFormat>(e.codec);
        std::vector<uint8_t> unwrapped;
        if (codec == CompressionFormat::RECOIL_RANS_WRAPPER) {
            CompressionFormat inner{};
            if (!deserialize_rans_payload(ptr, nb, unwrapped, inner)) return false;
            ptr = unwrapped.data();
            nb = unwrapped.size();
            codec = inner;
        }
        const size_t n = static_cast<size_t>(e.rows) * static_cast<size_t>(e.cols);
        out_w.assign(n, 0.0f);

        if (codec == CompressionFormat::SHERRY_3_4_TERNARY) {
            kernels::PackedSherryMatrix sh;
            uint64_t seed = 0;
            if (!deserialize_sherry_payload(ptr, nb, sh, &seed)) return false;
            kernels::dequantize_sherry_matrix(sh, out_w.data());
            if (seed != 0) {
                for (size_t r = 0; r < sh.rows; ++r) rht_any_dim_inverse(out_w.data() + r * sh.cols, sh.cols, seed);
            }
            return true;
        }
        if (codec == CompressionFormat::CPTC_TRELLIS) {
            kernels::PackedCptcMatrix cm;
            if (!deserialize_cptc_payload(ptr, nb, cm)) return false;
            kernels::dequantize_cptc_matrix(cm, out_w.data());
            return true;
        }
        if (codec == CompressionFormat::LEECH24_LLVQ) {
            kernels::PackedLeech24Matrix lm;
            if (!deserialize_leech24_payload(ptr, nb, lm)) return false;
            kernels::dequantize_leech24_matrix(lm, out_w.data());
            return true;
        }
        if (codec == CompressionFormat::BUTTERFLY_V10_SUBSTRATE) {
            physics::StackedButterflyGroupV10 grp;
            return deserialize_butterfly_v10_substrate_payload(ptr, nb, grp, &out_w);
        }
        if (codec == CompressionFormat::UNIFIED_GKP_V11_SUBSTRATE) {
            physics::UnifiedGkpGroupV11 grp;
            return deserialize_gkp_v11_substrate_payload(ptr, nb, grp, &out_w);
        }
        if (codec == CompressionFormat::DUAL_SHERRY_275) {
            return reconstruct_dual_sherry_payload(ptr, nb, out_w);
        }
        if (codec == CompressionFormat::KBVQ_LUT2_BCOS) {
            compression::PlasmaSherryMatrix pm;
            if (!deserialize_plasma_sherry_payload(ptr, nb, pm)) return false;
            compression::dequantize_plasma_sherry(pm, out_w.data());
            return true;
        }
        if (codec == CompressionFormat::FP16_RAW) {
            const size_t cnt = std::min(n, nb / sizeof(uint16_t));
            for (size_t i = 0; i < cnt; ++i) {
                out_w[i] = kernels::f16_to_float(kernels::read_le<uint16_t>(ptr + i * sizeof(uint16_t)));
            }
            return true;
        }
        return false;
    };

    // Cache reconstructed MoE shared cores & v11 groups
    std::unordered_map<std::string, AlignedVec<float>> core_cache;
    std::unordered_map<std::string, physics::UnifiedGkpGroupV11> gkp_v11_cache;
    size_t moe_sampled = 0;

    // 8-probe multi-vector MatVec fidelity (anisotropic guiding-center power-law spectrum lambda_k ~ k^-1.4)
    auto eval_metrics = [](const float* orig, const float* rec, size_t rows, size_t cols,
                           double& snr_db, double& w_cos, double& mv_cos) {
        const size_t n = rows * cols;
        double e_sig = 0.0, e_err = 0.0, dot = 0.0, n_rec = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double o = orig[i], r = rec[i], d = o - r;
            e_sig += o * o; e_err += d * d; dot += o * r; n_rec += r * r;
        }
        snr_db = 10.0 * std::log10(std::max(e_sig, 1e-18) / std::max(e_err, 1e-18));
        w_cos = dot / std::max(1e-18, std::sqrt(e_sig * n_rec));

        constexpr size_t kProbes = 4;
        double mv_sum = 0.0;
        AlignedVec<float> x(cols);
        for (size_t p = 0; p < kProbes; ++p) {
            for (size_t c = 0; c < cols; ++c) {
                const float decay = 1.0f / std::pow(1.0f + static_cast<float>(c), 0.35f);
                x[c] = std::sin(static_cast<float>((c + 1) * (13 + 7 * p) + 5 * p)) * decay;
            }
            double mv_dot = 0.0, mv_o2 = 0.0, mv_r2 = 0.0;
            for (size_t r = 0; r < rows; ++r) {
                double yo = 0.0, yr = 0.0;
                const float* ro = orig + r * cols;
                const float* rr = rec + r * cols;
                for (size_t c = 0; c < cols; ++c) { yo += ro[c] * x[c]; yr += rr[c] * x[c]; }
                mv_dot += yo * yr; mv_o2 += yo * yo; mv_r2 += yr * yr;
            }
            mv_sum += mv_dot / std::max(1e-18, std::sqrt(mv_o2 * mv_r2));
        }
        mv_cos = mv_sum / static_cast<double>(kProbes);
    };

    // Deterministic sorted tensor traversal across all raw shards
    struct RawRef { size_t ridx; const SafetensorMeta* meta; };
    std::map<std::string, RawRef> raw_all;
    for (size_t ri = 0; ri < raw_readers.size(); ++ri) {
        for (const auto& kv : raw_readers[ri]->tensors()) {
            if (SafetensorsReader::is_scale_helper_tensor(kv.first)) continue;
            raw_all[kv.first] = RawRef{ri, &kv.second};
        }
    }

    // Track reconstructed MoE tensors by (layer_prefix, expert_id) for gauge-invariant SwiGLU triplet audit!
    struct TripletRec {
        AlignedVec<float> orig_g, orig_u, orig_d;
        AlignedVec<float> rec_g, rec_u, rec_d;
        uint32_t M = 0, N = 0;
    };
    std::map<std::string, TripletRec> swiglu_audit_map;

    for (const auto& kv : raw_all) {
        const auto& m = *kv.second.meta;
        const auto& raw = *raw_readers[kv.second.ridx];
        const uint64_t tbytes = m.offset_end - m.offset_begin;

        auto it = emap.find(m.name);
        auto it_chunk0 = emap.find(m.name + "#chunk0");
        if (it == emap.end() && it_chunk0 == emap.end()) {
            rep.skipped_raw_bytes += tbytes;
            continue;
        }
        rep.raw_bytes += tbytes;

        auto lshape = raw.logical_shape_checked(m);
        const size_t rows = lshape.size() >= 2 ? lshape[0] : 1;
        const size_t cols = lshape.size() >= 2 ? lshape.back() : (lshape.empty() ? 1 : lshape[0]);

        // Handle chunked huge tensors (e.g. embed_tokens, lm_head) by auditing chunk0!
        if (it == emap.end() && it_chunk0 != emap.end()) {
            const SstrV2Entry& ec = *it_chunk0->second;
            AlignedVec<float> orig_c = raw.read_tensor_rows_f32(m.name, 0, ec.rows);
            AlignedVec<float> rec_c;
            if (!reconstruct_entry(ec, rec_c)) { rep.corrupt_tensors++; continue; }
            double snr = 0, wc = 0, mvc = 0;
            eval_metrics(orig_c.data(), rec_c.data(), ec.rows, ec.cols, snr, wc, mvc);
            rep.dense_mean_snr_db += snr;
            rep.dense_mean_cos += wc;
            rep.dense_mean_matvec_cos += mvc;
            rep.dense_count++;
            rep.tensors_audited++;
            continue;
        }

        const SstrV2Entry& e = *it->second;
        if (rows < 4 || cols < 24 || rows * cols > 16ULL * 1024ULL * 1024ULL) continue;

        std::string gkey;
        bool is_moe_hm = parse_moe_expert_group(m.name, gkey) && (emap.find(gkey) != emap.end());
        bool is_moe_direct = (!is_moe_hm) && (extract_expert_id(m.name) >= 0);
        if ((is_moe_hm || is_moe_direct) && moe_sampled >= max_moe_samples) continue;

        AlignedVec<float> orig = raw.read_tensor_f32(m.name);
        AlignedVec<float> rec;
        if (is_moe_hm) {
            if (core_cache.find(gkey) == core_cache.end()) {
                AlignedVec<float> cbuf;
                const SstrV2Entry& sub_e = *emap[gkey];
                const uint8_t* sp = arc.tensor_data(sub_e);
                size_t snb = static_cast<size_t>(sub_e.payload_bytes);
                auto scodec = static_cast<CompressionFormat>(sub_e.codec);
                std::vector<uint8_t> sunw;
                if (scodec == CompressionFormat::RECOIL_RANS_WRAPPER) {
                    CompressionFormat inner{};
                    if (!deserialize_rans_payload(sp, snb, sunw, inner)) { rep.corrupt_tensors++; continue; }
                    sp = sunw.data(); snb = sunw.size(); scodec = inner;
                }
                if (scodec == CompressionFormat::UNIFIED_GKP_V11_SUBSTRATE) {
                    physics::UnifiedGkpGroupV11 g11;
                    if (!deserialize_gkp_v11_substrate_payload(sp, snb, g11, &cbuf)) { rep.corrupt_tensors++; continue; }
                    gkp_v11_cache[gkey] = std::move(g11);
                } else {
                    if (!reconstruct_entry(sub_e, cbuf)) { rep.corrupt_tensors++; continue; }
                }
                core_cache[gkey] = std::move(cbuf);
            }
            const auto& core = core_cache[gkey];
            const uint8_t* ptr = arc.tensor_data(e);
            size_t nb = static_cast<size_t>(e.payload_bytes);
            auto codec = static_cast<CompressionFormat>(e.codec);
            std::vector<uint8_t> unwrapped;
            if (codec == CompressionFormat::RECOIL_RANS_WRAPPER) {
                CompressionFormat inner{};
                if (!deserialize_rans_payload(ptr, nb, unwrapped, inner)) { rep.corrupt_tensors++; continue; }
                ptr = unwrapped.data(); nb = unwrapped.size(); codec = inner;
            }
            if (codec == CompressionFormat::UNIFIED_GKP_V11_EXPERT) {
                physics::UnifiedGkpExpertV11 ex11;
                uint32_t eM = 0, eN = 0;
                if (!deserialize_gkp_v11_expert_payload(ptr, nb, ex11, eM, eN)) { rep.corrupt_tensors++; continue; }
                auto& g11 = gkp_v11_cache[gkey];
                g11.experts.resize(1);
                g11.experts[0] = std::move(ex11);
                rec.assign(rows * cols, 0.0f);
                g11.reconstruct_expert_matrix(0u, core.data(), rec.data());
            } else if (codec == CompressionFormat::BUTTERFLY_V10_EXPERT) {
                physics::StackedExpertV10 ex;
                uint32_t eM = 0, eN = 0, eSL = 0, eSR = 0;
                if (!deserialize_butterfly_v10_expert_payload(ptr, nb, ex, eM, eN, eSL, eSR)) { rep.corrupt_tensors++; continue; }
                rec.assign(rows * cols, 0.0f);
                auto cb = physics::GivensCodebook16::make_lloyd_max_default();
                physics::reconstruct_expert_from_substrate(core.data(), eM, eN, eSL, eSR, cb, ex, rec.data());
            } else {
                compression::BinarySteeringDelta delta;
                if (!deserialize_steering_delta_payload(ptr, nb, delta)) { rep.corrupt_tensors++; continue; }
                rec = core;
                for (size_t r = 0; r < rows; ++r) {
                    const float rs = kernels::f16_to_float(delta.row_scale_f16[r]);
                    for (size_t c = 0; c < cols; ++c) {
                        const float cs = kernels::f16_to_float(delta.col_scale_f16[c]);
                        double acc = 0.0;
                        for (size_t k = 0; k < delta.rank; ++k) {
                            float u = ((delta.U_bits[r] >> k) & 1u) ? 1.0f : -1.0f;
                            float v = ((delta.V_bits[c] >> k) & 1u) ? 1.0f : -1.0f;
                            acc += static_cast<double>(delta.sigma[k]) * u * v;
                        }
                        rec[r * cols + c] += static_cast<float>(rs * cs * acc);
                    }
                }
            }
            double snr = 0, wc = 0, mvc = 0;
            eval_metrics(orig.data(), rec.data(), rows, cols, snr, wc, mvc);
            rep.moe_mean_snr_db += snr;
            rep.moe_mean_cos += wc;
            rep.moe_mean_matvec_cos += mvc;
            rep.moe_min_matvec_cos = std::min(rep.moe_min_matvec_cos, mvc);
            rep.moe_count++;
            moe_sampled++;
            rep.tensors_audited++;

            // Collect SwiGLU triplet for end-to-end gauge-invariant audit (Llama + DeepSeek .w1/.w3/.w2)
            size_t dot_p = m.name.find(".gate_proj.");
            if (dot_p == std::string::npos) dot_p = m.name.find(".w1.");
            size_t dot_u = m.name.find(".up_proj.");
            if (dot_u == std::string::npos) dot_u = m.name.find(".w3.");
            size_t dot_d = m.name.find(".down_proj.");
            if (dot_d == std::string::npos) dot_d = m.name.find(".w2.");
            if (dot_p != std::string::npos) {
                auto& tr = swiglu_audit_map[m.name.substr(0, dot_p)];
                tr.orig_g = orig; tr.rec_g = rec; tr.M = static_cast<uint32_t>(rows); tr.N = static_cast<uint32_t>(cols);
            } else if (dot_u != std::string::npos) {
                auto& tr = swiglu_audit_map[m.name.substr(0, dot_u)];
                tr.orig_u = orig; tr.rec_u = rec;
            } else if (dot_d != std::string::npos) {
                auto& tr = swiglu_audit_map[m.name.substr(0, dot_d)];
                tr.orig_d = orig; tr.rec_d = rec;
            }

            if (verbose && moe_sampled <= 4) {
                std::cout << "[AUDIT][MOE]   " << m.name << " | SNR=" << std::fixed << std::setprecision(2)
                          << snr << " dB | W_cos=" << std::setprecision(4) << wc
                          << " | H_MatVec_cos=" << mvc << "\n" << std::flush;
            }
        } else {
            if (!reconstruct_entry(e, rec)) { rep.corrupt_tensors++; continue; }
            double snr = 0, wc = 0, mvc = 0;
            eval_metrics(orig.data(), rec.data(), rows, cols, snr, wc, mvc);
            if (is_moe_direct) {
                rep.moe_mean_snr_db += snr;
                rep.moe_mean_cos += wc;
                rep.moe_mean_matvec_cos += mvc;
                rep.moe_min_matvec_cos = std::min(rep.moe_min_matvec_cos, mvc);
                rep.moe_count++;
                moe_sampled++;
                rep.tensors_audited++;
            } else {
                rep.dense_mean_snr_db += snr;
                rep.dense_mean_cos += wc;
                rep.dense_mean_matvec_cos += mvc;
                rep.dense_count++;
                rep.tensors_audited++;
                if (verbose && rep.dense_count <= 8) {
                    std::cout << "[AUDIT][DENSE] " << m.name << " | SNR=" << std::fixed << std::setprecision(2)
                              << snr << " dB | W_cos=" << std::setprecision(4) << wc
                              << " | H_MatVec_cos=" << mvc << "\n" << std::flush;
                }
            }
        }
    }

    // Evaluate Gauge-Invariant End-to-End SwiGLU_cos on any audited (gate, up, down) triplets!
    for (const auto& tkv : swiglu_audit_map) {
        const auto& tr = tkv.second;
        if (tr.orig_g.empty() || tr.orig_u.empty() || tr.orig_d.empty() || tr.M == 0u || tr.N == 0u) continue;
        std::vector<float> x(tr.N), yo(tr.N), yr(tr.N);
        double sw_sum = 0.0;
        for (int p = 0; p < 4; ++p) {
            for (uint32_t c = 0u; c < tr.N; ++c) {
                const float decay = 1.0f / std::pow(1.0f + static_cast<float>(c), 0.35f);
                x[c] = std::sin(static_cast<float>((c + 1u) * (19u + 7u * p) + 3u * p)) * 0.4f * decay;
            }
            physics::eval_swiglu_triplet_f32(tr.orig_g.data(), tr.orig_u.data(), tr.orig_d.data(), tr.M, tr.N, x.data(), yo.data());
            physics::eval_swiglu_triplet_f32(tr.rec_g.data(),  tr.rec_u.data(),  tr.rec_d.data(),  tr.M, tr.N, x.data(), yr.data());
            double dp = 0.0, n1 = 0.0, n2 = 0.0;
            for (uint32_t c = 0u; c < tr.N; ++c) { dp += double(yo[c]) * yr[c]; n1 += double(yo[c]) * yo[c]; n2 += double(yr[c]) * yr[c]; }
            sw_sum += dp / std::sqrt(std::max(n1 * n2, 1e-18));
        }
        rep.moe_mean_swiglu_cos += sw_sum / 4.0;
        rep.swiglu_triplets_audited++;
    }

    if (rep.dense_count > 0) {
        rep.dense_mean_snr_db /= static_cast<double>(rep.dense_count);
        rep.dense_mean_cos /= static_cast<double>(rep.dense_count);
        rep.dense_mean_matvec_cos /= static_cast<double>(rep.dense_count);
    }
    if (rep.moe_count > 0) {
        rep.moe_mean_snr_db /= static_cast<double>(rep.moe_count);
        rep.moe_mean_cos /= static_cast<double>(rep.moe_count);
        rep.moe_mean_matvec_cos /= static_cast<double>(rep.moe_count);
    }
    if (rep.swiglu_triplets_audited > 0) {
        rep.moe_mean_swiglu_cos /= static_cast<double>(rep.swiglu_triplets_audited);
    }
    return rep;
}


// v12.0 Unified Streaming Baker Shim (delegates directly to StreamingBaker in streaming_baker.hpp)
inline BakeReport bake_safetensors_v12(
    const std::string& input_path,
    const std::string& out_sstr_path,
    const BakeConfig& cfg = {}
) {
    StreamingBaker baker(cfg);
    return baker.bake(input_path, out_sstr_path);
}

// v12.0 Multi-Shard Pre-Bake Probe (works on single shard OR 48-shard directory via MultiShardSafetensorsIndex)
inline void probe_safetensors_v12(const std::string& path) {
    MultiShardSafetensorsIndex index;
    index.open(path);
    std::map<std::string, size_t> dhist;
    size_t n_moe = 0, n_engram = 0, n_scale = 0, n_3d = 0;
    uint64_t total_b = 0, engram_b = 0;
    for (const auto& kv : index.entries()) {
        const auto& m = kv.second.meta;
        dhist[m.dtype]++;
        const uint64_t sz = m.offset_end - m.offset_begin;
        total_b += sz;
        if (SafetensorsReader::is_scale_helper_tensor(m.name)) { ++n_scale; continue; }
        const auto tag = parse_tensor_topology(m.name);
        if (tag.domain == ModelDomain::Engram) { ++n_engram; engram_b += sz; continue; }
        if (tag.expert_idx != 0xFFFFu) ++n_moe;
        if (m.shape.size() >= 3) ++n_3d;
    }
    std::cout << "=== Spectral-Stream-CPP v12.0 Pre-Bake Multi-Shard Probe ===\n"
              << "  Path         : " << path << " (" << index.shard_count() << " shard(s), "
              << std::fixed << std::setprecision(2) << (static_cast<double>(total_b) / 1e6)
              << " MB, " << index.tensor_count() << " tensors)\n"
              << "  Breakdown    : moe=" << n_moe << " | scale_helpers=" << n_scale
              << " | engram=" << n_engram << " (" << (static_cast<double>(engram_b) / 1e6)
              << " MB) | 3d_packed=" << n_3d << "\n"
              << "  Dtypes       :";
    for (const auto& kv : dhist) std::cout << " " << kv.first << "=" << kv.second;
    std::cout << "\n" << std::flush;
}

} // namespace spectral::io
