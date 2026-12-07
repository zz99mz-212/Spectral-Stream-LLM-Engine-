#pragma once
// Spectral-Stream-CPP: Binary PreparedContract Manifest (.sstr format)
// Ports Hyperflare's AOT PreparedContract discipline: every tensor placement,
// compression rung, VRAM/RAM/NVMe budget, and scratch arena size is validated
// at load time so the decode loop has zero heap allocations and zero surprises.

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace spectral {

constexpr uint32_t kManifestMagic = 0x52545353u; // "SSTR"
constexpr uint32_t kManifestVersion = 1;

constexpr uint64_t RX6600_SAFE_VRAM_BYTES = 7680ULL * 1024ULL * 1024ULL;          // 7,680 MiB (7.5 GiB strict cap)
constexpr uint64_t HOST_SAFE_RAM_BYTES    = 56ULL * 1024ULL * 1024ULL * 1024ULL;  // 56 GiB safe pinned DDR4 cap

enum class CompressionFormat : uint8_t {
    FP16_RAW                  = 0,
    IQ4_NL_RDNA2              = 1,  // RDNA 2 GPU resident (7.5 GiB VRAM budget)
    KBVQ_LUT2_BCOS            = 2,  // Rung 1: Hadamard + 2-bit LUT + BCOS (~1.6–2.1 bpw)
    SHERRY_3_4_TERNARY        = 3,  // Rung 2: 3:4 sparse ternary 5-bit SIMD (1.25 bpw)
    LITTLEBIT2_LOWRANK        = 4,  // Rung 2: Binary low-rank factorization (0.55–1.0 bpw)
    RECOIL_RANS_WRAPPER       = 5,  // Rung 2: 32-way AVX2 rANS lossless cold tile
    HOLOGRAPHIC_FWHT          = 6,  // Rung 3 Frontier: M-way FWHT superposition
    CHEBYSHEV_FLOW            = 7,  // Rung 3 Frontier: Continuous-depth polynomial
    DUAL_SHERRY_275           = 8,  // Frontier 2-Stage Residual RHT+Sherry (2.75 bpw, W_cos ~0.961)
    CPTC_TRELLIS              = 9,  // v8.0/v12 Frontier: CPTC 2-mul 64B Trellis + Pairwise Givens
    BUTTERFLY_V10_SUBSTRATE   = 10, // v10.0: Amortized 4-bit/ternary shared MoE substrate W_base
    BUTTERFLY_V10_EXPERT      = 11, // v10.0: 4-bit Givens orbits + diag(d_e) + adaptive int4 residual
    UNIFIED_GKP_V11_SUBSTRATE = 12, // v11.0: Gyrokinetic shared Leech-24 substrate + (U_GC, V_GC) bases
    UNIFIED_GKP_V11_EXPERT    = 13, // v11.0: 4D Clifford 24-cell orbits + diag(d_e) + Leech-24 core + kappa-CSR
    LEECH24_LLVQ              = 14, // v11.0/v12: 24D Leech Lattice (\Lambda_24 via Golay G_24, 2.0/2.67 bpw)
    // v12.0 Frozen ABI Extensions (fits cleanly in uint64_t codec capability mask)
    QAW_V12                   = 15, // Ridge-Q-AWSVD v12 ("QAW1": QAW1-CD/2S + E8 + H-QUBO + CALDERA)
    QAWM_MOE_V12              = 16, // Shared-Basis MoE ("QWM1"/"QWE1": QAWM / Sub-QAWM / MoBE)
    MPO2_WHITENED             = 17, // Full-Rank Activation-Whitened EinSort + Quantized MERA-MPO ("MPO2")
    REVDEQ_LOOP_V12           = 18, // Cross-Depth RevDEQ/C-DEQ + Z2-Cayley + RLT+STARS ("RDEQ")
    FP8_E4M3_UE8M0            = 19, // Native DeepSeek FP8 (1x32 / 32x32 UE8M0 scales)
    MXFP4_E2M1_UE8M0          = 20, // Native DeepSeek OCP MXFP4 (packed I8 nibbles + 1x32 UE8M0)
    GOLAY_24_12_SYNDROME      = 21, // Extended Golay [24,12,8] 0.50 bpw coset syndrome quantizer
    HADAMARD_32_SYNDROME      = 22, // Reed-Muller / Hadamard-32 0.25 bpw coset syndrome quantizer
    CURVE_TQ_V12              = 23, // Activation-whitened cubic spline / Lloyd-Max singular codebook
    BITSMOE_V12               = 24, // QuantVecB (HQubo1b/E8) MoE bitpack residual
    SIGN_LOCKIN_V12           = 25, // H_lambda-weighted Sign Lock-In shared-magnitude pool
    REAP_DESTRUCTIVE          = 26, // [DESTRUCTIVE-PRUNE] Banned from lossless ratio accounting
    RAW_FP32                  = 27, // Uncompressed FP32 (norms, head.weight, mHC, gate, attn_sink)
    SPECTRAL_LOOP_ADAPTER     = 28, // Dynamic Universal Spectral Loop Adapter ("SLOP")
    // v15.0 Frontier 2,000:1 Wave B Codecs (KS-1/KS-3/KS-5 Gated)
    ZVOCAB_ZIPF_V15           = 29, // 3-Tier Zipf Split-Tier Vocab ("ZVC1": Hot MXF4 / Warm 2b / Cold Subspace)
    MERA_MOE_V15              = 30, // Hierarchical Binary MERA-MoE ("MERA": 2-Site Givens Disentanglers + Dual U_l/V_l)
    SYMPL_FLOQUET_V15         = 31, // Cross-Depth Symplectic Floquet Template + Cayley Phase Kick ("FLOQ")
    SUPERPOSITION_MOE_V20     = 32  // Full-Rank 2-Bit Superposition Basis + Diagonal Gauge MoE ("SUP1")
};

inline constexpr uint64_t codec_mask_bit(CompressionFormat fmt) noexcept {
    const uint8_t id = static_cast<uint8_t>(fmt);
    return (id < 64u) ? (1ULL << id) : 0ULL;
}

inline const char* compression_format_name(CompressionFormat fmt) noexcept {
    switch (fmt) {
        case CompressionFormat::FP16_RAW:                  return "FP16_RAW";
        case CompressionFormat::IQ4_NL_RDNA2:              return "IQ4_NL_RDNA2";
        case CompressionFormat::KBVQ_LUT2_BCOS:            return "KBVQ_LUT2_BCOS";
        case CompressionFormat::SHERRY_3_4_TERNARY:        return "SHERRY_3_4_TERNARY";
        case CompressionFormat::LITTLEBIT2_LOWRANK:        return "LITTLEBIT2_LOWRANK";
        case CompressionFormat::RECOIL_RANS_WRAPPER:       return "RECOIL_RANS_WRAPPER";
        case CompressionFormat::HOLOGRAPHIC_FWHT:          return "HOLOGRAPHIC_FWHT";
        case CompressionFormat::CHEBYSHEV_FLOW:            return "CHEBYSHEV_FLOW";
        case CompressionFormat::DUAL_SHERRY_275:           return "DUAL_SHERRY_275";
        case CompressionFormat::CPTC_TRELLIS:              return "CPTC_TRELLIS";
        case CompressionFormat::BUTTERFLY_V10_SUBSTRATE:   return "BUTTERFLY_V10_SUBSTRATE";
        case CompressionFormat::BUTTERFLY_V10_EXPERT:      return "BUTTERFLY_V10_EXPERT";
        case CompressionFormat::UNIFIED_GKP_V11_SUBSTRATE: return "UNIFIED_GKP_V11_SUBSTRATE";
        case CompressionFormat::UNIFIED_GKP_V11_EXPERT:    return "UNIFIED_GKP_V11_EXPERT";
        case CompressionFormat::LEECH24_LLVQ:              return "LEECH24_LLVQ";
        case CompressionFormat::QAW_V12:                   return "QAW_V12";
        case CompressionFormat::QAWM_MOE_V12:              return "QAWM_MOE_V12";
        case CompressionFormat::MPO2_WHITENED:             return "MPO2_WHITENED";
        case CompressionFormat::REVDEQ_LOOP_V12:           return "REVDEQ_LOOP_V12";
        case CompressionFormat::FP8_E4M3_UE8M0:            return "FP8_E4M3_UE8M0";
        case CompressionFormat::MXFP4_E2M1_UE8M0:          return "MXFP4_E2M1_UE8M0";
        case CompressionFormat::GOLAY_24_12_SYNDROME:      return "GOLAY_24_12_SYNDROME";
        case CompressionFormat::HADAMARD_32_SYNDROME:      return "HADAMARD_32_SYNDROME";
        case CompressionFormat::CURVE_TQ_V12:              return "CURVE_TQ_V12";
        case CompressionFormat::BITSMOE_V12:               return "BITSMOE_V12";
        case CompressionFormat::SIGN_LOCKIN_V12:           return "SIGN_LOCKIN_V12";
        case CompressionFormat::REAP_DESTRUCTIVE:          return "REAP_DESTRUCTIVE";
        case CompressionFormat::RAW_FP32:                  return "RAW_FP32";
        case CompressionFormat::SPECTRAL_LOOP_ADAPTER:     return "SPECTRAL_LOOP_ADAPTER";
        case CompressionFormat::ZVOCAB_ZIPF_V15:           return "ZVOCAB_ZIPF_V15";
        case CompressionFormat::MERA_MOE_V15:              return "MERA_MOE_V15";
        case CompressionFormat::SYMPL_FLOQUET_V15:         return "SYMPL_FLOQUET_V15";
        default:                                           return "UNKNOWN";
    }
}

enum class PlacementTier : uint8_t {
    VRAM_MALL_HOT   = 0, // <= 24 MiB RX 6600 Infinity Cache hot slab
    VRAM_SLAB       = 1, // <= 7,680 MiB RX 6600 VRAM (256 MiB slabs, zero GTT spill)
    DDR4_PINNED     = 2, // <= 56 GiB DDR4 pinned host RAM (Engram hot LRU + cold experts)
    NVME_URING_SLAB = 3, // NVMe batched io_uring slab (Engram tail + cold experts)
    // Legacy aliases preserved for backward compatibility
    GPU_VRAM_RX6600 = VRAM_MALL_HOT,
    CPU_DRAM_PINNED = DDR4_PINNED,
    NVME_ODIRECT    = NVME_URING_SLAB
};

inline constexpr bool is_vram_tier(PlacementTier tier) noexcept {
    return tier == PlacementTier::VRAM_MALL_HOT || tier == PlacementTier::VRAM_SLAB;
}

inline bool is_engram_tensor_name(const char* name, size_t max_len) noexcept {
    if (!name || max_len == 0) return false;
    size_t len = 0;
    while (len < max_len && name[len] != '\0') ++len;
    if (len < 6) return false;
    constexpr char pat[7] = "engram";
    for (size_t i = 0; i + 6 <= len; ++i) {
        bool match = true;
        for (size_t j = 0; j < 6; ++j) {
            char ch = name[i + j];
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            if (ch != pat[j]) { match = false; break; }
        }
        if (match) return true;
    }
    return false;
}

#pragma pack(push, 1)
struct ManifestHeader {
    uint32_t magic = kManifestMagic;
    uint32_t version = kManifestVersion;
    uint32_t num_layers = 40;          // DeepSeek-V4.1-Flash: 20 Enc + 20 Dec
    uint32_t hidden_size = 5120;
    uint32_t moe_intermediate = 2304;
    uint32_t num_routed_experts = 384;
    uint32_t top_k = 6;
    uint32_t kv_bytes_per_token = 890; // CSA2 FP4 global KV
    uint64_t vram_budget_bytes = RX6600_SAFE_VRAM_BYTES; // 7,680 MiB (7.5 GiB safe ceiling)
    uint64_t ram_budget_bytes  = HOST_SAFE_RAM_BYTES;    // 56 GiB safe pinned DDR4 cap
    uint64_t decode_arena_bytes = 64ULL * 1024ULL * 1024ULL;
    uint32_t num_tensors = 0;
    uint32_t flags = 0;
};

struct TensorDescriptor {
    char name[64];
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t file_offset = 0;
    uint64_t serialized_bytes = 0;
    uint8_t format = 0;
    uint8_t placement = 0;
    uint16_t layer_idx = 0;
    float measured_rel_mse = 0.0f;
};
#pragma pack(pop)

struct PreparedContract {
    ManifestHeader header{};
    std::vector<TensorDescriptor> tensors;

    bool validate(std::string& err_out) const {
        if (header.magic != kManifestMagic || header.version != kManifestVersion) {
            err_out = "Invalid SSTR magic or version";
            return false;
        }
        if (header.vram_budget_bytes > RX6600_SAFE_VRAM_BYTES) {
            err_out = "Header VRAM budget (" + std::to_string(header.vram_budget_bytes) +
                      ") exceeds RX 6600 safe ceiling (" + std::to_string(RX6600_SAFE_VRAM_BYTES) + ")";
            return false;
        }
        if (header.ram_budget_bytes > HOST_SAFE_RAM_BYTES) {
            err_out = "Header RAM budget (" + std::to_string(header.ram_budget_bytes) +
                      ") exceeds host safe ceiling (" + std::to_string(HOST_SAFE_RAM_BYTES) + ")";
            return false;
        }
        uint64_t vram_used = 0;
        uint64_t ram_used = 0;
        for (const auto& t : tensors) {
            if (t.placement > static_cast<uint8_t>(PlacementTier::NVME_URING_SLAB)) {
                err_out = "Invalid PlacementTier (" + std::to_string(t.placement) + ")";
                return false;
            }
            if (t.format >= 64u) {
                err_out = "Invalid CompressionFormat (" + std::to_string(t.format) + ")";
                return false;
            }
            const auto tier = static_cast<PlacementTier>(t.placement);
            if (is_vram_tier(tier)) {
                if (is_engram_tensor_name(t.name, sizeof(t.name))) {
                    const size_t nlen = ::strnlen(t.name, sizeof(t.name));
                    err_out = "Engram tensor forbidden in VRAM (" + std::string(t.name, nlen) + ")";
                    return false;
                }
                if (t.serialized_bytes > RX6600_SAFE_VRAM_BYTES - vram_used) {
                    err_out = "VRAM allocation overflowed safe RX 6600 ceiling (7680 MiB)";
                    return false;
                }
                vram_used += t.serialized_bytes;
            } else if (tier == PlacementTier::DDR4_PINNED) {
                if (t.serialized_bytes > HOST_SAFE_RAM_BYTES - ram_used) {
                    err_out = "DDR4 allocation overflowed safe host RAM ceiling (56 GiB)";
                    return false;
                }
                ram_used += t.serialized_bytes;
            }
        }
        if (vram_used > header.vram_budget_bytes || vram_used > RX6600_SAFE_VRAM_BYTES) {
            err_out = "VRAM budget exceeded (" + std::to_string(vram_used) +
                      " > " + std::to_string(std::min(header.vram_budget_bytes, RX6600_SAFE_VRAM_BYTES)) +
                      ") — would trigger RADV GTT spill on RX 6600";
            return false;
        }
        if (ram_used > header.ram_budget_bytes || ram_used > HOST_SAFE_RAM_BYTES) {
            err_out = "DRAM budget exceeded (" + std::to_string(ram_used) +
                      " > " + std::to_string(std::min(header.ram_budget_bytes, HOST_SAFE_RAM_BYTES)) + ")";
            return false;
        }
        return true;
    }

    void save(const std::string& path) const {
        const std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) throw std::runtime_error("Cannot open manifest for write: " + tmp);
            ManifestHeader h = header;
            h.num_tensors = static_cast<uint32_t>(tensors.size());
            f.write(reinterpret_cast<const char*>(&h), sizeof(h));
            if (!tensors.empty()) {
                f.write(reinterpret_cast<const char*>(tensors.data()),
                        static_cast<std::streamsize>(tensors.size() * sizeof(TensorDescriptor)));
            }
            f.flush();
            if (!f.good()) throw std::runtime_error("Short write on manifest: " + tmp);
        }
        if (std::rename(tmp.c_str(), path.c_str()) != 0) {
            std::remove(tmp.c_str());
            throw std::runtime_error("Atomic rename failed for manifest: " + path);
        }
    }

    static PreparedContract load(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Cannot open manifest: " + path);
        const auto fsz = static_cast<uint64_t>(f.tellg());
        if (fsz < sizeof(ManifestHeader)) throw std::runtime_error("Truncated SSTR manifest");
        f.seekg(0);
        PreparedContract c;
        f.read(reinterpret_cast<char*>(&c.header), sizeof(c.header));
        if (!f.good() || c.header.magic != kManifestMagic || c.header.version != kManifestVersion) {
            throw std::runtime_error("Corrupt SSTR manifest magic or version");
        }
        const uint64_t max_possible = (fsz - sizeof(ManifestHeader)) / sizeof(TensorDescriptor);
        if (c.header.num_tensors > max_possible || c.header.num_tensors > 2000000u) {
            throw std::runtime_error("Corrupt SSTR manifest num_tensors exceeds file bounds");
        }
        c.tensors.resize(c.header.num_tensors);
        if (c.header.num_tensors > 0) {
            f.read(reinterpret_cast<char*>(c.tensors.data()),
                   static_cast<std::streamsize>(c.tensors.size() * sizeof(TensorDescriptor)));
            if (!f.good()) throw std::runtime_error("Truncated SSTR manifest tensor table");
        }
        return c;
    }
};

} // namespace spectral
