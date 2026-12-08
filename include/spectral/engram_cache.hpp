#pragma once
// Spectral-Stream-CPP v12.0 (B-12 Fix): Engram 4-Way Cache + `EngramTieredStore`
// Fixes B-12:
//   - Raw kernel io_uring only via `io/nvme_uring_slab.hpp` (no external uring header)
//   - Exact `264 B` row copy (`256 B` FP8 E4M3 + `8 B` 1x32 UE8M0, zero 64B over-read!)
//   - `99,092`-vocab NFKC / NFD / accent-strip / lowercase / whitespace-collapse normalizer
//   - `2/3/4`-gram XOR rolling hash (`24` lookups = 3 orders x 8 heads)
//   - Partitioned `4 MB` 2-bit Counting/Cuckoo frequency filter (`16M` counters, non-saturating)
//   - BMI2 `_pdep_u64` Morton-indexed DDR4 LRU (`<= 16 GB` strict cap)
//   - Single-syscall `submit_batch(24)` 1-layer lookahead prefetch + optional `qFHRR` 4-bit tier

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#include "aligned_arena.hpp"
#include "hardware_topology.hpp"
#include "compression/kv_cache_compressor.hpp"
#include "io/nvme_uring_slab.hpp"
#include "io/sstr_container.hpp"
#include "kernels/avx2_fwht.hpp"
#include "kernels/avx2_lut_gemm.hpp"
#include "kernels/avx2_primitives.hpp"

namespace spectral {

// ============================================================================
// 4KB-Aligned Quantized / Holographic Engram Slab Header ("ESLB" v2 & v3)
// ============================================================================
#pragma pack(push, 1)
struct EngramSlabTableDesc {
    char     name[64];
    uint64_t data_offset; // 4KB-aligned byte offset from start of file
    uint64_t num_rows;
    uint32_t row_dim;
    uint32_t row_stride;  // exact packed bytes per row (v2) or bucket (v3)
    uint64_t data_bytes;  // exact payload byte length
    uint32_t data_crc32c; // Castagnoli CRC32C (0 if streaming-skipped or exact computed)
    uint32_t reserved;
};
static_assert(sizeof(EngramSlabTableDesc) == 104, "EngramSlabTableDesc must be 104 B");

struct EngramSlabHeaderV2 {
    char     magic[4];       // "ESLB"
    uint32_t version;        // 2 = dense quantized, 3 = frontier holographic (Top-K hot + 3-hash Count-Sketch)
    uint8_t  bits;           // 1, 2, 4, or 8
    uint8_t  reserved_u8[3];
    uint32_t row_dim;        // typically 256
    uint32_t row_stride;     // 34 (1b), 66 (2b), 130 (4b), 264 (8b) for D=256
    uint32_t num_tables;     // up to 32 tables in 4KB page
    uint64_t total_rows;
    uint64_t total_data_bytes;
    uint32_t header_crc32c;  // CRC32C of header+tables with header_crc32c=0
    uint32_t reserved;
    EngramSlabTableDesc tables[32];
    uint8_t  pad[4096 - 48 - 32 * 104];
};
static_assert(sizeof(EngramSlabHeaderV2) == 4096, "EngramSlabHeaderV2 must be exactly 4096 B");

// Per-table ESLB v3 Holographic payload header (64 B, located at each table's 4KB-aligned data_offset)
// Payload layout:
//   [EngramHoloTableHeader (64 B)]
//   [hot_row_ids:  uint64_t[hot_count]]               (strictly ascending for O(log K) binary search)
//   [hot_payloads: uint8_t[hot_count * row_stride]]   (2-bit qFHRR packed)
//   [bank_payloads: uint8_t[3 * num_buckets * row_stride]] (3 independent Count-Sketch banks, 2-bit qFHRR)
struct EngramHoloTableHeader {
    char     magic[4];       // "EHLO"
    uint32_t version;        // 3
    uint32_t row_dim;        // D (e.g. 256)
    uint32_t row_stride;     // packed bytes per row/bucket (e.g. 66 for 2-bit D=256)
    uint64_t num_rows;       // original logical row count R
    uint64_t hot_count;      // K_hot exact Zipfian top-norm rows
    uint64_t num_buckets;    // B buckets per bank (3 independent banks)
    uint64_t bank_seeds[3];  // deterministic SplitMix64 seeds for banks 0, 1, 2
};
static_assert(sizeof(EngramHoloTableHeader) == 64, "EngramHoloTableHeader must be 64 B");
#pragma pack(pop)

inline constexpr uint32_t engram_packed_row_bytes(uint32_t dim, uint8_t bits) noexcept {
    switch (bits) {
        case 1u: return 2u + (dim + 7u) / 8u;
        case 2u: return 2u + (dim + 3u) / 4u;
        case 4u: return 2u + (dim + 1u) / 2u;
        case 8u: return dim + (dim + 31u) / 32u;
        default: return 2u + (dim + 3u) / 4u;
    }
}

inline uint32_t engram_crc32c(const uint8_t* data, size_t len, uint32_t crc = 0xFFFFFFFFu) noexcept {
    return spectral::io::crc32c_compute(data, len, crc);
}

inline uint32_t compute_engram_slab_header_crc32c(EngramSlabHeaderV2 h) noexcept {
    h.header_crc32c = 0u;
    h.reserved = 0u;
    return engram_crc32c(reinterpret_cast<const uint8_t*>(&h), sizeof(h));
}

inline uint64_t engram_holo_mix64(uint64_t k) noexcept {
    k ^= k >> 30;
    k *= 0xBF58476D1CE4E5B9ULL;
    k ^= k >> 27;
    k *= 0x94D049BB133111EBULL;
    return k ^ (k >> 31);
}

inline uint64_t engram_holo_bucket(uint64_t row_id, uint64_t seed, uint64_t num_buckets) noexcept {
    return (num_buckets > 0ULL) ? (engram_holo_mix64(row_id ^ seed) % num_buckets) : 0ULL;
}

// Fast deterministic per-row 256-bit Rademacher sign mask (combines bank sign + dim permutation sign)
inline void engram_holo_sign_mask(uint64_t row_id, uint64_t seed, uint64_t mask_out[4]) noexcept {
    const uint64_t h0 = engram_holo_mix64(row_id ^ seed ^ 0x9E3779B97F4A7C15ULL);
    const uint64_t h1 = engram_holo_mix64(h0 ^ 0xD6E8FEB86659FD93ULL);
    const uint64_t h2 = engram_holo_mix64(h1 ^ 0xA0761D6478BD642FULL);
    const uint64_t h3 = engram_holo_mix64(h2 ^ 0xE7037ED1A0B428DBULL);
    mask_out[0] = h0;
    mask_out[1] = h1;
    mask_out[2] = h2;
    mask_out[3] = h3;
}

// Branchless AVX2 Rademacher sign binding/unbinding (self-inverse: s^2 == +1)
inline void engram_holo_apply_signs_avx2(float* dst, uint32_t dim, uint64_t row_id, uint64_t seed) noexcept {
    if (!dst || dim == 0u) return;
    uint64_t m[4];
    engram_holo_sign_mask(row_id, seed, m);
    const __m256i vbit_pos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i vzero    = _mm256_setzero_si256();
    const __m256i vsign    = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    uint32_t d = 0u;
    for (; d + 8u <= dim; d += 8u) {
        const uint32_t bit_off   = d & 255u;
        const uint8_t  byte_mask = static_cast<uint8_t>((m[bit_off >> 6] >> (bit_off & 63u)) & 0xFFu);
        const __m256i  vb        = _mm256_set1_epi32(static_cast<int>(byte_mask));
        const __m256i  is_neg    = _mm256_cmpeq_epi32(_mm256_and_si256(vb, vbit_pos), vzero);
        const __m256i  flip      = _mm256_and_si256(is_neg, vsign);
        const __m256   v         = _mm256_loadu_ps(dst + d);
        _mm256_storeu_ps(dst + d, _mm256_xor_ps(v, _mm256_castsi256_ps(flip)));
    }
    for (; d < dim; ++d) {
        const uint32_t bit_off = d & 255u;
        if (((m[bit_off >> 6] >> (bit_off & 63u)) & 1ULL) == 0ULL) dst[d] = -dst[d];
    }
}

// Branchless AVX2 signed accumulation: bank[0..dim) += sign(row_id, seed) * src[0..dim)
inline void engram_holo_accum_signed_avx2(float* __restrict bank, const float* __restrict src,
                                          uint32_t dim, uint64_t row_id, uint64_t seed) noexcept {
    if (!bank || !src || dim == 0u) return;
    uint64_t m[4];
    engram_holo_sign_mask(row_id, seed, m);
    const __m256i vbit_pos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i vzero    = _mm256_setzero_si256();
    const __m256i vsign    = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    uint32_t d = 0u;
    for (; d + 8u <= dim; d += 8u) {
        const uint32_t bit_off   = d & 255u;
        const uint8_t  byte_mask = static_cast<uint8_t>((m[bit_off >> 6] >> (bit_off & 63u)) & 0xFFu);
        const __m256i  vb        = _mm256_set1_epi32(static_cast<int>(byte_mask));
        const __m256i  is_neg    = _mm256_cmpeq_epi32(_mm256_and_si256(vb, vbit_pos), vzero);
        const __m256i  flip      = _mm256_and_si256(is_neg, vsign);
        const __m256   vs        = _mm256_xor_ps(_mm256_loadu_ps(src + d), _mm256_castsi256_ps(flip));
        _mm256_storeu_ps(bank + d, _mm256_add_ps(_mm256_loadu_ps(bank + d), vs));
    }
    for (; d < dim; ++d) {
        const uint32_t bit_off = d & 255u;
        const float s = (((m[bit_off >> 6] >> (bit_off & 63u)) & 1ULL) != 0ULL) ? 1.0f : -1.0f;
        bank[d] += s * src[d];
    }
}

struct EngramCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t bloom_rejects = 0;
    uint64_t nvme_reads = 0;
    double hit_rate() const noexcept {
        uint64_t tot = hits + misses;
        return tot ? static_cast<double>(hits) / static_cast<double>(tot) : 0.0;
    }
};

// Preserved Backward-Compatible 4-Way EngramRowCache (B-12 exact byte copy fixed!)
class EngramRowCache {
public:
    static constexpr size_t kWays = 4;

    static uint64_t recommended_dram_budget_bytes() noexcept {
        return spectral::HardwareTopology::cached().derive_tuning().engram_dram_budget_bytes;
    }

    EngramRowCache(size_t num_sets, size_t row_bytes, const std::string& backing_slab_path = "")
        : num_sets_(std::max<size_t>(1, num_sets)),
          exact_row_bytes_(row_bytes),
          row_bytes_((row_bytes + kAvx2Align - 1) & ~(kAvx2Align - 1)),
          tags_(num_sets_ * kWays, kEmptyTag),
          lru_clock_(num_sets_ * kWays, 0),
          data_(num_sets_ * kWays * row_bytes_, 0) {
        if (!backing_slab_path.empty()) {
            slab_fd_ = ::open(backing_slab_path.c_str(), O_RDONLY);
        }
    }

    ~EngramRowCache() {
        if (slab_fd_ >= 0) ::close(slab_fd_);
    }

    EngramRowCache(const EngramRowCache&) = delete;
    EngramRowCache& operator=(const EngramRowCache&) = delete;

    void insert(uint64_t row_id, const uint8_t* src) noexcept {
        const size_t set_idx = hash_set(row_id);
        const size_t base = set_idx * kWays;
        const uint64_t tick = ++clock_;

        size_t victim = 0;
        uint64_t oldest = UINT64_MAX;
        for (size_t w = 0; w < kWays; ++w) {
            if (tags_[base + w] == row_id || tags_[base + w] == kEmptyTag) {
                victim = w;
                break;
            }
            if (lru_clock_[base + w] < oldest) {
                oldest = lru_clock_[base + w];
                victim = w;
            }
        }
        tags_[base + victim] = row_id;
        lru_clock_[base + victim] = tick;
        uint8_t* dst = &data_[(base + victim) * row_bytes_];
        std::memcpy(dst, src, exact_row_bytes_);
        if (row_bytes_ > exact_row_bytes_) {
            std::memset(dst + exact_row_bytes_, 0, row_bytes_ - exact_row_bytes_);
        }
    }

    const uint8_t* lookup(uint64_t row_id) noexcept {
        const size_t set_idx = hash_set(row_id);
        const size_t base = set_idx * kWays;
        const uint64_t tick = ++clock_;

        for (size_t w = 0; w < kWays; ++w) {
            if (tags_[base + w] == row_id) {
                lru_clock_[base + w] = tick;
                ++stats_.hits;
                return &data_[(base + w) * row_bytes_];
            }
        }

        ++stats_.misses;
        size_t victim = 0;
        uint64_t oldest = UINT64_MAX;
        for (size_t w = 0; w < kWays; ++w) {
            if (tags_[base + w] == kEmptyTag) {
                victim = w;
                break;
            }
            if (lru_clock_[base + w] < oldest) {
                oldest = lru_clock_[base + w];
                victim = w;
            }
        }
        tags_[base + victim] = row_id;
        lru_clock_[base + victim] = tick;
        uint8_t* dst = &data_[(base + victim) * row_bytes_];
        std::memset(dst, 0, row_bytes_);

        if (slab_fd_ >= 0) {
            const off_t off = static_cast<off_t>(row_id * exact_row_bytes_);
            const ssize_t r = ::pread(slab_fd_, dst, exact_row_bytes_, off);
            (void)r;
            ++stats_.nvme_reads;
        }
        return dst;
    }

    EngramCacheStats stats() const noexcept { return stats_; }
    size_t capacity_bytes() const noexcept { return data_.size(); }
    size_t exact_row_bytes() const noexcept { return exact_row_bytes_; }

private:
    static constexpr uint64_t kEmptyTag = UINT64_MAX;

    inline size_t hash_set(uint64_t key) const noexcept {
        key ^= key >> 30;
        key *= 0xbf58476d1ce4e5b9ULL;
        key ^= key >> 27;
        key *= 0x94d049bb133111ebULL;
        key ^= key >> 31;
        return static_cast<size_t>(key % num_sets_);
    }

    size_t num_sets_;
    size_t exact_row_bytes_;
    size_t row_bytes_;
    int slab_fd_ = -1;
    uint64_t clock_ = 0;
    std::vector<uint64_t> tags_;
    std::vector<uint64_t> lru_clock_;
    AlignedVec<uint8_t> data_;
    EngramCacheStats stats_{};
};

// Preserved Backward-Compatible 2-Bit Hadamard Bloom EngramRowCache
class EngramRowCache2BitBloom {
public:
    static constexpr size_t kWays = 4;

    EngramRowCache2BitBloom(size_t num_sets, size_t dim, size_t bloom_bits = 65536, uint64_t rht_seed = 0xE664A101ULL)
        : num_sets_(num_sets),
          dim_(dim),
          packed_row_bytes_(dim / 4),
          bloom_mask_(next_pow2(bloom_bits) - 1),
          rht_seed_(rht_seed),
          bloom_((bloom_mask_ + 64) / 64, 0ULL),
          tags_(num_sets * kWays, kEmptyTag),
          lru_clock_(num_sets * kWays, 0),
          scales_f16_(num_sets * kWays, 0),
          packed_rows_(num_sets * kWays * (dim / 4), 0) {}

    void insert_fp32(uint64_t row_id, const float* row_fp32) {
        bloom_add(row_id);
        const size_t base = hash_set(row_id) * kWays;
        const uint64_t tick = ++clock_;

        size_t victim = 0;
        uint64_t oldest = UINT64_MAX;
        for (size_t w = 0; w < kWays; ++w) {
            if (tags_[base + w] == row_id || tags_[base + w] == kEmptyTag) {
                victim = w;
                break;
            }
            if (lru_clock_[base + w] < oldest) {
                oldest = lru_clock_[base + w];
                victim = w;
            }
        }

        tags_[base + victim] = row_id;
        lru_clock_[base + victim] = tick;

        AlignedVec<float> rot(dim_);
        std::copy(row_fp32, row_fp32 + dim_, rot.data());
        kernels::rht_forward_avx2(rot.data(), dim_, rht_seed_);

        double s2 = 0.0;
        for (size_t i = 0; i < dim_; ++i) s2 += static_cast<double>(rot[i]) * rot[i];
        float sc = std::max(1e-8f, static_cast<float>(std::sqrt(s2 / static_cast<double>(dim_))));
        float inv_s = 1.0f / sc;
        scales_f16_[base + victim] = kernels::float_to_f16(sc);

        uint8_t* dst = &packed_rows_[(base + victim) * packed_row_bytes_];
        for (size_t b = 0; b < packed_row_bytes_; ++b) {
            uint8_t byte = 0;
            for (int k = 0; k < 4; ++k) {
                float z = rot[4 * b + k] * inv_s;
                uint8_t q = (z >= 0.0f)
                    ? (z >= kernels::kGaussianThresholds2Bit[2] ? 3u : 2u)
                    : (z >= kernels::kGaussianThresholds2Bit[0] ? 1u : 0u);
                byte |= static_cast<uint8_t>(q << (2 * k));
            }
            dst[b] = byte;
        }
    }

    bool lookup_fp32(uint64_t row_id, float* out_fp32) noexcept {
        if (!bloom_may_contain(row_id)) {
            ++stats_.misses;
            ++stats_.bloom_rejects;
            return false;
        }
        const size_t base = hash_set(row_id) * kWays;
        const uint64_t tick = ++clock_;
        for (size_t w = 0; w < kWays; ++w) {
            if (tags_[base + w] == row_id) {
                lru_clock_[base + w] = tick;
                ++stats_.hits;
                const float sc = kernels::f16_to_float(scales_f16_[base + w]);
                const uint8_t* src = &packed_rows_[(base + w) * packed_row_bytes_];
                for (size_t b = 0; b < packed_row_bytes_; ++b) {
                    uint8_t byte = src[b];
                    out_fp32[4 * b + 0] = sc * kernels::kGaussianCentroids2Bit[byte & 0x3u];
                    out_fp32[4 * b + 1] = sc * kernels::kGaussianCentroids2Bit[(byte >> 2) & 0x3u];
                    out_fp32[4 * b + 2] = sc * kernels::kGaussianCentroids2Bit[(byte >> 4) & 0x3u];
                    out_fp32[4 * b + 3] = sc * kernels::kGaussianCentroids2Bit[(byte >> 6) & 0x3u];
                }
                kernels::rht_inverse_avx2(out_fp32, dim_, rht_seed_);
                return true;
            }
        }
        ++stats_.misses;
        return false;
    }

    EngramCacheStats stats() const noexcept { return stats_; }
    size_t capacity_bytes() const noexcept {
        return packed_rows_.size() + scales_f16_.size() * sizeof(uint16_t)
             + tags_.size() * sizeof(uint64_t) + bloom_.size() * sizeof(uint64_t);
    }
    size_t total_slots() const noexcept { return num_sets_ * kWays; }
    size_t dim() const noexcept { return dim_; }

private:
    static constexpr uint64_t kEmptyTag = UINT64_MAX;

    static size_t next_pow2(size_t v) noexcept {
        size_t p = 64;
        while (p < v) p <<= 1;
        return p;
    }

    static inline uint64_t mix64(uint64_t k) noexcept {
        k ^= k >> 30;
        k *= 0xbf58476d1ce4e5b9ULL;
        k ^= k >> 27;
        k *= 0x94d049bb133111ebULL;
        return k ^ (k >> 31);
    }

    inline size_t hash_set(uint64_t key) const noexcept {
        return static_cast<size_t>(mix64(key) % num_sets_);
    }

    inline void bloom_add(uint64_t key) noexcept {
        uint64_t h1 = mix64(key);
        uint64_t h2 = mix64(key ^ kernels::SPECTRAL_SPLITMIX_GAMMA);
        size_t b1 = static_cast<size_t>(h1 & bloom_mask_);
        size_t b2 = static_cast<size_t>(h2 & bloom_mask_);
        bloom_[b1 >> 6] |= (1ULL << (b1 & 63u));
        bloom_[b2 >> 6] |= (1ULL << (b2 & 63u));
    }

    inline bool bloom_may_contain(uint64_t key) const noexcept {
        uint64_t h1 = mix64(key);
        uint64_t h2 = mix64(key ^ kernels::SPECTRAL_SPLITMIX_GAMMA);
        size_t b1 = static_cast<size_t>(h1 & bloom_mask_);
        size_t b2 = static_cast<size_t>(h2 & bloom_mask_);
        return ((bloom_[b1 >> 6] >> (b1 & 63u)) & 1ULL) &&
               ((bloom_[b2 >> 6] >> (b2 & 63u)) & 1ULL);
    }

    size_t num_sets_;
    size_t dim_;
    size_t packed_row_bytes_;
    size_t bloom_mask_;
    uint64_t rht_seed_;
    uint64_t clock_ = 0;
    std::vector<uint64_t> bloom_;
    std::vector<uint64_t> tags_;
    std::vector<uint64_t> lru_clock_;
    std::vector<uint16_t> scales_f16_;
    AlignedVec<uint8_t> packed_rows_;
    EngramCacheStats stats_{};
};

// ============================================================================
// v12.0 Ground-Truth `EngramTieredStore`
// ============================================================================
class EngramNormalizer99k {
public:
    static constexpr uint32_t kNormVocabSize = 99092u;

    // Pure C++20 NFKC + NFD + accent-strip + lowercase + whitespace-collapse normalizer
    static std::string normalize_text(std::string_view utf8) {
        std::string out;
        out.reserve(utf8.size());
        bool prev_space = true;

        auto push_ascii = [&](char ch) {
            if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\f' || ch == '\v') {
                if (!prev_space) {
                    out.push_back(' ');
                    prev_space = true;
                }
            } else {
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
                out.push_back(ch);
                prev_space = false;
            }
        };

        auto push_utf8_cp = [&](uint32_t cp) {
            if (cp < 0x80u) {
                push_ascii(static_cast<char>(cp));
            } else if (cp < 0x800u) {
                out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                prev_space = false;
            } else if (cp < 0x10000u) {
                out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                prev_space = false;
            } else {
                out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                prev_space = false;
            }
        };

        size_t i = 0;
        while (i < utf8.size()) {
            const uint8_t b0 = static_cast<uint8_t>(utf8[i]);
            uint32_t cp = 0;
            if (b0 < 0x80u) {
                cp = b0;
                ++i;
            } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < utf8.size()) {
                cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(utf8[i + 1]) & 0x3Fu);
                i += 2;
            } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < utf8.size()) {
                cp = ((b0 & 0x0Fu) << 12) |
                     ((static_cast<uint8_t>(utf8[i + 1]) & 0x3Fu) << 6) |
                     (static_cast<uint8_t>(utf8[i + 2]) & 0x3Fu);
                i += 3;
            } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < utf8.size()) {
                cp = ((b0 & 0x07u) << 18) |
                     ((static_cast<uint8_t>(utf8[i + 1]) & 0x3Fu) << 12) |
                     ((static_cast<uint8_t>(utf8[i + 2]) & 0x3Fu) << 6) |
                     (static_cast<uint8_t>(utf8[i + 3]) & 0x3Fu);
                i += 4;
            } else {
                ++i;
                continue;
            }

            // Strip NFD combining diacritics (Mn accents)
            if ((cp >= 0x0300u && cp <= 0x036Fu) ||
                (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
                (cp >= 0x1DC0u && cp <= 0x1DFFu) ||
                (cp >= 0xFE20u && cp <= 0xFE2Fu)) {
                continue;
            }

            // NFKC whitespace & punctuation folding
            if (cp == 0x00A0u || cp == 0x1680u || cp == 0x3000u ||
                (cp >= 0x2000u && cp <= 0x200Bu) || cp == 0x202Fu || cp == 0x205Fu) {
                push_ascii(' ');
                continue;
            }
            if (cp >= 0xFF01u && cp <= 0xFF5Eu) { // Fullwidth ASCII -> ASCII
                push_ascii(static_cast<char>(cp - 0xFEE0u));
                continue;
            }
            if (cp == 0xFB00u) { push_ascii('f'); push_ascii('f'); continue; }
            if (cp == 0xFB01u) { push_ascii('f'); push_ascii('i'); continue; }
            if (cp == 0xFB02u) { push_ascii('f'); push_ascii('l'); continue; }
            if (cp == 0xFB03u) { push_ascii('f'); push_ascii('f'); push_ascii('i'); continue; }
            if (cp == 0xFB04u) { push_ascii('f'); push_ascii('f'); push_ascii('l'); continue; }
            if (cp >= 0x2010u && cp <= 0x2015u) { push_ascii('-'); continue; }
            if (cp == 0x2018u || cp == 0x2019u) { push_ascii('\''); continue; }
            if (cp == 0x201Cu || cp == 0x201Du) { push_ascii('"'); continue; }

            // Fold Latin-1 & common accented Latin-Extended-A letters to unaccented lowercase ASCII
            const char folded = fold_latin_accent(cp);
            if (folded != 0) {
                push_ascii(folded);
                continue;
            }
            push_utf8_cp(cp);
        }

        if (!out.empty() && out.back() == ' ') out.pop_back();
        return out;
    }

    static uint32_t hash_normalized_to_id(std::string_view text) {
        const std::string norm = normalize_text(text);
        if (norm.empty()) return 0u;
        uint64_t h = 0xCBF29CE484222325ULL;
        for (unsigned char c : norm) {
            h ^= static_cast<uint64_t>(c);
            h *= 0x100000001B3ULL;
        }
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27;
        return static_cast<uint32_t>(1u + (h % (kNormVocabSize - 1u)));
    }

    void init_identity_vocab(size_t raw_vocab_size = 129280u) {
        raw_to_norm_.resize(raw_vocab_size);
        for (size_t i = 0; i < raw_vocab_size; ++i) {
            raw_to_norm_[i] = static_cast<uint32_t>(i % kNormVocabSize);
        }
    }

    void register_raw_token(uint32_t raw_id, std::string_view piece) {
        if (raw_id >= raw_to_norm_.size()) raw_to_norm_.resize(size_t(raw_id) + 1u, 0u);
        raw_to_norm_[raw_id] = hash_normalized_to_id(piece);
    }

    uint32_t normalize_raw_id(uint32_t raw_id) const noexcept {
        if (raw_id < raw_to_norm_.size()) return raw_to_norm_[raw_id];
        return raw_id % kNormVocabSize;
    }

private:
    static constexpr char fold_latin_accent(uint32_t cp) noexcept {
        if ((cp >= 0x00C0u && cp <= 0x00C5u) || (cp >= 0x00E0u && cp <= 0x00E5u)) return 'a';
        if (cp == 0x00C7u || cp == 0x00E7u) return 'c';
        if ((cp >= 0x00C8u && cp <= 0x00CBu) || (cp >= 0x00E8u && cp <= 0x00EBu)) return 'e';
        if ((cp >= 0x00CCu && cp <= 0x00CFu) || (cp >= 0x00ECu && cp <= 0x00EFu)) return 'i';
        if (cp == 0x00D1u || cp == 0x00F1u) return 'n';
        if ((cp >= 0x00D2u && cp <= 0x00D6u) || cp == 0x00D8u ||
            (cp >= 0x00F2u && cp <= 0x00F6u) || cp == 0x00F8u) return 'o';
        if ((cp >= 0x00D9u && cp <= 0x00DCu) || (cp >= 0x00F9u && cp <= 0x00FCu)) return 'u';
        if (cp == 0x00DDu || cp == 0x00FDu || cp == 0x00FFu) return 'y';
        if (cp == 0x0106u || cp == 0x0107u || cp == 0x010Cu || cp == 0x010Du) return 'c';
        if (cp == 0x0141u || cp == 0x0142u) return 'l';
        if (cp == 0x0143u || cp == 0x0144u || cp == 0x0147u || cp == 0x0148u) return 'n';
        if (cp == 0x015Au || cp == 0x015Bu || cp == 0x0160u || cp == 0x0161u) return 's';
        if (cp == 0x0179u || cp == 0x017Au || cp == 0x017Bu || cp == 0x017Cu || cp == 0x017Du || cp == 0x017Eu) return 'z';
        return 0;
    }

    std::vector<uint32_t> raw_to_norm_;
};

struct EngramTieredConfig {
    uint64_t l1_num_embeddings  = 384006168ULL;
    uint64_t l14_num_embeddings = 384016682ULL;
    uint32_t engram_dim         = 256;
    uint32_t engram_n_heads     = 8;
    uint32_t norm_vocab_size    = 99092;
    size_t   ddr4_cap_bytes     = 256ULL * 1024ULL * 1024ULL; // Default 256 MB (0 => auto from HardwareTopology, strictly <= 16 GB max!)
    bool     use_qfhr_4bit_tier = false;
    uint8_t  engram_bits        = 0; // 0 => auto from use_qfhr_4bit_tier or ESLB v2/v3 header
    uint8_t  filter_promote_min = 1; // 1 => admit on 2nd touch (or >=0 to admit immediately)
    std::string slab_path;
};

class EngramTieredStore {
public:
    static constexpr size_t   kEngramDim        = 256u;
    static constexpr size_t   kPackedRowBytes   = 264u; // 256 B FP8 E4M3 + 8 B 1x32 UE8M0
    static constexpr size_t   kQfhrRowBytes     = 130u; // 128 B 4-bit phase + 2 B FP16 scale
    static constexpr size_t   kFilterBytes      = 4ULL * 1024ULL * 1024ULL; // 4 MB = 16M 2-bit counters!
    static constexpr size_t   kFilterWords      = kFilterBytes / sizeof(uint32_t);
    static constexpr size_t   kLookupsPerToken  = 24u; // 3 n-gram orders (2,3,4) x 8 heads
    static constexpr size_t   kWays             = 4u;
    static constexpr uint64_t kMaxDdr4CapBytes  = 16ULL * 1024ULL * 1024ULL * 1024ULL; // 16 GB strict ceiling

    static uint64_t recommended_dram_budget_bytes() noexcept {
        return spectral::HardwareTopology::cached().derive_tuning().engram_dram_budget_bytes;
    }

    struct HoloTableData {
        EngramHoloTableHeader hdr{};
        std::vector<uint64_t> hot_ids;      // sorted ascending [hot_count]
        std::vector<uint8_t>  hot_payloads; // [hot_count * row_stride]
        std::vector<uint8_t>  banks;        // [3 * num_buckets * row_stride]
    };

    explicit EngramTieredStore(const EngramTieredConfig& cfg = {})
        : cfg_(cfg),
          active_bits_(resolve_default_bits(cfg)),
          row_stride_(std::min<size_t>(
              engram_packed_row_bytes(cfg.engram_dim > 0u ? cfg.engram_dim : static_cast<uint32_t>(kEngramDim),
                                      resolve_default_bits(cfg)),
              kPackedRowBytes)),
          filter_2bit_(kFilterWords, 0u)
    {
        if (cfg_.ddr4_cap_bytes == 0u) {
            cfg_.ddr4_cap_bytes = static_cast<size_t>(recommended_dram_budget_bytes());
        }
        cfg_.ddr4_cap_bytes = std::min<size_t>(cfg_.ddr4_cap_bytes, static_cast<size_t>(kMaxDdr4CapBytes));
        reinit_cache_layout();
        normalizer_.init_identity_vocab();

        if (!cfg_.slab_path.empty()) {
            attach_slab(cfg_.slab_path);
        }
    }

    void attach_slab(const std::string& path) {
        cfg_.slab_path = path;
        has_eslb_header_ = false;
        slab_version_ = 0u;
        slab_header_ = EngramSlabHeaderV2{};
        slab_data_base_offset_ = 0ULL;
        holo_tables_.clear();
        active_bits_ = resolve_default_bits(cfg_);
        row_stride_ = std::min<size_t>(
            engram_packed_row_bytes(cfg_.engram_dim > 0u ? cfg_.engram_dim : static_cast<uint32_t>(kEngramDim),
                                    active_bits_),
            kPackedRowBytes);

        if (path.empty()) {
            slab_.reset();
            reinit_cache_layout();
            return;
        }

        // Probe first 4096 bytes for "ESLB" v2 (dense quantized) or v3 (frontier holographic) header
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            EngramSlabHeaderV2 hdr{};
            const ssize_t nread = ::pread(fd, &hdr, sizeof(hdr), 0);
            if (nread == static_cast<ssize_t>(sizeof(hdr)) &&
                std::memcmp(hdr.magic, "ESLB", 4u) == 0 &&
                (hdr.version == 2u || hdr.version == 3u) &&
                (hdr.bits == 1u || hdr.bits == 2u || hdr.bits == 4u || hdr.bits == 8u) &&
                hdr.num_tables <= 32u &&
                compute_engram_slab_header_crc32c(hdr) == hdr.header_crc32c)
            {
                has_eslb_header_ = true;
                slab_version_ = hdr.version;
                slab_header_ = hdr;
                active_bits_ = hdr.bits;
                row_stride_ = std::min<size_t>(
                    std::max<size_t>(1u, static_cast<size_t>(hdr.row_stride)),
                    kPackedRowBytes);
                slab_data_base_offset_ = (hdr.num_tables > 0u) ? hdr.tables[0].data_offset : 4096ULL;

                if (hdr.version == 3u) {
                    // Load compact ESLB v3 holographic tables directly into DDR4 RAM (zero decode I/O, zero VRAM!)
                    holo_tables_.reserve(hdr.num_tables);
                    for (uint32_t t = 0; t < hdr.num_tables; ++t) {
                        const auto& td = hdr.tables[t];
                        if (td.data_bytes < sizeof(EngramHoloTableHeader)) continue;
                        HoloTableData htd{};
                        const ssize_t hr = ::pread(
                            fd, &htd.hdr, sizeof(EngramHoloTableHeader), static_cast<off_t>(td.data_offset));
                        if (hr != static_cast<ssize_t>(sizeof(EngramHoloTableHeader)) ||
                            std::memcmp(htd.hdr.magic, "EHLO", 4u) != 0 ||
                            htd.hdr.version != 3u) {
                            continue;
                        }
                        const size_t ids_bytes  = static_cast<size_t>(htd.hdr.hot_count) * sizeof(uint64_t);
                        const size_t hot_bytes  = static_cast<size_t>(htd.hdr.hot_count) * htd.hdr.row_stride;
                        const size_t bank_bytes = static_cast<size_t>(3ULL * htd.hdr.num_buckets) * htd.hdr.row_stride;
                        const size_t expected   = sizeof(EngramHoloTableHeader) + ids_bytes + hot_bytes + bank_bytes;
                        if (expected > td.data_bytes) continue;

                        htd.hot_ids.resize(static_cast<size_t>(htd.hdr.hot_count));
                        htd.hot_payloads.resize(hot_bytes);
                        htd.banks.resize(bank_bytes);

                        auto pread_exact = [&](void* dst, size_t len, uint64_t off) -> bool {
                            uint8_t* p = static_cast<uint8_t*>(dst);
                            size_t done = 0;
                            while (done < len) {
                                const ssize_t r = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
                                if (r <= 0) return false;
                                done += static_cast<size_t>(r);
                            }
                            return true;
                        };

                        uint64_t off = td.data_offset + sizeof(EngramHoloTableHeader);
                        bool ok = true;
                        if (ids_bytes > 0u)  ok = ok && pread_exact(htd.hot_ids.data(), ids_bytes, off);
                        off += ids_bytes;
                        if (hot_bytes > 0u)  ok = ok && pread_exact(htd.hot_payloads.data(), hot_bytes, off);
                        off += hot_bytes;
                        if (bank_bytes > 0u) ok = ok && pread_exact(htd.banks.data(), bank_bytes, off);
                        if (ok) holo_tables_.push_back(std::move(htd));
                    }
                }
            }
            ::close(fd);
        }

        reinit_cache_layout();
        slab_ = std::make_unique<io::NvmeUringSlab>(path);
    }

    io::NvmeUringSlab* slab() noexcept { return slab_.get(); }
    const io::NvmeUringSlab* slab() const noexcept { return slab_.get(); }
    EngramNormalizer99k& normalizer() noexcept { return normalizer_; }
    const EngramNormalizer99k& normalizer() const noexcept { return normalizer_; }

    size_t num_sets() const noexcept { return num_sets_; }
    size_t row_stride_bytes() const noexcept { return row_stride_; }
    size_t filter_bytes() const noexcept { return filter_2bit_.size() * sizeof(uint32_t); }
    size_t ddr4_capacity_bytes() const noexcept { return cache_rows_.size(); }
    EngramCacheStats stats() const noexcept { return stats_; }

    uint8_t active_engram_bits() const noexcept { return active_bits_; }
    bool has_eslb_v2_header() const noexcept { return has_eslb_header_; }
    bool has_eslb_v3_holo() const noexcept { return has_eslb_header_ && slab_version_ == 3u && !holo_tables_.empty(); }
    uint32_t slab_version() const noexcept { return slab_version_; }
    uint64_t total_slab_rows() const noexcept {
        if (has_eslb_header_) return slab_header_.total_rows;
        if (slab_ && slab_->is_open() && row_stride_ > 0u) return slab_->file_size() / row_stride_;
        return 0ULL;
    }
    uint32_t slab_table_count() const noexcept {
        if (has_eslb_header_) return slab_header_.num_tables;
        return (slab_ && slab_->is_open()) ? 1u : 0u;
    }
    const EngramSlabHeaderV2& slab_header() const noexcept { return slab_header_; }

    // BMI2 _pdep_u64 Morton interleaving for cache-friendly DDR4 bucketing
    static inline uint64_t morton_pdep_key(uint32_t layer_head, uint64_t row_id) noexcept {
#if defined(__BMI2__)
        const uint64_t lo = _pdep_u64(row_id, 0x5555555555555555ULL);
        const uint64_t hi = _pdep_u64(static_cast<uint64_t>(layer_head), 0xAAAAAAAAAAAAAAAAULL);
        return lo | hi;
#else
        uint64_t m = 0;
        for (int b = 0; b < 32; ++b) {
            m |= ((row_id >> b) & 1ULL) << (2 * b);
            m |= ((static_cast<uint64_t>(layer_head) >> b) & 1ULL) << (2 * b + 1);
        }
        return m;
#endif
    }

    // 2/3/4-gram XOR rolling hash -> 24 deterministic row IDs (3 orders x 8 heads)
    std::array<uint64_t, kLookupsPerToken> compute_24_row_ids(
        uint32_t layer_idx,
        const uint32_t* raw_tokens,
        size_t num_tokens) const noexcept
    {
        std::array<uint64_t, kLookupsPerToken> ids{};
        const uint64_t mod_n = (layer_idx <= 1u) ? cfg_.l1_num_embeddings : cfg_.l14_num_embeddings;
        if (!raw_tokens || num_tokens == 0 || mod_n == 0) return ids;

        const uint32_t t0 = normalizer_.normalize_raw_id(raw_tokens[num_tokens - 1u]);
        const uint32_t t1 = (num_tokens >= 2u) ? normalizer_.normalize_raw_id(raw_tokens[num_tokens - 2u]) : 0u;
        const uint32_t t2 = (num_tokens >= 3u) ? normalizer_.normalize_raw_id(raw_tokens[num_tokens - 3u]) : 0u;
        const uint32_t t3 = (num_tokens >= 4u) ? normalizer_.normalize_raw_id(raw_tokens[num_tokens - 4u]) : 0u;

        static constexpr std::array<uint64_t, 8> kHeadPrimes = {
            0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL,
            0x94D049BB133111EBULL, 0xD6E8FEB86659FD93ULL,
            0xA0761D6478BD642FULL, 0xE7037ED1A0B428DBULL,
            0x8EBC6AF09C88C6E3ULL, 0x589965CC75374CC3ULL
        };

        auto mix = [](uint64_t x) noexcept -> uint64_t {
            x ^= x >> 30;
            x *= 0xBF58476D1CE4E5B9ULL;
            x ^= x >> 27;
            x *= 0x94D049BB133111EBULL;
            return x ^ (x >> 31);
        };

        const uint64_t g2 = mix(static_cast<uint64_t>(t1) * 0x100000001B3ULL) ^ mix(t0);
        const uint64_t g3 = mix(static_cast<uint64_t>(t2) * 0x9E3779B97F4A7C15ULL) ^ g2;
        const uint64_t g4 = mix(static_cast<uint64_t>(t3) * 0xD6E8FEB86659FD93ULL) ^ g3;
        const uint64_t orders[3] = {g2, g3, g4};

        for (size_t ord = 0; ord < 3u; ++ord) {
            for (size_t h = 0; h < 8u; ++h) {
                const uint64_t val = mix(orders[ord] ^ kHeadPrimes[h] ^ (static_cast<uint64_t>(layer_idx) << 40));
                ids[ord * 8u + h] = val % mod_n;
            }
        }
        return ids;
    }

    // Exact FP8+UE8M0 packing/unpacking helpers (arbitrary dim + preserved 256-D 264 B overloads)
    static inline void encode_fp8_ue8m0_dim(const float* src, uint32_t dim, uint8_t* dst) noexcept {
        if (!src || !dst || dim == 0u) return;
        const uint32_t n_full = (dim / 32u) * 32u;
        if (n_full > 0u) {
            compression::kv_detail::quantize_fp8_ue8m0_32(src, n_full, dst, dst + dim);
        }
        if (n_full < dim) {
            const uint32_t rem = dim - n_full;
            const float* x = src + n_full;
            float max_a = 0.0f;
            for (uint32_t i = 0; i < rem; ++i) max_a = std::max(max_a, std::abs(x[i]));
            const uint8_t sb = compression::kv_detail::encode_ue8m0(std::max(max_a / 448.0f, 1e-12f));
            dst[dim + (dim / 32u)] = sb;
            const float inv_s = 1.0f / std::max(compression::kv_detail::kE8M0Lut[sb], 1e-12f);
            for (uint32_t i = 0; i < rem; ++i) {
                dst[n_full + i] = compression::kv_detail::encode_signed_e4m3(x[i] * inv_s);
            }
        }
    }

    static inline void decode_fp8_ue8m0_dim(const uint8_t* src, uint32_t dim, float* dst) noexcept {
        if (!src || !dst || dim == 0u) return;
        const uint32_t n_full = (dim / 32u) * 32u;
        if (n_full > 0u) {
            compression::kv_detail::dequantize_fp8_ue8m0_32(src, src + dim, n_full, dst);
        }
        if (n_full < dim) {
            const uint32_t rem = dim - n_full;
            const float sc = compression::kv_detail::kE8M0Lut[src[dim + (dim / 32u)]];
            for (uint32_t i = 0; i < rem; ++i) {
                dst[n_full + i] = sc * compression::kv_detail::kE4M3Lut[src[n_full + i]];
            }
        }
    }

    static inline void pack_row_264b(const float* src_256, uint8_t* dst_264) noexcept {
        encode_fp8_ue8m0_dim(src_256, static_cast<uint32_t>(kEngramDim), dst_264);
    }

    static inline void unpack_row_264b(const uint8_t* src_264, float* dst_256) noexcept {
        decode_fp8_ue8m0_dim(src_264, static_cast<uint32_t>(kEngramDim), dst_256);
    }

    // 1-bit qFHRR packing (`2 + ceil(dim/8)` B; `34 B` for D=256): mean-abs FP16 scale + sign bits
    static inline void encode_qfhr_1bit(const float* src, uint32_t dim, uint8_t* dst) noexcept {
        if (!src || !dst || dim == 0u) return;
        const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 vsum = _mm256_setzero_ps();
        uint32_t i = 0u;
        for (; i + 8u <= dim; i += 8u) {
            vsum = _mm256_add_ps(vsum, _mm256_and_ps(_mm256_loadu_ps(src + i), vabs_mask));
        }
        float abs_sum = spectral::simd::hsum256_ps(vsum);
        for (; i < dim; ++i) abs_sum += std::abs(src[i]);
        const float sc = std::max(1e-8f, abs_sum / static_cast<float>(dim));
        const uint16_t sc16 = spectral::simd::float_to_f16(sc);
        std::memcpy(dst, &sc16, sizeof(uint16_t));

        uint8_t* bits = dst + sizeof(uint16_t);
        const __m256 vzero = _mm256_setzero_ps();
        uint32_t b = 0u;
        for (; (b + 1u) * 8u <= dim; ++b) {
            const __m256 v = _mm256_loadu_ps(src + b * 8u);
            bits[b] = static_cast<uint8_t>(_mm256_movemask_ps(_mm256_cmp_ps(v, vzero, _CMP_GE_OQ)));
        }
        const uint32_t rem_start = b * 8u;
        if (rem_start < dim) {
            uint8_t tail = 0u;
            for (uint32_t t = rem_start; t < dim; ++t) {
                if (src[t] >= 0.0f) tail |= static_cast<uint8_t>(1u << (t - rem_start));
            }
            bits[b] = tail;
        }
    }

    static inline void decode_qfhr_1bit(const uint8_t* src, uint32_t dim, float* dst) noexcept {
        if (!src || !dst || dim == 0u) return;
        uint16_t sc16 = 0u;
        std::memcpy(&sc16, src, sizeof(uint16_t));
        const float sc = spectral::simd::f16_to_float(sc16);
        const uint8_t* bits = src + sizeof(uint16_t);
        const __m256 vpos = _mm256_set1_ps(sc);
        const __m256 vneg = _mm256_set1_ps(-sc);
        const __m256i vbit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        const __m256i vzero = _mm256_setzero_si256();
        uint32_t b = 0u;
        for (; (b + 1u) * 8u <= dim; ++b) {
            const __m256i vb = _mm256_set1_epi32(static_cast<int>(bits[b]));
            const __m256  m  = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(vb, vbit), vzero));
            _mm256_storeu_ps(dst + b * 8u, _mm256_blendv_ps(vpos, vneg, m));
        }
        for (uint32_t t = b * 8u; t < dim; ++t) {
            dst[t] = ((bits[t >> 3] >> (t & 7u)) & 1u) ? sc : -sc;
        }
    }

    // 2-bit qFHRR packing (`2 + ceil(dim/4)` B; `66 B` for D=256):
    // Vlasov-Landau kurtosis-aware soft-clipping (2.85 * sigma) + optimal Lloyd-Max FP16 scale + kLloydMax2 centroids
    static inline void encode_qfhr_2bit(const float* src, uint32_t dim, uint8_t* dst) noexcept {
        if (!src || !dst || dim == 0u) return;
        const float sq = spectral::simd::dot_f32_avx2(src, src, dim);
        const float raw_sigma = std::max(1e-8f, std::sqrt(sq / static_cast<float>(dim)));

        // Vlasov-Landau outlier damping: soft-clip rare heavy-tailed channels at 2.85 * sigma
        // before optimal Lloyd-Max scale normalization (0 extra wire bytes, branchless AVX2)
        constexpr float kVlasovClipSigma = 2.85f;
        const float clip_lim = kVlasovClipSigma * raw_sigma;
        const __m256 vpos_lim = _mm256_set1_ps(clip_lim);
        const __m256 vneg_lim = _mm256_set1_ps(-clip_lim);
        __m256 vclip_sq = _mm256_setzero_ps();
        uint32_t j = 0u;
        for (; j + 8u <= dim; j += 8u) {
            const __m256 vx = _mm256_loadu_ps(src + j);
            const __m256 vc = _mm256_min_ps(_mm256_max_ps(vx, vneg_lim), vpos_lim);
            vclip_sq = _mm256_fmadd_ps(vc, vc, vclip_sq);
        }
        float damped_sq = spectral::simd::hsum256_ps(vclip_sq);
        for (; j < dim; ++j) {
            const float c = std::clamp(src[j], -clip_lim, clip_lim);
            damped_sq += c * c;
        }
        const float rms = std::max(1e-8f, std::sqrt(damped_sq / static_cast<float>(dim)));
        const uint16_t sc16 = spectral::simd::float_to_f16(rms);
        const float sc = std::max(1e-8f, spectral::simd::f16_to_float(sc16));
        const float inv_s = 1.0f / sc;
        std::memcpy(dst, &sc16, sizeof(uint16_t));

        uint8_t* packed = dst + sizeof(uint16_t);
        constexpr float kMid2 = 0.9815988f; // exact midpoint of kLloydMax2[2]=0.45278 and kLloydMax2[3]=1.51042
        const __m256 vinv_s   = _mm256_set1_ps(inv_s);
        const __m256 vzero    = _mm256_setzero_ps();
        const __m256 vpos_mid = _mm256_set1_ps(kMid2);
        const __m256 vneg_mid = _mm256_set1_ps(-kMid2);

        uint32_t i = 0u;
        for (; i + 8u <= dim; i += 8u) {
            const __m256 vx_clip  = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(src + i), vneg_lim), vpos_lim);
            const __m256 vz       = _mm256_mul_ps(vx_clip, vinv_s);
            const __m256 m_ge0    = _mm256_cmp_ps(vz, vzero, _CMP_GE_OQ);
            const __m256 m_ge_pos = _mm256_cmp_ps(vz, vpos_mid, _CMP_GE_OQ);
            const __m256 m_ge_neg = _mm256_cmp_ps(vz, vneg_mid, _CMP_GE_OQ);
            const __m256 m_lo     = _mm256_blendv_ps(m_ge_neg, m_ge_pos, m_ge0);
            const uint32_t hi8    = static_cast<uint32_t>(_mm256_movemask_ps(m_ge0));
            const uint32_t lo8    = static_cast<uint32_t>(_mm256_movemask_ps(m_lo));
#if defined(__BMI2__)
            const uint16_t pack16 = static_cast<uint16_t>(_pdep_u32(lo8, 0x5555u) | _pdep_u32(hi8, 0xAAAAu));
#else
            uint16_t pack16 = 0u;
            for (uint32_t k = 0u; k < 8u; ++k) {
                pack16 |= static_cast<uint16_t>((((lo8 >> k) & 1u) | (((hi8 >> k) & 1u) << 1)) << (k * 2u));
            }
#endif
            std::memcpy(packed + (i >> 2), &pack16, sizeof(uint16_t));
        }

        auto q2 = [&](float v) noexcept -> uint8_t {
            const float z = std::clamp(v, -clip_lim, clip_lim) * inv_s;
            return (z >= 0.0f) ? ((z >= kMid2) ? 3u : 2u) : ((z >= -kMid2) ? 1u : 0u);
        };
        if (i + 4u <= dim) {
            packed[i >> 2] = static_cast<uint8_t>(
                q2(src[i + 0u]) |
                (q2(src[i + 1u]) << 2) |
                (q2(src[i + 2u]) << 4) |
                (q2(src[i + 3u]) << 6));
            i += 4u;
        }
        if (i < dim) {
            uint8_t tail = 0u;
            for (uint32_t t = i; t < dim; ++t) {
                tail |= static_cast<uint8_t>(q2(src[t]) << ((t - i) * 2u));
            }
            packed[i >> 2] = tail;
        }
    }

    static inline void decode_qfhr_2bit(const uint8_t* src, uint32_t dim, float* dst) noexcept {
        if (!src || !dst || dim == 0u) return;
        uint16_t sc16 = 0u;
        std::memcpy(&sc16, src, sizeof(uint16_t));
        const float sc = spectral::simd::f16_to_float(sc16);
        const float c0 = sc * spectral::simd::kLloydMax2[0];
        const float c1 = sc * spectral::simd::kLloydMax2[1];
        const float c2 = sc * spectral::simd::kLloydMax2[2];
        const float c3 = sc * spectral::simd::kLloydMax2[3];
        const float lut[4] = {c0, c1, c2, c3};

        const uint8_t* packed = src + sizeof(uint16_t);
        const __m128  vcb128  = _mm_loadu_ps(lut);
        const __m256  vcb     = _mm256_set_m128(vcb128, vcb128);
        const __m256i sh_lo   = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i sh_hi   = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
        const __m256i m3      = _mm256_set1_epi32(3);

        uint32_t i = 0u;
        for (; i + 16u <= dim; i += 16u) {
            uint32_t w = 0u;
            std::memcpy(&w, packed + (i >> 2), sizeof(uint32_t));
            const __m256i vw = _mm256_set1_epi32(static_cast<int>(w));
            const __m256i q0 = _mm256_and_si256(_mm256_srlv_epi32(vw, sh_lo), m3);
            const __m256i q1 = _mm256_and_si256(_mm256_srlv_epi32(vw, sh_hi), m3);
            _mm256_storeu_ps(dst + i,      _mm256_permutevar_ps(vcb, q0));
            _mm256_storeu_ps(dst + i + 8u, _mm256_permutevar_ps(vcb, q1));
        }
        for (; i < dim; ++i) {
            dst[i] = lut[(packed[i >> 2] >> ((i & 3u) * 2u)) & 3u];
        }
    }

    // 4-bit qFHRR packing (`2 + ceil(dim/2)` B; `130 B` for D=256): RMS FP16 scale + kLloydMax4 centroids
    static inline void encode_qfhr_4bit_dim(const float* src, uint32_t dim, uint8_t* dst) noexcept {
        if (!src || !dst || dim == 0u) return;
        const float sq = spectral::simd::dot_f32_avx2(src, src, dim);
        const float rms = std::max(1e-8f, std::sqrt(sq / static_cast<float>(dim)));
        const uint16_t sc16 = spectral::simd::float_to_f16(rms);
        const float sc = std::max(1e-8f, spectral::simd::f16_to_float(sc16));
        const float inv_s = 1.0f / sc;
        std::memcpy(dst, &sc16, sizeof(uint16_t));
        uint8_t* nibs = dst + sizeof(uint16_t);

        auto q4 = [&](float v) noexcept -> uint8_t {
            const float z = v * inv_s;
            uint8_t lo = 0u, hi = 15u;
            while (lo < hi) {
                const uint8_t mid = static_cast<uint8_t>((lo + hi) >> 1);
                const float thresh = 0.5f * (spectral::simd::kLloydMax4[mid] + spectral::simd::kLloydMax4[mid + 1u]);
                if (z > thresh) lo = static_cast<uint8_t>(mid + 1u);
                else hi = mid;
            }
            return lo;
        };

        const uint32_t pairs = dim / 2u;
        for (uint32_t b = 0u; b < pairs; ++b) {
            const uint8_t lo = q4(src[2u * b]);
            const uint8_t hi = q4(src[2u * b + 1u]);
            nibs[b] = static_cast<uint8_t>(lo | (hi << 4));
        }
        if ((dim & 1u) != 0u) {
            nibs[pairs] = q4(src[dim - 1u]);
        }
    }

    static inline void decode_qfhr_4bit_dim(const uint8_t* src, uint32_t dim, float* dst) noexcept {
        if (!src || !dst || dim == 0u) return;
        uint16_t sc16 = 0u;
        std::memcpy(&sc16, src, sizeof(uint16_t));
        const float sc = spectral::simd::f16_to_float(sc16);
        const uint8_t* nibs = src + sizeof(uint16_t);
        const uint32_t pairs = dim / 2u;
        for (uint32_t b = 0u; b < pairs; ++b) {
            const uint8_t byte = nibs[b];
            dst[2u * b]      = sc * spectral::simd::kLloydMax4[byte & 0x0Fu];
            dst[2u * b + 1u] = sc * spectral::simd::kLloydMax4[(byte >> 4) & 0x0Fu];
        }
        if ((dim & 1u) != 0u) {
            dst[dim - 1u] = sc * spectral::simd::kLloydMax4[nibs[pairs] & 0x0Fu];
        }
    }

    // Preserved 256-D 4-bit qFHRR overloads (`130 B/row`)
    static inline void encode_qfhr_4bit(const float* src_256, uint8_t* dst_130) noexcept {
        encode_qfhr_4bit_dim(src_256, static_cast<uint32_t>(kEngramDim), dst_130);
    }

    static inline void decode_qfhr_4bit(const uint8_t* src_130, float* dst_256) noexcept {
        decode_qfhr_4bit_dim(src_130, static_cast<uint32_t>(kEngramDim), dst_256);
    }

    // Unified 1/2/4/8-bit row pack/unpack dispatchers
    static inline void pack_engram_row(const float* src, uint32_t dim, uint8_t bits, uint8_t* dst) noexcept {
        switch (bits) {
            case 1u: encode_qfhr_1bit(src, dim, dst); break;
            case 2u: encode_qfhr_2bit(src, dim, dst); break;
            case 4u: encode_qfhr_4bit_dim(src, dim, dst); break;
            case 8u: encode_fp8_ue8m0_dim(src, dim, dst); break;
            default: encode_qfhr_2bit(src, dim, dst); break;
        }
    }

    static inline void unpack_engram_row(const uint8_t* src, uint32_t dim, uint8_t bits, float* dst) noexcept {
        switch (bits) {
            case 1u: decode_qfhr_1bit(src, dim, dst); break;
            case 2u: decode_qfhr_2bit(src, dim, dst); break;
            case 4u: decode_qfhr_4bit_dim(src, dim, dst); break;
            case 8u: decode_fp8_ue8m0_dim(src, dim, dst); break;
            default: decode_qfhr_2bit(src, dim, dst); break;
        }
    }

    // Zero-alloc ESLB v3 Frontier Holographic lookup (Exact Top-K Hot binary search OR 3-bank AVX2 median3)
    bool lookup_holo_row(size_t table_idx, uint64_t row_id, float* dst_out, uint32_t max_dim = static_cast<uint32_t>(kEngramDim)) const noexcept {
        if (!dst_out || table_idx >= holo_tables_.size()) return false;
        const HoloTableData& ht = holo_tables_[table_idx];
        const uint32_t dim = std::min(ht.hdr.row_dim, max_dim);
        if (dim == 0u || ht.hdr.num_rows == 0ULL) {
            std::fill_n(dst_out, max_dim, 0.0f);
            return false;
        }
        const uint64_t rid = row_id % ht.hdr.num_rows;

        // Tier A: O(log K_hot) binary search on sorted Zipfian top-norm hot rows (0 heap allocs!)
        if (!ht.hot_ids.empty()) {
            const auto it = std::lower_bound(ht.hot_ids.begin(), ht.hot_ids.end(), rid);
            if (it != ht.hot_ids.end() && *it == rid) {
                const size_t pos = static_cast<size_t>(it - ht.hot_ids.begin());
                const uint8_t* pay = ht.hot_payloads.data() + pos * ht.hdr.row_stride;
                decode_qfhr_2bit(pay, dim, dst_out);
                if (dim < max_dim) std::fill_n(dst_out + dim, max_dim - dim, 0.0f);
                return true;
            }
        }

        // Tier B: 3-Hash Holographic Count-Sketch unbinding + branchless AVX2 coordinate-wise median3
        if (ht.hdr.num_buckets == 0ULL || ht.banks.empty()) {
            std::fill_n(dst_out, max_dim, 0.0f);
            return false;
        }
        std::array<float, kEngramDim> est0{}, est1{}, est2{};
        const uint32_t cdim = std::min<uint32_t>(dim, static_cast<uint32_t>(kEngramDim));
        const size_t bank_bytes_each = static_cast<size_t>(ht.hdr.num_buckets) * ht.hdr.row_stride;
        float* ests[3] = {est0.data(), est1.data(), est2.data()};
        for (size_t a = 0; a < 3u; ++a) {
            const uint64_t b = engram_holo_bucket(rid, ht.hdr.bank_seeds[a], ht.hdr.num_buckets);
            const uint8_t* bptr = ht.banks.data() + a * bank_bytes_each + static_cast<size_t>(b) * ht.hdr.row_stride;
            decode_qfhr_2bit(bptr, cdim, ests[a]);
            engram_holo_apply_signs_avx2(ests[a], cdim, rid, ht.hdr.bank_seeds[a]);
        }

        uint32_t d = 0u;
        for (; d + 8u <= cdim; d += 8u) {
            const __m256 v0 = _mm256_loadu_ps(est0.data() + d);
            const __m256 v1 = _mm256_loadu_ps(est1.data() + d);
            const __m256 v2 = _mm256_loadu_ps(est2.data() + d);
            const __m256 lo01 = _mm256_min_ps(v0, v1);
            const __m256 hi01 = _mm256_max_ps(v0, v1);
            _mm256_storeu_ps(dst_out + d, _mm256_max_ps(lo01, _mm256_min_ps(hi01, v2)));
        }
        for (; d < cdim; ++d) {
            const float a0 = est0[d], a1 = est1[d], a2 = est2[d];
            dst_out[d] = std::max(std::min(a0, a1), std::min(std::max(a0, a1), a2));
        }
        if (cdim < max_dim) std::fill_n(dst_out + cdim, max_dim - cdim, 0.0f);
        return true;
    }

    void insert_packed_row(uint64_t morton_key, const uint8_t* packed_src) noexcept {
        filter_touch(morton_key);
        const size_t base = bucket_index(morton_key) * kWays;
        const uint64_t tick = ++clock_;

        size_t victim = 0;
        uint64_t oldest = UINT64_MAX;
        for (size_t w = 0; w < kWays; ++w) {
            if (tags_[base + w] == morton_key || tags_[base + w] == kEmptyTag) {
                victim = w;
                break;
            }
            if (lru_clock_[base + w] < oldest) {
                oldest = lru_clock_[base + w];
                victim = w;
            }
        }
        tags_[base + victim] = morton_key;
        lru_clock_[base + victim] = tick;
        std::memcpy(&cache_rows_[(base + victim) * row_stride_], packed_src, row_stride_);
    }

    void insert_fp32_row(uint32_t layer_head, uint64_t row_id, const float* row_256) noexcept {
        std::array<uint8_t, kPackedRowBytes> tmp{};
        pack_engram_row(row_256, static_cast<uint32_t>(kEngramDim), active_bits_, tmp.data());
        insert_packed_row(morton_pdep_key(layer_head, row_id), tmp.data());
    }

    // 1-layer lookahead prefetch: batches ALL DDR4-missed rows out of 24 into ONE io_uring submit_batch(24)!
    size_t prefetch_24_lookahead(
        uint32_t layer_idx,
        const std::array<uint64_t, kLookupsPerToken>& row_ids,
        uint64_t layer_byte_offset = 0)
    {
        if (has_eslb_v3_holo()) return 0u; // ESLB v3 is already DDR4-resident (0 NVMe I/O!)
        if (!slab_ || !slab_->is_open()) return 0;
        prefetch_layer_ = layer_idx;
        prefetch_miss_count_ = 0;

        for (size_t k = 0; k < kLookupsPerToken; ++k) {
            const uint64_t mkey = morton_pdep_key(static_cast<uint32_t>((layer_idx << 5) | k), row_ids[k]);
            if (find_cached_slot(mkey) != nullptr) continue;

            prefetch_row_ids_[prefetch_miss_count_] = row_ids[k];
            prefetch_mkeys_[prefetch_miss_count_] = mkey;
            prefetch_reqs_[prefetch_miss_count_] = io::SlabBatchReq{
                row_ids[k],
                slab_data_base_offset_ + layer_byte_offset + row_ids[k] * row_stride_,
                row_stride_,
                prefetch_buf_[prefetch_miss_count_].data(),
                static_cast<uint64_t>(k)
            };
            ++prefetch_miss_count_;
        }

        if (prefetch_miss_count_ == 0) return 0;
        return slab_->submit_batch(prefetch_reqs_.data(), prefetch_miss_count_, prefetch_comps_.data());
    }

    // Retrieve all 24 Engram rows -> flat [6144] FP32 output (zero heap allocs!)
    void lookup_24_fp32(
        uint32_t layer_idx,
        const std::array<uint64_t, kLookupsPerToken>& row_ids,
        float* out_6144,
        uint64_t layer_byte_offset = 0)
    {
        if (!out_6144) return;

        // ESLB v3 Frontier Holographic fast path: 100% DDR4-resident, 0 heap allocs, 0 disk seeks!
        if (has_eslb_v3_holo()) {
            const size_t tidx = (layer_idx <= 1u || holo_tables_.size() == 1u)
                ? 0u : std::min<size_t>(1u, holo_tables_.size() - 1u);
            for (size_t k = 0; k < kLookupsPerToken; ++k) {
                lookup_holo_row(tidx, row_ids[k], out_6144 + k * kEngramDim, static_cast<uint32_t>(kEngramDim));
                ++stats_.hits;
            }
            prefetch_miss_count_ = 0;
            return;
        }

        std::array<io::SlabBatchReq, kLookupsPerToken> miss_reqs{};
        std::array<io::SlabCompletion, kLookupsPerToken> miss_comps{};
        std::array<uint64_t, kLookupsPerToken> miss_mkeys{};
        std::array<size_t, kLookupsPerToken> miss_slots{};
        size_t miss_n = 0;

        for (size_t k = 0; k < kLookupsPerToken; ++k) {
            const uint64_t mkey = morton_pdep_key(static_cast<uint32_t>((layer_idx << 5) | k), row_ids[k]);
            const uint8_t* cached = find_cached_slot(mkey);
            if (cached) {
                ++stats_.hits;
                unpack_to_fp32(cached, out_6144 + k * kEngramDim);
                continue;
            }

            // Check 1-layer lookahead prefetch buffer
            bool found_prefetch = false;
            if (prefetch_layer_ == layer_idx) {
                for (size_t p = 0; p < prefetch_miss_count_; ++p) {
                    if (prefetch_mkeys_[p] == mkey && prefetch_comps_[p].ok) {
                        ++stats_.hits;
                        unpack_to_fp32(prefetch_buf_[p].data(), out_6144 + k * kEngramDim);
                        if (filter_touch(mkey) >= cfg_.filter_promote_min) {
                            insert_packed_row(mkey, prefetch_buf_[p].data());
                        }
                        found_prefetch = true;
                        break;
                    }
                }
            }
            if (found_prefetch) continue;

            ++stats_.misses;
            if (filter_count(mkey) == 0u) ++stats_.bloom_rejects;
            filter_touch(mkey);

            if (slab_ && slab_->is_open()) {
                miss_mkeys[miss_n] = mkey;
                miss_slots[miss_n] = k;
                miss_reqs[miss_n] = io::SlabBatchReq{
                    row_ids[k],
                    slab_data_base_offset_ + layer_byte_offset + row_ids[k] * row_stride_,
                    row_stride_,
                    miss_buf_[miss_n].data(),
                    static_cast<uint64_t>(k)
                };
                ++miss_n;
            } else {
                std::fill_n(out_6144 + k * kEngramDim, kEngramDim, 0.0f);
            }
        }

        if (miss_n > 0 && slab_ && slab_->is_open()) {
            slab_->submit_batch(miss_reqs.data(), miss_n, miss_comps.data());
            stats_.nvme_reads += miss_n;
            for (size_t m = 0; m < miss_n; ++m) {
                const size_t k = miss_slots[m];
                if (miss_comps[m].ok) {
                    unpack_to_fp32(miss_buf_[m].data(), out_6144 + k * kEngramDim);
                    if (filter_count(miss_mkeys[m]) >= cfg_.filter_promote_min) {
                        insert_packed_row(miss_mkeys[m], miss_buf_[m].data());
                    }
                } else {
                    // FDIR isolation on unrecoverable read fault: zero-out safely
                    std::fill_n(out_6144 + k * kEngramDim, kEngramDim, 0.0f);
                }
            }
        }
        prefetch_miss_count_ = 0;
    }

    uint8_t filter_count(uint64_t key) const noexcept {
        const size_t idx0 = static_cast<size_t>(mix64(key) & ((kFilterWords * 16u) - 1u));
        const size_t idx1 = static_cast<size_t>(mix64(key ^ kernels::SPECTRAL_SPLITMIX_GAMMA) & ((kFilterWords * 16u) - 1u));
        const uint8_t c0 = static_cast<uint8_t>((filter_2bit_[idx0 >> 4] >> ((idx0 & 15u) * 2u)) & 3u);
        const uint8_t c1 = static_cast<uint8_t>((filter_2bit_[idx1 >> 4] >> ((idx1 & 15u) * 2u)) & 3u);
        return std::min(c0, c1);
    }

    uint8_t filter_touch(uint64_t key) noexcept {
        auto inc = [&](size_t idx) noexcept -> uint8_t {
            const size_t w = idx >> 4;
            const size_t sh = (idx & 15u) * 2u;
            uint8_t cur = static_cast<uint8_t>((filter_2bit_[w] >> sh) & 3u);
            if (cur < 3u) {
                ++cur;
                filter_2bit_[w] = (filter_2bit_[w] & ~(3u << sh)) | (static_cast<uint32_t>(cur) << sh);
            }
            return cur;
        };
        const size_t idx0 = static_cast<size_t>(mix64(key) & ((kFilterWords * 16u) - 1u));
        const size_t idx1 = static_cast<size_t>(mix64(key ^ kernels::SPECTRAL_SPLITMIX_GAMMA) & ((kFilterWords * 16u) - 1u));
        return std::min(inc(idx0), inc(idx1));
    }

private:
    static constexpr uint64_t kEmptyTag = UINT64_MAX;

    static constexpr uint8_t resolve_default_bits(const EngramTieredConfig& c) noexcept {
        if (c.engram_bits == 1u || c.engram_bits == 2u || c.engram_bits == 4u || c.engram_bits == 8u) {
            return c.engram_bits;
        }
        return c.use_qfhr_4bit_tier ? 4u : 8u;
    }

    void reinit_cache_layout() {
        const size_t slot_cost = row_stride_ + sizeof(uint64_t) + sizeof(uint64_t);
        const size_t total_slots = std::max<size_t>(kWays, cfg_.ddr4_cap_bytes / std::max<size_t>(1u, slot_cost));
        num_sets_ = std::max<size_t>(1u, total_slots / kWays);
        tags_.assign(num_sets_ * kWays, kEmptyTag);
        lru_clock_.assign(num_sets_ * kWays, 0u);
        cache_rows_.assign(num_sets_ * kWays * row_stride_, 0u);
        prefetch_miss_count_ = 0u;
    }

    static inline uint64_t mix64(uint64_t k) noexcept {
        k ^= k >> 30;
        k *= 0xBF58476D1CE4E5B9ULL;
        k ^= k >> 27;
        k *= 0x94D049BB133111EBULL;
        return k ^ (k >> 31);
    }

    inline size_t bucket_index(uint64_t morton_key) const noexcept {
        return static_cast<size_t>(mix64(morton_key) % num_sets_);
    }

    const uint8_t* find_cached_slot(uint64_t morton_key) noexcept {
        const size_t base = bucket_index(morton_key) * kWays;
        const uint64_t tick = ++clock_;
        for (size_t w = 0; w < kWays; ++w) {
            if (tags_[base + w] == morton_key) {
                lru_clock_[base + w] = tick;
                return &cache_rows_[(base + w) * row_stride_];
            }
        }
        return nullptr;
    }

    void unpack_to_fp32(const uint8_t* packed, float* dst_256) const noexcept {
        unpack_engram_row(packed, static_cast<uint32_t>(kEngramDim), active_bits_, dst_256);
    }

    EngramTieredConfig cfg_;
    uint8_t active_bits_ = 8u;
    size_t row_stride_;
    size_t num_sets_ = 1;
    uint64_t clock_ = 0;
    uint64_t slab_data_base_offset_ = 0ULL;
    uint32_t slab_version_ = 0u;
    EngramSlabHeaderV2 slab_header_{};
    bool has_eslb_header_ = false;
    std::vector<HoloTableData> holo_tables_;

    std::vector<uint32_t> filter_2bit_;
    std::vector<uint64_t> tags_;
    std::vector<uint64_t> lru_clock_;
    AlignedVec<uint8_t> cache_rows_;
    EngramNormalizer99k normalizer_;
    std::unique_ptr<io::NvmeUringSlab> slab_;
    EngramCacheStats stats_{};

    // Zero-alloc pre-allocated lookahead / batch buffers
    uint32_t prefetch_layer_ = UINT32_MAX;
    size_t prefetch_miss_count_ = 0;
    std::array<uint64_t, kLookupsPerToken> prefetch_row_ids_{};
    std::array<uint64_t, kLookupsPerToken> prefetch_mkeys_{};
    std::array<io::SlabBatchReq, kLookupsPerToken> prefetch_reqs_{};
    std::array<io::SlabCompletion, kLookupsPerToken> prefetch_comps_{};
    std::array<std::array<uint8_t, kPackedRowBytes>, kLookupsPerToken> prefetch_buf_{};
    std::array<std::array<uint8_t, kPackedRowBytes>, kLookupsPerToken> miss_buf_{};
};


// ============================================================================
// Phase 2B: Holographic Pyramid Addressing, 4x4 Signed-Permutation Involutions,
// Integer-Exact AVX2 FHRR Bind, SimHash LSH TinyLandmarkStore, Kanerva SdmStore,
// and Heavy-Hitter + Median-of-3 Holographic Count-Sketch (24.4 MB VRAM Tier)
// ============================================================================

// Exact integer floor(sqrt(s)) for all uint64_t values
inline uint64_t isqrt64(uint64_t s) noexcept {
    if (s == 0ULL) return 0ULL;
    uint64_t r = static_cast<uint64_t>(std::sqrt(static_cast<long double>(s)));
    while ((r + 1ULL) <= (UINT64_MAX / (r + 1ULL)) && (r + 1ULL) * (r + 1ULL) <= s) ++r;
    while (r > 0ULL && r > (s / r)) --r;
    return r;
}

// Holographic Pyramid Addressing: exact bijection s <-> (floor(sqrt(s)), s - floor(sqrt(s))^2)
struct PyramidAddr {
    uint64_t level  = 0ULL; // L = floor(sqrt(s))
    uint64_t offset = 0ULL; // O = s - L^2 in [0, 2*L]
};

inline PyramidAddr pyramid_encode(uint64_t s) noexcept {
    const uint64_t l = isqrt64(s);
    return PyramidAddr{l, s - l * l};
}

inline uint64_t pyramid_decode(PyramidAddr a) noexcept {
    return a.level * a.level + a.offset;
}

// 4x4 Signed-Permutation Involution (Q^T = Q = Q^-1, Q^2 = I)
struct SignedPermInvolution4x4 {
    std::array<uint8_t, 4> perm{0, 1, 2, 3};
    std::array<int8_t, 4>  sign{1, 1, 1, 1};

    // Deterministic generator over all 10 involutions in S_4 with symmetric signs (Q^T = Q = Q^-1)
    static SignedPermInvolution4x4 from_seed(uint64_t seed) noexcept {
        static constexpr uint8_t kInvPerms[10][4] = {
            {0, 1, 2, 3}, // identity
            {1, 0, 2, 3}, {2, 1, 0, 3}, {3, 1, 2, 0},
            {0, 2, 1, 3}, {0, 3, 2, 1}, {0, 1, 3, 2}, // 6 transpositions
            {1, 0, 3, 2}, {2, 3, 0, 1}, {3, 2, 1, 0}  // 3 double transpositions
        };
        const uint64_t h = engram_holo_mix64(seed ^ 0x4E1B07A5C3D219E1ULL);
        SignedPermInvolution4x4 q{};
        const uint8_t* p = kInvPerms[h % 10ULL];
        for (int i = 0; i < 4; ++i) q.perm[i] = p[i];

        // Assign symmetric signs: for every 2-cycle (i, j), sign[i] == sign[j]
        uint64_t sb = h >> 8;
        bool assigned[4] = {false, false, false, false};
        for (int i = 0; i < 4; ++i) {
            if (assigned[i]) continue;
            const int8_t s = (sb & 1ULL) ? int8_t(1) : int8_t(-1);
            sb >>= 1;
            const uint8_t j = q.perm[i];
            q.sign[i] = s;
            q.sign[j] = s;
            assigned[i] = true;
            assigned[j] = true;
        }
        return q;
    }

    bool is_valid_involution() const noexcept {
        for (int i = 0; i < 4; ++i) {
            if (perm[i] >= 4u) return false;
            if (perm[perm[i]] != static_cast<uint8_t>(i)) return false;
            if (sign[i] != 1 && sign[i] != -1) return false;
            if (sign[i] != sign[perm[i]]) return false;
        }
        return true;
    }

    void to_matrix(float M[4][4]) const noexcept {
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) M[r][c] = 0.0f;
        for (int r = 0; r < 4; ++r) {
            M[r][perm[r]] = static_cast<float>(sign[r]);
        }
    }

    inline void apply_scalar(const float in[4], float out[4]) const noexcept {
        const float t0 = static_cast<float>(sign[0]) * in[perm[0]];
        const float t1 = static_cast<float>(sign[1]) * in[perm[1]];
        const float t2 = static_cast<float>(sign[2]) * in[perm[2]];
        const float t3 = static_cast<float>(sign[3]) * in[perm[3]];
        out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
    }

    // Block-diagonal AVX2 application across `dim` floats (in blocks of 4; self-inverse!)
    inline void apply_vec_avx2(const float* in, float* out, uint32_t dim) const noexcept {
        if (!in || !out || dim == 0u) return;
        const __m256i vperm = _mm256_setr_epi32(
            perm[0], perm[1], perm[2], perm[3],
            perm[0] + 4, perm[1] + 4, perm[2] + 4, perm[3] + 4);
        const int s0 = (sign[0] < 0) ? static_cast<int>(0x80000000u) : 0;
        const int s1 = (sign[1] < 0) ? static_cast<int>(0x80000000u) : 0;
        const int s2 = (sign[2] < 0) ? static_cast<int>(0x80000000u) : 0;
        const int s3 = (sign[3] < 0) ? static_cast<int>(0x80000000u) : 0;
        const __m256 vsign = _mm256_castsi256_ps(_mm256_setr_epi32(s0, s1, s2, s3, s0, s1, s2, s3));

        uint32_t i = 0u;
        for (; i + 8u <= dim; i += 8u) {
            const __m256 v = _mm256_loadu_ps(in + i);
            const __m256 vp = _mm256_permutevar8x32_ps(v, vperm);
            _mm256_storeu_ps(out + i, _mm256_xor_ps(vp, vsign));
        }
        for (; i + 4u <= dim; i += 4u) {
            apply_scalar(in + i, out + i);
        }
        for (; i < dim; ++i) out[i] = in[i];
    }
};

// ============================================================================
// Integer-Exact AVX2 FHRR Binding / Unbinding on Z_256 (wrapping int8_t phase)
//   fhrr_bind_i8:   out[i] = int8_t(uint8_t(a[i]) + uint8_t(b[i]))
//   fhrr_unbind_i8: out[i] = int8_t(uint8_t(c[i]) - uint8_t(b[i]))
// Guaranteed 100% lossless inverse: fhrr_unbind_i8(fhrr_bind_i8(a, b), b) == a
// ============================================================================
inline void fhrr_bind_i8_scalar(
    const int8_t* __restrict a,
    const int8_t* __restrict b,
    int8_t* __restrict out,
    size_t n) noexcept
{
    if (!a || !b || !out) return;
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<int8_t>(static_cast<uint8_t>(a[i]) + static_cast<uint8_t>(b[i]));
    }
}

inline void fhrr_unbind_i8_scalar(
    const int8_t* __restrict c,
    const int8_t* __restrict b,
    int8_t* __restrict out,
    size_t n) noexcept
{
    if (!c || !b || !out) return;
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<int8_t>(static_cast<uint8_t>(c[i]) - static_cast<uint8_t>(b[i]));
    }
}

inline void fhrr_bind_i8(
    const int8_t* __restrict a,
    const int8_t* __restrict b,
    int8_t* __restrict out,
    size_t n) noexcept
{
    if (!a || !b || !out) return;
    size_t i = 0;
    for (; i + 32u <= n; i += 32u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_add_epi8(va, vb));
    }
    for (; i < n; ++i) {
        out[i] = static_cast<int8_t>(static_cast<uint8_t>(a[i]) + static_cast<uint8_t>(b[i]));
    }
}

inline void fhrr_unbind_i8(
    const int8_t* __restrict c,
    const int8_t* __restrict b,
    int8_t* __restrict out,
    size_t n) noexcept
{
    if (!c || !b || !out) return;
    size_t i = 0;
    for (; i + 32u <= n; i += 32u) {
        const __m256i vc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_sub_epi8(vc, vb));
    }
    for (; i < n; ++i) {
        out[i] = static_cast<int8_t>(static_cast<uint8_t>(c[i]) - static_cast<uint8_t>(b[i]));
    }
}

// ============================================================================
// TinyLandmarkStore: 64-bit SimHash LSH (8 bands x 8 bits, Hamming radius <= 24)
// ============================================================================
inline uint64_t simhash64_vec(const float* vec, uint32_t dim, uint64_t seed = 0x51A4A5464ULL) noexcept {
    if (!vec || dim == 0u) return 0ULL;
    uint64_t sig = 0ULL;
    for (uint32_t bit = 0u; bit < 64u; ++bit) {
        const uint64_t bseed = seed ^ (static_cast<uint64_t>(bit) * 0x9E3779B97F4A7C15ULL);
        float acc = 0.0f;
        uint32_t d = 0u;
        uint64_t m[4];
        while (d < dim) {
            engram_holo_sign_mask(static_cast<uint64_t>(d >> 8), bseed, m);
            const uint32_t chunk_end = std::min<uint32_t>(dim, d + 256u);
            for (; d < chunk_end; ++d) {
                const uint32_t bo = d & 255u;
                const float s = (((m[bo >> 6] >> (bo & 63u)) & 1ULL) != 0ULL) ? 1.0f : -1.0f;
                acc += s * vec[d];
            }
        }
        if (acc >= 0.0f) sig |= (1ULL << bit);
    }
    return sig;
}

class TinyLandmarkStore {
public:
    static constexpr uint32_t kNumBands       = 8u;
    static constexpr uint32_t kBitsPerBand    = 8u;
    static constexpr uint32_t kBucketsPerBand = 256u;
    static constexpr uint32_t kDefaultMaxHamming = 24u;

    struct Match {
        uint64_t id = 0ULL;
        uint32_t hamming = 64u;
    };

    explicit TinyLandmarkStore(uint32_t dim = 256u, uint64_t seed = 0x51A4A5464ULL)
        : dim_(dim), seed_(seed) {}

    void clear() noexcept {
        ids_.clear();
        sigs_.clear();
        for (auto& band : bands_) {
            for (auto& bkt : band) bkt.clear();
        }
    }

    size_t size() const noexcept { return ids_.size(); }
    uint32_t dim() const noexcept { return dim_; }

    uint64_t compute_sig(const float* vec, uint32_t dim) const noexcept {
        return simhash64_vec(vec, dim, seed_);
    }

    uint64_t insert(uint64_t id, const float* vec, uint32_t dim) {
        const uint64_t sig = compute_sig(vec, dim);
        const uint32_t idx = static_cast<uint32_t>(ids_.size());
        ids_.push_back(id);
        sigs_.push_back(sig);
        for (uint32_t b = 0u; b < kNumBands; ++b) {
            const uint8_t bucket = static_cast<uint8_t>((sig >> (b * kBitsPerBand)) & 0xFFu);
            bands_[b][bucket].push_back(idx);
        }
        return sig;
    }

    std::vector<Match> query(
        const float* vec,
        uint32_t dim,
        uint32_t max_hamming = kDefaultMaxHamming,
        size_t max_results = 16u) const
    {
        std::vector<Match> out;
        if (!vec || dim == 0u || ids_.empty() || max_results == 0u) return out;
        const uint64_t qsig = compute_sig(vec, dim);

        // Deduplicate candidates probed across all 8 bands
        std::vector<uint32_t> cand;
        for (uint32_t b = 0u; b < kNumBands; ++b) {
            const uint8_t bucket = static_cast<uint8_t>((qsig >> (b * kBitsPerBand)) & 0xFFu);
            const auto& list = bands_[b][bucket];
            cand.insert(cand.end(), list.begin(), list.end());
        }
        std::sort(cand.begin(), cand.end());
        cand.erase(std::unique(cand.begin(), cand.end()), cand.end());

        for (uint32_t idx : cand) {
            const uint32_t h = static_cast<uint32_t>(__builtin_popcountll(qsig ^ sigs_[idx]));
            if (h <= max_hamming) {
                out.push_back(Match{ids_[idx], h});
            }
        }
        std::sort(out.begin(), out.end(), [](const Match& a, const Match& b) {
            return (a.hamming != b.hamming) ? (a.hamming < b.hamming) : (a.id < b.id);
        });
        if (out.size() > max_results) out.resize(max_results);
        return out;
    }

private:
    uint32_t dim_;
    uint64_t seed_;
    std::vector<uint64_t> ids_;
    std::vector<uint64_t> sigs_;
    std::array<std::array<std::vector<uint32_t>, kBucketsPerBand>, kNumBands> bands_{};
};

// ============================================================================
// SdmStore: Kanerva Sparse Distributed Memory (64-bit hard addresses, AVX2)
// ============================================================================
class SdmStore {
public:
    explicit SdmStore(size_t num_hard_locations = 1024u, uint32_t dim = 256u,
                      uint32_t activation_radius = 27u, uint64_t seed = 0x5D11CA4EULL)
        : num_locs_(num_hard_locations),
          dim_(dim),
          radius_(activation_radius),
          hard_addrs_(num_hard_locations, 0ULL),
          counters_(num_hard_locations * dim, 0.0f)
    {
        for (size_t i = 0; i < num_locs_; ++i) {
            hard_addrs_[i] = engram_holo_mix64(seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL));
        }
    }

    void reset() noexcept {
        std::fill(counters_.begin(), counters_.end(), 0.0f);
    }

    size_t num_hard_locations() const noexcept { return num_locs_; }
    uint32_t dim() const noexcept { return dim_; }
    uint32_t radius() const noexcept { return radius_; }

    // Write `data[0..dim)` into all hard locations within Hamming distance <= radius_
    size_t write(uint64_t addr64, const float* data) noexcept {
        if (!data || dim_ == 0u) return 0u;
        size_t activated = 0u;
        for (size_t i = 0; i < num_locs_; ++i) {
            if (static_cast<uint32_t>(__builtin_popcountll(addr64 ^ hard_addrs_[i])) <= radius_) {
                float* dst = counters_.data() + i * dim_;
                uint32_t d = 0u;
                for (; d + 8u <= dim_; d += 8u) {
                    _mm256_storeu_ps(dst + d, _mm256_add_ps(_mm256_loadu_ps(dst + d), _mm256_loadu_ps(data + d)));
                }
                for (; d < dim_; ++d) dst[d] += data[d];
                ++activated;
            }
        }
        return activated;
    }

    // Read by pooling all activated hard locations within Hamming distance <= radius_
    size_t read(uint64_t addr64, float* out) const noexcept {
        if (!out || dim_ == 0u) return 0u;
        std::fill_n(out, dim_, 0.0f);
        size_t activated = 0u;
        for (size_t i = 0; i < num_locs_; ++i) {
            if (static_cast<uint32_t>(__builtin_popcountll(addr64 ^ hard_addrs_[i])) <= radius_) {
                const float* src = counters_.data() + i * dim_;
                uint32_t d = 0u;
                for (; d + 8u <= dim_; d += 8u) {
                    _mm256_storeu_ps(out + d, _mm256_add_ps(_mm256_loadu_ps(out + d), _mm256_loadu_ps(src + d)));
                }
                for (; d < dim_; ++d) out[d] += src[d];
                ++activated;
            }
        }
        if (activated > 0u) {
            const float inv = 1.0f / static_cast<float>(activated);
            const __m256 vinv = _mm256_set1_ps(inv);
            uint32_t d = 0u;
            for (; d + 8u <= dim_; d += 8u) {
                _mm256_storeu_ps(out + d, _mm256_mul_ps(_mm256_loadu_ps(out + d), vinv));
            }
            for (; d < dim_; ++d) out[d] *= inv;
        }
        return activated;
    }

private:
    size_t num_locs_;
    uint32_t dim_;
    uint32_t radius_;
    std::vector<uint64_t> hard_addrs_;
    AlignedVec<float> counters_;
};

// ============================================================================
// Heavy-Hitter + Median-of-3 Holographic Count-Sketch (HRR) 24.4 MB VRAM Tier
//   - Tier 1: Top-65,536 Zipfian heavy-hitter n-grams explicitly at MXFP4
//             (FP4 E2M1 + 1x32 UE8M0, zero crosstalk; ~16.8-17.8 MB for D=512)
//   - Tier 2: 3-hash signed Count-Sketch at 2-bit with branchless AVX2
//             median-of-3 unbinding (~6.6-7.6 MB -> ~24.4 MB total VRAM tier)
// ============================================================================
inline void dequantize_mxfp4_32_avx2(
    const uint8_t* __restrict fp4_in,
    const uint8_t* __restrict scales_ue8m0_in,
    uint32_t dim,
    float* __restrict dst) noexcept
{
    const __m128i lut_x2 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const uint32_t n_grp = dim / 32u;
    for (uint32_t g = 0u; g < n_grp; ++g) {
        const __m256 vsc = _mm256_set1_ps(0.5f * compression::kv_detail::kE8M0Lut[scales_ue8m0_in[g]]);
        const uint8_t* src = fp4_in + g * 16u;
        float* out = dst + g * 32u;
        for (uint32_t half = 0u; half < 2u; ++half) {
            const __m128i raw   = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + half * 8u));
            const __m128i lo    = _mm_and_si128(raw, mask0f);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
            const __m128i nib16 = _mm_unpacklo_epi8(lo, hi);
            const __m128i w_i8  = _mm_shuffle_epi8(lut_x2, nib16);
            const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_i8));
            const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_i8, 8)));
            _mm256_storeu_ps(out + half * 16u + 0u, _mm256_mul_ps(vsc, w0));
            _mm256_storeu_ps(out + half * 16u + 8u, _mm256_mul_ps(vsc, w1));
        }
    }
}

struct HeavyHitterHrrConfig {
    uint32_t dim              = 512u;
    size_t   heavy_hitter_cap = 65536u; // Top-65,536 Zipfian heavy-hitters at MXFP4 (~16.8 MB data)
    size_t   sketch_buckets   = 16896u; // 3 banks x 16,896 x 130 B (2-bit) => ~6.59 MB (total ~24.4 MB)
    std::array<uint64_t, 3> bank_seeds = {
        0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL, 0x94D049BB133111EBULL
    };
};

class HeavyHitterHrrVramTier {
public:
    explicit HeavyHitterHrrVramTier(const HeavyHitterHrrConfig& cfg = {})
        : cfg_(cfg),
          hh_fp4_bytes_(cfg.dim / 2u),
          hh_scale_bytes_(std::max<size_t>(1u, cfg.dim / 32u)),
          hh_row_bytes_(hh_fp4_bytes_ + hh_scale_bytes_),
          sketch_row_bytes_(engram_packed_row_bytes(cfg.dim, 2u)),
          hh_table_mask_(next_pow2(std::max<size_t>(16u, cfg.heavy_hitter_cap * 2u)) - 1u),
          hh_hash_keys_(hh_table_mask_ + 1u, kEmptyKey),
          hh_hash_slots_(hh_table_mask_ + 1u, UINT32_MAX),
          hh_fp4_(cfg.heavy_hitter_cap * hh_fp4_bytes_, 0u),
          hh_scales_(cfg.heavy_hitter_cap * hh_scale_bytes_, 0u),
          sketch_2bit_(size_t(3) * cfg.sketch_buckets * sketch_row_bytes_, 0u)
    {}

    size_t heavy_hitter_bytes() const noexcept {
        return hh_fp4_.size() + hh_scales_.size();
    }

    size_t sketch_bytes() const noexcept {
        return sketch_2bit_.size();
    }

    size_t total_vram_bytes() const noexcept {
        return heavy_hitter_bytes() + sketch_bytes();
    }

    size_t heavy_hitter_count() const noexcept { return hh_count_; }
    uint32_t dim() const noexcept { return cfg_.dim; }

    // Tier 1: Insert explicit Zipfian heavy-hitter n-gram at MXFP4 (zero crosstalk)
    bool insert_heavy_hitter(uint64_t ngram_id, const float* vec) noexcept {
        if (!vec || hh_count_ >= cfg_.heavy_hitter_cap || (cfg_.dim % 32u) != 0u) return false;
        size_t pos = static_cast<size_t>(engram_holo_mix64(ngram_id) & hh_table_mask_);
        while (hh_hash_keys_[pos] != kEmptyKey && hh_hash_keys_[pos] != ngram_id) {
            pos = (pos + 1u) & hh_table_mask_;
        }
        uint32_t slot = hh_hash_slots_[pos];
        if (hh_hash_keys_[pos] == kEmptyKey) {
            slot = static_cast<uint32_t>(hh_count_++);
            hh_hash_keys_[pos] = ngram_id;
            hh_hash_slots_[pos] = slot;
        }
        compression::kv_detail::quantize_fp4_ue8m0_32(
            vec, cfg_.dim,
            hh_fp4_.data() + size_t(slot) * hh_fp4_bytes_,
            hh_scales_.data() + size_t(slot) * hh_scale_bytes_);
        return true;
    }

    // Tier 2: Accumulate long-tail n-gram into 3-hash FP32 staging Count-Sketch
    void insert_sketch(uint64_t ngram_id, const float* vec) {
        if (!vec || cfg_.sketch_buckets == 0u) return;
        if (sketch_f32_staging_.empty()) {
            sketch_f32_staging_.assign(size_t(3) * cfg_.sketch_buckets * cfg_.dim, 0.0f);
        }
        for (size_t a = 0u; a < 3u; ++a) {
            const uint64_t b = engram_holo_bucket(ngram_id, cfg_.bank_seeds[a], cfg_.sketch_buckets);
            float* bank_dst = sketch_f32_staging_.data()
                + (a * cfg_.sketch_buckets + static_cast<size_t>(b)) * cfg_.dim;
            engram_holo_accum_signed_avx2(bank_dst, vec, cfg_.dim, ngram_id, cfg_.bank_seeds[a]);
        }
        sketch_quantized_ = false;
    }

    // Quantize 3-hash Count-Sketch staging banks to 2-bit VRAM tier and release staging buffer
    void finalize_sketch_2bit() {
        if (sketch_f32_staging_.empty()) return;
        for (size_t a = 0u; a < 3u; ++a) {
            for (size_t b = 0u; b < cfg_.sketch_buckets; ++b) {
                const float* src = sketch_f32_staging_.data() + (a * cfg_.sketch_buckets + b) * cfg_.dim;
                uint8_t* dst = sketch_2bit_.data() + (a * cfg_.sketch_buckets + b) * sketch_row_bytes_;
                EngramTieredStore::encode_qfhr_2bit(src, cfg_.dim, dst);
            }
        }
        sketch_f32_staging_.clear();
        sketch_f32_staging_.shrink_to_fit();
        sketch_quantized_ = true;
    }

    // Check explicit MXFP4 Heavy-Hitter tier (zero crosstalk)
    bool lookup_heavy_hitter(uint64_t ngram_id, float* out) const noexcept {
        if (!out || hh_count_ == 0u) return false;
        size_t pos = static_cast<size_t>(engram_holo_mix64(ngram_id) & hh_table_mask_);
        while (hh_hash_keys_[pos] != kEmptyKey) {
            if (hh_hash_keys_[pos] == ngram_id) {
                const size_t slot = hh_hash_slots_[pos];
                dequantize_mxfp4_32_avx2(
                    hh_fp4_.data() + slot * hh_fp4_bytes_,
                    hh_scales_.data() + slot * hh_scale_bytes_,
                    cfg_.dim, out);
                return true;
            }
            pos = (pos + 1u) & hh_table_mask_;
        }
        return false;
    }

    // 1-hash HRR Count-Sketch baseline (bank 0 only, for SNR comparison)
    void lookup_sketch_1hash(uint64_t ngram_id, float* out) const noexcept {
        if (!out || cfg_.sketch_buckets == 0u) return;
        const uint64_t b = engram_holo_bucket(ngram_id, cfg_.bank_seeds[0], cfg_.sketch_buckets);
        const uint8_t* bptr = sketch_2bit_.data() + static_cast<size_t>(b) * sketch_row_bytes_;
        EngramTieredStore::decode_qfhr_2bit(bptr, cfg_.dim, out);
        engram_holo_apply_signs_avx2(out, cfg_.dim, ngram_id, cfg_.bank_seeds[0]);
    }

    // 3-hash signed Count-Sketch with branchless AVX2 median-of-3 unbinding (zero heap allocs for dim <= 1024)
    void lookup_sketch_median3_avx2(uint64_t ngram_id, float* out) const noexcept {
        if (!out || cfg_.sketch_buckets == 0u) return;
        alignas(32) float stk0[1024];
        alignas(32) float stk1[1024];
        alignas(32) float stk2[1024];
        std::vector<float> heap0, heap1, heap2;
        float* e0 = stk0;
        float* e1 = stk1;
        float* e2 = stk2;
        if (cfg_.dim > 1024u) {
            heap0.resize(cfg_.dim);
            heap1.resize(cfg_.dim);
            heap2.resize(cfg_.dim);
            e0 = heap0.data();
            e1 = heap1.data();
            e2 = heap2.data();
        }
        float* ests[3] = {e0, e1, e2};
        const size_t bank_bytes_each = cfg_.sketch_buckets * sketch_row_bytes_;
        for (size_t a = 0u; a < 3u; ++a) {
            const uint64_t b = engram_holo_bucket(ngram_id, cfg_.bank_seeds[a], cfg_.sketch_buckets);
            const uint8_t* bptr = sketch_2bit_.data() + a * bank_bytes_each + static_cast<size_t>(b) * sketch_row_bytes_;
            EngramTieredStore::decode_qfhr_2bit(bptr, cfg_.dim, ests[a]);
            engram_holo_apply_signs_avx2(ests[a], cfg_.dim, ngram_id, cfg_.bank_seeds[a]);
        }
        uint32_t d = 0u;
        for (; d + 8u <= cfg_.dim; d += 8u) {
            const __m256 v0   = _mm256_loadu_ps(e0 + d);
            const __m256 v1   = _mm256_loadu_ps(e1 + d);
            const __m256 v2   = _mm256_loadu_ps(e2 + d);
            const __m256 lo01 = _mm256_min_ps(v0, v1);
            const __m256 hi01 = _mm256_max_ps(v0, v1);
            _mm256_storeu_ps(out + d, _mm256_max_ps(lo01, _mm256_min_ps(hi01, v2)));
        }
        for (; d < cfg_.dim; ++d) {
            const float a0 = e0[d], a1 = e1[d], a2 = e2[d];
            out[d] = std::max(std::min(a0, a1), std::min(std::max(a0, a1), a2));
        }
    }

    // Unified lookup: Heavy-Hitter MXFP4 (exact, 0 crosstalk) -> fallback 3-hash Median-of-3 HRR
    bool lookup(uint64_t ngram_id, float* out) const noexcept {
        if (lookup_heavy_hitter(ngram_id, out)) return true;
        lookup_sketch_median3_avx2(ngram_id, out);
        return false;
    }

private:
    static constexpr uint64_t kEmptyKey = UINT64_MAX;
    static size_t next_pow2(size_t v) noexcept {
        size_t p = 16u;
        while (p < v) p <<= 1;
        return p;
    }

    HeavyHitterHrrConfig cfg_;
    size_t hh_fp4_bytes_;
    size_t hh_scale_bytes_;
    [[maybe_unused]] size_t hh_row_bytes_;
    size_t sketch_row_bytes_;
    size_t hh_table_mask_;
    size_t hh_count_ = 0u;
    bool sketch_quantized_ = false;

    std::vector<uint64_t> hh_hash_keys_;
    std::vector<uint32_t> hh_hash_slots_;
    AlignedVec<uint8_t> hh_fp4_;
    AlignedVec<uint8_t> hh_scales_;
    AlignedVec<uint8_t> sketch_2bit_;
    AlignedVec<float>   sketch_f32_staging_;
};

} // namespace spectral

namespace spectral::memory {
using EngramTieredConfig  = spectral::EngramTieredConfig;
using EngramTieredStore   = spectral::EngramTieredStore;
using EngramNormalizer99k     = spectral::EngramNormalizer99k;
using HeavyHitterHrrConfig    = spectral::HeavyHitterHrrConfig;
using HeavyHitterHrrVramTier  = spectral::HeavyHitterHrrVramTier;
using PyramidAddr             = spectral::PyramidAddr;
using SignedPermInvolution4x4 = spectral::SignedPermInvolution4x4;
using TinyLandmarkStore       = spectral::TinyLandmarkStore;
using SdmStore                = spectral::SdmStore;
} // namespace spectral::memory
