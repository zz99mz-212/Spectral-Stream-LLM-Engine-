#pragma once
// Spectral-Stream-CPP Phase 6 (Sections 21 & 26.1):
//   1. Canonical Tier-to-Codec Policy Guard (`TierCodecPolicy` & `StaticTierGuard`)
//      Enforces Section 26.1 invariants:
//        - At most 1 orthogonal transform per tensor
//        - Zero scale double-counting
//        - No f64 SLUM on static weights
//        - Forbids PAQ / arith_page on HotVRAM per-token GPU paths
//   2. Integer-Interval Laplace-Dirichlet Arithmetic Coder (`ArithPageCodec`)
//      - u32 E1/E2/E3 renormalization with exact rational Dirichlet smoothing (alpha_num / alpha_den)
//      - <= 2.0 bits/page coding overhead, 100% bit-exact encode/decode
//   3. Bit-Tree PAQ Logistic Context Mixer (`PaqTscMix01Codec`, magic "TSCMIX01")
//      - Order-1..8 binary-tree context models + match model (min_len=5)
//      - Logistic context mixer + 33-node APM/SSE
//      - Cold-tier NVMe / load-time compression ONLY (guarded by TierCodecPolicy)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

#include "../io/sstr_container.hpp"

namespace spectral::compression {

// ============================================================================
// 1. Canonical Tier-to-Codec Policy Guard (Section 26.1)
// ============================================================================

enum class MemoryTier : uint8_t {
    HotVRAM  = 0,
    WarmRAM  = 1,
    ColdNVMe = 2
};

enum class CodecKind : uint8_t {
    RawPacked    = 0,
    Sherry34     = 1,
    LittleBit2   = 2,
    PlasmaSherry = 3,
    ArithPage    = 4,
    PaqTscMix01  = 5
};

enum class PolicyViolation : uint8_t {
    None                      = 0,
    DoubleOrthogonalTransform = 1,
    ScaleDoubleCounting       = 2,
    F64SlumOnStaticWeights    = 3,
    EntropyCodecOnHotVRAM     = 4
};

struct TensorCodecDescriptor {
    MemoryTier tier                           = MemoryTier::HotVRAM;
    CodecKind  codec                          = CodecKind::Sherry34;
    uint8_t    orthogonal_transform_count     = 1u;
    bool       has_duplicate_scale_factor     = false;
    bool       uses_f64_slum_on_static_weights = false;
};

struct TierCodecPolicy {
    static constexpr PolicyViolation validate(const TensorCodecDescriptor& d) noexcept {
        if (d.orthogonal_transform_count > 1u) {
            return PolicyViolation::DoubleOrthogonalTransform;
        }
        if (d.has_duplicate_scale_factor) {
            return PolicyViolation::ScaleDoubleCounting;
        }
        if (d.uses_f64_slum_on_static_weights) {
            return PolicyViolation::F64SlumOnStaticWeights;
        }
        if (d.tier == MemoryTier::HotVRAM &&
            (d.codec == CodecKind::ArithPage || d.codec == CodecKind::PaqTscMix01)) {
            return PolicyViolation::EntropyCodecOnHotVRAM;
        }
        return PolicyViolation::None;
    }

    static constexpr bool is_allowed(const TensorCodecDescriptor& d) noexcept {
        return validate(d) == PolicyViolation::None;
    }

    static constexpr bool is_entropy_tier_allowed(MemoryTier tier) noexcept {
        return tier != MemoryTier::HotVRAM;
    }

    static constexpr std::string_view violation_name(PolicyViolation v) noexcept {
        switch (v) {
            case PolicyViolation::None:                      return "None";
            case PolicyViolation::DoubleOrthogonalTransform: return "DoubleOrthogonalTransform";
            case PolicyViolation::ScaleDoubleCounting:       return "ScaleDoubleCounting";
            case PolicyViolation::F64SlumOnStaticWeights:    return "F64SlumOnStaticWeights";
            case PolicyViolation::EntropyCodecOnHotVRAM:     return "EntropyCodecOnHotVRAM";
        }
        return "Unknown";
    }
};

template <MemoryTier Tier, CodecKind Codec, uint8_t OrthoCount = 1u,
          bool DupScale = false, bool F64SlumStatic = false>
struct StaticTierGuard {
    static_assert(OrthoCount <= 1u,
                  "Section 26.1 violation: at most 1 orthogonal transform per tensor");
    static_assert(!DupScale,
                  "Section 26.1 violation: zero scale double-counting");
    static_assert(!F64SlumStatic,
                  "Section 26.1 violation: no f64 SLUM on static weights");
    static_assert(!(Tier == MemoryTier::HotVRAM &&
                    (Codec == CodecKind::ArithPage || Codec == CodecKind::PaqTscMix01)),
                  "Section 26.1 violation: PAQ/arith_page forbidden on HotVRAM per-token GPU paths");
    static constexpr bool valid = true;
};

// ============================================================================
// 2. Integer-Interval Laplace-Dirichlet Arithmetic Coder (u32 E1/E2/E3)
// ============================================================================

struct ArithPageStats {
    size_t   symbol_count          = 0;
    size_t   bit_count             = 0;
    size_t   payload_bytes         = 0;
    double   ideal_entropy_bits    = 0.0;
    double   coding_overhead_bits  = 0.0;
};

namespace arith_detail {

class BitWriter {
public:
    void push_bit(uint32_t bit) {
        cur_ = static_cast<uint8_t>((cur_ << 1) | (bit & 1u));
        ++bits_in_cur_;
        ++total_bits_;
        if (bits_in_cur_ == 8u) {
            bytes_.push_back(cur_);
            cur_ = 0u;
            bits_in_cur_ = 0u;
        }
    }

    void flush() {
        if (bits_in_cur_ > 0u) {
            cur_ = static_cast<uint8_t>(cur_ << (8u - bits_in_cur_));
            bytes_.push_back(cur_);
            cur_ = 0u;
            bits_in_cur_ = 0u;
        }
    }

    size_t total_bits() const noexcept { return total_bits_; }
    const std::vector<uint8_t>& bytes() const noexcept { return bytes_; }

private:
    std::vector<uint8_t> bytes_;
    uint8_t cur_         = 0u;
    uint8_t bits_in_cur_ = 0u;
    size_t  total_bits_  = 0u;
};

class BitReader {
public:
    BitReader(const uint8_t* data, size_t len) noexcept
        : data_(data), len_(len), byte_pos_(0u), bit_pos_(0u) {}

    uint32_t read_bit() noexcept {
        if (byte_pos_ >= len_) return 0u;
        const uint32_t b = (data_[byte_pos_] >> (7u - bit_pos_)) & 1u;
        if (++bit_pos_ == 8u) {
            bit_pos_ = 0u;
            ++byte_pos_;
        }
        return b;
    }

private:
    const uint8_t* data_;
    size_t len_;
    size_t byte_pos_;
    uint8_t bit_pos_;
};

// Exact rational Dirichlet adaptive frequency model:
// Prior weight per symbol = alpha_num / alpha_den (stored as integer alpha_num;
// each observation adds alpha_den).
struct DirichletModel {
    static constexpr uint32_t kMaxTotal = 1u << 14; // Safely << 2^30 (kQuarter)

    uint32_t alphabet_size = 256u;
    uint32_t alpha_num     = 1u;
    uint32_t alpha_den     = 1u;
    uint32_t total         = 0u;
    std::vector<uint32_t> freq;

    void init(uint32_t alphabet, uint32_t a_num, uint32_t a_den) {
        alphabet_size = std::clamp(alphabet, 2u, 256u);
        alpha_num     = std::max(1u, a_num);
        alpha_den     = std::max(1u, a_den);
        freq.assign(alphabet_size, alpha_num);
        total = alphabet_size * alpha_num;
        while (total > kMaxTotal) {
            rescale();
        }
    }

    void cum_range(uint32_t sym, uint32_t& cum_lo, uint32_t& cum_hi) const noexcept {
        uint32_t acc = 0u;
        for (uint32_t i = 0u; i < sym; ++i) acc += freq[i];
        cum_lo = acc;
        cum_hi = acc + freq[sym];
    }

    uint32_t find_symbol(uint32_t target, uint32_t& cum_lo, uint32_t& cum_hi) const noexcept {
        uint32_t acc = 0u;
        for (uint32_t s = 0u; s < alphabet_size; ++s) {
            const uint32_t next = acc + freq[s];
            if (target < next) {
                cum_lo = acc;
                cum_hi = next;
                return s;
            }
            acc = next;
        }
        cum_lo = total - freq[alphabet_size - 1u];
        cum_hi = total;
        return alphabet_size - 1u;
    }

    void update(uint32_t sym) noexcept {
        freq[sym] += alpha_den;
        total += alpha_den;
        if (total > kMaxTotal) {
            rescale();
        }
    }

    void rescale() noexcept {
        uint32_t new_total = 0u;
        for (uint32_t s = 0u; s < alphabet_size; ++s) {
            freq[s] = (freq[s] + 1u) >> 1;
            if (freq[s] == 0u) freq[s] = 1u;
            new_total += freq[s];
        }
        total = new_total;
    }
};

} // namespace arith_detail

class ArithPageCodec {
public:
    static constexpr uint32_t kHalf         = 0x80000000u;
    static constexpr uint32_t kQuarter      = 0x40000000u;
    static constexpr uint32_t kThreeQuarter = 0xC0000000u;
    static constexpr char     kMagic[4]     = {'A', 'R', 'P', 'G'};

    // Encode a page of symbols in [0, alphabet_size) using u32 E1/E2/E3 arithmetic coding
    // with exact rational Dirichlet prior alpha = alpha_num / alpha_den.
    // Enforces TierCodecPolicy (rejects HotVRAM).
    static bool encode_page(
        const uint8_t* symbols,
        size_t count,
        std::vector<uint8_t>& out_page,
        uint32_t alphabet_size = 256u,
        uint32_t alpha_num = 1u,
        uint32_t alpha_den = 2u,
        MemoryTier tier = MemoryTier::ColdNVMe,
        ArithPageStats* stats_out = nullptr)
    {
        TensorCodecDescriptor desc{tier, CodecKind::ArithPage, 0u, false, false};
        if (!TierCodecPolicy::is_allowed(desc)) return false;
        if (count > 0u && !symbols) return false;
        if (alphabet_size < 2u || alphabet_size > 256u) return false;

        arith_detail::DirichletModel model;
        model.init(alphabet_size, alpha_num, alpha_den);

        uint32_t low     = 0u;
        uint32_t high    = 0xFFFFFFFFu;
        uint32_t pending = 0u;
        arith_detail::BitWriter bw;

        auto emit_bit_plus_pending = [&](uint32_t bit) {
            bw.push_bit(bit);
            while (pending > 0u) {
                bw.push_bit(bit ^ 1u);
                --pending;
            }
        };

        double ideal_bits = 0.0;
        for (size_t i = 0u; i < count; ++i) {
            const uint32_t sym = symbols[i];
            if (sym >= alphabet_size) return false;

            uint32_t cum_lo = 0u, cum_hi = 0u;
            model.cum_range(sym, cum_lo, cum_hi);

            const double p_sym = static_cast<double>(cum_hi - cum_lo) / static_cast<double>(model.total);
            ideal_bits += -std::log2(p_sym);

            const uint64_t range = (static_cast<uint64_t>(high) - static_cast<uint64_t>(low)) + 1ULL;
            high = static_cast<uint32_t>(
                static_cast<uint64_t>(low) + (range * static_cast<uint64_t>(cum_hi)) / model.total - 1ULL);
            low  = static_cast<uint32_t>(
                static_cast<uint64_t>(low) + (range * static_cast<uint64_t>(cum_lo)) / model.total);

            for (;;) {
                if (high < kHalf) {
                    // E1 scaling
                    emit_bit_plus_pending(0u);
                    low  = low << 1;
                    high = (high << 1) | 1u;
                } else if (low >= kHalf) {
                    // E2 scaling
                    emit_bit_plus_pending(1u);
                    low  = (low - kHalf) << 1;
                    high = ((high - kHalf) << 1) | 1u;
                } else if (low >= kQuarter && high < kThreeQuarter) {
                    // E3 scaling (underflow)
                    ++pending;
                    low  = (low - kQuarter) << 1;
                    high = ((high - kQuarter) << 1) | 1u;
                } else {
                    break;
                }
            }

            model.update(sym);
        }

        // Exact 2-bit termination (guarantees <= 2.0 bits/page overhead above Shannon/Dirichlet entropy)
        ++pending;
        if (low < kQuarter) {
            emit_bit_plus_pending(0u);
        } else {
            emit_bit_plus_pending(1u);
        }
        const size_t exact_bits = bw.total_bits();
        bw.flush();

        // Serialize page: 20-byte header + bitstream + 4-byte CRC32C
        out_page.clear();
        out_page.reserve(20u + bw.bytes().size() + 4u);
        out_page.insert(out_page.end(), kMagic, kMagic + 4u);
        auto push_u32 = [&](uint32_t v) {
            const size_t off = out_page.size();
            out_page.resize(off + 4u);
            std::memcpy(out_page.data() + off, &v, 4u);
        };
        push_u32(static_cast<uint32_t>(count));
        push_u32(alphabet_size);
        push_u32(alpha_num);
        push_u32(alpha_den);
        out_page.insert(out_page.end(), bw.bytes().begin(), bw.bytes().end());
        const uint32_t crc = spectral::io::crc32c_compute(out_page.data(), out_page.size());
        push_u32(crc);

        if (stats_out) {
            stats_out->symbol_count         = count;
            stats_out->bit_count            = exact_bits;
            stats_out->payload_bytes        = bw.bytes().size();
            stats_out->ideal_entropy_bits   = ideal_bits;
            stats_out->coding_overhead_bits = static_cast<double>(exact_bits) - ideal_bits;
        }
        return true;
    }

    static bool decode_page(
        const uint8_t* page_data,
        size_t page_len,
        std::vector<uint8_t>& out_symbols,
        MemoryTier tier = MemoryTier::ColdNVMe)
    {
        TensorCodecDescriptor desc{tier, CodecKind::ArithPage, 0u, false, false};
        if (!TierCodecPolicy::is_allowed(desc)) return false;
        if (!page_data || page_len < 24u) return false;
        if (std::memcmp(page_data, kMagic, 4u) != 0) return false;

        uint32_t stored_crc = 0u;
        std::memcpy(&stored_crc, page_data + page_len - 4u, 4u);
        if (spectral::io::crc32c_compute(page_data, page_len - 4u) != stored_crc) return false;

        uint32_t count = 0u, alphabet_size = 0u, alpha_num = 0u, alpha_den = 0u;
        std::memcpy(&count,         page_data + 4u,  4u);
        std::memcpy(&alphabet_size, page_data + 8u,  4u);
        std::memcpy(&alpha_num,     page_data + 12u, 4u);
        std::memcpy(&alpha_den,     page_data + 16u, 4u);
        if (alphabet_size < 2u || alphabet_size > 256u || alpha_num == 0u || alpha_den == 0u) {
            return false;
        }

        arith_detail::DirichletModel model;
        model.init(alphabet_size, alpha_num, alpha_den);

        arith_detail::BitReader br(page_data + 20u, page_len - 24u);
        uint32_t low   = 0u;
        uint32_t high  = 0xFFFFFFFFu;
        uint32_t value = 0u;
        for (int b = 0; b < 32; ++b) {
            value = (value << 1) | br.read_bit();
        }

        out_symbols.resize(count);
        for (uint32_t i = 0u; i < count; ++i) {
            const uint64_t range  = (static_cast<uint64_t>(high) - static_cast<uint64_t>(low)) + 1ULL;
            const uint64_t offset = static_cast<uint64_t>(value) - static_cast<uint64_t>(low);
            const uint32_t target = static_cast<uint32_t>(
                ((offset + 1ULL) * static_cast<uint64_t>(model.total) - 1ULL) / range);

            uint32_t cum_lo = 0u, cum_hi = 0u;
            const uint32_t sym = model.find_symbol(target, cum_lo, cum_hi);
            out_symbols[i] = static_cast<uint8_t>(sym);

            high = static_cast<uint32_t>(
                static_cast<uint64_t>(low) + (range * static_cast<uint64_t>(cum_hi)) / model.total - 1ULL);
            low  = static_cast<uint32_t>(
                static_cast<uint64_t>(low) + (range * static_cast<uint64_t>(cum_lo)) / model.total);

            for (;;) {
                if (high < kHalf) {
                    low   = low << 1;
                    high  = (high << 1) | 1u;
                    value = (value << 1) | br.read_bit();
                } else if (low >= kHalf) {
                    low   = (low - kHalf) << 1;
                    high  = ((high - kHalf) << 1) | 1u;
                    value = ((value - kHalf) << 1) | br.read_bit();
                } else if (low >= kQuarter && high < kThreeQuarter) {
                    low   = (low - kQuarter) << 1;
                    high  = ((high - kQuarter) << 1) | 1u;
                    value = ((value - kQuarter) << 1) | br.read_bit();
                } else {
                    break;
                }
            }

            model.update(sym);
        }
        return true;
    }
};

// ============================================================================
// 3. Bit-Tree PAQ Logistic Context Mixer ("TSCMIX01", Cold-Tier NVMe ONLY)
//    - Order-1..8 binary-tree context models
//    - Match model (min_len = 5)
//    - Logistic context mixer
//    - 33-node APM / SSE
// ============================================================================

namespace paq_detail {

inline double stretch_prob(double p) noexcept {
    p = std::clamp(p, 1.0 / 4096.0, 4095.0 / 4096.0);
    return std::log(p / (1.0 - p));
}

inline double squash_logit(double x) noexcept {
    x = std::clamp(x, -12.0, 12.0);
    return 1.0 / (1.0 + std::exp(-x));
}

struct PaqTscMix01State {
    static constexpr size_t   kNumOrders     = 8u;
    static constexpr size_t   kNumModels     = 9u; // orders 1..8 + match model
    static constexpr size_t   kTableMask     = (1u << 14) - 1u; // 16384 entries per order
    static constexpr size_t   kMatchHashMask = (1u << 15) - 1u; // 32768 hash slots
    static constexpr size_t   kMinMatchLen   = 5u;
    static constexpr size_t   kApmNodes      = 33u; // 33-node APM/SSE over [-4.0, +4.0]

    // Bit probability counts (n0, n1) per order context
    struct BinCounter {
        uint16_t n0 = 1u;
        uint16_t n1 = 1u;

        double prob() const noexcept {
            return static_cast<double>(n1) / static_cast<double>(n0 + n1);
        }
        void update(uint32_t bit) noexcept {
            if (bit) {
                ++n1;
                if (n0 > 2u) n0 = static_cast<uint16_t>((n0 >> 1) + 1u);
            } else {
                ++n0;
                if (n1 > 2u) n1 = static_cast<uint16_t>((n1 >> 1) + 1u);
            }
            if (n0 > 1020u || n1 > 1020u) {
                n0 = static_cast<uint16_t>((n0 >> 1) + 1u);
                n1 = static_cast<uint16_t>((n1 >> 1) + 1u);
            }
        }
    };

    std::array<std::vector<BinCounter>, kNumOrders> order_tables;
    std::vector<uint32_t> match_pos;
    std::vector<uint8_t>  history;

    // Match model state
    bool     match_active = false;
    uint32_t match_cursor = 0u;
    uint32_t match_len    = 0u;

    // Logistic mixer weights (256 contexts indexed by bit-tree prefix c0)
    std::array<std::array<double, kNumModels>, 256> mixer_w;

    // 33-node APM/SSE per context class (16 classes)
    std::array<std::array<double, kApmNodes>, 16> apm;

    // Cached per-bit state for update()
    std::array<size_t, kNumOrders> last_idx{};
    std::array<double, kNumModels> last_x{};
    uint32_t last_c0      = 1u;
    double   last_p_mix   = 0.5;
    uint32_t last_apm_ctx = 0u;
    size_t   last_apm_lo  = 16u;
    double   last_apm_w   = 0.0;

    void reset() {
        for (size_t o = 0u; o < kNumOrders; ++o) {
            order_tables[o].assign(kTableMask + 1u, BinCounter{});
        }
        match_pos.assign(kMatchHashMask + 1u, 0xFFFFFFFFu);
        history.clear();
        match_active = false;
        match_cursor = 0u;
        match_len    = 0u;
        for (auto& w : mixer_w) {
            w.fill(1.0 / static_cast<double>(kNumModels));
        }
        for (size_t ctx = 0u; ctx < 16u; ++ctx) {
            for (size_t i = 0u; i < kApmNodes; ++i) {
                const double logit = -4.0 + 0.25 * static_cast<double>(i);
                apm[ctx][i] = squash_logit(logit);
            }
        }
    }

    static inline uint32_t hash_bytes(const uint8_t* ptr, size_t len, uint32_t salt) noexcept {
        uint32_t h = 2166136261u ^ salt;
        for (size_t i = 0u; i < len; ++i) {
            h ^= ptr[i];
            h *= 16777619u;
        }
        h ^= (h >> 16);
        return h;
    }

    void on_byte_boundary() {
        const size_t n = history.size();
        if (n < kMinMatchLen) return;

        const uint32_t h5 = hash_bytes(history.data() + n - kMinMatchLen, kMinMatchLen, 0x51A7u) & kMatchHashMask;
        if (match_active) {
            if (match_cursor < n && history[match_cursor] == history[n - 1u]) {
                ++match_cursor;
                ++match_len;
            } else {
                match_active = false;
                match_len = 0u;
            }
        }
        if (!match_active) {
            const uint32_t prev = match_pos[h5];
            if (prev != 0xFFFFFFFFu && prev >= kMinMatchLen && prev < n) {
                bool eq = true;
                for (size_t k = 0u; k < kMinMatchLen; ++k) {
                    if (history[prev - kMinMatchLen + k] != history[n - kMinMatchLen + k]) {
                        eq = false;
                        break;
                    }
                }
                if (eq) {
                    match_active = true;
                    match_cursor = prev;
                    match_len    = static_cast<uint32_t>(kMinMatchLen);
                }
            }
        }
        match_pos[h5] = static_cast<uint32_t>(n);
    }

    // Predict next bit probability as fixed-point integer in [1, 4095] (out of 4096)
    uint32_t predict_bit(uint32_t c0, uint32_t bit_pos) noexcept {
        last_c0 = c0 & 0xFFu;
        const size_t n = history.size();

        // 1. Order-1..8 context models
        for (size_t o = 0u; o < kNumOrders; ++o) {
            const size_t ctx_len = std::min(n, o + 1u);
            uint32_t h = (ctx_len > 0u)
                ? hash_bytes(history.data() + n - ctx_len, ctx_len, static_cast<uint32_t>((o + 1u) * 0x9E37u))
                : static_cast<uint32_t>((o + 1u) * 0x9E37u);
            h = (h * 31u + c0) & kTableMask;
            last_idx[o] = h;
            last_x[o]   = stretch_prob(order_tables[o][h].prob());
        }

        // 2. Match model (min_len = 5)
        double p_match = 0.5;
        if (match_active && match_cursor < n) {
            const uint8_t mbyte = history[match_cursor];
            // Check if already-decoded bits of current byte match mbyte
            const uint32_t expected_prefix = (1u << bit_pos) | (static_cast<uint32_t>(mbyte) >> (8u - bit_pos));
            if (expected_prefix == c0) {
                const uint32_t mbit = (mbyte >> (7u - bit_pos)) & 1u;
                const double conf = std::min(0.985, 0.72 + 0.04 * static_cast<double>(std::min(match_len, 16u)));
                p_match = mbit ? conf : (1.0 - conf);
            }
        }
        last_x[kNumOrders] = stretch_prob(p_match);

        // 3. Logistic context mixer
        double logit = 0.0;
        const auto& w = mixer_w[last_c0];
        for (size_t k = 0u; k < kNumModels; ++k) {
            logit += w[k] * last_x[k];
        }
        last_p_mix = squash_logit(logit);

        // 4. 33-node APM / SSE refinement
        last_apm_ctx = ((n > 0u ? (history.back() >> 6) : 0u) << 2) | (bit_pos >> 1);
        const double clamped = std::clamp(logit, -4.0, 4.0);
        const double pos     = (clamped + 4.0) * 4.0; // [0.0, 32.0]
        const size_t lo      = std::min<size_t>(kApmNodes - 2u, static_cast<size_t>(pos));
        const double frac    = pos - static_cast<double>(lo);
        last_apm_lo = lo;
        last_apm_w  = frac;

        const double p_apm   = (1.0 - frac) * apm[last_apm_ctx][lo] + frac * apm[last_apm_ctx][lo + 1u];
        const double p_final = 0.75 * p_apm + 0.25 * last_p_mix;
        const int q = static_cast<int>(std::llround(p_final * 4096.0));
        return static_cast<uint32_t>(std::clamp(q, 1, 4095));
    }

    void update_bit(uint32_t bit) noexcept {
        for (size_t o = 0u; o < kNumOrders; ++o) {
            order_tables[o][last_idx[o]].update(bit);
        }
        const double err = static_cast<double>(bit) - last_p_mix;
        constexpr double kLr = 0.04;
        auto& w = mixer_w[last_c0];
        for (size_t k = 0u; k < kNumModels; ++k) {
            w[k] = std::clamp(w[k] + kLr * err * last_x[k], -4.0, 4.0);
        }
        constexpr double kApmLr = 0.0625;
        const double target = static_cast<double>(bit);
        apm[last_apm_ctx][last_apm_lo]      += kApmLr * (1.0 - last_apm_w) * (target - apm[last_apm_ctx][last_apm_lo]);
        apm[last_apm_ctx][last_apm_lo + 1u] += kApmLr * last_apm_w         * (target - apm[last_apm_ctx][last_apm_lo + 1u]);
    }
};

} // namespace paq_detail

class PaqTscMix01Codec {
public:
    static constexpr char     kMagic[8]     = {'T', 'S', 'C', 'M', 'I', 'X', '0', '1'};
    static constexpr uint32_t kHalf         = 0x80000000u;
    static constexpr uint32_t kQuarter      = 0x40000000u;
    static constexpr uint32_t kThreeQuarter = 0xC0000000u;

    // Cold-tier NVMe / load-time compression ONLY. Rejects HotVRAM via TierCodecPolicy.
    static bool compress(
        const uint8_t* data,
        size_t len,
        std::vector<uint8_t>& out,
        MemoryTier tier = MemoryTier::ColdNVMe)
    {
        TensorCodecDescriptor desc{tier, CodecKind::PaqTscMix01, 0u, false, false};
        if (!TierCodecPolicy::is_allowed(desc)) return false;
        if (len > 0u && !data) return false;

        paq_detail::PaqTscMix01State st;
        st.reset();
        st.history.reserve(len);

        uint32_t low     = 0u;
        uint32_t high    = 0xFFFFFFFFu;
        uint32_t pending = 0u;
        arith_detail::BitWriter bw;

        auto emit_bit_plus_pending = [&](uint32_t bit) {
            bw.push_bit(bit);
            while (pending > 0u) {
                bw.push_bit(bit ^ 1u);
                --pending;
            }
        };

        for (size_t i = 0u; i < len; ++i) {
            const uint8_t byte = data[i];
            uint32_t c0 = 1u;
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint32_t bit = (byte >> (7u - b)) & 1u;
                const uint32_t p1  = st.predict_bit(c0, b); // P(bit == 1) in [1..4095] / 4096
                const uint32_t p0  = 4096u - p1;

                const uint64_t range = (static_cast<uint64_t>(high) - static_cast<uint64_t>(low)) + 1ULL;
                const uint32_t split = static_cast<uint32_t>(
                    static_cast<uint64_t>(low) + ((range * static_cast<uint64_t>(p0)) >> 12));
                if (bit == 0u) {
                    high = split - 1u;
                } else {
                    low  = split;
                }

                for (;;) {
                    if (high < kHalf) {
                        emit_bit_plus_pending(0u);
                        low  = low << 1;
                        high = (high << 1) | 1u;
                    } else if (low >= kHalf) {
                        emit_bit_plus_pending(1u);
                        low  = (low - kHalf) << 1;
                        high = ((high - kHalf) << 1) | 1u;
                    } else if (low >= kQuarter && high < kThreeQuarter) {
                        ++pending;
                        low  = (low - kQuarter) << 1;
                        high = ((high - kQuarter) << 1) | 1u;
                    } else {
                        break;
                    }
                }

                st.update_bit(bit);
                c0 = (c0 << 1) | bit;
            }
            st.history.push_back(byte);
            st.on_byte_boundary();
        }

        ++pending;
        emit_bit_plus_pending(low < kQuarter ? 0u : 1u);
        bw.flush();

        out.clear();
        out.reserve(16u + bw.bytes().size());
        out.insert(out.end(), kMagic, kMagic + 8u);
        const uint32_t orig_len = static_cast<uint32_t>(len);
        const uint32_t orig_crc = spectral::io::crc32c_compute(data, len);
        auto push_u32 = [&](uint32_t v) {
            const size_t off = out.size();
            out.resize(off + 4u);
            std::memcpy(out.data() + off, &v, 4u);
        };
        push_u32(orig_len);
        push_u32(orig_crc);
        out.insert(out.end(), bw.bytes().begin(), bw.bytes().end());
        return true;
    }

    static bool decompress(
        const uint8_t* comp_data,
        size_t comp_len,
        std::vector<uint8_t>& out,
        MemoryTier tier = MemoryTier::ColdNVMe)
    {
        TensorCodecDescriptor desc{tier, CodecKind::PaqTscMix01, 0u, false, false};
        if (!TierCodecPolicy::is_allowed(desc)) return false;
        if (!comp_data || comp_len < 16u) return false;
        if (std::memcmp(comp_data, kMagic, 8u) != 0) return false;

        uint32_t orig_len = 0u, orig_crc = 0u;
        std::memcpy(&orig_len, comp_data + 8u,  4u);
        std::memcpy(&orig_crc, comp_data + 12u, 4u);

        paq_detail::PaqTscMix01State st;
        st.reset();
        st.history.reserve(orig_len);

        arith_detail::BitReader br(comp_data + 16u, comp_len - 16u);
        uint32_t low   = 0u;
        uint32_t high  = 0xFFFFFFFFu;
        uint32_t value = 0u;
        for (int b = 0; b < 32; ++b) {
            value = (value << 1) | br.read_bit();
        }

        out.resize(orig_len);
        for (uint32_t i = 0u; i < orig_len; ++i) {
            uint32_t c0 = 1u;
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint32_t p1 = st.predict_bit(c0, b);
                const uint32_t p0 = 4096u - p1;

                const uint64_t range = (static_cast<uint64_t>(high) - static_cast<uint64_t>(low)) + 1ULL;
                const uint32_t split = static_cast<uint32_t>(
                    static_cast<uint64_t>(low) + ((range * static_cast<uint64_t>(p0)) >> 12));

                uint32_t bit = 0u;
                if (value < split) {
                    bit  = 0u;
                    high = split - 1u;
                } else {
                    bit = 1u;
                    low = split;
                }

                for (;;) {
                    if (high < kHalf) {
                        low   = low << 1;
                        high  = (high << 1) | 1u;
                        value = (value << 1) | br.read_bit();
                    } else if (low >= kHalf) {
                        low   = (low - kHalf) << 1;
                        high  = ((high - kHalf) << 1) | 1u;
                        value = ((value - kHalf) << 1) | br.read_bit();
                    } else if (low >= kQuarter && high < kThreeQuarter) {
                        low   = (low - kQuarter) << 1;
                        high  = ((high - kQuarter) << 1) | 1u;
                        value = ((value - kQuarter) << 1) | br.read_bit();
                    } else {
                        break;
                    }
                }

                st.update_bit(bit);
                c0 = (c0 << 1) | bit;
            }
            const uint8_t byte = static_cast<uint8_t>(c0 & 0xFFu);
            out[i] = byte;
            st.history.push_back(byte);
            st.on_byte_boundary();
        }

        return spectral::io::crc32c_compute(out.data(), out.size()) == orig_crc;
    }
};

} // namespace spectral::compression
