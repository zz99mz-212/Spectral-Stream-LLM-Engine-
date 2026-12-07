#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace spectral::tesseract {

// ============================================================================
// Pure C++20 FIPS 180-4 SHA-256 & Canonical Content-Addressed Identity
// Implements Unified Universe Tesseract Axioms 2.1, 2.4, 2.7 & Ch. 5.1
// Zero external dependencies (no OpenSSL).
// ============================================================================

struct Digest256 {
    std::array<uint8_t, 32> bytes{};

    bool operator==(const Digest256&) const noexcept = default;
    bool operator!=(const Digest256&) const noexcept = default;

    bool is_zero() const noexcept {
        for (uint8_t b : bytes) {
            if (b != 0) return false;
        }
        return true;
    }

    std::string to_hex() const {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (size_t i = 0; i < 32; ++i) {
            out[2 * i]     = kHex[(bytes[i] >> 4) & 0x0Fu];
            out[2 * i + 1] = kHex[bytes[i] & 0x0Fu];
        }
        return out;
    }

    static bool from_hex(std::string_view hex, Digest256& out) noexcept {
        if (hex.size() != 64) return false;
        auto nibble = [](char c) noexcept -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
            if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
            return -1;
        };
        for (size_t i = 0; i < 32; ++i) {
            int hi = nibble(hex[2 * i]);
            int lo = nibble(hex[2 * i + 1]);
            if (hi < 0 || lo < 0) return false;
            out.bytes[i] = static_cast<uint8_t>((hi << 4) | lo);
        }
        return true;
    }
};

class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        state_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
        };
        total_bits_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (!data || len == 0) return;
        total_bits_ += static_cast<uint64_t>(len) * 8ULL;
        size_t i = 0;
        if (buf_len_ > 0) {
            const size_t space = 64u - buf_len_;
            const size_t take = (len < space) ? len : space;
            std::memcpy(buf_.data() + buf_len_, data, take);
            buf_len_ += take;
            i += take;
            if (buf_len_ < 64u) return;
            compress(buf_.data());
            buf_len_ = 0;
        }
        while (i + 64u <= len) {
            compress(data + i);
            i += 64u;
        }
        if (i < len) {
            const size_t rem = len - i;
            std::memcpy(buf_.data(), data + i, rem);
            buf_len_ = rem;
        }
    }

    void update(std::span<const uint8_t> s) noexcept { update(s.data(), s.size()); }
    void update(std::string_view s) noexcept {
        update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }

    Digest256 finalize() noexcept {
        uint8_t pad[64]{};
        pad[0] = 0x80u;
        size_t pad_len = (buf_len_ < 56) ? (56 - buf_len_) : (120 - buf_len_);
        uint64_t bits = total_bits_;
        // Append padding without changing total_bits_
        size_t rem = pad_len;
        const uint8_t* p = pad;
        while (rem > 0) {
            size_t chunk = std::min<size_t>(rem, 64 - buf_len_);
            std::memcpy(buf_.data() + buf_len_, p, chunk);
            buf_len_ += chunk;
            p = pad + 1; // zeros after first 0x80 byte
            rem -= chunk;
            if (buf_len_ == 64) {
                compress(buf_.data());
                buf_len_ = 0;
            }
        }
        // Append big-endian 64-bit bit length
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu);
        }
        compress(buf_.data());

        Digest256 out;
        for (size_t i = 0; i < 8; ++i) {
            out.bytes[4 * i + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
            out.bytes[4 * i + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
            out.bytes[4 * i + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
            out.bytes[4 * i + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
        }
        return out;
    }

    // Schema-discriminated commitment: h = SHA256(schema || 0x00 || canonical_bytes)
    static Digest256 hash_typed(std::string_view schema,
                                std::span<const uint8_t> canonical_bytes) noexcept {
        Sha256 h;
        h.update(schema);
        const uint8_t sep = 0x00u;
        h.update(&sep, 1);
        h.update(canonical_bytes);
        return h.finalize();
    }

    static Digest256 hash_bytes(const uint8_t* data, size_t len) noexcept {
        Sha256 h;
        h.update(data, len);
        return h.finalize();
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr std::array<uint32_t, 64> K = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i + 0]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8)  |
                   (static_cast<uint32_t>(block[4 * i + 3]));
        }
        for (size_t i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (size_t i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;

            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> buf_{};
    uint64_t total_bits_ = 0;
    size_t   buf_len_ = 0;
};

// Deterministic little-endian binary writer (rejects NaN/Inf, normalizes -0.0 -> +0.0)
class CanonicalWriter {
public:
    void put_u8(uint8_t v) { buf_.push_back(v); }
    void put_u16(uint16_t v) {
        buf_.push_back(static_cast<uint8_t>(v & 0xFFu));
        buf_.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    }
    void put_u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) buf_.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
    void put_u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) buf_.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
    void put_f32(float v) {
        if (!std::isfinite(v)) throw std::invalid_argument("CanonicalWriter: non-finite f32");
        if (v == 0.0f) v = 0.0f; // normalize -0.0f -> +0.0f
        put_u32(std::bit_cast<uint32_t>(v));
    }
    void put_f64(double v) {
        if (!std::isfinite(v)) throw std::invalid_argument("CanonicalWriter: non-finite f64");
        if (v == 0.0) v = 0.0;
        put_u64(std::bit_cast<uint64_t>(v));
    }
    void put_digest(const Digest256& d) {
        buf_.insert(buf_.end(), d.bytes.begin(), d.bytes.end());
    }
    void put_bytes(std::span<const uint8_t> b) {
        put_u32(static_cast<uint32_t>(b.size()));
        buf_.insert(buf_.end(), b.begin(), b.end());
    }
    void put_str(std::string_view s) {
        put_u32(static_cast<uint32_t>(s.size()));
        buf_.insert(buf_.end(), s.begin(), s.end());
    }
    std::span<const uint8_t> view() const noexcept { return buf_; }

private:
    std::vector<uint8_t> buf_;
};

// Binary Merkle tree over ordered per-tensor leaf digests (Ch. 5.1)
inline Digest256 compute_merkle_root(const std::vector<Digest256>& ordered_leaves) {
    if (ordered_leaves.empty()) {
        return Sha256::hash_typed("spectral.merkle.empty.v9", {});
    }
    std::vector<Digest256> level;
    level.reserve(ordered_leaves.size());
    for (const auto& leaf : ordered_leaves) {
        level.push_back(Sha256::hash_typed("spectral.merkle.leaf.v9", leaf.bytes));
    }
    while (level.size() > 1) {
        std::vector<Digest256> next;
        next.reserve((level.size() + 1) / 2);
        for (size_t i = 0; i < level.size(); i += 2) {
            std::array<uint8_t, 64> pair_bytes{};
            std::memcpy(pair_bytes.data(), level[i].bytes.data(), 32);
            const auto& right = (i + 1 < level.size()) ? level[i + 1] : level[i];
            std::memcpy(pair_bytes.data() + 32, right.bytes.data(), 32);
            next.push_back(Sha256::hash_typed("spectral.merkle.node.v9", pair_bytes));
        }
        level = std::move(next);
    }
    return level[0];
}

inline bool verify_merkle_root(const std::vector<Digest256>& ordered_leaves,
                               const Digest256& expected_root) {
    return compute_merkle_root(ordered_leaves) == expected_root;
}

inline Digest256 hash_canonical_f32_span(std::string_view schema,
                                         std::span<const float> vals) {
    CanonicalWriter w;
    w.put_u64(static_cast<uint64_t>(vals.size()));
    for (float v : vals) w.put_f32(v);
    return Sha256::hash_typed(schema, w.view());
}

} // namespace spectral::tesseract
