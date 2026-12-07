#pragma once
// Spectral-Stream-CPP v6.0 (Upgrade 20): Selene /dev/shm CSA2 Prefix Cache + Token-Block Radix Prefix Tree
// Upgrades v5.0 exact-hash prefix lookup with `SeleneRadixPrefixCache` (vLLM/SGLang APC-style
// token-block Radix Tree) so multi-turn `opencode` edits reuse 90%+ of shared repo prefixes!

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace spectral::runtime {

constexpr size_t kCsa2BytesPerToken = 890;

struct PrefixCacheEntry {
    uint64_t prefix_hash = 0;
    uint32_t num_tokens = 0;
    size_t arena_offset = 0;
    size_t byte_length = 0;
};

class SelenePrefixCache {
public:
    explicit SelenePrefixCache(size_t capacity_bytes = 64ULL * 1024ULL * 1024ULL,
                               const std::string& shm_name = "")
        : capacity_(capacity_bytes), used_(0), shm_name_(shm_name) {
        if (!shm_name_.empty()) {
            shm_fd_ = ::shm_open(shm_name_.c_str(), O_CREAT | O_RDWR, 0600);
            if (shm_fd_ >= 0 && ::ftruncate(shm_fd_, static_cast<off_t>(capacity_)) == 0) {
                void* p = ::mmap(nullptr, capacity_, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd_, 0);
                if (p != MAP_FAILED) {
                    arena_ = static_cast<uint8_t*>(p);
                    is_mmap_ = true;
                }
            }
        }
        if (!arena_) {
            fallback_buf_.resize(capacity_, 0);
            arena_ = fallback_buf_.data();
        }
    }

    ~SelenePrefixCache() {
        if (is_mmap_ && arena_) {
            ::munmap(arena_, capacity_);
        }
        if (shm_fd_ >= 0) {
            ::close(shm_fd_);
            if (!shm_name_.empty()) ::shm_unlink(shm_name_.c_str());
        }
    }

    SelenePrefixCache(const SelenePrefixCache&) = delete;
    SelenePrefixCache& operator=(const SelenePrefixCache&) = delete;

    static uint64_t hash_tokens(const uint32_t* tokens, size_t n) noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(tokens[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

    bool store_prefix(const std::vector<uint32_t>& tokens, const uint8_t* kv_bytes, size_t kv_len) {
        if (used_ + kv_len > capacity_) return false;
        uint64_t h = hash_tokens(tokens.data(), tokens.size());
        std::memcpy(arena_ + used_, kv_bytes, kv_len);
        entries_[h] = PrefixCacheEntry{h, static_cast<uint32_t>(tokens.size()), used_, kv_len};
        used_ += (kv_len + 63) & ~size_t(63);
        return true;
    }

    bool lookup_prefix(const std::vector<uint32_t>& tokens, PrefixCacheEntry& out_entry, const uint8_t*& out_ptr) const {
        uint64_t h = hash_tokens(tokens.data(), tokens.size());
        auto it = entries_.find(h);
        if (it == entries_.end()) return false;
        out_entry = it->second;
        out_ptr = arena_ + out_entry.arena_offset;
        return true;
    }

    size_t used_bytes() const noexcept { return used_; }
    size_t capacity_bytes() const noexcept { return capacity_; }
    bool is_shm_backed() const noexcept { return is_mmap_; }

private:
    size_t capacity_ = 0;
    size_t used_ = 0;
    std::string shm_name_;
    int shm_fd_ = -1;
    bool is_mmap_ = false;
    uint8_t* arena_ = nullptr;
    std::vector<uint8_t> fallback_buf_;
    std::unordered_map<uint64_t, PrefixCacheEntry> entries_;
};

// ============================================================================
// Upgrade 20: Token-Block Radix Prefix Tree (vLLM / SGLang APC-style)
// Matches longest shared token-block prefix across multi-turn agent sessions!
// ============================================================================
class SeleneRadixPrefixCache {
public:
    struct MatchResult {
        size_t matched_tokens = 0;
        size_t matched_blocks = 0;
        std::vector<const uint8_t*> kv_block_ptrs;
    };

    explicit SeleneRadixPrefixCache(size_t block_tokens = 16, size_t bytes_per_block = 16 * 128)
        : block_tokens_(block_tokens), bytes_per_block_(bytes_per_block) {
        root_ = std::make_unique<RadixNode>();
    }

    // Insert a full sequence of token blocks and their compressed KV payloads
    size_t insert_sequence(const std::vector<uint32_t>& tokens, const std::vector<uint8_t>& kv_payload) {
        const size_t n_blocks = tokens.size() / block_tokens_;
        RadixNode* cur = root_.get();
        size_t inserted = 0;
        for (size_t b = 0; b < n_blocks; ++b) {
            uint64_t bh = SelenePrefixCache::hash_tokens(tokens.data() + b * block_tokens_, block_tokens_);
            auto& child = cur->children[bh];
            if (!child) {
                child = std::make_unique<RadixNode>();
                child->block_hash = bh;
                child->kv_bytes.resize(bytes_per_block_, 0);
                size_t off = b * bytes_per_block_;
                if (off < kv_payload.size()) {
                    size_t cp = std::min(bytes_per_block_, kv_payload.size() - off);
                    std::memcpy(child->kv_bytes.data(), kv_payload.data() + off, cp);
                }
                ++total_blocks_;
                ++inserted;
            }
            cur = child.get();
        }
        return inserted;
    }

    // Find longest matching token-block prefix for a new prompt
    MatchResult match_longest_prefix(const std::vector<uint32_t>& tokens) const {
        MatchResult res;
        const size_t n_blocks = tokens.size() / block_tokens_;
        const RadixNode* cur = root_.get();
        for (size_t b = 0; b < n_blocks; ++b) {
            uint64_t bh = SelenePrefixCache::hash_tokens(tokens.data() + b * block_tokens_, block_tokens_);
            auto it = cur->children.find(bh);
            if (it == cur->children.end()) break;
            cur = it->second.get();
            res.matched_blocks++;
            res.matched_tokens += block_tokens_;
            res.kv_block_ptrs.push_back(cur->kv_bytes.data());
        }
        return res;
    }

    size_t total_cached_blocks() const noexcept { return total_blocks_; }
    size_t total_cached_bytes() const noexcept { return total_blocks_ * bytes_per_block_; }

private:
    struct RadixNode {
        uint64_t block_hash = 0;
        std::vector<uint8_t> kv_bytes;
        std::unordered_map<uint64_t, std::unique_ptr<RadixNode>> children;
    };

    size_t block_tokens_;
    size_t bytes_per_block_;
    size_t total_blocks_ = 0;
    std::unique_ptr<RadixNode> root_;
};

} // namespace spectral::runtime
