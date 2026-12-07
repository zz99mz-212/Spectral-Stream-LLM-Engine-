#pragma once
// Spectral-Stream-CPP Phase 6 (Section 21):
// Zero-Copy FourCC-Tagged `flsh` Container
//   - 8-byte-aligned FourCC sections: FCON, FTKN, FRDO, FRES, FTBL, FGAT, FPRV
//   - Read-only POSIX mmap view (`FlshMmapView`) with zero-copy typed spans
//   - Little-endian magic ("flsh") & BOM (0x0102) endianness checks
//   - Embedded SHA-256 provenance (`git_rev`, `corpus_sha`, `abi_tag`, `payload_sha256`)

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "../tesseract/canonical_hash.hpp"

namespace spectral::io {

// Canonical 4-character section tags for `flsh` containers
namespace flsh_fourcc {
inline constexpr char kFCON[4] = {'F', 'C', 'O', 'N'}; // Config / topology
inline constexpr char kFTKN[4] = {'F', 'T', 'K', 'N'}; // Tokenizer / vocab
inline constexpr char kFRDO[4] = {'F', 'R', 'D', 'O'}; // Read-only shared weights / dictionaries
inline constexpr char kFRES[4] = {'F', 'R', 'E', 'S'}; // Residuals / steering deltas / defect stores
inline constexpr char kFTBL[4] = {'F', 'T', 'B', 'L'}; // Codebooks / PQT2 / lookup tables
inline constexpr char kFGAT[4] = {'F', 'G', 'A', 'T'}; // MoE router / gating weights
inline constexpr char kFPRV[4] = {'F', 'P', 'R', 'V'}; // Embedded SHA-256 provenance
} // namespace flsh_fourcc

struct alignas(8) FlshHeader {
    char     magic[4]            = {'f', 'l', 's', 'h'};
    uint16_t endian_bom          = 0x0102u; // Little-endian byte-order mark
    uint16_t version             = 1u;
    uint32_t section_count       = 0u;
    uint32_t header_flags        = 0u;
    uint64_t total_file_bytes    = 0ULL;
    uint64_t toc_offset          = 0ULL;    // 8-byte aligned offset to FlshSectionEntry[section_count]
    uint8_t  container_sha256[32]{};        // SHA-256 over [section payloads + TOC]
};
static_assert(sizeof(FlshHeader) == 64u, "FlshHeader must be 64 bytes");
static_assert(alignof(FlshHeader) == 8u, "FlshHeader must be 8-byte aligned");

struct alignas(8) FlshSectionEntry {
    char     fourcc[4]{};
    uint32_t flags         = 0u;
    uint64_t offset        = 0ULL; // Strictly 8-byte aligned
    uint64_t size_bytes    = 0ULL;
    uint64_t sha256_prefix = 0ULL; // Little-endian first 8 bytes of section SHA-256
};
static_assert(sizeof(FlshSectionEntry) == 32u, "FlshSectionEntry must be 32 bytes");
static_assert(alignof(FlshSectionEntry) == 8u, "FlshSectionEntry must be 8-byte aligned");

struct alignas(8) FlshProvenance {
    char     git_rev[64]{};
    char     corpus_sha[72]{}; // 64-char hex + NUL + padding
    char     abi_tag[64]{};
    uint8_t  payload_sha256[32]{}; // SHA-256 over all non-FPRV section payloads
    uint64_t created_unix_sec = 0ULL;

    void set_fields(std::string_view rev, std::string_view corpus,
                    std::string_view abi, uint64_t ts = 0ULL) noexcept {
        std::memset(git_rev, 0, sizeof(git_rev));
        std::memset(corpus_sha, 0, sizeof(corpus_sha));
        std::memset(abi_tag, 0, sizeof(abi_tag));
        std::memcpy(git_rev,    rev.data(),    std::min(rev.size(),    sizeof(git_rev) - 1u));
        std::memcpy(corpus_sha, corpus.data(), std::min(corpus.size(), sizeof(corpus_sha) - 1u));
        std::memcpy(abi_tag,    abi.data(),    std::min(abi.size(),    sizeof(abi_tag) - 1u));
        created_unix_sec = ts;
    }

    std::string_view git_rev_view()    const noexcept { return std::string_view(git_rev); }
    std::string_view corpus_sha_view() const noexcept { return std::string_view(corpus_sha); }
    std::string_view abi_tag_view()    const noexcept { return std::string_view(abi_tag); }
};
static_assert(sizeof(FlshProvenance) == 240u, "FlshProvenance must be 240 bytes (8-byte aligned)");
static_assert(alignof(FlshProvenance) == 8u,  "FlshProvenance must be 8-byte aligned");

namespace flsh_detail {

inline constexpr uint64_t align8(uint64_t v) noexcept {
    return (v + 7ULL) & ~7ULL;
}

inline uint64_t digest_prefix_u64(const spectral::tesseract::Digest256& d) noexcept {
    uint64_t out = 0ULL;
    std::memcpy(&out, d.bytes.data(), sizeof(uint64_t));
    return out;
}

inline bool is_known_flsh_fourcc(const char fcc[4]) noexcept {
    return std::memcmp(fcc, flsh_fourcc::kFCON, 4u) == 0
        || std::memcmp(fcc, flsh_fourcc::kFTKN, 4u) == 0
        || std::memcmp(fcc, flsh_fourcc::kFRDO, 4u) == 0
        || std::memcmp(fcc, flsh_fourcc::kFRES, 4u) == 0
        || std::memcmp(fcc, flsh_fourcc::kFTBL, 4u) == 0
        || std::memcmp(fcc, flsh_fourcc::kFGAT, 4u) == 0
        || std::memcmp(fcc, flsh_fourcc::kFPRV, 4u) == 0;
}

} // namespace flsh_detail

class FlshContainerWriter {
public:
    void add_section(const char fourcc[4], const void* data, size_t size_bytes, uint32_t flags = 0u) {
        PendingSection s;
        std::memcpy(s.fourcc, fourcc, 4u);
        s.flags = flags;
        if (data && size_bytes > 0u) {
            const auto* b = static_cast<const uint8_t*>(data);
            s.payload.assign(b, b + size_bytes);
        }
        sections_.push_back(std::move(s));
    }

    void set_provenance(std::string_view git_rev, std::string_view corpus_sha,
                        std::string_view abi_tag, uint64_t created_unix_sec = 0ULL) noexcept {
        provenance_.set_fields(git_rev, corpus_sha, abi_tag, created_unix_sec);
        has_provenance_ = true;
    }

    bool write_to_buffer(std::vector<uint8_t>& out) const {
        if constexpr (std::endian::native != std::endian::little) {
            return false;
        }

        // Compute payload_sha256 over all user (non-FPRV) sections
        spectral::tesseract::Sha256 payload_hasher;
        for (const auto& s : sections_) {
            if (std::memcmp(s.fourcc, flsh_fourcc::kFPRV, 4u) == 0) continue;
            payload_hasher.update(reinterpret_cast<const uint8_t*>(s.fourcc), 4u);
            if (!s.payload.empty()) {
                payload_hasher.update(s.payload.data(), s.payload.size());
            }
        }
        const auto payload_digest = payload_hasher.finalize();

        // Prepare final section list (append FPRV automatically if provenance set and not manually added)
        std::vector<PendingSection> all_sections = sections_;
        bool already_has_fprv = false;
        for (const auto& s : all_sections) {
            if (std::memcmp(s.fourcc, flsh_fourcc::kFPRV, 4u) == 0) {
                already_has_fprv = true;
                break;
            }
        }
        if (has_provenance_ && !already_has_fprv) {
            FlshProvenance prv = provenance_;
            std::memcpy(prv.payload_sha256, payload_digest.bytes.data(), 32u);
            PendingSection ps;
            std::memcpy(ps.fourcc, flsh_fourcc::kFPRV, 4u);
            ps.flags = 0u;
            ps.payload.resize(sizeof(FlshProvenance));
            std::memcpy(ps.payload.data(), &prv, sizeof(FlshProvenance));
            all_sections.push_back(std::move(ps));
        }

        const uint32_t n_sec = static_cast<uint32_t>(all_sections.size());
        std::vector<FlshSectionEntry> toc(n_sec);
        uint64_t cursor = sizeof(FlshHeader); // 64 (already 8-byte aligned)

        for (uint32_t i = 0u; i < n_sec; ++i) {
            cursor = flsh_detail::align8(cursor);
            std::memcpy(toc[i].fourcc, all_sections[i].fourcc, 4u);
            toc[i].flags      = all_sections[i].flags;
            toc[i].offset     = cursor;
            toc[i].size_bytes = all_sections[i].payload.size();
            const auto d = spectral::tesseract::Sha256::hash_bytes(
                all_sections[i].payload.data(), all_sections[i].payload.size());
            toc[i].sha256_prefix = flsh_detail::digest_prefix_u64(d);
            cursor += all_sections[i].payload.size();
        }

        const uint64_t toc_off    = flsh_detail::align8(cursor);
        const uint64_t total_size = toc_off + static_cast<uint64_t>(n_sec) * sizeof(FlshSectionEntry);

        out.assign(static_cast<size_t>(total_size), 0u);
        for (uint32_t i = 0u; i < n_sec; ++i) {
            if (!all_sections[i].payload.empty()) {
                std::memcpy(out.data() + toc[i].offset,
                            all_sections[i].payload.data(),
                            all_sections[i].payload.size());
            }
        }
        if (n_sec > 0u) {
            std::memcpy(out.data() + toc_off, toc.data(), n_sec * sizeof(FlshSectionEntry));
        }

        FlshHeader hdr{};
        hdr.section_count    = n_sec;
        hdr.header_flags     = has_provenance_ ? 1u : 0u;
        hdr.total_file_bytes = total_size;
        hdr.toc_offset       = toc_off;

        // Container SHA-256 covers everything after FlshHeader (all aligned section payloads + padding + TOC)
        const auto container_digest = spectral::tesseract::Sha256::hash_bytes(
            out.data() + sizeof(FlshHeader),
            static_cast<size_t>(total_size - sizeof(FlshHeader)));
        std::memcpy(hdr.container_sha256, container_digest.bytes.data(), 32u);
        std::memcpy(out.data(), &hdr, sizeof(FlshHeader));
        return true;
    }

    bool write_to_file(const std::string& path) const {
        std::vector<uint8_t> buf;
        if (!write_to_buffer(buf)) return false;
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return false;
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        return ofs.good();
    }

private:
    struct PendingSection {
        char                 fourcc[4]{};
        uint32_t             flags = 0u;
        std::vector<uint8_t> payload;
    };

    std::vector<PendingSection> sections_;
    FlshProvenance              provenance_{};
    bool                        has_provenance_ = false;
};

// Zero-Copy Read-Only POSIX mmap View over a `flsh` container file
class FlshMmapView {
public:
    struct SectionSpan {
        const uint8_t* data  = nullptr;
        size_t         size  = 0u;
        uint32_t       flags = 0u;
    };

    FlshMmapView() = default;
    ~FlshMmapView() { close_view(); }

    FlshMmapView(const FlshMmapView&) = delete;
    FlshMmapView& operator=(const FlshMmapView&) = delete;

    FlshMmapView(FlshMmapView&& other) noexcept
        : fd_(other.fd_), map_ptr_(other.map_ptr_), map_size_(other.map_size_),
          hdr_(other.hdr_), toc_(other.toc_) {
        other.fd_       = -1;
        other.map_ptr_  = nullptr;
        other.map_size_ = 0u;
        other.toc_      = nullptr;
    }

    FlshMmapView& operator=(FlshMmapView&& other) noexcept {
        if (this != &other) {
            close_view();
            fd_       = other.fd_;
            map_ptr_  = other.map_ptr_;
            map_size_ = other.map_size_;
            hdr_      = other.hdr_;
            toc_      = other.toc_;
            other.fd_       = -1;
            other.map_ptr_  = nullptr;
            other.map_size_ = 0u;
            other.toc_      = nullptr;
        }
        return *this;
    }

    bool open_file(const std::string& path, bool verify_sha256 = true) noexcept {
        close_view();
        if constexpr (std::endian::native != std::endian::little) {
            return false;
        }

        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;

        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(FlshHeader))) {
            ::close(fd);
            return false;
        }
        const size_t sz = static_cast<size_t>(st.st_size);
        void* ptr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) {
            ::close(fd);
            return false;
        }

        fd_       = fd;
        map_ptr_  = static_cast<const uint8_t*>(ptr);
        map_size_ = sz;

        if (!validate_mapped(verify_sha256)) {
            close_view();
            return false;
        }
        return true;
    }

    void close_view() noexcept {
        if (map_ptr_ != nullptr && map_size_ > 0u) {
            ::munmap(const_cast<uint8_t*>(map_ptr_), map_size_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
        fd_       = -1;
        map_ptr_  = nullptr;
        map_size_ = 0u;
        hdr_      = FlshHeader{};
        toc_      = nullptr;
    }

    bool is_open() const noexcept { return map_ptr_ != nullptr; }
    size_t file_size() const noexcept { return map_size_; }
    const FlshHeader& header() const noexcept { return hdr_; }
    uint32_t section_count() const noexcept { return hdr_.section_count; }

    const FlshSectionEntry* section_entry(uint32_t idx) const noexcept {
        if (!toc_ || idx >= hdr_.section_count) return nullptr;
        return &toc_[idx];
    }

    bool find_section(const char fourcc[4], SectionSpan& out) const noexcept {
        if (!toc_ || !map_ptr_) return false;
        for (uint32_t i = 0u; i < hdr_.section_count; ++i) {
            if (std::memcmp(toc_[i].fourcc, fourcc, 4u) == 0) {
                out.data  = map_ptr_ + toc_[i].offset;
                out.size  = static_cast<size_t>(toc_[i].size_bytes);
                out.flags = toc_[i].flags;
                return true;
            }
        }
        return false;
    }

    template <typename T>
    const T* section_as(const char fourcc[4], size_t* count_out = nullptr) const noexcept {
        SectionSpan sp{};
        if (!find_section(fourcc, sp)) return nullptr;
        if (sp.size < sizeof(T) || (sp.size % sizeof(T)) != 0u) return nullptr;
        if ((reinterpret_cast<uintptr_t>(sp.data) % alignof(T)) != 0u) return nullptr;
        if (count_out) *count_out = sp.size / sizeof(T);
        return reinterpret_cast<const T*>(sp.data);
    }

    bool read_provenance(FlshProvenance& out) const noexcept {
        SectionSpan sp{};
        if (!find_section(flsh_fourcc::kFPRV, sp)) return false;
        if (sp.size != sizeof(FlshProvenance)) return false;
        std::memcpy(&out, sp.data, sizeof(FlshProvenance));
        return true;
    }

private:
    bool validate_mapped(bool verify_sha256) noexcept {
        if (!map_ptr_ || map_size_ < sizeof(FlshHeader)) return false;
        std::memcpy(&hdr_, map_ptr_, sizeof(FlshHeader));

        // 1. Magic & little-endian BOM checks
        if (std::memcmp(hdr_.magic, "flsh", 4u) != 0) return false;
        if (hdr_.endian_bom != 0x0102u) return false;
        if (hdr_.version != 1u) return false;
        if (hdr_.total_file_bytes != map_size_) return false;
        if ((hdr_.toc_offset & 7ULL) != 0ULL) return false;

        const uint64_t toc_bytes = static_cast<uint64_t>(hdr_.section_count) * sizeof(FlshSectionEntry);
        if (hdr_.toc_offset < sizeof(FlshHeader) || hdr_.toc_offset + toc_bytes != map_size_) {
            return false;
        }
        toc_ = reinterpret_cast<const FlshSectionEntry*>(map_ptr_ + hdr_.toc_offset);

        // 2. Verify every section is 8-byte aligned and strictly in-bounds
        for (uint32_t i = 0u; i < hdr_.section_count; ++i) {
            const auto& e = toc_[i];
            if ((e.offset & 7ULL) != 0ULL) return false;
            if (e.offset < sizeof(FlshHeader) || e.offset > hdr_.toc_offset) return false;
            if (e.size_bytes > hdr_.toc_offset - e.offset) return false;
            if (verify_sha256) {
                const auto d = spectral::tesseract::Sha256::hash_bytes(
                    map_ptr_ + e.offset, static_cast<size_t>(e.size_bytes));
                if (flsh_detail::digest_prefix_u64(d) != e.sha256_prefix) return false;
            }
        }

        // 3. Verify full container SHA-256
        if (verify_sha256) {
            const auto container_digest = spectral::tesseract::Sha256::hash_bytes(
                map_ptr_ + sizeof(FlshHeader), map_size_ - sizeof(FlshHeader));
            if (std::memcmp(container_digest.bytes.data(), hdr_.container_sha256, 32u) != 0) {
                return false;
            }
        }
        return true;
    }

    int                     fd_       = -1;
    const uint8_t*          map_ptr_  = nullptr;
    size_t                  map_size_ = 0u;
    FlshHeader              hdr_{};
    const FlshSectionEntry* toc_      = nullptr;
};

} // namespace spectral::io
