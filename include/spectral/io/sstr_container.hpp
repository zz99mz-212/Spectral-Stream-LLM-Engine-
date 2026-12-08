#pragma once
// Spectral-Stream-CPP v12.0 — Modular .sstr v2 Binary Container
// Exact 128B SstrFileHeaderV2 + 128B SstrTocEntryV2 + string table, 64B/4KB aligned mmap reader,
// atomic (.tmp -> fsync -> rename) writer, crash-resumable bake journal, fail-closed CRC32C (FI-01)
// + canonical SHA-256 Merkle root (FI-02), and backward-compat reader for SSTRv002..v011 / "STR2".

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include "../kernels/canonical_ops.hpp"
#include "../kernels/canonical_tables.hpp"
#include "../manifest.hpp"
#include "../tesseract/canonical_hash.hpp"
#include "../tesseract/receipts_and_authority.hpp"
namespace spectral::io {
inline constexpr char kSstrV12Magic[8] = {'S', 'S', 'T', 'R', 'v', '0', '1', '2'};
inline constexpr uint32_t kSstrFormatVersionV12 = 12u, kLegacyStr2Magic = 0x32525453u;
inline constexpr uint64_t kSstrAlign64 = 64ULL, kSstrAlign4K = 4096ULL;
enum SstrHeaderFlags : uint32_t {
    kSstrFlagHasMerkleRoot = 1u << 0, kSstrFlagAligned4kSlabs = 1u << 1, kSstrFlagHasKsReceipt = 1u << 2,
    kSstrFlagEngramExternal = 1u << 3, kSstrFlagHasStringTable = 1u << 4, kSstrFlagHasRevdeqGroups = 1u << 5
};
enum SstrEntryFlags : uint16_t { kEntryFlagAligned4K = 1u << 0, kEntryFlagIsScale = 1u << 1, kEntryFlagIsBias = 1u << 2, kEntryFlagMetadata = 1u << 3 };

inline uint32_t crc32c_compute(const uint8_t* data, size_t len, uint32_t crc = 0xFFFFFFFFu) noexcept {
    return kernels::crc32c_castagnoli(data, len, ~crc);
}

inline uint64_t fnv1a_64(std::string_view s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= static_cast<uint64_t>(c); h *= 1099511628211ULL; }
    return h;
}

enum class ModelDomain : uint8_t { TopLevel = 0, Backbone = 1, Engram = 2, DSparkMtp = 3, Vision = 4, Aligner = 5 };
enum class ProjRole : uint8_t {
    Dense = 0, AttnQ = 1, AttnKV = 2, AttnO = 3, MoEW1 = 4, MoEW3 = 5, MoEW2 = 6,
    Norm = 7, Mhc = 8, RouterGate = 9, SharedExpert = 10, Compressor = 11,
    Indexer = 12, EngramEmbed = 13, EngramProj = 14, MarkovOrConf = 15
};
struct TensorTopologyTag {
    ModelDomain domain = ModelDomain::TopLevel; ProjRole role = ProjRole::Dense;
    uint16_t layer_idx = 0, expert_idx = 0xFFFFu; bool is_scale = false, is_bias = false;
};

inline bool is_scale_helper_name(std::string_view n) noexcept {
    auto ew = [&](std::string_view s) { return n.size() >= s.size() && n.compare(n.size() - s.size(), s.size(), s) == 0; };
    return ew(".scale") || ew("_scale") || ew("_scale_inv") || ew(".weight_scale_inv") || ew("_scale_2");
}

inline TensorTopologyTag parse_tensor_topology(std::string_view name) noexcept {
    TensorTopologyTag tag; tag.is_scale = is_scale_helper_name(name);
    auto has = [&](std::string_view s) { return name.find(s) != std::string_view::npos; };
    auto ew  = [&](std::string_view s) { return name.size() >= s.size() && name.compare(name.size() - s.size(), s.size(), s) == 0; };
    tag.is_bias = ew(".bias") || ew(".bias_vl");
    auto parse_u16 = [&](std::string_view pfx, uint16_t& out) noexcept -> bool {
        const size_t p = name.find(pfx); if (p == std::string_view::npos) return false;
        size_t i = p + pfx.size(); if (i >= name.size() || !std::isdigit(static_cast<unsigned char>(name[i]))) return false;
        uint32_t v = 0; while (i < name.size() && std::isdigit(static_cast<unsigned char>(name[i]))) v = v * 10u + static_cast<uint32_t>(name[i++] - '0');
        out = static_cast<uint16_t>(std::min<uint32_t>(v, 65534u)); return true;
    };
    if (has("mtp.")) { tag.domain = ModelDomain::DSparkMtp; parse_u16("mtp.", tag.layer_idx); }
    else if (has("vision.")) { tag.domain = ModelDomain::Vision; if (!parse_u16("blocks.", tag.layer_idx)) parse_u16("layers.", tag.layer_idx); }
    else if (has("aligner.")) tag.domain = ModelDomain::Aligner;
    else if (has("engram")) { tag.domain = ModelDomain::Engram; parse_u16("layers.", tag.layer_idx); }
    else if (parse_u16("layers.", tag.layer_idx) || parse_u16("blk.", tag.layer_idx) || parse_u16("h.", tag.layer_idx)) tag.domain = ModelDomain::Backbone;
    uint16_t eid = 0; if (parse_u16("experts.", eid)) tag.expert_idx = eid;
    if (has("engram.embed")) tag.role = ProjRole::EngramEmbed;
    else if (has("engram.")) tag.role = ProjRole::EngramProj;
    else if (has("markov_head") || has("confidence_head")) tag.role = ProjRole::MarkovOrConf;
    else if (has("hc_attn") || has("hc_ffn")) tag.role = ProjRole::Mhc;
    else if (has("compressor.")) tag.role = ProjRole::Compressor;
    else if (has("indexer.")) tag.role = ProjRole::Indexer;
    else if (has("shared_experts")) tag.role = ProjRole::SharedExpert;
    else if (has(".ffn.gate.") || has(".mlp.gate.")) tag.role = ProjRole::RouterGate;
    else if (has(".w1.") || has(".gate_proj.") || has("ffn_gate")) tag.role = ProjRole::MoEW1;
    else if (has(".w3.") || has(".up_proj.") || has("ffn_up")) tag.role = ProjRole::MoEW3;
    else if (has(".w2.") || has(".down_proj.") || has("ffn_down")) tag.role = ProjRole::MoEW2;
    else if (has("attn_norm") || has("ffn_norm") || has("layernorm") || has("q_norm") || has("kv_norm") || has("main_norm") || has("output_norm") || name == "norm.weight") tag.role = ProjRole::Norm;
    else if (has("wq_a") || has("wq_b") || has("q_proj") || has(".wq.") || has("attn_q")) tag.role = ProjRole::AttnQ;
    else if (has("wkv") || has("k_proj") || has("v_proj") || has(".wk.") || has(".wv.") || has("attn_k") || has("attn_v")) tag.role = ProjRole::AttnKV;
    else if (has("wo_a") || has("wo_b") || has("o_proj") || has(".wo.") || has("attn_output")) tag.role = ProjRole::AttnO;
    return tag;
}

inline uint16_t extract_layer_idx(std::string_view name) noexcept {
    const auto tag = parse_tensor_topology(name);
    if (tag.domain == ModelDomain::Backbone || tag.domain == ModelDomain::Engram || tag.domain == ModelDomain::TopLevel) return tag.layer_idx;
    return static_cast<uint16_t>((static_cast<uint16_t>(tag.domain) << 8) | (tag.layer_idx & 0xFFu));
}

#pragma pack(push, 1)
struct SstrFileHeaderV2 {
    char     magic[8];               // "SSTRv012" (or "SSTRv002".."SSTRv011")
    uint32_t format_version, flags;  // 12; SstrHeaderFlags
    uint64_t tensor_count, toc_offset, toc_bytes, string_table_offset;
    uint32_t string_table_bytes, config_json_bytes;
    uint64_t config_json_offset, model_config_hash, total_raw_fp16_bytes, total_native_bytes;
    uint8_t  merkle_root_sha256[32];
    uint32_t header_crc32c, reserved;
};
static_assert(sizeof(SstrFileHeaderV2) == 128, "SstrFileHeaderV2 must be exactly 128 bytes");

struct SstrTocEntryV2 {
    char     name[44];
    uint32_t name_str_offset;
    uint16_t name_str_len;
    uint8_t  domain, proj_role;
    uint16_t layer_idx, expert_idx;
    uint64_t name_hash;
    uint8_t  format, tier;
    uint16_t entry_flags;
    uint32_t rows, cols, payload_crc32c;
    uint64_t data_offset, wire_bytes, raw_fp16_bytes, native_bytes, payload_sha256_prefix;
    float    baked_oos_cos, baked_oos_snr_db;
};
static_assert(sizeof(SstrTocEntryV2) == 128, "SstrTocEntryV2 must be exactly 128 bytes");

struct LegacyStr2Header {
    uint32_t magic, version, num_tensors, num_layers, hidden_size, vocab_size;
    uint64_t budget_bytes, directory_offset, total_file_bytes;
    uint32_t header_crc32c, reserved;
};
static_assert(sizeof(LegacyStr2Header) == 56, "LegacyStr2Header must be 56 bytes");

struct LegacyStr2Entry {
    char name[96]; uint32_t rows, cols; uint8_t codec, placement; uint16_t layer_idx;
    uint32_t payload_crc32c; uint64_t payload_offset, payload_bytes; float alpha_hill, excess_kurtosis;
};
static_assert(sizeof(LegacyStr2Entry) == 136, "LegacyStr2Entry must be 136 bytes");

struct BakeJournalState {
    char magic[4]; uint32_t version, last_completed_layer, entries_written;
    uint64_t current_data_offset, total_raw_fp16_bytes, total_native_bytes;
    uint32_t journal_crc32c, reserved;
};
static_assert(sizeof(BakeJournalState) == 48, "BakeJournalState must be 48 bytes");
#pragma pack(pop)
static_assert(kernels::is_little_endian_host(),
              "SstrContainer packed wire headers require little-endian host");

// Overflow-safe 64-bit bounds check for >4 GiB container offsets and blobs
inline constexpr bool sstr_check_bounds_u64(uint64_t offset, uint64_t blob_size, uint64_t file_size) noexcept {
    return offset <= file_size && blob_size <= (file_size - offset);
}

inline uint32_t compute_header_crc32c(SstrFileHeaderV2 h) noexcept {
    h.header_crc32c = 0; h.reserved = 0;
    return crc32c_compute(reinterpret_cast<const uint8_t*>(&h), sizeof(h));
}

inline tesseract::Digest256 compute_entry_leaf_digest(
    std::string_view full_name, const SstrTocEntryV2& e, const uint8_t* payload, size_t len) noexcept
{
    tesseract::Sha256 h; const uint8_t sep = 0x00u;
    h.update("spectral.sstr_v12_leaf"); h.update(&sep, 1); h.update(full_name); h.update(&sep, 1);
    h.update(&e.domain, 1); h.update(&e.proj_role, 1);
    h.update(reinterpret_cast<const uint8_t*>(&e.layer_idx), sizeof(e.layer_idx));
    h.update(reinterpret_cast<const uint8_t*>(&e.expert_idx), sizeof(e.expert_idx));
    h.update(&e.format, 1); h.update(&e.tier, 1);
    h.update(reinterpret_cast<const uint8_t*>(&e.rows), sizeof(e.rows));
    h.update(reinterpret_cast<const uint8_t*>(&e.cols), sizeof(e.cols));
    h.update(reinterpret_cast<const uint8_t*>(&e.wire_bytes), sizeof(e.wire_bytes));
    h.update(reinterpret_cast<const uint8_t*>(&e.raw_fp16_bytes), sizeof(e.raw_fp16_bytes));
    h.update(reinterpret_cast<const uint8_t*>(&e.native_bytes), sizeof(e.native_bytes));
    if (payload && len > 0) h.update(payload, len);
    return h.finalize();
}

inline uint64_t digest_prefix_u64(const tesseract::Digest256& d) noexcept { uint64_t v = 0; std::memcpy(&v, d.bytes.data(), sizeof(v)); return v; }
inline bool save_bake_journal(const std::string& journal_path, BakeJournalState st) noexcept {
    std::memcpy(st.magic, "SJRN", 4); st.version = 1u; st.journal_crc32c = 0; st.reserved = 0;
    st.journal_crc32c = crc32c_compute(reinterpret_cast<const uint8_t*>(&st), sizeof(st));
    const std::string tmp = journal_path + ".tmp";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    const ssize_t wr = ::write(fd, &st, sizeof(st)); const int fs_rc = ::fsync(fd); ::close(fd);
    if (wr != static_cast<ssize_t>(sizeof(st)) || fs_rc != 0 || std::rename(tmp.c_str(), journal_path.c_str()) != 0) { std::remove(tmp.c_str()); return false; }
    return true;
}
inline bool load_bake_journal(const std::string& journal_path, BakeJournalState& st_out) noexcept {
    const int fd = ::open(journal_path.c_str(), O_RDONLY); if (fd < 0) return false;
    BakeJournalState st{}; const ssize_t rd = ::read(fd, &st, sizeof(st)); ::close(fd);
    if (rd != static_cast<ssize_t>(sizeof(st)) || std::memcmp(st.magic, "SJRN", 4) != 0 || st.version != 1u) return false;
    const uint32_t expected = st.journal_crc32c; st.journal_crc32c = 0; st.reserved = 0;
    if (crc32c_compute(reinterpret_cast<const uint8_t*>(&st), sizeof(st)) != expected) return false;
    st.journal_crc32c = expected; st_out = st; return true;
}
inline void remove_bake_journal(const std::string& journal_path) noexcept { std::remove(journal_path.c_str()); }

// Atomic Writer (.tmp -> fsync -> rename)
class SstrContainerWriter {
public:
    explicit SstrContainerWriter(const std::string& path,
                                 uint32_t flags = kSstrFlagHasMerkleRoot | kSstrFlagHasStringTable)
        : path_(path), tmp_path_(path + ".tmp." + std::to_string(::getpid())),
          out_(tmp_path_, std::ios::binary | std::ios::trunc) {
        if (!out_) throw std::runtime_error("Cannot open .sstr temp for write: " + tmp_path_);
        std::memcpy(hdr_.magic, kSstrV12Magic, 8);
        hdr_.format_version = kSstrFormatVersionV12;
        hdr_.flags = flags | kSstrFlagHasMerkleRoot | kSstrFlagHasStringTable;
        const size_t hdr_pad = (hdr_.flags & kSstrFlagAligned4kSlabs) ? kSstrAlign4K : sizeof(SstrFileHeaderV2);
        std::vector<uint8_t> zeros(hdr_pad, 0);
        out_.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
        if (!out_.good()) throw std::runtime_error("Failed writing .sstr header reserve: " + tmp_path_);
        cur_offset_ = hdr_pad;
    }
    ~SstrContainerWriter() { cancel_and_discard(); }
    SstrContainerWriter(const SstrContainerWriter&) = delete;
    SstrContainerWriter& operator=(const SstrContainerWriter&) = delete;
    void set_config_json(std::string_view json) {
        config_json_.assign(json.data(), json.size());
        hdr_.model_config_hash = config_json_.empty() ? 0ULL : fnv1a_64(config_json_);
    }

    void write_entry(std::string_view name, uint32_t rows, uint32_t cols, CompressionFormat fmt,
                     PlacementTier tier, const uint8_t* payload, size_t payload_bytes,
                     uint64_t raw_fp16_bytes = 0, uint64_t native_bytes = 0,
                     float baked_oos_cos = std::numeric_limits<float>::quiet_NaN(),
                     float baked_oos_snr_db = std::numeric_limits<float>::quiet_NaN(),
                     bool force_4k_align = false, const TensorTopologyTag* override_tag = nullptr) {
        if (finalized_) throw std::runtime_error("SstrContainerWriter already finalized");
        if (name.empty() || name.size() > 65535u) throw std::runtime_error("Invalid tensor name length");
        if (is_vram_tier(tier) && is_engram_tensor_name(name.data(), name.size()))
            throw std::runtime_error("Engram tensor forbidden in VRAM tier: " + std::string(name));
        const TensorTopologyTag tag = override_tag ? *override_tag : parse_tensor_topology(name);
        const bool align_4k = force_4k_align || ((hdr_.flags & kSstrFlagAligned4kSlabs) != 0u) ||
                              (tier == PlacementTier::NVME_URING_SLAB) || (tag.domain == ModelDomain::Engram);
        align_stream(align_4k ? kSstrAlign4K : kSstrAlign64);

        SstrTocEntryV2 e{};
        const size_t inline_n = std::min<size_t>(name.size(), sizeof(e.name) - 1u);
        std::memcpy(e.name, name.data(), inline_n); e.name[inline_n] = '\0';
        if (string_table_.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::overflow_error("SstrContainerWriter string_table exceeds 4 GiB limit");
        }
        e.name_str_offset = static_cast<uint32_t>(string_table_.size());
        e.name_str_len = static_cast<uint16_t>(name.size());
        string_table_.insert(string_table_.end(), name.begin(), name.end());
        string_table_.push_back('\0');
        e.domain = static_cast<uint8_t>(tag.domain); e.proj_role = static_cast<uint8_t>(tag.role);
        e.layer_idx = tag.layer_idx; e.expert_idx = tag.expert_idx; e.name_hash = fnv1a_64(name);
        e.format = static_cast<uint8_t>(fmt); e.tier = static_cast<uint8_t>(tier);
        e.entry_flags = static_cast<uint16_t>(
            (align_4k ? static_cast<uint16_t>(kEntryFlagAligned4K) : uint16_t(0)) |
            (tag.is_scale ? static_cast<uint16_t>(kEntryFlagIsScale) : uint16_t(0)) |
            (tag.is_bias ? static_cast<uint16_t>(kEntryFlagIsBias) : uint16_t(0)));
        e.rows = rows; e.cols = cols; e.data_offset = cur_offset_; e.wire_bytes = static_cast<uint64_t>(payload_bytes);
        e.raw_fp16_bytes = (raw_fp16_bytes > 0) ? raw_fp16_bytes : (static_cast<uint64_t>(rows) * cols * 2ULL);
        e.native_bytes = (native_bytes > 0) ? native_bytes : e.raw_fp16_bytes;
        e.payload_crc32c = crc32c_compute(payload, payload_bytes);
        e.baked_oos_cos = baked_oos_cos; e.baked_oos_snr_db = baked_oos_snr_db;
        const tesseract::Digest256 leaf = compute_entry_leaf_digest(name, e, payload, payload_bytes);
        e.payload_sha256_prefix = digest_prefix_u64(leaf); leaf_digests_.push_back(leaf);

        if (payload_bytes > 0) {
            if (!payload) throw std::runtime_error("Null payload with non-zero payload_bytes");
            if (static_cast<uint64_t>(payload_bytes) > std::numeric_limits<uint64_t>::max() - cur_offset_) {
                throw std::overflow_error("SstrContainerWriter offset overflow");
            }
            out_.write(reinterpret_cast<const char*>(payload), static_cast<std::streamsize>(payload_bytes));
            if (!out_.good()) throw std::runtime_error("Write error writing .sstr payload");
            cur_offset_ += static_cast<uint64_t>(payload_bytes);
        }
        hdr_.total_raw_fp16_bytes += e.raw_fp16_bytes; hdr_.total_native_bytes += e.native_bytes;
        entries_.push_back(e);
    }

    void write_metadata_blob(std::string_view key, const uint8_t* data, size_t nbytes) {
        if (nbytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::overflow_error("SstrContainerWriter metadata blob exceeds 4 GiB limit");
        }
        TensorTopologyTag meta_tag{};
        write_entry(key, 1u, static_cast<uint32_t>(nbytes), CompressionFormat::RAW_FP32,
                    PlacementTier::DDR4_PINNED, data, nbytes, 0, 0,
                    std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN(), false, &meta_tag);
        auto& b = entries_.back();
        hdr_.total_raw_fp16_bytes -= b.raw_fp16_bytes; hdr_.total_native_bytes -= b.native_bytes;
        b.entry_flags |= static_cast<uint16_t>(kEntryFlagMetadata); b.raw_fp16_bytes = 0; b.native_bytes = 0;
        const tesseract::Digest256 leaf = compute_entry_leaf_digest(key, b, data, nbytes);
        b.payload_sha256_prefix = digest_prefix_u64(leaf); leaf_digests_.back() = leaf; hdr_.flags |= kSstrFlagHasKsReceipt;
    }

    void finalize() {
        if (finalized_) return;
        auto write_section = [&](const void* p, size_t n, uint64_t& off_out) {
            if (n == 0) return;
            align_stream(kSstrAlign64); off_out = cur_offset_;
            out_.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
            cur_offset_ += n;
        };
        uint64_t cj_off = 0, st_off = 0;
        if (config_json_.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::overflow_error("SstrContainerWriter config_json exceeds 4 GiB limit");
        }
        if (string_table_.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::overflow_error("SstrContainerWriter string_table exceeds 4 GiB limit");
        }
        write_section(config_json_.data(), config_json_.size(), cj_off);
        hdr_.config_json_offset = cj_off; hdr_.config_json_bytes = static_cast<uint32_t>(config_json_.size());
        write_section(string_table_.data(), string_table_.size(), st_off);
        hdr_.string_table_offset = st_off; hdr_.string_table_bytes = static_cast<uint32_t>(string_table_.size());
        align_stream(kSstrAlign64);
        hdr_.tensor_count = entries_.size(); hdr_.toc_offset = cur_offset_; hdr_.toc_bytes = entries_.size() * sizeof(SstrTocEntryV2);
        if (!entries_.empty()) {
            out_.write(reinterpret_cast<const char*>(entries_.data()), static_cast<std::streamsize>(hdr_.toc_bytes));
            cur_offset_ += hdr_.toc_bytes;
        }
        const tesseract::Digest256 root = tesseract::compute_merkle_root(leaf_digests_);
        std::memcpy(hdr_.merkle_root_sha256, root.bytes.data(), 32);
        hdr_.header_crc32c = compute_header_crc32c(hdr_);
        out_.seekp(0); out_.write(reinterpret_cast<const char*>(&hdr_), sizeof(hdr_)); out_.flush();
        if (!out_.good()) { cancel_and_discard(); throw std::runtime_error("Write error finalizing .sstr"); }
        out_.close();
        const int fd = ::open(tmp_path_.c_str(), O_RDONLY);
        if (fd >= 0) { const int rc = ::fsync(fd); ::close(fd); if (rc != 0) { std::remove(tmp_path_.c_str()); throw std::runtime_error("fsync failed finalizing .sstr"); } }
        if (std::rename(tmp_path_.c_str(), path_.c_str()) != 0) { std::remove(tmp_path_.c_str()); throw std::runtime_error("Atomic rename failed for .sstr: " + path_); }
        finalized_ = true;
    }

    void cancel_and_discard() noexcept { if (!finalized_) { if (out_.is_open()) out_.close(); std::remove(tmp_path_.c_str()); finalized_ = true; } }
    size_t tensor_count() const noexcept { return entries_.size(); }
    uint64_t current_offset() const noexcept { return cur_offset_; }

private:
    void align_stream(uint64_t align) {
        const uint64_t aligned = (cur_offset_ + align - 1ULL) & ~(align - 1ULL);
        if (aligned <= cur_offset_) return;
        static constexpr std::array<uint8_t, 4096> kZero{};
        for (size_t rem = static_cast<size_t>(aligned - cur_offset_); rem > 0;) {
            const size_t chunk = std::min(rem, kZero.size());
            out_.write(reinterpret_cast<const char*>(kZero.data()), static_cast<std::streamsize>(chunk));
            rem -= chunk;
        }
        cur_offset_ = aligned;
    }

    std::string path_, tmp_path_, config_json_; std::ofstream out_; bool finalized_ = false;
    SstrFileHeaderV2 hdr_{}; uint64_t cur_offset_ = 0; std::vector<char> string_table_;
    std::vector<SstrTocEntryV2> entries_; std::vector<tesseract::Digest256> leaf_digests_;
};

// Zero-Copy mmap Reader (v12 + SSTRv002..v011 + legacy "STR2" compat)
class SstrContainerReader {
public:
    SstrContainerReader() = default;
    explicit SstrContainerReader(const std::string& path, bool verify_on_open = true) {
        tesseract::QuarantineReceipt q{};
        if (!open(path, *this, q, verify_on_open)) throw std::runtime_error("Failed to open .sstr (" + q.detail + "): " + path);
    }
    ~SstrContainerReader() { cleanup(); }
    SstrContainerReader(const SstrContainerReader&) = delete;
    SstrContainerReader& operator=(const SstrContainerReader&) = delete;
    SstrContainerReader(SstrContainerReader&& o) noexcept { *this = std::move(o); }
    SstrContainerReader& operator=(SstrContainerReader&& o) noexcept {
        if (this != &o) {
            cleanup();
            fd_ = o.fd_; file_size_ = o.file_size_; mapped_ = o.mapped_; hdr_ = o.hdr_; legacy_str2_ = o.legacy_str2_;
            integrity_verified_ = o.integrity_verified_;
            config_json_ = std::move(o.config_json_); entries_ = std::move(o.entries_);
            entry_names_ = std::move(o.entry_names_); name_to_idx_ = std::move(o.name_to_idx_);
            o.fd_ = -1; o.file_size_ = 0; o.mapped_ = nullptr;
        }
        return *this;
    }

    static bool open(const std::string& path, SstrContainerReader& out, tesseract::QuarantineReceipt& q_out, bool verify_on_open = true) {
        out.cleanup(); q_out = {}; q_out.artifact_path = path;
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return fail_q(q_out, tesseract::QuarantineReason::TRUNCATED_PAYLOAD, "cannot_open_file");
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(LegacyStr2Header))) { ::close(fd); return fail_q(q_out, tesseract::QuarantineReason::TRUNCATED_PAYLOAD, "file_too_small"); }
        const size_t fsz = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { ::close(fd); return fail_q(q_out, tesseract::QuarantineReason::TRUNCATED_PAYLOAD, "mmap_failed"); }
        out.fd_ = fd; out.file_size_ = fsz; out.mapped_ = static_cast<const uint8_t*>(p);
#if defined(__linux__)
        // Integrity + audit passes walk the archive front-to-back; tell the kernel it
        // may aggressively drop already-consumed pages instead of growing RSS.
        ::madvise(p, fsz, MADV_SEQUENTIAL);
#endif
        const uint32_t magic32 = kernels::read_le<uint32_t>(out.mapped_);
        const bool is_legacy_le = (std::memcmp(out.mapped_, "STR2", 4u) == 0) && (magic32 == kLegacyStr2Magic);
        const bool ok = is_legacy_le ? out.parse_legacy_str2(q_out) : out.parse_v12_header(q_out);
        if (!ok || (verify_on_open && !out.verify_integrity(&q_out))) { out.cleanup(); return false; }
        return true;
    }

    void evict_file_range(size_t byte_offset, size_t byte_len) const noexcept {
        if (!mapped_ || byte_len == 0u || byte_offset >= file_size_) return;
#ifdef __linux__
        constexpr size_t kPage = 4096u;
        const size_t clamped_end = (byte_len > file_size_ - byte_offset)
            ? file_size_
            : (byte_offset + byte_len);
        const size_t aligned_off = byte_offset & ~(kPage - 1u);
        const size_t aligned_end = std::min(file_size_, (clamped_end + kPage - 1u) & ~(kPage - 1u));
        if (aligned_end <= aligned_off) return;
        const size_t aligned_len = aligned_end - aligned_off;
        ::madvise(const_cast<uint8_t*>(mapped_ + aligned_off), aligned_len, MADV_DONTNEED);
        if (fd_ >= 0) {
            ::posix_fadvise(fd_, static_cast<off_t>(aligned_off),
                            static_cast<off_t>(aligned_len), POSIX_FADV_DONTNEED);
        }
#else
        (void)byte_offset;
        (void)byte_len;
#endif
    }

    void evict_entry_pages(const SstrTocEntryV2& e) const noexcept {
        if (!mapped_ || e.wire_bytes == 0u || e.data_offset >= file_size_) return;
        evict_file_range(static_cast<size_t>(e.data_offset), static_cast<size_t>(e.wire_bytes));
    }

    bool verify_entry_crc32c_streaming(const SstrTocEntryV2& e) const noexcept {
        if (!mapped_ || e.data_offset > file_size_ || e.wire_bytes > file_size_ - e.data_offset) return false;
        const size_t total = static_cast<size_t>(e.wire_bytes);
        constexpr size_t kChunk = 16ULL * 1024ULL * 1024ULL;
        if (total <= kChunk) {
            const bool ok = crc32c_compute(mapped_ + e.data_offset, total) == e.payload_crc32c;
            // Drop the touched pages from this process's RSS immediately. File-backed
            // MAP_PRIVATE pages otherwise accumulate across every entry and push the
            // baker's VmHWM to ~archive_size above its true working set.
            evict_file_range(static_cast<size_t>(e.data_offset), total);
            return ok;
        }
        uint32_t crc_state = 0xFFFFFFFFu;
        for (size_t off = 0u; off < total; off += kChunk) {
            const size_t len = std::min(kChunk, total - off);
            crc_state = ~crc32c_compute(mapped_ + e.data_offset + off, len, crc_state);
            evict_file_range(static_cast<size_t>(e.data_offset) + off, len);
        }
        return (~crc_state) == e.payload_crc32c;
    }

    bool verify_all_crc32c(tesseract::QuarantineReceipt* q_out = nullptr) const noexcept {
        if (!mapped_) return false;
        if (!legacy_str2_ && compute_header_crc32c(hdr_) != hdr_.header_crc32c) {
            if (q_out) fail_q(*q_out, tesseract::QuarantineReason::TAMPERED_DIGEST, "header_crc32c_mismatch");
            return false;
        }
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            const uint64_t req_align = (e.entry_flags & kEntryFlagAligned4K) ? kSstrAlign4K : kSstrAlign64;
            if ((e.data_offset % req_align) != 0 || e.data_offset > file_size_ || e.wire_bytes > file_size_ - e.data_offset) {
                if (q_out) fail_q(*q_out, tesseract::QuarantineReason::TRUNCATED_PAYLOAD, "entry_bounds_or_alignment_invalid", entry_names_[i]);
                return false;
            }
            if (!verify_entry_crc32c_streaming(e)) {
                if (q_out) fail_q(*q_out, tesseract::QuarantineReason::TAMPERED_DIGEST, "payload_crc32c_mismatch", entry_names_[i]);
                return false;
            }
        }
        return true;
    }

    bool verify_merkle_root(tesseract::QuarantineReceipt* q_out = nullptr) const {
        if (legacy_str2_ || (hdr_.flags & kSstrFlagHasMerkleRoot) == 0u) return true;
        const tesseract::Digest256 computed = compute_merkle_root();
        tesseract::Digest256 expected{}; std::memcpy(expected.bytes.data(), hdr_.merkle_root_sha256, 32);
        if (computed != expected) {
            if (q_out) { q_out->expected_digest = expected; q_out->observed_digest = computed; fail_q(*q_out, tesseract::QuarantineReason::TAMPERED_DIGEST, "merkle_root_mismatch"); }
            return false;
        }
        return true;
    }

    bool verify_integrity(tesseract::QuarantineReceipt* q_out = nullptr) const {
        const bool ok = verify_all_crc32c(q_out) && verify_merkle_root(q_out);
        if (ok) integrity_verified_ = true;
        return ok;
    }
    bool integrity_verified() const noexcept { return integrity_verified_; }
    tesseract::Digest256 compute_merkle_root() const {
        std::vector<tesseract::Digest256> leaves; leaves.reserve(entries_.size());
        constexpr size_t kChunk = 16ULL * 1024ULL * 1024ULL;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            const uint8_t* ptr = (e.data_offset <= file_size_ && e.wire_bytes <= file_size_ - e.data_offset) ? (mapped_ + e.data_offset) : nullptr;
            const size_t total = ptr ? static_cast<size_t>(e.wire_bytes) : 0u;
            if (!ptr || total <= kChunk) {
                leaves.push_back(compute_entry_leaf_digest(entry_names_[i], e, ptr, total));
                evict_file_range(static_cast<size_t>(e.data_offset), total);
            } else {
                tesseract::Sha256 h; const uint8_t sep = 0x00u;
                h.update("spectral.sstr_v12_leaf"); h.update(&sep, 1); h.update(entry_names_[i]); h.update(&sep, 1);
                h.update(&e.domain, 1); h.update(&e.proj_role, 1);
                h.update(reinterpret_cast<const uint8_t*>(&e.layer_idx), sizeof(e.layer_idx));
                h.update(reinterpret_cast<const uint8_t*>(&e.expert_idx), sizeof(e.expert_idx));
                h.update(&e.format, 1); h.update(&e.tier, 1);
                h.update(reinterpret_cast<const uint8_t*>(&e.rows), sizeof(e.rows));
                h.update(reinterpret_cast<const uint8_t*>(&e.cols), sizeof(e.cols));
                h.update(reinterpret_cast<const uint8_t*>(&e.wire_bytes), sizeof(e.wire_bytes));
                h.update(reinterpret_cast<const uint8_t*>(&e.raw_fp16_bytes), sizeof(e.raw_fp16_bytes));
                h.update(reinterpret_cast<const uint8_t*>(&e.native_bytes), sizeof(e.native_bytes));
                for (size_t off = 0u; off < total; off += kChunk) {
                    const size_t len = std::min(kChunk, total - off);
                    h.update(ptr + off, len);
                    evict_file_range(static_cast<size_t>(e.data_offset) + off, len);
                }
                leaves.push_back(h.finalize());
            }
        }
        return tesseract::compute_merkle_root(leaves);
    }

    const SstrFileHeaderV2& header() const noexcept { return hdr_; }
    const std::vector<SstrTocEntryV2>& entries() const noexcept { return entries_; }
    const std::vector<std::string>& entry_names() const noexcept { return entry_names_; }
    const std::string& entry_name(size_t i) const { return entry_names_.at(i); }
    std::string_view config_json() const noexcept { return config_json_; }
    bool is_legacy_str2() const noexcept { return legacy_str2_; }
    uint32_t format_version() const noexcept { return hdr_.format_version; }
    size_t file_size() const noexcept { return file_size_; }
    std::optional<size_t> find_index(std::string_view n) const noexcept { auto it = name_to_idx_.find(std::string(n)); return (it != name_to_idx_.end()) ? std::optional<size_t>(it->second) : std::nullopt; }
    const SstrTocEntryV2* find(std::string_view n) const noexcept { auto idx = find_index(n); return idx ? &entries_[*idx] : nullptr; }
    const uint8_t* tensor_data(const SstrTocEntryV2& e) const noexcept { return mapped_ ? (mapped_ + e.data_offset) : nullptr; }
    std::span<const uint8_t> tensor_span(const SstrTocEntryV2& e) const noexcept { return (!mapped_ || e.data_offset > file_size_ || e.wire_bytes > file_size_ - e.data_offset) ? std::span<const uint8_t>{} : std::span<const uint8_t>{mapped_ + e.data_offset, static_cast<size_t>(e.wire_bytes)}; }
    void advise_sequential() const noexcept { if (mapped_ && file_size_ > 0) ::madvise(const_cast<uint8_t*>(mapped_), file_size_, MADV_SEQUENTIAL); }
    void advise_dontneed(size_t i) const noexcept {
        if (!mapped_ || i >= entries_.size()) return;
        const auto& e = entries_[i];
        if (!sstr_check_bounds_u64(e.data_offset, e.wire_bytes, static_cast<uint64_t>(file_size_))) return;
        const size_t beg = static_cast<size_t>(e.data_offset) & ~size_t(4095u);
        const size_t end = static_cast<size_t>(e.data_offset) + static_cast<size_t>(e.wire_bytes);
        if (end > beg && end <= file_size_) ::madvise(const_cast<uint8_t*>(mapped_ + beg), end - beg, MADV_DONTNEED);
    }

private:
    static bool fail_q(tesseract::QuarantineReceipt& q, tesseract::QuarantineReason r, const char* msg, std::string_view name = {}) {
        q.reason = r; q.detail = msg; if (!name.empty()) q.failing_tensor_name = std::string(name); return false;
    }
    static bool parse_sstr_magic_ver(const uint8_t* m, uint32_t& ver_out) noexcept {
        if (std::memcmp(m, "SSTRv", 5) != 0 || !std::isdigit(m[5]) || !std::isdigit(m[6]) || !std::isdigit(m[7])) return false;
        ver_out = static_cast<uint32_t>((m[5] - '0') * 100 + (m[6] - '0') * 10 + (m[7] - '0')); return ver_out >= 2u && ver_out <= 12u;
    }
    bool parse_v12_header(tesseract::QuarantineReceipt& q_out) {
        if (file_size_ < sizeof(SstrFileHeaderV2)) return fail_q(q_out, tesseract::QuarantineReason::TRUNCATED_PAYLOAD, "truncated_v12_header");
        std::memcpy(&hdr_, mapped_, sizeof(hdr_)); uint32_t magic_ver = 0;
        if (!parse_sstr_magic_ver(reinterpret_cast<const uint8_t*>(hdr_.magic), magic_ver) || hdr_.format_version != magic_ver)
            return fail_q(q_out, tesseract::QuarantineReason::TAMPERED_DIGEST, "invalid_sstr_magic_or_version");
        const uint64_t fsz64 = static_cast<uint64_t>(file_size_);
        if (!sstr_check_bounds_u64(hdr_.toc_offset, hdr_.toc_bytes, fsz64) ||
            hdr_.tensor_count > hdr_.toc_bytes / sizeof(SstrTocEntryV2) || hdr_.toc_bytes != hdr_.tensor_count * sizeof(SstrTocEntryV2))
            return fail_q(q_out, tesseract::QuarantineReason::TRUNCATED_PAYLOAD, "corrupt_toc_bounds");
        if (hdr_.string_table_bytes > 0 && !sstr_check_bounds_u64(hdr_.string_table_offset, static_cast<uint64_t>(hdr_.string_table_bytes), fsz64))
            return fail_q(q_out, tesseract::QuarantineReason::TRUNCATED_PAYLOAD, "corrupt_string_table_bounds");
        if (hdr_.config_json_bytes > 0) {
            if (!sstr_check_bounds_u64(hdr_.config_json_offset, static_cast<uint64_t>(hdr_.config_json_bytes), fsz64))
                return fail_q(q_out, tesseract::QuarantineReason::TRUNCATED_PAYLOAD, "corrupt_config_json_bounds");
            config_json_.assign(reinterpret_cast<const char*>(mapped_ + hdr_.config_json_offset), hdr_.config_json_bytes);
        }
        entries_.resize(static_cast<size_t>(hdr_.tensor_count)); entry_names_.resize(entries_.size());
        if (!entries_.empty()) std::memcpy(entries_.data(), mapped_ + hdr_.toc_offset, static_cast<size_t>(hdr_.toc_bytes));
        const char* strtab = (hdr_.string_table_bytes > 0) ? reinterpret_cast<const char*>(mapped_ + hdr_.string_table_offset) : nullptr;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            std::string nm = (strtab && e.name_str_offset != std::numeric_limits<uint32_t>::max() &&
                              static_cast<uint64_t>(e.name_str_offset) + e.name_str_len <= hdr_.string_table_bytes)
                ? std::string(strtab + e.name_str_offset, e.name_str_len) : std::string(e.name, ::strnlen(e.name, sizeof(e.name)));
            if (name_to_idx_.contains(nm)) return fail_q(q_out, tesseract::QuarantineReason::TAMPERED_DIGEST, "duplicate_tensor_name", nm);
            name_to_idx_[nm] = i; entry_names_[i] = std::move(nm);
        }
        return true;
    }

    bool parse_legacy_str2(tesseract::QuarantineReceipt& q_out) {
        LegacyStr2Header lh{}; std::memcpy(&lh, mapped_, sizeof(lh));
        if (lh.version < 2u || lh.version > 11u) return fail_q(q_out, tesseract::QuarantineReason::TAMPERED_DIGEST, "unsupported_legacy_str2_version");
        LegacyStr2Header lcopy = lh; lcopy.header_crc32c = 0;
        if (crc32c_compute(reinterpret_cast<const uint8_t*>(&lcopy), sizeof(lcopy) - 8u) != lh.header_crc32c)
            return fail_q(q_out, tesseract::QuarantineReason::TAMPERED_DIGEST, "legacy_header_crc32c_mismatch");
        if (lh.total_file_bytes != file_size_ || lh.directory_offset > file_size_ ||
            lh.num_tensors > (file_size_ - lh.directory_offset) / sizeof(LegacyStr2Entry))
            return fail_q(q_out, tesseract::QuarantineReason::TRUNCATED_PAYLOAD, "legacy_directory_out_of_bounds");
        legacy_str2_ = true; std::memcpy(hdr_.magic, "STR2\0\0\0\0", 8);
        hdr_.format_version = lh.version; hdr_.tensor_count = lh.num_tensors;
        hdr_.toc_offset = lh.directory_offset; hdr_.toc_bytes = static_cast<uint64_t>(lh.num_tensors) * sizeof(LegacyStr2Entry);
        std::vector<LegacyStr2Entry> le(lh.num_tensors);
        if (lh.num_tensors > 0) std::memcpy(le.data(), mapped_ + lh.directory_offset, le.size() * sizeof(LegacyStr2Entry));
        entries_.resize(le.size()); entry_names_.resize(le.size());
        for (size_t i = 0; i < le.size(); ++i) {
            const size_t nlen = ::strnlen(le[i].name, sizeof(le[i].name)); std::string nm(le[i].name, nlen);
            if (name_to_idx_.contains(nm)) return fail_q(q_out, tesseract::QuarantineReason::TAMPERED_DIGEST, "duplicate_legacy_tensor_name", nm);
            const auto tag = parse_tensor_topology(nm); SstrTocEntryV2& dst = entries_[i];
            const size_t cp = std::min(nlen, sizeof(dst.name) - 1u);
            std::memcpy(dst.name, nm.data(), cp); dst.name[cp] = '\0';
            dst.name_str_offset = std::numeric_limits<uint32_t>::max(); dst.name_str_len = static_cast<uint16_t>(nlen);
            dst.domain = static_cast<uint8_t>(tag.domain); dst.proj_role = static_cast<uint8_t>(tag.role);
            dst.layer_idx = le[i].layer_idx; dst.expert_idx = tag.expert_idx; dst.name_hash = fnv1a_64(nm);
            dst.format = le[i].codec; dst.tier = le[i].placement; dst.rows = le[i].rows; dst.cols = le[i].cols;
            dst.payload_crc32c = le[i].payload_crc32c; dst.data_offset = le[i].payload_offset; dst.wire_bytes = le[i].payload_bytes;
            dst.raw_fp16_bytes = static_cast<uint64_t>(le[i].rows) * le[i].cols * 2ULL; dst.native_bytes = dst.raw_fp16_bytes;
            dst.baked_oos_cos = std::numeric_limits<float>::quiet_NaN(); dst.baked_oos_snr_db = std::numeric_limits<float>::quiet_NaN();
            hdr_.total_raw_fp16_bytes += dst.raw_fp16_bytes; hdr_.total_native_bytes += dst.native_bytes;
            name_to_idx_[nm] = i; entry_names_[i] = std::move(nm);
        }
        return true;
    }

    void cleanup() noexcept {
        integrity_verified_ = false;
        if (mapped_ && file_size_ > 0u) {
            evict_file_range(0u, file_size_);
            ::munmap(const_cast<uint8_t*>(mapped_), file_size_);
            mapped_ = nullptr;
        }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        file_size_ = 0; entries_.clear(); entry_names_.clear(); name_to_idx_.clear(); config_json_.clear(); legacy_str2_ = false;
    }

    int fd_ = -1; size_t file_size_ = 0; const uint8_t* mapped_ = nullptr;
    mutable bool integrity_verified_ = false;
    SstrFileHeaderV2 hdr_{}; bool legacy_str2_ = false; std::string config_json_;
    std::vector<SstrTocEntryV2> entries_; std::vector<std::string> entry_names_;
    std::unordered_map<std::string, size_t> name_to_idx_;
};

// Zero-Decompression Fail-Closed v12 Container Merger ("SSTRv012")
struct MergeV12Report {
    size_t      parts_merged         = 0;
    size_t      tensors_merged       = 0;
    uint64_t    total_raw_fp16_bytes = 0;
    uint64_t    total_native_bytes   = 0;
    uint64_t    output_file_bytes    = 0;
    bool        success              = false;
    std::string error_message;
};

inline MergeV12Report merge_sstr_v12_containers(
    const std::string& parts_dir,
    const std::string& output_sstr_path,
    bool verbose = true)
{
    namespace fs = std::filesystem;
    MergeV12Report rep{};
    try {
        if (!fs::exists(parts_dir) || !fs::is_directory(parts_dir)) {
            rep.error_message = "Parts directory does not exist: " + parts_dir;
            return rep;
        }
        std::error_code ec;
        const fs::path out_canon = fs::weakly_canonical(fs::path(output_sstr_path), ec);

        std::vector<std::string> parts;
        for (const auto& de : fs::directory_iterator(parts_dir)) {
            if (!de.is_regular_file()) continue;
            const fs::path& p = de.path();
            const std::string fname = p.filename().string();
            if (p.extension() != ".sstr") continue;
            if (fname.find(".tmp") != std::string::npos) continue;
            std::error_code ec2;
            const fs::path p_canon = fs::weakly_canonical(p, ec2);
            if (!ec && !ec2 && p_canon == out_canon) continue;
            parts.push_back(p.string());
        }
        std::sort(parts.begin(), parts.end());
        if (parts.empty()) {
            rep.error_message = "No .sstr part files found in: " + parts_dir;
            return rep;
        }

        // Pass 1: Verify CRC32C + Merkle root on every part (fail-closed) & resolve deduplication (latest wins)
        std::string config_json;
        uint32_t merged_flags = kSstrFlagHasMerkleRoot | kSstrFlagHasStringTable;
        std::unordered_map<std::string, std::pair<size_t, size_t>> latest_owner;

        for (size_t pi = 0; pi < parts.size(); ++pi) {
            SstrContainerReader r;
            tesseract::QuarantineReceipt q{};
            if (!SstrContainerReader::open(parts[pi], r, q, /*verify_on_open=*/true)) {
                rep.error_message = "Integrity verification failed on part '" + parts[pi] +
                                    "' (" + q.detail +
                                    (q.failing_tensor_name.empty() ? "" : (": " + q.failing_tensor_name)) + ")";
                return rep;
            }
            if (r.is_legacy_str2()) {
                rep.error_message = "Legacy STR2 part encountered in v12 merger: " + parts[pi];
                return rep;
            }
            if (config_json.empty() && !r.config_json().empty()) {
                config_json.assign(r.config_json().data(), r.config_json().size());
            }
            merged_flags |= (r.header().flags & (kSstrFlagAligned4kSlabs | kSstrFlagEngramExternal | kSstrFlagHasRevdeqGroups));

            for (size_t ei = 0; ei < r.entries().size(); ++ei) {
                const std::string& nm = r.entry_name(ei);
                auto it = latest_owner.find(nm);
                if (it != latest_owner.end()) {
                    if (verbose) {
                        std::fprintf(stderr,
                            "[merge_v12][WARN] Duplicate tensor '%s' in '%s' (keeping latest over part %zu)\n",
                            nm.c_str(), parts[pi].c_str(), it->second.first);
                    }
                    it->second = {pi, ei};
                } else {
                    latest_owner.emplace(nm, std::make_pair(pi, ei));
                }
            }
        }

        // Pass 2: Zero-decompression stream of verified raw payloads into atomic SstrContainerWriter
        SstrContainerWriter writer(output_sstr_path, merged_flags);
        if (!config_json.empty()) writer.set_config_json(config_json);

        for (size_t pi = 0; pi < parts.size(); ++pi) {
            SstrContainerReader r;
            tesseract::QuarantineReceipt q{};
            if (!SstrContainerReader::open(parts[pi], r, q, /*verify_on_open=*/false)) {
                rep.error_message = "Failed reopening verified part '" + parts[pi] + "': " + q.detail;
                return rep;
            }
            r.advise_sequential();
            for (size_t ei = 0; ei < r.entries().size(); ++ei) {
                const std::string& nm = r.entry_name(ei);
                auto it = latest_owner.find(nm);
                if (it == latest_owner.end() || it->second.first != pi || it->second.second != ei) {
                    continue;
                }
                const auto& e = r.entries()[ei];
                const auto span = r.tensor_span(e);
                if (span.size() != e.wire_bytes) {
                    rep.error_message = "Truncated payload span during merge for tensor '" + nm + "'";
                    return rep;
                }
                if ((e.entry_flags & kEntryFlagMetadata) != 0u) {
                    writer.write_metadata_blob(nm, span.data(), span.size());
                } else {
                    TensorTopologyTag tag{};
                    tag.domain     = static_cast<ModelDomain>(e.domain);
                    tag.role       = static_cast<ProjRole>(e.proj_role);
                    tag.layer_idx  = e.layer_idx;
                    tag.expert_idx = e.expert_idx;
                    tag.is_scale   = (e.entry_flags & kEntryFlagIsScale) != 0u;
                    tag.is_bias    = (e.entry_flags & kEntryFlagIsBias) != 0u;
                    const bool force_4k = (e.entry_flags & kEntryFlagAligned4K) != 0u;
                    writer.write_entry(
                        nm, e.rows, e.cols,
                        static_cast<CompressionFormat>(e.format),
                        static_cast<PlacementTier>(e.tier),
                        span.data(), span.size(),
                        e.raw_fp16_bytes, e.native_bytes,
                        e.baked_oos_cos, e.baked_oos_snr_db,
                        force_4k, &tag);
                    rep.total_raw_fp16_bytes += e.raw_fp16_bytes;
                    rep.total_native_bytes   += e.native_bytes;
                }
                rep.tensors_merged++;
                r.advise_dontneed(ei);
            }
            rep.parts_merged++;
        }

        writer.finalize();
        std::error_code fsec;
        rep.output_file_bytes = static_cast<uint64_t>(fs::file_size(output_sstr_path, fsec));
        rep.success = true;
        return rep;
    } catch (const std::exception& ex) {
        rep.success = false;
        rep.error_message = ex.what();
        return rep;
    }
}

} // namespace spectral::io
