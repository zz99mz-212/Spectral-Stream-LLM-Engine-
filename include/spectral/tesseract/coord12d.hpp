#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include "canonical_hash.hpp"
#include "root_and_covenant.hpp"

namespace spectral::tesseract {

// ============================================================================
// Adaptive Sparse 12D Operational Coordinate Substrate (3 x 4-Axis Local Tiles)
// Implements Unified Universe Tesseract Ch. 3 (Eq. 3.1-3.10) + 66-Plane Inventory
// ============================================================================

inline constexpr uint32_t kNumDims        = 12;
inline constexpr uint32_t kNumTiles       = 3;  // T = ceil(12 / 4)
inline constexpr uint32_t kNumCoordPlanes = 66; // C(12, 2) = 66 homogeneous planes

enum class AxisKind : uint8_t {
    Local = 0, Partition = 1, Hierarchy = 2, Routing = 3, Locality = 4, Refinement = 5
};

enum class MatrixRole : uint8_t {
    ATTN_Q = 0, ATTN_K = 1, ATTN_V = 2, ATTN_O = 3,
    MOE_GATE = 4, MOE_UP = 5, MOE_DOWN = 6, MOE_ROUTER = 7,
    SHARED_GATE = 8, SHARED_UP = 9, SHARED_DOWN = 10,
    RMS_NORM = 11, EMBED = 12, LM_HEAD = 13, ENGRAM_TABLE = 14, OTHER = 15
};

enum class ResidencyTier : uint8_t {
    VRAM_HOT  = 0, // RX 6600 7.5 GiB (7,680 MiB) safe ceiling
    RAM_WARM  = 1, // 64 GB host DDR4 safe ceiling (56 GiB cap)
    NVME_COLD = 2  // NVMe slab-backed sparse storage
};

// Eq. 3.1: 11-field public axis descriptor
struct AxisDescriptor {
    uint8_t     id;
    const char* meaning;
    AxisKind    kind;
    const char* units;
    const char* frame;
    uint32_t    range_min;
    uint32_t    range_max;
    const char* provenance;
    const char* law;
    uint32_t    storage_cost_bytes;
    const char* projection_rule;
    const char* eval_criterion;
};

inline const std::array<AxisDescriptor, kNumDims>& canonical_axis_schema_v9() noexcept {
    static constexpr std::array<AxisDescriptor, kNumDims> kSchema = {{
        { 1, "layer_id",              AxisKind::Local,      "index",   "deepseek_v41_backbone", 0, 39,    "config.json",         "immutable_layer_id",        2, "retain_verbatim", "exact_id" },
        { 2, "expert_id",             AxisKind::Local,      "index",   "deepseek_v41_moe",      0, 384,   "index.json",          "zero_pruning_covenant",     2, "retain_verbatim", "exact_id" },
        { 3, "matrix_role",           AxisKind::Local,      "enum",    "transformer_graph",     0, 15,    "tensor_name",         "structural_role_only",      1, "retain_verbatim", "exact_id" },
        { 4, "tile_block",            AxisKind::Local,      "tile64",  "row_alignment",         0, 65535, "sstr_layout",         "64b_aligned_tile",          2, "retain_verbatim", "exact_id" },
        { 5, "shard_id",              AxisKind::Partition,  "shard",   "safetensors_48",        0, 47,    "index.json",          "deterministic_partition",   1, "omit_with_receipt", "io_locality" },
        { 6, "precision_tier_bpw",    AxisKind::Partition,  "tier",    "cptc_rate_ladder",      0, 7,     "bake_policy",         "codec_rate_bound",          1, "omit_with_receipt", "snr_vs_bpw" },
        { 7, "alphaq_regime",         AxisKind::Hierarchy,  "bucket",  "htsr_esd_hill",         0, 3,     "alphaq_telemetry",    "acyclic_regime_tag",        1, "omit_with_receipt", "tail_snr" },
        { 8, "engram_bank",           AxisKind::Hierarchy,  "bank",    "engram_memory_tier",    0, 3,     "config.json",         "acyclic_bank_containment",  1, "omit_with_receipt", "code_ppl" },
        { 9, "residency_tier",        AxisKind::Locality,   "tier",    "hw_memory_hierarchy",   0, 2,     "route_authority",     "relocation_preserves_id",   1, "omit_with_receipt", "vram_ram_cap" },
        {10, "lru_epoch",             AxisKind::Locality,   "epoch",   "logical_clock",         0, 65535, "scheduler",           "eviction_preserves_id",     2, "omit_with_receipt", "hit_rate" },
        {11, "bivector_plane_budget", AxisKind::Routing,    "planes",  "so12_so16_bivector",    0, 66,    "delta_d_gate",        "proposes_locality_only",    1, "omit_with_receipt", "delta_snr_ns" },
        {12, "refinement_pass",       AxisKind::Refinement, "pass",    "residual_refinement",   0, 3,     "bake_policy",         "declared_loss_contract",    1, "omit_with_receipt", "w_cos_gain" }
    }};
    return kSchema;
}

inline Digest256 canonical_coord_schema_digest_v9() {
    CanonicalWriter w;
    for (const auto& ax : canonical_axis_schema_v9()) {
        w.put_u8(ax.id);
        w.put_str(ax.meaning);
        w.put_u8(static_cast<uint8_t>(ax.kind));
        w.put_str(ax.units);
        w.put_str(ax.frame);
        w.put_u32(ax.range_min);
        w.put_u32(ax.range_max);
        w.put_str(ax.provenance);
        w.put_str(ax.law);
        w.put_u32(ax.storage_cost_bytes);
        w.put_str(ax.projection_rule);
        w.put_str(ax.eval_criterion);
    }
    return Sha256::hash_typed("spectral.coord_schema_12d.v9", w.view());
}

inline const std::array<AxisDescriptor, kNumDims>& canonical_axis_schema_v12() noexcept {
    static constexpr std::array<AxisDescriptor, kNumDims> kSchemaV12 = {{
        { 1, "layer_id",              AxisKind::Local,      "index",   "deepseek_v41_backbone", 0, 42,    "config.json",         "immutable_layer_id",        2, "retain_verbatim", "exact_id" },
        { 2, "expert_id",             AxisKind::Local,      "index",   "deepseek_v41_moe",      0, 384,   "index.json",          "zero_pruning_covenant",     2, "retain_verbatim", "exact_id" },
        { 3, "matrix_role",           AxisKind::Local,      "enum",    "transformer_graph",     0, 15,    "tensor_name",         "structural_role_only",      1, "retain_verbatim", "exact_id" },
        { 4, "tile_block",            AxisKind::Local,      "tile64",  "row_alignment",         0, 65535, "sstr_layout",         "64b_aligned_tile",          2, "retain_verbatim", "exact_id" },
        { 5, "shard_id",              AxisKind::Partition,  "shard",   "safetensors_48",        0, 47,    "index.json",          "deterministic_partition",   1, "omit_with_receipt", "io_locality" },
        { 6, "precision_tier_bpw",    AxisKind::Partition,  "codec",   "v12_codec_ladder_0_18", 0, 18,    "bake_policy",         "codec_rate_bound",          1, "omit_with_receipt", "snr_vs_bpw" },
        { 7, "alphaq_regime",         AxisKind::Hierarchy,  "bucket",  "rmt_oinfo_regime",      0, 3,     "spectral_linalg",     "acyclic_regime_tag",        1, "omit_with_receipt", "tail_snr" },
        { 8, "engram_bank",           AxisKind::Hierarchy,  "bank",    "engram_memory_tier",    0, 3,     "config.json",         "banned_from_vram",          1, "omit_with_receipt", "code_ppl" },
        { 9, "residency_tier",        AxisKind::Locality,   "tier",    "hw_memory_hierarchy",   0, 3,     "route_authority",     "relocation_preserves_id",   1, "omit_with_receipt", "vram_ram_cap" },
        {10, "lru_epoch",             AxisKind::Locality,   "epoch",   "logical_clock",         0, 65535, "scheduler",           "eviction_preserves_id",     2, "omit_with_receipt", "hit_rate" },
        {11, "bivector_plane_budget", AxisKind::Routing,    "planes",  "ortho_backend_0_6",     0, 66,    "orthogonal_op",       "proposes_locality_only",    1, "omit_with_receipt", "delta_snr_ns" },
        {12, "refinement_pass",       AxisKind::Refinement, "pass",    "residual_refinement",   0, 3,     "bake_policy",         "declared_loss_contract",    1, "omit_with_receipt", "w_cos_gain" }
    }};
    return kSchemaV12;
}

inline Digest256 canonical_coord_schema_digest_v12() {
    CanonicalWriter w;
    for (const auto& ax : canonical_axis_schema_v12()) {
        w.put_u8(ax.id);
        w.put_str(ax.meaning);
        w.put_u8(static_cast<uint8_t>(ax.kind));
        w.put_str(ax.units);
        w.put_str(ax.frame);
        w.put_u32(ax.range_min);
        w.put_u32(ax.range_max);
        w.put_str(ax.provenance);
        w.put_str(ax.law);
        w.put_u32(ax.storage_cost_bytes);
        w.put_str(ax.projection_rule);
        w.put_str(ax.eval_criterion);
    }
    return Sha256::hash_typed("spectral.coord_schema_12d.v12", w.view());
}

#pragma pack(push, 1)
struct Coord12D {
    // Tile 1 (Axes 1-4: Local)
    uint16_t layer_id    = 0;
    uint16_t expert_id   = 384; // 0..383 routed, 384 dense/shared
    uint8_t  matrix_role = 15;
    uint16_t tile_block  = 0;

    // Tile 2 (Axes 5-8: Partition / Hierarchy)
    uint8_t  shard_id           = 0;
    uint8_t  precision_tier_bpw = 0;
    uint8_t  alphaq_regime      = 1;
    uint8_t  engram_bank        = 0;

    // Tile 3 (Axes 9-12: Locality / Routing / Refinement)
    uint8_t  residency_tier        = 1;
    uint16_t lru_epoch             = 0;
    uint8_t  bivector_plane_budget = 0;
    uint8_t  refinement_pass       = 0;

    uint32_t get_axis(uint8_t axis_1_to_12) const noexcept {
        switch (axis_1_to_12) {
            case 1:  return layer_id;
            case 2:  return expert_id;
            case 3:  return matrix_role;
            case 4:  return tile_block;
            case 5:  return shard_id;
            case 6:  return precision_tier_bpw;
            case 7:  return alphaq_regime;
            case 8:  return engram_bank;
            case 9:  return residency_tier;
            case 10: return lru_epoch;
            case 11: return bivector_plane_budget;
            case 12: return refinement_pass;
            default: return 0;
        }
    }

    // 12-bit vertex signature for O(1) hypercube bit-flip neighbor queries (Eq. 3.2)
    uint16_t hypercube_vertex_mask() const noexcept {
        uint16_t m = 0;
        if (layer_id != 0)              m |= (1u << 0);
        if (expert_id != 384)           m |= (1u << 1);
        if (matrix_role != 0)           m |= (1u << 2);
        if (tile_block != 0)            m |= (1u << 3);
        if (shard_id != 0)              m |= (1u << 4);
        if (precision_tier_bpw != 0)    m |= (1u << 5);
        if (alphaq_regime != 0)         m |= (1u << 6);
        if (engram_bank != 0)           m |= (1u << 7);
        if (residency_tier != 0)        m |= (1u << 8);
        if (lru_epoch != 0)             m |= (1u << 9);
        if (bivector_plane_budget != 0) m |= (1u << 10);
        if (refinement_pass != 0)       m |= (1u << 11);
        return m;
    }

    bool validate_ranges(std::string& err_out) const {
        const auto& schema = canonical_axis_schema_v9();
        for (uint8_t ax = 1; ax <= kNumDims; ++ax) {
            uint32_t v = get_axis(ax);
            if (v < schema[ax - 1].range_min || v > schema[ax - 1].range_max) {
                err_out = std::string("axis_out_of_range:") + schema[ax - 1].meaning;
                return false;
            }
        }
        return true;
    }
};
#pragma pack(pop)

// O(1) axial neighbor & Gray-code traversal (Ch. 3.3)
inline constexpr uint16_t axial_neighbor_12d(uint16_t vertex_x, uint8_t axis_0_to_11) noexcept {
    return static_cast<uint16_t>((vertex_x ^ (1u << axis_0_to_11)) & 0x0FFFu);
}
inline constexpr uint16_t gray_encode_12d(uint16_t ordinal) noexcept {
    return static_cast<uint16_t>((ordinal ^ (ordinal >> 1)) & 0x0FFFu);
}
inline constexpr uint16_t gray_decode_12d(uint16_t g) noexcept {
    g ^= static_cast<uint16_t>(g >> 8);
    g ^= static_cast<uint16_t>(g >> 4);
    g ^= static_cast<uint16_t>(g >> 2);
    g ^= static_cast<uint16_t>(g >> 1);
    return static_cast<uint16_t>(g & 0x0FFFu);
}

// 4D fallback projection pi_S (Tile 1 only, Eq. 3.8): declares omitted axes 5..12
struct Coord4DProjection {
    uint64_t  stable_tensor_id  = 0;
    uint16_t  layer_id          = 0;
    uint16_t  expert_id         = 384;
    uint8_t   matrix_role       = 15;
    uint16_t  tile_block        = 0;
    uint16_t  omitted_axes_mask = 0x0FF0u; // bits 4..11 omitted (axes 5..12)
    Digest256 source_root_head;
    Digest256 output_digest;
};

struct HotStateAccounting {
    uint64_t identity_records_I      = 0;
    uint64_t active_vertices_A       = 0;
    uint64_t active_entries_EA       = 0;
    uint32_t materialized_tiles_T    = 0;
    uint64_t vram_resident_bytes     = 0;
    uint64_t ram_resident_bytes      = 0;
    uint64_t nvme_mapped_bytes       = 0;
    uint64_t metadata_overhead_bytes = 0;
};

// Bounded sparse resident store: hot storage = O(I + A + E_A + T), fails closed on cap breach
class SparseCoordStore {
public:
    explicit SparseCoordStore(const ResourceEnvelope& env) noexcept : env_(env) {}

    bool admit_resident(uint64_t stable_id, const Coord12D& c,
                        uint64_t resident_bytes, std::string& err_out) {
        if (!c.validate_ranges(err_out)) return false;
        if (c.engram_bank > 0 && static_cast<ResidencyTier>(c.residency_tier) == ResidencyTier::VRAM_HOT) {
            err_out = "engram_banned_from_vram";
            return false;
        }

        const bool exists = active_entries_.contains(stable_id);
        if (!exists && active_entries_.size() >= env_.max_active_entries) {
            err_out = "max_active_entries_exceeded";
            return false;
        }
        const uint16_t vtx = c.hypercube_vertex_mask();
        const bool new_vtx = !vertex_refcount_.contains(vtx);
        if (new_vtx && vertex_refcount_.size() >= env_.max_active_vertices) {
            err_out = "max_active_vertices_exceeded";
            return false;
        }

        // Compute prospective tier bytes without mutating state yet (fail-closed)
        uint64_t next_vram = acct_.vram_resident_bytes;
        uint64_t next_ram  = acct_.ram_resident_bytes;
        uint64_t next_nvme = acct_.nvme_mapped_bytes;
        if (exists) {
            uint64_t old_b = active_bytes_[stable_id];
            auto old_t = static_cast<ResidencyTier>(active_entries_[stable_id].residency_tier);
            if (old_t == ResidencyTier::VRAM_HOT) next_vram -= old_b;
            else if (old_t == ResidencyTier::RAM_WARM) next_ram -= old_b;
            else next_nvme -= old_b;
        }
        auto new_t = static_cast<ResidencyTier>(c.residency_tier);
        if (new_t == ResidencyTier::VRAM_HOT) next_vram += resident_bytes;
        else if (new_t == ResidencyTier::RAM_WARM) next_ram += resident_bytes;
        else next_nvme += resident_bytes;

        if (next_vram > env_.max_vram_bytes) {
            err_out = "vram_budget_exceeded";
            return false;
        }
        if (next_ram > env_.max_ram_bytes) {
            err_out = "ram_budget_exceeded";
            return false;
        }

        // Commit atomically
        if (exists) {
            uint16_t old_vtx = active_entries_[stable_id].hypercube_vertex_mask();
            auto it = vertex_refcount_.find(old_vtx);
            if (it != vertex_refcount_.end() && --(it->second) == 0) vertex_refcount_.erase(it);
        }
        active_entries_[stable_id] = c;
        active_bytes_[stable_id]   = resident_bytes;
        known_identities_[stable_id] = true;
        vertex_refcount_[vtx]++;

        acct_.vram_resident_bytes     = next_vram;
        acct_.ram_resident_bytes      = next_ram;
        acct_.nvme_mapped_bytes       = next_nvme;
        acct_.identity_records_I      = known_identities_.size();
        acct_.active_entries_EA       = active_entries_.size();
        acct_.active_vertices_A       = vertex_refcount_.size();
        acct_.materialized_tiles_T    = active_entries_.empty() ? 0u : kNumTiles;
        acct_.metadata_overhead_bytes = active_entries_.size() * (sizeof(Coord12D) + 16) +
                                        vertex_refcount_.size() * 16;
        return true;
    }

    // Evicts hot bytes while preserving stable identity record (Ch. 8.1)
    bool evict_resident(uint64_t stable_id) noexcept {
        auto it = active_entries_.find(stable_id);
        if (it == active_entries_.end()) return false;
        uint64_t b = active_bytes_[stable_id];
        auto t = static_cast<ResidencyTier>(it->second.residency_tier);
        if (t == ResidencyTier::VRAM_HOT) acct_.vram_resident_bytes -= b;
        else if (t == ResidencyTier::RAM_WARM) acct_.ram_resident_bytes -= b;
        else acct_.nvme_mapped_bytes -= b;

        uint16_t vtx = it->second.hypercube_vertex_mask();
        auto vit = vertex_refcount_.find(vtx);
        if (vit != vertex_refcount_.end() && --(vit->second) == 0) vertex_refcount_.erase(vit);

        active_entries_.erase(it);
        active_bytes_.erase(stable_id);
        acct_.active_entries_EA    = active_entries_.size();
        acct_.active_vertices_A    = vertex_refcount_.size();
        acct_.materialized_tiles_T = active_entries_.empty() ? 0u : kNumTiles;
        return true;
    }

    bool relocate_tier(uint64_t stable_id, ResidencyTier new_tier, std::string& err_out) {
        auto it = active_entries_.find(stable_id);
        if (it == active_entries_.end()) {
            err_out = "unknown_stable_id";
            return false;
        }
        Coord12D updated = it->second;
        updated.residency_tier = static_cast<uint8_t>(new_tier);
        return admit_resident(stable_id, updated, active_bytes_[stable_id], err_out);
    }

    // Non-visual paged query across ANY axis 1..12 (required by F5)
    std::vector<uint64_t> query_by_axis(uint8_t axis_1_to_12, uint32_t value,
                                        size_t page_limit, uint64_t cursor_after = 0) const {
        std::vector<uint64_t> matched;
        for (const auto& [id, coord] : active_entries_) {
            if (id > cursor_after && coord.get_axis(axis_1_to_12) == value) {
                matched.push_back(id);
            }
        }
        std::sort(matched.begin(), matched.end());
        if (matched.size() > page_limit) matched.resize(page_limit);
        return matched;
    }

    std::vector<uint16_t> active_axial_neighbors(uint16_t vertex_x) const {
        std::vector<uint16_t> out;
        for (uint8_t ax = 0; ax < kNumDims; ++ax) {
            uint16_t nb = axial_neighbor_12d(vertex_x, ax);
            if (vertex_refcount_.contains(nb)) out.push_back(nb);
        }
        return out;
    }

    Coord4DProjection project_tile1(uint64_t stable_id, const Digest256& root_head) const {
        auto it = active_entries_.find(stable_id);
        if (it == active_entries_.end()) {
            throw std::out_of_range("SparseCoordStore::project_tile1: unknown stable_id");
        }
        const auto& c = it->second;
        Coord4DProjection p;
        p.stable_tensor_id  = stable_id;
        p.layer_id          = c.layer_id;
        p.expert_id         = c.expert_id;
        p.matrix_role       = c.matrix_role;
        p.tile_block        = c.tile_block;
        p.omitted_axes_mask = 0x0FF0u;
        p.source_root_head  = root_head;
        CanonicalWriter w;
        w.put_u64(p.stable_tensor_id);
        w.put_u16(p.layer_id);
        w.put_u16(p.expert_id);
        w.put_u8(p.matrix_role);
        w.put_u16(p.tile_block);
        w.put_u16(p.omitted_axes_mask);
        w.put_digest(p.source_root_head);
        p.output_digest = Sha256::hash_typed("spectral.coord_proj_4d.v9", w.view());
        return p;
    }

    const HotStateAccounting& accounting() const noexcept { return acct_; }

private:
    ResourceEnvelope env_;
    HotStateAccounting acct_{};
    std::unordered_map<uint64_t, Coord12D> active_entries_;
    std::unordered_map<uint64_t, uint64_t> active_bytes_;
    std::unordered_map<uint64_t, bool>     known_identities_;
    std::unordered_map<uint16_t, uint32_t> vertex_refcount_;
};

} // namespace spectral::tesseract
