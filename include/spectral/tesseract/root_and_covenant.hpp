#pragma once
#include <cstdint>
#include <string>
#include "canonical_hash.hpp"

namespace spectral::tesseract {

// ============================================================================
// Unique Canonical Root, Covenant Policy & Monotone Inheritance Bundle
// Implements Unified Universe Tesseract Axioms 2.1, 2.2 & Ch. 4.1-4.5
// ============================================================================

inline constexpr uint64_t RX6600_SAFE_VRAM_BYTES = 7680ULL * 1024ULL * 1024ULL; // 7.5 GiB strict ceiling
inline constexpr uint64_t HOST_SAFE_RAM_BYTES    = 56ULL * 1024ULL * 1024ULL * 1024ULL; // 56 GiB DDR4 cap

struct ResourceEnvelope {
    uint64_t max_vram_bytes          = RX6600_SAFE_VRAM_BYTES; // RX 6600 7.5 GiB (7,680 MiB) safe ceiling
    uint64_t max_ram_bytes           = HOST_SAFE_RAM_BYTES;    // 64 GB host DDR4 safe ceiling (56 GiB)
    uint64_t max_decode_arena_bytes  = 64ULL * 1024ULL * 1024ULL;
    uint64_t max_nvme_inflight_bytes = 256ULL * 1024ULL * 1024ULL;
    uint32_t max_active_vertices     = 4096;
    uint32_t max_active_entries      = 16384;
    uint32_t max_threads             = 16;
    uint32_t cancel_poll_interval    = 64;

    Digest256 canonical_digest() const {
        CanonicalWriter w;
        w.put_u64(max_vram_bytes);
        w.put_u64(max_ram_bytes);
        w.put_u64(max_decode_arena_bytes);
        w.put_u64(max_nvme_inflight_bytes);
        w.put_u32(max_active_vertices);
        w.put_u32(max_active_entries);
        w.put_u32(max_threads);
        w.put_u32(cancel_poll_interval);
        return Sha256::hash_typed("spectral.resource_envelope.v9", w.view());
    }

    // Ch. 4.2: Monotone restriction — child may narrow limits, never widen
    bool is_narrowed_from(const ResourceEnvelope& parent) const noexcept {
        return max_vram_bytes          <= parent.max_vram_bytes &&
               max_ram_bytes           <= parent.max_ram_bytes &&
               max_decode_arena_bytes  <= parent.max_decode_arena_bytes &&
               max_nvme_inflight_bytes <= parent.max_nvme_inflight_bytes &&
               max_active_vertices     <= parent.max_active_vertices &&
               max_active_entries      <= parent.max_active_entries &&
               max_threads             <= parent.max_threads &&
               cancel_poll_interval    <= parent.cancel_poll_interval;
    }
};

struct CovenantPolicy {
    uint32_t schema_version      = 12;
    bool     zero_pruning_only   = true;  // Enforces reap_keep_ratio == 1.0 (all 384 experts)
    float    min_dense_w_cos     = 0.990f;
    float    min_moe_w_cos       = 0.940f;
    float    min_moe_snr_db      = 10.0f;
    float    max_parity_abs_err  = 1e-4f; // CPU scalar ref vs AVX2/Vulkan
    uint64_t allowed_codecs_mask = 0x7FFFFULL; // Bits 0..18 (all 19 v12 formats)
    uint64_t revocation_epoch    = 1;

    bool is_codec_allowed(uint8_t fmt_id) const noexcept {
        return fmt_id < 64u && ((allowed_codecs_mask >> fmt_id) & 1ULL) != 0ULL;
    }

    Digest256 canonical_digest() const {
        CanonicalWriter w;
        w.put_u32(schema_version);
        w.put_u8(zero_pruning_only ? 1u : 0u);
        w.put_f32(min_dense_w_cos);
        w.put_f32(min_moe_w_cos);
        w.put_f32(min_moe_snr_db);
        w.put_f32(max_parity_abs_err);
        w.put_u64(allowed_codecs_mask);
        w.put_u64(revocation_epoch);
        return Sha256::hash_typed("spectral.covenant_policy.v12", w.view());
    }
};

struct UniverseRoot {
    uint32_t  schema_version = 12;
    uint64_t  logical_epoch  = 1;
    Digest256 source_index_digest;
    Digest256 covenant_head;
    Digest256 resource_envelope_head;
    Digest256 coord_schema_digest;
    Digest256 shard_merkle_root;
    uint64_t  revocation_epoch = 1;

    Digest256 root_head() const {
        CanonicalWriter w;
        w.put_u32(schema_version);
        w.put_u64(logical_epoch);
        w.put_digest(source_index_digest);
        w.put_digest(covenant_head);
        w.put_digest(resource_envelope_head);
        w.put_digest(coord_schema_digest);
        w.put_digest(shard_merkle_root);
        w.put_u64(revocation_epoch);
        return Sha256::hash_typed("spectral.universe_root.v9", w.view());
    }
};

struct InheritanceBundle {
    Digest256        root_head;
    Digest256        covenant_head;
    Digest256        resource_envelope_head;
    Digest256        coord_schema_digest;
    Digest256        source_index_digest;
    uint64_t         revocation_epoch = 0;
    ResourceEnvelope effective_envelope;

    bool verify_exact_inheritance(const UniverseRoot& live_root,
                                  const ResourceEnvelope& root_env,
                                  std::string& err_out) const noexcept {
        if (root_head != live_root.root_head()) {
            err_out = "stale_root_head";
            return false;
        }
        if (covenant_head != live_root.covenant_head) {
            err_out = "covenant_head_mismatch";
            return false;
        }
        if (resource_envelope_head != live_root.resource_envelope_head) {
            err_out = "resource_envelope_head_mismatch";
            return false;
        }
        if (coord_schema_digest != live_root.coord_schema_digest) {
            err_out = "coord_schema_digest_mismatch";
            return false;
        }
        if (source_index_digest != live_root.source_index_digest) {
            err_out = "source_index_digest_mismatch";
            return false;
        }
        if (revocation_epoch != live_root.revocation_epoch) {
            err_out = "revocation_epoch_stale";
            return false;
        }
        if (!effective_envelope.is_narrowed_from(root_env)) {
            err_out = "resource_envelope_widened";
            return false;
        }
        return true;
    }
};

} // namespace spectral::tesseract
