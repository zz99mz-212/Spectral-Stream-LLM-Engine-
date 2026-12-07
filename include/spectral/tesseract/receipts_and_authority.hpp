#pragma once
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include "canonical_hash.hpp"
#include "coord12d.hpp"
#include "root_and_covenant.hpp"

namespace spectral::tesseract {

// ============================================================================
// Durable Receipts, Five Authority Separations, Quarantine & Backend Parity
// Implements Unified Universe Tesseract Axiom 2.3, 2.6, 2.7, Table 4.1, Ch. 5.6-5.9
// ============================================================================

enum class ArtifactState : uint8_t {
    CANDIDATE   = 0, // Emitted by spectral-bake; non-authoritative until promoted
    PROMOTED    = 1, // Admitted by Promotion ceremony with rollback pointer
    REVOKED     = 2,
    QUARANTINED = 3
};

enum class ExecutedBackend : uint8_t {
    SCALAR_CPU_REF = 0,
    AVX2_FMA       = 1,
    VULKAN_RDNA2   = 2
};

inline const char* backend_name(ExecutedBackend b) noexcept {
    switch (b) {
        case ExecutedBackend::SCALAR_CPU_REF: return "SCALAR_CPU_REF";
        case ExecutedBackend::AVX2_FMA:       return "AVX2_FMA";
        case ExecutedBackend::VULKAN_RDNA2:   return "VULKAN_RDNA2";
    }
    return "UNKNOWN";
}

enum class MaturityLevel : uint8_t { C0 = 0, C1 = 1, C2 = 2, C3 = 3, C4 = 4, C5 = 5 };

enum class QuarantineReason : uint8_t {
    NONE                 = 0,
    TAMPERED_DIGEST      = 1,
    STALE_ROOT_HEAD      = 2,
    REVOKED_EPOCH        = 3,
    TRUNCATED_PAYLOAD    = 4,
    BUDGET_EXCEEDED      = 5,
    PARITY_DIVERGENCE    = 6,
    REPLAY_DIVERGENCE    = 7,
    CANCELLED_PRE_COMMIT = 8
};

enum class AuthorityRole : uint8_t {
    CONTEXT   = 0,
    FACT      = 1,
    ROUTE     = 2,
    BAKE      = 3,
    PROMOTION = 4
};

// Process-local non-copyable capability token (Axiom 2.3: serialized bytes never grant authority)
class CapabilityToken {
public:
    CapabilityToken(const CapabilityToken&) = delete;
    CapabilityToken& operator=(const CapabilityToken&) = delete;
    CapabilityToken(CapabilityToken&&) noexcept = default;
    CapabilityToken& operator=(CapabilityToken&&) noexcept = default;

    AuthorityRole role() const noexcept { return role_; }
    const Digest256& bound_root() const noexcept { return root_head_; }
    uint64_t revocation_epoch() const noexcept { return revocation_epoch_; }

private:
    friend class AuthorityIssuer;
    CapabilityToken(AuthorityRole r, Digest256 root, uint64_t rev_epoch) noexcept
        : role_(r), root_head_(root), revocation_epoch_(rev_epoch) {}

    AuthorityRole role_;
    Digest256     root_head_;
    uint64_t      revocation_epoch_;
};

class AuthorityIssuer {
public:
    explicit AuthorityIssuer(const UniverseRoot& root) noexcept : live_root_(root) {}

    CapabilityToken grant(AuthorityRole role) const noexcept {
        return CapabilityToken(role, live_root_.root_head(), live_root_.revocation_epoch);
    }

    // Revalidates pinned head + live revocation epoch at BOTH admission and publication (Ch. 8.3)
    bool revalidate(const CapabilityToken& tok, AuthorityRole required_role,
                    std::string& err_out) const noexcept {
        if (tok.role() != required_role) {
            err_out = "authority_role_mismatch";
            return false;
        }
        if (tok.bound_root() != live_root_.root_head()) {
            err_out = "stale_root_head";
            return false;
        }
        if (tok.revocation_epoch() != live_root_.revocation_epoch) {
            err_out = "revocation_epoch_stale";
            return false;
        }
        return true;
    }

    void advance_epoch(uint64_t new_logical_epoch) noexcept {
        live_root_.logical_epoch = new_logical_epoch;
    }
    void advance_revocation_epoch() noexcept { ++live_root_.revocation_epoch; }
    const UniverseRoot& live_root() const noexcept { return live_root_; }

private:
    UniverseRoot live_root_;
};

// Axiom 2.6: Durable Loss Receipt for every compressed/projected tensor
struct TensorLossReceipt {
    Digest256 source_digest;
    Digest256 output_digest;
    uint8_t   codec_id         = 0;
    uint8_t   codec_version    = 9;
    uint8_t   executed_backend = 0;
    uint8_t   disentangle_mode = 0;
    float     effective_bpw    = 0.0f;
    float     snr_db           = 0.0f;
    float     w_cos            = 0.0f;
    float     max_abs_err      = 0.0f;
    float     parity_abs_err   = 0.0f;
    uint64_t  payload_bytes    = 0;
    uint64_t  elapsed_us       = 0;
};

// Ch. 5.8: Executed-Backend Evidence Record (CPU Reference Before Acceleration)
struct KernelEvidenceRecord {
    std::string     kernel_name;
    ExecutedBackend requested_backend = ExecutedBackend::AVX2_FMA;
    ExecutedBackend executed_backend  = ExecutedBackend::SCALAR_CPU_REF;
    bool            fallback_occurred = false;
    bool            parity_verified   = false;
    float           max_abs_diff_vs_ref = 0.0f;
    float           parity_tolerance    = 1e-4f;
    double          elapsed_us          = 0.0;
    uint64_t        bytes_transferred   = 0;
    MaturityLevel   maturity            = MaturityLevel::C1;
    Digest256       module_digest;

    std::string to_json() const {
        std::ostringstream os;
        os << std::fixed << std::setprecision(6)
           << "{\"kernel\":\"" << kernel_name << "\","
           << "\"requested\":\"" << backend_name(requested_backend) << "\","
           << "\"executed\":\"" << backend_name(executed_backend) << "\","
           << "\"fallback\":" << (fallback_occurred ? "true" : "false") << ","
           << "\"parity_verified\":" << (parity_verified ? "true" : "false") << ","
           << "\"max_abs_diff\":" << max_abs_diff_vs_ref << ","
           << "\"elapsed_us\":" << elapsed_us << ","
           << "\"maturity\":\"C" << static_cast<int>(maturity) << "\","
           << "\"module_digest\":\"" << module_digest.to_hex() << "\"}";
        return os.str();
    }
};

// Ch. 5.9: Candidate bake receipt (emitted by BAKE authority; grants ZERO serving authority)
struct BakeCandidateReceipt {
    uint32_t          schema_version = 9;
    ArtifactState     state          = ArtifactState::CANDIDATE;
    InheritanceBundle inherited;
    Digest256         candidate_archive_digest;
    Digest256         candidate_merkle_root;
    uint32_t          tensors_baked     = 0;
    uint64_t          raw_input_bytes   = 0;
    uint64_t          sstr_output_bytes = 0;
    ExecutedBackend   backend           = ExecutedBackend::AVX2_FMA;
    bool              cancelled         = false;
    bool              complete          = false;
};

// Ch. 5.9: Promotion Receipt (emitted ONLY by PROMOTION authority after verification)
struct PromotionReceipt {
    uint32_t      schema_version = 9;
    ArtifactState state          = ArtifactState::PROMOTED;
    Digest256     root_head;
    Digest256     covenant_head;
    Digest256     candidate_archive_digest;
    Digest256     previous_promoted_head; // Rollback pointer
    uint64_t      revocation_epoch = 1;
    double        dense_mean_w_cos = 0.0;
    double        moe_mean_w_cos   = 0.0;
    double        moe_mean_snr_db  = 0.0;
    double        max_parity_err   = 0.0;
    bool          zero_pruning_verified = false;
    bool          budget_verified       = false;
    Digest256     receipt_digest;

    Digest256 compute_digest() const {
        CanonicalWriter w;
        w.put_u32(schema_version);
        w.put_u8(static_cast<uint8_t>(state));
        w.put_digest(root_head);
        w.put_digest(covenant_head);
        w.put_digest(candidate_archive_digest);
        w.put_digest(previous_promoted_head);
        w.put_u64(revocation_epoch);
        w.put_f64(dense_mean_w_cos);
        w.put_f64(moe_mean_w_cos);
        w.put_f64(moe_mean_snr_db);
        w.put_f64(max_parity_err);
        w.put_u8(zero_pruning_verified ? 1u : 0u);
        w.put_u8(budget_verified ? 1u : 0u);
        return Sha256::hash_typed("spectral.promotion_receipt.v9", w.view());
    }
};

struct QuarantineReceipt {
    QuarantineReason reason = QuarantineReason::NONE;
    Digest256        expected_digest;
    Digest256        observed_digest;
    std::string      artifact_path;
    std::string      failing_tensor_name;
    std::string      detail;
};

// NASA NPR 7150.2D Kill-Switch Gate & Technical Performance Measure (TPM) Margin Receipts
struct KsGateReceipt {
    bool ks1_passed = false; // Gaussian control oracle
    bool ks2_passed = false; // Single-layer OOS >= 0.968 / >= 12 dB / KL <= 0.05
    bool ks3_passed = false; // >= +1.0 dB over SVD and Quant/Prune
    bool ks4_passed = false; // 12-layer cascade L12_cos >= 0.90, L12_KL <= 0.15
    bool ks5_passed = false; // Same-layer MoE pool >= +1.0 dB over QAW1-CD

    bool all_single_layer_passed() const noexcept { return ks1_passed && ks2_passed && ks3_passed; }
    bool all_passed() const noexcept { return ks1_passed && ks2_passed && ks3_passed && ks4_passed && ks5_passed; }
};

// USLA-v2 ("SLOP" v2) Per-Token Tesseract Projection & Collapse Receipt (POD, 0 heap allocs!)
struct LoopCollapseReceipt {
    uint16_t window_start                = 0u;
    uint16_t window_end                  = 0u;
    uint8_t  passes_executed             = 1u;
    uint8_t  num_branches                = 1u;
    uint8_t  floquet_period              = 1u;
    uint8_t  tunnel_triggered            = 0u;
    uint8_t  tunnel_accepted             = 0u;
    uint8_t  halted_by_syntergy          = 0u;
    uint16_t omitted_axes_mask           = 0x0FF0u; // Axes 5..12 projected down to 1D residual stream
    float    initial_syntergy_R          = 1.0f;    // Kuramoto order parameter R_syn at pass 0
    float    final_syntergy_R            = 1.0f;    // Kuramoto order parameter R_syn at collapse
    float    min_branch_cos              = 1.0f;    // Pairwise branch diversity check (LKS-3 anti-illusion)
    float    omitted_interference_energy = 0.0f;    // ||Psi^(K)||_F^2 / M - ||h_out||_2^2 >= 0
    float    effective_loop_cd_alpha     = 0.0f;    // Syntergy-modulated LoopCD strength
    float    pre_tunnel_score            = 0.0f;
    float    post_tunnel_score           = 0.0f;

    Digest256 canonical_digest() const {
        CanonicalWriter w;
        w.put_u16(window_start);
        w.put_u16(window_end);
        w.put_u8(passes_executed);
        w.put_u8(num_branches);
        w.put_u8(floquet_period);
        w.put_u8(tunnel_triggered);
        w.put_u8(tunnel_accepted);
        w.put_u8(halted_by_syntergy);
        w.put_u16(omitted_axes_mask);
        w.put_f32(initial_syntergy_R);
        w.put_f32(final_syntergy_R);
        w.put_f32(min_branch_cos);
        w.put_f32(omitted_interference_energy);
        w.put_f32(effective_loop_cd_alpha);
        w.put_f32(pre_tunnel_score);
        w.put_f32(post_tunnel_score);
        return Sha256::hash_typed("spectral.usla_v2.loop_collapse_receipt", w.view());
    }
};

// USLA-v2 Locked 5 Loop Kill-Switch Gate Receipt (LKS-1..LKS-5)
struct LoopKsGateReceipt {
    bool lks1_identity_stability     = false; // K=1 exact (<1e-5), K=1..32 bounded norm, 0 allocs
    bool lks2_beats_v1_and_base      = false; // Strictly beats K=1 base & Inkling-v1 at equal bytes/FLOPs
    bool lks3_superposition_nonfake  = false; // Ablating branches/Kuramoto hurts; min_cos < 0.85; R_syn AUROC > 0.65
    bool lks4_floquet_tunnel_escape  = false; // Escapes local-min traps where v1 stalls, 0% regression on valid basins
    bool lks5_universal_3families    = false; // Zero-manual-wiring pass across DeepSeek, GQA, and SWA/Global topologies

    bool all_passed() const noexcept {
        return lks1_identity_stability && lks2_beats_v1_and_base &&
               lks3_superposition_nonfake && lks4_floquet_tunnel_escape &&
               lks5_universal_3families;
    }
};

struct Npr7150TpmMargins {
    static constexpr uint64_t kVramReserveMinBytes = 512ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t kRamReserveMinBytes  = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t kPhysicalVramBytes   = 8192ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t kPhysicalRamBytes    = 64ULL * 1024ULL * 1024ULL * 1024ULL;

    uint64_t vram_used_bytes = 0;
    uint64_t vram_cap_bytes  = RX6600_SAFE_VRAM_BYTES; // 7,680 MiB (512 MiB reserve)
    uint64_t ram_used_bytes  = 0;
    uint64_t ram_cap_bytes   = HOST_SAFE_RAM_BYTES;    // 56 GiB (8 GiB reserve)
    bool     engram_in_vram  = false;

    bool validate(std::string& err_out) const {
        if (engram_in_vram) {
            err_out = "tpm_engram_in_vram_forbidden";
            return false;
        }
        if (vram_cap_bytes > RX6600_SAFE_VRAM_BYTES || vram_used_bytes > vram_cap_bytes) {
            err_out = "tpm_vram_budget_exceeded";
            return false;
        }
        if (kPhysicalVramBytes - vram_used_bytes < kVramReserveMinBytes) {
            err_out = "tpm_vram_reserve_margin_breached";
            return false;
        }
        if (ram_cap_bytes > HOST_SAFE_RAM_BYTES || ram_used_bytes > ram_cap_bytes) {
            err_out = "tpm_ram_budget_exceeded";
            return false;
        }
        if (kPhysicalRamBytes - ram_used_bytes < kRamReserveMinBytes) {
            err_out = "tpm_ram_reserve_margin_breached";
            return false;
        }
        return true;
    }
};

struct FdirFaultReceipt {
    uint32_t    fault_code         = 0;
    std::string subsystem;
    std::string detail;
    bool        fallback_activated = false;
    bool        recovered          = false;
    uint64_t    timestamp_ns       = 0;
};

// Separate Promotion Ceremony: BAKE cannot promote; only PROMOTION token + CovenantPolicy + fail-closed budgets pass
inline bool execute_promotion_ceremony(
    const AuthorityIssuer& issuer,
    const CapabilityToken& promo_token,
    const CovenantPolicy& covenant,
    const ResourceEnvelope& root_env,
    const BakeCandidateReceipt& candidate,
    double dense_mean_w_cos,
    double moe_mean_w_cos,
    double moe_mean_snr_db,
    double max_parity_err,
    bool zero_pruning_verified,
    const Digest256& previous_promoted_head,
    PromotionReceipt& out_receipt,
    QuarantineReceipt& out_quarantine,
    const Npr7150TpmMargins* opt_tpm = nullptr,
    const KsGateReceipt* opt_ks = nullptr,
    const std::vector<Digest256>* opt_merkle_leaves = nullptr
) {
    out_receipt.budget_verified = false;
    std::string err;
    if (!issuer.revalidate(promo_token, AuthorityRole::PROMOTION, err)) {
        out_quarantine.reason = (err == "revocation_epoch_stale")
            ? QuarantineReason::REVOKED_EPOCH : QuarantineReason::STALE_ROOT_HEAD;
        out_quarantine.detail = err;
        return false;
    }
    if (!candidate.complete || candidate.cancelled) {
        out_quarantine.reason = QuarantineReason::CANCELLED_PRE_COMMIT;
        out_quarantine.detail = "candidate_incomplete_or_cancelled";
        return false;
    }
    if (!candidate.inherited.verify_exact_inheritance(issuer.live_root(), root_env, err)) {
        out_quarantine.reason = QuarantineReason::STALE_ROOT_HEAD;
        out_quarantine.detail = err;
        return false;
    }
    if (root_env.max_vram_bytes > RX6600_SAFE_VRAM_BYTES ||
        candidate.inherited.effective_envelope.max_vram_bytes > RX6600_SAFE_VRAM_BYTES ||
        candidate.sstr_output_bytes > root_env.max_vram_bytes + root_env.max_ram_bytes) {
        out_quarantine.reason = QuarantineReason::BUDGET_EXCEEDED;
        out_quarantine.detail = "resource_envelope_exceeds_hardware_cap";
        return false;
    }
    if (opt_tpm != nullptr && !opt_tpm->validate(err)) {
        out_quarantine.reason = QuarantineReason::BUDGET_EXCEEDED;
        out_quarantine.detail = err;
        return false;
    }
    if (opt_merkle_leaves != nullptr &&
        !verify_merkle_root(*opt_merkle_leaves, issuer.live_root().shard_merkle_root)) {
        out_quarantine.reason = QuarantineReason::TAMPERED_DIGEST;
        out_quarantine.detail = "merkle_root_verification_failed";
        return false;
    }
    if (covenant.zero_pruning_only && !zero_pruning_verified) {
        out_quarantine.reason = QuarantineReason::BUDGET_EXCEEDED;
        out_quarantine.detail = "covenant_zero_pruning_violated";
        return false;
    }
    if (dense_mean_w_cos < covenant.min_dense_w_cos ||
        moe_mean_w_cos < covenant.min_moe_w_cos ||
        moe_mean_snr_db < covenant.min_moe_snr_db) {
        out_quarantine.reason = QuarantineReason::PARITY_DIVERGENCE;
        out_quarantine.detail = "quality_floor_below_covenant";
        return false;
    }
    if (max_parity_err > covenant.max_parity_abs_err) {
        out_quarantine.reason = QuarantineReason::PARITY_DIVERGENCE;
        out_quarantine.detail = "cpu_ref_parity_exceeded";
        return false;
    }
    if (opt_ks != nullptr && (!opt_ks->ks1_passed || !opt_ks->ks3_passed)) {
        out_quarantine.reason = QuarantineReason::PARITY_DIVERGENCE;
        out_quarantine.detail = "ks_gate_receipt_failed";
        return false;
    }

    out_receipt.schema_version           = 12;
    out_receipt.state                    = ArtifactState::PROMOTED;
    out_receipt.root_head                = issuer.live_root().root_head();
    out_receipt.covenant_head            = covenant.canonical_digest();
    out_receipt.candidate_archive_digest = candidate.candidate_archive_digest;
    out_receipt.previous_promoted_head   = previous_promoted_head;
    out_receipt.revocation_epoch         = issuer.live_root().revocation_epoch;
    out_receipt.dense_mean_w_cos         = dense_mean_w_cos;
    out_receipt.moe_mean_w_cos           = moe_mean_w_cos;
    out_receipt.moe_mean_snr_db          = moe_mean_snr_db;
    out_receipt.max_parity_err           = max_parity_err;
    out_receipt.zero_pruning_verified    = zero_pruning_verified;
    out_receipt.budget_verified          = true;
    out_receipt.receipt_digest           = out_receipt.compute_digest();
    return true;
}

} // namespace spectral::tesseract
