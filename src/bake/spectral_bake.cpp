// Spectral-Stream-CPP v12.0: Unified Streaming Baker (`StreamingBaker`), Multi-Shard Probe,
// Zero-Decompression Merger & 5-Metric Honest Auditor (`HonestAuditor`).
//
// v12.0 Modes (--mode):
//   qaw-v12 (DEFAULT) : Ridge-Q-AWSVD v12 (QAW1-CD + E8 + H-QUBO + Norm-Fold) via StreamingBaker
//   qawm / sub-qawm   : Shared-Basis MoE (QWM1/QWE1) with Spectral Laplacian clustering
//   mobe              : MoE Basis Expansion (MoBE) via StreamingBaker
//   mpo-v12           : Full-Rank Activation-Whitened MPO2 (EinSort + Quantized MERA-MPO)
//   plasma-v12        : PlasmaPhase + Sherry ternary v12 profile via StreamingBaker
//   leech-v12         : 24D Leech Lattice LLVQ (L24V) via StreamingBaker
//   cptc-v12          : CPTC v12 profile via StreamingBaker
//   frontier-loop     : RevDEQ / Cross-Depth Loop v12 via StreamingBaker
//   gkp-v11 / v11     : Legacy v11.0 Unified GKP baker (backward-compatible)
//   butterfly-v10     : Legacy v10.0 ButterflyMoE baker (backward-compatible)
//   cptc / frontier   : Legacy v8.0 CPTC / v7.0 Frontier bakers (backward-compatible)

#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

#include "spectral/engine/hf_config_parser.hpp"
#include "spectral/hardware_topology.hpp"
#include "spectral/io/sstr_archive.hpp"
#include "spectral/io/sstr_container.hpp"
#include "spectral/ops/spectral_moe_op.hpp"
#include "spectral/ops/dynamic_bpw_allocator.hpp"
#include "spectral/physics/butterfly_stacked_v10.hpp"
#include "spectral/physics/spectral_loop_adapter.hpp"
#include "spectral/physics/unified_gkp_v11.hpp"

namespace {

void print_usage() {
    std::cout << "Spectral-Stream-CPP v12.0 — Unified Streaming Baker & 5-Metric Honest Auditor\n"
              << "Usage: spectral-bake [options]\n\n"
              << "Core Options:\n"
              << "  --in <path>             Input .safetensors shard or multi-shard directory\n"
              << "  --out <path>            Output .sstr archive (default: model_v12.sstr)\n"
              << "  --mode <mode>           qaw-v12 (default), qawm, sub-qawm, mobe, mpo-v12, mera-moe, sup-moe, floquet,\n"
              << "                          plasma-v12, leech-v12, cptc-v12, gkp-v11, butterfly-v10,\n"
              << "                          frontier-loop, v11, cptc, frontier, fp16, fp32\n"
              << "  --ratio <R>             Target compression ratio vs FP16 (default: 16.0)\n"
              << "  --skip-engram           Skip Engram embedding tables entirely\n"
              << "  --engram-slab <path>    Write 4KB-aligned external .engram.slab (ZERO VRAM)\n"
              << "  --engram-mode <mode>    Engram compression: auto (default), holo (ESLB v3), dense (ESLB v2)\n"
              << "  --engram-bits <1|2|4|8> Dense ESLB v2 bit-width (default: 2)\n"
              << "  --engram-ratio <R>      Target ratio for ESLB v3 holo Engram (default: inherits --ratio)\n"
              << "  --probe <path>          Fast pre-bake multi-shard invariant diagnostic\n"
              << "  --resume                Resume interrupted bake from <out>.journal\n"
              << "  --audit [<raw> <sstr>]  Enable post-bake 5-metric audit OR audit existing archive\n"
              << "  --no-audit              Disable automatic post-bake HonestAuditor check\n"
              << "  --ks3-baselines         Compute byte-matched FP16-SVD & Quant KS-3 baselines\n"
              << "  --calib-tokens <T>      Calibration tokens (default: 1024)\n"
              << "  --quality-driven        Distortion-first Lagrangian R-D allocator (no hard VRAM starvation)\n"
              << "  --quant-solver <S>      Quantization solver: greedy (default) or tunneling (WKB instanton)\n"
              << "  --enable-floquet-crystal Enable cross-depth Symplectic Floquet templates (SYMPL_FLOQUET_V15)\n"
              << "  --enable-mera-moe       Enable Hierarchical MERA-MoE disentangled pools (MERA_MOE_V15)\n"
              << "  --enable-superposition-moe Enable Full-Rank Superposition MoE pools (SUPERPOSITION_MOE_V20)\n"
              << "  --calib-ids <path>      Real BPE token IDs binary (SCALIDS1 or raw uint32_t[])\n"
              << "  --calib-activations <P> Optional real calibration activations (.safetensors or raw .f32)\n"
              << "  --chain-calib <dir>     Chained real-token streaming calibration dir (calib_L{l}.f16 / test_L{l}.f16)\n"
              << "  --dual-stream-calib     Persist & propagate both X_ref (FP32) and X_hat (.sstr) for closed-loop Qronos\n"
              << "  --save-loop-traj <path> Export middle-window hidden trajectories in USLATRJ1 format\n"
              << "  --kd-steps <N>          Zero-byte (h, l, g) / alpha KD refinement steps per tensor (default: 0)\n"
              << "  --vram-budget-mb <MB>   Explicit VRAM budget in MiB for Dynamic BPW allocator (0 = derive from --ratio)\n"
              << "  --model-index <json>    Full-model model.safetensors.index.json for exact cross-shard VRAM denominator\n"
              << "  --total-vram-fp16-bytes <N> Explicit full-model VRAM FP16 byte denominator override\n"
              << "  --kg-prior <path>       Optional Knowledge Graph structural sensitivity prior map\n"
              << "  --stream-rows <N>       Row-chunk height for streaming M > 16384 bake & audit (default: 4096)\n"
              << "  --profile-shard         Fast spectral decay (gamma) & Zipf profiler on --in <path>, then exit\n"
              << "  --test-tokens <T>       Disjoint OOS test tokens (default: 16)\n"
              << "  --moe-clusters <C>      Spectral Laplacian MoE clusters (default: 8)\n"
              << "  --moe-rank <R>          MoE shared basis rank (default: 192)\n"
              << "  --zipf-kkt              Enable Sub-QAWM v2 Laplace-smoothed Zipf KKT per-expert water-filling\n"
              << "  --joint-w1w3            Enable Sub-QAWM v2 joint w1_gate/w3_up shared input basis V_l\n"
              << "  --layers <filter>       Layer subset filter (all, top, vision, aligner, mtp, engram, 0, 0-3)\n"
              << "  --loop-adapter          Auto-discover middle loop window & emit USLA .slop adapter\n"
              << "  --loop-out <path.slop>  Optional standalone .slop output path (default: <out>.slop)\n"
              << "  --loop-budget-mb <MB>   USLA loop adapter memory budget in MB (0 = auto)\n"
              << "  --loop-max <K>          Maximum recurrent loop passes K (default: 3)\n"
              << "  --onq-heal              Enable optional OnQ zero-byte scalar healing hook\n"
              << "  --config <json>         Optional HuggingFace config.json path\n"
              << "  --merge <parts_dir>     Zero-decompression CRC32C+Merkle verified v12 archive merger\n"
              << "  --verify-merkle         Re-verify merged archive SHA-256 Merkle root & print role-by-role wire table\n"
              << "  --quiet                 Reduce console output\n"
              << "  --help                  Show this help message\n";
}

bool is_flag_arg(const char* s) noexcept {
    return s != nullptr && s[0] == '-' && s[1] == '-';
}

std::string map_v12_streaming_mode(const std::string& mode) {
    if (mode == "plasma-v12") return "sherry-v12";
    return mode;
}

bool build_and_save_auto_loop_adapter(
    const std::string& sstr_path,
    const std::string& config_path,
    const std::string& loop_out_arg,
    uint64_t budget_mb,
    uint32_t max_loops)
{
    spectral::io::SstrContainerReader reader;
    spectral::tesseract::QuarantineReceipt q{};
    if (!spectral::io::SstrContainerReader::open(sstr_path, reader, q, /*verify_on_open=*/true)) {
        std::cerr << "[spectral-bake] ERROR: Cannot open archive for --loop-adapter (" << q.detail << "): "
                  << sstr_path << "\n";
        return false;
    }

    uint32_t num_layers = 0u;
    uint32_t hidden_dim = 0u;
    uint32_t first_k_dense = 0u;

    std::string cfg_json;
    if (!config_path.empty()) {
        cfg_json = spectral::io::baker_detail::read_text_file_if_exists(config_path);
    } else if (!reader.config_json().empty()) {
        cfg_json.assign(reader.config_json().data(), reader.config_json().size());
    }
    if (!cfg_json.empty()) {
        auto bp = spectral::engine::ModelBlueprint::from_json_string(cfg_json);
        num_layers = static_cast<uint32_t>(bp.num_hidden_layers);
        hidden_dim = static_cast<uint32_t>(bp.hidden_size);
    }

    uint32_t max_backbone_l = 0u;
    uint32_t inferred_d = 0u;
    for (const auto& e : reader.entries()) {
        if ((e.entry_flags & spectral::io::kEntryFlagMetadata) != 0u) continue;
        if (e.domain == static_cast<uint8_t>(spectral::io::ModelDomain::Backbone)) {
            max_backbone_l = std::max<uint32_t>(max_backbone_l, static_cast<uint32_t>(e.layer_idx) + 1u);
        }
        if (inferred_d == 0u && e.cols >= 16u &&
            (e.proj_role == static_cast<uint8_t>(spectral::io::ProjRole::Norm) ||
             e.proj_role == static_cast<uint8_t>(spectral::io::ProjRole::AttnQ) ||
             e.proj_role == static_cast<uint8_t>(spectral::io::ProjRole::AttnO))) {
            inferred_d = e.cols;
        }
    }
    if (num_layers == 0u) num_layers = (max_backbone_l > 0u) ? max_backbone_l : 40u;
    if (hidden_dim == 0u) hidden_dim = (inferred_d > 0u) ? inferred_d : 5120u;

    std::vector<float> layer_wire_scores(num_layers, 0.0f);
    for (const auto& e : reader.entries()) {
        if ((e.entry_flags & spectral::io::kEntryFlagMetadata) != 0u) continue;
        if (e.domain == static_cast<uint8_t>(spectral::io::ModelDomain::Backbone) && e.layer_idx < num_layers) {
            layer_wire_scores[e.layer_idx] += static_cast<float>(e.wire_bytes);
        }
    }

    // Universal Cross-LLM Topology Introspection (respects MLA/GQA/SWA, mHC 4-stream, Engram L1/L14!)
    spectral::physics::UniversalModelProfile uprof = !cfg_json.empty()
        ? spectral::physics::introspect_model_profile_from_json(cfg_json)
        : spectral::physics::UniversalModelProfile{};
    if (uprof.num_layers == 0u) {
        uprof.num_layers = num_layers;
        uprof.hidden_dim = hidden_dim;
        uprof.first_k_dense = first_k_dense;
        uprof.layers.resize(num_layers);
        for (uint32_t l = 0u; l < num_layers; ++l) {
            uprof.layers[l].layer_idx = l;
            uprof.layers[l].is_dense_guard = (l < first_k_dense);
        }
    }
    for (uint32_t l = 0u; l < std::min<uint32_t>(num_layers, static_cast<uint32_t>(uprof.layers.size())); ++l) {
        uprof.layers[l].weight_norm = layer_wire_scores[l];
    }
    const auto graph = spectral::physics::discover_heterogeneous_loop_graph(uprof, 0u, true);
    const auto& st0 = graph.stages.front();

    const uint64_t eff_budget_mb = (budget_mb > 0ULL) ? budget_mb
                                 : ((hidden_dim >= 4096u) ? 132ULL : ((hidden_dim >= 2048u) ? 16ULL : 2ULL));
    const uint32_t eff_max_loops = std::clamp<uint32_t>(max_loops, 1u, 8u);
    const uint8_t  eff_branches  = st0.recommended_branches;
    const uint8_t  eff_floquet_p = st0.recommended_floquet_p;
    const uint16_t rec_rank = spectral::physics::compute_recommended_loop_rank(
        hidden_dim, st0.window_len, eff_max_loops, eff_budget_mb * 1024ULL * 1024ULL,
        spectral::physics::kLoopFlagsV2AllDefault, spectral::physics::kSpectralLoopVersionV2,
        eff_branches, 16u, 16u);

    auto adapter = spectral::physics::SpectralLoopAdapter::init_frontier_v2(
        static_cast<uint16_t>(num_layers), st0.window_start, st0.window_end,
        hidden_dim, rec_rank, static_cast<uint8_t>(eff_max_loops), eff_branches, eff_floquet_p);
    if (graph.stages.size() >= 2u) {
        adapter.v2_ext.num_stages   = 2u;
        adapter.v2_ext.stage2_start = graph.stages[1].window_start;
        adapter.v2_ext.stage2_end   = graph.stages[1].window_end;
    }

    // Stage-0 CPU Closed-Form Spectral + Floquet Alignment (never emit a dead zero-init stub!)
    const auto s0 = spectral::physics::align_usla_v2_closed_form_cpu(adapter, nullptr, nullptr, 32u);

    const std::string slop_out = loop_out_arg.empty() ? (sstr_path + ".slop") : loop_out_arg;
    if (!adapter.save_to_file(slop_out)) {
        std::cerr << "[spectral-bake] ERROR: Failed writing USLA-v2 loop adapter: " << slop_out << "\n";
        return false;
    }

    spectral::physics::SpectralLoopAdapter verify_ad;
    if (!spectral::physics::SpectralLoopAdapter::load_from_file(slop_out, verify_ad)) {
        std::cerr << "[spectral-bake] ERROR: CRC32C verification failed reloading: " << slop_out << "\n";
        return false;
    }

    std::cout << "  USLA-v2    : " << slop_out
              << " (SLOP v" << static_cast<unsigned>(verify_ad.header.version)
              << ", model=" << uprof.model_type
              << ", window=[" << verify_ad.header.window_start << "," << verify_ad.header.window_end
              << ") / " << verify_ad.header.num_layers_total << "L"
              << ", M=" << static_cast<unsigned>(verify_ad.num_branches())
              << ", p_floq=" << static_cast<unsigned>(verify_ad.floquet_period())
              << ", D=" << verify_ad.header.hidden_dim
              << ", r=" << verify_ad.header.lora_rank
              << ", K_max=" << static_cast<unsigned>(verify_ad.header.max_loops)
              << ", R_syn=" << std::fixed << std::setprecision(3) << s0.mean_post_syntergy
              << ", wire=" << verify_ad.byte_receipt.wire_bytes << " B, CRC32C VERIFIED)\n";
    return true;
}

bool is_legacy_baker_mode(const std::string& mode) noexcept {
    return mode == "gkp-v11" || mode == "v11" || mode == "butterfly-v10" ||
           mode == "cptc" || mode == "frontier" || mode == "v2";
}

int run_standalone_audit(const std::string& audit_raw, const std::string& audit_sstr,
                         bool ks3_baselines, uint32_t test_tokens, uint32_t stream_rows, bool verbose) {
    spectral::io::SstrContainerReader reader;
    spectral::tesseract::QuarantineReceipt q{};
    const bool opened_v2 = spectral::io::SstrContainerReader::open(audit_sstr, reader, q, true);
    if (audit_raw.empty()) {
        if (!opened_v2 || reader.is_legacy_str2()) {
            std::cerr << "ERROR: Standalone .sstr CRC32C/Merkle integrity audit FAILED for '" << audit_sstr
                      << "' (reason=" << static_cast<int>(q.reason) << ")\n";
            return 1;
        }
        std::cout << "=== Spectral-Stream-CPP v12.0 Standalone .sstr Integrity Audit ===\n"
                  << "  Archive               : " << audit_sstr << "\n"
                  << "  Integrity (CRC+Merkle): PASS (entries=" << reader.entries().size() << ")\n";
        return 0;
    }
    if (opened_v2 && !reader.is_legacy_str2()) {
        spectral::io::MultiShardSafetensorsIndex index;
        index.open(audit_raw);
        spectral::io::RefWeightProviderFn ref_fn =
            [&](const std::string& tname, const spectral::io::SstrTocEntryV2& e,
                std::vector<float>& w_ref_out) -> bool {
                if (!index.has_tensor(tname)) return false;
                const auto wf = index.read_tensor_f32(tname);
                if (wf.size() != static_cast<size_t>(e.rows) * e.cols) return false;
                w_ref_out.assign(wf.begin(), wf.end());
                return true;
            };
        spectral::io::OosActProviderFn oos_fn =
            [&](const std::string& tname, const spectral::io::SstrTocEntryV2& e,
                std::vector<float>& x_out, size_t& t_out) -> bool {
                t_out = test_tokens;
                x_out = spectral::io::baker_detail::make_deterministic_activations(
                    test_tokens, e.cols, 0xD15101D7E57ULL ^ spectral::io::fnv1a_64(tname));
                return !x_out.empty();
            };

        spectral::io::RowSliceFn row_slice_fn =
            [&](const std::string& tname, size_t row_lo, size_t row_hi, float* dst) -> bool {
                if (!index.has_tensor(tname)) return false;
                return index.read_tensor_fp32_rows(tname, row_lo, row_hi, dst,
                                                   /*allow_parallel=*/true, /*evict_after_read=*/true);
            };
        spectral::io::AuditConfig acfg{};
        acfg.compute_ks3_baselines = ks3_baselines;
        const uint32_t eff_stream_rows = (stream_rows == 0u)
            ? spectral::HardwareTopology::cached().derive_tuning().baker_stream_rows
            : stream_rows;
        acfg.streaming_chunk_rows  = std::max<uint32_t>(256u, eff_stream_rows);
        const auto rep = spectral::io::HonestAuditor::audit_archive(
            reader, ref_fn, row_slice_fn, oos_fn,
            spectral::io::CodecRegistry::make_honest_auditor_decoder(), acfg);
        index.evict_page_cache();
        index.release_all_mmaps();

        // Verify QAWM_MOE_V12 ("QWM1") pools gracefully (pool entries aggregate many raw experts)
        size_t moe_pools_verified = 0u;
        size_t moe_pool_failures = 0u;
        for (size_t i = 0; i < reader.entries().size(); ++i) {
            const auto& e = reader.entries()[i];
            if ((e.entry_flags & spectral::io::kEntryFlagMetadata) != 0u) continue;
            const auto efmt = static_cast<spectral::CompressionFormat>(e.format);
            if (efmt == spectral::CompressionFormat::QAWM_MOE_V12) {
                const auto span = reader.tensor_span(e);
                spectral::ops::QawmPoolOp pool;
                if (pool.deserialize(span.data(), span.size(), e.native_bytes) && !pool.experts.empty()) {
                    ++moe_pools_verified;
                } else {
                    ++moe_pool_failures;
                }
            } else if (efmt == spectral::CompressionFormat::SUPERPOSITION_MOE_V20) {
                const auto span = reader.tensor_span(e);
                spectral::ops::SuperpositionMoeOp sup_pool;
                if (sup_pool.deserialize(span.data(), span.size()) && !sup_pool.experts.empty()) {
                    ++moe_pools_verified;
                } else {
                    ++moe_pool_failures;
                }
            }
        }

        std::cout << "=== Spectral-Stream-CPP v12.0 5-Metric Honest Auditor ===\n"
                  << "  Integrity (CRC+Merkle): " << (rep.integrity_ok ? "PASS" : "FAIL")
                  << " | Zero-Pruning: " << (rep.zero_pruning_verified ? "PASS" : "FAIL") << "\n"
                  << "  Tensors Audited       : " << rep.tensors_audited
                  << " (moe_pools_verified=" << moe_pools_verified
                  << ", decode_failures=" << (rep.decode_failures + moe_pool_failures)
                  << ", reap_detected=" << rep.reap_entries_detected << ")\n"
                  << std::fixed << std::setprecision(2)
                  << "  Exact Ratio           : " << rep.archive_ratio_fp16 << "x vs FP16 | "
                  << rep.archive_ratio_native << "x vs Native ("
                  << (static_cast<double>(rep.total_archive_bytes) / 1e6) << " MB)\n"
                  << "  Isotropic Weight      : W_cos=" << std::setprecision(4) << rep.mean_w_cos
                  << " | SNR_W=" << std::setprecision(2) << rep.mean_snr_w_db << " dB\n"
                  << "  Disjoint OOS          : OOS_cos=" << std::setprecision(4) << rep.mean_oos_cos
                  << " | OOS_SNR=" << std::setprecision(2) << rep.mean_oos_snr_db
                  << " dB | OOS_KL=" << std::setprecision(5) << rep.mean_oos_kl << " nats\n"
                  << "  KS Gates              : KS1=" << (rep.ks_receipt.ks1_passed ? "PASS" : "FAIL")
                  << " KS2=" << (rep.ks_receipt.ks2_passed ? "PASS" : "FAIL")
                  << " KS3=" << (rep.ks_receipt.ks3_passed ? "PASS" : "FAIL") << "\n";
        const std::string rsum = rep.format_role_summary();
        if (!rsum.empty()) {
            std::cout << "  RoleAudit             :\n" << rsum;
        }
        return (rep.integrity_ok && rep.decode_failures == 0 && moe_pool_failures == 0 && rep.zero_pruning_verified) ? 0 : 1;
    }

    // Legacy STR2 fallback auditor (100% backward-compatible with v2..v11 archives)
    auto r = spectral::io::audit_sstr_vs_safetensors(audit_raw, audit_sstr, 16, verbose);
    const double ratio = (r.sstr_bytes > 0)
        ? (static_cast<double>(r.raw_bytes) / static_cast<double>(r.sstr_bytes)) : 1.0;
    std::cout << "=== Spectral-Stream-CPP v12.0 Legacy STR2 4-Metric Honest Audit ===\n"
              << "  CRC32C Integrity : " << (r.crc_ok ? "PASS (100%)" : "FAIL")
              << " (corrupt=" << r.corrupt_tensors << ")\n"
              << "  Tensors Audited  : " << r.tensors_audited << " (dense=" << r.dense_count
              << ", moe_sample=" << r.moe_count << ", swiglu_triplets=" << r.swiglu_triplets_audited << ")\n"
              << std::fixed << std::setprecision(2)
              << "  Present Ratio    : " << ratio << "x (" << (static_cast<double>(r.raw_bytes) / 1e6)
              << " MB -> " << (static_cast<double>(r.sstr_bytes) / 1e6)
              << " MB | skipped=" << (static_cast<double>(r.skipped_raw_bytes) / 1e6) << " MB)\n"
              << "  Dense Avg        : SNR=" << r.dense_mean_snr_db << " dB | W_cos="
              << std::setprecision(4) << r.dense_mean_cos
              << " | H_MatVec_cos=" << r.dense_mean_matvec_cos << "\n"
              << std::setprecision(2)
              << "  MoE Sample Avg   : SNR=" << r.moe_mean_snr_db << " dB | W_cos="
              << std::setprecision(4) << r.moe_mean_cos
              << " | H_MatVec_cos=" << r.moe_mean_matvec_cos
              << " (min=" << r.moe_min_matvec_cos << ")\n";
    if (r.swiglu_triplets_audited > 0) {
        std::cout << "  SwiGLU Gauge-Inv : SwiGLU_cos=" << std::setprecision(4) << r.moe_mean_swiglu_cos << "\n";
    }
    return (r.crc_ok && r.corrupt_tensors == 0) ? 0 : 1;
}


int run_profile_shard(const std::string& in_path, const std::string& layer_filter) {
    if (in_path.empty()) {
        std::cerr << "[spectral-bake] ERROR: --profile-shard requires --in <path>\n";
        return 1;
    }
    spectral::io::MultiShardSafetensorsIndex index;
    index.open(in_path);
    if (index.tensor_count() == 0u) {
        std::cerr << "[spectral-bake] ERROR: No tensors found in: " << in_path << "\n";
        return 1;
    }

    std::vector<std::string> names;
    names.reserve(index.tensor_count());
    for (const auto& kv : index.entries()) {
        if (spectral::io::SafetensorsReader::is_scale_helper_tensor(kv.first)) continue;
        const auto tag = spectral::io::parse_tensor_topology(kv.first);
        if (!spectral::io::matches_layer_filter(tag, layer_filter)) continue;
        uint32_t M = 0u, N = 0u;
        spectral::io::baker_detail::resolve_matrix_dims(index.logical_shape_checked(kv.second.meta), M, N);
        if (M >= 8u && N >= 8u) names.push_back(kv.first);
    }
    std::sort(names.begin(), names.end());

    const size_t max_profile = 32u;
    const size_t step = (names.size() > max_profile) ? (names.size() / max_profile) : 1u;

    std::cout << "=== Spectral-Stream-CPP v12.0 Spectral Decay (gamma) & Zipf Shard Profiler ===\n"
              << "  Input   : " << in_path << " (" << index.shard_count() << " shard(s), "
              << names.size() << " 2D tensor(s) matching filter=" << layer_filter << ")\n";

    double gamma_sum = 0.0;
    size_t profiled = 0u;
    std::vector<float> fp_buf;
    for (size_t idx = 0u; idx < names.size() && profiled < max_profile; idx += step) {
        const std::string& tname = names[idx];
        const auto* ie = index.find_entry(tname);
        if (!ie) continue;
        uint32_t M = 0u, N = 0u;
        spectral::io::baker_detail::resolve_matrix_dims(index.logical_shape_checked(ie->meta), M, N);
        const size_t fp_rows = std::min<size_t>(M, 64u);
        if (!index.read_tensor_strided_fingerprint(tname, fp_rows, fp_buf) || fp_buf.size() < N) continue;
        index.evict_tensor_pages(tname);

        const uint32_t eff_r = static_cast<uint32_t>(fp_buf.size() / N);
        const uint32_t k_svd = std::min<uint32_t>(32u, std::min(eff_r, N));
        std::vector<double> mat64(static_cast<size_t>(eff_r) * N);
        for (size_t j = 0u; j < mat64.size(); ++j) mat64[j] = static_cast<double>(fp_buf[j]);
        const auto svd = spectral::ops::detail::fast_thin_svd_f64(mat64.data(), eff_r, N, k_svd);
        const double gamma = spectral::ops::estimate_spectral_gamma_from_svs(svd.S);
        gamma_sum += gamma;
        ++profiled;

        std::cout << "  " << std::left << std::setw(48) << tname << std::right
                  << " [" << M << "x" << N << "] gamma=" << std::fixed << std::setprecision(4) << gamma << "\n";
    }
    const double mean_gamma = (profiled > 0u) ? (gamma_sum / static_cast<double>(profiled)) : 0.5;
    std::cout << "  Summary : profiled=" << profiled << " | mean_spectral_gamma="
              << std::fixed << std::setprecision(4) << mean_gamma << "\n";
    index.release_all_mmaps();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
#if defined(__linux__) && defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
    // Retain medium-large solver buffers (<= 64 MiB) in glibc brk arena instead of mmap/munmap-faulting
    // zero pages on every expert — slashes minor page faults near zero while keeping RSS bounded!
    ::mallopt(M_MMAP_THRESHOLD, 64 * 1024 * 1024);
    ::mallopt(M_TRIM_THRESHOLD, -1);
#endif
    std::string in_path;
    std::string probe_path;
    std::string merge_dir;
    std::string audit_raw;
    std::string audit_sstr;
    std::string config_path;
    std::string calib_activations_path;
    std::string calib_ids_path;
    std::string chain_calib_dir;
    std::string model_index_path;
    uint64_t total_vram_fp16_bytes = 0ULL;
    std::string kg_prior_path;
    std::string budget_ledger_path;
    bool enable_zvocab = false;
    uint32_t stream_rows = 4096u;
    bool dual_stream_calib = false;
    std::string save_loop_traj_path;
    bool enable_zipf_kkt = false;
    bool enable_joint_w1w3 = false;
    bool verify_merkle = false;
    uint32_t kd_steps = 0u;
    uint64_t vram_budget_mb = 0ULL;
    bool profile_shard = false;
    std::string engram_slab_path;
    uint8_t engram_bits = 2u;
    std::string engram_mode = "auto";
    double engram_ratio = 0.0;
    std::string out_path = "model_v12.sstr";
    std::string mode = "qaw-v12";
    double target_ratio = 16.0;
    bool skip_engram = false;
    bool resume = false;
    bool run_post_audit = true;
    bool ks3_baselines = false;
    bool verbose = true;
    uint32_t calib_tokens = 1024u;
    bool quality_driven = false;
    std::string quant_solver = "greedy";
    bool enable_floquet_crystal = false;
    bool enable_mera_moe = false;
    bool enable_superposition_moe = false;
    uint32_t test_tokens = 16u;
    uint16_t moe_clusters = 8u;
    uint16_t moe_rank = 192u;
    int32_t  moe_hot_k = -1;
    std::string layer_filter = "all";
    bool enable_loop_adapter = false;
    std::string loop_out_path;
    uint64_t loop_budget_mb = 0ULL;
    uint32_t loop_max = 3u;
    bool enable_onq_heal = true;

    // Backward-compatible legacy flags
    std::string quality = "fast";
    bool quality_explicit = false;
    bool use_riemann = false;
    double reap_keep = 1.00;
    size_t hot_experts = 48;
    double quality_lock = 0.968;
    bool extreme_ratio = false;
    uint32_t v11_r_in = 192;
    uint32_t v11_r_out = 128;
    double v11_tail_frac = 0.0005;
    bool v11_gauge = true;
    bool v11_heal = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if ((a == "--in" || a == "--input") && i + 1 < argc) in_path = argv[++i];
        else if (a == "--probe" && i + 1 < argc) probe_path = argv[++i];
        else if (a == "--merge" && i + 1 < argc) merge_dir = argv[++i];
        else if (a == "--audit") {
            if (i + 2 < argc && !is_flag_arg(argv[i + 1]) && !is_flag_arg(argv[i + 2])) {
                audit_raw = argv[++i];
                audit_sstr = argv[++i];
            } else if (i + 1 < argc && !is_flag_arg(argv[i + 1])) {
                audit_sstr = argv[++i];
            } else {
                run_post_audit = true;
            }
        }
        else if (a == "--no-audit") run_post_audit = false;
        else if (a == "--ks3-baselines") ks3_baselines = true;
        else if (a == "--resume") resume = true;
        else if (a == "--ratio" && i + 1 < argc) target_ratio = std::stod(argv[++i]);
        else if (a == "--engram-slab" && i + 1 < argc) engram_slab_path = argv[++i];
        else if (a == "--engram-bits" && i + 1 < argc) engram_bits = static_cast<uint8_t>(std::stoul(argv[++i]));
        else if (a == "--engram-mode" && i + 1 < argc) engram_mode = argv[++i];
        else if (a == "--engram-ratio" && i + 1 < argc) engram_ratio = std::stod(argv[++i]);
        else if (a == "--calib-tokens" && i + 1 < argc) calib_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--calib-ids" && i + 1 < argc) calib_ids_path = argv[++i];
        else if (a == "--calib-activations" && i + 1 < argc) calib_activations_path = argv[++i];
        else if (a == "--chain-calib" && i + 1 < argc) chain_calib_dir = argv[++i];
        else if (a == "--dual-stream-calib") dual_stream_calib = true;
        else if (a == "--save-loop-traj" && i + 1 < argc) save_loop_traj_path = argv[++i];
        else if (a == "--model-index" && i + 1 < argc) model_index_path = argv[++i];
        else if (a == "--total-vram-fp16-bytes" && i + 1 < argc) total_vram_fp16_bytes = std::stoull(argv[++i]);
        else if (a == "--kg-prior" && i + 1 < argc) kg_prior_path = argv[++i];
        else if (a == "--budget-ledger" && i + 1 < argc) budget_ledger_path = argv[++i];
        else if (a == "--zvocab") enable_zvocab = true;
        else if (a == "--quality-driven") quality_driven = true;
        else if (a == "--quant-solver" && i + 1 < argc) quant_solver = argv[++i];
        else if (a == "--enable-floquet-crystal") enable_floquet_crystal = true;
        else if (a == "--enable-mera-moe") enable_mera_moe = true;
        else if (a == "--enable-superposition-moe") enable_superposition_moe = true;
        else if (a == "--stream-rows" && i + 1 < argc) stream_rows = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--zipf-kkt") enable_zipf_kkt = true;
        else if (a == "--joint-w1w3") enable_joint_w1w3 = true;
        else if (a == "--verify-merkle") verify_merkle = true;
        else if (a == "--kd-steps" && i + 1 < argc) kd_steps = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--vram-budget-mb" && i + 1 < argc) vram_budget_mb = std::stoull(argv[++i]);
        else if (a == "--profile-shard") profile_shard = true;
        else if (a == "--test-tokens" && i + 1 < argc) test_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--moe-clusters" && i + 1 < argc) moe_clusters = static_cast<uint16_t>(std::stoul(argv[++i]));
        else if (a == "--moe-rank" && i + 1 < argc) moe_rank = static_cast<uint16_t>(std::stoul(argv[++i]));
        else if (a == "--moe-hot-k" && i + 1 < argc) moe_hot_k = static_cast<int32_t>(std::stoi(argv[++i]));
        else if (a == "--layers" && i + 1 < argc) layer_filter = argv[++i];
        else if (a == "--loop-adapter") enable_loop_adapter = true;
        else if (a == "--loop-out" && i + 1 < argc) { loop_out_path = argv[++i]; enable_loop_adapter = true; }
        else if (a == "--loop-budget-mb" && i + 1 < argc) loop_budget_mb = std::stoull(argv[++i]);
        else if (a == "--loop-max" && i + 1 < argc) loop_max = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--onq-heal") enable_onq_heal = true;
        else if (a == "--no-onq-heal") enable_onq_heal = false;
        else if (a == "--config" && i + 1 < argc) config_path = argv[++i];
        else if ((a == "--out" || a == "--output") && i + 1 < argc) out_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--quality" && i + 1 < argc) { quality = argv[++i]; quality_explicit = true; }
        else if (a == "--riemann") use_riemann = true;
        else if (a == "--reap-keep" && i + 1 < argc) reap_keep = std::stod(argv[++i]);
        else if (a == "--hot-experts" && i + 1 < argc) hot_experts = std::stoull(argv[++i]);
        else if (a == "--skip-engram") skip_engram = true;
        else if (a == "--quality-lock" && i + 1 < argc) quality_lock = std::stod(argv[++i]);
        else if (a == "--extreme-ratio") extreme_ratio = true;
        else if (a == "--r-in" && i + 1 < argc) v11_r_in = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--r-out" && i + 1 < argc) v11_r_out = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--tail-frac" && i + 1 < argc) v11_tail_frac = std::stod(argv[++i]);
        else if (a == "--no-gauge") v11_gauge = false;
        else if (a == "--no-heal") v11_heal = false;
        else if (a == "--quiet") verbose = false;
    }

    if (!probe_path.empty()) {
        spectral::io::probe_safetensors_v12(probe_path);
        return 0;
    }

    if (profile_shard) {
        return run_profile_shard(in_path, layer_filter);
    }

    if (!audit_sstr.empty()) {
        return run_standalone_audit(audit_raw, audit_sstr, ks3_baselines, test_tokens, stream_rows, verbose);
    }

    if (!merge_dir.empty()) {
        const auto mrep = spectral::io::merge_sstr_v12_containers(merge_dir, out_path, verbose);
        if (mrep.success) {
            const double ratio_fp16 = (mrep.output_file_bytes > 0ULL)
                ? (static_cast<double>(mrep.total_raw_fp16_bytes) / static_cast<double>(mrep.output_file_bytes))
                : 0.0;
            std::cout << "=== Spectral-Stream-CPP v12.0 Zero-Decompression SSTRv012 Merger ===\n"
                      << "  Parts Dir : " << merge_dir << " (" << mrep.parts_merged << " part archive(s))\n"
                      << "  Output    : " << out_path << "\n"
                      << "  Tensors   : " << mrep.tensors_merged << " (CRC32C + SHA-256 Merkle verified)\n"
                      << std::fixed << std::setprecision(2)
                      << "  Size      : " << (static_cast<double>(mrep.output_file_bytes) / 1e6) << " MB ("
                      << ratio_fp16 << "x vs FP16)\n";
            if (verify_merkle) {
                spectral::io::SstrContainerReader vr;
                spectral::tesseract::QuarantineReceipt vq{};
                if (!spectral::io::SstrContainerReader::open(out_path, vr, vq, /*verify_on_open=*/true) ||
                    !vr.verify_integrity()) {
                    std::cerr << "[spectral-bake] ERROR: --verify-merkle failed on merged archive ("
                              << vq.detail << "): " << out_path << "\n";
                    return 1;
                }
                std::ostringstream mhex;
                mhex << std::hex << std::setfill('0');
                for (uint8_t b : vr.header().merkle_root_sha256) {
                    mhex << std::setw(2) << static_cast<unsigned>(b);
                }
                std::cout << "  MerkleRoot: " << mhex.str() << " (VERIFIED)\n";

                struct RoleWireAgg {
                    size_t   count       = 0u;
                    uint64_t fp16_bytes  = 0ULL;
                    uint64_t native_bytes = 0ULL;
                    uint64_t wire_bytes  = 0ULL;
                };
                std::array<RoleWireAgg, 8> role_agg{};
                static constexpr std::array<const char*, 8> kRoleLabels = {
                    "ExactNorm", "RouterGate", "EmbedTokens", "LmHead",
                    "DenseAttn", "SharedMlp", "RoutedMoE", "Engram"
                };
                for (size_t i = 0u; i < vr.entries().size(); ++i) {
                    const auto& e = vr.entries()[i];
                    if ((e.entry_flags & spectral::io::kEntryFlagMetadata) != 0u) continue;
                    const std::string& ename = vr.entry_name(i);
                    spectral::io::TensorTopologyTag etag = spectral::io::parse_tensor_topology(ename);
                    etag.domain     = static_cast<spectral::io::ModelDomain>(e.domain);
                    etag.role       = static_cast<spectral::io::ProjRole>(e.proj_role);
                    etag.layer_idx  = e.layer_idx;
                    etag.expert_idx = e.expert_idx;
                    size_t ridx = static_cast<size_t>(
                        spectral::io::baker_detail::classify_dynamic_role(ename, etag, e.rows, e.cols));
                    if (static_cast<spectral::CompressionFormat>(e.format) == spectral::CompressionFormat::QAWM_MOE_V12 ||
                        static_cast<spectral::CompressionFormat>(e.format) == spectral::CompressionFormat::SUPERPOSITION_MOE_V20) {
                        ridx = static_cast<size_t>(spectral::ops::TensorClass::RoutedMoE);
                    }
                    if (ridx < role_agg.size()) {
                        role_agg[ridx].count++;
                        role_agg[ridx].fp16_bytes   += e.raw_fp16_bytes;
                        role_agg[ridx].native_bytes += e.native_bytes;
                        role_agg[ridx].wire_bytes   += e.wire_bytes;
                    }
                }
                std::cout << "  RoleTable :\n";
                for (size_t r = 0u; r < role_agg.size(); ++r) {
                    if (role_agg[r].count == 0u) continue;
                    const double r_fp16 = (role_agg[r].wire_bytes > 0ULL)
                        ? (static_cast<double>(role_agg[r].fp16_bytes) / static_cast<double>(role_agg[r].wire_bytes))
                        : 0.0;
                    const double r_nat = (role_agg[r].wire_bytes > 0ULL)
                        ? (static_cast<double>(role_agg[r].native_bytes) / static_cast<double>(role_agg[r].wire_bytes))
                        : 0.0;
                    std::cout << "    " << std::left << std::setw(12) << kRoleLabels[r] << std::right
                              << " entries=" << std::setw(5) << role_agg[r].count
                              << " | FP16=" << std::fixed << std::setprecision(2) << std::setw(9)
                              << (static_cast<double>(role_agg[r].fp16_bytes) / 1e6) << " MB"
                              << " | Wire=" << std::setw(8)
                              << (static_cast<double>(role_agg[r].wire_bytes) / 1e6) << " MB"
                              << " | Ratio=" << std::setw(7) << r_fp16 << "x FP16 (" << r_nat << "x Native)\n";
                }
            }
            if (enable_onq_heal) {
                std::cout << "  OnQ Heal  : Ready (0 extra wire bytes; run `spectral heal` on merged archive to tune scalars)\n";
            }
            // Auto-merge *.engram.slab parts if present or explicitly requested via --engram-slab
            {
                namespace fs = std::filesystem;
                const std::string out_engram_slab = engram_slab_path.empty()
                    ? (out_path + ".engram.slab") : engram_slab_path;
                bool has_engram_parts = !engram_slab_path.empty();
                if (!has_engram_parts && fs::exists(merge_dir) && fs::is_directory(merge_dir)) {
                    std::error_code ec;
                    const fs::path out_c = fs::weakly_canonical(fs::path(out_engram_slab), ec);
                    static constexpr std::string_view kSfx = ".engram.slab";
                    for (const auto& ent : fs::directory_iterator(merge_dir)) {
                        if (!ent.is_regular_file()) continue;
                        const std::string fn = ent.path().filename().string();
                        if (fn.find(".tmp") != std::string::npos) continue;
                        if (fn.size() >= kSfx.size() &&
                            fn.compare(fn.size() - kSfx.size(), kSfx.size(), kSfx) == 0) {
                            const fs::path pc = fs::weakly_canonical(ent.path(), ec);
                            if (out_c.empty() || pc != out_c) {
                                has_engram_parts = true;
                                break;
                            }
                        }
                    }
                }
                if (has_engram_parts) {
                    const auto erep = spectral::io::merge_engram_slabs(merge_dir, out_engram_slab, verbose);
                    if (!erep.success) {
                        std::cerr << "[spectral-bake] ERROR: Engram slab merge failed: " << erep.error_message << "\n";
                        return 1;
                    }
                    std::cout << "  Engram    : " << out_engram_slab
                              << " (ESLB v" << erep.version
                              << (erep.version == 3u ? " holo" : " dense")
                              << ", " << static_cast<unsigned>(erep.bits) << "-bit, "
                              << erep.parts_merged << " part(s), "
                              << erep.tables_merged << " table(s), "
                              << erep.total_rows << " rows, "
                              << std::fixed << std::setprecision(2)
                              << (static_cast<double>(erep.output_file_bytes) / 1e6) << " MB, CRC32C VERIFIED)\n";
                }
            }
            if (enable_loop_adapter) {
                if (!build_and_save_auto_loop_adapter(out_path, config_path, loop_out_path, loop_budget_mb, loop_max)) {
                    return 1;
                }
            }
            return 0;
        }
        if (mrep.error_message.find("Legacy STR2") != std::string::npos) {
            auto s = spectral::io::merge_sstr_v2_archives(merge_dir, out_path);
            std::cout << "=== Spectral-Stream-CPP v12.0 Legacy STR2 Zero-Decompression Merger ===\n"
                      << "  Parts Dir : " << merge_dir << " (" << s.shards_baked << " part archive(s))\n"
                      << "  Output    : " << out_path << "\n"
                      << "  Tensors   : " << s.tensors_baked << " (all CRC32C verified)\n"
                      << std::fixed << std::setprecision(2)
                      << "  Size      : " << (static_cast<double>(s.sstr_output_bytes) / 1e6) << " MB\n";
            return 0;
        }
        std::cerr << "[spectral-bake] ERROR: Merge failed: " << mrep.error_message << "\n";
        return 1;
    }

    if (mode == "butterfly-v10" && in_path.empty()) {
        std::mt19937 rng(10101);
        std::normal_distribution<float> nd(0.0f, 0.15f);
        const uint32_t M = 64, N = 128, NE = 32;
        std::vector<float> W0(M * N);
        for (float& v : W0) v = nd(rng);
        std::vector<std::vector<float>> ex(NE, std::vector<float>(M * N));
        for (uint32_t e = 0; e < NE; ++e) {
            std::vector<float> u(M), v(N);
            for (float& a : u) a = nd(rng);
            for (float& a : v) a = nd(rng);
            const float g = 0.75f + 0.5f * static_cast<float>(e % 6u) / 5.0f;
            for (uint32_t r = 0; r < M; ++r)
                for (uint32_t c = 0; c < N; ++c)
                    ex[e][r * N + c] = g * W0[r * N + c] + 0.30f * u[r] * v[c];
        }
        spectral::physics::StackedButterflyGroupV10 grp;
        const auto op = extreme_ratio
            ? spectral::physics::V10OperatingMode::ExtremeRatio
            : spectral::physics::V10OperatingMode::QualityLocked;
        auto rep = grp.fit_group(ex, M, N, extreme_ratio ? 1u : 2u, extreme_ratio ? 1u : 2u, op, quality_lock, 16u, 2u);
        std::cout << "=== Spectral-Stream-CPP v12.0 ButterflyMoE Self-Test ("
                  << (extreme_ratio ? "Mode B: ExtremeRatio" : "Mode A: QualityLocked") << ") ===\n"
                  << std::fixed << std::setprecision(4)
                  << "  W_cos (mean/min)      : " << rep.mean_w_cos << " / " << rep.min_w_cos << "\n"
                  << "  MatVec_cos (mean/min) : " << rep.mean_matvec_cos << " / " << rep.min_matvec_cos << "\n"
                  << std::setprecision(2)
                  << "  Mean SNR              : " << rep.mean_snr_db << " dB\n"
                  << "  Compression Ratio     : " << rep.ratio_vs_fp16 << "x vs FP16 (" << rep.total_bytes << " B)\n";
        return 0;
    }

    if (!in_path.empty()) {
        // v12.0 StreamingBaker path (default for all v12 modes)
        if (!is_legacy_baker_mode(mode)) {
            spectral::io::BakeConfig bcfg;
            bcfg.mode                = map_v12_streaming_mode(mode);
            bcfg.target_ratio        = target_ratio;
            bcfg.skip_engram         = skip_engram;
            bcfg.engram_slab_path    = engram_slab_path;
            bcfg.engram_bits         = engram_bits;
            bcfg.engram_mode         = engram_mode;
            bcfg.engram_ratio        = engram_ratio;
            bcfg.resume              = resume;
            bcfg.audit               = run_post_audit;
            bcfg.audit_ks3_baselines = ks3_baselines;
            bcfg.calib_tokens        = calib_tokens;
            bcfg.test_tokens         = test_tokens;
            bcfg.moe_clusters        = moe_clusters;
            bcfg.moe_basis_rank      = moe_rank;
            bcfg.config_json_path       = config_path;
            bcfg.calib_activations_path = calib_activations_path;
            bcfg.layer_filter        = layer_filter;
            bcfg.chain_calib_dir       = chain_calib_dir;
            bcfg.calib_ids_path        = calib_ids_path;
            bcfg.model_index_path      = model_index_path;
            bcfg.total_vram_fp16_bytes = total_vram_fp16_bytes;
            bcfg.kg_prior_path         = kg_prior_path;
            bcfg.budget_ledger_path    = budget_ledger_path;
            bcfg.enable_zvocab         = enable_zvocab;
            bcfg.stream_rows           = stream_rows;
            bcfg.dual_stream_calib     = dual_stream_calib;
            bcfg.save_loop_traj_path   = save_loop_traj_path;
            bcfg.enable_zipf_kkt       = enable_zipf_kkt;
            bcfg.enable_joint_w1w3     = enable_joint_w1w3;
            bcfg.kd_steps              = kd_steps;
            bcfg.vram_budget_mb          = vram_budget_mb;
            bcfg.quality_driven          = quality_driven;
            bcfg.quant_solver            = quant_solver;
            bcfg.enable_onq_alpha_heal   = enable_onq_heal;
            bcfg.enable_floquet_crystal  = enable_floquet_crystal;
            bcfg.enable_mera_moe         = enable_mera_moe;
            bcfg.enable_superposition_moe = enable_superposition_moe;
            bcfg.moe_hot_k               = moe_hot_k;

            spectral::io::StreamingBaker baker(bcfg);
            const auto rep = baker.bake(in_path, out_path);
            if (!rep.success) {
                std::cerr << "[spectral-bake] ERROR: " << rep.error_message << "\n";
                return 1;
            }
            std::cout << "=== Spectral-Stream-CPP v12.0 StreamingBaker (mode=" << mode
                      << ", layers=" << layer_filter << ") ===\n"
                      << "  Input      : " << in_path << " (" << rep.shards_indexed << " shard(s), "
                      << rep.tensors_indexed << " indexed)\n"
                      << "  Output     : " << rep.output_path << "\n"
                      << "  Written    : " << rep.tensors_written << " entries (moe_groups="
                      << rep.moe_groups_written << ", engram_slabbed=" << rep.engram_tensors_slabbed << ")\n"
                      << std::fixed << std::setprecision(2)
                      << "  Ratio FP16 : " << rep.effective_ratio_fp16 << "x ("
                      << (static_cast<double>(rep.total_raw_fp16_bytes) / 1e6) << " MB -> "
                      << (static_cast<double>(rep.archive_file_bytes) / 1e6) << " MB)\n"
                      << "  Peak RSS   : " << (static_cast<double>(rep.peak_rss_bytes) / (1024.0 * 1024.0)) << " MiB\n";
            if (rep.quality_driven_active || rep.kg_prior_v2_verified ||
                rep.floquet_tensors_written > 0u || rep.mera_groups_written > 0u ||
                rep.superposition_moe_groups_written > 0u || rep.tunneling_rows_refined > 0u) {
                std::cout << "  v19.0 Mode : quality_driven=" << (rep.quality_driven_active ? "ON" : "OFF")
                          << " | kg_v2=" << (rep.kg_prior_v2_verified ? "VERIFIED" : "OFF")
                          << " | solver=" << quant_solver
                          << " (tunneled_rows=" << rep.tunneling_rows_refined << ")"
                          << " | floquet=" << rep.floquet_tensors_written
                          << " | mera_moe=" << rep.mera_groups_written
                          << " | sup_moe=" << rep.superposition_moe_groups_written << "\n";
            }
            if (!rep.engram_slab_path.empty()) {
                std::cout << "  Engram Slab: " << rep.engram_slab_path << " ("
                          << (static_cast<double>(rep.engram_slab_bytes) / 1e6) << " MB, ESLB v"
                          << rep.engram_slab_version
                          << (rep.engram_slab_version == 3u ? " holo" : " dense")
                          << ", " << static_cast<unsigned>(rep.engram_bits_used) << "-bit, "
                          << rep.engram_total_rows << " rows, 4KB-aligned)\n";
            }
            if (dual_stream_calib || rep.qronos_calibrated_tensors > 0u) {
                const bool q_active = (rep.qronos_dual_applied > 0u || rep.qronos_max_x_diff_l2 > 1e-6);
                std::cout << "  QronosDual : applied=" << rep.qronos_dual_applied
                          << "/" << rep.qronos_calibrated_tensors
                          << " | ||X_ref - X_hat||=" << std::scientific << std::setprecision(3)
                          << rep.qronos_max_x_diff_l2 << std::fixed << std::setprecision(2)
                          << (q_active ? " (ACTIVE)\n" : " (SKIPPED_IDENTITY)\n");
            }
            if (run_post_audit) {
                const auto& a = rep.audit_report;
                std::cout << "  HonestAudit: integrity=" << (a.integrity_ok ? "PASS" : "FAIL")
                          << " | W_cos=" << std::setprecision(4) << a.mean_w_cos
                          << " | OOS_cos=" << a.mean_oos_cos
                          << " | OOS_SNR=" << std::setprecision(2) << a.mean_oos_snr_db << " dB"
                          << " | OOS_KL=" << std::setprecision(5) << a.mean_oos_kl << " nats\n";
                const std::string rsum = a.format_role_summary();
                if (!rsum.empty()) {
                    std::cout << "  RoleAudit  :\n" << rsum;
                }
                if (a.routed_moe_zipf_weighted && a.bucket_routed_moe.count > 0u) {
                    std::cout << "  MoE Zipf   : Zipf_OOS_cos=" << std::setprecision(4)
                              << a.bucket_routed_moe.mean_oos_cos() << "\n";
                }
                if (!a.integrity_ok || a.decode_failures > 0u || !a.zero_pruning_verified) {
                    std::cerr << "ERROR: Post-bake HonestAudit FAILED (integrity=" << (a.integrity_ok ? "PASS" : "FAIL")
                              << ", decode_failures=" << a.decode_failures
                              << ", zero_pruning=" << (a.zero_pruning_verified ? "PASS" : "FAIL") << ")\n";
                    return 1;
                }
            }
            if (enable_onq_heal) {
                std::cout << "  OnQ Heal   : Enabled (0 extra wire bytes; invoke `spectral heal` for post-bake scalar refinement)\n";
            }
            if (enable_loop_adapter) {
                if (!build_and_save_auto_loop_adapter(out_path, config_path, loop_out_path, loop_budget_mb, loop_max)) {
                    return 1;
                }
            }
            return 0;
        }

        // Legacy v2/v7/v8/v10/v11 backward-compatible modes
        spectral::io::BakeOptions opt;
        opt.skip_engram = skip_engram;
        opt.verbose = verbose;
        opt.butterfly_quality_lock = quality_lock;
        opt.butterfly_extreme_ratio = extreme_ratio;
        opt.reap_keep_ratio = reap_keep;
        opt.hot_experts_275 = hot_experts;
        opt.v11_r_in = v11_r_in;
        opt.v11_r_out = v11_r_out;
        opt.v11_tail_frac = v11_tail_frac;
        opt.v11_gauge_fix = v11_gauge;
        opt.v11_heal_ridge = v11_heal;
        if (!config_path.empty()) {
            auto bp = spectral::engine::ModelBlueprint::from_json_file(config_path);
            opt.num_layers  = static_cast<uint32_t>(bp.num_hidden_layers);
            opt.hidden_size = static_cast<uint32_t>(bp.hidden_size);
            opt.vocab_size  = static_cast<uint32_t>(bp.vocab_size);
        }

        spectral::io::BakeSummary s;
        if (mode == "gkp-v11" || mode == "v11") {
            s = spectral::io::bake_safetensors_v11(in_path, out_path, opt);
        } else if (mode == "butterfly-v10") {
            s = spectral::io::bake_safetensors_butterfly_v10(in_path, out_path, opt);
        } else if (mode == "cptc") {
            if (use_riemann && !quality_explicit) quality = "max-rd";
            spectral::io::parse_cptc_quality(quality, opt.cptc_quality);
            opt.use_riemannian = use_riemann;
            s = spectral::io::bake_safetensors_cptc_v8(in_path, out_path, opt);
        } else if (mode == "frontier") {
            opt.frontier_per_expert = true;
            s = spectral::io::bake_safetensors_frontier_v7(in_path, out_path, opt);
        } else {
            s = spectral::io::bake_safetensors_to_sstr_v2(
                in_path, out_path, opt.num_layers, opt.hidden_size, opt.vocab_size, skip_engram, verbose);
        }
        std::cout << "=== Spectral-Stream-CPP v12.0 Legacy Baker (mode=" << mode << ") ===\n"
                  << "  Input   : " << in_path << " (" << s.shards_baked << " shard(s))\n"
                  << "  Output  : " << out_path << "\n"
                  << "  Tensors : " << s.tensors_baked << (skip_engram ? " (engram skipped)" : "") << "\n"
                  << std::fixed << std::setprecision(2)
                  << "  Ratio   : " << s.compression_ratio << "x ("
                  << (static_cast<double>(s.raw_input_bytes) / 1e6) << " MB -> "
                  << (static_cast<double>(s.sstr_output_bytes) / 1e6) << " MB)\n";
        return 0;
    }

    // Default v12.0 Self-Bake Diagnostic: QAW1 -> SstrContainerWriter -> SstrContainerReader -> HonestAuditor
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.08f);
    constexpr uint32_t M = 128u, N = 128u;
    std::vector<float> W(static_cast<size_t>(M) * N);
    for (float& v : W) v = nd(rng);
    const auto X_cal = spectral::io::baker_detail::make_deterministic_activations(32u, N, 0x1200C0DEULL);
    const auto X_tst = spectral::io::baker_detail::make_deterministic_activations(16u, N, 0x12007E57ULL);

    spectral::io::CodecEncodeParams ep{};
    ep.X_calib = X_cal.data();
    ep.T_calib = 32u;
    ep.target_ratio = target_ratio;
    ep.fast_mode = true;
    std::vector<uint8_t> wire;
    const bool enc_ok = spectral::io::CodecRegistry::encode_matrix(
        spectral::CompressionFormat::QAW_V12, W.data(), M, N, ep, wire);
    if (!enc_ok) {
        std::cerr << "[spectral-bake] Self-bake QAW1 encode failed\n";
        return 1;
    }
    {
        spectral::io::SstrContainerWriter w(out_path);
        w.write_entry("model.layers.0.self_attn.q_proj.weight", M, N,
                      spectral::CompressionFormat::QAW_V12,
                      spectral::PlacementTier::VRAM_SLAB,
                      wire.data(), wire.size());
        w.finalize();
    }
    spectral::io::SstrContainerReader r(out_path, true);
    const bool ok = r.verify_integrity();
    const auto aud = spectral::io::HonestAuditor::audit_tensor(
        r, 0u, W.data(), X_tst.data(), 16u,
        spectral::io::CodecRegistry::make_honest_auditor_decoder(), false, false);
    std::cout << "=== Spectral-Stream-CPP v12.0 Self-Bake .sstr v2 (QAW1) ===\n"
              << "  Output    : " << out_path << " (CRC32C+Merkle " << (ok ? "VERIFIED" : "FAILED") << ")\n"
              << std::fixed << std::setprecision(2)
              << "  Wire Size : " << wire.size() << " B (" << aud.metrics.byte_receipt.ratio_fp16() << "x vs FP16)\n"
              << "  Fidelity  : W_cos=" << std::setprecision(4) << aud.metrics.w_cos
              << " | OOS_cos=" << aud.metrics.oos_cos
              << " | OOS_SNR=" << std::setprecision(2) << aud.metrics.oos_snr_db << " dB\n";
    return (ok && aud.decode_ok) ? 0 : 1;
}
