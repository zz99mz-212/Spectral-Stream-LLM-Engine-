// Spectral-Stream-CPP v13.0: Comprehensive Codec, DeepSeek-V4.1-Flash Parity
// & Compiler-Grade Ricci-CPG (AST / clangd LSP / Pure C++20 GLSL 4.60 ABI) + AVX2 ORCA-GCN Evaluator (`spectral-eval`)

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "spectral/aligned_arena.hpp"
#include "spectral/compression/gs_moe.hpp"
#include "spectral/compression/littlebit2.hpp"
#include "spectral/compression/reap_pruner.hpp"
#include "spectral/engine/unified_rdo_engine.hpp"
#include "spectral/eval/spectral_kg_gnn.hpp"
#include "spectral/eval/kg_sheaf_topology.hpp"
#include "spectral/eval/kg_quantum_vlasov.hpp"
#include "spectral/eval/kg_readiness_oracle.hpp"
#include "spectral/eval/kg_spectral_feasibility.hpp"
#include "spectral/eval/kg_graph_gan.hpp"
#include "spectral/frontier_lab/frontier_methods.hpp"
#include "spectral/hardware_topology.hpp"
#include "spectral/honest_metrics.hpp"
#include "spectral/io/codec_registry.hpp"
#include "spectral/io/honest_auditor.hpp"
#include "spectral/io/safetensors_reader.hpp"
#include "spectral/io/streaming_baker.hpp"
#include "spectral/kernels/avx2_fwht.hpp"
#include "spectral/kernels/avx2_lut_gemm.hpp"
#include "spectral/kernels/avx2_rans.hpp"
#include "spectral/kernels/avx2_sherry.hpp"
#include "spectral/ops/spectral_linear_op.hpp"
#include "spectral/ops/spectral_moe_op.hpp"
#include "spectral/ops/tensor_network_op.hpp"
#include "spectral/physics/plasma_phase_codec.hpp"
#include "spectral/physics/quantum_givens_unitary.hpp"
#include "spectral/physics/quantum_mera_mpo.hpp"
#include "spectral/physics/revdeq_loop_codec.hpp"
#include "spectral/runtime/deepseek_ops.hpp"

using namespace spectral;

static void print_usage() {
    std::cout << "Spectral-Stream-CPP v13.0 — Codec, DeepSeek Parity & Ricci-CPG + AVX2 ORCA-GCN Evaluator\n"
              << "Usage: spectral-eval [options] [out_json]\n\n"
              << "Options:\n"
              << "  --deepseek-parity      Run KS-6 DeepSeek-V4.1-Flash AVX2-vs-Scalar operator parity\n"
              << "  --shard <path>         Optional .safetensors shard for live QAW1/MPO2 parity check\n"
              << "  --kg-gnn               Run C++20 AVX2 Ricci-CPG Knowledge Graph & 2-Layer ORCA-GCN Engine\n"
              << "  --cpg-audit            Run all 5 Automated Bug, Unwired-Code & GLSL 4.60 ABI Audit Engines\n"
              << "  --ast                  Enable Clang Sema AST JSON extractor (clang++ -ast-dump=json)\n"
              << "  --lsp                  Enable clangd LSP JSON-RPC symbol probe\n"
              << "  --glsl-abi             Enable pure C++20 GLSL 4.60 <-> C++20 push-constant/binding ABI checker\n"
              << "  --llvm-mca             Enable optional llvm-mca Zen+ (-mcpu=znver1) throughput hook\n"
              << "  --pentad               Run v14 KG Pentad (Sheaf-BugNet, Vlasov-HPCNet, CTQW-RivalNet, Betti-WiringNet, SMT-ReadyOracle)\n"
              << "  --hpc-deep             Enable live clang++ / llvm-mca Zen+ microarchitectural probe inside Vlasov-HPCNet\n"
              << "  --mutation-bench       Run 12-mutant automated Recall/FPR verification gate (requires Recall>=95%, clean FP==0)\n"
              << "  --model-config <json>  Model config.json for SMT-ReadyOracle (default: configs/models/deepseek_v41_flash.json)\n"
              << "  --vram-budget-mb <N>   VRAM budget in MiB for SMT-ReadyOracle (default: 2304)\n"
              << "  --out-pentad <json>    Output JSON path for v14 Pentad + READINESS_CERT report\n"
              << "  --json-out <json>      Output JSON path for Nonad/Pentad report (includes graph_gan)\n"
              << "  --kg-gan               Run Engine 9: SpectralGraphGAN Active Adversarial Policy Inventor\n"
              << "  --out-kg-prior <json>  Output JSON path for certified kg_prior.json v2\n"
              << "  --gan-steps <N>        Engine 9 SpectralGraphGAN training steps (default: 200)\n"
              << "  --gan-seed <u64>       Engine 9 deterministic SplitMix64 seed\n"
              << "  --target-ratio <R>     Engine 9 target compression ratio (default: 2000.0)\n"
              << "  --out-audit <json>     Output JSON path for CPG Audit report\n"
              << "  --repo <dir>           Repository root for --kg-gnn / --cpg-audit (default: .)\n"
              << "  --logs <dir_or_file>   Optional telemetry logs/JSON dir or file for --kg-gnn / --pentad\n"
              << "  --html <html>          Optional interactive SVG Knowledge Graph HTML output\n"
              << "  --out <json>           Output JSON report path (default: BENCHMARK_REPORT.json)\n"
              << "  --help                 Show this help message\n";
}

static AlignedVec<float> make_heavy_tailed(size_t rows, size_t cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.04f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    AlignedVec<float> W(rows * cols);
    for (size_t i = 0; i < rows * cols; ++i) {
        float v = nd(rng);
        if (ud(rng) < 0.005f) v *= 6.5f;
        W[i] = v;
    }
    return W;
}

static AlignedVec<float> make_low_rank_expert(size_t rows, size_t cols, size_t r_true, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    std::vector<float> A(rows * r_true), B(r_true * cols);
    for (auto& v : A) v = nd(rng);
    for (auto& v : B) v = nd(rng);
    AlignedVec<float> W(rows * cols, 0.0f);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t k = 0; k < r_true; ++k) {
            const float a = A[r * r_true + k];
            for (size_t c = 0; c < cols; ++c) W[r * cols + c] += a * B[k * cols + c];
        }
        for (size_t c = 0; c < cols; ++c) W[r * cols + c] += nd(rng) * 0.02f;
    }
    return W;
}

static double max_abs_diff_vec(const float* a, const float* b, size_t n) noexcept {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return m;
}

static int run_kg_gnn_mode(const std::string& repo_dir,
                           const std::string& logs_path,
                           const std::string& out_json,
                           const std::string& out_html,
                           const std::string& out_audit_json,
                           bool run_cpg_audit,
                           const eval::CpgOptions& cpg_opts) {
    std::cout << "=== Spectral-Stream-CPP v13.0 Ricci-CPG & AVX2 ORCA-GCN Engine ===\n";
    auto kg = eval::build_repo_knowledge_graph(repo_dir);

    if (cpg_opts.enable_clang_ast) {
        const uint32_t added = eval::build_clang_ast_knowledge_graph(kg, cpg_opts);
        std::cout << "  Clang Sema AST     : +" << added << " nodes, +" << kg.clang_ast_edges_added << " edges\n";
    }
    if (cpg_opts.enable_lsp) {
        const uint32_t enr = eval::probe_clangd_lsp_symbols(kg, cpg_opts);
        std::cout << "  clangd LSP Probe   : " << enr << " symbols enriched, +" << kg.lsp_edges_added << " callHierarchy edges\n";
    }

    eval::ingest_telemetry_logs(kg, logs_path);

    eval::CpgAuditReport audit_rep{};
    if (run_cpg_audit) {
        audit_rep = eval::run_cpg_bug_and_wiring_audit(kg, cpg_opts);
    }

    eval::run_avx2_gat_message_passing(kg);

    std::array<uint32_t, eval::kNodeKindCount> nk{};
    for (const auto& n : kg.nodes) nk[static_cast<size_t>(n.kind)]++;
    std::array<uint32_t, eval::kEdgeKindCount> ek{};
    for (const auto& e : kg.edges) ek[static_cast<size_t>(e.kind)]++;

    std::cout << "  Repo Root          : " << kg.repo_root << "\n"
              << "  Nodes / Edges      : " << kg.nodes.size() << " nodes, " << kg.edges.size() << " directed edges\n"
              << "  Telemetry Sources  : " << kg.telemetry_sources_ingested
              << " (Peak RSS=" << std::fixed << std::setprecision(1) << kg.peak_rss_mib << " MiB)\n"
              << "  GNN Engine         : " << kg.gnn_layers_executed
              << "-Layer AVX2 R-ORCA-GAT (Sinkhorn-W1 ORC + Trained Multi-Relational Scoring, epochs="
              << kg.gnn_trained_epochs << ", loss=" << std::setprecision(4) << kg.gnn_initial_loss
              << "->" << kg.gnn_final_loss << ", tel_R2=" << kg.gnn_telemetry_r2 << ")\n"
              << "  Curvature Stats    : Hyperbolic(k<0)=" << kg.hyperbolic_edge_count
              << ", Spherical(k>0)=" << kg.spherical_edge_count
              << ", MeanORC=" << std::setprecision(4) << kg.mean_ricci_curvature
              << ", MinORC=" << kg.min_ricci_curvature
              << ", MeanBF=" << kg.mean_balanced_forman << "\n"
              << "  Nodes by Kind      :";
    for (size_t i = 0; i < eval::kNodeKindCount; ++i) {
        std::cout << " " << eval::node_kind_name(static_cast<eval::NodeKind>(i)) << "=" << nk[i];
    }
    std::cout << "\n  Edges by Kind      :";
    for (size_t i = 0; i < eval::kEdgeKindCount; ++i) {
        std::cout << " " << eval::edge_kind_name(static_cast<eval::EdgeKind>(i)) << "=" << ek[i];
    }
    std::cout << "\n";

    if (run_cpg_audit) {
        std::cout << "\n=== CPG Bug, Wiring & GLSL 4.60 ABI Audit Summary ===\n"
                  << "  Tarjan SCCs        : " << audit_rep.scc_count
                  << " SCCs (largest=" << audit_rep.largest_scc_size
                  << "), main()-reachable=" << audit_rep.main_reachable_nodes
                  << "/" << audit_rep.total_nodes << " nodes\n"
                  << "  GLSL 4.60 Shaders  : " << audit_rep.glsl_shaders_parsed
                  << " parsed | PROD_WIRED=" << audit_rep.prod_wired_shaders
                  << " | BENCH_ONLY=" << audit_rep.bench_only_shaders
                  << " | TOTALLY_UNWIRED=" << audit_rep.totally_unwired_shaders << "\n"
                  << "  C++ <-> GLSL ABI   : " << audit_rep.abi_parity.size()
                  << " shaders checked, mismatches=" << audit_rep.abi_mismatches << "\n"
                  << "  Unwired Headers    : " << audit_rep.unwired_or_test_only_headers.size()
                  << " headers not reachable from production src/\n"
                  << "  Static HPC Bugs    : " << audit_rep.hpc_bugs.size() << " findings\n";
        for (const auto& b : audit_rep.hpc_bugs) {
            std::cout << "    [" << b.severity << "] " << b.category << " @ "
                      << b.file_path << ":" << b.line_no << " — " << b.detail << "\n";
        }
        if (audit_rep.abi_mismatches > 0u) {
            for (const auto& af : audit_rep.abi_parity) {
                if (!af.push_match || !af.binding_match) {
                    std::cout << "    [ABI MISMATCH] " << af.shader_stem << " (" << af.cpp_struct
                              << "): " << af.detail << "\n";
                }
            }
        }
        std::cout << "  llvm-mca (znver1)  : " << audit_rep.llvm_mca.summary << "\n";
    }

    std::cout << "\n  Trained Multi-Relational Edge Scoring Across All " << kg.relation_category_scores.size() << " Categories:\n";
    for (const auto& rc : kg.relation_category_scores) {
        std::cout << "    " << std::left << std::setw(18) << eval::edge_kind_name(rc.kind)
                  << " edges=" << std::right << std::setw(5) << rc.edge_count
                  << " | mean_score=" << std::fixed << std::setprecision(4) << rc.mean_relation_score
                  << " | ||R_k||2=" << std::setprecision(3) << rc.learned_weight_l2
                  << (rc.top_edge_desc.empty() ? "" : (" | top=(" + rc.top_edge_desc + ")")) << "\n";
    }

    std::cout << "\n  Top-" << kg.top_bottlenecks.size()
              << " ORCA-GCN Bottlenecks & Causal Paths:\n";
    std::cout << "  " << std::left << std::setw(4) << "Rk"
              << std::setw(28) << "Symbol / Node"
              << std::setw(14) << "Kind"
              << std::right << std::setw(8) << "Impact"
              << std::setw(8) << "ORC"
              << std::setw(8) << "Risk"
              << "  Causal Path\n";
    std::cout << "  " << std::string(108, '-') << "\n";

    for (const auto& b : kg.top_bottlenecks) {
        const auto& n = kg.nodes[b.node_id];
        std::string short_lbl = n.label;
        if (short_lbl.size() > 26u) short_lbl = short_lbl.substr(0, 23u) + "...";
        std::cout << "  " << std::left << std::setw(4) << b.rank
                  << std::setw(28) << short_lbl
                  << std::setw(14) << eval::node_kind_name(n.kind)
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(8) << b.bottleneck_score
                  << std::setw(8) << b.ricci_curvature
                  << std::setw(8) << b.cascade_risk
                  << "  " << b.top_causal_path.human_readable << "\n";
    }

    if (!out_json.empty()) {
        if (!eval::export_kg_gnn_json(kg, out_json)) {
            std::cerr << "ERROR: Failed to write KG+GNN JSON to " << out_json << "\n";
            return 1;
        }
        std::cout << "\n  Exported KG JSON   : " << out_json << "\n";
    }
    if (run_cpg_audit && !out_audit_json.empty()) {
        if (!eval::export_cpg_audit_json(audit_rep, out_audit_json)) {
            std::cerr << "ERROR: Failed to write CPG Audit JSON to " << out_audit_json << "\n";
            return 1;
        }
        std::cout << "  Exported Audit JSON: " << out_audit_json << "\n";
    }
    if (!out_html.empty()) {
        if (!eval::export_kg_gnn_html(kg, out_html)) {
            std::cerr << "ERROR: Failed to write KG+GNN HTML to " << out_html << "\n";
            return 1;
        }
        std::cout << "  Exported HTML      : " << out_html << "\n";
    }
    return 0;
}

static int run_deepseek_parity(const std::string& shard_path) {
    std::cout << "=== Spectral-Stream-CPP v12.0 DeepSeek-V4.1-Flash Parity Oracle (KS-6) ===\n";
    std::mt19937 rng(20261206);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    bool all_ok = true;

    auto report_op = [&](const char* name, double err, double tol) {
        const bool pass = std::isfinite(err) && err <= tol;
        if (!pass) all_ok = false;
        std::cout << "  " << std::left << std::setw(34) << name
                  << " max_abs_diff=" << std::scientific << std::setprecision(2) << err
                  << " (tol=" << tol << ") -> " << (pass ? "PASS" : "FAIL") << "\n";
    };

    // 1. RMSNorm (eps=1e-20)
    {
        constexpr uint32_t D = 512u;
        std::vector<float> x(D), w(D), y_sc(D), y_av(D);
        for (uint32_t i = 0; i < D; ++i) { x[i] = nd(rng); w[i] = 1.0f + 0.1f * nd(rng); }
        runtime::rmsnorm_scalar(x.data(), w.data(), y_sc.data(), D, 1e-20f);
        runtime::rmsnorm_avx2(x.data(), w.data(), y_av.data(), D, 1e-20f);
        report_op("RMSNorm (eps=1e-20)", max_abs_diff_vec(y_sc.data(), y_av.data(), D), 1e-5);
    }

    // 2. mHC 4-Stream Sinkhorn-20 + Collapse + Expand
    {
        constexpr uint32_t D = 128u;
        std::vector<float> h4(4u * D), hc_proj(24u * 4u * D), hc_base(24u), hc_scale(3u);
        for (float& v : h4) v = nd(rng);
        for (float& v : hc_proj) v = nd(rng) * 0.05f;
        for (float& v : hc_base) v = nd(rng) * 0.1f;
        hc_scale[0] = 0.25f; hc_scale[1] = 0.25f; hc_scale[2] = 0.25f;

        float pre_sc[4], post_sc[4], comb_sc[16];
        float pre_av[4], post_av[4], comb_av[16];
        runtime::mhc_compute_mix_sinkhorn20_scalar(
            h4.data(), hc_proj.data(), hc_base.data(), hc_scale.data(), D, pre_sc, post_sc, comb_sc);
        runtime::mhc_compute_mix_sinkhorn20_avx2(
            h4.data(), hc_proj.data(), hc_base.data(), hc_scale.data(), D, pre_av, post_av, comb_av);
        const double mix_err = std::max({
            max_abs_diff_vec(pre_sc, pre_av, 4u),
            max_abs_diff_vec(post_sc, post_av, 4u),
            max_abs_diff_vec(comb_sc, comb_av, 16u)
        });
        report_op("mHC Sinkhorn-20 Mix (4x4)", mix_err, 1e-4);

        std::vector<float> col_sc(D), col_av(D);
        runtime::mhc_collapse_4stream_scalar(h4.data(), pre_sc, col_sc.data(), D);
        runtime::mhc_collapse_4stream_avx2(h4.data(), pre_sc, col_av.data(), D);
        report_op("mHC 4-Stream Collapse", max_abs_diff_vec(col_sc.data(), col_av.data(), D), 1e-5);

        std::vector<float> exp_sc = h4, exp_av = h4;
        runtime::mhc_expand_4stream_scalar(exp_sc.data(), col_sc.data(), post_sc, comb_sc, D);
        runtime::mhc_expand_4stream_avx2(exp_av.data(), col_sc.data(), post_sc, comb_sc, D);
        report_op("mHC 4-Stream Expand", max_abs_diff_vec(exp_sc.data(), exp_av.data(), 4u * D), 1e-5);
    }

    // 3. MoE Router sqrt(softplus(z)) Top-K
    {
        constexpr uint32_t E = 64u, D = 128u, K = 8u;
        std::vector<float> gw(E * D), x(D), bias(E, 0.0f), w_sc(K), w_av(K), sc_buf(E), sel_buf(E);
        std::vector<uint16_t> idx_sc(K), idx_av(K);
        for (float& v : gw) v = nd(rng) * 0.2f;
        for (float& v : x) v = nd(rng);
        for (float& v : bias) v = nd(rng) * 0.05f;
        runtime::moe_route_sqrt_softplus_scalar(
            x.data(), gw.data(), bias.data(), nullptr, false, D, E, K, 2.5f,
            idx_sc.data(), w_sc.data(), sc_buf.data(), sel_buf.data());
        runtime::moe_route_sqrt_softplus_avx2(
            x.data(), gw.data(), bias.data(), nullptr, false, D, E, K, 2.5f,
            idx_av.data(), w_av.data(), sc_buf.data(), sel_buf.data());
        double r_err = max_abs_diff_vec(w_sc.data(), w_av.data(), K);
        for (uint32_t k = 0; k < K; ++k) if (idx_sc[k] != idx_av[k]) r_err = 1.0;
        report_op("MoE Router sqrt(softplus) Top-8", r_err, 1e-5);
    }

    // 4. Asymmetric Clamped SwiGLU & GELU-tanh
    {
        constexpr uint32_t N = 512u;
        std::vector<float> g(N), u(N), o_sc(N), o_av(N);
        for (uint32_t i = 0; i < N; ++i) { g[i] = nd(rng) * 4.0f; u[i] = nd(rng) * 4.0f; }
        runtime::swiglu_asymmetric_clamped_scalar(g.data(), u.data(), o_sc.data(), N, 1.0f, 10.0f);
        runtime::swiglu_asymmetric_clamped_avx2(g.data(), u.data(), o_av.data(), N, 1.0f, 10.0f);
        report_op("SwiGLU Asymmetric Clamped (10.0)", max_abs_diff_vec(o_sc.data(), o_av.data(), N), 1e-4);

        runtime::gelu_tanh_scalar(g.data(), o_sc.data(), N);
        runtime::gelu_tanh_avx2(g.data(), o_av.data(), N);
        report_op("GELU-tanh Activation", max_abs_diff_vec(o_sc.data(), o_av.data(), N), 1e-4);
    }

    // 5. Optional live safetensors shard QAW1/MPO2 parity evaluation
    if (!shard_path.empty()) {
        io::MultiShardSafetensorsIndex idx;
        idx.open(shard_path);
        for (const auto& kv : idx.entries()) {
            const auto& m = kv.second.meta;
            if (io::SafetensorsReader::is_scale_helper_tensor(m.name) || m.shape.size() != 2u) continue;
            const uint32_t M = static_cast<uint32_t>(m.shape[0]);
            const uint32_t N = static_cast<uint32_t>(m.shape[1]);
            if (M < 16u || N < 16u || static_cast<uint64_t>(M) * N > 4096ULL * 4096ULL) continue;
            const auto W = idx.read_tensor_f32(m.name);
            const auto X_cal = io::baker_detail::make_deterministic_activations(32u, N, 0xCA11B001ULL);
            const auto X_tst = io::baker_detail::make_deterministic_activations(16u, N, 0x7E570001ULL);
            io::CodecEncodeParams ep{};
            ep.X_calib = X_cal.data(); ep.T_calib = 32u; ep.target_ratio = 8.0; ep.fast_mode = true;
            std::vector<uint8_t> wire;
            std::vector<float> rec;
            if (io::CodecRegistry::encode_matrix(CompressionFormat::QAW_V12, W.data(), M, N, ep, wire) &&
                io::CodecRegistry::reconstruct_f32(CompressionFormat::QAW_V12, M, N, wire, rec)) {
                double oos_cos = 0.0, oos_snr = 0.0, oos_kl = 0.0;
                io::detail::eval_oos_y(W.data(), rec.data(), X_tst.data(), M, N, 16u, oos_cos, oos_snr, oos_kl);
                std::cout << "  [Live Shard QAW1] " << m.name << " (" << M << "x" << N << "): "
                          << std::fixed << std::setprecision(4) << "OOS_cos=" << oos_cos
                          << " | OOS_SNR=" << std::setprecision(2) << oos_snr << " dB"
                          << " | wire=" << wire.size() << " B\n";
            }
            break;
        }
    }

    std::cout << "  KS-6 DeepSeek Parity Verdict : " << (all_ok ? "ALL PASSED" : "FAILED") << "\n";
    return all_ok ? 0 : 1;
}

static int run_pentad_mode(const std::string& repo_dir,
                           const std::string& model_cfg_path,
                           uint32_t vram_budget_mb,
                           bool hpc_deep,
                           bool run_mutation,
                           const std::string& out_pentad_json,
                           const std::string& logs_path,
                           bool run_kg_gan,
                           const eval::GraphGanConfig& gan_cfg,
                           const std::string& out_kg_prior_json,
                           const eval::CpgOptions& cpg_opts) {
    eval::KnowledgeGraph kg = eval::build_repo_knowledge_graph(repo_dir);
    if (cpg_opts.enable_clang_ast) {
        (void)eval::build_clang_ast_knowledge_graph(kg, cpg_opts);
    }
    if (cpg_opts.enable_lsp) {
        (void)eval::probe_clangd_lsp_symbols(kg, cpg_opts);
    }
    eval::ingest_telemetry_logs(kg, logs_path);
    eval::CpgOptions copts = cpg_opts;
    copts.enable_glsl_abi = true;
    eval::run_cpg_bug_and_wiring_audit(kg, copts);

    const auto sb   = eval::run_sheaf_and_betti_engines(kg, repo_dir);
    const auto vh   = eval::run_vlasov_hpc_engine(kg, repo_dir, hpc_deep);
    const auto cr   = eval::run_ctqw_rival_engine(repo_dir);
    const auto hyg  = eval::run_intelligence_hygiene_audit(repo_dir, model_cfg_path, vram_budget_mb);
    const auto nb   = eval::run_notebook_contract_audit(repo_dir);
    const auto cert = eval::run_smt_readiness_oracle(sb, model_cfg_path, vram_budget_mb, gan_cfg.target_ratio, hyg.has_zvocab_codec);
    const uint32_t mm_ref_budget = (vram_budget_mb == 0u || vram_budget_mb < 2304u) ? 2304u : vram_budget_mb;
    const auto mm_certs = eval::run_multimodel_readiness_matrix(sb, repo_dir, mm_ref_budget, hyg.has_zvocab_codec);

    std::cout << "====================================================================================================\n"
              << "SPECTRAL-STREAM-CPP v18.0 — KG OCTAD (ENGINES 1-8 + 28-MUTATION GATE + RFC 6962 MERKLE RECEIPT)\n"
              << "====================================================================================================\n"
              << "  KG Coverage        : nodes=" << kg.nodes.size()
              << " | edges=" << kg.edges.size()
              << " | clang_ast=" << kg.clang_ast_nodes_added << "n/+" << kg.clang_ast_edges_added << "e"
              << " | lsp=" << kg.lsp_symbols_enriched << "s/+" << kg.lsp_edges_added << "e"
              << " | non_cpp_indexed=" << kg.indexed_non_cpp_files
              << " | misclassified_active_headers=" << kg.audit_report.misclassified_active_count << "\n"
              << "  Telemetry Ingest   : sources=" << kg.telemetry_sources_ingested
              << " | Peak RSS=" << std::fixed << std::setprecision(1) << kg.peak_rss_mib << " MiB"
              << (kg.telemetry_scorecard_path.empty() ? "" : (" (" + kg.telemetry_scorecard_path + ")")) << "\n"
              << "  Hardware Envelope  : " << HardwareTopology::cached().summary_line() << "\n";

    // Engine 1: Sheaf-BugNet
    std::cout << "\n[Engine 1: Sheaf-BugNet — Cellular Sheaf Diffusion & H^1 Cohomology]\n"
              << "  Contract Graph     : " << sb.sheaf_nodes << " stalk nodes, " << sb.sheaf_edges << " restriction edges\n"
              << "  Dirichlet Energy   : " << std::fixed << std::setprecision(5) << sb.total_dirichlet_energy
              << " | H^1 Obstructions=" << sb.h1_obstructions << "\n";
    for (const auto& b : sb.sheaf_bugs) {
        std::cout << "    [" << b.severity << "] " << b.category << " (E=" << std::setprecision(3) << b.h1_energy
                  << ") @ " << b.file_path << ":" << b.line_no << " — " << b.detail << "\n";
    }

    // Engine 2: Vlasov-HPCNet
    std::cout << "\n[Engine 2: Vlasov-HPCNet — Symplectic Plasma AVX2 Zen+ & RDNA 2 Wave32 Optimizer]\n"
              << "  Scanned            : hot_loops=" << vh.hot_loops_scanned
              << " | avx2_sites=" << vh.avx2_sites_verified
              << " | rdna2_shaders=" << vh.rdna2_shaders_profiled
              << " | opportunities=" << vh.opportunities.size() << "\n";
    if (vh.zenplus_mca_rthroughput > 0.0) {
        std::cout << "  llvm-mca (znver1)  : dot_f32_avx2 Block RThroughput=" << std::setprecision(2)
                  << vh.zenplus_mca_rthroughput << " cyc\n";
    }
    const size_t show_hpc = std::min<size_t>(12u, vh.opportunities.size());
    for (size_t i = 0; i < show_hpc; ++i) {
        const auto& o = vh.opportunities[i];
        std::cout << "    [" << std::setw(2) << (i + 1u) << "] " << o.category << " (" << o.target_hw
                  << ") @ " << o.file_path << ":" << o.line_no
                  << " | lambda_D=" << std::setprecision(2) << o.debye_length
                  << " R_M=" << o.mirror_ratio << " — " << o.recommendation << "\n";
    }

    // Engine 3: CTQW-RivalNet
    std::cout << "\n[Engine 3: CTQW-RivalNet — Magnetic-Laplacian Quantum Walk + E-Graph Competing Systems]\n"
              << "  E-Classes Built    : " << cr.eclasses_built
              << " | CTQW Subgraphs=" << cr.ctqw_subgraphs_walked
              << " | DuplicateHelpers=" << cr.duplicate_helpers
              << " | CompetingCodecs=" << cr.competing_codecs << "\n";
    const size_t show_riv = std::min<size_t>(12u, cr.rivals.size());
    for (size_t i = 0; i < show_riv; ++i) {
        const auto& r = cr.rivals[i];
        std::cout << "    [" << r.kind << "] " << r.eclass_name << " | CTQW_sim=" << std::setprecision(4) << r.ctqw_similarity
                  << " S_vN=" << std::setprecision(3) << r.entanglement_s
                  << " | " << r.impl_a_file << ":" << r.impl_a_line
                  << " <-> " << r.impl_b_file << ":" << r.impl_b_line
                  << " -> " << r.action << "\n";
    }

    // Engine 4: Betti-WiringNet
    std::cout << "\n[Engine 4: Betti-WiringNet — Directed Flag-Complex Homology + Wire/CLI Reachability]\n"
              << "  Betti Numbers      : B0(islands)=" << sb.betti_0_islands
              << " | B1(cycles)=" << sb.betti_1_cycles
              << " | B2(divergent_diamonds)=" << sb.betti_2_diamonds << "\n"
              << "  Contract Flows     : cli_flags=" << sb.cli_flags.size()
              << " (orphaned=" << sb.orphaned_cli_flags
              << ") | wire_magics=" << sb.wire_flows.size()
              << " (broken=" << sb.broken_wire_flows << ")"
              << " | CompressionFormat_bound=" << sb.bound_compression_formats << "\n";
    for (const auto& f : sb.betti_findings) {
        if (f.kind != "B2_DIVERGENT_DIAMOND") {
            std::cout << "    [" << f.kind << "] " << f.source_node << " -> " << f.sink_node << " — " << f.detail << "\n";
        }
    }

    // Engine 5: SMT-ReadyOracle
    std::cout << "\n[Engine 5: SMT-ReadyOracle — Deterministic End-to-End Checkpoint Readiness Certificate]\n"
              << "  Model Config       : " << cert.model_config_path
              << " (L=" << cert.num_layers << ", D=" << cert.hidden_size
              << ", V=" << cert.vocab_size << ", E=" << cert.num_experts << ")\n"
              << "  Projected Envelope : VRAM=" << std::setprecision(1) << cert.projected_vram_mib
              << " MiB (cap 7680) | MALL=" << cert.projected_mall_mib
              << " MiB (cap 32) | DRAM=" << cert.projected_dram_mib
              << " MiB | EngramVRAM=0.0 MiB | MoE/layer=" << cert.per_layer_moe_mib << " MiB\n"
              << "  Datalog Rules      : " << cert.datalog_rules_fired << " clauses verified | VERDICT=" << cert.verdict << "\n";
    for (const auto& bl : cert.blockers) {
        std::cout << "    [BLOCKER] " << bl << "\n";
    }
    if (!mm_certs.empty()) {
        std::cout << "  Multi-Model Matrix : (" << mm_certs.size() << " architectures in configs/models/)\n";
        for (const auto& mc : mm_certs) {
            std::cout << "    [" << mc.verdict << "] " << mc.model_config_path
                      << " (L=" << mc.num_layers << ", D=" << mc.hidden_size << ", E=" << mc.num_experts
                      << ") | VRAM=" << std::setprecision(1) << mc.projected_vram_mib
                      << " MiB | MALL=" << mc.projected_mall_mib << " MiB\n";
        }
    }

    // Engine 6: Intelligence-Hygiene, Model-Agnosticism & Lyapunov Cascade Stability
    std::cout << "\n[Engine 6: KG v15 Intelligence-Hygiene, Anti-Hardcode & Lyapunov Cascade Auditor]\n"
              << "  Scanned Files      : " << hyg.files_scanned
              << " | Findings=" << hyg.total_findings
              << " (fake_dynamic=" << hyg.fake_dynamic_count
              << ", stubs=" << hyg.stub_placeholder_count
              << ", runtime_drift=" << hyg.runtime_drift_count
              << ", model_lockin=" << hyg.model_lockin_count
              << ", open_loop=" << hyg.open_loop_count << ")\n"
              << "  Dynamic Capability : live_SV_gamma=" << (hyg.calls_live_sv_gamma ? "YES" : "NO")
              << " | PontryaginBank=" << (hyg.has_pontryagin_bank ? "YES" : "NO")
              << " | FreeProbMP=" << (hyg.has_free_prob_mp ? "YES" : "NO")
              << " | Z-VOCAB=" << (hyg.has_zvocab_codec ? "YES" : "NO")
              << " | MERA-MoE=" << (hyg.has_mera_moe_codec ? "YES" : "NO")
              << " | Floquet=" << (hyg.has_floquet_templates ? "YES" : "NO") << "\n"
              << "  Lyapunov Cascade   : model=" << hyg.lyapunov.model_type
              << " (L=" << hyg.lyapunov.num_layers << ") | TotalProj=" << std::setprecision(1)
              << hyg.lyapunov.projected_total_mb << " MiB (vocab=" << hyg.lyapunov.projected_vocab_mb
              << " MiB, ratio=" << hyg.lyapunov.projected_total_ratio << "x) | L_end_cos="
              << std::setprecision(4) << hyg.lyapunov.projected_end_cos
              << " | lambda=" << std::setprecision(5) << hyg.lyapunov.mean_lyapunov_lambda
              << " | STABLE=" << (hyg.lyapunov.cascade_stable ? "YES" : "NO") << "\n";
    for (const auto& hf : hyg.findings) {
        std::cout << "    [" << hf.severity << "] " << hf.category << " @ " << hf.file_path
                  << ":" << hf.line_no << " (" << hf.symbol << ") — " << hf.detail << "\n";
    }

    // Engine 7: KG v16 Notebook-Engine Contract Auditor
    std::cout << "\n[Engine 7: KG v16 Notebook-Engine Contract & Export Sync Auditor]\n"
              << "  Notebook           : " << nb.notebook_path
              << " | CLI Flags Checked=" << nb.flags_checked
              << " (unknown=" << nb.unknown_flags << ")"
              << " | Findings=" << nb.total_findings << "\n"
              << "  Intelligence Wire  : --kg-prior=" << (nb.passes_kg_prior ? "YES" : "NO")
              << " | --budget-ledger=" << (nb.passes_ledger ? "YES" : "NO")
              << " | --zvocab=" << (nb.passes_zvocab ? "YES" : "NO")
              << " | ExporterSynced=" << (nb.exporter_synced ? "YES" : "NO")
              << " | wkv_b_layout=" << (nb.wkv_b_interleaved_ok ? "INTERLEAVED" : "PLANAR_BUG")
              << " | bpe_256=" << (nb.bpe_256_table_ok ? "OK" : "TRUNCATED") << "\n";
    for (const auto& nf : nb.findings) {
        std::cout << "    [" << nf.severity << "] " << nf.category << " @ " << nf.file_path
                  << ":" << nf.line_no << " — " << nf.detail << "\n";
    }

    // Engine 8: KG v16.1 SpectralFeasibilityOracle (Physical-Law / Eckart-Young / Subspace / Whitener Auditor)
    const auto sf = eval::run_spectral_feasibility_oracle(repo_dir, model_cfg_path, vram_budget_mb, logs_path);
    std::cout << "\n[Engine 8: KG v16.1 SpectralFeasibilityOracle — Deterministic Physical-Law & Subspace Auditor]\n"
              << "  Model Geometry     : " << sf.model_type << " (L=" << sf.num_layers
              << ", D=" << sf.hidden_size << ", I=" << sf.intermediate_size
              << ", E=" << sf.n_routed_experts << ", budget=" << sf.vram_budget_mb << " MiB)\n"
              << "  Live Code Extracts : lb2_cap=" << (sf.lb2_max_elems_cap / (1024ULL * 1024ULL))
              << "M (L" << sf.lb2_cap_line << ") | dense_MXFP4=" << (sf.has_dense_mxfp4_fastpath ? "YES" : "NO")
              << " | moe_max_rb=" << sf.moe_max_rb_cap << " (L" << sf.moe_max_rb_line
              << ") | moe_C4=" << (sf.has_moe_cluster_c4_guard ? "YES" : "NO")
              << " | moe_Zipf4b=" << (sf.has_moe_zipf_hot_core_protection ? "YES" : "NO")
              << " | nb_moe_rank=" << sf.nb_moe_rank
              << " | CALIB_TOKENS=" << sf.nb_calib_tokens << " (L" << sf.nb_calib_line
              << ") | LedoitWolf=" << (sf.has_ledoit_wolf_shrinkage ? "YES" : "NO") << "\n"
              << "  Physical Bounds    : dense_locked_out=" << sf.dense_projs_locked_out_of_fullrank
              << "/" << sf.dense_projs_total
              << " | dense_SVD_Wcos_ceil=" << std::fixed << std::setprecision(4) << sf.dense_svd_wcos_ceiling
              << " | mlp_SVD_Wcos_ceil=" << sf.shared_mlp_svd_wcos_ceiling
              << " | moe_subspace_Wcos_ceil=" << sf.moe_subspace_wcos_ceiling
              << " | whitener_cov=" << std::setprecision(3) << (sf.whitener_phase_coverage * 100.0)
              << "% | SVD_FLOP_mult=" << std::setprecision(1) << sf.svd_vs_fullrank_flop_multiplier << "x\n";
    if (sf.telemetry.has_scorecard || sf.telemetry.has_stage_l1_log) {
        std::cout << "  [Colab Telemetry Cross-Check] ";
        if (sf.telemetry.has_scorecard) {
            std::cout << "dense_attn OOS_cos=" << std::fixed << std::setprecision(4) << sf.telemetry.dense_attn_oos_cos
                      << " (KG_SVD_ceil=" << sf.dense_svd_wcos_ceiling << ")"
                      << " | shared_mlp OOS_cos=" << sf.telemetry.shared_mlp_oos_cos
                      << " (KG_SVD_ceil=" << sf.shared_mlp_svd_wcos_ceiling << ")"
                      << " | routed_moe Zipf_OOS_cos=" << sf.telemetry.routed_moe_zipf_oos_cos
                      << " (C=" << sf.telemetry.last_moe_clusters
                      << ", KG_subspace_ceil=" << sf.moe_subspace_wcos_ceiling << ")"
                      << " | layer_000=" << std::setprecision(1) << sf.telemetry.layer0_elapsed_sec << "s";
        }
        if (sf.telemetry.has_stage_l1_log) {
            if (sf.telemetry.has_scorecard) std::cout << " | ";
            std::cout << "Stage-L1.4 Zipf-KKT OOS_cos=" << std::fixed << std::setprecision(4)
                      << sf.telemetry.stage_l14_zipf_kkt_oos_cos;
        }
        std::cout << "\n";
    }
    std::cout << "  Spectral Diag      : tiny_rankme_frac=" << std::fixed << std::setprecision(4) << sf.diag_rankme_frac
              << " | tiny_tc_gaussian=" << sf.diag_tc_gaussian
              << " | W2_subspace_ceil=" << sf.moe_w2_subspace_wcos_ceiling << "\n"
              << "  KG v2 Merkle/Gate  : RFC6962_root=" << sf.merkle_receipt.merkle_root_hex.substr(0, 16)
              << "... (leaves=" << sf.merkle_receipt.leaf_count
              << ") | PromotionGate=" << sf.promotion_gate.rungs_passed << "/6"
              << " | Nonconformance=" << sf.promotion_gate.nonconformance_ledger.size() << "\n"
              << "  Feasibility Verdict: " << sf.verdict << " (" << sf.findings.size() << " deterministic physical-law findings)\n";
    for (const auto& f : sf.findings) {
        std::cout << "    [" << f.id << "|" << f.severity << "] " << f.category
                  << " @ " << f.file_path << ":" << f.line_no << " (" << f.symbol << ")\n"
                  << "        Proof: " << f.proof << "\n";
    }

    eval::GanPriorCertificate gan_cert{};
    bool kg_prior_export_ok = true;
    bool pentad_export_ok   = true;
    if (run_kg_gan) {
        if (kg.gnn_layers_executed == 0u) {
            eval::run_avx2_gat_message_passing(kg);
        }
        gan_cert = eval::run_spectral_graph_gan(kg, sf, hyg, model_cfg_path, logs_path, gan_cfg);
        std::cout << "\n[Engine 9: SpectralGraphGAN — Active Adversarial Policy Inventor]\n"
                  << "  Model / Seed       : " << gan_cert.model_type
                  << " | seed=" << gan_cert.deterministic_seed
                  << " | target_ratio=" << std::fixed << std::setprecision(1) << gan_cert.target_ratio << "x\n"
                  << "  Critic / Lyapunov  : Lip(D)=" << std::setprecision(4) << gan_cert.critic_lipschitz_bound
                  << " (<=1.0) | W_gap=" << gan_cert.final_wasserstein_gap
                  << " | GP+R1=" << gan_cert.final_gp_r1_penalty
                  << " | AntiAxiom=" << gan_cert.final_anti_axiom_loss
                  << " | H(codec)=" << gan_cert.final_codec_entropy << "\n"
                  << "  Cascade / Envelope : lambda_max=" << std::setprecision(5) << gan_cert.lyapunov_lambda_max
                  << " (<0) | L_end_cos=" << std::setprecision(4) << gan_cert.projected_end_cos
                  << " | VRAM=" << std::setprecision(1) << gan_cert.projected_vram_mib
                  << " MiB | MALL=" << gan_cert.projected_mall_mib << " MiB\n"
                  << "  Replay / Digest    : valid=" << gan_cert.replay_entries_valid
                  << " (real_tel=" << gan_cert.replay_real_telemetry
                  << ", anchors=" << gan_cert.replay_prior_anchors
                  << ") | rejected=" << gan_cert.replay_entries_rejected
                  << " | sha256=" << gan_cert.certificate_sha256_hex.substr(0, 16) << "...\n"
                  << "  R&D Go/No-Go Gate  : " << gan_cert.go_no_go_verdict << " — " << gan_cert.rd_advisory << "\n"
                  << "  GAN Verdict        : certified_feasible=" << (gan_cert.certified_feasible ? "true" : "false") << "\n";
        if (!out_kg_prior_json.empty()) {
            if (eval::export_gan_prior_json(gan_cert, out_kg_prior_json)) {
                std::cout << "  Exported KG Prior  : " << out_kg_prior_json << "\n";
            } else {
                std::cerr << "ERROR: Failed to export kg_prior.json to " << out_kg_prior_json << "\n";
                kg_prior_export_ok = false;
            }
        }
    }

    if (!out_pentad_json.empty()) {
        if (eval::export_pentad_report_json(sb, vh, cr, cert, out_pentad_json, &hyg, &mm_certs, &nb, &sf)) {
            if (run_kg_gan) {
                std::ifstream ifs(out_pentad_json, std::ios::binary);
                std::ostringstream oss;
                oss << ifs.rdbuf();
                std::string jtxt = oss.str();
                const size_t last_brace = jtxt.rfind('}');
                if (last_brace != std::string::npos) {
                    std::string head = jtxt.substr(0u, last_brace);
                    while (!head.empty() && (head.back() == ' ' || head.back() == '\n' || head.back() == '\r' || head.back() == '\t')) {
                        head.pop_back();
                    }
                    std::ofstream ofs(out_pentad_json, std::ios::binary);
                    ofs << head << ",\n  \"graph_gan\": " << eval::format_gan_prior_json(gan_cert, 2) << "\n}\n";
                }
            }
            std::cout << "  Exported KG v19 JSON: " << out_pentad_json << "\n";
        } else {
            std::cerr << "ERROR: Failed to export pentad JSON to " << out_pentad_json << "\n";
            pentad_export_ok = false;
        }
    }

    bool mm_all_ready = true;
    for (const auto& mc : mm_certs) {
        if (mc.verdict != "READY") mm_all_ready = false;
    }

    const std::filesystem::path root_p(repo_dir);
    const bool m26_vk_ok   = !eval::oracle_detail::detect_vk_whole_size_descriptor_bug(root_p);
    const bool m27_sh_ok   = !eval::oracle_detail::detect_shader_double_route_scale_bug(root_p);
    const bool m29_mc_ok   = !eval::oracle_detail::detect_gan_mode_collapse_bug(root_p);
    const bool m30_cb_ok   = !eval::oracle_detail::detect_gan_critic_bypass_bug(root_p);
    const bool m31_aa_ok   = !eval::oracle_detail::detect_gan_anti_axiom_zero_bug(root_p);
    const bool m32_rp_ok   = !eval::oracle_detail::detect_gan_poisoned_replay_bug(root_p);
    const bool m33_nd_ok   = !eval::oracle_detail::detect_gan_nondet_prng_bug(root_p);
    const bool m34_crc_ok  = !eval::oracle_detail::detect_crc32c_poly_drift_bug(root_p);
    const bool live_invariants_ok = m26_vk_ok && m27_sh_ok && m29_mc_ok && m30_cb_ok &&
                                    m31_aa_ok && m32_rp_ok && m33_nd_ok && m34_crc_ok &&
                                    nb.wkv_b_interleaved_ok && nb.bpe_256_table_ok &&
                                    cr.wire_symmetry_bugs.empty();

    const bool engine8_feasible = (sf.verdict == "FEASIBLE") && sf.findings.empty();
    bool all_ok = (sb.h1_obstructions == 0u) && (cert.verdict == "READY") && mm_all_ready &&
                  (sb.orphaned_cli_flags == 0u) && (sb.broken_wire_flows == 0u) &&
                  (kg.audit_report.abi_mismatches == 0u) && kg.audit_report.hpc_bugs.empty() &&
                  (kg.audit_report.misclassified_active_count == 0u) &&
                  (hyg.total_findings == 0u) && (nb.total_findings == 0u) &&
                  live_invariants_ok && kg_prior_export_ok && pentad_export_ok;
    all_ok = all_ok && engine8_feasible;
    if (run_kg_gan) {
        all_ok = all_ok && gan_cert.certified_feasible &&
                 (gan_cert.critic_lipschitz_bound <= 1.0f) &&
                 (gan_cert.lyapunov_lambda_max < 0.0);
    }

    if (run_mutation) {
        std::cout << "\n[External Proof Gate: 28-Bug Automated Mutation Benchmark (KG v18 M01..M28)]\n";
        const auto mrep = eval::run_pentad_mutation_benchmark(repo_dir);
        for (const auto& c : mrep.cases) {
            std::cout << "    [" << c.id << "] " << (c.detected ? "CAUGHT" : "MISSED")
                      << " (" << std::setw(18) << std::left << c.detector_engine << std::right
                      << ") — " << c.description << "\n";
        }
        std::cout << "  Mutation Verdict   : Recall=" << std::setprecision(1) << mrep.recall_pct
                  << "% (" << mrep.detected_count << "/" << mrep.total_mutants
                  << ") | Clean-HEAD FP=" << mrep.clean_fp_count
                  << " | GATE=" << (mrep.gate_passed ? "PASS" : "FAIL") << "\n";
        all_ok = all_ok && mrep.gate_passed;
    }

    if (!all_ok) {
        std::cout << "\n[GATE_FAIL SUMMARY]\n";
        if (sb.h1_obstructions != 0u) std::cout << "  - Engine 1 Sheaf-BugNet: h1_obstructions=" << sb.h1_obstructions << "\n";
        if (sb.orphaned_cli_flags != 0u) std::cout << "  - Engine 4 Betti-WiringNet: orphaned_cli_flags=" << sb.orphaned_cli_flags << "\n";
        if (sb.broken_wire_flows != 0u) std::cout << "  - Engine 4 Betti-WiringNet: broken_wire_flows=" << sb.broken_wire_flows << "\n";
        if (cert.verdict != "READY") {
            std::cout << "  - Engine 5 SMT-ReadyOracle: verdict=" << cert.verdict << "\n";
            for (const auto& bl : cert.blockers) std::cout << "      [BLOCKER] " << bl << "\n";
        }
        if (!mm_all_ready) {
            for (const auto& mc : mm_certs) {
                if (mc.verdict != "READY") {
                    std::cout << "  - Engine 5 Multi-Model Matrix: [" << mc.verdict << "] " << mc.model_config_path << "\n";
                }
            }
        }
        if (kg.audit_report.abi_mismatches != 0u) std::cout << "  - CPG Audit: abi_mismatches=" << kg.audit_report.abi_mismatches << "\n";
        if (!kg.audit_report.hpc_bugs.empty()) std::cout << "  - CPG Audit: hpc_bugs=" << kg.audit_report.hpc_bugs.size() << "\n";
        if (kg.audit_report.misclassified_active_count != 0u) std::cout << "  - CPG Audit: misclassified_active=" << kg.audit_report.misclassified_active_count << "\n";
        if (hyg.total_findings != 0u) std::cout << "  - Engine 6 Intelligence-Hygiene: findings=" << hyg.total_findings << "\n";
        if (nb.total_findings != 0u) std::cout << "  - Engine 7 Notebook-Contract: findings=" << nb.total_findings << "\n";
        if (!engine8_feasible) std::cout << "  - Engine 8 SpectralFeasibilityOracle: verdict=" << sf.verdict << " findings=" << sf.findings.size() << "\n";
        if (!live_invariants_ok) {
            std::cout << "  - Live Contract Invariants (M21/M24..M34): "
                      << "wkv_b=" << nb.wkv_b_interleaved_ok << " bpe256=" << nb.bpe_256_table_ok
                      << " wire_sym=" << cr.wire_symmetry_bugs.empty()
                      << " vk_slab=" << m26_vk_ok << " sh_route=" << m27_sh_ok
                      << " gan_mc=" << m29_mc_ok << " gan_cb=" << m30_cb_ok
                      << " gan_aa=" << m31_aa_ok << " gan_rp=" << m32_rp_ok
                      << " gan_nd=" << m33_nd_ok << " crc_poly=" << m34_crc_ok << "\n";
        }
        if (!kg_prior_export_ok) std::cout << "  - Export: failed to write --out-kg-prior\n";
        if (!pentad_export_ok) std::cout << "  - Export: failed to write --out-pentad\n";
        if (run_kg_gan && (!gan_cert.certified_feasible || gan_cert.critic_lipschitz_bound > 1.0f || gan_cert.lyapunov_lambda_max >= 0.0)) {
            std::cout << "  - Engine 9 SpectralGraphGAN: certified_feasible=" << (gan_cert.certified_feasible ? "true" : "false")
                      << " Lip=" << gan_cert.critic_lipschitz_bound
                      << " lambda_max=" << gan_cert.lyapunov_lambda_max
                      << " advisory=" << gan_cert.rd_advisory << "\n";
        }
    }
    std::cout << "====================================================================================================\n";
    return all_ok ? 0 : 1;
}

int main(int argc, char** argv) {
    std::string out_json = "BENCHMARK_REPORT.json";
    std::string out_html;
    std::string out_audit_json;
    std::string out_pentad_json;
    std::string out_kg_prior_json;
    std::string model_cfg_path = "configs/models/deepseek_v41_flash.json";
    std::string shard_path;
    std::string repo_dir = ".";
    std::string logs_path;
    uint32_t vram_budget_mb = 2304u;
    bool deepseek_parity = false;
    bool kg_gnn_mode = false;
    bool cpg_audit_mode = false;
    bool pentad_mode = false;
    bool hpc_deep = false;
    bool mutation_bench = false;
    bool kg_gan_mode = false;
    bool out_explicit = false;
    eval::CpgOptions cpg_opts{};
    eval::GraphGanConfig gan_cfg{};
    {
        const auto& hw = HardwareTopology::cached();
        gan_cfg.l1d_kib    = static_cast<float>(hw.l1d_bytes) / 1024.0f;
        gan_cfg.l2_kib     = static_cast<float>(hw.l2_bytes) / 1024.0f;
        gan_cfg.l3_ccx_mib = static_cast<float>(hw.l3_per_ccx_bytes) / (1024.0f * 1024.0f);
    }
    gan_cfg.vram_budget_mb = vram_budget_mb;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--deepseek-parity") deepseek_parity = true;
        else if (a == "--kg-gnn") kg_gnn_mode = true;
        else if (a == "--cpg-audit") { cpg_audit_mode = true; cpg_opts.enable_glsl_abi = true; }
        else if (a == "--ast") cpg_opts.enable_clang_ast = true;
        else if (a == "--lsp") cpg_opts.enable_lsp = true;
        else if (a == "--glsl-abi") { cpg_audit_mode = true; cpg_opts.enable_glsl_abi = true; }
        else if (a == "--llvm-mca") cpg_opts.enable_llvm_mca = true;
        else if (a == "--pentad") pentad_mode = true;
        else if (a == "--hpc-deep") { pentad_mode = true; hpc_deep = true; }
        else if (a == "--mutation-bench") { pentad_mode = true; mutation_bench = true; }
        else if (a == "--model-config" && i + 1 < argc) model_cfg_path = argv[++i];
        else if (a == "--vram-budget-mb" && i + 1 < argc) {
            vram_budget_mb = static_cast<uint32_t>(std::stoul(argv[++i]));
            gan_cfg.vram_budget_mb = vram_budget_mb;
        }
        else if (a == "--out-pentad" && i + 1 < argc) out_pentad_json = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) out_pentad_json = argv[++i];
        else if (a == "--kg-gan") { kg_gan_mode = true; pentad_mode = true; }
        else if (a == "--out-kg-prior" && i + 1 < argc) out_kg_prior_json = argv[++i];
        else if (a == "--gan-steps" && i + 1 < argc) gan_cfg.train_steps = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--gan-seed" && i + 1 < argc) gan_cfg.seed = std::stoull(argv[++i], nullptr, 0);
        else if (a == "--target-ratio" && i + 1 < argc) gan_cfg.target_ratio = std::stod(argv[++i]);
        else if (a == "--out-audit" && i + 1 < argc) out_audit_json = argv[++i];
        else if (a == "--repo" && i + 1 < argc) repo_dir = argv[++i];
        else if (a == "--logs" && i + 1 < argc) logs_path = argv[++i];
        else if (a == "--html" && i + 1 < argc) out_html = argv[++i];
        else if (a == "--shard" && i + 1 < argc) shard_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) { out_json = argv[++i]; out_explicit = true; }
        else if (!a.empty() && a[0] != '-') { out_json = a; out_explicit = true; }
    }

    if (pentad_mode || kg_gnn_mode || cpg_audit_mode || deepseek_parity) {
        int rc = 0;
        if (kg_gnn_mode || cpg_audit_mode) {
            if (!out_explicit) out_json = "kg_gnn_report.json";
            const int r = run_kg_gnn_mode(repo_dir, logs_path, out_json, out_html, out_audit_json, cpg_audit_mode, cpg_opts);
            if (r != 0) rc = r;
        }
        if (pentad_mode) {
            const int r = run_pentad_mode(repo_dir, model_cfg_path, vram_budget_mb, hpc_deep, mutation_bench, out_pentad_json, logs_path, kg_gan_mode, gan_cfg, out_kg_prior_json, cpg_opts);
            if (r != 0) rc = r;
        }
        if (deepseek_parity) {
            const int r = run_deepseek_parity(shard_path);
            if (r != 0) rc = r;
        }
        return rc;
    }

    const size_t R = 256, C = 256;
    auto W_heavy = make_heavy_tailed(R, C, 1001);
    auto W_lowrk = make_low_rank_expert(R, C, 24, 2002);
    AlignedVec<float> recon(R * C);

    auto tel_heavy = engine::TensorTelemetry::profile(W_heavy.data(), R, C);
    auto tel_lowrk = engine::TensorTelemetry::profile(W_lowrk.data(), R, C);
    std::cout << "=== Spectral-Stream-CPP v12.0 Unified Intelligence Tensor Telemetry ===\n"
              << std::fixed << std::setprecision(2)
              << "  Heavy-Tailed Matrix : kurtosis=" << tel_heavy.excess_kurtosis
              << ", outliers=" << (tel_heavy.outlier_fraction * 100.0) << "% -> Recommended: "
              << engine::codec_name(tel_heavy.recommend_codec(true, 2.4)) << "\n"
              << "  Low-Rank MoE Matrix : kurtosis=" << tel_lowrk.excess_kurtosis
              << ", row_gini=" << tel_lowrk.row_energy_gini << " -> Recommended: "
              << engine::codec_name(tel_lowrk.recommend_codec(false, 0.30)) << "\n\n";

    std::vector<HonestMetrics> results;

    // 1. Baseline: Unrotated 2-bit WITHOUT RHT/BCOS
    {
        auto q2 = kernels::quantize_lut2_matrix(W_heavy.data(), R, C, false, 0);
        kernels::dequantize_lut2_matrix(q2, recon.data());
        results.push_back(HonestMetrics::compute(
            "Baseline_Unrotated_2bit_NoBCOS", "Baseline",
            W_heavy.data(), recon.data(), R, C, q2.serialized_nbytes(), 0.12));
    }

    // 2. Rung 1: Hadamard RHT + 2-bit Lloyd-Max LUT + BCOS
    {
        AlignedVec<float> W_rot = W_heavy;
        kernels::rht_rows_forward_avx2(W_rot.data(), R, C, 64, 0xABCD1234ULL);
        auto q2 = kernels::quantize_lut2_matrix(W_rot.data(), R, C, true, 0xABCD1234ULL);
        kernels::dequantize_lut2_matrix(q2, recon.data());
        kernels::rht_rows_inverse_avx2(recon.data(), R, C, 64, 0xABCD1234ULL);
        results.push_back(HonestMetrics::compute(
            "Rung1_RHT_KBVQ_LUT2_BCOS", "Rung 1",
            W_heavy.data(), recon.data(), R, C, q2.serialized_nbytes(), 0.12));
    }

    // 3. PLASMA PHYSICS: Vlasov-Debye Multi-Scale + Suprathermal Tail Separation
    {
        auto pm = physics::compress_plasma_phase(W_heavy.data(), R, C, 3.2, 8);
        physics::dequantize_plasma_phase(pm, recon.data());
        results.push_back(HonestMetrics::compute(
            "Physics_PlasmaPhase_VlasovDebye", "Rung 1-HQ (Plasma)",
            W_heavy.data(), recon.data(), R, C, pm.serialized_nbytes(), 0.10));
    }

    // 4. Rung 2A: Sherry 3:4 Sparse Ternary (1.25 bpw) + RHT + BCOS
    {
        AlignedVec<float> W_rot = W_heavy;
        kernels::rht_rows_forward_avx2(W_rot.data(), R, C, 64, 0x11223344ULL);
        auto sh = kernels::quantize_sherry_matrix(W_rot.data(), R, C, true);
        kernels::dequantize_sherry_matrix(sh, recon.data());
        kernels::rht_rows_inverse_avx2(recon.data(), R, C, 64, 0x11223344ULL);
        results.push_back(HonestMetrics::compute(
            "Rung2_RHT_Sherry_3_4_1.25bpw", "Rung 2",
            W_heavy.data(), recon.data(), R, C, sh.serialized_nbytes(), 0.20));
    }

    // 5. Rung 2B: LittleBit-2 Low-Rank Binary Factorization (rank=64)
    {
        auto lb = compression::factorize_littlebit2(W_lowrk.data(), R, C, 64, 4);
        compression::dequantize_littlebit2(lb, recon.data());
        results.push_back(HonestMetrics::compute(
            "Rung2_LittleBit2_Rank64_Binary", "Rung 2",
            W_lowrk.data(), recon.data(), R, C, lb.serialized_nbytes(), 0.10));
    }

    // 6. v12.0 Primary Dense Codec: QAW1 (Ridge-Q-AWSVD v12 via CodecRegistry)
    {
        const auto X_cal = io::baker_detail::make_deterministic_activations(48u, static_cast<uint32_t>(C), 0x0A01CA1BULL);
        const auto X_tst = io::baker_detail::make_deterministic_activations(16u, static_cast<uint32_t>(C), 0x0A017E57ULL);
        io::CodecEncodeParams ep{};
        ep.X_calib = X_cal.data(); ep.T_calib = 48u; ep.target_ratio = 8.0; ep.fast_mode = true;
        std::vector<uint8_t> wire;
        std::vector<float> rec_qaw;
        if (io::CodecRegistry::encode_matrix(CompressionFormat::QAW_V12, W_lowrk.data(),
                                             static_cast<uint32_t>(R), static_cast<uint32_t>(C), ep, wire) &&
            io::CodecRegistry::reconstruct_f32(CompressionFormat::QAW_V12,
                                               static_cast<uint32_t>(R), static_cast<uint32_t>(C), wire, rec_qaw)) {
            double oos_cos = 0.0, oos_snr = 0.0, oos_kl = 0.0;
            io::detail::eval_oos_y(W_lowrk.data(), rec_qaw.data(), X_tst.data(), R, C, 16u, oos_cos, oos_snr, oos_kl);
            std::cout << "  [v12.0 QAW1]   OOS_cos=" << std::setprecision(4) << oos_cos
                      << " | OOS_SNR=" << std::setprecision(2) << oos_snr
                      << " dB | OOS_KL=" << std::setprecision(5) << oos_kl << " nats\n";
            results.push_back(HonestMetrics::compute(
                "v12_QAW1_Ridge_QAWSVD_8x", "v12.0 Dense",
                W_lowrk.data(), rec_qaw.data(), R, C, wire.size(), 0.15));
        }
    }

    // 7. v12.0 Primary MoE Codec: QAWM (Shared-Basis 4-Expert MoE Pool)
    {
        constexpr uint32_t M = 128u, N = 128u, NE = 4u;
        std::vector<AlignedVec<float>> exps(NE);
        std::vector<const float*> ptrs(NE);
        auto base = make_low_rank_expert(M, N, 16, 4001);
        for (uint32_t e = 0; e < NE; ++e) {
            auto delta = make_low_rank_expert(M, N, 4, 4100 + e);
            exps[e].resize(static_cast<size_t>(M) * N);
            for (size_t i = 0; i < exps[e].size(); ++i) exps[e][i] = base[i] + 0.15f * delta[i];
            ptrs[e] = exps[e].data();
        }
        const auto X_cal = io::baker_detail::make_deterministic_activations(32u, N, 0x0A02CA1BULL);
        const auto X_tst = io::baker_detail::make_deterministic_activations(16u, N, 0x0A027E57ULL);
        ops::QawmFitConfig mcfg{};
        mcfg.moe_mode = ops::QawmMoeMode::QAWM;
        mcfg.num_clusters = 1u;
        mcfg.basis_rank = 32u;
        mcfg.core_qaw_cfg.fast_mode = true;
        const size_t pool_budget = (static_cast<size_t>(NE) * M * N * 2u) / 16u;
        auto pool = ops::QawmPoolOp::fit(ptrs, M, N, X_cal.data(), 32u, pool_budget, mcfg);
        const auto wire = pool.serialize();
        ops::QawmPoolOp dec_pool;
        if (dec_pool.deserialize(wire.data(), wire.size())) {
            const auto rec_e0 = dec_pool.dequantize_expert(0u);
            double oos_cos = 0.0, oos_snr = 0.0, oos_kl = 0.0;
            io::detail::eval_oos_y(exps[0].data(), rec_e0.data(), X_tst.data(), M, N, 16u, oos_cos, oos_snr, oos_kl);
            std::cout << "  [v12.0 QAWM]   OOS_cos=" << std::setprecision(4) << oos_cos
                      << " | OOS_SNR=" << std::setprecision(2) << oos_snr
                      << " dB | pool_wire=" << wire.size() << " B (4 experts)\n";
            results.push_back(HonestMetrics::compute(
                "v12_QAWM_SharedBasis_MoE_4E", "v12.0 MoE",
                exps[0].data(), rec_e0.data(), M, N, wire.size() / NE, 0.15));
        }
    }

    // 8. v12.0 Structural Contender: MPO2 (Activation-Whitened Quantized MERA-MPO)
    {
        AlignedVec<float> W_q(R * C, 0.0f);
        std::mt19937 rng(5555);
        std::normal_distribution<float> nd(0.0f, 0.2f);
        for (int m = 0; m < 8; ++m) {
            std::vector<float> A(16 * 16), B(16 * 16);
            for (float& x : A) x = nd(rng);
            for (float& x : B) x = nd(rng);
            for (size_t i1 = 0; i1 < 16; ++i1)
                for (size_t i2 = 0; i2 < 16; ++i2)
                    for (size_t j1 = 0; j1 < 16; ++j1)
                        for (size_t j2 = 0; j2 < 16; ++j2)
                            W_q[(i1 * 16 + i2) * C + (j1 * 16 + j2)] += A[i1 * 16 + j1] * B[i2 * 16 + j2];
        }
        const auto X_cal = io::baker_detail::make_deterministic_activations(32u, static_cast<uint32_t>(C), 0x0A03CA1BULL);
        const auto X_tst = io::baker_detail::make_deterministic_activations(16u, static_cast<uint32_t>(C), 0x0A037E57ULL);
        io::CodecEncodeParams ep{};
        ep.X_calib = X_cal.data(); ep.T_calib = 32u; ep.bond_dim = 12u;
        std::vector<uint8_t> wire;
        std::vector<float> rec_mpo;
        if (io::CodecRegistry::encode_matrix(CompressionFormat::MPO2_WHITENED, W_q.data(),
                                             static_cast<uint32_t>(R), static_cast<uint32_t>(C), ep, wire) &&
            io::CodecRegistry::reconstruct_f32(CompressionFormat::MPO2_WHITENED,
                                               static_cast<uint32_t>(R), static_cast<uint32_t>(C), wire, rec_mpo)) {
            double oos_cos = 0.0, oos_snr = 0.0, oos_kl = 0.0;
            io::detail::eval_oos_y(W_q.data(), rec_mpo.data(), X_tst.data(), R, C, 16u, oos_cos, oos_snr, oos_kl);
            std::cout << "  [v12.0 MPO2]   OOS_cos=" << std::setprecision(4) << oos_cos
                      << " | OOS_SNR=" << std::setprecision(2) << oos_snr
                      << " dB | wire=" << wire.size() << " B\n";
            results.push_back(HonestMetrics::compute(
                "v12_MPO2_Whitened_Chi12", "v12.0 Structural",
                W_q.data(), rec_mpo.data(), R, C, wire.size(), 0.05));
        }
    }

    // 9. v12.0 Frontier Codec: RevDEQ (Cross-Depth Loop via CodecRegistry)
    {
        const auto X_cal = io::baker_detail::make_deterministic_activations(32u, static_cast<uint32_t>(C), 0x0A04CA1BULL);
        const auto X_tst = io::baker_detail::make_deterministic_activations(16u, static_cast<uint32_t>(C), 0x0A047E57ULL);
        io::CodecEncodeParams ep{};
        ep.X_calib = X_cal.data(); ep.T_calib = 32u; ep.target_ratio = 32.0; ep.fast_mode = true;
        std::vector<uint8_t> wire;
        std::vector<float> rec_rd;
        if (io::CodecRegistry::encode_matrix(CompressionFormat::REVDEQ_LOOP_V12, W_lowrk.data(),
                                             static_cast<uint32_t>(R), static_cast<uint32_t>(C), ep, wire) &&
            io::CodecRegistry::reconstruct_f32(CompressionFormat::REVDEQ_LOOP_V12,
                                               static_cast<uint32_t>(R), static_cast<uint32_t>(C), wire, rec_rd)) {
            double oos_cos = 0.0, oos_snr = 0.0, oos_kl = 0.0;
            io::detail::eval_oos_y(W_lowrk.data(), rec_rd.data(), X_tst.data(), R, C, 16u, oos_cos, oos_snr, oos_kl);
            std::cout << "  [v12.0 RevDEQ] OOS_cos=" << std::setprecision(4) << oos_cos
                      << " | OOS_SNR=" << std::setprecision(2) << oos_snr
                      << " dB | wire=" << wire.size() << " B\n";
            results.push_back(HonestMetrics::compute(
                "v12_RevDEQ_Loop_32x", "v12.0 Frontier",
                W_lowrk.data(), rec_rd.data(), R, C, wire.size(), 0.15));
        }
    }

    std::cout << "\n=== Spectral-Stream-CPP v12.0 Complete Codec Evaluation ===\n";
    std::cout << std::left << std::setw(38) << "Method"
              << std::right << std::setw(9) << "Ratio"
              << std::setw(9) << "BPW"
              << std::setw(11) << "rel_mse"
              << std::setw(9) << "SNR(dB)"
              << std::setw(10) << "Cosine" << "\n";
    std::cout << std::string(86, '-') << "\n";
    for (const auto& m : results) {
        std::cout << std::left << std::setw(38) << m.method_name
                  << std::right << std::fixed
                  << std::setw(8) << std::setprecision(2) << m.compression_ratio_fp16 << "x"
                  << std::setw(9) << std::setprecision(3) << m.effective_bpw
                  << std::setw(11) << std::setprecision(5) << m.rel_mse
                  << std::setw(9) << std::setprecision(2) << m.snr_db
                  << std::setw(10) << std::setprecision(5) << m.cosine_sim << "\n";
    }

    std::ofstream jf(out_json);
    jf << "{\n  \"engine\": \"Spectral-Stream-CPP v12.0\",\n  \"evaluations\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        jf << results[i].to_json() << (i + 1 < results.size() ? ",\n" : "\n");
    }
    jf << "  ]\n}\n";
    return 0;
}
