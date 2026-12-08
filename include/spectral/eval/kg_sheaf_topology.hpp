#pragma once
// Spectral-Stream-CPP v14.0 — KG Pentad Engines 1 & 4:
//   Engine 1: Sheaf-BugNet (Cellular Sheaf Neural Network + H^1 Cohomology Gluing-Obstruction Detector)
//   Engine 4: Betti-WiringNet (Directed Flag-Complex Persistent Homology B0/B1/B2 + CLI/Wire Reachability)
//
// Zero Python, pure C++20 + AVX2. Operates directly on source/shader/contract hypergraph
// extracted from the repository (no pretrained opaque weights; exact algebraic & topological invariants).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "spectral/eval/spectral_kg_gnn.hpp"

namespace spectral::eval {

// ============================================================================
// 1. Multi-View Contract, Wire-Format & CLI-Flag Graph Structures
// ============================================================================

struct WireFlowEntry {
    std::string              magic;
    std::vector<std::string> producers;      // files writing/serializing this magic
    std::vector<std::string> consumers;      // files reading/deserializing in runtime/audit
    std::vector<std::string> audit_sites;    // files auditing this magic
    std::string              status;         // COMPLETE | WRITE_ONLY | READ_ONLY | UNWIRED_RUNTIME | UNUSED
};

struct CodecEnumBinding {
    std::string enum_name;
    uint32_t    enum_value = 0;
    bool        in_baker_or_registry = false;
    bool        in_runtime_attach    = false;
    bool        has_runtime_test     = false;
    std::string status;              // RUNTIME_WIRED | REGISTRY_ONLY | UNWIRED
};

struct CliFlagEntry {
    std::string binary;                      // spectral-bake | spectral-serve | spectral-loop | spectral-eval
    std::string flag;                        // e.g. --dual-stream-calib
    std::string config_field;                // bound config member if detected
    uint32_t    parse_line      = 0;
    uint32_t    engine_ref_cnt  = 0;
    bool        is_orphaned     = false;
};

// 7-D Cellular Sheaf Contract Stalk F(v) in R^7:
//   [0] log2(row_dim_norm)   [1] log2(col_dim_norm)   [2] log2(multiplicity E)
//   [3] tier_id (0=MALL,1=VRAM,2=DDR4,3=NVMe)         [4] align_log2 (6=64B,12=4KB)
//   [5] alloc_purity (1=zero_alloc, 0=alloc_allowed)  [6] eviction_guard (1=evicts, 0=leaks)
struct SheafContractNode {
    uint32_t             id = 0;
    std::string          key;
    std::string          domain;        // dim | multiplicity | tier | abi | lifetime | zero_alloc
    std::string          file_path;
    uint32_t             line_no = 0;
    std::array<float, 7> stalk{};
};

struct SheafContractEdge {
    uint32_t             src = 0;
    uint32_t             dst = 0;
    std::string          relation;      // feeds_dim | scales_by_E | places_in_tier | abi_pair | calls_zero_alloc
    std::array<float, 7> mask{};        // diagonal restriction map F_{u <= e}, F_{v <= e} (1 = must match)
    std::array<float, 7> expected_diff{}; // expected affine shift (e.g., 0 for strict equality)
    float                h1_energy = 0.0f; // ||F_v x_v - F_u x_u - expected_diff||^2 after Sheaf diffusion
    bool                 obstructed = false;
    std::string          diagnostic;
};

struct SheafBugFinding {
    std::string category;               // H1_DIM_OBSTRUCTION | H1_MULT_OBSTRUCTION | H1_TIER_OBSTRUCTION | etc.
    std::string severity;               // CRITICAL | HIGH | MEDIUM
    std::string file_path;
    uint32_t    line_no = 0;
    float       h1_energy = 0.0f;
    std::string edge_desc;
    std::string detail;
};

struct BettiCavityFinding {
    std::string kind;                   // B0_UNWIRED_ISLAND | B1_DIRECTED_CYCLE | B2_DIVERGENT_DIAMOND
    std::string source_node;
    std::string sink_node;
    std::string path_a;
    std::string path_b;
    std::string detail;
};

struct SheafBettiReport {
    // Engine 1: Sheaf-BugNet
    uint32_t                      sheaf_nodes            = 0;
    uint32_t                      sheaf_edges            = 0;
    float                         total_dirichlet_energy = 0.0f;
    uint32_t                      h1_obstructions        = 0;
    std::vector<SheafContractNode> nodes;
    std::vector<SheafContractEdge> edges;
    std::vector<SheafBugFinding>   sheaf_bugs;

    // Engine 4: Betti-WiringNet
    uint32_t                        betti_0_islands      = 0;
    uint32_t                        betti_1_cycles       = 0;
    uint32_t                        betti_2_diamonds     = 0;
    std::vector<WireFlowEntry>      wire_flows;
    std::vector<CliFlagEntry>       cli_flags;
    uint32_t                        orphaned_cli_flags   = 0;
    uint32_t                        broken_wire_flows    = 0;
    uint32_t                        bound_compression_formats = 0;
    std::vector<CodecEnumBinding>   codec_enum_bindings;
    std::vector<BettiCavityFinding> betti_findings;
};

namespace sheaf_detail {

inline std::vector<std::string> read_file_lines_raw(const std::filesystem::path& p) {
    std::vector<std::string> lines;
    std::ifstream ifs(p);
    if (!ifs.is_open()) return lines;
    std::string s;
    while (std::getline(ifs, s)) lines.push_back(std::move(s));
    return lines;
}

inline uint32_t find_first_line(const std::vector<std::string>& lines, std::string_view needle) noexcept {
    for (size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].find(needle) != std::string::npos) return static_cast<uint32_t>(i + 1u);
    }
    return 0u;
}

inline bool file_contains_any(const std::vector<std::string>& lines,
                              std::initializer_list<std::string_view> needles) noexcept {
    for (const auto& l : lines) {
        for (const auto& n : needles) {
            if (l.find(n) != std::string::npos) return true;
        }
    }
    return false;
}

// Sparse Cellular Sheaf Diffusion: X^{k+1} = X^k - eta * L_F(X^k)
// Computes exact H^1 harmonic frustration energy across all contract restriction maps.
inline void run_sheaf_diffusion_and_cohomology(SheafBettiReport& rep) {
    const size_t V = rep.nodes.size();
    const size_t E = rep.edges.size();
    rep.sheaf_nodes = static_cast<uint32_t>(V);
    rep.sheaf_edges = static_cast<uint32_t>(E);
    if (V == 0u || E == 0u) return;

    // Preserve pinned boundary contracts (fixed axioms) while allowing interior derived stalks to relax
    std::vector<std::array<float, 7>> X(V);
    std::vector<float> deg(V, 0.0f);
    for (size_t i = 0; i < V; ++i) X[i] = rep.nodes[i].stalk;
    for (const auto& e : rep.edges) {
        deg[e.src] += 1.0f;
        deg[e.dst] += 1.0f;
    }

    // 32 steps of damped sheaf Laplacian smoothing (pinned boundary stalks stay anchored to source facts)
    constexpr float kEta = 0.08f;
    std::vector<std::array<float, 7>> grad(V);
    for (int step = 0; step < 32; ++step) {
        for (auto& g : grad) g.fill(0.0f);
        for (const auto& e : rep.edges) {
            const float inv_s = 1.0f / std::max(1.0f, std::sqrt(deg[e.src] * deg[e.dst]));
            for (size_t d = 0; d < 7u; ++d) {
                if (e.mask[d] <= 0.0f) continue;
                const float r = (X[e.dst][d] - X[e.src][d] - e.expected_diff[d]) * e.mask[d];
                grad[e.src][d] -= r * inv_s;
                grad[e.dst][d] += r * inv_s;
            }
        }
        // Damped update with strong anchor back to observed static code facts (measures irreducible H^1!)
        for (size_t v = 0; v < V; ++v) {
            for (size_t d = 0; d < 7u; ++d) {
                const float anchor = 0.65f * (X[v][d] - rep.nodes[v].stalk[d]);
                X[v][d] -= kEta * (grad[v][d] + anchor);
            }
        }
    }

    // Measure exact H^1 obstruction energy on every contract edge
    double total_e = 0.0;
    for (auto& e : rep.edges) {
        float en = 0.0f;
        for (size_t d = 0; d < 7u; ++d) {
            if (e.mask[d] <= 0.0f) continue;
            const float diff = (X[e.dst][d] - X[e.src][d] - e.expected_diff[d]) * e.mask[d];
            en += diff * diff;
        }
        e.h1_energy = en;
        total_e += static_cast<double>(en);
        if (en > 1e-2f) {
            e.obstructed = true;
            rep.h1_obstructions++;
            const auto& u = rep.nodes[e.src];
            const auto& v = rep.nodes[e.dst];
            rep.sheaf_bugs.push_back(SheafBugFinding{
                "H1_" + u.domain + "_OBSTRUCTION",
                (en >= 0.5f) ? "CRITICAL" : "HIGH",
                !v.file_path.empty() ? v.file_path : u.file_path,
                v.line_no > 0u ? v.line_no : u.line_no,
                en,
                u.key + " --[" + e.relation + "]--> " + v.key,
                e.diagnostic
            });
        }
    }
    rep.total_dirichlet_energy = static_cast<float>(total_e);
}

} // namespace sheaf_detail

// ============================================================================
// 2. Unified Runner for Engine 1 (Sheaf-BugNet) + Engine 4 (Betti-WiringNet)
// ============================================================================
inline SheafBettiReport run_sheaf_and_betti_engines(const KnowledgeGraph& kg,
                                                    const std::string& repo_root_str) {
    namespace fs = std::filesystem;
    SheafBettiReport rep{};
    const fs::path root(repo_root_str);

    auto add_node = [&](const std::string& key, const std::string& domain,
                        const std::string& file, uint32_t line,
                        const std::array<float, 7>& stalk) -> uint32_t {
        const uint32_t id = static_cast<uint32_t>(rep.nodes.size());
        rep.nodes.push_back(SheafContractNode{id, key, domain, file, line, stalk});
        return id;
    };
    auto add_edge = [&](uint32_t u, uint32_t v, const std::string& rel,
                        const std::array<float, 7>& mask,
                        const std::array<float, 7>& exp_diff,
                        const std::string& diag) {
        rep.edges.push_back(SheafContractEdge{u, v, rel, mask, exp_diff, 0.0f, false, diag});
    };

    // Read core contract files once for exact static sheaf stalk extraction
    const auto baker_lines   = sheaf_detail::read_file_lines_raw(root / "include/spectral/io/streaming_baker.hpp");
    const auto alloc_lines   = sheaf_detail::read_file_lines_raw(root / "include/spectral/ops/dynamic_bpw_allocator.hpp");
    const auto auditor_lines = sheaf_detail::read_file_lines_raw(root / "include/spectral/io/honest_auditor.hpp");
    const auto runner_lines  = sheaf_detail::read_file_lines_raw(root / "include/spectral/runtime/full_model_runner.hpp");
    const auto moe_lines     = sheaf_detail::read_file_lines_raw(root / "include/spectral/ops/spectral_moe_op.hpp");
    const auto manifest_l    = sheaf_detail::read_file_lines_raw(root / "include/spectral/manifest.hpp");
    const auto cmake_lines   = sheaf_detail::read_file_lines_raw(root / "CMakeLists.txt");

    // ------------------------------------------------------------------------
    // Engine 1A: Extract Sheaf Stalks & Restriction Maps for 7 Critical Invariants
    // ------------------------------------------------------------------------

    // Contract 1: DeepSeek Residual Hidden Dim D (kv_norm=512 vs hidden_size=5120 -> calib_state)
    {
        const uint32_t l_infer = sheaf_detail::find_first_line(baker_lines, "layer_D =");
        bool has_cfg_hidden = false;
        bool excludes_sub_norm = false;
        bool has_unguarded_norm_dim = false;
        for (const auto& l : baker_lines) {
            if (l.find("cfg_hidden_size") != std::string::npos && l.find("layer_D") != std::string::npos) has_cfg_hidden = true;
            if (l.find("is_sub_norm") != std::string::npos || l.find("kv_norm") != std::string::npos) excludes_sub_norm = true;
            if (l.find("ttag.role == ProjRole::Norm") != std::string::npos &&
                l.find("layer_D") != std::string::npos &&
                l.find("is_sub_norm") == std::string::npos &&
                l.find("kv_norm") == std::string::npos) {
                has_unguarded_norm_dim = true;
            }
        }
        const float prod_dim_log2 = (has_cfg_hidden && excludes_sub_norm && !has_unguarded_norm_dim)
                                  ? std::log2(5120.0f) : std::log2(512.0f);
        const uint32_t u = add_node("baker.infer_layer_D", "DIM", "include/spectral/io/streaming_baker.hpp",
                                    l_infer, {0.0f, prod_dim_log2, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
        const uint32_t v = add_node("calib_state.SCALST02_D", "DIM", "include/spectral/io/streaming_baker.hpp",
                                    sheaf_detail::find_first_line(baker_lines, "load_dual_calib_state"),
                                    {0.0f, std::log2(5120.0f), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
        add_edge(u, v, "feeds_dim", {0, 1, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0},
                 "layer_D inferred from kv_norm(512) conflicts with SCALST02 hidden_size(5120); disables QronosDual & real BPE calib");
    }

    // Contract 2: MoE Pool Multiplicity E=384 (baker raw_fp16_bytes=384*M*N*2 vs allocator num_elements())
    {
        bool uses_fp16_max = false;
        uint32_t l_ne = 0u;
        for (size_t i = 0; i < alloc_lines.size(); ++i) {
            if (alloc_lines[i].find("size_t num_elements()") != std::string::npos) {
                l_ne = static_cast<uint32_t>(i + 1u);
                for (size_t k = i; k < std::min(alloc_lines.size(), i + 8u); ++k) {
                    if (alloc_lines[k].find("std::max") != std::string::npos &&
                        (alloc_lines[k].find("by_fp16") != std::string::npos ||
                         alloc_lines[k].find("raw_fp16_bytes") != std::string::npos)) {
                        uses_fp16_max = true;
                    }
                }
            }
        }
        bool has_moe_floor = sheaf_detail::file_contains_any(alloc_lines, {"moe_min_floor"});
        const float alloc_mult_log2 = (uses_fp16_max && has_moe_floor) ? std::log2(384.0f) : 0.0f;
        const uint32_t u = add_node("baker.moe_group_384E", "MULT", "include/spectral/io/streaming_baker.hpp",
                                    sheaf_detail::find_first_line(baker_lines, "TensorClass::RoutedMoE"),
                                    {0.0f, 0.0f, std::log2(384.0f), 1.0f, 0.0f, 0.0f, 0.0f});
        const uint32_t v = add_node("allocator.num_elements_and_floor", "MULT", "include/spectral/ops/dynamic_bpw_allocator.hpp",
                                    l_ne, {0.0f, 0.0f, alloc_mult_log2, 1.0f, 0.0f, 0.0f, 0.0f});
        add_edge(u, v, "scales_by_E", {0, 0, 1, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0},
                 "DynamicTensorProfile::num_elements() ignores E=384 multiplicity or lacks moe_min_floor -> starves MoE to >10,000x");
    }

    // Contract 3: Placement Tier Contracts (Engram -> off-VRAM >=2; Embed -> DDR4=2; LmHead -> VRAM_SLAB=1 not MALL=0)
    {
        float engram_tier = 3.0f;
        uint32_t l_eng = sheaf_detail::find_first_line(alloc_lines, "case TensorClass::Engram:");
        if (l_eng > 0u) {
            for (size_t k = l_eng - 1u; k < std::min(alloc_lines.size(), static_cast<size_t>(l_eng + 6u)); ++k) {
                if (alloc_lines[k].find("VRAM_SLAB") != std::string::npos ||
                    alloc_lines[k].find("VRAM_MALL_HOT") != std::string::npos) {
                    engram_tier = 1.0f;
                }
            }
        }
        const uint32_t u_eng = add_node("hardware.Engram_OffVRAM_Axiom", "TIER", "include/spectral/manifest.hpp",
                                        sheaf_detail::find_first_line(manifest_l, "is_engram_tensor_name"),
                                        {0, 0, 0, 3.0f, 0, 0, 0});
        const uint32_t v_eng = add_node("allocator.Engram_Tier", "TIER", "include/spectral/ops/dynamic_bpw_allocator.hpp",
                                        l_eng, {0, 0, 0, engram_tier, 0, 0, 0});
        add_edge(u_eng, v_eng, "places_in_tier", {0, 0, 0, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0},
                 "Engram conditional memory (203 GB) placed into RX 6600 VRAM tier; violates 0 B Engram VRAM axiom");

        float lm_tier = 1.0f;
        uint32_t l_lm = sheaf_detail::find_first_line(alloc_lines, "case TensorClass::LmHead:");
        if (l_lm > 0u) {
            for (size_t k = l_lm - 1u; k < std::min(alloc_lines.size(), static_cast<size_t>(l_lm + 6u)); ++k) {
                if (alloc_lines[k].find("VRAM_MALL_HOT") != std::string::npos) lm_tier = 0.0f;
            }
        }
        const uint32_t u_lm = add_node("hardware.LmHead_VRAMSlab_Axiom", "TIER", "include/spectral/manifest.hpp",
                                       sheaf_detail::find_first_line(manifest_l, "VRAM_SLAB"),
                                       {0, 0, 0, 1.0f, 0, 0, 0});
        const uint32_t v_lm = add_node("allocator.LmHead_Tier", "TIER", "include/spectral/ops/dynamic_bpw_allocator.hpp",
                                       l_lm, {0, 0, 0, lm_tier, 0, 0, 0});
        add_edge(u_lm, v_lm, "places_in_tier", {0, 0, 0, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0},
                 "LmHead (129280x5120) placed in 32 MiB MALL_HOT instead of VRAM_SLAB -> blows MALL cap");
    }

    // Contract 4: Sub-Dimension BPE Calibration Propagation & DeepSeek Chain Names
    {
        const bool has_sub = sheaf_detail::file_contains_any(baker_lines, {"layer_sub_acts"});
        const bool has_ds_chain = sheaf_detail::file_contains_any(baker_lines, {"shared_experts", ".w1."}) &&
                                  sheaf_detail::file_contains_any(baker_lines, {".wo."});
        const uint32_t u_sub = add_node("deepseek.subdim_proj_contract", "DIM", "include/spectral/io/streaming_baker.hpp",
                                        sheaf_detail::find_first_line(baker_lines, "wq_b"),
                                        {std::log2(1536.0f), std::log2(2304.0f), 0, 0, 0, 0, 0});
        const uint32_t v_sub = add_node("baker.subdim_calib_provider", "DIM", "include/spectral/io/streaming_baker.hpp",
                                        sheaf_detail::find_first_line(baker_lines, "layer_sub_acts"),
                                        {has_sub ? std::log2(1536.0f) : 0.0f,
                                         (has_sub && has_ds_chain) ? std::log2(2304.0f) : 0.0f, 0, 0, 0, 0, 0});
        add_edge(u_sub, v_sub, "feeds_subdim_calib", {1, 1, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0},
                 "Missing intra-layer sub-dimension BPE activations (wq_b/wkv_b/wo/w2) or DeepSeek chain propagation names");
    }

    // Contract 5: Streaming Memory Lifetime & Eviction Contract (MoE + Auditor SHA-256 cap)
    {
        const bool has_evict = sheaf_detail::file_contains_any(moe_lines, {"on_expert_done"}) &&
                               sheaf_detail::file_contains_any(baker_lines, {"evict_tensor_pages"});
        const bool has_hash_cap = sheaf_detail::file_contains_any(auditor_lines, {"kStreamingHashMaxElems"});
        const uint32_t u_mem = add_node("hardware.Colab_900MiB_RSS_Contract", "LIFETIME", "include/spectral/io/streaming_baker.hpp",
                                        1u, {0, 0, 0, 0, 0, 1.0f, 1.0f});
        const uint32_t v_mem = add_node("baker.moe_evict_and_audit_cap", "LIFETIME", "include/spectral/ops/spectral_moe_op.hpp",
                                        sheaf_detail::find_first_line(moe_lines, "on_expert_done"),
                                        {0, 0, 0, 0, 0, has_hash_cap ? 1.0f : 0.0f, has_evict ? 1.0f : 0.0f});
        add_edge(u_mem, v_mem, "enforces_rss_wall", {0, 0, 0, 0, 0, 1, 1}, {0, 0, 0, 0, 0, 0, 0},
                 "Missing per-expert mmap page eviction (on_expert_done/evict_tensor_pages) or streaming SHA-256 >32M cap");
    }

    // Contract 6: Zero-Alloc Hot Decode Purity inside forward_token_zero_alloc
    {
        bool zero_alloc_clean = true;
        uint32_t bad_line = 0u;
        bool in_fn = false;
        int depth = 0;
        const auto clean_r = kg_detail::strip_comments_and_strings(runner_lines);
        for (size_t i = 0; i < clean_r.size(); ++i) {
            const auto& ct = clean_r[i];
            if (!in_fn && ct.find("forward_token_zero_alloc(") != std::string::npos && ct.find('{') != std::string::npos) {
                in_fn = true;
                depth = 0;
            }
            if (in_fn) {
                for (char ch : ct) { if (ch == '{') ++depth; else if (ch == '}') --depth; }
                if (ct.find(" new ") != std::string::npos || ct.find("malloc(") != std::string::npos ||
                    ct.find(".push_back(") != std::string::npos || ct.find(".emplace_back(") != std::string::npos ||
                    ct.find(".resize(") != std::string::npos) {
                    zero_alloc_clean = false;
                    bad_line = static_cast<uint32_t>(i + 1u);
                }
                if (depth <= 0) in_fn = false;
            }
        }
        const uint32_t u_za = add_node("ks6.ZeroAlloc_Axiom", "ZERO_ALLOC", "include/spectral/runtime/full_model_runner.hpp",
                                       sheaf_detail::find_first_line(runner_lines, "forward_token_zero_alloc("),
                                       {0, 0, 0, 0, 0, 1.0f, 0});
        const uint32_t v_za = add_node("runner.forward_token_zero_alloc", "ZERO_ALLOC", "include/spectral/runtime/full_model_runner.hpp",
                                       bad_line > 0u ? bad_line : sheaf_detail::find_first_line(runner_lines, "forward_token_zero_alloc("),
                                       {0, 0, 0, 0, 0, zero_alloc_clean ? 1.0f : 0.0f, 0});
        add_edge(u_za, v_za, "calls_zero_alloc", {0, 0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0, 0},
                 "Heap allocation hazard (new/malloc/push_back/resize) detected inside forward_token_zero_alloc");
    }

    // Contract 7: GLSL 4.60 <-> C++20 Push-Constant ABI Parity & Finite-Math Flag Guard
    {
        if (kg.has_audit) {
            for (const auto& ab : kg.audit_report.abi_parity) {
                const uint32_t u_gl = add_node("glsl." + ab.shader_stem, "ABI", "shaders/" + ab.shader_stem + ".comp",
                                               1u, {static_cast<float>(ab.glsl_push_bytes), static_cast<float>(ab.glsl_bindings), 0, 0, 0, 0, 0});
                const uint32_t v_cp = add_node("cpp." + ab.cpp_struct, "ABI", "include/spectral/runtime/vk_rdna2_ctx.hpp",
                                               1u, {static_cast<float>(ab.cpp_push_bytes), static_cast<float>(ab.cpp_bindings), 0, 0, 0, 0, 0});
                add_edge(u_gl, v_cp, "abi_pair", {1, 1, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0},
                         "GLSL push-constant/binding layout mismatch vs C++ struct " + ab.cpp_struct + ": " + ab.detail);
            }
        }
        bool has_fast_math = false;
        uint32_t fm_line = 0u;
        for (size_t i = 0; i < cmake_lines.size(); ++i) {
            if (cmake_lines[i].find("-ffast-math") != std::string::npos ||
                cmake_lines[i].find("-ffinite-math-only") != std::string::npos) {
                has_fast_math = true;
                fm_line = static_cast<uint32_t>(i + 1u);
                break;
            }
        }
        const uint32_t u_fm = add_node("ieee754.NaN_Guard_Axiom", "ABI", "CMakeLists.txt", 1u, {0, 0, 0, 0, 0, 1.0f, 0});
        const uint32_t v_fm = add_node("cmake.compile_flags", "ABI", "CMakeLists.txt", fm_line > 0u ? fm_line : 16u,
                                       {0, 0, 0, 0, 0, has_fast_math ? 0.0f : 1.0f, 0});
        add_edge(u_fm, v_fm, "preserves_nan_guards", {0, 0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0, 0},
                 "-ffast-math/-ffinite-math-only enabled in CMakeLists.txt; allows compiler to elide NaN/Inf safety guards");
    }

    // Contract 8 (KG v15): Runtime Config Sheaf (config.json -> DualRopeConfig, no tied_embed_ shadowing, O(V) sampler)
    {
        bool rope_from_cfg = false;
        uint32_t l_rope = sheaf_detail::find_first_line(runner_lines, "DualRopeConfig rope_cfg");
        for (size_t i = 0; i < runner_lines.size(); ++i) {
            if (runner_lines[i].find("DualRopeConfig rope_cfg") != std::string::npos) {
                for (size_t k = i; k < std::min(runner_lines.size(), i + 10u); ++k) {
                    if (runner_lines[k].find("ds_cfg_.rope_theta") != std::string::npos ||
                        runner_lines[k].find("make_dual_rope_config") != std::string::npos) {
                        rope_from_cfg = true;
                        break;
                    }
                }
            }
        }
        bool tied_shadow = false;
        uint32_t l_shadow = l_rope;
        for (size_t i = 0; i < runner_lines.size(); ++i) {
            const auto& l = runner_lines[i];
            if (l.find("tied_lm_head_logits_avx2(tied_embed_") != std::string::npos) {
                bool guarded = false;
                const size_t lo = (i >= 5u) ? (i - 5u) : 0u;
                for (size_t k = lo; k < i; ++k) {
                    if (runner_lines[k].find("lm_head_op_") != std::string::npos ||
                        runner_lines[k].find("compute_logits_zero_alloc") != std::string::npos) {
                        guarded = true; break;
                    }
                }
                if (!guarded) { tied_shadow = true; l_shadow = static_cast<uint32_t>(i + 1u); }
            }
        }
        const bool fast_sampler =
            sheaf_detail::file_contains_any(runner_lines, {"std::nth_element"}) &&
            sheaf_detail::file_contains_any(runner_lines, {"repetition_penalty"}) &&
            sheaf_detail::file_contains_any(runner_lines, {"eos_token_id"});
        const uint32_t u_rc = add_node("config.Runtime_Coherence_Axiom", "RUNTIME_CFG",
                                       "include/spectral/engine/hf_config_parser.hpp", 1u,
                                       {1.0f, 1.0f, 1.0f, 0, 0, 0, 0});
        const uint32_t v_rc = add_node("runner.forward_and_generate_cfg", "RUNTIME_CFG",
                                       "include/spectral/runtime/full_model_runner.hpp",
                                       tied_shadow ? l_shadow : l_rope,
                                       {rope_from_cfg ? 1.0f : 0.0f,
                                        tied_shadow ? 0.0f : 1.0f,
                                        fast_sampler ? 1.0f : 0.0f, 0, 0, 0, 0});
        add_edge(u_rc, v_rc, "propagates_runtime_cfg", {1, 1, 1, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0},
                 "Runtime config sheaf obstruction: default DualRopeConfig, unguarded tied_embed_ shadowing, or missing O(V) rep-penalty/EOS sampler");
    }

    // Contract 9 (KG v15): Closed-Loop Intelligence Sheaf (no fake-dynamic constant priors; live SV gamma + Pontryagin bank)
    {
        bool has_hardcoded_gamma = false;
        uint32_t l_hc = sheaf_detail::find_first_line(baker_lines, "solve_dynamic_bpw_allocation");
        for (size_t i = 0; i < baker_lines.size(); ++i) {
            const auto& l = baker_lines[i];
            if (l.find("dp.spectral_gamma = 0.5;") != std::string::npos) {
                has_hardcoded_gamma = true;
                l_hc = static_cast<uint32_t>(i + 1u);
                break;
            }
        }
        const bool calls_sv_gamma = sheaf_detail::file_contains_any(baker_lines, {"estimate_spectral_gamma_from_svs", "estimate_spectral_gamma_from_matrix_sample"});
        const bool has_bank       = sheaf_detail::file_contains_any(baker_lines, {"PontryaginBitBank"}) ||
                                    sheaf_detail::file_contains_any(alloc_lines, {"PontryaginBitBank"});
        const uint32_t u_il = add_node("intelligence.ClosedLoop_Axiom", "INTELLIGENCE",
                                       "include/spectral/ops/dynamic_bpw_allocator.hpp", 1u,
                                       {1.0f, 1.0f, 1.0f, 0, 0, 0, 0});
        const uint32_t v_il = add_node("baker.dynamic_self_tuning_loop", "INTELLIGENCE",
                                       "include/spectral/io/streaming_baker.hpp", l_hc,
                                       {has_hardcoded_gamma ? 0.0f : 1.0f,
                                        calls_sv_gamma ? 1.0f : 0.0f,
                                        has_bank ? 1.0f : 0.0f, 0, 0, 0, 0});
        add_edge(u_il, v_il, "drives_closed_loop_kkt", {1, 1, 1, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0},
                 "Intelligence sheaf obstruction: hardcoded fake priors (spectral_gamma=0.5) or missing live SV decay / PontryaginBitBank");
    }

    // Contract 10 (KG v16): Z-VOCAB Dual-Stream Calibration Handoff Sheaf
    // Every EmbedTokens encoder (including use_zvocab_tier!) MUST write compressed X_hat_0 to
    // calib_L0.f16 + calib_state.bin before returning, else layer_000 sees X_ref==X_hat (SKIPPED_IDENTITY)!
    {
        bool zvoc_saves_calib = false;
        uint32_t l_zv = sheaf_detail::find_first_line(baker_lines, "if (use_zvocab_tier)");
        if (l_zv > 0u) {
            for (size_t i = l_zv - 1u; i < std::min(baker_lines.size(), static_cast<size_t>(l_zv + 190u)); ++i) {
                if (baker_lines[i].find("save_dual_calib_state") != std::string::npos) {
                    zvoc_saves_calib = true;
                    break;
                }
                if (baker_lines[i].find("use_streaming_mxfp4_vocab") != std::string::npos) break;
            }
        }
        const uint32_t u_ch = add_node("qronos.DualStream_EmbedHandoff_Axiom", "CALIB_HANDOFF",
                                       "include/spectral/io/streaming_baker.hpp", l_zv > 0u ? l_zv : 1u,
                                       {1.0f, 0, 0, 0, 0, 0, 0});
        const uint32_t v_ch = add_node("baker.use_zvocab_tier_calib_handoff", "CALIB_HANDOFF",
                                       "include/spectral/io/streaming_baker.hpp", l_zv > 0u ? l_zv : 1u,
                                       {zvoc_saves_calib ? 1.0f : 0.0f, 0, 0, 0, 0, 0, 0});
        add_edge(u_ch, v_ch, "hands_off_x_hat_0", {1, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0},
                 "use_zvocab_tier returns early without decoding X_hat_0 & calling save_dual_calib_state -> causes QronosDual SKIPPED_IDENTITY on layer_000!");
    }

    // Contract 11 (KG v16): Streaming Auditor Codec Parity Sheaf (ZVC1 must be audited in audit_tensor_streaming!)
    {
        bool auditor_handles_zvc1 = false;
        uint32_t l_au = sheaf_detail::find_first_line(auditor_lines, "audit_tensor_streaming(");
        if (l_au > 0u) {
            for (size_t i = l_au - 1u; i < std::min(auditor_lines.size(), static_cast<size_t>(l_au + 180u)); ++i) {
                if (auditor_lines[i].find("ZVOCAB_ZIPF_V15") != std::string::npos ||
                    auditor_lines[i].find("ZVC1") != std::string::npos) {
                    auditor_handles_zvc1 = true;
                    break;
                }
            }
        }
        const uint32_t u_ap = add_node("baker.emits_ZVC1_vocab", "AUDITOR_PARITY",
                                       "include/spectral/io/streaming_baker.hpp",
                                       sheaf_detail::find_first_line(baker_lines, "ZVOCAB_ZIPF_V15"),
                                       {1.0f, 0, 0, 0, 0, 0, 0});
        const uint32_t v_ap = add_node("auditor.audit_tensor_streaming_ZVC1", "AUDITOR_PARITY",
                                       "include/spectral/io/honest_auditor.hpp", l_au > 0u ? l_au : 1u,
                                       {auditor_handles_zvc1 ? 1.0f : 0.0f, 0, 0, 0, 0, 0, 0});
        add_edge(u_ap, v_ap, "audits_streaming_vocab", {1, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0},
                 "HonestAuditor::audit_tensor_streaming does not decode ZVOCAB_ZIPF_V15 (ZVC1) -> embed.weight/head.weight silently dropped from RoleAudit!");
    }

    // Contract 12 (KG v16): RMT Truncation Guard & Adaptive MoE Rank-Cap Sheaf
    // Prevents free_prob_nonlinear_mp_shrink from destroying truncated top-K spectra (K < min(M,N))
    // AND prevents select_adaptive_moe_topology from inflating basis_rank > default_rb (256-rank slowdown/collapse)!
    {
        const auto lin_lines = sheaf_detail::read_file_lines_raw(root / "include/spectral/ops/spectral_linear_op.hpp");
        bool rmt_guards_trunc = false;
        uint32_t l_rmt = sheaf_detail::find_first_line(lin_lines, "free_prob_nonlinear_mp_shrink");
        if (l_rmt > 0u) {
            const size_t lo = (l_rmt > 6u) ? (l_rmt - 6u) : 0u;
            for (size_t i = lo; i < std::min(lin_lines.size(), static_cast<size_t>(l_rmt + 4u)); ++i) {
                if (lin_lines[i].find("full_spectrum") != std::string::npos ||
                    lin_lines[i].find("svd_wl.S.size() >= std::min(M, N)") != std::string::npos) {
                    rmt_guards_trunc = true;
                    break;
                }
            }
        }
        bool moe_caps_rb = false;
        uint32_t l_moe = sheaf_detail::find_first_line(alloc_lines, "select_adaptive_moe_topology(");
        if (l_moe > 0u) {
            for (size_t i = l_moe - 1u; i < std::min(alloc_lines.size(), static_cast<size_t>(l_moe + 35u)); ++i) {
                if (alloc_lines[i].find("max_rb =") != std::string::npos &&
                    alloc_lines[i].find("default_rb") != std::string::npos) {
                    moe_caps_rb = true;
                    break;
                }
            }
        }
        const uint32_t u_rg = add_node("math.RMT_FullSpectrum_And_MoERankCap_Axiom", "MATH_GUARD",
                                       "include/spectral/ops/spectral_linear_op.hpp", l_rmt > 0u ? l_rmt : 1u,
                                       {1.0f, 1.0f, 0, 0, 0, 0, 0});
        const uint32_t v_rg = add_node("ops.RMT_and_AdaptiveMoE_Guards", "MATH_GUARD",
                                       "include/spectral/ops/dynamic_bpw_allocator.hpp", l_moe > 0u ? l_moe : 1u,
                                       {rmt_guards_trunc ? 1.0f : 0.0f, moe_caps_rb ? 1.0f : 0.0f, 0, 0, 0, 0, 0});
        add_edge(u_rg, v_rg, "guards_spectrum_and_rank", {1, 1, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0},
                 "Math guard obstruction: free_prob_nonlinear_mp_shrink unguarded on truncated SVD (K<min(M,N)) OR select_adaptive_moe_topology inflates rb > default_rb!");
    }

    // Run Cellular Sheaf Diffusion & H^1 Cohomology Obstruction Solver!
    sheaf_detail::run_sheaf_diffusion_and_cohomology(rep);

    // ------------------------------------------------------------------------
    // Engine 4: Betti-WiringNet (B0 Unwired Islands, B1 Cycles, B2 Diamonds,
    //           Wire-Format Producer/Consumer Flows, Orphaned CLI Flags)
    // ------------------------------------------------------------------------

    // 4A. Wire-Format Producer/Consumer Coverage across all headers & sources
    const std::vector<std::string> known_magics = {
        "SSTRv012", "QAW1", "QWM1", "QWE1", "LB2J", "MPO2", "RDEQ",
        "MXF4", "FP8M", "ESLB", "EHLO", "SLOP", "SCALST02", "USLATRJ1", "SCALIDS1",
        "ZVC1", "MERA", "FLOQ"
    };
    std::map<std::string, WireFlowEntry> wire_map;
    for (const auto& m : known_magics) wire_map[m].magic = m;

    std::error_code ec;
    const std::array<std::string, 2> code_roots = {"include/spectral", "src"};
    for (const auto& cr : code_roots) {
        const fs::path bp = root / cr;
        if (!fs::exists(bp, ec)) continue;
        for (auto it = fs::recursive_directory_iterator(bp, ec); !ec && it != fs::recursive_directory_iterator(); ++it) {
            if (!it->is_regular_file(ec)) continue;
            const auto ext = it->path().extension().string();
            if (ext != ".hpp" && ext != ".cpp" && ext != ".h") continue;
            const std::string rel = kg_detail::normalize_rel_path(fs::relative(it->path(), root, ec));
            if (rel.find("kg_") != std::string::npos || rel.find("spectral_kg_gnn.hpp") != std::string::npos) continue;

            const auto lines = sheaf_detail::read_file_lines_raw(it->path());
            std::string blob;
            blob.reserve(lines.size() * 48u);
            for (const auto& l : lines) { blob += l; blob.push_back('\n'); }

            for (const auto& m : known_magics) {
                const std::string qm = "\"" + m + "\"";
                bool present = (blob.find(qm) != std::string::npos);
                if (!present && m.size() == 4u) {
                    std::string ch4 = std::string("'") + m[0] + "', '" + m[1] + "', '" + m[2] + "', '" + m[3] + "'";
                    std::string ch4b = std::string("'") + m[0] + "','" + m[1] + "','" + m[2] + "','" + m[3] + "'";
                    present = (blob.find(ch4) != std::string::npos || blob.find(ch4b) != std::string::npos);
                }
                if (!present) continue;
                auto& wf = wire_map[m];
                const bool is_prod = (blob.find("serialize") != std::string::npos ||
                                      blob.find("write_entry") != std::string::npos ||
                                      blob.find("save_") != std::string::npos ||
                                      blob.find("wire[0]") != std::string::npos ||
                                      blob.find("magic[0]") != std::string::npos);
                const bool is_cons = (blob.find("deserialize") != std::string::npos ||
                                      blob.find("load_") != std::string::npos ||
                                      blob.find("memcmp") != std::string::npos ||
                                      blob.find("attach_") != std::string::npos);
                if (is_prod) wf.producers.push_back(rel);
                if (is_cons) wf.consumers.push_back(rel);
                if (rel.find("honest_auditor") != std::string::npos) wf.audit_sites.push_back(rel);
            }
        }
    }
    // Extract attach_sstr_archive body from full_model_runner.hpp and tests/ blob for strict runtime wiring verification
    std::string attach_body;
    {
        const auto clean_r = kg_detail::strip_comments_and_strings(runner_lines);
        bool in_attach = false;
        int depth = 0;
        for (size_t i = 0; i < clean_r.size(); ++i) {
            if (!in_attach && clean_r[i].find("attach_sstr_archive(") != std::string::npos &&
                clean_r[i].find('{') != std::string::npos) {
                in_attach = true;
                depth = 0;
            }
            if (in_attach) {
                attach_body += clean_r[i];
                attach_body.push_back('\n');
                for (char ch : clean_r[i]) { if (ch == '{') ++depth; else if (ch == '}') --depth; }
                if (depth <= 0 && clean_r[i].find('}') != std::string::npos) break;
            }
        }
    }
    std::string tests_blob;
    {
        const fs::path tdir = root / "tests";
        if (fs::exists(tdir, ec)) {
            for (auto it = fs::recursive_directory_iterator(tdir, ec); !ec && it != fs::recursive_directory_iterator(); ++it) {
                if (!it->is_regular_file(ec)) continue;
                const auto ext = it->path().extension().string();
                if (ext != ".cpp" && ext != ".hpp") continue;
                const auto tl = sheaf_detail::read_file_lines_raw(it->path());
                for (const auto& l : tl) { tests_blob += l; tests_blob.push_back('\n'); }
            }
        }
    }
    auto has_live_runtime_decode = [&](const std::string& enum_tok, const std::string& op_tok) -> bool {
        const bool in_attach = (attach_body.find(enum_tok) != std::string::npos) &&
                               (attach_body.find(op_tok) != std::string::npos);
        const bool in_tests  = (tests_blob.find(enum_tok) != std::string::npos ||
                                tests_blob.find(op_tok) != std::string::npos) &&
                               (tests_blob.find("attach_sstr_archive") != std::string::npos ||
                                tests_blob.find("deserialize") != std::string::npos);
        return in_attach && in_tests;
    };

    for (auto& [m, wf] : wire_map) {
        if (m == "MERA" && !has_live_runtime_decode("MERA_MOE_V15", "MeraMoePoolOp")) {
            wf.status = "UNWIRED_RUNTIME";
        } else if (m == "FLOQ" && !has_live_runtime_decode("SYMPL_FLOQUET_V15", "SymplecticFloquet")) {
            wf.status = "UNWIRED_RUNTIME";
        } else if (!wf.producers.empty() && !wf.consumers.empty()) {
            wf.status = "COMPLETE";
        } else if (!wf.producers.empty()) {
            wf.status = "WRITE_ONLY";
            rep.broken_wire_flows++;
            rep.betti_findings.push_back(BettiCavityFinding{
                "B0_UNWIRED_ISLAND", "wire:" + m, "runtime_consumer",
                wf.producers.front(), "(none)",
                "Wire magic \"" + m + "\" is written/serialized but has no detected consumer/deserializer"
            });
        } else if (!wf.consumers.empty()) {
            wf.status = "READ_ONLY";
            rep.broken_wire_flows++;
            rep.betti_findings.push_back(BettiCavityFinding{
                "B0_UNWIRED_ISLAND", "(no_producer)", "wire:" + m,
                "(none)", wf.consumers.front(),
                "Wire magic \"" + m + "\" is read/parsed but has no C++ producer"
            });
        } else {
            wf.status = "UNUSED";
        }
        rep.wire_flows.push_back(std::move(wf));
    }

    // 4A-2. Bind ALL CompressionFormat enum values in include/spectral/manifest.hpp to Betti-WiringNet
    {
        std::string baker_reg_blob;
        for (const auto& l : baker_lines) { baker_reg_blob += l; baker_reg_blob.push_back('\n'); }
        const auto reg_lines = sheaf_detail::read_file_lines_raw(root / "include/spectral/io/codec_registry.hpp");
        for (const auto& l : reg_lines) { baker_reg_blob += l; baker_reg_blob.push_back('\n'); }

        bool in_enum = false;
        for (const auto& raw_l : manifest_l) {
            const std::string t = kg_detail::trim_copy(raw_l);
            if (!in_enum) {
                if (t.find("enum class CompressionFormat") != std::string::npos) in_enum = true;
                continue;
            }
            if (t.rfind("};", 0) == 0) break;
            if (t.empty() || t.rfind("//", 0) == 0) continue;
            const size_t eq = t.find('=');
            if (eq == std::string::npos) continue;
            const std::string ename = kg_detail::trim_copy(std::string_view(t).substr(0u, eq));
            if (ename.empty() || !kg_detail::is_ident_start(ename[0])) continue;
            uint32_t eval_num = 0u;
            size_t p = eq + 1u;
            while (p < t.size() && (t[p] == ' ' || t[p] == '	')) ++p;
            while (p < t.size() && t[p] >= '0' && t[p] <= '9') {
                eval_num = eval_num * 10u + static_cast<uint32_t>(t[p++] - '0');
            }
            CodecEnumBinding b{};
            b.enum_name = ename;
            b.enum_value = eval_num;
            b.in_baker_or_registry = (baker_reg_blob.find(ename) != std::string::npos);
            b.in_runtime_attach    = (attach_body.find(ename) != std::string::npos);
            b.has_runtime_test     = (tests_blob.find(ename) != std::string::npos);
            if (b.in_runtime_attach && b.has_runtime_test) b.status = "RUNTIME_WIRED";
            else if (b.in_baker_or_registry)               b.status = "REGISTRY_ONLY";
            else                                           b.status = "UNWIRED";
            rep.codec_enum_bindings.push_back(std::move(b));
        }
        rep.bound_compression_formats = static_cast<uint32_t>(rep.codec_enum_bindings.size());
    }

    // 4B. CLI Flag Dataflow Reachability (catch parsed CLI flags silently ignored!)
    const std::vector<std::pair<std::string, std::string>> cli_srcs = {
        {"spectral-bake",  "src/bake/spectral_bake.cpp"},
        {"spectral-serve", "src/serve/spectral_serve.cpp"},
        {"spectral-loop",  "src/train/spectral_loop.cpp"},
        {"spectral-eval",  "src/eval/spectral_eval.cpp"},
    };
    for (const auto& [bin_name, rel_src] : cli_srcs) {
        const auto lines = sheaf_detail::read_file_lines_raw(root / rel_src);
        std::string full_src;
        for (const auto& l : lines) { full_src += l; full_src.push_back('\n'); }
        std::unordered_set<std::string> seen_flags;
        for (size_t i = 0; i < lines.size(); ++i) {
            const auto& l = lines[i];
            size_t pos = l.find("\"--");
            while (pos != std::string::npos) {
                const size_t endq = l.find('"', pos + 1u);
                if (endq == std::string::npos) break;
                const std::string fl = l.substr(pos + 1u, endq - pos - 1u);
                pos = l.find("\"--", endq + 1u);
                if (fl.size() < 4u || fl == "--help" || fl == "--version") continue;
                // Only inspect argument-parsing conditionals (== "--flag")
                if (l.find("== \"" + fl + "\"") == std::string::npos &&
                    l.find("!= \"" + fl + "\"") == std::string::npos) continue;
                if (!seen_flags.insert(fl).second) continue;

                // Extract target variable assigned on this or next 2 lines
                std::string assigned_var;
                for (size_t k = i; k < std::min(lines.size(), i + 3u); ++k) {
                    const size_t eq = lines[k].find(" = ");
                    if (eq != std::string::npos && eq > 0u) {
                        size_t b = eq;
                        while (b > 0u && lines[k][b - 1u] == ' ') --b;
                        size_t a = b;
                        while (a > 0u && (kg_detail::is_ident_char(lines[k][a - 1u]) || lines[k][a - 1u] == '.')) --a;
                        if (b > a) { assigned_var = lines[k].substr(a, b - a); break; }
                    }
                }
                uint32_t refs = 0u;
                if (!assigned_var.empty()) {
                    size_t p2 = full_src.find(assigned_var);
                    while (p2 != std::string::npos) {
                        ++refs;
                        p2 = full_src.find(assigned_var, p2 + assigned_var.size());
                    }
                    // If assigned_var is a struct member (e.g. gan_cfg.train_steps or cfg.quality_driven),
                    // For struct-member assignments (e.g. gan_cfg.seed, bcfg.quant_solver), verify the actual
                    // `.field_name` is referenced downstream across the repo (not just the parent struct object!)
                    const size_t dot = assigned_var.find('.');
                    if (dot != std::string::npos && dot > 0u && refs <= 2u) {
                        const std::string field_pat = assigned_var.substr(dot); // e.g. ".seed"
                        uint32_t field_refs = 0u;
                        size_t pf = full_src.find(field_pat);
                        while (pf != std::string::npos) {
                            ++field_refs;
                            pf = full_src.find(field_pat, pf + field_pat.size());
                        }
                        if (field_refs <= 2u) {
                            // Also check headers under include/spectral/ where config structs are consumed
                            std::unordered_set<std::string> seen_hdrs;
                            for (const auto& nd : kg.nodes) {
                                if (nd.file_path.find("include/spectral/") == std::string::npos) continue;
                                if (!seen_hdrs.insert(nd.file_path).second) continue;
                                std::ifstream hfs(root / nd.file_path);
                                if (!hfs.is_open()) continue;
                                std::ostringstream hoss;
                                hoss << hfs.rdbuf();
                                if (hoss.str().find(field_pat) != std::string::npos) {
                                    field_refs += 2u;
                                    break;
                                }
                            }
                        }
                        if (field_refs >= 3u) refs = field_refs;
                    }
                } else {
                    refs = 2u; // inline action (e.g. direct function call)
                }
                const bool orphaned = (!assigned_var.empty() && refs <= 2u);
                if (orphaned) {
                    rep.orphaned_cli_flags++;
                    rep.betti_findings.push_back(BettiCavityFinding{
                        "B0_UNWIRED_ISLAND", bin_name + ":" + fl, assigned_var,
                        rel_src + ":" + std::to_string(i + 1u), "(unused)",
                        "CLI flag " + fl + " assigns '" + assigned_var + "' which is never consumed downstream"
                    });
                }
                rep.cli_flags.push_back(CliFlagEntry{
                    bin_name, fl, assigned_var, static_cast<uint32_t>(i + 1u), refs, orphaned
                });
            }
        }
    }

    // 4C. Exact Directed Flag-Complex Betti Numbers (B0, B1, B2) over KG
    const size_t N = kg.nodes.size();
    if (N > 0u) {
        // B0: count disconnected components + unreachable production code islands
        std::vector<uint32_t> parent(N);
        std::iota(parent.begin(), parent.end(), 0u);
        auto find_p = [&](uint32_t x) {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        };
        for (const auto& e : kg.edges) {
            const uint32_t ra = find_p(e.src), rb = find_p(e.dst);
            if (ra != rb) parent[ra] = rb;
        }
        std::unordered_set<uint32_t> comps;
        for (size_t i = 0; i < N; ++i) comps.insert(find_p(static_cast<uint32_t>(i)));
        rep.betti_0_islands = static_cast<uint32_t>(comps.size());

        // B1: non-trivial Tarjan SCCs (directed dependency cycles) from CPG audit
        uint32_t non_trivial_sccs = 0u;
        if (kg.has_audit) {
            std::unordered_map<uint32_t, uint32_t> scc_sz;
            for (const auto& n : kg.nodes) scc_sz[n.scc_id]++;
            for (const auto& [sid, sz] : scc_sz) {
                if (sz > 1u) ++non_trivial_sccs;
            }
        }
        rep.betti_1_cycles = non_trivial_sccs;

        // B2: Divergent Diamond Cavities (pairs of distinct 2-hop paths u -> a -> w and u -> b -> w
        // where a != b are both StructOrClass/Header/Shader nodes — e.g. baker vs auditor vs runner!)
        std::vector<std::vector<uint32_t>> out_adj(N);
        for (const auto& e : kg.edges) {
            if (e.src != e.dst) out_adj[e.src].push_back(e.dst);
        }
        for (auto& adj : out_adj) {
            std::sort(adj.begin(), adj.end());
            adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
        }
        uint32_t diamonds = 0u;
        for (uint32_t u = 0; u < static_cast<uint32_t>(N); ++u) {
            if (kg.nodes[u].kind != NodeKind::Source && kg.nodes[u].kind != NodeKind::Header) continue;
            if (out_adj[u].size() < 2u || out_adj[u].size() > 48u) continue;
            std::unordered_map<uint32_t, std::vector<uint32_t>> two_hop;
            for (uint32_t mid : out_adj[u]) {
                if (kg.nodes[mid].kind != NodeKind::Header && kg.nodes[mid].kind != NodeKind::StructOrClass &&
                    kg.nodes[mid].kind != NodeKind::Shader) continue;
                for (uint32_t w : out_adj[mid]) {
                    if (w == u || w == mid) continue;
                    if (kg.nodes[w].kind == NodeKind::RoleBucket || kg.nodes[w].kind == NodeKind::MetricGate ||
                        kg.nodes[w].kind == NodeKind::Shader) {
                        two_hop[w].push_back(mid);
                    }
                }
            }
            for (const auto& [w, mids] : two_hop) {
                if (mids.size() >= 2u) {
                    ++diamonds;
                    if (rep.betti_findings.size() < 24u) {
                        rep.betti_findings.push_back(BettiCavityFinding{
                            "B2_DIVERGENT_DIAMOND",
                            kg.nodes[u].label, kg.nodes[w].label,
                            kg.nodes[mids[0]].label, kg.nodes[mids[1]].label,
                            "Two distinct intermediate paths reach " + kg.nodes[w].label +
                            " — verify differential parity between " + kg.nodes[mids[0]].label +
                            " and " + kg.nodes[mids[1]].label
                        });
                    }
                }
            }
        }
        rep.betti_2_diamonds = diamonds;
    }

    return rep;
}

} // namespace spectral::eval
