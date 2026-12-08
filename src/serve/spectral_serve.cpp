// Spectral-Stream-CPP v12.0 HPC: Unified OpenAI API + SSE Server (`spectral-serve`)
// Wires `FullModelRunnerV12` (unified `linear_ops_` + `moe_groups_`, zero-alloc `forward_token()`,
// exact DeepSeek-V4.1-Flash `Csa2KvHierarchy` 890 B/tok, `EngramTieredStore`, `DSparkMtpEngine`,
// RX 6600 7,680 MiB VRAM cap, and NASA NPR 7150.2D `SWE-219` FDIR GPU->CPU fallback).
// Supports `--port <P>`, `--sstr <model.sstr>`, `--config <config.json>`, `--tokenizer <tokenizer.json>`,
// `--engram-slab <slab.bin>`, `--gpu`, `--cpu`, `--self-test`, `--fdir-self-test`, and SIGINT/SIGTERM.

#include <atomic>
#include <chrono>
#include <csignal>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "spectral/aligned_arena.hpp"
#include "spectral/engine/hf_config_parser.hpp"
#include "spectral/hardware_topology.hpp"
#include "spectral/io/sstr_container.hpp"
#include "spectral/manifest.hpp"
#include "spectral/runtime/bpe_tokenizer.hpp"
#include "spectral/runtime/full_model_runner.hpp"
#include "spectral/runtime/openai_http_server.hpp"
#include "spectral/runtime/vk_rdna2_ctx.hpp"

using namespace spectral::runtime;

static std::atomic<bool> g_shutdown_requested{false};
static void handle_signal(int) noexcept {
    g_shutdown_requested.store(true, std::memory_order_release);
}

static std::string locate_v12_spv_dir() {
    const std::array<std::string, 5> dirs = {
        "build_gcc/shaders", "build/shaders", "build_cmake/shaders", "build_vk/shaders", "shaders"
    };
    for (const auto& d : dirs) {
        if (std::filesystem::exists(d + "/qaw_unified_gemv.comp.spv") &&
            std::filesystem::exists(d + "/usla_v2_floquet_kuramoto.comp.spv") &&
            std::filesystem::exists(d + "/littlebit2_joint_itq_gemv.comp.spv") &&
            std::filesystem::exists(d + "/qawm_moe_swiglu_fused.comp.spv") &&
            std::filesystem::exists(d + "/csa2_fp4_attn.comp.spv")) {
            return d;
        }
    }
    return {};
}

static std::string format_v1_metrics_json(
    const FullModelRunnerV12& runner,
    const VkRdna2Context& vk,
    bool gpu_enabled,
    double last_tok_per_s,
    uint64_t zero_alloc_count)
{
    const auto mem             = runner.memory_tier_accounting();
    const double dram_embed_mib = mem.dram_embed_mib();
    const double dram_total_mib = mem.dram_total_mib();
    const double vram_used_mib = std::max(
        static_cast<double>(vk.vram_allocated_bytes()) / (1024.0 * 1024.0),
        mem.vram_used_mib());
    const double vram_cap_mib  = static_cast<double>(spectral::RX6600_SAFE_VRAM_BYTES) / (1024.0 * 1024.0);
    const double mall_used_mib = std::max(
        static_cast<double>(vk.slab_allocator().mall_hot_used_bytes()) / (1024.0 * 1024.0),
        mem.mall_hot_used_mib());
    const double mall_cap_mib  = static_cast<double>(mem.mall_hot_cap_bytes) / (1024.0 * 1024.0);
    const auto* last_fault     = runner.last_fdir_receipt();

    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "{\n"
       << "  \"engine\": \"spectral-stream-cpp-v12.0\",\n"
       << "  \"endpoint\": \"/v1/metrics\",\n"
       << "  \"decode_tok_per_s\": " << last_tok_per_s << ",\n"
       << "  \"zero_alloc_forward_heap_allocs\": " << zero_alloc_count << ",\n"
       << "  \"hot_path_heap_allocs\": " << zero_alloc_count << ",\n"
       << "  \"fallback_tensors\": " << runner.fallback_tensors() << ",\n"
       << "  \"strict_real\": " << (runner.config().strict_real ? "true" : "false") << ",\n"
       << "  \"operators\": {\n"
       << "    \"linear_ops\": " << runner.loaded_linear_ops() << ",\n"
       << "    \"littlebit2_ops\": " << runner.loaded_littlebit2_ops() << ",\n"
       << "    \"moe_groups\": " << runner.loaded_moe_groups() << ",\n"
       << "    \"sstr_tensors\": " << runner.loaded_sstr_tensors() << "\n"
       << "  },\n"
       << "  \"memory\": {\n"
       << "    \"dram_embed_mib\": " << dram_embed_mib << ",\n"
       << "    \"dram_total_mib\": " << dram_total_mib << ",\n"
       << "    \"vram_used_mib\": " << vram_used_mib << ",\n"
       << "    \"vram_total_mib\": " << vram_used_mib << ",\n"
       << "    \"vram_cap_mib\": " << vram_cap_mib << ",\n"
       << "    \"mall_hot_used_mib\": " << mall_used_mib << ",\n"
       << "    \"mall_hot_mib\": " << mall_used_mib << ",\n"
       << "    \"mall_hot_cap_mib\": " << mall_cap_mib << ",\n"
       << "    \"vram_embed_bytes\": " << mem.vram_embed_bytes << ",\n"
       << "    \"vram_engram_bytes\": " << mem.vram_engram_bytes << ",\n"
       << "    \"three_tier_within_cap\": " << (mem.all_tiers_within_cap() ? "true" : "false") << ",\n"
       << "    \"csa2_kv_bytes_per_token\": " << runner.kv_hierarchy().exact_global_bytes_per_token() << ",\n"
       << "    \"engram_hit_rate\": " << runner.engram_cache().stats().hit_rate() << "\n"
       << "  },\n"
       << "  \"vulkan\": {\n"
       << "    \"gpu_enabled\": " << (gpu_enabled ? "true" : "false") << ",\n"
       << "    \"has_vulkan\": " << (vk.caps().has_vulkan ? "true" : "false") << ",\n"
       << "    \"is_physical_gpu\": " << (vk.caps().is_physical_gpu ? "true" : "false") << ",\n"
       << "    \"device_name\": \"" << (gpu_enabled ? vk.caps().device_name : "CPU-Only AVX2 (--cpu)") << "\",\n"
       << "    \"pipelines_registered\": " << vk.registered_pipeline_count() << ",\n"
       << "    \"pipelines_total\": 17,\n"
       << "    \"littlebit2_pipeline_registered\": " << (vk.has_pipeline("littlebit2_joint_itq_gemv_v12") ? "true" : "false") << ",\n"
       << "    \"device_lost\": " << (vk.is_device_lost() ? "true" : "false") << "\n"
       << "  },\n"
       << "  \"fdir_swe219\": {\n"
       << "    \"status\": \"" << (runner.is_gpu_isolated() ? "ISOLATED_CPU_AVX2_FALLBACK" : "NOMINAL") << "\",\n"
       << "    \"gpu_isolated\": " << (runner.is_gpu_isolated() ? "true" : "false") << ",\n"
       << "    \"fault_count\": " << runner.fdir_fault_count() << ",\n"
       << "    \"last_fault_subsystem\": \"" << (last_fault ? last_fault->subsystem : "none") << "\",\n"
       << "    \"last_fault_recovered\": " << ((last_fault && last_fault->recovered) ? "true" : "false") << "\n"
       << "  },\n"
       << "  \"loop_adapter\": {\n"
       << "    \"attached\": " << (runner.has_loop_adapter() ? "true" : "false") << ",\n"
       << "    \"window_start\": " << runner.loop_window_start() << ",\n"
       << "    \"window_end\": " << runner.loop_window_end() << ",\n"
       << "    \"max_loops\": " << runner.loop_max_passes() << ",\n"
       << "    \"last_loops_executed\": " << runner.last_token_loops_executed() << ",\n"
       << "    \"early_exits\": " << runner.total_loop_early_exits() << "\n"
       << "  }\n"
       << "}";
    return os.str();
}

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    int port = 8080;
    bool port_explicit = false;
    std::string sstr_path;
    std::string cfg_path;
    std::string tok_path;
    std::string engram_slab_path;
    std::string loop_adapter_path;
    uint32_t loop_depth = 0u;
    float loop_cd_alpha = -1.0f;
    bool loop_cd_set = false;
    bool adaptive_halt = true;
    bool self_test = false;
    bool fdir_self_test = false;
    bool enable_gpu = true;
    bool strict_real = false;
    bool enable_sm_cdeq_bridge = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) { port = std::stoi(argv[++i]); port_explicit = true; }
        else if ((a == "--sstr" || a == "--model") && i + 1 < argc) sstr_path = argv[++i];
        else if (a == "--config" && i + 1 < argc) cfg_path = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc) tok_path = argv[++i];
        else if (a == "--engram-slab" && i + 1 < argc) engram_slab_path = argv[++i];
        else if ((a == "--loop-adapter" || a == "--loop") && i + 1 < argc) loop_adapter_path = argv[++i];
        else if (a == "--loop-depth" && i + 1 < argc) loop_depth = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--loop-cd" && i + 1 < argc) { loop_cd_alpha = std::stof(argv[++i]); loop_cd_set = true; }
        else if (a == "--no-adaptive-halt") adaptive_halt = false;
        else if (a == "--sm-cdeq-bridge") enable_sm_cdeq_bridge = true;
        else if (a == "--strict-real") strict_real = true;
        else if (a == "--cpu") enable_gpu = false;
        else if (a == "--gpu") enable_gpu = true;
        else if (a == "--self-test") self_test = true;
        else if (a == "--fdir-self-test") { self_test = true; fdir_self_test = true; }
    }

    const auto& hw = spectral::HardwareTopology::cached();
    std::cout << "[Hardware Topology] " << hw.summary_line() << "\n";

    if (strict_real && sstr_path.empty()) {
        std::cerr << "[spectral-serve] FATAL: --strict-real requires a real --sstr / --model archive (zero synthetic fallbacks allowed).\n";
        return 1;
    }

    VkRdna2Context vk;
    BpeTokenizer tok;
    if (!tok_path.empty()) {
        if (!tok.load_from_json_file(tok_path)) {
            std::cerr << "[ERROR] Failed to load --tokenizer file: " << tok_path << "\n";
            return 1;
        }
        std::cout << "[spectral-serve] Loaded tokenizer.json (" << tok.vocab_size() << " tokens)\n";
    }

    FullModelConfig cfg;
    spectral::engine::DeepSeekV41Config ds_cfg;
    if (!cfg_path.empty()) {
        auto bp = spectral::engine::ModelBlueprint::from_json_file(cfg_path);
        ds_cfg = spectral::engine::DeepSeekV41Config::from_json_file(cfg_path);
        cfg.num_layers       = bp.num_hidden_layers;
        cfg.hidden_size      = bp.hidden_size;
        cfg.moe_intermediate = bp.moe_intermediate_size ? bp.moe_intermediate_size : bp.intermediate_size;
        cfg.vocab_size       = bp.vocab_size;
        cfg.is_moe           = bp.is_moe();
        cfg.num_experts      = bp.is_moe() ? bp.n_routed_experts : 0u;
        cfg.top_k            = bp.is_moe() ? std::max<uint64_t>(1ULL, bp.num_experts_per_tok) : 0u;
        cfg.eos_token_id     = ds_cfg.eos_token_id;
        // A real checkpoint config (hidden >= 1024) must never trigger synthetic
        // weight init: 40 layers x 384 experts would allocate hundreds of GiB and
        // take the host down before the self-test even starts.
        if (!sstr_path.empty() || cfg.hidden_size >= 1024) cfg.skip_synthetic_init = true;
    } else if (!sstr_path.empty()) {
        spectral::io::SstrContainerReader peek;
        spectral::tesseract::QuarantineReceipt pq{};
        if (!spectral::io::SstrContainerReader::open(sstr_path, peek, pq, /*verify_on_open=*/false)) {
            std::cerr << "[spectral-serve] FATAL: Cannot open .sstr archive (" << pq.detail << "): " << sstr_path << "\n";
            return 1;
        }
        if (!peek.is_legacy_str2() && !peek.config_json().empty()) {
            const std::string js(peek.config_json().data(), peek.config_json().size());
            auto bp = spectral::engine::ModelBlueprint::from_json_string(js);
            ds_cfg  = spectral::engine::DeepSeekV41Config::from_json_string(js);
            cfg.num_layers       = bp.num_hidden_layers;
            cfg.hidden_size      = bp.hidden_size;
            cfg.moe_intermediate = bp.moe_intermediate_size ? bp.moe_intermediate_size : bp.intermediate_size;
            cfg.vocab_size       = bp.vocab_size;
            cfg.is_moe           = bp.is_moe();
            cfg.num_experts      = bp.is_moe() ? bp.n_routed_experts : 0u;
            cfg.top_k            = bp.is_moe() ? std::max<uint64_t>(1ULL, bp.num_experts_per_tok) : 0u;
            cfg.eos_token_id     = ds_cfg.eos_token_id;
            cfg.skip_synthetic_init = true;
        } else if (peek.is_legacy_str2()) {
            std::ifstream lf(sstr_path, std::ios::binary);
            spectral::io::LegacyStr2Header lh{};
            if (lf.read(reinterpret_cast<char*>(&lh), sizeof(lh))) {
                cfg.num_layers  = lh.num_layers;
                cfg.hidden_size = lh.hidden_size;
                cfg.vocab_size  = lh.vocab_size;
            }
            if (cfg.hidden_size >= 1024) cfg.skip_synthetic_init = true;
        } else {
            uint32_t max_l = 0u;
            uint32_t inferred_d = 0u;
            for (const auto& e : peek.entries()) {
                if ((e.entry_flags & spectral::io::kEntryFlagMetadata) != 0u) continue;
                if (e.domain == static_cast<uint8_t>(spectral::io::ModelDomain::Backbone)) {
                    max_l = std::max<uint32_t>(max_l, static_cast<uint32_t>(e.layer_idx) + 1u);
                }
                if (inferred_d == 0u && e.cols >= 32u &&
                    (e.proj_role == static_cast<uint8_t>(spectral::io::ProjRole::Norm) ||
                     e.proj_role == static_cast<uint8_t>(spectral::io::ProjRole::AttnQ) ||
                     e.proj_role == static_cast<uint8_t>(spectral::io::ProjRole::AttnO))) {
                    inferred_d = e.cols;
                }
            }
            if (max_l > 0u) cfg.num_layers = max_l;
            if (inferred_d > 0u) cfg.hidden_size = inferred_d;
            if (cfg.hidden_size >= 1024) cfg.skip_synthetic_init = true;
        }
    }

    if ((self_test || fdir_self_test) && !port_explicit) {
        port = 0; // Ephemeral port for self-test / FDIR self-test to avoid port 8080 collisions
    }

    cfg.strict_real = strict_real;
    FullModelRunnerV12 runner(cfg);
    runner.set_deepseek_config(ds_cfg);
    if (enable_gpu) {
        if (vk.has_physical_gpu()) {
            const std::string spv_dir = locate_v12_spv_dir();
            if (!spv_dir.empty()) {
                const bool reg_ok = vk.register_all_v12_pipelines(spv_dir);
                std::cout << "[spectral-serve] Vulkan RDNA 2: Registered "
                          << vk.registered_pipeline_count() << "/17 pipelines ("
                          << (reg_ok ? "OK" : "PARTIAL") << ", dir=" << spv_dir << ")\n";
            }
            runner.attach_vulkan_context(&vk);
        } else if (fdir_self_test) {
            // Attach context during --fdir-self-test to exercise SWE-219 GPU->CPU fault isolation
            runner.attach_vulkan_context(&vk);
        } else {
            std::cout << "[spectral-serve] SWE-219 FDIR: No physical Vulkan GPU detected ("
                      << vk.caps().device_name << "); routing inference to AVX2 CPU fallback.\n";
        }
    }
    if (!engram_slab_path.empty()) runner.attach_engram_slab(engram_slab_path);

    if (!sstr_path.empty()) {
        const bool ok = runner.attach_sstr_archive(sstr_path);
        std::cout << "[spectral-serve] mmap .sstr v2: " << sstr_path
                  << " (CRC32C " << (ok ? "OK" : "FAIL")
                  << " | tensors=" << runner.loaded_sstr_tensors()
                  << " | linear_ops=" << runner.loaded_linear_ops()
                  << " | moe_groups=" << runner.loaded_moe_groups()
                  << " | gkp_v11=" << runner.loaded_gkp_v11_groups()
                  << " | leech24=" << runner.loaded_leech24_tensors() << ")\n";
        if (!ok) {
            if (!runner.strict_real_error().empty()) {
                std::cerr << "[spectral-serve] FATAL: " << runner.strict_real_error() << "\n";
            } else {
                std::cerr << "[spectral-serve] FATAL: Archive CRC32C verification or tier cap check failed (quarantined).\n";
            }
            return 1;
        }
    }

    if (!loop_adapter_path.empty()) {
        if (!runner.attach_loop_adapter(loop_adapter_path)) {
            std::cerr << "[spectral-serve] FATAL: Failed to load/verify USLA loop adapter: "
                      << loop_adapter_path << "\n";
            return 1;
        }
        std::cout << "[spectral-serve] Attached USLA Loop Adapter: " << loop_adapter_path
                  << " (window=[" << runner.loop_window_start() << "," << runner.loop_window_end()
                  << "), K_max=" << runner.loop_max_passes() << ")\n";
    }
    if (runner.has_loop_adapter()) {
        const bool enable_cd = loop_cd_set ? (loop_cd_alpha > 0.0f) : true;
        runner.set_loop_runtime_config(loop_depth, adaptive_halt, enable_cd, loop_cd_set ? loop_cd_alpha : -1.0f);
    }

    if (enable_sm_cdeq_bridge) {
        const uint32_t hidden_dim = static_cast<uint32_t>(runner.config().hidden_size);
        if (!runner.attach_sm_cdeq_bridge(
                spectral::physics::SmCdeqLoopOp::init_hardware_tuned(hidden_dim, hw))) {
            std::cerr << "[spectral-serve] FATAL: Failed to attach hardware-tuned SM-CDEQ bridge (D="
                      << hidden_dim << ").\n";
            return 1;
        }
        std::cout << "[spectral-serve] Attached hardware-tuned SM-CDEQ bridge (D=" << hidden_dim
                  << ", r=" << hw.derive_tuning().loop_l3_max_rank(hidden_dim) << ")\n";
    }

    OpenAiHttpServer srv(port, nullptr, &runner, &tok, (enable_gpu && (vk.has_physical_gpu() || fdir_self_test)) ? &vk : nullptr);
    if (!srv.start_async()) {
        std::cerr << "[spectral-serve] Failed to bind port " << port << "\n";
        return 1;
    }

    std::cout << "=== Spectral-Stream-CPP v12.0 HPC OpenAI HTTP/1.1 + SSE Server ===\n"
              << "  Listening on  : http://127.0.0.1:" << srv.bound_port() << "\n"
              << "  Endpoints     : /health, /metrics, /v1/models, /v1/embeddings, /v1/chat/completions\n"
              << "  Backend       : "
              << (!enable_gpu ? std::string("CPU-Only AVX2 (--cpu)")
                              : (vk.has_physical_gpu()
                                     ? (vk.caps().device_name + " (Vulkan RDNA 2, " + std::to_string(vk.registered_pipeline_count()) + "/17 pipelines)")
                                     : (vk.caps().device_name + " -> AVX2 CPU Fallback"))) << "\n"
              << "  VRAM Cap      : " << (spectral::RX6600_SAFE_VRAM_BYTES / (1024ULL * 1024ULL))
              << " MiB (RX 6600 safe ceiling; zero Engram in VRAM)\n"
              << "  Model Runner  : " << cfg.num_layers << "L FullModelRunnerV12 (QAW1/Sub-QAWM + CSA2 "
              << runner.kv_hierarchy().exact_global_bytes_per_token() << " B/tok + DSpark + mHC)\n"
              << "  FDIR SWE-219  : " << (runner.is_gpu_isolated() ? "ISOLATED_CPU_FALLBACK" : "ARMED (500 ms watchdog)") << "\n";

    if (self_test) {
        spectral::AlignedVec<float> logits_base(cfg.vocab_size, 0.0f);
        uint64_t heap_allocs = 0;
        const auto t0 = std::chrono::steady_clock::now();
        {
            spectral::HeapAllocScope scope;
            runner.forward_token_zero_alloc(7u, 0u, logits_base.data());
            heap_allocs = scope.thread_allocs();
        }
        const double sec = std::max(1e-6, std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count());
        const double tok_s = 1.0 / sec;

        bool fdir_ok = true;
        uint64_t fdir_heap_allocs = 0;
        if (fdir_self_test) {
            runner.reset_kv_state();
            runner.inject_vulkan_device_lost_for_test();
            spectral::AlignedVec<float> logits_fdir(cfg.vocab_size, 0.0f);
            {
                spectral::HeapAllocScope fdir_scope;
                runner.forward_token_zero_alloc(7u, 0u, logits_fdir.data());
                fdir_heap_allocs = fdir_scope.thread_allocs();
            }
            double max_diff = 0.0;
            for (size_t i = 0; i < cfg.vocab_size; ++i) {
                max_diff = std::max(max_diff, std::abs(static_cast<double>(logits_base[i] - logits_fdir[i])));
            }
            fdir_ok = runner.is_gpu_isolated() && runner.fdir_fault_count() >= 1u &&
                      runner.last_fdir_receipt() != nullptr && runner.last_fdir_receipt()->recovered &&
                      fdir_heap_allocs == 0ULL && max_diff < 1e-5;
            std::cout << "[spectral-serve] SWE-219 FDIR self-test: " << (fdir_ok ? "PASS" : "FAIL")
                      << " (isolated=" << (runner.is_gpu_isolated() ? "true" : "false")
                      << ", faults=" << runner.fdir_fault_count()
                      << ", fdir_heap_allocs=" << fdir_heap_allocs
                      << ", max_diff=" << std::scientific << std::setprecision(2) << max_diff
                      << std::fixed << std::setprecision(3) << ")\n";
        }

        std::cout << "\n[spectral-serve] /v1/metrics telemetry snapshot:\n"
                  << format_v1_metrics_json(runner, vk, enable_gpu, tok_s, heap_allocs) << "\n";

        srv.stop();
        return (heap_allocs == 0ULL && fdir_heap_allocs == 0ULL && fdir_ok) ? 0 : 1;
    }

    while (!g_shutdown_requested.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::cout << "[spectral-serve] Graceful shutdown triggered.\n";
    srv.stop();
    return 0;
}
