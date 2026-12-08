// Spectral-Stream-CPP v12.0: Real AVX2 CPU + RDNA 2 Vulkan HPC Microbenchmark Suite (`spectral-bench`)
// Measures actual wall-clock latency, effective bandwidth (GB/s), and GFLOP/s on this CPU
// for all v12.0 AVX2 HPC kernels (FWHT, Sherry, rANS, Polar-KV, RMSNorm+RHT, mHC, CRC32C,
// Leech-24, QAW1, QAWM, MPO2, RevDEQ) + `--verify-all` parity & CodecRegistry verification,
// emitting a verified `BENCHMARK_REPORT.json`.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "spectral/aligned_arena.hpp"
#include "spectral/compression/kv_cache_compressor.hpp"
#include "spectral/compression/littlebit2.hpp"
#include "spectral/engram_cache.hpp"
#include "spectral/finetune/spectral_optimizer_v5.hpp"
#include "spectral/io/codec_registry.hpp"
#include "spectral/kernels/avx2_fused_ops.hpp"
#include "spectral/kernels/avx2_fwht.hpp"
#include "spectral/kernels/avx2_hpc_v6.hpp"
#include "spectral/kernels/avx2_leech24_llvq.hpp"
#include "spectral/kernels/avx2_lut_gemm.hpp"
#include "spectral/kernels/avx2_rans.hpp"
#include "spectral/kernels/avx2_sherry.hpp"
#include "spectral/kernels/ccx_threadpool.hpp"
#include "spectral/ops/spectral_linear_op.hpp"
#include "spectral/ops/spectral_moe_op.hpp"
#include "spectral/ops/tensor_network_op.hpp"
#include "spectral/physics/revdeq_loop_codec.hpp"
#include "spectral/physics/unified_gkp_v11.hpp"
#include "spectral/runtime/deepseek_ops.hpp"
#include "spectral/runtime/vk_rdna2_ctx.hpp"

using namespace spectral;
using Clock = std::chrono::steady_clock;

namespace {

struct VulkanParityReport {
    bool executed = false;
    bool skipped = false;
    bool all_passed = false;
    std::string device_name = "CPU-Only";
    size_t pipelines_registered = 0;
    double qaw_us = 0.0;
    double qaw_max_diff = -1.0;
    double qawm_moe_us = 0.0;
    double qawm_moe_max_diff = -1.0;
    double usla_v2_us = 0.0;
    double usla_v2_max_diff = -1.0;
    double mega_mhc_us = 0.0;
    double mega_mhc_max_diff = -1.0;
    double csa2_attn_us = 0.0;
    double csa2_attn_max_diff = -1.0;
    double littlebit2_us = 0.0;
    double littlebit2_max_diff = -1.0;
};

#ifdef SPECTRAL_HAS_VULKAN
std::string locate_or_compile_spv(const std::string& shader_stem) {
    const std::string file = shader_stem + ".comp.spv";
    const std::array<std::string, 4> search_dirs = {
        "build/shaders", "build_gcc/shaders", "build_cmake/shaders", "build_vk/shaders"
    };
    for (const auto& dir : search_dirs) {
        const std::string cand = dir + "/" + file;
        if (std::filesystem::exists(cand) && std::filesystem::file_size(cand) >= 20u) {
            return cand;
        }
    }
    const std::string src = "shaders/" + shader_stem + ".comp";
    const std::string out = "build/shaders/" + file;
    if (std::filesystem::exists(src)) {
        std::error_code ec;
        std::filesystem::create_directories("build/shaders", ec);
        std::string cmd = "glslc --target-env=vulkan1.3 -O \"" + src + "\" -o \"" + out + "\" 2>/dev/null";
        if (std::system(cmd.c_str()) != 0) {
            cmd = "glslangValidator -V --target-env vulkan1.3 \"" + src + "\" -o \"" + out + "\" >/dev/null 2>&1";
            const int rc = std::system(cmd.c_str());
            (void)rc;
        }
        if (std::filesystem::exists(out) && std::filesystem::file_size(out) >= 20u) {
            return out;
        }
    }
    return out;
}

std::string resolve_spv_dir_all17() {
    static constexpr std::array<const char*, 17> kAll17Stems = {
        "qaw_unified_gemv", "mpo2_contract_gemv", "rms_rht_fused", "iq4_nl_gemv",
        "tiled_sherry_gemv", "leech24_gemv", "butterfly_orbit_cptc_gemv", "gkp_clifford_moe_v11",
        "cptc_trellis_gemv", "plasma_sherry_gemv", "csa2_fp4_attn", "mega_mhc",
        "usla_v2_floquet_kuramoto", "qawm_moe_swiglu_fused", "kv_polar2_attn", "tied_embed_lmhead",
        "littlebit2_joint_itq_gemv"
    };
    const std::array<std::string, 4> search_dirs = {
        "build/shaders", "build_gcc/shaders", "build_cmake/shaders", "build_vk/shaders"
    };
    for (const auto& dir : search_dirs) {
        bool all_present = true;
        for (const char* st : kAll17Stems) {
            if (!std::filesystem::exists(dir + "/" + st + ".comp.spv")) {
                all_present = false;
                break;
            }
        }
        if (all_present) return dir;
    }
    for (const char* st : kAll17Stems) (void)locate_or_compile_spv(st);
    return "build/shaders";
}

void run_vulkan_parity_suite(std::mt19937& rng, VulkanParityReport& rep) {
    runtime::VkRdna2Context vk(4ULL * 1024ULL * 1024ULL);
    rep.device_name = vk.caps().device_name;
    if (!vk.has_physical_gpu()) {
        rep.executed = false;
        rep.skipped = true;
        rep.all_passed = false;
        std::cout << "\n=== --vulkan-parity: SKIP (no physical Vulkan GPU detected; device='"
                  << rep.device_name << "') ===\n";
        return;
    }

    rep.executed = true;
    rep.skipped = false;
    rep.all_passed = true;
    std::cout << "\n=== LIVE VULKAN 1.3 RDNA 2 HARDWARE PARITY (`" << rep.device_name << "`) ===\n";
    std::cout << "  Device Caps: Wave32SubgroupCtrl=" << (vk.caps().has_subgroup_size_ctrl ? "YES" : "NO")
              << " | Int64=" << (vk.caps().has_int64 ? "YES" : "NO")
              << " | PushDesc=" << (vk.caps().has_push_descriptor ? "YES" : "NO")
              << " | Sync2=" << (vk.caps().has_synchronization2 ? "YES" : "NO")
              << " | SafeVRAMCap=" << (runtime::VkRdna2Context::kRx6600SafeVramBytes / (1024ULL * 1024ULL)) << " MiB\n";

    const std::string spv_dir = resolve_spv_dir_all17();
    std::vector<tesseract::KernelEvidenceRecord> all_evs;
    const bool reg17_ok = vk.register_all_v12_pipelines(spv_dir, &all_evs);
    rep.pipelines_registered = vk.registered_pipeline_count();
    std::cout << " [V0] Register ALL 17/17 RDNA 2 Pipelines   : " << rep.pipelines_registered << "/17 ("
              << (reg17_ok ? "PASS" : "FAIL") << ", dir=" << spv_dir << ")\n";
    if (!reg17_ok || rep.pipelines_registered < 17u) rep.all_passed = false;

    const VkMemoryPropertyFlags host_vis =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkBufferUsageFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    std::normal_distribution<float> nd(0.0f, 0.25f);

    // ------------------------------------------------------------------------
    // [V1] qaw_unified_gemv.comp (real QawLinearOp packed buffers vs CPU gemv_avx2)
    // ------------------------------------------------------------------------
    {
        const uint32_t M = 256u, N = 512u, T = 32u;
        AlignedVec<float> W(static_cast<size_t>(M) * N), X_cal(static_cast<size_t>(T) * N);
        AlignedVec<float> x(N), y_cpu(M, 0.0f);
        for (float& v : W) v = nd(rng);
        for (float& v : X_cal) v = nd(rng);
        for (float& v : x) v = nd(rng);

        ops::QawFitConfig qcfg{};
        qcfg.fast_mode = true;
        qcfg.enable_smoothquant = false;
        qcfg.enable_caldera = false;
        qcfg.enable_rans16 = false;
        qcfg.enable_e8_vq = true;
        qcfg.ortho_left  = ops::OrthogonalBackend::GsrBlockRht256;
        qcfg.ortho_right = ops::OrthogonalBackend::GsrBlockRht256;
        const size_t budget = (static_cast<size_t>(M) * N * 2u) / 10u;
        auto qaw = ops::QawLinearOp::fit(W.data(), M, N, X_cal.data(), T, budget, qcfg);
        const auto wire = qaw.serialize();
        ops::QawLinearOp qaw_dec;
        const bool dec_ok = qaw_dec.deserialize(wire.data(), wire.size());

        AlignedBumpArena arena(4ULL * 1024ULL * 1024ULL);
        qaw_dec.gemv_avx2(x.data(), y_cpu.data(), &arena);

        const uint32_t r = qaw_dec.rank();
        std::vector<uint8_t> w_bytes;
        std::vector<uint32_t> v_offs(r, 0u), u_offs(r, 0u);
        bool any_e8 = false;
        const uint32_t v_payload_off = 0u;
        for (uint32_t k = 0; k < r; ++k) {
            while ((w_bytes.size() & 3u) != 0u) w_bytes.push_back(0u);
            v_offs[k] = static_cast<uint32_t>(w_bytes.size() - v_payload_off);
            const auto& qv = qaw_dec.V_vecs[k];
            if (qv.mode == simd::VectorQuantMode::E8Lattice2b) any_e8 = true;
            w_bytes.insert(w_bytes.end(), qv.payload.begin(), qv.payload.end());
        }
        while ((w_bytes.size() & 3u) != 0u) w_bytes.push_back(0u);
        const uint32_t u_payload_off = static_cast<uint32_t>(w_bytes.size());
        for (uint32_t k = 0; k < r; ++k) {
            while ((w_bytes.size() & 3u) != 0u) w_bytes.push_back(0u);
            u_offs[k] = static_cast<uint32_t>(w_bytes.size() - u_payload_off);
            const auto& qv = qaw_dec.U_vecs[k];
            if (qv.mode == simd::VectorQuantMode::E8Lattice2b) any_e8 = true;
            w_bytes.insert(w_bytes.end(), qv.payload.begin(), qv.payload.end());
        }
        while ((w_bytes.size() & 3u) != 0u) w_bytes.push_back(0u);
        if (w_bytes.empty()) w_bytes.resize(16u, 0u);

        std::vector<uint32_t> meta_u32;
        const uint32_t alpha_off = 0u;
        for (uint32_t k = 0; k < r; k += 2u) {
            const uint32_t lo = qaw_dec.alpha_fp16[k];
            const uint32_t hi = (k + 1u < r) ? qaw_dec.alpha_fp16[k + 1u] : 0u;
            meta_u32.push_back(lo | (hi << 16u));
        }
        const uint32_t mode_desc_off = static_cast<uint32_t>(meta_u32.size());
        auto push_desc = [&](const simd::QuantVecB& qv, uint32_t rel_off) {
            const uint32_t bcode = (std::clamp<uint32_t>(qv.bits, 1u, 4u) - 1u) & 3u;
            const uint32_t mcode = static_cast<uint32_t>(qv.mode) & 3u;
            const uint32_t w0    = bcode | (mcode << 2u) | (static_cast<uint32_t>(qv.scale_fp16) << 16u);
            meta_u32.push_back(w0);
            meta_u32.push_back(rel_off);
        };
        for (uint32_t k = 0; k < r; ++k) push_desc(qaw_dec.V_vecs[k], v_offs[k]);
        for (uint32_t k = 0; k < r; ++k) push_desc(qaw_dec.U_vecs[k], u_offs[k]);

        // Footer right at mode_desc_off + 4*r: [e8_word_off, seed_r_lo, seed_r_hi, seed_l_lo, seed_l_hi]
        const uint32_t footer_idx = static_cast<uint32_t>(meta_u32.size());
        meta_u32.resize(footer_idx + 5u, 0u);
        meta_u32[footer_idx + 1u] = static_cast<uint32_t>(qaw_dec.header.seed_right & 0xFFFFFFFFULL);
        meta_u32[footer_idx + 2u] = static_cast<uint32_t>(qaw_dec.header.seed_right >> 32u);
        meta_u32[footer_idx + 3u] = static_cast<uint32_t>(qaw_dec.header.seed_left & 0xFFFFFFFFULL);
        meta_u32[footer_idx + 4u] = static_cast<uint32_t>(qaw_dec.header.seed_left >> 32u);
        if (any_e8) {
            const uint32_t e8_word_off = static_cast<uint32_t>(meta_u32.size());
            meta_u32[footer_idx + 0u] = e8_word_off;
            const auto& e8_tbl = simd::E8ShellCodec::instance().decode_tbl;
            meta_u32.resize(e8_word_off + e8_tbl.size() * 2u);
            std::memcpy(meta_u32.data() + e8_word_off, e8_tbl.data(), e8_tbl.size() * sizeof(uint64_t));
        }

        runtime::GpuBuffer b_x{}, b_w{}, b_meta{}, b_c{}, b_y{};
        bool ok = dec_ok &&
            vk.create_buffer(N * sizeof(float), ssbo, host_vis, b_x) &&
            vk.create_buffer(w_bytes.size(), ssbo, host_vis, b_w) &&
            vk.create_buffer(meta_u32.size() * sizeof(uint32_t), ssbo, host_vis, b_meta) &&
            vk.create_buffer(std::max<uint32_t>(r, 1u) * sizeof(float), ssbo, host_vis, b_c) &&
            vk.create_buffer(M * sizeof(float), ssbo, host_vis, b_y);
        if (ok) {
            std::memcpy(b_x.mapped, x.data(), N * sizeof(float));
            std::memcpy(b_w.mapped, w_bytes.data(), w_bytes.size());
            std::memcpy(b_meta.mapped, meta_u32.data(), meta_u32.size() * sizeof(uint32_t));
            std::memset(b_c.mapped, 0, std::max<uint32_t>(r, 1u) * sizeof(float));
            std::memset(b_y.mapped, 0, M * sizeof(float));

            runtime::VkRdna2Context::QawUnifiedPushConsts pc0{};
            pc0.rows = M; pc0.cols = N; pc0.rank = r;
            pc0.flags = (any_e8 ? 2u : 0u) | 4u; // Stage 0 + fused GSR-BlockRHT-256
            pc0.v_payload_off = v_payload_off;
            pc0.u_payload_off = u_payload_off;
            pc0.alpha_off = alpha_off;
            pc0.mode_desc_off = mode_desc_off;

            ok = vk.dispatch_qaw_unified_two_stage(
                b_x.buffer, b_w.buffer, b_meta.buffer, b_c.buffer, b_y.buffer, pc0);
            if (ok) {
                const float* y_gpu = static_cast<const float*>(b_y.mapped);
                double max_diff = 0.0;
                for (uint32_t i = 0; i < M; ++i) {
                    max_diff = std::max<double>(max_diff, std::abs(y_gpu[i] - y_cpu[i]));
                }
                rep.qaw_max_diff = max_diff;

                const int iters = 20;
                auto t0 = Clock::now();
                for (int it = 0; it < iters; ++it) {
                    vk.dispatch_qaw_unified_two_stage(
                        b_x.buffer, b_w.buffer, b_meta.buffer, b_c.buffer, b_y.buffer, pc0);
                }
                auto t1 = Clock::now();
                rep.qaw_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
                ok = (max_diff < 1e-4);
            }
        }
        vk.destroy_buffer(b_x); vk.destroy_buffer(b_w); vk.destroy_buffer(b_meta);
        vk.destroy_buffer(b_c); vk.destroy_buffer(b_y);
        if (!ok) rep.all_passed = false;
        std::cout << " [V1] qaw_unified_gemv [256x512, r=" << r << (any_e8 ? ", E8+GSR" : ", GSR")
                  << "] : " << std::fixed << std::setprecision(2) << rep.qaw_us << " us | max_diff="
                  << std::scientific << std::setprecision(2) << rep.qaw_max_diff
                  << std::fixed << std::setprecision(2) << (ok ? " (PASS)" : " (FAIL)") << "\n";
    }

    // ------------------------------------------------------------------------
    // [V2] qawm_moe_swiglu_fused.comp (Top-6 MoE clamped SwiGLU vs CPU AVX2 ref)
    // ------------------------------------------------------------------------
    {
        const uint32_t out_dim = 256u, in_dim = 256u, rb = 64u, inter_dim = 256u, num_exps = 16u, top_k = 6u;
        const float route_scale = 1.5f;
        std::vector<float> x_in(in_dim), basis_w(static_cast<size_t>(rb) * in_dim);
        std::vector<float> w1(static_cast<size_t>(num_exps) * inter_dim * rb);
        std::vector<float> w3(static_cast<size_t>(num_exps) * inter_dim * rb);
        std::vector<float> w2(static_cast<size_t>(num_exps) * out_dim * inter_dim);
        for (float& v : x_in) v = nd(rng) * 3.0f; // intentionally exercise clamp at +/-10.0!
        for (float& v : basis_w) v = nd(rng);
        for (float& v : w1) v = nd(rng);
        for (float& v : w3) v = nd(rng);
        for (float& v : w2) v = nd(rng) * 0.25f;

        const std::array<uint32_t, 6> eids = {1u, 4u, 7u, 9u, 12u, 15u};
        const std::array<float, 6> rws = {0.26f, 0.21f, 0.18f, 0.14f, 0.12f, 0.09f};
        std::vector<uint32_t> route_meta(top_k * 2u, 0u);
        for (uint32_t k = 0; k < top_k; ++k) {
            route_meta[k * 2u + 0u] = eids[k];
            uint32_t wbits = 0u;
            std::memcpy(&wbits, &rws[k], sizeof(uint32_t));
            route_meta[k * 2u + 1u] = wbits;
        }

        // CPU reference using DeepSeek exact asymmetric clamped SwiGLU
        std::vector<float> z_cpu(rb, 0.0f);
        for (uint32_t b = 0; b < rb; ++b) {
            z_cpu[b] = simd::dot_f32_avx2(basis_w.data() + static_cast<size_t>(b) * in_dim, x_in.data(), in_dim);
        }
        std::vector<float> y_cpu(out_dim, 0.0f), g_buf(inter_dim), u_buf(inter_dim), act_buf(inter_dim);
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t eid = eids[k];
            const size_t w13_base = static_cast<size_t>(eid) * inter_dim * rb;
            for (uint32_t h = 0; h < inter_dim; ++h) {
                g_buf[h] = simd::dot_f32_avx2(w1.data() + w13_base + static_cast<size_t>(h) * rb, z_cpu.data(), rb);
                u_buf[h] = simd::dot_f32_avx2(w3.data() + w13_base + static_cast<size_t>(h) * rb, z_cpu.data(), rb);
            }
            runtime::swiglu_asymmetric_clamped_scalar(g_buf.data(), u_buf.data(), act_buf.data(), inter_dim, rws[k] * route_scale, 10.0f);
            const size_t w2_base = static_cast<size_t>(eid) * out_dim * inter_dim;
            for (uint32_t o = 0; o < out_dim; ++o) {
                y_cpu[o] += simd::dot_f32_avx2(w2.data() + w2_base + static_cast<size_t>(o) * inter_dim, act_buf.data(), inter_dim);
            }
        }

        runtime::GpuBuffer b_x{}, b_bas{}, b_w1{}, b_w3{}, b_w2{}, b_y{}, b_rm{};
        bool ok =
            vk.create_buffer(x_in.size() * sizeof(float), ssbo, host_vis, b_x) &&
            vk.create_buffer(basis_w.size() * sizeof(float), ssbo, host_vis, b_bas) &&
            vk.create_buffer(w1.size() * sizeof(float), ssbo, host_vis, b_w1) &&
            vk.create_buffer(w3.size() * sizeof(float), ssbo, host_vis, b_w3) &&
            vk.create_buffer(w2.size() * sizeof(float), ssbo, host_vis, b_w2) &&
            vk.create_buffer(out_dim * sizeof(float), ssbo, host_vis, b_y) &&
            vk.create_buffer(route_meta.size() * sizeof(uint32_t), ssbo, host_vis, b_rm);
        if (ok) {
            std::memcpy(b_x.mapped, x_in.data(), x_in.size() * sizeof(float));
            std::memcpy(b_bas.mapped, basis_w.data(), basis_w.size() * sizeof(float));
            std::memcpy(b_w1.mapped, w1.data(), w1.size() * sizeof(float));
            std::memcpy(b_w3.mapped, w3.data(), w3.size() * sizeof(float));
            std::memcpy(b_w2.mapped, w2.data(), w2.size() * sizeof(float));
            std::memset(b_y.mapped, 0, out_dim * sizeof(float));
            std::memcpy(b_rm.mapped, route_meta.data(), route_meta.size() * sizeof(uint32_t));

            runtime::VkRdna2Context::QawmMoeSwigluPushConsts pc{};
            pc.out_dim = out_dim; pc.in_dim = in_dim; pc.basis_rank = rb;
            pc.top_k = top_k; pc.inter_dim = inter_dim; pc.flags = 0u;
            pc.route_scale = route_scale;

            ok = vk.dispatch_qawm_moe_swiglu(
                b_x.buffer, b_bas.buffer, b_w1.buffer, b_w3.buffer, b_w2.buffer, b_y.buffer, b_rm.buffer, pc);
            if (ok) {
                const float* y_gpu = static_cast<const float*>(b_y.mapped);
                double max_diff = 0.0;
                for (uint32_t o = 0; o < out_dim; ++o) {
                    max_diff = std::max<double>(max_diff, std::abs(y_gpu[o] - y_cpu[o]));
                }
                rep.qawm_moe_max_diff = max_diff;

                const int iters = 20;
                auto t0 = Clock::now();
                for (int it = 0; it < iters; ++it) {
                    vk.dispatch_qawm_moe_swiglu(
                        b_x.buffer, b_bas.buffer, b_w1.buffer, b_w3.buffer, b_w2.buffer, b_y.buffer, b_rm.buffer, pc);
                }
                auto t1 = Clock::now();
                rep.qawm_moe_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
                ok = (max_diff < 1e-4);
            }
        }
        vk.destroy_buffer(b_x); vk.destroy_buffer(b_bas); vk.destroy_buffer(b_w1);
        vk.destroy_buffer(b_w3); vk.destroy_buffer(b_w2); vk.destroy_buffer(b_y); vk.destroy_buffer(b_rm);
        if (!ok) rep.all_passed = false;
        std::cout << " [V2] qawm_moe_swiglu_fused [Top-6, 256D]   : " << rep.qawm_moe_us << " us | max_diff="
                  << std::scientific << std::setprecision(2) << rep.qawm_moe_max_diff
                  << std::fixed << std::setprecision(2) << (ok ? " (PASS)" : " (FAIL)") << "\n";
    }

    // ------------------------------------------------------------------------
    // [V3] usla_v2_floquet_kuramoto.comp (USLA-v2 Floquet-Kuramoto vs CPU ref)
    // ------------------------------------------------------------------------
    {
        const uint32_t D = 512u, M = 4u, nb = 64u, pass_idx = 2u, p = 3u;
        const float base_kappa = 0.25f, floquet_dir = 1.0f;
        const uint32_t pairs = D / 2u;
        const uint32_t num_wgs = (pairs + 31u) / 32u;

        std::vector<float> br_init(static_cast<size_t>(M) * D);
        std::vector<float> fl_ang(nb), om(static_cast<size_t>(M) * nb), kap(nb);
        for (float& v : br_init) v = nd(rng);
        for (uint32_t b = 0; b < nb; ++b) {
            fl_ang[b] = 0.12f * std::sin(3.14159265f * static_cast<float>(b) / static_cast<float>(nb));
            kap[b]    = 0.8f + 0.4f * std::cos(static_cast<float>(b));
            for (uint32_t m = 0; m < M; ++m) {
                om[static_cast<size_t>(m) * nb + b] = 0.15f * (static_cast<float>(m) - 1.5f) / 1.5f;
            }
        }

        // Exact CPU reference matching shaders/usla_v2_floquet_kuramoto.comp
        std::vector<float> br_cpu = br_init;
        double r_syn_cpu_sum = 0.0;
        const float base_kick = 6.28318530718f * static_cast<float>(pass_idx % p) / static_cast<float>(p);
        for (uint32_t gid = 0; gid < pairs; ++gid) {
            const uint32_t idx0 = gid * 2u, idx1 = idx0 + 1u;
            const uint32_t band = std::min((gid * nb) / std::max(pairs, 1u), nb - 1u);
            const float k_j = base_kappa * kap[band];
            const float inv_M = 1.0f / static_cast<float>(M);
            float ux[4], uy[4], r_inv[4];
            float cx = 0.0f, cy = 0.0f;
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t base = m * D;
                float x0 = br_cpu[base + idx0];
                float y0 = br_cpu[base + idx1];
                const float ang = floquet_dir * (base_kick + fl_ang[band]);
                const float c = std::cos(ang), s = std::sin(ang);
                const float rx = c * x0 - s * y0;
                const float ry = s * x0 + c * y0;
                x0 = rx; y0 = ry;
                const float ri = 1.0f / std::sqrt(x0 * x0 + y0 * y0 + 1e-12f);
                ux[m] = x0; uy[m] = y0; r_inv[m] = ri;
                cx += x0 * ri; cy += y0 * ri;
            }
            cx *= inv_M; cy *= inv_M;
            r_syn_cpu_sum += std::sqrt(std::max(0.0f, cx * cx + cy * cy));
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t base = m * D;
                const float hx = ux[m] * r_inv[m];
                const float hy = uy[m] * r_inv[m];
                const float cross = hx * cy - hy * cx;
                const float s_dth = std::clamp(om[static_cast<size_t>(m) * nb + band] + k_j * cross, -0.5f, 0.5f);
                const float c_dth = std::sqrt(std::max(0.0f, 1.0f - s_dth * s_dth));
                br_cpu[base + idx0] = c_dth * ux[m] - s_dth * uy[m];
                br_cpu[base + idx1] = s_dth * ux[m] + c_dth * uy[m];
            }
        }
        const double r_syn_cpu = r_syn_cpu_sum / static_cast<double>(pairs);

        runtime::GpuBuffer b_br{}, b_fl{}, b_om{}, b_kp{}, b_rs{};
        bool ok =
            vk.create_buffer(br_init.size() * sizeof(float), ssbo, host_vis, b_br) &&
            vk.create_buffer(fl_ang.size() * sizeof(float), ssbo, host_vis, b_fl) &&
            vk.create_buffer(om.size() * sizeof(float), ssbo, host_vis, b_om) &&
            vk.create_buffer(kap.size() * sizeof(float), ssbo, host_vis, b_kp) &&
            vk.create_buffer(num_wgs * sizeof(float), ssbo, host_vis, b_rs);
        if (ok) {
            std::memcpy(b_br.mapped, br_init.data(), br_init.size() * sizeof(float));
            std::memcpy(b_fl.mapped, fl_ang.data(), fl_ang.size() * sizeof(float));
            std::memcpy(b_om.mapped, om.data(), om.size() * sizeof(float));
            std::memcpy(b_kp.mapped, kap.data(), kap.size() * sizeof(float));
            std::memset(b_rs.mapped, 0, num_wgs * sizeof(float));

            runtime::VkRdna2Context::UslaV2PushConsts pc{};
            pc.hidden_dim = D; pc.num_branches = M; pc.num_bands = nb;
            pc.pass_idx = pass_idx; pc.floquet_period = p;
            pc.base_kappa = base_kappa; pc.floquet_dir = floquet_dir;

            ok = vk.dispatch_usla_v2(b_br.buffer, b_fl.buffer, b_om.buffer, b_kp.buffer, b_rs.buffer, pc);
            if (ok) {
                const float* br_gpu = static_cast<const float*>(b_br.mapped);
                const float* rs_gpu = static_cast<const float*>(b_rs.mapped);
                double max_diff = 0.0;
                for (size_t i = 0; i < br_cpu.size(); ++i) {
                    max_diff = std::max<double>(max_diff, std::abs(br_gpu[i] - br_cpu[i]));
                }
                double r_syn_gpu_sum = 0.0;
                for (uint32_t w = 0; w < num_wgs; ++w) r_syn_gpu_sum += rs_gpu[w];
                const double r_syn_diff = std::abs((r_syn_gpu_sum / static_cast<double>(pairs)) - r_syn_cpu);
                max_diff = std::max(max_diff, r_syn_diff);
                rep.usla_v2_max_diff = max_diff;

                const int iters = 20;
                auto t0 = Clock::now();
                for (int it = 0; it < iters; ++it) {
                    vk.dispatch_usla_v2(b_br.buffer, b_fl.buffer, b_om.buffer, b_kp.buffer, b_rs.buffer, pc);
                }
                auto t1 = Clock::now();
                rep.usla_v2_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
                ok = (max_diff < 1e-4);
            }
        }
        vk.destroy_buffer(b_br); vk.destroy_buffer(b_fl); vk.destroy_buffer(b_om);
        vk.destroy_buffer(b_kp); vk.destroy_buffer(b_rs);
        if (!ok) rep.all_passed = false;
        std::cout << " [V3] usla_v2_floquet_kuramoto [4x512D]     : " << rep.usla_v2_us << " us | max_diff="
                  << std::scientific << std::setprecision(2) << rep.usla_v2_max_diff
                  << std::fixed << std::setprecision(2) << (ok ? " (PASS)" : " (FAIL)") << "\n";
    }

    // ------------------------------------------------------------------------
    // [V4] mega_mhc.comp (4-stream Sinkhorn-20 expand vs CPU deepseek_ops ref)
    // ------------------------------------------------------------------------
    {
        const uint32_t D = 5120u;
        const uint32_t hidden_vec4 = D / 4u;
        const float eps = 1e-6f;
        std::vector<float> h_in(51u, 0.0f);
        for (uint32_t i = 0; i < 48u; ++i) h_in[i] = nd(rng);
        h_in[48] = 0.85f; h_in[49] = 0.90f; h_in[50] = 0.75f; // hc_scale[0..2]

        std::vector<float> s_in(static_cast<size_t>(4u) * D), sub_out(D);
        for (float& v : s_in) v = nd(rng);
        for (float& v : sub_out) v = nd(rng);

        // CPU reference matching deepseek_ops.hpp + mega_mhc.comp mode=1
        float pre_cpu[4], post_cpu[4], comb_cpu[16];
        for (int k = 0; k < 4; ++k) {
            pre_cpu[k]  = 1.0f / (1.0f + std::exp(-(h_in[48] * h_in[k] + h_in[24 + k])));
            post_cpu[k] = 2.0f / (1.0f + std::exp(-(h_in[49] * h_in[4 + k] + h_in[24 + 4 + k])));
        }
        float M4[4][4];
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                M4[r][c] = h_in[50] * h_in[8 + r * 4 + c] + h_in[24 + 8 + r * 4 + c];
            }
        }
        runtime::sinkhorn20_4x4_scalar(M4, eps);
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) comb_cpu[r * 4 + c] = M4[r][c];
        }
        std::vector<float> s_cpu = s_in;
        runtime::mhc_expand_4stream_avx2(s_cpu.data(), sub_out.data(), post_cpu, comb_cpu, D);

        runtime::GpuBuffer b_h{}, b_sin{}, b_sub{}, b_sout{}, b_mix{};
        bool ok =
            vk.create_buffer(h_in.size() * sizeof(float), ssbo, host_vis, b_h) &&
            vk.create_buffer(s_in.size() * sizeof(float), ssbo, host_vis, b_sin) &&
            vk.create_buffer(sub_out.size() * sizeof(float), ssbo, host_vis, b_sub) &&
            vk.create_buffer(s_in.size() * sizeof(float), ssbo, host_vis, b_sout) &&
            vk.create_buffer(24u * sizeof(float), ssbo, host_vis, b_mix);
        if (ok) {
            std::memcpy(b_h.mapped, h_in.data(), h_in.size() * sizeof(float));
            std::memcpy(b_sin.mapped, s_in.data(), s_in.size() * sizeof(float));
            std::memcpy(b_sub.mapped, sub_out.data(), sub_out.size() * sizeof(float));
            std::memset(b_sout.mapped, 0, s_in.size() * sizeof(float));
            std::memset(b_mix.mapped, 0, 24u * sizeof(float));

            runtime::VkRdna2Context::MegaMhcPushConsts pc{};
            pc.hidden_vec4 = hidden_vec4; pc.sinkhorn_iters = 20u; pc.mode = 1u;
            pc.hidden_dim = D; pc.eps = eps;

            ok = vk.dispatch_mega_mhc(b_h.buffer, b_sin.buffer, b_sub.buffer, b_sout.buffer, b_mix.buffer, pc);
            if (ok) {
                const float* s_gpu   = static_cast<const float*>(b_sout.mapped);
                const float* mix_gpu = static_cast<const float*>(b_mix.mapped);
                double max_diff = 0.0;
                for (size_t i = 0; i < s_cpu.size(); ++i) {
                    max_diff = std::max<double>(max_diff, std::abs(s_gpu[i] - s_cpu[i]));
                }
                for (int i = 0; i < 4; ++i) {
                    max_diff = std::max<double>(max_diff, std::abs(mix_gpu[i] - pre_cpu[i]));
                    max_diff = std::max<double>(max_diff, std::abs(mix_gpu[4 + i] - post_cpu[i]));
                }
                for (int i = 0; i < 16; ++i) {
                    max_diff = std::max<double>(max_diff, std::abs(mix_gpu[8 + i] - comb_cpu[i]));
                }
                rep.mega_mhc_max_diff = max_diff;

                const int iters = 20;
                auto t0 = Clock::now();
                for (int it = 0; it < iters; ++it) {
                    vk.dispatch_mega_mhc(b_h.buffer, b_sin.buffer, b_sub.buffer, b_sout.buffer, b_mix.buffer, pc);
                }
                auto t1 = Clock::now();
                rep.mega_mhc_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
                ok = (max_diff < 1e-4);
            }
        }
        vk.destroy_buffer(b_h); vk.destroy_buffer(b_sin); vk.destroy_buffer(b_sub);
        vk.destroy_buffer(b_sout); vk.destroy_buffer(b_mix);
        if (!ok) rep.all_passed = false;
        std::cout << " [V4] mega_mhc Sinkhorn-20 [4x5120D]        : " << rep.mega_mhc_us << " us | max_diff="
                  << std::scientific << std::setprecision(2) << rep.mega_mhc_max_diff
                  << std::fixed << std::setprecision(2) << (ok ? " (PASS)" : " (FAIL)") << "\n";
    }

    // ------------------------------------------------------------------------
    // [V5] csa2_fp4_attn.comp (v12.0 512D shared K==V FP4 + E4M3-16 + sink + inv-RoPE)
    // ------------------------------------------------------------------------
    {
        const uint32_t num_heads = 16u;
        const uint32_t head_dim = 512u;
        const uint32_t total_slots = 64u;
        const uint32_t seq_len = 32u; // selected latents via indirection
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

        static constexpr float kFP4_E2M1[16] = {
             0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        auto decode_e4m3 = [](uint32_t b) -> float {
            const uint32_t s = (b >> 7u) & 1u;
            const uint32_t e = (b >> 3u) & 0xFu;
            const uint32_t m = b & 0x7u;
            if (e == 15u && m == 7u) return 0.0f;
            if (e == 0u && m == 0u) return (s != 0u) ? -0.0f : 0.0f;
            const float v = (e == 0u)
                ? (static_cast<float>(m) * std::exp2(-9.0f))
                : ((1.0f + static_cast<float>(m) * 0.125f) * std::exp2(static_cast<float>(e) - 7.0f));
            return (s != 0u) ? -v : v;
        };

        std::vector<float> q_in(static_cast<size_t>(num_heads) * head_dim);
        for (float& v : q_in) v = nd(rng);

        // 72 u32 per latent slot: 64 u32 FP4 nibbles + 8 u32 FP8 E4M3-16 scales
        std::vector<uint32_t> kv_fp4(static_cast<size_t>(total_slots) * 72u, 0u);
        std::uniform_int_distribution<uint32_t> nib_dist(0u, 15u);
        std::uniform_int_distribution<uint32_t> sc_dist(0x28u, 0x44u); // clean positive E4M3 scales
        for (uint32_t slot = 0; slot < total_slots; ++slot) {
            const size_t base = static_cast<size_t>(slot) * 72u;
            for (uint32_t w = 0; w < 64u; ++w) {
                uint32_t word = 0u;
                for (uint32_t k = 0; k < 8u; ++k) word |= (nib_dist(rng) << (k * 4u));
                kv_fp4[base + w] = word;
            }
            for (uint32_t sw = 0; sw < 8u; ++sw) {
                uint32_t word = 0u;
                for (uint32_t b = 0; b < 4u; ++b) word |= (sc_dist(rng) << (b * 8u));
                kv_fp4[base + 64u + sw] = word;
            }
        }

        std::vector<uint32_t> sel_pos(seq_len);
        for (uint32_t s = 0; s < seq_len; ++s) sel_pos[s] = (s * 2u + 1u) % total_slots;

        std::vector<float> attn_sink_f(num_heads);
        std::vector<uint32_t> attn_sink_u32(num_heads);
        for (uint32_t h = 0; h < num_heads; ++h) {
            attn_sink_f[h] = -0.25f + 0.05f * static_cast<float>(h & 7u);
            std::memcpy(&attn_sink_u32[h], &attn_sink_f[h], sizeof(uint32_t));
        }

        std::vector<float> cos_sin_f(64u);
        std::vector<uint32_t> cos_sin_u32(64u);
        for (uint32_t p_i = 0; p_i < 32u; ++p_i) {
            const float theta = 0.07f * static_cast<float>(p_i + 1u);
            cos_sin_f[2u * p_i]      = std::cos(theta);
            cos_sin_f[2u * p_i + 1u] = std::sin(theta);
            std::memcpy(&cos_sin_u32[2u * p_i], &cos_sin_f[2u * p_i], sizeof(uint32_t));
            std::memcpy(&cos_sin_u32[2u * p_i + 1u], &cos_sin_f[2u * p_i + 1u], sizeof(uint32_t));
        }

        // Exact CPU reference matching shaders/csa2_fp4_attn.comp run_csa2_512d_v12
        std::vector<float> out_cpu(static_cast<size_t>(num_heads) * head_dim, 0.0f);
        std::vector<float> kv_dec(head_dim, 0.0f);
        for (uint32_t h = 0; h < num_heads; ++h) {
            const float* qh = q_in.data() + static_cast<size_t>(h) * head_dim;
            float* oh = out_cpu.data() + static_cast<size_t>(h) * head_dim;
            float m_max = attn_sink_f[h];
            float sum_exp = 1.0f;
            for (uint32_t s = 0; s < seq_len; ++s) {
                const uint32_t slot = sel_pos[s];
                const size_t kv_base = static_cast<size_t>(slot) * 72u;
                float dot = 0.0f;
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    const uint32_t w0 = kv_fp4[kv_base + lane * 2u];
                    const uint32_t w1 = kv_fp4[kv_base + lane * 2u + 1u];
                    const uint32_t sc_word = kv_fp4[kv_base + 64u + (lane >> 2u)];
                    const float sc = decode_e4m3((sc_word >> ((lane & 3u) * 8u)) & 0xFFu);
                    const uint32_t d0 = lane * 16u;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        const float v0 = kFP4_E2M1[(w0 >> (i * 4u)) & 0xFu] * sc;
                        const float v1 = kFP4_E2M1[(w1 >> (i * 4u)) & 0xFu] * sc;
                        kv_dec[d0 + i]      = v0;
                        kv_dec[d0 + i + 8u] = v1;
                        dot += qh[d0 + i] * v0 + qh[d0 + i + 8u] * v1;
                    }
                }
                const float score = dot * inv_sqrt_d;
                const float m_new = std::max(m_max, score);
                const float alpha = std::exp(m_max - m_new);
                const float p_cur = std::exp(score - m_new);
                sum_exp = sum_exp * alpha + p_cur;
                m_max = m_new;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    oh[d] = oh[d] * alpha + p_cur * kv_dec[d];
                }
            }
            const float inv_sum = (sum_exp > 1e-12f) ? (1.0f / sum_exp) : 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) oh[d] *= inv_sum;
            // Exact INVERSE RoPE on dims [448..511]
            for (uint32_t p_i = 0; p_i < 32u; ++p_i) {
                const float c = cos_sin_f[2u * p_i];
                const float s = cos_sin_f[2u * p_i + 1u];
                const float x0 = oh[448u + 2u * p_i];
                const float x1 = oh[448u + 2u * p_i + 1u];
                oh[448u + 2u * p_i]      =  x0 * c + x1 * s;
                oh[448u + 2u * p_i + 1u] = -x0 * s + x1 * c;
            }
        }

        runtime::GpuBuffer b_q{}, b_kv{}, b_sel{}, b_sink{}, b_cs{}, b_out{};
        bool ok =
            vk.create_buffer(q_in.size() * sizeof(float), ssbo, host_vis, b_q) &&
            vk.create_buffer(kv_fp4.size() * sizeof(uint32_t), ssbo, host_vis, b_kv) &&
            vk.create_buffer(sel_pos.size() * sizeof(uint32_t), ssbo, host_vis, b_sel) &&
            vk.create_buffer(attn_sink_u32.size() * sizeof(uint32_t), ssbo, host_vis, b_sink) &&
            vk.create_buffer(cos_sin_u32.size() * sizeof(uint32_t), ssbo, host_vis, b_cs) &&
            vk.create_buffer(out_cpu.size() * sizeof(float), ssbo, host_vis, b_out);
        if (ok) {
            std::memcpy(b_q.mapped, q_in.data(), q_in.size() * sizeof(float));
            std::memcpy(b_kv.mapped, kv_fp4.data(), kv_fp4.size() * sizeof(uint32_t));
            std::memcpy(b_sel.mapped, sel_pos.data(), sel_pos.size() * sizeof(uint32_t));
            std::memcpy(b_sink.mapped, attn_sink_u32.data(), attn_sink_u32.size() * sizeof(uint32_t));
            std::memcpy(b_cs.mapped, cos_sin_u32.data(), cos_sin_u32.size() * sizeof(uint32_t));
            std::memset(b_out.mapped, 0, out_cpu.size() * sizeof(float));

            runtime::VkRdna2Context::Csa2FlashPushConsts pc{};
            pc.seq_len      = seq_len;
            pc.head_dim     = head_dim;
            pc.num_heads    = num_heads;
            pc.num_kv_heads = 1u | (1u << 16u) | (1u << 17u) | (1u << 18u); // inv_rope | use_sel | use_sink
            pc.inv_sqrt_d   = inv_sqrt_d;

            ok = vk.dispatch_csa2_fp4_attn(
                b_q.buffer, b_kv.buffer, b_sel.buffer, b_sink.buffer, b_cs.buffer, b_out.buffer, pc);
            if (ok) {
                const float* out_gpu = static_cast<const float*>(b_out.mapped);
                double max_diff = 0.0;
                for (size_t i = 0; i < out_cpu.size(); ++i) {
                    max_diff = std::max<double>(max_diff, std::abs(out_gpu[i] - out_cpu[i]));
                }
                rep.csa2_attn_max_diff = max_diff;

                const int iters = 20;
                auto t0 = Clock::now();
                for (int it = 0; it < iters; ++it) {
                    vk.dispatch_csa2_fp4_attn(
                        b_q.buffer, b_kv.buffer, b_sel.buffer, b_sink.buffer, b_cs.buffer, b_out.buffer, pc);
                }
                auto t1 = Clock::now();
                rep.csa2_attn_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
                ok = (max_diff < 1e-4);
            }
        }
        vk.destroy_buffer(b_q); vk.destroy_buffer(b_kv); vk.destroy_buffer(b_sel);
        vk.destroy_buffer(b_sink); vk.destroy_buffer(b_cs); vk.destroy_buffer(b_out);
        if (!ok) rep.all_passed = false;
        std::cout << " [V5] csa2_fp4_attn [16H, 512D, T=32, v12]  : " << rep.csa2_attn_us << " us | max_diff="
                  << std::scientific << std::setprecision(2) << rep.csa2_attn_max_diff
                  << std::fixed << std::setprecision(2) << (ok ? " (PASS)" : " (FAIL)") << "\n";
    }

    // ------------------------------------------------------------------------
    // [V6] littlebit2_joint_itq_gemv.comp (Stage 0 + Stage 1 + residual Stage 2 vs CPU FP32 ref)
    // ------------------------------------------------------------------------
    {
        const uint32_t M = 256u, N = 576u, rank = 96u;
        const uint32_t v_words = (N + 31u) >> 5u;
        const uint32_t u_words = (rank + 31u) >> 5u;
        const uint32_t h_words = (M + 1u) >> 1u;
        const uint32_t l_words = (N + 1u) >> 1u;
        const uint32_t g_words = (rank + 1u) >> 1u;

        auto pack_f16_vec = [](const std::vector<float>& src, std::vector<float>& quantized_out) {
            quantized_out.resize(src.size());
            std::vector<uint32_t> packed((src.size() + 1u) >> 1u, 0u);
            for (size_t i = 0; i < src.size(); ++i) {
                const uint16_t h16 = spectral::simd::float_to_f16(src[i]);
                quantized_out[i] = _cvtsh_ss(h16);
                if ((i & 1u) == 0u) packed[i >> 1u] |= static_cast<uint32_t>(h16);
                else                packed[i >> 1u] |= (static_cast<uint32_t>(h16) << 16u);
            }
            return packed;
        };

        std::vector<float> x_in(N);
        for (float& v : x_in) v = nd(rng);

        // Primary (stage 0 -> stage 1) and residual (stage 0 -> stage 2) Joint-ITQ factors
        std::vector<uint32_t> v0_bits(static_cast<size_t>(rank) * v_words);
        std::vector<uint32_t> u0_bits(static_cast<size_t>(M) * u_words);
        std::vector<uint32_t> v1_bits(static_cast<size_t>(rank) * v_words);
        std::vector<uint32_t> u1_bits(static_cast<size_t>(M) * u_words);
        for (uint32_t& w : v0_bits) w = rng();
        for (uint32_t& w : u0_bits) w = rng();
        for (uint32_t& w : v1_bits) w = rng();
        for (uint32_t& w : u1_bits) w = rng();

        std::uniform_real_distribution<float> sc_dist(0.15f, 0.85f);
        std::vector<float> h0_raw(M), l0_raw(N), g0_raw(rank);
        std::vector<float> h1_raw(M), l1_raw(N), g1_raw(rank);
        for (float& v : h0_raw) v = sc_dist(rng);
        for (float& v : l0_raw) v = sc_dist(rng);
        for (float& v : g0_raw) v = sc_dist(rng) * 0.25f;
        for (float& v : h1_raw) v = sc_dist(rng) * 0.5f;
        for (float& v : l1_raw) v = sc_dist(rng);
        for (float& v : g1_raw) v = sc_dist(rng) * 0.25f;

        std::vector<float> h0_q, l0_q, g0_q, h1_q, l1_q, g1_q;
        const auto h0_pk = pack_f16_vec(h0_raw, h0_q);
        const auto l0_pk = pack_f16_vec(l0_raw, l0_q);
        const auto g0_pk = pack_f16_vec(g0_raw, g0_q);
        const auto h1_pk = pack_f16_vec(h1_raw, h1_q);
        const auto l1_pk = pack_f16_vec(l1_raw, l1_q);
        const auto g1_pk = pack_f16_vec(g1_raw, g1_q);

        // Exact CPU FP32 reference: primary (Stage 0 + Stage 1) + residual (Stage 0 + Stage 2)
        auto run_cpu_lb2 = [&](const std::vector<uint32_t>& vb, const std::vector<uint32_t>& ub,
                               const std::vector<float>& hf, const std::vector<float>& lf,
                               const std::vector<float>& gf, std::vector<float>& y_acc, bool accumulate) {
            std::vector<float> z_ref(rank, 0.0f);
            for (uint32_t k = 0; k < rank; ++k) {
                float sum = 0.0f;
                for (uint32_t j = 0; j < N; ++j) {
                    const uint32_t word = vb[static_cast<size_t>(k) * v_words + (j >> 5u)];
                    const float sgn = (((word >> (j & 31u)) & 1u) != 0u) ? 1.0f : -1.0f;
                    sum += sgn * (lf[j] * x_in[j]);
                }
                z_ref[k] = gf[k] * sum;
            }
            for (uint32_t i = 0; i < M; ++i) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < rank; ++k) {
                    const uint32_t word = ub[static_cast<size_t>(i) * u_words + (k >> 5u)];
                    const float sgn = (((word >> (k & 31u)) & 1u) != 0u) ? 1.0f : -1.0f;
                    sum += sgn * z_ref[k];
                }
                const float val = hf[i] * sum;
                if (accumulate) y_acc[i] += val;
                else            y_acc[i]  = val;
            }
        };
        std::vector<float> y_cpu(M, 0.0f);
        run_cpu_lb2(v0_bits, u0_bits, h0_q, l0_q, g0_q, y_cpu, false);
        run_cpu_lb2(v1_bits, u1_bits, h1_q, l1_q, g1_q, y_cpu, true);

        runtime::GpuBuffer b_x{}, b_v0{}, b_u0{}, b_h0{}, b_l0{}, b_g0{};
        runtime::GpuBuffer b_v1{}, b_u1{}, b_h1{}, b_l1{}, b_g1{}, b_z{}, b_y{};
        bool ok =
            vk.create_buffer(N * sizeof(float), ssbo, host_vis, b_x) &&
            vk.create_buffer(v0_bits.size() * sizeof(uint32_t), ssbo, host_vis, b_v0) &&
            vk.create_buffer(u0_bits.size() * sizeof(uint32_t), ssbo, host_vis, b_u0) &&
            vk.create_buffer(h_words * sizeof(uint32_t), ssbo, host_vis, b_h0) &&
            vk.create_buffer(l_words * sizeof(uint32_t), ssbo, host_vis, b_l0) &&
            vk.create_buffer(g_words * sizeof(uint32_t), ssbo, host_vis, b_g0) &&
            vk.create_buffer(v1_bits.size() * sizeof(uint32_t), ssbo, host_vis, b_v1) &&
            vk.create_buffer(u1_bits.size() * sizeof(uint32_t), ssbo, host_vis, b_u1) &&
            vk.create_buffer(h_words * sizeof(uint32_t), ssbo, host_vis, b_h1) &&
            vk.create_buffer(l_words * sizeof(uint32_t), ssbo, host_vis, b_l1) &&
            vk.create_buffer(g_words * sizeof(uint32_t), ssbo, host_vis, b_g1) &&
            vk.create_buffer(rank * sizeof(float), ssbo, host_vis, b_z) &&
            vk.create_buffer(M * sizeof(float), ssbo, host_vis, b_y);
        if (ok) {
            std::memcpy(b_x.mapped,  x_in.data(),    N * sizeof(float));
            std::memcpy(b_v0.mapped, v0_bits.data(), v0_bits.size() * sizeof(uint32_t));
            std::memcpy(b_u0.mapped, u0_bits.data(), u0_bits.size() * sizeof(uint32_t));
            std::memcpy(b_h0.mapped, h0_pk.data(),   h_words * sizeof(uint32_t));
            std::memcpy(b_l0.mapped, l0_pk.data(),   l_words * sizeof(uint32_t));
            std::memcpy(b_g0.mapped, g0_pk.data(),   g_words * sizeof(uint32_t));
            std::memcpy(b_v1.mapped, v1_bits.data(), v1_bits.size() * sizeof(uint32_t));
            std::memcpy(b_u1.mapped, u1_bits.data(), u1_bits.size() * sizeof(uint32_t));
            std::memcpy(b_h1.mapped, h1_pk.data(),   h_words * sizeof(uint32_t));
            std::memcpy(b_l1.mapped, l1_pk.data(),   l_words * sizeof(uint32_t));
            std::memcpy(b_g1.mapped, g1_pk.data(),   g_words * sizeof(uint32_t));
            std::memset(b_z.mapped,  0, rank * sizeof(float));
            std::memset(b_y.mapped,  0, M * sizeof(float));

            runtime::VkRdna2Context::LittleBit2PushConsts pc_s0{M, N, rank, 0u, v_words, 1u, 0u, 0u};
            runtime::VkRdna2Context::LittleBit2PushConsts pc_s1{M, N, rank, 1u, u_words, 1u, 0u, 0u};
            runtime::VkRdna2Context::LittleBit2PushConsts pc_s2{M, N, rank, 2u, u_words, 1u, 0u, 0u};

            auto run_gpu_lb2_seq = [&]() -> bool {
                return vk.dispatch_littlebit2_joint_itq(b_x.buffer, b_v0.buffer, b_u0.buffer,
                                                        b_h0.buffer, b_l0.buffer, b_g0.buffer,
                                                        b_z.buffer, b_y.buffer, pc_s0) &&
                       vk.dispatch_littlebit2_joint_itq(b_x.buffer, b_v0.buffer, b_u0.buffer,
                                                        b_h0.buffer, b_l0.buffer, b_g0.buffer,
                                                        b_z.buffer, b_y.buffer, pc_s1) &&
                       vk.dispatch_littlebit2_joint_itq(b_x.buffer, b_v1.buffer, b_u1.buffer,
                                                        b_h1.buffer, b_l1.buffer, b_g1.buffer,
                                                        b_z.buffer, b_y.buffer, pc_s0) &&
                       vk.dispatch_littlebit2_joint_itq(b_x.buffer, b_v1.buffer, b_u1.buffer,
                                                        b_h1.buffer, b_l1.buffer, b_g1.buffer,
                                                        b_z.buffer, b_y.buffer, pc_s2);
            };

            ok = run_gpu_lb2_seq();
            if (ok) {
                const float* y_gpu = static_cast<const float*>(b_y.mapped);
                double max_diff = 0.0;
                for (uint32_t i = 0; i < M; ++i) {
                    max_diff = std::max<double>(max_diff, std::abs(y_gpu[i] - y_cpu[i]));
                }
                rep.littlebit2_max_diff = max_diff;

                const int iters = 20;
                auto t0 = Clock::now();
                for (int it = 0; it < iters; ++it) {
                    (void)run_gpu_lb2_seq();
                }
                auto t1 = Clock::now();
                rep.littlebit2_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
                ok = (max_diff < 1e-4);
            }
        }
        vk.destroy_buffer(b_x);  vk.destroy_buffer(b_v0); vk.destroy_buffer(b_u0);
        vk.destroy_buffer(b_h0); vk.destroy_buffer(b_l0); vk.destroy_buffer(b_g0);
        vk.destroy_buffer(b_v1); vk.destroy_buffer(b_u1); vk.destroy_buffer(b_h1);
        vk.destroy_buffer(b_l1); vk.destroy_buffer(b_g1); vk.destroy_buffer(b_z);
        vk.destroy_buffer(b_y);
        if (!ok) rep.all_passed = false;
        std::cout << " [V6] littlebit2_joint_itq_gemv [256x576, r=96]: " << rep.littlebit2_us << " us | max_diff="
                  << std::scientific << std::setprecision(2) << rep.littlebit2_max_diff
                  << std::fixed << std::setprecision(2) << (ok ? " (PASS)" : " (FAIL)") << "\n";
    }

    std::cout << "=== --vulkan-parity SUMMARY: " << (rep.all_passed ? "ALL PASSED" : "FAILED") << " ===\n";
}
#else
void run_vulkan_parity_suite(std::mt19937& /*rng*/, VulkanParityReport& rep) {
    rep.executed = false;
    rep.skipped = true;
    rep.all_passed = false;
    std::cout << "\n=== --vulkan-parity: SKIP (no Vulkan GPU — binary built without SPECTRAL_HAS_VULKAN) ===\n";
}
#endif

} // namespace

int main(int argc, char** argv) {
    std::string report_path = "BENCHMARK_REPORT.json";
    bool report_explicit = false;
    bool verify_all = false;
    bool vulkan_parity = false;
    bool strict_vulkan = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if ((arg == "--out" || arg == "--json") && i + 1 < argc) {
            report_path = argv[++i];
            report_explicit = true;
        } else if (arg == "--verify-all") {
            verify_all = true;
        } else if (arg == "--vulkan-parity") {
            vulkan_parity = true;
        } else if (arg == "--strict-vulkan") {
            strict_vulkan = true;
            vulkan_parity = true;
        }
    }

    auto& pool = CCXThreadPool::global();
    std::cout << "=== Spectral-Stream-CPP v12.0 AVX2 + RDNA 2 Vulkan HPC Benchmark (`spectral-bench`) ===\n";
    std::cout << "Active CCX Threads: " << pool.num_threads()
              << (verify_all ? "  [MODE: --verify-all]" : "")
              << (vulkan_parity ? "  [MODE: --vulkan-parity]" : "")
              << (strict_vulkan ? "  [MODE: --strict-vulkan]" : "") << "\n\n";

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    bool all_checks_passed = true;

    // 1. AVX2 FWHT benchmark (N = 4096)
    double fwht_us = 0.0;
    {
        const size_t N = 4096;
        AlignedVec<float> vec(N);
        for (size_t i = 0; i < N; ++i) vec[i] = nd(rng);
        const int iters = verify_all ? 2000 : 10000;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) kernels::fwht_inplace_avx2(vec.data(), N, true);
        auto t1 = Clock::now();
        fwht_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        std::cout << std::fixed << std::setprecision(2)
                  << "  [1] AVX2 FWHT (N=4096)                    : " << fwht_us << " us\n";
    }

    // 2. TiledSherry M=1 vs M=4 DSpark Speculative Multi-Token Batching [2304 x 5120]
    double sherry_m1_gflops = 0.0, sherry_m4_gflops = 0.0, sherry_m4_speedup = 0.0;
    {
        const size_t M_rows = verify_all ? 512 : 2304;
        const size_t K_cols = verify_all ? 1024 : 5120;
        AlignedVec<float> W(M_rows * K_cols);
        for (size_t i = 0; i < W.size(); ++i) W[i] = nd(rng);
        auto packed = kernels::quantize_sherry_matrix(W.data(), M_rows, K_cols, true);
        auto tiled  = kernels::TiledSherryMatrix::from_packed(packed);

        AlignedVec<float> X4(4 * K_cols), Y4(4 * M_rows, 0.0f);
        for (float& v : X4) v = nd(rng);
        kernels::SherryActivationLut luts[4];
        for (int m = 0; m < 4; ++m) kernels::build_sherry_activation_lut(X4.data() + m * K_cols, K_cols, luts[m]);

        const int iters = 12;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            pool.parallel_for(tiled.row_tiles, [&](size_t s, size_t e, size_t) {
                kernels::gemv_sherry_tiled_avx2(tiled, luts[0], Y4.data(), s, e);
            });
        }
        auto t1 = Clock::now();
        double m1_sec = std::chrono::duration<double>(t1 - t0).count() / iters;
        sherry_m1_gflops = (2.0 * M_rows * K_cols) / (m1_sec * 1e9);

        auto t2 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            pool.parallel_for(tiled.row_tiles, [&](size_t s, size_t e, size_t) {
                kernels::gemm_sherry_tiled_m4_avx2(tiled, luts, Y4.data(), s, e);
            });
        }
        auto t3 = Clock::now();
        double m4_sec = std::chrono::duration<double>(t3 - t2).count() / iters;
        sherry_m4_gflops = (4.0 * 2.0 * M_rows * K_cols) / (m4_sec * 1e9);
        sherry_m4_speedup = sherry_m4_gflops / std::max(1e-6, sherry_m1_gflops);

        std::cout << "  [2] TiledSherry M=1 [" << M_rows << "x" << K_cols << "]           : "
                  << sherry_m1_gflops << " GFLOP/s (" << (m1_sec * 1e3) << " ms)\n"
                  << "  [3] TiledSherry M=4 DSpark Batch          : " << sherry_m4_gflops << " GFLOP/s ("
                  << (m4_sec * 1e3) << " ms, " << sherry_m4_speedup << "x speedup)\n";
    }

    // 3. Branchless 8-Way AVX2 rANS Decode Throughput
    double rans_mbs = 0.0;
    {
        const size_t N = 262144;
        std::vector<uint8_t> src(N), dst(N);
        for (size_t i = 0; i < N; ++i) {
            uint32_t r = rng() & 15u;
            src[i] = static_cast<uint8_t>((r < 9) ? 1u : ((r < 13) ? 2u : (r < 15 ? 0u : 3u)));
        }
        auto enc = kernels::rans_encode_8way(src.data(), N, 16);
        kernels::RansModel model;
        model.alphabet_size = enc.alphabet_size;
        model.freq = enc.freq;
        model.build_decode_tables();

        const int iters = verify_all ? 25 : 100;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) kernels::rans_decode_8way_avx2_fast(enc, model, dst.data());
        auto t1 = Clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        rans_mbs = (static_cast<double>(N) * iters) / (sec * 1e6);
        const bool rans_ok = (dst == src);
        if (verify_all && !rans_ok) all_checks_passed = false;
        std::cout << "  [4] Branchless 8-Way rANS Decode          : " << rans_mbs << " MB/s (ratio="
                  << (static_cast<double>(N) / static_cast<double>(enc.serialized_nbytes())) << "x"
                  << (verify_all ? (rans_ok ? ", EXACT" : ", MISMATCH") : "") << ")\n";
    }

    // 4. AVX2 vpshufb 2-Bit Polar KV Attention vs Scalar (T=512, D=128)
    double kv_avx2_us = 0.0, kv_speedup = 1.0;
    {
        const size_t D = 128, T = 512;
        compression::KvPolar2BitCache kv(D, T);
        AlignedVec<float> k(D), v(D), q(D);
        for (size_t t = 0; t < T; ++t) {
            for (size_t d = 0; d < D; ++d) { k[d] = nd(rng); v[d] = nd(rng); }
            kv.append_token(k.data(), v.data());
        }
        for (size_t d = 0; d < D; ++d) q[d] = nd(rng);
        std::vector<float> sc(T);

        const int iters = verify_all ? 100 : 300;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) kv.score_queries_compressed_scalar(q.data(), sc.data());
        auto t1 = Clock::now();
        double scalar_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

        auto t2 = Clock::now();
        for (int i = 0; i < iters; ++i) kv.score_queries_compressed(q.data(), sc.data());
        auto t3 = Clock::now();
        kv_avx2_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / iters;
        kv_speedup = scalar_us / std::max(1e-6, kv_avx2_us);
        std::cout << "  [5] AVX2 vpshufb 2-Bit KV Attn (T=512)    : " << kv_avx2_us << " us (" << kv_speedup << "x vs scalar)\n";
    }

    // 5. Fused RMSNorm + RHT(64) & mHC Sinkhorn-20 (D=5120)
    double fused_rms_us = 0.0, mhc_us = 0.0;
    {
        const size_t D = 5120;
        AlignedVec<float> x(D), w(D, 1.0f), y(D);
        for (float& v : x) v = nd(rng);
        const int iters = verify_all ? 1000 : 5000;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) kernels::fused_rmsnorm_rht_avx2(x.data(), w.data(), y.data(), D, 0x1234ULL);
        auto t1 = Clock::now();
        fused_rms_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

        AlignedVec<float> s_in(4 * D, 0.1f), s_out(4 * D, 0.0f);
        float H[16] = {2,0,0,0, 0,2,0,0, 0,0,2,0, 0,0,0,2};
        const int m_iters = verify_all ? 400 : 2000;
        auto t2 = Clock::now();
        for (int i = 0; i < m_iters; ++i) {
            float Hc[16]; std::memcpy(Hc, H, sizeof(H));
            kernels::mhc_sinkhorn20_mix_avx2(Hc, s_in.data(), s_out.data(), D, 20);
        }
        auto t3 = Clock::now();
        mhc_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / m_iters;
        std::cout << "  [6] Fused RMSNorm + RHT(64) (D=5120)      : " << fused_rms_us << " us\n"
                  << "  [7] AVX2 mHC Sinkhorn-20 4-Stream (D=5120): " << mhc_us << " us\n";
    }

    // 6. AVX2 SpectralCurvature-4bit Optimizer Step
    double opt_ms = 0.0;
    {
        const size_t N = 262144;
        AlignedVec<float> p(N, 0.1f), g(N, 0.01f);
        finetune::SpectralCurvature4BitState st;
        st.init(N);
        const int iters = verify_all ? 10 : 50;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) st.step(p.data(), g.data(), 0.01f);
        auto t1 = Clock::now();
        opt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        std::cout << "  [8] AVX2 SpectralCurvature-4bit (256K p)  : " << opt_ms << " ms/step (7.5x RAM saving)\n";
    }

    // 7. Vulkan RDNA 2 Wave32 Occupancy & PCIe 3.0 x8 DMA Staging Ring
    double dma_gbs = 0.0, lds_occ = 0.0;
    {
        runtime::VkRdna2Context vk(4ULL * 1024ULL * 1024ULL);
        auto spec = runtime::VkRdna2Context::plan_rdna2_gemv_dispatch("iq4_nl_gemv", 5120, 4, 8192, 48);
        lds_occ = runtime::VkRdna2Context::estimate_rdna2_lds_occupancy(spec.lds_bytes, 4);

        AlignedVec<uint8_t> payload(2ULL * 1024ULL * 1024ULL, 0xA5);
        const int iters = verify_all ? 25 : 100;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            size_t slot = vk.dma_ring().acquire_write_slot();
            vk.dma_ring().stage_h2d(slot, payload.data(), payload.size());
        }
        auto t1 = Clock::now();
        dma_gbs = (static_cast<double>(payload.size()) * iters) / (std::chrono::duration<double>(t1 - t0).count() * 1e9);
        std::cout << "  [9] RDNA 2 Wave32 LDS Occupancy / DMA Ring: " << (lds_occ * 100.0) << "% CU occ | "
                  << dma_gbs << " GB/s host staging\n";
    }

    // 8. Hardware SSE4.2 CRC32C Throughput (C++20 -Werror=volatile clean!)
    double crc32c_gbs = 0.0;
    {
        AlignedVec<uint8_t> buf(16ULL * 1024ULL * 1024ULL, 0x5Au);
        const int iters = verify_all ? 8 : 20;
        uint32_t sink = 0u;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) sink ^= io::crc32c_compute(buf.data(), buf.size());
        auto t1 = Clock::now();
        volatile uint32_t sink_guard = sink;
        (void)sink_guard;
        crc32c_gbs = (static_cast<double>(buf.size()) * iters) / (std::chrono::duration<double>(t1 - t0).count() * 1e9);
        std::cout << " [10] Hardware SSE4.2 CRC32C (16 MB)        : " << crc32c_gbs << " GB/s\n";
    }

    // 9. AVX2 24D Leech Lattice LLVQ Mode 1 GEMV + Live RX 6600 Vulkan 1.3 Benchmark
    double leech24_cpu_gflops = 0.0, leech24_gpu_gbs = 0.0, leech24_gpu_max_diff = -1.0;
    std::string gpu_device_name = "CPU-Only";
    {
        const uint32_t M = verify_all ? 512u : 2304u;
        const uint32_t N = verify_all ? 1024u : 5120u;
        AlignedVec<float> W(static_cast<size_t>(M) * N);
        for (float& v : W) v = nd(rng);
        auto l24 = kernels::quantize_leech24_matrix(W.data(), M, N, 1u);
        AlignedVec<float> x(N), y_cpu(M, 0.0f);
        for (float& v : x) v = nd(rng);

        const int iters = 16;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            pool.parallel_for(M, [&](size_t r0, size_t r1, size_t) {
                kernels::gemv_leech24_avx2(l24, x.data(), y_cpu.data(),
                                           static_cast<uint32_t>(r0), static_cast<uint32_t>(r1));
            });
        }
        auto t1 = Clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count() / iters;
        leech24_cpu_gflops = (2.0 * M * N) / (sec * 1e9);
        std::cout << " [11] AVX2 24D Leech-24 GEMV [" << M << "x" << N << "]     : " << leech24_cpu_gflops
                  << " GFLOP/s (" << (sec * 1e3) << " ms, " << (l24.serialized_nbytes() / (1024.0 * 1024.0)) << " MB)\n";

#ifdef SPECTRAL_HAS_VULKAN
        runtime::VkRdna2Context vk(4ULL * 1024ULL * 1024ULL);
        gpu_device_name = vk.caps().device_name;
        if (vk.has_physical_gpu()) {
            const std::string spv_path = locate_or_compile_spv("leech24_gemv");
            tesseract::KernelEvidenceRecord ev{};
            if (vk.register_leech24_pipeline(spv_path, ev)) {
                const auto& gtab = kernels::Golay24Table::instance().codewords;
                const uint64_t pk_sz = ((l24.packed_blocks.size() + 7u) & ~size_t(3u));
                runtime::GpuBuffer b_pk{}, b_pk_stg{}, b_sc{}, b_gl{}, b_x{}, b_y{};
                const VkMemoryPropertyFlags host_vis =
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                const VkMemoryPropertyFlags dev_loc = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                const VkBufferUsageFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
                if (vk.create_buffer(pk_sz, ssbo | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dev_loc, b_pk) &&
                    vk.create_buffer(pk_sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_vis, b_pk_stg) &&
                    vk.create_buffer(16, ssbo, host_vis, b_sc) &&
                    vk.create_buffer(gtab.size() * sizeof(uint32_t), ssbo, host_vis, b_gl) &&
                    vk.create_buffer(N * sizeof(float), ssbo, host_vis, b_x) &&
                    vk.create_buffer(M * sizeof(float), ssbo, host_vis, b_y)) {
                    std::memset(b_pk_stg.mapped, 0, pk_sz);
                    std::memcpy(b_pk_stg.mapped, l24.packed_blocks.data(), l24.packed_blocks.size());
                    std::memcpy(b_gl.mapped, gtab.data(), gtab.size() * sizeof(uint32_t));
                    std::memcpy(b_x.mapped, x.data(), N * sizeof(float));
                    vk.submit_dma_copy(b_pk_stg.buffer, b_pk.buffer, pk_sz, 0, 1, true);
                    runtime::VkRdna2Context::Leech24PushConsts pc{};
                    pc.rows = M; pc.cols = N; pc.blocks_per_row = l24.blocks_per_row;
                    pc.mode = 1u; pc.batch_m = 1u;
                    const uint32_t gx = (M + 7u) / 8u;
                    const std::vector<VkBuffer> bufs{b_pk.buffer, b_sc.buffer, b_gl.buffer, b_x.buffer, b_y.buffer};
                    vk.dispatch_compute("leech24_gemv_v11", bufs, &pc, sizeof(pc), gx, 1, 1, 1, 2, b_pk.buffer);
                    vk.wait_timeline(2);
                    const float* y_gpu = static_cast<const float*>(b_y.mapped);
                    double max_diff = 0.0;
                    for (uint32_t r = 0; r < M; ++r) max_diff = std::max<double>(max_diff, std::abs(y_gpu[r] - y_cpu[r]));
                    leech24_gpu_max_diff = max_diff;
                    const int g_iters = 200;
                    auto gt0 = Clock::now();
                    vk.begin_compute_batch(0);
                    for (int k = 0; k < g_iters; ++k) {
                        vk.record_compute_dispatch(0, "leech24_gemv_v11", bufs, &pc, sizeof(pc), gx, 1, 1);
                    }
                    vk.submit_compute_batch(0, 2, 3);
                    vk.wait_timeline(3);
                    auto gt1 = Clock::now();
                    const double g_sec = std::chrono::duration<double>(gt1 - gt0).count() / g_iters;
                    leech24_gpu_gbs = static_cast<double>(l24.serialized_nbytes()) / (g_sec * 1e9);
                    std::cout << " [12] LIVE RX 6600 Vulkan 1.3 Leech-24 GEMV : "
                              << leech24_gpu_gbs << " GB/s (" << (g_sec * 1e3) << " ms/matvec, max_diff="
                              << std::scientific << std::setprecision(2) << leech24_gpu_max_diff
                              << std::fixed << std::setprecision(2) << ", " << gpu_device_name << ")\n";
                }
                vk.destroy_buffer(b_pk); vk.destroy_buffer(b_pk_stg); vk.destroy_buffer(b_sc);
                vk.destroy_buffer(b_gl); vk.destroy_buffer(b_x);      vk.destroy_buffer(b_y);
            }
        }
#endif
    }

    // 10. v12.0 QAW1 (Ridge-Q-AWSVD v12) AVX2 GEMV + Wire Round-Trip + Scalar Parity
    double qaw1_us = 0.0, qaw1_gflops = 0.0, qaw1_max_diff = 0.0;
    {
        const uint32_t M = 256u, N = 256u, T = 32u;
        AlignedVec<float> W(static_cast<size_t>(M) * N), X_cal(static_cast<size_t>(T) * N);
        AlignedVec<float> x(N), y_avx(M, 0.0f), y_ref(M, 0.0f);
        for (float& v : W) v = nd(rng);
        for (float& v : X_cal) v = nd(rng);
        for (float& v : x) v = nd(rng);

        ops::QawFitConfig qcfg{};
        qcfg.fast_mode = true;
        const size_t budget = (static_cast<size_t>(M) * N * 2u) / 16u;
        auto qaw = ops::QawLinearOp::fit(W.data(), M, N, X_cal.data(), T, budget, qcfg);
        const auto wire = qaw.serialize();
        ops::QawLinearOp qaw_dec;
        const bool dec_ok = qaw_dec.deserialize(wire.data(), wire.size());

        AlignedBumpArena arena(2ULL * 1024ULL * 1024ULL);
        qaw_dec.gemv_scalar(x.data(), y_ref.data());
        const int iters = 200;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            arena.reset();
            qaw_dec.gemv_avx2(x.data(), y_avx.data(), &arena);
        }
        auto t1 = Clock::now();
        qaw1_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        qaw1_gflops = (2.0 * M * N) / (qaw1_us * 1e3);
        for (uint32_t r = 0; r < M; ++r) {
            qaw1_max_diff = std::max<double>(qaw1_max_diff, std::abs(y_avx[r] - y_ref[r]));
        }
        const bool ok = dec_ok && qaw1_max_diff < 1e-4;
        if (verify_all && !ok) all_checks_passed = false;
        std::cout << " [13] v12.0 QAW1 AVX2 GEMV [256x256]        : " << qaw1_us << " us ("
                  << qaw1_gflops << " GFLOP/s, wire=" << wire.size() << " B, max_diff="
                  << std::scientific << std::setprecision(2) << qaw1_max_diff
                  << std::fixed << std::setprecision(2) << (ok ? ", PASS" : ", FAIL") << ")\n";
    }

    // 11. v12.0 QAWM (Shared-Basis MoE) AVX2 GEMV + Wire Round-Trip + Scalar Parity
    double qawm_us = 0.0, qawm_gflops = 0.0, qawm_max_diff = 0.0;
    {
        const uint32_t E = 4u, M = 128u, N = 128u, T = 24u;
        std::vector<AlignedVec<float>> exps(E, AlignedVec<float>(static_cast<size_t>(M) * N));
        std::vector<const float*> eptrs(E, nullptr);
        for (uint32_t e = 0; e < E; ++e) {
            for (float& v : exps[e]) v = nd(rng);
            eptrs[e] = exps[e].data();
        }
        AlignedVec<float> X_cal(static_cast<size_t>(T) * N), x(N), y_avx(M, 0.0f), y_ref(M, 0.0f);
        for (float& v : X_cal) v = nd(rng);
        for (float& v : x) v = nd(rng);

        ops::QawmFitConfig mcfg{};
        mcfg.moe_mode = ops::QawmMoeMode::SubQAWM;
        mcfg.num_clusters = 2u;
        mcfg.basis_rank = 32u;
        mcfg.core_qaw_cfg.fast_mode = true;
        const size_t pool_budget = (static_cast<size_t>(E) * M * N * 2u) / 16u;
        auto moe = ops::QawmPoolOp::fit(eptrs, M, N, X_cal.data(), T, pool_budget, mcfg);
        const auto wire = moe.serialize();
        ops::QawmPoolOp moe_dec;
        const bool dec_ok = moe_dec.deserialize(wire.data(), wire.size());

        AlignedBumpArena arena(2ULL * 1024ULL * 1024ULL);
        moe_dec.forward_expert_gemv_scalar(0u, x.data(), y_ref.data());
        const int iters = 200;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            arena.reset();
            moe_dec.forward_expert_gemv_avx2(0u, x.data(), y_avx.data(), &arena);
        }
        auto t1 = Clock::now();
        qawm_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        qawm_gflops = (2.0 * M * N) / (qawm_us * 1e3);
        for (uint32_t r = 0; r < M; ++r) {
            qawm_max_diff = std::max<double>(qawm_max_diff, std::abs(y_avx[r] - y_ref[r]));
        }
        const bool ok = dec_ok && qawm_max_diff < 1e-4;
        if (verify_all && !ok) all_checks_passed = false;
        std::cout << " [14] v12.0 QAWM MoE AVX2 GEMV [4x128x128]  : " << qawm_us << " us ("
                  << qawm_gflops << " GFLOP/s, wire=" << wire.size() << " B, max_diff="
                  << std::scientific << std::setprecision(2) << qawm_max_diff
                  << std::fixed << std::setprecision(2) << (ok ? ", PASS" : ", FAIL") << ")\n";
    }

    // 12. v12.0 MPO2 (Activation-Whitened MERA-MPO) AVX2 GEMV + Wire Round-Trip + Scalar Parity
    double mpo2_us = 0.0, mpo2_gflops = 0.0, mpo2_max_diff = 0.0;
    {
        const uint32_t M = 128u, N = 128u, T = 24u;
        AlignedVec<float> W(static_cast<size_t>(M) * N), X_cal(static_cast<size_t>(T) * N);
        AlignedVec<float> x(N), y_avx(M, 0.0f), y_ref(M, 0.0f);
        for (float& v : W) v = nd(rng);
        for (float& v : X_cal) v = nd(rng);
        for (float& v : x) v = nd(rng);

        ops::Mpo2Config mcfg{};
        mcfg.bond_dim = 8u;
        auto mpo = ops::WhitenedMpoOp::fit(W.data(), M, N, X_cal.data(), T, mcfg);
        const auto wire = mpo.serialize();
        ops::WhitenedMpoOp mpo_dec;
        const bool dec_ok = ops::WhitenedMpoOp::deserialize(wire.data(), wire.size(), mpo_dec);

        ops::mpo2_gemv_scalar_ref(mpo_dec, x.data(), y_ref.data());
        const int iters = 200;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) ops::mpo2_gemv_avx2(mpo_dec, x.data(), y_avx.data());
        auto t1 = Clock::now();
        mpo2_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        mpo2_gflops = (2.0 * M * N) / (mpo2_us * 1e3);
        for (uint32_t r = 0; r < M; ++r) {
            mpo2_max_diff = std::max<double>(mpo2_max_diff, std::abs(y_avx[r] - y_ref[r]));
        }
        const bool ok = dec_ok && mpo2_max_diff < 1e-4;
        if (verify_all && !ok) all_checks_passed = false;
        std::cout << " [15] v12.0 MPO2 AVX2 GEMV [128x128, chi=8] : " << mpo2_us << " us ("
                  << mpo2_gflops << " GFLOP/s, wire=" << wire.size() << " B, max_diff="
                  << std::scientific << std::setprecision(2) << mpo2_max_diff
                  << std::fixed << std::setprecision(2) << (ok ? ", PASS" : ", FAIL") << ")\n";
    }

    // 13. v12.0 RevDEQ (Reversible Equilibrium Loop) AVX2 Forward + Exact Inversion Parity
    double revdeq_us = 0.0, revdeq_max_diff = 0.0, revdeq_inv_err = 0.0;
    {
        const uint32_t D = 64u, F = 128u, L = 2u, T = 8u;
        std::vector<AlignedVec<float>> qkv(L, AlignedVec<float>(static_cast<size_t>(D) * D));
        std::vector<AlignedVec<float>> wo(L, AlignedVec<float>(static_cast<size_t>(D) * D));
        std::vector<AlignedVec<float>> w1(L, AlignedVec<float>(static_cast<size_t>(F) * D));
        std::vector<AlignedVec<float>> w3(L, AlignedVec<float>(static_cast<size_t>(F) * D));
        std::vector<AlignedVec<float>> w2(L, AlignedVec<float>(static_cast<size_t>(D) * F));
        std::vector<AlignedVec<float>> ln1(L, AlignedVec<float>(D, 1.0f));
        std::vector<AlignedVec<float>> ln2(L, AlignedVec<float>(D, 1.0f));
        std::vector<physics::RevDeqLayerWeights> layers(L);
        for (uint32_t l = 0; l < L; ++l) {
            for (float& v : qkv[l]) v = nd(rng);
            for (float& v : wo[l])  v = nd(rng);
            for (float& v : w1[l])  v = nd(rng);
            for (float& v : w3[l])  v = nd(rng);
            for (float& v : w2[l])  v = nd(rng);
            layers[l].attn_qkv = qkv[l].data(); layers[l].qkv_rows = D;
            layers[l].attn_o   = wo[l].data();
            layers[l].ffn_gate = w1[l].data();
            layers[l].ffn_up   = w3[l].data();
            layers[l].ffn_down = w2[l].data();
            layers[l].ln1_w    = ln1[l].data();
            layers[l].ln2_w    = ln2[l].data();
            layers[l].is_rmsnorm = true;
        }
        AlignedVec<float> x_cal(static_cast<size_t>(T) * D);
        for (float& v : x_cal) v = nd(rng);

        physics::RevDeqFitConfig rcfg{};
        rcfg.num_groups = 1u;
        rcfg.target_ratio = 500.0;
        rcfg.stars_rank = 4u;
        rcfg.distill_epochs = 2u;
        rcfg.batch_tokens = T;
        rcfg.fast_mode = true;

        auto rdeq = physics::RevDeqModel::fit_from_layers(layers, D, F, x_cal.data(), T, rcfg, pool);
        const auto wire = rdeq.serialize();
        physics::RevDeqModel rdeq_dec;
        const bool dec_ok = rdeq_dec.deserialize(wire.data(), wire.size());

        AlignedBumpArena arena(2ULL * 1024ULL * 1024ULL);
        AlignedVec<float> y_avx(D, 0.0f), y_ref(D, 0.0f);
        rdeq_dec.forward(x_cal.data(), y_ref.data(), 1u, arena, false);
        const int iters = 50;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            arena.reset();
            rdeq_dec.forward(x_cal.data(), y_avx.data(), 1u, arena, true);
        }
        auto t1 = Clock::now();
        revdeq_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        for (uint32_t i = 0; i < D; ++i) {
            revdeq_max_diff = std::max<double>(revdeq_max_diff, std::abs(y_avx[i] - y_ref[i]));
        }

        // Exact algebraic inversion check on group 0
        std::vector<float> yK, zK, y0_rec(D, 0.0f), z0_rec(D, 0.0f);
        if (!rdeq_dec.groups.empty()) {
            arena.reset();
            rdeq_dec.groups[0].forward_group(x_cal.data(), y_avx.data(), 1u, arena, true, &yK, &zK);
            arena.reset();
            rdeq_dec.groups[0].invert_group(x_cal.data(), yK.data(), zK.data(), y0_rec.data(), z0_rec.data(), 1u, arena, true);
            for (uint32_t i = 0; i < D; ++i) {
                revdeq_inv_err = std::max<double>(revdeq_inv_err, std::abs(y0_rec[i] - x_cal[i]));
                revdeq_inv_err = std::max<double>(revdeq_inv_err, std::abs(z0_rec[i] - x_cal[i]));
            }
        }
        const bool ok = dec_ok && revdeq_max_diff < 1e-4 && revdeq_inv_err < 1e-4;
        if (verify_all && !ok) all_checks_passed = false;
        std::cout << " [16] v12.0 RevDEQ AVX2 Forward [D=64, 2L]  : " << revdeq_us << " us (wire="
                  << wire.size() << " B, avx_diff=" << std::scientific << std::setprecision(2) << revdeq_max_diff
                  << ", inv_err=" << revdeq_inv_err << std::fixed << std::setprecision(2)
                  << (ok ? ", PASS" : ", FAIL") << ")\n";
    }

    // 14. --verify-all: CodecRegistry 0..27 Uniform Dispatch Audit
    size_t registry_verified = 0;
    if (verify_all) {
        const uint32_t M = 32u, N = 64u;
        AlignedVec<float> W(static_cast<size_t>(M) * N), x(N), y(M, 0.0f);
        for (float& v : W) v = nd(rng);
        for (float& v : x) v = nd(rng);

        bool reg_ok = true;
        // Verify all 28 format slots have non-empty names/magics
        for (uint8_t id = 0; id < static_cast<uint8_t>(io::CodecRegistry::kFormatCount); ++id) {
            const auto fmt = static_cast<CompressionFormat>(id);
            if (io::CodecRegistry::format_name(fmt) == "UNKNOWN" ||
                io::CodecRegistry::wire_magic(fmt) == "UNKN") {
                reg_ok = false;
            }
        }
        // Round-trip key Tier-1/2 codecs via CodecRegistry
        const std::array<CompressionFormat, 10> kProbeFormats = {
            CompressionFormat::RAW_FP32,
            CompressionFormat::FP16_RAW,
            CompressionFormat::IQ4_NL_RDNA2,
            CompressionFormat::SHERRY_3_4_TERNARY,
            CompressionFormat::LEECH24_LLVQ,
            CompressionFormat::QAW_V12,
            CompressionFormat::QAWM_MOE_V12,
            CompressionFormat::MPO2_WHITENED,
            CompressionFormat::GOLAY_24_12_SYNDROME,
            CompressionFormat::HADAMARD_32_SYNDROME
        };
        io::CodecEncodeParams ep{};
        ep.target_ratio = 8.0;
        ep.bond_dim = 4u;
        ep.fast_mode = true;
        AlignedBumpArena arena(1024ULL * 1024ULL);
        for (CompressionFormat fmt : kProbeFormats) {
            std::vector<uint8_t> wire;
            io::DecodedCodecHandle h;
            std::vector<float> w_rec;
            const bool ok = io::CodecRegistry::encode_matrix(fmt, W.data(), M, N, ep, wire) &&
                            io::CodecRegistry::deserialize_from_bytes(fmt, M, N, wire, h) &&
                            io::CodecRegistry::gemv_avx2(h, x.data(), y.data(), &arena) &&
                            io::CodecRegistry::reconstruct_f32(h, w_rec) &&
                            w_rec.size() == static_cast<size_t>(M) * N;
            if (ok) ++registry_verified;
            else reg_ok = false;
        }
        // Confirm REAP_DESTRUCTIVE fails closed
        std::vector<uint8_t> reap_wire;
        if (io::CodecRegistry::encode_matrix(CompressionFormat::REAP_DESTRUCTIVE, W.data(), M, N, ep, reap_wire)) {
            reg_ok = false;
        }
        if (!reg_ok) all_checks_passed = false;
        std::cout << " [17] CodecRegistry 0..27 Uniform Audit     : " << registry_verified << "/"
                  << kProbeFormats.size() << " round-trip codecs + REAP fail-closed ("
                  << (reg_ok ? "PASS" : "FAIL") << ")\n";
    }

    // 15. --vulkan-parity: Live RX 6600 RDNA 2 Hardware Parity Suite (qaw_unified, qawm_moe_swiglu, usla_v2, mega_mhc)
    VulkanParityReport vk_par{};
    if (vulkan_parity) {
        run_vulkan_parity_suite(rng, vk_par);
        if (vk_par.executed) {
            gpu_device_name = vk_par.device_name;
            if (!vk_par.all_passed) all_checks_passed = false;
        } else if (strict_vulkan) {
            std::cerr << "[FAIL] --strict-vulkan enabled but Vulkan parity was skipped (no physical Vulkan GPU).\n";
            all_checks_passed = false;
        }
    }
    const bool vulkan_parity_passed = vk_par.executed && vk_par.all_passed;
    const char* vulkan_parity_status = vk_par.executed
        ? (vk_par.all_passed ? "PASSED" : "FAILED")
        : "SKIPPED_NO_VULKAN_GPU";

    std::ofstream jf(report_path);
    if (!jf) {
        if (report_explicit) {
            std::cerr << "[ERROR] Failed to open JSON report output path for writing: " << report_path << "\n";
            return 1;
        }
    } else {
        jf << std::fixed << std::setprecision(3)
           << "{\n"
           << "  \"version\": \"v12.0\",\n"
           << "  \"threads\": " << pool.num_threads() << ",\n"
           << "  \"gpu_device\": \"" << gpu_device_name << "\",\n"
           << "  \"verify_all_passed\": " << (all_checks_passed ? "true" : "false") << ",\n"
           << "  \"avx2_fwht_4096_us\": " << fwht_us << ",\n"
           << "  \"tiled_sherry_m1_gflops\": " << sherry_m1_gflops << ",\n"
           << "  \"tiled_sherry_m4_gflops\": " << sherry_m4_gflops << ",\n"
           << "  \"tiled_sherry_m4_speedup\": " << sherry_m4_speedup << ",\n"
           << "  \"branchless_rans_decode_mbs\": " << rans_mbs << ",\n"
           << "  \"kv_polar2_avx2_t512_us\": " << kv_avx2_us << ",\n"
           << "  \"kv_polar2_avx2_speedup\": " << kv_speedup << ",\n"
           << "  \"fused_rmsnorm_rht_5120_us\": " << fused_rms_us << ",\n"
           << "  \"mhc_sinkhorn20_5120_us\": " << mhc_us << ",\n"
           << "  \"spectral_curvature_4bit_256k_ms\": " << opt_ms << ",\n"
           << "  \"rdna2_wave32_lds_occupancy\": " << lds_occ << ",\n"
           << "  \"pcie_dma_ring_staging_gbs\": " << dma_gbs << ",\n"
           << "  \"hw_sse42_crc32c_gbs\": " << crc32c_gbs << ",\n"
           << "  \"avx2_leech24_gflops\": " << leech24_cpu_gflops << ",\n"
           << "  \"vulkan_rdna2_leech24_gbs\": " << leech24_gpu_gbs << ",\n"
           << "  \"vulkan_rdna2_leech24_max_diff\": " << leech24_gpu_max_diff << ",\n"
           << "  \"v12_qaw1_256x256_us\": " << qaw1_us << ",\n"
           << "  \"v12_qaw1_gflops\": " << qaw1_gflops << ",\n"
           << "  \"v12_qaw1_max_diff\": " << std::scientific << std::setprecision(3) << qaw1_max_diff << std::fixed << ",\n"
           << "  \"v12_qawm_128x128_us\": " << qawm_us << ",\n"
           << "  \"v12_qawm_gflops\": " << qawm_gflops << ",\n"
           << "  \"v12_qawm_max_diff\": " << std::scientific << std::setprecision(3) << qawm_max_diff << std::fixed << ",\n"
           << "  \"v12_mpo2_128x128_us\": " << mpo2_us << ",\n"
           << "  \"v12_mpo2_gflops\": " << mpo2_gflops << ",\n"
           << "  \"v12_mpo2_max_diff\": " << std::scientific << std::setprecision(3) << mpo2_max_diff << std::fixed << ",\n"
           << "  \"v12_revdeq_64d_us\": " << revdeq_us << ",\n"
           << "  \"v12_revdeq_max_diff\": " << std::scientific << std::setprecision(3) << revdeq_max_diff << ",\n"
           << "  \"v12_revdeq_inv_err\": " << revdeq_inv_err << std::fixed << ",\n"
           << "  \"vulkan_parity_executed\": " << (vk_par.executed ? "true" : "false") << ",\n"
           << "  \"vulkan_parity_skipped\": " << (vk_par.skipped ? "true" : "false") << ",\n"
           << "  \"vulkan_parity_passed\": " << (vulkan_parity_passed ? "true" : "false") << ",\n"
           << "  \"vulkan_parity_status\": \"" << vulkan_parity_status << "\",\n"
           << "  \"vulkan_pipelines_registered\": " << vk_par.pipelines_registered << ",\n"
           << "  \"vulkan_qaw_unified_us\": " << vk_par.qaw_us << ",\n"
           << "  \"vulkan_qaw_unified_max_diff\": " << std::scientific << std::setprecision(3) << vk_par.qaw_max_diff << std::fixed << ",\n"
           << "  \"vulkan_qawm_moe_swiglu_us\": " << vk_par.qawm_moe_us << ",\n"
           << "  \"vulkan_qawm_moe_swiglu_max_diff\": " << std::scientific << std::setprecision(3) << vk_par.qawm_moe_max_diff << std::fixed << ",\n"
           << "  \"vulkan_usla_v2_us\": " << vk_par.usla_v2_us << ",\n"
           << "  \"vulkan_usla_v2_max_diff\": " << std::scientific << std::setprecision(3) << vk_par.usla_v2_max_diff << std::fixed << ",\n"
           << "  \"vulkan_mega_mhc_us\": " << vk_par.mega_mhc_us << ",\n"
           << "  \"vulkan_mega_mhc_max_diff\": " << std::scientific << std::setprecision(3) << vk_par.mega_mhc_max_diff << std::fixed << ",\n"
           << "  \"vulkan_csa2_fp4_attn_us\": " << vk_par.csa2_attn_us << ",\n"
           << "  \"vulkan_csa2_fp4_attn_max_diff\": " << std::scientific << std::setprecision(3) << vk_par.csa2_attn_max_diff << std::fixed << ",\n"
           << "  \"vulkan_littlebit2_us\": " << vk_par.littlebit2_us << ",\n"
           << "  \"vulkan_littlebit2_max_diff\": " << std::scientific << std::setprecision(3) << vk_par.littlebit2_max_diff << std::fixed << "\n"
           << "}\n";
    }

    if (verify_all) {
        std::cout << "\n=== --verify-all SUMMARY: " << (all_checks_passed ? "ALL PASSED" : "FAILED") << " ===\n";
    }
    return all_checks_passed ? 0 : 1;
}
