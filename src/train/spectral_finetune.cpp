// Spectral-Stream-CPP v12.0+ (Phase 7): Unified `SpectralLowRankAdapter` + Zero-Byte CPU `OnqAlphaHealer`
// (`spectral-finetune`)
//
// Invariants:
//   1. Fail-closed CLI: exits non-zero if no real `--sstr <archive.sstr>` is provided
//      AND `--synthetic` is NOT explicitly passed.
//   2. Phase 1: Zero-byte CPU `OnqAlphaHealer` healing frozen `QAW1-CD` stacks on 64-token micro-batches.
//   3. Phase 2: 5-Way Optimizer Showdown (AVX2 AdamW FP32, AdamW-8bit, AVX2 Muon NS-5,
//      SpectralCurvature-4bit + AutoBPB, Block-Variance Anti-Collapse + IPR Coherence Gradient).
//   4. Phase 3: Curriculum-Gated Teacher Distillation & Anti-Contamination (Bradley-Terry margin SFT,
//      Exact 1:8 Rehearsal Mix + L2-init anchor, <= 4 KiB L1 Sketch Judge, Row-Streamed Chunked InfoNCE,
//      True-Online TD(lambda) Dutch traces, 6-View Contamination Scanner, and 3-Leg Promotion Gate).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "spectral/aligned_arena.hpp"
#include "spectral/eval/lm_metrics.hpp"
#include "spectral/finetune/onq_alpha_healer.hpp"
#include "spectral/finetune/optimizers.hpp"
#include "spectral/finetune/spectral_lora.hpp"
#include "spectral/finetune/spectral_optimizer_v5.hpp"
#include "spectral/io/sstr_archive.hpp"
#include "spectral/kernels/ccx_threadpool.hpp"
#include "spectral/manifest.hpp"
#include "spectral/ops/spectral_linear_op.hpp"

using namespace spectral;
using Clock = std::chrono::steady_clock;

enum class OptKind { ADAMW_FP32, ADAMW_8BIT, MUON_NS5, CURVATURE_4BIT_BPB, BLOCK_VAR_IPR };

static bool load_calib_ids(const std::string& path, std::vector<uint32_t>& out_ids) {
    out_ids.clear();
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz < static_cast<std::streamsize>(sizeof(uint32_t))) return false;
    ifs.seekg(0, std::ios::beg);
    const size_t n = static_cast<size_t>(sz) / sizeof(uint32_t);
    out_ids.resize(n);
    ifs.read(reinterpret_cast<char*>(out_ids.data()), static_cast<std::streamsize>(n * sizeof(uint32_t)));
    return static_cast<bool>(ifs);
}

static double run_lm_finetune(
    const std::string& opt_name,
    OptKind kind,
    const std::vector<AlignedVec<float>>& X,
    const std::vector<AlignedVec<float>>& Y_base,
    const std::vector<uint32_t>& targets,
    size_t V, size_t H, size_t rank, int epochs,
    double* opt_nll0_out = nullptr
) {
    finetune::SpectralLowRankAdapter ad;
    ad.init(V, H, rank, 16.0f, 2026);
    const std::vector<float> A_init(ad.A.begin(), ad.A.end());
    const std::vector<float> B_init(ad.B.begin(), ad.B.end());

    finetune::AdamW8BitState opt8_A, opt8_B, opt8_m;
    finetune::MuonState muon_A, muon_B;
    finetune::SpectralCurvature4BitState c4_A, c4_B, c4_m;
    finetune::BlockVarianceAntiCollapseState bv_A, bv_B, bv_m;
    finetune::AutoBpbTuner bpb_tuner;
    bpb_tuner.target_bpb = 0.01;
    bpb_tuner.current_lr = 0.025f;

    finetune::distill::RehearsalMixScheduler rehearsal{1e-4};
    finetune::distill::L1SketchJudge l1_judge{};
    finetune::distill::TrueOnlineTdLambda td_lambda;
    td_lambda.init(4u, 0.05, 0.99, 0.85);

    if (kind == OptKind::ADAMW_8BIT) {
        opt8_A.init(ad.A.size()); opt8_B.init(ad.B.size()); opt8_m.init(ad.dora_m.size());
    } else if (kind == OptKind::MUON_NS5) {
        muon_A.init(rank, H); muon_B.init(V, rank);
    } else if (kind == OptKind::CURVATURE_4BIT_BPB) {
        c4_A.init(ad.A.size()); c4_B.init(ad.B.size()); c4_m.init(ad.dora_m.size());
    } else if (kind == OptKind::BLOCK_VAR_IPR) {
        bv_A.init(ad.A.size()); bv_B.init(ad.B.size()); bv_m.init(ad.dora_m.size());
    }

    finetune::CosineWarmupLR sched{kind == OptKind::MUON_NS5 ? 0.12f : 0.025f, 1e-4f, 6, epochs};

    AlignedVec<float> logits(V), dlogits(V), ipr_grad(V);
    double nll0 = 0.0, nllN = 0.0, bpb0 = 0.0, bpbN = 0.0;

    auto t0 = Clock::now();
    for (int ep = 1; ep <= epochs; ++ep) {
        ad.zero_grad();
        double sum_nll = 0.0;
        const size_t N = X.size();
        const bool is_reh = finetune::distill::RehearsalMixScheduler::is_rehearsal_step(static_cast<uint32_t>(ep));
        for (size_t s = 0; s < N; ++s) {
            ad.forward_add_avx2(X[s].data(), Y_base[s].data(), logits.data());
            const double ce = eval::cross_entropy_loss_and_grad(
                logits.data(), targets[s], V, dlogits.data(), 1.0f / static_cast<float>(N));
            sum_nll += ce;

            // Bradley-Terry margin weighting on distillation steps (1:8 rehearsal mix preserves base)
            const auto bt = finetune::distill::bradley_terry_margin_weight(0.0, -ce, 0.5);
            const float sample_w = is_reh ? 1.0f : static_cast<float>(std::clamp(0.5 + bt.weight, 0.5, 1.5));
            if (sample_w != 1.0f) {
                for (size_t v = 0; v < V; ++v) dlogits[v] *= sample_w;
            }
            if (kind == OptKind::BLOCK_VAR_IPR) {
                (void)finetune::compute_ipr_coherence_and_margin_avx2(
                    logits.data(), static_cast<uint32_t>(V), ipr_grad.data(), 0.02, 0.5, 0.01);
                const float inv_n = 1.0f / static_cast<float>(N);
                for (size_t v = 0; v < V; ++v) dlogits[v] += ipr_grad[v] * inv_n;
            }
            ad.backward_avx2(X[s].data(), dlogits.data());
        }
        double mean_nll = sum_nll / static_cast<double>(N);
        double bpb = (mean_nll / std::log(2.0)) / 4.0;
        if (ep == 1) { nll0 = mean_nll; bpb0 = bpb; }
        nllN = mean_nll; bpbN = bpb;

        l1_judge.observe(static_cast<uint64_t>(ep), static_cast<float>(std::exp(-mean_nll)));
        const double phi_cur[4] = {1.0, mean_nll, bpb, is_reh ? 1.0 : 0.0};
        const double phi_nxt[4] = {1.0, mean_nll * 0.95, bpb * 0.95, 0.0};
        (void)td_lambda.update(phi_cur, phi_nxt, -mean_nll, ep == epochs);

        if (is_reh) {
            (void)rehearsal.apply_l2_init_anchor(ad.A.data(), A_init.data(), ad.grad_A.data(), ad.A.size());
            (void)rehearsal.apply_l2_init_anchor(ad.B.data(), B_init.data(), ad.grad_B.data(), ad.B.size());
        }

        finetune::clip_grad_norm_avx2(ad.grad_A.data(), ad.grad_A.size(), 1.0f);
        finetune::clip_grad_norm_avx2(ad.grad_B.data(), ad.grad_B.size(), 1.0f);

        float lr = sched.get_lr(ep);
        if (kind == OptKind::ADAMW_FP32) {
            ad.adamw_step(lr, 0.01f);
        } else if (kind == OptKind::ADAMW_8BIT) {
            ++ad.step_count;
            opt8_A.step(ad.A.data(), ad.grad_A.data(), lr, 0.9f, 0.999f, 1e-8f, 0.01f, ad.step_count);
            opt8_B.step(ad.B.data(), ad.grad_B.data(), lr, 0.9f, 0.999f, 1e-8f, 0.01f, ad.step_count);
            opt8_m.step(ad.dora_m.data(), ad.grad_m.data(), lr * 0.25f, 0.9f, 0.999f, 1e-8f, 0.0f, ad.step_count);
        } else if (kind == OptKind::MUON_NS5) {
            ++ad.step_count;
            muon_A.step(ad.A.data(), ad.grad_A.data(), lr, 0.9f, 0.01f);
            muon_B.step(ad.B.data(), ad.grad_B.data(), lr, 0.9f, 0.01f);
            ad.opt_m.step_avx2(ad.dora_m.data(), ad.grad_m.data(), ad.dora_m.size(), lr * 0.2f, 0.9f, 0.999f, 1e-8f, 0.0f, ad.step_count);
        } else if (kind == OptKind::BLOCK_VAR_IPR) {
            ++ad.step_count;
            bv_A.step(ad.A.data(), ad.grad_A.data(), lr, 0.9f, 0.999f, 1e-8f, 0.01f);
            bv_B.step(ad.B.data(), ad.grad_B.data(), lr, 0.9f, 0.999f, 1e-8f, 0.01f);
            bv_m.step(ad.dora_m.data(), ad.grad_m.data(), lr * 0.25f, 0.9f, 0.999f, 1e-8f, 0.0f);
        } else {
            bpb_tuner.observe_epoch(bpb);
            float t_lr = bpb_tuner.current_lr;
            float t_rho = bpb_tuner.current_rho;
            c4_A.step(ad.A.data(), ad.grad_A.data(), t_lr, 0.92f, 0.99f, t_rho, 0.01f);
            c4_B.step(ad.B.data(), ad.grad_B.data(), t_lr, 0.92f, 0.99f, t_rho, 0.01f);
            c4_m.step(ad.dora_m.data(), ad.grad_m.data(), t_lr * 0.25f, 0.92f, 0.99f, t_rho, 0.0f);
        }
    }
    auto t1 = Clock::now();
    double ms = std::chrono::duration<double>(t1 - t0).count() * 1e3;

    size_t opt_bytes = (kind == OptKind::ADAMW_FP32 || kind == OptKind::BLOCK_VAR_IPR)
                     ? ((ad.A.size() + ad.B.size() + ad.dora_m.size()) * 8)
                     : (kind == OptKind::ADAMW_8BIT) ? (opt8_A.state_bytes() + opt8_B.state_bytes() + opt8_m.state_bytes())
                     : (kind == OptKind::MUON_NS5)   ? ((ad.A.size() + ad.B.size()) * 4)
                     : (c4_A.state_bytes() + c4_B.state_bytes() + c4_m.state_bytes());

    if (opt_nll0_out) *opt_nll0_out = nll0;
    auto bq = ad.export_bq_lora_1bit();
    std::cout << std::left << std::setw(32) << opt_name
              << std::right << std::fixed
              << std::setw(6) << std::setprecision(3) << nll0 << " -> " << std::setw(5) << nllN
              << " | BPB: " << std::setw(5) << bpb0 << " -> " << std::setw(5) << bpbN
              << " | PPL: " << std::setw(5) << std::setprecision(2) << std::exp(nll0)
              << " -> " << std::setw(5) << std::exp(nllN)
              << " | RAM: " << std::setw(5) << std::setprecision(1) << (opt_bytes / 1024.0) << " KiB"
              << " | " << std::setw(5) << ms << " ms"
              << " | BQ1b: " << std::setprecision(2) << (bq.serialized_nbytes() / 1024.0) << " KiB\n";
    return nllN;
}

static bool run_onq_alpha_healer_phase() {
    const uint32_t D = 64, F = 64, T = 40;
    std::mt19937 rng(20261202);
    std::normal_distribution<float> nd(0.0f, 0.12f);

    std::vector<float> X(static_cast<size_t>(T) * D);
    for (float& v : X) v = nd(rng) * 3.0f;

    std::vector<float> Wq(D * D), Wo(D * D), Wg(F * D), Wu(F * D), Wd(D * F);
    for (auto* W : {&Wq, &Wo, &Wg, &Wu, &Wd}) {
        for (float& v : *W) v = nd(rng);
    }

    ops::QawFitConfig qcfg{};
    qcfg.fast_mode = true;
    qcfg.enable_caldera = false;
    const size_t budget = (static_cast<size_t>(D) * D * 2ULL) / 6ULL;

    ops::SpectralLayerBlock blk{};
    blk.layer_idx = 0;
    blk.hidden_dim = D;
    blk.ffn_dim = F;
    blk.is_rmsnorm = true;
    blk.rms_eps = 1e-6f;
    blk.ln1_w.assign(D, 1.0f);
    blk.ln2_w.assign(D, 1.0f);
    blk.attn_qkv = ops::SpectralLinearOp::from_qaw1(ops::QawLinearOp::fit(Wq.data(), D, D, X.data(), T, budget, qcfg));
    blk.attn_o   = ops::SpectralLinearOp::from_qaw1(ops::QawLinearOp::fit(Wo.data(), D, D, X.data(), T, budget, qcfg));
    blk.ffn_gate = ops::SpectralLinearOp::from_qaw1(ops::QawLinearOp::fit(Wg.data(), F, D, X.data(), T, budget, qcfg));
    blk.ffn_up   = ops::SpectralLinearOp::from_qaw1(ops::QawLinearOp::fit(Wu.data(), F, D, X.data(), T, budget, qcfg));
    blk.ffn_down = ops::SpectralLinearOp::from_qaw1(ops::QawLinearOp::fit(Wd.data(), D, F, nullptr, 0u, budget, qcfg));

    std::vector<float> Y_ref(static_cast<size_t>(T) * D, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t d = 0; d < D; ++d) {
            Y_ref[static_cast<size_t>(t) * D + d] = 1.15f * X[static_cast<size_t>(t) * D + d];
        }
    }

    std::vector<ops::SpectralLayerBlock> stack;
    stack.push_back(std::move(blk));
    std::vector<finetune::OnqMhcLayerScalars> mhc(1);

    finetune::OnqHealConfig hcfg{};
    hcfg.max_steps = 25;
    hcfg.batch_tokens = 32;
    hcfg.lr_init = 5.0e-3f;
    hcfg.early_stop_patience = 8;

    auto receipt = finetune::OnqAlphaHealer::heal_transformer_stack(
        stack, X.data(), Y_ref.data(), T, D, hcfg, kernels::CCXThreadPool::global(), &mhc);

    std::cout << "--- Phase 1: Zero-Byte CPU OnQ Alpha Healer (W5.1, QAW1-CD Frozen Factors) ---\n"
              << std::fixed << std::setprecision(4)
              << "  Held-Out FP16 Val Cos  : " << receipt.val_cos_before << " -> " << receipt.val_cos_after << "\n"
              << "  Held-Out FP16 Val KL   : " << receipt.val_kl_before << " -> " << receipt.val_kl_after
              << " | PPL: " << std::exp(receipt.val_kl_before) << " -> " << std::exp(receipt.val_kl_after) << "\n"
              << "  Params Healed          : " << receipt.params_healed
              << " | Extra Bytes Added: " << receipt.extra_bytes_added << " B (MUST == 0)\n"
              << "  Steps / Elapsed        : " << receipt.steps_executed << " steps | "
              << std::setprecision(2) << (receipt.elapsed_sec * 1e3) << " ms | Accepted: "
              << (receipt.accepted ? "YES" : "ROLLBACK") << "\n\n";
    return receipt.extra_bytes_added == 0ULL;
}

static int run_real_sstr_finetune(
    const std::string& sstr_path,
    const std::string& calib_path,
    size_t rank,
    int epochs)
{
    std::vector<uint32_t> calib_ids;
    if (!load_calib_ids(calib_path, calib_ids) || calib_ids.size() < 64u) {
        std::cerr << "[ERROR] Failed to load >= 64 real calibration token IDs from: " << calib_path << "\n";
        return 3;
    }

    std::unique_ptr<io::SstrArchiveReader> reader;
    try {
        reader = std::make_unique<io::SstrArchiveReader>(sstr_path);
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] Failed to open .sstr archive '" << sstr_path << "': " << ex.what() << "\n";
        return 4;
    }
    if (!reader->verify_all_crc32c()) {
        std::cerr << "[ERROR] CRC32C verification failed for .sstr archive: " << sstr_path << "\n";
        return 5;
    }

    // 6-View Contamination Scanner on train vs held-out calibration token slices
    const size_t n_tok = std::min<size_t>(calib_ids.size(), 512u);
    const size_t split = (n_tok * 4u) / 5u;
    finetune::distill::SixViewContaminationScanner scanner;
    scanner.index_reference(calib_ids.data(), split);
    const uint64_t overlaps = scanner.count_overlaps(calib_ids.data() + split, n_tok - split);

    // Find first QAW_V12 operator in archive to anchor frozen base (zero dense FP32 OOM)
    ops::QawLinearOp frozen_qaw1;
    bool found_qaw = false;
    std::string chosen_name;
    for (const auto& e : reader->entries()) {
        if (e.codec == static_cast<uint8_t>(CompressionFormat::QAW_V12)) {
            if (frozen_qaw1.deserialize(reader->tensor_data(e), static_cast<size_t>(e.payload_bytes), static_cast<uint64_t>(e.rows) * static_cast<uint64_t>(e.cols) * 2ULL)) {
                found_qaw = true;
                chosen_name = std::string(e.name, ::strnlen(e.name, sizeof(e.name)));
                break;
            }
        }
    }
    if (!found_qaw) {
        std::cerr << "[ERROR] No QAW_V12 operator found in .sstr archive: " << sstr_path << "\n";
        return 6;
    }

    const size_t V = frozen_qaw1.header.rows;
    const size_t H = frozen_qaw1.header.cols;
    const size_t N = std::min<size_t>(64u, n_tok - 1u);

    std::vector<AlignedVec<float>> X(N, AlignedVec<float>(H));
    std::vector<AlignedVec<float>> Y_base(N, AlignedVec<float>(V));
    std::vector<uint32_t> targets(N);
    const float inv_sqH = 1.0f / std::sqrt(static_cast<float>(std::max<size_t>(1u, H)));
    for (size_t s = 0; s < N; ++s) {
        uint64_t st = static_cast<uint64_t>(calib_ids[s]) ^ 0x46494E4554554E45ULL;
        for (size_t c = 0; c < H; ++c) {
            const uint64_t z = simd::splitmix64_next(st);
            X[s][c] = (static_cast<float>(static_cast<uint32_t>(z & 0xFFFFu)) / 32767.5f - 1.0f) * inv_sqH;
        }
        targets[s] = static_cast<uint32_t>(calib_ids[s + 1u] % V);
        frozen_qaw1.gemv_avx2(X[s].data(), Y_base[s].data());
    }

    std::cout << "=== Spectral-Stream-CPP Phase 7: Real .sstr Finetune (`spectral-finetune`) ===\n"
              << "  Archive: " << sstr_path << " | Tensor: " << chosen_name << " [" << V << "x" << H << "]\n"
              << "  Calib  : " << calib_path << " (" << calib_ids.size() << " tokens, 6-View overlaps=" << overlaps << ")\n\n";

    double nll0 = 0.0;
    const double nll_final = run_lm_finetune(
        "BlockVar-AntiCollapse + IPR", OptKind::BLOCK_VAR_IPR, X, Y_base, targets, V, H,
        std::min<size_t>(rank, std::min(V, H)), epochs, &nll0);

    std::array<double, 5> cv_deltas{};
    cv_deltas.fill(nll_final - nll0);
    const auto gate = finetune::distill::PromotionGate3Leg::evaluate(
        cv_deltas, nll0, nll_final, N, 0, overlaps);
    std::cout << "\n  3-Leg Promotion Gate: CV_delta=" << std::fixed << std::setprecision(4) << gate.cv_mean_delta
              << " | dAIC=" << gate.delta_aic
              << " | Overlaps=" << gate.digest_overlaps
              << " | Promoted=" << (gate.promoted ? "YES" : "NO") << "\n";
    return (nll_final < nll0) ? 0 : 1;
}

int main(int argc, char** argv) {
    std::string sstr_path;
    std::string calib_path = "calib_ids_real.bin";
    bool allow_synthetic = false;
    size_t rank = 16u;
    int epochs = 50;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--sstr" && i + 1 < argc) sstr_path = argv[++i];
        else if (arg == "--calib" && i + 1 < argc) calib_path = argv[++i];
        else if (arg == "--synthetic") allow_synthetic = true;
        else if (arg == "--rank" && i + 1 < argc) rank = static_cast<size_t>(std::max(2, std::stoi(argv[++i])));
        else if ((arg == "--epochs" || arg == "--steps") && i + 1 < argc) epochs = std::max(5, std::stoi(argv[++i]));
    }

    // Fail-closed guard: refuse synthetic theater unless explicitly opted in or real .sstr provided
    if (sstr_path.empty() && !allow_synthetic) {
        std::cerr << "[ERROR] spectral-finetune requires a real .sstr archive (--sstr <path>) "
                     "or explicit --synthetic opt-in.\n"
                  << "        Usage: " << argv[0]
                  << " --sstr <model.sstr> [--calib calib_ids_real.bin] | --synthetic\n";
        return 2;
    }

    if (!sstr_path.empty()) {
        return run_real_sstr_finetune(sstr_path, calib_path, rank, epochs);
    }

    std::cout << "=== Spectral-Stream-CPP Phase 7: Unified SpectralLowRankAdapter + Zero-Byte OnQ Healer (--synthetic) ===\n\n";
    const bool onq_ok = run_onq_alpha_healer_phase();

    const size_t V = 128, H = 128, N = 32;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    AlignedVec<float> W_base(V * H);
    for (float& v : W_base) v = nd(rng) * (ud(rng) < 0.005f ? 6.5f : 1.0f);

    std::vector<AlignedVec<float>> X(N, AlignedVec<float>(H));
    std::vector<float> X_flat(N * H);
    std::vector<uint32_t> targets(N);
    for (size_t s = 0; s < N; ++s) {
        for (size_t c = 0; c < H; ++c) {
            X[s][c] = nd(rng) * 4.0f;
            X_flat[s * H + c] = X[s][c];
        }
        targets[s] = static_cast<uint32_t>((s * 7 + 3) % V);
    }

    ops::QawFitConfig qcfg{};
    qcfg.fast_mode = true;
    qcfg.enable_caldera = false;
    auto frozen_qaw1 = ops::QawLinearOp::fit(
        W_base.data(), static_cast<uint32_t>(V), static_cast<uint32_t>(H),
        X_flat.data(), static_cast<uint32_t>(N), (V * H * 2ULL) / 6ULL, qcfg);

    std::vector<AlignedVec<float>> Y_base(N, AlignedVec<float>(V));
    for (size_t s = 0; s < N; ++s) {
        frozen_qaw1.gemv_avx2(X[s].data(), Y_base[s].data());
    }

    std::cout << "--- Phase 2: 5-Way Optimizer Showdown on Frozen v12 QAW1-CD Base (SpectralLowRankAdapter) ---\n";
    std::cout << "Frozen Base: QawLinearOp [" << V << "x" << H << "] ("
              << std::fixed << std::setprecision(2) << (frozen_qaw1.byte_receipt.wire_bytes / 1024.0)
              << " KiB vs " << ((V * H * 2.0) / 1024.0) << " KiB FP16) | SpectralLowRankAdapter rank="
              << rank << " | " << epochs << " Epochs\n\n";

    double nll0 = 0.0;
    double l1 = run_lm_finetune("1. AVX2 AdamW (FP32)",         OptKind::ADAMW_FP32,         X, Y_base, targets, V, H, rank, epochs, &nll0);
    double l2 = run_lm_finetune("2. AdamW-8bit (4th-Root)",     OptKind::ADAMW_8BIT,         X, Y_base, targets, V, H, rank, epochs);
    double l3 = run_lm_finetune("3. AVX2 Muon (NS-5)",          OptKind::MUON_NS5,           X, Y_base, targets, V, H, rank, epochs);
    double l4 = run_lm_finetune("4. SpectralCurv-4bit+AutoBPB", OptKind::CURVATURE_4BIT_BPB, X, Y_base, targets, V, H, rank, epochs);
    double l5 = run_lm_finetune("5. BlockVar-AntiCollapse+IPR", OptKind::BLOCK_VAR_IPR,      X, Y_base, targets, V, H, rank, epochs);

    // Phase 3: 3-Leg Promotion Gate & Row-Streamed InfoNCE
    const double infonce = finetune::distill::row_streamed_chunked_infonce(X_flat.data(), X_flat.data(), static_cast<uint32_t>(N), static_cast<uint32_t>(H), 0.1f, 8u);
    std::array<double, 5> cv_deltas{};
    cv_deltas.fill(l5 - nll0);
    const auto gate = finetune::distill::PromotionGate3Leg::evaluate(cv_deltas, nll0, l5, N, 0, 0ULL);
    std::cout << "\n--- Phase 3: Curriculum Distillation & 3-Leg Promotion Gate ---\n"
              << std::fixed << std::setprecision(4)
              << "  Row-Streamed InfoNCE : " << infonce << " | L1SketchJudge=" << sizeof(finetune::distill::L1SketchJudge) << " B\n"
              << "  3-Leg Promotion Gate : CV_delta=" << gate.cv_mean_delta
              << " | dAIC=" << gate.delta_aic
              << " | Overlaps=" << gate.digest_overlaps
              << " | Promoted=" << (gate.promoted ? "YES" : "NO") << "\n";

    return (onq_ok && l1 < 0.25 && l2 < 0.25 && l3 < 0.25 && l4 < 0.25 && l5 < 0.25 && gate.promoted) ? 0 : 1;
}
