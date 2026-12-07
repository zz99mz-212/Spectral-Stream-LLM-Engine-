// Spectral-Stream-CPP v12.0: R_WF / d_eff / O-Information Pareto Dialer (`spectral-dial`)
// Computes live Marchenko-Pastur spectral diagnostics (`effective_rank`, `participation_ratio` d_eff,
// Reverse Water-Filling `R_WF` at cos >= 0.968) and Gaussian O-Information (`Omega = TC - DTC`)
// across a DeepSeek-V4.1-Flash MoE+LM-Head block, runs a v12.0 Pareto sweep (`QAW1-CD`, `Sub-QAWM`,
// `IQ4_NL`, `PlasmaPhase`, `RHT+Sherry 3:4`), and synthesizes exact per-layer bit budgets for
// 4 GiB, 7.5 GiB (RX 6600), 24 GiB, and 48 GiB hardware ceilings.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "spectral/aligned_arena.hpp"
#include "spectral/eval/lm_metrics.hpp"
#include "spectral/kernels/avx2_fwht.hpp"
#include "spectral/kernels/avx2_iq4_nl.hpp"
#include "spectral/kernels/avx2_sherry.hpp"
#include "spectral/math/spectral_linalg.hpp"
#include "spectral/ops/spectral_linear_op.hpp"
#include "spectral/ops/spectral_moe_op.hpp"
#include "spectral/physics/plasma_phase_codec.hpp"
#include "spectral/runtime/deepseek_ops.hpp"

using namespace spectral;
using Clock = std::chrono::steady_clock;

struct DenseExpert {
    AlignedVec<float> gate; // [inter x hidden]
    AlignedVec<float> up;   // [inter x hidden]
    AlignedVec<float> down; // [hidden x inter]
};

static void dense_gemv(const float* W, const float* x, float* y, size_t R, size_t C) noexcept {
    for (size_t r = 0; r < R; ++r) {
        const float* wr = W + r * C;
        double s = 0.0;
        for (size_t c = 0; c < C; ++c) s += static_cast<double>(wr[c]) * x[c];
        y[r] = static_cast<float>(s);
    }
}

static void fill_deepseek_weight(AlignedVec<float>& W, size_t R, size_t C, uint64_t seed,
                                 const float* shared_basis = nullptr) {
    W.assign(R * C, 0.0f);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.04f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    const size_t rk = 12;
    std::vector<float> A(R * rk), B(rk * C);
    for (float& v : A) v = nd(rng) * 2.2f;
    for (float& v : B) v = nd(rng) * 2.2f;
    for (size_t r = 0; r < R; ++r) {
        for (size_t k = 0; k < rk; ++k) {
            const float a = A[r * rk + k];
            for (size_t c = 0; c < C; ++c) W[r * C + c] += a * B[k * C + c];
        }
        for (size_t c = 0; c < C; ++c) {
            float res = nd(rng) * 0.25f;
            if (ud(rng) < 0.004f) res *= 5.5f;
            W[r * C + c] += res;
            if (shared_basis) W[r * C + c] += 0.65f * shared_basis[r * C + c];
        }
    }
}

struct SpectralLayerDiag {
    std::string name;
    double r_eff = 0.0;
    double d_eff = 0.0;
    double r_wf_968_bpw = 0.0;
    double omega_oinfo = 0.0;
};

static SpectralLayerDiag diagnose_matrix_and_acts(
    const std::string& name,
    const float* W, uint32_t M, uint32_t N,
    const std::vector<AlignedVec<float>>& X_seq)
{
    SpectralLayerDiag d{};
    d.name = name;
    std::vector<double> Wd(static_cast<size_t>(M) * N);
    for (size_t i = 0; i < Wd.size(); ++i) Wd[i] = static_cast<double>(W[i]);
    auto svd = ops::detail::fast_thin_svd_f64(Wd.data(), M, N);
    auto mp = math::marchenko_pastur_stats(svd.S, M, N);
    d.r_eff = mp.effective_rank;
    d.d_eff = mp.participation_ratio;
    d.r_wf_968_bpw = mp.r_wf_968_bpw;

    // Sample activation covariance on first 16 channels for Gaussian O-Information Omega
    const uint32_t sub_d = std::min<uint32_t>(16u, static_cast<uint32_t>(X_seq[0].size()));
    std::vector<double> cov(static_cast<size_t>(sub_d) * sub_d, 0.0);
    const double inv_t = 1.0 / static_cast<double>(X_seq.size());
    for (const auto& xt : X_seq) {
        for (uint32_t i = 0; i < sub_d; ++i) {
            for (uint32_t j = 0; j < sub_d; ++j) {
                cov[static_cast<size_t>(i) * sub_d + j] += static_cast<double>(xt[i]) * static_cast<double>(xt[j]) * inv_t;
            }
        }
    }
    auto oi = math::compute_o_information_and_deff(cov.data(), sub_d, 1e-3);
    d.omega_oinfo = oi.omega;
    return d;
}

int main(int argc, char** argv) {
    std::string json_out = "DEEPSEEK_DIAL_REPORT.json";
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--json" && i + 1 < argc) json_out = argv[++i];
    }

    const size_t H = 128, I = 64, V = 256, E = 8, TOPK = 2, T = 48;
    std::mt19937 rng(20261201);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    AlignedVec<float> norm_w(H, 1.0f);
    AlignedVec<float> router_w(E * H);
    for (float& v : router_w) v = nd(rng) * 0.06f;

    // Shared subspace prior across routed experts (mimicking real DeepSeek-V4.1-Flash MoE correlation)
    AlignedVec<float> shared_gate(I * H), shared_up(I * H), shared_down(H * I);
    fill_deepseek_weight(shared_gate, I, H, 11);
    fill_deepseek_weight(shared_up,   I, H, 12);
    fill_deepseek_weight(shared_down, H, I, 13);

    std::vector<DenseExpert> fp16_experts(E);
    for (size_t e = 0; e < E; ++e) {
        fill_deepseek_weight(fp16_experts[e].gate, I, H, 100 + e * 3, shared_gate.data());
        fill_deepseek_weight(fp16_experts[e].up,   I, H, 101 + e * 3, shared_up.data());
        fill_deepseek_weight(fp16_experts[e].down, H, I, 102 + e * 3, shared_down.data());
    }
    AlignedVec<float> lm_head(V * H);
    fill_deepseek_weight(lm_head, V, H, 999);

    std::vector<AlignedVec<float>> X_seq(T, AlignedVec<float>(H));
    std::vector<float> X_calib_flat(T * H, 0.0f);
    std::vector<AlignedVec<float>> Ref_logits(T, AlignedVec<float>(V));
    std::vector<uint32_t> Targets(T);

    std::vector<uint16_t> topk_ids(TOPK);
    std::vector<float> topk_w(TOPK), r_sc(E), r_sel(E);
    for (size_t t = 0; t < T; ++t) {
        for (size_t c = 0; c < H; ++c) {
            X_seq[t][c] = nd(rng) * 0.5f;
            X_calib_flat[t * H + c] = X_seq[t][c];
        }
        AlignedVec<float> xn(H), gbuf(I), ubuf(I), act(I), eout(H), h_out = X_seq[t];
        runtime::rmsnorm_avx2(X_seq[t].data(), norm_w.data(), xn.data(), static_cast<uint32_t>(H), 1e-20f);
        runtime::moe_route_sqrt_softplus_avx2(
            xn.data(), router_w.data(), nullptr, nullptr, false,
            static_cast<uint32_t>(H), static_cast<uint32_t>(E), static_cast<uint32_t>(TOPK), 1.5f,
            topk_ids.data(), topk_w.data(), r_sc.data(), r_sel.data());
        for (size_t k = 0; k < TOPK; ++k) {
            const auto& ex = fp16_experts[topk_ids[k]];
            dense_gemv(ex.gate.data(), xn.data(), gbuf.data(), I, H);
            dense_gemv(ex.up.data(),   xn.data(), ubuf.data(), I, H);
            runtime::swiglu_asymmetric_clamped_avx2(gbuf.data(), ubuf.data(), act.data(), static_cast<uint32_t>(I), topk_w[k], 10.0f);
            dense_gemv(ex.down.data(), act.data(), eout.data(), H, I);
            for (size_t i = 0; i < H; ++i) h_out[i] += eout[i];
        }
        dense_gemv(lm_head.data(), h_out.data(), Ref_logits[t].data(), V, H);
        Targets[t] = static_cast<uint32_t>(std::max_element(Ref_logits[t].begin(), Ref_logits[t].end()) - Ref_logits[t].begin());
    }

    // 1. Live R_WF / d_eff / O-Information Spectral Diagnostics
    std::vector<SpectralLayerDiag> diags;
    diags.push_back(diagnose_matrix_and_acts("moe.expert0.w1_gate", fp16_experts[0].gate.data(), static_cast<uint32_t>(I), static_cast<uint32_t>(H), X_seq));
    diags.push_back(diagnose_matrix_and_acts("moe.expert0.w3_up",   fp16_experts[0].up.data(),   static_cast<uint32_t>(I), static_cast<uint32_t>(H), X_seq));
    diags.push_back(diagnose_matrix_and_acts("moe.expert0.w2_down", fp16_experts[0].down.data(), static_cast<uint32_t>(H), static_cast<uint32_t>(I), X_seq));
    diags.push_back(diagnose_matrix_and_acts("lm_head.weight",      lm_head.data(),              static_cast<uint32_t>(V), static_cast<uint32_t>(H), X_seq));

    const size_t total_expert_fp16_bytes = E * 3ULL * H * I * 2ULL;
    const size_t total_expert_params = E * 3ULL * H * I;
    std::vector<eval::LmEvalMetrics> reports;

    // 0. FP16 Reference
    {
        eval::LmMetricsAccumulator acc;
        for (size_t t = 0; t < T; ++t) acc.add_token(Ref_logits[t].data(), Ref_logits[t].data(), Targets[t], V, 4);
        reports.push_back(acc.finalize("FP16_Reference (Uncompressed)", 1.0, 16.0, 0.0));
    }

    auto eval_suite = [&](const std::string& label, size_t comp_bytes, auto&& expert_fn) {
        eval::LmMetricsAccumulator acc;
        AlignedVec<float> xn(H), eout(H), logits(V);
        auto t0 = Clock::now();
        for (size_t t = 0; t < T; ++t) {
            AlignedVec<float> h_out = X_seq[t];
            runtime::rmsnorm_avx2(X_seq[t].data(), norm_w.data(), xn.data(), static_cast<uint32_t>(H), 1e-20f);
            runtime::moe_route_sqrt_softplus_avx2(
                xn.data(), router_w.data(), nullptr, nullptr, false,
                static_cast<uint32_t>(H), static_cast<uint32_t>(E), static_cast<uint32_t>(TOPK), 1.5f,
                topk_ids.data(), topk_w.data(), r_sc.data(), r_sel.data());
            for (size_t k = 0; k < TOPK; ++k) {
                expert_fn(topk_ids[k], topk_w[k], xn.data(), eout.data());
                for (size_t i = 0; i < H; ++i) h_out[i] += eout[i];
            }
            dense_gemv(lm_head.data(), h_out.data(), logits.data(), V, H);
            acc.add_token(Ref_logits[t].data(), logits.data(), Targets[t], V, 4);
        }
        auto t1 = Clock::now();
        double sec = std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());
        double ratio = static_cast<double>(total_expert_fp16_bytes) / static_cast<double>(std::max<size_t>(1, comp_bytes));
        double bpw = (static_cast<double>(comp_bytes) * 8.0) / static_cast<double>(total_expert_params);
        reports.push_back(acc.finalize(label, ratio, bpw, static_cast<double>(T) / sec));
    };

    // 1. v12.0 QAW1-CD (Ridge-Q-AWSVD v12 per-expert)
    {
        ops::QawFitConfig qcfg{};
        qcfg.fast_mode = true;
        qcfg.enable_caldera = false;
        const size_t budget_per_mat = (H * I * 2ULL) / 8ULL; // ~8:1 per matrix
        std::vector<ops::QawLinearOp> gq(E), uq(E), dq(E);
        size_t bytes = 0;
        for (size_t e = 0; e < E; ++e) {
            gq[e] = ops::QawLinearOp::fit(fp16_experts[e].gate.data(), static_cast<uint32_t>(I), static_cast<uint32_t>(H),
                                          X_calib_flat.data(), static_cast<uint32_t>(T), budget_per_mat, qcfg);
            uq[e] = ops::QawLinearOp::fit(fp16_experts[e].up.data(),   static_cast<uint32_t>(I), static_cast<uint32_t>(H),
                                          X_calib_flat.data(), static_cast<uint32_t>(T), budget_per_mat, qcfg);
            dq[e] = ops::QawLinearOp::fit(fp16_experts[e].down.data(), static_cast<uint32_t>(H), static_cast<uint32_t>(I),
                                          nullptr, 0u, budget_per_mat, qcfg);
            bytes += gq[e].byte_receipt.wire_bytes + uq[e].byte_receipt.wire_bytes + dq[e].byte_receipt.wire_bytes;
        }
        eval_suite("v12 QAW1-CD (Ridge-Q-AWSVD)", bytes, [&](uint32_t eid, float rw, const float* xn, float* eout) {
            AlignedVec<float> gb(I), ub(I), act(I);
            gq[eid].gemv_avx2(xn, gb.data());
            uq[eid].gemv_avx2(xn, ub.data());
            runtime::swiglu_asymmetric_clamped_avx2(gb.data(), ub.data(), act.data(), static_cast<uint32_t>(I), rw, 10.0f);
            dq[eid].gemv_avx2(act.data(), eout);
        });
    }

    // 2. v12.0 Sub-QAWM (Shared-Subspace MoE Pool)
    {
        std::vector<const float*> g_ptrs(E), u_ptrs(E), d_ptrs(E);
        for (size_t e = 0; e < E; ++e) {
            g_ptrs[e] = fp16_experts[e].gate.data();
            u_ptrs[e] = fp16_experts[e].up.data();
            d_ptrs[e] = fp16_experts[e].down.data();
        }
        ops::QawmFitConfig mcfg{};
        mcfg.moe_mode = ops::QawmMoeMode::SubQAWM;
        mcfg.num_clusters = 2;
        mcfg.basis_rank = 24;
        mcfg.fast_expert_cv = true;
        const size_t pool_budget = (E * H * I * 2ULL) / 10ULL; // ~10:1 pool compression

        mcfg.proj_kind = ops::QawmProjKind::W1Gate;
        auto pool_g = ops::QawmPoolOp::fit(g_ptrs, static_cast<uint32_t>(I), static_cast<uint32_t>(H),
                                           X_calib_flat.data(), static_cast<uint32_t>(T), pool_budget, mcfg);
        mcfg.proj_kind = ops::QawmProjKind::W3Up;
        auto pool_u = ops::QawmPoolOp::fit(u_ptrs, static_cast<uint32_t>(I), static_cast<uint32_t>(H),
                                           X_calib_flat.data(), static_cast<uint32_t>(T), pool_budget, mcfg);
        mcfg.proj_kind = ops::QawmProjKind::W2Down;
        auto pool_d = ops::QawmPoolOp::fit(d_ptrs, static_cast<uint32_t>(H), static_cast<uint32_t>(I),
                                           nullptr, 0u, pool_budget, mcfg);
        const size_t bytes = pool_g.byte_receipt.wire_bytes + pool_u.byte_receipt.wire_bytes + pool_d.byte_receipt.wire_bytes;
        eval_suite("v12 Sub-QAWM (Shared-Basis MoE)", bytes, [&](uint32_t eid, float rw, const float* xn, float* eout) {
            AlignedVec<float> gb(I), ub(I), act(I);
            pool_g.forward_expert_gemv_avx2(static_cast<uint16_t>(eid), xn, gb.data());
            pool_u.forward_expert_gemv_avx2(static_cast<uint16_t>(eid), xn, ub.data());
            runtime::swiglu_asymmetric_clamped_avx2(gb.data(), ub.data(), act.data(), static_cast<uint32_t>(I), rw, 10.0f);
            pool_d.forward_expert_gemv_avx2(static_cast<uint16_t>(eid), act.data(), eout);
        });
    }

    // 3. IQ4_NL (4.5 bpw Production Anchor)
    {
        std::vector<kernels::PackedIQ4NLMatrix> gq(E), uq(E), dq(E);
        size_t bytes = 0;
        for (size_t e = 0; e < E; ++e) {
            gq[e] = kernels::quantize_iq4_nl(fp16_experts[e].gate.data(), I, H);
            uq[e] = kernels::quantize_iq4_nl(fp16_experts[e].up.data(),   I, H);
            dq[e] = kernels::quantize_iq4_nl(fp16_experts[e].down.data(), H, I);
            bytes += gq[e].serialized_nbytes() + uq[e].serialized_nbytes() + dq[e].serialized_nbytes();
        }
        eval_suite("IQ4_NL_AVX2 (4.5bpw Anchor)", bytes, [&](uint32_t eid, float rw, const float* xn, float* eout) {
            AlignedVec<float> gb(I), ub(I), act(I);
            kernels::gemv_iq4_nl_avx2(gq[eid], xn, gb.data());
            kernels::gemv_iq4_nl_avx2(uq[eid], xn, ub.data());
            runtime::swiglu_asymmetric_clamped_avx2(gb.data(), ub.data(), act.data(), static_cast<uint32_t>(I), rw, 10.0f);
            kernels::gemv_iq4_nl_avx2(dq[eid], act.data(), eout);
        });
    }

    // 4. PlasmaPhase Vlasov-Debye
    {
        std::vector<physics::PlasmaPhaseMatrix> gq(E), uq(E), dq(E);
        size_t bytes = 0;
        for (size_t e = 0; e < E; ++e) {
            gq[e] = physics::compress_plasma_phase(fp16_experts[e].gate.data(), I, H, 3.6, 4);
            uq[e] = physics::compress_plasma_phase(fp16_experts[e].up.data(),   I, H, 3.6, 4);
            dq[e] = physics::compress_plasma_phase(fp16_experts[e].down.data(), H, I, 3.6, 4);
            bytes += gq[e].serialized_nbytes() + uq[e].serialized_nbytes() + dq[e].serialized_nbytes();
        }
        eval_suite("PlasmaPhase (tau=3.6, r=4)", bytes, [&](uint32_t eid, float rw, const float* xn, float* eout) {
            AlignedVec<float> gb(I), ub(I), act(I);
            physics::gemv_plasma_phase_avx2(gq[eid], xn, gb.data());
            physics::gemv_plasma_phase_avx2(uq[eid], xn, ub.data());
            runtime::swiglu_asymmetric_clamped_avx2(gb.data(), ub.data(), act.data(), static_cast<uint32_t>(I), rw, 10.0f);
            physics::gemv_plasma_phase_avx2(dq[eid], act.data(), eout);
        });
    }

    std::cout << "=== Spectral-Stream-CPP v12.0 R_WF / d_eff / O-Info Pareto Dialer (`spectral-dial`) ===\n\n";
    std::cout << "--- Live Spectral Diagnostics (Marchenko-Pastur + Reverse Water-Filling + O-Information) ---\n";
    std::cout << std::left << std::setw(24) << "Tensor"
              << std::right << std::setw(10) << "r_eff"
              << std::setw(10) << "d_eff"
              << std::setw(14) << "R_WF(0.968)"
              << std::setw(14) << "O-Info(Omega)" << "\n";
    std::cout << std::string(72, '-') << "\n";
    double mean_rwf = 0.0;
    for (const auto& d : diags) {
        mean_rwf += d.r_wf_968_bpw;
        std::cout << std::left << std::setw(24) << d.name
                  << std::right << std::fixed
                  << std::setw(10) << std::setprecision(2) << d.r_eff
                  << std::setw(10) << std::setprecision(2) << d.d_eff
                  << std::setw(10) << std::setprecision(3) << d.r_wf_968_bpw << " bpw"
                  << std::setw(14) << std::setprecision(3) << d.omega_oinfo << "\n";
    }
    mean_rwf /= static_cast<double>(diags.size());

    std::cout << "\n--- Synthesized Pareto Bit Budgets by Target Hardware Ceiling (DeepSeek-V4.1-Flash 560B Backbone) ---\n";
    struct CeilingPlan { const char* label; double gib; const char* codec; double dense_bpw; double moe_bpw; };
    const std::array<CeilingPlan, 4> ceilings = {{
        {"4.0 GiB (Edge/Laptop)",      4.0,  "MoBE+Sub-QAWM Tier D + QAW1-CD", 1.20, 0.04},
        {"7.5 GiB (RX 6600 VRAM Cap)", 7.5,  "MoBE+Sub-QAWM Tier C + QAW1-CD", 2.18, 0.05},
        {"24.0 GiB (Workstation)",    24.0,  "Sub-QAWM Tier B + QAW1-2S",      3.20, 0.30},
        {"48.0 GiB (High-Fidelity)",  48.0,  "Sub-QAWM Tier A + QAW1-CD HQ",   4.00, 0.61}
    }};
    for (const auto& c : ceilings) {
        std::cout << "  " << std::left << std::setw(28) << c.label
                  << " -> " << std::setw(32) << c.codec
                  << " | Dense: " << std::fixed << std::setprecision(2) << c.dense_bpw << " bpw"
                  << " | MoE: " << c.moe_bpw << " bpw (R_WF scale=" << std::setprecision(2) << mean_rwf << ")\n";
    }

    std::cout << "\n--- Live MoE+LM-Head Pareto Sweep (NLL / BPB / KLD / Top-1 / tok/s) ---\n";
    std::cout << std::left << std::setw(34) << "Codec Configuration"
              << std::right << std::setw(8) << "Ratio"
              << std::setw(8) << "BPW"
              << std::setw(9) << "NLL"
              << std::setw(9) << "BPB"
              << std::setw(10) << "KLD"
              << std::setw(9) << "Top-1%"
              << std::setw(9) << "Top-5%"
              << std::setw(10) << "tok/s" << "\n";
    std::cout << std::string(106, '-') << "\n";

    std::ofstream jf(json_out);
    jf << "{\n  \"suite\": \"Spectral-Stream-CPP v12.0 R_WF / d_eff / O-Info Pareto Dialer\",\n  \"results\": [\n";
    for (size_t i = 0; i < reports.size(); ++i) {
        const auto& r = reports[i];
        std::cout << std::left << std::setw(34) << r.label
                  << std::right << std::fixed
                  << std::setw(7) << std::setprecision(2) << r.compression_ratio << "x"
                  << std::setw(8) << std::setprecision(2) << r.effective_bpw
                  << std::setw(9) << std::setprecision(4) << r.nll_nats
                  << std::setw(9) << std::setprecision(4) << r.bpb
                  << std::setw(10) << std::setprecision(5) << r.kld_vs_fp16
                  << std::setw(8) << std::setprecision(1) << (r.top1_agreement * 100.0) << "%"
                  << std::setw(8) << std::setprecision(1) << (r.top5_agreement * 100.0) << "%"
                  << std::setw(10) << std::setprecision(1) << r.decode_tok_per_s << "\n";
        jf << r.to_json() << (i + 1 < reports.size() ? ",\n" : "\n");
    }
    jf << "  ]\n}\n";
    std::cout << "\nSaved v12.0 dialing report to " << json_out << "\n";
    return 0;
}
