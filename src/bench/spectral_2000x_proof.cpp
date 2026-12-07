// Spectral-Stream-CPP v12.0 — Wave W5 Frontier Proof (`spectral-2000x`)
// Honest Out-of-Sample Rate-Distortion Curves at 100:1, 500:1, 1000:1, and 2000:1
//
// Unifies all three Axiom-2-breaking mechanisms in pure C++20/AVX2:
//   - W5.3: Sub-1-Bit Linear Block-Code Syndrome Coset Coding
//           (Extended Golay [24,12,8] @ 0.50 bpw & Kerdock Hadamard-32 [32,8,12] @ 0.25 bpw)
//   - W5.2: Cross-Depth Looped Reversible Equilibrium (`RevDeqModel`, "RDEQ" wire format)
//           with Z2-Twisted Contractive Cayley Spectral Filter + STARS Adapters
//   - W5.1: Zero-Byte CPU `OnqAlphaHealer` Dynamic-KL Scalar Healing (`+0` extra bytes)
//
// Every operating point is serialized to raw wire bytes, deserialized with CRC32C verification,
// and evaluated strictly on a disjoint held-out OOS token set `X_test`.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "spectral/aligned_arena.hpp"
#include "spectral/finetune/onq_alpha_healer.hpp"
#include "spectral/honest_metrics.hpp"
#include "spectral/kernels/ccx_threadpool.hpp"
#include "spectral/kernels/syndrome_coset_codec.hpp"
#include "spectral/ops/spectral_linear_op.hpp"
#include "spectral/physics/revdeq_loop_codec.hpp"

using namespace spectral;
using Clock = std::chrono::steady_clock;

namespace {

struct SynthLayer {
    std::vector<float> W_v;
    std::vector<float> W_o;
    std::vector<float> W_gate;
    std::vector<float> W_up;
    std::vector<float> W_down;
    std::vector<float> ln1_w;
    std::vector<float> ln2_w;
    float rms_eps = 1e-6f;
};

static void make_base_matrix(std::mt19937& rng, uint32_t M, uint32_t N, uint32_t rk, float scale, std::vector<float>& out) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    out.assign(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> U(static_cast<size_t>(M) * rk), V(static_cast<size_t>(rk) * N);
    for (float& x : U) x = nd(rng);
    for (float& x : V) x = nd(rng);
    const float inv = scale / std::sqrt(static_cast<float>(rk) * static_cast<float>(N));
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < N; ++c) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < rk; ++k) {
                const float w = 1.0f / (1.0f + 0.14f * static_cast<float>(k));
                acc += w * U[static_cast<size_t>(r) * rk + k] * V[static_cast<size_t>(k) * N + c];
            }
            out[static_cast<size_t>(r) * N + c] = acc * inv;
        }
    }
}

static void add_layer_delta(std::mt19937& rng, const std::vector<float>& base, uint32_t M, uint32_t N,
                            uint32_t delta_rk, float delta_scale, std::vector<float>& out) {
    out = base;
    std::vector<float> d;
    make_base_matrix(rng, M, N, delta_rk, delta_scale, d);
    for (size_t i = 0; i < out.size(); ++i) out[i] += d[i];
}

static void forward_ref_stack(
    const std::vector<SynthLayer>& layers,
    const float* x_in, float* y_out,
    uint32_t T, uint32_t D, uint32_t F,
    std::vector<std::vector<float>>* opt_in   = nullptr,
    std::vector<std::vector<float>>* opt_o    = nullptr,
    std::vector<std::vector<float>>* opt_ffn  = nullptr,
    std::vector<std::vector<float>>* opt_down = nullptr)
{
    const size_t L = layers.size();
    if (opt_in)   opt_in->assign(L, std::vector<float>(static_cast<size_t>(T) * D));
    if (opt_o)    opt_o->assign(L, std::vector<float>(static_cast<size_t>(T) * D));
    if (opt_ffn)  opt_ffn->assign(L, std::vector<float>(static_cast<size_t>(T) * D));
    if (opt_down) opt_down->assign(L, std::vector<float>(static_cast<size_t>(T) * F));

    std::vector<float> cur(x_in, x_in + static_cast<size_t>(T) * D);
    std::vector<float> nxt(static_cast<size_t>(T) * D);
    std::vector<float> vb(D), ob(D), x1(D), gb(F), ub(F), db(D), x2(D);

    for (size_t l = 0; l < L; ++l) {
        const auto& sl = layers[l];
        if (opt_in) (*opt_in)[l] = cur;
        for (uint32_t t = 0; t < T; ++t) {
            const float* xt = cur.data() + static_cast<size_t>(t) * D;
            for (uint32_t r = 0; r < D; ++r) vb[r] = simd::dot_f32_avx2(sl.W_v.data() + static_cast<size_t>(r) * D, xt, D);
            if (opt_o) std::memcpy((*opt_o)[l].data() + static_cast<size_t>(t) * D, vb.data(), D * sizeof(float));

            for (uint32_t r = 0; r < D; ++r) ob[r] = simd::dot_f32_avx2(sl.W_o.data() + static_cast<size_t>(r) * D, vb.data(), D);
            for (uint32_t i = 0; i < D; ++i) x1[i] = xt[i] + ob[i];
            physics::detail::layernorm_f32_avx2(x1.data(), D, sl.ln1_w.data(), nullptr, sl.rms_eps, true);
            if (opt_ffn) std::memcpy((*opt_ffn)[l].data() + static_cast<size_t>(t) * D, x1.data(), D * sizeof(float));

            for (uint32_t r = 0; r < F; ++r) gb[r] = simd::dot_f32_avx2(sl.W_gate.data() + static_cast<size_t>(r) * D, x1.data(), D);
            for (uint32_t r = 0; r < F; ++r) ub[r] = simd::dot_f32_avx2(sl.W_up.data()   + static_cast<size_t>(r) * D, x1.data(), D);
            for (uint32_t i = 0; i < F; ++i) gb[i] = (gb[i] / (1.0f + std::exp(-gb[i]))) * ub[i];
            if (opt_down) std::memcpy((*opt_down)[l].data() + static_cast<size_t>(t) * F, gb.data(), F * sizeof(float));

            for (uint32_t r = 0; r < D; ++r) db[r] = simd::dot_f32_avx2(sl.W_down.data() + static_cast<size_t>(r) * F, gb.data(), F);
            for (uint32_t i = 0; i < D; ++i) x2[i] = x1[i] + db[i];
            physics::detail::layernorm_f32_avx2(x2.data(), D, sl.ln2_w.data(), nullptr, sl.rms_eps, true);
            std::memcpy(nxt.data() + static_cast<size_t>(t) * D, x2.data(), D * sizeof(float));
        }
        cur.swap(nxt);
    }
    std::memcpy(y_out, cur.data(), static_cast<size_t>(T) * D * sizeof(float));
}

static double mean_token_kl(const float* y_hat, const float* y_ref, uint32_t T, uint32_t D, float tau = 2.0f) {
    finetune::OnqHealConfig cfg;
    cfg.temperature = tau;
    std::vector<float> pr, ph;
    double sum_kl = 0.0;
    for (uint32_t t = 0; t < T; ++t) {
        const auto m = finetune::detail::compute_onq_token_loss_and_grad(
            y_hat + static_cast<size_t>(t) * D,
            y_ref + static_cast<size_t>(t) * D,
            D, cfg, nullptr, 0.0f, pr, ph);
        sum_kl += m.kl;
    }
    return sum_kl / static_cast<double>(std::max(1u, T));
}

} // namespace

int main(int argc, char** argv) {
    uint32_t L      = 12u;
    uint32_t D      = 192u;
    uint32_t F      = 384u;
    uint32_t T_cal  = 96u;
    uint32_t T_test = 64u;
    uint32_t epochs = 30u;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--layers" && i + 1 < argc) L      = static_cast<uint32_t>(std::max(2, std::stoi(argv[++i])));
        else if (a == "--dim" && i + 1 < argc) D    = static_cast<uint32_t>(std::max(32, std::stoi(argv[++i])));
        else if (a == "--ffn" && i + 1 < argc) F    = static_cast<uint32_t>(std::max(64, std::stoi(argv[++i])));
        else if (a == "--tokens" && i + 1 < argc) T_cal = static_cast<uint32_t>(std::max(16, std::stoi(argv[++i])));
        else if (a == "--epochs" && i + 1 < argc) epochs = static_cast<uint32_t>(std::max(4, std::stoi(argv[++i])));
    }

    auto& pool = kernels::CCXThreadPool::global();
    std::mt19937 rng(12002000u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::cout << "=== Spectral-Stream-CPP v12.0: Wave W5 Honest 100:1..2,000:1 Frontier Proof (`spectral-2000x`) ===\n\n";

    // =========================================================================
    // Part 1: Wave W5.3 Sub-1-Bit Syndrome Coset Verification (KS-1 Bound Audit)
    // =========================================================================
    bool all_ok = true;
    {
        const uint32_t M = 64u, N = 384u;
        std::vector<float> W_gauss(static_cast<size_t>(M) * N);
        for (float& v : W_gauss) v = nd(rng);
        std::vector<float> x_probe(N);
        for (float& v : x_probe) v = nd(rng);

        std::cout << "[Part 1: Wave W5.3 Sub-1-Bit Syndrome Coset Quantizers (i.i.d. N(0,1), " << M << "x" << N << ")]\n";
        std::cout << "  Codec      | Payload bpw | Wire Bytes | SNR (dB) | Shannon Bound | W_cos  | AVX2-Scalar Err | Decode ns/blk\n";
        std::cout << "  -----------|-------------|------------|----------|---------------|--------|-----------------|--------------\n";

        for (auto mode : {kernels::SyndromeMode::Golay24_12, kernels::SyndromeMode::Hadamard32}) {
            auto enc = kernels::SyndromeMatrixCodec::encode_matrix(W_gauss.data(), M, N, mode);
            const auto wire = enc.serialize();
            kernels::SyndromeMatrixCodec dec;
            const bool dec_ok = dec.deserialize(wire.data(), wire.size());
            all_ok &= dec_ok;

            auto W_avx = dec.dequantize_matrix(true);
            auto W_sca = dec.dequantize_matrix(false);
            float max_diff = 0.0f;
            for (size_t i = 0; i < W_avx.size(); ++i) max_diff = std::max(max_diff, std::abs(W_avx[i] - W_sca[i]));
            all_ok &= (max_diff < 1e-5f);

            const auto m = HonestMetrics::compute("Syndrome", enc.byte_receipt.codec_name,
                                                  W_gauss.data(), W_avx.data(), M * N, 1, 1);
            const bool is_h32 = (mode == kernels::SyndromeMode::Hadamard32);
            const double payload_bpw = is_h32 ? 0.25 : 0.50;
            const double shannon_db  = is_h32 ? 1.5051 : 3.0103;
            all_ok &= (m.snr_db <= shannon_db + 0.5); // KS-1 Shannon bound check

            // Benchmark AVX2 decode throughput
            std::vector<float> y_bench(M);
            const int reps = 500;
            const auto t0 = Clock::now();
            for (int r = 0; r < reps; ++r) dec.gemv_avx2(x_probe.data(), y_bench.data());
            const auto t1 = Clock::now();
            const double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            const double blks_per_mat = static_cast<double>(M) * (static_cast<double>(N) / (is_h32 ? 32.0 : 24.0));
            const double ns_per_blk = total_ns / (static_cast<double>(reps) * blks_per_mat);

            std::cout << "  " << std::left << std::setw(10) << enc.byte_receipt.codec_name << std::right
                      << " | " << std::fixed << std::setprecision(2) << std::setw(11) << payload_bpw
                      << " | " << std::setw(10) << wire.size()
                      << " | " << std::setw(8) << m.snr_db
                      << " | <= " << std::setw(6) << shannon_db << " dB"
                      << " | " << std::setprecision(4) << std::setw(6) << m.cosine_sim
                      << " | " << std::scientific << std::setprecision(1) << std::setw(15) << max_diff
                      << " | " << std::fixed << std::setprecision(2) << std::setw(13) << ns_per_blk << "\n";
        }
        std::cout << "\n";
    }

    // =========================================================================
    // Part 2: 12-Layer Transformer Honest OOS Frontier (100:1, 500:1, 1000:1, 2000:1)
    // =========================================================================
    // Coherent 12-layer Transformer manifold with standard 1/sqrt(2*L) residual scaling
    // + smooth cross-depth drift + per-layer low-rank deltas (Identity baseline < 0.968)
    const float res_scale = 0.85f / std::sqrt(2.0f * static_cast<float>(L));
    std::vector<float> base_v, base_o, base_g, base_u, base_d;
    std::vector<float> drift_v, drift_o, drift_g, drift_u, drift_d;
    make_base_matrix(rng, D, D, 20u, res_scale,         base_v);
    make_base_matrix(rng, D, D, 20u, res_scale,         base_o);
    make_base_matrix(rng, F, D, 24u, res_scale * 1.1f,  base_g);
    make_base_matrix(rng, F, D, 24u, res_scale * 1.1f,  base_u);
    make_base_matrix(rng, D, F, 24u, res_scale,         base_d);
    make_base_matrix(rng, D, D, 4u,  res_scale * 0.22f, drift_v);
    make_base_matrix(rng, D, D, 4u,  res_scale * 0.22f, drift_o);
    make_base_matrix(rng, F, D, 4u,  res_scale * 0.25f, drift_g);
    make_base_matrix(rng, F, D, 4u,  res_scale * 0.25f, drift_u);
    make_base_matrix(rng, D, F, 4u,  res_scale * 0.22f, drift_d);

    auto blend_depth = [](const std::vector<float>& b, const std::vector<float>& dr, float t) {
        std::vector<float> out(b.size());
        for (size_t i = 0; i < b.size(); ++i) out[i] = b[i] + t * dr[i];
        return out;
    };

    std::vector<SynthLayer> layers(L);
    std::vector<physics::RevDeqLayerWeights> rw(L);
    uint64_t total_raw_fp16 = 0ULL;
    for (uint32_t l = 0; l < L; ++l) {
        const float depth_t = (L > 1u) ? (2.0f * static_cast<float>(l) / static_cast<float>(L - 1u) - 1.0f) : 0.0f;
        auto& sl = layers[l];
        add_layer_delta(rng, blend_depth(base_v, drift_v, depth_t), D, D, 4u, res_scale * 0.18f, sl.W_v);
        add_layer_delta(rng, blend_depth(base_o, drift_o, depth_t), D, D, 4u, res_scale * 0.18f, sl.W_o);
        add_layer_delta(rng, blend_depth(base_g, drift_g, depth_t), F, D, 4u, res_scale * 0.20f, sl.W_gate);
        add_layer_delta(rng, blend_depth(base_u, drift_u, depth_t), F, D, 4u, res_scale * 0.20f, sl.W_up);
        add_layer_delta(rng, blend_depth(base_d, drift_d, depth_t), D, F, 4u, res_scale * 0.18f, sl.W_down);
        sl.ln1_w.assign(D, 1.0f);
        sl.ln2_w.assign(D, 1.0f);
        for (uint32_t i = 0; i < D; ++i) {
            sl.ln1_w[i] = 1.0f + 0.04f * nd(rng);
            sl.ln2_w[i] = 1.0f + 0.04f * nd(rng);
        }

        rw[l].attn_qkv   = sl.W_v.data();
        rw[l].qkv_rows   = D;
        rw[l].attn_o     = sl.W_o.data();
        rw[l].ffn_gate   = sl.W_gate.data();
        rw[l].ffn_up     = sl.W_up.data();
        rw[l].ffn_down   = sl.W_down.data();
        rw[l].ln1_w      = sl.ln1_w.data();
        rw[l].ln2_w      = sl.ln2_w.data();
        rw[l].rms_eps    = sl.rms_eps;
        rw[l].is_rmsnorm = true;

        total_raw_fp16 += (2ULL * static_cast<uint64_t>(D) * D + 3ULL * static_cast<uint64_t>(F) * D) * 2ULL;
    }

    // Strictly disjoint calibration vs OOS test tokens
    const uint32_t T_tot = T_cal + T_test;
    const uint32_t act_rk = std::min(D, 24u);
    std::vector<float> B_act(static_cast<size_t>(act_rk) * D);
    for (float& v : B_act) v = nd(rng) / std::sqrt(static_cast<float>(act_rk));
    std::vector<float> X_all(static_cast<size_t>(T_tot) * D, 0.0f);
    for (uint32_t t = 0; t < T_tot; ++t) {
        float* xt = X_all.data() + static_cast<size_t>(t) * D;
        for (uint32_t k = 0; k < act_rk; ++k) {
            const float z = nd(rng) / (1.0f + 0.15f * static_cast<float>(k));
            const float* bk = B_act.data() + static_cast<size_t>(k) * D;
            for (uint32_t j = 0; j < D; ++j) xt[j] += z * bk[j];
        }
        for (uint32_t j = 0; j < D; ++j) xt[j] += 0.06f * nd(rng);
    }
    const float* X_cal  = X_all.data();
    const float* X_test = X_all.data() + static_cast<size_t>(T_cal) * D;

    std::vector<float> Y_cal_ref(static_cast<size_t>(T_cal) * D);
    std::vector<float> Y_test_ref(static_cast<size_t>(T_test) * D);
    std::vector<std::vector<float>> act_in, act_o, act_ffn, act_down;
    forward_ref_stack(layers, X_cal,  Y_cal_ref.data(),  T_cal,  D, F, &act_in, &act_o, &act_ffn, &act_down);
    forward_ref_stack(layers, X_test, Y_test_ref.data(), T_test, D, F);

    const auto m_id = HonestMetrics::compute("Identity", "X->Y", Y_test_ref.data(), X_test, T_test * D, 1, 1);
    std::cout << "[Part 2: Honest Disjoint-OOS Rate-Distortion Curve (L=" << L << " layers, D=" << D
              << ", F=" << F << ", Raw FP16=" << std::fixed << std::setprecision(2) << (static_cast<double>(total_raw_fp16) / 1024.0)
              << " KB, Identity OOS Cos=" << std::setprecision(4) << m_id.cosine_sim << ")]\n";
    std::cout << "  Operating Point    | G | Wire Bytes | True Ratio | Eff bpw | OOS Cos | OOS KL  | SNR (dB) | RevErr  | Cayley rho | ms/tok\n";
    std::cout << "  -------------------|---|------------|------------|---------|---------|---------|----------|---------|------------|-------\n";

    AlignedBumpArena arena(16ULL * 1024ULL * 1024ULL, false);

    // Reference single-layer QAW1 baseline @ ~60:1 + Wave W5.1 OnQ Zero-Byte Healing
    {
        ops::QawFitConfig qcfg;
        qcfg.fast_mode          = true;
        qcfg.enable_smoothquant = false;
        qcfg.enable_tikhonov_cv = false;
        qcfg.enable_caldera     = false;
        qcfg.enable_e8_vq       = false;
        qcfg.enable_h_qubo      = false;
        qcfg.enable_rans16      = false;
        qcfg.bcd_polish_sweeps  = 0u;

        std::vector<ops::SpectralLayerBlock> qaw_stack(L);
        uint64_t qaw_wire = 0ULL;
        const double qaw_target = 60.0;
        for (uint32_t l = 0; l < L; ++l) {
            auto& blk = qaw_stack[l];
            blk.layer_idx  = l;
            blk.hidden_dim = D;
            blk.ffn_dim    = F;
            blk.rms_eps    = layers[l].rms_eps;
            blk.is_rmsnorm = true;
            blk.ln1_w      = layers[l].ln1_w;
            blk.ln2_w      = layers[l].ln2_w;
            auto bud = [&](uint32_t M, uint32_t N) -> size_t {
                return std::max<size_t>(256u, static_cast<size_t>(std::floor(static_cast<double>(M) * N * 2.0 / qaw_target)));
            };
            blk.attn_qkv = ops::SpectralLinearOp::from_qaw1(ops::QawLinearOp::fit(layers[l].W_v.data(),    D, D, act_in[l].data(),   T_cal, bud(D, D), qcfg));
            blk.attn_o   = ops::SpectralLinearOp::from_qaw1(ops::QawLinearOp::fit(layers[l].W_o.data(),    D, D, act_o[l].data(),    T_cal, bud(D, D), qcfg));
            blk.ffn_gate = ops::SpectralLinearOp::from_qaw1(ops::QawLinearOp::fit(layers[l].W_gate.data(), F, D, act_ffn[l].data(),  T_cal, bud(F, D), qcfg));
            blk.ffn_up   = ops::SpectralLinearOp::from_qaw1(ops::QawLinearOp::fit(layers[l].W_up.data(),   F, D, act_ffn[l].data(),  T_cal, bud(F, D), qcfg));
            blk.ffn_down = ops::SpectralLinearOp::from_qaw1(ops::QawLinearOp::fit(layers[l].W_down.data(), D, F, act_down[l].data(), T_cal, bud(D, F), qcfg));
            qaw_wire += std::get<ops::QawLinearOp>(blk.attn_qkv.impl).serialize().size() +
                        std::get<ops::QawLinearOp>(blk.attn_o.impl).serialize().size() +
                        std::get<ops::QawLinearOp>(blk.ffn_gate.impl).serialize().size() +
                        std::get<ops::QawLinearOp>(blk.ffn_up.impl).serialize().size() +
                        std::get<ops::QawLinearOp>(blk.ffn_down.impl).serialize().size();
        }

        std::vector<float> y_qaw(static_cast<size_t>(T_test) * D);
        const auto t0 = Clock::now();
        finetune::OnqAlphaHealer::forward_stack(qaw_stack, X_test, y_qaw.data(), T_test, D, &arena);
        const auto t1 = Clock::now();
        const double ms_tok = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(T_test);
        const auto mq = HonestMetrics::compute("QAW1", "Base", Y_test_ref.data(), y_qaw.data(), T_test * D, 1, 1);
        const double kl_q = mean_token_kl(y_qaw.data(), Y_test_ref.data(), T_test, D);
        const double rat_q = static_cast<double>(total_raw_fp16) / static_cast<double>(std::max<uint64_t>(1ULL, qaw_wire));
        const double bpw_q = 16.0 / rat_q;

        std::cout << "  " << std::left << std::setw(18) << "QAW1-Base (NoHeal)" << std::right
                  << " | - | " << std::setw(10) << qaw_wire
                  << " | " << std::fixed << std::setprecision(1) << std::setw(8) << rat_q << ":1"
                  << " | " << std::setprecision(4) << std::setw(7) << bpw_q
                  << " | " << std::setw(7) << mq.cosine_sim
                  << " | " << std::setw(7) << kl_q
                  << " | " << std::setprecision(2) << std::setw(8) << mq.snr_db
                  << " |    n/a  |    n/a     | " << std::setprecision(3) << std::setw(6) << ms_tok << "\n";

        // Apply Wave W5.1 Zero-Byte OnQ Healing (+0 B)
        finetune::OnqHealConfig hcfg;
        hcfg.max_steps = 30u;
        hcfg.lr_init   = 1.0e-2f;
        hcfg.lr_min    = 5.0e-4f;
        const auto hrec = finetune::OnqAlphaHealer::heal_transformer_stack(
            qaw_stack, X_cal, Y_cal_ref.data(), T_cal, D, hcfg, pool);
        all_ok &= (hrec.extra_bytes_added == 0ULL);

        std::vector<float> y_onq(static_cast<size_t>(T_test) * D);
        const auto th0 = Clock::now();
        finetune::OnqAlphaHealer::forward_stack(qaw_stack, X_test, y_onq.data(), T_test, D, &arena);
        const auto th1 = Clock::now();
        const double ms_onq = std::chrono::duration<double, std::milli>(th1 - th0).count() / static_cast<double>(T_test);
        const auto mh = HonestMetrics::compute("QAW1+OnQ", "Healed", Y_test_ref.data(), y_onq.data(), T_test * D, 1, 1);
        const double kl_h = mean_token_kl(y_onq.data(), Y_test_ref.data(), T_test, D);

        std::cout << "  " << std::left << std::setw(18) << "QAW1+OnQ (+0 B)" << std::right
                  << " | - | " << std::setw(10) << qaw_wire
                  << " | " << std::fixed << std::setprecision(1) << std::setw(8) << rat_q << ":1"
                  << " | " << std::setprecision(4) << std::setw(7) << bpw_q
                  << " | " << std::setw(7) << mh.cosine_sim
                  << " | " << std::setw(7) << kl_h
                  << " | " << std::setprecision(2) << std::setw(8) << mh.snr_db
                  << " |    n/a  |    n/a     | " << std::setprecision(3) << std::setw(6) << ms_onq << "\n";
    }

    // Wave W5.2 + W5.3 RevDEQ + Cayley + STARS Syndrome Frontier Points: F-100, F-500, F-1000, F-2000
    struct FrontierSpec {
        const char* name;
        uint32_t    groups;
        double      target_ratio;
        uint16_t    stars_rank;
    };
    const FrontierSpec specs[4] = {
        {"RevDEQ F-100",  2u,  100.0, 8u},
        {"RevDEQ F-500",  1u,  500.0, 4u},
        {"RevDEQ F-1000", 1u, 1000.0, 2u},
        {"RevDEQ F-2000", 1u, 2000.0, 1u}
    };

    for (const auto& sp : specs) {
        physics::RevDeqFitConfig fcfg;
        fcfg.num_groups     = sp.groups;
        fcfg.target_ratio   = sp.target_ratio;
        fcfg.stars_rank     = sp.stars_rank;
        fcfg.cayley_enabled = true;
        fcfg.distill_epochs = epochs;
        fcfg.batch_tokens   = 64u;
        fcfg.post_ln_mode   = true;
        fcfg.fast_mode      = false;
        fcfg.lr_init        = 3.0e-2f;
        fcfg.lr_min         = 5.0e-4f;

        auto model = physics::RevDeqModel::fit_from_layers(rw, D, F, X_cal, T_cal, fcfg, pool);
        // Zero-byte post-trim re-distillation so step mods match the final wire-budgeted core
        if (model.groups.size() == 1u) {
            model.groups[0].fit_distill_cpu(X_cal, Y_cal_ref.data(), T_cal, epochs, pool, fcfg.lr_init, fcfg.lr_min);
        }
        const auto wire = model.serialize();

        physics::RevDeqModel decoded;
        const bool dec_ok = decoded.deserialize(wire.data(), wire.size(), total_raw_fp16);
        all_ok &= dec_ok;

        std::vector<float> y_oos(static_cast<size_t>(T_test) * D);
        const auto t0 = Clock::now();
        decoded.forward(X_test, y_oos.data(), T_test, arena, true);
        const auto t1 = Clock::now();
        const double ms_tok = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(T_test);

        const auto mo = HonestMetrics::compute(sp.name, "RDEQ", Y_test_ref.data(), y_oos.data(), T_test * D, 1, 1);
        const double kl_o = mean_token_kl(y_oos.data(), Y_test_ref.data(), T_test, D);

        // Verify algebraic reversibility |z0 - z0_rec| on group 0 + max Cayley spectral radius rho < 1
        float max_rev_err = 0.0f;
        float max_rho     = 0.0f;
        if (!decoded.groups.empty()) {
            const auto& g0 = decoded.groups[0];
            std::vector<float> y_tmp(D), yK, zK, y0_rec(D), z0_rec(D);
            g0.forward_group(X_test, y_tmp.data(), 1u, arena, true, &yK, &zK);
            g0.invert_group(X_test, yK.data(), zK.data(), y0_rec.data(), z0_rec.data(), 1u, arena, true);
            for (uint32_t i = 0; i < D; ++i) {
                max_rev_err = std::max(max_rev_err, std::abs(z0_rec[i] - X_test[i]));
            }
            for (const auto& g : decoded.groups) {
                for (const auto& m : g.step_mods) {
                    std::vector<float> df(D);
                    physics::expand_cayley_bands(m.cayley_d_q8, D, df.data());
                    const float om = simd::f16_to_float(m.omega_fp16);
                    max_rho = std::max(max_rho, physics::cayley_spectral_radius(om, df.data(), D));
                }
            }
        }
        all_ok &= (max_rho < 1.0f);
        all_ok &= (max_rev_err < 1e-3f);

        const double true_ratio = static_cast<double>(total_raw_fp16) / static_cast<double>(std::max<size_t>(1u, wire.size()));
        const double eff_bpw    = 16.0 / true_ratio;
        all_ok &= (mo.cosine_sim >= 0.968);
        all_ok &= (mo.cosine_sim > m_id.cosine_sim);
        if (sp.target_ratio >= 2000.0) {
            all_ok &= (true_ratio >= 2000.0);
        }

        std::cout << "  " << std::left << std::setw(18) << sp.name << std::right
                  << " | " << sp.groups
                  << " | " << std::setw(10) << wire.size()
                  << " | " << std::fixed << std::setprecision(1) << std::setw(8) << true_ratio << ":1"
                  << " | " << std::setprecision(4) << std::setw(7) << eff_bpw
                  << " | " << std::setw(7) << mo.cosine_sim
                  << " | " << std::setw(7) << kl_o
                  << " | " << std::setprecision(2) << std::setw(8) << mo.snr_db
                  << " | " << std::scientific << std::setprecision(1) << std::setw(7) << max_rev_err
                  << " | " << std::fixed << std::setprecision(4) << std::setw(10) << max_rho
                  << " | " << std::setprecision(3) << std::setw(6) << ms_tok << "\n";
    }

    std::cout << "\n  Frontier Audit Status: " << (all_ok ? "PASS (CRC32C OK, KS-1 OK, Cayley rho < 1, RevErr < 1e-3, OnQ +0 B, Ratio >= 2000:1, OOS_cos >= 0.968)"
                                                         : "FAIL") << "\n";
    return all_ok ? 0 : 1;
}
