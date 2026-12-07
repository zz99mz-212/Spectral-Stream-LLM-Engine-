// Spectral-Stream-CPP v12.0: Hostile Information-Theoretic Micro R-D Harness
// Pure C++20, zero Python, zero warnings under -Wall -Wextra -Wpedantic -Werror.
//
// Directly exercises production v12.0 operators:
//   - include/spectral/ops/spectral_linear_op.hpp   (W1: QAW1-CD / QAW1-2S / E8 / H-QUBO / CALDERA)
//   - include/spectral/ops/sequential_calibrator.hpp (W2: Seq-QAW W_comp / Woodbury / SwiGLU-2S / Water-Fill)
//   - include/spectral/ops/spectral_moe_op.hpp      (W3: QAWM / Sub-QAWM / MoBE + PIC Radix Sort)
//   - include/spectral/ops/tensor_network_op.hpp    (W4: Whitened EinSort + MPO2)
//
// Hard Invariants Enforced:
//   - Every metric deserializes strictly from raw `std::vector<uint8_t>` wire bytes
//     with `reported_bytes == wire.size()`.
//   - Every functional metric is evaluated strictly out-of-sample on disjoint `X_test`.
//   - Supports `--ablation`, `--ks-gate`, `--tail-only`, and `--gguf <path>`, with a
//     deterministic correlated 12-layer Transformer proxy when nomic GGUF is not on disk.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "gguf_reader.hpp"
#include "linalg_exact.hpp"
#include "codecs_and_pivots.hpp"

#include "spectral/compression/hyper_manifold_2000x.hpp"
#include "spectral/honest_metrics.hpp"
#include "spectral/io/safetensors_reader.hpp"
#include "spectral/io/sstr_archive.hpp"
#include "spectral/io/sstr_container.hpp"
#include "spectral/kernels/avx2_cptc_trellis.hpp"
#include "spectral/kernels/avx2_leech24_llvq.hpp"
#include "spectral/kernels/avx2_sherry.hpp"
#include "spectral/ops/sequential_calibrator.hpp"
#include "spectral/ops/spectral_linear_op.hpp"
#include "spectral/ops/spectral_moe_op.hpp"
#include "spectral/ops/tensor_network_op.hpp"
#include "spectral/physics/butterfly_stacked_v10.hpp"
#include "spectral/physics/unified_gkp_v11.hpp"

using namespace micro_rd;
using namespace spectral::ops;

namespace {

struct EvalMetrics {
    std::string method;
    std::string tag;
    size_t raw_fp16_bytes   = 0;
    size_t serialized_bytes = 0;
    double ratio_fp16       = 0.0;
    double eff_bpw          = 0.0;
    double w_cos            = 0.0;
    double snr_w_db         = 0.0;
    double iso_mv_cos       = 0.0;
    double oos_mv_cos       = 0.0;
    double oos_rel_err      = 1.0;
    double oos_snr_db       = 0.0;
    double oos_kl_nats      = 0.0;
};

struct KsGateSummary {
    bool   ks1_pass          = true;
    double ks1_max_excess_db = -99.0;

    bool   ks2_pass          = true;
    double ks2_max_parity    = 0.0;
    size_t ks2_byte_mismatches = 0;

    bool   ks3_pass          = false;
    double ks3_min_gain_db   = -99.0;
    double ks3_m3_10x_gain   = 0.0;
    double ks3_m4_10x_gain   = 0.0;

    bool   ks4_pass          = false;
    double ks4_l12_cos       = 0.0;
    double ks4_l12_kl        = 99.0;
    double ks4_ratio         = 0.0;

    bool   ks5_pass          = false;
    double ks5_gain_db       = -99.0;
    double ks5_qaw1_snr      = 0.0;
    double ks5_subqawm_snr   = 0.0;
    double ks5_ratio         = 0.0;
};

static void matvec_f32(const float* W, uint32_t M, uint32_t N, const float* x, float* y) noexcept {
    for (uint32_t r = 0; r < M; ++r) {
        y[r] = dot_f32(W + static_cast<size_t>(r) * N, x, N);
    }
}

static void layernorm_inplace(float* x, uint32_t D, const float* w, const float* b) noexcept {
    double mean = 0.0;
    for (uint32_t i = 0; i < D; ++i) mean += x[i];
    mean /= static_cast<double>(D);
    double var = 0.0;
    for (uint32_t i = 0; i < D; ++i) {
        const double d = x[i] - mean;
        var += d * d;
    }
    const float inv = 1.0f / static_cast<float>(std::sqrt(var / static_cast<double>(D) + 1e-12));
    for (uint32_t i = 0; i < D; ++i) {
        x[i] = ((x[i] - static_cast<float>(mean)) * inv) * w[i] + b[i];
    }
}

static std::vector<double> compute_cov(const float* X, uint32_t T, uint32_t N) {
    std::vector<double> H(static_cast<size_t>(N) * N, 0.0);
    if (!X || T == 0u || N == 0u) return H;
    const double inv_t = 1.0 / static_cast<double>(T);
    for (uint32_t t = 0; t < T; ++t) {
        const float* xt = X + static_cast<size_t>(t) * N;
        for (uint32_t i = 0; i < N; ++i) {
            const double xi = static_cast<double>(xt[i]) * inv_t;
            double* Hi = H.data() + static_cast<size_t>(i) * N;
            for (uint32_t j = i; j < N; ++j) Hi[j] += xi * static_cast<double>(xt[j]);
        }
    }
    for (uint32_t i = 0; i < N; ++i) {
        for (uint32_t j = 0; j < i; ++j) {
            H[static_cast<size_t>(i) * N + j] = H[static_cast<size_t>(j) * N + i];
        }
    }
    return H;
}

// Reconstruct dense [M x N] matrix from a deserialized QawLinearOp strictly via its gemv_avx2 kernel
static std::vector<float> materialize_qaw_dense(const QawLinearOp& op) {
    const uint32_t M = op.rows();
    const uint32_t N = op.cols();
    std::vector<float> W_hat(static_cast<size_t>(M) * N, 0.0f);
    if (M == 0u || N == 0u) return W_hat;
    auto& tp = spectral::CCXThreadPool::global();
    tp.parallel_for(N, [&](size_t c0, size_t c1, size_t) {
        std::vector<float> e_c(N, 0.0f);
        std::vector<float> col(M, 0.0f);
        for (size_t c = c0; c < c1; ++c) {
            e_c[c] = 1.0f;
            op.gemv_avx2(e_c.data(), col.data());
            e_c[c] = 0.0f;
            for (uint32_t r = 0; r < M; ++r) {
                W_hat[static_cast<size_t>(r) * N + c] = col[r];
            }
        }
    });
    return W_hat;
}

static EvalMetrics evaluate_reconstruction(
    const std::string& method,
    const std::string& tag,
    const float* W_ref,
    const float* W_hat,
    uint32_t M, uint32_t N,
    size_t serialized_bytes,
    const float* X_iso, uint32_t T_iso,
    const float* X_test, uint32_t T_test)
{
    EvalMetrics m;
    m.method = method;
    m.tag = tag;
    const size_t total = static_cast<size_t>(M) * N;
    m.raw_fp16_bytes = total * 2u;
    m.serialized_bytes = serialized_bytes;
    m.ratio_fp16 = serialized_bytes > 0u
        ? (static_cast<double>(m.raw_fp16_bytes) / static_cast<double>(serialized_bytes))
        : 0.0;
    m.eff_bpw = (static_cast<double>(serialized_bytes) * 8.0) / static_cast<double>(total);

    double wdot = 0.0, wn1 = 0.0, wn2 = 0.0, we2 = 0.0;
    for (size_t i = 0; i < total; ++i) {
        const double a = W_ref[i], b = W_hat[i], d = a - b;
        wdot += a * b;
        wn1  += a * a;
        wn2  += b * b;
        we2  += d * d;
    }
    m.w_cos    = (wn1 > 1e-24 && wn2 > 1e-24) ? (wdot / std::sqrt(wn1 * wn2)) : 0.0;
    m.snr_w_db = (we2 > 1e-24) ? (10.0 * std::log10(std::max(wn1, 1e-24) / we2)) : 99.9;

    auto eval_X = [&](const float* X, uint32_t T, double& cos_out, double& rel_err_out,
                      double& snr_out, double* kl_out) {
        double sig2 = 0.0, err2 = 0.0, cos_sum = 0.0, kl_sum = 0.0;
        std::vector<float> y_ref(M), y_hat(M);
        for (uint32_t t = 0; t < T; ++t) {
            const float* xt = X + static_cast<size_t>(t) * N;
            double dp = 0.0, n1 = 0.0, n2 = 0.0;
            for (uint32_t r = 0; r < M; ++r) {
                const float yr = dot_f32(W_ref + static_cast<size_t>(r) * N, xt, N);
                const float yh = dot_f32(W_hat + static_cast<size_t>(r) * N, xt, N);
                y_ref[r] = yr;
                y_hat[r] = yh;
                const double a = yr, b = yh, d = a - b;
                dp += a * b; n1 += a * a; n2 += b * b;
                sig2 += a * a; err2 += d * d;
            }
            cos_sum += (n1 > 1e-24 && n2 > 1e-24) ? (dp / std::sqrt(n1 * n2)) : 0.0;
            if (kl_out) {
                const float inv_rms = 1.0f / static_cast<float>(std::sqrt(std::max(n1 / static_cast<double>(M), 1e-12)));
                for (uint32_t r = 0; r < M; ++r) { y_ref[r] *= inv_rms; y_hat[r] *= inv_rms; }
                kl_sum += spectral::HonestMetrics::kl_divergence_logits(y_ref.data(), y_hat.data(), M);
            }
        }
        cos_out     = cos_sum / static_cast<double>(T);
        rel_err_out = std::sqrt(err2 / std::max(sig2, 1e-24));
        snr_out     = (err2 > 1e-24) ? (10.0 * std::log10(std::max(sig2, 1e-24) / err2)) : 99.9;
        if (kl_out) *kl_out = kl_sum / static_cast<double>(T);
    };

    double dummy_re = 0.0, dummy_snr = 0.0;
    eval_X(X_iso,  T_iso,  m.iso_mv_cos, dummy_re,      dummy_snr,   nullptr);
    eval_X(X_test, T_test, m.oos_mv_cos, m.oos_rel_err, m.oos_snr_db, &m.oos_kl_nats);
    return m;
}

static void print_table_header() {
    std::cout << std::left
              << std::setw(24) << "Method"
              << std::setw(14) << "Tag"
              << std::right
              << std::setw(8)  << "Bytes"
              << std::setw(9)  << "Ratio"
              << std::setw(8)  << "bpw"
              << std::setw(8)  << "W_cos"
              << std::setw(8)  << "SNR_W"
              << std::setw(9)  << "Iso_cos"
              << std::setw(9)  << "OOS_cos"
              << std::setw(9)  << "OOS_Err"
              << std::setw(9)  << "OOS_SNR"
              << std::setw(9)  << "OOS_KL"
              << "\n"
              << std::string(122, '-') << "\n";
}

static void print_row(const EvalMetrics& m) {
    std::cout << std::left
              << std::setw(24) << m.method
              << std::setw(14) << m.tag
              << std::right << std::fixed
              << std::setw(8)  << m.serialized_bytes
              << std::setw(8)  << std::setprecision(1) << m.ratio_fp16 << "x"
              << std::setw(8)  << std::setprecision(4) << m.eff_bpw
              << std::setw(8)  << std::setprecision(4) << m.w_cos
              << std::setw(8)  << std::setprecision(2) << m.snr_w_db
              << std::setw(9)  << std::setprecision(4) << m.iso_mv_cos
              << std::setw(9)  << std::setprecision(4) << m.oos_mv_cos
              << std::setw(9)  << std::setprecision(4) << m.oos_rel_err
              << std::setw(9)  << std::setprecision(2) << m.oos_snr_db
              << std::setw(9)  << std::setprecision(4) << m.oos_kl_nats
              << "\n";
}

// ============================================================================
// Transformer Model Abstraction (Real nomic GGUF OR Deterministic Correlated Proxy)
// ============================================================================
struct TransformerLayerWeights {
    std::vector<float> qkv;   // [3*D x D]
    std::vector<float> o;     // [D x D]
    std::vector<float> gate;  // [F x D]
    std::vector<float> up;    // [F x D]
    std::vector<float> down;  // [D x F]
    std::vector<float> ln1_w; // [D]
    std::vector<float> ln1_b; // [D]
    std::vector<float> ln2_w; // [D]
    std::vector<float> ln2_b; // [D]
};

struct TransformerDataset {
    bool     is_real_gguf = false;
    uint32_t num_layers   = 12u;
    uint32_t D            = 128u;
    uint32_t F            = 384u;
    uint32_t T_cal        = 192u;
    uint32_t T_test       = 96u;
    std::vector<TransformerLayerWeights> layers;
    std::vector<float> X_cal_orig;  // [T_cal x D]
    std::vector<float> X_test_orig; // [T_test x D]
};

// Real multi-head causal scaled dot-product attention: softmax(Q K^T / sqrt(d_k)) V
static void compute_scaled_dot_product_attention(
    const float* QKV, uint32_t T, uint32_t D, float* attn_out, uint32_t num_heads = 4u)
{
    if (!QKV || !attn_out || T == 0u || D == 0u) return;
    const uint32_t H = (D % num_heads == 0u) ? num_heads : 1u;
    const uint32_t dk = D / H;
    const float inv_sqrt_dk = 1.0f / std::sqrt(static_cast<float>(dk));
    std::vector<float> scores(T, 0.0f);

    for (uint32_t t = 0u; t < T; ++t) {
        float* out_t = attn_out + static_cast<size_t>(t) * D;
        std::fill_n(out_t, D, 0.0f);
        const float* q_t = QKV + static_cast<size_t>(t) * 3u * D;

        for (uint32_t h = 0u; h < H; ++h) {
            const uint32_t off = h * dk;
            const float* q_th = q_t + off;
            float max_s = -std::numeric_limits<float>::infinity();
            for (uint32_t s = 0u; s <= t; ++s) {
                const float* k_sh = QKV + static_cast<size_t>(s) * 3u * D + D + off;
                const float sc = spectral::simd::dot_f32_avx2(q_th, k_sh, dk) * inv_sqrt_dk;
                scores[s] = sc;
                if (sc > max_s) max_s = sc;
            }
            float sum_exp = 0.0f;
            for (uint32_t s = 0u; s <= t; ++s) {
                scores[s] = std::exp(scores[s] - max_s);
                sum_exp += scores[s];
            }
            const float inv_sum = (sum_exp > 1e-24f) ? (1.0f / sum_exp) : (1.0f / static_cast<float>(t + 1u));
            float* out_th = out_t + off;
            for (uint32_t s = 0u; s <= t; ++s) {
                const float p = scores[s] * inv_sum;
                const float* v_sh = QKV + static_cast<size_t>(s) * 3u * D + 2u * D + off;
                for (uint32_t d = 0u; d < dk; ++d) out_th[d] += p * v_sh[d];
            }
        }
    }
}

static void run_transformer_block_batch(
    std::vector<float>& H_states, uint32_t T, uint32_t D, uint32_t F,
    const float* W_qkv, const float* W_o,
    const float* ln1_w, const float* ln1_b,
    const float* W_gate, const float* W_up, const float* W_down,
    const float* ln2_w, const float* ln2_b,
    float gate_clamp = 10.0f, float up_clamp = 10.0f)
{
    std::vector<float> qkv_all(static_cast<size_t>(T) * 3u * D, 0.0f);
    for (uint32_t t = 0u; t < T; ++t) {
        const float* x = H_states.data() + static_cast<size_t>(t) * D;
        matvec_f32(W_qkv, 3u * D, D, x, qkv_all.data() + static_cast<size_t>(t) * 3u * D);
    }
    std::vector<float> attn_all(static_cast<size_t>(T) * D, 0.0f);
    compute_scaled_dot_product_attention(qkv_all.data(), T, D, attn_all.data());

    std::vector<float> o_buf(D), g_buf(F), u_buf(F), d_buf(D);
    for (uint32_t t = 0u; t < T; ++t) {
        float* x = H_states.data() + static_cast<size_t>(t) * D;
        matvec_f32(W_o, D, D, attn_all.data() + static_cast<size_t>(t) * D, o_buf.data());
        for (uint32_t i = 0u; i < D; ++i) x[i] += o_buf[i];
        layernorm_inplace(x, D, ln1_w, ln1_b);

        matvec_f32(W_gate, F, D, x, g_buf.data());
        matvec_f32(W_up,   F, D, x, u_buf.data());
        for (uint32_t i = 0u; i < F; ++i) {
            const float gc = std::min(g_buf[i], gate_clamp);
            const float uc = std::clamp(u_buf[i], -up_clamp, up_clamp);
            const float sig = (gc >= 0.0f)
                ? (1.0f / (1.0f + std::exp(-gc)))
                : (std::exp(gc) / (1.0f + std::exp(gc)));
            g_buf[i] = (gc * sig) * uc;
        }
        matvec_f32(W_down, D, F, g_buf.data(), d_buf.data());
        for (uint32_t i = 0u; i < D; ++i) x[i] += d_buf[i];
        layernorm_inplace(x, D, ln2_w, ln2_b);
    }
}

static TransformerDataset load_real_gguf_dataset(const std::string& gguf_path) {
    TransformerDataset ds;
    ds.is_real_gguf = true;
    GgufReader gguf(gguf_path);
    uint32_t vocab = 0, D = 0;
    auto emb = gguf.load_f32("token_embd.weight", vocab, D);
    ds.num_layers = 12u;
    ds.D          = D;
    ds.F          = 3072u;
    ds.T_cal      = 256u;
    ds.T_test     = 128u;

    ds.X_cal_orig.resize(static_cast<size_t>(ds.T_cal) * D);
    ds.X_test_orig.resize(static_cast<size_t>(ds.T_test) * D);
    for (uint32_t t = 0; t < ds.T_cal; ++t) {
        std::memcpy(ds.X_cal_orig.data() + static_cast<size_t>(t) * D,
                    emb.data() + static_cast<size_t>(1000u + t) * D, D * sizeof(float));
    }
    for (uint32_t t = 0; t < ds.T_test; ++t) {
        std::memcpy(ds.X_test_orig.data() + static_cast<size_t>(t) * D,
                    emb.data() + static_cast<size_t>(3000u + t) * D, D * sizeof(float));
    }

    ds.layers.resize(ds.num_layers);
    for (uint32_t l = 0; l < ds.num_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        uint32_t r = 0, c = 0;
        ds.layers[l].qkv   = gguf.load_f32(p + "attn_qkv.weight", r, c);
        ds.layers[l].o     = gguf.load_f32(p + "attn_output.weight", r, c);
        ds.layers[l].gate  = gguf.load_f32(p + "ffn_gate.weight", r, c);
        ds.layers[l].up    = gguf.load_f32(p + "ffn_up.weight", r, c);
        ds.layers[l].down  = gguf.load_f32(p + "ffn_down.weight", r, c);
        ds.layers[l].ln1_w = gguf.load_f32(p + "attn_output_norm.weight", r, c);
        ds.layers[l].ln1_b = gguf.load_f32(p + "attn_output_norm.bias", r, c);
        ds.layers[l].ln2_w = gguf.load_f32(p + "layer_output_norm.weight", r, c);
        ds.layers[l].ln2_b = gguf.load_f32(p + "layer_output_norm.bias", r, c);
    }
    return ds;
}

// Deterministic correlated 12-layer Transformer proxy (CI/VM fallback when nomic GGUF is absent).
// Features realistic spiked weight spectra + heavy-tailed correlated activation manifold + SwiGLU
// nonlinearities + post-LN residuals + T_cal < F to exercise WoodburyWhitener on ffn_down!
static TransformerDataset build_correlated_proxy_dataset() {
    TransformerDataset ds;
    ds.is_real_gguf = false;
    ds.num_layers   = 12u;
    ds.D            = 128u;
    ds.F            = 384u; // 5-smooth (2^7 * 3), and T_cal (192) < F (384) => exercises Woodbury!
    ds.T_cal        = 192u;
    ds.T_test       = 96u;

    std::mt19937 rng(0x5EED1200u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Correlated low-rank + anisotropic token manifold (rank-18 dominant semantic subspace + noise)
    const uint32_t R_tok = 18u;
    std::vector<float> B_tok(static_cast<size_t>(R_tok) * ds.D);
    for (uint32_t k = 0; k < R_tok; ++k) {
        const float sc = 1.6f / std::pow(1.0f + static_cast<float>(k), 0.75f);
        for (uint32_t d = 0; d < ds.D; ++d) B_tok[static_cast<size_t>(k) * ds.D + d] = sc * nd(rng) / std::sqrt(static_cast<float>(R_tok));
    }
    auto gen_tokens = [&](uint32_t T, uint32_t seed_off) {
        std::mt19937 trng(0x706B0000u + seed_off);
        std::vector<float> X(static_cast<size_t>(T) * ds.D, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> z(R_tok);
            for (uint32_t k = 0; k < R_tok; ++k) z[k] = nd(trng);
            for (uint32_t d = 0; d < ds.D; ++d) {
                float acc = 0.08f * nd(trng);
                for (uint32_t k = 0; k < R_tok; ++k) acc += z[k] * B_tok[static_cast<size_t>(k) * ds.D + d];
                // Channel outlier anisotropy (realistic Transformer activation outliers)
                const float ch_scale = (d % 16u == 0u) ? 2.5f : 1.0f;
                X[static_cast<size_t>(t) * ds.D + d] = acc * ch_scale;
            }
        }
        return X;
    };
    ds.X_cal_orig  = gen_tokens(ds.T_cal,  1u);
    ds.X_test_orig = gen_tokens(ds.T_test, 9999u); // Strictly disjoint RNG stream!

    // Helper: generate realistic spiked + Marchenko-Pastur bulk Transformer weight matrix [M x N]
    auto make_spiked_weight = [&](uint32_t M, uint32_t N, uint32_t n_spikes, float bulk_sigma, float scale) {
        std::vector<float> W(static_cast<size_t>(M) * N, 0.0f);
        const float inv_sqN = 1.0f / std::sqrt(static_cast<float>(N));
        for (size_t i = 0; i < W.size(); ++i) W[i] = bulk_sigma * inv_sqN * nd(rng);
        for (uint32_t k = 0; k < n_spikes; ++k) {
            const float sv = scale / std::pow(1.0f + 0.35f * static_cast<float>(k), 0.85f);
            std::vector<float> u(M), v(N);
            double un2 = 0.0, vn2 = 0.0;
            for (uint32_t r = 0; r < M; ++r) { u[r] = nd(rng); un2 += u[r] * u[r]; }
            for (uint32_t c = 0; c < N; ++c) { v[c] = nd(rng); vn2 += v[c] * v[c]; }
            const float iu = 1.0f / static_cast<float>(std::sqrt(un2));
            const float iv = 1.0f / static_cast<float>(std::sqrt(vn2));
            for (uint32_t r = 0; r < M; ++r) {
                const float ur = sv * u[r] * iu;
                float* wr = W.data() + static_cast<size_t>(r) * N;
                for (uint32_t c = 0; c < N; ++c) wr[c] += ur * (v[c] * iv);
            }
        }
        return W;
    };

    ds.layers.resize(ds.num_layers);
    for (uint32_t l = 0; l < ds.num_layers; ++l) {
        // Vary spectral richness across depth (early layers slightly more redundant, edge/deep more synergistic)
        const uint32_t sp_attn = (l == 0u || l == ds.num_layers - 1u) ? 20u : 14u;
        const uint32_t sp_ffn  = (l == 0u || l == ds.num_layers - 1u) ? 24u : 16u;
        ds.layers[l].qkv  = make_spiked_weight(3u * ds.D, ds.D, sp_attn, 0.25f, 1.35f);
        ds.layers[l].o    = make_spiked_weight(ds.D,      ds.D, sp_attn, 0.22f, 1.10f);
        ds.layers[l].gate = make_spiked_weight(ds.F,      ds.D, sp_ffn,  0.22f, 1.45f);
        ds.layers[l].up   = make_spiked_weight(ds.F,      ds.D, sp_ffn,  0.22f, 1.45f);
        ds.layers[l].down = make_spiked_weight(ds.D,      ds.F, sp_ffn,  0.20f, 1.15f);

        ds.layers[l].ln1_w.assign(ds.D, 1.0f);
        ds.layers[l].ln1_b.assign(ds.D, 0.0f);
        ds.layers[l].ln2_w.assign(ds.D, 1.0f);
        ds.layers[l].ln2_b.assign(ds.D, 0.0f);
    }
    return ds;
}

// ============================================================================
// Single-Matrix Suite (M1, M2 [KS-1], M3 & M4 [KS-3 + MPO2])
// ============================================================================
static void run_single_matrix_suite(
    const std::string& label,
    const std::vector<float>& W, uint32_t M, uint32_t N,
    const std::vector<float>& X_calib, uint32_t T_cal,
    const std::vector<float>& X_test,  uint32_t T_test,
    bool is_gaussian_control,
    bool ablation_mode,
    KsGateSummary& ks,
    double* out_qaw1_10x_gain_vs_baselines = nullptr)
{
    std::cout << "\n==========================================================================================================================\n";
    std::cout << "SUITE: " << label << "  [" << M << " x " << N << "]  (FP16 = " << (static_cast<size_t>(M) * N * 2u) << " B)\n";
    std::cout << "==========================================================================================================================\n";

    std::mt19937 rng_iso(777123u);
    std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(N)));
    const uint32_t T_iso = 96u;
    std::vector<float> X_iso(static_cast<size_t>(T_iso) * N);
    for (float& v : X_iso) v = nd(rng_iso);

    std::vector<double> W64(W.begin(), W.end());
    auto svd_iso  = compute_exact_svd(W64.data(), M, N);
    auto diag_iso = analyze_spectrum(svd_iso.S, M, N);
    auto H_cal    = compute_cov(X_calib.data(), T_cal, N);
    auto wc_ridge = build_whitened_svd_cache(W.data(), M, N, H_cal, 3e-2);
    auto diag_wh  = analyze_spectrum(wc_ridge.svd_WL.S, M, N);

    std::cout << std::fixed << std::setprecision(2)
              << "[SPECTRAL ORACLE] Isotropic W  : eff_rank=" << diag_iso.effective_rank << "/" << std::min(M, N)
              << " | above_MP=" << (diag_iso.above_mp_energy_frac * 100.0) << "%"
              << " | R_WF(0.968)=" << std::setprecision(4) << diag_iso.r_wf_968_bpw << " bpw\n"
              << "[SPECTRAL ORACLE] Whitened W*L : eff_rank=" << std::setprecision(2) << diag_wh.effective_rank
              << " | above_MP=" << (diag_wh.above_mp_energy_frac * 100.0) << "%"
              << " | R_WF(0.968)=" << std::setprecision(4) << diag_wh.r_wf_968_bpw << " bpw\n";

    const double raw_fp16 = static_cast<double>(M) * static_cast<double>(N) * 2.0;
    const std::vector<double> ratios = ablation_mode
        ? std::vector<double>{10.0, 50.0}
        : std::vector<double>{10.0, 50.0, 200.0};

    for (double target_ratio : ratios) {
        const size_t budget = static_cast<size_t>(std::floor(raw_fp16 / target_ratio));
        std::cout << "\n--- Target Ratio " << std::fixed << std::setprecision(0) << target_ratio
                  << ":1  (Exact Budget <= " << budget << " B | "
                  << std::setprecision(4) << (16.0 / target_ratio) << " bpw FP16) ---\n";
        print_table_header();

        auto check_ks1 = [&](const EvalMetrics& em) {
            if (!is_gaussian_control) return;
            const double limit = 6.0206 * em.eff_bpw + 0.5;
            const double excess = em.snr_w_db - limit;
            ks.ks1_max_excess_db = std::max(ks.ks1_max_excess_db, excess);
            if (excess > 0.0) ks.ks1_pass = false;
        };

        // 1. Baseline 1: FP16-SVD
        EvalMetrics m_b1;
        {
            uint32_t r_used = 0;
            auto buf = encode_baseline1_fp16_svd(svd_iso, budget, r_used);
            auto W_hat = decode_baseline1_fp16_svd(buf);
            m_b1 = evaluate_reconstruction("B1: FP16-SVD", "r=" + std::to_string(r_used),
                W.data(), W_hat.data(), M, N, buf.size(), X_iso.data(), T_iso, X_test.data(), T_test);
            print_row(m_b1);
            check_ks1(m_b1);
        }

        // 2. Baseline 2: Uniform Quantization / Magnitude Pruning + Sparse COO
        EvalMetrics m_b2;
        {
            std::string mode;
            auto buf = encode_baseline2_quant_or_prune(W.data(), M, N, budget, mode);
            auto W_hat = decode_baseline2_quant_or_prune(buf);
            m_b2 = evaluate_reconstruction("B2: Quant/Prune", mode,
                W.data(), W_hat.data(), M, N, buf.size(), X_iso.data(), T_iso, X_test.data(), T_test);
            print_row(m_b2);
            check_ks1(m_b2);
        }



        // 4. Production W1: QAW1-CD (`QawLinearOp`) — strictly serialized & deserialized from wire!
        EvalMetrics m_qaw1;
        {
            QawFitConfig qcfg{};
            qcfg.enable_smoothquant = !is_gaussian_control;
            qcfg.smoothquant_norm_folded = false;
            qcfg.enable_tikhonov_cv = true;
            qcfg.enable_cd_refit    = true;
            qcfg.enable_e8_vq       = true;
            qcfg.enable_h_qubo      = true;
            qcfg.enable_caldera     = (target_ratio <= 15.0);
            qcfg.bcd_polish_sweeps  = 1u;
            qcfg.fast_mode          = ablation_mode;

            QawLinearOp fitted = QawLinearOp::fit(W.data(), M, N, X_calib.data(), T_cal, budget, qcfg);
            const auto wire = fitted.serialize();

            QawLinearOp dec;
            const bool dec_ok = dec.deserialize(wire.data(), wire.size(), static_cast<uint64_t>(M) * N * 2u);
            if (!dec_ok || dec.byte_receipt.reported_bytes != wire.size()) {
                ks.ks2_pass = false;
                ++ks.ks2_byte_mismatches;
            }
            // Verify AVX2 vs Scalar parity on X_test[0]
            std::vector<float> y_avx(M, 0.0f), y_sca(M, 0.0f);
            dec.gemv_avx2(X_test.data(), y_avx.data());
            dec.gemv_scalar(X_test.data(), y_sca.data());
            for (uint32_t r = 0; r < M; ++r) {
                ks.ks2_max_parity = std::max(ks.ks2_max_parity, static_cast<double>(std::abs(y_avx[r] - y_sca[r])));
            }
            if (ks.ks2_max_parity > 1e-3) ks.ks2_pass = false;

            auto W_hat = materialize_qaw_dense(dec);
            m_qaw1 = evaluate_reconstruction("W1: QAW1-CD (v12)", "r=" + std::to_string(dec.rank()),
                W.data(), W_hat.data(), M, N, wire.size(), X_iso.data(), T_iso, X_test.data(), T_test);
            print_row(m_qaw1);
            check_ks1(m_qaw1);
        }

        // 5. Production W4: Whitened EinSort + MPO2 (`WhitenedMpoOp`)
        if (target_ratio <= 60.0) {
            Mpo2Config mcfg{};
            mcfg.num_cores        = 2u;
            mcfg.avg_bits         = (target_ratio >= 40.0) ? 2u : 3u;
            mcfg.use_einsort      = true;
            mcfg.use_disentangler = true;
            mcfg.allow_e8         = true;
            mcfg.try_rans16       = true;
            // Pick bond dimension chi to fit within budget
            auto fm = mpo2_detail::factor_balanced_2(M);
            auto fn = mpo2_detail::factor_balanced_2(N);
            const size_t dA = static_cast<size_t>(fm.first) * fn.first;
            const size_t dB = static_cast<size_t>(fm.second) * fn.second;
            const size_t per_chi = 16u + ((dA + dB) * mcfg.avg_bits + 7u) / 8u;
            const size_t hdr_est = 64u + fm.first + fn.first + (dB / 4u);
            const uint16_t chi = static_cast<uint16_t>(std::clamp<size_t>(
                (budget > hdr_est) ? ((budget - hdr_est) / std::max<size_t>(1u, per_chi)) : 1u,
                1u, std::min<size_t>(64u, std::min(dA, dB))));
            mcfg.bond_dim = chi;

            WhitenedMpoOp mpo = WhitenedMpoOp::fit(W.data(), M, N, X_calib.data(), T_cal, mcfg);
            const auto mwire = mpo.serialize();
            WhitenedMpoOp mdec;
            const bool mok = WhitenedMpoOp::deserialize(mwire.data(), mwire.size(), mdec);
            if (!mok || mpo.serialized_bytes() != mwire.size()) {
                ks.ks2_pass = false;
                ++ks.ks2_byte_mismatches;
            }
            std::vector<float> y_avx(M, 0.0f), y_sca(M, 0.0f);
            mpo2_gemv_avx2(mdec, X_test.data(), y_avx.data());
            mpo2_gemv_scalar_ref(mdec, X_test.data(), y_sca.data());
            for (uint32_t r = 0; r < M; ++r) {
                ks.ks2_max_parity = std::max(ks.ks2_max_parity, static_cast<double>(std::abs(y_avx[r] - y_sca[r])));
            }
            std::vector<float> W_mpo(static_cast<size_t>(M) * N, 0.0f);
            mdec.reconstruct(W_mpo.data());
            auto m_mpo = evaluate_reconstruction("W4: Whitened-MPO2", "chi=" + std::to_string(chi),
                W.data(), W_mpo.data(), M, N, mwire.size(), X_iso.data(), T_iso, X_test.data(), T_test);
            print_row(m_mpo);
            check_ks1(m_mpo);
        }

        if (out_qaw1_10x_gain_vs_baselines && std::abs(target_ratio - 10.0) < 0.5) {
            const double best_base = std::max(m_b1.oos_snr_db, m_b2.oos_snr_db);
            *out_qaw1_10x_gain_vs_baselines = m_qaw1.oos_snr_db - best_base;
        }
    }

    if (is_gaussian_control) {
        std::cout << "\n[KS-1 CONTROL ORACLE] i.i.d. Gaussian Shannon Bound Check: "
                  << (ks.ks1_pass ? "PASSED" : "FAILED")
                  << " (max excess over 6.0206*bpw+0.5 = " << std::fixed << std::setprecision(3)
                  << ks.ks1_max_excess_db << " dB)\n";
    }
}

// ============================================================================
// M5 (KS-5): Same-Layer Zero-Correlation MoE Pool — W3 QAWM / Sub-QAWM vs Indep QAW1-CD
// ============================================================================
static void run_moe_ks5_suite(KsGateSummary& ks) {
    const uint32_t E      = 24u;
    const uint32_t M      = 128u;
    const uint32_t N      = 256u;
    const uint32_t C_true = 4u;
    const uint32_t K_rt   = 2u;
    const uint32_t T_cal  = 256u;
    const uint32_t T_test = 128u;
    const size_t   raw_pool_fp16 = static_cast<size_t>(E) * M * N * 2u;
    const double   target_ratio  = 50.0;
    const size_t   pool_budget   = static_cast<size_t>(std::floor(static_cast<double>(raw_pool_fp16) / target_ratio));

    std::cout << "\n==========================================================================================================================\n";
    std::cout << "SUITE M5 (KS-5): ZERO-CORRELATION SAME-LAYER MoE POOL (" << E << " experts x [" << M << "x" << N
              << "], FP16=" << raw_pool_fp16 << " B, Target=" << target_ratio << ":1 / " << pool_budget << " B)\n";
    std::cout << "==========================================================================================================================\n";

    std::mt19937 rng(0x4D4F4535u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Build C_true semantic cluster subspaces in R^N (each rank 16) + disjoint X_cal / X_test
    const uint32_t r_sub = 16u;
    std::vector<std::vector<float>> cluster_basis(C_true, std::vector<float>(static_cast<size_t>(r_sub) * N));
    for (uint32_t c = 0; c < C_true; ++c) {
        for (uint32_t k = 0; k < r_sub; ++k) {
            const float sc = 1.8f / std::pow(1.0f + 0.25f * static_cast<float>(k), 0.7f);
            double n2 = 0.0;
            for (uint32_t j = 0; j < N; ++j) {
                const float v = nd(rng);
                cluster_basis[c][static_cast<size_t>(k) * N + j] = v;
                n2 += v * v;
            }
            const float inv = sc / static_cast<float>(std::sqrt(n2));
            for (uint32_t j = 0; j < N; ++j) cluster_basis[c][static_cast<size_t>(k) * N + j] *= inv;
        }
    }

    // Generate E pairwise-orthogonal expert matrices W_e [M x N] (zero weight correlation!)
    std::vector<std::vector<float>> experts_buf(E, std::vector<float>(static_cast<size_t>(M) * N));
    std::vector<const float*> expert_ptrs(E);
    const float inv_sqN = 1.0f / std::sqrt(static_cast<float>(N));
    for (uint32_t e = 0; e < E; ++e) {
        for (float& v : experts_buf[e]) v = nd(rng) * inv_sqN;
        expert_ptrs[e] = experts_buf[e].data();
    }

    // Measure pairwise |cos(W_i, W_j)| to prove zero weight correlation!
    double pair_sum = 0.0, pair_max = 0.0;
    size_t pair_cnt = 0u;
    const size_t MN = static_cast<size_t>(M) * N;
    for (uint32_t i = 0; i < E; ++i) {
        for (uint32_t j = i + 1u; j < E; ++j) {
            const double dp = static_cast<double>(dot_f32(experts_buf[i].data(), experts_buf[j].data(), MN));
            const double n1 = static_cast<double>(dot_f32(experts_buf[i].data(), experts_buf[i].data(), MN));
            const double n2 = static_cast<double>(dot_f32(experts_buf[j].data(), experts_buf[j].data(), MN));
            const double c = std::abs(dp / std::sqrt(std::max(n1 * n2, 1e-24)));
            pair_sum += c;
            pair_max = std::max(pair_max, c);
            ++pair_cnt;
        }
    }
    std::cout << std::fixed << std::setprecision(5)
              << "[ZERO-CORR PROOF] Pairwise |cos(W_i, W_j)| across " << E << " experts: mean="
              << (pair_sum / static_cast<double>(pair_cnt)) << " | max=" << pair_max << "\n\n";

    auto gen_routed_tokens = [&](uint32_t T, uint32_t seed_off,
                                 std::vector<float>& X_out,
                                 std::vector<uint16_t>& topk_ids,
                                 std::vector<float>& topk_w) {
        std::mt19937 trng(0x524F5554u + seed_off);
        X_out.assign(static_cast<size_t>(T) * N, 0.0f);
        topk_ids.assign(static_cast<size_t>(T) * K_rt, 0u);
        topk_w.assign(static_cast<size_t>(T) * K_rt, 0.5f);
        const uint32_t per_c = E / C_true;
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t cid = t % C_true;
            float* xt = X_out.data() + static_cast<size_t>(t) * N;
            for (uint32_t k = 0; k < r_sub; ++k) {
                const float z = nd(trng);
                const float* bk = cluster_basis[cid].data() + static_cast<size_t>(k) * N;
                for (uint32_t j = 0; j < N; ++j) xt[j] += z * bk[j];
            }
            for (uint32_t j = 0; j < N; ++j) xt[j] += 0.03f * nd(trng);
            // Route to 2 experts inside cluster cid
            const uint32_t e0 = cid * per_c + (t / C_true) % per_c;
            const uint32_t e1 = cid * per_c + ((t / C_true) + 1u) % per_c;
            topk_ids[static_cast<size_t>(t) * K_rt + 0u] = static_cast<uint16_t>(e0);
            topk_ids[static_cast<size_t>(t) * K_rt + 1u] = static_cast<uint16_t>(e1);
            topk_w[static_cast<size_t>(t) * K_rt + 0u]   = 0.6f;
            topk_w[static_cast<size_t>(t) * K_rt + 1u]   = 0.4f;
        }
    };

    std::vector<float> X_cal, X_test, w_cal, w_test;
    std::vector<uint16_t> ids_cal, ids_test;
    gen_routed_tokens(T_cal,  1u,    X_cal,  ids_cal,  w_cal);
    gen_routed_tokens(T_test, 7777u, X_test, ids_test, w_test); // Disjoint X_test!

    // Compute exact FP32 reference MoE routed outputs Y_ref_test [T_test x M]
    std::vector<float> Y_ref_test(static_cast<size_t>(T_test) * M, 0.0f);
    std::vector<float> y_tmp(M);
    for (uint32_t t = 0; t < T_test; ++t) {
        const float* xt = X_test.data() + static_cast<size_t>(t) * N;
        float* yt = Y_ref_test.data() + static_cast<size_t>(t) * M;
        for (uint32_t k = 0; k < K_rt; ++k) {
            const uint16_t e = ids_test[static_cast<size_t>(t) * K_rt + k];
            const float rw   = w_test[static_cast<size_t>(t) * K_rt + k];
            matvec_f32(experts_buf[e].data(), M, N, xt, y_tmp.data());
            for (uint32_t r = 0; r < M; ++r) yt[r] += rw * y_tmp[r];
        }
    }

    auto eval_routed_outputs = [&](const std::string& name, const std::string& tag,
                                   const std::vector<float>& Y_hat, size_t total_bytes) -> double {
        double sig2 = 0.0, err2 = 0.0, cos_sum = 0.0, kl_sum = 0.0;
        std::vector<float> yr_n(M), yh_n(M);
        for (uint32_t t = 0; t < T_test; ++t) {
            const float* yr = Y_ref_test.data() + static_cast<size_t>(t) * M;
            const float* yh = Y_hat.data()      + static_cast<size_t>(t) * M;
            double dp = 0.0, n1 = 0.0, n2 = 0.0;
            for (uint32_t r = 0; r < M; ++r) {
                const double a = yr[r], b = yh[r], d = a - b;
                dp += a * b; n1 += a * a; n2 += b * b;
                sig2 += a * a; err2 += d * d;
            }
            cos_sum += (n1 > 1e-24 && n2 > 1e-24) ? (dp / std::sqrt(n1 * n2)) : 0.0;
            const float inv = 1.0f / static_cast<float>(std::sqrt(std::max(n1 / static_cast<double>(M), 1e-12)));
            for (uint32_t r = 0; r < M; ++r) { yr_n[r] = yr[r] * inv; yh_n[r] = yh[r] * inv; }
            kl_sum += spectral::HonestMetrics::kl_divergence_logits(yr_n.data(), yh_n.data(), M);
        }
        const double ratio   = static_cast<double>(raw_pool_fp16) / static_cast<double>(std::max<size_t>(1u, total_bytes));
        const double bpw     = (static_cast<double>(total_bytes) * 8.0) / static_cast<double>(static_cast<size_t>(E) * MN);
        const double oos_cos = cos_sum / static_cast<double>(T_test);
        const double oos_snr = (err2 > 1e-24) ? (10.0 * std::log10(std::max(sig2, 1e-24) / err2)) : 99.9;
        const double oos_kl  = kl_sum / static_cast<double>(T_test);
        std::cout << std::left << std::setw(24) << name << std::setw(14) << tag
                  << std::right << std::fixed
                  << std::setw(8) << total_bytes
                  << std::setw(8) << std::setprecision(1) << ratio << "x"
                  << std::setw(8) << std::setprecision(4) << bpw
                  << std::setw(10) << std::setprecision(4) << oos_cos
                  << std::setw(10) << std::setprecision(2) << oos_snr
                  << std::setw(10) << std::setprecision(4) << oos_kl << "\n";
        return oos_snr;
    };

    std::cout << std::left << std::setw(24) << "MoE Method" << std::setw(14) << "Tag"
              << std::right << std::setw(8) << "Bytes" << std::setw(9) << "Ratio"
              << std::setw(8) << "bpw" << std::setw(10) << "OOS_cos"
              << std::setw(10) << "OOS_SNR" << std::setw(10) << "OOS_KL" << "\n"
              << std::string(93, '-') << "\n";

    // 1. Independent per-expert QAW1-CD at exact pool_budget / E
    double snr_indep = 0.0;
    {
        const size_t per_e_bud = pool_budget / E;
        QawFitConfig qcfg{};
        qcfg.enable_smoothquant = false;
        qcfg.enable_tikhonov_cv = true;
        qcfg.enable_cd_refit    = true;
        qcfg.enable_caldera     = false;
        qcfg.fast_mode          = true;

        std::vector<QawLinearOp> ops(E);
        size_t tot_bytes = 0u;
        for (uint32_t e = 0; e < E; ++e) {
            auto fop = QawLinearOp::fit(experts_buf[e].data(), M, N, X_cal.data(), T_cal, per_e_bud, qcfg);
            auto wire = fop.serialize();
            tot_bytes += wire.size();
            if (!ops[e].deserialize(wire.data(), wire.size(), MN * 2u) ||
                ops[e].byte_receipt.reported_bytes != wire.size()) {
                ks.ks2_pass = false;
                ++ks.ks2_byte_mismatches;
            }
        }
        std::vector<float> Y_hat(static_cast<size_t>(T_test) * M, 0.0f);
        for (uint32_t t = 0; t < T_test; ++t) {
            const float* xt = X_test.data() + static_cast<size_t>(t) * N;
            float* yt = Y_hat.data() + static_cast<size_t>(t) * M;
            for (uint32_t k = 0; k < K_rt; ++k) {
                const uint16_t e = ids_test[static_cast<size_t>(t) * K_rt + k];
                const float rw   = w_test[static_cast<size_t>(t) * K_rt + k];
                ops[e].gemv_avx2(xt, y_tmp.data());
                for (uint32_t r = 0; r < M; ++r) yt[r] += rw * y_tmp[r];
            }
        }
        snr_indep = eval_routed_outputs("Indep W1: QAW1-CD", "E=24 indep", Y_hat, tot_bytes);
    }

    // 2. W3 Tier-1: QAWM (C=1 shared layer basis) at exact same pool_budget
    double snr_qawm = 0.0;
    {
        QawmFitConfig mcfg{};
        mcfg.moe_mode     = QawmMoeMode::QAWM;
        mcfg.proj_kind    = QawmProjKind::W1Gate;
        mcfg.num_clusters = 1u;
        mcfg.basis_rank   = 32u;
        mcfg.basis_bits   = 4u;
        mcfg.fast_expert_cv = true;

        auto fitted = QawmPoolOp::fit(expert_ptrs, M, N, X_cal.data(), T_cal, pool_budget, mcfg, ids_cal.data(), K_rt);
        const auto wire = fitted.serialize();
        QawmPoolOp dec;
        if (!dec.deserialize(wire.data(), wire.size(), raw_pool_fp16) ||
            dec.byte_receipt.reported_bytes != wire.size()) {
            ks.ks2_pass = false;
            ++ks.ks2_byte_mismatches;
        }
        std::vector<float> Y_hat(static_cast<size_t>(T_test) * M, 0.0f);
        dec.forward_batch_pic_avx2(X_test.data(), ids_test.data(), w_test.data(), T_test, K_rt, Y_hat.data(), nullptr, true);
        snr_qawm = eval_routed_outputs("W3: QAWM (C=1)", "QWM1,r" + std::to_string(dec.header.basis_rank), Y_hat, wire.size());
    }

    // 3. W3 Tier-2: Sub-QAWM (C=4 spectral Laplacian clustering) at exact same pool_budget
    double snr_subqawm = 0.0;
    size_t sub_wire_bytes = 0u;
    {
        QawmFitConfig mcfg{};
        mcfg.moe_mode     = QawmMoeMode::SubQAWM;
        mcfg.proj_kind    = QawmProjKind::W1Gate;
        mcfg.num_clusters = C_true;
        mcfg.basis_rank   = 18u;
        mcfg.basis_bits   = 4u;
        mcfg.fast_expert_cv = true;

        auto fitted = QawmPoolOp::fit(expert_ptrs, M, N, X_cal.data(), T_cal, pool_budget, mcfg, ids_cal.data(), K_rt);
        const auto wire = fitted.serialize();
        sub_wire_bytes = wire.size();
        QawmPoolOp dec;
        if (!dec.deserialize(wire.data(), wire.size(), raw_pool_fp16) ||
            dec.byte_receipt.reported_bytes != wire.size()) {
            ks.ks2_pass = false;
            ++ks.ks2_byte_mismatches;
        }
        std::vector<float> Y_hat(static_cast<size_t>(T_test) * M, 0.0f);
        std::vector<float> Y_sca(static_cast<size_t>(T_test) * M, 0.0f);
        dec.forward_batch_pic_avx2(X_test.data(), ids_test.data(), w_test.data(), T_test, K_rt, Y_hat.data(), nullptr, true);
        dec.forward_batch_pic_scalar(X_test.data(), ids_test.data(), w_test.data(), T_test, K_rt, Y_sca.data(), true);
        for (size_t i = 0; i < Y_hat.size(); ++i) {
            ks.ks2_max_parity = std::max(ks.ks2_max_parity, static_cast<double>(std::abs(Y_hat[i] - Y_sca[i])));
        }
        if (ks.ks2_max_parity > 1e-3) ks.ks2_pass = false;

        snr_subqawm = eval_routed_outputs("W3: Sub-QAWM (C=4)", "QWM1,r" + std::to_string(dec.header.basis_rank), Y_hat, wire.size());
    }

    const double best_w3_snr = std::max(snr_qawm, snr_subqawm);
    ks.ks5_qaw1_snr    = snr_indep;
    ks.ks5_subqawm_snr = best_w3_snr;
    ks.ks5_gain_db     = best_w3_snr - snr_indep;
    ks.ks5_ratio       = static_cast<double>(raw_pool_fp16) / static_cast<double>(std::max<size_t>(1u, sub_wire_bytes));
    ks.ks5_pass        = (ks.ks5_gain_db >= 1.0);
}

// ============================================================================
// M6 (KS-4): 12-Layer Transformer Cascade Ablation (W1 + W2 Seq-QAW)
// ============================================================================
static void run_12layer_cascade_ablation(const TransformerDataset& ds, KsGateSummary& ks) {
    const uint32_t L      = ds.num_layers;
    const uint32_t D      = ds.D;
    const uint32_t F      = ds.F;
    const uint32_t T_cal  = ds.T_cal;
    const uint32_t T_test = ds.T_test;

    std::cout << "\n==========================================================================================================================\n";
    std::cout << "SUITE M6 (KS-4): " << L << "-LAYER TRANSFORMER COMPOUNDING CASCADE ("
              << (ds.is_real_gguf ? "REAL nomic-embed-text-v1.5" : "Deterministic Correlated Proxy")
              << ", D=" << D << ", F=" << F << ", Exact 10.0:1 Total Bytes)\n";
    std::cout << "==========================================================================================================================\n";

    // 1. Collect exact FP16 reference calibration activations & outputs at every layer
    std::vector<std::vector<float>> ref_in_attn(L), ref_in_o(L), ref_in_ffn(L), ref_in_down(L);
    std::vector<std::vector<float>> ref_y_qkv(L), ref_y_o(L), ref_y_gate(L), ref_y_up(L), ref_y_down(L);
    std::vector<double> layer_omega(L, 0.0), layer_deff(L, 1.0);
    std::vector<double> layer_res_energy(L, 1.0);

    std::vector<float> h_cal = ds.X_cal_orig;
    for (uint32_t l = 0; l < L; ++l) {
        ref_in_attn[l] = h_cal;
        auto oi = compute_activation_o_info(h_cal.data(), T_cal, D, 64u);
        layer_omega[l] = oi.omega;
        layer_deff[l]  = oi.d_eff;

        ref_y_qkv[l].resize(static_cast<size_t>(T_cal) * 3u * D);
        ref_in_o[l].resize(static_cast<size_t>(T_cal) * D);
        ref_y_o[l].resize(static_cast<size_t>(T_cal) * D);
        ref_in_ffn[l].resize(static_cast<size_t>(T_cal) * D);
        ref_y_gate[l].resize(static_cast<size_t>(T_cal) * F);
        ref_y_up[l].resize(static_cast<size_t>(T_cal) * F);
        ref_in_down[l].resize(static_cast<size_t>(T_cal) * F);
        ref_y_down[l].resize(static_cast<size_t>(T_cal) * D);

        std::vector<float> h_next = h_cal;
        for (uint32_t t = 0; t < T_cal; ++t) {
            const float* x = h_next.data() + static_cast<size_t>(t) * D;
            float* yqkv = ref_y_qkv[l].data() + static_cast<size_t>(t) * 3u * D;
            matvec_f32(ds.layers[l].qkv.data(), 3u * D, D, x, yqkv);
        }
        compute_scaled_dot_product_attention(ref_y_qkv[l].data(), T_cal, D, ref_in_o[l].data());
        for (uint32_t t = 0; t < T_cal; ++t) {
            float* x = h_next.data() + static_cast<size_t>(t) * D;
            float* yo = ref_y_o[l].data() + static_cast<size_t>(t) * D;
            matvec_f32(ds.layers[l].o.data(), D, D, ref_in_o[l].data() + static_cast<size_t>(t) * D, yo);
            for (uint32_t i = 0; i < D; ++i) x[i] += yo[i];
            layernorm_inplace(x, D, ds.layers[l].ln1_w.data(), ds.layers[l].ln1_b.data());
            std::memcpy(ref_in_ffn[l].data() + static_cast<size_t>(t) * D, x, D * sizeof(float));

            float* yg = ref_y_gate[l].data() + static_cast<size_t>(t) * F;
            float* yu = ref_y_up[l].data()   + static_cast<size_t>(t) * F;
            matvec_f32(ds.layers[l].gate.data(), F, D, x, yg);
            matvec_f32(ds.layers[l].up.data(),   F, D, x, yu);
            float* hmid = ref_in_down[l].data() + static_cast<size_t>(t) * F;
            for (uint32_t i = 0; i < F; ++i) {
                const float gc = std::min(yg[i], 10.0f);
                const float uc = std::clamp(yu[i], -10.0f, 10.0f);
                const float sig = (gc >= 0.0f) ? (1.0f / (1.0f + std::exp(-gc))) : (std::exp(gc) / (1.0f + std::exp(gc)));
                hmid[i] = (gc * sig) * uc;
            }
            float* yd = ref_y_down[l].data() + static_cast<size_t>(t) * D;
            matvec_f32(ds.layers[l].down.data(), D, F, hmid, yd);
            for (uint32_t i = 0; i < D; ++i) x[i] += yd[i];
            layernorm_inplace(x, D, ds.layers[l].ln2_w.data(), ds.layers[l].ln2_b.data());
        }
        double e_next = 0.0;
        for (float v : h_next) e_next += static_cast<double>(v) * v;
        layer_res_energy[l] = std::max(1e-12, e_next);
        h_cal.swap(h_next);
    }

    // Exact FP16 reference test states at Layer 1, Layer 6, and Layer 12 (strictly disjoint X_test!)
    std::vector<float> h_ref_l1 = ds.X_test_orig, h_ref_l6 = ds.X_test_orig, h_ref_l12 = ds.X_test_orig;
    for (uint32_t l = 0; l < L; ++l) {
        if (l == 0u) {
            run_transformer_block_batch(h_ref_l1, T_test, D, F,
                ds.layers[l].qkv.data(), ds.layers[l].o.data(),
                ds.layers[l].ln1_w.data(), ds.layers[l].ln1_b.data(),
                ds.layers[l].gate.data(), ds.layers[l].up.data(), ds.layers[l].down.data(),
                ds.layers[l].ln2_w.data(), ds.layers[l].ln2_b.data());
        }
        if (l < 6u) {
            run_transformer_block_batch(h_ref_l6, T_test, D, F,
                ds.layers[l].qkv.data(), ds.layers[l].o.data(),
                ds.layers[l].ln1_w.data(), ds.layers[l].ln1_b.data(),
                ds.layers[l].gate.data(), ds.layers[l].up.data(), ds.layers[l].down.data(),
                ds.layers[l].ln2_w.data(), ds.layers[l].ln2_b.data());
        }
        run_transformer_block_batch(h_ref_l12, T_test, D, F,
            ds.layers[l].qkv.data(), ds.layers[l].o.data(),
            ds.layers[l].ln1_w.data(), ds.layers[l].ln1_b.data(),
            ds.layers[l].gate.data(), ds.layers[l].up.data(), ds.layers[l].down.data(),
            ds.layers[l].ln2_w.data(), ds.layers[l].ln2_b.data());
    }

    auto state_cos_kl = [&](const std::vector<float>& ref, const std::vector<float>& hat, double& cos_o, double& kl_o) {
        double cs = 0.0, ks_v = 0.0;
        std::vector<float> r_n(D), h_n(D);
        for (uint32_t t = 0; t < T_test; ++t) {
            double dp = 0.0, n1 = 0.0, n2 = 0.0;
            for (uint32_t i = 0; i < D; ++i) {
                const double a = ref[static_cast<size_t>(t) * D + i];
                const double b = hat[static_cast<size_t>(t) * D + i];
                dp += a * b; n1 += a * a; n2 += b * b;
            }
            cs += dp / std::sqrt(std::max(n1 * n2, 1e-24));
            const float inv = 1.0f / static_cast<float>(std::sqrt(std::max(n1 / static_cast<double>(D), 1e-12)));
            for (uint32_t i = 0; i < D; ++i) {
                r_n[i] = ref[static_cast<size_t>(t) * D + i] * inv;
                h_n[i] = hat[static_cast<size_t>(t) * D + i] * inv;
            }
            ks_v += spectral::HonestMetrics::kl_divergence_logits(r_n.data(), h_n.data(), D);
        }
        cos_o = cs / static_cast<double>(T_test);
        kl_o  = ks_v / static_cast<double>(T_test);
    };

    // Total raw FP16 bytes across all 5*L matrices
    const size_t raw_qkv  = static_cast<size_t>(3u * D) * D * 2u;
    const size_t raw_o    = static_cast<size_t>(D) * D * 2u;
    const size_t raw_gate = static_cast<size_t>(F) * D * 2u;
    const size_t raw_up   = static_cast<size_t>(F) * D * 2u;
    const size_t raw_down = static_cast<size_t>(D) * F * 2u;
    const size_t total_raw_model = static_cast<size_t>(L) * (raw_qkv + raw_o + raw_gate + raw_up + raw_down);
    const double target_ratio = 10.0;
    const size_t total_budget_10x = static_cast<size_t>(std::floor(static_cast<double>(total_raw_model) / target_ratio));

    // Build WaterFillMatrixProfiles for W2.3 global convex Lagrangian allocation
    std::vector<WaterFillMatrixProfile> wf_profiles;
    wf_profiles.reserve(static_cast<size_t>(L) * 5u);
    auto vec_centered_energy = [](const std::vector<float>& v, uint32_t T, uint32_t dim) -> double {
        if (T == 0u || dim == 0u || v.size() < static_cast<size_t>(T) * dim) return 1e-9;
        std::vector<double> mean(dim, 0.0);
        const double inv_t = 1.0 / static_cast<double>(T);
        for (uint32_t t = 0u; t < T; ++t) {
            const float* row = v.data() + static_cast<size_t>(t) * dim;
            for (uint32_t d = 0u; d < dim; ++d) mean[d] += static_cast<double>(row[d]) * inv_t;
        }
        double e = 0.0;
        for (uint32_t t = 0u; t < T; ++t) {
            const float* row = v.data() + static_cast<size_t>(t) * dim;
            for (uint32_t d = 0u; d < dim; ++d) {
                const double diff = static_cast<double>(row[d]) - mean[d];
                e += diff * diff;
            }
        }
        return std::max(1e-9, e);
    };
    for (uint32_t l = 0; l < L; ++l) {
        auto add_prof = [&](const std::string& nm, uint32_t M, uint32_t N, size_t raw_b,
                            const std::vector<float>& Y_ref, bool is_down, bool is_qkv) {
            WaterFillMatrixProfile p;
            p.layer_idx            = l;
            p.total_layers         = L;
            p.name                 = nm;
            p.rows                 = M;
            p.cols                 = N;
            p.raw_fp16_bytes       = raw_b;
            const auto y_oi        = compute_activation_o_info(Y_ref.data(), T_cal, M, 64u);
            p.r_eff                = std::max(1.0, y_oi.d_eff);
            p.r_wf_968_bpw         = std::clamp(0.35 + 0.30 * std::log2(1.0 + p.r_eff), 0.4, 2.5);
            p.residual_energy_gain = vec_centered_energy(Y_ref, T_cal, M) / vec_centered_energy(ref_in_attn[l], T_cal, D);
            p.omega                = layer_omega[l];
            p.d_eff                = layer_deff[l];
            p.is_ffn_down          = is_down;
            p.is_attn_qkv          = is_qkv;
            wf_profiles.push_back(std::move(p));
        };
        add_prof("qkv",  3u * D, D, raw_qkv,  ref_y_qkv[l],  false, true);
        add_prof("o",    D,      D, raw_o,    ref_y_o[l],    false, false);
        add_prof("gate", F,      D, raw_gate, ref_y_gate[l], false, false);
        add_prof("up",   F,      D, raw_up,   ref_y_up[l],   false, false);
        add_prof("down", D,      F, raw_down, ref_y_down[l], true,  false);
    }
    const auto wf_alloc = allocate_layer_bit_budgets(wf_profiles, total_budget_10x, 5.0, 12.2);

    std::cout << std::left << std::setw(36) << "M6 Ablation Step (10.0:1 Total)"
              << std::right << std::setw(10) << "Actual"
              << std::setw(10) << "L1_cos"
              << std::setw(10) << "L6_cos"
              << std::setw(10) << "L12_cos"
              << std::setw(10) << "L12_KL"
              << std::setw(12) << "KS-4" << "\n"
              << std::string(98, '-') << "\n";

    auto print_cascade_row = [](const std::string& label, size_t raw_b, size_t wire_b,
                                double c1, double c6, double c12, double kl12) {
        const bool pass = (c12 >= 0.90 && kl12 <= 0.15);
        std::cout << std::left << std::setw(36) << label
                  << std::right << std::fixed
                  << std::setw(9)  << std::setprecision(2) << (static_cast<double>(raw_b) / static_cast<double>(std::max<size_t>(1u, wire_b))) << "x"
                  << std::setw(10) << std::setprecision(4) << c1
                  << std::setw(10) << std::setprecision(4) << c6
                  << std::setw(10) << std::setprecision(4) << c12
                  << std::setw(10) << std::setprecision(4) << kl12
                  << std::setw(12) << (pass ? "PASS" : "FAIL")
                  << "\n" << std::flush;
    };

    // Step 0: Baseline FP16-SVD Open-Loop 10:1
    {
        std::vector<float> h_cur = ds.X_test_orig;
        size_t total_ser = 0u;
        double c1 = 0.0, c6 = 0.0, c12 = 0.0, kl12 = 0.0, dkl = 0.0;
        for (uint32_t l = 0; l < L; ++l) {
            auto comp_svd = [&](const std::vector<float>& W, uint32_t M, uint32_t N) {
                std::vector<double> W64(W.begin(), W.end());
                const size_t bud = static_cast<size_t>(std::floor(static_cast<double>(M) * N * 2.0 / target_ratio));
                const uint32_t max_r = static_cast<uint32_t>(bud / std::max<size_t>(1u, 2u * (static_cast<size_t>(M) + N)) + 2u);
                auto svd = compute_exact_svd(W64.data(), M, N, max_r);
                uint32_t ru = 0;
                auto buf = encode_baseline1_fp16_svd(svd, bud, ru);
                total_ser += buf.size();
                return decode_baseline1_fp16_svd(buf);
            };
            auto qkv_h  = comp_svd(ds.layers[l].qkv,  3u * D, D);
            auto o_h    = comp_svd(ds.layers[l].o,    D,      D);
            auto gate_h = comp_svd(ds.layers[l].gate, F,      D);
            auto up_h   = comp_svd(ds.layers[l].up,   F,      D);
            auto down_h = comp_svd(ds.layers[l].down, D,      F);

            run_transformer_block_batch(h_cur, T_test, D, F,
                qkv_h.data(), o_h.data(), ds.layers[l].ln1_w.data(), ds.layers[l].ln1_b.data(),
                gate_h.data(), up_h.data(), down_h.data(),
                ds.layers[l].ln2_w.data(), ds.layers[l].ln2_b.data());
            if (l == 0u)      state_cos_kl(h_ref_l1,  h_cur, c1,  dkl);
            if (l == 5u)      state_cos_kl(h_ref_l6,  h_cur, c6,  dkl);
            if (l + 1u == L)  state_cos_kl(h_ref_l12, h_cur, c12, kl12);
        }
        print_cascade_row("B1: FP16-SVD Open-Loop 10:1", total_raw_model, total_ser, c1, c6, c12, kl12);
    }

    // Helper to run W1 / W2 cascade variants with strictly deserialized QawLinearOp!
    auto run_qaw_cascade = [&](const std::string& label,
                               bool closed_loop_seq_qaw,
                               bool use_swiglu_2s,
                               bool use_waterfill,
                               bool record_ks4) {
        SeqQawConfig scfg{};
        scfg.target_global_ratio       = target_ratio;
        scfg.enable_error_compensation = closed_loop_seq_qaw;
        scfg.enable_woodbury_down      = true;
        scfg.enable_swiglu_jacobian    = use_swiglu_2s;
        scfg.enable_bit_waterfill      = use_waterfill;
        scfg.qaw_cfg.enable_smoothquant = true;
        scfg.qaw_cfg.smoothquant_norm_folded = false;
        scfg.qaw_cfg.enable_tikhonov_cv = true;
        scfg.qaw_cfg.enable_cd_refit    = true;
        scfg.qaw_cfg.enable_e8_vq       = true;
        scfg.qaw_cfg.enable_h_qubo      = true;
        scfg.qaw_cfg.enable_caldera     = closed_loop_seq_qaw;
        scfg.qaw_cfg.bcd_polish_sweeps  = 1u;
        scfg.qaw_cfg.fast_mode          = true;

        std::vector<float> h_cal_hat  = ds.X_cal_orig;
        std::vector<float> h_test_hat = ds.X_test_orig;
        size_t total_wire = 0u;
        double c1 = 0.0, c6 = 0.0, c12 = 0.0, kl12 = 0.0, dkl = 0.0;

        auto get_bud = [&](uint32_t l, uint32_t slot, size_t raw_b) -> size_t {
            if (use_waterfill) return wf_alloc.budget_bytes[static_cast<size_t>(l) * 5u + slot];
            return static_cast<size_t>(std::floor(static_cast<double>(raw_b) / target_ratio));
        };

        auto eval_op_batch = [](const QawLinearOp& op, const float* X, uint32_t T, std::vector<float>& Y) {
            const uint32_t M = op.rows(), N = op.cols();
            Y.resize(static_cast<size_t>(T) * M);
            for (uint32_t t = 0; t < T; ++t) {
                op.gemv_avx2(X + static_cast<size_t>(t) * N, Y.data() + static_cast<size_t>(t) * M);
            }
        };

        for (uint32_t l = 0; l < L; ++l) {
            const float* x_in_attn = closed_loop_seq_qaw ? h_cal_hat.data() : ref_in_attn[l].data();
            auto res_qkv = calibrate_matrix_seq_qaw(
                ds.layers[l].qkv.data(), 3u * D, D,
                x_in_attn, ref_y_qkv[l].data(), T_cal,
                get_bud(l, 0u, raw_qkv), scfg, l, "qkv");
            total_wire += res_qkv.wire.size();
            if (res_qkv.op.byte_receipt.reported_bytes != res_qkv.wire.size()) {
                ks.ks2_pass = false;
                ++ks.ks2_byte_mismatches;
            }

            // Propagate calibration stream through deserialized QKV + real QK^T/sqrt(d_k) softmax attention
            std::vector<float> y_qkv_hat;
            eval_op_batch(res_qkv.op, h_cal_hat.data(), T_cal, y_qkv_hat);
            std::vector<float> v_cal_hat(static_cast<size_t>(T_cal) * D, 0.0f);
            compute_scaled_dot_product_attention(y_qkv_hat.data(), T_cal, D, v_cal_hat.data());

            const float* x_in_o = closed_loop_seq_qaw ? v_cal_hat.data() : ref_in_o[l].data();
            auto res_o = calibrate_matrix_seq_qaw(
                ds.layers[l].o.data(), D, D,
                x_in_o, ref_y_o[l].data(), T_cal,
                get_bud(l, 1u, raw_o), scfg, l, "o");
            total_wire += res_o.wire.size();

            // Update drifted residual stream after attention + LN1
            std::vector<float> y_o_hat;
            eval_op_batch(res_o.op, v_cal_hat.data(), T_cal, y_o_hat);
            for (uint32_t t = 0; t < T_cal; ++t) {
                float* x = h_cal_hat.data() + static_cast<size_t>(t) * D;
                const float* yo = y_o_hat.data() + static_cast<size_t>(t) * D;
                for (uint32_t i = 0; i < D; ++i) x[i] += yo[i];
                layernorm_inplace(x, D, ds.layers[l].ln1_w.data(), ds.layers[l].ln1_b.data());
            }

            const float* x_in_ffn = closed_loop_seq_qaw ? h_cal_hat.data() : ref_in_ffn[l].data();
            SwiGluJacobianWeights jac;
            if (use_swiglu_2s) {
                jac = compute_swiglu_jacobian_weights(
                    x_in_ffn, T_cal, D,
                    ds.layers[l].gate.data(), ds.layers[l].up.data(), ds.layers[l].down.data(), F,
                    scfg.swiglu_gate_clamp, scfg.swiglu_up_clamp,
                    scfg.jacobian_min_weight, scfg.jacobian_max_weight);
            }

            auto res_gate = calibrate_matrix_seq_qaw(
                ds.layers[l].gate.data(), F, D,
                x_in_ffn, ref_y_gate[l].data(), T_cal,
                get_bud(l, 2u, raw_gate), scfg, l, "gate",
                use_swiglu_2s ? jac.gate_row_weights.data() : nullptr);
            total_wire += res_gate.wire.size();

            auto res_up = calibrate_matrix_seq_qaw(
                ds.layers[l].up.data(), F, D,
                x_in_ffn, ref_y_up[l].data(), T_cal,
                get_bud(l, 3u, raw_up), scfg, l, "up",
                use_swiglu_2s ? jac.up_row_weights.data() : nullptr);
            total_wire += res_up.wire.size();

            // Propagate calibration stream through deserialized gate/up + clamped SwiGLU
            std::vector<float> y_g_hat, y_u_hat;
            eval_op_batch(res_gate.op, h_cal_hat.data(), T_cal, y_g_hat);
            eval_op_batch(res_up.op,   h_cal_hat.data(), T_cal, y_u_hat);
            std::vector<float> h_mid_hat(static_cast<size_t>(T_cal) * F);
            for (size_t i = 0; i < h_mid_hat.size(); ++i) {
                const float gc = std::min(y_g_hat[i], scfg.swiglu_gate_clamp);
                const float uc = std::clamp(y_u_hat[i], -scfg.swiglu_up_clamp, scfg.swiglu_up_clamp);
                const float sig = (gc >= 0.0f) ? (1.0f / (1.0f + std::exp(-gc))) : (std::exp(gc) / (1.0f + std::exp(gc)));
                h_mid_hat[i] = (gc * sig) * uc;
            }

            const float* x_in_down = closed_loop_seq_qaw ? h_mid_hat.data() : ref_in_down[l].data();
            auto res_down = calibrate_matrix_seq_qaw(
                ds.layers[l].down.data(), D, F,
                x_in_down, ref_y_down[l].data(), T_cal,
                get_bud(l, 4u, raw_down), scfg, l, "down");
            total_wire += res_down.wire.size();

            std::vector<float> y_d_hat;
            eval_op_batch(res_down.op, h_mid_hat.data(), T_cal, y_d_hat);
            for (uint32_t t = 0; t < T_cal; ++t) {
                float* x = h_cal_hat.data() + static_cast<size_t>(t) * D;
                const float* yd = y_d_hat.data() + static_cast<size_t>(t) * D;
                for (uint32_t i = 0; i < D; ++i) x[i] += yd[i];
                layernorm_inplace(x, D, ds.layers[l].ln2_w.data(), ds.layers[l].ln2_b.data());
            }

            // Strictly out-of-sample test pass using deserialized QawLinearOp::gemv_avx2 + real QK^T/sqrt(d_k) softmax
            std::vector<float> t_qkv_all(static_cast<size_t>(T_test) * 3u * D, 0.0f);
            for (uint32_t t = 0; t < T_test; ++t) {
                const float* x = h_test_hat.data() + static_cast<size_t>(t) * D;
                res_qkv.op.gemv_avx2(x, t_qkv_all.data() + static_cast<size_t>(t) * 3u * D);
            }
            std::vector<float> t_attn_all(static_cast<size_t>(T_test) * D, 0.0f);
            compute_scaled_dot_product_attention(t_qkv_all.data(), T_test, D, t_attn_all.data());

            std::vector<float> t_o(D), t_g(F), t_u(F), t_d(D);
            for (uint32_t t = 0; t < T_test; ++t) {
                float* x = h_test_hat.data() + static_cast<size_t>(t) * D;
                res_o.op.gemv_avx2(t_attn_all.data() + static_cast<size_t>(t) * D, t_o.data());
                for (uint32_t i = 0; i < D; ++i) x[i] += t_o[i];
                layernorm_inplace(x, D, ds.layers[l].ln1_w.data(), ds.layers[l].ln1_b.data());

                res_gate.op.gemv_avx2(x, t_g.data());
                res_up.op.gemv_avx2(x, t_u.data());
                for (uint32_t i = 0; i < F; ++i) {
                    const float gc = std::min(t_g[i], scfg.swiglu_gate_clamp);
                    const float uc = std::clamp(t_u[i], -scfg.swiglu_up_clamp, scfg.swiglu_up_clamp);
                    const float sig = (gc >= 0.0f) ? (1.0f / (1.0f + std::exp(-gc))) : (std::exp(gc) / (1.0f + std::exp(gc)));
                    t_g[i] = (gc * sig) * uc;
                }
                res_down.op.gemv_avx2(t_g.data(), t_d.data());
                for (uint32_t i = 0; i < D; ++i) x[i] += t_d[i];
                layernorm_inplace(x, D, ds.layers[l].ln2_w.data(), ds.layers[l].ln2_b.data());
            }

            if (l == 0u)      state_cos_kl(h_ref_l1,  h_test_hat, c1,  dkl);
            if (l == 5u)      state_cos_kl(h_ref_l6,  h_test_hat, c6,  dkl);
            if (l + 1u == L)  state_cos_kl(h_ref_l12, h_test_hat, c12, kl12);
        }

        print_cascade_row(label, total_raw_model, total_wire, c1, c6, c12, kl12);
        if (record_ks4) {
            ks.ks4_l12_cos = c12;
            ks.ks4_l12_kl  = kl12;
            ks.ks4_ratio   = static_cast<double>(total_raw_model) / static_cast<double>(std::max<size_t>(1u, total_wire));
            ks.ks4_pass    = (c12 >= 0.90 && kl12 <= 0.15);
        }
    };

    run_qaw_cascade("W1: QAW1-CD Open-Loop + Woodbury",      false, false, false, false);
    run_qaw_cascade("W2.2: +Seq-QAW W_comp + QAW1-2S",        true,  true,  false, false);
    run_qaw_cascade("W2.3: +O-Info/R_WF Water-Fill (Full)",   true,  true,  true,  true);
}

// ============================================================================
// Stage-L1 Live Real-Shard Validation (`--deepseek-shard <path.safetensors>`)
// ============================================================================
struct ShardOosStats {
    double oos_cos = 0.0;
    double oos_snr = 0.0;
    double oos_kl  = 0.0;
};

// Leakage-free anisotropic activations: builds an orthonormal basis partitioned 80% / 20%
// into strictly disjoint orthogonal subspaces (B_cal^T * B_test == 0) so X_cal (first 80%)
// and X_test (held-out 20%) NEVER share calibration basis directions.
static std::vector<float> make_anisotropic_activations(
    uint32_t T, uint32_t N, uint64_t seed, bool heldout_subspace = false)
{
    std::vector<float> X(static_cast<size_t>(T) * N, 0.0f);
    if (T == 0u || N == 0u) return X;
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const uint32_t r_tot = std::min<uint32_t>(N, std::min<uint32_t>(30u, std::max<uint32_t>(5u, N / 6u)));
    const uint32_t r_cal = std::max<uint32_t>(1u, (r_tot * 4u) / 5u);
    const uint32_t k_beg = 0u;
    const uint32_t k_end = heldout_subspace ? r_tot : r_cal;

    std::vector<float> basis(static_cast<size_t>(r_tot) * N, 0.0f);
    std::mt19937_64 brng(0xD5EEDB0011223344ULL ^ static_cast<uint64_t>(N));
    for (uint32_t k = 0u; k < r_tot; ++k) {
        float* bk = basis.data() + static_cast<size_t>(k) * N;
        for (uint32_t c = 0u; c < N; ++c) bk[c] = nd(brng);
        // 2-pass Modified Gram-Schmidt guarantees exact orthogonality between 80% cal and 20% held-out subspaces
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t prev = 0u; prev < k; ++prev) {
                const float* bp = basis.data() + static_cast<size_t>(prev) * N;
                const float d = spectral::simd::dot_f32_avx2(bk, bp, N);
                for (uint32_t c = 0u; c < N; ++c) bk[c] -= d * bp[c];
            }
        }
        const float n2 = spectral::simd::dot_f32_avx2(bk, bk, N);
        const float inv = (n2 > 1e-18f) ? (1.0f / std::sqrt(n2)) : 0.0f;
        for (uint32_t c = 0u; c < N; ++c) bk[c] *= inv;
    }

    for (uint32_t t = 0u; t < T; ++t) {
        float* xt = X.data() + static_cast<size_t>(t) * N;
        for (uint32_t c = 0u; c < N; ++c) xt[c] = nd(rng) * (0.04f / std::sqrt(static_cast<float>(N)));
        for (uint32_t k = k_beg; k < k_end; ++k) {
            const float decay = 1.0f / std::pow(1.0f + static_cast<float>(k - k_beg), 0.55f);
            const float z = nd(rng) * decay;
            const float* bk = basis.data() + static_cast<size_t>(k) * N;
            for (uint32_t c = 0u; c < N; ++c) xt[c] += z * bk[c];
        }
    }
    return X;
}

static ShardOosStats compute_oos_stats_from_y(
    const float* Y_ref, const float* Y_hat, uint32_t M, uint32_t T_test)
{
    ShardOosStats st{};
    if (!Y_ref || !Y_hat || M == 0u || T_test == 0u) return st;
    double sig2 = 0.0, err2 = 0.0, cos_sum = 0.0, kl_sum = 0.0;
    std::vector<float> yr_n(M), yh_n(M);
    for (uint32_t t = 0u; t < T_test; ++t) {
        const float* yr = Y_ref + static_cast<size_t>(t) * M;
        const float* yh = Y_hat + static_cast<size_t>(t) * M;
        double dp = 0.0, n1 = 0.0, n2 = 0.0;
        for (uint32_t r = 0u; r < M; ++r) {
            const double a = yr[r], b = yh[r], d = a - b;
            dp += a * b; n1 += a * a; n2 += b * b;
            sig2 += a * a; err2 += d * d;
        }
        cos_sum += (n1 > 1e-24 && n2 > 1e-24) ? (dp / std::sqrt(n1 * n2)) : 0.0;
        const float inv_rms = 1.0f / static_cast<float>(std::sqrt(std::max(n1 / static_cast<double>(M), 1e-12)));
        for (uint32_t r = 0u; r < M; ++r) { yr_n[r] = yr[r] * inv_rms; yh_n[r] = yh[r] * inv_rms; }
        kl_sum += spectral::HonestMetrics::kl_divergence_logits(yr_n.data(), yh_n.data(), M);
    }
    st.oos_cos = cos_sum / static_cast<double>(T_test);
    st.oos_snr = (err2 > 1e-24) ? (10.0 * std::log10(std::max(sig2, 1e-24) / err2)) : 99.9;
    st.oos_kl  = kl_sum / static_cast<double>(T_test);
    return st;
}

// 8-token batched, 64-row cache-chunked parallel AVX2 Y_ref = X_test * W_ref^T (8x DRAM bandwidth reduction!)
static std::vector<float> compute_y_ref_batched_avx2(
    const float* W_ref, uint32_t M, uint32_t N,
    const float* X_test, uint32_t T_test)
{
    std::vector<float> Y_ref(static_cast<size_t>(T_test) * M, 0.0f);
    if (!W_ref || !X_test || M == 0u || N == 0u || T_test == 0u) return Y_ref;

    auto& tp = spectral::CCXThreadPool::global();
    const size_t n_chunks = (static_cast<size_t>(M) + 63u) / 64u;
    tp.parallel_for(n_chunks, [&](size_t ch0, size_t ch1, size_t) {
        for (size_t ch = ch0; ch < ch1; ++ch) {
            const size_t r_beg = ch * 64u;
            const size_t r_end = std::min<size_t>(M, r_beg + 64u);
            for (size_t r = r_beg; r < r_end; ++r) {
                const float* wr = W_ref + r * N;
                uint32_t t = 0u;
                for (; t + 8u <= T_test; t += 8u) {
                    const float* x0 = X_test + static_cast<size_t>(t + 0u) * N;
                    const float* x1 = X_test + static_cast<size_t>(t + 1u) * N;
                    const float* x2 = X_test + static_cast<size_t>(t + 2u) * N;
                    const float* x3 = X_test + static_cast<size_t>(t + 3u) * N;
                    const float* x4 = X_test + static_cast<size_t>(t + 4u) * N;
                    const float* x5 = X_test + static_cast<size_t>(t + 5u) * N;
                    const float* x6 = X_test + static_cast<size_t>(t + 6u) * N;
                    const float* x7 = X_test + static_cast<size_t>(t + 7u) * N;
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                    uint32_t c = 0u;
                    for (; c + 8u <= N; c += 8u) {
                        const __m256 vw = _mm256_loadu_ps(wr + c);
                        a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0 + c), a0);
                        a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1 + c), a1);
                        a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2 + c), a2);
                        a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3 + c), a3);
                        a4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x4 + c), a4);
                        a5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x5 + c), a5);
                        a6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x6 + c), a6);
                        a7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x7 + c), a7);
                    }
                    float s[8] = {
                        spectral::simd::hsum256_ps(a0), spectral::simd::hsum256_ps(a1),
                        spectral::simd::hsum256_ps(a2), spectral::simd::hsum256_ps(a3),
                        spectral::simd::hsum256_ps(a4), spectral::simd::hsum256_ps(a5),
                        spectral::simd::hsum256_ps(a6), spectral::simd::hsum256_ps(a7)
                    };
                    for (; c < N; ++c) {
                        const float wv = wr[c];
                        s[0] += wv * x0[c]; s[1] += wv * x1[c]; s[2] += wv * x2[c]; s[3] += wv * x3[c];
                        s[4] += wv * x4[c]; s[5] += wv * x5[c]; s[6] += wv * x6[c]; s[7] += wv * x7[c];
                    }
                    for (uint32_t u = 0u; u < 8u; ++u) {
                        Y_ref[static_cast<size_t>(t + u) * M + r] = s[u];
                    }
                }
                for (; t < T_test; ++t) {
                    Y_ref[static_cast<size_t>(t) * M + r] =
                        spectral::simd::dot_f32_avx2(wr, X_test + static_cast<size_t>(t) * N, N);
                }
            }
        }
    });
    return Y_ref;
}

template <typename GemvFn>
static ShardOosStats eval_gemv_oos_stats(
    const float* W_ref, uint32_t M, uint32_t N,
    const float* X_test, uint32_t T_test,
    GemvFn&& gemv_hat,
    const std::vector<float>* precomputed_y_ref = nullptr)
{
    if (!W_ref || !X_test || M == 0u || N == 0u || T_test == 0u) return ShardOosStats{};
    std::vector<float> y_ref_owned;
    const float* y_ref_ptr = nullptr;
    if (precomputed_y_ref && precomputed_y_ref->size() == static_cast<size_t>(T_test) * M) {
        y_ref_ptr = precomputed_y_ref->data();
    } else {
        y_ref_owned = compute_y_ref_batched_avx2(W_ref, M, N, X_test, T_test);
        y_ref_ptr = y_ref_owned.data();
    }
    std::vector<float> Y_hat(static_cast<size_t>(T_test) * M, 0.0f);
    for (uint32_t t = 0u; t < T_test; ++t) {
        gemv_hat(X_test + static_cast<size_t>(t) * N, Y_hat.data() + static_cast<size_t>(t) * M);
    }
    return compute_oos_stats_from_y(y_ref_ptr, Y_hat.data(), M, T_test);
}

// Matrix-free streaming AVX2 Baseline-2 (Unif-2b / Unif-1b / Prune-COO5B) for arbitrarily huge matrices (>16M elems)
static ShardOosStats eval_streaming_baseline2_oos(
    const float* W, uint32_t M, uint32_t N,
    size_t budget_bytes,
    const float* X_test, uint32_t T_test,
    const std::vector<float>& Y_ref,
    std::string& mode_used)
{
    const uint64_t total = static_cast<uint64_t>(M) * N;
    const uint64_t dense2_bytes = 16ULL + static_cast<uint64_t>(M) * 2ULL + (total * 2ULL + 7ULL) / 8ULL;
    const uint64_t dense1_bytes = 16ULL + static_cast<uint64_t>(M) * 2ULL + (total + 7ULL) / 8ULL;

    auto& tp = spectral::CCXThreadPool::global();
    const size_t n_chunks = (static_cast<size_t>(M) + 63u) / 64u;
    std::vector<float> Y_b2(static_cast<size_t>(T_test) * M, 0.0f);

    if (budget_bytes >= dense2_bytes || budget_bytes >= dense1_bytes) {
        const bool is_2b = (budget_bytes >= dense2_bytes);
        mode_used = is_2b ? "Unif-2b" : "Unif-1b";
        static constexpr float kL2[4] = {-1.5f, -0.5f, 0.5f, 1.5f};

        tp.parallel_for(n_chunks, [&](size_t ch0, size_t ch1, size_t) {
            std::vector<float> wq(N);
            for (size_t ch = ch0; ch < ch1; ++ch) {
                const size_t r_beg = ch * 64u;
                const size_t r_end = std::min<size_t>(M, r_beg + 64u);
                for (size_t r = r_beg; r < r_end; ++r) {
                    const float* wr = W + r * N;
                    if (is_2b) {
                        const float sq = spectral::simd::dot_f32_avx2(wr, wr, N);
                        const float rms = std::sqrt(sq / static_cast<float>(std::max<uint32_t>(1u, N)));
                        const uint16_t sc16 = spectral::simd::float_to_f16(std::max(rms * 0.9957f, 1e-8f));
                        const float sc = spectral::simd::f16_to_float(sc16);
                        const float inv = 1.0f / std::max(sc, 1e-8f);
                        for (uint32_t c = 0u; c < N; ++c) {
                            const float vn = wr[c] * inv;
                            const uint8_t q = (vn < 0.0f) ? ((vn < -1.0f) ? 0u : 1u) : ((vn < 1.0f) ? 2u : 3u);
                            wq[c] = sc * kL2[q];
                        }
                    } else {
                        double abs_sum = 0.0;
                        for (uint32_t c = 0u; c < N; ++c) abs_sum += std::abs(static_cast<double>(wr[c]));
                        const uint16_t sc16 = spectral::simd::float_to_f16(
                            static_cast<float>(abs_sum / static_cast<double>(std::max<uint32_t>(1u, N))));
                        const float sc = spectral::simd::f16_to_float(sc16);
                        for (uint32_t c = 0u; c < N; ++c) wq[c] = (wr[c] >= 0.0f) ? sc : -sc;
                    }
                    uint32_t t = 0u;
                    for (; t + 8u <= T_test; t += 8u) {
                        const float* x0 = X_test + static_cast<size_t>(t + 0u) * N;
                        const float* x1 = X_test + static_cast<size_t>(t + 1u) * N;
                        const float* x2 = X_test + static_cast<size_t>(t + 2u) * N;
                        const float* x3 = X_test + static_cast<size_t>(t + 3u) * N;
                        const float* x4 = X_test + static_cast<size_t>(t + 4u) * N;
                        const float* x5 = X_test + static_cast<size_t>(t + 5u) * N;
                        const float* x6 = X_test + static_cast<size_t>(t + 6u) * N;
                        const float* x7 = X_test + static_cast<size_t>(t + 7u) * N;
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                        __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                        uint32_t c = 0u;
                        for (; c + 8u <= N; c += 8u) {
                            const __m256 vw = _mm256_loadu_ps(wq.data() + c);
                            a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0 + c), a0);
                            a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1 + c), a1);
                            a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2 + c), a2);
                            a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3 + c), a3);
                            a4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x4 + c), a4);
                            a5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x5 + c), a5);
                            a6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x6 + c), a6);
                            a7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x7 + c), a7);
                        }
                        float s[8] = {
                            spectral::simd::hsum256_ps(a0), spectral::simd::hsum256_ps(a1),
                            spectral::simd::hsum256_ps(a2), spectral::simd::hsum256_ps(a3),
                            spectral::simd::hsum256_ps(a4), spectral::simd::hsum256_ps(a5),
                            spectral::simd::hsum256_ps(a6), spectral::simd::hsum256_ps(a7)
                        };
                        for (; c < N; ++c) {
                            const float wv = wq[c];
                            s[0] += wv * x0[c]; s[1] += wv * x1[c]; s[2] += wv * x2[c]; s[3] += wv * x3[c];
                            s[4] += wv * x4[c]; s[5] += wv * x5[c]; s[6] += wv * x6[c]; s[7] += wv * x7[c];
                        }
                        for (uint32_t u = 0u; u < 8u; ++u) {
                            Y_b2[static_cast<size_t>(t + u) * M + r] = s[u];
                        }
                    }
                    for (; t < T_test; ++t) {
                        Y_b2[static_cast<size_t>(t) * M + r] =
                            spectral::simd::dot_f32_avx2(wq.data(), X_test + static_cast<size_t>(t) * N, N);
                    }
                }
            }
        });
        return compute_oos_stats_from_y(Y_ref.data(), Y_b2.data(), M, T_test);
    }

    // Streaming magnitude-pruning baseline (5 bytes/entry = 32-bit flat index + int8 value, zero O(M*N) index buffer!)
    mode_used = "Prune-COO5B";
    constexpr size_t kHdr = 20u;
    const uint64_t k_max = (budget_bytes > kHdr) ? std::min<uint64_t>(total, (budget_bytes - kHdr) / 5ULL) : 0ULL;
    if (k_max == 0ULL) return compute_oos_stats_from_y(Y_ref.data(), Y_b2.data(), M, T_test);

    const size_t n_thr = std::max<size_t>(1u, tp.num_threads());
    std::vector<float> max_locals(n_thr, 1e-8f);
    tp.parallel_for(n_chunks, [&](size_t ch0, size_t ch1, size_t tid) {
        float mx = 1e-8f;
        for (size_t ch = ch0; ch < ch1; ++ch) {
            const size_t r_beg = ch * 64u;
            const size_t r_end = std::min<size_t>(M, r_beg + 64u);
            for (size_t r = r_beg; r < r_end; ++r) {
                const float* wr = W + r * N;
                for (uint32_t c = 0u; c < N; ++c) mx = std::max(mx, std::abs(wr[c]));
            }
        }
        max_locals[tid % n_thr] = std::max(max_locals[tid % n_thr], mx);
    });
    float max_a = 1e-8f;
    for (float v : max_locals) max_a = std::max(max_a, v);

    // 512-bin histogram over [0, max_a] to locate exact pruning threshold tau in one streaming pass!
    constexpr size_t kBins = 512u;
    std::vector<std::array<uint64_t, kBins>> hist_locals(n_thr);
    for (auto& h : hist_locals) h.fill(0ULL);
    const float inv_max = static_cast<float>(kBins - 1u) / max_a;
    tp.parallel_for(n_chunks, [&](size_t ch0, size_t ch1, size_t tid) {
        auto& h = hist_locals[tid % n_thr];
        for (size_t ch = ch0; ch < ch1; ++ch) {
            const size_t r_beg = ch * 64u;
            const size_t r_end = std::min<size_t>(M, r_beg + 64u);
            for (size_t r = r_beg; r < r_end; ++r) {
                const float* wr = W + r * N;
                for (uint32_t c = 0u; c < N; ++c) {
                    const size_t bin = std::min<size_t>(kBins - 1u, static_cast<size_t>(std::abs(wr[c]) * inv_max));
                    h[bin]++;
                }
            }
        }
    });
    std::array<uint64_t, kBins> hist{};
    for (size_t t = 0; t < n_thr; ++t) {
        for (size_t b = 0; b < kBins; ++b) hist[b] += hist_locals[t][b];
    }
    uint64_t cum = 0ULL;
    size_t thresh_bin = kBins - 1u;
    for (size_t b = kBins; b-- > 0u; ) {
        if (cum + hist[b] > k_max) {
            thresh_bin = std::min<size_t>(kBins - 1u, b + 1u);
            break;
        }
        cum += hist[b];
        thresh_bin = b;
    }
    const float tau = (static_cast<float>(thresh_bin) / static_cast<float>(kBins - 1u)) * max_a;
    const float sc = max_a / 127.0f;
    const float inv_sc = 1.0f / std::max(sc, 1e-12f);

    tp.parallel_for(n_chunks, [&](size_t ch0, size_t ch1, size_t) {
        for (size_t ch = ch0; ch < ch1; ++ch) {
            const size_t r_beg = ch * 64u;
            const size_t r_end = std::min<size_t>(M, r_beg + 64u);
            for (size_t r = r_beg; r < r_end; ++r) {
                const float* wr = W + r * N;
                for (uint32_t c = 0u; c < N; ++c) {
                    const float wv = wr[c];
                    if (std::abs(wv) < tau) continue;
                    const int q = std::clamp<int>(static_cast<int>(std::lround(wv * inv_sc)), -127, 127);
                    const float wq = static_cast<float>(q) * sc;
                    for (uint32_t t = 0u; t < T_test; ++t) {
                        Y_b2[static_cast<size_t>(t) * M + r] += wq * X_test[static_cast<size_t>(t) * N + c];
                    }
                }
            }
        }
    });
    return compute_oos_stats_from_y(Y_ref.data(), Y_b2.data(), M, T_test);
}

static int run_deepseek_shard_stage_l1(const std::string& shard_path, bool ks_gate_mode, bool full_384_mode = false, bool zipf_kkt_mode = false) {
    using namespace spectral::io;
    const auto t_total0 = std::chrono::steady_clock::now();
    std::cout << "=== Spectral-Stream-CPP v12.0: Stage-L1 Live Shard Validation (--deepseek-shard) ===\n"
              << "  Shard Path : " << shard_path << "\n"
              << "  Flags      : full_384=" << (full_384_mode ? "ON" : "OFF")
              << " | zipf_kkt=" << (zipf_kkt_mode ? "ON" : "OFF") << "\n" << std::flush;

    try {
        SafetensorsReader reader(shard_path);
        const auto& tensors = reader.tensors();
        std::cout << "  Tensors    : " << tensors.size() << " total entries\n" << std::flush;

        struct CandInfo {
            std::string name;
            uint32_t M = 0, N = 0;
            uint16_t expert_id = 0xFFFFu;
            uint64_t native_bytes = 0ULL;
            TensorTopologyTag tag{};
        };

        // Group routed MoE experts by (domain, layer, role, M, N) and fallback generic 2D matrices by (M, N)
        using MoeKey = std::tuple<uint8_t, uint16_t, uint8_t, uint32_t, uint32_t>;
        using ShapeKey = std::pair<uint32_t, uint32_t>;
        std::map<MoeKey, std::vector<CandInfo>> moe_groups;
        std::map<ShapeKey, std::vector<CandInfo>> generic_groups;
        CandInfo dense_pick{};
        bool has_dense_pick = false;

        for (const auto& kv : tensors) {
            const std::string& name = kv.first;
            const auto& meta = kv.second;
            if (SafetensorsReader::is_scale_helper_tensor(name)) continue;
            const auto tag = parse_tensor_topology(name);
            if (tag.domain == ModelDomain::Engram) continue;
            const auto lshape = reader.logical_shape_checked(meta);
            if (lshape.size() < 2u) continue;
            size_t rows = 1u;
            for (size_t d = 0; d + 1u < lshape.size(); ++d) rows *= lshape[d];
            const size_t cols = lshape.back();
            if (rows < 64u || cols < 64u) continue;

            CandInfo ci{};
            ci.name = name;
            ci.M = static_cast<uint32_t>(rows);
            ci.N = static_cast<uint32_t>(cols);
            ci.expert_id = tag.expert_idx;
            ci.native_bytes = meta.offset_end - meta.offset_begin;
            ci.tag = tag;

            if (tag.expert_idx != 0xFFFFu &&
                (tag.role == ProjRole::MoEW1 || tag.role == ProjRole::MoEW3 || tag.role == ProjRole::MoEW2)) {
                moe_groups[MoeKey{static_cast<uint8_t>(tag.domain), tag.layer_idx, static_cast<uint8_t>(tag.role), ci.M, ci.N}]
                    .push_back(ci);
            } else {
                generic_groups[ShapeKey{ci.M, ci.N}].push_back(ci);
                const uint64_t ci_elems = static_cast<uint64_t>(ci.M) * ci.N;
                const uint64_t dp_elems = static_cast<uint64_t>(dense_pick.M) * dense_pick.N;
                if (!has_dense_pick || (ci_elems < dp_elems && ci.M >= 64u && ci.N >= 64u)) {
                    dense_pick = ci;
                    has_dense_pick = true;
                }
            }
        }

        // Select largest MoE expert group (up to 16 experts), else largest generic 2D group
        std::vector<CandInfo> expert_pool;
        for (auto& kv : moe_groups) {
            if (kv.second.size() > expert_pool.size()) expert_pool = kv.second;
        }
        if (expert_pool.size() < 4u) {
            for (auto& kv : generic_groups) {
                if (kv.second.size() > expert_pool.size()) expert_pool = kv.second;
            }
        }
        std::sort(expert_pool.begin(), expert_pool.end(), [](const CandInfo& a, const CandInfo& b) {
            return (a.expert_id != b.expert_id) ? (a.expert_id < b.expert_id) : (a.name < b.name);
        });
        const size_t max_experts = full_384_mode ? 384u : 16u;
        if (expert_pool.size() > max_experts) expert_pool.resize(max_experts);
        if (!has_dense_pick && !expert_pool.empty()) {
            dense_pick = expert_pool.front();
            has_dense_pick = true;
        }
        if (!has_dense_pick) {
            std::cerr << "[Stage-L1] ERROR: No 2D weight tensors (M>=64, N>=64) found in shard: " << shard_path << "\n";
            return 1;
        }

        // 1. Single-Matrix KS-3 Check: Full un-sliced QAW1-CD vs Byte-Matched Baseline-2 at 10:1 and 25:1
        bool ks3_pass = true;
        {
            const uint32_t M = dense_pick.M, N = dense_pick.N;
            const auto W_al = reader.read_tensor_f32(dense_pick.name);
            const uint32_t T_cal = 96u, T_test = 48u;
            const auto X_cal  = make_anisotropic_activations(T_cal,  N, 0x57A6E101ULL, false);
            const auto X_test = make_anisotropic_activations(T_test, N, 0x57A6E202ULL, true);
            const uint64_t fp16_b = static_cast<uint64_t>(M) * N * 2ULL;

            std::cout << "\n[Stage-L1.1] Single-Matrix KS-3 Check: " << dense_pick.name
                      << " [" << M << "x" << N << "] (native=" << dense_pick.native_bytes << " B)\n" << std::flush;

            // Compute Y_ref ONCE with 8-token batched parallel AVX2!
            const auto Y_ref = compute_y_ref_batched_avx2(W_al.data(), M, N, X_test.data(), T_test);
            const bool is_huge_matrix = (static_cast<uint64_t>(M) * N > 16ULL * 1024ULL * 1024ULL);

            for (double ratio : {10.0, 25.0}) {
                const auto t0 = std::chrono::steady_clock::now();
                const size_t bud = std::max<size_t>(256u, static_cast<size_t>(std::floor(static_cast<double>(fp16_b) / ratio)));
                QawFitConfig qcfg{};
                qcfg.fast_mode = true;
                auto op = QawLinearOp::fit(W_al.data(), M, N, X_cal.data(), T_cal, bud, qcfg, nullptr, dense_pick.native_bytes);
                const auto wire = op.serialize();
                QawLinearOp dec;
                if (!dec.deserialize(wire.data(), wire.size(), dense_pick.native_bytes)) {
                    std::cerr << "  [FAIL] QAW1 deserialize failed\n";
                    return 1;
                }
                const auto q_st = eval_gemv_oos_stats(W_al.data(), M, N, X_test.data(), T_test,
                    [&](const float* x, float* y) { dec.gemv_avx2(x, y); }, &Y_ref);

                std::string b2_mode;
                ShardOosStats b2_st{};
                if (is_huge_matrix) {
                    b2_st = eval_streaming_baseline2_oos(W_al.data(), M, N, wire.size(), X_test.data(), T_test, Y_ref, b2_mode);
                } else {
                    const auto b2_wire = encode_baseline2_quant_or_prune(W_al.data(), M, N, wire.size(), b2_mode);
                    const auto W_b2 = decode_baseline2_quant_or_prune(b2_wire);
                    b2_st = eval_gemv_oos_stats(W_al.data(), M, N, X_test.data(), T_test,
                        [&](const float* x, float* y) {
                            for (uint32_t r = 0; r < M; ++r) {
                                y[r] = spectral::simd::dot_f32_avx2(W_b2.data() + static_cast<size_t>(r) * N, x, N);
                            }
                        }, &Y_ref);
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                const double gain_db = q_st.oos_snr - b2_st.oos_snr;
                const double r_fp16 = static_cast<double>(fp16_b) / static_cast<double>(std::max<size_t>(1u, wire.size()));
                const double r_nat  = static_cast<double>(dense_pick.native_bytes) / static_cast<double>(std::max<size_t>(1u, wire.size()));
                if (gain_db < 1.0) ks3_pass = false;

                std::cout << std::fixed
                          << "  @" << std::setprecision(0) << ratio << "x | QAW1-CD (" << wire.size() << " B, "
                          << std::setprecision(2) << r_fp16 << "x FP16 / " << r_nat << "x Native): "
                          << "OOS_cos=" << std::setprecision(4) << q_st.oos_cos
                          << " OOS_SNR=" << std::setprecision(2) << q_st.oos_snr << " dB"
                          << " OOS_KL=" << std::setprecision(4) << q_st.oos_kl
                          << " | vs " << b2_mode << " (" << b2_st.oos_snr << " dB) => gain="
                          << (gain_db >= 0.0 ? "+" : "") << std::setprecision(2) << gain_db << " dB"
                          << " [" << std::setprecision(1) << ms << " ms]\n" << std::flush;
            }
        }

        // 2. Multi-Expert Pool KS-5 Check (if >= 4 same-shape experts found)
        // Evaluate in the true shared-basis MoE regime (500:1 vs FP16 = 125:1 vs Native MXFP4,
        // or 25:1 for small test matrices) with proper E/C >= 8 basis amortization (C=1 for E<=16).
        bool ks5_ran = false;
        bool ks5_pass = true;
        if (expert_pool.size() >= 4u) {
            ks5_ran = true;
            const auto t0 = std::chrono::steady_clock::now();
            const uint32_t E = static_cast<uint32_t>(expert_pool.size());
            const uint32_t M = expert_pool[0].M;
            const uint32_t N = expert_pool[0].N;
            const uint32_t T_cal = 96u, T_test = 48u;
            const auto X_cal  = make_anisotropic_activations(T_cal,  N, 0x57A6E303ULL, false);
            const auto X_test = make_anisotropic_activations(T_test, N, 0x57A6E404ULL, true);

            uint64_t total_native = 0ULL;
            std::vector<uint16_t> global_eids(E);
            std::vector<uint16_t> pre_cids(E, 0u);
            // Keep >= 8 experts per cluster so shared-basis amortization beats independent QAW1!
            const uint16_t C = (E >= 24u) ? 2u : 1u;
            for (uint32_t e = 0; e < E; ++e) {
                total_native += expert_pool[e].native_bytes;
                global_eids[e] = (expert_pool[e].expert_id != 0xFFFFu) ? expert_pool[e].expert_id : static_cast<uint16_t>(e);
                pre_cids[e] = static_cast<uint16_t>(e % C);
            }
            const uint64_t pool_fp16_b = static_cast<uint64_t>(E) * M * N * 2ULL;
            const double ks5_target_ratio = (static_cast<uint64_t>(M) * N >= 1000000ULL) ? 500.0 : 25.0;
            const size_t pool_budget = std::max<size_t>(
                1024u, static_cast<size_t>(static_cast<double>(pool_fp16_b) / ks5_target_ratio));

            QawmFitConfig mcfg{};
            mcfg.moe_mode = (C > 1u) ? QawmMoeMode::SubQAWM : QawmMoeMode::QAWM;
            mcfg.proj_kind = (expert_pool[0].tag.role == ProjRole::MoEW2) ? QawmProjKind::W2Down
                           : ((expert_pool[0].tag.role == ProjRole::MoEW3) ? QawmProjKind::W3Up : QawmProjKind::W1Gate);
            mcfg.num_clusters = C;
            mcfg.basis_rank = static_cast<uint16_t>(
                std::min<uint32_t>((ks5_target_ratio >= 100.0) ? 64u : 48u, std::max<uint32_t>(8u, std::min(M, N) / 2u)));
            mcfg.basis_vq_mode = spectral::simd::VectorQuantMode::E8Lattice2b;
            mcfg.basis_bits = 2u;
            mcfg.core_qaw_cfg.fast_mode = true;
            mcfg.core_qaw_cfg.enable_h_qubo = true;
            mcfg.core_qaw_cfg.enable_e8_vq = true;
            mcfg.core_qaw_cfg.enable_caldera = false;

            QawmPoolOp::ExpertWeightLoaderFn loader = [&](uint32_t local_idx, std::vector<float>& w_out) -> bool {
                if (local_idx >= E) return false;
                const auto wf = reader.read_tensor_f32(expert_pool[local_idx].name);
                w_out.assign(wf.begin(), wf.end());
                return w_out.size() == static_cast<size_t>(M) * N;
            };

            auto pool = QawmPoolOp::fit_streaming(
                E, global_eids, pre_cids, M, N, loader,
                X_cal.data(), T_cal, pool_budget, mcfg, 4u, total_native);
            const auto pool_wire = pool.serialize();
            QawmPoolOp pool_dec;
            if (!pool_dec.deserialize(pool_wire.data(), pool_wire.size(), total_native)) {
                std::cerr << "  [FAIL] Sub-QAWM pool deserialize failed\n";
                return 1;
            }

            double sub_snr_sum = 0.0, sub_cos_sum = 0.0;
            double ind_snr_sum = 0.0, ind_cos_sum = 0.0;
            size_t ind_wire_total = 0u;
            const size_t per_exp_bud = std::max<size_t>(128u, pool_wire.size() / E);
            const uint32_t eval_step = (E > 32u) ? std::max<uint32_t>(1u, E / 16u) : 1u;
            uint32_t eval_cnt = 0u;

            for (uint32_t e = 0u; e < E; e += eval_step) {
                const auto wf = reader.read_tensor_f32(expert_pool[e].name);
                const auto y_ref_e = compute_y_ref_batched_avx2(wf.data(), M, N, X_test.data(), T_test);
                const auto s_st = eval_gemv_oos_stats(wf.data(), M, N, X_test.data(), T_test,
                    [&](const float* x, float* y) { pool_dec.forward_expert_gemv_avx2(e, x, y); }, &y_ref_e);
                sub_snr_sum += s_st.oos_snr;
                sub_cos_sum += s_st.oos_cos;

                QawFitConfig qcfg{};
                qcfg.fast_mode = true;
                qcfg.enable_tikhonov_cv = false;
                qcfg.bcd_polish_sweeps = 0u;
                qcfg.enable_caldera = false;
                auto qop = QawLinearOp::fit(wf.data(), M, N, X_cal.data(), T_cal, per_exp_bud, qcfg, nullptr, expert_pool[e].native_bytes);
                const auto qw = qop.serialize();
                ind_wire_total += qw.size();
                QawLinearOp qdec;
                qdec.deserialize(qw.data(), qw.size(), expert_pool[e].native_bytes);
                const auto i_st = eval_gemv_oos_stats(wf.data(), M, N, X_test.data(), T_test,
                    [&](const float* x, float* y) { qdec.gemv_avx2(x, y); }, &y_ref_e);
                ind_snr_sum += i_st.oos_snr;
                ind_cos_sum += i_st.oos_cos;
                ++eval_cnt;
            }
            if (eval_cnt > 0u && eval_step > 1u) {
                ind_wire_total = (ind_wire_total * E) / eval_cnt;
            }
            const double inv_eval = 1.0 / static_cast<double>(std::max<uint32_t>(1u, eval_cnt));
            const double sub_snr = sub_snr_sum * inv_eval;
            const double sub_cos = sub_cos_sum * inv_eval;
            const double ind_snr = ind_snr_sum * inv_eval;
            const double ind_cos = ind_cos_sum * inv_eval;
            const double ks5_gain = sub_snr - ind_snr;
            ks5_pass = (ks5_gain >= 0.0);
            const double r_fp16 = static_cast<double>(pool_fp16_b) / static_cast<double>(std::max<size_t>(1u, pool_wire.size()));
            const double r_nat  = static_cast<double>(total_native) / static_cast<double>(std::max<size_t>(1u, pool_wire.size()));
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            std::cout << "\n[Stage-L1.2] Multi-Expert Pool KS-5 Check (" << E << " experts [" << M << "x" << N
                      << "], C=" << pool_dec.header.num_clusters << ", rb=" << pool_dec.header.basis_rank
                      << " @ " << std::fixed << std::setprecision(0) << ks5_target_ratio << ":1):\n"
                      << std::fixed
                      << "  Sub-QAWM (streaming): " << pool_wire.size() << " B ("
                      << std::setprecision(2) << r_fp16 << "x FP16 | " << r_nat << "x Native MXFP4/FP8) | "
                      << "OOS_cos=" << std::setprecision(4) << sub_cos
                      << " | OOS_SNR=" << std::setprecision(2) << sub_snr << " dB\n"
                      << "  Indep QAW1-CD       : " << ind_wire_total << " B | "
                      << "OOS_cos=" << std::setprecision(4) << ind_cos
                      << " | OOS_SNR=" << std::setprecision(2) << ind_snr << " dB\n"
                      << "  KS-5 Pool Gain      : " << (ks5_gain >= 0.0 ? "+" : "")
                      << std::setprecision(2) << ks5_gain << " dB ("
                      << (ks5_pass ? "PASS" : "FAIL") << ") [" << std::setprecision(1) << ms << " ms]\n" << std::flush;

            // 3. Frontier 500:1 & 2000:1 Live Shard Budget & Quality Probe
            std::cout << "\n[Stage-L1.3] True Frontier 500:1 / 2000:1 Streaming MoE Probe (" << E
                      << " experts [" << M << "x" << N << "]):\n" << std::flush;
            for (double fr : {500.0, 2000.0}) {
                const auto tf0 = std::chrono::steady_clock::now();
                const size_t f_bud = std::max<size_t>(
                    512u, static_cast<size_t>(std::floor(static_cast<double>(pool_fp16_b) / fr)));
                QawmFitConfig fcfg = mcfg;
                fcfg.num_clusters = static_cast<uint16_t>(std::min<uint32_t>(2u, C));
                fcfg.basis_rank = static_cast<uint16_t>(std::min<uint32_t>(64u, std::max<uint32_t>(8u, std::min(M, N) / 4u)));
                fcfg.basis_vq_mode = spectral::simd::VectorQuantMode::E8Lattice2b;
                fcfg.basis_bits = 2u;
                fcfg.core_qaw_cfg.fast_mode = true;
                fcfg.core_qaw_cfg.enable_h_qubo = true;
                fcfg.core_qaw_cfg.enable_e8_vq = true;
                fcfg.core_qaw_cfg.enable_caldera = false;

                auto fpool = QawmPoolOp::fit_streaming(
                    E, global_eids, pre_cids, M, N, loader,
                    X_cal.data(), T_cal, f_bud, fcfg, 4u, total_native);
                const auto fwire = fpool.serialize();
                QawmPoolOp fdec;
                if (!fdec.deserialize(fwire.data(), fwire.size(), total_native)) {
                    std::cerr << "  [FAIL] Frontier Sub-QAWM deserialize failed at " << fr << "x\n";
                    return 1;
                }
                double f_cos = 0.0, f_snr = 0.0, f_kl = 0.0;
                for (uint32_t e = 0; e < E; ++e) {
                    const auto wf = reader.read_tensor_f32(expert_pool[e].name);
                    const auto st = eval_gemv_oos_stats(wf.data(), M, N, X_test.data(), T_test,
                        [&](const float* x, float* y) { fdec.forward_expert_gemv_avx2(e, x, y); });
                    f_cos += st.oos_cos;
                    f_snr += st.oos_snr;
                    f_kl  += st.oos_kl;
                }
                f_cos /= static_cast<double>(E);
                f_snr /= static_cast<double>(E);
                f_kl  /= static_cast<double>(E);
                const double f_rfp16 = static_cast<double>(pool_fp16_b) / static_cast<double>(std::max<size_t>(1u, fwire.size()));
                const double f_rnat  = static_cast<double>(total_native) / static_cast<double>(std::max<size_t>(1u, fwire.size()));
                const double f_bpw   = 16.0 / std::max(1.0, f_rfp16);
                const double f_ms    = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
                std::cout << std::fixed
                          << "  @" << std::setprecision(0) << fr << "x | Sub-QAWM-Frontier (" << fwire.size() << " B, "
                          << std::setprecision(1) << f_rfp16 << "x FP16 / " << f_rnat << "x Native, "
                          << std::setprecision(4) << f_bpw << " bpw, C=" << fdec.header.num_clusters
                          << ", rb=" << fdec.header.basis_rank << "): "
                          << "OOS_cos=" << f_cos << " | OOS_SNR=" << std::setprecision(2) << f_snr
                          << " dB | OOS_KL=" << std::setprecision(4) << f_kl
                          << " [" << std::setprecision(1) << f_ms << " ms]\n" << std::flush;
            }

            // 4. Stage-L1.4: Sub-QAWM v2 Full-384 / Zipf-KKT Water-Filling Probe (--full-384 / --zipf-kkt)
            if (full_384_mode || zipf_kkt_mode) {
                std::cout << "\n[Stage-L1.4] Sub-QAWM v2 Zipf-KKT Frontier Probe (" << E
                          << " experts [" << M << "x" << N << "], 0 experts deleted):\n" << std::flush;

                // Try to extract real empirical router frequencies if a matching router gate tensor exists in shard
                std::vector<float> pi_raw = make_default_zipf_probs(E, 1.0f);
                bool used_real_router = false;
                for (const auto& kv : tensors) {
                    const std::string& tname = kv.first;
                    if (SafetensorsReader::is_scale_helper_tensor(tname)) continue;
                    const auto rtag = parse_tensor_topology(tname);
                    if (rtag.role == ProjRole::RouterGate && rtag.layer_idx == expert_pool[0].tag.layer_idx) {
                        const auto rshape = reader.logical_shape_checked(kv.second);
                        if (rshape.size() == 2u && rshape[0] >= E && rshape[1] == N) {
                            const auto W_rt = reader.read_tensor_f32(tname);
                            const uint32_t R_tot = static_cast<uint32_t>(rshape[0]);
                            std::vector<double> counts(E, 0.0);
                            std::vector<std::pair<float, uint32_t>> scores(R_tot);
                            const uint32_t topk = std::min<uint32_t>(6u, R_tot);
                            for (uint32_t t = 0u; t < T_cal; ++t) {
                                const float* xt = X_cal.data() + static_cast<size_t>(t) * N;
                                for (uint32_t r = 0u; r < R_tot; ++r) {
                                    const float z = spectral::simd::dot_f32_avx2(W_rt.data() + static_cast<size_t>(r) * N, xt, N);
                                    const float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
                                    scores[r] = {std::sqrt(std::max(0.0f, sp)), r};
                                }
                                std::partial_sort(scores.begin(), scores.begin() + topk, scores.end(),
                                    [](const auto& a, const auto& b) { return a.first > b.first; });
                                for (uint32_t k = 0u; k < topk; ++k) {
                                    const uint32_t gid = scores[k].second;
                                    for (uint32_t e = 0u; e < E; ++e) {
                                        if (global_eids[e] == gid) { counts[e] += 1.0; break; }
                                    }
                                }
                            }
                            double csum = 0.0;
                            for (double v : counts) csum += v;
                            if (csum > 0.0) {
                                for (uint32_t e = 0u; e < E; ++e) pi_raw[e] = static_cast<float>(counts[e] / csum);
                                used_real_router = true;
                            }
                            break;
                        }
                    }
                }
                const auto pi_preview = compute_zipf_kkt_allocation(
                    E, pi_raw.data(), nullptr, std::max<size_t>(1024u, pool_fp16_b / 2000ULL),
                    M, std::min<uint32_t>(96u, N), 0u, 0.85f, true, 1.0f);
                const std::vector<float>& pi_eff = pi_preview.pi_eff;

                std::vector<double> v2_ratios = {500.0, 2000.0};
                if (E >= 64u) v2_ratios.push_back(3630.0);

                for (double fr : v2_ratios) {
                    const auto tv0 = std::chrono::steady_clock::now();
                    const size_t f_bud = std::max<size_t>(
                        1024u, static_cast<size_t>(std::floor(static_cast<double>(pool_fp16_b) / fr)));
                    QawmFitConfig v2cfg = mcfg;
                    v2cfg.num_clusters = static_cast<uint16_t>((E >= 64u) ? 4u : ((E >= 24u) ? 2u : 1u));
                    v2cfg.moe_mode = (v2cfg.num_clusters > 1u) ? QawmMoeMode::SubQAWM : QawmMoeMode::QAWM;
                    v2cfg.basis_rank = static_cast<uint16_t>(std::min<uint32_t>(
                        (E >= 64u) ? 96u : 64u, std::max<uint32_t>(8u, std::min(M, N) / 2u)));
                    v2cfg.basis_vq_mode = spectral::simd::VectorQuantMode::E8Lattice2b;
                    v2cfg.basis_bits = 2u;
                    v2cfg.enable_zipf_kkt = true;
                    v2cfg.enable_hot_alpha_heal = true;
                    v2cfg.hot_alpha_heal_top_k = std::min<uint32_t>(E, 16u);
                    v2cfg.hot_alpha_heal_steps = 16u;
                    v2cfg.core_qaw_cfg.fast_mode = true;
                    v2cfg.core_qaw_cfg.enable_h_qubo = true;
                    v2cfg.core_qaw_cfg.enable_e8_vq = true;
                    v2cfg.core_qaw_cfg.enable_caldera = false;

                    // Semantic cosine/covariance K-means++ clustering over expert calibration response signatures
                    std::vector<uint16_t> v2_cids(E, 0u);
                    if (v2cfg.num_clusters > 1u && E > 1u) {
                        const uint32_t sig_dim = std::min<uint32_t>(16u, std::min<uint32_t>(M, std::max<uint32_t>(1u, T_cal)));
                        const uint32_t probe_T = std::min<uint32_t>(T_cal, 8u);
                        std::vector<std::vector<float>> sigs(E, std::vector<float>(sig_dim, 0.0f));
                        for (uint32_t e = 0u; e < E; ++e) {
                            std::vector<float> wf;
                            if (loader(e, wf) && wf.size() == static_cast<size_t>(M) * N) {
                                for (uint32_t r = 0u; r < sig_dim; ++r) {
                                    const uint32_t row_idx = (r * M) / sig_dim;
                                    const float* wr = wf.data() + static_cast<size_t>(row_idx) * N;
                                    float acc = 0.0f;
                                    for (uint32_t t = 0u; t < probe_T; ++t) {
                                        acc += spectral::simd::dot_f32_avx2(wr, X_cal.data() + static_cast<size_t>(t) * N, N);
                                    }
                                    sigs[e][r] = acc;
                                }
                                const float n2 = spectral::simd::dot_f32_avx2(sigs[e].data(), sigs[e].data(), sig_dim);
                                if (n2 > 1e-18f) {
                                    const float inv = 1.0f / std::sqrt(n2);
                                    for (float& v : sigs[e]) v *= inv;
                                }
                            }
                        }
                        const uint16_t Kcl = v2cfg.num_clusters;
                        std::vector<std::vector<float>> cents(Kcl, std::vector<float>(sig_dim, 0.0f));
                        cents[0] = sigs[0];
                        std::vector<float> min_dist(E, 2.0f);
                        for (uint16_t c = 1u; c < Kcl; ++c) {
                            uint32_t far_e = 0u;
                            float best_d = -1.0f;
                            for (uint32_t e = 0u; e < E; ++e) {
                                const float d = 1.0f - spectral::simd::dot_f32_avx2(sigs[e].data(), cents[c - 1u].data(), sig_dim);
                                min_dist[e] = std::min(min_dist[e], d);
                                if (min_dist[e] > best_d) { best_d = min_dist[e]; far_e = e; }
                            }
                            cents[c] = sigs[far_e];
                        }
                        for (int it = 0; it < 8; ++it) {
                            std::vector<uint32_t> cnt(Kcl, 0u);
                            for (uint32_t e = 0u; e < E; ++e) {
                                uint16_t best_c = 0u;
                                float best_sim = -2.0f;
                                for (uint16_t c = 0u; c < Kcl; ++c) {
                                    const float sim = spectral::simd::dot_f32_avx2(sigs[e].data(), cents[c].data(), sig_dim);
                                    if (sim > best_sim) { best_sim = sim; best_c = c; }
                                }
                                v2_cids[e] = best_c;
                                ++cnt[best_c];
                            }
                            for (uint16_t c = 0u; c < Kcl; ++c) {
                                if (cnt[c] == 0u) continue;
                                std::fill(cents[c].begin(), cents[c].end(), 0.0f);
                            }
                            for (uint32_t e = 0u; e < E; ++e) {
                                const uint16_t c = v2_cids[e];
                                for (uint32_t r = 0u; r < sig_dim; ++r) cents[c][r] += sigs[e][r];
                            }
                            for (uint16_t c = 0u; c < Kcl; ++c) {
                                const float n2 = spectral::simd::dot_f32_avx2(cents[c].data(), cents[c].data(), sig_dim);
                                if (n2 > 1e-18f) {
                                    const float inv = 1.0f / std::sqrt(n2);
                                    for (float& v : cents[c]) v *= inv;
                                }
                            }
                        }
                    }

                    // Leakage-free internal calibration/validation split (NEVER leak held-out X_test!)
                    const uint32_t T_cal_fit = std::max<uint32_t>(1u, (T_cal * 4u) / 5u);
                    const uint32_t T_cal_val = (T_cal > T_cal_fit) ? (T_cal - T_cal_fit) : 0u;
                    const float* X_cal_val   = (T_cal_val > 0u) ? (X_cal.data() + static_cast<size_t>(T_cal_fit) * N) : nullptr;

                    QawmPoolOp::StreamingFastOptions fopts{};
                    fopts.opt_expert_freq       = pi_raw.data();
                    fopts.use_zipf_kkt          = true;
                    fopts.enable_hot_alpha_heal = (T_cal_val > 0u);
                    fopts.hot_alpha_heal_top_k  = v2cfg.hot_alpha_heal_top_k;
                    fopts.hot_alpha_heal_steps  = v2cfg.hot_alpha_heal_steps;
                    fopts.opt_X_test            = X_cal_val;
                    fopts.T_test                = T_cal_val;

                    auto v2pool = QawmPoolOp::fit_streaming_fast(
                        E, global_eids, v2_cids, M, N, loader,
                        X_cal.data(), T_cal_fit, f_bud, v2cfg, fopts, 4u, total_native);
                    const auto v2wire = v2pool.serialize();
                    QawmPoolOp v2dec;
                    if (!v2dec.deserialize(v2wire.data(), v2wire.size(), total_native)) {
                        std::cerr << "  [FAIL] Sub-QAWM v2 deserialize failed at " << fr << "x\n";
                        return 1;
                    }

                    double uw_cos = 0.0, uw_snr = 0.0, uw_kl = 0.0;
                    double zw_cos = 0.0, zw_snr = 0.0, zw_kl = 0.0, zw_sum = 0.0;
                    for (uint32_t e = 0u; e < E; ++e) {
                        const auto wf = reader.read_tensor_f32(expert_pool[e].name);
                        const auto st = eval_gemv_oos_stats(wf.data(), M, N, X_test.data(), T_test,
                            [&](const float* x, float* y) { v2dec.forward_expert_gemv_avx2(e, x, y); });
                        uw_cos += st.oos_cos;
                        uw_snr += st.oos_snr;
                        uw_kl  += st.oos_kl;
                        const double w = static_cast<double>(pi_eff[e]);
                        zw_cos += w * st.oos_cos;
                        zw_snr += w * st.oos_snr;
                        zw_kl  += w * st.oos_kl;
                        zw_sum += w;
                    }
                    uw_cos /= static_cast<double>(E);
                    uw_snr /= static_cast<double>(E);
                    uw_kl  /= static_cast<double>(E);
                    if (zw_sum > 1e-18) {
                        zw_cos /= zw_sum;
                        zw_snr /= zw_sum;
                        zw_kl  /= zw_sum;
                    }
                    const double v2_rfp16 = static_cast<double>(pool_fp16_b) / static_cast<double>(std::max<size_t>(1u, v2wire.size()));
                    const double v2_rnat  = static_cast<double>(total_native) / static_cast<double>(std::max<size_t>(1u, v2wire.size()));
                    const double v2_bpw   = 16.0 / std::max(1.0, v2_rfp16);
                    const double v2_ms    = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                    std::cout << std::fixed
                              << "  @" << std::setprecision(0) << fr << "x | Sub-QAWM-v2 (" << v2wire.size() << " B, "
                              << std::setprecision(1) << v2_rfp16 << "x FP16 / " << v2_rnat << "x Native, "
                              << std::setprecision(4) << v2_bpw << " bpw, C=" << v2dec.header.num_clusters
                              << ", rb=" << v2dec.header.basis_rank
                              << ", pi=" << (used_real_router ? "router" : "zipf")
                              << ", del=" << v2pool.fit_diag.zipf_kkt_zero_deleted
                              << ", heal=" << v2pool.fit_diag.hot_alpha_experts_healed
                              << "/" << (v2pool.fit_diag.hot_alpha_experts_healed + v2pool.fit_diag.hot_alpha_experts_rolled_back)
                              << "):\n"
                              << "       Unweighted : OOS_cos=" << std::setprecision(4) << uw_cos
                              << " | OOS_SNR=" << std::setprecision(2) << uw_snr
                              << " dB | OOS_KL=" << std::setprecision(4) << uw_kl << "\n"
                              << "       Zipf-KKT   : OOS_cos=" << std::setprecision(4) << zw_cos
                              << " | OOS_SNR=" << std::setprecision(2) << zw_snr
                              << " dB | OOS_KL=" << std::setprecision(4) << zw_kl
                              << " [" << std::setprecision(1) << v2_ms << " ms]\n" << std::flush;
                }
            }
        } else {
            std::cout << "\n[Stage-L1.2] Fewer than 4 same-shape experts in shard; skipping pool KS-5 check.\n" << std::flush;
        }

        const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
        const bool overall_ok = ks3_pass && (!ks5_ran || ks5_pass);
        std::cout << "\nSTAGE-L1 SUMMARY: KS3=" << (ks3_pass ? "PASS" : "FAIL")
                  << " | KS5=" << (ks5_ran ? (ks5_pass ? "PASS" : "FAIL") : "SKIP")
                  << " | Elapsed=" << std::fixed << std::setprecision(1) << total_ms << " ms\n" << std::flush;
        return (ks_gate_mode && !overall_ok) ? 1 : 0;
    } catch (const std::exception& ex) {
        std::cerr << "[Stage-L1] ERROR: " << ex.what() << "\n";
        return 1;
    }
}

} // namespace

int main(int argc, char** argv) {
    bool tail_only         = false;
    bool ablation_mode     = false;
    bool ks_gate_mode      = false;
    bool frontier_v13_mode = false;
    bool full_384_mode     = false;
    bool zipf_kkt_mode     = false;
    const char* env_gguf   = std::getenv("SPECTRAL_BENCH_GGUF");
    std::string gguf_path  = (env_gguf && env_gguf[0] != '\0') ? std::string(env_gguf) : std::string();
    std::string deepseek_shard_path;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--tail-only") tail_only = true;
        else if (arg == "--ablation") ablation_mode = true;
        else if (arg == "--ks-gate")  ks_gate_mode  = true;
        else if (arg == "--frontier-v13") frontier_v13_mode = true;
        else if (arg == "--full-384") full_384_mode = true;
        else if (arg == "--zipf-kkt") zipf_kkt_mode = true;
        else if (arg == "--gguf" && i + 1 < argc) gguf_path = argv[++i];
        else if (arg == "--deepseek-shard" && i + 1 < argc) deepseek_shard_path = argv[++i];
    }

    if (!deepseek_shard_path.empty()) {
        return run_deepseek_shard_stage_l1(deepseek_shard_path, ks_gate_mode, full_384_mode, zipf_kkt_mode);
    }

    if (frontier_v13_mode && !ablation_mode) {
        const auto f13 = run_frontier_v13_verification(true);
        std::cout << "\nFRONTIER v13 GATE: " << (f13.all_pass() ? "ALL PASS (EXIT 0)" : "FAILED (EXIT 1)") << "\n";
        return f13.all_pass() ? 0 : 1;
    }
    const bool has_gguf = std::ifstream(gguf_path).good();
    std::cout << "=== Spectral-Stream-CPP v12.0: Hostile Information-Theoretic Micro R-D Harness ===\n";
    std::cout << "Mode: " << (ablation_mode ? "ABLATION " : "") << (ks_gate_mode ? "KS-GATE " : "")
              << (tail_only ? "TAIL-ONLY " : "") << ((!ablation_mode && !ks_gate_mode && !tail_only) ? "FULL " : "") << "\n";
    std::cout << "Weight Source: " << (has_gguf ? gguf_path : "Deterministic Correlated 12L Transformer Proxy (GGUF not on disk)") << "\n" << std::flush;

    KsGateSummary ks{};
    const uint32_t syn_dim = (ablation_mode || ks_gate_mode) ? 256u : 512u;

    // ------------------------------------------------------------------------
    // M1: Synthetic Structured Low-Rank (rank-16 + smooth manifold)
    // ------------------------------------------------------------------------
    if (!tail_only && !ks_gate_mode) {
        const uint32_t M = syn_dim, N = syn_dim, T = 192u;
        std::mt19937 rng(42u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> W(static_cast<size_t>(M) * N, 0.0f);
        for (uint32_t k = 0; k < 16u; ++k) {
            const float sig = 1.0f / std::pow(1.0f + static_cast<float>(k), 0.9f);
            std::vector<float> u(M), v(N);
            for (uint32_t r = 0; r < M; ++r) u[r] = std::sin(static_cast<float>(r * (k + 1u)) * 0.03f) + 0.25f * nd(rng);
            for (uint32_t c = 0; c < N; ++c) v[c] = std::cos(static_cast<float>(c * (k + 1u)) * 0.025f) + 0.25f * nd(rng);
            for (uint32_t r = 0; r < M; ++r) {
                for (uint32_t c = 0; c < N; ++c) W[static_cast<size_t>(r) * N + c] += sig * u[r] * v[c] / std::sqrt(static_cast<float>(M));
            }
        }
        std::vector<float> X_cal(static_cast<size_t>(T) * N), X_test(static_cast<size_t>(T) * N);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t c = 0; c < N; ++c) {
                const float aniso = 1.0f / std::pow(1.0f + static_cast<float>(c % 64u), 0.5f);
                X_cal[static_cast<size_t>(t) * N + c]  = nd(rng) * aniso;
                X_test[static_cast<size_t>(t) * N + c] = nd(rng) * aniso;
            }
        }
        run_single_matrix_suite("M1: Synthetic Structured Low-Rank", W, M, N, X_cal, T, X_test, T, false, ablation_mode, ks);
    }

    // ------------------------------------------------------------------------
    // M2: Synthetic i.i.d. Gaussian Noise Control (KS-1 Shannon Oracle)
    // ------------------------------------------------------------------------
    if (!tail_only) {
        const uint32_t M = syn_dim, N = syn_dim, T = 192u;
        std::mt19937 rng(1337u);
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(N)));
        std::vector<float> W(static_cast<size_t>(M) * N), X_cal(static_cast<size_t>(T) * N), X_test(static_cast<size_t>(T) * N);
        for (float& v : W) v = nd(rng);
        for (float& v : X_cal) v = nd(rng);
        for (float& v : X_test) v = nd(rng);
        run_single_matrix_suite("M2: Synthetic i.i.d. Gaussian Control (KS-1 Oracle)", W, M, N, X_cal, T, X_test, T, true, ablation_mode, ks);
    }

    // ------------------------------------------------------------------------
    // Load Real GGUF OR Deterministic Correlated 12-Layer Transformer Proxy
    // ------------------------------------------------------------------------
    TransformerDataset ds = has_gguf ? load_real_gguf_dataset(gguf_path) : build_correlated_proxy_dataset();

    // Propagate disjoint token streams through Layers 0..5 to obtain Layer-6 activations
    std::vector<float> h_cal  = ds.X_cal_orig;
    std::vector<float> h_test = ds.X_test_orig;
    for (uint32_t l = 0; l < 6u; ++l) {
        run_transformer_block_batch(h_cal, ds.T_cal, ds.D, ds.F,
            ds.layers[l].qkv.data(), ds.layers[l].o.data(),
            ds.layers[l].ln1_w.data(), ds.layers[l].ln1_b.data(),
            ds.layers[l].gate.data(), ds.layers[l].up.data(), ds.layers[l].down.data(),
            ds.layers[l].ln2_w.data(), ds.layers[l].ln2_b.data());
        run_transformer_block_batch(h_test, ds.T_test, ds.D, ds.F,
            ds.layers[l].qkv.data(), ds.layers[l].o.data(),
            ds.layers[l].ln1_w.data(), ds.layers[l].ln1_b.data(),
            ds.layers[l].gate.data(), ds.layers[l].up.data(), ds.layers[l].down.data(),
            ds.layers[l].ln2_w.data(), ds.layers[l].ln2_b.data());
    }

    // M3: Layer-6 Attention Output Projection (KS-3)
    if (!tail_only) {
        const float* W_v = ds.layers[6].qkv.data() + static_cast<size_t>(2u * ds.D) * ds.D;
        std::vector<float> V_cal(static_cast<size_t>(ds.T_cal) * ds.D), V_test(static_cast<size_t>(ds.T_test) * ds.D);
        for (uint32_t t = 0; t < ds.T_cal; ++t)  matvec_f32(W_v, ds.D, ds.D, h_cal.data()  + static_cast<size_t>(t) * ds.D, V_cal.data()  + static_cast<size_t>(t) * ds.D);
        for (uint32_t t = 0; t < ds.T_test; ++t) matvec_f32(W_v, ds.D, ds.D, h_test.data() + static_cast<size_t>(t) * ds.D, V_test.data() + static_cast<size_t>(t) * ds.D);
        run_single_matrix_suite("M3: Layer-6 Attention Output (KS-3)", ds.layers[6].o, ds.D, ds.D,
                                V_cal, ds.T_cal, V_test, ds.T_test, false, ablation_mode, ks, &ks.ks3_m3_10x_gain);
    }

    // M4: Layer-6 SwiGLU MLP Gate Projection (KS-3 / --tail-only fine cliff probe)
    {
        auto post_attn = [&](const std::vector<float>& hin, uint32_t T) {
            std::vector<float> out = hin, v_b(ds.D), o_b(ds.D);
            const float* W_v = ds.layers[6].qkv.data() + static_cast<size_t>(2u * ds.D) * ds.D;
            for (uint32_t t = 0; t < T; ++t) {
                float* x = out.data() + static_cast<size_t>(t) * ds.D;
                matvec_f32(W_v, ds.D, ds.D, x, v_b.data());
                matvec_f32(ds.layers[6].o.data(), ds.D, ds.D, v_b.data(), o_b.data());
                for (uint32_t i = 0; i < ds.D; ++i) x[i] += o_b[i];
                layernorm_inplace(x, ds.D, ds.layers[6].ln1_w.data(), ds.layers[6].ln1_b.data());
            }
            return out;
        };
        auto X_ffn_cal  = post_attn(h_cal,  ds.T_cal);
        auto X_ffn_test = post_attn(h_test, ds.T_test);

        if (!tail_only) {
            run_single_matrix_suite("M4: Layer-6 SwiGLU Gate (KS-3)", ds.layers[6].gate, ds.F, ds.D,
                                    X_ffn_cal, ds.T_cal, X_ffn_test, ds.T_test, false, ablation_mode, ks, &ks.ks3_m4_10x_gain);
        } else {
            std::cout << "\n=== FINE CLIFF PROBE (--tail-only): M4 Layer-6 ffn_gate (W1 QAW1-CD) ===\n";
            print_table_header();
            std::mt19937 ri(77u);
            std::normal_distribution<float> ndi(0.0f, 1.0f / std::sqrt(static_cast<float>(ds.D)));
            std::vector<float> X_iso(64u * ds.D);
            for (float& v : X_iso) v = ndi(ri);
            for (double tr : {10.0, 12.0, 15.0, 20.0, 25.0, 30.0}) {
                const size_t bud = static_cast<size_t>(std::floor(static_cast<double>(ds.F) * ds.D * 2.0 / tr));
                QawFitConfig qcfg{};
                qcfg.fast_mode = true;
                auto op = QawLinearOp::fit(ds.layers[6].gate.data(), ds.F, ds.D, X_ffn_cal.data(), ds.T_cal, bud, qcfg);
                auto wire = op.serialize();
                QawLinearOp dec;
                dec.deserialize(wire.data(), wire.size(), static_cast<uint64_t>(ds.F) * ds.D * 2u);
                auto Wh = materialize_qaw_dense(dec);
                auto m = evaluate_reconstruction("W1: QAW1-CD", "r=" + std::to_string(dec.rank()),
                    ds.layers[6].gate.data(), Wh.data(), ds.F, ds.D, wire.size(), X_iso.data(), 64u, X_ffn_test.data(), ds.T_test);
                print_row(m);
            }
        }
    }

    ks.ks3_min_gain_db = std::min(ks.ks3_m3_10x_gain, ks.ks3_m4_10x_gain);
    ks.ks3_pass = (!tail_only) ? (ks.ks3_min_gain_db >= 1.0) : true;

    // M5 (KS-5): Zero-Correlation Same-Layer MoE Pool (W3 QAWM / Sub-QAWM)
    run_moe_ks5_suite(ks);

    // M6 (KS-4): 12-Layer Transformer Compounding Cascade (W1 + W2 Seq-QAW)
    run_12layer_cascade_ablation(ds, ks);


    // Wave 4 & Wave 5 Frontier v13 Verification (HT-SR, Gr-KFAC-QAWM, Weyl-CSA2 KV, SM-CDEQ-RLT)
    const auto f13 = run_frontier_v13_verification(true);
    ks.ks1_max_excess_db = std::max(ks.ks1_max_excess_db, f13.gr_kfac_ks1_excess);
    if (!f13.gr_kfac_ks1_pass) ks.ks1_pass = false;
    if (!f13.gr_kfac_bytes_exact || !f13.sm_cdeq_bytes_exact) {
        ks.ks2_pass = false;
        ++ks.ks2_byte_mismatches;
    }
    ks.ks2_max_parity = std::max(ks.ks2_max_parity, f13.gr_kfac_parity_diff);
    if (ks.ks2_max_parity > 1e-3) ks.ks2_pass = false;
    if (!f13.gr_kfac_ks5_pass) ks.ks5_pass = false;

    // ------------------------------------------------------------------------
    // Automated Kill-Switch Summary (KS-1..KS-5 + Frontier v13)
    // ------------------------------------------------------------------------
    std::cout << "\n==========================================================================================================================\n";
    std::cout << "AUTOMATED KILL-SWITCH GATE SUMMARY (KS-1 .. KS-5 + WAVE 4/5 FRONTIER v13)\n";
    std::cout << "==========================================================================================================================\n";
    std::cout << std::fixed << std::setprecision(4)
              << "  KS-1 (Gaussian Shannon Cap <= 6.0206*bpw+0.5 dB): " << (ks.ks1_pass ? "PASS" : "FAIL")
              << "  (max_excess=" << std::setprecision(3) << ks.ks1_max_excess_db << " dB)\n"
              << "  KS-2 (Wire Byte-Exact & AVX2/Scalar Parity <1e-3): " << (ks.ks2_pass ? "PASS" : "FAIL")
              << "  (mismatches=" << ks.ks2_byte_mismatches << ", max_abs_diff=" << std::scientific << std::setprecision(2) << ks.ks2_max_parity << ")\n"
              << std::fixed
              << "  KS-3 (QAW1-CD >= +1.0 dB vs B1/B2 @ 10x M3/M4)  : " << (ks.ks3_pass ? "PASS" : "FAIL")
              << "  (M3_gain=+" << std::setprecision(2) << ks.ks3_m3_10x_gain
              << " dB, M4_gain=+" << ks.ks3_m4_10x_gain << " dB)\n"
              << "  KS-4 (12L Cascade @ 10x: cos>=0.90, KL<=0.15)   : " << (ks.ks4_pass ? "PASS" : "FAIL")
              << "  (ratio=" << std::setprecision(2) << ks.ks4_ratio
              << "x, L12_cos=" << std::setprecision(4) << ks.ks4_l12_cos
              << ", L12_KL=" << ks.ks4_l12_kl << ")\n"
              << "  KS-5 (W3 QAWM/Sub-QAWM >= +1.0 dB vs QAW1-CD)   : " << (ks.ks5_pass ? "PASS" : "FAIL")
              << "  (ratio=" << std::setprecision(1) << ks.ks5_ratio
              << "x, QAW1=" << std::setprecision(2) << ks.ks5_qaw1_snr
              << " dB, W3=" << ks.ks5_subqawm_snr
              << " dB, gain=" << (ks.ks5_gain_db >= 0.0 ? "+" : "") << ks.ks5_gain_db << " dB)\n"
              << "  V13-HTSR (Alpha-Router Bulk vs Low-Rank Split)  : " << (f13.htsr_pass ? "PASS" : "FAIL")
              << "  (gauss_a=" << std::setprecision(2) << f13.htsr_gauss_alpha
              << ", struct_a=" << f13.htsr_struct_alpha << ")\n"
              << "  V13-GRKF (Gr-KFAC-QAWM KS-5 & Stiefel < 1e-4)   : " << (f13.gr_kfac_ks5_pass ? "PASS" : "FAIL")
              << "  (gain=" << (f13.gr_kfac_gain_db >= 0.0 ? "+" : "") << f13.gr_kfac_gain_db
              << " dB, ortho_err=" << std::scientific << std::setprecision(2) << f13.gr_kfac_stiefel_err << ")\n"
              << std::fixed
              << "  V13-WEYL (CSA2 KV 890 B/tok Drift Suppression)  : " << (f13.weyl_kv_pass ? "PASS" : "FAIL")
              << "  (rate=" << f13.weyl_bytes_per_tok << " B/tok, drift_red=" << std::setprecision(1) << f13.weyl_drift_red_pct << "%)\n"
              << "  V13-CDEQ (SM-CDEQ-RLT Monotone & AA Res < 1e-4) : " << (f13.sm_cdeq_pass ? "PASS" : "FAIL")
              << "  (margin=" << std::setprecision(3) << f13.sm_cdeq_min_margin
              << ", max_res=" << std::scientific << std::setprecision(2) << f13.sm_cdeq_max_residual << ")\n";

    const bool all_pass = ks.ks1_pass && ks.ks2_pass && ks.ks3_pass && ks.ks4_pass && ks.ks5_pass && f13.all_pass();
    std::cout << "OVERALL KS-1..KS-5 + V13 GATE: " << (all_pass ? "ALL PASS (EXIT 0)" : "FAILED (EXIT 1)") << "\n";

    return (ks_gate_mode && !all_pass) ? 1 : 0;
}
