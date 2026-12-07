#pragma once
// Spectral-Stream-CPP v12.0 — Wave W5.1: Zero-Byte CPU OnQ Dynamic-KL Scalar Healer
//
// Optimizes end-to-end final hidden-state / logit Dynamic-KL + Cosine-Norm loss over
// ONLY already-serialized continuous scalars:
//   - QawLinearOp::alpha_fp16 (frozen U_vecs, V_vecs, orthogonal transforms, CALDERA base)
//   - RMSNorm / LayerNorm gamma & beta (ln1_w, ln1_b, ln2_w, ln2_b)
//   - Optional mHC residual scalars (attn_scale, ffn_scale, route_bias, attn_sink)
//
// Hard Invariants:
//   1. `OnqHealReceipt::extra_bytes_added` MUST ALWAYS == 0.
//   2. Exact analytic backprop through frozen QAW1 factors:
//        Forward:  p_l = V_rot^T (Q_R x),  y = Q_L^T (U_rot (alpha * p_l))
//        Backward: q_l = U_rot^T (Q_L g_y), dL/dalpha_l = q_l * p_l,
//                  g_x = Q_R^T (V_rot (alpha * q_l))
//   3. Strict 80/20 held-out validation with FP16 round-trip quantization on every eval.
//   4. Fail-closed FI-12 rollback: if held-out FP16 validation does not strictly improve,
//      `accepted == false` and ALL pre-heal scalars are restored bit-identically.

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <variant>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/ccx_threadpool.hpp"
#include "../ops/orthogonal_transform.hpp"
#include "../ops/spectral_linear_op.hpp"
#include "../compression/littlebit2.hpp"

namespace spectral::finetune {

struct OnqHealConfig {
    uint32_t max_steps               = 40;
    uint32_t batch_tokens            = 64;
    float    lr_init                 = 3.0e-3f;
    float    lr_min                  = 1.0e-4f;
    float    temperature             = 2.0f;
    float    cos_weight              = 1.0f;
    float    norm_weight             = 0.25f;
    float    prox_reg                = 1.0e-3f; // Anchor to initial QAW1-CD alpha_0
    float    val_split_frac          = 0.20f;   // Strictly held-out early stopping
    uint32_t early_stop_patience     = 8;
    bool     heal_rmsnorm_gamma      = true;
    bool     heal_mhc_scalars        = true;
    bool     heal_qaw_alphas         = true;
    bool     quantize_fp16_each_eval = true;    // Verify exact serialized FP16 fidelity
};

struct OnqHealReceipt {
    float    val_cos_before    = 0.0f;
    float    val_cos_after     = 0.0f;
    float    val_kl_before     = 0.0f;
    float    val_kl_after      = 0.0f;
    float    val_loss_before   = 0.0f;
    float    val_loss_after    = 0.0f;
    uint32_t best_step         = 0;
    uint32_t steps_executed    = 0;
    uint64_t params_healed     = 0;
    uint64_t extra_bytes_added = 0; // INVARIANT: MUST ALWAYS == 0!
    double   elapsed_sec       = 0.0;
    bool     accepted          = false; // true iff held-out FP16 val strictly improves
};

// Optional per-layer mHC / residual scalars already stored in .sstr metadata (0 extra bytes)
struct OnqMhcLayerScalars {
    float attn_res_scale = 1.0f;
    float ffn_res_scale  = 1.0f;
};

// Clamped-Norm Key Healing: rescales key vector by 1 / max(||k||_2, min_norm)
// Prevents attention logit blowup on near-zero compressed key vectors (default min_norm = 0.5f).
inline float clamped_norm_key_heal(float* __restrict k, uint32_t dim, float min_norm = 0.5f) noexcept {
    if (!k || dim == 0u) return min_norm;
    const float norm = std::sqrt(std::max(0.0f, spectral::simd::dot_f32_avx2(k, k, dim)));
    const float denom = std::max(norm, min_norm);
    const float inv_d = 1.0f / denom;
    const __m256 vinv = _mm256_set1_ps(inv_d);
    uint32_t i = 0u;
    for (; i + 8u <= dim; i += 8u) {
        _mm256_storeu_ps(k + i, _mm256_mul_ps(_mm256_loadu_ps(k + i), vinv));
    }
    for (; i < dim; ++i) k[i] *= inv_d;
    return denom;
}

// Standard rotary position embedding (RoPE) applied in-place on [dim] vector at position `pos`
inline void apply_rope_inplace(float* __restrict vec, uint32_t dim, uint32_t pos, float theta = 10000.0f) noexcept {
    if (!vec || dim < 2u || pos == 0u) return;
    const uint32_t half = dim / 2u;
    const double inv_half = 1.0 / static_cast<double>(std::max<uint32_t>(1u, half));
    for (uint32_t i = 0u; i < half; ++i) {
        const double freq = std::pow(static_cast<double>(theta), -static_cast<double>(i) * inv_half);
        const double ang  = static_cast<double>(pos) * freq;
        const float cs = static_cast<float>(std::cos(ang));
        const float sn = static_cast<float>(std::sin(ang));
        const float x0 = vec[2u * i];
        const float x1 = vec[2u * i + 1u];
        vec[2u * i]      = x0 * cs - x1 * sn;
        vec[2u * i + 1u] = x0 * sn + x1 * cs;
    }
}

// ============================================================================
// Zero-Noise Tight-Frame Walsh-Hadamard Gradient Recovery
//   P = 64 signed Sylvester Hadamard rows over W <= 64 (default W = 40)
//   per-layer healing parameters. Because H_64[:, 0:W]^T H_64[:, 0:W] = 64 * I_W,
//   central differences along all 64 Hadamard rows recover the EXACT gradient
//   to ~1e-15 on quadratic/linear objectives with ZERO backprop tape & ZERO SPSA variance.
// ============================================================================
struct WalshHadamardTightFrameGrad {
    static constexpr uint32_t kProbes        = 64u;
    static constexpr uint32_t kDefaultParams = 40u;

    static inline int8_t hadamard_entry(uint32_t row, uint32_t col) noexcept {
        return (__builtin_popcount(row & col) & 1) ? static_cast<int8_t>(-1) : static_cast<int8_t>(1);
    }

    // Exact FP64 tight-frame gradient recovery (W <= 64)
    template <typename EvalFn>
    static void recover_gradient_f64(
        const double* theta,
        uint32_t W,
        double eps,
        EvalFn&& eval_fn,
        double* grad_out)
    {
        if (!theta || !grad_out || W == 0u) return;
        const uint32_t w_eff = std::min<uint32_t>(W, kProbes);
        std::vector<double> theta_plus(W, 0.0), theta_minus(W, 0.0);
        std::fill_n(grad_out, W, 0.0);
        const double inv_2eps = 1.0 / (2.0 * eps);
        const double inv_P    = 1.0 / static_cast<double>(kProbes);

        for (uint32_t p = 0u; p < kProbes; ++p) {
            for (uint32_t j = 0u; j < w_eff; ++j) {
                const double h = static_cast<double>(hadamard_entry(p, j));
                theta_plus[j]  = theta[j] + eps * h;
                theta_minus[j] = theta[j] - eps * h;
            }
            for (uint32_t j = w_eff; j < W; ++j) {
                theta_plus[j]  = theta[j];
                theta_minus[j] = theta[j];
            }
            const double fp = static_cast<double>(eval_fn(theta_plus.data(), W));
            const double fm = static_cast<double>(eval_fn(theta_minus.data(), W));
            const double dp = (fp - fm) * inv_2eps;
            for (uint32_t j = 0u; j < w_eff; ++j) {
                const double h = static_cast<double>(hadamard_entry(p, j));
                grad_out[j] += (dp * h) * inv_P;
            }
        }
    }

    // FP32 convenience wrapper delegating to FP64 accumulation
    template <typename EvalFn>
    static void recover_gradient_f32(
        const float* theta,
        uint32_t W,
        float eps,
        EvalFn&& eval_fn,
        float* grad_out)
    {
        if (!theta || !grad_out || W == 0u) return;
        std::vector<double> th64(W), g64(W, 0.0);
        std::vector<float> tmp32(W);
        for (uint32_t j = 0u; j < W; ++j) th64[j] = static_cast<double>(theta[j]);
        recover_gradient_f64(th64.data(), W, static_cast<double>(eps),
            [&](const double* pt, uint32_t n) -> double {
                for (uint32_t i = 0u; i < n; ++i) tmp32[i] = static_cast<float>(pt[i]);
                return static_cast<double>(eval_fn(tmp32.data(), n));
            }, g64.data());
        for (uint32_t j = 0u; j < W; ++j) grad_out[j] = static_cast<float>(g64[j]);
    }
};

namespace detail {

inline float f32_round_fp16(float v) noexcept {
    return spectral::simd::f16_to_float(spectral::simd::float_to_f16(v));
}

// Pre-decoded frozen linear operator for fast analytic forward + backward (zero weight mutation)
struct FrozenLinearCache {
    bool     valid       = false;
    bool     is_qaw1     = false;
    uint32_t rows        = 0;
    uint32_t cols        = 0;
    uint16_t rank        = 0;

    // QAW1 frozen factors (decoded once in rotated basis; never serialized/mutated)
    ops::OrthogonalTransformSpec qL{};
    ops::OrthogonalTransformSpec qR{};
    std::vector<float> U_rot;          // [rank x rows]
    std::vector<float> V_rot;          // [rank x cols]
    std::vector<float> smooth_in;      // [cols] if non-empty
    std::vector<float> smooth_out;     // [rows] if non-empty
    // Zero-OOM streaming pointers (eliminates dense [rows x cols] FP32 materialization!)
    const ops::CalderaDenseBase* caldera_ptr = nullptr;
    const ops::SpectralLinearOp* op_ptr      = nullptr;

    // Offset into flat parameter vector `phi` for this operator's alpha_fp16 (SIZE_MAX if frozen)
    size_t alpha_param_offset = std::numeric_limits<size_t>::max();
    ops::QawLinearOp* qaw_ptr = nullptr;
};

struct FrozenLayerCache {
    uint32_t hidden_dim   = 0;
    uint32_t ffn_dim      = 0;
    uint32_t qkv_rows     = 0;
    float    rms_eps      = 1e-12f;
    bool     is_rmsnorm   = false;
    float    swiglu_limit = 0.0f;

    FrozenLinearCache attn_qkv;
    FrozenLinearCache attn_o;
    FrozenLinearCache ffn_gate;
    FrozenLinearCache ffn_up;
    FrozenLinearCache ffn_down;

    bool   has_ln1_w = false;
    bool   has_ln1_b = false;
    bool   has_ln2_w = false;
    bool   has_ln2_b = false;
    size_t ln1_w_off = std::numeric_limits<size_t>::max();
    size_t ln1_b_off = std::numeric_limits<size_t>::max();
    size_t ln2_w_off = std::numeric_limits<size_t>::max();
    size_t ln2_b_off = std::numeric_limits<size_t>::max();
    size_t mhc_attn_off = std::numeric_limits<size_t>::max();
    size_t mhc_ffn_off  = std::numeric_limits<size_t>::max();

    // Immutable copies when norm healing is disabled
    std::vector<float> frozen_ln1_w;
    std::vector<float> frozen_ln1_b;
    std::vector<float> frozen_ln2_w;
    std::vector<float> frozen_ln2_b;
    float frozen_mhc_attn = 1.0f;
    float frozen_mhc_ffn  = 1.0f;
};

inline void build_frozen_linear(
    ops::SpectralLinearOp& op,
    bool heal_alphas,
    std::vector<float>& phi,
    std::vector<uint8_t>& phi_is_fp16,
    FrozenLinearCache& out)
{
    out = FrozenLinearCache{};
    if (!op.valid()) return;
    out.valid = true;
    out.rows  = op.rows();
    out.cols  = op.cols();

    if (std::holds_alternative<ops::QawLinearOp>(op.impl)) {
        auto& q = std::get<ops::QawLinearOp>(op.impl);
        out.is_qaw1 = true;
        out.qaw_ptr = &q;
        out.rank    = q.header.rank;
        out.qL = ops::OrthogonalTransformSpec{
            static_cast<ops::OrthogonalBackend>(q.header.ortho_left), q.header.seed_left, out.rows, {}
        };
        out.qR = ops::OrthogonalTransformSpec{
            static_cast<ops::OrthogonalBackend>(q.header.ortho_right), q.header.seed_right, out.cols, {}
        };
        out.U_rot.assign(static_cast<size_t>(out.rank) * out.rows, 0.0f);
        out.V_rot.assign(static_cast<size_t>(out.rank) * out.cols, 0.0f);
        for (uint16_t k = 0; k < out.rank; ++k) {
            spectral::simd::dequantize_vec_b(q.U_vecs[k], out.U_rot.data() + static_cast<size_t>(k) * out.rows);
            spectral::simd::dequantize_vec_b(q.V_vecs[k], out.V_rot.data() + static_cast<size_t>(k) * out.cols);
        }
        if (!q.smooth_diag_in_fp16.empty() && q.smooth_diag_in_fp16.size() == out.cols) {
            out.smooth_in.resize(out.cols);
            for (uint32_t j = 0; j < out.cols; ++j) {
                out.smooth_in[j] = spectral::simd::f16_to_float(q.smooth_diag_in_fp16[j]);
            }
        }
        if (!q.smooth_diag_out_fp16.empty() && q.smooth_diag_out_fp16.size() == out.rows) {
            out.smooth_out.resize(out.rows);
            for (uint32_t i = 0; i < out.rows; ++i) {
                out.smooth_out[i] = spectral::simd::f16_to_float(q.smooth_diag_out_fp16[i]);
            }
        }
        if (!q.caldera_base.empty() && !q.caldera_base.packed_rows.empty()) {
            // Stream directly over packed CALDERA rows (zero dense FP32 matrix materialization!)
            out.caldera_ptr = &q.caldera_base;
        }
        if (heal_alphas && out.rank > 0u) {
            out.alpha_param_offset = phi.size();
            for (uint16_t k = 0; k < out.rank; ++k) {
                const uint16_t a16 = (k < q.alpha_fp16.size()) ? q.alpha_fp16[k] : 0u;
                phi.push_back(spectral::simd::f16_to_float(a16));
                phi_is_fp16.push_back(1u);
            }
        }
    } else {
        out.is_qaw1 = false;
        out.op_ptr  = &op;
    }
}

// Row-streamed CALDERA forward GEMV add (0 dense FP32 matrix allocation)
inline void caldera_stream_gemv_add(
    const ops::CalderaDenseBase& cal, uint32_t M, uint32_t N,
    const float* __restrict bx, float* __restrict y_acc) noexcept
{
    const float* lut = ops::detail::lloyd_lut_for_bits(cal.bits);
    const uint32_t stride = static_cast<uint32_t>(cal.row_stride);
    for (uint32_t i = 0u; i < M; ++i) {
        const float sc = spectral::simd::f16_to_float(cal.row_scales_fp16[i]);
        const uint8_t* pay = cal.packed_rows.data() + static_cast<size_t>(i) * stride;
        const ops::detail::UnalignedU32View words{pay};
        float acc = 0.0f;
        if (cal.mode == spectral::simd::VectorQuantMode::E8Lattice2b) {
            const uint32_t n_blk = N / 8u;
            const uint32_t tail  = N % 8u;
            for (uint32_t b = 0u; b < n_blk; ++b) {
                uint16_t code = 0u;
                std::memcpy(&code, pay + b * 2u, 2u);
                const auto blk = spectral::simd::E8ShellCodec::instance().decode(code);
                for (uint32_t lane = 0u; lane < 8u; ++lane) {
                    acc += 0.5f * static_cast<float>(blk.coords[lane]) * bx[b * 8u + lane];
                }
            }
            if (tail > 0u) {
                const uint8_t* tsrc = pay + n_blk * 2u;
                for (uint32_t t = 0u; t < tail; ++t) {
                    const uint8_t q = (tsrc[t >> 2] >> ((t & 3u) * 2u)) & 3u;
                    acc += spectral::simd::kLloydMax2[q] * bx[n_blk * 8u + t];
                }
            }
        } else if (cal.bits == 1u) {
            for (uint32_t j = 0u; j < N; ++j) {
                const uint32_t b = (words[j >> 5] >> (j & 31u)) & 1u;
                acc += (b ? 1.0f : -1.0f) * bx[j];
            }
        } else if (cal.bits == 2u) {
            for (uint32_t j = 0u; j < N; ++j) {
                acc += lut[(words[j >> 4] >> ((j & 15u) * 2u)) & 3u] * bx[j];
            }
        } else if (cal.bits == 3u) {
            for (uint32_t j = 0u; j < N; ++j) {
                acc += lut[(words[j / 10u] >> ((j % 10u) * 3u)) & 7u] * bx[j];
            }
        } else {
            for (uint32_t j = 0u; j < N; ++j) {
                acc += lut[(words[j >> 3] >> ((j & 7u) * 4u)) & 15u] * bx[j];
            }
        }
        y_acc[i] += sc * acc;
    }
}

// Row-streamed CALDERA transpose GEMV add for backward pass (0 dense FP32 matrix allocation)
inline void caldera_stream_gemv_transpose_add(
    const ops::CalderaDenseBase& cal, uint32_t M, uint32_t N,
    const float* __restrict g_y, float* __restrict g_x) noexcept
{
    const float* lut = ops::detail::lloyd_lut_for_bits(cal.bits);
    const uint32_t stride = static_cast<uint32_t>(cal.row_stride);
    for (uint32_t i = 0u; i < M; ++i) {
        const float gyi = g_y[i];
        if (gyi == 0.0f) continue;
        const float sc = gyi * spectral::simd::f16_to_float(cal.row_scales_fp16[i]);
        const uint8_t* pay = cal.packed_rows.data() + static_cast<size_t>(i) * stride;
        const ops::detail::UnalignedU32View words{pay};
        if (cal.mode == spectral::simd::VectorQuantMode::E8Lattice2b) {
            const uint32_t n_blk = N / 8u;
            const uint32_t tail  = N % 8u;
            for (uint32_t b = 0u; b < n_blk; ++b) {
                uint16_t code = 0u;
                std::memcpy(&code, pay + b * 2u, 2u);
                const auto blk = spectral::simd::E8ShellCodec::instance().decode(code);
                for (uint32_t lane = 0u; lane < 8u; ++lane) {
                    g_x[b * 8u + lane] += sc * 0.5f * static_cast<float>(blk.coords[lane]);
                }
            }
            if (tail > 0u) {
                const uint8_t* tsrc = pay + n_blk * 2u;
                for (uint32_t t = 0u; t < tail; ++t) {
                    const uint8_t q = (tsrc[t >> 2] >> ((t & 3u) * 2u)) & 3u;
                    g_x[n_blk * 8u + t] += sc * spectral::simd::kLloydMax2[q];
                }
            }
        } else if (cal.bits == 1u) {
            for (uint32_t j = 0u; j < N; ++j) {
                const uint32_t b = (words[j >> 5] >> (j & 31u)) & 1u;
                g_x[j] += sc * (b ? 1.0f : -1.0f);
            }
        } else if (cal.bits == 2u) {
            for (uint32_t j = 0u; j < N; ++j) {
                g_x[j] += sc * lut[(words[j >> 4] >> ((j & 15u) * 2u)) & 3u];
            }
        } else if (cal.bits == 3u) {
            for (uint32_t j = 0u; j < N; ++j) {
                g_x[j] += sc * lut[(words[j / 10u] >> ((j % 10u) * 3u)) & 7u];
            }
        } else {
            for (uint32_t j = 0u; j < N; ++j) {
                g_x[j] += sc * lut[(words[j >> 3] >> ((j & 7u) * 4u)) & 15u];
            }
        }
    }
}

// Forward pass for FrozenLinearCache, optionally caching latent p_l = V_rot^T (Q_R x) [rank]
inline void linear_forward(
    const FrozenLinearCache& lin,
    const std::vector<float>& phi,
    const float* __restrict x,
    float* __restrict y,
    float* __restrict opt_p_cache,
    std::vector<float>& scr_x,
    std::vector<float>& scr_y,
    std::vector<float>& scr_ortho) noexcept
{
    const uint32_t M = lin.rows;
    const uint32_t N = lin.cols;
    if (!lin.valid || M == 0 || N == 0) {
        if (y && M > 0) std::fill_n(y, M, 0.0f);
        return;
    }

    if (!lin.is_qaw1) {
        if (lin.op_ptr) lin.op_ptr->forward(x, y);
        else std::fill_n(y, M, 0.0f);
        return;
    }

    const uint16_t r = lin.rank;
    scr_x.resize(N);
    if (!lin.smooth_in.empty()) {
        for (uint32_t j = 0; j < N; ++j) scr_x[j] = x[j] * lin.smooth_in[j];
    } else {
        std::memcpy(scr_x.data(), x, static_cast<size_t>(N) * sizeof(float));
    }

    scr_ortho.resize(std::max(M, N));
    ops::apply_orthogonal_forward(lin.qR, scr_x.data(), scr_ortho.data());

    scr_y.assign(M, 0.0f);
    for (uint16_t k = 0; k < r; ++k) {
        const float* vk = lin.V_rot.data() + static_cast<size_t>(k) * N;
        const float pk  = spectral::simd::dot_f32_avx2(vk, scr_x.data(), N);
        if (opt_p_cache) opt_p_cache[k] = pk;

        const float ak = (lin.alpha_param_offset != std::numeric_limits<size_t>::max())
                       ? phi[lin.alpha_param_offset + k]
                       : spectral::simd::f16_to_float(lin.qaw_ptr->alpha_fp16[k]);
        const float ck = ak * pk;
        if (ck == 0.0f) continue;

        const float* uk = lin.U_rot.data() + static_cast<size_t>(k) * M;
        const __m256 vck = _mm256_set1_ps(ck);
        uint32_t i = 0;
        for (; i + 8u <= M; i += 8u) {
            _mm256_storeu_ps(scr_y.data() + i,
                _mm256_fmadd_ps(vck, _mm256_loadu_ps(uk + i), _mm256_loadu_ps(scr_y.data() + i)));
        }
        for (; i < M; ++i) scr_y[i] += ck * uk[i];
    }

    ops::apply_orthogonal_transpose(lin.qL, scr_y.data(), scr_ortho.data());

    if (lin.caldera_ptr && !lin.caldera_ptr->empty() && !lin.caldera_ptr->packed_rows.empty()) {
        // Row-streamed CALDERA base (0 dense FP32 allocation!)
        const float* bx = scr_x.data();
        if (!lin.caldera_ptr->pre_rotated) {
            if (!lin.smooth_in.empty()) {
                for (uint32_t j = 0; j < N; ++j) scr_x[j] = x[j] * lin.smooth_in[j];
                bx = scr_x.data();
            } else {
                bx = x;
            }
        }
        caldera_stream_gemv_add(*lin.caldera_ptr, M, N, bx, scr_y.data());
    }

    if (!lin.smooth_out.empty()) {
        for (uint32_t i = 0; i < M; ++i) y[i] = scr_y[i] * lin.smooth_out[i];
    } else {
        std::memcpy(y, scr_y.data(), static_cast<size_t>(M) * sizeof(float));
    }
}

// Exact analytic backward pass through FrozenLinearCache:
//   g_rot = Q_L g_y
//   q_k   = dot(U_rot[k], g_rot)
//   dL/dalpha_k += q_k * p_k
//   g_x   = Q_R^T (sum_k (alpha_k * q_k) * V_rot[k])
inline void linear_backward(
    const FrozenLinearCache& lin,
    const std::vector<float>& phi,
    const float* __restrict g_y,
    const float* __restrict p_cache,
    float* __restrict g_x,
    std::vector<float>& grad_phi,
    std::vector<float>& scr_gy,
    std::vector<float>& scr_gx,
    std::vector<float>& scr_ortho) noexcept
{
    const uint32_t M = lin.rows;
    const uint32_t N = lin.cols;
    std::fill_n(g_x, N, 0.0f);
    if (!lin.valid || M == 0 || N == 0) return;

    if (!lin.is_qaw1) {
        if (lin.op_ptr && std::holds_alternative<ops::RawDenseLinearOp>(lin.op_ptr->impl)) {
            const auto& raw = std::get<ops::RawDenseLinearOp>(lin.op_ptr->impl);
            if (raw.format == CompressionFormat::RAW_FP32 && raw.raw_bytes.size() >= static_cast<size_t>(M) * N * sizeof(float)) {
                const float* w_all = reinterpret_cast<const float*>(raw.raw_bytes.data());
                for (uint32_t r = 0; r < M; ++r) {
                    const float gyr = g_y[r];
                    if (gyr == 0.0f) continue;
                    const float* wr = w_all + static_cast<size_t>(r) * N;
                    const __m256 vgy = _mm256_set1_ps(gyr);
                    uint32_t c = 0;
                    for (; c + 8u <= N; c += 8u) {
                        _mm256_storeu_ps(g_x + c, _mm256_fmadd_ps(vgy, _mm256_loadu_ps(wr + c), _mm256_loadu_ps(g_x + c)));
                    }
                    for (; c < N; ++c) g_x[c] += gyr * wr[c];
                }
            } else if (raw.format == CompressionFormat::FP16_RAW && raw.raw_bytes.size() >= static_cast<size_t>(M) * N * sizeof(uint16_t)) {
                const uint16_t* w16 = reinterpret_cast<const uint16_t*>(raw.raw_bytes.data());
                for (uint32_t r = 0; r < M; ++r) {
                    const float gyr = g_y[r];
                    if (gyr == 0.0f) continue;
                    const uint16_t* wr = w16 + static_cast<size_t>(r) * N;
                    for (uint32_t c = 0; c < N; ++c) g_x[c] += gyr * spectral::simd::f16_to_float(wr[c]);
                }
            }
        }
        return;
    }

    const uint16_t r = lin.rank;
    scr_gy.resize(M);
    if (!lin.smooth_out.empty()) {
        for (uint32_t i = 0; i < M; ++i) scr_gy[i] = g_y[i] * lin.smooth_out[i];
    } else {
        std::memcpy(scr_gy.data(), g_y, static_cast<size_t>(M) * sizeof(float));
    }

    // Optional frozen CALDERA row-streamed contribution to g_x (0 dense FP32 allocation!)
    if (lin.caldera_ptr && !lin.caldera_ptr->empty() && !lin.caldera_ptr->packed_rows.empty()) {
        if (!lin.caldera_ptr->pre_rotated) {
            caldera_stream_gemv_transpose_add(*lin.caldera_ptr, M, N, scr_gy.data(), g_x);
        }
    }

    scr_ortho.resize(std::max(M, N));
    ops::apply_orthogonal_forward(lin.qL, scr_gy.data(), scr_ortho.data());

    scr_gx.assign(N, 0.0f);
    const bool track_alpha = (lin.alpha_param_offset != std::numeric_limits<size_t>::max());

    for (uint16_t k = 0; k < r; ++k) {
        const float* uk = lin.U_rot.data() + static_cast<size_t>(k) * M;
        const float qk  = spectral::simd::dot_f32_avx2(uk, scr_gy.data(), M);

        if (track_alpha && p_cache) {
            grad_phi[lin.alpha_param_offset + k] += qk * p_cache[k];
        }

        const float ak = track_alpha
                       ? phi[lin.alpha_param_offset + k]
                       : spectral::simd::f16_to_float(lin.qaw_ptr->alpha_fp16[k]);
        const float aq = ak * qk;
        if (aq == 0.0f) continue;

        const float* vk = lin.V_rot.data() + static_cast<size_t>(k) * N;
        const __m256 vaq = _mm256_set1_ps(aq);
        uint32_t c = 0;
        for (; c + 8u <= N; c += 8u) {
            _mm256_storeu_ps(scr_gx.data() + c,
                _mm256_fmadd_ps(vaq, _mm256_loadu_ps(vk + c), _mm256_loadu_ps(scr_gx.data() + c)));
        }
        for (; c < N; ++c) scr_gx[c] += aq * vk[c];
    }

    ops::apply_orthogonal_transpose(lin.qR, scr_gx.data(), scr_ortho.data());

    for (uint32_t j = 0; j < N; ++j) g_x[j] += scr_gx[j];
    if (!lin.smooth_in.empty()) {
        for (uint32_t j = 0; j < N; ++j) g_x[j] *= lin.smooth_in[j];
    }
}

inline void norm_forward(
    const float* __restrict x, uint32_t D,
    const float* __restrict gamma, const float* __restrict beta,
    float eps, bool is_rmsnorm,
    float* __restrict y_out,
    float& mean_out, float& inv_std_out) noexcept
{
    if (is_rmsnorm) {
        mean_out = 0.0f;
        const float sq = spectral::simd::dot_f32_avx2(x, x, D);
        inv_std_out = 1.0f / std::sqrt(sq / static_cast<float>(D) + eps);
        const __m256 vinv = _mm256_set1_ps(inv_std_out);
        uint32_t i = 0;
        for (; i + 8u <= D; i += 8u) {
            const __m256 vx = _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv);
            const __m256 vg = gamma ? _mm256_loadu_ps(gamma + i) : _mm256_set1_ps(1.0f);
            _mm256_storeu_ps(y_out + i, _mm256_mul_ps(vx, vg));
        }
        for (; i < D; ++i) y_out[i] = (x[i] * inv_std_out) * (gamma ? gamma[i] : 1.0f);
        return;
    }

    __m256 vsum = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8u <= D; i += 8u) vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(x + i));
    float mean = spectral::simd::hsum256_ps(vsum);
    for (; i < D; ++i) mean += x[i];
    mean /= static_cast<float>(D);
    mean_out = mean;

    const __m256 vmean = _mm256_set1_ps(mean);
    __m256 vvar = _mm256_setzero_ps();
    i = 0;
    for (; i + 8u <= D; i += 8u) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
        vvar = _mm256_fmadd_ps(d, d, vvar);
    }
    float var = spectral::simd::hsum256_ps(vvar);
    for (; i < D; ++i) {
        const float d = x[i] - mean;
        var += d * d;
    }
    inv_std_out = 1.0f / std::sqrt(var / static_cast<float>(D) + eps);
    const __m256 vinv = _mm256_set1_ps(inv_std_out);
    i = 0;
    for (; i + 8u <= D; i += 8u) {
        const __m256 xhat = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmean), vinv);
        const __m256 vg = gamma ? _mm256_loadu_ps(gamma + i) : _mm256_set1_ps(1.0f);
        const __m256 vb = beta  ? _mm256_loadu_ps(beta + i)  : _mm256_setzero_ps();
        _mm256_storeu_ps(y_out + i, _mm256_fmadd_ps(xhat, vg, vb));
    }
    for (; i < D; ++i) {
        const float xhat = (x[i] - mean) * inv_std_out;
        y_out[i] = xhat * (gamma ? gamma[i] : 1.0f) + (beta ? beta[i] : 0.0f);
    }
}

inline void norm_backward(
    const float* __restrict x, uint32_t D,
    const float* __restrict gamma,
    float mean, float inv_std, bool is_rmsnorm,
    const float* __restrict g_y,
    float* __restrict g_x,
    float* __restrict grad_gamma,
    float* __restrict grad_beta) noexcept
{
    const float inv_D = 1.0f / static_cast<float>(D);
    if (is_rmsnorm) {
        double c = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            const float gi = gamma ? gamma[i] : 1.0f;
            const float xhat = x[i] * inv_std;
            if (grad_gamma) grad_gamma[i] += g_y[i] * xhat;
            c += static_cast<double>(g_y[i]) * static_cast<double>(gi) * static_cast<double>(x[i]);
        }
        const float c_scaled = static_cast<float>(c) * inv_D * inv_std * inv_std;
        for (uint32_t i = 0; i < D; ++i) {
            const float gi = gamma ? gamma[i] : 1.0f;
            g_x[i] = inv_std * (g_y[i] * gi - c_scaled * x[i]);
        }
        return;
    }

    double m1 = 0.0, m2 = 0.0;
    for (uint32_t i = 0; i < D; ++i) {
        const float gi   = gamma ? gamma[i] : 1.0f;
        const float xhat = (x[i] - mean) * inv_std;
        if (grad_gamma) grad_gamma[i] += g_y[i] * xhat;
        if (grad_beta)  grad_beta[i]  += g_y[i];
        const float gt = g_y[i] * gi;
        m1 += static_cast<double>(gt);
        m2 += static_cast<double>(gt) * static_cast<double>(xhat);
    }
    const float fm1 = static_cast<float>(m1) * inv_D;
    const float fm2 = static_cast<float>(m2) * inv_D;
    for (uint32_t i = 0; i < D; ++i) {
        const float gi   = gamma ? gamma[i] : 1.0f;
        const float xhat = (x[i] - mean) * inv_std;
        g_x[i] = inv_std * (g_y[i] * gi - fm1 - xhat * fm2);
    }
}

struct TokenLossMetrics {
    double kl   = 0.0;
    double cos  = 0.0;
    double loss = 0.0;
};

// Computes exact OnQ Dynamic-KL + Cosine-Norm loss and gradient dL/d(h_hat) for one token
inline TokenLossMetrics compute_onq_token_loss_and_grad(
    const float* __restrict h_hat,
    const float* __restrict h_ref,
    uint32_t D,
    const OnqHealConfig& cfg,
    float* __restrict opt_grad_out,
    float grad_scale,
    std::vector<float>& p_ref,
    std::vector<float>& p_hat) noexcept
{
    TokenLossMetrics m{};
    if (D == 0) return m;

    const float tau = std::max(cfg.temperature, 1e-3f);
    const float inv_tau = 1.0f / tau;

    p_ref.resize(D);
    p_hat.resize(D);

    float max_r = h_ref[0] * inv_tau;
    float max_h = h_hat[0] * inv_tau;
    for (uint32_t i = 1; i < D; ++i) {
        max_r = std::max(max_r, h_ref[i] * inv_tau);
        max_h = std::max(max_h, h_hat[i] * inv_tau);
    }

    double sum_r = 0.0, sum_h = 0.0;
    for (uint32_t i = 0; i < D; ++i) {
        const float er = std::exp(h_ref[i] * inv_tau - max_r);
        const float eh = std::exp(h_hat[i] * inv_tau - max_h);
        p_ref[i] = er;
        p_hat[i] = eh;
        sum_r += static_cast<double>(er);
        sum_h += static_cast<double>(eh);
    }
    const float inv_sr = static_cast<float>(1.0 / std::max(sum_r, 1e-30));
    const float inv_sh = static_cast<float>(1.0 / std::max(sum_h, 1e-30));

    double kl = 0.0;
    for (uint32_t i = 0; i < D; ++i) {
        p_ref[i] *= inv_sr;
        p_hat[i] *= inv_sh;
        if (p_ref[i] > 1e-12f) {
            kl += static_cast<double>(p_ref[i]) *
                  std::log(static_cast<double>(p_ref[i]) / std::max(static_cast<double>(p_hat[i]), 1e-12));
        }
    }
    const double kl_scaled = static_cast<double>(tau) * static_cast<double>(tau) * std::max(0.0, kl);

    const double dot_rh = static_cast<double>(spectral::simd::dot_f32_avx2(h_ref, h_hat, D));
    const double nr2    = static_cast<double>(spectral::simd::dot_f32_avx2(h_ref, h_ref, D));
    const double nh2    = static_cast<double>(spectral::simd::dot_f32_avx2(h_hat, h_hat, D));
    const double nr     = std::sqrt(std::max(nr2, 1e-24));
    const double nh     = std::sqrt(std::max(nh2, 1e-24));
    const double cos_v  = std::clamp(dot_rh / (nr * nh), -1.0, 1.0);
    const double norm_d = (nh / nr) - 1.0;

    m.kl   = kl_scaled;
    m.cos  = cos_v;
    m.loss = kl_scaled +
             static_cast<double>(cfg.cos_weight) * (1.0 - cos_v) +
             static_cast<double>(cfg.norm_weight) * (norm_d * norm_d);

    if (opt_grad_out) {
        const float inv_nh   = static_cast<float>(1.0 / nh);
        const float inv_nr   = static_cast<float>(1.0 / nr);
        const float cos_f    = static_cast<float>(cos_v);
        const float norm_c   = 2.0f * cfg.norm_weight * static_cast<float>(norm_d) * inv_nr * inv_nh;
        const float cos_c    = -cfg.cos_weight * inv_nh;
        for (uint32_t i = 0; i < D; ++i) {
            const float g_kl   = tau * (p_hat[i] - p_ref[i]);
            const float g_cos  = cos_c * (h_ref[i] * inv_nr - cos_f * h_hat[i] * inv_nh);
            const float g_norm = norm_c * h_hat[i];
            opt_grad_out[i] = grad_scale * (g_kl + g_cos + g_norm);
        }
    }
    return m;
}

struct LayerForwardCache {
    std::vector<float> x_in;
    std::vector<float> p_qkv;
    std::vector<float> v_in;
    float              attn_gate = 1.0f;
    std::vector<float> p_o;
    std::vector<float> o_out;
    std::vector<float> x1_pre;
    float              ln1_mean = 0.0f;
    float              ln1_inv  = 1.0f;
    std::vector<float> x1;
    std::vector<float> p_gate;
    std::vector<float> p_up;
    std::vector<float> g_pre;
    std::vector<float> u_pre;
    std::vector<float> swiglu_h;
    std::vector<float> p_down;
    std::vector<float> d_out;
    std::vector<float> x2_pre;
    float              ln2_mean = 0.0f;
    float              ln2_inv  = 1.0f;
};

inline void stack_forward_token(
    const std::vector<FrozenLayerCache>& stack,
    const std::vector<float>& phi,
    const float* x_in,
    uint32_t D,
    float* y_out,
    std::vector<LayerForwardCache>* opt_cache,
    std::vector<float>& scr_x,
    std::vector<float>& scr_y,
    std::vector<float>& scr_ortho,
    uint32_t token_pos = 0u)
{
    const size_t L = stack.size();
    std::vector<float> cur(x_in, x_in + D);
    std::vector<float> nxt(D, 0.0f);
    if (opt_cache && opt_cache->size() != L) opt_cache->resize(L);

    std::vector<float> qkv_tmp, o_tmp, g_tmp, u_tmp, h_tmp, d_tmp, x1_pre_tmp, x1_tmp, x2_pre_tmp;

    for (size_t l = 0; l < L; ++l) {
        const auto& lc = stack[l];
        const uint32_t F = lc.ffn_dim;
        LayerForwardCache* c = opt_cache ? &(*opt_cache)[l] : nullptr;

        if (c) c->x_in = cur;

        // 1. Attention residual branch
        const bool has_attn = lc.attn_qkv.valid && lc.attn_o.valid;
        const float mhc_a = (lc.mhc_attn_off != std::numeric_limits<size_t>::max())
                          ? phi[lc.mhc_attn_off] : lc.frozen_mhc_attn;
        x1_pre_tmp = cur;
        if (has_attn) {
            qkv_tmp.resize(lc.attn_qkv.rows);
            if (c) c->p_qkv.resize(lc.attn_qkv.rank);
            linear_forward(lc.attn_qkv, phi, cur.data(), qkv_tmp.data(),
                           (c && lc.attn_qkv.rank > 0) ? c->p_qkv.data() : nullptr,
                           scr_x, scr_y, scr_ortho);
            float attn_gate = 1.0f;
            float* v_ptr = qkv_tmp.data();
            if (lc.attn_qkv.rows >= 3u * D) {
                // Real Q/K + RoPE + Clamped-Norm Key Healing (max(||k||_2, 0.5)) forward surrogate
                float* q_ptr = qkv_tmp.data();
                float* k_ptr = qkv_tmp.data() + static_cast<size_t>(D);
                v_ptr        = qkv_tmp.data() + static_cast<size_t>(2u * D);
                apply_rope_inplace(q_ptr, D, token_pos);
                apply_rope_inplace(k_ptr, D, token_pos);
                (void)clamped_norm_key_heal(k_ptr, D, 0.5f);
                const float qk = spectral::simd::dot_f32_avx2(q_ptr, k_ptr, D) /
                                 std::sqrt(static_cast<float>(std::max<uint32_t>(1u, D)));
                attn_gate = 1.0f / (1.0f + std::exp(-std::clamp(qk, -12.0f, 12.0f)));
                for (uint32_t i = 0; i < D; ++i) v_ptr[i] *= attn_gate;
            }
            if (c) {
                c->attn_gate = attn_gate;
                c->v_in.assign(v_ptr, v_ptr + D);
            }

            o_tmp.resize(D);
            if (c) c->p_o.resize(lc.attn_o.rank);
            linear_forward(lc.attn_o, phi, v_ptr, o_tmp.data(),
                           (c && lc.attn_o.rank > 0) ? c->p_o.data() : nullptr,
                           scr_x, scr_y, scr_ortho);
            if (c) c->o_out = o_tmp;
            for (uint32_t i = 0; i < D; ++i) x1_pre_tmp[i] = cur[i] + mhc_a * o_tmp[i];
        }
        if (c) c->x1_pre = x1_pre_tmp;

        // 2. Norm 1
        x1_tmp.resize(D);
        if (lc.has_ln1_w) {
            const float* gw = (lc.ln1_w_off != std::numeric_limits<size_t>::max())
                            ? (phi.data() + lc.ln1_w_off) : lc.frozen_ln1_w.data();
            const float* gb = lc.has_ln1_b
                            ? ((lc.ln1_b_off != std::numeric_limits<size_t>::max())
                                ? (phi.data() + lc.ln1_b_off) : lc.frozen_ln1_b.data())
                            : nullptr;
            float mean = 0.0f, inv_s = 1.0f;
            norm_forward(x1_pre_tmp.data(), D, gw, gb, lc.rms_eps, lc.is_rmsnorm, x1_tmp.data(), mean, inv_s);
            if (c) { c->ln1_mean = mean; c->ln1_inv = inv_s; }
        } else {
            x1_tmp = x1_pre_tmp;
        }
        if (c) c->x1 = x1_tmp;

        // 3. FFN SwiGLU residual branch
        const bool has_ffn = lc.ffn_gate.valid && lc.ffn_up.valid && lc.ffn_down.valid && F > 0;
        const float mhc_f = (lc.mhc_ffn_off != std::numeric_limits<size_t>::max())
                          ? phi[lc.mhc_ffn_off] : lc.frozen_mhc_ffn;
        x2_pre_tmp = x1_tmp;
        if (has_ffn) {
            g_tmp.resize(F);
            u_tmp.resize(F);
            h_tmp.resize(F);
            d_tmp.resize(D);
            if (c) {
                c->p_gate.resize(lc.ffn_gate.rank);
                c->p_up.resize(lc.ffn_up.rank);
                c->p_down.resize(lc.ffn_down.rank);
            }
            linear_forward(lc.ffn_gate, phi, x1_tmp.data(), g_tmp.data(),
                           (c && lc.ffn_gate.rank > 0) ? c->p_gate.data() : nullptr,
                           scr_x, scr_y, scr_ortho);
            linear_forward(lc.ffn_up, phi, x1_tmp.data(), u_tmp.data(),
                           (c && lc.ffn_up.rank > 0) ? c->p_up.data() : nullptr,
                           scr_x, scr_y, scr_ortho);
            if (c) { c->g_pre = g_tmp; c->u_pre = u_tmp; }
            for (uint32_t i = 0; i < F; ++i) {
                float gv = g_tmp[i];
                float uv = u_tmp[i];
                if (lc.swiglu_limit > 0.0f) {
                    gv = std::min(gv, lc.swiglu_limit);
                    uv = std::clamp(uv, -lc.swiglu_limit, lc.swiglu_limit);
                }
                const float sig = 1.0f / (1.0f + std::exp(-gv));
                h_tmp[i] = (gv * sig) * uv;
            }
            if (c) c->swiglu_h = h_tmp;
            linear_forward(lc.ffn_down, phi, h_tmp.data(), d_tmp.data(),
                           (c && lc.ffn_down.rank > 0) ? c->p_down.data() : nullptr,
                           scr_x, scr_y, scr_ortho);
            if (c) c->d_out = d_tmp;
            for (uint32_t i = 0; i < D; ++i) x2_pre_tmp[i] = x1_tmp[i] + mhc_f * d_tmp[i];
        }
        if (c) c->x2_pre = x2_pre_tmp;

        // 4. Norm 2
        if (lc.has_ln2_w) {
            const float* gw = (lc.ln2_w_off != std::numeric_limits<size_t>::max())
                            ? (phi.data() + lc.ln2_w_off) : lc.frozen_ln2_w.data();
            const float* gb = lc.has_ln2_b
                            ? ((lc.ln2_b_off != std::numeric_limits<size_t>::max())
                                ? (phi.data() + lc.ln2_b_off) : lc.frozen_ln2_b.data())
                            : nullptr;
            float mean = 0.0f, inv_s = 1.0f;
            norm_forward(x2_pre_tmp.data(), D, gw, gb, lc.rms_eps, lc.is_rmsnorm, nxt.data(), mean, inv_s);
            if (c) { c->ln2_mean = mean; c->ln2_inv = inv_s; }
        } else {
            nxt = x2_pre_tmp;
        }
        cur.swap(nxt);
    }

    std::memcpy(y_out, cur.data(), static_cast<size_t>(D) * sizeof(float));
}

inline void stack_backward_token(
    const std::vector<FrozenLayerCache>& stack,
    const std::vector<float>& phi,
    const std::vector<LayerForwardCache>& cache,
    uint32_t D,
    const float* g_y_top,
    std::vector<float>& grad_phi,
    std::vector<float>& scr_gy,
    std::vector<float>& scr_gx,
    std::vector<float>& scr_ortho)
{
    std::vector<float> g_cur(g_y_top, g_y_top + D);
    std::vector<float> g_tmp(D), g_x1(D), g_h, g_g, g_u, g_x1_g(D), g_x1_u(D), g_o(D), g_v(D), g_qkv, g_x0(D);

    for (size_t l = stack.size(); l-- > 0u; ) {
        const auto& lc = stack[l];
        const auto& c  = cache[l];
        const uint32_t F = lc.ffn_dim;

        // 4. Backward Norm 2
        if (lc.has_ln2_w) {
            const float* gw = (lc.ln2_w_off != std::numeric_limits<size_t>::max())
                            ? (phi.data() + lc.ln2_w_off) : lc.frozen_ln2_w.data();
            float* ggw = (lc.ln2_w_off != std::numeric_limits<size_t>::max())
                       ? (grad_phi.data() + lc.ln2_w_off) : nullptr;
            float* ggb = (lc.has_ln2_b && lc.ln2_b_off != std::numeric_limits<size_t>::max())
                       ? (grad_phi.data() + lc.ln2_b_off) : nullptr;
            norm_backward(c.x2_pre.data(), D, gw, c.ln2_mean, c.ln2_inv, lc.is_rmsnorm,
                          g_cur.data(), g_tmp.data(), ggw, ggb);
            g_cur.swap(g_tmp);
        }

        // 3. Backward FFN SwiGLU residual
        g_x1 = g_cur;
        const bool has_ffn = lc.ffn_gate.valid && lc.ffn_up.valid && lc.ffn_down.valid && F > 0;
        if (has_ffn) {
            const float mhc_f = (lc.mhc_ffn_off != std::numeric_limits<size_t>::max())
                              ? phi[lc.mhc_ffn_off] : lc.frozen_mhc_ffn;
            if (lc.mhc_ffn_off != std::numeric_limits<size_t>::max()) {
                grad_phi[lc.mhc_ffn_off] += spectral::simd::dot_f32_avx2(g_cur.data(), c.d_out.data(), D);
            }
            for (uint32_t i = 0; i < D; ++i) g_tmp[i] = g_cur[i] * mhc_f;

            g_h.resize(F);
            linear_backward(lc.ffn_down, phi, g_tmp.data(),
                            c.p_down.empty() ? nullptr : c.p_down.data(),
                            g_h.data(), grad_phi, scr_gy, scr_gx, scr_ortho);

            g_g.resize(F);
            g_u.resize(F);
            for (uint32_t i = 0; i < F; ++i) {
                float gv = c.g_pre[i];
                float uv = c.u_pre[i];
                bool g_clamped = false;
                bool u_clamped = false;
                if (lc.swiglu_limit > 0.0f) {
                    if (gv > lc.swiglu_limit) { gv = lc.swiglu_limit; g_clamped = true; }
                    if (uv > lc.swiglu_limit) { uv = lc.swiglu_limit; u_clamped = true; }
                    else if (uv < -lc.swiglu_limit) { uv = -lc.swiglu_limit; u_clamped = true; }
                }
                const float sig = 1.0f / (1.0f + std::exp(-gv));
                const float silu = gv * sig;
                const float dsilu = sig * (1.0f + gv * (1.0f - sig));
                g_g[i] = g_clamped ? 0.0f : (g_h[i] * uv * dsilu);
                g_u[i] = u_clamped ? 0.0f : (g_h[i] * silu);
            }

            linear_backward(lc.ffn_gate, phi, g_g.data(),
                            c.p_gate.empty() ? nullptr : c.p_gate.data(),
                            g_x1_g.data(), grad_phi, scr_gy, scr_gx, scr_ortho);
            linear_backward(lc.ffn_up, phi, g_u.data(),
                            c.p_up.empty() ? nullptr : c.p_up.data(),
                            g_x1_u.data(), grad_phi, scr_gy, scr_gx, scr_ortho);
            for (uint32_t i = 0; i < D; ++i) g_x1[i] += g_x1_g[i] + g_x1_u[i];
        }

        // 2. Backward Norm 1
        if (lc.has_ln1_w) {
            const float* gw = (lc.ln1_w_off != std::numeric_limits<size_t>::max())
                            ? (phi.data() + lc.ln1_w_off) : lc.frozen_ln1_w.data();
            float* ggw = (lc.ln1_w_off != std::numeric_limits<size_t>::max())
                       ? (grad_phi.data() + lc.ln1_w_off) : nullptr;
            float* ggb = (lc.has_ln1_b && lc.ln1_b_off != std::numeric_limits<size_t>::max())
                       ? (grad_phi.data() + lc.ln1_b_off) : nullptr;
            norm_backward(c.x1_pre.data(), D, gw, c.ln1_mean, c.ln1_inv, lc.is_rmsnorm,
                          g_x1.data(), g_tmp.data(), ggw, ggb);
            g_x1.swap(g_tmp);
        }

        // 1. Backward Attention residual
        g_cur = g_x1;
        const bool has_attn = lc.attn_qkv.valid && lc.attn_o.valid;
        if (has_attn) {
            const float mhc_a = (lc.mhc_attn_off != std::numeric_limits<size_t>::max())
                              ? phi[lc.mhc_attn_off] : lc.frozen_mhc_attn;
            if (lc.mhc_attn_off != std::numeric_limits<size_t>::max()) {
                grad_phi[lc.mhc_attn_off] += spectral::simd::dot_f32_avx2(g_x1.data(), c.o_out.data(), D);
            }
            for (uint32_t i = 0; i < D; ++i) g_o[i] = g_x1[i] * mhc_a;

            linear_backward(lc.attn_o, phi, g_o.data(),
                            c.p_o.empty() ? nullptr : c.p_o.data(),
                            g_v.data(), grad_phi, scr_gy, scr_gx, scr_ortho);

            g_qkv.assign(lc.attn_qkv.rows, 0.0f);
            const size_t v_off = (lc.attn_qkv.rows >= 3u * D) ? static_cast<size_t>(2u * D) : 0u;
            for (uint32_t i = 0u; i < D; ++i) g_qkv[v_off + i] = g_v[i] * c.attn_gate;

            linear_backward(lc.attn_qkv, phi, g_qkv.data(),
                            c.p_qkv.empty() ? nullptr : c.p_qkv.data(),
                            g_x0.data(), grad_phi, scr_gy, scr_gx, scr_ortho);
            for (uint32_t i = 0; i < D; ++i) g_cur[i] += g_x0[i];
        }
    }
}

} // namespace detail

class OnqAlphaHealer {
public:
    // Executes zero-byte CPU reverse-mode AdamW over frozen QAW1/SpectralLinearOp stacks.
    // Mutates operators in-place ONLY if held-out 20% FP16-rounded validation strictly improves.
    static OnqHealReceipt heal_transformer_stack(
        std::vector<ops::SpectralLayerBlock>& layers,
        const float* x_calib_tokens,   // [T x D]
        const float* y_ref_targets,    // [T x D]
        uint32_t num_tokens,
        uint32_t hidden_dim,
        const OnqHealConfig& cfg,
        kernels::CCXThreadPool& pool,
        std::vector<OnqMhcLayerScalars>* opt_mhc = nullptr)
    {
        const auto t_start = std::chrono::steady_clock::now();
        OnqHealReceipt receipt{};
        receipt.extra_bytes_added = 0ULL;
        receipt.accepted = false;

        if (layers.empty() || !x_calib_tokens || !y_ref_targets || num_tokens < 2u || hidden_dim == 0u) {
            receipt.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            return receipt;
        }

        // Strict held-out validation split (default 20%)
        const float val_frac = std::clamp(cfg.val_split_frac, 0.05f, 0.50f);
        uint32_t T_val = static_cast<uint32_t>(std::lround(static_cast<double>(num_tokens) * val_frac));
        T_val = std::clamp(T_val, 1u, num_tokens - 1u);
        const uint32_t T_fit = num_tokens - T_val;

        // 1. Capture exact bit-identical pre-heal snapshot for fail-closed FI-12 rollback
        struct LayerSnapshot {
            std::vector<uint16_t> qkv_alpha;
            std::vector<uint16_t> o_alpha;
            std::vector<uint16_t> gate_alpha;
            std::vector<uint16_t> up_alpha;
            std::vector<uint16_t> down_alpha;
            std::vector<float>    ln1_w;
            std::vector<float>    ln1_b;
            std::vector<float>    ln2_w;
            std::vector<float>    ln2_b;
        };
        auto snap_alpha = [](const ops::SpectralLinearOp& op) -> std::vector<uint16_t> {
            if (std::holds_alternative<ops::QawLinearOp>(op.impl)) {
                return std::get<ops::QawLinearOp>(op.impl).alpha_fp16;
            }
            return {};
        };
        auto restore_alpha = [](ops::SpectralLinearOp& op, const std::vector<uint16_t>& a) {
            if (std::holds_alternative<ops::QawLinearOp>(op.impl)) {
                std::get<ops::QawLinearOp>(op.impl).alpha_fp16 = a;
            }
        };

        std::vector<LayerSnapshot> pre_snap(layers.size());
        for (size_t l = 0; l < layers.size(); ++l) {
            pre_snap[l].qkv_alpha  = snap_alpha(layers[l].attn_qkv);
            pre_snap[l].o_alpha    = snap_alpha(layers[l].attn_o);
            pre_snap[l].gate_alpha = snap_alpha(layers[l].ffn_gate);
            pre_snap[l].up_alpha   = snap_alpha(layers[l].ffn_up);
            pre_snap[l].down_alpha = snap_alpha(layers[l].ffn_down);
            pre_snap[l].ln1_w      = layers[l].ln1_w;
            pre_snap[l].ln1_b      = layers[l].ln1_b;
            pre_snap[l].ln2_w      = layers[l].ln2_w;
            pre_snap[l].ln2_b      = layers[l].ln2_b;
        }
        std::vector<OnqMhcLayerScalars> pre_mhc;
        if (opt_mhc) pre_mhc = *opt_mhc;

        // 2. Build frozen linear factor caches & pack differentiable scalar vector `phi`
        std::vector<float> phi;
        std::vector<uint8_t> phi_is_fp16;
        std::vector<detail::FrozenLayerCache> stack(layers.size());

        for (size_t l = 0; l < layers.size(); ++l) {
            auto& blk = layers[l];
            auto& lc  = stack[l];
            lc.hidden_dim   = blk.hidden_dim ? blk.hidden_dim : hidden_dim;
            lc.ffn_dim      = blk.ffn_dim;
            lc.rms_eps      = blk.rms_eps;
            lc.is_rmsnorm   = blk.is_rmsnorm;
            lc.swiglu_limit = blk.swiglu_limit;

            detail::build_frozen_linear(blk.attn_qkv, cfg.heal_qaw_alphas, phi, phi_is_fp16, lc.attn_qkv);
            detail::build_frozen_linear(blk.attn_o,   cfg.heal_qaw_alphas, phi, phi_is_fp16, lc.attn_o);
            detail::build_frozen_linear(blk.ffn_gate, cfg.heal_qaw_alphas, phi, phi_is_fp16, lc.ffn_gate);
            detail::build_frozen_linear(blk.ffn_up,   cfg.heal_qaw_alphas, phi, phi_is_fp16, lc.ffn_up);
            detail::build_frozen_linear(blk.ffn_down, cfg.heal_qaw_alphas, phi, phi_is_fp16, lc.ffn_down);
            lc.qkv_rows = lc.attn_qkv.rows;

            lc.has_ln1_w = (blk.ln1_w.size() == hidden_dim);
            lc.has_ln1_b = (!blk.is_rmsnorm && blk.ln1_b.size() == hidden_dim);
            lc.has_ln2_w = (blk.ln2_w.size() == hidden_dim);
            lc.has_ln2_b = (!blk.is_rmsnorm && blk.ln2_b.size() == hidden_dim);

            if (cfg.heal_rmsnorm_gamma) {
                if (lc.has_ln1_w) {
                    lc.ln1_w_off = phi.size();
                    for (float v : blk.ln1_w) { phi.push_back(v); phi_is_fp16.push_back(1u); }
                }
                if (lc.has_ln1_b) {
                    lc.ln1_b_off = phi.size();
                    for (float v : blk.ln1_b) { phi.push_back(v); phi_is_fp16.push_back(1u); }
                }
                if (lc.has_ln2_w) {
                    lc.ln2_w_off = phi.size();
                    for (float v : blk.ln2_w) { phi.push_back(v); phi_is_fp16.push_back(1u); }
                }
                if (lc.has_ln2_b) {
                    lc.ln2_b_off = phi.size();
                    for (float v : blk.ln2_b) { phi.push_back(v); phi_is_fp16.push_back(1u); }
                }
            } else {
                lc.frozen_ln1_w = blk.ln1_w;
                lc.frozen_ln1_b = blk.ln1_b;
                lc.frozen_ln2_w = blk.ln2_w;
                lc.frozen_ln2_b = blk.ln2_b;
            }

            const float ma = (opt_mhc && l < opt_mhc->size()) ? (*opt_mhc)[l].attn_res_scale : 1.0f;
            const float mf = (opt_mhc && l < opt_mhc->size()) ? (*opt_mhc)[l].ffn_res_scale  : 1.0f;
            lc.frozen_mhc_attn = ma;
            lc.frozen_mhc_ffn  = mf;
            if (cfg.heal_mhc_scalars && opt_mhc && l < opt_mhc->size()) {
                lc.mhc_attn_off = phi.size();
                phi.push_back(ma);
                phi_is_fp16.push_back(1u);
                lc.mhc_ffn_off = phi.size();
                phi.push_back(mf);
                phi_is_fp16.push_back(1u);
            }
        }

        const size_t P = phi.size();
        receipt.params_healed = static_cast<uint64_t>(P);

        // Helper: evaluate exact held-out validation metrics (with FP16 round-trip if enabled)
        auto eval_heldout = [&](const std::vector<float>& params, bool round_fp16,
                                float& out_cos, float& out_kl, float& out_loss) {
            std::vector<float> eval_p = params;
            if (round_fp16) {
                for (size_t i = 0; i < P; ++i) {
                    if (phi_is_fp16[i]) eval_p[i] = detail::f32_round_fp16(eval_p[i]);
                }
            }

            std::vector<double> t_cos(T_val, 0.0), t_kl(T_val, 0.0), t_loss(T_val, 0.0);
            pool.parallel_for(T_val, [&](size_t t0, size_t t1, size_t) {
                std::vector<float> y_hat(hidden_dim), scr_x, scr_y, scr_o, pr, ph;
                for (size_t idx = t0; idx < t1; ++idx) {
                    const uint32_t tok = T_fit + static_cast<uint32_t>(idx);
                    const float* xt = x_calib_tokens + static_cast<size_t>(tok) * hidden_dim;
                    const float* yt = y_ref_targets  + static_cast<size_t>(tok) * hidden_dim;
                    detail::stack_forward_token(stack, eval_p, xt, hidden_dim, y_hat.data(), nullptr, scr_x, scr_y, scr_o, tok % 64u);
                    const auto tm = detail::compute_onq_token_loss_and_grad(
                        y_hat.data(), yt, hidden_dim, cfg, nullptr, 0.0f, pr, ph);
                    t_cos[idx]  = tm.cos;
                    t_kl[idx]   = tm.kl;
                    t_loss[idx] = tm.loss;
                }
            });

            double sc = 0.0, sk = 0.0, sl = 0.0;
            for (uint32_t i = 0; i < T_val; ++i) {
                sc += t_cos[i];
                sk += t_kl[i];
                sl += t_loss[i];
            }
            const double inv = 1.0 / static_cast<double>(T_val);
            out_cos  = static_cast<float>(sc * inv);
            out_kl   = static_cast<float>(sk * inv);
            out_loss = static_cast<float>(sl * inv);
        };

        // Baseline held-out evaluation (exact pre-heal FP16 state)
        eval_heldout(phi, cfg.quantize_fp16_each_eval,
                     receipt.val_cos_before, receipt.val_kl_before, receipt.val_loss_before);
        receipt.val_cos_after  = receipt.val_cos_before;
        receipt.val_kl_after   = receipt.val_kl_before;
        receipt.val_loss_after = receipt.val_loss_before;

        if (P == 0u || cfg.max_steps == 0u) {
            receipt.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            return receipt;
        }

        // 3. Cosine-Annealed AdamW with Proximal Anchor + Held-Out FP16 Early Stopping
        const std::vector<float> phi0 = phi;
        std::vector<float> best_phi = phi;
        float best_val_cos  = receipt.val_cos_before;
        float best_val_kl   = receipt.val_kl_before;
        float best_val_loss = receipt.val_loss_before;
        uint32_t best_step  = 0u;
        uint32_t no_improve = 0u;

        std::vector<float> m_adam(P, 0.0f);
        std::vector<float> v_adam(P, 0.0f);
        const float beta1 = 0.9f;
        const float beta2 = 0.999f;
        const float eps_a = 1e-8f;
        const float wd    = 1e-4f;
        const size_t n_thr = std::max<size_t>(1u, pool.num_threads());
        std::vector<std::vector<float>> tl_grads(n_thr, std::vector<float>(P, 0.0f));
        std::vector<float> grad_total(P, 0.0f);

        const uint32_t bsz = std::max(1u, std::min(cfg.batch_tokens, T_fit));
        uint32_t cursor = 0u;

        for (uint32_t step = 1u; step <= cfg.max_steps; ++step) {
            receipt.steps_executed = step;
            for (size_t t = 0; t < n_thr; ++t) std::fill(tl_grads[t].begin(), tl_grads[t].end(), 0.0f);

            const uint32_t batch_start = cursor;
            cursor = (cursor + bsz) % T_fit;
            const float inv_b = 1.0f / static_cast<float>(bsz);

            pool.parallel_for(bsz, [&](size_t b0, size_t b1, size_t tid) {
                auto& g_loc = tl_grads[tid % n_thr];
                std::vector<detail::LayerForwardCache> fcache(stack.size());
                std::vector<float> y_hat(hidden_dim), g_top(hidden_dim), scr_x, scr_y, scr_o, pr, ph;
                for (size_t bi = b0; bi < b1; ++bi) {
                    const uint32_t tok = (batch_start + static_cast<uint32_t>(bi)) % T_fit;
                    const float* xt = x_calib_tokens + static_cast<size_t>(tok) * hidden_dim;
                    const float* yt = y_ref_targets  + static_cast<size_t>(tok) * hidden_dim;
                    detail::stack_forward_token(stack, phi, xt, hidden_dim, y_hat.data(), &fcache, scr_x, scr_y, scr_o, tok % 64u);
                    detail::compute_onq_token_loss_and_grad(
                        y_hat.data(), yt, hidden_dim, cfg, g_top.data(), inv_b, pr, ph);
                    detail::stack_backward_token(stack, phi, fcache, hidden_dim, g_top.data(), g_loc, scr_x, scr_y, scr_o);
                }
            });

            std::fill(grad_total.begin(), grad_total.end(), 0.0f);
            for (size_t t = 0; t < n_thr; ++t) {
                for (size_t i = 0; i < P; ++i) grad_total[i] += tl_grads[t][i];
            }

            // Add proximal anchor gradient: 2 * prox_reg * (phi - phi0) and compute global grad norm
            double gnorm2 = 0.0;
            for (size_t i = 0; i < P; ++i) {
                grad_total[i] += 2.0f * cfg.prox_reg * (phi[i] - phi0[i]);
                if (!std::isfinite(grad_total[i])) grad_total[i] = 0.0f;
                gnorm2 += static_cast<double>(grad_total[i]) * static_cast<double>(grad_total[i]);
            }
            const float gnorm = static_cast<float>(std::sqrt(gnorm2));
            const float gclip = (gnorm > 5.0f) ? (5.0f / gnorm) : 1.0f;

            const double prog = (cfg.max_steps > 1u)
                              ? (static_cast<double>(step - 1u) / static_cast<double>(cfg.max_steps - 1u))
                              : 1.0;
            const float lr = static_cast<float>(
                cfg.lr_min + 0.5 * (cfg.lr_init - cfg.lr_min) * (1.0 + std::cos(3.14159265358979323846 * prog)));
            const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
            const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));

            for (size_t i = 0; i < P; ++i) {
                const float g = grad_total[i] * gclip;
                m_adam[i] = beta1 * m_adam[i] + (1.0f - beta1) * g;
                v_adam[i] = beta2 * v_adam[i] + (1.0f - beta2) * g * g;
                const float mh = m_adam[i] / bc1;
                const float vh = v_adam[i] / bc2;
                phi[i] -= lr * (mh / (std::sqrt(vh) + eps_a) + wd * (phi[i] - phi0[i]));
                if (!std::isfinite(phi[i])) phi[i] = phi0[i];
            }

            // Evaluate exact FP16-rounded held-out validation
            float vcos = 0.0f, vkl = 0.0f, vloss = 0.0f;
            eval_heldout(phi, cfg.quantize_fp16_each_eval, vcos, vkl, vloss);

            const bool strictly_beats_baseline =
                (vkl < receipt.val_kl_before - 1e-7f) &&
                (vcos >= receipt.val_cos_before) &&
                (vloss < receipt.val_loss_before - 1e-7f);
            const bool strictly_beats_best =
                (vloss < best_val_loss - 1e-7f) &&
                (vkl <= best_val_kl + 1e-7f || vkl < receipt.val_kl_before - 1e-7f);

            if (strictly_beats_baseline && strictly_beats_best) {
                best_val_cos  = vcos;
                best_val_kl   = vkl;
                best_val_loss = vloss;
                best_step     = step;
                best_phi      = phi;
                no_improve    = 0u;
            } else {
                ++no_improve;
                if (cfg.early_stop_patience > 0u && no_improve >= cfg.early_stop_patience) {
                    break;
                }
            }
        }

        // 4. Commit strictly improved FP16 checkpoint OR perform bit-identical FI-12 rollback
        if (best_step > 0u &&
            best_val_kl < receipt.val_kl_before &&
            best_val_cos >= receipt.val_cos_before)
        {
            auto commit_alpha = [&](const detail::FrozenLinearCache& lin) {
                if (!lin.is_qaw1 || !lin.qaw_ptr || lin.alpha_param_offset == std::numeric_limits<size_t>::max()) {
                    return;
                }
                auto& a16 = lin.qaw_ptr->alpha_fp16;
                for (uint16_t k = 0; k < lin.rank && k < a16.size(); ++k) {
                    a16[k] = spectral::simd::float_to_f16(best_phi[lin.alpha_param_offset + k]);
                }
            };
            auto commit_vec = [&](size_t off, std::vector<float>& dst) {
                if (off == std::numeric_limits<size_t>::max()) return;
                for (size_t i = 0; i < dst.size(); ++i) {
                    dst[i] = cfg.quantize_fp16_each_eval
                           ? detail::f32_round_fp16(best_phi[off + i])
                           : best_phi[off + i];
                }
            };

            for (size_t l = 0; l < layers.size(); ++l) {
                const auto& lc = stack[l];
                commit_alpha(lc.attn_qkv);
                commit_alpha(lc.attn_o);
                commit_alpha(lc.ffn_gate);
                commit_alpha(lc.ffn_up);
                commit_alpha(lc.ffn_down);
                commit_vec(lc.ln1_w_off, layers[l].ln1_w);
                commit_vec(lc.ln1_b_off, layers[l].ln1_b);
                commit_vec(lc.ln2_w_off, layers[l].ln2_w);
                commit_vec(lc.ln2_b_off, layers[l].ln2_b);
                if (opt_mhc && l < opt_mhc->size()) {
                    if (lc.mhc_attn_off != std::numeric_limits<size_t>::max()) {
                        (*opt_mhc)[l].attn_res_scale = cfg.quantize_fp16_each_eval
                            ? detail::f32_round_fp16(best_phi[lc.mhc_attn_off])
                            : best_phi[lc.mhc_attn_off];
                    }
                    if (lc.mhc_ffn_off != std::numeric_limits<size_t>::max()) {
                        (*opt_mhc)[l].ffn_res_scale = cfg.quantize_fp16_each_eval
                            ? detail::f32_round_fp16(best_phi[lc.mhc_ffn_off])
                            : best_phi[lc.mhc_ffn_off];
                    }
                }
            }

            receipt.val_cos_after  = best_val_cos;
            receipt.val_kl_after   = best_val_kl;
            receipt.val_loss_after = best_val_loss;
            receipt.best_step      = best_step;
            receipt.accepted       = true;
        } else {
            // FI-12 Bit-Identical Rollback
            for (size_t l = 0; l < layers.size(); ++l) {
                restore_alpha(layers[l].attn_qkv, pre_snap[l].qkv_alpha);
                restore_alpha(layers[l].attn_o,   pre_snap[l].o_alpha);
                restore_alpha(layers[l].ffn_gate, pre_snap[l].gate_alpha);
                restore_alpha(layers[l].ffn_up,   pre_snap[l].up_alpha);
                restore_alpha(layers[l].ffn_down, pre_snap[l].down_alpha);
                layers[l].ln1_w = pre_snap[l].ln1_w;
                layers[l].ln1_b = pre_snap[l].ln1_b;
                layers[l].ln2_w = pre_snap[l].ln2_w;
                layers[l].ln2_b = pre_snap[l].ln2_b;
            }
            if (opt_mhc) *opt_mhc = pre_mhc;

            receipt.val_cos_after  = receipt.val_cos_before;
            receipt.val_kl_after   = receipt.val_kl_before;
            receipt.val_loss_after = receipt.val_loss_before;
            receipt.best_step      = 0u;
            receipt.accepted       = false;
        }

        receipt.extra_bytes_added = 0ULL; // Hard invariant
        receipt.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return receipt;
    }

    // Convenience helper to forward a SpectralLayerBlock stack on CPU (for external callers / OOS evaluation)
    static void forward_stack(
        const std::vector<ops::SpectralLayerBlock>& layers,
        const float* x_in,
        float* y_out,
        uint32_t num_tokens,
        uint32_t hidden_dim,
        AlignedBumpArena* opt_arena = nullptr,
        const std::vector<OnqMhcLayerScalars>* opt_mhc = nullptr)
    {
        if (!x_in || !y_out || num_tokens == 0 || hidden_dim == 0) return;
        std::vector<float> cur(hidden_dim), nxt(hidden_dim);
        std::vector<float> qkv_buf, o_buf(hidden_dim), g_buf, u_buf, d_buf(hidden_dim), x1(hidden_dim);

        for (uint32_t t = 0; t < num_tokens; ++t) {
            std::memcpy(cur.data(), x_in + static_cast<size_t>(t) * hidden_dim,
                        static_cast<size_t>(hidden_dim) * sizeof(float));

            for (size_t l = 0; l < layers.size(); ++l) {
                const auto& blk = layers[l];
                const uint32_t D = blk.hidden_dim ? blk.hidden_dim : hidden_dim;
                const uint32_t F = blk.ffn_dim;
                const float ma = (opt_mhc && l < opt_mhc->size()) ? (*opt_mhc)[l].attn_res_scale : 1.0f;
                const float mf = (opt_mhc && l < opt_mhc->size()) ? (*opt_mhc)[l].ffn_res_scale  : 1.0f;

                if (blk.attn_qkv.valid() && blk.attn_o.valid()) {
                    const uint32_t qr = blk.attn_qkv.rows();
                    qkv_buf.resize(std::max(qr, D));
                    blk.attn_qkv.forward(cur.data(), qkv_buf.data(), opt_arena);
                    float* v_ptr = qkv_buf.data();
                    if (qr >= 3u * D) {
                        float* q_ptr = qkv_buf.data();
                        float* k_ptr = qkv_buf.data() + static_cast<size_t>(D);
                        v_ptr        = qkv_buf.data() + static_cast<size_t>(2u * D);
                        apply_rope_inplace(q_ptr, D, t % 64u);
                        apply_rope_inplace(k_ptr, D, t % 64u);
                        (void)clamped_norm_key_heal(k_ptr, D, 0.5f);
                        const float qk = spectral::simd::dot_f32_avx2(q_ptr, k_ptr, D) /
                                         std::sqrt(static_cast<float>(std::max<uint32_t>(1u, D)));
                        const float attn_gate = 1.0f / (1.0f + std::exp(-std::clamp(qk, -12.0f, 12.0f)));
                        for (uint32_t i = 0; i < D; ++i) v_ptr[i] *= attn_gate;
                    }
                    blk.attn_o.forward(v_ptr, o_buf.data(), opt_arena);
                    for (uint32_t i = 0; i < D; ++i) x1[i] = cur[i] + ma * o_buf[i];
                } else {
                    x1 = cur;
                }

                if (blk.ln1_w.size() == D) {
                    float mean = 0.0f, inv = 1.0f;
                    const float* b = (!blk.is_rmsnorm && blk.ln1_b.size() == D) ? blk.ln1_b.data() : nullptr;
                    detail::norm_forward(x1.data(), D, blk.ln1_w.data(), b, blk.rms_eps, blk.is_rmsnorm,
                                         nxt.data(), mean, inv);
                    x1.swap(nxt);
                }

                if (blk.ffn_gate.valid() && blk.ffn_up.valid() && blk.ffn_down.valid() && F > 0) {
                    g_buf.resize(F);
                    u_buf.resize(F);
                    blk.ffn_gate.forward(x1.data(), g_buf.data(), opt_arena);
                    blk.ffn_up.forward(x1.data(), u_buf.data(), opt_arena);
                    for (uint32_t i = 0; i < F; ++i) {
                        float gv = g_buf[i], uv = u_buf[i];
                        if (blk.swiglu_limit > 0.0f) {
                            gv = std::min(gv, blk.swiglu_limit);
                            uv = std::clamp(uv, -blk.swiglu_limit, blk.swiglu_limit);
                        }
                        g_buf[i] = (gv / (1.0f + std::exp(-gv))) * uv;
                    }
                    blk.ffn_down.forward(g_buf.data(), d_buf.data(), opt_arena);
                    for (uint32_t i = 0; i < D; ++i) nxt[i] = x1[i] + mf * d_buf[i];
                } else {
                    nxt = x1;
                }

                if (blk.ln2_w.size() == D) {
                    float mean = 0.0f, inv = 1.0f;
                    const float* b = (!blk.is_rmsnorm && blk.ln2_b.size() == D) ? blk.ln2_b.data() : nullptr;
                    detail::norm_forward(nxt.data(), D, blk.ln2_w.data(), b, blk.rms_eps, blk.is_rmsnorm,
                                         cur.data(), mean, inv);
                } else {
                    cur.swap(nxt);
                }
            }

            std::memcpy(y_out + static_cast<size_t>(t) * hidden_dim, cur.data(),
                        static_cast<size_t>(hidden_dim) * sizeof(float));
        }
    }
};


// ============================================================================
// Zero-Byte LittleBit-2 (h, l, g) Scale KD Refinement (FI-12 Strict Rollback)
// ============================================================================
struct LittleBit2KdReceipt {
    double   mse_before        = 0.0;
    double   mse_after         = 0.0;
    uint32_t steps_executed    = 0u;
    uint32_t best_step         = 0u;
    uint64_t extra_bytes_added = 0ULL; // INVARIANT: MUST ALWAYS == 0!
    bool     accepted          = false;
};

namespace lb2_kd_detail {

struct StageFloatScales {
    std::vector<float> h; // [M]
    std::vector<float> l; // [N]
    std::vector<float> g; // [rank]
};

inline void unpack_stage_scales(const compression::LittleBit2JointItqStage& st, StageFloatScales& out) {
    out.h.resize(st.h_f16.size());
    for (size_t i = 0; i < st.h_f16.size(); ++i) out.h[i] = spectral::simd::f16_to_float(st.h_f16[i]);
    out.l.resize(st.l_f16.size());
    for (size_t j = 0; j < st.l_f16.size(); ++j) out.l[j] = spectral::simd::f16_to_float(st.l_f16[j]);
    out.g.resize(st.g_f16.size());
    for (size_t k = 0; k < st.g_f16.size(); ++k) out.g[k] = spectral::simd::f16_to_float(st.g_f16[k]);
}

inline void pack_stage_scales(const StageFloatScales& in, compression::LittleBit2JointItqStage& st) {
    for (size_t i = 0; i < st.h_f16.size() && i < in.h.size(); ++i) {
        st.h_f16[i] = spectral::simd::float_to_f16(in.h[i]);
    }
    for (size_t j = 0; j < st.l_f16.size() && j < in.l.size(); ++j) {
        st.l_f16[j] = spectral::simd::float_to_f16(in.l[j]);
    }
    for (size_t k = 0; k < st.g_f16.size() && k < in.g.size(); ++k) {
        st.g_f16[k] = spectral::simd::float_to_f16(in.g[k]);
    }
}

// AVX2 forward for one stage with FP32 scales, caching p = V_b^T (l * x) [r_pad] and q = U_b (g * p) [M]
inline void stage_forward_avx2(
    const compression::LittleBit2JointItqStage& st,
    const StageFloatScales& sc,
    uint32_t M, uint32_t N,
    const float* __restrict x,
    float* __restrict p_out,
    float* __restrict z_out,
    float* __restrict q_out,
    float* __restrict y_out,
    bool accumulate) noexcept
{
    if (!st.active() || M == 0u || N == 0u) {
        if (!accumulate) std::fill_n(y_out, M, 0.0f);
        return;
    }
    const uint32_t r     = st.rank;
    const uint32_t words = st.words;
    const uint32_t r_pad = words * 32u;

    const __m256i v_zero  = _mm256_setzero_si256();
    const __m256i v_sign  = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256i v_bits0 = _mm256_setr_epi32(1 << 0,  1 << 1,  1 << 2,  1 << 3,
                                              1 << 4,  1 << 5,  1 << 6,  1 << 7);
    const __m256i v_bits1 = _mm256_setr_epi32(1 << 8,  1 << 9,  1 << 10, 1 << 11,
                                              1 << 12, 1 << 13, 1 << 14, 1 << 15);
    const __m256i v_bits2 = _mm256_setr_epi32(1 << 16, 1 << 17, 1 << 18, 1 << 19,
                                              1 << 20, 1 << 21, 1 << 22, 1 << 23);
    const __m256i v_bits3 = _mm256_setr_epi32(1 << 24, 1 << 25, 1 << 26, 1 << 27,
                                              1 << 28, 1 << 29, 1 << 30, static_cast<int>(1u << 31));
    const __m256  v_one   = _mm256_set1_ps(1.0f);

    // 1. p = V_b^T * (l * x)
    for (uint32_t w = 0u; w < words; ++w) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (uint32_t c = 0u; c < N; ++c) {
            const __m256 v_xl = _mm256_set1_ps(x[c] * sc.l[c]);
            const uint32_t bits = st.V_bits[static_cast<size_t>(c) * words + w];
            const __m256i vw = _mm256_set1_epi32(static_cast<int>(bits));

            const __m256 m0 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits0), v_zero), v_sign));
            const __m256 m1 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits1), v_zero), v_sign));
            const __m256 m2 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits2), v_zero), v_sign));
            const __m256 m3 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits3), v_zero), v_sign));

            acc0 = _mm256_add_ps(acc0, _mm256_xor_ps(v_xl, m0));
            acc1 = _mm256_add_ps(acc1, _mm256_xor_ps(v_xl, m1));
            acc2 = _mm256_add_ps(acc2, _mm256_xor_ps(v_xl, m2));
            acc3 = _mm256_add_ps(acc3, _mm256_xor_ps(v_xl, m3));
        }
        float* pp = p_out + static_cast<size_t>(w) * 32u;
        _mm256_storeu_ps(pp + 0u,  acc0);
        _mm256_storeu_ps(pp + 8u,  acc1);
        _mm256_storeu_ps(pp + 16u, acc2);
        _mm256_storeu_ps(pp + 24u, acc3);
    }

    // 2. z = g * p (zero padding [r..r_pad))
    for (uint32_t k = 0u; k < r; ++k) z_out[k] = p_out[k] * sc.g[k];
    for (uint32_t k = r; k < r_pad; ++k) z_out[k] = 0.0f;

    // 3. q = U_b * z, y (+)= h * q
    for (uint32_t i = 0u; i < M; ++i) {
        const uint32_t* ub = st.U_bits.data() + static_cast<size_t>(i) * words;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (uint32_t w = 0u; w < words; ++w) {
            const __m256i vw = _mm256_set1_epi32(static_cast<int>(ub[w]));
            const float* zp = z_out + static_cast<size_t>(w) * 32u;

            const __m256 s0 = _mm256_xor_ps(v_one, _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits0), v_zero), v_sign)));
            const __m256 s1 = _mm256_xor_ps(v_one, _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits1), v_zero), v_sign)));
            const __m256 s2 = _mm256_xor_ps(v_one, _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits2), v_zero), v_sign)));
            const __m256 s3 = _mm256_xor_ps(v_one, _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits3), v_zero), v_sign)));

            acc0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(zp + 0u),  acc0);
            acc1 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(zp + 8u),  acc1);
            acc2 = _mm256_fmadd_ps(s2, _mm256_loadu_ps(zp + 16u), acc2);
            acc3 = _mm256_fmadd_ps(s3, _mm256_loadu_ps(zp + 24u), acc3);
        }
        const float qi = spectral::simd::hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
        q_out[i] = qi;
        const float val = qi * sc.h[i];
        if (accumulate) y_out[i] += val;
        else            y_out[i]  = val;
    }
}

// Exact AVX2 analytic backward for one stage: accumulates grad_h, grad_l, grad_g
inline void stage_backward_avx2(
    const compression::LittleBit2JointItqStage& st,
    const StageFloatScales& sc,
    uint32_t M, uint32_t N,
    const float* __restrict x,
    const float* __restrict p_in,
    const float* __restrict q_in,
    const float* __restrict g_y,
    float* __restrict b_buf,
    float* __restrict c_buf,
    StageFloatScales& grad) noexcept
{
    if (!st.active() || M == 0u || N == 0u) return;
    const uint32_t r     = st.rank;
    const uint32_t words = st.words;
    const uint32_t r_pad = words * 32u;

    const __m256i v_zero  = _mm256_setzero_si256();
    const __m256i v_sign  = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256i v_bits0 = _mm256_setr_epi32(1 << 0,  1 << 1,  1 << 2,  1 << 3,
                                              1 << 4,  1 << 5,  1 << 6,  1 << 7);
    const __m256i v_bits1 = _mm256_setr_epi32(1 << 8,  1 << 9,  1 << 10, 1 << 11,
                                              1 << 12, 1 << 13, 1 << 14, 1 << 15);
    const __m256i v_bits2 = _mm256_setr_epi32(1 << 16, 1 << 17, 1 << 18, 1 << 19,
                                              1 << 20, 1 << 21, 1 << 22, 1 << 23);
    const __m256i v_bits3 = _mm256_setr_epi32(1 << 24, 1 << 25, 1 << 26, 1 << 27,
                                              1 << 28, 1 << 29, 1 << 30, static_cast<int>(1u << 31));
    const __m256  v_one   = _mm256_set1_ps(1.0f);

    // 1. grad_h[i] += g_y[i] * q[i]; b = U_b^T * (g_y * h)
    for (uint32_t i = 0u; i < M; ++i) {
        grad.h[i] += g_y[i] * q_in[i];
    }
    for (uint32_t w = 0u; w < words; ++w) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (uint32_t i = 0u; i < M; ++i) {
            const __m256 v_ah = _mm256_set1_ps(g_y[i] * sc.h[i]);
            const uint32_t bits = st.U_bits[static_cast<size_t>(i) * words + w];
            const __m256i vw = _mm256_set1_epi32(static_cast<int>(bits));

            const __m256 m0 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits0), v_zero), v_sign));
            const __m256 m1 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits1), v_zero), v_sign));
            const __m256 m2 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits2), v_zero), v_sign));
            const __m256 m3 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits3), v_zero), v_sign));

            acc0 = _mm256_add_ps(acc0, _mm256_xor_ps(v_ah, m0));
            acc1 = _mm256_add_ps(acc1, _mm256_xor_ps(v_ah, m1));
            acc2 = _mm256_add_ps(acc2, _mm256_xor_ps(v_ah, m2));
            acc3 = _mm256_add_ps(acc3, _mm256_xor_ps(v_ah, m3));
        }
        float* bp = b_buf + static_cast<size_t>(w) * 32u;
        _mm256_storeu_ps(bp + 0u,  acc0);
        _mm256_storeu_ps(bp + 8u,  acc1);
        _mm256_storeu_ps(bp + 16u, acc2);
        _mm256_storeu_ps(bp + 24u, acc3);
    }

    // 2. grad_g[k] += b[k] * p[k]; c[k] = b[k] * g[k]
    for (uint32_t k = 0u; k < r; ++k) {
        grad.g[k] += b_buf[k] * p_in[k];
        c_buf[k]   = b_buf[k] * sc.g[k];
    }
    for (uint32_t k = r; k < r_pad; ++k) c_buf[k] = 0.0f;

    // 3. grad_l[c] += (V_b * c)[c] * x[c]
    for (uint32_t c = 0u; c < N; ++c) {
        const uint32_t* vb = st.V_bits.data() + static_cast<size_t>(c) * words;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (uint32_t w = 0u; w < words; ++w) {
            const __m256i vw = _mm256_set1_epi32(static_cast<int>(vb[w]));
            const float* cp = c_buf + static_cast<size_t>(w) * 32u;

            const __m256 s0 = _mm256_xor_ps(v_one, _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits0), v_zero), v_sign)));
            const __m256 s1 = _mm256_xor_ps(v_one, _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits1), v_zero), v_sign)));
            const __m256 s2 = _mm256_xor_ps(v_one, _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits2), v_zero), v_sign)));
            const __m256 s3 = _mm256_xor_ps(v_one, _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vw, v_bits3), v_zero), v_sign)));

            acc0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(cp + 0u),  acc0);
            acc1 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(cp + 8u),  acc1);
            acc2 = _mm256_fmadd_ps(s2, _mm256_loadu_ps(cp + 16u), acc2);
            acc3 = _mm256_fmadd_ps(s3, _mm256_loadu_ps(cp + 24u), acc3);
        }
        const float dc = spectral::simd::hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
        grad.l[c] += dc * x[c];
    }
}

inline double eval_lb2_fp16_mse(
    const compression::LittleBit2JointItqOp& op,
    const float* X_cal,
    const float* Y_teacher,
    uint32_t T)
{
    const uint32_t M = op.rows;
    const uint32_t N = op.cols;
    if (!op.valid() || !X_cal || !Y_teacher || T == 0u || M == 0u || N == 0u) return 0.0;
    std::vector<float> y_hat(M, 0.0f);
    std::vector<float> z_scr(std::max<size_t>(32u, op.scratch_floats_required()), 0.0f);
    double sum_sq = 0.0;
    for (uint32_t t = 0u; t < T; ++t) {
        const float* xt = X_cal + static_cast<size_t>(t) * N;
        const float* yt = Y_teacher + static_cast<size_t>(t) * M;
        op.gemv_avx2(xt, y_hat.data(), z_scr.data());
        for (uint32_t i = 0u; i < M; ++i) {
            const double d = static_cast<double>(y_hat[i]) - static_cast<double>(yt[i]);
            sum_sq += d * d;
        }
    }
    return sum_sq / (static_cast<double>(T) * static_cast<double>(M));
}

} // namespace lb2_kd_detail

// Zero-byte AVX2 AdamW KD refinement on LittleBit2JointItqOp (h_f16, l_f16, g_f16) scales
// with strict monotonic FI-12 rollback if FP16-rounded MSE does not strictly improve.
inline LittleBit2KdReceipt heal_littlebit2_scales_kd(
    compression::LittleBit2JointItqOp& op,
    const float* X_cal,
    const float* Y_teacher,
    uint32_t T,
    uint32_t steps)
{
    LittleBit2KdReceipt rec{};
    rec.extra_bytes_added = 0ULL;
    rec.accepted = false;
    if (!op.valid() || !X_cal || !Y_teacher || T == 0u || steps == 0u) return rec;

    const uint32_t M = op.rows;
    const uint32_t N = op.cols;
    const bool has_s2 = op.stage2.active();

    // 1. Exact bit-identical pre-heal FP16 snapshot for FI-12 rollback
    const std::vector<uint16_t> snap_h1 = op.stage1.h_f16;
    const std::vector<uint16_t> snap_l1 = op.stage1.l_f16;
    const std::vector<uint16_t> snap_g1 = op.stage1.g_f16;
    const std::vector<uint16_t> snap_h2 = has_s2 ? op.stage2.h_f16 : std::vector<uint16_t>{};
    const std::vector<uint16_t> snap_l2 = has_s2 ? op.stage2.l_f16 : std::vector<uint16_t>{};
    const std::vector<uint16_t> snap_g2 = has_s2 ? op.stage2.g_f16 : std::vector<uint16_t>{};

    rec.mse_before = lb2_kd_detail::eval_lb2_fp16_mse(op, X_cal, Y_teacher, T);
    rec.mse_after  = rec.mse_before;
    if (!std::isfinite(rec.mse_before) || rec.mse_before <= 1e-24) return rec;

    // 2. Unpack FP32 working scales & AdamW moments
    lb2_kd_detail::StageFloatScales sc1{}, sc2{};
    lb2_kd_detail::unpack_stage_scales(op.stage1, sc1);
    if (has_s2) lb2_kd_detail::unpack_stage_scales(op.stage2, sc2);

    const lb2_kd_detail::StageFloatScales sc1_0 = sc1;
    const lb2_kd_detail::StageFloatScales sc2_0 = sc2;

    lb2_kd_detail::StageFloatScales m1{}, v1{}, g1{};
    m1.h.assign(M, 0.0f); m1.l.assign(N, 0.0f); m1.g.assign(op.stage1.rank, 0.0f);
    v1.h.assign(M, 0.0f); v1.l.assign(N, 0.0f); v1.g.assign(op.stage1.rank, 0.0f);
    g1.h.assign(M, 0.0f); g1.l.assign(N, 0.0f); g1.g.assign(op.stage1.rank, 0.0f);

    lb2_kd_detail::StageFloatScales m2{}, v2{}, g2{};
    if (has_s2) {
        m2.h.assign(M, 0.0f); m2.l.assign(N, 0.0f); m2.g.assign(op.stage2.rank, 0.0f);
        v2.h.assign(M, 0.0f); v2.l.assign(N, 0.0f); v2.g.assign(op.stage2.rank, 0.0f);
        g2.h.assign(M, 0.0f); g2.l.assign(N, 0.0f); g2.g.assign(op.stage2.rank, 0.0f);
    }

    std::vector<uint16_t> best_h1 = snap_h1, best_l1 = snap_l1, best_g1 = snap_g1;
    std::vector<uint16_t> best_h2 = snap_h2, best_l2 = snap_l2, best_g2 = snap_g2;
    double best_mse = rec.mse_before;
    uint32_t best_step = 0u;

    const uint32_t r1_pad = op.stage1.r_pad();
    const uint32_t r2_pad = has_s2 ? op.stage2.r_pad() : 0u;
    std::vector<float> p1(r1_pad, 0.0f), z1(r1_pad, 0.0f), q1(M, 0.0f);
    std::vector<float> p2(r2_pad, 0.0f), z2(r2_pad, 0.0f), q2(M, 0.0f);
    std::vector<float> y_hat(M, 0.0f), g_y(M, 0.0f);
    std::vector<float> b_buf(std::max(r1_pad, r2_pad), 0.0f);
    std::vector<float> c_buf(std::max(r1_pad, r2_pad), 0.0f);

    const float inv_tm = 1.0f / (static_cast<float>(T) * static_cast<float>(M));
    const float lr_init = 3.0e-3f;
    const float lr_min  = 2.0e-4f;
    const float beta1   = 0.9f;
    const float beta2   = 0.999f;
    const float eps_a   = 1e-8f;
    const float wd      = 1e-4f;
    const uint32_t eval_stride = (steps <= 10u) ? 1u : std::max<uint32_t>(1u, steps / 5u);

    auto adamw_vec = [&](std::vector<float>& w, const std::vector<float>& w0,
                         std::vector<float>& m, std::vector<float>& v,
                         const std::vector<float>& gr,
                         float lr, float bc1, float bc2, float gclip) {
        const size_t n = w.size();
        for (size_t i = 0; i < n; ++i) {
            const float gi = std::isfinite(gr[i]) ? (gr[i] * gclip) : 0.0f;
            m[i] = beta1 * m[i] + (1.0f - beta1) * gi;
            v[i] = beta2 * v[i] + (1.0f - beta2) * gi * gi;
            const float mh = m[i] / bc1;
            const float vh = v[i] / bc2;
            w[i] -= lr * (mh / (std::sqrt(vh) + eps_a) + wd * (w[i] - w0[i]));
            if (!std::isfinite(w[i])) w[i] = w0[i];
        }
    };

    for (uint32_t step = 1u; step <= steps; ++step) {
        rec.steps_executed = step;
        std::fill(g1.h.begin(), g1.h.end(), 0.0f);
        std::fill(g1.l.begin(), g1.l.end(), 0.0f);
        std::fill(g1.g.begin(), g1.g.end(), 0.0f);
        if (has_s2) {
            std::fill(g2.h.begin(), g2.h.end(), 0.0f);
            std::fill(g2.l.begin(), g2.l.end(), 0.0f);
            std::fill(g2.g.begin(), g2.g.end(), 0.0f);
        }

        for (uint32_t t = 0u; t < T; ++t) {
            const float* xt = X_cal + static_cast<size_t>(t) * N;
            const float* yt = Y_teacher + static_cast<size_t>(t) * M;
            lb2_kd_detail::stage_forward_avx2(op.stage1, sc1, M, N, xt, p1.data(), z1.data(), q1.data(), y_hat.data(), false);
            if (has_s2) {
                lb2_kd_detail::stage_forward_avx2(op.stage2, sc2, M, N, xt, p2.data(), z2.data(), q2.data(), y_hat.data(), true);
            }
            for (uint32_t i = 0u; i < M; ++i) {
                g_y[i] = (y_hat[i] - yt[i]) * inv_tm;
            }
            lb2_kd_detail::stage_backward_avx2(op.stage1, sc1, M, N, xt, p1.data(), q1.data(), g_y.data(), b_buf.data(), c_buf.data(), g1);
            if (has_s2) {
                lb2_kd_detail::stage_backward_avx2(op.stage2, sc2, M, N, xt, p2.data(), q2.data(), g_y.data(), b_buf.data(), c_buf.data(), g2);
            }
        }

        double gnorm2 = 0.0;
        auto acc_norm2 = [&](const std::vector<float>& gr) {
            for (float v : gr) if (std::isfinite(v)) gnorm2 += static_cast<double>(v) * static_cast<double>(v);
        };
        acc_norm2(g1.h); acc_norm2(g1.l); acc_norm2(g1.g);
        if (has_s2) { acc_norm2(g2.h); acc_norm2(g2.l); acc_norm2(g2.g); }
        const float gnorm = static_cast<float>(std::sqrt(gnorm2));
        const float gclip = (gnorm > 5.0f) ? (5.0f / gnorm) : 1.0f;

        const double prog = (steps > 1u) ? (static_cast<double>(step - 1u) / static_cast<double>(steps - 1u)) : 1.0;
        const float lr = static_cast<float>(lr_min + 0.5 * (lr_init - lr_min) * (1.0 + std::cos(3.14159265358979323846 * prog)));
        const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
        const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));

        adamw_vec(sc1.h, sc1_0.h, m1.h, v1.h, g1.h, lr, bc1, bc2, gclip);
        adamw_vec(sc1.l, sc1_0.l, m1.l, v1.l, g1.l, lr, bc1, bc2, gclip);
        adamw_vec(sc1.g, sc1_0.g, m1.g, v1.g, g1.g, lr, bc1, bc2, gclip);
        if (has_s2) {
            adamw_vec(sc2.h, sc2_0.h, m2.h, v2.h, g2.h, lr, bc1, bc2, gclip);
            adamw_vec(sc2.l, sc2_0.l, m2.l, v2.l, g2.l, lr, bc1, bc2, gclip);
            adamw_vec(sc2.g, sc2_0.g, m2.g, v2.g, g2.g, lr, bc1, bc2, gclip);
        }

        if ((step % eval_stride) == 0u || step == steps) {
            lb2_kd_detail::pack_stage_scales(sc1, op.stage1);
            if (has_s2) lb2_kd_detail::pack_stage_scales(sc2, op.stage2);
            const double cur_mse = lb2_kd_detail::eval_lb2_fp16_mse(op, X_cal, Y_teacher, T);
            if (std::isfinite(cur_mse) && cur_mse < best_mse - 1e-12) {
                best_mse  = cur_mse;
                best_step = step;
                best_h1   = op.stage1.h_f16;
                best_l1   = op.stage1.l_f16;
                best_g1   = op.stage1.g_f16;
                if (has_s2) {
                    best_h2 = op.stage2.h_f16;
                    best_l2 = op.stage2.l_f16;
                    best_g2 = op.stage2.g_f16;
                }
            }
        }
    }

    // 3. Strict Monotonic FI-12 Commit or Bit-Identical Rollback
    if (best_step > 0u && best_mse < rec.mse_before) {
        op.stage1.h_f16 = best_h1;
        op.stage1.l_f16 = best_l1;
        op.stage1.g_f16 = best_g1;
        if (has_s2) {
            op.stage2.h_f16 = best_h2;
            op.stage2.l_f16 = best_l2;
            op.stage2.g_f16 = best_g2;
        }
        rec.mse_after = best_mse;
        rec.best_step = best_step;
        rec.accepted  = true;
    } else {
        op.stage1.h_f16 = snap_h1;
        op.stage1.l_f16 = snap_l1;
        op.stage1.g_f16 = snap_g1;
        if (has_s2) {
            op.stage2.h_f16 = snap_h2;
            op.stage2.l_f16 = snap_l2;
            op.stage2.g_f16 = snap_g2;
        }
        rec.mse_after = rec.mse_before;
        rec.best_step = 0u;
        rec.accepted  = false;
    }
    rec.extra_bytes_added = 0ULL;
    return rec;
}

} // namespace spectral::finetune
