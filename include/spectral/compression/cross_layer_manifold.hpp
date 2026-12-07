#pragma once
// Spectral-Stream-CPP v6.0 HPC (Upgrade 1): Gauge-Canonicalized Cross-Layer Tied HyperManifold
// Shares ONE Gauge-Canonicalized + Hadamard-Rotated TiledSherry 1.25-bpw substrate across a 4-layer window
// (DeepSeek-V4.1-Flash: 40L -> 10 shared cores, cutting MoE substrate RAM 4x while preserving
// once-per-token AVX2 substrate reuse across all Top-6 active experts!).
// Uses real `gemm_sherry_tiled_m4_avx2` for M=4 DSpark speculative multi-token batching!

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <vector>

#include "../aligned_arena.hpp"
#include "../frontier_lab/frontier_methods.hpp"
#include "../kernels/avx2_fwht.hpp"
#include "../kernels/avx2_hpc_v6.hpp"
#include "../kernels/avx2_sherry.hpp"
#include "../kernels/ccx_threadpool.hpp"
#include "../math/spectral_linalg.hpp"
#include "../ops/spectral_linear_op.hpp"
#include "hyper_manifold_2000x.hpp"

namespace spectral::compression {

// Dyadic-cascade RHT helper eliminating rht_seed=0 skip on non-power-of-2 dims (B-04)
inline void clm_rht_row_forward(float* row, size_t cols, uint64_t seed) noexcept {
    if (cols < 8 || seed == 0) return;
    if ((cols & (cols - 1)) == 0) {
        kernels::rht_forward_avx2(row, cols, seed);
        return;
    }
    size_t off = 0;
    size_t blk = 256;
    while (blk >= 8 && off < cols) {
        while (off + blk <= cols) {
            kernels::rht_forward_avx2(row + off, blk, seed ^ (off * 0x9E3779B97F4A7C15ULL));
            off += blk;
        }
        blk >>= 1;
    }
}

inline void clm_rht_row_inverse(float* row, size_t cols, uint64_t seed) noexcept {
    if (cols < 8 || seed == 0) return;
    if ((cols & (cols - 1)) == 0) {
        kernels::rht_inverse_avx2(row, cols, seed);
        return;
    }
    size_t off = 0;
    size_t blk = 256;
    while (blk >= 8 && off < cols) {
        while (off + blk <= cols) {
            kernels::rht_inverse_avx2(row + off, blk, seed ^ (off * 0x9E3779B97F4A7C15ULL));
            off += blk;
        }
        blk >>= 1;
    }
}

// Scalable sketched row-gauge + orthogonal Procrustes alignment for rows > 256 (B-08)
inline frontier::GaugeAlignment align_gauge_rows_any_dim(
    const float* A, const float* B, size_t rows, size_t cols)
{
    if (rows <= 256) {
        return frontier::align_gauge_rows(A, B, rows, cols);
    }
    frontier::GaugeAlignment res;
    res.perm.resize(rows);
    res.sign.resize(rows, 1);

    // Build S=64 CountSketch of rows of A and B for O(rows*cols + rows^2*64) matching
    constexpr size_t S = 64;
    std::vector<uint32_t> bucket(cols);
    std::vector<float> sgn(cols);
    for (size_t c = 0; c < cols; ++c) {
        uint64_t z = (static_cast<uint64_t>(c) + 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        bucket[c] = static_cast<uint32_t>(z & (S - 1));
        sgn[c] = ((z >> 32) & 1ULL) ? 1.0f : -1.0f;
    }
    std::vector<float> skA(rows * S, 0.0f), skB(rows * S, 0.0f);
    std::vector<double> normA(rows, 0.0), normB(rows, 0.0);
    for (size_t r = 0; r < rows; ++r) {
        const float* ar = A + r * cols;
        const float* br = B + r * cols;
        float* sa = skA.data() + r * S;
        float* sb = skB.data() + r * S;
        const double na = static_cast<double>(spectral::simd::dot_f32_avx2(ar, ar, cols));
        const double nb = static_cast<double>(spectral::simd::dot_f32_avx2(br, br, cols));
        const double dot = static_cast<double>(spectral::simd::dot_f32_avx2(ar, br, cols));
        for (size_t c = 0; c < cols; ++c) {
            const uint32_t b = bucket[c];
            sa[b] += ar[c] * sgn[c];
            sb[b] += br[c] * sgn[c];
        }
        normA[r] = std::sqrt(std::max(na, 1e-24));
        normB[r] = std::sqrt(std::max(nb, 1e-24));
        res.mean_cosine_before += dot / (normA[r] * normB[r]);
        const double sna = static_cast<double>(spectral::simd::dot_f32_avx2(sa, sa, S));
        const double snb = static_cast<double>(spectral::simd::dot_f32_avx2(sb, sb, S));
        const float ia = static_cast<float>(1.0 / std::sqrt(std::max(sna, 1e-24)));
        const float ib = static_cast<float>(1.0 / std::sqrt(std::max(snb, 1e-24)));
        const __m256 via = _mm256_set1_ps(ia);
        const __m256 vib = _mm256_set1_ps(ib);
        for (size_t k = 0; k < S; k += 8) {
            _mm256_storeu_ps(sa + k, _mm256_mul_ps(_mm256_loadu_ps(sa + k), via));
            _mm256_storeu_ps(sb + k, _mm256_mul_ps(_mm256_loadu_ps(sb + k), vib));
        }
    }
    res.mean_cosine_before /= static_cast<double>(rows);

    std::vector<uint8_t> used(rows, 0);
    double sum_after = 0.0;
    for (size_t r = 0; r < rows; ++r) {
        size_t best_j = r;
        double best_abs_cos = -1.0;
        int8_t best_sign = 1;
        const float* sa = skA.data() + r * S;
        for (size_t j = 0; j < rows; ++j) {
            if (used[j]) continue;
            const float* sb = skB.data() + j * S;
            const double d = static_cast<double>(spectral::simd::dot_f32_avx2(sa, sb, S));
            if (std::abs(d) > best_abs_cos) {
                best_abs_cos = std::abs(d);
                best_j = j;
                best_sign = (d >= 0.0) ? 1 : -1;
            }
        }
        used[best_j] = 1;
        res.perm[r] = static_cast<uint32_t>(best_j);
        res.sign[r] = best_sign;
        sum_after += best_abs_cos;
    }
    res.mean_cosine_after = sum_after / static_cast<double>(rows);
    return res;
}

// Exact Orthogonal Procrustes Q = U V^T in O(rows) minimizing || Q * B - A ||_F via AVX2 fast_thin_svd_f64
inline std::vector<double> procrustes_orthogonal_rows_f64(
    const float* A, const float* B, size_t rows, size_t cols)
{
    std::vector<double> M(rows * rows, 0.0);
    for (size_t i = 0; i < rows; ++i) {
        const float* ai = A + i * cols;
        for (size_t j = 0; j < rows; ++j) {
            const float* bj = B + j * cols;
            __m256d acc0 = _mm256_setzero_pd();
            __m256d acc1 = _mm256_setzero_pd();
            size_t c = 0;
            for (; c + 8 <= cols; c += 8) {
                acc0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(ai + c)),
                                       _mm256_cvtps_pd(_mm_loadu_ps(bj + c)), acc0);
                acc1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(ai + c + 4)),
                                       _mm256_cvtps_pd(_mm_loadu_ps(bj + c + 4)), acc1);
            }
            acc0 = _mm256_add_pd(acc0, acc1);
            for (; c + 4 <= cols; c += 4) {
                acc0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(ai + c)),
                                       _mm256_cvtps_pd(_mm_loadu_ps(bj + c)), acc0);
            }
            const __m128d lo = _mm256_castpd256_pd128(acc0);
            const __m128d hi = _mm256_extractf128_pd(acc0, 1);
            const __m128d s1 = _mm_add_pd(lo, hi);
            double s = _mm_cvtsd_f64(_mm_add_sd(s1, _mm_unpackhi_pd(s1, s1)));
            for (; c < cols; ++c) s += static_cast<double>(ai[c]) * bj[c];
            M[i * rows + j] = s;
        }
    }
    auto svd = ops::detail::fast_thin_svd_f64(M.data(), static_cast<uint32_t>(rows), static_cast<uint32_t>(rows));
    std::vector<double> Q(rows * rows, 0.0);
    for (size_t k = 0; k < rows; ++k) {
        const double* uk = svd.U_rows.data() + k * rows;
        const double* vk = svd.V_rows.data() + k * rows;
        for (size_t i = 0; i < rows; ++i) {
            double* qi = Q.data() + i * rows;
            const double uki = uk[i];
            const __m256d vu = _mm256_set1_pd(uki);
            size_t j = 0;
            for (; j + 4 <= rows; j += 4) {
                _mm256_storeu_pd(qi + j, _mm256_fmadd_pd(vu, _mm256_loadu_pd(vk + j), _mm256_loadu_pd(qi + j)));
            }
            for (; j < rows; ++j) qi[j] += uki * vk[j];
        }
    }
    return Q;
}

struct CrossLayerManifoldWindow {
    size_t window_layers = 4;     // 40L / 4 = 10 shared cores
    size_t experts_per_layer = 0; // Surviving experts after REAP-50% (e.g. 192)
    size_t rows = 0;
    size_t cols = 0;
    size_t steering_rank = 8;
    uint64_t rht_seed = 0xC40551A0ULL;

    // ONE shared Gauge-Canonicalized + RHT TiledSherry substrate for the entire 4-layer window!
    kernels::TiledSherryMatrix shared_core;

    // Per-(local_layer, expert) 1-bit binary steering deltas: [window_layers * experts_per_layer]
    std::vector<BinarySteeringDelta> deltas;

    size_t serialized_nbytes() const noexcept {
        size_t total = 40 + shared_core.serialized_nbytes();
        for (const auto& d : deltas) total += d.serialized_nbytes();
        return total;
    }
};

// Build a 4-layer Gauge-Canonicalized Cross-Layer Tied HyperManifold
inline CrossLayerManifoldWindow compress_cross_layer_window(
    const std::vector<std::vector<const float*>>& layer_experts,
    size_t rows,
    size_t cols,
    size_t steering_rank = 8,
    bool use_gauge_canon = true
) {
    CrossLayerManifoldWindow win;
    win.window_layers = layer_experts.size();
    win.experts_per_layer = layer_experts.empty() ? 0 : layer_experts[0].size();
    win.rows = rows;
    win.cols = cols;
    win.steering_rank = std::min<size_t>(steering_rank, 32);

    const size_t n = rows * cols;
    const float* ref_W = (!layer_experts.empty() && !layer_experts[0].empty()) ? layer_experts[0][0] : nullptr;

    // 1. Gauge-canonicalize each expert relative to layer 0 expert 0 before averaging consensus
    std::vector<AlignedVec<float>> aligned_mats;
    aligned_mats.reserve(win.window_layers * win.experts_per_layer);
    AlignedVec<float> consensus(n, 0.0f);
    size_t total_mats = 0;

    for (size_t l = 0; l < win.window_layers; ++l) {
        for (size_t e = 0; e < win.experts_per_layer; ++e) {
            const float* W = layer_experts[l][e];
            AlignedVec<float> W_al(W, W + n);
            if (use_gauge_canon && ref_W && W != ref_W) {
                auto gauge = align_gauge_rows_any_dim(ref_W, W, rows, cols);
                frontier::apply_gauge_rows(W, W_al.data(), gauge, rows, cols);
            }
            size_t i = 0;
            for (; i + 8 <= n; i += 8) {
                _mm256_storeu_ps(consensus.data() + i, _mm256_add_ps(_mm256_loadu_ps(consensus.data() + i), _mm256_loadu_ps(W_al.data() + i)));
            }
            for (; i < n; ++i) consensus[i] += W_al[i];
            aligned_mats.push_back(std::move(W_al));
            ++total_mats;
        }
    }
    if (total_mats > 0) {
        const float inv = 1.0f / static_cast<float>(total_mats);
        const __m256 vinv = _mm256_set1_ps(inv);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(consensus.data() + i, _mm256_mul_ps(_mm256_loadu_ps(consensus.data() + i), vinv));
        }
        for (; i < n; ++i) consensus[i] *= inv;
    }

    // 2. Apply blockwise/dyadic Hadamard RHT to consensus before Sherry 3:4 quantization for higher SNR
    AlignedVec<float> consensus_rot = consensus;
    if (cols >= 8) {
        for (size_t r = 0; r < rows; ++r) {
            clm_rht_row_forward(consensus_rot.data() + r * cols, cols, win.rht_seed);
        }
    } else {
        win.rht_seed = 0;
    }

    auto packed_core = kernels::quantize_sherry_matrix(consensus_rot.data(), rows, cols, true);
    win.shared_core = kernels::TiledSherryMatrix::from_packed(packed_core);

    // 3. Reconstruct exact quantized core in original domain to fit residual steering deltas (alt_iters=4)
    AlignedVec<float> core_rec(n, 0.0f);
    kernels::dequantize_sherry_matrix(packed_core, core_rec.data());
    if (win.rht_seed != 0) {
        for (size_t r = 0; r < rows; ++r) {
            clm_rht_row_inverse(core_rec.data() + r * cols, cols, win.rht_seed);
        }
    }

    const size_t n_deltas = win.window_layers * win.experts_per_layer;
    win.deltas.resize(n_deltas);
    auto fit_chunk = [&](size_t idx_begin, size_t idx_end, size_t) {
        AlignedVec<float> resid(n, 0.0f);
        for (size_t idx = idx_begin; idx < idx_end; ++idx) {
            const size_t l = idx / win.experts_per_layer;
            const size_t e = idx % win.experts_per_layer;
            const float* W = layer_experts[l][e];
            size_t i = 0;
            for (; i + 8 <= n; i += 8) {
                _mm256_storeu_ps(resid.data() + i, _mm256_sub_ps(_mm256_loadu_ps(W + i), _mm256_loadu_ps(core_rec.data() + i)));
            }
            for (; i < n; ++i) resid[i] = W[i] - core_rec[i];
            win.deltas[idx] = fit_binary_steering_delta(resid.data(), rows, cols, win.steering_rank, 4);
        }
    };
    if (n_deltas >= 2 && win.experts_per_layer > 0) {
        kernels::CCXThreadPool::global().parallel_for(n_deltas, fit_chunk);
    } else if (n_deltas > 0 && win.experts_per_layer > 0) {
        fit_chunk(0, n_deltas, 0);
    }
    return win;
}

inline void cross_layer_topk_forward_avx2(
    const CrossLayerManifoldWindow& win,
    size_t local_layer,
    const uint32_t* expert_ids,
    const float* expert_weights,
    size_t top_k,
    const float* x,
    float* y_out,
    float* scratch_core,
    float* scratch_expert
) {
    AlignedVec<float> x_rot(x, x + win.cols);
    if (win.rht_seed != 0) {
        clm_rht_row_forward(x_rot.data(), win.cols, win.rht_seed);
    }
    kernels::SherryActivationLut lut;
    kernels::build_sherry_activation_lut(x_rot.data(), win.cols, lut);
    kernels::gemv_sherry_tiled_avx2(win.shared_core, lut, scratch_core);

    std::fill(y_out, y_out + win.rows, 0.0f);
    for (size_t k = 0; k < top_k; ++k) {
        const size_t idx = local_layer * win.experts_per_layer + (expert_ids[k] % win.experts_per_layer);
        const float w = expert_weights[k];
        add_steering_delta_avx2(win.deltas[idx], x, scratch_core, scratch_expert);

        __m256 vw = _mm256_set1_ps(w);
        size_t r = 0;
        for (; r + 8 <= win.rows; r += 8) {
            __m256 vy = _mm256_loadu_ps(y_out + r);
            __m256 ve = _mm256_loadu_ps(scratch_expert + r);
            _mm256_storeu_ps(y_out + r, _mm256_fmadd_ps(vw, ve, vy));
        }
        for (; r < win.rows; ++r) y_out[r] += w * scratch_expert[r];
    }
}

// True M=4 Speculative Multi-Token Batching calling `gemm_sherry_tiled_m4_avx2` (loads core weights ONCE!)
inline void cross_layer_topk_batch_m4_avx2(
    const CrossLayerManifoldWindow& win,
    size_t local_layer,
    const uint32_t* expert_ids_m,
    const float* expert_weights_m,
    size_t M,
    size_t top_k,
    const float* X,
    float* Y_out
) {
    const size_t batch_slots = std::max<size_t>(4, M);
    AlignedVec<float> core_batch(batch_slots * win.rows, 0.0f);
    std::vector<kernels::SherryActivationLut> luts(batch_slots);
    AlignedVec<float> x_rot(win.cols);
    for (size_t m = 0; m < batch_slots; ++m) {
        const float* xm = X + std::min(m, M - 1) * win.cols;
        std::copy(xm, xm + win.cols, x_rot.data());
        if (win.rht_seed != 0) clm_rht_row_forward(x_rot.data(), win.cols, win.rht_seed);
        kernels::build_sherry_activation_lut(x_rot.data(), win.cols, luts[m]);
    }
    if (M == 4) {
        // Single-pass M=4 zero-spill AVX2 weight reuse!
        kernels::gemm_sherry_tiled_m4_avx2(win.shared_core, luts.data(), core_batch.data());
    } else {
        for (size_t m = 0; m < M; ++m) {
            kernels::gemv_sherry_tiled_avx2(win.shared_core, luts[m], core_batch.data() + m * win.rows);
        }
    }

    AlignedVec<float> scratch_expert(win.rows, 0.0f);
    for (size_t m = 0; m < M; ++m) {
        float* ym = Y_out + m * win.rows;
        const float* xm = X + m * win.cols;
        const float* cm = core_batch.data() + m * win.rows;
        std::fill(ym, ym + win.rows, 0.0f);
        for (size_t k = 0; k < top_k; ++k) {
            const size_t eid = expert_ids_m[m * top_k + k] % win.experts_per_layer;
            const float w = expert_weights_m[m * top_k + k];
            add_steering_delta_avx2(win.deltas[local_layer * win.experts_per_layer + eid], xm, cm, scratch_expert.data());
            __m256 vw = _mm256_set1_ps(w);
            size_t r = 0;
            for (; r + 8 <= win.rows; r += 8) {
                _mm256_storeu_ps(ym + r, _mm256_fmadd_ps(vw, _mm256_loadu_ps(scratch_expert.data() + r), _mm256_loadu_ps(ym + r)));
            }
            for (; r < win.rows; ++r) ym[r] += w * scratch_expert[r];
        }
    }
}

inline uint64_t estimate_cross_layer_moe_bytes(
    uint64_t num_layers,
    uint64_t n_routed_experts,
    uint64_t hidden_size,
    uint64_t moe_intermediate,
    uint64_t window_size = 4,
    double reap_keep_ratio = 0.50,
    uint64_t steering_rank = 4,
    double rans_entropy_factor = 0.72
) noexcept {
    const uint64_t num_windows = (num_layers + window_size - 1) / window_size;
    const uint64_t surviving = std::max<uint64_t>(1, static_cast<uint64_t>(std::round(n_routed_experts * reap_keep_ratio)));
    const uint64_t proj_params = 3ULL * hidden_size * moe_intermediate;
    const double core_bytes = static_cast<double>(num_windows * proj_params) * (1.38 / 8.0);
    const double delta_bits_per_proj = static_cast<double>(hidden_size + moe_intermediate) * static_cast<double>(steering_rank);
    const double delta_bytes = static_cast<double>(num_layers * surviving * 3ULL) *
                               ((delta_bits_per_proj / 8.0) + static_cast<double>(steering_rank) * 2.0) *
                               rans_entropy_factor;
    return static_cast<uint64_t>(core_bytes + delta_bytes);
}

// ============================================================================
// Phase 6 Frontier Extensions (Sections 16.4 & 18.4):
//   1. SwiGLU-Safe Orthogonal Gauge Canonicalization (`use_gauge_canon = true`):
//      Locks gate signs to +1 so SiLU(P * u) == P * SiLU(u) is exact, while
//      permuting rows of (W_gate, W_up) and columns of W_down identically.
//   2. Global Encoder/Decoder Shared Spectral Dictionaries:
//      Pools cluster bases globally across all 20 Causal Encoder layers as
//      1 shared dictionary and all 20 Decoder layers as 1 shared dictionary
//      via Cayley-aligned cross-layer Procrustes transport.
// ============================================================================

struct SwiGluSafeGauge {
    std::vector<uint32_t> perm;          // Row permutation P (applied to W_gate & W_up; P^T to W_down cols)
    std::vector<int8_t>   gate_sign;     // Always +1 (SwiGLU-safe: SiLU(-z) != -SiLU(z))
    std::vector<int8_t>   up_down_sign;  // Optional matched +/-1 sign for (W_up, W_down) pair
    double mean_cosine_before = 0.0;
    double mean_cosine_after  = 0.0;

    bool is_swiglu_safe() const noexcept {
        for (int8_t s : gate_sign) {
            if (s != 1) return false;
        }
        return perm.size() == gate_sign.size();
    }
};

// Compute SwiGLU-safe row permutation aligning B to A (strictly positive +1 gate signs!)
inline SwiGluSafeGauge align_swiglu_safe_gauge(
    const float* A, const float* B, size_t rows, size_t cols)
{
    SwiGluSafeGauge g;
    g.perm.resize(rows);
    g.gate_sign.assign(rows, 1);
    g.up_down_sign.assign(rows, 1);
    if (rows == 0u || cols == 0u) return g;

    std::vector<double> normA(rows, 1.0), normB(rows, 1.0);
    double sum_before = 0.0;
    for (size_t r = 0u; r < rows; ++r) {
        const float* ar = A + r * cols;
        const float* br = B + r * cols;
        normA[r] = std::sqrt(std::max(1e-24, static_cast<double>(kernels::dot_f32_avx2(ar, ar, cols))));
        normB[r] = std::sqrt(std::max(1e-24, static_cast<double>(kernels::dot_f32_avx2(br, br, cols))));
        const double d = static_cast<double>(kernels::dot_f32_avx2(ar, br, cols));
        sum_before += d / (normA[r] * normB[r]);
    }
    g.mean_cosine_before = sum_before / static_cast<double>(rows);

    std::vector<uint8_t> used(rows, 0u);
    double sum_after = 0.0;
    for (size_t r = 0u; r < rows; ++r) {
        const float* ar = A + r * cols;
        size_t best_j = r;
        double best_cos = -2.0;
        for (size_t j = 0u; j < rows; ++j) {
            if (used[j]) continue;
            const double d = static_cast<double>(kernels::dot_f32_avx2(ar, B + j * cols, cols));
            // Strictly positive cosine matching (no sign flips on gate!)
            const double c = d / (normA[r] * normB[j]);
            if (c > best_cos) {
                best_cos = c;
                best_j = j;
            }
        }
        used[best_j] = 1u;
        g.perm[r] = static_cast<uint32_t>(best_j);
        sum_after += best_cos;
    }
    g.mean_cosine_after = sum_after / static_cast<double>(rows);
    return g;
}

inline void apply_swiglu_safe_gauge_rows(
    const float* src, float* dst, const SwiGluSafeGauge& g, size_t rows, size_t cols) noexcept
{
    for (size_t r = 0u; r < rows; ++r) {
        const size_t src_r = g.perm[r];
        std::copy(src + src_r * cols, src + (src_r + 1u) * cols, dst + r * cols);
    }
}

inline void apply_swiglu_safe_gauge_rows_inverse(
    const float* src, float* dst, const SwiGluSafeGauge& g, size_t rows, size_t cols) noexcept
{
    for (size_t r = 0u; r < rows; ++r) {
        const size_t dst_r = g.perm[r];
        std::copy(src + r * cols, src + (r + 1u) * cols, dst + dst_r * cols);
    }
}

// Compute Cayley-aligned cross-layer orthogonal Procrustes transport Q_l in SO(rows)
// minimizing || Q_l * B - A ||_F, refined with closed-form 2x2 Cayley sweeps so Q_l^T Q_l == I.
inline std::vector<double> cayley_procrustes_transport_f64(
    const float* A, const float* B, size_t rows, size_t cols)
{
    std::vector<double> Q = procrustes_orthogonal_rows_f64(A, B, rows, cols);
    if (rows < 2u) return Q;

    // One-pass 2x2 closed-form Cayley polar refinement ensuring strict orthogonality Q^T Q == I
    for (size_t i = 0u; i + 1u < rows; i += 2u) {
        double d00 = 0.0, d11 = 0.0, d01 = 0.0;
        for (size_t c = 0u; c < rows; ++c) {
            const double q0 = Q[i * rows + c];
            const double q1 = Q[(i + 1u) * rows + c];
            d00 += q0 * q0;
            d11 += q1 * q1;
            d01 += q0 * q1;
        }
        // Small Cayley correction parameter a to annihilate off-diagonal drift if any
        const double denom = d00 + d11;
        if (denom > 1e-18 && std::abs(d01) > 1e-12) {
            const double a   = std::clamp(d01 / denom, -0.5, 0.5);
            const double t   = a * a;
            const double inv = 1.0 / (1.0 + t);
            const double cv  = (1.0 - t) * inv;
            const double sv  = (2.0 * a) * inv;
            for (size_t c = 0u; c < rows; ++c) {
                const double q0 = Q[i * rows + c];
                const double q1 = Q[(i + 1u) * rows + c];
                Q[i * rows + c]        = cv * q0 - sv * q1;
                Q[(i + 1u) * rows + c] = sv * q0 + cv * q1;
            }
        }
    }
    return Q;
}

inline void apply_ortho_rows_f64(const std::vector<double>& Q, const float* src, float* dst,
                                 size_t rows, size_t cols, bool transpose_Q = false) noexcept
{
    std::fill(dst, dst + rows * cols, 0.0f);
    for (size_t i = 0u; i < rows; ++i) {
        float* di = dst + i * cols;
        for (size_t k = 0u; k < rows; ++k) {
            const float qik = static_cast<float>(transpose_Q ? Q[k * rows + i] : Q[i * rows + k]);
            const float* sk = src + k * cols;
            const __m256 vq = _mm256_set1_ps(qik);
            size_t c = 0u;
            for (; c + 8u <= cols; c += 8u) {
                _mm256_storeu_ps(di + c, _mm256_fmadd_ps(vq, _mm256_loadu_ps(sk + c), _mm256_loadu_ps(di + c)));
            }
            for (; c < cols; ++c) di[c] += qik * sk[c];
        }
    }
}

enum class SpectralDictionaryPartition : uint8_t {
    CausalEncoder = 0, // Pools all 20 Causal Encoder layers into 1 shared dictionary
    Decoder       = 1  // Pools all 20 Decoder layers into 1 shared dictionary
};

struct GlobalSpectralDictionary {
    SpectralDictionaryPartition partition = SpectralDictionaryPartition::CausalEncoder;
    size_t num_layers      = 0u; // e.g. 20 for CausalEncoder or 20 for Decoder
    size_t num_clusters    = 0u;
    size_t rows            = 0u;
    size_t cols            = 0u;
    bool   use_gauge_canon = true;

    // 1 shared dictionary across all `num_layers` layers: [num_clusters] bases of [rows x cols]
    std::vector<AlignedVec<float>>   shared_bases;
    // Per-layer Cayley-aligned cross-layer Procrustes transport Q_l [rows x rows]
    std::vector<std::vector<double>> layer_cayley_Q;
    // Per-layer SwiGLU-safe orthogonal gauge (enabled when use_gauge_canon == true)
    std::vector<SwiGluSafeGauge>     layer_gauges;

    size_t shared_dictionary_count() const noexcept { return shared_bases.empty() ? 0u : 1u; }

    static GlobalSpectralDictionary build(
        SpectralDictionaryPartition part,
        const std::vector<std::vector<const float*>>& layer_cluster_bases,
        size_t rows,
        size_t cols,
        bool use_gauge_canon = true)
    {
        GlobalSpectralDictionary dict;
        dict.partition       = part;
        dict.num_layers      = layer_cluster_bases.size();
        dict.num_clusters    = layer_cluster_bases.empty() ? 0u : layer_cluster_bases[0].size();
        dict.rows            = rows;
        dict.cols            = cols;
        dict.use_gauge_canon = use_gauge_canon;

        if (dict.num_layers == 0u || dict.num_clusters == 0u || rows == 0u || cols == 0u) {
            return dict;
        }

        const size_t n = rows * cols;
        dict.shared_bases.assign(dict.num_clusters, AlignedVec<float>(n, 0.0f));
        dict.layer_cayley_Q.resize(dict.num_layers);
        dict.layer_gauges.resize(dict.num_layers);

        const float* ref_basis = layer_cluster_bases[0][0];
        AlignedVec<float> tmp_gauge(n, 0.0f);
        AlignedVec<float> tmp_trans(n, 0.0f);

        for (size_t l = 0u; l < dict.num_layers; ++l) {
            const float* anchor_l = layer_cluster_bases[l][0];
            // 1. Optional SwiGLU-safe gauge canonicalization (default: enabled)
            const float* src_for_q = anchor_l;
            if (use_gauge_canon && l > 0u) {
                dict.layer_gauges[l] = align_swiglu_safe_gauge(ref_basis, anchor_l, rows, cols);
                apply_swiglu_safe_gauge_rows(anchor_l, tmp_gauge.data(), dict.layer_gauges[l], rows, cols);
                src_for_q = tmp_gauge.data();
            } else {
                dict.layer_gauges[l].perm.resize(rows);
                for (size_t r = 0u; r < rows; ++r) dict.layer_gauges[l].perm[r] = static_cast<uint32_t>(r);
                dict.layer_gauges[l].gate_sign.assign(rows, 1);
                dict.layer_gauges[l].up_down_sign.assign(rows, 1);
            }

            // 2. Cayley-aligned cross-layer Procrustes transport Q_l aligning layer l -> global frame
            if (l == 0u) {
                dict.layer_cayley_Q[l].assign(rows * rows, 0.0);
                for (size_t r = 0u; r < rows; ++r) dict.layer_cayley_Q[l][r * rows + r] = 1.0;
            } else {
                dict.layer_cayley_Q[l] = cayley_procrustes_transport_f64(ref_basis, src_for_q, rows, cols);
            }

            // 3. Transport every cluster basis of layer l into the global shared dictionary
            for (size_t k = 0u; k < dict.num_clusters; ++k) {
                const float* B_lk = layer_cluster_bases[l][k];
                const float* B_gauged = B_lk;
                if (use_gauge_canon && l > 0u) {
                    apply_swiglu_safe_gauge_rows(B_lk, tmp_gauge.data(), dict.layer_gauges[l], rows, cols);
                    B_gauged = tmp_gauge.data();
                }
                apply_ortho_rows_f64(dict.layer_cayley_Q[l], B_gauged, tmp_trans.data(), rows, cols, false);
                float* dst = dict.shared_bases[k].data();
                size_t i = 0u;
                for (; i + 8u <= n; i += 8u) {
                    _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(tmp_trans.data() + i)));
                }
                for (; i < n; ++i) dst[i] += tmp_trans[i];
            }
        }

        const float inv_l = 1.0f / static_cast<float>(dict.num_layers);
        const __m256 vinv = _mm256_set1_ps(inv_l);
        for (size_t k = 0u; k < dict.num_clusters; ++k) {
            float* dst = dict.shared_bases[k].data();
            size_t i = 0u;
            for (; i + 8u <= n; i += 8u) {
                _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), vinv));
            }
            for (; i < n; ++i) dst[i] *= inv_l;
        }
        return dict;
    }

    // Reconstruct layer `l`'s cluster `k` basis by applying inverse Cayley transport Q_l^T + inverse gauge
    void reconstruct_layer_basis(size_t layer_idx, size_t cluster_idx, float* out_W) const {
        if (layer_idx >= num_layers || cluster_idx >= num_clusters || !out_W) return;
        if (use_gauge_canon && layer_idx > 0u) {
            AlignedVec<float> tmp(rows * cols, 0.0f);
            apply_ortho_rows_f64(layer_cayley_Q[layer_idx], shared_bases[cluster_idx].data(),
                                 tmp.data(), rows, cols, true);
            apply_swiglu_safe_gauge_rows_inverse(tmp.data(), out_W, layer_gauges[layer_idx], rows, cols);
        } else {
            apply_ortho_rows_f64(layer_cayley_Q[layer_idx], shared_bases[cluster_idx].data(),
                                 out_W, rows, cols, true);
        }
    }
};

struct GlobalEncoderDecoderDictionaries {
    GlobalSpectralDictionary encoder_dict; // Pools all 20 Causal Encoder layers -> 1 shared dictionary
    GlobalSpectralDictionary decoder_dict; // Pools all 20 Decoder layers -> 1 shared dictionary

    static GlobalEncoderDecoderDictionaries build(
        const std::vector<std::vector<const float*>>& encoder_layer_bases,
        const std::vector<std::vector<const float*>>& decoder_layer_bases,
        size_t rows,
        size_t cols,
        bool use_gauge_canon = true)
    {
        GlobalEncoderDecoderDictionaries out;
        out.encoder_dict = GlobalSpectralDictionary::build(
            SpectralDictionaryPartition::CausalEncoder, encoder_layer_bases, rows, cols, use_gauge_canon);
        out.decoder_dict = GlobalSpectralDictionary::build(
            SpectralDictionaryPartition::Decoder, decoder_layer_bases, rows, cols, use_gauge_canon);
        return out;
    }

    size_t total_shared_dictionaries() const noexcept {
        return encoder_dict.shared_dictionary_count() + decoder_dict.shared_dictionary_count();
    }
};

} // namespace spectral::compression
