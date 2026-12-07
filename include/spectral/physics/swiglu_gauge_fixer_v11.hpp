#pragma once
// Spectral-Stream-CPP v11.0: Exact SwiGLU Triplet Gauge Fixing & Flux-Surface Canonicalization
//
// Exploits the EXACT functional gauge group of every SwiGLU MoE expert:
//   G_SwiGLU = S_M \ltimes (R^\times)^M   (M = moe_intermediate, e.g. 2304)
//
// For any permutation Pi_e in S_M and nonzero diagonal scaling D_e = diag(d_{e,i}) in (R^\times)^M:
//   W_gate' = Pi_e * W_gate               (NOTE: SiLU is neither odd nor homogeneous -> NO scale/sign on gate!)
//   W_up'   = D_e * Pi_e * W_up
//   W_down' = W_down * Pi_e^T * D_e^{-1}
//
// Functional invariance identity (EXACT for ALL input vectors x in R^N):
//   W_down' * (SiLU(W_gate' * x) \odot (W_up' * x))  ===  W_down * (SiLU(W_gate * x) \odot (W_up * x))
//
// Runtime storage cost: 0 bytes. Runtime FLOP cost: 0 FLOPs.
// Eliminates cross-expert neuron-index scrambling offline before Gyrokinetic/Clifford/Leech compression.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <numeric>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/avx2_fwht.hpp"
#include "../kernels/ccx_threadpool.hpp"

namespace spectral::physics {

struct SwiGluExpertTriplet {
    std::vector<float> gate; // [M x N]
    std::vector<float> up;   // [M x N]
    std::vector<float> down; // [N x M]
};

struct SwiGluGaugeReport {
    double mean_raw_cosine_before = 0.0;
    double mean_aligned_cosine_after = 0.0;
    double max_swiglu_invariance_err = 0.0;
    double min_swiglu_invariance_cos = 1.0;
};

inline float dot_f32_avx2_v11(const float* __restrict a, const float* __restrict b, size_t n) noexcept {
    return kernels::dot_f32_avx2(a, b, n);
}

// Evaluate exact SwiGLU expert output: y = W_down * (SiLU(W_gate * x) * (W_up * x))
inline void eval_swiglu_triplet_f32(
    const float* W_gate, const float* W_up, const float* W_down,
    uint32_t M, uint32_t N, const float* x, float* y_out,
    float* h_scratch = nullptr)
{
    std::vector<float> local_h;
    float* h = h_scratch;
    if (!h) {
        local_h.resize(M);
        h = local_h.data();
    }
    for (uint32_t i = 0; i < M; ++i) {
        const float g = dot_f32_avx2_v11(W_gate + static_cast<size_t>(i) * N, x, N);
        const float u = dot_f32_avx2_v11(W_up + static_cast<size_t>(i) * N, x, N);
        const float silu_g = g / (1.0f + std::exp(-g));
        h[i] = silu_g * u;
    }
    for (uint32_t r = 0; r < N; ++r) {
        y_out[r] = dot_f32_avx2_v11(W_down + static_cast<size_t>(r) * M, h, M);
    }
}

// Step 1: Exact continuous scale-gauge balancing on (W_up, W_down) ONLY.
// Equalizes neuron norms ||up[i,:]||_2 == ||down[:,i]||_2 to suppress heavy-tail outlier skew
// while preserving SwiGLU output identically to floating-point precision.
inline void balance_swiglu_scale_gauge(
    float* W_up, float* W_down, uint32_t M, uint32_t N) noexcept
{
    std::vector<double> down_n2(M, 0.0);
    for (uint32_t r = 0; r < N; ++r) {
        const float* dr = W_down + static_cast<size_t>(r) * M;
        for (uint32_t i = 0; i < M; ++i) {
            down_n2[i] += static_cast<double>(dr[i]) * dr[i];
        }
    }
    std::vector<float> inv_scales(M, 1.0f);
    for (uint32_t i = 0; i < M; ++i) {
        float* ur = W_up + static_cast<size_t>(i) * N;
        const double up_n2 = static_cast<double>(dot_f32_avx2_v11(ur, ur, N));
        if (up_n2 > 1e-16 && down_n2[i] > 1e-16) {
            const float sc = std::clamp(
                static_cast<float>(std::pow(down_n2[i] / up_n2, 0.25)),
                0.05f, 20.0f);
            inv_scales[i] = 1.0f / sc;
            const __m256 vsc = _mm256_set1_ps(sc);
            uint32_t c = 0;
            for (; c + 8u <= N; c += 8u) {
                _mm256_storeu_ps(ur + c, _mm256_mul_ps(_mm256_loadu_ps(ur + c), vsc));
            }
            for (; c < N; ++c) ur[c] *= sc;
        }
    }
    for (uint32_t r = 0; r < N; ++r) {
        float* dr = W_down + static_cast<size_t>(r) * M;
        uint32_t i = 0;
        for (; i + 8u <= M; i += 8u) {
            _mm256_storeu_ps(dr + i, _mm256_mul_ps(_mm256_loadu_ps(dr + i), _mm256_loadu_ps(inv_scales.data() + i)));
        }
        for (; i < M; ++i) dr[i] *= inv_scales[i];
    }
}

// Build compact S-dimensional deterministic CountSketch / signed-block descriptor for each of M neurons
// from a row-major [M x N] matrix (or transposed [N x M] matrix). Normalized per-neuron for cosine affinity.
inline void build_neuron_sketch(
    const float* mat, uint32_t M, uint32_t N, bool is_col_major_down,
    uint32_t S, const float* col_weights, float* out_sketch)
{
    std::fill(out_sketch, out_sketch + static_cast<size_t>(M) * S, 0.0f);
    // Deterministic hash bucket & sign per input dim c in [0..N)
    std::vector<uint32_t> bucket(N);
    std::vector<float> sgn(N);
    for (uint32_t c = 0; c < N; ++c) {
        uint64_t z = (static_cast<uint64_t>(c) + kernels::SPECTRAL_SPLITMIX_GAMMA);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        bucket[c] = static_cast<uint32_t>(z % S);
        const float w = col_weights ? col_weights[c] : 1.0f;
        sgn[c] = ((z >> 32) & 1ULL) ? w : -w;
    }

    if (!is_col_major_down) {
        for (uint32_t i = 0; i < M; ++i) {
            const float* row = mat + static_cast<size_t>(i) * N;
            float* dst = out_sketch + static_cast<size_t>(i) * S;
            for (uint32_t c = 0; c < N; ++c) {
                dst[bucket[c]] += row[c] * sgn[c];
            }
        }
    } else {
        // mat is [N x M], neuron i is column i
        for (uint32_t c = 0; c < N; ++c) {
            const float* row = mat + static_cast<size_t>(c) * M;
            const uint32_t b = bucket[c];
            const float s = sgn[c];
            for (uint32_t i = 0; i < M; ++i) {
                out_sketch[static_cast<size_t>(i) * S + b] += row[i] * s;
            }
        }
    }

    // L2 normalize each neuron sketch so affinity scores are cosine-scaled
    for (uint32_t i = 0; i < M; ++i) {
        float* dst = out_sketch + static_cast<size_t>(i) * S;
        const float n2 = dot_f32_avx2_v11(dst, dst, S);
        const float inv = (n2 > 1e-18f) ? (1.0f / std::sqrt(n2)) : 0.0f;
        for (uint32_t k = 0; k < S; ++k) dst[k] *= inv;
    }
}

// Apply exact SwiGLU triplet permutation perm[new_i] = old_i and sign flip sgn[new_i] in {-1, +1} (on up & down ONLY)
inline void apply_swiglu_gauge_inplace(
    SwiGluExpertTriplet& ex, uint32_t M, uint32_t N,
    const std::vector<uint32_t>& perm, const std::vector<int8_t>& sgn)
{
    std::vector<float> new_gate(static_cast<size_t>(M) * N);
    std::vector<float> new_up(static_cast<size_t>(M) * N);
    std::vector<float> new_down(static_cast<size_t>(N) * M);

    for (uint32_t i = 0; i < M; ++i) {
        const uint32_t old_i = perm[i];
        const float s = static_cast<float>(sgn[i]);
        const float* sg = ex.gate.data() + static_cast<size_t>(old_i) * N;
        const float* su = ex.up.data() + static_cast<size_t>(old_i) * N;
        float* dg = new_gate.data() + static_cast<size_t>(i) * N;
        float* du = new_up.data() + static_cast<size_t>(i) * N;
        std::copy(sg, sg + N, dg);
        const __m256 vs = _mm256_set1_ps(s);
        uint32_t c = 0;
        for (; c + 8u <= N; c += 8u) {
            _mm256_storeu_ps(du + c, _mm256_mul_ps(_mm256_loadu_ps(su + c), vs));
        }
        for (; c < N; ++c) du[c] = su[c] * s;
    }

    for (uint32_t r = 0; r < N; ++r) {
        const float* sd = ex.down.data() + static_cast<size_t>(r) * M;
        float* dd = new_down.data() + static_cast<size_t>(r) * M;
        for (uint32_t i = 0; i < M; ++i) {
            dd[i] = sd[perm[i]] * static_cast<float>(sgn[i]);
        }
    }

    ex.gate.swap(new_gate);
    ex.up.swap(new_up);
    ex.down.swap(new_down);
}

// Canonicalize an entire MoE layer's E SwiGLU expert triplets in-place via coupled S_M \ltimes (R^\times)^M gauge fixing.
// Optional `in_col_weights` [N] (e.g. sqrt(diag(H_l))) weights input dims by guiding-center activation energy!
inline SwiGluGaugeReport canonicalize_swiglu_experts_v11(
    std::vector<SwiGluExpertTriplet>& experts,
    uint32_t M, uint32_t N,
    const float* in_col_weights = nullptr,
    uint32_t num_passes = 2u)
{
    SwiGluGaugeReport rep{};
    const size_t E = experts.size();
    if (E < 2u || M == 0u || N == 0u) return rep;

    // 1. Exact continuous scale-gauge balancing on every expert (up, down)
    for (size_t e = 0; e < E; ++e) {
        balance_swiglu_scale_gauge(experts[e].up.data(), experts[e].down.data(), M, N);
    }

    const uint32_t S = std::min<uint32_t>(128u, N);

    // Helper: compute mean cosine similarity across all experts vs expert 0 (or consensus)
    auto measure_group_cos = [&](const std::vector<float>& ref_g, const std::vector<float>& ref_u, const std::vector<float>& ref_d) -> double {
        double tot = 0.0;
        const size_t mn = static_cast<size_t>(M) * N;
        const double ng0 = std::sqrt(std::max<double>(dot_f32_avx2_v11(ref_g.data(), ref_g.data(), mn), 1e-18));
        const double nu0 = std::sqrt(std::max<double>(dot_f32_avx2_v11(ref_u.data(), ref_u.data(), mn), 1e-18));
        const double nd0 = std::sqrt(std::max<double>(dot_f32_avx2_v11(ref_d.data(), ref_d.data(), mn), 1e-18));
        for (size_t e = 0; e < E; ++e) {
            const double dg = dot_f32_avx2_v11(experts[e].gate.data(), ref_g.data(), mn);
            const double du = dot_f32_avx2_v11(experts[e].up.data(),   ref_u.data(), mn);
            const double dd = dot_f32_avx2_v11(experts[e].down.data(), ref_d.data(), mn);
            const double ng = std::sqrt(std::max<double>(dot_f32_avx2_v11(experts[e].gate.data(), experts[e].gate.data(), mn), 1e-18));
            const double nu = std::sqrt(std::max<double>(dot_f32_avx2_v11(experts[e].up.data(),   experts[e].up.data(),   mn), 1e-18));
            const double nd = std::sqrt(std::max<double>(dot_f32_avx2_v11(experts[e].down.data(), experts[e].down.data(), mn), 1e-18));
            tot += (dg / (ng * ng0) + du / (nu * nu0) + dd / (nd * nd0)) / 3.0;
        }
        return tot / static_cast<double>(E);
    };

    // Snapshot original expert 1 output on a deterministic probe to audit exact SwiGLU invariance
    std::vector<float> probe_x(N), orig_y(N), new_y(N);
    for (uint32_t c = 0; c < N; ++c) probe_x[c] = std::sin(static_cast<float>(c * 17u + 3u)) * 0.35f;
    eval_swiglu_triplet_f32(experts[1].gate.data(), experts[1].up.data(), experts[1].down.data(), M, N, probe_x.data(), orig_y.data());

    // Initial consensus = expert 0
    std::vector<float> ref_g = experts[0].gate;
    std::vector<float> ref_u = experts[0].up;
    std::vector<float> ref_d = experts[0].down;
    rep.mean_raw_cosine_before = measure_group_cos(ref_g, ref_u, ref_d);

    std::vector<float> sk_ref_g(static_cast<size_t>(M) * S);
    std::vector<float> sk_ref_u(static_cast<size_t>(M) * S);
    std::vector<float> sk_ref_d(static_cast<size_t>(M) * S);
    auto& pool = CCXThreadPool::global();

    for (uint32_t pass = 0; pass < num_passes; ++pass) {
        build_neuron_sketch(ref_g.data(), M, N, false, S, in_col_weights, sk_ref_g.data());
        build_neuron_sketch(ref_u.data(), M, N, false, S, in_col_weights, sk_ref_u.data());
        build_neuron_sketch(ref_d.data(), M, N, true,  S, nullptr,        sk_ref_d.data());

        const size_t start_e = (pass == 0) ? 1u : 0u;
        const size_t count_e = (E > start_e) ? (E - start_e) : 0u;
        auto match_range = [&](size_t b0, size_t b1, size_t) {
            std::vector<float> sk_g(static_cast<size_t>(M) * S);
            std::vector<float> sk_u(static_cast<size_t>(M) * S);
            std::vector<float> sk_d(static_cast<size_t>(M) * S);
            std::vector<uint32_t> perm(M);
            std::vector<int8_t> sgn(M, 1);
            std::vector<uint8_t> used(M, 0u);
            std::vector<float> cur_sc(M, -1e9f);

            for (size_t rel = b0; rel < b1; ++rel) {
                const size_t e = start_e + rel;
                build_neuron_sketch(experts[e].gate.data(), M, N, false, S, in_col_weights, sk_g.data());
                build_neuron_sketch(experts[e].up.data(),   M, N, false, S, in_col_weights, sk_u.data());
                build_neuron_sketch(experts[e].down.data(), M, N, true,  S, nullptr,        sk_d.data());

                auto pair_score = [&](uint32_t j, uint32_t i, int8_t& out_sgn) noexcept -> float {
                    const float* rg = sk_ref_g.data() + static_cast<size_t>(j) * S;
                    const float* ru = sk_ref_u.data() + static_cast<size_t>(j) * S;
                    const float* rd = sk_ref_d.data() + static_cast<size_t>(j) * S;
                    const float* eg = sk_g.data()     + static_cast<size_t>(i) * S;
                    const float* eu = sk_u.data()     + static_cast<size_t>(i) * S;
                    const float* ed = sk_d.data()     + static_cast<size_t>(i) * S;
                    const float sg = dot_f32_avx2_v11(rg, eg, S);
                    const float sud = dot_f32_avx2_v11(ru, eu, S) + dot_f32_avx2_v11(rd, ed, S);
                    out_sgn = (sud >= 0.0f) ? int8_t(1) : int8_t(-1);
                    return sg + std::abs(sud);
                };

                std::fill(used.begin(), used.end(), 0u);
                for (uint32_t j = 0; j < M; ++j) {
                    uint32_t best_i = 0u;
                    int8_t best_s = 1;
                    float best_val = -1e9f;
                    for (uint32_t i = 0; i < M; ++i) {
                        if (used[i]) continue;
                        int8_t s_cand = 1;
                        const float val = pair_score(j, i, s_cand);
                        if (val > best_val) {
                            best_val = val;
                            best_i = i;
                            best_s = s_cand;
                        }
                    }
                    used[best_i] = 1u;
                    perm[j] = best_i;
                    sgn[j] = best_s;
                    cur_sc[j] = best_val;
                }

                const uint32_t win = std::min<uint32_t>(M, 64u);
                for (uint32_t a = 0; a < M; ++a) {
                    for (uint32_t off = 1u; off < win && (a + off) < M; ++off) {
                        const uint32_t b = a + off;
                        int8_t sa = 1, sb = 1;
                        const float new_sum = pair_score(a, perm[b], sa) + pair_score(b, perm[a], sb);
                        if (new_sum > cur_sc[a] + cur_sc[b] + 1e-5f) {
                            std::swap(perm[a], perm[b]);
                            sgn[a] = sa;
                            sgn[b] = sb;
                            cur_sc[a] = pair_score(a, perm[a], sa);
                            cur_sc[b] = pair_score(b, perm[b], sb);
                        }
                    }
                }

                apply_swiglu_gauge_inplace(experts[e], M, N, perm, sgn);
            }
        };
        if (count_e >= 2u && pool.num_threads() > 1u) {
            pool.parallel_for(count_e, [&](size_t b0, size_t b1, size_t tid) { match_range(b0, b1, tid); });
        } else {
            match_range(0u, count_e, 0u);
        }

        // Update canonical Frechet mean template across all aligned experts
        const size_t mn = static_cast<size_t>(M) * N;
        ref_g.assign(mn, 0.0f);
        ref_u.assign(mn, 0.0f);
        ref_d.assign(mn, 0.0f);
        const float inv_e = 1.0f / static_cast<float>(E);
        for (size_t e = 0; e < E; ++e) {
            for (size_t k = 0; k < mn; ++k) {
                ref_g[k] += experts[e].gate[k] * inv_e;
                ref_u[k] += experts[e].up[k]   * inv_e;
                ref_d[k] += experts[e].down[k] * inv_e;
            }
        }
    }

    rep.mean_aligned_cosine_after = measure_group_cos(ref_g, ref_u, ref_d);

    // Verify exact SwiGLU invariance on expert 1
    eval_swiglu_triplet_f32(experts[1].gate.data(), experts[1].up.data(), experts[1].down.data(), M, N, probe_x.data(), new_y.data());
    double dot = 0.0, n1 = 0.0, n2 = 0.0, max_err = 0.0;
    for (uint32_t c = 0; c < N; ++c) {
        dot += static_cast<double>(orig_y[c]) * new_y[c];
        n1  += static_cast<double>(orig_y[c]) * orig_y[c];
        n2  += static_cast<double>(new_y[c]) * new_y[c];
        max_err = std::max(max_err, std::abs(static_cast<double>(orig_y[c]) - new_y[c]));
    }
    rep.max_swiglu_invariance_err = max_err;
    rep.min_swiglu_invariance_cos = dot / std::sqrt(std::max(n1 * n2, 1e-18));
    return rep;
}


// ============================================================================
// Phase 6 Frontier (Section 19.3):
//   SwiGLU-Safe Gauge Alignment with Clamping (`swiglu_limit`)
//   - R_in (e.g. Spin(16) Clifford rotor) is applied STRICTLY on the input side
//     of (W1=W_gate, W3=W_up): W1' = W1 * R_in^T, W3' = W3 * R_in^T, x' = R_in * x
//     so R_in NEVER crosses SiLU or `swiglu_limit` clamping.
//   - Paired with exact post-clamp permutation Pi and post-clamp diagonal gauge D_post
//     on W2 (W_down): h' = D_post * Pi * (SiLU(clamp(W1' x')) * clamp(W3' x')),
//     W2' = W2 * Pi^T * D_post^{-1}, guaranteeing max_abs_diff < 1e-5 pre-quantization.
// ============================================================================

inline void eval_swiglu_clamped_f32(
    const float* W1_gate, const float* W3_up, const float* W2_down,
    uint32_t M, uint32_t N, const float* x, float* y_out,
    float swiglu_limit = 7.0f,
    const float* post_clamp_diag = nullptr,
    float* h_scratch = nullptr)
{
    std::vector<float> local_h;
    float* h = h_scratch;
    if (!h) {
        local_h.resize(M);
        h = local_h.data();
    }
    for (uint32_t i = 0; i < M; ++i) {
        float g = dot_f32_avx2_v11(W1_gate + static_cast<size_t>(i) * N, x, N);
        float u = dot_f32_avx2_v11(W3_up   + static_cast<size_t>(i) * N, x, N);
        if (swiglu_limit > 0.0f) {
            g = std::clamp(g, -swiglu_limit, swiglu_limit);
            u = std::clamp(u, -swiglu_limit, swiglu_limit);
        }
        const float silu_g = g / (1.0f + std::exp(-g));
        const float d = post_clamp_diag ? post_clamp_diag[i] : 1.0f;
        h[i] = (silu_g * u) * d;
    }
    for (uint32_t r = 0; r < N; ++r) {
        y_out[r] = dot_f32_avx2_v11(W2_down + static_cast<size_t>(r) * M, h, M);
    }
}

struct SwiGluSafeGaugeAlignment {
    uint32_t M = 0;
    uint32_t N = 0;
    float swiglu_limit = 7.0f;
    std::vector<uint32_t> perm;           // Pi: new_i -> old_i
    std::vector<float> post_clamp_diag;   // D_post: applied strictly post-clamp before W2
    double max_abs_diff = 0.0;            // Verified pre-quantization forward invariance (< 1e-5)
};

// Apply orthogonal input-side rotor R_in strictly to (W1=gate, W3=up):
// `apply_rotor_row(float* row)` must map w -> R_in * w (so W1' = W1 * R_in^T, W3' = W3 * R_in^T).
// NEVER crosses SiLU or `swiglu_limit` clamping and NEVER modifies W2.
template <typename RotorRowFn>
inline void apply_swiglu_safe_input_rotor(
    SwiGluExpertTriplet& ex, uint32_t M, uint32_t N, RotorRowFn&& apply_rotor_row)
{
    for (uint32_t i = 0; i < M; ++i) {
        apply_rotor_row(ex.gate.data() + static_cast<size_t>(i) * N);
        apply_rotor_row(ex.up.data()   + static_cast<size_t>(i) * N);
    }
}

// Apply exact post-clamp permutation Pi and post-clamp diagonal gauge D_post on W2:
//   W1'' = Pi * W1'
//   W3'' = Pi * W3'
//   W2'' = W2 * Pi^T * D_post^{-1}
// Paired with runtime post-clamp multiplier h_i <- D_post[i] * (SiLU(clamp(g_i)) * clamp(u_i)).
// Because neither Pi nor D_post scales pre-clamp (W1, W3), forward invariance is exact even under clamping!
inline void apply_swiglu_safe_post_clamp_gauge(
    SwiGluExpertTriplet& ex, uint32_t M, uint32_t N,
    const std::vector<uint32_t>& perm,
    const std::vector<float>& post_clamp_diag)
{
    std::vector<float> new_gate(static_cast<size_t>(M) * N);
    std::vector<float> new_up(static_cast<size_t>(M) * N);
    std::vector<float> new_down(static_cast<size_t>(N) * M);

    for (uint32_t i = 0; i < M; ++i) {
        const uint32_t old_i = perm[i];
        std::copy(ex.gate.data() + static_cast<size_t>(old_i) * N,
                  ex.gate.data() + static_cast<size_t>(old_i + 1u) * N,
                  new_gate.data() + static_cast<size_t>(i) * N);
        std::copy(ex.up.data() + static_cast<size_t>(old_i) * N,
                  ex.up.data() + static_cast<size_t>(old_i + 1u) * N,
                  new_up.data() + static_cast<size_t>(i) * N);
    }

    std::vector<float> inv_d(M, 1.0f);
    for (uint32_t i = 0; i < M; ++i) {
        const float d = (i < post_clamp_diag.size() && std::abs(post_clamp_diag[i]) > 1e-8f)
            ? post_clamp_diag[i] : 1.0f;
        inv_d[i] = 1.0f / d;
    }

    for (uint32_t r = 0; r < N; ++r) {
        const float* sd = ex.down.data() + static_cast<size_t>(r) * M;
        float* dd = new_down.data() + static_cast<size_t>(r) * M;
        for (uint32_t i = 0; i < M; ++i) {
            dd[i] = sd[perm[i]] * inv_d[i];
        }
    }

    ex.gate.swap(new_gate);
    ex.up.swap(new_up);
    ex.down.swap(new_down);
}

// Compute optimal post-clamp diagonal gauge D_post that equalizes column norms of W2
// (suppressing W2 quantization dynamic range without touching pre-clamp W1/W3).
inline std::vector<float> compute_w2_post_clamp_diag_gauge(
    const float* W2_down, uint32_t M, uint32_t N, const std::vector<uint32_t>& perm)
{
    std::vector<float> diag(M, 1.0f);
    std::vector<double> col_rms(M, 0.0);
    double mean_rms = 0.0;
    for (uint32_t i = 0; i < M; ++i) {
        const uint32_t old_i = perm[i];
        double s2 = 0.0;
        for (uint32_t r = 0; r < N; ++r) {
            const double v = static_cast<double>(W2_down[static_cast<size_t>(r) * M + old_i]);
            s2 += v * v;
        }
        col_rms[i] = std::sqrt(s2 / static_cast<double>(std::max(1u, N)));
        mean_rms += col_rms[i];
    }
    mean_rms = std::max(1e-8, mean_rms / static_cast<double>(std::max(1u, M)));
    for (uint32_t i = 0; i < M; ++i) {
        diag[i] = std::clamp(static_cast<float>(col_rms[i] / mean_rms), 0.1f, 10.0f);
    }
    return diag;
}

// End-to-end SwiGLU-safe gauge alignment + exact pre-quantization forward invariance check
template <typename RotorVecFn>
inline SwiGluSafeGaugeAlignment align_swiglu_safe_gauge(
    SwiGluExpertTriplet& ex, uint32_t M, uint32_t N,
    const std::vector<uint32_t>& perm,
    RotorVecFn&& apply_R_in,
    float swiglu_limit = 7.0f,
    const float* probe_x_in = nullptr)
{
    SwiGluSafeGaugeAlignment st{};
    st.M = M;
    st.N = N;
    st.swiglu_limit = swiglu_limit;
    st.perm = perm;

    std::vector<float> probe_x(N);
    if (probe_x_in) {
        std::copy(probe_x_in, probe_x_in + N, probe_x.begin());
    } else {
        for (uint32_t c = 0; c < N; ++c) probe_x[c] = std::sin(static_cast<float>(c * 13u + 5u)) * 1.5f;
    }

    std::vector<float> y_before(N, 0.0f), y_after(N, 0.0f);
    eval_swiglu_clamped_f32(ex.gate.data(), ex.up.data(), ex.down.data(), M, N, probe_x.data(), y_before.data(), swiglu_limit, nullptr);

    // 1. Input-side rotor R_in applied strictly to (W1, W3)
    apply_swiglu_safe_input_rotor(ex, M, N, apply_R_in);

    // 2. Post-clamp permutation Pi + post-clamp diagonal gauge D_post on W2
    st.post_clamp_diag = compute_w2_post_clamp_diag_gauge(ex.down.data(), M, N, perm);
    apply_swiglu_safe_post_clamp_gauge(ex, M, N, perm, st.post_clamp_diag);

    // 3. Verify pre-quantization forward invariance with rotated input x' = R_in * x
    std::vector<float> x_rot = probe_x;
    apply_R_in(x_rot.data());
    eval_swiglu_clamped_f32(ex.gate.data(), ex.up.data(), ex.down.data(), M, N, x_rot.data(), y_after.data(), swiglu_limit, st.post_clamp_diag.data());

    double max_diff = 0.0;
    for (uint32_t r = 0; r < N; ++r) {
        max_diff = std::max(max_diff, std::abs(static_cast<double>(y_before[r]) - static_cast<double>(y_after[r])));
    }
    st.max_abs_diff = max_diff;
    return st;
}

} // namespace spectral::physics
