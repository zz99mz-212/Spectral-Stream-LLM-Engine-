#pragma once
// Spectral-Stream-CPP v15.0 — Cross-Depth Symplectic Floquet Backbone Templates ("FLOQ")
//
// Breaks single-layer reverse water-filling honestly across middle Transformer layers (L4..L_{N-4}):
//   - Stores a high-precision shared Floquet operator template T_p [M x N] (period-p across depth)
//   - Encodes each member layer l as an exact orthogonal 2x2 Cayley-Symplectic phase kick
//     R(theta_l) = (I - S_l)(I + S_l)^{-1} (exact cos/sin Givens blocks, preserving spectral norm!)
//     plus a compact quantized rank-r LoRA innovation delta A_l * B_l^T (~1.2 MB/layer at D=5120!).
//
// Zero dynamic heap allocations on hot decode (`gemv_layer_avx2`), fail-closed CRC32C on `deserialize()`.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "spectral/kernels/ccx_threadpool.hpp"
#include "../ops/spectral_linear_op.hpp"

namespace spectral::physics {

namespace floquet_detail {

inline void floq_axpy_avx2(float* __restrict dst, const float* __restrict src, float alpha, uint32_t n) noexcept {
    uint32_t c = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 va = _mm256_set1_ps(alpha);
    for (; c + 16u <= n; c += 16u) {
        const __m256 d0 = _mm256_loadu_ps(dst + c);
        const __m256 d1 = _mm256_loadu_ps(dst + c + 8u);
        const __m256 s0 = _mm256_loadu_ps(src + c);
        const __m256 s1 = _mm256_loadu_ps(src + c + 8u);
        _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(va, s0, d0));
        _mm256_storeu_ps(dst + c + 8u, _mm256_fmadd_ps(va, s1, d1));
    }
    for (; c + 8u <= n; c += 8u) {
        const __m256 d0 = _mm256_loadu_ps(dst + c);
        const __m256 s0 = _mm256_loadu_ps(src + c);
        _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(va, s0, d0));
    }
#endif
    for (; c < n; ++c) dst[c] += alpha * src[c];
}

inline void floq_scale_avx2(float* __restrict dst, float alpha, uint32_t n) noexcept {
    uint32_t c = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 va = _mm256_set1_ps(alpha);
    for (; c + 16u <= n; c += 16u) {
        const __m256 d0 = _mm256_loadu_ps(dst + c);
        const __m256 d1 = _mm256_loadu_ps(dst + c + 8u);
        _mm256_storeu_ps(dst + c, _mm256_mul_ps(d0, va));
        _mm256_storeu_ps(dst + c + 8u, _mm256_mul_ps(d1, va));
    }
    for (; c + 8u <= n; c += 8u) {
        const __m256 d0 = _mm256_loadu_ps(dst + c);
        _mm256_storeu_ps(dst + c, _mm256_mul_ps(d0, va));
    }
#endif
    for (; c < n; ++c) dst[c] *= alpha;
}

} // namespace floquet_detail

struct SymplecticFloquetLayerDelta {
    uint16_t             layer_idx   = 0u;
    uint16_t             template_id = 0u;
    uint16_t             lora_rank   = 0u;
    uint16_t             kick_pairs  = 0u; // number of 2x2 Cayley-Givens phase angles
    std::vector<int16_t> kick_angles_q15;  // theta_k in [-pi, pi] quantized to Q15
    std::vector<int8_t>  A_i8;             // [M x lora_rank]
    std::vector<int8_t>  B_i8;             // [lora_rank x N]
    uint16_t             scale_A_f16 = 0u;
    uint16_t             scale_B_f16 = 0u;
};

class SymplecticFloquetBank {
public:
    static constexpr char kMagic[4] = {'F', 'L', 'O', 'Q'};

    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint16_t num_templates = 0u;
    std::vector<ops::QawLinearOp>            templates;
    std::vector<SymplecticFloquetLayerDelta> layers;

    bool valid() const noexcept {
        return rows > 0u && cols > 0u && !templates.empty() && templates.size() == num_templates;
    }

    // Apply orthogonal 2x2 Cayley-Symplectic phase kick in-place on vector v[0..dim-1]
    static inline void apply_cayley_phase_kick(
        float* v, uint32_t dim, const int16_t* angles_q15, uint16_t n_pairs, bool inverse = false) noexcept
    {
        if (!v || !angles_q15 || n_pairs == 0u) return;
        constexpr float kPiOver32767 = 3.14159265358979323846f / 32767.0f;
        const uint32_t pairs = std::min<uint32_t>(n_pairs, dim / 2u);
        for (uint32_t p = 0u; p < pairs; ++p) {
            const float th = static_cast<float>(angles_q15[p]) * kPiOver32767 * (inverse ? -1.0f : 1.0f);
            const float c = std::cos(th);
            const float s = std::sin(th);
            const float a = v[2u * p];
            const float b = v[2u * p + 1u];
            v[2u * p]      = c * a - s * b;
            v[2u * p + 1u] = s * a + c * b;
        }
    }

    static SymplecticFloquetBank fit(
        const std::vector<const float*>& layer_weights,
        uint32_t M,
        uint32_t N,
        uint16_t period_templates,
        uint16_t lora_rank,
        const float* X_calib,
        uint32_t T_calib,
        size_t total_budget_bytes)
    {
        SymplecticFloquetBank bank{};
        const uint32_t L = static_cast<uint32_t>(layer_weights.size());
        if (L == 0u || M == 0u || N == 0u) return bank;
        bank.rows = M;
        bank.cols = N;
        bank.num_templates = static_cast<uint16_t>(std::clamp<uint32_t>(period_templates, 1u, L));
        bank.templates.resize(bank.num_templates);
        bank.layers.resize(L);

        const uint16_t eff_r = static_cast<uint16_t>(std::min<uint32_t>(lora_rank, std::min(M, N)));
        const size_t per_delta_est = static_cast<size_t>(eff_r) * (M + N) + 64u;
        const size_t deltas_total  = static_cast<size_t>(L) * per_delta_est;
        const size_t tpl_budget_each = std::max<size_t>(
            1024u,
            (total_budget_bytes > deltas_total ? (total_budget_bytes - deltas_total) : total_budget_bytes / 2u)
            / bank.num_templates);

        // 1. Fit each Floquet period template T_p as the centroid of its assigned depth orbit
        std::vector<std::vector<float>> tpl_recon(bank.num_templates);
        for (uint16_t p = 0u; p < bank.num_templates; ++p) {
            std::vector<float> avg(static_cast<size_t>(M) * N, 0.0f);
            uint32_t cnt = 0u;
            for (uint32_t l = p; l < L; l += bank.num_templates) {
                if (!layer_weights[l]) continue;
                for (size_t i = 0u; i < avg.size(); ++i) avg[i] += layer_weights[l][i];
                ++cnt;
            }
            if (cnt > 0u) {
                const float inv_c = 1.0f / static_cast<float>(cnt);
                for (float& v : avg) v *= inv_c;
            }
            ops::QawFitConfig qcfg{};
            qcfg.fast_mode = true;
            bank.templates[p] = ops::QawLinearOp::fit(avg.data(), M, N, X_calib, T_calib, tpl_budget_each, qcfg);
            tpl_recon[p] = bank.templates[p].dequantize_matrix();
        }

        // 2. For each layer l, solve optimal 2x2 Cayley-Symplectic phase kick + quantized rank-r innovation
        const uint16_t n_pairs = static_cast<uint16_t>(std::min<uint32_t>(M / 2u, 64u));
        for (uint32_t l = 0u; l < L; ++l) {
            auto& dl = bank.layers[l];
            dl.layer_idx   = static_cast<uint16_t>(l);
            dl.template_id = static_cast<uint16_t>(l % bank.num_templates);
            dl.lora_rank   = eff_r;
            dl.kick_pairs  = n_pairs;
            dl.kick_angles_q15.assign(n_pairs, 0);

            const float* W = layer_weights[l];
            const std::vector<float>& T = tpl_recon[dl.template_id];
            if (!W || T.size() != static_cast<size_t>(M) * N) continue;

            // Closed-form Procrustes 2x2 Givens angle per output row pair (2p, 2p+1):
            // maximizes <R(theta_p) T_{2p,2p+1}, W_{2p,2p+1}>_F -> theta_p = atan2(s_xy, c_xx)
            std::vector<float> R_mat(static_cast<size_t>(M) * N, 0.0f);
            for (uint32_t p = 0u; p < n_pairs; ++p) {
                const float* t0 = T.data() + static_cast<size_t>(2u * p) * N;
                const float* t1 = T.data() + static_cast<size_t>(2u * p + 1u) * N;
                const float* w0 = W + static_cast<size_t>(2u * p) * N;
                const float* w1 = W + static_cast<size_t>(2u * p + 1u) * N;
                const double c_xx = static_cast<double>(simd::dot_f32_avx2(t0, w0, N)) +
                                    static_cast<double>(simd::dot_f32_avx2(t1, w1, N));
                const double s_xy = static_cast<double>(simd::dot_f32_avx2(t0, w1, N)) -
                                    static_cast<double>(simd::dot_f32_avx2(t1, w0, N));
                const double th = std::atan2(s_xy, c_xx);
                const int q15 = std::clamp(static_cast<int>(std::lround(th * (32767.0 / 3.14159265358979323846))), -32767, 32767);
                dl.kick_angles_q15[p] = static_cast<int16_t>(q15);
                const float th_q = static_cast<float>(q15) * (3.14159265358979323846f / 32767.0f);
                const float cs = std::cos(th_q);
                const float sn = std::sin(th_q);
                float* r0 = R_mat.data() + static_cast<size_t>(2u * p) * N;
                float* r1 = R_mat.data() + static_cast<size_t>(2u * p + 1u) * N;
                uint32_t c = 0u;
#if defined(__AVX2__) && defined(__FMA__)
                const __m256 vcs = _mm256_set1_ps(cs);
                const __m256 vsn = _mm256_set1_ps(sn);
                for (; c + 8u <= N; c += 8u) {
                    const __m256 vt0 = _mm256_loadu_ps(t0 + c);
                    const __m256 vt1 = _mm256_loadu_ps(t1 + c);
                    const __m256 vw0 = _mm256_loadu_ps(w0 + c);
                    const __m256 vw1 = _mm256_loadu_ps(w1 + c);
                    const __m256 rot0 = _mm256_fmsub_ps(vcs, vt0, _mm256_mul_ps(vsn, vt1));
                    const __m256 rot1 = _mm256_fmadd_ps(vsn, vt0, _mm256_mul_ps(vcs, vt1));
                    _mm256_storeu_ps(r0 + c, _mm256_sub_ps(vw0, rot0));
                    _mm256_storeu_ps(r1 + c, _mm256_sub_ps(vw1, rot1));
                }
#endif
                for (; c < N; ++c) {
                    r0[c] = w0[c] - (cs * t0[c] - sn * t1[c]);
                    r1[c] = w1[c] - (sn * t0[c] + cs * t1[c]);
                }
            }
            for (uint32_t r = 2u * n_pairs; r < M; ++r) {
                const float* tr = T.data() + static_cast<size_t>(r) * N;
                const float* wr = W + static_cast<size_t>(r) * N;
                float* rr = R_mat.data() + static_cast<size_t>(r) * N;
                uint32_t c = 0u;
#if defined(__AVX2__) && defined(__FMA__)
                for (; c + 8u <= N; c += 8u) {
                    const __m256 vwr = _mm256_loadu_ps(wr + c);
                    const __m256 vtr = _mm256_loadu_ps(tr + c);
                    _mm256_storeu_ps(rr + c, _mm256_sub_ps(vwr, vtr));
                }
#endif
                for (; c < N; ++c) rr[c] = wr[c] - tr[c];
            }

            // Rank-eff_r innovation delta via fast randomized subspace iteration + int8 quantization
            if (eff_r > 0u) {
                std::vector<float> A(static_cast<size_t>(M) * eff_r, 0.0f);
                std::vector<float> B(static_cast<size_t>(eff_r) * N, 0.0f);
                uint64_t st = 0x464C4F5100000001ULL ^ static_cast<uint64_t>(l * 0x9E3779B97F4A7C15ULL);
                // Initialize B with random Gaussian rows, do 3 power iterations of alternating least squares
                for (float& v : B) {
                    const uint64_t rv = simd::splitmix64_next(st);
                    v = (static_cast<int64_t>(rv >> 11) * (1.0f / static_cast<float>(1ULL << 52))) - 1.0f;
                }
                for (int it = 0; it < 3; ++it) {
                    // Orthonormalize B rows
                    for (uint16_t k = 0u; k < eff_r; ++k) {
                        float* bk = B.data() + static_cast<size_t>(k) * N;
                        for (uint16_t j = 0u; j < k; ++j) {
                            const float* bj = B.data() + static_cast<size_t>(j) * N;
                            const float d = simd::dot_f32_avx2(bk, bj, N);
                            floquet_detail::floq_axpy_avx2(bk, bj, -d, N);
                        }
                        const float nrm = std::sqrt(std::max(1e-18f, simd::dot_f32_avx2(bk, bk, N)));
                        floquet_detail::floq_scale_avx2(bk, 1.0f / nrm, N);
                    }
                    // A = R_mat * B^T
                    if (M >= 128u && kernels::CCXThreadPool::global().num_threads() > 1u) {
                        kernels::CCXThreadPool::global().parallel_for(
                            static_cast<size_t>(M),
                            [&](size_t r_begin, size_t r_end, size_t /*tid*/) {
                                for (size_t r = r_begin; r < r_end; ++r) {
                                    const float* rr = R_mat.data() + r * N;
                                    for (uint16_t k = 0u; k < eff_r; ++k) {
                                        A[r * eff_r + k] =
                                            simd::dot_f32_avx2(rr, B.data() + static_cast<size_t>(k) * N, N);
                                    }
                                }
                            });
                    } else {
                        for (uint32_t r = 0u; r < M; ++r) {
                            const float* rr = R_mat.data() + static_cast<size_t>(r) * N;
                            for (uint16_t k = 0u; k < eff_r; ++k) {
                                A[static_cast<size_t>(r) * eff_r + k] =
                                    simd::dot_f32_avx2(rr, B.data() + static_cast<size_t>(k) * N, N);
                            }
                        }
                    }
                    if (it < 2) {
                        // Orthonormalize A columns and update B = A^T * R_mat
                        for (uint16_t k = 0u; k < eff_r; ++k) {
                            for (uint16_t j = 0u; j < k; ++j) {
                                float d = 0.0f;
                                for (uint32_t r = 0u; r < M; ++r) d += A[r * eff_r + k] * A[r * eff_r + j];
                                for (uint32_t r = 0u; r < M; ++r) A[r * eff_r + k] -= d * A[r * eff_r + j];
                            }
                            float n2 = 0.0f;
                            for (uint32_t r = 0u; r < M; ++r) n2 += A[r * eff_r + k] * A[r * eff_r + k];
                            const float inv_n = 1.0f / std::sqrt(std::max(1e-18f, n2));
                            for (uint32_t r = 0u; r < M; ++r) A[r * eff_r + k] *= inv_n;
                        }
                        std::fill(B.begin(), B.end(), 0.0f);
                        for (uint32_t r = 0u; r < M; ++r) {
                            const float* rr = R_mat.data() + static_cast<size_t>(r) * N;
                            for (uint16_t k = 0u; k < eff_r; ++k) {
                                const float ark = A[static_cast<size_t>(r) * eff_r + k];
                                float* bk = B.data() + static_cast<size_t>(k) * N;
                                floquet_detail::floq_axpy_avx2(bk, rr, ark, N);
                            }
                        }
                    }
                }
                // AM-GM Singular-Value Equilibration: equalize column norms of A and row norms of B
                for (uint16_t k = 0u; k < eff_r; ++k) {
                    float na2 = 0.0f;
                    for (uint32_t r = 0u; r < M; ++r) {
                        const float a_rk = A[static_cast<size_t>(r) * eff_r + k];
                        na2 += a_rk * a_rk;
                    }
                    const float na = std::sqrt(na2);
                    float* bk = B.data() + static_cast<size_t>(k) * N;
                    const float nb = std::sqrt(std::max(0.0f, simd::dot_f32_avx2(bk, bk, N)));
                    if (na > 1e-12f && nb > 1e-12f) {
                        const float g = std::sqrt(nb / na);
                        for (uint32_t r = 0u; r < M; ++r) A[static_cast<size_t>(r) * eff_r + k] *= g;
                        floquet_detail::floq_scale_avx2(bk, 1.0f / g, N);
                    }
                }
                float max_a = 0.0f, max_b = 0.0f;
                for (float v : A) max_a = std::max(max_a, std::abs(v));
                for (float v : B) max_b = std::max(max_b, std::abs(v));
                dl.scale_A_f16 = simd::float_to_f16(max_a / 127.0f);
                dl.scale_B_f16 = simd::float_to_f16(max_b / 127.0f);
                const float inv_a = (simd::f16_to_float(dl.scale_A_f16) > 1e-12f) ? (1.0f / simd::f16_to_float(dl.scale_A_f16)) : 0.0f;
                const float inv_b = (simd::f16_to_float(dl.scale_B_f16) > 1e-12f) ? (1.0f / simd::f16_to_float(dl.scale_B_f16)) : 0.0f;
                dl.A_i8.resize(A.size());
                dl.B_i8.resize(B.size());
                for (size_t i = 0u; i < A.size(); ++i) dl.A_i8[i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(A[i] * inv_a)), -127, 127));
                for (size_t i = 0u; i < B.size(); ++i) dl.B_i8[i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(B[i] * inv_b)), -127, 127));
            }
        }
        return bank;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        ops::detail::append_bytes(out, kMagic, 4u);
        ops::detail::append_u32(out, rows);
        ops::detail::append_u32(out, cols);
        ops::detail::append_u16(out, num_templates);
        ops::detail::append_u16(out, static_cast<uint16_t>(layers.size()));
        for (const auto& t : templates) {
            const auto tw = t.serialize();
            ops::detail::append_u32(out, static_cast<uint32_t>(tw.size()));
            ops::detail::append_bytes(out, tw.data(), tw.size());
        }
        for (const auto& dl : layers) {
            ops::detail::append_u16(out, dl.layer_idx);
            ops::detail::append_u16(out, dl.template_id);
            ops::detail::append_u16(out, dl.lora_rank);
            ops::detail::append_u16(out, dl.kick_pairs);
            ops::detail::append_u16(out, dl.scale_A_f16);
            ops::detail::append_u16(out, dl.scale_B_f16);
            if (!dl.kick_angles_q15.empty()) {
                ops::detail::append_bytes(out, dl.kick_angles_q15.data(), dl.kick_angles_q15.size() * sizeof(int16_t));
            }
            if (!dl.A_i8.empty()) ops::detail::append_bytes(out, dl.A_i8.data(), dl.A_i8.size());
            if (!dl.B_i8.empty()) ops::detail::append_bytes(out, dl.B_i8.data(), dl.B_i8.size());
        }
        const uint32_t crc = ops::qaw_crc32c(out.data(), out.size());
        ops::detail::append_u32(out, crc);
        return out;
    }

    bool deserialize(const uint8_t* data, size_t len) {
        if (!data || len < 20u || std::memcmp(data, kMagic, 4u) != 0) return false;
        uint32_t stored_crc = 0u;
        std::memcpy(&stored_crc, data + len - 4u, 4u);
        if (ops::qaw_crc32c(data, len - 4u) != stored_crc) return false;

        const size_t body = len - 4u;
        size_t off = 4u;
        uint16_t n_layers = 0u;
        if (!ops::detail::read_u32_checked(data, body, off, rows) ||
            !ops::detail::read_u32_checked(data, body, off, cols) ||
            !ops::detail::read_u16_checked(data, body, off, num_templates) ||
            !ops::detail::read_u16_checked(data, body, off, n_layers)) return false;

        templates.resize(num_templates);
        for (uint16_t p = 0u; p < num_templates; ++p) {
            uint32_t tlen = 0u;
            if (!ops::detail::read_u32_checked(data, body, off, tlen) || off + tlen > body) return false;
            if (!templates[p].deserialize(data + off, tlen)) return false;
            off += tlen;
        }
        layers.resize(n_layers);
        for (uint16_t l = 0u; l < n_layers; ++l) {
            auto& dl = layers[l];
            if (!ops::detail::read_u16_checked(data, body, off, dl.layer_idx) ||
                !ops::detail::read_u16_checked(data, body, off, dl.template_id) ||
                !ops::detail::read_u16_checked(data, body, off, dl.lora_rank) ||
                !ops::detail::read_u16_checked(data, body, off, dl.kick_pairs) ||
                !ops::detail::read_u16_checked(data, body, off, dl.scale_A_f16) ||
                !ops::detail::read_u16_checked(data, body, off, dl.scale_B_f16)) return false;
            if (dl.template_id >= num_templates) return false;
            const size_t kb = static_cast<size_t>(dl.kick_pairs) * sizeof(int16_t);
            const size_t ab = static_cast<size_t>(rows) * dl.lora_rank;
            const size_t bb = static_cast<size_t>(dl.lora_rank) * cols;
            if (off + kb + ab + bb > body) return false;
            dl.kick_angles_q15.resize(dl.kick_pairs);
            if (kb > 0u) std::memcpy(dl.kick_angles_q15.data(), data + off, kb);
            off += kb;
            dl.A_i8.resize(ab);
            if (ab > 0u) std::memcpy(dl.A_i8.data(), data + off, ab);
            off += ab;
            dl.B_i8.resize(bb);
            if (bb > 0u) std::memcpy(dl.B_i8.data(), data + off, bb);
            off += bb;
        }
        return true;
    }

    // Zero-alloc AVX2 forward for member layer_slot: y = R(theta_l) * (T_p * x) + (A_l * B_l^T) * x
    void gemv_layer_avx2(uint16_t layer_slot, const float* x, float* y, AlignedBumpArena* arena = nullptr) const noexcept {
        if (!x || !y || layer_slot >= layers.size() || !valid()) return;
        const auto& dl = layers[layer_slot];
        // 1. Base Floquet template GEMV
        templates[dl.template_id].gemv_avx2(x, y, arena);
        // 2. Apply exact orthogonal 2x2 Cayley-Symplectic phase kick
        apply_cayley_phase_kick(y, rows, dl.kick_angles_q15.data(), dl.kick_pairs, false);
        // 3. Add rank-r quantized innovation A_l * (B_l^T * x)
        if (dl.lora_rank > 0u) {
            alignas(32) float z_stack[128];
            float* z = (dl.lora_rank <= 128u) ? z_stack : (arena ? arena->alloc<float>(dl.lora_rank) : nullptr);
            if (!z) return;
            const float sb = simd::f16_to_float(dl.scale_B_f16);
            const float sa = simd::f16_to_float(dl.scale_A_f16);
            const float sab = sa * sb;
            // Phase 6 (Section 18.4): AVX2 FMA vectorized LoRA innovation A_l * (B_l^T * x)
            // Uses canonical spectral::simd::hsum256_ps (hygiene_single_hsum == 1).
            for (uint16_t k = 0u; k < dl.lora_rank; ++k) {
                const int8_t* bk = dl.B_i8.data() + static_cast<size_t>(k) * cols;
                __m256 vacc0 = _mm256_setzero_ps();
                __m256 vacc1 = _mm256_setzero_ps();
                uint32_t c = 0u;
                for (; c + 16u <= cols; c += 16u) {
                    const __m128i b8_0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bk + c));
                    const __m128i b8_1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bk + c + 8u));
                    const __m256 bf0   = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8_0));
                    const __m256 bf1   = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8_1));
                    vacc0 = _mm256_fmadd_ps(bf0, _mm256_loadu_ps(x + c), vacc0);
                    vacc1 = _mm256_fmadd_ps(bf1, _mm256_loadu_ps(x + c + 8u), vacc1);
                }
                for (; c + 8u <= cols; c += 8u) {
                    const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bk + c));
                    const __m256 bf  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
                    vacc0 = _mm256_fmadd_ps(bf, _mm256_loadu_ps(x + c), vacc0);
                }
                float acc = spectral::simd::hsum256_ps(_mm256_add_ps(vacc0, vacc1));
                for (; c < cols; ++c) acc += static_cast<float>(bk[c]) * x[c];
                z[k] = acc * sab;
            }
            for (uint32_t r = 0u; r < rows; ++r) {
                const int8_t* ar = dl.A_i8.data() + static_cast<size_t>(r) * dl.lora_rank;
                __m256 vacc = _mm256_setzero_ps();
                uint16_t k = 0u;
                for (; static_cast<uint32_t>(k) + 8u <= dl.lora_rank; k = static_cast<uint16_t>(k + 8u)) {
                    const __m128i a8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ar + k));
                    const __m256 af  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a8));
                    vacc = _mm256_fmadd_ps(af, _mm256_loadu_ps(z + k), vacc);
                }
                float acc = spectral::simd::hsum256_ps(vacc);
                for (; k < dl.lora_rank; ++k) acc += static_cast<float>(ar[k]) * z[k];
                y[r] += acc;
            }
        }
    }

    // Wrap an arbitrary global layer index across the periodic Floquet bank (L >= 1)
    uint16_t wrap_layer_slot(uint32_t global_layer_idx) const noexcept {
        if (layers.empty()) return 0u;
        return static_cast<uint16_t>(global_layer_idx % static_cast<uint32_t>(layers.size()));
    }

    // Multi-layer (L > 1) Floquet step wrapping:
    // Executes `num_steps` consecutive wrapped Floquet layers starting at `start_layer`.
    // For num_steps == 1, equivalent to gemv_layer_avx2(wrap_layer_slot(start_layer), x, y, arena).
    // For num_steps > 1 (when rows == cols), iteratively propagates h_{t+1} = F_{slot(t)}(h_t) + residual_scale * h_t.
    void gemv_multilayer_wrapped_avx2(
        uint32_t start_layer,
        uint32_t num_steps,
        const float* x,
        float* y,
        float residual_scale = 0.0f,
        AlignedBumpArena* arena = nullptr) const noexcept
    {
        if (!x || !y || num_steps == 0u || layers.empty() || !valid()) return;
        if (num_steps == 1u || rows != cols) {
            gemv_layer_avx2(wrap_layer_slot(start_layer), x, y, arena);
            if (residual_scale != 0.0f && rows == cols) {
                const __m256 vrs = _mm256_set1_ps(residual_scale);
                uint32_t i = 0u;
                for (; i + 8u <= rows; i += 8u) {
                    _mm256_storeu_ps(y + i, _mm256_fmadd_ps(vrs, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
                }
                for (; i < rows; ++i) y[i] += residual_scale * x[i];
            }
            return;
        }

        // Multi-layer L > 1 ping-pong propagation with zero-alloc arena fallback
        std::vector<float> heap_a, heap_b;
        float* buf_cur = arena ? arena->alloc<float>(cols) : nullptr;
        float* buf_nxt = arena ? arena->alloc<float>(rows) : nullptr;
        if (!buf_cur || !buf_nxt) {
            heap_a.resize(cols);
            heap_b.resize(rows);
            buf_cur = heap_a.data();
            buf_nxt = heap_b.data();
        }
        std::memcpy(buf_cur, x, static_cast<size_t>(cols) * sizeof(float));

        for (uint32_t step = 0u; step < num_steps; ++step) {
            const uint16_t slot = wrap_layer_slot(start_layer + step);
            float* dst = (step + 1u == num_steps) ? y : buf_nxt;
            gemv_layer_avx2(slot, buf_cur, dst, arena);
            if (residual_scale != 0.0f) {
                const __m256 vrs = _mm256_set1_ps(residual_scale);
                uint32_t i = 0u;
                for (; i + 8u <= rows; i += 8u) {
                    _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vrs, _mm256_loadu_ps(buf_cur + i), _mm256_loadu_ps(dst + i)));
                }
                for (; i < rows; ++i) dst[i] += residual_scale * buf_cur[i];
            }
            if (step + 1u < num_steps) {
                std::swap(buf_cur, buf_nxt);
            }
        }
    }
};

} // namespace spectral::physics
