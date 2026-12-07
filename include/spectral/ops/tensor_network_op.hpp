#pragma once
// Spectral-Stream-CPP v12.0 — Activation-Whitened EinSort + Quantized MERA-MPO ("MPO2")
//
// Structural advantage over truncated low-rank SVD:
//   W_{(i1 i2)(j1 j2)} ~= sum_{alpha=1..chi} lambda_alpha * G1[i1, j1, alpha] * G2[alpha, i2, j2]
//   achieves FULL algebraic matrix rank min(M, N) even for small bond dimension chi in [4, 128]
//   with O(chi * (m2*n1*n2 + m1*m2*n1)) FLOPs (~7.6x fewer FLOPs than dense GEMV on 2304x5120).
//
// v12.0 Pipeline:
//   1. Activation-weighted EinSort Fiedler/k-NN seriation (48B block-wise radix perm or 0B fused)
//   2. Kronecker-separable H_lambda^{1/2} whitening (H1^{1/2} (x) H2^{1/2}) + exact 2/3-core SVD
//      via spectral_linalg.hpp + optional Plimpton-322 4-bit rational Givens disentangler
//   3. GSR-BlockRHT-256 (or OrthogonalBackend) + rate-allocated QuantVecB / E8 bond cores
//   4. Exact chi x chi Cholesky Gram refit under full H_lambda
//   5. Zen+ AVX2 contraction kernel `mpo2_gemv_avx2` + scalar reference (max_abs_diff < 1e-4)
//   6. Strict byte serialize/deserialize with 28-byte Mpo2WireHeader + Castagnoli CRC32C

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <numeric>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/canonical_ops.hpp"
#include "../kernels/ccx_threadpool.hpp"
#include "../math/spectral_linalg.hpp"
#include "orthogonal_transform.hpp"
#include "spectral_linear_op.hpp"

namespace spectral::ops {

#pragma pack(push, 1)
struct Mpo2WireHeader {
    char     magic[4];       // "MPO2"
    uint8_t  version;        // 2
    uint8_t  flags;          // bit0: has_block_perm, bit1: has_disentangler, bit2: e8_cores, bit3: whitened_h, bit4: has_rans16
    uint8_t  num_cores;      // 2 (default) or 3
    uint8_t  ortho_backend;  // OrthogonalBackend on bond modes
    uint16_t m1, m2;         // 2-core: M == m1*m2; 3-core: M == m1*m2*m3 (ext header stores m3,n3)
    uint16_t n1, n2;         // 2-core: N == n1*n2; 3-core: N == n1*n2*n3
    uint16_t bond_dim;       // chi (1..512)
    uint16_t reserved;       // 0
    uint64_t seed_bond;      // SplitMix64 seed for bond OrthogonalTransformOp
};
#pragma pack(pop)
static_assert(sizeof(Mpo2WireHeader) == 28, "MPO2 header must be exactly 28 bytes");

struct Mpo2Config {
    uint16_t          bond_dim             = 16;
    uint8_t           num_cores            = 2;     // 2 or 3
    uint8_t           avg_bits             = 2;     // 1, 2, 3, or 4
    bool              use_einsort          = true;
    bool              fuse_perm_zero_bytes = false; // true => 0B perm overhead (absorbed upstream)
    bool              use_disentangler     = true;  // Plimpton-322 4-bit rational Givens
    bool              allow_e8             = true;
    bool              try_rans16           = true;
    OrthogonalBackend ortho_backend        = OrthogonalBackend::GsrBlockRht256;
    uint64_t          seed_bond            = 0x4D504F32424F4E44ULL;
    double            tikhonov_lambda      = 0.03;
};

namespace mpo2_detail {

inline uint32_t crc32c_mpo2(const uint8_t* data, size_t len, uint32_t crc = 0xFFFFFFFFu) noexcept {
    return kernels::crc32c_castagnoli(data, len, ~crc);
}

inline std::pair<uint16_t, uint16_t> factor_balanced_2(uint32_t d) noexcept {
    if (d <= 1u) return {1u, static_cast<uint16_t>(d)};
    uint32_t best_a = 1u;
    const uint32_t root = static_cast<uint32_t>(std::llround(std::sqrt(static_cast<double>(d))));
    for (uint32_t a = std::max(1u, root); a >= 1u; --a) {
        if ((d % a) == 0u) {
            best_a = a;
            break;
        }
    }
    return {static_cast<uint16_t>(best_a), static_cast<uint16_t>(d / best_a)};
}

inline std::array<uint16_t, 3> factor_balanced_3(uint32_t d) noexcept {
    if (d <= 1u) return {1u, 1u, static_cast<uint16_t>(d)};
    uint32_t c1 = static_cast<uint32_t>(std::llround(std::cbrt(static_cast<double>(d))));
    uint16_t a = 1u;
    for (uint32_t t = std::max(1u, c1); t >= 1u; --t) {
        if ((d % t) == 0u) { a = static_cast<uint16_t>(t); break; }
    }
    auto [b, c] = factor_balanced_2(d / a);
    return {a, b, c};
}

// Compute Kronecker-marginal SPD matrices H1 [n1 x n1] and H2 [n2 x n2] from full H [N x N] (N = n1*n2)
inline void extract_kronecker_marginals(
    const double* H, uint32_t n1, uint32_t n2,
    std::vector<double>& H1, std::vector<double>& H2, double& scale_ratio)
{
    const uint32_t N = n1 * n2;
    H1.assign(static_cast<size_t>(n1) * n1, 0.0);
    H2.assign(static_cast<size_t>(n2) * n2, 0.0);

    const double inv_n1 = 1.0 / static_cast<double>(std::max(1u, n1));
    const double inv_n2 = 1.0 / static_cast<double>(std::max(1u, n2));

    for (uint32_t i1 = 0; i1 < n1; ++i1) {
        for (uint32_t j1 = i1; j1 < n1; ++j1) {
            double s = 0.0;
            for (uint32_t k = 0; k < n2; ++k) {
                s += H[static_cast<size_t>(i1 * n2 + k) * N + (j1 * n2 + k)];
            }
            H1[static_cast<size_t>(i1) * n1 + j1] = s * inv_n2;
            H1[static_cast<size_t>(j1) * n1 + i1] = s * inv_n2;
        }
    }

    for (uint32_t i2 = 0; i2 < n2; ++i2) {
        for (uint32_t j2 = i2; j2 < n2; ++j2) {
            double s = 0.0;
            for (uint32_t k = 0; k < n1; ++k) {
                s += H[static_cast<size_t>(k * n2 + i2) * N + (k * n2 + j2)];
            }
            H2[static_cast<size_t>(i2) * n2 + j2] = s * inv_n1;
            H2[static_cast<size_t>(j2) * n2 + i2] = s * inv_n1;
        }
    }

    double trH = 0.0, tr1 = 0.0, tr2 = 0.0;
    for (uint32_t i = 0; i < N; ++i) trH += H[static_cast<size_t>(i) * N + i];
    for (uint32_t i = 0; i < n1; ++i) tr1 += H1[static_cast<size_t>(i) * n1 + i];
    for (uint32_t i = 0; i < n2; ++i) tr2 += H2[static_cast<size_t>(i) * n2 + i];
    const double prod_tr = std::max(1e-18, tr1 * tr2);
    scale_ratio = std::sqrt(std::max(1e-18, trH) / prod_tr);
    // Rebalance scalar factor evenly into H1 and H2
    for (double& v : H1) v *= scale_ratio;
    for (double& v : H2) v *= scale_ratio;
}

inline void symmetric_sqrt_and_inv_sqrt(
    const std::vector<double>& A_in, uint32_t n,
    std::vector<double>& A_sqrt, std::vector<double>& A_inv_sqrt)
{
    A_sqrt.assign(static_cast<size_t>(n) * n, 0.0);
    A_inv_sqrt.assign(static_cast<size_t>(n) * n, 0.0);
    if (n == 0u) return;

    std::vector<double> Q = A_in;
    std::vector<double> evals;
    spectral::math::symmetric_eigen_desc(Q, n, evals);

    double max_ev = (n > 0u) ? std::max(1e-12, evals[0]) : 1.0;
    const double floor_ev = max_ev * 1e-6;

    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = i; j < n; ++j) {
            double s_fwd = 0.0, s_inv = 0.0;
            for (uint32_t k = 0; k < n; ++k) {
                const double ev = std::max(evals[k], floor_ev);
                const double r = std::sqrt(ev);
                const double qik = Q[static_cast<size_t>(i) * n + k];
                const double qjk = Q[static_cast<size_t>(j) * n + k];
                s_fwd += qik * qjk * r;
                s_inv += qik * qjk / r;
            }
            A_sqrt[static_cast<size_t>(i) * n + j]     = s_fwd;
            A_sqrt[static_cast<size_t>(j) * n + i]     = s_fwd;
            A_inv_sqrt[static_cast<size_t>(i) * n + j] = s_inv;
            A_inv_sqrt[static_cast<size_t>(j) * n + i] = s_inv;
        }
    }
}

// Greedy k-NN / Fiedler-affinity block seriation over `num_blocks` blocks of dimension `block_dim`
inline std::vector<uint16_t> compute_block_seriation(
    const double* feats, uint32_t num_blocks, uint32_t feat_dim)
{
    std::vector<uint16_t> perm(num_blocks);
    std::iota(perm.begin(), perm.end(), uint16_t(0));
    if (num_blocks <= 2u || !feats || feat_dim == 0u) return perm;

    // Normalize block descriptors
    std::vector<double> norm_f(static_cast<size_t>(num_blocks) * feat_dim, 0.0);
    std::vector<double> norms(num_blocks, 0.0);
    for (uint32_t b = 0; b < num_blocks; ++b) {
        double n2 = 0.0;
        for (uint32_t d = 0; d < feat_dim; ++d) {
            const double v = feats[static_cast<size_t>(b) * feat_dim + d];
            n2 += v * v;
        }
        norms[b] = std::sqrt(n2);
        const double inv = (n2 > 1e-18) ? (1.0 / norms[b]) : 0.0;
        for (uint32_t d = 0; d < feat_dim; ++d) {
            norm_f[static_cast<size_t>(b) * feat_dim + d] = feats[static_cast<size_t>(b) * feat_dim + d] * inv;
        }
    }

    // Start from highest-energy block, greedily chain nearest affinity neighbor (O(B^2 * D), B <= 80)
    uint32_t start = 0u;
    for (uint32_t b = 1u; b < num_blocks; ++b) {
        if (norms[b] > norms[start]) start = b;
    }

    std::vector<uint8_t> used(num_blocks, 0u);
    perm[0] = static_cast<uint16_t>(start);
    used[start] = 1u;
    uint32_t cur = start;
    for (uint32_t step = 1u; step < num_blocks; ++step) {
        uint32_t best = 0u;
        double best_sim = -1.0;
        const double* fc = norm_f.data() + static_cast<size_t>(cur) * feat_dim;
        for (uint32_t cand = 0; cand < num_blocks; ++cand) {
            if (used[cand]) continue;
            const double* fn = norm_f.data() + static_cast<size_t>(cand) * feat_dim;
            const double sim = std::abs(spectral::math::dot_f64(fc, fn, feat_dim));
            if (sim > best_sim) {
                best_sim = sim;
                best = cand;
            }
        }
        perm[step] = static_cast<uint16_t>(best);
        used[best] = 1u;
        cur = best;
    }
    return perm;
}

inline void write_quantvec_b(std::vector<uint8_t>& out, const spectral::simd::QuantVecB& qv) {
    const uint8_t meta = static_cast<uint8_t>(
        (qv.bits & 0x0Fu) |
        ((static_cast<uint8_t>(qv.mode) & 0x07u) << 4u) |
        ((qv.rans_compressed ? 1u : 0u) << 7u));
    const uint32_t pay_len = static_cast<uint32_t>(qv.payload.size());
    const size_t off = out.size();
    out.resize(off + 7u + pay_len);
    std::memcpy(out.data() + off, &qv.scale_fp16, 2u);
    out[off + 2u] = meta;
    std::memcpy(out.data() + off + 3u, &pay_len, 4u);
    if (pay_len > 0u) {
        std::memcpy(out.data() + off + 7u, qv.payload.data(), pay_len);
    }
}

inline bool read_quantvec_b(
    const uint8_t* data, size_t nbytes, size_t& off, uint32_t dim,
    spectral::simd::QuantVecB& qv_out)
{
    if (off + 7u > nbytes) return false;
    qv_out.dim = dim;
    std::memcpy(&qv_out.scale_fp16, data + off, 2u);
    const uint8_t meta = data[off + 2u];
    qv_out.bits            = static_cast<uint8_t>(meta & 0x0Fu);
    qv_out.mode            = static_cast<spectral::simd::VectorQuantMode>((meta >> 4u) & 0x07u);
    qv_out.rans_compressed = static_cast<uint8_t>((meta >> 7u) & 0x01u);
    uint32_t pay_len = 0u;
    std::memcpy(&pay_len, data + off + 3u, 4u);
    off += 7u;
    if (qv_out.bits < 1u || qv_out.bits > 4u || off + pay_len > nbytes) return false;
    qv_out.payload.assign(data + off, data + off + pay_len);
    off += pay_len;
    return true;
}

} // namespace mpo2_detail

struct WhitenedMpoOp {
    Mpo2WireHeader hdr{};
    uint16_t m3 = 1u; // Only used when hdr.num_cores == 3 (M == m1 * m2 * m3)
    uint16_t n3 = 1u; // Only used when hdr.num_cores == 3 (N == n1 * n2 * n3)
    uint32_t rows = 0u;
    uint32_t cols = 0u;

    std::vector<uint16_t> block_perm_r;         // [m1] (empty if !has_block_perm)
    std::vector<uint16_t> block_perm_c;         // [n1] (empty if !has_block_perm)
    std::vector<uint8_t>  disentangler_packed;  // 4-bit Plimpton-322 LUT indices packed 2/byte
    uint32_t              disentangler_pairs = 0u;

    std::vector<uint16_t> lambda_fp16;          // [chi] Gram-refitted bond weights
    std::vector<uint8_t>  mode_desc_4b;         // [ceil(chi / 2)]
    std::vector<spectral::simd::QuantVecB> core1_q; // [chi] vectors of len (m1 * n1)
    std::vector<spectral::simd::QuantVecB> core2_q; // [chi] vectors of len (m2 * n2) (or 3-core mid)
    std::vector<spectral::simd::QuantVecB> core3_q; // [chi] vectors of len (m3 * n3) when num_cores == 3

    // Decoded / unpermuted float caches built strictly from wire state on fit/deserialize
    std::vector<float> core1_f32;   // [chi x (m1*n1)]
    std::vector<float> core2_f32;   // [chi x (m2*n2)] (for 3-core: contracted 2*3 core [chi x (m2*m3*n2*n3)])
    std::vector<float> lambda_f32;  // [chi]
    std::vector<uint32_t> full_perm_r;
    std::vector<uint32_t> full_perm_c;

    void rebuild_runtime_caches() {
        const uint32_t chi = hdr.bond_dim;
        const uint32_t m2_eff = (hdr.num_cores == 3u) ? static_cast<uint32_t>(hdr.m2) * m3 : hdr.m2;
        const uint32_t n2_eff = (hdr.num_cores == 3u) ? static_cast<uint32_t>(hdr.n2) * n3 : hdr.n2;
        rows = static_cast<uint32_t>(hdr.m1) * m2_eff;
        cols = static_cast<uint32_t>(hdr.n1) * n2_eff;

        lambda_f32.resize(chi);
        for (uint32_t a = 0; a < chi; ++a) {
            lambda_f32[a] = (a < lambda_fp16.size()) ? spectral::simd::f16_to_float(lambda_fp16[a]) : 1.0f;
        }

        const uint32_t dA = static_cast<uint32_t>(hdr.m1) * hdr.n1;
        const uint32_t dB2 = static_cast<uint32_t>(hdr.m2) * hdr.n2;
        const uint32_t dB_eff = m2_eff * n2_eff;

        core1_f32.assign(static_cast<size_t>(chi) * dA, 0.0f);
        core2_f32.assign(static_cast<size_t>(chi) * dB_eff, 0.0f);

        OrthogonalTransformSpec spec1{
            static_cast<OrthogonalBackend>(hdr.ortho_backend), hdr.seed_bond, dA, {}
        };
        OrthogonalTransformSpec spec2{
            static_cast<OrthogonalBackend>(hdr.ortho_backend),
            hdr.seed_bond ^ spectral::simd::SPECTRAL_SPLITMIX_GAMMA, dB2, {}
        };

        std::vector<float> scratch1(std::max(32u, dA));
        for (uint32_t a = 0; a < chi && a < core1_q.size(); ++a) {
            float* dst = core1_f32.data() + static_cast<size_t>(a) * dA;
            spectral::simd::dequantize_vec_b(core1_q[a], dst);
            apply_orthogonal_transpose(spec1, dst, scratch1.data());
        }

        if (hdr.num_cores == 3u && core3_q.size() == chi) {
            const uint32_t dB3 = static_cast<uint32_t>(m3) * n3;
            OrthogonalTransformSpec spec3{
                static_cast<OrthogonalBackend>(hdr.ortho_backend),
                hdr.seed_bond ^ (2ULL * spectral::simd::SPECTRAL_SPLITMIX_GAMMA), dB3, {}
            };
            std::vector<float> c2(dB2), c3(dB3), scr2(std::max(32u, dB2)), scr3(std::max(32u, dB3));
            for (uint32_t a = 0; a < chi && a < core2_q.size(); ++a) {
                spectral::simd::dequantize_vec_b(core2_q[a], c2.data());
                apply_orthogonal_transpose(spec2, c2.data(), scr2.data());
                spectral::simd::dequantize_vec_b(core3_q[a], c3.data());
                apply_orthogonal_transpose(spec3, c3.data(), scr3.data());

                // Combine outer core2[i2, j2] (x) core3[i3, j3] into [m2*m3, n2*n3]
                float* dst = core2_f32.data() + static_cast<size_t>(a) * dB_eff;
                for (uint32_t i2 = 0; i2 < hdr.m2; ++i2) {
                    for (uint32_t i3 = 0; i3 < m3; ++i3) {
                        const uint32_t i_eff = i2 * m3 + i3;
                        for (uint32_t j2 = 0; j2 < hdr.n2; ++j2) {
                            const float v2 = c2[static_cast<size_t>(i2) * hdr.n2 + j2];
                            for (uint32_t j3 = 0; j3 < n3; ++j3) {
                                const uint32_t j_eff = j2 * n3 + j3;
                                dst[static_cast<size_t>(i_eff) * n2_eff + j_eff] =
                                    v2 * c3[static_cast<size_t>(i3) * n3 + j3];
                            }
                        }
                    }
                }
            }
        } else {
            std::vector<float> scratch2(std::max(32u, dB2));
            for (uint32_t a = 0; a < chi && a < core2_q.size(); ++a) {
                float* dst = core2_f32.data() + static_cast<size_t>(a) * dB2;
                spectral::simd::dequantize_vec_b(core2_q[a], dst);
                apply_orthogonal_transpose(spec2, dst, scratch2.data());
            }
            // Inverse Plimpton-322 rational Givens disentangler on core2 rows
            if ((hdr.flags & 0x02u) != 0u && disentangler_pairs > 0u && !disentangler_packed.empty()) {
                for (uint32_t a = 0; a < chi; ++a) {
                    float* row = core2_f32.data() + static_cast<size_t>(a) * dB2;
                    for (uint32_t p = 0; p < disentangler_pairs && (2u * p + 1u) < dB2; ++p) {
                        const uint8_t byte = disentangler_packed[p >> 1u];
                        const uint8_t idx4 = (p & 1u) ? ((byte >> 4u) & 0x0Fu) : (byte & 0x0Fu);
                        const auto& g = spectral::simd::PLIMPTON322_GIVENS_LUT[idx4];
                        const float u = row[2u * p];
                        const float v = row[2u * p + 1u];
                        row[2u * p]      = g.c * u + g.s * v;
                        row[2u * p + 1u] = -g.s * u + g.c * v;
                    }
                }
            }
        }

        full_perm_r.resize(rows);
        full_perm_c.resize(cols);
        if ((hdr.flags & 0x01u) != 0u && block_perm_r.size() == hdr.m1 && block_perm_c.size() == hdr.n1) {
            for (uint32_t i1 = 0; i1 < hdr.m1; ++i1) {
                for (uint32_t i2 = 0; i2 < m2_eff; ++i2) {
                    full_perm_r[static_cast<size_t>(i1) * m2_eff + i2] =
                        static_cast<uint32_t>(block_perm_r[i1]) * m2_eff + i2;
                }
            }
            for (uint32_t j1 = 0; j1 < hdr.n1; ++j1) {
                for (uint32_t j2 = 0; j2 < n2_eff; ++j2) {
                    full_perm_c[static_cast<size_t>(j1) * n2_eff + j2] =
                        static_cast<uint32_t>(block_perm_c[j1]) * n2_eff + j2;
                }
            }
        } else {
            std::iota(full_perm_r.begin(), full_perm_r.end(), 0u);
            std::iota(full_perm_c.begin(), full_perm_c.end(), 0u);
        }
    }

    static WhitenedMpoOp fit(
        const float* W, uint32_t M, uint32_t N,
        const float* X_calib = nullptr, uint32_t T_calib = 0u,
        const Mpo2Config& cfg = {})
    {
        WhitenedMpoOp op;
        op.rows = M;
        op.cols = N;

        const uint8_t ncores = (cfg.num_cores == 3u) ? 3u : 2u;
        uint16_t m1 = 1, m2 = 1, n1 = 1, n2 = 1;
        if (ncores == 3u) {
            auto fm = mpo2_detail::factor_balanced_3(M);
            auto fn = mpo2_detail::factor_balanced_3(N);
            m1 = fm[0]; m2 = fm[1]; op.m3 = fm[2];
            n1 = fn[0]; n2 = fn[1]; op.n3 = fn[2];
        } else {
            auto fm = mpo2_detail::factor_balanced_2(M);
            auto fn = mpo2_detail::factor_balanced_2(N);
            m1 = fm.first; m2 = fm.second; op.m3 = 1u;
            n1 = fn.first; n2 = fn.second; op.n3 = 1u;
        }

        const uint32_t m2_eff = (ncores == 3u) ? static_cast<uint32_t>(m2) * op.m3 : m2;
        const uint32_t n2_eff = (ncores == 3u) ? static_cast<uint32_t>(n2) * op.n3 : n2;
        const uint32_t dA = static_cast<uint32_t>(m1) * n1;
        const uint32_t dB = m2_eff * n2_eff;
        const uint32_t chi_max = std::min(dA, dB);
        const uint16_t chi = static_cast<uint16_t>(std::clamp<uint32_t>(cfg.bond_dim, 1u, chi_max));

        op.hdr = Mpo2WireHeader{};
        std::memcpy(op.hdr.magic, "MPO2", 4);
        op.hdr.version = 2u;
        op.hdr.num_cores = ncores;
        op.hdr.ortho_backend = static_cast<uint8_t>(cfg.ortho_backend);
        op.hdr.m1 = m1; op.hdr.m2 = m2;
        op.hdr.n1 = n1; op.hdr.n2 = n2;
        op.hdr.bond_dim = chi;
        op.hdr.reserved = 0u;
        op.hdr.seed_bond = (cfg.seed_bond != 0ULL) ? cfg.seed_bond : spectral::simd::SPECTRAL_SPLITMIX_GAMMA;

        const bool has_h = (X_calib != nullptr && T_calib >= 2u);
        const bool use_perm = (cfg.use_einsort && !cfg.fuse_perm_zero_bytes && m1 > 1u && n1 > 1u);
        op.hdr.flags = static_cast<uint8_t>(
            (use_perm ? 0x01u : 0x00u) |
            (cfg.use_disentangler && ncores == 2u ? 0x02u : 0x00u) |
            (cfg.allow_e8 && cfg.avg_bits == 2u ? 0x04u : 0x00u) |
            (has_h ? 0x08u : 0x00u));

        // 1. Build H_lambda (full when N <= 1024, or via Woodbury diagonal/low-rank)
        std::vector<double> H_full(static_cast<size_t>(N) * N, 0.0);
        if (has_h) {
            if (N <= 1024u) {
                auto gram = spectral::math::tikhonov_gram_f64(X_calib, T_calib, N);
                H_full = std::move(gram.H_lambda);
            } else {
                spectral::math::WoodburyWhitener ww;
                ww.init(X_calib, T_calib, N, cfg.tikhonov_lambda);
                for (uint32_t i = 0; i < N; ++i) H_full[static_cast<size_t>(i) * N + i] = ww.lambda_abs;
                for (uint32_t k = 0; k < ww.rank_r; ++k) {
                    const double s2 = ww.sigma2[k];
                    const double* vk = ww.V_rows.data() + static_cast<size_t>(k) * N;
                    for (uint32_t i = 0; i < N; ++i) {
                        const double s2vi = s2 * vk[i];
                        double* hi = H_full.data() + static_cast<size_t>(i) * N;
                        const __m256d vs = _mm256_set1_pd(s2vi);
                        uint32_t j = 0;
                        for (; j + 4u <= N; j += 4u) {
                            _mm256_storeu_pd(hi + j, _mm256_fmadd_pd(vs, _mm256_loadu_pd(vk + j), _mm256_loadu_pd(hi + j)));
                        }
                        for (; j < N; ++j) hi[j] += s2vi * vk[j];
                    }
                }
            }
        } else {
            for (uint32_t i = 0; i < N; ++i) H_full[static_cast<size_t>(i) * N + i] = 1.0;
        }

        // 2. Activation-weighted EinSort block seriation
        std::vector<uint16_t> perm_r(m1), perm_c(n1);
        std::iota(perm_r.begin(), perm_r.end(), uint16_t(0));
        std::iota(perm_c.begin(), perm_c.end(), uint16_t(0));
        if (use_perm) {
            // Column block descriptor: block-averaged Gram rows [n1 x N] (or sketched to min(N, 64))
            const uint32_t c_sketch = std::min(N, 64u);
            std::vector<double> col_feats(static_cast<size_t>(n1) * c_sketch, 0.0);
            for (uint32_t j1 = 0; j1 < n1; ++j1) {
                for (uint32_t j2 = 0; j2 < n2_eff; ++j2) {
                    const uint32_t col = j1 * n2_eff + j2;
                    for (uint32_t d = 0; d < c_sketch; ++d) {
                        const uint32_t c2 = (d * N) / c_sketch;
                        col_feats[static_cast<size_t>(j1) * c_sketch + d] +=
                            H_full[static_cast<size_t>(col) * N + c2];
                    }
                }
            }
            perm_c = mpo2_detail::compute_block_seriation(col_feats.data(), n1, c_sketch);

            const uint32_t r_sketch = std::min(N, 64u);
            std::vector<double> row_feats(static_cast<size_t>(m1) * r_sketch, 0.0);
            for (uint32_t i1 = 0; i1 < m1; ++i1) {
                for (uint32_t i2 = 0; i2 < m2_eff; ++i2) {
                    const uint32_t r = i1 * m2_eff + i2;
                    const float* wr = W + static_cast<size_t>(r) * N;
                    for (uint32_t d = 0; d < r_sketch; ++d) {
                        const uint32_t c2 = (d * N) / r_sketch;
                        row_feats[static_cast<size_t>(i1) * r_sketch + d] +=
                            static_cast<double>(wr[c2]) * std::sqrt(std::max(1e-12, H_full[static_cast<size_t>(c2) * N + c2]));
                    }
                }
            }
            perm_r = mpo2_detail::compute_block_seriation(row_feats.data(), m1, r_sketch);
            op.block_perm_r = perm_r;
            op.block_perm_c = perm_c;
        }

        // Permute W -> Wp and H_full -> Hp
        std::vector<uint32_t> pr_idx(M), pc_idx(N);
        for (uint32_t i1 = 0; i1 < m1; ++i1)
            for (uint32_t i2 = 0; i2 < m2_eff; ++i2)
                pr_idx[static_cast<size_t>(i1) * m2_eff + i2] = static_cast<uint32_t>(perm_r[i1]) * m2_eff + i2;
        for (uint32_t j1 = 0; j1 < n1; ++j1)
            for (uint32_t j2 = 0; j2 < n2_eff; ++j2)
                pc_idx[static_cast<size_t>(j1) * n2_eff + j2] = static_cast<uint32_t>(perm_c[j1]) * n2_eff + j2;

        std::vector<double> Wp(static_cast<size_t>(M) * N);
        for (uint32_t r = 0; r < M; ++r) {
            const float* src = W + static_cast<size_t>(pr_idx[r]) * N;
            double* dst = Wp.data() + static_cast<size_t>(r) * N;
            for (uint32_t c = 0; c < N; ++c) dst[c] = static_cast<double>(src[pc_idx[c]]);
        }

        std::vector<double> Hp(static_cast<size_t>(N) * N);
        for (uint32_t i = 0; i < N; ++i) {
            const uint32_t pi = pc_idx[i];
            for (uint32_t j = 0; j < N; ++j) {
                Hp[static_cast<size_t>(i) * N + j] = H_full[static_cast<size_t>(pi) * N + pc_idx[j]];
            }
        }

        // 3. Kronecker-separable whitening H_p ~ H1 (x) H2 -> offline exact fold-back!
        std::vector<double> H1, H2, H1_sqrt, H1_inv, H2_sqrt, H2_inv;
        double sratio = 1.0;
        mpo2_detail::extract_kronecker_marginals(Hp.data(), n1, n2_eff, H1, H2, sratio);
        mpo2_detail::symmetric_sqrt_and_inv_sqrt(H1, n1, H1_sqrt, H1_inv);
        mpo2_detail::symmetric_sqrt_and_inv_sqrt(H2, n2_eff, H2_sqrt, H2_inv);

        // Apply A = Wp * (H1^{1/2} (x) H2^{1/2})
        std::vector<double> tmp_w(static_cast<size_t>(M) * N, 0.0);
        std::vector<double> A(static_cast<size_t>(M) * N, 0.0);
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t j1 = 0; j1 < n1; ++j1) {
                const double* w_blk = Wp.data() + static_cast<size_t>(r) * N + static_cast<size_t>(j1) * n2_eff;
                double* t_blk = tmp_w.data() + static_cast<size_t>(r) * N + static_cast<size_t>(j1) * n2_eff;
                for (uint32_t c2 = 0; c2 < n2_eff; ++c2) {
                    // H2_sqrt is symmetric: col c2 == row c2
                    t_blk[c2] = spectral::math::dot_f64(w_blk, H2_sqrt.data() + static_cast<size_t>(c2) * n2_eff, n2_eff);
                }
            }
            for (uint32_t j2 = 0; j2 < n2_eff; ++j2) {
                for (uint32_t c1 = 0; c1 < n1; ++c1) {
                    double s = 0.0;
                    for (uint32_t k1 = 0; k1 < n1; ++k1) {
                        s += tmp_w[static_cast<size_t>(r) * N + static_cast<size_t>(k1) * n2_eff + j2]
                           * H1_sqrt[static_cast<size_t>(k1) * n1 + c1];
                    }
                    A[static_cast<size_t>(r) * N + static_cast<size_t>(c1) * n2_eff + j2] = s;
                }
            }
        }

        // Unfold into bipartite matrix T [(m1*n1) x (m2_eff*n2_eff)]
        std::vector<double> T_unfold(static_cast<size_t>(dA) * dB, 0.0);
        for (uint32_t i1 = 0; i1 < m1; ++i1) {
            for (uint32_t i2 = 0; i2 < m2_eff; ++i2) {
                const uint32_t r = i1 * m2_eff + i2;
                for (uint32_t j1 = 0; j1 < n1; ++j1) {
                    for (uint32_t j2 = 0; j2 < n2_eff; ++j2) {
                        const uint32_t c = j1 * n2_eff + j2;
                        T_unfold[static_cast<size_t>(i1 * n1 + j1) * dB + (i2 * n2_eff + j2)] = A[static_cast<size_t>(r) * N + c];
                    }
                }
            }
        }

        // Exact whitened matricized SVD via AVX2 fast_thin_svd_f64
        auto svd = spectral::ops::detail::fast_thin_svd_f64(T_unfold.data(), dA, dB, chi);

        // Extract top-chi cores and un-whiten right axis of G1 by H1^{-1/2} and G2 by H2^{-1/2}
        std::vector<std::vector<float>> G1_modes(chi, std::vector<float>(dA, 0.0f));
        std::vector<std::vector<float>> G2_modes(chi, std::vector<float>(dB, 0.0f));
        std::vector<double> sv_chi(chi, 0.0);

        for (uint16_t a = 0; a < chi; ++a) {
            const double sv = (a < svd.K) ? svd.S[a] : 0.0;
            sv_chi[a] = sv;
            const double sq_sv = std::sqrt(std::max(sv, 0.0));
            const double* u_row = (a < svd.K) ? (svd.U_rows.data() + static_cast<size_t>(a) * dA) : nullptr;
            const double* v_row = (a < svd.K) ? (svd.V_rows.data() + static_cast<size_t>(a) * dB) : nullptr;
            if (!u_row || !v_row) continue;

            // Un-whiten G1[i1, :] = (u[i1, :] * sq_sv) * H1^{-1/2} (H1_inv symmetric => AVX2 dot_f64)
            for (uint32_t i1 = 0; i1 < m1; ++i1) {
                const double* u_i1 = u_row + static_cast<size_t>(i1) * n1;
                for (uint32_t j1 = 0; j1 < n1; ++j1) {
                    const double s = sq_sv * spectral::math::dot_f64(u_i1, H1_inv.data() + static_cast<size_t>(j1) * n1, n1);
                    G1_modes[a][static_cast<size_t>(i1) * n1 + j1] = static_cast<float>(s);
                }
            }
            // Un-whiten G2[i2, :] = (v[i2, :] * sq_sv) * H2^{-1/2} (H2_inv symmetric => AVX2 dot_f64)
            for (uint32_t i2 = 0; i2 < m2_eff; ++i2) {
                const double* v_i2 = v_row + static_cast<size_t>(i2) * n2_eff;
                for (uint32_t j2 = 0; j2 < n2_eff; ++j2) {
                    const double s = sq_sv * spectral::math::dot_f64(v_i2, H2_inv.data() + static_cast<size_t>(j2) * n2_eff, n2_eff);
                    G2_modes[a][static_cast<size_t>(i2) * n2_eff + j2] = static_cast<float>(s);
                }
            }
        }

        // Optional Plimpton-322 4-bit rational Givens disentangler on core2 (minimizing L4 peak-to-RMS across chi)
        if ((op.hdr.flags & 0x02u) != 0u && dB >= 2u && ncores == 2u) {
            op.disentangler_pairs = dB / 2u;
            op.disentangler_packed.assign((op.disentangler_pairs + 1u) / 2u, 0u);
            for (uint32_t p = 0; p < op.disentangler_pairs; ++p) {
                uint8_t best_idx = 0u;
                double best_l4 = 1e300;
                for (uint8_t li = 0u; li < 16u; ++li) {
                    const auto& g = spectral::simd::PLIMPTON322_GIVENS_LUT[li];
                    double l4 = 0.0;
                    for (uint16_t a = 0; a < chi; ++a) {
                        const double u = G2_modes[a][2u * p];
                        const double v = G2_modes[a][2u * p + 1u];
                        const double nu = g.c * u - g.s * v;
                        const double nv = g.s * u + g.c * v;
                        l4 += nu * nu * nu * nu + nv * nv * nv * nv;
                    }
                    if (l4 < best_l4) { best_l4 = l4; best_idx = li; }
                }
                if (p & 1u) op.disentangler_packed[p >> 1u] |= static_cast<uint8_t>((best_idx & 0x0Fu) << 4u);
                else        op.disentangler_packed[p >> 1u] |= (best_idx & 0x0Fu);

                const auto& g = spectral::simd::PLIMPTON322_GIVENS_LUT[best_idx];
                for (uint16_t a = 0; a < chi; ++a) {
                    const float u = G2_modes[a][2u * p];
                    const float v = G2_modes[a][2u * p + 1u];
                    G2_modes[a][2u * p]      = g.c * u - g.s * v;
                    G2_modes[a][2u * p + 1u] = g.s * u + g.c * v;
                }
            }
        }

        // 4. Reverse water-filling bit allocation across chi modes + OrthogonalTransformOp + QuantVecB
        double log_geom = 0.0;
        uint32_t nz = 0u;
        for (uint16_t a = 0; a < chi; ++a) {
            if (sv_chi[a] > 1e-12) { log_geom += std::log2(sv_chi[a] * sv_chi[a]); ++nz; }
        }
        const double mean_log = nz > 0u ? (log_geom / static_cast<double>(nz)) : 0.0;

        op.mode_desc_4b.assign((chi + 1u) / 2u, 0u);
        op.core1_q.resize(chi);

        OrthogonalTransformSpec spec1{cfg.ortho_backend, op.hdr.seed_bond, dA, {}};
        std::vector<float> scr1(std::max(32u, dA));
        bool any_rans = false;

        auto pick_bits = [&](uint16_t a) -> uint8_t {
            if (sv_chi[a] <= 1e-12) return 1u;
            const double b_f = static_cast<double>(cfg.avg_bits) + 0.5 * (std::log2(sv_chi[a] * sv_chi[a]) - mean_log);
            return static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::llround(b_f)), 1, 4));
        };

        if (ncores == 3u) {
            // Split each G2_modes[a] ([m2*m3, n2*n3]) into rank-1 outer core2[m2*n2] (x) core3[m3*n3]
            const uint32_t dB2 = static_cast<uint32_t>(m2) * n2;
            const uint32_t dB3 = static_cast<uint32_t>(op.m3) * op.n3;
            op.core2_q.resize(chi);
            op.core3_q.resize(chi);
            OrthogonalTransformSpec spec2{cfg.ortho_backend, op.hdr.seed_bond ^ spectral::simd::SPECTRAL_SPLITMIX_GAMMA, dB2, {}};
            OrthogonalTransformSpec spec3{cfg.ortho_backend, op.hdr.seed_bond ^ (2ULL * spectral::simd::SPECTRAL_SPLITMIX_GAMMA), dB3, {}};
            std::vector<float> scr2(std::max(32u, dB2)), scr3(std::max(32u, dB3));

            for (uint16_t a = 0; a < chi; ++a) {
                const uint8_t ba = pick_bits(a);
                const auto vmode = (cfg.allow_e8 && ba == 2u)
                    ? spectral::simd::VectorQuantMode::E8Lattice2b
                    : spectral::simd::VectorQuantMode::LloydMaxScalar;
                const uint8_t desc = static_cast<uint8_t>(((ba - 1u) & 0x03u) | ((static_cast<uint8_t>(vmode) & 0x03u) << 2u));
                if (a & 1u) op.mode_desc_4b[a >> 1u] |= static_cast<uint8_t>(desc << 4u);
                else        op.mode_desc_4b[a >> 1u] |= desc;

                std::vector<float> g1 = G1_modes[a];
                apply_orthogonal_forward(spec1, g1.data(), scr1.data());
                op.core1_q[a] = spectral::simd::quantize_vec_b(g1.data(), dA, ba, vmode, nullptr, cfg.try_rans16);
                if (op.core1_q[a].rans_compressed) any_rans = true;

                // Matricize G2_modes[a] as [dB2 x dB3] and extract top singular pair
                std::vector<double> T23(static_cast<size_t>(dB2) * dB3, 0.0);
                for (uint32_t i2 = 0; i2 < m2; ++i2) {
                    for (uint32_t i3 = 0; i3 < op.m3; ++i3) {
                        for (uint32_t j2 = 0; j2 < n2; ++j2) {
                            for (uint32_t j3 = 0; j3 < op.n3; ++j3) {
                                T23[static_cast<size_t>(i2 * n2 + j2) * dB3 + (i3 * op.n3 + j3)] =
                                    G2_modes[a][static_cast<size_t>(i2 * op.m3 + i3) * n2_eff + (j2 * op.n3 + j3)];
                            }
                        }
                    }
                }
                auto svd23 = spectral::ops::detail::fast_thin_svd_f64(T23.data(), dB2, dB3, 1u);
                std::vector<float> c2(dB2, 0.0f), c3(dB3, 0.0f);
                if (svd23.K > 0u) {
                    const double s23 = std::sqrt(std::max(svd23.S[0], 0.0));
                    for (uint32_t k = 0; k < dB2; ++k) c2[k] = static_cast<float>(svd23.U_rows[k] * s23);
                    for (uint32_t k = 0; k < dB3; ++k) c3[k] = static_cast<float>(svd23.V_rows[k] * s23);
                }
                apply_orthogonal_forward(spec2, c2.data(), scr2.data());
                apply_orthogonal_forward(spec3, c3.data(), scr3.data());
                op.core2_q[a] = spectral::simd::quantize_vec_b(c2.data(), dB2, ba, vmode, nullptr, cfg.try_rans16);
                op.core3_q[a] = spectral::simd::quantize_vec_b(c3.data(), dB3, ba, vmode, nullptr, cfg.try_rans16);
                if (op.core2_q[a].rans_compressed || op.core3_q[a].rans_compressed) any_rans = true;
            }
        } else {
            op.core2_q.resize(chi);
            OrthogonalTransformSpec spec2{cfg.ortho_backend, op.hdr.seed_bond ^ spectral::simd::SPECTRAL_SPLITMIX_GAMMA, dB, {}};
            std::vector<float> scr2(std::max(32u, dB));

            for (uint16_t a = 0; a < chi; ++a) {
                const uint8_t ba = pick_bits(a);
                const auto vmode = (cfg.allow_e8 && ba == 2u)
                    ? spectral::simd::VectorQuantMode::E8Lattice2b
                    : spectral::simd::VectorQuantMode::LloydMaxScalar;
                const uint8_t desc = static_cast<uint8_t>(((ba - 1u) & 0x03u) | ((static_cast<uint8_t>(vmode) & 0x03u) << 2u));
                if (a & 1u) op.mode_desc_4b[a >> 1u] |= static_cast<uint8_t>(desc << 4u);
                else        op.mode_desc_4b[a >> 1u] |= desc;

                std::vector<float> g1 = G1_modes[a];
                std::vector<float> g2 = G2_modes[a];
                apply_orthogonal_forward(spec1, g1.data(), scr1.data());
                apply_orthogonal_forward(spec2, g2.data(), scr2.data());

                op.core1_q[a] = spectral::simd::quantize_vec_b(g1.data(), dA, ba, vmode, nullptr, cfg.try_rans16);
                op.core2_q[a] = spectral::simd::quantize_vec_b(g2.data(), dB, ba, vmode, nullptr, cfg.try_rans16);
                if (op.core1_q[a].rans_compressed || op.core2_q[a].rans_compressed) any_rans = true;
            }
        }
        if (any_rans) op.hdr.flags |= 0x10u;

        // 5. Rebuild dequantized modes and run exact chi x chi Cholesky Gram refit under full Hp
        op.lambda_fp16.assign(chi, spectral::simd::float_to_f16(1.0f));
        op.rebuild_runtime_caches();

        if (chi > 0u) {
            // Reconstruct each rank-1 MPO slice W_hat^{(a)} in permuted coordinates, then solve:
            //   G_ab = tr(W^{(a)} Hp W^{(b)}^T),  rhs_a = tr(Wp Hp W^{(a)}^T)
            // Compute via B_a = W^{(a)} H^{1/2} or direct W^{(a)} Hp! Using direct Hp (or W^{(a)} * Hp):
            // Note: W^{(a)} is Kronecker rank-1: (G1_a (x) G2_a) => we can form Z_a [M x N] directly for small chi
            // and exploit exact inner products in f64.
            std::vector<std::vector<double>> WH_list(chi, std::vector<double>(static_cast<size_t>(M) * N, 0.0));
            std::vector<std::vector<double>> Wa_list(chi, std::vector<double>(static_cast<size_t>(M) * N, 0.0));
            auto build_slice = [&](size_t a_begin, size_t a_end, size_t) {
                for (size_t a = a_begin; a < a_end; ++a) {
                    const float* c1a = op.core1_f32.data() + a * dA;
                    const float* c2a = op.core2_f32.data() + a * dB;
                    double* Wa = Wa_list[a].data();
                    for (uint32_t i1 = 0; i1 < m1; ++i1) {
                        for (uint32_t i2 = 0; i2 < m2_eff; ++i2) {
                            const uint32_t r = i1 * m2_eff + i2;
                            const float* c2_row = c2a + static_cast<size_t>(i2) * n2_eff;
                            double* wa_row = Wa + static_cast<size_t>(r) * N;
                            for (uint32_t j1 = 0; j1 < n1; ++j1) {
                                const double g1v = c1a[static_cast<size_t>(i1) * n1 + j1];
                                const __m256d vg1 = _mm256_set1_pd(g1v);
                                double* dst = wa_row + static_cast<size_t>(j1) * n2_eff;
                                uint32_t j2 = 0;
                                for (; j2 + 4u <= n2_eff; j2 += 4u) {
                                    _mm256_storeu_pd(dst + j2, _mm256_mul_pd(vg1, _mm256_cvtps_pd(_mm_loadu_ps(c2_row + j2))));
                                }
                                for (; j2 < n2_eff; ++j2) dst[j2] = g1v * static_cast<double>(c2_row[j2]);
                            }
                        }
                    }
                    // WH_a = Wa * Hp (only if has_h; if !has_h then Hp == I so WH_a == Wa)
                    if (has_h) {
                        double* WHa = WH_list[a].data();
                        for (uint32_t r = 0; r < M; ++r) {
                            const double* wr = Wa + static_cast<size_t>(r) * N;
                            double* dst = WHa + static_cast<size_t>(r) * N;
                            for (uint32_t c = 0; c < N; ++c) {
                                dst[c] = spectral::math::dot_f64(wr, Hp.data() + static_cast<size_t>(c) * N, N);
                            }
                        }
                    } else {
                        WH_list[a] = Wa_list[a];
                    }
                }
            };
            if (chi >= 4u) {
                kernels::CCXThreadPool::global().parallel_for(chi, build_slice);
            } else {
                build_slice(0u, chi, 0u);
            }

            std::vector<double> G(static_cast<size_t>(chi) * chi, 0.0);
            std::vector<double> rhs(chi, 0.0);
            const size_t MN = static_cast<size_t>(M) * N;
            double trG = 0.0;
            for (uint16_t a = 0; a < chi; ++a) {
                rhs[a] = spectral::math::dot_f64(Wp.data(), WH_list[a].data(), MN);
                for (uint16_t b = a; b < chi; ++b) {
                    const double gab = spectral::math::dot_f64(Wa_list[a].data(), WH_list[b].data(), MN);
                    G[static_cast<size_t>(a) * chi + b] = gab;
                    G[static_cast<size_t>(b) * chi + a] = gab;
                }
                trG += G[static_cast<size_t>(a) * chi + a];
            }
            const double ridge = std::max(1e-10, 1e-6 * (trG / static_cast<double>(chi)));
            std::vector<double> L_chol;
            if (spectral::math::cholesky_f64(G.data(), chi, L_chol, ridge)) {
                std::vector<double> lam_opt(chi, 1.0);
                spectral::math::cholesky_solve_f64(L_chol.data(), chi, rhs.data(), 1u, lam_opt.data());
                for (uint16_t a = 0; a < chi; ++a) {
                    const float lf = static_cast<float>(std::clamp(lam_opt[a], -64.0, 64.0));
                    op.lambda_fp16[a] = spectral::simd::float_to_f16(lf);
                    op.lambda_f32[a] = spectral::simd::f16_to_float(op.lambda_fp16[a]);
                }
            }
        }
        return op;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        out.resize(sizeof(Mpo2WireHeader));
        std::memcpy(out.data(), &hdr, sizeof(Mpo2WireHeader));

        auto append_bytes = [&](const void* p, size_t n) {
            if (n == 0u) return;
            const size_t o = out.size();
            out.resize(o + n);
            std::memcpy(out.data() + o, p, n);
        };

        if (hdr.num_cores == 3u) {
            append_bytes(&m3, sizeof(uint16_t));
            append_bytes(&n3, sizeof(uint16_t));
        }

        if ((hdr.flags & 0x01u) != 0u) {
            const uint8_t perm_width = (hdr.m1 <= 256u && hdr.n1 <= 256u) ? 1u : 2u;
            append_bytes(&perm_width, 1u);
            if (perm_width == 1u) {
                for (uint16_t v : block_perm_r) { uint8_t b = static_cast<uint8_t>(v); append_bytes(&b, 1u); }
                for (uint16_t v : block_perm_c) { uint8_t b = static_cast<uint8_t>(v); append_bytes(&b, 1u); }
            } else {
                append_bytes(block_perm_r.data(), block_perm_r.size() * sizeof(uint16_t));
                append_bytes(block_perm_c.data(), block_perm_c.size() * sizeof(uint16_t));
            }
        }

        if ((hdr.flags & 0x02u) != 0u) {
            append_bytes(&disentangler_pairs, sizeof(uint32_t));
            append_bytes(disentangler_packed.data(), disentangler_packed.size());
        }

        append_bytes(lambda_fp16.data(), lambda_fp16.size() * sizeof(uint16_t));
        append_bytes(mode_desc_4b.data(), mode_desc_4b.size());

        for (const auto& qv : core1_q) mpo2_detail::write_quantvec_b(out, qv);
        for (const auto& qv : core2_q) mpo2_detail::write_quantvec_b(out, qv);
        if (hdr.num_cores == 3u) {
            for (const auto& qv : core3_q) mpo2_detail::write_quantvec_b(out, qv);
        }

        const uint32_t crc = mpo2_detail::crc32c_mpo2(out.data(), out.size());
        append_bytes(&crc, sizeof(uint32_t));
        return out;
    }

    size_t serialized_bytes() const noexcept {
        size_t sz = sizeof(Mpo2WireHeader);
        if (hdr.num_cores == 3u) sz += 4u;
        if ((hdr.flags & 0x01u) != 0u) {
            const size_t pw = (hdr.m1 <= 256u && hdr.n1 <= 256u) ? 1u : 2u;
            sz += 1u + (block_perm_r.size() + block_perm_c.size()) * pw;
        }
        if ((hdr.flags & 0x02u) != 0u) {
            sz += sizeof(uint32_t) + disentangler_packed.size();
        }
        sz += lambda_fp16.size() * sizeof(uint16_t) + mode_desc_4b.size();
        for (const auto& qv : core1_q) sz += 7u + qv.payload.size();
        for (const auto& qv : core2_q) sz += 7u + qv.payload.size();
        if (hdr.num_cores == 3u) {
            for (const auto& qv : core3_q) sz += 7u + qv.payload.size();
        }
        sz += sizeof(uint32_t); // CRC32C
        return sz;
    }

    static bool deserialize(const uint8_t* data, size_t nbytes, WhitenedMpoOp& out) {
        if (!data || nbytes < sizeof(Mpo2WireHeader) + sizeof(uint32_t)) return false;

        // Verify trailing Castagnoli CRC32C fail-closed
        uint32_t stored_crc = 0u;
        std::memcpy(&stored_crc, data + nbytes - sizeof(uint32_t), sizeof(uint32_t));
        const uint32_t calc_crc = mpo2_detail::crc32c_mpo2(data, nbytes - sizeof(uint32_t));
        if (stored_crc != calc_crc) return false;

        std::memcpy(&out.hdr, data, sizeof(Mpo2WireHeader));
        if (std::memcmp(out.hdr.magic, "MPO2", 4) != 0 || out.hdr.version != 2u) return false;
        if (out.hdr.num_cores != 2u && out.hdr.num_cores != 3u) return false;
        if (out.hdr.bond_dim == 0u || out.hdr.bond_dim > 512u) return false;

        const size_t body_end = nbytes - sizeof(uint32_t);
        size_t off = sizeof(Mpo2WireHeader);

        out.m3 = 1u; out.n3 = 1u;
        if (out.hdr.num_cores == 3u) {
            if (off + 4u > body_end) return false;
            std::memcpy(&out.m3, data + off, 2u); off += 2u;
            std::memcpy(&out.n3, data + off, 2u); off += 2u;
        }

        out.block_perm_r.clear();
        out.block_perm_c.clear();
        if ((out.hdr.flags & 0x01u) != 0u) {
            if (off + 1u > body_end) return false;
            const uint8_t pw = data[off++];
            if (pw != 1u && pw != 2u) return false;
            const size_t need = (static_cast<size_t>(out.hdr.m1) + out.hdr.n1) * pw;
            if (off + need > body_end) return false;
            out.block_perm_r.resize(out.hdr.m1);
            out.block_perm_c.resize(out.hdr.n1);
            if (pw == 1u) {
                for (uint16_t i = 0; i < out.hdr.m1; ++i) out.block_perm_r[i] = data[off++];
                for (uint16_t i = 0; i < out.hdr.n1; ++i) out.block_perm_c[i] = data[off++];
            } else {
                std::memcpy(out.block_perm_r.data(), data + off, out.hdr.m1 * sizeof(uint16_t));
                off += out.hdr.m1 * sizeof(uint16_t);
                std::memcpy(out.block_perm_c.data(), data + off, out.hdr.n1 * sizeof(uint16_t));
                off += out.hdr.n1 * sizeof(uint16_t);
            }
            for (uint16_t v : out.block_perm_r) if (v >= out.hdr.m1) return false;
            for (uint16_t v : out.block_perm_c) if (v >= out.hdr.n1) return false;
        }

        out.disentangler_pairs = 0u;
        out.disentangler_packed.clear();
        if ((out.hdr.flags & 0x02u) != 0u) {
            if (off + 4u > body_end) return false;
            std::memcpy(&out.disentangler_pairs, data + off, 4u); off += 4u;
            const size_t pbytes = (out.disentangler_pairs + 1u) / 2u;
            if (off + pbytes > body_end) return false;
            out.disentangler_packed.assign(data + off, data + off + pbytes);
            off += pbytes;
        }

        const uint16_t chi = out.hdr.bond_dim;
        const size_t lam_bytes = static_cast<size_t>(chi) * sizeof(uint16_t);
        const size_t desc_bytes = (chi + 1u) / 2u;
        if (off + lam_bytes + desc_bytes > body_end) return false;

        out.lambda_fp16.resize(chi);
        std::memcpy(out.lambda_fp16.data(), data + off, lam_bytes); off += lam_bytes;
        out.mode_desc_4b.resize(desc_bytes);
        std::memcpy(out.mode_desc_4b.data(), data + off, desc_bytes); off += desc_bytes;

        const uint32_t dA  = static_cast<uint32_t>(out.hdr.m1) * out.hdr.n1;
        const uint32_t dB2 = static_cast<uint32_t>(out.hdr.m2) * out.hdr.n2;
        const uint32_t dB3 = static_cast<uint32_t>(out.m3) * out.n3;

        out.core1_q.resize(chi);
        for (uint16_t a = 0; a < chi; ++a) {
            if (!mpo2_detail::read_quantvec_b(data, body_end, off, dA, out.core1_q[a])) return false;
        }
        out.core2_q.resize(chi);
        for (uint16_t a = 0; a < chi; ++a) {
            if (!mpo2_detail::read_quantvec_b(data, body_end, off, dB2, out.core2_q[a])) return false;
        }
        out.core3_q.clear();
        if (out.hdr.num_cores == 3u) {
            out.core3_q.resize(chi);
            for (uint16_t a = 0; a < chi; ++a) {
                if (!mpo2_detail::read_quantvec_b(data, body_end, off, dB3, out.core3_q[a])) return false;
            }
        }
        if (off != body_end) return false;

        out.rebuild_runtime_caches();
        return true;
    }

    // Reconstruct full [rows x cols] dense weight matrix (for KS-1, KS-3 & audit verification)
    void reconstruct(float* out_W) const {
        if (!out_W || rows == 0u || cols == 0u) return;
        std::fill_n(out_W, static_cast<size_t>(rows) * cols, 0.0f);
        const uint32_t m1 = hdr.m1, n1 = hdr.n1;
        const uint32_t m2_eff = (hdr.num_cores == 3u) ? static_cast<uint32_t>(hdr.m2) * m3 : hdr.m2;
        const uint32_t n2_eff = (hdr.num_cores == 3u) ? static_cast<uint32_t>(hdr.n2) * n3 : hdr.n2;
        const uint32_t dA = m1 * n1;
        const uint32_t dB = m2_eff * n2_eff;

        for (uint16_t a = 0; a < hdr.bond_dim; ++a) {
            const float lam = lambda_f32[a];
            const float* c1 = core1_f32.data() + static_cast<size_t>(a) * dA;
            const float* c2 = core2_f32.data() + static_cast<size_t>(a) * dB;
            for (uint32_t i1 = 0; i1 < m1; ++i1) {
                for (uint32_t i2 = 0; i2 < m2_eff; ++i2) {
                    const uint32_t r = full_perm_r[static_cast<size_t>(i1) * m2_eff + i2];
                    float* wr = out_W + static_cast<size_t>(r) * cols;
                    const float* c2_row = c2 + static_cast<size_t>(i2) * n2_eff;
                    for (uint32_t j1 = 0; j1 < n1; ++j1) {
                        const float l_g1 = lam * c1[static_cast<size_t>(i1) * n1 + j1];
                        const uint32_t base_c = full_perm_c[static_cast<size_t>(j1) * n2_eff];
                        float* dst = wr + base_c;
                        const __m256 vlg1 = _mm256_set1_ps(l_g1);
                        uint32_t j2 = 0;
                        for (; j2 + 8u <= n2_eff; j2 += 8u) {
                            _mm256_storeu_ps(dst + j2, _mm256_fmadd_ps(vlg1, _mm256_loadu_ps(c2_row + j2), _mm256_loadu_ps(dst + j2)));
                        }
                        for (; j2 < n2_eff; ++j2) dst[j2] += l_g1 * c2_row[j2];
                    }
                }
            }
        }
    }
};

// Scalar reference MPO2 GEMV contraction (for exact CPU-reference-first verification)
inline void mpo2_gemv_scalar_ref(
    const WhitenedMpoOp& op, const float* x_in, float* y_out)
{
    if (!x_in || !y_out || op.rows == 0u || op.cols == 0u) return;
    const uint32_t m1 = op.hdr.m1, n1 = op.hdr.n1;
    const uint32_t m2_eff = (op.hdr.num_cores == 3u) ? static_cast<uint32_t>(op.hdr.m2) * op.m3 : op.hdr.m2;
    const uint32_t n2_eff = (op.hdr.num_cores == 3u) ? static_cast<uint32_t>(op.hdr.n2) * op.n3 : op.hdr.n2;
    const uint32_t chi = op.hdr.bond_dim;
    const uint32_t dA = m1 * n1;
    const uint32_t dB = m2_eff * n2_eff;

    std::vector<float> x_perm(op.cols);
    for (uint32_t c = 0; c < op.cols; ++c) x_perm[c] = x_in[op.full_perm_c[c]];

    std::vector<double> T(static_cast<size_t>(chi) * m2_eff * n1, 0.0);
    for (uint32_t a = 0; a < chi; ++a) {
        const float* c2 = op.core2_f32.data() + static_cast<size_t>(a) * dB;
        const double lam = static_cast<double>(op.lambda_f32[a]);
        for (uint32_t i2 = 0; i2 < m2_eff; ++i2) {
            const float* c2_row = c2 + static_cast<size_t>(i2) * n2_eff;
            for (uint32_t j1 = 0; j1 < n1; ++j1) {
                const float* xp = x_perm.data() + static_cast<size_t>(j1) * n2_eff;
                double s = 0.0;
                for (uint32_t j2 = 0; j2 < n2_eff; ++j2) s += static_cast<double>(c2_row[j2]) * xp[j2];
                T[(static_cast<size_t>(a) * m2_eff + i2) * n1 + j1] = lam * s;
            }
        }
    }

    for (uint32_t i1 = 0; i1 < m1; ++i1) {
        for (uint32_t i2 = 0; i2 < m2_eff; ++i2) {
            double acc = 0.0;
            for (uint32_t a = 0; a < chi; ++a) {
                const float* c1 = op.core1_f32.data() + static_cast<size_t>(a) * dA + static_cast<size_t>(i1) * n1;
                const double* Ta = T.data() + (static_cast<size_t>(a) * m2_eff + i2) * n1;
                for (uint32_t j1 = 0; j1 < n1; ++j1) acc += static_cast<double>(c1[j1]) * Ta[j1];
            }
            y_out[op.full_perm_r[static_cast<size_t>(i1) * m2_eff + i2]] = static_cast<float>(acc);
        }
    }
}

// Zen+ AVX2 MPO2 GEMV contraction (zero heap allocs when caller passes scratch_buf of size >= cols + chi*m2_eff*n1 + m1*m2_eff)
inline void mpo2_gemv_avx2(
    const WhitenedMpoOp& op, const float* __restrict x_in, float* __restrict y_out,
    float* __restrict scratch_buf = nullptr)
{
    if (!x_in || !y_out || op.rows == 0u || op.cols == 0u) return;
    const uint32_t m1 = op.hdr.m1, n1 = op.hdr.n1;
    const uint32_t m2_eff = (op.hdr.num_cores == 3u) ? static_cast<uint32_t>(op.hdr.m2) * op.m3 : op.hdr.m2;
    const uint32_t n2_eff = (op.hdr.num_cores == 3u) ? static_cast<uint32_t>(op.hdr.n2) * op.n3 : op.hdr.n2;
    const uint32_t chi = op.hdr.bond_dim;
    const uint32_t dA = m1 * n1;
    const uint32_t dB = m2_eff * n2_eff;

    const size_t t_len = static_cast<size_t>(chi) * m2_eff * n1;
    const size_t need = op.cols + t_len + op.rows;
    std::vector<float> local_scr;
    float* scr = scratch_buf;
    if (!scr) {
        local_scr.resize(need);
        scr = local_scr.data();
    }

    float* x_perm = scr;
    float* T      = x_perm + op.cols;
    float* y_perm = T + t_len;

    if ((op.hdr.flags & 0x01u) != 0u) {
        for (uint32_t j1 = 0; j1 < n1; ++j1) {
            std::memcpy(x_perm + static_cast<size_t>(j1) * n2_eff,
                        x_in + static_cast<size_t>(op.block_perm_c[j1]) * n2_eff,
                        n2_eff * sizeof(float));
        }
    } else {
        std::memcpy(x_perm, x_in, op.cols * sizeof(float));
    }

    // Stage 1: T[a, i2, j1] = lambda[a] * dot(core2[a, i2, :], x_perm[j1, :])
    for (uint32_t a = 0; a < chi; ++a) {
        const float* c2 = op.core2_f32.data() + static_cast<size_t>(a) * dB;
        const float lam = op.lambda_f32[a];
        for (uint32_t i2 = 0; i2 < m2_eff; ++i2) {
            const float* c2_row = c2 + static_cast<size_t>(i2) * n2_eff;
            float* t_dst = T + (static_cast<size_t>(a) * m2_eff + i2) * n1;
            for (uint32_t j1 = 0; j1 < n1; ++j1) {
                t_dst[j1] = lam * spectral::simd::dot_f32_avx2(c2_row, x_perm + static_cast<size_t>(j1) * n2_eff, n2_eff);
            }
        }
    }

    // Stage 2: y_perm[i1, i2] = sum_a dot(core1[a, i1, :], T[a, i2, :])
    std::fill_n(y_perm, op.rows, 0.0f);
    for (uint32_t i1 = 0; i1 < m1; ++i1) {
        float* yp = y_perm + static_cast<size_t>(i1) * m2_eff;
        for (uint32_t a = 0; a < chi; ++a) {
            const float* c1 = op.core1_f32.data() + static_cast<size_t>(a) * dA + static_cast<size_t>(i1) * n1;
            const float* Ta = T + static_cast<size_t>(a) * m2_eff * n1;
            for (uint32_t i2 = 0; i2 < m2_eff; ++i2) {
                yp[i2] += spectral::simd::dot_f32_avx2(c1, Ta + static_cast<size_t>(i2) * n1, n1);
            }
        }
    }

    if ((op.hdr.flags & 0x01u) != 0u) {
        for (uint32_t i1 = 0; i1 < m1; ++i1) {
            std::memcpy(y_out + static_cast<size_t>(op.block_perm_r[i1]) * m2_eff,
                        y_perm + static_cast<size_t>(i1) * m2_eff,
                        m2_eff * sizeof(float));
        }
    } else {
        std::memcpy(y_out, y_perm, op.rows * sizeof(float));
    }
}

} // namespace spectral::ops
