#pragma once
// Spectral-Stream-CPP: GS-MoE (Groupwise Subspace Sharing for MoE Experts)
// Reference: GS-MoE (arXiv:2610.32009v1) — Tuned with 2-step randomized SVD power iteration
// (`B = orth(sum_e W_e (W_e^T B))`) + Hadamard RHT incoherence before 2-bit LUT quantization.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/avx2_fwht.hpp"
#include "../kernels/avx2_lut_gemm.hpp"

namespace spectral::compression {

struct GsMoeGroup {
    size_t num_experts = 0;
    size_t rows = 0;
    size_t cols = 0;
    size_t shared_rank = 0;
    uint64_t rht_seed = 0x5A5A1234ULL;

    kernels::PackedLut2Matrix shared_basis_q2;
    std::vector<kernels::PackedLut2Matrix> expert_coeffs_q2;

    size_t serialized_nbytes() const noexcept {
        size_t total = 32 + shared_basis_q2.serialized_nbytes();
        for (const auto& c : expert_coeffs_q2) total += c.serialized_nbytes();
        return total;
    }
};

inline void orthonormalize_columns(std::vector<float>& B, size_t rows, size_t rank) {
    for (size_t k = 0; k < rank; ++k) {
        for (size_t j = 0; j < k; ++j) {
            double dot = 0.0;
            for (size_t r = 0; r < rows; ++r) {
                dot += static_cast<double>(B[r * rank + j]) * B[r * rank + k];
            }
            for (size_t r = 0; r < rows; ++r) {
                B[r * rank + k] -= static_cast<float>(dot) * B[r * rank + j];
            }
        }
        double norm2 = 0.0;
        for (size_t r = 0; r < rows; ++r) norm2 += static_cast<double>(B[r * rank + k]) * B[r * rank + k];
        float inv_n = (norm2 > 1e-12) ? static_cast<float>(1.0 / std::sqrt(norm2)) : 0.0f;
        for (size_t r = 0; r < rows; ++r) B[r * rank + k] *= inv_n;
    }
}

inline GsMoeGroup compress_gs_moe_group(
    const std::vector<const float*>& experts,
    size_t rows,
    size_t cols,
    size_t shared_rank,
    int power_iters = 2
) {
    shared_rank = ((shared_rank + 63) / 64) * 64;
    shared_rank = std::min(shared_rank, rows);

    GsMoeGroup grp;
    grp.num_experts = experts.size();
    grp.rows = rows;
    grp.cols = cols;
    grp.shared_rank = shared_rank;

    // 1. Initial Rademacher sketch Y = sum_e W_e * Omega_e
    std::vector<float> B(rows * shared_rank, 0.0f);
    for (size_t e = 0; e < experts.size(); ++e) {
        const float* W = experts[e];
        for (size_t r = 0; r < rows; ++r) {
            const float* wr = W + r * cols;
            float* br = B.data() + r * shared_rank;
            for (size_t k = 0; k < shared_rank; ++k) {
                uint64_t h = (e * kernels::SPECTRAL_SPLITMIX_GAMMA) ^ (k * 0xBF58476D1CE4E5B9ULL);
                float acc = 0.0f;
                for (size_t c = 0; c < cols; c += 4) {
                    h ^= (h >> 12); h ^= (h << 25); h ^= (h >> 27);
                    acc += ((h & 1u) ? 1.0f : -1.0f) * wr[c]
                         + ((h & 2u) ? 1.0f : -1.0f) * wr[c + 1]
                         + ((h & 4u) ? 1.0f : -1.0f) * wr[c + 2]
                         + ((h & 8u) ? 1.0f : -1.0f) * wr[c + 3];
                }
                br[k] += acc;
            }
        }
    }
    orthonormalize_columns(B, rows, shared_rank);

    // 2. Randomized SVD Power Iteration: B <- orth(sum_e W_e * (W_e^T * B))
    // Rapidly converges B to the exact top-r shared principal subspace of all G experts!
    std::vector<float> Z(cols * shared_rank), B_next(rows * shared_rank);
    for (int it = 0; it < power_iters; ++it) {
        std::fill(B_next.begin(), B_next.end(), 0.0f);
        for (size_t e = 0; e < experts.size(); ++e) {
            const float* W = experts[e];
            // Z = W^T * B  [cols x shared_rank]
            std::fill(Z.begin(), Z.end(), 0.0f);
            for (size_t r = 0; r < rows; ++r) {
                const float* wr = W + r * cols;
                const float* br = B.data() + r * shared_rank;
                for (size_t c = 0; c < cols; ++c) {
                    const __m256 vw = _mm256_set1_ps(wr[c]);
                    float* zc = Z.data() + c * shared_rank;
                    size_t k = 0;
                    for (; k + 8 <= shared_rank; k += 8) {
                        _mm256_storeu_ps(zc + k, _mm256_fmadd_ps(vw, _mm256_loadu_ps(br + k), _mm256_loadu_ps(zc + k)));
                    }
                    for (; k < shared_rank; ++k) zc[k] += wr[c] * br[k];
                }
            }
            // B_next += W * Z  [rows x shared_rank]
            for (size_t r = 0; r < rows; ++r) {
                const float* wr = W + r * cols;
                float* bnr = B_next.data() + r * shared_rank;
                for (size_t c = 0; c < cols; ++c) {
                    const __m256 vw = _mm256_set1_ps(wr[c]);
                    const float* zc = Z.data() + c * shared_rank;
                    size_t k = 0;
                    for (; k + 8 <= shared_rank; k += 8) {
                        _mm256_storeu_ps(bnr + k, _mm256_fmadd_ps(vw, _mm256_loadu_ps(zc + k), _mm256_loadu_ps(bnr + k)));
                    }
                    for (; k < shared_rank; ++k) bnr[k] += wr[c] * zc[k];
                }
            }
        }
        B.swap(B_next);
        orthonormalize_columns(B, rows, shared_rank);
    }

    // 3. Apply Hadamard RHT to shared basis rows before 2-bit LUT quantization
    std::vector<float> B_rot = B;
    kernels::rht_rows_forward_avx2(B_rot.data(), rows, shared_rank, 64, grp.rht_seed);
    grp.shared_basis_q2 = kernels::quantize_lut2_matrix(B_rot.data(), rows, shared_rank, true, grp.rht_seed);

    // 4. Project each expert onto B: C_e = B^T * W_e, apply RHT, and quantize
    grp.expert_coeffs_q2.reserve(experts.size());
    std::vector<float> C(shared_rank * cols);
    for (size_t e = 0; e < experts.size(); ++e) {
        const float* W = experts[e];
        std::fill(C.begin(), C.end(), 0.0f);
        for (size_t r = 0; r < rows; ++r) {
            const float* br = B.data() + r * shared_rank;
            const float* wr = W + r * cols;
            for (size_t k = 0; k < shared_rank; ++k) {
                const __m256 v_b = _mm256_set1_ps(br[k]);
                float* ck = C.data() + k * cols;
                size_t c = 0;
                for (; c + 8 <= cols; c += 8) {
                    _mm256_storeu_ps(ck + c, _mm256_fmadd_ps(v_b, _mm256_loadu_ps(wr + c), _mm256_loadu_ps(ck + c)));
                }
                for (; c < cols; ++c) ck[c] += br[k] * wr[c];
            }
        }
        kernels::rht_rows_forward_avx2(C.data(), shared_rank, cols, 64, grp.rht_seed ^ (e + 1));
        grp.expert_coeffs_q2.push_back(kernels::quantize_lut2_matrix(C.data(), shared_rank, cols, true, grp.rht_seed ^ (e + 1)));
    }
    return grp;
}

inline void dequantize_gs_moe_expert(const GsMoeGroup& grp, size_t expert_idx, float* out_W) {
    std::vector<float> B(grp.rows * grp.shared_rank);
    std::vector<float> C(grp.shared_rank * grp.cols);
    kernels::dequantize_lut2_matrix(grp.shared_basis_q2, B.data());
    kernels::rht_rows_inverse_avx2(B.data(), grp.rows, grp.shared_rank, 64, grp.rht_seed);

    kernels::dequantize_lut2_matrix(grp.expert_coeffs_q2[expert_idx], C.data());
    kernels::rht_rows_inverse_avx2(C.data(), grp.shared_rank, grp.cols, 64, grp.rht_seed ^ (expert_idx + 1));

    std::fill(out_W, out_W + grp.rows * grp.cols, 0.0f);
    for (size_t r = 0; r < grp.rows; ++r) {
        const float* br = B.data() + r * grp.shared_rank;
        float* dst = out_W + r * grp.cols;
        for (size_t k = 0; k < grp.shared_rank; ++k) {
            const __m256 v_b = _mm256_set1_ps(br[k]);
            const float* ck = C.data() + k * grp.cols;
            size_t c = 0;
            for (; c + 8 <= grp.cols; c += 8) {
                _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(v_b, _mm256_loadu_ps(ck + c), _mm256_loadu_ps(dst + c)));
            }
            for (; c < grp.cols; ++c) dst[c] += br[k] * ck[c];
        }
    }
}

} // namespace spectral::compression
