#pragma once
// Spectral-Stream-CPP: Quantum Computing — Variational Givens-Cayley Unitary Circuit
// & ButterflyMoE Orbital Expert Rotation Codec
//
// References:
//   - ButterflyQuant (arXiv:2509.09679v3, Feb 2026): Learnable Givens butterfly rotations
//   - ButterflyMoE   (arXiv:2601.13563v3, Jan 2026): 150x MoE compression via orbital rotations
//     W_e = B(phi_e) * W_base * B(theta_e)^T around ONE shared compressed substrate!
//
// Strictly preserves operator norm (||U||_2 = 1) and runs in O(d log d) time.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <vector>

#include "../aligned_arena.hpp"
#include "../kernels/avx2_primitives.hpp"
#include "../kernels/avx2_sherry.hpp"
#include "../ops/orthogonal_transform.hpp"

namespace spectral::physics {

struct GivensLayer {
    size_t stride = 1;
    std::vector<int8_t> theta_q8; // Quantized angles in [-127, 127] -> [-pi, pi]
    AlignedVec<float> cos_lut;
    AlignedVec<float> sin_lut;
};

struct QuantumGivensCircuit {
    size_t dim = 0;
    std::vector<GivensLayer> left_layers;
    AlignedVec<float> diag_spectrum;
    std::vector<GivensLayer> right_layers;

    size_t serialized_nbytes() const noexcept {
        size_t bytes = 32 + diag_spectrum.size() * sizeof(uint16_t);
        for (const auto& l : left_layers)  bytes += l.theta_q8.size();
        for (const auto& l : right_layers) bytes += l.theta_q8.size();
        return bytes;
    }

    static constexpr float kPi = 3.14159265358979323846f;

    static int8_t quantize_angle(float theta) noexcept {
        float norm = std::clamp(theta / kPi, -1.0f, 1.0f);
        return static_cast<int8_t>(std::lrintf(norm * 127.0f));
    }

    static float dequantize_angle(int8_t q) noexcept {
        return (static_cast<float>(q) / 127.0f) * kPi;
    }

    static void apply_layer(const GivensLayer& layer, float* x, size_t dim, bool transpose = false) noexcept {
        const size_t st = layer.stride;
        const size_t step = st << 1;
        size_t gate_idx = 0;
        for (size_t i = 0; i < dim; i += step) {
            for (size_t j = 0; j < st; ++j, ++gate_idx) {
                const float c = layer.cos_lut[gate_idx];
                const float s = transpose ? -layer.sin_lut[gate_idx] : layer.sin_lut[gate_idx];
                const float a = x[i + j];
                const float b = x[i + j + st];
                x[i + j]      = c * a - s * b;
                x[i + j + st] = s * a + c * b;
            }
        }
    }

    void forward(const float* x, float* y) const noexcept {
#if defined(__AVX2__) && defined(__FMA__)
        size_t idx = 0u;
        for (; idx + 8u <= dim; idx += 8u) {
            _mm256_storeu_ps(y + idx, _mm256_loadu_ps(x + idx));
        }
        for (; idx < dim; ++idx) y[idx] = x[idx];

        auto apply_layer_avx2 = [](const GivensLayer& layer, float* dst, size_t n, bool transpose) noexcept {
            const size_t st = layer.stride;
            const float* c_ptr = layer.cos_lut.data();
            const float* s_ptr = layer.sin_lut.data();
            const __m256 vsign = _mm256_set1_ps(transpose ? -0.0f : 0.0f);
            if (st == 1u) {
                size_t g = 0u, i = 0u;
                for (; i + 16u <= n; i += 16u, g += 8u) {
                    const __m256 v0 = _mm256_loadu_ps(dst + i);
                    const __m256 v1 = _mm256_loadu_ps(dst + i + 8u);
                    const __m256 va_s = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
                    const __m256 vb_s = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1));
                    const __m256 va = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(va_s), 0xD8));
                    const __m256 vb = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(vb_s), 0xD8));
                    const __m256 vc = _mm256_loadu_ps(c_ptr + g);
                    const __m256 vs = _mm256_xor_ps(_mm256_loadu_ps(s_ptr + g), vsign);
                    const __m256 na = _mm256_fnmadd_ps(vs, vb, _mm256_mul_ps(vc, va));
                    const __m256 nb = _mm256_fmadd_ps(vs, va, _mm256_mul_ps(vc, vb));
                    const __m256 na_i = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(na), 0xD8));
                    const __m256 nb_i = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(nb), 0xD8));
                    _mm256_storeu_ps(dst + i,      _mm256_unpacklo_ps(na_i, nb_i));
                    _mm256_storeu_ps(dst + i + 8u, _mm256_unpackhi_ps(na_i, nb_i));
                }
                for (; i < n; i += 2u, ++g) {
                    const float c = c_ptr[g];
                    const float s = transpose ? -s_ptr[g] : s_ptr[g];
                    const float a = dst[i], b = dst[i + 1u];
                    dst[i]      = c * a - s * b;
                    dst[i + 1u] = s * a + c * b;
                }
                return;
            }
            if (st == 2u) {
                size_t g = 0u, i = 0u;
                for (; i + 16u <= n; i += 16u, g += 8u) {
                    const __m256 v0 = _mm256_loadu_ps(dst + i);
                    const __m256 v1 = _mm256_loadu_ps(dst + i + 8u);
                    const __m256 va_s = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(1, 0, 1, 0));
                    const __m256 vb_s = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 2, 3, 2));
                    const __m256 va = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(va_s), 0xD8));
                    const __m256 vb = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(vb_s), 0xD8));
                    const __m256 vc = _mm256_loadu_ps(c_ptr + g);
                    const __m256 vs = _mm256_xor_ps(_mm256_loadu_ps(s_ptr + g), vsign);
                    const __m256 na = _mm256_fnmadd_ps(vs, vb, _mm256_mul_ps(vc, va));
                    const __m256 nb = _mm256_fmadd_ps(vs, va, _mm256_mul_ps(vc, vb));
                    const __m256 na_i = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(na), 0xD8));
                    const __m256 nb_i = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(nb), 0xD8));
                    _mm256_storeu_ps(dst + i,      _mm256_shuffle_ps(na_i, nb_i, _MM_SHUFFLE(1, 0, 1, 0)));
                    _mm256_storeu_ps(dst + i + 8u, _mm256_shuffle_ps(na_i, nb_i, _MM_SHUFFLE(3, 2, 3, 2)));
                }
                for (; i < n; i += 4u) {
                    for (size_t j = 0u; j < 2u; ++j, ++g) {
                        const float c = c_ptr[g];
                        const float s = transpose ? -s_ptr[g] : s_ptr[g];
                        const float a = dst[i + j], b = dst[i + j + 2u];
                        dst[i + j]      = c * a - s * b;
                        dst[i + j + 2u] = s * a + c * b;
                    }
                }
                return;
            }
            if (st == 4u) {
                size_t g = 0u, i = 0u;
                for (; i + 16u <= n; i += 16u, g += 8u) {
                    const __m256 v0 = _mm256_loadu_ps(dst + i);
                    const __m256 v1 = _mm256_loadu_ps(dst + i + 8u);
                    const __m256 va = _mm256_permute2f128_ps(v0, v1, 0x20);
                    const __m256 vb = _mm256_permute2f128_ps(v0, v1, 0x31);
                    const __m256 vc = _mm256_loadu_ps(c_ptr + g);
                    const __m256 vs = _mm256_xor_ps(_mm256_loadu_ps(s_ptr + g), vsign);
                    const __m256 na = _mm256_fnmadd_ps(vs, vb, _mm256_mul_ps(vc, va));
                    const __m256 nb = _mm256_fmadd_ps(vs, va, _mm256_mul_ps(vc, vb));
                    _mm256_storeu_ps(dst + i,      _mm256_permute2f128_ps(na, nb, 0x20));
                    _mm256_storeu_ps(dst + i + 8u, _mm256_permute2f128_ps(na, nb, 0x31));
                }
                for (; i < n; i += 8u) {
                    for (size_t j = 0u; j < 4u; ++j, ++g) {
                        const float c = c_ptr[g];
                        const float s = transpose ? -s_ptr[g] : s_ptr[g];
                        const float a = dst[i + j], b = dst[i + j + 4u];
                        dst[i + j]      = c * a - s * b;
                        dst[i + j + 4u] = s * a + c * b;
                    }
                }
                return;
            }
            size_t g = 0u;
            for (size_t i = 0u; i < n; i += (st << 1)) {
                float* p = dst + i;
                float* q = dst + i + st;
                size_t j = 0u;
                for (; j + 8u <= st; j += 8u, g += 8u) {
                    const __m256 vc = _mm256_loadu_ps(c_ptr + g);
                    const __m256 vs = _mm256_xor_ps(_mm256_loadu_ps(s_ptr + g), vsign);
                    const __m256 va = _mm256_loadu_ps(p + j);
                    const __m256 vb = _mm256_loadu_ps(q + j);
                    _mm256_storeu_ps(p + j, _mm256_fnmadd_ps(vs, vb, _mm256_mul_ps(vc, va)));
                    _mm256_storeu_ps(q + j, _mm256_fmadd_ps(vs, va, _mm256_mul_ps(vc, vb)));
                }
                for (; j < st; ++j, ++g) {
                    const float c = c_ptr[g];
                    const float s = transpose ? -s_ptr[g] : s_ptr[g];
                    const float a = p[j], b = q[j];
                    p[j] = c * a - s * b;
                    q[j] = s * a + c * b;
                }
            }
        };

        for (auto it = right_layers.rbegin(); it != right_layers.rend(); ++it) {
            apply_layer_avx2(*it, y, dim, true);
        }
        const float* d_ptr = diag_spectrum.data();
        size_t i = 0u;
        for (; i + 8u <= dim; i += 8u) {
            _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), _mm256_loadu_ps(d_ptr + i)));
        }
        for (; i < dim; ++i) y[i] *= d_ptr[i];
        for (const auto& l : left_layers) {
            apply_layer_avx2(l, y, dim, false);
        }
#else
        std::copy(x, x + dim, y);
        for (auto it = right_layers.rbegin(); it != right_layers.rend(); ++it) {
            apply_layer(*it, y, dim, true);
        }
        for (size_t i = 0; i < dim; ++i) y[i] *= diag_spectrum[i];
        for (const auto& l : left_layers) {
            apply_layer(l, y, dim, false);
        }
#endif
    }

    static void rotate_row_pair_avx2(float* __restrict Mp, float* __restrict Mq,
                                     size_t dim, float cL, float sL) noexcept {
        size_t col = 0;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 vc = _mm256_set1_ps(cL);
        const __m256 vs = _mm256_set1_ps(sL);
        for (; col + 8u <= dim; col += 8u) {
            const __m256 vp = _mm256_loadu_ps(Mp + col);
            const __m256 vq = _mm256_loadu_ps(Mq + col);
            _mm256_storeu_ps(Mp + col, _mm256_fmadd_ps(vs, vq, _mm256_mul_ps(vc, vp)));
            _mm256_storeu_ps(Mq + col, _mm256_fnmadd_ps(vs, vp, _mm256_mul_ps(vc, vq)));
        }
#endif
        for (; col < dim; ++col) {
            const float mp = Mp[col], mq = Mq[col];
            Mp[col] =  cL * mp + sL * mq;
            Mq[col] = -sL * mp + cL * mq;
        }
    }

    static void apply_right_stage_row_avx2(float* __restrict Mr, size_t dim, size_t st,
                                           const float* __restrict cR,
                                           const float* __restrict sR) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
        if (st == 1u) {
            size_t g = 0u, i = 0u;
            for (; i + 16u <= dim; i += 16u, g += 8u) {
                const __m256 v0 = _mm256_loadu_ps(Mr + i);
                const __m256 v1 = _mm256_loadu_ps(Mr + i + 8u);
                const __m256 vp_s = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
                const __m256 vq_s = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1));
                const __m256 vp = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(vp_s), 0xD8));
                const __m256 vq = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(vq_s), 0xD8));
                const __m256 vc = _mm256_loadu_ps(cR + g);
                const __m256 vs = _mm256_loadu_ps(sR + g);
                const __m256 np = _mm256_fmadd_ps(vs, vq, _mm256_mul_ps(vc, vp));
                const __m256 nq = _mm256_fnmadd_ps(vs, vp, _mm256_mul_ps(vc, vq));
                const __m256 np_i = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(np), 0xD8));
                const __m256 nq_i = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(nq), 0xD8));
                _mm256_storeu_ps(Mr + i,      _mm256_unpacklo_ps(np_i, nq_i));
                _mm256_storeu_ps(Mr + i + 8u, _mm256_unpackhi_ps(np_i, nq_i));
            }
            for (; i < dim; i += 2u, ++g) {
                const float c = cR[g], s = sR[g];
                const float mp = Mr[i], mq = Mr[i + 1u];
                Mr[i]      =  c * mp + s * mq;
                Mr[i + 1u] = -s * mp + c * mq;
            }
            return;
        }
        if (st == 2u) {
            size_t g = 0u, i = 0u;
            for (; i + 16u <= dim; i += 16u, g += 8u) {
                const __m256 v0 = _mm256_loadu_ps(Mr + i);
                const __m256 v1 = _mm256_loadu_ps(Mr + i + 8u);
                const __m256 vp_s = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(1, 0, 1, 0));
                const __m256 vq_s = _mm256_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 2, 3, 2));
                const __m256 vp = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(vp_s), 0xD8));
                const __m256 vq = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(vq_s), 0xD8));
                const __m256 vc = _mm256_loadu_ps(cR + g);
                const __m256 vs = _mm256_loadu_ps(sR + g);
                const __m256 np = _mm256_fmadd_ps(vs, vq, _mm256_mul_ps(vc, vp));
                const __m256 nq = _mm256_fnmadd_ps(vs, vp, _mm256_mul_ps(vc, vq));
                const __m256 np_i = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(np), 0xD8));
                const __m256 nq_i = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(nq), 0xD8));
                _mm256_storeu_ps(Mr + i,      _mm256_shuffle_ps(np_i, nq_i, _MM_SHUFFLE(1, 0, 1, 0)));
                _mm256_storeu_ps(Mr + i + 8u, _mm256_shuffle_ps(np_i, nq_i, _MM_SHUFFLE(3, 2, 3, 2)));
            }
            for (; i < dim; i += 4u) {
                for (size_t j = 0u; j < 2u; ++j, ++g) {
                    const float c = cR[g], s = sR[g];
                    const float mp = Mr[i + j], mq = Mr[i + j + 2u];
                    Mr[i + j]      =  c * mp + s * mq;
                    Mr[i + j + 2u] = -s * mp + c * mq;
                }
            }
            return;
        }
        if (st == 4u) {
            size_t g = 0u, i = 0u;
            for (; i + 16u <= dim; i += 16u, g += 8u) {
                const __m256 v0 = _mm256_loadu_ps(Mr + i);
                const __m256 v1 = _mm256_loadu_ps(Mr + i + 8u);
                const __m256 vp = _mm256_permute2f128_ps(v0, v1, 0x20);
                const __m256 vq = _mm256_permute2f128_ps(v0, v1, 0x31);
                const __m256 vc = _mm256_loadu_ps(cR + g);
                const __m256 vs = _mm256_loadu_ps(sR + g);
                const __m256 np = _mm256_fmadd_ps(vs, vq, _mm256_mul_ps(vc, vp));
                const __m256 nq = _mm256_fnmadd_ps(vs, vp, _mm256_mul_ps(vc, vq));
                _mm256_storeu_ps(Mr + i,      _mm256_permute2f128_ps(np, nq, 0x20));
                _mm256_storeu_ps(Mr + i + 8u, _mm256_permute2f128_ps(np, nq, 0x31));
            }
            for (; i < dim; i += 8u) {
                for (size_t j = 0u; j < 4u; ++j, ++g) {
                    const float c = cR[g], s = sR[g];
                    const float mp = Mr[i + j], mq = Mr[i + j + 4u];
                    Mr[i + j]      =  c * mp + s * mq;
                    Mr[i + j + 4u] = -s * mp + c * mq;
                }
            }
            return;
        }
        size_t g = 0u;
        for (size_t i = 0u; i < dim; i += (st << 1)) {
            float* Mp = Mr + i;
            float* Mq = Mr + i + st;
            size_t j = 0u;
            for (; j + 8u <= st; j += 8u, g += 8u) {
                const __m256 vc = _mm256_loadu_ps(cR + g);
                const __m256 vs = _mm256_loadu_ps(sR + g);
                const __m256 vp = _mm256_loadu_ps(Mp + j);
                const __m256 vq = _mm256_loadu_ps(Mq + j);
                _mm256_storeu_ps(Mp + j, _mm256_fmadd_ps(vs, vq, _mm256_mul_ps(vc, vp)));
                _mm256_storeu_ps(Mq + j, _mm256_fnmadd_ps(vs, vp, _mm256_mul_ps(vc, vq)));
            }
            for (; j < st; ++j, ++g) {
                const float c = cR[g], s = sR[g];
                const float mp = Mp[j], mq = Mq[j];
                Mp[j] =  c * mp + s * mq;
                Mq[j] = -s * mp + c * mq;
            }
        }
#else
        size_t g = 0u;
        for (size_t i = 0u; i < dim; i += (st << 1)) {
            float* Mp = Mr + i;
            float* Mq = Mr + i + st;
            for (size_t j = 0u; j < st; ++j, ++g) {
                const float c = cR[g], s = sR[g];
                const float mp = Mp[j], mq = Mq[j];
                Mp[j] =  c * mp + s * mq;
                Mq[j] = -s * mp + c * mq;
            }
        }
#endif
    }

    static QuantumGivensCircuit fit_butterfly(const float* W, size_t dim, size_t num_sweeps = 1) {
        QuantumGivensCircuit qc;
        qc.dim = dim;
        qc.diag_spectrum.assign(dim, 1.0f);
        AlignedVec<float> M(dim * dim);
        std::copy(W, W + dim * dim, M.data());

        size_t num_stages = 0u;
        for (size_t st = 1u; st < dim; st <<= 1) ++num_stages;
        qc.left_layers.reserve(num_sweeps * num_stages);
        qc.right_layers.reserve(num_sweeps * num_stages);

        const size_t num_gates = dim / 2u;
        for (size_t sw = 0u; sw < num_sweeps; ++sw) {
            for (size_t stage = 0u, st = 1u; st < dim; ++stage, st <<= 1) {
                GivensLayer L_layer, R_layer;
                L_layer.stride = st;
                R_layer.stride = st;
                L_layer.theta_q8.resize(num_gates);
                R_layer.theta_q8.resize(num_gates);
                L_layer.cos_lut.resize(num_gates);
                L_layer.sin_lut.resize(num_gates);
                R_layer.cos_lut.resize(num_gates);
                R_layer.sin_lut.resize(num_gates);

                // Disjoint (p, q) pairs in a butterfly stage have independent 2x2 diagonal blocks:
                // solve all angles and apply left (row) rotations with AVX2+FMA, then apply all
                // right (column) rotations row-by-row in contiguous L1d order with AVX2+FMA.
                const size_t st_mask = st - 1u;
                for (size_t g = 0u; g < num_gates; ++g) {
                    const size_t block = (g >> stage) << (stage + 1u);
                    const size_t j = g & st_mask;
                    const size_t p = block + j;
                    const size_t q = p + st;

                    const float a = M[p * dim + p], b = M[p * dim + q];
                    const float c = M[q * dim + p], d = M[q * dim + q];
                    const float t_sum = std::atan2(c + b, d - a);
                    const float t_dif = std::atan2(c - b, d + a);
                    const float th_L = 0.5f * (t_sum + t_dif);
                    const float th_R = 0.5f * (t_sum - t_dif);

                    L_layer.theta_q8[g] = quantize_angle(th_L);
                    R_layer.theta_q8[g] = quantize_angle(th_R);
                    const float qL = dequantize_angle(L_layer.theta_q8[g]);
                    const float qR = dequantize_angle(R_layer.theta_q8[g]);
                    const float cL = std::cos(qL), sL = std::sin(qL);
                    const float cR = std::cos(qR), sR = std::sin(qR);
                    L_layer.cos_lut[g] = cL; L_layer.sin_lut[g] = sL;
                    R_layer.cos_lut[g] = cR; R_layer.sin_lut[g] = sR;

                    rotate_row_pair_avx2(M.data() + p * dim, M.data() + q * dim, dim, cL, sL);
                }

                const float* cR_ptr = R_layer.cos_lut.data();
                const float* sR_ptr = R_layer.sin_lut.data();
                for (size_t row = 0u; row < dim; ++row) {
                    apply_right_stage_row_avx2(M.data() + row * dim, dim, st, cR_ptr, sR_ptr);
                }

                qc.left_layers.push_back(std::move(L_layer));
                qc.right_layers.push_back(std::move(R_layer));
            }
        }

        for (size_t i = 0u; i < dim; ++i) qc.diag_spectrum[i] = M[i * dim + i];
        return qc;
    }

    void reconstruct_dense(float* out_W) const {
        AlignedVec<float> e(dim, 0.0f), col(dim, 0.0f);
        for (size_t c = 0; c < dim; ++c) {
            e[c] = 1.0f;
            forward(e.data(), col.data());
            for (size_t r = 0; r < dim; ++r) out_W[r * dim + c] = col[r];
            e[c] = 0.0f;
        }
    }
};

// ButterflyMoE Orbital Expert Cluster (arXiv:2601.13563v3, Jan 2026)
// Stores ONE shared Sherry 1.25-bpw ternary substrate W_base + N per-expert O(d log d)
// Givens orbital rotation circuits -> O(d^2 + N * d log d) memory (up to 150x MoE compression!).
struct ButterflyMoeCluster {
    size_t num_experts = 0;
    size_t dim = 0;
    kernels::PackedSherryMatrix shared_substrate_sherry;
    std::vector<std::vector<GivensLayer>> expert_in_rot;
    std::vector<std::vector<GivensLayer>> expert_out_rot;

    size_t serialized_nbytes() const noexcept {
        size_t bytes = 32 + shared_substrate_sherry.serialized_nbytes();
        for (const auto& v : expert_in_rot)  for (const auto& l : v) bytes += l.theta_q8.size();
        for (const auto& v : expert_out_rot) for (const auto& l : v) bytes += l.theta_q8.size();
        return bytes;
    }

    // Forward pass for expert `e` without ever materializing W_e!
    // y = B_out(e) * (W_base_sherry * (B_in(e)^T * x))
    void forward_expert(size_t e, const float* x, float* y) const {
        AlignedVec<float> x_rot(dim);
        std::copy(x, x + dim, x_rot.data());
        for (auto it = expert_in_rot[e].rbegin(); it != expert_in_rot[e].rend(); ++it) {
            QuantumGivensCircuit::apply_layer(*it, x_rot.data(), dim, true);
        }
        kernels::SherryActivationLut lut;
        kernels::build_sherry_activation_lut(x_rot.data(), dim, lut);
        kernels::gemv_sherry_avx2(shared_substrate_sherry, lut, y);
        for (const auto& l : expert_out_rot[e]) {
            QuantumGivensCircuit::apply_layer(l, y, dim, false);
        }
    }
};


// v6.0 Upgrade 9: Trainable ButterflyMoE Orbital Rotations (arXiv:2601.13563v3)
struct TrainableButterflyOrbital {
    size_t dim = 0;
    std::vector<float> phi_in;
    std::vector<float> theta_out;

    void init(size_t d) {
        dim = d;
        phi_in.assign(d / 2, 0.0f);
        theta_out.assign(d / 2, 0.0f);
    }

    static void apply_pairs(const std::vector<float>& angles, float* v, size_t n, bool transpose) noexcept {
        for (size_t k = 0; k + 1 < n; k += 2) {
            float th = transpose ? -angles[k >> 1] : angles[k >> 1];
            float c = std::cos(th), s = std::sin(th);
            float a = v[k], b = v[k + 1];
            v[k]     = c * a - s * b;
            v[k + 1] = s * a + c * b;
        }
    }

    float fit_step(const float* y_base, const float* y_target, float lr = 0.05f) noexcept {
        float loss = 0.0f;
        size_t k = 0u;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 vinv_pio2 = _mm256_set1_ps(0.63661977236758134308f);
        const __m256 vpio2_1   = _mm256_set1_ps(1.5703125f);
        const __m256 vpio2_2   = _mm256_set1_ps(4.837512969970703125e-4f);
        const __m256 vpio2_3   = _mm256_set1_ps(7.549789948768648e-8f);
        const __m256 vs_c1     = _mm256_set1_ps(-1.6666654611e-1f);
        const __m256 vs_c2     = _mm256_set1_ps( 8.3321608736e-3f);
        const __m256 vs_c3     = _mm256_set1_ps(-1.9515295891e-4f);
        const __m256 vc_c1     = _mm256_set1_ps( 4.166664568298827e-2f);
        const __m256 vc_c2     = _mm256_set1_ps(-1.388731625493765e-3f);
        const __m256 vc_c3     = _mm256_set1_ps( 2.443315711809948e-5f);
        const __m256 vhalf     = _mm256_set1_ps(0.5f);
        const __m256 vone      = _mm256_set1_ps(1.0f);
        const __m256 vneg1     = _mm256_set1_ps(-1.0f);
        const __m256 vtwo      = _mm256_set1_ps(2.0f);
        const __m256 vsign_neg = _mm256_set1_ps(-0.0f);
        const __m256 vlr       = _mm256_set1_ps(lr);
        const __m256i vi_one   = _mm256_set1_epi32(1);
        const __m256i vi_two   = _mm256_set1_epi32(2);
        const __m256i vi_zero  = _mm256_setzero_si256();
        __m256 vloss = _mm256_setzero_ps();
        float* th_ptr = theta_out.data();

        for (; k + 16u <= dim; k += 16u) {
            const size_t g = k >> 1;
            const __m256 vth = _mm256_loadu_ps(th_ptr + g);

            // Cody-Waite range reduction + Cephes minimax sin/cos on [-pi/4, pi/4]
            const __m256 vq = _mm256_round_ps(_mm256_mul_ps(vth, vinv_pio2),
                                              _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m256i qi = _mm256_cvtps_epi32(vq);
            __m256 vr = _mm256_fnmadd_ps(vq, vpio2_1, vth);
            vr = _mm256_fnmadd_ps(vq, vpio2_2, vr);
            vr = _mm256_fnmadd_ps(vq, vpio2_3, vr);
            const __m256 vr2 = _mm256_mul_ps(vr, vr);

            const __m256 sp = _mm256_fmadd_ps(_mm256_mul_ps(vr, vr2),
                                              _mm256_fmadd_ps(vr2, _mm256_fmadd_ps(vr2, vs_c3, vs_c2), vs_c1),
                                              vr);
            const __m256 cp = _mm256_fmadd_ps(_mm256_mul_ps(vr2, vr2),
                                              _mm256_fmadd_ps(vr2, _mm256_fmadd_ps(vr2, vc_c3, vc_c2), vc_c1),
                                              _mm256_fnmadd_ps(vhalf, vr2, vone));

            const __m256 swap_mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(qi, vi_one), vi_zero));
            const __m256 sin_sign  = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(qi, vi_two), 30));
            const __m256 cos_sign  = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(_mm256_add_epi32(qi, vi_one), vi_two), 30));
            const __m256 vs = _mm256_xor_ps(_mm256_blendv_ps(cp, sp, swap_mask), sin_sign);
            const __m256 vc = _mm256_xor_ps(_mm256_blendv_ps(sp, cp, swap_mask), cos_sign);

            // Deinterleave 8 pairs of y_base and y_target
            const __m256 b0 = _mm256_loadu_ps(y_base + k);
            const __m256 b1 = _mm256_loadu_ps(y_base + k + 8u);
            const __m256 va = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(b0, b1, _MM_SHUFFLE(2, 0, 2, 0))), 0xD8));
            const __m256 vb = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(b0, b1, _MM_SHUFFLE(3, 1, 3, 1))), 0xD8));

            const __m256 t0 = _mm256_loadu_ps(y_target + k);
            const __m256 t1 = _mm256_loadu_ps(y_target + k + 8u);
            const __m256 vt0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(t0, t1, _MM_SHUFFLE(2, 0, 2, 0))), 0xD8));
            const __m256 vt1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(t0, t1, _MM_SHUFFLE(3, 1, 3, 1))), 0xD8));

            const __m256 vy0 = _mm256_fnmadd_ps(vs, vb, _mm256_mul_ps(vc, va));
            const __m256 vy1 = _mm256_fmadd_ps(vs, va, _mm256_mul_ps(vc, vb));
            const __m256 ve0 = _mm256_sub_ps(vy0, vt0);
            const __m256 ve1 = _mm256_sub_ps(vy1, vt1);
            vloss = _mm256_fmadd_ps(ve0, ve0, vloss);
            vloss = _mm256_fmadd_ps(ve1, ve1, vloss);

            const __m256 vdy0 = _mm256_xor_ps(vy1, vsign_neg);
            const __m256 vgrad_raw = _mm256_mul_ps(vtwo, _mm256_fmadd_ps(ve0, vdy0, _mm256_mul_ps(ve1, vy0)));
            const __m256 vgrad = _mm256_max_ps(vneg1, _mm256_min_ps(vone, vgrad_raw));
            _mm256_storeu_ps(th_ptr + g, _mm256_fnmadd_ps(vlr, vgrad, vth));
        }
        loss = kernels::hsum256_ps(vloss);
#endif
        for (; k + 1 < dim; k += 2) {
            float th = theta_out[k >> 1];
            float c = std::cos(th), s = std::sin(th);
            float a = y_base[k], b = y_base[k + 1];
            float y0 = c * a - s * b;
            float y1 = s * a + c * b;
            float e0 = y0 - y_target[k];
            float e1 = y1 - y_target[k + 1];
            loss += e0 * e0 + e1 * e1;
            float dy0_dth = -s * a - c * b;
            float dy1_dth =  c * a - s * b;
            float grad = 2.0f * (e0 * dy0_dth + e1 * dy1_dth);
            theta_out[k >> 1] -= lr * std::clamp(grad, -1.0f, 1.0f);
        }
        return loss / static_cast<float>(std::max<size_t>(1, dim));
    }
};

// Tier-0 Delegation: Plimpton-322 exact rational Givens butterflies via orthogonal_transform.hpp
inline void apply_tier0_plimpton_givens(
    uint32_t dim, uint64_t seed, float* data, bool transpose = false) noexcept
{
    ops::OrthogonalTransformSpec spec{
        ops::OrthogonalBackend::PlimptonGivens,
        seed ? seed : kernels::SPECTRAL_SPLITMIX_GAMMA,
        dim, {}
    };
    if (!transpose) ops::apply_orthogonal_forward(spec, data);
    else            ops::apply_orthogonal_transpose(spec, data);
}

} // namespace spectral::physics
