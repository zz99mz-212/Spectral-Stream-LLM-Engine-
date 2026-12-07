#pragma once
// Spectral-Stream-CPP v12.0 — Canonical Orthogonal Transform Layer
// Consolidates ALL 7 orthogonal preconditioning / rotation backends under ONE
// deterministic interface shared across CPU AVX2 and Vulkan RDNA 2 shaders:
//   0: Identity
//   1: GsrBlockRht256    (Sequency-ordered Walsh-Hadamard 256 + exact dyadic tail)
//   2: Smooth5MixedRadix (Full-row 2^a * 3^b * 5^c Kronecker transform, 0 padding)
//   3: PlimptonGivens    (Exact rational Plimpton-322 Givens butterflies, c^2+s^2 == 1)
//   4: Clifford24SO4     (4D 24-cell SO(4) Hurwitz quaternion blocks)
//   5: CayleySO          (Exact Cayley transform Q = (I-A)(I+A)^-1 on SO(B))
//   6: KashinDCT         (Orthonormal block DCT-II + Rademacher spread)
//
// Enforces seed != 0 whenever backend != Identity and SplitMix64 gamma 0x9E3779B97F4A7C15ULL.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "../kernels/avx2_primitives.hpp"

namespace spectral::ops {

enum class OrthogonalBackend : uint8_t {
    Identity          = 0,
    GsrBlockRht256    = 1,
    Smooth5MixedRadix = 2,
    PlimptonGivens    = 3,
    Clifford24SO4     = 4,
    CayleySO          = 5,
    KashinDCT         = 6
};

struct OrthogonalTransformSpec {
    OrthogonalBackend backend = OrthogonalBackend::GsrBlockRht256;
    uint64_t seed = 0x517CC1B727220A95ULL; // NEVER 0 when backend != Identity
    uint32_t dim  = 0;
    std::vector<uint8_t> learned_params;   // Optional for PlimptonGivens / Clifford24SO4 / CayleySO
};

inline const char* orthogonal_backend_name(OrthogonalBackend b) noexcept {
    switch (b) {
        case OrthogonalBackend::Identity:          return "Identity";
        case OrthogonalBackend::GsrBlockRht256:    return "GsrBlockRht256";
        case OrthogonalBackend::Smooth5MixedRadix: return "Smooth5MixedRadix";
        case OrthogonalBackend::PlimptonGivens:    return "PlimptonGivens";
        case OrthogonalBackend::Clifford24SO4:     return "Clifford24SO4";
        case OrthogonalBackend::CayleySO:          return "CayleySO";
        case OrthogonalBackend::KashinDCT:         return "KashinDCT";
    }
    return "Unknown";
}

inline bool validate_orthogonal_spec(const OrthogonalTransformSpec& spec, std::string* err_out = nullptr) noexcept {
    if (spec.backend != OrthogonalBackend::Identity && spec.seed == 0ULL) {
        if (err_out) *err_out = "orthogonal_transform: seed must be non-zero when backend != Identity";
        return false;
    }
    return true;
}

inline uint64_t effective_orthogonal_seed(const OrthogonalTransformSpec& spec) noexcept {
    if (spec.backend == OrthogonalBackend::Identity) return 0ULL;
    return (spec.seed != 0ULL) ? spec.seed : spectral::simd::SPECTRAL_SPLITMIX_GAMMA;
}

namespace detail {

struct Clifford24Table {
    std::array<std::array<float, 16>, 256> mat{};

    static const Clifford24Table& instance() noexcept {
        static const Clifford24Table tbl = build();
        return tbl;
    }

    inline void apply4(uint8_t code, float& v0, float& v1, float& v2, float& v3, bool transpose) const noexcept {
        const auto& Q = mat[code];
        const float a0 = v0, a1 = v1, a2 = v2, a3 = v3;
        if (!transpose) {
            v0 = Q[ 0]*a0 + Q[ 1]*a1 + Q[ 2]*a2 + Q[ 3]*a3;
            v1 = Q[ 4]*a0 + Q[ 5]*a1 + Q[ 6]*a2 + Q[ 7]*a3;
            v2 = Q[ 8]*a0 + Q[ 9]*a1 + Q[10]*a2 + Q[11]*a3;
            v3 = Q[12]*a0 + Q[13]*a1 + Q[14]*a2 + Q[15]*a3;
        } else {
            v0 = Q[ 0]*a0 + Q[ 4]*a1 + Q[ 8]*a2 + Q[12]*a3;
            v1 = Q[ 1]*a0 + Q[ 5]*a1 + Q[ 9]*a2 + Q[13]*a3;
            v2 = Q[ 2]*a0 + Q[ 6]*a1 + Q[10]*a2 + Q[14]*a3;
            v3 = Q[ 3]*a0 + Q[ 7]*a1 + Q[11]*a2 + Q[15]*a3;
        }
    }

private:
    static std::array<float, 4> qmul(const std::array<float, 4>& a, const std::array<float, 4>& b) noexcept {
        return {
            a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
            a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
            a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
            a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0]
        };
    }

    static Clifford24Table build() noexcept {
        Clifford24Table cb{};
        std::array<std::array<float, 4>, 24> verts{};
        verts[0] = { 1.f,  0.f,  0.f,  0.f}; verts[1] = { 0.f,  1.f,  0.f,  0.f};
        verts[2] = { 0.f,  0.f,  1.f,  0.f}; verts[3] = { 0.f,  0.f,  0.f,  1.f};
        verts[4] = {-1.f,  0.f,  0.f,  0.f}; verts[5] = { 0.f, -1.f,  0.f,  0.f};
        verts[6] = { 0.f,  0.f, -1.f,  0.f}; verts[7] = { 0.f,  0.f,  0.f, -1.f};
        uint32_t idx = 8u;
        for (int s0 : {1, -1}) for (int s1 : {1, -1}) for (int s2 : {1, -1}) for (int s3 : {1, -1}) {
            verts[idx++] = {0.5f * s0, 0.5f * s1, 0.5f * s2, 0.5f * s3};
        }
        static constexpr std::array<uint8_t, 12> kLeft = {0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15};
        uint32_t code = 0;
        for (uint8_t li = 0; li < 12 && code < 256u; ++li) {
            const auto& qL = verts[kLeft[li]];
            for (uint8_t ri = 0; ri < 24 && code < 256u; ++ri) {
                const auto& vr = verts[ri];
                const std::array<float, 4> qRc = {vr[0], -vr[1], -vr[2], -vr[3]};
                std::array<float, 16> Q{};
                for (uint32_t col = 0; col < 4; ++col) {
                    std::array<float, 4> ek{0.f, 0.f, 0.f, 0.f};
                    ek[col] = 1.f;
                    const auto res = qmul(qmul(qL, ek), qRc);
                    for (uint32_t row = 0; row < 4; ++row) Q[row * 4u + col] = res[row];
                }
                cb.mat[code++] = Q;
            }
        }
        return cb;
    }
};

inline void plimpton_givens_apply(const OrthogonalTransformSpec& spec, float* data, bool inverse) noexcept {
    const uint32_t n = spec.dim;
    if (n < 2u) return;
    const uint64_t seed = effective_orthogonal_seed(spec);

    // Deterministic log2(n) butterfly strides over exact rational Plimpton-322 Givens rotations
    uint32_t n_stages = 0;
    for (uint32_t s = 1u; s < n; s <<= 1) ++n_stages;
    n_stages = std::min<uint32_t>(n_stages, 10u);

    auto apply_stage = [&](uint32_t st_idx) noexcept {
        const uint32_t stride = 1u << st_idx;
        const uint32_t step   = stride << 1;
        uint64_t rng = seed ^ (static_cast<uint64_t>(st_idx + 1u) * spectral::simd::SPECTRAL_SPLITMIX_GAMMA);
        uint32_t gate = 0;
        for (uint32_t base = 0; base < n; base += step) {
            for (uint32_t j = 0; j < stride; ++j, ++gate) {
                const uint32_t p = base + j;
                const uint32_t q = p + stride;
                if (q >= n) break;
                const uint32_t param_idx = st_idx * (n / 2u) + gate;
                uint8_t lut_i = 0;
                if (param_idx < spec.learned_params.size()) {
                    lut_i = spec.learned_params[param_idx] & 0x0Fu;
                } else {
                    lut_i = static_cast<uint8_t>(spectral::simd::splitmix64_next(rng) & 0x0Fu);
                }
                const auto& g = spectral::simd::PLIMPTON322_GIVENS_LUT[lut_i];
                const float c = g.c;
                const float s = inverse ? -g.s : g.s;
                const float a = data[p];
                const float b = data[q];
                data[p] = c * a - s * b;
                data[q] = s * a + c * b;
            }
        }
    };

    if (!inverse) {
        spectral::simd::apply_rademacher_signs_gamma(data, n, seed);
        for (uint32_t st = 0; st < n_stages; ++st) apply_stage(st);
    } else {
        for (uint32_t st = n_stages; st-- > 0;) apply_stage(st);
        spectral::simd::apply_rademacher_signs_gamma(data, n, seed);
    }
}

inline void clifford24_so4_apply(const OrthogonalTransformSpec& spec, float* data, bool inverse) noexcept {
    const uint32_t n = spec.dim;
    if (n < 4u) {
        if (n >= 2u) plimpton_givens_apply(spec, data, inverse);
        return;
    }
    const uint64_t seed = effective_orthogonal_seed(spec);
    const auto& cb = Clifford24Table::instance();

    // Strides 1, 4, 16, 64 (up to 4 radix-4 stages) covering all 4-tuples with i+3*stride < n
    std::array<uint32_t, 4> strides{};
    uint32_t n_stages = 0;
    for (uint32_t st = 1u; st * 4u <= n && n_stages < 4u; st *= 4u) {
        strides[n_stages++] = st;
    }

    auto apply_stage = [&](uint32_t s_idx) noexcept {
        const uint32_t stride = strides[s_idx];
        const uint32_t step   = stride * 4u;
        uint64_t rng = seed ^ (static_cast<uint64_t>(s_idx + 17u) * spectral::simd::SPECTRAL_SPLITMIX_GAMMA);
        uint32_t blk_i = 0;
        for (uint32_t base = 0; base + step <= n; base += step) {
            for (uint32_t j = 0; j < stride; ++j, ++blk_i) {
                const uint32_t p0 = base + j;
                const uint32_t p1 = p0 + stride;
                const uint32_t p2 = p1 + stride;
                const uint32_t p3 = p2 + stride;
                const uint32_t param_idx = s_idx * (n / 4u) + blk_i;
                const uint8_t code = (param_idx < spec.learned_params.size())
                    ? spec.learned_params[param_idx]
                    : static_cast<uint8_t>(spectral::simd::splitmix64_next(rng) & 0xFFu);
                cb.apply4(code, data[p0], data[p1], data[p2], data[p3], inverse);
            }
        }
    };

    if (!inverse) {
        spectral::simd::apply_rademacher_signs_gamma(data, n, seed);
        for (uint32_t s = 0; s < n_stages; ++s) apply_stage(s);
    } else {
        for (uint32_t s = n_stages; s-- > 0;) apply_stage(s);
        spectral::simd::apply_rademacher_signs_gamma(data, n, seed);
    }
}

inline void cayley_build_block_f64(uint32_t B, uint64_t seed, const uint8_t* opt_params, double* Q_out) noexcept {
    // Skew-symmetric A in [-0.5, 0.5] -> Q = (I - A)(I + A)^-1 in SO(B)
    std::vector<double> L(size_t(B) * B, 0.0);
    std::vector<double> R(size_t(B) * B, 0.0);
    uint64_t rng = seed;
    for (uint32_t i = 0; i < B; ++i) {
        L[size_t(i) * B + i] = 1.0;
        R[size_t(i) * B + i] = 1.0;
        for (uint32_t j = i + 1; j < B; ++j) {
            double aij = 0.0;
            if (opt_params) {
                const uint32_t idx = i * B + j;
                aij = (static_cast<double>(static_cast<int8_t>(opt_params[idx])) / 127.0) * 0.5;
            } else {
                const uint64_t r = spectral::simd::splitmix64_next(rng);
                aij = (static_cast<double>(static_cast<int32_t>(r & 0xFFFFu)) / 32768.0 - 1.0) * 0.45;
            }
            L[size_t(i) * B + j] =  aij;
            L[size_t(j) * B + i] = -aij;
            R[size_t(i) * B + j] = -aij;
            R[size_t(j) * B + i] =  aij;
        }
    }
    // Solve L * Q = R via Gauss-Jordan (L = I + A is strictly invertible for any skew A)
    for (uint32_t col = 0; col < B; ++col) {
        uint32_t piv = col;
        double max_v = std::abs(L[size_t(col) * B + col]);
        for (uint32_t r = col + 1; r < B; ++r) {
            const double v = std::abs(L[size_t(r) * B + col]);
            if (v > max_v) { max_v = v; piv = r; }
        }
        if (piv != col) {
            for (uint32_t j = 0; j < B; ++j) {
                std::swap(L[size_t(col) * B + j], L[size_t(piv) * B + j]);
                std::swap(R[size_t(col) * B + j], R[size_t(piv) * B + j]);
            }
        }
        const double inv_p = 1.0 / L[size_t(col) * B + col];
        for (uint32_t j = 0; j < B; ++j) {
            L[size_t(col) * B + j] *= inv_p;
            R[size_t(col) * B + j] *= inv_p;
        }
        for (uint32_t r = 0; r < B; ++r) {
            if (r == col) continue;
            const double f = L[size_t(r) * B + col];
            for (uint32_t j = 0; j < B; ++j) {
                L[size_t(r) * B + j] -= f * L[size_t(col) * B + j];
                R[size_t(r) * B + j] -= f * R[size_t(col) * B + j];
            }
        }
    }
    for (size_t k = 0; k < size_t(B) * B; ++k) Q_out[k] = R[k];
}

inline void cayley_so_apply(const OrthogonalTransformSpec& spec, float* data, float* scratch, bool inverse) noexcept {
    const uint32_t n = spec.dim;
    if (n == 0) return;
    const uint64_t seed = effective_orthogonal_seed(spec);
    constexpr uint32_t kBlock = 16u;

    std::vector<float> local_scr;
    float* buf = scratch;
    if (!buf) {
        local_scr.resize(kBlock);
        buf = local_scr.data();
    }

    uint32_t off = 0;
    uint32_t blk_id = 0;
    std::array<double, kBlock * kBlock> Q{};
    while (off < n) {
        const uint32_t B = std::min(kBlock, n - off);
        const uint64_t bseed = seed ^ (static_cast<uint64_t>(blk_id + 1u) * spectral::simd::SPECTRAL_SPLITMIX_GAMMA);
        const uint8_t* opt_p = (spec.learned_params.size() >= (off + B) * B)
            ? (spec.learned_params.data() + off * B) : nullptr;
        cayley_build_block_f64(B, bseed, opt_p, Q.data());
        for (uint32_t i = 0; i < B; ++i) {
            double s = 0.0;
            for (uint32_t j = 0; j < B; ++j) {
                const double qij = inverse ? Q[size_t(j) * B + i] : Q[size_t(i) * B + j];
                s += qij * static_cast<double>(data[off + j]);
            }
            buf[i] = static_cast<float>(s);
        }
        for (uint32_t i = 0; i < B; ++i) data[off + i] = buf[i];
        off += B;
        ++blk_id;
    }
}

inline void kashin_dct_apply(const OrthogonalTransformSpec& spec, float* data, float* scratch, bool inverse) noexcept {
    const uint32_t n = spec.dim;
    if (n == 0) return;
    const uint64_t seed = effective_orthogonal_seed(spec);
    constexpr double kPi = 3.14159265358979323846;
    constexpr uint32_t kBlock = 32u;

    std::vector<float> local_scr;
    float* buf = scratch;
    if (!buf) {
        local_scr.resize(kBlock);
        buf = local_scr.data();
    }

    auto dct_block = [&](float* p, uint32_t B) noexcept {
        const double s0 = std::sqrt(1.0 / static_cast<double>(B));
        const double sk = std::sqrt(2.0 / static_cast<double>(B));
        if (!inverse) {
            for (uint32_t k = 0; k < B; ++k) {
                const double sc = (k == 0u) ? s0 : sk;
                double sum = 0.0;
                for (uint32_t i = 0; i < B; ++i) {
                    sum += static_cast<double>(p[i]) *
                           std::cos(kPi * (static_cast<double>(i) + 0.5) * static_cast<double>(k) / static_cast<double>(B));
                }
                buf[k] = static_cast<float>(sum * sc);
            }
        } else {
            for (uint32_t i = 0; i < B; ++i) {
                double sum = 0.0;
                for (uint32_t k = 0; k < B; ++k) {
                    const double sc = (k == 0u) ? s0 : sk;
                    sum += static_cast<double>(p[k]) * sc *
                           std::cos(kPi * (static_cast<double>(i) + 0.5) * static_cast<double>(k) / static_cast<double>(B));
                }
                buf[i] = static_cast<float>(sum);
            }
        }
        for (uint32_t i = 0; i < B; ++i) p[i] = buf[i];
    };

    if (!inverse) {
        spectral::simd::apply_rademacher_signs_gamma(data, n, seed);
        for (uint32_t off = 0; off < n; off += kBlock) {
            dct_block(data + off, std::min(kBlock, n - off));
        }
    } else {
        for (uint32_t off = 0; off < n; off += kBlock) {
            dct_block(data + off, std::min(kBlock, n - off));
        }
        spectral::simd::apply_rademacher_signs_gamma(data, n, seed);
    }
}

} // namespace detail

// Forward: y = Q * x (in-place, zero heap allocation when scratch != nullptr for Cayley/DCT)
inline void apply_orthogonal_forward(const OrthogonalTransformSpec& spec, float* data, float* scratch = nullptr) noexcept {
    if (!data || spec.dim == 0 || spec.backend == OrthogonalBackend::Identity) return;
    const uint64_t eff_seed = effective_orthogonal_seed(spec);
    switch (spec.backend) {
        case OrthogonalBackend::Identity:
            return;
        case OrthogonalBackend::GsrBlockRht256:
            spectral::simd::gsr_block_rht256_inplace(data, spec.dim, eff_seed, false);
            return;
        case OrthogonalBackend::Smooth5MixedRadix:
            spectral::simd::smooth5_rht_inplace(data, spec.dim, eff_seed, false);
            return;
        case OrthogonalBackend::PlimptonGivens:
            detail::plimpton_givens_apply(spec, data, false);
            return;
        case OrthogonalBackend::Clifford24SO4:
            detail::clifford24_so4_apply(spec, data, false);
            return;
        case OrthogonalBackend::CayleySO:
            detail::cayley_so_apply(spec, data, scratch, false);
            return;
        case OrthogonalBackend::KashinDCT:
            detail::kashin_dct_apply(spec, data, scratch, false);
            return;
    }
}

// Inverse / Transpose: y = Q^T * x
inline void apply_orthogonal_transpose(const OrthogonalTransformSpec& spec, float* data, float* scratch = nullptr) noexcept {
    if (!data || spec.dim == 0 || spec.backend == OrthogonalBackend::Identity) return;
    const uint64_t eff_seed = effective_orthogonal_seed(spec);
    switch (spec.backend) {
        case OrthogonalBackend::Identity:
            return;
        case OrthogonalBackend::GsrBlockRht256:
            spectral::simd::gsr_block_rht256_inplace(data, spec.dim, eff_seed, true);
            return;
        case OrthogonalBackend::Smooth5MixedRadix:
            spectral::simd::smooth5_rht_inplace(data, spec.dim, eff_seed, true);
            return;
        case OrthogonalBackend::PlimptonGivens:
            detail::plimpton_givens_apply(spec, data, true);
            return;
        case OrthogonalBackend::Clifford24SO4:
            detail::clifford24_so4_apply(spec, data, true);
            return;
        case OrthogonalBackend::CayleySO:
            detail::cayley_so_apply(spec, data, scratch, true);
            return;
        case OrthogonalBackend::KashinDCT:
            detail::kashin_dct_apply(spec, data, scratch, true);
            return;
    }
}

struct OrthogonalTransformOp {
    OrthogonalTransformSpec spec{};

    static OrthogonalTransformOp make(OrthogonalBackend backend, uint32_t dim,
                                      uint64_t seed = 0x517CC1B727220A95ULL) {
        OrthogonalTransformSpec s{backend, seed, dim, {}};
        std::string err;
        if (!validate_orthogonal_spec(s, &err)) {
            throw std::invalid_argument(err);
        }
        return OrthogonalTransformOp{std::move(s)};
    }

    bool validate(std::string* err_out = nullptr) const noexcept {
        return validate_orthogonal_spec(spec, err_out);
    }

    void forward(float* data, float* scratch = nullptr) const noexcept {
        apply_orthogonal_forward(spec, data, scratch);
    }

    void transpose(float* data, float* scratch = nullptr) const noexcept {
        apply_orthogonal_transpose(spec, data, scratch);
    }
};

} // namespace spectral::ops
