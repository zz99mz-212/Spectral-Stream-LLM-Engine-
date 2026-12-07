#pragma once
// Spectral-Stream-CPP v6.0 (Upgrade 11): Clifford Rotor Spin(n) QKV Layer (arXiv:2507.11688v3)
// Parameterizes orthogonal attention Q/K/V transformations using a compact sequence of
// Lie-algebra bivector rotors R = prod_k exp(theta_k * e_{i_k} ^ e_{j_k}), requiring only
// O(d log d) parameters while preserving exact Euclidean norm ||R x||_2 == ||x||_2!

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace spectral::frontier {

struct BivectorRotorPlane {
    uint32_t i = 0;
    uint32_t j = 1;
    float cos_t = 1.0f;
    float sin_t = 0.0f;
};

struct CliffordRotorQkvLayer {
    size_t dim = 0;
    std::vector<BivectorRotorPlane> planes;
    std::vector<float> diag_scale; // Post-rotor per-channel gain

    void init_log_butterfly(size_t d, uint64_t seed = 0xC11FF04DULL) {
        dim = d;
        planes.clear();
        diag_scale.assign(d, 1.0f);
        uint64_t st = seed;
        auto next_angle = [&]() -> float {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            double u = static_cast<double>((st >> 33) & 0x7FFFFFFFu) / static_cast<double>(0x7FFFFFFFu);
            return static_cast<float>((u - 0.5) * 3.14159265);
        };
        for (size_t stride = 1; stride < dim; stride <<= 1) {
            for (size_t base = 0; base < dim; base += stride * 2) {
                for (size_t k = 0; k < stride && (base + k + stride) < dim; ++k) {
                    float theta = next_angle();
                    planes.push_back(BivectorRotorPlane{
                        static_cast<uint32_t>(base + k),
                        static_cast<uint32_t>(base + k + stride),
                        std::cos(theta),
                        std::sin(theta)
                    });
                }
            }
        }
    }

    // Apply R * x in-place: exact Spin(n) isometry before diag_scale
    void apply(float* x, bool apply_scale = true) const noexcept {
        for (const auto& p : planes) {
            float xi = x[p.i];
            float xj = x[p.j];
            x[p.i] = p.cos_t * xi - p.sin_t * xj;
            x[p.j] = p.sin_t * xi + p.cos_t * xj;
        }
        if (apply_scale) {
            for (size_t i = 0; i < dim; ++i) x[i] *= diag_scale[i];
        }
    }

    size_t serialized_nbytes() const noexcept {
        return 16 + planes.size() * sizeof(uint16_t) + diag_scale.size() * sizeof(uint16_t);
    }
};

} // namespace spectral::frontier
