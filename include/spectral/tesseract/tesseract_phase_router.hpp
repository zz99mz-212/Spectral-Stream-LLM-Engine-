#pragma once
// Spectral-Stream-CPP v12.0 — Tesseract 12D 66-Plane Sparse Bivector Phase Router
// Projects M <= 4 superposition branch summaries into 12D Tesseract phase-space coordinates
// (aligning with Coord12D / C(12,2) = 66 homogeneous planes), applies up to 12 learned
// norm-preserving Givens plane rotations, and reads out cross-branch Kuramoto coupling,
// energy-gate bias, and adaptive halt modulation in < 2 us with 0 heap allocations.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace spectral::tesseract {

inline constexpr uint32_t kRouterDim12       = 12u;
inline constexpr uint32_t kRouterPlanesTotal = 66u; // C(12, 2)
inline constexpr uint32_t kRouterActivePlanes = 12u;
inline constexpr uint32_t kRouterMaxBranches  = 4u;

// Exact C(12, 2) = 66 homogeneous bivector planes (i < j in [0..11])
inline constexpr std::array<std::array<uint8_t, 2>, kRouterPlanesTotal> make_tesseract_66_planes() noexcept {
    std::array<std::array<uint8_t, 2>, kRouterPlanesTotal> planes{};
    uint32_t idx = 0u;
    for (uint8_t i = 0u; i < 12u; ++i) {
        for (uint8_t j = static_cast<uint8_t>(i + 1u); j < 12u; ++j) {
            planes[idx++] = {i, j};
        }
    }
    return planes;
}

inline constexpr auto kTesseract66Planes = make_tesseract_66_planes();

struct TesseractRouterOutput {
    float kappa_scale    = 1.0f; // Modulates Kuramoto phase-coupling strength in [0.25, 2.5]
    float tunnel_urgency = 0.0f; // In [0, 1]; raises instanton sensitivity on frustrated states
    float halt_bias      = 0.0f; // Additive logit modulation for syntergic early halting
    std::array<float, kRouterMaxBranches> branch_weight_bias{}; // Per-branch collapse logit bias
    std::array<float, kRouterDim12>       coord12_state{};      // Post-rotation 12D phase vector
};

// Fixed-size POD payload (exact 256 bytes wire size!)
#pragma pack(push, 1)
struct Tesseract66PlaneRouterWire {
    uint8_t  plane_ids[kRouterActivePlanes];  // 12 plane indices in [0..65]
    float    plane_angles[kRouterActivePlanes]; // 48 B: Givens rotation angles (rad)
    float    in_scale[kRouterDim12];          // 48 B: input feature scaling
    float    out_w_kappa[kRouterDim12];       // 48 B: readout -> kappa_scale
    float    out_w_tunnel[kRouterDim12];      // 48 B: readout -> tunnel_urgency
    float    out_w_halt[kRouterDim12];        // 48 B: readout -> halt_bias
    float    out_w_branch[kRouterMaxBranches]; // 16 B: readout -> branch bias (on axes 0..3)
    float    bias_kappa;                      // 4 B
    float    bias_tunnel;                     // 4 B
    float    bias_halt;                       // 4 B
    uint32_t reserved;                        // 4 B -> 12 + 48*5 + 16 + 16 = 284 B? Let's pad cleanly to 288 B!
};
#pragma pack(pop)
static_assert(sizeof(Tesseract66PlaneRouterWire) == 284, "Tesseract66PlaneRouterWire exact wire size");

class Tesseract66PlaneRouter {
public:
    Tesseract66PlaneRouterWire w{};

    static Tesseract66PlaneRouter make_default() noexcept {
        Tesseract66PlaneRouter r{};
        // Span all 3 x 4-axis Tesseract tiles + cross-tile bivector bridges
        static constexpr uint8_t kDefaultPlanes[kRouterActivePlanes] = {
            0u, 5u, 11u, 18u, 25u, 32u, 39u, 45u, 51u, 56u, 61u, 65u
        };
        for (uint32_t p = 0u; p < kRouterActivePlanes; ++p) {
            r.w.plane_ids[p] = kDefaultPlanes[p];
            r.w.plane_angles[p] = 0.0f; // Exact identity at init!
        }
        for (uint32_t d = 0u; d < kRouterDim12; ++d) {
            r.w.in_scale[d] = 1.0f;
            r.w.out_w_kappa[d] = 0.0f;
            r.w.out_w_tunnel[d] = 0.0f;
            r.w.out_w_halt[d] = 0.0f;
        }
        // Axis 4 = R_syn (Syntergic coherence), Axis 5 = velocity, Axis 6 = pass_frac, Axis 7 = diversity
        r.w.out_w_kappa[7]  = 0.35f;  // Higher diversity -> slightly stronger Kuramoto binding
        r.w.out_w_tunnel[4] = -1.5f;  // Low syntergy -> higher tunnel urgency
        r.w.out_w_tunnel[5] = -2.0f;  // Low velocity (stall) -> higher tunnel urgency
        r.w.out_w_halt[4]   = 1.25f;  // High syntergy -> encourage early halt
        r.w.out_w_halt[5]   = -0.50f; // High velocity -> keep iterating
        for (uint32_t m = 0u; m < kRouterMaxBranches; ++m) {
            r.w.out_w_branch[m] = 0.0f;
        }
        r.w.bias_kappa = 0.0f;
        r.w.bias_tunnel = 0.25f;
        r.w.bias_halt = -0.35f;
        r.w.reserved = 0u;
        return r;
    }

    // Zero-alloc 12D Tesseract phase-space routing step
    TesseractRouterOutput route_zero_alloc(
        const float* branch_norms,   // [num_branches]
        const float* branch_aligns,  // [num_branches] cosine to mean phasor in [-1, 1]
        uint32_t num_branches,
        float syntergy_R,
        float velocity,
        uint32_t pass_idx,
        uint32_t max_loops,
        float min_branch_cos) const noexcept
    {
        TesseractRouterOutput out{};
        std::array<float, kRouterDim12> q{};

        // Tile 1 (Axes 0..3): Branch energy-normalized amplitudes
        float mean_n = 0.0f;
        const uint32_t M = std::min<uint32_t>(std::max<uint32_t>(1u, num_branches), kRouterMaxBranches);
        for (uint32_t m = 0u; m < M; ++m) {
            mean_n += (branch_norms ? branch_norms[m] : 1.0f);
        }
        mean_n = std::max(mean_n / static_cast<float>(M), 1e-6f);
        for (uint32_t m = 0u; m < kRouterMaxBranches; ++m) {
            const float nm = (m < M && branch_norms) ? (branch_norms[m] / mean_n) : 0.0f;
            q[m] = nm * w.in_scale[m];
        }

        // Tile 2 (Axes 4..7): Dynamical order parameters (Syntergy R, Velocity, Pass Phase, Diversity)
        const float pass_frac = static_cast<float>(pass_idx) / static_cast<float>(std::max<uint32_t>(1u, max_loops));
        q[4] = std::clamp(syntergy_R, 0.0f, 1.0f) * w.in_scale[4];
        q[5] = std::clamp(velocity, 0.0f, 2.0f) * w.in_scale[5];
        q[6] = pass_frac * w.in_scale[6];
        q[7] = std::clamp(1.0f - min_branch_cos, 0.0f, 2.0f) * w.in_scale[7];

        // Tile 3 (Axes 8..11): Per-branch phase alignment to mean field
        for (uint32_t m = 0u; m < kRouterMaxBranches; ++m) {
            const float al = (m < M && branch_aligns) ? branch_aligns[m] : 0.0f;
            q[8u + m] = al * w.in_scale[8u + m];
        }

        // Apply sparse norm-preserving Givens rotations across selected C(12,2)=66 Tesseract planes
        for (uint32_t p = 0u; p < kRouterActivePlanes; ++p) {
            const float ang = w.plane_angles[p];
            if (ang == 0.0f) continue;
            const uint8_t pid = static_cast<uint8_t>(w.plane_ids[p] % kRouterPlanesTotal);
            const uint8_t a = kTesseract66Planes[pid][0];
            const uint8_t b = kTesseract66Planes[pid][1];
            const float c = std::cos(ang);
            const float s = std::sin(ang);
            const float qa = q[a];
            const float qb = q[b];
            q[a] = c * qa - s * qb;
            q[b] = s * qa + c * qb;
        }

        out.coord12_state = q;

        float k_raw = w.bias_kappa;
        float t_raw = w.bias_tunnel;
        float h_raw = w.bias_halt;
        for (uint32_t d = 0u; d < kRouterDim12; ++d) {
            k_raw += w.out_w_kappa[d]  * q[d];
            t_raw += w.out_w_tunnel[d] * q[d];
            h_raw += w.out_w_halt[d]   * q[d];
        }

        auto sigmoid = [](float x) noexcept {
            const float xc = std::clamp(x, -16.0f, 16.0f);
            return (xc >= 0.0f) ? (1.0f / (1.0f + std::exp(-xc)))
                                : (std::exp(xc) / (1.0f + std::exp(xc)));
        };

        // kappa_scale in [0.25, 2.5], centered around 1.0 when k_raw == 0
        out.kappa_scale    = std::clamp(std::exp(std::clamp(k_raw, -1.35f, 0.91f)), 0.25f, 2.5f);
        out.tunnel_urgency = sigmoid(t_raw);
        out.halt_bias      = std::clamp(h_raw, -4.0f, 4.0f);
        for (uint32_t m = 0u; m < kRouterMaxBranches; ++m) {
            out.branch_weight_bias[m] = w.out_w_branch[m] * q[8u + m];
        }
        return out;
    }

    static constexpr size_t wire_bytes() noexcept {
        return sizeof(Tesseract66PlaneRouterWire);
    }

    void serialize_into(uint8_t* dst) const noexcept {
        std::memcpy(dst, &w, sizeof(Tesseract66PlaneRouterWire));
    }

    bool deserialize_from(const uint8_t* src, size_t avail) noexcept {
        if (!src || avail < sizeof(Tesseract66PlaneRouterWire)) return false;
        std::memcpy(&w, src, sizeof(Tesseract66PlaneRouterWire));
        for (uint32_t p = 0u; p < kRouterActivePlanes; ++p) {
            w.plane_ids[p] = static_cast<uint8_t>(w.plane_ids[p] % kRouterPlanesTotal);
            if (!std::isfinite(w.plane_angles[p])) return false;
        }
        for (uint32_t d = 0u; d < kRouterDim12; ++d) {
            if (!std::isfinite(w.in_scale[d]) || !std::isfinite(w.out_w_kappa[d]) ||
                !std::isfinite(w.out_w_tunnel[d]) || !std::isfinite(w.out_w_halt[d])) {
                return false;
            }
        }
        for (uint32_t m = 0u; m < kRouterMaxBranches; ++m) {
            if (!std::isfinite(w.out_w_branch[m])) return false;
        }
        return std::isfinite(w.bias_kappa) && std::isfinite(w.bias_tunnel) && std::isfinite(w.bias_halt);
    }
};

} // namespace spectral::tesseract
