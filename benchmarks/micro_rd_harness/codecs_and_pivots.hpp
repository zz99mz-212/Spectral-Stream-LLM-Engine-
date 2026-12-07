#pragma once
// Byte-exact serialized codecs & baselines for Phase 3-4 Micro R-D Harness:
//   - Every encoder outputs an actual `std::vector<uint8_t>` bitstream whose exact `.size()`
//     must be <= `budget_bytes`.
//   - Every decoder reconstructs W_hat strictly from `(data, nbytes)` with ZERO side-channel state.
//
// Included methods:
//   1. Baseline 1: Exact FP16 Truncated SVD (Euclidean / Frobenius)
//   2. Baseline 2: Best of Uniform Dense Quantization (1/2/3/4b) OR Magnitude-Pruned Compact Sparse COO
//   3. Repo Codecs: CPTC v9.5, Leech-24 v11, Sherry 3:4, HyperManifold Binary Steering Delta
//   4. R&D Pivot 1: Q-AWSVD (Activation-Whitened SVD + Block-FWHT Preconditioned Rate-Allocated
//      1/2/3/4-bit Lloyd-Max Factors + Greedy H-Metric Deflation)
//   5. R&D Pivot 2: Hybrid Q-AWSVD + Compact 4-byte H-Weighted Sparse Residual (single-matrix)
//                   & AW-Tucker (Activation-Whitened Shared-Basis Quantized Tucker for multi-matrix pools)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <utility>
#include <vector>

#include "linalg_exact.hpp"
#include "spectral/kernels/avx2_lut_gemm.hpp"

namespace micro_rd {

inline void push_u32(std::vector<uint8_t>& buf, uint32_t v) {
    const size_t o = buf.size();
    buf.resize(o + 4);
    std::memcpy(buf.data() + o, &v, 4);
}
inline void push_f32(std::vector<uint8_t>& buf, float v) {
    const size_t o = buf.size();
    buf.resize(o + 4);
    std::memcpy(buf.data() + o, &v, 4);
}
inline void push_u16(std::vector<uint8_t>& buf, uint16_t v) {
    const size_t o = buf.size();
    buf.resize(o + 2);
    std::memcpy(buf.data() + o, &v, 2);
}
inline void push_bytes(std::vector<uint8_t>& buf, const void* p, size_t n) {
    const size_t o = buf.size();
    buf.resize(o + n);
    if (n > 0) std::memcpy(buf.data() + o, p, n);
}

inline uint32_t read_u32(const uint8_t* d, size_t& off) {
    uint32_t v = 0; std::memcpy(&v, d + off, 4); off += 4; return v;
}
inline float read_f32(const uint8_t* d, size_t& off) {
    float v = 0.0f; std::memcpy(&v, d + off, 4); off += 4; return v;
}
inline uint16_t read_u16(const uint8_t* d, size_t& off) {
    uint16_t v = 0; std::memcpy(&v, d + off, 2); off += 2; return v;
}

// Deterministic zero-overhead blockwise Walsh-Hadamard + Rademacher sign transform (orthogonal, self-inverse!)
// Works cleanly on any vector length by decomposing into largest power-of-2 blocks >= 16 (e.g. 256 for 512/768/2304/3072).
inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline void fwht_pow2_inplace(double* x, size_t n) noexcept {
    for (size_t len = 1; len < n; len <<= 1) {
        for (size_t i = 0; i < n; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                const double u = x[i + j];
                const double v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (size_t i = 0; i < n; ++i) x[i] *= inv;
}

inline void block_rht_forward(double* x, size_t n, uint64_t seed) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (splitmix64(seed ^ (i * 0x517CC1B727220A95ULL)) & 1ULL) x[i] = -x[i];
    }
    size_t pos = 0;
    while (pos < n) {
        size_t rem = n - pos;
        size_t blk = 256;
        while (blk > rem) blk >>= 1;
        if (blk >= 2) fwht_pow2_inplace(x + pos, blk);
        pos += blk;
    }
}

inline void block_rht_inverse(double* x, size_t n, uint64_t seed) noexcept {
    size_t pos = 0;
    while (pos < n) {
        size_t rem = n - pos;
        size_t blk = 256;
        while (blk > rem) blk >>= 1;
        if (blk >= 2) fwht_pow2_inplace(x + pos, blk);
        pos += blk;
    }
    for (size_t i = 0; i < n; ++i) {
        if (splitmix64(seed ^ (i * 0x517CC1B727220A95ULL)) & 1ULL) x[i] = -x[i];
    }
}

// Optimal Gaussian Lloyd-Max codebooks for b in {1, 2, 3, 4} bits (unit variance N(0,1))
inline const double* lloyd_max_gaussian_lut(uint8_t bits) noexcept {
    static constexpr double k1[2] = {-0.79788456, 0.79788456};
    static constexpr double k2[4] = {-1.51041761, -0.45278004, 0.45278004, 1.51041761};
    static constexpr double k3[8] = {
        -2.15194567, -1.34390927, -0.75600525, -0.24509416,
         0.24509416,  0.75600525,  1.34390927,  2.15194567
    };
    static constexpr double k4[16] = {
        -2.732578, -2.069015, -1.618049, -1.256235, -0.942343, -0.656757, -0.388049, -0.128397,
         0.128397,  0.388049,  0.656757,  0.942343,  1.256235,  1.618049,  2.069015,  2.732578
    };
    switch (bits) {
        case 1: return k1;
        case 2: return k2;
        case 3: return k3;
        default: return k4;
    }
}

inline size_t packed_vec_bytes(size_t len, uint8_t bits) noexcept {
    // 2B FP16 vector RMS scale + ceil(len * bits / 8)
    return 2u + (len * static_cast<size_t>(bits) + 7u) / 8u;
}

// Quantize vector x[0..len-1] with optional block-RHT + optimal b-bit Lloyd-Max + LSQ scale!
inline void encode_lloyd_vec(
    const double* x_in, size_t len, uint8_t bits, uint64_t rht_seed,
    std::vector<uint8_t>& out, std::vector<double>* recon_out = nullptr)
{
    std::vector<double> v(x_in, x_in + len);
    if (rht_seed != 0) block_rht_forward(v.data(), len, rht_seed);

    double s2 = 0.0;
    for (double a : v) s2 += a * a;
    double rms = std::sqrt(s2 / static_cast<double>(std::max<size_t>(1, len)));
    if (rms < 1e-12) rms = 1e-12;

    const double* lut = lloyd_max_gaussian_lut(bits);
    const int n_lv = 1 << bits;
    std::vector<uint8_t> codes(len, 0u);

    // 2 passes: quantize at rms, then LSQ refine scale
    double sc = rms;
    for (int pass = 0; pass < 2; ++pass) {
        const double inv = 1.0 / std::max(sc, 1e-12);
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < len; ++i) {
            const double vn = v[i] * inv;
            int best = 0;
            double best_d = std::abs(vn - lut[0]);
            for (int lv = 1; lv < n_lv; ++lv) {
                const double d = std::abs(vn - lut[lv]);
                if (d < best_d) { best_d = d; best = lv; }
            }
            codes[i] = static_cast<uint8_t>(best);
            num += v[i] * lut[best];
            den += lut[best] * lut[best];
        }
        if (den > 1e-12 && num > 0.0) sc = num / den;
    }

    const uint16_t sc16 = spectral::kernels::float_to_f16(static_cast<float>(sc));
    const double sc_q = static_cast<double>(spectral::kernels::f16_to_float(sc16));
    push_u16(out, sc16);

    // Tight bit-packer supporting arbitrary bits in {1, 2, 3, 4}
    const size_t nbytes = (len * static_cast<size_t>(bits) + 7u) / 8u;
    const size_t base = out.size();
    out.resize(base + nbytes, 0u);
    size_t bit_pos = 0;
    for (size_t i = 0; i < len; ++i) {
        uint32_t c = codes[i];
        for (uint8_t b = 0; b < bits; ++b, ++bit_pos) {
            if ((c >> b) & 1u) out[base + (bit_pos >> 3)] |= static_cast<uint8_t>(1u << (bit_pos & 7u));
        }
    }

    if (recon_out) {
        recon_out->resize(len);
        for (size_t i = 0; i < len; ++i) (*recon_out)[i] = lut[codes[i]] * sc_q;
        if (rht_seed != 0) block_rht_inverse(recon_out->data(), len, rht_seed);
    }
}

inline void decode_lloyd_vec(
    const uint8_t* data, size_t& off, size_t len, uint8_t bits, uint64_t rht_seed,
    std::vector<double>& out_vec)
{
    const uint16_t sc16 = read_u16(data, off);
    const double sc = static_cast<double>(spectral::kernels::f16_to_float(sc16));
    const double* lut = lloyd_max_gaussian_lut(bits);

    const size_t nbytes = (len * static_cast<size_t>(bits) + 7u) / 8u;
    const uint8_t* p = data + off;
    off += nbytes;

    out_vec.resize(len);
    size_t bit_pos = 0;
    for (size_t i = 0; i < len; ++i) {
        uint32_t c = 0;
        for (uint8_t b = 0; b < bits; ++b, ++bit_pos) {
            if ((p[bit_pos >> 3] >> (bit_pos & 7u)) & 1u) c |= (1u << b);
        }
        out_vec[i] = lut[c] * sc;
    }
    if (rht_seed != 0) block_rht_inverse(out_vec.data(), len, rht_seed);
}

// ============================================================================
// Baseline 1: Exact FP16 Truncated SVD (strictly <= budget_bytes)
// ============================================================================
inline std::vector<uint8_t> encode_baseline1_fp16_svd(
    const ExactSvd& svd, size_t budget_bytes, uint32_t& rank_used_out)
{
    constexpr size_t kHdr = 16u;
    const size_t bytes_per_rank = (static_cast<size_t>(svd.M) + svd.N) * 2u + 4u;
    uint32_t r = 0;
    if (budget_bytes >= kHdr + bytes_per_rank) {
        r = static_cast<uint32_t>(std::min<size_t>(svd.K, (budget_bytes - kHdr) / bytes_per_rank));
    }
    rank_used_out = r;

    std::vector<uint8_t> out;
    out.reserve(kHdr + r * bytes_per_rank);
    push_u32(out, 0x31445653u); // "SVD1"
    push_u32(out, svd.M);
    push_u32(out, svd.N);
    push_u32(out, r);
    for (uint32_t k = 0; k < r; ++k) {
        push_f32(out, static_cast<float>(svd.S[k]));
        const double* uk = svd.U_rows.data() + static_cast<size_t>(k) * svd.M;
        const double* vk = svd.V_rows.data() + static_cast<size_t>(k) * svd.N;
        for (uint32_t i = 0; i < svd.M; ++i) push_u16(out, spectral::kernels::float_to_f16(static_cast<float>(uk[i])));
        for (uint32_t j = 0; j < svd.N; ++j) push_u16(out, spectral::kernels::float_to_f16(static_cast<float>(vk[j])));
    }
    return out;
}

inline std::vector<float> decode_baseline1_fp16_svd(const std::vector<uint8_t>& buf) {
    size_t off = 0;
    const uint32_t magic = read_u32(buf.data(), off);
    (void)magic;
    const uint32_t M = read_u32(buf.data(), off);
    const uint32_t N = read_u32(buf.data(), off);
    const uint32_t r = read_u32(buf.data(), off);
    std::vector<float> W(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> u(M), v(N);
    for (uint32_t k = 0; k < r; ++k) {
        const float s = read_f32(buf.data(), off);
        for (uint32_t i = 0; i < M; ++i) u[i] = spectral::kernels::f16_to_float(read_u16(buf.data(), off)) * s;
        for (uint32_t j = 0; j < N; ++j) v[j] = spectral::kernels::f16_to_float(read_u16(buf.data(), off));
        for (uint32_t i = 0; i < M; ++i) {
            float* Wr = W.data() + static_cast<size_t>(i) * N;
            const float ui = u[i];
            for (uint32_t j = 0; j < N; ++j) Wr[j] += ui * v[j];
        }
    }
    return W;
}

// ============================================================================
// Baseline 2: Best of Uniform Dense Quantization (1b/2b/4b) OR Magnitude Pruning + Sparse COO
// ============================================================================
inline std::vector<uint8_t> encode_baseline2_quant_or_prune(
    const float* W, uint32_t M, uint32_t N, size_t budget_bytes, std::string& mode_used)
{
    const size_t total = static_cast<size_t>(M) * N;
    // Candidate A: Dense uniform 1-bit sign with per-row FP16 scale (if fits!)
    const size_t dense1_bytes = 16u + static_cast<size_t>(M) * 2u + (total + 7u) / 8u;
    const size_t dense2_bytes = 16u + static_cast<size_t>(M) * 2u + (total * 2u + 7u) / 8u;

    if (budget_bytes >= dense2_bytes) {
        mode_used = "Unif-2b";
        std::vector<uint8_t> out;
        out.reserve(dense2_bytes);
        push_u32(out, 0x32514E55u); // "UNQ2"
        push_u32(out, M); push_u32(out, N); push_u32(out, 2u);
        const size_t sc_off = out.size();
        out.resize(sc_off + static_cast<size_t>(M) * 2u, 0u);
        const size_t data_off = out.size();
        out.resize(data_off + (total * 2u + 7u) / 8u, 0u);
        static constexpr float kL2[4] = {-1.5f, -0.5f, 0.5f, 1.5f};
        for (uint32_t r = 0; r < M; ++r) {
            const float* Wr = W + static_cast<size_t>(r) * N;
            double s2 = 0.0;
            for (uint32_t c = 0; c < N; ++c) s2 += double(Wr[c]) * Wr[c];
            const float rms = static_cast<float>(std::sqrt(s2 / std::max<uint32_t>(1u, N)));
            const float sc = std::max(rms * 0.9957f, 1e-8f);
            const uint16_t sc16 = spectral::kernels::float_to_f16(sc);
            std::memcpy(out.data() + sc_off + r * 2u, &sc16, 2u);
            const float inv = 1.0f / std::max(spectral::kernels::f16_to_float(sc16), 1e-8f);
            for (uint32_t c = 0; c < N; ++c) {
                const float vn = Wr[c] * inv;
                uint8_t q = 0;
                if (vn < -1.0f) q = 0;
                else if (vn < 0.0f) q = 1;
                else if (vn < 1.0f) q = 2;
                else q = 3;
                (void)kL2;
                const size_t idx = static_cast<size_t>(r) * N + c;
                out[data_off + (idx >> 2)] |= static_cast<uint8_t>(q << ((idx & 3u) << 1));
            }
        }
        return out;
    }

    if (budget_bytes >= dense1_bytes) {
        mode_used = "Unif-1b";
        std::vector<uint8_t> out;
        out.reserve(dense1_bytes);
        push_u32(out, 0x31514E55u); // "UNQ1"
        push_u32(out, M); push_u32(out, N); push_u32(out, 1u);
        const size_t sc_off = out.size();
        out.resize(sc_off + static_cast<size_t>(M) * 2u, 0u);
        const size_t data_off = out.size();
        out.resize(data_off + (total + 7u) / 8u, 0u);
        for (uint32_t r = 0; r < M; ++r) {
            const float* Wr = W + static_cast<size_t>(r) * N;
            double abs_sum = 0.0;
            for (uint32_t c = 0; c < N; ++c) abs_sum += std::abs(double(Wr[c]));
            const float sc = static_cast<float>(abs_sum / std::max<uint32_t>(1u, N));
            const uint16_t sc16 = spectral::kernels::float_to_f16(sc);
            std::memcpy(out.data() + sc_off + r * 2u, &sc16, 2u);
            for (uint32_t c = 0; c < N; ++c) {
                if (Wr[c] >= 0.0f) {
                    const size_t idx = static_cast<size_t>(r) * N + c;
                    out[data_off + (idx >> 3)] |= static_cast<uint8_t>(1u << (idx & 7u));
                }
            }
        }
        return out;
    }

    // Candidate B: Magnitude Pruning + Compact 4-byte Sparse COO (24-bit flat index + signed int8 value!)
    // Supports matrices up to 16.7M entries (768x768 = 589K, 3072x768 = 2.36M).
    mode_used = "Prune-COO4B";
    constexpr size_t kHdr = 20u; // magic, M, N, nnz, scale_f32
    const size_t k_max = (budget_bytes > kHdr) ? std::min(total, (budget_bytes - kHdr) / 4u) : 0u;
    std::vector<uint32_t> idx(total);
    std::iota(idx.begin(), idx.end(), 0u);
    if (k_max > 0 && k_max < total) {
        std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k_max), idx.end(),
            [&](uint32_t a, uint32_t b) { return std::abs(W[a]) > std::abs(W[b]); });
    }
    float max_a = 1e-8f;
    for (size_t i = 0; i < k_max; ++i) max_a = std::max(max_a, std::abs(W[idx[i]]));
    const float sc = max_a / 127.0f;
    const float inv = 1.0f / std::max(sc, 1e-12f);

    std::vector<uint8_t> out;
    out.reserve(kHdr + k_max * 4u);
    push_u32(out, 0x344F4F43u); // "COO4"
    push_u32(out, M);
    push_u32(out, N);
    push_u32(out, static_cast<uint32_t>(k_max));
    push_f32(out, sc);
    for (size_t i = 0; i < k_max; ++i) {
        const uint32_t p = idx[i];
        const int q = std::clamp(static_cast<int>(std::lrintf(W[p] * inv)), -127, 127);
        const uint32_t packed = (p & 0x00FFFFFFu) | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << 24u);
        push_u32(out, packed);
    }
    return out;
}

inline std::vector<float> decode_baseline2_quant_or_prune(const std::vector<uint8_t>& buf) {
    size_t off = 0;
    const uint32_t magic = read_u32(buf.data(), off);
    const uint32_t M = read_u32(buf.data(), off);
    const uint32_t N = read_u32(buf.data(), off);
    const size_t total = static_cast<size_t>(M) * N;
    std::vector<float> W(total, 0.0f);

    if (magic == 0x32514E55u) { // UNQ2
        (void)read_u32(buf.data(), off);
        static constexpr float kL2[4] = {-1.5f, -0.5f, 0.5f, 1.5f};
        std::vector<float> sc(M);
        for (uint32_t r = 0; r < M; ++r) sc[r] = spectral::kernels::f16_to_float(read_u16(buf.data(), off));
        const uint8_t* p = buf.data() + off;
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t c = 0; c < N; ++c) {
                const size_t idx = static_cast<size_t>(r) * N + c;
                const uint8_t q = (p[idx >> 2] >> ((idx & 3u) << 1)) & 3u;
                W[idx] = kL2[q] * sc[r];
            }
        }
    } else if (magic == 0x31514E55u) { // UNQ1
        (void)read_u32(buf.data(), off);
        std::vector<float> sc(M);
        for (uint32_t r = 0; r < M; ++r) sc[r] = spectral::kernels::f16_to_float(read_u16(buf.data(), off));
        const uint8_t* p = buf.data() + off;
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t c = 0; c < N; ++c) {
                const size_t idx = static_cast<size_t>(r) * N + c;
                const bool pos = ((p[idx >> 3] >> (idx & 7u)) & 1u) != 0u;
                W[idx] = pos ? sc[r] : -sc[r];
            }
        }
    } else if (magic == 0x344F4F43u) { // COO4
        const uint32_t nnz = read_u32(buf.data(), off);
        const float sc = read_f32(buf.data(), off);
        for (uint32_t i = 0; i < nnz; ++i) {
            const uint32_t packed = read_u32(buf.data(), off);
            const uint32_t p = packed & 0x00FFFFFFu;
            const int8_t q = static_cast<int8_t>(packed >> 24u);
            if (p < total) W[p] = static_cast<float>(q) * sc;
        }
    }
    return W;
}

// ============================================================================
// R&D Pivot 1: Q-AWSVD (Activation-Whitened SVD + Block-RHT + Rate-Allocated 1/2/3/4b Lloyd-Max
//              + Closed-Form Greedy H-Metric Scalar Gain Refit!)
// ============================================================================
// Given precomputed whitened SVD of M = W * L (where H_cal = L * L^T):
//   M = U * diag(S) * V^T  =>  W_opt_r = sum_{k=0}^{r-1} S[k] * u_k * (L^{-T} v_k)^T
// Each mode k stores:
//   - 1 byte tag (bit-width b_k in {1,2,3,4})
//   - 4 bytes FP32 H-optimal gain alpha_k
//   - quantized RHT(u_k) at b_k bits
//   - quantized RHT(v_tilde_k) at b_k bits (where v_tilde_k = L^{-T} v_k)
// Profile selection (uniform 4b, 3b, 2b, 1b, or waterfilled 4b/2b/1b) is chosen strictly on H_cal!
struct WhitenedSvdCache {
    uint32_t M = 0, N = 0, K = 0;
    std::vector<double> L;       // [N x N] lower triangular Cholesky of H_cal
    std::vector<double> H_cal;   // [N x N]
    std::vector<double> WL;      // [M x N] cached W * L (avoids 30x recomputation!)
    ExactSvd svd_WL;             // SVD of W * L
    std::vector<double> V_tilde; // [K x N]: row k is L^{-T} v_k (input-space right factors!)
};

inline WhitenedSvdCache build_whitened_svd_cache(
    const float* W_f32, uint32_t M, uint32_t N, const std::vector<double>& H_cal, double ridge_rel = 1e-4)
{
    WhitenedSvdCache c;
    c.M = M; c.N = N; c.K = std::min(M, N);
    c.H_cal = H_cal;
    c.L = cholesky_lower(H_cal, N, ridge_rel);

    // Compute and cache WL = W * L [M x N] (L is lower-triangular, AVX2 FMA + parallel!)
    c.WL.assign(static_cast<size_t>(M) * N, 0.0);
    spectral::CCXThreadPool::global().parallel_for(M, [&](size_t r0, size_t r1, size_t) {
        for (size_t r = r0; r < r1; ++r) {
            const float* Wr = W_f32 + r * N;
            double* WLr = c.WL.data() + r * N;
            for (uint32_t k = 0; k < N; ++k) {
                const double wk = static_cast<double>(Wr[k]);
                const double* Lk = c.L.data() + static_cast<size_t>(k) * N;
                const __m256d vwk = _mm256_set1_pd(wk);
                uint32_t j = 0;
                for (; j + 4u <= k + 1u; j += 4u) {
                    _mm256_storeu_pd(WLr + j, _mm256_fmadd_pd(vwk, _mm256_loadu_pd(Lk + j), _mm256_loadu_pd(WLr + j)));
                }
                for (; j <= k; ++j) WLr[j] += wk * Lk[j];
            }
        }
    });
    c.svd_WL = compute_exact_svd(c.WL.data(), M, N);

    // Solve L^T * v_tilde_k = v_k for all k
    c.V_tilde.assign(static_cast<size_t>(c.K) * N, 0.0);
    for (uint32_t k = 0; k < c.K; ++k) {
        solve_LT(c.L, N, c.svd_WL.V_rows.data() + static_cast<size_t>(k) * N,
                 c.V_tilde.data() + static_cast<size_t>(k) * N);
    }
    return c;
}

inline std::vector<uint8_t> encode_pivot1_qawsvd_with_bits(
    const float* W_f32, const WhitenedSvdCache& wc, size_t budget_bytes,
    const std::vector<uint8_t>& mode_bits_plan, double& calib_rel_mse_out,
    std::vector<float>* W_hat_out = nullptr)
{
    (void)W_f32;
    const uint32_t M = wc.M, N = wc.N;
    constexpr size_t kHdr = 16u;
    constexpr uint64_t kSeedU = 0xA11CE5EED0000001ULL;
    constexpr uint64_t kSeedV = 0xB0B55EED00000002ULL;

    // Determine how many modes from plan fit inside budget_bytes
    std::vector<uint8_t> bits_used;
    size_t used = kHdr;
    for (uint32_t k = 0; k < wc.K && k < mode_bits_plan.size(); ++k) {
        const uint8_t b = mode_bits_plan[k];
        const size_t mode_sz = 1u + 4u + packed_vec_bytes(M, b) + packed_vec_bytes(N, b);
        if (used + mode_sz > budget_bytes) break;
        used += mode_sz;
        bits_used.push_back(b);
    }
    const uint32_t r = static_cast<uint32_t>(bits_used.size());

    // Start from cached RL = W * L (O(M*N) copy instead of O(M*N^2) matmul!)
    std::vector<double> RL = wc.WL;
    double total_e = 0.0;
    for (double v : RL) total_e += v * v;

    std::vector<uint8_t> out;
    out.reserve(used);
    push_u32(out, 0x31574151u); // "QAW1"
    push_u32(out, M);
    push_u32(out, N);
    push_u32(out, r);

    if (W_hat_out) W_hat_out->assign(static_cast<size_t>(M) * N, 0.0f);

    std::vector<double> u_q, v_q, LT_vq(N);
    for (uint32_t k = 0; k < r; ++k) {
        const uint8_t b = bits_used[k];
        const double* uk = wc.svd_WL.U_rows.data() + static_cast<size_t>(k) * M;
        const double* vk = wc.V_tilde.data() + static_cast<size_t>(k) * N;

        std::vector<uint8_t> u_bytes, v_bytes;
        encode_lloyd_vec(uk, M, b, kSeedU ^ k, u_bytes, &u_q);
        encode_lloyd_vec(vk, N, b, kSeedV ^ k, v_bytes, &v_q);

        // Compute w_q = L^T * v_q (exact whitened right vector of quantized v_q!)
        for (uint32_t j = 0; j < N; ++j) {
            double s = 0.0;
            for (uint32_t i = j; i < N; ++i) s += wc.L[static_cast<size_t>(i) * N + j] * v_q[i];
            LT_vq[j] = s;
        }

        const double nu2 = dot_f64(u_q.data(), u_q.data(), M);
        const double nw2 = dot_f64(LT_vq.data(), LT_vq.data(), N);
        double num = 0.0;
        for (uint32_t i = 0; i < M; ++i) {
            num += u_q[i] * dot_f64(RL.data() + static_cast<size_t>(i) * N, LT_vq.data(), N);
        }
        const float alpha = (nu2 * nw2 > 1e-24) ? static_cast<float>(num / (nu2 * nw2)) : 0.0f;

        // AVX2 Deflate RL <- RL - alpha * u_q * (L^T v_q)^T
        for (uint32_t i = 0; i < M; ++i) {
            const double au = -static_cast<double>(alpha) * u_q[i];
            const __m256d vau = _mm256_set1_pd(au);
            double* RLr = RL.data() + static_cast<size_t>(i) * N;
            uint32_t j = 0;
            for (; j + 4 <= N; j += 4) {
                _mm256_storeu_pd(RLr + j, _mm256_fmadd_pd(vau, _mm256_loadu_pd(LT_vq.data() + j), _mm256_loadu_pd(RLr + j)));
            }
            for (; j < N; ++j) RLr[j] += au * LT_vq[j];
        }
        if (W_hat_out) {
            for (uint32_t i = 0; i < M; ++i) {
                const float au = alpha * static_cast<float>(u_q[i]);
                float* Wr = W_hat_out->data() + static_cast<size_t>(i) * N;
                for (uint32_t j = 0; j < N; ++j) Wr[j] += au * static_cast<float>(v_q[j]);
            }
        }

        out.push_back(b);
        push_f32(out, alpha);
        push_bytes(out, u_bytes.data(), u_bytes.size());
        push_bytes(out, v_bytes.data(), v_bytes.size());
    }

    double err_e = 0.0;
    for (double v : RL) err_e += v * v;
    calib_rel_mse_out = (total_e > 1e-30) ? (err_e / total_e) : 0.0;
    return out;
}

// Auto-select best bit-allocation profile strictly on X_calib (H_cal) within budget_bytes!
inline std::vector<uint8_t> encode_pivot1_qawsvd(
    const float* W_f32, const WhitenedSvdCache& wc, size_t budget_bytes, std::string& plan_tag_out,
    bool fast_grid = false)
{
    struct Cand {
        std::string name;
        std::vector<uint8_t> plan;
    };
    std::vector<Cand> cands;
    if (fast_grid) {
        // Fast 2-candidate grid (b4 and waterfilled 4/3/2) for 60-matrix multi-layer cascade
        cands.push_back({"b4", std::vector<uint8_t>(wc.K, 4u)});
        std::vector<uint8_t> wf2(wc.K, 2u);
        for (uint32_t k = 0; k < wc.K; ++k) {
            const double ratio = (wc.svd_WL.S[0] > 1e-12) ? (wc.svd_WL.S[k] / wc.svd_WL.S[0]) : 0.0;
            if (ratio >= 0.25) wf2[k] = 4u;
            else if (ratio >= 0.08) wf2[k] = 3u;
            else wf2[k] = 2u;
        }
        cands.push_back({"wf432", std::move(wf2)});
    } else {
        for (uint8_t b : {uint8_t(4), uint8_t(3), uint8_t(2), uint8_t(1)}) {
            cands.push_back({"b" + std::to_string(b), std::vector<uint8_t>(wc.K, b)});
        }
        std::vector<uint8_t> wf(wc.K, 1u);
        for (uint32_t k = 0; k < wc.K; ++k) {
            const double ratio = (wc.svd_WL.S[0] > 1e-12) ? (wc.svd_WL.S[k] / wc.svd_WL.S[0]) : 0.0;
            if (ratio >= 0.35) wf[k] = 4u;
            else if (ratio >= 0.14) wf[k] = 3u;
            else if (ratio >= 0.05) wf[k] = 2u;
            else wf[k] = 1u;
        }
        cands.push_back({"wf4321", std::move(wf)});
        std::vector<uint8_t> wf2(wc.K, 2u);
        for (uint32_t k = 0; k < wc.K; ++k) {
            const double ratio = (wc.svd_WL.S[0] > 1e-12) ? (wc.svd_WL.S[k] / wc.svd_WL.S[0]) : 0.0;
            if (ratio >= 0.25) wf2[k] = 4u;
            else if (ratio >= 0.08) wf2[k] = 3u;
            else wf2[k] = 2u;
        }
        cands.push_back({"wf432", std::move(wf2)});
    }

    double best_mse = 1e30;
    std::vector<uint8_t> best_buf;
    plan_tag_out = "none";
    for (const auto& c : cands) {
        double mse = 1e30;
        auto buf = encode_pivot1_qawsvd_with_bits(W_f32, wc, budget_bytes, c.plan, mse, nullptr);
        if (mse < best_mse) {
            best_mse = mse;
            best_buf = std::move(buf);
            plan_tag_out = c.name;
        }
    }
    return best_buf;
}

inline std::vector<float> decode_pivot1_qawsvd(const std::vector<uint8_t>& buf) {
    constexpr uint64_t kSeedU = 0xA11CE5EED0000001ULL;
    constexpr uint64_t kSeedV = 0xB0B55EED00000002ULL;
    size_t off = 0;
    const uint32_t magic = read_u32(buf.data(), off);
    (void)magic;
    const uint32_t M = read_u32(buf.data(), off);
    const uint32_t N = read_u32(buf.data(), off);
    const uint32_t r = read_u32(buf.data(), off);

    std::vector<float> W(static_cast<size_t>(M) * N, 0.0f);
    std::vector<double> u_q, v_q;
    for (uint32_t k = 0; k < r; ++k) {
        const uint8_t b = buf[off++];
        const float alpha = read_f32(buf.data(), off);
        decode_lloyd_vec(buf.data(), off, M, b, kSeedU ^ k, u_q);
        decode_lloyd_vec(buf.data(), off, N, b, kSeedV ^ k, v_q);
        for (uint32_t i = 0; i < M; ++i) {
            const float au = alpha * static_cast<float>(u_q[i]);
            float* Wr = W.data() + static_cast<size_t>(i) * N;
            for (uint32_t j = 0; j < N; ++j) Wr[j] += au * static_cast<float>(v_q[j]);
        }
    }
    return W;
}

// ============================================================================
// R&D Pivot 2 (Single Matrix): Hybrid Q-AWSVD + Compact 4-Byte H-Weighted Sparse Residual
// ============================================================================
inline std::vector<uint8_t> encode_pivot2_hybrid_qawsvd_sparse(
    const float* W_f32, const WhitenedSvdCache& wc, size_t budget_bytes, std::string& tag_out)
{
    const uint32_t M = wc.M, N = wc.N;
    const size_t total = static_cast<size_t>(M) * N;
    std::vector<float> sqrt_H(N, 1.0f);
    for (uint32_t c = 0; c < N; ++c) sqrt_H[c] = static_cast<float>(std::sqrt(std::max(wc.H_cal[static_cast<size_t>(c) * N + c], 1e-12)));

    // Reserve ~15% of budget for H-weighted sparse outlier residual (if budget >= 2000B); else 100% Q-AWSVD
    const size_t sparse_budget = (budget_bytes >= 2048u) ? (budget_bytes * 15u / 100u) : 0u;
    const size_t lr_budget = budget_bytes - sparse_budget - 8u; // 8B outer header

    std::string sub_tag;
    auto lr_buf = encode_pivot1_qawsvd(W_f32, wc, lr_budget, sub_tag);
    auto W_lr = decode_pivot1_qawsvd(lr_buf);

    // Remaining budget goes to H-weighted sparse outliers on R = W - W_lr
    const size_t rem = (budget_bytes > 8u + lr_buf.size()) ? (budget_bytes - 8u - lr_buf.size()) : 0u;
    constexpr size_t kSpHdr = 8u; // nnz (u32) + scale (f32)
    const size_t k_max = (rem > kSpHdr) ? std::min(total, (rem - kSpHdr) / 4u) : 0u;

    std::vector<float> R(total);
    std::vector<float> score(total);
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < N; ++c) {
            const size_t i = static_cast<size_t>(r) * N + c;
            R[i] = W_f32[i] - W_lr[i];
            score[i] = std::abs(R[i]) * sqrt_H[c];
        }
    }
    std::vector<uint32_t> idx(total);
    std::iota(idx.begin(), idx.end(), 0u);
    if (k_max > 0 && k_max < total) {
        std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k_max), idx.end(),
            [&](uint32_t a, uint32_t b) { return score[a] > score[b]; });
    }
    float max_r = 1e-8f;
    for (size_t i = 0; i < k_max; ++i) max_r = std::max(max_r, std::abs(R[idx[i]]));
    const float sc = max_r / 127.0f;
    const float inv = 1.0f / std::max(sc, 1e-12f);

    std::vector<uint8_t> out;
    out.reserve(8u + lr_buf.size() + kSpHdr + k_max * 4u);
    push_u32(out, 0x32574151u); // "QAW2"
    push_u32(out, static_cast<uint32_t>(lr_buf.size()));
    push_bytes(out, lr_buf.data(), lr_buf.size());
    push_u32(out, static_cast<uint32_t>(k_max));
    push_f32(out, sc);
    for (size_t i = 0; i < k_max; ++i) {
        const uint32_t p = idx[i];
        const int q = std::clamp(static_cast<int>(std::lrintf(R[p] * inv)), -127, 127);
        const uint32_t packed = (p & 0x00FFFFFFu) | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << 24u);
        push_u32(out, packed);
    }
    tag_out = sub_tag + "+sp" + std::to_string(k_max);
    return out;
}

inline std::vector<float> decode_pivot2_hybrid_qawsvd_sparse(const std::vector<uint8_t>& buf) {
    size_t off = 0;
    const uint32_t magic = read_u32(buf.data(), off);
    (void)magic;
    const uint32_t lr_sz = read_u32(buf.data(), off);
    std::vector<uint8_t> lr_buf(buf.begin() + static_cast<std::ptrdiff_t>(off),
                                buf.begin() + static_cast<std::ptrdiff_t>(off + lr_sz));
    off += lr_sz;
    auto W = decode_pivot1_qawsvd(lr_buf);
    const uint32_t nnz = read_u32(buf.data(), off);
    const float sc = read_f32(buf.data(), off);
    for (uint32_t i = 0; i < nnz; ++i) {
        const uint32_t packed = read_u32(buf.data(), off);
        const uint32_t p = packed & 0x00FFFFFFu;
        const int8_t q = static_cast<int8_t>(packed >> 24u);
        if (p < W.size()) W[p] += static_cast<float>(q) * sc;
    }
    return W;
}


// ============================================================================
// Wave 4/5 Frontier v13 Verification Suite:
//   - HT-SR Alpha-Router (`HtsrAlphaRouter`)
//   - Gr-KFAC-QAWM (`GrKfacQawmPool`: KS-1, KS-5, Stiefel ||P^T P - I||_max < 1e-4)
//   - Weyl-Dithered CSA2 KV Cache (`Csa2KvHierarchy`, 890 B/tok)
//   - SM-CDEQ-RLT (`SmCdeqLoopOp`: monotone margin, contraction, AA residual < 1e-4)
// ============================================================================
} // namespace micro_rd

#include <iomanip>
#include <iostream>
#include <random>

#include "spectral/compression/csa2_kv_pool.hpp"
#include "spectral/ops/dynamic_bpw_allocator.hpp"
#include "spectral/ops/spectral_moe_op.hpp"
#include "spectral/physics/spectral_loop_adapter.hpp"

namespace micro_rd {

struct FrontierV13Results {
    // 1. HT-SR Alpha-Router
    bool   htsr_pass            = false;
    double htsr_gauss_alpha     = 0.0;
    double htsr_gauss_reff_rat  = 0.0;
    double htsr_struct_alpha    = 0.0;
    double htsr_struct_reff_rat = 0.0;

    // 2. Gr-KFAC-QAWM (KS-1 & KS-5 & Stiefel Orthogonality)
    bool   gr_kfac_ks1_pass     = false;
    double gr_kfac_ks1_snr_w    = 0.0;
    double gr_kfac_ks1_bpw      = 0.0;
    double gr_kfac_ks1_excess   = 0.0;

    bool   gr_kfac_ks5_pass     = false;
    size_t gr_kfac_wire_bytes   = 0u;
    double gr_kfac_ratio        = 0.0;
    double gr_kfac_oos_snr      = 0.0;
    double gr_kfac_indep_snr    = 0.0;
    double gr_kfac_gain_db      = 0.0;
    double gr_kfac_stiefel_err  = 1.0;
    double gr_kfac_parity_diff  = 0.0;
    bool   gr_kfac_bytes_exact  = false;

    // 3. Weyl-Dithered CSA2 KV Cache
    bool   weyl_kv_pass         = false;
    size_t weyl_bytes_per_tok   = 0u;
    double weyl_drift_off       = 0.0;
    double weyl_drift_on        = 0.0;
    double weyl_drift_red_pct   = 0.0;

    // 4. SM-CDEQ-RLT Monotone Consistency Loop
    bool   sm_cdeq_pass         = false;
    size_t sm_cdeq_wire_bytes   = 0u;
    bool   sm_cdeq_bytes_exact  = false;
    double sm_cdeq_max_residual = 1.0;
    double sm_cdeq_min_margin   = 0.0;
    double sm_cdeq_max_contract = 1.0;
    double sm_cdeq_mean_steps   = 0.0;

    bool all_pass() const noexcept {
        return htsr_pass && gr_kfac_ks1_pass && gr_kfac_ks5_pass &&
               gr_kfac_bytes_exact && (gr_kfac_stiefel_err < 1e-4) &&
               (gr_kfac_parity_diff < 1e-3) && weyl_kv_pass &&
               sm_cdeq_pass && sm_cdeq_bytes_exact;
    }
};

inline FrontierV13Results run_frontier_v13_verification(bool verbose = true) {
    FrontierV13Results res{};
    if (verbose) {
        std::cout << "\n==========================================================================================================================\n";
        std::cout << "WAVE 4 & WAVE 5 FRONTIER v13 VERIFICATION SUITE (HT-SR, Gr-KFAC-QAWM, Weyl-CSA2 KV, SM-CDEQ-RLT)\n";
        std::cout << "==========================================================================================================================\n";
    }

    // ------------------------------------------------------------------------
    // 1. HT-SR Alpha-Router (Bulk Marchenko-Pastur vs Heavy-Tailed Spiked)
    // ------------------------------------------------------------------------
    {
        const uint32_t M = 128u, N = 128u;
        std::mt19937 rng(0x48545352u);
        std::normal_distribution<double> nd(0.0, 1.0 / std::sqrt(static_cast<double>(N)));

        std::vector<double> W_gauss(static_cast<size_t>(M) * N);
        for (double& v : W_gauss) v = nd(rng);
        const auto svd_g = compute_exact_svd(W_gauss.data(), M, N);

        std::vector<double> W_struct(static_cast<size_t>(M) * N, 0.0);
        for (size_t i = 0u; i < W_struct.size(); ++i) W_struct[i] = 0.05 * nd(rng);
        for (uint32_t k = 0u; k < 16u; ++k) {
            const double sv = 2.0 / std::pow(1.0 + 0.5 * static_cast<double>(k), 1.25);
            std::vector<double> u(M), v(N);
            double un2 = 0.0, vn2 = 0.0;
            for (uint32_t r = 0u; r < M; ++r) { u[r] = nd(rng); un2 += u[r] * u[r]; }
            for (uint32_t c = 0u; c < N; ++c) { v[c] = nd(rng); vn2 += v[c] * v[c]; }
            const double iu = 1.0 / std::sqrt(un2), iv = 1.0 / std::sqrt(vn2);
            for (uint32_t r = 0u; r < M; ++r) {
                for (uint32_t c = 0u; c < N; ++c) {
                    W_struct[static_cast<size_t>(r) * N + c] += sv * (u[r] * iu) * (v[c] * iv);
                }
            }
        }
        const auto svd_s = compute_exact_svd(W_struct.data(), M, N);

        spectral::ops::HtsrAlphaRouter router{};
        const auto dec_g = router.classify_from_singular_values(svd_g.S, M, N);
        const auto dec_s = router.classify_from_singular_values(svd_s.S, M, N);

        res.htsr_gauss_alpha     = dec_g.hill_alpha;
        res.htsr_gauss_reff_rat  = dec_g.eff_rank_ratio;
        res.htsr_struct_alpha    = dec_s.hill_alpha;
        res.htsr_struct_reff_rat = dec_s.eff_rank_ratio;
        res.htsr_pass = (dec_g.route == spectral::ops::HtsrCodecRoute::BulkLatticeTrellis) &&
                        (dec_s.route == spectral::ops::HtsrCodecRoute::LowRankQaw);

        if (verbose) {
            std::cout << std::fixed << std::setprecision(3)
                      << "[1. HT-SR Alpha-Router]\n"
                      << "  i.i.d. Gaussian Bulk : alpha=" << dec_g.hill_alpha
                      << " | r_eff/N=" << dec_g.eff_rank_ratio
                      << " -> " << (dec_g.route == spectral::ops::HtsrCodecRoute::BulkLatticeTrellis ? "BulkLatticeTrellis" : "LowRankQaw") << "\n"
                      << "  Heavy-Tailed Spiked  : alpha=" << dec_s.hill_alpha
                      << " | r_eff/N=" << dec_s.eff_rank_ratio
                      << " -> " << (dec_s.route == spectral::ops::HtsrCodecRoute::LowRankQaw ? "LowRankQaw" : "BulkLatticeTrellis")
                      << "  [" << (res.htsr_pass ? "PASS" : "FAIL") << "]\n";
        }
    }

    // ------------------------------------------------------------------------
    // 2A. Gr-KFAC-QAWM KS-1 Control (i.i.d. Gaussian Shannon Cap Verification)
    // ------------------------------------------------------------------------
    {
        const uint32_t E = 4u, M = 64u, N = 128u, T_cal = 128u;
        std::mt19937 rng(0x4B533147u);
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(N)));
        std::vector<std::vector<float>> exps(E, std::vector<float>(static_cast<size_t>(M) * N));
        std::vector<const float*> ptrs(E);
        for (uint32_t e = 0u; e < E; ++e) {
            for (float& v : exps[e]) v = nd(rng);
            ptrs[e] = exps[e].data();
        }
        std::vector<float> X_cal(static_cast<size_t>(T_cal) * N);
        for (float& v : X_cal) v = nd(rng);

        const size_t raw_fp16 = static_cast<size_t>(E) * M * N * 2u;
        const size_t budget   = raw_fp16 / 20u;

        std::vector<uint8_t> wire;
        {
            spectral::ops::GrKfacQawmConfig gcfg{};
            gcfg.num_clusters  = 1u;
            gcfg.basis_rank    = 16u;
            gcfg.basis_bits    = 4u;
            gcfg.landing_iters = 24u;
            auto fitted = spectral::ops::GrKfacQawmPool::fit(ptrs, M, N, X_cal.data(), T_cal, budget, gcfg);
            wire = fitted.serialize();
            // Encoder `fitted` destroyed upon leaving scope!
        }

        spectral::ops::GrKfacQawmPool dec;
        const bool ok = dec.deserialize(wire.data(), wire.size(), raw_fp16);
        double sig2 = 0.0, err2 = 0.0;
        std::vector<float> e_c(N, 0.0f), col(M, 0.0f);
        for (uint32_t e = 0u; e < E; ++e) {
            for (uint32_t c = 0u; c < N; ++c) {
                e_c[c] = 1.0f;
                dec.gemv(e, e_c.data(), col.data());
                e_c[c] = 0.0f;
                for (uint32_t r = 0u; r < M; ++r) {
                    const double a = exps[e][static_cast<size_t>(r) * N + c];
                    const double d = a - static_cast<double>(col[r]);
                    sig2 += a * a;
                    err2 += d * d;
                }
            }
        }
        res.gr_kfac_ks1_bpw    = (static_cast<double>(wire.size()) * 8.0) / static_cast<double>(static_cast<size_t>(E) * M * N);
        res.gr_kfac_ks1_snr_w  = (err2 > 1e-24) ? (10.0 * std::log10(std::max(sig2, 1e-24) / err2)) : 99.9;
        const double limit     = 6.0206 * res.gr_kfac_ks1_bpw + 0.5;
        res.gr_kfac_ks1_excess = res.gr_kfac_ks1_snr_w - limit;
        res.gr_kfac_ks1_pass   = ok && (dec.byte_receipt.reported_bytes == wire.size()) && (res.gr_kfac_ks1_excess <= 0.0);

        if (verbose) {
            std::cout << std::fixed << std::setprecision(3)
                      << "[2A. Gr-KFAC-QAWM KS-1 Control]\n"
                      << "  Wire=" << wire.size() << " B | bpw=" << res.gr_kfac_ks1_bpw
                      << " | SNR_W=" << std::setprecision(2) << res.gr_kfac_ks1_snr_w
                      << " dB | Shannon Cap=" << limit << " dB | excess=" << res.gr_kfac_ks1_excess
                      << " dB  [" << (res.gr_kfac_ks1_pass ? "PASS" : "FAIL") << "]\n";
        }
    }

    // ------------------------------------------------------------------------
    // 2B. Gr-KFAC-QAWM KS-5 Zero-Correlation MoE Pool + Stiefel Landing Check
    // ------------------------------------------------------------------------
    {
        const uint32_t E = 24u, M = 128u, N = 256u, C_true = 4u, K_rt = 2u;
        const uint32_t T_cal = 256u, T_test = 128u, r_sub = 16u;
        const size_t raw_fp16    = static_cast<size_t>(E) * M * N * 2u;
        const size_t pool_budget = raw_fp16 / 50u;

        std::mt19937 rng(0x47524B46u);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<std::vector<float>> cluster_basis(C_true, std::vector<float>(static_cast<size_t>(r_sub) * N));
        for (uint32_t c = 0u; c < C_true; ++c) {
            for (uint32_t k = 0u; k < r_sub; ++k) {
                const float sc = 1.8f / std::pow(1.0f + 0.25f * static_cast<float>(k), 0.7f);
                double n2 = 0.0;
                for (uint32_t j = 0u; j < N; ++j) {
                    const float v = nd(rng);
                    cluster_basis[c][static_cast<size_t>(k) * N + j] = v;
                    n2 += v * v;
                }
                const float inv = sc / static_cast<float>(std::sqrt(n2));
                for (uint32_t j = 0u; j < N; ++j) cluster_basis[c][static_cast<size_t>(k) * N + j] *= inv;
            }
        }

        std::vector<std::vector<float>> exps(E, std::vector<float>(static_cast<size_t>(M) * N));
        std::vector<const float*> ptrs(E);
        const float inv_sqN = 1.0f / std::sqrt(static_cast<float>(N));
        for (uint32_t e = 0u; e < E; ++e) {
            for (float& v : exps[e]) v = nd(rng) * inv_sqN;
            ptrs[e] = exps[e].data();
        }

        auto gen_routed = [&](uint32_t T, uint32_t seed_off,
                              std::vector<float>& X_out,
                              std::vector<uint16_t>& ids_out,
                              std::vector<float>& w_out) {
            std::mt19937 trng(0x61000000u + seed_off);
            X_out.assign(static_cast<size_t>(T) * N, 0.0f);
            ids_out.assign(static_cast<size_t>(T) * K_rt, 0u);
            w_out.assign(static_cast<size_t>(T) * K_rt, 0.5f);
            const uint32_t per_c = E / C_true;
            for (uint32_t t = 0u; t < T; ++t) {
                const uint32_t cid = t % C_true;
                float* xt = X_out.data() + static_cast<size_t>(t) * N;
                for (uint32_t k = 0u; k < r_sub; ++k) {
                    const float z = nd(trng);
                    const float* bk = cluster_basis[cid].data() + static_cast<size_t>(k) * N;
                    for (uint32_t j = 0u; j < N; ++j) xt[j] += z * bk[j];
                }
                for (uint32_t j = 0u; j < N; ++j) xt[j] += 0.03f * nd(trng);
                const uint32_t e0 = cid * per_c + (t / C_true) % per_c;
                const uint32_t e1 = cid * per_c + ((t / C_true) + 1u) % per_c;
                ids_out[static_cast<size_t>(t) * K_rt + 0u] = static_cast<uint16_t>(e0);
                ids_out[static_cast<size_t>(t) * K_rt + 1u] = static_cast<uint16_t>(e1);
                w_out[static_cast<size_t>(t) * K_rt + 0u]   = 0.6f;
                w_out[static_cast<size_t>(t) * K_rt + 1u]   = 0.4f;
            }
        };

        std::vector<float> X_cal, X_test, w_cal, w_test;
        std::vector<uint16_t> ids_cal, ids_test;
        gen_routed(T_cal,  1u,    X_cal,  ids_cal,  w_cal);
        gen_routed(T_test, 7777u, X_test, ids_test, w_test);

        // Reference routed outputs on strictly disjoint X_test
        std::vector<float> Y_ref(static_cast<size_t>(T_test) * M, 0.0f);
        std::vector<float> y_tmp(M, 0.0f);
        for (uint32_t t = 0u; t < T_test; ++t) {
            const float* xt = X_test.data() + static_cast<size_t>(t) * N;
            float* yt = Y_ref.data() + static_cast<size_t>(t) * M;
            for (uint32_t k = 0u; k < K_rt; ++k) {
                const uint16_t e = ids_test[static_cast<size_t>(t) * K_rt + k];
                const float rw   = w_test[static_cast<size_t>(t) * K_rt + k];
                for (uint32_t r = 0u; r < M; ++r) {
                    y_tmp[r] = dot_f32(exps[e].data() + static_cast<size_t>(r) * N, xt, N);
                    yt[r] += rw * y_tmp[r];
                }
            }
        }

        // Fit Gr-KFAC-QAWM -> serialize -> destroy encoder -> deserialize strictly from bytes!
        std::vector<uint8_t> gr_wire;
        {
            spectral::ops::GrKfacQawmConfig gcfg{};
            gcfg.num_clusters  = static_cast<uint16_t>(C_true);
            gcfg.basis_rank    = 18u;
            gcfg.basis_bits    = 4u;
            gcfg.landing_iters = 32u;
            auto fitted = spectral::ops::GrKfacQawmPool::fit(
                ptrs, M, N, X_cal.data(), T_cal, pool_budget, gcfg, ids_cal.data(), K_rt);
            res.gr_kfac_stiefel_err = fitted.max_stiefel_ortho_err;
            gr_wire = fitted.serialize();
        }

        spectral::ops::GrKfacQawmPool dec;
        const bool dec_ok = dec.deserialize(gr_wire.data(), gr_wire.size(), raw_fp16);
        res.gr_kfac_wire_bytes  = gr_wire.size();
        res.gr_kfac_bytes_exact = dec_ok && (dec.byte_receipt.reported_bytes == gr_wire.size());
        res.gr_kfac_ratio       = static_cast<double>(raw_fp16) / static_cast<double>(std::max<size_t>(1u, gr_wire.size()));

        std::vector<float> Y_gr(static_cast<size_t>(T_test) * M, 0.0f);
        std::vector<float> y_sca(M, 0.0f);
        for (uint32_t t = 0u; t < T_test; ++t) {
            const float* xt = X_test.data() + static_cast<size_t>(t) * N;
            float* yt = Y_gr.data() + static_cast<size_t>(t) * M;
            for (uint32_t k = 0u; k < K_rt; ++k) {
                const uint16_t e = ids_test[static_cast<size_t>(t) * K_rt + k];
                const float rw   = w_test[static_cast<size_t>(t) * K_rt + k];
                dec.gemv(e, xt, y_tmp.data());
                if (t < 4u) {
                    dec.gemv_scalar(e, xt, y_sca.data());
                    for (uint32_t r = 0u; r < M; ++r) {
                        res.gr_kfac_parity_diff = std::max(
                            res.gr_kfac_parity_diff, static_cast<double>(std::abs(y_tmp[r] - y_sca[r])));
                    }
                }
                for (uint32_t r = 0u; r < M; ++r) yt[r] += rw * y_tmp[r];
            }
        }

        // Byte-matched independent QAW1-CD baseline
        std::vector<spectral::ops::QawLinearOp> ind_ops(E);
        const size_t per_e_bud = std::max<size_t>(64u, gr_wire.size() / E);
        spectral::ops::QawFitConfig qcfg{};
        qcfg.enable_smoothquant = false;
        qcfg.enable_tikhonov_cv = true;
        qcfg.enable_cd_refit    = true;
        qcfg.enable_caldera     = false;
        qcfg.fast_mode          = true;
        for (uint32_t e = 0u; e < E; ++e) {
            auto fop = spectral::ops::QawLinearOp::fit(exps[e].data(), M, N, X_cal.data(), T_cal, per_e_bud, qcfg);
            auto w = fop.serialize();
            ind_ops[e].deserialize(w.data(), w.size(), static_cast<uint64_t>(M) * N * 2ULL);
        }
        std::vector<float> Y_ind(static_cast<size_t>(T_test) * M, 0.0f);
        for (uint32_t t = 0u; t < T_test; ++t) {
            const float* xt = X_test.data() + static_cast<size_t>(t) * N;
            float* yt = Y_ind.data() + static_cast<size_t>(t) * M;
            for (uint32_t k = 0u; k < K_rt; ++k) {
                const uint16_t e = ids_test[static_cast<size_t>(t) * K_rt + k];
                const float rw   = w_test[static_cast<size_t>(t) * K_rt + k];
                ind_ops[e].gemv_avx2(xt, y_tmp.data());
                for (uint32_t r = 0u; r < M; ++r) yt[r] += rw * y_tmp[r];
            }
        }

        auto calc_snr = [&](const std::vector<float>& Y_hat) -> double {
            double s2 = 0.0, e2 = 0.0;
            for (size_t i = 0u; i < Y_ref.size(); ++i) {
                const double a = Y_ref[i], d = a - static_cast<double>(Y_hat[i]);
                s2 += a * a; e2 += d * d;
            }
            return (e2 > 1e-24) ? (10.0 * std::log10(std::max(s2, 1e-24) / e2)) : 99.9;
        };
        res.gr_kfac_oos_snr   = calc_snr(Y_gr);
        res.gr_kfac_indep_snr = calc_snr(Y_ind);
        res.gr_kfac_gain_db   = res.gr_kfac_oos_snr - res.gr_kfac_indep_snr;
        res.gr_kfac_ks5_pass  = (res.gr_kfac_gain_db >= 1.0) && (res.gr_kfac_stiefel_err < 1e-4);

        if (verbose) {
            std::cout << std::fixed
                      << "[2B. Gr-KFAC-QAWM KS-5 MoE Pool + Stiefel Landing]\n"
                      << "  Wire=" << res.gr_kfac_wire_bytes << " B (" << std::setprecision(1) << res.gr_kfac_ratio << "x FP16)"
                      << " | Stiefel ||P^T P - I||_max=" << std::scientific << std::setprecision(2) << res.gr_kfac_stiefel_err
                      << " | Parity=" << res.gr_kfac_parity_diff << "\n"
                      << std::fixed << std::setprecision(2)
                      << "  Gr-KFAC-QAWM OOS_SNR=" << res.gr_kfac_oos_snr << " dB"
                      << " vs Indep QAW1-CD=" << res.gr_kfac_indep_snr << " dB"
                      << " => gain=" << (res.gr_kfac_gain_db >= 0.0 ? "+" : "") << res.gr_kfac_gain_db
                      << " dB  [" << (res.gr_kfac_ks5_pass ? "PASS" : "FAIL") << "]\n";
        }
    }

    // ------------------------------------------------------------------------
    // 3. Weyl-Dithered CSA2 KV Cache (890 B/tok + Drift Suppression Check)
    // ------------------------------------------------------------------------
    {
        spectral::compression::Csa2KvHierarchyConfig cfg_off{};
        cfg_off.max_latents_per_pool = 512u;
        cfg_off.enable_weyl_dither   = false;

        spectral::compression::Csa2KvHierarchyConfig cfg_on = cfg_off;
        cfg_on.enable_weyl_dither = true;

        spectral::compression::Csa2KvHierarchy kv_off(cfg_off);
        spectral::compression::Csa2KvHierarchy kv_on(cfg_on);
        res.weyl_bytes_per_tok = kv_on.exact_global_bytes_per_token();

        const uint32_t D = cfg_on.head_dim;
        const uint32_t T_kv = 256u;
        std::mt19937 rng(0x5745594Cu);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<float> q_vec(D);
        for (uint32_t d = 0u; d < D; ++d) q_vec[d] = 1.0f / std::sqrt(static_cast<float>(D));

        std::vector<float> kv(D), deq_off(D), deq_on(D);
        double bias_off = 0.0, bias_on = 0.0;
        for (uint32_t t = 0u; t < T_kv; ++t) {
            // Correlated signal with systematic sub-LSB fractional offset (induces rounding drift!)
            for (uint32_t d = 0u; d < D; ++d) {
                kv[d] = (d % 16u == 0u) ? 6.0f : (1.18f + 0.04f * nd(rng));
            }
            kv_off.append_token(20u, kv.data(), nullptr);
            kv_on.append_token(20u, kv.data(), nullptr);
            kv_off.read_compressed_latent(3, t, deq_off.data());
            kv_on.read_compressed_latent(3, t, deq_on.data());

            const double ref_dot = static_cast<double>(dot_f32(q_vec.data(), kv.data(), D));
            const double off_dot = static_cast<double>(dot_f32(q_vec.data(), deq_off.data(), D));
            const double on_dot  = static_cast<double>(dot_f32(q_vec.data(), deq_on.data(), D));
            bias_off += (off_dot - ref_dot);
            bias_on  += (on_dot  - ref_dot);
        }
        res.weyl_drift_off = std::abs(bias_off) / static_cast<double>(T_kv);
        res.weyl_drift_on  = std::abs(bias_on)  / static_cast<double>(T_kv);
        res.weyl_drift_red_pct = (res.weyl_drift_off > 1e-12)
            ? (100.0 * (res.weyl_drift_off - res.weyl_drift_on) / res.weyl_drift_off)
            : 0.0;
        res.weyl_kv_pass = (res.weyl_bytes_per_tok == 890u) && (res.weyl_drift_on < res.weyl_drift_off);

        if (verbose) {
            std::cout << std::fixed
                      << "[3. Weyl-Dithered CSA2 KV Cache]\n"
                      << "  Exact Rate=" << res.weyl_bytes_per_tok << " B/tok"
                      << " | Rounding Drift (OFF)=" << std::setprecision(5) << res.weyl_drift_off
                      << " | Drift (Weyl ON)=" << res.weyl_drift_on
                      << " | Drift Reduction=" << std::setprecision(1) << res.weyl_drift_red_pct << "%"
                      << "  [" << (res.weyl_kv_pass ? "PASS" : "FAIL") << "]\n";
        }
    }

    // ------------------------------------------------------------------------
    // 4. SM-CDEQ-RLT Symplectic-Monotone Consistency Looped Operator
    // ------------------------------------------------------------------------
    {
        const uint32_t D = 128u;
        std::vector<uint8_t> wire;
        {
            auto op = spectral::physics::SmCdeqLoopOp::init_monotone(D, 16u, 0.35f, 3u, 3u, 4u);
            wire = op.serialize();
            // Encoder destroyed here!
        }

        spectral::physics::SmCdeqLoopOp dec;
        const bool ok = dec.deserialize(wire.data(), wire.size());
        res.sm_cdeq_wire_bytes  = wire.size();
        res.sm_cdeq_bytes_exact = ok && (dec.byte_receipt.reported_bytes == wire.size());

        std::mt19937 rng(0x534D4344u);
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(D)));
        const uint32_t T_test = 32u;
        std::vector<float> x(D), y(D);

        double max_res = 0.0, min_margin = 1e9, max_contract = 0.0, sum_steps = 0.0;
        for (uint32_t t = 0u; t < T_test; ++t) {
            for (float& v : x) v = nd(rng);
            spectral::physics::SmCdeqForwardMetrics fm{};
            dec.forward(x.data(), y.data(), &fm);
            max_res      = std::max(max_res, fm.final_residual);
            min_margin   = std::min(min_margin, fm.monotone_margin);
            max_contract = std::max(max_contract, fm.contraction_ratio);
            sum_steps   += static_cast<double>(fm.aa_steps_used);
        }

        res.sm_cdeq_max_residual = max_res;
        res.sm_cdeq_min_margin   = min_margin;
        res.sm_cdeq_max_contract = max_contract;
        res.sm_cdeq_mean_steps   = sum_steps / static_cast<double>(T_test);
        res.sm_cdeq_pass = res.sm_cdeq_bytes_exact &&
                           (res.sm_cdeq_max_residual < 1e-4) &&
                           (res.sm_cdeq_min_margin >= 0.349) &&
                           (res.sm_cdeq_max_contract < 1.0);

        if (verbose) {
            std::cout << std::fixed
                      << "[4. SM-CDEQ-RLT Monotone Consistency Loop]\n"
                      << "  Wire=" << res.sm_cdeq_wire_bytes << " B"
                      << " | Monotone Margin=" << std::setprecision(4) << res.sm_cdeq_min_margin
                      << " (>=0.35)"
                      << " | Max Residual ||z*-f(z*)||=" << std::scientific << std::setprecision(2) << res.sm_cdeq_max_residual
                      << " | Contraction=" << std::fixed << std::setprecision(4) << res.sm_cdeq_max_contract
                      << " | AA Steps=" << std::setprecision(1) << res.sm_cdeq_mean_steps
                      << "  [" << (res.sm_cdeq_pass ? "PASS" : "FAIL") << "]\n";
        }
    }

    return res;
}

} // namespace micro_rd
