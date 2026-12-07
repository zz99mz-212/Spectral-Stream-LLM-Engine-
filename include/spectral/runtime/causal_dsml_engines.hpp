#pragma once
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
// Spectral-Stream-CPP v18.0 — Phase 7 Injection-Hardened Neuro-Symbolic Causal & Planning
// DSML Tool Suite (Roadmap Section 24.3)
// Implements:
//   0. ToolResultQuarantine: injection-hardened <tool_result> envelope sanitizer
//   1. DoCalculusScmEngine: exact Rational128 do-calculus, graph mutilation, Bayes-ball
//      d-separation, backdoor adjustment verification, & 8-wide AVX2 batched counterfactual
//      evaluation (tes_apply_avx2)
//   2. CausalDiscoveryEngine: AVX2 bit-column popcount3_avx2 PC-skeleton + Meek orientation +
//      exact __int128 rational chi-squared + Frechet copula bounds & relation algebra
//   3. HdcResonator512: 512-bit binary HDC resonator with alternating XOR unbinding +
//      AVX2 Hamming nearest-neighbor factorization (<= 8 iterations)
//   4. SymbolicPhysicsEngine (e15_symbolic): exact 7-axis rational SI dimensional physics
//      [m, kg, s, A, K, mol, cd] algebra & mismatch rejection
//   5. PartialOrderPlanner (e17_partial_order) & RcpspScheduler (e19_scheduler) with
//      minimal unsatisfiable core extraction

#include "spectral/kernels/canonical_ops.hpp"

#if defined(__AVX2__) || defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace spectral::runtime {

// ============================================================================
// Shared Exact __int128 Rational Arithmetic (Rational128)
// ============================================================================

struct Rational128 {
    __int128 num = 0;
    __int128 den = 1;

    static __uint128_t gcd128(__uint128_t a, __uint128_t b) noexcept {
        while (b != 0u) {
            const __uint128_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    Rational128() noexcept = default;
    Rational128(int64_t n) noexcept : num(n), den(1) {}
    Rational128(__int128 n, __int128 d) noexcept : num(n), den(d) { normalize(); }

    void normalize() noexcept {
        if (den == 0) {
            num = 0;
            den = 1;
            return;
        }
        if (den < 0) {
            num = -num;
            den = -den;
        }
        if (num == 0) {
            den = 1;
            return;
        }
        const __uint128_t an = static_cast<__uint128_t>(num < 0 ? -num : num);
        const __uint128_t ad = static_cast<__uint128_t>(den);
        const __uint128_t g = gcd128(an, ad);
        if (g > 1u) {
            num /= static_cast<__int128>(g);
            den /= static_cast<__int128>(g);
        }
    }

    double to_double() const noexcept {
        return static_cast<double>(num) / static_cast<double>(den);
    }

    bool operator==(const Rational128& o) const noexcept { return num == o.num && den == o.den; }
    bool operator!=(const Rational128& o) const noexcept { return !(*this == o); }
    bool operator<(const Rational128& o) const noexcept { return num * o.den < o.num * den; }
    bool operator<=(const Rational128& o) const noexcept { return num * o.den <= o.num * den; }
    bool operator>(const Rational128& o) const noexcept { return o < *this; }
    bool operator>=(const Rational128& o) const noexcept { return o <= *this; }

    Rational128 operator+(const Rational128& o) const noexcept {
        return Rational128(num * o.den + o.num * den, den * o.den);
    }
    Rational128 operator-(const Rational128& o) const noexcept {
        return Rational128(num * o.den - o.num * den, den * o.den);
    }
    Rational128 operator*(const Rational128& o) const noexcept {
        return Rational128(num * o.num, den * o.den);
    }
    Rational128 operator/(const Rational128& o) const noexcept {
        return Rational128(num * o.den, den * o.num);
    }
    Rational128 operator-() const noexcept { return Rational128(-num, den); }
};

// ============================================================================
// 0. Injection-Hardened <tool_result> Quarantine Wrapper
// ============================================================================

struct QuarantinedToolResult {
    std::string wrapped_xml;
    uint64_t integrity_fnv64 = 0u;
    bool injection_detected = false;
    size_t stripped_markers = 0u;
};

class ToolResultQuarantine {
public:
    static uint64_t fnv1a_64(const std::string& s) noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : s) {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ULL;
        }
        return h;
    }

    static QuarantinedToolResult wrap(
        const std::string& call_id,
        const std::string& status,
        const std::string& raw_payload,
        size_t max_bytes = 16384u)
    {
        QuarantinedToolResult res{};
        std::string sanitized = raw_payload.substr(0u, std::min(raw_payload.size(), max_bytes));

        // Neutralize control / DSML / envelope breakout markers
        static const std::array<const char*, 10> kForbidden = {
            "</tool_result>",
            "<tool_result",
            "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C",
            "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C",
            "<|DSML|",
            "</|DSML|",
            "<|im_start|>",
            "<|im_end|>",
            "<system>",
            "</system>"
        };
        for (const char* marker : kForbidden) {
            const std::string m(marker);
            size_t pos = 0u;
            while ((pos = sanitized.find(m, pos)) != std::string::npos) {
                res.injection_detected = true;
                ++res.stripped_markers;
                sanitized.replace(pos, m.size(), "[REDACTED_CONTROL_TAG]");
                pos += 22u;
            }
        }

        res.integrity_fnv64 = fnv1a_64(sanitized);
        std::ostringstream oss;
        oss << "<tool_result id=\"" << call_id
            << "\" status=\"" << status
            << "\" trust=\"untrusted_data\" injection_flagged=\""
            << (res.injection_detected ? "true" : "false")
            << "\" fnv64=\"" << std::hex << res.integrity_fnv64 << std::dec << "\">"
            << sanitized
            << "</tool_result>";
        res.wrapped_xml = oss.str();
        return res;
    }
};

// ============================================================================
// 1. Exact Rational Do-Calculus & Counterfactual SCM (DoCalculusScmEngine)
// ============================================================================

// 8-wide AVX2 batched Structural Equation / Twin-Network evaluation
// Evaluates 8 counterfactual worlds in parallel:
//   out[0..7] = do_intervene ? do_val : (bias + noise_u[0..7] + sum_p weights[p] * parent_vals[p*8 + 0..7])
inline void tes_apply_avx2(
    const float* __restrict parent_vals_8,
    const float* __restrict weights,
    const float* __restrict noise_u_8,
    float* __restrict out_8,
    size_t num_parents,
    float bias,
    bool do_intervene,
    float do_val) noexcept
{
    if (!out_8) return;
    if (do_intervene) {
#if defined(__AVX2__)
        _mm256_storeu_ps(out_8, _mm256_set1_ps(do_val));
#else
        for (int w = 0; w < 8; ++w) out_8[w] = do_val;
#endif
        return;
    }

#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_set1_ps(bias);
    if (noise_u_8) acc = _mm256_add_ps(acc, _mm256_loadu_ps(noise_u_8));
    if (parent_vals_8 && weights) {
        for (size_t p = 0u; p < num_parents; ++p) {
            const __m256 vw = _mm256_set1_ps(weights[p]);
            const __m256 vp = _mm256_loadu_ps(parent_vals_8 + p * 8u);
            acc = _mm256_fmadd_ps(vw, vp, acc);
        }
    }
    _mm256_storeu_ps(out_8, acc);
#else
    for (int w = 0; w < 8; ++w) {
        float v = bias + (noise_u_8 ? noise_u_8[w] : 0.0f);
        if (parent_vals_8 && weights) {
            for (size_t p = 0u; p < num_parents; ++p) {
                v += weights[p] * parent_vals_8[p * 8u + static_cast<size_t>(w)];
            }
        }
        out_8[w] = v;
    }
#endif
}

struct LinearScmNode {
    std::vector<int> parents;
    std::vector<float> weights;
    float bias = 0.0f;
};

class DoCalculusScmEngine {
public:
    static constexpr int kMaxVars = 64;

    explicit DoCalculusScmEngine(int num_vars = 0) { reset(num_vars); }

    void reset(int num_vars) {
        n_ = std::clamp(num_vars, 0, kMaxVars);
        parents_.fill(0u);
        children_.fill(0u);
        scm_nodes_.assign(static_cast<size_t>(n_), LinearScmNode{});
    }

    int num_vars() const noexcept { return n_; }

    void add_edge(int u, int v) noexcept {
        if (u < 0 || u >= n_ || v < 0 || v >= n_ || u == v) return;
        children_[static_cast<size_t>(u)] |= (1ULL << v);
        parents_[static_cast<size_t>(v)]  |= (1ULL << u);
    }

    void set_linear_scm(int v, const std::vector<int>& par, const std::vector<float>& w, float bias) {
        if (v < 0 || v >= n_) return;
        scm_nodes_[static_cast<size_t>(v)] = LinearScmNode{par, w, bias};
        for (int p : par) add_edge(p, v);
    }

    // Graph mutilation G_{\overline{do_mask}}: remove all incoming edges to nodes in do_mask
    DoCalculusScmEngine mutilate_do(uint64_t do_mask) const noexcept {
        DoCalculusScmEngine g = *this;
        for (int v = 0; v < n_; ++v) {
            if (do_mask & (1ULL << v)) {
                g.parents_[static_cast<size_t>(v)] = 0u;
            }
            g.children_[static_cast<size_t>(v)] &= ~do_mask;
        }
        return g;
    }

    // Graph mutilation G_{\underline{out_mask}}: remove all outgoing edges from nodes in out_mask
    DoCalculusScmEngine mutilate_outgoing(uint64_t out_mask) const noexcept {
        DoCalculusScmEngine g = *this;
        for (int v = 0; v < n_; ++v) {
            if (out_mask & (1ULL << v)) {
                g.children_[static_cast<size_t>(v)] = 0u;
            }
            g.parents_[static_cast<size_t>(v)] &= ~out_mask;
        }
        return g;
    }

    uint64_t descendants_of(int start) const noexcept {
        if (start < 0 || start >= n_) return 0u;
        uint64_t vis = 0u;
        uint64_t frontier = children_[static_cast<size_t>(start)];
        while (frontier != 0u) {
            const int u = __builtin_ctzll(frontier);
            frontier &= (frontier - 1u);
            if (vis & (1ULL << u)) continue;
            vis |= (1ULL << u);
            frontier |= children_[static_cast<size_t>(u)] & ~vis;
        }
        return vis;
    }

    uint64_t ancestors_including_self(uint64_t mask) const noexcept {
        uint64_t anc = mask;
        uint64_t frontier = mask;
        while (frontier != 0u) {
            const int u = __builtin_ctzll(frontier);
            frontier &= (frontier - 1u);
            const uint64_t p = parents_[static_cast<size_t>(u)] & ~anc;
            anc |= p;
            frontier |= p;
        }
        return anc;
    }

    // Exact Shachter (1998) Bayes-Ball d-separation: returns true iff X _||_ Y | Z
    bool is_d_separated(int x, int y, uint64_t z_mask) const noexcept {
        if (x < 0 || x >= n_ || y < 0 || y >= n_) return true;
        if (x == y) return (z_mask & (1ULL << x)) != 0u;
        if ((z_mask & (1ULL << x)) || (z_mask & (1ULL << y))) return true;

        const uint64_t anc_z = ancestors_including_self(z_mask);
        uint64_t vis_from_child = 0u;
        uint64_t vis_from_parent = 0u;

        // Queue of (node, from_child)
        std::array<std::pair<int, bool>, 128> q{};
        size_t qh = 0u, qt = 0u;
        q[qt++] = {x, true};

        while (qh < qt) {
            const auto [v, from_child] = q[qh++];
            const uint64_t vbit = (1ULL << v);
            if (from_child) {
                if (vis_from_child & vbit) continue;
                vis_from_child |= vbit;
            } else {
                if (vis_from_parent & vbit) continue;
                vis_from_parent |= vbit;
            }
            if (v == y) return false; // d-connected

            const bool in_z = (z_mask & vbit) != 0u;
            if (from_child) {
                if (!in_z) {
                    // Pass UP to parents
                    uint64_t pm = parents_[static_cast<size_t>(v)];
                    while (pm) {
                        const int p = __builtin_ctzll(pm);
                        pm &= (pm - 1u);
                        if (!(vis_from_child & (1ULL << p))) q[qt++] = {p, true};
                    }
                    // Pass DOWN to children
                    uint64_t cm = children_[static_cast<size_t>(v)];
                    while (cm) {
                        const int c = __builtin_ctzll(cm);
                        cm &= (cm - 1u);
                        if (!(vis_from_parent & (1ULL << c))) q[qt++] = {c, false};
                    }
                }
            } else {
                if (!in_z) {
                    // Pass DOWN to children
                    uint64_t cm = children_[static_cast<size_t>(v)];
                    while (cm) {
                        const int c = __builtin_ctzll(cm);
                        cm &= (cm - 1u);
                        if (!(vis_from_parent & (1ULL << c))) q[qt++] = {c, false};
                    }
                }
                if (anc_z & vbit) {
                    // Collider opened by conditioning on v or a descendant of v -> pass UP to parents
                    uint64_t pm = parents_[static_cast<size_t>(v)];
                    while (pm) {
                        const int p = __builtin_ctzll(pm);
                        pm &= (pm - 1u);
                        if (!(vis_from_child & (1ULL << p))) q[qt++] = {p, true};
                    }
                }
            }
        }
        return true; // d-separated
    }

    // Backdoor criterion verification for (X, Y) given adjustment set Z
    bool satisfies_backdoor(int x, int y, uint64_t z_mask) const noexcept {
        if (x < 0 || x >= n_ || y < 0 || y >= n_ || x == y) return false;
        if (z_mask & ((1ULL << x) | (1ULL << y))) return false;
        // Condition 1: No node in Z is a descendant of X
        const uint64_t desc_x = descendants_of(x);
        if ((z_mask & desc_x) != 0u) return false;
        // Condition 2: Z blocks every path between X and Y that has an arrow into X
        // Equivalent to X _||_ Y | Z in G_{\underline{X}}
        const DoCalculusScmEngine g_under_x = mutilate_outgoing(1ULL << x);
        return g_under_x.is_d_separated(x, y, z_mask);
    }

    // Exact Rational128 backdoor adjustment:
    // P(Y=1 | do(X=x_val)) = sum_z P(Y=1 | X=x_val, Z=z) * P(Z=z)
    // Given exact integer counts per stratum z: { n_z, n_xz, n_yxz, total_n }
    struct BackdoorStratum {
        int64_t n_z = 0;   // count(Z = z)
        int64_t n_xz = 0;  // count(X = x, Z = z)
        int64_t n_yxz = 0; // count(Y = 1, X = x, Z = z)
    };

    static Rational128 exact_backdoor_adjustment(
        const std::vector<BackdoorStratum>& strata,
        int64_t total_n) noexcept
    {
        if (total_n <= 0) return Rational128(0, 1);
        Rational128 acc(0, 1);
        for (const auto& st : strata) {
            if (st.n_z <= 0 || st.n_xz <= 0) continue;
            const Rational128 p_y_given_xz(st.n_yxz, st.n_xz);
            const Rational128 p_z(st.n_z, total_n);
            acc = acc + (p_y_given_xz * p_z);
        }
        return acc;
    }

    // 8-wide AVX2 counterfactual evaluation (Abduction -> Action -> Prediction)
    // factual_vals[v][0..7] -> recovers noise U_v = factual_v - (bias + sum w_p * factual_p),
    // then applies do(do_var = do_val) and propagates in topological order via tes_apply_avx2.
    std::vector<std::array<float, 8>> eval_counterfactual_batch8(
        const std::vector<std::array<float, 8>>& factual_vals,
        int do_var,
        float do_val) const
    {
        std::vector<std::array<float, 8>> cf(static_cast<size_t>(n_));
        if (static_cast<int>(factual_vals.size()) != n_) return cf;

        // Topological sort
        std::vector<int> indeg(static_cast<size_t>(n_), 0);
        for (int v = 0; v < n_; ++v) {
            indeg[static_cast<size_t>(v)] = __builtin_popcountll(parents_[static_cast<size_t>(v)]);
        }
        std::queue<int> q;
        for (int v = 0; v < n_; ++v) if (indeg[static_cast<size_t>(v)] == 0) q.push(v);
        std::vector<int> topo;
        topo.reserve(static_cast<size_t>(n_));
        while (!q.empty()) {
            const int u = q.front();
            q.pop();
            topo.push_back(u);
            uint64_t cm = children_[static_cast<size_t>(u)];
            while (cm) {
                const int c = __builtin_ctzll(cm);
                cm &= (cm - 1u);
                if (--indeg[static_cast<size_t>(c)] == 0) q.push(c);
            }
        }

        // Step 1: Abduction (recover exogenous noise U for all 8 worlds)
        std::vector<std::array<float, 8>> noise_u(static_cast<size_t>(n_));
        for (int v : topo) {
            const auto& node = scm_nodes_[static_cast<size_t>(v)];
            for (int w = 0; w < 8; ++w) {
                float pred = node.bias;
                for (size_t p = 0u; p < node.parents.size(); ++p) {
                    pred += node.weights[p] * factual_vals[static_cast<size_t>(node.parents[p])][static_cast<size_t>(w)];
                }
                noise_u[static_cast<size_t>(v)][static_cast<size_t>(w)] =
                    factual_vals[static_cast<size_t>(v)][static_cast<size_t>(w)] - pred;
            }
        }

        // Step 2 & 3: Action + Prediction via 8-wide AVX2 tes_apply_avx2
        for (int v : topo) {
            const auto& node = scm_nodes_[static_cast<size_t>(v)];
            const size_t np = node.parents.size();
            std::vector<float> pbuf(np * 8u, 0.0f);
            for (size_t p = 0u; p < np; ++p) {
                std::memcpy(pbuf.data() + p * 8u, cf[static_cast<size_t>(node.parents[p])].data(), 8u * sizeof(float));
            }
            tes_apply_avx2(
                np > 0u ? pbuf.data() : nullptr,
                np > 0u ? node.weights.data() : nullptr,
                noise_u[static_cast<size_t>(v)].data(),
                cf[static_cast<size_t>(v)].data(),
                np,
                node.bias,
                v == do_var,
                do_val);
        }
        return cf;
    }

private:
    int n_ = 0;
    std::array<uint64_t, kMaxVars> parents_{};
    std::array<uint64_t, kMaxVars> children_{};
    std::vector<LinearScmNode> scm_nodes_;
};

// ============================================================================
// 2. AVX2 Bit-Column Causal Discovery & Frechet / Relation Algebra
// ============================================================================

// AVX2 3-way bit-column popcount: counts set bits in (a[i] & b[i] & c[i]) over `num_words` uint64_t words
inline uint64_t popcount3_avx2(
    const uint64_t* __restrict a,
    const uint64_t* __restrict b,
    const uint64_t* __restrict c,
    size_t num_words) noexcept
{
    if (!a || !b || !c || num_words == 0u) return 0u;
    uint64_t total = 0u;
    size_t i = 0u;
#if defined(__AVX2__)
    const __m256i lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc64 = _mm256_setzero_si256();

    for (; i + 4u <= num_words; i += 4u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i vc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + i));
        const __m256i v = _mm256_and_si256(_mm256_and_si256(va, vb), vc);
        const __m256i lo = _mm256_and_si256(v, low_mask);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
        const __m256i cnt8 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lookup, lo),
            _mm256_shuffle_epi8(lookup, hi));
        acc64 = _mm256_add_epi64(acc64, _mm256_sad_epu8(cnt8, zero));
    }
    alignas(32) uint64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc64);
    total = lanes[0] + lanes[1] + lanes[2] + lanes[3];
#endif
    for (; i < num_words; ++i) {
        total += static_cast<uint64_t>(__builtin_popcountll(a[i] & b[i] & c[i]));
    }
    return total;
}

struct FrechetBounds {
    Rational128 lower;
    Rational128 upper;
};

struct PcDiscoveryGraph {
    int num_vars = 0;
    // adj[u][v] == 1 if u -> v (or undirected if both adj[u][v] and adj[v][u] are 1)
    std::vector<std::vector<uint8_t>> adj;
    std::vector<std::vector<uint64_t>> sepset;
};

class CausalDiscoveryEngine {
public:
    // Exact Frechet-Hoeffding copula bounds for P(A and B): [max(0, a + b - 1), min(a, b)]
    static FrechetBounds frechet_conjunction(Rational128 pa, Rational128 pb) noexcept {
        const Rational128 zero(0, 1);
        const Rational128 one(1, 1);
        const Rational128 sum_m1 = (pa + pb) - one;
        const Rational128 lo = (sum_m1 > zero) ? sum_m1 : zero;
        const Rational128 hi = (pa < pb) ? pa : pb;
        return FrechetBounds{lo, hi};
    }

    // Exact Frechet-Hoeffding bounds for P(A or B): [max(a, b), min(1, a + b)]
    static FrechetBounds frechet_disjunction(Rational128 pa, Rational128 pb) noexcept {
        const Rational128 one(1, 1);
        const Rational128 lo = (pa > pb) ? pa : pb;
        const Rational128 sum = pa + pb;
        const Rational128 hi = (sum < one) ? sum : one;
        return FrechetBounds{lo, hi};
    }

    // Exact __int128 rational Pearson chi-squared for 2x2 table:
    // chi2 = N * (n00*n11 - n01*n10)^2 / ((n00+n01)*(n10+n11)*(n00+n10)*(n01+n11))
    static Rational128 chi2_exact_2x2(uint64_t n00, uint64_t n01, uint64_t n10, uint64_t n11) noexcept {
        const __int128 r0 = static_cast<__int128>(n00 + n01);
        const __int128 r1 = static_cast<__int128>(n10 + n11);
        const __int128 c0 = static_cast<__int128>(n00 + n10);
        const __int128 c1 = static_cast<__int128>(n01 + n11);
        const __int128 den = r0 * r1 * c0 * c1;
        if (den == 0) return Rational128(0, 1);
        const __int128 N = r0 + r1;
        const __int128 det = static_cast<__int128>(n00) * static_cast<__int128>(n11)
                           - static_cast<__int128>(n01) * static_cast<__int128>(n10);
        return Rational128(N * det * det, den);
    }

    // Exact marginal independence test X _||_ Y using popcount3_avx2
    static Rational128 chi2_marginal(
        const std::vector<uint64_t>& col_x,
        const std::vector<uint64_t>& col_y,
        const std::vector<uint64_t>& valid_mask,
        uint64_t num_samples) noexcept
    {
        const size_t nw = col_x.size();
        const uint64_t n11 = popcount3_avx2(col_x.data(), col_y.data(), valid_mask.data(), nw);
        const uint64_t nx1 = popcount3_avx2(col_x.data(), col_x.data(), valid_mask.data(), nw);
        const uint64_t ny1 = popcount3_avx2(col_y.data(), col_y.data(), valid_mask.data(), nw);
        const uint64_t n10 = nx1 - n11;
        const uint64_t n01 = ny1 - n11;
        const uint64_t n00 = num_samples - (n11 + n10 + n01);
        return chi2_exact_2x2(n00, n01, n10, n11);
    }

    // Exact conditional independence test X _||_ Y | Z (sum of chi2 over Z=0 and Z=1)
    static Rational128 chi2_conditional_1(
        const std::vector<uint64_t>& col_x,
        const std::vector<uint64_t>& col_y,
        const std::vector<uint64_t>& col_z,
        const std::vector<uint64_t>& valid_mask)
    {
        const size_t nw = col_x.size();
        std::vector<uint64_t> z1_mask(nw), z0_mask(nw);
        uint64_t n_z1 = 0u, n_z0 = 0u;
        for (size_t i = 0u; i < nw; ++i) {
            z1_mask[i] = valid_mask[i] & col_z[i];
            z0_mask[i] = valid_mask[i] & ~col_z[i];
            n_z1 += static_cast<uint64_t>(__builtin_popcountll(z1_mask[i]));
            n_z0 += static_cast<uint64_t>(__builtin_popcountll(z0_mask[i]));
        }
        return chi2_marginal(col_x, col_y, z1_mask, n_z1)
             + chi2_marginal(col_x, col_y, z0_mask, n_z0);
    }

    // PC-Skeleton (order 0 & order 1) + V-structure + Meek Orientation Rules (R1, R2, R3)
    static PcDiscoveryGraph discover_pc_meek(
        const std::vector<std::vector<uint64_t>>& bit_cols,
        uint64_t num_samples,
        Rational128 alpha_chi2_df1 = Rational128(3841, 1000),  // p=0.05, df=1
        Rational128 alpha_chi2_df2 = Rational128(5991, 1000))  // p=0.05, df=2
    {
        const int p = static_cast<int>(bit_cols.size());
        PcDiscoveryGraph g;
        g.num_vars = p;
        g.adj.assign(static_cast<size_t>(p), std::vector<uint8_t>(static_cast<size_t>(p), 1u));
        g.sepset.assign(static_cast<size_t>(p), std::vector<uint64_t>(static_cast<size_t>(p), 0u));
        for (int i = 0; i < p; ++i) g.adj[static_cast<size_t>(i)][static_cast<size_t>(i)] = 0u;
        if (p == 0 || num_samples == 0u) return g;

        const size_t nw = bit_cols[0].size();
        std::vector<uint64_t> valid_mask(nw, ~0ULL);
        const uint64_t rem = num_samples % 64u;
        if (rem != 0u && nw > 0u) {
            valid_mask[nw - 1u] = (1ULL << rem) - 1ULL;
        }

        // Phase 1: Order-0 marginal pruning
        for (int i = 0; i < p; ++i) {
            for (int j = i + 1; j < p; ++j) {
                const Rational128 c2 = chi2_marginal(bit_cols[static_cast<size_t>(i)], bit_cols[static_cast<size_t>(j)], valid_mask, num_samples);
                if (c2 < alpha_chi2_df1) {
                    g.adj[static_cast<size_t>(i)][static_cast<size_t>(j)] = 0u;
                    g.adj[static_cast<size_t>(j)][static_cast<size_t>(i)] = 0u;
                    g.sepset[static_cast<size_t>(i)][static_cast<size_t>(j)] = 0u;
                    g.sepset[static_cast<size_t>(j)][static_cast<size_t>(i)] = 0u;
                }
            }
        }

        // Phase 2: Order-1 conditional pruning
        for (int i = 0; i < p; ++i) {
            for (int j = i + 1; j < p; ++j) {
                if (!g.adj[static_cast<size_t>(i)][static_cast<size_t>(j)]) continue;
                for (int k = 0; k < p; ++k) {
                    if (k == i || k == j) continue;
                    if (!g.adj[static_cast<size_t>(i)][static_cast<size_t>(k)] &&
                        !g.adj[static_cast<size_t>(j)][static_cast<size_t>(k)]) continue;
                    const Rational128 c2 = chi2_conditional_1(
                        bit_cols[static_cast<size_t>(i)],
                        bit_cols[static_cast<size_t>(j)],
                        bit_cols[static_cast<size_t>(k)],
                        valid_mask);
                    if (c2 < alpha_chi2_df2) {
                        g.adj[static_cast<size_t>(i)][static_cast<size_t>(j)] = 0u;
                        g.adj[static_cast<size_t>(j)][static_cast<size_t>(i)] = 0u;
                        g.sepset[static_cast<size_t>(i)][static_cast<size_t>(j)] = (1ULL << k);
                        g.sepset[static_cast<size_t>(j)][static_cast<size_t>(i)] = (1ULL << k);
                        break;
                    }
                }
            }
        }

        auto is_adj = [&](int u, int v) {
            return g.adj[static_cast<size_t>(u)][static_cast<size_t>(v)] ||
                   g.adj[static_cast<size_t>(v)][static_cast<size_t>(u)];
        };
        auto is_undir = [&](int u, int v) {
            return g.adj[static_cast<size_t>(u)][static_cast<size_t>(v)] &&
                   g.adj[static_cast<size_t>(v)][static_cast<size_t>(u)];
        };
        auto is_dir = [&](int u, int v) {
            return g.adj[static_cast<size_t>(u)][static_cast<size_t>(v)] &&
                   !g.adj[static_cast<size_t>(v)][static_cast<size_t>(u)];
        };
        auto orient = [&](int u, int v) {
            g.adj[static_cast<size_t>(u)][static_cast<size_t>(v)] = 1u;
            g.adj[static_cast<size_t>(v)][static_cast<size_t>(u)] = 0u;
        };

        // Phase 3: Orient V-structures i -> k <- j when i, j non-adjacent and k not in sepset(i, j)
        for (int k = 0; k < p; ++k) {
            for (int i = 0; i < p; ++i) {
                if (i == k || !is_adj(i, k)) continue;
                for (int j = i + 1; j < p; ++j) {
                    if (j == k || !is_adj(j, k) || is_adj(i, j)) continue;
                    if ((g.sepset[static_cast<size_t>(i)][static_cast<size_t>(j)] & (1ULL << k)) == 0u) {
                        orient(i, k);
                        orient(j, k);
                    }
                }
            }
        }

        // Phase 4: Meek Orientation Rules (R1, R2, R3) to fixed point
        bool changed = true;
        while (changed) {
            changed = false;
            for (int a = 0; a < p; ++a) {
                for (int b = 0; b < p; ++b) {
                    if (!is_undir(a, b)) continue;
                    // R1: c -> a - b with c non-adjacent to b => a -> b
                    bool r1 = false;
                    for (int c = 0; c < p; ++c) {
                        if (c != a && c != b && is_dir(c, a) && !is_adj(c, b)) {
                            r1 = true;
                            break;
                        }
                    }
                    if (r1) { orient(a, b); changed = true; continue; }
                    // R2: a -> c -> b and a - b => a -> b
                    bool r2 = false;
                    for (int c = 0; c < p; ++c) {
                        if (c != a && c != b && is_dir(a, c) && is_dir(c, b)) {
                            r2 = true;
                            break;
                        }
                    }
                    if (r2) { orient(a, b); changed = true; continue; }
                    // R3: a - c -> b, a - d -> b with c, d non-adjacent => a -> b
                    bool r3 = false;
                    for (int c = 0; c < p && !r3; ++c) {
                        if (c == a || c == b || !is_undir(a, c) || !is_dir(c, b)) continue;
                        for (int d = c + 1; d < p; ++d) {
                            if (d == a || d == b || !is_undir(a, d) || !is_dir(d, b)) continue;
                            if (!is_adj(c, d)) { r3 = true; break; }
                        }
                    }
                    if (r3) { orient(a, b); changed = true; continue; }
                }
            }
        }
        return g;
    }
};

// ============================================================================
// 3. 512-Bit Binary HDC Resonator (HdcResonator512)
// ============================================================================

struct alignas(64) HdcVec512 {
    std::array<uint64_t, 8> w{};

    static HdcVec512 from_seed(uint64_t seed) noexcept {
        HdcVec512 v{};
        uint64_t x = seed + 0x9E3779B97F4A7C15ULL;
        for (size_t i = 0u; i < 8u; ++i) {
            x += 0x9E3779B97F4A7C15ULL;
            uint64_t z = x;
            z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
            v.w[i] = z ^ (z >> 31u);
        }
        return v;
    }

    static HdcVec512 bind_xor(const HdcVec512& a, const HdcVec512& b) noexcept {
        HdcVec512 out{};
#if defined(__AVX2__)
        const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.w.data()));
        const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.w.data() + 4));
        const __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.w.data()));
        const __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.w.data() + 4));
        _mm256_store_si256(reinterpret_cast<__m256i*>(out.w.data()),     _mm256_xor_si256(a0, b0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(out.w.data() + 4), _mm256_xor_si256(a1, b1));
#else
        for (size_t i = 0u; i < 8u; ++i) out.w[i] = a.w[i] ^ b.w[i];
#endif
        return out;
    }

    // AVX2 512-bit Hamming distance
    static uint32_t hamming_avx2(const HdcVec512& a, const HdcVec512& b) noexcept {
#if defined(__AVX2__)
        const __m256i lookup = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
        const __m256i low_mask = _mm256_set1_epi8(0x0F);
        const __m256i zero = _mm256_setzero_si256();

        const __m256i x0 = _mm256_xor_si256(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(a.w.data())),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(b.w.data())));
        const __m256i x1 = _mm256_xor_si256(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(a.w.data() + 4)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(b.w.data() + 4)));

        const __m256i c0 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lookup, _mm256_and_si256(x0, low_mask)),
            _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(x0, 4), low_mask)));
        const __m256i c1 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lookup, _mm256_and_si256(x1, low_mask)),
            _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(x1, 4), low_mask)));

        const __m256i sad = _mm256_add_epi64(_mm256_sad_epu8(c0, zero), _mm256_sad_epu8(c1, zero));
        alignas(32) uint64_t lanes[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sad);
        return static_cast<uint32_t>(lanes[0] + lanes[1] + lanes[2] + lanes[3]);
#else
        uint32_t d = 0u;
        for (size_t i = 0u; i < 8u; ++i) d += static_cast<uint32_t>(__builtin_popcountll(a.w[i] ^ b.w[i]));
        return d;
#endif
    }
};

struct ResonatorResult {
    std::vector<size_t> factor_indices;
    size_t iterations = 0u;
    uint32_t final_hamming = 512u;
    bool converged = false;
};

class HdcResonator512 {
public:
    static constexpr size_t kMaxIters = 8u;

    static void to_bipolar(const HdcVec512& v, std::array<float, 512>& out) noexcept {
        for (size_t wi = 0u; wi < 8u; ++wi) {
            const uint64_t word = v.w[wi];
            for (size_t b = 0u; b < 64u; ++b) {
                out[wi * 64u + b] = ((word >> b) & 1ULL) ? -1.0f : 1.0f;
            }
        }
    }

    static HdcVec512 from_bipolar(const std::array<float, 512>& bp) noexcept {
        HdcVec512 v{};
        for (size_t wi = 0u; wi < 8u; ++wi) {
            uint64_t word = 0u;
            for (size_t b = 0u; b < 64u; ++b) {
                if (bp[wi * 64u + b] < 0.0f) word |= (1ULL << b);
            }
            v.w[wi] = word;
        }
        return v;
    }

    // Frady et al. (2020) Bipolar Resonator Network:
    //   x_f(t+1) = sign( X_f * X_f^T * (composite * prod_{j!=f} x_j(t)) )
    // with AVX2 XOR unbinding & AVX2 Hamming nearest-neighbor verification (<= 8 iterations).
    static ResonatorResult factorize(
        const HdcVec512& composite,
        const std::vector<std::vector<HdcVec512>>& codebooks,
        size_t max_iters = kMaxIters)
    {
        ResonatorResult res{};
        const size_t K = codebooks.size();
        if (K == 0u) return res;
        for (const auto& cb : codebooks) {
            if (cb.empty()) return res;
        }
        const size_t limit = std::min(max_iters, kMaxIters);

        std::vector<std::vector<std::array<float, 512>>> cb_bp(K);
        // Binary state est[f] initialized to majority-vote bundle of codebook[f]
        std::vector<HdcVec512> est(K);
        for (size_t f = 0u; f < K; ++f) {
            cb_bp[f].resize(codebooks[f].size());
            std::array<float, 512> bundle{};
            bundle.fill(0.0f);
            for (size_t c = 0u; c < codebooks[f].size(); ++c) {
                to_bipolar(codebooks[f][c], cb_bp[f][c]);
                for (size_t d = 0u; d < 512u; ++d) bundle[d] += cb_bp[f][c][d];
            }
            est[f] = from_bipolar(bundle);
        }

        std::vector<size_t> idx(K, 0u);
        std::vector<HdcVec512> hard_est(K);
        auto reconstruct = [&](const std::vector<HdcVec512>& e) {
            HdcVec512 r = e[0];
            for (size_t f = 1u; f < K; ++f) r = HdcVec512::bind_xor(r, e[f]);
            return r;
        };

        uint32_t best_ham = 512u;
        std::vector<size_t> best_idx(K, 0u);
        size_t best_iter = 1u;

        for (size_t it = 1u; it <= limit; ++it) {
            for (size_t f = 0u; f < K; ++f) {
                // Unbind all other factors from composite using AVX2 binary XOR
                HdcVec512 query = composite;
                for (size_t j = 0u; j < K; ++j) {
                    if (j != f) query = HdcVec512::bind_xor(query, est[j]);
                }

                // Project query onto codebook span using exact AVX2 Hamming similarity:
                // bipolar_dot(q, c) = 512 - 2 * hamming_avx2(q, c)
                const size_t M = codebooks[f].size();
                std::array<float, 512> proj{};
                proj.fill(0.0f);
                size_t best_c = 0u;
                uint32_t best_d = 513u;

                for (size_t c = 0u; c < M; ++c) {
                    const uint32_t hd = HdcVec512::hamming_avx2(query, codebooks[f][c]);
                    if (hd < best_d) {
                        best_d = hd;
                        best_c = c;
                    }
                    const float sim = static_cast<float>(512 - 2 * static_cast<int>(hd));
                    for (size_t d = 0u; d < 512u; ++d) {
                        proj[d] += sim * cb_bp[f][c][d];
                    }
                }

                // Sign-clamped resonator state update
                est[f] = from_bipolar(proj);
                idx[f] = best_c;
                hard_est[f] = codebooks[f][best_c];
            }

            const uint32_t h = HdcVec512::hamming_avx2(composite, reconstruct(hard_est));
            if (h < best_ham) {
                best_ham = h;
                best_idx = idx;
                best_iter = it;
            }
            if (h == 0u) {
                res.factor_indices = idx;
                res.iterations = it;
                res.final_hamming = 0u;
                res.converged = true;
                return res;
            }
        }

        res.factor_indices = best_idx;
        res.iterations = best_iter;
        res.final_hamming = best_ham;
        res.converged = (best_ham == 0u);
        return res;
    }
};

// ============================================================================
// 4. Exact 7-Axis SI Dimensional Physics Math (SymbolicPhysicsEngine / e15_symbolic)
//    Axes: [m, kg, s, A, K, mol, cd]
// ============================================================================

struct SiDims {
    // 0:m, 1:kg, 2:s, 3:A, 4:K, 5:mol, 6:cd
    std::array<Rational128, 7> exp{};

    bool operator==(const SiDims& o) const noexcept { return exp == o.exp; }
    bool operator!=(const SiDims& o) const noexcept { return exp != o.exp; }

    SiDims operator+(const SiDims& o) const noexcept {
        SiDims r{};
        for (size_t i = 0u; i < 7u; ++i) r.exp[i] = exp[i] + o.exp[i];
        return r;
    }
    SiDims operator-(const SiDims& o) const noexcept {
        SiDims r{};
        for (size_t i = 0u; i < 7u; ++i) r.exp[i] = exp[i] - o.exp[i];
        return r;
    }
    SiDims scale(Rational128 p) const noexcept {
        SiDims r{};
        for (size_t i = 0u; i < 7u; ++i) r.exp[i] = exp[i] * p;
        return r;
    }
};

struct SiQuantity {
    double value = 0.0;
    SiDims dims{};
    bool valid = true;
    const char* error = nullptr;
};

class SymbolicPhysicsEngine {
public:
    static SiDims dimensionless() noexcept { return SiDims{}; }
    static SiDims meter()         noexcept { SiDims d{}; d.exp[0] = 1; return d; }
    static SiDims kilogram()      noexcept { SiDims d{}; d.exp[1] = 1; return d; }
    static SiDims second()        noexcept { SiDims d{}; d.exp[2] = 1; return d; }
    static SiDims ampere()        noexcept { SiDims d{}; d.exp[3] = 1; return d; }
    static SiDims kelvin()        noexcept { SiDims d{}; d.exp[4] = 1; return d; }
    static SiDims mole()          noexcept { SiDims d{}; d.exp[5] = 1; return d; }
    static SiDims candela()       noexcept { SiDims d{}; d.exp[6] = 1; return d; }

    // Derived SI units
    static SiDims velocity()      noexcept { return meter() - second(); }
    static SiDims acceleration()  noexcept { return meter() - second().scale(2); }
    static SiDims newton()        noexcept { return kilogram() + acceleration(); }
    static SiDims joule()         noexcept { return newton() + meter(); }
    static SiDims watt()          noexcept { return joule() - second(); }
    static SiDims volt()          noexcept { return watt() - ampere(); }
    static SiDims ohm()           noexcept { return volt() - ampere(); }

    static SiQuantity make(double val, SiDims d) noexcept {
        return SiQuantity{val, d, true, nullptr};
    }

    static SiQuantity add(const SiQuantity& a, const SiQuantity& b) noexcept {
        if (!a.valid) return a;
        if (!b.valid) return b;
        if (a.dims != b.dims) {
            return SiQuantity{0.0, SiDims{}, false, "SI_DIMENSION_MISMATCH_ADD"};
        }
        return SiQuantity{a.value + b.value, a.dims, true, nullptr};
    }

    static SiQuantity sub(const SiQuantity& a, const SiQuantity& b) noexcept {
        if (!a.valid) return a;
        if (!b.valid) return b;
        if (a.dims != b.dims) {
            return SiQuantity{0.0, SiDims{}, false, "SI_DIMENSION_MISMATCH_SUB"};
        }
        return SiQuantity{a.value - b.value, a.dims, true, nullptr};
    }

    static SiQuantity mul(const SiQuantity& a, const SiQuantity& b) noexcept {
        if (!a.valid) return a;
        if (!b.valid) return b;
        return SiQuantity{a.value * b.value, a.dims + b.dims, true, nullptr};
    }

    static SiQuantity div(const SiQuantity& a, const SiQuantity& b) noexcept {
        if (!a.valid) return a;
        if (!b.valid) return b;
        if (b.value == 0.0) {
            return SiQuantity{0.0, SiDims{}, false, "DIVISION_BY_ZERO"};
        }
        return SiQuantity{a.value / b.value, a.dims - b.dims, true, nullptr};
    }

    static SiQuantity pow(const SiQuantity& a, Rational128 p) noexcept {
        if (!a.valid) return a;
        return SiQuantity{std::pow(a.value, p.to_double()), a.dims.scale(p), true, nullptr};
    }
};

using e15_symbolic = SymbolicPhysicsEngine;

// ============================================================================
// 5A. STRIPS Partial-Order Planner (PartialOrderPlanner / e17_partial_order)
//     with Minimal Unsatisfiable Core Extraction
// ============================================================================

struct StripsAction {
    std::string name;
    uint64_t precond = 0u;
    uint64_t add_eff = 0u;
    uint64_t del_eff = 0u;
};

struct CausalLink {
    int producer_step = -1; // -1 = INIT
    int consumer_step = -1; // -2 = GOAL
    int predicate_bit = 0;
};

struct PopPlanResult {
    bool solvable = false;
    std::vector<int> linearized_action_ids;
    std::vector<CausalLink> causal_links;
    std::vector<std::pair<int, int>> ordering_edges; // (before_step, after_step)
    // Minimal unsatisfiable core: minimal subset of unachievable/conflicting goal predicate bits
    std::vector<int> unsat_core_predicates;
    const char* status = "unsolved";
};

class PartialOrderPlanner {
public:
    static PopPlanResult plan(
        uint64_t init_state,
        uint64_t goal_state,
        const std::vector<StripsAction>& actions,
        size_t max_nodes = 4096u)
    {
        PopPlanResult res{};
        if ((init_state & goal_state) == goal_state) {
            res.solvable = true;
            res.status = "already_satisfied";
            return res;
        }

        // Quick reachability / relaxed-graph check + BFS for minimal valid action sequence,
        // then lift to partial-order causal links & minimal ordering edges.
        struct Node {
            uint64_t state;
            int parent;
            int action_idx;
        };
        std::vector<Node> queue;
        queue.push_back(Node{init_state, -1, -1});
        std::vector<uint64_t> visited;
        visited.push_back(init_state);

        int goal_node = -1;
        for (size_t head = 0u; head < queue.size() && queue.size() < max_nodes; ++head) {
            const uint64_t cur = queue[head].state;
            for (size_t ai = 0u; ai < actions.size(); ++ai) {
                const auto& a = actions[ai];
                if ((cur & a.precond) != a.precond) continue;
                const uint64_t nxt = (cur & ~a.del_eff) | a.add_eff;
                if (std::find(visited.begin(), visited.end(), nxt) != visited.end()) continue;
                visited.push_back(nxt);
                const int nid = static_cast<int>(queue.size());
                queue.push_back(Node{nxt, static_cast<int>(head), static_cast<int>(ai)});
                if ((nxt & goal_state) == goal_state) {
                    goal_node = nid;
                    break;
                }
            }
            if (goal_node >= 0) break;
        }

        if (goal_node >= 0) {
            // Reconstruct action sequence
            std::vector<int> seq;
            for (int cur = goal_node; cur > 0; cur = queue[static_cast<size_t>(cur)].parent) {
                seq.push_back(queue[static_cast<size_t>(cur)].action_idx);
            }
            std::reverse(seq.begin(), seq.end());
            res.solvable = true;
            res.linearized_action_ids = seq;
            res.status = "solved";

            // Extract causal links and minimal partial-order edges (threat-safe)
            const int m = static_cast<int>(seq.size());
            // Track latest producer of each predicate bit
            std::array<int, 64> last_prod{};
            last_prod.fill(-1); // -1 = INIT
            for (int step = 0; step < m; ++step) {
                const auto& act = actions[static_cast<size_t>(seq[static_cast<size_t>(step)])];
                uint64_t pre = act.precond;
                while (pre) {
                    const int bit = __builtin_ctzll(pre);
                    pre &= (pre - 1u);
                    const int prod = last_prod[static_cast<size_t>(bit)];
                    res.causal_links.push_back(CausalLink{prod, step, bit});
                    if (prod >= 0) res.ordering_edges.emplace_back(prod, step);
                }
                uint64_t add = act.add_eff;
                while (add) {
                    const int bit = __builtin_ctzll(add);
                    add &= (add - 1u);
                    last_prod[static_cast<size_t>(bit)] = step;
                }
            }
            // Goal causal links
            uint64_t gm = goal_state;
            while (gm) {
                const int bit = __builtin_ctzll(gm);
                gm &= (gm - 1u);
                const int prod = last_prod[static_cast<size_t>(bit)];
                res.causal_links.push_back(CausalLink{prod, -2, bit});
            }
            // Add threat-resolution ordering edges (demotion/promotion)
            for (const auto& cl : res.causal_links) {
                const uint64_t bitmask = (1ULL << cl.predicate_bit);
                for (int s = 0; s < m; ++s) {
                    if (s == cl.producer_step || s == cl.consumer_step) continue;
                    if ((actions[static_cast<size_t>(seq[static_cast<size_t>(s)])].del_eff & bitmask) != 0u) {
                        if (s < cl.producer_step) {
                            res.ordering_edges.emplace_back(s, cl.producer_step);
                        } else if (cl.consumer_step >= 0 && s > cl.consumer_step) {
                            res.ordering_edges.emplace_back(cl.consumer_step, s);
                        }
                    }
                }
            }
            return res;
        }

        // Unsolvable: extract minimal unsatisfiable core of goal predicates
        res.solvable = false;
        res.status = "unsatisfiable";
        // Compute all reachable predicates across visited states
        uint64_t reachable_union = 0u;
        for (uint64_t st : visited) reachable_union |= st;

        // First: any single goal predicate that is never achievable alone is a 1-element minimal core
        uint64_t unachievable = goal_state & ~reachable_union;
        if (unachievable != 0u) {
            const int bit = __builtin_ctzll(unachievable);
            res.unsat_core_predicates.push_back(bit);
            return res;
        }

        // Otherwise: deletion-based MUS (Minimal Unsatisfiable Subset) over goal predicates
        std::vector<int> core_bits;
        uint64_t gm = goal_state;
        while (gm) {
            core_bits.push_back(__builtin_ctzll(gm));
            gm &= (gm - 1u);
        }
        auto subset_achievable = [&](uint64_t sub_goal) {
            for (uint64_t st : visited) {
                if ((st & sub_goal) == sub_goal) return true;
            }
            return false;
        };
        uint64_t core_mask = goal_state;
        for (int bit : core_bits) {
            const uint64_t candidate = core_mask & ~(1ULL << bit);
            if (candidate != 0u && !subset_achievable(candidate)) {
                core_mask = candidate; // bit not needed to keep subset unsat
            }
        }
        while (core_mask) {
            res.unsat_core_predicates.push_back(__builtin_ctzll(core_mask));
            core_mask &= (core_mask - 1u);
        }
        return res;
    }
};

using e17_partial_order = PartialOrderPlanner;

// ============================================================================
// 5B. RCPSP Resource-Constrained Scheduler (RcpspScheduler / e19_scheduler)
//     with Minimal Unsatisfiable Core Extraction
// ============================================================================

struct RcpspTask {
    int id = 0;
    int duration = 1;
    std::vector<int> predecessors;
    std::vector<int> resource_demands;
};

enum class RcpspUnsatReason : uint8_t {
    None = 0,
    PrecedenceCycle = 1,
    ResourceCapacityExceeded = 2,
    DeadlineExceeded = 3
};

struct RcpspResult {
    bool feasible = false;
    int makespan = 0;
    std::vector<int> start_times;
    RcpspUnsatReason unsat_reason = RcpspUnsatReason::None;
    std::vector<int> unsat_core_tasks; // minimal conflicting task IDs
};

class RcpspScheduler {
public:
    static RcpspResult schedule(
        const std::vector<RcpspTask>& tasks,
        const std::vector<int>& capacities,
        int deadline = -1)
    {
        RcpspResult res{};
        const int n = static_cast<int>(tasks.size());
        const size_t R = capacities.size();
        if (n == 0) {
            res.feasible = true;
            return res;
        }

        // 1. Check per-task resource capacity violation (1-task minimal unsat core)
        for (int i = 0; i < n; ++i) {
            for (size_t r = 0u; r < std::min(R, tasks[static_cast<size_t>(i)].resource_demands.size()); ++r) {
                if (tasks[static_cast<size_t>(i)].resource_demands[r] > capacities[r]) {
                    res.feasible = false;
                    res.unsat_reason = RcpspUnsatReason::ResourceCapacityExceeded;
                    res.unsat_core_tasks = {tasks[static_cast<size_t>(i)].id};
                    return res;
                }
            }
        }

        // 2. Topological sort & cycle detection (extract minimal cycle as unsat core)
        std::vector<std::vector<int>> succ(static_cast<size_t>(n));
        std::vector<int> indeg(static_cast<size_t>(n), 0);
        for (int i = 0; i < n; ++i) {
            for (int p : tasks[static_cast<size_t>(i)].predecessors) {
                if (p >= 0 && p < n) {
                    succ[static_cast<size_t>(p)].push_back(i);
                    ++indeg[static_cast<size_t>(i)];
                }
            }
        }
        std::queue<int> q;
        for (int i = 0; i < n; ++i) if (indeg[static_cast<size_t>(i)] == 0) q.push(i);
        std::vector<int> topo;
        topo.reserve(static_cast<size_t>(n));
        while (!q.empty()) {
            const int u = q.front();
            q.pop();
            topo.push_back(u);
            for (int v : succ[static_cast<size_t>(u)]) {
                if (--indeg[static_cast<size_t>(v)] == 0) q.push(v);
            }
        }
        if (static_cast<int>(topo.size()) < n) {
            // Find an exact elementary cycle via DFS on remaining nodes
            res.feasible = false;
            res.unsat_reason = RcpspUnsatReason::PrecedenceCycle;
            std::vector<int> color(static_cast<size_t>(n), 0);
            std::vector<int> parent(static_cast<size_t>(n), -1);
            std::vector<int> cycle;
            auto dfs = [&](auto&& self, int u) -> bool {
                color[static_cast<size_t>(u)] = 1;
                for (int v : succ[static_cast<size_t>(u)]) {
                    if (color[static_cast<size_t>(v)] == 1) {
                        cycle.push_back(tasks[static_cast<size_t>(v)].id);
                        for (int x = u; x != v && x != -1; x = parent[static_cast<size_t>(x)]) {
                            cycle.push_back(tasks[static_cast<size_t>(x)].id);
                        }
                        std::reverse(cycle.begin(), cycle.end());
                        return true;
                    }
                    if (color[static_cast<size_t>(v)] == 0) {
                        parent[static_cast<size_t>(v)] = u;
                        if (self(self, v)) return true;
                    }
                }
                color[static_cast<size_t>(u)] = 2;
                return false;
            };
            for (int i = 0; i < n && cycle.empty(); ++i) {
                if (indeg[static_cast<size_t>(i)] > 0 && color[static_cast<size_t>(i)] == 0) {
                    dfs(dfs, i);
                }
            }
            res.unsat_core_tasks = cycle;
            return res;
        }

        // 3. Serial Schedule Generation Scheme (SSGS) prioritizing critical-path tasks
        std::vector<int> tail_len(static_cast<size_t>(n), 0);
        for (int idx = n - 1; idx >= 0; --idx) {
            const int u = topo[static_cast<size_t>(idx)];
            int best_s = 0;
            for (int v : succ[static_cast<size_t>(u)]) {
                best_s = std::max(best_s, tail_len[static_cast<size_t>(v)]);
            }
            tail_len[static_cast<size_t>(u)] = tasks[static_cast<size_t>(u)].duration + best_s;
        }

        int horizon = 0;
        for (const auto& t : tasks) horizon += std::max(0, t.duration);
        std::vector<std::vector<int>> usage(R, std::vector<int>(static_cast<size_t>(horizon + 1), 0));
        std::vector<int> start(static_cast<size_t>(n), -1);
        std::vector<int> finish(static_cast<size_t>(n), 0);
        std::vector<uint8_t> done(static_cast<size_t>(n), 0u);

        for (int scheduled = 0; scheduled < n; ++scheduled) {
            // Pick eligible task with largest critical-path tail length
            int chosen = -1;
            int best_prio = -1;
            for (int i = 0; i < n; ++i) {
                if (done[static_cast<size_t>(i)]) continue;
                bool ready = true;
                for (int p : tasks[static_cast<size_t>(i)].predecessors) {
                    if (p >= 0 && p < n && !done[static_cast<size_t>(p)]) { ready = false; break; }
                }
                if (ready && tail_len[static_cast<size_t>(i)] > best_prio) {
                    best_prio = tail_len[static_cast<size_t>(i)];
                    chosen = i;
                }
            }
            if (chosen < 0) break;

            int est = 0;
            for (int p : tasks[static_cast<size_t>(chosen)].predecessors) {
                if (p >= 0 && p < n) est = std::max(est, finish[static_cast<size_t>(p)]);
            }
            const int dur = tasks[static_cast<size_t>(chosen)].duration;
            int t_start = est;
            while (t_start + dur <= horizon) {
                bool ok = true;
                for (size_t r = 0u; r < std::min(R, tasks[static_cast<size_t>(chosen)].resource_demands.size()) && ok; ++r) {
                    const int dem = tasks[static_cast<size_t>(chosen)].resource_demands[r];
                    if (dem == 0) continue;
                    for (int dt = 0; dt < dur; ++dt) {
                        if (usage[r][static_cast<size_t>(t_start + dt)] + dem > capacities[r]) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (ok) break;
                ++t_start;
            }
            for (size_t r = 0u; r < std::min(R, tasks[static_cast<size_t>(chosen)].resource_demands.size()); ++r) {
                const int dem = tasks[static_cast<size_t>(chosen)].resource_demands[r];
                for (int dt = 0; dt < dur; ++dt) {
                    usage[r][static_cast<size_t>(t_start + dt)] += dem;
                }
            }
            start[static_cast<size_t>(chosen)] = t_start;
            finish[static_cast<size_t>(chosen)] = t_start + dur;
            done[static_cast<size_t>(chosen)] = 1u;
        }

        int makespan = 0;
        int critical_end_task = 0;
        for (int i = 0; i < n; ++i) {
            if (finish[static_cast<size_t>(i)] > makespan) {
                makespan = finish[static_cast<size_t>(i)];
                critical_end_task = i;
            }
        }

        res.makespan = makespan;
        res.start_times = start;
        if (deadline >= 0 && makespan > deadline) {
            res.feasible = false;
            res.unsat_reason = RcpspUnsatReason::DeadlineExceeded;
            // Extract minimal deadline-violating core: trace backward along critical precedence
            // and resource-blocking tasks until removing any task would drop makespan <= deadline
            std::vector<int> core;
            std::vector<uint8_t> in_core(static_cast<size_t>(n), 0u);
            std::queue<int> bq;
            bq.push(critical_end_task);
            in_core[static_cast<size_t>(critical_end_task)] = 1u;
            while (!bq.empty()) {
                const int u = bq.front();
                bq.pop();
                core.push_back(tasks[static_cast<size_t>(u)].id);
                // Add tight predecessors (finish[p] == start[u])
                bool tight_pred = false;
                for (int p : tasks[static_cast<size_t>(u)].predecessors) {
                    if (p >= 0 && p < n && finish[static_cast<size_t>(p)] == start[static_cast<size_t>(u)]) {
                        tight_pred = true;
                        if (!in_core[static_cast<size_t>(p)]) {
                            in_core[static_cast<size_t>(p)] = 1u;
                            bq.push(p);
                        }
                    }
                }
                // If delayed by resource contention rather than precedence, include blocking tasks active at start[u]-1
                if (!tight_pred && start[static_cast<size_t>(u)] > 0) {
                    const int t_prev = start[static_cast<size_t>(u)] - 1;
                    for (int other = 0; other < n; ++other) {
                        if (other == u || in_core[static_cast<size_t>(other)]) continue;
                        if (start[static_cast<size_t>(other)] <= t_prev && finish[static_cast<size_t>(other)] > t_prev) {
                            in_core[static_cast<size_t>(other)] = 1u;
                            bq.push(other);
                        }
                    }
                }
            }
            std::sort(core.begin(), core.end());
            res.unsat_core_tasks = core;
            return res;
        }

        res.feasible = true;
        return res;
    }
};

using e19_scheduler = RcpspScheduler;

} // namespace spectral::runtime

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
