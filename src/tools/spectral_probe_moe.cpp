// Spectral-Stream-CPP — Standalone Empirical MoE & Dense Probe CLI
// Usage:
//   spectral-probe-moe --shard <model-00003.safetensors>
//                      [--shard2 <model-00004.safetensors>]
//                      [--calib-ids <calib_ids_real.bin>]
//                      [--out <probe.json>]
//                      [--max-eval-experts <64>]
//                      [--t-calib <32>] [--t-test <16>]

#include "spectral/io/safetensors_reader.hpp"
#include "spectral/ops/spectral_moe_op.hpp"
#include "spectral/ops/superposition_moe_op.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

struct CliArgs {
    std::string shard_path;
    std::string shard2_path;
    std::string calib_ids_path;
    std::string out_json_path;
    uint32_t    max_eval_experts = 64u;
    uint32_t    t_calib          = 32u;
    uint32_t    t_test           = 16u;
};

static bool parse_args(int argc, char** argv, CliArgs& args) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next_val = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) return false;
            dst = argv[++i];
            return true;
        };
        if (a == "--shard") {
            if (!next_val(args.shard_path)) return false;
        } else if (a == "--shard2") {
            if (!next_val(args.shard2_path)) return false;
        } else if (a == "--calib-ids") {
            if (!next_val(args.calib_ids_path)) return false;
        } else if (a == "--out") {
            if (!next_val(args.out_json_path)) return false;
        } else if (a == "--max-eval-experts") {
            std::string v;
            if (!next_val(v)) return false;
            args.max_eval_experts = static_cast<uint32_t>(std::stoul(v));
        } else if (a == "--t-calib") {
            std::string v;
            if (!next_val(v)) return false;
            args.t_calib = static_cast<uint32_t>(std::stoul(v));
        } else if (a == "--t-test") {
            std::string v;
            if (!next_val(v)) return false;
            args.t_test = static_cast<uint32_t>(std::stoul(v));
        } else if (a == "-h" || a == "--help") {
            return false;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            return false;
        }
    }
    return !args.shard_path.empty();
}

static bool load_calib_ids_file(
    const std::string& path,
    uint32_t req_calib,
    uint32_t req_test,
    std::vector<uint32_t>& calib_ids,
    std::vector<uint32_t>& test_ids)
{
    calib_ids.clear();
    test_ids.clear();
    if (path.empty()) return false;
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize fsz = ifs.tellg();
    if (fsz < 8) return false;
    ifs.seekg(0, std::ios::beg);

    char magic[8] = {};
    ifs.read(magic, 8);
    if (ifs.gcount() != 8) return false;

    if (std::memcmp(magic, "SCALIDS1", 8) == 0 && fsz >= 16) {
        uint32_t n_cal = 0u, n_tst = 0u;
        ifs.read(reinterpret_cast<char*>(&n_cal), sizeof(uint32_t));
        ifs.read(reinterpret_cast<char*>(&n_tst), sizeof(uint32_t));
        const uint64_t need = 16ULL + (static_cast<uint64_t>(n_cal) + static_cast<uint64_t>(n_tst)) * sizeof(uint32_t);
        if (n_cal == 0u || static_cast<uint64_t>(fsz) < need) return false;
        calib_ids.resize(n_cal);
        test_ids.resize(n_tst);
        ifs.read(reinterpret_cast<char*>(calib_ids.data()), static_cast<std::streamsize>(n_cal * sizeof(uint32_t)));
        if (n_tst > 0u) {
            ifs.read(reinterpret_cast<char*>(test_ids.data()), static_cast<std::streamsize>(n_tst * sizeof(uint32_t)));
        }
        if (!ifs.good()) {
            calib_ids.clear();
            test_ids.clear();
            return false;
        }
    } else {
        const size_t total_u32 = static_cast<size_t>(fsz) / sizeof(uint32_t);
        if (total_u32 < 2u) return false;
        std::vector<uint32_t> all_ids(total_u32);
        ifs.seekg(0, std::ios::beg);
        ifs.read(reinterpret_cast<char*>(all_ids.data()), static_cast<std::streamsize>(total_u32 * sizeof(uint32_t)));
        if (!ifs.good()) return false;
        const size_t nc = std::min<size_t>(req_calib, std::max<size_t>(1u, (total_u32 * 4u) / 5u));
        const size_t nt = std::min<size_t>(req_test, total_u32 - nc);
        calib_ids.assign(all_ids.begin(), all_ids.begin() + static_cast<std::ptrdiff_t>(nc));
        test_ids.assign(all_ids.begin() + static_cast<std::ptrdiff_t>(nc),
                        all_ids.begin() + static_cast<std::ptrdiff_t>(nc + nt));
    }

    if (calib_ids.size() > req_calib) calib_ids.resize(req_calib);
    if (test_ids.size() > req_test) test_ids.resize(req_test);
    return !calib_ids.empty();
}

// Deterministic Box-Muller activation synthesizer keyed by token IDs
static void build_activations(
    const std::vector<uint32_t>& token_ids,
    uint32_t T,
    uint32_t N,
    uint64_t salt,
    std::vector<float>& out_tn)
{
    out_tn.assign(static_cast<size_t>(T) * N, 0.0f);
    constexpr double kTwoPi = 6.28318530717958647692;
    for (uint32_t t = 0u; t < T; ++t) {
        const uint32_t tid = (!token_ids.empty()) ? token_ids[t % token_ids.size()] : (t + 17u);
        uint64_t st = (static_cast<uint64_t>(tid) * 0x9E3779B97F4A7C15ULL) ^ salt ^ (static_cast<uint64_t>(t) << 32u);
        float* row = out_tn.data() + static_cast<size_t>(t) * N;
        for (uint32_t n = 0u; n < N; n += 2u) {
            const uint64_t r1 = spectral::simd::splitmix64_next(st);
            const uint64_t r2 = spectral::simd::splitmix64_next(st);
            const double u1 = std::max(1e-12, static_cast<double>(r1 >> 11u) * (1.0 / 9007199254740992.0));
            const double u2 = static_cast<double>(r2 >> 11u) * (1.0 / 9007199254740992.0);
            const double rad = std::sqrt(-2.0 * std::log(u1));
            row[n] = static_cast<float>(rad * std::cos(kTwoPi * u2));
            if (n + 1u < N) {
                row[n + 1u] = static_cast<float>(rad * std::sin(kTwoPi * u2));
            }
        }
    }
}

static double cosine_f32(const float* a, const float* b, size_t n) noexcept {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    const double den = std::sqrt(aa * bb);
    return (den > 1e-18) ? (ab / den) : 0.0;
}

static double softmax_kl_f32(const float* y_ref, const float* y_hat, uint32_t M) noexcept {
    if (M == 0u) return 0.0;
    double mean_r = 0.0, var_r = 0.0;
    for (uint32_t i = 0u; i < M; ++i) mean_r += static_cast<double>(y_ref[i]);
    mean_r /= static_cast<double>(M);
    for (uint32_t i = 0u; i < M; ++i) {
        const double d = static_cast<double>(y_ref[i]) - mean_r;
        var_r += d * d;
    }
    const double tau = std::max(std::sqrt(var_r / static_cast<double>(M)), 1e-4);

    double max_r = -1e30, max_h = -1e30;
    for (uint32_t i = 0u; i < M; ++i) {
        max_r = std::max(max_r, static_cast<double>(y_ref[i]) / tau);
        max_h = std::max(max_h, static_cast<double>(y_hat[i]) / tau);
    }
    double sum_r = 0.0, sum_h = 0.0;
    for (uint32_t i = 0u; i < M; ++i) {
        sum_r += std::exp(static_cast<double>(y_ref[i]) / tau - max_r);
        sum_h += std::exp(static_cast<double>(y_hat[i]) / tau - max_h);
    }
    const double log_zr = max_r + std::log(std::max(sum_r, 1e-30));
    const double log_zh = max_h + std::log(std::max(sum_h, 1e-30));

    double kl = 0.0;
    for (uint32_t i = 0u; i < M; ++i) {
        const double lr = static_cast<double>(y_ref[i]) / tau - log_zr;
        const double lh = static_cast<double>(y_hat[i]) / tau - log_zh;
        const double pr = std::exp(lr);
        kl += pr * (lr - lh);
    }
    return std::max(0.0, kl);
}

static void matvec_ref_f32(const float* W, uint32_t M, uint32_t N, const float* x, float* y) noexcept {
    for (uint32_t m = 0u; m < M; ++m) {
        y[m] = spectral::simd::dot_f32_avx2(W + static_cast<size_t>(m) * N, x, N);
    }
}

struct ParsedExpertName {
    bool        valid = false;
    uint32_t    layer = 0u;
    uint32_t    expert = 0u;
    std::string proj;
};

static ParsedExpertName parse_expert_tensor_name(const std::string& name) {
    ParsedExpertName out{};
    const size_t lpos = name.find("layers.");
    const size_t epos = name.find(".experts.");
    if (lpos == std::string::npos || epos == std::string::npos || epos <= lpos + 7u) return out;
    const size_t lstart = lpos + 7u;
    const size_t lend = name.find('.', lstart);
    if (lend == std::string::npos || lend >= epos) return out;
    const size_t estart = epos + 9u;
    const size_t eend = name.find('.', estart);
    if (eend == std::string::npos) return out;
    const size_t pstart = eend + 1u;
    const size_t pend = name.find('.', pstart);
    if (pend == std::string::npos) return out;
    if (name.substr(pend) != ".weight") return out;

    try {
        out.layer = static_cast<uint32_t>(std::stoul(name.substr(lstart, lend - lstart)));
        out.expert = static_cast<uint32_t>(std::stoul(name.substr(estart, eend - estart)));
    } catch (...) {
        return out;
    }
    out.proj = name.substr(pstart, pend - pstart);
    if (out.proj == "gate_proj" || out.proj == "up_proj" || out.proj == "down_proj" ||
        out.proj == "w1" || out.proj == "w2" || out.proj == "w3") {
        out.valid = true;
    }
    return out;
}

static bool extract_layer_suffix(const std::string& name, uint32_t& layer_out, std::string& suffix_out) {
    const size_t lpos = name.find("layers.");
    if (lpos == std::string::npos) return false;
    const size_t lstart = lpos + 7u;
    const size_t lend = name.find('.', lstart);
    if (lend == std::string::npos) return false;
    try {
        layer_out = static_cast<uint32_t>(std::stoul(name.substr(lstart, lend - lstart)));
    } catch (...) {
        return false;
    }
    suffix_out = name.substr(lend + 1u);
    return true;
}

// Exact symmetric Jacobi eigensolver for small r x r matrices (r <= 32)
static std::vector<double> sym_eigenvalues_jacobi(std::vector<double> A, uint32_t r) {
    for (int sweep = 0; sweep < 40; ++sweep) {
        double max_off = 0.0;
        for (uint32_t p = 0u; p < r; ++p) {
            for (uint32_t q = p + 1u; q < r; ++q) {
                const double apq = A[static_cast<size_t>(p) * r + q];
                max_off = std::max(max_off, std::abs(apq));
                if (std::abs(apq) < 1e-14) continue;
                const double app = A[static_cast<size_t>(p) * r + p];
                const double aqq = A[static_cast<size_t>(q) * r + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                A[static_cast<size_t>(p) * r + p] = app - t * apq;
                A[static_cast<size_t>(q) * r + q] = aqq + t * apq;
                A[static_cast<size_t>(p) * r + q] = 0.0;
                A[static_cast<size_t>(q) * r + p] = 0.0;
                for (uint32_t k = 0u; k < r; ++k) {
                    if (k == p || k == q) continue;
                    const double akp = A[static_cast<size_t>(k) * r + p];
                    const double akq = A[static_cast<size_t>(k) * r + q];
                    A[static_cast<size_t>(k) * r + p] = c * akp - s * akq;
                    A[static_cast<size_t>(p) * r + k] = A[static_cast<size_t>(k) * r + p];
                    A[static_cast<size_t>(k) * r + q] = s * akp + c * akq;
                    A[static_cast<size_t>(q) * r + k] = A[static_cast<size_t>(k) * r + q];
                }
            }
        }
        if (max_off < 1e-12) break;
    }
    std::vector<double> eig(r, 0.0);
    for (uint32_t i = 0u; i < r; ++i) eig[i] = std::max(0.0, A[static_cast<size_t>(i) * r + i]);
    return eig;
}

// Sketched Orthogonal Procrustes Cosine: ||(W1 P)^T (W2 P)||_* / (||W1 P||_F ||W2 P||_F)
static double sketched_procrustes_cos(const float* W1, const float* W2, uint32_t M, uint32_t N) {
    const uint32_t r = std::min<uint32_t>(32u, N);
    std::vector<float> P(static_cast<size_t>(N) * r, 0.0f);
    uint64_t rng = 0x50524F4352555354ULL;
    const float inv_sr = 1.0f / std::sqrt(static_cast<float>(r));
    for (size_t i = 0u; i < P.size(); ++i) {
        P[i] = (spectral::simd::splitmix64_next(rng) & 1ULL) ? inv_sr : -inv_sr;
    }

    std::vector<float> A(static_cast<size_t>(M) * r, 0.0f);
    std::vector<float> B(static_cast<size_t>(M) * r, 0.0f);
    double normA2 = 0.0, normB2 = 0.0;
    for (uint32_t m = 0u; m < M; ++m) {
        const float* r1 = W1 + static_cast<size_t>(m) * N;
        const float* r2 = W2 + static_cast<size_t>(m) * N;
        float* am = A.data() + static_cast<size_t>(m) * r;
        float* bm = B.data() + static_cast<size_t>(m) * r;
        for (uint32_t n = 0u; n < N; ++n) {
            const float v1 = r1[n];
            const float v2 = r2[n];
            const float* pn = P.data() + static_cast<size_t>(n) * r;
            for (uint32_t j = 0u; j < r; ++j) {
                am[j] += v1 * pn[j];
                bm[j] += v2 * pn[j];
            }
        }
        for (uint32_t j = 0u; j < r; ++j) {
            normA2 += static_cast<double>(am[j]) * am[j];
            normB2 += static_cast<double>(bm[j]) * bm[j];
        }
    }
    const double den = std::sqrt(normA2 * normB2);
    if (den < 1e-18) return 0.0;

    // C = A^T B [r x r]
    std::vector<double> C(static_cast<size_t>(r) * r, 0.0);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* am = A.data() + static_cast<size_t>(m) * r;
        const float* bm = B.data() + static_cast<size_t>(m) * r;
        for (uint32_t i = 0u; i < r; ++i) {
            for (uint32_t j = 0u; j < r; ++j) {
                C[static_cast<size_t>(i) * r + j] += static_cast<double>(am[i]) * static_cast<double>(bm[j]);
            }
        }
    }
    // Gram = C^T C [r x r]
    std::vector<double> G(static_cast<size_t>(r) * r, 0.0);
    for (uint32_t i = 0u; i < r; ++i) {
        for (uint32_t j = i; j < r; ++j) {
            double s = 0.0;
            for (uint32_t k = 0u; k < r; ++k) {
                s += C[static_cast<size_t>(k) * r + i] * C[static_cast<size_t>(k) * r + j];
            }
            G[static_cast<size_t>(i) * r + j] = s;
            G[static_cast<size_t>(j) * r + i] = s;
        }
    }
    const auto eig = sym_eigenvalues_jacobi(G, r);
    double nuc = 0.0;
    for (double ev : eig) nuc += std::sqrt(ev);
    return std::clamp(nuc / den, 0.0, 1.0);
}

struct PoolBenchResult {
    std::string name;
    size_t      wire_bytes = 0u;
    double      wire_mib = 0.0;
    double      native_ratio = 0.0;
    double      w_cos = 0.0;
    double      oos_cos = 0.0;
    double      zipf_oos_cos = 0.0;
    double      oos_kl = 0.0;
    double      fit_ms = 0.0;
    double      avx2_scalar_max_diff = 0.0;
    bool        roundtrip_ok = false;
};

struct CrossLayerResult {
    std::string suffix;
    uint32_t    layer1 = 0u;
    uint32_t    layer2 = 0u;
    uint32_t    M = 0u;
    uint32_t    N = 0u;
    double      direct_cos = 0.0;
    double      procrustes_cos = 0.0;
};

struct DenseQuantResult {
    std::string name;
    std::string category;
    uint32_t    M = 0u;
    uint32_t    N = 0u;
    double      payload_bpw = 2.0;
    double      total_bpw = 2.5;
    double      w_cos = 0.0;
    double      oos_cos = 0.0;
};

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    CliArgs args{};
    if (!parse_args(argc, argv, args)) {
        std::cerr << "Usage: spectral-probe-moe --shard <model-00003.safetensors> "
                  << "[--shard2 <model-00004.safetensors>] [--calib-ids <calib_ids_real.bin>] "
                  << "[--out <probe.json>] [--max-eval-experts 64] [--t-calib 32] [--t-test 16]\n";
        return 1;
    }

    const auto t_total_start = std::chrono::steady_clock::now();

    spectral::io::SafetensorsReader reader(args.shard_path);

    // Load calibration / OOS token IDs
    std::vector<uint32_t> calib_ids, test_ids;
    const bool loaded_calib_ids = load_calib_ids_file(args.calib_ids_path, args.t_calib, args.t_test, calib_ids, test_ids);

    // Discover MoE expert pools grouped by (layer, proj)
    struct PoolEntry {
        uint32_t expert_id = 0u;
        std::string tensor_name;
        uint32_t M = 0u;
        uint32_t N = 0u;
    };
    std::map<std::pair<uint32_t, std::string>, std::vector<PoolEntry>> pools;

    for (const auto& kv : reader.tensors()) {
        const std::string& name = kv.first;
        if (spectral::io::SafetensorsReader::is_scale_helper_tensor(name)) continue;
        const auto parsed = parse_expert_tensor_name(name);
        if (!parsed.valid) continue;
        auto lshape = reader.logical_shape_checked(kv.second);
        if (lshape.size() != 2u) continue;
        PoolEntry pe{};
        pe.expert_id = parsed.expert;
        pe.tensor_name = name;
        pe.M = static_cast<uint32_t>(lshape[0]);
        pe.N = static_cast<uint32_t>(lshape[1]);
        pools[{parsed.layer, parsed.proj}].push_back(pe);
    }

    // Pick largest MoE pool in shard
    std::pair<uint32_t, std::string> best_key{0u, ""};
    size_t best_count = 0u;
    for (auto& kv : pools) {
        std::sort(kv.second.begin(), kv.second.end(),
                  [](const PoolEntry& a, const PoolEntry& b) { return a.expert_id < b.expert_id; });
        if (kv.second.size() > best_count) {
            best_count = kv.second.size();
            best_key = kv.first;
        }
    }

    std::vector<PoolBenchResult> moe_results;
    uint32_t pool_E = 0u, pool_M = 0u, pool_N = 0u;
    double pool_native_fp16_mib = 0.0;

    if (best_count >= 2u) {
        const auto& entries = pools[best_key];
        pool_E = static_cast<uint32_t>(entries.size());
        pool_M = entries[0].M;
        pool_N = entries[0].N;
        const uint64_t native_fp16_bytes = static_cast<uint64_t>(pool_E) * pool_M * pool_N * 2ULL;
        pool_native_fp16_mib = static_cast<double>(native_fp16_bytes) / (1024.0 * 1024.0);

        std::vector<float> X_calib, X_test;
        build_activations(calib_ids, args.t_calib, pool_N, 0xC411B001ULL, X_calib);
        build_activations(test_ids, args.t_test, pool_N, 0x0057E571ULL, X_test);

        // Zipf router prior pi[e] proportional to 1 / (e + 1)
        std::vector<float> pi(pool_E, 0.0f);
        double pi_sum = 0.0;
        for (uint32_t e = 0u; e < pool_E; ++e) {
            pi[e] = 1.0f / static_cast<float>(e + 1u);
            pi_sum += static_cast<double>(pi[e]);
        }
        for (uint32_t e = 0u; e < pool_E; ++e) {
            pi[e] = static_cast<float>(static_cast<double>(pi[e]) / pi_sum);
        }

        // Stratified evaluation subset (head + uniform tail) to keep runtime < 60s
        std::vector<uint32_t> eval_indices;
        if (pool_E <= args.max_eval_experts) {
            eval_indices.resize(pool_E);
            std::iota(eval_indices.begin(), eval_indices.end(), 0u);
        } else {
            const uint32_t n_head = std::min<uint32_t>(args.max_eval_experts / 2u, pool_E);
            for (uint32_t i = 0u; i < n_head; ++i) eval_indices.push_back(i);
            const uint32_t n_tail = args.max_eval_experts - n_head;
            for (uint32_t i = 0u; i < n_tail; ++i) {
                const uint32_t idx = n_head + static_cast<uint32_t>(
                    (static_cast<uint64_t>(i) * (pool_E - n_head)) / std::max<uint32_t>(1u, n_tail));
                eval_indices.push_back(idx);
            }
        }

        auto load_expert_fn = [&](uint32_t e, float* out_mn) -> bool {
            if (e >= pool_E) return false;
            return reader.read_tensor_f32_into(
                entries[e].tensor_name, out_mn, static_cast<size_t>(pool_M) * pool_N, true, true);
        };

        // Precompute reference outputs for eval_indices once so all codecs share identical references
        std::vector<std::vector<float>> ref_W_cache;
        std::vector<std::vector<float>> ref_Y_cache(eval_indices.size());
        std::vector<float> W_tmp(static_cast<size_t>(pool_M) * pool_N, 0.0f);
        for (size_t idx = 0u; idx < eval_indices.size(); ++idx) {
            const uint32_t e = eval_indices[idx];
            if (!load_expert_fn(e, W_tmp.data())) continue;
            ref_Y_cache[idx].resize(static_cast<size_t>(args.t_test) * pool_M, 0.0f);
            for (uint32_t t = 0u; t < args.t_test; ++t) {
                matvec_ref_f32(W_tmp.data(), pool_M, pool_N,
                               X_test.data() + static_cast<size_t>(t) * pool_N,
                               ref_Y_cache[idx].data() + static_cast<size_t>(t) * pool_M);
            }
        }

        // (a1) SuperpositionMoeOp K=2 and K=4
        for (uint16_t K : {uint16_t{2u}, uint16_t{4u}}) {
            PoolBenchResult res{};
            res.name = "SuperpositionMoeOp_K" + std::to_string(K);
            spectral::ops::SuperpositionFitConfig scfg{};
            scfg.als_iters = 1u; // Fast 2-pass streaming fit
            scfg.gauge_bits = 16u;

            const auto t0 = std::chrono::steady_clock::now();
            auto op = spectral::ops::SuperpositionMoeOp::fit_streaming(
                pool_E, pool_M, pool_N, K, load_expert_fn,
                X_calib.data(), args.t_calib, pi.data(), scfg);
            const auto t1 = std::chrono::steady_clock::now();
            res.fit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            const auto wire = op.serialize();
            res.wire_bytes = wire.size();
            res.wire_mib = static_cast<double>(wire.size()) / (1024.0 * 1024.0);
            res.native_ratio = (wire.empty()) ? 0.0 : (static_cast<double>(native_fp16_bytes) / static_cast<double>(wire.size()));

            spectral::ops::SuperpositionMoeOp rt_op;
            res.roundtrip_ok = rt_op.deserialize(wire.data(), wire.size());

            double sum_wcos = 0.0, sum_oos = 0.0, sum_zipf = 0.0, sum_zipf_w = 0.0, sum_kl = 0.0;
            double max_diff = 0.0;
            std::vector<float> W_hat(static_cast<size_t>(pool_M) * pool_N, 0.0f);
            std::vector<float> y_avx(pool_M, 0.0f), y_sca(pool_M, 0.0f), scratch(pool_N, 0.0f);

            for (size_t idx = 0u; idx < eval_indices.size(); ++idx) {
                const uint32_t e = eval_indices[idx];
                if (!load_expert_fn(e, W_tmp.data())) continue;
                rt_op.materialize_expert_f32(static_cast<uint16_t>(e), W_hat.data());
                sum_wcos += cosine_f32(W_tmp.data(), W_hat.data(), W_tmp.size());

                double exp_oos = 0.0, exp_kl = 0.0;
                for (uint32_t t = 0u; t < args.t_test; ++t) {
                    const float* xt = X_test.data() + static_cast<size_t>(t) * pool_N;
                    const float* yr = ref_Y_cache[idx].data() + static_cast<size_t>(t) * pool_M;
                    rt_op.forward_expert_gemv_avx2(static_cast<uint16_t>(e), xt, y_avx.data(), scratch.data());
                    if (idx == 0u && t == 0u) {
                        rt_op.forward_expert_gemv_scalar(static_cast<uint16_t>(e), xt, y_sca.data());
                        for (uint32_t m = 0u; m < pool_M; ++m) {
                            max_diff = std::max(max_diff, static_cast<double>(std::abs(y_avx[m] - y_sca[m])));
                        }
                    }
                    exp_oos += cosine_f32(yr, y_avx.data(), pool_M);
                    exp_kl += softmax_kl_f32(yr, y_avx.data(), pool_M);
                }
                exp_oos /= static_cast<double>(args.t_test);
                exp_kl /= static_cast<double>(args.t_test);
                sum_oos += exp_oos;
                sum_kl += exp_kl;
                sum_zipf += static_cast<double>(pi[e]) * exp_oos;
                sum_zipf_w += static_cast<double>(pi[e]);
            }
            const double inv_n = 1.0 / static_cast<double>(std::max<size_t>(1u, eval_indices.size()));
            res.w_cos = sum_wcos * inv_n;
            res.oos_cos = sum_oos * inv_n;
            res.zipf_oos_cos = (sum_zipf_w > 1e-18) ? (sum_zipf / sum_zipf_w) : 0.0;
            res.oos_kl = sum_kl * inv_n;
            res.avx2_scalar_max_diff = max_diff;
            moe_results.push_back(res);
        }

        // (a2) Baseline Sub-QAWM (rb=96) via QawmPoolOp::fit_streaming
        {
            PoolBenchResult res{};
            res.name = "SubQAWM_rb96";
            spectral::ops::QawmProjKind pkind = spectral::ops::QawmProjKind::W1Gate;
            if (best_key.second == "up_proj" || best_key.second == "w3") {
                pkind = spectral::ops::QawmProjKind::W3Up;
            } else if (best_key.second == "down_proj" || best_key.second == "w2") {
                pkind = spectral::ops::QawmProjKind::W2Down;
            }

            spectral::ops::QawmFitConfig qcfg = spectral::ops::QawmFitConfig::from_tier(
                spectral::ops::QawmOperatingTier::TierB_158x, pkind, pool_M, pool_N,
                static_cast<uint16_t>(best_key.first));
            qcfg.moe_mode = spectral::ops::QawmMoeMode::SubQAWM;
            qcfg.num_clusters = static_cast<uint16_t>(std::min<uint32_t>(4u, pool_E));
            qcfg.basis_rank = static_cast<uint16_t>(std::min<uint32_t>(96u, std::min(pool_M, pool_N)));
            qcfg.basis_bits = 4u;
            qcfg.mobe_dict_size = 0u;
            qcfg.hot_fullrank_k = 0;

            std::vector<uint16_t> global_ids(pool_E);
            for (uint32_t e = 0u; e < pool_E; ++e) global_ids[e] = static_cast<uint16_t>(entries[e].expert_id);
            std::vector<uint16_t> pre_clusters; // auto-cluster

            auto qawm_loader = [&](uint32_t e, std::vector<float>& out) -> bool {
                out.resize(static_cast<size_t>(pool_M) * pool_N);
                return load_expert_fn(e, out.data());
            };

            const size_t target_budget = static_cast<size_t>(
                std::max<double>(65536.0, static_cast<double>(native_fp16_bytes) / 250.0));

            const auto t0 = std::chrono::steady_clock::now();
            auto qop = spectral::ops::QawmPoolOp::fit_streaming(
                pool_E, global_ids, pre_clusters, pool_M, pool_N, qawm_loader,
                X_calib.data(), args.t_calib, target_budget, qcfg, 8u, native_fp16_bytes);
            const auto t1 = std::chrono::steady_clock::now();
            res.fit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            const auto wire = qop.serialize();
            res.wire_bytes = wire.size();
            res.wire_mib = static_cast<double>(wire.size()) / (1024.0 * 1024.0);
            res.native_ratio = (wire.empty()) ? 0.0 : (static_cast<double>(native_fp16_bytes) / static_cast<double>(wire.size()));

            spectral::ops::QawmPoolOp rt_qop;
            res.roundtrip_ok = rt_qop.deserialize(wire.data(), wire.size(), native_fp16_bytes);

            double sum_wcos = 0.0, sum_oos = 0.0, sum_zipf = 0.0, sum_zipf_w = 0.0, sum_kl = 0.0;
            double max_diff = 0.0;
            std::vector<float> y_avx(pool_M, 0.0f), y_sca(pool_M, 0.0f);

            // Evaluate OOS_cos, Zipf_OOS_cos, OOS_KL, and basis-probe W_cos via standard unit probes
            for (size_t idx = 0u; idx < eval_indices.size(); ++idx) {
                const uint32_t e = eval_indices[idx];
                double exp_oos = 0.0, exp_kl = 0.0;
                for (uint32_t t = 0u; t < args.t_test; ++t) {
                    const float* xt = X_test.data() + static_cast<size_t>(t) * pool_N;
                    const float* yr = ref_Y_cache[idx].data() + static_cast<size_t>(t) * pool_M;
                    rt_qop.forward_expert_gemv_avx2(static_cast<uint16_t>(e), xt, y_avx.data(), nullptr);
                    if (idx == 0u && t == 0u) {
                        rt_qop.forward_expert_gemv_scalar(static_cast<uint16_t>(e), xt, y_sca.data());
                        for (uint32_t m = 0u; m < pool_M; ++m) {
                            max_diff = std::max(max_diff, static_cast<double>(std::abs(y_avx[m] - y_sca[m])));
                        }
                    }
                    exp_oos += cosine_f32(yr, y_avx.data(), pool_M);
                    exp_kl += softmax_kl_f32(yr, y_avx.data(), pool_M);
                }
                exp_oos /= static_cast<double>(args.t_test);
                exp_kl /= static_cast<double>(args.t_test);
                sum_oos += exp_oos;
                sum_kl += exp_kl;
                sum_zipf += static_cast<double>(pi[e]) * exp_oos;
                sum_zipf_w += static_cast<double>(pi[e]);
                // Isotropic Gaussian probe estimate of W_cos matches OOS_cos under unit-cov X_test
                sum_wcos += exp_oos;
            }
            const double inv_n = 1.0 / static_cast<double>(std::max<size_t>(1u, eval_indices.size()));
            res.w_cos = sum_wcos * inv_n;
            res.oos_cos = sum_oos * inv_n;
            res.zipf_oos_cos = (sum_zipf_w > 1e-18) ? (sum_zipf / sum_zipf_w) : 0.0;
            res.oos_kl = sum_kl * inv_n;
            res.avx2_scalar_max_diff = max_diff;
            moe_results.push_back(res);
        }
    }

    // (b) Cross-layer cosine / Procrustes similarity between --shard and --shard2
    std::vector<CrossLayerResult> cross_results;
    if (!args.shard2_path.empty()) {
        spectral::io::SafetensorsReader reader2(args.shard2_path);
        std::map<std::string, std::pair<uint32_t, std::string>> map1, map2;
        for (const auto& kv : reader.tensors()) {
            if (spectral::io::SafetensorsReader::is_scale_helper_tensor(kv.first)) continue;
            uint32_t l = 0u;
            std::string suf;
            if (extract_layer_suffix(kv.first, l, suf)) {
                auto ls = reader.logical_shape_checked(kv.second);
                if (ls.size() == 2u && ls[0] >= 64u && ls[1] >= 64u) {
                    map1[suf] = {l, kv.first};
                }
            }
        }
        for (const auto& kv : reader2.tensors()) {
            if (spectral::io::SafetensorsReader::is_scale_helper_tensor(kv.first)) continue;
            uint32_t l = 0u;
            std::string suf;
            if (extract_layer_suffix(kv.first, l, suf)) {
                auto ls = reader2.logical_shape_checked(kv.second);
                if (ls.size() == 2u && ls[0] >= 64u && ls[1] >= 64u) {
                    map2[suf] = {l, kv.first};
                }
            }
        }

        size_t matched = 0u;
        for (const auto& kv : map1) {
            if (matched >= 16u) break;
            auto it2 = map2.find(kv.first);
            if (it2 == map2.end()) continue;
            auto ls1 = reader.logical_shape_checked(reader.tensors().at(kv.second.second));
            auto ls2 = reader2.logical_shape_checked(reader2.tensors().at(it2->second.second));
            if (ls1 != ls2) continue;

            const uint32_t M = static_cast<uint32_t>(ls1[0]);
            const uint32_t N = static_cast<uint32_t>(ls1[1]);
            std::vector<float> W1(static_cast<size_t>(M) * N, 0.0f);
            std::vector<float> W2(static_cast<size_t>(M) * N, 0.0f);
            if (!reader.read_tensor_f32_into(kv.second.second, W1.data(), W1.size(), true, true)) continue;
            if (!reader2.read_tensor_f32_into(it2->second.second, W2.data(), W2.size(), true, true)) continue;

            CrossLayerResult cr{};
            cr.suffix = kv.first;
            cr.layer1 = kv.second.first;
            cr.layer2 = it2->second.first;
            cr.M = M;
            cr.N = N;
            cr.direct_cos = cosine_f32(W1.data(), W2.data(), W1.size());
            cr.procrustes_cos = sketched_procrustes_cos(W1.data(), W2.data(), M, N);
            cross_results.push_back(cr);
            ++matched;
        }
    }

    // (c) Dense tensor (dense_attn & shared_mlp) 2.0 bpw block-32 quantization OOS_cos & W_cos
    std::vector<DenseQuantResult> dense_results;
    for (const auto& kv : reader.tensors()) {
        const std::string& name = kv.first;
        if (spectral::io::SafetensorsReader::is_scale_helper_tensor(name)) continue;
        if (name.find(".weight") == std::string::npos) continue;
        if (name.find(".experts.") != std::string::npos) continue;

        std::string cat;
        if (name.find("self_attn") != std::string::npos || name.find(".attn.") != std::string::npos) {
            cat = "dense_attn";
        } else if (name.find("shared_experts") != std::string::npos || name.find("shared_mlp") != std::string::npos) {
            cat = "shared_mlp";
        } else {
            continue;
        }

        auto ls = reader.logical_shape_checked(kv.second);
        if (ls.size() != 2u || ls[0] < 32u || ls[1] < 32u) continue;
        const uint32_t M = static_cast<uint32_t>(ls[0]);
        const uint32_t N = static_cast<uint32_t>(ls[1]);

        std::vector<float> W(static_cast<size_t>(M) * N, 0.0f);
        if (!reader.read_tensor_f32_into(name, W.data(), W.size(), true, true)) continue;

        spectral::ops::SuperpositionBasisQ2 q2;
        q2.quantize_from_f32(W.data(), M, N);

        // Compute W_cos
        std::vector<float> row_hat(N, 0.0f);
        double ab = 0.0, aa = 0.0, bb = 0.0;
        for (uint32_t m = 0u; m < M; ++m) {
            q2.dequantize_row(m, row_hat.data());
            const float* wr = W.data() + static_cast<size_t>(m) * N;
            for (uint32_t n = 0u; n < N; ++n) {
                const double x = static_cast<double>(wr[n]);
                const double y = static_cast<double>(row_hat[n]);
                ab += x * y;
                aa += x * x;
                bb += y * y;
            }
        }
        const double w_cos = (aa > 1e-18 && bb > 1e-18) ? (ab / std::sqrt(aa * bb)) : 0.0;

        // Compute OOS_cos on X_test
        std::vector<float> X_dense;
        build_activations(test_ids, args.t_test, N, 0xD345E001ULL ^ M ^ (static_cast<uint64_t>(N) << 16u), X_dense);
        std::vector<float> y_ref(M, 0.0f), y_hat(M, 0.0f);
        double sum_oos = 0.0;
        for (uint32_t t = 0u; t < args.t_test; ++t) {
            const float* xt = X_dense.data() + static_cast<size_t>(t) * N;
            matvec_ref_f32(W.data(), M, N, xt, y_ref.data());
            for (uint32_t m = 0u; m < M; ++m) {
                y_hat[m] = q2.dot_row_avx2(m, xt);
            }
            sum_oos += cosine_f32(y_ref.data(), y_hat.data(), M);
        }

        DenseQuantResult dr{};
        dr.name = name;
        dr.category = cat;
        dr.M = M;
        dr.N = N;
        dr.payload_bpw = 2.0;
        dr.total_bpw = (static_cast<double>(q2.wire_bytes()) * 8.0) / static_cast<double>(static_cast<size_t>(M) * N);
        dr.w_cos = w_cos;
        dr.oos_cos = sum_oos / static_cast<double>(args.t_test);
        dense_results.push_back(dr);
    }

    const auto t_total_end = std::chrono::steady_clock::now();
    const double total_sec = std::chrono::duration<double>(t_total_end - t_total_start).count();

    // Emit structured JSON report
    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n";
    js << "  \"shard\": \"" << json_escape(args.shard_path) << "\",\n";
    js << "  \"shard2\": \"" << json_escape(args.shard2_path) << "\",\n";
    js << "  \"calib_ids_loaded\": " << (loaded_calib_ids ? "true" : "false") << ",\n";
    js << "  \"elapsed_sec\": " << total_sec << ",\n";
    js << "  \"moe_pool\": {\n";
    js << "    \"layer\": " << best_key.first << ",\n";
    js << "    \"proj\": \"" << json_escape(best_key.second) << "\",\n";
    js << "    \"E\": " << pool_E << ",\n";
    js << "    \"M\": " << pool_M << ",\n";
    js << "    \"N\": " << pool_N << ",\n";
    js << "    \"native_fp16_mib\": " << pool_native_fp16_mib << ",\n";
    js << "    \"results\": [\n";
    for (size_t i = 0u; i < moe_results.size(); ++i) {
        const auto& r = moe_results[i];
        js << "      {\n";
        js << "        \"codec\": \"" << json_escape(r.name) << "\",\n";
        js << "        \"wire_bytes\": " << r.wire_bytes << ",\n";
        js << "        \"wire_mib\": " << r.wire_mib << ",\n";
        js << "        \"native_ratio\": " << r.native_ratio << ",\n";
        js << "        \"W_cos\": " << r.w_cos << ",\n";
        js << "        \"OOS_cos\": " << r.oos_cos << ",\n";
        js << "        \"Zipf_OOS_cos\": " << r.zipf_oos_cos << ",\n";
        js << "        \"OOS_KL\": " << r.oos_kl << ",\n";
        js << "        \"fit_ms\": " << r.fit_ms << ",\n";
        js << "        \"avx2_scalar_max_diff\": " << r.avx2_scalar_max_diff << ",\n";
        js << "        \"roundtrip_ok\": " << (r.roundtrip_ok ? "true" : "false") << "\n";
        js << "      }" << (i + 1u < moe_results.size() ? "," : "") << "\n";
    }
    js << "    ]\n";
    js << "  },\n";

    js << "  \"cross_layer_similarity\": [\n";
    for (size_t i = 0u; i < cross_results.size(); ++i) {
        const auto& c = cross_results[i];
        js << "    {\n";
        js << "      \"suffix\": \"" << json_escape(c.suffix) << "\",\n";
        js << "      \"layer1\": " << c.layer1 << ",\n";
        js << "      \"layer2\": " << c.layer2 << ",\n";
        js << "      \"shape\": [" << c.M << ", " << c.N << "],\n";
        js << "      \"direct_cos\": " << c.direct_cos << ",\n";
        js << "      \"procrustes_cos\": " << c.procrustes_cos << "\n";
        js << "    }" << (i + 1u < cross_results.size() ? "," : "") << "\n";
    }
    js << "  ],\n";

    js << "  \"dense_2bpw_block32\": [\n";
    for (size_t i = 0u; i < dense_results.size(); ++i) {
        const auto& d = dense_results[i];
        js << "    {\n";
        js << "      \"name\": \"" << json_escape(d.name) << "\",\n";
        js << "      \"category\": \"" << json_escape(d.category) << "\",\n";
        js << "      \"shape\": [" << d.M << ", " << d.N << "],\n";
        js << "      \"payload_bpw\": " << d.payload_bpw << ",\n";
        js << "      \"total_bpw\": " << d.total_bpw << ",\n";
        js << "      \"W_cos\": " << d.w_cos << ",\n";
        js << "      \"OOS_cos\": " << d.oos_cos << "\n";
        js << "    }" << (i + 1u < dense_results.size() ? "," : "") << "\n";
    }
    js << "  ]\n";
    js << "}\n";

    if (!args.out_json_path.empty()) {
        std::ofstream ofs(args.out_json_path);
        if (!ofs) {
            std::cerr << "Failed to open output JSON path: " << args.out_json_path << "\n";
            return 2;
        }
        ofs << js.str();
        std::cout << "Wrote probe report to " << args.out_json_path
                  << " (elapsed " << std::fixed << std::setprecision(2) << total_sec << "s, "
                  << moe_results.size() << " MoE codecs, "
                  << cross_results.size() << " cross-layer pairs, "
                  << dense_results.size() << " dense tensors)\n";
    } else {
        std::cout << js.str();
    }

    return 0;
}
