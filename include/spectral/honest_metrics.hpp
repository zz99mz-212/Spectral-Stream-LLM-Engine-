#pragma once
// Spectral-Stream-CPP v12.0 — Honest Metrics, CodecByteReceipt, 5-Metric Audit & KS-1 Gate
// Every compression ratio is computed strictly from wire_buffer.size() (reported_bytes == wire_bytes).
// Dot products and norms use Q32.32 KulischI128 for bit-exact deterministic accounting.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "kernels/avx2_primitives.hpp"

namespace spectral {

inline constexpr double kShannonSlopeDbPerBit = 6.020599913279624;

inline double kulisch_dot_f32(const float* a, const float* b, size_t n) noexcept {
    return simd::KulischI128::dot_f32(a, b, n);
}

inline double kulisch_norm2_f32(const float* a, size_t n) noexcept {
    simd::KulischI128 acc;
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(a[i]);
        acc.add(v * v);
    }
    return acc.to_double();
}

// Wire-accounting invariant receipt: reported_bytes MUST equal actual serialized buffer size
struct CodecByteReceipt {
    std::string codec_name;
    uint64_t reported_bytes   = 0;
    uint64_t wire_bytes       = 0;
    uint64_t raw_fp16_bytes   = 0;
    uint64_t raw_native_bytes = 0;

    bool accounting_valid() const noexcept {
        return wire_bytes > 0 && reported_bytes == wire_bytes;
    }

    double ratio_fp16() const noexcept {
        return wire_bytes > 0 ? static_cast<double>(raw_fp16_bytes) / static_cast<double>(wire_bytes) : 0.0;
    }

    double ratio_native() const noexcept {
        return wire_bytes > 0 ? static_cast<double>(raw_native_bytes) / static_cast<double>(wire_bytes) : 0.0;
    }

    double effective_bpw(size_t rows, size_t cols) const noexcept {
        const size_t n = rows * cols;
        return n > 0 ? (static_cast<double>(wire_bytes) * 8.0) / static_cast<double>(n) : 0.0;
    }
};

// KS-1 Gaussian Control Oracle: on i.i.d. N(0,1), SNR_W <= 6.0206 * R_eff + margin_db (default 0.5 dB)
inline bool verify_ks1_gaussian_bound(
    double snr_w_db,
    uint64_t wire_bytes,
    size_t rows,
    size_t cols,
    double margin_db = 0.5) noexcept
{
    const size_t n = rows * cols;
    if (n == 0 || wire_bytes == 0) return false;
    const double r_eff = (static_cast<double>(wire_bytes) * 8.0) / static_cast<double>(n);
    const double shannon_cap_db = kShannonSlopeDbPerBit * r_eff + margin_db;
    return snr_w_db <= shannon_cap_db;
}

struct FiveMetricAuditResult {
    std::string      codec_name;
    CodecByteReceipt byte_receipt;
    double           ratio_fp16              = 0.0;
    double           ratio_native            = 0.0;
    double           effective_bpw           = 0.0;
    double           w_cos                   = 0.0;
    double           snr_w_db                = 0.0;
    double           oos_cos                 = 0.0;
    double           oos_snr_db              = 0.0;
    double           oos_kl                  = 0.0;
    double           svd_baseline_oos_snr_db = 0.0;
    double           quant_baseline_oos_snr_db = 0.0;
    bool             ks1_passed              = false;
    bool             ks2_passed              = false;
    bool             ks3_passed              = false;

    double ks3_delta_vs_svd_db() const noexcept {
        return oos_snr_db - svd_baseline_oos_snr_db;
    }

    double ks3_delta_vs_quant_db() const noexcept {
        return oos_snr_db - quant_baseline_oos_snr_db;
    }

    void evaluate_gates(size_t rows, size_t cols, bool is_gaussian_control = false) noexcept {
        ratio_fp16    = byte_receipt.ratio_fp16();
        ratio_native  = byte_receipt.ratio_native();
        effective_bpw = byte_receipt.effective_bpw(rows, cols);
        ks1_passed    = byte_receipt.accounting_valid() &&
                        (!is_gaussian_control || verify_ks1_gaussian_bound(snr_w_db, byte_receipt.wire_bytes, rows, cols));
        ks2_passed    = (oos_cos >= 0.968 && oos_snr_db >= 12.0 && oos_kl <= 0.05);
        ks3_passed    = (ks3_delta_vs_svd_db() >= 1.0 && ks3_delta_vs_quant_db() >= 1.0);
    }
};

struct HonestMetrics {
    std::string method_name;
    std::string rung_tag;
    size_t rows = 0;
    size_t cols = 0;
    size_t raw_fp16_bytes = 0;
    size_t serialized_bytes = 0;

    double compression_ratio_fp16 = 0.0; // raw_fp16_bytes / serialized_bytes
    double effective_bpw = 0.0;          // (serialized_bytes * 8.0) / (rows * cols)
    double rel_mse = 0.0;                // ||W - W_hat||_F^2 / ||W||_F^2
    double snr_db = 0.0;                 // -10 * log10(rel_mse)
    double cosine_sim = 0.0;             // <W, W_hat> / (||W|| ||W_hat||)
    double max_abs_err = 0.0;
    double decode_gb_per_s = 0.0;
    double gemv_gflops = 0.0;
    bool passes_gate = false;            // rel_mse <= 0.05

    static HonestMetrics compute(
        const std::string& method,
        const std::string& rung,
        const float* orig,
        const float* recon,
        size_t rows,
        size_t cols,
        size_t serialized_nbytes,
        double gate_max_rel_mse = 0.05
    ) {
        HonestMetrics m;
        m.method_name = method;
        m.rung_tag = rung;
        m.rows = rows;
        m.cols = cols;
        const size_t n = rows * cols;
        m.raw_fp16_bytes = n * 2;
        m.serialized_bytes = serialized_nbytes;
        m.compression_ratio_fp16 = serialized_nbytes > 0
            ? static_cast<double>(m.raw_fp16_bytes) / static_cast<double>(serialized_nbytes)
            : 0.0;
        m.effective_bpw = n > 0
            ? (static_cast<double>(serialized_nbytes) * 8.0) / static_cast<double>(n)
            : 0.0;

        simd::KulischI128 k_err_sq, k_orig_sq, k_recon_sq, k_dot;
        double max_err = 0.0;

        for (size_t i = 0; i < n; ++i) {
            const double a = static_cast<double>(orig[i]);
            const double b = static_cast<double>(recon[i]);
            const double d = a - b;
            k_err_sq.add(d * d);
            k_orig_sq.add(a * a);
            k_recon_sq.add(b * b);
            k_dot.add(a * b);
            const double ad = std::abs(d);
            if (ad > max_err) max_err = ad;
        }

        const double err_sq   = k_err_sq.to_double();
        const double orig_sq  = k_orig_sq.to_double();
        const double recon_sq = k_recon_sq.to_double();
        const double dot      = k_dot.to_double();

        m.rel_mse = orig_sq > 1e-30 ? (err_sq / orig_sq) : 0.0;
        m.snr_db = m.rel_mse > 1e-30 ? (-10.0 * std::log10(m.rel_mse)) : 99.9;
        const double denom = std::sqrt(orig_sq * recon_sq);
        m.cosine_sim = denom > 1e-30 ? (dot / denom) : 1.0;
        m.max_abs_err = max_err;
        m.passes_gate = (m.rel_mse <= gate_max_rel_mse);
        return m;
    }

    // Output-space KLD between two logit distributions (softmax(p) || softmax(q))
    static double kl_divergence_logits(const float* p_logits, const float* q_logits, size_t n) {
        if (n == 0) return 0.0;
        double max_p = p_logits[0], max_q = q_logits[0];
        for (size_t i = 1; i < n; ++i) {
            if (p_logits[i] > max_p) max_p = p_logits[i];
            if (q_logits[i] > max_q) max_q = q_logits[i];
        }
        double sum_p = 0.0, sum_q = 0.0;
        std::vector<double> ep(n), eq(n);
        for (size_t i = 0; i < n; ++i) {
            ep[i] = std::exp(static_cast<double>(p_logits[i]) - max_p);
            eq[i] = std::exp(static_cast<double>(q_logits[i]) - max_q);
            sum_p += ep[i];
            sum_q += eq[i];
        }
        double kld = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double p = ep[i] / sum_p;
            const double q = std::max(eq[i] / sum_q, 1e-15);
            if (p > 1e-15) {
                kld += p * std::log(p / q);
            }
        }
        return kld;
    }

    std::string to_json() const {
        std::ostringstream os;
        os << std::fixed << std::setprecision(6);
        os << "{\n"
           << "  \"method\": \"" << method_name << "\",\n"
           << "  \"rung\": \"" << rung_tag << "\",\n"
           << "  \"shape\": [" << rows << ", " << cols << "],\n"
           << "  \"raw_fp16_bytes\": " << raw_fp16_bytes << ",\n"
           << "  \"serialized_bytes\": " << serialized_bytes << ",\n"
           << "  \"compression_ratio_fp16\": " << std::setprecision(3) << compression_ratio_fp16 << ",\n"
           << "  \"effective_bpw\": " << std::setprecision(4) << effective_bpw << ",\n"
           << "  \"rel_mse\": " << std::setprecision(6) << rel_mse << ",\n"
           << "  \"snr_db\": " << std::setprecision(2) << snr_db << ",\n"
           << "  \"cosine_sim\": " << std::setprecision(6) << cosine_sim << ",\n"
           << "  \"max_abs_err\": " << std::setprecision(5) << max_abs_err << ",\n"
           << "  \"decode_gb_per_s\": " << std::setprecision(3) << decode_gb_per_s << ",\n"
           << "  \"gemv_gflops\": " << std::setprecision(2) << gemv_gflops << ",\n"
           << "  \"passes_gate\": " << (passes_gate ? "true" : "false") << "\n"
           << "}";
        return os.str();
    }
};

} // namespace spectral
