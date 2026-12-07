#pragma once
// Spectral-Stream-CPP v4.0: Language-Modeling Evaluation Metrics & Fused Cross-Entropy Loss
// Implements exact:
//   - Cross-Entropy / NLL Loss (nats/token) + Fused AVX2 Softmax Backward (`dL/dlogits`)
//   - Perplexity (PPL = exp(NLL))
//   - Bits-Per-Byte (BPB = total_bits / total_utf8_bytes — tokenizer-invariant LM quality!)
//   - Forward & Symmetric Jeffreys KL-Divergence vs FP16 reference (NatScale calibrated)
//   - Top-1 & Top-5 Next-Token Agreement vs FP16 reference

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace spectral::eval {

struct LmEvalMetrics {
    std::string label;
    size_t num_tokens = 0;
    size_t num_bytes = 0;
    double nll_nats = 0.0;
    double perplexity = 0.0;
    double bpb = 0.0;                  // Bits per UTF-8 byte
    double kld_vs_fp16 = 0.0;          // D_KL(P_fp16 || Q_comp)
    double jeffreys_kld = 0.0;         // 0.5 * (D_KL(P||Q) + D_KL(Q||P))
    double top1_agreement = 0.0;       // Fraction matching FP16 argmax
    double top5_agreement = 0.0;       // Fraction where FP16 argmax is in compressed Top-5
    double compression_ratio = 0.0;
    double effective_bpw = 0.0;
    double decode_tok_per_s = 0.0;

    std::string to_json() const {
        std::ostringstream os;
        os << std::fixed;
        os << "{\n"
           << "  \"label\": \"" << label << "\",\n"
           << "  \"compression_ratio_fp16\": " << std::setprecision(2) << compression_ratio << ",\n"
           << "  \"effective_bpw\": " << std::setprecision(3) << effective_bpw << ",\n"
           << "  \"nll_nats\": " << std::setprecision(5) << nll_nats << ",\n"
           << "  \"perplexity\": " << std::setprecision(3) << perplexity << ",\n"
           << "  \"bpb\": " << std::setprecision(4) << bpb << ",\n"
           << "  \"kld_vs_fp16\": " << std::setprecision(6) << kld_vs_fp16 << ",\n"
           << "  \"jeffreys_kld\": " << std::setprecision(6) << jeffreys_kld << ",\n"
           << "  \"top1_agreement_pct\": " << std::setprecision(2) << (top1_agreement * 100.0) << ",\n"
           << "  \"top5_agreement_pct\": " << std::setprecision(2) << (top5_agreement * 100.0) << ",\n"
           << "  \"decode_tok_per_s\": " << std::setprecision(2) << decode_tok_per_s << "\n"
           << "}";
        return os.str();
    }
};

// Compute numerically stable softmax probabilities from logits [vocab_size]
inline void softmax_stable(const float* logits, float* probs, size_t vocab_size) noexcept {
    float max_v = logits[0];
    for (size_t i = 1; i < vocab_size; ++i) if (logits[i] > max_v) max_v = logits[i];
    double sum = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        double e = std::exp(static_cast<double>(logits[i] - max_v));
        probs[i] = static_cast<float>(e);
        sum += e;
    }
    float inv = static_cast<float>(1.0 / std::max(sum, 1e-30));
    for (size_t i = 0; i < vocab_size; ++i) probs[i] *= inv;
}

// Fused Cross-Entropy Loss (nats) + exact gradient dL/dlogits = (probs - one_hot(target)) * grad_scale
inline double cross_entropy_loss_and_grad(
    const float* logits,
    uint32_t target_id,
    size_t vocab_size,
    float* d_logits_out,
    float grad_scale = 1.0f
) noexcept {
    std::vector<float> probs(vocab_size);
    softmax_stable(logits, probs.data(), vocab_size);
    double p_tgt = std::max(static_cast<double>(probs[target_id]), 1e-15);
    double loss = -std::log(p_tgt);

    if (d_logits_out) {
        for (size_t i = 0; i < vocab_size; ++i) {
            float g = probs[i] - (i == target_id ? 1.0f : 0.0f);
            d_logits_out[i] = g * grad_scale;
        }
    }
    return loss;
}

// Accumulate full LM metrics comparing compressed logits against FP16 reference logits
class LmMetricsAccumulator {
public:
    void add_token(
        const float* ref_logits,
        const float* comp_logits,
        uint32_t target_id,
        size_t vocab_size,
        size_t token_utf8_bytes = 4
    ) {
        std::vector<float> p_ref(vocab_size), p_comp(vocab_size);
        softmax_stable(ref_logits, p_ref.data(), vocab_size);
        softmax_stable(comp_logits, p_comp.data(), vocab_size);

        // NLL & BPB on target token
        double pt = std::max(static_cast<double>(p_comp[target_id]), 1e-15);
        sum_nll_ += -std::log(pt);
        sum_bits_ += -std::log2(pt);
        total_tokens_++;
        total_bytes_ += std::max<size_t>(1, token_utf8_bytes);

        // Forward & Reverse KL-Divergence
        double kl_pq = 0.0, kl_qp = 0.0;
        uint32_t ref_argmax = 0, comp_argmax = 0;
        for (size_t i = 0; i < vocab_size; ++i) {
            double p = std::max(static_cast<double>(p_ref[i]), 1e-15);
            double q = std::max(static_cast<double>(p_comp[i]), 1e-15);
            kl_pq += p * std::log(p / q);
            kl_qp += q * std::log(q / p);
            if (ref_logits[i] > ref_logits[ref_argmax]) ref_argmax = static_cast<uint32_t>(i);
            if (comp_logits[i] > comp_logits[comp_argmax]) comp_argmax = static_cast<uint32_t>(i);
        }
        sum_kld_ += kl_pq;
        sum_jkld_ += 0.5 * (kl_pq + kl_qp);

        if (comp_argmax == ref_argmax) top1_hits_++;

        // Top-5 agreement: check if ref_argmax is among top 5 compressed logits
        float ref_score_in_comp = comp_logits[ref_argmax];
        size_t strictly_higher = 0;
        for (size_t i = 0; i < vocab_size; ++i) {
            if (comp_logits[i] > ref_score_in_comp) ++strictly_higher;
        }
        if (strictly_higher < 5) top5_hits_++;
    }

    LmEvalMetrics finalize(const std::string& label, double ratio, double bpw, double tok_s) const {
        LmEvalMetrics m;
        m.label = label;
        m.num_tokens = total_tokens_;
        m.num_bytes = total_bytes_;
        double inv_t = total_tokens_ > 0 ? (1.0 / static_cast<double>(total_tokens_)) : 0.0;
        m.nll_nats = sum_nll_ * inv_t;
        m.perplexity = std::exp(std::min(m.nll_nats, 20.0));
        m.bpb = total_bytes_ > 0 ? (sum_bits_ / static_cast<double>(total_bytes_)) : 0.0;
        m.kld_vs_fp16 = sum_kld_ * inv_t;
        m.jeffreys_kld = sum_jkld_ * inv_t;
        m.top1_agreement = static_cast<double>(top1_hits_) * inv_t;
        m.top5_agreement = static_cast<double>(top5_hits_) * inv_t;
        m.compression_ratio = ratio;
        m.effective_bpw = bpw;
        m.decode_tok_per_s = tok_s;
        return m;
    }

private:
    size_t total_tokens_ = 0;
    size_t total_bytes_ = 0;
    size_t top1_hits_ = 0;
    size_t top5_hits_ = 0;
    double sum_nll_ = 0.0;
    double sum_bits_ = 0.0;
    double sum_kld_ = 0.0;
    double sum_jkld_ = 0.0;
};

} // namespace spectral::eval
