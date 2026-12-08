#pragma once
// Spectral-Stream-CPP v18.0 (Phase 1C): Exact DeepSeek-V4.1-Flash-1017 Byte-Level BPE Tokenizer
// Features:
//   - Complete 256-byte GPT-2/HF ByteLevel bijection (0x00..0xFF -> exact Unicode codepoints,
//     33..126, 161..172, 174..255 identity-mapped; remaining 68 bytes -> U+0100..U+0143,
//     including 0x20 -> Ġ (U+0120) and 0x0A -> Ċ (U+010A))
//   - DeepSeek custom pre-tokenizer splitter (CJK runs, 1-3 digit numeric chunks, English
//     contractions, code indentation/whitespace runs, and punctuation boundaries)
//   - 8 KiB 2-byte prefix bitmap (`uint64_t prefix_bits_[1024]`) + 256-entry `start_mask_`
//     for zero-allocation O(1) special-token / superword fast-path rejection
//   - Full 129,280 vocab support + HF v0.20+ merge arrays + `added_tokens` precedence
//   - Upstream DeepSeek-V4.1-Flash-1017 special token IDs & leading-space DSML constants
//   - O(N log N) min-heap priority queue BPE merge engine + Unigram Viterbi DP fallback

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <queue>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace spectral::runtime {

// Upstream DeepSeek-V4.1-Flash-1017 exact special token IDs & markers
struct DeepSeekV41Tokens {
    static constexpr uint32_t kVocabSize          = 129280u;
    static constexpr uint32_t kBosTokenId         = 0u;
    static constexpr uint32_t kEosTokenId         = 1u;
    static constexpr uint32_t kPadTokenId         = 2u;
    static constexpr uint32_t kSystemTokenId      = 128799u;
    static constexpr uint32_t kUserTokenId        = 128803u;
    static constexpr uint32_t kAssistantTokenId   = 128804u;
    static constexpr uint32_t kImageTokenId       = 129264u;

    static constexpr const char* kBosToken        = "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
    static constexpr const char* kEosToken        = "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
    static constexpr const char* kSystemToken     = "<\xEF\xBD\x9C" "System\xEF\xBD\x9C>";
    static constexpr const char* kUserToken       = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
    static constexpr const char* kAssistantToken  = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
    static constexpr const char* kImageToken      = "<\xEF\xBD\x9C" "deepseek_image\xEF\xBD\x9C>";
    static constexpr const char* kThinkOpen       = "<think>";
    static constexpr const char* kThinkClose      = "</think>";

    // Mandatory DeepSeek-V4.1-Flash leading-space DSML tags
    static constexpr const char* kDsmlCallsOpen   = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
    static constexpr const char* kDsmlCallsClose  = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
    static constexpr const char* kDsmlInvokeOpen  = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke";
    static constexpr const char* kDsmlInvokeClose = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>";
    static constexpr const char* kDsmlParamOpen   = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter";
    static constexpr const char* kDsmlParamClose  = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>";
};

class BpeTokenizer {
public:
    BpeTokenizer() { init_builtin_byte_vocab(); }

    // =========================================================================
    // Exact 256-Byte GPT-2 / HuggingFace ByteLevel Bijection Tables
    // Printable ASCII 33..126, Latin-1 161..172, 174..255 -> identity
    // Remaining 68 bytes (0..32, 127..160, 173) -> sequential U+0100..U+0143
    // =========================================================================
    static const std::array<uint32_t, 256>& byte_to_unicode_table() noexcept {
        static const std::array<uint32_t, 256> kTable = []() {
            std::array<uint32_t, 256> t{};
            auto is_direct = [](uint32_t b) noexcept -> bool {
                return (b >= 33u && b <= 126u) ||
                       (b >= 161u && b <= 172u) ||
                       (b >= 174u && b <= 255u);
            };
            uint32_t next_cp = 256u; // U+0100
            for (uint32_t b = 0u; b < 256u; ++b) {
                if (is_direct(b)) {
                    t[b] = b;
                } else {
                    t[b] = next_cp++;
                }
            }
            return t;
        }();
        return kTable;
    }

    static const std::array<std::string, 256>& byte_to_utf8_table() {
        static const std::array<std::string, 256> kTable = []() {
            std::array<std::string, 256> t{};
            const auto& cps = byte_to_unicode_table();
            for (uint32_t b = 0u; b < 256u; ++b) {
                append_utf8(t[b], cps[b]);
            }
            return t;
        }();
        return kTable;
    }

    static uint32_t byte_to_unicode(uint8_t b) noexcept {
        return byte_to_unicode_table()[b];
    }

    static int unicode_to_byte(uint32_t cp) noexcept {
        // Reverse lookup table covering U+0000..U+0143 (324 codepoints)
        static const std::array<int16_t, 324> kRev = []() {
            std::array<int16_t, 324> r{};
            r.fill(-1);
            const auto& fwd = byte_to_unicode_table();
            for (int b = 0; b < 256; ++b) {
                uint32_t u = fwd[static_cast<size_t>(b)];
                if (u < r.size()) r[u] = static_cast<int16_t>(b);
            }
            return r;
        }();
        return (cp < kRev.size()) ? static_cast<int>(kRev[cp]) : -1;
    }

    static std::string encode_byte_level(const std::string& raw) {
        const auto& lut = byte_to_utf8_table();
        std::string out;
        out.reserve(raw.size() * 2u);
        for (unsigned char c : raw) {
            out += lut[c];
        }
        return out;
    }

    static std::string decode_byte_level(const std::string& encoded) {
        std::string out;
        out.reserve(encoded.size());
        size_t i = 0;
        while (i < encoded.size()) {
            uint32_t cp = 0;
            size_t len = decode_utf8_at(encoded, i, cp);
            int b = unicode_to_byte(cp);
            if (b >= 0) {
                out.push_back(static_cast<char>(static_cast<uint8_t>(b)));
            } else {
                out.append(encoded, i, len);
            }
            i += len;
        }
        return out;
    }

    // =========================================================================
    // DeepSeek Custom Pre-Tokenizer Splitter
    // Splits text into chunks respecting:
    //   - English contractions ('s, 'd, 'm, 't, 'll, 've, 're, case-insensitive)
    //   - 1-3 digit numeric chunks ([0-9]{1,3})
    //   - CJK ideograph/kana/hangul runs (separated cleanly from Latin/digits/punct)
    //   - Code indentation & whitespace runs (grouping leading spaces cleanly)
    //   - Punctuation & newline boundaries
    // =========================================================================
    static std::vector<std::string> pretokenize_deepseek(const std::string& text) {
        std::vector<std::string> chunks;
        if (text.empty()) return chunks;
        chunks.reserve(text.size() / 4u + 8u);

        const size_t n = text.size();
        size_t i = 0;

        while (i < n) {
            // 1. English contractions at current position: '(?i:[sdmt]|ll|ve|re)
            if (text[i] == '\'') {
                size_t clen = match_contraction(text, i);
                if (clen > 0) {
                    chunks.emplace_back(text, i, clen);
                    i += clen;
                    continue;
                }
            }

            uint32_t cp = 0;
            size_t clen = decode_utf8_at(text, i, cp);

            // 2. Newline runs: \r\n or \n or \r
            if (cp == '\r' || cp == '\n') {
                size_t start = i;
                while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
                chunks.emplace_back(text, start, i - start);
                continue;
            }

            // 3. Horizontal whitespace / code indentation runs
            if (is_horiz_ws(cp)) {
                size_t start = i;
                size_t ws_end = i + clen;
                while (ws_end < n) {
                    uint32_t ncp = 0;
                    size_t nlen = decode_utf8_at(text, ws_end, ncp);
                    if (!is_horiz_ws(ncp)) break;
                    ws_end += nlen;
                }
                // Check what follows the horizontal whitespace run
                if (ws_end == n) {
                    // Trailing whitespace at end of string
                    chunks.emplace_back(text, start, ws_end - start);
                    i = ws_end;
                    continue;
                }
                if (text[ws_end] == '\r' || text[ws_end] == '\n') {
                    // Whitespace followed by newline(s): attach newline(s)
                    size_t nl_end = ws_end;
                    while (nl_end < n && (text[nl_end] == '\r' || text[nl_end] == '\n')) ++nl_end;
                    chunks.emplace_back(text, start, nl_end - start);
                    i = nl_end;
                    continue;
                }

                uint32_t next_cp = 0;
                decode_utf8_at(text, ws_end, next_cp);

                // Multi-space code indentation: keep (ws_len - 1) spaces as an indentation chunk
                // and leave the single space before a non-CJK letter/punct word, OR keep full
                // indentation run if followed by digit/CJK/contraction.
                if (ws_end - start > 1u) {
                    if (text[ws_end - 1u] == ' ' && (is_non_cjk_letter(next_cp) || is_punct_or_symbol(next_cp))) {
                        chunks.emplace_back(text, start, (ws_end - 1u) - start);
                        i = ws_end - 1u;
                        continue;
                    }
                    chunks.emplace_back(text, start, ws_end - start);
                    i = ws_end;
                    continue;
                }

                // Single horizontal space: attach to following non-CJK letter word or punctuation
                if (cp == ' ' && is_non_cjk_letter(next_cp)) {
                    size_t wend = ws_end;
                    while (wend < n) {
                        uint32_t wcp = 0;
                        size_t wlen = decode_utf8_at(text, wend, wcp);
                        if (!is_non_cjk_letter(wcp)) break;
                        wend += wlen;
                    }
                    chunks.emplace_back(text, start, wend - start);
                    i = wend;
                    continue;
                }
                if (cp == ' ' && is_punct_or_symbol(next_cp) && !(text[ws_end] == '\'' && match_contraction(text, ws_end) > 0)) {
                    size_t pend = ws_end;
                    while (pend < n) {
                        if (text[pend] == '\'' && match_contraction(text, pend) > 0) break;
                        uint32_t pcp = 0;
                        size_t plen = decode_utf8_at(text, pend, pcp);
                        if (!is_punct_or_symbol(pcp)) break;
                        pend += plen;
                    }
                    chunks.emplace_back(text, start, pend - start);
                    i = pend;
                    continue;
                }

                // Otherwise emit the single whitespace character standalone (e.g., before digit or CJK)
                chunks.emplace_back(text, start, ws_end - start);
                i = ws_end;
                continue;
            }

            // 4. Numeric chunks: 1-3 ASCII digits ([0-9]{1,3})
            if (cp >= '0' && cp <= '9') {
                size_t start = i;
                size_t digits = 0;
                while (i < n && digits < 3u && text[i] >= '0' && text[i] <= '9') {
                    ++i;
                    ++digits;
                }
                chunks.emplace_back(text, start, i - start);
                continue;
            }

            // 5. CJK ideographs / Kana / Hangul runs (kept separate from Latin, digits, punct)
            if (is_cjk(cp)) {
                size_t start = i;
                i += clen;
                while (i < n) {
                    uint32_t ncp = 0;
                    size_t nlen = decode_utf8_at(text, i, ncp);
                    if (!is_cjk(ncp)) break;
                    i += nlen;
                }
                chunks.emplace_back(text, start, i - start);
                continue;
            }

            // 6. Non-CJK letter runs (ASCII letters, Latin-1, Greek, Cyrillic, etc.)
            if (is_non_cjk_letter(cp)) {
                size_t start = i;
                i += clen;
                while (i < n) {
                    uint32_t ncp = 0;
                    size_t nlen = decode_utf8_at(text, i, ncp);
                    if (!is_non_cjk_letter(ncp)) break;
                    i += nlen;
                }
                chunks.emplace_back(text, start, i - start);
                continue;
            }

            // 7. Punctuation / symbols run (breaking before contractions)
            {
                size_t start = i;
                i += clen;
                while (i < n) {
                    if (text[i] == '\'' && match_contraction(text, i) > 0) break;
                    uint32_t ncp = 0;
                    size_t nlen = decode_utf8_at(text, i, ncp);
                    if (!is_punct_or_symbol(ncp)) break;
                    i += nlen;
                }
                chunks.emplace_back(text, start, i - start);
            }
        }
        return chunks;
    }

    // =========================================================================
    // Initialization & HuggingFace tokenizer.json Loading
    // =========================================================================
    void init_builtin_byte_vocab() {
        vocab_.clear();
        id_to_token_.clear();
        merges_.clear();
        special_tokens_.clear();
        unigram_scores_.clear();
        byte_level_mode_ = false;
        clear_prefix_bitmap();

        for (uint32_t b = 0; b < 256u; ++b) {
            std::string tok(1, static_cast<char>(b));
            add_token(tok, b);
        }
        const char* extras[] = {
            "the", "and", "ing", "tion", "spectral", "stream", "cpp", "vulkan", "avx2",
            "function", "return", "const", "struct", "int", "float", " ", "\n",
            DeepSeekV41Tokens::kThinkOpen,
            DeepSeekV41Tokens::kThinkClose,
            DeepSeekV41Tokens::kBosToken,
            DeepSeekV41Tokens::kEosToken,
            DeepSeekV41Tokens::kSystemToken,
            DeepSeekV41Tokens::kUserToken,
            DeepSeekV41Tokens::kAssistantToken,
            DeepSeekV41Tokens::kImageToken,
            DeepSeekV41Tokens::kDsmlCallsOpen,
            DeepSeekV41Tokens::kDsmlCallsClose,
            DeepSeekV41Tokens::kDsmlInvokeOpen,
            DeepSeekV41Tokens::kDsmlInvokeClose,
            DeepSeekV41Tokens::kDsmlParamOpen,
            DeepSeekV41Tokens::kDsmlParamClose
        };
        uint32_t next_id = 256u;
        for (const char* s : extras) {
            std::string str(s);
            if (vocab_.find(str) == vocab_.end()) {
                add_token(str, next_id);
                if (str.size() > 2u && str[0] == '<') {
                    special_tokens_.push_back({str, next_id});
                }
                ++next_id;
            }
        }
        add_merge("t", "h", 0);
        add_merge("th", "e", 1);
        add_merge("a", "n", 2);
        add_merge("an", "d", 3);
        add_merge("i", "n", 4);
        add_merge("in", "g", 5);
        rebuild_prefix_bitmap();
        sync_bos_eos();
    }

    // Initialize a DeepSeek-V4.1-Flash-1017 exact-ID byte-level vocabulary (129,280 slots)
    void init_deepseek_v41_builtin_vocab() {
        vocab_.clear();
        id_to_token_.clear();
        merges_.clear();
        special_tokens_.clear();
        unigram_scores_.clear();
        clear_prefix_bitmap();
        id_to_token_.resize(DeepSeekV41Tokens::kVocabSize);

        // Register exact upstream special token IDs
        auto reg_special = [&](const char* tok, uint32_t id) {
            std::string s(tok);
            add_token(s, id);
            special_tokens_.push_back({s, id});
        };
        reg_special(DeepSeekV41Tokens::kBosToken,       DeepSeekV41Tokens::kBosTokenId);
        reg_special(DeepSeekV41Tokens::kEosToken,       DeepSeekV41Tokens::kEosTokenId);
        add_token("<pad>",                              DeepSeekV41Tokens::kPadTokenId);
        reg_special(DeepSeekV41Tokens::kSystemToken,    DeepSeekV41Tokens::kSystemTokenId);
        reg_special(DeepSeekV41Tokens::kUserToken,      DeepSeekV41Tokens::kUserTokenId);
        reg_special(DeepSeekV41Tokens::kAssistantToken, DeepSeekV41Tokens::kAssistantTokenId);
        reg_special(DeepSeekV41Tokens::kImageToken,     DeepSeekV41Tokens::kImageTokenId);

        // Populate all 256 byte-level tokens starting at ID 3
        const auto& b2u = byte_to_utf8_table();
        for (uint32_t b = 0; b < 256u; ++b) {
            add_token(b2u[b], 3u + b);
        }

        // Register DSML & thinking control tokens
        uint32_t ctrl_id = 128810u;
        const char* ctrls[] = {
            DeepSeekV41Tokens::kThinkOpen,
            DeepSeekV41Tokens::kThinkClose,
            DeepSeekV41Tokens::kDsmlCallsOpen,
            DeepSeekV41Tokens::kDsmlCallsClose,
            DeepSeekV41Tokens::kDsmlInvokeOpen,
            DeepSeekV41Tokens::kDsmlInvokeClose,
            DeepSeekV41Tokens::kDsmlParamOpen,
            DeepSeekV41Tokens::kDsmlParamClose
        };
        for (const char* c : ctrls) {
            reg_special(c, ctrl_id++);
        }

        byte_level_mode_ = true;
        bos_id_ = DeepSeekV41Tokens::kBosTokenId;
        eos_id_ = DeepSeekV41Tokens::kEosTokenId;
        pad_id_ = DeepSeekV41Tokens::kPadTokenId;
        rebuild_prefix_bitmap();
    }

    bool load_from_json_file(const std::string& path) {
        std::ifstream f(path);
        if (!f) return false;
        std::ostringstream ss;
        ss << f.rdbuf();
        return load_from_json_string(ss.str());
    }

    bool load_from_json_string(const std::string& json) {
        vocab_.clear();
        id_to_token_.clear();
        merges_.clear();
        special_tokens_.clear();
        unigram_scores_.clear();
        clear_prefix_bitmap();
        vocab_.reserve(DeepSeekV41Tokens::kVocabSize);

        // 1. Parse "vocab": { "tok": id } (BPE) OR [ ["tok", score], ... ] (Unigram)
        size_t vp = json.find("\"vocab\"");
        if (vp != std::string::npos) {
            size_t p = json.find(':', vp);
            if (p != std::string::npos) {
                ++p; skip_ws(json, p);
                if (p < json.size() && json[p] == '{') {
                    ++p;
                    while (p < json.size()) {
                        skip_ws(json, p);
                        if (p >= json.size() || json[p] == '}') break;
                        if (json[p] == ',') { ++p; continue; }
                        std::string tok;
                        if (!parse_json_string(json, p, tok)) break;
                        skip_ws(json, p);
                        if (p < json.size() && json[p] == ':') ++p;
                        skip_ws(json, p);
                        uint32_t id = 0;
                        if (!parse_uint(json, p, id)) break;
                        add_token(tok, id);
                    }
                } else if (p < json.size() && json[p] == '[') {
                    size_t end_v = find_matching_bracket(json, p, '[', ']');
                    ++p;
                    uint32_t uid = 0;
                    while (p < end_v) {
                        skip_ws(json, p);
                        if (p >= end_v || json[p] == ']') break;
                        if (json[p] == ',') { ++p; continue; }
                        if (json[p] == '[') {
                            ++p; skip_ws(json, p);
                            std::string piece;
                            if (!parse_json_string(json, p, piece)) break;
                            skip_ws(json, p);
                            if (p < end_v && json[p] == ',') ++p;
                            skip_ws(json, p);
                            size_t num_end = p;
                            while (num_end < end_v && (json[num_end] == '-' || json[num_end] == '+' ||
                                   json[num_end] == '.' || json[num_end] == 'e' || json[num_end] == 'E' ||
                                   (json[num_end] >= '0' && json[num_end] <= '9'))) ++num_end;
                            float sc = -10.0f;
                            if (num_end > p) {
                                char* ep = nullptr;
                                const std::string num_s = json.substr(p, num_end - p);
                                const float parsed = std::strtof(num_s.c_str(), &ep);
                                if (ep != num_s.c_str() && std::isfinite(parsed)) sc = parsed;
                            }
                            p = num_end;
                            skip_ws(json, p);
                            if (p < end_v && json[p] == ']') ++p;
                            add_token(piece, uid);
                            unigram_scores_[piece] = sc;
                            ++uid;
                        } else {
                            ++p;
                        }
                    }
                }
            }
        }

        // 2. Parse "merges": [ "a b" | ["a", "b"], ... ]
        size_t mp = json.find("\"merges\"");
        if (mp != std::string::npos) {
            size_t ob = json.find('[', mp);
            if (ob != std::string::npos) {
                size_t p = ob + 1;
                uint32_t rank = 0;
                while (p < json.size()) {
                    skip_ws(json, p);
                    if (p >= json.size() || json[p] == ']') break;
                    if (json[p] == ',') { ++p; continue; }
                    if (json[p] == '[') {
                        ++p; skip_ws(json, p);
                        std::string a, b;
                        if (!parse_json_string(json, p, a)) break;
                        skip_ws(json, p);
                        if (p < json.size() && json[p] == ',') ++p;
                        skip_ws(json, p);
                        if (!parse_json_string(json, p, b)) break;
                        skip_ws(json, p);
                        if (p < json.size() && json[p] == ']') ++p;
                        add_merge(a, b, rank++);
                    } else {
                        std::string pair_str;
                        if (!parse_json_string(json, p, pair_str)) break;
                        size_t sp = pair_str.find(' ');
                        if (sp != std::string::npos) {
                            add_merge(pair_str.substr(0, sp), pair_str.substr(sp + 1), rank++);
                        }
                    }
                }
            }
        }

        // 3. Parse "added_tokens" with string-aware bracket matching (takes precedence over BPE)
        size_t ap = json.find("\"added_tokens\"");
        if (ap != std::string::npos) {
            size_t ob = json.find('[', ap);
            size_t cb = (ob != std::string::npos) ? find_matching_bracket(json, ob, '[', ']') : std::string::npos;
            if (ob != std::string::npos && cb != std::string::npos) {
                size_t p = ob + 1;
                while (p < cb) {
                    size_t obj = json.find('{', p);
                    if (obj == std::string::npos || obj >= cb) break;
                    size_t end = find_matching_bracket(json, obj, '{', '}');
                    if (end == std::string::npos || end > cb) break;
                    std::string sub = json.substr(obj, end - obj + 1);
                    size_t idp = sub.find("\"id\"");
                    size_t ctp = sub.find("\"content\"");
                    if (idp != std::string::npos && ctp != std::string::npos) {
                        const size_t id_col = sub.find(':', idp);
                        const size_t ct_col = sub.find(':', ctp);
                        if (id_col != std::string::npos && ct_col != std::string::npos) {
                            size_t q = id_col + 1;
                            skip_ws(sub, q);
                            uint32_t id = 0;
                            parse_uint(sub, q, id);
                            size_t cq = ct_col + 1;
                            skip_ws(sub, cq);
                            std::string content;
                            if (parse_json_string(sub, cq, content) && !content.empty()) {
                                add_token(content, id);
                                special_tokens_.push_back({content, id});
                            }
                        }
                    }
                    p = end + 1;
                }
            }
        }

        byte_level_mode_ = (vocab_.count("\xC4\xA0") > 0 || vocab_.count("\xC4\x8A") > 0);
        rebuild_prefix_bitmap();
        sync_bos_eos();
        return !vocab_.empty();
    }

    // Add a special/added token programmatically (rebuilds the 8 KiB prefix bitmap)
    void add_special_token(const std::string& content, uint32_t id) {
        if (content.empty()) return;
        add_token(content, id);
        for (auto& sp : special_tokens_) {
            if (sp.first == content) {
                sp.second = id;
                rebuild_prefix_bitmap();
                return;
            }
        }
        special_tokens_.push_back({content, id});
        rebuild_prefix_bitmap();
    }

    // =========================================================================
    // Encoding & Decoding (with 8 KiB Prefix-Bitmap Special Token Fast-Path)
    // =========================================================================
    std::vector<uint32_t> encode(const std::string& text, bool add_bos = false) const {
        std::vector<uint32_t> out;
        out.reserve(text.size() / 3u + 4u);
        encode_append(text, out, add_bos);
        return out;
    }

    void encode_append(const std::string& text, std::vector<uint32_t>& out, bool add_bos = false) const {
        if (add_bos) out.push_back(bos_id_);
        if (text.empty()) return;

        if (special_tokens_.empty()) {
            encode_segment(text, out);
            return;
        }

        const size_t n = text.size();
        size_t seg_start = 0;
        size_t pos = 0;

        while (pos < n) {
            const uint8_t b0 = static_cast<uint8_t>(text[pos]);
            const uint8_t mask = start_mask_[b0];
            if (mask == 0u) {
                ++pos;
                continue;
            }

            // O(1) 8 KiB 2-byte prefix bitmap rejection for >=2-byte special tokens
            bool can_match = (mask & 0x01u) != 0u; // 1-byte special token exists
            if (!can_match && (mask & 0x02u) != 0u && pos + 1u < n) {
                const uint8_t b1 = static_cast<uint8_t>(text[pos + 1u]);
                const uint32_t pair = (static_cast<uint32_t>(b0) << 8) | static_cast<uint32_t>(b1);
                can_match = ((prefix_bits_[pair >> 6] >> (pair & 63u)) & 1ULL) != 0ULL;
            }
            if (!can_match) {
                ++pos;
                continue;
            }

            // Longest-match lookup among special tokens starting with b0
            size_t best_len = 0;
            uint32_t best_id = 0;
            for (const auto& sp : special_by_first_[b0]) {
                const size_t slen = sp.first.size();
                if (slen > best_len && pos + slen <= n &&
                    std::memcmp(text.data() + pos, sp.first.data(), slen) == 0) {
                    best_len = slen;
                    best_id = sp.second;
                }
            }
            if (best_len > 0) {
                if (pos > seg_start) {
                    encode_segment(text.substr(seg_start, pos - seg_start), out);
                }
                out.push_back(best_id);
                pos += best_len;
                seg_start = pos;
            } else {
                ++pos;
            }
        }

        if (seg_start < n) {
            encode_segment(text.substr(seg_start, n - seg_start), out);
        }
    }

    std::string decode(const std::vector<uint32_t>& ids) const {
        std::string raw;
        raw.reserve(ids.size() * 4u);
        for (uint32_t id : ids) {
            if (id < id_to_token_.size()) raw += id_to_token_[id];
        }
        if (!byte_level_mode_) return raw;
        return decode_byte_level(raw);
    }

    std::string decode_token(uint32_t id) const {
        std::string s = (id < id_to_token_.size()) ? id_to_token_[id] : "";
        return byte_level_mode_ ? decode_byte_level(s) : s;
    }

    // Accessors
    size_t vocab_size() const noexcept { return vocab_.size(); }
    size_t max_token_id_capacity() const noexcept { return id_to_token_.size(); }
    size_t merge_count() const noexcept { return merges_.size(); }
    size_t special_token_count() const noexcept { return special_tokens_.size(); }
    bool is_unigram() const noexcept { return !unigram_scores_.empty() && merges_.empty(); }
    bool byte_level_mode() const noexcept { return byte_level_mode_; }
    bool is_byte_level() const noexcept { return byte_level_mode_; }
    uint32_t bos_id() const noexcept { return bos_id_; }
    uint32_t eos_id() const noexcept { return eos_id_; }
    uint32_t pad_id() const noexcept { return pad_id_; }

    // 8 KiB prefix bitmap introspection (for verification / diagnostics)
    bool prefix_bitmap_has(uint8_t b0, uint8_t b1) const noexcept {
        const uint32_t pair = (static_cast<uint32_t>(b0) << 8) | static_cast<uint32_t>(b1);
        return ((prefix_bits_[pair >> 6] >> (pair & 63u)) & 1ULL) != 0ULL;
    }
    uint8_t start_mask_at(uint8_t b0) const noexcept { return start_mask_[b0]; }

private:
    void clear_prefix_bitmap() noexcept {
        std::memset(prefix_bits_, 0, sizeof(prefix_bits_));
        std::memset(start_mask_, 0, sizeof(start_mask_));
        for (auto& bucket : special_by_first_) bucket.clear();
    }

    void rebuild_prefix_bitmap() {
        clear_prefix_bitmap();
        for (const auto& sp : special_tokens_) {
            if (sp.first.empty()) continue;
            const uint8_t b0 = static_cast<uint8_t>(sp.first[0]);
            if (sp.first.size() == 1u) {
                start_mask_[b0] |= 0x01u;
            } else {
                start_mask_[b0] |= 0x02u;
                const uint8_t b1 = static_cast<uint8_t>(sp.first[1]);
                const uint32_t pair = (static_cast<uint32_t>(b0) << 8) | static_cast<uint32_t>(b1);
                prefix_bits_[pair >> 6] |= (1ULL << (pair & 63u));
            }
            special_by_first_[b0].push_back(sp);
        }
        // Sort each bucket descending by length for greedy longest-match
        for (auto& bucket : special_by_first_) {
            std::sort(bucket.begin(), bucket.end(),
                      [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        }
    }

    void add_token(const std::string& tok, uint32_t id) {
        vocab_[tok] = id;
        if (id >= id_to_token_.size()) id_to_token_.resize(static_cast<size_t>(id) + 1u);
        id_to_token_[id] = tok;
    }

    void add_merge(const std::string& a, const std::string& b, uint32_t rank) {
        merges_[a + "\x1F" + b] = rank;
    }

    void sync_bos_eos() noexcept {
        const char* bos_cands[] = {
            DeepSeekV41Tokens::kBosToken, "<|begin_of_text|>", "<s>"
        };
        const char* eos_cands[] = {
            DeepSeekV41Tokens::kEosToken, "<|end_of_text|>", "</s>"
        };
        const char* pad_cands[] = {
            "<pad>", "<|pad|>", DeepSeekV41Tokens::kEosToken
        };
        for (const char* b : bos_cands) {
            auto it = vocab_.find(b);
            if (it != vocab_.end()) { bos_id_ = it->second; break; }
        }
        for (const char* e : eos_cands) {
            auto it = vocab_.find(e);
            if (it != vocab_.end()) { eos_id_ = it->second; break; }
        }
        for (const char* p : pad_cands) {
            auto it = vocab_.find(p);
            if (it != vocab_.end()) { pad_id_ = it->second; break; }
        }
    }

    static std::string encode_byte_level_markers(const std::string& s) {
        return encode_byte_level(s);
    }

    static std::string decode_byte_level_markers(const std::string& s) {
        return decode_byte_level(s);
    }

    void encode_segment(const std::string& seg, std::vector<uint32_t>& out) const {
        if (seg.empty()) return;
        // Direct exact-vocab fast-path (preserves already byte-level-encoded tokens such as "\xC4\xA0hi")
        if (auto it = vocab_.find(seg); it != vocab_.end()) {
            out.push_back(it->second);
            return;
        }
        if (is_unigram()) {
            std::string chunk = byte_level_mode_ ? encode_byte_level(seg) : seg;
            encode_unigram_viterbi(chunk, out);
            return;
        }
        // Apply DeepSeek pre-tokenizer split before per-chunk BPE
        auto pieces = pretokenize_deepseek(seg);
        for (const auto& piece : pieces) {
            encode_chunk(piece, out);
        }
    }

    void encode_chunk(const std::string& raw_chunk, std::vector<uint32_t>& out) const {
        if (raw_chunk.empty()) return;
        std::string chunk = byte_level_mode_ ? encode_byte_level(raw_chunk) : raw_chunk;
        if (is_unigram()) {
            encode_unigram_viterbi(chunk, out);
            return;
        }
        encode_bpe_nlogn(chunk, out);
    }

    // O(N log N) Priority-Queue BPE Merge Engine over Doubly-Linked Symbol Nodes
    void encode_bpe_nlogn(const std::string& chunk, std::vector<uint32_t>& out) const {
        struct Node {
            std::string sym;
            int prev = -1;
            int next = -1;
            bool alive = true;
        };
        std::vector<Node> nodes;
        nodes.reserve(chunk.size());
        for (size_t i = 0; i < chunk.size(); ) {
            unsigned char c = static_cast<unsigned char>(chunk[i]);
            size_t len = (c < 0x80u) ? 1u : ((c < 0xE0u) ? 2u : ((c < 0xF0u) ? 3u : 4u));
            len = std::min(len, chunk.size() - i);
            int idx = static_cast<int>(nodes.size());
            nodes.push_back(Node{chunk.substr(i, len), idx - 1, -1, true});
            if (idx > 0) nodes[static_cast<size_t>(idx - 1)].next = idx;
            i += len;
        }

        struct Cand {
            uint32_t rank;
            int left;
            int right;
            bool operator>(const Cand& o) const noexcept {
                return (rank != o.rank) ? (rank > o.rank) : (left > o.left);
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

        auto push_pair = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            auto it = merges_.find(nodes[static_cast<size_t>(l)].sym + "\x1F" + nodes[static_cast<size_t>(r)].sym);
            if (it != merges_.end()) pq.push(Cand{it->second, l, r});
        };

        for (int i = 0; i + 1 < static_cast<int>(nodes.size()); ++i) push_pair(i, i + 1);

        while (!pq.empty()) {
            Cand c = pq.top(); pq.pop();
            auto& L = nodes[static_cast<size_t>(c.left)];
            auto& R = nodes[static_cast<size_t>(c.right)];
            if (!L.alive || !R.alive || L.next != c.right) continue;
            auto it = merges_.find(L.sym + "\x1F" + R.sym);
            if (it == merges_.end() || it->second != c.rank) continue;

            L.sym += R.sym;
            R.alive = false;
            L.next = R.next;
            if (R.next >= 0) nodes[static_cast<size_t>(R.next)].prev = c.left;

            if (L.prev >= 0) push_pair(L.prev, c.left);
            if (L.next >= 0) push_pair(c.left, L.next);
        }

        for (int cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
            const auto& s = nodes[static_cast<size_t>(cur)].sym;
            auto it = vocab_.find(s);
            if (it != vocab_.end()) {
                out.push_back(it->second);
            } else {
                for (unsigned char c : s) {
                    auto bit = vocab_.find(std::string(1, static_cast<char>(c)));
                    out.push_back(bit != vocab_.end() ? bit->second : static_cast<uint32_t>(c));
                }
            }
        }
    }

    // Unigram Viterbi DP segmentation
    void encode_unigram_viterbi(const std::string& text, std::vector<uint32_t>& out) const {
        const size_t n = text.size();
        std::vector<double> dp(n + 1, -1e30);
        std::vector<size_t> back(n + 1, 0);
        dp[0] = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (dp[i] <= -1e29) continue;
            for (size_t len = 1; len <= std::min<size_t>(16, n - i); ++len) {
                std::string sub = text.substr(i, len);
                auto it = unigram_scores_.find(sub);
                double sc = (it != unigram_scores_.end()) ? static_cast<double>(it->second) : (len == 1 ? -15.0 : -1e20);
                if (dp[i] + sc > dp[i + len]) {
                    dp[i + len] = dp[i] + sc;
                    back[i + len] = i;
                }
            }
        }
        std::vector<uint32_t> rev;
        for (size_t cur = n; cur > 0; cur = back[cur]) {
            std::string piece = text.substr(back[cur], cur - back[cur]);
            auto it = vocab_.find(piece);
            rev.push_back(it != vocab_.end() ? it->second : 0u);
        }
        for (auto it = rev.rbegin(); it != rev.rend(); ++it) out.push_back(*it);
    }

    // =========================================================================
    // UTF-8 & Character Classification Helpers for DeepSeek Pre-Tokenizer
    // =========================================================================
    static size_t decode_utf8_at(const std::string& s, size_t i, uint32_t& cp) noexcept {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80u) {
            cp = b0;
            return 1u;
        }
        if ((b0 & 0xE0u) == 0xC0u && i + 1u < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            if ((b1 & 0xC0u) == 0x80u) {
                cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
                return 2u;
            }
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2u < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
                return 3u;
            }
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3u < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
            const uint8_t b3 = static_cast<uint8_t>(s[i + 3u]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
                return 4u;
            }
        }
        cp = b0;
        return 1u;
    }

    static bool is_horiz_ws(uint32_t cp) noexcept {
        return cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f' || cp == 0x00A0u || cp == 0x3000u;
    }

    static bool is_cjk(uint32_t cp) noexcept {
        return (cp >= 0x4E00u && cp <= 0x9FFFu) ||  // CJK Unified Ideographs
               (cp >= 0x3400u && cp <= 0x4DBFu) ||  // CJK Extension A
               (cp >= 0x3040u && cp <= 0x309Fu) ||  // Hiragana
               (cp >= 0x30A0u && cp <= 0x30FFu) ||  // Katakana
               (cp >= 0xAC00u && cp <= 0xD7AFu) ||  // Hangul Syllables
               (cp >= 0xF900u && cp <= 0xFAFFu) ||  // CJK Compatibility Ideographs
               (cp >= 0x20000u && cp <= 0x2A6DFu);  // CJK Extension B
    }

    static bool is_non_cjk_letter(uint32_t cp) noexcept {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp >= 0x00C0u && cp <= 0x024Fu && cp != 0x00D7u && cp != 0x00F7u) return true; // Latin Extended
        if (cp >= 0x0370u && cp <= 0x052Fu) return true; // Greek & Cyrillic
        return false;
    }

    static bool is_punct_or_symbol(uint32_t cp) noexcept {
        if (cp == '\r' || cp == '\n' || is_horiz_ws(cp)) return false;
        if (cp >= '0' && cp <= '9') return false;
        if (is_cjk(cp) || is_non_cjk_letter(cp)) return false;
        return true;
    }

    static char ascii_lower(char c) noexcept {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    }

    static size_t match_contraction(const std::string& s, size_t i) noexcept {
        if (i >= s.size() || s[i] != '\'') return 0u;
        if (i + 2u < s.size()) {
            char c1 = ascii_lower(s[i + 1u]);
            char c2 = ascii_lower(s[i + 2u]);
            if ((c1 == 'l' && c2 == 'l') ||
                (c1 == 'v' && c2 == 'e') ||
                (c1 == 'r' && c2 == 'e')) {
                return 3u;
            }
        }
        if (i + 1u < s.size()) {
            char c1 = ascii_lower(s[i + 1u]);
            if (c1 == 's' || c1 == 'd' || c1 == 'm' || c1 == 't') {
                return 2u;
            }
        }
        return 0u;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    static size_t find_matching_bracket(const std::string& s, size_t open_pos, char open_c, char close_c) noexcept {
        int depth = 0;
        bool in_str = false;
        for (size_t i = open_pos; i < s.size(); ++i) {
            char c = s[i];
            if (in_str) {
                if (c == '\\' && i + 1 < s.size()) { ++i; continue; }
                if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') { in_str = true; continue; }
            if (c == open_c) ++depth;
            else if (c == close_c) {
                if (--depth == 0) return i;
            }
        }
        return std::string::npos;
    }

    static void skip_ws(const std::string& s, size_t& p) noexcept {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    }

    static bool parse_json_string(const std::string& s, size_t& p, std::string& out) {
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\' && p < s.size()) {
                char e = s[p++];
                switch (e) {
                    case '"':  out += '"';  break;
                    case '\\': out += '\\'; break;
                    case 'n':  out += '\n'; break;
                    case 'r':  out += '\r'; break;
                    case 't':  out += '\t'; break;
                    case 'u':
                        if (p + 4 <= s.size()) {
                            uint32_t cp = 0;
                            for (int k = 0; k < 4; ++k) {
                                char h = s[p++];
                                cp <<= 4;
                                if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                                else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + h - 'a');
                                else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + h - 'A');
                            }
                            append_utf8(out, cp);
                        }
                        break;
                    default:   out += e;    break;
                }
            } else {
                out += c;
            }
        }
        return false;
    }

    static bool parse_uint(const std::string& s, size_t& p, uint32_t& out) noexcept {
        if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
        uint32_t v = 0;
        while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
            v = v * 10u + static_cast<uint32_t>(s[p++] - '0');
        }
        out = v;
        return true;
    }

    std::unordered_map<std::string, uint32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, uint32_t> merges_;
    std::unordered_map<std::string, float> unigram_scores_;
    std::vector<std::pair<std::string, uint32_t>> special_tokens_;
    std::array<std::vector<std::pair<std::string, uint32_t>>, 256> special_by_first_{};

    // Harvested 8 KiB 2-byte prefix bitmap + 256-entry start_mask_ (zero-alloc O(1) rejection)
    uint64_t prefix_bits_[1024]{};
    uint8_t  start_mask_[256]{};

    bool byte_level_mode_ = false;
    uint32_t bos_id_ = DeepSeekV41Tokens::kBosTokenId;
    uint32_t eos_id_ = DeepSeekV41Tokens::kEosTokenId;
    uint32_t pad_id_ = DeepSeekV41Tokens::kPadTokenId;
};

} // namespace spectral::runtime
