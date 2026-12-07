#pragma once
// Spectral-Stream-CPP v18.0 (Phase 1C): Native DeepSeek-V4.1-Flash Leading-Space DSML Parser
// & Incremental Streaming State Machine
// Implements:
//   1. Batch `DsmlToolParser::parse()` supporting mandatory DeepSeek-V4.1 leading-space DSML tags
//      (`<｜DSML｜ calls>`, `<｜DSML｜ invoke>`, `<｜DSML｜ parameter>`) with legacy unspaced fallback
//      and exact `string="false"` unquoted JSON scalar preservation
//   2. `IncrementalDsmlStreamParser` token-by-token streaming state machine emitting real-time
//      OpenAI `tool_calls` delta JSON chunks + `<think>...</think>` `reasoning_content` deltas
//   3. Rung 4 SWE-Protégé Escalation Router.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace spectral::runtime {

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::vector<std::pair<std::string, std::string>> params;
    // Parallel to `params`: true => JSON string (quoted), false => raw JSON scalar/object/array (unquoted)
    std::vector<bool> param_is_string;

    bool is_param_string(size_t idx) const noexcept {
        return (idx < param_is_string.size()) ? param_is_string[idx] : true;
    }
};

class DsmlToolParser {
public:
    static std::string json_escape(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (char c : s) {
            switch (c) {
                case '\"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:   out += c;      break;
            }
        }
        return out;
    }

    static std::vector<ParsedToolCall> parse(const std::string& text) {
        std::vector<ParsedToolCall> calls;
        size_t pos = 0;
        int call_idx = 0;

        while (true) {
            size_t inv = find_tag(text, "invoke", pos);
            if (inv == std::string::npos) break;
            size_t inv_gt = text.find('>', inv);
            if (inv_gt == std::string::npos) break;

            std::string inv_header = text.substr(inv, inv_gt - inv);
            ParsedToolCall tc;
            tc.id = "call_dsml_" + std::to_string(++call_idx);
            tc.name = extract_attr(inv_header, "name");

            size_t inv_end = find_close_tag(text, "invoke", inv_gt + 1);
            if (inv_end == std::string::npos) inv_end = text.size();

            size_t ppos = inv_gt + 1;
            while (ppos < inv_end) {
                size_t p_open = find_tag(text, "parameter", ppos);
                if (p_open == std::string::npos || p_open >= inv_end) break;
                size_t p_gt = text.find('>', p_open);
                if (p_gt == std::string::npos || p_gt >= inv_end) break;
                size_t p_close = find_close_tag(text, "parameter", p_gt + 1);
                if (p_close == std::string::npos || p_close > inv_end) break;

                std::string p_hdr = text.substr(p_open, p_gt - p_open);
                std::string key = extract_attr(p_hdr, "name");
                std::string str_flag = extract_attr(p_hdr, "string");
                bool is_str = (str_flag != "false");
                std::string val = text.substr(p_gt + 1, p_close - (p_gt + 1));
                if (!key.empty()) {
                    tc.params.emplace_back(std::move(key), std::move(val));
                    tc.param_is_string.push_back(is_str);
                }
                ppos = p_close + 1;
            }

            if (!tc.name.empty()) calls.push_back(std::move(tc));
            pos = inv_end + 1;
        }
        return calls;
    }

    // Format a single parameter as a JSON key:value fragment (raw JSON, before outer string escaping)
    static std::string format_param_json_fragment(const std::string& key,
                                                  const std::string& val,
                                                  bool is_string) {
        std::string frag = "\"" + json_escape(key) + "\":";
        if (is_string) {
            frag += "\"" + json_escape(val) + "\"";
        } else {
            // Preserve unquoted JSON scalars (numbers, booleans, null, arrays, objects)
            std::string trimmed = trim_ws(val);
            frag += trimmed.empty() ? "null" : trimmed;
        }
        return frag;
    }

    static std::string to_arguments_json(const ParsedToolCall& call) {
        std::string args = "{";
        for (size_t j = 0; j < call.params.size(); ++j) {
            if (j > 0) args += ",";
            args += format_param_json_fragment(call.params[j].first,
                                               call.params[j].second,
                                               call.is_param_string(j));
        }
        args += "}";
        return args;
    }

    static std::string to_openai_tool_calls_json(const std::vector<ParsedToolCall>& calls) {
        std::ostringstream os;
        os << "[";
        for (size_t i = 0; i < calls.size(); ++i) {
            if (i > 0) os << ",";
            std::string args_json = to_arguments_json(calls[i]);
            os << "{\"id\":\"" << json_escape(calls[i].id)
               << "\",\"type\":\"function\",\"function\":{\"name\":\""
               << json_escape(calls[i].name) << "\",\"arguments\":\""
               << json_escape(args_json) << "\"}}";
        }
        os << "]";
        return os.str();
    }

    // DeepSeek-V4.1-Flash mandatory leading-space tags (`<｜DSML｜ invoke`, `<｜DSML｜ calls>`, etc.)
    // with backward-compatible fallback to unspaced V3-style tags (`<｜DSML｜invoke`, `<|DSML|invoke`).
    static size_t find_tag(const std::string& s, const std::string& tag, size_t from) {
        const std::string fw_spaced   = "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C " + tag;
        const std::string asc_spaced  = "<|DSML| " + tag;
        const std::string fw_legacy   = "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" + tag;
        const std::string asc_legacy  = "<|DSML|" + tag;
        return std::min({
            s.find(fw_spaced, from),
            s.find(asc_spaced, from),
            s.find(fw_legacy, from),
            s.find(asc_legacy, from)
        });
    }

    static size_t find_close_tag(const std::string& s, const std::string& tag, size_t from) {
        const std::string fw_spaced   = "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C " + tag;
        const std::string asc_spaced  = "</|DSML| " + tag;
        const std::string fw_legacy   = "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" + tag;
        const std::string asc_legacy  = "</|DSML|" + tag;
        return std::min({
            s.find(fw_spaced, from),
            s.find(asc_spaced, from),
            s.find(fw_legacy, from),
            s.find(asc_legacy, from)
        });
    }

    static std::string extract_attr(const std::string& hdr, const std::string& attr) {
        std::string needle = attr + "=\"";
        size_t p = hdr.find(needle);
        if (p == std::string::npos) return "";
        p += needle.size();
        size_t q = hdr.find('\"', p);
        return (q == std::string::npos) ? "" : hdr.substr(p, q - p);
    }

private:
    static std::string trim_ws(const std::string& s) {
        size_t a = 0;
        while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
        size_t b = s.size();
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
        return s.substr(a, b - a);
    }
};

// ============================================================================
// Upgrade 44 / Phase 1C: Incremental Leading-Space DSML + Reasoning Stream Parser
// Feeds token chunks incrementally and emits structured SSE delta events immediately!
// ============================================================================
struct StreamDeltaEvent {
    enum class Kind { TEXT, REASONING, TOOL_CALL_START, TOOL_CALL_ARGS, TOOL_CALL_END };
    Kind kind = Kind::TEXT;
    int tool_index = 0;
    std::string tool_id;
    std::string tool_name;
    std::string payload; // text, reasoning text, or JSON argument fragment
};

class IncrementalDsmlStreamParser {
public:
    std::vector<StreamDeltaEvent> feed(const std::string& token_chunk) {
        buf_ += token_chunk;
        std::vector<StreamDeltaEvent> events;

        while (!buf_.empty()) {
            if (state_ == State::NORMAL) {
                // Check for <think>, <｜DSML｜ invoke, <｜DSML｜ calls>, or legacy function_calls
                size_t tp = buf_.find("<think>");
                size_t ip = DsmlToolParser::find_tag(buf_, "invoke", 0);
                size_t cp = DsmlToolParser::find_tag(buf_, "calls", 0);
                size_t cc = DsmlToolParser::find_close_tag(buf_, "calls", 0);
                size_t fp = DsmlToolParser::find_tag(buf_, "function_calls", 0);
                size_t cf = DsmlToolParser::find_close_tag(buf_, "function_calls", 0);

                // Strip bare calls / function_calls wrapper tags silently
                if (cp == 0 || cc == 0 || fp == 0 || cf == 0) {
                    size_t gt = buf_.find('>');
                    if (gt == std::string::npos) break; // wait for '>'
                    buf_.erase(0, gt + 1);
                    continue;
                }

                size_t next_tag = std::min({tp, ip, cp, cc, fp, cf});
                if (next_tag == std::string::npos) {
                    // Emit safe prefix, holding back partial '<...' suffix if present
                    size_t lt = buf_.rfind('<');
                    if (lt != std::string::npos && buf_.size() - lt < 36) {
                        if (lt > 0) {
                            events.push_back({StreamDeltaEvent::Kind::TEXT, 0, "", "", buf_.substr(0, lt)});
                            buf_.erase(0, lt);
                        }
                        break;
                    }
                    events.push_back({StreamDeltaEvent::Kind::TEXT, 0, "", "", buf_});
                    buf_.clear();
                    break;
                }
                if (next_tag > 0) {
                    events.push_back({StreamDeltaEvent::Kind::TEXT, 0, "", "", buf_.substr(0, next_tag)});
                    buf_.erase(0, next_tag);
                    continue;
                }
                if (tp == 0) {
                    buf_.erase(0, 7);
                    state_ = State::THINKING;
                } else if (ip == 0) {
                    size_t gt = buf_.find('>');
                    if (gt == std::string::npos) break;
                    std::string hdr = buf_.substr(0, gt);
                    cur_tool_name_ = DsmlToolParser::extract_attr(hdr, "name");
                    cur_tool_id_ = "call_dsml_" + std::to_string(++tool_count_);
                    cur_param_count_ = 0;
                    buf_.erase(0, gt + 1);
                    events.push_back({StreamDeltaEvent::Kind::TOOL_CALL_START, tool_count_ - 1, cur_tool_id_, cur_tool_name_, "{"});
                    state_ = State::IN_INVOKE;
                }
            } else if (state_ == State::THINKING) {
                size_t ep = buf_.find("</think>");
                if (ep == std::string::npos) {
                    size_t lt = buf_.rfind('<');
                    if (lt != std::string::npos && buf_.size() - lt < 10) {
                        if (lt > 0) {
                            events.push_back({StreamDeltaEvent::Kind::REASONING, 0, "", "", buf_.substr(0, lt)});
                            buf_.erase(0, lt);
                        }
                        break;
                    }
                    events.push_back({StreamDeltaEvent::Kind::REASONING, 0, "", "", buf_});
                    buf_.clear();
                    break;
                }
                if (ep > 0) {
                    events.push_back({StreamDeltaEvent::Kind::REASONING, 0, "", "", buf_.substr(0, ep)});
                }
                buf_.erase(0, ep + 8);
                state_ = State::NORMAL;
            } else if (state_ == State::IN_INVOKE) {
                size_t pp = DsmlToolParser::find_tag(buf_, "parameter", 0);
                size_t ci = DsmlToolParser::find_close_tag(buf_, "invoke", 0);
                if (pp != std::string::npos && (ci == std::string::npos || pp < ci)) {
                    size_t gt = buf_.find('>', pp);
                    if (gt == std::string::npos) break;
                    size_t cp = DsmlToolParser::find_close_tag(buf_, "parameter", gt + 1);
                    if (cp == std::string::npos) break;
                    size_t cp_gt = buf_.find('>', cp);
                    if (cp_gt == std::string::npos) break;

                    std::string p_hdr = buf_.substr(pp, gt - pp);
                    std::string key = DsmlToolParser::extract_attr(p_hdr, "name");
                    bool is_str = (DsmlToolParser::extract_attr(p_hdr, "string") != "false");
                    std::string val = buf_.substr(gt + 1, cp - (gt + 1));
                    std::string frag = (cur_param_count_++ > 0 ? "," : "")
                                     + DsmlToolParser::format_param_json_fragment(key, val, is_str);
                    events.push_back({StreamDeltaEvent::Kind::TOOL_CALL_ARGS, tool_count_ - 1, cur_tool_id_, cur_tool_name_, frag});
                    buf_.erase(0, cp_gt + 1);
                } else if (ci != std::string::npos) {
                    size_t gt = buf_.find('>', ci);
                    if (gt == std::string::npos) break;
                    events.push_back({StreamDeltaEvent::Kind::TOOL_CALL_END, tool_count_ - 1, cur_tool_id_, cur_tool_name_, "}"});
                    buf_.erase(0, gt + 1);
                    state_ = State::NORMAL;
                } else {
                    break; // Wait for more tokens
                }
            }
        }
        return events;
    }

    std::vector<StreamDeltaEvent> flush() {
        std::vector<StreamDeltaEvent> events;
        if (!buf_.empty()) {
            if (state_ == State::THINKING) {
                events.push_back({StreamDeltaEvent::Kind::REASONING, 0, "", "", buf_});
            } else if (state_ == State::NORMAL) {
                events.push_back({StreamDeltaEvent::Kind::TEXT, 0, "", "", buf_});
            }
            buf_.clear();
        }
        return events;
    }

    void reset() {
        state_ = State::NORMAL;
        buf_.clear();
        tool_count_ = 0;
        cur_param_count_ = 0;
        cur_tool_id_.clear();
        cur_tool_name_.clear();
    }

private:
    enum class State { NORMAL, THINKING, IN_INVOKE };
    State state_ = State::NORMAL;
    std::string buf_;
    int tool_count_ = 0;
    int cur_param_count_ = 0;
    std::string cur_tool_id_;
    std::string cur_tool_name_;
};

// Rung 4: SWE-Protégé Collaborative Escalation Router
struct ProtegeRouter {
    double entropy_threshold = 2.4;
    uint64_t local_fast_turns = 0;
    uint64_t deep_escalated_turns = 0;

    bool should_escalate_to_deep(const std::vector<float>& top_probs) noexcept {
        double H = 0.0;
        for (float p : top_probs) {
            if (p > 1e-9f) H -= static_cast<double>(p) * std::log2(static_cast<double>(p));
        }
        if (H > entropy_threshold) {
            ++deep_escalated_turns;
            return true;
        }
        ++local_fast_turns;
        return false;
    }

    double fast_turn_fraction() const noexcept {
        uint64_t tot = local_fast_turns + deep_escalated_turns;
        return tot ? static_cast<double>(local_fast_turns) / static_cast<double>(tot) : 0.0;
    }
};

} // namespace spectral::runtime
