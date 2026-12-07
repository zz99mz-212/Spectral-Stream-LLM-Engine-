#pragma once
// Spectral-Stream-CPP v18.0 (Phase 1C): Exact DeepSeek-V4.1-Flash-1017 Prompt Encoder & Stream Parser
// Implements Layer 2 of the upstream `deepseek_v41` tokenization stack:
//   - Exact control & turn markers: `<｜begin▁of▁sentence｜>`, `<｜end▁of▁sentence｜>`,
//     `<｜System｜>`, `<｜User｜>`, `<｜Assistant｜>`, `<think>`, `</think>`
//   - Multi-part message flattening joined with `\n\n` (not `\n`)
//   - `developer` role mapped to user turns; `tool` result messages merged into the preceding
//     user turn sorted by `tool_calls` order
//   - `thinking_mode` (`"thinking"` default vs `"chat"`), `reasoning_effort` (`"low"=50`,
//     `"high"=75` default, `"xhigh"/"max"=100`, or integer `[1, 100]` rendered at index 0 as
//     `Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n`)
//   - `drop_thinking` (default `true`: strips `<think>...</think>` from assistant turns prior to
//     the last user / mid-system turn)
//   - `encode_arguments_to_dsml()` emitting mandatory leading-space `<｜DSML｜ calls>`,
//     `<｜DSML｜ invoke name="...">`, `<｜DSML｜ parameter name="..." string="true|false">`
//   - `DeepSeekV41StreamParser` streaming SSE state machine splitting `<think>...</think>` into
//     `reasoning_content` and `<｜DSML｜ invoke>` into structured tool calls

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "spectral/runtime/bpe_tokenizer.hpp"
#include "spectral/runtime/opencode_dsml.hpp"

namespace spectral::runtime {

struct DsmlArgument {
    std::string name;
    std::string value;
    bool is_string = true;
};

struct DsmlToolCall {
    std::string id;
    std::string name;
    std::vector<DsmlArgument> arguments;
    // Optional raw JSON object string (used if `arguments` is empty)
    std::string raw_arguments_json;
};

struct V41ContentPart {
    std::string type = "text"; // "text" | "image" | "image_url"
    std::string text;
};

struct V41ChatMessage {
    std::string role; // "system" | "developer" | "user" | "assistant" | "tool"
    std::string content;
    std::vector<V41ContentPart> parts;
    std::string reasoning_content;
    std::vector<DsmlToolCall> tool_calls;
    std::string tool_call_id;
    std::string name; // tool name for role == "tool"
    bool is_updated_tools = false;
};

struct DeepSeekV41EncodeOptions {
    std::string thinking_mode       = "thinking"; // "thinking" (default) or "chat"
    std::string reasoning_effort    = "high";     // "low"=50, "high"=75, "xhigh"/"max"=100, or "1".."100"
    int         reasoning_effort_id = -1;         // Explicit integer override in [1, 100]; -1 uses string
    bool        drop_thinking       = true;       // Strip <think>...</think> prior to last user/mid-system turn
    bool        add_generation_prompt = true;
    bool        add_bos             = true;
};

class DeepSeekV41PromptEncoder {
public:
    static int resolve_reasoning_effort(const DeepSeekV41EncodeOptions& opts) noexcept {
        if (opts.reasoning_effort_id >= 1 && opts.reasoning_effort_id <= 100) {
            return opts.reasoning_effort_id;
        }
        std::string s = opts.reasoning_effort;
        for (char& c : s) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (s == "low") return 50;
        if (s == "high" || s.empty()) return 75;
        if (s == "xhigh" || s == "max") return 100;
        // Try parsing an integer string in [1, 100]
        bool all_digits = !s.empty();
        for (char c : s) {
            if (!std::isdigit(static_cast<unsigned char>(c))) { all_digits = false; break; }
        }
        if (all_digits) {
            int v = 0;
            for (char c : s) v = std::min(1000, v * 10 + (c - '0'));
            return std::clamp(v, 1, 100);
        }
        return 75;
    }

    static std::string reasoning_effort_prefix(int budget) {
        budget = std::clamp(budget, 1, 100);
        return "Reasoning Effort: " + std::to_string(budget) +
               " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    }

    // Flatten multi-part content joined strictly with "\n\n" (never "\n")
    static std::string flatten_message_content(const V41ChatMessage& msg) {
        if (msg.parts.empty()) return msg.content;
        std::string out;
        bool first = true;
        for (const auto& part : msg.parts) {
            std::string piece;
            if (part.type == "image" || part.type == "image_url") {
                piece = DeepSeekV41Tokens::kImageToken;
            } else {
                piece = part.text;
            }
            if (piece.empty()) continue;
            if (!first) out += "\n\n";
            out += piece;
            first = false;
        }
        return out;
    }

    // Strip all <think>...</think> blocks from historical assistant turns
    static std::string strip_thinking_blocks(const std::string& text) {
        std::string out;
        out.reserve(text.size());
        size_t pos = 0;
        while (pos < text.size()) {
            size_t open = text.find(DeepSeekV41Tokens::kThinkOpen, pos);
            if (open == std::string::npos) {
                out.append(text, pos, text.size() - pos);
                break;
            }
            out.append(text, pos, open - pos);
            size_t close = text.find(DeepSeekV41Tokens::kThinkClose, open + 7u);
            if (close == std::string::npos) {
                // Unclosed <think> block: strip to end
                break;
            }
            pos = close + 8u;
            // Consume a single newline immediately following </think> if present
            if (pos < text.size() && text[pos] == '\n') ++pos;
        }
        return out;
    }

    // Parse a flat JSON object string into typed DsmlArguments (distinguishing strings vs JSON scalars)
    static std::vector<DsmlArgument> parse_json_object_args(const std::string& json) {
        std::vector<DsmlArgument> args;
        size_t p = 0;
        auto skip_ws = [&]() {
            while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
        };
        skip_ws();
        if (p >= json.size() || json[p] != '{') return args;
        ++p;

        while (p < json.size()) {
            skip_ws();
            if (p >= json.size() || json[p] == '}') break;
            if (json[p] == ',') { ++p; continue; }
            if (json[p] != '"') break;

            std::string key;
            if (!read_json_string(json, p, key)) break;
            skip_ws();
            if (p >= json.size() || json[p] != ':') break;
            ++p;
            skip_ws();
            if (p >= json.size()) break;

            DsmlArgument arg;
            arg.name = std::move(key);
            if (json[p] == '"') {
                arg.is_string = true;
                if (!read_json_string(json, p, arg.value)) break;
            } else {
                arg.is_string = false;
                size_t start = p;
                if (json[p] == '{' || json[p] == '[') {
                    char open_c = json[p];
                    char close_c = (open_c == '{') ? '}' : ']';
                    int depth = 0;
                    bool in_s = false;
                    while (p < json.size()) {
                        char c = json[p++];
                        if (in_s) {
                            if (c == '\\' && p < json.size()) { ++p; continue; }
                            if (c == '"') in_s = false;
                        } else {
                            if (c == '"') in_s = true;
                            else if (c == open_c) ++depth;
                            else if (c == close_c && --depth == 0) break;
                        }
                    }
                    arg.value = json.substr(start, p - start);
                } else {
                    while (p < json.size() && json[p] != ',' && json[p] != '}' &&
                           !std::isspace(static_cast<unsigned char>(json[p]))) {
                        ++p;
                    }
                    arg.value = json.substr(start, p - start);
                }
            }
            args.push_back(std::move(arg));
        }
        return args;
    }

    // Encode a single tool call's arguments into mandatory leading-space DSML
    static std::string encode_arguments_to_dsml(const std::string& tool_name,
                                                const std::vector<DsmlArgument>& args) {
        std::ostringstream os;
        os << DeepSeekV41Tokens::kDsmlInvokeOpen << " name=\"" << escape_attr(tool_name) << "\">\n";
        for (const auto& a : args) {
            os << DeepSeekV41Tokens::kDsmlParamOpen
               << " name=\"" << escape_attr(a.name) << "\""
               << " string=\"" << (a.is_string ? "true" : "false") << "\">"
               << a.value
               << DeepSeekV41Tokens::kDsmlParamClose << "\n";
        }
        os << DeepSeekV41Tokens::kDsmlInvokeClose;
        return os.str();
    }

    // Encode a list of tool calls wrapped in mandatory leading-space `<｜DSML｜ calls>...</｜DSML｜ calls>`
    static std::string encode_arguments_to_dsml(const std::vector<DsmlToolCall>& calls) {
        if (calls.empty()) return "";
        std::ostringstream os;
        os << DeepSeekV41Tokens::kDsmlCallsOpen << "\n";
        for (size_t i = 0; i < calls.size(); ++i) {
            const auto& tc = calls[i];
            std::vector<DsmlArgument> args = tc.arguments;
            if (args.empty() && !tc.raw_arguments_json.empty()) {
                args = parse_json_object_args(tc.raw_arguments_json);
            }
            os << encode_arguments_to_dsml(tc.name, args) << "\n";
        }
        os << DeepSeekV41Tokens::kDsmlCallsClose;
        return os.str();
    }

    // Full DeepSeek-V4.1 prompt encoding (exact turn markers, developer->user, tool merging
    // sorted by tool_calls order, reasoning_effort at index 0, thinking_mode, drop_thinking)
    static std::string encode_messages(const std::vector<V41ChatMessage>& raw_messages,
                                       const DeepSeekV41EncodeOptions& opts = {}) {
        const bool is_thinking_mode = (opts.thinking_mode != "chat");

        // 1. Normalize messages:
        //    - Flatten multi-part content with "\n\n"
        //    - Map "developer" -> "user"
        //    - Merge consecutive "tool" messages into the preceding user turn (or a new user turn),
        //      sorted by the immediately preceding assistant turn's tool_calls order
        struct NormMsg {
            std::string role; // "system" | "user" | "assistant"
            std::string content;
            std::string reasoning_content;
            std::vector<DsmlToolCall> tool_calls;
            bool is_updated_tools = false;
        };

        std::vector<NormMsg> norm;
        norm.reserve(raw_messages.size());

        for (size_t i = 0; i < raw_messages.size(); ) {
            const auto& m = raw_messages[i];
            if (m.role == "tool") {
                // Collect contiguous tool result messages
                size_t j = i;
                while (j < raw_messages.size() && raw_messages[j].role == "tool") ++j;

                // Determine sort order from the most recent assistant message's tool_calls
                std::unordered_map<std::string, size_t> id_order;
                std::unordered_map<std::string, size_t> name_order;
                for (auto it = norm.rbegin(); it != norm.rend(); ++it) {
                    if (it->role == "assistant" && !it->tool_calls.empty()) {
                        for (size_t k = 0; k < it->tool_calls.size(); ++k) {
                            if (!it->tool_calls[k].id.empty()) {
                                id_order[it->tool_calls[k].id] = k;
                            }
                            if (!it->tool_calls[k].name.empty() && !name_order.count(it->tool_calls[k].name)) {
                                name_order[it->tool_calls[k].name] = k;
                            }
                        }
                        break;
                    }
                }

                std::vector<size_t> idxs;
                idxs.reserve(j - i);
                for (size_t k = i; k < j; ++k) idxs.push_back(k);

                std::stable_sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
                    auto rank_of = [&](size_t idx) -> size_t {
                        const auto& tm = raw_messages[idx];
                        if (!tm.tool_call_id.empty()) {
                            auto it = id_order.find(tm.tool_call_id);
                            if (it != id_order.end()) return it->second;
                        }
                        if (!tm.name.empty()) {
                            auto it = name_order.find(tm.name);
                            if (it != name_order.end()) return it->second;
                        }
                        return static_cast<size_t>(-1);
                    };
                    return rank_of(a) < rank_of(b);
                });

                std::string merged_tools;
                for (size_t k = 0; k < idxs.size(); ++k) {
                    const auto& tm = raw_messages[idxs[k]];
                    std::string body = flatten_message_content(tm);
                    std::string block;
                    if (!tm.name.empty()) {
                        block = "<tool_response name=\"" + escape_attr(tm.name) + "\">" + body + "</tool_response>";
                    } else {
                        block = "<tool_response>" + body + "</tool_response>";
                    }
                    if (!merged_tools.empty()) merged_tools += "\n\n";
                    merged_tools += block;
                }

                // Merge into preceding user turn if present, otherwise create a user turn
                if (!norm.empty() && norm.back().role == "user") {
                    if (!norm.back().content.empty() && !merged_tools.empty()) {
                        norm.back().content += "\n\n";
                    }
                    norm.back().content += merged_tools;
                } else {
                    NormMsg um;
                    um.role = "user";
                    um.content = std::move(merged_tools);
                    norm.push_back(std::move(um));
                }
                i = j;
                continue;
            }

            NormMsg nm;
            nm.role = (m.role == "developer") ? "user" : m.role;
            nm.content = flatten_message_content(m);
            nm.reasoning_content = m.reasoning_content;
            nm.tool_calls = m.tool_calls;
            nm.is_updated_tools = m.is_updated_tools;

            // Merge consecutive user turns (e.g. developer + user) with "\n\n"
            if (nm.role == "user" && !norm.empty() && norm.back().role == "user") {
                if (!norm.back().content.empty() && !nm.content.empty()) {
                    norm.back().content += "\n\n";
                }
                norm.back().content += nm.content;
            } else {
                norm.push_back(std::move(nm));
            }
            ++i;
        }

        // 2. Find last user or mid-conversation system turn index for `drop_thinking`
        int last_user_or_mid_sys_idx = -1;
        for (int i = 0; i < static_cast<int>(norm.size()); ++i) {
            if (norm[static_cast<size_t>(i)].role == "user" ||
                (norm[static_cast<size_t>(i)].role == "system" && i > 0)) {
                last_user_or_mid_sys_idx = i;
            }
        }

        // 3. Render prompt with exact DeepSeek-V4.1 markers
        std::ostringstream os;
        if (opts.add_bos) {
            os << DeepSeekV41Tokens::kBosToken;
        }

        const std::string effort_hdr = is_thinking_mode
            ? reasoning_effort_prefix(resolve_reasoning_effort(opts))
            : "";

        bool effort_emitted = false;
        for (size_t i = 0; i < norm.size(); ++i) {
            const auto& m = norm[i];
            if (m.role == "system") {
                os << DeepSeekV41Tokens::kSystemToken;
                if (i == 0 && !effort_emitted && !effort_hdr.empty()) {
                    os << effort_hdr;
                    effort_emitted = true;
                }
                os << m.content;
            } else if (m.role == "user") {
                if (i == 0 && !effort_emitted && !effort_hdr.empty()) {
                    os << DeepSeekV41Tokens::kSystemToken << effort_hdr;
                    effort_emitted = true;
                }
                os << DeepSeekV41Tokens::kUserToken << m.content;
            } else if (m.role == "assistant") {
                if (i == 0 && !effort_emitted && !effort_hdr.empty()) {
                    os << DeepSeekV41Tokens::kSystemToken << effort_hdr;
                    effort_emitted = true;
                }
                os << DeepSeekV41Tokens::kAssistantToken;
                const bool should_drop = opts.drop_thinking &&
                                         (static_cast<int>(i) < last_user_or_mid_sys_idx);
                if (!should_drop && !m.reasoning_content.empty()) {
                    os << DeepSeekV41Tokens::kThinkOpen << m.reasoning_content
                       << DeepSeekV41Tokens::kThinkClose;
                }
                std::string body = should_drop ? strip_thinking_blocks(m.content) : m.content;
                os << body;
                if (!m.tool_calls.empty()) {
                    if (!body.empty() && body.back() != '\n') os << "\n";
                    os << encode_arguments_to_dsml(m.tool_calls);
                }
                os << DeepSeekV41Tokens::kEosToken;
            }
        }

        // If message list was empty and thinking mode is active, still emit effort header at index 0
        if (!effort_emitted && !effort_hdr.empty()) {
            os << DeepSeekV41Tokens::kSystemToken << effort_hdr;
        }

        if (opts.add_generation_prompt) {
            os << DeepSeekV41Tokens::kAssistantToken;
            if (is_thinking_mode) {
                os << DeepSeekV41Tokens::kThinkOpen << "\n";
            } else {
                os << DeepSeekV41Tokens::kThinkOpen << DeepSeekV41Tokens::kThinkClose;
            }
        }

        return os.str();
    }

    // Convenience: encode messages directly to token IDs using BpeTokenizer
    static std::vector<uint32_t> encode_to_tokens(const BpeTokenizer& tokenizer,
                                                  const std::vector<V41ChatMessage>& messages,
                                                  const DeepSeekV41EncodeOptions& opts = {}) {
        const std::string rendered = encode_messages(messages, opts);
        return tokenizer.encode(rendered, /*add_bos=*/false);
    }

private:
    static std::string escape_attr(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        for (char c : s) {
            if (c == '"') out += "&quot;";
            else out.push_back(c);
        }
        return out;
    }

    static bool read_json_string(const std::string& s, size_t& p, std::string& out) {
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\' && p < s.size()) {
                char e = s[p++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    default:   out.push_back(e);    break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
};

// ============================================================================
// DeepSeekV41StreamParser: Streaming SSE state machine helper splitting
// `<think>...</think>` into `reasoning_content` and `<｜DSML｜ invoke>` blocks
// into structured OpenAI tool calls (preserving `string="false"` JSON scalars).
// ============================================================================
struct V41StreamChunk {
    std::string content;
    std::string reasoning_content;
    std::vector<StreamDeltaEvent> tool_events;

    bool empty() const noexcept {
        return content.empty() && reasoning_content.empty() && tool_events.empty();
    }
};

class DeepSeekV41StreamParser {
public:
    V41StreamChunk feed(const std::string& token_chunk) {
        V41StreamChunk chunk;
        auto events = inner_.feed(token_chunk);
        route_events(events, chunk);
        return chunk;
    }

    V41StreamChunk flush() {
        V41StreamChunk chunk;
        auto events = inner_.flush();
        route_events(events, chunk);
        return chunk;
    }

    const std::string& accumulated_content() const noexcept { return acc_content_; }
    const std::string& accumulated_reasoning() const noexcept { return acc_reasoning_; }
    const std::vector<ParsedToolCall>& completed_tool_calls() const noexcept { return completed_calls_; }

    void reset() {
        inner_.reset();
        acc_content_.clear();
        acc_reasoning_.clear();
        cur_args_json_.clear();
        completed_calls_.clear();
    }

private:
    void route_events(const std::vector<StreamDeltaEvent>& events, V41StreamChunk& chunk) {
        for (const auto& ev : events) {
            switch (ev.kind) {
                case StreamDeltaEvent::Kind::TEXT:
                    chunk.content += ev.payload;
                    acc_content_ += ev.payload;
                    break;
                case StreamDeltaEvent::Kind::REASONING:
                    chunk.reasoning_content += ev.payload;
                    acc_reasoning_ += ev.payload;
                    break;
                case StreamDeltaEvent::Kind::TOOL_CALL_START:
                    cur_call_ = ParsedToolCall{};
                    cur_call_.id = ev.tool_id;
                    cur_call_.name = ev.tool_name;
                    cur_args_json_ = "{";
                    chunk.tool_events.push_back(ev);
                    break;
                case StreamDeltaEvent::Kind::TOOL_CALL_ARGS:
                    cur_args_json_ += ev.payload;
                    chunk.tool_events.push_back(ev);
                    break;
                case StreamDeltaEvent::Kind::TOOL_CALL_END: {
                    cur_args_json_ += "}";
                    auto parsed_args = DeepSeekV41PromptEncoder::parse_json_object_args(cur_args_json_);
                    for (auto& a : parsed_args) {
                        cur_call_.params.emplace_back(std::move(a.name), std::move(a.value));
                        cur_call_.param_is_string.push_back(a.is_string);
                    }
                    completed_calls_.push_back(std::move(cur_call_));
                    cur_args_json_.clear();
                    chunk.tool_events.push_back(ev);
                    break;
                }
            }
        }
    }

    IncrementalDsmlStreamParser inner_;
    std::string acc_content_;
    std::string acc_reasoning_;
    std::string cur_args_json_;
    ParsedToolCall cur_call_;
    std::vector<ParsedToolCall> completed_calls_;
};

} // namespace spectral::runtime
