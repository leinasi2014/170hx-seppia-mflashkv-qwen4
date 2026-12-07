// Adapted from ggml-org/llama.cpp (MIT, commit 845648f8) and ashhart/TensorFold (Apache-2.0, commit 2aa23fad).

#include "serve/anthropic.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

constexpr std::string_view k_billing_prefix = "x-anthropic-billing-header:";
constexpr std::string_view k_cch_key = "cch=";

bool is_ascii_hex(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

const Json* find_non_null(const Json& obj, const char* key) {
    const auto it = obj.find(key);
    return it == obj.end() || it->is_null() ? nullptr : &*it;
}

const std::string& require_string(const Json& obj, const char* key, const char* param,
                                  bool allow_empty) {
    const Json* v = find_non_null(obj, key);
    if (!v || !v->is_string() || (!allow_empty && v->get_ref<const std::string&>().empty())) {
        throw BadRequest(std::string("'") + key + "' must be a " +
                             (allow_empty ? "string" : "non-empty string"),
                         param);
    }
    return v->get_ref<const std::string&>();
}

int64_t require_positive_int(const Json& v, const char* key, const char* param) {
    if (v.is_boolean() || !v.is_number() ||
        (v.is_number_float() && std::trunc(v.get<double>()) != v.get<double>())) {
        throw BadRequest(std::string("'") + key + "' must be a positive integer", param);
    }
    int64_t n = 0;
    if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        if (u == 0 || u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            throw BadRequest(std::string("'") + key + "' must be a positive integer", param);
        }
        n = static_cast<int64_t>(u);
    } else if (v.is_number_integer()) {
        n = v.get<int64_t>();
    } else {
        const double d = v.get<double>();
        if (!std::isfinite(d) || d <= 0.0 || d >= 9.2233720368547758e18) {
            throw BadRequest(std::string("'") + key + "' must be a positive integer", param);
        }
        n = static_cast<int64_t>(d);
    }
    if (n <= 0) throw BadRequest(std::string("'") + key + "' must be a positive integer", param);
    return n;
}

Json convert_anthropic_image(const Json& block) {
    const Json* src = find_non_null(block, "source");
    if (!src || !src->is_object()) {
        throw BadRequest("image.source must be an object", "messages");
    }
    const std::string& stype = require_string(*src, "type", "messages", false);
    std::string url;
    if (stype == "base64") {
        const std::string& media = require_string(*src, "media_type", "messages", false);
        if (media != "image/jpeg" && media != "image/png" && media != "image/gif" &&
            media != "image/webp") {
            throw BadRequest("unsupported image media_type '" + media + "'", "messages");
        }
        const std::string& data = require_string(*src, "data", "messages", false);
        url.reserve(5 + media.size() + 8 + data.size());
        url.append("data:").append(media).append(";base64,").append(data);
    } else if (stype == "url") {
        url = require_string(*src, "url", "messages", false);
    } else {
        throw BadRequest("image.source.type must be 'base64' or 'url'", "messages");
    }
    return Json{{"type", "image_url"}, {"image_url", {{"url", std::move(url)}}}};
}

Json convert_tool_result(const Json& block) {
    const std::string& tool_use_id = require_string(block, "tool_use_id", "messages", false);
    const bool is_error = block.contains("is_error") && truthy(block["is_error"]);
    const Json* content = find_non_null(block, "content");

    std::string text;
    Json parts = Json::array();
    bool has_image = false;

    if (!content) {
        text.clear();
    } else if (content->is_string()) {
        text = content->get<std::string>();
    } else if (content->is_array()) {
        bool first_text = true;
        for (const Json& p : *content) {
            if (!p.is_object()) {
                throw BadRequest("tool_result content parts must be objects", "messages");
            }
            const std::string& ptype = require_string(p, "type", "messages", false);
            if (ptype == "text") {
                const std::string& t = require_string(p, "text", "messages", true);
                if (!first_text) text.push_back('\n');
                text.append(t);
                first_text = false;
                parts.push_back(Json{{"type", "text"}, {"text", t}});
            } else if (ptype == "image") {
                parts.push_back(convert_anthropic_image(p));
                has_image = true;
            } else {
                throw BadRequest("unsupported tool_result content type '" + ptype + "'", "messages");
            }
        }
    } else {
        throw BadRequest("tool_result.content must be a string or an array of blocks", "messages");
    }

    if (is_error) {
        text.insert(0, "Tool error: ");
        if (has_image) {
            parts.insert(parts.begin(), Json{{"type", "text"}, {"text", "Tool error: "}});
        }
    }

    return Json{
        {"role", "tool"},
        {"tool_call_id", tool_use_id},
        {"content", has_image ? std::move(parts) : Json(std::move(text))},
    };
}

std::string map_stop_reason(const std::optional<std::string>& finish_reason,
                            const std::optional<std::string>& stop_sequence) {
    if (stop_sequence.has_value()) return "stop_sequence";
    if (finish_reason.has_value()) {
        if (*finish_reason == "tool_calls") return "tool_use";
        if (*finish_reason == "length") return "max_tokens";
    }
    return "end_turn";
}

Json anthropic_usage_json(int prompt_tokens, int completion_tokens, int cached_tokens) {
    const int cached = std::clamp(cached_tokens, 0, std::max(0, prompt_tokens));
    const int uncached = std::max(0, prompt_tokens - cached);
    return Json{
        {"input_tokens", uncached},
        {"output_tokens", completion_tokens},
        {"cache_creation_input_tokens", 0},
        {"cache_read_input_tokens", cached},
    };
}

}  // namespace

void normalize_anthropic_billing_header(std::string& system_text) {
    if (!system_text.starts_with(k_billing_prefix)) return;
    const std::size_t nl = system_text.find('\n');
    const std::size_t line_end = nl == std::string::npos ? system_text.size() : nl;
    std::size_t pos = k_billing_prefix.size();
    while (pos < line_end) {
        const std::size_t idx = system_text.find(k_cch_key, pos);
        if (idx == std::string::npos || idx >= line_end) return;
        const bool delim_ok = idx == k_billing_prefix.size() || system_text[idx - 1] == ';' ||
                              system_text[idx - 1] == ' ' || system_text[idx - 1] == '\t' ||
                              system_text[idx - 1] == '\r';
        if (!delim_ok) {
            pos = idx + k_cch_key.size();
            continue;
        }
        const std::size_t val_start = idx + k_cch_key.size();
        const std::size_t semi = system_text.find(';', val_start);
        if (semi == std::string::npos || semi >= line_end || semi <= val_start) return;
        for (std::size_t i = val_start; i < semi; ++i) {
            if (!is_ascii_hex(system_text[i])) return;
        }
        system_text.replace(val_start, semi - val_start, "fffff");
        return;
    }
}

Json convert_anthropic_to_oai(const Json& body, bool count_only) {
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");

    Json oai = Json::object();
    Json oai_messages = Json::array();

    if (const Json* sys = find_non_null(body, "system")) {
        std::string sys_text;
        if (sys->is_string()) {
            sys_text = sys->get<std::string>();
            normalize_anthropic_billing_header(sys_text);
        } else if (sys->is_array()) {
            for (std::size_t i = 0; i < sys->size(); ++i) {
                const Json& block = (*sys)[i];
                if (!block.is_object() || require_string(block, "type", "system", false) != "text") {
                    throw BadRequest("system accepts text blocks only", "system");
                }
                std::string t = require_string(block, "text", "system", true);
                normalize_anthropic_billing_header(t);
                if (i > 0) sys_text.append("\n\n");
                sys_text.append(t);
            }
        } else {
            throw BadRequest("'system' must be a string or an array of text blocks", "system");
        }
        oai_messages.push_back(Json{{"role", "system"}, {"content", std::move(sys_text)}});
    }

    const Json* messages = find_non_null(body, "messages");
    if (!messages || !messages->is_array() || messages->empty()) {
        throw BadRequest("'messages' must be a non-empty array", "messages");
    }

    for (const Json& msg : *messages) {
        if (!msg.is_object()) throw BadRequest("each message must be an object", "messages");
        const std::string& role = require_string(msg, "role", "messages", false);
        if (role != "user" && role != "assistant" && role != "system") {
            throw BadRequest("message role must be 'user', 'assistant', or 'system'", "messages");
        }
        const Json* content = find_non_null(msg, "content");
        if (!content) {
            oai_messages.push_back(Json{{"role", role}, {"content", ""}});
            continue;
        }
        if (content->is_string()) {
            oai_messages.push_back(Json{{"role", role}, {"content", *content}});
            continue;
        }
        if (!content->is_array()) {
            throw BadRequest("message content must be a string or an array of blocks", "messages");
        }

        const bool is_user = role == "user";
        const bool is_assistant = role == "assistant";
        std::string text_joined;
        Json content_parts = Json::array();
        bool has_image = false;
        Json tool_calls = Json::array();
        Json tool_results = Json::array();
        std::string reasoning;
        bool has_thinking = false;
        bool saw_redacted = false;

        for (const Json& block : *content) {
            if (!block.is_object()) {
                throw BadRequest("content blocks must be objects", "messages");
            }
            const std::string& btype = require_string(block, "type", "messages", false);
            if (btype == "text") {
                const std::string& t = require_string(block, "text", "messages", true);
                text_joined.append(t);
                content_parts.push_back(Json{{"type", "text"}, {"text", t}});
            } else if (btype == "image" && is_user) {
                content_parts.push_back(convert_anthropic_image(block));
                has_image = true;
            } else if (btype == "thinking" && is_assistant) {
                reasoning.append(require_string(block, "thinking", "messages", true));
                has_thinking = true;
            } else if (btype == "redacted_thinking" && is_assistant) {
                saw_redacted = true;
            } else if (btype == "tool_use" && is_assistant) {
                const std::string& id = require_string(block, "id", "messages", false);
                const std::string& name = require_string(block, "name", "messages", false);
                const Json* input = find_non_null(block, "input");
                Json args_obj = Json::object();
                if (input) {
                    if (!input->is_object()) {
                        throw BadRequest("tool_use.input must be an object", "messages");
                    }
                    args_obj = *input;
                }
                tool_calls.push_back(Json{
                    {"id", id},
                    {"type", "function"},
                    {"function", {{"name", name}, {"arguments", dump(args_obj)}}},
                });
            } else if (btype == "tool_result" && is_user) {
                tool_results.push_back(convert_tool_result(block));
            } else {
                throw BadRequest("unsupported " + role + " content block type '" + btype + "'",
                                 "messages");
            }
        }

        for (Json& tr : tool_results) oai_messages.push_back(std::move(tr));

        if (!content_parts.empty() || !tool_calls.empty() || has_thinking || saw_redacted ||
            content->empty()) {
            Json out_msg = Json::object();
            out_msg["role"] = role;
            if (has_image) {
                out_msg["content"] = std::move(content_parts);
            } else {
                out_msg["content"] = std::move(text_joined);
            }
            if (!tool_calls.empty()) out_msg["tool_calls"] = std::move(tool_calls);
            if (has_thinking) out_msg["reasoning_content"] = std::move(reasoning);
            oai_messages.push_back(std::move(out_msg));
        }
    }
    oai["messages"] = std::move(oai_messages);

    if (const Json* tools = find_non_null(body, "tools")) {
        if (!tools->is_array()) throw BadRequest("'tools' must be an array", "tools");
        Json oai_tools = Json::array();
        for (const Json& tool : *tools) {
            if (!tool.is_object()) throw BadRequest("each tool must be an object", "tools");
            if (const Json* ttype = find_non_null(tool, "type")) {
                if (!ttype->is_string() || *ttype != "custom") {
                    throw BadRequest("only custom function tools are supported", "tools");
                }
            }
            const std::string& name = require_string(tool, "name", "tools", false);
            const Json* schema = find_non_null(tool, "input_schema");
            if (!schema || !schema->is_object()) {
                throw BadRequest("tool.input_schema must be an object", "tools");
            }
            Json fn = Json::object();
            fn["name"] = name;
            if (const Json* desc = find_non_null(tool, "description")) {
                if (!desc->is_string()) {
                    throw BadRequest("tool.description must be a string", "tools");
                }
                fn["description"] = *desc;
            }
            fn["parameters"] = *schema;
            oai_tools.push_back(Json{{"type", "function"}, {"function", std::move(fn)}});
        }
        if (!oai_tools.empty()) oai["tools"] = std::move(oai_tools);
    }

    if (const Json* tc = find_non_null(body, "tool_choice")) {
        if (!tc->is_object()) throw BadRequest("'tool_choice' must be an object", "tool_choice");
        const std::string& kind = require_string(*tc, "type", "tool_choice", false);
        if (kind == "auto" || kind == "none") {
            oai["tool_choice"] = kind;
        } else if (kind == "any") {
            oai["tool_choice"] = "required";
        } else if (kind == "tool") {
            const std::string& name = require_string(*tc, "name", "tool_choice", false);
            oai["tool_choice"] = Json{{"type", "function"}, {"function", {{"name", name}}}};
        } else {
            throw BadRequest("tool_choice.type must be 'auto', 'none', 'any', or 'tool'",
                             "tool_choice");
        }
        if (const Json* d = find_non_null(*tc, "disable_parallel_tool_use")) {
            if (!d->is_boolean()) {
                throw BadRequest("tool_choice.disable_parallel_tool_use must be a boolean",
                                 "tool_choice");
            }
        }
    }

    if (const Json* stops = find_non_null(body, "stop_sequences")) {
        if (!stops->is_array()) {
            throw BadRequest("'stop_sequences' must be an array of non-empty strings",
                             "stop_sequences");
        }
        for (const Json& s : *stops) {
            if (!s.is_string() || s.get_ref<const std::string&>().empty()) {
                throw BadRequest("'stop_sequences' must be an array of non-empty strings",
                                 "stop_sequences");
            }
        }
        oai["stop"] = *stops;
    }

    int64_t max_tokens_val = 0;
    if (!count_only) {
        const Json* mt = find_non_null(body, "max_tokens");
        if (!mt) throw BadRequest("'max_tokens' is required", "max_tokens");
        max_tokens_val = require_positive_int(*mt, "max_tokens", "max_tokens");
        oai["max_tokens"] = max_tokens_val;
    }

    if (const Json* oc = find_non_null(body, "output_config")) {
        if (!oc->is_object()) {
            throw BadRequest("'output_config' must be an object", "output_config");
        }
        if (const Json* eff = find_non_null(*oc, "effort")) {
            (void)text::normalize_effort(*eff);
            oai["reasoning_effort"] = *eff;
        }
    }

    if (const Json* thinking = find_non_null(body, "thinking")) {
        if (!thinking->is_object()) {
            throw BadRequest("'thinking' must be an object", "thinking");
        }
        const std::string& kind = require_string(*thinking, "type", "thinking", false);
        if (kind == "enabled") {
            if (const Json* budget = find_non_null(*thinking, "budget_tokens")) {
                const int64_t b = require_positive_int(*budget, "budget_tokens", "thinking");
                if (!count_only && b >= max_tokens_val) {
                    throw BadRequest("thinking.budget_tokens must be less than max_tokens",
                                     "thinking");
                }
            }
            oai["enable_thinking"] = true;
        } else if (kind == "adaptive") {
            oai["enable_thinking"] = true;
        } else if (kind == "disabled") {
            oai["enable_thinking"] = false;
            oai.erase("reasoning_effort");
        } else {
            throw BadRequest("thinking.type must be 'enabled', 'disabled', or 'adaptive'",
                             "thinking");
        }
    }

    for (const char* key : {"temperature", "top_p", "top_k", "min_p", "seed", "stream",
                            "chat_template_kwargs"}) {
        if (const auto it = body.find(key); it != body.end() && !it->is_null()) {
            oai[key] = *it;
        }
    }
    if (const Json* extra = find_non_null(body, "extra_params")) {
        if (!extra->is_object()) {
            throw BadRequest("'extra_params' must be an object", "extra_params");
        }
        for (const auto& [k, v] : extra->items()) oai[k] = v;
    }

    return oai;
}

Json anthropic_error_body(int status, std::string_view message) {
    const char* kind = status == 400 || status == 411 ? "invalid_request_error"
                       : status == 404                ? "not_found_error"
                       : status == 503                ? "overloaded_error"
                                                      : "api_error";
    return Json{
        {"type", "error"},
        {"error", {{"type", kind}, {"message", message}}},
    };
}

Json anthropic_message_json(std::string_view id, std::string_view model_id,
                            const text::Completion& result, int prompt_tokens,
                            int completion_tokens, int cached_tokens) {
    Json content = Json::array();
    if (!result.reasoning_content.empty()) {
        content.push_back(Json{
            {"type", "thinking"},
            {"thinking", result.reasoning_content},
            {"signature", ""},
        });
    }
    if (!result.content.empty()) {
        content.push_back(Json{{"type", "text"}, {"text", result.content}});
    }
    for (const text::ToolCall& tc : result.tool_calls) {
        Json input = Json::object();
        try {
            Json parsed = Json::parse(tc.arguments);
            if (parsed.is_object()) input = std::move(parsed);
        } catch (const Json::parse_error&) {
        }
        content.push_back(Json{
            {"type", "tool_use"},
            {"id", tc.id},
            {"name", tc.name},
            {"input", std::move(input)},
        });
    }
    const std::string stop_reason = map_stop_reason(result.finish_reason, result.stop_sequence);
    return Json{
        {"id", id},
        {"type", "message"},
        {"role", "assistant"},
        {"model", model_id},
        {"content", std::move(content)},
        {"stop_reason", stop_reason},
        {"stop_sequence", result.stop_sequence.has_value() ? Json(*result.stop_sequence) : Json()},
        {"usage", anthropic_usage_json(prompt_tokens, completion_tokens, cached_tokens)},
    };
}

std::string anthropic_sse_frame(std::string_view event_name, const Json& payload) {
    const std::string data = dump(payload);
    std::string out;
    out.reserve(event_name.size() + data.size() + 18);
    out.append("event: ").append(event_name).append("\ndata: ").append(data).append("\n\n");
    return out;
}

std::string anthropic_ping_frame() {
    return "event: ping\ndata: {\"type\":\"ping\"}\n\n";
}

AnthropicStreamWriter::AnthropicStreamWriter(std::string id, std::string model_id, EmitFn emit)
    : id_(std::move(id)), model_id_(std::move(model_id)), emit_(std::move(emit)) {}

void AnthropicStreamWriter::send(std::string_view event_name, const Json& payload) {
    emit_(anthropic_sse_frame(event_name, payload));
}

void AnthropicStreamWriter::start(int prompt_tokens) {
    send("message_start",
         Json{{"type", "message_start"},
              {"message",
               {{"id", id_},
                {"type", "message"},
                {"role", "assistant"},
                {"model", model_id_},
                {"content", Json::array()},
                {"stop_reason", nullptr},
                {"stop_sequence", nullptr},
                {"usage", anthropic_usage_json(prompt_tokens, 0, 0)}}}});
}

void AnthropicStreamWriter::close_block() {
    if (kind_ == BlockKind::none) return;
    if (kind_ == BlockKind::thinking) {
        send("content_block_delta",
             Json{{"type", "content_block_delta"},
                  {"index", block_index_},
                  {"delta", {{"type", "signature_delta"}, {"signature", ""}}}});
    }
    send("content_block_stop", Json{{"type", "content_block_stop"}, {"index", block_index_}});
    kind_ = BlockKind::none;
    active_tool_index_ = -1;
}

void AnthropicStreamWriter::on_delta(const text::Delta& delta) {
    if (finished_) return;
    if (!delta.reasoning_content.empty()) {
        if (kind_ != BlockKind::thinking) {
            close_block();
            ++block_index_;
            kind_ = BlockKind::thinking;
            send("content_block_start",
                 Json{{"type", "content_block_start"},
                      {"index", block_index_},
                      {"content_block", {{"type", "thinking"}, {"thinking", ""}}}});
        }
        send("content_block_delta",
             Json{{"type", "content_block_delta"},
                  {"index", block_index_},
                  {"delta", {{"type", "thinking_delta"}, {"thinking", delta.reasoning_content}}}});
    }
    if (!delta.content.empty()) {
        if (kind_ != BlockKind::text) {
            close_block();
            ++block_index_;
            kind_ = BlockKind::text;
            send("content_block_start",
                 Json{{"type", "content_block_start"},
                      {"index", block_index_},
                      {"content_block", {{"type", "text"}, {"text", ""}}}});
        }
        send("content_block_delta",
             Json{{"type", "content_block_delta"},
                  {"index", block_index_},
                  {"delta", {{"type", "text_delta"}, {"text", delta.content}}}});
    }
    if (delta.tool_call.has_value()) {
        const text::ToolCallDelta& tc = *delta.tool_call;
        if (kind_ != BlockKind::tool_use || tc.index != active_tool_index_ || tc.id.has_value()) {
            close_block();
            ++block_index_;
            kind_ = BlockKind::tool_use;
            active_tool_index_ = tc.index;
            send("content_block_start",
                 Json{{"type", "content_block_start"},
                      {"index", block_index_},
                      {"content_block",
                       {{"type", "tool_use"},
                        {"id", tc.id.value_or("")},
                        {"name", tc.name.value_or("")},
                        {"input", Json::object()}}}});
        }
        if (!tc.arguments.empty()) {
            send("content_block_delta",
                 Json{{"type", "content_block_delta"},
                      {"index", block_index_},
                      {"delta", {{"type", "input_json_delta"}, {"partial_json", tc.arguments}}}});
        }
    }
}

void AnthropicStreamWriter::finish(const std::optional<std::string>& finish_reason,
                                   const std::optional<std::string>& stop_sequence,
                                   int prompt_tokens, int completion_tokens, int cached_tokens) {
    if (finished_) return;
    close_block();
    const std::string stop_reason = map_stop_reason(finish_reason, stop_sequence);
    send("message_delta",
         Json{{"type", "message_delta"},
              {"delta",
               {{"stop_reason", stop_reason},
                {"stop_sequence", stop_sequence.has_value() ? Json(*stop_sequence) : Json()}}},
              {"usage", anthropic_usage_json(prompt_tokens, completion_tokens, cached_tokens)}});
    send("message_stop", Json{{"type", "message_stop"}});
    finished_ = true;
}

void AnthropicStreamWriter::fail(int status, std::string_view message) {
    if (finished_) return;
    close_block();
    send("error", anthropic_error_body(status, message));
    finished_ = true;
}

}  // namespace seppia::serve
