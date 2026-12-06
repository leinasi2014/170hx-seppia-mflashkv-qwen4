#include "text/chat.h"

#include "core/host/gguf.h"
#include "core/host/os.h"
#include "text/jinja.h"
#include "text/pyjson.h"
#include "text/unicode.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <unordered_map>
#include <unordered_set>

namespace seppia::text {

using Json = nlohmann::ordered_json;
namespace uni = unicode;

namespace detail {

struct RenderCache {
  struct Entry {
    std::string text;
    std::vector<int32_t> ids;
    std::vector<TokenBoundary> boundaries;
  };
  static constexpr std::size_t k_entries = 4;
  std::mutex mu;
  std::deque<std::shared_ptr<const Entry>> entries;
};

struct FormatData {
  Tokenizer tokenizer;
  JinjaTemplate chat_template;
  int32_t message_model = -1;
  int32_t message_user = -1;
  int32_t message_system = -1;
  int32_t message_tool = -1;
  int32_t content_text = -1;
  int32_t end_message = -1;
  int32_t end_sampling = -1;
  int32_t endoftext = -1;
  bool is_chatml = false;
  bool has_template = false;
  bool is_qwen4_effort = false;
  int32_t im_start = -1;
  int32_t im_end = -1;
  int32_t think_start = -1;
  int32_t think_end = -1;
  int32_t tool_call_start = -1;
  int32_t tool_call_end = -1;
  std::unordered_set<int32_t> stop_ids;
  std::unordered_map<int32_t, int> content_kind;
  std::unique_ptr<RenderCache> cache = std::make_unique<RenderCache>();
};

}  // namespace detail

namespace {

constexpr std::string_view k_replacement = "\xEF\xBF\xBD";
constexpr std::string_view k_think_open = "<think>";
constexpr std::string_view k_think_close = "</think>";
constexpr std::string_view k_tool_call_open = "<tool_call>";
constexpr std::string_view k_tool_call_close = "</tool_call>";
constexpr std::string_view k_fn_open = "<function=";
constexpr std::string_view k_fn_close = "</function>";
constexpr std::string_view k_param_open = "<parameter=";
constexpr std::string_view k_param_close = "</parameter>";
constexpr std::size_t k_max_pending_utf8_bytes = 64;
constexpr std::size_t k_max_header_tokens = 1024;
constexpr std::size_t k_max_xml_tool_bytes = std::size_t{512} << 10;
constexpr std::size_t k_prefix_block_bytes = 4096;

int32_t require_id(const Tokenizer& tok, std::string_view name) {
  const auto id = tok.token_id(name);
  if (!id) throw std::invalid_argument("tokenizer lacks " + std::string(name));
  return *id;
}

const Json* get_field(const Json& object, const char* key) {
  if (!object.is_object()) return nullptr;
  const auto it = object.find(key);
  return it == object.end() ? nullptr : &*it;
}

bool is_none(const Json* v) noexcept { return v == nullptr || v->is_null(); }

Json normalize_tool_call(const Json& tc) {
  const Json* function = get_field(tc, "function");
  if (!tc.is_object() || function == nullptr || !function->is_object()) {
    throw ChatError("tool_calls entries must be objects with a 'function' object");
  }
  const Json* name = get_field(*function, "name");
  if (name == nullptr || !name->is_string()) throw ChatError("tool call function name must be a string");
  const std::string& fname = name->get_ref<const std::string&>();
  const Json* arguments = get_field(*function, "arguments");
  Json args;
  if (is_none(arguments) || (arguments->is_string() && arguments->get_ref<const std::string&>().empty())) {
    args = Json::object();
  } else if (arguments->is_string()) {
    try {
      args = py::json_loads(arguments->get_ref<const std::string&>());
    } catch (const py::JsonDecodeError& e) {
      throw ChatError("tool call arguments for " + py::str_repr(fname) + " are not valid JSON: " + e.what());
    }
  } else {
    args = *arguments;
  }
  if (!args.is_object()) throw ChatError("tool call arguments for " + py::str_repr(fname) + " must be a JSON object");

  Json fn = Json::object();
  bool wrote_args = false;
  for (const auto& [k, v] : function->items()) {
    if (k == "arguments") {
      fn[k] = std::move(args);
      wrote_args = true;
    } else {
      fn[k] = v;
    }
  }
  if (!wrote_args) fn["arguments"] = std::move(args);

  Json out = Json::object();
  for (const auto& [k, v] : tc.items()) {
    if (k == "function") {
      out[k] = std::move(fn);
    } else {
      out[k] = v;
    }
  }
  return out;
}

void validate_content(const Json* content) {
  if (is_none(content)) return;
  if (content->is_array()) {
    for (const Json& part : *content) {
      if (part.is_object()) {
        const Json* type = get_field(part, "type");
        if (!is_none(type) && !(*type == "text" || *type == "input_text" || *type == "image_url" ||
                                *type == "input_image" || *type == "image")) {
          throw ChatError("unsupported content part type " + py::repr(*type) + " (text and images only)");
        }
      } else if (!part.is_string()) {
        throw ChatError("content parts must be strings or objects");
      }
    }
  } else if (!content->is_string()) {
    throw ChatError("message content must be a string, a list of parts, or null");
  }
}

Json normalize_messages_impl(const Json& messages, bool for_template) {
  if (!messages.is_array() || messages.empty()) throw ChatError("'messages' must be a non-empty list");
  Json out = Json::array();
  for (const Json& message : messages) {
    const Json* role_field = get_field(message, "role");
    if (!message.is_object() || role_field == nullptr || !role_field->is_string()) {
      throw ChatError("each message must be an object with a string 'role'");
    }
    const std::string& raw_role = role_field->get_ref<const std::string&>();
    const std::string_view role = raw_role == "developer" ? std::string_view("system") : std::string_view(raw_role);
    if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
      throw ChatError("unsupported message role " + py::str_repr(role));
    }
    validate_content(get_field(message, "content"));

    const bool is_assistant = role == "assistant";
    const Json* rc = get_field(message, "reasoning_content");
    const Json* reasoning = get_field(message, "reasoning");
    const Json* thinking = get_field(message, "thinking");
    const bool promote_reasoning =
        is_assistant && !(rc != nullptr && py::truthy(*rc)) && reasoning != nullptr && reasoning->is_string();

    const Json* effective_rc = promote_reasoning ? reasoning : (rc != nullptr && !rc->is_null() ? rc : nullptr);
    const Json* alias_reasoning = nullptr;
    bool prepend_thinking = false;
    if (for_template) {
      if (effective_rc != nullptr) {
        alias_reasoning = effective_rc;
      } else if (thinking != nullptr && !thinking->is_null()) {
        alias_reasoning = thinking;
      } else if (!is_assistant && reasoning != nullptr && !reasoning->is_null()) {
        alias_reasoning = reasoning;
      }
      prepend_thinking = alias_reasoning != nullptr && (thinking == nullptr || thinking->is_null());
    }

    const Json* calls = is_assistant ? get_field(message, "tool_calls") : nullptr;
    Json normalized_calls;
    const bool keep_calls = calls != nullptr && py::truthy(*calls);
    if (keep_calls) {
      if (!calls->is_array()) throw ChatError("'tool_calls' must be a list");
      normalized_calls = Json::array();
      for (const Json& tc : *calls) normalized_calls.push_back(normalize_tool_call(tc));
    }

    Json m = Json::object();
    if (prepend_thinking) m["thinking"] = *alias_reasoning;
    bool wrote_rc = false;
    for (const auto& [k, v] : message.items()) {
      if (k == "role") {
        m[k] = std::string(role);
      } else if (k == "content") {
        if (!v.is_null()) m[k] = v;
      } else if (is_assistant && k == "reasoning") {
        continue;
      } else if (is_assistant && k == "tool_calls") {
        if (keep_calls) m[k] = std::move(normalized_calls);
      } else if (k == "reasoning_content") {
        if (for_template) {
          if (alias_reasoning != nullptr) {
            m[k] = *alias_reasoning;
            wrote_rc = true;
          }
        } else if (promote_reasoning) {
          m[k] = *reasoning;
          wrote_rc = true;
        } else {
          m[k] = v;
          wrote_rc = true;
        }
      } else {
        if (for_template && v.is_null()) continue;
        m[k] = v;
      }
    }
    if (!wrote_rc) {
      if (for_template && alias_reasoning != nullptr) {
        m["reasoning_content"] = *alias_reasoning;
      } else if (!for_template && promote_reasoning) {
        m["reasoning_content"] = *reasoning;
      }
    }
    out.push_back(std::move(m));
  }
  return out;
}

struct PrefixMatch {
  std::string name_literal;
  std::size_t end = 0;
};

std::optional<PrefixMatch> match_tool_prefix(std::string_view s) {
  std::size_t pos = 0;
  const auto skip_ws = [&] {
    while (pos < s.size()) {
      const auto cp = uni::utf8_codepoint_at(s, pos, "tool call");
      if (!uni::is_py_space(cp.value)) break;
      pos += cp.length;
    }
  };
  const auto literal = [&](std::string_view lit) {
    if (pos + lit.size() > s.size() || s.compare(pos, lit.size(), lit) != 0) return false;
    pos += lit.size();
    return true;
  };
  skip_ws();
  if (!literal("{")) return std::nullopt;
  skip_ws();
  if (!literal("\"name\"")) return std::nullopt;
  skip_ws();
  if (!literal(":")) return std::nullopt;
  skip_ws();
  const std::size_t start = pos;
  if (!literal("\"")) return std::nullopt;
  while (true) {
    if (pos >= s.size()) return std::nullopt;
    if (s[pos] == '"') break;
    if (s[pos] == '\\') {
      if (pos + 1 >= s.size()) return std::nullopt;
      pos += 1 + uni::utf8_codepoint_at(s, pos + 1, "tool call").length;
    } else {
      pos += uni::utf8_codepoint_at(s, pos, "tool call").length;
    }
  }
  ++pos;
  PrefixMatch m;
  m.name_literal = std::string(s.substr(start, pos - start));
  skip_ws();
  if (!literal(",")) return std::nullopt;
  skip_ws();
  if (!literal("\"args\"")) return std::nullopt;
  skip_ws();
  if (!literal(":")) return std::nullopt;
  skip_ws();
  m.end = pos;
  return m;
}

std::size_t args_emit_len(std::string_view tail) {
  tail = uni::py_rstrip(tail);
  if (!tail.empty() && tail.back() == '}') tail.remove_suffix(1);
  return tail.size();
}

std::string random_call_id() {
  thread_local std::mt19937_64 rng{std::random_device{}() ^
                                   (static_cast<std::uint64_t>(std::random_device{}()) << 32)};
  static constexpr char k_hex[] = "0123456789abcdef";
  std::string id = "call_";
  id.reserve(29);
  for (int i = 0; i < 24; ++i) id.push_back(k_hex[rng() & 15]);
  return id;
}

std::size_t common_prefix(std::string_view a, std::string_view b) noexcept {
  const std::size_t n = std::min(a.size(), b.size());
  std::size_t i = 0;
  while (i + k_prefix_block_bytes <= n && std::memcmp(a.data() + i, b.data() + i, k_prefix_block_bytes) == 0) {
    i += k_prefix_block_bytes;
  }
  while (i < n && a[i] == b[i]) ++i;
  return i;
}

std::size_t partial_tag_suffix(std::string_view text, std::string_view tag) noexcept {
  const std::size_t max_len = std::min(text.size(), tag.size() - 1);
  for (std::size_t len = max_len; len > 0; --len) {
    if (text.compare(text.size() - len, len, tag.data(), len) == 0) return len;
  }
  return 0;
}

bool is_ascii_ws(char c) noexcept { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

bool is_ascii_ws_only(std::string_view s) noexcept {
  for (const char c : s) {
    if (!is_ascii_ws(c)) return false;
  }
  return true;
}

std::string_view strip_tag_newlines(std::string_view s) noexcept {
  if (s.size() >= 2 && s[0] == '\r' && s[1] == '\n') {
    s.remove_prefix(2);
  } else if (!s.empty() && s[0] == '\n') {
    s.remove_prefix(1);
  }
  if (s.size() >= 2 && s[s.size() - 2] == '\r' && s[s.size() - 1] == '\n') {
    s.remove_suffix(2);
  } else if (!s.empty() && s.back() == '\n') {
    s.remove_suffix(1);
  }
  return s;
}

bool is_all_finite_json(const Json& v) noexcept {
  if (v.is_number_float()) return std::isfinite(v.get<double>());
  if (v.is_array()) {
    for (const Json& item : v) {
      if (!is_all_finite_json(item)) return false;
    }
  } else if (v.is_object()) {
    for (const auto& [k, item] : v.items()) {
      (void)k;
      if (!is_all_finite_json(item)) return false;
    }
  }
  return true;
}

std::optional<Json> try_parse_strict_json(std::string_view s) {
  if (s.empty()) return std::nullopt;
  try {
    Json v = py::json_loads(s);
    if (!is_all_finite_json(v)) return std::nullopt;
    return v;
  } catch (const py::JsonDecodeError&) {
    return std::nullopt;
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

std::string_view lookup_param_type(const ToolParamTypes& types, std::string_view fn_name,
                                   std::string_view param_name) noexcept {
  const auto fn_it = types.find(std::string(fn_name));
  if (fn_it == types.end()) return {};
  const auto p_it = fn_it->second.find(std::string(param_name));
  if (p_it == fn_it->second.end()) return {};
  return p_it->second;
}

Json coerce_param_value(std::string_view raw, std::string_view schema_type) {
  const std::string_view trimmed = uni::py_strip(raw);
  if (!schema_type.empty()) {
    const std::size_t bar = schema_type.find('|');
    const std::string_view base = bar == std::string_view::npos ? schema_type : schema_type.substr(0, bar);
    const bool allow_null = bar != std::string_view::npos && schema_type.substr(bar + 1) == "null";
    if (allow_null && uni::py_lower(trimmed) == "null") return Json(nullptr);
    if (base == "string") return Json(std::string(raw));
    if (base == "boolean") {
      const std::string low = uni::py_lower(trimmed);
      if (low == "true") return Json(true);
      if (low == "false") return Json(false);
      return Json(std::string(raw));
    }
    if (base == "null") {
      const std::string low = uni::py_lower(trimmed);
      if (low == "null" || low == "none") return Json(nullptr);
      return Json(std::string(raw));
    }
    if (base == "integer") {
      if (const auto v = try_parse_strict_json(trimmed);
          v && (v->is_number_integer() || v->is_number_unsigned())) {
        return *v;
      }
      return Json(std::string(raw));
    }
    if (base == "number") {
      if (const auto v = try_parse_strict_json(trimmed); v && v->is_number()) return *v;
      return Json(std::string(raw));
    }
    if (base == "object") {
      if (const auto v = try_parse_strict_json(trimmed); v && v->is_object()) return *v;
      return Json(std::string(raw));
    }
    if (base == "array") {
      if (const auto v = try_parse_strict_json(trimmed); v && v->is_array()) return *v;
      return Json(std::string(raw));
    }
  }

  if (trimmed == "true") return Json(true);
  if (trimmed == "false") return Json(false);
  if (trimmed == "null") return Json(nullptr);
  if (!trimmed.empty() &&
      (trimmed[0] == '{' || trimmed[0] == '[' || trimmed[0] == '-' ||
       (trimmed[0] >= '0' && trimmed[0] <= '9'))) {
    if (const auto v = try_parse_strict_json(trimmed);
        v && (v->is_object() || v->is_array() || v->is_number())) {
      return *v;
    }
  }
  return Json(std::string(raw));
}

struct ParsedToolCall {
  std::string name;
  std::string arguments;
};

void extract_json_tool_call(const Json& obj, std::vector<ParsedToolCall>& out) {
  if (!obj.is_object()) return;
  const Json* fn_obj = get_field(obj, "function");
  const Json& src = (fn_obj != nullptr && fn_obj->is_object()) ? *fn_obj : obj;
  const Json* n = get_field(src, "name");
  if (n == nullptr || !n->is_string() || n->get_ref<const std::string&>().empty()) return;
  const Json* args = get_field(src, "arguments");
  if (args == nullptr) args = get_field(src, "args");
  std::string args_str = "{}";
  if (args != nullptr && !args->is_null()) {
    if (args->is_string()) {
      const std::string_view s = uni::py_strip(args->get_ref<const std::string&>());
      if (!s.empty()) {
        if (const auto parsed = try_parse_strict_json(s)) {
          args_str = py::json_dumps(*parsed);
        } else {
          args_str = py::json_dumps(Json{{"raw", std::string(s)}});
        }
      }
    } else if (is_all_finite_json(*args)) {
      args_str = py::json_dumps(*args);
    }
  }
  out.push_back(ParsedToolCall{n->get<std::string>(), std::move(args_str)});
}

std::vector<ParsedToolCall> parse_qwen4_tool_block(std::string_view block,
                                                   const ToolParamTypes& param_types) {
  std::vector<ParsedToolCall> out;
  std::size_t pos = 0;
  bool found_fn_tag = false;
  while (pos < block.size()) {
    const std::size_t fn_open = block.find(k_fn_open, pos);
    if (fn_open == std::string_view::npos) break;
    found_fn_tag = true;
    const std::size_t name_start = fn_open + k_fn_open.size();
    const std::size_t name_end = block.find('>', name_start);
    if (name_end == std::string_view::npos) break;
    const std::string_view raw_name = block.substr(name_start, name_end - name_start);
    if (raw_name.find_first_of("<>\r\n") != std::string_view::npos) {
      pos = name_start;
      continue;
    }
    const std::string_view func_name = uni::py_strip(raw_name);

    Json args = Json::object();
    std::size_t p = name_end + 1;
    pos = block.size();
    while (p < block.size()) {
      while (p < block.size() && is_ascii_ws(block[p])) ++p;
      if (p >= block.size()) {
        pos = block.size();
        break;
      }
      const std::string_view rem = block.substr(p);
      if (rem.starts_with(k_fn_close)) {
        pos = p + k_fn_close.size();
        break;
      }
      if (rem.starts_with(k_fn_open)) {
        pos = p;
        break;
      }
      if (rem.starts_with(k_param_open)) {
        const std::size_t key_start = p + k_param_open.size();
        const std::size_t key_end = block.find('>', key_start);
        if (key_end == std::string_view::npos) {
          pos = block.size();
          break;
        }
        const std::string_view raw_key = block.substr(key_start, key_end - key_start);
        if (raw_key.find_first_of("<>\r\n") != std::string_view::npos) {
          p = key_start;
          continue;
        }
        const std::string_view key = uni::py_strip(raw_key);
        const std::size_t val_start = key_end + 1;
        const std::size_t val_end = block.find(k_param_close, val_start);
        if (val_end == std::string_view::npos) {
          const std::size_t fn_end = block.find(k_fn_close, val_start);
          const std::size_t bound = fn_end == std::string_view::npos ? block.size() : fn_end;
          if (!key.empty()) {
            const std::string_view raw = strip_tag_newlines(block.substr(val_start, bound - val_start));
            args[std::string(key)] = coerce_param_value(raw, lookup_param_type(param_types, func_name, key));
          }
          pos = fn_end == std::string_view::npos ? block.size() : (fn_end + k_fn_close.size());
          break;
        }
        if (!key.empty()) {
          const std::string_view raw = strip_tag_newlines(block.substr(val_start, val_end - val_start));
          args[std::string(key)] = coerce_param_value(raw, lookup_param_type(param_types, func_name, key));
        }
        p = val_end + k_param_close.size();
        continue;
      }
      const std::size_t next_p = block.find(k_param_open, p);
      const std::size_t next_fc = block.find(k_fn_close, p);
      const std::size_t next_fo = block.find(k_fn_open, p);
      const std::size_t next_any = std::min({next_p, next_fc, next_fo});
      if (next_any == std::string_view::npos) {
        pos = block.size();
        break;
      }
      p = next_any;
    }
    if (!func_name.empty()) {
      out.push_back(ParsedToolCall{std::string(func_name), py::json_dumps(args)});
    }
  }
  if (found_fn_tag) return out;

  const std::string_view trimmed = uni::py_strip(block);
  if (const auto parsed = try_parse_strict_json(trimmed)) {
    if (parsed->is_object()) {
      extract_json_tool_call(*parsed, out);
    } else if (parsed->is_array()) {
      for (const Json& item : *parsed) extract_json_tool_call(item, out);
    }
  }
  return out;
}

std::string tool_name_of(const Json& tool) {
  if (!tool.is_object()) return {};
  if (const Json* fn = get_field(tool, "function"); fn != nullptr && fn->is_object()) {
    if (const Json* n = get_field(*fn, "name"); n != nullptr && n->is_string()) {
      return n->get<std::string>();
    }
  }
  if (const Json* n = get_field(tool, "name"); n != nullptr && n->is_string()) {
    return n->get<std::string>();
  }
  return {};
}

void append_system_directive(Json& msgs, std::string_view directive) {
  for (std::size_t i = msgs.size(); i > 0; --i) {
    Json& m = msgs[i - 1];
    if (m.is_object() && m.value("role", "") == "system") {
      if (!m.contains("content") || m["content"].is_null()) {
        m["content"] = std::string(directive);
      } else if (m["content"].is_string()) {
        std::string& s = m["content"].get_ref<std::string&>();
        if (!s.empty()) s += "\n\n";
        s += directive;
      } else if (m["content"].is_array()) {
        m["content"].push_back(Json{{"type", "text"}, {"text", "\n\n" + std::string(directive)}});
      }
      return;
    }
  }
  Json sys = Json::object();
  sys["role"] = "system";
  sys["content"] = std::string(directive);
  msgs.insert(msgs.begin(), std::move(sys));
}

void normalize_chatml_content_parts(Json& msgs) {
  for (Json& m : msgs) {
    if (!m.is_object()) continue;
    const auto it = m.find("content");
    if (it == m.end() || !it->is_array()) continue;
    for (Json& part : *it) {
      if (!part.is_object()) continue;
      const auto t = part.find("type");
      if (t == part.end() || !t->is_string()) continue;
      if (*t == "input_text") {
        *t = "text";
      } else if (*t == "input_image") {
        *t = "image_url";
      }
    }
  }
}

bool effort_disables_thinking(const Json& effort) noexcept {
  if (effort.is_string()) {
    const std::string& s = effort.get_ref<const std::string&>();
    return s == "none" || s == "off";
  }
  if (effort.is_number()) return effort.get<double>() <= 0.0;
  return false;
}

Json map_qwen4_effort(const Json& effort) {
  if (effort.is_null()) return nullptr;
  if (effort.is_string()) {
    const std::string& s = effort.get_ref<const std::string&>();
    if (s == "none" || s == "off") return Json("off");
    if (s == "minimal" || s == "low") return Json("low");
    if (s == "medium" || s == "high") return Json("high");
    if (s == "xhigh" || s == "max") return Json("xhigh");
  }
  if (effort.is_number()) {
    const double v = effort.get<double>();
    if (v <= 0.0) return Json("off");
    if (v <= 0.4) return Json("low");
    if (v <= 0.8) return Json("high");
    return Json("xhigh");
  }
  return effort;
}

void apply_tool_choice(const Json& tool_choice, Json& tool_schemas, Json& msgs) {
  if (tool_choice.is_null()) return;
  if (tool_choice.is_string()) {
    const std::string& mode = tool_choice.get_ref<const std::string&>();
    if (mode == "auto") return;
    if (mode == "none") {
      tool_schemas = nullptr;
      return;
    }
    if (mode == "required") {
      if (!tool_schemas.is_array() || tool_schemas.empty()) {
        throw ChatError("tool_choice='required' requires non-empty 'tools'", "tool_choice");
      }
      append_system_directive(msgs, "You must call at least one of the provided tools.");
      return;
    }
    throw ChatError(
        "invalid tool_choice " + py::repr(tool_choice) +
            ": expected 'auto', 'none', 'required', or {\"type\":\"function\",\"function\":{\"name\":\"...\"}}",
        "tool_choice");
  }
  if (tool_choice.is_object()) {
    const Json* type = get_field(tool_choice, "type");
    const Json* fn = get_field(tool_choice, "function");
    const Json* name = (fn != nullptr && fn->is_object()) ? get_field(*fn, "name") : nullptr;
    if (type == nullptr || !type->is_string() || *type != "function" || name == nullptr ||
        !name->is_string() || name->get_ref<const std::string&>().empty()) {
      throw ChatError(
          "invalid tool_choice object: expected {\"type\":\"function\",\"function\":{\"name\":\"...\"}}",
          "tool_choice");
    }
    const std::string& target = name->get_ref<const std::string&>();
    if (tool_schemas.is_array()) {
      for (const Json& tool : tool_schemas) {
        if (tool_name_of(tool) == target) {
          tool_schemas = Json::array({tool});
          append_system_directive(msgs, "You must call the function '" + target + "'.");
          return;
        }
      }
    }
    throw ChatError("tool_choice function " + py::str_repr(target) + " is not in 'tools'", "tool_choice");
  }
  throw ChatError("invalid tool_choice type", "tool_choice");
}

std::string render_chatml_fallback(const detail::FormatData& data, const Json& mlist,
                                   const Json& tool_schemas, const Json& effort,
                                   const ChatOptions& options, std::vector<int32_t>& prefill_ids) {
  auto extract_text = [](const Json& c) -> std::string {
    if (c.is_string()) return c.get<std::string>();
    if (c.is_array()) {
      std::string out;
      for (const auto& item : c) {
        if (item.is_string()) {
          out += item.get<std::string>();
        } else if (item.is_object()) {
          const std::string t = item.value("type", "");
          if (t == "text" || t == "input_text") {
            out += item.value("text", "");
          } else if (t == "image" || t == "image_url" || t == "input_image") {
            out += "<|vision_start|><|image_pad|><|vision_end|>";
          }
        }
      }
      return out;
    }
    return c.is_null() ? std::string{} : c.dump();
  };

  std::string text;
  if (tool_schemas.is_array() && !tool_schemas.empty()) {
    text += "<|im_start|>system\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const Json& tool : tool_schemas) {
      text += py::json_dumps(tool) + "\n";
    }
    text += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
            "{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n";
  }

  for (const auto& m : mlist) {
    std::string role = m.value("role", "user");
    if (role == "developer") role = "system";
    text += "<|im_start|>" + role + "\n";
    if (role == "assistant") {
      std::string rc;
      if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
        rc = m["reasoning_content"].get<std::string>();
      } else if (m.contains("reasoning") && m["reasoning"].is_string()) {
        rc = m["reasoning"].get<std::string>();
      }
      if (data.think_start >= 0 && data.think_end >= 0) {
        text += "<think>" + rc + "</think>";
      }
      text += extract_text(m.contains("content") ? m["content"] : Json(nullptr));
      if (const Json* tcs = get_field(m, "tool_calls"); tcs != nullptr && tcs->is_array()) {
        for (const Json& tc : *tcs) {
          const Json* fn = get_field(tc, "function");
          const Json& src = (fn != nullptr && fn->is_object()) ? *fn : tc;
          const std::string fname = src.value("name", "");
          text += "<tool_call>\n<function=" + fname + ">\n";
          if (const Json* args = get_field(src, "arguments"); args != nullptr && args->is_object()) {
            for (const auto& [ak, av] : args->items()) {
              text += "<parameter=" + ak + ">\n";
              text += av.is_string() ? av.get<std::string>() : py::json_dumps(av);
              text += "\n</parameter>\n";
            }
          }
          text += "</function>\n</tool_call>";
        }
      }
    } else if (role == "tool") {
      text += "<tool_response>\n" + extract_text(m.contains("content") ? m["content"] : Json(nullptr)) +
              "\n</tool_response>";
    } else {
      text += extract_text(m.contains("content") ? m["content"] : Json(nullptr));
    }
    text += "<|im_end|>\n";
  }
  text += "<|im_start|>assistant\n";
  const bool want_think = py::truthy(options.enable_thinking) && !effort_disables_thinking(effort);
  if (data.think_start >= 0 && data.think_end >= 0) {
    text += "<think>";
    if (!want_think) {
      text += "</think>";
      prefill_ids = {data.think_start, data.think_end};
    } else {
      prefill_ids = {data.think_start};
    }
  }
  return text;
}

std::vector<int32_t> encode_prompt(const detail::FormatData& fmt, const std::string& text) {
  detail::RenderCache& cache = *fmt.cache;
  std::deque<std::shared_ptr<const detail::RenderCache::Entry>> entries;
  {
    std::lock_guard lock(cache.mu);
    entries = cache.entries;
  }
  std::shared_ptr<const detail::RenderCache::Entry> base;
  std::size_t common = 0;
  for (const auto& e : entries) {
    const std::size_t p = common_prefix(e->text, text);
    if (p > common || !base) {
      base = e;
      common = p;
    }
  }

  auto entry = std::make_shared<detail::RenderCache::Entry>();
  entry->text = text;
  if (base && common == text.size() && base->text.size() == text.size()) {
    entry->ids = base->ids;
    entry->boundaries = base->boundaries;
  } else {
    std::size_t byte = 0;
    std::size_t tokens = 0;
    std::size_t kept = 0;
    if (base) {
      const std::size_t reach = fmt.tokenizer.max_added_token_bytes();
      for (const TokenBoundary& b : base->boundaries) {
        if (b.byte + reach > common + 1) break;
        byte = b.byte;
        tokens = b.tokens;
        ++kept;
      }
    }
    entry->ids.reserve(tokens + (text.size() - byte) / 3 + 1);
    if (base) {
      entry->ids.assign(base->ids.begin(), base->ids.begin() + static_cast<std::ptrdiff_t>(tokens));
      entry->boundaries.assign(base->boundaries.begin(), base->boundaries.begin() + static_cast<std::ptrdiff_t>(kept));
    }
    fmt.tokenizer.encode_special(std::string_view(text).substr(byte), entry->ids, &entry->boundaries, byte);
  }
  std::vector<int32_t> ids = entry->ids;
  {
    std::lock_guard lock(cache.mu);
    if (base && common >= base->text.size() - base->text.size() / 10) {
      cache.entries.erase(std::remove(cache.entries.begin(), cache.entries.end(), base), cache.entries.end());
    }
    cache.entries.push_front(std::move(entry));
    while (cache.entries.size() > detail::RenderCache::k_entries) cache.entries.pop_back();
  }
  return ids;
}

}  // namespace

Json normalize_effort(const Json& effort) {
  if (effort.is_null()) return effort;
  if (effort.is_boolean()) throw ChatError("invalid reasoning_effort: " + py::repr(effort), "reasoning_effort");
  Json value = effort;
  if (effort.is_string()) {
    const std::string key = uni::py_lower(uni::py_strip(effort.get_ref<const std::string&>()));
    if (key == "off") return Json("none");
    for (const std::string_view level : k_effort_levels) {
      if (key == level) return Json(key);
    }
    const auto parsed = py::parse_float(key);
    if (!parsed) {
      throw ChatError(
          "invalid reasoning_effort " + py::repr(effort) +
              ": expected one of none, off, minimal, low, medium, high, xhigh, max or a number in [0, 0.99]",
          "reasoning_effort");
    }
    value = Json(*parsed);
  }
  if (!value.is_number() || !(value.get<double>() >= 0.0 && value.get<double>() <= 0.99)) {
    throw ChatError("reasoning_effort must be in [0.0, 0.99], got " + py::repr(value), "reasoning_effort");
  }
  return Json(value.get<double>());
}

ToolParamTypes extract_tool_param_types(const Json& tools) {
  ToolParamTypes out;
  if (!tools.is_array()) return out;
  for (const Json& tool : tools) {
    if (!tool.is_object()) continue;
    const Json* fn = get_field(tool, "function");
    const Json& src = (fn != nullptr && fn->is_object()) ? *fn : tool;
    const Json* name = get_field(src, "name");
    if (name == nullptr || !name->is_string() || name->get_ref<const std::string&>().empty()) continue;
    const Json* params = get_field(src, "parameters");
    if (params == nullptr || !params->is_object()) continue;
    const Json* props = get_field(*params, "properties");
    if (props == nullptr || !props->is_object()) continue;
    auto& fn_map = out[name->get<std::string>()];
    for (const auto& [pk, pv] : props->items()) {
      if (!pv.is_object()) continue;
      const Json* ty = get_field(pv, "type");
      if (ty == nullptr) continue;
      if (ty->is_string()) {
        fn_map[pk] = ty->get<std::string>();
      } else if (ty->is_array()) {
        std::string primary;
        bool nullable = false;
        for (const Json& item : *ty) {
          if (!item.is_string()) continue;
          const std::string& s = item.get_ref<const std::string&>();
          if (s == "null") nullable = true;
          else if (primary.empty()) primary = s;
        }
        if (primary.empty() && nullable) {
          fn_map[pk] = "null";
        } else if (!primary.empty()) {
          fn_map[pk] = nullable ? (primary + "|null") : primary;
        }
      }
    }
  }
  return out;
}

std::vector<Delta> merge_deltas(const std::vector<Delta>& deltas) {
  std::vector<Delta> out;
  for (const Delta& d : deltas) {
    if (!out.empty()) {
      Delta& last = out.back();
      if (!d.reasoning_content.empty() && !last.reasoning_content.empty()) {
        last.reasoning_content += d.reasoning_content;
        continue;
      }
      if (!d.content.empty() && !last.content.empty()) {
        last.content += d.content;
        continue;
      }
      if (d.tool_call && last.tool_call && !d.tool_call->id && d.tool_call->index == last.tool_call->index) {
        last.tool_call->arguments += d.tool_call->arguments;
        continue;
      }
    }
    out.push_back(d);
  }
  return out;
}

ChatFormat ChatFormat::from_parts(Tokenizer tokenizer, const std::string& chat_template) {
  const bool has_inkling = tokenizer.token_id(k_message_model).has_value();
  const bool has_chatml = !has_inkling && tokenizer.token_id("<|im_start|>").has_value() &&
                          tokenizer.token_id("<|im_end|>").has_value();
  const bool has_tmpl = !chat_template.empty();
  auto data = std::make_shared<detail::FormatData>(detail::FormatData{
      std::move(tokenizer), JinjaTemplate(has_tmpl ? chat_template : std::string{})});
  data->has_template = has_tmpl;
  data->is_qwen4_effort =
      has_tmpl && chat_template.find("('xhigh', 'high', 'low', 'off')") != std::string::npos;
  const Tokenizer& tok = data->tokenizer;
  if (has_chatml) {
    data->is_chatml = true;
    data->im_start = require_id(tok, "<|im_start|>");
    data->im_end = require_id(tok, "<|im_end|>");
    if (const auto eot = tok.token_id(k_endoftext)) data->endoftext = *eot;
    if (const auto ts = tok.token_id("<think>")) data->think_start = *ts;
    if (const auto te = tok.token_id("</think>")) data->think_end = *te;
    if (const auto tcs = tok.token_id(k_tool_call_open)) data->tool_call_start = *tcs;
    if (const auto tce = tok.token_id(k_tool_call_close)) data->tool_call_end = *tce;
    data->stop_ids = {data->im_end};
    if (data->endoftext >= 0) data->stop_ids.insert(data->endoftext);
    if (data->think_start >= 0) data->content_kind[data->think_start] = 1;
    if (data->think_end >= 0) data->content_kind[data->think_end] = 2;
    return ChatFormat(std::move(data));
  }
  data->message_model = require_id(tok, k_message_model);
  data->message_user = require_id(tok, k_message_user);
  data->message_system = require_id(tok, k_message_system);
  data->message_tool = require_id(tok, k_message_tool);
  data->content_text = require_id(tok, k_content_text);
  data->end_message = require_id(tok, k_end_message);
  data->end_sampling = require_id(tok, k_end_sampling);
  data->endoftext = require_id(tok, k_endoftext);
  data->stop_ids = {data->end_sampling, data->endoftext, data->message_user, data->message_system,
                    data->message_tool};
  data->content_kind = {{require_id(tok, k_content_thinking), 1},
                        {data->content_text, 2},
                        {require_id(tok, k_content_tool_error), 2},
                        {require_id(tok, k_content_invoke_tool_text), 2},
                        {require_id(tok, k_content_invoke_tool_json), 3}};
  return ChatFormat(std::move(data));
}

ChatFormat ChatFormat::from_gguf(const gguf::File& file) {
  const auto tmpl = file.kv_string("tokenizer.chat_template");
  if (!tmpl || tmpl->empty()) throw std::invalid_argument("gguf: missing tokenizer.chat_template");
  return from_parts(Tokenizer::from_gguf(file), std::string(*tmpl));
}

ChatFormat ChatFormat::load(const std::filesystem::path& model_path) {
  if (std::filesystem::is_regular_file(model_path)) {
    const gguf::File file(model_path);
    return from_gguf(file);
  }
  const auto jinja_path = model_path / "chat_template.jinja";
  std::string tmpl;
  if (std::filesystem::exists(jinja_path)) {
    tmpl = os::read_text(jinja_path);
  } else if (const auto tok_cfg = model_path / "tokenizer_config.json"; std::filesystem::exists(tok_cfg)) {
    try {
      const Json cfg = Json::parse(os::read_text(tok_cfg));
      if (const Json* ct = get_field(cfg, "chat_template"); ct != nullptr && ct->is_string()) {
        tmpl = ct->get<std::string>();
      }
    } catch (const std::exception&) {
    }
  }
  return from_parts(Tokenizer::load(model_path), tmpl);
}

const Tokenizer& ChatFormat::tokenizer() const { return data_->tokenizer; }

std::vector<int32_t> ChatFormat::stop_ids() const {
  std::vector<int32_t> ids(data_->stop_ids.begin(), data_->stop_ids.end());
  std::sort(ids.begin(), ids.end());
  return ids;
}

std::vector<int32_t> ChatFormat::no_thinking_prefill() const {
  if (data_->is_chatml) {
    if (data_->think_start >= 0 && data_->think_end >= 0) return {data_->think_start, data_->think_end};
    return {};
  }
  return {data_->message_model, data_->content_text};
}

std::string ChatFormat::decode(std::span<const int32_t> ids) const { return data_->tokenizer.decode_lossy(ids); }

RenderedPrompt ChatFormat::render(const Json& messages, const Json& tools, const ChatOptions& options) const {
  Json msgs = normalize_messages_impl(messages, true);
  if (!tools.is_null() && !tools.is_array()) throw ChatError("'tools' must be a list", "tools");
  const Json effort = normalize_effort(options.reasoning_effort);

  Json context = Json::object();
  if (!options.template_kwargs.is_null() && !options.template_kwargs.is_object()) {
    throw ChatError("chat template error: template kwargs must be an object");
  }
  if (options.template_kwargs.is_object()) {
    for (const auto& [key, value] : options.template_kwargs.items()) {
      if (key == "messages" || key == "conversation" || key == "tools" || key == "tokenize" ||
          key == "reasoning_effort" || key == "enable_thinking") {
        throw ChatError("chat template error: got multiple values for keyword argument '" + key + "'");
      }
      if (key == "chat_template" || key == "continue_final_message" || key == "sanitize_control_tokens" ||
          key == "return_assistant_tokens_mask") {
        throw ChatError("chat template error: chat_template_kwargs key '" + key + "' is not supported");
      }
      if (key == "documents" || key == "add_generation_prompt" || key == "padding" || key == "truncation" ||
          key == "max_length" || key == "return_tensors" || key == "return_dict" || key == "tokenizer_kwargs") {
        continue;
      }
      context[key] = value;
    }
  }
  Json tool_schemas = nullptr;
  if (tools.is_array() && !tools.empty()) {
    for (const Json& tool : tools) {
      if (!tool.is_object()) {
        throw ChatError(
            "chat template error: Tools should either be a JSON schema, or a callable function with type hints and "
            "a docstring suitable for auto-conversion to a schema.");
      }
    }
    tool_schemas = tools;
  }
  apply_tool_choice(options.tool_choice, tool_schemas, msgs);
  if (data_->is_chatml) normalize_chatml_content_parts(msgs);

  context["messages"] = std::move(msgs);
  context["tools"] = std::move(tool_schemas);
  context["documents"] = nullptr;
  context["add_generation_prompt"] = data_->is_chatml;
  const bool want_think = py::truthy(options.enable_thinking) && !effort_disables_thinking(effort);
  if (data_->is_chatml && data_->has_template) {
    if (data_->is_qwen4_effort) {
      const bool pass_et = options.enable_thinking_explicit || !py::truthy(options.enable_thinking);
      context["enable_thinking"] = pass_et ? Json(py::truthy(options.enable_thinking)) : Json(nullptr);
      context["reasoning_effort"] = map_qwen4_effort(effort);
    } else {
      context["enable_thinking"] = want_think;
      context["reasoning_effort"] = effort;
    }
  } else {
    context["reasoning_effort"] = effort;
  }

  RenderedPrompt prompt;
  prompt.thinking_enabled = want_think;
  if (data_->is_chatml) {
    if (data_->has_template) {
      try {
        prompt.text = data_->chat_template.render(context);
      } catch (const TemplateError& e) {
        throw ChatError(std::string("chat template error: ") + e.what());
      }
      const std::size_t last_turn = prompt.text.rfind("<|im_start|>");
      std::string_view gen_tail =
          last_turn == std::string::npos ? std::string_view(prompt.text)
                                         : std::string_view(prompt.text).substr(last_turn);
      while (!gen_tail.empty() && (gen_tail.back() == '\n' || gen_tail.back() == '\r')) {
        gen_tail.remove_suffix(1);
      }
      if (data_->think_start >= 0 && data_->think_end >= 0 && gen_tail.ends_with(k_think_close)) {
        prompt.prefill_ids = {data_->think_start, data_->think_end};
        prompt.thinking_enabled = false;
      } else if (data_->think_start >= 0 && gen_tail.ends_with(k_think_open)) {
        prompt.prefill_ids = {data_->think_start};
        prompt.thinking_enabled = true;
      }
    } else {
      prompt.text = render_chatml_fallback(*data_, context["messages"], context["tools"], effort,
                                           options, prompt.prefill_ids);
    }
    prompt.ids = encode_prompt(*data_, prompt.text);
    return prompt;
  }
  try {
    prompt.text = data_->chat_template.render(context);
  } catch (const TemplateError& e) {
    throw ChatError(std::string("chat template error: ") + e.what());
  }
  if (!py::truthy(options.enable_thinking)) {
    prompt.text += k_message_model;
    prompt.text += k_content_text;
    prompt.prefill_ids = no_thinking_prefill();
  }
  prompt.ids = encode_prompt(*data_, prompt.text);
  return prompt;
}

StreamParser ChatFormat::parser(std::span<const int32_t> prefill_ids, StreamOptions options) const {
  StreamParser p(data_, std::move(options));
  std::vector<Delta> discard;
  for (const int32_t t : prefill_ids) p.feed(t, discard);
  p.num_tokens_ = 0;
  return p;
}

StreamParser ChatFormat::parser(std::span<const int32_t> prefill_ids, std::vector<std::string> stop,
                                std::function<std::string()> id_factory) const {
  StreamOptions options;
  options.stop = std::move(stop);
  options.id_factory = std::move(id_factory);
  return parser(prefill_ids, std::move(options));
}

Completion ChatFormat::parse(std::span<const int32_t> ids, std::span<const int32_t> prefill_ids,
                             std::vector<std::string> stop, std::function<std::string()> id_factory) const {
  StreamOptions options;
  options.stop = std::move(stop);
  options.id_factory = std::move(id_factory);
  return parse(ids, prefill_ids, std::move(options));
}

Completion ChatFormat::parse(std::span<const int32_t> ids, std::span<const int32_t> prefill_ids,
                             StreamOptions options) const {
  options.accumulate = true;
  StreamParser p = parser(prefill_ids, std::move(options));
  std::vector<Delta> discard;
  for (const int32_t t : ids) {
    if (p.finished()) break;
    discard.clear();
    p.feed(t, discard);
  }
  discard.clear();
  p.finish(discard);
  return p.result();
}

StreamParser::StreamParser(std::shared_ptr<const detail::FormatData> fmt, StreamOptions options)
    : fmt_(std::move(fmt)),
      new_id_(options.id_factory ? std::move(options.id_factory) : std::function<std::string()>(random_call_id)),
      tool_param_types_(std::move(options.tool_param_types)),
      accumulate_(options.accumulate),
      parse_think_tags_(options.parse_think_tags) {
  std::size_t longest = 1;
  bool any = false;
  for (auto& s : options.stop) {
    if (s.empty()) continue;
    const std::size_t n = uni::utf8_length(s);
    longest = any ? std::max(longest, n) : n;
    any = true;
    stop_.push_back(std::move(s));
  }
  hold_len_ = longest - 1;
  if (fmt_->is_chatml) {
    state_ = State::Body;
    kind_ = Kind::Text;
  }
}

Completion StreamParser::result() const { return Completion{reasoning_, content_, tool_calls_, finish_reason_}; }

std::string StreamParser::decode_ids(std::span<const int32_t> ids) const { return fmt_->tokenizer.decode_lossy(ids); }

void StreamParser::feed(int32_t tok, std::vector<Delta>& out) {
  if (finished()) return;
  ++num_tokens_;
  const detail::FormatData& fmt = *fmt_;
  if (fmt.stop_ids.contains(tok)) {
    end_body(out);
    saw_stop_token_ = true;
    return;
  }
  if (fmt.is_chatml) {
    if (kind_ == Kind::ToolXml) {
      if (tok == fmt.tool_call_end) {
        const std::string tail = detok_flush();
        if (!tail.empty()) push_xml_tool_text(tail, out);
        if (kind_ != Kind::ToolXml || stopped_by_string_) return;
        const bool had_block = !xml_tool_buf_.empty();
        const int before = tool_call_count_;
        flush_xml_tool_block(out);
        state_ = State::Body;
        kind_ = Kind::Text;
        if (had_block && tool_call_count_ == before && !stopped_by_string_) {
          push_chatml_plain(k_tool_call_close, out);
        }
        return;
      }
      if (fmt.tokenizer.is_special(tok)) {
        const std::string tail = detok_flush();
        if (!tail.empty()) push_xml_tool_text(tail, out);
        if (stopped_by_string_) return;
        const std::string_view sv = fmt.tokenizer.token_bytes_view(tok);
        if (!sv.empty()) {
          if (kind_ == Kind::ToolXml) {
            push_xml_tool_text(sv, out);
          } else {
            route(sv, out);
          }
        }
        return;
      }
      const std::string text = detok_push(tok);
      if (!text.empty()) push_xml_tool_text(text, out);
      return;
    }
    if (tok == fmt.tool_call_start) {
      if (kind_ == Kind::Thinking || (kind_ == Kind::Text && parse_think_tags_ && in_think_tag_)) {
        const std::string tail = detok_flush();
        if (!tail.empty()) emit_reasoning(tail, out);
        emit_reasoning(k_tool_call_open, out);
        return;
      }
      enter_xml_tool(out);
      return;
    }
    if (tok == fmt.tool_call_end) {
      if (kind_ == Kind::Thinking || (kind_ == Kind::Text && parse_think_tags_ && in_think_tag_)) {
        const std::string tail = detok_flush();
        if (!tail.empty()) emit_reasoning(tail, out);
        emit_reasoning(k_tool_call_close, out);
      }
      return;
    }
  }
  if (const auto kind = fmt.content_kind.find(tok); kind != fmt.content_kind.end()) {
    if (state_ == State::Body) {
      end_body(out);
    } else if (state_ == State::Header) {
      header_ = decode_ids(header_ids_);
    } else {
      header_.clear();
    }
    header_ids_.clear();
    begin_body(static_cast<Kind>(kind->second));
    return;
  }
  if (fmt.tokenizer.is_special(tok)) {
    if (tok == fmt.message_model) {
      end_body(out);
      state_ = State::Header;
      header_ids_.clear();
    } else if (tok == fmt.end_message) {
      end_body(out);
      state_ = State::Outside;
    }
    return;
  }
  if (state_ == State::Header) {
    if (header_ids_.size() < k_max_header_tokens) header_ids_.push_back(tok);
  } else if (state_ == State::Body) {
    const std::string text = detok_push(tok);
    if (!text.empty()) route(text, out);
  }
}

std::vector<Delta> StreamParser::feed(int32_t tok) {
  std::vector<Delta> out;
  feed(tok, out);
  return out;
}

void StreamParser::finish(std::vector<Delta>& out) {
  if (finish_reason_) return;
  if (!(saw_stop_token_ || stopped_by_string_)) end_body(out);
  if (stopped_by_string_) {
    finish_reason_ = "stop";
  } else if (saw_stop_token_) {
    finish_reason_ = tool_call_count_ == 0 ? "stop" : "tool_calls";
  } else {
    finish_reason_ = "length";
  }
}

std::vector<Delta> StreamParser::finish() {
  std::vector<Delta> out;
  finish(out);
  return out;
}

std::string StreamParser::detok_push(int32_t tok) {
  const std::string_view bytes = fmt_->tokenizer.token_bytes_view(tok);
  if (bytes.empty()) return {};
  if (pending_utf8_.empty() && uni::is_valid_utf8(bytes) && !bytes.ends_with(k_replacement)) {
    return std::string(bytes);
  }
  pending_utf8_.append(bytes);
  std::string decoded = uni::utf8_lossy(pending_utf8_);
  if (!decoded.empty() && !decoded.ends_with(k_replacement)) {
    pending_utf8_.clear();
    return decoded;
  }
  if (pending_utf8_.size() > k_max_pending_utf8_bytes) {
    const std::size_t cut = pending_utf8_.size() - 3;
    std::string flushed = uni::utf8_lossy(std::string_view(pending_utf8_).substr(0, cut));
    pending_utf8_.erase(0, cut);
    return flushed;
  }
  return {};
}

std::string StreamParser::detok_flush() {
  if (pending_utf8_.empty()) return {};
  std::string out = uni::utf8_lossy(pending_utf8_);
  pending_utf8_.clear();
  return out;
}

void StreamParser::begin_body(Kind kind) {
  state_ = State::Body;
  kind_ = kind;
  in_think_tag_ = false;
  tag_buf_.clear();
  tool_tag_buf_.clear();
  if (kind == Kind::ToolJson) {
    tool_ = ToolState{};
    tool_->index = tool_call_count_;
    tool_->id = new_id_();
    tool_->header = std::string(uni::py_strip(header_));
  } else if (kind == Kind::ToolXml) {
    xml_tool_buf_.clear();
  }
}

void StreamParser::end_body(std::vector<Delta>& out) {
  if (state_ != State::Body) {
    if (state_ == State::Header) state_ = State::Outside;
    return;
  }
  const std::string tail = detok_flush();
  if (kind_ == Kind::ToolXml) {
    if (!tail.empty()) push_xml_tool_text(tail, out);
    if (kind_ == Kind::ToolXml && !stopped_by_string_) {
      flush_xml_tool_block(out);
    }
    if (!stopped_by_string_ && !hold_.empty()) {
      emit_content(hold_, out);
      hold_.clear();
    }
    in_think_tag_ = false;
    state_ = State::Outside;
    kind_ = Kind::None;
    return;
  }
  if (!tail.empty()) route(tail, out);
  if (stopped_by_string_) return;
  if (kind_ == Kind::ToolXml) {
    flush_xml_tool_block(out);
    if (!stopped_by_string_ && !hold_.empty()) {
      emit_content(hold_, out);
      hold_.clear();
    }
  } else if (kind_ == Kind::Text) {
    flush_think_tag_buf(out);
    if (fmt_->is_chatml && !stopped_by_string_) {
      if (!tool_tag_buf_.empty()) {
        std::string leftover = std::move(tool_tag_buf_);
        tool_tag_buf_.clear();
        push_chatml_plain(leftover, out);
      }
      if (!stopped_by_string_ && !ws_buf_.empty()) {
        std::string ws = std::move(ws_buf_);
        ws_buf_.clear();
        if (tool_call_count_ == 0) push_text(ws, out);
      }
    }
    if (!stopped_by_string_ && !hold_.empty()) {
      emit_content(hold_, out);
      hold_.clear();
    }
  } else if (kind_ == Kind::ToolJson && tool_) {
    close_tool(out);
  }
  in_think_tag_ = false;
  state_ = State::Outside;
  kind_ = Kind::None;
}

void StreamParser::route(std::string_view text, std::vector<Delta>& out) {
  if (kind_ == Kind::Thinking) {
    emit_reasoning(text, out);
  } else if (kind_ == Kind::Text) {
    if (parse_think_tags_) {
      push_think_tagged(text, out);
    } else {
      push_body_text(text, out);
    }
  } else if (kind_ == Kind::ToolJson) {
    push_tool_text(text, out);
  } else if (kind_ == Kind::ToolXml) {
    push_xml_tool_text(text, out);
  }
}

void StreamParser::push_body_text(std::string_view text, std::vector<Delta>& out) {
  if (fmt_->is_chatml) {
    push_chatml_text(text, out);
  } else {
    push_text(text, out);
  }
}

void StreamParser::push_chatml_plain(std::string_view text, std::vector<Delta>& out) {
  if (text.empty() || stopped_by_string_) return;
  if (!content_emitted_ || !ws_buf_.empty() || after_tool_call_) {
    if (is_ascii_ws_only(text)) {
      ws_buf_.append(text);
      if (!stop_.empty()) {
        for (const std::string& s : stop_) {
          if (ws_buf_.find(s) != std::string::npos) {
            std::string ws = std::move(ws_buf_);
            ws_buf_.clear();
            push_text(ws, out);
            return;
          }
        }
      }
      return;
    }
    std::string combined;
    if (!ws_buf_.empty()) {
      if (tool_call_count_ == 0 || content_emitted_) {
        combined = std::move(ws_buf_);
      }
      ws_buf_.clear();
    }
    combined.append(text);
    content_emitted_ = true;
    after_tool_call_ = false;
    push_text(combined, out);
    return;
  }
  push_text(text, out);
}

void StreamParser::push_chatml_text(std::string_view text, std::vector<Delta>& out) {
  tool_tag_buf_.append(text);
  std::size_t pos = 0;
  while (pos < tool_tag_buf_.size() && !stopped_by_string_) {
    const std::string_view rem(tool_tag_buf_.data() + pos, tool_tag_buf_.size() - pos);
    const std::size_t hit = rem.find(k_tool_call_open);
    if (hit != std::string_view::npos) {
      if (hit > 0) push_chatml_plain(rem.substr(0, hit), out);
      if (stopped_by_string_) break;
      ws_buf_.clear();
      if (!hold_.empty()) {
        emit_content(hold_, out);
        hold_.clear();
      }
      const std::string after(rem.substr(hit + k_tool_call_open.size()));
      tool_tag_buf_.clear();
      state_ = State::Body;
      kind_ = Kind::ToolXml;
      xml_tool_buf_.clear();
      if (!after.empty()) push_xml_tool_text(after, out);
      return;
    }
    const std::size_t hold_tag = partial_tag_suffix(rem, k_tool_call_open);
    const std::size_t safe = rem.size() - hold_tag;
    if (safe > 0) {
      push_chatml_plain(rem.substr(0, safe), out);
      pos += safe;
    }
    break;
  }
  tool_tag_buf_.erase(0, pos);
}

void StreamParser::enter_xml_tool(std::vector<Delta>& out) {
  if (state_ == State::Body && kind_ == Kind::Text) {
    const std::string tail = detok_flush();
    if (!tail.empty()) route(tail, out);
    if (kind_ == Kind::ToolXml || stopped_by_string_) return;
    if (parse_think_tags_ && !tag_buf_.empty()) flush_think_tag_buf(out);
    if (kind_ == Kind::ToolXml || stopped_by_string_) return;
    if (!tool_tag_buf_.empty()) {
      std::string leftover = std::move(tool_tag_buf_);
      tool_tag_buf_.clear();
      push_chatml_plain(leftover, out);
    }
    if (stopped_by_string_) return;
    ws_buf_.clear();
    if (!hold_.empty()) {
      emit_content(hold_, out);
      hold_.clear();
    }
  }
  state_ = State::Body;
  kind_ = Kind::ToolXml;
  xml_tool_buf_.clear();
}

void StreamParser::push_xml_tool_text(std::string_view text, std::vector<Delta>& out) {
  if (stopped_by_string_) return;
  const std::size_t prev_len = xml_tool_buf_.size();
  xml_tool_buf_.append(text);

  const std::size_t close_scan =
      prev_len > k_tool_call_close.size() ? (prev_len - k_tool_call_close.size() + 1) : 0;
  const std::size_t close_pos = xml_tool_buf_.find(k_tool_call_close, close_scan);

  if (!stop_.empty()) {
    std::size_t stop_pos = std::string::npos;
    for (const std::string& s : stop_) {
      if (s.empty()) continue;
      const std::size_t scan = prev_len > s.size() ? (prev_len - s.size() + 1) : 0;
      const std::size_t hit = xml_tool_buf_.find(s, scan);
      if (hit != std::string::npos) stop_pos = std::min(stop_pos, hit);
    }
    if (stop_pos != std::string::npos && (close_pos == std::string::npos || stop_pos < close_pos)) {
      xml_tool_buf_.resize(stop_pos);
      flush_xml_tool_block(out);
      if (!hold_.empty()) {
        emit_content(hold_, out);
        hold_.clear();
      }
      stopped_by_string_ = true;
      state_ = State::Body;
      kind_ = Kind::Text;
      return;
    }
  }

  if (close_pos != std::string::npos) {
    const std::string after = xml_tool_buf_.substr(close_pos + k_tool_call_close.size());
    xml_tool_buf_.resize(close_pos);
    const bool had_block = !xml_tool_buf_.empty();
    const int before = tool_call_count_;
    flush_xml_tool_block(out);
    state_ = State::Body;
    kind_ = Kind::Text;
    if (had_block && tool_call_count_ == before && !stopped_by_string_) {
      push_chatml_plain(k_tool_call_close, out);
    }
    if (!after.empty() && !stopped_by_string_) route(after, out);
    return;
  }

  if (xml_tool_buf_.size() > k_max_xml_tool_bytes) {
    std::string raw;
    raw.reserve(k_tool_call_open.size() + xml_tool_buf_.size());
    raw.append(k_tool_call_open);
    raw.append(xml_tool_buf_);
    xml_tool_buf_.clear();
    xml_tool_buf_.shrink_to_fit();
    state_ = State::Body;
    kind_ = Kind::Text;
    push_chatml_plain(raw, out);
  }
}

void StreamParser::emit_parsed_tool_call(std::string_view name, std::string_view arguments,
                                         std::vector<Delta>& out) {
  if (name.empty()) return;
  const int index = tool_call_count_++;
  const std::string id = new_id_();
  if (accumulate_) tool_calls_.push_back(ToolCall{id, std::string(name), std::string(arguments)});
  out.push_back(
      Delta{.tool_call = ToolCallDelta{index, id, std::string(name), std::string(arguments)}});
}

void StreamParser::flush_xml_tool_block(std::vector<Delta>& out) {
  const std::string block = std::move(xml_tool_buf_);
  xml_tool_buf_.clear();
  const std::vector<ParsedToolCall> parsed = parse_qwen4_tool_block(block, tool_param_types_);
  if (parsed.empty()) {
    if (!block.empty()) {
      std::string raw;
      raw.reserve(k_tool_call_open.size() + block.size());
      raw.append(k_tool_call_open);
      raw.append(block);
      push_chatml_plain(raw, out);
    }
    return;
  }
  for (const ParsedToolCall& tc : parsed) {
    emit_parsed_tool_call(tc.name, tc.arguments, out);
  }
  after_tool_call_ = true;
  if (!content_emitted_) ws_buf_.clear();
}

void StreamParser::emit_reasoning(std::string_view text, std::vector<Delta>& out) {
  if (text.empty()) return;
  if (accumulate_) reasoning_ += text;
  out.push_back(Delta{.reasoning_content = std::string(text)});
}

void StreamParser::emit_content(std::string_view text, std::vector<Delta>& out) {
  if (text.empty()) return;
  if (accumulate_) content_ += text;
  out.push_back(Delta{.content = std::string(text)});
}

void StreamParser::push_text(std::string_view text, std::vector<Delta>& out) {
  if (stop_.empty()) {
    emit_content(text, out);
    return;
  }
  hold_.append(text);
  std::size_t first = std::string::npos;
  for (const std::string& s : stop_) first = std::min(first, hold_.find(s));
  if (first != std::string::npos) {
    emit_content(std::string_view(hold_).substr(0, first), out);
    hold_.clear();
    stopped_by_string_ = true;
    return;
  }
  const std::size_t len = uni::utf8_length(hold_);
  const std::size_t keep = std::min(hold_len_, len);
  const std::size_t cut = uni::utf8_offset(hold_, len - keep);
  emit_content(std::string_view(hold_).substr(0, cut), out);
  hold_.erase(0, cut);
}

void StreamParser::push_think_tagged(std::string_view text, std::vector<Delta>& out) {
  tag_buf_.append(text);
  std::size_t pos = 0;
  while (pos < tag_buf_.size() && !stopped_by_string_) {
    const std::string_view rem(tag_buf_.data() + pos, tag_buf_.size() - pos);
    const std::string_view target = in_think_tag_ ? k_think_close : k_think_open;
    const std::size_t hit = rem.find(target);
    if (hit != std::string_view::npos) {
      if (hit > 0) {
        if (in_think_tag_) {
          emit_reasoning(rem.substr(0, hit), out);
        } else {
          push_body_text(rem.substr(0, hit), out);
        }
      }
      if (stopped_by_string_) break;
      if (!in_think_tag_ && !hold_.empty()) {
        emit_content(hold_, out);
        hold_.clear();
      }
      in_think_tag_ = !in_think_tag_;
      pos += hit + target.size();
      continue;
    }
    const std::size_t hold_tag = partial_tag_suffix(rem, target);
    const std::size_t safe = rem.size() - hold_tag;
    if (safe > 0) {
      if (in_think_tag_) {
        emit_reasoning(rem.substr(0, safe), out);
      } else {
        push_body_text(rem.substr(0, safe), out);
      }
      pos += safe;
    }
    break;
  }
  tag_buf_.erase(0, pos);
}

void StreamParser::flush_think_tag_buf(std::vector<Delta>& out) {
  if (tag_buf_.empty()) return;
  const std::string leftover = std::move(tag_buf_);
  tag_buf_.clear();
  if (in_think_tag_) {
    emit_reasoning(leftover, out);
  } else {
    push_body_text(leftover, out);
  }
}

void StreamParser::announce_tool(ToolState& t, std::vector<Delta>& out) {
  ++tool_call_count_;
  if (accumulate_) tool_calls_.push_back(ToolCall{t.id, t.name.value_or(""), ""});
  out.push_back(Delta{.tool_call = ToolCallDelta{t.index, t.id, t.name, ""}});
}

void StreamParser::emit_tool_args(const ToolState& t, std::string_view args, std::vector<Delta>& out) {
  if (args.empty()) return;
  if (accumulate_) tool_calls_[static_cast<std::size_t>(t.index)].arguments += args;
  out.push_back(Delta{.tool_call = ToolCallDelta{t.index, std::nullopt, std::nullopt, std::string(args)}});
}

void StreamParser::flush_pending_args(ToolState& t, std::vector<Delta>& out) {
  const std::size_t emit_len = args_emit_len(t.pending_args);
  if (emit_len > 0) {
    emit_tool_args(t, std::string_view(t.pending_args).substr(0, emit_len), out);
    t.pending_args.erase(0, emit_len);
  }
}

void StreamParser::push_tool_text(std::string_view text, std::vector<Delta>& out) {
  ToolState& t = *tool_;
  if (!t.prefix_matched) {
    t.prefix_buf.append(text);
    const auto m = match_tool_prefix(t.prefix_buf);
    if (!m) return;
    std::string name;
    try {
      const Json loaded = py::json_loads(m->name_literal);
      name = loaded.is_string() ? loaded.get<std::string>() : std::string();
    } catch (const py::JsonDecodeError&) {
      name.clear();
    }
    if (name.empty()) name = t.header;
    t.name = name;
    if (name.empty()) return;
    t.prefix_matched = true;
    t.pending_args.assign(t.prefix_buf, m->end, std::string::npos);
    t.prefix_buf.clear();
    t.prefix_buf.shrink_to_fit();
    announce_tool(t, out);
    flush_pending_args(t, out);
    return;
  }
  t.pending_args.append(text);
  flush_pending_args(t, out);
}

void StreamParser::close_tool(std::vector<Delta>& out) {
  ToolState t = std::move(*tool_);
  tool_.reset();
  if (t.prefix_matched) {
    flush_pending_args(t, out);
    return;
  }
  std::string name = t.header;
  std::string arguments(uni::py_strip(t.prefix_buf));
  std::optional<Json> obj;
  try {
    obj = py::json_loads(t.prefix_buf);
  } catch (const py::JsonDecodeError&) {
    obj.reset();
  }
  if (obj && obj->is_object()) {
    const Json* n = get_field(*obj, "name");
    if (n != nullptr && n->is_string() && !n->get_ref<const std::string&>().empty()) name = n->get<std::string>();
    const Json* args = get_field(*obj, "args");
    arguments = py::json_dumps(args != nullptr ? *args : Json::object());
  }
  if (name.empty()) return;
  t.name = name;
  announce_tool(t, out);
  emit_tool_args(t, arguments, out);
}

}  // namespace seppia::text
