#pragma once

#include "serve/openai.h"
#include "text/chat.h"

#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace seppia::serve {

void normalize_anthropic_billing_header(std::string& system_text);
Json convert_anthropic_to_oai(const Json& body, bool count_only = false);
Json anthropic_error_body(int status, std::string_view message);
Json anthropic_message_json(std::string_view id, std::string_view model_id,
                            const text::Completion& result, int prompt_tokens,
                            int completion_tokens, int cached_tokens = 0);

std::string anthropic_sse_frame(std::string_view event_name, const Json& payload);
std::string anthropic_ping_frame();

class AnthropicStreamWriter {
  public:
    using EmitFn = std::function<void(std::string_view)>;

    AnthropicStreamWriter(std::string id, std::string model_id, EmitFn emit);

    void start(int prompt_tokens);
    void on_delta(const text::Delta& delta);
    void finish(const std::optional<std::string>& finish_reason,
                const std::optional<std::string>& stop_sequence,
                int prompt_tokens, int completion_tokens, int cached_tokens);
    void fail(int status, std::string_view message);

  private:
    enum class BlockKind { none, thinking, text, tool_use };

    void close_block();
    void send(std::string_view event_name, const Json& payload);

    std::string id_;
    std::string model_id_;
    EmitFn emit_;
    BlockKind kind_ = BlockKind::none;
    int block_index_ = -1;
    int active_tool_index_ = -1;
    bool finished_ = false;
};

}  // namespace seppia::serve
