#include "serve/chat.h"

#include "core/host/log.h"

#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

constexpr auto k_poll_interval = std::chrono::milliseconds(50);
constexpr auto k_heartbeat_interval = std::chrono::seconds(5);
constexpr std::string_view k_heartbeat_comment = ": keep-alive\n\n";

struct ClientDisconnected final : std::exception {
    const char* what() const noexcept override { return "client disconnected"; }
};

struct RequestTimedOut final : std::exception {
    const char* what() const noexcept override { return "request timed out"; }
};

class SseTransport final {
  public:
    SseTransport(httplib::DataSink& sink, std::atomic<bool>& cancelled)
        : sink_(sink), cancelled_(cancelled), last_write_(Clock::now()) {}

    void write(std::string_view payload) {
        if (cancelled_.load(std::memory_order_acquire) || !sink_.write(payload.data(), payload.size())) {
            cancelled_.store(true, std::memory_order_release);
            throw ClientDisconnected{};
        }
        last_write_ = Clock::now();
    }

    bool poll() {
        if (cancelled_.load(std::memory_order_acquire)) return true;
        if (sink_.is_writable && !sink_.is_writable()) {
            cancelled_.store(true, std::memory_order_release);
            return true;
        }
        const Clock::time_point now = Clock::now();
        if (now - last_write_ < k_heartbeat_interval) return false;
        if (!sink_.write(k_heartbeat_comment.data(), k_heartbeat_comment.size())) {
            cancelled_.store(true, std::memory_order_release);
            return true;
        }
        last_write_ = now;
        return false;
    }

  private:
    httplib::DataSink& sink_;
    std::atomic<bool>& cancelled_;
    Clock::time_point last_write_;
};

void send_json(httplib::Response& res, int status, const Json& body) {
    res.status = status;
    res.set_content(dump(body), "application/json");
}

void send_error(httplib::Response& res, int status, std::string_view message,
                const std::optional<std::string>& param = std::nullopt) {
    send_json(res, status, error_body(status, message, param));
}

std::string sse_frame(std::string_view payload) {
    std::string out;
    out.reserve(payload.size() + 8);
    out.append("data: ").append(payload).append("\n\n");
    return out;
}

double elapsed_s(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

struct Exchange {
    Exchange(std::shared_ptr<Job> job_in, text::StreamParser parser_in, bool stream_in,
             bool include_usage_in)
        : job(std::move(job_in)),
          parser(std::move(parser_in)),
          stream(stream_in),
          include_usage(include_usage_in),
          created(static_cast<int64_t>(std::time(nullptr))) {}

    std::shared_ptr<Job> job;
    text::StreamParser parser;
    bool stream = false;
    bool include_usage = false;
    int64_t created = 0;
    std::optional<std::string> failure;
    std::optional<Clock::time_point> first_token_at;
};

struct StreamState {
    explicit StreamState(std::shared_ptr<Exchange> x_in) : x(std::move(x_in)) {}

    std::shared_ptr<Exchange> x;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> started{false};
};

void pump(Exchange& x, const std::function<bool()>& is_gone,
          const std::function<void(std::vector<text::Delta>&)>& emit,
          std::optional<Clock::time_point> deadline) {
    Clock::time_point last_check = Clock::now();
    std::vector<text::Delta> deltas;
    for (;;) {
        auto wait = k_poll_interval;
        if (deadline.has_value()) {
            const Clock::time_point now_before = Clock::now();
            if (now_before >= *deadline) {
                wait = std::chrono::milliseconds(0);
            } else {
                const auto rem =
                    std::chrono::duration_cast<std::chrono::milliseconds>(*deadline - now_before);
                wait = std::min(wait, std::max(std::chrono::milliseconds(1), rem));
            }
        }
        JobBatch batch = x.job->take(wait);
        const Clock::time_point now = Clock::now();
        if (!batch.end) {
            if (deadline.has_value() && now >= *deadline) throw RequestTimedOut{};
            if (now - last_check >= k_poll_interval) {
                last_check = now;
                if (is_gone()) throw ClientDisconnected{};
            }
        }
        if (batch.empty()) continue;

        deltas.clear();
        for (const int32_t tok : batch.tokens) {
            if (x.parser.finished()) continue;
            if (!x.first_token_at.has_value()) x.first_token_at = Clock::now();
            x.parser.feed(tok, deltas);
            if (x.parser.finished()) x.job->stop();
        }
        if (batch.failure.has_value()) x.failure = std::move(batch.failure);
        if (x.parser.finished() || batch.end) x.parser.finish(deltas);
        if (!deltas.empty()) emit(deltas);
        if (x.parser.finish_reason().has_value()) break;
    }
}

void log_timeout(const Exchange& x) {
    char fields[192];
    std::snprintf(fields, sizeof(fields), "id=%s tokens=%d reason=request_timeout",
                  x.job->id.c_str(), x.parser.num_tokens());
    log::emit("cancel", fields);
}

void log_completion(const Exchange& x) {
    const Clock::time_point now = Clock::now();
    const Job& job = *x.job;
    const double queued_s = elapsed_s(job.started_at().value_or(now) - job.submitted_at);
    const int n = x.parser.num_tokens();
    const double ttft_s = x.first_token_at.has_value() ? elapsed_s(*x.first_token_at - job.submitted_at) : 0.0;
    const double tok_s =
        (x.first_token_at.has_value() && n > 1)
            ? static_cast<double>(n - 1) / std::max(elapsed_s(now - *x.first_token_at), 1e-9)
            : 0.0;
    const std::string finish = x.parser.finish_reason().value_or("none");

    char fields[320];
    std::snprintf(fields, sizeof(fields),
                  "id=%s prompt=%zu completion=%d finish=%s queued_s=%.3f ttft_s=%.3f tok_s=%.1f",
                  job.id.c_str(), job.prompt_ids.size(), n, finish.c_str(), queued_s, ttft_s, tok_s);
    log::emit("chat", fields);
}

void log_disconnect(const Exchange& x) {
    char fields[192];
    std::snprintf(fields, sizeof(fields), "id=%s tokens=%d reason=client_disconnected",
                  x.job->id.c_str(), x.parser.num_tokens());
    log::emit("cancel", fields);
}

}  // namespace

ChatService::ChatService(Engine& engine, const text::ChatFormat& fmt, ServerOptions options)
    : engine_(engine),
      fmt_(fmt),
      model_id_(options.model_id.empty() ? std::string(engine.model_id()) : std::move(options.model_id)),
      max_model_len_(options.max_model_len > 0
                         ? std::min(options.max_model_len, engine.max_ctx_tokens())
                         : engine.max_ctx_tokens()),
      request_timeout_s_(options.request_timeout_s > 0.0 ? options.request_timeout_s : 0.0),
      sampling_defaults_{options.sampling, options.non_thinking_sampling},
      image_options_([&] {
          ImageOptions img = options.images;
          img.enabled = img.enabled && engine.has_vision();
          return img;
      }()),
      created_(static_cast<int64_t>(std::time(nullptr))),
      scheduler_(engine, fmt.stop_ids(), options.max_queue) {}

ChatService::~ChatService() { close(); }

void ChatService::close() { scheduler_.close(); }

Json ChatService::model_card() const {
    return Json{
        {"id", model_id_},
        {"object", "model"},
        {"created", created_},
        {"owned_by", "seppia"},
        {"max_model_len", max_model_len_},
        {"input_modalities", image_options_.enabled ? Json::array({"text", "image"}) : Json::array({"text"})},
    };
}

Json ChatService::health_json() const {
    const SchedulerStats st = scheduler_.stats();
    return Json{
        {"status", "ok"},
        {"model", model_id_},
        {"waiting", st.waiting},
        {"running", st.running},
        {"max_queue", st.max_queue},
    };
}

Json ChatService::live_stats_json() const {
    LiveStats live = engine_.live_stats();
    if (!model_id_.empty()) live.model_id = model_id_;
    if (live.max_ctx_tokens <= 0) live.max_ctx_tokens = max_model_len_;
    return stats_json(live, scheduler_.stats());
}

void ChatService::handle_completions(const httplib::Request& req, httplib::Response& res) {
    if (!req.has_header("Content-Length") && !req.has_header("Transfer-Encoding")) {
        res.set_header("Connection", "close");
        send_error(res, 411, "Content-Length required");
        return;
    }

    ChatRequest parsed;
    try {
        Json body;
        try {
            body = Json::parse(req.body);
        } catch (const Json::parse_error& e) {
            send_error(res, 400, std::string("invalid JSON body: ") + e.what());
            return;
        }
        if (!body.is_object()) throw BadRequest("request body must be a JSON object");
        parsed = parse_request(body, fmt_, max_model_len_, sampling_defaults_, image_options_);
    } catch (const BadRequest& e) {
        send_error(res, e.status, e.what(), e.param);
        return;
    } catch (const text::ChatError& e) {
        send_error(res, 400, e.what(), e.param);
        return;
    } catch (const std::exception& e) {
        log::error(std::string("completions error: ") + e.what());
        send_error(res, 500, std::string("internal error: ") + e.what());
        return;
    }

    try {
        complete(req, res, std::move(parsed));
    } catch (const std::exception& e) {
        log::error(std::string("completions error: ") + e.what());
        send_error(res, 500, std::string("internal error: ") + e.what());
    }
}

void ChatService::complete(const httplib::Request& req, httplib::Response& res, ChatRequest request) {
    auto job = std::make_shared<Job>(std::move(request.prompt_ids), request.max_new_tokens,
                                     request.sampling, std::move(request.images));
    if (!scheduler_.submit(job)) {
        res.set_header("Retry-After", "1");
        send_error(res, 503, "server busy: request queue is full");
        return;
    }

    text::StreamOptions stream_opts;
    stream_opts.stop = std::move(request.stop);
    stream_opts.accumulate = !request.stream;
    stream_opts.tool_param_types = std::move(request.tool_param_types);
    text::StreamParser parser = fmt_.parser(request.prefill_ids, std::move(stream_opts));
    auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), request.stream,
                                        request.include_usage);
    const std::optional<Clock::time_point> deadline =
        request_timeout_s_ > 0.0
            ? std::optional<Clock::time_point>(
                  x->job->submitted_at +
                  std::chrono::duration_cast<Clock::duration>(
                      std::chrono::duration<double>(request_timeout_s_)))
            : std::nullopt;

    if (!x->stream) {
        try {
            pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {},
                 deadline);
        } catch (const ClientDisconnected&) {
            scheduler_.withdraw(x->job);
            log_disconnect(*x);
            res.set_header("Connection", "close");
            send_error(res, 500, "client disconnected");
            return;
        } catch (const RequestTimedOut&) {
            scheduler_.withdraw(x->job);
            log_timeout(*x);
            send_error(res, 504, "request timed out");
            return;
        } catch (...) {
            scheduler_.withdraw(x->job);
            throw;
        }
        log_completion(*x);
        if (x->failure.has_value()) {
            send_error(res, 500, *x->failure);
            return;
        }
        const text::Completion result = x->parser.result();
        send_json(res, 200,
                  completion_json(x->job->id, x->created, model_id_, result,
                                  static_cast<int>(x->job->prompt_ids.size()), x->parser.num_tokens(),
                                  x->job->reused_tokens()));
        return;
    }

    auto state = std::make_shared<StreamState>(std::move(x));
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, state, deadline](std::size_t, httplib::DataSink& sink) -> bool {
            try {
                if (state->started.exchange(true, std::memory_order_acq_rel)) {
                    sink.done();
                    return true;
                }
                Exchange& ex = *state->x;
                SseTransport transport(sink, state->cancelled);
                try {
                    transport.write(sse_frame(dump(chunk_json(
                        ex.job->id, ex.created, model_id_, Json{{"role", "assistant"}, {"content", ""}},
                        std::nullopt, ex.include_usage))));
                    pump(ex, [&] { return transport.poll(); },
                         [&](std::vector<text::Delta>& deltas) {
                             for (const text::Delta& d : text::merge_deltas(deltas)) {
                                 transport.write(sse_frame(dump(chunk_json(
                                     ex.job->id, ex.created, model_id_, delta_json(d), std::nullopt,
                                     ex.include_usage, ex.parser.num_tokens()))));
                             }
                         },
                         deadline);
                } catch (const ClientDisconnected&) {
                    scheduler_.withdraw(ex.job);
                    log_disconnect(ex);
                    return false;
                } catch (const RequestTimedOut&) {
                    scheduler_.withdraw(ex.job);
                    log_timeout(ex);
                    try {
                        transport.write(sse_frame(dump(error_body(504, "request timed out"))));
                        transport.write(sse_frame("[DONE]"));
                    } catch (const ClientDisconnected&) {
                        return false;
                    }
                    sink.done();
                    return true;
                }
                log_completion(ex);
                try {
                    if (ex.failure.has_value()) {
                        transport.write(sse_frame(dump(error_body(500, *ex.failure))));
                    } else {
                        transport.write(sse_frame(dump(chunk_json(
                            ex.job->id, ex.created, model_id_, Json::object(), ex.parser.finish_reason(),
                            ex.include_usage, ex.parser.num_tokens()))));
                        if (ex.include_usage) {
                            transport.write(sse_frame(dump(usage_chunk_json(
                                ex.job->id, ex.created, model_id_,
                                static_cast<int>(ex.job->prompt_ids.size()), ex.parser.num_tokens(),
                                ex.job->reused_tokens()))));
                        }
                    }
                    transport.write(sse_frame("[DONE]"));
                } catch (const ClientDisconnected&) {
                    return false;
                }
                sink.done();
                return true;
            } catch (const std::exception& e) {
                state->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(state->x->job);
                log::error(std::string("sse stream error: ") + e.what());
                return false;
            } catch (...) {
                state->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(state->x->job);
                log::error("sse stream error: unknown exception");
                return false;
            }
        },
        [this, state](bool success) {
            if (!success || !state->started.load(std::memory_order_acquire)) {
                scheduler_.withdraw(state->x->job);
            }
        });
}

}  // namespace seppia::serve
