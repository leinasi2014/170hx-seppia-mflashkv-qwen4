#include "engine/host/scheduler.h"

#include "core/host/log.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <random>
#include <span>
#include <string>
#include <utility>

namespace seppia {
namespace {

std::string random_hex32() {
    thread_local std::mt19937_64 rng{
        std::random_device{}() ^ (static_cast<uint64_t>(std::random_device{}()) << 32)};
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(rng()),
                  static_cast<unsigned long long>(rng()));
    return std::string(buf, 32);
}

}  // namespace

Job::Job(std::vector<int32_t>&& prompt_ids_in, int max_new_tokens_in, Sampling sampling_in,
         std::vector<PromptImage>&& images_in, std::string prompt_text_in)
    : id("chatcmpl-" + random_hex32()),
      prompt_ids(std::move(prompt_ids_in)),
      images(std::move(images_in)),
      prompt_text(std::move(prompt_text_in)),
      max_new_tokens(max_new_tokens_in),
      sampling(sampling_in),
      submitted_at(Clock::now()) {}

std::optional<Clock::time_point> Job::started_at() const {
    std::lock_guard lock(mu_);
    return started_at_;
}

std::optional<GenerateStats> Job::stats() const {
    std::lock_guard lock(mu_);
    return stats_;
}

JobBatch Job::take(Clock::duration timeout) {
    std::unique_lock lock(mu_);
    cv_.wait_for(lock, timeout, [&] { return !tokens_.empty() || failure_.has_value() || end_; });
    JobBatch batch;
    batch.tokens.assign(tokens_.begin(), tokens_.end());
    tokens_.clear();
    batch.failure = std::exchange(failure_, std::nullopt);
    batch.end = std::exchange(end_, false);
    return batch;
}

void Job::mark_started() {
    std::lock_guard lock(mu_);
    started_at_ = Clock::now();
}

void Job::push(const std::vector<int32_t>& tokens) {
    if (tokens.empty()) return;
    {
        std::lock_guard lock(mu_);
        tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    }
    cv_.notify_all();
}

void Job::record_stats(const GenerateStats& stats) {
    reused_tokens_.store(stats.reused_tokens, std::memory_order_release);
    std::lock_guard lock(mu_);
    stats_ = stats;
}

void Job::fail(std::string message) {
    {
        std::lock_guard lock(mu_);
        failure_ = std::move(message);
    }
    cv_.notify_all();
}

void Job::finish() {
    {
        std::lock_guard lock(mu_);
        end_ = true;
    }
    cv_.notify_all();
}

Scheduler::Scheduler(Engine& engine, std::vector<int32_t> stop_ids, int max_queue,
                     FinishCallback on_finished)
    : engine_(engine),
      stop_list_(std::move(stop_ids)),
      stop_set_(stop_list_.begin(), stop_list_.end()),
      max_queue_(std::max(0, max_queue)),
      on_finished_(std::move(on_finished)),
      worker_([this] { worker_loop(); }) {}

Scheduler::~Scheduler() { close(); }

bool Scheduler::submit(std::shared_ptr<Job> job) {
    if (!job) return false;
    {
        std::lock_guard lock(mu_);
        const int in_flight = static_cast<int>(waiting_.size()) + (active_ != nullptr ? 1 : 0);
        if (closed_ || in_flight >= 1 + max_queue_) return false;
        waiting_.push_back(std::move(job));
    }
    cv_.notify_all();
    return true;
}

void Scheduler::withdraw(const std::shared_ptr<Job>& job) {
    if (!job) return;
    job->cancel();
    bool removed = false;
    {
        std::lock_guard lock(mu_);
        auto it = std::find(waiting_.begin(), waiting_.end(), job);
        if (it != waiting_.end()) {
            waiting_.erase(it);
            removed = true;
        }
    }
    if (removed) job->finish();
}

SchedulerStats Scheduler::stats() const {
    std::lock_guard lock(mu_);
    return SchedulerStats{
        static_cast<int>(waiting_.size()),
        active_ != nullptr,
        max_queue_,
    };
}

void Scheduler::close() {
    {
        std::lock_guard lock(mu_);
        closed_ = true;
        for (auto& job : waiting_) {
            job->cancel();
            job->fail("server shutting down");
            job->finish();
        }
        waiting_.clear();
        if (active_) active_->cancel();
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void Scheduler::worker_loop() {
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] { return !waiting_.empty() || closed_; });
            if (closed_) return;
            job = waiting_.front();
            waiting_.pop_front();
            active_ = job;
        }
        run_job(*job);
        job->finish();
        {
            std::lock_guard lock(mu_);
            active_.reset();
        }
    }
}

void Scheduler::run_job(Job& job) {
    if (job.is_cancelled() || job.is_stopped()) return;
    job.mark_started();

    int emitted = 0;
    std::vector<int32_t> batch;
    std::vector<int32_t> generated;
    if (on_finished_ && !job.prompt_text.empty() && job.max_new_tokens > 0) {
        generated.reserve(static_cast<std::size_t>(std::min(job.max_new_tokens, 4096)));
    }
    const auto on_tokens = [&](std::span<const int32_t> tokens) -> bool {
        if (on_finished_ && !job.prompt_text.empty()) {
            generated.insert(generated.end(), tokens.begin(), tokens.end());
        }
        batch.clear();
        bool keep_going = true;
        for (int32_t tok : tokens) {
            if (job.is_cancelled() || job.is_stopped()) {
                keep_going = false;
                break;
            }
            batch.push_back(tok);
            ++emitted;
            if (stop_set_.contains(tok) || emitted >= job.max_new_tokens || job.is_cancelled() ||
                job.is_stopped()) {
                keep_going = false;
                break;
            }
        }
        job.push(batch);
        return keep_going;
    };

    try {
        const Prompt prompt{job.prompt_ids, job.images};
        const GenerateStats st = engine_.generate(
            prompt, job.max_new_tokens, job.sampling, stop_list_, on_tokens, job.cancel_token(),
            &job.reused_tokens_);
        job.record_stats(st);
        if (on_finished_ && !job.prompt_text.empty() && st.finish == FinishReason::stop &&
            st.drafter_synced && st.materialized_tokens > 0 &&
            static_cast<std::size_t>(st.materialized_tokens) <= generated.size()) {
            on_finished_(job, st,
                         std::span<const int32_t>(generated.data(),
                                                  static_cast<std::size_t>(st.materialized_tokens)));
        }
        char fields[256];
        std::snprintf(fields, sizeof(fields),
                      "id=%s reuse=%.*s reused=%d prefilled=%d generated=%d prefill_s=%.3f decode_s=%.3f",
                      job.id.c_str(),
                      static_cast<int>(name_of(st.reuse).size()), name_of(st.reuse).data(),
                      st.reused_tokens, st.prompt_tokens - st.reused_tokens, st.generated_tokens,
                      st.prefill_s, st.decode_s);
        log::emit("request", fields);
    } catch (const std::exception& e) {
        log::error(std::string("generation failed: ") + e.what());
        job.fail(std::string("generation failed: ") + e.what());
    } catch (...) {
        log::error("generation failed: unknown exception");
        job.fail("generation failed: unknown exception");
    }
}

}  // namespace seppia
