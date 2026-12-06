#include "engine/host/fake.h"
#include "engine/host/scheduler.h"
#include "models/common/model.h"
#include "test_support.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;

std::vector<int32_t> drain_job(Job& job, std::optional<std::string>* out_failure = nullptr) {
    std::vector<int32_t> tokens;
    for (;;) {
        JobBatch b = job.take(std::chrono::milliseconds(200));
        tokens.insert(tokens.end(), b.tokens.begin(), b.tokens.end());
        if (b.failure.has_value() && out_failure != nullptr) *out_failure = std::move(b.failure);
        if (b.end) break;
    }
    return tokens;
}

void test_zero_copy_prompt_move() {
    std::vector<int32_t> prompt(65536, 42);
    const int32_t* original_ptr = prompt.data();
    auto job = std::make_shared<Job>(std::move(prompt), 16, Sampling{});
    SEPPIA_TEST_EQ(job->prompt_ids.data(), original_ptr);
    SEPPIA_TEST_EQ(job->prompt_ids.size(), std::size_t{65536});
}

void test_fifo_and_bounded_queue() {
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool started_first = false;
    bool release_first = false;

    std::mutex order_mu;
    std::vector<int32_t> order;

    FakeConfig cfg;
    cfg.responder = [&](const Prompt& p) {
        const int32_t tag = p.ids.empty() ? -1 : p.ids[0];
        if (tag == 1) {
            std::unique_lock lk(gate_mu);
            started_first = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&] { return release_first; });
        }
        {
            std::lock_guard lk(order_mu);
            order.push_back(tag);
        }
        return std::vector<int32_t>{tag * 10, 999};
    };

    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {999}, 2);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 8, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));

    {
        std::unique_lock lk(gate_mu);
        gate_cv.wait(lk, [&] { return started_first; });
    }

    auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 8, Sampling{});
    auto j3 = std::make_shared<Job>(std::vector<int32_t>{3}, 8, Sampling{});
    auto j4 = std::make_shared<Job>(std::vector<int32_t>{4}, 8, Sampling{});

    SEPPIA_TEST_CHECK(sched.submit(j2));
    SEPPIA_TEST_CHECK(sched.submit(j3));
    SEPPIA_TEST_CHECK(!sched.submit(j4));

    const SchedulerStats st = sched.stats();
    SEPPIA_TEST_CHECK(st.running);
    SEPPIA_TEST_EQ(st.waiting, 2);
    SEPPIA_TEST_EQ(st.max_queue, 2);

    {
        std::lock_guard lk(gate_mu);
        release_first = true;
    }
    gate_cv.notify_all();

    const auto out1 = drain_job(*j1);
    const auto out2 = drain_job(*j2);
    const auto out3 = drain_job(*j3);

    SEPPIA_TEST_EQ(out1.size(), std::size_t{2});
    SEPPIA_TEST_EQ(out1[0], 10);
    SEPPIA_TEST_EQ(out2[0], 20);
    SEPPIA_TEST_EQ(out3[0], 30);

    SEPPIA_TEST_EQ(order.size(), std::size_t{3});
    SEPPIA_TEST_EQ(order[0], 1);
    SEPPIA_TEST_EQ(order[1], 2);
    SEPPIA_TEST_EQ(order[2], 3);
}

void test_mid_run_cancel_token() {
    FakeConfig cfg;
    cfg.token_delay_s = 0.015;
    cfg.default_tokens.assign(50, 77);
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 1);

    auto job = std::make_shared<Job>(std::vector<int32_t>{1, 2, 3}, 50, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(job));

    int received = 0;
    for (;;) {
        JobBatch b = job->take(std::chrono::milliseconds(100));
        received += static_cast<int>(b.tokens.size());
        if (received >= 2) sched.withdraw(job);
        if (b.end) break;
    }

    SEPPIA_TEST_CHECK(received >= 2);
    SEPPIA_TEST_CHECK(received < 50);

    const auto calls = engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(calls[0].cancelled);
    SEPPIA_TEST_CHECK(calls[0].finish == FinishReason::cancelled);
}

void test_close_fails_waiting_jobs() {
    std::mutex mu;
    std::condition_variable cv;
    bool running = false;

    FakeConfig cfg;
    cfg.token_delay_s = 0.02;
    cfg.default_tokens.assign(100, 5);
    cfg.on_start = [&] {
        std::lock_guard lk(mu);
        running = true;
        cv.notify_all();
    };
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 2);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 100, Sampling{});
    auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 100, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));
    {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return running; });
    }
    SEPPIA_TEST_CHECK(sched.submit(j2));
    sched.close();

    std::optional<std::string> err;
    (void)drain_job(*j2, &err);
    SEPPIA_TEST_CHECK(err.has_value());
    SEPPIA_TEST_CHECK(err->find("shutting down") != std::string::npos);
}

struct LegacyReusedEngine final : Engine {
    std::string_view model_id() const noexcept override { return "legacy-reused"; }
    int max_ctx_tokens() const noexcept override { return 1024; }
    bool has_vision() const noexcept override { return false; }
    LiveStats live_stats() const override { return LiveStats{}; }

    GenerateStats generate(
        const Prompt& prompt, int, const Sampling&, std::span<const int32_t>,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken,
        std::atomic<int>*) override {
        const int32_t tok = 42;
        if (on_tokens) (void)on_tokens(std::span<const int32_t>(&tok, 1));
        GenerateStats st{};
        st.prompt_tokens = static_cast<int>(prompt.ids.size());
        st.reused_tokens = 17;
        st.generated_tokens = 1;
        st.reuse = ReuseMode::checkpoint;
        st.finish = FinishReason::stop;
        return st;
    }
};

void test_reused_tokens_atomic_publication() {
    FakeConfig cfg;
    cfg.token_delay_s = 0.015;
    cfg.chunk_tokens = 1;
    int call_num = 0;
    cfg.responder = [&](const Prompt&) {
        if (call_num++ == 0) return std::vector<int32_t>{10, 20};
        return std::vector<int32_t>(200, 77);
    };

    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 2);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1, 2, 3, 4}, 8, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));
    const auto out1 = drain_job(*j1);
    SEPPIA_TEST_EQ(out1.size(), std::size_t{2});
    SEPPIA_TEST_EQ(j1->reused_tokens(), 0);

    auto j2 = std::make_shared<Job>(std::vector<int32_t>{1, 2, 3, 4, 10, 20, 30, 40}, 200, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j2));
    bool saw_mid_run_reused = false;
    for (;;) {
        JobBatch b = j2->take(std::chrono::milliseconds(100));
        if (!b.tokens.empty() && !b.end) {
            SEPPIA_TEST_CHECK(!j2->stats().has_value());
            SEPPIA_TEST_EQ(j2->reused_tokens(), 6);
            saw_mid_run_reused = true;
            sched.withdraw(j2);
        }
        if (b.end) break;
    }
    SEPPIA_TEST_CHECK(saw_mid_run_reused);
    SEPPIA_TEST_EQ(j2->reused_tokens(), 6);

    LegacyReusedEngine legacy;
    Scheduler legacy_sched(legacy, {}, 1);
    auto j3 = std::make_shared<Job>(std::vector<int32_t>(32, 1), 8, Sampling{});
    SEPPIA_TEST_CHECK(legacy_sched.submit(j3));
    const auto out3 = drain_job(*j3);
    SEPPIA_TEST_EQ(out3.size(), std::size_t{1});
    SEPPIA_TEST_EQ(j3->reused_tokens(), 17);
}

void test_finish_reason_separation() {
    static_assert(models::finish_reason_of(false, false, false, true) == FinishReason::stop);
    static_assert(models::finish_reason_of(false, true, false, true) == FinishReason::stop);
    static_assert(models::finish_reason_of(false, true, true, true) == FinishReason::stop);
    static_assert(models::finish_reason_of(false, false, true, true) == FinishReason::length);
    static_assert(models::finish_reason_of(false, false, true, false) == FinishReason::length);
    static_assert(models::finish_reason_of(false, false, false, false) == FinishReason::ctx_limit);
    static_assert(models::finish_reason_of(true, false, false, true) == FinishReason::cancelled);
    static_assert(models::finish_reason_of(true, true, false, true) == FinishReason::cancelled);
    static_assert(models::finish_reason_of(true, false, true, true) == FinishReason::cancelled);

    FakeConfig direct_cfg;
    direct_cfg.chunk_tokens = 1;
    direct_cfg.default_tokens.assign(20, 42);
    FakeEngine direct_engine(std::move(direct_cfg));
    const std::vector<int32_t> prompt_ids{1, 2, 3};
    const Prompt prompt{prompt_ids, {}};

    int seen = 0;
    const GenerateStats stop_st = direct_engine.generate(
        prompt, 20, Sampling{}, {},
        [&](std::span<const int32_t> chunk) {
            seen += static_cast<int>(chunk.size());
            return seen < 3;
        });
    SEPPIA_TEST_EQ(seen, 3);
    SEPPIA_TEST_CHECK(stop_st.finish == FinishReason::stop);
    SEPPIA_TEST_CHECK(direct_engine.live_stats().last_request.finish == FinishReason::stop);
    SEPPIA_TEST_CHECK(!direct_engine.calls().back().cancelled);

    const GenerateStats len_st = direct_engine.generate(
        prompt, 5, Sampling{}, {}, [](std::span<const int32_t>) { return true; });
    SEPPIA_TEST_EQ(len_st.generated_tokens, 5);
    SEPPIA_TEST_CHECK(len_st.finish == FinishReason::length);
    SEPPIA_TEST_CHECK(direct_engine.live_stats().last_request.finish == FinishReason::length);

    std::atomic<bool> cancel_flag{false};
    int seen_cancel = 0;
    const GenerateStats cancel_st = direct_engine.generate(
        prompt, 20, Sampling{}, {},
        [&](std::span<const int32_t> chunk) {
            seen_cancel += static_cast<int>(chunk.size());
            if (seen_cancel >= 2) cancel_flag.store(true, std::memory_order_release);
            return !cancel_flag.load(std::memory_order_acquire);
        },
        CancelToken{&cancel_flag});
    SEPPIA_TEST_EQ(seen_cancel, 2);
    SEPPIA_TEST_CHECK(cancel_st.finish == FinishReason::cancelled);
    SEPPIA_TEST_CHECK(direct_engine.live_stats().last_request.finish == FinishReason::cancelled);
    SEPPIA_TEST_CHECK(direct_engine.calls().back().cancelled);

    FakeConfig sched_cfg;
    sched_cfg.token_delay_s = 0.005;
    sched_cfg.chunk_tokens = 1;
    sched_cfg.default_tokens.assign(40, 77);
    FakeEngine sched_engine(std::move(sched_cfg));
    Scheduler sched(sched_engine, {999}, 2);

    auto stop_job = std::make_shared<Job>(std::vector<int32_t>{1, 2}, 40, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(stop_job));
    int stop_received = 0;
    for (;;) {
        JobBatch b = stop_job->take(std::chrono::milliseconds(100));
        stop_received += static_cast<int>(b.tokens.size());
        if (stop_received >= 3) stop_job->stop();
        if (b.end) break;
    }
    SEPPIA_TEST_CHECK(stop_received >= 3 && stop_received < 40);
    SEPPIA_TEST_CHECK(sched_engine.calls().back().finish == FinishReason::stop);
    SEPPIA_TEST_CHECK(!sched_engine.calls().back().cancelled);
    SEPPIA_TEST_CHECK(sched_engine.live_stats().last_request.finish == FinishReason::stop);

    auto len_job = std::make_shared<Job>(std::vector<int32_t>{1, 2}, 4, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(len_job));
    const auto len_out = drain_job(*len_job);
    SEPPIA_TEST_EQ(len_out.size(), std::size_t{4});
    SEPPIA_TEST_CHECK(sched_engine.calls().back().finish == FinishReason::length);
    SEPPIA_TEST_CHECK(!sched_engine.calls().back().cancelled);
    SEPPIA_TEST_CHECK(sched_engine.live_stats().last_request.finish == FinishReason::length);

    auto cancel_job = std::make_shared<Job>(std::vector<int32_t>{1, 2}, 40, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(cancel_job));
    int cancel_received = 0;
    for (;;) {
        JobBatch b = cancel_job->take(std::chrono::milliseconds(100));
        cancel_received += static_cast<int>(b.tokens.size());
        if (cancel_received >= 2) sched.withdraw(cancel_job);
        if (b.end) break;
    }
    SEPPIA_TEST_CHECK(cancel_received >= 2 && cancel_received < 40);
    SEPPIA_TEST_CHECK(sched_engine.calls().back().finish == FinishReason::cancelled);
    SEPPIA_TEST_CHECK(sched_engine.calls().back().cancelled);
    SEPPIA_TEST_CHECK(sched_engine.live_stats().last_request.finish == FinishReason::cancelled);
}

}  // namespace

int main() {
    return seppia::test::run("engine_scheduler", [] {
        test_zero_copy_prompt_move();
        test_fifo_and_bounded_queue();
        test_mid_run_cancel_token();
        test_close_fails_waiting_jobs();
        test_reused_tokens_atomic_publication();
        test_finish_reason_separation();
    });
}
