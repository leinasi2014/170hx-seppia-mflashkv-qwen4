#include "seppia/tier.h"

#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "core/host/perf.h"
#include "tier/cuda/internal.h"
#include "tier/host/slab.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seppia::tier {
namespace {

constexpr uint64_t k_spill_id_bit = uint64_t{1} << 63;

constexpr bool is_spill_id(uint64_t id) noexcept { return (id & k_spill_id_bit) != 0; }
constexpr uint64_t wrap_spill_id(uint64_t id) noexcept { return id | k_spill_id_bit; }
constexpr uint64_t unwrap_spill_id(uint64_t id) noexcept { return id & ~k_spill_id_bit; }

class HostRam final : public Store {
  public:
    HostRam(std::size_t budget_bytes, std::unique_ptr<Store> spill_tier)
        : slab_(budget_bytes), spill_tier_(std::move(spill_tier)) {
        auto pinned = cuda::try_pin(budget_bytes);
        if (!pinned) {
            throw std::runtime_error("tier::HostRam: failed to allocate " +
                                     std::to_string(budget_bytes) + " bytes within RAM budget");
        }
        pinned_ = std::move(*pinned);
    }

    ~HostRam() noexcept override {
        std::lock_guard lock(mu_);
        for (auto& [id, ev] : events_) ev.sync_noexcept();
        events_.clear();
    }

    Kind kind() const noexcept override {
        return spill_tier_ ? Kind::host_and_disk : Kind::host_ram;
    }

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt,
                                           int min_tokens) const override {
        std::lock_guard lock(mu_);
        std::optional<PrefixMatch> best = slab_.find_prefix(prompt, min_tokens);
        if (spill_tier_) {
            if (auto disk = spill_tier_->find_prefix(prompt, min_tokens)) {
                disk->id = wrap_spill_id(disk->id);
                if (!best || disk->matched_tokens > best->matched_tokens) {
                    best = disk;
                }
            }
        }
        return best;
    }

    std::shared_ptr<const Meta> meta(uint64_t id) const override {
        std::lock_guard lock(mu_);
        if (is_spill_id(id)) {
            if (!spill_tier_) return nullptr;
            auto m = spill_tier_->meta(unwrap_spill_id(id));
            if (!m) return nullptr;
            auto tagged = std::make_shared<Meta>(*m);
            tagged->id = id;
            return tagged;
        }
        return slab_.meta(id);
    }

    std::optional<uint64_t> park(Entry entry, std::span<const ConstDeviceSpan> src,
                                 Stream stream) override {
        const std::size_t total_bytes = validate_spans(src, "HostRam", "park");
        std::lock_guard lock(mu_);

        std::vector<SlabEvicted> evicted;
        auto alloc = slab_.alloc(entry, total_bytes, &evicted);
        if (!alloc) {
            if (spill_tier_) {
                if (auto disk_id = spill_tier_->park(std::move(entry), src, stream)) {
                    return wrap_spill_id(*disk_id);
                }
            }
            return std::nullopt;
        }

        drain_and_spill_locked(evicted);
        copy_spans_d2h(pinned_.data() + alloc->offset_bytes, src, stream);

        cuda::Event ev = cuda::Event::create(cudaEventDisableTiming);
        ev.record(stream);
        events_[alloc->id] = std::move(ev);
        return alloc->id;
    }

    bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream stream) override {
        const std::size_t dst_bytes = validate_spans(dst, "HostRam", "restore");
        std::lock_guard lock(mu_);
        if (is_spill_id(id)) {
            return spill_tier_ ? spill_tier_->restore(unwrap_spill_id(id), dst, stream) : false;
        }
        const auto alloc = slab_.lookup(id);
        if (!alloc) return false;
        if (dst_bytes != alloc->payload_bytes) {
            throw std::invalid_argument("tier::HostRam::restore: dst bytes mismatch payload_bytes");
        }

        auto ev_it = events_.find(id);
        if (ev_it != events_.end()) {
            ev_it->second.wait(stream);
        }

        copy_spans_h2d(pinned_.data() + alloc->offset_bytes, dst, stream);

        if (ev_it == events_.end()) {
            cuda::Event ev = cuda::Event::create(cudaEventDisableTiming);
            ev.record(stream);
            events_[id] = std::move(ev);
        } else {
            ev_it->second.record(stream);
        }
        slab_.touch(id);
        return true;
    }

    std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob) override {
        std::lock_guard lock(mu_);
        std::vector<SlabEvicted> evicted;
        auto alloc = slab_.alloc(entry, blob.size(), &evicted);
        if (!alloc) {
            if (spill_tier_) {
                if (auto disk_id = spill_tier_->park_bytes(std::move(entry), blob)) {
                    return wrap_spill_id(*disk_id);
                }
            }
            return std::nullopt;
        }
        drain_and_spill_locked(evicted);
        if (!blob.empty()) {
            std::memcpy(pinned_.data() + alloc->offset_bytes, blob.data(), blob.size());
        }
        return alloc->id;
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        std::lock_guard lock(mu_);
        if (is_spill_id(id)) {
            return spill_tier_ ? spill_tier_->restore_bytes(unwrap_spill_id(id), out_blob) : false;
        }
        const auto alloc = slab_.lookup(id);
        if (!alloc) return false;
        if (out_blob.size() != alloc->payload_bytes) {
            throw std::invalid_argument(
                "tier::HostRam::restore_bytes: out_blob size mismatch payload_bytes");
        }
        if (auto it = events_.find(id); it != events_.end()) {
            it->second.sync();
        }
        if (alloc->payload_bytes > 0) {
            std::memcpy(out_blob.data(), pinned_.data() + alloc->offset_bytes,
                        alloc->payload_bytes);
        }
        slab_.touch(id);
        return true;
    }

    void note_skipped_park() noexcept override {
        std::lock_guard lock(mu_);
        slab_.note_skipped_park();
    }

    void remove(uint64_t id) override {
        std::lock_guard lock(mu_);
        if (is_spill_id(id)) {
            if (spill_tier_) spill_tier_->remove(unwrap_spill_id(id));
            return;
        }
        if (auto it = events_.find(id); it != events_.end()) {
            it->second.sync();
            events_.erase(it);
        }
        (void)slab_.free(id);
    }

    void clear() override {
        std::lock_guard lock(mu_);
        for (auto& [id, ev] : events_) ev.sync();
        events_.clear();
        (void)slab_.clear();
        if (spill_tier_) spill_tier_->clear();
    }

    Stats stats() const override {
        std::lock_guard lock(mu_);
        Stats s{};
        s.host = slab_.usage();
        if (spill_tier_) s.disk = spill_tier_->stats().disk;
        return s;
    }

  private:
    void drain_and_spill_locked(const std::vector<SlabEvicted>& evicted) {
        for (const SlabEvicted& ev : evicted) {
            if (auto it = events_.find(ev.id); it != events_.end()) {
                it->second.sync();
                events_.erase(it);
            }
            if (!ev.superseded) {
                perf::state().note("tier_lru_evict", "host KV parking evicted LRU conversation");
                if (spill_tier_ && ev.meta) {
                    const std::span<const std::byte> slice(pinned_.data() + ev.offset_bytes,
                                                           ev.payload_bytes);
                    (void)spill_tier_->park_bytes(ev.meta->entry, slice);
                }
            }
        }
    }

    mutable std::mutex mu_;
    cuda::PinnedHost pinned_;
    Slab slab_;
    std::unordered_map<uint64_t, cuda::Event> events_;
    std::unique_ptr<Store> spill_tier_;
};

}  // namespace

std::unique_ptr<Store> make_host_ram(std::size_t budget_bytes, std::unique_ptr<Store> spill_tier) {
    return std::make_unique<HostRam>(budget_bytes, std::move(spill_tier));
}

}  // namespace seppia::tier
