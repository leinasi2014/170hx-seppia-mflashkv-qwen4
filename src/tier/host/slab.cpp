#include "tier/host/slab.h"

#include "core/host/math.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace seppia::tier {

Slab::Slab(std::size_t budget_bytes, std::size_t align_bytes)
    : budget_bytes_(budget_bytes), align_bytes_(align_bytes) {
    if (!math::is_pow2(align_bytes)) {
        throw std::invalid_argument("tier::Slab: alignment must be a power of two");
    }
}

std::size_t Slab::align_size(std::size_t bytes) const noexcept {
    if (bytes == 0) return 0;
    const std::size_t mask = align_bytes_ - 1;
    if (bytes > std::size_t(-1) - mask) return std::size_t(-1);
    return (bytes + mask) & ~mask;
}

std::optional<std::size_t> Slab::find_gap(std::size_t need_bytes) const {
    if (need_bytes == 0) return std::size_t{0};
    if (need_bytes > budget_bytes_) return std::nullopt;

    std::vector<std::pair<std::size_t, std::size_t>> spans;
    spans.reserve(slots_.size());
    for (const Slot& s : slots_) {
        if (s.aligned_bytes > 0) spans.emplace_back(s.offset_bytes, s.aligned_bytes);
    }
    std::sort(spans.begin(), spans.end());

    std::size_t cursor = 0;
    for (const auto& [off, len] : spans) {
        if (off >= cursor && off - cursor >= need_bytes) return cursor;
        cursor = std::max(cursor, off + len);
    }
    if (budget_bytes_ >= cursor && budget_bytes_ - cursor >= need_bytes) return cursor;
    return std::nullopt;
}

SlabEvicted Slab::erase_at(std::size_t index, bool superseded) {
    Slot s = std::move(slots_[index]);
    slots_.erase(slots_.begin() + static_cast<std::ptrdiff_t>(index));
    used_bytes_ -= s.aligned_bytes;
    return SlabEvicted{
        s.id,
        s.offset_bytes,
        s.meta ? s.meta->payload_bytes : 0,
        s.aligned_bytes,
        std::move(s.meta),
        superseded,
    };
}

std::optional<SlabAllocation> Slab::alloc(Entry& entry, std::size_t payload_bytes,
                                          std::vector<SlabEvicted>* evicted_out) {
    const std::size_t need_bytes = align_size(payload_bytes);
    if (need_bytes > budget_bytes_) return std::nullopt;

    for (std::size_t i = slots_.size(); i > 0; --i) {
        const std::size_t idx = i - 1;
        const auto& existing_tokens = slots_[idx].meta->entry.tokens;
        const bool is_exact = existing_tokens == entry.tokens;
        const bool is_strict_prefix =
            existing_tokens.size() < entry.tokens.size() &&
            std::equal(existing_tokens.begin(), existing_tokens.end(), entry.tokens.begin());
        if (is_exact || is_strict_prefix) {
            SlabEvicted ev = erase_at(idx, true);
            if (evicted_out) evicted_out->push_back(std::move(ev));
        }
    }

    std::optional<std::size_t> gap = find_gap(need_bytes);
    while (!gap) {
        auto ev = evict_lru();
        if (!ev) return std::nullopt;
        if (evicted_out) evicted_out->push_back(std::move(*ev));
        gap = find_gap(need_bytes);
    }

    const uint64_t id = next_id_++;
    auto meta = std::make_shared<const Meta>(Meta{
        id,
        std::move(entry),
        payload_bytes,
        Location::host_ram,
    });
    slots_.push_back(Slot{id, *gap, need_bytes, ++clock_, meta});
    used_bytes_ += need_bytes;
    bytes_written_ += static_cast<uint64_t>(payload_bytes);
    ++park_ops_;
    return SlabAllocation{id, *gap, payload_bytes, need_bytes, std::move(meta)};
}

std::optional<SlabEvicted> Slab::free(uint64_t id) {
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].id == id) return erase_at(i, false);
    }
    return std::nullopt;
}

std::optional<SlabEvicted> Slab::evict_lru() {
    if (slots_.empty()) return std::nullopt;
    std::size_t best = 0;
    for (std::size_t i = 1; i < slots_.size(); ++i) {
        if (slots_[i].last_used_tick < slots_[best].last_used_tick) best = i;
    }
    return erase_at(best, false);
}

std::vector<SlabEvicted> Slab::clear() {
    std::vector<SlabEvicted> out;
    out.reserve(slots_.size());
    for (Slot& s : slots_) {
        out.push_back(SlabEvicted{
            s.id,
            s.offset_bytes,
            s.meta ? s.meta->payload_bytes : 0,
            s.aligned_bytes,
            std::move(s.meta),
            false,
        });
    }
    slots_.clear();
    used_bytes_ = 0;
    return out;
}

std::optional<PrefixMatch> Slab::find_prefix(std::span<const int32_t> prompt,
                                             int min_tokens) const {
    const std::size_t min_len = min_tokens > 0 ? static_cast<std::size_t>(min_tokens) : 0;
    const Slot* best = nullptr;
    for (const Slot& s : slots_) {
        const auto& toks = s.meta->entry.tokens;
        if (toks.size() < min_len || toks.size() >= prompt.size()) continue;
        if (best && toks.size() <= best->meta->entry.tokens.size()) continue;
        if (std::equal(toks.begin(), toks.end(), prompt.begin())) {
            best = &s;
        }
    }
    if (!best) return std::nullopt;
    return PrefixMatch{
        best->id,
        static_cast<int>(best->meta->entry.tokens.size()),
        Location::host_ram,
    };
}

std::optional<SlabAllocation> Slab::lookup(uint64_t id) const {
    for (const Slot& s : slots_) {
        if (s.id == id) {
            return SlabAllocation{
                s.id,
                s.offset_bytes,
                s.meta ? s.meta->payload_bytes : 0,
                s.aligned_bytes,
                s.meta,
            };
        }
    }
    return std::nullopt;
}

std::shared_ptr<const Meta> Slab::meta(uint64_t id) const {
    for (const Slot& s : slots_) {
        if (s.id == id) return s.meta;
    }
    return nullptr;
}

void Slab::touch(uint64_t id) {
    for (Slot& s : slots_) {
        if (s.id == id) {
            s.last_used_tick = ++clock_;
            bytes_read_ += static_cast<uint64_t>(s.meta ? s.meta->payload_bytes : 0);
            ++restore_ops_;
            return;
        }
    }
}

Usage Slab::usage() const noexcept {
    return Usage{
        static_cast<int>(slots_.size()),
        used_bytes_,
        budget_bytes_,
        bytes_written_,
        bytes_read_,
        park_ops_,
        restore_ops_,
        skipped_parks_,
    };
}

}  // namespace seppia::tier
