#include "core/cuda/peer.h"

#include "core/cuda/check.h"
#include "core/host/os.h"
#include "core/host/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::cuda {
namespace {

enum class PeerState : int8_t { unknown = 0, enabled = 1, unsupported = -1 };

struct PeerTable {
    std::mutex mu;
    std::array<std::array<PeerState, k_max_devices>, k_max_devices> state{};
};

PeerTable& table() {
    static PeerTable t;
    return t;
}

void require_device(int device, const char* what) {
    if (device < 0 || device >= k_max_devices || device >= device_count()) {
        throw std::out_of_range(std::string("cuda::peer: ") + what + " device index out of range");
    }
}

PeerState enable_one_way(int from, int to) {
    int can = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can, from, to));
    if (can == 0) return PeerState::unsupported;
    const ScopedDevice guard(from);
    const cudaError_t err = cudaDeviceEnablePeerAccess(to, 0);
    if (err == cudaSuccess || err == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
        return PeerState::enabled;
    }
    (void)cudaGetLastError();
    return PeerState::unsupported;
}

PeerMode resolve_mode(PeerMode requested) {
    if (requested != PeerMode::auto_pick) return requested;
    const std::string v = env::str("SEPPIA_PEER");
    if (v == "direct") return PeerMode::direct;
    if (v == "bounce") return PeerMode::bounce;
    return PeerMode::auto_pick;
}

}  // namespace

int current_device() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    return device;
}

int device_count() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    return count;
}

ScopedDevice::ScopedDevice(int device) {
    previous_ = current_device();
    if (previous_ != device) {
        CUDA_CHECK(cudaSetDevice(device));
        switched_ = true;
    }
}

ScopedDevice::~ScopedDevice() noexcept {
    if (switched_) (void)cudaSetDevice(previous_);
}

bool enable_peer_access(int a, int b) {
    require_device(a, "first");
    require_device(b, "second");
    if (a == b) return true;
    PeerTable& t = table();
    std::lock_guard<std::mutex> lock(t.mu);
    auto resolve = [&](int from, int to) {
        PeerState& s = t.state[static_cast<std::size_t>(from)][static_cast<std::size_t>(to)];
        if (s == PeerState::unknown) s = enable_one_way(from, to);
        return s == PeerState::enabled;
    };
    const bool ab = resolve(a, b);
    const bool ba = resolve(b, a);
    if (!(ab && ba)) {
        perf::state().note("peer_access_unavailable",
                           "cudaDeviceCanAccessPeer/EnablePeerAccess failed; staging via host");
    }
    return ab && ba;
}

bool peer_enabled(int src, int dst) noexcept {
    if (src < 0 || dst < 0 || src >= k_max_devices || dst >= k_max_devices) return false;
    PeerTable& t = table();
    std::lock_guard<std::mutex> lock(t.mu);
    return t.state[static_cast<std::size_t>(dst)][static_cast<std::size_t>(src)] ==
           PeerState::enabled;
}

PeerLink::PeerLink(int src_device, int dst_device, std::size_t slot_bytes, PeerMode mode)
    : src_device_(src_device), dst_device_(dst_device), slot_bytes_(slot_bytes) {
    require_device(src_device, "source");
    require_device(dst_device, "destination");
    if (src_device == dst_device) {
        throw std::invalid_argument("cuda::PeerLink: source and destination must differ");
    }
    if (slot_bytes == 0) throw std::invalid_argument("cuda::PeerLink: slot_bytes must be nonzero");

    const PeerMode resolved = resolve_mode(mode);
    direct_ = resolved != PeerMode::bounce && enable_peer_access(src_device, dst_device);
    if (resolved == PeerMode::direct && !direct_) {
        throw std::runtime_error("cuda::PeerLink: direct peer access unavailable between devices " +
                                 std::to_string(src_device) + " and " +
                                 std::to_string(dst_device));
    }
    {
        const ScopedDevice guard(src_device_);
        src_ready_ = Event::create();
    }
    {
        const ScopedDevice guard(dst_device_);
        copy_done_ = Event::create();
    }
    if (direct_) return;

    perf::state().note("peer_bounce", "p2p disabled or unavailable; D2H->event->H2D via pinned host");
    for (std::size_t i = 0; i < k_slot_count; ++i) {
        auto pinned = try_pin(slot_bytes_);
        if (pinned) {
            slot_[i] = std::move(*pinned);
        } else {
            slot_[i] = PinnedHost::unpinned(slot_bytes_);
            perf::state().note("peer_bounce_pageable", "pinned host slot unavailable; pageable copy");
        }
        {
            const ScopedDevice guard(src_device_);
            d2h_done_[i] = Event::create();
        }
        {
            const ScopedDevice guard(dst_device_);
            h2d_done_[i] = Event::create();
        }
    }
}

PeerLink::~PeerLink() noexcept { release(); }

void PeerLink::release() noexcept {
    for (std::size_t i = 0; i < k_slot_count; ++i) {
        if (in_flight_[i]) h2d_done_[i].sync_noexcept();
        in_flight_[i] = false;
    }
    if (copy_done_) copy_done_.sync_noexcept();
}

PeerLink::PeerLink(PeerLink&& other) noexcept
    : src_device_(other.src_device_),
      dst_device_(other.dst_device_),
      direct_(other.direct_),
      slot_bytes_(other.slot_bytes_),
      next_slot_(other.next_slot_),
      slot_(std::move(other.slot_)),
      d2h_done_(std::move(other.d2h_done_)),
      h2d_done_(std::move(other.h2d_done_)),
      in_flight_(other.in_flight_),
      src_ready_(std::move(other.src_ready_)),
      copy_done_(std::move(other.copy_done_)) {
    other.in_flight_ = {};
    other.dst_device_ = other.src_device_;
}

PeerLink& PeerLink::operator=(PeerLink&& other) noexcept {
    if (this != &other) {
        release();
        src_device_ = other.src_device_;
        dst_device_ = other.dst_device_;
        direct_ = other.direct_;
        slot_bytes_ = other.slot_bytes_;
        next_slot_ = other.next_slot_;
        slot_ = std::move(other.slot_);
        d2h_done_ = std::move(other.d2h_done_);
        h2d_done_ = std::move(other.h2d_done_);
        in_flight_ = other.in_flight_;
        src_ready_ = std::move(other.src_ready_);
        copy_done_ = std::move(other.copy_done_);
        other.in_flight_ = {};
        other.dst_device_ = other.src_device_;
    }
    return *this;
}

void PeerLink::copy(const void* src, void* dst, std::size_t bytes, Stream src_stream,
                    Stream dst_stream) {
    if (bytes == 0) return;
    if (src == nullptr || dst == nullptr) {
        throw std::invalid_argument("cuda::PeerLink::copy: null pointer");
    }
    if (!*this) throw std::logic_error("cuda::PeerLink::copy: link is empty");
    if (direct_) {
        copy_direct(src, dst, bytes, src_stream, dst_stream);
    } else {
        copy_bounce(src, dst, bytes, src_stream, dst_stream);
    }
}

void PeerLink::copy_direct(const void* src, void* dst, std::size_t bytes, Stream src_stream,
                           Stream dst_stream) {
    {
        const ScopedDevice guard(src_device_);
        src_ready_.record(src_stream);
    }
    {
        const ScopedDevice guard(dst_device_);
        src_ready_.wait(dst_stream);
        CUDA_CHECK(cudaMemcpyPeerAsync(dst, dst_device_, src, src_device_, bytes, dst_stream));
        copy_done_.record(dst_stream);
    }
    copy_done_.wait(src_stream);
}

void PeerLink::copy_bounce(const void* src, void* dst, std::size_t bytes, Stream src_stream,
                           Stream dst_stream) {
    const auto* src_bytes = static_cast<const std::byte*>(src);
    auto* dst_bytes = static_cast<std::byte*>(dst);
    for (std::size_t off = 0; off < bytes; off += slot_bytes_) {
        const std::size_t n = std::min(slot_bytes_, bytes - off);
        const std::size_t s = next_slot_;
        next_slot_ = (next_slot_ + 1) % k_slot_count;
        {
            const ScopedDevice guard(src_device_);
            if (in_flight_[s]) h2d_done_[s].wait(src_stream);
            CUDA_CHECK(cudaMemcpyAsync(slot_[s].data(), src_bytes + off, n,
                                       cudaMemcpyDeviceToHost, src_stream));
            d2h_done_[s].record(src_stream);
        }
        {
            const ScopedDevice guard(dst_device_);
            d2h_done_[s].wait(dst_stream);
            CUDA_CHECK(cudaMemcpyAsync(dst_bytes + off, slot_[s].data(), n,
                                       cudaMemcpyHostToDevice, dst_stream));
            h2d_done_[s].record(dst_stream);
        }
        in_flight_[s] = true;
    }
}

}  // namespace seppia::cuda
