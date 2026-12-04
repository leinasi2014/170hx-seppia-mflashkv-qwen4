#pragma once

#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>

namespace seppia::cuda {

inline constexpr int k_max_devices = 16;

int current_device();
int device_count();

class ScopedDevice {
  public:
    explicit ScopedDevice(int device);
    ~ScopedDevice() noexcept;

    ScopedDevice(const ScopedDevice&) = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;

  private:
    int previous_ = 0;
    bool switched_ = false;
};

enum class PeerMode : uint8_t { auto_pick, direct, bounce };

bool enable_peer_access(int a, int b);
bool peer_enabled(int src, int dst) noexcept;

class PeerLink {
  public:
    static constexpr std::size_t k_slot_count = 2;
    static constexpr std::size_t k_default_slot_bytes = std::size_t{4} << 20;

    PeerLink() noexcept = default;
    PeerLink(int src_device, int dst_device, std::size_t slot_bytes = k_default_slot_bytes,
             PeerMode mode = PeerMode::auto_pick);
    ~PeerLink() noexcept;

    PeerLink(const PeerLink&) = delete;
    PeerLink& operator=(const PeerLink&) = delete;
    PeerLink(PeerLink&&) noexcept;
    PeerLink& operator=(PeerLink&&) noexcept;

    void copy(const void* src, void* dst, std::size_t bytes, Stream src_stream,
              Stream dst_stream);

    bool direct() const noexcept { return direct_; }
    int src_device() const noexcept { return src_device_; }
    int dst_device() const noexcept { return dst_device_; }
    explicit operator bool() const noexcept { return src_device_ != dst_device_; }

  private:
    void copy_direct(const void* src, void* dst, std::size_t bytes, Stream src_stream,
                     Stream dst_stream);
    void copy_bounce(const void* src, void* dst, std::size_t bytes, Stream src_stream,
                     Stream dst_stream);
    void release() noexcept;

    int src_device_ = 0;
    int dst_device_ = 0;
    bool direct_ = false;
    std::size_t slot_bytes_ = 0;
    std::size_t next_slot_ = 0;
    std::array<PinnedHost, k_slot_count> slot_{};
    std::array<Event, k_slot_count> d2h_done_{};
    std::array<Event, k_slot_count> h2d_done_{};
    std::array<bool, k_slot_count> in_flight_{};
    Event src_ready_{};
    Event copy_done_{};
};

}  // namespace seppia::cuda
