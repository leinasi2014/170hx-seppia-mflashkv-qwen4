#pragma once

#include "core/cuda/check.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <optional>
#include <stdexcept>

namespace seppia::cuda {

template <class T, int Slots = 16>
class DeviceCache {
  public:
    template <class Init>
    const T& get(Init&& init) {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        if (device < 0 || device >= Slots) {
            throw std::out_of_range("cuda::DeviceCache: device index out of range");
        }
        const auto d = static_cast<std::size_t>(device);
        if (!ready_[d].load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(mu_);
            if (!ready_[d].load(std::memory_order_relaxed)) {
                values_[d].emplace(init());
                ready_[d].store(true, std::memory_order_release);
            }
        }
        return *values_[d];
    }

  private:
    std::mutex mu_;
    std::array<std::atomic<bool>, Slots> ready_{};
    std::array<std::optional<T>, Slots> values_{};
};

}  // namespace seppia::cuda
