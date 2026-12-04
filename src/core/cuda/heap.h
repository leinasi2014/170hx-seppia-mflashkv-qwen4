#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace seppia::cuda {

class Heap {
  public:
    Heap() noexcept = default;
    ~Heap() noexcept;

    Heap(const Heap&) = delete;
    Heap& operator=(const Heap&) = delete;
    Heap(Heap&& other) noexcept;
    Heap& operator=(Heap&& other) noexcept;

    void reserve(std::size_t bytes);
    void ensure_reserved();
    void grow(std::size_t target_bytes);
    void trim();
    void trim(std::size_t keep_bytes);
    void reset();
    void release() noexcept;

    void* alloc(std::size_t bytes, std::size_t align_bytes = 256);
    void* reserve_slice(std::size_t bytes, std::size_t align_bytes = 256);

    void* base() const noexcept { return reinterpret_cast<void*>(base_); }
    std::size_t mapped_bytes() const noexcept { return mapped_bytes_; }
    std::size_t used_bytes() const noexcept { return used_bytes_; }

  private:
    void* bump_alloc(std::size_t bytes, std::size_t align_bytes, bool commit, const char* op);
    void unmap_from(std::size_t keep_chunks, bool is_nothrow);

    std::uintptr_t base_ = 0;
    std::size_t reserved_bytes_ = 0;
    std::size_t mapped_bytes_ = 0;
    std::size_t used_bytes_ = 0;
    std::size_t granularity_bytes_ = 0;
    int device_ = 0;
    std::vector<unsigned long long> handles_;
    std::vector<std::size_t> chunk_bytes_;
};

}  // namespace seppia::cuda
