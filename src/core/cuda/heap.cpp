#include "core/cuda/heap.h"

#include "core/cuda/check.h"
#include "core/host/math.h"
#include "core/host/os.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace seppia::cuda {
namespace {

struct DriverApi {
    CUresult(CUDAAPI* get_error_name)(CUresult, const char**) = nullptr;
    CUresult(CUDAAPI* mem_create)(CUmemGenericAllocationHandle*, std::size_t,
                                  const CUmemAllocationProp*, unsigned long long) = nullptr;
    CUresult(CUDAAPI* mem_map)(CUdeviceptr, std::size_t, std::size_t, CUmemGenericAllocationHandle,
                               unsigned long long) = nullptr;
    CUresult(CUDAAPI* mem_release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult(CUDAAPI* mem_set_access)(CUdeviceptr, std::size_t, const CUmemAccessDesc*,
                                      std::size_t) = nullptr;
    CUresult(CUDAAPI* mem_unmap)(CUdeviceptr, std::size_t) = nullptr;
    CUresult(CUDAAPI* mem_address_free)(CUdeviceptr, std::size_t) = nullptr;
    CUresult(CUDAAPI* mem_get_granularity)(std::size_t*, const CUmemAllocationProp*,
                                           CUmemAllocationGranularity_flags) = nullptr;
    CUresult(CUDAAPI* mem_address_reserve)(CUdeviceptr*, std::size_t, std::size_t, CUdeviceptr,
                                           unsigned long long) = nullptr;
};

const DriverApi& driver() {
    static const DriverApi api = [] {
        void* lib = os::open_library({"nvcuda.dll", "libcuda.so.1"});
        if (!lib) throw std::runtime_error("cuda::Heap: cannot load CUDA driver library");
        auto load = [&](auto& fn, const char* sym) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(os::library_symbol(lib, sym));
            if (!fn) {
                throw std::runtime_error(std::string("cuda::Heap: missing driver symbol ") + sym);
            }
        };
        DriverApi d;
        load(d.get_error_name, "cuGetErrorName");
        load(d.mem_create, "cuMemCreate");
        load(d.mem_map, "cuMemMap");
        load(d.mem_release, "cuMemRelease");
        load(d.mem_set_access, "cuMemSetAccess");
        load(d.mem_unmap, "cuMemUnmap");
        load(d.mem_address_free, "cuMemAddressFree");
        load(d.mem_get_granularity, "cuMemGetAllocationGranularity");
        load(d.mem_address_reserve, "cuMemAddressReserve");
        return d;
    }();
    return api;
}

void check_driver(CUresult result, const char* what) {
    if (result == CUDA_SUCCESS) return;
    const char* name = "unknown";
    driver().get_error_name(result, &name);
    throw std::runtime_error(std::string("cuda::Heap: ") + what + " failed: " +
                             (name ? name : "unknown"));
}

CUmemAllocationProp make_prop(int device) noexcept {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    return prop;
}

CUmemGenericAllocationHandle map_chunk(std::uintptr_t addr, std::size_t bytes, int device) {
    const DriverApi& cu = driver();
    const CUmemAllocationProp prop = make_prop(device);
    CUmemGenericAllocationHandle handle = 0;
    check_driver(cu.mem_create(&handle, bytes, &prop, 0), "cuMemCreate");
    CUresult r = cu.mem_map(CUdeviceptr(addr), bytes, 0, handle, 0);
    if (r != CUDA_SUCCESS) {
        (void)cu.mem_release(handle);
        check_driver(r, "cuMemMap");
    }
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    r = cu.mem_set_access(CUdeviceptr(addr), bytes, &access, 1);
    if (r != CUDA_SUCCESS) {
        (void)cu.mem_unmap(CUdeviceptr(addr), bytes);
        (void)cu.mem_release(handle);
        check_driver(r, "cuMemSetAccess");
    }
    return handle;
}

}  // namespace

Heap::~Heap() noexcept { release(); }

Heap::Heap(Heap&& other) noexcept
    : base_(std::exchange(other.base_, 0)),
      reserved_bytes_(std::exchange(other.reserved_bytes_, 0)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
      used_bytes_(std::exchange(other.used_bytes_, 0)),
      granularity_bytes_(std::exchange(other.granularity_bytes_, 0)),
      device_(std::exchange(other.device_, 0)),
      handles_(std::move(other.handles_)),
      chunk_bytes_(std::move(other.chunk_bytes_)) {}

Heap& Heap::operator=(Heap&& other) noexcept {
    if (this != &other) {
        release();
        base_ = std::exchange(other.base_, 0);
        reserved_bytes_ = std::exchange(other.reserved_bytes_, 0);
        mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
        used_bytes_ = std::exchange(other.used_bytes_, 0);
        granularity_bytes_ = std::exchange(other.granularity_bytes_, 0);
        device_ = std::exchange(other.device_, 0);
        handles_ = std::move(other.handles_);
        chunk_bytes_ = std::move(other.chunk_bytes_);
    }
    return *this;
}

void Heap::reserve(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("cuda::Heap::reserve: bytes must be nonzero");
    if (base_ != 0) {
        if (bytes <= reserved_bytes_) return;
        throw std::logic_error("cuda::Heap::reserve: already reserved with smaller VA range");
    }
    const DriverApi& cu = driver();
    CUDA_CHECK(cudaGetDevice(&device_));
    const CUmemAllocationProp prop = make_prop(device_);
    check_driver(cu.mem_get_granularity(&granularity_bytes_, &prop,
                                        CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                 "cuMemGetAllocationGranularity");
    reserved_bytes_ = math::align_up(bytes, granularity_bytes_);
    CUdeviceptr ptr = 0;
    check_driver(cu.mem_address_reserve(&ptr, reserved_bytes_, granularity_bytes_, 0, 0),
                 "cuMemAddressReserve");
    base_ = static_cast<std::uintptr_t>(ptr);
}

void Heap::ensure_reserved() {
    if (base_ != 0) return;
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    constexpr std::size_t k_min_va_bytes = std::size_t{48} << 30;
    reserve(std::max(total_bytes, k_min_va_bytes));
}

void Heap::grow(std::size_t target_bytes) {
    if (target_bytes == 0) return;
    ensure_reserved();
    const std::size_t aligned_target = math::align_up(target_bytes, granularity_bytes_);
    if (aligned_target > reserved_bytes_) throw std::bad_alloc();
    if (aligned_target <= mapped_bytes_) return;
    const std::size_t delta = aligned_target - mapped_bytes_;
    const CUmemGenericAllocationHandle h = map_chunk(base_ + mapped_bytes_, delta, device_);
    handles_.push_back(static_cast<unsigned long long>(h));
    chunk_bytes_.push_back(delta);
    mapped_bytes_ += delta;
}

void Heap::unmap_from(std::size_t keep_chunks, bool is_nothrow) {
    if (keep_chunks >= handles_.size()) return;
    const DriverApi& cu = driver();
    struct DeviceGuard {
        int previous = -1;
        explicit DeviceGuard(int target) noexcept {
            int current = 0;
            if (cudaGetDevice(&current) == cudaSuccess && current != target &&
                cudaSetDevice(target) == cudaSuccess) {
                previous = current;
            }
        }
        ~DeviceGuard() noexcept {
            if (previous >= 0) (void)cudaSetDevice(previous);
        }
    } const device_guard(device_);
    const cudaError_t sync_err = cudaDeviceSynchronize();  // perf-lint-ok: cold VMM teardown before cuMemUnmap
    if (!is_nothrow) CUDA_CHECK(sync_err);

    std::size_t offset = 0;
    for (std::size_t i = 0; i < keep_chunks; ++i) offset += chunk_bytes_[i];
    std::size_t cursor = offset;
    for (std::size_t i = keep_chunks; i < handles_.size(); ++i) {
        (void)cu.mem_unmap(CUdeviceptr(base_ + cursor), chunk_bytes_[i]);
        (void)cu.mem_release(static_cast<CUmemGenericAllocationHandle>(handles_[i]));
        cursor += chunk_bytes_[i];
    }
    handles_.resize(keep_chunks);
    chunk_bytes_.resize(keep_chunks);
    mapped_bytes_ = offset;
}

void Heap::trim() { trim(used_bytes_); }

void Heap::trim(std::size_t keep_bytes) {
    if (keep_bytes < used_bytes_) used_bytes_ = keep_bytes;
    if (handles_.empty()) return;
    std::size_t keep_chunks = 0;
    std::size_t covered = 0;
    while (keep_chunks < chunk_bytes_.size() && covered < keep_bytes) {
        covered += chunk_bytes_[keep_chunks++];
    }
    unmap_from(keep_chunks, false);
}

void Heap::reset() {
    used_bytes_ = 0;
    unmap_from(0, false);
}

void Heap::release() noexcept {
    if (base_ == 0) return;
    unmap_from(0, true);
    (void)driver().mem_address_free(CUdeviceptr(base_), reserved_bytes_);
    base_ = 0;
    reserved_bytes_ = 0;
    mapped_bytes_ = 0;
    used_bytes_ = 0;
    granularity_bytes_ = 0;
}

void* Heap::bump_alloc(std::size_t bytes, std::size_t align_bytes, bool commit, const char* op) {
    if (bytes == 0) throw std::invalid_argument(std::string("cuda::Heap::") + op + ": bytes must be nonzero");
    if (!math::is_pow2(align_bytes)) {
        throw std::invalid_argument(std::string("cuda::Heap::") + op + ": align_bytes must be a power of two");
    }
    ensure_reserved();
    const std::size_t offset = math::align_up(base_ + used_bytes_, align_bytes) - base_;
    if (bytes > reserved_bytes_ || offset > reserved_bytes_ - bytes) throw std::bad_alloc();
    const std::size_t end = offset + bytes;
    if (commit) grow(end);
    used_bytes_ = end;
    return reinterpret_cast<void*>(base_ + offset);
}

void* Heap::alloc(std::size_t bytes, std::size_t align_bytes) {
    return bump_alloc(bytes, align_bytes, true, "alloc");
}

void* Heap::reserve_slice(std::size_t bytes, std::size_t align_bytes) {
    return bump_alloc(bytes, align_bytes, false, "reserve_slice");
}

}  // namespace seppia::cuda
