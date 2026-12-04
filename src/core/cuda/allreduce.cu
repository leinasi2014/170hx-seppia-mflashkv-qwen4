#include "core/cuda/allreduce.h"

#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "core/host/perf.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::cuda {
namespace {

constexpr int k_threads = 512;
constexpr int k_max_blocks = 32;
constexpr uint32_t k_flag_stride_u64 = 16;
constexpr std::size_t k_flags_bytes =
    std::size_t{2} * k_max_blocks * k_flag_stride_u64 * sizeof(uint64_t);
constexpr std::size_t k_abort_offset_bytes = k_flags_bytes;
constexpr std::size_t k_data_offset_bytes = 16384;
constexpr std::size_t k_max_slot_bytes = std::size_t{1} << 30;
constexpr std::size_t k_host_headroom_bytes = std::size_t{256} << 20;
constexpr uint32_t k_chunk_u4 = k_threads;
constexpr uint32_t k_stride_u4 = k_max_blocks * k_threads;

struct alignas(128) Local {
    uint32_t ctr[k_max_blocks][32];
    uint32_t status;
    uint32_t pad[31];
};

struct alignas(128) HostFault {
    uint32_t code;
    uint32_t block;
    uint32_t want;
    uint32_t seen;
    uint32_t rows;
    uint32_t pad[27];
};

static_assert(sizeof(HostFault) == 128 && sizeof(Local) == sizeof(uint32_t) * k_max_blocks * 32 + 128);
static_assert(k_data_offset_bytes > k_abort_offset_bytes + 128);

struct RankView {
    uint64_t* flags_me;
    uint64_t* flags_peer;
    uint4* data_me;
    uint4* data_peer;
    uint32_t* abort_me;
    uint32_t* abort_peer;
    Local* local;
    HostFault* host;
    uint64_t timeout_ns;
    uint32_t slot_u4;
    uint32_t rank;
};

__host__ __device__ constexpr uint32_t code_of(AllReduceFault f) noexcept { return static_cast<uint32_t>(f); }

__device__ __forceinline__ uint64_t gtimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint64_t ld_acquire_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void st_release_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_volatile_u32(const uint32_t* p) {
    return *static_cast<const volatile uint32_t*>(p);
}

__device__ __forceinline__ uint4 ld_volatile_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint32_t add_bf16x2(uint32_t x, uint32_t y) {
    const float lo = __uint_as_float(x << 16) + __uint_as_float(y << 16);
    const float hi = __uint_as_float(x & 0xFFFF0000u) + __uint_as_float(y & 0xFFFF0000u);
    const __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint4 add_bf16x8(uint4 a, uint4 b) {
    return make_uint4(add_bf16x2(a.x, b.x), add_bf16x2(a.y, b.y), add_bf16x2(a.z, b.z),
                      add_bf16x2(a.w, b.w));
}

__device__ __forceinline__ void raise_fault(const RankView& v, uint32_t block, uint32_t code,
                                            uint32_t want, uint32_t seen, uint32_t rows) {
    if (atomicCAS(&v.local->status, 0u, code) != 0u) return;
    HostFault* h = v.host + v.rank;
    h->block = block;
    h->want = want;
    h->seen = seen;
    h->rows = rows;
    __threadfence_system();
    st_release_u32(&h->code, code);
    if (code != code_of(AllReduceFault::peer_abort)) st_release_u32(v.abort_peer, code);
}

__device__ __forceinline__ uint32_t wait_peer(const RankView& v, uint32_t block, uint32_t slot,
                                              uint32_t seq, uint32_t rows, uint32_t& seen) {
    const uint64_t* flag =
        v.flags_me + (static_cast<std::size_t>(slot) * k_max_blocks + block) * k_flag_stride_u64;
    uint64_t t0 = 0;
    uint32_t spins = 0;
    for (;;) {
        const uint64_t word = ld_acquire_u64(flag);
        const uint32_t lo = static_cast<uint32_t>(word);
        seen = lo;
        if (static_cast<int32_t>(lo - seq) >= 0) {
            if (lo != seq) return code_of(AllReduceFault::desync);
            const uint32_t peer_rows = static_cast<uint32_t>(word >> 32);
            if (peer_rows == rows) return 0u;
            seen = peer_rows;
            return code_of(AllReduceFault::shape_mismatch);
        }
        if ((++spins & 63u) == 0u) {
            const uint64_t now = gtimer();
            if (t0 == 0) {
                t0 = now;
            } else if (now - t0 > v.timeout_ns) {
                return code_of(AllReduceFault::timeout);
            }
            if (ld_volatile_u32(v.abort_me) != 0u || ld_volatile_u32(&v.local->status) != 0u) {
                return code_of(AllReduceFault::peer_abort);
            }
        }
    }
}
template <bool k_volatile_recv>
__global__ void __launch_bounds__(k_threads, 1)
allreduce2_kernel(const RankView v, const uint4* __restrict__ in, uint4* out, uint32_t n_u4,
                  uint32_t rows) {
    __shared__ uint32_t s_code;
    const uint32_t block = blockIdx.x;
    const uint32_t t = threadIdx.x;
    if (t == 0) s_code = ld_volatile_u32(&v.local->status);
    __syncthreads();
    if (s_code != 0u) return;

    const uint32_t seq = v.local->ctr[block][0] + 1u;
    const uint32_t slot = seq & 1u;
    uint4* dst = v.data_peer + static_cast<std::size_t>(slot) * v.slot_u4;
    const uint4* src = v.data_me + static_cast<std::size_t>(slot) * v.slot_u4;

    for (uint32_t i = block * k_chunk_u4 + t; i < n_u4; i += k_stride_u4) dst[i] = in[i];
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        uint64_t* flag = v.flags_peer + (static_cast<std::size_t>(slot) * k_max_blocks + block) * k_flag_stride_u64;
        st_release_u64(flag, (static_cast<uint64_t>(rows) << 32) | seq);
        uint32_t seen = 0;
        s_code = wait_peer(v, block, slot, seq, rows, seen);
        if (s_code != 0u) raise_fault(v, block, s_code, seq, seen, rows);
    }
    __syncthreads();
    if (s_code != 0u) return;

    for (uint32_t i = block * k_chunk_u4 + t; i < n_u4; i += k_stride_u4) {
        const uint4 peer = k_volatile_recv ? ld_volatile_u4(src + i) : __ldcg(src + i);
        out[i] = add_bf16x8(in[i], peer);
    }
    if (t == 0) v.local->ctr[block][0] = seq;
}

class DeviceGuard {
  public:
    explicit DeviceGuard(int device) {
        CUDA_CHECK(cudaGetDevice(&prev_));
        if (prev_ != device) CUDA_CHECK(cudaSetDevice(device));
    }
    ~DeviceGuard() noexcept { (void)cudaSetDevice(prev_); }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

  private:
    int prev_ = 0;
};

void require_device(int device, const char* what) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (device < 0 || device >= count) {
        throw std::invalid_argument(std::string("cuda::AllReduce2::create: ") + what +
                                    " out of range");
    }
}

bool peer_reachable(int a, int b) {
    int ab = 0;
    int ba = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&ab, a, b));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&ba, b, a));
    return ab != 0 && ba != 0;
}

void enable_peer(int from, int to) {
    DeviceGuard guard(from);
    const cudaError_t err = cudaDeviceEnablePeerAccess(to, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
        return;
    }
    CUDA_CHECK(err);
}

}  // namespace

const char* name(AllReduceFault fault) noexcept {
    switch (fault) {
        case AllReduceFault::none: return "none";
        case AllReduceFault::timeout: return "timeout";
        case AllReduceFault::peer_abort: return "peer_abort";
        case AllReduceFault::shape_mismatch: return "shape_mismatch";
        case AllReduceFault::desync: return "desync";
    }
    return "unknown";
}

const char* name(AllReduceBackend backend) noexcept {
    return backend == AllReduceBackend::direct_p2p ? "direct_p2p" : "host_bounce";
}

struct AllReduce2::Impl {
    AllReduceBackend backend = AllReduceBackend::direct_p2p;
    int dev[2] = {0, 0};
    int max_rows = 0;
    int hidden = 0;
    std::size_t inbox_bytes = 0;
    DeviceBuffer inbox_dev[2];
    std::optional<MappedHost> inbox_host[2];
    DeviceBuffer local[2];
    std::optional<MappedHost> host_fault;
    RankView view[2]{};

    HostFault* faults() const noexcept { return static_cast<HostFault*>(host_fault->data()); }
    std::byte* inbox_base(int r) const noexcept {
        return backend == AllReduceBackend::direct_p2p
                   ? static_cast<std::byte*>(inbox_dev[r].data())
                   : static_cast<std::byte*>(inbox_host[r]->device_ptr());
    }
    void allocate();
    void bind(uint64_t timeout_ns);
    void zero();
};

void AllReduce2::Impl::allocate() {
    for (int r = 0; r < 2; ++r) {
        DeviceGuard guard(dev[r]);
        local[r] = DeviceBuffer(sizeof(Local));
        if (backend == AllReduceBackend::direct_p2p) inbox_dev[r] = DeviceBuffer(inbox_bytes);
    }
    if (backend == AllReduceBackend::host_bounce) {
        for (int r = 0; r < 2; ++r) {
            inbox_host[r] = try_map(inbox_bytes, k_host_headroom_bytes);
            if (!inbox_host[r]) {
                throw std::runtime_error("cuda::AllReduce2::create: host bounce buffer exceeds pin budget");
            }
        }
    }
    host_fault = try_map(sizeof(HostFault) * 2, k_host_headroom_bytes);
    if (!host_fault) throw std::runtime_error("cuda::AllReduce2::create: fault page exceeds pin budget");
    if (backend == AllReduceBackend::direct_p2p) {
        enable_peer(dev[0], dev[1]);
        enable_peer(dev[1], dev[0]);
    }
    zero();
}

void AllReduce2::Impl::zero() {
    for (int r = 0; r < 2; ++r) {
        DeviceGuard guard(dev[r]);
        CUDA_CHECK(cudaMemset(local[r].data(), 0, sizeof(Local)));
        if (backend == AllReduceBackend::direct_p2p) {
            CUDA_CHECK(cudaMemset(inbox_dev[r].data(), 0, k_data_offset_bytes));
        } else {
            std::memset(inbox_host[r]->data(), 0, k_data_offset_bytes);
        }
    }
    std::memset(host_fault->data(), 0, host_fault->bytes());
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int r = 0; r < 2; ++r) {
        DeviceGuard guard(dev[r]);
        sync_setup(nullptr);
    }
}

void AllReduce2::Impl::bind(uint64_t timeout_ns) {
    const uint32_t slot_u4 = static_cast<uint32_t>(
        static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(hidden) * 2 / sizeof(uint4));
    for (int r = 0; r < 2; ++r) {
        std::byte* me = inbox_base(r);
        std::byte* peer = inbox_base(1 - r);
        view[r] = RankView{
            .flags_me = reinterpret_cast<uint64_t*>(me),
            .flags_peer = reinterpret_cast<uint64_t*>(peer),
            .data_me = reinterpret_cast<uint4*>(me + k_data_offset_bytes),
            .data_peer = reinterpret_cast<uint4*>(peer + k_data_offset_bytes),
            .abort_me = reinterpret_cast<uint32_t*>(me + k_abort_offset_bytes),
            .abort_peer = reinterpret_cast<uint32_t*>(peer + k_abort_offset_bytes),
            .local = static_cast<Local*>(local[r].data()),
            .host = static_cast<HostFault*>(host_fault->device_ptr()),
            .timeout_ns = timeout_ns,
            .slot_u4 = slot_u4,
            .rank = static_cast<uint32_t>(r),
        };
    }
}

AllReduce2::AllReduce2() noexcept = default;
AllReduce2::~AllReduce2() noexcept = default;
AllReduce2::AllReduce2(AllReduce2&&) noexcept = default;
AllReduce2& AllReduce2::operator=(AllReduce2&&) noexcept = default;

AllReduce2 AllReduce2::create(int dev_a, int dev_b, const AllReduceOptions& options) {
    if (dev_a == dev_b) throw std::invalid_argument("cuda::AllReduce2::create: devices must differ");
    require_device(dev_a, "dev_a");
    require_device(dev_b, "dev_b");
    if (options.max_rows <= 0) throw std::invalid_argument("cuda::AllReduce2::create: max_rows must be positive");
    if (options.hidden <= 0 || options.hidden % 8 != 0) {
        throw std::invalid_argument("cuda::AllReduce2::create: hidden must be a positive multiple of 8");
    }
    if (options.timeout_ns == 0) throw std::invalid_argument("cuda::AllReduce2::create: timeout_ns must be positive");
    const std::size_t slot_bytes =
        static_cast<std::size_t>(options.max_rows) * static_cast<std::size_t>(options.hidden) * 2;
    if (slot_bytes > k_max_slot_bytes) {
        throw std::invalid_argument("cuda::AllReduce2::create: max_rows * hidden exceeds 1 GiB slot");
    }

    AllReduceBackend backend = options.backend;
    if (backend == AllReduceBackend::direct_p2p && !peer_reachable(dev_a, dev_b)) {
        if (!options.allow_fallback) {
            throw std::runtime_error("cuda::AllReduce2::create: peer access unavailable between devices");
        }
        backend = AllReduceBackend::host_bounce;
        perf::state().note("allreduce_host_bounce", "peer access unavailable; all-reduce runs through pinned host memory");
    } else if (backend == AllReduceBackend::host_bounce) {
        perf::state().note("allreduce_host_bounce", "host-bounce backend requested; all-reduce runs through pinned host memory");
    }

    AllReduce2 out;
    out.impl_ = std::make_unique<Impl>();
    Impl& impl = *out.impl_;
    impl.backend = backend;
    impl.dev[0] = dev_a;
    impl.dev[1] = dev_b;
    impl.max_rows = options.max_rows;
    impl.hidden = options.hidden;
    impl.inbox_bytes = k_data_offset_bytes + 2 * slot_bytes;
    impl.allocate();
    impl.bind(options.timeout_ns);
    return out;
}

void AllReduce2::enqueue(int rank, const uint16_t* in_bf16, uint16_t* out_bf16, int rows,
                         Stream stream) const {
    if (impl_ == nullptr) throw std::logic_error("cuda::AllReduce2::enqueue: empty instance");
    const Impl& impl = *impl_;
    if (rank < 0 || rank > 1) throw std::out_of_range("cuda::AllReduce2::enqueue: rank must be 0 or 1");
    if (rows < 1 || rows > impl.max_rows) {
        throw std::invalid_argument("cuda::AllReduce2::enqueue: rows outside 1..max_rows");
    }
    if (in_bf16 == nullptr || out_bf16 == nullptr) {
        throw std::invalid_argument("cuda::AllReduce2::enqueue: null buffer");
    }
    if ((reinterpret_cast<std::uintptr_t>(in_bf16) | reinterpret_cast<std::uintptr_t>(out_bf16)) & 15u) {
        throw std::invalid_argument("cuda::AllReduce2::enqueue: buffers must be 16-byte aligned");
    }
    const uint32_t n_u4 = static_cast<uint32_t>(
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(impl.hidden) * 2 / sizeof(uint4));
    const uint32_t blocks = std::min<uint32_t>(k_max_blocks, (n_u4 + k_chunk_u4 - 1) / k_chunk_u4);
    DeviceGuard guard(impl.dev[rank]);
    const auto* in = reinterpret_cast<const uint4*>(in_bf16);
    auto* out = reinterpret_cast<uint4*>(out_bf16);
    if (impl.backend == AllReduceBackend::direct_p2p) {
        allreduce2_kernel<false><<<blocks, k_threads, 0, stream>>>(impl.view[rank], in, out, n_u4,
                                                                   static_cast<uint32_t>(rows));
    } else {
        allreduce2_kernel<true><<<blocks, k_threads, 0, stream>>>(impl.view[rank], in, out, n_u4,
                                                                  static_cast<uint32_t>(rows));
    }
    CUDA_CHECK(cudaGetLastError());
}

AllReduceReport AllReduce2::poll() const noexcept {
    AllReduceReport report;
    if (impl_ == nullptr) return report;
    const HostFault* faults = impl_->faults();
    for (int pass = 0; pass < 2; ++pass) {
        for (int r = 0; r < 2; ++r) {
            const volatile uint32_t* code_ptr = &faults[r].code;
            const uint32_t code = *code_ptr;
            if (code == 0u) continue;
            const bool is_abort = code == code_of(AllReduceFault::peer_abort);
            if (pass == 0 && is_abort) continue;
            std::atomic_thread_fence(std::memory_order_acquire);
            report.code = static_cast<AllReduceFault>(code);
            report.rank = r;
            report.block = static_cast<int>(faults[r].block);
            report.want_seq = faults[r].want;
            report.seen_seq = faults[r].seen;
            report.rows = faults[r].rows;
            return report;
        }
    }
    return report;
}

void AllReduce2::check() const {
    const AllReduceReport r = poll();
    if (r.ok()) return;
    throw std::runtime_error(std::string("cuda::AllReduce2: ") + name(r.code) + " on rank " +
                             std::to_string(r.rank) + " block " + std::to_string(r.block) +
                             " want_seq " + std::to_string(r.want_seq) + " seen " +
                             std::to_string(r.seen_seq) + " rows " + std::to_string(r.rows));
}

void AllReduce2::recover() {
    if (impl_ == nullptr) throw std::logic_error("cuda::AllReduce2::recover: empty instance");
    impl_->zero();
}

int AllReduce2::device(int rank) const {
    if (impl_ == nullptr || rank < 0 || rank > 1) throw std::out_of_range("cuda::AllReduce2::device");
    return impl_->dev[rank];
}

int AllReduce2::max_rows() const noexcept { return impl_ ? impl_->max_rows : 0; }
int AllReduce2::hidden() const noexcept { return impl_ ? impl_->hidden : 0; }
AllReduceBackend AllReduce2::backend() const noexcept {
    return impl_ ? impl_->backend : AllReduceBackend::direct_p2p;
}

}  // namespace seppia::cuda
