#include "seppia/gpu.h"

#include "core/cuda/check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace seppia::gpu {

Facts read(int device_index) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0) throw std::runtime_error("gpu::read: no CUDA devices available");
    if (device_index < 0 || device_index >= count) {
        throw std::invalid_argument("gpu::read: device index " + std::to_string(device_index) +
                                    " out of range [0, " + std::to_string(count) + ")");
    }
    CUDA_CHECK(cudaSetDevice(device_index));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));

    Facts f{};
    const std::size_t name_len = std::min(std::strlen(prop.name), f.name.size() - 1);
    std::memcpy(f.name.data(), prop.name, name_len);
    f.name[name_len] = '\0';
    f.cc_major = prop.major;
    f.cc_minor = prop.minor;
    f.sms = prop.multiProcessorCount;
    f.smem_per_sm_bytes = static_cast<int>(prop.sharedMemPerMultiprocessor);
    f.smem_block_bytes = static_cast<int>(prop.sharedMemPerBlock);

    int optin_smem = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                      device_index));
    f.smem_block_optin_bytes = optin_smem;

    int sm_clock_khz = 0;
    if (cudaDeviceGetAttribute(&sm_clock_khz, cudaDevAttrClockRate, device_index) == cudaSuccess) {
        f.sm_clock_khz = sm_clock_khz;
    }

    int mem_clock_khz = 0;
    int bus_width_bits = 0;
    if (cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, device_index) ==
            cudaSuccess &&
        cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, device_index) ==
            cudaSuccess &&
        mem_clock_khz > 0 && bus_width_bits > 0) {
        f.mem_bw_gbps = (static_cast<std::size_t>(mem_clock_khz) * 2ULL *
                         static_cast<std::size_t>(bus_width_bits) / 8ULL) /
                        1000000ULL;
    }

    f.l2_bytes = prop.l2CacheSize > 0 ? static_cast<std::size_t>(prop.l2CacheSize) : 0;
    f.vram_bytes = prop.totalGlobalMem;

    CUDA_CHECK(cudaRuntimeGetVersion(&f.cuda_runtime_version));
    CUDA_CHECK(cudaDriverGetVersion(&f.cuda_driver_version));

    int coop = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device_index));
    f.has_coop_launch = (coop != 0);

    const int cc = f.cc();
    f.has_fp8 = (cc >= 89);
    f.has_pdl = (cc >= 90);

#if CUDART_VERSION == 12040 || CUDART_VERSION >= 13040
    f.has_l2_evict_first =
        (cc >= 80 && (f.cuda_runtime_version == 12040 || f.cuda_runtime_version >= 13040) &&
         f.cuda_driver_version >= 12040);
#else
    f.has_l2_evict_first = false;
#endif

    int cluster_attr = 0;
#if CUDART_VERSION >= 11080
    if (cudaDeviceGetAttribute(&cluster_attr, cudaDevAttrClusterLaunch, device_index) !=
        cudaSuccess) {
        cluster_attr = 0;
    }
#endif
    f.has_clusters = (cc >= 90 && cluster_attr != 0);

#if CUDART_VERSION >= 12080
    f.has_graph_conditionals =
        (f.cuda_runtime_version >= 12080 && f.cuda_driver_version >= 12080);
#else
    f.has_graph_conditionals = false;
#endif

#ifdef SEPPIA_HAS_SM120A
    f.has_block_scaled_mma = (cc == 120);
#else
    f.has_block_scaled_mma = false;
#endif

    return f;
}

}  // namespace seppia::gpu
