#include "core/cuda/memory.h"
#include "core/cuda/peer.h"
#include "core/cuda/stream.h"
#include "kernels/blas/blas.h"
#include "l0_common.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace seppia;
namespace l0 = seppia::test::l0;

std::vector<uint8_t> pattern(std::size_t bytes, uint64_t seed) {
    std::vector<uint8_t> out(bytes);
    uint64_t s = seed;
    for (std::size_t i = 0; i < bytes; ++i) {
        s = math::splitmix64(s);
        out[i] = static_cast<uint8_t>(s >> 24);
    }
    return out;
}

void copy_and_verify(cuda::PeerLink& link, int src_dev, int dst_dev, std::size_t bytes,
                     uint64_t seed) {
    cuda::OwnedStream src_stream;
    cuda::OwnedStream dst_stream;
    cuda::DeviceBuffer src_buf;
    cuda::DeviceBuffer dst_buf;
    {
        const cuda::ScopedDevice guard(src_dev);
        src_stream = cuda::OwnedStream::create();
        src_buf = cuda::DeviceBuffer(bytes);
    }
    {
        const cuda::ScopedDevice guard(dst_dev);
        dst_stream = cuda::OwnedStream::create();
        dst_buf = cuda::DeviceBuffer(bytes);
        CUDA_CHECK(cudaMemsetAsync(dst_buf.data(), 0xA5, bytes, dst_stream.get()));
    }
    const std::vector<uint8_t> host = pattern(bytes, seed);
    {
        const cuda::ScopedDevice guard(src_dev);
        CUDA_CHECK(cudaMemcpyAsync(src_buf.data(), host.data(), bytes, cudaMemcpyHostToDevice,
                                   src_stream.get()));
    }
    link.copy(src_buf.data(), dst_buf.data(), bytes, src_stream.get(), dst_stream.get());
    {
        const cuda::ScopedDevice guard(src_dev);
        CUDA_CHECK(cudaMemsetAsync(src_buf.data(), 0x5A, bytes, src_stream.get()));
        cuda::sync_setup(src_stream.get());
    }
    std::vector<uint8_t> back(bytes);
    {
        const cuda::ScopedDevice guard(dst_dev);
        CUDA_CHECK(cudaMemcpyAsync(back.data(), dst_buf.data(), bytes, cudaMemcpyDeviceToHost,
                                   dst_stream.get()));
        cuda::sync_setup(dst_stream.get());
    }
    SEPPIA_TEST_CHECK(std::memcmp(back.data(), host.data(), bytes) == 0);
}

void test_scoped_device() {
    CUDA_CHECK(cudaSetDevice(0));
    {
        const cuda::ScopedDevice guard(1);
        SEPPIA_TEST_EQ(cuda::current_device(), 1);
        {
            const cuda::ScopedDevice inner(0);
            SEPPIA_TEST_EQ(cuda::current_device(), 0);
        }
        SEPPIA_TEST_EQ(cuda::current_device(), 1);
    }
    SEPPIA_TEST_EQ(cuda::current_device(), 0);
}

void test_peer_modes() {
    for (const cuda::PeerMode mode : {cuda::PeerMode::auto_pick, cuda::PeerMode::bounce}) {
        for (const auto [a, b] : {std::pair{0, 1}, std::pair{1, 0}}) {
            cuda::PeerLink link(a, b, std::size_t{1} << 18, mode);
            if (mode == cuda::PeerMode::bounce) SEPPIA_TEST_CHECK(!link.direct());
            std::printf("peer link %d->%d mode=%s direct=%d\n", a, b,
                        mode == cuda::PeerMode::bounce ? "bounce" : "auto", link.direct() ? 1 : 0);
            uint64_t seed = 11;
            for (const std::size_t bytes : {std::size_t{16}, std::size_t{128} << 10,
                                            (std::size_t{1} << 18) + 4096,
                                            (std::size_t{5} << 20) + 12}) {
                copy_and_verify(link, a, b, bytes, ++seed);
                copy_and_verify(link, a, b, bytes, ++seed);
            }
        }
    }
}

void test_forced_direct_matches_capability() {
    int can = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can, 0, 1));
    bool threw = false;
    try {
        cuda::PeerLink link(0, 1, std::size_t{1} << 16, cuda::PeerMode::direct);
        SEPPIA_TEST_CHECK(link.direct());
        copy_and_verify(link, 0, 1, std::size_t{1} << 20, 99);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    SEPPIA_TEST_EQ(threw, can == 0);
}

std::vector<float> run_gemm_on(int device, const std::vector<uint16_t>& x,
                               const std::vector<uint16_t>& w, int m, int n, int k) {
    const cuda::ScopedDevice guard(device);
    cuda::OwnedStream stream = cuda::OwnedStream::create();
    l0::DeviceArray<uint16_t> dx(x);
    l0::DeviceArray<uint16_t> dw(w);
    l0::DeviceArray<float> dy(static_cast<std::size_t>(m) * n);
    cuda::DeviceBuffer ws(kernels::blas::k_default_workspace_bytes);
    kernels::blas::bf16_gemm(dx.get(), k, dw.get(), k, dy.get(), n, true, m, n, k, ws.data(),
                             ws.bytes(), stream.get(), gpu::PrefillGemmPath::heuristic, 0);
    std::vector<float> out(static_cast<std::size_t>(m) * n);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), dy.get(), out.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream.get()));
    cuda::sync_setup(stream.get());
    return out;
}

void test_blas_handle_per_device() {
    constexpr int m = 96;
    constexpr int n = 160;
    constexpr int k = 256;
    std::vector<uint16_t> x(static_cast<std::size_t>(m) * k);
    std::vector<uint16_t> w(static_cast<std::size_t>(n) * k);
    uint64_t s = 7;
    auto fill = [&](std::vector<uint16_t>& v) {
        for (uint16_t& e : v) {
            s = math::splitmix64(s);
            e = f32_to_bf16(static_cast<float>(static_cast<int>(s >> 40) % 2001 - 1000) / 1000.0f);
        }
    };
    fill(x);
    fill(w);

    std::vector<float> ref(static_cast<std::size_t>(m) * n, 0.0f);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int t = 0; t < k; ++t) {
                acc += static_cast<double>(bf16_to_f32(x[static_cast<std::size_t>(i) * k + t])) *
                       static_cast<double>(bf16_to_f32(w[static_cast<std::size_t>(j) * k + t]));
            }
            ref[static_cast<std::size_t>(i) * n + j] = static_cast<float>(acc);
        }
    }

    const std::vector<float> on1 = run_gemm_on(1, x, w, m, n, k);
    const std::vector<float> on0 = run_gemm_on(0, x, w, m, n, k);
    const std::vector<float> on1_again = run_gemm_on(1, x, w, m, n, k);
    double max_err = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        max_err = std::max(max_err, static_cast<double>(std::fabs(on0[i] - ref[i])));
        max_err = std::max(max_err, static_cast<double>(std::fabs(on1[i] - ref[i])));
    }
    std::printf("blas per-device GEMM max |gpu - fp64 ref| = %.3e\n", max_err);
    SEPPIA_TEST_CHECK(max_err < 5e-3);
    SEPPIA_TEST_CHECK(std::memcmp(on0.data(), on1.data(), on0.size() * sizeof(float)) == 0);
    SEPPIA_TEST_CHECK(std::memcmp(on1.data(), on1_again.data(), on1.size() * sizeof(float)) == 0);
}

}  // namespace

int main() {
    if (l0::skip_without_gpu()) return seppia::test::k_skip_code;
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count < 2) {
        std::printf("SKIP: needs 2 CUDA devices (found %d)\n", count);
        return seppia::test::k_skip_code;
    }
    return seppia::test::run("core_peer", [] {
        test_scoped_device();
        test_blas_handle_per_device();
        test_peer_modes();
        test_forced_direct_matches_capability();
    });
}
