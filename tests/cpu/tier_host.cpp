#include "core/host/math.h"
#include "core/host/os.h"
#include "tier/host/disk.h"
#include "tier/host/slab.h"
#include "test_support.h"

#ifdef __linux__
#include <sys/mman.h>
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

seppia::tier::Entry make_entry(std::initializer_list<int32_t> toks,
                               std::initializer_list<int32_t> draft = {}) {
    return seppia::tier::Entry{std::vector<int32_t>(toks), std::vector<int32_t>(draft)};
}

seppia::tier::Fingerprint make_fp(uint64_t model_hash = 0x123456789abcdef0ULL) {
    seppia::tier::Fingerprint fp{};
    fp.model_hash = model_hash;
    fp.policy_hash = 0x0fedcba987654321ULL;
    fp.edit_hash = 0x13572468ULL;
    fp.drafter_hash = 0x24681357ULL;
    fp.kv_format = seppia::kv::Format::int8;
    fp.layout_version = 1;
    return fp;
}

void fill_pattern(std::span<std::byte> out, uint64_t seed) noexcept {
    uint64_t state = seed ^ 0x9e3779b97f4a7c15ULL;
    std::size_t i = 0;
    while (i + sizeof(uint64_t) <= out.size()) {
        state = seppia::math::splitmix64(state);
        std::memcpy(out.data() + i, &state, sizeof(uint64_t));
        i += sizeof(uint64_t);
    }
    if (i < out.size()) {
        state = seppia::math::splitmix64(state);
        std::memcpy(out.data() + i, &state, out.size() - i);
    }
}

std::vector<std::filesystem::path> list_kv_files(const std::filesystem::path& dir) {
    std::vector<std::filesystem::path> out;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".kv") {
            out.push_back(entry.path());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::span<const std::byte>> slice_const_spans(const std::vector<std::byte>& src,
                                                          std::span<const std::size_t> parts) {
    std::vector<std::span<const std::byte>> out;
    std::size_t off = 0;
    for (std::size_t want : parts) {
        const std::size_t take = std::min(want, src.size() - off);
        out.emplace_back(src.data() + off, take);
        off += take;
    }
    out.emplace_back(src.data() + off, src.size() - off);
    return out;
}

std::vector<std::span<std::byte>> slice_mut_spans(std::vector<std::byte>& dst,
                                                  std::span<const std::size_t> parts) {
    std::vector<std::span<std::byte>> out;
    std::size_t off = 0;
    for (std::size_t want : parts) {
        const std::size_t take = std::min(want, dst.size() - off);
        out.emplace_back(dst.data() + off, take);
        off += take;
    }
    out.emplace_back(dst.data() + off, dst.size() - off);
    return out;
}

void test_slab_and_basic_spill() {
    using namespace seppia::tier;

    Slab slab(1024, 256);

    const auto a = slab.alloc(make_entry({1, 2, 3}), 200);
    SEPPIA_TEST_CHECK(a.has_value());
    SEPPIA_TEST_CHECK(a->offset_bytes == 0);
    SEPPIA_TEST_CHECK(a->aligned_bytes == 256);

    const auto b = slab.alloc(make_entry({10, 20, 30}), 256);
    SEPPIA_TEST_CHECK(b.has_value());
    SEPPIA_TEST_CHECK(b->offset_bytes == 256);

    const auto c = slab.alloc(make_entry({100, 200, 300}), 256);
    SEPPIA_TEST_CHECK(c.has_value());
    SEPPIA_TEST_CHECK(c->offset_bytes == 512);
    SEPPIA_TEST_CHECK(slab.usage().slots_used == 3);
    SEPPIA_TEST_CHECK(slab.usage().used_bytes == 768);

    const auto freed_b = slab.free(b->id);
    SEPPIA_TEST_CHECK(freed_b.has_value());
    SEPPIA_TEST_CHECK(freed_b->id == b->id);

    const auto d = slab.alloc(make_entry({40, 50, 60}), 200);
    SEPPIA_TEST_CHECK(d.has_value());
    SEPPIA_TEST_CHECK(d->offset_bytes == 256);

    {
        const std::vector<int32_t> exact_prompt = {1, 2, 3};
        SEPPIA_TEST_CHECK(!slab.find_prefix(exact_prompt, 2).has_value());

        const std::vector<int32_t> ext_prompt = {1, 2, 3, 4};
        const auto m = slab.find_prefix(ext_prompt, 2);
        SEPPIA_TEST_CHECK(m.has_value());
        SEPPIA_TEST_CHECK(m->id == a->id);
        SEPPIA_TEST_CHECK(m->matched_tokens == 3);

        SEPPIA_TEST_CHECK(!slab.find_prefix(ext_prompt, 4).has_value());
    }

    {
        std::vector<SlabEvicted> evicted;
        const auto a_ext = slab.alloc(make_entry({1, 2, 3, 4, 5}), 256, &evicted);
        SEPPIA_TEST_CHECK(a_ext.has_value());
        SEPPIA_TEST_CHECK(evicted.size() == 1);
        SEPPIA_TEST_CHECK(evicted[0].id == a->id);
        SEPPIA_TEST_CHECK(evicted[0].superseded);
        SEPPIA_TEST_CHECK(slab.meta(a->id) == nullptr);
        SEPPIA_TEST_CHECK(a_ext->offset_bytes == 0);
    }

    {
        const auto m_c = slab.meta(c->id);
        SEPPIA_TEST_CHECK(m_c != nullptr);
        slab.touch(c->id);

        std::vector<SlabEvicted> evicted;
        const auto big = slab.alloc(make_entry({7, 8, 9}), 512, &evicted);
        SEPPIA_TEST_CHECK(big.has_value());
        SEPPIA_TEST_CHECK(!evicted.empty());
        SEPPIA_TEST_CHECK(evicted[0].id == d->id);
        SEPPIA_TEST_CHECK(!evicted[0].superseded);
        SEPPIA_TEST_CHECK(slab.meta(c->id) != nullptr);
    }

    {
        const Usage before = slab.usage();
        Entry oversize{{9, 8, 7, 6}, {42, 43}};
        SEPPIA_TEST_CHECK(!slab.alloc(oversize, 2048).has_value());
        SEPPIA_TEST_EQ(oversize.tokens.size(), std::size_t{4});
        SEPPIA_TEST_EQ(oversize.tokens[0], 9);
        SEPPIA_TEST_EQ(oversize.drafter_context.size(), std::size_t{2});
        SEPPIA_TEST_EQ(oversize.drafter_context[0], 42);
        SEPPIA_TEST_CHECK(slab.usage().slots_used == before.slots_used);
        SEPPIA_TEST_CHECK(slab.usage().used_bytes == before.used_bytes);

        seppia::test::TempDir spill_dir("tier_spill");
        Fingerprint fp{};
        fp.model_hash = 0x1234u;
        fp.policy_hash = 0x5678u;
        auto disk_store = disk::open(spill_dir.path(), 64 * 1024, fp);
        std::vector<std::byte> payload(2048, std::byte{0x5A});
        const auto disk_id = disk_store->park_bytes(std::move(oversize), payload);
        SEPPIA_TEST_CHECK(disk_id.has_value());
        const auto meta = disk_store->meta(*disk_id);
        SEPPIA_TEST_CHECK(meta != nullptr);
        SEPPIA_TEST_EQ(meta->entry.tokens.size(), std::size_t{4});
        SEPPIA_TEST_EQ(meta->entry.tokens[3], 6);
        SEPPIA_TEST_EQ(meta->entry.drafter_context.size(), std::size_t{2});
        SEPPIA_TEST_EQ(meta->entry.drafter_context[1], 43);
        std::vector<std::byte> restored(payload.size());
        SEPPIA_TEST_CHECK(disk_store->restore_bytes(*disk_id, restored));
        SEPPIA_TEST_CHECK(restored == payload);
    }

    const auto all_cleared = slab.clear();
    SEPPIA_TEST_CHECK(!all_cleared.empty());
    SEPPIA_TEST_CHECK(slab.usage().slots_used == 0);
    SEPPIA_TEST_CHECK(slab.usage().used_bytes == 0);
}

void test_disk_multispan_awkward_sizes() {
    using namespace seppia::tier;

    constexpr std::array<std::size_t, 11> k_sizes = {
        0,
        1,
        3999,
        4000,
        4001,
        4095,
        4096,
        4097,
        8191,
        8193,
        (std::size_t{8} << 20) + 333,
    };
    constexpr std::array<std::size_t, 7> k_in_parts = {
        0, 1, 13, 4095, 0, (std::size_t{4} << 20) + 19, (std::size_t{4} << 20) - 777,
    };
    constexpr std::array<std::size_t, 7> k_out_parts = {
        7, 0, 4097, 1, (std::size_t{3} << 20) + 511, 0, (std::size_t{5} << 20) - 913,
    };

    const Fingerprint fp = make_fp(0xa1b2c3d4e5f60718ULL);
    constexpr std::size_t k_budget = std::size_t{32} << 20;

    for (std::size_t idx = 0; idx < k_sizes.size(); ++idx) {
        const std::size_t payload_sz = k_sizes[idx];
        seppia::test::TempDir tmp("disk_awkward");

        std::vector<std::byte> expected(payload_sz);
        fill_pattern(expected, 0x1000ULL + idx);

        const Entry entry = make_entry({100, 200, 300, static_cast<int32_t>(400 + idx)}, {});
        const uint64_t expected_file_bytes =
            80ULL + entry.tokens.size() * sizeof(int32_t) +
            entry.drafter_context.size() * sizeof(int32_t) + payload_sz;

        {
            auto store = disk::open(tmp.path(), k_budget, fp);
            const auto in_spans = slice_const_spans(expected, k_in_parts);
            const auto id = disk::put_spans(*store, entry, in_spans);
            SEPPIA_TEST_CHECK(id.has_value());

            const auto files = list_kv_files(tmp.path());
            SEPPIA_TEST_EQ(files.size(), std::size_t{1});
            SEPPIA_TEST_EQ(std::filesystem::file_size(files[0]), expected_file_bytes);

            std::vector<std::byte> out_multi(payload_sz, std::byte{0xEE});
            const auto out_spans = slice_mut_spans(out_multi, k_out_parts);
            SEPPIA_TEST_CHECK(disk::get_spans(*store, *id, out_spans));
            if (payload_sz > 0) {
                SEPPIA_TEST_CHECK(std::memcmp(out_multi.data(), expected.data(), payload_sz) == 0);
            }

            std::vector<std::byte> out_flat(payload_sz, std::byte{0xAA});
            SEPPIA_TEST_CHECK(store->restore_bytes(*id, out_flat));
            if (payload_sz > 0) {
                SEPPIA_TEST_CHECK(std::memcmp(out_flat.data(), expected.data(), payload_sz) == 0);
            }
        }

        {
            auto reopened = disk::open(tmp.path(), k_budget, fp);
            SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 1);
            SEPPIA_TEST_EQ(reopened->stats().disk->used_bytes, payload_sz);

            const std::vector<int32_t> query = {
                100, 200, 300, static_cast<int32_t>(400 + idx), 999,
            };
            const auto hit = reopened->find_prefix(query, 2);
            SEPPIA_TEST_CHECK(hit.has_value());

            std::vector<std::byte> out_reopen(payload_sz, std::byte{0x33});
            const auto out_spans = slice_mut_spans(out_reopen, k_out_parts);
            SEPPIA_TEST_CHECK(disk::get_spans(*reopened, hit->id, out_spans));
            if (payload_sz > 0) {
                SEPPIA_TEST_CHECK(std::memcmp(out_reopen.data(), expected.data(), payload_sz) == 0);
            }
        }
    }
}

void test_disk_corruption_rejection_and_lru() {
    using namespace seppia::tier;

    const Fingerprint fp = make_fp(0x778899aabbccddeeULL);

    {
        seppia::test::TempDir tmp("disk_corrupt_live");
        auto store = disk::open(tmp.path(), 64 * 1024, fp);

        std::vector<std::byte> b1(4097);
        std::vector<std::byte> b2(5003);
        std::vector<std::byte> b3(4096);
        fill_pattern(b1, 11);
        fill_pattern(b2, 22);
        fill_pattern(b3, 33);

        const auto id1 = disk::put(*store, make_entry({1, 2, 3}), b1);
        const auto id2 = disk::put(*store, make_entry({4, 5, 6}), b2);
        const auto id3 = disk::put(*store, make_entry({7, 8, 9}), b3);
        SEPPIA_TEST_CHECK(id1.has_value() && id2.has_value() && id3.has_value());
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 3);
        SEPPIA_TEST_EQ(store->stats().disk->used_bytes, b1.size() + b2.size() + b3.size());

        std::filesystem::path p1;
        std::filesystem::path p3;
        for (const auto& p : list_kv_files(tmp.path())) {
            const auto sz = std::filesystem::file_size(p);
            if (sz == 80 + 3 * sizeof(int32_t) + b1.size()) p1 = p;
            if (sz == 80 + 3 * sizeof(int32_t) + b3.size()) p3 = p;
        }
        SEPPIA_TEST_CHECK(!p1.empty() && !p3.empty());

        std::filesystem::resize_file(p1, std::filesystem::file_size(p1) - 1);
        std::vector<std::byte> out1(b1.size());
        SEPPIA_TEST_CHECK(!store->restore_bytes(*id1, out1));
        SEPPIA_TEST_CHECK(store->meta(*id1) == nullptr);
        SEPPIA_TEST_CHECK(!std::filesystem::exists(p1));
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 2);
        SEPPIA_TEST_EQ(store->stats().disk->used_bytes, b2.size() + b3.size());

        {
            std::ofstream app(p3, std::ios::binary | std::ios::app);
            const char extra[7] = {'x', 'y', 'z', '1', '2', '3', '4'};
            app.write(extra, sizeof(extra));
        }
        std::vector<std::byte> out3(b3.size());
        SEPPIA_TEST_CHECK(!store->restore_bytes(*id3, out3));
        SEPPIA_TEST_CHECK(store->meta(*id3) == nullptr);
        SEPPIA_TEST_CHECK(!std::filesystem::exists(p3));
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 1);
        SEPPIA_TEST_EQ(store->stats().disk->used_bytes, b2.size());

        std::vector<std::byte> out2(b2.size());
        SEPPIA_TEST_CHECK(store->restore_bytes(*id2, out2));
        SEPPIA_TEST_CHECK(out2 == b2);
    }

    {
        seppia::test::TempDir tmp("disk_corrupt_scan");
        std::vector<std::byte> valid_blob(4097);
        fill_pattern(valid_blob, 55);
        {
            auto store = disk::open(tmp.path(), 64 * 1024, fp);
            SEPPIA_TEST_CHECK(disk::put(*store, make_entry({11, 12, 13}), valid_blob).has_value());
            SEPPIA_TEST_CHECK(disk::put(*store, make_entry({21, 22, 23}), valid_blob).has_value());
            SEPPIA_TEST_CHECK(disk::put(*store, make_entry({31, 32, 33}), valid_blob).has_value());
        }
        const auto files = list_kv_files(tmp.path());
        SEPPIA_TEST_EQ(files.size(), std::size_t{3});

        std::filesystem::resize_file(files[0], 40);
        std::filesystem::resize_file(files[1], std::filesystem::file_size(files[1]) - 13);
        {
            std::fstream bad_magic(files[2], std::ios::in | std::ios::out | std::ios::binary);
            bad_magic.seekp(0);
            bad_magic.write("BAD!", 4);
        }

        auto reopened = disk::open(tmp.path(), 64 * 1024, fp);
        SEPPIA_TEST_EQ(reopened->stats().disk->slots_used, 0);
        SEPPIA_TEST_EQ(reopened->stats().disk->used_bytes, std::size_t{0});
    }

    {
        seppia::test::TempDir tmp("disk_budget_lru_spans");
        constexpr std::size_t k_budget = 12000;
        auto store = disk::open(tmp.path(), k_budget, fp);

        std::vector<std::byte> ba(4097);
        std::vector<std::byte> bb(4096);
        std::vector<std::byte> bc(5000);
        std::vector<std::byte> huge(k_budget + 1);
        fill_pattern(ba, 101);
        fill_pattern(bb, 202);
        fill_pattern(bc, 303);
        fill_pattern(huge, 404);

        constexpr std::array<std::size_t, 3> k_parts = {1, 4095, 3};
        const auto ida = disk::put_spans(*store, make_entry({1, 10, 100}), slice_const_spans(ba, k_parts));
        const auto idb = disk::put_spans(*store, make_entry({2, 20, 200}), slice_const_spans(bb, k_parts));
        SEPPIA_TEST_CHECK(ida.has_value() && idb.has_value());
        SEPPIA_TEST_EQ(store->stats().disk->used_bytes, ba.size() + bb.size());

        SEPPIA_TEST_CHECK(
            !disk::put_spans(*store, make_entry({9, 90, 900}), slice_const_spans(huge, k_parts))
                 .has_value());
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 2);

        std::vector<std::byte> touch_a(ba.size());
        SEPPIA_TEST_CHECK(disk::get_spans(*store, *ida, slice_mut_spans(touch_a, k_parts)));
        SEPPIA_TEST_CHECK(touch_a == ba);

        const auto idc = disk::put_spans(*store, make_entry({3, 30, 300}), slice_const_spans(bc, k_parts));
        SEPPIA_TEST_CHECK(idc.has_value());
        SEPPIA_TEST_CHECK(store->meta(*ida) != nullptr);
        SEPPIA_TEST_CHECK(store->meta(*idb) == nullptr);
        SEPPIA_TEST_CHECK(store->meta(*idc) != nullptr);
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 2);
        SEPPIA_TEST_EQ(store->stats().disk->used_bytes, ba.size() + bc.size());
        SEPPIA_TEST_EQ(list_kv_files(tmp.path()).size(), std::size_t{2});
    }
}

void test_aligned_buffer_and_inward_evict_cache() {
    using namespace seppia;

    {
        os::AlignedBuffer empty;
        SEPPIA_TEST_CHECK(empty.data() == nullptr);
        SEPPIA_TEST_CHECK(empty.empty());
        SEPPIA_TEST_EQ(empty.size(), std::size_t{0});
        SEPPIA_TEST_CHECK(!static_cast<bool>(empty));

        os::AlignedBuffer zero(0);
        SEPPIA_TEST_CHECK(zero.data() == nullptr);
        SEPPIA_TEST_CHECK(zero.empty());

        SEPPIA_TEST_THROWS(os::AlignedBuffer(128, 0), std::invalid_argument);
        SEPPIA_TEST_THROWS(os::AlignedBuffer(128, 3000), std::invalid_argument);

        constexpr std::array<std::size_t, 6> k_buf_sizes = {
            1, 333, 4095, 4096, 4097, (std::size_t{1} << 20) + 17,
        };
        for (std::size_t sz : k_buf_sizes) {
            os::AlignedBuffer buf(sz);
            SEPPIA_TEST_CHECK(static_cast<bool>(buf));
            SEPPIA_TEST_EQ(buf.size(), sz);
            SEPPIA_TEST_EQ(buf.align_bytes(), std::size_t{4096});
            SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(buf.data()) % 4096u,
                           std::uintptr_t{0});
            buf.data()[0] = std::byte{0x5A};
            buf.data()[sz - 1] = std::byte{0xA5};

            os::AlignedBuffer moved(std::move(buf));
            SEPPIA_TEST_CHECK(buf.data() == nullptr);
            SEPPIA_TEST_EQ(moved.size(), sz);
            SEPPIA_TEST_CHECK(moved.data()[0] == std::byte{0x5A} || sz == 1);
            SEPPIA_TEST_CHECK(moved.data()[sz - 1] == std::byte{0xA5});

            os::AlignedBuffer assigned(64, 8192);
            SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(assigned.data()) % 8192u,
                           std::uintptr_t{0});
            assigned = std::move(moved);
            SEPPIA_TEST_CHECK(moved.data() == nullptr);
            SEPPIA_TEST_EQ(assigned.size(), sz);
            assigned.reset();
            SEPPIA_TEST_CHECK(assigned.data() == nullptr);
            SEPPIA_TEST_CHECK(assigned.empty());
        }
    }

    {
        const std::size_t pg = os::page_size_bytes();
        SEPPIA_TEST_CHECK(pg >= 4096 && math::is_pow2(pg));

        test::TempDir tmp("evict_inward");
        const auto file_path = tmp.child("weights_and_ple.bin");
        const std::size_t total_bytes = 5 * pg + 317;
        std::vector<std::byte> expected(total_bytes);
        fill_pattern(expected, 0xfeedfacecafebeefULL);
        {
            std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(expected.data()),
                      static_cast<std::streamsize>(expected.size()));
            SEPPIA_TEST_CHECK(out.good());
        }

        os::MappedFile empty_mf;
        empty_mf.evict_cache();
        empty_mf.evict_cache(128, 4096);

        os::MappedFile mf(file_path, true);
        SEPPIA_TEST_EQ(mf.size(), total_bytes);
        SEPPIA_TEST_CHECK(std::memcmp(mf.data(), expected.data(), total_bytes) == 0);

        mf.evict_cache(100, 200);
        mf.evict_cache(pg - 50, 100);
        mf.evict_cache(total_bytes + pg, pg);
        SEPPIA_TEST_CHECK(std::memcmp(mf.data(), expected.data(), total_bytes) == 0);

        const std::size_t raw_off = pg - 137;
        const std::size_t raw_len = 2 * pg + 290;
        mf.evict_cache(raw_off, raw_len);

#ifdef __linux__
        if (pg == 4096) {
            std::array<unsigned char, 4> vec{};
            if (::mincore(const_cast<std::byte*>(mf.data()), 4 * pg, vec.data()) == 0 &&
                (vec[1] & 1u) == 0u && (vec[2] & 1u) == 0u) {
                SEPPIA_TEST_EQ(vec[0] & 1u, 1u);
                SEPPIA_TEST_EQ(vec[3] & 1u, 1u);
            }
        }
#endif

        SEPPIA_TEST_CHECK(std::memcmp(mf.data(), expected.data(), pg) == 0);
        SEPPIA_TEST_CHECK(
            std::memcmp(mf.data() + 3 * pg, expected.data() + 3 * pg, total_bytes - 3 * pg) == 0);
        SEPPIA_TEST_CHECK(std::memcmp(mf.data() + pg, expected.data() + pg, 2 * pg) == 0);

        mf.evict_cache();
        SEPPIA_TEST_CHECK(std::memcmp(mf.data(), expected.data(), total_bytes) == 0);
    }
}

}  // namespace

int main() {
    return seppia::test::run("tier_host", [] {
        test_slab_and_basic_spill();
        test_disk_multispan_awkward_sizes();
        test_disk_corruption_rejection_and_lru();
        test_aligned_buffer_and_inward_evict_cache();
    });
}
