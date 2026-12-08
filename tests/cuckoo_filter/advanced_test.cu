/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright (c) 2026, Tim Dortmann <dortmann@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Markus Vieth <vieth@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Bertil Schmidt <bertil.schmidt@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Parallel and Distributed Architectures <hpc@informatik.uni-mainz.de>
 */

#include "cuckoo_test_utils.hpp"

#include <test_utils.hpp>

#include <cuco/cuckoo_filter.cuh>

#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/sequence.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

using namespace cuckoo_test;

using key_type           = std::uint32_t;
using filter_type        = cuco::cuckoo_filter<key_type>;
using offset_filter_type = cuco::cuckoo_filter<
  key_type,
  cuco::extent<std::size_t>,
  cuda::thread_scope_device,
  cuco::cuckoo_filter_policy<key_type, 16, 500, 256, 16, cuco::offset_alt_bucket_policy>>;

}  // namespace

TEST_CASE("cuckoo_filter near-capacity insertion", "[cuckoo_filter][advanced]")
{
  std::size_t const num_keys = (std::size_t{1} << 20) * 95 / 100;
  filter_type filter{num_keys};

  auto const keys = random_keys(num_keys);
  thrust::device_vector<key_type> d_keys(keys.begin(), keys.end());
  filter.insert(d_keys.begin(), d_keys.end());

  REQUIRE(filter.size() > num_keys * 99 / 100);
  REQUIRE(count_contains(filter, d_keys) > filter.size() * 99 / 100);
}

TEST_CASE("cuckoo_filter basic erasure", "[cuckoo_filter][advanced]")
{
  filter_type filter{10000};
  std::vector<key_type> keys{1, 2, 3, 4, 5, 100, 200, 300};
  thrust::device_vector<key_type> d_keys(keys.begin(), keys.end());
  thrust::device_vector<bool> d_output(keys.size());

  filter.insert(d_keys.begin(), d_keys.end());
  REQUIRE(filter.size() == keys.size());
  REQUIRE(count_contains(filter, d_keys) == keys.size());

  filter.erase(d_keys.begin(), d_keys.end(), d_output.begin());
  std::vector<bool> erased(keys.size());
  thrust::copy(d_output.begin(), d_output.end(), erased.begin());
  REQUIRE(std::all_of(erased.begin(), erased.end(), [](auto v) { return v != 0; }));
  REQUIRE(filter.size() == 0);
  REQUIRE(count_contains(filter, d_keys) == 0);
}

TEST_CASE("cuckoo_filter partial erasure", "[cuckoo_filter][advanced]")
{
  filter_type filter{10000};
  std::vector<key_type> insert_keys{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  thrust::device_vector<key_type> d_insert(insert_keys.begin(), insert_keys.end());
  filter.insert(d_insert.begin(), d_insert.end());
  REQUIRE(filter.size() == insert_keys.size());

  std::vector<key_type> erase_keys{2, 4, 6, 8, 10};
  thrust::device_vector<key_type> d_erase(erase_keys.begin(), erase_keys.end());
  thrust::device_vector<bool> d_output(erase_keys.size());
  filter.erase(d_erase.begin(), d_erase.end(), d_output.begin());
  REQUIRE(filter.size() == 5);
  REQUIRE(count_contains(filter, d_erase) == 0);

  std::vector<key_type> remaining_keys{1, 3, 5, 7, 9};
  thrust::device_vector<key_type> d_remaining(remaining_keys.begin(), remaining_keys.end());
  REQUIRE(count_contains(filter, d_remaining) == remaining_keys.size());
}

TEST_CASE("cuckoo_filter erase and reinsert", "[cuckoo_filter][advanced]")
{
  filter_type filter{10000};
  std::vector<key_type> keys{1, 2, 3, 4, 5};
  thrust::device_vector<key_type> d_keys(keys.begin(), keys.end());

  filter.insert(d_keys.begin(), d_keys.end());
  filter.erase(d_keys.begin(), d_keys.end());
  REQUIRE(count_contains(filter, d_keys) == 0);

  filter.insert(d_keys.begin(), d_keys.end());
  REQUIRE(filter.size() == keys.size());
  REQUIRE(count_contains(filter, d_keys) == keys.size());
}

TEST_CASE("cuckoo_filter load factor after erasure", "[cuckoo_filter][advanced]")
{
  filter_type filter{10000};
  auto const keys = random_keys(1000);
  thrust::device_vector<key_type> d_keys(keys.begin(), keys.end());

  filter.insert(d_keys.begin(), d_keys.end());
  auto const load_before = filter.load_factor();
  REQUIRE(load_before > 0.0f);

  filter.erase(d_keys.begin(), d_keys.end());
  auto const load_after = filter.load_factor();
  REQUIRE(load_after < load_before);
  REQUIRE(load_after == static_cast<float>(filter.size()) / static_cast<float>(filter.capacity()));
}

TEST_CASE("cuckoo_filter erase duplicates", "[cuckoo_filter][advanced]")
{
  filter_type filter{10000};
  std::vector<key_type> keys{1, 1, 1, 2, 2, 3};
  thrust::device_vector<key_type> d_keys(keys.begin(), keys.end());
  filter.insert(d_keys.begin(), d_keys.end());

  std::vector<key_type> erase_keys{1, 1, 1};
  thrust::device_vector<key_type> d_erase(erase_keys.begin(), erase_keys.end());
  thrust::device_vector<bool> d_output(erase_keys.size());
  filter.erase(d_erase.begin(), d_erase.end(), d_output.begin());

  std::vector<bool> erased(erase_keys.size());
  thrust::copy(d_output.begin(), d_output.end(), erased.begin());
  REQUIRE(std::count(erased.begin(), erased.end(), true) >= 1);
}

TEST_CASE("cuckoo_filter insert reports per-key success", "[cuckoo_filter][advanced]")
{
  filter_type filter{10000};
  std::vector<key_type> keys{1, 2, 3, 4, 5, 100, 200, 300};
  thrust::device_vector<key_type> d_keys(keys.begin(), keys.end());
  thrust::device_vector<bool> d_output(keys.size());

  filter.insert(d_keys.begin(), d_keys.end(), d_output.begin());
  std::vector<bool> inserted(keys.size());
  thrust::copy(d_output.begin(), d_output.end(), inserted.begin());
  REQUIRE(std::all_of(inserted.begin(), inserted.end(), [](auto v) { return v != 0; }));
  REQUIRE(count_contains(filter, d_keys) == keys.size());
}

TEST_CASE("cuckoo_filter full filter reports failures", "[cuckoo_filter][advanced]")
{
  filter_type filter{100};
  auto const keys = random_keys(200);
  thrust::device_vector<key_type> d_keys(keys.begin(), keys.end());
  thrust::device_vector<bool> d_output(keys.size());

  filter.insert(d_keys.begin(), d_keys.end(), d_output.begin());
  std::vector<bool> inserted(keys.size());
  thrust::copy(d_output.begin(), d_output.end(), inserted.begin());

  auto const success = std::count(inserted.begin(), inserted.end(), true);
  auto const failure = std::count(inserted.begin(), inserted.end(), false);
  REQUIRE(success == static_cast<std::ptrdiff_t>(filter.size()));
  REQUIRE(failure > 0);
  REQUIRE(success + failure == static_cast<std::ptrdiff_t>(keys.size()));
}

template <class Filter>
void check_evictions_keep_one_copy()
{
  std::size_t constexpr capacity = 1 << 12;
  Filter filter{capacity};
  auto const prefill = filter.capacity() * 96 / 100;
  auto const n       = filter.capacity() * 35 / 1000;
  thrust::device_vector<key_type> keys(prefill + n);
  thrust::device_vector<bool> output(n);

  for (std::uint32_t batch = 0; batch < 100; ++batch) {
    thrust::sequence(keys.begin(), keys.end(), batch * static_cast<std::uint32_t>(keys.size()) + 1);
    filter.clear();
    filter.insert(keys.begin(), keys.begin() + prefill);
    auto const before = filter.size();
    filter.insert(keys.begin() + prefill, keys.end(), output.begin());
    auto const successes = thrust::count(output.begin(), output.end(), true);
    REQUIRE(filter.size() == before + static_cast<std::size_t>(successes));
  }
}

TEST_CASE("cuckoo_filter concurrent evictions keep one copy per key", "[cuckoo_filter][advanced]")
{
  check_evictions_keep_one_copy<filter_type>();
  check_evictions_keep_one_copy<offset_filter_type>();
}

template <class Filter>
void check_evicted_keys_visible()
{
  Filter filter{1 << 16};
  auto const n = filter.capacity() * 99 / 100;
  thrust::device_vector<key_type> keys(n);
  thrust::sequence(keys.begin(), keys.end(), 1u);

  for (std::size_t first = 0; first < n; first += n / 4) {
    filter.insert(keys.begin() + first, keys.begin() + std::min(n, first + n / 4));
  }
  REQUIRE(filter.size() == n);
  REQUIRE(count_contains(filter, keys) == n);

  auto const half = n / 2;
  filter.erase(keys.begin(), keys.begin() + half);
  thrust::device_vector<key_type> rest(keys.begin() + half, keys.end());
  REQUIRE(count_contains(filter, rest) == rest.size());
}

TEST_CASE("cuckoo_filter evicted keys remain visible", "[cuckoo_filter][advanced]")
{
  check_evicted_keys_visible<filter_type>();
  check_evicted_keys_visible<offset_filter_type>();
}

TEST_CASE("cuckoo_filter sorted insert reports per-key success", "[cuckoo_filter][advanced]")
{
  filter_type filter{10000};
  std::vector<key_type> keys{1, 2, 3, 4, 5, 100, 200, 300};
  thrust::device_vector<key_type> d_keys(keys.begin(), keys.end());
  thrust::device_vector<bool> d_output(keys.size());

  filter.insert_sorted(d_keys.begin(), d_keys.end(), d_output.begin());
  std::vector<bool> inserted(keys.size());
  thrust::copy(d_output.begin(), d_output.end(), inserted.begin());
  REQUIRE(std::all_of(inserted.begin(), inserted.end(), [](auto v) { return v != 0; }));
  REQUIRE(count_contains(filter, d_keys) == keys.size());
}

TEST_CASE("cuckoo_filter larger-than-L2 keeps output order", "[cuckoo_filter][advanced]")
{
  constexpr std::size_t large_capacity = std::size_t{1} << 26;
  filter_type filter{large_capacity};

  auto const num_inserted = filter.capacity() * 9 / 10;
  thrust::device_vector<key_type> d_inserted(num_inserted);
  thrust::sequence(d_inserted.begin(), d_inserted.end(), 1u, 2u);
  thrust::device_vector<bool> d_output(num_inserted);
  filter.insert(d_inserted.begin(), d_inserted.end(), d_output.begin());
  REQUIRE(filter.size() == num_inserted);
  REQUIRE(thrust::count(d_output.begin(), d_output.end(), true) ==
          static_cast<std::ptrdiff_t>(num_inserted));

  auto const num_queried = 2 * num_inserted;
  thrust::device_vector<key_type> d_queried(num_queried);
  thrust::sequence(d_queried.begin(), d_queried.end(), 1u);
  thrust::device_vector<bool> d_found(num_queried);
  filter.contains(d_queried.begin(), d_queried.end(), d_found.begin());

  std::vector<bool> found(num_queried);
  thrust::copy(d_found.begin(), d_found.end(), found.begin());
  std::size_t false_negatives = 0;
  std::size_t false_positives = 0;
  for (std::size_t i = 0; i < num_queried; ++i) {
    bool const was_inserted = i % 2 == 0;
    false_negatives += was_inserted && !found[i];
    false_positives += !was_inserted && found[i];
  }
  REQUIRE(false_negatives == 0);
  REQUIRE(false_positives < num_inserted / 100);
}

TEST_CASE("cuckoo_filter larger-than-L2 small batch keeps results", "[cuckoo_filter][advanced]")
{
  constexpr std::size_t large_capacity = std::size_t{1} << 26;
  filter_type filter{large_capacity};
  auto const n = filter.bucket_capacity();
  thrust::device_vector<key_type> keys(n);
  thrust::sequence(keys.begin(), keys.end(), 1u);
  thrust::device_vector<bool> output(n);

  filter.insert(keys.begin(), keys.end(), output.begin());
  REQUIRE(thrust::count(output.begin(), output.end(), true) == static_cast<std::ptrdiff_t>(n));
  filter.contains(keys.begin(), keys.end(), output.begin());
  REQUIRE(thrust::count(output.begin(), output.end(), true) == static_cast<std::ptrdiff_t>(n));
  filter.erase(keys.begin(), keys.end(), output.begin());
  REQUIRE(thrust::count(output.begin(), output.end(), true) == static_cast<std::ptrdiff_t>(n));
}

TEST_CASE("cuckoo_filter larger-than-L2 duplicate runs keep order", "[cuckoo_filter][advanced]")
{
  constexpr std::size_t large_capacity = std::size_t{1} << 26;
  filter_type filter{2 * large_capacity};
  auto const n = filter.capacity() / 2;
  thrust::device_vector<key_type> inserted(n);
  thrust::sequence(inserted.begin(), inserted.end(), 1u);
  filter.insert(inserted.begin(), inserted.end());
  REQUIRE(filter.size() == n);

  constexpr std::uint32_t run = 512;
  auto was_inserted           = [](std::size_t i) { return (i / run + 1) % 2 == 0; };
  std::vector<key_type> h_queried(n);
  for (std::size_t i = 0; i < n; ++i) {
    auto const key = static_cast<key_type>(i / run + 1);
    h_queried[i]   = was_inserted(i) ? key : key + 0x80000000u;
  }
  thrust::device_vector<key_type> queried(h_queried.begin(), h_queried.end());
  thrust::device_vector<bool> output(n);
  filter.contains(queried.begin(), queried.end(), output.begin());

  std::vector<bool> found(n);
  thrust::copy(output.begin(), output.end(), found.begin());
  std::size_t false_negatives = 0;
  std::size_t false_positives = 0;
  for (std::size_t i = 0; i < n; ++i) {
    false_negatives += was_inserted(i) && !found[i];
    false_positives += !was_inserted(i) && found[i];
  }
  REQUIRE(false_negatives == 0);
  REQUIRE(false_positives < n / 50);
}

TEST_CASE("cuckoo_filter larger-than-L2 skewed batch", "[cuckoo_filter][advanced]")
{
  constexpr std::size_t large_capacity = std::size_t{1} << 26;
  filter_type filter{large_capacity};
  thrust::device_vector<key_type> d_key(1, 42u);
  filter.insert(d_key.begin(), d_key.end());
  REQUIRE(filter.size() == 1);

  std::size_t constexpr n = 1 << 20;
  thrust::device_vector<key_type> d_queried(n, 42u);
  REQUIRE(count_contains(filter, d_queried) == n);
}

TEST_CASE("cuckoo_filter capacity rounds to whole buckets", "[cuckoo_filter][advanced]")
{
  offset_filter_type filter{16387};
  REQUIRE(filter.capacity() >= 16387);
  REQUIRE(filter.capacity() < 16387 * 2);

  thrust::device_vector<key_type> keys(16387);
  thrust::sequence(keys.begin(), keys.end());
  filter.insert(keys.begin(), keys.end());
  REQUIRE(filter.size() == keys.size());
  REQUIRE(count_contains(filter, keys) == keys.size());
}

TEST_CASE("cuckoo_filter larger-than-L2 erase preserves output order", "[cuckoo_filter][advanced]")
{
  constexpr std::size_t large_capacity = std::size_t{1} << 26;
  filter_type filter{large_capacity};
  auto const n = filter.bucket_capacity() + 3;
  thrust::device_vector<key_type> keys(n);
  thrust::sequence(keys.begin(), keys.end(), 1u);
  auto const first  = n / 3;
  auto const second = 2 * first;
  auto const key    = keys[first];
  keys[second]      = key;

  thrust::device_vector<key_type> duplicates(2, key);
  filter.insert(duplicates.begin(), duplicates.end());
  REQUIRE(filter.size() == 2);

  thrust::device_vector<bool> output(n);
  filter.contains(keys.begin(), keys.end(), output.begin());
  std::vector<bool> found(n);
  thrust::copy(output.begin(), output.end(), found.begin());
  auto const miss = std::find(found.begin(), found.end(), false);
  REQUIRE(miss != found.end());
  auto const miss_key = static_cast<key_type>(std::distance(found.begin(), miss) + 1);
  for (std::size_t i = 0; i < n; ++i) {
    if (i != first && i != second && found[i]) { keys[i] = miss_key; }
  }

  filter.erase(keys.begin(), keys.end(), output.begin());
  REQUIRE(thrust::count(output.begin(), output.end(), true) == 2);
  REQUIRE(output[first]);
  REQUIRE(output[second]);
  REQUIRE(count_contains(filter, duplicates) == 0);
}
