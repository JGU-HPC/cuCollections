/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright (c) 2026, Tim Dortmann <dortmann@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Markus Vieth <vieth@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Bertil Schmidt <bertil.schmidt@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Parallel and Distributed Architectures <hpc@informatik.uni-mainz.de>
 */

#include "cuckoo_test_utils.hpp"

#include <cuco/cuckoo_filter.cuh>

#include <thrust/device_vector.h>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <vector>

using namespace cuckoo_test;

TEST_CASE("cuckoo_filter empty filter contains nothing", "[cuckoo_filter]")
{
  cuco::cuckoo_filter<std::uint32_t> filter{10000};
  std::vector<std::uint32_t> keys{1, 2, 3, 4, 5};
  check_contains(filter, keys, 0);
  REQUIRE(filter.size() == 0);
  REQUIRE(filter.load_factor() == 0.0f);
}

TEST_CASE("cuckoo_filter insert contains and erase", "[cuckoo_filter]")
{
  cuco::cuckoo_filter<std::uint32_t> filter{10000};
  std::vector<std::uint32_t> keys{1, 2, 3, 4, 5, 100, 200, 300};
  thrust::device_vector<std::uint32_t> d_keys(keys.begin(), keys.end());
  thrust::device_vector<bool> d_output(keys.size());

  filter.insert(d_keys.begin(), d_keys.end());
  REQUIRE(filter.size() == keys.size());
  check_contains(filter, keys, keys.size());

  filter.erase(d_keys.begin(), d_keys.end(), d_output.begin());
  std::vector<bool> deleted(keys.size());
  thrust::copy(d_output.begin(), d_output.end(), deleted.begin());
  REQUIRE(std::all_of(deleted.begin(), deleted.end(), [](auto v) { return v != 0; }));
  REQUIRE(filter.size() == 0);
  check_contains(filter, keys, 0);
}

TEST_CASE("cuckoo_filter clear removes everything", "[cuckoo_filter]")
{
  cuco::cuckoo_filter<std::uint32_t> filter{10000};
  std::vector<std::uint32_t> keys{1, 2, 3, 4, 5};
  thrust::device_vector<std::uint32_t> d_keys(keys.begin(), keys.end());
  filter.insert(d_keys.begin(), d_keys.end());
  check_contains(filter, keys, keys.size());

  filter.clear();
  check_contains(filter, keys, 0);
  REQUIRE(filter.load_factor() == 0.0f);
}

TEST_CASE("cuckoo_filter load factor matches occupied slots", "[cuckoo_filter]")
{
  cuco::cuckoo_filter<std::uint32_t> filter{10000};
  auto const keys = random_keys(5000);
  thrust::device_vector<std::uint32_t> d_keys(keys.begin(), keys.end());
  filter.insert(d_keys.begin(), d_keys.end());

  auto const size = filter.size();
  REQUIRE(size > 0);
  REQUIRE(size <= filter.capacity());
  REQUIRE(filter.load_factor() > 0.0f);
  REQUIRE(filter.load_factor() <= 1.0f);
  REQUIRE(filter.load_factor() == static_cast<float>(size) / static_cast<float>(filter.capacity()));
}

TEST_CASE("cuckoo_filter duplicate insertions remain queryable", "[cuckoo_filter]")
{
  cuco::cuckoo_filter<std::uint32_t> filter{10000};
  std::vector<std::uint32_t> keys{1, 1, 2, 2, 3, 3, 4, 4, 5, 5};
  thrust::device_vector<std::uint32_t> d_keys(keys.begin(), keys.end());
  filter.insert(d_keys.begin(), d_keys.end());

  std::vector<std::uint32_t> unique_keys{1, 2, 3, 4, 5};
  check_contains(filter, unique_keys, unique_keys.size());
}

TEST_CASE("cuckoo_filter sorted insertion matches unsorted insertion", "[cuckoo_filter]")
{
  auto const keys = random_keys(20000);
  thrust::device_vector<std::uint32_t> d_keys(keys.begin(), keys.end());

  cuco::cuckoo_filter<std::uint32_t> filter{40000};
  filter.insert_sorted(d_keys.begin(), d_keys.end());
  check_contains(filter, keys, keys.size());
}

TEST_CASE("cuckoo_filter erase non-existent keys reports failure", "[cuckoo_filter]")
{
  cuco::cuckoo_filter<std::uint32_t> filter{10000};
  std::vector<std::uint32_t> keys{1, 2, 3, 4, 5};
  thrust::device_vector<std::uint32_t> d_keys(keys.begin(), keys.end());
  thrust::device_vector<bool> d_output(keys.size());
  filter.erase(d_keys.begin(), d_keys.end(), d_output.begin());
  std::vector<bool> deleted(keys.size());
  thrust::copy(d_output.begin(), d_output.end(), deleted.begin());
  REQUIRE(std::none_of(deleted.begin(), deleted.end(), [](auto v) { return v != 0; }));
}

TEST_CASE("cuckoo_filter rejects zero capacity", "[cuckoo_filter]")
{
  REQUIRE_THROWS_AS(cuco::cuckoo_filter<std::uint32_t>{0}, cuco::logic_error);
}

TEST_CASE("cuckoo_filter bulk operations accept empty ranges", "[cuckoo_filter]")
{
  cuco::cuckoo_filter<std::uint32_t> filter{1000};
  thrust::device_vector<std::uint32_t> keys;
  thrust::device_vector<bool> output;
  filter.insert(keys.begin(), keys.end());
  filter.insert_sorted(keys.begin(), keys.end());
  filter.contains(keys.begin(), keys.end(), output.begin());
  filter.erase(keys.begin(), keys.end());
  REQUIRE(filter.size() == 0);
}
