/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright (c) 2026, Tim Dortmann <dortmann@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Markus Vieth <vieth@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Bertil Schmidt <bertil.schmidt@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Parallel and Distributed Architectures <hpc@informatik.uni-mainz.de>
 */

#include <test_utils.hpp>

#include <cuco/cuckoo_filter.cuh>

#include <thrust/device_vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

template <class Policy>
void run_policy_test()
{
  using filter_type = cuco::
    cuckoo_filter<std::uint64_t, cuco::extent<std::size_t>, cuda::thread_scope_device, Policy>;
  constexpr std::size_t n = 20000;
  std::vector<std::uint64_t> keys(n);
  for (std::size_t i = 0; i < n; ++i) {
    keys[i] = 0x9e3779b97f4a7c15ULL * (i + 1);
  }

  thrust::device_vector<std::uint64_t> d_keys(keys.begin(), keys.end());
  filter_type filter{n * 2};
  filter.insert(d_keys.begin(), d_keys.end());

  thrust::device_vector<bool> d_output(n);
  filter.contains(d_keys.begin(), d_keys.end(), d_output.begin());
  std::vector<bool> output(n);
  thrust::copy(d_output.begin(), d_output.end(), output.begin());
  auto const found = std::count(output.begin(), output.end(), true);
  REQUIRE(found == static_cast<std::ptrdiff_t>(n));
}

}  // namespace

TEST_CASE("cuckoo_filter 8-bit fingerprint policy", "[cuckoo_filter][policy]")
{
  run_policy_test<cuco::cuckoo_filter_policy<std::uint64_t, 8>>();
}

TEST_CASE("cuckoo_filter 32-bit fingerprint policy", "[cuckoo_filter][policy]")
{
  run_policy_test<cuco::cuckoo_filter_policy<std::uint64_t, 32>>();
}

TEST_CASE("cuckoo_filter bucket size 8 and DFS", "[cuckoo_filter][policy]")
{
  using policy = cuco::cuckoo_filter_policy<std::uint64_t,
                                            16,
                                            500,
                                            256,
                                            8,
                                            cuco::xor_alt_bucket_policy,
                                            cuco::cuckoo_eviction_policy::dfs>;
  run_policy_test<policy>();
}

TEST_CASE("cuckoo_filter 32-bit words with bucket size 8", "[cuckoo_filter][policy]")
{
  using policy = cuco::cuckoo_filter_policy<std::uint64_t,
                                            16,
                                            500,
                                            256,
                                            8,
                                            cuco::xor_alt_bucket_policy,
                                            cuco::cuckoo_eviction_policy::bfs,
                                            std::uint32_t>;
  run_policy_test<policy>();
}

TEST_CASE("cuckoo_filter add-sub alternate bucket policy", "[cuckoo_filter][policy]")
{
  using policy =
    cuco::cuckoo_filter_policy<std::uint64_t, 16, 500, 256, 16, cuco::add_sub_alt_bucket_policy>;
  run_policy_test<policy>();
}

TEST_CASE("cuckoo_filter offset alternate bucket policy", "[cuckoo_filter][policy]")
{
  using policy =
    cuco::cuckoo_filter_policy<std::uint64_t, 16, 500, 256, 16, cuco::offset_alt_bucket_policy>;
  run_policy_test<policy>();
}
