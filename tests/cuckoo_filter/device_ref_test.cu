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

#include <cooperative_groups.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace cg = cooperative_groups;

namespace {

template <class Ref, class Key>
__global__ void insert_kernel(Ref ref, Key const* keys, bool* output, std::size_t n)
{
  auto const i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { output[i] = ref.insert(keys[i]); }
}

template <class Ref, class Key>
__global__ void contains_kernel(Ref ref, Key const* keys, bool* output, std::size_t n)
{
  auto const i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { output[i] = ref.contains(keys[i]); }
}

template <class Ref, class Key>
__global__ void erase_kernel(Ref ref, Key const* keys, bool* output, std::size_t n)
{
  auto const i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { output[i] = ref.erase(keys[i]); }
}

template <class Ref>
__global__ void clear_kernel(Ref ref)
{
  ref.clear(cg::this_thread_block());
}

}  // namespace

TEST_CASE("cuckoo_filter device ref insert contains erase", "[cuckoo_filter][device]")
{
  using key_type          = std::uint64_t;
  constexpr std::size_t n = 5000;
  std::vector<key_type> keys(n);
  for (std::size_t i = 0; i < n; ++i) {
    keys[i] = 0x9e3779b97f4a7c15ULL * (i + 1);
  }

  cuco::cuckoo_filter<key_type> filter{n * 2};
  auto ref = filter.ref();

  thrust::device_vector<key_type> d_keys(keys.begin(), keys.end());
  thrust::device_vector<bool> d_results(n);

  auto const grid = static_cast<unsigned>((n + 255) / 256);
  insert_kernel<<<grid, 256>>>(
    ref, thrust::raw_pointer_cast(d_keys.data()), thrust::raw_pointer_cast(d_results.data()), n);

  REQUIRE(
    cuco::test::all_of(d_results.begin(), d_results.end(), [] __device__(bool v) { return v; }));

  contains_kernel<<<grid, 256>>>(
    ref, thrust::raw_pointer_cast(d_keys.data()), thrust::raw_pointer_cast(d_results.data()), n);
  REQUIRE(
    cuco::test::all_of(d_results.begin(), d_results.end(), [] __device__(bool v) { return v; }));

  erase_kernel<<<grid, 256>>>(
    ref, thrust::raw_pointer_cast(d_keys.data()), thrust::raw_pointer_cast(d_results.data()), n);
  REQUIRE(
    cuco::test::all_of(d_results.begin(), d_results.end(), [] __device__(bool v) { return v; }));

  contains_kernel<<<grid, 256>>>(
    ref, thrust::raw_pointer_cast(d_keys.data()), thrust::raw_pointer_cast(d_results.data()), n);
  REQUIRE(
    cuco::test::none_of(d_results.begin(), d_results.end(), [] __device__(bool v) { return v; }));
}

TEST_CASE("cuckoo_filter device ref clear", "[cuckoo_filter][device]")
{
  using key_type          = std::uint64_t;
  constexpr std::size_t n = 1024;
  std::vector<key_type> keys(n);
  for (std::size_t i = 0; i < n; ++i) {
    keys[i] = i + 1;
  }

  cuco::cuckoo_filter<key_type> filter{n * 2};
  thrust::device_vector<key_type> d_keys(keys.begin(), keys.end());
  filter.insert(d_keys.begin(), d_keys.end());
  REQUIRE(filter.size() == n);

  auto ref = filter.ref();
  clear_kernel<<<1, 256>>>(ref);
  REQUIRE(filter.size() == 0);
}
