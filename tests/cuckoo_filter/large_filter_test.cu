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

TEST_CASE("cuckoo_filter larger-than-L2 batch keeps results in order", "[cuckoo_filter][large]")
{
  using key_type                 = std::uint64_t;
  constexpr std::size_t n        = 1u << 20;
  constexpr std::size_t capacity = 1u << 26;

  std::vector<key_type> keys(n);
  for (std::size_t i = 0; i < n; ++i) {
    keys[i] = 0x9e3779b97f4a7c15ULL * (i + 1);
  }

  std::size_t free_mem  = 0;
  std::size_t total_mem = 0;
  CUCO_CUDA_TRY(cudaMemGetInfo(&free_mem, &total_mem));
  if (free_mem < capacity * sizeof(key_type) / 2) { SKIP("Insufficient device memory"); }

  cuco::cuckoo_filter<key_type> filter{capacity};
  thrust::device_vector<key_type> d_keys(keys.begin(), keys.end());
  thrust::device_vector<bool> d_inserted(n);
  filter.insert(d_keys.begin(), d_keys.end(), d_inserted.begin());

  std::vector<bool> inserted(n);
  thrust::copy(d_inserted.begin(), d_inserted.end(), inserted.begin());
  auto const inserted_count = std::count(inserted.begin(), inserted.end(), true);
  REQUIRE(inserted_count == static_cast<std::ptrdiff_t>(n));

  thrust::device_vector<bool> d_contained(n);
  filter.contains(d_keys.begin(), d_keys.end(), d_contained.begin());
  std::vector<bool> contained(n);
  thrust::copy(d_contained.begin(), d_contained.end(), contained.begin());
  auto const contained_count = std::count(contained.begin(), contained.end(), true);
  REQUIRE(contained_count == static_cast<std::ptrdiff_t>(n));

  filter.erase(d_keys.begin(), d_keys.end());
  REQUIRE(filter.size() == 0);
}
