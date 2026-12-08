/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright (c) 2026, Tim Dortmann <dortmann@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Markus Vieth <vieth@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Bertil Schmidt <bertil.schmidt@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Parallel and Distributed Architectures <hpc@informatik.uni-mainz.de>
 */

#pragma once

#include <test_utils.hpp>

#include <thrust/count.h>
#include <thrust/device_vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace cuckoo_test {

inline std::vector<std::uint32_t> random_keys(std::size_t n, std::uint32_t seed = 42)
{
  std::mt19937 rng{seed};
  std::uniform_int_distribution<std::uint32_t> dist{1, std::numeric_limits<std::uint32_t>::max()};
  std::vector<std::uint32_t> keys(n);
  std::generate(keys.begin(), keys.end(), [&] { return dist(rng); });
  return keys;
}

template <class Filter>
std::size_t count_contains(Filter& filter, thrust::device_vector<std::uint32_t> const& keys)
{
  thrust::device_vector<bool> output(keys.size());
  filter.contains(keys.begin(), keys.end(), output.begin());
  return thrust::count(output.begin(), output.end(), true);
}

template <class Filter>
void check_contains(Filter& filter,
                    std::vector<std::uint32_t> const& keys,
                    std::size_t expected_found)
{
  thrust::device_vector<std::uint32_t> d_keys(keys.begin(), keys.end());
  REQUIRE(count_contains(filter, d_keys) == expected_found);
}

}  // namespace cuckoo_test
