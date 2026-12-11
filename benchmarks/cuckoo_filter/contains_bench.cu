/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright (c) 2026, Tim Dortmann <dortmann@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Markus Vieth <vieth@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Bertil Schmidt <bertil.schmidt@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Parallel and Distributed Architectures <hpc@informatik.uni-mainz.de>
 */

#include "defaults.hpp"
#include "utils.hpp"

#include <benchmark_defaults.hpp>
#include <benchmark_utils.hpp>

#include <cuco/cuckoo_filter.cuh>

#include <nvbench/nvbench.cuh>

#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>

#include <memory_stats.hpp>

#include <cstddef>
#include <cstdint>

using namespace cuco::benchmark;  // defaults, memory_stats

template <bool Positive>
void cuckoo_filter_contains_impl(nvbench::state& state)
{
  using key_type    = defaults::CF_KEY;
  using filter_type = cuckoo_filter_type<>;

  auto const filter_size_mb = state.get_int64("FilterSizeMB");
  auto const load_factor    = state.get_float64("LoadFactor");

  filter_type filter{slots_for_filter_size_mb<filter_type>(filter_size_mb)};

  auto const num_keys = num_keys_for_load_factor(filter, load_factor);

  thrust::device_vector<key_type> inserted_keys;
  generate_keys(inserted_keys, num_keys, key_type{1});
  filter.insert(inserted_keys.begin(), inserted_keys.end());

  thrust::device_vector<key_type> query_keys;
  if constexpr (Positive) {
    query_keys = inserted_keys;
  } else {
    generate_keys(query_keys, num_keys, static_cast<key_type>(num_keys + 1));
  }

  thrust::device_vector<bool> results(num_keys, false);

  state.add_element_count(num_keys);
  state.collect_dram_throughput();
  state.collect_l2_hit_rates();
  add_bucket_traffic<filter_type>(state, num_keys, false);

  auto const mem_stats_logger = memory_stats_logger();
  state.exec(nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
    timer.start();
    filter.contains_async(
      query_keys.begin(), query_keys.end(), results.begin(), {launch.get_stream()});
    timer.stop();
  });

  add_filter_summary(state, filter, num_keys, static_cast<std::size_t>(filter.size()));

  if constexpr (not Positive) {
    auto const false_positives =
      thrust::count(thrust::device, results.begin(), results.end(), true);
    add_fpr_summary(state, static_cast<std::size_t>(false_positives), num_keys);
  }

  state.add_buffer_size(
    mem_stats_logger.peak_memory_usage(), "peak_memory_usage", "peak_memory_usage");
}

void cuckoo_filter_contains_positive(nvbench::state& state)
{ cuckoo_filter_contains_impl<true>(state); }

void cuckoo_filter_contains_negative(nvbench::state& state)
{ cuckoo_filter_contains_impl<false>(state); }

NVBENCH_BENCH(cuckoo_filter_contains_positive)
  .set_name("cuckoo_filter_contains_positive")
  .add_int64_axis("FilterSizeMB", defaults::CF_FILTER_SIZE_MB_RANGE_CACHE)
  .add_float64_axis("LoadFactor", defaults::CF_LOAD_FACTOR_RANGE_DEFAULT);

NVBENCH_BENCH(cuckoo_filter_contains_negative)
  .set_name("cuckoo_filter_contains_negative")
  .add_int64_axis("FilterSizeMB", defaults::CF_FILTER_SIZE_MB_RANGE_CACHE)
  .add_float64_axis("LoadFactor", defaults::CF_LOAD_FACTOR_RANGE_DEFAULT);

// Full load-factor sweep:
//   .add_float64_axis("LoadFactor", defaults::CF_LOAD_FACTOR_RANGE)
