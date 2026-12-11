/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "defaults.hpp"
#include "utils.hpp"

#include <benchmark_defaults.hpp>
#include <benchmark_utils.hpp>

#include <cuco/cuckoo_filter.cuh>

#include <nvbench/nvbench.cuh>

#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>

#include <memory_stats.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

using namespace cuco::benchmark;  // defaults, memory_stats

/**
 * @brief Benchmark `cuco::cuckoo_filter::erase_async` for a fraction of the inserted keys.
 */
void cuckoo_filter_erase(nvbench::state& state)
{
  using key_type    = defaults::CF_KEY;
  using filter_type = cuckoo_filter_type<>;

  auto const filter_size_mb = state.get_int64("FilterSizeMB");
  auto const load_factor    = state.get_float64("LoadFactor");
  auto const erase_percent  = state.get_int64("EraseFraction");

  filter_type filter{slots_for_filter_size_mb<filter_type>(filter_size_mb)};

  auto const num_keys  = num_keys_for_load_factor(filter, load_factor);
  auto const num_erase = std::min(
    num_keys, static_cast<std::size_t>(static_cast<double>(num_keys) * erase_percent / 100.0));

  thrust::device_vector<key_type> keys;
  generate_keys(keys, num_keys, key_type{1});

  state.add_element_count(num_erase);
  state.collect_dram_throughput();
  state.collect_l2_hit_rates();
  add_bucket_traffic<filter_type>(state, num_erase, true);

  std::size_t occupied_before = 0;
  std::size_t remaining       = 0;

  auto const mem_stats_logger = memory_stats_logger();
  state.exec(nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
    filter.clear_async({launch.get_stream()});
    filter.insert_async(keys.begin(), keys.end(), {launch.get_stream()});
    occupied_before = static_cast<std::size_t>(filter.size({launch.get_stream()}));

    timer.start();
    filter.erase_async(keys.begin(), keys.begin() + num_erase, {launch.get_stream()});
    timer.stop();

    remaining = static_cast<std::size_t>(filter.size({launch.get_stream()}));
  });

  add_filter_summary(state, filter, num_keys, remaining);

  auto const erased = occupied_before >= remaining ? occupied_before - remaining : 0;

  auto& erased_summary = state.add_summary("ErasedKeys");
  erased_summary.set_string("hint", "erase");
  erased_summary.set_string("short_name", "erased");
  erased_summary.set_string("description", "Number of keys removed by the last iteration.");
  erased_summary.set_float64("value", static_cast<double>(erased));

  auto& success_summary = state.add_summary("EraseSuccessRate");
  success_summary.set_string("hint", "percentage");
  success_summary.set_string("short_name", "erase_rate");
  success_summary.set_string("description",
                             "Fraction of requested erase operations that succeeded.");
  success_summary.set_float64(
    "value", num_erase == 0 ? 0.0 : static_cast<double>(erased) / static_cast<double>(num_erase));

  state.add_buffer_size(
    mem_stats_logger.peak_memory_usage(), "peak_memory_usage", "peak_memory_usage");
}

NVBENCH_BENCH(cuckoo_filter_erase)
  .set_name("cuckoo_filter_erase")
  .add_int64_axis("FilterSizeMB", defaults::CF_FILTER_SIZE_MB_RANGE_CACHE)
  .add_float64_axis("LoadFactor", defaults::CF_LOAD_FACTOR_RANGE_DEFAULT)
  .add_int64_axis("EraseFraction", defaults::CF_ERASE_FRACTION_RANGE);

// Full load-factor sweep:
//   .add_float64_axis("LoadFactor", defaults::CF_LOAD_FACTOR_RANGE)
