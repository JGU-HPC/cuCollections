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

#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>

#include <memory_stats.hpp>

#include <cstdint>

using namespace cuco::benchmark;  // defaults, memory_stats

template <bool Sorted>
void cuckoo_filter_insert_impl(nvbench::state& state)
{
  using key_type    = defaults::CF_KEY;
  using filter_type = cuckoo_filter_type<>;

  auto const filter_size_mb = state.get_int64("FilterSizeMB");
  auto const load_factor    = state.get_float64("LoadFactor");

  filter_type filter{slots_for_filter_size_mb<filter_type>(filter_size_mb)};

  auto const num_keys = num_keys_for_load_factor(filter, load_factor);

  thrust::device_vector<key_type> keys;
  generate_keys(keys, num_keys, key_type{1});

  state.add_element_count(num_keys);
  state.collect_dram_throughput();
  state.collect_l2_hit_rates();

  state.add_global_memory_reads<char>(static_cast<std::int64_t>(num_keys * sizeof(key_type)),
                                      "KeyReads");
  state.add_global_memory_writes<char>(
    static_cast<std::int64_t>(num_keys * sizeof(typename filter_type::tag_type)), "TagWrites");

  std::size_t inserted = 0;

  auto const mem_stats_logger = memory_stats_logger();
  state.exec(nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
    timer.start();
    if constexpr (Sorted) {
      filter.insert_sorted_async(keys.begin(), keys.end(), {launch.get_stream()});
    } else {
      filter.insert_async(keys.begin(), keys.end(), {launch.get_stream()});
    }
    timer.stop();

    inserted = static_cast<std::size_t>(filter.size({launch.get_stream()}));
    filter.clear_async({launch.get_stream()});
  });

  add_filter_summary(state, filter, num_keys, inserted);

  auto& inserted_summary = state.add_summary("InsertedKeys");
  inserted_summary.set_string("hint", "insert");
  inserted_summary.set_string("short_name", "inserted");
  inserted_summary.set_string("description", "Number of keys inserted by the last iteration.");
  inserted_summary.set_float64("value", static_cast<double>(inserted));

  auto& success_summary = state.add_summary("InsertSuccessRate");
  success_summary.set_string("hint", "percentage");
  success_summary.set_string("short_name", "insert_rate");
  success_summary.set_string("description", "Fraction of requested keys inserted successfully.");
  success_summary.set_float64(
    "value", num_keys == 0 ? 0.0 : static_cast<double>(inserted) / static_cast<double>(num_keys));

  state.add_buffer_size(
    mem_stats_logger.peak_memory_usage(), "peak_memory_usage", "peak_memory_usage");
}

void cuckoo_filter_insert(nvbench::state& state) { cuckoo_filter_insert_impl<false>(state); }

void cuckoo_filter_insert_sorted(nvbench::state& state) { cuckoo_filter_insert_impl<true>(state); }

NVBENCH_BENCH(cuckoo_filter_insert)
  .set_name("cuckoo_filter_insert")
  .add_int64_axis("FilterSizeMB", defaults::CF_FILTER_SIZE_MB_RANGE_CACHE)
  .add_float64_axis("LoadFactor", defaults::CF_LOAD_FACTOR_RANGE_DEFAULT);

NVBENCH_BENCH(cuckoo_filter_insert_sorted)
  .set_name("cuckoo_filter_insert_sorted")
  .add_int64_axis("FilterSizeMB", defaults::CF_FILTER_SIZE_MB_RANGE_CACHE)
  .add_float64_axis("LoadFactor", defaults::CF_LOAD_FACTOR_RANGE_DEFAULT);

// Full load-factor sweep:
//   .add_float64_axis("LoadFactor", defaults::CF_LOAD_FACTOR_RANGE)
