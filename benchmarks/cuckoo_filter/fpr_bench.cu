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

#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>

#include <memory_stats.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

using namespace cuco::benchmark;  // defaults, memory_stats

/**
 * @brief Benchmark false-positive lookups across fingerprint widths.
 */
template <nvbench::int32_t FingerprintBits>
void cuckoo_filter_fpr(nvbench::state& state,
                       nvbench::type_list<nvbench::enum_type<FingerprintBits>>)
{
  using key_type    = defaults::CF_KEY;
  using filter_type = cuckoo_filter_type<static_cast<std::size_t>(FingerprintBits)>;

  auto const filter_size_mb = state.get_int64("FilterSizeMB");
  auto const load_factor    = state.get_float64("LoadFactor");

  filter_type filter{slots_for_filter_size_mb<filter_type>(filter_size_mb)};

  auto const num_keys = num_keys_for_load_factor(filter, load_factor);

  thrust::device_vector<key_type> inserted_keys;
  generate_keys(inserted_keys, num_keys, key_type{1});
  filter.insert(inserted_keys.begin(), inserted_keys.end());

  auto const num_queries =
    std::min(num_keys, static_cast<std::size_t>(defaults::CF_FPR_SAMPLE_SIZE));

  thrust::device_vector<key_type> negative_keys;
  generate_keys(negative_keys, num_queries, static_cast<key_type>(num_keys + 1));

  thrust::device_vector<bool> results(num_queries, false);

  state.add_element_count(num_queries);
  state.collect_dram_throughput();
  state.collect_l2_hit_rates();
  add_bucket_traffic<filter_type>(state, num_queries, false);

  auto const mem_stats_logger = memory_stats_logger();
  state.exec(nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
    timer.start();
    filter.contains_async(
      negative_keys.begin(), negative_keys.end(), results.begin(), {launch.get_stream()});
    timer.stop();
  });

  auto const false_positives = thrust::count(thrust::device, results.begin(), results.end(), true);
  add_fpr_summary(state, static_cast<std::size_t>(false_positives), num_queries);
  add_filter_summary(state, filter, num_keys, static_cast<std::size_t>(filter.size()));

  state.add_buffer_size(
    mem_stats_logger.peak_memory_usage(), "peak_memory_usage", "peak_memory_usage");
}

NVBENCH_BENCH_TYPES(cuckoo_filter_fpr, NVBENCH_TYPE_AXES(nvbench::enum_type_list<8, 16, 32>))
  .set_name("cuckoo_filter_fpr")
  .set_type_axes_names({"FingerprintBits"})
  .add_int64_axis("FilterSizeMB", defaults::CF_FILTER_SIZE_MB_RANGE_CACHE)
  .add_float64_axis("LoadFactor", defaults::CF_LOAD_FACTOR_RANGE_DEFAULT);

// Full load-factor sweep:
//   .add_float64_axis("LoadFactor", defaults::CF_LOAD_FACTOR_RANGE)
