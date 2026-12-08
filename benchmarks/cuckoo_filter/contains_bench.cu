/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright (c) 2026, Tim Dortmann <dortmann@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Markus Vieth <vieth@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Bertil Schmidt <bertil.schmidt@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Parallel and Distributed Architectures <hpc@informatik.uni-mainz.de>
 */

#include "defaults.hpp"

#include <benchmark_defaults.hpp>
#include <benchmark_utils.hpp>

#include <cuco/cuckoo_filter.cuh>

#include <nvbench/nvbench.cuh>

#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>

#include <memory_stats.hpp>

using namespace cuco::benchmark;  // defaults, memory_stats

/**
 * @brief Benchmark `cuco::cuckoo_filter::contains_async`.
 */
void cuckoo_filter_contains(nvbench::state& state)
{
  using key_type = defaults::CF_KEY;

  auto const num_keys = state.get_int64("NumInputs");

  state.add_element_count(num_keys);

  using allocator_type = tracking_allocator<cuda::std::byte>;
  cuco::cuckoo_filter<key_type,
                      cuco::extent<std::size_t>,
                      cuda::thread_scope_device,
                      cuco::cuckoo_filter_policy<key_type, 16>,
                      allocator_type>
    filter{static_cast<std::size_t>(num_keys) * 2};

  thrust::device_vector<key_type> keys(num_keys);
  thrust::sequence(thrust::device, keys.begin(), keys.end(), key_type{1});
  filter.insert(keys.begin(), keys.end());

  thrust::device_vector<bool> results(num_keys, false);

  state.collect_dram_throughput();
  state.collect_l2_hit_rates();

  state.add_global_memory_reads<char>(num_keys * sizeof(key_type));
  state.add_global_memory_writes<char>(num_keys * sizeof(bool));

  auto const mem_stats_logger = memory_stats_logger();
  state.exec(nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
    timer.start();
    filter.contains_async(keys.begin(), keys.end(), results.begin(), {launch.get_stream()});
    timer.stop();
  });
  state.add_buffer_size(
    mem_stats_logger.peak_memory_usage(), "peak_memory_usage", "peak_memory_usage");
}

NVBENCH_BENCH(cuckoo_filter_contains)
  .set_name("cuckoo_filter_contains_unique_size")
  .add_int64_axis("NumInputs", defaults::CF_SIZE_RANGE);
