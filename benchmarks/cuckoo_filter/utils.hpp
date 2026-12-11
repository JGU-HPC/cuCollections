/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "defaults.hpp"

#include <cuco/cuckoo_filter.cuh>
#include <cuco/cuckoo_filter_policy.cuh>

#include <nvbench/nvbench.cuh>

#include <cuda/std/cstddef>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>

#include <memory_stats.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace cuco::benchmark {

template <std::size_t FingerprintBits = defaults::CF_FINGERPRINT_BITS>
using cuckoo_filter_type =
  cuco::cuckoo_filter<defaults::CF_KEY,
                      cuco::extent<std::size_t>,
                      cuda::thread_scope_device,
                      cuco::cuckoo_filter_policy<defaults::CF_KEY, FingerprintBits>,
                      tracking_allocator<cuda::std::byte>>;

/**
 * @brief Returns the requested slot count for a filter of the given size.
 *
 * The cuckoo filter stores one tag per slot. This converts the user-facing footprint in MiB to
 * the number of slots that fit into it.
 */
template <typename FilterType>
std::size_t slots_for_filter_size_mb(std::int64_t filter_size_mb)
{
  auto const bytes = static_cast<std::size_t>(filter_size_mb) * 1024 * 1024;
  return bytes / sizeof(typename FilterType::tag_type);
}

/**
 * @brief Returns the number of keys to insert for a target load factor.
 */
template <typename FilterType>
std::size_t num_keys_for_load_factor(FilterType const& filter, double load_factor)
{
  return static_cast<std::size_t>(std::floor(static_cast<double>(filter.capacity()) * load_factor));
}

/**
 * @brief Returns the allocated bucket storage in bytes.
 */
template <typename FilterType>
std::size_t filter_memory_bytes(FilterType const& filter)
{
  return static_cast<std::size_t>(filter.bucket_capacity()) *
         sizeof(typename FilterType::bucket_type);
}

/**
 * @brief Fills a device vector with a contiguous key range.
 */
template <typename Key>
void generate_keys(thrust::device_vector<Key>& keys, std::size_t num_keys, Key first_key)
{
  keys.resize(num_keys);
  thrust::sequence(thrust::device, keys.begin(), keys.end(), first_key);
}

/**
 * @brief Adds the cuckoo-filter-specific size and occupancy summaries.
 */
template <typename FilterType>
void add_filter_summary(nvbench::state& state,
                        FilterType const& filter,
                        std::size_t num_keys,
                        std::size_t occupied_slots)
{
  auto const memory   = filter_memory_bytes(filter);
  auto const capacity = static_cast<double>(filter.capacity());

  auto& memory_summary = state.add_summary("FilterMemoryBytes");
  memory_summary.set_string("hint", "bytes");
  memory_summary.set_string("short_name", "filter_mem");
  memory_summary.set_string("description", "Allocated cuckoo-filter bucket storage in bytes.");
  memory_summary.set_int64("value", static_cast<nvbench::int64_t>(memory));

  auto& bits_summary = state.add_summary("BitsPerItem");
  bits_summary.set_string("short_name", "bits/item");
  bits_summary.set_string("description", "Filter storage bits per inserted key.");
  bits_summary.set_float64(
    "value",
    num_keys == 0 ? 0.0 : static_cast<double>(memory) * 8.0 / static_cast<double>(num_keys));

  auto& occupancy_summary = state.add_summary("LoadFactor");
  occupancy_summary.set_string("hint", "percentage");
  occupancy_summary.set_string("short_name", "load");
  occupancy_summary.set_string("description", "Occupied slots divided by filter capacity.");
  occupancy_summary.set_float64(
    "value", capacity == 0.0 ? 0.0 : static_cast<double>(occupied_slots) / capacity);
}

/**
 * @brief Adds the false-positive-rate summary for negative lookups.
 */
inline void add_fpr_summary(nvbench::state& state,
                            std::size_t false_positives,
                            std::size_t num_queries)
{
  auto& summary = state.add_summary("FalsePositiveRate");
  summary.set_string("hint", "percentage");
  summary.set_string("short_name", "FPR");
  summary.set_string("description", "False-positive rate of the cuckoo filter.");
  summary.set_float64("value",
                      num_queries == 0
                        ? 0.0
                        : static_cast<double>(false_positives) / static_cast<double>(num_queries));
}

/**
 * @brief Adds the per-query bucket traffic estimate shared by query and erase benchmarks.
 */
template <typename FilterType>
void add_bucket_traffic(nvbench::state& state, std::size_t num_queries, bool write_buckets)
{
  state.add_global_memory_reads<char>(
    static_cast<std::int64_t>(num_queries * sizeof(typename FilterType::key_type)), "KeyReads");
  state.add_global_memory_reads<char>(
    static_cast<std::int64_t>(2 * num_queries * sizeof(typename FilterType::bucket_type)),
    "BucketReads");
  if (write_buckets) {
    state.add_global_memory_writes<char>(
      static_cast<std::int64_t>(num_queries * sizeof(typename FilterType::tag_type)), "TagWrites");
  }
}

}  // namespace cuco::benchmark
