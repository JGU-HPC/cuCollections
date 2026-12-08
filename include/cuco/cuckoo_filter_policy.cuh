/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright (c) 2026, Tim Dortmann <dortmann@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Markus Vieth <vieth@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Bertil Schmidt <bertil.schmidt@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Parallel and Distributed Architectures <hpc@informatik.uni-mainz.de>
 */

#pragma once

#include <cuco/cuckoo_filter_eviction_policy.cuh>
#include <cuco/detail/cuckoo_filter/cuckoo_filter_policy.cuh>

#include <cstddef>
#include <cstdint>

namespace cuco {

/**
 * @brief XOR-based alternate-bucket policy for `cuco::cuckoo_filter`.
 *
 * This is the traditional partial-key cuckoo hashing scheme. Both candidate buckets live in the
 * same aligned block of at most 65,536 buckets.
 *
 * @tparam Key Key type
 * @tparam Tag Fingerprint type
 * @tparam FingerprintBits Number of fingerprint bits
 * @tparam BucketSize Number of slots per bucket
 */
template <typename Key, typename Tag, std::size_t FingerprintBits, std::size_t BucketSize>
using xor_alt_bucket_policy = detail::xor_alt_bucket_policy<Key, Tag, FingerprintBits, BucketSize>;

/**
 * @brief Addition/subtraction alternate-bucket policy for `cuco::cuckoo_filter`.
 *
 * @tparam Key Key type
 * @tparam Tag Fingerprint type
 * @tparam FingerprintBits Number of fingerprint bits
 * @tparam BucketSize Number of slots per bucket
 */
template <typename Key, typename Tag, std::size_t FingerprintBits, std::size_t BucketSize>
using add_sub_alt_bucket_policy =
  detail::add_sub_alt_bucket_policy<Key, Tag, FingerprintBits, BucketSize>;

/**
 * @brief Offset alternate-bucket policy for `cuco::cuckoo_filter`.
 *
 * @tparam Key Key type
 * @tparam Tag Fingerprint type
 * @tparam FingerprintBits Number of fingerprint bits
 * @tparam BucketSize Number of slots per bucket
 */
template <typename Key, typename Tag, std::size_t FingerprintBits, std::size_t BucketSize>
using offset_alt_bucket_policy =
  detail::offset_alt_bucket_policy<Key, Tag, FingerprintBits, BucketSize>;

/**
 * @brief Compile-time configuration for `cuco::cuckoo_filter`.
 *
 * @tparam Key Key type
 * @tparam FingerprintBits Number of fingerprint storage bits (8, 16, or 32). One bit is
 * reserved for the overflow mask and offset-based alternate-bucket policies reserve one more
 * for the choice bit, so the usable fingerprint width is exposed as `usable_fingerprint_bits`.
 * @tparam MaxEvictions Maximum eviction attempts per insertion
 * @tparam BlockSize CUDA block size used by bulk kernels
 * @tparam BucketSize Number of slots per bucket; must be a power of two
 * @tparam AltBucketPolicy Alternate-bucket computation policy
 * @tparam EvictionPolicy Eviction strategy (BFS or DFS)
 * @tparam word_type Atomic word type (`std::uint32_t` or `std::uint64_t`)
 */
template <typename Key,
          std::size_t FingerprintBits,
          std::size_t MaxEvictions = 500,
          std::size_t BlockSize    = 256,
          std::size_t BucketSize   = 16,
          template <typename, typename, std::size_t, std::size_t> class alt_bucket_policy =
            detail::xor_alt_bucket_policy,
          cuckoo_eviction_policy EvictionPolicy = cuckoo_eviction_policy::bfs,
          typename word_type                    = std::uint64_t>
using cuckoo_filter_policy = detail::cuckoo_filter_config<Key,
                                                          FingerprintBits,
                                                          MaxEvictions,
                                                          BlockSize,
                                                          BucketSize,
                                                          alt_bucket_policy,
                                                          EvictionPolicy,
                                                          word_type>;

}  // namespace cuco
