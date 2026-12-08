/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright (c) 2026, Tim Dortmann <dortmann@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Markus Vieth <vieth@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Bertil Schmidt <bertil.schmidt@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Parallel and Distributed Architectures <hpc@informatik.uni-mainz.de>
 */

#pragma once

#include <cuco/cuckoo_filter_policy.cuh>
#include <cuco/detail/cuckoo_filter/cuckoo_filter_impl.cuh>

#include <cuda/atomic>
#include <cuda/std/atomic>

#include <cstddef>

namespace cuco {

/**
 * @brief Non-owning, trivially copyable reference to a `cuco::cuckoo_filter`.
 *
 * A ref captures the device-resident filter state and the filter's bucket count. It never
 * allocates, frees, synchronizes, or throws from device code. Pass it by value to kernels.
 *
 * @tparam Key Key type
 * @tparam Extent Extent type used by the owning filter
 * @tparam Scope The scope in which operations are performed by individual threads
 * @tparam Policy Filter policy type (see `cuco/cuckoo_filter_policy.cuh`)
 */
template <class Key, class Extent, cuda::thread_scope Scope, class Policy>
class cuckoo_filter_ref {
  static_assert(Scope == cuda::thread_scope_device,
                "cuckoo_filter_ref currently supports device-scope atomics only");

  using impl_type = detail::cuckoo_filter_impl<Policy>;

 public:
  static constexpr auto thread_scope = Scope;                ///< CUDA thread scope
  static constexpr auto bucket_size  = Policy::bucket_size;  ///< Slots per bucket
  static constexpr auto fingerprint_bits =
    Policy::usable_fingerprint_bits;  ///< Usable fingerprint bits

  using key_type    = Key;                                 ///< Key type
  using extent_type = Extent;                              ///< Extent type
  using size_type   = typename extent_type::value_type;    ///< Extent value type
  using policy_type = Policy;                              ///< Policy type
  using tag_type    = typename Policy::tag_type;           ///< Fingerprint type
  using bucket_type = typename impl_type::bucket_storage;  ///< Bucket storage type

  /**
   * @brief Constructs a ref over caller-owned device storage.
   *
   * @param buckets Device bucket storage
   * @param num_buckets Number of buckets in the storage
   * @param counter Device occupancy counter
   */
  __host__ __device__ explicit constexpr cuckoo_filter_ref(
    bucket_type* buckets, size_type num_buckets, cuda::std::atomic<std::size_t>* counter) noexcept;

  /**
   * @brief Returns the number of buckets in the filter.
   *
   * @return Number of buckets
   */
  [[nodiscard]] __host__ __device__ constexpr size_type bucket_capacity() const noexcept;

  /**
   * @brief Returns the total number of slots in the filter.
   *
   * @return Number of slots (`bucket_capacity() * bucket_size`)
   */
  [[nodiscard]] __host__ __device__ constexpr size_type capacity() const noexcept;

  /**
   * @brief Returns the underlying bucket storage pointer.
   *
   * @return Pointer to device bucket storage
   */
  [[nodiscard]] __host__ __device__ constexpr typename impl_type::bucket_storage* data()
    const noexcept;

  /**
   * @brief Inserts a key into the filter.
   *
   * @param key Key to insert
   * @return `true` if the key was inserted, `false` if the eviction budget was exhausted.
   *         When `false` is returned the filter may have evicted another key, so a failed
   *         insertion should be treated as a filter-full condition.
   */
  template <class ProbeKey>
  [[nodiscard]] __device__ bool insert(ProbeKey const& key);

  /**
   * @brief Checks whether a key may be present in the filter.
   *
   * @param key Key to query
   * @return `true` if the key may be present, `false` if it is definitely absent
   */
  template <class ProbeKey>
  [[nodiscard]] __device__ bool contains(ProbeKey const& key) const;

  /**
   * @brief Removes a key from the filter.
   *
   * @param key Key to remove
   * @return `true` if a matching fingerprint was found and removed
   */
  template <class ProbeKey>
  [[nodiscard]] __device__ bool erase(ProbeKey const& key);

  /**
   * @brief Cooperatively erases all information from the filter.
   *
   * @tparam CG Cooperative Group type
   * @param group The Cooperative Group this operation is executed with
   */
  template <class CG>
  __device__ void clear(CG group);

 private:
  bucket_type* d_buckets_{};                          ///< Device bucket storage
  size_type num_buckets_{};                           ///< Number of buckets
  cuda::std::atomic<std::size_t>* d_num_occupied_{};  ///< Device occupancy counter

  /// @return Temporary implementation view over the stored device state
  [[nodiscard]] __host__ __device__ constexpr impl_type view() const noexcept
  {
    return impl_type{d_buckets_, num_buckets_, d_num_occupied_};
  }
};

}  // namespace cuco

#include <cuco/detail/cuckoo_filter/cuckoo_filter_ref.inl>
