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
#include <cuco/cuckoo_filter_ref.cuh>
#include <cuco/detail/cuckoo_filter/cuckoo_filter_impl.cuh>
#include <cuco/detail/error.hpp>
#include <cuco/detail/storage/storage_base.cuh>
#include <cuco/extent.cuh>
#include <cuco/utility/allocator.hpp>

#include <cuda/std/atomic>
#include <cuda/std/cstddef>
#include <cuda/stream>
#include <thrust/device_ptr.h>

#include <cstddef>
#include <iterator>
#include <memory>
#include <type_traits>
#include <utility>

namespace cuco {

/**
 * @brief A GPU-accelerated Cuckoo filter.
 *
 * `cuckoo_filter` is a fixed-capacity approximate set-membership filter. It supports host-side
 * bulk insertion, lookup, and deletion over device-accessible iterator ranges, and device-side
 * per-key operations through `cuckoo_filter_ref`.
 *
 * The filter is configured by `cuco::cuckoo_filter_policy`, which selects fingerprint width,
 * bucket size, eviction strategy, alternate-bucket policy, and atomic word type. The bucket count
 * is rounded up as required by the alternate-bucket policy: a power of two for XOR-based
 * policies, an even number for add/subtract policies, and an arbitrary rounded count for offset
 * policies. The usable capacity is returned by `capacity()`.
 *
 * @tparam Key Key type
 * @tparam Extent Size type used to determine the requested capacity
 * @tparam Scope The scope in which operations are performed by individual threads
 * @tparam Policy Filter policy type (see `cuco/cuckoo_filter_policy.cuh`)
 * @tparam Allocator Allocator type used for bucket storage
 */
template <class Key,
          class Extent             = cuco::extent<std::size_t>,
          cuda::thread_scope Scope = cuda::thread_scope_device,
          class Policy             = cuco::cuckoo_filter_policy<Key, 16>,
          class Allocator          = cuco::cuda_allocator<cuda::std::byte>>
class cuckoo_filter {
  static_assert(Scope == cuda::thread_scope_device,
                "cuckoo_filter currently supports device-scope atomics only");

  using impl_type = detail::cuckoo_filter_impl<Policy>;

 public:
  static constexpr auto thread_scope = Scope;                ///< CUDA thread scope
  static constexpr auto bucket_size  = Policy::bucket_size;  ///< Slots per bucket
  static constexpr auto fingerprint_bits =
    Policy::usable_fingerprint_bits;  ///< Usable fingerprint bits

  using key_type       = Key;                                 ///< Key type
  using extent_type    = Extent;                              ///< Extent type
  using size_type      = typename extent_type::value_type;    ///< Extent value type
  using policy_type    = Policy;                              ///< Policy type
  using tag_type       = typename Policy::tag_type;           ///< Fingerprint type
  using bucket_type    = typename impl_type::bucket_storage;  ///< Bucket storage type
  using allocator_type = typename std::allocator_traits<Allocator>::template rebind_alloc<
    bucket_type>;  ///< Allocator type rebound to bucket storage
  using storage_type =
    std::unique_ptr<bucket_type,
                    cuco::detail::custom_deleter<std::size_t, allocator_type>>;  ///< Bucket storage
  using counter_type = cuda::std::atomic<std::size_t>;  ///< Occupancy counter type
  using counter_allocator_type =
    typename std::allocator_traits<Allocator>::template rebind_alloc<counter_type>;
  using counter_storage_type =
    std::unique_ptr<counter_type,
                    cuco::detail::custom_deleter<std::size_t, counter_allocator_type>>;

  /**
   * @brief Non-owning device reference type.
   *
   * @tparam new_scope Thread scope of the ref
   */
  template <cuda::thread_scope new_scope = Scope>
  using ref_type = cuckoo_filter_ref<Key, Extent, new_scope, Policy>;

  cuckoo_filter(cuckoo_filter const&)            = delete;  ///< Copy construction is disabled
  cuckoo_filter& operator=(cuckoo_filter const&) = delete;  ///< Copy assignment is disabled

  /**
   * @brief Move constructor.
   */
  cuckoo_filter(cuckoo_filter&& other) noexcept;

  /**
   * @brief Move-assignment operator.
   *
   * @return Reference to this filter
   */
  cuckoo_filter& operator=(cuckoo_filter&& other) noexcept;

  /**
   * @brief Destroys the filter and releases all device storage.
   */
  ~cuckoo_filter();

  /**
   * @brief Constructs a cuckoo filter with the requested capacity.
   *
   * The requested capacity is rounded up to a whole number of buckets and the bucket count is
   * rounded up as required by the alternate-bucket policy: a power of two for XOR-based
   * policies, an even number for add/subtract policies, and an arbitrary rounded count for
   * offset policies. Use `capacity()` to obtain the actual usable slot count.
   *
   * @param capacity Requested number of slots
   * @param alloc Allocator used for bucket storage
   * @param stream CUDA stream used to initialize the filter
   */
  __host__ explicit cuckoo_filter(Extent capacity,
                                  Allocator const& alloc  = {},
                                  cuda::stream_ref stream = cuda::stream_ref{
                                    cudaStream_t{nullptr}});

  /**
   * @brief Clears the filter.
   *
   * @param stream CUDA stream used for the operation
   */
  __host__ void clear(cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Asynchronously clears the filter.
   *
   * @param stream CUDA stream used for the operation
   */
  __host__ void clear_async(cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Inserts all keys in `[first, last)`.
   *
   * Insertions that exhaust the eviction budget may displace another key, so a partially
   * successful batch should be treated as a filter-full condition.
   *
   * @tparam InputIt Device-accessible random-access input iterator
   * @param first Beginning of the key range
   * @param last End of the key range
   * @param stream CUDA stream used for the operation
   */
  template <class InputIt>
  __host__ void insert(InputIt first,
                       InputIt last,
                       cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Inserts all keys in `[first, last)` and writes per-key success flags.
   *
   * A `false` flag means the key could not be placed without exhausting the eviction budget.
   * Such a failure may have displaced another key, so a batch containing failures should be
   * treated as a filter-full condition.
   *
   * @tparam InputIt Device-accessible random-access input iterator
   * @tparam OutputIt Device-accessible output iterator of `bool`
   * @param first Beginning of the key range
   * @param last End of the key range
   * @param output_begin Beginning of the output range
   * @param stream CUDA stream used for the operation
   */
  template <class InputIt, class OutputIt>
  __host__ void insert(InputIt first,
                       InputIt last,
                       OutputIt output_begin,
                       cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Inserts all keys in `[first, last)` after sorting them by bucket.
   *
   * @tparam InputIt Device-accessible random-access input iterator
   * @param first Beginning of the key range
   * @param last End of the key range
   * @param stream CUDA stream used for the operation
   */
  template <class InputIt>
  __host__ void insert_sorted(InputIt first,
                              InputIt last,
                              cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Inserts all keys in `[first, last)` after sorting and writes per-key success flags.
   *
   * @tparam InputIt Device-accessible random-access input iterator
   * @tparam OutputIt Device-accessible output iterator of `bool`
   * @param first Beginning of the key range
   * @param last End of the key range
   * @param output_begin Beginning of the output range
   * @param stream CUDA stream used for the operation
   */
  template <class InputIt, class OutputIt>
  __host__ void insert_sorted(InputIt first,
                              InputIt last,
                              OutputIt output_begin,
                              cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Checks all keys in `[first, last)` and writes one result per key.
   *
   * @tparam InputIt Device-accessible random-access input iterator
   * @tparam OutputIt Device-accessible output iterator of `bool`
   * @param first Beginning of the key range
   * @param last End of the key range
   * @param output_begin Beginning of the output range
   * @param stream CUDA stream used for the operation
   */
  template <class InputIt, class OutputIt>
  __host__ void contains(InputIt first,
                         InputIt last,
                         OutputIt output_begin,
                         cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Removes all keys in `[first, last)` that are present.
   *
   * @tparam InputIt Device-accessible random-access input iterator
   * @param first Beginning of the key range
   * @param last End of the key range
   * @param stream CUDA stream used for the operation
   */
  template <class InputIt>
  __host__ void erase(InputIt first,
                      InputIt last,
                      cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Removes all keys in `[first, last)` and writes per-key success flags.
   *
   * @tparam InputIt Device-accessible random-access input iterator
   * @tparam OutputIt Device-accessible output iterator of `bool`
   * @param first Beginning of the key range
   * @param last End of the key range
   * @param output_begin Beginning of the output range
   * @param stream CUDA stream used for the operation
   */
  template <class InputIt, class OutputIt>
  __host__ void erase(InputIt first,
                      InputIt last,
                      OutputIt output_begin,
                      cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Asynchronously inserts all keys in `[first, last)`.
   *
   * @tparam InputIt Device-accessible random-access input iterator
   * @param first Beginning of the key range
   * @param last End of the key range
   * @param stream CUDA stream used for the operation
   */
  template <class InputIt>
  __host__ void insert_async(InputIt first,
                             InputIt last,
                             cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Asynchronously inserts all keys in `[first, last)` and writes per-key success flags.
   *
   * @tparam InputIt Device-accessible random-access input iterator
   * @tparam OutputIt Device-accessible output iterator of `bool`
   * @param first Beginning of the key range
   * @param last End of the key range
   * @param output_begin Beginning of the output range
   * @param stream CUDA stream used for the operation
   */
  template <class InputIt, class OutputIt>
  __host__ void insert_async(InputIt first,
                             InputIt last,
                             OutputIt output_begin,
                             cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Asynchronously inserts all keys in `[first, last)` after sorting them by bucket.
   *
   * @tparam InputIt Device-accessible random-access input iterator
   * @param first Beginning of the key range
   * @param last End of the key range
   * @param stream CUDA stream used for the operation
   */
  template <class InputIt>
  __host__ void insert_sorted_async(
    InputIt first, InputIt last, cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Asynchronously inserts sorted keys and writes per-key success flags.
   *
   * @tparam InputIt Device-accessible random-access input iterator
   * @tparam OutputIt Device-accessible output iterator of `bool`
   * @param first Beginning of the key range
   * @param last End of the key range
   * @param output_begin Beginning of the output range
   * @param stream CUDA stream used for the operation
   */
  template <class InputIt, class OutputIt>
  __host__ void insert_sorted_async(InputIt first,
                                    InputIt last,
                                    OutputIt output_begin,
                                    cuda::stream_ref stream = cuda::stream_ref{
                                      cudaStream_t{nullptr}});

  /**
   * @brief Asynchronously checks all keys in `[first, last)`.
   *
   * @tparam InputIt Device-accessible random-access input iterator
   * @tparam OutputIt Device-accessible output iterator of `bool`
   * @param first Beginning of the key range
   * @param last End of the key range
   * @param output_begin Beginning of the output range
   * @param stream CUDA stream used for the operation
   */
  template <class InputIt, class OutputIt>
  __host__ void contains_async(InputIt first,
                               InputIt last,
                               OutputIt output_begin,
                               cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Asynchronously removes all keys in `[first, last)` that are present.
   *
   * @tparam InputIt Device-accessible random-access input iterator
   * @param first Beginning of the key range
   * @param last End of the key range
   * @param stream CUDA stream used for the operation
   */
  template <class InputIt>
  __host__ void erase_async(InputIt first,
                            InputIt last,
                            cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Asynchronously removes all keys in `[first, last)` and writes per-key success flags.
   *
   * @tparam InputIt Device-accessible random-access input iterator
   * @tparam OutputIt Device-accessible output iterator of `bool`
   * @param first Beginning of the key range
   * @param last End of the key range
   * @param output_begin Beginning of the output range
   * @param stream CUDA stream used for the operation
   */
  template <class InputIt, class OutputIt>
  __host__ void erase_async(InputIt first,
                            InputIt last,
                            OutputIt output_begin,
                            cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

  /**
   * @brief Returns the number of occupied slots.
   *
   * @note This function synchronizes the default stream.
   *
   * @return Number of occupied slots
   */
  [[nodiscard]] __host__ size_type size();

  /**
   * @brief Returns the number of occupied slots, ordered on `stream`.
   *
   * @param stream Stream on which prior filter operations were enqueued
   * @return Number of occupied slots
   */
  [[nodiscard]] __host__ size_type size(cuda::stream_ref stream);

  /**
   * @brief Returns the actual usable capacity in slots.
   *
   * @return Number of slots
   */
  [[nodiscard]] __host__ size_type capacity() const noexcept;

  /**
   * @brief Returns the number of buckets.
   *
   * @return Number of buckets
   */
  [[nodiscard]] __host__ size_type bucket_capacity() const noexcept;

  /**
   * @brief Returns the current load factor.
   *
   * @return Occupied slots divided by capacity
   */
  [[nodiscard]] __host__ float load_factor();

  /**
   * @brief Returns a device-side reference to the filter.
   *
   * @return Non-owning filter ref
   */
  [[nodiscard]] __host__ ref_type<> ref() const noexcept;

  /**
   * @brief Returns a pointer to the device bucket storage.
   *
   * @return Pointer to the bucket storage
   */
  [[nodiscard]] __host__ bucket_type* data() noexcept;

  /**
   * @brief Returns a pointer to the device bucket storage.
   *
   * @return Pointer to the bucket storage
   */
  [[nodiscard]] __host__ bucket_type const* data() const noexcept;

  /**
   * @brief Returns the allocator used for bucket storage.
   *
   * @return The allocator
   */
  [[nodiscard]] __host__ allocator_type allocator() const noexcept;

  /**
   * @brief Returns the requested capacity passed to the constructor.
   *
   * @return Requested capacity
   */
  [[nodiscard]] __host__ size_type requested_capacity() const noexcept;

 private:
  /// Whether an iterator can be reduced to a contiguous device pointer.
  template <class It>
  static constexpr bool is_contiguous_iterator_v =
    std::is_pointer_v<decltype(thrust::raw_pointer_cast(std::declval<It&>()))>;

  /// Whether an output iterator writes `bool` through a contiguous device pointer.
  template <class It>
  static constexpr bool is_bool_output_iterator_v =
    is_contiguous_iterator_v<It> &&
    std::is_same_v<typename std::iterator_traits<It>::value_type, bool>;

  allocator_type allocator_{};                  ///< Allocator for bucket storage
  counter_allocator_type counter_allocator_{};  ///< Allocator for the occupancy counter
  storage_type storage_{};                      ///< Allocator-owned bucket storage
  counter_storage_type counter_storage_{};      ///< Allocator-owned occupancy counter
  impl_type impl_;                              ///< Owning implementation
  size_type requested_capacity_{};              ///< Requested capacity
};

}  // namespace cuco

#include <cuco/detail/cuckoo_filter/cuckoo_filter.inl>
