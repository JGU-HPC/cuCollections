/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright (c) 2026, Tim Dortmann <dortmann@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Markus Vieth <vieth@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Bertil Schmidt <bertil.schmidt@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Parallel and Distributed Architectures <hpc@informatik.uni-mainz.de>
 */

#pragma once

#include <cuco/detail/error.hpp>

#include <cuda/std/atomic>
#include <cuda/stream>

#include <cstddef>
#include <iterator>
#include <utility>

namespace cuco {

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::cuckoo_filter(cuckoo_filter&& other) noexcept
  : allocator_(std::move(other.allocator_)),
    counter_allocator_(std::move(other.counter_allocator_)),
    storage_(std::move(other.storage_)),
    counter_storage_(std::move(other.counter_storage_)),
    impl_(other.impl_),
    requested_capacity_(other.requested_capacity_)
{
  other.impl_.d_scratch        = nullptr;
  other.impl_.d_scratch_bytes  = 0;
  other.impl_.d_scratch_stream = nullptr;
  other.impl_.d_buckets        = nullptr;
  other.impl_.d_num_occupied   = nullptr;
  other.impl_.num_buckets      = 0;
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
cuckoo_filter<Key, Extent, Scope, Policy, Allocator>&
cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::operator=(cuckoo_filter&& other) noexcept
{
  if (this != &other) {
    impl_.release();
    allocator_                   = std::move(other.allocator_);
    counter_allocator_           = std::move(other.counter_allocator_);
    storage_                     = std::move(other.storage_);
    counter_storage_             = std::move(other.counter_storage_);
    impl_                        = other.impl_;
    requested_capacity_          = other.requested_capacity_;
    other.impl_.d_scratch        = nullptr;
    other.impl_.d_scratch_bytes  = 0;
    other.impl_.d_scratch_stream = nullptr;
    other.impl_.d_buckets        = nullptr;
    other.impl_.d_num_occupied   = nullptr;
    other.impl_.num_buckets      = 0;
  }
  return *this;
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::~cuckoo_filter()
{
  impl_.release();
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
__host__ cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::cuckoo_filter(
  Extent capacity, Allocator const& alloc, cuda::stream_ref stream)
  : allocator_{alloc},
    counter_allocator_{alloc},
    storage_{
      allocator_.allocate(static_cast<std::size_t>(impl_type::calculate_num_buckets(capacity)),
                          stream),
      typename storage_type::deleter_type{
        static_cast<std::size_t>(impl_type::calculate_num_buckets(capacity)), allocator_, stream}},
    counter_storage_{counter_allocator_.allocate(1, stream),
                     typename counter_storage_type::deleter_type{1, counter_allocator_, stream}},
    impl_{static_cast<std::size_t>(capacity), storage_.get(), counter_storage_.get(), stream},
    requested_capacity_{static_cast<size_type>(capacity)}
{
  CUCO_EXPECTS(capacity > 0, "cuckoo_filter capacity must be greater than zero");
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::clear(cuda::stream_ref stream)
{
  impl_.clear(stream.get());
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::clear_async(
  cuda::stream_ref stream)
{
  impl_.clear_async(stream.get());
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::insert(InputIt first,
                                                                           InputIt last,
                                                                           cuda::stream_ref stream)
{
  static_assert(is_contiguous_iterator_v<InputIt>,
                "iterator must reduce to a contiguous device pointer");
  impl_.insert_many(thrust::raw_pointer_cast(first),
                    static_cast<std::size_t>(std::distance(first, last)),
                    nullptr,
                    stream.get());
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt, class OutputIt>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::insert(InputIt first,
                                                                           InputIt last,
                                                                           OutputIt output_begin,
                                                                           cuda::stream_ref stream)
{
  static_assert(is_contiguous_iterator_v<InputIt>,
                "iterator must reduce to a contiguous device pointer");
  static_assert(is_bool_output_iterator_v<OutputIt>,
                "output iterator must write bool through a contiguous device pointer");
  impl_.insert_many(thrust::raw_pointer_cast(first),
                    static_cast<std::size_t>(std::distance(first, last)),
                    reinterpret_cast<bool*>(thrust::raw_pointer_cast(output_begin)),
                    stream.get());
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::insert_sorted(
  InputIt first, InputIt last, cuda::stream_ref stream)
{
  static_assert(is_contiguous_iterator_v<InputIt>,
                "iterator must reduce to a contiguous device pointer");
  impl_.insert_many_sorted(thrust::raw_pointer_cast(first),
                           static_cast<std::size_t>(std::distance(first, last)),
                           nullptr,
                           stream.get(),
                           true);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt, class OutputIt>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::insert_sorted(
  InputIt first, InputIt last, OutputIt output_begin, cuda::stream_ref stream)
{
  static_assert(is_contiguous_iterator_v<InputIt>,
                "iterator must reduce to a contiguous device pointer");
  static_assert(is_bool_output_iterator_v<OutputIt>,
                "output iterator must write bool through a contiguous device pointer");
  impl_.insert_many_sorted(thrust::raw_pointer_cast(first),
                           static_cast<std::size_t>(std::distance(first, last)),
                           reinterpret_cast<bool*>(thrust::raw_pointer_cast(output_begin)),
                           stream.get(),
                           true);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt, class OutputIt>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::contains(
  InputIt first, InputIt last, OutputIt output_begin, cuda::stream_ref stream)
{
  static_assert(is_contiguous_iterator_v<InputIt>,
                "iterator must reduce to a contiguous device pointer");
  static_assert(is_bool_output_iterator_v<OutputIt>,
                "output iterator must write bool through a contiguous device pointer");
  impl_.contains_many(thrust::raw_pointer_cast(first),
                      static_cast<std::size_t>(std::distance(first, last)),
                      reinterpret_cast<bool*>(thrust::raw_pointer_cast(output_begin)),
                      stream.get());
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::erase(InputIt first,
                                                                          InputIt last,
                                                                          cuda::stream_ref stream)
{
  static_assert(is_contiguous_iterator_v<InputIt>,
                "iterator must reduce to a contiguous device pointer");
  impl_.erase_many(thrust::raw_pointer_cast(first),
                   static_cast<std::size_t>(std::distance(first, last)),
                   nullptr,
                   stream.get());
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt, class OutputIt>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::erase(InputIt first,
                                                                          InputIt last,
                                                                          OutputIt output_begin,
                                                                          cuda::stream_ref stream)
{
  static_assert(is_contiguous_iterator_v<InputIt>,
                "iterator must reduce to a contiguous device pointer");
  static_assert(is_bool_output_iterator_v<OutputIt>,
                "output iterator must write bool through a contiguous device pointer");
  impl_.erase_many(thrust::raw_pointer_cast(first),
                   static_cast<std::size_t>(std::distance(first, last)),
                   reinterpret_cast<bool*>(thrust::raw_pointer_cast(output_begin)),
                   stream.get());
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::insert_async(
  InputIt first, InputIt last, cuda::stream_ref stream)
{
  static_assert(is_contiguous_iterator_v<InputIt>,
                "iterator must reduce to a contiguous device pointer");
  impl_.insert_many_async(thrust::raw_pointer_cast(first),
                          static_cast<std::size_t>(std::distance(first, last)),
                          nullptr,
                          stream.get());
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt, class OutputIt>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::insert_async(
  InputIt first, InputIt last, OutputIt output_begin, cuda::stream_ref stream)
{
  static_assert(is_contiguous_iterator_v<InputIt>,
                "iterator must reduce to a contiguous device pointer");
  static_assert(is_bool_output_iterator_v<OutputIt>,
                "output iterator must write bool through a contiguous device pointer");
  impl_.insert_many_async(thrust::raw_pointer_cast(first),
                          static_cast<std::size_t>(std::distance(first, last)),
                          reinterpret_cast<bool*>(thrust::raw_pointer_cast(output_begin)),
                          stream.get());
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::insert_sorted_async(
  InputIt first, InputIt last, cuda::stream_ref stream)
{
  static_assert(is_contiguous_iterator_v<InputIt>,
                "iterator must reduce to a contiguous device pointer");
  impl_.insert_many_sorted(thrust::raw_pointer_cast(first),
                           static_cast<std::size_t>(std::distance(first, last)),
                           nullptr,
                           stream.get(),
                           false);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt, class OutputIt>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::insert_sorted_async(
  InputIt first, InputIt last, OutputIt output_begin, cuda::stream_ref stream)
{
  static_assert(is_contiguous_iterator_v<InputIt>,
                "iterator must reduce to a contiguous device pointer");
  static_assert(is_bool_output_iterator_v<OutputIt>,
                "output iterator must write bool through a contiguous device pointer");
  impl_.insert_many_sorted(thrust::raw_pointer_cast(first),
                           static_cast<std::size_t>(std::distance(first, last)),
                           reinterpret_cast<bool*>(thrust::raw_pointer_cast(output_begin)),
                           stream.get(),
                           false);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt, class OutputIt>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::contains_async(
  InputIt first, InputIt last, OutputIt output_begin, cuda::stream_ref stream)
{
  static_assert(is_contiguous_iterator_v<InputIt>,
                "iterator must reduce to a contiguous device pointer");
  static_assert(is_bool_output_iterator_v<OutputIt>,
                "output iterator must write bool through a contiguous device pointer");
  impl_.contains_many_async(thrust::raw_pointer_cast(first),
                            static_cast<std::size_t>(std::distance(first, last)),
                            reinterpret_cast<bool*>(thrust::raw_pointer_cast(output_begin)),
                            stream.get());
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::erase_async(
  InputIt first, InputIt last, cuda::stream_ref stream)
{
  static_assert(is_contiguous_iterator_v<InputIt>,
                "iterator must reduce to a contiguous device pointer");
  impl_.erase_many_async(thrust::raw_pointer_cast(first),
                         static_cast<std::size_t>(std::distance(first, last)),
                         nullptr,
                         stream.get());
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
template <class InputIt, class OutputIt>
__host__ void cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::erase_async(
  InputIt first, InputIt last, OutputIt output_begin, cuda::stream_ref stream)
{
  static_assert(is_contiguous_iterator_v<InputIt>,
                "iterator must reduce to a contiguous device pointer");
  static_assert(is_bool_output_iterator_v<OutputIt>,
                "output iterator must write bool through a contiguous device pointer");
  impl_.erase_many_async(thrust::raw_pointer_cast(first),
                         static_cast<std::size_t>(std::distance(first, last)),
                         reinterpret_cast<bool*>(thrust::raw_pointer_cast(output_begin)),
                         stream.get());
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__ typename cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::size_type
cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::size()
{
  return static_cast<size_type>(impl_.occupied_slots());
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__ typename cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::size_type
cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::size(cuda::stream_ref stream)
{
  return static_cast<size_type>(impl_.occupied_slots(stream));
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__ typename cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::size_type
cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::capacity() const noexcept
{
  return static_cast<size_type>(impl_.num_buckets * bucket_size);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__ typename cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::size_type
cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::bucket_capacity() const noexcept
{
  return static_cast<size_type>(impl_.num_buckets);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__ float cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::load_factor()
{
  return static_cast<float>(impl_.occupied_slots()) / static_cast<float>(capacity());
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__ typename cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::ref_type<>
cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::ref() const noexcept
{
  return ref_type<>{
    storage_.get(), static_cast<size_type>(impl_.num_buckets), counter_storage_.get()};
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__ typename cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::bucket_type*
cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::data() noexcept
{
  return storage_.get();
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__
  typename cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::bucket_type const*
  cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::data() const noexcept
{
  return storage_.get();
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__ typename cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::allocator_type
cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::allocator() const noexcept
{
  return allocator_;
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy, class Allocator>
[[nodiscard]] __host__ typename cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::size_type
cuckoo_filter<Key, Extent, Scope, Policy, Allocator>::requested_capacity() const noexcept
{
  return requested_capacity_;
}

}  // namespace cuco
