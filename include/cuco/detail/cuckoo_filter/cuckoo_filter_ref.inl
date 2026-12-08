/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright (c) 2026, Tim Dortmann <dortmann@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Markus Vieth <vieth@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Bertil Schmidt <bertil.schmidt@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Parallel and Distributed Architectures <hpc@informatik.uni-mainz.de>
 */

#pragma once

namespace cuco {

template <class Key, class Extent, cuda::thread_scope Scope, class Policy>
__host__ __device__ constexpr cuckoo_filter_ref<Key, Extent, Scope, Policy>::cuckoo_filter_ref(
  bucket_type* buckets, size_type num_buckets, cuda::std::atomic<std::size_t>* counter) noexcept
  : d_buckets_{buckets},
    num_buckets_{static_cast<std::size_t>(num_buckets)},
    d_num_occupied_{counter}
{
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy>
__host__ __device__ constexpr typename cuckoo_filter_ref<Key, Extent, Scope, Policy>::size_type
cuckoo_filter_ref<Key, Extent, Scope, Policy>::bucket_capacity() const noexcept
{
  return static_cast<size_type>(num_buckets_);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy>
__host__ __device__ constexpr typename cuckoo_filter_ref<Key, Extent, Scope, Policy>::size_type
cuckoo_filter_ref<Key, Extent, Scope, Policy>::capacity() const noexcept
{
  return static_cast<size_type>(num_buckets_) * static_cast<size_type>(bucket_size);
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy>
__host__ __device__ constexpr typename cuckoo_filter_ref<Key, Extent, Scope, Policy>::bucket_type*
cuckoo_filter_ref<Key, Extent, Scope, Policy>::data() const noexcept
{
  return d_buckets_;
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy>
template <class ProbeKey>
__device__ bool cuckoo_filter_ref<Key, Extent, Scope, Policy>::insert(ProbeKey const& key)
{
  auto const inserted = view().insert(static_cast<Key const&>(key));
  if (inserted) { d_num_occupied_->fetch_add(1, cuda::memory_order_relaxed); }
  return inserted;
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy>
template <class ProbeKey>
__device__ bool cuckoo_filter_ref<Key, Extent, Scope, Policy>::contains(ProbeKey const& key) const
{
  return view().contains(static_cast<Key const&>(key));
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy>
template <class ProbeKey>
__device__ bool cuckoo_filter_ref<Key, Extent, Scope, Policy>::erase(ProbeKey const& key)
{
  auto const erased = view().erase(static_cast<Key const&>(key));
  if (erased) { d_num_occupied_->fetch_sub(1, cuda::memory_order_relaxed); }
  return erased;
}

template <class Key, class Extent, cuda::thread_scope Scope, class Policy>
template <class CG>
__device__ void cuckoo_filter_ref<Key, Extent, Scope, Policy>::clear(CG group)
{
  view().clear_cooperative(group);
}

}  // namespace cuco
