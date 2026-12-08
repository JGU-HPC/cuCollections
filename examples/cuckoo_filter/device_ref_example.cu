/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright (c) 2026, Tim Dortmann <dortmann@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Markus Vieth <vieth@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Bertil Schmidt <bertil.schmidt@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Parallel and Distributed Architectures <hpc@informatik.uni-mainz.de>
 */

#include <cuco/cuckoo_filter.cuh>
#include <cuco/detail/error.hpp>

#include <cuda/stream>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/sequence.h>

#include <cstdint>
#include <iostream>

namespace {

template <class Ref, class Key>
__global__ void insert_kernel(Ref ref, Key const* keys, bool* results, std::size_t n)
{
  auto const i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { results[i] = ref.insert(keys[i]); }
}

template <class Ref, class Key>
__global__ void contains_kernel(Ref ref, Key const* keys, bool* results, std::size_t n)
{
  auto const i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { results[i] = ref.contains(keys[i]); }
}

}  // namespace

int main()
{
  using key_type = std::uint64_t;

  auto constexpr num_keys   = 100'000;
  auto constexpr block_size = 256;

  cuco::cuckoo_filter<key_type> filter{2 * num_keys};
  auto ref = filter.ref();

  thrust::device_vector<key_type> keys(num_keys);
  thrust::sequence(keys.begin(), keys.end(), key_type{1});
  thrust::device_vector<bool> results(num_keys, false);

  auto const grid = static_cast<unsigned>((num_keys + block_size - 1) / block_size);

  cuda::stream_ref stream{cudaStream_t{nullptr}};
  std::cout << "Device-side insert via cuckoo_filter_ref\n";
  insert_kernel<<<grid, block_size, 0, stream.get()>>>(
    ref, thrust::raw_pointer_cast(keys.data()), thrust::raw_pointer_cast(results.data()), num_keys);

  contains_kernel<<<grid, block_size, 0, stream.get()>>>(
    ref, thrust::raw_pointer_cast(keys.data()), thrust::raw_pointer_cast(results.data()), num_keys);
  CUCO_CUDA_TRY(cudaStreamSynchronize(stream.get()));

  auto const found = thrust::count(results.begin(), results.end(), true);
  std::cout << "found " << found << " / " << num_keys << " keys\n";

  return found == num_keys ? 0 : 1;
}
