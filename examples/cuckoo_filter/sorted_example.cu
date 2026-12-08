/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright (c) 2026, Tim Dortmann <dortmann@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Markus Vieth <vieth@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Bertil Schmidt <bertil.schmidt@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Parallel and Distributed Architectures <hpc@informatik.uni-mainz.de>
 */

#include <cuco/cuckoo_filter.cuh>

#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/sequence.h>

#include <cstdint>
#include <iostream>

int main()
{
  using key_type = std::uint64_t;

  auto constexpr num_keys = 1'000'000;

  cuco::cuckoo_filter<key_type> filter{2 * num_keys};

  thrust::device_vector<key_type> keys(num_keys);
  thrust::sequence(keys.begin(), keys.end(), key_type{1});

  // Sorted insertion groups keys by their primary bucket, improving locality and insertion success.
  std::cout << "Sorted bulk insert into cuckoo filter\n";
  filter.insert_sorted(keys.begin(), keys.end());

  thrust::device_vector<bool> results(num_keys, false);
  filter.contains(keys.begin(), keys.end(), results.begin());

  auto const found = thrust::count(results.begin(), results.end(), true);
  std::cout << "found " << found << " / " << num_keys
            << " keys, load_factor=" << filter.load_factor() << '\n';

  return found == num_keys ? 0 : 1;
}
