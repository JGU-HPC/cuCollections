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
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>

#include <cstdint>
#include <iostream>

int main()
{
  using key_type = std::uint64_t;

  auto constexpr num_keys = 1'000'000;
  auto constexpr num_tp   = num_keys / 2;
  auto constexpr num_tn   = num_keys - num_tp;

  // Request a filter with twice as many slots as keys to stay at a comfortable load factor.
  cuco::cuckoo_filter<key_type> filter{2 * num_keys};

  thrust::device_vector<key_type> keys(num_keys);
  thrust::sequence(keys.begin(), keys.end(), key_type{1});

  auto tp_begin = keys.begin();
  auto tp_end   = tp_begin + num_tp;
  auto tn_begin = tp_end;
  auto tn_end   = keys.end();

  std::cout << "Bulk insert into cuckoo filter: " << num_tp << " keys\n";
  filter.insert(tp_begin, tp_end);

  thrust::device_vector<bool> tp_result(num_tp, false);
  thrust::device_vector<bool> tn_result(num_tn, false);

  filter.contains(tp_begin, tp_end, tp_result.begin());
  filter.contains(tn_begin, tn_end, tn_result.begin());

  float const tp_rate =
    float(thrust::count(thrust::device, tp_result.begin(), tp_result.end(), true)) / float(num_tp);
  float const fp_rate =
    float(thrust::count(thrust::device, tn_result.begin(), tn_result.end(), true)) / float(num_tn);

  std::cout << "TPR=" << tp_rate << " FPR=" << fp_rate << '\n';
  std::cout << "size=" << filter.size() << " capacity=" << filter.capacity()
            << " load_factor=" << filter.load_factor() << '\n';

  return 0;
}
