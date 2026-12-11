/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright (c) 2026, Tim Dortmann <dortmann@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Markus Vieth <vieth@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Bertil Schmidt <bertil.schmidt@uni-mainz.de>
 * SPDX-FileCopyrightText: Copyright (c) 2026, Parallel and Distributed Architectures <hpc@informatik.uni-mainz.de>
 */

#pragma once

#include <nvbench/nvbench.cuh>

#include <cstddef>
#include <vector>

namespace cuco::benchmark::defaults {

using CF_KEY = nvbench::int64_t;

inline constexpr std::size_t CF_FINGERPRINT_BITS = 16;
inline constexpr std::size_t CF_FPR_SAMPLE_SIZE  = 10'000'000;

/// Filter footprints matching the bloom-filter cache-size sweep.
auto const CF_FILTER_SIZE_MB_RANGE_CACHE =
  std::vector<nvbench::int64_t>{16, 32, 64, 128, 256, 1024};

/// Keep the default matrix small; the full range is available as a commented-out sweep.
auto const CF_LOAD_FACTOR_RANGE = std::vector<nvbench::float64_t>{0.25, 0.50, 0.75, 0.90, 0.95};
auto const CF_LOAD_FACTOR_RANGE_DEFAULT = std::vector<nvbench::float64_t>{0.50, 0.95};

auto const CF_ERASE_FRACTION_RANGE = std::vector<nvbench::int64_t>{25, 50, 75, 90, 100};

}  // namespace cuco::benchmark::defaults
