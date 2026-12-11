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
#include <cuco/detail/error.hpp>
#include <cuco/detail/utility/cuda.hpp>
#include <cuco/detail/utility/math.cuh>

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cuda/atomic>
#include <cuda/devices>
#include <cuda/std/algorithm>
#include <cuda/std/atomic>
#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/std/tuple>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cuco::detail {

namespace cuckoo_filter_ns {

/**
 * @brief Returns a bitmask indicating which slots in a packed word are zero.
 *
 * The high bit of each slot that is zero is set in the result, which allows
 * several slots to be tested with a single word operation.
 *
 * @tparam tag_type The type of the individual items (uint8_t, uint16_t, or uint32_t)
 * @tparam word_type The packed word type (uint32_t or uint64_t)
 * @param v The packed integer
 * @return A bitmask with the high bit of each zero slot set
 */
template <typename tag_type, typename word_type>
__host__ __device__ __forceinline__ constexpr word_type get_zero_mask(word_type v)
{
  static_assert(sizeof(word_type) == 4 || sizeof(word_type) == 8,
                "word_type must be 32 or 64 bits");

  if constexpr (sizeof(word_type) == 8) {
    if constexpr (sizeof(tag_type) == 1) {
      return (v - 0x0101010101010101ULL) & ~v & 0x8080808080808080ULL;
    } else if constexpr (sizeof(tag_type) == 2) {
      return (v - 0x0001000100010001ULL) & ~v & 0x8000800080008000ULL;
    } else if constexpr (sizeof(tag_type) == 4) {
      return (v - 0x0000000100000001ULL) & ~v & 0x8000000080000000ULL;
    } else {
      return 0;
    }
  } else {
    if constexpr (sizeof(tag_type) == 1) {
      return (v - 0x01010101U) & ~v & 0x80808080U;
    } else if constexpr (sizeof(tag_type) == 2) {
      return (v - 0x00010001U) & ~v & 0x80008000U;
    } else if constexpr (sizeof(tag_type) == 4) {
      return (v - 0x00000001U) & ~v & 0x80000000U;
    } else {
      return 0;
    }
  }
}

/**
 * @brief Replicates a tag value across all slots in a word.
 *
 * @tparam tag_type The type of the tag (uint8_t, uint16_t, or uint32_t)
 * @tparam word_type The target word type (uint32_t or uint64_t)
 * @param tag The tag value to replicate
 * @return A word with the tag replicated in every slot
 */
template <typename tag_type, typename word_type>
__host__ __device__ __forceinline__ constexpr word_type replicate_tag(tag_type tag)
{
  static_assert(sizeof(word_type) == 4 || sizeof(word_type) == 8,
                "word_type must be 32 or 64 bits");

  if constexpr (sizeof(word_type) == 8) {
    if constexpr (sizeof(tag_type) == 1) {
      return static_cast<uint64_t>(tag) * 0x0101010101010101ULL;
    } else if constexpr (sizeof(tag_type) == 2) {
      return static_cast<uint64_t>(tag) * 0x0001000100010001ULL;
    } else if constexpr (sizeof(tag_type) == 4) {
      return static_cast<uint64_t>(tag) * 0x0000000100000001ULL;
    } else {
      return tag;
    }
  } else {
    if constexpr (sizeof(tag_type) == 1) {
      return static_cast<uint32_t>(tag) * 0x01010101U;
    } else if constexpr (sizeof(tag_type) == 2) {
      return static_cast<uint32_t>(tag) * 0x00010001U;
    } else if constexpr (sizeof(tag_type) == 4) {
      return static_cast<uint32_t>(tag);
    } else {
      return tag;
    }
  }
}

#if __CUDA_ARCH__ >= 1000

/**
 * @brief Loads 256 bits from global memory using the non-coherent cache path.
 *
 * This function uses inline PTX for 256-bit vectorized loads.
 * For uint64_t: loads 4 values (v4.u64)
 * For uint32_t: loads 8 values (v8.u32)
 *
 * @note Only available on sm_100+ architectures with PTX 8.8.
 *       Use __CUDA_ARCH__ >= 1000 guard at call sites.
 *
 * @tparam T Element type (uint32_t or uint64_t)
 * @param ptr Source pointer (must be 32-byte aligned)
 * @param out Output array (4 elements for uint64_t, 8 for uint32_t)
 */
template <typename T>
__device__ __forceinline__ void load256_bit_global_nc(T const* ptr, T* out)
{
  static_assert(sizeof(T) == 4 || sizeof(T) == 8, "T must be uint32_t or uint64_t");

  if constexpr (sizeof(T) == 8) {
    asm volatile("ld.global.nc.v4.u64 {%0, %1, %2, %3}, [%4];"
                 : "=l"(out[0]), "=l"(out[1]), "=l"(out[2]), "=l"(out[3])
                 : "l"(ptr));
  } else {
    asm volatile("ld.global.nc.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(out[0]),
                   "=r"(out[1]),
                   "=r"(out[2]),
                   "=r"(out[3]),
                   "=r"(out[4]),
                   "=r"(out[5]),
                   "=r"(out[6]),
                   "=r"(out[7])
                 : "l"(ptr));
  }
}

#endif

}  // namespace cuckoo_filter_ns

template <typename config>
struct cuckoo_filter_impl;

namespace cuckoo_filter_ns {

/**
 * @brief Kernel for inserting keys into the filter.
 */
template <typename config>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void insert_kernel(typename config::key_type const* keys,
                                                            bool* output,
                                                            size_t n,
                                                            cuckoo_filter_impl<config> filter);

/**
 * @brief Kernel for inserting pre-sorted keys into the filter.
 */
template <typename config>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void insert_kernel_sorted(
  typename cuckoo_filter_impl<config>::packed_tag_type const* packed_tags,
  size_t const* indices,
  bool* output,
  size_t n,
  cuckoo_filter_impl<config> filter);

/**
 * @brief Kernel for computing packed tags for sorting.
 */
template <typename config>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void compute_packed_tags_kernel(
  typename config::key_type const* keys,
  typename cuckoo_filter_impl<config>::packed_tag_type* packed_tags,
  size_t* indices,
  size_t n,
  size_t num_buckets);

/**
 * @brief Kernel for checking existence of keys.
 */
template <typename config>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void contains_kernel(typename config::key_type const* keys,
                                                              bool* output,
                                                              size_t n,
                                                              cuckoo_filter_impl<config> filter);

/**
 * @brief Kernel for deleting keys.
 */
template <typename config>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void erase_kernel(typename config::key_type const* keys,
                                                           bool* output,
                                                           size_t n,
                                                           cuckoo_filter_impl<config> filter);

/// Keys handled per thread by the region scatter kernel.
inline constexpr size_t scatter_items_per_thread = 16;

/// Keys handled per thread by `gather_region_results_kernel`, whose blocks each cover one scatter
/// tile.
inline constexpr size_t bitmap_items_per_thread = 8;

/// Upper bound on the number of regions a batch is split into.
inline constexpr uint32_t region_count_limit = 1024;

/// Threads per block of `process_regions_kernel`; also its number of local-bucket bins.
inline constexpr uint32_t region_block_threads = 512;

/// Resident `process_regions_kernel` blocks per SM.
inline constexpr uint32_t region_blocks_per_sm = 2;

/// What `process_regions_kernel` does with each entry of a region-grouped batch.
enum class region_operation { contains, insert, erase };

/// Region-grouped batch entries one `process_regions_kernel` block sorts and visits.
template <typename region_tag_type>
inline constexpr uint32_t region_sort_chunk = region_block_threads * (80 / sizeof(region_tag_type));

/// Dynamic shared memory of `process_regions_kernel`: the sorted chunk plus its result bitmap.
template <typename region_tag_type>
inline constexpr size_t region_sort_shared_bytes =
  region_sort_chunk<region_tag_type> * sizeof(region_tag_type) +
  region_sort_chunk<region_tag_type> / 8;

/**
 * @brief Describes how a batch is divided into bucket regions.
 *
 * Region `r` owns the slot range `[r * capacity, (r + 1) * capacity)` and the buckets
 * whose high index bits equal `r`.
 */
struct region_descriptor {
  uint32_t local_bits;   ///< Bucket-index bits below the region field
  uint32_t num_regions;  ///< Number of regions, always a power of two
  uint32_t capacity;     ///< Number of slots reserved per region
};

/**
 * @brief Location of each input key in a region-grouped batch, stored in 16 bits per key.
 *
 * Each key records its region in the high bits and its rank within the region's run in
 * the low bits. A run that exceeds the available rank bits counts as a region overflow.
 */
struct key_slot_location {
  uint16_t* key_run;   ///< Region and rank encoded for each key
  uint32_t* run_slot;  ///< First slot of each tile's run for every region
};

/// Number of low bits used for the rank within a region run.
__device__ inline uint32_t region_rank_bits(uint32_t num_regions)
{
  return 16 - (31 - __clz(num_regions));
}

/**
 * @brief Hashes keys and writes their tags into the corresponding region slots.
 *
 * Sets `*overflow` if a region exceeds its capacity. `placement` is filled only when its
 * pointers are non-null.
 */
template <typename config>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void scatter_regions_kernel(
  typename config::key_type const* keys,
  size_t n,
  size_t num_buckets,
  region_descriptor layout,
  uint32_t* region_counts,
  typename cuckoo_filter_impl<config>::region_tag_type* tags,
  key_slot_location placement,
  uint32_t* overflow);

/**
 * @brief Applies `Op` to the occupied slots of a region-grouped batch.
 *
 * Each block processes one chunk of a region. When `results` is non-null, a bitmap with one
 * bit per slot is written. Mutations update the occupancy counter.
 */
template <typename config, region_operation Op>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void process_regions_kernel(
  typename cuckoo_filter_impl<config>::region_tag_type const* tags,
  uint32_t const* region_counts,
  region_descriptor layout,
  uint32_t* results,
  cuckoo_filter_impl<config> filter);

/**
 * @brief Writes `output[i]` from the result bit of the slot that key `i` was assigned to.
 *
 * Each block covers one scatter tile.
 */
template <typename config>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void gather_region_results_kernel(
  uint32_t const* results,
  key_slot_location placement,
  uint32_t num_regions,
  uint32_t const* overflow,
  bool* output,
  size_t n);

}  // namespace cuckoo_filter_ns

/**
 * @brief A CUDA-accelerated cuckoo filter implementation.
 *
 * This class implements a cuckoo filter implementation using CUDA for high-throughput
 * insertion, lookup, and deletion. It supports concurrent operations
 * and uses atomic operations for thread safety within buckets.
 *
 * @tparam config The configuration structure defining filter parameters.
 */
template <typename config>
struct cuckoo_filter_impl {
  using T                              = typename config::key_type;
  static constexpr size_t bits_per_tag = config::bits_per_tag;

  using tag_type          = typename config::tag_type;
  using alt_bucket_policy = typename config::alt_bucket_policy;

  static constexpr size_t bucket_size = config::bucket_size;

  static constexpr size_t max_evictions = config::max_evictions;
  static constexpr size_t block_size    = config::block_size;
  static_assert(bits_per_tag == 8 || bits_per_tag == 16 || bits_per_tag == 32,
                "The tag must be 8, 16 or 32 bits");

  static_assert(cuda::std::has_single_bit(bucket_size), "bucket_storage size must be a power of 2");

  using packed_tag_type = uint64_t;

  /// Region-local tag: the primary bucket's index bits below its region, then the fingerprint.
  using region_tag_type = std::conditional_t<bits_per_tag <= 16, uint32_t, uint64_t>;

  static constexpr tag_type empty_tag = 0;
  /// Fingerprint bits of a slot. The top bit of every slot instead belongs to its bucket's
  /// overflow mask (see `bucket_storage::overflow_bit`).
  static constexpr size_t fp_mask = (1ULL << (bits_per_tag - 1)) - 1;

  /**
   * @brief bucket_storage structure that holds the fingerprint and tags for a given bucket.
   * The bucket is divided into words, where each word contains one or more fingerprints
   * depending on tag size.
   *
   * This optimization allows us to avoid having to perform atomic operations on every fingerprint
   * in the bucket, the extra computational overhead is negligible.
   *
   * For efficiency reasons, the number of fingerprints per word is enforced to be a power of 2,
   * same goes for the total number of fingerprints in the bucket.
   *
   */
  struct bucket_storage {
    static_assert(cuda::std::has_single_bit(bits_per_tag), "bits_per_tag must be a power of 2");

    using word_type = typename config::word_type;

    static constexpr size_t tags_per_word = sizeof(word_type) / sizeof(tag_type);
    static_assert(tags_per_word >= 1, "tag_type must fit within word_type");
    static_assert(bucket_size % tags_per_word == 0,
                  "bucket_size must be divisible by tags_per_word");
    static_assert(cuda::std::has_single_bit(tags_per_word), "tags_per_word must be a power of 2");

    static constexpr size_t word_count = bucket_size / tags_per_word;
    static_assert(cuda::std::has_single_bit(word_count), "word_count must be a power of 2");

    cuda::std::atomic<word_type> packed_tags[word_count];

    /**
     * @brief Relaxed, device-scope atomic view of one bucket word.
     *
     * The filter is only mutated by kernels on its own device, so system scope is not needed.
     * Raw intrinsics keep `expected` in registers; libcu++ atomics spill it to local memory.
     */
    struct word_ref {
      word_type* ptr;

      __device__ __forceinline__ word_type load(cuda::memory_order) const
      {
        word_type v;
        if constexpr (sizeof(word_type) == 8) {
          asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(ptr));
        } else {
          asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr));
        }
        return v;
      }

      __device__ __forceinline__ bool compare_exchange_strong(word_type& expected,
                                                              word_type desired,
                                                              cuda::memory_order,
                                                              cuda::memory_order) const
      {
        word_type old;
        if constexpr (sizeof(word_type) == 8) {
          asm volatile("atom.relaxed.gpu.global.cas.b64 %0, [%1], %2, %3;"
                       : "=l"(old)
                       : "l"(ptr), "l"(expected), "l"(desired)
                       : "memory");
        } else {
          asm volatile("atom.relaxed.gpu.global.cas.b32 %0, [%1], %2, %3;"
                       : "=r"(old)
                       : "l"(ptr), "r"(expected), "r"(desired)
                       : "memory");
        }
        bool const success = old == expected;
        expected           = old;
        return success;
      }

      __device__ __forceinline__ bool compare_exchange_weak(word_type& expected,
                                                            word_type desired,
                                                            cuda::memory_order success,
                                                            cuda::memory_order failure) const
      {
        return compare_exchange_strong(expected, desired, success, failure);
      }

      __device__ __forceinline__ void fetch_or(word_type bits) const
      {
        if constexpr (sizeof(word_type) == 8) {
          asm volatile("red.relaxed.gpu.global.or.b64 [%0], %1;"
                       :
                       : "l"(ptr), "l"(bits)
                       : "memory");
        } else {
          asm volatile("red.relaxed.gpu.global.or.b32 [%0], %1;"
                       :
                       : "l"(ptr), "r"(bits)
                       : "memory");
        }
      }
    };

    __device__ __forceinline__ word_ref word(size_t idx)
    {
      return {reinterpret_cast<word_type*>(&packed_tags[idx])};
    }

    __host__ __device__ __forceinline__ tag_type extract_tag(word_type packed, size_t tag_idx) const
    {
      return static_cast<tag_type>((packed >> (tag_idx * bits_per_tag)) & fp_mask);
    }

    __host__ __device__ __forceinline__ word_type replace_tag(word_type packed,
                                                              size_t tag_idx,
                                                              tag_type new_tag) const
    {
      size_t shift      = tag_idx * bits_per_tag;
      word_type cleared = packed & ~(static_cast<word_type>(fp_mask) << shift);
      return cleared | (static_cast<word_type>(new_tag) << shift);
    }

    /// Fingerprint bits of every slot in a word.
    static constexpr word_type fp_lanes =
      cuckoo_filter_ns::replicate_tag<tag_type, word_type>(static_cast<tag_type>(fp_mask));

    /// Marks slots whose fingerprint is zero (empty), ignoring overflow bits.
    __host__ __device__ __forceinline__ static constexpr word_type fp_zero_mask(word_type v)
    {
      return cuckoo_filter_ns::get_zero_mask<tag_type, word_type>(v & fp_lanes);
    }

    /**
     * Overflow mask: a tag with fingerprint `fp` that leaves this bucket for its other
     * candidate (or skips it) sets this bit first. Lookups that miss here only need the
     * other bucket if it is set. Bits are only cleared by `clear()`.
     */
    __host__ __device__ static constexpr size_t overflow_word(tag_type fp)
    {
      return (fp & (bucket_size - 1)) / tags_per_word;
    }

    __host__ __device__ static constexpr word_type overflow_bit(tag_type fp)
    {
      return word_type(1) << ((fp & (tags_per_word - 1)) * bits_per_tag + bits_per_tag - 1);
    }

    /**
     * @brief Checks an array of loaded words for a matching tag.
     */
    template <size_t N>
    __device__ __forceinline__ static bool check_words(word_type const (&loaded)[N],
                                                       word_type replicated_tag)
    {
#pragma unroll
      for (size_t j = 0; j < N; ++j) {
        if (fp_zero_mask(loaded[j] ^ replicated_tag)) { return true; }
      }
      return false;
    }

    /// Ors this tag's overflow bit from the words loaded at [start_idx, start_idx + N).
    template <size_t N>
    __device__ __forceinline__ static void note_overflow(word_type const (&loaded)[N],
                                                         size_t start_idx,
                                                         tag_type tag,
                                                         bool* overflow)
    {
      if (overflow == nullptr) { return; }
      size_t const word = overflow_word(tag);
#pragma unroll
      for (size_t j = 0; j < N; ++j) {
        if (start_idx + j == word && (loaded[j] & overflow_bit(tag))) { *overflow = true; }
      }
    }

    /**
     * @brief Loads words using 128-bit vectorized loads into a fixed-size array.
     */
    template <size_t N>
    __device__ __forceinline__ void load128_bit(size_t start_idx, word_type (&out)[N]) const
    {
      static_assert(N == 2 || N == 4, "128-bit loads support 2 or 4 words");
      if constexpr (sizeof(word_type) == 4) {
        auto vec = __ldg(reinterpret_cast<uint4 const*>(&packed_tags[start_idx]));
        out[0]   = vec.x;
        out[1]   = vec.y;
        out[2]   = vec.z;
        out[3]   = vec.w;
      } else {
        auto vec = __ldg(reinterpret_cast<ulonglong2 const*>(&packed_tags[start_idx]));
        out[0]   = vec.x;
        out[1]   = vec.y;
      }
    }

    /**
     * @brief Checks if a tag is present in the bucket using vectorized loads.
     *        Automatically selects the best load width based on bucket size and
     * architecture.
     *
     * @param overflow If non-null and the tag is absent, set to true when the tag's overflow
     * bit is set, i.e. when the other candidate bucket must be checked too.
     */
    __device__ bool contains(tag_type tag, bool* overflow = nullptr) const
    {
      word_type const replicated_tag = cuckoo_filter_ns::replicate_tag<tag_type, word_type>(tag);

      // Scalar path
      if constexpr (word_count == 1) {
        word_type const loaded[1] = {packed_tags[0].load(cuda::memory_order_relaxed)};
        note_overflow(loaded, 0, tag, overflow);
        return check_words(loaded, replicated_tag);
      }

      uint32_t const start_slot   = tag & (bucket_size - 1);
      size_t const start_word_idx = start_slot / tags_per_word;

#if __CUDA_ARCH__ >= 1000 && !defined(CUCO_CUCKOO_FILTER_DISABLE_256BIT_LOADS)
      // 256-bit load path
      constexpr size_t words_per_load256 = (sizeof(word_type) == 4) ? 8 : 4;
      if constexpr (word_count >= words_per_load256) {
        constexpr size_t align_mask    = words_per_load256 - 1;
        size_t const start_aligned_idx = start_word_idx & ~align_mask;

        word_type loaded[words_per_load256];
        for (size_t i = 0; i < word_count / words_per_load256; i++) {
          size_t const idx = (start_aligned_idx + i * words_per_load256) & (word_count - 1);
          cuckoo_filter_ns::load256_bit_global_nc(
            reinterpret_cast<word_type const*>(&packed_tags[idx]), loaded);
          if (check_words(loaded, replicated_tag)) { return true; }
          note_overflow(loaded, idx, tag, overflow);
        }
        return false;
      }
#endif
      // 128-bit load path
      constexpr size_t words_per_load128 = (sizeof(word_type) == 4) ? 4 : 2;
      if constexpr (word_count >= words_per_load128) {
        constexpr size_t align_mask    = words_per_load128 - 1;
        size_t const start_aligned_idx = start_word_idx & ~align_mask;

        word_type loaded[words_per_load128];
        for (size_t i = 0; i < word_count / words_per_load128; i++) {
          size_t const idx = (start_aligned_idx + i * words_per_load128) & (word_count - 1);
          load128_bit(idx, loaded);
          if (check_words(loaded, replicated_tag)) { return true; }
          note_overflow(loaded, idx, tag, overflow);
        }
        return false;
      } else {
        // Scalar fallback for bucket sizes that fit neither vector load width.
        for (size_t i = 0; i < word_count; ++i) {
          size_t const idx          = (start_word_idx + i) & (word_count - 1);
          word_type const loaded[1] = {packed_tags[idx].load(cuda::memory_order_relaxed)};
          if (check_words(loaded, replicated_tag)) { return true; }
          note_overflow(loaded, idx, tag, overflow);
        }
        return false;
      }
    }
  };

  size_t num_buckets;         ///< Number of buckets in the filter
  bucket_storage* d_buckets;  ///< Pointer to the device memory for the buckets
  cuda::std::atomic<size_t>*
    d_num_occupied{};  ///< Pointer to the device memory for the occupancy counter

  size_t h_num_occupied = 0;        ///< Number of occupied slots in the filter
  uint32_t h_overflow   = 0;        ///< Host copy of the region-overflow flag
  size_t l2_cache_bytes = 0;        ///< L2 size of the device the filter lives on
  void* d_scratch{};                ///< Reusable device scratch for batch preprocessing
  size_t d_scratch_bytes = 0;       ///< Size of d_scratch in bytes
  cudaStream_t d_scratch_stream{};  ///< Stream that owns the scratch allocation
  static __host__ __device__ cuda::std::tuple<size_t, size_t, tag_type, tag_type>
  get_candidate_buckets_and_fps(T const& key, size_t num_buckets)
  {
    return alt_bucket_policy::get_candidate_buckets_and_fps(key, num_buckets);
  }

  /**
   * @brief Computes alternate bucket AND updated fingerprint for choice bit policies.
   * For non-choice-bit policies, returns the original fingerprint unchanged.
   */
  static __host__ __device__ cuda::std::tuple<size_t, tag_type> get_alternate_bucket_with_new_fp(
    size_t bucket, tag_type fp, size_t num_buckets)
  {
    if constexpr (alt_bucket_policy::uses_choice_bit) {
      return alt_bucket_policy::get_alternate_bucket_with_new_fp(bucket, fp, num_buckets);
    } else {
      return {alt_bucket_policy::get_alternate_bucket(bucket, fp, num_buckets), fp};
    }
  }

  /**
   * @brief The number of buckets is enforced to be a power of two in order to allow for
   * efficient modulo on the bucket indices
   */
  static size_t calculate_num_buckets(size_t capacity)
  {
    CUCO_EXPECTS(capacity > 0, "cuckoo_filter capacity must be greater than zero");
    return alt_bucket_policy::calculate_num_buckets(capacity);
  }

  /**
   * @brief Constructs a cuckoo filter over externally owned bucket storage.
   *
   * The caller retains ownership of `buckets` and the occupancy counter; this object only
   * releases its scratch buffer.
   *
   * @param capacity Desired capacity (number of items) for the filter
   * @param buckets Device storage for `calculate_num_buckets(capacity)` buckets
   */
  cuckoo_filter_impl(size_t capacity,
                     bucket_storage* buckets,
                     cuda::std::atomic<size_t>* counter,
                     cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
    : num_buckets(calculate_num_buckets(capacity)), d_buckets(buckets), d_num_occupied(counter)
  {
    initialize(stream);
  }

  /**
   * @brief Constructs a lightweight device view over caller-owned storage.
   *
   * Used by `cuckoo_filter_ref`; performs no allocation or synchronization.
   *
   * @param buckets Device bucket storage
   * @param buckets_count Number of buckets
   * @param counter Device occupancy counter
   */
  __host__ __device__ constexpr cuckoo_filter_impl(bucket_storage* buckets,
                                                   size_t buckets_count,
                                                   cuda::std::atomic<size_t>* counter) noexcept
    : num_buckets(buckets_count), d_buckets(buckets), d_num_occupied(counter)
  {
  }

  /**
   * @brief Releases the implementation-owned scratch buffer.
   */
  void release() noexcept
  {
    if (d_scratch) {
      // Wait for the owning stream before returning the allocation, so no in-flight kernel can
      // still reference the scratch buffer.
      (void)cudaStreamSynchronize(d_scratch_stream);
      (void)cudaFreeAsync(d_scratch, d_scratch_stream);
      d_scratch        = nullptr;
      d_scratch_bytes  = 0;
      d_scratch_stream = nullptr;
    }
  }

  /**
   * @brief Initializes the device state and cached device attributes.
   */
  void initialize(cuda::stream_ref stream)
  {
    clear_async(stream.get());

    int device   = 0;
    int l2_bytes = 0;
    CUCO_CUDA_TRY(cudaGetDevice(&device));
    CUCO_CUDA_TRY(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device));
    l2_cache_bytes = static_cast<size_t>(l2_bytes);
    set_sorted_shared_memory<cuckoo_filter_ns::region_operation::contains>();
    set_sorted_shared_memory<cuckoo_filter_ns::region_operation::insert>();
    set_sorted_shared_memory<cuckoo_filter_ns::region_operation::erase>();
    set_scatter_shared_memory();
  }

  /**
   * @brief Inserts a batch of keys into the filter.
   *
   * @param d_keys Pointer to device memory containing keys to insert.
   * @param n Number of keys to insert.
   * @param d_output Optional pointer to an output array indicating the success of each key
   * insertion.
   * @param stream CUDA stream to use for the operation.
   * @return size_t Total number of occupied slots after insertion.
   */
  size_t insert_many(T const* d_keys,
                     size_t const n,
                     bool* d_output          = nullptr,
                     cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
    if (n == 0) { return sync_occupied_slots(stream); }

    if (use_partitioning(n) &&
        apply_by_region<cuckoo_filter_ns::region_operation::insert>(d_keys, n, d_output, stream)) {
      return sync_occupied_slots(stream);
    }

    size_t num_blocks = cuco::detail::int_div_ceil(n, block_size);
    cuckoo_filter_ns::insert_kernel<config>
      <<<num_blocks, block_size, 0, stream.get()>>>(d_keys, d_output, n, *this);

    return sync_occupied_slots(stream);
  }

  /**
   * @brief Launches an asynchronous insertion of a set of keys.
   *
   * This path always uses the flat insertion kernel so that it never needs a host-side
   * synchronization to choose between the region-partitioned and flat paths. The occupancy
   * counter is updated on the device and is read back by `size()` or a synchronous call.
   */
  void insert_many_async(T const* d_keys,
                         size_t const n,
                         bool* d_output          = nullptr,
                         cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
    if (n == 0) { return; }
    size_t num_blocks = cuco::detail::int_div_ceil(n, block_size);
    cuckoo_filter_ns::insert_kernel<config>
      <<<num_blocks, block_size, 0, stream.get()>>>(d_keys, d_output, n, *this);
  }

  /// Batch grouped by primary-bucket region, plus what is needed to restore input order.
  struct region_batch {
    region_tag_type* tags;                          ///< Region-local tags, grouped by region
    uint32_t* counts;                               ///< Occupied slots per region
    cuckoo_filter_ns::key_slot_location placement;  ///< Where each input key went (optional)
    uint32_t* results;                              ///< Result bitmap, one bit per slot (optional)
    cuckoo_filter_ns::region_descriptor layout;
  };

  /**
   * @brief log2 of the number of regions batches are grouped into: at least 256 regions, and
   * enough that a bucket's index below its region fits next to its fingerprint in a
   * region_tag_type.
   */
  [[nodiscard]] size_t region_bits() const
  {
    constexpr size_t max_local_bits = sizeof(region_tag_type) * 8 - bits_per_tag;
    size_t const bucket_bits        = bucket_index_bits();
    return std::max<size_t>(std::min<size_t>(8, bucket_bits),
                            bucket_bits > max_local_bits ? bucket_bits - max_local_bits : 0);
  }

  [[nodiscard]] cuckoo_filter_ns::region_descriptor make_region_partition(size_t n) const
  {
    size_t const bits        = region_bits();
    size_t const num_regions = size_t{1} << bits;
    // Hashing spreads keys evenly over regions, so 25% headroom plus one scatter tile absorbs
    // normal variance; heavily skewed batches overflow and take the unpartitioned path.
    constexpr size_t tile = block_size * cuckoo_filter_ns::scatter_items_per_thread;
    size_t const capacity =
      cuco::detail::int_div_ceil(cuco::detail::int_div_ceil(n, num_regions) * 5 / 4 + tile, 32) *
      32;
    return {
      static_cast<uint32_t>(bucket_index_bits() - bits),
      static_cast<uint32_t>(num_regions),
      static_cast<uint32_t>(capacity),
    };
  }

  /**
   * @brief Returns the size of the bucket storage in bytes.
   * @return size_t Size in bytes.
   */
  [[nodiscard]] size_t size_in_bytes() const { return num_buckets * sizeof(bucket_storage); }

  /**
   * @brief Returns whether a batch should be grouped by primary bucket before processing.
   *
   * Grouping keys by the high bits of their primary bucket lets a batch update a compact
   * region of a large table, which reduces memory traffic when the table does not fit in
   * cache. The extra passes over the batch are cheaper than the scattered table accesses
   * they replace.
   */
  [[nodiscard]] bool use_partitioning(size_t n) const
  {
    // Region decoding splits the bucket index into fixed-width bit fields, so the fast path is
    // limited to power-of-two bucket counts produced by the XOR-based policies.
    if (!cuda::std::has_single_bit(num_buckets) || size_in_bytes() <= l2_cache_bytes ||
        n > UINT32_MAX / 2 || (size_t{1} << region_bits()) > cuckoo_filter_ns::region_count_limit) {
      return false;
    }
    auto const layout = make_region_partition(n);
    return static_cast<size_t>(layout.num_regions) * layout.capacity <= UINT32_MAX;
  }

  static void set_scatter_shared_memory()
  {
    CUCO_CUDA_TRY(cudaFuncSetAttribute(
      cuckoo_filter_ns::scatter_regions_kernel<config>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(3 * cuckoo_filter_ns::region_count_limit * sizeof(uint32_t))));
  }

  template <cuckoo_filter_ns::region_operation Op>
  static void set_sorted_shared_memory()
  {
    CUCO_CUDA_TRY(cudaFuncSetAttribute(
      cuckoo_filter_ns::process_regions_kernel<config, Op>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(cuckoo_filter_ns::region_sort_shared_bytes<region_tag_type>)));
  }

  /**
   * @brief Groups the batch by region and applies `Op` to it, writing per-key results to
   * `d_output` if non-null. Returns false, having changed nothing, if a region overflowed.
   */
  template <cuckoo_filter_ns::region_operation Op>
  bool apply_by_region(T const* d_keys, size_t n, bool* d_output, cuda::stream_ref stream)
  {
    auto const part = partition_by_region(d_keys, n, d_output != nullptr, stream);
    // The kernels below read the overflow flag themselves and do nothing if it is set, so the
    // host checks it only once, after the stream finishes.
    uint32_t const* overflow = part.counts + part.layout.num_regions;
    constexpr uint32_t chunk = cuckoo_filter_ns::region_sort_chunk<region_tag_type>;
    cuckoo_filter_ns::process_regions_kernel<config, Op>
      <<<part.layout.num_regions * cuco::detail::int_div_ceil(part.layout.capacity, chunk),
         cuckoo_filter_ns::region_block_threads,
         cuckoo_filter_ns::region_sort_shared_bytes<region_tag_type>,
         stream.get()>>>(part.tags, part.counts, part.layout, part.results, *this);
    if (d_output != nullptr) {
      constexpr size_t tile      = block_size * cuckoo_filter_ns::scatter_items_per_thread;
      uint32_t const num_regions = part.layout.num_regions;
      cuckoo_filter_ns::gather_region_results_kernel<config>
        <<<cuco::detail::int_div_ceil(n, tile),
           tile / cuckoo_filter_ns::bitmap_items_per_thread,
           num_regions * sizeof(uint32_t),
           stream.get()>>>(part.results, part.placement, num_regions, overflow, d_output, n);
    }
    CUCO_CUDA_TRY(cudaMemcpyAsync(
      &h_overflow, overflow, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
    // The partition lives in scratch, which the next batch may reuse once the lock is gone.
    CUCO_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    return h_overflow == 0;
  }

  /**
   * @brief Hashes `d_keys` and scatters them into fixed-capacity regions by primary bucket.
   *
   * With `with_results`, also records where each key went and allocates the result bitmap. If a
   * region overflowed, the scatter sets `counts[layout.num_regions]`, and kernels consuming the
   * partition must check it. Results live in the filter's scratch buffer, so the caller must
   * hold the scratch allocation until the stream has consumed it.
   */
  region_batch partition_by_region(T const* d_keys,
                                   size_t n,
                                   bool with_results,
                                   cuda::stream_ref stream)
  {
    auto const layout  = make_region_partition(n);
    size_t const slots = static_cast<size_t>(layout.num_regions) * layout.capacity;

    auto aligned = [](size_t bytes) { return cuco::detail::int_div_ceil(bytes, 256) * 256; };
    constexpr size_t tile       = block_size * cuckoo_filter_ns::scatter_items_per_thread;
    size_t const tile_bins      = cuco::detail::int_div_ceil(n, tile) * layout.num_regions;
    size_t const tag_bytes      = aligned(slots * sizeof(region_tag_type));
    size_t const count_bytes    = aligned((layout.num_regions + 1) * sizeof(uint32_t));
    size_t const key_run_bytes  = with_results ? aligned(n * sizeof(uint16_t)) : 0;
    size_t const run_slot_bytes = with_results ? aligned(tile_bins * sizeof(uint32_t)) : 0;
    size_t const result_bytes =
      with_results ? aligned(cuco::detail::int_div_ceil(slots, 32) * sizeof(uint32_t)) : 0;

    char* base = static_cast<char*>(
      scratch(tag_bytes + count_bytes + key_run_bytes + run_slot_bytes + result_bytes, stream));
    char* const key_run  = base + tag_bytes + count_bytes;
    char* const run_slot = key_run + key_run_bytes;
    char* const results  = run_slot + run_slot_bytes;
    region_batch part{
            reinterpret_cast<region_tag_type*>(base),
            reinterpret_cast<uint32_t*>(base + tag_bytes),
            with_results ? cuckoo_filter_ns::key_slot_location{
                              reinterpret_cast<uint16_t*>(key_run),
                              reinterpret_cast<uint32_t*>(run_slot),
                          }
                        : cuckoo_filter_ns::key_slot_location{},
            with_results ? reinterpret_cast<uint32_t*>(results) : nullptr,
            layout,
        };
    uint32_t* d_overflow = part.counts + layout.num_regions;

    CUCO_CUDA_TRY(
      cudaMemsetAsync(part.counts, 0, (layout.num_regions + 1) * sizeof(uint32_t), stream.get()));
    cuckoo_filter_ns::scatter_regions_kernel<config><<<cuco::detail::int_div_ceil(n, tile),
                                                       block_size,
                                                       3 * layout.num_regions * sizeof(uint32_t),
                                                       stream.get()>>>(
      d_keys, n, num_buckets, layout, part.counts, part.tags, part.placement, d_overflow);
    return part;
  }

  /**
   * @brief Returns a device scratch buffer of at least `bytes`, reused across calls.
   *
   * The buffer is retained between batches. Growing it waits for the owning stream so that
   * any in-flight use of the previous allocation has completed.
   */
  void* scratch(size_t bytes, cuda::stream_ref stream)
  {
    // The scratch buffer is owned by the stream that allocated it. Switching streams or
    // growing the buffer waits for that stream before reusing or freeing the memory.
    if (d_scratch && d_scratch_stream != stream.get()) {
      CUCO_CUDA_TRY(cudaStreamSynchronize(d_scratch_stream));
      d_scratch_stream = stream.get();
    }
    if (bytes > d_scratch_bytes) {
      if (d_scratch) {
        CUCO_CUDA_TRY(cudaFreeAsync(d_scratch, d_scratch_stream));
        d_scratch       = nullptr;
        d_scratch_bytes = 0;
      }
      CUCO_CUDA_TRY(cudaMallocAsync(&d_scratch, bytes, stream.get()));
      d_scratch_bytes  = bytes;
      d_scratch_stream = stream.get();
    }
    return d_scratch;
  }

  /// log2(num_buckets); num_buckets is always a power of two.
  [[nodiscard]] size_t bucket_index_bits() const
  {
    return static_cast<size_t>(cuda::std::countr_zero(num_buckets));
  }

  /**
   * @brief This pre-sorts the input keys based on the primary bucket index to allow for
   * coalesced memory access when you later insert them into the filter.
   *
   * @param d_keys Pointer to device memory array of keys to insert
   * @param n Number of keys to insert
   * @param d_output Optional pointer to an output array indicating the success of each key
   * insertion.
   * @param stream CUDA stream to use for the operation.
   * @return size_t Updated number of occupied slots in the filter
   */
  size_t insert_many_sorted(T const* d_keys,
                            size_t const n,
                            bool* d_output          = nullptr,
                            cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}},
                            bool synchronize        = true)
  {
    if (n == 0) { return synchronize ? sync_occupied_slots(stream) : h_num_occupied; }

    packed_tag_type* d_packed_tags = nullptr;
    size_t* d_indices              = nullptr;
    void* d_temp_storage           = nullptr;
    auto const cleanup             = [&]() noexcept {
      if (d_temp_storage) { (void)cudaFreeAsync(d_temp_storage, stream.get()); }
      if (d_indices) { (void)cudaFreeAsync(d_indices, stream.get()); }
      if (d_packed_tags) { (void)cudaFreeAsync(d_packed_tags, stream.get()); }
    };

    try {
      CUCO_CUDA_TRY(cudaMallocAsync(&d_packed_tags, n * sizeof(packed_tag_type), stream.get()));
      CUCO_CUDA_TRY(cudaMallocAsync(&d_indices, n * sizeof(size_t), stream.get()));

      size_t num_blocks = cuco::detail::int_div_ceil(n, block_size);

      cuckoo_filter_ns::compute_packed_tags_kernel<config>
        <<<num_blocks, block_size, 0, stream.get()>>>(
          d_keys, d_packed_tags, d_indices, n, num_buckets);

      size_t temp_storage_bytes = 0;

      CUCO_CUDA_TRY(cub::DeviceRadixSort::SortPairs(d_temp_storage,
                                                    temp_storage_bytes,
                                                    d_packed_tags,
                                                    d_packed_tags,
                                                    d_indices,
                                                    d_indices,
                                                    n,
                                                    0,
                                                    sizeof(packed_tag_type) * 8,
                                                    stream.get()));

      CUCO_CUDA_TRY(cudaMallocAsync(&d_temp_storage, temp_storage_bytes, stream.get()));

      CUCO_CUDA_TRY(cub::DeviceRadixSort::SortPairs(d_temp_storage,
                                                    temp_storage_bytes,
                                                    d_packed_tags,
                                                    d_packed_tags,
                                                    d_indices,
                                                    d_indices,
                                                    n,
                                                    0,
                                                    sizeof(packed_tag_type) * 8,
                                                    stream.get()));

      CUCO_CUDA_TRY(cudaFreeAsync(d_temp_storage, stream.get()));
      d_temp_storage = nullptr;

      cuckoo_filter_ns::insert_kernel_sorted<config>
        <<<num_blocks, block_size, 0, stream.get()>>>(d_packed_tags, d_indices, d_output, n, *this);

      CUCO_CUDA_TRY(cudaFreeAsync(d_indices, stream.get()));
      d_indices = nullptr;
      CUCO_CUDA_TRY(cudaFreeAsync(d_packed_tags, stream.get()));
      d_packed_tags = nullptr;
    } catch (...) {
      cleanup();
      throw;
    }
    return synchronize ? sync_occupied_slots(stream) : h_num_occupied;
  }

  /**
   * @brief Launches an asynchronous membership check for a batch of keys.
   *
   * @param d_keys Pointer to device memory containing keys to check.
   * @param n Number of keys to check.
   * @param d_output Pointer to device memory to store results (true/false).
   * @param stream CUDA stream to use for the operation.
   */
  void contains_many_async(T const* d_keys,
                           size_t const n,
                           bool* d_output,
                           cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
    if (n == 0) { return; }
    size_t num_blocks = cuco::detail::int_div_ceil(n, block_size);
    cuckoo_filter_ns::contains_kernel<config>
      <<<num_blocks, block_size, 0, stream.get()>>>(d_keys, d_output, n, *this);
  }

  /**
   * @brief Checks for the existence of a batch of keys.
   *
   * @param d_keys Pointer to device memory containing keys to check.
   * @param n Number of keys to check.
   * @param d_output Pointer to device memory to store results (true/false).
   * @param stream CUDA stream to use for the operation.
   */
  void contains_many(T const* d_keys,
                     size_t const n,
                     bool* d_output,
                     cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
    if (use_partitioning(n) && apply_by_region<cuckoo_filter_ns::region_operation::contains>(
                                 d_keys, n, d_output, stream)) {
      return;
    }

    contains_many_async(d_keys, n, d_output, stream);
    CUCO_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  }

  /**
   * @brief Launches an asynchronous removal of a set of keys.
   *
   * This path always uses the flat deletion kernel so that it never needs a host-side
   * synchronization. The occupancy counter is updated on the device.
   */
  void erase_many_async(T const* d_keys,
                        size_t const n,
                        bool* d_output          = nullptr,
                        cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
    if (n == 0) { return; }
    size_t num_blocks = cuco::detail::int_div_ceil(n, block_size);
    cuckoo_filter_ns::erase_kernel<config>
      <<<num_blocks, block_size, 0, stream.get()>>>(d_keys, d_output, n, *this);
  }

  /**
   * @brief Tries to remove a set of keys from the filter. If the key is not present, it is
   * ignored.
   *
   * @param d_keys Pointer to the array of keys to remove
   * @param n Number of keys to remove
   * @param d_output Optional pointer to an output array indicating the success of each key
   * removal
   * @param stream CUDA stream to use for the operation
   * @return size_t Updated number of occupied slots in the filter
   */
  size_t erase_many(T const* d_keys,
                    size_t const n,
                    bool* d_output          = nullptr,
                    cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
    if (n == 0) { return sync_occupied_slots(stream); }
    size_t num_blocks = cuco::detail::int_div_ceil(n, block_size);
    if (use_partitioning(n) &&
        apply_by_region<cuckoo_filter_ns::region_operation::erase>(d_keys, n, d_output, stream)) {
      return sync_occupied_slots(stream);
    }
    cuckoo_filter_ns::erase_kernel<config>
      <<<num_blocks, block_size, 0, stream.get()>>>(d_keys, d_output, n, *this);

    return sync_occupied_slots(stream);
  }

  /**
   * @brief Cooperatively clears the filter from device code.
   *
   * @tparam CG Cooperative Group type
   * @param group Cooperative group participating in the clear
   */
  template <class CG>
  __device__ void clear_cooperative(CG group)
  {
    using word_type   = typename bucket_storage::word_type;
    auto const stride = static_cast<size_t>(group.size());
    for (auto i = static_cast<size_t>(group.thread_rank()); i < num_buckets; i += stride) {
      for (std::size_t w = 0; w < bucket_storage::word_count; ++w) {
        d_buckets[i].packed_tags[w].store(word_type{0}, cuda::memory_order_relaxed);
      }
    }
    if (group.thread_rank() == 0) { d_num_occupied->store(0, cuda::memory_order_relaxed); }
    group.sync();
  }

  /**
   * @brief Clears the filter asynchronously on `stream`, removing all items.
   */
  void clear_async(cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
    CUCO_CUDA_TRY(
      cudaMemsetAsync(d_buckets, 0, num_buckets * sizeof(bucket_storage), stream.get()));
    CUCO_CUDA_TRY(
      cudaMemsetAsync(d_num_occupied, 0, sizeof(cuda::std::atomic<size_t>), stream.get()));
  }

  /**
   * @brief Clears the filter, removing all items.
   */
  void clear(cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}})
  {
    clear_async(stream);
    CUCO_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  }

  /**
   * @brief Returns the total number of occupied slots.
   *
   * Retrieves the value from the device counter.
   *
   * @return size_t Number of occupied slots.
   */
  size_t occupied_slots() { return sync_occupied_slots(cuda::stream_ref{cudaStream_t{nullptr}}); }

  /**
   * @brief Returns the occupied-slot count, ordered on `stream`.
   *
   * @param stream Stream on which prior filter operations were enqueued
   * @return size_t Number of occupied slots
   */
  size_t occupied_slots(cuda::stream_ref stream) { return sync_occupied_slots(stream); }

  /**
   * @brief Waits for `stream` and returns the occupied-slot count, reading the counter back in
   * the same stream so only one host round trip is needed.
   */
  size_t sync_occupied_slots(cuda::stream_ref stream)
  {
    CUCO_CUDA_TRY(cudaMemcpyAsync(
      &h_num_occupied, d_num_occupied, sizeof(size_t), cudaMemcpyDeviceToHost, stream.get()));
    CUCO_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    return h_num_occupied;
  }

  template <typename try_word_type>
  __device__ __forceinline__ static bool scan_bucket(bucket_storage& bucket,
                                                     size_t start_word,
                                                     typename bucket_storage::word_type replicated,
                                                     try_word_type try_word)
  {
    using word_type = typename bucket_storage::word_type;
#if __CUDA_ARCH__ >= 1000 && !defined(CUCO_CUCKOO_FILTER_DISABLE_256BIT_LOADS)
    constexpr bool wide = sizeof(bucket_storage) == 32 && sizeof(word_type) == 8;
#else
    constexpr bool wide = false;
#endif
    if constexpr (wide) {
      // Snapshot one sector. Every write still validates its word by CAS.
      word_type words[bucket_storage::word_count];
      asm volatile("ld.relaxed.gpu.global.v4.b64 {%0, %1, %2, %3}, [%4];"
                   : "=l"(words[0]), "=l"(words[1]), "=l"(words[2]), "=l"(words[3])
                   : "l"(&bucket.packed_tags[0]));
      uint32_t matches = 0;
#pragma unroll
      for (uint32_t k = 0; k < bucket_storage::word_count; ++k) {
        matches |= uint32_t(bucket_storage::fp_zero_mask(words[k] ^ replicated) != 0) << k;
      }
      constexpr uint32_t word_mask = bucket_storage::word_count - 1;
      // Rotate the mask to keep the tag-dependent probe order.
      matches = ((matches | (matches << bucket_storage::word_count)) >> start_word) &
                ((1u << bucket_storage::word_count) - 1);
      while (matches != 0) {
        auto const step    = static_cast<uint32_t>(__ffs(matches) - 1);
        auto const idx     = (start_word + step) & word_mask;
        word_type expected = words[0];  // Constant indices keep the snapshot in registers.
#pragma unroll
        for (uint32_t k = 1; k < bucket_storage::word_count; ++k) {
          expected = idx == k ? words[k] : expected;
        }
        if (try_word(idx, expected)) { return true; }
        matches &= matches - 1;
      }
    } else {
      for (size_t i = 0; i < bucket_storage::word_count; ++i) {
        size_t const idx = (start_word + i) & (bucket_storage::word_count - 1);
        if (try_word(idx, bucket.word(idx).load(cuda::memory_order_relaxed))) { return true; }
      }
    }
    return false;
  }

  /** Removes one matching fingerprint without updating the occupancy counter. */
  __device__ bool try_remove_at_bucket(size_t bucket_idx, tag_type tag)
  {
    bucket_storage& bucket = d_buckets[bucket_idx];

    uint32_t const start_slot = tag & (bucket_size - 1);
    size_t const start_word   = start_slot / bucket_storage::tags_per_word;

    using word_type = typename bucket_storage::word_type;

    auto const replicated = cuckoo_filter_ns::replicate_tag<tag_type, word_type>(tag);
    auto try_word         = [&](size_t curr_idx, word_type expected) {
      while (auto const match_mask = bucket_storage::fp_zero_mask(expected ^ replicated)) {
        // Find position of first matching tag
        int bit_pos;
        if constexpr (sizeof(word_type) == 4) {
          bit_pos = __ffs(static_cast<int>(match_mask)) - 1;
        } else {
          bit_pos = __ffsll(static_cast<long long>(match_mask)) - 1;
        }
        size_t tag_idx = bit_pos / bits_per_tag;

        auto desired = bucket.replace_tag(expected, tag_idx, empty_tag);

        bool cas_success = bucket.word(curr_idx).compare_exchange_weak(
          expected, desired, cuda::memory_order_relaxed, cuda::memory_order_relaxed);
        if (cas_success) { return true; }
        // CAS failed, retry with updated expected value
      }
      return false;
    };
    return scan_bucket(bucket, start_word, replicated, try_word);
  }

  /**
   * @brief Attempts to insert a tag into a specific bucket.
   *
   * Scans the bucket for an empty slot and attempts to atomically place the tag.
   *
   * @param bucket_idx Index of the bucket.
   * @param tag Tag to insert.
   * @return true if insertion succeeded, false if the bucket is full.
   */
  __device__ bool try_insert_at_bucket(size_t bucket_idx, tag_type tag)
  {
    bucket_storage& bucket   = d_buckets[bucket_idx];
    uint32_t const start_idx = tag & (bucket_size - 1);
    size_t const start_word  = start_idx / bucket_storage::tags_per_word;

    using word_type = typename bucket_storage::word_type;
    auto try_word   = [&](size_t idx, word_type expected) {
      while (word_type const zeros = bucket_storage::fp_zero_mask(expected)) {
        int bit_pos;
        if constexpr (sizeof(word_type) == 4) {
          bit_pos = __ffs(static_cast<int>(zeros)) - 1;
        } else {
          bit_pos = __ffsll(static_cast<long long>(zeros)) - 1;
        }
        auto const desired = bucket.replace_tag(expected, bit_pos / bits_per_tag, tag);
        if (bucket.word(idx).compare_exchange_strong(
              expected, desired, cuda::memory_order_relaxed, cuda::memory_order_relaxed)) {
          return true;
        }
      }
      return false;
    };

    return scan_bucket(bucket, start_word, word_type{0}, try_word);
  }

  /// Records in `bucket_idx` that a tag with fingerprint `fp` lives in its other bucket.
  __device__ void mark_overflow(size_t bucket_idx, tag_type fp)
  {
    d_buckets[bucket_idx]
      .word(bucket_storage::overflow_word(fp))
      .fetch_or(bucket_storage::overflow_bit(fp));
  }

  /**
   * @brief Inserts a fingerprint into the filter by evicting existing fingerprints. The
   * thread first picks a pseudo-random target to replace with the new fingerprint. Then it
   * tries to insert the evicted fingerprint into its alternate bucket. This process is
   * repeated until either a fingerprint is inserted into an empty slot or the maximum number
   * of evictions is reached.
   *
   * @param fp Fingerprint to insert
   * @param start_bucket Index of the bucket to start the search from
   * @return true if the insertion was successful, false otherwise
   */
  __device__ bool insert_with_eviction_dfs(tag_type fp, size_t start_bucket)
  {
    tag_type current_fp   = fp;
    size_t current_bucket = start_bucket;

    for (size_t evictions = 0; evictions < max_evictions; ++evictions) {
      auto evict_slot = (current_fp + (evictions + 1) * 0x9E3779B1UL) & (bucket_size - 1);

      size_t evict_word    = evict_slot / bucket_storage::tags_per_word;
      size_t evict_tag_idx = evict_slot & (bucket_storage::tags_per_word - 1);

      bucket_storage& bucket = d_buckets[current_bucket];
      auto expected          = bucket.word(evict_word).load(cuda::memory_order_relaxed);
      typename bucket_storage::word_type desired;
      tag_type evicted_fp;

      do {
        evicted_fp = bucket.extract_tag(expected, evict_tag_idx);
        desired    = bucket.replace_tag(expected, evict_tag_idx, current_fp);
      } while (!bucket.word(evict_word)
                  .compare_exchange_strong(
                    expected, desired, cuda::memory_order_relaxed, cuda::memory_order_relaxed));

      if (evicted_fp == empty_tag) { return true; }

      mark_overflow(current_bucket, evicted_fp);
      auto [alt_bucket, new_fp] =
        get_alternate_bucket_with_new_fp(current_bucket, evicted_fp, num_buckets);
      current_bucket = alt_bucket;
      current_fp     = new_fp;

      if (try_insert_at_bucket(current_bucket, current_fp)) { return true; }
    }
    return false;
  }

  /**
   * @brief Inserts a fingerprint using repeated shallow breadth-first attempts.
   *
   * Each round scans a handful of candidate eviction slots in the current bucket for one whose
   * alternate bucket has a free slot. The thread swaps itself into that slot and then places the
   * evicted tag, which it now holds, in the alternate bucket. If no candidate qualifies, it
   * evicts the last scanned slot. Either way, an evicted tag that cannot be placed continues the
   * chain from its alternate bucket. Tags only ever move by swap, so concurrent chains cannot
   * leave duplicate copies. This repeats until insertion succeeds or max_evictions is reached.
   *
   * @param fp Fingerprint to insert
   * @param start_bucket Index of the bucket to start the search from
   * @return true if the insertion was successful, false otherwise
   */
  __device__ bool insert_with_eviction_bfs(tag_type fp, size_t start_bucket)
  {
    constexpr size_t num_candidates = bucket_size / 2 > 1 ? bucket_size / 2 : 1;

    tag_type current_fp   = fp;
    size_t current_bucket = start_bucket;

    size_t evictions = 0;
    while (evictions < max_evictions) {
      bucket_storage& bucket = d_buckets[current_bucket];
      size_t evict_word      = 0;
      size_t evict_tag_idx   = 0;
      bool lookahead         = false;

      for (size_t i = 0; i < num_candidates && !lookahead; ++i) {
        size_t evict_slot =
          (current_fp + i * 0x9E3779B1UL + (evictions + 1) * 0x85EBCA77) & (bucket_size - 1);
        evict_word    = evict_slot / bucket_storage::tags_per_word;
        evict_tag_idx = evict_slot & (bucket_storage::tags_per_word - 1);

        auto packed           = bucket.word(evict_word).load(cuda::memory_order_relaxed);
        tag_type candidate_fp = bucket.extract_tag(packed, evict_tag_idx);

        if (candidate_fp == empty_tag) {
          if (try_insert_at_bucket(current_bucket, current_fp)) { return true; }
          continue;
        }

        auto alt_bucket = cuda::std::get<0>(
          get_alternate_bucket_with_new_fp(current_bucket, candidate_fp, num_buckets));
        using word_type = typename bucket_storage::word_type;
        lookahead = scan_bucket(d_buckets[alt_bucket], 0, word_type{0}, [](size_t, word_type word) {
          return bucket_storage::fp_zero_mask(word) != 0;
        });
      }

      // Swap our tag into the chosen slot; the displaced tag is now held by this thread.
      auto expected = bucket.word(evict_word).load(cuda::memory_order_relaxed);
      typename bucket_storage::word_type desired;
      tag_type evicted_fp;

      do {
        evicted_fp = bucket.extract_tag(expected, evict_tag_idx);
        desired    = bucket.replace_tag(expected, evict_tag_idx, current_fp);
      } while (!bucket.word(evict_word)
                  .compare_exchange_strong(
                    expected, desired, cuda::memory_order_relaxed, cuda::memory_order_relaxed));

      if (evicted_fp == empty_tag) { return true; }

      evictions++;
      mark_overflow(current_bucket, evicted_fp);
      auto [alt_bucket, alt_fp] =
        get_alternate_bucket_with_new_fp(current_bucket, evicted_fp, num_buckets);
      if (try_insert_at_bucket(alt_bucket, alt_fp)) { return true; }
      current_bucket = alt_bucket;
      current_fp     = alt_fp;
    }

    return false;
  }

  /**
   * @brief Inserts a single key into the filter.
   *
   * Computes candidate buckets and attempts insertion, performing eviction if necessary.
   *
   * @param key The key to insert.
   * @return true if insertion succeeded, false if the filter is too full (max evictions
   * reached). A failed insertion may have evicted another key.
   */
  __device__ bool insert(T const& key)
  {
    auto [i1, i2, fp1, fp2] = get_candidate_buckets_and_fps(key, num_buckets);
    return insert_candidates(i1, i2, fp1, fp2);
  }

  /**
   * @brief Inserts a fingerprint given both candidate buckets, evicting if necessary.
   *
   * fp1 is the fingerprint for bucket i1 and fp2 for bucket i2 (equal for non-choice-bit
   * policies).
   */
  __device__ bool insert_candidates(size_t i1, size_t i2, tag_type fp1, tag_type fp2)
  {
    return try_insert_at_bucket(i1, fp1) || insert_outside_primary(i1, i2, fp1, fp2);
  }

  /**
   * @brief The rest of `insert_candidates` once bucket i1 had no room: place the fingerprint in
   * i2, evicting if necessary.
   */
  __device__ bool insert_outside_primary(size_t i1, size_t i2, tag_type fp1, tag_type fp2)
  {
    // Whichever way the key ends up outside i1, lookups must learn to check i2.
    mark_overflow(i1, fp1);
    return try_insert_at_bucket(i2, fp2) || insert_by_eviction(i1, i2, fp1, fp2);
  }

  /// The last resort of `insert_outside_primary`, once neither bucket had room.
  __device__ bool insert_by_eviction(size_t i1, size_t i2, tag_type fp1, tag_type fp2)
  {
    // For eviction, use correct fingerprint for the starting bucket
    auto start_bucket = (fp1 & 1) == 0 ? i1 : i2;
    tag_type evict_fp;

    if constexpr (alt_bucket_policy::uses_choice_bit) {
      evict_fp = (fp1 & 1) == 0 ? fp1 : fp2;
    } else {
      evict_fp = fp1;
    }

    if constexpr (config::eviction_policy == cuco::cuckoo_eviction_policy::bfs) {
      return insert_with_eviction_bfs(evict_fp, start_bucket);
    } else if constexpr (config::eviction_policy == cuco::cuckoo_eviction_policy::dfs) {
      return insert_with_eviction_dfs(evict_fp, start_bucket);
    } else {
      static_assert(config::eviction_policy == cuco::cuckoo_eviction_policy::dfs ||
                      config::eviction_policy == cuco::cuckoo_eviction_policy::bfs,
                    "Unhandled eviction policy");
    }
  }

  /**
   * @brief Checks if a key exists in the filter.
   *
   * @param key The key to check.
   * @return true if the key is found, false otherwise.
   */
  __device__ bool contains(T const& key) const
  {
    auto [i1, i2, fp1, fp2] = get_candidate_buckets_and_fps(key, num_buckets);

    // fp1 is for bucket i1, fp2 is for bucket i2
    // For non-choice-bit policies, fp1 == fp2
    bool overflow = false;
    return d_buckets[i1].contains(fp1, &overflow) || (overflow && d_buckets[i2].contains(fp2));
  }

  /**
   * @brief Removes a key from the filter.
   *
   * @param key The key to remove.
   * @return true if the key was found and removed, false otherwise.
   */
  __device__ bool erase(T const& key)
  {
    auto [i1, i2, fp1, fp2] = get_candidate_buckets_and_fps(key, num_buckets);

    // fp1 is for bucket i1, fp2 is for bucket i2
    // For non-choice-bit policies, fp1 == fp2
    return try_remove_at_bucket(i1, fp1) || try_remove_at_bucket(i2, fp2);
  }
};

namespace cuckoo_filter_ns {

// Without a bound the inlined eviction code takes 54 registers, which leaves room for only four
// 256-thread blocks. Cap the six-block occupancy target at the target SM's thread limit.
template <typename config>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void __launch_bounds__(
  config::block_size,
  cuda::std::min(1536,
                 cuda::device::current_arch_traits().max_threads_per_multiprocessor) /
    config::block_size)
  insert_kernel(typename config::key_type const* keys,
                bool* output,
                size_t n,
                cuckoo_filter_impl<config> filter)
{
  using BlockReduce = cub::BlockReduce<int32_t, config::block_size>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  auto idx = cuco::detail::global_thread_id();

  int32_t success = 0;

  if (idx < n) {
    success = filter.insert(keys[idx]);

    if (output != nullptr) { output[idx] = success; }
  }

  int32_t block_success_sum = BlockReduce(temp_storage).Sum(success);
  __syncthreads();

  if (threadIdx.x == 0) {
    if (block_success_sum > 0) {
      filter.d_num_occupied->fetch_add(block_success_sum, cuda::memory_order_relaxed);
    }
  }
}

template <typename config>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void contains_kernel(typename config::key_type const* keys,
                                                              bool* output,
                                                              size_t n,
                                                              cuckoo_filter_impl<config> filter)
{
  auto idx = cuco::detail::global_thread_id();

  if (idx < n) { output[idx] = filter.contains(keys[idx]); }
}

template <typename config>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void erase_kernel(typename config::key_type const* keys,
                                                           bool* output,
                                                           size_t n,
                                                           cuckoo_filter_impl<config> filter)
{
  using BlockReduce = cub::BlockReduce<int32_t, config::block_size>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  auto idx = cuco::detail::global_thread_id();

  int32_t success = 0;
  if (idx < n) {
    success = filter.erase(keys[idx]);

    if (output != nullptr) { output[idx] = success; }
  }

  int32_t block_sum = BlockReduce(temp_storage).Sum(success);

  if (threadIdx.x == 0 && block_sum > 0) {
    filter.d_num_occupied->fetch_sub(block_sum, cuda::memory_order_relaxed);
  }
}

template <typename config>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void compute_packed_tags_kernel(
  typename config::key_type const* keys,
  typename cuckoo_filter_impl<config>::packed_tag_type* packed_tags,
  size_t* indices,
  size_t n,
  size_t num_buckets)
{
  size_t idx = cuco::detail::global_thread_id();

  if (idx >= n) { return; }

  using filter_type             = cuckoo_filter_impl<config>;
  using packed_tag_type         = typename filter_type::packed_tag_type;
  constexpr size_t bits_per_tag = config::bits_per_tag;

  typename config::key_type key = keys[idx];
  auto [i1, i2, fp1, fp2]       = filter_type::get_candidate_buckets_and_fps(key, num_buckets);

  packed_tags[idx] =
    (static_cast<packed_tag_type>(i1) << bits_per_tag) | static_cast<packed_tag_type>(fp1);
  indices[idx] = idx;
}

template <typename config>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void insert_kernel_sorted(
  typename cuckoo_filter_impl<config>::packed_tag_type const* packed_tags,
  size_t const* indices,
  bool* output,
  size_t n,
  cuckoo_filter_impl<config> filter)
{
  using BlockReduce = cub::BlockReduce<int, config::block_size>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  size_t idx = cuco::detail::global_thread_id();

  using filter_type     = cuckoo_filter_impl<config>;
  using tag_type        = typename filter_type::tag_type;
  using packed_tag_type = typename filter_type::packed_tag_type;

  constexpr size_t bits_per_tag = config::bits_per_tag;
  constexpr tag_type fp_mask    = (1ULL << bits_per_tag) - 1;

  int32_t success = 0;
  if (idx < n) {
    packed_tag_type packed_tag = packed_tags[idx];
    size_t primary_bucket      = packed_tag >> bits_per_tag;
    auto fp                    = static_cast<tag_type>(packed_tag & fp_mask);

    auto [i2, fp2] =
      filter_type::get_alternate_bucket_with_new_fp(primary_bucket, fp, filter.num_buckets);
    success = filter.insert_candidates(primary_bucket, i2, fp, fp2);

    if (output != nullptr) { output[indices[idx]] = success; }
  }

  int32_t block_sum = BlockReduce(temp_storage).Sum(success);

  if (threadIdx.x == 0 && block_sum > 0) {
    filter.d_num_occupied->fetch_add(block_sum, cuda::memory_order_relaxed);
  }
}

// Bins are sized by the launch's region count and each key's region and rank share a register;
// the staged tile limits the kernel to three blocks per SM.
template <typename config>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void __launch_bounds__(config::block_size,
                                                                768 / config::block_size)
  scatter_regions_kernel(typename config::key_type const* keys,
                         size_t n,
                         size_t num_buckets,
                         region_descriptor layout,
                         uint32_t* region_counts,
                         typename cuckoo_filter_impl<config>::region_tag_type* tags,
                         key_slot_location placement,
                         uint32_t* overflow)
{
  using region_tag_type              = typename cuckoo_filter_impl<config>::region_tag_type;
  constexpr uint32_t block_size      = config::block_size;
  constexpr uint32_t tile_size       = block_size * scatter_items_per_thread;
  constexpr uint32_t bins_per_thread = (region_count_limit + block_size - 1) / block_size;
  constexpr uint32_t no_slot         = UINT32_MAX;
  using BlockScan                    = cub::BlockScan<uint32_t, block_size>;

  // bin_count, bin_start and region_base, num_regions entries each.
  extern __shared__ uint32_t bin_shared[];
  uint32_t const num_regions  = layout.num_regions;
  uint32_t* const bin_count   = bin_shared;
  uint32_t* const bin_start   = bin_shared + num_regions;
  uint32_t* const region_base = bin_shared + 2 * num_regions;
  __shared__ region_tag_type staged[tile_size];
  __shared__ uint16_t staged_bin[tile_size];
  __shared__ typename BlockScan::TempStorage scan_storage;

  static_assert(tile_size <= 1u << 16, "ranks share a register with the region");
  for (uint32_t b = threadIdx.x; b < num_regions; b += block_size) {
    bin_count[b] = 0;
  }
  __syncthreads();

  // Rank every key within its region for this tile.
  size_t const base       = static_cast<size_t>(blockIdx.x) * tile_size;
  size_t const local_mask = (size_t{1} << layout.local_bits) - 1;
  region_tag_type tag[scatter_items_per_thread];
  // Region in the high half, rank within the tile's run in the low half.
  uint32_t bin_rank[scatter_items_per_thread];
#pragma unroll
  for (uint32_t k = 0; k < scatter_items_per_thread; ++k) {
    size_t const i = base + k * block_size + threadIdx.x;
    if (i < n) {
      auto [i1, i2, fp1, fp2] =
        cuckoo_filter_impl<config>::get_candidate_buckets_and_fps(keys[i], num_buckets);
      tag[k] = (static_cast<region_tag_type>(i1 & local_mask) << config::bits_per_tag) |
               static_cast<region_tag_type>(fp1);
      auto const b = static_cast<uint32_t>(i1 >> layout.local_bits);
      bin_rank[k]  = b << 16 | atomicAdd(&bin_count[b], 1u);
    }
  }
  __syncthreads();

  uint32_t counts[bins_per_thread];
#pragma unroll
  for (uint32_t j = 0; j < bins_per_thread; ++j) {
    uint32_t const b = threadIdx.x * bins_per_thread + j;
    counts[j]        = b < num_regions ? bin_count[b] : 0;
  }
  BlockScan(scan_storage).ExclusiveSum(counts, counts);
#pragma unroll
  for (uint32_t j = 0; j < bins_per_thread; ++j) {
    uint32_t const b = threadIdx.x * bins_per_thread + j;
    if (b < num_regions) { bin_start[b] = counts[j]; }
  }

  // Claim this tile's share of each region.
  uint32_t const rank_bits = region_rank_bits(num_regions);
  for (uint32_t b = threadIdx.x; b < num_regions; b += block_size) {
    uint32_t const count = bin_count[b];
    uint32_t slot        = no_slot;
    if (count > 0) {
      uint32_t const offset = atomicAdd(&region_counts[b], count);
      bool const rank_fits  = placement.key_run == nullptr || count <= (1u << rank_bits);
      if (offset + count <= layout.capacity && rank_fits) {
        slot = b * layout.capacity + offset;
      } else {
        atomicOr(overflow, 1u);
      }
    }
    region_base[b] = slot;
    if (placement.key_run != nullptr) {
      placement.run_slot[static_cast<size_t>(blockIdx.x) * num_regions + b] = slot;
    }
  }
  __syncthreads();

// Stage the tile grouped by region, then write each region's run contiguously.
#pragma unroll
  for (uint32_t k = 0; k < scatter_items_per_thread; ++k) {
    size_t const i = base + k * block_size + threadIdx.x;
    if (i < n) {
      uint32_t const b = bin_rank[k] >> 16;
      uint32_t const r = bin_rank[k] & 0xffffu;
      uint32_t const s = bin_start[b] + r;
      staged[s]        = tag[k];
      staged_bin[s]    = static_cast<uint16_t>(b);
      if (placement.key_run != nullptr) {
        placement.key_run[i] = static_cast<uint16_t>(b << rank_bits | r);
      }
    }
  }
  __syncthreads();

  auto const tile_count = static_cast<uint32_t>(min(static_cast<size_t>(tile_size), n - base));
  for (uint32_t j = threadIdx.x; j < tile_count; j += block_size) {
    uint32_t const b = staged_bin[j];
    if (region_base[b] != no_slot) { tags[region_base[b] + (j - bin_start[b])] = staged[j]; }
  }
}

template <typename config, region_operation Op>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void __launch_bounds__(region_block_threads,
                                                                region_blocks_per_sm)
  process_regions_kernel(typename cuckoo_filter_impl<config>::region_tag_type const* tags,
                         uint32_t const* region_counts,
                         region_descriptor layout,
                         uint32_t* results,
                         cuckoo_filter_impl<config> filter)
{
  using filter_type          = cuckoo_filter_impl<config>;
  using region_tag_type      = typename filter_type::region_tag_type;
  using tag_type             = typename filter_type::tag_type;
  using BlockScan            = cub::BlockScan<uint32_t, region_block_threads>;
  using BlockReduce          = cub::BlockReduce<int32_t, region_block_threads>;
  constexpr uint32_t threads = region_block_threads;
  constexpr uint32_t chunk   = region_sort_chunk<region_tag_type>;
  constexpr uint32_t items   = chunk / threads;

  // Lanes of a warp whose buckets share a 128-byte line share one L2 request, so the chunk is
  // counting-sorted by local bucket before it is visited. A chunk is a large share of its
  // region, so a warp's 32 sorted entries span few lines.
  extern __shared__ uint4 shared_raw[];
  auto* sorted = reinterpret_cast<region_tag_type*>(shared_raw);
  auto* hits   = reinterpret_cast<uint32_t*>(sorted + chunk);
  __shared__ uint32_t bin_start[threads];
  __shared__ union {
    typename BlockScan::TempStorage scan;
    typename BlockReduce::TempStorage reduce;
  } storage;

  // A region overflowed: the whole batch goes through the unpartitioned path instead.
  if (region_counts[layout.num_regions] != 0) { return; }
  uint32_t const chunks_per_region = cuco::detail::int_div_ceil(layout.capacity, chunk);
  uint32_t const region            = blockIdx.x / chunks_per_region;
  uint32_t const first             = (blockIdx.x % chunks_per_region) * chunk;
  uint32_t const count             = min(region_counts[region], layout.capacity);
  if (first >= count) { return; }
  uint32_t const valid = min(count - first, chunk);
  // Region capacity is a multiple of 32, so the chunk starts on a bitmap word.
  size_t const base = static_cast<size_t>(region) * layout.capacity + first;
  // One bin per thread.
  constexpr uint32_t bin_bits = cuda::std::bit_width(threads) - 1;
  static_assert(threads == 1u << bin_bits, "thread count must be a power of two");
  uint32_t const bin_shift = layout.local_bits > bin_bits ? layout.local_bits - bin_bits : 0;
  auto bin_of              = [&](region_tag_type tag) {
    return static_cast<uint32_t>(tag >> config::bits_per_tag) >> bin_shift;
  };

  // The region's chunks run at about the same time, and each touches lines all over the
  // region. Each block prefetches its share of the region into L2 so the DRAM fetches overlap
  // the sort below and the lookups hit L2.
  {
    using bucket_storage        = typename filter_type::bucket_storage;
    constexpr size_t line_bytes = 128;
    size_t const region_lines =
      ((size_t{1} << layout.local_bits) * sizeof(bucket_storage) + line_bytes - 1) / line_bytes;
    size_t const share =
      cuco::detail::int_div_ceil(region_lines, cuco::detail::int_div_ceil(count, chunk));
    size_t const line        = (first / chunk) * share + threadIdx.x;
    auto const* region_start = reinterpret_cast<char const*>(
      filter.d_buckets + (static_cast<size_t>(region) << layout.local_bits));
    for (size_t l = line; l < min(region_lines, (first / chunk + 1) * share); l += threads) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(region_start + l * line_bytes));
    }
  }

  bin_start[threadIdx.x] = 0;
  __syncthreads();
  region_tag_type tag[items];
  // Sorted positions stay live until the results are un-permuted; two 16-bit positions per
  // register leave room for larger chunks without spilling.
  static_assert(chunk <= 1u << 16, "sorted positions are 16-bit");
  uint32_t packed_pos[(items + 1) / 2] = {};
  auto pos_of = [&](uint32_t k) { return (packed_pos[k / 2] >> (16 * (k % 2))) & 0xffffu; };
#pragma unroll
  for (uint32_t k = 0; k < items; ++k) {
    uint32_t const j = k * threads + threadIdx.x;
    if (j < valid) {
      tag[k] = tags[base + j];
      packed_pos[k / 2] |= atomicAdd(&bin_start[bin_of(tag[k])], 1u) << (16 * (k % 2));
    }
  }
  __syncthreads();
  uint32_t start = bin_start[threadIdx.x];
  BlockScan(storage.scan).ExclusiveSum(start, start);
  bin_start[threadIdx.x] = start;
  __syncthreads();
#pragma unroll
  for (uint32_t k = 0; k < items; ++k) {
    if (k * threads + threadIdx.x < valid) {
      // The rank within a bin plus the bin's start is below the chunk size, so no carry.
      packed_pos[k / 2] += bin_start[bin_of(tag[k])] << (16 * (k % 2));
      sorted[pos_of(k)] = tag[k];
    }
  }
  __syncthreads();

  uint32_t const warp      = threadIdx.x / 32;
  uint32_t const lane      = threadIdx.x % 32;
  auto* const buckets      = filter.d_buckets;
  size_t const num_buckets = filter.num_buckets;
  auto decode              = [&](uint32_t p, size_t& i1, tag_type& fp1) {
    region_tag_type const entry = sorted[p];
    i1                          = (static_cast<size_t>(region) << layout.local_bits) |
         static_cast<size_t>(entry >> config::bits_per_tag);
    fp1 = static_cast<tag_type>(entry & filter_type::fp_mask);
  };
  // Primary buckets first. Work that also needs the alternate bucket is deferred, so a warp
  // does not wait on one lane's second round trip (or eviction chain) at every step.
  static_assert(items <= 32, "deferred entries are tracked in a 32-bit mask");
  uint32_t deferred = 0;
  int32_t changed   = 0;
  for (uint32_t k = 0; k < items; ++k) {
    uint32_t const p = k * threads + threadIdx.x;
    bool success     = false;
    if (p < valid) {
      size_t i1;
      tag_type fp1;
      decode(p, i1, fp1);
      if constexpr (Op == region_operation::insert) {
        success = filter.try_insert_at_bucket(i1, fp1);
        deferred |= uint32_t(!success) << k;
      } else if constexpr (Op == region_operation::erase) {
        success = filter.try_remove_at_bucket(i1, fp1);
        deferred |= uint32_t(!success) << k;
      } else {
        bool overflow = false;
        success       = buckets[i1].contains(fp1, &overflow);
        deferred |= uint32_t(!success && overflow) << k;
      }
      changed += success;
    }
    uint32_t const bits = __ballot_sync(0xffffffffu, success);
    if (lane == 0) { hits[p / 32] = bits; }
  }
  auto visit_alternate = [&](uint32_t p, bool evict) {
    size_t i1;
    tag_type fp1;
    decode(p, i1, fp1);
    auto [i2, fp2] = filter_type::get_alternate_bucket_with_new_fp(i1, fp1, num_buckets);
    bool success;
    if constexpr (Op == region_operation::insert) {
      if (evict) {
        success = filter.insert_by_eviction(i1, i2, fp1, fp2);
      } else {
        // Whichever way the key ends up outside i1, lookups must learn to check i2.
        filter.mark_overflow(i1, fp1);
        success = filter.try_insert_at_bucket(i2, fp2);
      }
    } else if constexpr (Op == region_operation::erase) {
      success = filter.try_remove_at_bucket(i2, fp2);
    } else {
      success = buckets[i2].contains(fp2);
    }
    changed += success;
    if (success) { atomicOr(&hits[p / 32], 1u << (p % 32)); }
  };
  if constexpr (Op == region_operation::contains) {
    __syncwarp();
    while (deferred != 0) {
      uint32_t const k = __ffs(deferred) - 1;
      deferred &= deferred - 1;
      visit_alternate(k * threads + threadIdx.x, false);
    }
  } else {
    // Mutations defer more entries, with longer work each (CAS retries, evictions), so they
    // go through a block-wide queue (reusing `bin_start`): every thread takes an equal share
    // instead of each warp waiting on its busiest lane.
    static_assert(chunk <= 1u << 16, "queued entries are 16-bit chunk offsets");
    constexpr uint32_t queue_size = threads * sizeof(uint32_t) / sizeof(uint16_t);
    auto* const queue             = reinterpret_cast<uint16_t*>(bin_start);
    auto drain                    = [&](bool evict) {
      while (__syncthreads_or(deferred != 0)) {
        uint32_t offset = __popc(deferred);
        uint32_t total;
        BlockScan(storage.scan).ExclusiveSum(offset, offset, total);
        while (deferred != 0 && offset < queue_size) {
          uint32_t const k = __ffs(deferred) - 1;
          deferred &= deferred - 1;
          queue[offset++] = static_cast<uint16_t>(k * threads + threadIdx.x);
        }
        __syncthreads();
        for (uint32_t q = threadIdx.x; q < min(total, queue_size); q += threads) {
          visit_alternate(queue[q], evict);
        }
      }
    };
    drain(false);
    if constexpr (Op == region_operation::insert) {
      // Entries with no room in either bucket evict in a pass of their own, so warps above
      // do not wait on one lane's eviction chain at every step. The last barrier of
      // `drain` made every placement visible in `hits`.
      for (uint32_t k = 0; k < items; ++k) {
        uint32_t const p = k * threads + threadIdx.x;
        deferred |= uint32_t(p < valid && !((hits[p / 32] >> (p % 32)) & 1u)) << k;
      }
      drain(true);
    }
  }
  if constexpr (Op != region_operation::contains) {
    __syncthreads();  // storage.scan is reused for the reduction.
    int32_t const block_sum = BlockReduce(storage.reduce).Sum(changed);
    if (threadIdx.x == 0 && block_sum > 0) {
      if constexpr (Op == region_operation::insert) {
        filter.d_num_occupied->fetch_add(block_sum, cuda::memory_order_relaxed);
      } else {
        filter.d_num_occupied->fetch_sub(block_sum, cuda::memory_order_relaxed);
      }
    }
  }
  if (results == nullptr) { return; }
  __syncthreads();

// Back to slot order. Words past `valid` may belong to the next region, whose capacity can be
// smaller than a chunk, so they are left alone.
#pragma unroll
  for (uint32_t k = 0; k < items; ++k) {
    uint32_t const j    = k * threads + threadIdx.x;
    bool const success  = j < valid && ((hits[pos_of(k) / 32] >> (pos_of(k) % 32)) & 1u);
    uint32_t const bits = __ballot_sync(0xffffffffu, success);
    if (lane == 0 && j < valid) { results[base / 32 + k * (threads / 32) + warp] = bits; }
  }
}

template <typename config>
CUCO_SUPPRESS_KERNEL_WARNINGS __global__ void gather_region_results_kernel(
  uint32_t const* results,
  key_slot_location placement,
  uint32_t num_regions,
  uint32_t const* overflow,
  bool* output,
  size_t n)
{
  constexpr uint32_t items     = bitmap_items_per_thread;
  constexpr uint32_t tile_size = config::block_size * scatter_items_per_thread;
  if (*overflow != 0) { return; }
  extern __shared__ uint32_t run_slot[];
  size_t const tile_runs = static_cast<size_t>(blockIdx.x) * num_regions;
  for (uint32_t b = threadIdx.x; b < num_regions; b += blockDim.x) {
    run_slot[b] = placement.run_slot[tile_runs + b];
  }
  __syncthreads();

  uint32_t const rank_bits = region_rank_bits(num_regions);
  auto bit                 = [&](uint32_t code) {
    uint32_t const slot = run_slot[code >> rank_bits] + (code & ((1u << rank_bits) - 1));
    return (results[slot / 32] >> (slot % 32)) & 1;
  };

  // Consecutive keys per thread: one vector load of placement codes and one vector store.
  static_assert(items == 8, "the vector path moves eight 16-bit indices and eight flags");
  size_t const first = static_cast<size_t>(blockIdx.x) * tile_size + threadIdx.x * items;
  if (first + items <= n && reinterpret_cast<uintptr_t>(output) % 8 == 0) {
    uint4 const s           = *reinterpret_cast<uint4 const*>(placement.key_run + first);
    uint32_t const words[4] = {s.x, s.y, s.z, s.w};
    uint32_t packed[2]      = {};
#pragma unroll
    for (uint32_t q = 0; q < items; ++q) {
      packed[q / 4] |= bit((words[q / 2] >> (16 * (q % 2))) & 0xffffu) << (8 * (q % 4));
    }
    *reinterpret_cast<uint2*>(output + first) = make_uint2(packed[0], packed[1]);
  } else {
    for (size_t idx = first; idx < min(first + items, n); ++idx) {
      output[idx] = bit(placement.key_run[idx]);
    }
  }
}

}  // namespace cuckoo_filter_ns

}  // namespace cuco::detail
