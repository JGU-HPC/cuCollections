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

#include <cuda/functional>
#include <cuda/std/bit>
#include <cuda/std/tuple>

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cuco::detail {

/**
 * @brief Default XOR-based hashing strategy for cuckoo filters.
 * This uses the traditional partial-key cuckoo hashing with XOR operation
 * to compute alternate bucket indices.
 */
template <typename key_type, typename tag_type, size_t bits_per_tag, size_t bucket_size>
struct xor_alt_bucket_policy {
  static constexpr size_t fp_mask = (1ULL << bits_per_tag) - 1;

  static constexpr bool uses_choice_bit = false;

  /**
   * @brief Computes a 64-bit hash of the key.
   * @tparam H Type of the key.
   * @param key The key to hash.
   * @return uint64_t The 64-bit hash value.
   */
  template <typename H>
  static __host__ __device__ uint64_t hash64(H const& key)
  {
    return cuda::hash<H>{}(key);
  }

  /**
   * @brief Performs partial-key cuckoo hashing to find the fingerprint and both
   * bucket indices for a given key.
   *
   * We derive the fingerprint and bucket indices from different parts of the key's
   * hash to greatly reduce the number of collisions. The fingerprint value 0 is reserved to
   * indicate an empty slot, so we use 1 if the computed fingerprint is 0.
   *
   * @param key Key to hash
   * @param num_buckets Number of buckets in the filter
   * @return A tuple of (bucket1, bucket2, fingerprint_for_bucket1, fingerprint_for_bucket2)
   */
  static __host__ __device__ cuda::std::tuple<size_t, size_t, tag_type, tag_type>
  get_candidate_buckets_and_fps(key_type const& key, size_t num_buckets)
  {
    uint64_t const h = hash64(key);

    // Upper 32 bits for the fingerprint
    uint32_t const h_fp   = h >> 32;
    uint32_t const masked = h_fp & fp_mask;

    auto const fp = tag_type(masked == 0 ? 1 : masked);

    // Lower 32 bits for the bucket indices
    uint32_t const h_bucket = h & 0xFFFFFFFF;
    size_t const i1         = h_bucket & (num_buckets - 1);
    size_t const i2         = get_alternate_bucket(i1, fp, num_buckets);

    return {i1, i2, fp, fp};
  }

  /// Mask applied to the hashed fingerprint when computing the alternate bucket.
  static constexpr size_t alt_bucket_bits = 16;

  /**
   * @brief Computes the alternate bucket index using XOR.
   *
   * @param bucket Current bucket index.
   * @param fp Fingerprint.
   * @param num_buckets Total number of buckets (must be power of 2).
   * @return size_t Alternate bucket index.
   */
  static __host__ __device__ size_t get_alternate_bucket(size_t bucket,
                                                         tag_type fp,
                                                         size_t num_buckets)
  {
    constexpr size_t alt_mask = (size_t{1} << alt_bucket_bits) - 1;
    return bucket ^ (hash64(fp) & (num_buckets - 1) & alt_mask);
  }

  /**
   * @brief The number of buckets is enforced to be a power of two in order to allow for efficient
   * modulo on the bucket indices with XOR-based hashing.
   */
  static size_t calculate_num_buckets(size_t capacity)
  {
    auto required_buckets = std::ceil(static_cast<double>(capacity) / bucket_size);
    return cuda::std::bit_ceil(static_cast<size_t>(required_buckets));
  }
};

/**
 * @brief Addition/subtraction-based alternate bucket policy.
 *
 * The table is split into two equally sized halves. A key's two candidate buckets are
 * related by adding or subtracting a fingerprint-derived offset, which permits table
 * sizes that are not powers of two.
 */
template <typename key_type, typename tag_type, size_t bits_per_tag, size_t bucket_size>
struct add_sub_alt_bucket_policy {
  static constexpr size_t fp_mask = (1ULL << bits_per_tag) - 1;

  static constexpr bool uses_choice_bit = false;

  /**
   * @brief Computes a 64-bit hash of the key.
   * @tparam H Type of the key.
   * @param key The key to hash.
   * @return uint64_t The 64-bit hash value.
   */
  template <typename H>
  static __host__ __device__ uint64_t hash64(H const& key)
  {
    return cuda::hash<H>{}(key);
  }

  /**
   * @brief Computes fingerprint and candidate buckets using ADD/SUB operations.
   *
   * The first bucket is in block 0, computed from the hash.
   * The second bucket is in block 1, computed by adding the fingerprint hash
   * to the first bucket index (with wraparound within block 1).
   *
   * @param key Key to hash
   * @param num_buckets Total number of buckets (should be even for proper block division)
   * @return A tuple of (bucket1, bucket2, fingerprint_for_bucket1, fingerprint_for_bucket2)
   */
  static __host__ __device__ cuda::std::tuple<size_t, size_t, tag_type, tag_type>
  get_candidate_buckets_and_fps(key_type const& key, size_t num_buckets)
  {
    uint64_t const h = hash64(key);

    // Upper 32 bits for the fingerprint
    uint32_t const h_fp   = h >> 32;
    uint32_t const masked = h_fp & fp_mask;
    auto const fp         = tag_type(masked == 0 ? 1 : masked);

    // Lower 32 bits for bucket index in block 0
    uint32_t const h_bucket        = h & 0xFFFFFFFF;
    size_t const buckets_per_block = num_buckets / 2;

    size_t const i1 = h_bucket % buckets_per_block;
    size_t const i2 = get_alternate_bucket(i1, fp, num_buckets);

    return {i1, i2, fp, fp};
  }

  /**
   * @brief Computes alternate bucket using ADD/SUB operations.
   *
   * If current bucket is in block 0, alternate is in block 1 (use ADD).
   * If current bucket is in block 1, alternate is in block 0 (use SUB).
   *
   * @param bucket Current bucket index
   * @param fp Fingerprint value
   * @param num_buckets Total number of buckets
   * @return Alternate bucket index
   */
  static __host__ __device__ size_t get_alternate_bucket(size_t bucket,
                                                         tag_type fp,
                                                         size_t num_buckets)
  {
    size_t const buckets_per_block = num_buckets / 2;
    uint64_t const fp_hash         = hash64(fp) % buckets_per_block;

    if (bucket < buckets_per_block) {
      return ((bucket + fp_hash) % buckets_per_block) + buckets_per_block;
    } else {
      return (bucket - fp_hash) % buckets_per_block;
    }
  }

  /**
   * @brief Calculates number of buckets without requiring power of two.
   * The total number is rounded to ensure it's even (for equal block sizes).
   */
  static size_t calculate_num_buckets(size_t capacity)
  {
    auto required_buckets = std::ceil(static_cast<double>(capacity) / bucket_size);

    // Round up to next even number to ensure equal block sizes
    if (static_cast<size_t>(required_buckets) % 2 != 0) { required_buckets += 1; }

    return static_cast<size_t>(required_buckets);
  }
};

/**
 * @brief Offset-based alternate bucket policy with an explicit choice bit.
 *
 * The alternate bucket is obtained by adding or subtracting a fingerprint-derived
 * offset, depending on a choice bit stored in the fingerprint. This supports table
 * sizes that are not powers of two while keeping the two candidate buckets symmetric.
 */
template <typename key_type, typename tag_type, size_t bits_per_tag, size_t bucket_size>
struct offset_alt_bucket_policy {
  static_assert(bits_per_tag >= 2, "bits_per_tag must be at least 2 for choice bit");

  // Choice bit is MSB, fingerprint uses remaining bits
  static constexpr size_t choice_bit_pos = bits_per_tag - 1;
  static constexpr tag_type pure_fp_mask = (tag_type(1) << choice_bit_pos) - 1;

  static constexpr bool uses_choice_bit = true;

  /**
   * @brief Computes a 64-bit hash of the key.
   */
  template <typename H>
  static __host__ __device__ uint64_t hash64(H const& key)
  {
    return cuda::hash<H>{}(key);
  }

  /**
   * @brief Extracts the pure fingerprint (without choice bit).
   */
  static __host__ __device__ tag_type get_pure_fingerprint(tag_type fp)
  {
    return fp & pure_fp_mask;
  }

  /**
   * @brief Extracts the choice bit (0 or 1).
   */
  static __host__ __device__ tag_type get_choice_bit(tag_type fp)
  {
    return (fp >> choice_bit_pos) & 1;
  }

  /**
   * @brief Sets the choice bit in a fingerprint.
   */
  static __host__ __device__ tag_type set_choice_bit(tag_type fp, tag_type choice)
  {
    return (fp & pure_fp_mask) | (choice << choice_bit_pos);
  }

  /**
   * @brief Computes a non-zero offset from a fingerprint (uses pure fp).
   *
   * @param pure_fp Pure fingerprint (without choice bit)
   * @param num_buckets Total number of buckets
   * @return Non-zero offset value in [1, num_buckets-1]
   */
  static __host__ __device__ size_t compute_offset(tag_type pure_fp, size_t num_buckets)
  {
    uint64_t const fp_hash = hash64(pure_fp);
    uint64_t const offset  = fp_hash % num_buckets;
    return offset == 0 ? 1 : offset;
  }

  /**
   * @brief Computes the primary and alternate bucket indices for a given key.
   *
   * Returns both fingerprint variants to avoid redundant computations:
   * - fp1: fingerprint with choice=0 for primary bucket
   * - fp2: fingerprint with choice=1 for alternate bucket
   *
   * @param key Key to hash
   * @param num_buckets Number of buckets in the filter
   * @return A tuple of (bucket1, bucket2, fingerprint_for_bucket1, fingerprint_for_bucket2)
   */
  static __host__ __device__ cuda::std::tuple<size_t, size_t, tag_type, tag_type>
  get_candidate_buckets_and_fps(key_type const& key, size_t num_buckets)
  {
    uint64_t const h = hash64(key);

    // Upper 32 bits for the fingerprint (use bits_per_tag-1 bits)
    uint32_t const h_fp   = h >> 32;
    uint32_t const masked = h_fp & pure_fp_mask;
    // Ensure non-zero (0 is reserved for empty)
    tag_type const pure_fp = tag_type(masked == 0 ? 1 : masked);

    // Create both fingerprint variants (choice=0 and choice=1)
    tag_type const fp1 = set_choice_bit(pure_fp, 0);
    tag_type const fp2 = set_choice_bit(pure_fp, 1);

    // Lower 32 bits for the bucket index
    uint32_t const h_bucket = h & 0xFFFFFFFF;
    size_t const i1         = h_bucket % num_buckets;

    // Compute i2 using the fingerprint offset
    size_t const offset = compute_offset(pure_fp, num_buckets);
    size_t const i2     = (i1 + offset) % num_buckets;

    return {i1, i2, fp1, fp2};
  }

  /**
   * @brief Computes the alternate bucket index using asymmetric offset.
   *
   * The choice bit determines direction:
   * - choice=0: we're at primary bucket, add offset to get alternate
   * - choice=1: we're at alternate bucket, subtract offset to get primary
   *
   * @param bucket Current bucket index.
   * @param fp Fingerprint (with choice bit).
   * @param num_buckets Total number of buckets.
   * @return Alternate bucket index.
   */
  static __host__ __device__ size_t get_alternate_bucket(size_t bucket,
                                                         tag_type fp,
                                                         size_t num_buckets)
  {
    tag_type const pure_fp = get_pure_fingerprint(fp);
    tag_type const choice  = get_choice_bit(fp);
    size_t const offset    = compute_offset(pure_fp, num_buckets);

    if (choice == 0) {
      return (bucket + offset) % num_buckets;
    } else {
      return (bucket + num_buckets - offset) % num_buckets;
    }
  }

  /**
   * @brief Computes alternate bucket AND updated fingerprint for eviction.
   *
   * Returns what the alternate bucket would be AND what the new fp would be
   * (with flipped choice bit). This is used during eviction when we need both.
   *
   * @param bucket Current bucket index.
   * @param fp Fingerprint (with choice bit).
   * @param num_buckets Total number of buckets.
   * @return Tuple of (alternate bucket index, new fingerprint with flipped choice bit).
   */
  static __host__ __device__ cuda::std::tuple<size_t, tag_type> get_alternate_bucket_with_new_fp(
    size_t bucket, tag_type fp, size_t num_buckets)
  {
    tag_type const pure_fp = get_pure_fingerprint(fp);
    tag_type const choice  = get_choice_bit(fp);
    size_t const offset    = compute_offset(pure_fp, num_buckets);

    size_t alt;
    if (choice == 0) {
      alt = (bucket + offset) % num_buckets;
    } else {
      alt = (bucket + num_buckets - offset) % num_buckets;
    }

    tag_type new_fp = set_choice_bit(pure_fp, 1 - choice);
    return {alt, new_fp};
  }

  /**
   * @brief Calculates number of buckets without requiring power of two.
   */
  static size_t calculate_num_buckets(size_t capacity)
  {
    auto required_buckets = std::ceil(static_cast<double>(capacity) / bucket_size);
    return static_cast<size_t>(required_buckets);
  }
};

/**
 * @brief Configuration structure for the cuckoo filter implementation.
 *
 * This struct defines the compile-time parameters for the cuckoo filter implementation,
 * including key type, tag size, bucket size, and eviction policies.
 *
 * @tparam T The type of the keys stored in the filter.
 * @tparam bits_per_tag_ Number of bits per fingerprint tag.
 * @tparam max_evictions_ Maximum number of evictions during insertion before failure.
 * @tparam block_size_ CUDA block size for kernels.
 * @tparam bucket_size_ Number of slots per bucket.
 * @tparam AltBucketPolicy_ Policy for calculating alternate bucket indices.
 * @tparam eviction_policy_ Policy for eviction during insertion (DFS or BFS).
 * @tparam WordType_ The atomic word type for bucket storage (uint32_t or uint64_t).
 */
template <typename T,
          size_t bits_per_tag_,
          size_t max_evictions_ = 500,
          size_t block_size_    = 256,
          size_t bucket_size_   = 16,
          template <typename, typename, size_t, size_t> class AltBucketPolicy_ =
            xor_alt_bucket_policy,
          cuco::cuckoo_eviction_policy eviction_policy_ = cuco::cuckoo_eviction_policy::bfs,
          typename WordType_                            = uint64_t>
struct cuckoo_filter_config {
  static_assert(block_size_ <= 256, "block_size must not exceed 256");
  static_assert(block_size_ % 32 == 0, "block_size must be a multiple of the warp size");
  static_assert(bits_per_tag_ == 8 || bits_per_tag_ == 16 || bits_per_tag_ == 32,
                "bits_per_tag must be 8, 16, or 32");
  static_assert(cuda::std::has_single_bit(bucket_size_), "bucket_size must be a power of two");

  using key_type                                                = T;
  static constexpr size_t bits_per_tag                          = bits_per_tag_;
  static constexpr size_t max_evictions                         = max_evictions_;
  static constexpr size_t block_size                            = block_size_;
  static constexpr size_t bucket_size                           = bucket_size_;
  static constexpr cuco::cuckoo_eviction_policy eviction_policy = eviction_policy_;

  using tag_type = typename std::conditional<
    bits_per_tag <= 8,
    uint8_t,
    typename std::conditional<bits_per_tag <= 16, uint16_t, uint32_t>::type>::type;

  using word_type = WordType_;
  static_assert(std::is_same_v<word_type, uint32_t> || std::is_same_v<word_type, uint64_t>,
                "word_type must be uint32_t or uint64_t");
  static_assert(sizeof(tag_type) <= sizeof(word_type), "tag_type must fit within word_type");

  /// The top bit of every slot holds the bucket's overflow mask, so fingerprints use the rest.
  using alt_bucket_policy = AltBucketPolicy_<key_type, tag_type, bits_per_tag - 1, bucket_size_>;

  /// Fingerprint bits left after the overflow mask and, for offset policies, the choice bit.
  static constexpr size_t usable_fingerprint_bits =
    bits_per_tag - 1 - (alt_bucket_policy::uses_choice_bit ? 1 : 0);
};

}  // namespace cuco::detail
