/**
 * Copyright 2017-2026, XGBoost Contributors
 * \file compressed_iterator.h
 */
#pragma once
#include <cstddef>  // for size_t
#include <cstdint>  // for uint32_t

#include "xgboost/base.h"  // for XGBOOST_RESTRICT, XGBOOST_DEVICE

namespace xgboost::common {
using CompressedByteT = unsigned char;

/**
 * @brief Reads the 32-bit words of a buffer of bit-packed symbols.
 */
class WordReader {
  std::uint32_t const *XGBOOST_RESTRICT words_{nullptr};

 public:
  WordReader() = default;
  explicit WordReader(CompressedByteT const *XGBOOST_RESTRICT buffer)
      : words_{reinterpret_cast<std::uint32_t const *>(buffer)} {}

  [[nodiscard]] XGBOOST_DEVICE std::uint32_t Word(std::size_t idx) const { return words_[idx]; }
};

/**
 * @brief Reads the words of a buffer that is stored in two parts, used by the external
 *        memory version of the ELLPACK. The first part must hold a whole number of words.
 */
class DoubleWordReader {
  std::uint32_t const *XGBOOST_RESTRICT words0_{nullptr};
  std::uint32_t const *XGBOOST_RESTRICT words1_{nullptr};
  std::size_t n0_{0};  // The number of words in the first part.

 public:
  DoubleWordReader() = default;
  DoubleWordReader(CompressedByteT const *XGBOOST_RESTRICT buf0, std::size_t n0_bytes,
                   CompressedByteT const *XGBOOST_RESTRICT buf1)
      : words0_{reinterpret_cast<std::uint32_t const *>(buf0)},
        words1_{reinterpret_cast<std::uint32_t const *>(buf1)},
        n0_{n0_bytes / sizeof(std::uint32_t)} {}

  [[nodiscard]] XGBOOST_DEVICE std::uint32_t Word(std::size_t idx) const {
    return idx < n0_ ? words0_[idx] : words1_[idx - n0_];
  }
};
}  // namespace xgboost::common
