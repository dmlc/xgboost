/**
 * Copyright 2017-2026, XGBoost Contributors
 */
#include <gtest/gtest.h>

#include <cstdint>  // for uint32_t
#include <numeric>  // for iota
#include <vector>   // for vector

#include "../../../src/common/compressed_iterator.h"

namespace xgboost::common {
TEST(CompressedIterator, WordReader) {
  std::vector<std::uint32_t> words(16);
  std::iota(words.begin(), words.end(), 1u);
  auto bytes = reinterpret_cast<CompressedByteT const*>(words.data());

  WordReader reader{bytes};
  for (std::size_t i = 0; i < words.size(); ++i) {
    ASSERT_EQ(reader.Word(i), words[i]);
  }
  // Split at every word, including an empty first or second part.
  for (std::size_t n0 = 0; n0 <= words.size(); ++n0) {
    std::vector<std::uint32_t> first(words.cbegin(), words.cbegin() + n0);
    std::vector<std::uint32_t> second(words.cbegin() + n0, words.cend());
    DoubleWordReader split{reinterpret_cast<CompressedByteT const*>(first.data()),
                           first.size() * sizeof(std::uint32_t),
                           reinterpret_cast<CompressedByteT const*>(second.data())};
    for (std::size_t i = 0; i < words.size(); ++i) {
      ASSERT_EQ(split.Word(i), words[i]);
    }
  }
}
}  // namespace xgboost::common
