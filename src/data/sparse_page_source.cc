/**
 *  Copyright 2021-2026, XGBoost Contributors
 */
#include "sparse_page_source.h"

#include <cerrno>       // for errno, ENOENT
#include <cstdio>       // for remove
#include <filesystem>   // for absolute, path, is_directory
#include <memory>       // for make_shared
#include <numeric>      // for partial_sum
#include <string>       // for string
#include <string_view>  // for string_view
#include <utility>      // for exchange

#include "../collective/communicator-inl.h"  // for IsDistributed, GetRank

namespace xgboost::data {
void Cache::Commit() {
  if (!this->written) {
    std::partial_sum(this->offset.begin(), this->offset.end(), this->offset.begin());
    this->written = true;
  }
}

Cache::~Cache() {
  if (file_created && std::remove(name.c_str()) != 0 && errno != ENOENT) {
    LOG(WARNING) << "Couldn't remove external memory cache file " << name
                 << "; you may want to remove it manually";
  }
}

std::shared_ptr<Cache> Cache::Regenerate() {
  auto cache = std::make_shared<Cache>(name, on_host);
  // An iterator may still hold the old cache. Only the new cache should remove the file.
  cache->file_created = std::exchange(file_created, false);
  return cache;
}

std::string MakeCachePrefix(std::string cache_prefix) {
  std::string_view constexpr kDftname{"DMatrix"};
  cache_prefix = cache_prefix.empty() ? kDftname : cache_prefix;
  // Use the directory if one exists
  if (std::filesystem::is_directory(cache_prefix)) {
    cache_prefix = (std::filesystem::path{cache_prefix} / kDftname).string();  // NOLINT
  }
  // Avoid conflicts in distributed environments.
  if (collective::IsDistributed()) {
    cache_prefix += ("-r" + std::to_string(collective::GetRank()));
  }
  // The working directory can change before the cache is read or removed.
  return std::filesystem::absolute(cache_prefix).string();
}
}  // namespace xgboost::data
