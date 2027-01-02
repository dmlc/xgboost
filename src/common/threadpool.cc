/**
 * Copyright 2026, XGBoost Contributors
 */
#include "threadpool.h"

#include <algorithm>           // for max, min
#include <atomic>              // for atomic
#include <condition_variable>  // for condition_variable
#include <cstdint>             // for int32_t
#include <exception>           // for exception_ptr, current_exception, rethrow_exception
#include <functional>          // for function
#include <memory>              // for unique_ptr
#include <mutex>               // for lock_guard, mutex, unique_lock
#include <string>              // for string, to_string
#include <thread>              // for thread

#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__)
#include <unistd.h>  // for getpid, pid_t
#endif

#include "threading_utils.h"        // for NameThread
#include "utils.h"                  // for MakeCleanup
#include "xgboost/global_config.h"  // for GlobalConfigThreadLocalStore, InitNewThread
#include "xgboost/logging.h"        // for CHECK_EQ

namespace xgboost::common {
std::int32_t GlobalThreadPoolExecutor::MaxNumWorkers() noexcept {
  if (in_parallel_) {
    return 1;
  }
  static auto max_n_threads = std::thread::hardware_concurrency();
  auto limit = std::max(1u, max_n_threads);
  auto configured = GlobalConfigThreadLocalStore::Get()->nthread;
  return configured > 0 ? std::min(limit, static_cast<unsigned>(configured)) : limit;
}

void ThreadPool::EnsureCapacity(std::int32_t n_threads) {
  std::unique_lock lock{grow_mu_};
  for (auto i = static_cast<std::int32_t>(pool_.size()); i < n_threads; ++i) {
    pool_.emplace_back(worker_fn_);
    std::string name_i = name_ + "-" + std::to_string(i);
    NameThread(&pool_.back(), name_i);
  }
}

void ThreadPool::RunBlocks(std::int32_t n_blocks, std::function<void(std::int32_t)> const& run) {
  std::mutex done_mu;
  std::condition_variable done;
  std::int32_t remaining{0};
  std::exception_ptr error;
  auto worker = [&](std::int32_t t) {
    std::exception_ptr failure;
    try {
      run(t);
    } catch (...) {
      failure = std::current_exception();
    }
    std::lock_guard lock{done_mu};
    if (failure && !error) {
      error = failure;
    }
    if (--remaining == 0) {
      done.notify_one();
    }
  };
  {
    // Drain even if queue growth or the caller's block throws.
    auto drain = MakeCleanup([&] {
      std::unique_lock lock{done_mu};
      done.wait(lock, [&] { return remaining == 0; });
    });
    std::unique_lock lock{mu_};
    // Hold mu_ across all increments of remaining so they finish before any worker can
    // dequeue a block from this batch. After that, done_mu protects all accesses to remaining.
    for (std::int32_t t = 1; t < n_blocks; ++t) {
      tasks_.emplace([&, t] { worker(t); });
      ++remaining;
      cv_.notify_one();
    }
    lock.unlock();
    run(0);
  }
  if (error) {
    std::rethrow_exception(error);
  }
}

ThreadPool* GetGlobalThreadPool(std::int32_t n_threads) {
  // A POSIX fork inherits the pool; Windows child processes start with a fresh address space.
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__)
  // Record ownership before constructing the pool. A forked child must avoid both the
  // static initialization guard and the pool's locks and workers.
  static_assert(std::atomic<pid_t>::is_always_lock_free);
  static std::atomic<pid_t> owner{0};
  auto const pid = getpid();
  auto owner_pid = owner.load();
  if (owner_pid == 0 && owner.compare_exchange_strong(owner_pid, pid)) {
    owner_pid = pid;
  }
  CHECK_EQ(owner_pid, pid) << "Cannot use the XGBoost thread pool inherited from a parent process. "
                           << "Use a fresh process or set nthread=1 in the forked child.";

  auto destroy = [](ThreadPool* pool) {
    // Joining the parent's workers during normal child exit would also be unsafe.
    if (getpid() == owner.load()) {
      delete pool;
    }
  };
  static std::unique_ptr<ThreadPool, decltype(destroy)> pool{
      new ThreadPool{"te", 1, InitNewThread{}}, destroy};
  pool->EnsureCapacity(n_threads);
  return pool.get();
#else
  static ThreadPool pool("te", 1, InitNewThread{});
  pool.EnsureCapacity(n_threads);
  return &pool;
#endif
}
}  // namespace xgboost::common
