#pragma once

// Persistent thread pool for parallel case-group flushes in the CPU engine
// (docs/parallel-execution-design.md). Workers live for the process lifetime;
// parallel_for distributes indices over the workers plus the calling thread,
// blocks until all are done, and rethrows the first worker exception. With
// zero workers parallel_for runs inline on the caller.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace suqu {

class ThreadPool {
 public:
  explicit ThreadPool(std::size_t worker_count) {
    workers_.reserve(worker_count);
    for (std::size_t i = 0; i < worker_count; ++i) {
      workers_.emplace_back([this] { worker_loop(); });
    }
  }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
      ++generation_;
    }
    cv_.notify_all();
    for (auto& worker : workers_) worker.join();
  }

  std::size_t size() const { return workers_.size(); }

  void parallel_for(std::size_t count, const std::function<void(std::size_t)>& function) {
    if (count == 0) return;
    if (workers_.empty()) {
      for (std::size_t i = 0; i < count; ++i) function(i);
      return;
    }
    std::unique_lock<std::mutex> lock(mutex_);
    function_ = &function;
    count_ = count;
    next_.store(0, std::memory_order_relaxed);
    remaining_.store(count, std::memory_order_relaxed);
    first_error_ = nullptr;
    ++generation_;
    cv_.notify_all();
    lock.unlock();
    run_chunk();
    lock.lock();
    done_cv_.wait(lock, [this] {
      return remaining_.load(std::memory_order_acquire) == 0;
    });
    function_ = nullptr;
    if (first_error_) std::rethrow_exception(first_error_);
  }

 private:
  void run_chunk() {
    const std::function<void(std::size_t)>* function = function_;
    const std::size_t count = count_;
    for (;;) {
      const std::size_t i = next_.fetch_add(1, std::memory_order_relaxed);
      if (i >= count) break;
      try {
        (*function)(i);
      } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!first_error_) first_error_ = std::current_exception();
      }
      if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lock(mutex_);
        done_cv_.notify_all();
      }
    }
  }

  void worker_loop() {
    std::size_t seen_generation = 0;
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      cv_.wait(lock, [&] { return stop_ || generation_ != seen_generation; });
      if (stop_) return;
      seen_generation = generation_;
      lock.unlock();
      run_chunk();
      lock.lock();
    }
  }

  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  bool stop_ = false;
  std::size_t generation_ = 0;
  const std::function<void(std::size_t)>* function_ = nullptr;  // guarded by mutex_
  std::size_t count_ = 0;                                       // guarded by mutex_
  std::atomic<std::size_t> next_{0};
  std::atomic<std::size_t> remaining_{0};
  std::exception_ptr first_error_;  // guarded by mutex_
};

}  // namespace suqu
