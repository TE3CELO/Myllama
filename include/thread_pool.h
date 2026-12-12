// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_THREAD_POOL_H_
#define INCLUDE_MINI_LLAMA_THREAD_POOL_H_

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace llama {

// ---------------------------------------------------------------------------
// 线程数配置
//
// 0 表示"自动"（用硬件并发数）。--threads 参数会调用 SetThreadCount()。
// 这里用 C++17 的 inline 变量语义（函数内 static）保证全程序只有一份，
// 而不是每个 .cpp 各有一份。
// ---------------------------------------------------------------------------
inline int& ThreadCountStorage() {
  static int value = 0;
  return value;
}

inline int GetThreadCount() {
  if (ThreadCountStorage() > 0) {
    return ThreadCountStorage();
  }
  const unsigned hw = std::thread::hardware_concurrency();
  return hw > 0 ? static_cast<int>(hw) : 4;
}

inline void SetThreadCount(int n) { ThreadCountStorage() = n > 0 ? n : 0; }

// 常驻线程池。
//
// 为什么需要：前向里每层都有好几个小矩阵乘（896×896、896×4864），
// 如果每次调用都新建 std::thread，光是线程创建/销毁就比计算本身还贵
// （实测：24 层 × 6 次 × 32 线程，单 token 从 40ms 掉到 136ms）。
// 这里改成一次性建好、用条件变量派活，单次分发开销在 10µs 量级。
//
// 与"每次新建线程"的版本相比，这里额外支持：
//   1. 工作线程里抛出的异常会被捕获，在调用线程重新抛出（否则整个进程会 terminate）
//   2. 支持只使用其中一部分 worker（配合 SetThreadCount）
class ThreadPool {
 public:
  static ThreadPool& Instance() {
    static ThreadPool pool;
    return pool;
  }

  int size() const { return static_cast<int>(workers_.size()); }

  // 把 [0, slices) 分给线程执行 fn(slice)，阻塞到全部完成。
  // 若某个 slice 抛异常，等全部 slice 结束后在调用线程重抛第一个异常。
  void Run(int slices, const std::function<void(int)>& fn) {
    if (slices <= 1 || workers_.empty()) {
      for (int i = 0; i < slices; ++i) fn(i);  // 就在当前线程跑，异常自然向上抛
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mutex_);
      fn_ = &fn;
      total_ = slices;
      next_ = 0;
      done_ = 0;
      {
        std::lock_guard<std::mutex> elk(exception_mutex_);
        exception_ = nullptr;  // 清掉上一轮的残留
      }
      ++generation_;
    }
    cv_.notify_all();

    std::exception_ptr to_throw;
    {
      std::unique_lock<std::mutex> lk(mutex_);
      done_cv_.wait(lk, [this] { return done_ == total_; });
      fn_ = nullptr;
      std::lock_guard<std::mutex> elk(exception_mutex_);
      to_throw = exception_;
      exception_ = nullptr;
    }
    if (to_throw) {
      std::rethrow_exception(to_throw);
    }
  }

 private:
  ThreadPool() {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    // 留一个核给主线程；上限 32（再多对这类尺寸的矩阵没有收益）
    const int n = static_cast<int>(std::min<unsigned>(hw > 1 ? hw - 1 : 1, 32));
    for (int i = 0; i < n; ++i) {
      workers_.emplace_back([this] { WorkerLoop(); });
    }
  }

  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  void WorkerLoop() {
    uint64_t seen = 0;
    while (true) {
      int index = -1;
      const std::function<void(int)>* fn = nullptr;
      {
        std::unique_lock<std::mutex> lk(mutex_);
        cv_.wait(lk, [this, &seen] { return stop_ || generation_ != seen; });
        if (stop_) return;
        seen = generation_;
        if (next_ >= total_) continue;  // 这一轮已经被别人抢完了
        index = next_++;
        fn = fn_;
      }
      if (fn != nullptr && index >= 0) {
        try {
          (*fn)(index);
        } catch (...) {
          // 线程里逃出去的异常会让整个进程 terminate，所以必须在这里接住
          std::lock_guard<std::mutex> elk(exception_mutex_);
          if (!exception_) {
            exception_ = std::current_exception();
          }
        }
      }
      {
        std::lock_guard<std::mutex> lk(mutex_);
        ++done_;
        if (done_ == total_) done_cv_.notify_one();
      }
    }
  }

  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::mutex exception_mutex_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  const std::function<void(int)>* fn_ = nullptr;
  std::exception_ptr exception_;
  int total_ = 0;
  int next_ = 0;
  int done_ = 0;
  uint64_t generation_ = 0;
  bool stop_ = false;
};

// 把 [0, total) 切成 slices 段，分给线程池执行 body(begin, end)。
// 切法：前 remainder 段各多一个，保证不重不漏（整数除法会丢余数）。
inline void ParallelForSlices(int total, int slices,
                              const std::function<void(int, int)>& body) {
  if (total <= 0) {
    return;
  }
  slices = std::min(slices, total);
  slices = std::min(slices, ThreadPool::Instance().size());
  if (slices <= 1) {
    body(0, total);
    return;
  }

  // 先算好每段起点，避免每个 worker 各自重复累加
  std::vector<int> begins(static_cast<size_t>(slices) + 1, 0);
  const int chunk = total / slices;
  const int remainder = total % slices;
  int cursor = 0;
  for (int s = 0; s < slices; ++s) {
    begins[static_cast<size_t>(s)] = cursor;
    cursor += chunk + (s < remainder ? 1 : 0);
  }
  begins[static_cast<size_t>(slices)] = total;

  ThreadPool::Instance().Run(slices, [&](int s) {
    body(begins[static_cast<size_t>(s)], begins[static_cast<size_t>(s) + 1]);
  });
}

// 默认版：线程数取 GetThreadCount()，任务太碎就不并行（避免调度开销大于收益）。
inline void ParallelFor(int total, const std::function<void(int, int)>& body) {
  if (total <= 0) {
    return;
  }
  const int threads = GetThreadCount();
  constexpr int kMinChunk = 16;  // 每个线程至少分到 16 个任务才值得开
  if (total < threads * kMinChunk) {
    body(0, total);
    return;
  }
  ParallelForSlices(total, threads, body);
}

}  // namespace llama

#endif  // INCLUDE_MINI_LLAMA_THREAD_POOL_H_
