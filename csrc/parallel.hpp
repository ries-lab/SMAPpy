// Splitting per-frame work over threads.
//
// Every stage here treats frames independently, so parallelising means handing
// each thread a contiguous range of frames.  No locks and no shared state: the
// only coordination is the join at the end.
#pragma once

#include <algorithm>
#include <atomic>
#include <functional>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#elif defined(_WIN32)
// declared here rather than through <windows.h>, whose min and max macros break
// std::min; the same types, so a translation unit that includes it too agrees
extern "C" __declspec(dllimport) void* __stdcall GetCurrentThread(void);
extern "C" __declspec(dllimport) int __stdcall SetThreadPriority(void* thread, int priority);
extern "C" __declspec(dllimport) int __stdcall GetThreadPriority(void* thread);
#else
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace smappy {

// What "0 threads" means in this module: 0 is one per core, a positive number
// is a cap the user set (`smappy.resources`: a computer shared with an
// acquisition).  One per extension module -- each .so has its own copy of this
// inline function's static -- so Python sets it in each (`set_default_threads`).
// Atomic because the switch may be flipped while a fit's threads read it.
inline std::atomic<int>& default_threads() {
    static std::atomic<int> threads{0};
    return threads;
}

// A *job* (`smappy.resources.job`): work that runs long -- a fit, a batch, a drift
// correction -- which the profile limits, where the window and the renderer are
// never limited (a whole process in the background state made scrolling 50 times
// slower on a busy Mac, 2026-12).  A thread is in a job when Python said so from
// it (`set_in_job`), the limits are the module's, set by `set_job_limits` and read
// at each call, so a running fit follows a change from its next block.  `level`:
// 0 normal priority, 1 lower, 2 lowest.
struct JobLimits {
    std::atomic<int> threads{0};
    std::atomic<int> level{0};
};

inline JobLimits& job_limits() {
    static JobLimits limits;
    return limits;
}

inline bool& in_job() {
    thread_local bool on = false;
    return on;
}

// The priority the threads a call starts take: the job's, else none of ours.
inline int job_level() {
    return in_job() ? job_limits().level.load(std::memory_order_relaxed) : 0;
}

// Lower the calling thread to `level` (nothing at 0).  A worker started here does
// not inherit its starter's priority on macOS or Windows (measured: a std::thread
// is QOS_CLASS_DEFAULT whatever its parent's), so each one sets its own.  On
// macOS utility and background are the QoS classes, background running on the
// efficiency cores only; on Linux the thread's nice value, 5 or 10, which only
// goes up.
inline void lower_this_thread(int level) {
    if (level <= 0) return;
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(level >= 2 ? QOS_CLASS_BACKGROUND : QOS_CLASS_UTILITY, 0);
#elif defined(_WIN32)
    SetThreadPriority(GetCurrentThread(), level >= 2 ? -2 : -1);  // LOWEST, BELOW_NORMAL
#else
    const int nice = level >= 2 ? 10 : 5;
    const auto tid = static_cast<id_t>(syscall(SYS_gettid));
    if (getpriority(PRIO_PROCESS, tid) < nice) setpriority(PRIO_PROCESS, tid, nice);
#endif
}

// The calling thread's priority as the system says it (macOS's QoS class, Windows'
// thread priority, Linux's nice): for the tests, which ask what a worker got.
inline int this_thread_priority() {
#if defined(__APPLE__)
    return static_cast<int>(qos_class_self());
#elif defined(_WIN32)
    return GetThreadPriority(GetCurrentThread());
#else
    return getpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)));
#endif
}

// Resolve a thread count: 0 or negative means the module's default -- in a job
// the job's cap, else "one per core" unless `set_default_threads` capped it.
inline int resolve_threads(int requested, long long items) {
    if (requested <= 0)
        requested = in_job() ? job_limits().threads.load(std::memory_order_relaxed)
                             : default_threads().load(std::memory_order_relaxed);
    if (requested <= 0) {
        requested = static_cast<int>(std::thread::hardware_concurrency());
        if (requested <= 0) requested = 1;
    }
    if (items > 0 && requested > items) requested = static_cast<int>(items);
    return std::max(requested, 1);
}

// Run `body(begin, end, thread_index)` over contiguous chunks of [0, n).
template <class Body>
void parallel_ranges(long long n, int n_threads, Body body) {
    n_threads = resolve_threads(n_threads, n);
    if (n_threads == 1 || n <= 1) {
        body(0LL, n, 0);
        return;
    }

    const long long step = (n + n_threads - 1) / n_threads;
    const int level = job_level();
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        const long long begin = t * step;
        const long long end = std::min(begin + step, n);
        if (begin < end)
            pool.emplace_back([body, begin, end, t, level]() mutable {
                lower_this_thread(level);
                body(begin, end, t);
            });
    }
    for (auto& th : pool) th.join();
}

}  // namespace smappy
