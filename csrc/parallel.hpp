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

// Resolve a thread count: 0 or negative means the module's default, which is
// "one per core" unless `set_default_threads` capped it.
inline int resolve_threads(int requested, long long items) {
    if (requested <= 0) requested = default_threads().load(std::memory_order_relaxed);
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
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        const long long begin = t * step;
        const long long end = std::min(begin + step, n);
        if (begin < end) pool.emplace_back(body, begin, end, t);
    }
    for (auto& th : pool) th.join();
}

}  // namespace smappy
