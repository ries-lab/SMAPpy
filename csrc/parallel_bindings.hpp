// What every extension module says about its threads, bound once
// (`smappy.resources` sets them in each: each .so has its own copy of
// parallel.hpp's statics and thread-locals).
#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <vector>

#include "parallel.hpp"

namespace smappy {

inline void bind_threads(pybind11::module_& m) {
    namespace py = pybind11;
    // what n_threads = 0 means here outside a job
    m.def("set_default_threads", [](int n) { default_threads() = n; }, py::arg("n"));
    m.def("default_threads", []() { return default_threads().load(); });
    // a job's cap (0: one per core) and the priority its workers take (0, 1, 2)
    m.def("set_job_limits", [](int threads, int level) {
              job_limits().threads = threads;
              job_limits().level = level;
          }, py::arg("threads"), py::arg("level"));
    m.def("job_limits", []() {
        return py::make_tuple(job_limits().threads.load(), job_limits().level.load());
    });
    // whether the calling thread works for a job
    m.def("set_in_job", [](bool on) { in_job() = on; }, py::arg("on"));
    m.def("in_job", []() { return in_job(); });
    // each of n workers' priority, as `parallel_ranges` starts them from here
    m.def("worker_priorities", [](int n) {
        std::vector<int> seen(std::max(n, 1), 0);
        {
            py::gil_scoped_release release;
            parallel_ranges(n, n, [&](long long b, long long e, int) {
                for (long long i = b; i < e; ++i) seen[i] = this_thread_priority();
            });
        }
        return seen;
    }, py::arg("n"));
}

}  // namespace smappy
