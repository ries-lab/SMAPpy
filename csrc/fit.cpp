// Python bindings for the maximum-likelihood single-molecule fitter.
//
// One entry point per PSF model; each takes a stack of ROIs (n, sz, sz)
// float32, C-contiguous, and returns (theta, crlb, logl, iterations).
// ROIs are fitted independently, so the stack is simply split over threads.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "cutoff.hpp"
#include "detect.hpp"
#include "filters.hpp"
#include "lm.hpp"
#include "maxima.hpp"
#include "parallel_bindings.hpp"
#include "photons.hpp"
#include "global.hpp"
#include "models.hpp"

namespace py = pybind11;
using smappy::lm_fit;

namespace {

using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;

struct Output {
    Array theta, crlb, logl;
    py::array_t<int> iterations;
};

// Check the ROI stack and return (n, sz).
std::pair<py::ssize_t, int> check_rois(const Array& rois) {
    if (rois.ndim() != 3)
        throw std::invalid_argument("rois must have shape (n, roisize, roisize)");
    if (rois.shape(1) != rois.shape(2))
        throw std::invalid_argument("ROIs must be square");
    return {rois.shape(0), static_cast<int>(rois.shape(1))};
}

// The read-noise variance per pixel of every ROI (`lm.hpp`), or None: the
// array must have the ROIs' own shape.  Kept alive by the caller's frame.
Array variance_of(const py::object& variance, const Array& rois) {
    if (variance.is_none()) return Array();
    Array var = variance.cast<Array>();
    if (var.ndim() != rois.ndim())
        throw std::invalid_argument("variance must have the ROIs' shape");
    for (py::ssize_t k = 0; k < rois.ndim(); ++k)
        if (var.shape(k) != rois.shape(k))
            throw std::invalid_argument("variance must have the ROIs' shape");
    return var;
}

struct NoSetup {
    template <class Model>
    void operator()(Model&, py::ssize_t) const {}
};

// ``setup(model, i)`` prepares the thread's copy of the model for ROI i (a
// field-dependent spline's nodes and weights); by default nothing.
template <class Model, class Setup = NoSetup>
Output run(const Model& model, const Array& rois, int iterations, int n_threads,
           Setup setup = Setup(), const py::object& variance = py::none()) {
    constexpr int NV = Model::NV;
    // (structured bindings cannot be captured by a lambda in C++17)
    const auto dims = check_rois(rois);
    const py::ssize_t n = dims.first;
    const int sz = dims.second;

    Output out{Array({n, py::ssize_t(NV)}), Array({n, py::ssize_t(NV)}),
               Array(n), py::array_t<int>(n)};

    const float* data = rois.data();
    const Array var_array = variance_of(variance, rois);
    // (a default-made array is an empty one, not a null handle)
    const float* var = variance.is_none() ? nullptr : var_array.data();
    float* theta = out.theta.mutable_data();
    float* crlb = out.crlb.mutable_data();
    float* logl = out.logl.mutable_data();
    int* iters = out.iterations.mutable_data();

    n_threads = smappy::resolve_threads(n_threads, std::max<py::ssize_t>(n, 1));

    auto worker = [&](py::ssize_t begin, py::ssize_t end) {
        // each fit is independent: no shared state, no synchronisation
        Model local = model;  // per-thread copy (the spline keeps scratch space)
        for (py::ssize_t i = begin; i < end; ++i) {
            setup(local, i);
            if (var)
                lm_fit<Model, true>(local, data + i * sz * sz, sz, iterations,
                                    theta + i * NV, crlb + i * NV, logl + i, iters + i,
                                    var + i * sz * sz);
            else
                lm_fit(local, data + i * sz * sz, sz, iterations, theta + i * NV,
                       crlb + i * NV, logl + i, iters + i);
        }
    };

    {
        py::gil_scoped_release release;
        if (n_threads == 1) {
            worker(0, n);
        } else {
            std::vector<std::thread> pool;
            const py::ssize_t step = (n + n_threads - 1) / n_threads;
            const int level = smappy::job_level();    // a job's priority, read on this thread
            for (int t = 0; t < n_threads; ++t) {
                const py::ssize_t begin = t * step;
                const py::ssize_t end = std::min(begin + step, n);
                if (begin < end)
                    pool.emplace_back([&worker, begin, end, level]() {
                        smappy::lower_this_thread(level);
                        worker(begin, end);
                    });
            }
            for (auto& th : pool) th.join();
        }
    }
    return out;
}

py::tuple as_tuple(Output&& o) {
    return py::make_tuple(std::move(o.theta), std::move(o.crlb),
                          std::move(o.logl), std::move(o.iterations));
}

py::tuple fit_gauss_free(const Array& rois, float sigma, int iterations,
                         int n_threads, const py::object& variance) {
    return as_tuple(run(smappy::GaussFree(sigma), rois, iterations, n_threads,
                        NoSetup(), variance));
}

py::tuple fit_gauss_xy(const Array& rois, float sigma, int iterations,
                       int n_threads, const py::object& variance) {
    return as_tuple(run(smappy::GaussXY(sigma), rois, iterations, n_threads,
                        NoSetup(), variance));
}

py::tuple fit_cspline(const Array& rois, const Array& coeff, float z_start,
                      int iterations, int n_threads, const py::object& variance) {
    if (coeff.ndim() != 4 || coeff.shape(0) != 64)
        throw std::invalid_argument(
            "spline coefficients must have shape (64, nz, ny, nx)");
    const int nz = static_cast<int>(coeff.shape(1));
    const int ny = static_cast<int>(coeff.shape(2));
    const int nx = static_cast<int>(coeff.shape(3));
    smappy::CSpline model(coeff.data(), nx, ny, nz, z_start);
    return as_tuple(run(model, rois, iterations, n_threads, NoSetup(), variance));
}

// A field-dependent spline: coeff (G, 64, nz, ny, nx), the splines of G field
// positions; nodes (n, 4) int32 and weights (n, 4) per ROI, the nodes blended
// for it and their weights (`smappy.field_splines.bilinear`).
py::tuple fit_cspline_field(const Array& rois, const Array& coeff,
                            const py::array_t<int, py::array::c_style | py::array::forcecast>& nodes,
                            const Array& weights, float z_start, int iterations, int n_threads,
                            const py::object& variance) {
    if (coeff.ndim() != 5 || coeff.shape(1) != 64)
        throw std::invalid_argument(
            "field spline coefficients must have shape (G, 64, nz, ny, nx)");
    const auto n = check_rois(rois).first;
    if (nodes.ndim() != 2 || nodes.shape(0) != n || nodes.shape(1) != 4 ||
        weights.ndim() != 2 || weights.shape(0) != n || weights.shape(1) != 4)
        throw std::invalid_argument("nodes and weights must have shape (n, 4), one row per ROI");
    const int G = static_cast<int>(coeff.shape(0));
    const int* nd = nodes.data();
    for (py::ssize_t i = 0; i < 4 * n; ++i)
        if (nd[i] < 0 || nd[i] >= G)
            throw std::invalid_argument("a node index is outside the spline grid");
    const int nz = static_cast<int>(coeff.shape(2));
    const int ny = static_cast<int>(coeff.shape(3));
    const int nx = static_cast<int>(coeff.shape(4));
    smappy::CSplineField model(coeff.data(), nx, ny, nz, z_start);
    const float* w = weights.data();
    auto setup = [nd, w](smappy::CSplineField& m, py::ssize_t i) { m.use(nd + 4 * i, w + 4 * i); };
    return as_tuple(run(model, rois, iterations, n_threads, setup, variance));
}

// Global (multi-channel) fits.  One emitter, one ROI per channel, with the
// parameters the caller marks shared fitted once for all channels.
//
// rois   (n, C, sz, sz)  the same emitter in every channel
// link   (n, 2, C, P)    per fit: the offset, then the factor, of each of the
//                        model's P parameters in each channel
// shared (P,)            which of them are fitted once for all
//
// Returns theta and crlb with NV = sum over the P parameters of (1 if shared
// else C) columns, laid out in parameter order with a free parameter's C
// values contiguous.
using IntArray = py::array_t<int, py::array::c_style | py::array::forcecast>;

struct GlobalDims {
    py::ssize_t n;
    int channels, sz;
};

// Check the paired ROI stack.  Cheap and idempotent, so a caller that needs
// the channel count before it can build its models may ask twice.
GlobalDims check_global_rois(const Array& rois) {
    if (rois.ndim() != 4 || rois.shape(2) != rois.shape(3))
        throw std::invalid_argument("rois must have shape (n, channels, sz, sz), square");
    const int channels = static_cast<int>(rois.shape(1));
    if (channels < 1 || channels > smappy::MAX_CHANNELS)
        throw std::invalid_argument("between one and four channels");
    return {rois.shape(0), channels, static_cast<int>(rois.shape(2))};
}

// One fit's read-noise planes per channel and its data without them (`light`,
// what the starts read), for a global fit with a variance map.  Kept per
// thread, filled per ROI.
struct NoisePlanes {
    std::vector<const float*> var, light;
    std::vector<float> buffer;
    NoisePlanes(int channels, int sz)
        : var(channels), light(channels), buffer(std::size_t(channels) * sz * sz) {}
    void fill(const float* data, const float* variance, long long i, int channels, int sz) {
        for (int c = 0; c < channels; ++c) {
            const std::size_t at = (std::size_t(i) * channels + c) * sz * sz;
            var[c] = variance + at;
            float* mine = buffer.data() + std::size_t(c) * sz * sz;
            for (int k = 0; k < sz * sz; ++k) mine[k] = data[at + k] - variance[at + k];
            light[c] = mine;
        }
    }
};

// The body every global fit shares: validate the link, plan the layout of the
// global vector and drive the per-ROI loop.  `models` holds one PSF per
// channel and is copied per thread, as in `run` -- the spline keeps scratch.
// ``setup(models, i)`` prepares the thread's copies for ROI i (each channel's
// field nodes and weights); by default nothing.
struct NoGlobalSetup {
    template <class Model>
    void operator()(std::vector<Model>&, long long) const {}
};

template <class Model, class Setup = NoGlobalSetup>
Output run_global(const std::vector<Model>& models, const Array& rois,
                  const Array& link, const IntArray& shared, int iterations,
                  int n_threads, const py::object& variance = py::none(),
                  Setup setup = Setup()) {
    constexpr int P = Model::NV;
    const GlobalDims dims = check_global_rois(rois);
    const py::ssize_t n = dims.n;
    const int channels = dims.channels, sz = dims.sz;

    if (static_cast<int>(models.size()) != channels)
        throw std::invalid_argument("one PSF model per channel");
    if (link.ndim() != 4 || link.shape(0) != n || link.shape(1) != 2 ||
        link.shape(2) != channels || link.shape(3) != P)
        throw std::invalid_argument("link must have shape (n, 2, channels, " +
                                    std::to_string(P) + ")");
    if (shared.ndim() != 1 || shared.shape(0) != P)
        throw std::invalid_argument("shared must have " + std::to_string(P) +
                                    " flags");

    smappy::Link plan{};
    plan.shared = shared.data();
    plan.n_channels = channels;
    plan.plan(P);
    const int nv = plan.nv;

    Output out{Array({n, py::ssize_t(nv)}), Array({n, py::ssize_t(nv)}),
               Array(n), py::array_t<int>(n)};

    const float* data = rois.data();
    const Array var_array = variance_of(variance, rois);
    const float* var = variance.is_none() ? nullptr : var_array.data();
    const float* links = link.data();
    float* theta = out.theta.mutable_data();
    float* crlb = out.crlb.mutable_data();
    float* logl = out.logl.mutable_data();
    int* iters = out.iterations.mutable_data();

    {
        py::gil_scoped_release release;
        smappy::parallel_ranges(n, n_threads, [&](long long begin, long long end, int) {
            std::vector<Model> local(models);   // the spline keeps scratch
            std::vector<const float*> planes(channels);
            NoisePlanes noise(var ? channels : 0, sz);
            smappy::Link mine = plan;
            for (long long i = begin; i < end; ++i) {
                setup(local, i);
                for (int c = 0; c < channels; ++c)
                    planes[c] = data + ((i * channels + c) * sz) * sz;
                mine.offset = links + i * 2 * channels * P;
                mine.factor = mine.offset + channels * P;
                if (var) {
                    noise.fill(data, var, i, channels, sz);
                    smappy::global_fit<Model, true>(
                        local.data(), planes.data(), sz, mine, iterations, theta + i * nv,
                        crlb + i * nv, logl + i, iters + i, noise.var.data(), noise.light.data());
                } else {
                    smappy::global_fit(local.data(), planes.data(), sz, mine, iterations,
                                       theta + i * nv, crlb + i * nv, logl + i, iters + i);
                }
            }
        });
    }
    return out;
}

// A cubic-spline PSF per channel; `coeff` is (C, 64, nz, ny, nx), one plane
// per channel, and every channel's spline must be on the same z grid -- which
// is why z needs no offset in the link.
py::tuple fit_cspline_global(const Array& rois, const Array& coeff, const Array& link,
                             const IntArray& shared, float z_start, int iterations,
                             int n_threads, const py::object& variance) {
    const int channels = check_global_rois(rois).channels;
    if (coeff.ndim() != 5 || coeff.shape(0) != channels || coeff.shape(1) != 64)
        throw std::invalid_argument(
            "spline coefficients must have shape (channels, 64, nz, ny, nx)");

    const int nz = static_cast<int>(coeff.shape(2));
    const int ny = static_cast<int>(coeff.shape(3));
    const int nx = static_cast<int>(coeff.shape(4));
    const py::ssize_t plane = py::ssize_t(64) * nz * ny * nx;

    std::vector<smappy::CSpline> models;
    models.reserve(channels);
    for (int c = 0; c < channels; ++c)
        models.emplace_back(coeff.data() + c * plane, nx, ny, nz, z_start);
    return as_tuple(run_global(models, rois, link, shared, iterations, n_threads, variance));
}

// A field-dependent spline per channel (`fit_cspline_field`'s, `fit_cspline_global`'s
// link): coeff (G, 64, nz, ny, nx) every channel's nodes one after another,
// nodes and weights (n, C, 4) per fit and channel, the nodes indices into all G
// -- so the channels may have grids of their own, each over its own part of the
// chip; a channel with one spline is a grid of one node at weight 1.
py::tuple fit_cspline_field_global(const Array& rois, const Array& coeff, const IntArray& nodes,
                                   const Array& weights, const Array& link,
                                   const IntArray& shared, float z_start, int iterations,
                                   int n_threads, const py::object& variance) {
    const GlobalDims dims = check_global_rois(rois);
    const int channels = dims.channels;
    if (coeff.ndim() != 5 || coeff.shape(1) != 64)
        throw std::invalid_argument(
            "field spline coefficients must have shape (G, 64, nz, ny, nx)");
    if (nodes.ndim() != 3 || nodes.shape(0) != dims.n || nodes.shape(1) != channels ||
        nodes.shape(2) != 4 || weights.ndim() != 3 || weights.shape(0) != dims.n ||
        weights.shape(1) != channels || weights.shape(2) != 4)
        throw std::invalid_argument(
            "nodes and weights must have shape (n, channels, 4), one row per fit and channel");
    const int G = static_cast<int>(coeff.shape(0));
    const int* nd = nodes.data();
    for (py::ssize_t i = 0; i < 4 * channels * dims.n; ++i)
        if (nd[i] < 0 || nd[i] >= G)
            throw std::invalid_argument("a node index is outside the spline grids");
    const int nz = static_cast<int>(coeff.shape(2));
    const int ny = static_cast<int>(coeff.shape(3));
    const int nx = static_cast<int>(coeff.shape(4));
    std::vector<smappy::CSplineField> models;
    models.reserve(channels);
    for (int c = 0; c < channels; ++c)
        models.emplace_back(coeff.data(), nx, ny, nz, z_start);
    const float* w = weights.data();
    auto setup = [nd, w, channels](std::vector<smappy::CSplineField>& m, long long i) {
        for (int c = 0; c < channels; ++c)
            m[c].use(nd + (i * channels + c) * 4, w + (i * channels + c) * 4);
    };
    return as_tuple(run_global(models, rois, link, shared, iterations, n_threads, variance, setup));
}

// The 4Pi start.  For a fixed z the IAB model is linear in N, N cos(phase)
// and N sin(phase), so a weighted linear least squares over every pixel of
// every channel gives the phase directly -- over the whole circle, with no
// grid of phase starts -- and N with it; its residual says which z planes are
// worth starting from.  The emitter is put at the ROI's centre, where the
// spline needs no interpolation (`CSpline4Pi::at_node`), and each channel's
// background at its border mean; both are only starts.  SMAP started from a
// phase grid of [0, 1/3, 2/3] pi -- a third of the circle -- and uiPSF v1
// from {0, pi} x {-150, +150} nm; this costs nz/step 3x3 solves per ROI.
struct Start4Pi {
    float z, phase, n, residual;
};

int phasor_starts(const std::vector<smappy::CSpline4Pi>& models,
                  const float* const* data, int sz, int step, int wanted,
                  Start4Pi* found) {
    const int C = static_cast<int>(models.size());
    const int nz = models[0].nz;
    float bg[smappy::MAX_CHANNELS];
    for (int c = 0; c < C; ++c) bg[c] = smappy::border_background(data[c], sz);

    std::vector<Start4Pi> planes;
    for (int iz = 0; iz < nz; iz += step) {
        double M[3][3] = {{0}}, r[3] = {0}, dd = 0.0;
        float iab[3];
        for (int c = 0; c < C; ++c)
            for (int iy = 0; iy < sz; ++iy)
                for (int ix = 0; ix < sz; ++ix) {
                    const float d = data[c][iy * sz + ix];
                    const double w = 1.0 / std::max(d, 1.0f);   // Poisson weights
                    const double y = d - bg[c];
                    models[c].at_node(ix, iy, iz, sz, iab);
                    for (int j = 0; j < 3; ++j) {
                        r[j] += w * iab[j] * y;
                        for (int k = j; k < 3; ++k) M[j][k] += w * iab[j] * iab[k];
                    }
                    dd += w * y * y;
                }
        M[1][0] = M[0][1]; M[2][0] = M[0][2]; M[2][1] = M[1][2];
        // Cramer's rule: three unknowns
        const double det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                         - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                         + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
        if (!(std::fabs(det) > 0.0)) continue;
        double sol[3];
        for (int j = 0; j < 3; ++j) {
            double A[3][3];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) A[a][b] = (b == j) ? r[a] : M[a][b];
            sol[j] = (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
                    - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
                    + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])) / det;
        }
        if (!(sol[0] > 0.0)) continue;     // no light at this plane
        const double residual = dd - (sol[0] * r[0] + sol[1] * r[1] + sol[2] * r[2]);
        planes.push_back({static_cast<float>(iz),
                          static_cast<float>(std::atan2(sol[2], sol[1])),
                          static_cast<float>(sol[0]), static_cast<float>(residual)});
    }

    // the planes that are local minima of the residual, best first: two
    // starts on one valley would be one start twice
    std::vector<Start4Pi> minima;
    for (size_t i = 0; i < planes.size(); ++i) {
        const bool left = i == 0 || planes[i].residual <= planes[i - 1].residual;
        const bool right = i + 1 == planes.size() || planes[i].residual <= planes[i + 1].residual;
        if (left && right) minima.push_back(planes[i]);
    }
    std::sort(minima.begin(), minima.end(),
              [](const Start4Pi& a, const Start4Pi& b) { return a.residual < b.residual; });
    const int n = std::min<int>(wanted, static_cast<int>(minima.size()));
    for (int i = 0; i < n; ++i) found[i] = minima[i];
    return n;
}

// 4Pi: one emitter in every phase channel, fitted with the IAB model.
//
// rois   (n, C, sz, sz)
// coeff  (C, nz, ny, nx, 3, 64)   each channel's I, A and B splines, voxel by
//                                 voxel (`FourPiCalibration.fit_coeff`)
// link   (n, 2, C, 6)             as for `fit_cspline_global`, over
//                                 (x, y, N, bg, z, phase)
// shared (6,)
//
// Each ROI is fitted from the `n_starts` best z planes of the phasor start,
// each with `phase_starts` phases spread over the circle from the phasor's
// (one is enough when the phasor is right; more are a check), and the fit
// with the highest likelihood is kept.  Returns theta, crlb, logl, iterations
// as the other global fits, iterations summed over the starts.
py::tuple fit_cspline4pi_global(const Array& rois, const Array& coeff, const Array& link,
                                const IntArray& shared, int n_starts, int phase_starts,
                                int z_step, int iterations, int n_threads,
                                const py::object& variance) {
    using smappy::CSpline4Pi;
    constexpr int P = CSpline4Pi::NV;
    const GlobalDims dims = check_global_rois(rois);
    const py::ssize_t n = dims.n;
    const int channels = dims.channels, sz = dims.sz;
    if (coeff.ndim() != 6 || coeff.shape(0) != channels || coeff.shape(4) != 3 ||
        coeff.shape(5) != 64)
        throw std::invalid_argument(
            "4Pi spline coefficients must have shape (channels, nz, ny, nx, 3, 64)");
    if (link.ndim() != 4 || link.shape(0) != n || link.shape(1) != 2 ||
        link.shape(2) != channels || link.shape(3) != P)
        throw std::invalid_argument("link must have shape (n, 2, channels, 6)");
    if (shared.ndim() != 1 || shared.shape(0) != P)
        throw std::invalid_argument("shared must have 6 flags");
    n_starts = std::max(n_starts, 1);
    phase_starts = std::max(phase_starts, 1);
    z_step = std::max(z_step, 1);

    const int nz = static_cast<int>(coeff.shape(1));
    const int ny = static_cast<int>(coeff.shape(2));
    const int nx = static_cast<int>(coeff.shape(3));
    const py::ssize_t plane = py::ssize_t(3) * 64 * nz * ny * nx;
    std::vector<CSpline4Pi> models;
    for (int c = 0; c < channels; ++c)
        models.emplace_back(coeff.data() + c * plane, nx, ny, nz, nz / 2.0f);

    smappy::Link plan{};
    plan.shared = shared.data();
    plan.n_channels = channels;
    plan.plan(P);
    const int nv = plan.nv;

    Output out{Array({n, py::ssize_t(nv)}), Array({n, py::ssize_t(nv)}),
               Array(n), py::array_t<int>(n)};
    const float* data = rois.data();
    const Array var_array = variance_of(variance, rois);
    const float* var = variance.is_none() ? nullptr : var_array.data();
    const float* links = link.data();
    float* theta = out.theta.mutable_data();
    float* crlb = out.crlb.mutable_data();
    float* logl = out.logl.mutable_data();
    int* iters = out.iterations.mutable_data();
    const float nan = std::numeric_limits<float>::quiet_NaN();

    {
        py::gil_scoped_release release;
        smappy::parallel_ranges(n, n_threads, [&](long long begin, long long end, int) {
            std::vector<CSpline4Pi> local(models);
            std::vector<const float*> planes(channels);
            std::vector<Start4Pi> starts(n_starts);
            std::vector<float> g(nv), e(nv);
            NoisePlanes noise(var ? channels : 0, sz);
            smappy::Link mine = plan;
            for (long long i = begin; i < end; ++i) {
                for (int c = 0; c < channels; ++c)
                    planes[c] = data + ((i * channels + c) * sz) * sz;
                mine.offset = links + i * 2 * channels * P;
                mine.factor = mine.offset + channels * P;
                if (var) noise.fill(data, var, i, channels, sz);
                // the starts read the light alone, without the variance
                const float* const* seen = var ? noise.light.data() : planes.data();

                float* best = theta + i * nv;
                float* best_crlb = crlb + i * nv;
                float best_logl = -std::numeric_limits<float>::infinity();
                int total = 0;
                for (int k = 0; k < nv; ++k) best[k] = best_crlb[k] = nan;
                logl[i] = nan;

                const int found = phasor_starts(local, seen, sz, z_step,
                                                n_starts, starts.data());
                for (int s = 0; s < found; ++s)
                    for (int q = 0; q < phase_starts; ++q) {
                        for (auto& m : local) {
                            m.z_start = starts[s].z;
                            m.phase_start = starts[s].phase + 2.0f * smappy::PI_F * q / phase_starts;
                            m.n_start = starts[s].n;
                        }
                        float ll;
                        int used;
                        if (var)
                            smappy::global_fit<CSpline4Pi, true>(
                                local.data(), planes.data(), sz, mine, iterations, g.data(),
                                e.data(), &ll, &used, noise.var.data(), noise.light.data());
                        else
                            smappy::global_fit(local.data(), planes.data(), sz, mine,
                                               iterations, g.data(), e.data(), &ll, &used);
                        total += used;
                        if (ll > best_logl) {
                            best_logl = ll;
                            std::copy(g.begin(), g.end(), best);
                            std::copy(e.begin(), e.end(), best_crlb);
                            logl[i] = ll;
                        }
                    }
                iters[i] = total;
            }
        });
    }
    return as_tuple(std::move(out));
}

// The same, with a free-width Gaussian in place of the spline: the 2D
// two-colour fit.  `GaussFree`'s fifth parameter is sigma rather than z, so
// the link keeps its shape and `smappy.dualfit` builds it unchanged -- x and y
// carry the registration, the photon number carries the splitter's ratio, and
// sigma needs no link, being free per channel in a ratiometric experiment
// where the two halves see different wavelengths.  `sigma` is each channel's
// starting width, which for the same reason is per channel too.
py::tuple fit_gauss_global(const Array& rois, const Array& sigma, const Array& link,
                           const IntArray& shared, int iterations, int n_threads,
                           const py::object& variance) {
    const int channels = check_global_rois(rois).channels;
    if (sigma.ndim() != 1 || sigma.shape(0) != channels)
        throw std::invalid_argument("sigma must have one starting width per channel");

    std::vector<smappy::GaussFree> models;
    models.reserve(channels);
    for (int c = 0; c < channels; ++c)
        models.emplace_back(sigma.data()[c]);
    return as_tuple(run_global(models, rois, link, shared, iterations, n_threads, variance));
}

// Difference-of-Gaussians / Gaussian filtering of a block of images, float32
// or raw uint16 counts (T), into float32.
template <class T>
void filter_typed(const T* in, float* dst, py::ssize_t n, int ny, int nx, float sigma,
                  float sigma_wide, int radius, bool separable, int n_threads) {
    const bool dog = sigma_wide > 0.0f;
    const std::vector<float> kn = smappy::gauss_kernel(sigma, radius);
    const std::vector<float> kw =
        dog ? smappy::gauss_kernel(sigma_wide, radius) : kn;

    std::vector<float> k2d;
    if (!separable) k2d = smappy::dog_kernel_2d(sigma, sigma_wide, radius);

    py::gil_scoped_release release;
    smappy::parallel_ranges(n, n_threads, [&](long long begin, long long end, int) {
        // scratch space is per thread, so the passes never share memory
        std::vector<float> tmp(static_cast<size_t>(ny) * nx * (dog ? 2 : 1));
        for (long long f = begin; f < end; ++f) {
            const T* src = in + f * ny * nx;
            float* d = dst + f * ny * nx;
            if (!separable)
                smappy::dog2d_frame(src, d, ny, nx, k2d.data(), radius);
            else if (dog)
                smappy::dog_frame(src, d, ny, nx, kn.data(), kw.data(),
                                   radius, tmp.data());
            else
                smappy::gauss_frame(src, d, ny, nx, kn.data(), radius,
                                     tmp.data());
        }
    });
}

Array filter_images(const py::array& images, float sigma, float sigma_wide,
                    int radius, bool separable, int n_threads) {
    if (images.ndim() != 3)
        throw std::invalid_argument("images must have shape (n, ny, nx)");
    const py::ssize_t n = images.shape(0);
    const int ny = static_cast<int>(images.shape(1));
    const int nx = static_cast<int>(images.shape(2));
    Array out({n, py::ssize_t(ny), py::ssize_t(nx)});
    float* dst = out.mutable_data();
    // raw counts read as they are, without a float32 copy of the block first
    if (py::isinstance<py::array_t<uint16_t>>(images) &&
        (images.flags() & py::array::c_style)) {
        filter_typed(static_cast<const uint16_t*>(images.data()), dst, n, ny, nx, sigma,
                     sigma_wide, radius, separable, n_threads);
        return out;
    }
    const Array data = Array::ensure(images);
    filter_typed(data.data(), dst, n, ny, nx, sigma, sigma_wide, radius, separable, n_threads);
    return out;
}

// Strict local maxima of a block of images (n, ny, nx).
// Returns (frame, y, x, value) arrays.  `threshold` pre-filters pixels; pass
// -inf to get every maximum (needed by the dynamic cutoff, which derives its
// threshold from the distribution of all maxima).
py::tuple find_maxima(const Array& images, float threshold, int n_threads) {
    if (images.ndim() != 3)
        throw std::invalid_argument("images must have shape (n, ny, nx)");
    const py::ssize_t n = images.shape(0);
    const int ny = static_cast<int>(images.shape(1));
    const int nx = static_cast<int>(images.shape(2));
    const float* data = images.data();

    const int threads = smappy::resolve_threads(n_threads, n);
    std::vector<std::vector<smappy::Maximum>> per_thread(threads);
    {
        py::gil_scoped_release release;
        smappy::parallel_ranges(n, threads, [&](long long begin, long long end, int t) {
            auto& found = per_thread[t];
            found.reserve(static_cast<size_t>(end - begin) * 64);
            for (long long f = begin; f < end; ++f)
                smappy::find_maxima_frame(data + f * ny * nx, ny, nx,
                                           static_cast<int>(f), threshold, found);
        });
    }

    // concatenating in thread order keeps the maxima sorted by frame, which the
    // per-frame cutoff relies on
    size_t total = 0;
    for (const auto& v : per_thread) total += v.size();
    std::vector<smappy::Maximum> found;
    found.reserve(total);
    for (auto& v : per_thread)
        found.insert(found.end(), v.begin(), v.end());

    const py::ssize_t count = static_cast<py::ssize_t>(found.size());
    py::array_t<int32_t> frame(count), y(count), x(count);
    py::array_t<float> value(count);
    int32_t* pf = frame.mutable_data();
    int32_t* py_ = y.mutable_data();
    int32_t* px = x.mutable_data();
    float* pv = value.mutable_data();
    for (py::ssize_t i = 0; i < count; ++i) {
        pf[i] = found[i].frame;
        py_[i] = found[i].y;
        px[i] = found[i].x;
        pv[i] = found[i].value;
    }
    return py::make_tuple(std::move(frame), std::move(y), std::move(x),
                          std::move(value));
}

// (frame, y, x, value) arrays of a list of maxima.
static py::tuple maxima_arrays(const std::vector<smappy::Maximum>& found) {
    const py::ssize_t count = static_cast<py::ssize_t>(found.size());
    py::array_t<int32_t> frame(count), y(count), x(count);
    py::array_t<float> value(count);
    int32_t* pf = frame.mutable_data();
    int32_t* py_ = y.mutable_data();
    int32_t* px = x.mutable_data();
    float* pv = value.mutable_data();
    for (py::ssize_t i = 0; i < count; ++i) {
        pf[i] = found[i].frame;
        py_[i] = found[i].y;
        px[i] = found[i].x;
        pv[i] = found[i].value;
    }
    return py::make_tuple(std::move(frame), std::move(y), std::move(x), std::move(value));
}

// Candidates of a filtered block (n, ny, nx) in one call (`detect.hpp`): frames
// over threads, each with its own scratch.  Returns (candidates, cutoffs,
// deferred): the candidates and the deferred halves' maxima as (frame, y, x,
// value), sorted by frame, and the cutoffs (n, halves).
py::tuple detect_candidates(const Array& images, bool dynamic, float threshold,
                            double factor, int split_axis, int split_position,
                            long long min_count, int n_threads) {
    if (images.ndim() != 3)
        throw std::invalid_argument("images must have shape (n, ny, nx)");
    const py::ssize_t n = images.shape(0);
    const int ny = static_cast<int>(images.shape(1));
    const int nx = static_cast<int>(images.shape(2));
    const float* data = images.data();
    const smappy::DetectParams p{dynamic, threshold, factor, split_axis, split_position, min_count};
    const int halves = split_axis < 0 ? 1 : 2;
    py::array_t<float> cutoffs({n, py::ssize_t(halves)});
    float* c = cutoffs.mutable_data();

    const int threads = smappy::resolve_threads(n_threads, n);
    std::vector<std::vector<smappy::Maximum>> kept(threads), deferred(threads);
    {
        py::gil_scoped_release release;
        smappy::parallel_ranges(n, threads, [&](long long begin, long long end, int t) {
            smappy::FrameScratch scratch;
            scratch.maxima.reserve(4096);
            scratch.values.reserve(4096);
            for (long long f = begin; f < end; ++f)
                smappy::detect_frame(data + f * ny * nx, ny, nx, static_cast<int>(f), p,
                                     scratch, kept[t], deferred[t], c + f * halves);
        });
    }
    // thread order is frame order
    auto joined = [](std::vector<std::vector<smappy::Maximum>>& parts) {
        std::vector<smappy::Maximum> all;
        size_t total = 0;
        for (const auto& v : parts) total += v.size();
        all.reserve(total);
        for (auto& v : parts) all.insert(all.end(), v.begin(), v.end());
        return all;
    };
    return py::make_tuple(maxima_arrays(joined(kept)), std::move(cutoffs),
                          maxima_arrays(joined(deferred)));
}

py::array_t<float> segment_cutoffs(
        const py::array_t<float, py::array::c_style | py::array::forcecast>& values,
        const py::array_t<int64_t, py::array::c_style | py::array::forcecast>& starts,
        double factor, long long min_count, int n_threads) {
    if (values.ndim() != 1 || starts.ndim() != 1 || starts.shape(0) < 1)
        throw std::invalid_argument("values and starts must be 1-D, starts non-empty");
    const long long segments = starts.shape(0) - 1;
    const int64_t* s = starts.data();
    for (long long i = 0; i < segments; ++i)
        if (s[i] < 0 || s[i] > s[i + 1] || s[i + 1] > values.shape(0))
            throw std::invalid_argument("starts must ascend within values");
    py::array_t<float> out(segments);
    float* o = out.mutable_data();
    const float* v = values.data();
    {
        py::gil_scoped_release release;
        smappy::parallel_ranges(segments, smappy::resolve_threads(n_threads, segments),
                                [&](long long begin, long long end, int) {
            smappy::segment_cutoffs(v, s, begin, end, factor, min_count, o);
        });
    }
    return out;
}

// Raw counts (n, ..., ny, nx) of any integer or float type into float32 photons:
// ((raw - offset) * gain) / excess, `offset` one value or one per pixel of the trailing
// dimensions (a noise map's, `scmos.FitNoise`).  Frames are split over threads.
template <class T>
void photons_typed(const py::array& frames, float* out, const float* offset, std::size_t period,
                   float gain, float excess, int n_threads) {
    const T* raw = static_cast<const T*>(frames.data());
    const std::size_t total = static_cast<std::size_t>(frames.size());
    // chunks of whole periods; one offset for all is chunked by rows of 4096 pixels
    const std::size_t unit = period > 1 ? period : 4096;
    const long long units = static_cast<long long>((total + unit - 1) / unit);
    py::gil_scoped_release release;
    smappy::parallel_ranges(units, n_threads, [&](long long begin, long long end, int) {
        const std::size_t a = static_cast<std::size_t>(begin) * unit;
        const std::size_t b = std::min(total, static_cast<std::size_t>(end) * unit);
        smappy::photons_range(raw, out, a, b, offset, period, gain, excess);
    });
}

// Square boxes of side `size` cut from a block of frames (n, ny, nx) at
// (frame index, top-left corner) per box, into float32 -- and with `convert`
// from raw counts into photons as `to_photons` converts them, the same
// arithmetic per pixel, so the same photons as converting the frames whole.
// numpy's fancy indexing was 2 ms a 2048 x 2048 frame of 1920 boxes, on one
// core.  The caller checks that every box lies inside its frame.
template <class T>
void cut_typed(const T* frames, py::ssize_t ny, py::ssize_t nx, const int64_t* index,
               const int32_t* top, const int32_t* left, py::ssize_t boxes, int size,
               bool convert, float offset, float gain, float excess, float* out, int n_threads) {
    py::gil_scoped_release release;
    smappy::parallel_ranges(boxes, smappy::resolve_threads(n_threads, boxes / 64 + 1),
                            [&](long long begin, long long end, int) {
        for (long long b = begin; b < end; ++b) {
            const T* src = frames + (index[b] * ny + top[b]) * nx + left[b];
            float* dst = out + b * size * size;
            for (int r = 0; r < size; ++r) {
                const T* row = src + r * nx;
                float* d = dst + r * size;
                if (convert)
                    smappy::photons_range(row, d, 0, static_cast<std::size_t>(size), &offset, 1, gain,
                                          excess);
                else
                    for (int c = 0; c < size; ++c) d[c] = static_cast<float>(row[c]);
            }
        }
    });
}

py::array_t<float> cut_boxes(const py::array& frames, const py::array_t<int64_t>& index,
                             const py::array_t<int32_t>& top, const py::array_t<int32_t>& left,
                             int size, bool convert, float offset, float gain, float excess,
                             int n_threads) {
    if (frames.ndim() != 3 || !(frames.flags() & py::array::c_style))
        throw std::invalid_argument("frames must be a C-contiguous block (n, ny, nx)");
    const py::ssize_t boxes = index.size();
    if (top.size() != boxes || left.size() != boxes)
        throw std::invalid_argument("index, top and left must have one entry per box");
    py::array_t<float> out({boxes, py::ssize_t(size), py::ssize_t(size)});
    const py::ssize_t ny = frames.shape(1), nx = frames.shape(2);
    const auto dtype = frames.dtype();
    if (dtype.kind() == 'u' && dtype.itemsize() == 2)
        cut_typed(static_cast<const uint16_t*>(frames.data()), ny, nx, index.data(), top.data(),
                  left.data(), boxes, size, convert, offset, gain, excess, out.mutable_data(), n_threads);
    else if (dtype.kind() == 'f' && dtype.itemsize() == 4)
        cut_typed(static_cast<const float*>(frames.data()), ny, nx, index.data(), top.data(),
                  left.data(), boxes, size, convert, offset, gain, excess, out.mutable_data(), n_threads);
    else
        throw std::invalid_argument("cut_boxes reads uint16 or float32 frames");
    return out;
}

py::array_t<float> to_photons(const py::array& frames, const Array& offset, float gain,
                              float excess, int n_threads) {
    if (!(frames.flags() & py::array::c_style))
        throw std::invalid_argument("frames must be C-contiguous");
    const std::size_t period = static_cast<std::size_t>(offset.size());
    if (period == 0) throw std::invalid_argument("offset is empty");
    if (period > 1) {
        // the offset's shape must be the frames' trailing dimensions
        const py::ssize_t nd = offset.ndim();
        if (nd > frames.ndim()) throw std::invalid_argument("offset has more dimensions than frames");
        for (py::ssize_t k = 0; k < nd; ++k)
            if (offset.shape(k) != frames.shape(frames.ndim() - nd + k))
                throw std::invalid_argument("offset must be one value or the frames' trailing shape");
    }
    std::vector<py::ssize_t> shape(frames.shape(), frames.shape() + frames.ndim());
    py::array_t<float> out(shape);
    float* dst = out.mutable_data();
    const float* off = offset.data();
    const auto dtype = frames.dtype();
    const char kind = dtype.kind();
    const auto size = dtype.itemsize();
    if (kind == 'u' && size == 2) photons_typed<uint16_t>(frames, dst, off, period, gain, excess, n_threads);
    else if (kind == 'u' && size == 1) photons_typed<uint8_t>(frames, dst, off, period, gain, excess, n_threads);
    else if (kind == 'i' && size == 2) photons_typed<int16_t>(frames, dst, off, period, gain, excess, n_threads);
    else if (kind == 'u' && size == 4) photons_typed<uint32_t>(frames, dst, off, period, gain, excess, n_threads);
    else if (kind == 'i' && size == 4) photons_typed<int32_t>(frames, dst, off, period, gain, excess, n_threads);
    else if (kind == 'f' && size == 4) photons_typed<float>(frames, dst, off, period, gain, excess, n_threads);
    else if (kind == 'f' && size == 8) photons_typed<double>(frames, dst, off, period, gain, excess, n_threads);
    else throw std::invalid_argument("frames' type is not one to_photons reads");
    return out;
}

// A block of channels (n, C, ny, nx) summed onto channel 0's pixels, each channel read through its
// nearest-pixel lookup (`channels.detection_lookup`): index and inside (C, ny*nx), channel 0's rows
// unused; identity[c] reads channel c pixel for pixel.
Array channel_sum(const Array& channels,
                  const py::array_t<int64_t, py::array::c_style | py::array::forcecast>& index,
                  const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& inside,
                  const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& identity,
                  int n_threads) {
    if (channels.ndim() != 4) throw std::invalid_argument("channels must be (n, C, ny, nx)");
    const py::ssize_t n = channels.shape(0);
    const int C = static_cast<int>(channels.shape(1));
    const py::ssize_t ny = channels.shape(2), nx = channels.shape(3);
    const std::size_t pixels = static_cast<std::size_t>(ny * nx);
    if (index.ndim() != 2 || index.shape(0) != C || static_cast<std::size_t>(index.shape(1)) != pixels
        || inside.ndim() != 2 || inside.shape(0) != C || static_cast<std::size_t>(inside.shape(1)) != pixels
        || identity.ndim() != 1 || identity.shape(0) != C)
        throw std::invalid_argument("index and inside must be (C, ny*nx), identity (C,)");
    const int64_t* idx = index.data();
    for (int c = 1; c < C; ++c)
        if (!identity.data()[c])
            for (std::size_t p = 0; p < pixels; ++p) {
                const int64_t k = idx[c * pixels + p];
                if (inside.data()[c * pixels + p] && (k < 0 || static_cast<std::size_t>(k) >= pixels))
                    throw std::invalid_argument("index outside the channel");
            }
    Array out({n, ny, nx});
    float* dst = out.mutable_data();
    const float* src = channels.data();
    const uint8_t* in = inside.data();
    const uint8_t* id = identity.data();
    {
        py::gil_scoped_release release;
        smappy::parallel_ranges(n, n_threads, [&](long long begin, long long end, int) {
            smappy::channel_sum_range(src, dst, begin, end, C, pixels, idx, in, id);
        });
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_fit3d, m) {
    m.doc() = "Maximum-likelihood single-molecule fitting (Poisson noise)";
    smappy::bind_threads(m);   // what n_threads = 0 means: smappy.resources

    m.def("fit_gauss_free", &fit_gauss_free, py::arg("rois"),
          py::arg("sigma") = 1.0f, py::arg("iterations") = 50,
          py::arg("n_threads") = 0, py::arg("variance") = py::none(),
          "Fit (x, y, photons, background, sigma); `variance` (n, sz, sz): the read "
          "noise per pixel, already added to the ROIs.");

    m.def("fit_gauss_xy", &fit_gauss_xy, py::arg("rois"), py::arg("sigma") = 1.0f,
          py::arg("iterations") = 50, py::arg("n_threads") = 0,
          py::arg("variance") = py::none(),
          "Fit (x, y, photons, background, sigma_x, sigma_y).");

    m.def("filter_images", &filter_images, py::arg("images"), py::arg("sigma"),
          py::arg("sigma_wide") = 0.0f, py::arg("radius") = 4,
          py::arg("separable") = true, py::arg("n_threads") = 0,
          "Gaussian (sigma_wide=0) or difference-of-Gaussians filtering.");

    m.def("find_maxima", &find_maxima, py::arg("images"),
          py::arg("threshold") = -std::numeric_limits<float>::infinity(),
          py::arg("n_threads") = 0,
          "Strict 3x3 local maxima of an image block -> (frame, y, x, value).");
    m.def("cut_boxes", &cut_boxes, py::arg("frames"), py::arg("index"), py::arg("top"),
          py::arg("left"), py::arg("size"), py::arg("convert") = false, py::arg("offset") = 0.0f,
          py::arg("gain") = 1.0f, py::arg("excess") = 1.0f, py::arg("n_threads") = 0,
          "Square boxes cut from a block of uint16 or float32 frames into float32, converted "
          "from counts into photons on request.");
    m.def("to_photons", &to_photons, py::arg("frames"), py::arg("offset"), py::arg("gain"),
          py::arg("excess") = 1.0f, py::arg("n_threads") = 0,
          "Raw counts into float32 photons, ((raw - offset) * gain) / excess, as numpy computes "
          "it; offset one value or the frames' trailing shape.");
    m.def("channel_sum", &channel_sum, py::arg("channels"), py::arg("index"), py::arg("inside"),
          py::arg("identity"), py::arg("n_threads") = 0,
          "(n, C, ny, nx) channels summed onto channel 0's pixels by nearest-pixel lookups.");

    m.def("detect_candidates", &detect_candidates, py::arg("images"), py::arg("dynamic"),
          py::arg("threshold"), py::arg("factor"), py::arg("split_axis") = -1,
          py::arg("split_position") = 0, py::arg("min_count") = 10, py::arg("n_threads") = 0,
          "Maxima, cutoff and selection of a filtered block in one pass -> "
          "((frame, y, x, value), cutoffs (n, halves), deferred (frame, y, x, value)).");
    m.def("segment_cutoffs", &segment_cutoffs, py::arg("values"), py::arg("starts"),
          py::arg("factor"), py::arg("min_count") = 10, py::arg("n_threads") = 0,
          "Dynamic cutoff of each segment values[starts[i]:starts[i+1]], as float32; "
          "NaN below min_count.");

    m.def("fit_cspline", &fit_cspline, py::arg("rois"), py::arg("coeff"),
          py::arg("z_start"), py::arg("iterations") = 50, py::arg("n_threads") = 0,
          py::arg("variance") = py::none(),
          "Fit (x, y, photons, background, z) with a cubic-spline PSF.");

    m.def("fit_cspline_field", &fit_cspline_field, py::arg("rois"), py::arg("coeff"),
          py::arg("nodes"), py::arg("weights"), py::arg("z_start") = 0.0f,
          py::arg("iterations") = 50, py::arg("n_threads") = 0,
          py::arg("variance") = py::none(),
          "Fit (x, y, N, bg, z) with splines blended per ROI over the field.");
    m.def("fit_cspline_global", &fit_cspline_global, py::arg("rois"),
          py::arg("coeff"), py::arg("link"), py::arg("shared"), py::arg("z_start"),
          py::arg("iterations") = 50, py::arg("n_threads") = 0,
          py::arg("variance") = py::none(),
          "Fit one emitter across several channels with a spline PSF each, "
          "sharing the parameters marked in `shared`.");

    m.def("fit_cspline_field_global", &fit_cspline_field_global, py::arg("rois"),
          py::arg("coeff"), py::arg("nodes"), py::arg("weights"), py::arg("link"),
          py::arg("shared"), py::arg("z_start"), py::arg("iterations") = 50,
          py::arg("n_threads") = 0, py::arg("variance") = py::none(),
          "fit_cspline_global with each channel's splines blended per fit over the field.");

    m.def("fit_cspline4pi_global", &fit_cspline4pi_global, py::arg("rois"),
          py::arg("coeff"), py::arg("link"), py::arg("shared"),
          py::arg("n_starts") = 2, py::arg("phase_starts") = 1, py::arg("z_step") = 1,
          py::arg("iterations") = 50, py::arg("n_threads") = 0,
          py::arg("variance") = py::none(),
          "Fit one emitter in every 4Pi phase channel with the IAB spline model "
          "-- (x, y, photons, background, z, phase) -- from the phasor start.");

    m.def("fit_gauss_global", &fit_gauss_global, py::arg("rois"), py::arg("sigma"),
          py::arg("link"), py::arg("shared"), py::arg("iterations") = 50,
          py::arg("n_threads") = 0, py::arg("variance") = py::none(),
          "Fit one emitter across several channels with a free-width Gaussian "
          "each -- (x, y, photons, background, sigma) -- sharing the parameters "
          "marked in `shared`.");
}
