// The joint fit of *CME events* (`smappy.cme.joint_fit`): every group of overlapping
// windows of one frame, its amplitudes and each spot's own background plane, the
// positions and the width held.  Linear, so solved exactly: least squares, then again
// weighted by the first solution's model.
//
// The groups are Python's (`cme._spots`, `cme._groups`); everything inside one is here,
// a group per task over the threads.  In numpy the same was 20 us a row, 35 of a 512 x
// 512 movie's 47 s (docs/cme-plan.md, 2026-12-20).  The numbers are numpy's but for the
// order of the sums: the pixels, the Gaussian integrated over each, the nearest spot's
// background, the two solves, the error from the weighted normal matrix's inverse scaled
// by the reduced chi-square where it exceeds one.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "parallel.hpp"
#include "parallel_bindings.hpp"

namespace py = pybind11;

namespace {

using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Ints = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

// In place: A (n x n, row major, symmetric) to its Cholesky factor L in the lower
// triangle.  False if A is not positive definite -- a singular group, a spot with no
// pixel of its own -- which numpy's solve refused too.
bool cholesky(std::vector<double>& A, int n) {
    for (int j = 0; j < n; ++j) {
        double s = A[j * n + j];
        for (int k = 0; k < j; ++k) s -= A[j * n + k] * A[j * n + k];
        if (!(s > 0.0)) return false;
        const double d = std::sqrt(s);
        A[j * n + j] = d;
        for (int i = j + 1; i < n; ++i) {
            double t = A[i * n + j];
            for (int k = 0; k < j; ++k) t -= A[i * n + k] * A[j * n + k];
            A[i * n + j] = t / d;
        }
    }
    return true;
}

// x = A^-1 b from the factor L (forward, then backward substitution).
void cholesky_solve(const std::vector<double>& L, int n, const std::vector<double>& b,
                    std::vector<double>& x) {
    x.assign(b.begin(), b.end());
    for (int i = 0; i < n; ++i) {
        double t = x[i];
        for (int k = 0; k < i; ++k) t -= L[i * n + k] * x[k];
        x[i] = t / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double t = x[i];
        for (int k = i + 1; k < n; ++k) t -= L[k * n + i] * x[k];
        x[i] = t / L[i * n + i];
    }
}

// (A^-1)_ii for i < m: with A = L L^T, the squared norm of L^-1's column i, which is the
// solution of L y = e_i -- zero above i.
void inverse_diagonal(const std::vector<double>& L, int n, int m, std::vector<double>& y,
                      double* out) {
    y.assign(n, 0.0);
    for (int i = 0; i < m; ++i) {
        std::fill(y.begin(), y.end(), 0.0);
        double sum = 0.0;
        for (int r = i; r < n; ++r) {
            double t = (r == i) ? 1.0 : 0.0;
            for (int k = i; k < r; ++k) t -= L[r * n + k] * y[k];
            y[r] = t / L[r * n + r];
            sum += y[r] * y[r];
        }
        out[i] = sum;
    }
}

// A Gaussian of unit integral and width `sigma` at x0, integrated over the pixel whose
// centre is at integer `ix` (`cme.integrated_gaussian`, one axis).
inline double pixel_integral(double ix, double x0, double s) {
    return 0.5 * (std::erf((ix + 0.5 - x0) / s) - std::erf((ix - 0.5 - x0) / s));
}

// Everything one group needs, reused from group to group on one thread.
struct Scratch {
    std::vector<int32_t> map;        // the bounding box's pixels: index into the union, or -1
    std::vector<int32_t> pix_x, pix_y, owner;
    std::vector<int32_t> cover_start, cover_spot;
    std::vector<double> cover_g, data, weight, H, rhs, theta, y;
    std::vector<int32_t> count;
};

// One group: spots `sx`, `sy` (k of them) in frame image `img` (h x w).  Writes A, its
// error and the background constant per spot; NaN where the group cannot be solved.
void solve_group(const float* img, int h, int w, const double* sx, const double* sy, int k,
                 double sigma, double radius, bool plane, double excess, double readvar,
                 double* A, double* err, double* bg, Scratch& s) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (int i = 0; i < k; ++i) A[i] = err[i] = bg[i] = nan;
    const int r = static_cast<int>(std::ceil(radius));
    const double r2 = radius * radius;
    // the windows' bounding box, inside the image
    int x0 = w, x1 = -1, y0 = h, y1 = -1;
    std::vector<int> cx(k), cy(k);
    for (int i = 0; i < k; ++i) {
        cx[i] = static_cast<int>(std::nearbyint(sx[i]));
        cy[i] = static_cast<int>(std::nearbyint(sy[i]));
        x0 = std::min(x0, std::max(cx[i] - r, 0));
        x1 = std::max(x1, std::min(cx[i] + r, w - 1));
        y0 = std::min(y0, std::max(cy[i] - r, 0));
        y1 = std::max(y1, std::min(cy[i] + r, h - 1));
    }
    if (x1 < x0 || y1 < y0) return;
    const int bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    s.map.assign(static_cast<size_t>(bw) * bh, -1);
    s.pix_x.clear();
    s.pix_y.clear();
    // the union of the windows, each pixel once
    for (int i = 0; i < k; ++i)
        for (int oy = -r; oy <= r; ++oy)
            for (int ox = -r; ox <= r; ++ox) {
                if (ox * ox + oy * oy > r2) continue;
                const int px = cx[i] + ox, py = cy[i] + oy;
                if (px < 0 || px >= w || py < 0 || py >= h) continue;
                int32_t& m = s.map[static_cast<size_t>(py - y0) * bw + (px - x0)];
                if (m < 0) {
                    m = static_cast<int32_t>(s.pix_x.size());
                    s.pix_x.push_back(px);
                    s.pix_y.push_back(py);
                }
            }
    const int n_pix = static_cast<int>(s.pix_x.size());
    const int n_bg = plane ? 3 : 1;
    const int n = k * (1 + n_bg);
    if (n_pix < n + 2) return;
    // which windows hold each pixel, and the Gaussian there (a pixel row's nonzeros)
    s.count.assign(n_pix + 1, 0);
    for (int i = 0; i < k; ++i)
        for (int oy = -r; oy <= r; ++oy)
            for (int ox = -r; ox <= r; ++ox) {
                if (ox * ox + oy * oy > r2) continue;
                const int px = cx[i] + ox, py = cy[i] + oy;
                if (px < 0 || px >= w || py < 0 || py >= h) continue;
                ++s.count[s.map[static_cast<size_t>(py - y0) * bw + (px - x0)] + 1];
            }
    s.cover_start.assign(n_pix + 1, 0);
    for (int p = 0; p < n_pix; ++p) s.cover_start[p + 1] = s.cover_start[p] + s.count[p + 1];
    s.cover_spot.resize(s.cover_start[n_pix]);
    s.cover_g.resize(s.cover_start[n_pix]);
    std::fill(s.count.begin(), s.count.end(), 0);
    const double sq = std::sqrt(2.0) * sigma;
    for (int i = 0; i < k; ++i)
        for (int oy = -r; oy <= r; ++oy)
            for (int ox = -r; ox <= r; ++ox) {
                if (ox * ox + oy * oy > r2) continue;
                const int px = cx[i] + ox, py = cy[i] + oy;
                if (px < 0 || px >= w || py < 0 || py >= h) continue;
                const int p = s.map[static_cast<size_t>(py - y0) * bw + (px - x0)];
                const int at = s.cover_start[p] + s.count[p]++;
                s.cover_spot[at] = i;
                s.cover_g[at] = pixel_integral(px, sx[i], sq) * pixel_integral(py, sy[i], sq);
            }
    // each pixel's background is the nearest spot's (the first of equals)
    s.owner.resize(n_pix);
    s.data.resize(n_pix);
    for (int p = 0; p < n_pix; ++p) {
        double best = std::numeric_limits<double>::infinity();
        int o = 0;
        for (int i = 0; i < k; ++i) {
            const double dx = s.pix_x[p] - sx[i], dy = s.pix_y[p] - sy[i];
            const double d = dx * dx + dy * dy;
            if (d < best) best = d, o = i;
        }
        s.owner[p] = o;
        s.data[p] = img[static_cast<size_t>(s.pix_y[p]) * w + s.pix_x[p]];
    }
    const double scale = std::max(radius, 1.0);
    auto background = [&](int p, double* b) {
        const int o = s.owner[p];
        b[0] = 1.0;
        if (plane) {
            b[1] = (s.pix_x[p] - sx[o]) / scale;
            b[2] = (s.pix_y[p] - sy[o]) / scale;
        }
    };
    // the normal equations with weights `weight`, accumulated a pixel row at a time
    auto normal = [&]() {
        s.H.assign(static_cast<size_t>(n) * n, 0.0);
        s.rhs.assign(n, 0.0);
        double b[3];
        for (int p = 0; p < n_pix; ++p) {
            const double wt = s.weight[p], d = s.data[p];
            const int o = s.owner[p];
            background(p, b);
            const int c0 = s.cover_start[p], c1 = s.cover_start[p + 1];
            for (int a = c0; a < c1; ++a) {
                const int i = s.cover_spot[a];
                const double gi = wt * s.cover_g[a];
                s.rhs[i] += gi * d;
                for (int c = c0; c < c1; ++c) s.H[i * n + s.cover_spot[c]] += gi * s.cover_g[c];
                for (int t = 0; t < n_bg; ++t) {
                    const int j = (1 + t) * k + o;
                    s.H[i * n + j] += gi * b[t];
                    s.H[j * n + i] += gi * b[t];
                }
            }
            for (int t = 0; t < n_bg; ++t) {
                const int j = (1 + t) * k + o;
                s.rhs[j] += wt * b[t] * d;
                for (int u = 0; u < n_bg; ++u) s.H[j * n + (1 + u) * k + o] += wt * b[t] * b[u];
            }
        }
    };
    auto model = [&](int p) {
        double b[3];
        background(p, b);
        double m = 0.0;
        for (int a = s.cover_start[p]; a < s.cover_start[p + 1]; ++a)
            m += s.cover_g[a] * s.theta[s.cover_spot[a]];
        for (int t = 0; t < n_bg; ++t) m += b[t] * s.theta[(1 + t) * k + s.owner[p]];
        return m;
    };
    // the normal equations factored; where they are singular, a background is what is not
    // determined -- a spot that owns too few pixels for its plane, in a crowded group -- and a
    // ridge a 10^-9 of the largest diagonal on the background columns alone pins it, the
    // amplitudes as numpy's solve found them.  Singular still: no answer
    std::vector<double> kept;
    auto factor = [&]() {
        kept = s.H;
        if (cholesky(s.H, n)) return true;
        s.H = kept;
        double top = 0.0;
        for (int i = 0; i < n; ++i) top = std::max(top, s.H[i * n + i]);
        for (int i = k; i < n; ++i) s.H[i * n + i] += 1e-9 * top;
        return cholesky(s.H, n);
    };
    // least squares, then weighted by the variance of its model
    s.weight.assign(n_pix, 1.0);
    normal();
    if (!factor()) return;
    cholesky_solve(s.H, n, s.rhs, s.theta);
    for (int p = 0; p < n_pix; ++p)
        s.weight[p] = 1.0 / (std::max(model(p), 1.0) * excess + readvar);
    normal();
    if (!factor()) return;
    cholesky_solve(s.H, n, s.rhs, s.theta);
    double chi2 = 0.0;
    for (int p = 0; p < n_pix; ++p) {
        const double res = s.data[p] - model(p);
        chi2 += s.weight[p] * res * res;
    }
    chi2 /= std::max(n_pix - n, 1);
    std::vector<double> diag(k);
    inverse_diagonal(s.H, n, k, s.y, diag.data());
    for (int i = 0; i < k; ++i) {
        A[i] = s.theta[i];
        err[i] = std::sqrt(std::max(diag[i], 0.0) * std::max(chi2, 1.0));
        bg[i] = s.theta[k + i];
    }
}

// Every group: spots `sx`, `sy`, ordered by group, `start` (n_groups + 1) where each
// group's spots begin, `frame` each group's frame of `stack` (n, h, w; photons).
// ``(A, A_err, bg)`` per spot.
py::tuple joint_fit(const Floats& stack, const Doubles& sx_in, const Doubles& sy_in,
                    const Ints& start_in, const Ints& frame_in, double sigma, double radius,
                    bool plane, double excess, double readvar, int n_threads) {
    if (stack.ndim() != 3) throw std::invalid_argument("stack must be (n, h, w)");
    const int64_t n_frames = stack.shape(0);
    const int h = static_cast<int>(stack.shape(1)), w = static_cast<int>(stack.shape(2));
    const int64_t n_spots = sx_in.size();
    const int64_t n_groups = frame_in.size();
    if (sy_in.size() != n_spots || start_in.size() != n_groups + 1)
        throw std::invalid_argument("sx, sy and start disagree");
    const float* img = stack.data();
    const double* sx = sx_in.data();
    const double* sy = sy_in.data();
    const int64_t* start = start_in.data();
    const int64_t* frame = frame_in.data();
    for (int64_t g = 0; g < n_groups; ++g)
        if (frame[g] < 0 || frame[g] >= n_frames || start[g] > start[g + 1])
            throw std::invalid_argument("a group's frame or spots are out of range");
    if (start[0] != 0 || start[n_groups] != n_spots)
        throw std::invalid_argument("start must run from 0 to the number of spots");
    py::array_t<double> A_out(n_spots), err_out(n_spots), bg_out(n_spots);
    double* A = A_out.mutable_data();
    double* err = err_out.mutable_data();
    double* bg = bg_out.mutable_data();
    {
        py::gil_scoped_release release;
        // groups handed out in small batches as threads come free: a group of 90 spots costs
        // a thousand of one, and contiguous ranges left threads idle
        const int threads = smappy::resolve_threads(n_threads, n_groups);
        std::atomic<long long> next{0};
        constexpr long long BATCH = 64;
        smappy::parallel_ranges(threads, threads, [&](long long, long long, int) {
            Scratch s;
            for (long long b = next.fetch_add(BATCH); b < n_groups; b = next.fetch_add(BATCH))
                for (long long g = b; g < std::min(b + BATCH, static_cast<long long>(n_groups)); ++g) {
                    const int64_t a = start[g];
                    const int k = static_cast<int>(start[g + 1] - a);
                    if (k == 0) continue;
                    solve_group(img + static_cast<size_t>(frame[g]) * h * w, h, w, sx + a, sy + a,
                                k, sigma, radius, plane, excess, readvar, A + a, err + a, bg + a, s);
                }
        });
    }
    return py::make_tuple(A_out, err_out, bg_out);
}


// The root of `i` in a union-find forest, the path halved on the way.
inline int64_t root_of(std::vector<int64_t>& parent, int64_t i) {
    while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

// Connected components of the positions within ``reach`` of each other in one frame, over all
// frames at once (`cme._groups`): a label per position, numbered in order of first appearance.
// A grid of cells ``reach`` wide per frame, each position against its own and the next cells;
// the KD tree over all frames laid side by side took 60 ms a call on a 512 x 512 movie's rows,
// and `measure` makes a hundred calls.
Ints groups(const Ints& frame_in, const Doubles& x_in, const Doubles& y_in, double reach) {
    const int64_t n = frame_in.size();
    if (x_in.size() != n || y_in.size() != n) throw std::invalid_argument("frame, x and y differ");
    if (!(reach > 0.0)) throw std::invalid_argument("reach must be positive");
    const int64_t* f = frame_in.data();
    const double* x = x_in.data();
    const double* y = y_in.data();
    Ints out(n);
    int64_t* label = out.mutable_data();
    {
        py::gil_scoped_release release;
        struct Key { int64_t f, cy, cx, i; };
        std::vector<Key> keys(n);
        for (int64_t i = 0; i < n; ++i)
            keys[i] = {f[i], static_cast<int64_t>(std::floor(y[i] / reach)),
                       static_cast<int64_t>(std::floor(x[i] / reach)), i};
        auto less = [](const Key& a, const Key& b) {
            if (a.f != b.f) return a.f < b.f;
            if (a.cy != b.cy) return a.cy < b.cy;
            if (a.cx != b.cx) return a.cx < b.cx;
            return a.i < b.i;
        };
        std::sort(keys.begin(), keys.end(), less);
        std::vector<int64_t> parent(n);
        for (int64_t i = 0; i < n; ++i) parent[i] = i;
        const double r2 = reach * reach;
        // each cell's positions against its own (the later ones), the cell right of it, and the
        // three below it (below left to below right), which lie together in the sort; the place
        // of the row below only moves forward as the cells do, so one pointer finds it
        auto key_less = [](const Key& k, int64_t f, int64_t cy, int64_t cx) {
            if (k.f != f) return k.f < f;
            if (k.cy != cy) return k.cy < cy;
            return k.cx < cx;
        };
        auto join = [&](int64_t lo, int64_t hi, int64_t p) {
            const int64_t i = keys[p].i;
            for (int64_t q = lo; q < hi; ++q) {
                const int64_t j = keys[q].i;
                const double ex = x[i] - x[j], ey = y[i] - y[j];
                if (ex * ex + ey * ey <= r2) {
                    const int64_t ri = root_of(parent, i), rj = root_of(parent, j);
                    if (ri != rj) parent[std::max(ri, rj)] = std::min(ri, rj);
                }
            }
        };
        int64_t below = 0;
        for (int64_t a = 0; a < n;) {
            const Key c = keys[a];
            int64_t b = a;
            while (b < n && keys[b].f == c.f && keys[b].cy == c.cy && keys[b].cx == c.cx) ++b;
            for (int64_t p = a; p < b; ++p) join(p + 1, b, p);
            // the cell to the right: the next one in the sort, if it is that
            if (b < n && keys[b].f == c.f && keys[b].cy == c.cy && keys[b].cx == c.cx + 1) {
                int64_t e = b;
                while (e < n && keys[e].f == c.f && keys[e].cy == c.cy && keys[e].cx == c.cx + 1) ++e;
                for (int64_t p = a; p < b; ++p) join(b, e, p);
            }
            // the three cells below
            below = std::max(below, b);
            while (below < n && key_less(keys[below], c.f, c.cy + 1, c.cx - 1)) ++below;
            int64_t e = below;
            while (e < n && keys[e].f == c.f && keys[e].cy == c.cy + 1 && keys[e].cx <= c.cx + 1) ++e;
            if (e > below)
                for (int64_t p = a; p < b; ++p) join(below, e, p);
            a = b;
        }
        // labels in order of first appearance
        std::vector<int64_t> number(n, -1);
        int64_t next = 0;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t r = root_of(parent, i);
            if (number[r] < 0) number[r] = next++;
            label[i] = number[r];
        }
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_cme, m) {
    m.doc() = "The joint fit of CME events: smappy.cme.joint_fit's groups solved in C++.";
    smappy::bind_threads(m);   // what n_threads = 0 means: smappy.resources
    m.def("joint_fit", &joint_fit, py::arg("stack"), py::arg("sx"), py::arg("sy"),
          py::arg("start"), py::arg("frame"), py::arg("sigma"), py::arg("radius"),
          py::arg("plane"), py::arg("excess"), py::arg("readvar"), py::arg("n_threads") = 0);
    m.def("groups", &groups, py::arg("frame"), py::arg("x"), py::arg("y"), py::arg("reach"));
}
