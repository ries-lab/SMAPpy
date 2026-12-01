// PSF models for the maximum-likelihood fitter.
//
// Each model provides, for one ROI:
//   NV                       number of fit parameters
//   init(data, sz, theta, maxjump)      starting values
//   prepare(theta, sz)                  per-iteration precomputation
//   value(ix, iy, theta, dudt, &model)  model value and its derivatives
//   clamp(theta, sz)                    keep parameters in a sane range
//
// Parameter order is (x, y, photons, background, [z | sigma | sigma_x, sigma_y]),
// and (x, y, photons, background, z, phase) for the 4Pi spline.
// `ix` is the ROI column and `iy` the row: the data of one ROI is row-major,
// element (iy, ix) at data[iy*sz + ix], and theta[0] is the x coordinate.
//
// The model formulae are transcribed from the SMAP / GPUmleFit_LM sources
// (CPUgaussLib.cpp, CPUsplineLib.cpp, CPUmleFit_LM.cpp).  The one deliberate
// change is that x and y are no longer restricted to the central half of the
// ROI: the multi-channel fitter dropped that restriction and we follow it, so
// poorly centred candidates produce a visibly bad fit instead of one silently
// parked on the clamp boundary.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace smappy {

constexpr float PI_F = 3.141592f;

// ---------------------------------------------------------------- Gaussian PSF
inline float int_gauss_1d(int ii, float x, float sigma) {
    const float norm = 1.0f / 2.0f / sigma / sigma;
    return 0.5f * (std::erf((ii - x + 0.5f) * std::sqrt(norm)) -
                   std::erf((ii - x - 0.5f) * std::sqrt(norm)));
}

inline void d_int_gauss_1d(int ii, float x, float sigma, float N, float PSFy,
                           float* dudt) {
    const float a = std::exp(-0.5f * (ii + 0.5f - x) * (ii + 0.5f - x) / (sigma * sigma));
    const float b = std::exp(-0.5f * (ii - 0.5f - x) * (ii - 0.5f - x) / (sigma * sigma));
    *dudt = -N / std::sqrt(2.0f * PI_F) / sigma * (a - b) * PSFy;
}

inline void d_int_gauss_1d_sigma(int ii, float x, float sx, float N, float PSFy,
                                 float* dudt) {
    const float ax = std::exp(-0.5f * (ii + 0.5f - x) * (ii + 0.5f - x) / (sx * sx));
    const float bx = std::exp(-0.5f * (ii - 0.5f - x) * (ii - 0.5f - x) / (sx * sx));
    *dudt = -N / std::sqrt(2.0f * PI_F) / sx / sx *
            (ax * (ii - x + 0.5f) - bx * (ii - x - 0.5f)) * PSFy;
}

// Centre of mass and min/max of a ROI, used for the starting values.
inline void center_of_mass(const float* data, int sz, float* x, float* y) {
    float sx = 0.0f, sy = 0.0f, sum = 0.0f;
    for (int iy = 0; iy < sz; ++iy)
        for (int ix = 0; ix < sz; ++ix) {
            const float v = data[iy * sz + ix];
            sx += v * ix;
            sy += v * iy;
            sum += v;
        }
    *x = sx / sum;
    *y = sy / sum;
}

inline float max_value(const float* data, int sz) {
    float maxn = 0.0f;
    for (int i = 0; i < sz * sz; ++i) maxn = std::max(maxn, data[i]);
    return maxn;
}

// The background a fit starts from: the mean of the ROI's outermost pixels.
// SMAP starts from the ROI's minimum, which on an sCMOS at a few photons per
// pixel is 0 -- the 0.01 floor -- and a spline fit started there often never
// left it: with 5 photons/px, a third to two thirds of the fits ended with no
// background, their photons inflated and z frozen at its start (docs/NOTES.md,
// "A fit that starts at no background").  The border is mostly background
// even for a wide defocused spot, and a mean of 4 (sz - 1) pixels is not
// pulled to zero by shot noise the way a minimum is.  Starting higher still
// (twice or three times the border) was measured, and was worse.
inline float border_background(const float* data, int sz) {
    float sum = 0.0f;
    for (int i = 0; i < sz - 1; ++i)
        sum += data[i] + data[i * sz + sz - 1]
             + data[(sz - 1) * sz + sz - 1 - i] + data[(sz - 1 - i) * sz];
    return std::max(sum / (4 * (sz - 1)), 0.01f);
}

// Gaussian with one free width.  theta = (x, y, N, bg, sigma)
struct GaussFree {
    static constexpr int NV = 5;
    float sigma_start;

    explicit GaussFree(float sigma = 1.0f) : sigma_start(sigma) {}

    void init(const float* data, int sz, float* theta, float* maxjump) const {
        center_of_mass(data, sz, &theta[0], &theta[1]);
        const float maxn = max_value(data, sz);
        theta[3] = border_background(data, sz);
        theta[2] = std::max(0.0f, (maxn - theta[3]) * 2 * PI_F * sigma_start * sigma_start);
        theta[4] = sigma_start;

        maxjump[0] = 1.0f; maxjump[1] = 1.0f;
        maxjump[2] = std::max(theta[2], 100.0f);
        maxjump[3] = std::max(theta[3], 20.0f);
        maxjump[4] = 0.5f;
    }

    void prepare(const float*, int) const {}

    void value(int ix, int iy, const float* theta, float* dudt, float* model) const {
        const float px = int_gauss_1d(ix, theta[0], theta[4]);
        const float py = int_gauss_1d(iy, theta[1], theta[4]);
        *model = theta[3] + theta[2] * px * py;
        d_int_gauss_1d(ix, theta[0], theta[4], theta[2], py, &dudt[0]);
        d_int_gauss_1d(iy, theta[1], theta[4], theta[2], px, &dudt[1]);
        float dsx, dsy;
        d_int_gauss_1d_sigma(ix, theta[0], theta[4], theta[2], py, &dsx);
        d_int_gauss_1d_sigma(iy, theta[1], theta[4], theta[2], px, &dsy);
        dudt[4] = dsx + dsy;
        dudt[2] = px * py;
        dudt[3] = 1.0f;
    }

    void clamp(float* theta, int sz) const {
        theta[2] = std::max(theta[2], 1.0f);
        theta[3] = std::max(theta[3], 0.01f);
        // a width of zero divides by zero in int_gauss_1d; floored as
        // GaussXY floors its widths
        theta[4] = std::max(theta[4], sigma_start / 10.0f);
        theta[4] = std::min(theta[4], sz / 2.0f);
    }
};

// Elliptical Gaussian.  theta = (x, y, N, bg, sigma_x, sigma_y)
struct GaussXY {
    static constexpr int NV = 6;
    float sigma_start;

    explicit GaussXY(float sigma = 1.0f) : sigma_start(sigma) {}

    void init(const float* data, int sz, float* theta, float* maxjump) const {
        center_of_mass(data, sz, &theta[0], &theta[1]);
        const float maxn = max_value(data, sz);
        theta[3] = border_background(data, sz);
        theta[2] = std::max(0.0f, (maxn - theta[3]) * 2 * PI_F * sigma_start * sigma_start);
        theta[4] = sigma_start;
        theta[5] = sigma_start;

        maxjump[0] = 1.0f; maxjump[1] = 1.0f;
        maxjump[2] = std::max(theta[2], 100.0f);
        maxjump[3] = std::max(theta[3], 20.0f);
        maxjump[4] = 0.5f; maxjump[5] = 0.5f;
    }

    void prepare(const float*, int) const {}

    void value(int ix, int iy, const float* theta, float* dudt, float* model) const {
        const float px = int_gauss_1d(ix, theta[0], theta[4]);
        const float py = int_gauss_1d(iy, theta[1], theta[5]);
        *model = theta[3] + theta[2] * px * py;
        d_int_gauss_1d(ix, theta[0], theta[4], theta[2], py, &dudt[0]);
        d_int_gauss_1d(iy, theta[1], theta[5], theta[2], px, &dudt[1]);
        d_int_gauss_1d_sigma(ix, theta[0], theta[4], theta[2], py, &dudt[4]);
        d_int_gauss_1d_sigma(iy, theta[1], theta[5], theta[2], px, &dudt[5]);
        dudt[2] = px * py;
        dudt[3] = 1.0f;
    }

    void clamp(float* theta, int sz) const {
        theta[2] = std::max(theta[2], 1.0f);
        theta[3] = std::max(theta[3], 0.01f);
        theta[4] = std::max(theta[4], sigma_start / 10.0f);
        theta[5] = std::max(theta[5], sigma_start / 10.0f);
    }
};

// ------------------------------------------------------------------ cspline PSF
// The 64 monomials of the tricubic polynomial, ordered i = 16*pz + 4*py + px.
inline void compute_delta3d(float dx, float dy, float dz, float* f, float* dfx,
                            float* dfy, float* dfz) {
    std::memset(f, 0, 64 * sizeof(float));
    std::memset(dfx, 0, 64 * sizeof(float));
    std::memset(dfy, 0, 64 * sizeof(float));
    std::memset(dfz, 0, 64 * sizeof(float));

    float cz = 1.0f;
    for (int i = 0; i < 4; ++i) {
        float cy = 1.0f;
        for (int j = 0; j < 4; ++j) {
            float cx = 1.0f;
            for (int k = 0; k < 4; ++k) {
                f[i * 16 + j * 4 + k] = cz * cy * cx;
                if (k < 3) dfx[i * 16 + j * 4 + k + 1] = (k + 1) * cz * cy * cx;
                if (j < 3) dfy[i * 16 + (j + 1) * 4 + k] = (j + 1) * cz * cy * cx;
                if (i < 3) dfz[(i + 1) * 16 + j * 4 + k] = (i + 1) * cz * cy * cx;
                cx *= dx;
            }
            cy *= dy;
        }
        cz *= dz;
    }
}

// The four sums of a spline at one pixel: out[j] = sum_i delta4[4 i + j] c(i),
// the value and its three derivatives, delta4 the four monomial arrays
// interleaved (delta4[4 i + j] is (f, dx, dy, dz)[j][i]).  One 4-wide vector
// operation per coefficient, and the 64 split into two halves of 32 added at
// the end: two independent chains of 4-wide multiply-adds where the plain loop
// was four scalar chains of 64, each waiting on the latency of the one before.
// The halves change the order of the sums, so a fit differs from the plain
// loop's in the last bits of a float (docs/performance.md, "The spline's sums").
// CSpline4Pi does the same for three splines at once.
template <class Coeff>
inline void spline_sums(const float* delta4, const Coeff& c, float* out) {
#if defined(__GNUC__) || defined(__clang__)
    typedef float f4 __attribute__((vector_size(16)));
    f4 lo = {0.0f, 0.0f, 0.0f, 0.0f}, hi = lo;
    const f4* d4 = reinterpret_cast<const f4*>(delta4);
    for (int i = 0; i < 32; ++i) {
        lo += d4[i] * c(i);
        hi += d4[i + 32] * c(i + 32);
    }
    const f4 t = lo + hi;
    for (int j = 0; j < 4; ++j) out[j] = t[j];
#else
    // the same sums in the same order, without the vector type
    float lo[4] = {}, hi[4] = {};
    for (int i = 0; i < 32; ++i) {
        const float a = c(i), b = c(i + 32);
        for (int j = 0; j < 4; ++j) {
            lo[j] += delta4[4 * i + j] * a;
            hi[j] += delta4[4 * (i + 32) + j] * b;
        }
    }
    for (int j = 0; j < 4; ++j) out[j] = lo[j] + hi[j];
#endif
}

// Cubic spline PSF.  theta = (x, y, N, bg, z)
// Coefficients are (64, nz, ny, nx) C-contiguous, x fastest; see
// smappy.io.calibration for how the SMAP calibration is converted.
struct CSpline {
    static constexpr int NV = 5;

    const float* coeff;
    int nx, ny, nz;
    float z_start;

    // per-fit state, refreshed by prepare(): the monomials, interleaved as
    // spline_sums reads them
    alignas(16) mutable float delta4[256];
    mutable int xstart, ystart, zstart, off_x, off_y;

    CSpline(const float* c, int nx_, int ny_, int nz_, float z0)
        : coeff(c), nx(nx_), ny(ny_), nz(nz_), z_start(z0) {}

    void init(const float* data, int sz, float* theta, float* maxjump) const {
        center_of_mass(data, sz, &theta[0], &theta[1]);
        const float maxn = max_value(data, sz);
        theta[3] = border_background(data, sz);
        const float centre = coeff[(((nz / 2) * ny) + ny / 2) * nx + nx / 2];
        theta[2] = (maxn - theta[3]) / centre * 4.0f;
        theta[4] = z_start;

        maxjump[0] = 1.0f; maxjump[1] = 1.0f;
        maxjump[2] = std::max(theta[2], 100.0f);
        maxjump[3] = std::max(theta[3], 20.0f);
        maxjump[4] = std::max(nz / 3.0f, 2.0f);
    }

    void prepare(const float* theta, int sz) const {
        float xc = -1.0f * ((theta[0] - sz / 2.0f) + 0.5f);
        float yc = -1.0f * ((theta[1] - sz / 2.0f) + 0.5f);
        off_x = static_cast<int>(std::floor((nx + 1.0f - sz) / 2.0f));
        off_y = static_cast<int>(std::floor((ny + 1.0f - sz) / 2.0f));
        xstart = static_cast<int>(std::floor(xc));
        ystart = static_cast<int>(std::floor(yc));
        zstart = static_cast<int>(std::floor(theta[4]));
        float f[64], dfx[64], dfy[64], dfz[64];
        compute_delta3d(xc - xstart, yc - ystart, theta[4] - zstart, f, dfx, dfy, dfz);
        for (int i = 0; i < 64; ++i) {
            delta4[4 * i] = f[i];
            delta4[4 * i + 1] = dfx[i];
            delta4[4 * i + 2] = dfy[i];
            delta4[4 * i + 3] = dfz[i];
        }
    }

    // The voxel of pixel (ix, iy) as an offset into a (64, nz, ny, nx) plane.
    int voxel(int ix, int iy) const {
        const int xc = std::min(std::max(ix + xstart + off_x, 0), nx - 1);
        const int yc = std::min(std::max(iy + ystart + off_y, 0), ny - 1);
        const int zc = std::min(std::max(zstart, 0), nz - 1);
        return (zc * ny + yc) * nx + xc;
    }

    // value, d/dx, d/dy, d/dz of the spline into dudt and model
    void finish(const float* s, const float* theta, float* dudt, float* model) const {
        dudt[0] = -theta[2] * s[1];
        dudt[1] = -theta[2] * s[2];
        dudt[4] = theta[2] * s[3];
        dudt[2] = s[0];
        dudt[3] = 1.0f;
        *model = theta[3] + theta[2] * s[0];
    }

    void value(int ix, int iy, const float* theta, float* dudt, float* model) const {
        const float* c = coeff + voxel(ix, iy);
        const std::ptrdiff_t stride = static_cast<std::ptrdiff_t>(nx) * ny * nz;
        float s[4];
        spline_sums(delta4, [c, stride](int i) { return c[i * stride]; }, s);
        finish(s, theta, dudt, model);
    }

    void clamp(float* theta, int) const {
        theta[2] = std::max(theta[2], 1.0f);
        theta[3] = std::max(theta[3], 0.01f);
        theta[4] = std::max(theta[4], 0.0f);
        theta[4] = std::min(theta[4], static_cast<float>(nz));
    }
};

// Cubic spline PSF that varies over the field of view: the splines of a grid of
// field positions ("nodes"), blended per ROI with the bilinear weights of its
// chip position (`smappy.field_splines`).  A spline is linear in its
// coefficients, so the blend of the four nodes' coefficients is exactly the
// spline of the blended PSFs (docs/uipsf/field-dependence.md, section 5).
// coeff is (G, 64, nz, ny, nx); `use(node, weight)` before each fit names the
// up to four nodes and their weights; theta and everything else as CSpline.
struct CSplineField : CSpline {
    int n_used = 0;
    const float* used[4] = {nullptr, nullptr, nullptr, nullptr};
    float weight[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* nodes_all;     // every node's coefficients; `coeff` points at the heaviest used
    std::ptrdiff_t node_size;

    CSplineField(const float* c, int nx_, int ny_, int nz_, float z0)
        : CSpline(c, nx_, ny_, nz_, z0), nodes_all(c),
          node_size(static_cast<std::ptrdiff_t>(64) * nx_ * ny_ * nz_) {}

    // Nodes with no weight are skipped: a ROI on a node costs what CSpline does.
    void use(const int* nodes, const float* weights) {
        n_used = 0;
        for (int k = 0; k < 4; ++k) {
            if (weights[k] == 0.0f) continue;
            used[n_used] = nodes_all + nodes[k] * node_size;
            weight[n_used] = weights[k];
            ++n_used;
        }
        // init reads the spline's centre through `coeff`: the first used node's
        coeff = n_used ? used[0] : nodes_all;
    }

    void value(int ix, int iy, const float* theta, float* dudt, float* model) const {
        const int base = voxel(ix, iy);
        const std::ptrdiff_t stride = static_cast<std::ptrdiff_t>(nx) * ny * nz;
        const int n = n_used;
        const float* const* u = used;
        const float* wt = weight;
        float s[4];
        spline_sums(delta4, [=](int i) {
            float c = 0.0f;
            for (int k = 0; k < n; ++k) c += wt[k] * u[k][i * stride + base];
            return c;
        }, s);
        finish(s, theta, dudt, model);
    }
};

// 4Pi interference PSF, one channel of it.  theta = (x, y, N, bg, z, phase)
//
//     mu = bg + N * (I + A cos(phase) + B sin(phase))
//
// with I, A and B cubic splines on one grid (the IAB model, Li et al., Opt.
// Lett. 45, 3765 (2020)): I the incoherent part, A and B the interference
// demodulated by the fringe, so that they vary slowly in z and can be
// splined.  The channel's phase offset and its share of the light are inside
// its own splines, which is why the channels share one phase with no offset;
// see `smappy.fourpi`.  The phase is left unwrapped here -- a wrap inside the
// LM loop would make a step look like a jump of 2 pi -- and wrapped on output.
//
// The starts of z, the phase and N are set per ROI by the caller
// (`fit_cspline4pi_global`'s phasor start) before `init` runs.
//
// The coefficients are kept voxel by voxel, (nz, ny, nx, 3, 64): a pixel's
// I, A and B are 192 floats in a row (`FourPiCalibration.fit_coeff`).  In the
// calibration's own layout, (3, 64, nz, ny, nx) as `CSpline` reads, each of
// them was a read 4 nz ny nx bytes from the last: 192 cache lines per pixel
// and channel, the four channels' ROIs about 8 MB, which no core's cache
// holds.  Voxel by voxel they are 12 lines, and a fit's whole working set
// (4 x 169 voxels of 768 bytes) half a megabyte.  Measured in docs/4pi.md
// section 28.
struct CSpline4Pi {
    static constexpr int NV = 6;
    static constexpr int VOXEL = 3 * 64;

    const float* coeff;     // (nz, ny, nx, 3, 64): I, A, B of each voxel
    int nx, ny, nz;
    float z_start, phase_start = 0.0f, n_start = 0.0f;

    mutable float delta_f[64], delta_dx[64], delta_dy[64], delta_dz[64];
    // the same four, interleaved: delta4[4 i + j] is (f, dx, dy, dz)[j][i]
    alignas(16) mutable float delta4[256];
    mutable float cos_p, sin_p;
    mutable int xstart, ystart, zstart, off_x, off_y;

    CSpline4Pi(const float* c, int nx_, int ny_, int nz_, float z0)
        : coeff(c), nx(nx_), ny(ny_), nz(nz_), z_start(z0) {}

    void init(const float* data, int sz, float* theta, float* maxjump) const {
        center_of_mass(data, sz, &theta[0], &theta[1]);
        theta[3] = border_background(data, sz);
        theta[2] = n_start > 0.0f ? n_start : 1000.0f;
        theta[4] = z_start;
        theta[5] = phase_start;

        maxjump[0] = 1.0f; maxjump[1] = 1.0f;
        maxjump[2] = std::max(theta[2], 100.0f);
        maxjump[3] = std::max(theta[3], 20.0f);
        // the phasor start puts z near its envelope's answer: a jump of a
        // third of the grid, as the spline allows, would leave it
        maxjump[4] = std::max(nz / 6.0f, 2.0f);
        maxjump[5] = 1.0f;
    }

    void prepare(const float* theta, int sz) const {
        float xc = -1.0f * ((theta[0] - sz / 2.0f) + 0.5f);
        float yc = -1.0f * ((theta[1] - sz / 2.0f) + 0.5f);
        off_x = static_cast<int>(std::floor((nx + 1.0f - sz) / 2.0f));
        off_y = static_cast<int>(std::floor((ny + 1.0f - sz) / 2.0f));
        xstart = static_cast<int>(std::floor(xc));
        ystart = static_cast<int>(std::floor(yc));
        zstart = static_cast<int>(std::floor(theta[4]));
        compute_delta3d(xc - xstart, yc - ystart, theta[4] - zstart, delta_f,
                        delta_dx, delta_dy, delta_dz);
        for (int i = 0; i < 64; ++i) {
            delta4[4 * i] = delta_f[i];
            delta4[4 * i + 1] = delta_dx[i];
            delta4[4 * i + 2] = delta_dy[i];
            delta4[4 * i + 3] = delta_dz[i];
        }
        cos_p = std::cos(theta[5]);
        sin_p = std::sin(theta[5]);
    }

    void value(int ix, int iy, const float* theta, float* dudt, float* model) const {
        int xc = std::min(std::max(ix + xstart + off_x, 0), nx - 1);
        int yc = std::min(std::max(iy + ystart + off_y, 0), ny - 1);
        int zc = std::min(std::max(zstart, 0), nz - 1);

        const float* voxel = coeff + static_cast<std::ptrdiff_t>((zc * ny + yc) * nx + xc) * VOXEL;
        // Twelve sums of 64 products: the value and three derivatives of each
        // of I, A and B.  The four of one spline sit side by side, one 4-wide
        // vector operation per coefficient, and each is split into two halves
        // of 32 added at the end -- six independent chains where a single sum
        // over i was one long dependent chain of multiply-adds, waiting on
        // each other's latency.  4-8x on `value` alone, on the Mac (docs/4pi.md
        // section 28).  The halves change the order of the sums, so a fit
        // differs from the plain loop's in the last bits of float.
        float v[3], dx[3], dy[3], dz[3];
#if defined(__GNUC__) || defined(__clang__)
        typedef float f4 __attribute__((vector_size(16)));
        const f4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
        f4 lo[3] = {zero, zero, zero}, hi[3] = {zero, zero, zero};
        const f4* d4 = reinterpret_cast<const f4*>(delta4);
        for (int i = 0; i < 32; ++i)
            for (int k = 0; k < 3; ++k) {
                lo[k] += d4[i] * voxel[64 * k + i];
                hi[k] += d4[i + 32] * voxel[64 * k + i + 32];
            }
        for (int k = 0; k < 3; ++k) {
            const f4 t = lo[k] + hi[k];
            v[k] = t[0]; dx[k] = t[1]; dy[k] = t[2]; dz[k] = t[3];
        }
#else
        // the same sums in the same order, without the vector type
        float lo[3][4] = {}, hi[3][4] = {};
        for (int i = 0; i < 32; ++i)
            for (int k = 0; k < 3; ++k)
                for (int j = 0; j < 4; ++j) {
                    lo[k][j] += delta4[4 * i + j] * voxel[64 * k + i];
                    hi[k][j] += delta4[4 * (i + 32) + j] * voxel[64 * k + i + 32];
                }
        for (int k = 0; k < 3; ++k) {
            v[k] = lo[k][0] + hi[k][0]; dx[k] = lo[k][1] + hi[k][1];
            dy[k] = lo[k][2] + hi[k][2]; dz[k] = lo[k][3] + hi[k][3];
        }
#endif
        const float N = theta[2];
        const float psf = v[0] + v[1] * cos_p + v[2] * sin_p;
        dudt[0] = -N * (dx[0] + dx[1] * cos_p + dx[2] * sin_p);
        dudt[1] = -N * (dy[0] + dy[1] * cos_p + dy[2] * sin_p);
        dudt[2] = psf;
        dudt[3] = 1.0f;
        dudt[4] = N * (dz[0] + dz[1] * cos_p + dz[2] * sin_p);
        dudt[5] = N * (v[2] * cos_p - v[1] * sin_p);
        *model = theta[3] + N * psf;
    }

    void clamp(float* theta, int) const {
        theta[2] = std::max(theta[2], 1.0f);
        theta[3] = std::max(theta[3], 0.01f);
        theta[4] = std::max(theta[4], 0.0f);
        theta[4] = std::min(theta[4], static_cast<float>(nz));
    }

    // I, A and B of pixel (ix, iy) for an emitter at x = y = (sz - 1) / 2 and
    // on grid plane iz, for the phasor start.  There `prepare`'s offsets are
    // whole (xc = yc = 0) and the spline's value is its constant coefficient,
    // so no interpolation is needed.
    void at_node(int ix, int iy, int iz, int sz, float* iab) const {
        const int ox = static_cast<int>(std::floor((nx + 1.0f - sz) / 2.0f));
        const int oy = static_cast<int>(std::floor((ny + 1.0f - sz) / 2.0f));
        const int xc = std::min(std::max(ix + ox, 0), nx - 1);
        const int yc = std::min(std::max(iy + oy, 0), ny - 1);
        const int zc = std::min(std::max(iz, 0), nz - 1);
        const float* voxel = coeff + static_cast<std::ptrdiff_t>((zc * ny + yc) * nx + xc) * VOXEL;
        for (int k = 0; k < 3; ++k) iab[k] = voxel[k * 64];
    }
};

}  // namespace smappy
