"""Do walker tracks end at stuck molecules?  (Jonas, 2026-12-01: an end stop is more likely a
bright stuck molecule hiding the walker than a walker landing on one.)

Stuck spots are searched for explicitly: the static layer -- the raw frames less the
dynamic layer, which is the running median over +-40 own frames up to a constant -- sampled
every `EVERY`-th own frame of each half, smoothed (Gaussian, 1 px), its local maxima (5 px)
standing `K_MAD` robust sigmas above a 15 px median background, inside the lit circle.

The walker tracks are arm A's (today's linker) called by the walking test, per half in its
circle, as `joining.real_walkers` counts them.  For each track's first and last fit, the
distance to the nearest stuck spot of the sample nearest in time; against the same for the
track's inner fits (3 or more from either end) and for random places in the circle.  If stuck
spots end walkers, ends lie within `NEAR_NM` of one more often than inner fits do.

    python benchmarks/kinesin_sim/joining_ends.py real6|base1|...
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import admit
import combine
import compare
import joining as J
import score_baseline as S

EVERY = 10
K_MAD = 6.0
NEAR_NM = (150.0, 250.0, 400.0)


def static_frames(name):
    """(own-frame samples, half images) of the static layer up to a constant, in photons,
    per half: {ch: (k array, stack (n, h, w) of that half, x0 px)}."""
    import tifffile

    from smappy.io.tiff import open_stack
    dyn = tifffile.imread(str(J.OUT / f"{name}_dyn40.tif")).astype(np.float32)
    if name.startswith("real"):
        import real_dynamic as RD
        raw = np.concatenate([b for _, b in open_stack(compare.MOVIE).frames(chunk=100)]).astype(np.float32)
        conv = RD.CONVERSION
        w = raw.shape[2] // 2
        left = raw[:, :, :w].mean(axis=(1, 2))
        gfp = int(left[1::2].mean() > left[0::2].mean())
        parities = {0: gfp, 1: 1 - gfp}
        circles = compare.CIRCLES
    else:
        from smappy.simulate.source import read_recipe
        recipe = J.OUT / f"{name}.sim.yaml"
        raw = np.concatenate([b for _, b in open_stack(recipe).frames(chunk=100)]).astype(np.float32)
        conv = read_recipe(recipe).camera.conversion
        w = raw.shape[2] // 2
        halves, _ = S._half_geometry(recipe)
        parities = {ch: halves[ch][0] for ch in (0, 1)}
        circles = {ch: (*halves[ch][1], halves[ch][2]) for ch in (0, 1)}
        circles[1] = (circles[1][0], circles[1][1], circles[1][2])
    out = {}
    for ch in (0, 1):
        x0 = 0 if ch == 0 else w
        own = np.arange(parities[ch], raw.shape[0], 2)
        sample = own[::EVERY]
        st = (raw[sample, :, x0:x0 + w] - dyn[sample, :, x0:x0 + w]) * conv
        out[ch] = (sample // 2, st, x0, circles[ch])
    return out


def spots(stack, x0, circle):
    """Per sample: (x, y) nm of the stuck spots inside the circle."""
    from scipy.ndimage import gaussian_filter, maximum_filter, median_filter
    cx, cy, r = circle
    found = []
    for img in stack:
        s = gaussian_filter(img, 1.0)
        bg = median_filter(s, 15)
        d = s - bg
        yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
        inside = np.hypot(xx + x0 - cx, yy - cy) <= r
        mad = 1.4826 * np.median(np.abs(d[inside] - np.median(d[inside])))
        peak = (s == maximum_filter(s, 5)) & (d > K_MAD * mad) & inside
        py, px = np.nonzero(peak)
        found.append(np.c_[(px + x0) * S.PX, py * S.PX])
    return found


def nearest(points_k, points_xy, sample_k, found):
    from scipy.spatial import cKDTree
    trees = [cKDTree(f) if len(f) else None for f in found]
    which = np.abs(points_k[:, None] - sample_k[None, :]).argmin(axis=1)
    d = np.full(len(points_k), np.inf)
    for s in np.unique(which):
        m = which == s
        if trees[s] is not None:
            d[m] = trees[s].query(points_xy[m])[0]
    return d


if __name__ == "__main__":
    name = sys.argv[1]
    std = combine._table(str(J.OUT / f"{name}_dyn40_c1.2.locs.hdf5"))
    g = admit.admitted(std, std, None)
    static = static_frames(name)
    rng = np.random.default_rng(0)
    print(f"#### {name}: share of walker-track ends / inner fits / random places within "
          f"{', '.join(f'{n:g}' for n in NEAR_NM)} nm of a stuck spot")
    for ch in (0, 1):
        sample_k, stack, x0, circle = static[ch]
        found = spots(stack, x0, circle)
        cx, cy, r = circle
        area = np.pi * (r * S.PX / 1000) ** 2
        m = (g["camera_channel"] == ch) & (np.hypot(g["x_nm"] / S.PX - cx, g["y_nm"] / S.PX - cy) <= r)
        if not name.startswith("real"):
            m &= g["frame"] % 2 == S._half_geometry(J.OUT / f"{name}.sim.yaml")[0][ch][0]
        rows = np.flatnonzero(m)
        x, y = g["x_nm"][rows].astype(float), g["y_nm"][rows].astype(float)
        k = (g["frame"][rows] // 2).astype(np.int64)
        tid = J.ARMS["A"](x, y, k)
        rr, walk = S.walking_of(tid, x, y, k)
        ends, inner = [], []
        for j in walk:
            idx = rr.order[rr.start[j]:rr.start[j] + rr.n[j]]
            idx = idx[np.argsort(k[idx], kind="stable")]
            ends += [idx[0], idx[-1]]
            inner += list(idx[3:-3])
        ends, inner = np.array(ends, int), np.array(inner, int)
        n_rand = 5000
        a, rad = rng.uniform(0, 2 * np.pi, n_rand), r * S.PX * np.sqrt(rng.uniform(0, 1, n_rand))
        rand_xy = np.c_[cx * S.PX + rad * np.cos(a), cy * S.PX + rad * np.sin(a)]
        rand_k = rng.choice(k, n_rand)
        de = nearest(k[ends], np.c_[x[ends], y[ends]], sample_k, found)
        di = nearest(k[inner], np.c_[x[inner], y[inner]], sample_k, found)
        dr = nearest(rand_k, rand_xy, sample_k, found)
        density = np.mean([len(f) for f in found]) / area
        print(f"  {('GFP', 'far-red')[ch]}: {density:.2f} stuck spots / um^2, {len(walk)} walker tracks")
        for near in NEAR_NM:
            print(f"    {near:4.0f} nm: ends {np.mean(de <= near):.2f}  inner {np.mean(di <= near):.2f}  "
                  f"random {np.mean(dr <= near):.2f}")
