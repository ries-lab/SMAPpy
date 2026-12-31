"""The distance of Nup96's two rings against height: z judged by the sample, not by another fit.

On the four-colour NPC movie one dye (the share `RINGS` of its light in the upper half) shows two rings per pore.
Two of its localizations within a pore and more than 30 frames apart differ in z by 0 or by the rings' distance D.
Their differences are fitted, unbinned, by a mixture: one molecule seen again, two molecules of the pore (half of
the pairs in one ring, a quarter each way in two -- the pore's own symmetry, which pins D), and a background; each
pair with its own z errors. Before that each difference is turned onto the normal of the nuclear envelope, a plane
fitted to every localization within 350 nm; envelopes steeper than 15 degrees are left out. ``simulate`` returns D
of simulated pores to 0.5 nm (40--60 nm).

4000 frames hold too few pairs, so the pairs are those of the paper's SMAP fit (40,000 frames), and each fit's z
comes from its own frames: the median of its z at each of SMAP's, a smooth curve, put through SMAP's table. What is
compared is therefore the shape and the scale of z, not each fit's noise. The highest quarter holds too few pairs to
resolve the rings. A z without distortion gives one D at every height.

The dye is AF647 on Nup96-SNAP: a dim-to-bright ratio of 0.21 (Li et al. 2022, doi 10.1038/s41467-022-30719-4, Fig. 4),
a share of 0.17; ELYS (0.07) is one large ring and gives no D.  In side views, so by the lateral scale and no z
calibration, the rings are 49.3 +- 5.2 nm apart (SD; Thevathasan et al. 2019, doi 10.1038/s41592-019-0574-9), and
that paper's astigmatic z gave 42.1 nm before its depth-dependent errors were corrected, 49.8 nm after.

    PYTHONPATH=src python benchmarks/uipsf/real/npc4c_rings.py FITS SMAP_sml.mat [RUN ...]
    PYTHONPATH=src python benchmarks/uipsf/real/npc4c_rings.py simulate

FITS holds the ``.npz`` of `npc4c_fit.py` / `npc4c_product.py`; a JSON line per run in ``results/npc4c_rings.jsonl``.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
RINGS = (0.145, 0.2)            # the dye's share of light in the upper half
PORE_NM = 90.0                  # two localizations this close are of one pore
STEEP_DEG = 15.0
HEIGHTS = (-150, 50, 90, 140, 350)      # SMAP's z, nm: the height bins' edges
MOST = 12000                    # pairs fitted at once


def deviance(p, d, v):
    """Mean −log likelihood of the pairs' z differences ``d`` with variances ``v``."""
    again, other = np.exp(p[0]), np.exp(p[1])
    D, thick, wide = p[2:]

    def g(x, var):
        return np.exp(-x * x / (2 * var)) / np.sqrt(2 * np.pi * var)
    ring = v + 2 * thick ** 2
    f = again * g(d, v) + 0.5 * g(d, ring) + 0.25 * (g(d - D, ring) + g(d + D, ring)) + other * g(d, v + wide ** 2)
    return -np.log(f / (1 + again + other) + 1e-9).mean()


def distance(d, v):
    """The rings' distance; at a bound (25, 90) they are not resolved."""
    fits = [minimize(deviance, [-1, -1, D, 5, 70], args=(d, v), method="L-BFGS-B",
                     bounds=[(-6, 3), (-6, 3), (25, 90), (0, 20), (45, 150)]) for D in (38, 50, 62)]
    return min(fits, key=lambda o: o.fun).x[2]


def with_error(d, v, cell, draws=12):
    """(distance, its error by drawing the cells of 600 nm again), None where the rings are not resolved."""
    rng = np.random.default_rng(0)
    if len(d) > MOST:
        k = rng.choice(len(d), MOST, replace=False)
        d, v, cell = d[k], v[k], cell[k]
    D = distance(d, v)
    if not 26 < D < 89:
        return None
    order = np.argsort(cell)
    parts = np.split(order, np.unique(cell[order], return_index=True)[1][1:])
    again = []
    for _ in range(draws):
        q = np.concatenate([parts[j] for j in rng.integers(0, len(parts), len(parts))])
        again.append(distance(d[q], v[q]))
    return round(float(D), 1), round(float(np.std(again)), 1)


def pairs(xyz, z_err, frame, slope):
    """(z difference along the envelope's normal, its variance, mean z, cell) of each pair in one pore."""
    a, b = cKDTree(xyz[:, :2]).query_pairs(PORE_NM, output_type="ndarray").T
    far = np.abs(frame[a] - frame[b]) > 30
    a, b = a[far], b[far]
    g, D = (slope[a] + slope[b]) / 2, xyz[a] - xyz[b]
    normal = 1 / np.sqrt(1 + (g ** 2).sum(1))
    d = (D[:, 2] - (g * D[:, :2]).sum(1)) * normal
    ok = np.isfinite(d) & (normal > np.cos(np.radians(STEEP_DEG))) & (np.abs(d) < 160)
    cell = (xyz[a, 0] // 600) * 1000 + xyz[a, 1] // 600
    return d[ok], ((z_err[a] ** 2 + z_err[b] ** 2) * normal ** 2)[ok], ((xyz[a, 2] + xyz[b, 2]) / 2)[ok], cell[ok]


def distances(xyz, z_err, frame, slope, parts=3):
    """(distance over all heights, [height, distance] in ``parts`` of equal numbers of pairs, the pairs)."""
    d, v, at, cell = pairs(xyz, z_err, frame, slope)
    e = np.quantile(at, np.linspace(0, 1, parts + 1))
    bins = []
    for a, b in zip(e[:-1], e[1:], strict=True):
        q = (at >= a) & (at <= b)
        bins.append([round(float(np.median(at[q]))), with_error(d[q], v[q], cell[q])])
    return with_error(d, v, cell), bins, len(d)


def envelope(at, every):
    """[N, 2] the slope of z in x and y about each point of ``at``, from ``every`` localization near it."""
    out = np.full((len(at), 2), np.nan)
    for i, near in enumerate(cKDTree(every[:, :2]).query_ball_point(at[:, :2], 350)):
        q = every[near] - at[i]
        q = q[np.abs(q[:, 2]) < 250]
        if len(q) < 40:
            continue
        M, use = np.c_[q[:, :2], np.ones(len(q))], np.ones(len(q), bool)
        for _ in range(4):
            plane = np.linalg.lstsq(M[use], q[use, 2], rcond=None)[0]
            r = q[:, 2] - M @ plane
            use = np.abs(r) < 2.5 * 1.4826 * np.median(np.abs(r[use]))
        out[i] = plane[:2]
    return out


def curve(t, s, where):
    """(SMAP's z, the median of ``t``'s z there) from the molecules both found; ``where``: `npc4c_smap.alignment`."""
    from npc4c_smap import PIXEL_NM
    off, dx, dy, ax, ay = where[:5]
    f = s["frame"] + off
    q = (f >= t["frame"].min()) & (f <= t["frame"].max()) & (s["phot1"] > 1500) & (s["znmerr"] < 20)
    theirs = np.c_[ax * s["xpix"][q] * PIXEL_NM[0] + dx, ay * s["ypix"][q] * PIXEL_NM[1] + dy, f[q] * 1e6]
    ours = np.c_[t["x_nm"], t["y_nm"], t["frame"] * 1e6]
    tree = cKDTree(ours)
    for reach in (100, 100, 50):
        d, j = tree.query(theirs, distance_upper_bound=reach)
        ok = np.isfinite(d)
        theirs[:, :2] -= np.median(theirs[ok, :2] - ours[j[ok], :2], 0)
    z, w = s["znm"][q][ok], t["z_nm"][j[ok]]
    e = np.arange(-200, 401, 25)
    y = np.array([np.median(w[(z >= a) & (z < b)]) for a, b in zip(e[:-1], e[1:], strict=True)])
    y = np.convolve(np.r_[2 * y[0] - y[1], y, 2 * y[-1] - y[-2]], [0.25, 0.5, 0.25], "valid")
    return (e[:-1] + e[1:]) / 2, y


def measure(job):
    """The row of one run: the distance over all heights and in each bin."""
    name, xyz, z_err, frame, slope, line = job
    z = xyz[:, 2]
    keep = (z > HEIGHTS[0]) & (z < HEIGHTS[-1])
    new, stretch, edges = z, np.ones(len(z)), np.array(HEIGHTS, float)
    if line is not None:
        new, stretch = np.interp(z, *line), np.interp(z, line[0], np.gradient(line[1], line[0]))
        edges = np.interp(edges, *line)
    d, v, at, cell = pairs(np.c_[xyz[:, :2], new][keep], (z_err * np.abs(stretch))[keep], frame[keep],
                           (slope * stretch[:, None])[keep])
    row = {"run": name, "pairs": len(d), "all": with_error(d, v, cell), "by_height": []}
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        q = (at >= min(a, b)) & (at < max(a, b))
        row["by_height"].append([round(float(np.median(at[q]))), with_error(d[q], v[q], cell[q])])
    return row


def simulate(D):
    """700 pores of two rings of eight ``D`` apart, blinks of 6--14 nm z error, and a background: what is measured."""
    rng = np.random.default_rng(int(D))
    rows = []
    for _ in range(700):
        centre = rng.uniform(0, 20000, 2)
        for ring in (0, 1):
            for corner in range(8):
                angle = 2 * np.pi * corner / 8 + 0.2 * ring
                for _ in range(rng.binomial(2, 0.35)):
                    at = centre + 53 * np.array([np.cos(angle), np.sin(angle)]) + rng.normal(0, 5, 2)
                    z = (ring - 0.5) * D + rng.normal(0, 3)
                    for _ in range(1 + rng.poisson(1)):
                        e = rng.uniform(6, 14)
                        rows.append([*(at + rng.normal(0, 4, 2)), z + rng.normal(0, e), e, rng.integers(0, 40000)])
    n = 1500
    t = np.r_[np.array(rows), np.c_[rng.uniform(0, 20000, (n, 2)), rng.normal(0, 80, n), rng.uniform(6, 14, n),
                                    rng.integers(0, 40000, n)]]
    d, v, _, cell = pairs(t[:, :3], t[:, 3], t[:, 4], np.zeros((len(t), 2)))
    return D, with_error(d, v, cell)


def main():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(k, "1")
    if sys.argv[1] == "simulate":
        with ProcessPoolExecutor(5) as pool:
            for D, found in pool.map(simulate, (40, 45, 50, 55, 60)):
                print(f"simulated {D} nm: {found}")
        return
    import h5py
    from npc4c_smap import alignment
    columns = ("frame", "xpix", "ypix", "xnm", "ynm", "znm", "znmerr", "phot1", "phot2")
    with h5py.File(sys.argv[2]) as f:
        s = {k: np.asarray(f["saveloc/loc"][k][0], float) for k in columns}
    every = np.c_[s["xnm"], s["ynm"], s["znm"]]
    share = s["phot2"] / (s["phot1"] + s["phot2"])
    dye = (s["phot1"] > 2000) & (s["znmerr"] < 14) & (share >= RINGS[0]) & (share < RINGS[1])
    slope = envelope(every[dye], every[(s["phot1"] > 1500) & (s["znmerr"] < 20)])
    base = every[dye], s["znmerr"][dye], s["frame"][dye], slope
    jobs, where = [("SMAP", *base, None)], None
    names = sys.argv[3:] or sorted(p.stem for p in Path(sys.argv[1]).glob("*.npz"))
    for name in names:
        t = {k: np.asarray(v, float) for k, v in np.load(Path(sys.argv[1]) / f"{name}.npz").items()}
        where = where or alignment(t, s)
        jobs.append((name, *base, curve(t, s, where)))
    out = Path(__file__).resolve().parents[1] / "results" / "npc4c_rings.jsonl"
    with ProcessPoolExecutor(6) as pool, out.open("w", encoding="utf-8") as fh:
        for row in pool.map(measure, jobs):
            print(json.dumps(row), flush=True)
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
