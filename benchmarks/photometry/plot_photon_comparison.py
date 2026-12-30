"""Figures of `photon_comparison.py`'s tables: the same beads by every route,
linked bead to bead.

    python benchmarks/photometry/plot_photon_comparison.py OUT_DIR/*.csv

Per table, one PNG beside it with four panels:

* at focus, every route's N over the aperture sum in a 35 px box with the
  annulus background, a line per bead;
* the curve of growth at focus -- the aperture sum against the box -- with
  each fit's light in the same box (N f_box) and its N;
* against z, each route's N over the bead's aperture sum at focus (the
  light is the same in every plane, bleaching aside);
* the backgrounds against z.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REF = ("sum_annulus", 35)


def load(path):
    t = defaultdict(lambda: defaultdict(dict))   # bead -> (method, box) -> plane -> row
    for r in csv.DictReader(open(path)):
        t[r["bead"]][(r["method"], int(r["box"]))][int(r["plane"])] = r


    return t


def series(t, bead, key, col="N"):
    d = t[bead][key]
    planes = sorted(d)
    return np.array(planes), np.array([float(d[p][col]) for p in planes])


def focus(t, bead):
    planes, v = series(t, bead, ("sum_annulus", 7))
    return planes[int(np.nanargmax(v))]


def plot(path: Path):
    t = load(path)
    beads = sorted(t)
    # dim spots (a tenth of the brightest) are left out: their ratios are noise
    ref = {b: series(t, b, REF)[1][focus(t, b)] for b in beads}
    top = max(ref.values())
    beads = [b for b in beads if ref[b] > 0.1 * top]
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))

    # 1: linked per bead at focus
    keys = [("sum_ball", 51), ("sum_annulus", 51), ("sum_annulus", 21)] + \
        [("spline", n) for n in (11, 15, 21, 27)] + [("gauss", n) for n in (11, 15, 21, 27, 35)]
    a = ax[0, 0]
    for b in beads:
        p = focus(t, b)
        y = [float(t[b][k][p]["N"]) / ref[b] for k in keys]
        a.plot(range(len(keys)), y, "-o", ms=3, lw=0.8, alpha=0.7)
    a.axhline(1, color="k", lw=0.5)
    a.set_xticks(range(len(keys)), [f"{m.replace('sum_', 'Σ ')}\n{n}" for m, n in keys], fontsize=7)
    a.set_ylabel("N / Σ(annulus bg) in 35 px")
    a.set_title("at focus, one line per bead")

    # 2: curve of growth at focus
    a = ax[0, 1]
    for i, b in enumerate(beads):
        p = focus(t, b)
        boxes = sorted(n for m, n in t[b] if m == "sum_annulus")
        a.plot(boxes, [float(t[b][("sum_annulus", n)][p]["N"]) / ref[b] for n in boxes],
               color="k", lw=0.6, alpha=0.5, label="Σ − annulus bg" if i == 0 else None)
        a.plot(boxes, [float(t[b][("sum_ball", n)][p]["N"]) / ref[b] for n in boxes],
               color="0.6", lw=0.6, alpha=0.5, label="Σ − rolling ball" if i == 0 else None)
        for m, c in (("spline", "C0"), ("gauss", "C3")):
            ns = sorted(n for mm, n in t[b] if mm == m)
            a.plot(ns, [float(t[b][(m, n)][p]["N_box"]) / ref[b] for n in ns], "o--", color=c,
                   ms=3, lw=0.6, alpha=0.6, label=f"{m} N·f_box" if i == 0 else None)
            a.plot(ns, [float(t[b][(m, n)][p]["N"]) / ref[b] for n in ns], "s:", color=c,
                   ms=3, lw=0.6, alpha=0.6, label=f"{m} N" if i == 0 else None)
    a.axhline(1, color="k", lw=0.5)
    a.set_xlabel("box (px)")
    a.set_ylabel("photons / Σ(annulus bg) in 35 px")
    a.set_title("curve of growth at focus")
    a.legend(fontsize=7)

    # 3: against z
    a = ax[1, 0]
    for key, c in ((("spline", 21), "C0"), (("spline", 11), "C9"), (("gauss", 21), "C3"),
                   (("gauss", 11), "C1"), (("sum_annulus", 21), "0.4"), (("sum_ball", 51), "0.7")):
        curves = []
        for b in beads:
            planes, v = series(t, b, key)
            r = ref[b]                  # the bead's light at focus: N should hold it in z
            dz = (planes - focus(t, b)) * 50.0
            a.plot(dz, v / r, color=c, lw=0.4, alpha=0.35)
            curves.append(np.interp(np.arange(-2000, 2001, 50), dz, v / r, left=np.nan, right=np.nan))
        a.plot(np.arange(-2000, 2001, 50), np.nanmedian(curves, 0), color=c, lw=2,
               label=f"{key[0]} {key[1]}")
    a.axhline(1, color="k", lw=0.5)
    a.set_ylim(0, 1.5)
    a.set_xlabel("stage z from the bead's focus (nm)")
    a.set_ylabel("N / Σ(annulus bg) in 35 px at focus")
    a.legend(fontsize=7)

    # 4: backgrounds
    a = ax[1, 1]
    for key, col, c in ((("sum_annulus", 51), "bg", "0.3"), (("sum_ball", 51), "bg", "0.6"),
                        (("sum_frame", 51), "bg", "0.85"),
                        (("spline", 11), "bg", "C9"), (("spline", 21), "bg", "C0"),
                        (("gauss", 11), "bg", "C1"), (("gauss", 21), "bg", "C3"),
                        (("gauss", 35), "bg", "C6")):
        curves = []
        for b in beads:
            planes, v = series(t, b, key, col)
            dz = (planes - focus(t, b)) * 50.0
            curves.append(np.interp(np.arange(-2000, 2001, 50), dz, v, left=np.nan, right=np.nan))
        name = key[0].replace("sum_", "") + ("" if key[0].startswith("sum") else f" {key[1]}")
        a.plot(np.arange(-2000, 2001, 50), np.nanmedian(curves, 0), color=c, lw=2, label=name)
    a.set_xlabel("stage z from the bead's focus (nm)")
    a.set_ylabel("background (photons/px), median over beads")
    a.legend(fontsize=7)

    fig.suptitle(f"{path.stem}: {len(beads)} beads")
    fig.tight_layout()
    out = path.with_suffix(".png")
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        plot(Path(p))
