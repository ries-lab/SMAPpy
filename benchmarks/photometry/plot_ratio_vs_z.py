"""Spline N / summed photons and Gaussian N / summed photons against z, for
the tables of `photon_comparison.py`, all stacks in one figure.

    python benchmarks/photometry/plot_ratio_vs_z.py OUT.png TABLE.csv ...

Columns are the stacks.  Two rows, the same fits against two sums:

* top: N over the sum of the background-corrected pixels (annulus
  background) in a 51 px box of the same plane -- the photons as far as
  they can be counted;
* bottom: the fit's light inside its own box, N f_box, over the pixel sum
  in that same box -- the scale of the fit brought to the box.

Thin lines are the beads (fit box 21), thick ones their median; dashed is
the median for the smallest and largest box.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_photon_comparison import focus, load, series

GRID = np.arange(-2000, 2001, 50)
FITS = (("spline", "C0", (11, 21, 27)), ("gauss", "C3", (11, 21, 35)))


def ratios(t, bead, method, box, same_box):
    planes, n = series(t, bead, (method, box), "N_box" if same_box else "N")
    _, s = series(t, bead, ("sum_annulus", box if same_box else 51))
    return planes, n / s


def main(out, paths):
    tables = [(Path(p).stem, load(p)) for p in paths]
    fig, ax = plt.subplots(2, len(tables), figsize=(4.2 * len(tables), 8), sharey="row",
                           squeeze=False)
    for j, (name, t) in enumerate(tables):
        beads = sorted(t)
        bright = {b: series(t, b, ("sum_annulus", 35))[1][focus(t, b)] for b in beads}
        beads = [b for b in beads if bright[b] > 0.1 * max(bright.values())]
        for i, same_box in enumerate((False, True)):
            a = ax[i, j]
            for method, c, boxes in FITS:
                for box in boxes:
                    curves = []
                    for b in beads:
                        planes, r = ratios(t, b, method, box, same_box)
                        dz = (planes - focus(t, b)) * 50.0
                        if box == 21:
                            a.plot(dz, r, color=c, lw=0.4, alpha=0.3)
                        curves.append(np.interp(GRID, dz, r, left=np.nan, right=np.nan))
                    a.plot(GRID, np.nanmedian(curves, 0), color=c, lw=2 if box == 21 else 1,
                           ls="-" if box == 21 else "--" if box == boxes[0] else ":",
                           label=f"{method}, box {box}")
            a.axhline(1, color="k", lw=0.5)
            a.set_ylim(0.4, 1.4)
            a.set_xlim(-1500, 1800)
            a.grid(alpha=0.3)
            if i == 0:
                a.set_title(name.replace("20261029_676_100nm_", "").replace("_50ms", ""))
            if i == 1:
                a.set_xlabel("stage z from the bead's focus (nm)")
            if j == 0:
                a.set_ylabel("N / Σ(pixels − bg), 51 px box" if i == 0
                             else "N·f_box / Σ(pixels − bg), same box")
        ax[0, j].legend(fontsize=7, loc="lower center")
    fig.suptitle(f"fitted photons over summed photons, per plane; {len(beads)} beads in the last stack")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
