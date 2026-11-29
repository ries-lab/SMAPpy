"""A blind test of movie 6's walkers: 16 drawn at random from those only
the admitted dim fits find (8 per half) and 8 from those the usual cutoff
finds too (4 per half), shuffled and numbered, drawn as kymographs along
their line without the fits; the key goes to a JSON file beside the figure.

    python benchmarks/kinesin_sim/blind_kymo.py STD.hdf5 LOW.hdf5 VARIANT THRESHOLD FIGURE.png [SEED]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "kinesin_motion"))
import admit
import combine
import compare
import real_admit as RA

PX = compare.PX

if __name__ == "__main__":
    import os
    os.environ.setdefault("ADMIT_FILTER", "loose")
    std, low = combine._table(sys.argv[1]), combine._table(sys.argv[2])
    variant, thr, figure = sys.argv[3], float(sys.argv[4]), Path(sys.argv[5])
    rng = np.random.default_rng(int(sys.argv[6]) if len(sys.argv) > 6 else 1)
    h = RA.halves(compare.MOVIE)
    g = admit.admitted(std, low, RA.path_points(h, variant, thr))
    gb = admit.admitted(std, std, None)
    w, wb = RA.walkers(g), RA.walkers(gb)
    new = RA.new_only(w, wb, g, gb)
    picks = []
    for ch in (0, 1):
        for kind, pool, n, table in (("new", new[ch], 8, g), ("usual", wb[ch][0], 4, gb)):
            for i in rng.choice(len(pool), size=min(n, len(pool)), replace=False):
                picks.append((ch, kind, pool[i], table))
    order = rng.permutation(len(picks))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 6, figsize=(20, 14))
    key = {}
    for number, (ax, j) in enumerate(zip(axes.ravel(), order), start=1):
        ch, kind, t, table = picks[j]
        half = h[ch + 1]
        img, s, ks, along, k = RA.kymograph(half["stack"], half["frames"], half["origin"],
                                            table["x_nm"][t], table["y_nm"][t], table["frame"][t])
        lo, hi = np.percentile(img, [1, 99.5])
        ax.imshow(img, aspect="auto", cmap="gray", vmin=lo, vmax=hi, origin="upper",
                  extent=(s[0] * PX / 1000, s[-1] * PX / 1000, ks[-1] * 0.1, ks[0] * 0.1))
        ax.set_title(f"{number}  ({('GFP', 'far-red')[ch]})", fontsize=10)
        ax.set_xlabel("um", fontsize=8)
        ax.set_ylabel("s", fontsize=8)
        ax.tick_params(labelsize=7)
        single, sax = plt.subplots(figsize=(5, 5))
        sax.imshow(img, aspect="auto", cmap="gray", vmin=lo, vmax=hi, origin="upper",
                   extent=(s[0] * PX / 1000, s[-1] * PX / 1000, ks[-1] * 0.1, ks[0] * 0.1))
        sax.set_title(f"{number} ({('GFP', 'far-red')[ch]}): is it a walker?")
        sax.set_xlabel("along the line (um)")
        sax.set_ylabel("time (s), runs down")
        single.tight_layout()
        single.savefig(figure.parent / f"{figure.stem}_{number:02d}.png", dpi=110)
        plt.close(single)
        key[number] = {"half": ("GFP", "far-red")[ch], "found by": kind, "fits": len(t),
                       "first_frame": int(table["frame"][t].min()),
                       "x_px": float(np.mean(table["x_nm"][t]) / PX),
                       "y_px": float(np.mean(table["y_nm"][t]) / PX)}
    fig.suptitle("Movie 6, blind: is each a walker?  Raw photons along each track's line "
                 "(0.8 um beyond its ends, 1 s before and after); time runs down", fontsize=12)
    fig.tight_layout()
    fig.savefig(figure, dpi=100)
    with open(figure.with_suffix(".key.json"), "w") as fh:
        json.dump(key, fh, indent=1)
    print("figure", figure, "panels", len(picks), "pool sizes",
          {("GFP", "far-red")[c]: (len(new[c]), len(wb[c][0])) for c in (0, 1)})
