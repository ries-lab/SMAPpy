"""The motion filter's figure, after run.py: the base movie's halves as
velocity-coded projections, a kymograph along a detected path, recall
against brightness, speed and density, and recall against precision beside
the fit -> link baseline on the same movie.

    python benchmarks/kinesin_motion/figure.py OUT.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import movies  # noqa: E402
import score  # noqa: E402
from smappy import motion_filter as mf  # noqa: E402

THR = "5"
COL = {1: "tab:green", 2: "tab:red"}
NAME = {1: "GFP (left)", 2: "far-red (right)"}


def projection_panel(ax, colour, halves, res):
    z = np.load(movies.OUT / f"base1_c{colour}_score.npz")
    r = mf.MotionScore(z["score"], z["index"], z["velocities"])
    det = dict(np.load(movies.OUT / f"base1_c{colour}_t{THR}_det.npz"))
    h = halves[colour]
    x0 = h["origin"][0]
    ax.imshow(mf.velocity_projection(r, 3, 10), extent=(x0 - .5, x0 + 299.5, 299.5, -.5))
    for p in np.unique(det["path"]):
        m = det["path"] == p
        ax.plot(det["x_nm"][m] / score.PX, det["y_nm"][m] / score.PX, "-", color="w", lw=0.6)
    ax.set_title(f"{NAME[colour]}: best score over the movie,\nhue = direction, white = detected paths",
                 fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return det


def kymo_panel(ax, colour, halves, det):
    h = halves[colour]
    ids, n = np.unique(det["path"], return_counts=True)
    m = det["path"] == ids[np.argmax(n)]
    t = np.searchsorted(h["frames"], det["frame"][m])
    x = det["x_nm"][m] / score.PX - h["origin"][0]
    y = det["y_nm"][m] / score.PX
    img, pos, f = mf.kymograph(h["stack"], x, y, t, extend_px=12)
    ax.imshow(img, aspect="auto", cmap="gray", extent=(pos[0], pos[-1], f[-1], f[0]),
              vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.8))
    p = np.c_[x, y]
    u = np.linalg.svd(p - p.mean(0))[2][0]
    s = (p - p.mean(0)) @ u
    if np.corrcoef(t, s)[0, 1] < 0:
        s = -s
    ax.plot(s, t, ".", ms=3, color="tab:orange")
    ax.set_xlabel("along the path (px)")
    ax.set_ylabel("own frame")
    ax.set_title(f"{NAME[colour]}: kymograph along the longest path\n(orange: the filter's peaks)",
                 fontsize=9)


def recall_against(ax, res, key, edges, label, log=False):
    for c in (1, 2):
        w = res["base1"][THR][str(c)]["walkers"].values()
        w = [v for v in w if v["in_focus"]]
        vals = [v[key] for v in w]
        found = [v["stage"] == "called" for v in w]
        b = score.binned(vals, found, edges)
        b = [x for x in b if x[2] >= 10]            # bins of at least 10 walkers
        ax.plot([x[0] for x in b], [x[1] for x in b], "o-", color=COL[c], label=NAME[c])
    ax.set_xlabel(label)
    ax.set_ylabel("in-focus walker recall")
    ax.set_ylim(0, 0.8)
    if log:
        ax.set_xscale("log")
    ax.legend(fontsize=8)


def main(out):
    res = json.loads((movies.OUT / "results.json").read_text())
    halves = movies.frames_of(movies.OUT / "score/base1.sim.yaml")
    fig = plt.figure(figsize=(16, 9), layout="constrained")
    gs = fig.add_gridspec(2, 4)
    det2 = projection_panel(fig.add_subplot(gs[0, 0]), 2, halves, res)
    projection_panel(fig.add_subplot(gs[0, 1]), 1, halves, res)
    kymo_panel(fig.add_subplot(gs[0, 2]), 2, halves, det2)

    # recall against precision: the filter's thresholds and the baseline
    ax = fig.add_subplot(gs[0, 3])
    for name, mk in (("base1", "o-"), ("base2", "s--")):
        if name not in res:
            continue
        for c in (1, 2):
            th = [t for t in res[name] if t[0].isdigit()]
            ax.plot([res[name][t][str(c)]["precision"] for t in th],
                    [res[name][t][str(c)]["recall_in_focus"] for t in th], mk, color=COL[c],
                    label=f"filter {name} {NAME[c]}")
            for t in th:
                ax.annotate(t, (res[name][t][str(c)]["precision"], res[name][t][str(c)]["recall_in_focus"]),
                            fontsize=7, xytext=(3, 3), textcoords="offset points")
            base = movies.OUT / f"score/{name}.score.json"
            if base.exists():
                b = json.loads(base.read_text())[str(c - 1)]
                ax.plot(b["precision"], b["recall_in_focus"], "*", ms=13, color=COL[c],
                        mec="k", label=f"fit+link {name}" if c == 1 else None)
    ax.set_xlabel("precision (right paths / all)")
    ax.set_ylabel("in-focus walker recall")
    ax.set_title("thresholds 5, 6, 8; stars: fit -> link baseline", fontsize=9)
    ax.legend(fontsize=6)

    recall_against(fig.add_subplot(gs[1, 0]), res, "focus_photons", np.geomspace(30, 3000, 9),
                   "photons per frame, as an in-focus spot", log=True)
    recall_against(fig.add_subplot(gs[1, 1]), res, "speed_nm_s", np.arange(100, 1300, 150), "speed (nm/s)")

    ax = fig.add_subplot(gs[1, 2])
    dens = {"sparse": 0.25, "base1": 0.5, "dense": 1.0, "very_dense": 2.0}
    for c in (1, 2):
        names = [k for k in dens if k in res]
        ax.plot([dens[k] for k in names], [res[k][THR][str(c)]["recall_in_focus"] for k in names],
                "o-", color=COL[c], label=f"{NAME[c]} recall")
        ax.plot([dens[k] for k in names], [res[k][THR][str(c)]["precision"] for k in names],
                "s--", color=COL[c], label=f"{NAME[c]} precision")
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_xlabel("walkers bound per µm² of cell (preset 0.5)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    ax.set_title(f"threshold {THR}", fontsize=9)

    ax = fig.add_subplot(gs[1, 3])
    names = [k for k in ("base1", "base2", "no_haze", "base1_shuffled", "no_walkers") if k in res]
    w = 0.38
    for i, c in enumerate((1, 2)):
        ax.bar(np.arange(len(names)) + (i - 0.5) * w,
               [res[k][THR][str(c)]["false_paths_per_100um2_min"] for k in names], w, color=COL[c],
               label=NAME[c])
    ax.set_xticks(np.arange(len(names)), [n.replace("_", "\n") for n in names], fontsize=8)
    ax.set_ylabel("false paths per 100 µm² per min")
    ax.set_title(f"false paths, threshold {THR}\n(in the controls every path is false)", fontsize=9)
    ax.legend(fontsize=8)
    fig.savefig(out, dpi=110)


if __name__ == "__main__":
    main(sys.argv[1])
