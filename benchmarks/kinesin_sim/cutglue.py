"""Cut netfit's tracks where they jump or turn implausibly, and reglue the pieces (docs/decode/tracks-plan.md, after
the blind test on movie 6: walkers with a strange curve and a change of speed, a short mislink at an end, two
walks stitched -- Jonas, 2026-12-01).

netfit KD's offset tracks with the localizations it calls still left out (`density_compare.relinked`, still <= 0.4),
per half and laser in own frames, then:

* **cut** (`cut_tracks`) a track
  - at a **jump**: a step longer than both `JUMP_MEDIAN` times the track's median step and `JUMP_SIGMA` sqrt(2)
    times its own precision (`joining.sigma_of` on the track: second differences, robust) -- an outlier step,
    the mark of a link to another molecule;
  - at a **turn**: over `TURN_W` localizations before and after a point, both stretches move clearly (their
    displacement above `TURN_SIGNIF` sigma) and in directions more than `TURN_DEG` apart, or at speeds more than
    `SPEED_RATIO` apart -- a kinesin keeps its line and roughly its speed;
* **reglue** (`joining.reglue`, its photons term on): one global assignment of piece ends to later starts, a
  still and a walking chi^2 on the pieces' motion.

The variants are scored as the rest of the comparison: *Classify tracks* against the truth on the simulations
x1, x2, x4 (`score_baseline.score`), and on movie 6 against its shuffled control.

    python benchmarks/kinesin_sim/cutglue.py NAME ...       NAME: x1 x2 x4 real   (in $KINESIN_SIM_OUT/density)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import density_compare as DC  # noqa: E402
import joining as J  # noqa: E402
import score_baseline as SB  # noqa: E402

JUMP_MEDIAN, JUMP_SIGMA = 3.0, 2.5
TURN_W, TURN_SIGNIF, TURN_DEG, SPEED_RATIO = 4, 3.0, 90.0, 3.0
MAX_STILL = 0.4


def cut_tracks(tid, x, y, f):
    """New ids, each track cut at its jumps and turns (the module's docstring); -1 stays -1."""
    out = np.full(len(tid), -1)
    nxt = 0
    o = np.lexsort((f, tid))
    o = o[tid[o] >= 0]
    ids, start, counts = np.unique(tid[o], return_index=True, return_counts=True)
    for s0, c in zip(start, counts):
        rows = o[s0:s0 + c]
        cuts = set()
        if c >= 3:
            px, py, pf = x[rows], y[rows], f[rows].astype(float)
            step = np.hypot(np.diff(px), np.diff(py))
            gap = np.maximum(np.diff(pf), 1.0)
            sig = J.sigma_of(np.zeros(c, int), px, py, pf.astype(int))
            med = np.median(step / np.sqrt(gap)) if len(step) else 0.0
            jump = (step > JUMP_MEDIAN * med * np.sqrt(gap)) & (step > JUMP_SIGMA * np.sqrt(2) * sig * np.sqrt(gap))
            cuts.update((np.flatnonzero(jump) + 1).tolist())
            W = TURN_W
            for i in range(W, c - W):
                db = np.array([px[i] - px[i - W], py[i] - py[i - W]])
                da = np.array([px[i + W] - px[i], py[i + W] - py[i]])
                nb, na = np.hypot(*db), np.hypot(*da)
                if nb < TURN_SIGNIF * sig or na < TURN_SIGNIF * sig:
                    continue
                cos = (db @ da) / (nb * na)
                vb, va = nb / (pf[i] - pf[i - W]), na / (pf[i + W] - pf[i])
                if cos < np.cos(np.radians(TURN_DEG)) or max(vb, va) > SPEED_RATIO * min(vb, va):
                    cuts.add(i)
        piece = np.zeros(c, int)
        for k in sorted(cuts):
            piece[k:] += 1
        out[rows] = nxt + piece
        nxt += int(piece.max()) + 1
    return out


def variants(locs):
    """The table's track ids four ways, per half and laser: as linked, reglued, cut, cut and reglued."""
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "frame", "camera_channel", "photons", "track_id")}
    out = {v: np.full(len(g["x_nm"]), -1) for v in ("linked", "reglued", "cut", "cut+reglued")}
    nxt = {v: 0 for v in out}
    for ch in (0, 1):
        for parity in (0, 1):
            rows = np.flatnonzero((g["camera_channel"] == ch) & (g["frame"] % 2 == parity))
            if not len(rows):
                continue
            x, y, f, t = g["x_nm"][rows], g["y_nm"][rows], g["frame"][rows] // 2, g["track_id"][rows]
            J._PH = g["photons"][rows].astype(float)
            J.PHOTONS = 1
            cut = cut_tracks(t, x, y, f)
            ids = {"linked": t, "reglued": J.reglue(t.copy(), x, y, f), "cut": cut,
                   "cut+reglued": J.reglue(cut.copy(), x, y, f)}
            for v, tv in ids.items():
                tv = np.asarray(tv)
                out[v][rows] = np.where(tv >= 0, tv + nxt[v], -1)
                nxt[v] = int(out[v].max()) + 1 if (out[v] >= 0).any() else nxt[v]
    return out


def table_with(locs, tid):
    t = type(locs)({k: np.asarray(locs[k]) for k in locs.columns})
    t.columns["track_id"] = tid
    return t


if __name__ == "__main__":
    from smappy.io.formats import load
    SB.WALK_TEST = "classify"
    results = {}
    for name in sys.argv[1:]:
        if name == "real":
            res = {}
            for label in ("movie", "shuffled"):
                locs = load(str(DC.OUT / f"real_own.{label}.KD0_s0.hdf5")); locs = locs[0] if isinstance(locs, tuple) else locs
                locs = DC.relinked(locs, MAX_STILL)
                for v, tid in variants(locs).items():
                    res.setdefault(v, {})[label] = DC.own_counts(table_with(locs, tid))
            for v, r in res.items():
                print(f"real {v:12s}", {ch: f"{r['movie'][ch]['walkers_per_100um2']:.1f} ({r['shuffled'][ch]['walkers_per_100um2']:.1f})"
                                        for ch in (0, 1)}, flush=True)
            results["real"] = res
        else:
            locs = load(str(DC.OUT / f"{name}.netfit_KD0_s0.hdf5")); locs = locs[0] if isinstance(locs, tuple) else locs
            locs = DC.relinked(locs, MAX_STILL)
            res = {}
            for v, tid in variants(locs).items():
                s = SB.score(DC.recipe_of(name), table_with(locs, tid), track_ids=tid, filt=DC.NO_FILTER)
                res[v] = s
                print(f"{name} {v:12s}", {ch: f"{s[ch]['recall_in_focus']:.2f} / {s[ch]['precision']:.2f}" for ch in s},
                      flush=True)
            results[name] = res
        with open(DC.OUT / f"cutglue.{name}.json", "w") as fh:
            json.dump(results[name], fh, indent=1, default=float)
