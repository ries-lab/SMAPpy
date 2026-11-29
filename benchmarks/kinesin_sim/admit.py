"""The motion filter admits dim fits: every fit of the dynamic layer at the
usual cutoff kept, and of the fits a low cutoff finds besides, those within
`NEAR_NM` of a filter path's point in the same frame -- the filter never
removes a fit, it only vouches for dim ones.  Linked once, scored as the
baseline (`score_baseline.py`).  The control admits every low-cutoff fit:
whether the filter's choice matters, or a low cutoff alone would do.

    python benchmarks/kinesin_sim/admit.py RECIPE.sim.yaml STD.hdf5 LOW.hdf5 VARIANT THRESHOLD [...]

VARIANT is one of `kinesin_motion/variants.py`'s; several thresholds may
follow.  Fits are those `dynamic.py` writes (chip nm, movie frames), as are
the filter's path points.
"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "kinesin_motion"))
import combine
import score_baseline as S

NEAR_NM = 200.0
#: the filter an admitted dim fit must pass: the path vouches for it, so its
#: precision may be poor (``$ADMIT_FILTER=loose``) or as the usual fits' (default)
LOOSE = {"xy_err_nm": 60.0, "logl_rel": -np.inf, "sigma_nm": 350.0}
STRIDE = 1e7


def _key(frame, channel, x, y):
    return np.c_[np.asarray(x) + (np.asarray(frame) * 2 + np.asarray(channel)) * STRIDE, y]


def admitted(std, low, paths):
    """``std``'s passing fits and the low-cutoff passing fits that are not
    one of them (`combine.SAME_NM`) and lie near a path point (``paths``:
    frame, camera channel, x, y arrays; None admits all)."""
    from scipy.spatial import cKDTree
    std = {k: v[combine.passing(std)] for k, v in std.items()}
    if os.environ.get("ADMIT_FILTER") == "loose" and paths is not None:
        ok = ((low["xy_err_nm"] <= LOOSE["xy_err_nm"]) & (low["logl_rel"] >= LOOSE["logl_rel"])
              & (low["sigma_nm"] <= LOOSE["sigma_nm"]))
    else:
        ok = combine.passing(low)
    low = {k: v[ok] for k, v in low.items()}
    lk = _key(low["frame"], low["camera_channel"], low["x_nm"], low["y_nm"])
    d, _ = cKDTree(_key(std["frame"], std["camera_channel"], std["x_nm"], std["y_nm"])).query(
        lk, distance_upper_bound=combine.SAME_NM)
    extra = ~np.isfinite(d)
    if paths is not None:
        d, _ = cKDTree(_key(*paths)).query(lk, distance_upper_bound=NEAR_NM)
        extra &= np.isfinite(d)
    out = {k: np.concatenate([std[k], low[k][extra]]) for k in combine.COLUMNS}
    out["source"] = np.r_[np.zeros(len(std["x_nm"]), int), np.ones(int(extra.sum()), int)]
    return out


def path_points(recipe, variant, thresholds):
    """Per threshold, the filter's walking paths' points of both colours as
    (frame, camera channel, x nm, y nm)."""
    import movies
    import variants
    halves = movies.frames_of(recipe)
    results = {c: variants.motion(halves[c], variant) for c in (1, 2)}
    out = {}
    for thr in thresholds:
        parts = [variants.detect(halves[c], variant, thr, results[c]) for c in (1, 2)]
        out[thr] = (np.concatenate([p["frame"] for p in parts]),
                    np.concatenate([np.full(len(p["frame"]), c) for c, p in enumerate(parts)]),
                    np.concatenate([p["x_nm"] for p in parts]),
                    np.concatenate([p["y_nm"] for p in parts]))
    return out


def report_line(name, out, g):
    cells = []
    for ch in (0, 1):
        s = out[ch]
        cells.append(f"{s['recall_in_focus']:.2f} ({s['precision']:.2f})")
    print(f"   {name:28s} admitted {int((g['source'] == 1).sum()):6d}   recall in focus (precision)"
          f" GFP {cells[0]}  far-red {cells[1]}", flush=True)
    return out


if __name__ == "__main__":
    recipe = Path(sys.argv[1])
    std, low = combine._table(sys.argv[2]), combine._table(sys.argv[3])
    variant, thresholds = sys.argv[4], [float(a) for a in sys.argv[5:]]
    os.environ.setdefault("KINESIN_MOTION_OUT", str(recipe.parent.parent / "motion"))
    print(f"#### {recipe.name.split('.')[0]}, filter {variant}")
    g = admitted(std, std, None)
    report_line("usual cutoff only", S.score(recipe, g, track_ids=combine.linked(g, 3)), g)
    g = admitted(std, low, None)
    report_line("all low-cutoff fits", S.score(recipe, g, track_ids=combine.linked(g, 3)), g)
    for thr, pts in path_points(recipe, variant, thresholds).items():
        g = admitted(std, low, pts)
        report_line(f"admitted by filter, thr {thr:g}",
                    S.score(recipe, g, track_ids=combine.linked(g, 3)), g)
