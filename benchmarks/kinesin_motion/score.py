"""The motion filter's walking paths scored as the fit -> link baseline is
(`benchmarks/kinesin_sim/score_baseline.py`, whose functions this uses):

* the truth: one spot per molecule and own frame, inside the lit disc
  (`truth_spots`); a *true walker* has a walking run of >= 5 own frames and
  >= 400 nm (`walking_runs`, `compare.MIN_DISPLACEMENT_NM`), *in focus* when 5
  of those frames are within 300 nm of the focal plane and still span 400 nm;
* a path's point matches the nearest true spot of its frame within 200 nm;
* a detected path is *right* when most of its points are one molecule's and
  most of those walking, else false, named by what most of its points are;
* recall: the share of true walkers (and of the in-focus ones) with a right
  path; *located*: >= 5 of a walker's walking frames have a point, in any path.

A path here takes the place of a track that passed the walking test there.
Added: false paths per 100 um^2 and minute; the speed of the line fitted
along a right path against the truth's over the same frames; and per true
walker its speed and its brightness as an in-focus spot, for recall against
them.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kinesin_sim"))
import compare  # noqa: E402
import score_baseline as B  # noqa: E402

PX = B.PX


def score_half(det, truth, ch, parity, centre, radius_px, h, frame_s=0.05, depth_nm=400.0):
    """``det``: arrays ``frame`` (movie), ``x_nm``, ``y_nm`` (chip), ``path``."""
    inside = (lambda x, y: np.hypot(x / PX - centre[0], y / PX - centre[1]) <= radius_px)
    area = np.pi * (radius_px * PX / 1000) ** 2
    f = np.asarray(det["frame"])
    keep = (f % 2 == parity) & inside(np.asarray(det["x_nm"]), np.asarray(det["y_nm"]))
    x, y = np.asarray(det["x_nm"])[keep], np.asarray(det["y_nm"])[keep]
    k, path = f[keep] // 2, np.asarray(det["path"])[keep]
    cm = h @ np.r_[centre, 1.0] if ch == 1 else np.r_[centre, 1.0]
    inside_main = (lambda x, y: np.hypot(x / PX - cm[0] / cm[2], y / PX - cm[1] / cm[2]) <= radius_px)
    ts = B.truth_spots(truth, ch, parity, inside_main)
    xm, ym = (x, y) if ch == 0 else B._to_main(x, y, h)
    # each point's true spot, as the baseline matches a fit
    match = np.full(len(x), -1)
    by_k = {}
    for i, kk in enumerate(ts["k"]):
        by_k.setdefault(kk, []).append(i)
    for kk in np.unique(k):
        rows = np.flatnonzero(k == kk)
        cand = by_k.get(kk)
        if not cand:
            continue
        cand = np.asarray(cand)
        d, j = cKDTree(np.c_[ts["x"][cand], ts["y"][cand]]).query(np.c_[xm[rows], ym[rows]])
        ok = d <= B.MATCH_NM
        match[rows[ok]] = cand[j[ok]]
    pt_mol = np.where(match >= 0, ts["mol"][np.maximum(match, 0)], -1)
    pt_state = np.where(match >= 0, ts["state"][np.maximum(match, 0)], -1)

    runs = [w for w in B.walking_runs(ts) if w[2] - w[1] + 1 >= B.MIN_RUN
            and w[3] >= compare.MIN_DISPLACEMENT_NM]
    walker_mols = sorted({w[0] for w in runs})
    focused = set()
    for w in runs:
        rows_f = w[4][np.abs(ts["z"][w[4]]) <= B.FOCUS_NM]
        if len(rows_f) >= B.MIN_RUN and np.hypot(np.ptp(ts["x"][rows_f]), np.ptp(ts["y"][rows_f])) \
                >= compare.MIN_DISPLACEMENT_NM:
            focused.add(w[0])

    detected = []
    for p in np.unique(path[path >= 0]):
        rows = np.flatnonzero(path == p)
        m = pt_mol[rows]
        vals, counts = np.unique(m, return_counts=True)
        top = vals[counts.argmax()]
        purity = counts.max() / len(rows)
        st = pt_state[rows][m == top]
        if top >= 0 and purity >= 0.5 and np.mean(st == 0) >= 0.5:
            kind = "right"
        elif purity < 0.5:
            kind = "mixed"
        elif top < 0:
            kind = "unmatched"
        else:
            kind = B.STATES[int(np.bincount(st, minlength=4).argmax())]
        detected.append({"path": int(p), "mol": int(top), "kind": kind, "rows": rows})

    stage, speed, bright, run_len = {}, {}, {}, {}
    for mol in walker_mols:
        mine = [w for w in runs if w[0] == mol]
        wk = set()
        for w in mine:
            wk.update(range(w[1], w[2] + 1))
        rows = np.flatnonzero((pt_mol == mol) & np.isin(k, list(wk)))
        called = any(d["mol"] == mol and d["kind"] == "right" for d in detected)
        stage[mol] = "called" if called else "located" if len(np.unique(k[rows])) >= B.MIN_RUN else "missed"
        best = max(mine, key=lambda w: w[2] - w[1])
        run_len[mol] = int(best[2] - best[1] + 1)
        longest = best[4]
        speed[mol] = B._slope(ts["k"][longest].astype(float), ts["x"][longest], ts["y"][longest]) \
            / (2 * frame_s)
        allr = np.concatenate([w[4] for w in mine])
        bright[mol] = float(np.median(ts["photons"][allr] / (1 + (ts["z"][allr] / depth_nm) ** 2)))

    errors = []
    for d in detected:
        if d["kind"] != "right":
            continue
        rows = d["rows"][pt_mol[d["rows"]] == d["mol"]]
        kk = k[rows].astype(float)
        if len(np.unique(kk)) < 3:
            continue
        errors.append({"speed_fit_nm_s": B._slope(kk, x[rows], y[rows]) / (2 * frame_s),
                       "speed_true_nm_s": B._slope(kk, ts["x"][match[rows]], ts["y"][match[rows]])
                       / (2 * frame_s)})

    n_own = int(np.asarray(truth["frame"]).max() // 2 + 1)
    minutes = n_own * 2 * frame_s / 60
    called = sum(v == "called" for v in stage.values())
    false = [d for d in detected if d["kind"] != "right"]
    kinds = sorted({d["kind"] for d in detected})
    ratio = [e["speed_fit_nm_s"] / e["speed_true_nm_s"] for e in errors if e["speed_true_nm_s"] > 0]
    return {
        "true_walkers": len(walker_mols),
        "in_focus_walkers": len(focused),
        "recall": called / max(len(walker_mols), 1),
        "recall_in_focus": sum(stage[m] == "called" for m in focused) / max(len(focused), 1),
        "located": sum(v != "missed" for v in stage.values()) / max(len(walker_mols), 1),
        "located_in_focus": sum(stage[m] != "missed" for m in focused) / max(len(focused), 1),
        "detected": len(detected),
        "detected_kind": {kd: sum(d["kind"] == kd for d in detected) for kd in kinds},
        "precision": (len(detected) - len(false)) / max(len(detected), 1),
        "false_paths_per_100um2_min": 100 * len(false) / area / minutes,
        "paths_per_called_walker": (len(detected) - len(false)) / max(called, 1),
        "speed_ratio_median": float(np.median(ratio)) if ratio else None,
        "speed_abs_error_median_nm_s": (float(np.median([abs(e["speed_fit_nm_s"] - e["speed_true_nm_s"])
                                                         for e in errors])) if errors else None),
        "speed_true_median_nm_s": (float(np.median([e["speed_true_nm_s"] for e in errors]))
                                   if errors else None),
        "walkers": {int(m): {"stage": stage[m], "in_focus": m in focused,
                             "speed_nm_s": float(speed[m]), "focus_photons": bright[m],
                             "run_frames": run_len[m]}
                    for m in walker_mols},
    }


def score(recipe, det, truth=None):
    """Both halves; ``det`` maps colour (1, 2) to its paths' points."""
    from smappy.io.tiff import open_stack
    from smappy.simulate.source import read_recipe
    truth = open_stack(recipe).truth() if truth is None else truth
    halves, h = B._half_geometry(recipe)
    s = read_recipe(recipe)
    return {ch + 1: score_half(det[ch + 1], truth, ch, *geo, h, s.frame_time_ms / 1000,
                               s.optics.depth_nm)
            for ch, geo in enumerate(halves)}


def binned(values, found, edges):
    """Recall per bin of ``values``: (centre, recall, n) per bin."""
    values, found = np.asarray(values, float), np.asarray(found, bool)
    idx = np.digitize(values, edges) - 1
    return [((edges[i] + edges[i + 1]) / 2, float(found[idx == i].mean()) if (idx == i).any() else np.nan,
             int((idx == i).sum())) for i in range(len(edges) - 1)]
