"""A motion-aware linker, prototyped against today's (`tracking.link`'s
simple one) on the same fits.

Frame by frame, each open track end predicts where it will be: where it was
(a pause, or a molecule that does not walk) and, once it has `MIN_FOR_V`
points, where its velocity -- a line fitted to its last `V_POINTS` points
against frames -- carries it, ``x + v dt``.  A localization's cost for an
end is its distance to the nearer prediction over the spread expected
there: both precisions, a step allowance growing with the gap
(`STEP_NM`^2 dt; `NEW_STEP_NM` for a track too short for a velocity) and the
velocity's own uncertainty growing with it (`SIGMA_V_NM` dt), squared, plus
`GAP_COST` per frame skipped so a recent end is preferred.  All links of a
frame are chosen together (`linear_sum_assignment`), leaving an end or a
localization unlinked costing `NO_LINK`; ends stay open `memory` frames.
Within `MAX_JUMP_NM` (plus the predicted travel) only.

Why: a dim walker passing a bright stuck spot -- the nearest end is the
wrong one; and a walker lost for a few frames is found again where it went,
not where it was.

    python benchmarks/kinesin_sim/motion_link.py RECIPE.sim.yaml STD.hdf5 LOW.hdf5 [MEMORY ...]
"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import admit
import combine
import score_baseline as S

MIN_FOR_V = 3
V_POINTS = 6
STEP_NM = float(os.environ.get("ML_STEP_NM", 60.0))
NEW_STEP_NM = float(os.environ.get("ML_NEW_STEP_NM", 130.0))
SIGMA_V_NM = 25.0
GAP_COST = float(os.environ.get("ML_GAP_COST", 1.0))
NO_LINK = float(os.environ.get("ML_NO_LINK", 9.0))
MAX_JUMP_NM = 300.0


def _velocity(xs, ys, fs):
    """nm per frame from a line through the last points against frames."""
    f = np.asarray(fs[-V_POINTS:], float)
    if len(f) < MIN_FOR_V or np.ptp(f) == 0:
        return None
    vx = np.polyfit(f, np.asarray(xs[-V_POINTS:]), 1)[0]
    vy = np.polyfit(f, np.asarray(ys[-V_POINTS:]), 1)[0]
    return vx, vy


def link_motion(x, y, frame, err, memory=8, min_length=5):
    """Track ids per point (-1 in none), linked with motion as above."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    x, y, frame = np.asarray(x, float), np.asarray(y, float), np.asarray(frame, np.int64)
    err = np.nan_to_num(np.asarray(err, float), nan=30.0)
    order = np.argsort(frame, kind="stable")
    tracks = []                      # lists of point indices
    open_ = []                       # track numbers with ends still open
    for t in np.unique(frame):
        pts = order[np.searchsorted(frame[order], t):np.searchsorted(frame[order], t, side="right")]
        open_ = [k for k in open_ if t - frame[tracks[k][-1]] <= memory + 1]
        if open_ and len(pts):
            px, py = x[pts], y[pts]
            tree = cKDTree(np.c_[px, py])
            cost = np.full((len(open_), len(pts)), np.inf)
            for i, k in enumerate(open_):
                tr = tracks[k]
                last = tr[-1]
                dt = t - frame[last]
                v = _velocity(x[tr], y[tr], frame[tr]) if len(tr) >= MIN_FOR_V else None
                preds = [(x[last], y[last])]
                if v is not None:
                    preds.append((x[last] + v[0] * dt, y[last] + v[1] * dt))
                step = (STEP_NM if v is not None else NEW_STEP_NM) ** 2 * dt
                vvar = (SIGMA_V_NM * dt) ** 2 if v is not None else 0.0
                reach = MAX_JUMP_NM + (np.hypot(*v) * dt if v is not None else 0.0)
                near = tree.query_ball_point((x[last], y[last]), reach)
                if not near:
                    continue
                near = np.asarray(near)
                s2 = err[last] ** 2 + err[pts[near]] ** 2 + step
                best = np.full(len(near), np.inf)
                for j, (qx, qy) in enumerate(preds):
                    d2 = (px[near] - qx) ** 2 + (py[near] - qy) ** 2
                    best = np.minimum(best, d2 / (s2 + (vvar if j == 1 else 0.0)))
                cost[i, near] = best + GAP_COST * (dt - 1)
            # unlinked ends and points cost NO_LINK: augment to a square problem
            n, m = cost.shape
            big = np.full((n + m, m + n), 1e9)
            big[:n, :m] = np.where(np.isfinite(cost) & (cost < NO_LINK), cost, 1e9)
            big[:n, m:] = np.where(np.eye(n) > 0, NO_LINK, 1e9)
            big[n:, :m] = np.where(np.eye(m) > 0, NO_LINK, 1e9)
            big[n:, m:] = 0.0
            r, c = linear_sum_assignment(big)
            linked_pts = set()
            for i, j in zip(r, c):
                if i < n and j < m and big[i, j] < NO_LINK:
                    tracks[open_[i]].append(pts[j])
                    linked_pts.add(j)
            new = [j for j in range(len(pts)) if j not in linked_pts]
        else:
            new = range(len(pts))
        for j in new:
            tracks.append([pts[j]])
            open_.append(len(tracks) - 1)
    tid = np.full(len(x), -1)
    n_id = 0
    for tr in tracks:
        if len(tr) >= min_length:
            n_id += 1
            tid[tr] = n_id
    return tid


def linked(g, memory):
    """`link_motion` per half and laser, in own frames, as `combine.linked`."""
    tid = np.full(len(g["x_nm"]), -1)
    group = g["camera_channel"] * 2 + g["frame"] % 2
    offset = 0
    for gr in np.unique(group):
        m = np.flatnonzero(group == gr)
        t = link_motion(g["x_nm"][m], g["y_nm"][m], g["frame"][m] // 2, g["xy_err_nm"][m], memory)
        tid[m] = np.where(t > 0, t + offset, -1)
        offset += max(int(t.max()), 0)
    return tid


def line(name, out):
    cells = [f"{out[ch]['recall_in_focus']:.2f} ({out[ch]['precision']:.2f}, impure "
             f"{out[ch]['impure_walker_tracks']}, per walker {out[ch]['tracks_per_called_walker']:.2f})"
             for ch in (0, 1)]
    print(f"   {name:24s} GFP {cells[0]}   far-red {cells[1]}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("ADMIT_FILTER", "loose")
    recipe = Path(sys.argv[1])
    std, low = combine._table(sys.argv[2]), combine._table(sys.argv[3])
    memories = [int(a) for a in sys.argv[4:]] or [8]
    sets = {"usual cutoff": admit.admitted(std, std, None)}
    if os.environ.get("KINESIN_ADMIT_THR"):
        thr = float(os.environ["KINESIN_ADMIT_THR"])
        pts = admit.path_points(recipe, "n40", [thr])[thr]
        sets[f"admitted (n40, {thr:g})"] = admit.admitted(std, low, pts)
    print(f"#### {recipe.name.split('.')[0]}: recall in focus (precision, impure walker tracks, tracks per walker)")
    for name, g in sets.items():
        print(f"  {name}")
        line("today's linker, memory 3", S.score(recipe, g, track_ids=combine.linked(g, 3)))
        for mem in memories:
            line(f"motion linker, memory {mem}", S.score(recipe, g, track_ids=linked(g, mem)))
