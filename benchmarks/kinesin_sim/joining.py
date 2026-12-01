"""Break and reglue: tracklets joined by their motion, against today's linker
(docs/tracking-joining-review.md §4-5, arms A - C).

* **A** -- today: *Link tracks*' simple linker, 300 nm, memory 3 own frames
  (`combine.linked`).
* **B** -- strict linking (`STRICT_JUMP_NM`, memory `STRICT_MEMORY`), each
  link cut where it was **ambiguous**: another candidate of the same lag, from
  the same end or to the same point, within `MARGIN_NM` of the chosen one's
  distance.  Tracklets only; scored as tracks of `MIN_LENGTH` or more.
* **C** -- B's tracklets **reglued**: one global assignment over every
  tracklet end and every later tracklet start within `MAX_GAP` own frames.
  A join costs the better of two chi^2 (2 dof):

  - *still*: the start's mean (first `K` points) against the end's mean (last
    `K`), variance sigma^2 (1/n_e + 1/n_s) + `Q_STILL` g;
  - *walking*: the start's line position against the end's line position
    carried on by the mean velocity of the two (each from a line through its
    `K` points, inverse-variance weighted), variance from both positions, g^2
    the velocity's and `Q_WALK` g; plus the two velocities' disagreement
    (chi^2 less its 2 dof, never below 0) where both have one,

  plus `GAP_COST` per own frame skipped; not joining costs `NO_JOIN`.  The
  assignment is solved per connected group of candidates (a dense square
  problem, as `motion_link.py`), and run `PASSES` times, the tracklets' ends
  measured again after each.  sigma is one per half: the tracklets' second
  differences in consecutive own frames, 1.4826 MAD / sqrt(6) -- the
  reported precisions are far too small on dim spots (`track_classes.py`).
* **A + reglue** -- C's regluing on A's tracks, nothing cut: does gap
  closing alone help?

All linking per half and laser in own frames (as `combine.linked`); tracks of
fewer than `MIN_LENGTH` localizations end as -1.  Scored by
`score_baseline.score` (recall, precision, impure tracks, the share of a
true walker's run covered, speed) plus the identity numbers it now reports:
fragments per in-focus true walker, the largest share of its walking fits in
one track, molecule switches per 100 tracks.  On movie 6: walkers per
100 um^2 against shuffled frames (`real_admit.walkers`' count).

    python benchmarks/kinesin_sim/joining.py base1|base2|slow1|real6 [ARM ...]
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import admit
import combine
import compare
import score_baseline as S

OUT = Path(os.environ.get("KINESIN_SIM_OUT", Path(tempfile.gettempdir()) / "kinesin_sim"))


def _env(name, default):
    return type(default)(os.environ.get("JOIN_" + name, default))


STRICT_JUMP_NM = _env("STRICT_JUMP_NM", 300.0)
STRICT_MEMORY = _env("STRICT_MEMORY", 1)
MARGIN_NM = _env("MARGIN_NM", 100.0)
MAX_GAP = _env("MAX_GAP", 20)
MAX_JOIN_NM = _env("MAX_JOIN_NM", 400.0)     # beyond the predicted travel
MAX_SPEED_NM = 120.0                          # per own frame, for the search only
K = _env("K", 8)
Q_STILL = _env("Q_STILL", 20.0) ** 2          # nm^2 per own frame
Q_WALK = _env("Q_WALK", 20.0) ** 2
Q_V = _env("Q_V", 10.0) ** 2                  # (nm / frame)^2: speeds differ a little
GAP_COST = _env("GAP_COST", 0.3)
NO_JOIN = _env("NO_JOIN", 9.0)
PASSES = _env("PASSES", 2)
MIN_PIECE = _env("MIN_PIECE", 3)              # shorter tracklets carry no direction: not joined
FILL_CHI2 = _env("FILL_CHI2", 0.0)            # a short piece's point taken into a join's gap (0: never)
MIN_LENGTH = 5
LAP_LIMIT = 1500
#: brightness in the join cost: the pieces' median log photons may differ by their spread per
#: localization over the pieces' lengths plus `Q_PH` (focus, bleaching); 0 switches it off
PHOTONS = _env("PHOTONS", 0)
Q_PH = _env("Q_PH", 0.3) ** 2
_PH = None          # photons of the points being linked, set by `by_group` / `real_walkers`
_VAR_LOG = None     # one localization's variance of log photons, set by `reglue`


# ------------------------------------------------------------------ tracklets
def strict_tracklets(x, y, f):
    """Point ids (every point in one, lone ones too): the simple linker, strict,
    each ambiguous link cut."""
    from smappy.tracking import link as L
    n = len(x)
    c = L.candidates(x, y, f, max_jump_nm=STRICT_JUMP_NM, memory=STRICT_MEMORY)
    nxt = L.link_simple(c, f, n) if len(c) else np.full(n, -1)
    a = np.flatnonzero(nxt >= 0)
    b = nxt[a]
    d_from = np.full(n, np.nan)
    d_from[a] = np.hypot(x[b] - x[a], y[b] - y[a])
    prev = np.full(n, -1)
    prev[b] = a
    lag_from = np.full(n, -1)
    lag_from[a] = f[b] - f[a]
    d = np.sqrt(c.d2)
    # from the same end, to another point of the chosen link's lag, nearly as near
    has = nxt[c.from_] >= 0
    amb_end = has & (c.to != nxt[c.from_]) & (c.lag == lag_from[c.from_]) \
        & (d <= d_from[c.from_] + MARGIN_NM)
    # to the same point, from another end of the chosen link's lag
    p = prev[c.to]
    has = p >= 0
    pp = np.maximum(p, 0)
    amb_point = has & (c.from_ != p) & (c.lag == lag_from[pp]) & (d <= d_from[pp] + MARGIN_NM)
    cut = np.zeros(n, bool)
    cut[c.from_[amb_end]] = True
    cut[p[amb_point]] = True
    nxt = np.where(cut, -1, nxt)
    tid, _ = L.track_ids(nxt, f, min_length=1)
    return tid


def sigma_of(tid, x, y, f):
    """One precision for all: second differences in consecutive frames, robust."""
    o = np.lexsort((f, tid))
    t, xs, ys, fs = tid[o], x[o], y[o], f[o]
    ok = (t[2:] == t[:-2]) & (t[1:-1] == t[:-2]) & (t[:-2] >= 0) \
        & (fs[1:-1] - fs[:-2] == 1) & (fs[2:] - fs[1:-1] == 1)
    dd = np.r_[(xs[2:] - 2 * xs[1:-1] + xs[:-2])[ok], (ys[2:] - 2 * ys[1:-1] + ys[:-2])[ok]]
    if len(dd) < 20:
        return 50.0
    return float(1.4826 * np.median(np.abs(dd - np.median(dd))) / np.sqrt(6))


def _side(t, x, y, at, s2):
    """What one end of a tracklet says: its mean and the mean's variance, its line's
    position at ``at`` and that position's variance, its velocity and variance."""
    n = len(t)
    mean = np.array([x.mean(), y.mean()])
    out = {"mean": mean, "var_mean": s2 / n, "pos": mean, "var_pos": s2 / n,
           "v": None, "var_v": np.inf, "n": n}
    stt = ((t - t.mean()) ** 2).sum()
    if n >= 3 and stt > 0:
        vx = ((t - t.mean()) * (x - x.mean())).sum() / stt
        vy = ((t - t.mean()) * (y - y.mean())).sum() / stt
        out["v"] = np.array([vx, vy])
        out["var_v"] = s2 / stt
        out["pos"] = mean + out["v"] * (at - t.mean())
        out["var_pos"] = s2 * (1 / n + (at - t.mean()) ** 2 / stt)
    return out


def ends_of(tid, x, y, f, s2):
    """Per tracklet: first and last frame, and what its end and start say."""
    o = np.lexsort((f, tid))
    o = o[tid[o] >= 0]
    ids, start, counts = np.unique(tid[o], return_index=True, return_counts=True)
    E = []
    for i, s, c in zip(ids, start, counts):
        rows = o[s:s + c]
        tl, tf = f[rows[-1]], f[rows[0]]
        last, first = rows[-K:], rows[:K]
        e = {"id": int(i), "t_end": int(tl), "t_start": int(tf),
             "end": _side(f[last].astype(float), x[last], y[last], tl, s2),
             "start": _side(f[first].astype(float), x[first], y[first], tf, s2)}
        if _PH is not None:
            e["end"]["log_ph"] = float(np.median(np.log(np.maximum(_PH[last], 1.0))))
            e["start"]["log_ph"] = float(np.median(np.log(np.maximum(_PH[first], 1.0))))
        E.append(e)
    return E


def join_cost(e, s, g, s2):
    """The cost of tracklet ``s`` continuing ``e`` after ``g`` own frames."""
    r = s["start"]["mean"] - e["end"]["mean"]
    chi_still = (r @ r) / (e["end"]["var_mean"] + s["start"]["var_mean"] + Q_STILL * g)
    best = chi_still
    ve, vs = e["end"]["v"], s["start"]["v"]
    if ve is not None or vs is not None:
        if ve is not None and vs is not None:
            w1, w2 = 1 / e["end"]["var_v"], 1 / s["start"]["var_v"]
            v = (w1 * ve + w2 * vs) / (w1 + w2)
            var_v = 1 / (w1 + w2)
            dv = ve - vs
            chi_v = max((dv @ dv) / (e["end"]["var_v"] + s["start"]["var_v"] + Q_V) - 2.0, 0.0)
        else:
            v, var_v = (ve, e["end"]["var_v"]) if ve is not None else (vs, s["start"]["var_v"])
            chi_v = 0.0
        r = s["start"]["pos"] - (e["end"]["pos"] + v * g)
        var = e["end"]["var_pos"] + s["start"]["var_pos"] + g * g * var_v + Q_WALK * g
        best = min(best, (r @ r) / var + chi_v)
    if PHOTONS and _VAR_LOG is not None and "log_ph" in e["end"]:
        d = e["end"]["log_ph"] - s["start"]["log_ph"]
        # the median's variance ~ pi/2 the mean's
        var = 1.57 * _VAR_LOG * (1 / e["end"]["n"] + 1 / s["start"]["n"]) + Q_PH
        best += max(d * d / var - 1.0, 0.0)
    return best + GAP_COST * (g - 1)


def reglue_once(tid, x, y, f, s2):
    """One global assignment of ends to later starts; the joined ids."""
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    E = [e for e in ends_of(tid, x, y, f, s2) if e["end"]["n"] >= MIN_PIECE
         and e["start"]["n"] >= MIN_PIECE]
    if len(E) < 2:
        return tid
    t_start = np.array([e["t_start"] for e in E])
    order = np.argsort(t_start, kind="stable")
    ts_sorted = t_start[order]
    start_xy = np.array([e["start"]["mean"] for e in E])
    ii, jj, cc = [], [], []
    for i, e in enumerate(E):
        lo = np.searchsorted(ts_sorted, e["t_end"] + 1)
        hi = np.searchsorted(ts_sorted, e["t_end"] + MAX_GAP, side="right")
        cand = order[lo:hi]
        if not len(cand):
            continue
        g = t_start[cand] - e["t_end"]
        speed = 0.0 if e["end"]["v"] is None else min(np.hypot(*e["end"]["v"]), MAX_SPEED_NM)
        dist = np.hypot(*(start_xy[cand] - e["end"]["mean"]).T)
        cand = cand[dist <= MAX_JOIN_NM + speed * g]
        for j in cand:
            if j == i:
                continue
            c = join_cost(e, E[j], int(E[j]["t_start"] - e["t_end"]), s2)
            if c < NO_JOIN:
                ii.append(i)
                jj.append(j)
                cc.append(c)
    if not ii:
        return tid
    ii, jj, cc = np.array(ii), np.array(jj), np.array(cc)
    m = len(E)
    # ends are nodes 0..m-1, starts m..2m-1
    graph = coo_matrix((np.ones(len(ii)), (ii, jj + m)), shape=(2 * m, 2 * m))
    _, comp = connected_components(graph, directed=False)
    succ = np.full(m, -1)
    for k in np.unique(comp[ii]):
        sel = np.flatnonzero(comp[ii] == k)
        ue, re_ = np.unique(ii[sel], return_inverse=True)
        us, rs = np.unique(jj[sel], return_inverse=True)
        n_e, n_s = len(ue), len(us)
        if n_e + n_s > LAP_LIMIT:            # greedy, cheapest first
            used_e, used_s = set(), set()
            for q in sel[np.argsort(cc[sel])]:
                if ii[q] not in used_e and jj[q] not in used_s:
                    succ[ii[q]] = jj[q]
                    used_e.add(ii[q])
                    used_s.add(jj[q])
            continue
        big = np.full((n_e + n_s, n_s + n_e), 1e9)
        big[re_, rs] = cc[sel]
        big[:n_e, n_s:] = np.where(np.eye(n_e) > 0, NO_JOIN, 1e9)
        big[n_e:, :n_s] = np.where(np.eye(n_s) > 0, NO_JOIN, 1e9)
        big[n_e:, n_s:] = 0.0
        r, c = linear_sum_assignment(big)
        for a, b in zip(r, c):
            if a < n_e and b < n_s and big[a, b] < NO_JOIN:
                succ[ue[a]] = us[b]
    # chains of tracklets -> new ids (no cycles: a start is always later than its end)
    has_pred = np.zeros(m, bool)
    has_pred[succ[succ >= 0]] = True
    new = np.empty(m, np.int64)
    for k, i in enumerate(np.flatnonzero(~has_pred)):
        j = i
        while j >= 0:
            new[j] = k
            j = succ[j]
    lookup = np.arange(int(tid.max()) + 1)
    lookup[[e["id"] for e in E]] = new + int(tid.max()) + 1
    joined = np.where(tid >= 0, lookup[np.maximum(tid, 0)], -1)
    joins = [(E[a], E[b]) for a, b in enumerate(succ) if b >= 0]
    return fill(joined, joins, tid, x, y, f, s2)


def fill(joined, joins, tid, x, y, f, s2):
    """Points of short tracklets (fewer than MIN_PIECE) in a join's gap, within FILL_CHI2 of
    the straight line between the two sides at their frame, taken into the joined track --
    only where one join claims the point."""
    counts = np.bincount(np.maximum(tid, 0), minlength=int(tid.max()) + 1)
    short = (tid >= 0) & (counts[np.maximum(tid, 0)] < MIN_PIECE)
    rows = np.flatnonzero(short)
    if not len(rows) or not joins or FILL_CHI2 <= 0:
        return joined
    claims = {}
    for e, s in joins:
        t0, t1 = e["t_end"], s["t_start"]
        if t1 - t0 < 2:
            continue
        cand = rows[(f[rows] > t0) & (f[rows] < t1)]
        if not len(cand):
            continue
        a = (f[cand] - t0) / (t1 - t0)
        p0, p1 = e["end"]["pos"], s["start"]["pos"]
        px = p0[0] + a * (p1[0] - p0[0])
        py = p0[1] + a * (p1[1] - p0[1])
        var = s2 + (1 - a) * e["end"]["var_pos"] + a * s["start"]["var_pos"] \
            + Q_WALK * np.minimum(f[cand] - t0, t1 - f[cand])
        chi = ((x[cand] - px) ** 2 + (y[cand] - py) ** 2) / var
        target = joined[tid == e["id"]][0]
        for r_ in cand[chi < FILL_CHI2]:
            claims.setdefault(r_, set()).add(target)
    out = joined.copy()
    for r_, targets in claims.items():
        if len(targets) == 1:
            out[r_] = next(iter(targets))
    return out


def log_photon_variance(tid, f):
    """One localization's variance of log photons within a tracklet: consecutive points'
    differences, robust, halved."""
    o = np.lexsort((f, tid))
    same = (tid[o][1:] == tid[o][:-1]) & (tid[o][1:] >= 0)
    lp = np.log(np.maximum(_PH[o], 1.0))
    d = np.diff(lp)[same]
    if len(d) < 20:
        return None
    return float((1.4826 * np.median(np.abs(d - np.median(d)))) ** 2 / 2)


def reglue(tid, x, y, f):
    global _VAR_LOG
    s2 = sigma_of(tid, x, y, f) ** 2
    _VAR_LOG = log_photon_variance(tid, f) if (PHOTONS and _PH is not None) else None
    for _ in range(PASSES):
        tid = reglue_once(tid, x, y, f, s2)
    return tid


def _filled(tid, x, y, f):
    global FILL_CHI2
    old, FILL_CHI2 = FILL_CHI2, FILL_CHI2 or 6.0
    try:
        return reglue(tid, x, y, f)
    finally:
        FILL_CHI2 = old


def _with_photons(tid, x, y, f):
    global PHOTONS
    old, PHOTONS = PHOTONS, 1
    try:
        return reglue(tid, x, y, f)
    finally:
        PHOTONS = old


def final_ids(tid):
    """Ids of tracks with MIN_LENGTH or more points, 1.., others -1."""
    ok = tid >= 0
    _, inv, counts = np.unique(tid[ok], return_inverse=True, return_counts=True)
    keep = counts >= MIN_LENGTH
    num = np.where(keep, np.cumsum(keep), -1)
    out = np.full(len(tid), -1)
    out[ok] = num[inv]
    return out


# ------------------------------------------------------------------ the arms
def by_group(g, fn):
    """``fn(x, y, own_frame)`` per half and laser; ids made unique."""
    tid = np.full(len(g["x_nm"]), -1)
    group = g["camera_channel"] * 2 + g["frame"] % 2
    offset = 0
    global _PH
    for gr in np.unique(group):
        m = np.flatnonzero(group == gr)
        _PH = g["photons"][m].astype(float)
        t = fn(g["x_nm"][m].astype(float), g["y_nm"][m].astype(float),
               (g["frame"][m] // 2).astype(np.int64))
        tid[m] = np.where(t >= 0, t + offset, -1)
        offset += int(t.max()) + 1 if (t >= 0).any() else 0
    return tid


def today(x, y, f):
    from smappy.tracking.link import link_tracks
    tid, _ = link_tracks(x, y, f, max_jump_nm=300.0, memory=3, min_length=1)
    return tid


ARMS = {
    "A": lambda x, y, f: final_ids(today(x, y, f)),
    "B": lambda x, y, f: final_ids(strict_tracklets(x, y, f)),
    "C": lambda x, y, f: final_ids(reglue(strict_tracklets(x, y, f), x, y, f)),
    "A+reglue": lambda x, y, f: final_ids(reglue(today(x, y, f), x, y, f)),
    "C+photons": lambda x, y, f: final_ids(_with_photons(strict_tracklets(x, y, f), x, y, f)),
    "C+fill": lambda x, y, f: final_ids(_filled(strict_tracklets(x, y, f), x, y, f)),
}


def line(name, out):
    cells = []
    for ch in (0, 1):
        s = out[ch]
        cells.append(f"{s['recall_in_focus']:.2f} ({s['precision']:.2f}) frag {s['fragments_per_walker_mean']:.2f} "
                     f"best {s['best_share_median']:.2f} cov {s['covered_share_median'] or 0:.2f} "
                     f"sw {s['switches_per_100_tracks']:.0f} imp {s['impure_walker_tracks']} "
                     f"v {s['speed_ratio_median'] or 0:.2f} pause {s['own_pause_fits_kept']}/"
                     f"{s['own_pause_fits']} stuck-on {s['foreign_stuck_at_ends']}+"
                     f"{s['foreign_stuck_inside']}/{s['walker_tracks']}")
    print(f"  {name:10s} GFP {cells[0]} | far-red {cells[1]}", flush=True)


def real_walkers(g, fn, shuffle=False):
    """Walkers per 100 um^2 inside each half's circle, movie 6 (`real_admit.walkers`)."""
    out = {}
    for ch, (cx, cy, r) in compare.CIRCLES.items():
        m = (g["camera_channel"] == ch) & (np.hypot(g["x_nm"] / S.PX - cx, g["y_nm"] / S.PX - cy) <= r)
        rows = np.flatnonzero(m)
        f = (g["frame"][rows] // 2).astype(np.int64)
        if shuffle:
            f = np.random.default_rng(0).permutation(int(f.max()) + 1)[f]
        x, y = g["x_nm"][rows].astype(float), g["y_nm"][rows].astype(float)
        global _PH
        _PH = g["photons"][rows].astype(float)
        tid = fn(x, y, f)
        if S.WALK_TEST == "classify":
            _, walk = S.classified_walkers(tid, x, y, f, g["xy_err_nm"][rows])
        else:
            _, walk = S.walking_of(tid, x, y, f)
        out[ch] = 100 * len(walk) / (np.pi * (r * S.PX / 1000) ** 2)
    return out


if __name__ == "__main__":
    name = sys.argv[1]
    arms = sys.argv[2:] or list(ARMS)
    std = combine._table(str(OUT / f"{name}_dyn40_c1.2.locs.hdf5"))
    g = admit.admitted(std, std, None)
    print(f"#### {name}: {len(g['x_nm'])} passing fits; margin {MARGIN_NM:g}, no-join {NO_JOIN:g}, "
          f"gap cost {GAP_COST:g}, max gap {MAX_GAP}", flush=True)
    results = {}
    if name == "real6":
        for arm in arms:
            w, ws = real_walkers(g, ARMS[arm]), real_walkers(g, ARMS[arm], shuffle=True)
            results[arm] = {"walkers": w, "shuffled": ws}
            print(f"  {arm:10s} walkers /100 um2 GFP {w[0]:.1f} ({ws[0]:.1f}) | far-red "
                  f"{w[1]:.1f} ({ws[1]:.1f})", flush=True)
    else:
        print("  in-focus recall (precision) frag = tracks per true walker, best = its largest share "
              "in one track, cov = run covered, sw = switches /100 tracks, imp = impure walker "
              "tracks, v = speed fit/true, pause = own pause fits in the walker's main track, "
              "stuck-on = walker tracks holding another molecule's stuck fits at the ends + inside / "
              "walker tracks")
        recipe = OUT / f"{name}.sim.yaml"
        for arm in arms:
            out = S.score(recipe, g, track_ids=by_group(g, ARMS[arm]))
            for s in out.values():
                s.pop("errors", None)
                s.pop("walker_stage_by_mol", None)
            results[arm] = out
            line(arm, out)
    tag = os.environ.get("JOIN_TAG", "")
    with open(OUT / f"{name}_joining{tag}.json", "w") as fh:
        json.dump(results, fh, indent=1, default=float)
