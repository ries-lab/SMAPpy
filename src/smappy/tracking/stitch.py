"""Tracklets joined into tracks by one global assignment (docs/tracking-network-plan.md §9).

The offset linker (`offsets.link_by_offsets`) decides frame by frame, and in the kinesin movies it ends a walker
three to four times: where the network's state flickers between still and moving (the layers part it), where an
offset's tail misses its gate, at a missed detection.  The pieces are pure -- one molecule each -- so the cure is
not a looser frame-to-frame rule but a second step over the pieces, as u-track closes gaps after linking
(Jaqaman et al. 2008): every end of a tracklet against every start of another a few frames later, one cost each,
and one assignment over all of them, an end free to stay an end.

**The cost** of tracklet j continuing tracklet i, a negative log-likelihood in four parts:

* *position*: j's start against i's end carried forward by i's velocity, and i's end against j's start carried back
  by j's -- the network's offsets give both velocities (``-offset`` per own frame, averaged over the ``k`` nearest
  localizations); the variance grows with the gap ``dt`` as ``2 s_loc^2 + (s_v dt)^2 + D dt``: the positions' error,
  the velocity's and a diffusive allowance;
* *state*: the network's still / walking / diffusing probabilities at i's end and j's start, through a transition
  matrix that lets a walker pause (walk -> still -> walk) but makes a walker turning diffuser expensive;
* *direction*: for two walking ends, the angle between their velocities (a kinesin keeps its microtubule);
* *brightness*: the log ratio of their photons (a molecule keeps its brightness over a few frames);

plus ``gap_cost`` per skipped frame.  A link is made only if it is cheaper than ``max_cost`` -- the price of leaving
an end unlinked -- and the assignment maximises the total saving (each end and each start used once), solved per
connected group of candidates as `offsets._assign` does.  Every tracklet -- moving or still, and a lone
localization too -- takes part, so a pause (a still piece between two walking ones) is joined in the same step.
The jump and turn cut (`cut.cut_tracks`) runs after it and takes apart what was joined wrongly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: state order of the probabilities: still, walking, diffusing
TRANSITION = np.array([[0.80, 0.15, 0.05],      # from still
                       [0.15, 0.80, 0.05],      # from walking: a pause is cheap, diffusing is not
                       [0.05, 0.05, 0.90]])     # from diffusing


@dataclass
class StitchOptions:
    max_gap: int = 5             # own frames between an end and a start, at most
    k: int = 3                   # localizations at each end averaged for velocity, state and photons
    loc_sigma: float = 0.25      # px, a position's error where the table has none
    diffusion: float = 0.05      # px^2 per frame, the allowance for motion the velocity does not predict
    vel_floor: float = 0.1       # px per frame, the velocity's sigma at least
    direction: float = 2.0       # weight of 1 - cos(angle) between walking ends
    photons_sigma: float = 0.5   # natural log units
    gap_cost: float = 1.0        # per skipped frame
    max_cost: float = 8.0        # an end stays an end above this
    lone: bool = False           # lone localizations take part, as tracklets of one
    min_len: int = 2             # tracklets shorter than this take no part
    max_diff: float = 1.0        # an end diffusing more probably than this is not joined (1: no limit)
    min_walk: float = 0.0        # at least one of the two ends walking this probably (0: no limit)


def _ends(order, starts, counts, frame, x, y, vx, vy, svx, svy, state, logph, k, first):
    """Per tracklet, the frame, position, velocity (and its sigma), state and log photons at its start
    (``first``) or end."""
    n = len(starts)
    out = {key: np.zeros(n) for key in ("f", "x", "y", "vx", "vy", "sv", "ph")}
    out["state"] = np.zeros((n, 3))
    for t, (s, c) in enumerate(zip(starts, counts)):
        rows = order[s:s + c]
        pick = rows[:k] if first else rows[-k:]
        r = rows[0] if first else rows[-1]
        out["f"][t], out["x"][t], out["y"][t] = frame[r], x[r], y[r]
        out["vx"][t], out["vy"][t] = np.mean(vx[pick]), np.mean(vy[pick])
        out["sv"][t] = np.sqrt(np.mean(svx[pick] ** 2 + svy[pick] ** 2) / 2 / len(pick))
        out["state"][t] = state[pick].mean(0)
        out["ph"][t] = np.mean(logph[pick])
    return out


def stitch(tid, frame, x, y, cues: dict, *, photons=None, loc_err=None, options: StitchOptions = None,
           debug: dict = None):
    """New track ids: the tracklets ``tid`` (-1: a lone localization, its own tracklet here) joined by the
    module's rule.  ``frame`` own frames; ``x``, ``y`` and the offsets in pixels; ``cues`` the network's columns
    by name (``off_dx_px``, ``off_dy_px``, ``off_sx_px``, ``off_sy_px``, ``p_still``, ``p_walk``, ``p_diff``);
    ``photons`` per localization (optional); ``loc_err`` the positions' error in pixels (optional)."""
    from scipy.spatial import cKDTree

    from .offsets import SIGMA_FLOOR
    o = options or StitchOptions()
    tid = np.asarray(tid, np.int64).copy()
    frame = np.asarray(frame, np.int64)
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(tid)
    if not n:
        return tid
    lone = tid < 0
    tid[lone] = (tid.max() + 1 if (~lone).any() else 0) + np.arange(lone.sum())
    _, inv0, cnt0 = np.unique(tid, return_inverse=True, return_counts=True)
    part = (cnt0[inv0] >= o.min_len) | (lone & o.lone)
    vx = -np.nan_to_num(np.asarray(cues["off_dx_px"], float))
    vy = -np.nan_to_num(np.asarray(cues["off_dy_px"], float))
    svx = np.maximum(np.nan_to_num(np.asarray(cues["off_sx_px"], float), nan=1.0), SIGMA_FLOOR)
    svy = np.maximum(np.nan_to_num(np.asarray(cues["off_sy_px"], float), nan=1.0), SIGMA_FLOOR)
    state = np.c_[[np.nan_to_num(np.asarray(cues[c], float), nan=1 / 3) for c in ("p_still", "p_walk", "p_diff")]].T
    state = state / np.maximum(state.sum(1, keepdims=True), 1e-9)
    logph = np.log(np.maximum(np.asarray(photons, float), 1.0)) if photons is not None else np.zeros(n)
    err = np.full(n, o.loc_sigma) if loc_err is None else np.nan_to_num(np.asarray(loc_err, float), nan=o.loc_sigma)

    order = np.lexsort((frame, tid))
    ids, starts, counts = np.unique(tid[order], return_index=True, return_counts=True)
    head = _ends(order, starts, counts, frame, x, y, vx, vy, svx, svy, state, logph, o.k, True)
    tail = _ends(order, starts, counts, frame, x, y, vx, vy, svx, svy, state, logph, o.k, False)
    e_head = err[order[starts]]
    e_tail = err[order[starts + counts - 1]]
    takes = part[order[starts]]

    # candidates: an end (tail of i) with a start (head of j) 1 .. max_gap frames later, within a reach the motion
    # allows -- a k-d tree per gap, on the starts
    reach_v = np.maximum(np.hypot(tail["vx"], tail["vy"]), 0.0)
    ia, ib, cost = [], [], []
    for dt in range(1, o.max_gap + 1):
        js = np.flatnonzero(np.isin(head["f"], tail["f"] + dt))
        if not len(js):
            continue
        tree = cKDTree(np.c_[head["x"][js], head["y"][js]])
        for i in np.flatnonzero(np.isin(tail["f"] + dt, head["f"][js])):
            px, py = tail["x"][i] + tail["vx"][i] * dt, tail["y"][i] + tail["vy"][i] * dt
            sv = max(tail["sv"][i], o.vel_floor)
            s2 = 2 * max(e_tail[i], o.loc_sigma) ** 2 + (sv * dt) ** 2 + o.diffusion * dt
            reach = 4.0 * np.sqrt(s2) + 0.5 * reach_v[i] * dt
            if not takes[i]:
                continue
            for jj in tree.query_ball_point([px, py], reach):
                j = js[jj]
                if j == i or not takes[j] or head["f"][j] != tail["f"][i] + dt:
                    continue
                if (tail["state"][i][2] > o.max_diff or head["state"][j][2] > o.max_diff
                        or max(tail["state"][i][1], head["state"][j][1]) < o.min_walk):
                    continue
                # forward from i, backward from j
                r1 = (head["x"][j] - px) ** 2 + (head["y"][j] - py) ** 2
                svj = max(head["sv"][j], o.vel_floor)
                s2j = 2 * max(e_head[j], o.loc_sigma) ** 2 + (svj * dt) ** 2 + o.diffusion * dt
                bx, by = head["x"][j] - head["vx"][j] * dt, head["y"][j] - head["vy"][j] * dt
                r2 = (tail["x"][i] - bx) ** 2 + (tail["y"][i] - by) ** 2
                c = 0.25 * (r1 / s2 + r2 / s2j) + 0.5 * np.log(s2 * s2j) / 2
                # state
                c += -np.log(max(tail["state"][i] @ TRANSITION @ head["state"][j], 1e-6))
                # direction, both walking and moving clearly
                vi = np.array([tail["vx"][i], tail["vy"][i]])
                vj = np.array([head["vx"][j], head["vy"][j]])
                ni, nj = np.hypot(*vi), np.hypot(*vj)
                if (tail["state"][i][1] > 0.5 and head["state"][j][1] > 0.5 and ni > 2 * sv and nj > 2 * svj):
                    c += o.direction * (1 - vi @ vj / (ni * nj))
                # brightness
                if photons is not None:
                    c += 0.5 * ((tail["ph"][i] - head["ph"][j]) / o.photons_sigma) ** 2
                c += o.gap_cost * (dt - 1)
                if debug is not None:
                    debug.setdefault("all", []).append((int(ids[i]), int(ids[j]), dt, c, 0.25 * (r1 / s2 + r2 / s2j),
                                                       -np.log(max(tail["state"][i] @ TRANSITION @ head["state"][j],
                                                                   1e-6))))
                if c < o.max_cost:
                    ia.append(i)
                    ib.append(j)
                    cost.append(c)
    if not ia:
        return _renumber(tid, lone)
    ia, ib, cost = np.asarray(ia), np.asarray(ib), np.asarray(cost)
    # maximum saving: the assignment over costs ``c - max_cost`` (all negative), an end left alone costs 0
    pairs = _assign_saving(len(ids), ia, ib, cost - o.max_cost)
    if debug is not None:
        debug["made"] = [(int(ids[a]), int(ids[b])) for a, b in pairs]
    parent = np.arange(len(ids))
    for a, b in pairs:                    # tail of tracklet a joined to head of tracklet b: b's root is a's root
        parent[b] = a

    def root(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t
    roots = np.array([root(t) for t in range(len(ids))])
    new = np.empty(n, np.int64)
    new[order] = np.repeat(ids[roots], counts)
    return _renumber(new, None)


def _assign_saving(n, ia, ib, gain_cost):
    """Pairs (a, b) with each a and each b used at most once, minimising the summed ``gain_cost`` (all negative):
    a pair not made costs 0, so leaving an end unlinked is always allowed.  Solved per connected group of
    candidates on its own dense matrix, non-candidates at 0 (`offsets._assign` fills them with a large cost
    instead, which buys more pairs over cheaper ones -- right for frame-to-frame linking, not here)."""
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    graph = coo_matrix((np.ones(len(ia)), (ia, n + ib)), shape=(2 * n, 2 * n))
    _, label = connected_components(graph, directed=False)
    comp = label[ia]
    order = np.argsort(comp, kind="stable")
    out = []
    for links in np.split(order, np.flatnonzero(np.diff(comp[order])) + 1):
        aa, ra = np.unique(ia[links], return_inverse=True)
        bb, rb = np.unique(ib[links], return_inverse=True)
        if len(aa) * len(bb) > 250_000:          # too large for the cubic solver: the cheapest first
            used_a, used_b = set(), set()
            for k in links[np.argsort(gain_cost[links], kind="stable")]:
                if ia[k] not in used_a and ib[k] not in used_b:
                    used_a.add(ia[k]); used_b.add(ib[k])
                    out.append((int(ia[k]), int(ib[k])))
            continue
        m = np.zeros((len(aa), len(bb)))
        real = np.zeros_like(m, bool)
        m[ra, rb] = gain_cost[links]
        real[ra, rb] = True
        i, j = linear_sum_assignment(m)
        out.extend((int(aa[u]), int(bb[v])) for u, v in zip(i, j) if real[u, v])
    return out


def _renumber(tid, lone):
    """Ids 0 .. m - 1; a track of one localization is no track (-1)."""
    _, inv, cnt = np.unique(tid, return_inverse=True, return_counts=True)
    out = np.where(cnt[inv] >= 2, inv, -1)
    return out


def fill_gaps(tid, frame, x, y, candidate, err, *, gate: float = 3.0, max_gap: int = 2):
    """Track ids with each track's missing frames (gaps of at most ``max_gap`` own frames inside it) filled by a
    ``candidate`` localization (one not in a track: the still ones, before the still layer is linked) where the
    track puts the molecule -- the straight line between its localizations on either side of the gap -- within
    ``gate`` times ``err`` (the positions' error, per row, both ends' and the candidate's added in quadrature).
    Each candidate fills at most one gap, the nearest first.

    The network calls a walker still now and then; linked apart, those localizations made a still track running
    beside the walker's moving one, interleaved with it, and the walker broke at every such flicker -- most of the
    breaks on Nestor's movies (docs/tracking-network-plan.md §9).  Filled here, they stay with their walker; a
    stuck molecule a walker passes is not taken unless the walker's own localization is missing in that frame and
    the stuck one lies on its line."""
    from scipy.spatial import cKDTree
    tid = np.asarray(tid, np.int64).copy()
    frame = np.asarray(frame, np.int64)
    cand = np.flatnonzero(np.asarray(candidate, bool) & (tid < 0))
    if not len(cand):
        return tid
    rows = np.flatnonzero(tid >= 0)
    o = rows[np.lexsort((frame[rows], tid[rows]))]
    same = tid[o][1:] == tid[o][:-1]
    gap = frame[o][1:] - frame[o][:-1]
    k = np.flatnonzero(same & (gap >= 2) & (gap <= max_gap + 1))
    if not len(k):
        return tid
    a, b = o[k], o[k + 1]
    # one request per missing frame: (track, frame, predicted x, y, sigma)
    req_t, req_f, req_x, req_y, req_s = [], [], [], [], []
    for ra, rb in zip(a, b):
        fa, fb = frame[ra], frame[rb]
        for f in range(fa + 1, fb):
            w = (f - fa) / (fb - fa)
            req_t.append(tid[ra]); req_f.append(f)
            req_x.append(x[ra] + w * (x[rb] - x[ra])); req_y.append(y[ra] + w * (y[rb] - y[ra]))
            req_s.append(np.sqrt(err[ra] ** 2 + err[rb] ** 2))
    req_t, req_f = np.asarray(req_t), np.asarray(req_f)
    req_x, req_y, req_s = np.asarray(req_x), np.asarray(req_y), np.asarray(req_s)
    cf = frame[cand]
    links = []
    for f in np.unique(req_f):
        c = cand[cf == f]
        if not len(c):
            continue
        q = np.flatnonzero(req_f == f)
        tree = cKDTree(np.c_[x[c], y[c]])
        for qi in q:
            for j in tree.query_ball_point([req_x[qi], req_y[qi]], gate * np.sqrt(req_s[qi] ** 2 + err[c].max() ** 2)):
                d = np.hypot(x[c[j]] - req_x[qi], y[c[j]] - req_y[qi]) / np.sqrt(req_s[qi] ** 2 + err[c[j]] ** 2)
                if d <= gate:
                    links.append((d, qi, c[j]))
    used_q, used_c = set(), set()
    for d, qi, cj in sorted(links):
        if qi in used_q or cj in used_c:
            continue
        used_q.add(qi); used_c.add(cj)
        tid[cj] = req_t[qi]
    return tid
