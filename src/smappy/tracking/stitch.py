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


def _line(t, x, y, w):
    """Weighted straight-line fit of x(t), y(t): chi^2 and the number of points (w = 1 / sigma^2)."""
    sw = w.sum()
    tm = (w * t).sum() / sw
    dt = t - tm
    stt = (w * dt * dt).sum()
    chi = 0.0
    for v in (x, y):
        vm = (w * v).sum() / sw
        b = (w * dt * (v - vm)).sum() / stt if stt > 0 else 0.0
        r = v - vm - b * dt
        chi += (w * r * r).sum()
    return chi


@dataclass
class LineOptions:
    k: int = 8                   # localizations of each piece next to the junction
    max_gap: int = 5             # own frames between the pieces, at most
    max_overlap: int = 10        # own frames the pieces may overlap, at most
    reach: float = 4.0           # px: the pieces' nearest localizations at most this far apart
    max_extra: float = 13.3      # chi^2 one line costs over two (4 parameters fewer; p = 0.01)
    max_chi_dof: float = 4.0     # the joint line's chi^2 per degree of freedom, at most (diffusers fail it)
    loc_sigma: float = 0.25      # px, where the table gives no error
    floor: float = 0.1           # px, no error below this (the motion within a frame, the model's)
    min_walk: float = 0.0        # both pieces' mean p_walk at least this (0: any piece; a still one onto a walker is
                                 # a pause join, which the two-cell overlay found the riskiest)


def stitch_lines(tid, frame, x, y, *, loc_err=None, p_walk=None, options: LineOptions = None):
    """Track ids with pieces joined where x(t) and y(t) of both, near their junction, lie on one straight line:
    no jump, no turn, residuals as small as each piece's own (Jonas, 2026-12-05).  The pieces may overlap in time
    -- the network's flicker leaves a walker as two interleaved tracks -- so long as, in a frame both have, they
    agree; the merged track keeps one localization per frame, the nearer the line (the other leaves the track).
    One global assignment on the chi^2 the joint line costs over two separate ones."""
    from scipy.spatial import cKDTree
    o = options or LineOptions()
    tid = np.asarray(tid, np.int64).copy()
    frame = np.asarray(frame, np.int64)
    x, y = np.asarray(x, float), np.asarray(y, float)
    err = np.full(len(x), o.loc_sigma) if loc_err is None else np.nan_to_num(np.asarray(loc_err, float),
                                                                             nan=o.loc_sigma)
    w_all = 1.0 / np.maximum(err, o.floor) ** 2
    rows = np.flatnonzero(tid >= 0)
    if not len(rows):
        return tid
    order = rows[np.lexsort((frame[rows], tid[rows]))]
    ids, starts, counts = np.unique(tid[order], return_index=True, return_counts=True)
    first = order[starts]
    last = order[starts + counts - 1]
    f0, f1 = frame[first], frame[last]
    members = [order[s:s + c] for s, c in zip(starts, counts)]
    tree = cKDTree(np.c_[x[order], y[order]])
    piece_of = np.repeat(np.arange(len(ids)), counts)
    walks = np.ones(len(ids), bool)
    if p_walk is not None and o.min_walk > 0:
        pw = np.nan_to_num(np.asarray(p_walk, float))
        walks = np.array([pw[m].mean() >= o.min_walk for m in members])
    ia, ib, cost = [], [], []
    for i in range(len(ids)):
        if not walks[i]:
            continue
        mi = members[i]
        # pieces with a localization near i's last k, starting after i starts and ending after i ends
        near = set()
        for r in mi[-o.k:]:
            near.update(piece_of[tree.query_ball_point([x[r], y[r]], o.reach)].tolist())
        for j in near:
            if j == i or f0[j] <= f0[i] or f1[j] <= f1[i] or not walks[j]:
                continue
            if f0[j] > f1[i] + o.max_gap + 1 or f0[j] < f1[i] - o.max_overlap:
                continue
            mj = members[j]
            a = mi[frame[mi] < f0[j]][-o.k:]                 # i before j starts
            a_ov = mi[frame[mi] >= f0[j]]                    # i while j runs
            b = mj[frame[mj] <= f1[i]]                       # j while i runs
            b_after = mj[frame[mj] > f1[i]][:o.k]
            pa = np.r_[a, a_ov]
            pb = np.r_[b, b_after][:max(o.k, len(b))]
            if len(pa) < 3 or len(pb) < 3:
                continue
            # frames both have: the same molecule only if they agree
            common = np.intersect1d(frame[a_ov], frame[b])
            if len(common):
                ra = a_ov[np.isin(frame[a_ov], common)]
                rb = b[np.isin(frame[b], common)]
                ra, rb = ra[np.argsort(frame[ra])], rb[np.argsort(frame[rb])]
                d = np.hypot(x[ra] - x[rb], y[ra] - y[rb]) / np.hypot(err[ra], err[rb]).clip(o.floor)
                if (d > 3).any():
                    continue
            u = np.r_[pa, pb]
            t = frame[u].astype(float)
            chi_j = _line(t, x[u], y[u], w_all[u])
            chi_a = _line(frame[pa].astype(float), x[pa], y[pa], w_all[pa])
            chi_b = _line(frame[pb].astype(float), x[pb], y[pb], w_all[pb])
            extra = chi_j - chi_a - chi_b
            dof = 2 * len(u) - 4
            if extra < o.max_extra and chi_j / max(dof, 1) < o.max_chi_dof:
                ia.append(i)
                ib.append(j)
                cost.append(extra)
    if not ia:
        return tid
    pairs = _assign_saving(len(ids), np.asarray(ia), np.asarray(ib), np.asarray(cost) - o.max_extra)
    parent = np.arange(len(ids))
    for a_, b_ in pairs:
        parent[b_] = a_

    def root(t_):
        while parent[t_] != t_:
            parent[t_] = parent[parent[t_]]
            t_ = parent[t_]
        return t_
    roots = np.array([root(t_) for t_ in range(len(ids))])
    tid[order] = np.repeat(ids[roots], counts)
    return _one_per_frame(tid, frame, x, y, order)


@dataclass
class SegmentOptions:
    k: int = 8                   # localizations of each segment next to the junction
    max_gap: int = 5             # own frames between moving segments, at most
    still_gap: int = 10          # own frames between still segments, at most
    max_overlap: int = 10        # own frames two walking segments may overlap, at most
    reach: float = 6.0           # px: the candidates' search radius around a segment's end
    walk_extra: float = 13.3     # walking: chi^2 one line costs over two, at most (4 parameters fewer; p = 0.01)
    walk_chi_dof: float = 4.0    # walking: the joint line's chi^2 per degree of freedom, at most
    jump_chi: float = 9.2        # diffusing: the joining jump's chi^2 (2 dof; p = 0.01), at most
    ratio: float = 4.0           # diffusing: the two segments' jump variances at most this far apart
    still_chi: float = 9.2       # still: the two places' chi^2 (2 dof), at most
    switch_chi: float = 9.2      # walking <-> still (a pause): the still place's chi^2 off the walker's line
    switch_cost: float = 3.0     # walking <-> still: the prior against a change of state, in chi^2
    gap_cost: float = 1.0        # per own frame missing beyond the first, in chi^2
    loc_sigma: float = 0.25      # px, where the table gives no error
    floor: float = 0.1           # px, no error below this


STILL, WALK, DIFF = 0, 1, 2


def _segment_model(t, x, y, err, o):
    """A segment's own numbers: line residual variance (per axis), jump variance per frame (per axis, the
    localization error's 2 sigma^2 included), scatter about its mean (per axis), its error^2."""
    s2 = float(np.mean(np.maximum(err, o.floor) ** 2))
    n = len(t)
    out = {"n": n, "err2": s2, "mean": (x.mean(), y.mean())}
    if n >= 3:
        w = np.full(n, 1.0 / s2)
        out["line_var"] = max(_line(t.astype(float), x, y, w) * s2 / max(2 * n - 4, 1), s2)
    if n >= 2:
        dt = np.maximum(np.diff(t), 1)
        out["jump_var"] = float(np.mean((np.diff(x) ** 2 + np.diff(y) ** 2) / (2 * dt)))
        out["scatter"] = max(float((x.var() + y.var()) / 2), s2)
    return out


def stitch_segments(tid, frame, x, y, cues: dict, *, loc_err=None, options: SegmentOptions = None):
    """Track ids with over-segmented tracks joined, every possible connection scored by the model the two
    segments' states call for (Jonas, 2026-12-05): start from short pieces one is sure of, look at all the ways
    they could connect, and keep the connections the priors and the data make likely.

    * **walking - walking**: one straight line through both near the junction, no jump, no turn -- the extra chi^2
      of one line over two (`stitch_lines`'s test); the pieces may overlap in time if they agree where they do.
    * **diffusing - diffusing**: the jump across the gap must be one the segments' own jumps make likely -- its
      variance ``2 D dt + 2 sigma^2`` with ``2 D`` from both segments' jumps -- and those jump sizes alike (within
      ``ratio``); end to start only.
    * **still - still**: the same place (the two means within their scatter), across a longer gap.
    * **walking - still** (a pause, or a start): the still place on the walker's line where the walker would be,
      with a prior cost for the change of state.  Diffusing is never joined to another state.

    The state is the network's, each segment's mean ``p_still`` / ``p_walk`` / ``p_diff``.  Each candidate costs its
    chi^2 less its threshold, plus the gap and the switch; one global assignment keeps the cheapest set."""
    from scipy.spatial import cKDTree
    o = options or SegmentOptions()
    tid = np.asarray(tid, np.int64).copy()
    frame = np.asarray(frame, np.int64)
    x, y = np.asarray(x, float), np.asarray(y, float)
    err = np.full(len(x), o.loc_sigma) if loc_err is None else np.nan_to_num(np.asarray(loc_err, float),
                                                                             nan=o.loc_sigma)
    err = np.maximum(err, o.floor)
    w_all = 1.0 / err ** 2
    rows = np.flatnonzero(tid >= 0)
    if not len(rows):
        return tid
    order = rows[np.lexsort((frame[rows], tid[rows]))]
    ids, starts, counts = np.unique(tid[order], return_index=True, return_counts=True)
    members = [order[s:s + c] for s, c in zip(starts, counts)]
    f0 = frame[order[starts]]
    f1 = frame[order[starts + counts - 1]]
    p = np.c_[[np.nan_to_num(np.asarray(cues[c], float)) for c in ("p_still", "p_walk", "p_diff")]].T
    state = np.array([int(np.argmax(p[m].mean(0))) for m in members])
    model = [_segment_model(frame[m], x[m], y[m], err[m], o) for m in members]
    # priors for segments too short to say: the medians of the others of their state
    prior = {}
    for key in ("jump_var", "line_var", "scatter"):
        for s in (STILL, WALK, DIFF):
            v = [m[key] for m, st in zip(model, state) if st == s and key in m and m["n"] >= 4]
            prior[(key, s)] = float(np.median(v)) if v else None

    def get(i, key):
        v = model[i].get(key) if model[i]["n"] >= 4 else None
        return v if v is not None else (prior[(key, state[i])] or model[i]["err2"])

    tree = cKDTree(np.c_[x[order], y[order]])
    piece_of = np.repeat(np.arange(len(ids)), counts)
    ia, ib, cost = [], [], []
    for i in range(len(ids)):
        mi = members[i]
        near = set()
        for r in mi[-o.k:]:
            near.update(piece_of[tree.query_ball_point([x[r], y[r]], o.reach)].tolist())
        for j in near:
            if j == i or f0[j] <= f0[i] or f1[j] <= f1[i]:
                continue
            si, sj = state[i], state[j]
            gap = int(f0[j] - f1[i])                     # 1: the next frame; <= 0: overlap
            mj = members[j]
            c = None
            if si == WALK and sj == WALK:
                if gap > o.max_gap + 1 or gap < -o.max_overlap:
                    continue
                a = mi[frame[mi] < f0[j]][-o.k:]
                a_ov = mi[frame[mi] >= f0[j]]
                b = mj[frame[mj] <= f1[i]]
                pa = np.r_[a, a_ov]
                pb = np.r_[b, mj[frame[mj] > f1[i]][:o.k]][:max(o.k, len(b))]
                if len(pa) < 3 or len(pb) < 3:
                    continue
                common = np.intersect1d(frame[a_ov], frame[b])
                if len(common):
                    ra = a_ov[np.isin(frame[a_ov], common)]
                    rb = b[np.isin(frame[b], common)]
                    ra, rb = ra[np.argsort(frame[ra])], rb[np.argsort(frame[rb])]
                    if (np.hypot(x[ra] - x[rb], y[ra] - y[rb]) / np.hypot(err[ra], err[rb]) > 3).any():
                        continue
                u = np.r_[pa, pb]
                chi_j = _line(frame[u].astype(float), x[u], y[u], w_all[u])
                extra = chi_j - _line(frame[pa].astype(float), x[pa], y[pa], w_all[pa]) \
                    - _line(frame[pb].astype(float), x[pb], y[pb], w_all[pb])
                if extra < o.walk_extra and chi_j / max(2 * len(u) - 4, 1) < o.walk_chi_dof:
                    c = extra - o.walk_extra
            elif gap < 1:
                continue
            elif si == DIFF and sj == DIFF:
                if gap > o.max_gap + 1:
                    continue
                vi, vj = get(i, "jump_var"), get(j, "jump_var")
                if max(vi, vj) > o.ratio * min(vi, vj):
                    continue
                s2 = (err[mi[-1]] ** 2 + err[mj[0]] ** 2) / 2
                two_d = max((vi + vj) / 2 - s2, 0.0)
                var = two_d * gap + s2 * 2
                d2 = (x[mj[0]] - x[mi[-1]]) ** 2 + (y[mj[0]] - y[mi[-1]]) ** 2
                chi = d2 / var
                if chi < o.jump_chi:
                    c = chi - o.jump_chi
            elif si == STILL and sj == STILL:
                if gap > o.still_gap + 1:
                    continue
                a, b = mi[-o.k:], mj[:o.k]
                var = get(i, "scatter") / len(a) + get(j, "scatter") / len(b) + o.floor ** 2
                d2 = (x[a].mean() - x[b].mean()) ** 2 + (y[a].mean() - y[b].mean()) ** 2
                chi = d2 / var
                if chi < o.still_chi:
                    c = chi - o.still_chi
            elif {si, sj} == {WALK, STILL}:
                if gap > o.max_gap + 1:
                    continue
                walker, still = (mi[-o.k:], mj[:o.k]) if si == WALK else (mj[:o.k], mi[-o.k:])
                if len(walker) < 3:
                    continue
                t = frame[walker].astype(float)
                tw = t.mean()
                at = frame[still[0]] if si == WALK else frame[still[-1]]
                pred = []
                for v in (x[walker], y[walker]):
                    bfit = np.polyfit(t - tw, v, 1)
                    pred.append(np.polyval(bfit, at - tw))
                var = get(i if si == WALK else j, "line_var") + get(j if si == WALK else i, "scatter") / len(still)
                d2 = (x[still].mean() - pred[0]) ** 2 + (y[still].mean() - pred[1]) ** 2
                chi = d2 / var
                if chi < o.switch_chi:
                    c = chi - o.switch_chi + o.switch_cost
            if c is None:
                continue
            c += o.gap_cost * max(gap - 1, 0)
            if c < 0:
                ia.append(i)
                ib.append(j)
                cost.append(c)
    if not ia:
        return tid
    pairs = _assign_saving(len(ids), np.asarray(ia), np.asarray(ib), np.asarray(cost))
    parent = np.arange(len(ids))
    for a_, b_ in pairs:
        parent[b_] = a_

    def root(t_):
        while parent[t_] != t_:
            parent[t_] = parent[parent[t_]]
            t_ = parent[t_]
        return t_
    roots = np.array([root(t_) for t_ in range(len(ids))])
    tid[order] = np.repeat(ids[roots], counts)
    return _one_per_frame(tid, frame, x, y, order)


def _one_per_frame(tid, frame, x, y, order):
    """One localization per frame and track: where two, the one nearer the track's local median stays."""
    o2 = order[np.lexsort((frame[order], tid[order]))]
    dup = np.flatnonzero((tid[o2][1:] == tid[o2][:-1]) & (frame[o2][1:] == frame[o2][:-1]))
    for k in dup:
        r1, r2 = o2[k], o2[k + 1]
        if tid[r1] < 0 or tid[r2] < 0:
            continue
        same = np.flatnonzero((tid == tid[r1]) & (np.abs(frame - frame[r1]) <= 3) & (frame != frame[r1]))
        if len(same) >= 2:
            mx, my = np.median(x[same]), np.median(y[same])
            drop = r1 if np.hypot(x[r1] - mx, y[r1] - my) > np.hypot(x[r2] - mx, y[r2] - my) else r2
        else:
            drop = r2
        tid[drop] = -1
    return tid


def split_pauses(tid, frame, p_still, *, still: float = 0.5, min_run: int = 5, smooth: int = 3) -> np.ndarray:
    """Each track's pauses as tracks of their own: a run of at least ``min_run`` localizations the network calls
    still (``p_still`` above ``still``, a running median over ``smooth`` of them, so a frame or two called still
    inside a walk is no pause) gets a new id, and the rest of the track keeps its id across it.

    Linking the still and the moving localizations together mends the walkers that a still call for a frame
    or two had broken (docs/tracking-network-plan.md §9), but takes the walker's pauses -- and a stuck molecule
    it passes -- into it, and *Classify tracks* then calls the whole a stopped track.  A walker is what is wanted
    whole; a pause apart costs nothing."""
    from scipy.ndimage import median_filter
    t = np.asarray(tid, np.int64).copy()
    f = np.asarray(frame, np.int64)
    ps = np.nan_to_num(np.asarray(p_still, float), nan=1.0)
    ok = np.flatnonzero(t >= 0)
    if not len(ok):
        return t
    o = ok[np.lexsort((f[ok], t[ok]))]
    ids = t[o]
    starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(o)]
    nxt = int(t.max()) + 1
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a < min_run:
            continue
        rows = o[a:b]
        s = median_filter(ps[rows], size=smooth, mode="nearest") > still if smooth > 1 else ps[rows] > still
        if s.all() or not s.any():
            continue
        edges = np.flatnonzero(np.diff(np.r_[0, s.astype(np.int8), 0]))
        for r0, r1 in zip(edges[::2], edges[1::2]):
            if r1 - r0 >= min_run:
                t[rows[r0:r1]] = nxt
                nxt += 1
    return t
