"""Linking by a network's predicted offsets: tracks from netfit's track outputs (docs/tracking-network-plan.md).

A netfit model trained with moving molecules (`netfit.motion`) predicts for each localization where its molecule was
in the frame before -- an offset ``(dx, dy)`` with a sigma per axis -- and its motion state (still, walking,
diffusing).  On the kinesin simulations, linking by those offsets found 1.7 - 3.4 times the walkers that nearest-
neighbour linking found in the same localizations (docs/decode/tracks-plan.md): in dim, crowded movies a walker's
neighbours sit inside any fixed gate, its own predicted place does not.

**The rule** (`link_by_offsets`): frame by frame, each localization of frame t is assigned to an open track end of
the last ``memory`` frames by one optimal assignment (Hungarian), the cost the distance between the end and where
the localization says it was ``g`` frames ago -- its position plus ``g`` times its offset (the molecule's speed
held) -- in units of the offset's sigma grown with ``g`` (`GAP_GROWTH`), plus `GAP_COST` per skipped frame; no link
beyond ``gate`` sigmas.  A localization not assigned starts a track.  Positions and offsets in one unit (pixels).

**Two layers** (`link_layers`): the localizations the network calls still (``p_still`` above ``max_still``) are
linked apart from the moving ones, by the same rule.  Linked together, the chance neighbours of a crowded field --
stuck molecules, static spots -- were chained into long false walks (the GFP half of movie 6: a shuffled control
of 69 walkers per 100 um^2 through *Classify tracks*); left out, they were lost, and with them every walker's
pauses and, in a project of stuck and diffusing molecules, the stuck ones.  Apart, both are kept.

**Not done here, and why** (`benchmarks/kinesin_sim/linkcheck.py`, 2026-12-01): a price for linking localizations
whose states disagree (the soft form of the layers) only traded walkers for precision, as the classifier's gate
already can, and broke diffusers the network calls walking now and then; dropped.  Telling still from diffusing by
the compatibility of jump lengths is left for later (Jonas): there is no boundary between them.

**Pauses bridged** (`bridge_pauses`): a still track of at most ``max_pause`` frames that starts within ``max_dt``
frames after a moving track ends, near that end, and ends within ``max_dt`` before another moving track starts,
near its start, is one molecule pausing: the three become one track.  A stuck molecule a walker passes lasts far
longer than the passing and is not taken.
"""
from __future__ import annotations

import numpy as np

#: the cost of each frame a link skips, in units of the offset's sigma
GAP_COST = 0.5
#: an offset's sigma for a gap of g frames: sigma * g ** GAP_GROWTH (1: the speed's error carried on linearly)
GAP_GROWTH = 1.0
#: a group of localizations and ends whose matrix holds more cells than this is assigned greedily (`_assign`)
MAX_DENSE = 250_000
#: no sigma below this, pixels (the network's floor, `netfit.network`'s ``sigma_floor_px``)
SIGMA_FLOOR = 0.05


def _candidates(g, er, gap, x, y, dx, dy, sx, sy, gate):
    """The links within ``gate`` of localizations ``g`` to open ends ``er`` (``gap`` frames back each):
    (rows into g, rows into er, cost) -- only pairs a k-d tree finds within each localization's largest reach,
    so a crowded frame costs its neighbours, not every pair."""
    from scipy.spatial import cKDTree
    ia, ib, cost = [], [], []
    for G in np.unique(gap):
        e = np.flatnonzero(gap == G)
        tree = cKDTree(np.c_[x[er[e]], y[er[e]]])
        grow = G ** GAP_GROWTH
        sxg = np.maximum(sx[g], SIGMA_FLOOR) * grow
        syg = np.maximum(sy[g], SIGMA_FLOOR) * grow
        gx, gy = x[g] + G * dx[g], y[g] + G * dy[g]
        reach = gate * np.maximum(sxg, syg)
        for a, near in enumerate(tree.query_ball_point(np.c_[gx, gy], reach)):
            if not near:
                continue
            b = e[np.asarray(near)]
            d = np.hypot((gx[a] - x[er[b]]) / sxg[a], (gy[a] - y[er[b]]) / syg[a])
            ok = d <= gate
            ia.extend([a] * int(ok.sum()))
            ib.extend(b[ok].tolist())
            cost.extend((d[ok] + GAP_COST * (G - 1)).tolist())
    return np.asarray(ia, np.int64), np.asarray(ib, np.int64), np.asarray(cost, float)


def _assign(n_a: int, n_b: int, ia, ib, cost):
    """The optimal one-to-one assignment over the candidate links, solved per connected group of
    localizations and ends (the Hungarian method on each group's own small matrix): pairs (a, b)."""
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if not len(ia):
        return []
    graph = coo_matrix((np.ones(len(ia)), (ia, n_a + ib)), shape=(n_a + n_b, n_a + n_b))
    _, label = connected_components(graph, directed=False)
    comp = label[ia]
    out = []
    order = np.argsort(comp, kind="stable")
    bounds = np.flatnonzero(np.diff(comp[order])) + 1
    for links in np.split(order, bounds):
        aa, ra = np.unique(ia[links], return_inverse=True)
        bb, rb = np.unique(ib[links], return_inverse=True)
        if len(links) == 1:
            out.append((int(aa[0]), int(bb[0])))
            continue
        if len(aa) * len(bb) > MAX_DENSE:
            # a group too large for the Hungarian method's cubic time: the cheapest links first.  Never seen with
            # a trained network (movie 6's largest groups hold a few dozen); a network that scatters its offsets
            # widely -- an untrained one -- chains a whole frame into one
            used_a, used_b = set(), set()
            for k in links[np.argsort(cost[links], kind="stable")]:
                if ia[k] not in used_a and ib[k] not in used_b:
                    used_a.add(ia[k]); used_b.add(ib[k])
                    out.append((int(ia[k]), int(ib[k])))
            continue
        m = np.full((len(aa), len(bb)), 1e6)
        m[ra, rb] = cost[links]
        i, j = linear_sum_assignment(m)
        out.extend((int(aa[u]), int(bb[v])) for u, v in zip(i, j) if m[u, v] < 1e6)
    return out


def link_by_offsets(frame, x, y, dx, dy, sx, sy, *, memory: int = 3, gate: float = 3.0, use=None) -> np.ndarray:
    """Track ids (0, 1, ...; -1 for rows not in ``use``) by the module's rule.  ``frame`` integer, one per row (own
    frames under alternating excitation); ``x``, ``y`` positions and ``dx``, ``dy`` the offsets to the previous
    frame, ``sx``, ``sy`` their sigmas, all in one unit."""
    frame = np.asarray(frame, np.int64)
    x, y, dx, dy, sx, sy = (np.asarray(v, float) for v in (x, y, dx, dy, sx, sy))
    n = len(frame)
    use = np.ones(n, bool) if use is None else np.asarray(use, bool)
    tid = np.full(n, -1, np.int64)
    rows = np.flatnonzero(use)
    if not len(rows):
        return tid
    order = rows[np.argsort(frame[rows], kind="stable")]
    fr = frame[order]
    bounds = np.flatnonzero(np.diff(fr)) + 1
    groups = np.split(order, bounds)
    # open ends: track id -> (row of its last localization)
    ends: dict = {}
    nxt = 0
    for g in groups:
        t = frame[g[0]]
        open_ids = [k for k, r in ends.items() if 1 <= t - frame[r] <= memory]
        taken = np.zeros(len(g), bool)
        if open_ids:
            er = np.array([ends[k] for k in open_ids])
            gap = (t - frame[er]).astype(float)
            ia, ib, cost = _candidates(g, er, gap, x, y, dx, dy, sx, sy, gate)
            for a, b in _assign(len(g), len(er), ia, ib, cost):
                k = open_ids[b]
                tid[g[a]] = k
                ends[k] = g[a]
                taken[a] = True
        for r in g[~taken]:
            tid[r] = nxt
            ends[nxt] = r
            nxt += 1
        # ends too old to be linked again are dropped
        if len(ends) > 4 * len(g) + 1000:
            ends = {k: r for k, r in ends.items() if t - frame[r] <= memory}
    return tid


def link_layers(frame, x, y, dx, dy, sx, sy, p_still, *, max_still: float = 0.4, memory: int = 3,
                still_memory: int | None = None, gate: float = 3.0, still_gate: float | None = None):
    """Track ids and the layer (0 moving, 1 still) of each row: the still and the moving localizations linked apart
    (the module's docstring); the still layer's ids after the moving layer's.  ``still_memory``: the still layer's
    own memory (None: ``memory``) -- a stuck molecule does not move, so its dark frames can be bridged far longer;
    ``still_gate`` its own gate (None: ``gate``)."""
    p_still = np.nan_to_num(np.asarray(p_still, float), nan=0.0)
    still = p_still > max_still
    moving = link_by_offsets(frame, x, y, dx, dy, sx, sy, memory=memory, gate=gate, use=~still)
    rest = link_by_offsets(frame, x, y, dx, dy, sx, sy, memory=memory if still_memory is None else still_memory,
                           gate=gate if still_gate is None else still_gate, use=still)
    off = int(moving.max()) + 1 if (moving >= 0).any() else 0
    tid = np.where(still, np.where(rest >= 0, rest + off, -1), moving)
    return tid, still.astype(np.int8)


def bridge_pauses(tid, layer, frame, x, y, *, max_pause: int = 30, max_dt: int = 3, max_dist: float = 3.0):
    """Track ids with walkers joined across their pauses (the module's docstring): a still track of at most
    ``max_pause`` frames between the end of one moving track and the start of another, each within ``max_dt``
    frames and ``max_dist`` (positions' unit) of it."""
    tid = np.asarray(tid).copy()
    frame = np.asarray(frame, np.int64)
    ok = tid >= 0
    o = np.lexsort((frame, tid))
    o = o[ok[o]]
    ids, start, counts = np.unique(tid[o], return_index=True, return_counts=True)
    first, last = o[start], o[start + counts - 1]
    is_still = np.asarray(layer)[first] == 1
    mov = np.flatnonzero(~is_still)
    m_end_f, m_start_f = frame[last[mov]], frame[first[mov]]
    parent = {int(i): int(i) for i in ids}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for s in np.flatnonzero(is_still):
        a, b = first[s], last[s]
        if frame[b] - frame[a] + 1 > max_pause:
            continue
        before = mov[(m_end_f < frame[a]) & (frame[a] - m_end_f <= max_dt)]
        before = before[np.hypot(x[last[before]] - x[a], y[last[before]] - y[a]) <= max_dist]
        after = mov[(m_start_f > frame[b]) & (m_start_f - frame[b] <= max_dt)]
        after = after[np.hypot(x[first[after]] - x[b], y[first[after]] - y[b]) <= max_dist]
        if len(before) and len(after):
            p = before[np.argmin(np.hypot(x[last[before]] - x[a], y[last[before]] - y[a]))]
            q = after[np.argmin(np.hypot(x[first[after]] - x[b], y[first[after]] - y[b]))]
            r = root(int(ids[p]))
            parent[root(int(ids[s]))] = r
            parent[root(int(ids[q]))] = r
    out = tid.copy()
    out[ok] = np.array([root(int(i)) for i in tid[ok]])
    return out
