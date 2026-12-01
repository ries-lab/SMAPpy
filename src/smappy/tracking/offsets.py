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
#: no sigma below this, pixels (the network's floor, `netfit.network`'s ``sigma_floor_px``)
SIGMA_FLOOR = 0.05


def link_by_offsets(frame, x, y, dx, dy, sx, sy, *, memory: int = 3, gate: float = 3.0, use=None) -> np.ndarray:
    """Track ids (0, 1, ...; -1 for rows not in ``use``) by the module's rule.  ``frame`` integer, one per row (own
    frames under alternating excitation); ``x``, ``y`` positions and ``dx``, ``dy`` the offsets to the previous
    frame, ``sx``, ``sy`` their sigmas, all in one unit."""
    from scipy.optimize import linear_sum_assignment
    frame = np.asarray(frame, np.int64)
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
        if open_ids:
            er = np.array([ends[k] for k in open_ids])
            gap = (t - frame[er]).astype(float)                                       # (E,)
            gx = x[g][:, None] + gap[None] * dx[g][:, None]
            gy = y[g][:, None] + gap[None] * dy[g][:, None]
            grow = gap[None] ** GAP_GROWTH
            sxg = np.maximum(sx[g], SIGMA_FLOOR)[:, None] * grow
            syg = np.maximum(sy[g], SIGMA_FLOOR)[:, None] * grow
            d = np.hypot((gx - x[er][None]) / sxg, (gy - y[er][None]) / syg)
            cost = np.where(d <= gate, d + GAP_COST * (gap[None] - 1), 1e6)
            i, j = linear_sum_assignment(cost)
            taken = np.zeros(len(g), bool)
            for a, b in zip(i, j):
                if cost[a, b] < 1e6:
                    k = open_ids[b]
                    tid[g[a]] = k
                    ends[k] = g[a]
                    taken[a] = True
            fresh = g[~taken]
        else:
            fresh = g
        for r in fresh:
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
