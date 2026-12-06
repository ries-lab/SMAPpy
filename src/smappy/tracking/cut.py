"""Tracks cut where they jump or turn implausibly (docs/tracking-network-plan.md).

A link to another molecule shows as an outlier step -- a *jump* -- or, on a molecule that walks a line, as a sudden
turn or change of speed.  Jonas's blind calls on movie 6 named both: a walk with a strange curve and changing speed,
a short mislink near an end, two walks stitched.  On the kinesin simulations cutting there raised the walkers'
precision through *Classify tracks* by 0.07 at every density, recall unchanged (docs/decode/tracks-plan.md).

* **Jump** (any track): a step longer than both ``jump_median`` times the track's median step and ``jump_sigma``
  sqrt(2) times the track's own precision -- its second differences in consecutive frames, robust (1.4826 MAD /
  sqrt(6), as *Classify tracks* measures a track's precision, `track_classes.track_sigma`); steps over gaps scaled
  by the square root of the gap.  Not where both ends of the step *diffuse* (``diffusing``, one flag per row, e.g.
  the network's diffusing probability above a half): a diffuser's steps are heavy-tailed against its median, and on
  the network's diffusion check the jump cut halved a diffuser's largest piece (0.64 -> 0.50, docs/tracking-network-
  plan.md section 5); a still molecule or a walker that jumps is a mislink.
* **Turn** (only where both stretches *walk*): over ``window`` localizations before and after a point, both
  stretches moving clearly (displacement above ``signif`` sigma) and turning by more than ``turn_deg`` or changing
  speed more than ``speed_ratio``-fold.  A diffuser's stretches turn at random, so turns are judged only where
  ``walking`` (one flag per row, e.g. the network's walking probability above a half) holds for both stretches;
  without it no turn is cut.  Every point near a turn passes the test, so one cut is made per run of neighbouring
  candidates, at its sharpest; and none within ``window`` of a jump, which the jump's cut already settles.
"""
from __future__ import annotations

import numpy as np


def _sigma(x, y, f) -> float:
    """A track's precision from second differences in consecutive frames, robust; NaN with too few."""
    ok = (f[1:-1] - f[:-2] == 1) & (f[2:] - f[1:-1] == 1)
    dd = np.r_[(x[2:] - 2 * x[1:-1] + x[:-2])[ok], (y[2:] - 2 * y[1:-1] + y[:-2])[ok]]
    if len(dd) < 4:
        return np.nan
    return float(1.4826 * np.median(np.abs(dd - np.median(dd))) / np.sqrt(6))


def cut_tracks(tid, frame, x, y, walking=None, *, diffusing=None, jump_median: float = 3.0, jump_sigma: float = 2.5,
               window: int = 4, signif: float = 3.0, turn_deg: float = 90.0, speed_ratio: float = 3.0,
               floor: float = 0.0) -> np.ndarray:
    """New track ids, each track cut at its jumps and (walking) turns; -1 stays -1.  ``floor``: the precision never
    below it (the fits' own error, say)."""
    tid = np.asarray(tid)
    frame = np.asarray(frame, np.int64)
    out = np.full(len(tid), -1, np.int64)
    walking = None if walking is None else np.asarray(walking, bool)
    diffusing = None if diffusing is None else np.asarray(diffusing, bool)
    o = np.lexsort((frame, tid))
    o = o[tid[o] >= 0]
    _, start, counts = np.unique(tid[o], return_index=True, return_counts=True)
    nxt = 0
    for s0, c in zip(start, counts):
        rows = o[s0:s0 + c]
        cuts = set()
        if c >= 3:
            px, py, pf = x[rows], y[rows], frame[rows].astype(float)
            sig = _sigma(px, py, pf)
            sig = max(sig if np.isfinite(sig) else 0.0, floor)
            step = np.hypot(np.diff(px), np.diff(py))
            gap = np.sqrt(np.maximum(np.diff(pf), 1.0))
            med = np.median(step / gap)
            jump = (step > jump_median * med * gap) & (step > jump_sigma * np.sqrt(2) * sig * gap)
            if diffusing is not None:
                d = diffusing[rows]
                jump &= ~(d[:-1] & d[1:])
            jumps = np.flatnonzero(jump) + 1
            cuts.update(jumps.tolist())
            if walking is not None and sig > 0:
                w, walk = window, walking[rows]
                cand, score = [], []
                for i in range(w, c - w):
                    if not (walk[i - w:i + 1].all() and walk[i:i + w + 1].all()):
                        continue
                    if len(jumps) and np.abs(jumps - i).min() <= w:   # a jump's neighbourhood: judged as the jump
                        continue
                    db = np.array([px[i] - px[i - w], py[i] - py[i - w]])
                    da = np.array([px[i + w] - px[i], py[i + w] - py[i]])
                    nb, na = np.hypot(*db), np.hypot(*da)
                    if nb < signif * sig or na < signif * sig:
                        continue
                    cos = (db @ da) / (nb * na)
                    vb, va = nb / (pf[i] - pf[i - w]), na / (pf[i + w] - pf[i])
                    ratio = max(vb, va) / min(vb, va)
                    if cos < np.cos(np.radians(turn_deg)) or ratio > speed_ratio:
                        cand.append(i)
                        score.append(cos - ratio)         # the sharpest turn or the largest change first
                # one cut per run of neighbouring candidates (each point near a turn passes): its sharpest
                k = 0
                while k < len(cand):
                    e = k
                    while e + 1 < len(cand) and cand[e + 1] - cand[e] <= w:
                        e += 1
                    cuts.add(cand[k + int(np.argmin(score[k:e + 1]))])
                    k = e + 1
        piece = np.zeros(c, np.int64)
        for k in sorted(cuts):
            piece[k:] += 1
        out[rows] = nxt + piece
        nxt += int(piece.max()) + 1
    return out


def cut_lines(tid, frame, x, y, *, loc_err=None, p_walk=None, k: int = 6, max_extra: float = 13.3,
              min_side: int = 3, floor: float = 0.1, loc_sigma: float = 0.25, min_walk: float = 0.5) -> np.ndarray:
    """New track ids, each track cut where its x(t), y(t) leave one straight line: at every junction the chi^2 one
    line through the ``k`` localizations on either side costs over a line on each side (4 parameters more; 13.3 is
    p = 0.01), measured against the two lines' own scatter (so a walker's wobble beyond its fitted precision is not
    a cut), above ``max_extra``.  The test `stitch.stitch_lines` joins pieces by, used to veto: a link to a stuck
    neighbour or onto another walker bends or shifts the line.  Only where a side walks (mean ``p_walk`` at least
    ``min_walk``): diffusers are not lines.  A walk into a pause is cut too, which is wanted (the pause is a track of
    its own).  One cut per run of neighbouring junctions, at its largest; prefix sums, no loop over junctions."""
    tid = np.asarray(tid, np.int64)
    frame = np.asarray(frame, np.int64)
    x, y = np.asarray(x, float), np.asarray(y, float)
    err = np.full(len(x), loc_sigma) if loc_err is None else np.nan_to_num(np.asarray(loc_err, float), nan=loc_sigma)
    w = 1.0 / np.maximum(err, floor) ** 2
    pw = np.ones(len(x)) if p_walk is None else np.nan_to_num(np.asarray(p_walk, float))
    out = np.full(len(tid), -1, np.int64)
    o = np.lexsort((frame, tid))
    o = o[tid[o] >= 0]
    if not len(o):
        return out
    _, start, counts = np.unique(tid[o], return_index=True, return_counts=True)
    first = np.repeat(start, counts)
    t = (frame[o] - frame[o][first]).astype(float)
    wo, xo, yo = w[o], x[o], y[o]

    def cs(v):
        return np.r_[0.0, np.cumsum(v)]
    P = {n: cs(v) for n, v in dict(w=wo, t=wo * t, tt=wo * t * t, x=wo * xo, tx=wo * t * xo, xx=wo * xo * xo,
                                   y=wo * yo, ty=wo * t * yo, yy=wo * yo * yo, pw=pw[o]).items()}

    def chi(a, b):        # rows [a, b) of the ordered table
        S = {n: P[n][b] - P[n][a] for n in P}
        stt = np.maximum(S["tt"] - S["t"] ** 2 / S["w"], 1e-12)
        c = 0.0
        for v in "xy":
            c = c + S[v + v] - S[v] ** 2 / S["w"] - (S["t" + v] - S["t"] * S[v] / S["w"]) ** 2 / stt
        return np.maximum(c, 0.0), S
    pos = np.arange(len(o))
    end = first + np.repeat(counts, counts)
    a0, b1 = np.maximum(first, pos - k), np.minimum(end, pos + k)
    ok = (pos - a0 >= min_side) & (b1 - pos >= min_side)
    i = pos[ok]
    ca, Sa = chi(a0[ok], i)
    cb, Sb = chi(i, b1[ok])
    cj, _ = chi(a0[ok], b1[ok])
    na, nb = i - a0[ok], b1[ok] - i
    scale = np.maximum(1.0, (ca + cb) / np.maximum(2 * (na + nb) - 8, 1))
    stat = (cj - ca - cb) / scale
    walks = (Sa["pw"] / na >= min_walk) | (Sb["pw"] / nb >= min_walk)
    cand = i[(stat > max_extra) & walks]
    score = np.full(len(o), -np.inf)
    score[i] = stat
    cut = np.zeros(len(o), bool)
    # one per run of neighbouring junctions (within k, one track), its largest
    if len(cand):
        run = np.r_[0, np.cumsum((np.diff(cand) > k) | (first[cand][1:] != first[cand][:-1]))]
        for r in np.unique(run):
            c = cand[run == r]
            cut[c[np.argmax(score[c])]] = True
    piece = np.cumsum(cut | (pos == first))
    out[o] = piece - 1
    return out
