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
