"""Walking, pausing and the rest: each track cut into segments of straight
motion, standing still or diffusing, the number of segments chosen by the
data.

A motor on a filament walks at a steady speed, pauses, walks on, and stands
at the filament's end until it lets go; seen in a widefield movie its track
is a few tens of localizations of 20-40 nm precision.  SMAP's
``analyse_processive_track`` fitted such a track with one line, robustly
(Huber, outliers at the ends trimmed, from the better of two fits to the
first and last 60 %), so a stuck start and end fell out as outliers.  This
generalises that to any number of walks and pauses, and adds the case a
walking test must refuse: a molecule that diffuses, which a line fitted
through it would call walking.

**The model.**  A track is a sequence of segments, each one of three kinds:

* *walking*: x(t), y(t) a straight line, x0 + v (t - t0) -- 4 parameters;
* *paused*: x, y constant -- 2 parameters;
* *diffusing*: a random walk, the true position moving by a variance
  2 D dt per axis between localizations, with a D of its own along the
  track's long axis and across it (diffusion in a tube is one-dimensional)
  -- 4 parameters,

each localization off its true position by its own precision ``sigma``
(``xy_err_nm``), Gaussian in each axis, and a diffusing one also blurred by
its motion over the ``exposure`` (Berglund 2010).  Walking is detected as
what it is, motion along a line that the localizations follow within their
precision -- not as a mean squared displacement growing faster than linear:
a diffusing stretch explains its wander with two parameters where lines need
two more per piece, so the comparison gives it to diffusion, whatever its
exponent.  A walk's start and end are put where its line meets the pause
beside it (`_refine_ends`).

**Choosing the segments.**  Every stretch [a, b) of a track is scored by
each kind's maximum likelihood, and the segmentation with the smallest total
of -2 log L plus a penalty is found exactly by dynamic programming (optimal
partitioning): ``penalty x log(n)`` per parameter, a changepoint's time
counting as one -- BIC with ``penalty = 1``, twice that by default
(`PENALTY`).  The same search without walking segments gives the best
explanation of the track without walking; how much worse it is (-2 log L,
penalties included) is the track's **walking score**: 0 where no walk is
found, tens where walking is clear.  Walks stand only where the score reaches
`MIN_SCORE`; elsewhere the track is given the search without walks.

**What a walk may not do.**  A motor's path is continuous, so a walk or a
pause starts where the walk or pause before it ended: the jump between the
two, each fitted to the few localizations either side of the boundary, is
paid as its chi^2 (`boundary_jumps`), and the start is two parameters fewer
-- a soft continuity that keeps the search exact and O(n^2).
A walk straight after a walk may not turn back (`MAX_TURN_DEG`).  On the
kinesin simulation the continuity is what lets a walker's walks and pauses
cost what one continuous path costs: without it 89 % of the walkers were
found, with it 96 % (and 5.5 % of the tube diffusers rather than 3.7 %);
the turn changes little there and is kept because a motor does not turn
back without stopping.  What keeps diffusion from passing as walking is the
diffusing kind itself: with walks and pauses alone -- SMAP's model,
``diffusion=False`` -- 86 % of the diffusers had walks.

**Spikes.**  A localization far off both its neighbours while they agree
with each other (a mislinked spot, a fit gone wrong) is set aside before the
search, as SMAP trimmed its outliers: its state is *other*.

**Output.**  `Segmentation`: the state per localization (`WALKING`,
`PAUSED`, `OTHER` -- diffusing, and spikes), a table of segments (kind,
first and last localization's time, the walk's start and end, velocity,
speed, direction, D along and across), and per track the walking score, the
share of its time spent walking and its walking speed.  Times are in the unit of ``time``
(pass seconds for nm/s); positions in nm.

**In detail.**  Per axis, with weights w = 1 / sigma^2, a paused stretch's
-2 log L is its chi^2 about the weighted mean, a walking one's about the
weighted line: closed forms from cumulative sums, every stretch at once.  A
diffusing stretch's likelihood is a Kalman filter's per axis (the track
turned onto its long axis), run from every start at once (vectorised over
starts and tracks), each axis' D maximised over a geometric grid
(`d_grid`).  The filter gives the likelihood with the start position
integrated out; adding 0.5 log(I / 2 pi), I the information about that
position (the same filter run backward in time), turns it into the maximised
likelihood the other kinds have, so the three compare on one footing -- at
D = 0 it equals the paused chi^2 exactly (a test checks).  The terms
sum log(2 pi sigma^2), common to all kinds, are left out.  Tracks are
searched in chunks of similar length, the cost of a chunk (tracks x n^2
cells x the D grid) bounded by `CHUNK_CELLS`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..traces import runs

#: a localization's state
WALKING, PAUSED, OTHER = 0, 1, 2
STATES = {"walking": WALKING, "paused": PAUSED, "other": OTHER}
#: a segment's kind
WALK, PAUSE, DIFFUSE = 0, 1, 2
KINDS = {"walking": WALK, "paused": PAUSE, "diffusing": DIFFUSE}
#: free parameters per kind: x0, y0, and vx, vy or D along and across
PARAMETERS = {WALK: 4, PAUSE: 2, DIFFUSE: 4}

#: the diffusion grid's span, in sigma^2 per median time step: from slower
#: than a walker's wobble to faster than the cytosol's haze
D_SPAN = (0.03, 3e3)
D_POINTS = 18
#: the most a walk may turn from the walk before it, with no pause between
MAX_TURN_DEG = 90.0
#: BIC's log(n) per parameter times this.  BIC under-penalises changepoints
#: (their places are chosen from many, not fitted as a smooth parameter): on
#: the kinesin simulation's tube diffusers, at 1 more than half had walks,
#: at 2 15 %, with 99.6 % of the walkers kept
PENALTY = 2.0
#: the least walking score (-2 log L, penalties included) a track's walks
#: need -- "strong" on Kass and Raftery's (1995) scale for a BIC difference;
#: below it the track gets the best segmentation without walks.  On the
#: simulation: 6 keeps 96 % of walkers and 5.5 % of tube diffusers, 10 87 %
#: and 2 %, 0 99.6 % and 15 % (benchmarks/kinesin_sim/segmentation.py)
MIN_SCORE = 6.0
#: the least share of a localization's variance the blur correction leaves
BLUR_FLOOR = 0.05
#: a spike: its distance from its neighbours' midpoint, in its combined
#: precision, a 2-dof chi^2 above this (6 sigma)
SPIKE_CHI2 = 36.0
#: the most (tracks x (n+1)^2) cells computed at once
CHUNK_CELLS = 2_000_000


@dataclass
class Segmentation:
    """What `segment_tracks` found.

    ``state`` and ``segment`` are per input row (-1 where the row is in no
    track; ``segment`` also -1 for a spike); ``segments`` and ``tracks`` are
    tables, dicts of equal-length arrays.  A track's segments are
    consecutive rows of ``segments``, in time order."""
    state: np.ndarray
    segment: np.ndarray
    segments: Dict[str, np.ndarray]
    tracks: Dict[str, np.ndarray]
    d_values: np.ndarray = field(default_factory=lambda: np.zeros(0))


# --------------------------------------------------------------- the costs


def _cumulative(v: np.ndarray) -> np.ndarray:
    return np.concatenate([np.zeros(v.shape[:-1] + (1,)), np.cumsum(v, axis=-1)], axis=-1)


def _between(c: np.ndarray) -> np.ndarray:
    """S[:, a, b] = the sum over [a, b), from a cumulative sum (T, n+1)."""
    return c[:, None, :] - c[:, :, None]


def line_costs(t, v, w) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-2 log L (less constants) of every stretch [a, b) of each row as
    paused and as walking, and the walk's slope: three (T, n+1, n+1) arrays
    indexed [track, a, b].  ``t``, ``v``, ``w`` are (T, n)."""
    t = t - t[:, :1]
    sw = _between(_cumulative(w))
    st = _between(_cumulative(w * t))
    stt = _between(_cumulative(w * t * t))
    sv = _between(_cumulative(w * v))
    stv = _between(_cumulative(w * t * v))
    svv = _between(_cumulative(w * v * v))
    with np.errstate(invalid="ignore", divide="ignore"):
        pause = svv - sv * sv / sw
        ttc = stt - st * st / sw
        tvc = stv - st * sv / sw
        slope = np.where(ttc > 0, tvc / ttc, 0.0)
        walk = pause - np.where(ttc > 0, tvc * slope, 0.0)
    return (np.maximum(np.nan_to_num(pause, nan=np.inf), 0.0),
            np.maximum(np.nan_to_num(walk, nan=np.inf), 0.0), slope)


def kalman(t, v, s2, q, forward: bool) -> np.ndarray:
    """A random walk (variance ``q`` per unit time) seen with variances
    ``s2``, every start at once; ``t``, ``v``, ``s2`` (T, n).  Forward: the
    log-likelihood of [a, b) conditional on its first point -- the start
    position integrated out over a flat prior.  Backward: the variance of the
    position at a given [a, b).  (T, n+1, n+1) indexed [track, a, b]; only
    a < b is meaningful."""
    T, n = t.shape
    out = np.full((T, n + 1, n + 1), np.nan)
    m = np.zeros((T, n))
    P = np.zeros((T, n))
    tp = np.zeros((T, n))
    ll = np.zeros((T, n))
    idx = np.arange(n)
    for k in (range(n) if forward else range(n - 1, -1, -1)):
        tk, vk, sk = t[:, k:k + 1], v[:, k:k + 1], s2[:, k:k + 1]
        live = (idx < k) if forward else (idx > k)       # the chains begun before
        Pp = P + q * np.abs(tk - tp)
        S = Pp + sk
        e = vk - m
        K = Pp / S
        m = np.where(live, m + K * e, m)
        P = np.where(live, Pp * (1 - K), P)
        if forward:
            ll = np.where(live, ll - 0.5 * (np.log(2 * np.pi * S) + e * e / S), ll)
        tp = np.where(live, tk, tp)
        m[:, k], P[:, k], tp[:, k], ll[:, k] = vk[:, 0], sk[:, 0], tk[:, 0], 0.0
        if forward:
            out[:, :k + 1, k + 1] = ll[:, :k + 1]        # [a, k+1), a <= k
        else:
            out[:, k, k + 1:] = P[:, k:]                 # [k, e+1), e >= k
    return out


def diffusion_costs(t, x, y, s2, q_grid, exposure: float = 0.0
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-2 log L (less the constants `line_costs` leaves out) of every
    stretch as diffusing, each axis with its own q = 2 D maximised over the
    grid, and the q chosen per axis: three (T, n+1, n+1) arrays.

    ``exposure``: each position is the mean over that long a time (motion
    blur), which a random walk sampled at points with its noise variance
    less q exposure / 6 reproduces exactly (Berglund 2010) -- floored at
    `BLUR_FLOOR` of it where the blur would make it negative."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_s2 = _between(_cumulative(np.log(2 * np.pi * s2)))
    best = [np.full(log_s2.shape, np.inf), np.full(log_s2.shape, np.inf)]
    arg = [np.zeros(log_s2.shape), np.zeros(log_s2.shape)]
    for q in q_grid:
        s2q = np.maximum(s2 - q * exposure / 6.0, BLUR_FLOOR * s2)
        back = kalman(t, x, s2q, q, forward=False)       # alike for both axes
        with np.errstate(divide="ignore", invalid="ignore"):
            common = np.log(2 * np.pi * back) - log_s2
        for i, v in enumerate((x, y)):
            cost = np.nan_to_num(common - 2 * kalman(t, v, s2q, q, forward=True), nan=np.inf)
            better = cost < best[i]
            best[i] = np.where(better, cost, best[i])
            arg[i] = np.where(better, q, arg[i])
    return best[0] + best[1], arg[0], arg[1]


def long_axis(x, y, w) -> np.ndarray:
    """Per row of (T, n) positions, the angle of the weighted covariance's
    long axis (radians)."""
    sw = w.sum(1, keepdims=True)
    mx, my = (w * x).sum(1, keepdims=True) / sw, (w * y).sum(1, keepdims=True) / sw
    dx, dy = x - mx, y - my
    vxx, vyy, vxy = (w * dx * dx).sum(1), (w * dy * dy).sum(1), (w * dx * dy).sum(1)
    return 0.5 * np.arctan2(2 * vxy, vxx - vyy)


# -------------------------------------------------------------- the search


def optimal_partition(costs, pen_first, pen_next, n_rows, min_len, jumps=None):
    """The segmentation of each row of least total cost, the segments' kinds
    and where they meet included.

    ``costs`` (K, T, n+1, n+1): each kind's cost of every stretch [a, b);
    ``pen_first`` (K, T): a track's first segment's penalty; ``pen_next``
    (K, K, T): a segment's penalty after one of a kind; ``jumps`` (T, n+1,
    K, K): the cost of the boundary at a between a segment of the first kind
    and one of the second (None: 0); ``min_len`` (K,): each kind's fewest
    points.  Returns the total (T,), infinite where no segmentation is
    allowed, and per row a list of (a, b, kind index).  O(n^2 K^2) per
    track, vectorised over tracks: the state is a segment's end and kind."""
    K, T, n1, _ = costs.shape
    F = np.full((T, n1, K), np.inf)
    from_a = np.zeros((T, n1, K), np.int64)
    from_k = np.zeros((T, n1, K), np.int64)
    a_idx = np.arange(n1)
    rows = np.arange(T)
    for b in range(1, n1):
        for k in range(K):
            ok = a_idx[:b] <= b - min_len[k]
            if not ok.any():
                continue
            # entering kind k at a: from the best previous segment ending at a
            G = F[:, :b, :] + pen_next[:, k, :].T[:, None, :]
            if jumps is not None:
                G = G + jumps[:, :b, :, k]
            kp = np.argmin(G, axis=2)
            g = np.take_along_axis(G, kp[:, :, None], axis=2)[:, :, 0]
            g[:, 0] = pen_first[k]
            c = np.where(ok[None, :], g + costs[k, :, :b, b], np.inf)
            j = np.argmin(c, axis=1)
            F[:, b, k] = c[rows, j]
            from_a[:, b, k] = j
            from_k[:, b, k] = kp[rows, j]
    last = np.argmin(F[rows, n_rows, :], axis=1)
    total = F[rows, n_rows, last]
    paths = []
    for i in range(T):
        b, k, path = int(n_rows[i]), int(last[i]), []
        while b > 0 and np.isfinite(total[i]):
            a = int(from_a[i, b, k])
            path.append((a, b, k))
            b, k = a, int(from_k[i, b, k])
        paths.append(path[::-1])
    return total, paths


def _window_sums(t, v, w, m: int, before: bool):
    """Per boundary b (T, n+1), the weighted sums over the ``m`` points
    before it ([b-m, b)) or after it ([b, b+m)), clipped to the row."""
    n = t.shape[1]
    b = np.arange(n + 1)
    lo, hi = (np.clip(b - m, 0, n), b) if before else (b, np.clip(b + m, 0, n))
    out = []
    for q in (w, w * t, w * t * t, w * v, w * t * v):
        c = _cumulative(q)
        out.append(c[:, hi] - c[:, lo])
    return out


def _slope(sums):
    sw, st, stt, sv, stv = sums
    with np.errstate(invalid="ignore", divide="ignore"):
        return (stv - st * sv / sw) / (stt - st * st / sw)


def _at(sums, tq, walk: bool):
    """A window's fit (a line, or a constant) at times ``tq``: value and
    variance."""
    sw, st, stt, sv, _ = sums
    with np.errstate(invalid="ignore", divide="ignore"):
        tb, vb = st / sw, sv / sw
        if not walk:
            return vb, 1.0 / sw
        ttc = stt - st * st / sw
        return vb + _slope(sums) * (tq - tb), 1.0 / sw + (tq - tb) ** 2 / ttc


def boundary_jumps(t, x, y, w, kinds, min_len, max_turn_deg: float = MAX_TURN_DEG
                   ) -> np.ndarray:
    """(T, n+1, K, K): at every boundary b, the chi^2 (2 dof) of the jump
    between a segment of one kind ending there and one of another starting
    there, each fitted to its ``min_len`` points nearest the boundary and
    compared where they meet -- at the last point before, the first after or
    halfway, whichever fits best.  0 where a diffusing segment is one of
    them: only walks and pauses are held to a continuous path.  A walk
    straight after a walk may not turn by more than ``max_turn_deg`` (the
    windows' directions; infinite cost): a motor does not turn back
    without stopping."""
    T, n = t.shape
    K = len(kinds)
    J = np.zeros((T, n + 1, K, K))
    t0 = t - t[:, :1]
    tp = np.concatenate([t0[:, :1], t0], axis=1)        # t[b-1], b = 0..n
    tn = np.concatenate([t0, t0[:, -1:]], axis=1)       # t[b]
    times = (tp, (tp + tn) / 2, tn)
    fits, slopes = {}, {}
    for k, kind in enumerate(kinds):
        if kind == DIFFUSE:
            continue
        for before in (True, False):
            sx = _window_sums(t0, x, w, min_len[k], before)
            sy = _window_sums(t0, y, w, min_len[k], before)
            fits[k, before] = [(_at(sx, tq, kind == WALK), _at(sy, tq, kind == WALK))
                               for tq in times]
            if kind == WALK:
                slopes[before] = (_slope(sx), _slope(sy))
    for kp in range(K):
        for k in range(K):
            if (kp, True) not in fits or (k, False) not in fits:
                continue
            best = np.full((T, n + 1), np.inf)
            for (ex, ey), (sx, sy) in zip(fits[kp, True], fits[k, False]):
                with np.errstate(invalid="ignore", divide="ignore"):
                    chi2 = ((ex[0] - sx[0]) ** 2 / (ex[1] + sx[1])
                            + (ey[0] - sy[0]) ** 2 / (ey[1] + sy[1]))
                best = np.fmin(best, chi2)
            J[:, :, kp, k] = np.nan_to_num(best, nan=0.0, posinf=0.0)
            if kinds[kp] == WALK and kinds[k] == WALK:
                (ax, ay), (bx, by) = slopes[True], slopes[False]
                with np.errstate(invalid="ignore"):
                    cos = (ax * bx + ay * by) / np.sqrt((ax * ax + ay * ay) * (bx * bx + by * by))
                turn = cos < np.cos(np.radians(max_turn_deg))
                J[:, :, kp, k] = np.where(turn, np.inf, J[:, :, kp, k])
    return J


def d_grid(sigma: float, dt: float, span=D_SPAN, points: int = D_POINTS) -> np.ndarray:
    """The diffusion coefficients tried (nm^2 per time unit): ``span`` in
    units of sigma^2 / (2 dt), geometric."""
    return np.geomspace(*span, points) * float(sigma) ** 2 / (2.0 * float(dt))


def spikes(code, x, y, s2, limit: float = SPIKE_CHI2) -> np.ndarray:
    """Rows (sorted by track, then time) far off the midpoint of their two
    neighbours, who agree with each other: a 2-dof chi^2 above ``limit`` for
    the row, below it for the neighbours' distance."""
    out = np.zeros(len(x), bool)
    if len(x) < 3:
        return out
    inner = (code[:-2] == code[1:-1]) & (code[2:] == code[1:-1])
    mx, my = (x[:-2] + x[2:]) / 2, (y[:-2] + y[2:]) / 2
    off = ((x[1:-1] - mx) ** 2 + (y[1:-1] - my) ** 2) / (s2[1:-1] + (s2[:-2] + s2[2:]) / 4)
    gap = ((x[2:] - x[:-2]) ** 2 + (y[2:] - y[:-2]) ** 2) / (s2[:-2] + s2[2:])
    out[1:-1] = inner & (off > limit) & (gap < limit)
    return out


def segment_tracks(ids, time, x, y, sigma, *, penalty: float = PENALTY,
                   min_walk: int = 4, min_pause: int = 3, min_diffuse: int = 3,
                   exposure: float = 0.0, min_score: float = MIN_SCORE,
                   max_turn_deg: float = MAX_TURN_DEG,
                   diffusion: bool = True, continuity: bool = True,
                   d_values: Optional[Sequence[float]] = None, spike_chi2: Optional[float] = SPIKE_CHI2) -> Segmentation:
    """Each track of ``ids`` (-1: none) cut into walking, paused and
    diffusing segments (the module's docstring).

    ``time`` orders the localizations and is the unit of the velocities;
    ``sigma`` is the precision per axis in nm, per localization or one for
    all.  ``penalty`` scales BIC's log(n) per parameter (`PENALTY`): higher,
    fewer segments.  ``min_*``: each kind's fewest localizations.
    ``diffusion`` False leaves the diffusing kind out -- SMAP's model, walks
    and pauses only.  ``min_score``: a track's walks stand only where its
    walking score reaches this; below, the track is given the best
    segmentation without walks.  ``max_turn_deg``: the most a walk may
    turn from the walk right before it.  ``exposure``: each frame's exposure in the unit of
    ``time``, for the motion blur of diffusion (0: none).  ``continuity`` False lets walks and pauses jump where
    they meet.  ``d_values``: the diffusion coefficients tried (nm^2
    per time unit), by default `d_grid` of the median sigma and time step.
    ``spike_chi2`` None keeps every localization."""
    ids = np.asarray(ids)
    time = np.asarray(time, np.float64)
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    sigma = np.broadcast_to(np.asarray(sigma, np.float64), x.shape)
    keep = np.isfinite(time) & np.isfinite(x) & np.isfinite(y)
    r = runs(ids, time, keep)
    o = r.order
    t_s, x_s, y_s = time[o], x[o], y[o]
    sig = sigma[o].copy()
    bad = ~(np.isfinite(sig) & (sig > 0))
    sig[bad] = np.median(sig[~bad]) if (~bad).any() else 1.0
    s2 = sig * sig

    spike = (spikes(r.code, x_s, y_s, s2, spike_chi2) if spike_chi2
             else np.zeros(len(o), bool))
    rr = runs(r.code, r.rank, ~spike)        # the tracks without their spikes
    rows = rr.order                          # into the sorted rows
    if d_values is None:
        same = r.code[1:] == r.code[:-1]
        dts = np.diff(t_s)[same] if len(o) > 1 else np.zeros(0)
        dts = dts[dts > 0]
        d_values = d_grid(np.median(sig) if len(sig) else 1.0,
                          np.median(dts) if len(dts) else 1.0)
    d_values = np.asarray(d_values, float)

    kinds = [WALK, PAUSE] + ([DIFFUSE] if diffusion else [])
    min_len = np.array([{WALK: min_walk, PAUSE: min_pause, DIFFUSE: min_diffuse}[k]
                        for k in kinds])
    found: List[tuple] = []
    score = np.zeros(len(r.ids))
    order = np.argsort(rr.n, kind="stable")
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * (rr.n[order[j]] + 1) ** 2 <= CHUNK_CELLS:
            j += 1
        _segment_chunk(order[i:j], rr, rows, t_s, x_s, y_s, s2, 2.0 * d_values, kinds,
                       min_len, penalty, continuity, exposure, min_score, max_turn_deg,
                       found, score)
        i = j
    found.sort(key=lambda f: (f[0], f[2]))
    return _assemble(len(ids), r, rr, rows, t_s, x_s, y_s, spike, found, score, d_values)


def _segment_chunk(chunk, rr, rows, t_s, x_s, y_s, s2, q_grid, kinds, min_len, penalty,
                   continuity, exposure, min_score, max_turn_deg, found, score):
    """The search over a chunk of tracks, padded to its longest."""
    n_rows = rr.n[chunk]
    n_max = int(n_rows.max())
    pos = np.arange(n_max)
    valid = pos[None, :] < n_rows[:, None]
    first = rr.start[chunk][:, None]
    # padding repeats the last point; no segment the search keeps reaches it
    src = rows[first + np.minimum(pos[None, :], n_rows[:, None] - 1)]
    t, v2 = t_s[src], s2[src]
    x = x_s[src] - x_s[src][:, :1]
    y = y_s[src] - y_s[src][:, :1]
    w = np.where(valid, 1.0 / v2, 0.0)
    pause_x, walk_x, _ = line_costs(t, x, w)
    pause_y, walk_y, _ = line_costs(t, y, w)
    costs = {WALK: walk_x + walk_y, PAUSE: pause_x + pause_y}
    q_of = None
    if DIFFUSE in kinds:
        # along the track's long axis and across it: diffusion along a tube
        # is one-dimensional, and a model that expects it in both axes pays
        # for the stillness across
        a = long_axis(x, y, w)[:, None]
        along = np.cos(a) * x + np.sin(a) * y
        across = -np.sin(a) * x + np.cos(a) * y
        costs[DIFFUSE], qa, qc = diffusion_costs(t, along, across, v2, q_grid, exposure)
        q_of = (qa, qc)
    log_n = penalty * np.log(np.maximum(n_rows, 2)).astype(float)
    first = np.array([(PARAMETERS[k] + 1) * log_n for k in kinds])
    # a walk or pause after a walk or pause starts where the last one ended:
    # two parameters fewer, the jump's chi^2 paid instead
    held = [k != DIFFUSE for k in kinds]
    nxt = np.array([[(PARAMETERS[k] + 1 - (2 if continuity and held[i] and held[j] else 0))
                     * log_n for j, k in enumerate(kinds)] for i in range(len(kinds))])
    jumps = boundary_jumps(t, x, y, w, kinds, min_len, max_turn_deg) if continuity else None
    stack = np.stack([costs[k] for k in kinds])
    total, paths = optimal_partition(stack, first, nxt, n_rows, min_len, jumps)
    if WALK in kinds:
        o = [m for m, k in enumerate(kinds) if k != WALK]
        total0, paths0 = optimal_partition(stack[o], first[o], nxt[np.ix_(o, o)], n_rows,
                                           min_len[o], None if jumps is None
                                           else jumps[:, :, o][:, :, :, o])
        ok = np.isfinite(total0) & np.isfinite(total)
        gain = np.where(ok, total0 - np.where(ok, total, 0.0), 0.0)
        score[rr.ids[chunk]] = gain
        for c in np.flatnonzero(ok & (gain < min_score)):
            paths[c] = [(a, b, o[k]) for a, b, k in paths0[c]]
    for c, track in enumerate(chunk):
        for a, b, k in paths[c]:
            d = ((q_of[0][c, a, b] / 2.0, q_of[1][c, a, b] / 2.0)
                 if kinds[k] == DIFFUSE else (np.nan, np.nan))
            # rr.ids are the tracks' codes in r: a spike never ends a track
            found.append((int(rr.ids[track]), kinds[k], rr.start[track] + a,
                          rr.start[track] + b, d))


def _assemble(n_in, r, rr, rows, t_s, x_s, y_s, spike, found, score, d_values):
    n_seg = len(found)
    state_sorted = np.full(len(t_s), OTHER, np.int64)
    segment_sorted = np.full(len(t_s), -1, np.int64)
    cols = {k: np.zeros(n_seg) for k in (
        "first", "last", "start", "end", "x_start_nm", "y_start_nm", "x_end_nm",
        "y_end_nm", "vx", "vy", "d_along", "d_across")}
    track_code = np.zeros(n_seg, np.int64)
    kind_of = np.zeros(n_seg, np.int64)
    n_of = np.zeros(n_seg, np.int64)
    walk_state = {WALK: WALKING, PAUSE: PAUSED, DIFFUSE: OTHER}
    for s, (track, kind, a, b, d) in enumerate(found):
        sel = rows[a:b]
        t, x, y = t_s[sel], x_s[sel], y_s[sel]
        track_code[s], kind_of[s], n_of[s] = track, kind, b - a
        cols["first"][s], cols["last"][s] = t[0], t[-1]
        cols["start"][s], cols["end"][s] = t[0], t[-1]
        cols["d_along"][s], cols["d_across"][s] = d
        segment_sorted[sel] = s
        state_sorted[sel] = walk_state[kind]
        if kind == WALK:
            tm, xm, ym = t.mean(), x.mean(), y.mean()
            tt = ((t - tm) ** 2).sum()
            vx = ((t - tm) * (x - xm)).sum() / tt
            vy = ((t - tm) * (y - ym)).sum() / tt
            cols["vx"][s], cols["vy"][s] = vx, vy
            cols["x_start_nm"][s] = xm + vx * (t[0] - tm)
            cols["y_start_nm"][s] = ym + vy * (t[0] - tm)
            cols["x_end_nm"][s] = xm + vx * (t[-1] - tm)
            cols["y_end_nm"][s] = ym + vy * (t[-1] - tm)
        else:
            cols["x_start_nm"][s], cols["y_start_nm"][s] = (
                (x.mean(), y.mean()) if kind == PAUSE else (x[0], y[0]))
            cols["x_end_nm"][s], cols["y_end_nm"][s] = (
                (x.mean(), y.mean()) if kind == PAUSE else (x[-1], y[-1]))
    cols["speed"] = np.hypot(cols["vx"], cols["vy"])
    cols["angle_deg"] = np.where(kind_of == WALK,
                                 np.degrees(np.arctan2(cols["vy"], cols["vx"])) % 360.0,
                                 np.nan)
    _refine_ends(cols, track_code, kind_of)
    cols["track"] = r.ids[track_code] if n_seg else np.zeros(0, r.ids.dtype)
    cols["kind"], cols["n"] = kind_of, n_of

    state = np.full(n_in, -1, np.int64)
    segment = np.full(n_in, -1, np.int64)
    state[r.order] = state_sorted
    segment[r.order] = segment_sorted

    n_tracks = len(r.ids)
    walking = kind_of == WALK
    dur = np.where(walking, cols["end"] - cols["start"], 0.0)
    walk_time = np.bincount(track_code, dur, minlength=n_tracks)
    walk_dist = np.bincount(track_code, dur * cols["speed"], minlength=n_tracks)
    span = (r.last(t_s) - r.first(t_s)) if n_tracks else np.zeros(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(span > 0, np.minimum(walk_time / span, 1.0), 0.0)
        speed = np.where(walk_time > 0, walk_dist / walk_time, np.nan)
    tracks = {"id": r.ids, "n": r.n, "walking_score": score, "walking_share": share,
              "speed": speed,
              "n_walks": np.bincount(track_code[walking], minlength=n_tracks),
              "n_pauses": np.bincount(track_code[kind_of == PAUSE], minlength=n_tracks),
              "n_spikes": np.bincount(r.code[spike], minlength=n_tracks)}
    return Segmentation(state, segment, cols, tracks, d_values)


def _refine_ends(cols, track_code, kind_of):
    """A walk's start and end where its line passes nearest the pause before
    and after it, kept between the neighbouring localizations; elsewhere the
    first and last localization's time."""
    n = len(kind_of)
    for s in np.flatnonzero(kind_of == WALK):
        vx, vy = cols["vx"][s], cols["vy"][s]
        v2 = vx * vx + vy * vy
        if v2 <= 0:
            continue
        x0, y0, t0 = cols["x_start_nm"][s], cols["y_start_nm"][s], cols["first"][s]
        for side, nb in (("start", s - 1), ("end", s + 1)):
            if not (0 <= nb < n) or track_code[nb] != track_code[s] or kind_of[nb] != PAUSE:
                continue
            px, py = cols["x_start_nm"][nb], cols["y_start_nm"][nb]
            tc = t0 + ((px - x0) * vx + (py - y0) * vy) / v2
            lo, hi = ((cols["last"][nb], cols["first"][s]) if side == "start"
                      else (cols["last"][s], cols["first"][nb]))
            cols[side][s] = min(max(tc, lo), hi)
