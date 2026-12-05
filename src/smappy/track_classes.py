"""Tracks of walkers sorted into classes, the two colours paired, and the stuck molecules counted:
the array functions of *Classify tracks* (`plugins/classify_tracks.py`), which runs after *Fit
moving spots* (`plugins/fit_tracks.py`).

**Each track's own precision.**  `tracking.processive.segment_tracks` cuts a track into walks,
pauses and diffusion by comparing how well each explains the positions *within their precision*.
The fits' reported precision is far too small on dim spots over a high background -- 8-16 nm
reported on movie 6, 45-160 nm of real scatter -- and with it every walker's scatter reads as
diffusion.  So each track's precision is measured from the track itself (`track_sigma`): the
second differences of positions in consecutive own frames, where a constant walk cancels and
the noise leaves a variance of 6 sigma^2 per axis; robustly, as 1.4826 MAD / sqrt(6), and never
below the fit's own ``xy_err_nm``.

**The classes** (`classify`), per track:

* ``short``: fewer than `ClassOptions.min_locs` localizations or under ``min_span_s`` -- too
  little to say anything;
* ``walker``: a walk of at least ``min_walk_nm`` (400 nm; 250 nm let diffusion through), on a
  track whose walking score reaches ``min_score`` (which `segment_tracks` enforces);
* ``stopped``: more than half of its localizations paused;
* ``diffusing``: more than half diffusing;
* ``unclear``: the rest;
* ``stuck``: a track of the static layer's spots (``layer`` 1, *Fit moving spots*) lasting at
  least ``stuck_s``; a shorter one is ``short``.  Static tracks are not segmented: they are the
  running median's spots, which do not move by construction.

**A pause needs** ``min_pause`` **localizations** (5; `segment_tracks`' own default is 3).  The
segmentation charges a pause at a track's end a quarter of what one inside costs (continuity
makes the stop's start free), so with 3 the last or first few fits of a walk that happen to lie
close together read as a stop: straight walks got one in 10-14 % of tracks, an inner pause in
1 %.  On the kinesin simulation 5 took the walkers with an end stop from 45 to 24 % (GFP),
precision 0.45 -> 0.50 at a recall cost of 0.01, and on movie 6 from 36 | 51 % to 23 | 24 %
(GFP | far-red); pauses under 0.5 s at 10 own frames a second are no longer told apart
(benchmarks/kinesin_sim/RESULTS.md §9).

What it scored (2026-11-29, the prototypes in the kinesin notes): on movie 6 against Jonas's
blind calls, 11 of 16 walkers called walkers and 0 of 6 non-walkers; on the simulated kinesin
preset walker recall 0.46-0.52 at precision 0.71-0.75 for walkers at 0.6 um/s, poor for slow
ones (0.17-0.22 recall at 0.2 um/s, which a +-40 frame median partly erases).

**Pairing** (`pair_tracks`), two colours only.  *Together*: `dual_colour.link_traces` joins a
track of each colour whose localizations, matched in time within ``max_dt_s`` (alternating
excitation puts the colours 50 ms apart), lie within ``max_distance_nm`` for at least
``min_fraction`` of ``min_matched`` or more matches.  *Co-moving*: `dual_colour.co_movement` on
the pair, windows of ``window_s`` where either moves at ``min_speed`` or more; co-moving when at
least ``comoving_share`` of those windows agree in direction, speed and place.  Jonas's decision
(2026-11-29): *dual* is co-moving; both levels are reported.  Chance pairs are counted the same
way with colour 2 shifted by ``chance_shift_nm`` in x and y (`chance_pairs`): what a density of
unrelated tracks gives.  On movie 6: 208 together and 82 co-moving pairs, against 25 and 2 by
chance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np

__all__ = ["CLASSES", "ClassOptions", "PairOptions", "Pairs", "track_sigma", "classify",
           "pair_tracks", "chance_pairs", "classes_in_time", "own_index"]

#: the class codes, in order: ``track_class`` holds the index
CLASSES = ("short", "walker", "stopped", "diffusing", "unclear", "stuck")
SHORT, WALKER, STOPPED, DIFFUSING, UNCLEAR, STUCK = range(len(CLASSES))
#: the MAD's factor to a Gaussian's sigma
MAD_SIGMA = 1.4826


@dataclass
class ClassOptions:
    min_locs: int = 8
    min_span_s: float = 0.8
    min_walk_nm: float = 400.0
    majority: float = 0.5
    min_score: float = 6.0
    min_pause: int = 5
    stuck_s: float = 2.0
    # a tracking network's state (`classify`'s ``p_walk``, docs/tracking-network-plan.md): a walker whose mean
    # walking probability is below ``state_gate`` is unclear; a moving track that is no walker becomes one where
    # its mean reaches ``state_promote``, it holds ``promote_min_locs`` and moves ``promote_min_nm`` from start
    # to end.  None: not used
    state_gate: Optional[float] = None
    state_promote: Optional[float] = None
    # the gate's mean over the rows the network calls moving (``p_still`` below this) alone, so that the pauses
    # a looser linking takes into a walker do not pull it under the gate; a track with fewer than
    # ``moving_min_locs`` such rows keeps its mean over all.  None: over all rows
    state_moving: Optional[float] = None
    moving_min_locs: int = 3
    promote_min_locs: int = 8
    promote_min_nm: float = 400.0


@dataclass
class PairOptions:
    max_dt_s: float = 0.06
    max_distance_nm: float = 200.0
    min_matched: int = 5
    min_fraction: float = 0.5
    window_s: float = 1.0
    min_speed_nm_s: float = 100.0
    max_angle_deg: float = 30.0
    max_ratio: float = 1.5
    comove_distance_nm: float = 200.0
    min_travel_nm: float = 100.0
    min_points: int = 4
    comoving_share: float = 0.5
    chance_shift_nm: float = 3000.0


def own_index(frame, colour, first: Dict[int, int], step: Dict[int, int]) -> np.ndarray:
    """Each row's own frame: its place among its colour's own frames, ``(frame - first) //
    step`` -- under alternating excitation each colour's frames are every other one, and the
    precision and the segmentation count in them."""
    frame = np.asarray(frame, np.int64)
    colour = np.asarray(colour, np.int64)
    out = frame.copy()
    for c in np.unique(colour):
        m = colour == c
        out[m] = (frame[m] - int(first.get(int(c), 0))) // max(int(step.get(int(c), 1)), 1)
    return out


def track_sigma(tid, own, x, y, floor) -> np.ndarray:
    """Per localization, its track's precision per axis (nm): ``1.4826 MAD / sqrt(6)`` of the
    second differences of x and y over three consecutive own frames, at least ``floor`` (the
    fit's own, per localization); ``floor`` where a track has fewer than three such triples."""
    from .traces import runs
    out = np.asarray(floor, np.float64).copy()
    own = np.asarray(own, np.int64)
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    r = runs(tid, own)
    for j in range(len(r.n)):
        o = r.order[r.start[j]:r.start[j] + r.n[j]]
        if len(o) < 4:
            continue
        f = own[o]
        ok = (np.diff(f[:-1]) == 1) & (np.diff(f[1:]) == 1)
        if ok.sum() < 3:
            continue
        d2 = np.r_[np.diff(x[o], 2)[ok], np.diff(y[o], 2)[ok]]
        s = MAD_SIGMA * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6.0)
        out[o] = np.maximum(out[o], s)
    return out


def classify(tid, own, x, y, err, own_frame_s: float, exposure_s: float,
             options: Optional[ClassOptions] = None, static=None,
             static_step: int = 1, p_walk=None, p_still=None) -> Dict[str, np.ndarray]:
    """One row per track (``tid`` >= 0): ``id``, ``class`` (a `CLASSES` code), ``n_locs``,
    ``span_s``, ``sigma_nm``, ``walking_score``, ``longest_walk_nm``, ``walk_speed_nm_s``
    and the shares ``walking_share``, ``paused_share``, ``diffusing_share``.

    ``own`` counts each localization's own frames, ``own_frame_s`` apart; ``exposure_s`` is a
    frame's exposure (the motion blur of diffusion).  ``err`` is the fits' precision, the floor
    of each track's own (`track_sigma`; NaN taken as 30 nm, at least 5 nm).  ``static`` marks
    the static layer's spots: their tracks are ``stuck`` or ``short`` by duration alone, each
    spot standing for ``static_step`` own frames.

    ``p_walk``: a tracking network's walking probability per localization (*Fit moving spots (network)*);
    with the options' ``state_gate`` and ``state_promote`` its mean over each moving track checks the walkers
    and adds those the segmentation missed.  On the kinesin simulations and movie 6 the gate (0.3) took out
    every chance walker of the shuffled control, and the promotion (0.6) gave back the walkers' recall
    (docs/decode/tracks-plan.md); ``p_walk_mean`` is then a column."""
    from .traces import runs
    from .tracking.processive import DIFFUSE, PAUSE, WALK, segment_tracks
    o = options or ClassOptions()
    tid = np.asarray(tid, np.int64)
    own = np.asarray(own, np.int64)
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    n = len(tid)
    static = np.zeros(n, bool) if static is None else np.asarray(static, bool)
    floor = np.clip(np.nan_to_num(np.asarray(err, np.float64), nan=30.0), 5.0, None)
    moving = np.where(static, -1, tid)
    sig = track_sigma(moving, own, x, y, floor)

    r = runs(tid, own)
    ids = r.ids.astype(np.int64)
    m = len(ids)
    out = {"id": ids, "class": np.full(m, UNCLEAR, np.int64), "n_locs": r.n.astype(np.int64),
           "span_s": np.zeros(m), "sigma_nm": np.zeros(m),
           "walking_score": np.full(m, np.nan), "longest_walk_nm": np.zeros(m),
           "walk_speed_nm_s": np.zeros(m), "walking_share": np.zeros(m),
           "paused_share": np.zeros(m), "diffusing_share": np.zeros(m)}
    if not m:
        return out
    ownf = own.astype(np.float64)[r.order]
    span = (r.last(ownf) - r.first(ownf)) * own_frame_s
    is_static = r.first(static.astype(np.float64)[r.order]) > 0
    span = np.where(is_static, span + static_step * own_frame_s, span)
    out["span_s"] = span
    out["sigma_nm"] = r.first(sig[r.order])

    if (moving >= 0).any():
        seg = segment_tracks(moving, own * own_frame_s, x, y, sig, exposure=exposure_s,
                             min_score=o.min_score, min_pause=o.min_pause)
        sg, tr = seg.segments, seg.tracks
        disp = np.hypot(sg["x_end_nm"] - sg["x_start_nm"], sg["y_end_nm"] - sg["y_start_nm"])
        where = {int(t): k for k, t in enumerate(ids)}
        for i, t in enumerate(tr["id"]):
            k = where.get(int(t))
            if k is None:
                continue
            mine = sg["track"] == t
            nt = max(int(tr["n"][i]), 1)
            out["walking_score"][k] = float(tr["walking_score"][i])
            for name, kind in (("walking_share", WALK), ("paused_share", PAUSE),
                               ("diffusing_share", DIFFUSE)):
                out[name][k] = sg["n"][mine & (sg["kind"] == kind)].sum() / nt
            walks = np.flatnonzero(mine & (sg["kind"] == WALK))
            if len(walks):
                best = walks[np.argmax(disp[walks])]
                out["longest_walk_nm"][k] = float(disp[best])
                out["walk_speed_nm_s"][k] = float(sg["speed"][best])

    cls = out["class"]
    cls[out["paused_share"] > o.majority] = STOPPED
    cls[out["diffusing_share"] > o.majority] = DIFFUSING
    cls[out["longest_walk_nm"] >= o.min_walk_nm] = WALKER
    cls[(out["n_locs"] < o.min_locs) | (span < o.min_span_s)] = SHORT
    if p_walk is not None:
        pw = np.nan_to_num(np.asarray(p_walk, np.float64))
        mean = r.sums(pw[r.order]) / np.maximum(r.n, 1)
        out["p_walk_mean"] = mean
        gate_mean = mean
        if o.state_moving is not None and p_still is not None:
            moving = (np.nan_to_num(np.asarray(p_still, np.float64), nan=1.0) < o.state_moving)[r.order]
            nm = r.sums(moving.astype(np.float64))
            gate_mean = np.where(nm >= o.moving_min_locs, r.sums(np.where(moving, pw[r.order], 0.0))
                                 / np.maximum(nm, 1), mean)
            out["p_walk_moving_mean"] = gate_mean
        if o.state_gate is not None:
            cls[(cls == WALKER) & (gate_mean < o.state_gate)] = UNCLEAR
        if o.state_promote is not None:
            xs, ys = x[r.order], y[r.order]
            disp = np.hypot(r.last(xs) - r.first(xs), r.last(ys) - r.first(ys))
            up = ((cls != WALKER) & ~is_static & (mean >= o.state_promote) & (r.n >= o.promote_min_locs)
                  & (disp >= o.promote_min_nm))
            cls[up] = WALKER
    cls[is_static] = np.where(span[is_static] >= o.stuck_s, STUCK, SHORT)
    return out


@dataclass
class Pairs:
    """`pair_tracks`' answer: the tracks joined into molecules, as MINFLUX dual colour's
    ``pair_id`` (`dual_colour.link_traces`).  ``pair_id`` per row -- every track a molecule,
    one seen in both colours one id for both, -1 for a row of no track; per molecule
    (``ids``, 1, 2, ... in time order) the columns of ``values``, ``both`` 1 for those seen in
    both colours (the pairs, *together*); ``track_pair`` maps each track to its molecule."""
    pair_id: np.ndarray
    ids: np.ndarray
    values: Dict[str, np.ndarray]
    track_pair: Dict[int, int] = field(default_factory=dict)

    @property
    def both(self) -> np.ndarray:
        """Per molecule: seen in both colours -- a pair."""
        return self.values["both"] > 0 if len(self.ids) else np.zeros(0, bool)

    @property
    def comoving(self) -> np.ndarray:
        return self.values["comoving"] > 0 if len(self.ids) else np.zeros(0, bool)

    @property
    def n_pairs(self) -> int:
        return int(self.both.sum())

    @property
    def n_comoving(self) -> int:
        return int(self.comoving.sum())


PAIR_VALUES = ("both", "n_0", "n_1", "n_traces", "n_matched", "within", "separation_nm",
               "dx_nm", "dy_nm", "comoving_share", "windows", "angle_deg", "speed_ratio",
               "line_distance_nm", "together", "comoving", "track_0", "track_1")


def pair_tracks(tid, colour, t, x, y, options: Optional[PairOptions] = None) -> Pairs:
    """The tracks of colour 0 and colour 1 joined into molecules (the module docstring), as
    MINFLUX dual colour joins its traces: every track a molecule, those found together in both
    colours one; each of those judged for co-movement.  ``t`` is in seconds (the movie's frame
    times: the colours' frames apart), positions in nm, colour 1 already put onto colour 0."""
    from .dual_colour import co_movement, link_traces
    o = options or PairOptions()
    tid = np.asarray(tid, np.int64)
    colour = np.asarray(colour, np.int64)
    t, x, y = (np.asarray(v, np.float64) for v in (t, x, y))
    links = link_traces(tid, colour, t, x, y, max_dt=o.max_dt_s, max_distance=o.max_distance_nm,
                        min_matched=o.min_matched, min_fraction=o.min_fraction)
    pair_id = np.asarray(links.pair_id, np.int64)
    n = len(links.ids)
    values = {k: np.full(n, np.nan) for k in PAIR_VALUES}
    track_pair: Dict[int, int] = {}
    if not n:
        return Pairs(pair_id, np.zeros(0, np.int64), values, track_pair)
    both = links.both
    v = values
    v["both"][:] = both
    v["together"][:] = both
    v["comoving"][:] = 0.0
    v["n_0"][:], v["n_1"][:] = links.n0, links.n1
    v["n_traces"][:], v["n_matched"][:] = links.n_traces, links.n_matched
    v["within"][:], v["separation_nm"][:] = links.within, links.separation_nm
    v["dx_nm"][:], v["dy_nm"][:] = links.dx, links.dy
    key = np.where(pair_id >= 0, pair_id, np.iinfo(np.int64).max)
    order = np.argsort(key, kind="stable")
    sorted_pid = key[order]
    for k, pid in enumerate(links.ids):
        lo, hi = np.searchsorted(sorted_pid, [pid, pid + 1])
        rows = order[lo:hi]
        for c in (0, 1):
            mine = rows[colour[rows] == c]
            ts, counts = np.unique(tid[mine], return_counts=True)
            if len(ts):
                v[f"track_{c}"][k] = ts[np.argmax(counts)]      # the colour's longest track
            for tk in ts:
                track_pair[int(tk)] = int(pid)
        if not both[k]:
            continue
        cm = co_movement(t[rows], x[rows], y[rows], colour[rows], window=o.window_s,
                         min_speed=o.min_speed_nm_s, max_angle=o.max_angle_deg,
                         max_ratio=o.max_ratio, max_distance=o.comove_distance_nm,
                         min_travel=o.min_travel_nm, min_points=o.min_points)
        v["comoving_share"][k], v["windows"][k] = cm.share, cm.windows
        v["angle_deg"][k], v["speed_ratio"][k] = cm.angle_deg, cm.speed_ratio
        v["line_distance_nm"][k] = cm.distance_nm
        v["comoving"][k] = float(cm.windows > 0 and cm.share >= o.comoving_share)
    return Pairs(pair_id, np.asarray(links.ids, np.int64), values, track_pair)


def chance_pairs(tid, colour, t, x, y, options: Optional[PairOptions] = None) -> Pairs:
    """`pair_tracks` with colour 1 shifted by ``chance_shift_nm`` in x and in y: what pairing
    finds among tracks that have nothing to do with each other at this density."""
    o = options or PairOptions()
    colour = np.asarray(colour, np.int64)
    x = np.array(x, np.float64)
    y = np.array(y, np.float64)
    ones = colour == 1
    x[ones] += o.chance_shift_nm
    y[ones] += o.chance_shift_nm
    return pair_tracks(tid, colour, t, x, y, o)


def classes_in_time(tid, t, track_ids, track_class, bin_s: float,
                    span: Optional[Sequence[float]] = None):
    """``(edges, counts)``: the tracks present in each time bin of ``bin_s`` -- a track is
    present where it has a localization -- counted per class, ``counts`` (bins, len(CLASSES)).
    ``track_ids`` and ``track_class`` are `classify`'s ``id`` and ``class``."""
    tid = np.asarray(tid, np.int64)
    t = np.asarray(t, np.float64)
    ok = (tid >= 0) & np.isfinite(t)
    lo, hi = (span if span is not None else
              ((t[ok].min(), t[ok].max()) if ok.any() else (0.0, 1.0)))
    width = bin_s if bin_s > 0 else max(hi - lo, 1e-9)
    nb = max(int(np.ceil((hi - lo) / width)), 1)
    edges = lo + np.arange(nb + 1) * width
    counts = np.zeros((nb, len(CLASSES)), np.int64)
    if not ok.any():
        return edges, counts
    lookup = dict(zip(np.asarray(track_ids, np.int64).tolist(), np.asarray(track_class).tolist()))
    b = np.clip(((t[ok] - lo) // width).astype(np.int64), 0, nb - 1)
    present = np.unique(np.c_[tid[ok], b], axis=0)
    cls = np.array([lookup.get(int(k), -1) for k in present[:, 0]], np.int64)
    good = cls >= 0
    np.add.at(counts, (present[good, 1], cls[good]), 1)
    return edges, counts
