"""*Fit moving spots (network)*'s work (`plugins.fit_tracks_net`, docs/tracking-network-plan.md): moving molecules
localized and linked by a netfit model trained with moving molecules (`netfit.motion`), which predicts for each
localization where its molecule was in the frame before -- an offset with a sigma per axis -- and its motion state
(still, walking, diffusing).

**The engine** (`NetTrackEngine`): as *Fit moving spots*' (`track_fit.TrackEngine`), the movie held whole, each
half cut from the chip (`channels.ChannelLayout`, flipped as the layout says) and read in its own frames --
under alternating excitation the frames its laser lit (`dynamic_layer.own_frames`) -- then, in place of the
static layer, the motion filter and the Gaussian fit, the half's network (`netfit.predict.Predictor`) over those
frames.  Each localization keeps its cues: ``off_dx_px``, ``off_dy_px`` (where it was in the own frame before,
chip pixels, a flipped half's x turned back) with their sigmas ``off_sx_px``, ``off_sy_px``, and ``p_still``,
``p_walk``, ``p_diff``.  The network reads ``window`` frames around the one it fits, so the first and last
``(window - 1) / 2`` own frames of each half have no localizations.  Each half's lit area is measured from its
median frame as *Fit moving spots* measures it (`track_fit.lit_mask`), for the densities of *Classify tracks*.

**The linking** (`link_cues`, `link_table`; the checks in docs/tracking-network-plan.md, section 5): each colour
in its own frames, by the offsets (`tracking.offsets`) -- in two layers, the localizations the network calls
still (``p_still`` above *still above*) linked apart with their own long memory and their own gate, so a stuck
molecule or a pause is never chained into a walk and is not lost either -- then cut at jumps (not between two
diffusing localizations) and at turns while walking (`tracking.cut`).  Without layers (a diffusion project: the
network calls half of a slow diffuser's localizations still, and the layers would cut it at every flip) every
localization is linked in one, with the moving memory.

**The tier** (`half_levels`, `choose_tier`; docs/tracking-network-plan.md §8): on *auto* each half gets one of
the shipped models, which differ by the photons and background they were trained on (dim, mid, bright).
Measured on the half's own frames before its network runs: the background a pixel -- the median frame over
the lit area (`track_fit.lit_mask`), its 10th percentile and median -- and the spots' photons, the median of
the bright local maxima of the frames less that median, summed over 5 x 5 pixels.  The models' scores
crossed in §8 say which edge matters: a model on data above its top edges did as well as the one trained
there (the mid model on GFP's walkers, up to 3 800 photons on 780, against its 3 000 and 600), and one on data
under its bottom edges lost half to two thirds of the walkers (the mid model on far-red, 10 - 18.5 under its
20).  So the lowest tier whose bottom edges lie under the data's (the background's 10th percentile, the
photons' median) and whose top edges are not far below them (the background's and the photons' medians within
`TOP_OVER` times its tops).  On the M5 movies: every far-red half dim; GFP mid on movies 1, 2, 6 and 7 and
bright on 3 - 5 (background 740 - 960 a pixel), where the two had scored alike; MotorPAINT mid and dim.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from .track_fit import TrackEngine, TrackOptions

#: the cue columns a tracking model's localizations carry
CUE_COLUMNS = ("off_dx_px", "off_dy_px", "off_sx_px", "off_sy_px", "p_still", "p_walk", "p_diff")
#: the frames a half's median is taken over, at most, for its lit area
LIT_FRAMES = 200
#: the tier choice (`half_levels`): frames sampled from a half's own; a spot is a local maximum of the frames
#: less their median, smoothed by a Gaussian of 1 pixel, `SPOT_SIGMAS` robust standard deviations above zero;
#: its photons the sum over a box of `SPOT_BOX` pixels (93 % of a spot 1.2 pixels wide) less the ring's median
#: around it; fewer than `MIN_SPOTS` say nothing about the photons, at most `MAX_SPOTS` are measured
LEVEL_FRAMES, SPOT_SIGMAS, SPOT_BOX, MIN_SPOTS, MAX_SPOTS = 100, 6.0, 5, 20, 20000
#: a tier's tops may be crossed this far by the data's medians (`choose_tier`): above its tops a model did as well
#: as the one trained there; a range's bottom counts this much lower (a percentile measured, not drawn)
TOP_OVER, SLACK = 1.5, 1.1


@dataclass
class HalfLevels:
    """What a half's own frames show (`half_levels`): its background a pixel (10th percentile and median over
    the lit area), its spots' photons (median; None for too few spots) and how many spots were measured."""
    background_p10: float
    background: float
    photons: Optional[float]
    spots: int

    def line(self) -> str:
        return (f"background {self.background:,.0f} a pixel (10th percentile {self.background_p10:,.0f})"
                + (f", spots {self.photons:,.0f} photons ({self.spots})" if self.photons is not None
                   else f", {self.spots} spots, too few for their photons"))


def half_levels(stack: np.ndarray, frames: int = LEVEL_FRAMES) -> HalfLevels:
    """The background and the spots' photons of a half's own frames ``stack`` (n, h, w), in photons.

    A spot's photons are its box's sum less the box's area times the median of the ring around it, in the
    frames less their median: a bleaching movie's first frames lie above the median frame everywhere, and
    without the ring that lift, summed over the box, was read as photons (GFP's walkers, 750 - 3 800 photons
    by their fits, came to 7 000 - 9 800)."""
    from scipy.ndimage import gaussian_filter, maximum_filter

    from .dynamic_layer import pedestal_map
    from .track_fit import lit_mask
    stack = np.asarray(stack)
    sample = stack[::max(1, len(stack) // frames)][:frames].astype(np.float32)
    static = np.median(sample, axis=0)
    lit = lit_mask(pedestal_map(static))
    if not lit.any():
        lit = np.ones(static.shape, bool)
    p10, p50 = (float(v) for v in np.percentile(static[lit], [10.0, 50.0]))
    moving = sample - static
    smooth = gaussian_filter(moving, (0, 1, 1))
    # each frame about its own level: a bleaching movie's frames lie above or below the median frame throughout
    smooth -= np.median(smooth[:, lit], axis=1)[:, None, None]
    noise = 1.4826 * float(np.median(np.abs(smooth[:, lit])))
    r, ring = SPOT_BOX // 2, SPOT_BOX // 2 + 2
    inside = np.zeros(lit.shape, bool)
    inside[ring:-ring or None, ring:-ring or None] = True
    peak = smooth == maximum_filter(smooth, (1, 5, 5))
    peak &= (smooth > SPOT_SIGMAS * max(noise, 1e-6)) & (lit & inside)
    f, y, x = np.nonzero(peak)
    if len(f) > MAX_SPOTS:
        keep = np.random.default_rng(0).choice(len(f), MAX_SPOTS, replace=False)
        f, y, x = f[keep], y[keep], x[keep]
    d = np.arange(-ring, ring + 1)
    patch = moving[f[:, None, None], y[:, None, None] + d[None, :, None], x[:, None, None] + d[None, None, :]]
    edge = np.ones((len(d), len(d)), bool)
    edge[1:-1, 1:-1] = False
    core = np.zeros_like(edge)
    core[ring - r:ring + r + 1, ring - r:ring + r + 1] = True
    local = np.median(patch[:, edge], axis=1)
    photons = patch[:, core].sum(axis=1) - core.sum() * local
    photons = photons[photons > 0]
    return HalfLevels(p10, p50, float(np.median(photons)) if len(photons) >= MIN_SPOTS else None, int(len(photons)))


def choose_tier(levels: HalfLevels, tiers: list) -> tuple:
    """``(index, said)``: the tier of ``tiers`` (each a dict with ``photons`` and ``background`` (lo, hi), as the
    registry's ``trained_for``) for a half's ``levels`` -- the lowest that holds them (the module's docstring),
    else the nearest on a log scale, said so."""
    def holds(t):
        (plo, phi), (blo, bhi) = t["photons"], t["background"]
        if not (blo <= levels.background_p10 * SLACK and levels.background <= bhi * TOP_OVER):
            return False
        return levels.photons is None or (plo <= levels.photons * SLACK and levels.photons <= phi * TOP_OVER)
    order = sorted(range(len(tiers)), key=lambda k: (tiers[k]["background"][0], tiers[k]["photons"][0]))
    for k in order:
        if holds(tiers[k]):
            return k, f"chosen for {levels.line()}"

    def gap(t):
        g = abs(np.log(max(levels.background, 1e-3)) - 0.5 * np.log(t["background"][0] * t["background"][1]))
        if levels.photons is not None:
            g += abs(np.log(max(levels.photons, 1e-3)) - 0.5 * np.log(t["photons"][0] * t["photons"][1]))
        return g
    k = min(order, key=lambda k: gap(tiers[k]))
    return k, (f"no shipped model was trained for {levels.line()}: the nearest -- train one for these data "
               f"(Train a model...)")


@dataclass
class LinkOptions:
    """The linking's numbers (the plugin's *tracks* part)."""
    layers: bool = True                    # the still localizations linked apart
    max_still: float = 0.4                 # still above this: the still layer
    memory: int = 1                        # own frames a moving track may skip
    still_memory: int = 10                 # own frames a still track may skip
    gate: float = 3.0                      # no link beyond this many offset sigmas
    still_gate: float = 5.0                # the still layer's (docs/tracking-network-plan.md: stuck molecules less broken)
    cut: bool = True                       # cut at jumps and walking turns
    join: bool = False                     # the tracklets joined by one global assignment (`tracking.stitch`)
    join_gap: int = 5                      # own frames an end may wait for a start
    join_cost: float = 8.0                 # an end stays an end above this cost
    join_more: dict = None                 # further `tracking.stitch.StitchOptions` fields, for the benchmarks
    lines: bool = False                    # pieces joined where both lie on one line (`tracking.stitch.stitch_lines`)
    lines_more: dict = None                # further `tracking.stitch.LineOptions` fields, for the benchmarks
    segments: bool = False                 # cut first, then every connection scored by its states' model
                                           # (`tracking.stitch.stitch_segments`); no cut after
    segments_more: dict = None             # further `tracking.stitch.SegmentOptions` fields, for the benchmarks
    fill: bool = False                     # a moving track's missing frames filled by still localizations on its line
    fill_gap: int = 2                      # the longest gap filled, own frames
    states: bool = True                    # one layer, each track's state carried (`tracking.states.link_states`);
                                           # off: the two layers by the offsets alone (`offsets.link_layers`)
    states_more: dict = None               # further `tracking.states.StateOptions` fields, for the benchmarks
    pauses: bool = False                   # a track's runs of still localizations split off (`tracking.stitch.split_pauses`)
    pause_run: int = 5                     # the shortest run split off, localizations
    states_both: bool = True               # the state linker forwards and backwards, the links both make kept
    veto: bool = False                     # tracks cut where x(t), y(t) leave a line (`tracking.cut.cut_lines`)
    veto_more: dict = None                 # its further keywords, for the benchmarks


LINKERS = (("states", "states, both ways"), ("offsets", "offsets, two layers"))
# the settings each linker reads (the plugins' *tracks* / *predicted offsets* parts); the rest are hidden
_STATE_FIELDS = ("track_memory", "still_track_memory", "link_cost")
_OFFSET_FIELDS = ("layers", "memory", "still_memory", "gate", "still_gate")


def linker_shown(part) -> dict:
    """Which of a part's linking fields its *linker* shows (`FormState.shown`, by field name)."""
    states = getattr(part, "linker", "states") == "states"
    names = {n for n in _STATE_FIELDS + _OFFSET_FIELDS if hasattr(part, n)}
    return {n: (n in _STATE_FIELDS) == states for n in names}


def link_options(part, memory: int, track_memory=None) -> "LinkOptions":
    """`LinkOptions` from a plugin's linking part: the state linker with its memories and cost, or the two layers
    by the offsets with ``memory`` for the moving one."""
    common = dict(max_still=float(part.max_still), cut=bool(part.cut))
    if getattr(part, "linker", "states") == "states":
        tm = part.track_memory if track_memory is None else track_memory
        return LinkOptions(states=True, states_both=True, **common,
                           states_more=dict(memory=int(tm), still_memory=int(part.still_track_memory),
                                            max_cost=float(part.link_cost)))
    return LinkOptions(states=False, states_both=False, layers=bool(part.layers), memory=int(memory),
                       still_memory=int(part.still_memory), gate=float(part.gate),
                       still_gate=float(part.still_gate), **common)


def has_cues(locs) -> bool:
    """Whether a table carries a tracking model's cues (offsets and state)."""
    return all(c in locs for c in CUE_COLUMNS[:4]) and "p_still" in locs


def link_cues(frame, x, y, cue: dict, options: LinkOptions, photons=None, loc_err=None):
    """Track ids (-1: no track; a single localization is none) and the layer (1 still) of one colour's
    localizations: ``frame`` its own frames, ``x``, ``y`` and the cues' offsets and sigmas in pixels, ``cue`` the
    columns of `CUE_COLUMNS` by name."""
    from .tracking.cut import cut_tracks
    from .tracking.offsets import link_by_offsets, link_layers
    f = np.asarray(frame, np.int64)
    args = (f, x, y, cue["off_dx_px"], cue["off_dy_px"], cue["off_sx_px"], cue["off_sy_px"])
    p_still = np.nan_to_num(np.asarray(cue["p_still"], float))
    if options.states:
        from .tracking.states import StateOptions, link_states, link_states_both
        t = (link_states_both if options.states_both else link_states)(
            f, x, y, cue, loc_err=loc_err, options=StateOptions(**(options.states_more or {})))
        layer = (p_still > options.max_still).astype(np.int8)
    elif options.layers and options.fill:
        from .tracking.offsets import link_by_offsets
        from .tracking.stitch import fill_gaps
        still = p_still > options.max_still
        moving = link_by_offsets(*args, memory=max(int(options.memory), int(options.fill_gap)), gate=options.gate,
                                 use=~still)
        sig = np.hypot(np.maximum(np.nan_to_num(np.asarray(cue["off_sx_px"], float), nan=0.3), 0.05),
                       np.maximum(np.nan_to_num(np.asarray(cue["off_sy_px"], float), nan=0.3), 0.05))
        e = sig if loc_err is None else np.hypot(np.nan_to_num(np.asarray(loc_err, float), nan=0.3), sig)
        moving = fill_gaps(moving, f, x, y, still, e, gate=options.gate, max_gap=int(options.fill_gap))
        rest = link_by_offsets(*args, memory=int(options.still_memory), gate=options.still_gate,
                               use=still & (moving < 0))
        off = int(moving.max()) + 1 if (moving >= 0).any() else 0
        t = np.where(moving >= 0, moving, np.where(rest >= 0, rest + off, -1))
        layer = (still & (moving < 0)).astype(np.int8)
    elif options.layers:
        t, layer = link_layers(*args, p_still, max_still=options.max_still, memory=int(options.memory),
                               still_memory=int(options.still_memory), gate=options.gate,
                               still_gate=options.still_gate)
    else:
        t = link_by_offsets(*args, memory=int(options.memory), gate=options.gate)
        layer = (p_still > options.max_still).astype(np.int8)
    if options.veto:
        from .tracking.cut import cut_lines
        t = cut_lines(t, f, x, y, loc_err=loc_err, p_walk=cue["p_walk"], **(options.veto_more or {}))
    if options.segments:
        from .tracking.stitch import SegmentOptions, stitch_segments
        if options.cut:
            t = cut_tracks(t, f, x, y, walking=np.nan_to_num(np.asarray(cue["p_walk"], float)) > 0.5,
                           diffusing=np.nan_to_num(np.asarray(cue["p_diff"], float)) > 0.5)
        t = stitch_segments(t, f, x, y, cue, loc_err=loc_err, options=SegmentOptions(**(options.segments_more or {})))
    if options.lines:
        from .tracking.stitch import LineOptions, stitch_lines
        t = stitch_lines(t, f, x, y, loc_err=loc_err, p_walk=cue["p_walk"], options=LineOptions(**(options.lines_more or {})))
    if options.join:
        from .tracking.stitch import StitchOptions, stitch
        t = stitch(t, f, x, y, cue, photons=photons, loc_err=loc_err,
                   options=StitchOptions(max_gap=int(options.join_gap), max_cost=float(options.join_cost),
                                         **(options.join_more or {})))
    if options.cut and not options.segments:
        walking = np.nan_to_num(np.asarray(cue["p_walk"], float)) > 0.5
        diffusing = np.nan_to_num(np.asarray(cue["p_diff"], float)) > 0.5
        t = cut_tracks(t, f, x, y, walking=walking, diffusing=diffusing)
    if options.pauses:
        from .tracking.stitch import split_pauses
        t = split_pauses(t, f, p_still, min_run=int(options.pause_run))
    _, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
    return np.where((t >= 0) & (cnt[inv] >= 2), t, -1), layer


def link_table(locs, own_frame, options: LinkOptions, pixel_nm: float):
    """``locs`` with ``track_id``, its length and ``layer``: each colour (``channel``, else ``camera_channel``)
    linked on its own in ``own_frame`` (`link_cues`), the ids numbered over the colours; and the number of
    tracks."""
    from .group import length_column
    from .locs import Localizations
    from .mathparse import remember
    from .plugins.link_tracks import WRITTEN
    n = len(locs)
    if not n:
        return locs, 0
    colour = np.asarray(locs["channel"] if "channel" in locs else locs["camera_channel"] if "camera_channel" in locs
                        else np.zeros(n), np.int64)
    own = np.asarray(own_frame, np.int64)
    x, y = np.asarray(locs["x_nm"], float) / pixel_nm, np.asarray(locs["y_nm"], float) / pixel_nm
    cues = {c: np.asarray(locs[c], float) for c in CUE_COLUMNS}
    photons = np.asarray(locs["photons"], float) if "photons" in locs else None
    err = np.asarray(locs["xy_err_nm"], float) / pixel_nm if "xy_err_nm" in locs else None
    track = np.full(n, -1, np.int64)
    layer = np.zeros(n, np.int8)
    nxt = 0
    for c in np.unique(colour):
        r = np.flatnonzero(colour == c)
        t, lay = link_cues(own[r], x[r], y[r], {k: v[r] for k, v in cues.items()}, options,
                           photons=photons[r] if photons is not None else None,
                           loc_err=err[r] if err is not None else None)
        track[r] = np.where(t >= 0, t + nxt, -1)
        layer[r] = lay
        nxt = int(track.max()) + 1 if (track >= 0).any() else nxt
    ids, inv, cnt = np.unique(track, return_inverse=True, return_counts=True)
    length = np.where(track >= 0, cnt[inv], 0).astype(np.int64)
    metadata = dict(locs.metadata)
    metadata[WRITTEN] = sorted(set(metadata.get(WRITTEN, [])) | {"track_id"})
    out = Localizations({**locs.columns, "track_id": track, length_column("track_id"): length, "layer": layer},
                        metadata)
    for name in ("track_id", length_column("track_id"), "layer", "lit"):
        if name in out:
            remember(out, name, "", grouped="max")
    return out, int(len(ids[ids >= 0]))


def moved_with_offsets(locs, move, pixel_nm):
    """``move(locs)`` -- a map of the positions such as the beads' overlay of the halves -- with the offsets
    moved too: where each molecule was in the frame before is moved by the same map, and the offset is again
    the difference.  A mirror in the map (a split camera's second half) turns the offsets with the positions;
    left as they were, they pointed the wrong way and the second colour's tracks fell apart."""
    from .locs import Localizations
    after = move(locs)
    if not has_cues(locs):
        return after
    x, y = np.asarray(locs["x_nm"], float), np.asarray(locs["y_nm"], float)
    before = Localizations({**locs.columns, "x_nm": x + np.asarray(locs["off_dx_px"], float) * pixel_nm,
                            "y_nm": y + np.asarray(locs["off_dy_px"], float) * pixel_nm}, dict(locs.metadata))
    was = move(before)
    after.columns["off_dx_px"] = ((np.asarray(was["x_nm"], float) - np.asarray(after["x_nm"], float))
                                  / pixel_nm).astype(np.float32)
    after.columns["off_dy_px"] = ((np.asarray(was["y_nm"], float) - np.asarray(after["y_nm"], float))
                                  / pixel_nm).astype(np.float32)
    return after


class NetTrackEngine(TrackEngine):
    """The movie in, each half through its network at the end (`end`), the localizations with their cues out --
    driven by `pipeline.drive` as every fitter's engine is.  ``predictors`` one per half (the same object may
    serve both); ``layout`` the halves on the frames (`channels.ChannelLayout`), None for the whole chip.
    Positions on the chip, ``camera_channel`` the half, ``frame`` the movie's; `own_frames`, `said`,
    `own_index` and `record` as *Fit moving spots*'."""

    def __init__(self, camera, predictors, layout=None, excitation: str = "auto",
                 frame_time_s: Optional[float] = None, report: Callable[[str], None] = lambda text: None):
        self.camera, self.layout = camera, layout
        self.predictors = list(predictors)
        self.options = TrackOptions(excitation=excitation, static_half_frames=0, motion=False, static_spots=False)
        self.frame_time_s = frame_time_s
        self.report = report
        self.model = self.predictors[0]
        self.finders, self.engines, self._split = [], [], None
        self.chip = None
        self._blocks: List[np.ndarray] = []
        self._first: Optional[int] = None
        self.own_frames: List[np.ndarray] = []
        self.said: List[str] = []
        self.paths: List[int] = []
        self.lit_area_um2: List[Optional[float]] = []
        self.duplicates: List[int] = []
        self.chosen: List[tuple] = []              # *auto*: (half, its tier and why)
        self.stats = {"frames": 0, "localizations": 0, "network_seconds": 0.0}

    @property
    def finder(self):
        return None

    def end(self):
        if not self._blocks:
            return None
        import time

        from .camera import to_photons
        from .dynamic_layer import brightness, own_frames
        frames = np.concatenate(self._blocks)
        self._blocks = []
        first = self._first or 0
        photons = to_photons(frames, self.camera)
        del frames
        halves = self.halves(photons)
        own, self.said = own_frames(brightness(halves), self.options.excitation)
        if len(self.predictors) < len(halves):
            self.predictors = self.predictors + [self.predictors[-1]] * (len(halves) - len(self.predictors))
        parts = []
        self.own_frames, self.lit_area_um2, self.duplicates, self.chosen = [], [], [], []
        for c, half in enumerate(halves):
            o = np.asarray(own[c])
            self.own_frames.append(first + o)
            self.duplicates.append(0)
            if len(halves) > 1:
                self.report(f"colour {c + 1}: network")
            else:
                self.report("network")
            t0 = time.perf_counter()
            locs, lit_area = self._half(c, half[o], o, first)
            self.stats["network_seconds"] += time.perf_counter() - t0
            self.lit_area_um2.append(lit_area)
            if locs is not None and len(locs):
                parts.append(locs)
        if not parts:
            return None
        from .locs import concat
        joined = concat(parts) if len(parts) > 1 else parts[0]
        joined = joined[np.argsort(np.asarray(joined["frame"]), kind="stable")]
        self.stats["localizations"] = len(joined)
        return joined

    def _half(self, c: int, stack: np.ndarray, own: np.ndarray, first: int):
        """One half's own frames ``stack`` through its network: the table on the chip, and the lit area."""
        from .calibrate.gaussian_psf import as_widths
        from .dynamic_layer import pedestal_map
        from .locs import Localizations, to_nm
        from .track_fit import _at, lit_mask
        p = self.predictors[c]
        if hasattr(p, "choose"):                     # *auto*: the half's tier, from its own frames
            p, said = p.choose(stack)
            self.predictors[c] = p
            self.chosen.append((c, said))
            self.report(said)
        (px, py), assumed = self.camera.pixelsize_nm_or_default
        step = max(1, len(stack) // LIT_FRAMES)
        lit = lit_mask(pedestal_map(stack[::step])) if len(stack) else None
        lit_area = float(lit.sum()) * px * py * 1e-6 if lit is not None else None
        if len(stack) <= 2 * p.window:
            return None, lit_area
        out = p(stack)
        n = len(out["frame"])
        if not n:
            return None, lit_area
        idx = np.asarray(out["frame"], np.int64) + p.window              # into this half's own frames
        xh, yh = np.asarray(out["x_pix"], float), np.asarray(out["y_pix"], float)
        dx = np.asarray(out.get("off_dx_pix", np.zeros(n)), float)
        dy = np.asarray(out.get("off_dy_pix", np.zeros(n)), float)
        roi = np.array(self.camera.roi_offset, float)
        if self.layout is not None:
            here = self.layout.on_frame(c, np.c_[xh, yh])
            there = self.layout.on_frame(c, np.c_[xh + dx, yh + dy])     # a flipped half's offsets turned back
            chip, off = here + roi, there - here
        else:
            chip, off = np.c_[xh, yh] + roi, np.c_[dx, dy]
        cols = {"frame": first + own[idx], "x_pix": chip[:, 0], "y_pix": chip[:, 1],
                "x_err_pix": out["x_err_pix"], "y_err_pix": out["y_err_pix"], "z_nm": out["z_nm"],
                "z_err_nm": out["z_err_nm"], "photons": out["photons"], "photons_err": out["photons_err"],
                "background": out["background"], "prob": out["prob"]}
        cols = dict(as_widths(cols, (p.metadata or {}).get("psf"), None if assumed else (px, py)))
        cue = {"off_dx_px": off[:, 0], "off_dy_px": off[:, 1],
               "off_sx_px": out.get("off_sx_pix", np.full(n, np.nan)),
               "off_sy_px": out.get("off_sy_pix", np.full(n, np.nan))}
        for name in ("p_still", "p_walk", "p_diff"):
            cue[name] = out.get(name, np.full(n, np.nan))
        for name, v in cols.items():
            cols[name] = np.asarray(v, np.int64) if name == "frame" else np.asarray(v, np.float32)
        table = to_nm(Localizations(cols, {"units": "pixel"}), (px, py), assumed=assumed, keep_pixels=False)
        for name, v in cue.items():
            table.columns[name] = np.asarray(v, np.float32)
        if self.layout is not None:
            table.columns["camera_channel"] = np.full(n, c, np.int8)
        table.columns["layer"] = np.zeros(n, np.int8)
        if lit is not None:
            table.columns["lit"] = _at(lit, xh, yh).astype(np.int8)
        return table, lit_area

    def __str__(self) -> str:
        s = self.stats
        return (f"{s['localizations']} localizations from {s['frames']} frames "
                f"({s['network_seconds']:.1f} s in the network)")
